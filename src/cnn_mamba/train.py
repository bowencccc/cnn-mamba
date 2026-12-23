#!/usr/bin/env python3
"""Train the reproducible CNN--Mamba-k7 candidate classifier."""

import argparse
import itertools
import json
import logging
import math
import os
from pathlib import Path, PosixPath
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

AMP_DTYPE = torch.bfloat16  # set from --amp-dtype in main()
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler

from .model import SpliceMamba
from .common import (
    BinnedPR,
    format_metrics,
    initialize_like_original,
    splice_candidate_masks,
    start_stop_candidate_masks,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "processed" / "w10"
DEFAULT_SEED = 42


def load_weights_checkpoint(path):
    """Safely load project checkpoints whose metadata may contain PosixPath."""
    with torch.serialization.safe_globals([PosixPath]):
        return torch.load(path, map_location="cpu", weights_only=True)


def training_sampler_and_generator(dataset, custom_sampler, generator, seed, workers):
    """Split the shuffling stream from the DataLoader's worker base seed.

    Every DataLoader iterator draws one int64 worker base seed from the generator it is handed.
    With ``--workers > 0`` the workers are persistent, so that happens once per process: sharing
    one generator between the draw and the shuffling sampler made a resumed process spend a draw
    that an uninterrupted process had already spent, and every later permutation diverged. The
    loader therefore gets a generator of its own here, seeded by a draw taken in the same
    position the loader used to take it, so that a fresh run reproduces the batch order of the
    previous code; on resume the caller restores both generator states and draws nothing, which
    is what puts a resumed run on the batch order of an uninterrupted one.

    ``--workers 0`` builds a fresh iterator, and so draws a base seed, every epoch. That pattern
    is the same in an uninterrupted and in a resumed process, so there is nothing to separate and
    the loader keeps ``generator`` itself, exactly as before. (It does mean one seed shuffles
    differently at different worker counts, which this function does not change.)
    """
    worker_generator = torch.Generator()
    worker_generator.manual_seed(seed)
    if custom_sampler is not None:
        # A custom sampler already consumes `generator`, and the old code left the loader's own
        # generator unset in that case, so no draw belongs here.
        return custom_sampler, worker_generator
    sampler = RandomSampler(dataset, generator=generator)
    if workers == 0:
        return sampler, generator
    worker_generator.manual_seed(
        int(torch.empty((), dtype=torch.int64).random_(generator=generator).item())
    )
    return sampler, worker_generator


def restore_rng_state(saved, generator, worker_generator, seed, logger=None):
    """Put the RNG streams of a resumed run back where the checkpoint left them.

    ``worker_generator`` is the shuffling ``generator`` itself whenever nothing was separated
    (``--workers 0`` with no custom sampler). Reseeding it then would discard the shuffle state
    restored here, which is the state a resumed run has to continue; the identity check also
    covers resuming a checkpoint written at another worker count, whose saved worker state is not
    this run's shuffling state.
    """
    if "data_generator_state" in saved:
        generator.set_state(saved["data_generator_state"])
    if worker_generator is not generator:
        if "worker_generator_state" in saved:
            worker_generator.set_state(saved["worker_generator_state"])
        else:
            # Checkpoint from before the generators were split: its worker base seed cannot be
            # recovered, but not drawing one from the shuffling stream is what keeps that stream
            # aligned with an uninterrupted run. Worker seeds then differ from the original
            # process, which no dataset here depends on.
            worker_generator.manual_seed(seed)
    if "cpu_rng_state" in saved:
        torch.set_rng_state(saved["cpu_rng_state"])
    if saved.get("cuda_rng_state") is not None and torch.cuda.is_available():
        states = saved["cuda_rng_state"]
        if len(states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(states)
        elif states:
            # Resumed on a host with a different GPU count. Training runs on one device, the
            # current one, and the saving process wrote its own current device first, so putting
            # that state back is what reproduces the dropout stream; the rest belonged to devices
            # this run does not touch.
            torch.cuda.set_rng_state(states[0])
            if logger is not None:
                logger.info(
                    f"checkpoint holds {len(states)} CUDA RNG states but this host has "
                    f"{torch.cuda.device_count()} devices; restored the first onto the "
                    "training device"
                )


def ap_or_loss_stop_decision(
    history, patience, min_epochs=0, ap_delta=0.001, loss_delta=1e-5,
):
    """Stop once neither validation mean AP nor validation loss has improved.

    An epoch improves AP if it exceeds the best AP so far by more than
    ``ap_delta``, and improves loss if it is below the lowest loss so far by more
    than ``loss_delta``. Training stops when the latest improvement of either is
    ``patience`` or more epochs old and at least ``min_epochs`` epochs are done.
    LR reductions do not reset the count. ``history`` rows need ``epoch``,
    ``mean_AP`` and ``validation_loss``.
    """
    best_ap, best_loss = -math.inf, math.inf
    last_ap = last_loss = 0
    epoch = 0
    for row in history:
        epoch = int(row["epoch"])
        if row["mean_AP"] > best_ap + ap_delta:
            best_ap, last_ap = row["mean_AP"], epoch
        if row["validation_loss"] < best_loss - loss_delta:
            best_loss, last_loss = row["validation_loss"], epoch
    stale = epoch - max(last_ap, last_loss)
    return {
        "stop": epoch >= min_epochs and stale >= patience,
        "epoch": epoch, "stale_epochs": stale,
        "last_ap_improvement": last_ap, "last_loss_improvement": last_loss,
    }


def restore_lr_scheduler(saved, scheduler_name, plateau):
    """Restore plateau state, rejecting a checkpoint from another schedule."""
    if saved.get("config", {}).get("lr_scheduler", "cosine") != scheduler_name:
        raise ValueError("cannot resume with a different LR scheduler")
    if plateau is not None:
        plateau.load_state_dict(saved["plateau_scheduler_state_dict"])
        return saved["plateau_base_lr"]
    return None


def cosine_learning_rate(step, base_lr, schedule_steps, warmup_steps):
    """Warm up, cosine-decay to 0.1x, then remain at that floor."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = min(
        1.0,
        (step - warmup_steps) / max(schedule_steps - warmup_steps, 1),
    )
    return base_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


class IsoformGroupSampler(Sampler):
    """One random label version per window position per epoch.

    Files named ``<chrom>_<strand>_<start>_<k>.npz`` (prepare_*_per_isoform)
    are grouped by ``<chrom>_<strand>_<start>``; any other name is a group of
    its own. Each epoch visits the groups in random order and picks one member
    uniformly, using the training generator (so --resume restores it).
    """

    def __init__(self, files, generator):
        groups = {}
        for index, path in enumerate(files):
            stem = os.path.basename(path)[:-4]
            parts = stem.split("_")
            key = "_".join(parts[:3]) if len(parts) == 4 and parts[3].isdigit() else stem
            groups.setdefault((os.path.dirname(path), key), []).append(index)
        self.groups = [torch.tensor(members) for members in groups.values()]
        self.generator = generator

    def __len__(self):
        return len(self.groups)

    def __iter__(self):
        order = torch.randperm(len(self.groups), generator=self.generator)
        for g in order.tolist():
            members = self.groups[g]
            if len(members) == 1:
                yield int(members[0])
            else:
                yield int(members[torch.randint(len(members), (1,), generator=self.generator)])


class QualityOrderSampler(Sampler):
    """Every training window once per epoch, one quality group before the other.

    ``quality`` holds "hq"/"lq" per file index. Each epoch shuffles each group
    with the training generator (so --resume restores it) and yields the
    ``first`` group, then the other.
    """

    def __init__(self, quality, first, generator):
        if first not in {"hq", "lq"}:
            raise ValueError(f"unknown first group: {first!r}")
        second = "lq" if first == "hq" else "hq"
        self.groups = [
            torch.tensor([i for i, q in enumerate(quality) if q == name], dtype=torch.long)
            for name in (first, second)
        ]
        self.generator = generator

    def __len__(self):
        return sum(len(group) for group in self.groups)

    def __iter__(self):
        for group in self.groups:
            order = torch.randperm(len(group), generator=self.generator)
            yield from group[order].tolist()


def load_window_quality(files):
    """Read <split>_window_quality.tsv next to each training split directory."""
    tables = {}
    quality = []
    for path in files:
        directory = os.path.dirname(path)
        if directory not in tables:
            sidecar = Path(directory).parent / f"{Path(directory).name}_window_quality.tsv"
            if not sidecar.is_file():
                raise FileNotFoundError(
                    f"--quality-order needs {sidecar} (prepare_droso_per_isoform writes it)"
                )
            with open(sidecar) as handle:
                header = handle.readline().rstrip("\n").split("\t")
                file_col, quality_col = header.index("file"), header.index("quality")
                tables[directory] = {
                    fields[file_col]: fields[quality_col]
                    for fields in (line.rstrip("\n").split("\t") for line in handle)
                }
        name = os.path.basename(path)
        value = tables[directory].get(name)
        if value not in {"hq", "lq"}:
            raise ValueError(f"no hq/lq quality for {path} in its window-quality sidecar")
        quality.append(value)
    return quality


REFERENCE_TRAINING_KEYS = {
    "labels": ("reference_labels", "chess_labels"),
    "start_stop_labels": ("reference_start_stop_labels", "chess_start_stop_labels"),
    "phase_labels": ("reference_phase_labels",),
    "phase_mask": ("reference_phase_mask",),
    "cds_labels": ("reference_cds_labels",),
    "joint_frame_mask": ("reference_joint_frame_mask",),
    "cds_boundary_mask": ("reference_cds_boundary_mask",),
}


def reference_training_view(data):
    """Expose the stored reference tracks in the EviAnn training-label slots.

    Validation arrays (reference_*) are unchanged, so model selection still
    uses the reference. PU-ignore masks describe EviAnn-vs-reference
    disagreement and are meaningless for reference supervision: drop them so
    the loader materializes all-false masks.
    """
    view = {key: data[key] for key in data.files}
    for target, sources in REFERENCE_TRAINING_KEYS.items():
        source = next((name for name in sources if name in view), None)
        if source is not None:
            view[target] = view[source]
        elif target in view:
            raise KeyError(f"no reference counterpart for training array {target!r}")
    view.pop("splice_ignore", None)
    view.pop("start_stop_ignore", None)
    return view


class PUDataset(Dataset):
    def __init__(
        self, directory, require_phase=False, require_cds=False,
        require_cds_boundary=False, require_start_stop_weights=False,
        start_stop_weight_root=None,
        propensity_root=None,
        training_labels="eviann",
        splice_unsupervised_prefixes=(),
    ):
        if training_labels not in {"eviann", "reference"}:
            raise ValueError(f"unknown training_labels: {training_labels!r}")
        if training_labels == "reference" and (
            require_start_stop_weights or propensity_root is not None
        ):
            raise ValueError(
                "start/stop weights and propensity sidecars are EviAnn-specific; "
                "they cannot be combined with reference training labels"
            )
        self.training_labels = training_labels
        directories = directory if isinstance(directory, (list, tuple)) else [directory]
        self.files = sorted(
            str(Path(item) / name)
            for item in directories
            for name in os.listdir(item)
            if name.endswith(".npz")
        )
        self.require_phase = require_phase
        self.require_cds = require_cds
        self.require_cds_boundary = require_cds_boundary
        self.require_start_stop_weights = require_start_stop_weights
        self.start_stop_weight_root = (
            None if start_stop_weight_root is None
            else Path(start_stop_weight_root)
        )
        self.propensity_root = (
            None if propensity_root is None else Path(propensity_root)
        )
        if require_cds_boundary and not require_cds:
            raise ValueError("CDS boundary masks require CDS labels")
        # Files whose species prefix (the basename text before the first "-",
        # e.g. "mouse" in "mouse-chr2_plus_...npz") is listed here contribute
        # no splice-site supervision: their training splice labels are zeroed
        # and every position is splice-ignored, so candidate_loss selects none
        # of them. All other files get an all-false splice-ignore mask, so
        # EviAnn PU masks are not used together with this option. Reference
        # (validation) tracks are never changed.
        self.splice_unsupervised_prefixes = frozenset(splice_unsupervised_prefixes)

    def splice_unsupervised(self, path):
        return (
            os.path.basename(path).split("-", 1)[0]
            in self.splice_unsupervised_prefixes
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with np.load(self.files[index]) as raw_data:
            data = (
                reference_training_view(raw_data)
                if self.training_labels == "reference" else raw_data
            )
            keys = (
                "sequence",
                "labels",
                "start_stop_labels",
                "splice_ignore",
                "start_stop_ignore",
                "reference_labels",
                "reference_start_stop_labels",
            )
            # Some regenerated baseline-only grids omit PU-ignore arrays. They
            # are unused in baseline mode, so materialize all-false masks while
            # preserving the historical tuple layout.
            sequence = data["sequence"]
            arrays = []
            for key in keys:
                legacy_key = {
                    "reference_labels": "chess_labels",
                    "reference_start_stop_labels": "chess_start_stop_labels",
                }.get(key)
                if key in data:
                    value = data[key]
                elif legacy_key is not None and legacy_key in data:
                    value = data[legacy_key]
                elif key in {"splice_ignore", "start_stop_ignore"}:
                    value = np.zeros_like(sequence)
                else:
                    raise KeyError(f"missing required array {key!r} in {self.files[index]}")
                arrays.append(torch.from_numpy(value.astype(np.int64, copy=False)))
            if self.splice_unsupervised_prefixes:
                masked = self.splice_unsupervised(self.files[index])
                if masked:
                    arrays[1] = torch.zeros_like(arrays[1])
                arrays[3] = torch.full_like(arrays[3], int(masked))
            if self.require_phase:
                for key in (
                    "phase_labels", "phase_mask",
                    "reference_phase_labels", "reference_phase_mask",
                ):
                    if key not in data:
                        raise KeyError(
                            f"missing phase array {key!r} in {self.files[index]}; "
                            "regenerate with --include-phase-labels"
                        )
                    arrays.append(
                        torch.from_numpy(data[key].astype(np.int64, copy=False))
                    )
            if self.require_cds:
                for key in ("cds_labels", "reference_cds_labels"):
                    if key not in data:
                        raise KeyError(
                            f"missing CDS array {key!r} in {self.files[index]}; "
                            "regenerate with current prepare_droso"
                        )
                    arrays.append(
                        torch.from_numpy(data[key].astype(np.int64, copy=False))
                    )
            if self.require_phase and self.require_cds:
                for key in (
                    "joint_frame_mask", "reference_joint_frame_mask",
                ):
                    value = (
                        data[key] if key in data
                        else np.ones_like(sequence, dtype=np.bool_)
                    )
                    arrays.append(
                        torch.from_numpy(value.astype(np.int64, copy=False))
                    )
            if self.require_cds_boundary:
                for key in (
                    "cds_boundary_mask", "reference_cds_boundary_mask",
                ):
                    if key not in data:
                        raise KeyError(
                            f"missing CDS boundary array {key!r} in "
                            f"{self.files[index]}; regenerate with "
                            "--cds-boundary-radius"
                        )
                    arrays.append(
                        torch.from_numpy(data[key].astype(np.int64, copy=False))
                    )
            if self.require_start_stop_weights:
                key = "start_stop_weights"
                if key in data:
                    value = data[key]
                elif self.start_stop_weight_root is not None:
                    source = Path(self.files[index])
                    sidecar = (
                        self.start_stop_weight_root / source.parent.name / source.name
                    )
                    if not sidecar.is_file():
                        raise FileNotFoundError(
                            f"missing start/stop weight sidecar for {source}: {sidecar}"
                        )
                    with np.load(sidecar) as weight_data:
                        if key not in weight_data:
                            raise KeyError(f"missing {key!r} in {sidecar}")
                        value = weight_data[key]
                else:
                    raise KeyError(
                        f"missing training weight array {key!r} in "
                        f"{self.files[index]}; regenerate with "
                        "--label-policy task_soft or supply "
                        "--start-stop-weight-root"
                    )
                if value.shape != sequence.shape:
                    raise ValueError(
                        f"{self.files[index]} {key} shape {value.shape} != "
                        f"sequence shape {sequence.shape}"
                    )
                arrays.append(torch.from_numpy(
                    value.astype(np.float32, copy=False)
                ))
            if self.propensity_root is not None:
                source = Path(self.files[index])
                sidecar = self.propensity_root / source.parent.name / source.name
                if not sidecar.is_file():
                    raise FileNotFoundError(
                        f"missing propensity sidecar for {source}: {sidecar}"
                    )
                with np.load(sidecar) as propensity:
                    for key in ("splice_propensity", "start_stop_propensity"):
                        if key not in propensity:
                            raise KeyError(f"missing {key!r} in {sidecar}")
                        value = propensity[key]
                        if value.shape != sequence.shape:
                            raise ValueError(
                                f"{sidecar} {key} shape {value.shape} != "
                                f"sequence shape {sequence.shape}"
                            )
                        arrays.append(torch.from_numpy(
                            value.astype(np.int64, copy=False)
                        ))
            return tuple(arrays)


def candidate_loss(
    logits, labels, sequence, task, ignore=None, negative_weight=1.0,
    propensity=None, propensity_negative_weight=1.0,
    candidate_weights=None,
):
    """Cross-entropy over canonical candidates and annotated positives.

    ``labels == 0`` is only an observed negative under incomplete EviAnn
    supervision: it can contain a real site that EviAnn missed.  A
    ``negative_weight`` below one downweights those unlabeled candidates while
    retaining unit weight for EviAnn positives.  The weighted mean is
    normalized by the sum of weights so the component's overall scale remains
    comparable across settings. ``candidate_weights`` optionally supplies a
    per-position training weight (for example 0.3 for medium-confidence
    positives); it is never used in validation. ``negative_weight=1`` with no
    candidate weights is exactly the legacy loss.
    """
    if task == "splice":
        first, second = splice_candidate_masks(sequence)
    else:
        first, second = start_stop_candidate_masks(sequence)
    positive = labels != 0
    mask = first | second | positive
    if ignore is not None:
        # Never suppress an EviAnn positive, even if annotations conflict.
        mask &= (~ignore.bool()) | positive
    if not mask.any():
        return logits.sum() * 0.0
    selected_logits = logits[mask]
    selected_labels = labels[mask]
    if candidate_weights is not None and candidate_weights.shape != labels.shape:
        raise ValueError(
            f"candidate_weights shape {candidate_weights.shape} != "
            f"labels shape {labels.shape}"
        )
    if candidate_weights is None and negative_weight == 1.0 and (
        propensity is None or propensity_negative_weight == 1.0
    ):
        return F.cross_entropy(selected_logits, selected_labels)
    per_candidate = F.cross_entropy(
        selected_logits, selected_labels, reduction="none"
    )
    weights = torch.where(
        selected_labels == 0,
        torch.as_tensor(
            negative_weight,
            dtype=per_candidate.dtype,
            device=per_candidate.device,
        ),
        torch.ones((), dtype=per_candidate.dtype, device=per_candidate.device),
    )
    if candidate_weights is not None:
        weights = weights * candidate_weights[mask].to(
            dtype=per_candidate.dtype, device=per_candidate.device
        )
    if propensity is not None and propensity_negative_weight != 1.0:
        selected_propensity = propensity.bool()[mask]
        selective = (selected_labels == 0) & selected_propensity
        weights = torch.where(
            selective,
            torch.as_tensor(
                propensity_negative_weight,
                dtype=per_candidate.dtype,
                device=per_candidate.device,
            ),
            weights,
        )
    return (per_candidate * weights).sum() / weights.sum().clamp_min(1.0)


def candidate_count(
    labels, sequence, task, ignore=None, negative_weight=1.0,
    propensity=None, propensity_negative_weight=1.0,
    candidate_weights=None,
):
    """Return the denominator that ``candidate_loss`` uses, without logits."""
    masks = (
        splice_candidate_masks if task == "splice"
        else start_stop_candidate_masks
    )
    first, second = masks(sequence)
    positive = labels != 0
    mask = first | second | positive
    if ignore is not None:
        mask &= (~ignore.bool()) | positive
    weights = torch.where(positive, 1.0, float(negative_weight))
    if candidate_weights is not None:
        weights = weights * candidate_weights
    if propensity is not None and propensity_negative_weight != 1.0:
        weights[~positive & propensity.bool()] = propensity_negative_weight
    return weights[mask].sum().item()


def accumulation_groups(loader, grad_accum, count_fn):
    """Yield ``(batch, scales)`` so micro-batches accumulate like one batch.

    Each loss is a mean over its own positions, and their number differs
    between micro-batches. A scale is this micro-batch's count divided by the
    mean count of its accumulation group (exactly 1 when ``grad_accum == 1``).
    """
    iterator = iter(loader)
    while group := list(itertools.islice(iterator, grad_accum)):
        counts = [count_fn(batch) for batch in group]
        for batch, count in zip(group, counts):
            yield batch, {
                name: max(value, 1.0) * len(group)
                / max(sum(row[name] for row in counts), 1.0)
                for name, value in count.items()
            }


def loss_counts(batch, args):
    use_ignore = args.mode == "ignore"
    use_propensity = args.candidate_propensity_root is not None
    # Same splice-ignore condition as the splice candidate_loss call below:
    # --splice-unsupervised-prefixes windows are fully splice-ignored.
    splice_ignored = use_ignore or bool(args.splice_unsupervised_prefixes)
    counts = {
        "splice": candidate_count(
            batch[1], batch[0], "splice",
            batch[3] if splice_ignored else None,
            args.candidate_negative_weight,
            batch[-2] if use_propensity else None,
            args.candidate_propensity_negative_weight,
        ),
        "start_stop": candidate_count(
            batch[2], batch[0], "start_stop",
            batch[4] if use_ignore else None,
            args.candidate_negative_weight,
            batch[-1] if use_propensity else None,
            args.candidate_propensity_negative_weight,
            batch[-3 if use_propensity else -1]
            if args.use_start_stop_weights else None,
        ),
    }
    if args.joint_frame_aux_weight > 0:
        cds, valid = batch[11].bool(), batch[13].bool()
        counts["coding"] = (cds & batch[8].bool() & valid).sum().item()
        counts["noncoding"] = (~cds & valid).sum().item()
    return counts


COUNT_NAMES = ("splice", "start_stop", "coding", "noncoding")


class CountedWindows(Dataset):
    """Cache loss denominators on first access, keyed by stable dataset index.

    Each run (including resume) starts empty. The cache assumes deterministic
    labels, masks and weights for the lifetime of the training dataset.
    """

    def __init__(self, dataset, args):
        self.dataset = dataset
        self.args = args
        width = 4 if args.joint_frame_aux_weight > 0 else 2
        self.counts = torch.empty((len(dataset), width), dtype=torch.float32)
        if args.workers:
            self.counts.share_memory_()
        self.counts.fill_(float("nan"))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        row = self.counts[index]
        # Training samplers visit each index at most once per epoch. Workers
        # can change between epochs, so they share the same CPU storage.
        if math.isnan(row[0].item()):
            counts = loss_counts(sample, self.args)
            values = [counts[key] for key in COUNT_NAMES[:len(row)]]
            row.copy_(torch.tensor(values, dtype=row.dtype))
        return sample, row


def batch_totals(item):
    _, rows = item
    return dict(zip(COUNT_NAMES, rows.sum(dim=0, dtype=torch.float64).tolist()))


def training_batches(loader, grad_accum):
    if grad_accum == 1:
        # A single batch already has the group mean loss, even with masked labels.
        for batch in loader:
            yield batch, dict.fromkeys(COUNT_NAMES, 1.0)
        return

    for (batch, _), scales in accumulation_groups(loader, grad_accum, batch_totals):
        yield batch, scales


def masked_phase_loss(logits, labels, mask):
    mask = mask.bool()
    if not mask.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[mask], labels[mask])


def group_balanced_joint_frame_loss(
    logits, phase_labels, phase_mask, cds_labels, noncoding_weight=0.1,
    valid_mask=None, coding_weight=1.0,
):
    """Four-state CE: non-CDS=0 and valid CDS phases=1/2/3.

    Coding and noncoding groups are averaged separately so their relative
    influence is controlled by ``noncoding_weight`` rather than genome-wide
    class prevalence. CDS bases with conflicting/unknown phase are excluded.
    """
    phase_mask = phase_mask.bool()
    cds_mask = cds_labels.bool()
    valid_mask = (
        torch.ones_like(cds_mask) if valid_mask is None
        else valid_mask.bool()
    )
    coding_mask = cds_mask & phase_mask & valid_mask
    noncoding_mask = (~cds_mask) & valid_mask
    loss = logits.sum() * 0.0
    if coding_mask.any():
        loss = loss + coding_weight * F.cross_entropy(
            logits[coding_mask], phase_labels[coding_mask] + 1
        )
    if noncoding_weight and noncoding_mask.any():
        targets = torch.zeros(
            int(noncoding_mask.sum().item()), dtype=torch.long,
            device=logits.device,
        )
        loss = loss + noncoding_weight * F.cross_entropy(
            logits[noncoding_mask], targets
        )
    return loss


def boundary_weighted_cds_loss(logits, labels, boundary_mask, far_weight=0.1):
    """Average CDS CE near transitions plus a downweighted far-region mean."""
    boundary_mask = boundary_mask.bool()
    far_mask = ~boundary_mask
    loss = logits.sum() * 0.0
    if boundary_mask.any():
        loss = loss + F.cross_entropy(
            logits[boundary_mask], labels[boundary_mask]
        )
    if far_weight and far_mask.any():
        loss = loss + far_weight * F.cross_entropy(
            logits[far_mask], labels[far_mask]
        )
    return loss


def shared_backbone_gradient_norm(loss, parameters, retain_graph=True):
    """Return the unscaled L2 gradient norm without modifying ``.grad`` fields."""
    gradients = torch.autograd.grad(
        loss, parameters, retain_graph=retain_graph, allow_unused=True
    )
    squared = torch.zeros((), device=loss.device, dtype=torch.float32)
    for gradient in gradients:
        if gradient is not None:
            squared += gradient.detach().float().square().sum()
    return float(squared.sqrt().item())


@torch.no_grad()
def evaluate(
    model, loader, device, use_amp, center_left=2500, center_right=7500,
    splice_loss_weight=0.25, phase_aux_weight=0.0, cds_aux_weight=0.0,
    cds_boundary_radius=0, cds_far_loss_weight=0.1,
    joint_frame_aux_weight=0.0, joint_noncoding_weight=0.1,
):
    model.eval()
    curves = {name: BinnedPR() for name in ("donor", "acceptor", "start", "stop")}
    cds_curve = BinnedPR() if cds_aux_weight > 0 else None
    joint_cds_curve = BinnedPR() if joint_frame_aux_weight > 0 else None
    totals = {
        "loss": 0.0, "splice": 0.0, "ss": 0.0,
        "phase": 0.0, "cds": 0.0, "joint_frame": 0.0,
    }
    batches = 0
    for batch in loader:
        sequence = batch[0].to(device, non_blocking=True)
        chess_splice = batch[5].to(device, non_blocking=True)
        chess_ss = batch[6].to(device, non_blocking=True)
        with autocast("cuda", enabled=use_amp, dtype=AMP_DTYPE):
            if (
                phase_aux_weight > 0 or cds_aux_weight > 0
                or joint_frame_aux_weight > 0
            ):
                outputs = model(
                    sequence, return_phase=phase_aux_weight > 0,
                    return_cds=cds_aux_weight > 0,
                    return_joint_frame=joint_frame_aux_weight > 0,
                )
                splice_logits, ss_logits = outputs[:2]
                output_index = 2
            else:
                splice_logits, ss_logits = model(sequence)
                outputs = None
                output_index = 2
            if phase_aux_weight > 0:
                phase_logits = outputs[output_index]
                output_index += 1
                reference_phase_labels = batch[9].to(device, non_blocking=True)
                reference_phase_mask = batch[10].to(device, non_blocking=True)
                phase_loss = masked_phase_loss(
                    phase_logits, reference_phase_labels, reference_phase_mask
                )
            else:
                phase_loss = splice_logits.sum() * 0.0
            if cds_aux_weight > 0:
                cds_logits = outputs[output_index]
                cds_index = 11 if phase_aux_weight > 0 else 7
                reference_cds = batch[cds_index + 1].to(
                    device, non_blocking=True
                )
                if cds_boundary_radius:
                    reference_cds_boundary = batch[cds_index + 3].to(
                        device, non_blocking=True
                    )
                    cds_loss = boundary_weighted_cds_loss(
                        cds_logits, reference_cds, reference_cds_boundary,
                        cds_far_loss_weight,
                    )
                else:
                    cds_loss = F.cross_entropy(
                        cds_logits.reshape(-1, 2), reference_cds.reshape(-1)
                    )
            else:
                cds_logits = None
                reference_cds = None
                cds_loss = splice_logits.sum() * 0.0
            if joint_frame_aux_weight > 0:
                joint_logits = outputs[output_index]
                reference_phase_labels = batch[9].to(
                    device, non_blocking=True
                )
                reference_phase_mask = batch[10].to(
                    device, non_blocking=True
                )
                reference_cds = batch[12].to(device, non_blocking=True)
                joint_frame_loss = group_balanced_joint_frame_loss(
                    joint_logits, reference_phase_labels,
                    reference_phase_mask, reference_cds,
                    joint_noncoding_weight,
                    batch[14].to(device, non_blocking=True),
                )
            else:
                joint_logits = None
                joint_frame_loss = splice_logits.sum() * 0.0
            splice_loss = candidate_loss(
                splice_logits, chess_splice, sequence, "splice"
            )
            ss_loss = candidate_loss(
                ss_logits, chess_ss, sequence, "start_stop"
            )
            loss = (
                splice_loss_weight * splice_loss + ss_loss
                + phase_aux_weight * phase_loss
                + cds_aux_weight * cds_loss
                + joint_frame_aux_weight * joint_frame_loss
            )
        totals["loss"] += float(loss.item())
        totals["splice"] += float(splice_loss.item())
        totals["ss"] += float(ss_loss.item())
        totals["phase"] += float(phase_loss.item())
        totals["cds"] += float(cds_loss.item())
        totals["joint_frame"] += float(joint_frame_loss.item())
        batches += 1
        splice_probability = splice_logits.softmax(-1)
        ss_probability = ss_logits.softmax(-1)
        gt, ag = splice_candidate_masks(sequence)
        atg, stop = start_stop_candidate_masks(sequence)
        center = torch.zeros_like(sequence, dtype=torch.bool)
        center[..., center_left:center_right] = True
        for name, probability, labels, mask, cls in (
            ("donor", splice_probability, chess_splice, gt & center, 1),
            ("acceptor", splice_probability, chess_splice, ag & center, 2),
            ("start", ss_probability, chess_ss, atg & center, 1),
            ("stop", ss_probability, chess_ss, stop & center, 2),
        ):
            curves[name].add(probability[..., cls][mask].float(), labels[mask] == cls)
        if cds_curve is not None:
            cds_curve.add(
                cds_logits.softmax(-1)[..., 1][center].float(),
                reference_cds[center].bool(),
            )
        if joint_cds_curve is not None:
            joint_probability = joint_logits.softmax(-1)
            joint_cds_curve.add(
                (1.0 - joint_probability[..., 0])[center].float(),
                reference_cds[center].bool(),
            )
    metrics = {name: curve.metrics() for name, curve in curves.items()}
    if cds_curve is not None:
        metrics["cds"] = cds_curve.metrics()
    if joint_cds_curve is not None:
        metrics["joint_cds"] = joint_cds_curve.metrics()
    losses = {
        "loss": totals["loss"] / batches,
        "splice_loss": totals["splice"] / batches,
        "start_stop_loss": totals["ss"] / batches,
        "phase_loss": totals["phase"] / batches,
        "cds_loss": totals["cds"] / batches,
        "joint_frame_loss": totals["joint_frame"] / batches,
    }
    return metrics, losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--mode", choices=("baseline", "ignore"), required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument(
        "--lr-scheduler", choices=("cosine", "plateau"), default="cosine",
        help="LR schedule after warmup; plateau monitors validation mean AP.",
    )
    parser.add_argument("--plateau-patience", type=int, default=2)
    parser.add_argument("--plateau-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=3e-6)
    parser.add_argument(
        "--stop-patience", type=int, default=0,
        help="Stop after N epochs without an AP or loss improvement; 0 disables. "
             "LR cuts do not reset patience. Cannot combine with AP-only stopping.",
    )
    parser.add_argument("--stop-min-epochs", type=int, default=0)
    parser.add_argument("--stop-min-ap-delta", type=float, default=0.001)
    parser.add_argument("--stop-min-loss-delta", type=float, default=1e-5)
    parser.add_argument(
        "--snapshot-every-steps", type=int, default=0,
        help="Also save the model weights every N optimizer steps (from "
             "--snapshot-start-epoch on) to OUTPUT_DIR/step_snapshots/, for "
             "averaging checkpoints that are closer together than one epoch. "
             "0 (default) disables snapshots; training is unchanged either way.",
    )
    parser.add_argument("--snapshot-start-epoch", type=int, default=1)
    parser.add_argument(
        "--scheduler-epochs", type=int,
        help=(
            "Epoch horizon for cosine LR decay. Defaults to --epochs. If the "
            "training maximum is longer, LR remains at 0.1x after this horizon."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--weight-decay", type=float, default=1e-4,
        help=(
            "AdamW weight decay applied to non-bias, non-normalization, and "
            "non-embedding parameters. Default: 1e-4."
        ),
    )
    parser.add_argument(
        "--warmup-epoch-fraction", type=float, default=0.1,
        help=(
            "Linear warmup length as a fraction of one epoch's optimizer steps "
            "(default: %(default)s, or 10%% of one epoch; 0 disables warmup)."
        ),
    )
    parser.add_argument(
        "--backbone-lr-multiplier", type=float, default=1.0,
        help=(
            "Learning-rate multiplier for the transferred embedding, input "
            "projection, CNN-Mamba layers, and final norm. Newly initialized "
            "task branches and heads retain --lr."
        ),
    )
    parser.add_argument(
        "--freeze-pretrained-layers", type=int, default=0,
        help=(
            "Freeze the transferred embedding/input projection and this many "
            "lowest CNN-Mamba layers during the initial freeze epochs."
        ),
    )
    parser.add_argument(
        "--freeze-pretrained-epochs", type=int, default=0,
        help="Number of initial epochs before staged unfreezing.",
    )
    parser.add_argument(
        "--splice-loss-weight", type=float, default=0.25,
        help="Weight applied to splice loss; start/stop loss has weight 1.0.",
    )
    parser.add_argument(
        "--candidate-negative-weight", type=float, default=1.0,
        help=(
            "Training-only weight for canonical candidates not labeled by "
            "EviAnn. Positives retain weight 1.0; validation/test reference "
            "losses remain unweighted."
        ),
    )
    parser.add_argument(
        "--candidate-propensity-root", type=Path,
        help=(
            "Optional sidecar root containing train/test NPZ files with "
            "splice_propensity and start_stop_propensity masks."
        ),
    )
    parser.add_argument(
        "--candidate-propensity-negative-weight", type=float, default=1.0,
        help=(
            "Training weight applied only to EviAnn-unlabeled canonical "
            "candidates selected by propensity masks."
        ),
    )
    parser.add_argument(
        "--use-start-stop-weights", action="store_true",
        help=(
            "Read start_stop_weights from training NPZ files and apply them "
            "only to the start/stop candidate loss."
        ),
    )
    parser.add_argument(
        "--start-stop-weight-root", type=Path,
        help=(
            "Optional sidecar root containing split/name.npz files with a "
            "start_stop_weights array. Implies --use-start-stop-weights."
        ),
    )
    parser.add_argument(
        "--early-stopping-patience", type=int, default=0,
        help=(
            "Stop after this many consecutive epochs without sufficient "
            "validation mean-AP improvement; 0 disables early stopping."
        ),
    )
    parser.add_argument(
        "--early-stopping-min-delta", type=float, default=0.0,
        help="Minimum validation mean-AP increase that resets early stopping.",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help="Random seed used for initialization, shuffling, and epoch RNG.",
    )
    parser.add_argument(
        "--architecture", choices=("cnn_mamba", "mamba"), default="cnn_mamba"
    )
    parser.add_argument("--cnn-kernel-size", type=int, default=7)
    parser.add_argument(
        "--frame-dilation", type=int, default=0,
        help="Optional codon-scale residual CNN dilation; 0 disables the branch.",
    )
    parser.add_argument(
        "--phase-aux-weight", type=float, default=0.0,
        help="Weight for masked three-class CDS reading-phase auxiliary loss.",
    )
    parser.add_argument(
        "--cds-aux-weight", type=float, default=0.0,
        help="Weight for dense CDS/non-CDS auxiliary cross-entropy loss.",
    )
    parser.add_argument(
        "--cds-boundary-radius", type=int, default=0,
        help=(
            "Use precomputed chromosome-aware CDS boundary masks with this "
            "radius; 0 retains the original dense CDS loss."
        ),
    )
    parser.add_argument(
        "--cds-far-loss-weight", type=float, default=0.1,
        help=(
            "Multiplier on the separately averaged CDS loss outside the "
            "boundary mask."
        ),
    )
    parser.add_argument(
        "--joint-frame-aux-weight", type=float, default=0.0,
        help=(
            "Weight for a four-state non-CDS/frame-0/frame-1/frame-2 "
            "auxiliary loss. This replaces the separate phase and CDS heads."
        ),
    )
    parser.add_argument(
        "--joint-noncoding-weight", type=float, default=0.1,
        help=(
            "Weight on the separately averaged non-CDS component within "
            "the four-state joint-frame loss."
        ),
    )
    parser.add_argument("--window-size", type=int, default=10000)
    parser.add_argument("--stride", type=int, default=5000)
    parser.add_argument(
        "--amp", action="store_true",
        help="CUDA autocast for training and validation (recommended: with the default bf16).",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.1,
        help="dropout rate for every Dropout layer (0 removes the train/eval mismatch).",
    )
    parser.add_argument(
        "--amp-dtype", choices=("fp16", "bf16"), default="bf16",
        help=(
            "autocast dtype for --amp. bf16 (default) needs no GradScaler; fp16 "
            "overflowed (non-finite forward passes) in 20 kb Drosophila training."
        ),
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Recompute CNN-Mamba blocks during backward to reduce activation memory.",
    )
    parser.add_argument(
        "--concurrent-directions", action=argparse.BooleanOptionalAction,
        default=True,
        help="Run the two Mamba scan directions on separate CUDA streams (default: on).",
    )
    parser.add_argument(
        "--record-gradient-norms", action="store_true",
        help=(
            "On the first training batch of every epoch, record each loss "
            "component's L2 gradient norm over the shared core backbone."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init-checkpoint", type=Path,
        help=(
            "Initialize model weights from a compatible checkpoint while "
            "starting a fresh optimizer, scheduler, history, and epoch count."
        ),
    )
    parser.add_argument(
        "--init-backbone-checkpoint", type=Path,
        help=(
            "Initialize only embedding/input projection/CNN-Mamba/final norm "
            "from a pretraining checkpoint containing backbone_state_dict. "
            "All task-specific branches and heads remain freshly initialized."
        ),
    )
    parser.add_argument("--reference-name", default="RefSeq")
    parser.add_argument("--test-name", default="chr1")
    parser.add_argument(
        "--all-splits-as-train", action="store_true",
        help=(
            "Train a final model on train/val/test together. The epoch count must "
            "already have been selected by an earlier held-out experiment."
        ),
    )
    parser.add_argument(
        "--include-test-in-train",
        action="store_true",
        help=(
            "Merge the test folder into train while retaining the original "
            "validation folder for model selection. No test evaluation is run."
        ),
    )
    parser.add_argument(
        "--training-labels", choices=("eviann", "reference"), default="eviann",
        help=(
            "Supervision for the training split. reference trains on the stored "
            "reference (RefSeq) tracks, e.g. an annotation-quality ceiling; "
            "validation and test always use the reference tracks."
        ),
    )
    parser.add_argument(
        "--isoform-sampling",
        action="store_true",
        help=(
            "Per-isoform datasets (files <chrom>_<strand>_<start>_<k>.npz): each "
            "epoch draws one label version per window position, so an epoch has "
            "as many windows as the union dataset. Other file names are their "
            "own group."
        ),
    )
    parser.add_argument(
        "--quality-order", choices=("hq_first", "lq_first"),
        help=(
            "Visit every training window once per epoch, all high-quality windows "
            "(shuffled) before all low-quality ones, or the reverse. Quality comes "
            "from <split>_window_quality.tsv next to each training split directory "
            "(prepare_droso_per_isoform). Default: plain shuffling."
        ),
    )
    parser.add_argument(
        "--splice-unsupervised-prefixes",
        type=lambda text: tuple(sorted({p.strip() for p in text.split(",") if p.strip()})),
        default=(),
        help=(
            "Comma-separated species prefixes (training file basename before "
            "the first '-', e.g. mouse,chicken) whose windows give no splice-"
            "site supervision; their start/stop and frame/CDS losses are kept. "
            "Training only: validation and test are unchanged. Requires "
            "--mode baseline."
        ),
    )
    args = parser.parse_args()
    if args.quality_order and args.isoform_sampling:
        parser.error("--quality-order and --isoform-sampling are mutually exclusive")
    if args.splice_unsupervised_prefixes and args.mode != "baseline":
        parser.error("--splice-unsupervised-prefixes requires --mode baseline")
    if args.quality_order and args.isoform_sampling:
        parser.error("--quality-order and --isoform-sampling are mutually exclusive")
    if args.all_splits_as_train and args.include_test_in_train:
        parser.error(
            "--all-splits-as-train and --include-test-in-train are mutually exclusive"
        )
    initialization_options = [
        args.resume,
        args.init_checkpoint is not None,
        args.init_backbone_checkpoint is not None,
    ]
    if sum(bool(value) for value in initialization_options) > 1:
        parser.error(
            "--resume, --init-checkpoint, and --init-backbone-checkpoint "
            "are mutually exclusive"
        )
    if args.init_checkpoint is not None and not args.init_checkpoint.is_file():
        parser.error(f"initialization checkpoint not found: {args.init_checkpoint}")
    if (
        args.init_backbone_checkpoint is not None
        and not args.init_backbone_checkpoint.is_file()
    ):
        parser.error(
            "backbone initialization checkpoint not found: "
            f"{args.init_backbone_checkpoint}"
        )
    for name in ("plateau_patience", "stop_patience", "stop_min_epochs"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    if not 0 < args.plateau_factor < 1:
        parser.error("--plateau-factor must be between 0 and 1")
    if min(args.min_lr, args.stop_min_ap_delta, args.stop_min_loss_delta) < 0:
        parser.error("--min-lr and stop deltas must be non-negative")
    if args.stop_patience and args.early_stopping_patience:
        parser.error("--stop-patience and --early-stopping-patience cannot be used together")
    if args.all_splits_as_train and (args.lr_scheduler == "plateau" or args.stop_patience):
        parser.error("plateau scheduling and AP-or-loss stopping require held-out validation")
    if not math.isfinite(args.warmup_epoch_fraction) or args.warmup_epoch_fraction < 0:
        parser.error("--warmup-epoch-fraction must be finite and non-negative")
    if args.snapshot_every_steps < 0 or args.snapshot_start_epoch < 1:
        parser.error("--snapshot-every-steps must be >= 0 and --snapshot-start-epoch >= 1")
    if args.early_stopping_patience < 0:
        parser.error("--early-stopping-patience must be non-negative")
    if args.scheduler_epochs is not None and args.scheduler_epochs <= 0:
        parser.error("--scheduler-epochs must be positive")
    if args.early_stopping_min_delta < 0:
        parser.error("--early-stopping-min-delta must be non-negative")
    if args.backbone_lr_multiplier <= 0:
        parser.error("--backbone-lr-multiplier must be positive")
    if not 0 <= args.freeze_pretrained_layers <= 8:
        parser.error("--freeze-pretrained-layers must be between 0 and 8")
    if args.freeze_pretrained_epochs < 0:
        parser.error("--freeze-pretrained-epochs must be non-negative")
    if bool(args.freeze_pretrained_layers) != bool(args.freeze_pretrained_epochs):
        parser.error(
            "--freeze-pretrained-layers and --freeze-pretrained-epochs must "
            "both be zero or both be positive"
        )
    if args.freeze_pretrained_layers and args.init_backbone_checkpoint is None:
        parser.error("staged freezing requires --init-backbone-checkpoint")
    if not 0 < args.candidate_negative_weight <= 1:
        parser.error("--candidate-negative-weight must be in (0, 1]")
    if not 0 < args.candidate_propensity_negative_weight <= 1:
        parser.error(
            "--candidate-propensity-negative-weight must be in (0, 1]"
        )
    if (
        args.candidate_propensity_negative_weight < 1
        and args.candidate_propensity_root is None
    ):
        parser.error(
            "--candidate-propensity-negative-weight < 1 requires "
            "--candidate-propensity-root"
        )
    if args.frame_dilation < 0:
        parser.error("--frame-dilation must be non-negative")
    if args.phase_aux_weight < 0:
        parser.error("--phase-aux-weight must be non-negative")
    if args.cds_aux_weight < 0:
        parser.error("--cds-aux-weight must be non-negative")
    if args.cds_boundary_radius < 0:
        parser.error("--cds-boundary-radius must be non-negative")
    if args.cds_far_loss_weight < 0:
        parser.error("--cds-far-loss-weight must be non-negative")
    if args.joint_frame_aux_weight < 0:
        parser.error("--joint-frame-aux-weight must be non-negative")
    if args.joint_noncoding_weight < 0:
        parser.error("--joint-noncoding-weight must be non-negative")
    if args.cds_boundary_radius and args.cds_aux_weight <= 0:
        parser.error("--cds-boundary-radius requires --cds-aux-weight > 0")
    if args.joint_frame_aux_weight > 0 and (
        args.phase_aux_weight > 0 or args.cds_aux_weight > 0
    ):
        parser.error(
            "--joint-frame-aux-weight replaces --phase-aux-weight and "
            "--cds-aux-weight; do not enable them together"
        )
    if args.all_splits_as_train and args.early_stopping_patience:
        parser.error("early stopping requires a held-out validation split")
    if args.stride != args.window_size // 2:
        parser.error("this experiment requires stride = window_size / 2")
    center_left = (args.window_size - args.stride) // 2
    center_right = center_left + args.stride
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    output_dir = (args.output_dir or (
        ROOT / f"checkpoints_hsap_eviann_pu_pilot_{args.mode}"
    )).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("eviann_pu_pilot")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(output_dir / "training_log.txt")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(logging.StreamHandler(sys.stdout))

    require_phase = (
        args.phase_aux_weight > 0 or args.joint_frame_aux_weight > 0
    )
    require_cds = (
        args.cds_aux_weight > 0 or args.joint_frame_aux_weight > 0
    )
    if args.start_stop_weight_root is not None:
        args.use_start_stop_weights = True
    if args.all_splits_as_train:
        train_data = PUDataset(
            [args.data_root / name for name in ("train", "val", "test")],
            require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
            require_start_stop_weights=args.use_start_stop_weights,
            start_stop_weight_root=args.start_stop_weight_root,
            propensity_root=args.candidate_propensity_root,
            training_labels=args.training_labels,
            splice_unsupervised_prefixes=args.splice_unsupervised_prefixes,
        )
        val_data = test_data = None
    elif args.include_test_in_train:
        train_data = PUDataset(
            [args.data_root / name for name in ("train", "test")],
            require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
            require_start_stop_weights=args.use_start_stop_weights,
            start_stop_weight_root=args.start_stop_weight_root,
            propensity_root=args.candidate_propensity_root,
            training_labels=args.training_labels,
            splice_unsupervised_prefixes=args.splice_unsupervised_prefixes,
        )
        val_data = PUDataset(
            args.data_root / "val", require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
        )
        test_data = None
    else:
        train_data = PUDataset(
            args.data_root / "train", require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
            require_start_stop_weights=args.use_start_stop_weights,
            start_stop_weight_root=args.start_stop_weight_root,
            propensity_root=args.candidate_propensity_root,
            training_labels=args.training_labels,
            splice_unsupervised_prefixes=args.splice_unsupervised_prefixes,
        )
        val_data = PUDataset(
            args.data_root / "val", require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
        )
        test_data = PUDataset(
            args.data_root / "test", require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
        )
    if args.splice_unsupervised_prefixes:
        matched = {prefix: 0 for prefix in args.splice_unsupervised_prefixes}
        for path in train_data.files:
            prefix = os.path.basename(path).split("-", 1)[0]
            if prefix in matched:
                matched[prefix] += 1
        missing = [prefix for prefix, count in matched.items() if count == 0]
        if missing:
            raise ValueError(
                f"--splice-unsupervised-prefixes {missing} match no training file"
            )
        logger.info(
            "splice supervision disabled for training files: "
            + " ".join(f"{prefix}={count:,}" for prefix, count in matched.items())
            + f" of {len(train_data):,}"
        )
    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs = dict(
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=2 if args.workers > 0 else None,
    )
    if args.quality_order:
        window_quality = load_window_quality(train_data.files)
        train_sampler = QualityOrderSampler(
            window_quality, args.quality_order.split("_", 1)[0], generator
        )
        logger.info(
            f"quality order {args.quality_order}: "
            f"hq={window_quality.count('hq'):,} lq={window_quality.count('lq'):,} windows per epoch"
        )
    elif args.isoform_sampling:
        train_sampler = IsoformGroupSampler(train_data.files, generator)
    else:
        train_sampler = None
    train_dataset = CountedWindows(train_data, args) if args.grad_accum > 1 else train_data
    train_sampler, worker_generator = training_sampler_and_generator(
        train_dataset, train_sampler, generator, args.seed, args.workers
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size, sampler=train_sampler, shuffle=False,
        generator=worker_generator,
        drop_last=True, **loader_kwargs,
    )
    val_loader = None if val_data is None else DataLoader(
        val_data, batch_size=args.batch_size * 2, shuffle=False, **loader_kwargs
    )
    test_loader = None if test_data is None else DataLoader(
        test_data, batch_size=args.batch_size * 2, shuffle=False, **loader_kwargs
    )
    gradient_probe = None
    gradient_probe_file = None
    if args.record_gradient_norms:
        probe_data = PUDataset(
            args.data_root / "train",
            require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
            require_start_stop_weights=args.use_start_stop_weights,
            start_stop_weight_root=args.start_stop_weight_root,
            propensity_root=args.candidate_propensity_root,
            training_labels=args.training_labels,
            splice_unsupervised_prefixes=args.splice_unsupervised_prefixes,
        )
        for probe_index in range(len(probe_data)):
            # A splice-masked window would make the splice gradient norm 0.
            if probe_data.splice_unsupervised(probe_data.files[probe_index]):
                continue
            candidate = probe_data[probe_index]
            phase_bases = int(candidate[8].sum()) if require_phase else 1
            cds_index = 11 if require_phase else 7
            cds_classes = (
                int(torch.unique(candidate[cds_index]).numel())
                if args.cds_aux_weight > 0 else 2
            )
            boundary_bases = (
                int(candidate[cds_index + 2].sum())
                if args.cds_boundary_radius else 1
            )
            if phase_bases > 100 and cds_classes == 2 and boundary_bases > 0:
                gradient_probe = candidate
                gradient_probe_file = probe_data.files[probe_index]
                break
        if gradient_probe is None:
            raise RuntimeError(
                "could not find a fixed gradient probe with phase labels and "
                "both CDS classes"
            )

    model = SpliceMamba(
        d_model=192,
        d_state=64,
        n_layers=8,
        dropout=args.dropout,
        architecture=args.architecture,
        cnn_kernel_size=args.cnn_kernel_size,
        frame_dilation=args.frame_dilation,
        phase_auxiliary=args.phase_aux_weight > 0,
        cds_auxiliary=args.cds_aux_weight > 0,
        joint_frame_auxiliary=args.joint_frame_aux_weight > 0,
    ).to(device)
    model.gradient_checkpointing = args.gradient_checkpointing
    model.set_concurrent_directions(args.concurrent_directions)
    initialize_like_original(model)
    backbone_prefixes = (
        "embedding.", "input_proj.", "layers.", "norms.", "final_norm.",
    )
    initialization = None
    if args.init_checkpoint is not None:
        initialized_from = load_weights_checkpoint(args.init_checkpoint)
        model.load_state_dict(initialized_from["model_state_dict"], strict=True)
        initialization = {
            "checkpoint": str(args.init_checkpoint.resolve()),
            "source_epoch": int(initialized_from["epoch"]),
            "source_best_validation_mean_AP": initialized_from.get(
                "best_validation_mean_AP"
            ),
            "loaded": "model_state_dict_only",
            "optimizer": "fresh",
            "scheduler": "fresh",
            "history": "fresh",
        }
    elif args.init_backbone_checkpoint is not None:
        initialized_from = torch.load(
            args.init_backbone_checkpoint, map_location="cpu", weights_only=False
        )
        if "backbone_state_dict" not in initialized_from:
            raise KeyError(
                f"{args.init_backbone_checkpoint} has no backbone_state_dict"
            )
        backbone_state = initialized_from["backbone_state_dict"]
        current_state = model.state_dict()
        expected = {
            name for name in current_state if name.startswith(backbone_prefixes)
        }
        supplied = set(backbone_state)
        if supplied != expected:
            raise RuntimeError(
                "pretrained backbone key mismatch: "
                f"missing={sorted(expected - supplied)} "
                f"unexpected={sorted(supplied - expected)}"
            )
        shape_mismatch = {
            name: (tuple(backbone_state[name].shape), tuple(current_state[name].shape))
            for name in expected
            if backbone_state[name].shape != current_state[name].shape
        }
        if shape_mismatch:
            raise RuntimeError(
                f"pretrained backbone shape mismatch: {shape_mismatch}"
            )
        incompatible = model.load_state_dict(backbone_state, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"unexpected backbone keys: {incompatible.unexpected_keys}"
            )
        initialization = {
            "checkpoint": str(args.init_backbone_checkpoint.resolve()),
            "source_schema": initialized_from.get("schema"),
            "source_epoch": int(initialized_from["epoch"]),
            "source_best_validation_loss": initialized_from.get(
                "best_validation_loss"
            ),
            "loaded": "shared_backbone_state_dict_only",
            "loaded_parameter_keys": len(backbone_state),
            "task_heads": "fresh",
            "optimizer": "fresh",
            "scheduler": "fresh",
            "history": "fresh",
        }
    excluded_from_shared = (
        "splice_head.", "start_stop_head.", "phase_head.", "cds_head.",
        "joint_frame_head.", "frame_branch.",
    )
    shared_backbone_parameters = tuple(
        parameter for name, parameter in model.named_parameters()
        if not name.startswith(excluded_from_shared)
    )
    shared_backbone_parameter_count = sum(
        parameter.numel() for parameter in shared_backbone_parameters
    )
    parameter_groups = {
        (False, True): [],
        (False, False): [],
        (True, True): [],
        (True, False): [],
    }
    for name, parameter in model.named_parameters():
        is_backbone = name.startswith(backbone_prefixes)
        use_decay = not (
            name.endswith(".bias") or "norm" in name.lower()
            or "embedding" in name.lower()
        )
        parameter_groups[(is_backbone, use_decay)].append(parameter)
    optimizer_groups = []
    for (is_backbone, use_decay), parameters in parameter_groups.items():
        if not parameters:
            continue
        multiplier = args.backbone_lr_multiplier if is_backbone else 1.0
        optimizer_groups.append({
            "params": parameters,
            "weight_decay": args.weight_decay if use_decay else 0.0,
            "lr": args.lr * multiplier,
            "lr_multiplier": multiplier,
            "group_name": (
                ("backbone" if is_backbone else "head")
                + ("_decay" if use_decay else "_no_decay")
            ),
        })
    optimizer = torch.optim.AdamW(
        optimizer_groups, lr=args.lr, betas=(0.9, 0.95),
    )
    frozen_prefixes = (
        ("embedding.", "input_proj.") + tuple(
            prefix
            for layer_index in range(args.freeze_pretrained_layers)
            for prefix in (f"layers.{layer_index}.", f"norms.{layer_index}.")
        )
        if args.freeze_pretrained_layers else ()
    )
    frozen_parameters = tuple(
        (name, parameter) for name, parameter in model.named_parameters()
        if frozen_prefixes and name.startswith(frozen_prefixes)
    )
    frozen_parameter_count = sum(
        parameter.numel() for _, parameter in frozen_parameters
    )
    global AMP_DTYPE
    AMP_DTYPE = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = GradScaler(enabled=args.amp and args.amp_dtype == "fp16")
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    scheduler_epochs = args.scheduler_epochs or args.epochs
    scheduler_steps = scheduler_epochs * steps_per_epoch
    warmup = math.ceil(args.warmup_epoch_fraction * steps_per_epoch)

    plateau = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=args.plateau_factor,
        patience=args.plateau_patience, threshold=1e-4, threshold_mode="abs",
        min_lr=[args.min_lr * group.get("lr_multiplier", 1.0) for group in optimizer.param_groups],
    ) if args.lr_scheduler == "plateau" else None)
    plateau_base_lr = args.lr

    def scheduled_lr(step):
        if plateau is not None:
            return plateau_base_lr * min((step + 1) / max(warmup, 1), 1.0)
        return cosine_learning_rate(step, args.lr, scheduler_steps, warmup)

    def run_config():
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        } | {
            "data_root": str(args.data_root), "output_dir": str(output_dir),
            "init_checkpoint": (
                None if args.init_checkpoint is None
                else str(args.init_checkpoint.resolve())
            ),
            "init_backbone_checkpoint": (
                None if args.init_backbone_checkpoint is None
                else str(args.init_backbone_checkpoint.resolve())
            ),
            "initialization": initialization,
            "d_model": 192, "d_state": 64, "n_layers": 8, "dropout": args.dropout,
            "regime": "chrxtrain" if args.include_test_in_train else "heldout",
        }

    snapshot_dir = output_dir / "step_snapshots"

    def maybe_save_snapshot(epoch, step, lr):
        """Weights-only checkpoint every --snapshot-every-steps optimizer steps."""
        if (args.snapshot_every_steps <= 0 or epoch < args.snapshot_start_epoch
                or step % args.snapshot_every_steps):
            return
        snapshot_dir.mkdir(exist_ok=True)
        path = snapshot_dir / f"step_{step:08d}.pt"
        temporary = path.with_suffix(".pt.tmp")
        torch.save({
            "format": "cnn_mamba_step_snapshot_v1",
            "epoch": epoch,
            "optimizer_step": step,
            "learning_rate": lr,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": run_config(),
        }, temporary)
        temporary.replace(path)

    history, best_score, optimizer_step, start_epoch = [], -1.0, 0, 1
    epochs_without_improvement = 0
    last_checkpoint = output_dir / "last_model.pt"
    if args.resume and last_checkpoint.exists():
        saved = load_weights_checkpoint(last_checkpoint)
        restored_lr = restore_lr_scheduler(saved, args.lr_scheduler, plateau)
        if plateau is not None:
            plateau_base_lr = restored_lr
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        if args.amp and "scaler_state_dict" in saved:
            scaler.load_state_dict(saved["scaler_state_dict"])
        restore_rng_state(saved, generator, worker_generator, args.seed, logger)
        history = saved.get("history", [])
        saved_best = saved.get("best_validation_mean_AP")
        best_score = float(
            saved_best if saved_best is not None else max(
                (row.get("mean_AP", -1.0) for row in history if row.get("mean_AP") is not None),
                default=-1.0,
            )
        )
        epochs_without_improvement = int(saved.get("epochs_without_improvement", 0))
        optimizer_step = int(saved.get("optimizer_step", saved["epoch"] * steps_per_epoch))
        start_epoch = int(saved["epoch"]) + 1

    logger.info(
        f"mode={args.mode} device={torch.cuda.get_device_name(0)} train={len(train_data):,} "
        f"isoform_sampling={args.isoform_sampling} quality_order={args.quality_order} "
        f"training_labels={args.training_labels} "
        f"train_per_epoch={len(train_sampler) if train_sampler is not None else len(train_data):,} "
        f"val={len(val_data) if val_data is not None else 0:,} "
        f"test={len(test_data) if test_data is not None else 0:,} epochs={args.epochs} "
        f"scheduler_epochs={scheduler_epochs} scheduler_steps={scheduler_steps} "
        f"lr={args.lr:g} warmup_steps={warmup} "
        f"start_epoch={start_epoch} early_stopping_patience={args.early_stopping_patience} "
        f"early_stopping_min_delta={args.early_stopping_min_delta:g} "
        f"candidate_negative_weight={args.candidate_negative_weight:g} "
        f"candidate_propensity_root={args.candidate_propensity_root} "
        f"candidate_propensity_negative_weight="
        f"{args.candidate_propensity_negative_weight:g} "
        f"use_start_stop_weights={args.use_start_stop_weights} "
        f"frame_dilation={args.frame_dilation} phase_aux_weight={args.phase_aux_weight:g} "
        f"cds_aux_weight={args.cds_aux_weight:g} "
        f"cds_boundary_radius={args.cds_boundary_radius} "
        f"cds_far_loss_weight={args.cds_far_loss_weight:g} "
        f"joint_frame_aux_weight={args.joint_frame_aux_weight:g} "
        f"joint_noncoding_weight={args.joint_noncoding_weight:g} "
        f"backbone_lr_multiplier={args.backbone_lr_multiplier:g} "
        f"freeze_pretrained_layers={args.freeze_pretrained_layers} "
        f"freeze_pretrained_epochs={args.freeze_pretrained_epochs} "
        f"frozen_parameter_count={frozen_parameter_count:,} "
        f"record_gradient_norms={args.record_gradient_norms} "
        f"shared_backbone_parameters={shared_backbone_parameter_count:,} "
        f"gradient_probe={gradient_probe_file}"
    )
    if initialization is not None:
        logger.info(
            f"initialized {initialization['loaded']} from "
            f"{initialization['checkpoint']} epoch={initialization['source_epoch']}; "
            "optimizer/scheduler/history start fresh"
        )

    def measure_gradient_probe(epoch, use_ignore):
        cuda_device_index = (
            device.index if device.index is not None
            else torch.cuda.current_device()
        )
        with torch.random.fork_rng(devices=[cuda_device_index]):
            torch.manual_seed(args.seed + epoch)
            torch.cuda.manual_seed_all(args.seed + epoch)
            probe_batch = tuple(
                tensor.unsqueeze(0).to(device, non_blocking=True)
                for tensor in gradient_probe
            )
            probe_sequence = probe_batch[0]
            with autocast("cuda", enabled=args.amp, dtype=AMP_DTYPE):
                probe_outputs = model(
                    probe_sequence,
                    return_phase=args.phase_aux_weight > 0,
                    return_cds=args.cds_aux_weight > 0,
                    return_joint_frame=args.joint_frame_aux_weight > 0,
                )
                probe_splice, probe_ss = probe_outputs[:2]
                probe_output_index = 2
                if args.phase_aux_weight > 0:
                    probe_phase = probe_outputs[probe_output_index]
                    probe_output_index += 1
                    probe_phase_loss = masked_phase_loss(
                        probe_phase, probe_batch[7], probe_batch[8]
                    )
                else:
                    probe_phase_loss = probe_splice.sum() * 0.0
                cds_index = 11 if args.phase_aux_weight > 0 else 7
                if args.cds_aux_weight > 0:
                    probe_cds = probe_outputs[probe_output_index]
                    probe_output_index += 1
                    if args.cds_boundary_radius:
                        probe_cds_loss = boundary_weighted_cds_loss(
                            probe_cds, probe_batch[cds_index],
                            probe_batch[cds_index + 2],
                            args.cds_far_loss_weight,
                        )
                    else:
                        probe_cds_loss = F.cross_entropy(
                            probe_cds.reshape(-1, 2),
                            probe_batch[cds_index].reshape(-1),
                        )
                else:
                    probe_cds_loss = probe_splice.sum() * 0.0
                if args.joint_frame_aux_weight > 0:
                    probe_joint = probe_outputs[probe_output_index]
                    probe_joint_loss = group_balanced_joint_frame_loss(
                        probe_joint, probe_batch[7], probe_batch[8],
                        probe_batch[11], args.joint_noncoding_weight,
                        probe_batch[13],
                    )
                else:
                    probe_joint_loss = probe_splice.sum() * 0.0
                probe_splice_loss = candidate_loss(
                    probe_splice, probe_batch[1], probe_sequence, "splice",
                    probe_batch[3] if use_ignore or args.splice_unsupervised_prefixes else None,
                    args.candidate_negative_weight,
                    probe_batch[-2] if args.candidate_propensity_root else None,
                    args.candidate_propensity_negative_weight,
                )
                probe_ss_loss = candidate_loss(
                    probe_ss, probe_batch[2], probe_sequence, "start_stop",
                    probe_batch[4] if use_ignore else None,
                    args.candidate_negative_weight,
                    probe_batch[-1] if args.candidate_propensity_root else None,
                    args.candidate_propensity_negative_weight,
                    probe_batch[-3 if args.candidate_propensity_root else -1]
                    if args.use_start_stop_weights else None,
                )
            component_losses = (
                ("splice", probe_splice_loss, args.splice_loss_weight),
                ("start_stop", probe_ss_loss, 1.0),
                ("phase", probe_phase_loss, args.phase_aux_weight),
                ("cds", probe_cds_loss, args.cds_aux_weight),
                (
                    "joint_frame", probe_joint_loss,
                    args.joint_frame_aux_weight,
                ),
            )
            norms = {}
            for index, (name, component_loss, weight) in enumerate(
                component_losses
            ):
                raw_norm = shared_backbone_gradient_norm(
                    component_loss, shared_backbone_parameters,
                    retain_graph=index < len(component_losses) - 1,
                )
                norms[name] = {
                    "raw": raw_norm,
                    "weight": float(weight),
                    "weighted": abs(float(weight)) * raw_norm,
                    "backward_scaled": (
                        abs(float(weight)) * raw_norm / args.grad_accum
                    ),
                }
        return norms

    run_start = time.time()
    early_stopped = (
        args.early_stopping_patience > 0
        and epochs_without_improvement >= args.early_stopping_patience
    )
    if args.stop_patience and history:
        early_stopped = ap_or_loss_stop_decision(
            history, args.stop_patience, args.stop_min_epochs,
            args.stop_min_ap_delta, args.stop_min_loss_delta,
        )["stop"]
    stopped_epoch = int(history[-1]["epoch"]) if early_stopped else None
    if early_stopped:
        logger.info(
            f"Run already early-stopped at epoch {stopped_epoch}; "
            "skipping additional training"
        )
    epoch_iterator = () if early_stopped else range(start_epoch, args.epochs + 1)
    for epoch in epoch_iterator:
        freeze_active = epoch <= args.freeze_pretrained_epochs
        for _, parameter in frozen_parameters:
            parameter.requires_grad_(not freeze_active)
        if frozen_parameters:
            logger.info(
                f"epoch={epoch} staged_freeze_active={freeze_active} "
                f"frozen_parameters={frozen_parameter_count:,}"
            )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = {
            "loss": 0.0, "splice": 0.0, "ss": 0.0,
            "phase": 0.0, "cds": 0.0, "joint_frame": 0.0,
        }
        accumulated = 0
        epoch_gradient_norms = None
        epoch_start = time.time()
        for batch_index, (batch, scales) in enumerate(training_batches(
            train_loader, args.grad_accum
        ), 1):
            sequence, splice_labels, ss_labels, splice_ignore, ss_ignore = (
                tensor.to(device, non_blocking=True) for tensor in batch[:5]
            )
            if args.candidate_propensity_root is not None:
                splice_propensity = batch[-2].to(device, non_blocking=True)
                ss_propensity = batch[-1].to(device, non_blocking=True)
            else:
                splice_propensity = ss_propensity = None
            ss_candidate_weights = (
                batch[-3 if args.candidate_propensity_root is not None else -1].to(
                    device, non_blocking=True
                )
                if args.use_start_stop_weights else None
            )
            lr = scheduled_lr(optimizer_step)
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_multiplier", 1.0)
            use_ignore = args.mode == "ignore"
            if args.record_gradient_norms and batch_index == 1:
                epoch_gradient_norms = measure_gradient_probe(epoch, use_ignore)
                torch.cuda.empty_cache()
                logger.info(
                    f"epoch={epoch} shared-backbone gradient norms (weighted): "
                    + " ".join(
                        f"{name}={values['weighted']:.6g}"
                        for name, values in epoch_gradient_norms.items()
                    )
                )
            with autocast("cuda", enabled=args.amp, dtype=AMP_DTYPE):
                if (
                    args.phase_aux_weight > 0 or args.cds_aux_weight > 0
                    or args.joint_frame_aux_weight > 0
                ):
                    outputs = model(
                        sequence, return_phase=args.phase_aux_weight > 0,
                        return_cds=args.cds_aux_weight > 0,
                        return_joint_frame=args.joint_frame_aux_weight > 0,
                    )
                    splice_logits, ss_logits = outputs[:2]
                    output_index = 2
                else:
                    splice_logits, ss_logits = model(sequence)
                    outputs = None
                    output_index = 2
                if args.phase_aux_weight > 0:
                    phase_logits = outputs[output_index]
                    output_index += 1
                    phase_labels = batch[7].to(device, non_blocking=True)
                    phase_mask = batch[8].to(device, non_blocking=True)
                    phase_loss = masked_phase_loss(
                        phase_logits, phase_labels, phase_mask
                    )
                else:
                    phase_loss = splice_logits.sum() * 0.0
                if args.cds_aux_weight > 0:
                    cds_logits = outputs[output_index]
                    output_index += 1
                    cds_index = 11 if args.phase_aux_weight > 0 else 7
                    cds_labels = batch[cds_index].to(device, non_blocking=True)
                    if args.cds_boundary_radius:
                        cds_boundary = batch[cds_index + 2].to(
                            device, non_blocking=True
                        )
                        cds_loss = boundary_weighted_cds_loss(
                            cds_logits, cds_labels, cds_boundary,
                            args.cds_far_loss_weight,
                        )
                    else:
                        cds_loss = F.cross_entropy(
                            cds_logits.reshape(-1, 2), cds_labels.reshape(-1)
                        )
                else:
                    cds_loss = splice_logits.sum() * 0.0
                if args.joint_frame_aux_weight > 0:
                    joint_logits = outputs[output_index]
                    joint_frame_loss = group_balanced_joint_frame_loss(
                        joint_logits,
                        batch[7].to(device, non_blocking=True),
                        batch[8].to(device, non_blocking=True),
                        batch[11].to(device, non_blocking=True),
                        args.joint_noncoding_weight * scales["noncoding"],
                        batch[13].to(device, non_blocking=True),
                        scales["coding"],
                    )
                else:
                    joint_frame_loss = splice_logits.sum() * 0.0
                splice_loss = scales["splice"] * candidate_loss(
                    splice_logits, splice_labels, sequence, "splice",
                    splice_ignore if use_ignore or args.splice_unsupervised_prefixes else None,
                    args.candidate_negative_weight,
                    splice_propensity,
                    args.candidate_propensity_negative_weight,
                )
                ss_loss = scales["start_stop"] * candidate_loss(
                    ss_logits, ss_labels, sequence, "start_stop",
                    ss_ignore if use_ignore else None,
                    args.candidate_negative_weight,
                    ss_propensity,
                    args.candidate_propensity_negative_weight,
                    ss_candidate_weights,
                )
                loss = (
                    args.splice_loss_weight * splice_loss + ss_loss
                    + args.phase_aux_weight * phase_loss
                    + args.cds_aux_weight * cds_loss
                    + args.joint_frame_aux_weight * joint_frame_loss
                )
            if not torch.isfinite(loss):
                logger.warning(
                    f"non-finite loss at epoch={epoch} batch={batch_index}; "
                    "clearing gradients and skipping batch"
                )
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
                continue
            scaled = loss / args.grad_accum
            (scaler.scale(scaled) if args.amp else scaled).backward()
            accumulated += 1
            if accumulated == args.grad_accum:
                if args.amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if args.amp:
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
                optimizer_step += 1
                maybe_save_snapshot(epoch, optimizer_step, lr)
            totals["loss"] += float(loss.item())
            totals["splice"] += float(splice_loss.item())
            totals["ss"] += float(ss_loss.item())
            totals["phase"] += float(phase_loss.item())
            totals["cds"] += float(cds_loss.item())
            totals["joint_frame"] += float(joint_frame_loss.item())
            if batch_index % 500 == 0:
                logger.info(
                    f"epoch={epoch} batch={batch_index:,}/{len(train_loader):,} "
                    f"loss={totals['loss']/batch_index:.5f} lr={lr:.2e}"
                )
        if accumulated:
            if args.amp:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if args.amp:
                scaler.step(optimizer); scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            maybe_save_snapshot(epoch, optimizer_step, lr)

        if args.all_splits_as_train:
            metrics, validation_losses = None, None
        else:
            metrics, validation_losses = evaluate(
                model, val_loader, device, args.amp, center_left, center_right,
                args.splice_loss_weight,
                args.phase_aux_weight,
                args.cds_aux_weight,
                args.cds_boundary_radius,
                args.cds_far_loss_weight,
                args.joint_frame_aux_weight,
                args.joint_noncoding_weight,
            )
        mean_ap = None if metrics is None else sum(
            metrics[name]["AP"]
            for name in ("donor", "acceptor", "start", "stop")
        ) / 4
        row = {
            "epoch": epoch,
            "train_loss": totals["loss"] / len(train_loader),
            "train_splice_loss": totals["splice"] / len(train_loader),
            "train_start_stop_loss": totals["ss"] / len(train_loader),
            "train_phase_loss": totals["phase"] / len(train_loader),
            "train_cds_loss": totals["cds"] / len(train_loader),
            "train_joint_frame_loss": (
                totals["joint_frame"] / len(train_loader)
            ),
            "validation_loss": None if validation_losses is None else validation_losses["loss"],
            "validation_splice_loss": (
                None if validation_losses is None else validation_losses["splice_loss"]
            ),
            "validation_start_stop_loss": (
                None if validation_losses is None else validation_losses["start_stop_loss"]
            ),
            "validation_phase_loss": (
                None if validation_losses is None else validation_losses["phase_loss"]
            ),
            "validation_cds_loss": (
                None if validation_losses is None else validation_losses["cds_loss"]
            ),
            "validation_joint_frame_loss": (
                None if validation_losses is None
                else validation_losses["joint_frame_loss"]
            ),
            "validation_cds": (
                None if metrics is None else metrics.get("cds")
            ),
            "validation_joint_cds": (
                None if metrics is None else metrics.get("joint_cds")
            ),
            "train_shared_backbone_gradient_norms": epoch_gradient_norms,
            "shared_backbone_parameter_count": shared_backbone_parameter_count,
            "backbone_learning_rate": lr * args.backbone_lr_multiplier,
            "head_learning_rate": lr,
            "staged_freeze_active": freeze_active,
            "frozen_pretrained_parameter_count": (
                frozen_parameter_count if freeze_active else 0
            ),
            "gradient_probe_file": gradient_probe_file,
            "validation_reference": metrics,
            "mean_AP": mean_ap,
            "epoch_seconds": time.time() - epoch_start,
        }
        history.append(row)
        improved = (
            metrics is None
            or mean_ap > best_score + args.early_stopping_min_delta
        )
        if metrics is not None:
            if improved:
                best_score = mean_ap
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        if plateau is not None and metrics is not None and optimizer_step >= warmup:
            before = [group["lr"] for group in optimizer.param_groups]
            plateau.step(mean_ap)
            reduced = any(group["lr"] < old for group, old in zip(optimizer.param_groups, before))
            if reduced:
                plateau_base_lr = max(args.min_lr, plateau_base_lr * args.plateau_factor)
            row["plateau_lr_reduced"] = reduced
            row["next_base_learning_rate"] = plateau_base_lr
            logger.info(f"plateau: reduced={reduced} next_base_lr={plateau_base_lr:.3g}")
        if metrics is not None and args.stop_patience:
            row["ap_or_loss_stop"] = ap_or_loss_stop_decision(
                history, args.stop_patience, args.stop_min_epochs,
                args.stop_min_ap_delta, args.stop_min_loss_delta,
            )
            logger.info(f"AP-or-loss stop check: {row['ap_or_loss_stop']}")
        if metrics is None:
            logger.info(
                f"Epoch {epoch}: train loss={row['train_loss']:.5f}; "
                "no held-out evaluation (final all-chromosome training)"
            )
        else:
            logger.info(
                f"Epoch {epoch}: train loss={row['train_loss']:.5f}; "
                f"validation loss={row['validation_loss']:.5f}; "
                f"mean {args.reference_name} AP={mean_ap:.4f}\n    "
                + format_metrics(metrics).replace("\n", "\n    ")
            )
            if "cds" in metrics:
                cds = metrics["cds"]
                logger.info(
                    f"    CDS AP={cds['AP']:.4f} F1={cds['F1']:.4f} "
                    f"P={cds['P']:.4f} R={cds['R']:.4f} "
                    f"thr={cds['threshold']:.4f}"
                )
            if "joint_cds" in metrics:
                joint_cds = metrics["joint_cds"]
                logger.info(
                    f"    Joint CDS AP={joint_cds['AP']:.4f} "
                    f"F1={joint_cds['F1']:.4f} "
                    f"P={joint_cds['P']:.4f} R={joint_cds['R']:.4f} "
                    f"thr={joint_cds['threshold']:.4f}"
                )
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "plateau_scheduler_state_dict": None if plateau is None else plateau.state_dict(),
            "plateau_base_lr": plateau_base_lr,
            "scaler_state_dict": scaler.state_dict(),
            "data_generator_state": generator.get_state(),
            "worker_generator_state": worker_generator.get_state(),
            "cpu_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "optimizer_step": optimizer_step,
            "history": history,
            "mean_AP": mean_ap,
            "best_validation_mean_AP": None if metrics is None else best_score,
            "epochs_without_improvement": epochs_without_improvement,
            "config": run_config(),
        }
        torch.save(checkpoint, output_dir / "last_model.pt")
        epoch_dir = output_dir / "epoch_checkpoints"
        epoch_dir.mkdir(exist_ok=True)
        epoch_width = max(3, len(str(args.epochs)))
        torch.save(checkpoint, epoch_dir / f"epoch_{epoch:0{epoch_width}d}.pt")
        if improved:
            torch.save(checkpoint, output_dir / "best_model.pt")
        if (
            metrics is not None
            and args.early_stopping_patience > 0
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            early_stopped = True
            stopped_epoch = epoch
            logger.info(
                f"Early stopping at epoch {epoch}: no validation mean-AP "
                f"improvement > {args.early_stopping_min_delta:g} for "
                f"{epochs_without_improvement} consecutive epochs; "
                f"best={best_score:.6f}"
            )
            break

        if row.get("ap_or_loss_stop", {}).get("stop"):
            early_stopped = True
            stopped_epoch = epoch
            logger.info(f"AP-or-loss early stopping at epoch {epoch}")
            break

    test_metrics = None
    test_losses = None
    if test_loader is not None:
        saved = load_weights_checkpoint(output_dir / "best_model.pt")
        model.load_state_dict(saved["model_state_dict"])
        model.to(device)
        test_metrics, test_losses = evaluate(
            model, test_loader, device, args.amp, center_left, center_right,
            args.splice_loss_weight,
            args.phase_aux_weight,
            args.cds_aux_weight,
            args.cds_boundary_radius,
            args.cds_far_loss_weight,
            args.joint_frame_aux_weight,
            args.joint_noncoding_weight,
        )
    result = {
        "mode": args.mode,
        "best_validation_mean_AP": None if args.all_splits_as_train else best_score,
        "history": history,
        "test_reference": test_metrics,
        "test_losses": test_losses,
        "early_stopped": early_stopped,
        "stopped_epoch": stopped_epoch,
        "epochs_without_improvement": epochs_without_improvement,
        "elapsed_seconds": time.time() - run_start,
    }
    (output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    if test_metrics is not None:
        logger.info(f"{args.test_name} {args.reference_name}\n" + format_metrics(test_metrics))
    logger.info(f"finished in {(time.time() - run_start)/3600:.2f} h")


if __name__ == "__main__":
    main()
