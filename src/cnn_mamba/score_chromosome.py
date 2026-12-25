#!/usr/bin/env python3
"""Shared chromosome inference and the site-only scoring CLI."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pysam
import torch

from .model import model_from_checkpoint


def add_precision_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--precision", choices=("fp32", "bf16"), default="bf16",
        help="Forward-pass precision (default: bf16); bf16 uses CUDA autocast.",
    )


def forward_precision(precision: str):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16")


def check_complete_precision(output_dir: Path, precision: str) -> bool:
    if not (output_dir / ".complete.json").is_file():
        return False
    metadata = json.loads((output_dir / "metadata.json").read_text())
    previous = metadata.get("precision", "fp32")
    if previous != precision:
        raise SystemExit(
            f"{output_dir} is complete at precision {previous}, not {precision}; "
            "use another output directory"
        )
    return True


def site_probabilities(logits: torch.Tensor) -> np.ndarray:
    return logits.float().softmax(-1).cpu().numpy()


ENCODE = np.full(256, 4, dtype=np.uint8)
for _base, _value in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
    ENCODE[ord(_base)] = _value
A, C, G, T = 0, 1, 2, 3
TASKS = ("donor", "acceptor", "start", "stop")
LENGTHS = {"donor": 2, "acceptor": 2, "start": 3, "stop": 3}


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    except Exception:
        Path(name).unlink(missing_ok=True)
        raise


def encode(text: str):
    return ENCODE[np.frombuffer(text.encode("ascii"), dtype=np.uint8)]


def masks(sequence):
    donor = np.zeros(len(sequence), dtype=bool)
    acceptor = np.zeros(len(sequence), dtype=bool)
    start = np.zeros(len(sequence), dtype=bool)
    stop = np.zeros(len(sequence), dtype=bool)
    donor[:-1] = (sequence[:-1] == G) & (sequence[1:] == T)
    acceptor[:-1] = (sequence[:-1] == A) & (sequence[1:] == G)
    start[:-2] = (sequence[:-2] == A) & (sequence[1:-1] == T) & (sequence[2:] == G)
    x0, x1, x2 = sequence[:-2], sequence[1:-1], sequence[2:]
    stop[:-2] = ((x0 == T) & (x1 == A) & ((x2 == A) | (x2 == G))) | ((x0 == T) & (x1 == G) & (x2 == A))
    return {"donor": donor, "acceptor": acceptor, "start": start, "stop": stop}


def count_candidates(fasta, chrom, length, chunk=5_000_000):
    counts = {name: 0 for name in TASKS}
    for start in range(0, length, chunk):
        end = min(length, start + chunk)
        sequence = encode(fasta.fetch(chrom, start, min(length, end + 2)).upper())
        local = masks(sequence)
        for name in TASKS:
            counts[name] += int(local[name][:end-start].sum())
    return counts


def keep_bounds(index, number, window, stride):
    flank = (window - stride) // 2
    if number == 1:
        return 0, window
    if index == 0:
        return 0, window - flank
    if index == number - 1:
        return flank, window
    return flank, window - flank


class SiteScoreWriter:
    """Store every canonical plus-strand candidate's probability from scored windows."""

    def __init__(self, output_dir: Path, fasta, chrom: str, chrom_len: int, save_log_probs=False):
        self.output_dir = output_dir
        self.chrom_len = chrom_len
        self.save_log_probs = save_log_probs
        self.counts = count_candidates(fasta, chrom, chrom_len)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.arrays = {}
        for name, count in self.counts.items():
            self.arrays[name] = {
                "positions": np.lib.format.open_memmap(output_dir / f"{name}_positions0.npy", mode="w+", dtype=np.uint32, shape=(count,)),
                "scores": np.lib.format.open_memmap(output_dir / f"{name}_scores.npy", mode="w+", dtype=np.float32, shape=(count,)),
            }
            if save_log_probs:
                self.arrays[name]["log_probs"] = np.lib.format.open_memmap(output_dir / f"{name}_log_probs.npy", mode="w+", dtype=np.float32, shape=(count, 3))
        self.arrays["stop"]["motif_code"] = np.lib.format.open_memmap(output_dir / "stop_motif_codes.npy", mode="w+", dtype=np.uint8, shape=(self.counts["stop"],))
        self.offsets = {name: 0 for name in TASKS}

    def add_batch(self, encoded, splice_logits, start_stop_logits, owned):
        splice = site_probabilities(splice_logits)
        start_stop = site_probabilities(start_stop_logits)
        if self.save_log_probs:
            splice_log = splice_logits.float().log_softmax(-1).cpu().numpy()
            start_stop_log = start_stop_logits.float().log_softmax(-1).cpu().numpy()
        for i, start, left, right in owned:
            self.add(start, encoded[i], splice[i], start_stop[i], left, right,
                     splice_log[i] if self.save_log_probs else None,
                     start_stop_log[i] if self.save_log_probs else None)

    def add(self, start, sequence, splice, start_stop, left, right, splice_log=None, start_stop_log=None):
        """Write one window's owned [left, right) candidates; probabilities are (length, 3)."""
        local_masks = masks(sequence)
        for name in TASKS:
            valid_right = min(right, self.chrom_len - start - LENGTHS[name] + 1)
            if valid_right <= left:
                continue
            positions = np.flatnonzero(local_masks[name][left:valid_right]) + left
            count = len(positions)
            if not count:
                continue
            destination = slice(self.offsets[name], self.offsets[name] + count)
            self.arrays[name]["positions"][destination] = start + positions
            probs = splice if name in ("donor", "acceptor") else start_stop
            cls = 1 if name in ("donor", "start") else 2
            self.arrays[name]["scores"][destination] = probs[positions, cls]
            if self.save_log_probs:
                log_probs = splice_log if name in ("donor", "acceptor") else start_stop_log
                self.arrays[name]["log_probs"][destination] = log_probs[positions]
            if name == "stop":
                middle, last = sequence[positions + 1], sequence[positions + 2]
                self.arrays[name]["motif_code"][destination] = np.where(middle == G, 2, np.where(last == G, 1, 0)).astype(np.uint8)
            self.offsets[name] += count

    def finish(self, metadata: dict) -> None:
        for name in TASKS:
            if self.offsets[name] != self.counts[name]:
                raise RuntimeError(f"{name}: wrote {self.offsets[name]}, expected {self.counts[name]}")
            for array in self.arrays[name].values():
                array.flush()
        metadata = metadata | {"candidate_counts": self.counts, "written_counts": self.offsets}
        atomic_json(self.output_dir / "metadata.json", metadata)
        atomic_json(self.output_dir / ".complete.json", {"schema": "droso_score_complete_v1", "counts": self.offsets})


def site_metadata(checkpoint, checkpoint_path: Path, fasta_path: Path, display_chrom: str,
                  chrom: str, chrom_len: int, window: int, stride: int, started: float,
                  *, precision: str, save_log_probs=False) -> dict:
    return {
        "precision": precision,
        "schema": "droso_chrx_all_candidate_scores_v1", "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_step": checkpoint["optimizer_step"],
        "checkpoint_epoch": (
            int(checkpoint["epoch"]) if checkpoint.get("epoch") is not None else None
        ),
        "fasta": str(fasta_path.resolve()), "chromosome": display_chrom,
        "fasta_sequence_name": chrom, "chromosome_length": chrom_len,
        "strand": "+", "window_size": window, "stride": stride,
        "ownership": "midpoint partition of 50%-overlap windows; chromosome edges retained",
        "position_convention": "zero-based genomic start of motif",
        "regime": checkpoint["config"].get("regime", "unspecified"),
        "log_probs_saved": bool(save_log_probs),
        "elapsed_seconds": time.time() - started,
    }


def load_scorer(path, *, require_joint=False):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if require_joint and not (
        float(config.get("joint_frame_aux_weight", 0.0)) > 0
        or any(
            name.startswith("joint_frame_head.")
            for name in checkpoint["model_state_dict"]
        )
    ):
        raise RuntimeError("checkpoint does not contain a four-state joint-frame head")

    window, stride = int(config["window_size"]), int(config["stride"])
    device = torch.device("cuda")
    model = model_from_checkpoint(checkpoint, device).eval()
    return checkpoint, model, device, window, stride


@torch.inference_mode()
def score_windows(model, fasta, chrom, chrom_len, window, stride, batch_size,
                  device, precision, *, sites=None, write_joint=None):
    """Run one forward per batch and dispatch the same owned slices to both outputs."""
    starts = range(0, chrom_len, stride)
    expected = 0
    for offset in range(0, len(starts), batch_size):
        batch = starts[offset:offset + batch_size]
        encoded = np.stack([
            encode(fasta.fetch(chrom, start, min(chrom_len, start + window)).upper().ljust(window, "N"))
            for start in batch
        ])
        sequence = torch.from_numpy(encoded).long().to(device)
        with forward_precision(precision):
            outputs = model(sequence) if write_joint is None else model(sequence, return_joint_frame=True)

        owned = []
        for i, start in enumerate(batch):
            left, right = keep_bounds(offset + i, len(starts), window, stride)
            right = min(right, chrom_len - start)
            if right <= left:
                continue
            if write_joint is not None and start + left != expected:
                raise RuntimeError(f"non-contiguous ownership: expected {expected}, got {start + left}")
            owned.append((i, start, left, right))
            expected = start + right

        if sites is not None:
            sites.add_batch(encoded, outputs[0], outputs[1], owned)
        if write_joint is not None:
            write_joint(outputs[2], owned)
        done = offset + len(batch)
        if done % 500 < batch_size or done == len(starts):
            print(f"processed={done:,}/{len(starts):,}", flush=True)
    if write_joint is not None and expected != chrom_len:
        raise RuntimeError(f"incomplete coverage: {expected}/{chrom_len}")


def scoring_parser(*, batch_size=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--chrom", required=True, help="FASTA accession/sequence name")
    parser.add_argument("--display-chrom", default="chrX")
    parser.add_argument("--batch-size", type=int, default=batch_size)
    add_precision_argument(parser)
    return parser


def main() -> None:
    parser = scoring_parser()
    parser.add_argument(
        "--save-log-probs", action="store_true",
        help="Also write <task>_log_probs.npy: float32 [candidates, 3] log-softmax of the "
             "task head (logits up to a per-position constant), for logit averaging",
    )
    args = parser.parse_args()
    if check_complete_precision(args.output_dir, args.precision):
        print(f"already complete: {args.output_dir}", flush=True)
        return
    checkpoint, model, device, window, stride = load_scorer(args.checkpoint)
    batch_size = args.batch_size or {5000: 8, 10000: 4, 20000: 2}.get(window, 1)
    fasta = pysam.FastaFile(str(args.fasta))
    chrom_len = fasta.get_reference_length(args.chrom)
    writer = SiteScoreWriter(args.output_dir, fasta, args.chrom, chrom_len, args.save_log_probs)
    started = time.time()
    score_windows(model, fasta, args.chrom, chrom_len, window, stride, batch_size,
                  device, args.precision, sites=writer)
    fasta.close()
    writer.finish(site_metadata(
        checkpoint, args.checkpoint, args.fasta, args.display_chrom, args.chrom,
        chrom_len, window, stride, started, precision=args.precision, save_log_probs=args.save_log_probs,
    ))
    print(f"complete: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
