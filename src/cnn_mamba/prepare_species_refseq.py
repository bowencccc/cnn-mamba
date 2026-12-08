#!/usr/bin/env python3
"""Prepare RefSeq-supervised 10 kb windows for one non-Human species.

The windows use the Human chr1-held-out format (prepare_human.py with
--include-phase-labels), so they can be pooled with Human windows into one
training directory. Every label comes from RefSeq: the EviAnn training slots
hold copies of the reference arrays, so --training-labels eviann and
reference train on the same targets.

* Chromosomes: assembled-molecule chromosomes in the NCBI assembly report,
  excluding the non-nuclear unit (no MT, unlocalized, unplaced or alt
  sequences). The primary unit is named "Primary Assembly" for chicken but
  "C57BL/6J" for mouse, so it is not matched by name.
* Split: the Human rule (chromosome_split) applied to this species: shuffle
  the chromosomes with random.Random(seed) and keep round(0.8 * n) for train,
  the rest for validation. There is no test split.
* Windows: every 10 kb window (5 kb stride) that intersects the span of a
  RefSeq transcript having CDS, on that transcript's strand; windows with more
  than half N are skipped.
* File names: ``<species>-<chromosome>_<plus|minus>_<start>.npz``, so they
  cannot collide with Human ``<chromosome>_<strand>_<start>.npz`` names.

--per-isoform writes only the train split, in the layout of
prepare_human_per_isoform (there with EviAnn transcripts, here with RefSeq):
every RefSeq coding transcript is tiled on the same 5 kb grid (the union of
these windows is the union dataset's window set); each copy is labelled with
that transcript plus all transcripts of *other* genes (mRNA ``Parent``), not
the alternative isoforms of its own gene; identical label versions at one
position are kept once, as ``<species>-<chromosome>_<strand>_<start>_<k>.npz``
for ``train.py --isoform-sampling``. Both the training and the reference
slots hold the per-isoform labels, so ``--training-labels reference`` trains on
them while validation keeps using the union val split (link it separately).
--test-chromosomes takes chromosomes (Human chr1) out before the split is
drawn; union mode writes them as the test split, per-isoform mode skips them.
"""

import argparse
import bisect
import hashlib
import json
import random
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pysam

from .human_annotations import SITE_TYPES, extract_sites, open_text, parse_gff_attrs, parse_reference
from .human_window_helpers import COMPLEMENT, ENCODE
from .prepare_droso import build_cds_track, build_phase_track
from .prepare_droso_per_isoform import local_phase
from .prepare_human import (
    STRIDE, WINDOW_SIZE, build_coding_regions, index_sites,
    make_two_head_labels, window_starts_for_region_overlap,
)


def read_chromosomes(assembly_report):
    """Return {chromosome name: RefSeq accession} in assembly-report order."""
    chromosomes = {}
    with open(assembly_report) as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\n").split("\t")
            name, role, location, unit, accession = (
                fields[0], fields[1], fields[3], fields[7], fields[6]
            )
            if (
                role == "assembled-molecule" and location == "Chromosome"
                and unit != "non-nuclear" and accession.startswith("NC_")
            ):
                chromosomes[f"chr{name}"] = accession
    if not chromosomes:
        raise ValueError(f"no assembled nuclear chromosomes in {assembly_report}")
    return chromosomes


def chromosome_split(chromosomes, seed, train_fraction=0.8):
    order = list(chromosomes)
    shuffled = order[:]
    random.Random(seed).shuffle(shuffled)
    n_train = round(train_fraction * len(shuffled))
    return (
        sorted(shuffled[:n_train], key=order.index),
        sorted(shuffled[n_train:], key=order.index),
    )


def parse_cds_phase_records(path, chr_to_nc):
    accession_to_chrom = {accession: chrom for chrom, accession in chr_to_nc.items()}
    records = {chrom: {"+": [], "-": []} for chrom in chr_to_nc}
    with open_text(path) as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\n").split("\t")
            if (
                len(fields) < 8 or fields[2] != "CDS"
                or fields[6] not in {"+", "-"} or fields[7] not in {"0", "1", "2"}
            ):
                continue
            chrom = accession_to_chrom.get(fields[0])
            if chrom is not None:
                records[chrom][fields[6]].append(
                    (int(fields[3]) - 1, int(fields[4]), int(fields[7]))
                )
    return records


def parse_loci_and_phase(path, chr_to_nc):
    """{tid: gene} from mRNA ``Parent``; {tid: [(start0, end0, phase)]} from CDS."""
    accessions = set(chr_to_nc.values())
    locus, phase = {}, {}
    with open_text(path) as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[0] not in accessions:
                continue
            if fields[2] in {"mRNA", "transcript"}:
                attrs = parse_gff_attrs(fields[8])
                if attrs.get("ID"):
                    locus[attrs["ID"]] = attrs.get("Parent") or attrs["ID"]
            elif fields[2] == "CDS" and fields[7] in {"0", "1", "2"} and fields[6] in {"+", "-"}:
                attrs = parse_gff_attrs(fields[8])
                for tid in attrs.get("Parent", "").split(","):
                    if tid.strip():
                        phase.setdefault(tid.strip(), []).append(
                            (int(fields[3]) - 1, int(fields[4]), int(fields[7]))
                        )
    return locus, phase


# Filled in the parent before the worker pool forks (copy-on-write sharing).
_SHARED = {}


def write_chromosome(task):
    split, chrom = task
    species = _SHARED["species"]
    accession = _SHARED["chr_to_nc"][chrom]
    split_dir = _SHARED["output_dir"] / split
    fasta = pysam.FastaFile(str(_SHARED["fasta"]))
    chrom_len = fasta.get_reference_length(accession)
    counts = {"windows": 0, "skipped_n": 0}
    counts.update({name: 0 for name in SITE_TYPES})
    for strand in ("+", "-"):
        phase_records = _SHARED["phase"][chrom][strand]
        phase_track = build_phase_track(phase_records, chrom_len, strand)
        cds_track = build_cds_track(phase_records, chrom_len)
        local = {name: _SHARED["sites"][name][chrom][strand] for name in SITE_TYPES}
        starts = window_starts_for_region_overlap(
            _SHARED["regions"].get(chrom, {}).get(strand, []), chrom_len, WINDOW_SIZE
        )
        for win_start in starts:
            end = win_start + WINDOW_SIZE
            sequence = fasta.fetch(accession, win_start, end).upper()
            if len(sequence) != WINDOW_SIZE or sequence.count("N") > WINDOW_SIZE // 2:
                counts["skipped_n"] += 1
                continue
            splice, start_stop = make_two_head_labels(win_start, strand, local)
            phase = phase_track[win_start:end]
            cds = cds_track[win_start:end]
            if strand == "-":
                sequence = sequence.translate(COMPLEMENT)[::-1]
                phase = phase[::-1]
                cds = cds[::-1]
            encoded = ENCODE[np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)]
            phase_labels = np.maximum(phase, 0)
            phase_mask = phase >= 0
            all_valid = np.ones(WINDOW_SIZE, dtype=np.bool_)
            name = f"{species}-{chrom[3:]}_{'plus' if strand == '+' else 'minus'}_{win_start}.npz"
            np.savez_compressed(
                split_dir / name,
                sequence=encoded,
                labels=splice, start_stop_labels=start_stop,
                reference_labels=splice, reference_start_stop_labels=start_stop,
                phase_labels=phase_labels, phase_mask=phase_mask,
                reference_phase_labels=phase_labels, reference_phase_mask=phase_mask,
                cds_labels=cds, reference_cds_labels=cds,
                joint_frame_mask=all_valid, reference_joint_frame_mask=all_valid,
            )
            counts["windows"] += 1
            for site, array, cls in (
                ("donor", splice, 1), ("acceptor", splice, 2),
                ("start", start_stop, 1), ("stop", start_stop, 2),
            ):
                counts[site] += int(np.sum(array == cls))
        del phase_track, cds_track
    fasta.close()
    print(f"[{split}] {species} {chrom}: {counts['windows']:,} windows", flush=True)
    return split, chrom, counts


def write_chromosome_per_isoform(task):
    """prepare_human_per_isoform.process_chrom with RefSeq transcripts as isoforms."""
    split, chrom = task
    species, chr_to_nc = _SHARED["species"], _SHARED["chr_to_nc"]
    meta, exons, cds = _SHARED["meta"], _SHARED["exons"], _SHARED["cds"]
    locus, phase, fasta_path = _SHARED["locus"], _SHARED["tx_phase"], _SHARED["fasta"]
    accession = chr_to_nc[chrom]
    split_dir = _SHARED["output_dir"] / split
    fasta = pysam.FastaFile(str(fasta_path))
    chrom_len = fasta.get_reference_length(accession)
    counts = {"windows": 0, "positions": 0, "multi_label_positions": 0,
              "transcript_windows_before_dedup": 0, "skipped_n": 0}
    counts.update({name: 0 for name in SITE_TYPES})
    rejected = {}
    for strand in ("+", "-"):
        tids = sorted(t for t in cds if cds[t] and meta.get(t) == (chrom, strand))
        own = {}
        for t in tids:
            found, bad = extract_sites(
                {t: meta[t]}, {t: exons[t]} if t in exons else {}, {t: cds[t]},
                fasta_path, chr_to_nc,
            )
            own[t] = {n: sorted(p for _, _, p in found[n]) for n in SITE_TYPES}
            for key, value in bad.items():
                rejected[key] = rejected.get(key, 0) + value
        by_locus = {n: {} for n in SITE_TYPES}
        for t in tids:
            for n in SITE_TYPES:
                for q in own[t][n]:
                    by_locus[n].setdefault(q, set()).add(locus[t])
        sorted_pos = {n: sorted(by_locus[n]) for n in SITE_TYPES}
        recs = sorted((a, b, ph, locus[t]) for t in tids for a, b, ph in phase.get(t, []))
        rec_starts = [r[0] for r in recs]
        max_len = max((r[1] - r[0] for r in recs), default=0)
        by_start = {}
        for t in tids:
            span = exons.get(t) or cds[t]
            region = [(min(x[0] for x in span), max(x[1] for x in span))]
            for w0 in window_starts_for_region_overlap(region, chrom_len, WINDOW_SIZE):
                by_start.setdefault(w0, []).append(t)
        tag = "plus" if strand == "+" else "minus"
        for w0 in sorted(by_start):
            text = fasta.fetch(accession, w0, w0 + WINDOW_SIZE).upper()
            if len(text) != WINDOW_SIZE or text.count("N") > WINDOW_SIZE // 2:
                counts["skipped_n"] += 1
                continue
            counts["positions"] += 1
            if strand == "-":
                text = text.translate(COMPLEMENT)[::-1]
            sequence = ENCODE[np.frombuffer(text.encode("ascii"), dtype=np.uint8)]
            lo = bisect.bisect_left(rec_starts, w0 - max_len)
            hi = bisect.bisect_left(rec_starts, w0 + WINDOW_SIZE)
            window_recs = [r for r in recs[lo:hi] if r[1] > w0]
            in_window = {}
            for n in SITE_TYPES:
                i0 = bisect.bisect_left(sorted_pos[n], w0)
                i1 = bisect.bisect_right(sorted_pos[n], w0 + WINDOW_SIZE)
                in_window[n] = sorted_pos[n][i0:i1]
            seen = set()
            for t in by_start[w0]:
                counts["transcript_windows_before_dedup"] += 1
                gene = locus[t]
                indexed = {}
                for n in SITE_TYPES:
                    # Sites of other genes, even if this gene's other isoforms share them.
                    selected = {q for q in in_window[n] if by_locus[n][q] - {gene}}
                    selected.update(q for q in own[t][n] if w0 <= q <= w0 + WINDOW_SIZE)
                    indexed[n] = sorted(selected)
                splice, start_stop = make_two_head_labels(w0, strand, indexed)
                phase_recs = [(a, b, ph) for a, b, ph, g in window_recs if g != gene]
                phase_recs += phase.get(t, [])
                frame, coding = local_phase(phase_recs, w0, WINDOW_SIZE, strand)
                if strand == "-":
                    frame, coding = frame[::-1], coding[::-1]
                digest = hashlib.sha1(b"".join(
                    np.ascontiguousarray(x).tobytes() for x in (splice, start_stop, frame, coding)
                )).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                phase_labels, phase_mask = np.maximum(frame, 0), frame >= 0
                all_valid = np.ones(WINDOW_SIZE, dtype=np.bool_)
                np.savez_compressed(
                    split_dir / f"{species}-{chrom[3:]}_{tag}_{w0}_{len(seen) - 1}.npz",
                    sequence=sequence,
                    labels=splice, start_stop_labels=start_stop,
                    reference_labels=splice, reference_start_stop_labels=start_stop,
                    phase_labels=phase_labels, phase_mask=phase_mask,
                    reference_phase_labels=phase_labels, reference_phase_mask=phase_mask,
                    cds_labels=coding, reference_cds_labels=coding,
                    joint_frame_mask=all_valid, reference_joint_frame_mask=all_valid,
                )
                counts["windows"] += 1
                for n, array, cls in (("donor", splice, 1), ("acceptor", splice, 2),
                                      ("start", start_stop, 1), ("stop", start_stop, 2)):
                    counts[n] += int(np.sum(array == cls))
            if len(seen) > 1:
                counts["multi_label_positions"] += 1
    fasta.close()
    counts["rejected_per_transcript"] = rejected
    print(f"[{split}] {species} {chrom}: {counts['windows']:,} windows at "
          f"{counts['positions']:,} positions ({counts['multi_label_positions']:,} with >1 version)",
          flush=True)
    return split, chrom, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--species", required=True, help="file-name prefix, e.g. mouse")
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--reference-annotation", type=Path, required=True)
    parser.add_argument("--assembly-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--per-isoform", action="store_true",
                        help="write per-isoform train windows only (see module docstring)")
    parser.add_argument("--test-chromosomes", nargs="*", default=[],
                        help="held-out chromosomes (Human chr1): union mode writes them as test")
    args = parser.parse_args()
    if "_" in args.species or "-" in args.species:
        parser.error("--species must not contain '_' or '-'")
    for path in (args.fasta, args.reference_annotation, args.assembly_report):
        if not path.is_file():
            parser.error(f"required input does not exist: {path}")
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise RuntimeError(f"Output exists and is non-empty: {output_dir}")
        shutil.rmtree(output_dir)
    splits = ("train",) if args.per_isoform else (
        ("train", "val", "test") if args.test_chromosomes else ("train", "val")
    )
    for split in splits:
        (output_dir / split).mkdir(parents=True, exist_ok=True)

    started = time.time()
    chr_to_nc = read_chromosomes(args.assembly_report)
    unknown = set(args.test_chromosomes) - set(chr_to_nc)
    if unknown:
        parser.error(f"--test-chromosomes names unknown chromosomes: {sorted(unknown)}")
    train_chroms, val_chroms = chromosome_split(
        {c: a for c, a in chr_to_nc.items() if c not in args.test_chromosomes}, args.seed
    )
    test_chroms = list(args.test_chromosomes)
    print(f"{args.species}: {len(chr_to_nc)} chromosomes; train={train_chroms} val={val_chroms}", flush=True)
    print("Parsing RefSeq annotation...", flush=True)
    meta, exons, cds = parse_reference(args.reference_annotation, chr_to_nc)
    print("Extracting canonical CDS sites...", flush=True)
    sites, rejected = extract_sites(meta, exons, cds, args.fasta, chr_to_nc)
    _SHARED.update(
        species=args.species, chr_to_nc=chr_to_nc, output_dir=output_dir,
        fasta=args.fasta.resolve(), sites=index_sites(sites),
        regions=build_coding_regions(meta, exons, cds),
        phase=parse_cds_phase_records(args.reference_annotation, chr_to_nc),
    )
    if args.per_isoform:
        locus, tx_phase = parse_loci_and_phase(args.reference_annotation, chr_to_nc)
        for tid in cds:
            locus.setdefault(tid, tid)  # CDS parented by a gene segment: its own gene
        _SHARED.update(meta=meta, exons=exons, cds=cds, locus=locus, tx_phase=tx_phase)
        tasks = [("train", chrom) for chrom in train_chroms]
        worker = write_chromosome_per_isoform
    else:
        tasks = (
            [("train", chrom) for chrom in train_chroms]
            + [("val", chrom) for chrom in val_chroms]
            + [("test", chrom) for chrom in test_chroms]
        )
        worker = write_chromosome
    # Largest chromosomes first for load balance.
    lengths = pysam.FastaFile(str(args.fasta)).lengths
    names = pysam.FastaFile(str(args.fasta)).references
    length_of = dict(zip(names, lengths))
    tasks.sort(key=lambda task: -length_of[chr_to_nc[task[1]]])
    with Pool(args.workers) as pool:
        results = pool.map(worker, tasks, chunksize=1)

    summary = {
        split: {"windows": 0, "reference_positive_positions": {n: 0 for n in SITE_TYPES}, "by_chrom": {}}
        for split in splits
    }
    extra_keys = ("positions", "multi_label_positions", "transcript_windows_before_dedup")
    for split, chrom, counts in results:
        summary[split]["windows"] += counts["windows"]
        summary[split]["by_chrom"][chrom] = counts["windows"]
        for name in SITE_TYPES:
            summary[split]["reference_positive_positions"][name] += counts[name]
        for key in extra_keys:
            if key in counts:
                summary[split][key] = summary[split].get(key, 0) + counts[key]
    manifest = {
        "species": args.species,
        "reference_annotation": str(args.reference_annotation.resolve()),
        "reference_name": "RefSeq",
        "fasta": str(args.fasta.resolve()),
        "assembly_report": str(args.assembly_report.resolve()),
        "chromosomes": chr_to_nc,
        "seed": args.seed,
        "split_rule": "random.Random(seed).shuffle(chromosomes); round(0.8 * n) train, rest val",
        "label_policy": "RefSeq only; EviAnn training slots hold copies of the reference arrays",
        "per_isoform": args.per_isoform,
        "window_policy": (
            "train only: every RefSeq coding transcript tiled on the 5 kb grid; labels = that "
            "transcript + all transcripts of other genes (same-gene isoforms excluded); identical "
            "label versions per position removed; files <species>-<chrom>_<strand>_<start>_<k>.npz; "
            "training and reference slots both hold the per-isoform labels; val: use the union dataset"
            if args.per_isoform else "union of all RefSeq transcripts per window"
        ),
        "test_chromosomes": test_chroms,
        "window_size": WINDOW_SIZE,
        "stride": STRIDE,
        "region_policy": "full_window_intersects_RefSeq_transcript_span_with_CDS",
        "phase_labels": "RefSeq CDS phase as transcript-oriented per-base states 0/1/2; non-CDS and isoform conflicts are masked",
        "cds_labels": "union of RefSeq CDS intervals",
        "joint_frame_mask": "all bases valid",
        "unique_sites": {name: len(sites[name]) for name in SITE_TYPES},
        "reference_rejected": rejected,
        "splits": {"train": train_chroms, "val": val_chroms, **({"test": test_chroms} if test_chroms else {})},
        "summary": summary,
        "elapsed_seconds": time.time() - started,
    }
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Finished in {(time.time() - started) / 60:.1f} min: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
