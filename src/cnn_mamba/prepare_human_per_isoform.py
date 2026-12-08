#!/usr/bin/env python3
"""Per-isoform 10 kb training windows for the Human Rodentia-EviAnn model.

Human counterpart of ``prepare_droso_per_isoform``. ``prepare_human``
(label policy ``all_eviann``) labels each window with the union of every
EviAnn coding transcript (codon-phase conflicts masked). Here every EviAnn
coding transcript is tiled separately on the same 5 kb grid:

* window starts: for each transcript, every grid start whose full 10 kb window
  intersects the transcript span (exons, else CDS), i.e. the
  ``--region-overlap-bp 10000`` rule of ``prepare_human``; the union over
  transcripts equals the union-dataset window set;
* EviAnn labels (donor/acceptor, start/stop, codon phase, CDS): the transcript
  itself plus all transcripts of *other* EviAnn loci (mRNA ``Parent``);
  alternative isoforms of the same locus are not added;
* deduplication: one file per (chrom, strand, start, EviAnn label arrays);
  files are named ``<chrom>_<plus|minus>_<start>_<k>.npz`` so the training
  sampler (``train.py --isoform-sampling``) can draw one label version per
  window position per epoch;
* RefSeq arrays, sequence, ignore masks (all false) and joint-frame masks (all
  true) are exactly as in the union dataset;
* ``val`` is hard-linked unchanged from the union dataset, so validation and
  checkpoint selection are identical to the union run. ``train`` and ``test``
  (chr1, trained on in the chr1train regime) use per-isoform windows.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pysam

from .human_annotations import (
    CHR_TO_NC, NC_TO_CHR, SITE_TYPES, extract_sites, open_text, parse_eviann,
    parse_gff_attrs, parse_reference,
)
from .human_window_helpers import COMPLEMENT, ENCODE, chromosome_split
from .prepare_droso import build_cds_track, build_phase_track
from .prepare_droso_per_isoform import local_phase
from .prepare_human import (
    index_sites, make_two_head_labels, parse_cds_phase_records,
    window_starts_for_region_overlap,
)

W = 10_000
G = {}  # annotation state shared with forked workers


def parse_loci_and_phase(path):
    """{tid: locus} from mRNA Parent, {tid: [(start0, end0, phase)]} from CDS."""
    locus, phase = {}, defaultdict(list)
    with open_text(path) as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[0] not in NC_TO_CHR:
                continue
            attrs = parse_gff_attrs(f[8])
            if f[2] == "mRNA" and attrs.get("ID"):
                locus[attrs["ID"]] = attrs.get("Parent") or attrs.get("geneID") or attrs["ID"]
            elif f[2] == "CDS" and f[7] in {"0", "1", "2"} and f[6] in {"+", "-"}:
                for tid in attrs.get("Parent", "").split(","):
                    if tid.strip():
                        phase[tid.strip()].append((int(f[3]) - 1, int(f[4]), int(f[7])))
    return locus, phase


def process_chrom(job):
    chrom, split_dir = job
    meta, exons, cds, locus, phase = G["meta"], G["exons"], G["cds"], G["locus"], G["phase"]
    fasta_path, r_index, r_phase = G["fasta"], G["r_index"], G["r_phase"]
    split_dir = Path(split_dir)
    accession = CHR_TO_NC[chrom]
    fasta = pysam.FastaFile(str(fasta_path))
    L = fasta.get_reference_length(accession)
    st = {"windows": 0, "positions": 0, "multi_label_positions": 0,
          "transcript_windows_before_dedup": 0, "skipped_N": 0,
          "eviann_positive_bases": defaultdict(int), "rejected": defaultdict(int)}
    for strand in ("+", "-"):
        tids = sorted(t for t in cds if cds[t] and meta.get(t) == (chrom, strand))
        own = {}
        for t in tids:
            s, r = extract_sites({t: meta[t]}, {t: exons[t]} if t in exons else {}, {t: cds[t]}, fasta_path)
            own[t] = {n: sorted(p for _, _, p in s[n]) for n in SITE_TYPES}
            for k, v in r.items():
                st["rejected"][k] += v
        by_loci = {n: defaultdict(set) for n in SITE_TYPES}
        for t in tids:
            for n in SITE_TYPES:
                for q in own[t][n]:
                    by_loci[n][q].add(locus[t])
        sorted_pos = {n: sorted(by_loci[n]) for n in SITE_TYPES}
        recs = sorted((s, e, ph, locus[t]) for t in tids for s, e, ph in phase.get(t, []))
        rec_starts = [r[0] for r in recs]
        max_len = max((r[1] - r[0] for r in recs), default=0)
        by_start = defaultdict(list)
        for t in tids:
            span = exons.get(t) or cds[t]
            region = [(min(x[0] for x in span), max(x[1] for x in span))]
            for w0 in window_starts_for_region_overlap(region, L, W):
                by_start[w0].append(t)
        r_local = {n: r_index[n][chrom][strand] for n in SITE_TYPES}
        r_phase_track = build_phase_track(r_phase[chrom][strand], L, strand)
        r_cds_track = build_cds_track(r_phase[chrom][strand], L)
        tag = "plus" if strand == "+" else "minus"
        for w0 in sorted(by_start):
            text = fasta.fetch(accession, w0, w0 + W).upper()
            if len(text) != W or text.count("N") > W // 2:
                st["skipped_N"] += 1
                continue
            st["positions"] += 1
            c_splice, c_ss = make_two_head_labels(w0, strand, r_local)
            c_ph, c_cd = r_phase_track[w0:w0 + W], r_cds_track[w0:w0 + W]
            if strand == "-":
                text = text.translate(COMPLEMENT)[::-1]
                c_ph, c_cd = c_ph[::-1], c_cd[::-1]
            sequence = ENCODE[np.frombuffer(text.encode("ascii"), dtype=np.uint8)]
            lo_i = bisect.bisect_left(rec_starts, w0 - max_len)
            hi_i = bisect.bisect_left(rec_starts, w0 + W)
            window_recs = [r for r in recs[lo_i:hi_i] if r[1] > w0]
            in_window = {}
            for n in SITE_TYPES:
                i0 = bisect.bisect_left(sorted_pos[n], w0)
                i1 = bisect.bisect_right(sorted_pos[n], w0 + W)
                in_window[n] = sorted_pos[n][i0:i1]
            seen = set()
            for t in by_start[w0]:
                st["transcript_windows_before_dedup"] += 1
                lt = locus[t]
                indexed = {}
                for n in SITE_TYPES:
                    sel = {q for q in in_window[n] if by_loci[n][q] - {lt}}
                    sel.update(q for q in own[t][n] if w0 <= q <= w0 + W)
                    indexed[n] = sorted(sel)
                e_splice, e_ss = make_two_head_labels(w0, strand, indexed)
                ph_recs = [(s, e, ph) for s, e, ph, lc in window_recs if lc != lt]
                ph_recs += [(s, e, ph) for s, e, ph in phase.get(t, [])]
                e_ph, e_cd = local_phase(ph_recs, w0, W, strand)
                if strand == "-":
                    e_ph, e_cd = e_ph[::-1], e_cd[::-1]
                digest = hashlib.sha1(b"".join(np.ascontiguousarray(x).tobytes()
                                               for x in (e_splice, e_ss, e_ph, e_cd))).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                k = len(seen) - 1
                false = np.zeros(W, dtype=np.bool_)
                true = np.ones(W, dtype=np.bool_)
                np.savez_compressed(
                    split_dir / f"{chrom[3:]}_{tag}_{w0}_{k}.npz",
                    sequence=sequence, labels=e_splice, start_stop_labels=e_ss,
                    splice_ignore=false, start_stop_ignore=false,
                    reference_labels=c_splice, reference_start_stop_labels=c_ss,
                    phase_labels=np.maximum(e_ph, 0), phase_mask=e_ph >= 0,
                    reference_phase_labels=np.maximum(c_ph, 0), reference_phase_mask=c_ph >= 0,
                    cds_labels=e_cd, reference_cds_labels=c_cd,
                    joint_frame_mask=true, reference_joint_frame_mask=true)
                for n, arr, cls in (("donor", e_splice, 1), ("acceptor", e_splice, 2),
                                    ("start", e_ss, 1), ("stop", e_ss, 2)):
                    st["eviann_positive_bases"][n] += int((arr == cls).sum())
                st["windows"] += 1
            if len(seen) > 1:
                st["multi_label_positions"] += 1
        del r_phase_track, r_cds_track
    fasta.close()
    st["eviann_positive_bases"] = dict(st["eviann_positive_bases"])
    st["rejected"] = dict(st["rejected"])
    print(f"[{split_dir.name}] {chrom}: {st['windows']:,} windows at {st['positions']:,} positions "
          f"({st['multi_label_positions']:,} with >1 label version)", flush=True)
    return chrom, st


def link_or_copy_tree(src, dst):
    dst.mkdir(parents=True)
    for name in os.listdir(src):
        try:
            os.link(src / name, dst / name)
        except OSError:
            shutil.copy2(src / name, dst / name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fasta", type=Path, required=True)
    p.add_argument("--eviann-gff", type=Path, required=True)
    p.add_argument("--reference-annotation", type=Path, required=True)
    p.add_argument("--union-root", type=Path, required=True,
                   help="prepare_human all_eviann output whose val split is reused")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--chroms", nargs="*", help="restrict to these chromosomes (testing)")
    a = p.parse_args()
    out = a.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"refusing non-empty output: {out}")
    union_manifest = json.loads((a.union_root / "split_manifest.json").read_text())
    if union_manifest.get("label_policy") != "all_eviann" or union_manifest.get("window_size") != W \
            or union_manifest.get("region_overlap_bp") != W:
        raise RuntimeError("union root must be an all_eviann 10 kb dataset with full-window region overlap")
    t0 = time.time()
    train_chroms, val_chroms = chromosome_split(union_manifest["seed"])
    assert train_chroms == union_manifest["splits"]["train"], "chromosome split differs from union"
    split_of = {c: "train" for c in train_chroms} | {"chr1": "test"}

    print("parsing annotations", flush=True)
    meta, exons, cds = parse_eviann(a.eviann_gff)
    locus, phase = parse_loci_and_phase(a.eviann_gff)
    missing = [t for t in cds if cds[t] and t in meta and t not in locus]
    assert not missing, f"transcripts without mRNA locus: {missing[:5]}"
    r_meta, r_exons, r_cds = parse_reference(a.reference_annotation)
    r_sites, r_rejected = extract_sites(r_meta, r_exons, r_cds, a.fasta)
    G.update(meta=meta, exons=exons, cds=cds, locus=locus, phase=phase, fasta=a.fasta.resolve(),
             r_index=index_sites(r_sites),
             r_phase=parse_cds_phase_records(a.reference_annotation, "reference"))

    for split in ("train", "test"):
        (out / split).mkdir(parents=True, exist_ok=True)
    chroms = [c for c in split_of if not a.chroms or c in a.chroms]
    # largest chromosomes first for load balance
    order = sorted(chroms, key=lambda c: -pysam.FastaFile(str(a.fasta)).get_reference_length(CHR_TO_NC[c]))
    with mp.get_context("fork").Pool(min(a.workers, len(order))) as pool:
        results = dict(pool.imap_unordered(process_chrom, [(c, str(out / split_of[c])) for c in order]))

    summary = {}
    for split in ("train", "test"):
        cs = [c for c in chroms if split_of[c] == split]
        agg = {k: sum(results[c][k] for c in cs) for k in
               ("windows", "positions", "multi_label_positions", "transcript_windows_before_dedup", "skipped_N")}
        agg["by_chrom"] = {c: results[c]["windows"] for c in cs}
        agg["positions_by_chrom"] = {c: results[c]["positions"] for c in cs}
        agg["union_windows_by_chrom"] = {c: union_manifest["summary"][split]["by_chrom"].get(c) for c in cs}
        agg["eviann_positive_bases"] = {n: sum(results[c]["eviann_positive_bases"].get(n, 0) for c in cs)
                                        for n in SITE_TYPES}
        summary[split] = agg
    if not a.chroms:
        link_or_copy_tree(a.union_root / "val", out / "val")
        summary["val"] = {**union_manifest["summary"]["val"], "linked_from": str((a.union_root / "val").resolve())}
    rejected = defaultdict(int)
    for c in chroms:
        for k, v in results[c]["rejected"].items():
            rejected[k] += v
    manifest = {k: union_manifest[k] for k in ("eviann_annotation", "reference_annotation", "reference_name",
                                               "fasta", "seed", "label_policy", "training_ignore_policy",
                                               "window_size", "stride", "region_policy", "region_overlap_bp",
                                               "phase_labels", "cds_labels", "joint_frame_mask", "splits")}
    manifest |= {
        "schema": "human_window_per_isoform_v1",
        "window_policy": (
            "train/test: every EviAnn coding transcript tiled separately on the 5 kb grid (full-window "
            "overlap with the transcript span); labels = that transcript + all transcripts of other loci "
            "(alternative isoforms of the same locus excluded); exact duplicates per (chrom, strand, start, "
            "EviAnn label arrays) removed; files <chrom>_<strand>_<start>_<k>.npz. val: hard-linked from the "
            "union dataset."),
        "union_root": str(a.union_root.resolve()),
        "eviann_transcripts": sum(1 for t in cds if cds[t] and t in meta),
        "eviann_loci": len({locus[t] for t in cds if cds[t] and t in meta}),
        "eviann_rejected_per_transcript": dict(rejected),
        "reference_rejected": r_rejected,
        "summary": summary,
        "restricted_chroms": a.chroms or None,
        "elapsed_seconds": time.time() - t0,
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({s: {k: v for k, v in summary[s].items() if not isinstance(v, dict)} for s in summary},
                     indent=2), flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min: {out}", flush=True)


if __name__ == "__main__":
    main()
