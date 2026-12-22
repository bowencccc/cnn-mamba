#!/usr/bin/env python3
"""Do fine-tuned models lose real Dmel chrX+ sites that the training labels leave out?

Every FlyBase/RefSeq chrX+ reference site is put in one of three classes by the training-label file:
  labeled   : the same site (type + position) is a site of some EviAnn transcript
  boundary  : not labeled, but an EviAnn CDS overlaps the reference transcript(s) containing the site
  missing   : not labeled and no EviAnn CDS overlaps the reference transcript(s) containing the site
For each score directory (one per epoch snapshot) the script reports, per task and class, the share of sites with
probability > 0.5, the median probability and a threshold-free AUPRC (positives = the class, negatives = candidates that
are not reference sites of that task).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from cnn_mamba import evaluate_candidates as ec
from cnn_mamba import prepare_droso

TASKS = ("donor", "acceptor", "start", "stop")


def merged(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return np.asarray(out, dtype=np.int64).reshape(-1, 2)


def overlaps(coverage, lo, hi):
    """True if [lo, hi) intersects any merged interval."""
    i = np.searchsorted(coverage[:, 1], lo, side="right")
    return i < len(coverage) and coverage[i, 0] < hi


def classify(args):
    chrom = args.chrom
    prepare_droso.FASTA = Path(args.fasta).resolve()
    truth, _, _ = ec.reference_sites("dmel", args.reference_gtf, args.fasta, chrom)

    e_meta, e_exons, e_cds, _ = prepare_droso.parse_eviann(Path(args.eviann_gff), "all")
    e_sites, _ = prepare_droso.extract_sites(e_meta, e_exons, e_cds)
    labeled = {t: {p for c, s, p in e_sites[t] if c == chrom and s == "+"} for t in TASKS}
    coverage = merged([(lo, hi) for tid, segs in e_cds.items()
                       if e_meta.get(tid) == (chrom, "+") for lo, hi in segs])

    r_meta, r_exons, r_cds, _ = prepare_droso.parse_reference(Path(args.reference_gtf))
    spans = []
    for tid, segs in r_cds.items():
        if r_meta.get(tid) == (chrom, "+") and segs:
            lo, hi = min(s[0] for s in segs), max(s[1] for s in segs)
            spans.append((lo, hi, overlaps(coverage, lo, hi)))
    lo_arr = np.array([s[0] for s in spans]); hi_arr = np.array([s[1] for s in spans])
    covered = np.array([s[2] for s in spans])

    classes = {}
    for t in TASKS:
        cls = {"labeled": [], "boundary": [], "missing": []}
        for pos in truth[t].astype(np.int64):
            if pos in labeled[t]:
                cls["labeled"].append(pos)
                continue
            inside = (lo_arr <= pos) & (pos <= hi_arr)
            cls["boundary" if covered[inside].any() else "missing"].append(pos)
        classes[t] = {k: np.asarray(v, dtype=np.int64) for k, v in cls.items()}
    return truth, classes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--score", nargs="+", required=True, help="label=score_dir pairs, in epoch order")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--chrom", default="NC_004354.4")
    p.add_argument("--fasta", default="data/raw/dmel_genome.fa")
    p.add_argument("--reference-gtf", default="data/raw/dmel_reference.gtf")
    p.add_argument("--eviann-gff", default="data/raw/GCF_000001215.4_Release_6_plus_ISO1_MT_genomic.fna.pseudo_label.coleoptera.gff.gz")
    args = p.parse_args()

    truth, classes = classify(args)
    counts = {t: {k: len(v) for k, v in classes[t].items()} for t in TASKS}
    print(json.dumps(counts))

    rows = ["label\ttask\tclass\tn_sites\tshare_p_gt_0.5\tmedian_p\tauprc"]
    for item in args.score:
        label, directory = item.split("=", 1)
        for t in TASKS:
            pos = np.load(Path(directory) / f"{t}_positions0.npy").astype(np.int64)
            sc = np.load(Path(directory) / f"{t}_scores.npy").astype(np.float64)
            in_ref = np.isin(pos, truth[t].astype(np.int64))
            for cname, sites in classes[t].items():
                is_c = np.isin(pos, sites)
                if is_c.sum() == 0:
                    continue
                keep = is_c | ~in_ref
                rows.append("\t".join(map(str, [
                    label, t, cname, int(is_c.sum()), f"{(sc[is_c] > 0.5).mean():.4f}",
                    f"{np.median(sc[is_c]):.4g}",
                    f"{average_precision_score(is_c[keep], sc[keep]):.4f}"])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
