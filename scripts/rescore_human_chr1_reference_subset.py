"""Re-score existing Human chr1+ predictions against a RefSeq NM_-only reference.

The default chr1+ reference (NC_000001.11.p.CDS.uniq.gtf) mixes curated NM_ and
Gnomon-predicted XM_ transcripts. This rebuilds the reference from the
pre-merge CDS-as-exon GTF keeping only NM_ transcripts (filtering before
gffread -M, because -M can keep an XM_ ID for a structure an NM_ shares), and
re-runs the strict comparison for each method, alone and merged with EviAnn.

Variants
  full       all transcripts (rebuilt; must reproduce the published 1,027 loci)
  nm         NM_ only; predictions at XM_-only loci count as novel (false)
  nm_masked  NM_ only; query transcripts whose exons overlap an XM_-only locus
             and no NM_ locus are removed from every query before scoring

Inputs are the gffread -T normalized GTFs the evaluations already wrote, so no
model or UniAnn is re-run.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess

import pandas as pd

from cnn_mamba.uniann_evaluate import (
    exact_reference_loci, parse_stats, reference_locus_map, strict_compare,
)

TID = re.compile(r'transcript_id "([^"]+)"')


def read_gtf(path):
    lines = [l for l in Path(path).read_text().splitlines() if l and not l.startswith("#")]
    return lines


def exons_by_transcript(lines):
    """Plus-strand exon intervals per transcript; CDS rows stand in for exons
    when a transcript has none (gffread -T of CDS-only input writes only CDS)."""
    blocks = {"exon": defaultdict(list), "CDS": defaultdict(list)}
    for line in lines:
        f = line.split("\t")
        if len(f) > 8 and f[2] in blocks and f[6] == "+":
            blocks[f[2]][TID.search(f[8]).group(1)].append((int(f[3]), int(f[4])))
    exons = dict(blocks["CDS"])
    exons.update(blocks["exon"])
    return exons


def build_reference(gffread, source_lines, keep, destination, work):
    raw = work / f"{destination.stem}.premerge.gtf"
    raw.write_text("\n".join(l for l in source_lines if keep(TID.search(l).group(1))) + "\n")
    subprocess.run([str(gffread), "-M", "-T", str(raw), "-o", str(destination)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return destination


def xm_only_mask(premerge_gtf):
    """Exon intervals of loci with no NM_ member, and of loci with one."""
    loci = reference_locus_map(premerge_gtf)
    exons = exons_by_transcript(read_gtf(premerge_gtf))
    members = defaultdict(list)
    for tid, locus in loci.items():
        members[locus].append(tid)
    xm_only, nm = [], []
    for tids in members.values():
        target = nm if any("NM_" in t for t in tids) else xm_only
        target.extend(iv for t in tids for iv in exons[t])
    return sorted(xm_only), sorted(nm), sum(
        not any("NM_" in t for t in tids) for tids in members.values())


def overlaps(intervals, sorted_ivs):
    import bisect
    starts = [s for s, _ in sorted_ivs]
    max_len = max((e - s for s, e in sorted_ivs), default=0)
    for s, e in intervals:
        i = bisect.bisect_right(starts, e)
        j = bisect.bisect_left(starts, s - max_len)
        if any(sorted_ivs[k][1] >= s for k in range(j, i)):
            return True
    return False


def masked_copy(src, dst, xm_ivs, nm_ivs):
    lines = read_gtf(src)
    exons = exons_by_transcript(lines)
    drop = {t for t, ivs in exons.items() if overlaps(ivs, xm_ivs) and not overlaps(ivs, nm_ivs)}
    keep = [l for l in lines if not (TID.search(l) and TID.search(l).group(1) in drop)]
    Path(dst).write_text("\n".join(keep) + "\n")
    return len(drop)


def score(gffread, gffcompare, reference, query, eviann, work, name):
    work.mkdir(parents=True, exist_ok=True)
    rows = {}
    stats, _ = strict_compare(gffread, gffcompare, reference, query, "alone", work)
    rows["alone"] = parse_stats(stats)
    base_stats, base_refmap = strict_compare(gffread, gffcompare, reference, eviann, "eviann", work)
    rows["eviann"] = parse_stats(base_stats)
    combined = work / "union.concat.gtf"
    with combined.open("w") as out:
        for path in (eviann, query):
            out.writelines(l for l in open(path) if not l.startswith("#"))
    union_stats, union_refmap = strict_compare(gffread, gffcompare, reference, combined, "union", work)
    rows["union"] = parse_stats(union_stats)
    base = exact_reference_loci(base_refmap, reference)
    union = exact_reference_loci(union_refmap, reference)
    rows["gap"] = {"available": rows["eviann"]["reference_loci"] - len(base),
                   "recovered": len(union - base),
                   "gap_precision": len(union - base) / rows["alone"]["predicted_loci"]}
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, default=Path("data/processed/human_chr1_plus_eval_v1"))
    parser.add_argument("--uniann-root", type=Path, default=Path.home() / "UniAnn-latest")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eviann-gtf", type=Path, required=True,
                        help="gffread -T normalized chr1+ EviAnn GTF")
    parser.add_argument("methods", nargs="+", help="NAME=normalized_query.gtf")
    args = parser.parse_args()
    bindir = args.uniann_root.resolve() / "bin"
    gffread, gffcompare = bindir / "gffread", bindir / "gffcompare"
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)

    premerge = args.eval_root / "refseq_chr1_plus_cds_as_exons.gtf"
    lines = read_gtf(premerge)
    refs = {
        "full": build_reference(gffread, lines, lambda t: True, work / "ref_full.gtf", work),
        "nm": build_reference(gffread, lines, lambda t: "NM_" in t, work / "ref_nm.gtf", work),
    }
    refs["nm_masked"] = refs["nm"]
    xm_ivs, nm_ivs, n_xm_only = xm_only_mask(premerge)

    queries = {"EviAnn": args.eviann_gtf}
    queries.update({spec.split("=", 1)[0]: Path(spec.split("=", 1)[1]) for spec in args.methods})
    masked = {}
    for name, path in queries.items():
        dst = work / "masked" / f"{name}.gtf"
        dst.parent.mkdir(exist_ok=True)
        masked[name] = (dst, masked_copy(path, dst, xm_ivs, nm_ivs))

    records = []
    for variant, reference in refs.items():
        for name, path in queries.items():
            if name == "EviAnn":
                continue
            query = masked[name][0] if variant == "nm_masked" else path
            eviann = masked["EviAnn"][0] if variant == "nm_masked" else args.eviann_gtf
            r = score(gffread, gffcompare, reference.resolve(), query.resolve(), eviann.resolve(),
                      work / variant / name, name)
            for kind in ("eviann", "alone", "union"):
                records.append({"variant": variant, "method": name, "query": kind,
                                **{k: r[kind][k] for k in ("sn", "pr", "f1", "reference_loci",
                                                           "predicted_loci", "matched_loci")}})
            records.append({"variant": variant, "method": name, "query": "gap",
                            "reference_loci": r["gap"]["available"],
                            "matched_loci": r["gap"]["recovered"],
                            "pr": 100 * r["gap"]["gap_precision"]})
    frame = pd.DataFrame(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, sep="\t", index=False, float_format="%.2f")
    (args.output.with_suffix(".json")).write_text(json.dumps({
        "xm_only_loci": n_xm_only,
        "masked_query_transcripts": {k: v[1] for k, v in masked.items()},
        "references": {k: str(v) for k, v in refs.items()},
    }, indent=2) + "\n")
    print(f"XM_-only loci masked: {n_xm_only}; removed query transcripts:",
          {k: v[1] for k, v in masked.items()})
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
