"""Strict locus sensitivity and precision stratified by genomic span (and CDS exon count).

Inputs are existing gffcompare outputs; nothing is re-run.
- Sensitivity: reference loci are gffcompare-style exon-overlap clusters of the
  reference GTF (uniann_evaluate.reference_locus_map). A locus is found when
  any of its transcripts has class '=' in the method's .refmap.
- Precision: query loci are the `locus` records of the method's gffread -M
  output (*.merged.gff). A query locus is correct when any of its transcripts
  has class '=' in the .tmap.

usage: stratify_locus_accuracy.py --reference-gtf REF --output TSV \
           NAME=WORKDIR:PREFIX [NAME=WORKDIR:PREFIX ...]
  e.g. OrionGeno=work/oriongeno/human_chr1/eval_species:external
"""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import pandas as pd

from cnn_mamba.uniann_evaluate import reference_locus_map

SPAN_BINS = [0, 10_000, 30_000, 100_000, float("inf")]
SPAN_LABELS = ["<10kb", "10-30kb", "30-100kb", ">=100kb"]
EXON_BINS = [0, 3, 6, 11, float("inf")]
EXON_LABELS = ["1-3", "4-6", "7-11", ">=12"]


def reference_loci(reference_gtf):
    loci = reference_locus_map(reference_gtf)
    exons = defaultdict(list)
    for line in Path(reference_gtf).read_text().splitlines():
        fields = line.split("\t")
        if len(fields) < 9 or fields[2] != "exon":
            continue
        tid = re.search(r'transcript_id "([^"]+)"', fields[8]).group(1)
        exons[tid].append((int(fields[3]), int(fields[4])))
    rows = defaultdict(lambda: {"start": float("inf"), "end": 0, "exons": 0, "tids": []})
    for tid, blocks in exons.items():
        row = rows[loci[tid]]
        row["start"] = min(row["start"], min(s for s, _ in blocks))
        row["end"] = max(row["end"], max(e for _, e in blocks))
        row["exons"] = max(row["exons"], len(blocks))
        row["tids"].append(tid)
    frame = pd.DataFrame([{"locus": str(k), "span": v["end"] - v["start"] + 1,
                           "exons": v["exons"], "tids": v["tids"]} for k, v in rows.items()])
    return frame


def query_loci(merged_gff, tmap):
    exact = set(pd.read_csv(tmap, sep="\t", dtype=str).query("class_code == '='")["qry_id"])
    rows = []
    for line in Path(merged_gff).read_text().splitlines():
        fields = line.split("\t")
        if len(fields) < 9 or fields[2] != "locus":
            continue
        transcripts = re.search(r"transcripts=([^;]+)", fields[8]).group(1).split(",")
        rows.append({"span": int(fields[4]) - int(fields[3]) + 1,
                     "correct": any(t in exact for t in transcripts)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-gtf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("methods", nargs="+")
    args = parser.parse_args()

    reference = reference_loci(args.reference_gtf)
    reference["span_bin"] = pd.cut(reference["span"], SPAN_BINS, labels=SPAN_LABELS, right=False)
    reference["exon_bin"] = pd.cut(reference["exons"], EXON_BINS, labels=EXON_LABELS, right=True)
    rows = []
    for spec in args.methods:
        name, rest = spec.split("=", 1)
        workdir, prefix = rest.rsplit(":", 1)
        workdir = Path(workdir)
        refmap = next(workdir.glob(f"{prefix}.*merged.gff.refmap"))
        tmap = next(workdir.glob(f"{prefix}.*merged.gff.tmap"))
        exact = set(pd.read_csv(refmap, sep="\t", dtype=str).query("class_code == '='")["ref_id"])
        found = reference["tids"].map(lambda tids: any(t in exact for t in tids))
        query = query_loci(workdir / f"{prefix}.merged.gff", tmap)
        query["span_bin"] = pd.cut(query["span"], SPAN_BINS, labels=SPAN_LABELS, right=False)
        for stratum, column in (("span", "span_bin"), ("exons", "exon_bin")):
            for label, group in reference.groupby(column, observed=False):
                row = {"method": name, "stratum": stratum, "bin": label,
                       "ref_loci": len(group), "found": int(found[group.index].sum())}
                row["sn"] = 100 * row["found"] / row["ref_loci"] if row["ref_loci"] else float("nan")
                if stratum == "span":
                    q = query[query["span_bin"] == label]
                    row["pred_loci"] = len(q)
                    row["pr"] = 100 * q["correct"].mean() if len(q) else float("nan")
                rows.append(row)
        rows.append({"method": name, "stratum": "all", "bin": "all",
                     "ref_loci": len(reference), "found": int(found.sum()),
                     "sn": 100 * found.mean(), "pred_loci": len(query),
                     "pr": 100 * query["correct"].mean()})
    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, sep="\t", index=False, float_format="%.1f")
    for stratum in ("all", "span", "exons"):
        sub = frame[frame["stratum"] == stratum]
        print(f"\n== {stratum}")
        print(sub.pivot_table(index="method", columns="bin", values="sn", sort=False, observed=False)
              .round(1).to_string())
        if stratum != "exons":
            print("-- precision")
            print(sub.pivot_table(index="method", columns="bin", values="pr", sort=False, observed=False)
                  .round(1).to_string())
    counts = frame[(frame["stratum"] != "all")].drop_duplicates(["stratum", "bin"])[["stratum", "bin", "ref_loci"]]
    print("\nreference loci per bin:\n" + counts.to_string(index=False))


if __name__ == "__main__":
    main()
