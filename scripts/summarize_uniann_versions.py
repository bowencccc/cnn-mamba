#!/usr/bin/env python3
"""Locus-level F1 (UniAnn, EviAnn+UniAnn) per evaluation, for each UniAnn work-dir variant.

For every tag/sub listed in a spec TSV (columns: group, tag, sub, chrom-dir) it reads
work/uniann/<tag>/<sub>/chrX/vector_uniann_builtin_header<suffix>/{uniann,eviann_uniann}.stats
for each suffix given with --suffix (default: '' = UniAnn 08eaf15 and '_6ee7c92' = 6ee7c92) and writes a TSV.
F1 = 2*Sn*Pr/(Sn+Pr) of the 'Locus level' line (cnn_mamba.uniann_evaluate.parse_stats).
Ensembles have no chrom dir: pass --ensemble to use work/uniann/<tag>/chrX/... (see spec).
"""
import argparse
import csv
import sys
from pathlib import Path

from cnn_mamba.uniann_evaluate import parse_stats


def f1s(base, suffix):
    d = base / f"vector_uniann_builtin_header{suffix}"
    try:
        return parse_stats(d / "uniann.stats")["f1"], parse_stats(d / "eviann_uniann.stats")["f1"]
    except (FileNotFoundError, RuntimeError):
        return None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", type=Path, required=True,
                   help="TSV: group<TAB>tag<TAB>sub  (sub '-' for ensemble tags laid out as work/uniann/<tag>/chrX)")
    p.add_argument("--suffix", nargs="+", default=["", "_6ee7c92"])
    p.add_argument("--work-root", type=Path, default=Path("work/uniann"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = []
    for line in a.spec.read_text().splitlines():
        if not line.strip():
            continue
        group, tag, sub = line.split("\t")
        base = a.work_root / tag / "chrX" if sub == "-" else a.work_root / tag / sub / "chrX"
        row = {"group": group, "tag": tag, "sub": sub}
        for s in a.suffix:
            u, e = f1s(base, s)
            name = s.lstrip("_") or "old"
            row[f"uniann_{name}"] = "" if u is None else f"{u:.2f}"
            row[f"eviann_uniann_{name}"] = "" if e is None else f"{e:.2f}"
        rows.append(row)
    with a.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(a.output, len(rows), "rows")


if __name__ == "__main__":
    sys.exit(main())
