#!/usr/bin/env python3
"""Summarise scripts/run_checkpoint_average_windows.sh: chrX+ metrics of the
3L-mean-AP-selected single checkpoint vs averages pm1 / pm2 / fwd2 around it.
Single 3e-4 checkpoints use the gap-selection evaluation (same pipeline, Gap F1
available); 1e-4 single checkpoints use the sweep's own best_model evaluation."""
import csv
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAG = "coleoptera_w1_checkpoint_average_perisoform_v1"
SWEEPS = {"coleoptera_w1_seed_sweep_fixed15_perisoform_v1": "3e-4",
          "coleoptera_w1_seed_sweep_fixed15_perisoform_lr1e4_v1": "1e-4"}


def metrics(work, scores):
    loc = {r["method"]: float(r["f1"]) for r in csv.DictReader(open(work / "locus_metrics.tsv"), delimiter="\t")}
    gap = next(csv.DictReader(open(work / "gap_locus_metrics.tsv"), delimiter="\t"))
    ap = pd.read_csv(scores / "candidate_auprc.tsv", sep="\t").set_index("task").AUPRC
    return {"UniAnn_f1": loc["UniAnn"], "EU_f1": loc["EviAnn+UniAnn"], "gap_f1": float(gap["gap_f1"]),
            "recovered": int(gap["recovered_gap_loci"]), "start_AP": ap["start"], "stop_AP": ap["stop"],
            "AUPRC_mean": ap.mean()}


rows = []
for sweep, lr in SWEEPS.items():
    per_seed = pd.read_csv(ROOT / "results" / sweep / "per_seed.tsv", sep="\t")
    for _, p in per_seed.iterrows():
        seed, b = int(p.seed), int(p.best_epoch)
        if lr == "3e-4":
            sub = f"coleoptera_w1_gap_selection_perisoform_v1/seed{seed}/epoch{b:03d}"
            single = metrics(ROOT / "work/uniann" / sub / "chrX/vector_uniann_builtin_header",
                             ROOT / "artifacts/scores" / sub / "chrX")
        else:
            sub = f"{sweep}/seed{seed}/chrxtrain/w1"
            single = metrics(ROOT / "work/uniann" / sub / "vector_uniann_builtin_header",
                             ROOT / "artifacts/scores" / sub)
        rows.append({"lr": lr, "seed": seed, "best_epoch": b, "checkpoint": "single"} | single)
        for w in ("pm1", "pm2", "fwd2"):
            sub = f"{TAG}/{sweep}/seed{seed}/{w}"
            rows.append({"lr": lr, "seed": seed, "best_epoch": b, "checkpoint": w}
                        | metrics(ROOT / "work/uniann" / sub / "chrX/vector_uniann_builtin_header",
                                  ROOT / "artifacts/scores" / sub / "chrX"))
df = pd.DataFrame(rows)
out = ROOT / "results" / TAG
df.to_csv(out / "per_seed.tsv", sep="\t", index=False, float_format="%.4f")
cols = ["EU_f1", "UniAnn_f1", "gap_f1", "AUPRC_mean", "start_AP", "stop_AP"]
summ = df.groupby(["lr", "checkpoint"], sort=False)[cols].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ.to_csv(out / "summary.tsv", sep="\t", float_format="%.4f")
print(summ.to_string(float_format=lambda v: f"{v:.3f}"))
print("\npaired difference vs single (mean, #seeds improved):")
for lr, g in df.groupby("lr", sort=False):
    s = g[g.checkpoint == "single"].set_index("seed")
    for w in ("pm1", "pm2", "fwd2"):
        a = g[g.checkpoint == w].set_index("seed")
        d = a[cols] - s[cols]
        print(f"  {lr} {w:<4} " + "  ".join(f"{c} {d[c].mean():+.3f} ({(d[c] > 0).sum()}/5)" for c in cols))
