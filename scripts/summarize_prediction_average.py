#!/usr/bin/env python3
"""Prediction averaging vs weight averaging on chrX+ (per-isoform, lr 3e-4 / 1e-4).
Reads results/coleoptera_w1_checkpoint_average_perisoform_v1/per_seed.tsv (single, weight averages)
and the prediction-averaging ensembles; writes results/<tag>/per_seed.tsv and summary.tsv."""
import csv
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAG = "coleoptera_w1_prediction_average_perisoform_v1"


def metrics(sub):
    w = ROOT / "work/uniann" / TAG / sub / "chrX/vector_uniann_builtin_header"
    loc = {r["method"]: float(r["f1"]) for r in csv.DictReader(open(w / "locus_metrics.tsv"), delimiter="\t")}
    gap = next(csv.DictReader(open(w / "gap_locus_metrics.tsv"), delimiter="\t"))
    ap = pd.read_csv(ROOT / "artifacts/scores" / TAG / sub / "chrX/candidate_auprc.tsv", sep="\t").set_index("task").AUPRC
    return {"UniAnn_f1": loc["UniAnn"], "EU_f1": loc["EviAnn+UniAnn"], "gap_f1": float(gap["gap_f1"]),
            "recovered": int(gap["recovered_gap_loci"]), "start_AP": ap["start"], "stop_AP": ap["stop"],
            "AUPRC_mean": ap.mean()}


weight = pd.read_csv(ROOT / "results/coleoptera_w1_checkpoint_average_perisoform_v1/per_seed.tsv",
                     sep="\t", dtype={"lr": str})
weight = weight[weight.checkpoint.isin(["single", "pm1"])].replace({"checkpoint": {"pm1": "weight_pm1"}})
rows = [{"lr": lr, "seed": s, "checkpoint": "pred_pm1"} | metrics(f"{lr}/seed{s}/epoch_pm1")
        for lr in ("3e-4", "1e-4") for s in range(42, 47)]
per_seed = pd.concat([weight.drop(columns="best_epoch"), pd.DataFrame(rows)], ignore_index=True)
out = ROOT / "results" / TAG
per_seed.to_csv(out / "per_seed.tsv", sep="\t", index=False, float_format="%.4f")
cols = ["EU_f1", "UniAnn_f1", "gap_f1", "recovered", "AUPRC_mean", "start_AP", "stop_AP"]
summ = per_seed.groupby(["lr", "checkpoint"], sort=False)[cols].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
ens = pd.DataFrame([{"lr": lr, "ensemble": e} | metrics(f"{lr}/{e}") for lr in ("3e-4", "1e-4")
                    for e in ("seeds_single", "seeds_weight_pm1", "seeds_epoch_pm1")])
ens.to_csv(out / "seed_ensembles.tsv", sep="\t", index=False, float_format="%.4f")
summ.to_csv(out / "summary.tsv", sep="\t", float_format="%.4f")
pd.set_option("display.width", 250)
print(summ[[c for c in summ.columns if c.endswith("mean")] + ["EU_f1_std", "gap_f1_std"]].to_string(float_format=lambda v: f"{v:.3f}"))
print("\npaired pred_pm1 - weight_pm1:")
for lr, g in per_seed.groupby("lr", sort=False):
    a = g[g.checkpoint == "pred_pm1"].set_index("seed")[cols]; b = g[g.checkpoint == "weight_pm1"].set_index("seed")[cols]
    d = a - b
    print(f"  {lr}: " + "  ".join(f"{c} {d[c].mean():+.3f} ({(d[c] > 0).sum()}/5)" for c in cols))
print("\nseed ensembles (5 seeds):")
print(ens.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
