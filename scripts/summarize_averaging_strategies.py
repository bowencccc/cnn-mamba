#!/usr/bin/env python3
"""chrX+ comparison of all checkpoint-averaging strategies (per-isoform, 5 seeds,
lr 3e-4 / 1.5e-4 / 1e-4). b = best epoch by 3L validation mean AP.

Per seed (weight space): single (epoch b), pm1 / pm2 / fwd2 (run_checkpoint_average_windows.sh),
vl2 / vl3 / w4f / w4b / even4 / odd4 (run_checkpoint_average_strategies.sh).
Per seed (output space, epochs b-1..b+1): prob_pm1 (run_prediction_average_eval.sh),
logit_pm1 (run_logit_average_eval.sh).
5-seed ensembles: prob_ / logit_ x seeds_single / seeds_weight_pm1 / seeds_epoch_pm1.

Single checkpoints all use the gap-selection per-epoch evaluation (same pipeline as
the averages). Missing evaluations are skipped and counted, so this can be re-run
while jobs are in progress. Writes results/<TAG>/{per_seed,summary,paired,seed_ensembles}.tsv.
"""
import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAG = "coleoptera_w1_checkpoint_average_strategies_v1"
WINDOW_TAG = "coleoptera_w1_checkpoint_average_perisoform_v1"
PROB_TAG = "coleoptera_w1_prediction_average_perisoform_v1"
LOGIT_TAG = "coleoptera_w1_logit_average_perisoform_v1"
LRS = {  # lr: (sweep, per-epoch evaluation tag)
    "3e-4": ("coleoptera_w1_seed_sweep_fixed15_perisoform_v1", "coleoptera_w1_gap_selection_perisoform_v1"),
    "1.5e-4": ("coleoptera_w1_seed_sweep_fixed15_perisoform_lr1p5e4_v1", "coleoptera_w1_gap_selection_perisoform_lr1p5e4_v1"),
    "1e-4": ("coleoptera_w1_seed_sweep_fixed15_perisoform_lr1e4_v1", "coleoptera_w1_gap_selection_perisoform_lr1e4_v1"),
}
ORDER = ["single", "pm1", "pm2", "fwd2", "vl2", "vl3", "w4b", "w4f", "even4", "odd4", "prob_pm1", "logit_pm1"]
COLS = ["EU_f1", "UniAnn_f1", "gap_f1", "recovered", "AUPRC_mean", "start_AP", "stop_AP"]
missing = []


def metrics(subtag):
    work = ROOT / "work/uniann" / subtag / "chrX/vector_uniann_builtin_header"
    auprc = ROOT / "artifacts/scores" / subtag / "chrX/candidate_auprc.tsv"
    if not (work / "gap_locus_metrics.tsv").is_file() or not auprc.is_file():
        missing.append(subtag)
        return None
    loc = {r["method"]: float(r["f1"]) for r in csv.DictReader(open(work / "locus_metrics.tsv"), delimiter="\t")}
    gap = next(csv.DictReader(open(work / "gap_locus_metrics.tsv"), delimiter="\t"))
    ap = pd.read_csv(auprc, sep="\t").set_index("task").AUPRC
    return {"UniAnn_f1": loc["UniAnn"], "EU_f1": loc["EviAnn+UniAnn"], "gap_f1": float(gap["gap_f1"]),
            "recovered": int(gap["recovered_gap_loci"]), "AUPRC_mean": ap.mean(),
            "start_AP": ap["start"], "stop_AP": ap["stop"]}


def main():
    strategies = pd.read_csv(ROOT / "results" / TAG / "strategies.tsv", sep="\t", dtype={"lr": str})
    rows = []
    for lr, (sweep, epoch_tag) in LRS.items():
        per_seed = pd.read_csv(ROOT / "results" / sweep / "per_seed.tsv", sep="\t")
        for seed, b in zip(per_seed.seed.astype(int), per_seed.best_epoch.astype(int)):
            subs = {"single": (f"{epoch_tag}/seed{seed}/epoch{b:03d}", f"{b}")}
            for w, (lo, hi) in {"pm1": (b - 1, b + 1), "pm2": (b - 2, b + 2), "fwd2": (b, b + 2)}.items():
                subs[w] = (f"{WINDOW_TAG}/{sweep}/seed{seed}/{w}", ",".join(map(str, range(lo, hi + 1))))
            for r in strategies[(strategies.lr == lr) & (strategies.seed == seed)].itertuples():
                subs[r.strategy] = (r.eval_subtag, r.epochs)
            pm1 = subs["pm1"][1]
            subs["prob_pm1"] = (f"{PROB_TAG}/{lr}/seed{seed}/epoch_pm1", pm1)
            subs["logit_pm1"] = (f"{LOGIT_TAG}/{lr}/seed{seed}/epoch_pm1", pm1)
            for name, (sub, epochs) in subs.items():
                m = metrics(sub)
                if m is not None:
                    rows.append({"lr": lr, "seed": seed, "best_epoch": b, "strategy": name,
                                 "n_checkpoints": len(epochs.split(",")), "epochs": epochs} | m)
    df = pd.DataFrame(rows)
    df["strategy"] = pd.Categorical(df.strategy, ORDER, ordered=True)
    df["lr"] = pd.Categorical(df.lr, list(LRS), ordered=True)
    df = df.sort_values(["lr", "strategy", "seed"])
    out = ROOT / "results" / TAG
    df.to_csv(out / "per_seed.tsv", sep="\t", index=False, float_format="%.4f")

    g = df.groupby(["lr", "strategy"], observed=True)
    summ = g[COLS].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.insert(0, "n_seeds", g.size())
    summ.to_csv(out / "summary.tsv", sep="\t", float_format="%.4f")

    paired = []
    for lr, sub in df.groupby("lr", observed=True):
        wide = sub.set_index(["strategy", "seed"])[COLS]
        for ref in ("single", "pm1"):
            if ref not in wide.index.get_level_values(0):
                continue
            base = wide.loc[ref]
            for s in ORDER:
                if s in (ref, "single") or s not in wide.index.get_level_values(0):
                    continue
                d = (wide.loc[s] - base).dropna()
                if d.empty:
                    continue
                paired.append({"lr": lr, "strategy": s, "vs": ref, "n_seeds": len(d)}
                              | {f"d_{c}": d[c].mean() for c in COLS}
                              | {f"wins_{c}": int((d[c] > 0).sum()) for c in ("EU_f1", "UniAnn_f1", "gap_f1")})
    paired = pd.DataFrame(paired)
    paired.to_csv(out / "paired.tsv", sep="\t", index=False, float_format="%.4f")

    ens = []
    for lr in LRS:
        for method, tag in (("prob", PROB_TAG), ("logit", LOGIT_TAG)):
            for e in ("seeds_single", "seeds_weight_pm1", "seeds_epoch_pm1"):
                m = metrics(f"{tag}/{lr}/{e}")
                if m is not None:
                    ens.append({"lr": lr, "method": method, "ensemble": e} | m)
    ens = pd.DataFrame(ens)
    ens.to_csv(out / "seed_ensembles.tsv", sep="\t", index=False, float_format="%.4f")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    show = ["n_seeds"] + [f"{c}_mean" for c in COLS] + ["EU_f1_std", "gap_f1_std"]
    print(summ[show].to_string(float_format=lambda v: f"{v:.3f}"))
    if not paired.empty:
        print("\npaired differences (mean over seeds; wins = seeds improved):")
        print(paired.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    if not ens.empty:
        print("\n5-seed ensembles:")
        print(ens.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n{len(missing)} evaluations not finished yet")


if __name__ == "__main__":
    main()
