#!/usr/bin/env python3
"""Overview of every averaging scheme tried on Dmel 1 kb per-isoform seeds.

Gain over the single checkpoint b (best epoch by 3L validation mean AP),
paired by seed, for EviAnn+UniAnn and UniAnn-only strict locus F1 on chrX+.
Rows: weight averaging over fixed epoch windows, weight averaging of the
lowest-validation-loss epochs, within-seed output averaging (probability /
pre-softmax logit), and 5-seed output ensembles (one value each, shown as the
difference from the mean single-checkpoint F1 of the 5 seeds).

Inputs: results/coleoptera_w1_checkpoint_average_strategies_v1/
{per_seed,seed_ensembles}.tsv. Outputs: figures/averaging_strategies.{png,pdf}
and averaging_strategies_table.tsv in the same directory.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results/coleoptera_w1_checkpoint_average_strategies_v1"
OUT = SRC / "figures"
OUT.mkdir(exist_ok=True)

# Reference palette slots 1-3 (validated all-pairs); fixed lr -> hue mapping.
LR_COLOR = {"3e-4": "#257de0", "1.5e-4": "#00b894", "1e-4": "#f47230"}
LRS = list(LR_COLOR)
INK, INK2, MUTED, GRID = "#191919", "#666666", "#9a9a9a", "#e6e6e6"

GROUPS = [
    ("Weight averaging, fixed epoch window", [
        ("pm1", "b−1 … b+1"),
        ("pm2", "b−2 … b+2"),
        ("fwd2", "b … b+2"),
        ("w4b", "b−2 … b+1"),
        ("w4f", "b−1 … b+2"),
        ("even4", "even epochs in b−3 … b+4"),
        ("odd4", "odd epochs in b−3 … b+4"),
    ]),
    ("Weight averaging, lowest validation loss", [
        ("vl2", "2 lowest-val-loss epochs"),
        ("vl3", "3 lowest-val-loss epochs"),
    ]),
    ("Output averaging within a seed, b−1 … b+1", [
        ("prob_pm1", "mean of probabilities"),
        ("logit_pm1", "mean of logits (pre-softmax)"),
    ]),
    ("5-seed ensembles (one value, vs mean single)", [
        ("prob/seeds_single", "probabilities of 5 × b"),
        ("logit/seeds_single", "logits of 5 × b"),
        ("prob/seeds_weight_pm1", "probabilities of 5 × weight avg b±1"),
        ("logit/seeds_weight_pm1", "logits of 5 × weight avg b±1"),
        ("prob/seeds_epoch_pm1", "probabilities of 15 models (5 × b±1)"),
        ("logit/seeds_epoch_pm1", "logits of 15 models (5 × b±1)"),
    ]),
]
METRICS = [("EU_f1", "Δ EviAnn+UniAnn F1 vs single checkpoint"),
           ("UniAnn_f1", "Δ UniAnn-only F1 vs single checkpoint")]

per_seed = pd.read_csv(SRC / "per_seed.tsv", sep="\t", dtype={"lr": str})
ensembles = pd.read_csv(SRC / "seed_ensembles.tsv", sep="\t", dtype={"lr": str})
single = per_seed[per_seed.strategy == "single"].set_index(["lr", "seed"])

rows = []  # one record per (lr, strategy): mean/sd delta and per-seed deltas
for lr in LRS:
    for _, items in GROUPS:
        for key, _ in items:
            record = {"lr": lr, "strategy": key}
            if "/" in key:
                method, ensemble = key.split("/")
                hit = ensembles[(ensembles.lr == lr) & (ensembles.method == method)
                                & (ensembles.ensemble == ensemble)]
                for metric, _ in METRICS:
                    base = single.loc[lr][metric].mean()
                    record[f"{metric}_mean"] = float(hit[metric].iloc[0]) - base
                    record[f"{metric}_sd"] = float("nan")
                    record[f"{metric}_seeds"] = []
                record["n"] = 1
            else:
                sub = per_seed[(per_seed.lr == lr) & (per_seed.strategy == key)].set_index("seed")
                for metric, _ in METRICS:
                    delta = sub[metric] - single.loc[lr].loc[sub.index][metric]
                    record[f"{metric}_mean"] = float(delta.mean())
                    record[f"{metric}_sd"] = float(delta.std(ddof=1))
                    record[f"{metric}_seeds"] = delta.tolist()
                    record[f"{metric}_wins"] = int((delta > 0).sum())
                record["n"] = len(sub)
            rows.append(record)
table = pd.DataFrame(rows)

# y positions: groups top to bottom, a gap between groups
ypos, labels, headers, y = {}, [], [], 0.0
for title, items in GROUPS:
    headers.append((y, title))
    y += 0.9
    for key, label in items:
        ypos[key] = y
        labels.append((y, label))
        y += 1.0
    y += 0.5
DODGE = {"3e-4": -0.24, "1.5e-4": 0.0, "1e-4": 0.24}
# x ranges; the one seed outside (lr 1e-4, even4) is drawn at the edge with its value
XLIM = {"EU_f1": (-3.0, 3.6), "UniAnn_f1": (-7.5, 7.0)}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": MUTED, "xtick.color": INK2, "ytick.color": INK2,
    "axes.labelcolor": INK2,
})
fig, axes = plt.subplots(1, 2, figsize=(15.5, 10.5), sharey=True,
                         gridspec_kw={"wspace": 0.06})
for ax, (metric, xlabel) in zip(axes, METRICS):
    ax.axvline(0, color=INK2, lw=1.2, zorder=1)
    for gy, _ in headers[1:]:
        ax.axhline(gy - 0.5, color=GRID, lw=1, zorder=0)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    lo, hi = XLIM[metric]
    for _, r in table.iterrows():
        yy = ypos[r.strategy] + DODGE[r.lr]
        color = LR_COLOR[r.lr]
        seeds = r[f"{metric}_seeds"]
        mean = r[f"{metric}_mean"]
        if seeds:
            sd = r[f"{metric}_sd"]
            ax.plot([max(mean - sd, lo), min(mean + sd, hi)], [yy, yy],
                    color=color, lw=2, solid_capstyle="butt", zorder=3)
            inside = [v for v in seeds if lo <= v <= hi]
            ax.scatter(inside, [yy] * len(inside), s=16, color=color, alpha=0.45,
                       edgecolor="white", lw=0.5, zorder=5)
            for v in seeds:
                if v < lo:  # off-scale seed: arrow at the edge with its value
                    ax.scatter([lo], [yy], marker="<", s=40, color=color, zorder=5)
                    ax.annotate(f"{v:.1f}", (lo, yy), xytext=(8, -9),
                                textcoords="offset points", fontsize=8, color=INK2)
            ax.scatter([mean], [yy], s=64, color=color, edgecolor="white", lw=1.5, zorder=6)
            right = min(max([mean + sd] + inside), hi)
        else:
            ax.scatter([mean], [yy], s=150, marker="*", color=color,
                       edgecolor="white", lw=1.0, zorder=6)
            right = mean
        if r.lr == "3e-4":  # direct labels: lr 3e-4 means only
            ax.annotate(f"{mean:+.1f}", (right, yy), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(lo, hi)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks([p for p, _ in labels])
axes[0].set_yticklabels([t for _, t in labels], fontsize=10)
for gy, title in headers:
    axes[0].annotate(title, (0, gy), xycoords=("axes fraction", "data"),
                     xytext=(-262, 0), textcoords="offset points",
                     fontsize=10.5, fontweight="bold", color=INK, va="center")
axes[0].set_ylim(y - 0.3, -0.6)

handles = [Line2D([], [], marker="o", color=LR_COLOR[lr], lw=2, markersize=8,
                  markeredgecolor="white", label=f"peak lr {lr}: mean ± SD over 5 seeds")
           for lr in LRS]
seed_h = Line2D([], [], marker="o", color=MUTED, lw=0, alpha=0.6, markersize=5,
                label="one seed (paired with its own single checkpoint)")
star_h = Line2D([], [], marker="*", color=MUTED, lw=0, markersize=12,
                label="5-seed ensemble (single value)")
blank = Line2D([], [], lw=0, label=" ")
handles = [handles[0], seed_h, handles[1], star_h, handles[2], blank]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.945), ncol=3,
           frameon=False, fontsize=9.5, handletextpad=0.5, columnspacing=1.6)

pm1 = table[(table.lr == "3e-4") & (table.strategy == "pm1")].iloc[0]
prob = table[(table.lr == "3e-4") & (table.strategy == "prob_pm1")].iloc[0]
best_ens = table[(table.lr == "3e-4") & table.strategy.str.contains("/")].EU_f1_mean.max()
fig.suptitle(
    "At lr 3e-4 every averaging scheme beats the single checkpoint in all 5 seeds (EviAnn+UniAnn F1: weights b±1 "
    f"{pm1.EU_f1_mean:+.1f}, probabilities b±1 {prob.EU_f1_mean:+.1f});\n"
    "at lower lr the gains shrink and within-seed output averaging can hurt. "
    f"Combining 5 seeds adds the most (up to {best_ens:+.1f} at 3e-4).",
    x=0.02, y=0.995, ha="left", fontsize=13, color=INK)
fig.text(0.02, 0.012,
         "Dmel, Coleoptera-evidence EviAnn labels, 1 kb per-isoform windows, fixed 15 epochs, seeds 42–46; chrX+ strict "
         "gffcompare, UniAnn 08eaf15; chrX is in the training set.\n"
         "b = best epoch by 3L validation mean AP (chrX never used for selection). Single checkpoint b: EviAnn+UniAnn F1 "
         + ", ".join(f"{single.loc[lr]['EU_f1'].mean():.1f}" for lr in LRS)
         + " and UniAnn F1 " + ", ".join(f"{single.loc[lr]['UniAnn_f1'].mean():.1f}" for lr in LRS)
         + " at lr 3e-4 / 1.5e-4 / 1e-4.",
         fontsize=9, color=INK2, va="bottom")
fig.subplots_adjust(left=0.27, right=0.98, top=0.86, bottom=0.085)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"averaging_strategies.{ext}", dpi=200 if ext == "png" else None)

out = table.drop(columns=[c for c in table.columns if c.endswith("_seeds")])
label_of = {k: f"{g} | {l}" for g, items in GROUPS for k, l in items}
out.insert(2, "description", out.strategy.map(label_of))
for column in ("EU_f1_wins", "UniAnn_f1_wins"):
    out[column] = out[column].astype("Int64")
out = out[[c for c in out.columns if c != "n"] + ["n"]]
out.to_csv(OUT / "averaging_strategies_table.tsv", sep="\t", index=False, float_format="%.3f")
print(OUT / "averaging_strategies.png")
