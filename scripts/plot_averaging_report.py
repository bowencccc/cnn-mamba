#!/usr/bin/env python3
"""Presentation figures: checkpoint (weight) averaging and output (prediction) averaging.

Fig 1 averaging_windows: single 3L-mean-AP checkpoint b vs weight averages b±1, b±2, b..b+2.
Fig 2 weight_vs_output: weight vs output averaging of epochs b-1..b+1, and 5-seed output ensembles.
Per-isoform windows, fixed 15 epochs, seeds 42-46, chrX+ strict gffcompare (UniAnn 08eaf15).
Outputs: results/coleoptera_w1_prediction_average_perisoform_v1/figures/
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
W = pd.read_csv(ROOT / "results/coleoptera_w1_checkpoint_average_perisoform_v1/per_seed.tsv", sep="\t", dtype={"lr": str})
P = pd.read_csv(ROOT / "results/coleoptera_w1_prediction_average_perisoform_v1/per_seed.tsv", sep="\t", dtype={"lr": str})
E = pd.read_csv(ROOT / "results/coleoptera_w1_prediction_average_perisoform_v1/seed_ensembles.tsv", sep="\t", dtype={"lr": str})
OUT = ROOT / "results/coleoptera_w1_prediction_average_perisoform_v1/figures"
OUT.mkdir(exist_ok=True)
COL = {"3e-4": "#2a78d6", "1.5e-4": "#1f9e89", "1e-4": "#eb6834"}
LRS = [lr for lr in COL if lr in set(W.lr)]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK2, "font.size": 10.5})
METRICS = [("EU_f1", "Strict locus F1 (%)", "EviAnn+UniAnn F1", "{:.1f}"),
           ("gap_f1", "Gap-locus F1", "Gap-locus F1 (loci EviAnn misses)", "{:.3f}"),
           ("AUPRC_mean", "Mean AUPRC", "Site AUPRC (donor/acc/start/stop)", "{:.3f}")]
SEED_MARK = {42: "o", 43: "s", 44: "^", 45: "v", 46: "D"}
JIT = {42: -0.12, 43: -0.06, 44: 0.0, 45: 0.06, 46: 0.12}


def strip(ax, df, lr, cats, col, fmt):
    g = df[df.lr == lr]
    for seed, s in g.groupby("seed"):
        s = s.set_index("checkpoint").reindex(cats)
        xs = [x + JIT[seed] for x in range(len(cats))]
        ax.plot(xs, s[col], color=COL[lr], alpha=0.5, lw=1.1, zorder=2)
        ax.scatter(xs, s[col], marker=SEED_MARK[seed], s=34, color=COL[lr], edgecolor="white",
                   linewidth=0.7, zorder=3)
    m = g.groupby("checkpoint")[col].mean().reindex(cats)
    for x, mu in enumerate(m):
        ax.hlines(mu, x - 0.2, x + 0.2, color=INK, lw=2.4, zorder=4)
        ax.text(x + 0.22, mu, fmt.format(mu), fontsize=9, color=INK, va="center", ha="left", zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))


def finish(ax, ticks, ylabel, title, show_ticks):
    ax.set_xticks(range(len(ticks)), ticks if show_ticks else [""] * len(ticks), fontsize=9.5)
    ax.set_xlim(-0.5, len(ticks) - 0.3)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontsize=11.5, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)


def legend_handles(extra=()):
    hs = [plt.Line2D([], [], ls="", marker=SEED_MARK[s], color=MUTED, mec="white", ms=7, label=f"seed {s}")
          for s in SEED_MARK]
    hs.append(plt.Line2D([], [], color=INK, lw=2.4, label="mean of 5 seeds"))
    return hs + list(extra)


def row_label(ax, lr):
    ax.text(-0.2, 0.5, f"peak lr {lr}", transform=ax.transAxes, rotation=90, va="center", ha="center",
            fontsize=12, color=COL[lr], fontweight="bold")


# ---- Figure 1: averaging windows ------------------------------------------------
cats = ["single", "pm1", "pm2", "fwd2"]
ticks = ["single\ncheckpoint b", "average\nb−1 … b+1", "average\nb−2 … b+2", "average\nb … b+2"]
fig, axes = plt.subplots(len(LRS), 3, figsize=(16, 3.6 * len(LRS) + 1.4), squeeze=False)
for r, lr in enumerate(LRS):
    for c, (col, yl, title, fmt) in enumerate(METRICS):
        ax = axes[r, c]
        strip(ax, W, lr, cats, col, fmt)
        finish(ax, ticks, yl, title if r == 0 else None, r == len(LRS) - 1)
    row_label(axes[r, 0], lr)
d = {lr: (W[(W.lr == lr) & (W.checkpoint == "pm1")].set_index("seed").EU_f1
          - W[(W.lr == lr) & (W.checkpoint == "single")].set_index("seed").EU_f1) for lr in LRS}
fig.suptitle("Averaging the weights of epochs around the selected epoch improves every seed "
             + "(" + ", ".join(f"lr {lr}: +{d[lr].mean():.1f} F1, {(d[lr] > 0).sum()}/5 seeds" for lr in LRS) + ")",
             x=0.01, ha="left", fontsize=13, color=INK)
fig.legend(handles=legend_handles(), loc="upper right", ncol=6, frameon=False, fontsize=9.5,
           bbox_to_anchor=(1.0, 0.955))
fig.text(0.01, 0.01, "b = best epoch by 3L validation mean AP (chrX not used for selection); window widths fixed in advance. "
         "\nPer-isoform windows, fixed 15 epochs, seeds 42–46; chrX+ strict gffcompare, UniAnn 08eaf15. "
         "Markers: individual seeds (lines connect the same seed); black bar: mean. chrX is in the training set.",
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0.02, 0.05, 1, 0.93))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"averaging_windows.{ext}", dpi=200)

# ---- Figure 2: weight vs output averaging, seed ensembles ------------------------
cats = ["single", "weight_pm1", "pred_pm1"]
ens = ["seeds_single", "seeds_weight_pm1"]
ticks = ["single\ncheckpoint b", "average\nweights\nb−1 … b+1", "average\noutputs\nb−1 … b+1",
         "5 seeds:\nsingle b", "5 seeds:\nweight avg\nb−1 … b+1"]
fig, axes = plt.subplots(len(LRS), 3, figsize=(17, 3.8 * len(LRS) + 1.6), squeeze=False)
for r, lr in enumerate(LRS):
    for c, (col, yl, title, fmt) in enumerate(METRICS):
        ax = axes[r, c]
        strip(ax, P, lr, cats, col, fmt)
        e = E[E.lr == lr].set_index("ensemble").reindex(ens)
        xs = [len(cats) + i for i in range(len(ens))]
        ax.scatter(xs, e[col], marker="*", s=220, color=COL[lr], edgecolor="white", linewidth=0.8, zorder=3)
        for x, v in zip(xs, e[col]):
            ax.text(x + 0.14, v, fmt.format(v), fontsize=9, color=INK, va="center", ha="left")
        ax.axvline(len(cats) - 0.5, color=GRID, lw=1.2)
        finish(ax, ticks, yl, title if r == 0 else None, r == len(LRS) - 1)
        if r == 0:
            ax.text(0.98, 0.03, "5 seeds averaged", transform=ax.transAxes, fontsize=8.5, color=MUTED,
                    va="bottom", ha="right")
    row_label(axes[r, 0], lr)
fig.suptitle("Within a seed, averaging weights beats averaging outputs on loci (outputs win on site AUPRC); "
             "combining seeds adds ~1 F1 more", x=0.01, ha="left", fontsize=13, color=INK)
star = plt.Line2D([], [], ls="", marker="*", color=MUTED, ms=12, label="5-seed output ensemble")
fig.legend(handles=legend_handles([star]), loc="upper right", ncol=7, frameon=False, fontsize=9.5,
           bbox_to_anchor=(1.0, 0.955))
fig.text(0.01, 0.01, "Output averaging = mean of per-position site probabilities and of vector-scaled 4-state frame "
         "probabilities, then the same UniAnn export. Stars: one 5-seed ensemble (no SD).\n"
         "Likely cause of the locus-level gap: averaged probabilities are flatter, and calibration was not refitted.",
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0.02, 0.05, 1, 0.93))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"weight_vs_output_averaging.{ext}", dpi=200)

# ---- table for slides --------------------------------------------------------------
rows = []
for lr in LRS:
    for name, sub, key in (("single b", W, "single"), ("weight avg b±1", W, "pm1"), ("weight avg b±2", W, "pm2"),
                           ("weight avg b..b+2", W, "fwd2"), ("output avg b±1", P, "pred_pm1")):
        g = sub[(sub.lr == lr) & (sub.checkpoint == key)]
        rows.append({"lr": lr, "model": name, **{c: f.format(g[c].mean()) + " ± " + f.format(g[c].std())
                                                  for c, _, _, f in METRICS}})
    for name, key in (("5-seed ens. of single b", "seeds_single"), ("5-seed ens. of weight avg b±1", "seeds_weight_pm1"),
                      ("5-seed ens. of 15 epoch outputs", "seeds_epoch_pm1")):
        e = E[(E.lr == lr) & (E.ensemble == key)].iloc[0]
        rows.append({"lr": lr, "model": name, **{c: f.format(e[c]) for c, _, _, f in METRICS}})
t = pd.DataFrame(rows)
t.to_csv(OUT / "averaging_table.tsv", sep="\t", index=False)
print(t.to_string(index=False))
