#!/usr/bin/env python3
"""Slide-sized averaging figures: one metric per figure, one panel per peak lr.

windows_<metric>.png/pdf        single checkpoint b vs weight averages b±1, b±2, b..b+2
weight_vs_output_<metric>.png   single b, weight avg b±1, output avg b±1 (per seed)
Data: the same TSVs as scripts/plot_averaging_report.py (per-isoform windows, fixed 15 epochs,
seeds 42-46, chrX+ strict gffcompare, UniAnn 08eaf15).
Outputs: results/coleoptera_w1_prediction_average_perisoform_v1/figures/slides/
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
W = pd.read_csv(ROOT / "results/coleoptera_w1_checkpoint_average_perisoform_v1/per_seed.tsv", sep="\t", dtype={"lr": str})
P = pd.read_csv(ROOT / "results/coleoptera_w1_prediction_average_perisoform_v1/per_seed.tsv", sep="\t", dtype={"lr": str})
OUT = ROOT / "results/coleoptera_w1_prediction_average_perisoform_v1/figures/slides"
OUT.mkdir(parents=True, exist_ok=True)

COL = {"3e-4": "#1c5fb0", "1.5e-4": "#127a69", "1e-4": "#c84d14"}
LRS = [lr for lr in COL if lr in set(W.lr)]
INK, INK2, GRID = "#111111", "#444444", "#dddddd"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK2, "axes.linewidth": 1.2,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
                     "xtick.major.width": 1.2, "ytick.major.width": 1.2})
METRICS = {"EU_f1": ("EviAnn+UniAnn strict locus F1 (%)", "{:.1f}"),
           "gap_f1": ("Gap-locus F1 (loci EviAnn misses)", "{:.3f}"),
           "AUPRC_mean": ("Site AUPRC (mean of donor/acceptor/start/stop)", "{:.3f}")}
SHORT = {"EU_f1": "EviAnn+UniAnn F1", "gap_f1": "Gap-locus F1", "AUPRC_mean": "site AUPRC"}
SEED_MARK = {42: "o", 43: "s", 44: "^", 45: "v", 46: "D"}
JIT = {42: -0.16, 43: -0.08, 44: 0.0, 45: 0.08, 46: 0.16}


def seeds(ax, df, lr, cats, col, fmt):
    g = df[df.lr == lr]
    for seed, s in g.groupby("seed"):
        s = s.set_index("checkpoint").reindex(cats)
        xs = [x + JIT[seed] for x in range(len(cats))]
        ax.plot(xs, s[col], color=COL[lr], alpha=0.55, lw=2, zorder=2)
        ax.scatter(xs, s[col], marker=SEED_MARK[seed], s=110, color=COL[lr], edgecolor="white",
                   linewidth=1.2, zorder=3)
    m = g.groupby("checkpoint")[col].mean().reindex(cats)
    for x, mu in enumerate(m):
        ax.hlines(mu, x - 0.28, x + 0.28, color=INK, lw=4, zorder=4)
        ax.text(x + 0.3, mu, fmt.format(mu), fontsize=15, fontweight="bold", color=INK, va="center",
                ha="left", zorder=5, bbox=dict(fc="white", ec="none", pad=1, alpha=0.85))


def legend(fig, extra=()):
    hs = [plt.Line2D([], [], ls="", marker=SEED_MARK[s], color=INK2, mec="white", ms=11, label=f"seed {s}")
          for s in SEED_MARK]
    hs.append(plt.Line2D([], [], color=INK, lw=4, label="mean"))
    fig.legend(handles=hs + list(extra), loc="upper center", ncol=len(hs) + len(extra), frameon=False,
               fontsize=14, bbox_to_anchor=(0.5, 0.935), handletextpad=0.3, columnspacing=1.2)


def panel(ax, lr, ticks, ylabel):
    ax.set_xticks(range(len(ticks)), ticks, fontsize=14)
    ax.set_xlim(-0.5, len(ticks) - 0.25)
    ax.set_title(f"peak lr {lr}", fontsize=18, fontweight="bold", color=COL[lr], loc="left")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=1, zorder=0)


def save(fig, name):
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)


for col, (label, fmt) in METRICS.items():
    # weight-averaging windows
    cats = ["single", "pm1", "pm2", "fwd2"]
    ticks = ["single\nepoch b", "avg\nb−1…b+1", "avg\nb−2…b+2", "avg\nb…b+2"]
    fig, axes = plt.subplots(1, len(LRS), figsize=(7 * len(LRS), 7.2), squeeze=False)
    for ax, lr in zip(axes[0], LRS):
        seeds(ax, W, lr, cats, col, fmt)
        panel(ax, lr, ticks, label if ax is axes[0, 0] else "")
    fig.suptitle(f"Checkpoint (weight) averaging — {SHORT[col]}", x=0.01, ha="left", fontsize=20, fontweight="bold")
    legend(fig)
    save(fig, f"windows_{col}")

    # weight vs output averaging of epochs b-1..b+1
    cats = ["single", "weight_pm1", "pred_pm1"]
    ticks = ["single\nepoch b", "avg\nweights", "avg\noutputs"]
    fig, axes = plt.subplots(1, len(LRS), figsize=(6.2 * len(LRS), 7.2), squeeze=False)
    for ax, lr in zip(axes[0], LRS):
        seeds(ax, P, lr, cats, col, fmt)
        panel(ax, lr, ticks, label if ax is axes[0, 0] else "")
    fig.suptitle(f"Weight vs output averaging (b−1…b+1) — {SHORT[col]}", x=0.01, ha="left",
                 fontsize=20, fontweight="bold")
    legend(fig)
    save(fig, f"weight_vs_output_{col}")
print(sorted(p.name for p in OUT.glob("*.png")))
