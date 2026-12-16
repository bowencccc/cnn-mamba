#!/usr/bin/env python3
"""Drosophila chrX+: checkpoint weight averaging from a random start and from
the Human+mouse+chicken seed-42 weights.

Five seeds per group, per-isoform 1 kb windows, lr 1e-4, fixed 15 epochs. Each
panel draws the per-seed values as faint dots and the five-seed mean as a line,
so the gap between the two initializations can be read against the seed spread.

Input: figures/dmel_init_averaging.tsv, one row per (init, seed, model) with
chrX+ candidate AUPRC and the UniAnn 08eaf15 strict-gffcompare locus metrics.
"""
import csv
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out_dir = root / "results/coleoptera_w1_init_hmc_checkpoint_average_topk_v1/figures"

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT, MUTED = "#1a1a1a", "#6b6b6b"
MODELS = ["single", "ap2", "ap3", "ap4"]
TICKS = ["single\nbest", "ap2", "ap3", "ap4"]
GROUPS = [("random", "random init", BLUE), ("human", "Human seed-42 init", ORANGE)]
PANELS = [
    ("UniAnn_f1", "UniAnn-only strict locus F1 (%)", "Locus F1, model alone"),
    ("EU_f1", "EviAnn+UniAnn strict locus F1 (%)", "Locus F1, model + EviAnn"),
    ("predicted_loci", "loci predicted by UniAnn", "Predicted loci"),
    ("donor", "AUPRC", "donor site AUPRC"),
    ("acceptor", "AUPRC", "acceptor site AUPRC"),
    ("start", "AUPRC", "start codon AUPRC"),
]
REFERENCE_LOCI = 1027


def main():
    rows = list(csv.DictReader(open(out_dir / "dmel_init_averaging.tsv"), delimiter="\t"))
    plt.rcParams.update({
        "font.size": 10, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#d4d4d4",
        "figure.dpi": 150,
    })
    figure, axes = plt.subplots(2, 3, figsize=(13.6, 7.6))
    for ax, (column, ylabel, title) in zip(axes.ravel(), PANELS):
        for init, label, color in GROUPS:
            means = []
            for index, model in enumerate(MODELS):
                values = [float(r[column]) for r in rows
                          if r["init"] == init and r["model"] == model]
                means.append(st.mean(values))
                ax.scatter([index] * len(values), values, s=18, color=color,
                           alpha=0.33, zorder=2, linewidths=0)
            ax.plot(range(len(MODELS)), means, color=color, linewidth=2,
                    marker="o", markersize=7.5, markeredgecolor="white",
                    markeredgewidth=1.8, zorder=3, label=label)
        if column == "predicted_loci":
            ax.axhline(REFERENCE_LOCI, color=GRAY, linestyle="--", linewidth=1.2,
                       zorder=1)
            ax.annotate(f"{REFERENCE_LOCI:,} RefSeq reference loci", xy=(0.02, 0.9),
                        xycoords="axes fraction", fontsize=8.5, color=MUTED)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(TICKS)
        ax.set_xlim(-0.4, len(MODELS) - 0.6)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, pad=8)
        ax.grid(axis="y", color="#ececec", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].legend(frameon=False, loc="lower right", fontsize=9.5)
    figure.suptitle(
        "Drosophila chrX+: checkpoint averaging from a random start vs from Human weights",
        x=0.012, y=0.975, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    figure.text(0.012, 0.935,
                "Coleoptera EviAnn labels, per-isoform 1 kb windows, lr 1e-4, 15 epochs. "
                "Dots = 5 seeds, line = their mean.", fontsize=9.5, color=MUTED)
    figure.subplots_adjust(left=0.055, right=0.99, top=0.885, bottom=0.085,
                           hspace=0.42, wspace=0.26)
    for suffix in ("png", "pdf"):
        figure.savefig(out_dir / f"dmel_init_averaging.{suffix}")
    print(f"wrote {out_dir}/dmel_init_averaging.png")


if __name__ == "__main__":
    main()
