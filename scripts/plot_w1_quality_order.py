#!/usr/bin/env python3
"""Plot the five-seed W1 label-quality ordering experiment at lr=1e-4."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results/coleoptera_w1_quality_order_lr1e4_v1"
ORDER = ["shuffle", "hq_first", "lq_first"]
LABELS = ["Shuffle", "HQ first", "LQ first"]
COLORS = ["#2A78D6", "#E66A2C", "#2A9D6F"]
INK, MUTED, GRID = "#171717", "#66645F", "#E1E0DC"


def plot_panel(ax, data, column, title, ylim):
    wide = data.pivot(index="seed", columns="arm", values=column)[ORDER]
    x = np.arange(len(ORDER), dtype=float)

    for seed, row in wide.iterrows():
        ax.plot(x, row.values, color="#C8C7C3", lw=1.25, alpha=0.9, zorder=1)
        ax.scatter(x, row.values, s=31, color=COLORS, edgecolor="white", lw=0.8, zorder=2)

    for i, arm in enumerate(ORDER):
        values = wide[arm]
        mean, sd = values.mean(), values.std(ddof=1)
        ax.errorbar(i, mean, yerr=sd, fmt="o", color=COLORS[i], markeredgecolor="white",
                    markeredgewidth=1.2, markersize=9, capsize=5, elinewidth=2.2, zorder=4)
        ax.text(i, mean + (ylim[1] - ylim[0]) * 0.055, f"{mean:.4f}\n± {sd:.4f}",
                ha="center", va="bottom", fontsize=9.5, color=INK, fontweight="semibold")

    shuffle = wide["shuffle"]
    for i, arm in enumerate(ORDER[1:], start=1):
        delta = (wide[arm] - shuffle).mean()
        ax.text(i, ylim[0] + (ylim[1] - ylim[0]) * 0.035, f"Δ vs shuffle {delta:+.4f}",
                ha="center", va="bottom", fontsize=8.5, color=MUTED)

    ax.set_xticks(x, LABELS)
    ax.set_xlim(-0.45, 2.45)
    ax.set_ylim(*ylim)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_ylabel("3L validation mean AP")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)


def main():
    data = pd.read_csv(RESULT_DIR / "per_seed.tsv", sep="\t")
    expected = {(arm, seed) for arm in ORDER for seed in range(42, 47)}
    observed = set(zip(data["arm"], data["seed"]))
    if observed != expected or len(data) != 15:
        raise ValueError("Expected exactly three arms × five seeds (42–46)")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
    plot_panel(axes[0], data, "best_val_mean_ap", "(a) Best epoch", (0.858, 0.905))
    plot_panel(axes[1], data, "epoch15_val_mean_ap", "(b) Epoch 15", (0.790, 0.866))

    fig.suptitle("Label-quality ordering at lr 1e-4 (1 kb per-isoform windows, five paired seeds)",
                 x=0.06, y=0.985, ha="left", fontsize=14, color=INK, fontweight="semibold")
    fig.text(0.06, 0.012,
             "Thin lines connect identical random seeds. Large markers show mean ± sample SD. "
             "3L validation only; UniAnn/locus F1 was not evaluated.",
             fontsize=9.2, color=MUTED, ha="left")
    fig.tight_layout(rect=(0.035, 0.065, 1, 0.93), w_pad=3.2)

    for ext in ("png", "pdf"):
        fig.savefig(RESULT_DIR / f"quality_order_validation.{ext}", dpi=220, bbox_inches="tight")
    print(f"wrote {RESULT_DIR / 'quality_order_validation.png'}")


if __name__ == "__main__":
    main()
