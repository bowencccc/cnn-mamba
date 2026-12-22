#!/usr/bin/env python3
"""When does checkpoint weight averaging help?

Panel A: Drosophila chrX+, averaging from a random initialization versus from
the Human+mouse+chicken seed-42 weights. Averaging gains about 2.5 locus-F1
points from a random start and nothing from the Human start, because the Human
start reaches its best validation AP at epoch 2 and the top-k epochs are all
still early in training.

Panel B: the same averages plus the Human chr1+ ones, placed by how far apart
the averaged checkpoints are. x is the largest pairwise relative L2 distance
``||a - b|| / sqrt(||a|| ||b||)`` over the trainable weights, y is the change in
strict locus F1 against that run's own single best checkpoint. Every average
below about 0.2 is safe; the two collapsed Human averages are the only points
past it, so a distance check before averaging would have caught them while
keeping the one average that helped (ap2, +4.5).

Distances come from scripts/checkpoint_weight_distances.py (seed 42 for the
Drosophila sweeps, whose per-seed distances agree to within 0.01).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out_dir = root / "results/human_checkpoint_averaging_figures"
dist_dir = out_dir / "distances"

GRAY, L_BLUE, BLUE, D_BLUE, ORANGE = "#9c9c9c", "#84b9f3", "#257de0", "#0f4a96", "#f47230"
RED = "#bf4722"
TEXT, MUTED = "#1a1a1a", "#6b6b6b"

# Panel A: Drosophila chrX+ UniAnn-only strict locus F1, mean over 5 seeds.
DMEL = {
    "random init": {
        "color": BLUE,
        "single best": 75.70, "ap2": 77.75, "ap3": 78.28, "ap4": 78.17,
    },
    "Human seed-42 init": {
        "color": ORANGE,
        "single best": 74.07, "ap2": 73.74, "ap3": 73.77, "ap4": 74.44,
    },
}
DMEL_ORDER = ["single best", "ap2", "ap3", "ap4"]

# Panel B: (distance file, label, F1 change vs that run's single best, colour, marker)
POINTS = [
    ("hmc_ap2", "Human RefSeq seed 42", 45.3 - 40.8, D_BLUE, "o"),
    ("hmc_ap3", "ap3", 16.0 - 40.8, D_BLUE, "o"),
    ("hmc_ap4", "ap4", 1.2 - 40.8, D_BLUE, "o"),
    ("ur_ap2", "Human EviAnn labels (union)", 40.98 - 40.94, BLUE, "s"),
    ("ur_ap3", "ap3", 41.18 - 40.94, BLUE, "s"),
    ("dmel_rand_ap2", "Drosophila random init", 77.75 - 75.70, L_BLUE, "^"),
    ("dmel_rand_ap3", "ap3", 78.28 - 75.70, L_BLUE, "^"),
    ("dmel_rand_ap4", "ap4", 78.17 - 75.70, L_BLUE, "^"),
    ("dmel_hmc_ap2", "Drosophila Human init", 73.74 - 74.07, ORANGE, "v"),
    ("dmel_hmc_ap3", "ap3", 73.77 - 74.07, ORANGE, "v"),
    ("dmel_hmc_ap4", "ap4", 74.44 - 74.07, ORANGE, "v"),
]
# Labels drawn next to a point: key -> (text, dx in points, dy in points, ha)
ANNOTATE = {
    "hmc_ap2": ("ap2 (epochs 3, 5)", -11, -4, "right"),
    "hmc_ap3": ("ap3 (epochs 2, 3, 5)", -11, -3, "right"),
    "hmc_ap4": ("ap4 (epochs 2, 3, 5, 6)", -11, -3, "right"),
}


def load_distance(key):
    path = dist_dir / f"{key}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())["max_pairwise"]


def panel_a(ax):
    width = 0.34
    for offset, (name, values) in zip((-width / 2, width / 2), DMEL.items()):
        xs = [i + offset for i in range(len(DMEL_ORDER))]
        ys = [values[k] for k in DMEL_ORDER]
        ax.plot(xs, ys, color=values["color"], linewidth=2, zorder=2,
                marker="o", markersize=9, markeredgecolor="white",
                markeredgewidth=2)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                        xytext=(0, 11), ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(len(DMEL_ORDER)))
    ax.set_xticklabels(["single\nbest", "ap2", "ap3", "ap4"])
    ax.set_ylim(72.5, 79.8)
    ax.set_ylabel("UniAnn-only strict locus F1 (chrX+)")
    ax.set_title("A · Averaging helps from a random start, not from the Human start",
                 loc="left", fontsize=11, color=TEXT, pad=26)
    ax.annotate("Drosophila, per-isoform 1 kb windows, lr 1e-4, mean of 5 seeds",
                xy=(0, 1.012), xycoords="axes fraction", fontsize=9, color=MUTED)
    ax.annotate("+2.6 from averaging", xy=(2, 78.28), xytext=(1.1, 79.3),
                fontsize=9.5, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, linewidth=1.2))
    ax.annotate("no gain", xy=(2.1, 73.77), xytext=(2.5, 72.95),
                fontsize=9.5, color=ORANGE,
                arrowprops=dict(arrowstyle="->", color=ORANGE, linewidth=1.2))
    ax.text(0.04, 78.62, "random init", color=BLUE, fontsize=10.5,
            fontweight="medium")
    ax.text(0.04, 73.15, "Human seed-42 init", color=ORANGE, fontsize=10.5,
            fontweight="medium")


def panel_b(ax):
    ax.axhline(0, color=GRAY, linewidth=1, zorder=1)
    ax.axvspan(0.3, 0.95, color=RED, alpha=0.06, zorder=0)
    ax.annotate("averages collapse", xy=(0.52, 1.5), fontsize=9.5, color=RED,
                ha="center")
    seen = set()
    for key, label, delta, color, marker in POINTS:
        distance = load_distance(key)
        if distance is None:
            continue
        legend = label if label.startswith(("Human", "Drosophila")) else None
        ax.scatter(distance, delta, s=95, color=color, marker=marker,
                   edgecolors="white", linewidths=1.6, zorder=3,
                   label=legend if legend not in seen else None)
        seen.add(legend)
        if key in ANNOTATE:
            text, dx, dy, ha = ANNOTATE[key]
            ax.annotate(text, (distance, delta), textcoords="offset points",
                        xytext=(dx, dy), ha=ha, fontsize=9, color=TEXT)
    ax.set_yscale("symlog", linthresh=5, linscale=0.9)
    ax.set_yticks([-40, -20, -5, 0, 5])
    ax.set_yticklabels(["−40", "−20", "−5", "0", "+5"])
    ax.set_ylim(-60, 12)
    ax.set_xscale("log")
    ax.set_xlim(0.015, 0.95)
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5])
    ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.set_xlabel("largest pairwise weight distance among the averaged checkpoints")
    ax.set_ylabel("change in strict locus F1 vs the single best checkpoint")
    ax.set_title("B · Collapse tracks how far apart the checkpoints are",
                 loc="left", fontsize=11, color=TEXT, pad=26)
    ax.annotate("Each run against its own single best checkpoint; y is split linear/log at ±5",
                xy=(0, 1.012), xycoords="axes fraction", fontsize=9, color=MUTED)
    ax.legend(frameon=False, loc="lower left", fontsize=9.5,
              handletextpad=0.4, borderpad=0.2)


def main():
    plt.rcParams.update({
        "font.size": 10, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#d4d4d4",
        "axes.labelsize": 10, "figure.dpi": 150,
    })
    figure, axes = plt.subplots(1, 2, figsize=(13.4, 5.4),
                               gridspec_kw={"width_ratios": [1, 1.25]})
    for ax in axes:
        ax.grid(axis="y", color="#ececec", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    panel_a(axes[0])
    panel_b(axes[1])
    figure.subplots_adjust(left=0.065, right=0.985, top=0.855, bottom=0.185, wspace=0.24)
    figure.text(0.065, 0.045,
                "apK = arithmetic mean of the model state dicts of the top-K epochs by validation mean AP. "
                "Human: chr1+, UniAnn-only strict locus F1. Drosophila: chrX+, same metric, mean of 5 seeds.",
                fontsize=8.5, color=MUTED)
    figure.text(0.065, 0.018,
                "Distance = max over pairs of ||a − b|| / sqrt(||a|| · ||b||) on the concatenated trainable weights "
                "(scripts/checkpoint_weight_distances.py; seed 42 for the Drosophila sweeps).",
                fontsize=8.5, color=MUTED)
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        figure.savefig(out_dir / f"checkpoint_averaging_when_it_works.{suffix}")
    print(f"wrote {out_dir}/checkpoint_averaging_when_it_works.png")


if __name__ == "__main__":
    main()
