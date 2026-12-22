#!/usr/bin/env python3
"""Training curves of the three Human runs whose checkpoints were averaged.

Row 1: train and validation loss per epoch (log-scaled).
Row 2: validation mean AP, the quantity the top-k rule ranks epochs by, with
the epochs each average used marked underneath and the chr1 outcome printed.

The point of the figure is that nothing in these curves separates the averages
that helped from the ones that collapsed: ap4 destroys union_rodentia using
epochs 6, 7, 8 and 11, all of them on a flat, well-converged plateau.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
runs = Path("/zfs/bchen103/cnn-mamba/runs/human")
out_dir = root / "results/human_checkpoint_averaging_figures"

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT, MUTED, GRID, AXIS = "#1a1a1a", "#6b6b6b", "#ececec", "#d4d4d4"
# Status red, kept well clear of the validation-loss orange
# (OKLab dE 28.6 normal, 25.3 under the worst CVD simulation).
RED = "#8c1d2f"

RUNS = [
    {
        "path": "human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42/chr1held",
        "title": "H+M+C RefSeq, seed 42",
        "subtitle": "chr1 held out \u00b7 6 epochs \u00b7 best 3",
        "single": 40.80,
        "averages": [("ap2", [3, 5], 45.3), ("ap3", [2, 3, 5], 16.0),
                     ("ap4", [2, 3, 5, 6], 1.2)],
    },
    {
        "path": "human_union_rodentia_labels_v1/chr1held",
        "title": "union_rodentia EviAnn",
        "subtitle": "chr1 held out \u00b7 11 epochs \u00b7 best 8",
        "single": 40.94,
        "averages": [("ap2", [7, 8], 40.98), ("ap3", [6, 7, 8], 41.18),
                     ("ap4", [6, 7, 8, 11], 4.62)],
    },
    {
        "path": "human_rodentia_joint_frame_beta010_es5_bf16_perisoform_all_v1/chr1train",
        "title": "perisoform_all EviAnn",
        "subtitle": "chr1 in train \u00b7 8 epochs \u00b7 best 5",
        "single": 41.11,
        "averages": [("ap2", [5, 6], 41.90), ("ap3", [4, 5, 6], 40.71),
                     ("ap4", [4, 5, 6, 8], 41.48)],
    },
]
COLLAPSE = -5.0  # locus F1 points below the single model that counts as a collapse


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def history(path):
    return json.load(open(runs / path / "results.json"))["history"]


plt.rcParams.update({
    "font.size": 10, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS,
    "figure.dpi": 150,
})

figure, axes = plt.subplots(2, 3, figsize=(13.6, 8.2))

for column, spec in enumerate(RUNS):
    rows = history(spec["path"])
    epochs = [r["epoch"] for r in rows]
    best = max(rows, key=lambda r: (r["mean_AP"], -r["epoch"]))

    loss_ax = axes[0][column]
    loss_ax.plot(epochs, [r["train_loss"] for r in rows], color=BLUE, linewidth=2.2,
                 label="train loss", zorder=3)
    loss_ax.plot(epochs, [r["validation_loss"] for r in rows], color=ORANGE,
                 linewidth=2.2, label="validation loss", zorder=3)
    loss_ax.set_yscale("log")
    loss_ax.set_ylabel("loss (log scale)", fontsize=9.5)
    loss_ax.set_title(spec["title"], loc="left", fontsize=11, color=TEXT, pad=16)
    loss_ax.annotate(spec["subtitle"], xy=(0, 1.02), xycoords="axes fraction",
                     fontsize=8.5, color=MUTED)

    ap_ax = axes[1][column]
    ap_ax.plot(epochs, [r["mean_AP"] for r in rows], color=BLUE, linewidth=2.2,
               zorder=3)
    ap_ax.plot(best["epoch"], best["mean_AP"], "o", color=BLUE, markersize=8,
               markeredgecolor="white", markeredgewidth=1.8, zorder=4)
    ap_ax.annotate(f"best (epoch {best['epoch']})",
                   xy=(best["epoch"], best["mean_AP"]), xytext=(0, 9),
                   textcoords="offset points", ha="center", fontsize=8.5, color=MUTED)
    ap_ax.set_ylabel("validation mean AP", fontsize=9.5)

    span = max(r["mean_AP"] for r in rows) - min(r["mean_AP"] for r in rows)
    floor = min(r["mean_AP"] for r in rows)
    ap_ax.set_ylim(floor - span * 1.05, max(r["mean_AP"] for r in rows) + span * 0.22)
    for index, (name, used, f1) in enumerate(spec["averages"]):
        y = floor - span * (0.22 + 0.26 * index)
        delta = f1 - spec["single"]
        color = RED if delta <= COLLAPSE else MUTED
        ap_ax.plot(used, [y] * len(used), "o", color=color, markersize=5.5,
                   zorder=4, clip_on=False)
        ap_ax.plot([min(used), max(used)], [y, y], color=color, linewidth=1.0,
                   alpha=0.55, zorder=3)
        mark = "\u2717 " if delta <= COLLAPSE else ""
        ap_ax.annotate(f"{mark}{name}  {delta:+.1f} F1", xy=(epochs[-1] + 0.25, y),
                       va="center", ha="left", fontsize=8.5, color=color,
                       fontweight="semibold" if delta <= COLLAPSE else "normal",
                       annotation_clip=False)
    ap_ax.set_xlabel("epoch")

    for ax in (loss_ax, ap_ax):
        ax.set_xticks(epochs)
        ax.set_xlim(epochs[0] - 0.4, epochs[-1] + 0.4)
        style(ax)
    ap_ax.set_xlim(epochs[0] - 0.4, epochs[-1] + 0.4)

handles, names = axes[0][0].get_legend_handles_labels()
figure.legend(handles, names, frameon=False, fontsize=9.5, ncol=2,
              loc="upper right", bbox_to_anchor=(0.988, 0.992))
figure.suptitle(
    "Human chr1: the training curves do not tell you which checkpoint average will collapse",
    x=0.012, y=0.975, ha="left", fontsize=13, fontweight="bold", color=TEXT)
figure.text(0.012, 0.935,
            "Three Human runs whose epoch checkpoints were weight-averaged. "
            "Dots under each AP curve mark the epochs that went into that average; "
            "red marks a collapse.", fontsize=9.5, color=MUTED)
figure.text(0.012, 0.012,
            "F1 change is UniAnn-only strict locus F1 on chr1+ against the run's own "
            "single best checkpoint (40.80 / 40.94 / 41.11). A collapse (\u2717) is "
            "\u2265 5 F1 points lost.\nunion_rodentia ap4 averages epochs 6, 7, 8 and 11 "
            "\u2014 all on a flat plateau, all with converged loss \u2014 and still loses "
            "36 F1, so neither the loss curves nor the AP curve predicts it.",
            fontsize=8, color=MUTED, linespacing=1.6)
figure.tight_layout(rect=(0.0, 0.065, 1.0, 0.915), h_pad=3.2)
out_dir.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    figure.savefig(out_dir / f"human_averaging_curves.{ext}", dpi=200,
                   bbox_inches="tight", pad_inches=0.08)
print(out_dir / "human_averaging_curves.png")
