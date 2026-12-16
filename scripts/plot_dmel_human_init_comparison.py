#!/usr/bin/env python3
"""Dmel 1 kb per-isoform sweep (lr 1e-4, 15 fixed epochs, seeds 42-46):
random initialization vs initialization from the Human+mouse+chicken
splice-from-Human seed-42 checkpoint.

Figure 1 (training_curves): train loss, validation loss and validation mean AP
per epoch; thin lines = seeds, thick line = mean over seeds, dots = each seed's
best (selected) epoch.
Figure 2 (chrx_metrics): chrX+ candidate AUPRC for the four site tasks and
strict locus F1 (UniAnn, EviAnn+UniAnn) at the best-val-AP epoch and at the
last epoch (15); dots = seeds, bar = mean.
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
runs = Path("/zfs/bchen103/cnn-mamba/runs")
ARMS = [  # label, sweep tag, color (reference categorical slots 1 and 2)
    ("random init", "coleoptera_w1_seed_sweep_fixed15_perisoform_lr1e4_v1", "#257de0"),
    ("Human init (H+M+C seed 42)",
     "coleoptera_w1_seed_sweep_fixed15_perisoform_lr1e4_init_hmcsplicehuman_v1", "#f47230"),
]
SEEDS = [42, 43, 44, 45, 46]
out_dir = root / "results" / ARMS[1][1] / "figures"
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def history(tag, seed):
    path = runs / tag / f"seed{seed}/chrxtrain/w1/results.json"
    return json.load(open(path))["history"]


def save(fig, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.08)
    print(out_dir / f"{name}.png")


# --- Figure 1: per-epoch curves ---------------------------------------------
CURVES = [("train_loss", "train loss"), ("validation_loss", "validation loss"),
          ("mean_AP", "validation mean AP (4 tasks)")]
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
for label, tag, color in ARMS:
    hists = [history(tag, s) for s in SEEDS]
    for ax, (key, title) in zip(axes, CURVES):
        for h in hists:
            ax.plot([r["epoch"] for r in h], [r[key] for r in h], color=color,
                    linewidth=0.8, alpha=0.35)
            if key == "mean_AP":
                best = max(h, key=lambda r: (r["mean_AP"], -r["epoch"]))
                ax.plot(best["epoch"], best["mean_AP"], "o", color=color, markersize=5,
                        markeredgecolor="white", markeredgewidth=1, zorder=4)
        epochs = [r["epoch"] for r in hists[0]]
        mean = [sum(h[i][key] for h in hists) / len(hists) for i in range(len(epochs))]
        ax.plot(epochs, mean, color=color, linewidth=2.2, label=label, zorder=3)
for ax, (key, title) in zip(axes, CURVES):
    ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)
    ax.set_xlabel("epoch")
    ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    style(ax)
axes[0].set_yscale("log")
axes[1].set_yscale("log")
handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.05, 1.06), ncol=2,
           frameon=False, fontsize=9)
fig.text(0.05, -0.04, "Dmel 1 kb per-isoform windows, lr 1e-4, 15 fixed epochs, seeds 42-46. "
         "Thin lines: seeds; thick: mean; dots: each seed's best-val-AP epoch "
         "(the checkpoint evaluated on chrX). Loss axes are log-scaled.",
         fontsize=7, color=TEXT2)
fig.tight_layout()
save(fig, "training_curves")

# --- Figure 2: chrX+ metrics at the best and the last epoch -------------------
METRICS = [("chrX_AUPRC_donor", "donor AUPRC", "{:.3f}"),
           ("chrX_AUPRC_acceptor", "acceptor AUPRC", "{:.3f}"),
           ("chrX_AUPRC_start", "start AUPRC", "{:.3f}"),
           ("chrX_AUPRC_stop", "stop AUPRC", "{:.3f}"),
           ("UniAnn_f1", "UniAnn locus F1 (%)", "{:.1f}"),
           ("EviAnn+UniAnn_f1", "EviAnn+UniAnn locus F1 (%)", "{:.1f}")]
WHEN = [("best val-AP epoch", ""), ("last epoch (15)", "last_epoch/")]


def per_seed(tag, sub):
    with open(root / "results" / tag / sub / "per_seed.tsv") as handle:
        return {int(r["seed"]): r for r in csv.DictReader(handle, delimiter="\t")}


tables = {(a, w): per_seed(tag, sub) for a, (_, tag, _) in enumerate(ARMS)
          for w, (_, sub) in enumerate(WHEN)}
fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.6))
for ax, (key, title, fmt) in zip(axes.flat, METRICS):
    lo, hi = 1e9, -1e9
    for w in range(len(WHEN)):
        for a, (label, _, color) in enumerate(ARMS):
            x = w * 1.0 + (a - 0.5) * 0.36
            vals = [float(tables[a, w][s][key]) for s in SEEDS]
            mean = sum(vals) / len(vals)
            lo, hi = min(lo, *vals), max(hi, *vals)
            ax.hlines(mean, x - 0.13, x + 0.13, color=color, linewidth=2.4, zorder=3,
                      label=label if w == 0 else None)
            ax.scatter([x + (i - 2) * 0.04 for i in range(len(vals))], vals, s=22,
                       color=color, edgecolor="white", linewidth=0.7, zorder=4)
            ax.text(x + 0.15, mean, fmt.format(mean), ha="left", va="center", fontsize=7.5,
                    color=TEXT, zorder=5)
    pad = (hi - lo) * 0.25 or 0.01
    ax.set_ylim(lo - pad, hi + pad * 1.6)
    ax.set_xlim(-0.55, 1.6)
    ax.set_xticks(range(len(WHEN)), [w for w, _ in WHEN])
    ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)
    style(ax)
handles, names = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.05, 1.04), ncol=2,
           frameon=False, fontsize=9)
fig.text(0.05, -0.02, "chrX+ (Dmel), Coleoptera-evidence EviAnn labels, strict gffcompare, "
         "UniAnn 08eaf15. Dots: seeds 42-46; horizontal tick and label: mean. "
         "Y axes are zoomed per panel (not from zero).", fontsize=7, color=TEXT2)
fig.tight_layout(h_pad=2.5)
save(fig, "chrx_metrics")
