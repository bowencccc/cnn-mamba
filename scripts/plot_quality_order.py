#!/usr/bin/env python3
"""Label-quality ordering: feeding high- or low-quality windows first instead of
shuffling, at two window sizes.

Figure 1 (quality_order_curves): train loss, validation loss and validation mean
AP per epoch for the 10 kb arms; one line per arm, dots = each arm's best
(selected) epoch.
Figure 2 (quality_order_metrics): per-arm validation AP at the best epoch and at
epoch 15 for both experiments, and the chrX+ strict locus metrics for the 10 kb
arms; dots = seeds, line = their mean.

The 1 kb arms (five paired seeds, random initialization) were trained on
cybertron and only validation metrics were published for them -- UniAnn was not
run, so they appear in the validation panels only. The 10 kb arms (seed 42,
Human seed-42 initialization) were trained here and evaluated on chrX+.
"""
import csv
import re
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out_dir = root / "results/quality_order_figures"
w1_dir = root / "results/coleoptera_w1_quality_order_lr1e4_v1"
W10_TAG = "coleoptera_w10_perisoform_lr1e4_nowarmup_init_hmcsplicehuman_{}_v1"

# Reference categorical slots 1 and 2, plus a deep green re-stepped for CVD:
# every pair separates by OKLab dE >= 24 in normal vision and >= 17.7 under
# deuteran/protan/tritan simulation.
BLUE, ORANGE, GREEN, GRAY = "#257de0", "#f47230", "#005F4B", "#9c9c9c"
TEXT, MUTED, GRID, AXIS = "#1a1a1a", "#6b6b6b", "#ececec", "#d4d4d4"

ARMS = ["shuffle", "hq_first", "lq_first"]
W10_DIR = {"shuffle": "shuffle", "hq_first": "hqfirst", "lq_first": "lqfirst"}
ARM_COLOR = {"shuffle": BLUE, "hq_first": ORANGE, "lq_first": GREEN}
TICKS = ["shuffle\n(control)", "HQ first", "LQ first"]
SEEDS = [42, 43, 44, 45, 46]
REFERENCE_LOCI = 1070

EXPERIMENTS = [
    ("w1", "1 kb, random init (5 seeds)", BLUE),
    ("w10", "10 kb, Human seed-42 init (1 seed)", ORANGE),
]
EPOCH_RE = re.compile(
    r"Epoch (\d+): train loss=([\d.]+); validation loss=([\d.]+); "
    r"mean FlyBase AP=([\d.]+)"
)


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight",
                    pad_inches=0.08)
    print(out_dir / f"{name}.png")


def w10_history(arm):
    log = (root / "runs" / W10_TAG.format(W10_DIR[arm])
           / "seed42/chrxtrain/w10/training_log.txt")
    rows = []
    for line in log.read_text().splitlines():
        m = EPOCH_RE.search(line)
        if m:
            rows.append({"epoch": int(m.group(1)), "train_loss": float(m.group(2)),
                         "validation_loss": float(m.group(3)),
                         "mean_AP": float(m.group(4))})
    if len(rows) != 15:
        raise ValueError(f"{arm}: expected 15 epochs, found {len(rows)}")
    return rows


def w10_metrics(arm):
    path = root / "results" / W10_TAG.format(W10_DIR[arm]) / "per_seed.tsv"
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    if len(rows) != 1:
        raise ValueError(f"{path}: expected one seed row")
    return rows[0]


def w1_table():
    rows = list(csv.DictReader(open(w1_dir / "per_seed.tsv"), delimiter="\t"))
    seen = {(r["arm"], int(r["seed"])) for r in rows}
    if seen != {(a, s) for a in ARMS for s in SEEDS}:
        raise ValueError("expected three arms x seeds 42-46 in the 1 kb table")
    return {(r["arm"], int(r["seed"])): r for r in rows}


plt.rcParams.update({
    "font.size": 10, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS,
    "figure.dpi": 150,
})

w1 = w1_table()
w10_hist = {arm: w10_history(arm) for arm in ARMS}
w10_best = {arm: w10_metrics(arm) for arm in ARMS}

# --- Figure 1: per-epoch curves, 10 kb ---------------------------------------
CURVES = [("train_loss", "train loss"), ("validation_loss", "validation loss"),
          ("mean_AP", "validation mean AP (4 tasks)")]
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
for arm in ARMS:
    history = w10_hist[arm]
    for ax, (key, _) in zip(axes, CURVES):
        ax.plot([r["epoch"] for r in history], [r[key] for r in history],
                color=ARM_COLOR[arm], linewidth=2.2, zorder=3,
                label=TICKS[ARMS.index(arm)].replace("\n", " "))
        if key == "mean_AP":
            best = max(history, key=lambda r: (r["mean_AP"], -r["epoch"]))
            ax.plot(best["epoch"], best["mean_AP"], "o", color=ARM_COLOR[arm],
                    markersize=6, markeredgecolor="white", markeredgewidth=1.4,
                    zorder=4)
for ax, (_, title) in zip(axes, CURVES):
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, pad=8)
    ax.set_xlabel("epoch")
    ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    style(ax)
axes[0].set_yscale("log")
axes[1].set_yscale("log")
handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.045, 1.07), ncol=3,
           frameon=False, fontsize=9.5)
fig.text(0.045, -0.10,
         "Dmel 10 kb per-isoform windows, lr 1e-4, no warmup, 15 fixed epochs, seed 42, "
         "initialized from the Human seed-42 model. Dots: each arm's best-val-AP epoch\n"
         "(the checkpoint evaluated on chrX) \u2014 epoch 1 in all three. Arms differ only "
         "in the order windows are presented within an epoch; each sees all 32,139 "
         "windows every epoch. Loss axes are log-scaled.",
         fontsize=7.5, color=MUTED, linespacing=1.6)
fig.tight_layout()
save(fig, "quality_order_curves")

# --- Figure 2: per-arm metrics ------------------------------------------------
def values(experiment, arm, panel):
    """Per-seed values for one arm, or [] when that experiment lacks the metric."""
    if experiment == "w1":
        if panel == "best":
            return [float(w1[(arm, s)]["best_val_mean_ap"]) for s in SEEDS]
        if panel == "epoch15":
            return [float(w1[(arm, s)]["epoch15_val_mean_ap"]) for s in SEEDS]
        if panel == "delta15":
            return [float(w1[(arm, s)]["epoch15_val_mean_ap"])
                    - float(w1[("shuffle", s)]["epoch15_val_mean_ap"]) for s in SEEDS]
        return []
    if panel == "best":
        return [float(w10_best[arm]["val_mean_AP"])]
    if panel == "epoch15":
        return [w10_hist[arm][-1]["mean_AP"]]
    if panel == "delta15":
        return [w10_hist[arm][-1]["mean_AP"] - w10_hist["shuffle"][-1]["mean_AP"]]
    if panel == "UniAnn_f1":
        return [float(w10_best[arm]["UniAnn_f1"])]
    if panel == "EU_f1":
        return [float(w10_best[arm]["EviAnn+UniAnn_f1"])]
    if panel == "loci":
        return [float(w10_best[arm]["UniAnn_predicted_loci"])]
    return []


PANELS = [
    ("best", "3L validation mean AP", "Validation AP at the best epoch"),
    ("epoch15", "3L validation mean AP", "Validation AP at epoch 15"),
    ("delta15", "\u0394 validation mean AP", "Epoch-15 change vs shuffle"),
    ("UniAnn_f1", "UniAnn-only strict locus F1 (%)", "chrX locus F1, model alone"),
    ("EU_f1", "EviAnn+UniAnn strict locus F1 (%)", "chrX locus F1, model + EviAnn"),
    ("loci", "loci predicted by UniAnn", "chrX predicted loci"),
]

figure, axes = plt.subplots(2, 3, figsize=(13.6, 7.6))
for ax, (panel, ylabel, title) in zip(axes.ravel(), PANELS):
    for experiment, label, color in EXPERIMENTS:
        means, drawn = [], False
        for index, arm in enumerate(ARMS):
            seed_values = values(experiment, arm, panel)
            if not seed_values:
                means = []
                break
            means.append(st.mean(seed_values))
            if len(seed_values) > 1:
                ax.scatter([index] * len(seed_values), seed_values, s=18, color=color,
                           alpha=0.33, zorder=2, linewidths=0)
            drawn = True
        if drawn and means:
            ax.plot(range(len(ARMS)), means, color=color, linewidth=2, marker="o",
                    markersize=7.5, markeredgecolor="white", markeredgewidth=1.8,
                    zorder=3, label=label)
    if panel == "loci":
        ax.axhline(REFERENCE_LOCI, color=GRAY, linestyle="--", linewidth=1.2, zorder=1)
        ax.annotate(f"{REFERENCE_LOCI:,} FlyBase reference loci", xy=(0.02, 0.78),
                    xycoords="axes fraction", fontsize=8.5, color=MUTED)
    if panel == "delta15":
        ax.axhline(0.0, color=GRAY, linestyle="--", linewidth=1.2, zorder=1)
    if panel in {"UniAnn_f1", "EU_f1", "loci"}:
        ax.annotate("10 kb only", xy=(0.02, 0.06), xycoords="axes fraction",
                    fontsize=8.5, color=MUTED)
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels(TICKS)
    ax.set_xlim(-0.4, len(ARMS) - 0.6)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, pad=8)
    style(ax)
handles, names = axes[0][0].get_legend_handles_labels()
figure.legend(handles, names, frameon=False, fontsize=9.5, ncol=2,
              loc="upper right", bbox_to_anchor=(0.988, 0.992))
figure.suptitle(
    "Drosophila: feeding windows in label-quality order instead of shuffling",
    x=0.012, y=0.975, ha="left", fontsize=13, fontweight="bold", color=TEXT)
figure.text(0.012, 0.935,
            "Coleoptera EviAnn labels, per-isoform windows, lr 1e-4, 15 epochs. "
            "Dots = seeds, line = their mean. Shuffle is the control; every arm sees "
            "every window once per epoch.", fontsize=9.5, color=MUTED)
figure.text(0.012, 0.010,
            "The 1 kb arms (random init, 200-step warmup) and the 10 kb arms "
            "(Human seed-42 init, no warmup) are two tests of the same question, not a "
            "window-size comparison.\nUniAnn was not run for the 1 kb arms, so the "
            "bottom row is 10 kb only, where one seed per arm means its gaps carry no "
            "error bar.", fontsize=8, color=MUTED, linespacing=1.6)
figure.tight_layout(rect=(0.0, 0.055, 1.0, 0.915))
save(figure, "quality_order_metrics")
