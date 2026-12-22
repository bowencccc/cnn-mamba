#!/usr/bin/env python3
"""Label-quality ordering at both window sizes, in one figure.

Top row  : 1 kb windows, five paired seeds, random initialization (cybertron run,
           results/coleoptera_w1_quality_order_lr1e4_v1). Validation metrics only --
           UniAnn/locus F1 was not evaluated for these runs.
Bottom row: 10 kb windows, seed 42, Human seed-42 initialization
           (results/coleoptera_w10_perisoform_lr1e4_nowarmup_init_hmcsplicehuman_*).

Writes results/quality_order_figures/quality_order_across_windows.{png,pdf}.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
W1_DIR = ROOT / "results/coleoptera_w1_quality_order_lr1e4_v1"
W10_TAG = "coleoptera_w10_perisoform_lr1e4_nowarmup_init_hmcsplicehuman_{arm}_v1"
OUT_DIR = ROOT / "results/quality_order_figures"

ARMS = ["shuffle", "hq_first", "lq_first"]
W10_ARM = {"shuffle": "shuffle", "hq_first": "hqfirst", "lq_first": "lqfirst"}
LABELS = {"shuffle": "Shuffle (control)", "hq_first": "HQ first", "lq_first": "LQ first"}
SHORT = {"shuffle": "Shuffle", "hq_first": "HQ first", "lq_first": "LQ first"}
# Checked for normal vision and deuteran/protan/tritan simulation on white:
# every pair has OKLab dE >= 22 normal and >= 15.4 under the worst CVD type.
COLORS = {"shuffle": "#2A78D6", "hq_first": "#E66A2C", "lq_first": "#005F4B"}
INK, MUTED, GRID, PAIR, SURFACE = "#171717", "#66645F", "#E1E0DC", "#C8C7C3", "#FFFFFF"

EPOCH_RE = re.compile(r"Epoch (\d+): .*mean FlyBase AP=([\d.]+)")


def read_w1() -> dict[str, dict[int, dict[str, float]]]:
    with (W1_DIR / "per_seed.tsv").open() as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    expected = {(arm, seed) for arm in ARMS for seed in range(42, 47)}
    if {(r["arm"], int(r["seed"])) for r in rows} != expected:
        raise ValueError("expected three arms x seeds 42-46 in the 1 kb table")
    out: dict[str, dict[int, dict[str, float]]] = {arm: {} for arm in ARMS}
    for r in rows:
        out[r["arm"]][int(r["seed"])] = {
            "best": float(r["best_val_mean_ap"]),
            "epoch15": float(r["epoch15_val_mean_ap"]),
        }
    return out


def read_w10_curve(arm: str) -> list[tuple[int, float]]:
    log = (
        ROOT / "runs" / W10_TAG.format(arm=W10_ARM[arm])
        / "seed42/chrxtrain/w10/training_log.txt"
    )
    rows = [
        (int(m.group(1)), float(m.group(2)))
        for m in (EPOCH_RE.search(line) for line in log.read_text().splitlines())
        if m
    ]
    if len(rows) != 15:
        raise ValueError(f"{arm}: expected 15 epochs, found {len(rows)}")
    return rows


def read_w10_metrics(arm: str) -> dict[str, str]:
    path = ROOT / "results" / W10_TAG.format(arm=W10_ARM[arm]) / "per_seed.tsv"
    with path.open() as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if len(rows) != 1:
        raise ValueError(f"{path}: expected one seed row")
    return rows[0]


def paired_panel(ax, data, key, title, ylim):
    x = list(range(len(ARMS)))
    for seed in sorted(data[ARMS[0]]):
        values = [data[arm][seed][key] for arm in ARMS]
        ax.plot(x, values, color=PAIR, lw=1.2, zorder=1)
        for xi, arm in zip(x, ARMS):
            ax.plot(xi, data[arm][seed][key], "o", color=COLORS[arm], markersize=4.2,
                    markeredgecolor=SURFACE, markeredgewidth=0.7, zorder=2)
    span = ylim[1] - ylim[0]
    for xi, arm in zip(x, ARMS):
        values = [data[arm][seed][key] for seed in data[arm]]
        mean = sum(values) / len(values)
        sd = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
        ax.errorbar(xi, mean, yerr=sd, fmt="o", color=COLORS[arm], markersize=9,
                    markeredgecolor=SURFACE, markeredgewidth=1.3, capsize=5,
                    elinewidth=2.2, zorder=4)
        ax.text(xi + 0.14, mean, f"{mean:.4f}", ha="left", va="center",
                fontsize=9, color=INK, fontweight="semibold")
        if arm != "shuffle":
            delta = mean - sum(
                data["shuffle"][s][key] for s in data["shuffle"]
            ) / len(data["shuffle"])
            ax.text(xi, ylim[0] + span * 0.04, f"\u0394 {delta:+.4f}", ha="center",
                    va="bottom", fontsize=8.5, color=MUTED)
    ax.set_xticks(x, [SHORT[a] for a in ARMS])
    ax.set_xlim(-0.5, len(ARMS) - 0.5)
    ax.set_ylim(*ylim)
    ax.set_ylabel("3L validation mean AP")
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=9)


def curve_panel(ax, curves):
    for arm in ARMS:
        rows = curves[arm]
        ax.plot([e for e, _ in rows], [v for _, v in rows], color=COLORS[arm], lw=2.0,
                zorder=3, solid_capstyle="round")
        best = max(rows, key=lambda r: r[1])
        ax.plot(best[0], best[1], "o", color=COLORS[arm], markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=4)
    ax.annotate("every arm peaks at epoch 1", xy=(1.2, curves["shuffle"][0][1]),
                xytext=(4.6, 0.8655), fontsize=8.5, color=MUTED, va="top",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9, shrinkA=4,
                                shrinkB=4))
    ax.set_xlim(0.4, 15.6)
    ax.set_xticks([1, 5, 10, 15])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("3L validation mean AP")
    ax.set_title("(c) Validation across training", loc="left", fontsize=11, color=INK,
                 pad=9)


def locus_panel(ax, metrics):
    groups = [("UniAnn F1", "UniAnn_f1"), ("EviAnn+UniAnn F1", "EviAnn+UniAnn_f1")]
    width, gap = 0.26, 0.015
    for gi, (_, key) in enumerate(groups):
        for ai, arm in enumerate(ARMS):
            value = float(metrics[arm][key])
            x = gi + (ai - 1) * (width + gap)
            ax.bar(x, value, width, color=COLORS[arm], zorder=3,
                   label=LABELS[arm] if gi == 0 else None)
            ax.text(x, value + 0.4, f"{value:.2f}", ha="center", va="bottom",
                    fontsize=8.5, color=INK, fontweight="semibold")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(60, 90)
    ax.set_ylabel("chrX locus F1 (strict match)")
    ax.set_title("(d) Annotation quality at the best epoch", loc="left", fontsize=11,
                 color=INK, pad=9)


def main() -> None:
    w1 = read_w1()
    curves = {arm: read_w10_curve(arm) for arm in ARMS}
    w10 = {arm: read_w10_metrics(arm) for arm in ARMS}

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.labelsize": 9.5,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 9.4))
    fig.suptitle(
        "Shuffling beats label-quality ordering at both window sizes",
        x=0.011, ha="left", fontsize=14.5, fontweight="bold", color=INK,
    )

    paired_panel(axes[0][0], w1, "best", "(a) Best epoch", (0.868, 0.900))
    paired_panel(axes[0][1], w1, "epoch15", "(b) Epoch 15", (0.795, 0.860))
    curve_panel(axes[1][0], curves)
    locus_panel(axes[1][1], w10)

    handles, labels = axes[1][1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=10, labelcolor=INK, ncol=3,
               loc="upper left", bbox_to_anchor=(0.008, 0.955), handlelength=1.1,
               handleheight=1.1, columnspacing=1.6, borderpad=0.0)

    for row in axes:
        for ax in row:
            ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

    fig.text(0.011, 0.905,
             "1 kb windows  \u00b7  five paired seeds (42\u201346)  \u00b7  random initialization  "
             "\u00b7  validation only, UniAnn not run",
             fontsize=10.5, color=INK, fontweight="semibold")
    fig.text(0.011, 0.468,
             "10 kb windows  \u00b7  seed 42 only  \u00b7  initialized from the Human seed-42 "
             "model  \u00b7  chrX evaluated",
             fontsize=10.5, color=INK, fontweight="semibold")

    fig.text(0.011, 0.040,
             "Shuffle wins in all five paired 1 kb seeds and on both 10 kb locus "
             "metrics. At 1 kb the two orderings tie at the best epoch\n"
             "(\u22120.0085 vs \u22120.0088) and separate only by epoch 15, where HQ-first "
             "falls much further (\u22120.0390 vs \u22120.0029).",
             fontsize=9, color=INK, linespacing=1.5)
    fig.text(0.011, 0.006,
             "The two rows differ in window size, initialization and warmup, so they "
             "are two tests of the same question, not a window-size comparison.\n"
             "Arms differ only in within-epoch order; each sees every window once per "
             "epoch. The 10 kb row is one seed, so its gaps carry no error bar.",
             fontsize=8.5, color=MUTED, linespacing=1.5)

    fig.tight_layout(rect=(0.0, 0.095, 1.0, 0.895), h_pad=6.5)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"quality_order_across_windows.{ext}", dpi=200)
    print(f"wrote {OUT_DIR / 'quality_order_across_windows.png'}")


if __name__ == "__main__":
    main()
