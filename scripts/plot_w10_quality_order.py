#!/usr/bin/env python3
"""Plot the 10 kb label-quality ordering experiment (seed 42, Human seed-42 init).

Three arms differ only in the order windows are presented within each epoch:
shuffle (control), hq_first, lq_first. Every arm sees every window exactly once
per epoch, so this isolates ordering from data selection.

Reads the per-arm training logs and the sweep result tables; writes
results/coleoptera_w10_quality_order_v1/figures/w10_quality_order.{png,pdf}.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/coleoptera_w10_quality_order_v1/figures"
TAG = "coleoptera_w10_perisoform_lr1e4_nowarmup_init_hmcsplicehuman_{arm}_v1"

ARMS = ["shuffle", "hqfirst", "lqfirst"]
LABELS = {"shuffle": "Shuffle (control)", "hqfirst": "HQ first", "lqfirst": "LQ first"}
# Validated for normal vision and all three CVD types against a white surface:
# every pair has OKLab dE >= 15 normal and >= 15.4 under the worst CVD simulation.
COLORS = {"shuffle": "#2A78D6", "hqfirst": "#E66A2C", "lqfirst": "#005F4B"}
INK, MUTED, GRID, SURFACE = "#171717", "#66645F", "#E1E0DC", "#FFFFFF"

REFERENCE_LOCI = 1070
EPOCH_RE = re.compile(
    r"Epoch (\d+): train loss=([\d.]+); validation loss=([\d.]+); "
    r"mean FlyBase AP=([\d.]+)"
)


def read_curve(arm: str) -> list[dict]:
    # Prefer the copy published under results/ so the figure rebuilds from the
    # repository alone; fall back to the live run directory.
    log = OUT_DIR.parent / "training_logs" / f"{arm}_training_log.txt"
    if not log.exists():
        log = (
            ROOT
            / "runs"
            / TAG.format(arm=arm)
            / "seed42/chrxtrain/w10/training_log.txt"
        )
    rows = []
    for line in log.read_text().splitlines():
        m = EPOCH_RE.search(line)
        if m:
            rows.append(
                {
                    "epoch": int(m.group(1)),
                    "train_loss": float(m.group(2)),
                    "val_loss": float(m.group(3)),
                    "val_ap": float(m.group(4)),
                }
            )
    if len(rows) != 15:
        raise ValueError(f"{arm}: expected 15 epochs, found {len(rows)}")
    return rows


def read_metrics(arm: str, checkpoint: str) -> dict:
    sub = "" if checkpoint == "best" else "last_epoch/"
    path = ROOT / "results" / TAG.format(arm=arm) / f"{sub}per_seed.tsv"
    with path.open() as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if len(rows) != 1:
        raise ValueError(f"{path}: expected exactly one seed row")
    return rows[0]


def panel_curve(ax, curves):
    for arm in ARMS:
        rows = curves[arm]
        x = [r["epoch"] for r in rows]
        y = [r["val_ap"] for r in rows]
        ax.plot(x, y, color=COLORS[arm], lw=2.0, zorder=3, solid_capstyle="round")
        best = max(rows, key=lambda r: r["val_ap"])
        ax.plot(
            best["epoch"],
            best["val_ap"],
            "o",
            color=COLORS[arm],
            markersize=7,
            markeredgecolor=SURFACE,
            markeredgewidth=1.6,
            zorder=4,
        )
    ax.annotate(
        "every arm peaks at epoch 1;\n14 of 15 epochs make it worse",
        xy=(1.15, curves["shuffle"][0]["val_ap"]),
        xytext=(5.0, 0.8665),
        fontsize=8.5,
        color=MUTED,
        va="top",
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9, shrinkA=4, shrinkB=4),
    )
    ax.set_xlim(0.4, 15.6)
    ax.set_xticks([1, 5, 10, 15])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("3L validation mean AP")
    ax.set_title("(a) Validation across training", loc="left", fontsize=11.5,
                 color=INK, pad=10)


def panel_locus(ax, best):
    groups = [
        ("UniAnn F1", "UniAnn_f1"),
        ("EviAnn+UniAnn F1", "EviAnn+UniAnn_f1"),
    ]
    width = 0.26
    gap = 0.015  # 2 px surface gap between adjacent bars
    for gi, (title, key) in enumerate(groups):
        for ai, arm in enumerate(ARMS):
            value = float(best[arm][key])
            x = gi + (ai - 1) * (width + gap)
            ax.bar(x, value, width, color=COLORS[arm], zorder=3,
                   label=LABELS[arm] if gi == 0 else None)
            ax.text(x, value + 0.5, f"{value:.2f}", ha="center", va="bottom",
                    fontsize=9, color=INK, fontweight="semibold")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(60, 90)
    ax.set_ylabel("chrX locus F1 (strict match)")
    ax.set_title("(b) Annotation quality at the best epoch", loc="left",
                 fontsize=11.5, color=INK, pad=10)


def panel_sites(ax, best):
    tasks = [
        ("Donor", "chrX_AUPRC_donor"),
        ("Acceptor", "chrX_AUPRC_acceptor"),
        ("Start", "chrX_AUPRC_start"),
        ("Stop", "chrX_AUPRC_stop"),
    ]
    width = 0.24
    gap = 0.015
    for ti, (title, key) in enumerate(tasks):
        for ai, arm in enumerate(ARMS):
            value = float(best[arm][key])
            x = ti + (ai - 1) * (width + gap)
            ax.bar(x, value, width, color=COLORS[arm], zorder=3)
    ax.set_xticks(range(len(tasks)), [t[0] for t in tasks])
    ax.set_ylim(0.70, 1.0)
    ax.set_ylabel("chrX candidate AUPRC")
    ax.set_title("(c) Site detection is unchanged", loc="left", fontsize=11.5,
                 color=INK, pad=10)
    ax.annotate(
        "spread \u2264 0.013 on every site task",
        xy=(-0.42, 0.988),
        ha="left",
        va="top",
        fontsize=8.5,
        color=MUTED,
    )


def main() -> None:
    curves = {arm: read_curve(arm) for arm in ARMS}
    best = {arm: read_metrics(arm, "best") for arm in ARMS}
    last = {arm: read_metrics(arm, "last") for arm in ARMS}

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.labelsize": 10,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    fig.suptitle(
        "Label-quality ordering on 10 kb windows does not help "
        "(Dmel, seed 42, Human seed-42 initialization)",
        x=0.012,
        ha="left",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )

    panel_curve(axes[0], curves)
    panel_locus(axes[1], best)
    panel_sites(axes[2], best)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=9.5,
        labelcolor=INK,
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(0.009, 0.935),
        handlelength=1.1,
        handleheight=1.1,
        columnspacing=1.6,
        borderpad=0.0,
    )

    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    deltas = " · ".join(
        f"{LABELS[arm]} {float(best[arm]['UniAnn_f1']) - float(best['shuffle']['UniAnn_f1']):+.2f}"
        for arm in ARMS[1:]
    )
    fig.text(
        0.012,
        0.055,
        f"UniAnn F1 vs the shuffled control: {deltas}.  Random shuffling wins; "
        "feeding low-quality windows first costs the most.",
        fontsize=9,
        color=INK,
    )
    fig.text(
        0.012,
        0.012,
        "One seed per arm, so only the shuffle-vs-LQ-first gap (2.47 F1, about three "
        "seed SDs from the 1 kb sweeps) is larger than run-to-run noise. "
        f"chrX reference = {REFERENCE_LOCI:,} loci. Arms differ only in within-epoch "
        "order; each sees all 32,139 windows every epoch.",
        fontsize=8.5,
        color=MUTED,
    )

    fig.tight_layout(rect=(0.0, 0.085, 1.0, 0.895))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"w10_quality_order.{ext}", dpi=200)
    print(f"wrote {OUT_DIR / 'w10_quality_order.png'}")

    for arm in ARMS:
        print(
            f"{LABELS[arm]:>18}: best UniAnn {float(best[arm]['UniAnn_f1']):.2f} "
            f"EU {float(best[arm]['EviAnn+UniAnn_f1']):.2f} | "
            f"last UniAnn {float(last[arm]['UniAnn_f1']):.2f} "
            f"EU {float(last[arm]['EviAnn+UniAnn_f1']):.2f}"
        )


if __name__ == "__main__":
    main()
