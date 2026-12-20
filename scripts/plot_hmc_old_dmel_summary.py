#!/usr/bin/env python3
"""Plot the H+M+C checkpoint fine-tuned on the old Dmel data."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OLD_HMC = "droso_old_eviann_w10_lr3e4_init_hmcsplicehuman_8ep_v1"
OLD_HUMAN = "droso_old_eviann_w10_lr3e4_init_humanonly_v1"
CURRENT_HUMAN = "coleoptera_w10_perisoform_lr3e4_nowarmup_init_humanonly_epoch10_shuffle_v1"
CURRENT_HMC = "coleoptera_w10_perisoform_lr3e4_ga10_init_hmcsplicehuman_v1"


def first_row(path: Path) -> dict[str, str]:
    with path.open() as handle:
        return next(csv.DictReader(handle, delimiter="\t"))


def label_bars(axis, bars, digits=3, offset=0.004):
    for bar in bars:
        value = bar.get_height()
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            f"{value:.{digits}f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    results = repo / "results"
    old_hmc = first_row(results / OLD_HMC / "per_seed.tsv")
    old_human = first_row(results / OLD_HUMAN / "per_seed.tsv")
    current_human = first_row(results / CURRENT_HUMAN / "per_seed.tsv")
    current_hmc = first_row(results / CURRENT_HMC / "per_seed.tsv")

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.8,
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True)

    tasks = ("donor", "acceptor", "start", "stop")
    task_labels = ("Donor", "Acceptor", "Start", "Stop")
    candidate = [float(old_hmc[f"chrX_AUPRC_{task}"]) for task in tasks]
    bars = axes[0].bar(task_labels, candidate, color=("#4C78A8", "#F58518", "#54A24B", "#E45756"))
    label_bars(axes[0], bars)
    axes[0].set_ylim(0.82, 1.0)
    axes[0].set_ylabel("chrX AUPRC")
    axes[0].set_title("A  Candidate-site performance", loc="left", fontweight="bold")
    axes[0].text(
        0.02,
        0.04,
        f"mean = {float(old_hmc['chrX_AUPRC_mean']):.4f}\n"
        f"validation mean AP = {float(old_hmc['val_mean_AP']):.4f}",
        transform=axes[0].transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )

    metric_labels = ("Sensitivity", "Precision", "F1")
    uniann = [float(old_hmc[f"UniAnn_{key}"]) for key in ("sn", "pr", "f1")]
    combined = [float(old_hmc[f"EviAnn+UniAnn_{key}"]) for key in ("sn", "pr", "f1")]
    x = np.arange(3)
    width = 0.34
    bars_u = axes[1].bar(x - width / 2, uniann, width, label="UniAnn", color="#4C78A8")
    bars_c = axes[1].bar(x + width / 2, combined, width, label="EviAnn + UniAnn", color="#54A24B")
    label_bars(axes[1], bars_u, digits=1, offset=1.0)
    label_bars(axes[1], bars_c, digits=1, offset=1.0)
    axes[1].set_xticks(x, metric_labels)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Strict locus score (%)")
    axes[1].set_title("B  Downstream annotation", loc="left", fontweight="bold")
    axes[1].legend(loc="lower right")

    groups = ("Old Dmel data", "Current Dmel data")
    human = [float(old_human["EviAnn+UniAnn_f1"]), float(current_human["EviAnn+UniAnn_f1"])]
    hmc = [float(old_hmc["EviAnn+UniAnn_f1"]), float(current_hmc["EviAnn+UniAnn_f1"])]
    x = np.arange(2)
    bars_human = axes[2].bar(x - width / 2, human, width, label="Human-only init", color="#E45756")
    bars_hmc = axes[2].bar(x + width / 2, hmc, width, label="H+M+C init", color="#6F4E9C")
    label_bars(axes[2], bars_human, digits=2, offset=0.25)
    label_bars(axes[2], bars_hmc, digits=2, offset=0.25)
    axes[2].set_xticks(x, groups)
    axes[2].set_ylim(80, 92)
    axes[2].set_ylabel("EviAnn + UniAnn strict locus F1 (%)")
    axes[2].set_title("C  Data source dominates initialization", loc="left", fontweight="bold")
    axes[2].legend(loc="upper right")

    fig.suptitle(
        "H+M+C seed-42 checkpoint → old Dmel 10 kb data "
        "(best epoch 8, LR 3e-4)",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.035,
        "Seed 42; chrX was included in training, so chrX metrics are deployment diagnostics. "
        "Old and current datasets differ in pseudo-label source and window construction. "
        "Current H+M+C used batch 40 + warmup; the other runs used batch 8 + no warmup.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )

    output = results / OLD_HMC / "figures"
    output.mkdir(parents=True, exist_ok=True)
    png = output / "old_data_hmc_summary.png"
    pdf = output / "old_data_hmc_summary.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(png)
    print(pdf)


if __name__ == "__main__":
    main()
