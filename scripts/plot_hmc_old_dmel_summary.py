#!/usr/bin/env python3
"""Plot the H+M+C checkpoint fine-tuned on the old Dmel data."""

from __future__ import annotations

import csv
import json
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
    history_path = results / OLD_HMC / "seed42/chrxtrain/w10_frame/results.json"
    history = json.loads(history_path.read_text())["history"]
    epochs = np.array([row["epoch"] for row in history])
    train_loss = np.array([row["train_loss"] for row in history])
    val_loss = np.array([row["validation_loss"] for row in history])
    mean_ap = np.array([row["mean_AP"] for row in history])
    best_index = int(np.argmax(mean_ap))
    best_epoch = int(epochs[best_index])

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
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), constrained_layout=True)

    tasks = ("donor", "acceptor", "start", "stop")
    task_labels = ("Donor", "Acceptor", "Start", "Stop")
    task_colors = ("#4C78A8", "#F58518", "#54A24B", "#E45756")

    ax = axes[0, 0]
    ax.plot(epochs, train_loss, marker="o", ms=5, lw=2.2, label="Training loss", color="#4C78A8")
    ax.plot(epochs, val_loss, marker="o", ms=5, lw=2.2, label="Validation loss", color="#E45756")
    ax.axvline(best_epoch, color="#777777", ls="--", lw=1.2, alpha=0.8)
    ax.set(xlabel="Dmel epoch", ylabel="Loss", xticks=epochs)
    ax.set_title("A  Training and validation loss", loc="left", fontweight="bold")
    ax.legend()

    ax = axes[0, 1]
    ax.plot(epochs, mean_ap, marker="o", ms=6, lw=2.4, color="#6F4E9C")
    ax.scatter([best_epoch], [mean_ap[best_index]], s=90, color="#F2CF5B", edgecolor="black", zorder=4)
    ax.annotate(
        f"best: epoch {best_epoch}\nmean AP = {mean_ap[best_index]:.4f}",
        (best_epoch, mean_ap[best_index]),
        xytext=(-92, -38),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": "#555555"},
    )
    ax.set(xlabel="Dmel epoch", ylabel="Validation mean AP", xticks=epochs)
    ax.set_ylim(min(mean_ap) - 0.01, max(mean_ap) + 0.015)
    ax.set_title("B  Validation mean AP (FlyBase, 3L)", loc="left", fontweight="bold")

    ax = axes[0, 2]
    for task, label, color in zip(tasks, task_labels, task_colors):
        values = [row["validation_reference"][task]["AP"] for row in history]
        ax.plot(epochs, values, marker="o", ms=4, lw=1.9, label=label, color=color)
    ax.axvline(best_epoch, color="#777777", ls="--", lw=1.2, alpha=0.8)
    ax.set(xlabel="Dmel epoch", ylabel="Validation AUPRC", xticks=epochs)
    ax.set_title("C  Four validation tasks", loc="left", fontweight="bold")
    ax.legend(ncol=2)

    candidate = [float(old_hmc[f"chrX_AUPRC_{task}"]) for task in tasks]
    bars = axes[1, 0].bar(task_labels, candidate, color=task_colors)
    label_bars(axes[1, 0], bars)
    axes[1, 0].set_ylim(0.82, 1.0)
    axes[1, 0].set_ylabel("chrX AUPRC")
    axes[1, 0].set_title("D  Candidate-site performance", loc="left", fontweight="bold")
    axes[1, 0].text(
        0.02,
        0.04,
        f"mean = {float(old_hmc['chrX_AUPRC_mean']):.4f}",
        transform=axes[1, 0].transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )

    metric_labels = ("Sensitivity", "Precision", "F1")
    uniann = [float(old_hmc[f"UniAnn_{key}"]) for key in ("sn", "pr", "f1")]
    combined = [float(old_hmc[f"EviAnn+UniAnn_{key}"]) for key in ("sn", "pr", "f1")]
    x = np.arange(3)
    width = 0.34
    bars_u = axes[1, 1].bar(x - width / 2, uniann, width, label="UniAnn", color="#4C78A8")
    bars_c = axes[1, 1].bar(x + width / 2, combined, width, label="EviAnn + UniAnn", color="#54A24B")
    label_bars(axes[1, 1], bars_u, digits=1, offset=1.0)
    label_bars(axes[1, 1], bars_c, digits=1, offset=1.0)
    axes[1, 1].set_xticks(x, metric_labels)
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].set_ylabel("Strict locus score (%)")
    axes[1, 1].set_title(f"E  Downstream annotation — epoch {best_epoch}", loc="left", fontweight="bold")
    axes[1, 1].legend(loc="lower right")

    groups = ("Old Dmel data", "Current Dmel data")
    human = [float(old_human["EviAnn+UniAnn_f1"]), float(current_human["EviAnn+UniAnn_f1"])]
    hmc = [float(old_hmc["EviAnn+UniAnn_f1"]), float(current_hmc["EviAnn+UniAnn_f1"])]
    x = np.arange(2)
    bars_human = axes[1, 2].bar(x - width / 2, human, width, label="Human-only init", color="#E45756")
    bars_hmc = axes[1, 2].bar(x + width / 2, hmc, width, label="H+M+C init", color="#6F4E9C")
    label_bars(axes[1, 2], bars_human, digits=2, offset=0.25)
    label_bars(axes[1, 2], bars_hmc, digits=2, offset=0.25)
    axes[1, 2].set_xticks(x, groups)
    axes[1, 2].set_ylim(80, 92)
    axes[1, 2].set_ylabel("EviAnn + UniAnn strict locus F1 (%)")
    axes[1, 2].set_title("F  Data source dominates initialization", loc="left", fontweight="bold")
    axes[1, 2].legend(loc="upper right")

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
