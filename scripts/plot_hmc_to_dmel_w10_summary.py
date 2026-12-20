#!/usr/bin/env python3
"""Plot the five-epoch H+M+C checkpoint to Dmel fine-tuning diagnostic."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TASKS = ("donor", "acceptor", "start", "stop")
TASK_LABELS = ("Donor", "Acceptor", "Start", "Stop")
TASK_COLORS = ("#4C78A8", "#F58518", "#54A24B", "#E45756")
TAG = "coleoptera_w10_perisoform_lr3e4_ga10_init_hmcsplicehuman_v1"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def annotate_bars(axis, bars, digits=3):
    for bar in bars:
        value = bar.get_height()
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + (0.004 if value <= 1 else 1.0),
            f"{value:.{digits}f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def plot_locus_panel(axis, metrics, title):
    x = np.arange(3)
    width = 0.34
    bars_a = axis.bar(
        x - width / 2,
        metrics["UniAnn"],
        width,
        label="UniAnn",
        color="#4C78A8",
    )
    bars_b = axis.bar(
        x + width / 2,
        metrics["EviAnn+UniAnn"],
        width,
        label="EviAnn + UniAnn",
        color="#54A24B",
    )
    annotate_bars(axis, bars_a, digits=1)
    annotate_bars(axis, bars_b, digits=1)
    axis.set_xticks(x, ("Sensitivity", "Precision", "F1"))
    axis.set_ylim(0, 100)
    axis.set_ylabel("Locus-level score (%)")
    axis.set_title(title, loc="left", fontweight="bold")
    axis.legend(frameon=False, loc="lower right")


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    result_root = repo / "results"
    run_result = result_root / TAG
    history_path = run_result / "seed42/chrxtrain/w10/results.json"
    results = json.loads(history_path.read_text())
    history = results["history"]

    epochs = np.array([row["epoch"] for row in history])
    train_loss = np.array([row["train_loss"] for row in history])
    val_loss = np.array([row["validation_loss"] for row in history])
    mean_ap = np.array([row["mean_AP"] for row in history])
    best_index = int(np.argmax(mean_ap))
    best_epoch = int(epochs[best_index])
    per_task = {
        task: np.array([row["validation_reference"][task]["AP"] for row in history])
        for task in TASKS
    }

    fine = read_tsv(run_result / "per_seed.tsv")[0]
    fine_candidate = np.array([float(fine[f"chrX_AUPRC_{task}"]) for task in TASKS])
    fine_locus = {
        "UniAnn": [float(fine[f"UniAnn_{key}"]) for key in ("sn", "pr", "f1")],
        "EviAnn+UniAnn": [
            float(fine[f"EviAnn+UniAnn_{key}"]) for key in ("sn", "pr", "f1")
        ],
    }

    zero_candidate_rows = {
        row["task"]: row
        for row in read_tsv(result_root / "hmc_zeroshot_dmel_chrx_v1/candidate_auprc.tsv")
    }
    zero_candidate = np.array(
        [float(zero_candidate_rows[task]["AUPRC"]) for task in TASKS]
    )
    zero_locus_rows = {
        row["method"]: row
        for row in read_tsv(result_root / "hmc_zeroshot_dmel_chrx_v1/locus_metrics.tsv")
    }
    zero_locus = {
        method: [float(zero_locus_rows[method][key]) for key in ("sn", "pr", "f1")]
        for method in ("UniAnn", "EviAnn+UniAnn")
    }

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
        xytext=(14, -38),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": "#555555"},
    )
    ax.set(xlabel="Dmel epoch", ylabel="Validation mean AP", xticks=epochs)
    ax.set_ylim(min(mean_ap) - 0.01, max(mean_ap) + 0.015)
    ax.set_title("B  Validation mean AP (FlyBase, 3L)", loc="left", fontweight="bold")

    ax = axes[0, 2]
    for task, label, color in zip(TASKS, TASK_LABELS, TASK_COLORS):
        ax.plot(epochs, per_task[task], marker="o", ms=4, lw=1.9, label=label, color=color)
    ax.axvline(best_epoch, color="#777777", ls="--", lw=1.2, alpha=0.8)
    ax.set(xlabel="Dmel epoch", ylabel="Validation AUPRC", xticks=epochs)
    ax.set_title("C  Four validation tasks", loc="left", fontweight="bold")
    ax.legend(ncol=2)

    ax = axes[1, 0]
    x = np.arange(len(TASKS))
    width = 0.36
    bars_zero = ax.bar(x - width / 2, zero_candidate, width, label="H+M+C zero-shot", color="#9C755F")
    bars_fine = ax.bar(x + width / 2, fine_candidate, width, label=f"Dmel best (epoch {best_epoch})", color="#4C78A8")
    annotate_bars(ax, bars_zero)
    annotate_bars(ax, bars_fine)
    ax.set_xticks(x, TASK_LABELS)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("chrX AUPRC")
    ax.set_title("D  chrX candidate-site AUPRC", loc="left", fontweight="bold")
    ax.legend(loc="lower left")

    plot_locus_panel(axes[1, 1], zero_locus, "E  H+M+C zero-shot on Dmel")
    plot_locus_panel(axes[1, 2], fine_locus, f"F  After Dmel fine-tuning — best (epoch {best_epoch})")

    fig.suptitle(
        "H+M+C seed-42 checkpoint → Dmel 10 kb fine-tuning "
        "(seed 42, LR 3e-4, effective batch 40)",
        fontsize=16,
        fontweight="bold",
    )
    output = run_result / "figures"
    output.mkdir(parents=True, exist_ok=True)
    png = output / "training_validation_auprc_uniann_summary.png"
    pdf = output / "training_validation_auprc_uniann_summary.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(png)
    print(pdf)


if __name__ == "__main__":
    main()
