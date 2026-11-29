#!/usr/bin/env python3
"""Build compact, versionable summaries for the Human five-seed experiment."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "human_rodentia_five_seed_lr1e4_v1"
SEEDS = tuple(range(42, 47))
TASKS = ("donor", "acceptor", "start", "stop")
RUN_ROOT = ROOT / "runs" / "human" / EXPERIMENT
SCORE_ROOT = ROOT / "artifacts" / "scores" / "human" / EXPERIMENT
OUTPUT_ROOT = ROOT / "results" / EXPERIMENT


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_tsv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, delimiter="\t", lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def load_candidate_ap(path: Path) -> dict[str, float]:
    with path.open() as handle:
        return {
            row["task"]: float(row["AUPRC"])
            for row in csv.DictReader(handle, delimiter="\t")
        }


def main() -> None:
    per_seed: list[dict] = []
    per_epoch: list[dict] = []
    histories: dict[int, list[dict]] = {}
    candidate_scores: dict[int, dict[str, float]] = {}
    provenance: dict[str, object] = {
        "experiment": EXPERIMENT,
        "seeds": list(SEEDS),
        "run_root": str(RUN_ROOT.relative_to(ROOT)),
        "score_root": str(SCORE_ROOT.relative_to(ROOT)),
        "selection_metric": "RefSeq validation arithmetic mean AP over donor, acceptor, start, stop",
        "test_metric": "exact candidate-level AUPRC on all canonical chr1 plus-strand candidates",
        "checkpoints": {},
        "source_results": {},
    }

    for seed in SEEDS:
        run_dir = RUN_ROOT / f"seed{seed}" / "chr1train"
        result_path = run_dir / "results.json"
        checkpoint_path = run_dir / "best_model.pt"
        candidate_path = (
            SCORE_ROOT / f"seed{seed}" / "chr1train" / "chr1_plus"
            / "candidate_auprc.tsv"
        )
        with result_path.open() as handle:
            result = json.load(handle)
        history = result["history"]
        histories[seed] = history
        candidate = load_candidate_ap(candidate_path)
        candidate_scores[seed] = candidate
        best = max(history, key=lambda row: row["mean_AP"])

        row = {
            "seed": seed,
            "best_epoch": best["epoch"],
            "stopped_epoch": result["stopped_epoch"],
            "early_stopped": str(result["early_stopped"]).lower(),
            "elapsed_hours": f"{result['elapsed_seconds'] / 3600:.6f}",
            "best_validation_mean_AP": f"{result['best_validation_mean_AP']:.9f}",
            "best_validation_donor_AP": f"{best['validation_reference']['donor']['AP']:.9f}",
            "best_validation_acceptor_AP": f"{best['validation_reference']['acceptor']['AP']:.9f}",
            "best_validation_start_AP": f"{best['validation_reference']['start']['AP']:.9f}",
            "best_validation_stop_AP": f"{best['validation_reference']['stop']['AP']:.9f}",
            "best_validation_joint_frame_AP": f"{best['validation_reference']['joint_cds']['AP']:.9f}",
            "chr1_donor_AUPRC": f"{candidate['donor']:.9f}",
            "chr1_acceptor_AUPRC": f"{candidate['acceptor']:.9f}",
            "chr1_start_AUPRC": f"{candidate['start']:.9f}",
            "chr1_stop_AUPRC": f"{candidate['stop']:.9f}",
            "chr1_mean_AUPRC": f"{statistics.mean(candidate.values()):.9f}",
            "best_checkpoint_sha256": sha256(checkpoint_path),
        }
        per_seed.append(row)

        provenance["checkpoints"][str(seed)] = {
            "path": str(checkpoint_path.relative_to(ROOT)),
            "sha256": row["best_checkpoint_sha256"],
            "epoch": best["epoch"],
        }
        provenance["source_results"][str(seed)] = {
            "results_json": str(result_path.relative_to(ROOT)),
            "results_json_sha256": sha256(result_path),
            "candidate_auprc": str(candidate_path.relative_to(ROOT)),
            "candidate_auprc_sha256": sha256(candidate_path),
        }

        for epoch in history:
            validation = epoch["validation_reference"]
            gradients = epoch.get("train_shared_backbone_gradient_norms") or {}
            joint_gradient = gradients.get("joint_frame") or {}
            codon_gradient = gradients.get("start_stop") or {}
            per_epoch.append({
                "seed": seed,
                "epoch": epoch["epoch"],
                "learning_rate": f"{epoch['backbone_learning_rate']:.9g}",
                "train_loss": f"{epoch['train_loss']:.9f}",
                "validation_loss": f"{epoch['validation_loss']:.9f}",
                "validation_joint_frame_loss": f"{epoch['validation_joint_frame_loss']:.9f}",
                "validation_mean_AP": f"{epoch['mean_AP']:.9f}",
                "validation_donor_AP": f"{validation['donor']['AP']:.9f}",
                "validation_acceptor_AP": f"{validation['acceptor']['AP']:.9f}",
                "validation_start_AP": f"{validation['start']['AP']:.9f}",
                "validation_stop_AP": f"{validation['stop']['AP']:.9f}",
                "validation_joint_frame_AP": f"{validation['joint_cds']['AP']:.9f}",
                "weighted_start_stop_gradient_norm": f"{codon_gradient.get('weighted', float('nan')):.9g}",
                "weighted_joint_frame_gradient_norm": f"{joint_gradient.get('weighted', float('nan')):.9g}",
            })

    per_seed_columns = list(per_seed[0])
    per_epoch_columns = list(per_epoch[0])
    write_tsv(OUTPUT_ROOT / "per_seed_summary.tsv", per_seed, per_seed_columns)
    write_tsv(OUTPUT_ROOT / "per_epoch_metrics.tsv", per_epoch, per_epoch_columns)

    summary_rows = []
    metrics = [
        "best_validation_mean_AP", "chr1_donor_AUPRC", "chr1_acceptor_AUPRC",
        "chr1_start_AUPRC", "chr1_stop_AUPRC", "chr1_mean_AUPRC",
    ]
    for metric in metrics:
        values = [float(row[metric]) for row in per_seed]
        summary_rows.append({
            "metric": metric,
            "mean": f"{statistics.mean(values):.9f}",
            "sample_sd": f"{statistics.stdev(values):.9f}",
            "minimum": f"{min(values):.9f}",
            "maximum": f"{max(values):.9f}",
        })
    write_tsv(
        OUTPUT_ROOT / "seed_statistics.tsv", summary_rows,
        ["metric", "mean", "sample_sd", "minimum", "maximum"],
    )
    with (OUTPUT_ROOT / "provenance.json").open("w") as handle:
        json.dump(provenance, handle, indent=2)
        handle.write("\n")

    colors = {42: "#4C78A8", 43: "#59A14F", 44: "#E15759", 45: "#9C755F", 46: "#B07AA1"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for seed in SEEDS:
        history = histories[seed]
        linewidth = 2.7 if seed == 44 else 1.7
        axes[0].plot(
            [row["epoch"] for row in history], [row["mean_AP"] for row in history],
            marker="o", markersize=4, linewidth=linewidth, color=colors[seed],
            label=f"seed {seed}", zorder=3 if seed == 44 else 2,
        )
    axes[0].set_title("RefSeq validation mean AP")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mean AP")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].spines[["top", "right"]].set_visible(False)

    x = np.arange(len(TASKS))
    width = 0.15
    for index, seed in enumerate(SEEDS):
        axes[1].bar(
            x + (index - 2) * width,
            [candidate_scores[seed][task] for task in TASKS],
            width=width, color=colors[seed], label=f"seed {seed}",
        )
    axes[1].set_title("chr1 candidate-level AUPRC")
    axes[1].set_xlabel("Task")
    axes[1].set_ylabel("AUPRC")
    axes[1].set_xticks(x, TASKS)
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT_ROOT / f"five_seed_comparison.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
