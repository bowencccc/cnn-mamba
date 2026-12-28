#!/usr/bin/env python3
"""Summarize the no-early-stopping continuation of Human seed 44 to epoch 30."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_RUN = Path(
    "runs/human/human_rodentia_five_seed_lr1e4_v1/seed44/chr1train"
)
CONTINUED_RUN = Path(
    "runs/human/human_rodentia_seed44_continue_noes_to20_v1/seed44/chr1train"
)
DEFAULT_OUTPUT = Path("results/human_rodentia_seed44_continue_noes_to30_v2")
ROLES = ("donor", "acceptor", "start", "stop")


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def provenance_path(path: Path) -> str:
    """Return a repository-style path even when inputs live in another worktree."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        for anchor in ("runs", "results", "artifacts"):
            if anchor in path.parts:
                index = path.parts.index(anchor)
                return str(Path(*path.parts[index:]))
        return str(path)


def selected_row(result: dict) -> dict:
    target = float(result["best_validation_mean_AP"])
    return min(result["history"], key=lambda row: abs(float(row["mean_AP"]) - target))


def role_ap(row: dict, role: str) -> float:
    return float(row["validation_reference"][role]["AP"])


def joint_ap(row: dict) -> float:
    return float(row["validation_reference"]["joint_cds"]["AP"])


def gradient(row: dict, task: str) -> float:
    return float(row["train_shared_backbone_gradient_norms"][task]["weighted"])


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def metric_row(label: str, row: dict) -> dict:
    return {
        "checkpoint": label,
        "epoch": int(row["epoch"]),
        "train_loss": float(row["train_loss"]),
        "validation_loss": float(row["validation_loss"]),
        "validation_joint_frame_loss": float(row["validation_joint_frame_loss"]),
        "validation_mean_AP": float(row["mean_AP"]),
        **{f"validation_{role}_AP": role_ap(row, role) for role in ROLES},
        "validation_joint_frame_AP": joint_ap(row),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-run", type=Path, default=ORIGINAL_RUN)
    parser.add_argument("--continued-run", type=Path, default=CONTINUED_RUN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    original_run = resolve(args.original_run)
    continued_run = resolve(args.continued_run)
    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    original_json = original_run / "results.json"
    continued_json = continued_run / "results.json"
    original = json.loads(original_json.read_text())
    continued = json.loads(continued_json.read_text())
    history = continued["history"]

    if [int(row["epoch"]) for row in history] != list(range(1, 31)):
        raise RuntimeError("continued history must contain exactly epochs 1--30")
    if any(
        abs(float(history[index]["mean_AP"]) - float(original["history"][index]["mean_AP"]))
        > 1e-12
        for index in range(7)
    ):
        raise RuntimeError("epochs 1--7 do not match the original seed-44 run")

    original_best = selected_row(original)
    extended_best = selected_row(continued)
    final_row = history[-1]
    if int(original_best["epoch"]) != 4 or int(extended_best["epoch"]) != 22:
        raise RuntimeError("unexpected selected epochs")

    epoch_rows = []
    for row in history:
        epoch = int(row["epoch"])
        epoch_rows.append(
            {
                "epoch": epoch,
                "stage": "original" if epoch <= 7 else "continued_no_early_stopping",
                "learning_rate": float(row["head_learning_rate"]),
                "train_loss": float(row["train_loss"]),
                "validation_loss": float(row["validation_loss"]),
                "validation_splice_loss": float(row["validation_splice_loss"]),
                "validation_start_stop_loss": float(row["validation_start_stop_loss"]),
                "validation_joint_frame_loss": float(row["validation_joint_frame_loss"]),
                "validation_mean_AP": float(row["mean_AP"]),
                **{f"validation_{role}_AP": role_ap(row, role) for role in ROLES},
                "validation_joint_frame_AP": joint_ap(row),
                "weighted_splice_gradient_norm": gradient(row, "splice"),
                "weighted_start_stop_gradient_norm": gradient(row, "start_stop"),
                "weighted_joint_frame_gradient_norm": gradient(row, "joint_frame"),
                "epoch_seconds": float(row["epoch_seconds"]),
            }
        )
    epoch_fields = list(epoch_rows[0])
    write_tsv(output_dir / "per_epoch_metrics.tsv", epoch_rows, epoch_fields)

    comparison = [
        metric_row("original_selected", original_best),
        metric_row("extended_selected", extended_best),
        metric_row("extended_final", final_row),
    ]
    write_tsv(output_dir / "checkpoint_comparison.tsv", comparison, list(comparison[0]))

    epochs = [int(row["epoch"]) for row in history]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), constrained_layout=True)
    ax = axes[0, 0]
    for role, color in zip(ROLES, ("#377eb8", "#4daf4a", "#ff7f00", "#e41a1c")):
        ax.plot(epochs, [role_ap(row, role) for row in history], marker="o", ms=3, lw=1.4,
                color=color, label=role.capitalize())
    ax.plot(epochs, [float(row["mean_AP"]) for row in history], color="black", lw=2,
            marker="o", ms=3, label="Four-task mean")
    ax.set_ylabel("Validation AP")
    ax.legend(frameon=False, ncol=2, fontsize=8)

    ax = axes[0, 1]
    ax.plot(epochs, [float(row["train_loss"]) for row in history], marker="o", ms=3,
            label="Train loss", color="#377eb8")
    ax.plot(epochs, [float(row["validation_loss"]) for row in history], marker="o", ms=3,
            label="Validation loss", color="#e41a1c")
    ax.set_ylabel("Loss")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    ax.plot(epochs, [float(row["validation_joint_frame_loss"]) for row in history],
            marker="o", ms=3, color="#984ea3", label="Joint-frame loss")
    ax.set_ylabel("Joint-frame validation loss", color="#984ea3")
    ax.tick_params(axis="y", labelcolor="#984ea3")
    twin = ax.twinx()
    twin.plot(epochs, [joint_ap(row) for row in history], marker="s", ms=3,
              color="#ff7f00", label="Joint-frame AP")
    twin.set_ylabel("Joint-frame validation AP", color="#ff7f00")
    twin.tick_params(axis="y", labelcolor="#ff7f00")

    ax = axes[1, 1]
    for task, color in zip(("splice", "start_stop", "joint_frame"),
                           ("#377eb8", "#e41a1c", "#984ea3")):
        ax.plot(epochs, [gradient(row, task) for row in history], marker="o", ms=3,
                lw=1.2, color=color, label=task.replace("_", " "))
    ax.set_yscale("log")
    ax.set_ylabel("Weighted backbone gradient norm")
    ax.legend(frameon=False, fontsize=8)

    for ax in axes.flat:
        ax.axvline(7.5, color="0.55", ls="--", lw=1)
        ax.axvline(4, color="0.25", ls=":", lw=1)
        ax.axvline(22, color="0.25", ls=":", lw=1)
        ax.set_xlabel("Epoch")
        ax.set_xticks((1, 4, 7, 10, 15, 20, 22, 25, 30))
        ax.grid(alpha=0.2)
    fig.savefig(output_dir / "seed44_continuation_to30.png", dpi=220)
    fig.savefig(output_dir / "seed44_continuation_to30.pdf")
    plt.close(fig)

    checkpoint_paths = {
        "original_best": original_run / "best_model.pt",
        "extended_best": continued_run / "best_model.pt",
        "extended_epoch22": continued_run / "epoch_checkpoints/epoch_022.pt",
        "extended_epoch30": continued_run / "epoch_checkpoints/epoch_030.pt",
        "extended_final": continued_run / "last_model.pt",
    }
    provenance = {
        "experiment": "human_rodentia_seed44_continue_noes_to30_v2",
        "purpose": "complete the failed Human seed-44 replicate through epoch 30 without early stopping",
        "resume_epochs": [7, 20],
        "continued_epoch_ranges": [[8, 20], [21, 30]],
        "early_stopping_patience": 0,
        "selection_metric": "RefSeq validation arithmetic mean AP over donor, acceptor, start, stop",
        "source_results": {
            "original": {"path": provenance_path(original_json), "sha256": sha256(original_json)},
            "continued": {"path": provenance_path(continued_json), "sha256": sha256(continued_json)},
        },
        "checkpoints": {
            name: {"path": provenance_path(path), "sha256": sha256(path)}
            for name, path in checkpoint_paths.items()
        },
        "selected_epochs": {"original": 4, "extended": 22, "final": 30},
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    delta = float(extended_best["mean_AP"]) - float(original_best["mean_AP"])
    print(f"original best epoch 4 mean AP: {float(original_best['mean_AP']):.9f}")
    print(f"extended best epoch 22 mean AP: {float(extended_best['mean_AP']):.9f}")
    print(f"delta: {delta:+.9f}")


if __name__ == "__main__":
    main()
