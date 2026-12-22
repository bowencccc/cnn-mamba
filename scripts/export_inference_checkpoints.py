#!/usr/bin/env python3
"""Export inference-only checkpoints (cnn_mamba_inference_checkpoint_v1) from a
run's epoch_checkpoints/ and write a per-epoch validation table.

Each exported file keeps the exact model_state_dict, config and validation
mean AP of its epoch, and drops optimizer, gradient-scaler and RNG state, so it
scores and fine-tunes (--init-checkpoint) but cannot resume the optimizer
trajectory exactly.

Usage:
  export_inference_checkpoints.py RUN_DIR OUT_DIR PREFIX TABLE_TSV
writes OUT_DIR/PREFIX_epochNNN_inference.pt for every RUN_DIR/epoch_checkpoints/
epoch_NNN.pt, and TABLE_TSV with per-epoch losses, mean AP, per-task AP and the
SHA256 of the source and exported files.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch

TASKS = ("donor", "acceptor", "start", "stop")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    run_dir, out_dir, prefix, table = sys.argv[1:5]
    run_dir, out_dir, table = Path(run_dir), Path(out_dir), Path(table)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads((run_dir / "results.json").read_text())
    history = {h["epoch"]: h for h in results["history"]}
    best_ap = results["best_validation_mean_AP"]

    rows = []
    for source in sorted((run_dir / "epoch_checkpoints").glob("epoch_*.pt")):
        full = torch.load(source, map_location="cpu", weights_only=False)
        epoch = int(full["epoch"])
        portable = {
            "format": "cnn_mamba_inference_checkpoint_v1",
            "epoch": epoch,
            "model_state_dict": full["model_state_dict"],
            "config": full["config"],
            "mean_AP": full["mean_AP"],
            "best_validation_mean_AP": full["best_validation_mean_AP"],
            "source_checkpoint_sha256": sha256(source),
            "optimizer_state_included": False,
        }
        target = out_dir / f"{prefix}_epoch{epoch:03d}_inference.pt"
        torch.save(portable, target)
        h = history[epoch]
        reference = h["validation_reference"]
        rows.append({
            "epoch": epoch,
            "train_loss": f"{h['train_loss']:.6f}",
            "validation_loss": f"{h['validation_loss']:.6f}",
            "validation_mean_AP": f"{h['mean_AP']:.6f}",
            **{f"validation_{t}_AP": f"{reference[t]['AP']:.6f}" for t in TASKS},
            "best": "yes" if abs(h["mean_AP"] - best_ap) < 1e-12 else "",
            "epoch_hours": f"{h['epoch_seconds'] / 3600:.2f}",
            "checkpoint": target.name,
            "checkpoint_sha256": sha256(target),
            "source_checkpoint_sha256": portable["source_checkpoint_sha256"],
        })
        print(target, target.stat().st_size)

    with open(table, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(table)


if __name__ == "__main__":
    main()
