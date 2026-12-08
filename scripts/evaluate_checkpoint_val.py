"""Evaluate a trained checkpoint on another dataset's split with train.evaluate().

Used for cross-evaluation: e.g. a model trained on EviAnn windows scored on the
EviAnn-or-RefSeq union validation windows, and vice versa. Metrics are RefSeq
site AP/F1 exactly as logged during training (same function, same centre crop).
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cnn_mamba.model import model_from_checkpoint
from cnn_mamba.train import PUDataset, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    window, stride = int(config["window_size"]), int(config["stride"])
    center_left = (window - stride) // 2
    joint = float(config.get("joint_frame_aux_weight", 0.0))
    phase = float(config.get("phase_aux_weight", 0.0))
    cds = float(config.get("cds_aux_weight", 0.0))
    dataset = PUDataset(
        args.data_root / args.split,
        require_phase=phase > 0 or joint > 0,
        require_cds=cds > 0 or joint > 0,
        require_cds_boundary=int(config.get("cds_boundary_radius", 0)) > 0,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0)
    device = torch.device("cuda")
    model = model_from_checkpoint(checkpoint, device).eval()
    with torch.no_grad():
        metrics, losses = evaluate(
            model, loader, device, bool(config.get("amp", True)),
            center_left, center_left + stride,
            float(config.get("splice_loss_weight", 0.25)), phase, cds,
            int(config.get("cds_boundary_radius", 0)),
            float(config.get("cds_far_loss_weight", 0.1)),
            joint, float(config.get("joint_noncoding_weight", 0.1)),
        )
    mean_ap = sum(metrics[name]["AP"] for name in ("donor", "acceptor", "start", "stop")) / 4
    result = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_epoch": checkpoint.get("epoch"),
              "data_root": str(args.data_root.resolve()), "split": args.split,
              "windows": len(dataset), "mean_AP": mean_ap,
              "metrics": metrics, "losses": losses}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(f"mean AP={mean_ap:.4f} windows={len(dataset):,}")
    for name in ("donor", "acceptor", "start", "stop"):
        print(f"  {name:8s} AP={metrics[name]['AP']:.4f}")


if __name__ == "__main__":
    main()
