#!/usr/bin/env python3
"""Relative L2 distances between the epoch checkpoints an average was built from.

For each group of epochs, reports the largest and mean pairwise distance
``||a - b|| / sqrt(||a|| ||b||)`` over the concatenated trainable weights, the
measure that separated the collapsed Human averages from the safe ones.
"""

import argparse
import itertools
import json
from pathlib import Path

import torch


def flat_weights(path: Path) -> torch.Tensor:
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    return torch.cat([
        value.float().reshape(-1) for key, value in sorted(state.items())
        if value.is_floating_point()
    ])


def relative_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    scale = (a.norm() * b.norm()).sqrt()
    return float((a - b).norm() / scale)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--epochs", required=True,
                        help="comma-separated epoch numbers, e.g. 6,7,8")
    parser.add_argument("--pattern", default="epoch_{epoch:03d}.pt")
    parser.add_argument("--label", default="")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    epochs = [int(x) for x in args.epochs.split(",")]
    weights = {
        epoch: flat_weights(args.checkpoint_dir / args.pattern.format(epoch=epoch))
        for epoch in epochs
    }
    pairs = {
        f"{a}-{b}": relative_distance(weights[a], weights[b])
        for a, b in itertools.combinations(epochs, 2)
    }
    result = {
        "label": args.label,
        "checkpoint_dir": str(args.checkpoint_dir),
        "epochs": epochs,
        "pairwise": pairs,
        "max_pairwise": max(pairs.values()) if pairs else 0.0,
        "mean_pairwise": sum(pairs.values()) / len(pairs) if pairs else 0.0,
        "epoch_span": max(epochs) - min(epochs),
    }
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
