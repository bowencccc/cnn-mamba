"""Precision settings shared by chromosome scorers."""

import argparse
import json
from pathlib import Path

import torch


def add_precision_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--precision", choices=("fp32", "bf16"), default="bf16",
        help="Forward-pass precision (default: bf16); bf16 uses CUDA autocast.",
    )


def forward_precision(precision: str):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16")


def check_complete_precision(output_dir: Path, precision: str) -> bool:
    if not (output_dir / ".complete.json").is_file():
        return False
    metadata = json.loads((output_dir / "metadata.json").read_text())
    previous = metadata.get("precision", "fp32")
    if previous != precision:
        raise SystemExit(
            f"{output_dir} is complete at precision {previous}, not {precision}; "
            "use another output directory"
        )
    return True
