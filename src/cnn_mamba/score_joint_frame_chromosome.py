#!/usr/bin/env python3
"""Export four-state non-CDS/frame probabilities chromosome-wide."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pysam
import torch

from .score_chromosome import (
    SiteScoreWriter, check_complete_precision, load_scorer,
    score_windows, scoring_parser, site_metadata,
)


def main():
    parser = scoring_parser(batch_size=8)
    parser.add_argument(
        "--save-logits", action="store_true",
        help="Save owned, uncalibrated four-state logits for future calibration",
    )
    parser.add_argument(
        "--sites-output-dir", type=Path, default=None,
        help=(
            "Also write all canonical candidate site scores (the score_chromosome "
            "output) from the same forward pass"
        ),
    )
    temperature_group = parser.add_mutually_exclusive_group()
    temperature_group.add_argument("--temperature", type=float, default=None)
    temperature_group.add_argument("--calibration-json", type=Path, default=None)
    temperature_group.add_argument(
        "--vector-calibration-json", type=Path, default=None,
        help="JSON containing classwise vector_scale and vector_bias",
    )
    args = parser.parse_args()

    class_order = ["non_CDS", "frame_0", "frame_1", "frame_2"]
    vector_scale = vector_bias = None
    if args.vector_calibration_json is not None:
        calibration = json.loads(args.vector_calibration_json.read_text())
        try:
            vector_scale = [float(calibration["vector_scale"][name]) for name in class_order]
            vector_bias = [float(calibration["vector_bias"][name]) for name in class_order]
        except (KeyError, TypeError, ValueError) as error:
            parser.error(f"invalid vector calibration JSON: {error}")
        if not all(np.isfinite(vector_scale)) or not all(np.isfinite(vector_bias)):
            parser.error("vector calibration parameters must be finite")
        temperature = 1.0
        calibration_path = str(args.vector_calibration_json.resolve())
        calibration_method = "vector_scaling"
    elif args.calibration_json is not None:
        calibration = json.loads(args.calibration_json.read_text())
        temperature = float(calibration["temperature"])
        calibration_path = str(args.calibration_json.resolve())
        calibration_method = "scalar_temperature"
    else:
        temperature = 1.0 if args.temperature is None else float(args.temperature)
        calibration_path = None
        calibration_method = "raw" if temperature == 1.0 else "scalar_temperature"
    if temperature <= 0:
        parser.error("temperature must be positive")

    if (
        args.sites_output_dir is not None
        and args.sites_output_dir.resolve() == args.output_dir.resolve()
    ):
        parser.error("--sites-output-dir must differ from --output-dir")
    sentinel = args.output_dir / ".complete.json"
    joint_done = check_complete_precision(args.output_dir, args.precision)
    sites_done = (
        args.sites_output_dir is None
        or check_complete_precision(args.sites_output_dir, args.precision)
    )
    if joint_done and sites_done:
        print(f"already complete: {args.output_dir}", flush=True)
        return
    checkpoint, model, device, window, stride = load_scorer(args.checkpoint, require_joint=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fasta = pysam.FastaFile(str(args.fasta))
    chrom_len = fasta.get_reference_length(args.chrom)
    probabilities = np.lib.format.open_memmap(
        args.output_dir / "joint_frame_probabilities.npy", mode="w+",
        dtype=np.float32, shape=(chrom_len, 4),
    )
    argmax = np.lib.format.open_memmap(
        args.output_dir / "joint_frame_argmax.npy", mode="w+",
        dtype=np.uint8, shape=(chrom_len,),
    )
    saved_logits = None
    if args.save_logits:
        saved_logits = np.lib.format.open_memmap(
            args.output_dir / "joint_frame_logits.npy", mode="w+",
            dtype=np.float32, shape=(chrom_len, 4),
        )

    sites = (
        None if args.sites_output_dir is None
        else SiteScoreWriter(args.sites_output_dir, fasta, args.chrom, chrom_len)
    )

    vector_scale_tensor = (
        None if vector_scale is None
        else torch.tensor(vector_scale, dtype=torch.float32, device=device)
    )
    vector_bias_tensor = (
        None if vector_bias is None
        else torch.tensor(vector_bias, dtype=torch.float32, device=device)
    )

    def write_joint(logits, owned):
        raw = logits.float()
        if vector_scale_tensor is not None:
            calibrated = raw * vector_scale_tensor + vector_bias_tensor
        else:
            calibrated = raw / temperature
        values = calibrated.softmax(-1).cpu().numpy()
        raw_values = raw.cpu().numpy() if saved_logits is not None else None
        for i, start, left, right in owned:
            destination = slice(start + left, start + right)
            local = values[i, left:right]
            probabilities[destination] = local
            argmax[destination] = local.argmax(1)
            if saved_logits is not None:
                saved_logits[destination] = raw_values[i, left:right]

    started = time.time()
    score_windows(model, fasta, args.chrom, chrom_len, window, stride, args.batch_size,
                  device, args.precision, sites=sites, write_joint=write_joint)
    fasta.close()
    if sites is not None:
        sites.finish(site_metadata(
            checkpoint, args.checkpoint, args.fasta, args.display_chrom,
            args.chrom, chrom_len, window, stride, started, precision=args.precision,
        ))
        print(f"complete: {args.sites_output_dir}", flush=True)
    probabilities.flush()
    argmax.flush()
    if saved_logits is not None:
        saved_logits.flush()
    metadata = {
        "precision": args.precision,
        "schema": "joint_frame_probabilities_v1",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "fasta": str(args.fasta.resolve()),
        "fasta_sequence_name": args.chrom,
        "chromosome": args.display_chrom,
        "strand": "+",
        "chromosome_length": chrom_len,
        "window_size": window,
        "stride": stride,
        "class_order": class_order,
        "calibration_method": calibration_method,
        "temperature": temperature if vector_scale is None else None,
        "calibration_json": calibration_path,
        "temperature_scope": (
            "joint_frame_head_only" if vector_scale is None else None
        ),
        "vector_scale": (
            None if vector_scale is None else dict(zip(class_order, vector_scale))
        ),
        "vector_bias": (
            None if vector_bias is None else dict(zip(class_order, vector_bias))
        ),
        "calibration_scope": "joint_frame_head_only",
        "coding_probability": "1 - P(non_CDS)",
        "position_convention": "row i is zero-based genomic position i",
        "overlap_resolution": "midpoint ownership of overlapping windows",
        "files": {
            "probabilities": "joint_frame_probabilities.npy",
            "argmax": "joint_frame_argmax.npy",
            "raw_logits": "joint_frame_logits.npy" if saved_logits is not None else None,
        },
        "elapsed_seconds": time.time() - started,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    sentinel.write_text(
        json.dumps({"schema": metadata["schema"], "complete": True}, indent=2)
        + "\n"
    )
    print(f"complete: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
