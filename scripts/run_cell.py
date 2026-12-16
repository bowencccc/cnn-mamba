#!/usr/bin/env python3
"""Run selected stages for one window/regime; suitable for one process per GPU."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def call(command):
    print("+ " + " ".join(map(str, command)), flush=True)
    subprocess.run([str(x) for x in command], check=True)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cell", required=True,
        help="Cell ID defined in the selected JSON config.",
    )
    parser.add_argument("--regime", choices=("heldout", "chrxtrain"), required=True)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/droso_window_grid.json"))
    parser.add_argument("--experiment-tag", default="",
                        help="Namespace new runs/scores/work without overwriting legacy outputs")
    parser.add_argument("--stages", default="train,score,auprc",
                        help="comma list: train,score,auprc,export,uniann")
    parser.add_argument("--uniann-root", type=Path,
                        default=Path(os.environ.get("UNIANN_ROOT", root.parent / "UniAnn")))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--weight-decay", type=float,
        help=(
            "Override AdamW weight decay; otherwise use the config value or "
            "cnn_mamba.train's default (1e-4)."
        ),
    )
    parser.add_argument(
        "--seed", type=int,
        help="Training random seed; defaults to the selected config's seed.",
    )
    parser.add_argument(
        "--data-root", type=Path,
        help="Override the processed cell directory used for training.",
    )
    parser.add_argument("--frame-dilation", type=int, default=0)
    parser.add_argument("--phase-aux-weight", type=float, default=0.0)
    parser.add_argument("--cds-aux-weight", type=float, default=0.0)
    parser.add_argument("--cds-boundary-radius", type=int, default=0)
    parser.add_argument("--cds-far-loss-weight", type=float, default=0.1)
    parser.add_argument("--joint-frame-aux-weight", type=float, default=0.0)
    parser.add_argument("--joint-noncoding-weight", type=float, default=0.1)
    parser.add_argument("--candidate-negative-weight", type=float, default=1.0)
    parser.add_argument("--candidate-propensity-root", type=Path)
    parser.add_argument("--start-stop-weight-root", type=Path)
    parser.add_argument(
        "--candidate-propensity-negative-weight", type=float, default=1.0
    )
    parser.add_argument("--record-gradient-norms", action="store_true")
    parser.add_argument("--quality-order", choices=("hq_first", "lq_first"),
                        help="passed to cnn_mamba.train --quality-order")
    parser.add_argument("--amp", action="store_true",
                        help="enable CUDA automatic mixed precision in training")
    parser.add_argument("--amp-dtype", choices=("fp16", "bf16"),
                        help="autocast dtype (default: cell amp_dtype or bf16)")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="initialize all weights (backbone and heads) from this "
                             "checkpoint; fresh optimizer/scheduler")
    parser.add_argument("--init-backbone-checkpoint", type=Path)
    parser.add_argument("--backbone-lr-multiplier", type=float, default=1.0)
    parser.add_argument("--freeze-pretrained-layers", type=int, default=0)
    parser.add_argument("--freeze-pretrained-epochs", type=int, default=0)
    parser.add_argument(
        "--eval-checkpoint", choices=("best", "last"), default="best",
        help="checkpoint scored by score/auprc/export: best validation epoch "
             "(best_model.pt) or the final epoch (last_model.pt; scores go to "
             "<score dir>/last)",
    )
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = json.loads(config_path.read_text())
    seed = config.get("seed", 42) if args.seed is None else args.seed
    try:
        cell = next(row for row in config["cells"] if row["id"] == args.cell)
    except StopIteration:
        parser.error(
            f"cell {args.cell!r} is not defined in {config_path}; "
            f"available cells: {[row['id'] for row in config['cells']]}"
        )
    stages = [x.strip() for x in args.stages.split(",") if x.strip()]
    unknown = set(stages) - {"train", "score", "auprc", "export", "uniann"}
    if unknown:
        parser.error(f"unknown stages: {sorted(unknown)}")

    data = root / "data"
    run_root = root / "runs"
    score_root = root / "artifacts" / "scores"
    uniann_work_root = root / "work" / "uniann"
    if args.experiment_tag:
        run_root /= args.experiment_tag
        score_root /= args.experiment_tag
        uniann_work_root /= args.experiment_tag
    run_dir = run_root / args.regime / args.cell
    checkpoint = run_dir / f"{args.eval_checkpoint}_model.pt"
    score_dir = score_root / args.regime / args.cell
    if args.eval_checkpoint == "last":
        score_dir /= "last"
    raw = data / "raw"

    if "train" in stages:
        train_data = args.data_root or (data / "processed" / args.cell)
        command = [sys.executable, "-m", "cnn_mamba.train", "--data-root",
                   train_data, "--mode", "baseline",
                   "--architecture", "cnn_mamba", "--cnn-kernel-size", "7",
                   "--epochs", str(config["epochs"]), "--batch-size", str(cell["micro_batch"]),
                   "--grad-accum", str(cell["grad_accum"]), "--window-size", str(cell["window_bp"]),
                   "--stride", str(cell["stride_bp"]), "--workers", str(args.workers),
                   "--seed", str(seed),
                   "--output-dir", run_dir, "--reference-name", "FlyBase", "--test-name", "chrX"]
        command.extend([
            "--frame-dilation", str(args.frame_dilation),
            "--phase-aux-weight", str(args.phase_aux_weight),
            "--cds-aux-weight", str(args.cds_aux_weight),
            "--cds-boundary-radius", str(args.cds_boundary_radius),
            "--cds-far-loss-weight", str(args.cds_far_loss_weight),
            "--joint-frame-aux-weight", str(args.joint_frame_aux_weight),
            "--joint-noncoding-weight", str(args.joint_noncoding_weight),
            "--candidate-negative-weight", str(args.candidate_negative_weight),
            "--backbone-lr-multiplier", str(args.backbone_lr_multiplier),
            "--freeze-pretrained-layers", str(args.freeze_pretrained_layers),
            "--freeze-pretrained-epochs", str(args.freeze_pretrained_epochs),
        ])
        if args.candidate_propensity_root is not None:
            command.extend([
                "--candidate-propensity-root",
                str(args.candidate_propensity_root),
                "--candidate-propensity-negative-weight",
                str(args.candidate_propensity_negative_weight),
            ])
        if args.start_stop_weight_root is not None:
            command.extend([
                "--start-stop-weight-root", str(args.start_stop_weight_root),
            ])
        if args.record_gradient_norms:
            command.append("--record-gradient-norms")
        if args.quality_order:
            command.extend(["--quality-order", args.quality_order])
        early_stopping = config.get("early_stopping")
        if early_stopping:
            command.extend([
                "--early-stopping-patience", str(early_stopping["patience"]),
                "--early-stopping-min-delta", str(early_stopping.get("min_delta", 0.0)),
            ])
        if config.get("lr") is not None:
            command.extend(["--lr", str(config["lr"])])
        weight_decay = (
            args.weight_decay
            if args.weight_decay is not None
            else config.get("weight_decay")
        )
        if weight_decay is not None:
            command.extend(["--weight-decay", str(weight_decay)])
        if config.get("warmup_epoch_fraction") is not None:
            command.extend(["--warmup-epoch-fraction",
                            str(config["warmup_epoch_fraction"])])
        if config.get("scheduler_epochs") is not None:
            command.extend(["--scheduler-epochs", str(config["scheduler_epochs"])])
        if args.regime == "chrxtrain":
            command.append("--include-test-in-train")
        if args.amp or cell.get("amp"):
            command.append("--amp")
            command.extend(["--amp-dtype", args.amp_dtype or cell.get("amp_dtype", "bf16")])
        if cell.get("dropout") is not None:
            command.extend(["--dropout", str(cell["dropout"])])
        if cell.get("gradient_checkpointing"):
            command.append("--gradient-checkpointing")
        if (run_dir / "last_model.pt").is_file():
            command.append("--resume")
        elif args.init_checkpoint is not None:
            command.extend(["--init-checkpoint", str(args.init_checkpoint)])
        elif args.init_backbone_checkpoint is not None:
            command.extend([
                "--init-backbone-checkpoint",
                str(args.init_backbone_checkpoint),
            ])
        call(command)
    elif not checkpoint.is_file() and args.eval_checkpoint == "last":
        parser.error(f"checkpoint not found: {checkpoint}")
    elif not checkpoint.is_file():
        external = root / "artifacts/checkpoints" / args.regime / args.cell / "best_model.pt"
        if external.is_file():
            checkpoint = external
        else:
            parser.error(f"checkpoint not found: {checkpoint} or {external}")

    if "score" in stages:
        call([sys.executable, "-m", "cnn_mamba.score_chromosome", "--checkpoint", checkpoint,
              "--output-dir", score_dir, "--fasta", raw / "dmel_genome.fa",
              "--chrom", "NC_004354.4", "--display-chrom", "chrX",
              "--batch-size", str(cell["score_batch"])])
    if "auprc" in stages:
        call([sys.executable, "-m", "cnn_mamba.evaluate_candidates", "--score-dir", score_dir,
              "--reference-gtf", raw / "dmel_reference.gtf", "--fasta", raw / "dmel_genome.fa",
              "--chrom", "NC_004354.4", "--output", score_dir / "candidate_auprc.tsv"])
    legacy = score_dir / "chrX_plus_scores.tsv"
    if "export" in stages or "uniann" in stages:
        call([sys.executable, "-m", "cnn_mamba.export_uniann_scores", "--score-dir", score_dir,
              "--output", legacy, "--chrom", "X", "--fasta", raw / "dmel_genome.fa",
              "--accession", "NC_004354.4"])
    if "uniann" in stages:
        call([sys.executable, "-m", "cnn_mamba.uniann_evaluate", "--uniann-root", args.uniann_root,
              "--fasta", raw / "dmel_chrX.fa", "--psauron", raw / "psauron_score_droso.csv",
              "--scores", legacy, "--reference-gtf", raw / "dmel_chrX_plus_CDS_reference.gtf",
              "--eviann-gff", raw / "dmel_chrX_plus_EviAnn_CDS.gff",
              "--output-dir", uniann_work_root / args.cell])


if __name__ == "__main__":
    main()
