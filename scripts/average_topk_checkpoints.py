#!/usr/bin/env python3
"""Top-k checkpoint weight averaging for any run (generic form of the ap2/ap3/ap4
and vl2/vl3/vl4 strategies in scripts/make_checkpoint_average_strategy_jobs.py).

Selection, identical to the Dmel top-k experiment
(results/coleoptera_w1_checkpoint_average_topk_v1):
  --by ap        rank epochs by validation mean AP, highest first (apK);
  --by val_loss  rank epochs by validation loss, lowest first (vlK);
  ties go to the earlier epoch; the top k epochs are averaged in epoch order
  (the order does not change an arithmetic mean). k=1 is the single best
  checkpoint and is not written. Only validation numbers are used, never the
  held-out test chromosome.

Averaging: cnn_mamba.average_checkpoints, an arithmetic mean of every floating
model_state_dict tensor (float64 accumulator), with integer buffers required to
be identical. Optimizer/RNG state is dropped and a .json provenance sidecar
records the source epochs and SHA256s.

Per-epoch validation numbers come from either
  --results-json RUN_DIR/results.json        (history[].mean_AP / validation_loss), or
  --history-tsv per_epoch_validation.tsv     (columns epoch, validation_mean_AP,
                                              validation_loss; written by
                                              scripts/export_inference_checkpoints.py).
Source checkpoints: --checkpoint-pattern with {epoch} (str.format), default
"<dir of the history file>/epoch_checkpoints/epoch_{epoch:03d}.pt". Full and
inference-only checkpoints both work (only model_state_dict is averaged).

Example (Human+mouse+chicken seed 42, the published full checkpoints):
  PYTHONPATH=src python scripts/average_topk_checkpoints.py \\
    --history-tsv results/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42/per_epoch_validation.tsv \\
    --checkpoint-pattern 'models/full/human_mouse_chicken_refseq_splicehuman_seed42_chr1held/epoch_{epoch:03d}.pt' \\
    --k 2 3 4 --by ap --output-dir models/averaged/human_mouse_chicken_refseq_splicehuman_seed42_chr1held
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def read_history(args):
    if args.results_json:
        history = json.loads(args.results_json.read_text())["history"]
        return {int(h["epoch"]): (float(h["mean_AP"]), float(h["validation_loss"])) for h in history}
    with open(args.history_tsv) as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        return {int(r["epoch"]): (float(r["validation_mean_AP"]), float(r["validation_loss"])) for r in rows}


def top_k(history, k, by):
    if by == "ap":
        ranked = sorted(history, key=lambda e: (-history[e][0], e))
    else:
        ranked = sorted(history, key=lambda e: (history[e][1], e))
    return sorted(ranked[:k])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--results-json", type=Path)
    src.add_argument("--history-tsv", type=Path)
    p.add_argument("--checkpoint-pattern")
    p.add_argument("--k", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--by", choices=("ap", "val_loss"), default="ap")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true", help="print the epoch sets only")
    a = p.parse_args()

    history = read_history(a)
    pattern = a.checkpoint_pattern or str(
        (a.results_json or a.history_tsv).parent / "epoch_checkpoints" / "epoch_{epoch:03d}.pt")
    prefix = "ap" if a.by == "ap" else "vl"
    print("epoch\tval_mean_AP\tval_loss")
    for e in sorted(history):
        print(f"{e}\t{history[e][0]:.6f}\t{history[e][1]:.6f}")

    for k in a.k:
        if not 2 <= k <= len(history):
            sys.exit(f"k={k} must be in 2..{len(history)}")
        epochs = top_k(history, k, a.by)
        name = f"{prefix}{k}"
        print(f"{name}: epochs {','.join(map(str, epochs))}")
        if a.dry_run:
            continue
        sources = [pattern.format(epoch=e) for e in epochs]
        output = a.output_dir / f"{name}_epochs_{'_'.join(f'{e:02d}' for e in epochs)}.pt"
        subprocess.run([sys.executable, "-m", "cnn_mamba.average_checkpoints",
                        "--checkpoints", *sources, "--output", str(output)], check=True)


if __name__ == "__main__":
    main()
