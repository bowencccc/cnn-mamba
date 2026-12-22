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

Dynamic variant (--dynamic): always the top-2 epochs by validation mean AP;
then the 3rd-ranked epoch is added if its AP is within --add-tolerance[0] of
the top-1 AP, and (only if the 3rd was added) the 4th if within
--add-tolerance[1]. Defaults 0.02 / 0.005: on Dmel adding the 3rd helped in
14/15 runs even at a 0.015 gap, the 4th only in 3-5/15 (see
docs/CHECKPOINT_AVERAGING.md).

Validation gate (--val-gate-data-root, with --dynamic): every average the AP-gap
rule would use is also scored on that dataset's validation split with
scripts/evaluate_checkpoint_val.py (the trainer's own evaluate()), and is kept
only if its validation mean AP is at least the current choice's minus
--val-gate-tolerance (start: the single best epoch, its AP from the training
history). The first rejected step stops the search. This catches averages of
checkpoints that are far apart in weight space (Human seed 42: epochs 2+3+5
pass the AP-gap rule but the averaged model collapses).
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


def dynamic_top_k(history, tolerances):
    """Fixed top-2, then add the 3rd, 4th, ... ranked epoch while its validation
    mean AP is within tolerances[i] of the top-1 epoch's (absolute AP units).
    Stops at the first epoch that fails; returns (sorted epochs, decision rows)."""
    ranked = sorted(history, key=lambda e: (-history[e][0], e))
    best = history[ranked[0]][0]
    chosen, rows = ranked[:2], []
    for rank, tolerance in enumerate(tolerances, start=3):
        if rank > len(ranked):
            break
        epoch = ranked[rank - 1]
        gap = best - history[epoch][0]
        added = gap <= tolerance
        rows.append({"rank": rank, "epoch": epoch, "val_mean_AP": history[epoch][0],
                     "gap_to_top1": gap, "tolerance": tolerance, "added": added})
        if not added:
            break
        chosen.append(epoch)
    return sorted(chosen), rows


def average(pattern, epochs, output):
    sources = [pattern.format(epoch=e) for e in epochs]
    subprocess.run([sys.executable, "-m", "cnn_mamba.average_checkpoints",
                    "--checkpoints", *sources, "--output", str(output)], check=True)


def val_mean_ap(checkpoint, data_root, output, batch_size, workers):
    """Validation mean AP of a checkpoint (cached in OUTPUT json)."""
    if not output.is_file():
        script = Path(__file__).resolve().parent / "evaluate_checkpoint_val.py"
        subprocess.run([sys.executable, str(script), "--checkpoint", str(checkpoint),
                        "--data-root", str(data_root), "--split", "val",
                        "--batch-size", str(batch_size), "--workers", str(workers),
                        "--output", str(output)], check=True)
    result = json.loads(output.read_text())
    return result["mean_AP"], {t: result["metrics"][t]["AP"]
                               for t in ("donor", "acceptor", "start", "stop")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--results-json", type=Path)
    src.add_argument("--history-tsv", type=Path)
    p.add_argument("--checkpoint-pattern")
    p.add_argument("--k", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--by", choices=("ap", "val_loss"), default="ap")
    p.add_argument("--output-dir", type=Path, help="required unless --dry-run")
    p.add_argument("--dynamic", action="store_true",
                   help="instead of --k: fixed top-2 by val mean AP, then add the 3rd/4th "
                        "ranked epoch while it is within --add-tolerance of the top-1 AP")
    p.add_argument("--add-tolerance", type=float, nargs="+", default=[0.02, 0.005],
                   help="max val-mean-AP gap to the top-1 epoch for adding the 3rd, 4th, ... "
                        "epoch (default 0.02 0.005, from the Dmel top-k results)")
    p.add_argument("--val-gate-data-root", type=Path,
                   help="with --dynamic: score each candidate average on DATA_ROOT/val and keep "
                        "it only if its val mean AP does not drop (see --val-gate-tolerance)")
    p.add_argument("--val-gate-tolerance", type=float, default=0.0,
                   help="allowed val-mean-AP drop per accepted step (default 0)")
    p.add_argument("--val-gate-batch-size", type=int, default=8)
    p.add_argument("--val-gate-workers", type=int, default=4)
    p.add_argument("--dry-run", action="store_true", help="print the epoch sets only")
    a = p.parse_args()
    if a.dynamic and a.by != "ap":
        p.error("--dynamic ranks by validation mean AP; use --by ap")
    if a.val_gate_data_root and not a.dynamic:
        p.error("--val-gate-data-root works with --dynamic")
    if a.output_dir is None and not a.dry_run:
        p.error("--output-dir is required unless --dry-run")

    history = read_history(a)
    pattern = a.checkpoint_pattern or str(
        (a.results_json or a.history_tsv).parent / "epoch_checkpoints" / "epoch_{epoch:03d}.pt")
    prefix = "ap" if a.by == "ap" else "vl"
    print("epoch\tval_mean_AP\tval_loss")
    for e in sorted(history):
        print(f"{e}\t{history[e][0]:.6f}\t{history[e][1]:.6f}")

    if a.dynamic:
        epochs, rows = dynamic_top_k(history, a.add_tolerance)
        for r in rows:
            print(f"rank {r['rank']}: epoch {r['epoch']} gap {r['gap_to_top1']:.4f} "
                  f"<= {r['tolerance']}? {'add' if r['added'] else 'stop'}")
        name = f"dyn_ap{len(epochs)}"
        print(f"{name}: epochs {','.join(map(str, epochs))}")
        if a.dry_run:
            return
        selection = {
            "rule": "top-2 by val mean AP, then add rank 3, 4, ... while "
                    "top1_AP - AP <= tolerance; stop at the first failure",
            "add_tolerance": a.add_tolerance, "decisions": rows}
        if a.val_gate_data_root:
            ranked = sorted(history, key=lambda e: (-history[e][0], e))
            chosen = sorted(ranked[:1])
            chosen_ap = history[ranked[0]][0]
            output, gate = Path(pattern.format(epoch=ranked[0])), []
            gate_dir = a.output_dir / "val_gate"
            gate_dir.mkdir(parents=True, exist_ok=True)
            for k in range(2, len(epochs) + 1):
                candidate = sorted(ranked[:k])
                tag = f"ap{k}_epochs_{'_'.join(f'{e:02d}' for e in candidate)}"
                path = a.output_dir / f"{tag}.pt"
                if not path.is_file():
                    average(pattern, candidate, path)
                ap, per_task = val_mean_ap(path, a.val_gate_data_root, gate_dir / f"{tag}.json",
                                           a.val_gate_batch_size, a.val_gate_workers)
                kept = ap >= chosen_ap - a.val_gate_tolerance
                gate.append({"k": k, "epochs": candidate, "val_mean_AP": ap, "per_task_AP": per_task,
                             "compared_to_AP": chosen_ap, "kept": kept})
                print(f"val gate ap{k} ({','.join(map(str, candidate))}): val mean AP {ap:.4f} "
                      f"vs current {chosen_ap:.4f} -> {'keep' if kept else 'reject, stop'}")
                if not kept:
                    break
                chosen, chosen_ap, output = candidate, ap, path
            selection |= {"val_gate": {"data_root": str(a.val_gate_data_root),
                                       "tolerance": a.val_gate_tolerance,
                                       "single_best_epoch": ranked[0],
                                       "single_best_val_mean_AP": history[ranked[0]][0],
                                       "steps": gate},
                          "epochs": chosen, "checkpoint": str(output)}
            print(f"selected: {'single epoch ' + str(chosen[0]) if len(chosen) == 1 else output.name}")
        else:
            output = a.output_dir / f"{name}_epochs_{'_'.join(f'{e:02d}' for e in epochs)}.pt"
            average(pattern, epochs, output)
            selection |= {"epochs": epochs, "checkpoint": output.name}
        (a.output_dir / "dynamic_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
        return

    for k in a.k:
        if not 2 <= k <= len(history):
            sys.exit(f"k={k} must be in 2..{len(history)}")
        epochs = top_k(history, k, a.by)
        name = f"{prefix}{k}"
        print(f"{name}: epochs {','.join(map(str, epochs))}")
        if a.dry_run:
            continue
        average(pattern, epochs, a.output_dir / f"{name}_epochs_{'_'.join(f'{e:02d}' for e in epochs)}.pt")


if __name__ == "__main__":
    main()
