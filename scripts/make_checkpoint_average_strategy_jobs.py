#!/usr/bin/env python3
"""Epoch sets for the additional weight-averaging strategies (chrX is never used).

Per (learning-rate sweep, seed); b = best epoch by 3L validation mean AP
(results/<sweep>/per_seed.tsv), validation loss from runs/.../results.json
(same 3L validation windows):

  vl2   the 2 epochs with the lowest validation loss
  vl3   the 3 epochs with the lowest validation loss
  vl4   the 4 epochs with the lowest validation loss
  ap2   the 2 epochs with the highest 3L validation mean AP (history mean_AP;
  ap3   the top-1 epoch is b, so ap1 = the single checkpoint)
  ap4
  w4f   b-1 .. b+2  (four contiguous, b second)
  w4b   b-2 .. b+1  (four contiguous, b third)
  even4 the four even epochs in b-3 .. b+4  } epoch-parity pair: same span,
  odd4  the four odd epochs in b-3 .. b+4   } alternate epochs (stride 2)

Writes <out>/strategies.tsv (one row per strategy, with the subtag whose
evaluation it uses) and <out>/jobs.tsv ("subtag<TAB>checkpoint" for
run_gap_selection_eval.sh, only checkpoints not evaluated before). A set
identical to an already evaluated average (pm1 / pm2 / fwd2 of
coleoptera_w1_checkpoint_average_perisoform_v1, or a strategy of
coleoptera_w1_checkpoint_average_strategies_v1) reuses that evaluation.
--strategies restricts the output to a subset.
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWEEPS = {
    "3e-4": "coleoptera_w1_seed_sweep_fixed15_perisoform_v1",
    "1.5e-4": "coleoptera_w1_seed_sweep_fixed15_perisoform_lr1p5e4_v1",
    "1e-4": "coleoptera_w1_seed_sweep_fixed15_perisoform_lr1e4_v1",
}
PREVIOUS_TAGS = ["coleoptera_w1_checkpoint_average_perisoform_v1", "coleoptera_w1_checkpoint_average_strategies_v1"]
MAX_EPOCH = 15


def checkpoint_name(epochs):
    if epochs == list(range(epochs[0], epochs[-1] + 1)):
        return f"avg_epoch{epochs[0]:02d}_{epochs[-1]:02d}.pt"  # matches run_checkpoint_average_windows.sh
    return "avg_epochs_" + "_".join(f"{e:02d}" for e in epochs) + ".pt"


def strategies(b, val_loss, val_ap):
    ranked = [e for e, _ in sorted(val_loss.items(), key=lambda kv: (kv[1], kv[0]))]
    by_ap = [e for e, _ in sorted(val_ap.items(), key=lambda kv: (-kv[1], kv[0]))]
    if by_ap[0] != b:
        raise SystemExit(f"top mean-AP epoch {by_ap[0]} != per_seed best epoch {b}")
    span = range(b - 3, b + 5)
    return {
        "vl2": sorted(ranked[:2]),
        "vl3": sorted(ranked[:3]),
        "vl4": sorted(ranked[:4]),
        "ap2": sorted(by_ap[:2]),
        "ap3": sorted(by_ap[:3]),
        "ap4": sorted(by_ap[:4]),
        "w4f": list(range(b - 1, b + 3)),
        "w4b": list(range(b - 2, b + 2)),
        "even4": [e for e in span if e % 2 == 0],
        "odd4": [e for e in span if e % 2 == 1],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-tag", default="coleoptera_w1_checkpoint_average_strategies_v1")
    p.add_argument("--lrs", nargs="+", default=list(SWEEPS))
    p.add_argument("--strategies", nargs="+", help="only these strategy names (default: all)")
    a = p.parse_args()
    out = ROOT / "results" / a.output_tag
    out.mkdir(parents=True, exist_ok=True)

    evaluated = {}  # resolved checkpoint -> tag/subtag with finished chrX evaluation
    for prev in PREVIOUS_TAGS:
        if prev == a.output_tag:
            continue
        for jobs in sorted((ROOT / "results" / prev).glob("jobs*.tsv")):
            for subtag, ckpt in csv.reader(open(jobs), delimiter="\t"):
                done = ROOT / "work/uniann" / prev / subtag / "chrX/vector_uniann_builtin_header/gap_locus_metrics.tsv"
                if done.is_file():
                    evaluated.setdefault(str((ROOT / ckpt).resolve()), f"{prev}/{subtag}")

    rows, jobs = [], []
    for lr in a.lrs:
        sweep = SWEEPS[lr]
        per_seed = list(csv.DictReader(open(ROOT / "results" / sweep / "per_seed.tsv"), delimiter="\t"))
        for r in per_seed:
            seed, b = int(r["seed"]), int(r["best_epoch"])
            run = ROOT / "runs" / sweep / f"seed{seed}/chrxtrain/w1"
            history = json.loads((run / "results.json").read_text())["history"]
            val_loss = {int(h["epoch"]): float(h["validation_loss"]) for h in history}
            val_ap = {int(h["epoch"]): float(h["mean_AP"]) for h in history}
            for name, epochs in strategies(b, val_loss, val_ap).items():
                if a.strategies and name not in a.strategies:
                    continue
                if epochs[0] < 1 or epochs[-1] > MAX_EPOCH or len(set(epochs)) != len(epochs):
                    raise SystemExit(f"{lr} seed {seed} {name}: epochs {epochs} out of range")
                ckpt = run / "checkpoint_averages" / checkpoint_name(epochs)
                key = str(ckpt.resolve())
                subtag = f"{sweep}/seed{seed}/{name}"
                if key in evaluated:
                    eval_subtag = evaluated[key]
                else:
                    eval_subtag = f"{a.output_tag}/{subtag}"
                    evaluated[key] = eval_subtag
                    jobs.append((subtag, ckpt.relative_to(ROOT)))
                rows.append({"lr": lr, "sweep": sweep, "seed": seed, "best_epoch": b, "strategy": name,
                             "epochs": ",".join(map(str, epochs)),
                             "val_loss": ",".join(f"{val_loss[e]:.5f}" for e in epochs),
                             "checkpoint": str(ckpt.relative_to(ROOT)), "eval_subtag": eval_subtag})
    with open(out / "strategies.tsv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    with open(out / "jobs.tsv", "w") as h:
        for subtag, ckpt in jobs:
            h.write(f"{subtag}\t{ckpt}\n")
    print(f"{len(rows)} strategy rows, {len(jobs)} new checkpoints to evaluate -> {out}")


if __name__ == "__main__":
    main()
