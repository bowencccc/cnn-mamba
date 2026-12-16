#!/usr/bin/env bash
# Continue the remaining seeds of the Human-only-splice seed screen
# (scripts/run_human_mouse_chicken_splice_human_seed_screen.sh) to early
# stopping, then evaluate each best_model.pt on Human chr1+ exactly like the
# selected seed (seed42_final). Same recipe, same tag, same run directories:
# each seed resumes from its epoch-1 last_model.pt (run_human.py adds --resume).
#
# Trainings run one at a time (the GPU is compute-bound); each evaluation runs
# in the background while the next seed trains. Re-running skips finished steps.
# Env: SEEDS (default "43 44 45 46"), CNN_MAMBA_PYTHON, CNN_MAMBA_WORKERS,
#      SNAPSHOT_EVERY_STEPS / SNAPSHOT_START_EPOCH (optional: also save weights
#      every N optimizer steps from that epoch on, train.py --snapshot-every-steps;
#      training itself is unchanged).
set -euo pipefail
repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-python}"
tag=human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1
data_root=data/processed/human_mouse_chicken_refseq_perisoform_w10_chr1held
calibration_root=data/processed/human_refseq_w10_split42
result_root=results/$tag
uniann_pin=08eaf1595faf469069b9fd28a42973b84ce1e27e
seeds=(${SEEDS:-43 44 45 46})
export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
export CNN_MAMBA_PYTHON="$python_bin"
cd "$repo_dir"
log() { echo "[$(date -Is)] $*"; }

run_dir_of() { echo "runs/human/$tag/seed$1/chr1held"; }

train() {  # train <seed> <epochs> <log>  (identical to the screen script)
    "$python_bin" scripts/run_human.py \
        --regime chr1held --stages train \
        --experiment-tag "$tag/seed$1" --data-root "$data_root" \
        --epochs "$2" --scheduler-epochs 5 \
        --micro-batch 8 --grad-accum 1 \
        --workers "${CNN_MAMBA_WORKERS:-6}" \
        --frame-dilation 3 \
        --joint-frame-aux-weight 0.1 --joint-noncoding-weight 0.1 \
        --early-stopping-patience 3 --early-stopping-min-delta 0.0001 \
        --record-gradient-norms --training-labels reference --isoform-sampling \
        --seed "$1" --splice-unsupervised-prefixes mouse,chicken \
        ${SNAPSHOT_EVERY_STEPS:+--snapshot-every-steps "$SNAPSHOT_EVERY_STEPS" --snapshot-start-epoch "${SNAPSHOT_START_EPOCH:-1}"} \
        > "$3" 2>&1
}

evaluate() {  # evaluate <subtag> <checkpoint>  (identical to the screen script)
    local jobs_tsv="$result_root/$1/jobs.tsv"
    mkdir -p "$result_root/$1"
    printf '%s\t%s\t%s\n' "$1" "$repo_dir/$2" "$repo_dir/$calibration_root" > "$jobs_tsv"
    log "$1: chr1 held-out evaluation"
    JOBS_TSV="$jobs_tsv" OUTPUT_TAG="$tag" UNIANN_BRANCH="$uniann_pin" \
        scripts/run_human_rodentia_uniann_eval.sh > "$result_root/$1/eval.log" 2>&1 \
        && log "$1: evaluation done" \
        || log "$1: evaluation FAILED (see $result_root/$1/eval.log)"
}

locus_f1() {
    local metrics="work/uniann/$tag/$1/chr1/vector_uniann_builtin_header/locus_metrics.tsv"
    if [[ -s "$metrics" ]]; then awk -F'\t' '$1 == "UniAnn" {print $4}' "$metrics"; fi
    return 0
}

finished() {  # finished <run_dir>: trained past epoch 1 to early stopping or the epoch limit
    "$python_bin" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("early_stopped") or len(d["history"]) >= 30 else 1)' \
        "$1/results.json" 2>/dev/null
}

eval_pids=()
for seed in "${seeds[@]}"; do
    run_dir="$(run_dir_of "$seed")"
    [[ -s "$run_dir/last_model.pt" ]] || { log "seed$seed: no epoch-1 checkpoint in $run_dir; skipping"; continue; }
    if ! finished "$run_dir"; then
        log "seed$seed: continuing training (resume, at most 30 epochs)"
        if ! train "$seed" 30 "$result_root/seed$seed/train_continue.log"; then
            log "seed$seed: continued training FAILED (see $result_root/seed$seed/train_continue.log)"
            continue
        fi
        log "seed$seed: continued training done"
    fi
    if [[ -z "$(locus_f1 "seed${seed}_final")" ]]; then
        evaluate "seed${seed}_final" "$run_dir/best_model.pt" &
        eval_pids+=($!)
    fi
done
for pid in "${eval_pids[@]}"; do wait "$pid" || true; done

# Summary over all five seeds (seed42_final from the screen script).
{
    printf 'seed\tbest_epoch\tbest_val_mean_AP\tuniann_f1_chr1\teviann_uniann_f1_chr1\n'
    for seed in 42 "${seeds[@]}"; do
        metrics="work/uniann/$tag/seed${seed}_final/chr1/vector_uniann_builtin_header/locus_metrics.tsv"
        "$python_bin" - "$(run_dir_of "$seed")/results.json" "$metrics" "$seed" <<'EOF'
import csv, json, sys
res, metrics, seed = sys.argv[1:]
d = json.load(open(res))
hist = d.get("history", [])
best = max(hist, key=lambda h: h.get("validation_mean_AP", h.get("mean_AP", -1)), default={})
f1 = {}
try:
    for row in csv.DictReader(open(metrics), delimiter="\t"):
        f1[row["method"].strip()] = row["f1"]
except FileNotFoundError:
    pass
print("\t".join([seed, str(best.get("epoch", "")), str(round(d.get("best_validation_mean_AP", float("nan")), 4)),
                 f1.get("UniAnn", ""), f1.get("EviAnn+UniAnn", "")]))
EOF
    done
} > "$result_root/final_seeds.tsv"
cat "$result_root/final_seeds.tsv"
log "all seeds complete"
