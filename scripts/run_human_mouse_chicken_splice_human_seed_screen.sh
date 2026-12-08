#!/usr/bin/env bash
# One-epoch seed screen, then continue the best seed.
# Human + mouse + chicken RefSeq CNN-Mamba, Human chr1 held out, splice-site
# supervision from Human only.
#
# Data: the combined per-isoform dataset built by
# scripts/run_human_mouse_chicken_refseq.sh (train = per-isoform windows of all
# three species, val = union windows of all three, test = Human chr1).
# train.py --splice-unsupervised-prefixes mouse,chicken: mouse and chicken
# windows keep their start/stop and joint-frame (coding) losses but contribute
# no splice-site loss; Human windows keep every task. Validation is unchanged
# (pooled RefSeq val AP of all three species).
#
# Recipe = human_mouse_chicken_refseq_perisoform_v1: lr 3e-4 (train.py
# default), 5-epoch cosine, patience 3, joint-frame 0.1/0.1, frame dilation 3,
# bf16, --training-labels reference --isoform-sampling, effective batch 8.
# One difference: micro-batch 8 x grad-accum 1 instead of 4 x 2 (same
# effective batch and window order; 23% more windows/s on the RTX A4500,
# 12.7 GB). Two concurrent trainings gave no extra throughput (the GPU is
# compute-bound), hence PARALLEL=1.
#
# 1. Screen: every seed trains for one epoch (--epochs 1 --scheduler-epochs 5,
#    so epoch 1 sees exactly the learning-rate schedule of a full run).
#    PARALLEL trainings share the GPU.
# 2. Each epoch-1 checkpoint is evaluated on Human chr1+ as soon as it exists
#    (scripts/run_human_rodentia_uniann_eval.sh, UniAnn pinned to 08eaf15);
#    evaluations run one at a time in the background.
# 3. The seed with the highest UniAnn-only strict locus F1 on chr1+ is selected
#    (results/<tag>/selection.tsv).
# 4. That seed resumes from its last_model.pt (optimizer, data generator and
#    early-stopping state restored) and trains on to early stopping, at most
#    30 epochs; its final best_model.pt is evaluated the same way.
#
# Re-running skips finished steps. Env: SEEDS (default "42 43 44 45 46"),
# PARALLEL (default 1), CNN_MAMBA_PYTHON, CNN_MAMBA_WORKERS.
set -euo pipefail
repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-python}"
tag=human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1
data_root=data/processed/human_mouse_chicken_refseq_perisoform_w10_chr1held
calibration_root=data/processed/human_refseq_w10_split42
result_root=results/$tag
uniann_pin=08eaf1595faf469069b9fd28a42973b84ce1e27e
seeds=(${SEEDS:-42 43 44 45 46})
parallel="${PARALLEL:-1}"
export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
export CNN_MAMBA_PYTHON="$python_bin"
cd "$repo_dir"
mkdir -p "$result_root"
log() { echo "[$(date -Is)] $*"; }

[[ -s "$data_root/split_manifest.json" ]] \
    || { log "missing $data_root; run scripts/run_human_mouse_chicken_refseq.sh first"; exit 1; }

run_dir_of() { echo "runs/human/$tag/seed$1/chr1held"; }

train() {  # train <seed> <epochs> <log>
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
        > "$3" 2>&1
}

evaluate() {  # evaluate <subtag> <checkpoint>
    local jobs_tsv="$result_root/$1/jobs.tsv"
    mkdir -p "$result_root/$1"
    printf '%s\t%s\t%s\n' "$1" "$repo_dir/$2" "$repo_dir/$calibration_root" > "$jobs_tsv"
    log "$1: chr1 held-out evaluation"
    JOBS_TSV="$jobs_tsv" OUTPUT_TAG="$tag" UNIANN_BRANCH="$uniann_pin" \
        scripts/run_human_rodentia_uniann_eval.sh > "$result_root/$1/eval.log" 2>&1 \
        && log "$1: evaluation done" \
        || log "$1: evaluation FAILED (see $result_root/$1/eval.log)"
}

locus_f1() {  # locus_f1 <subtag> -> UniAnn-only F1, empty if missing
    local metrics="work/uniann/$tag/$1/chr1/vector_uniann_builtin_header/locus_metrics.tsv"
    if [[ -s "$metrics" ]]; then awk -F'\t' '$1 == "UniAnn" {print $4}' "$metrics"; fi
    return 0
}

# --- 1 + 2: one-epoch screen; evaluator follows the trainings ---------------
(
    for seed in "${seeds[@]}"; do
        run_dir="$(run_dir_of "$seed")"
        until [[ -s "$run_dir/epoch_checkpoints/epoch_001.pt" && -s "$run_dir/results.json" ]] \
              || [[ -e "$result_root/seed$seed/train.failed" ]]; do
            sleep 60
        done
        [[ -e "$result_root/seed$seed/train.failed" ]] && continue
        [[ -n "$(locus_f1 "seed${seed}_epoch1")" ]] && continue
        evaluate "seed${seed}_epoch1" "$run_dir/epoch_checkpoints/epoch_001.pt"
    done
) &
evaluator=$!

running=0
for seed in "${seeds[@]}"; do
    run_dir="$(run_dir_of "$seed")"
    mkdir -p "$result_root/seed$seed"
    [[ -s "$run_dir/epoch_checkpoints/epoch_001.pt" && -s "$run_dir/results.json" ]] && continue
    rm -f "$result_root/seed$seed/train.failed"
    if (( running >= parallel )); then wait -n || true; running=$((running - 1)); fi
    log "seed$seed: training epoch 1"
    (
        train "$seed" 1 "$result_root/seed$seed/train_epoch1.log" \
            && log "seed$seed: epoch 1 done" \
            || { touch "$result_root/seed$seed/train.failed"
                 log "seed$seed: training FAILED (see $result_root/seed$seed/train_epoch1.log)"; }
    ) &
    running=$((running + 1))
done
# Wait for the trainings, then the evaluator (also a child of this shell).
wait

# --- 3: select by UniAnn-only locus F1 -------------------------------------
best_seed="" best_f1=""
{
    printf 'seed\tval_mean_AP_epoch1\tuniann_f1_epoch1\n'
    for seed in "${seeds[@]}"; do
        f1="$(locus_f1 "seed${seed}_epoch1")"
        ap="$("$python_bin" -c 'import json,sys; print(round(json.load(open(sys.argv[1]))["best_validation_mean_AP"], 4))' \
              "$(run_dir_of "$seed")/results.json" 2>/dev/null || true)"
        printf '%s\t%s\t%s\n' "$seed" "$ap" "$f1"
        if [[ -n "$f1" ]] && { [[ -z "$best_f1" ]] || awk -v a="$f1" -v b="$best_f1" 'BEGIN{exit !(a > b)}'; }; then
            best_seed="$seed" best_f1="$f1"
        fi
    done
} > "$result_root/screen.tsv"
cat "$result_root/screen.tsv"
[[ -n "$best_seed" ]] || { log "no seed has a chr1 UniAnn result; stopping"; exit 1; }
printf 'selected_seed\tuniann_f1_epoch1\trule\n%s\t%s\thighest UniAnn-only strict locus F1 on chr1+ after epoch 1\n' \
    "$best_seed" "$best_f1" > "$result_root/selection.tsv"
log "selected seed$best_seed (UniAnn F1 $best_f1 after epoch 1)"

# --- 4: continue the selected seed -----------------------------------------
run_dir="$(run_dir_of "$best_seed")"
if ! "$python_bin" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if len(d["history"]) > 1 or d.get("early_stopped") else 1)' \
        "$run_dir/results.json" 2>/dev/null; then
    log "seed$best_seed: continuing training (resume from epoch 1, at most 30 epochs)"
    train "$best_seed" 30 "$result_root/seed$best_seed/train_continue.log" \
        || { log "seed$best_seed: continued training FAILED"; exit 1; }
    log "seed$best_seed: continued training done"
fi
evaluate "seed${best_seed}_final" "$run_dir/best_model.pt"
log "seed screen complete"
