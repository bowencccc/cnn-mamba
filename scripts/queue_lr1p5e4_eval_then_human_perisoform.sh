#!/usr/bin/env bash
# GPU queue (one A4500): wait for the per-isoform lr 1.5e-4 seed sweep, run its
# checkpoint-averaging and prediction-averaging evaluations, then train the
# Human per-isoform model.
set -uo pipefail
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_dir"
export CNN_MAMBA_PYTHON="${CNN_MAMBA_PYTHON:-/home/bchen103/miniforge3/envs/cnn_mamba_k7/bin/python}"
log() { echo "[$(date -Is)] $*"; }
sweep=coleoptera_w1_seed_sweep_fixed15_perisoform_lr1p5e4_v1

while pgrep -f "SWEEP_TAG=$sweep|run_coleoptera_w1_seed_sweep.sh" > /dev/null \
        || [[ ! -s "results/$sweep/per_seed.tsv" ]] \
        || (( $(tail -n +2 "results/$sweep/per_seed.tsv" | wc -l) < 5 )); do
    sleep 300
done
while pgrep -f prepare_human_per_isoform > /dev/null; do sleep 300; done
log "lr 1.5e-4 sweep done"

avg=coleoptera_w1_checkpoint_average_perisoform_v1
[[ -f "results/$avg/jobs.tsv" && ! -f "results/$avg/jobs.lr3e-4_lr1e-4.tsv" ]] && \
    cp "results/$avg/jobs.tsv" "results/$avg/jobs.lr3e-4_lr1e-4.tsv"
log "weight averaging (pm1/pm2/fwd2) for lr 1.5e-4"
SOURCE_SWEEPS="$sweep" UNIANN_JOBS=6 bash scripts/run_checkpoint_average_windows.sh \
    > "results/$avg/launcher.lr1p5e4.log" 2>&1 || log "weight averaging FAILED"

log "prediction averaging for lr 1.5e-4"
LRS="3e-4 1e-4 1.5e-4" UNIANN_JOBS=6 bash scripts/run_prediction_average_eval.sh \
    > results/coleoptera_w1_prediction_average_perisoform_v1/launcher.lr1p5e4.log 2>&1 \
    || log "prediction averaging FAILED"

log "human per-isoform training"
bash scripts/run_human_rodentia_perisoform_chr1train.sh > /dev/null 2>&1 || log "human training FAILED"
log "queue complete"
