#!/usr/bin/env bash
# Evaluate the cybertron 1 kb label-quality-ordering checkpoints on chrX+:
# candidate AUPRC, four-state vector scaling fit on 3L, UniAnn 08eaf15 and
# strict gffcompare locus F1. Training is skipped because results.json is
# already in place beside each checkpoint.
set -uo pipefail
cd /home/bchen103/cnn-mamba
log() { echo "[$(date -Is)] $*"; }
export CNN_MAMBA_PYTHON=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
export UNIANN_BRANCH=08eaf1595faf469069b9fd28a42973b84ce1e27e
export SWEEP_CONFIG=configs/droso_coleoptera_w1_perisoform_fixed15_quality_order_lr1e4.json
export PROCESSED_ROOT=data/processed/coleoptera_eviann_w1_perisoform_quality_v1
export CELL=w1 EVAL_BATCH=64 SEEDS="42 43 44 45 46" EVAL_CHECKPOINTS=best
for arm in shuffle hqfirst lqfirst; do
    tag=coleoptera_w1_quality_order_lr1e4_${arm}_v1
    log "$arm -> $tag"
    SWEEP_TAG="$tag" bash scripts/run_coleoptera_w1_seed_sweep.sh \
        > "results/coleoptera_w1_quality_order_eval_v1/${arm}.log" 2>&1 \
        && log "$arm done" || log "$arm FAILED (see ${arm}.log)"
done
log "all done"
