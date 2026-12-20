#!/usr/bin/env bash
# Learning-rate test for the 10 kb Human-init setting, seed 42.
# Baseline: results/coleoptera_w10_perisoform_lr1e4_nowarmup_init_hmcsplicehuman_shuffle_v1
#   lr 1e-4, effective batch 8, warmup 1 step  -> peaks at epoch 1, val AP 0.8742
# This arm: lr 3e-4, effective batch 40, warmup 201 steps, 5 epochs of a 15-epoch cosine.
set -uo pipefail
cd /home/bchen103/cnn-mamba
log() { echo "[$(date -Is)] $*"; }

export CNN_MAMBA_PYTHON=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
export UNIANN_BRANCH=08eaf1595faf469069b9fd28a42973b84ce1e27e
export SWEEP_CONFIG=configs/droso_coleoptera_w10_perisoform_lr3e4_ga10_warmup_v1.json
export PROCESSED_ROOT=data/processed/coleoptera_eviann_w10_perisoform_v1
export CELL=w10 EVAL_BATCH=8 SEEDS=42 EVAL_CHECKPOINTS=best
export INIT_CHECKPOINT=/home/bchen103/cnn-mamba/runs/human/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42/chr1held/best_model.pt
export SWEEP_TAG=coleoptera_w10_perisoform_lr3e4_ga10_init_hmcsplicehuman_v1

log "start: lr 3e-4, effective batch 40, warmup 201, 5 epochs of a 15-epoch cosine"
bash scripts/run_coleoptera_w1_seed_sweep.sh \
    > results/coleoptera_w10_lr3e4_test_v1/run.log 2>&1 \
    && log "done" || log "FAILED (see run.log)"
