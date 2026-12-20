#!/usr/bin/env bash
# Old Dmel data (old EviAnn labels, union windows) + Human-only epoch-10 init, cybertron's lr 3e-4 recipe.
# Compare with cybertron's identical-recipe run on the current Coleoptera per-isoform data:
#   best epoch 6, val AP 0.8945, UniAnn 70.15, EviAnn+UniAnn 84.05.
set -uo pipefail
cd /home/bchen103/cnn-mamba
export CNN_MAMBA_PYTHON=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
export UNIANN_BRANCH=08eaf1595faf469069b9fd28a42973b84ce1e27e
export SWEEP_CONFIG=configs/droso_old_eviann_w10_fixed15_lr3e4_nowarmup.json
export PROCESSED_ROOT=data/processed/cds_gating
export CELL=w10_frame EVAL_BATCH=8 SEEDS=42 EVAL_CHECKPOINTS="last best"
export INIT_CHECKPOINT=/home/bchen103/cnn-mamba/runs/human/human_joint_frame_beta010_es5_v1/chr1train/epoch_010.pt
export CHRX_EVIANN=/home/bchen103/cnn-mamba/data/processed/dmel_old_eviann_v1/chrX_plus_EviAnn_CDS.gff
export SWEEP_TAG=droso_old_eviann_w10_lr3e4_init_humanonly_v1
echo "[$(date -Is)] start $SWEEP_TAG"
bash scripts/run_coleoptera_w1_seed_sweep.sh > results/droso_old_eviann_label_test_v1/run.log 2>&1 \
    && echo "[$(date -Is)] done" || echo "[$(date -Is)] FAILED (see run.log)"
