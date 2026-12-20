#!/usr/bin/env bash
# Old Dmel data + H+M+C seed-42 init, cybertron's lr 3e-4 recipe, 8 of 15 cosine epochs.
# Compare with the Human-only-init run on the same data (best epoch 10, val AP 0.9152, UniAnn 77.9, EU 89.4)
# and with H+M+C init on the current data (best epoch 1).
set -uo pipefail
cd /home/bchen103/cnn-mamba
export CNN_MAMBA_PYTHON=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
export UNIANN_BRANCH=08eaf1595faf469069b9fd28a42973b84ce1e27e
export SWEEP_CONFIG=configs/droso_old_eviann_w10_hmc_init_8of15_lr3e4_nowarmup.json
export PROCESSED_ROOT=data/processed/cds_gating
export CELL=w10_frame EVAL_BATCH=8 SEEDS=42 EVAL_CHECKPOINTS="last best"
export INIT_CHECKPOINT=/home/bchen103/cnn-mamba/runs/human/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42/chr1held/best_model.pt
export CHRX_EVIANN=/home/bchen103/cnn-mamba/data/processed/dmel_old_eviann_v1/chrX_plus_EviAnn_CDS.gff
export SWEEP_TAG=droso_old_eviann_w10_lr3e4_init_hmcsplicehuman_8ep_v1
echo "[$(date -Is)] start $SWEEP_TAG"
bash scripts/run_coleoptera_w1_seed_sweep.sh > results/droso_old_eviann_hmc_init_v1/run.log 2>&1 \
    && echo "[$(date -Is)] done" || echo "[$(date -Is)] FAILED (see run.log)"
