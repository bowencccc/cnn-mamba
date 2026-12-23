#!/usr/bin/env bash
# H+M+C seed 45 (source epoch 4) -> Dmel 10 kb, old recipe, stopped after epoch 11.
# Evaluates the best-val-AP epoch (8) and the top-2 / top-3 val-AP averages on chrX+:
# vector scaling on 3L val, UniAnn 08eaf15 + strict gffcompare, FP32 scoring.
set -euo pipefail
cd /home/bchen103/cnn-mamba
export CNN_MAMBA_PYTHON=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
export PROCESSED_ROOT=data/processed/coleoptera_eviann_w10_perisoform_v1 CELL=w10 EVAL_BATCH=8
export PRECISION=fp32 EVAL_CHROMS=chrX UNIANN_JOBS=3
export OUTPUT_TAG=hmc_old_recipe_dmel_seed45_avg_v1
export JOBS_TSV=results/hmc_old_recipe_dmel_seed45_avg_v1/jobs.tsv
bash scripts/run_gap_selection_eval.sh
