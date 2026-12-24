#!/usr/bin/env bash
# hmc_seed43_ep007_dmel_w10_avg_v1: best-val-AP epoch, top-2 and top-3 val-AP averages on chrX+.
set -euo pipefail
cd /home/bchen103/cnn-mamba
export CNN_MAMBA_PYTHON=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
export PROCESSED_ROOT=data/processed/coleoptera_eviann_w10_perisoform_v1 CELL=w10 EVAL_BATCH=8
export PRECISION=fp32 EVAL_CHROMS=chrX UNIANN_JOBS=3
export OUTPUT_TAG=hmc_seed43_ep007_dmel_w10_avg_v1
export JOBS_TSV=results/hmc_seed43_ep007_dmel_w10_avg_v1/jobs.tsv
bash scripts/run_gap_selection_eval.sh
