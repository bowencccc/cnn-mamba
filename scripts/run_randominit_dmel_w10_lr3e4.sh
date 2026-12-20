#!/usr/bin/env bash
set -euo pipefail

repo=${CNN_MAMBA_REPO:-/home/bowencccc/cnn_mamba_quality_order}
python_bin=${CNN_MAMBA_PYTHON:-/home/bowencccc/miniconda3/envs/mamba3_env/bin/python}
processed_root=${PROCESSED_ROOT:-data/processed/coleoptera_eviann_w10_perisoform_v1}
tag=coleoptera_w10_perisoform_lr3e4_nowarmup_randominit_shuffle_v1

cd "$repo"
test -s "$repo/$processed_root/w10/split_manifest.json"

export CNN_MAMBA_PYTHON="$python_bin"
export UNIANN_LATEST_ROOT=${UNIANN_LATEST_ROOT:-/home/bowencccc/UniAnn}
export UNIANN_BRANCH=${UNIANN_BRANCH:-08eaf1595faf469069b9fd28a42973b84ce1e27e}
export SWEEP_CONFIG=configs/droso_coleoptera_w10_perisoform_fixed15_lr3e4_nowarmup_randominit.json
export PROCESSED_ROOT="$processed_root"
export CELL=w10
export EVAL_BATCH=8
export SEEDS=42
export EVAL_CHECKPOINTS="best last"
export SWEEP_TAG="$tag"
unset INIT_CHECKPOINT
unset QUALITY_ORDER

bash scripts/run_coleoptera_w1_seed_sweep.sh
