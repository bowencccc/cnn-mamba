#!/usr/bin/env bash
# Stage 1: five matched Human Rodentia-EviAnn models at peak LR 1e-4.

set -euo pipefail

repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-/home/bowencccc/miniconda3/envs/mamba3_env/bin/python}"
data_root="$repo_dir/data/processed/human_rodentia_joint_frame_w10_refseq_chr1held"
experiment="human_rodentia_five_seed_lr1e4_v1"
seeds="${SEEDS:-42 43 44 45 46}"

export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo_dir"
mkdir -p "$repo_dir/results/$experiment"

for seed in $seeds; do
    tag="$experiment/seed$seed"
    run_dir="$repo_dir/runs/human/$tag/chr1train"
    echo "[$(date -Is)] Human seed $seed"
    "$python_bin" scripts/run_human.py \
        --regime chr1train --stages train,score,auprc \
        --experiment-tag "$tag" --data-root "$data_root" \
        --seed "$seed" --lr 0.0001 --weight-decay 0.0001 \
        --epochs 30 --scheduler-epochs 5 \
        --micro-batch 4 --grad-accum 2 --score-batch 8 \
        --workers "${CNN_MAMBA_WORKERS:-4}" \
        --frame-dilation 3 --joint-frame-aux-weight 0.1 \
        --joint-noncoding-weight 0.1 --dropout 0.1 \
        --early-stopping-patience 3 --early-stopping-min-delta 0.0001 \
        --record-gradient-norms
    test -s "$run_dir/best_model.pt"
done

echo "[$(date -Is)] Human five-seed stage complete"
