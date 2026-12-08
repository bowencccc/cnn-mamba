#!/usr/bin/env bash
# Human chr1-included four-state model on per-isoform Rodentia-EviAnn windows
# (cnn_mamba.prepare_human_per_isoform). By default every isoform window is
# trained each epoch (+32% windows vs union); ISOFORM_SAMPLING=1 instead draws
# one label version per window position each epoch (train.py
# --isoform-sampling), so an epoch has the same number of windows as union.
# All other settings match
# scripts/run_human_rodentia_eviann_chr1train.sh as run for
# human_rodentia_joint_frame_beta010_es5_bf16_homelab (bf16, dropout 0.1,
# 30 epochs max, cosine over 5 epochs, early stopping on validation mean AP
# with patience 3); validation windows are the union ones (hard-linked).

set -euo pipefail

repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-python}"
data_root="$repo_dir/data/processed/human_rodentia_joint_frame_w10_perisoform_chr1held"
if [[ "${ISOFORM_SAMPLING:-0}" == 1 ]]; then
    default_tag=human_rodentia_joint_frame_beta010_es5_bf16_perisoform_sample_v1
    sampling=(--isoform-sampling)
else
    default_tag=human_rodentia_joint_frame_beta010_es5_bf16_perisoform_all_v1
    sampling=()
fi
tag="${CNN_MAMBA_TAG:-$default_tag}"
log_dir="$repo_dir/results/$tag"

export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo_dir"
mkdir -p "$log_dir"
# Start once: a queue may call this script after a manual launch.
if [[ -e "$log_dir/started" && -z "${CNN_MAMBA_FORCE_RESTART:-}" ]]; then
    echo "$tag already started ($(cat "$log_dir/started")); set CNN_MAMBA_FORCE_RESTART=1 to rerun" >&2
    exit 0
fi
date -Is > "$log_dir/started"
exec > >(tee -a "$log_dir/launcher.log") 2>&1
[[ -s "$data_root/split_manifest.json" ]] || { echo "missing $data_root (run prepare_human_per_isoform)" >&2; exit 1; }

"$python_bin" scripts/run_human.py \
    --regime chr1train \
    --stages train,score,auprc \
    --experiment-tag "$tag" \
    --data-root "$data_root" \
    --epochs 30 \
    --scheduler-epochs 5 \
    --workers "${CNN_MAMBA_WORKERS:-4}" \
    --frame-dilation 3 \
    --joint-frame-aux-weight 0.1 \
    --joint-noncoding-weight 0.1 \
    --early-stopping-patience 3 \
    --early-stopping-min-delta 0.0001 \
    --record-gradient-norms \
    "${sampling[@]}"

echo "[$(date -Is)] Human Rodentia-EviAnn per-isoform chr1-included experiment complete"
