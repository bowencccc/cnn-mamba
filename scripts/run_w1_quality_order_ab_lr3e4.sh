#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH=/home/bowencccc/miniconda3/envs/mamba3_env/bin:$PATH
export PYTHONPATH=src
DATA=/home/bowencccc/cnn_mamba_k7_portable/data/processed/coleoptera_eviann_w1_perisoform_quality_v1/w1
CONFIG=configs/droso_coleoptera_w1_perisoform_fixed15_quality_order.json
EXPERIMENT=w1_quality_order_lr3e4
log() { echo "[$(date -Is)] $*"; }
mkdir -p "results/$EXPERIMENT"
for arm in shuffle hq_first lq_first; do
  for seed in 42 43 44 45 46; do
    tag="$EXPERIMENT/${arm}/seed${seed}"
    run_dir="runs/$tag/chrxtrain/w1"
    if [[ -s "$run_dir/results.json" ]]; then log "$arm seed$seed already trained"; else
      log "$arm seed$seed: training"
      q=(); [[ "$arm" != shuffle ]] && q=(--quality-order "$arm")
      python scripts/run_cell.py --config "$CONFIG" --experiment-tag "$tag" \
        --cell w1 --regime chrxtrain --seed "$seed" --stages train \
        --workers 6 --data-root "$DATA" \
        --frame-dilation 3 --joint-frame-aux-weight 0.1 \
        --joint-noncoding-weight 0.1 --candidate-negative-weight 1.0 \
        "${q[@]}" > "results/$EXPERIMENT/${arm}_seed${seed}.log" 2>&1 \
        || { log "$arm seed$seed TRAINING FAILED"; continue; }
    fi
    log "$arm seed$seed: top-k averages"
    python scripts/average_topk_checkpoints.py \
      --results-json "$run_dir/results.json" \
      --checkpoint-pattern "$run_dir/epoch_checkpoints/epoch_{epoch:03d}.pt" \
      --by ap --k 2 3 4 --output-dir "$run_dir/checkpoint_averages/topk" \
      >> "results/$EXPERIMENT/${arm}_seed${seed}.log" 2>&1 \
      || log "$arm seed$seed AVERAGING FAILED"
  done
done
log ALL_DONE
