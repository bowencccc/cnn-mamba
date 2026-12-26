#!/usr/bin/env bash
# H+M+C seed 46 (epoch 3) init, LR 5e-4 -> Dmel 10 kb per-isoform windows from Dmel_eviann3_arachnida.gff.
# Same OLD recipe as run_seeds.sh (lr 3e-4, 15-epoch cosine, warmup 1 step, dropout 0, bf16, batch 4x2,
# --include-test-in-train) but WITH early stopping (patience 3 on validation mean AP, min-delta 0).
# Init: seed 46 epoch-3 inference checkpoint (same as run_seeds.sh 46:003). Only change vs that run: --lr 0.0005, early stopping patience 3.
# Code: detached worktree at 4bc8bbb58bd5e031f3400e124a4ac418f8fa7e6c. Dmel training seed 42.
set -euo pipefail
RUN_REPO=/home/bchen103/hmc_old_recipe_dmel_v1/repo
DATA_ROOT=/home/bchen103/cnn-mamba/data/processed/arachnida_eviann_w10_perisoform_v1/w10
BASE=/zfs/bchen103/hmc_old_recipe_arachnida_v1
OUTPUT_ROOT=$BASE/runs
LOG_DIR=/home/bchen103/cnn-mamba/results/hmc_old_recipe_arachnida_v1
PYTHON_BIN=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
INIT_CKPT=$BASE/models/human_mouse_chicken_refseq_splicehuman_seed46_chr1held_epoch003_inference.pt
test "$(git -C "$RUN_REPO" rev-parse HEAD)" = 4bc8bbb58bd5e031f3400e124a4ac418f8fa7e6c
export PYTHONPATH="$RUN_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUN_REPO"
OUTPUT_DIR="$OUTPUT_ROOT/hmc_seed46_ep003_lr5e4/dmelseed42/chrxtrain/w10"
test ! -e "$OUTPUT_DIR/last_model.pt"
mkdir -p "$OUTPUT_DIR"
echo "[$(date -Is)] start seed46 lr5e-4 epoch 003 (early stopping patience 3); init sha256 $(sha256sum "$INIT_CKPT" | cut -d' ' -f1)" >> "$LOG_DIR/queue.log"
"$PYTHON_BIN" -m cnn_mamba.train \
  --data-root "$DATA_ROOT" --mode baseline --architecture cnn_mamba --cnn-kernel-size 7 \
  --epochs 15 --batch-size 4 --grad-accum 2 --window-size 10000 --stride 5000 --workers 4 --seed 42 \
  --output-dir "$OUTPUT_DIR" --reference-name FlyBase --test-name chrX --splice-loss-weight 0.25 \
  --frame-dilation 3 --phase-aux-weight 0 --cds-aux-weight 0 --cds-boundary-radius 0 --cds-far-loss-weight 0.1 \
  --joint-frame-aux-weight 0.1 --joint-noncoding-weight 0.1 --candidate-negative-weight 1 \
  --backbone-lr-multiplier 1 --freeze-pretrained-layers 0 --freeze-pretrained-epochs 0 --weight-decay 0.0001 \
  --lr 0.0005 --warmup-epoch-fraction 0 --scheduler-epochs 15 \
  --early-stopping-patience 3 --early-stopping-min-delta 0 --include-test-in-train \
  --amp --amp-dtype bf16 --dropout 0 --gradient-checkpointing --init-checkpoint "$INIT_CKPT" \
  > "$LOG_DIR/train_seed46_lr5e4.log" 2>&1
echo "[$(date -Is)] done seed46 lr5e-4" >> "$LOG_DIR/queue.log"
