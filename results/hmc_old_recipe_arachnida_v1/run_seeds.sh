#!/usr/bin/env bash
# H+M+C source seeds 43/45/46 (best epochs 7/4/3) -> Dmel 10 kb per-isoform windows built from
# Dmel_eviann3_arachnida.gff (EviAnn arachnida annotation), OLD recipe identical to
# results/hmc_old_recipe_dmel_v1/run_seeds.sh; only the data root changed.
# Code: detached worktree at 4bc8bbb58bd5e031f3400e124a4ac418f8fa7e6c (old equal-microbatch accumulation).
# Dmel training seed 42 for all; no early stopping; 15-epoch cosine; warmup 1 step.
# run_seeds.sh SEED:EPOCH ... runs the given specs (one process per call; start 3 in parallel).
set -euo pipefail
RUN_REPO=/home/bchen103/hmc_old_recipe_dmel_v1/repo
DATA_ROOT=/home/bchen103/cnn-mamba/data/processed/arachnida_eviann_w10_perisoform_v1/w10
BASE=/zfs/bchen103/hmc_old_recipe_arachnida_v1
MODEL_DIR=$BASE/models
OUTPUT_ROOT=$BASE/runs
LOG_DIR=/home/bchen103/cnn-mamba/results/hmc_old_recipe_arachnida_v1
PYTHON_BIN=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
test "$(git -C "$RUN_REPO" rev-parse HEAD)" = 4bc8bbb58bd5e031f3400e124a4ac418f8fa7e6c
cd "$MODEL_DIR" && printf '%s  %s\n' \
  1d40a654c82a3a941824d32f1abec6df5d587814089866ce1c396563c615d535 human_mouse_chicken_refseq_splicehuman_seed43_chr1held_epoch007_inference.pt \
  3fdde0dda9fc4820f69a3f792ecc2aca9219bb5d7a3b7682b76b24bca1429fa8 human_mouse_chicken_refseq_splicehuman_seed45_chr1held_epoch004_inference.pt \
  d304f34db42a1b04d4212a18f2c557038a6dc33d9cc6a49799b1d5a13f171cd2 human_mouse_chicken_refseq_splicehuman_seed46_chr1held_epoch003_inference.pt \
  | sha256sum -c -
export PYTHONPATH="$RUN_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUN_REPO"
for spec in "$@"; do
  IFS=: read -r SOURCE_SEED SOURCE_EPOCH <<< "$spec"
  INIT_CKPT="$MODEL_DIR/human_mouse_chicken_refseq_splicehuman_seed${SOURCE_SEED}_chr1held_epoch${SOURCE_EPOCH}_inference.pt"
  OUTPUT_DIR="$OUTPUT_ROOT/hmc_seed${SOURCE_SEED}_ep${SOURCE_EPOCH}/dmelseed42/chrxtrain/w10"
  test ! -e "$OUTPUT_DIR/last_model.pt"
  mkdir -p "$OUTPUT_DIR"
  echo "[$(date -Is)] start seed $SOURCE_SEED epoch $SOURCE_EPOCH" >> "$LOG_DIR/queue.log"
  "$PYTHON_BIN" -m cnn_mamba.train \
    --data-root "$DATA_ROOT" --mode baseline --architecture cnn_mamba --cnn-kernel-size 7 \
    --epochs 15 --batch-size 4 --grad-accum 2 --window-size 10000 --stride 5000 --workers 4 --seed 42 \
    --output-dir "$OUTPUT_DIR" --reference-name FlyBase --test-name chrX --splice-loss-weight 0.25 \
    --frame-dilation 3 --phase-aux-weight 0 --cds-aux-weight 0 --cds-boundary-radius 0 --cds-far-loss-weight 0.1 \
    --joint-frame-aux-weight 0.1 --joint-noncoding-weight 0.1 --candidate-negative-weight 1 \
    --backbone-lr-multiplier 1 --freeze-pretrained-layers 0 --freeze-pretrained-epochs 0 --weight-decay 0.0001 \
    --lr 0.0003 --warmup-epoch-fraction 0 --scheduler-epochs 15 \
    --early-stopping-patience 0 --early-stopping-min-delta 0 --include-test-in-train \
    --amp --amp-dtype bf16 --dropout 0 --gradient-checkpointing --init-checkpoint "$INIT_CKPT" \
    > "$LOG_DIR/train_seed${SOURCE_SEED}.log" 2>&1
  echo "[$(date -Is)] done seed $SOURCE_SEED" >> "$LOG_DIR/queue.log"
done
