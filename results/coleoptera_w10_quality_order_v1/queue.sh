#!/usr/bin/env bash
# Human-seed-42-init Dmel, 10 kb per-isoform windows, lr 1e-4, no warmup, fixed 15 epochs:
# shuffle (control), hq_first, lq_first, run one after another on seed 42.
# Waits until the Human queue's next training (seed 45) holds its memory and >= 10 GB stay
# free for 10 minutes, so neither job runs out of GPU memory.
set -uo pipefail
cd /home/bchen103/cnn-mamba
log() { echo "[$(date -Is)] $*"; }
human_queue=3479915
stable=0
while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    human_ready=0
    if ! kill -0 "$human_queue" 2>/dev/null; then human_ready=1
    elif pgrep -f "cnn_mamba.train .*seed4[56]/chr1held" > /dev/null; then human_ready=1; fi
    if [[ "$human_ready" == 1 && "$free" -ge 2800 ]]; then stable=$((stable + 1)); else stable=0; fi
    [[ "$stable" -ge 2 ]] && break
    sleep 60
done
log "GPU free ${free} MiB; starting"
export CNN_MAMBA_PYTHON=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
export UNIANN_BRANCH=08eaf1595faf469069b9fd28a42973b84ce1e27e
export SWEEP_CONFIG=configs/droso_coleoptera_w10_perisoform_fixed15_lr1e4_nowarmup.json
export PROCESSED_ROOT=data/processed/coleoptera_eviann_w10_perisoform_v1
export CELL=w10 EVAL_BATCH=8 SEEDS=42 EVAL_CHECKPOINTS="last best"
export INIT_CHECKPOINT=/home/bchen103/cnn-mamba/runs/human/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42/chr1held/best_model.pt
for order in shuffle hq_first lq_first; do
    tag=coleoptera_w10_perisoform_lr1e4_nowarmup_init_hmcsplicehuman_${order/_/}_v1
    log "$order -> $tag"
    if [[ "$order" == shuffle ]]; then q=""; else q="$order"; fi
    QUALITY_ORDER="$q" SWEEP_TAG="$tag" bash scripts/run_coleoptera_w1_seed_sweep.sh \
        > "results/coleoptera_w10_quality_order_v1/${order}.log" 2>&1 \
        && log "$order done" || log "$order FAILED (see ${order}.log)"
done
log "all done"
