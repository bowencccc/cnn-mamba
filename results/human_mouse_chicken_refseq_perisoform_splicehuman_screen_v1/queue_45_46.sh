#!/usr/bin/env bash
# Wait for seed 43's running training (run_human.py PID 2976535) to finish, then:
# evaluate seed 43 and continue seeds 45 and 46 with step snapshots (seed 44 runs on cybertron).
cd /home/bchen103/cnn-mamba
echo "[$(date -Is)] waiting for seed 43 training (PID 2976535)"
while kill -0 2976535 2>/dev/null; do sleep 60; done
echo "[$(date -Is)] seed 43 training finished; starting queue for seeds 43 (eval only), 45, 46"
SEEDS="43 45 46" SNAPSHOT_EVERY_STEPS=6000 SNAPSHOT_START_EPOCH=3 \
  CNN_MAMBA_PYTHON=/home/bchen103/miniforge3/envs/cnn_mamba_k7/bin/python \
  bash scripts/run_human_mouse_chicken_splice_human_continue_seeds.sh
echo "[$(date -Is)] queue exit $?"
