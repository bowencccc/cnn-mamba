#!/usr/bin/env bash
# Wait for the seed 42 / 43 evaluations, then average predictions of H+M+C seeds 42/43/45/46
# (+ Human annotation (old)) on chrX+. Best epoch and top-3 weight-average members.
set -uo pipefail
cd /home/bchen103/cnn-mamba
while pgrep -f "results/hmc_seed4[23]_ep00[37]_dmel_w10_avg_v1/run_eval.sh" > /dev/null; do sleep 30; done
export CNN_MAMBA_PYTHON=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
export OUTPUT_TAG=dmel_w10_old_recipe_seed_ensembles_v1
export ENSEMBLES_TSV=results/dmel_w10_old_recipe_seed_ensembles_v1/ensembles.tsv
export UNIANN_ROOT=$HOME/UniAnn-latest UNIANN_JOBS=4 METHOD=prob
bash scripts/run_prediction_ensembles.sh
