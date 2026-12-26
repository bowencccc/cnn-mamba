#!/usr/bin/env bash
# Re-run ONLY the UniAnn step (UniAnn 6ee7c92, upstream main of 2026-12-08) for the finished Dmel w10 old-recipe
# evaluations (Coleoptera EviAnn annotation) that were originally scored with UniAnn 08eaf15. Site scores, frame TSVs and
# vector scaling are reused; results go to work/uniann/<tag>/<sub>/chrX/vector_uniann_builtin_header_6ee7c92.
set -uo pipefail
cd /home/bchen103/cnn-mamba
export CNN_MAMBA_PYTHON=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
export PROCESSED_ROOT=data/processed/coleoptera_eviann_w10_perisoform_v1 CELL=w10 EVAL_BATCH=8
export PRECISION=fp32 EVAL_CHROMS=chrX UNIANN_JOBS=3 UNIANN_ROOT=$HOME/UniAnn-latest UNIANN_WORK_SUFFIX=_6ee7c92
for tag in humanonly_epoch10_dmel_w10_avg_v1 hmc_seed46_ep003_dmel_w10_avg_v1 hmc_seed42_ep003_dmel_w10_avg_v1 \
           hmc_seed43_ep007_dmel_w10_avg_v1 hmc_old_recipe_dmel_seed45_avg_v1; do
  OUTPUT_TAG=$tag JOBS_TSV=results/$tag/jobs.tsv bash scripts/run_gap_selection_eval.sh
done
OUTPUT_TAG=dmel_w10_old_recipe_seed_ensembles_v1 ENSEMBLES_TSV=results/dmel_w10_old_recipe_seed_ensembles_v1/ensembles.tsv \
  UNIANN_JOBS=4 METHOD=prob bash scripts/run_prediction_ensembles.sh
echo RERUN_DONE
