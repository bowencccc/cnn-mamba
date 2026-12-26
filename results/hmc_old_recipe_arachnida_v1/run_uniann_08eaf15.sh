#!/usr/bin/env bash
# Arachnida-annotation evaluations re-run with the OLD UniAnn (08eaf15, restored at ~/UniAnn-08eaf15) so they are
# directly comparable with the earlier Coleoptera-annotation numbers. Only the UniAnn step runs (scores/frame TSVs reused);
# output: work/uniann/<tag>/<sub>/chrX/vector_uniann_builtin_header (no suffix = 08eaf15 convention).
set -uo pipefail
export CNN_MAMBA_PYTHON=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
export PROCESSED_ROOT=data/processed/arachnida_eviann_w10_perisoform_v1 CELL=w10 EVAL_BATCH=8
export PRECISION=fp32 EVAL_CHROMS=chrX UNIANN_JOBS=3 UNIANN_ROOT=$HOME/UniAnn-08eaf15
export EVIANN_CHRX_GFF=data/processed/arachnida_eviann_v1/chrX_plus_EviAnn_CDS.gff
export UNIANN_WORK_SUFFIX=""   # legacy un-suffixed dirs = 08eaf15
for tag in arachnida_humanold_ep010_w10_avg_v1 arachnida_hmc_seed46_ep003_w10_avg_v1 arachnida_hmc_seed46_ep003_lr5e4_w10_avg_v1; do
  OUTPUT_TAG=$tag JOBS_TSV=/home/bchen103/cnn-mamba/results/$tag/jobs.tsv bash /home/bchen103/cnn-mamba/scripts/run_gap_selection_eval.sh
done
echo OLD_UNIANN_DONE
