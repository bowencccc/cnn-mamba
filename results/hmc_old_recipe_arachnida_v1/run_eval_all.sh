#!/usr/bin/env bash
# Arachnida-annotation Dmel runs: best / top-2 / top-3 (validation mean AP) weight averages, chrX+ evaluation with
# UniAnn 6ee7c92 (upstream main of 2026-12-08), EviAnn arachnida chrX CDS as the EviAnn input.
set -euo pipefail
cd /home/bchen103/cnn-mamba
PY=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
R=/zfs/bchen103/hmc_old_recipe_arachnida_v1/runs
L=results/hmc_old_recipe_arachnida_v1
# seed 46 (LR 3e-4) was stopped by a watcher (no results.json): build the per-epoch table from its training log
$PY - <<'P'
import re
rows=[];prev=None
for l in open("/home/bchen103/cnn-mamba/results/hmc_old_recipe_arachnida_v1/train_seed46.log",errors="ignore"):
    m=re.match(r"Epoch (\d+): train loss=\S+; validation loss=([0-9.]+); mean FlyBase AP=([0-9.]+)",l)
    if m: rows.append((int(m[1]),float(m[3]),float(m[2])))
with open("/home/bchen103/cnn-mamba/results/hmc_old_recipe_arachnida_v1/seed46_per_epoch_validation.tsv","w") as f:
    f.write("epoch\tvalidation_mean_AP\tvalidation_loss\n")
    for e,a,v in rows: f.write(f"{e}\t{a}\t{v}\n")
P
declare -A DIR=( [seed46]=hmc_seed46_ep003 [humanold]=humanold_ep010 [seed46_lr5e4]=hmc_seed46_ep003_lr5e4 )
declare -A TAG=( [seed46]=arachnida_hmc_seed46_ep003_w10_avg_v1 [humanold]=arachnida_humanold_ep010_w10_avg_v1 [seed46_lr5e4]=arachnida_hmc_seed46_ep003_lr5e4_w10_avg_v1 )
export CNN_MAMBA_PYTHON=$PY PROCESSED_ROOT=data/processed/arachnida_eviann_w10_perisoform_v1 CELL=w10 EVAL_BATCH=8
export PRECISION=fp32 EVAL_CHROMS=chrX UNIANN_JOBS=3 UNIANN_ROOT=$HOME/UniAnn-latest UNIANN_WORK_SUFFIX=_6ee7c92
export EVIANN_CHRX_GFF=data/processed/arachnida_eviann_v1/chrX_plus_EviAnn_CDS.gff
for k in seed46 humanold seed46_lr5e4; do
  run=$R/${DIR[$k]}/dmelseed42/chrxtrain/w10
  tag=${TAG[$k]}
  if [[ -f $run/results.json ]]; then hist=(--results-json $run/results.json); else hist=(--history-tsv $L/seed46_per_epoch_validation.tsv --checkpoint-pattern "$run/epoch_checkpoints/epoch_{epoch:03d}.pt"); fi
  PYTHONPATH=src $PY scripts/average_topk_checkpoints.py "${hist[@]}" --k 2 3 --by ap --output-dir $run/checkpoint_averages > $L/avg_${k}.log 2>&1
  best=$($PY - "$run" "${hist[@]}" <<'P'
import sys,json,csv
run=sys.argv[1]; a=sys.argv[2:]
if a[0]=="--results-json":
    h={int(x["epoch"]):float(x["mean_AP"]) for x in json.load(open(a[1]))["history"]}
else:
    h={int(r["epoch"]):float(r["validation_mean_AP"]) for r in csv.DictReader(open(a[1]),delimiter="\t")}
print(min(h,key=lambda e:(-h[e],e)))
P
)
  mkdir -p results/$tag
  { printf 'best_ep%02d\t%s/epoch_checkpoints/epoch_%03d.pt\n' $best $run $best
    printf 'ap2\t%s\n' "$(ls $run/checkpoint_averages/ap2_epochs_*.pt)"
    printf 'ap3\t%s\n' "$(ls $run/checkpoint_averages/ap3_epochs_*.pt)"; } > results/$tag/jobs.tsv
  cat results/$tag/jobs.tsv
  OUTPUT_TAG=$tag JOBS_TSV=results/$tag/jobs.tsv bash scripts/run_gap_selection_eval.sh
done
echo ARACHNIDA_EVAL_DONE
