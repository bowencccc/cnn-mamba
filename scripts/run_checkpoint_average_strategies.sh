#!/usr/bin/env bash
# Additional weight-averaging strategies on chrX+ (per-isoform, lr 3e-4 / 1.5e-4 / 1e-4,
# seeds 42-46): validation-loss top-2 / top-3, four contiguous epochs (b-1..b+2,
# b-2..b+1) and the even / odd epoch-parity pair in b-3..b+4. Epoch sets come
# from scripts/make_checkpoint_average_strategy_jobs.py (3L validation only).
# Averages are written next to the existing ones in
# runs/<sweep>/seed<S>/chrxtrain/w1/checkpoint_averages/ and evaluated with
# scripts/run_gap_selection_eval.sh (vector scaling on 3L, chrX only, UniAnn
# with the frame TSV header kept, strict gffcompare, Gap-locus metrics).
#
# env: CNN_MAMBA_PYTHON, OUTPUT_TAG, LRS, UNIANN_JOBS, STRATEGIES (optional subset,
#      e.g. "ap2 ap3 ap4 vl4" for the val-mean-AP top-k averages)

set -euo pipefail

repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-python}"
out_tag="${OUTPUT_TAG:-coleoptera_w1_checkpoint_average_strategies_v1}"
lrs="${LRS:-3e-4 1.5e-4 1e-4}"

export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo_dir"
log() { echo "[$(date -Is)] $*"; }

# shellcheck disable=SC2086
"$python_bin" scripts/make_checkpoint_average_strategy_jobs.py --output-tag "$out_tag" --lrs $lrs \
    ${STRATEGIES:+--strategies $STRATEGIES}
strategies="results/$out_tag/strategies.tsv"
jobs_tsv="results/$out_tag/jobs.tsv"

# build the averaged checkpoints listed in jobs.tsv (skip existing)
while IFS=$'\t' read -r -u 3 subtag checkpoint; do
    [[ -s "$checkpoint" ]] && continue
    epochs="$(awk -F'\t' -v c="$checkpoint" 'NR > 1 && $8 == c {print $6; exit}' "$strategies")"
    run_dir="$(dirname "$(dirname "$checkpoint")")"
    sources=()
    for e in ${epochs//,/ }; do sources+=("$run_dir/epoch_checkpoints/epoch_$(printf '%03d' "$e").pt"); done
    log "$subtag: averaging epochs $epochs"
    "$python_bin" -m cnn_mamba.average_checkpoints --checkpoints "${sources[@]}" --output "$checkpoint" > /dev/null
done 3< "$jobs_tsv"
log "$(wc -l < "$jobs_tsv") averaged checkpoints listed in $jobs_tsv"

JOBS_TSV="$jobs_tsv" EVAL_CHROMS=chrX OUTPUT_TAG="$out_tag" CNN_MAMBA_PYTHON="$python_bin" \
    bash scripts/run_gap_selection_eval.sh
log "checkpoint averaging strategies complete"
