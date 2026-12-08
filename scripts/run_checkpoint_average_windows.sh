#!/usr/bin/env bash
# Checkpoint-averaging windows centred on the validation-selected epoch.
#
# For each source sweep and seed, b = best epoch by 3L validation mean AP
# (results/<sweep>/per_seed.tsv; chrX is never used for selection). Averages of
# model weights (cnn_mamba.average_checkpoints) over
#   pm1  = b-1 .. b+1        pm2 = b-2 .. b+2        fwd2 = b .. b+2
# are written to runs/<sweep>/seed<S>/chrxtrain/w1/checkpoint_averages/ and
# evaluated on chrX+ with scripts/run_gap_selection_eval.sh (vector scaling on
# 3L, UniAnn, strict gffcompare, Gap-locus metrics). The single best epoch is
# the existing best_model.pt evaluation of each sweep.
#
# env: CNN_MAMBA_PYTHON, SOURCE_SWEEPS, SEEDS, OUTPUT_TAG, UNIANN_JOBS

set -euo pipefail

repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-python}"
sweeps="${SOURCE_SWEEPS:-coleoptera_w1_seed_sweep_fixed15_perisoform_v1 coleoptera_w1_seed_sweep_fixed15_perisoform_lr1e4_v1}"
seeds="${SEEDS:-42 43 44 45 46}"
out_tag="${OUTPUT_TAG:-coleoptera_w1_checkpoint_average_perisoform_v1}"

export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo_dir"
mkdir -p "results/$out_tag"
jobs_tsv="results/$out_tag/jobs.tsv"
: > "$jobs_tsv"

for sweep in $sweeps; do
    for seed in $seeds; do
        best="$(awk -F'\t' -v s="$seed" 'NR == 1 {for (i = 1; i <= NF; i++) if ($i == "best_epoch") c = i}
                                       NR > 1 && $1 == s {print $c}' "results/$sweep/per_seed.tsv")"
        [[ -n "$best" ]] || { echo "no best_epoch for $sweep seed $seed" >&2; exit 1; }
        run_dir="runs/$sweep/seed$seed/chrxtrain/w1"
        mkdir -p "$run_dir/checkpoint_averages"
        for window in pm1 pm2 fwd2; do
            case "$window" in
                pm1) lo=$((best - 1)); hi=$((best + 1)) ;;
                pm2) lo=$((best - 2)); hi=$((best + 2)) ;;
                fwd2) lo=$best; hi=$((best + 2)) ;;
            esac
            (( lo >= 1 && hi <= 15 )) || { echo "window $window out of range for $sweep seed $seed" >&2; exit 1; }
            name="$(printf 'avg_epoch%02d_%02d' "$lo" "$hi")"
            output="$run_dir/checkpoint_averages/$name.pt"
            if [[ ! -s "$output" ]]; then
                checkpoints=()
                for ((e = lo; e <= hi; e++)); do
                    checkpoints+=("$run_dir/epoch_checkpoints/epoch_$(printf '%03d' "$e").pt")
                done
                "$python_bin" -m cnn_mamba.average_checkpoints \
                    --checkpoints "${checkpoints[@]}" --output "$output"
            fi
            printf '%s/seed%s/%s\t%s\n' "$sweep" "$seed" "$window" "$output" >> "$jobs_tsv"
        done
    done
done
echo "[$(date -Is)] $(wc -l < "$jobs_tsv") averaged checkpoints listed in $jobs_tsv"

JOBS_TSV="$jobs_tsv" EVAL_CHROMS=chrX OUTPUT_TAG="$out_tag" CNN_MAMBA_PYTHON="$python_bin" \
    bash scripts/run_gap_selection_eval.sh
