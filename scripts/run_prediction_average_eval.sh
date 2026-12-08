#!/usr/bin/env bash
# Prediction (output) averaging vs weight averaging on chrX+, per-isoform windows.
#
# b = best epoch by 3L validation mean AP (results/<sweep>/per_seed.tsv).
# Ensembles (site probabilities and vector-scaled joint-frame probabilities
# averaged per position; cnn_mamba.average_predictions):
#   <lr>/seed<S>/epoch_pm1    outputs of epochs b-1, b, b+1 of one seed
#   <lr>/seeds_single         outputs of the 5 seeds at their epoch b
#   <lr>/seeds_weight_pm1     outputs of the 5 seeds' b-1..b+1 weight averages
#   <lr>/seeds_epoch_pm1      outputs of all 15 (seed, epoch in b-1..b+1)
# Then candidate AUPRC, UniAnn score/frame export (header kept), UniAnn +
# strict gffcompare + Gap-locus metrics.
#
# Per-epoch chrX outputs: lr 3e-4 from coleoptera_w1_gap_selection_perisoform_v1
# (epochs 3-10); lr 1e-4 epochs b-1..b+1 are scored first here with
# scripts/run_gap_selection_eval.sh (vector scaling on 3L, chrX only).
#
# env: CNN_MAMBA_PYTHON, UNIANN_ROOT, UNIANN_JOBS, OUTPUT_TAG, LRS (default "3e-4 1e-4")

set -euo pipefail

repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-python}"
uniann_root="${UNIANN_ROOT:-$HOME/UniAnn-latest}"
uniann_jobs="${UNIANN_JOBS:-6}"
out_tag="${OUTPUT_TAG:-coleoptera_w1_prediction_average_perisoform_v1}"
seeds="42 43 44 45 46"
fasta="$repo_dir/data/raw/dmel_genome.fa"
reference=data/raw/dmel_chrX_plus_CDS_reference.gtf
eviann=data/processed/coleoptera_eviann_v1/chrX_plus_EviAnn_CDS.gff
weight_tag=coleoptera_w1_checkpoint_average_perisoform_v1

export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo_dir"
log() { echo "[$(date -Is)] $*"; }
uniann_commit="$(git -C "$uniann_root" rev-parse HEAD)"
mkdir -p "results/$out_tag"

lrs="${LRS:-3e-4 1e-4}"
declare -A SWEEP=([3e-4]=coleoptera_w1_seed_sweep_fixed15_perisoform_v1
                  [1e-4]=coleoptera_w1_seed_sweep_fixed15_perisoform_lr1e4_v1
                  [1.5e-4]=coleoptera_w1_seed_sweep_fixed15_perisoform_lr1p5e4_v1)
declare -A EPOCH_TAG=([3e-4]=coleoptera_w1_gap_selection_perisoform_v1
                      [1e-4]=coleoptera_w1_gap_selection_perisoform_lr1e4_v1
                      [1.5e-4]=coleoptera_w1_gap_selection_perisoform_lr1p5e4_v1)

best_epoch() {  # sweep seed
    awk -F'\t' -v s="$2" 'NR == 1 {for (i = 1; i <= NF; i++) if ($i == "best_epoch") c = i}
                          NR > 1 && $1 == s {print $c}' "results/$1/per_seed.tsv"
}

# 1. per-epoch chrX outputs b-1..b+1 for every lr except 3e-4 (which has epochs
#    3-10 from the gap-selection experiment); finished epochs are skipped
for lr in $lrs; do
    [[ "$lr" == 3e-4 ]] && continue
    jobs_lr="results/$out_tag/lr${lr}_epoch_jobs.tsv"
    : > "$jobs_lr"
    for seed in $seeds; do
        b="$(best_epoch "${SWEEP[$lr]}" "$seed")"
        for ((e = b - 1; e <= b + 1; e++)); do
            ep="$(printf '%03d' "$e")"
            printf 'seed%s/epoch%s\truns/%s/seed%s/chrxtrain/w1/epoch_checkpoints/epoch_%s.pt\n' \
                "$seed" "$ep" "${SWEEP[$lr]}" "$seed" "$ep" >> "$jobs_lr"
        done
    done
    log "scoring lr $lr epochs b-1..b+1"
    JOBS_TSV="$jobs_lr" EVAL_CHROMS=chrX OUTPUT_TAG="${EPOCH_TAG[$lr]}" \
        SOURCE_SWEEP="${SWEEP[$lr]}" CNN_MAMBA_PYTHON="$python_bin" UNIANN_JOBS="$uniann_jobs" \
        bash scripts/run_gap_selection_eval.sh
done

# 2. ensemble definitions: "subtag<TAB>prefix prefix ..." where a prefix P means
#    artifacts/scores/P/chrX and artifacts/joint_frame_predictions/P/chrX_plus_vector_scaled
ens="results/$out_tag/ensembles.tsv"
: > "$ens"
for lr in $lrs; do
    sweep="${SWEEP[$lr]}"; etag="${EPOCH_TAG[$lr]}"
    singles=(); weights=(); all=()
    for seed in $seeds; do
        b="$(best_epoch "$sweep" "$seed")"
        members=()
        for ((e = b - 1; e <= b + 1; e++)); do members+=("$etag/seed$seed/epoch$(printf '%03d' "$e")"); done
        printf '%s/seed%s/epoch_pm1\t%s\n' "$lr" "$seed" "${members[*]}" >> "$ens"
        singles+=("$etag/seed$seed/epoch$(printf '%03d' "$b")")
        weights+=("$weight_tag/$sweep/seed$seed/pm1")
        all+=("${members[@]}")
    done
    printf '%s/seeds_single\t%s\n' "$lr" "${singles[*]}" >> "$ens"
    printf '%s/seeds_weight_pm1\t%s\n' "$lr" "${weights[*]}" >> "$ens"
    printf '%s/seeds_epoch_pm1\t%s\n' "$lr" "${all[*]}" >> "$ens"
done
log "$(wc -l < "$ens") ensembles listed in $ens"

throttle() { while (( $(jobs -rp | wc -l) >= uniann_jobs )); do wait -n || true; done; }

while IFS=$'\t' read -r -u 3 subtag members; do
    [[ -n "$subtag" ]] || continue
    tag="$out_tag/$subtag"
    result_dir="results/$tag"
    score_dir="artifacts/scores/$tag/chrX"
    prediction_dir="artifacts/joint_frame_predictions/$tag/chrX_plus_vector_scaled"
    coding_tsv="$prediction_dir/chrX_plus_joint_frame_probabilities_vector.tsv"
    work_dir="work/uniann/$tag/chrX/vector_uniann_builtin_header"
    mkdir -p "$result_dir"
    [[ -s "$work_dir/gap_locus_metrics.tsv" ]] && continue
    score_in=(); frame_in=()
    for m in $members; do
        score_in+=("artifacts/scores/$m/chrX")
        frame_in+=("artifacts/joint_frame_predictions/$m/chrX_plus_vector_scaled")
    done
    echo "$members" | tr ' ' '\n' > "$result_dir/members.txt"
    if [[ ! -s "$score_dir/chrX_plus_scores.tsv" ]]; then
        log "$subtag: averaging ${#score_in[@]} predictions"
        "$python_bin" -m cnn_mamba.average_predictions --score-dirs "${score_in[@]}" \
            --frame-dirs "${frame_in[@]}" --output-score-dir "$score_dir" \
            --output-frame-dir "$prediction_dir" > "$result_dir/average.log" 2>&1
        "$python_bin" -m cnn_mamba.evaluate_candidates --score-dir "$score_dir" \
            --reference-gtf data/raw/dmel_reference.gtf --fasta "$fasta" --chrom NC_004354.4 \
            --output "$score_dir/candidate_auprc.tsv" >> "$result_dir/average.log" 2>&1
        "$python_bin" -m cnn_mamba.export_uniann_scores --score-dir "$score_dir" \
            --output "$score_dir/chrX_plus_scores.tsv" --chrom X \
            --fasta "$fasta" --accession NC_004354.4 >> "$result_dir/average.log" 2>&1
    fi
    # Keep the TSV header (docs/UNIANN_FRAME_TSV_CONTRACT.md). Never strip it.
    if [[ ! -s "$coding_tsv.complete.json" ]]; then
        "$python_bin" -m cnn_mamba.export_joint_frame_tsv \
            --probabilities "$prediction_dir/joint_frame_probabilities.npy" \
            --argmax "$prediction_dir/joint_frame_argmax.npy" \
            --output "$coding_tsv" --chrom chrX --strand + >> "$result_dir/average.log" 2>&1
    fi
    throttle
    log "$subtag: UniAnn (background)"
    (
        "$python_bin" -m cnn_mamba.uniann_evaluate --uniann-root "$uniann_root" \
            --fasta data/raw/dmel_chrX.fa --coding-frame "$coding_tsv" --require-cnn-mamba-tsv-header \
            --scores "$score_dir/chrX_plus_scores.tsv" --reference-gtf "$reference" \
            --eviann-gff "$eviann" --output-dir "$work_dir" > "$result_dir/uniann.log" 2>&1 \
            && echo "$uniann_commit" > "$work_dir/uniann_commit.txt" \
            && log "$subtag: UniAnn done" \
            || log "$subtag: UniAnn FAILED (see $result_dir/uniann.log)"
    ) &
done 3< "$ens"
wait
log "prediction averaging evaluation complete"
