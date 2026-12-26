#!/usr/bin/env bash
# Post-hoc Gap-locus evaluation of saved epoch checkpoints on a held-out
# validation chromosome (3L, plus strand) and on the deployment chromosome
# (chrX, plus strand). No retraining. Answers: does selecting the epoch by
# 3L Gap F1 pick a better chrX checkpoint than selecting by 3L mean AP?
#
# Per (seed, epoch): vector scaling fitted on the 3L validation windows (as in
# the seed sweep), then for each chromosome: site scores + candidate AUPRC +
# UniAnn score export, joint-frame scoring, frame TSV (header kept), then
# UniAnn + strict gffcompare (+ gap_locus_metrics.tsv) in the background.
#
# 3L inputs: data/processed/dmel_3l_plus_eval_v1 (RefSeq CDS reference built
# like scripts/make_dmel_chrx_uniann_reference.sh, EviAnn CDS via
# scripts/filter_eviann_cds.py, NT_037436.4 FASTA).
#
# env: CNN_MAMBA_PYTHON, SOURCE_SWEEP (runs/<sweep> with epoch_checkpoints),
#      OUTPUT_TAG, SEEDS, EPOCHS, UNIANN_ROOT (already built; not refreshed here),
#      PROCESSED_ROOT (training windows; val split used for vector scaling),
#      UNIANN_JOBS (max concurrent UniAnn runs, default 6),
#      UNIANN_WORK_SUFFIX (appended to the UniAnn work dir name; default _<first 7 chars of the
#      UniAnn commit>, so each UniAnn build gets its own dir and re-runs only UniAnn, reusing
#      scores/frame TSVs; set it to the empty string for the legacy un-suffixed 08eaf15 dirs),
#      JOBS_TSV (optional: "subtag<TAB>checkpoint" lines evaluated instead of
#      SEEDS x EPOCHS; outputs under OUTPUT_TAG/subtag),
#      EVAL_CHROMS (default "chrX chr3L"),
#      CELL (default w1; w10 for 10 kb windows), EVAL_BATCH (default 64; use 8 for w10),
#      EVIANN_CHRX_GFF (chrX plus-strand EviAnn CDS for the EviAnn+UniAnn merge; default the
#      Coleoptera file, e.g. data/processed/arachnida_eviann_v1/chrX_plus_EviAnn_CDS.gff),
#      PRECISION (default fp32 = the pre-PR #6 scoring; bf16 is the scoring default of
#      score_chromosome / score_joint_frame_chromosome on main)

set -euo pipefail

repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-python}"
uniann_root="${UNIANN_ROOT:-$HOME/UniAnn-latest}"
source_sweep="${SOURCE_SWEEP:-coleoptera_w1_seed_sweep_fixed15_perisoform_v1}"
out_tag="${OUTPUT_TAG:-coleoptera_w1_gap_selection_perisoform_v1}"
seeds="${SEEDS:-42 43 44 45 46}"
epochs="${EPOCHS:-3 4 5 6 7 8 9 10}"
uniann_jobs="${UNIANN_JOBS:-6}"
eval_chroms="${EVAL_CHROMS:-chrX chr3L}"
data_root="$repo_dir/${PROCESSED_ROOT:-data/processed/coleoptera_eviann_w1_perisoform_v1}/${CELL:-w1}"
fasta="$repo_dir/data/raw/dmel_genome.fa"
eval3l="$repo_dir/data/processed/dmel_3l_plus_eval_v1"
batch_size="${EVAL_BATCH:-64}"
precision="${PRECISION:-fp32}"

export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo_dir"

log() { echo "[$(date -Is)] $*"; }
uniann_commit="$(git -C "$uniann_root" rev-parse HEAD)"
uniann_suffix="${UNIANN_WORK_SUFFIX-_${uniann_commit:0:7}}"  # per-UniAnn-build work dir and log names

# name accession display_chrom uniann_chrom fasta reference eviann
chromosomes=(
    "chrX NC_004354.4 chrX X data/raw/dmel_chrX.fa data/raw/dmel_chrX_plus_CDS_reference.gtf ${EVIANN_CHRX_GFF:-data/processed/coleoptera_eviann_v1/chrX_plus_EviAnn_CDS.gff}"
    "chr3L NT_037436.4 chr3L 3L $eval3l/dmel_3L.fa $eval3l/dmel_3L_plus_CDS_reference.gtf $eval3l/3L_plus_EviAnn_CDS.gff"
)

throttle() { while (( $(jobs -rp | wc -l) >= uniann_jobs )); do wait -n || true; done; }

if [[ -n "${JOBS_TSV:-}" ]]; then
    jobs_list="$(cat "$JOBS_TSV")"
else
    jobs_list="$(for seed in $seeds; do for epoch in $epochs; do
        ep="$(printf '%03d' "$epoch")"
        printf 'seed%s/epoch%s\truns/%s/seed%s/chrxtrain/w1/epoch_checkpoints/epoch_%s.pt\n' \
            "$seed" "$ep" "$source_sweep" "$seed" "$ep"
    done; done)"
fi

while IFS=$'\t' read -r -u 3 subtag checkpoint; do
        [[ -n "$subtag" ]] || continue
        [[ -s "$checkpoint" ]] || { log "missing $checkpoint"; exit 1; }
        tag="$out_tag/$subtag"
        result_dir="results/$tag"
        calibration_dir="artifacts/joint_frame_predictions/$tag/calibration"  # ZFS; samples are ~15 MB
        vector_dir="$result_dir/vector_scaling"
        mkdir -p "$result_dir"

        if [[ ! -s "$vector_dir/vector_scaling.json" ]]; then
            log "$subtag: vector scaling (3L validation windows)"
            "$python_bin" -m cnn_mamba.calibrate_joint_frame \
                --checkpoint "$checkpoint" --data-root "$data_root" --split val \
                --output-dir "$calibration_dir" --batch-size "$batch_size" --workers 4 \
                --samples-per-window 32 --seed 42 --bins 20 --save-sample > "$result_dir/calibrate.log" 2>&1
            "$python_bin" -m cnn_mamba.fit_vector_scaling \
                --sample "$calibration_dir/calibration_sample.npz" \
                --metadata-json "$calibration_dir/temperature.json" \
                --output-dir "$vector_dir" --regularization 0.0001 > "$result_dir/vector.log" 2>&1
        fi

        for spec in "${chromosomes[@]}"; do
            read -r name acc display uchrom cfasta reference eviann <<< "$spec"
            [[ " $eval_chroms " == *" $name "* ]] || continue
            score_dir="artifacts/scores/$tag/$name"
            prediction_dir="artifacts/joint_frame_predictions/$tag/${name}_plus_vector_scaled"
            coding_tsv="$prediction_dir/${name}_plus_joint_frame_probabilities_vector.tsv"
            work_dir="work/uniann/$tag/$name/vector_uniann_builtin_header${uniann_suffix}"
            [[ -s "$work_dir/gap_locus_metrics.tsv" ]] && continue

            if [[ ! -s "$score_dir/${name}_plus_scores.tsv" ]]; then
                log "$subtag $name: site scores"
                "$python_bin" -m cnn_mamba.score_chromosome --checkpoint "$checkpoint" \
                    --output-dir "$score_dir" --fasta "$fasta" --chrom "$acc" \
                    --display-chrom "$display" --batch-size "$batch_size" --precision "$precision" > "$result_dir/score_$name.log" 2>&1
                "$python_bin" -m cnn_mamba.evaluate_candidates --score-dir "$score_dir" \
                    --reference-gtf data/raw/dmel_reference.gtf --fasta "$fasta" --chrom "$acc" \
                    --output "$score_dir/candidate_auprc.tsv" >> "$result_dir/score_$name.log" 2>&1
                "$python_bin" -m cnn_mamba.export_uniann_scores --score-dir "$score_dir" \
                    --output "$score_dir/${name}_plus_scores.tsv" --chrom "$uchrom" \
                    --fasta "$fasta" --accession "$acc" >> "$result_dir/score_$name.log" 2>&1
            fi
            if [[ ! -s "$prediction_dir/joint_frame_probabilities.npy" ]]; then
                log "$subtag $name: joint-frame scores"
                "$python_bin" -m cnn_mamba.score_joint_frame_chromosome --checkpoint "$checkpoint" \
                    --fasta "$fasta" --chrom "$acc" --display-chrom "$display" \
                    --output-dir "$prediction_dir" --batch-size "$batch_size" --precision "$precision" \
                    --vector-calibration-json "$vector_dir/vector_scaling.json" > "$result_dir/frame_$name.log" 2>&1
            fi
            # Keep the TSV header: UniAnn counts rows, and the header row supplies the
            # +1 phase offset (docs/UNIANN_FRAME_TSV_CONTRACT.md). Never strip it.
            if [[ ! -s "$coding_tsv.complete.json" ]]; then
                "$python_bin" -m cnn_mamba.export_joint_frame_tsv \
                    --probabilities "$prediction_dir/joint_frame_probabilities.npy" \
                    --argmax "$prediction_dir/joint_frame_argmax.npy" \
                    --output "$coding_tsv" --chrom "$display" --strand + >> "$result_dir/frame_$name.log" 2>&1
            fi

            throttle
            log "$subtag $name: UniAnn (background)"
            (
                "$python_bin" -m cnn_mamba.uniann_evaluate --uniann-root "$uniann_root" \
                    --fasta "$cfasta" --coding-frame "$coding_tsv" --require-cnn-mamba-tsv-header \
                    --scores "$score_dir/${name}_plus_scores.tsv" --reference-gtf "$reference" \
                    --eviann-gff "$eviann" --output-dir "$work_dir" > "$result_dir/uniann_${name}${uniann_suffix}.log" 2>&1 \
                    && echo "$uniann_commit" > "$work_dir/uniann_commit.txt" \
                    && log "$subtag $name: UniAnn done" \
                    || log "$subtag $name: UniAnn FAILED (see $result_dir/uniann_${name}${uniann_suffix}.log)"
            ) &
        done
done 3<<< "$jobs_list"
wait
log "gap selection evaluation complete"
