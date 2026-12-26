#!/usr/bin/env bash
# Prediction (output) averaging of already-scored chrX+ models, then UniAnn.
# Generic form of the ensemble stage of scripts/run_prediction_average_eval.sh.
#
# ENSEMBLES_TSV lines: "subtag<TAB>prefix prefix ...", where a prefix P means
#   artifacts/scores/P/chrX  and  artifacts/joint_frame_predictions/P/chrX_plus_vector_scaled
# (written by scripts/run_gap_selection_eval.sh as <OUTPUT_TAG>/<checkpoint subtag>).
# Candidate positions must be identical in every member. Site probabilities and
# vector-scaled joint-frame probabilities are averaged per position
# (cnn_mamba.average_predictions; METHOD=prob|logit), then candidate AUPRC, UniAnn
# score/frame export (header kept), UniAnn + strict gffcompare + Gap-locus metrics.
#
# env: EVIANN_CHRX_GFF (chrX plus-strand EviAnn CDS; default Coleoptera), ENSEMBLES_TSV, OUTPUT_TAG, CNN_MAMBA_PYTHON, UNIANN_ROOT, UNIANN_JOBS, METHOD

set -euo pipefail

repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-python}"
uniann_root="${UNIANN_ROOT:-$HOME/UniAnn-latest}"
uniann_jobs="${UNIANN_JOBS:-4}"
method="${METHOD:-prob}"
out_tag="${OUTPUT_TAG:?set OUTPUT_TAG}"
ens="${ENSEMBLES_TSV:?set ENSEMBLES_TSV}"
fasta="$repo_dir/data/raw/dmel_genome.fa"
reference=data/raw/dmel_chrX_plus_CDS_reference.gtf
eviann="${EVIANN_CHRX_GFF:-data/processed/coleoptera_eviann_v1/chrX_plus_EviAnn_CDS.gff}"

export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo_dir"
log() { echo "[$(date -Is)] $*"; }
uniann_commit="$(git -C "$uniann_root" rev-parse HEAD)"
uniann_suffix="${UNIANN_WORK_SUFFIX-_${uniann_commit:0:7}}"
throttle() { while (( $(jobs -rp | wc -l) >= uniann_jobs )); do wait -n || true; done; }

while IFS=$'\t' read -r -u 3 subtag members; do
    [[ -n "$subtag" ]] || continue
    tag="$out_tag/$subtag"
    result_dir="results/$tag"
    score_dir="artifacts/scores/$tag/chrX"
    prediction_dir="artifacts/joint_frame_predictions/$tag/chrX_plus_vector_scaled"
    coding_tsv="$prediction_dir/chrX_plus_joint_frame_probabilities_vector.tsv"
    work_dir="work/uniann/$tag/chrX/vector_uniann_builtin_header${uniann_suffix}"
    mkdir -p "$result_dir"
    [[ -s "$work_dir/gap_locus_metrics.tsv" ]] && continue
    score_in=(); frame_in=()
    for m in $members; do
        [[ -d "artifacts/scores/$m/chrX" ]] || { log "missing artifacts/scores/$m/chrX"; exit 1; }
        score_in+=("artifacts/scores/$m/chrX")
        frame_in+=("artifacts/joint_frame_predictions/$m/chrX_plus_vector_scaled")
    done
    echo "$members" | tr ' ' '\n' > "$result_dir/members.txt"
    if [[ ! -s "$score_dir/chrX_plus_scores.tsv" ]]; then
        log "$subtag: averaging ${#score_in[@]} predictions ($method)"
        "$python_bin" -m cnn_mamba.average_predictions --score-dirs "${score_in[@]}" \
            --frame-dirs "${frame_in[@]}" --output-score-dir "$score_dir" \
            --output-frame-dir "$prediction_dir" --method "$method" > "$result_dir/average.log" 2>&1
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
            --eviann-gff "$eviann" --output-dir "$work_dir" > "$result_dir/uniann${uniann_suffix}.log" 2>&1 \
            && echo "$uniann_commit" > "$work_dir/uniann_commit.txt" \
            && log "$subtag: UniAnn done" \
            || log "$subtag: UniAnn FAILED (see $result_dir/uniann${uniann_suffix}.log)"
    ) &
done 3< "$ens"
wait
log "prediction ensembles complete"
