#!/usr/bin/env bash
# Human chr1+ UniAnn evaluation of the Rodentia-EviAnn chr1-included models
# (training included chr1, so this is a deployment/fit diagnostic, not held-out).
#
# Per model: vector scaling on its own training data_root val split ->
# site scores on chr1 -> UniAnn score export -> vector-scaled joint-frame
# scores -> frame TSV (header KEPT, docs/UNIANN_FRAME_TSV_CONTRACT.md) ->
# latest UniAnn (refreshed from origin/main) -> strict gffcompare, UniAnn-only
# and Rodentia-EviAnn+UniAnn.
#
# Inputs (data/processed/human_chr1_plus_eval_v1, built 2026-11-28):
#   NC_000001.11.fa                     samtools faidx of GRCh38.p14 NC_000001.11
#   NC_000001.11.p.CDS.uniq.gtf         RefSeq GFF3 CDS, NC_000001.11 plus strand,
#                                       CDS->exon, gffread -M -T (4,645 tx / 1,027 loci)
#   chr1_plus_EviAnn_rodentia_CDS.gff   filter_eviann_cds.py of the Rodentia pseudo-label GFF
#
# env: CNN_MAMBA_PYTHON, UNIANN_LATEST_ROOT (default ~/UniAnn-latest),
#      UNIANN_BRANCH (default origin/main), OUTPUT_TAG, SCORE_BATCH (default 8),
#      JOBS_TSV (optional; replaces the default two Rodentia chr1train jobs)
#      CNN_MAMBA_SCORES_ROOT (scores storage, symlinked into artifacts/scores;
#      default /zfs/bchen103/..., falls back to artifacts/scores when absent)

set -euo pipefail

repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-python}"
uniann_root="${UNIANN_LATEST_ROOT:-$HOME/UniAnn-latest}"
uniann_branch="${UNIANN_BRANCH:-origin/main}"
out_tag="${OUTPUT_TAG:-human_rodentia_uniann_eval_v1}"
batch_size="${SCORE_BATCH:-8}"
fasta="$repo_dir/data/raw/human_grch38.fa"
eval_root="$repo_dir/data/processed/human_chr1_plus_eval_v1"
chr_fasta="$eval_root/NC_000001.11.fa"
reference="$eval_root/NC_000001.11.p.CDS.uniq.gtf"
eviann="$eval_root/chr1_plus_EviAnn_rodentia_CDS.gff"
zfs_scores="${CNN_MAMBA_SCORES_ROOT:-/zfs/bchen103/cnn-mamba/artifacts/scores}"
[[ -d "$(dirname "$zfs_scores")" ]] || zfs_scores="$repo_dir/artifacts/scores"  # other servers: no /zfs
runs="$repo_dir/runs/human"

# subtag  checkpoint  calibration data_root
jobs_list="homelab_epoch005	$runs/human_rodentia_joint_frame_beta010_es5_bf16_homelab/chr1train/best_model.pt	$repo_dir/data/processed/human_rodentia_joint_frame_w10_refseq_chr1held
perisoform_all_epoch005	$runs/human_rodentia_joint_frame_beta010_es5_bf16_perisoform_all_v1/chr1train/best_model.pt	$repo_dir/data/processed/human_rodentia_joint_frame_w10_perisoform_chr1held"
# JOBS_TSV: optional file of "subtag<TAB>checkpoint<TAB>calibration data_root" lines
if [[ -n "${JOBS_TSV:-}" ]]; then
    jobs_list="$(cat "$JOBS_TSV")"
fi

export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo_dir"
log() { echo "[$(date -Is)] $*"; }

refresh_uniann() {
    git -C "$uniann_root" fetch -q origin
    git -C "$uniann_root" checkout -q --detach "$uniann_branch"
    local head built=""
    head="$(git -C "$uniann_root" rev-parse HEAD)"
    [[ -f "$uniann_root/bin/.built_commit" ]] && built="$(cat "$uniann_root/bin/.built_commit")"
    if [[ "$head" != "$built" ]]; then
        log "UniAnn updated ${built:0:7} -> ${head:0:7}; rebuilding"
        (cd "$uniann_root" && ./install.sh > "$uniann_root/install.log" 2>&1)
        grep -q "All done" "$uniann_root/install.log" || { echo "UniAnn build failed" >&2; exit 1; }
        echo "$head" > "$uniann_root/bin/.built_commit"
    fi
    uniann_commit="$head"
    log "UniAnn: $uniann_root @ ${uniann_commit:0:7} ($(git -C "$uniann_root" log -1 --format=%s))"
}

for path in "$fasta" "$chr_fasta" "$reference" "$eviann"; do
    [[ -s "$path" ]] || { echo "missing input: $path" >&2; exit 1; }
done
refresh_uniann

pids=()
while IFS=$'\t' read -r -u 3 subtag checkpoint data_root; do
    [[ -n "$subtag" ]] || continue
    [[ -s "$checkpoint" ]] || { log "missing $checkpoint"; exit 1; }
    tag="$out_tag/$subtag"
    result_dir="results/$tag"
    calibration_dir="artifacts/joint_frame_predictions/$tag/calibration"
    vector_dir="$result_dir/vector_scaling"
    score_dir="artifacts/scores/$tag/chr1"
    prediction_dir="artifacts/joint_frame_predictions/$tag/chr1_plus_vector_scaled"
    coding_tsv="$prediction_dir/chr1_plus_joint_frame_probabilities_vector.tsv"
    work_dir="work/uniann/$tag/chr1/vector_uniann_builtin_header"
    mkdir -p "$result_dir" "$zfs_scores/$out_tag"
    [[ "$zfs_scores" == "$repo_dir/artifacts/scores" || -e "artifacts/scores/$out_tag" ]] || ln -s "$zfs_scores/$out_tag" "artifacts/scores/$out_tag"
    [[ -s "$work_dir/gap_locus_metrics.tsv" ]] && { log "$subtag: already evaluated"; continue; }

    if [[ ! -s "$vector_dir/vector_scaling.json" ]]; then
        log "$subtag: vector scaling (val split of $(basename "$data_root"))"
        "$python_bin" -m cnn_mamba.calibrate_joint_frame \
            --checkpoint "$checkpoint" --data-root "$data_root" --split val \
            --output-dir "$calibration_dir" --batch-size "$batch_size" --workers 4 \
            --samples-per-window 32 --seed 42 --bins 20 --save-sample > "$result_dir/calibrate.log" 2>&1
        "$python_bin" -m cnn_mamba.fit_vector_scaling \
            --sample "$calibration_dir/calibration_sample.npz" \
            --metadata-json "$calibration_dir/temperature.json" \
            --output-dir "$vector_dir" --regularization 0.0001 > "$result_dir/vector.log" 2>&1
    fi
    if [[ ! -s "$score_dir/chr1_plus_scores.tsv" ]]; then
        log "$subtag: chr1 site scores"
        "$python_bin" -m cnn_mamba.score_chromosome --checkpoint "$checkpoint" \
            --output-dir "$score_dir" --fasta "$fasta" --chrom NC_000001.11 \
            --display-chrom chr1 --batch-size "$batch_size" > "$result_dir/score_chr1.log" 2>&1
        "$python_bin" -m cnn_mamba.evaluate_candidates --species human --score-dir "$score_dir" \
            --reference-gtf data/raw/human_refseq_grch38_p14.gff.gz --fasta "$fasta" \
            --chrom NC_000001.11 --reference-chrom chr1 \
            --output "$score_dir/candidate_auprc.tsv" >> "$result_dir/score_chr1.log" 2>&1
        "$python_bin" -m cnn_mamba.export_uniann_scores --score-dir "$score_dir" \
            --output "$score_dir/chr1_plus_scores.tsv" --chrom chr1 \
            --fasta "$fasta" --accession NC_000001.11 >> "$result_dir/score_chr1.log" 2>&1
    fi
    if [[ ! -s "$prediction_dir/joint_frame_probabilities.npy" ]]; then
        log "$subtag: chr1 joint-frame scores"
        "$python_bin" -m cnn_mamba.score_joint_frame_chromosome --checkpoint "$checkpoint" \
            --fasta "$fasta" --chrom NC_000001.11 --display-chrom chr1 \
            --output-dir "$prediction_dir" --batch-size "$batch_size" \
            --vector-calibration-json "$vector_dir/vector_scaling.json" > "$result_dir/frame_chr1.log" 2>&1
    fi
    # Keep the TSV header: UniAnn counts rows, and the header row supplies the
    # +1 phase offset (docs/UNIANN_FRAME_TSV_CONTRACT.md). Never strip it.
    if [[ ! -s "$coding_tsv.complete.json" ]]; then
        "$python_bin" -m cnn_mamba.export_joint_frame_tsv \
            --probabilities "$prediction_dir/joint_frame_probabilities.npy" \
            --argmax "$prediction_dir/joint_frame_argmax.npy" \
            --output "$coding_tsv" --chrom chr1 --strand + >> "$result_dir/frame_chr1.log" 2>&1
    fi

    log "$subtag: UniAnn (background)"
    (
        "$python_bin" -m cnn_mamba.uniann_evaluate --uniann-root "$uniann_root" \
            --fasta "$chr_fasta" --coding-frame "$coding_tsv" --require-cnn-mamba-tsv-header \
            --scores "$score_dir/chr1_plus_scores.tsv" --reference-gtf "$reference" \
            --eviann-gff "$eviann" --output-dir "$work_dir" > "$result_dir/uniann_chr1.log" 2>&1 \
            && echo "$uniann_commit" > "$work_dir/uniann_commit.txt" \
            && log "$subtag: UniAnn done" \
            || { log "$subtag: UniAnn FAILED (see $result_dir/uniann_chr1.log)"; exit 1; }
    ) &
    pids+=($!)
done 3<<< "$jobs_list"

status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
log "human Rodentia UniAnn evaluation complete (status=$status)"
exit "$status"
