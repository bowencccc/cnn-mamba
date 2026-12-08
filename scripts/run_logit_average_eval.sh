#!/usr/bin/env bash
# Pre-softmax logit averaging vs probability averaging on chrX+ (per-isoform).
#
# Same ensembles as scripts/run_prediction_average_eval.sh (read from its
# results/<pred_tag>/ensembles.tsv): per seed epochs b-1..b+1, the 5 seeds at b,
# the 5 seeds' b-1..b+1 weight averages, and all 15 (seed, epoch) outputs, for
# lr 3e-4 / 1.5e-4 / 1e-4.
#
# Site heads are 3-class softmaxes and only one class probability is stored,
# so each member checkpoint is re-scored once on chrX with
# score_chromosome --save-log-probs (the recomputed probabilities are checked
# against the stored ones). Joint-frame logit averages use the stored
# per-model vector-scaled probabilities (exact; see cnn_mamba.average_predictions).
# Then candidate AUPRC, UniAnn score/frame export (header kept), UniAnn +
# strict gffcompare + Gap-locus metrics.
#
# env: CNN_MAMBA_PYTHON, UNIANN_ROOT, UNIANN_JOBS, OUTPUT_TAG, PRED_TAG

set -euo pipefail

repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-python}"
uniann_root="${UNIANN_ROOT:-$HOME/UniAnn-latest}"
uniann_jobs="${UNIANN_JOBS:-6}"
out_tag="${OUTPUT_TAG:-coleoptera_w1_logit_average_perisoform_v1}"
pred_tag="${PRED_TAG:-coleoptera_w1_prediction_average_perisoform_v1}"
fasta="$repo_dir/data/raw/dmel_genome.fa"
reference=data/raw/dmel_chrX_plus_CDS_reference.gtf
eviann=data/processed/coleoptera_eviann_v1/chrX_plus_EviAnn_CDS.gff

export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo_dir"
log() { echo "[$(date -Is)] $*"; }
uniann_commit="$(git -C "$uniann_root" rev-parse HEAD)"
mkdir -p "results/$out_tag"
ens="results/$out_tag/ensembles.tsv"
cp "results/$pred_tag/ensembles.tsv" "$ens"

# 1. re-score every distinct member with 3-class log-probabilities
for m in $(cut -f2 "$ens" | tr ' ' '\n' | sort -u); do
    src="artifacts/scores/$m/chrX"
    dst="artifacts/scores/$out_tag/members/$m/chrX"
    [[ -s "$dst/.complete.json" && -s "$dst/score_check.json" ]] && continue
    checkpoint="$("$python_bin" -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$src/metadata.json")"
    [[ -s "$checkpoint" ]] || { log "missing checkpoint $checkpoint for $m"; exit 1; }
    log "$m: site log-probs ($checkpoint)"
    mkdir -p "$dst" "results/$out_tag/members/$m"
    "$python_bin" -m cnn_mamba.score_chromosome --checkpoint "$checkpoint" --output-dir "$dst" \
        --fasta "$fasta" --chrom NC_004354.4 --display-chrom chrX --batch-size 64 \
        --save-log-probs > "results/$out_tag/members/$m/score.log" 2>&1
    "$python_bin" - "$src" "$dst" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
src, dst = map(Path, sys.argv[1:])
check = {}
for task, cls in (("donor", 1), ("acceptor", 2), ("start", 1), ("stop", 2)):
    assert np.array_equal(np.load(src / f"{task}_positions0.npy"), np.load(dst / f"{task}_positions0.npy")), task
    old, new = np.load(src / f"{task}_scores.npy"), np.load(dst / f"{task}_scores.npy")
    from_log = np.exp(np.load(dst / f"{task}_log_probs.npy")[:, cls])
    check[task] = {"max_abs_diff_vs_stored": float(np.abs(old - new).max()),
                   "max_abs_diff_log_probs_vs_scores": float(np.abs(from_log - new).max())}
    if check[task]["max_abs_diff_vs_stored"] > 1e-3 or check[task]["max_abs_diff_log_probs_vs_scores"] > 1e-5:
        raise SystemExit(f"{task}: re-scored probabilities disagree with stored ones: {check[task]}")
(dst / "score_check.json").write_text(json.dumps(check, indent=2) + "\n")
EOF
done
log "member log-probs complete"

throttle() { while (( $(jobs -rp | wc -l) >= uniann_jobs )); do wait -n || true; done; }

# 2. logit-average each ensemble and evaluate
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
        score_in+=("artifacts/scores/$out_tag/members/$m/chrX")
        frame_in+=("artifacts/joint_frame_predictions/$m/chrX_plus_vector_scaled")
    done
    echo "$members" | tr ' ' '\n' > "$result_dir/members.txt"
    if [[ ! -s "$score_dir/chrX_plus_scores.tsv" ]]; then
        log "$subtag: logit-averaging ${#score_in[@]} predictions"
        "$python_bin" -m cnn_mamba.average_predictions --method logit --score-dirs "${score_in[@]}" \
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
log "logit averaging evaluation complete"
