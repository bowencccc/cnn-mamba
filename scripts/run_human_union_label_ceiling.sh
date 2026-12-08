#!/usr/bin/env bash
# Human chr1-held-out label-source comparison on one shared window set
# (EviAnn-or-RefSeq coding spans, 10 kb windows / 5 kb stride, Rodentia EviAnn GFF):
#
#   A refseq_labels     --training-labels reference: RefSeq supervision, the
#                       annotation-quality ceiling for this architecture/recipe
#   B rodentia_labels   all_eviann Rodentia labels: the control for A and C
#   C rodentia_task_hq  task_hq Rodentia labels; excluded EviAnn evidence is
#                       masked, not negative (--training-mode ignore)
#   rodentia_labels_w40 B with 40 kb windows / 20 kb stride (context-length
#                       test; replaced C in the queue on 2026-11-30)
#
# Recipe = the homelab Rodentia model (lr 3e-4, 5-epoch cosine, patience 3,
# joint-frame 0.1/0.1, frame dilation 3, bf16) with chr1 held out. Model
# selection uses the RefSeq validation chromosomes for every arm.
#
# After each training, scripts/run_human_rodentia_uniann_eval.sh evaluates
# chr1+ (site AUPRC, strict UniAnn and EviAnn+UniAnn) in the background while
# the next arm trains. UniAnn is pinned to the origin/main commit resolved at
# launch so all arms are decoded by the same UniAnn.
#
# env: CNN_MAMBA_PYTHON, ARMS (default "refseq_labels rodentia_labels rodentia_task_hq"),
#      UNIANN_LATEST_ROOT (default ~/UniAnn-latest)

set -euo pipefail

repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-python}"
uniann_root="${UNIANN_LATEST_ROOT:-$HOME/UniAnn-latest}"
arms="${ARMS:-refseq_labels rodentia_labels rodentia_task_hq}"
out_tag=human_union_label_ceiling_v1
union_root=data/processed/human_rodentia_refseq_union_w10_chr1held
task_hq_root=data/processed/human_rodentia_task_hq_union_w10_chr1held
w40_root=data/processed/human_rodentia_refseq_union_w40_chr1held
result_root="results/$out_tag"

export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
export CNN_MAMBA_PYTHON="$python_bin"
cd "$repo_dir"
mkdir -p "$result_root"
log() { echo "[$(date -Is)] $*"; }

git -C "$uniann_root" fetch -q origin
uniann_pin="$(git -C "$uniann_root" rev-parse origin/main)"
log "UniAnn pinned to ${uniann_pin:0:7} for all arms"

wait_for_dataset() {
    local root="$1"
    until [[ -s "$root/split_manifest.json" ]]; do
        pgrep -f "prepare_human.*--output-dir $(readlink -f "$root")( |$)" > /dev/null \
            || { [[ -s "$root/split_manifest.json" ]] || { log "dataset preparation for $root is not running and has no manifest"; exit 1; }; }
        sleep 60
    done
}

eval_pids=()
for arm in $arms; do
    score_batch=8
    case "$arm" in
        refseq_labels)    data_root="$union_root";   extra=(--training-labels reference) ;;
        rodentia_labels)  data_root="$union_root";   extra=() ;;
        rodentia_task_hq) data_root="$task_hq_root"; extra=(--training-mode ignore) ;;
        # Same as rodentia_labels with 40 kb windows / 20 kb stride; micro-batch
        # 1 x accum 2 keeps 80 kb of sequence per optimizer step, as with w10 (4 x 2).
        rodentia_labels_w40)
            data_root="$w40_root"
            extra=(--window-size 40000 --stride 20000 --micro-batch 1 --grad-accum 2)
            score_batch=2 ;;
        *) log "unknown arm $arm"; exit 1 ;;
    esac
    tag="human_union_${arm}_v1"
    run_dir="runs/human/$tag/chr1held"
    log "$arm: waiting for $data_root"
    wait_for_dataset "$data_root"

    # A training of this arm started by an earlier queue instance keeps running
    # when that queue is replaced; wait for it instead of starting a second one.
    if pgrep -f "experiment-tag $tag( |$)" > /dev/null; then
        log "$arm: training already running; waiting for it to finish"
        while pgrep -f "experiment-tag $tag( |$)" > /dev/null; do sleep 300; done
        [[ -s "$run_dir/results.json" ]] || { log "$arm: running training ended without results.json"; continue; }
        log "$arm: training done"
    fi

    if [[ ! -s "$run_dir/results.json" ]]; then
        log "$arm: training ($tag)"
        "$python_bin" scripts/run_human.py \
            --regime chr1held --stages train \
            --experiment-tag "$tag" --data-root "$data_root" \
            --epochs 30 --scheduler-epochs 5 \
            --workers "${CNN_MAMBA_WORKERS:-4}" \
            --frame-dilation 3 \
            --joint-frame-aux-weight 0.1 --joint-noncoding-weight 0.1 \
            --early-stopping-patience 3 --early-stopping-min-delta 0.0001 \
            --record-gradient-norms "${extra[@]}" \
            > "$result_root/train_$arm.log" 2>&1 \
            || { log "$arm: training FAILED (see $result_root/train_$arm.log)"; continue; }
        log "$arm: training done"
    fi

    jobs_tsv="$result_root/jobs_$arm.tsv"
    printf '%s\t%s\t%s\n' "$arm" "$repo_dir/$run_dir/best_model.pt" "$repo_dir/$data_root" > "$jobs_tsv"
    log "$arm: chr1 held-out evaluation (background)"
    (
        JOBS_TSV="$jobs_tsv" OUTPUT_TAG="$out_tag" UNIANN_BRANCH="$uniann_pin" SCORE_BATCH="$score_batch" \
            scripts/run_human_rodentia_uniann_eval.sh > "$result_root/eval_$arm.log" 2>&1 \
            && log "$arm: evaluation done" \
            || log "$arm: evaluation FAILED (see $result_root/eval_$arm.log)"
    ) &
    eval_pids+=($!)
done

for pid in "${eval_pids[@]}"; do wait "$pid" || true; done

"$python_bin" - "$result_root" "$out_tag" $arms <<'EOF'
import csv, sys
from pathlib import Path
result_root, out_tag, arms = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
rows = []
for arm in arms:
    row = {"arm": arm}
    auprc = Path(f"artifacts/scores/{out_tag}/{arm}/chr1/candidate_auprc.tsv")
    if auprc.is_file():
        for record in csv.DictReader(auprc.open(), delimiter="\t"):
            row[f"{record['task']}_AUPRC"] = f"{float(record['AUPRC']):.4f}"
    metrics = Path(f"work/uniann/{out_tag}/{arm}/chr1/vector_uniann_builtin_header/locus_metrics.tsv")
    if metrics.is_file():
        for record in csv.DictReader(metrics.open(), delimiter="\t"):
            key = "uniann" if record["method"] == "UniAnn" else "union"
            for name in ("sn", "pr", "f1"):
                row[f"{key}_{name}"] = f"{float(record[name]):.2f}"
    rows.append(row)
fields = sorted({key for row in rows for key in row}, key=lambda k: (k != "arm", k))
with (result_root / "summary.tsv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
print((result_root / "summary.tsv").read_text())
EOF
log "label-ceiling queue complete"
