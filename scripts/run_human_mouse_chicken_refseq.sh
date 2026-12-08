#!/usr/bin/env bash
# Human + mouse + chicken RefSeq-supervised CNN-Mamba, Human chr1 held out,
# per-isoform training windows.
#
# One rule for all three species (src/cnn_mamba/prepare_species_refseq.py):
#   * chromosomes: assembled nuclear chromosomes (no MT/unplaced/alt);
#     Human chr1 is the test chromosome and is removed before the split;
#   * split: random.Random(42) shuffle, round(0.8 * n) train, rest val
#     (for Human this equals chromosome_split(42) of the earlier Human runs);
#   * windows: 10 kb / 5 kb stride, every window intersecting a RefSeq coding
#     transcript span on that transcript's strand.
# Train = per-isoform windows (each distinct RefSeq isoform labelled with its
# own sites plus all transcripts of other genes; one version per position per
# epoch with --isoform-sampling). Val and test = union labels (all isoforms).
#
# Training = the label-ceiling A arm's recipe (lr 3e-4, 5-epoch cosine,
# patience 3 on mean RefSeq AP over the pooled val split, joint-frame 0.1/0.1,
# frame dilation 3) with --training-labels reference --isoform-sampling.
# Starts after the B arm (human_union_rodentia_labels_v1) has finished.
#
# Evaluation = scripts/run_human_rodentia_uniann_eval.sh on Human chr1+, vector
# scaling fitted on the Human val windows, UniAnn pinned to 08eaf15 (A and B).
set -euo pipefail
repo_dir="${CNN_MAMBA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${CNN_MAMBA_PYTHON:-python}"
tag=human_mouse_chicken_refseq_perisoform_v1
zfs_processed=/zfs/bchen103/processed
combined_name=human_mouse_chicken_refseq_perisoform_w10_chr1held
combined_root=data/processed/$combined_name
result_root=results/$tag
uniann_pin=08eaf1595faf469069b9fd28a42973b84ce1e27e
wait_tag=human_union_rodentia_labels_v1
export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
export CNN_MAMBA_PYTHON="$python_bin"
cd "$repo_dir"
mkdir -p "$result_root"
log() { echo "[$(date -Is)] $*"; }

declare -A FASTA GFF REPORT TEST
FASTA[human]=/zfs/bchen103/raw/ncbi_human/GCF_000001405.40_GRCh38.p14_genomic.fna
GFF[human]=/zfs/bchen103/raw/ncbi_human/GCF_000001405.40_GRCh38.p14_genomic.gff.gz
REPORT[human]=/zfs/bchen103/raw/openspliceai_fig1/human/GCF_000001405.40_GRCh38.p14_assembly_report.txt
TEST[human]=chr1
FASTA[mouse]=/zfs/bchen103/raw/ncbi_mouse/GCF_000001635.27_GRCm39_genomic.fna
GFF[mouse]=/zfs/bchen103/raw/ncbi_mouse/GCF_000001635.27_GRCm39_genomic.gff.gz
REPORT[mouse]=/zfs/bchen103/raw/ncbi_mouse/GCF_000001635.27_GRCm39_assembly_report.txt
TEST[mouse]=
c=/zfs/bchen103/raw/openspliceai_fig1/chicken/GCF_016699485.2_bGalGal1.mat.broiler.GRCg7b
FASTA[chicken]=${c}_genomic.fna
GFF[chicken]=${c}_genomic.gff.gz
REPORT[chicken]=${c}_assembly_report.txt
TEST[chicken]=

# prepare <species> <union|perisoform>
prepare() {
    local species="$1" mode="$2" name extra=()
    name="${species}_refseq_w10_split42"
    [[ "$mode" == perisoform ]] && { name="${name}_perisoform"; extra=(--per-isoform); }
    [[ -n "${TEST[$species]}" ]] && extra+=(--test-chromosomes "${TEST[$species]}")
    local root="data/processed/$name"
    [[ -e "$root" ]] || ln -s "$zfs_processed/$name" "$root"
    if [[ -s "$root/split_manifest.json" ]]; then
        log "$name: already prepared"
        return
    fi
    log "$name: preparing"
    "$python_bin" -m cnn_mamba.prepare_species_refseq --species "$species" \
        --fasta "${FASTA[$species]}" --reference-annotation "${GFF[$species]}" \
        --assembly-report "${REPORT[$species]}" \
        --output-dir "$zfs_processed/$name" --seed 42 --workers 8 --overwrite "${extra[@]}" \
        > "$result_root/prepare_${name}.log" 2>&1
    log "$name: prepared"
}

if [[ ! -s "$combined_root/split_manifest.json" ]]; then
    pids=()
    prepare human union & pids+=($!)
    for species in human mouse chicken; do
        prepare "$species" perisoform & pids+=($!)
    done
    # mouse/chicken union datasets were prepared earlier with the same rule.
    prepare mouse union & pids+=($!)
    prepare chicken union & pids+=($!)
    for pid in "${pids[@]}"; do wait "$pid" || { log "preparation FAILED"; exit 1; }; done

    log "combining into $combined_root (hard links)"
    out="$zfs_processed/$combined_name"
    rm -rf "$out"
    mkdir -p "$out"/{train,val,test}
    [[ -e "$combined_root" ]] || ln -s "$out" "$combined_root"
    for species in human mouse chicken; do
        cp -al "$zfs_processed/${species}_refseq_w10_split42_perisoform/train/." "$out/train/"
        cp -al "$zfs_processed/${species}_refseq_w10_split42/val/." "$out/val/"
    done
    cp -al "$zfs_processed/human_refseq_w10_split42/test/." "$out/test/"
    "$python_bin" - "$out" "$zfs_processed" <<'EOF'
import json, os, sys
from pathlib import Path
out, processed = Path(sys.argv[1]), Path(sys.argv[2])
components, expected = {}, {"train": 0, "val": 0, "test": 0}
for species in ("human", "mouse", "chicken"):
    union = json.loads((processed / f"{species}_refseq_w10_split42/split_manifest.json").read_text())
    iso = json.loads((processed / f"{species}_refseq_w10_split42_perisoform/split_manifest.json").read_text())
    assert union["splits"]["train"] == iso["splits"]["train"], species
    components[species] = {
        "union_root": str(processed / f"{species}_refseq_w10_split42"),
        "perisoform_root": str(processed / f"{species}_refseq_w10_split42_perisoform"),
        "reference_annotation": union["reference_annotation"],
        "splits": union["splits"],
        "train_perisoform": {k: iso["summary"]["train"][k] for k in ("windows", "positions", "multi_label_positions")},
        "union_windows": {s: union["summary"][s]["windows"] for s in union["summary"]},
    }
    expected["train"] += iso["summary"]["train"]["windows"]
    expected["val"] += union["summary"]["val"]["windows"]
    expected["test"] += union["summary"].get("test", {}).get("windows", 0)
counts = {s: sum(1 for _ in os.scandir(out / s)) for s in ("train", "val", "test")}
assert counts == expected, (counts, expected)
manifest = {
    "reference_name": "RefSeq",
    "description": ("Human + mouse + chicken RefSeq; train per-isoform (train.py --isoform-sampling), "
                    "val/test union; Human chr1 is the only test chromosome"),
    "window_size": 10000, "stride": 5000,
    "components": components, "windows": counts,
}
(out / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(counts))
EOF
    log "combined dataset ready"
fi

run_dir="runs/human/$tag/chr1held"
if [[ ! -s "$run_dir/results.json" ]]; then
    if pgrep -f "experiment-tag $wait_tag( |$)" > /dev/null; then
        log "waiting for $wait_tag training to finish"
        while pgrep -f "experiment-tag $wait_tag( |$)" > /dev/null; do sleep 300; done
    fi
    log "training ($tag)"
    "$python_bin" scripts/run_human.py \
        --regime chr1held --stages train \
        --experiment-tag "$tag" --data-root "$combined_root" \
        --epochs 30 --scheduler-epochs 5 \
        --workers "${CNN_MAMBA_WORKERS:-4}" \
        --frame-dilation 3 \
        --joint-frame-aux-weight 0.1 --joint-noncoding-weight 0.1 \
        --early-stopping-patience 3 --early-stopping-min-delta 0.0001 \
        --record-gradient-norms --training-labels reference --isoform-sampling \
        > "$result_root/train.log" 2>&1 \
        || { log "training FAILED (see $result_root/train.log)"; exit 1; }
    log "training done"
fi

jobs_tsv="$result_root/jobs.tsv"
printf '%s\t%s\t%s\n' "$tag" "$repo_dir/$run_dir/best_model.pt" \
    "$repo_dir/data/processed/human_refseq_w10_split42" > "$jobs_tsv"
log "chr1 held-out evaluation"
JOBS_TSV="$jobs_tsv" OUTPUT_TAG="$tag" UNIANN_BRANCH="$uniann_pin" \
    scripts/run_human_rodentia_uniann_eval.sh > "$result_root/eval.log" 2>&1 \
    || { log "evaluation FAILED (see $result_root/eval.log)"; exit 1; }
log "evaluation done"
