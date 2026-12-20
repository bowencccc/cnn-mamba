#!/usr/bin/env bash
# Zero-shot: H+M+C seed-42 best checkpoint (no Dmel training) scored on Dmel chrX+, vector scaling
# taken from the Human fit (seed42_final), never fitted on Dmel. Same UniAnn pin and gffcompare as the sweeps.
set -uo pipefail
cd /home/bchen103/cnn-mamba
PY=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
export PYTHONPATH=$PWD/src
UNI=${UNIANN_LATEST_ROOT:-$HOME/UniAnn-latest}
CK=runs/human/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42/chr1held/best_model.pt
VS=results/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42_final/vector_scaling/vector_scaling.json
OUT=results/hmc_zeroshot_dmel_chrx_v1
SC=artifacts/scores/hmc_zeroshot_dmel_chrx_v1
PR=artifacts/joint_frame_predictions/hmc_zeroshot_dmel_chrx_v1
WK=work/uniann/hmc_zeroshot_dmel_chrx_v1
log(){ echo "[$(date -Is)] $*"; }
git -C "$UNI" fetch -q origin; git -C "$UNI" checkout -q --detach 08eaf1595faf469069b9fd28a42973b84ce1e27e
[[ -f $UNI/bin/.built_commit && $(cat $UNI/bin/.built_commit) == 08eaf1595faf469069b9fd28a42973b84ce1e27e ]] || { (cd $UNI && ./install.sh > install.log 2>&1) && git -C $UNI rev-parse HEAD > $UNI/bin/.built_commit; }
log score; $PY -m cnn_mamba.score_chromosome --checkpoint $CK --output-dir $SC --fasta data/raw/dmel_genome.fa --chrom NC_004354.4 --display-chrom chrX --batch-size 8 || exit 1
log auprc; $PY -m cnn_mamba.evaluate_candidates --score-dir $SC --reference-gtf data/raw/dmel_reference.gtf --fasta data/raw/dmel_genome.fa --chrom NC_004354.4 --output $SC/candidate_auprc.tsv || exit 1
$PY -m cnn_mamba.export_uniann_scores --score-dir $SC --output $SC/chrX_plus_scores.tsv --chrom X --fasta data/raw/dmel_genome.fa --accession NC_004354.4 || exit 1
log joint-frame; $PY -m cnn_mamba.score_joint_frame_chromosome --checkpoint $CK --fasta data/raw/dmel_genome.fa --chrom NC_004354.4 --display-chrom chrX --output-dir $PR --batch-size 8 --vector-calibration-json $VS || exit 1
$PY -m cnn_mamba.export_joint_frame_tsv --probabilities $PR/joint_frame_probabilities.npy --argmax $PR/joint_frame_argmax.npy --output $PR/chrX_plus_joint_frame_probabilities_vector.tsv --chrom chrX --strand + || exit 1
log uniann; $PY -m cnn_mamba.uniann_evaluate --uniann-root $UNI --fasta data/raw/dmel_chrX.fa --coding-frame $PR/chrX_plus_joint_frame_probabilities_vector.tsv --require-cnn-mamba-tsv-header --scores $SC/chrX_plus_scores.tsv --reference-gtf data/raw/dmel_chrX_plus_CDS_reference.gtf --eviann-gff data/processed/coleoptera_eviann_v1/chrX_plus_EviAnn_CDS.gff --output-dir $WK || exit 1
log done
