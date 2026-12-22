#!/usr/bin/env bash
# Score Dmel chrX+ candidate sites with epoch snapshots of the 10 kb H+M+C-init shuffle arm (lr 1e-4, current
# Coleoptera labels, peak val AP at epoch 1). Epoch 0 = the zero-shot scores in hmc_zeroshot_dmel_chrx_v1.
set -uo pipefail
cd /home/bchen103/cnn-mamba
export PYTHONPATH=$PWD/src
PY=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
RUN=runs/coleoptera_w10_perisoform_lr1e4_nowarmup_init_hmcsplicehuman_shuffle_v1/seed42/chrxtrain/w10/epoch_checkpoints
for e in 001 003 005 015; do
  out=artifacts/scores/missing_gene_site_diagnostic_v1/epoch$e
  [[ -s $out/donor_scores.npy && -s $out/stop_scores.npy ]] && continue
  echo "[$(date -Is)] scoring epoch $e"
  $PY -m cnn_mamba.score_chromosome --checkpoint $RUN/epoch_$e.pt --output-dir $out \
      --fasta data/raw/dmel_genome.fa --chrom NC_004354.4 --display-chrom chrX --batch-size 8 || echo "FAILED epoch $e"
done
echo "[$(date -Is)] done"
