# Experiment result index

Git tracks compact, report-ready outputs: TSV/JSON summaries, PR--Sn curves,
loss plots, strict locus plots and presentations. Large checkpoints, raw score
arrays, per-base predictions and UniAnn temporary files are intentionally
external.

## Core experiments

- `window_ablation/`: legacy 5/10/20/30/40/80 kb window comparison.
- `early_stopping_v1/`: early-stopped window comparison for held-out chrX and
  chrX-in-training/UniAnn evaluation.
- `frame_ablation_v1/` and `phase_weight_grid_v1/`: dilation-3 coding-frame
  branch and masked three-class phase-loss experiments.
- `cds_gating_v1/` and `joint_cds_aux_v1/`: frozen and jointly trained binary
  CDS heads.
- `cds_weight_grid_v1/`: dense CDS auxiliary weights 0.03 and 0.05 with
  shared-backbone gradient diagnostics.
- `cds_boundary_r128_v1/`: CDS loss concentrated within 128 bp of annotated
  CDS boundaries.
- `joint_frame_grid_v1/`: four-state `non_CDS/frame0/frame1/frame2` auxiliary
  head with noncoding weights 0.03, 0.10 and 0.30.
- `human_cnn_mamba_k7/`: current Human pipeline results.
- `human_rodentia_five_seed_lr1e4_v1/`: five-seed Human Rodentia training at
  peak LR `1e-4`, including per-epoch diagnostics, chr1 candidate AUPRC,
  checkpoint hashes, and analysis of the seed-44 codon-branch failure.
- `human_rodentia_seed44_continue_noes_to20_v1/`: seed 44 resumed from epoch 7
  through epoch 20 with early stopping disabled. The best validation mean AP
  improved only from 0.5768 to 0.5781 and stop AP remained poor, ruling out
  early stopping as the main explanation for the failed seed.
- `droso_human_pretrain_comparison_v1/`: random initialization versus Human
  MLM-pretrained initialization on the matched Drosophila task.
- `coleoptera_w10_random_vs_humanonly_lr3e4_v1/`: matched 10 kb Dmel
  per-isoform comparison of random initialization against the old Human-only
  supervised epoch-10 checkpoint at peak LR `3e-4`. Human initialization gives
  a small improvement and does not explain the modern result degradation.
- `coleoptera_w10_union_vs_perisoform_lr3e4_v1/`: seed-42 random-initialization
  control comparing the old union-window construction with the current
  per-isoform construction while holding the Coleoptera EviAnn source,
  validation set and training recipe fixed. Union windows recover 4.06 UniAnn
  F1 but only 0.41 EviAnn+UniAnn F1 at the best checkpoint.
- `droso_old_eviann_label_test_v1/`: homelab old-data controls using the
  current `lr=3e-4` recipe. Human-only and H+M+C initialization reach 89.43
  and 89.30 EviAnn+UniAnn F1, respectively, showing that the current sparse
  Coleoptera pseudo-label data rather than either initialization is the main
  source of the modern regression.
- `hmc_zeroshot_dmel_chrx_v1/`: H+M+C seed-42 checkpoint evaluated on Dmel
  without Dmel training. Splice sites transfer partially, while start/stop and
  complete-gene reconstruction still require Dmel fine-tuning.
- `mlm_transfer_v1/` and `mlm_transfer_regularization_v1/`: Human MLM transfer
  and retention controls (backbone LR multiplier and staged freezing).
- `incomplete_label_v1/`, `incomplete_label_v2/`, and `incomplete_label_v3/`:
  candidate-negative weighting and propensity-aware incomplete-label tests.
- `frame_scaling_extended_grid_v1/`: fixed-temperature, learned vector-scaling
  and UniAnn downstream calibration comparisons.
- `coleoptera_eviann_v1/`: Dmel annotation/training experiment using
  Coleoptera proteins as EviAnn evidence.
- `evidence_source_comparison_v1/`: report-ready Drosophila-versus-Coleoptera
  evidence PR--Sn curves, EviAnn operating points, four-state metrics and
  strict locus comparison.
- `viterbi_current_best/`: explicitly promoted Human Rodentia and Dmel
  Coleoptera checkpoints/metrics used by downstream structured decoders.

For the latest four-state experiment, `joint_frame_grid_v1/summary/` contains
the cross-model candidate AUPRC table, held-out and chrX-in-training PR--Sn
figures, CDS/frame metrics, and UniAnn/EviAnn+UniAnn strict locus comparison.
The best four-state UniAnn-only setting was noncoding weight 0.10: Sn 80.4,
Pr 79.6, F1 80.00.

### Joint-frame TSV alignment notice

CNN--Mamba four-state TSVs must retain their header when passed directly to
UniAnn commit `2f5c0ab`. The header supplies the row-counter offset required by
the model's codon-offset phase convention. The vector + built-in plot and TSV
under `droso_small_window_v1_four_state_t9/report/` were regenerated from the
header-preserving runs on 2026-11-12; they supersede the earlier headerless
NPY-emission values. The audited 10 kb result is UniAnn Sn 80.3, Pr 79.8,
F1 80.05 and EviAnn+UniAnn Sn 91.2, Pr 90.2, F1 90.70. Training metrics and
candidate PR--Sn/AUPRC results were not affected. See
`docs/UNIANN_FRAME_TSV_CONTRACT.md`.

## Protein-evidence source experiment

The matched comparison holds the 10 kb CNN--Mamba-k7 architecture, chrX-in-
training regime and RefSeq chrX+ evaluation fixed while changing the EviAnn
protein evidence source. Mean four-task candidate AUPRC was 0.932868 with the
original Drosophila evidence and 0.907035 with Coleoptera evidence. Matched
EviAnn+UniAnn strict locus F1 was 90.399 and 83.585, respectively.

The cross-annotation diagnostic is also informative: augmenting the sparse
Coleoptera-evidence EviAnn GFF with the stronger Drosophila-evidence model gave
strict locus Sn 87.2, Pr 88.3 and F1 87.747. This exceeded retraining on the
sparser Coleoptera pseudo-labels, consistent with false-negative label noise.

The corrected direct-TSV Coleoptera retrained-model evaluation with vector
scaling plus UniAnn's built-in transform gives UniAnn Sn 72.9, Pr 76.4,
F1 74.61 and EviAnn+UniAnn Sn 82.7, Pr 86.2, F1 84.41. These values supersede
the earlier headerless-emission vector result; the joint-softmax T=9 result
above was produced through a separate header-aware path and remains valid.

## Corrected Human vector evaluation

The chr1-included epoch-10 Human deployment model was rerun with vector-scaled
four-state probabilities and the header-aligned chunk adapter. Strict chr1+
locus results are UniAnn Sn 46.4, Pr 42.1, F1 44.146 and EviAnn+UniAnn Sn 90.7,
Pr 68.8, F1 78.247. EviAnn-only is Sn 88.8, Pr 73.8, F1 80.608. This is a
deployment diagnostic rather than held-out evaluation, and augmentation does
not improve Human locus F1.
