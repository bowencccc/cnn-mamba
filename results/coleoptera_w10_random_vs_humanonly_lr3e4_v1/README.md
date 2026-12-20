# Random initialization versus Human-only epoch-10 transfer

This is a matched initialization control on the current 10 kb Drosophila
per-isoform task. It asks whether initializing from the old Human-only
supervised epoch-10 checkpoint explains the weaker modern Dmel result.

The two runs differ only in initialization. Both use seed 42, the same 32,139
training and 5,056 validation windows, shuffled presentation, peak LR `3e-4`,
no warmup, a 15-epoch cosine schedule, effective batch size 8, dropout 0, BF16,
gradient checkpointing, and the same four-state auxiliary losses. Training used
source commit `4bc8bbb58bd5e031f3400e124a4ac418f8fa7e6c`; the experiment is published on
top of the later `main` integration of the quality-order code.

Evaluation scores chrX+, fits four-state vector scaling on 3L, and runs UniAnn
commit `08eaf1595faf469069b9fd28a42973b84ce1e27e` with strict locus matching.
Because chrX is included in training, chrX candidate and locus metrics are
deployment diagnostics rather than held-out estimates.

## Results

| initialization | checkpoint | val mean AP | chrX mean AUPRC | UniAnn F1 | EviAnn+UniAnn F1 |
|---|---:|---:|---:|---:|---:|
| Human-only epoch 10 | best (epoch 6) | **0.894509** | **0.901954** | **70.1501** | **84.0466** |
| Random | best (epoch 8) | 0.885959 | 0.895499 | 69.1210 | 83.9283 |
| Human-only epoch 10 | epoch 15 | **0.865206** | **0.899195** | **73.4591** | **84.1921** |
| Random | epoch 15 | 0.851805 | 0.888686 | 73.3473 | 82.4347 |

The run-specific compact sweep tables repeat the run's best validation mean AP
in their last-checkpoint row. The comparison table and `summary.tsv` instead
report the actual epoch-15 validation mean AP read from `results.json`.

Human initialization is not the cause of the degradation: it improves best
validation mean AP by 0.00855, chrX mean candidate AUPRC by 0.00646, and
UniAnn-only F1 by 1.03. Best-checkpoint EviAnn+UniAnn is nearly tied (+0.12 F1),
while at epoch 15 Human initialization is ahead by 1.76 F1. Both runs degrade
after their best validation epoch, so the remaining gap to the old 87.75 result
is better explained by the changed pseudo-label/data recipe and training
schedule than by negative transfer from Human pretraining.

Compact source tables are in the two run-named result directories. Checkpoint
files remain external to Git; `checkpoint_sha256.tsv` records their identities.
