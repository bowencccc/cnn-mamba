# Coleoptera union-window versus per-isoform training

This seed-42 random-initialization control tests whether the newer per-isoform
window construction contributes to the weaker current Dmel result. It compares
the original union-window representation with the current per-isoform
representation while keeping the pseudo-annotation source, validation data,
model, optimizer schedule, seed and downstream evaluation fixed.

Both runs use the same Coleoptera-protein EviAnn pseudo-annotation (SHA-256
`191d93c80b1f8045d67fc81bc1b55486b83382eb0a662aed59abf71a647b4db6`),
the byte-identical 5,056-window chromosome 3L validation set, random
initialization, seed 42, 10 kb windows, peak LR `3e-4`, no warmup, a 15-epoch
cosine schedule, effective batch size 8, dropout 0, BF16, gradient
checkpointing and source commit `4bc8bbb58bd5e031f3400e124a4ac418f8fa7e6c`.
Chromosome X is included in training in both runs. The union run has 15,414
ordinary training windows plus 4,141 chrX windows (19,555 total per epoch); the
per-isoform run has 25,491 plus 6,648 (32,139 total).

Evaluation scores chrX+, fits four-state vector scaling on chromosome 3L, and
runs UniAnn commit `08eaf1595faf469069b9fd28a42973b84ce1e27e` with strict locus
matching. Therefore, chrX candidate AUPRC and locus scores are deployment
diagnostics, not held-out estimates.

## Results

| construction | checkpoint | val mean AP | chrX mean AUPRC | UniAnn F1 | EviAnn+UniAnn F1 |
|---|---:|---:|---:|---:|---:|
| union | best (epoch 11) | **0.899809** | **0.905898** | **73.1809** | **84.3373** |
| per-isoform | best (epoch 8) | 0.885959 | 0.895499 | 69.1210 | 83.9283 |
| union | epoch 15 | **0.886955** | **0.902934** | 73.3270 | **84.2745** |
| per-isoform | epoch 15 | 0.851805 | 0.888686 | **73.3473** | 82.4347 |

At the validation-selected checkpoint, union construction improves validation
mean AP by 0.01385, chrX mean candidate AUPRC by 0.01040, UniAnn-only strict
locus F1 by 4.06, and EviAnn+UniAnn F1 by 0.41. Its largest candidate gains are
on start (+0.01238 AUPRC) and stop (+0.02211), consistent with per-isoform
construction making complete-gene reconstruction harder.

This establishes per-isoform construction as one contributor, especially for
UniAnn-only reconstruction, but not the sole explanation for the historical
87.75 result: the best union control reaches only 84.34 EviAnn+UniAnn F1. The
remaining 3.41-point gap still includes annotation/evidence-source and older
training-recipe differences. Because this is a single matched seed, the 4.06
UniAnn-only change is a strong diagnostic signal, while the smaller 0.41
EviAnn+UniAnn change may include seed variance.

`summary.tsv` is the comparison-ready table. The raw compact union tables are
in the run-named result directory; the already-published per-isoform tables are
in `coleoptera_w10_perisoform_lr3e4_nowarmup_randominit_shuffle_v1/`.
Checkpoints remain external to Git, with union identities recorded in
`checkpoint_sha256.tsv`.
