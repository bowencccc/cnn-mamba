# Checkpoint weight averaging

How the checkpoint-averaging experiments were run on Dmel (1 kb windows), what
the top-k (ap2/ap3/ap4) rule is, and how to apply the same procedure to another
run, such as the published Human+mouse+chicken seed-42 checkpoints.

## What is averaged

`python -m cnn_mamba.average_checkpoints --checkpoints A.pt B.pt ... --output OUT.pt`
([src/cnn_mamba/average_checkpoints.py](../src/cnn_mamba/average_checkpoints.py))
takes the arithmetic mean of every floating `model_state_dict` tensor, with
equal weights and a float64 accumulator, then casts back to the source dtype.
Integer buffers must be identical in every source. The model has only
LayerNorm and no BatchNorm running statistics, so no recalibration pass is
needed. The output keeps the config and metadata of the latest source epoch,
drops optimizer, scaler and RNG state (it is an inference checkpoint, not a
resumable one), and writes `OUT.pt.json` with the source epochs and SHA256s.

Every per-epoch checkpoint comes from `RUN_DIR/epoch_checkpoints/epoch_NNN.pt`.
Full checkpoints and inference-only checkpoints both work as sources.

## Which epochs: the strategies

Let `b` be the best epoch by validation mean AP (the `best_model.pt` epoch).
Every selection uses validation numbers only, never the evaluated chromosome.

| name | epochs averaged |
|---|---|
| pm1 / pm2 | b−1 … b+1 / b−2 … b+2 |
| fwd2 | b … b+2 |
| w4f / w4b | b−1 … b+2 / b−2 … b+1 |
| **apK** (K = 2, 3, 4) | **the K epochs with the highest validation mean AP** |
| vlK (K = 2, 3, 4) | the K epochs with the lowest validation loss |
| even4 / odd4 | the even / odd epochs in b−3 … b+4 |

### Top-k rule (ap2 / ap3 / ap4)

1. Read every epoch's validation mean AP from `results.json` → `history[].mean_AP`.
2. Rank the epochs by mean AP, highest first. Ties go to the earlier epoch.
3. Take the first K. The top-1 epoch is always `b`, so ap1 is the single
   best checkpoint. The K epochs need not be contiguous; for example, Dmel
   lr 1e-4 seed 44 ap3 = epochs 4, 6, 8.
4. Average those K checkpoints with equal weights. Their order does not matter.

vlK is the same procedure, ranked by `history[].validation_loss`, lowest first.

The original implementation is `strategies()` in
[scripts/make_checkpoint_average_strategy_jobs.py](../scripts/make_checkpoint_average_strategy_jobs.py).
That script is hardcoded to the three Dmel learning-rate sweeps and also
reuses evaluations of identical epoch sets. The driver is
[scripts/run_checkpoint_average_strategies.sh](../scripts/run_checkpoint_average_strategies.sh),
run with `STRATEGIES="ap2 ap3 ap4 vl4" OUTPUT_TAG=coleoptera_w1_checkpoint_average_topk_v1`.
The resulting epoch sets for every seed and learning rate are in
[results/coleoptera_w1_checkpoint_average_topk_v1/strategies.tsv](../results/coleoptera_w1_checkpoint_average_topk_v1/strategies.tsv).

[scripts/average_topk_checkpoints.py](../scripts/average_topk_checkpoints.py)
is the generic version for any run. It reproduces all 60 epoch sets of
`strategies.tsv` exactly (checked on 2026-12-11).

## Dmel results (chrX+, 5 seeds, mean and change from the single best checkpoint)

Coleoptera-evidence EviAnn labels, 1 kb per-isoform windows, strict gffcompare,
UniAnn 08eaf15. Source:
[averaging_table.tsv](../results/coleoptera_w1_checkpoint_average_topk_v1/figures/averaging_table.tsv)
and the figure next to it, which also covers score-space averaging.

UniAnn strict locus F1:

| strategy | epochs | lr 3e-4 | lr 1.5e-4 | lr 1e-4 |
|---|---|---|---|---|
| single (b) | best val-AP epoch | 75.79 | 76.11 | 75.70 |
| pm1 | b−1 … b+1 | 78.88 (+3.09) | 77.77 (+1.66) | 77.36 (+1.67) |
| pm2 | b−2 … b+2 | 78.89 (+3.10) | 78.30 (+2.19) | 77.91 (+2.21) |
| fwd2 | b … b+2 | 78.63 (+2.85) | 78.49 (+2.38) | 77.80 (+2.10) |
| w4f | b−1 … b+2 | 78.81 (+3.02) | 78.21 (+2.10) | 77.99 (+2.29) |
| w4b | b−2 … b+1 | 78.85 (+3.06) | 77.97 (+1.86) | 77.52 (+1.82) |
| ap2 | top-2 val-AP epochs | 78.26 (+2.47) | 78.06 (+1.95) | 77.75 (+2.05) |
| ap3 | top-3 val-AP epochs | 78.80 (+3.01) | 78.60 (+2.49) | 78.28 (+2.58) |
| ap4 | top-4 val-AP epochs | 78.68 (+2.89) | 78.66 (+2.55) | 78.17 (+2.47) |

EviAnn+UniAnn strict locus F1:

| strategy | epochs | lr 3e-4 | lr 1.5e-4 | lr 1e-4 |
|---|---|---|---|---|
| single (b) | best val-AP epoch | 85.03 | 84.94 | 84.90 |
| pm1 | b−1 … b+1 | 86.20 (+1.17) | 85.52 (+0.57) | 85.46 (+0.56) |
| pm2 | b−2 … b+2 | 86.28 (+1.25) | 85.87 (+0.93) | 85.66 (+0.76) |
| fwd2 | b … b+2 | 85.97 (+0.94) | 85.75 (+0.81) | 85.53 (+0.62) |
| w4f | b−1 … b+2 | 86.14 (+1.11) | 85.81 (+0.87) | 85.65 (+0.75) |
| w4b | b−2 … b+1 | 86.44 (+1.41) | 85.81 (+0.86) | 85.58 (+0.68) |
| ap2 | top-2 val-AP epochs | 85.95 (+0.93) | 85.61 (+0.66) | 85.59 (+0.69) |
| ap3 | top-3 val-AP epochs | 86.27 (+1.24) | 85.98 (+1.04) | 85.95 (+1.05) |
| ap4 | top-4 val-AP epochs | 86.14 (+1.11) | 85.89 (+0.95) | 86.11 (+1.21) |

Every weight average beats the single checkpoint. Among the top-k sets ap2 gains the least; ap3 and
ap4 are the most consistent across learning rates (+2.5 to +3.0 UniAnn F1);
at lr 3e-4 the fixed windows do as well as ap3 and ap4.

## Applying it to the Human+mouse+chicken seed-42 run

Per-epoch validation numbers:
[results/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42/per_epoch_validation.tsv](../results/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42/per_epoch_validation.tsv)
(b = 3, early stop after epoch 6). Mean AP ranking: 3 > 5 > 2 > 6 > 4 > 1, so
ap2 = {3, 5}, ap3 = {2, 3, 5} and ap4 = {2, 3, 5, 6}. These three averages
are already built under `models/averaged/human_mouse_chicken_refseq_splicehuman_seed42_chr1held/`,
with JSON provenance next to each one. They have **not yet been evaluated**
on Human chr1+.

To rebuild them, or to build other sets, use the full checkpoints in
`models/full/human_mouse_chicken_refseq_splicehuman_seed42_chr1held/`:

```bash
PYTHONPATH=src python scripts/average_topk_checkpoints.py \
  --history-tsv results/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42/per_epoch_validation.tsv \
  --checkpoint-pattern 'models/full/human_mouse_chicken_refseq_splicehuman_seed42_chr1held/epoch_{epoch:03d}.pt' \
  --k 2 3 4 --by ap \
  --output-dir models/averaged/human_mouse_chicken_refseq_splicehuman_seed42_chr1held
# --by val_loss gives vl2/vl3/vl4; --dry-run prints the epoch sets only.
# For a fresh run: --results-json RUN_DIR/results.json (sources default to RUN_DIR/epoch_checkpoints/).
```

To evaluate an average on Human chr1+ the same way as `seed42_final`, use
`scripts/run_human_rodentia_uniann_eval.sh` with a jobs TSV
(`subtag<TAB>checkpoint<TAB>calibration_root`). The `evaluate()` function in
`scripts/run_human_mouse_chicken_splice_human_continue_seeds.sh` shows the
call.
