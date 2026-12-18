# Coleoptera W1 label-quality ordering at lr 1e-4

This experiment tests whether presenting high-quality (`hq`) or low-quality (`lq`) training windows first changes optimization relative to the ordinary shuffled loader. It uses 1 kb per-isoform windows and five paired random seeds per arm.

## Result

| Training order | Best 3L validation mean AP | Epoch-15 3L validation mean AP | Paired delta vs. shuffle, best | Paired delta vs. shuffle, epoch 15 |
|---|---:|---:|---:|---:|
| shuffle | 0.8932 ± 0.0040 | 0.8467 ± 0.0085 | — | — |
| HQ first | 0.8847 ± 0.0066 | 0.8077 ± 0.0047 | -0.0085 ± 0.0047 | -0.0390 ± 0.0080 |
| LQ first | 0.8844 ± 0.0081 | 0.8438 ± 0.0035 | -0.0088 ± 0.0087 | -0.0029 ± 0.0067 |

Values are mean ± sample SD over seeds 42–46. Deltas are computed within seed before summarization. Shuffle has the highest best-epoch validation mean AP in all five paired seeds. By epoch 15, LQ-first is close to shuffle, while HQ-first has fallen substantially further.

These are **3L validation metrics only**. UniAnn inference and strict locus-level F1 were not evaluated, so this experiment alone does not establish the final annotation-quality winner.

![Paired validation results](quality_order_validation.png)

## Configuration and provenance

- Training revision: `05c4c08726c81f34651592394116f4560d52ef9b`; the quality-order implementation and these results were subsequently ported to `main`
- Arms: `shuffle`, `hq_first`, `lq_first`
- Seeds: 42, 43, 44, 45, 46 (15 completed runs)
- Optimizer schedule: peak lr `1e-4`, 15 fixed epochs, 200 warmup steps, cosine scheduler over 15 epochs
- Runtime settings: micro-batch 80, gradient accumulation 1, bf16, dropout 0, gradient checkpointing enabled
- Regime: `chrxtrain`, random initialization
- Training input: 109,493 windows; quality sidecar has 77,113 HQ and 32,380 LQ windows
- Effective `chrxtrain` loader: 139,195 windows; 98,973 HQ and 40,222 LQ after train and test windows are combined by this regime
- Data split manifest MD5: `50f70dc6ce77d3aa10e03e8056fa25f0`
- Total wall time: 42:04:40; each run took about 2:48; no OOM, NaN, infinity, or failed run was observed

The per-seed selected top-2, top-3, and top-4 checkpoint epochs are recorded in [`per_seed.tsv`](per_seed.tsv). The aggregate metrics and paired deltas are in [`summary.tsv`](summary.tsv).

## Reproduction

Run the full sweep from the repository root:

```bash
bash scripts/run_w1_quality_order_ab_lr1e4.sh | tee w1_quality_order.log
```

Regenerate the figure:

```bash
python scripts/plot_w1_quality_order.py
```

The portable checkpoint archive is intentionally not tracked by Git. The local archive is `w1_quality_order_checkpoints.tar` (MD5 `9dd17544d2147ccd1f6303e953bd9605`).
