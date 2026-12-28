# Human Rodentia five-seed training at 1e-4

This experiment trained five CNN--Mamba models from scratch with seeds 42--46.
The training labels are the Rodentia-evidence EviAnn annotation, chromosome 1
is included in training, and checkpoint selection uses the unchanged RefSeq
validation set. All runs use a peak learning rate of `1e-4`, weight decay
`1e-4`, BF16, dropout `0.1`, a five-epoch cosine schedule, and early stopping
with patience 3.

## Results

| Seed | Best epoch | Stop epoch | Best validation mean AP | chr1 donor | chr1 acceptor | chr1 start | chr1 stop | chr1 mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 7 | 10 | 0.6888 | 0.8643 | 0.8277 | 0.4091 | 0.3569 | 0.6145 |
| 43 | 9 | 12 | **0.6973** | 0.8638 | **0.8317** | 0.4219 | **0.3869** | **0.6261** |
| 44 | 4 | 7 | 0.5768 | 0.8671 | 0.8191 | 0.2775 | 0.1601 | 0.5309 |
| 45 | 5 | 8 | 0.6804 | 0.8545 | 0.8129 | 0.3697 | 0.3563 | 0.5983 |
| 46 | 17 | 20 | 0.6865 | **0.8811** | 0.8279 | **0.4294** | 0.3573 | 0.6239 |

Across seeds, chr1 four-task mean AUPRC is `0.5988 +/- 0.0395` (sample
standard deviation), with a range of `0.5309--0.6261`.

![Five-seed comparison](five_seed_comparison.png)

## Why seed 44 is poor

The failure is localized mainly to codon prediction, not to splice-site
prediction or a bad candidate set. On chr1, seed 44 donor AUPRC is 0.8671,
slightly above the other-seed median of 0.8640, and acceptor AUPRC is only
0.0087 below the other-seed median. In contrast, start and stop AUPRC are
lower than the other-seed medians by 0.1380 and 0.1971, respectively.

The RefSeq validation trajectory shows the same pattern. At seed 44's selected
epoch 4, donor and acceptor AP are 0.9278 and 0.8907, but start and stop AP are
only 0.3319 and 0.1567. Its validation loss is 0.0893, compared with about
0.022 for seeds 42, 43, and 45 at their selected epochs. Most of this excess
comes from the four-state auxiliary branch: seed 44 joint-frame validation
loss is 0.8509, versus about 0.19 for those three runs. Joint-frame AP remains
0.8478, so the unusually high loss is consistent with badly calibrated,
overconfident errors rather than a complete loss of ranking information.

All runs use exactly the same windows, labels, split, and evaluation. The seed
changes parameter initialization, training-window order, and dropout masks;
BF16/CUDA execution may add further numerical nondeterminism. The evidence
therefore supports a seed-dependent optimization failure in the codon and
joint-frame branches. It does not support data corruption or a global
backbone failure, because splice-site AP remains normal and the candidate
counts are identical.

Early stopping was initially a plausible confound because seed 46 recovered
at epochs 15--17. The direct follow-up has now resumed seed 44 through the full
30 epochs with early stopping disabled. Its best validation mean AP increased
only from 0.5768 at epoch 4 to 0.5798 at epoch 22, while stop-codon AP decreased
from 0.1567 to 0.1345. It remained far below the other four seeds. Early
stopping therefore changed the selected epoch slightly but was not the primary
cause of seed 44's failure. See
`../human_rodentia_seed44_continue_noes_to30_v2/` for the complete trajectory
and `../human_rodentia_seed44_continue_noes_to20_v1/` for the earlier interim
report.
A controlled dropout or deterministic-training experiment is still useful to
separate initialization/data-order effects from dropout and CUDA noise.

Large checkpoints and chromosome score arrays are intentionally excluded from
Git. `provenance.json` records the path, selected epoch, and SHA256 of every
best checkpoint and source result file.

## Files

- `per_seed_summary.tsv`: selected epoch, validation metrics, chr1 metrics,
  elapsed time, and checkpoint SHA256.
- `per_epoch_metrics.tsv`: complete validation trajectory and gradient probes.
- `seed_statistics.tsv`: across-seed summary statistics.
- `five_seed_comparison.png` and `.pdf`: validation convergence and chr1 task
  comparison.
- `provenance.json`: source paths and hashes.

Regenerate the compact outputs with:

```bash
python scripts/summarize_human_five_seed.py
```
