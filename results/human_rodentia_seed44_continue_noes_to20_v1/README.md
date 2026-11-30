# Human seed-44 continuation without early stopping

This diagnostic resumed the Human Rodentia seed-44 run from its epoch-7
`last_model.pt` and continued through epoch 20. Early stopping was disabled;
the data, seed, model, BF16 arithmetic, dropout `0.1`, peak learning rate
`1e-4`, five-epoch schedule, weight decay `1e-4`, losses, batch size, and
gradient accumulation were unchanged. Epochs 1--7 in the continued history
were checked against the original run.

## Result

| Checkpoint | Epoch | Validation loss | Mean AP | Donor AP | Acceptor AP | Start AP | Stop AP | Joint-frame AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original selected | 4 | 0.0893 | 0.5768 | 0.9279 | 0.8909 | 0.3319 | **0.1567** | **0.8483** |
| Extended selected | 15 | **0.0859** | **0.5781** | **0.9282** | 0.8910 | **0.3578** | 0.1355 | 0.8230 |
| Extended final | 20 | 0.0978 | 0.5731 | 0.9277 | **0.8954** | 0.3526 | 0.1166 | 0.8318 |

The extended selection improved four-task mean AP by only `0.001262`. Start
AP increased by `0.025911`, but stop AP decreased by `0.021175`; donor and
acceptor were effectively unchanged. The selected checkpoint is therefore
not a uniform four-task improvement. It is selected only because the
arithmetic mean slightly favors the start gain over the stop loss.

![Seed-44 continuation](seed44_continuation.png)

## Interpretation

This experiment rules out patience-3 early stopping as the main explanation
for seed 44. Training for 13 additional epochs did not approach the other
seeds' best validation mean AP (`0.680--0.697`). Training loss continued to
fall, while validation mean AP fluctuated in the same narrow low range and
fell after epoch 15. This is consistent with task-specific overfitting rather
than insufficient training time.

The failure remains concentrated in codon prediction and the four-state
auxiliary branch. At epoch 15, joint-frame validation loss was still `0.816`
and joint-frame AP had fallen by `0.0253` relative to epoch 4. The normal
splice-site AP excludes a global candidate-set or backbone failure. The most
likely interpretation is a seed-dependent multi-task optimization and
calibration failure involving the codon/joint-frame branches. Continuing at
the post-schedule learning-rate floor (`1e-5`) did not escape that basin.

The gradient probes contain isolated spikes but no persistent divergence
unique to the recovery period, so they do not support gradient explosion as
a sufficient explanation. This continuation also does not identify whether
initialization, data order, dropout masks, or CUDA/BF16 nondeterminism is the
specific random component responsible.

For model selection, four-task mean AP should not be interpreted as meaning
that every task improved. A safer policy for this project is to maximize the
primary score subject to a per-task floor, or use downstream Gap-locus F1,
and report all four APs. Under a rule requiring no task to regress, epoch 15
would not replace epoch 4. For the five-seed transfer experiment, this seed
should be treated as a failed replicate rather than a current-best model.

No chr1 all-candidate scoring or UniAnn evaluation was run for the extended
checkpoint; this experiment tests the validation trajectory only.

## Files

- `per_epoch_metrics.tsv`: epochs 1--20, task APs, losses, learning rate, and
  shared-backbone gradient probes.
- `checkpoint_comparison.tsv`: original selected, extended selected, and
  final-epoch metrics.
- `seed44_continuation.png` and `.pdf`: complete trajectory.
- `provenance.json`: source result and checkpoint paths with SHA256 hashes.

Large checkpoints remain outside Git. Regenerate the compact outputs with:

```bash
python scripts/summarize_human_seed44_continuation.py
```
