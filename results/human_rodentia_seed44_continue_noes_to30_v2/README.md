# Human seed-44 continuation through epoch 30

This follow-up completed the failed Human Rodentia seed-44 replicate through
epoch 30. The original run stopped at epoch 7; it was first resumed through
epoch 20 and then resumed again through epoch 30. Early stopping was disabled
for both continuation stages.

The data, seed, model, BF16 arithmetic, dropout `0.1`, peak learning rate
`1e-4`, five-epoch cosine schedule, weight decay `1e-4`, losses, microbatch 4,
and gradient accumulation 2 were unchanged. The learning rate remained at the
post-schedule floor of `1e-5` during epochs 8--30. Human chr1 remained included
in training, matching the other four runs in the five-seed experiment.

## Result

| Checkpoint | Epoch | Validation loss | Mean AP | Donor AP | Acceptor AP | Start AP | Stop AP | Joint-frame AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original selected | 4 | **0.0893** | 0.5768 | 0.9279 | 0.8909 | 0.3319 | **0.1567** | **0.8483** |
| Extended selected | 22 | 0.0975 | **0.5798** | **0.9288** | **0.8975** | **0.3583** | 0.1345 | 0.8397 |
| Extended final | 30 | 0.1115 | 0.5717 | 0.9275 | 0.8930 | 0.3346 | 0.1316 | 0.8717 |

The selected epoch moved from 4 to 22, but validation mean AP improved by only
`0.002936`. The small mean improvement is not uniform: start AP increased by
`0.026467`, while stop AP decreased by `0.022175`. Donor and acceptor AP were
nearly unchanged.

By epoch 30, training loss had fallen to `0.01343`, but validation loss had
risen to `0.11150` and mean AP had fallen to `0.57168`. This is continued
task-specific overfitting, not recovery from insufficient training time.

![Seed-44 continuation through epoch 30](seed44_continuation_to30.png)

## Interpretation

Completing all 30 epochs strengthens the earlier conclusion: patience-3 early
stopping was not the main cause of seed 44's failure. The run never approached
the other seeds' selected validation mean AP range of `0.680--0.697`. The
failure remains concentrated in codon prediction and the joint-frame branch,
while splice-site AP remains normal. Seed 44 should therefore be treated as a
failed replicate rather than a competitive transfer checkpoint.

No new chr1 all-candidate scoring or UniAnn evaluation was run for epochs 22
or 30. This experiment tests the validation trajectory only.

## Files

- `per_epoch_metrics.tsv`: complete epochs 1--30 trajectory, losses, task APs,
  learning rate, gradient probes, and epoch durations.
- `checkpoint_comparison.tsv`: original epoch 4, extended-best epoch 22, and
  final epoch 30 metrics.
- `seed44_continuation_to30.png` and `.pdf`: complete trajectory figure.
- `provenance.json`: source result and checkpoint paths with SHA256 hashes.

Large checkpoints remain outside Git. Regenerate the compact outputs with:

```bash
python scripts/summarize_human_seed44_continuation.py
```
