# Old Dmel data vs current Coleoptera data (Dec 2026)

Question: why do Dmel models initialized from Human checkpoints train and score worse than they used to?

All runs: 10 kb windows, chrX in training (chrxtrain), seed 42, chrX+ evaluated against the 1,070-locus
FlyBase/RefSeq reference with vector scaling, UniAnn `08eaf15`, `gffcompare --strict-match`.
Cybertron runs (current data) are reported by the other server and not reproduced here.

| Run | Data | Init | Recipe | Best epoch | val AP | UniAnn F1 | EviAnn+UniAnn F1 |
|---|---|---|---|---|---|---|---|
| old run | old | Human-only ep10 | old (FP32, 30-ep cosine, early stop) | 12 | 0.916 | 77.1 | 90.1 |
| old run, random init | old | random | old | - | 0.919 | 80.0 | 90.3 |
| `droso_old_eviann_w10_lr3e4_init_humanonly_v1` | old | Human-only ep10 | cybertron recipe, 15 ep | 10 | 0.9152 | 77.9 (epoch 15: 78.8) | 89.4 (epoch 15: 89.4) |
| `droso_old_eviann_w10_lr3e4_init_hmcsplicehuman_8ep_v1` | old | H+M+C seed 42 | cybertron recipe, 8 of 15 | 8 | 0.9084 | 77.3 | 89.3 |
| cybertron | current | Human-only ep10 | cybertron recipe | 6 | 0.8945 | 70.15 | 84.05 |
| cybertron | current | random | cybertron recipe | 8 | 0.886 | 69.12 | 83.93 |
| this repo, 1e-4 arm | current | H+M+C seed 42 | 10 kb nowarmup | 1 | - | 72.1 | 84.5 |

Cybertron recipe: lr 3e-4, cosine over 15 epochs, warmup 1 step, bf16, dropout 0, effective batch 8, no early stop.
Old and current data differ in the EviAnn label file, the window policy (union vs per-isoform) and the
validation windows (5,859 vs 5,056), so val AP is not strictly comparable; chrX F1 is.

## Findings
- Same Human-only checkpoint, same recipe, only the data changed: UniAnn F1 70.2 -> 77.9. The data, not the
  training recipe or the Human initialization, explains the regression.
- Random vs Human-only init on the current data differ by about one F1 point; on the old data random init
  was better (80.0 vs 77.1). Human pretraining is not the cause.
- H+M+C init on the old data climbs like the Human-only init (val AP 0.892 -> 0.908 over 8 epochs, val loss
  flat at 0.011-0.013). The H+M+C checkpoint is not the problem.
- `hmc_zeroshot_dmel_chrx_v1`: H+M+C seed 42, no Dmel training, Human-fitted vector scaling: chrX AUPRC
  donor .812 acceptor .807 start .583 stop .684; UniAnn F1 41.4 (780 loci), EviAnn+UniAnn 77.7 (current
  Coleoptera EviAnn in the union). Splice sites transfer partly; start/stop have to be learned.
- EviAnn alone on chrX+ against the same 1,070 loci: old labels 963 loci, Sn 81.9 / Pr 90.8, 876 matched;
  current Coleoptera labels 740 loci, Sn 62.3 / Pr 89.9, 667 matched. The current labels miss 31% of the real genes.

## Caveats
- Single seed everywhere. The 8-epoch run stops with the cosine schedule half done.
- The old and current data differ in labels and window policy together; the label-only isolation is a separate run.
- `last_epoch/per_seed.tsv` copies the best-epoch val AP; the real epoch-15 value of the Human-only run is 0.9065.
- `chrX_plus_EviAnn_CDS.gff` for the old-label runs was regenerated from the old EviAnn file (sha256
  `cde1eabe9154fd05ae0e844d62bd70ffea530512db0eb47f0692bac062385d43`), which matches the old data manifest.
