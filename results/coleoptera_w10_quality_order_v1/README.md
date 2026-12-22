# Label-quality ordering on 10 kb windows (Drosophila, seed 42)

Does it help to show the model high-quality pseudo-labels before low-quality ones?
On 10 kb windows the answer is **no**: random shuffling wins, and feeding the
low-quality windows first costs the most.

This is the 10 kb companion to
[`results/coleoptera_w1_quality_order_lr1e4_v1/`](../coleoptera_w1_quality_order_lr1e4_v1/),
which asked the same question on 1 kb windows from a random initialization, with
five paired seeds per arm, and reached the same conclusion on validation metrics.

![10 kb label-quality ordering](figures/w10_quality_order.png)

## Design

Three arms differ **only** in the order windows are presented within each epoch.
Every arm sees every one of the 32,139 training windows exactly once per epoch, so
this isolates ordering from data selection.

| arm | within-epoch order |
|---|---|
| `shuffle` | i.i.d. shuffle (control) |
| `hq_first` | all high-quality windows, then all low-quality |
| `lq_first` | all low-quality windows, then all high-quality |

A transcript is **high quality** when EviAnn marks its evidence `complete` *and*
its class code is `=` or `k`; the per-window flag is carried in the dataset
manifest. Of 20,674 transcripts, 5,229 are low quality; the 10 kb training split
is 15,312 HQ / 10,179 LQ windows.

Everything else is held fixed:

- **Species / assembly**: *Drosophila melanogaster*, GCF_000001215.4 Release 6.
  (`coleoptera` in the tags names the **beetle protein evidence** EviAnn used to
  build the pseudo-labels, not the species.)
- **Data**: `data/processed/coleoptera_eviann_w10_perisoform_v1`, 10 kb windows,
  5 kb stride, per-isoform. Train 2L/2R/3R/4/Y (32,139 windows), validate 3L
  (5,056), test chrX.
- **Model**: CNN-Mamba-k7, `d_model` 192, `d_state` 64, 8 layers, 4,404,416 shared
  backbone parameters, bf16 AMP, gradient checkpointing.
- **Initialization**: the Human seed-42 checkpoint
  `human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42/chr1held/best_model.pt`
  (epoch 3), weights only — optimizer, scheduler and history start fresh.
- **Schedule**: `configs/droso_coleoptera_w10_perisoform_fixed15_lr1e4_nowarmup.json`
  — lr 1e-4, no warmup, cosine decay over a fixed 15 epochs, no early stopping.
- **Seed**: 42 for all three arms.

Evaluation is the usual pipeline: chrX+ candidate AUPRC → four-state vector
scaling fitted on the 3L validation split → UniAnn pinned at
`08eaf1595faf469069b9fd28a42973b84ce1e27e` with its built-in coding-frame scaling
→ `gffcompare --strict-match`. The chrX reference holds **1,070 loci**.

## Results

All three arms peak at **epoch 1** and get worse for the remaining 14 — the Human
initialization already sits near the best point this schedule reaches, so the
15-epoch cosine run is mostly overfitting. Both checkpoints are reported.

Best epoch (epoch 1), chrX+ locus F1 under strict match:

| | shuffle | hq_first | lq_first |
|---|---|---|---|
| **UniAnn F1** | **72.07** | 71.13 (−0.93) | 69.60 (−2.47) |
| UniAnn predicted loci | 981 | 1,006 | 929 |
| **EviAnn+UniAnn F1** | **84.48** | 84.10 (−0.38) | 83.42 (−1.06) |
| EviAnn+UniAnn predicted loci | 999 | 1,013 | 966 |
| 3L validation mean AP | 0.8742 | 0.8690 | 0.8678 |
| donor / acceptor / start / stop AUPRC | .947 / .940 / .820 / .862 | .947 / .942 / .808 / .855 | .947 / .945 / .815 / .859 |

Epoch 15:

| | shuffle | hq_first | lq_first |
|---|---|---|---|
| UniAnn F1 | 70.43 | 69.02 (−1.41) | 69.54 (−0.90) |
| EviAnn+UniAnn F1 | 79.73 | 79.21 (−0.53) | 79.77 (+0.04) |
| 3L validation mean AP | 0.8069 | 0.8031 | 0.8075 |

## Reading this

**The hypothesis is refuted.** HQ-first was supposed to beat the shuffled control;
it does not, at either checkpoint.

**Only one gap is larger than run-to-run noise.** With one seed per arm, the
reference for noise is the 1 kb five-seed sweeps, where best-epoch UniAnn F1 has a
seed SD of 0.60 (random init) to 0.88 (Human init). Against the stricter 0.88,
`shuffle − lq_first` = 2.47 F1 is about three SDs and is probably real, while
`shuffle − hq_first` = 0.93 F1 is about one SD and should be read as a tie.

**The effect is locus-level, not site-level.** Candidate AUPRC spreads at most
0.013 across arms on any of the four site tasks (panel c). Ordering does not
change how well the model finds donors, acceptors, starts or stops — it changes
how those sites get assembled into whole gene models.

**Caveat worth stating plainly.** Under a Human initialization the training seed
controls *batch order and nothing else* — every parameter comes from the
checkpoint. Batch order is exactly what these three arms manipulate, so a
single-seed design cannot fully separate an ordering effect from seed noise. The
1 kb experiment, with five paired seeds per arm, is the stronger evidence: shuffle
has the highest best-epoch validation mean AP in all five pairs. That experiment
reports validation metrics only — its locus F1 has not been evaluated — so the
locus-level numbers here are the only ones available for this question.

**10 kb is worse than 1 kb here.** Seed 42 at 1 kb reaches UniAnn 75.12 /
EviAnn+UniAnn 85.04, about 3 F1 above the best 10 kb arm.

## Timing

Training took 19.7–23.5 h per arm on an RTX A4500 (epochs 1–3 ran 2.1–2.4 h while
the GPU was shared, epochs 6–15 settled at 1.31–1.33 h). Evaluating both
checkpoints added about 45 min per arm. The three arms ran back to back,
2026-12-15 15:38 through 2026-12-18 11:13.

## Files

| path | what |
|---|---|
| `summary.tsv` | all three arms × both checkpoints, one row each |
| `figures/w10_quality_order.{png,pdf}` | the figure above |
| `training_logs/<arm>_training_log.txt` | per-epoch losses and validation AP |
| `queue.sh` | the script that ran the three arms |
| `<arm>.log`, `queue.log` | full stdout of training and evaluation |
| `../coleoptera_w10_perisoform_lr1e4_nowarmup_init_hmcsplicehuman_<arm>_v1/` | per-arm sweep tables, calibration and vector scaling |

Rebuild the figure with:

```bash
python scripts/plot_w10_quality_order.py
```

It reads `training_logs/` and the per-arm `per_seed.tsv`, so it works from a
fresh clone without the run directories.
