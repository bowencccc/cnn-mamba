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

## Dynamic top-k: fixed top-2, add the 3rd and 4th only if they are close

Rule (`--dynamic` in `scripts/average_topk_checkpoints.py`; validation numbers only):

1. Rank the epochs by validation mean AP, highest first (ties: earlier epoch).
2. Always take the top 2.
3. Add the 3rd-ranked epoch if `AP(top-1) − AP(3rd) ≤ tol3`.
4. Only if the 3rd was added, add the 4th-ranked epoch if `AP(top-1) − AP(4th) ≤ tol4`.
5. Average the chosen epochs with equal weights. The output is named
   `dyn_apK_epochs_….pt`, and `dynamic_selection.json` records every gap and decision.

Because the chosen epochs are always a prefix of the same ranking, the dynamic
result is always exactly one of ap2, ap3 or ap4; the rule only decides which
one to use. Evaluating ap2/ap3/ap4 once therefore also covers the dynamic choice.

The gap is always measured against the top-1 epoch, not the previous one, so a
slow slide across several epochs cannot pull in a poor checkpoint one small step
at a time. Defaults: **tol3 = 0.02, tol4 = 0.005** (absolute val-mean-AP units).

Why these defaults: a backtest of the 15 Dmel runs (3 LRs × 5 seeds, chrX+ strict
locus F1, means over the 15 runs):

| selection | runs that chose 2 / 3 / 4 epochs | UniAnn F1 | EviAnn+UniAnn F1 |
|---|---|---|---|
| single best checkpoint | — | 75.87 | 84.96 |
| fixed ap2 | 15 / 0 / 0 | 78.02 | 85.72 |
| fixed ap3 | 0 / 15 / 0 | 78.56 | 86.07 |
| fixed ap4 | 0 / 0 / 15 | 78.50 | 86.05 |
| dynamic, tol3 0.02, tol4 0.005 (default) | 0 / 12 / 3 | 78.55 | 86.05 |
| dynamic, tol3 0.005, tol4 0.005 | 6 / 6 / 3 | 78.32 | 85.89 |
| dynamic, tol3 0.003, tol4 0.003 | 12 / 3 / 0 | 78.12 | 85.79 |

- Adding the 3rd epoch raised both F1s in 14 of 15 runs, including runs whose
  3rd epoch was 0.015 AP below top-1. A tight tol3 only drops runs back to
  ap2 and loses about 0.2–0.4 F1, so tol3 is deliberately loose.
- Adding the 4th epoch raised UniAnn F1 in 3/15 runs and EviAnn+UniAnn F1 in
  5/15. Its AP gap did not predict whether it would help, so tol4 is strict:
  the 4th is added only when it is practically tied with the best epoch.
- On Dmel the dynamic rule matches fixed ap3 within 0.02 F1. Differences
  below about 0.1 F1 are seed noise at n = 15.
- Caveat: these tolerances were picked by looking at chrX results, the
  evaluated chromosome, on 15 runs. Treat them as a sensible default, not a
  tuned optimum.
- The tolerances are in absolute AP. Dmel validation AP is about 0.89–0.91, Human
  about 0.71. For a dataset with a different AP level or noisier epochs, check
  the per-epoch gaps first with `--dry-run`.

Human+mouse+chicken seed 42 (AP 3: 0.7135, 5: 0.7118, 2: 0.7090, 6: 0.7023):
the 3rd-ranked epoch (2) has gap 0.0045 ≤ 0.02, so it is added; the 4th (6) has
gap 0.0113 > 0.005, so it is not. The dynamic choice is ap3 = epochs 2, 3, 5,
the same weights as `models/averaged/.../ap3_epochs_02_03_05.pt`.

## Runbook: running it on another server

### 0. Get the code and checkpoints

```bash
git clone https://github.com/bowencccc/cnn-mamba.git   # or: git pull
cd cnn-mamba && git checkout belief-probe-v1
export PYTHONPATH=$PWD/src
PY=python          # an env with torch, as in the cnn_mamba_k7 environment
```

Seed-42 Human+mouse+chicken files in the repo:
- `models/full/human_mouse_chicken_refseq_splicehuman_seed42_chr1held/epoch_00{1..6}.pt`
  are the full per-epoch checkpoints, used as averaging sources.
- `results/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42/per_epoch_validation.tsv`
  holds the per-epoch validation AP and loss.
- `models/averaged/human_mouse_chicken_refseq_splicehuman_seed42_chr1held/ap{2,3,4}_*.pt`
  are the averages, already built.

### 1. Look at the epoch ranking (no files written)

```bash
H=results/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42/per_epoch_validation.tsv
C='models/full/human_mouse_chicken_refseq_splicehuman_seed42_chr1held/epoch_{epoch:03d}.pt'
$PY scripts/average_topk_checkpoints.py --history-tsv $H --k 2 3 4 --dry-run
$PY scripts/average_topk_checkpoints.py --history-tsv $H --dynamic --dry-run
```

### 2. Build the averaged checkpoints

```bash
OUT=models/averaged/human_mouse_chicken_refseq_splicehuman_seed42_chr1held
$PY scripts/average_topk_checkpoints.py --history-tsv $H --checkpoint-pattern "$C" --k 2 3 4 --output-dir $OUT
$PY scripts/average_topk_checkpoints.py --history-tsv $H --checkpoint-pattern "$C" --dynamic --output-dir $OUT
# custom tolerances: --dynamic --add-tolerance 0.01 0.003
```

For a run you train yourself, point at its own history; sources then default to
`RUN_DIR/epoch_checkpoints/epoch_NNN.pt`:
`--results-json runs/.../RUN_DIR/results.json`. Training must keep per-epoch
checkpoints; `cnn_mamba.train` always writes them to `epoch_checkpoints/`.

### 3. Evaluate on Human chr1+ (same pipeline as `seed42_final`)

Inputs that are not in git; copy them from the original server (all under `/zfs/bchen103` there):

| path in the repo | size | what |
|---|---|---|
| `data/raw/human_grch38.fa` (+ `.fai`) | 2.1 GB | GRCh38.p14 genome |
| `data/processed/human_chr1_plus_eval_v1/` | 161 MB | chr1 FASTA, RefSeq chr1+ CDS reference, Rodentia EviAnn chr1+ CDS |
| `data/processed/human_refseq_w10_split42/` (`val/` is used) | 640 MB val | windows for fitting vector scaling |
| a git clone of UniAnn with an `origin` remote | — | `UNIANN_LATEST_ROOT`, default `~/UniAnn-latest`; the script checks out `UNIANN_BRANCH` and builds it (`install.sh`) |
| `gffcompare`, `gffread` on `PATH` | — | strict locus comparison |

```bash
TAG=human_hmc_seed42_averaging_v1
CAL=$PWD/data/processed/human_refseq_w10_split42
mkdir -p results/$TAG
# ap*.pt only: dyn_apK is identical to one apK, so it is not evaluated twice
for f in $OUT/ap*.pt; do n=$(basename $f .pt); printf '%s\t%s\t%s\n' "$n" "$PWD/$f" "$CAL"; done > results/$TAG/jobs.tsv
JOBS_TSV=results/$TAG/jobs.tsv OUTPUT_TAG=$TAG \
  UNIANN_BRANCH=08eaf1595faf469069b9fd28a42973b84ce1e27e CNN_MAMBA_PYTHON=$PY \
  scripts/run_human_rodentia_uniann_eval.sh > results/$TAG/eval.log 2>&1
```

Each checkpoint takes about 3 h on one RTX A4500 (most of it scoring chr1 and
UniAnn). Finished checkpoints are skipped on a rerun. Scores go to
`artifacts/scores/$TAG/` (set `CNN_MAMBA_SCORES_ROOT` to put them on another disk).

Results per checkpoint `n`:
- `artifacts/scores/$TAG/n/chr1/candidate_auprc.tsv`: site AUPRC.
- `work/uniann/$TAG/n/chr1/vector_uniann_builtin_header/locus_metrics.tsv`:
  strict locus F1, UniAnn and EviAnn+UniAnn.

### 4. Compare against the single best checkpoint

Baseline is epoch 3 = `best_model.pt`. Its numbers are in
`results/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42_final/{candidate_auprc,locus_metrics}.tsv`:
UniAnn F1 40.8, EviAnn+UniAnn F1 80.4, AUPRC donor 0.856, acceptor 0.830,
start 0.370, stop 0.368. Report each average as a change from these numbers.
Note that this is one seed, so a difference of under about 1 F1 is not
conclusive by itself.

### Dmel equivalent

For the Dmel 1 kb sweeps, `scripts/run_checkpoint_average_strategies.sh`
(`STRATEGIES="ap2 ap3 ap4"`) builds the averages and evaluates them with
`scripts/run_gap_selection_eval.sh` (vector scaling on 3L, chrX+ UniAnn,
strict gffcompare). For a dynamic average of a Dmel run, build it with
`average_topk_checkpoints.py --results-json runs/<sweep>/seed<S>/chrxtrain/w1/results.json --dynamic`
and pass it to `run_gap_selection_eval.sh` through `JOBS_TSV`
(`subtag<TAB>checkpoint`).
