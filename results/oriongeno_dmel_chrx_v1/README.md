# OrionGeno baseline on Dmel chrX+ (2026-11-29)

This compares OrionGeno, an external ab initio model, with this project's model
on the strict chrX+ evaluation used for every Dmel UniAnn result. Everything
below the OrionGeno inference step is shared with that evaluation:

- Reference: `/zfs/bchen103/raw/uniann_ref/NC_004354.4.p.CDS.uniq.gtf`, which
  has 1,070 gffcompare loci.
- EviAnn: `data/processed/coleoptera_eviann_v1/chrX_plus_EviAnn_CDS.gff`.
- Comparison: `gffread -M` followed by `gffcompare --strict-match -e 0`.
- Union and gap-locus metrics come from the helpers in
  `cnn_mamba.uniann_evaluate`, through `scripts/evaluate_external_annotation.py`.

## Results (chrX+, locus level)

| Method | Alone Sn / Pr / F1 | Predicted loci | EviAnn+X Sn / Pr / F1 | Gap loci recovered | Gap P / S / F1 |
|---|---|---:|---|---:|---|
| EviAnn alone | 62.3 / 89.9 / 73.6 | 740 | — | — | — |
| OrionGeno, Arthopoda v1.0.2, Dmel species conditioning | 78.2 / 75.6 / 76.9 | 1,107 | 84.9 / 82.9 / 83.9 | 252 / 403 | 0.228 / 0.625 / 0.334 |
| OrionGeno, Arthopoda v1.0.2, no species conditioning | 78.1 / 75.4 / 76.7 | 1,109 | 84.8 / 82.7 / 83.7 | 251 / 403 | 0.226 / 0.623 / 0.332 |
| CNN-Mamba + UniAnn, promoted w20 | 72.9 / 76.4 / 74.6 | — | 82.7 / 86.2 / 84.4 | — | — |
| CNN-Mamba + UniAnn, w1 seed45 epoch 6 | 74.1 / 76.9 / 75.5 | 1,031 | 84.4 / 86.7 / 85.5 | 237 / 403 | 0.230 / 0.588 / 0.331 |
| CNN-Mamba + UniAnn, w1 logit average | 78.2 / 81.4 / 79.8 | 1,028 | 84.4 / 87.1 / 85.7 | 237 / 403 | 0.231 / 0.588 / 0.331 |

### Findings

- **Each method alone.**
  - OrionGeno has higher sensitivity than the single-seed CNN-Mamba models but
    lower precision. It predicts more loci (1,107) and has more novel loci
    (44 vs about 20).
  - The CNN-Mamba logit average matches OrionGeno's sensitivity (78.2) and has
    higher precision (81.4 vs 75.6).
- **Merged with EviAnn.**
  - OrionGeno recovers slightly more EviAnn-missing loci than CNN-Mamba (252 vs
    237), at the same gap precision.
  - However, the union drops 11 of EviAnn's 667 exact matches; CNN-Mamba drops
    only 1. The likely cause is that `gffread -M` discards an EviAnn transcript
    when an OrionGeno transcript with the same intron chain but a wider span
    contains it.
  - As a result, the EviAnn+OrionGeno union is about 4 points less precise
    than EviAnn+CNN-Mamba.

## Caveats on comparability

- **OrionGeno training data.** OrionGeno is trained on clean RefSeq-style
  annotation from many arthropods, including dozens of *Drosophila* species
  (its species-embedding table has many of them). The handoff notes that the
  paper keeps test species out of training. Close relatives of Dmel are still
  in its training data.
- **CNN-Mamba training data.** The CNN-Mamba rows are trained only on
  Coleoptera-evidence EviAnn pseudo-labels, with chrX included in training
  ("chrxtrain"). Those chrX labels are pseudo-labels, not RefSeq.
- **Strands.** OrionGeno annotated both strands. Only the plus strand is
  scored, as in every other chrX+ result.

## OrionGeno setup notes

- **Location.** The code is at `/zfs/bchen103/external/OrionGeno` (v1.0.2,
  commit 59eab4f). Its env is the conda env at `.conda-envs/oriongeno`
  (Python 3.10.18, torch 2.7.0+cu126). The weights are under `weights/`.
- **Species-conditioning bug in the public release.** The 1.0.2 code defaults
  `species_injection` to `projected_gain`. The v1.0.2 checkpoints were trained
  with raw additive injection and contain no `species_projector` weights.
  Passing `--species-name` therefore adds a randomly initialised projection.
  The log reports this as "newly initialized".
- **Workaround.** `weights/v1.0.2/Arthopoda_additive/` is a copy of the
  checkpoint whose config sets only `species_injection: additive`, the value
  the 1.1.2 configs use. With this copy every weight loads. The run without
  conditioning uses the original config. When no species embedding is
  passed, the uninitialised projector returns None and is never applied.
- **Newer checkpoints.** The 1.1.2 Invertebrate/Vertebrate checkpoints need
  code that is not released yet (dual gene decoder, gene tracks, learned
  filter), so they were not run.
- **Run settings.** Length 640,000, flank 40,000, batch size 2, sharing the GPU
  with Human training. Each run took about 4 minutes for the 23.5 Mb chrX.

Outputs are in `work/oriongeno/dmel_chrX/`: the raw GTFs, `eval_species/` and
`eval_nospecies/`.

## Converter check

As a check, `scripts/evaluate_external_annotation.py` was run with the EviAnn
GFF itself as the prediction. It reproduces the pipeline's EviAnn baseline
exactly: 62.3 / 89.9 with 740 predicted loci.

## Commands

```bash
O=/zfs/bchen103/external/OrionGeno
$O/.conda-envs/oriongeno/bin/python $O/main.py \
  --genome /zfs/bchen103/raw/uniann_ref/dmel_chrX.fa \
  --output work/oriongeno/dmel_chrX/oriongeno_arthopoda_v1.0.2_species.gtf \
  --checkpoint $O/weights/v1.0.2/Arthopoda_additive \
  --length 640000 --flank 40000 --batch-size 2 --hmm-decode-batch auto \
  --output-gene True --output-repeat False --species-name Drosophila_melanogaster

PYTHONPATH=src python scripts/evaluate_external_annotation.py \
  --prediction work/oriongeno/dmel_chrX/oriongeno_arthopoda_v1.0.2_species.gtf \
  --chrom NC_004354.4 --fasta /zfs/bchen103/raw/uniann_ref/dmel_chrX.fa \
  --reference-gtf /zfs/bchen103/raw/uniann_ref/NC_004354.4.p.CDS.uniq.gtf \
  --eviann-gff data/processed/coleoptera_eviann_v1/chrX_plus_EviAnn_CDS.gff \
  --uniann-root ~/UniAnn-latest --output-dir work/oriongeno/dmel_chrX/eval_species \
  --label OrionGeno
```
