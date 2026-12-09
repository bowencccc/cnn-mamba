# OrionGeno baseline on Human chr1+ (2026-11-30)

This uses the same chr1+ strict evaluation as
`results/human_rodentia_uniann_eval_v1`:

- Reference: `data/processed/human_chr1_plus_eval_v1/NC_000001.11.p.CDS.uniq.gtf`,
  with 4,645 transcripts in 1,027 loci.
- EviAnn: the Rodentia-evidence pseudo-labels (`chr1_plus_EviAnn_rodentia_CDS.gff`).
- Comparison: `gffcompare --strict-match -e 0`.

OrionGeno output is scored with `scripts/evaluate_external_annotation.py`. That
script was validated on Dmel, where it reproduces the pipeline's EviAnn
baseline exactly; here it reproduces the EviAnn row exactly as well.

The OrionGeno checkpoint is Mammalia v1.0.2. Species conditioning is
`Homo_sapiens`, applied through the `species_injection: additive` config copy
in `weights/v1.0.2/Mammalia_additive`. The reason for the copy is in
`results/oriongeno_dmel_chrx_v1/README.md`. Run settings: length 640,000, flank
40,000, batch size 2. The run took 32 minutes for the whole chr1, both strands,
on an A4500 shared with training.

## Strict locus results (1,027 reference loci)

| Method | Sn | Pr | F1 | Matched / predicted | Gap loci recovered (of 165) | Gap Pr / Sn |
|---|---:|---:|---:|---:|---:|---|
| Rodentia EviAnn only | 83.9 | 83.5 | 83.70 | 862 / 1,026 | — | — |
| **OrionGeno alone** | **81.0** | **71.1** | **75.73** | 832 / 1,174 | — | — |
| **EviAnn + OrionGeno** | **90.7** | 75.0 | 82.11 | 931 / 1,234 | **76** | 6.5% / 46.1% |
| OrionGeno alone, no species conditioning | 81.0 | 72.2 | 76.35 | 832 / 1,156 | — | — |
| EviAnn + OrionGeno, no species conditioning | 90.7 | 76.1 | 82.76 | 932 / 1,218 | 77 | 6.7% / 46.7% |
| CNN-Mamba homelab, UniAnn alone | 40.5 | 38.5 | 39.47 | 416 / 1,082 | — | — |
| CNN-Mamba homelab, EviAnn + UniAnn | 87.2 | 74.0 | 80.06 | 896 / 1,179 | 36 | 3.3% / 21.8% |
| CNN-Mamba perisoform_all, EviAnn + UniAnn | 86.6 | 77.4 | 81.74 | 889 / 1,119 | 29 | 3.1% / 17.6% |

The CNN-Mamba models were trained with chr1 included, so their rows are not
held-out results. The Human genome was not part of OrionGeno's training.

## Findings

- **OrionGeno alone vs CNN-Mamba + UniAnn.** On Human, OrionGeno alone reaches
  about twice the locus F1 of CNN-Mamba + UniAnn (75.7 vs 39.5). On Dmel the
  two are about equal (76.9 vs 75.5–79.8). The Human gap is therefore specific
  to this species and is not a pipeline artifact.
- **Gap loci.** OrionGeno recovers about twice as many EviAnn-missing loci (76
  vs 36). Its gap precision is still low (6.5%) because it predicts 160 novel
  loci, which gffcompare counts as precision errors.
- **EviAnn matches lost in the union.** Of EviAnn's 862 exact matches, the
  union with OrionGeno keeps 855 and the union with CNN-Mamba keeps 860.
- **What explains the gap.** OrionGeno differs from CNN-Mamba in several ways:
  a context of 640 kb + 2 × 40 kb flank versus 10 kb windows, clean
  multi-species RefSeq supervision, and a fixed gene-structure HMM. This result
  alone cannot separate their effects. The RefSeq-label ceiling arm
  (`results/human_union_label_ceiling_v1`) isolates the label factor.

## Stratified by reference locus span (2026-11-30)

Produced by `scripts/stratify_locus_accuracy.py`; the full table is in
`stratified_by_span.tsv`. Span is the CDS start-to-stop distance of the
reference locus. The totals reproduce the gffcompare Sn and Pr exactly.
The Dmel table, for contrast, is in
`results/oriongeno_dmel_chrx_v1/stratified_by_span.tsv`.

**Locus Sn** (number of reference loci in brackets):

| Method | <10 kb (374) | 10–30 kb (277) | 30–100 kb (264) | ≥100 kb (112) |
|---|---:|---:|---:|---:|
| EviAnn | 77.0 | 87.4 | 88.6 | 87.5 |
| OrionGeno | 81.0 | 84.8 | 83.3 | 66.1 |
| homelab UniAnn | 57.2 | 44.8 | 26.9 | 6.2 |
| perisoform_all UniAnn | 52.1 | 44.0 | 29.9 | 7.1 |

**Gap loci recovered** (loci that EviAnn misses):

| | <10 kb | 10–30 kb | 30–100 kb | ≥100 kb |
|---|---:|---:|---:|---:|
| Gap loci | 86 | 35 | 30 | 14 |
| EviAnn+OrionGeno | 38 | 18 | 15 | 5 |
| EviAnn+homelab | 30 | 6 | 0 | 0 |

For contrast, on Dmel chrX+ the CNN-Mamba logit average matches OrionGeno on
short genes: 81.1 vs 81.0 for <10 kb, which covers 942 of 1,070 loci. Both
fall to about 40 at 30–100 kb.

### Findings

- **Span trend.** CNN-Mamba + UniAnn Sn falls steadily as span grows: 57, 45,
  27 and 6. OrionGeno stays at 81–85 up to 100 kb.
- **Gap-locus recovery.** homelab recovers no gap locus longer than 30 kb.
  OrionGeno recovers 20.
- **Decomposition of OrionGeno's lead.** OrionGeno matches 416 more loci than
  homelab (832 vs 416). Of these:
  - about 52% come from loci of 30 kb or more,
  - about 27% from loci of 10–30 kb,
  - about 21% from loci under 10 kb.
- **Short genes.** Human genes under 10 kb still differ by 24 points (57 vs
  81), while Dmel short genes are on par. Context length explains most of the
  deficit, but not all of it. The rest is a Human-specific weakness on short
  genes as well, consistent with Human start/stop AP of about 0.45 versus
  about 0.8 or more on Dmel.

## NM_-only reference (2026-12-01)

**Why.** The default chr1+ reference mixes two kinds of RefSeq transcripts:
2,677 curated `NM_` transcripts (58%) and 1,968 Gnomon-predicted `XM_`
transcripts (42%), counted after merging.

**How the NM_-only reference was built.** It is rebuilt from the pre-merge
CDS-as-exon GTF with `XM_` transcripts removed *before* `gffread -M`. Removing
them afterwards would be wrong: `-M` can keep an `XM_` ID for a structure that
an `NM_` transcript shares.

**Re-scoring.** All existing predictions were re-scored with
`scripts/rescore_human_chr1_reference_subset.py`; nothing was re-predicted.
The full table is in `nm_only_reference.tsv`.

**Checks.** The rebuilt full reference reproduces the published numbers
exactly. Twenty loci contain only `XM_` transcripts. For the masked variant,
query transcripts lying only in those 20 loci were removed; this applied to 2
OrionGeno transcripts and 1 CNN-Mamba transcript.

| Method | Full (1,027 loci) Sn / Pr / F1 | NM_ only (1,007 loci) Sn / Pr / F1 | NM_ only, XM_-only loci masked |
|---|---|---|---|
| EviAnn | 83.9 / 83.5 / 83.7 | 84.0 / 82.0 / 83.0 | 84.0 / 82.0 / 83.0 |
| OrionGeno | 81.0 / 71.1 / 75.7 | 79.9 / 68.8 / 73.9 | 79.9 / 68.9 / 74.0 |
| homelab UniAnn | 40.5 / 38.5 / 39.5 | 39.4 / 36.8 / 38.1 | 39.4 / 36.8 / 38.1 |
| perisoform_all UniAnn | 39.3 / 43.1 / 41.1 | 38.0 / 40.8 / 39.4 | 38.0 / 40.9 / 39.4 |
| EviAnn + OrionGeno | 90.7 / 75.0 / 82.1 | 90.8 / 73.7 / 81.4 | 90.8 / 73.8 / 81.4 |
| EviAnn + homelab | 87.2 / 74.0 / 80.1 | 87.5 / 72.8 / 79.5 | 87.5 / 72.8 / 79.5 |
| EviAnn + perisoform_all | 86.6 / 77.4 / 81.7 | 86.6 / 76.0 / 81.0 | 86.6 / 76.0 / 81.0 |

**Findings.**

- **Effect on scores.** Every method loses 1–2 F1 points, and the ranking
  does not change. The loss comes mainly from loci where the prediction
  matched only an `XM_` isoform: OrionGeno 832 → 805, homelab 416 → 397, and
  EviAnn 862 → 846. These loci still have an `NM_` isoform, so masking the
  `XM_`-only loci does not change them.
- **Effect on conclusions.** The `XM_` transcripts do not affect any
  conclusion drawn on the full reference.
