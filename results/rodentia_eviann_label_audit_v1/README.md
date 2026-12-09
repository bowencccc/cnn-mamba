# Rodentia-evidence EviAnn label audit (Human)

Run 2026-11-29 on
`GCF_000001405.40_GRCh38.p14_genomic.noalpsnopatches.fna.pseudo_label.rodentia.gff.gz`,
the training annotation of every current Human model, with the same scripts as
the Human-evidence audits:

- `class_code/`: `scripts/analyze_human_class_code_annotation.py --skip-lightgbm`.
  The LightGBM row is omitted because that model was fitted on Human-EviAnn sites.
- `start_stop_mismatch/`: `scripts/analyze_human_start_stop_mismatches.py`.
  Evidence keys are now read in both spellings (`Evidence`/`evidence`); before
  this fix every Rodentia transcript fell into `transcript_only`.

## chr1+ site precision / sensitivity vs RefSeq (exact canonical position)

| Selection | Start Pr / Sn / F1 | Stop Pr / Sn / F1 | Donor Pr / Sn |
|---|---|---|---|
| All isoforms (training labels) | 71.5 / 60.5 / 65.5 | 75.4 / 60.8 / 67.3 | 97.9 / 88.2 |
| Longest CDS per locus | 84.6 / 42.5 / 56.6 | 89.8 / 48.4 / 62.9 | 98.9 / 83.8 |
| Complete `=`/`k`, longest-CDS fallback | 83.1 / 41.7 / 55.6 | 89.3 / 48.1 / 62.5 | 99.1 / 81.1 |
| Strict longest complete `=` else `k` | 89.2 / 31.3 / 46.3 | 94.9 / 35.7 / 51.8 | 99.4 / 63.3 |

For comparison, the Human-evidence EviAnn all-isoform labels are start
59.4 / 68.1 and stop 61.3 / 69.9 (`results/human_eviann_class_code_v1`).
Rodentia labels are therefore cleaner but less complete.

## Exact-RefSeq fraction by evidence stratum (all primary chromosomes)

| Stratum | Start sites | Start exact RefSeq | Stop sites | Stop exact RefSeq |
|---|---:|---:|---:|---:|
| complete, high quality | 23,350 | 74.1% | 20,463 | 76.3% |
| complete, low quality | 582 | 69.6% | 499 | 73.3% |
| protein-only, high quality | 5,667 | 75.6% | 5,033 | 78.2% |
| protein-only, low quality | 190 | 77.4% | 168 | 81.5% |
| transcript-only | 1,180 | 8.6% | 1,202 | 7.5% |
| all | 30,969 | 71.8% | 27,365 | 73.6% |

Only `transcript_only` is clearly wrong. The other strata all land at roughly
70–80%, so evidence class barely separates good from bad start/stop sites.
The `task_hq` policy keeps only complete high-quality start/stop labels. That
raises label precision from about 72% to 74%, but it masks about a quarter of
the positives, including protein-only sites, which are slightly better.
Choosing an isoform per locus (longest CDS or class code) is much more
effective, reaching about 84–90%. Of the start mismatches, 83% fall on the
same RefSeq locus but only 3% lie within 30 nt (chr1: 84% and 3%). The errors
are therefore mostly a choice between alternative isoforms, not shifted
coordinates.
