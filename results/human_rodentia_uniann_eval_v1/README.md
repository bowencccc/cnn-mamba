# Human chr1+ UniAnn evaluation of the Rodentia-EviAnn models

Run 2026-11-28/29 by `scripts/run_human_rodentia_uniann_eval.sh`.
Both models were trained with chr1 included, so this is a deployment/fit
diagnostic, not a held-out result.

- Checkpoints: `runs/human/human_rodentia_joint_frame_beta010_es5_bf16_{homelab,perisoform_all_v1}/chr1train/best_model.pt` (both epoch 5)
- Vector scaling: fitted on each model's own training `data_root` val split
- UniAnn: `~/UniAnn-latest` @ `08eaf15`, `-c` coding-frame TSV with header kept (`--require-cnn-mamba-tsv-header`), whole chr1 in one pass (no chunking)
- Reference: `data/processed/human_chr1_plus_eval_v1/NC_000001.11.p.CDS.uniq.gtf`, RefSeq GFF3 CDS on NC_000001.11 plus strand, CDS->exon, `gffread -M -T` (4,645 transcripts, 1,027 loci)
- EviAnn for the union: Rodentia pseudo-label GFF filtered to NC_000001.11 plus (`chr1_plus_EviAnn_rodentia_CDS.gff`)
- Comparison: `gffcompare --strict-match -e 0`

## Strict locus results (1,027 reference loci)

| Model | Query | Sn | Pr | F1 | Matched / predicted |
|---|---|---:|---:|---:|---:|
| — | Rodentia EviAnn only | 83.9 | 83.5 | 83.70 | 862 / 1,026 |
| homelab | UniAnn only | 40.5 | 38.5 | 39.47 | 416 / 1,082 |
| homelab | EviAnn + UniAnn | 87.2 | 74.0 | 80.06 | 896 / 1,179 |
| perisoform_all | UniAnn only | 39.3 | 43.1 | 41.11 | 404 / 943 |
| perisoform_all | EviAnn + UniAnn | 86.6 | 77.4 | 81.74 | 889 / 1,119 |

Gap loci (missed by EviAnn: 165): homelab recovers 36 (gap Pr 3.3%, Sn 21.8%);
perisoform_all recovers 29 (gap Pr 3.1%, Sn 17.6%).

## chr1 candidate AUPRC

| Task | homelab | perisoform_all |
|---|---:|---:|
| Donor | 0.858 | 0.857 |
| Acceptor | 0.817 | 0.822 |
| Start | 0.392 | 0.355 |
| Stop | 0.374 | 0.365 |

## Comparison caveat

The earlier Human-EviAnn-label model
(`results/human_joint_frame_beta010_es5_v1/chr1train/epoch10_joint_softmax_t9_uniann_latest`)
was evaluated on another machine with an external chunked pipeline against
1,020 "eligible" loci, so its numbers (UniAnn F1 43.7, EviAnn+UniAnn 77.8,
Human EviAnn alone 80.6) are not strictly like-for-like with this table.

## Outputs

- Metrics: `work/uniann/human_rodentia_uniann_eval_v1/<model>/chr1/vector_uniann_builtin_header/{locus_metrics,gap_locus_metrics}.tsv`
- UniAnn GFF: same directory, `genome.fa.uniann.gff`
- Scores / frame probabilities: `artifacts/scores/human_rodentia_uniann_eval_v1/`, `artifacts/joint_frame_predictions/human_rodentia_uniann_eval_v1/` (on /zfs)
