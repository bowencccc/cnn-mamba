"""Stratified chr1+ AUPRC for the label-ceiling A/B arms.

Positives are RefSeq sites split by (a) EviAnn agreement and (b) NM_ vs
XM_-only support. For a stratum, the candidates are every non-RefSeq
candidate (negatives) plus that stratum's positives; RefSeq positives outside
the stratum are dropped, so each stratum AP asks how well that group ranks
above true negatives.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from cnn_mamba.human_annotations import extract_sites, parse_eviann, parse_reference

FASTA = Path("/zfs/bchen103/raw/ncbi_human/GCF_000001405.40_GRCh38.p14_genomic.fna")
REFSEQ = Path("/zfs/bchen103/raw/ncbi_human/GCF_000001405.40_GRCh38.p14_genomic.gff.gz")
EVIANN = Path("/zfs/bchen103/GCF_000001405.40_GRCh38.p14_genomic.noalpsnopatches.fna.pseudo_label.rodentia.gff.gz")
SCORES = Path("/home/bchen103/cnn-mamba/artifacts/scores/human_union_label_ceiling_v1")
ARMS = {"A_refseq": "refseq_labels", "B_rodentia": "rodentia_labels"}
TASKS = ("donor", "acceptor", "start", "stop")


def chr1_plus_sites(meta, exons, cds, keep=lambda tid: True):
    meta = {t: v for t, v in meta.items() if v == ("chr1", "+") and keep(t)}
    sites, _ = extract_sites(meta, exons, {t: cds[t] for t in meta if t in cds}, FASTA)
    return {k: {p for _, _, p in v} for k, v in sites.items()}


def main(out_path):
    r_meta, r_exons, r_cds = parse_reference(REFSEQ)
    e_meta, e_exons, e_cds = parse_eviann(EVIANN)
    refseq = chr1_plus_sites(r_meta, r_exons, r_cds)
    nm = chr1_plus_sites(r_meta, r_exons, r_cds, lambda t: "NM_" in t)
    eviann = chr1_plus_sites(e_meta, e_exons, e_cds)

    rows = []
    for task in TASKS:
        R, E, N = refseq[task], eviann[task], nm[task]
        strata = {
            "all_refseq": R,
            "shared_with_eviann": R & E,
            "refseq_only": R - E,
            "nm_supported": R & N,
            "xm_only": R - N,
        }
        for arm, sub in ARMS.items():
            pos = np.load(SCORES / sub / "chr1" / f"{task}_positions0.npy")
            score = np.load(SCORES / sub / "chr1" / f"{task}_scores.npy")
            is_r = np.isin(pos, np.fromiter(R, np.int64))
            for name, group in strata.items():
                in_g = np.isin(pos, np.fromiter(group, np.int64))
                keep = ~is_r | in_g
                ap = average_precision_score(in_g[keep], score[keep])
                rows.append(dict(task=task, stratum=name, arm=arm,
                                 positives=int(in_g.sum()), AP=float(ap)))
            # EviAnn-truth AP and EviAnn-only sites as "negatives" in RefSeq eval
            is_e = np.isin(pos, np.fromiter(E, np.int64))
            rows.append(dict(task=task, stratum="eviann_truth", arm=arm,
                             positives=int(is_e.sum()),
                             AP=float(average_precision_score(is_e, score))))
            e_only = is_e & ~is_r
            neg = ~is_r
            # fraction of the 1,000 highest-scoring RefSeq negatives that are EviAnn-only sites
            top = np.argsort(-np.where(neg, score, -np.inf))[:1000]
            rows.append(dict(task=task, stratum="eviann_only_in_top1000_neg", arm=arm,
                             positives=int(e_only.sum()),
                             AP=float(e_only[top].mean())))
        print(task, "done", flush=True)
    Path(out_path).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
