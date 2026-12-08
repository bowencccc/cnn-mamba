"""Strict locus evaluation of an external ab initio annotation (e.g. OrionGeno).

The prediction is reduced to plus-strand CDS on one chromosome and written as a
GFF3 with mRNA + CDS records (the same shape as the EviAnn CDS inputs), then
scored with the exact UniAnn-evaluation helpers: gffread -M, gffcompare
--strict-match -e 0, alone and merged with EviAnn, plus gap-locus metrics.

The reference must be the stop-inclusive CDS-as-exon GTF used for UniAnn
(e.g. NC_004354.4.p.CDS.uniq.gtf). Predicted CDS must also be stop-inclusive
(OrionGeno's are; RefSeq-style GTF with separate stop_codon rows is not).
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import pandas as pd

from cnn_mamba.uniann_evaluate import (
    exact_reference_loci, normalize_gtf, parse_stats, strict_compare,
)


def transcript_key(attributes):
    for pattern in (r'transcript_id "([^"]+)"', r"(?:^|;)Parent=([^;]+)"):
        match = re.search(pattern, attributes)
        if match:
            return match.group(1).split(",")[0]
    raise ValueError(f"no transcript id in: {attributes}")


def extract_plus_cds(source, chrom, destination):
    cds = defaultdict(list)
    with Path(source).open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "CDS" or fields[0] != chrom or fields[6] != "+":
                continue
            cds[transcript_key(fields[8])].append((int(fields[3]), int(fields[4]), fields[7]))
    with Path(destination).open("w") as out:
        out.write("##gff-version 3\n")
        for index, (tid, blocks) in enumerate(sorted(cds.items(), key=lambda x: min(b[0] for b in x[1]))):
            blocks.sort()
            mrna = f"ext_{index:06d}"
            out.write(f"{chrom}\texternal\tmRNA\t{blocks[0][0]}\t{blocks[-1][1]}\t.\t+\t.\t"
                      f"ID={mrna};Parent={mrna}_gene;source_transcript={tid}\n")
            for number, (start, end, phase) in enumerate(blocks, 1):
                out.write(f"{chrom}\texternal\tCDS\t{start}\t{end}\t.\t+\t{phase}\t"
                          f"Parent={mrna};ID={mrna}:CDS:{number}\n")
    return len(cds)


def stop_check(gff, fasta, chrom):
    """Fraction of extracted transcripts whose CDS ends in TAA/TAG/TGA."""
    sequence = []
    with Path(fasta).open() as handle:
        keep = False
        for line in handle:
            if line.startswith(">"):
                keep = line[1:].split()[0] == chrom
            elif keep:
                sequence.append(line.strip())
    sequence = "".join(sequence).upper()
    ends = {}
    for line in Path(gff).read_text().splitlines():
        fields = line.split("\t")
        if len(fields) > 8 and fields[2] == "mRNA":
            ends[fields[8].split(";")[0][3:]] = int(fields[4])
    stops = sum(sequence[end - 3:end] in {"TAA", "TAG", "TGA"} for end in ends.values())
    return stops / len(ends) if ends else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--chrom", required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--reference-gtf", type=Path, required=True)
    parser.add_argument("--eviann-gff", type=Path)
    parser.add_argument("--uniann-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", default="External")
    args = parser.parse_args()

    bindir = args.uniann_root.resolve() / "bin"
    gffread, gffcompare = bindir / "gffread", bindir / "gffcompare"
    work = args.output_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    reference = args.reference_gtf.resolve()

    query = work / "prediction.plus_cds.gff3"
    transcripts = extract_plus_cds(args.prediction, args.chrom, query)
    stop_fraction = stop_check(query, args.fasta, args.chrom)
    print(f"{transcripts} plus-strand transcripts on {args.chrom}; "
          f"{100 * stop_fraction:.1f}% end in a stop codon", flush=True)

    query_gtf = work / "prediction.normalized.gtf"
    normalize_gtf(gffread, query, query_gtf, work)
    alone_stats, _ = strict_compare(gffread, gffcompare, reference, query_gtf, "external", work)
    alone = parse_stats(alone_stats)
    rows = [{"method": args.label, **alone}]
    gap = None

    if args.eviann_gff:
        eviann_gtf = work / "eviann.normalized.gtf"
        normalize_gtf(gffread, args.eviann_gff.resolve(), eviann_gtf, work)
        combined = work / "eviann_external.concat.gtf"
        with combined.open("w") as out:
            for normalized in (eviann_gtf, query_gtf):
                out.writelines(l for l in normalized.open() if not l.startswith("#"))
        base_stats, base_refmap = strict_compare(gffread, gffcompare, reference, eviann_gtf,
                                                 "eviann", work)
        base = parse_stats(base_stats)
        union_stats, union_refmap = strict_compare(gffread, gffcompare, reference, combined,
                                                   "eviann_external", work)
        union = parse_stats(union_stats)
        rows.insert(0, {"method": "EviAnn", **base})
        rows.append({"method": f"EviAnn+{args.label}", **union})
        base_matches = exact_reference_loci(base_refmap, reference)
        union_matches = exact_reference_loci(union_refmap, reference)
        if len(base_matches) != base["matched_loci"] or len(union_matches) != union["matched_loci"]:
            raise RuntimeError("refmap exact loci disagree with gffcompare stats")
        recovered = len(union_matches - base_matches)
        available = base["reference_loci"] - len(base_matches)
        precision = recovered / alone["predicted_loci"] if alone["predicted_loci"] else 0.0
        sensitivity = recovered / available if available else 0.0
        gap = {
            "available_gap_loci": available,
            "external_predicted_loci": alone["predicted_loci"],
            "recovered_gap_loci": recovered,
            "retained_baseline_matches": len(union_matches & base_matches),
            "baseline_matched_loci": len(base_matches),
            "gap_precision": precision,
            "gap_sensitivity": sensitivity,
            "gap_f1": (2 * precision * sensitivity / (precision + sensitivity)
                       if precision + sensitivity else 0.0),
        }
        pd.DataFrame([gap]).to_csv(work / "gap_locus_metrics.tsv", sep="\t",
                                   index=False, float_format="%.9g")

    frame = pd.DataFrame(rows)
    frame.to_csv(work / "locus_metrics.tsv", sep="\t", index=False, float_format="%.9g")
    (work / "provenance.json").write_text(json.dumps({
        "prediction": str(args.prediction.resolve()), "chrom": args.chrom,
        "reference_gtf": str(reference),
        "eviann_gff": str(args.eviann_gff.resolve()) if args.eviann_gff else None,
        "uniann_root": str(args.uniann_root.resolve()),
        "plus_strand_transcripts": transcripts, "stop_terminated_fraction": stop_fraction,
        "metrics": rows, "gap_locus_metrics": gap,
    }, indent=2) + "\n")
    print(frame.to_string(index=False))
    if gap:
        print(pd.DataFrame([gap]).to_string(index=False))


if __name__ == "__main__":
    main()
