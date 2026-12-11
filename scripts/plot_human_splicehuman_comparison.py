#!/usr/bin/env python3
"""Human chr1+ held-out: site AUPRC (4 tasks) and strict locus F1 (UniAnn,
EviAnn+UniAnn) for the Human-only label arms and the Human+mouse+chicken
RefSeq model with splice supervision from Human only (seed 42).

Site AUPRC: evaluate_candidates on chr1+ (artifacts/scores/.../candidate_auprc.tsv).
Locus F1: strict gffcompare vs NC_000001.11 plus-strand RefSeq CDS (UniAnn 08eaf15).
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out_dir = root / "results/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1"

MODELS = [  # label, candidate_auprc.tsv, locus_metrics.tsv
    ("Human, RefSeq labels (A)",
     "artifacts/scores/human_union_label_ceiling_v1/refseq_labels/chr1/candidate_auprc.tsv",
     "work/uniann/human_union_label_ceiling_v1/refseq_labels/chr1/vector_uniann_builtin_header/locus_metrics.tsv"),
    ("Human, Rodentia EviAnn labels (B)",
     "artifacts/scores/human_union_label_ceiling_v1/rodentia_labels/chr1/candidate_auprc.tsv",
     "work/uniann/human_union_label_ceiling_v1/rodentia_labels/chr1/vector_uniann_builtin_header/locus_metrics.tsv"),
    ("Human+mouse+chicken RefSeq,\nsplice from Human only (seed 42)",
     "artifacts/scores/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42_final/chr1/candidate_auprc.tsv",
     "work/uniann/human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1/seed42_final/chr1/vector_uniann_builtin_header/locus_metrics.tsv"),
]
COLORS = ["#257de0", "#f47230", "#00b894"]  # reference categorical slots 1-3
TASKS = ["donor", "acceptor", "start", "stop"]
METHODS = [("UniAnn", "UniAnn"), ("EviAnn+UniAnn", "EviAnn+UniAnn")]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def read_tsv(path):
    with open(root / path) as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


auprc, f1 = [], []
for _, auprc_path, locus_path in MODELS:
    by_task = {r["task"]: float(r["AUPRC"]) for r in read_tsv(auprc_path)}
    by_method = {r["method"].strip(): float(r["f1"]) for r in read_tsv(locus_path)}
    auprc.append([by_task[t] for t in TASKS])
    f1.append([by_method[m] for m, _ in METHODS])

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [2, 1.15]})
width = 0.26


def bars(ax, values, n_groups, fmt):
    for i, (row, color) in enumerate(zip(values, COLORS)):
        xs = [g + (i - 1) * width for g in range(n_groups)]
        drawn = ax.bar(xs, row, width - 0.02, color=color, zorder=3,
                       label=MODELS[i][0].replace("\n", " "))
        for rect, v in zip(drawn, row):
            ax.text(rect.get_x() + rect.get_width() / 2, v, fmt.format(v), ha="center",
                    va="bottom", fontsize=7, color=TEXT2)
    ax.grid(axis="y", color=GRID, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


bars(ax1, auprc, len(TASKS), "{:.3f}")
ax1.set_xticks(range(len(TASKS)), TASKS)
ax1.set_ylim(0, 1)
ax1.set_ylabel("AUPRC")
ax1.set_title("Site AUPRC, chr1+", loc="left", fontsize=10)

bars(ax2, f1, len(METHODS), "{:.1f}")
ax2.set_xticks(range(len(METHODS)), [label for _, label in METHODS])
ax2.set_ylim(0, 100)
ax2.set_ylabel("strict locus F1 (%)")
ax2.set_title("Locus F1, chr1+ (1,027 RefSeq loci)", loc="left", fontsize=10)

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.5, 1.0))
fig.text(0.01, 0.01, "Human chr1 held out; one training run per model (seed 42 for the "
         "multi-species model, selected from 5 by epoch-1 chr1 UniAnn F1). UniAnn 08eaf15.",
         fontsize=7, color=TEXT2)
fig.tight_layout(rect=(0, 0.04, 1, 0.92))
for ext in ("png", "pdf"):
    fig.savefig(out_dir / f"human_splicehuman_vs_human_only.{ext}", dpi=200)
print(out_dir / "human_splicehuman_vs_human_only.png")
