#!/usr/bin/env python3
"""Human chr1+: checkpoint weight averaging (ap2/ap3/ap4) vs the single best
checkpoint, one row per training run.

Panels per run: site AUPRC (4 tasks), strict locus F1 (UniAnn, EviAnn+UniAnn;
dashed line = Rodentia EviAnn alone), and the number of loci UniAnn predicts
(dashed line = 1,027 RefSeq reference loci). A row is drawn once at least one
averaged checkpoint of that run has finished evaluating, and a missing model is
left out, so the script can be re-run while evaluations are still going.

Same pipeline for every bar: candidate AUPRC on chr1+, vector scaling fitted on
the run's own validation split, UniAnn 08eaf15, gffcompare --strict-match.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out_dir = root / "results/human_checkpoint_averaging_figures"


def paths(tag, name):
    return (root / f"artifacts/scores/{tag}/{name}/chr1/candidate_auprc.tsv",
            root / f"work/uniann/{tag}/{name}/chr1/vector_uniann_builtin_header/locus_metrics.tsv")


HMC = "human_mouse_chicken_refseq_perisoform_splicehuman_screen_v1"
EVI = "human_eviann_averaging_v1"
RUNS = [  # title, [(model label, tag, name)]
    ("Human+mouse+chicken RefSeq, splice from Human only, seed 42 "
     "(RefSeq labels, chr1 held out)", [
         ("single best (epoch 3)", HMC, "seed42_final"),
         ("ap2 (epochs 3, 5)", "human_hmc_seed42_averaging_v1", "ap2_epochs_03_05"),
         ("ap3 (epochs 2, 3, 5)", "human_hmc_seed42_averaging_v1", "ap3_epochs_02_03_05"),
         ("ap4 (epochs 2, 3, 5, 6)", "human_hmc_seed42_averaging_v1", "ap4_epochs_02_03_05_06"),
     ]),
    ("Human only, Rodentia EviAnn labels (union windows, chr1 held out)", [
        ("single best (epoch 8)", "human_union_label_ceiling_v1", "rodentia_labels"),
        ("ap2 (epochs 7, 8)", EVI, "union_rodentia_ap2_epochs_07_08"),
        ("ap3 (epochs 6, 7, 8)", EVI, "union_rodentia_ap3_epochs_06_07_08"),
        ("ap4 (epochs 6, 7, 8, 11)", EVI, "union_rodentia_ap4_epochs_06_07_08_11"),
    ]),
    ("Human only, Rodentia EviAnn labels, per-isoform (chr1 IN training)", [
        ("single best (epoch 5)", "human_rodentia_uniann_eval_v1", "perisoform_all_epoch005"),
        ("ap2 (epochs 5, 6)", EVI, "perisoform_all_ap2_epochs_05_06"),
        ("ap3 (epochs 4, 5, 6)", EVI, "perisoform_all_ap3_epochs_04_05_06"),
        ("ap4 (epochs 4, 5, 6, 8)", EVI, "perisoform_all_ap4_epochs_04_05_06_08"),
    ]),
]
# single = neutral gray; ap2/ap3/ap4 = ordinal blue steps 250/450/650 of the
# reference sequential ramp (the documented ordinal range on a white surface).
COLORS = ["#9c9c9c", "#84b9f3", "#257de0", "#0f4a96"]
TASKS = ["donor", "acceptor", "start", "stop"]
METHODS = ["UniAnn", "EviAnn+UniAnn"]
EVIANN_ONLY_F1 = 83.70  # Rodentia EviAnn chr1+ alone (results/human_rodentia_uniann_eval_v1)
REFERENCE_LOCI = 1027
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def read_tsv(path):
    with open(path) as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load(tag, name):
    auprc_path, locus_path = paths(tag, name)
    if not (auprc_path.is_file() and locus_path.is_file()):
        return None
    auprc = {r["task"]: float(r["AUPRC"]) for r in read_tsv(auprc_path)}
    locus = {r["method"].strip(): r for r in read_tsv(locus_path)}
    return {
        "auprc": [auprc[t] for t in TASKS],
        "f1": [float(locus[m]["f1"]) for m in METHODS],
        "loci": int(locus["UniAnn"]["predicted_loci"]),
    }


rows = []
for title, models in RUNS:
    loaded = [(label, i, load(tag, name)) for i, (label, tag, name) in enumerate(models)]
    present = [(label, i, d) for label, i, d in loaded if d is not None]
    if len(present) >= 2 and present[0][1] == 0:  # baseline + at least one average
        rows.append((title, present, len(models) - len(present)))

plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})
fig = plt.figure(figsize=(12.5, 3.9 * len(rows) + 0.3))
subfigs = fig.subfigures(len(rows), 1, squeeze=False)[:, 0]


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def grouped(ax, values, n_groups, colors, labels, fmt, width):
    k = len(values)
    for j, (row, color, label) in enumerate(zip(values, colors, labels)):
        xs = [g + (j - (k - 1) / 2) * width for g in range(n_groups)]
        drawn = ax.bar(xs, row, width * 0.9, color=color, label=label, zorder=3)
        for rect, v in zip(drawn, row):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.01 * ax.get_ylim()[1],
                    fmt.format(v), ha="center", va="bottom", fontsize=6.5, color=TEXT2,
                    rotation=90)


for r, (title, present, missing) in enumerate(rows):
    labels = [label for label, _, _ in present]
    colors = [COLORS[i] for _, i, _ in present]
    data = [d for _, _, d in present]
    sub = subfigs[r]
    ax1, ax2, ax3 = sub.subplots(1, 3, gridspec_kw={"width_ratios": [2.3, 1.2, 1.1],
                                                    "wspace": 0.32})
    sub.subplots_adjust(left=0.06, right=0.99, top=0.74, bottom=0.12)
    ax1.set_ylim(0, 1.08)
    ax2.set_ylim(0, 100)
    ax3.set_ylim(0, 1300)

    grouped(ax1, [d["auprc"] for d in data], len(TASKS), colors, labels, "{:.3f}", 0.2)
    ax1.set_xticks(range(len(TASKS)), TASKS)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("AUPRC")
    ax1.set_title("Site AUPRC", loc="left", fontsize=9, color=TEXT2)
    style(ax1)
    sub.text(0.06, 0.95, title + (f"   [{missing} not evaluated yet]" if missing else ""),
             fontsize=10, fontweight="bold", color=TEXT, va="top")
    handles, names = ax1.get_legend_handles_labels()
    sub.legend(handles, names, loc="upper left", bbox_to_anchor=(0.06, 0.89), ncol=4,
               frameon=False, fontsize=8, handlelength=1.2, columnspacing=1.6)

    grouped(ax2, [d["f1"] for d in data], len(METHODS), colors, labels, "{:.1f}", 0.21)
    ax2.axhline(EVIANN_ONLY_F1, color=TEXT2, linestyle="--", linewidth=1, zorder=2)
    ax2.text(0, EVIANN_ONLY_F1 + 1.5, f"EviAnn alone {EVIANN_ONLY_F1:.1f}", ha="center",
             va="bottom", fontsize=7, color=TEXT2)
    ax2.set_xticks(range(len(METHODS)), METHODS)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("strict locus F1 (%)")
    ax2.set_title("Locus F1", loc="left", fontsize=9, color=TEXT2)
    style(ax2)

    xs = range(len(data))
    drawn = ax3.bar(xs, [d["loci"] for d in data], 0.7, color=colors, zorder=3)
    for rect, d in zip(drawn, data):
        ax3.text(rect.get_x() + rect.get_width() / 2, d["loci"], f"{d['loci']:,}",
                 ha="center", va="bottom", fontsize=7, color=TEXT2)
    ax3.axhline(REFERENCE_LOCI, color=TEXT2, linestyle="--", linewidth=1, zorder=2)
    ax3.text(len(data) - 0.5, REFERENCE_LOCI + 25, f"{REFERENCE_LOCI:,} RefSeq loci",
             ha="right", va="bottom", fontsize=7, color=TEXT2)
    ax3.set_xticks(list(xs), [label.split(" (")[0].replace("single best", "single")
                              for label in labels])
    ax3.set_ylim(0, 1300)
    ax3.set_ylabel("loci predicted by UniAnn")
    ax3.set_title("UniAnn predicted loci", loc="left", fontsize=9, color=TEXT2)
    style(ax3)

fig.text(0.01, 0.003,
         "Human chr1+ (NC_000001.11 plus strand). apK = equal-weight average of the K epochs "
         "with the highest validation mean AP. Single training run per row. "
         "UniAnn 08eaf15, gffcompare --strict-match. EviAnn = Rodentia-evidence EviAnn chr1+.",
         fontsize=7, color=TEXT2)
out_dir.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(out_dir / f"human_checkpoint_averaging.{ext}", dpi=200,
                bbox_inches="tight", pad_inches=0.08)
print(out_dir / "human_checkpoint_averaging.png", f"rows={len(rows)}")
