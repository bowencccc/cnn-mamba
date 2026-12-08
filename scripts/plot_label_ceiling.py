"""Presentation figure: Human chr1-held-out label-ceiling arms A vs B.

A = RefSeq training labels, B = Rodentia EviAnn labels; same windows, recipe,
seed (42) and RefSeq-based model selection. Panels:
  (a) validation mean RefSeq AP per epoch (Human val chromosomes), best epoch marked
  (b) chr1+ site AUPRC per task
  (c) chr1+ strict locus F1, UniAnn alone and EviAnn + UniAnn, with the
      Rodentia EviAnn-alone F1 as a reference line
Values are read from results/human_union_label_ceiling_v1/summary.tsv and the
two training logs.
"""

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ARMS = [  # (summary arm, run tag, label, colour)
    ("rodentia_labels", "human_union_rodentia_labels_v1", "B  Rodentia EviAnn labels", "#257de0"),
    ("refseq_labels", "human_union_refseq_labels_v1", "A  RefSeq labels", "#f47230"),
]
EVIANN_ALONE_F1 = 83.70  # results/oriongeno_human_chr1_v1/README.md, same chr1+ reference


def epoch_ap(log):
    pattern = re.compile(r"Epoch (\d+):.*mean RefSeq AP=([0-9.]+)")
    rows = [pattern.search(line) for line in log.read_text().splitlines()]
    return [(int(m.group(1)), float(m.group(2))) for m in rows if m]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=10, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def bars(ax, groups, values, fmt, ylim, inside=False):
    """Grouped bars (one per arm), value above each bar or inside its top."""
    x = np.arange(len(groups))
    width = 0.36
    for i, (_, _, label, color) in enumerate(ARMS):
        offset = (i - 0.5) * (width + 0.02)
        rects = ax.bar(x + offset, values[i], width, color=color, label=label,
                       edgecolor="white", linewidth=2, zorder=3)
        for rect, value in zip(rects, values[i]):
            if inside:
                ax.text(rect.get_x() + rect.get_width() / 2, value - ylim * 0.02, fmt(value),
                        ha="center", va="top", fontsize=10.5, color="white", fontweight="bold")
            else:
                ax.text(rect.get_x() + rect.get_width() / 2, value + ylim * 0.015, fmt(value),
                        ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, ylim)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-stem", type=Path,
                        default=Path("results/human_union_label_ceiling_v1/label_ceiling_A_vs_B"))
    args = parser.parse_args()
    repo = args.repo
    summary = {row["arm"]: row for row in csv.DictReader(
        (repo / "results/human_union_label_ceiling_v1/summary.tsv").open(), delimiter="\t")}

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Liberation Sans", "Helvetica", "DejaVu Sans"]})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9),
                             gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})

    # (a) validation AP per epoch
    ax = axes[0]
    style(ax)
    for arm, tag, label, color in ARMS:
        points = epoch_ap(repo / f"runs/human/{tag}/chr1held/training_log.txt")
        epochs, ap = zip(*points)
        ax.plot(epochs, ap, color=color, linewidth=2, zorder=3)
        best = int(np.argmax(ap))
        ax.scatter(epochs, ap, s=22, color=color, zorder=4, edgecolor="white", linewidth=1)
        ax.scatter([epochs[best]], [ap[best]], s=90, color=color, zorder=5,
                   edgecolor="white", linewidth=2)
        below = arm == "refseq_labels"
        ax.annotate(f"best {ap[best]:.4f} (ep {epochs[best]})", (epochs[best], ap[best]),
                    xytext=(0, -18 if below else 10), textcoords="offset points",
                    ha="center", fontsize=9.5, color=INK)
        ax.text(epochs[-1] + 0.35, ap[-1], label.split("  ")[0], color=INK, fontsize=10,
                va="center", fontweight="bold")
    ax.set_xlabel("Epoch", color=INK2)
    ax.set_ylabel("Validation mean RefSeq AP", color=INK2)
    ax.set_title("(a) Validation AP (Human val chromosomes)", loc="left", color=INK, fontsize=12)
    ax.set_xticks(range(1, 16, 2))
    ax.set_xlim(0.5, 16.2)
    ax.set_ylim(0.495, 0.695)

    # (b) chr1 site AUPRC
    ax = axes[1]
    style(ax)
    tasks = ["donor", "acceptor", "start", "stop"]
    values = [[float(summary[arm][f"{t}_AUPRC"]) for t in tasks] for arm, *_ in ARMS]
    bars(ax, [t.capitalize() for t in tasks], values, lambda v: f"{v:.3f}", 1.0)
    ax.set_ylabel("AUPRC", color=INK2)
    ax.set_title("(b) chr1+ site AUPRC (held out)", loc="left", color=INK, fontsize=12)

    # (c) chr1 strict locus F1
    ax = axes[2]
    style(ax)
    values = [[float(summary[arm]["uniann_f1"]), float(summary[arm]["union_f1"])] for arm, *_ in ARMS]
    bars(ax, ["UniAnn alone", "EviAnn + UniAnn"], values, lambda v: f"{v:.1f}", 100, inside=True)
    ax.axhline(EVIANN_ALONE_F1, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
    ax.text(-0.45, EVIANN_ALONE_F1 + 1.2, f"EviAnn alone {EVIANN_ALONE_F1:.1f}",
            fontsize=9.5, color=INK2, ha="left", va="bottom")
    ax.set_ylabel("Strict locus F1 (1,027 loci)", color=INK2)
    ax.set_title("(c) chr1+ gene-level F1 (held out)", loc="left", color=INK, fontsize=12)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, 0.995), labelcolor=INK)
    fig.suptitle("Human, chr1 held out: training labels A (RefSeq) vs B (Rodentia EviAnn)  "
                 "— same windows, recipe, seed 42", y=1.04, fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = repo / args.output_stem
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(out.with_suffix(suffix), dpi=200, bbox_inches="tight")
    print(out.with_suffix(".png"))


if __name__ == "__main__":
    main()
