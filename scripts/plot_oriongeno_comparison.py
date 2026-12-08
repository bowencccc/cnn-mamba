"""Presentation figure: OrionGeno vs CNN-Mamba + UniAnn on Dmel chrX+ and Human chr1+.

Panels: (A) strict locus F1 of each model alone; (B) F1 after merging with
EviAnn; (C) Human chr1+ locus sensitivity by reference locus span. All values are
read from the existing evaluation outputs (no numbers are typed in here).
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ZFS = Path("/zfs/bchen103/cnn-mamba/work/oriongeno")
SOURCES = {
    "Dmel": {
        "og": ZFS / "dmel_chrX/eval_species/locus_metrics.tsv",
        "cnn": Path("work/uniann/coleoptera_w1_logit_average_perisoform_v1/1.5e-4/"
                    "seeds_weight_pm1/chrX/vector_uniann_builtin_header/locus_metrics.tsv"),
    },
    "Human": {
        "og": ZFS / "human_chr1/eval_species/locus_metrics.tsv",
        "cnn": Path("work/uniann/human_rodentia_uniann_eval_v1/homelab_epoch005/chr1/"
                    "vector_uniann_builtin_header/locus_metrics.tsv"),
    },
}
SPAN = Path("results/oriongeno_human_chr1_v1/stratified_by_span.tsv")

# Reference palette slots 1-2 (validated pair) + neutral for the EviAnn baseline.
CNN, OG, EVI = "#257de0", "#f47230", "#a8a8a8"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def metrics(path):
    return {row["method"]: row for row in csv.DictReader(open(path), delimiter="\t")}


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(ax, groups, series, width=0.26):
    """series: list of (label, color, [value per group])."""
    n = len(series)
    for i, (label, color, values) in enumerate(series):
        offset = (i - (n - 1) / 2) * (width + 0.02)
        xs = [g + offset for g in range(len(groups))]
        ax.bar(xs, values, width, color=color, label=label, zorder=2)
        for x, v in zip(xs, values):
            ax.text(x, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(groups)), groups, color=INK, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Strict locus F1 (%)", color=INK2, fontsize=10)
    style(ax)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-stem", type=Path,
                        default=Path("results/oriongeno_human_chr1_v1/oriongeno_comparison"))
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Liberation Sans", "Helvetica", "DejaVu Sans"]})

    m = {sp: {k: metrics(p) for k, p in src.items()} for sp, src in SOURCES.items()}
    species = ["Dmel", "Human"]
    groups = ["Dmel chrX+", "Human chr1+"]
    f1 = lambda sp, k, method: float(m[sp][k][method]["f1"])  # noqa: E731

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8),
                             gridspec_kw={"width_ratios": [1, 1.25, 1.35]})

    bars(axes[0], groups, [
        ("CNN-Mamba + UniAnn", CNN, [f1(s, "cnn", "UniAnn") for s in species]),
        ("OrionGeno", OG, [f1(s, "og", "OrionGeno") for s in species]),
    ])
    axes[0].set_title("A  Model alone", loc="left", color=INK, fontsize=12, fontweight="bold")

    bars(axes[1], groups, [
        ("EviAnn alone", EVI, [f1(s, "og", "EviAnn") for s in species]),
        ("EviAnn + CNN-Mamba", CNN, [f1(s, "cnn", "EviAnn+UniAnn") for s in species]),
        ("EviAnn + OrionGeno", OG, [f1(s, "og", "EviAnn+OrionGeno") for s in species]),
    ], width=0.22)
    axes[1].set_title("B  Merged with EviAnn", loc="left", color=INK, fontsize=12,
                      fontweight="bold")

    span = [r for r in csv.DictReader(open(SPAN), delimiter="\t") if r["stratum"] == "span"]
    bins = list(dict.fromkeys(r["bin"] for r in span))
    counts = {r["bin"]: r["ref_loci"] for r in span}
    ax = axes[2]
    for method, label, color, dash in (("EviAnn", "EviAnn alone", EVI, (4, 3)),
                                       ("homelab_UniAnn", "CNN-Mamba + UniAnn", CNN, None),
                                       ("OrionGeno", "OrionGeno", OG, None)):
        ys = [float(next(r["sn"] for r in span if r["method"] == method and r["bin"] == b))
              for b in bins]
        line, = ax.plot(range(len(bins)), ys, color=color, linewidth=2, marker="o",
                        markersize=8, markeredgecolor="white", markeredgewidth=2,
                        label=label, zorder=3)
        if dash:
            line.set_dashes(dash)
        if method != "EviAnn":
            for x, y in zip(range(len(bins)), ys):
                # OrionGeno sits just under the EviAnn line except in the first
                # bin; label away from neighbours and from the x axis.
                above = (method == "OrionGeno" and x == 0) or y < 12
                ax.text(x, y + 4 if above else y - 8.5, f"{y:.0f}",
                        ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(bins)), [f"{b.replace('kb', ' kb').replace('>=', '≥').replace('<', '< ').replace('-', '–')}\n(n={counts[b]})"
                                    for b in bins],
                  color=INK, fontsize=9.5)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.3, len(bins) - 0.7)
    ax.set_ylabel("Locus sensitivity (%)", color=INK2, fontsize=10)
    ax.set_xlabel("Reference locus span (CDS start to stop)", color=INK2, fontsize=10)
    ax.set_title("C  Human chr1+: sensitivity by gene span", loc="left", color=INK,
                 fontsize=12, fontweight="bold")
    style(ax)

    for a, ncol in ((axes[0], 2), (axes[1], 3)):
        a.legend(frameon=False, fontsize=9, labelcolor=INK, ncol=ncol,
                 loc="upper center", bbox_to_anchor=(0.5, -0.09))
    axes[2].legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
    fig.text(0.01, -0.04,
             "Strict gffcompare (--strict-match -e 0), plus strand. Dmel: 1,070 RefSeq loci, "
             "Coleoptera-evidence EviAnn, CNN-Mamba = w1 logit average. Human: 1,027 RefSeq loci, "
             "Rodentia-evidence EviAnn, CNN-Mamba = homelab (chr1 in training).\n"
             "OrionGeno = released v1.0.2 weights (Arthopoda / Mammalia) with species conditioning; "
             "Human was not in OrionGeno training.",
             fontsize=8, color=INK2, ha="left", va="top")
    fig.tight_layout()
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(args.output_stem.with_suffix(suffix), dpi=300, bbox_inches="tight",
                    facecolor="white")
    print(args.output_stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
