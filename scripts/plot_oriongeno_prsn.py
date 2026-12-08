"""Presentation figure: strict locus sensitivity vs precision, Dmel chrX+ and Human chr1+.

Each panel places EviAnn, CNN-Mamba + UniAnn and OrionGeno (alone: circles; merged
with EviAnn: diamonds) on Sn/Pr axes with iso-F1 curves. Values are read from the
same evaluation outputs as plot_oriongeno_comparison.py.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_oriongeno_comparison import AXIS, CNN, EVI, GRID, INK, INK2, OG, SOURCES, metrics

# (source key, method row, label, colour, marker, label position (Sn, Pr), ha).
# Labels sit in empty space with a leader line back to the point.
POINTS = {
    "Dmel": [
        ("og", "EviAnn", "EviAnn", EVI, "o", (52, 95), "center"),
        ("cnn", "UniAnn", "CNN-Mamba", CNN, "o", (73, 85), "right"),
        ("og", "OrionGeno", "OrionGeno", OG, "o", (73, 70), "right"),
        ("cnn", "EviAnn+UniAnn", "EviAnn + CNN-Mamba", CNN, "D", (86, 96), "center"),
        ("og", "EviAnn+OrionGeno", "EviAnn + OrionGeno", OG, "D", (88, 75), "left"),
    ],
    "Human": [
        ("og", "EviAnn", "EviAnn", EVI, "o", (78, 92), "right"),
        ("cnn", "UniAnn", "CNN-Mamba", CNN, "o", (44, 46), "left"),
        ("og", "OrionGeno", "OrionGeno", OG, "o", (70, 64), "right"),
        ("cnn", "EviAnn+UniAnn", "EviAnn + CNN-Mamba", CNN, "D", (92, 63), "center"),
        ("og", "EviAnn+OrionGeno", "EviAnn + OrionGeno", OG, "D", (92, 87), "center"),
    ],
}
TITLES = {"Dmel": "Dmel chrX+  (1,070 loci)", "Human": "Human chr1+  (1,027 loci)"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-stem", type=Path,
                        default=Path("results/oriongeno_human_chr1_v1/oriongeno_prsn"))
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Liberation Sans", "Helvetica", "DejaVu Sans"]})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
    grid = np.linspace(30, 100, 300)
    for ax, species in zip(axes, ("Dmel", "Human")):
        m = {k: metrics(p) for k, p in SOURCES[species].items()}
        for f1 in (40, 50, 60, 70, 80, 90):
            sn = grid[grid > f1 / 2 + 0.01]
            pr = f1 * sn / (2 * sn - f1)
            keep = (pr >= 30) & (pr <= 100)
            ax.plot(sn[keep], pr[keep], color=GRID, linewidth=1, zorder=1)
            top = f1 * 100 / (200 - f1)  # Sn where this curve meets Pr = 100
            if top >= 30:
                ax.text(top, 100.8, f"F1 {f1}", fontsize=8, color="#9c9c9c",
                        ha="center", va="bottom")
        for key, method, label, color, marker, (lx, ly), ha in POINTS[species]:
            row = m[key][method]
            sn, pr, f1 = float(row["sn"]), float(row["pr"]), float(row["f1"])
            ax.scatter(sn, pr, s=110 if marker == "o" else 95, marker=marker, color=color,
                       edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(f"{label}\nSn {sn:.1f} · Pr {pr:.1f}", (sn, pr), xytext=(lx, ly),
                        textcoords="data", fontsize=8.5, color=INK, ha=ha, va="center",
                        annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.8,
                                        shrinkA=2, shrinkB=6))
        ax.set_xlim(30, 100)
        ax.set_ylim(30, 100)
        ax.set_aspect("equal")
        ax.set_xlabel("Locus sensitivity (%)", color=INK2, fontsize=10)
        ax.set_title(TITLES[species], loc="left", color=INK, fontsize=12, fontweight="bold", pad=22)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK2, length=0)
    axes[0].set_ylabel("Locus precision (%)", color=INK2, fontsize=10)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=EVI, markersize=9, label="EviAnn"),
        plt.Line2D([], [], marker="o", linestyle="", color=CNN, markersize=9,
                   label="CNN-Mamba + UniAnn"),
        plt.Line2D([], [], marker="o", linestyle="", color=OG, markersize=9, label="OrionGeno"),
        plt.Line2D([], [], marker="o", linestyle="", color="#666666", markersize=8,
                   markerfacecolor="white", label="model alone"),
        plt.Line2D([], [], marker="D", linestyle="", color="#666666", markersize=7,
                   markerfacecolor="white", label="merged with EviAnn"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9.5,
               labelcolor=INK, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.01, -0.07,
             "Strict gffcompare (--strict-match -e 0), plus strand. Dmel: Coleoptera-evidence EviAnn, "
             "CNN-Mamba = w1 logit average. Human: Rodentia-evidence EviAnn, CNN-Mamba = homelab "
             "(chr1 in training).\nOrionGeno = released v1.0.2 weights (Arthopoda / Mammalia) with "
             "species conditioning; Human was not in OrionGeno training.",
             fontsize=8, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for suffix in (".png", ".pdf"):
        fig.savefig(args.output_stem.with_suffix(suffix), dpi=300, bbox_inches="tight",
                    facecolor="white")
    print(args.output_stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
