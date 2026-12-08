#!/usr/bin/env python3
"""Figure for results/coleoptera_w1_checkpoint_average_perisoform_v1/per_seed.tsv:
single 3L-mean-AP checkpoint vs weight averages around it, per-isoform windows, lr 3e-4 and 1e-4."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "results/coleoptera_w1_checkpoint_average_perisoform_v1"
df = pd.read_csv(out / "per_seed.tsv", sep="\t", dtype={"lr": str})
ORDER = ["single", "pm1", "pm2", "fwd2"]
TICKS = ["single\n(best b)", "avg\nb−1..b+1", "avg\nb−2..b+2", "avg\nb..b+2"]
COL = {"3e-4": "#2a78d6", "1e-4": "#eb6834"}
INK2, GRID = "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})
panels = [("EU_f1", "Strict locus F1 (%)", "(a) EviAnn+UniAnn F1"), ("gap_f1", "Gap-locus F1", "(b) Gap-locus F1"),
          ("UniAnn_f1", "Strict locus F1 (%)", "(c) UniAnn-alone F1"), ("AUPRC_mean", "Mean AUPRC", "(d) chrX+ AUPRC (4 sites)")]
fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
for ax, (col, yl, title) in zip(axes, panels):
    for i, (lr, g) in enumerate(df.groupby("lr", sort=False)):
        off = -0.12 if i == 0 else 0.12
        for _, s in g.groupby("seed"):
            s = s.set_index("checkpoint").loc[ORDER]
            ax.plot([x + off for x in range(4)], s[col], color=COL[lr], alpha=0.25, lw=1)
        m = g.groupby("checkpoint")[col].agg(["mean", "std"]).loc[ORDER]
        ax.errorbar([x + off for x in range(4)], m["mean"], yerr=m["std"], fmt="o-", color=COL[lr],
                    capsize=3, lw=2, ms=6, label=f"peak lr {lr}")
    ax.set_xticks(range(4), TICKS, fontsize=9)
    ax.set_ylabel(yl)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="y", color=GRID, lw=0.8)
axes[0].legend(frameon=False, fontsize=9, loc="lower right")
fig.suptitle("Checkpoint averaging around the 3L-mean-AP best epoch b (per-isoform windows, fixed 15 epochs, "
             "seeds 42–46; UniAnn 08eaf15, strict gffcompare on chrX+)", x=0.01, ha="left", fontsize=12)
fig.text(0.01, 0.01, "b is chosen on 3L validation only; window widths were fixed in advance, not tuned on chrX. "
         "Thin lines: individual seeds; markers: mean ± SD. chrX is in the training set.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
(out / "figures").mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(out / "figures" / f"checkpoint_average_windows.{ext}", dpi=200)
