import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "runs/{}/seed42/chrxtrain/w10/results.json"
runs = [
 ("lr 3e-4, batch 40, warmup 201 (5 epochs)", "coleoptera_w10_perisoform_lr3e4_ga10_init_hmcsplicehuman_v1", "#d1495b", "o"),
 ("lr 1e-4, batch 8, warmup 1 (15 epochs)", "coleoptera_w10_perisoform_lr1e4_nowarmup_init_hmcsplicehuman_shuffle_v1", "#2e6f9e", "s"),
]
panels = [("mean_AP", "Validation mean AP (higher is better)"),
          ("validation_loss", "Validation loss (lower is better)"),
          ("train_loss", "Training loss (lower is better)")]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (key, title) in zip(axs, panels):
    for label, run, c, m in runs:
        h = json.load(open(R.format(run)))["history"]
        ax.plot([e["epoch"] for e in h], [e[key] for e in h], color=c, marker=m, lw=2, ms=6, label=label)
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel("epoch"); ax.set_xticks(range(1, 16, 2))
    ax.grid(alpha=.25); ax.spines[["top", "right"]].set_visible(False)
axs[0].legend(frameon=False, fontsize=9, loc="upper right")
fig.suptitle("Dmel 10 kb, Coleoptera EviAnn labels, H+M+C seed-42 init: lr 3e-4 vs lr 1e-4 (seed 42)", x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, .94))
out = "results/coleoptera_w10_lr3e4_test_v1/lr3e4_vs_lr1e4_hmc_init.png"
fig.savefig(out, dpi=150); print(out)
