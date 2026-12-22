#!/usr/bin/env python3
"""Table figure of all averaging strategies on Dmel chrX+ (weight space vs score space),
including the top-k (ap2/ap3/ap4/vl4) run. Cells: mean over seeds (paired Δ vs the
seed's own single checkpoint). Rows still running show n<5. Safe to re-run mid-way.
Writes results/coleoptera_w1_checkpoint_average_topk_v1/figures/averaging_table.{png,pdf,tsv}.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_averaging_strategies as S  # noqa: E402

ROOT = S.ROOT
STRAT_DIR = ROOT / "results" / S.TAG
TOPK_TAG = "coleoptera_w1_checkpoint_average_topk_v1"
OUT = ROOT / "results" / TOPK_TAG / "figures"
LRS = list(S.LRS)
METRICS = [("EU_f1", "EviAnn+UniAnn F1"), ("UniAnn_f1", "UniAnn F1")]

GROUPS = [
    ("Weight avg · fixed window", [("pm1", "b−1 … b+1"), ("pm2", "b−2 … b+2"), ("fwd2", "b … b+2"),
                                   ("w4b", "b−2 … b+1"), ("w4f", "b−1 … b+2")]),
    ("Weight avg · top val AP", [("ap2", "top-2 val-AP epochs"), ("ap3", "top-3 val-AP epochs"),
                                 ("ap4", "top-4 val-AP epochs")]),
    ("Score avg · within seed (b±1)", [("prob_pm1", "mean of probabilities"), ("logit_pm1", "mean of logits")]),
    ("Score avg · 5-seed ensemble", [("prob/seeds_single", "probs, 5 × b"), ("logit/seeds_single", "logits, 5 × b"),
                                     ("prob/seeds_weight_pm1", "probs, 5 × weight-avg b±1"),
                                     ("logit/seeds_weight_pm1", "logits, 5 × weight-avg b±1")]),
]


def topk_rows():
    st = pd.read_csv(ROOT / "results" / TOPK_TAG / "strategies.tsv", sep="\t", dtype={"lr": str})
    rows = []
    for lr, (sweep, etag) in S.LRS.items():
        ps = pd.read_csv(ROOT / "results" / sweep / "per_seed.tsv", sep="\t")
        for seed, b in zip(ps.seed.astype(int), ps.best_epoch.astype(int)):
            base = S.metrics(f"{etag}/seed{seed}/epoch{b:03d}")
            for r in st[(st.lr == lr) & (st.seed == seed)].itertuples():
                m = S.metrics(r.eval_subtag)
                if m and base:
                    rows.append({"lr": lr, "seed": seed, "strategy": r.strategy,
                                 **{k: m[k] for k, _ in METRICS},
                                 **{f"d_{k}": m[k] - base[k] for k, _ in METRICS}})
    return pd.DataFrame(rows)


def main():
    # cell[(strategy, lr, metric)] = (mean, delta, n)
    cell = {}
    per_seed = pd.read_csv(STRAT_DIR / "per_seed.tsv", sep="\t", dtype={"lr": str})
    single = per_seed[per_seed.strategy == "single"].set_index(["lr", "seed"])
    for (lr, strat), g in per_seed.groupby(["lr", "strategy"]):
        for k, _ in METRICS:
            d = g.set_index("seed")[k] - single.loc[lr][k].reindex(g.seed).values
            cell[(strat, lr, k)] = (g[k].mean(), d.mean(), len(g), g[k].std())
    tk = topk_rows()
    for (lr, strat), g in tk.groupby(["lr", "strategy"]):
        if strat == "vl4" or strat.startswith("ap"):
            for k, _ in METRICS:
                cell[(strat, lr, k)] = (g[k].mean(), g[f"d_{k}"].mean(), len(g), g[k].std())
    ens = pd.read_csv(STRAT_DIR / "seed_ensembles.tsv", sep="\t", dtype={"lr": str})
    for r in ens.itertuples():
        for k, _ in METRICS:
            v = getattr(r, k)
            cell[(f"{r.method}/{r.ensemble}", r.lr, k)] = (v, v - single.loc[r.lr][k].mean(), 1, float("nan"))

    cols = [(lr, k) for lr in LRS for k, _ in METRICS]
    # best Δ per column among per-seed strategies (ensembles excluded), complete rows only
    best = {}
    for c in cols:
        cands = [(cell[(s, *c)][1], s) for g, items in GROUPS if "5-seed" not in g for s, _ in items
                 if (s, *c) in cell and cell[(s, *c)][2] == 5]
        best[c] = max(cands)[1] if cands else None

    table, tsv = [], []
    for gname, items in GROUPS:
        table.append(("group", gname, [""] * len(cols), [None] * len(cols)))
        for s, label in items:
            texts, marks = [], []
            for c in cols:
                v = cell.get((s, *c))
                if v is None:
                    texts.append("running" if s in ("ap2", "ap3", "ap4") else "—")
                    marks.append("na")
                    continue
                mean, d, n, sd = v
                t = f"{mean:.2f}" if pd.isna(sd) else f"{mean:.2f} ± {sd:.2f}"
                partial = s.startswith("ap") and n < 5
                texts.append((t, n) if partial else t)
                marks.append("partial" if partial else ("best" if best[c] == s else ("neg" if d < 0 else "pos")))
                tsv.append({"group": gname, "strategy": s, "label": label, "lr": c[0], "metric": c[1],
                            "mean": round(mean, 3), "sd": round(sd, 3), "delta_vs_single": round(d, 3), "n": n})
            table.append(("row", label, texts, marks))
    singles = [f"{single.loc[lr][k].mean():.2f} ± {single.loc[lr][k].std():.2f}" for lr, k in cols]
    table.insert(0, ("single", "single checkpoint b (baseline)", singles, [None] * len(cols)))

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tsv).to_csv(OUT / "averaging_table.tsv", sep="\t", index=False)

    nrow = len(table)
    fig_h = 1.5 + 0.32 * nrow
    fig, ax = plt.subplots(figsize=(17, fig_h))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(nrow + 4.2, -0.2)
    x_label, x0, w = 0.0, 0.25, 0.75 / len(cols)
    for i, lr in enumerate(LRS):
        xc = x0 + w * (2 * i + 1)
        ax.text(xc, 0.2, f"peak lr {lr}", ha="center", va="center", fontsize=12, weight="bold")
        ax.plot([x0 + w * 2 * i + 0.005, x0 + w * 2 * (i + 1) - 0.005], [0.55, 0.55], color="#555", lw=0.8)
        for j, (_, name) in enumerate(METRICS):
            ax.text(x0 + w * (2 * i + j + 0.5), 0.95, name, ha="center", va="center", fontsize=10, color="#333")
    colour = {"best": "#0b6e2e", "pos": "#222", "neg": "#b3261e", "na": "#999", "partial": "#777"}
    y = 1.6
    for kind, label, texts, marks in table:
        if kind == "group":
            y += 0.25
            ax.text(x_label, y, label, ha="left", va="center", fontsize=11, weight="bold")
            ax.plot([0, 1], [y + 0.5, y + 0.5], color="#ddd", lw=0.6)
        else:
            if kind == "single":
                ax.add_patch(plt.Rectangle((0, y - 0.45), 1, 0.9, color="#f1f1f1", zorder=0))
            ax.text(x_label + 0.015, y, label, ha="left", va="center", fontsize=10,
                    style="italic" if kind == "single" else "normal")
            for j, (t, m) in enumerate(zip(texts, marks)):
                if m == "best":
                    ax.add_patch(plt.Rectangle((x0 + w * j + 0.003, y - 0.42), w - 0.006, 0.84,
                                               color="#dff3e4", zorder=0))
                if isinstance(t, tuple):
                    t, n = t
                    ax.text(x0 + w * (j + 0.5), y + 0.5, f"{n}/5 seeds so far", ha="center", va="center",
                            fontsize=7, color="#999")
                ax.text(x0 + w * (j + 0.5), y, t, ha="center", va="center", fontsize=10,
                        color=colour.get(m, "#222"), weight="bold" if m == "best" else "normal",
                        family="DejaVu Sans Mono")
        y += 1.35 if any(isinstance(t, tuple) for t in texts) else 1
    ax.text(0, y + 0.4,
            "Dmel chrX+ (strict gffcompare, UniAnn 08eaf15); Coleoptera-evidence EviAnn labels, 1 kb per-isoform windows, "
            "fixed 15 epochs, seeds 42–46.\nCell = mean ± SD over 5 seeds (one model per seed). 5-seed ensembles combine "
            "all 5 seeds into one model, so they have one value and no SD. b = best epoch by validation AP.\n"
            "Green = best per-seed strategy in the column (complete rows only); red = mean below the single checkpoint.\nGrey cells (k/5 seeds) are still being evaluated "
            "(run coleoptera_w1_checkpoint_average_topk_v1).", fontsize=8.5, color="#555", va="top")
    fig.savefig(OUT / "averaging_table.png", dpi=160, bbox_inches="tight")
    fig.savefig(OUT / "averaging_table.pdf", bbox_inches="tight")
    print(OUT / "averaging_table.png")


if __name__ == "__main__":
    main()
