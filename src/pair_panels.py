"""Small panels that tell SIMILAR cancers apart: a separate binary problem for each pair of classes.

For every pair, only the samples of those two classes are used. Panels of size k are selected inside
the training folds (ANOVA or L1) and scored on the held-out fold with fixed-hyperparameter models.
Metric: balanced accuracy (the two classes can have very different sizes). Reports the smallest panel
reaching --target, and ranks the pairs from hardest to easiest.

    python src/pair_panels.py [--data-dir data/raw] [--n-jobs 4]
    python src/pair_panels.py --pairs LUAD,BRCA KIRC,LUAD       # only these pairs (use on pan-cancer data)
"""
import argparse
import itertools
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

import common as C
import panel_utils as U

MODELS = ["logreg_l1", "linear_svm"]


def run(pair, fold, tr, te, kind, k, X, y, genes, gidx, seed):
    idx = U.fit_panel(kind, k, X[tr], y[tr], genes, gidx)
    rows = []
    for model in MODELS:
        _, _, pred = U.score_panel(model, X[tr], y[tr], X[te], y[te], idx, seed)
        rows.append(dict(pair=pair, fold=fold, selector=kind, k=k, model=model,
                         balanced_acc=balanced_accuracy_score(y[te], pred)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 5, 10, 20])
    ap.add_argument("--pairs", nargs="+", default=None, help="e.g. LUAD,BRCA KIRC,LUAD")
    ap.add_argument("--target", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    a = ap.parse_args()

    X, y_all, genes, classes = C.load_data(a.data_dir)
    gidx = U.gene_index(genes)
    cidx = {c: i for i, c in enumerate(classes)}
    pairs = ([tuple(p.split(",")) for p in a.pairs] if a.pairs
             else list(itertools.combinations(classes, 2)))
    jobs = []
    for c1, c2 in pairs:
        rows = np.flatnonzero((y_all == cidx[c1]) | (y_all == cidx[c2]))
        yb = (y_all[rows] == cidx[c2]).astype(int)
        nsp = int(min(5, np.bincount(yb).min()))
        if nsp < 2:
            print("skipping", c1, c2, "(too few samples)")
            continue
        Xp = X[rows]
        for f, (tr, te) in enumerate(StratifiedKFold(nsp, shuffle=True, random_state=a.seed)
                                     .split(np.zeros(len(yb)), yb)):
            for s in ("anova", "l1"):
                for k in a.ks:
                    jobs.append((f"{c1}-{c2}", f, tr, te, s, k, Xp, yb))
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(run)(p, f, tr, te, s, k, Xp, yb, genes, gidx, a.seed) for p, f, tr, te, s, k, Xp, yb in jobs)
    df = pd.DataFrame([r for rows in res for r in rows])
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    df.to_csv(f"{a.out}/pair_panels_runs.csv", index=False)

    g = (df.groupby(["pair", "selector", "model", "k"]).balanced_acc.mean().reset_index())
    g.round(4).to_csv(f"{a.out}/pair_panels_summary.csv", index=False)
    rows = []
    for (p, s, m), d in g.groupby(["pair", "selector", "model"]):
        ok = d[d.balanced_acc >= a.target].sort_values("k")
        rows.append(dict(pair=p, selector=s, model=m, smallest_k=int(ok.k.iloc[0]) if len(ok) else np.nan,
                         acc_at_k2=d[d.k == 2].balanced_acc.mean() if (d.k == 2).any() else np.nan,
                         acc_at_largest_k=d[d.k == d.k.max()].balanced_acc.iloc[0]))
    mn = pd.DataFrame(rows).round(4)
    mn.to_csv(f"{a.out}/pair_panels_min_size.csv", index=False)
    best = mn[(mn.model == "logreg_l1")].sort_values(["smallest_k", "acc_at_k2"], ascending=[False, True],
                                                    na_position="first")
    print(f"\n=== smallest panel with balanced accuracy >= {a.target} (hardest pairs first) ===")
    print(best.head(20).to_string(index=False))

    d = g[(g.model == "logreg_l1")]
    top = best[best.selector == "l1"].head(6).pair.tolist() or best.head(6).pair.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, s in zip(axes, ("anova", "l1")):
        for p in top:
            e = d[(d.pair == p) & (d.selector == s)].sort_values("k")
            ax.plot(e.k, e.balanced_acc, "o-", ms=3, label=p)
        ax.axhline(a.target, ls=":", color="gray")
        ax.set_xscale("log")
        ax.set_xlabel("panel size")
        ax.set_title(f"{s.upper()} selector, hardest pairs")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("balanced accuracy (logistic regression)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{a.out}/figures/pair_panels.png", dpi=160)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
