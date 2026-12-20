"""Select genes for STABILITY, not for one fitted model.

Inside each outer training fold:
  single     the usual panel: selector fit once on the training patients.
  stability  the selector is refit on B bootstrap resamples of the training patients; the panel is the
             k genes picked most often (ties broken by ANOVA F score on the training rows).
Both panels are scored on the untouched test fold with fixed-hyperparameter models.

Reproducibility test: the training rows are split into two random halves, each method builds a panel
from each half, and the two panels are compared (Jaccard, for single genes and for correlated-gene
groups). A method that picks genes for stability should agree with itself more often.

    python src/stable_panel.py [--data-dir data/raw] [--n-jobs 4] [--ks 10 20] [--n-boot 30]
"""
import argparse
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import f_classif
from sklearn.model_selection import StratifiedKFold

import common as C
import panel_utils as U


def stability_panel(kind, k, X, y, genes, gidx, B, rng):
    """k most frequently selected genes over B bootstrap resamples of the rows of X."""
    counts = np.zeros(X.shape[1], dtype=int)
    for _ in range(B):
        boot = rng.choice(len(y), size=len(y), replace=True)
        counts[U.fit_panel(kind, k, X[boot], y[boot], genes, gidx)] += 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = np.nan_to_num(f_classif(X, y)[0])
    return np.lexsort((-F, -counts))[:k], counts


def run(fold, tr, te, kind, k, X, y, genes, gidx, seed, B, B_half, reps):
    rng = np.random.default_rng(seed * 1000 + fold * 10 + k)
    Xtr, ytr = X[tr], y[tr]
    single = U.fit_panel(kind, k, Xtr, ytr, genes, gidx)
    stab, counts = stability_panel(kind, k, Xtr, ytr, genes, gidx, B, rng)
    rows = []
    for method, idx in (("single", single), ("stability", stab)):
        for model in U.FIXED:
            acc, f1, _ = U.score_panel(model, Xtr, ytr, X[te], y[te], idx, seed)
            rows.append(dict(fold=fold, selector=kind, k=k, method=method, model=model,
                             accuracy=acc, macro_f1=f1))
    halves = []
    for r in range(reps):
        sk = StratifiedKFold(2, shuffle=True, random_state=seed * 100 + fold * 10 + r)
        pair = {"single": [], "stability": []}
        for h in sk.split(np.zeros(len(ytr)), ytr):
            hi = h[1]                                   # one half of the training rows
            pair["single"].append(U.fit_panel(kind, k, Xtr[hi], ytr[hi], genes, gidx))
            pair["stability"].append(stability_panel(kind, k, Xtr[hi], ytr[hi], genes, gidx,
                                                     B_half, rng)[0])
        halves.append(pair)
    meta = dict(fold=fold, selector=kind, k=k, single=single.tolist(), stability=stab.tolist(),
                halves=[{m: [p.tolist() for p in v] for m, v in h.items()} for h in halves],
                freq_of_stability_genes=(counts[stab] / B).round(3).tolist())
    return rows, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--n-boot", type=int, default=30, help="bootstraps for the main panels")
    ap.add_argument("--n-boot-half", type=int, default=20, help="bootstraps inside each half")
    ap.add_argument("--reps", type=int, default=2, help="random half-splits per outer fold")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    gidx = U.gene_index(genes)
    folds = C.outer_folds(y, a.seed)
    jobs = [(i, tr, te, s, k) for i, (tr, te) in enumerate(folds) for s in ("anova", "l1") for k in a.ks]
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(run)(i, tr, te, s, k, X, y, genes, gidx, a.seed, a.n_boot, a.n_boot_half, a.reps)
        for i, tr, te, s, k in jobs)
    df = pd.DataFrame([r for rows, _ in res for r in rows])
    metas = [m for _, m in res]
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    df.to_csv(f"{a.out}/stable_panel_metrics.csv", index=False)

    used = {g for m in metas for g in m["single"] + m["stability"]}
    used |= {g for m in metas for h in m["halves"] for v in h.values() for p in v for g in p}
    cl = U.cluster_map(X, used)
    rep_rows, cross_rows = [], []
    for m in metas:
        for h in m["halves"]:
            for method, (p1, p2) in h.items():
                rep_rows.append(dict(selector=m["selector"], k=m["k"], method=method,
                                     gene_jaccard=U.jaccard(p1, p2),
                                     group_jaccard=U.jaccard({cl[g] for g in p1}, {cl[g] for g in p2})))
    rep = (pd.DataFrame(rep_rows).groupby(["selector", "k", "method"])
           .agg(gene_jaccard=("gene_jaccard", "mean"), gene_sd=("gene_jaccard", "std"),
                group_jaccard=("group_jaccard", "mean"), group_sd=("group_jaccard", "std"),
                n=("gene_jaccard", "size")).reset_index().round(3))
    rep.to_csv(f"{a.out}/stable_panel_reproducibility.csv", index=False)
    pd.Series(metas).to_json(f"{a.out}/stable_panel_panels.json")

    # stability of each method's FINAL panel across the outer folds
    for (s, k, method), _ in df.groupby(["selector", "k", "method"]):
        ps = [m[method] for m in metas if m["selector"] == s and m["k"] == k]
        js = [U.jaccard(p, q) for i, p in enumerate(ps) for q in ps[i + 1:]]
        cross_rows.append(dict(selector=s, k=k, method=method, across_fold_gene_jaccard=np.mean(js),
                               across_fold_group_jaccard=np.mean(
                                   [U.jaccard({cl[g] for g in p}, {cl[g] for g in q})
                                    for i, p in enumerate(ps) for q in ps[i + 1:]])))
    cross = pd.DataFrame(cross_rows).round(3)
    cross.to_csv(f"{a.out}/stable_panel_across_folds.csv", index=False)

    acc = (df.groupby(["selector", "k", "method", "model"]).accuracy.agg(["mean", "std"])
           .reset_index().round(4))
    acc.to_csv(f"{a.out}/stable_panel_accuracy.csv", index=False)
    print("\n=== test accuracy (mean over outer folds) ===")
    print(acc.pivot_table(index=["selector", "k", "model"], columns="method", values="mean")
          .round(4).to_string())
    print("\n=== reproducibility between two halves of the training data (Jaccard) ===")
    print(rep.to_string(index=False))
    print("\n=== stability of the final panel across outer folds (Jaccard) ===")
    print(cross.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, s in zip(axes, ("anova", "l1")):
        d = rep[rep.selector == s]
        for method, st in (("single", "o-"), ("stability", "s--")):
            e = d[d.method == method]
            ax.errorbar(e.k, e.gene_jaccard, yerr=e.gene_sd, fmt=st, capsize=2, label=f"{method}: gene")
            ax.plot(e.k, e.group_jaccard, st[0] + ":", alpha=0.6, label=f"{method}: group")
        ax.set_xscale("log")
        ax.set_xlabel("panel size")
        ax.set_title(f"{s.upper()}: two halves of the training data")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Jaccard overlap of the two panels")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{a.out}/figures/stable_panel_reproducibility.png", dpi=160)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
