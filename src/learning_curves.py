"""Learning curves: accuracy vs number of training samples at a fixed panel size.

For each outer fold, the outer-training set is subsampled (stratified) to a fraction of its size;
the selector (ANOVA or L1) and the classifier are refit on that subsample only; the same untouched
outer test fold is scored. Hyperparameters are fixed (no tuning), so nothing is chosen using test data.

    python src/learning_curves.py [--data-dir data/raw] [--n-jobs 4]
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import common as C

FIXED = {"logreg_l1": {"C": 1.0}, "linear_svm": {"C": 0.1}, "random_forest": {}}
FRACTIONS = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
CONFIGS = [("l1", 10), ("anova", 20)]     # (selector, panel size)
REPS = 3                                  # random subsamples per fraction


def run(fold, tr, te, sel_kind, k, frac, rep, X, y, seed):
    rng_seed = seed * 1000 + fold * 100 + rep
    if frac < 1.0:
        sub, _ = train_test_split(tr, train_size=frac, stratify=y[tr], random_state=rng_seed)
    else:
        sub = tr
    sel = C.make_selector(sel_kind, k).fit(X[sub], y[sub])
    A, B = sel.transform(X[sub]), sel.transform(X[te])
    rows = []
    for name, params in FIXED.items():
        p = C.make_classifier(name, params, seed).fit(A, y[sub]).predict(B)
        rows.append(dict(fold=fold, selector=sel_kind, k=k, frac=frac, rep=rep, n_train=len(sub),
                         model=name, accuracy=accuracy_score(y[te], p),
                         macro_f1=f1_score(y[te], p, average="macro")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    folds = C.outer_folds(y, a.seed)
    jobs = [(i, tr, te, s, k, f, r) for i, (tr, te) in enumerate(folds) for s, k in CONFIGS
            for f in FRACTIONS for r in (range(REPS) if f < 1.0 else [0])]
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(run)(i, tr, te, s, k, f, r, X, y, a.seed) for i, tr, te, s, k, f, r in jobs)
    df = pd.DataFrame([row for rows in res for row in rows])
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    df.to_csv(f"{a.out}/learning_curves.csv", index=False)

    g = (df.groupby(["selector", "k", "model", "frac"])
           .agg(n_train=("n_train", "mean"), mean=("accuracy", "mean"), std=("accuracy", "std"))
           .reset_index())
    g.round(4).to_csv(f"{a.out}/learning_curves_summary.csv", index=False)
    print("mean test accuracy by fraction of the training set used")
    print(g.pivot_table(index=["selector", "k", "model"], columns="frac", values="mean").round(3)
          .to_string())

    colors = {"logreg_l1": "#1f77b4", "linear_svm": "#d62728", "random_forest": "#2ca02c"}
    fig, axes = plt.subplots(1, len(CONFIGS), figsize=(10, 3.8), sharey=True)
    for ax, (s, k) in zip(axes, CONFIGS):
        for model, d in g[(g.selector == s) & (g.k == k)].groupby("model"):
            d = d.sort_values("n_train")
            ax.errorbar(d.n_train, d["mean"], yerr=d["std"], marker="o", ms=4, capsize=2,
                        label=model, color=colors[model])
        ax.set_xscale("log")
        ax.set_xlabel("training samples")
        ax.set_title(f"{s.upper()} selector, {k} genes")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy (mean ± sd over folds, subsamples)")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{a.out}/figures/learning_curves.png", dpi=160)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
