"""Baselines: majority-class guess and each model trained on ALL genes.

Same outer folds as the panel sweep. Hyperparameters are picked in the inner loop.

    python src/baselines.py [--data-dir data/raw] [--n-jobs 4]
"""
import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common as C


def prep():
    return make_pipeline(VarianceThreshold(0.0), StandardScaler())


def run_fold(fold, tr, te, X, y, seed, models=None, tune=True, top_var=0):
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    if top_var:   # keep the top_var highest-variance genes, ranked on the TRAINING rows only
        keep = np.argsort(Xtr.var(axis=0))[::-1][:top_var]
        Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    rows = []

    # majority-class guess
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    p = dummy.predict(Xte)
    rows.append(dict(fold=fold, model="majority", best_param="", accuracy=accuracy_score(yte, p),
                     macro_f1=f1_score(yte, p, average="macro"), seconds=0.0))

    # inner CV: pick hyperparameters (scaling refit inside every inner training split)
    inner = C.inner_folds(ytr, seed)
    for name, grid in C.GRIDS.items():
        if models and name not in models:
            continue
        t0 = time.time()
        scores = [[] for _ in grid]
        if tune and len(grid) > 1:
            for itr, iva in inner:
                pre = prep().fit(Xtr[itr])
                A, B = pre.transform(Xtr[itr]), pre.transform(Xtr[iva])
                for gi, params in enumerate(grid):
                    m = C.make_classifier(name, params, seed).fit(A, ytr[itr])
                    scores[gi].append(m.score(B, ytr[iva]))
            best = int(np.argmax([np.mean(s) for s in scores]))
        else:
            best = len(grid) // 2   # no tuning: the middle value (logreg C=1, SVM C=0.1, same as the panel experiments)
        pre = prep().fit(Xtr)
        m = C.make_classifier(name, grid[best], seed).fit(pre.transform(Xtr), ytr)
        p = m.predict(pre.transform(Xte))
        rows.append(dict(fold=fold, model=f"{name}_{'top%d_genes' % top_var if top_var else 'all_genes'}", best_param=str(grid[best]),
                         accuracy=accuracy_score(yte, p), macro_f1=f1_score(yte, p, average="macro"),
                         seconds=time.time() - t0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    ap.add_argument("--no-tune", action="store_true",
                    help="skip the inner CV and use fixed hyperparameters (much faster on big data)")
    ap.add_argument("--top-var", type=int, default=0,
                    help="use only the N highest-variance genes (chosen on training rows); 0 = all genes")
    ap.add_argument("--models", nargs="+", default=None,
                    help="subset of logreg_l1 linear_svm random_forest (all-genes L1 logreg can be slow on big data)")
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    print("data", X.shape, dict(zip(classes, np.bincount(y))))
    folds = C.outer_folds(y, a.seed)
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=10)(delayed(run_fold)(i, tr, te, X, y, a.seed, a.models, not a.no_tune, a.top_var)
                                    for i, (tr, te) in enumerate(folds))
    df = pd.DataFrame([r for rows in res for r in rows])
    out = pd.io.common.stringify_path(a.out)
    import os
    os.makedirs(out, exist_ok=True)
    df.to_csv(f"{out}/baselines{'_top%d' % a.top_var if a.top_var else ''}_per_fold.csv", index=False)
    summary = df.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4)
    summary.to_csv(f"{out}/baselines{'_top%d' % a.top_var if a.top_var else ''}_summary.csv")
    print(summary)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
