"""Elastic-net gene ranking vs L1 and ANOVA, same nested folds, fixed hyperparameters.

L1 picks one gene out of a correlated group more or less arbitrarily. An elastic net (L1 + L2) spreads weight
over correlated genes, which may give panels that are more stable across folds. For every outer fold and
selector the genes are ranked ONCE on the training rows (the ranking does not depend on k, so the top-k panels
are nested), then each panel size is scored on the untouched test fold with fixed-hyperparameter models.

  anova      F score
  l1         ANOVA prefilter 1000, standardize, L1 logistic (OvR), rank by summed |weight|  (as in common.py)
  enet<r>    same, but elastic net with l1_ratio=r (saga solver)

    python src/elastic_net_panel.py --data-dir data/pancan --out results_extra --n-jobs 5 --ratios 0.5 0.2

Writes <out>/elastic_net_metrics.csv, elastic_net_stability.csv, elastic_net_panels.json
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.feature_selection import VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

import common as C
import panel_utils as U

CMAX = 0.5   # same C as the L1 ranking step in common.py


def make_enet(ratio, c=CMAX, seed=0):
    ver = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if ver >= (1, 8):
            base = LogisticRegression(l1_ratio=ratio, solver="saga", C=c, max_iter=300, tol=1e-3,
                                      random_state=seed)
        else:
            base = LogisticRegression(penalty="elasticnet", l1_ratio=ratio, solver="saga", C=c,
                                      max_iter=300, tol=1e-3, random_state=seed)
    return OneVsRestClassifier(base)


def rank(kind, X, y, topn, seed):
    """Column indices of the top `topn` genes, best first. Training rows only."""
    if kind in ("anova", "l1"):
        return U.rank_genes(kind, X, y, topn)
    ratio = float(kind.replace("enet", ""))
    keep = np.flatnonzero(VarianceThreshold(0.0).fit(X).get_support())
    Xv = X[:, keep]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = np.nan_to_num(f_classif(Xv, y)[0])
    pre = np.argsort(-F)[: C.PREFILTER]
    Z = StandardScaler().fit_transform(Xv[:, pre])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = make_enet(ratio, seed=seed).fit(Z, y)
    w = np.abs(np.vstack([e.coef_.ravel() for e in m.estimators_])).sum(axis=0)
    nonzero = int((w > 0).sum())
    return keep[pre[np.lexsort((-F[pre], -w))[:topn]]], nonzero


def run(fold, tr, te, kind, ks, X, y, seed):
    t0 = time.time()
    out = rank(kind, X[tr], y[tr], max(ks), seed)
    nonzero = None
    if isinstance(out, tuple):
        out, nonzero = out
    rows = []
    for k in ks:
        idx = out[:k]
        for model in ("logreg_l1", "linear_svm"):
            acc, f1, _ = U.score_panel(model, X[tr], y[tr], X[te], y[te], idx, seed)
            rows.append(dict(fold=fold, selector=kind, k=k, model=model, accuracy=acc, macro_f1=f1,
                             n_nonzero_prefilter=nonzero, fit_s=round(time.time() - t0, 1)))
    return rows, (fold, kind, out.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pancan")
    ap.add_argument("--out", default="results_extra")
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50, 100])
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.5, 0.2])
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    kinds = ["anova", "l1"] + [f"enet{r:g}" for r in a.ratios]
    folds = C.outer_folds(y, a.seed)
    print("data", X.shape, "selectors", kinds, "ks", a.ks)
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(run)(i, tr, te, kd, a.ks, X, y, a.seed) for i, (tr, te) in enumerate(folds) for kd in kinds)
    os.makedirs(a.out, exist_ok=True)
    df = pd.DataFrame([r for rows, _ in res for r in rows])
    df.to_csv(f"{a.out}/elastic_net_metrics.csv", index=False)
    panels = {f"{f}|{kd}": p for _, (f, kd, p) in res}
    with open(f"{a.out}/elastic_net_panels.json", "w") as fh:
        json.dump(panels, fh)

    # stability of the top-k panel across outer folds (gene Jaccard and correlated-group Jaccard)
    used = {g for p in panels.values() for g in p[: max(a.ks)]}
    cl = U.cluster_map(X, used)
    srows = []
    for kd in kinds:
        for k in a.ks:
            ps = [panels[f"{f}|{kd}"][:k] for f in range(len(folds))]
            pairs = [(p, q) for i, p in enumerate(ps) for q in ps[i + 1:]]
            srows.append(dict(selector=kd, k=k,
                              gene_jaccard=np.mean([U.jaccard(p, q) for p, q in pairs]),
                              group_jaccard=np.mean([U.jaccard({cl[g] for g in p}, {cl[g] for g in q})
                                                     for p, q in pairs])))
    st = pd.DataFrame(srows).round(3)
    st.to_csv(f"{a.out}/elastic_net_stability.csv", index=False)

    acc = df.groupby(["model", "selector", "k"]).accuracy.mean().round(4).unstack("k")
    print("\n=== test accuracy, fixed hyperparameters (mean over outer folds) ===")
    print(acc.to_string())
    print("\n=== panel stability across the 5 outer folds (Jaccard) ===")
    print(st.pivot_table(index="selector", columns="k", values=["gene_jaccard", "group_jaccard"]).to_string())
    nz = df[df.selector.str.startswith("enet")].groupby("selector").n_nonzero_prefilter.mean()
    print("\nmean nonzero genes of 1000 after the elastic-net fit:\n", nz.round(0).to_string())
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
