"""Cross-site (leave-sites-out) nested CV for the panel sweep.

Standard CV puts samples from the same TCGA tissue source site (TSS, barcode characters 5-6) in both train and
test, so site-specific batch effects can help the classifier. Here whole sites are held out together:
StratifiedGroupKFold keeps every site entirely inside one outer test fold (class balance kept as well as possible).
The inner hyperparameter CV is grouped by site too. Same selectors, grids and models as panel_sweep.py.

    python src/cross_site_cv.py --data-dir data/pancan --out results_extra --n-jobs 5 --ks 10 20 50 100

Writes <out>/cross_site_metrics.csv, cross_site_predictions.csv, cross_site_folds.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import common as C


def site_groups(data_dir):
    """TSS code of every kept sample, aligned with C.load_data (same MIN_CLASS filter)."""
    lab = pd.read_csv(f"{data_dir}/labels.csv")
    keep = lab["label"].astype(str).map(lab["label"].astype(str).value_counts()) >= C.MIN_CLASS
    ids = lab.loc[keep.values, "sample_id"].astype(str).str.slice(5, 7).values
    return ids


def run_cell(fold, tr, te, selector, k, X, y, groups, seed):
    Xtr, ytr, Xte, yte, gtr = X[tr], y[tr], X[te], y[te], groups[tr]
    inner = list(StratifiedGroupKFold(C.N_INNER, shuffle=True, random_state=seed)
                 .split(np.zeros(len(ytr)), ytr, gtr))
    scores = {n: [[] for _ in g] for n, g in C.GRIDS.items()}
    for itr, iva in inner:
        sel = C.make_selector(selector, k).fit(Xtr[itr], ytr[itr])
        A, B = sel.transform(Xtr[itr]), sel.transform(Xtr[iva])
        for name, grid in C.GRIDS.items():
            if len(grid) == 1:
                continue
            for gi, params in enumerate(grid):
                m = C.make_classifier(name, params, seed).fit(A, ytr[itr])
                scores[name][gi].append(m.score(B, ytr[iva]))
    sel = C.make_selector(selector, k).fit(Xtr, ytr)
    A, B = sel.transform(Xtr), sel.transform(Xte)
    metrics, preds = [], []
    for name, grid in C.GRIDS.items():
        best = 0 if len(grid) == 1 else int(np.argmax([np.mean(s) for s in scores[name]]))
        p = C.make_classifier(name, grid[best], seed).fit(A, ytr).predict(B)
        metrics.append(dict(fold=fold, selector=selector, k=k, model=name, best_param=str(grid[best]),
                            accuracy=accuracy_score(yte, p), macro_f1=f1_score(yte, p, average="macro")))
        preds.append(pd.DataFrame(dict(fold=fold, selector=selector, k=k, model=name,
                                       sample=te, y_true=yte, y_pred=p)))
    return metrics, pd.concat(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pancan")
    ap.add_argument("--out", default="results_extra")
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50, 100])
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    groups = site_groups(a.data_dir)
    assert len(groups) == len(y), "labels.csv and data rows disagree"
    print("data", X.shape, "sites", len(set(groups)), "seed", a.seed, "panel sizes", a.ks)
    folds = list(StratifiedGroupKFold(C.N_OUTER, shuffle=True, random_state=a.seed)
                 .split(np.zeros(len(y)), y, groups))
    for i, (tr, te) in enumerate(folds):          # sanity: no site on both sides
        assert not set(groups[tr]) & set(groups[te]), "site leaked across train/test"
    fold_info = pd.DataFrame([dict(fold=i, n_train=len(tr), n_test=len(te),
                                   n_test_sites=len(set(groups[te])),
                                   n_test_classes=len(set(y[te]))) for i, (tr, te) in enumerate(folds)])
    print(fold_info.to_string(index=False))

    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(run_cell)(i, tr, te, s, k, X, y, groups, a.seed)
        for i, (tr, te) in enumerate(folds) for s in ("anova", "l1") for k in a.ks)
    os.makedirs(a.out, exist_ok=True)
    metrics = pd.DataFrame([m for r in res for m in r[0]])
    preds = pd.concat([r[1] for r in res])
    preds["y_true_name"] = classes[preds.y_true.values]
    preds["y_pred_name"] = classes[preds.y_pred.values]
    metrics.to_csv(f"{a.out}/cross_site_metrics.csv", index=False)
    preds.to_csv(f"{a.out}/cross_site_predictions.csv", index=False)
    fold_info.to_csv(f"{a.out}/cross_site_folds.csv", index=False)
    print(metrics.groupby(["selector", "model", "k"])[["accuracy", "macro_f1"]].mean().round(4)
          .unstack("k")["accuracy"].to_string())
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
