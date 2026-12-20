"""Nested-CV panel-size sweep.

For every outer fold, selector (anova, l1) and panel size k:
  * inner 3-fold CV: refit the selector on each inner training split, then pick the
    classifier hyperparameter with the best inner accuracy (no outer-test rows used);
  * refit the selector on the whole outer-training set, fit each classifier, score the
    outer test fold ONCE.

Outputs (in --out):  panel_sweep_metrics.csv, panel_sweep_predictions.csv, panel_sweep_panels.json

    python src/panel_sweep.py [--data-dir data/raw] [--n-jobs 4] [--seed 42] [--tag ""]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score

import common as C


def run_cell(fold, tr, te, selector, k, X, y, genes, seed):
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    inner = C.inner_folds(ytr, seed)

    # ---- inner loop: choose hyperparameters (selector refit on every inner split) ----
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

    # ---- outer: refit on full outer-training set, score the test fold once ----
    sel = C.make_selector(selector, k).fit(Xtr, ytr)
    A, B = sel.transform(Xtr), sel.transform(Xte)
    panel = C.panel_names(sel, genes)

    metrics, preds = [], []
    for name, grid in C.GRIDS.items():
        best = 0 if len(grid) == 1 else int(np.argmax([np.mean(s) for s in scores[name]]))
        m = C.make_classifier(name, grid[best], seed).fit(A, ytr)
        p = m.predict(B)
        metrics.append(dict(fold=fold, selector=selector, k=k, model=name,
                            best_param=str(grid[best]), accuracy=accuracy_score(yte, p),
                            macro_f1=f1_score(yte, p, average="macro")))
        preds.append(pd.DataFrame(dict(fold=fold, selector=selector, k=k, model=name,
                                       sample=te, y_true=yte, y_pred=p)))
    return metrics, pd.concat(preds), (f"{fold}|{selector}|{k}", panel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--ks", type=int, nargs="+", default=C.PANEL_SIZES)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _seed7")
    ap.add_argument("--permute-labels", action="store_true",
                    help="leakage sanity check: shuffle labels; accuracy should fall to ~chance")
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    if a.permute_labels:
        y = np.random.default_rng(0).permutation(y)
        print("LABELS PERMUTED: every score below should be near the majority-class rate")
    print("data", X.shape, "seed", a.seed, "panel sizes", a.ks)
    folds = C.outer_folds(y, a.seed)
    jobs = [(i, tr, te, s, k) for i, (tr, te) in enumerate(folds)
            for s in ("anova", "l1") for k in a.ks]
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(run_cell)(i, tr, te, s, k, X, y, genes, a.seed) for i, tr, te, s, k in jobs)

    os.makedirs(a.out, exist_ok=True)
    metrics = pd.DataFrame([m for r in res for m in r[0]])
    preds = pd.concat([r[1] for r in res])
    preds["y_true_name"] = classes[preds.y_true.values]
    preds["y_pred_name"] = classes[preds.y_pred.values]
    panels = dict(r[2] for r in res)
    metrics.to_csv(f"{a.out}/panel_sweep_metrics{a.tag}.csv", index=False)
    preds.to_csv(f"{a.out}/panel_sweep_predictions{a.tag}.csv", index=False)
    with open(f"{a.out}/panel_sweep_panels{a.tag}.json", "w") as f:
        json.dump(panels, f)

    summary = (metrics.groupby(["selector", "model", "k"])[["accuracy", "macro_f1"]]
               .mean().round(4).unstack("k"))
    print(summary["accuracy"].to_string())
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
