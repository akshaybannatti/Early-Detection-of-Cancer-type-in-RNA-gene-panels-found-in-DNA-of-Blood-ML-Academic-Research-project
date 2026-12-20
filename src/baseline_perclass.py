"""Per-class recall for the top-2000-gene linear SVM baseline.

The frozen baseline (results_pancan/baselines_top2000_*) saved only accuracy and macro-F1, so per-class
recall (e.g. READ) is not recoverable from it. This script refits the same model on the same outer folds:
2,000 highest-variance genes chosen on training rows, VarianceThreshold + StandardScaler on training rows,
LinearSVC with fixed C=0.1 (no inner tuning). It checks each fold's accuracy against the saved per-fold file.
Writes only into --out (results_extra); results_pancan is never touched.

    python src/baseline_perclass.py --data-dir data/pancan --out results_extra --n-jobs 5
"""
import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C
from baselines import prep


def fold_job(fold, tr, te, X, y, seed, top_var):
    Xtr, Xte = X[tr], X[te]
    keep = np.argsort(Xtr.var(axis=0))[::-1][:top_var]
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    pre = prep().fit(Xtr)
    m = C.make_classifier("linear_svm", {"C": 0.1}, seed).fit(pre.transform(Xtr), y[tr])
    return fold, te, m.predict(pre.transform(Xte))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--results", default="results_pancan")
    ap.add_argument("--out", default="results_extra")
    ap.add_argument("--top-var", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    folds = C.outer_folds(y, a.seed)
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(fold_job)(i, tr, te, X, y, a.seed, a.top_var) for i, (tr, te) in enumerate(folds))

    pred = np.full(len(y), -1)
    saved = pd.read_csv(f"{a.results}/baselines_top{a.top_var}_per_fold.csv")
    saved = saved[saved.model == f"linear_svm_top{a.top_var}_genes"].set_index("fold")
    print("fold-level check against the saved baseline (new accuracy vs saved accuracy):")
    for fold, te, p in sorted(res, key=lambda r: r[0]):
        pred[te] = p
        acc = float((p == y[te]).mean())
        print(f"  fold {fold}: new {acc:.4f}  saved {saved.loc[fold, 'accuracy']:.4f}  diff {acc - saved.loc[fold, 'accuracy']:+.4f}")
    assert (pred >= 0).all()

    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame({"sample": np.arange(len(y)), "y_true_name": np.array(classes)[y],
                  "y_pred_name": np.array(classes)[pred]}).to_csv(
        f"{a.out}/baseline_top{a.top_var}_predictions.csv", index=False)

    rows = []
    for ci, c in enumerate(classes):
        n = int((y == ci).sum())
        rows.append(dict(cls=c, n=n, recall=float((pred[y == ci] == ci).mean()),
                         precision=float((y[pred == ci] == ci).mean()) if (pred == ci).any() else np.nan))
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{a.out}/baseline_top{a.top_var}_per_class.csv", index=False)
    print(f"\npooled accuracy {float((pred == y).mean()):.4f}   macro recall {tab.recall.mean():.4f}")
    print("\nlowest-recall classes:")
    print(tab.sort_values("recall").head(6).round(3).to_string(index=False))
    for c in ("COAD", "READ"):
        ci = list(classes).index(c)
        m = y == ci
        other = "READ" if c == "COAD" else "COAD"
        oi = list(classes).index(other)
        print(f"{c}: n={int(m.sum())}  recall {float((pred[m] == ci).mean()):.3f}  "
              f"called {other} {float((pred[m] == oi).mean()):.3f}")


if __name__ == "__main__":
    main()
