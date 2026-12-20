"""Step 3 of the second-cohort check: train on TCGA only, test on CPTAC (an independent patient cohort).

The two cohorts were processed by different pipelines, so raw values are not comparable. Both are converted to
PER-SAMPLE RANKS over the genes present in both (rank / (n - 1), a monotone transform within each sample), which
removes pipeline-specific scale. Everything learned (gene ranking, scaler, classifier) is fit on TCGA training rows.

  tcga_cv   5-fold CV inside TCGA with the same rank features and genes, scored on the same classes -> the baseline
            for "what accuracy do rank features give without any cohort shift"
  cptac     models trained on ALL TCGA tumors (29 classes), scored on CPTAC patients of the mapped classes
Scoring uses the label mapping fixed in cptac_build.py. A CPTAC "GBM/LGG" patient is correct if the model says GBM or LGG.
Selectors ANOVA and L1 at several panel sizes, logistic regression with fixed C = 1 (no tuning on CPTAC).

    python src/cptac_eval.py --data-dir data/pancan --cptac data/cptac --out results_extra --n-jobs 5
Writes <out>/cptac_eval_summary.csv, cptac_eval_per_class.csv, cptac_eval_predictions.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler

import common as C
import panel_utils as U

GROUPS = {"BRCA": {"BRCA"}, "COAD": {"COAD"}, "GBM/LGG": {"GBM", "LGG"}, "HNSC": {"HNSC"}, "KIRC": {"KIRC"},
          "LUAD": {"LUAD"}, "LUSC": {"LUSC"}, "PAAD": {"PAAD"}, "SKCM": {"SKCM"}, "STAD": {"STAD"},
          "UCEC": {"UCEC"}}


def rank_rows(X, chunk=1000):
    out = np.empty(X.shape, dtype=np.float32)
    for i in range(0, len(X), chunk):
        r = rankdata(X[i:i + chunk], axis=1)
        out[i:i + chunk] = ((r - 1) / (X.shape[1] - 1)).astype(np.float32)
    return out


def fit_predict(kind, ks, Xtr, ytr, Xte, seed):
    """One gene ranking per selector (nested top-k panels); returns {k: predicted class index}."""
    order = U.rank_genes(kind, Xtr, ytr, max(ks))
    out = {}
    for k in ks:
        idx = order[:k]
        sc = StandardScaler().fit(Xtr[:, idx])
        m = C.make_classifier("logreg_l1", U.FIXED["logreg_l1"], seed).fit(sc.transform(Xtr[:, idx]), ytr)
        out[k] = m.predict(sc.transform(Xte[:, idx]))
    return out, order[:max(ks)]


def score(true_group, pred_names, groups=GROUPS):
    ok = np.array([p in groups[g] for g, p in zip(true_group, pred_names)])
    d = pd.DataFrame(dict(group=true_group, ok=ok))
    per = d.groupby("group").ok.mean()
    return ok.mean(), per.mean(), per


def cv_job(fold, tr, te, kind, ks, Xr, y, classes, seed):
    pred, _ = fit_predict(kind, ks, Xr[tr], y[tr], Xr[te], seed)
    inv = {c: g for g, cs in GROUPS.items() for c in cs}
    names = classes[y[te]]
    keep = np.array([n in inv for n in names])
    rows = []
    for k, p in pred.items():
        acc, mac, per = score([inv[n] for n in names[keep]], classes[p[keep]])
        rows.append(dict(cohort="tcga_cv", fold=fold, selector=kind, k=k, accuracy=acc, macro_recall=mac))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pancan")
    ap.add_argument("--cptac", default="data/cptac")
    ap.add_argument("--out", default="results_extra")
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100])
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    t0 = time.time()

    X, y, genes, classes = C.load_data(a.data_dir)
    Xc = np.load(f"{a.cptac}/X.npy")
    meta = pd.read_csv(f"{a.cptac}/meta.csv")
    assert Xc.shape[1] == X.shape[1], f"gene columns differ: CPTAC {Xc.shape[1]} vs TCGA {X.shape[1]}"
    keep = ~np.isnan(Xc).any(0)
    print(f"TCGA {X.shape[0]} tumors, CPTAC {Xc.shape[0]} patients; genes present in both: {keep.sum()} of {X.shape[1]}")
    Xr = rank_rows(X[:, keep])
    Xcr = rank_rows(Xc[:, keep])
    print(f"rank features built, {(time.time() - t0) / 60:.1f} min")
    kinds = ("anova", "l1")

    cv = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(cv_job)(i, tr, te, kd, a.ks, Xr, y, classes, a.seed)
        for i, (tr, te) in enumerate(C.outer_folds(y, a.seed)) for kd in kinds)
    cv = pd.DataFrame([r for rr in cv for r in rr])

    ext = Parallel(n_jobs=2)(delayed(fit_predict)(kd, a.ks, Xr, y, Xcr, a.seed) for kd in kinds)
    rows, per_rows, pred_rows = [], [], []
    for kd, (pred, _) in zip(kinds, ext):
        for k, p in pred.items():
            names = classes[p]
            acc, mac, per = score(meta.cptac_class.values, names)
            rows.append(dict(cohort="cptac", fold=-1, selector=kd, k=k, accuracy=acc, macro_recall=mac))
            for g, v in per.items():
                per_rows.append(dict(selector=kd, k=k, group=g, recall=v, n=int((meta.cptac_class == g).sum())))
            pred_rows.append(pd.DataFrame(dict(selector=kd, k=k, file_id=meta.file_id, group=meta.cptac_class,
                                               predicted=names)))
    res = pd.concat([cv, pd.DataFrame(rows)])
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(f"{a.out}/cptac_eval_raw.csv", index=False)
    summ = (res.groupby(["cohort", "selector", "k"])[["accuracy", "macro_recall"]].mean().round(4).reset_index())
    summ.to_csv(f"{a.out}/cptac_eval_summary.csv", index=False)
    per = pd.DataFrame(per_rows).round(4)
    per.to_csv(f"{a.out}/cptac_eval_per_class.csv", index=False)
    pd.concat(pred_rows).to_csv(f"{a.out}/cptac_eval_predictions.csv", index=False)

    print("\nOverall accuracy and class-averaged recall (macro) on the mapped classes:")
    print(summ.pivot_table(index=["selector", "cohort"], columns="k", values=["accuracy", "macro_recall"])
          .round(4).to_string())
    print("\nPer-class recall on CPTAC (n = patients):")
    print(per.pivot_table(index=["group", "n"], columns=["selector", "k"], values="recall").round(3).to_string())
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
