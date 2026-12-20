"""Assay-style panel design: can the READ-OUT protocol make a small panel robust to assay corruption?

assay_robustness.py showed how a panel trained on clean data degrades when test samples are corrupted.
Here the same panel (L1 ranking, k genes) is read out in four ways, all fit on training tumors only:
  raw        classifier on the k panel genes as measured (the baseline)
  refnorm    qPCR-style: the assay also measures R reference genes (stable, well expressed, NOT in the panel,
             chosen on training rows); every gene of a sample has that sample's mean reference-gene value
             subtracted, which cancels any per-sample shift
  centered   subtract each sample's mean over the k panel genes (needs no extra genes)
  augment    raw read-out, but the classifier is trained on clean + corrupted copies of the training rows
Corruptions are applied to held-out test rows only (log2 scale), as in assay_robustness.py; refnorm sees the
corrupted reference genes too.

    python src/assay_design.py --prep data/toil_prepared --out results_extra --n-jobs 5
Writes <out>/assay_design_raw.csv and <out>/assay_design.csv
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import multi_utils as M
from assay_robustness import corrupt

warnings.filterwarnings("ignore")
SETTINGS = ([("none", 0.0)] + [("offset", s) for s in (1.0, 2.0)] + [("noise", s) for s in (0.5, 1.0)]
            + [("dropout", 0.25), ("quantize", 1.0)])
DESIGNS = ["raw", "refnorm", "centered", "augment"]


def clf_fit(A, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(A, y)


def pick_reference(Xtr, exclude, R):
    """R well-expressed genes (mean above the median gene) with the smallest training sd, outside the panel."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    ok = (mu > np.median(mu)) & ~np.isin(np.arange(Xtr.shape[1]), exclude)
    cand = np.flatnonzero(ok)
    return cand[np.argsort(sd[cand])[:R]]


def feats(Xs, cols, ref, design):
    P = Xs[:, cols]
    if design == "refnorm":
        return P - Xs[:, ref].mean(1, keepdims=True)
    if design == "centered":
        return P - P.mean(1, keepdims=True)
    return P


def fold_job(f, tr, te, X, y, k, R, reps, seed):
    Xtr, ytr = X[tr], y[tr]
    gene_sd = Xtr.std(0).astype(np.float32)
    low = np.percentile(Xtr, 1, axis=0).astype(np.float32)
    cols = M.rank_genes_multi(Xtr, ytr, "l1")[:k]
    ref = pick_reference(Xtr, cols, R)
    models = {d: clf_fit(feats(Xtr, cols, ref, d), ytr) for d in ("raw", "refnorm", "centered")}
    rng = np.random.default_rng(seed * 1000 + f)
    aug = [Xtr] + [corrupt(Xtr, c, l, gene_sd, low, rng)
                   for c, l in (("offset", 1.0), ("noise", 0.5), ("dropout", 0.1))]
    models["augment"] = clf_fit(np.vstack([a[:, cols] for a in aug]), np.tile(ytr, len(aug)))
    rows = []
    for ck, level in SETTINGS:
        for r in range(1 if ck == "none" else reps):
            rr = np.random.default_rng(seed * 1000 + f * 100 + r)
            Z = corrupt(X[te], ck, level, gene_sd, low, rr)
            for d in DESIGNS:
                p = models[d].predict(feats(Z, cols, ref, "raw" if d == "augment" else d))
                rows.append(dict(fold=f, rep=r, k=k, design=d, corruption=ck, level=level,
                                 acc=accuracy_score(y[te], p)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="data/toil_prepared")
    ap.add_argument("--out", default="results_extra")
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 50])
    ap.add_argument("--n-ref", type=int, default=10)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    X, meta, genes = M.load_tumors(a.prep)
    y = meta["cancer"].values
    print(f"{len(X)} tumors, {len(set(y))} cancer types, {X.shape[1]} genes; panels {a.ks}, {a.n_ref} reference genes")
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(fold_job)(f, tr, te, X, y, k, a.n_ref, a.reps, a.seed)
        for k in a.ks for f, (tr, te) in enumerate(M.folds(y, 5, a.seed)))
    df = pd.DataFrame([r for rr in res for r in rr])
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(f"{a.out}/assay_design_raw.csv", index=False)
    g = (df.groupby(["k", "corruption", "level", "design"]).acc.agg(["mean", "std"]).reset_index()
         .rename(columns={"mean": "acc", "std": "acc_sd"}).round(4))
    g.to_csv(f"{a.out}/assay_design.csv", index=False)
    g["setting"] = g.corruption + " " + g.level.astype(str)
    order = [f"{c} {float(l)}" for c, l in SETTINGS]
    for k in a.ks:
        piv = g[g.k == k].pivot(index="setting", columns="design", values="acc").loc[order, DESIGNS]
        print(f"\nPanel k={k}: accuracy (mean over folds x reps)\n", piv.to_string())
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
