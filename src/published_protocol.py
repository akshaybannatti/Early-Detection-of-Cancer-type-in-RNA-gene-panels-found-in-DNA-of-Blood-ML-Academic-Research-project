"""Approximate re-run of the evaluation protocol of Akter, Adesola & Basnet (2025),
Global Medical Genetics 12(4):100079, on the same UCI TCGA PANCAN data, so the comparison is
like-for-like (same split type, same models, same kind of gene panel, same metric).

What the paper states: 70/30 train/test split and 5-fold CV; a panel of 106 genes found as the genes
common to Lasso and Ridge top-250 rankings; SVM (C=1, gamma='scale'), KNN (k=10), random forest, ANN.
What it does NOT state (so these are my choices, listed in the output): split seed and stratification,
scaling, tree count, ANN architecture, Lasso/Ridge strengths, and whether gene selection was done
before or after the split. Here selection is ALWAYS done on training rows only.

    python src/published_protocol.py [--data-dir data/raw] [--n-jobs 4] [--n-splits 10]
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import common as C

# Numbers reported in the paper (accuracy), for the comparison table.
PAPER = {
    "svm": {"split_70_30": 0.9958, "cv5": 0.9987},
    "knn": {"split_70_30": 0.9916, "cv5": 0.9975},
    "random_forest": {"split_70_30": 0.9958, "cv5": 0.9951},
    "ann": {"split_70_30": 0.9958, "cv5": 0.9912},
}


class LassoRidgeCommon(BaseEstimator, TransformerMixin):
    """Genes that appear in BOTH the top-`top` L1 ranking and the top-`top` L2 ranking
    (approximates 'common genes of Lasso and Ridge top 250'). Fit on training rows only."""

    def __init__(self, top=250, C_l1=0.5, C_l2=0.1):
        self.top = top
        self.C_l1 = C_l1
        self.C_l2 = C_l2

    def fit(self, X, y):
        w1 = np.abs(C.l1_weights(C.make_l1_logreg(self.C_l1).fit(X, y))).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            l2 = LogisticRegression(C=self.C_l2, max_iter=500).fit(X, y)
        w2 = np.abs(l2.coef_).sum(axis=0)
        top1 = set(np.argsort(-w1)[: self.top][w1[np.argsort(-w1)[: self.top]] > 0])
        top2 = set(np.argsort(-w2)[: self.top])
        common = sorted(top1 & top2)
        if len(common) < 5:                       # safety net on tiny/odd data
            common = sorted(np.argsort(-w2)[:5])
        self.support_ = np.array(common)
        return self

    def transform(self, X):
        return X[:, self.support_]


def make_panel_selector():
    return Pipeline([("var", VarianceThreshold(0.0)),
                     ("prefilter", SelectKBest(f_classif, k=C.PREFILTER)),
                     ("scale", StandardScaler()),
                     ("select", LassoRidgeCommon())])


def models(seed):
    return {
        "svm": SVC(kernel="linear", C=1.0),
        "knn": KNeighborsClassifier(n_neighbors=10),
        "random_forest": RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed),
        "ann": MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=seed),
    }


def evaluate(tr, te, X, y, seed, protocol, rep):
    sel = make_panel_selector().fit(X[tr], y[tr])
    A, B = sel.transform(X[tr]), sel.transform(X[te])
    rows = []
    for name, m in models(seed).items():
        acc = m.fit(A, y[tr]).score(B, y[te])
        rows.append(dict(protocol=protocol, rep=rep, model=name, accuracy=acc, n_genes=A.shape[1]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--n-splits", type=int, default=10, help="random 70/30 splits to average")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    idx = np.arange(len(y))
    jobs = []
    for r in range(a.n_splits):                                   # repeated 70/30 splits
        tr, te = train_test_split(idx, test_size=0.3, stratify=y, random_state=a.seed + r)
        jobs.append((tr, te, "split_70_30", r))
    for r, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=a.seed).split(X, y)):
        jobs.append((tr, te, "cv5", r))                           # 5-fold CV
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(evaluate)(tr, te, X, y, a.seed, p, r) for tr, te, p, r in jobs)
    df = pd.DataFrame([row for rows in res for row in rows])
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(f"{a.out}/published_protocol_runs.csv", index=False)

    g = df.groupby(["model", "protocol"]).accuracy.agg(["mean", "std"]).reset_index()
    out = []
    for _, r in g.iterrows():
        out.append(dict(model=r.model, protocol=r.protocol, mine_mean=r["mean"], mine_sd=r["std"],
                        paper=PAPER[r.model][r.protocol],
                        n_genes_mean=df[(df.model == r.model) & (df.protocol == r.protocol)].n_genes.mean()))
    t = pd.DataFrame(out).round(4)
    t.to_csv(f"{a.out}/published_protocol_comparison.csv", index=False)
    print(t.to_string(index=False))
    print("\nNot stated in the paper (my choices): split seed/stratification (stratified, 10 seeds), "
          "scaling (standardized on training rows), tree count (100), ANN (1 hidden layer of 64), "
          "Lasso/Ridge strengths, SVM kernel (linear). Gene selection fit on training rows only.")
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
