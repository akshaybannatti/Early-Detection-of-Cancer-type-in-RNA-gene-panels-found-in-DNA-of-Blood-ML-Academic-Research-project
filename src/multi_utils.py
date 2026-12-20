"""Shared helpers for the Toil-based cancer-type experiments (GTEx validation, assay robustness, panel biology).

Everything learned (gene ranking, scaler, classifier) is fit on training tumors only.
Classes = TCGA cancer types (primary tumors only). Panels: ANOVA (f_classif) or L1
(ANOVA prefilter 1000 -> standardize -> L1 one-vs-rest logistic -> rank by largest |coef| over classes).
"""
import os, warnings
import numpy as np, pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

ORGAN_KEYS = [("breast", "breast"), ("kidney", "kidney"), ("lung", "lung"), ("thyroid", "thyroid"),
              ("prostate", "prostate"), ("liver", "liver"), ("colon", "colon"), ("rectum", "colon"),
              ("stomach", "stomach"), ("uterine", "uterus"), ("bladder", "bladder"),
              ("esophageal", "esophagus")]

def organ_of_cancer(name):
    n = str(name).lower()
    for key, organ in ORGAN_KEYS:
        if key in n:
            return organ
    return None

def load_tumors(prep_dir, min_per_class=20):
    X = np.load(os.path.join(prep_dir, "X.npy"))
    meta = pd.read_csv(os.path.join(prep_dir, "meta.csv"))
    genes = [g.strip() for g in open(os.path.join(prep_dir, "genes.txt")) if g.strip()]
    keep = (meta["y"].values == 1)
    vc = meta.loc[keep, "cancer"].value_counts()
    keep &= meta["cancer"].isin(vc[vc >= min_per_class].index).values
    return X[keep].astype(np.float32), meta.loc[keep].reset_index(drop=True), genes

def rank_genes_multi(X, y, kind, n_pre=1000, C=0.05, seed=0):
    warnings.simplefilter("ignore")
    F, _ = f_classif(X, y)
    F = np.nan_to_num(F, nan=0.0)
    order = np.argsort(-F, kind="stable")
    if kind == "anova":
        return order
    pre = order[:n_pre]
    Z = StandardScaler().fit_transform(X[:, pre])
    base = LogisticRegression(penalty="l1", solver="liblinear", C=C, random_state=seed, max_iter=2000)
    m = OneVsRestClassifier(base).fit(Z, y)
    w = np.abs(np.vstack([e.coef_.ravel() for e in m.estimators_])).max(axis=0)
    return pre[np.argsort(-w, kind="stable")]       # zero weights keep ANOVA order

def fit_panel_model(Xtr, ytr, kind, k, cols=None):
    """Returns (model, cols). cols may be passed to reuse a ranking."""
    warnings.simplefilter("ignore")
    if cols is None:
        cols = rank_genes_multi(Xtr, ytr, kind)[:k]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    clf.fit(Xtr[:, cols], ytr)
    return clf, cols

def folds(y, n_splits=5, seed=0):
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
