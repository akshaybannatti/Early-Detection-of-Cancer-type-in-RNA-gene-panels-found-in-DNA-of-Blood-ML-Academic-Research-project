"""Small helpers shared by the panel-design experiments (fragility, stable panels,
shared-vs-specific, class pairs). Everything that learns from data is fit on the rows it is given,
and callers only ever pass TRAINING rows to the fitting functions."""
import warnings

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_selection import VarianceThreshold, f_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

import common as C

# Fixed hyperparameters (no tuning), so nothing is chosen using test data.
FIXED = {"logreg_l1": {"C": 1.0}, "linear_svm": {"C": 0.1}, "random_forest": {}}


def gene_index(genes):
    return {g: i for i, g in enumerate(genes)}


def fit_panel(kind, k, X, y, genes, gidx):
    """Fit the selector on (X, y) and return the panel as column indices into X."""
    sel = C.make_selector(kind, k).fit(X, y)
    return np.array([gidx[n] for n in C.panel_names(sel, genes)])


def rank_genes(kind, X, y, topn):
    """Top `topn` columns of X in rank order (best first), for a multiclass or binary y.

    anova: by F score.  l1: ANOVA prefilter to C.PREFILTER genes, standardize, L1 logistic
    regression, rank by summed |weight| (ties broken by F). Same logic as C.make_selector."""
    keep = np.flatnonzero(VarianceThreshold(0.0).fit(X).get_support())
    Xv = X[:, keep]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = np.nan_to_num(f_classif(Xv, y)[0])
    if kind == "anova":
        return keep[np.argsort(-F)[:topn]]
    pre = np.argsort(-F)[: C.PREFILTER]
    Z = StandardScaler().fit_transform(Xv[:, pre])
    w = np.abs(C.l1_weights(C.make_l1_logreg(0.5).fit(Z, y))).sum(axis=0)
    return keep[pre[np.lexsort((-F[pre], -w))[:topn]]]


def score_panel(model, Xtr, ytr, Xte, yte, idx, seed):
    """Standardize the panel columns on training rows, fit, score the held-out rows."""
    sc = StandardScaler().fit(Xtr[:, idx])
    m = C.make_classifier(model, FIXED[model], seed).fit(sc.transform(Xtr[:, idx]), ytr)
    pred = m.predict(sc.transform(Xte[:, idx]))
    return accuracy_score(yte, pred), f1_score(yte, pred, average="macro"), pred


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def cluster_map(X, used, thr=0.2):
    """Unsupervised grouping of genes (average linkage, |r| >= 1 - thr). No labels used.
    `used` is a list of column indices; returns {column index: group id}."""
    used = sorted(set(int(u) for u in used))
    if len(used) < 2:
        return {u: 1 for u in used}
    R = np.nan_to_num(np.corrcoef(X[:, used].astype(np.float64), rowvar=False))
    D = 1 - np.abs(R)
    np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), t=thr, criterion="distance")
    return dict(zip(used, lab))
