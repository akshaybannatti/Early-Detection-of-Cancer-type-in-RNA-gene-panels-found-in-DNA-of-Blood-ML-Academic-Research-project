"""Shared code for the CS 6140 minimal gene panel project.

Everything that learns from data (variance filter, ANOVA prefilter, scaling,
L1 gene ranking, hyperparameter choice) lives in objects that are fit on
TRAINING rows only. The outer test fold is touched once, for scoring.
"""
import warnings
from pathlib import Path

import numpy as np
import sklearn
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_OUTER = 5
N_INNER = 3
PREFILTER = 1000          # ANOVA prefilter before the L1 ranking step
PANEL_SIZES = [1, 2, 3, 5, 10, 20, 50, 100]

# Hyperparameter grids chosen in the INNER loop (smaller C = stronger penalty).
GRIDS = {
    "logreg_l1": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "linear_svm": [{"C": c} for c in (0.01, 0.1, 1.0)],
    "random_forest": [{}],  # fixed settings, nothing to tune
}


def load_data(data_dir=None):
    """Load the UCI TCGA PANCAN RNA-seq data. Returns X (float32), y (int), genes, classes."""
    data_dir = Path(data_dir) if data_dir else ROOT / "data" / "raw"
    if (data_dir / "X_float32.npy").exists():          # pan-cancer cache from prepare_pancan.py
        return _load_pancan(data_dir)
    data_path = next(data_dir.rglob("data.csv"))
    labels_path = next(data_dir.rglob("labels.csv"))
    X = pd.read_csv(data_path, index_col=0)
    y = pd.read_csv(labels_path, index_col=0).iloc[:, 0]
    if not (X.index == y.index).all():
        raise ValueError("data.csv and labels.csv rows are not in the same order")
    enc = LabelEncoder()
    y_int = enc.fit_transform(y.values)
    return (X.values.astype(np.float32), y_int, np.array(X.columns, dtype=str),
            np.array(enc.classes_, dtype=str))


MIN_CLASS = 50   # pan-cancer: classes with fewer samples cannot support 5-fold nested CV


def _load_pancan(data_dir):
    X = np.load(data_dir / "X_float32.npy")
    genes = np.array((data_dir / "genes.txt").read_text().split("\n"), dtype=str)
    lab = pd.read_csv(data_dir / "labels.csv")["label"].astype(str)
    counts = lab.value_counts()
    keep = lab.map(counts) >= MIN_CLASS
    X, lab = X[keep.values], lab[keep].reset_index(drop=True)
    enc = LabelEncoder()
    return X, enc.fit_transform(lab.values), genes, np.array(enc.classes_, dtype=str)


def outer_folds(y, seed=SEED):
    """The same stratified outer folds are used by every script (same seed)."""
    skf = StratifiedKFold(N_OUTER, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def inner_folds(y, seed=SEED):
    skf = StratifiedKFold(N_INNER, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def make_l1_logreg(C):
    """L1 logistic regression, one-vs-rest with liblinear (works across sklearn versions).

    sklearn >= 1.8 replaced penalty="l1" with l1_ratio=1; older versions need penalty="l1".
    """
    ver = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if ver >= (1, 8):
            base = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C, max_iter=300, random_state=0)
        else:
            base = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=300, random_state=0)
    return OneVsRestClassifier(base)


def l1_weights(ovr_model):
    """(n_classes, n_features) weight matrix of a fitted one-vs-rest L1 model."""
    return np.vstack([e.coef_.ravel() for e in ovr_model.estimators_])


class L1TopK(BaseEstimator, TransformerMixin):
    """Rank genes by the size of their L1 logistic-regression weights; keep the top k.

    Fit on training rows only. If L1 zeroes out more than (n_genes - k) genes, the
    remaining slots are filled by ANOVA F score so the panel always has exactly k genes.
    """

    def __init__(self, k=10, C=0.5):
        self.k = k
        self.C = C

    def fit(self, X, y):
        lr = make_l1_logreg(self.C).fit(X, y)
        weight = np.abs(l1_weights(lr)).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            F, _ = f_classif(X, y)
        F = np.nan_to_num(F)
        order = np.lexsort((-F, -weight))   # primary key: weight, tie-break: F
        self.support_ = np.sort(order[: self.k])
        self.n_nonzero_ = int((weight > 0).sum())
        return self

    def transform(self, X):
        return X[:, self.support_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)[self.support_]


def make_selector(kind, k):
    """Preprocessing + gene selection only (no classifier). Fit on training rows."""
    steps = [("var", VarianceThreshold(0.0))]
    if kind == "anova":
        steps += [("select", SelectKBest(f_classif, k=k)), ("scale", StandardScaler())]
    elif kind == "l1":
        steps += [("prefilter", SelectKBest(f_classif, k=PREFILTER)),
                  ("scale", StandardScaler()),
                  ("select", L1TopK(k=k))]
    else:
        raise ValueError(kind)
    return Pipeline(steps)


def make_classifier(name, params=None, seed=SEED):
    params = params or {}
    if name == "logreg_l1":
        return make_l1_logreg(params.get("C", 1.0))
    if name == "linear_svm":
        return LinearSVC(C=params.get("C", 0.1), dual=True, max_iter=20000, random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=seed)
    raise ValueError(name)


def panel_names(selector_pipeline, genes):
    """Gene names kept by a fitted selector pipeline."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return list(selector_pipeline.get_feature_names_out(np.asarray(genes)))
