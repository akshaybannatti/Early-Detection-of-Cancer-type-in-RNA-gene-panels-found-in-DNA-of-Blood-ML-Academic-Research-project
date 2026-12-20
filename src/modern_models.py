"""Neural / modern models on a few panel sizes (kept small on purpose).

  * mlp    - small scikit-learn MLP (one hidden layer, early stopping inside the training fold)
  * tabpfn - TabPFN, a pretrained transformer for small tabular data (Hollmann et al., Nature 2025).
             Needs `pip install tabpfn` (Python 3.10+). It is skipped with a message if unavailable.

Same outer folds and same leakage-safe selectors as panel_sweep.py. Neither model has a
hyperparameter search, so there is no inner loop here.

    python src/modern_models.py [--data-dir data/raw] [--ks 10 50 100] [--skip-tabpfn]
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier

import common as C


def make_mlp(seed):
    return MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, early_stopping=True,
                         validation_fraction=0.15, n_iter_no_change=15, max_iter=500,
                         random_state=seed)


def get_tabpfn(device, n_estimators, seed, n_classes):
    """TabPFN, wrapped in the many-class extension when there are more than 10 classes."""
    try:
        from tabpfn import TabPFNClassifier
    except ImportError:
        print("tabpfn is not installed (pip install tabpfn); skipping TabPFN.")
        return None
    kw = dict(random_state=seed)
    if device:
        kw["device"] = device
    if n_estimators:
        kw["n_estimators"] = n_estimators
    if n_classes <= 10:
        return lambda: TabPFNClassifier(**kw)
    ManyClass = None
    for mod in ("tabpfn_extensions.many_class", "tabpfn_extensions.manyclass_classifier"):
        try:
            ManyClass = __import__(mod, fromlist=["ManyClassClassifier"]).ManyClassClassifier
            break
        except Exception:
            continue
    if ManyClass is None:
        print(f'{n_classes} classes > 10 and the many-class extension is missing: '
              'pip install "tabpfn-extensions[many_class]". Skipping TabPFN.')
        return None

    def build():
        for argname in ("estimator", "base_estimator"):       # argument name differs between versions
            try:
                return ManyClass(**{argname: TabPFNClassifier(**kw)}, random_state=seed)
            except TypeError:
                continue
        raise RuntimeError("could not construct ManyClassClassifier")
    return build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 50, 100])
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    ap.add_argument("--skip-tabpfn", action="store_true")
    ap.add_argument("--tabpfn-device", default=None, help="cpu, mps or cuda (default: automatic)")
    ap.add_argument("--tabpfn-estimators", type=int, default=None, help="lower = faster")
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    folds = C.outer_folds(y, a.seed)
    tabpfn = None if a.skip_tabpfn else get_tabpfn(a.tabpfn_device, a.tabpfn_estimators, a.seed, len(classes))
    models = {"mlp": lambda: make_mlp(a.seed)}
    if tabpfn:
        models["tabpfn"] = tabpfn

    metrics, preds = [], []
    t0 = time.time()
    for fold, (tr, te) in enumerate(folds):
        for sel_kind in ("anova", "l1"):
            for k in a.ks:
                sel = C.make_selector(sel_kind, k).fit(X[tr], y[tr])
                A, B = sel.transform(X[tr]), sel.transform(X[te])
                for name in list(models):
                    try:
                        t1 = time.time()
                        m = models[name]().fit(A, y[tr])
                        p = m.predict(B)
                        secs = time.time() - t1
                    except Exception as e:      # e.g. TabPFN weights cannot be downloaded
                        print(f"{name} failed ({type(e).__name__}: {e}); dropping it.")
                        models.pop(name)
                        continue
                    metrics.append(dict(fold=fold, selector=sel_kind, k=k, model=name, best_param="",
                                        accuracy=accuracy_score(y[te], p),
                                        macro_f1=f1_score(y[te], p, average="macro"), seconds=round(secs, 1)))
                    preds.append(pd.DataFrame(dict(fold=fold, selector=sel_kind, k=k, model=name,
                                                   sample=te, y_true=y[te], y_pred=p)))
        print(f"fold {fold} done, {(time.time() - t0) / 60:.1f} min elapsed", flush=True)

    os.makedirs(a.out, exist_ok=True)
    mt = pd.DataFrame(metrics)
    mt.to_csv(f"{a.out}/modern_metrics.csv", index=False)
    pd.concat(preds).to_csv(f"{a.out}/modern_predictions.csv", index=False)
    g = mt.groupby(["selector", "model", "k"])[["accuracy", "macro_f1", "seconds"]].mean().round(4)
    print("\n=== accuracy (mean over outer folds) ===")
    print(g["accuracy"].unstack("k").to_string())
    print("\n=== macro-F1 ===")
    print(g["macro_f1"].unstack("k").to_string())
    print("\n=== seconds per fit+predict ===")
    print(g["seconds"].unstack("k").round(1).to_string())


if __name__ == "__main__":
    main()
