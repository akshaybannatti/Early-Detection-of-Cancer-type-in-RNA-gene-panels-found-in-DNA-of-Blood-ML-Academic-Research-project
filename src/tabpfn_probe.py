"""Can TabPFN handle the 29-class pan-cancer problem on this laptop?  Runs ONE fold, ONE panel, and reports time and accuracy.

    python src/tabpfn_probe.py --data-dir data/pancan [--k 50] [--selector l1] [--estimators 4]

TabPFN's base model supports at most 10 classes, so with more classes the script wraps it in the
ManyClassClassifier extension (error-correcting output codes):  pip install "tabpfn-extensions[many_class]"
"""
import argparse
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=None)
ap.add_argument("--k", type=int, default=50)
ap.add_argument("--selector", default="l1")
ap.add_argument("--estimators", type=int, default=4, help="TabPFN ensemble size (lower = faster)")
ap.add_argument("--device", default=None, help="cpu, mps or cuda (default: automatic)")
a = ap.parse_args()

X, y, genes, classes = C.load_data(a.data_dir)
n_classes = len(classes)
tr, te = C.outer_folds(y, C.SEED)[0]
t0 = time.time()
sel = C.make_selector(a.selector, a.k).fit(X[tr], y[tr])
A, B = sel.transform(X[tr]), sel.transform(X[te])
print(f"{a.selector} k={a.k}: selected in {time.time() - t0:.0f}s; train {A.shape}, test {B.shape}, {n_classes} classes")

try:
    import tabpfn
    from tabpfn import TabPFNClassifier
except ImportError:
    raise SystemExit('tabpfn is not installed:  pip install tabpfn')
print("tabpfn version:", getattr(tabpfn, "__version__", "unknown"))

kw = {"n_estimators": a.estimators, "random_state": C.SEED}
if a.device:
    kw["device"] = a.device
base = TabPFNClassifier(**kw)

if n_classes > 10:
    ManyClass = None
    for mod in ("tabpfn_extensions.many_class", "tabpfn_extensions.manyclass_classifier"):
        try:
            ManyClass = __import__(mod, fromlist=["ManyClassClassifier"]).ManyClassClassifier
            break
        except Exception:
            continue
    if ManyClass is None:
        raise SystemExit(f'{n_classes} classes > 10 and the many-class extension is missing:\n'
                         '  pip install "tabpfn-extensions[many_class]"')
    model = None
    for argname in ("estimator", "base_estimator"):     # the argument name differs between versions
        try:
            model = ManyClass(**{argname: base}, random_state=C.SEED)
            break
        except TypeError:
            continue
    if model is None:
        raise SystemExit("could not construct ManyClassClassifier; paste this error to Claude")
else:
    model = base

t1 = time.time()
model.fit(A, y[tr])
t_fit = time.time() - t1
t2 = time.time()
pred = model.predict(B)
print(f"fit {t_fit:.0f}s, predict {time.time() - t2:.0f}s")
print(f"TabPFN fold 0: accuracy {accuracy_score(y[te], pred):.4f}, macro-F1 {f1_score(y[te], pred, average='macro'):.4f}")
print("for comparison, logistic regression on the same panel (fold 0, from the sweep): about 0.95 for L1 k=50")
