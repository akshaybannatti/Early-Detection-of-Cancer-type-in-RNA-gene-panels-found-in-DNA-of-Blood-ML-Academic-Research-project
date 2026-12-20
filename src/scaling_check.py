"""What happens as the training set grows?  Time and accuracy at several training sizes (fold 0, fixed test set).

    python src/scaling_check.py --data-dir data/pancan [--k 50] [--sizes 800 1600 3200 6640] [--tabpfn]

For each training size n (stratified subsample of fold 0's training rows) it times
  * ANOVA panel selection and L1 panel selection (k genes, fitted on the n rows only),
  * a logistic regression and a random forest on the L1 panel,
  * optionally TabPFN (many-class wrapper),
and scores them on the SAME held-out test rows. The last column pair is the empirical scaling exponent
(slope of log time vs log n between the smallest and largest size): about 1 = linear, 2 = quadratic.
Run it when nothing else is using the laptop, otherwise the timings are distorted.
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=None)
ap.add_argument("--k", type=int, default=50)
ap.add_argument("--sizes", type=int, nargs="+", default=[800, 1600, 3200, 6640])
ap.add_argument("--tabpfn", action="store_true", help="also time TabPFN (needs tabpfn and tabpfn-extensions)")
ap.add_argument("--out", default=str(C.ROOT / "results"))
a = ap.parse_args()
warnings.filterwarnings("ignore")

X, y, genes, classes = C.load_data(a.data_dir)
tr, te = C.outer_folds(y, C.SEED)[0]
tabpfn = None
if a.tabpfn:
    from modern_models import get_tabpfn
    tabpfn = get_tabpfn(None, None, C.SEED, len(classes))
print(f"{X.shape[0]} samples, {X.shape[1]} genes, {len(classes)} classes; fold-0 train pool {len(tr)}, test {len(te)}\n")

rows = []
for n in sorted(set(min(s, len(tr)) for s in a.sizes)):
    sub = tr if n >= len(tr) else train_test_split(tr, train_size=n, stratify=y[tr], random_state=C.SEED)[0]
    r = dict(n=len(sub))
    for kind in ("anova", "l1"):
        t0 = time.time()
        sel = C.make_selector(kind, a.k).fit(X[sub], y[sub])
        r[f"select_{kind}_s"] = time.time() - t0
        if kind == "l1":
            A, B = sel.transform(X[sub]), sel.transform(X[te])
    sc = StandardScaler().fit(A)
    As, Bs = sc.transform(A), sc.transform(B)
    models = {"logreg": LogisticRegression(C=1.0, max_iter=1000),
              "rforest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=C.SEED)}
    if tabpfn:
        models["tabpfn"] = tabpfn()
    for name, m in models.items():
        t0 = time.time()
        m.fit(As, y[sub])
        p = m.predict(Bs)
        r[f"{name}_s"] = time.time() - t0
        r[f"{name}_acc"] = accuracy_score(y[te], p)
    rows.append(r)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

df = pd.DataFrame(rows)
os.makedirs(a.out, exist_ok=True)
df.to_csv(f"{a.out}/scaling_check.csv", index=False)
print("\n=== seconds by training size ===")
print(df[["n"] + [c for c in df.columns if c.endswith("_s")]].round(1).to_string(index=False))
print("\n=== test accuracy by training size (fixed test fold) ===")
print(df[["n"] + [c for c in df.columns if c.endswith("_acc")]].round(4).to_string(index=False))
if len(df) > 1:
    n0, n1 = df.n.iloc[0], df.n.iloc[-1]
    print(f"\n=== empirical scaling exponent between n={n0} and n={n1} (1 = linear, 2 = quadratic) ===")
    for c in [c for c in df.columns if c.endswith("_s")]:
        print(f"  {c:16s} {np.log(df[c].iloc[-1] / df[c].iloc[0]) / np.log(n1 / n0):5.2f}")
