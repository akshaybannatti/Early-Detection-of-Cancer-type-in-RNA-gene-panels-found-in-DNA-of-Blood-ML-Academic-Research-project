"""Diagnostics for the CPTAC transfer drop (run after cptac_eval.py). Everything is trained on TCGA only.

  panel_tcga_scaled   the panels from cptac_eval.py (features standardized with TCGA statistics)
  panel_self_scaled   same panels; CPTAC features standardized with CPTAC's OWN mean/sd per gene (no labels used;
                      class mix differs between the cohorts, so this is a diagnostic, not a recommended method)
  large_*             a 2,000-gene linear SVM (genes with the largest variance on TCGA training rows), both scalings,
                      plus 5-fold CV inside TCGA with the same features as the no-shift baseline
Also reports the share of predictions that fall into the catch-all classes THYM and SARC.

    python src/cptac_diag.py --data-dir data/pancan --cptac data/cptac --out results_extra --n-jobs 5
Writes <out>/cptac_diag.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

import common as C
import cptac_eval as E
import panel_utils as U

CATCH = ("THYM", "SARC")


def row(variant, names, groups):
    acc, mac, _ = E.score(groups, names)
    return dict(variant=variant, accuracy=round(acc, 4), macro_recall=round(mac, 4),
                share_thym_sarc=round(float(np.isin(names, CATCH).mean()), 4))


def large_model(Xtr, ytr, Xte_list, seed, n=2000):
    idx = np.argsort(-Xtr.var(0))[:n]
    sc = StandardScaler().fit(Xtr[:, idx])
    m = C.make_classifier("linear_svm", U.FIXED["linear_svm"], seed).fit(sc.transform(Xtr[:, idx]), ytr)
    out = []
    for Xte, self_scale in Xte_list:
        B = StandardScaler().fit_transform(Xte[:, idx]) if self_scale else sc.transform(Xte[:, idx])
        out.append(m.predict(B))
    return out


def large_cv(fold, tr, te, Xr, y, classes, seed):
    p = large_model(Xr[tr], y[tr], [(Xr[te], False)], seed)[0]
    inv = {c: g for g, cs in E.GROUPS.items() for c in cs}
    names = classes[y[te]]
    keep = np.array([n in inv for n in names])
    acc, mac, _ = E.score([inv[n] for n in names[keep]], classes[p[keep]])
    return acc, mac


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
    keep = ~np.isnan(Xc).any(0)
    Xr, Xcr = E.rank_rows(X[:, keep]), E.rank_rows(Xc[:, keep])
    groups = meta.cptac_class.values
    rows = []

    for kind in ("l1", "anova"):
        order = U.rank_genes(kind, Xr, y, max(a.ks))
        for k in a.ks:
            idx = order[:k]
            sc = StandardScaler().fit(Xr[:, idx])
            m = C.make_classifier("logreg_l1", U.FIXED["logreg_l1"], a.seed).fit(sc.transform(Xr[:, idx]), y)
            for mode, B in (("tcga_scaled", sc.transform(Xcr[:, idx])),
                            ("self_scaled", StandardScaler().fit_transform(Xcr[:, idx]))):
                rows.append(row(f"panel_{kind}_k{k}_{mode}", classes[m.predict(B)], groups))
        print(f"{kind} panels done, {(time.time() - t0) / 60:.1f} min", flush=True)

    p_tcga, p_self = large_model(Xr, y, [(Xcr, False), (Xcr, True)], a.seed)
    rows.append(row("large2000_svm_tcga_scaled", classes[p_tcga], groups))
    rows.append(row("large2000_svm_self_scaled", classes[p_self], groups))
    cv = Parallel(n_jobs=a.n_jobs)(delayed(large_cv)(i, tr, te, Xr, y, classes, a.seed)
                                   for i, (tr, te) in enumerate(C.outer_folds(y, a.seed)))
    rows.append(dict(variant="large2000_svm_TCGA_CV (no-shift baseline)", accuracy=round(float(np.mean([c[0] for c in cv])), 4),
                     macro_recall=round(float(np.mean([c[1] for c in cv])), 4), share_thym_sarc=np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(f"{a.out}/cptac_diag.csv", index=False)
    print("\n" + df.to_string(index=False))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {a.out}/cptac_diag.csv")


if __name__ == "__main__":
    main()
