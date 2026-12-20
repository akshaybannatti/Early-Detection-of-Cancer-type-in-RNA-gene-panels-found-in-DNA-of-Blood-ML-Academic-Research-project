"""Does panel SIZE alone explain the CPTAC drop? Holds the model fixed and varies one thing at a time.

Everything is trained on TCGA only; per-sample rank features as in cptac_eval.py. Grid (declared before running):
  selection  variance (top-variance genes on TCGA training rows, as the 2,000-gene baseline) | anova | l1 (k <= 1000)
  model      linear_svm (C=0.1) | logreg_l1 (C=1)     -- the fixed settings used everywhere else
  size k     20 50 100 200 500 1000 2000
  scaling    tcga (TCGA training statistics) | self (CPTAC's own per-gene mean/sd, no labels; a diagnostic)
Scored on all CPTAC patients of the 11 mapped classes (29-class prediction, same mapping as cptac_eval.py), and by
5-fold CV inside TCGA with the same features (the no-shift baseline). drop = TCGA CV accuracy - CPTAC accuracy.

DECLARED PRIMARY COMPARISONS (linear_svm, variance selection):
  P1  CPTAC accuracy at k=2000 minus at k=50 (tcga scaling), paired bootstrap over CPTAC patients.
  P2  gain from self-scaling (self - tcga) at k=50 minus the gain at k=2000, paired bootstrap.
Everything else is exploratory. Intervals cover CPTAC patient sampling only (not model refits, not the CV baseline).

    python src/cptac_size_control.py --data-dir data/pancan --cptac data/cptac --out results_extra --n-jobs 5
Writes <out>/cptac_size_control.csv, cptac_size_control_paired.csv, cptac_size_control_preds.npz
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

import common as C
import cptac_eval as E
import panel_utils as U

SELECTIONS = ("variance", "anova", "l1")
MODELS = ("linear_svm", "logreg_l1")


def ranking(sel, Xtr, ytr, topn):
    if sel == "variance":
        return np.argsort(-Xtr.var(0))[:topn]
    return U.rank_genes(sel, Xtr, ytr, min(topn, C.PREFILTER) if sel == "l1" else topn)


def job(tag, fold, sel, Xtr, ytr, Xte, modes, ks, models, seed):
    order = ranking(sel, Xtr, ytr, max(ks))
    out = []
    for k in ks:
        if len(order) < k:      # l1 ranking only exists inside the 1000-gene prefilter
            continue
        idx = order[:k]
        sc = StandardScaler().fit(Xtr[:, idx])
        A = sc.transform(Xtr[:, idx])
        for mod in models:
            m = C.make_classifier(mod, U.FIXED[mod], seed).fit(A, ytr)
            for mode in modes:
                B = sc.transform(Xte[:, idx]) if mode == "tcga" else StandardScaler().fit_transform(Xte[:, idx])
                out.append((tag, fold, sel, mod, k, mode, m.predict(B)))
    return out


def run(Xr, y, classes, Xcr, groups, folds, ks, models, sels, n_jobs, seed):
    inv = {c: g for g, cs in E.GROUPS.items() for c in cs}
    tasks = [delayed(job)("cptac", -1, s, Xr, y, Xcr, ("tcga", "self"), ks, models, seed) for s in sels]
    tasks += [delayed(job)("cv", i, s, Xr[tr], y[tr], Xr[te], ("tcga",), ks, models, seed)
              for i, (tr, te) in enumerate(folds) for s in sels]
    res = [r for rr in Parallel(n_jobs=n_jobs, verbose=5)(tasks) for r in rr]
    ok_c, rows, preds = {}, [], {}
    for tag, fold, sel, mod, k, mode, p in res:
        if tag == "cptac":
            names = classes[p]
            ok = np.array([n in E.GROUPS[g] for g, n in zip(groups, names)])
            _, mac, _ = E.score(groups, names)
            ok_c[(sel, mod, k, mode)] = ok
            preds[f"{sel}|{mod}|{k}|{mode}"] = p
            rows.append(dict(cohort="cptac", fold=-1, selection=sel, model=mod, k=k, scaling=mode,
                             accuracy=ok.mean(), macro_recall=mac))
        else:
            te = folds[fold][1]
            nm = classes[y[te]]
            keep = np.array([n in inv for n in nm])
            acc, mac, _ = E.score([inv[n] for n in nm[keep]], classes[p[keep]])
            rows.append(dict(cohort="tcga_cv", fold=fold, selection=sel, model=mod, k=k, scaling=mode,
                             accuracy=acc, macro_recall=mac))
    return pd.DataFrame(rows), ok_c, preds


def summarize(raw):
    g = raw.groupby(["cohort", "selection", "model", "k", "scaling"])[["accuracy", "macro_recall"]].mean().reset_index()
    cp = g[g.cohort == "cptac"].drop(columns="cohort").rename(columns={"accuracy": "cptac_acc", "macro_recall": "cptac_macro"})
    cv = g[g.cohort == "tcga_cv"].drop(columns=["cohort", "scaling"]).rename(
        columns={"accuracy": "tcga_cv_acc", "macro_recall": "tcga_cv_macro"})
    s = cp.merge(cv, on=["selection", "model", "k"], how="left")
    s["drop"] = s.tcga_cv_acc - s.cptac_acc
    return s.round(4)


def boot(ok_a, ok_b, n_boot=1000, seed=0):
    """Paired bootstrap over patients of mean(ok_a) - mean(ok_b). Either argument may be a (plus, minus) pair of arrays."""
    rng = np.random.default_rng(seed)
    n = len(ok_a[0] if isinstance(ok_a, tuple) else ok_a)
    ix = rng.integers(0, n, (n_boot, n))

    def stat(o):
        return (o[0][ix].mean(1) - o[1][ix].mean(1)) if isinstance(o, tuple) else o[ix].mean(1)
    d = stat(ok_a) - stat(ok_b)
    pt = (stat_point(ok_a) - stat_point(ok_b))
    return pt, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def stat_point(o):
    return (o[0].mean() - o[1].mean()) if isinstance(o, tuple) else o.mean()


def paired(ok_c, ks):
    rows = []
    kl, kh = (50 if 50 in ks else min(ks)), max(ks)
    key = lambda s, m, k, mode: ok_c.get((s, m, k, mode))
    for sel in SELECTIONS:
        for mod in MODELS:
            a, b = key(sel, mod, kh, "tcga"), key(sel, mod, kl, "tcga")
            if a is not None and b is not None:
                pt, lo, hi = boot(a, b)
                rows.append(dict(contrast=f"P1: cptac acc k={kh} minus k={kl} (tcga scaling)", selection=sel, model=mod,
                                 estimate=pt, ci_low=lo, ci_high=hi, primary=(sel == "variance" and mod == "linear_svm")))
            a1, a2, b1, b2 = (key(sel, mod, kl, "self"), key(sel, mod, kl, "tcga"),
                              key(sel, mod, kh, "self"), key(sel, mod, kh, "tcga"))
            if all(v is not None for v in (a1, a2, b1, b2)):
                pt, lo, hi = boot((a1, a2), (b1, b2))
                rows.append(dict(contrast=f"P2: self-scaling gain at k={kl} minus gain at k={kh}", selection=sel, model=mod,
                                 estimate=pt, ci_low=lo, ci_high=hi, primary=(sel == "variance" and mod == "linear_svm")))
    return pd.DataFrame(rows).round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pancan")
    ap.add_argument("--cptac", default="data/cptac")
    ap.add_argument("--out", default="results_extra")
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100, 200, 500, 1000, 2000])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--selections", nargs="+", default=list(SELECTIONS))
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
    raw, ok_c, preds = run(Xr, y, classes, Xcr, groups, C.outer_folds(y, a.seed), a.ks, a.models, a.selections,
                           a.n_jobs, a.seed)
    os.makedirs(a.out, exist_ok=True)
    s = summarize(raw)
    s.to_csv(f"{a.out}/cptac_size_control.csv", index=False)
    pr = paired(ok_c, a.ks)
    pr.to_csv(f"{a.out}/cptac_size_control_paired.csv", index=False)
    np.savez_compressed(f"{a.out}/cptac_size_control_preds.npz", **preds)
    for col in ("cptac_acc", "tcga_cv_acc", "drop"):
        print(f"\n{col}:")
        print(s.pivot_table(index=["selection", "model", "scaling"], columns="k", values=col).round(3).to_string())
    print("\npaired contrasts (primary rows flagged):")
    print(pr.to_string(index=False))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
