"""Does a selector that shrinks within-class variance (moderated F) transfer to CPTAC better than plain ANOVA?

Motivation (cptac_replication_genes.py + cptac_selection_control.py): ANOVA/L1 genes keep less class-explained variance
in CPTAC than variance-selected genes, and ANOVA genes have a wider within-class spread in CPTAC than in TCGA, which is
not a selection artifact (TCGA control). ANOVA ranks genes by between-class mean square / within-class mean square, so it
favours genes whose within-class spread happens to be unusually small in the training cohort. A moderated F shrinks each
gene's within-class variance toward the typical value before dividing (the same idea as limma's moderated statistics):
    F_mod = MSB / ((1 - w) * MSW_gene + w * median(MSW over genes)),   w in {0.25, 0.5, 0.75} (fixed in advance, not tuned)
Panels are nested top-k lists (20, 50, 100, 200) fit on TCGA training rows; rank features as in cptac_eval.py; fixed
model settings (logreg_l1 C=1, linear_svm C=0.1) with standardization fit on training rows. References: plain ANOVA and
variance-selected genes, computed by the same code. Scored on all CPTAC patients of the 11 mapped classes (29-class
prediction, TCGA scaling, no adaptation) and by 5-fold CV inside TCGA with the same features; drop = CV - CPTAC.

DECLARED PRIMARY (before running; designed AFTER seeing the CPTAC diagnostics, so exploratory): logreg_l1, k = 100,
CPTAC accuracy of mod50 minus anova, paired bootstrap over CPTAC patients. Success = the 95% interval excludes 0 AND the TCGA
CV accuracy of mod50 is within 1.5 points of anova. The weights are not selected on CPTAC; all three are reported.
Intervals cover CPTAC patient sampling only (not refitting); the CV baseline is a single run.

    python src/cptac_moderated_selector.py --data-dir data/pancan --cptac data/cptac --out results_extra --n-jobs 5
Writes <out>/cptac_moderated_selector.csv and cptac_moderated_selector_paired.csv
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
from cptac_size_control import boot

SELECTIONS = ("anova", "variance", "mod25", "mod50", "mod75")
W = {"mod25": 0.25, "mod50": 0.5, "mod75": 0.75}
MODELS = ("logreg_l1", "linear_svm")


def msb_msw(X, y):
    cl = np.unique(y)
    n, grand = len(y), X.mean(0)
    msb, ssw = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for c in cl:
        Xc = X[y == c]
        mc = Xc.mean(0)
        msb += len(Xc) * (mc - grand) ** 2
        ssw += ((Xc - mc) ** 2).sum(0)
    return msb / (len(cl) - 1), ssw / (n - len(cl))


def ranking(sel, Xtr, ytr, topn):
    if sel == "variance":
        return np.argsort(-Xtr.var(0))[:topn]
    if sel == "anova":
        return U.rank_genes("anova", Xtr, ytr, topn)
    msb, msw = msb_msw(Xtr, ytr)
    ok = msw > 1e-12
    w = W[sel]
    F = np.where(ok, msb / ((1 - w) * msw + w * np.median(msw[ok])), -np.inf)
    return np.argsort(-F)[:topn]


def job(tag, fold, sel, Xtr, ytr, Xte, ks, models, seed):
    order = ranking(sel, Xtr, ytr, max(ks))
    out = []
    for k in ks:
        idx = order[:k]
        sc = StandardScaler().fit(Xtr[:, idx])
        A, B = sc.transform(Xtr[:, idx]), sc.transform(Xte[:, idx])
        for mod in models:
            m = C.make_classifier(mod, U.FIXED[mod], seed).fit(A, ytr)
            out.append((tag, fold, sel, mod, k, m.predict(B)))
    return out


def run(Xr, y, classes, Xcr, cgroups, folds, ks, models, sels, n_jobs, seed):
    inv = {c: g for g, cs in E.GROUPS.items() for c in cs}
    tasks = [delayed(job)("cptac", -1, s, Xr, y, Xcr, ks, models, seed) for s in sels]
    tasks += [delayed(job)("cv", i, s, Xr[tr], y[tr], Xr[te], ks, models, seed)
              for i, (tr, te) in enumerate(folds) for s in sels]
    res = [r for rr in Parallel(n_jobs=n_jobs, verbose=5)(tasks) for r in rr]
    ok_c, rows = {}, []
    for tag, fold, sel, mod, k, p in res:
        if tag == "cptac":
            ok = np.array([n in E.GROUPS[g] for g, n in zip(cgroups, classes[p])])
            ok_c[(sel, mod, k)] = ok
            rows.append(dict(cohort="cptac", fold=-1, selection=sel, model=mod, k=k, accuracy=ok.mean()))
        else:
            te = folds[fold][1]
            nm = classes[y[te]]
            keep = np.array([n in inv for n in nm])
            acc, _, _ = E.score([inv[n] for n in nm[keep]], classes[p[keep]])
            rows.append(dict(cohort="tcga_cv", fold=fold, selection=sel, model=mod, k=k, accuracy=acc))
    return pd.DataFrame(rows), ok_c


def summarize(raw, ok_c, ks, models, sels):
    g = raw.groupby(["cohort", "selection", "model", "k"]).accuracy.mean().unstack(0).reset_index()
    g = g.rename(columns={"cptac": "cptac_acc", "tcga_cv": "tcga_cv_acc"})
    g["drop"] = g.tcga_cv_acc - g.cptac_acc
    cv = raw[raw.cohort == "tcga_cv"].pivot_table(index=["model", "k", "fold"], columns="selection", values="accuracy")
    rows = []
    for mod in models:
        for k in ks:
            for sel in sels:
                for base in ("anova", "variance"):
                    if sel == base or sel in ("anova", "variance"):
                        continue
                    pt, lo, hi = boot(ok_c[(sel, mod, k)], ok_c[(base, mod, k)])
                    d = (cv.loc[(mod, k)][sel] - cv.loc[(mod, k)][base]).mean()
                    rows.append(dict(model=mod, k=k, contrast=f"{sel} minus {base}", cptac_diff=pt, ci_low=lo, ci_high=hi,
                                     tcga_cv_diff=float(d),
                                     primary=(mod == "logreg_l1" and k == 100 and sel == "mod50" and base == "anova")))
    return g.round(4), pd.DataFrame(rows).round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pancan")
    ap.add_argument("--cptac", default="data/cptac")
    ap.add_argument("--out", default="results_extra")
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100, 200])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    t0 = time.time()
    X, y, genes, classes = C.load_data(a.data_dir)
    Xc = np.load(f"{a.cptac}/X.npy")
    meta = pd.read_csv(f"{a.cptac}/meta.csv")
    keep = ~np.isnan(Xc).any(0)
    Xr, Xcr = E.rank_rows(X[:, keep]), E.rank_rows(Xc[:, keep])
    raw, ok_c = run(Xr, y, classes, Xcr, meta.cptac_class.values, C.outer_folds(y, a.seed), a.ks, a.models,
                    SELECTIONS, a.n_jobs, a.seed)
    os.makedirs(a.out, exist_ok=True)
    s, pr = summarize(raw, ok_c, a.ks, a.models, SELECTIONS)
    s.to_csv(f"{a.out}/cptac_moderated_selector.csv", index=False)
    pr.to_csv(f"{a.out}/cptac_moderated_selector_paired.csv", index=False)
    for col in ("cptac_acc", "tcga_cv_acc", "drop"):
        print(f"\n{col}:")
        print(s.pivot_table(index=["model", "selection"], columns="k", values=col).round(3).to_string())
    print("\npaired contrasts (CPTAC accuracy difference, 95% bootstrap over patients; TCGA CV difference; primary flagged):")
    print(pr.to_string(index=False))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
