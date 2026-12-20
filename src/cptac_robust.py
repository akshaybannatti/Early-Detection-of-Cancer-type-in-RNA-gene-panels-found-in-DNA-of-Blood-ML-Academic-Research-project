"""Cross-cohort robustness study. Trains on TCGA only; tests on CPTAC (run after cptac_build.py).

PRE-DECLARED DESIGN. This list was fixed before any of these variants was run on CPTAC. Everything is reported,
nothing is dropped; only the one comparison marked PRIMARY is a confirmatory test, the rest are exploratory.
  harmonization   raw (no harmonization), rank (per-sample rank/(n-1), as in cptac_eval.py), quantile (each sample
                  mapped onto the mean TCGA sorted profile; a monotone function of the rank, so this tests the
                  SHAPE of the transform, not a different kind of harmonization). Labels are never used.
  selection       anova, l1 (as before), and site-stable variants "ss25"/"ss50": first drop the 25% / 50% of genes
                  with the largest SITE SENSITIVITY, then rank as usual. Site sensitivity = ANOVA F of the gene's
                  within-class residual (class mean removed) across TCGA tissue source sites (sites with >= 10
                  training rows). It is computed on TCGA training rows only; CPTAC is never touched.
                  Hypothesis: genes that vary a lot between sites inside one cancer type are the technically
                  fragile ones, so dropping them should help on a new pipeline.
  panel size k    20 50 100 200 500 1000 (the L1 ranking exists only inside the 1000-gene ANOVA prefilter)
  model           logistic regression, L1 penalty, fixed C = 1 (no tuning)
  PRIMARY         rank harmonization, L1, k = 100: CPTAC accuracy of l1_ss25 minus l1, paired bootstrap 95% CI.
Also run: 5-fold TCGA CV (rank features, same selections) to measure what the site-stable rule costs inside TCGA.
Confidence intervals resample CPTAC patients (1000 bootstrap draws, shared across variants so differences are paired).

    python src/cptac_robust.py --data-dir data/pancan --cptac data/cptac --out results_extra --n-jobs 5
Writes <out>/cptac_robust_summary.csv, cptac_robust_paired.csv, cptac_robust_cv.csv, cptac_robust_orders.json
"""
import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler

import common as C
import cptac_eval as E
import cross_site_cv as CS
import panel_utils as U

SELECTIONS = [("anova", "anova", 0.0), ("l1", "l1", 0.0), ("anova_ss25", "anova", 0.25),
              ("l1_ss25", "l1", 0.25), ("anova_ss50", "anova", 0.50), ("l1_ss50", "l1", 0.50)]
HARMS = ("raw", "rank", "quantile")
CATCH = ("THYM", "SARC")
MIN_SITE = 10


def reference_profile(X, chunk=1000):
    s = np.zeros(X.shape[1], dtype=np.float64)
    for i in range(0, len(X), chunk):
        s += np.sort(X[i:i + chunk], axis=1).sum(0, dtype=np.float64)
    return (s / len(X)).astype(np.float32)


def quantile_map(X, ref, chunk=1000):
    out = np.empty(X.shape, dtype=np.float32)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = ref[np.argsort(np.argsort(X[i:i + chunk], axis=1), axis=1)]
    return out


def harmonize(name, X, Xc):
    if name == "raw":
        return X.astype(np.float32), Xc.astype(np.float32)
    if name == "rank":
        return E.rank_rows(X), E.rank_rows(Xc)
    ref = reference_profile(X)
    return quantile_map(X, ref), quantile_map(Xc, ref)


def site_score(Xtr, ytr, gtr):
    """Per-gene F of the within-class residual across sites (training rows only)."""
    R = Xtr.astype(np.float32, copy=True)
    for c in np.unique(ytr):
        m = ytr == c
        R[m] -= R[m].mean(0)
    sites, cnt = np.unique(gtr, return_counts=True)
    ok = np.isin(gtr, sites[cnt >= MIN_SITE])
    codes = np.unique(gtr[ok], return_inverse=True)[1]
    if len(np.unique(codes)) < 2:
        return np.zeros(Xtr.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nan_to_num(f_classif(R[ok], codes)[0])


def ranked_genes(kind, q, Xtr, ytr, gtr, topn):
    keep = np.arange(Xtr.shape[1])
    if q > 0:
        S = site_score(Xtr, ytr, gtr)
        keep = np.flatnonzero(S <= np.quantile(S, 1 - q))
    return keep[U.rank_genes(kind, Xtr[:, keep], ytr, topn)]


def fit_eval(order, ks, Xtr, ytr, Xtes, seed):
    out = {}
    for k in ks:
        idx = order[:k]
        sc = StandardScaler().fit(Xtr[:, idx])
        m = C.make_classifier("logreg_l1", U.FIXED["logreg_l1"], seed).fit(sc.transform(Xtr[:, idx]), ytr)
        out[k] = [m.predict(sc.transform(Xt[:, idx])) for Xt in Xtes]
    return out


def cptac_job(h, sel, Xtr, y, sites, Xc, classes, groups, ks, seed):
    name, kind, q = sel
    order = ranked_genes(kind, q, Xtr, y, sites, max(ks))
    rows = []
    for k, (p,) in fit_eval(order, [k for k in ks if k <= len(order)], Xtr, y, [Xc], seed).items():
        names = classes[p]
        rows.append(dict(harmonization=h, selection=name, k=k,
                         correct=np.array([n in E.GROUPS[g] for g, n in zip(groups, names)]),
                         share_thym_sarc=float(np.isin(names, CATCH).mean())))
    return rows, (h, name, [int(i) for i in order])


def cv_job(fold, tr, te, sel, Xr, y, sites, classes, ks, seed):
    name, kind, q = sel
    order = ranked_genes(kind, q, Xr[tr], y[tr], sites[tr], max(ks))
    inv = {c: g for g, cs in E.GROUPS.items() for c in cs}
    names = classes[y[te]]
    keep = np.array([n in inv for n in names])
    rows = []
    for k, (p,) in fit_eval(order, [k for k in ks if k <= len(order)], Xr[tr], y[tr], [Xr[te]], seed).items():
        acc, mac, _ = E.score([inv[n] for n in names[keep]], classes[p[keep]])
        rows.append(dict(fold=fold, selection=name, k=k, accuracy=acc, macro_recall=mac))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pancan")
    ap.add_argument("--cptac", default="data/cptac")
    ap.add_argument("--out", default="results_extra")
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100, 200, 500, 1000])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--skip-cv", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    X, y, genes, classes = C.load_data(a.data_dir)
    sites = CS.site_groups(a.data_dir)
    assert len(sites) == len(y), "site labels do not line up with the samples"
    Xc = np.load(f"{a.cptac}/X.npy")
    groups = pd.read_csv(f"{a.cptac}/meta.csv").cptac_class.values
    keep = ~np.isnan(Xc).any(0)
    X, Xc, genes = X[:, keep], Xc[:, keep], genes[keep]
    H = {h: harmonize(h, X, Xc) for h in HARMS}
    print(f"harmonized, {(time.time() - t0) / 60:.1f} min", flush=True)

    res = Parallel(n_jobs=a.n_jobs)(
        delayed(cptac_job)(h, s, H[h][0], y, sites, H[h][1], classes, groups, a.ks, a.seed)
        for h in HARMS for s in SELECTIONS)
    print(f"CPTAC variants done, {(time.time() - t0) / 60:.1f} min", flush=True)

    idx = np.random.default_rng(0).integers(0, len(groups), (a.boot, len(groups)))
    boot, obs, rows, orders = {}, {}, [], {}
    for rws, (h, name, order) in res:
        orders[f"{h}/{name}"] = [str(genes[i]) for i in order]
        for r in rws:
            c = r["correct"]
            b = c[idx].mean(1)
            key = (h, r["selection"], r["k"])
            boot[key], obs[key] = b, float(c.mean())
            rows.append(dict(harmonization=h, selection=r["selection"], k=r["k"], accuracy=round(float(c.mean()), 4),
                             ci_lo=round(float(np.percentile(b, 2.5)), 4), ci_hi=round(float(np.percentile(b, 97.5)), 4),
                             macro_recall=round(float(pd.Series(c).groupby(groups).mean().mean()), 4),
                             share_thym_sarc=round(r["share_thym_sarc"], 4)))
    summ = pd.DataFrame(rows)
    summ.to_csv(f"{a.out}/cptac_robust_summary.csv", index=False)
    json.dump(orders, open(f"{a.out}/cptac_robust_orders.json", "w"))

    pairs = []

    def add(h, k, label, ka, kb):
        if ka in boot and kb in boot:
            d = boot[ka] - boot[kb]
            pairs.append(dict(harmonization=h, k=k, comparison=label, diff=round(obs[ka] - obs[kb], 4),
                              ci_lo=round(float(np.percentile(d, 2.5)), 4), ci_hi=round(float(np.percentile(d, 97.5)), 4)))
    for h in HARMS:
        for k in a.ks:
            add(h, k, "l1 - anova", (h, "l1", k), (h, "anova", k))
            for fam in ("anova", "l1"):
                for suf in ("ss25", "ss50"):
                    add(h, k, f"{fam}_{suf} - {fam}", (h, f"{fam}_{suf}", k), (h, fam, k))
    pd.DataFrame(pairs).to_csv(f"{a.out}/cptac_robust_paired.csv", index=False)

    try:   # reproducibility check against the earlier cptac_eval.py run (rank features, same models)
        ref = pd.read_csv(f"{a.out}/cptac_eval_summary.csv")
        for _, r in ref[ref.cohort == "cptac"].iterrows():
            key = ("rank", r.selector, int(r.k))
            if key in obs:
                print(f"check vs cptac_eval.py  {r.selector} k={int(r.k)}: earlier {r.accuracy:.4f} now {obs[key]:.4f}",
                      "OK" if abs(r.accuracy - obs[key]) < 1e-4 else "MISMATCH")
    except FileNotFoundError:
        pass

    order_sel = [s[0] for s in SELECTIONS]
    for h in HARMS:
        t = summ[summ.harmonization == h].pivot(index="selection", columns="k", values="accuracy").loc[order_sel]
        print(f"\nCPTAC accuracy, {h} features:\n{t.to_string()}")
    prim = [p for p in pairs if p["harmonization"] == "rank" and p["k"] == 100 and p["comparison"] == "l1_ss25 - l1"]
    if prim:
        p = prim[0]
        print(f"\nPRIMARY (declared in advance): rank, L1, k=100, site-stable(25%) minus standard = {p['diff']:+.4f} "
              f"[{p['ci_lo']:+.4f}, {p['ci_hi']:+.4f}]")

    if not a.skip_cv:
        Xr = H["rank"][0]
        cv = Parallel(n_jobs=a.n_jobs)(
            delayed(cv_job)(i, tr, te, s, Xr, y, sites, classes, a.ks, a.seed)
            for i, (tr, te) in enumerate(C.outer_folds(y, a.seed)) for s in SELECTIONS)
        d = pd.DataFrame([r for rs in cv for r in rs])
        cvs = d.groupby(["selection", "k"]).agg(accuracy=("accuracy", "mean"), sd=("accuracy", "std"),
                                                macro_recall=("macro_recall", "mean")).round(4).reset_index()
        cvs.to_csv(f"{a.out}/cptac_robust_cv.csv", index=False)
        print("\nTCGA 5-fold CV accuracy (rank features, mapped classes):\n"
              + cvs.pivot(index="selection", columns="k", values="accuracy").loc[order_sel].to_string())
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
