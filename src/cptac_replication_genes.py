"""Which gene-level property separates panels that transfer to CPTAC from panels that do not? (diagnostic)

Follow-up to cptac_shift_genes.py, which found NO larger class-matched mean offsets in ANOVA/L1 genes than in
variance-selected or random genes. Three further per-gene properties, all with cancer type held fixed
(11 mapped groups; GBM+LGG merged as in cptac_eval.py), rank features as in cptac_eval.py:
  profile_r         Pearson r across the 11 group means, TCGA versus CPTAC: does the gene's class pattern replicate?
  f_ratio           ANOVA F across the 11 groups in CPTAC divided by the same F in TCGA: how much separating power is kept?
  log_sd_ratio      log(pooled within-class sd in CPTAC / in TCGA), signed; abs_log_sd_ratio is its magnitude (spread change)
Gene sets: final panels fit on ALL TCGA tumors (variance, anova, l1), and random sets of the same size as the null.
Statistic per set = median over the genes of the set; 95% interval = bootstrap over the genes of the set (gene-level
sampling uncertainty only); contrasts are differences of set medians with independent bootstraps.

DECLARED PRIMARY (before running): profile_r at k = 100, anova minus variance. Prediction: negative (ANOVA and L1 genes
replicate their class pattern worse than variance-selected genes). SECONDARY: the other three measures, k = 20, 50, 200, 1000.
Descriptive, not causal: it uses CPTAC data; regression to the mean is expected for any gene chosen on a TCGA statistic,
so f_ratio below 1 for ANOVA/L1 genes is partly built in; profile_r and the spread measures are less affected by selection.

    python src/cptac_replication_genes.py --data-dir data/pancan --cptac data/cptac --out results_extra
Writes <out>/cptac_replication_genes_summary.csv, cptac_replication_genes_contrasts.csv, cptac_replication_genes.csv
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif

import common as C
import cptac_eval as E
from cptac_shift_genes import gene_sets

MEASURES = ("profile_r", "f_ratio", "log_sd_ratio", "abs_log_sd_ratio")


def pooled_sd(X, lab, groups):
    num, den = np.zeros(X.shape[1]), 0
    for g in groups:
        Xg = X[lab == g]
        num += (len(Xg) - 1) * Xg.var(0, ddof=1)
        den += len(Xg) - 1
    return np.sqrt(num / den)


def replication_measures(Xr, y, classes, Xcr, cgroups):
    inv = {c: g for g, cs in E.GROUPS.items() for c in cs}
    tg = np.array([inv.get(c, "") for c in classes[y]])
    gl = [g for g in sorted(E.GROUPS) if (tg == g).sum() > 1 and (cgroups == g).sum() > 1]
    tm, cm = np.isin(tg, gl), np.isin(cgroups, gl)
    MT = np.vstack([Xr[tg == g].mean(0) for g in gl])
    MC = np.vstack([Xcr[cgroups == g].mean(0) for g in gl])
    a, b = MT - MT.mean(0), MC - MC.mean(0)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    r = np.where(den > 1e-12, (a * b).sum(0) / np.maximum(den, 1e-12), 0.0)
    sdT, sdC = pooled_sd(Xr[tm], tg[tm], gl), pooled_sd(Xcr[cm], cgroups[cm], gl)
    lsr = np.log(np.maximum(sdC, 1e-9) / np.maximum(sdT, 1e-9))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        FT = np.nan_to_num(f_classif(Xr[tm], tg[tm])[0])
        FC = np.nan_to_num(f_classif(Xcr[cm], cgroups[cm])[0])
    return {"profile_r": r, "f_ratio": FC / np.maximum(FT, 1e-9), "log_sd_ratio": lsr,
            "abs_log_sd_ratio": np.abs(lsr)}, len(gl)


def summarize(vals, sets, ks, n_null, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(next(iter(vals.values())))
    rows, boots = [], {}
    for k in ks:
        picks = [rng.choice(n, k, replace=False) for _ in range(n_null)]
        for meas, v in vals.items():
            null = np.array([np.median(v[p]) for p in picks])
            for sel, order in sets.items():
                if len(order) < k:
                    continue
                x = v[order[:k]]
                bs = np.array([np.median(rng.choice(x, k)) for _ in range(n_boot)])
                boots[(meas, sel, k)] = bs
                rows.append(dict(measure=meas, selection=sel, k=k, median=float(np.median(x)),
                                 ci_low=float(np.percentile(bs, 2.5)), ci_high=float(np.percentile(bs, 97.5)),
                                 null_median=float(np.median(null)), null_p05=float(np.percentile(null, 5)),
                                 null_p95=float(np.percentile(null, 95)),
                                 share_of_null_below=float((null < np.median(x)).mean())))
    summ = pd.DataFrame(rows)
    crow = []
    for (meas, sel, k), bs in boots.items():
        if sel == "variance" or (meas, "variance", k) not in boots:
            continue
        d = bs - boots[(meas, "variance", k)]
        est = float(summ[(summ.measure == meas) & (summ.selection == sel) & (summ.k == k)]["median"].iloc[0]
                    - summ[(summ.measure == meas) & (summ.selection == "variance") & (summ.k == k)]["median"].iloc[0])
        crow.append(dict(measure=meas, k=k, contrast=f"{sel} minus variance", estimate=est,
                         ci_low=float(np.percentile(d, 2.5)), ci_high=float(np.percentile(d, 97.5)),
                         primary=(meas == "profile_r" and k == 100 and sel == "anova")))
    return summ, pd.DataFrame(crow)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pancan")
    ap.add_argument("--cptac", default="data/cptac")
    ap.add_argument("--out", default="results_extra")
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100, 200, 1000])
    ap.add_argument("--n-null", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    X, y, genes, classes = C.load_data(a.data_dir)
    Xc = np.load(f"{a.cptac}/X.npy")
    meta = pd.read_csv(f"{a.cptac}/meta.csv")
    keep = ~np.isnan(Xc).any(0)
    Xr, Xcr = E.rank_rows(X[:, keep]), E.rank_rows(Xc[:, keep])
    names = np.asarray(genes)[keep]
    vals, ngrp = replication_measures(Xr, y, classes, Xcr, meta.cptac_class.values)
    print(f"{ngrp} cancer types, {Xr.shape[1]} genes; measures done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    sets = gene_sets(Xr, y, a.ks)
    os.makedirs(a.out, exist_ok=True)
    summ, con = summarize(vals, sets, a.ks, a.n_null, a.n_boot, a.seed)
    summ.round(5).to_csv(f"{a.out}/cptac_replication_genes_summary.csv", index=False)
    con.round(5).to_csv(f"{a.out}/cptac_replication_genes_contrasts.csv", index=False)
    gene = pd.DataFrame({"gene": names, **vals})
    for sel, order in sets.items():
        pos = np.full(len(names), np.nan)
        pos[order] = np.arange(len(order))
        gene[f"rank_{sel}"] = pos
    gene.round(5).to_csv(f"{a.out}/cptac_replication_genes.csv", index=False)
    for meas in MEASURES:
        s = summ[summ.measure == meas]
        t = s.pivot_table(index="k", columns="selection", values="median")
        t["null_median"] = s.groupby("k").null_median.first()
        print(f"\n{meas} (median over the gene set; null = random sets of the same size):")
        print(t.round(3).to_string())
    print("\ncontrasts versus variance-selected genes (95% bootstrap over genes; primary flagged):")
    print(con.round(3).to_string(index=False))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
