"""Do genes chosen for class separation carry larger CPTAC-vs-TCGA offsets? (diagnostic for the CPTAC drop)

For every gene, per mapped cancer type G (11 groups; GBM+LGG merged as in cptac_eval.py), the offset is
    d[G] = mean CPTAC rank feature of G patients - mean TCGA rank feature of G tumors,
which holds the cancer type fixed, so a different class mix between cohorts cannot create it.
Per gene (rank features lie in [0, 1], so raw offsets are comparable across genes):
    shift_rms     sqrt(mean over G of d[G]^2)          total offset
    shift_common  |mean over G of d[G]|                the part shared by all types (a pure pipeline offset)
  and the same two divided by the gene's overall TCGA standard deviation (what a standardizing classifier feels):
    shift_rms_std, shift_common_std
Gene sets are the final panels fit on ALL TCGA tumors (variance, anova, l1) and random sets of the same size;
the statistic is the median over the set, compared with a null of random gene sets.

DECLARED PRIMARY: median shift_rms (raw rank units) of the top-100 ANOVA genes versus 2,000 random 100-gene sets and
versus the top-100 variance genes. SECONDARY: the standardized versions, shift_common, and k = 50 and 1000.
This is a descriptive diagnostic, not a causal test: it uses CPTAC data, and sites and tumor sampling differ between
cohorts beyond the pipeline. If selected genes do NOT show larger offsets, the per-gene-offset idea is not supported
by this measure.

    python src/cptac_shift_genes.py --data-dir data/pancan --cptac data/cptac --out results_extra
Writes <out>/cptac_shift_genes_summary.csv and cptac_shift_genes.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import common as C
import cptac_eval as E
import panel_utils as U

MEASURES = ("shift_rms", "shift_common", "shift_rms_std", "shift_common_std")


def gene_shifts(Xr, y, classes, Xcr, groups):
    inv = {c: g for g, cs in E.GROUPS.items() for c in cs}
    tg = np.array([inv.get(c, "") for c in classes[y]])
    D = []
    for g in sorted(E.GROUPS):
        mt, mc = tg == g, groups == g
        if mt.sum() and mc.sum():
            D.append(Xcr[mc].mean(0) - Xr[mt].mean(0))
    D = np.vstack(D)
    sd = np.maximum(Xr.std(0), 1e-9)
    rms, com = np.sqrt((D ** 2).mean(0)), np.abs(D.mean(0))
    return {"shift_rms": rms, "shift_common": com, "shift_rms_std": rms / sd, "shift_common_std": com / sd}, len(D)


def gene_sets(Xr, y, ks):
    return {"variance": np.argsort(-Xr.var(0)),
            "anova": U.rank_genes("anova", Xr, y, max(ks)),
            "l1": U.rank_genes("l1", Xr, y, min(max(ks), C.PREFILTER))}


def summarize(sh, sets, ks, n_null, seed):
    rng = np.random.default_rng(seed)
    n = len(next(iter(sh.values())))
    rows = []
    for k in ks:
        picks = [rng.choice(n, k, replace=False) for _ in range(n_null)]
        for meas in MEASURES:
            null = np.array([np.median(sh[meas][p]) for p in picks])
            for sel, order in sets.items():
                if len(order) < k:
                    continue
                obs = float(np.median(sh[meas][order[:k]]))
                rows.append(dict(measure=meas, selection=sel, k=k, median_shift=obs,
                                 null_median=float(np.median(null)), null_p05=float(np.percentile(null, 5)),
                                 null_p95=float(np.percentile(null, 95)),
                                 ratio_to_null_median=obs / float(np.median(null)),
                                 share_of_null_below=float((null < obs).mean())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pancan")
    ap.add_argument("--cptac", default="data/cptac")
    ap.add_argument("--out", default="results_extra")
    ap.add_argument("--ks", type=int, nargs="+", default=[50, 100, 1000])
    ap.add_argument("--n-null", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    X, y, genes, classes = C.load_data(a.data_dir)
    Xc = np.load(f"{a.cptac}/X.npy")
    meta = pd.read_csv(f"{a.cptac}/meta.csv")
    keep = ~np.isnan(Xc).any(0)
    Xr, Xcr = E.rank_rows(X[:, keep]), E.rank_rows(Xc[:, keep])
    names = np.asarray(genes)[keep]
    sh, ngrp = gene_shifts(Xr, y, classes, Xcr, meta.cptac_class.values)
    print(f"offsets from {ngrp} cancer types over {Xr.shape[1]} genes; selecting panels ({(time.time() - t0) / 60:.1f} min)", flush=True)
    sets = gene_sets(Xr, y, a.ks)
    os.makedirs(a.out, exist_ok=True)
    summ = summarize(sh, sets, a.ks, a.n_null, a.seed)
    summ.round(5).to_csv(f"{a.out}/cptac_shift_genes_summary.csv", index=False)
    gene = pd.DataFrame({"gene": names, **sh})
    for sel, order in sets.items():
        pos = np.full(len(names), np.nan)
        pos[order] = np.arange(len(order))
        gene[f"rank_{sel}"] = pos
    gene.round(5).to_csv(f"{a.out}/cptac_shift_genes.csv", index=False)
    for meas in MEASURES:
        print(f"\n{meas} (median over the gene set; null = random sets of the same size):")
        t = summ[summ.measure == meas].pivot_table(index="k", columns="selection", values="median_shift")
        t["null_median"] = summ[summ.measure == meas].groupby("k").null_median.first()
        t["null_p95"] = summ[summ.measure == meas].groupby("k").null_p95.first()
        print(t.round(4).to_string())
    print("\nratio to the random-set median (1.0 = same as random genes):")
    print(summ.pivot_table(index=["measure", "k"], columns="selection", values="ratio_to_null_median").round(2).to_string())
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
