"""Bootstrap stability of the chosen gene panels (a small version of stability selection).

Each resample draws 801 rows with replacement, refits the selector, and records the panel. We then
report the mean pairwise Jaccard overlap between resamples, for single genes and for groups of
correlated genes (|r| >= 0.8, average linkage; grouping uses no labels), plus how often each gene
is picked. This describes the SELECTOR's stability; it is not a performance estimate.

    python src/stability_bootstrap.py [--data-dir data/raw] [--n-jobs 4] [--n-boot 20]
"""
import argparse
import itertools
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

import common as C

KS = [5, 10, 20, 50]


def one(b, sel_kind, k, X, y, genes, seed):
    rng = np.random.default_rng(seed * 100 + b)
    idx = rng.choice(len(y), size=len(y), replace=True)
    sel = C.make_selector(sel_kind, k).fit(X[idx], y[idx])
    return sel_kind, k, b, C.panel_names(sel, genes)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=20)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    t0 = time.time()
    jobs = [(b, s, k) for b in range(a.n_boot) for s in ("anova", "l1") for k in KS]
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(one)(b, s, k, X, y, genes, a.seed) for b, s, k in jobs)
    panels = {}
    for s, k, b, p in res:
        panels.setdefault((s, k), []).append(p)

    # correlated-gene groups over every gene ever selected (no labels used)
    gidx = {g: i for i, g in enumerate(genes)}
    used = sorted({g for ps in panels.values() for p in ps for g in p}, key=gidx.get)
    R = np.nan_to_num(np.corrcoef(X[:, [gidx[g] for g in used]].astype(np.float64), rowvar=False))
    D = 1 - np.abs(R)
    np.fill_diagonal(D, 0)
    cl = dict(zip(used, fcluster(linkage(squareform(D, checks=False), "average"), t=0.2,
                                 criterion="distance")))

    rows, freq_rows = [], []
    for (s, k), ps in sorted(panels.items()):
        pairs = list(itertools.combinations(ps, 2))
        gj = [jaccard(p, q) for p, q in pairs]
        cj = [jaccard({cl[g] for g in p}, {cl[g] for g in q}) for p, q in pairs]
        counts = pd.Series([g for p in ps for g in p]).value_counts()
        rows.append(dict(selector=s, k=k, n_boot=len(ps), gene_jaccard=np.mean(gj),
                         gene_jaccard_sd=np.std(gj), cluster_jaccard=np.mean(cj),
                         cluster_jaccard_sd=np.std(cj),
                         genes_in_90pct_of_resamples=int((counts >= 0.9 * len(ps)).sum()),
                         distinct_genes_ever_picked=len(counts)))
        for g, c in counts.head(15).items():
            freq_rows.append(dict(selector=s, k=k, gene=g, frequency=c / len(ps), cluster=int(cl[g])))
    t = pd.DataFrame(rows).round(3)
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    t.to_csv(f"{a.out}/stability_bootstrap.csv", index=False)
    pd.DataFrame(freq_rows).round(3).to_csv(f"{a.out}/stability_bootstrap_top_genes.csv", index=False)
    print(t.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, s in zip(axes, ("anova", "l1")):
        d = t[t.selector == s]
        ax.errorbar(d.k, d.gene_jaccard, yerr=d.gene_jaccard_sd, marker="o", capsize=2, label="same gene")
        ax.errorbar(d.k, d.cluster_jaccard, yerr=d.cluster_jaccard_sd, marker="s", ls="--", capsize=2,
                    label="same correlated-gene group")
        ax.set_xscale("log")
        ax.set_xlabel("panel size")
        ax.set_title(f"{s.upper()} ({a.n_boot} bootstraps)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean pairwise Jaccard across resamples")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.out}/figures/stability_bootstrap.png", dpi=160)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
