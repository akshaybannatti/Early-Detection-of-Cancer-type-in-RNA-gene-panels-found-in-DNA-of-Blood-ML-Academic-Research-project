"""Robustness of minimal panels to assay-like corruption of the TEST samples.

Models (trained on clean TCGA tumors, 5-fold CV, cancer-type classification):
  L1 k=20, L1 k=50, ANOVA k=50 panels, and a "full" model on the top-2000 ANOVA genes.
Corruptions are applied to held-out test rows only, on the log2-expression scale of the Toil data:
  noise     : add Gaussian noise with sd = s x (per-gene sd of the training data)       s in 0.25, 0.5, 1, 2
  dropout   : each gene of each sample is set to the training 1st percentile with prob p  p in 0.1, 0.25, 0.5
  quantize  : round expression to a grid of width q (coarse read-out)                     q in 0.5, 1, 2
  offset    : add one random shift N(0, s) to ALL genes of a sample (normalization error) s in 0.5, 1, 2
Every corruption is repeated --reps times with different random seeds; we report mean and sd over folds x reps.
Question: do small panels collapse faster than a model that has thousands of genes to fall back on?
"""
import argparse, os, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
import multi_utils as M
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = [("L1 k=20", "l1", 20), ("L1 k=50", "l1", 50), ("ANOVA k=50", "anova", 50), ("Full (2000 genes)", "anova", 2000)]
SETTINGS = ([("none", 0.0)] + [("noise", s) for s in (0.25, 0.5, 1.0, 2.0)] + [("dropout", p) for p in (0.1, 0.25, 0.5)]
            + [("quantize", q) for q in (0.5, 1.0, 2.0)] + [("offset", s) for s in (0.5, 1.0, 2.0)])

def corrupt(Xte, kind, level, gene_sd, low, rng):
    Z = Xte.copy()
    if kind == "noise":
        Z += rng.normal(size=Z.shape).astype(np.float32) * (level * gene_sd)
    elif kind == "dropout":
        mask = rng.random(Z.shape) < level
        Z = np.where(mask, low, Z)
    elif kind == "quantize":
        Z = np.round(Z / level) * level
    elif kind == "offset":
        Z += rng.normal(0, level, size=(Z.shape[0], 1)).astype(np.float32)
    return Z.astype(np.float32)

def fold_job(f, tr, te, X, y, reps, seed):
    gene_sd = X[tr].std(0).astype(np.float32)
    low = np.percentile(X[tr], 1, axis=0).astype(np.float32)
    # one ranking per selector reused across k (the ranking does not depend on k)
    ranks = {kind: M.rank_genes_multi(X[tr], y[tr], kind) for kind in ("l1", "anova")}
    rows = []
    for name, kind, k in MODELS:
        cols = ranks[kind][:k]
        clf, cols = M.fit_panel_model(X[tr], y[tr], kind, k, cols=cols)
        for ckind, level in SETTINGS:
            for r in range(1 if ckind == "none" else reps):
                rng = np.random.default_rng(seed * 1000 + f * 100 + r)
                Zte = corrupt(X[te], ckind, level, gene_sd, low, rng)
                p = clf.predict(Zte[:, cols])
                rows.append(dict(fold=f, rep=r, model=name, corruption=ckind, level=level,
                                 acc=accuracy_score(y[te], p), macro_f1=f1_score(y[te], p, average="macro")))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="data/toil_prepared")
    ap.add_argument("--out", default="results_pancan")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    t0 = time.time()
    X, meta, genes = M.load_tumors(a.prep)
    y = meta["cancer"].values
    print(f"{len(X)} tumors, {len(set(y))} cancer types, {X.shape[1]} genes")
    res = Parallel(n_jobs=a.n_jobs)(delayed(fold_job)(f, tr, te, X, y, a.reps, a.seed)
                                    for f, (tr, te) in enumerate(M.folds(y, 5, a.seed)))
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(os.path.join(a.out, "assay_robustness_raw.csv"), index=False)
    g = (df.groupby(["model", "corruption", "level"])
           .agg(acc=("acc", "mean"), acc_sd=("acc", "std"), macro_f1=("macro_f1", "mean")).reset_index())
    g.to_csv(os.path.join(a.out, "assay_robustness.csv"), index=False)
    pd.set_option("display.width", 220)
    piv = g.assign(setting=g.corruption + " " + g.level.astype(str)).pivot(index="setting", columns="model", values="acc")
    order = [f"{c} {float(l)}" for c, l in SETTINGS]
    print("\nAccuracy (mean over folds x reps):\n", piv.loc[order, [m[0] for m in MODELS]].round(4).to_string())

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, ck, xl in zip(axes, ["noise", "dropout", "quantize", "offset"],
                          ["noise sd (x gene sd)", "dropout probability", "grid width (log2)", "per-sample shift sd (log2)"]):
        for (name, _, _), mk in zip(MODELS, ["o", "s", "^", "D"]):
            d = g[(g.model == name) & (g.corruption == ck)].sort_values("level")
            base = g[(g.model == name) & (g.corruption == "none")].acc.iloc[0]
            ax.errorbar([0] + list(d.level), [base] + list(d.acc), yerr=[0] + list(d.acc_sd.fillna(0)),
                        marker=mk, ms=4, lw=1.2, capsize=2, label=name)
        ax.set_xlabel(xl); ax.set_title(ck); ax.grid(alpha=.25)
    axes[0].set_ylabel("Cancer-type accuracy")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "figures", "assay_robustness.png"), dpi=160, bbox_inches="tight")
    print(f"\nDone in {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
