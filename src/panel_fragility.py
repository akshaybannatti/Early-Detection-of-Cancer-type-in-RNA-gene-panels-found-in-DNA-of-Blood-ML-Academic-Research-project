"""How fragile is a small gene panel?  Remove its most important gene(s) and see what happens.

For each outer fold the panel (default 10 genes) is selected on TRAINING rows only. Genes are ranked
by importance inside the panel (|L1 logistic weight| on training rows). Then, on the untouched test fold:

  noretrain   the full-panel model is kept, but the removed gene's value is replaced by the training
              mean at test time. This is damage: "what if that gene's measurement fails?"
  retrain     the model is refit on the remaining panel genes. This is redundancy inside the panel:
              "do the other genes carry the same information?"
  backfill    the removed gene is deleted from the data and the SELECTOR is rerun for a new panel of
              the same size. This is replaceability: "does another gene take its place?"
  loo_retrain every single gene removed in turn (refit), reported by its importance rank.

    python src/panel_fragility.py [--data-dir data/raw] [--n-jobs 4] [--ks 10] [--max-remove 3]
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

import common as C
import panel_utils as U


def run(fold, tr, te, kind, k, models, X, y, genes, gidx, seed, max_remove):
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    idx = U.fit_panel(kind, k, Xtr, ytr, genes, gidx)
    sc = StandardScaler().fit(Xtr[:, idx])
    Ztr, Zte = sc.transform(Xtr[:, idx]), sc.transform(Xte[:, idx])
    imp = np.abs(C.l1_weights(C.make_l1_logreg(1.0).fit(Ztr, ytr))).sum(axis=0)
    order = np.argsort(-imp)                       # positions inside the panel, most important first
    rows = []

    def add(model, scenario, n_removed, pred, rank=-1, overlap=np.nan):
        rows.append(dict(fold=fold, selector=kind, k=k, model=model, scenario=scenario,
                         n_removed=n_removed, rank=rank, overlap_with_old=overlap,
                         accuracy=accuracy_score(yte, pred), macro_f1=f1_score(yte, pred, average="macro")))

    for model in models:
        full = C.make_classifier(model, U.FIXED[model], seed).fit(Ztr, ytr)
        add(model, "full", 0, full.predict(Zte))
        for n in range(1, max_remove + 1):
            drop = order[:n]
            keep = np.setdiff1d(np.arange(k), drop)
            Z0 = Zte.copy()
            Z0[:, drop] = 0.0                        # standardized training mean
            add(model, "noretrain", n, full.predict(Z0))
            re = C.make_classifier(model, U.FIXED[model], seed).fit(Ztr[:, keep], ytr)
            add(model, "retrain", n, re.predict(Zte[:, keep]))
        for r, pos in enumerate(order):               # leave-one-out by importance rank
            keep = np.setdiff1d(np.arange(k), [pos])
            m = C.make_classifier(model, U.FIXED[model], seed).fit(Ztr[:, keep], ytr)
            add(model, "loo_retrain", 1, m.predict(Zte[:, keep]), rank=r)

    # backfill: delete the top-n genes from the training data, rerun the selector
    removed_log = {}
    for n in range(1, max_remove + 1):
        gone = idx[order[:n]]
        Xtr2 = Xtr.copy()
        Xtr2[:, gone] = 0.0                            # constant column -> variance filter drops it
        new = U.fit_panel(kind, k, Xtr2, ytr, genes, gidx)
        overlap = len(set(new) & (set(idx) - set(gone))) / (k - n)
        for model in models:
            _, _, pred = U.score_panel(model, Xtr, ytr, Xte, yte, new, seed)
            add(model, "backfill", n, pred, overlap=overlap)
        removed_log[n] = [str(genes[g]) for g in gone]
    return rows, dict(key=f"{fold}|{kind}|{k}", panel=[str(genes[i]) for i in idx[order]],
                      removed=removed_log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--ks", type=int, nargs="+", default=[10])
    ap.add_argument("--max-remove", type=int, default=3)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    gidx = U.gene_index(genes)
    models = list(U.FIXED)
    folds = C.outer_folds(y, a.seed)
    jobs = [(i, tr, te, s, k) for i, (tr, te) in enumerate(folds) for s in ("anova", "l1") for k in a.ks]
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(run)(i, tr, te, s, k, models, X, y, genes, gidx, a.seed, a.max_remove)
        for i, tr, te, s, k in jobs)
    df = pd.DataFrame([r for rows, _ in res for r in rows])
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    df.to_csv(f"{a.out}/fragility_runs.csv", index=False)
    pd.Series({m["key"]: m for _, m in res}).to_json(f"{a.out}/fragility_panels.json")

    full = df[df.scenario == "full"].groupby(["selector", "k", "model"]).accuracy.mean().rename("full_acc")
    g = (df[df.scenario != "loo_retrain"]
         .groupby(["selector", "k", "model", "scenario", "n_removed"])
         .agg(acc=("accuracy", "mean"), sd=("accuracy", "std"), overlap=("overlap_with_old", "mean"))
         .reset_index().join(full, on=["selector", "k", "model"]))
    g["drop"] = g.full_acc - g.acc
    g.round(4).to_csv(f"{a.out}/fragility_summary.csv", index=False)
    loo = (df[df.scenario == "loo_retrain"].groupby(["selector", "k", "model", "rank"])
           .accuracy.mean().reset_index().join(full, on=["selector", "k", "model"]))
    loo["drop"] = loo.full_acc - loo.accuracy
    loo.round(4).to_csv(f"{a.out}/fragility_loo_by_rank.csv", index=False)

    for k in a.ks:
        print(f"\n=== panel of {k} genes: mean accuracy over folds (drop vs full panel) ===")
        t = g[g.k == k].pivot_table(index=["selector", "model"], columns=["scenario", "n_removed"],
                                    values="drop")
        print(t.round(4).to_string())
        print("full-panel accuracy:")
        print(full.xs(k, level="k").round(4).to_string())

    k0 = a.ks[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, s in zip(axes, ("anova", "l1")):
        d = g[(g.selector == s) & (g.k == k0)].groupby(["scenario", "n_removed"]).acc.mean().reset_index()
        f0 = full.xs((s, k0)).mean()
        for sc_name, st in (("noretrain", "o-"), ("retrain", "s--"), ("backfill", "^:")):
            e = d[d.scenario == sc_name]
            ax.plot([0] + list(e.n_removed), [f0] + list(e.acc), st, label=sc_name)
        ax.set_title(f"{s.upper()} selector, {k0}-gene panel")
        ax.set_xlabel("top genes removed")
        ax.set_xticks(range(0, a.max_remove + 1))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy (mean over folds, models)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.out}/figures/fragility.png", dpi=160)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
