"""One shared panel versus cancer-specific panels, under the SAME total gene budget.

shared            the top `budget` genes ranked for the multiclass problem.
specific_union    each cancer type gets its own one-vs-rest ranking; genes are taken round-robin from
                  the five rankings (skipping genes already taken) until `budget` distinct genes are
                  chosen, so the union has exactly the same size as the shared panel. A multiclass
                  model is then fit on that union.
specific_ensemble the same specific panel, but each cancer type's detector (logistic regression) sees
                  ONLY the genes its own ranking contributed; prediction = highest detector score.

All rankings use training rows only; the outer test fold is scored once.

    python src/shared_vs_specific.py [--data-dir data/raw] [--n-jobs 4] [--budgets 10 20]
"""
import argparse
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler

import common as C
import panel_utils as U


def specific_panel(kind, Xtr, ytr, budget, n_classes):
    """Round-robin union of per-class rankings. Returns (gene indices, {class: its genes})."""
    ranks = [U.rank_genes(kind, Xtr, (ytr == c).astype(int), budget) for c in range(n_classes)]
    chosen, owned, ptr = [], {c: [] for c in range(n_classes)}, [0] * n_classes
    while len(chosen) < budget:
        progressed = False
        for c in range(n_classes):
            while ptr[c] < len(ranks[c]) and ranks[c][ptr[c]] in chosen:
                ptr[c] += 1
            if ptr[c] < len(ranks[c]) and len(chosen) < budget:
                chosen.append(ranks[c][ptr[c]])
                owned[c].append(ranks[c][ptr[c]])
                progressed = True
        if not progressed:
            break
    return np.array(chosen), owned


def run(fold, tr, te, kind, budget, X, y, genes, seed, n_classes):
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    shared = U.rank_genes(kind, Xtr, ytr, budget)
    spec, owned = specific_panel(kind, Xtr, ytr, budget, n_classes)
    rows, preds = [], []

    def add(panel_type, model, pred):
        rows.append(dict(fold=fold, selector=kind, budget=budget, panel_type=panel_type, model=model,
                         accuracy=accuracy_score(yte, pred), macro_f1=f1_score(yte, pred, average="macro")))
        preds.append(pd.DataFrame(dict(fold=fold, selector=kind, budget=budget, panel_type=panel_type,
                                       model=model, sample=te, y_true=yte, y_pred=pred)))

    for model in U.FIXED:
        add("shared", model, U.score_panel(model, Xtr, ytr, Xte, yte, shared, seed)[2])
        add("specific_union", model, U.score_panel(model, Xtr, ytr, Xte, yte, spec, seed)[2])
    scores = np.zeros((len(te), n_classes))
    for c in range(n_classes):                       # each detector sees only its own genes
        g = np.array(owned[c]) if owned[c] else spec[:1]
        sc = StandardScaler().fit(Xtr[:, g])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            det = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(Xtr[:, g]), (ytr == c).astype(int))
        scores[:, c] = det.decision_function(sc.transform(Xte[:, g]))
    add("specific_ensemble", "per_class_logreg", scores.argmax(1))
    meta = dict(fold=fold, selector=kind, budget=budget, shared=[str(genes[i]) for i in shared],
                specific=[str(genes[i]) for i in spec],
                owned={int(c): [str(genes[i]) for i in v] for c, v in owned.items()},
                overlap=len(set(shared) & set(spec)))
    return rows, pd.concat(preds), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--budgets", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    nc = len(classes)
    folds = C.outer_folds(y, a.seed)
    jobs = [(i, tr, te, s, b) for i, (tr, te) in enumerate(folds) for s in ("anova", "l1") for b in a.budgets]
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(run)(i, tr, te, s, b, X, y, genes, a.seed, nc) for i, tr, te, s, b in jobs)
    df = pd.DataFrame([r for rows, _, _ in res for r in rows])
    pr = pd.concat([p for _, p, _ in res])
    metas = [m for _, _, m in res]
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    df.to_csv(f"{a.out}/shared_vs_specific_metrics.csv", index=False)
    pr.to_csv(f"{a.out}/shared_vs_specific_predictions.csv", index=False)
    pd.Series(metas).to_json(f"{a.out}/shared_vs_specific_panels.json")

    g = (df.groupby(["selector", "budget", "panel_type", "model"])
         .agg(acc=("accuracy", "mean"), sd=("accuracy", "std"), macro_f1=("macro_f1", "mean"))
         .reset_index().round(4))
    rec = []
    for key, d in pr.groupby(["selector", "budget", "panel_type", "model"]):
        r = recall_score(d.y_true, d.y_pred, average=None, labels=range(nc), zero_division=0)
        rec.append(dict(zip(["selector", "budget", "panel_type", "model"], key),
                        **{f"recall_{classes[c]}": round(float(r[c]), 3) for c in range(nc)}))
    g = g.merge(pd.DataFrame(rec), on=["selector", "budget", "panel_type", "model"])
    g.to_csv(f"{a.out}/shared_vs_specific_summary.csv", index=False)
    ov = (pd.DataFrame(metas).groupby(["selector", "budget"]).overlap.mean().rename("genes_in_both").reset_index())
    ov.to_csv(f"{a.out}/shared_vs_specific_overlap.csv", index=False)

    print("\n=== accuracy under equal gene budgets (mean over outer folds) ===")
    print(g.pivot_table(index=["selector", "budget", "model"], columns="panel_type", values="acc")
          .round(4).to_string())
    print("\n=== genes shared by the shared panel and the specific panel (mean) ===")
    print(ov.round(2).to_string(index=False))
    print("\n=== per-class recall, logreg_l1 / per_class_logreg ===")
    show = g[g.model.isin(["logreg_l1", "per_class_logreg"])]
    hard = [f"recall_{c}" for c in ("READ", "COAD", "ESCA", "STAD", "LUAD", "LUSC", "KIRC", "KIRP", "UCS")
            if f"recall_{c}" in g.columns]
    rc = hard if len(classes) > 8 else [c for c in g.columns if c.startswith("recall_")]
    print(show[["selector", "budget", "panel_type"] + rc].to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, s in zip(axes, ("anova", "l1")):
        d = g[(g.selector == s) & (g.model.isin(["logreg_l1", "per_class_logreg"]))]
        for j, pt in enumerate(("shared", "specific_union", "specific_ensemble")):
            e = d[d.panel_type == pt].sort_values("budget")
            xs = np.arange(len(e)) + (j - 1) * 0.27
            ax.bar(xs, e.acc, 0.27, yerr=e["sd"], capsize=2, label=pt)
            ax.set_xticks(np.arange(len(e)), [str(b) for b in e.budget])
        ax.set_xlabel("total gene budget")
        ax.set_title(f"{s.upper()} ranking")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("test accuracy")
    axes[0].set_ylim(max(0.5, g.acc.min() - 0.05), 1.0)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{a.out}/figures/shared_vs_specific.png", dpi=160)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
