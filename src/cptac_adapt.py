"""Label-efficiency study: how many labeled CPTAC patients does it take to fix the cross-cohort drop?

Each repeat splits CPTAC by PATIENT (stratified by class, fixed seed): 40% become a locked TEST set that no
strategy ever trains on or scales with; the other 60% is the POOL. Labeled patients are drawn from the pool
(nested: the budget-5 set is inside the budget-10 set, and so on); the pool's features, without labels, are the
"unlabeled target data" some strategies may use. Gene panels come from cptac_robust_orders.json, which was fixed
using TCGA only; all features are per-sample ranks; the classifier is L1 logistic regression with fixed C = 1.
The label space is the 11 mapped CPTAC groups (GBM and LGG merged), so the TCGA models for the adaptation
strategies are trained on the TCGA samples of those classes only.

PRE-DECLARED strategies (nothing was tuned on CPTAC; weights are fixed values, not searched):
  tcga29                   baseline of the earlier scripts: 29-class TCGA model, scored in the same groups
  tcga11                   TCGA model in the 11-group space (an easier problem: no catch-all classes)
  tcga11_selfscale         tcga11, test features standardized with the unlabeled pool's mean/sd (no labels)
  pooled_w1 / pooled_w10   TCGA plus the labeled CPTAC patients (copied 1x / 10x), TCGA standardization
  domainstd_pooled_w10     like pooled_w10, but each cohort standardized with its own statistics
  target_only              trained on the labeled CPTAC patients only
Budgets: 5 10 20 40 labeled patients per class (55 to 440 patients). 5 repeats with different splits.
PRIMARY: panel rank/l1:100, 20 per class, accuracy of pooled_w10 minus tcga11 (mean over repeats, paired by split).
Caveats: the repeats share patients, so the sd across repeats understates real uncertainty; including the
site-stable panel was motivated by earlier CPTAC results, so this is not a blind panel choice.

    python src/cptac_adapt.py --data-dir data/pancan --cptac data/cptac --out results_extra --n-jobs 5
Writes <out>/cptac_adapt_raw.csv (every repeat), cptac_adapt_summary.csv (mean, sd, difference to tcga11), figures/cptac_adapt.png
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

import common as C
import cptac_eval as E
import panel_utils as U

BASE = ["tcga29", "tcga11", "tcga11_selfscale"]
LABELED = ["pooled_w1", "pooled_w10", "domainstd_pooled_w10", "target_only"]


def make_split(groups, rep, test_frac=0.4):
    rng = np.random.default_rng(1000 + rep)
    test, pool = [], {}
    for g in sorted(set(groups)):
        ix = np.flatnonzero(groups == g)
        rng.shuffle(ix)
        nt = int(round(test_frac * len(ix)))
        test.extend(ix[:nt])
        pool[g] = ix[nt:]
    return np.array(test), pool


def fit_pred(A, ya, B, seed):
    return C.make_classifier("logreg_l1", U.FIXED["logreg_l1"], seed).fit(A, ya).predict(B)


def metrics(pred, truth, G):
    ok = pred == truth
    per = [ok[truth == g].mean() for g in range(len(G)) if (truth == g).any()]
    return float(ok.mean()), float(np.mean(per))


def job(rep, label, cols, Xr, Xcr, y29, classes, in11, y11, gidx, G, groups, budgets, seed, inv):
    test, pool = make_split(groups, rep)
    Xt, Xc = Xr[:, cols], Xcr[:, cols]
    truth = gidx[test]
    sc = StandardScaler().fit(Xt)
    A = sc.transform(Xt)
    A11, a11 = A[in11], y11[in11]
    pool_all = np.concatenate(list(pool.values()))
    sc_t = StandardScaler().fit(Xc[pool_all])
    rows = []

    def add(strategy, n, pred):
        acc, mac = metrics(pred, truth, G)
        rows.append(dict(rep=rep, panel=label, n_per_class=n, strategy=strategy, accuracy=acc, macro_recall=mac,
                         n_test=len(test)))
    names = classes[fit_pred(A, y29, sc.transform(Xc[test]), seed)]
    p29 = np.array([G.index(inv[n]) if n in inv else -1 for n in names])
    add("tcga29", 0, p29)
    add("tcga11", 0, fit_pred(A11, a11, sc.transform(Xc[test]), seed))
    add("tcga11_selfscale", 0, fit_pred(A11, a11, sc_t.transform(Xc[test]), seed))
    for n in budgets:
        lab = np.concatenate([pool[g][:n] for g in sorted(pool)])
        yl = gidx[lab]
        for w in (1, 10):
            Al = np.repeat(sc.transform(Xc[lab]), w, axis=0)
            add(f"pooled_w{w}", n, fit_pred(np.vstack([A11, Al]), np.concatenate([a11, np.repeat(yl, w)]),
                                            sc.transform(Xc[test]), seed))
        Al = np.repeat(sc_t.transform(Xc[lab]), 10, axis=0)
        add("domainstd_pooled_w10", n, fit_pred(np.vstack([A11, Al]), np.concatenate([a11, np.repeat(yl, 10)]),
                                                sc_t.transform(Xc[test]), seed))
        sc_l = StandardScaler().fit(Xc[lab])
        add("target_only", n, fit_pred(sc_l.transform(Xc[lab]), yl, sc_l.transform(Xc[test]), seed))
    return rows


def plot(summ, panels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"pooled_w1": ("#0072B2", "o", "-"), "pooled_w10": ("#D55E00", "s", "-"),
             "domainstd_pooled_w10": ("#009E73", "^", "-"), "target_only": ("#CC79A7", "D", "-")}
    base = {"tcga29": ("#000000", "--"), "tcga11": ("#555555", ":"), "tcga11_selfscale": ("#E69F00", "-.")}
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2), sharey=True, squeeze=False)
    for ax, (label, _) in zip(axes[0], panels):
        d = summ[summ.panel == label]
        for s, (col, ls) in base.items():
            v = d[(d.strategy == s) & (d.n_per_class == 0)].accuracy_mean
            if len(v):
                ax.axhline(float(v.iloc[0]), color=col, ls=ls, lw=1.4, label=s)
        for s, (col, mk, ls) in style.items():
            q = d[d.strategy == s].sort_values("n_per_class")
            ax.errorbar(q.n_per_class, q.accuracy_mean, yerr=q.accuracy_sd, color=col, marker=mk, ls=ls, lw=1.6,
                        ms=5, capsize=2, label=s)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("labeled CPTAC patients per class")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("accuracy on locked CPTAC test patients")
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pancan")
    ap.add_argument("--cptac", default="data/cptac")
    ap.add_argument("--out", default="results_extra")
    ap.add_argument("--orders", default=None)
    ap.add_argument("--panels", nargs="+", default=["rank/l1:50", "rank/l1:100", "rank/l1_ss25:100"])
    ap.add_argument("--budgets", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    t0 = time.time()
    X, y, genes, classes = C.load_data(a.data_dir)
    Xc = np.load(f"{a.cptac}/X.npy")
    groups_all = pd.read_csv(f"{a.cptac}/meta.csv").cptac_class.values
    keep = ~np.isnan(Xc).any(0)
    X, Xc, genes = X[:, keep], Xc[:, keep], genes[keep]
    Xr, Xcr = E.rank_rows(X), E.rank_rows(Xc)
    G = sorted(E.GROUPS)
    ok = np.isin(groups_all, G)
    Xcr, groups = Xcr[ok], groups_all[ok]
    gidx = np.array([G.index(g) for g in groups])
    inv = {c: g for g, cs in E.GROUPS.items() for c in cs}
    in11 = np.array([c in inv for c in classes[y]])
    y11 = np.array([G.index(inv[c]) if c in inv else -1 for c in classes[y]])
    orders = json.load(open(a.orders or f"{a.out}/cptac_robust_orders.json"))
    col = {g: i for i, g in enumerate(genes)}
    panels = []
    for tok in a.panels:
        key, k = tok.rsplit(":", 1)
        panels.append((tok, np.array([col[g] for g in orders[key][:int(k)]])))
    res = Parallel(n_jobs=a.n_jobs)(
        delayed(job)(rep, label, cols, Xr, Xcr, y, classes, in11, y11, gidx, G, groups, a.budgets, a.seed, inv)
        for rep in range(a.reps) for label, cols in panels)
    raw = pd.DataFrame([r for rs in res for r in rs])
    base = raw[raw.strategy == "tcga11"].rename(columns={"accuracy": "base_acc"})[["rep", "panel", "base_acc"]]
    raw = raw.merge(base, on=["rep", "panel"])
    raw["diff_vs_tcga11"] = raw.accuracy - raw.base_acc
    raw.drop(columns="base_acc").round(4).to_csv(f"{a.out}/cptac_adapt_raw.csv", index=False)
    summ = (raw.groupby(["panel", "strategy", "n_per_class"])
            .agg(accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
                 macro_recall_mean=("macro_recall", "mean"), diff_vs_tcga11_mean=("diff_vs_tcga11", "mean"),
                 diff_vs_tcga11_sd=("diff_vs_tcga11", "std"), n_test=("n_test", "mean")).round(4).reset_index())
    summ.to_csv(f"{a.out}/cptac_adapt_summary.csv", index=False)
    plot(summ, panels, f"{a.out}/figures/cptac_adapt.png")
    order = BASE + LABELED
    for label, _ in panels:
        t = (summ[summ.panel == label].pivot(index="strategy", columns="n_per_class", values="accuracy_mean")
             .reindex(order))
        print(f"\npanel {label}: accuracy on locked CPTAC test patients (mean over {a.reps} repeats)\n"
              + t.to_string(na_rep="-"))
    prim = summ[(summ.panel == "rank/l1:100") & (summ.strategy == "pooled_w10") & (summ.n_per_class == 20)]
    if len(prim):
        p = prim.iloc[0]
        print(f"\nPRIMARY (declared in advance): rank/l1:100, 20 per class, pooled_w10 minus tcga11 = "
              f"{p.diff_vs_tcga11_mean:+.4f} (sd over repeats {p.diff_vs_tcga11_sd:.4f})")
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
