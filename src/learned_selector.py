"""Learned gene selection with stochastic gates (Yamada et al., 2020) versus ANOVA and L1.

Question: does a trained, sparsity-regularised selector pick better small panels than the simple
rankings (ANOVA F score, L1 logistic weights) at the same panel size?

Stochastic gates, in short: every gene i gets a gate z_i = clip(mu_i + sigma*noise, 0, 1) that
multiplies the gene before a linear softmax classifier. The loss is cross-entropy plus
lambda * (expected number of open gates), so unhelpful genes are pushed shut. After training, genes
are ranked by mu_i and the top k form the panel. Written in plain numpy (no torch needed).

Fairness: all three selectors see the same training rows, use the same ANOVA prefilter to 1,000
genes and the same standardization, and the final panel is scored by the same downstream model
(L1 logistic regression, C=1, refit on the panel genes of the training rows). Lambda is NOT tuned
on test data: --lam is one fixed value, and --sens-lams reports a sensitivity check; quote the main
value, not the best of the sensitivity values.

    python src/learned_selector.py --data-dir data/pancan --out results_pancan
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
from scipy.special import erf
from sklearn.feature_selection import VarianceThreshold, f_classif
from sklearn.preprocessing import StandardScaler

import common as C
import panel_utils as U

SQRT2 = np.sqrt(2.0)


def prefilter(Xtr, ytr):
    """Same prefilter as the L1 selector: variance filter, then top C.PREFILTER genes by ANOVA F."""
    keep = np.flatnonzero(VarianceThreshold(0.0).fit(Xtr).get_support())
    Xv = Xtr[:, keep]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = np.nan_to_num(f_classif(Xv, ytr)[0])
    pre = keep[np.argsort(-F)[: C.PREFILTER]]
    return pre


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def loss_and_grads(X, Y, W, b, mu, eps, lam, sigma):
    """Cross-entropy + lam * sum Phi(mu/sigma), with the gate noise `eps` fixed for this step."""
    n = len(X)
    raw = mu + sigma * eps
    z = np.clip(raw, 0.0, 1.0)
    Xg = X * z
    P = softmax(Xg @ W + b)
    ce = -np.log(np.clip((P * Y).sum(1), 1e-12, 1)).mean()
    reg = 0.5 * (1 + erf(mu / (sigma * SQRT2)))            # P(gate > 0) = Phi(mu / sigma)
    loss = ce + lam * reg.sum()
    G = (P - Y) / n                                        # dL/dlogits
    dW = Xg.T @ G
    db = G.sum(0)
    dz = ((X * (G @ W.T)).sum(0))                          # dL/dz_j
    dmu = dz * ((raw > 0) & (raw < 1)) + lam * np.exp(-0.5 * (mu / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    return loss, dW, db, dmu


def train_gates(Z, y, K, lam, seed, epochs=300, lr=0.05, sigma=0.5, l2=1e-4):
    """Full-batch Adam on (W, b, mu). Z is the standardized prefiltered matrix."""
    rng = np.random.default_rng(seed)
    n, d = Z.shape
    Y = np.eye(K)[y]
    W = rng.normal(0, 0.01, (d, K))
    b = np.zeros(K)
    mu = np.full(d, 0.5)
    params = [W, b, mu]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, epochs + 1):
        eps = rng.normal(size=d)
        loss, dW, db, dmu = loss_and_grads(Z, Y, W, b, mu, eps, lam, sigma)
        grads = [dW + l2 * W, db, dmu]
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            p -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        mu[:] = np.clip(mu, -0.5, 1.5)
    return mu


def stg_rank(Xtr, ytr, K, lam, seed, topn):
    pre = prefilter(Xtr, ytr)
    Z = StandardScaler().fit_transform(Xtr[:, pre]).astype(np.float64)
    mu = train_gates(Z, ytr, K, lam, seed)
    # stable sort: genes tied on gate value (e.g. all closed gates) keep their ANOVA-F order
    return pre[np.argsort(-mu, kind="stable")[:topn]], int((mu > 0).sum())


def jaccard_mean(sets):
    out = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            out.append(U.jaccard(sets[i], sets[j]))
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50, 100])
    ap.add_argument("--lam", type=float, default=0.02, help="main sparsity strength (fixed, not tuned)")
    ap.add_argument("--sens-lams", type=float, nargs="*", default=None, help="sensitivity only")
    ap.add_argument("--auto-lam", action="store_true",
                    help="per fold, use the largest lambda in --lam-grid that keeps >= --min-open gates open "
                         "(decided from training rows only), so the top-k ranking is made of real gate values")
    ap.add_argument("--lam-grid", type=float, nargs="+", default=[0.005, 0.002, 0.001, 0.0005, 0.0002])
    ap.add_argument("--min-open", type=int, default=150)
    ap.add_argument("--tag", default="", help="suffix for output files")
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    K = len(classes)
    folds = C.outer_folds(y, a.seed)
    topn = max(a.ks)
    if a.sens_lams is None:
        a.sens_lams = [] if a.auto_lam else [0.005, 0.05]
    lams = [] if a.auto_lam else [a.lam] + list(a.sens_lams)
    rows, panels, chosen = [], {}, []
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        ranks = {"anova": U.rank_genes("anova", Xtr, ytr, topn), "l1": U.rank_genes("l1", Xtr, ytr, topn)}
        if a.auto_lam:
            grid = sorted(a.lam_grid, reverse=True)
            for lam in grid:                                   # largest lambda that still leaves enough gates open
                order, n_open = stg_rank(Xtr, ytr, K, lam, a.seed + f, topn)
                if n_open >= a.min_open:
                    break
            ranks["stg_auto"] = order
            chosen.append(lam)
            print(f"fold {f}: stg auto lambda={lam:g}, gates open: {n_open}, {(time.time() - t0) / 60:.1f} min", flush=True)
        for lam in lams:
            ranks[f"stg_lam{lam:g}"], n_open = stg_rank(Xtr, ytr, K, lam, a.seed + f, topn)
            note = "  <- fewer open gates than the largest panel; the tail is filled in ANOVA order" if n_open < topn else ""
            print(f"fold {f}: stg lam={lam:g}, gates open: {n_open}, {(time.time() - t0) / 60:.1f} min{note}", flush=True)
        for name, order in ranks.items():
            for k in a.ks:
                idx = np.asarray(order[:k])
                acc, f1, _ = U.score_panel("logreg_l1", Xtr, ytr, Xte, yte, idx, a.seed)
                rows.append(dict(fold=f, method=name, k=k, accuracy=acc, macro_f1=f1))
                panels.setdefault((name, k), []).append(set(idx.tolist()))
    df = pd.DataFrame(rows)
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    df.to_csv(f"{a.out}/learned_selector_per_fold{a.tag}.csv", index=False)
    main_stg = "stg_auto" if a.auto_lam else f"stg_lam{a.lam:g}"

    acc = df.pivot_table(index="method", columns="k", values="accuracy", aggfunc="mean").round(4)
    sd = df.pivot_table(index="method", columns="k", values="accuracy", aggfunc="std").round(4)
    f1 = df.pivot_table(index="method", columns="k", values="macro_f1", aggfunc="mean").round(4)
    print("\n=== accuracy (mean over 5 outer folds) ===")
    print(acc.to_string())
    print("\n=== accuracy sd over folds ===")
    print(sd.to_string())
    print("\n=== macro-F1 ===")
    print(f1.to_string())
    acc.to_csv(f"{a.out}/learned_selector_accuracy{a.tag}.csv")

    rep = pd.DataFrame([dict(method=n, k=k, fold_to_fold_jaccard=jaccard_mean(s))
                        for (n, k), s in panels.items()]).pivot(index="method", columns="k",
                                                              values="fold_to_fold_jaccard").round(3)
    print("\n=== panel reproducibility: mean pairwise Jaccard of panels across the 5 outer folds ===")
    print(rep.to_string())
    rep.to_csv(f"{a.out}/learned_selector_reproducibility{a.tag}.csv")

    ov = pd.DataFrame([dict(k=k, jaccard_stg_vs_l1=np.mean([U.jaccard(s, l) for s, l in
                       zip(panels[(main_stg, k)], panels[("l1", k)])])) for k in a.ks]).round(3)
    print(f"\n=== overlap of the main STG panel with the L1 panel (same fold), by k ===")
    print(ov.to_string(index=False))

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    sty = {"anova": ("#2a78d6", "ANOVA"), "l1": ("#eb6834", "L1"), main_stg: ("#059669", "stochastic gates")}
    for name, (col, lab) in sty.items():
        d = df[df.method == name].groupby("k").accuracy.agg(["mean", "std"]).reset_index()
        ax.errorbar(d.k, d["mean"], yerr=d["std"], color=col, marker="o", ms=4, capsize=2, label=lab)
    ax.set_xscale("log")
    ax.set_xticks(a.ks)
    ax.set_xticklabels(a.ks)
    ax.minorticks_off()
    ax.set_xlabel("genes in panel (log scale)")
    ax.set_ylabel("accuracy (mean ± sd over 5 folds)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{a.out}/figures/learned_selector{a.tag}.png", dpi=160)
    if chosen:
        print("lambda chosen per fold:", chosen)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
