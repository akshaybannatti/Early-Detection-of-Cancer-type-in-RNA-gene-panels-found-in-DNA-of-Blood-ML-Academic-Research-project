"""Calibration and abstention, with every fitted step inside the training folds.

For each outer fold:
  1. Inner 3-fold CV on the outer-training set (selector + classifier refit on every inner split)
     gives out-of-fold probabilities for all outer-training samples.
  2. Temperature scaling is fit on those inner out-of-fold probabilities (one number, T).
  3. The abstain threshold is chosen on the same inner out-of-fold probabilities: the lowest
     confidence such that the kept samples reach --target-acc.
  4. Selector + classifier are refit on the whole outer-training set and score the outer test fold,
     which is only used to report results (raw vs calibrated, kept vs abstained).

    python src/calibration.py [--data-dir data/raw] [--n-jobs 4] [--target-acc 0.99]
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
from scipy.optimize import minimize_scalar

import common as C

FIXED = {"logreg_l1": {"C": 1.0}, "random_forest": {}}          # models with predict_proba
CONFIGS = [("anova", 10), ("l1", 5), ("l1", 20)]                 # (selector, panel size)


def softmax_T(P, T):
    Z = np.log(np.clip(P, 1e-6, 1.0)) / T
    Z -= Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def fit_temperature(P, y):
    def nll(logT):
        Q = softmax_T(P, np.exp(logT))
        return -np.log(np.clip(Q[np.arange(len(y)), y], 1e-12, 1)).mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-2, 3), method="bounded").x))


def nll_brier(P, y):
    n, K = P.shape
    nll = -np.log(np.clip(P[np.arange(n), y], 1e-12, 1)).mean()
    onehot = np.eye(K)[y]
    return nll, ((P - onehot) ** 2).sum(axis=1).mean()


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return sum(abs(correct[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


def proba(sel_kind, k, model, Xa, ya, Xb, seed):
    sel = C.make_selector(sel_kind, k).fit(Xa, ya)
    m = C.make_classifier(model, FIXED[model], seed).fit(sel.transform(Xa), ya)
    return m.predict_proba(sel.transform(Xb))


def run(fold, tr, te, sel_kind, k, model, X, y, seed, target):
    Xtr, ytr = X[tr], y[tr]
    oof = np.zeros((len(tr), len(np.unique(y))))
    for itr, iva in C.inner_folds(ytr, seed):
        oof[iva] = proba(sel_kind, k, model, Xtr[itr], ytr[itr], Xtr[iva], seed)
    T = fit_temperature(oof, ytr)
    oof_cal = softmax_T(oof, T)

    # abstain threshold from inner out-of-fold calibrated confidences
    conf_in = oof_cal.max(1)
    ok_in = oof_cal.argmax(1) == ytr
    tau = 1.01                                  # fallback: abstain on everything
    for t in np.sort(np.unique(conf_in)):
        if ok_in[conf_in >= t].mean() >= target:
            tau = t
            break

    P = proba(sel_kind, k, model, Xtr, ytr, X[te], seed)       # final model on all outer-train
    Pc = softmax_T(P, T)
    yte = y[te]
    pred = P.argmax(1)
    n1, b1 = nll_brier(P, yte)
    n2, b2 = nll_brier(Pc, yte)
    conf_raw, conf_cal = P.max(1), Pc.max(1)
    correct = pred == yte
    keep = conf_cal >= tau
    summ = dict(fold=fold, selector=sel_kind, k=k, model=model, T=T, tau=tau, accuracy=correct.mean(),
                nll_raw=n1, nll_cal=n2, brier_raw=b1, brier_cal=b2,
                kept=int(keep.sum()), n_test=len(te), errors=int((~correct).sum()),
                errors_kept=int((~correct & keep).sum()))
    pts = pd.DataFrame(dict(fold=fold, selector=sel_kind, k=k, model=model, sample=te, y_true=yte,
                            y_pred=pred, conf_raw=conf_raw, conf_cal=conf_cal, correct=correct,
                            kept=keep))
    return summ, pts


def reliability(ax, conf, correct, label, ls, color):
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, 9)
    xs, ys = [], []
    for b in range(10):
        m = idx == b
        if m.sum() >= 5:
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    ax.plot(xs, ys, ls, marker="o", ms=4, label=label, color=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--target-acc", type=float, default=0.99)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    folds = C.outer_folds(y, a.seed)
    jobs = [(i, tr, te, s, k, m) for i, (tr, te) in enumerate(folds) for s, k in CONFIGS for m in FIXED]
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(run)(i, tr, te, s, k, m, X, y, a.seed, a.target_acc) for i, tr, te, s, k, m in jobs)
    summ = pd.DataFrame([r[0] for r in res])
    pts = pd.concat([r[1] for r in res])
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    summ.to_csv(f"{a.out}/calibration_per_fold.csv", index=False)
    pts.to_csv(f"{a.out}/calibration_predictions.csv", index=False)

    rows = []
    for (s, k, m), d in pts.groupby(["selector", "k", "model"]):
        f = summ[(summ.selector == s) & (summ.k == k) & (summ.model == m)]
        c = d.correct.values
        rows.append(dict(selector=s, k=k, model=m, accuracy=c.mean(),
                         ece_raw=ece(d.conf_raw.values, c), ece_cal=ece(d.conf_cal.values, c),
                         nll_raw=f.nll_raw.mean(), nll_cal=f.nll_cal.mean(),
                         brier_raw=f.brier_raw.mean(), brier_cal=f.brier_cal.mean(),
                         mean_T=f["T"].mean(), coverage=d.kept.mean(),
                         acc_on_kept=c[d.kept.values].mean() if d.kept.any() else np.nan,
                         errors=int((~d.correct).sum()), errors_kept=int((~d.correct & d.kept).sum())))
    table = pd.DataFrame(rows).round(4)
    table.to_csv(f"{a.out}/calibration_summary.csv", index=False)
    print(table.to_string(index=False))

    # reliability diagrams (raw dashed, calibrated solid)
    fig, axes = plt.subplots(len(CONFIGS), len(FIXED), figsize=(7, 3 * len(CONFIGS)), squeeze=False)
    for r, (s, k) in enumerate(CONFIGS):
        for c_, m in enumerate(FIXED):
            d = pts[(pts.selector == s) & (pts.k == k) & (pts.model == m)]
            ax = axes[r][c_]
            ax.plot([0, 1], [0, 1], ":", color="gray")
            reliability(ax, d.conf_raw.values, d.correct.values, "raw", "--", "#d62728")
            reliability(ax, d.conf_cal.values, d.correct.values, "temperature-scaled", "-", "#1f77b4")
            ax.set_title(f"{s.upper()}, {k} genes, {m}", fontsize=9)
            ax.set_xlabel("confidence")
            ax.set_ylabel("accuracy")
            ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{a.out}/figures/reliability.png", dpi=160)
    plt.close(fig)

    # coverage vs accuracy: abstain on the least confident test samples first
    fig, axes = plt.subplots(1, len(CONFIGS), figsize=(11, 3.6), sharey=True)
    for ax, (s, k) in zip(axes, CONFIGS):
        for m, col in zip(FIXED, ("#1f77b4", "#2ca02c")):
            d = pts[(pts.selector == s) & (pts.k == k) & (pts.model == m)].sort_values(
                "conf_cal", ascending=False)
            cov = np.arange(1, len(d) + 1) / len(d)
            ax.plot(cov, np.cumsum(d.correct.values) / np.arange(1, len(d) + 1), label=m, color=col)
        ax.set_xlabel("coverage (fraction of samples answered)")
        ax.set_title(f"{s.upper()}, {k} genes", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy on answered samples")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.out}/figures/coverage_accuracy.png", dpi=160)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
