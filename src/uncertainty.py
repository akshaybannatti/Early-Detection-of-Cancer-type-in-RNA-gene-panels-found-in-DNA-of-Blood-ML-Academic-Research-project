"""Uncertainty, calibration, conformal prediction sets and selective prediction (abstention).

Everything learned (selector, classifier, temperature, conformal thresholds, abstain threshold) is
fit on outer-TRAINING rows only; the outer test fold is used only to report results.

Per outer fold and per (selector, panel size):
  1. Inner 3-fold CV on the outer-training rows gives out-of-fold probabilities for every
     training row (selector + classifiers refit on each inner split).
  2. Temperature scaling is fit on those probabilities (one number T per model).
  3. Conformal calibration scores s = 1 - p_calibrated(true class) come from the same
     out-of-fold probabilities ("cross-conformal": no data is held out for calibration). The
     final model is trained on all outer-training rows, so the guarantee is approximate, and the
     reported test coverage is the honest check.
        marginal conformal:       one threshold for all classes (guarantees overall coverage)
        class-conditional (Mondrian): one threshold per class (guarantees coverage within each class)
     Prediction set = every class whose score is below the threshold. Size 1 = confident answer,
     size > 1 = ambiguous (abstain to a short list), size 0 = nothing plausible.
  4. Selective prediction: rank test samples by a confidence score (max probability, margin, or
     entropy) and draw risk-coverage curves; also an abstain threshold chosen on the inner
     out-of-fold data to reach --target-acc.

    python src/uncertainty.py --data-dir data/pancan --out results_pancan --n-jobs 5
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

import calibration as CAL
import common as C

ALPHAS = (0.05, 0.10)


def conf_scores(P):
    srt = np.sort(P, axis=1)
    maxp = srt[:, -1]
    margin = srt[:, -1] - srt[:, -2]
    ent = -(P * np.log(np.clip(P, 1e-12, 1))).sum(axis=1)
    return maxp, margin, -ent                      # higher = more confident


def conformal_q(scores, alpha):
    n = len(scores)
    if n == 0 or np.ceil((n + 1) * (1 - alpha)) > n:
        return np.inf                               # too few calibration points: keep every class
    return float(np.quantile(scores, np.ceil((n + 1) * (1 - alpha)) / n, method="higher"))


def run(fold, tr, te, sel_kind, k, models, X, y, seed, target):
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    K = len(np.unique(y))
    oof = {m: np.zeros((len(tr), K)) for m in models}
    for itr, iva in C.inner_folds(ytr, seed):
        sel = C.make_selector(sel_kind, k).fit(Xtr[itr], ytr[itr])        # selector fit once per split
        A, B = sel.transform(Xtr[itr]), sel.transform(Xtr[iva])
        for m in models:
            oof[m][iva] = C.make_classifier(m, CAL.FIXED[m], seed).fit(A, ytr[itr]).predict_proba(B)
    sel = C.make_selector(sel_kind, k).fit(Xtr, ytr)                       # final selector + models
    A, B = sel.transform(Xtr), sel.transform(Xte)

    summ, pts = [], []
    for m in models:
        P = C.make_classifier(m, CAL.FIXED[m], seed).fit(A, ytr).predict_proba(B)
        T = CAL.fit_temperature(oof[m], ytr)
        Pc, Oc = CAL.softmax_T(P, T), CAL.softmax_T(oof[m], T)
        s_cal = 1 - Oc[np.arange(len(ytr)), ytr]
        pred = Pc.argmax(1)
        correct = pred == yte
        maxp, margin, negent = conf_scores(Pc)
        d = dict(fold=fold, selector=sel_kind, k=k, model=m, sample=te, y_true=yte, y_pred=pred,
                 correct=correct, conf_raw=P.max(1), conf_max=maxp, conf_margin=margin, conf_negent=negent)
        for al in ALPHAS:
            tag = f"{int(al * 100):02d}"
            qm = conformal_q(s_cal, al)
            qc = np.array([conformal_q(s_cal[ytr == c], al) for c in range(K)])
            S_m = (1 - Pc) <= qm
            S_c = (1 - Pc) <= qc[None, :]
            d[f"cov_m{tag}"] = S_m[np.arange(len(yte)), yte]
            d[f"size_m{tag}"] = S_m.sum(1)
            d[f"cov_c{tag}"] = S_c[np.arange(len(yte)), yte]
            d[f"size_c{tag}"] = S_c.sum(1)
        # abstain threshold from inner out-of-fold calibrated confidence
        conf_in, ok_in = Oc.max(1), Oc.argmax(1) == ytr
        tau = 1.01
        for t in np.sort(np.unique(conf_in)):
            if ok_in[conf_in >= t].mean() >= target:
                tau = t
                break
        d["kept_tau"] = maxp >= tau
        pts.append(pd.DataFrame(d))
        n1, b1 = CAL.nll_brier(P, yte)
        n2, b2 = CAL.nll_brier(Pc, yte)
        summ.append(dict(fold=fold, selector=sel_kind, k=k, model=m, T=T, tau=tau,
                         nll_raw=n1, nll_cal=n2, brier_raw=b1, brier_cal=b2))
    return summ, pd.concat(pts)


def risk_coverage(correct, conf):
    o = np.argsort(-conf, kind="stable")
    c = correct[o]
    cov = np.arange(1, len(c) + 1) / len(c)
    risk = 1 - np.cumsum(c) / np.arange(1, len(c) + 1)
    return cov, risk


def acc_at_cov(correct, conf, cov_target):
    o = np.argsort(-conf, kind="stable")
    n = int(round(cov_target * len(o)))
    return correct[o][:n].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 50])
    ap.add_argument("--models", nargs="+", default=["logreg_l1", "random_forest"])
    ap.add_argument("--target-acc", type=float, default=0.99)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    folds = C.outer_folds(y, a.seed)
    jobs = [(i, tr, te, s, k) for i, (tr, te) in enumerate(folds) for s in ("anova", "l1") for k in a.ks]
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(run)(i, tr, te, s, k, a.models, X, y, a.seed, a.target_acc) for i, tr, te, s, k in jobs)
    summ = pd.DataFrame([r for rs, _ in res for r in rs])
    pts = pd.concat([p for _, p in res])
    pts["true_name"] = classes[pts.y_true.values]
    pts["pred_name"] = classes[pts.y_pred.values]
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    pts.to_csv(f"{a.out}/uncertainty_predictions.csv", index=False)
    summ.to_csv(f"{a.out}/uncertainty_per_fold.csv", index=False)
    G = ["selector", "k", "model"]

    # ---- 1. calibration -------------------------------------------------------------
    rows = []
    for key, d in pts.groupby(G):
        f = summ[(summ.selector == key[0]) & (summ.k == key[1]) & (summ.model == key[2])]
        c = d.correct.values
        rows.append(dict(zip(G, key), accuracy=c.mean(), ece_raw=CAL.ece(d.conf_raw.values, c),
                         ece_cal=CAL.ece(d.conf_max.values, c), nll_raw=f.nll_raw.mean(),
                         nll_cal=f.nll_cal.mean(), mean_T=f["T"].mean()))
    cal = pd.DataFrame(rows).round(4)
    cal.to_csv(f"{a.out}/uncertainty_calibration.csv", index=False)
    print("\n=== calibration (ECE: lower is better; T>1 means the raw model was overconfident) ===")
    print(cal.to_string(index=False))

    # ---- 2. selective prediction ----------------------------------------------------
    rows = []
    for key, d in pts.groupby(G):
        c = d.correct.values
        for score in ("conf_max", "conf_margin", "conf_negent"):
            cov, risk = risk_coverage(c, d[score].values)
            rows.append(dict(zip(G, key), score=score, aurc=risk.mean(),
                             acc_cov100=c.mean(), acc_cov95=acc_at_cov(c, d[score].values, 0.95),
                             acc_cov90=acc_at_cov(c, d[score].values, 0.90),
                             acc_cov80=acc_at_cov(c, d[score].values, 0.80)))
    sel = pd.DataFrame(rows).round(4)
    sel.to_csv(f"{a.out}/uncertainty_selective.csv", index=False)
    print("\n=== selective prediction: accuracy on the most-confident X% of samples ===")
    print(sel.to_string(index=False))

    rows = []
    for key, d in pts.groupby(G):
        c = d.correct.values
        kp = d.kept_tau.values
        rows.append(dict(zip(G, key), target=a.target_acc, coverage=kp.mean(),
                         acc_on_kept=c[kp].mean() if kp.any() else np.nan,
                         errors=int((~c).sum()), errors_kept=int((~c & kp).sum())))
    tau = pd.DataFrame(rows).round(4)
    tau.to_csv(f"{a.out}/uncertainty_threshold.csv", index=False)
    print(f"\n=== abstain threshold chosen on inner CV for {a.target_acc:.0%} accuracy, applied to test ===")
    print(tau.to_string(index=False))

    # ---- 3. conformal sets ----------------------------------------------------------
    rows, prow = [], []
    for key, d in pts.groupby(G):
        for al in ALPHAS:
            tag = f"{int(al * 100):02d}"
            for kind, nm in (("m", "marginal"), ("c", "class_conditional")):
                cov, size = d[f"cov_{kind}{tag}"].values, d[f"size_{kind}{tag}"].values
                pc = d.assign(cov=cov).groupby("true_name")["cov"].mean()
                rows.append(dict(zip(G, key), alpha=al, method=nm, target=1 - al, coverage=cov.mean(),
                                 worst_class_coverage=pc.min(), worst_class=pc.idxmin(),
                                 mean_set_size=size.mean(), singleton=(size == 1).mean(),
                                 empty=(size == 0).mean(), ambiguous=(size > 1).mean(),
                                 acc_on_singletons=d.correct.values[size == 1].mean()
                                 if (size == 1).any() else np.nan))
                for cname, g in d.assign(cov=cov, size=size).groupby("true_name"):
                    prow.append(dict(zip(G, key), alpha=al, method=nm, cls=cname, n=len(g),
                                     coverage=g["cov"].mean(), mean_set_size=g["size"].mean(),
                                     singleton=(g["size"] == 1).mean()))
    conf = pd.DataFrame(rows).round(4)
    conf.to_csv(f"{a.out}/uncertainty_conformal.csv", index=False)
    pcl = pd.DataFrame(prow).round(4)
    pcl.to_csv(f"{a.out}/uncertainty_conformal_per_class.csv", index=False)
    print("\n=== conformal prediction sets (coverage should be >= target; smaller sets are better) ===")
    print(conf.to_string(index=False))

    # ---- 4. which classes are uncertain ---------------------------------------------
    cfg = pts[(pts.selector == "l1") & (pts.k == max(a.ks)) & (pts.model == a.models[0])]
    ab = (cfg.assign(abst=~cfg.kept_tau).groupby("true_name")
          .agg(n=("abst", "size"), abstain_rate=("abst", "mean"), error_rate=("correct", lambda s: 1 - s.mean()))
          .sort_values("abstain_rate", ascending=False).round(3))
    ab.to_csv(f"{a.out}/uncertainty_abstain_by_class.csv")
    print(f"\n=== abstain / error rate by class (L1, {max(a.ks)} genes, {a.models[0]}), top 10 ===")
    print(ab.head(10).to_string())

    # ---- figures --------------------------------------------------------------------
    K = max(a.ks)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, sel_kind in zip(axes, ("l1", "anova")):
        for m, ls in zip(a.models, ("-", "--", ":")):
            d = pts[(pts.selector == sel_kind) & (pts.k == K) & (pts.model == m)]
            cov, risk = risk_coverage(d.correct.values, d.conf_max.values)
            ax.plot(cov, 100 * risk, ls, label=m, color="#eb6834" if sel_kind == "l1" else "#2a78d6")
        ax.set_title(f"{sel_kind.upper()} panel, {K} genes")
        ax.set_xlabel("coverage (fraction of samples answered)")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("error rate on answered samples (%)")
    fig.tight_layout()
    fig.savefig(f"{a.out}/figures/uncertainty_risk_coverage.png", dpi=160)
    plt.close(fig)

    al = ALPHAS[0]
    d = pcl[(pcl.selector == "l1") & (pcl.k == K) & (pcl.model == a.models[0]) & (pcl.alpha == al)]
    pv = d.pivot(index="cls", columns="method", values="coverage").sort_values("marginal")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(pv))
    ax.bar(x - 0.2, pv["marginal"], 0.4, color="#9ca3af", label="marginal (one threshold)")
    ax.bar(x + 0.2, pv["class_conditional"], 0.4, color="#eb6834", label="class-conditional")
    ax.axhline(1 - al, color="k", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(pv.index, rotation=90, fontsize=7)
    ax.set_ylim(max(0.5, pv.min().min() - 0.05), 1.01)
    ax.set_ylabel(f"coverage (target {1 - al:.0%})")
    ax.set_title(f"Per-class coverage of conformal sets, L1 {K} genes", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.out}/figures/uncertainty_conformal_per_class.png", dpi=160)
    plt.close(fig)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
