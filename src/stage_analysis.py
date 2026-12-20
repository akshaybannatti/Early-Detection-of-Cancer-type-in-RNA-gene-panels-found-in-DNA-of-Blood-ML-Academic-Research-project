"""Early-stage analysis: do the gene panels still work on stage I tumors?

TCGA contains only tumors that were already diagnosed (every sample here is a primary tumor, with no
normal tissue), so this is NOT early prediction of who will get cancer. It is the closest honest
proxy: does cancer-type identification hold up on early, small tumors, and on tumors from a stage
the model never saw in training?

Part A (no retraining): take the saved out-of-fold predictions from uncertainty.py and report
accuracy, abstention and conformal-set behaviour by stage group (I, II, III, IV). Because the cancer
mix differs by stage, also compare early vs late WITHIN each cancer type that has enough of both.

Part B (retraining, strict test): train on every sample EXCEPT stage I, test on stage I. A control
removes the same number of RANDOM samples instead, so a drop can be blamed on "never saw early
tumors" and not just on "less training data". Selector and classifier are fit on training rows only.

    python src/stage_analysis.py --data-dir data/pancan --out results_pancan --n-jobs 5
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
from sklearn.metrics import f1_score

import common as C


def stage_group(s):
    if not isinstance(s, str):
        return "unknown"
    t = s.replace("Stage ", "").strip()
    if t.startswith("IV"):
        return "IV"
    if t.startswith("III"):
        return "III"
    if t.startswith("II"):
        return "II"
    if t.startswith("I") and t not in ("IS",):
        return "I"
    return "unknown"


def load_stage(data_dir, n_kept):
    """Stage group for each row of X, in the same row order that common.load_data() uses."""
    lab = pd.read_csv(f"{data_dir}/labels.csv")
    keep = lab["label"].astype(str).map(lab["label"].astype(str).value_counts()) >= C.MIN_CLASS
    lab = lab[keep.values].reset_index(drop=True)
    s = pd.read_csv(f"{data_dir}/samples.tsv", sep="\t").drop_duplicates("sample_id").set_index("sample_id")
    stg = s["ajcc_stage"].reindex(lab["sample_id"]).map(stage_group).values
    if len(stg) != n_kept:
        raise ValueError(f"row mismatch: {len(stg)} stages vs {n_kept} samples")
    return stg


def fit_eval(sel_kind, k, tr, te, X, y, seed, tag, rep):
    sel = C.make_selector(sel_kind, k).fit(X[tr], y[tr])
    m = C.make_classifier("logreg_l1", {"C": 1.0}, seed).fit(sel.transform(X[tr]), y[tr])
    p = m.predict(sel.transform(X[te]))
    return dict(selector=sel_kind, k=k, train=tag, rep=rep, n_train=len(tr), n_test=len(te),
                accuracy=float((p == y[te]).mean()), macro_f1=f1_score(y[te], p, average="macro", labels=np.unique(y[te]), zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=str(C.ROOT / "results"))
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--reps", type=int, default=3, help="random-removal control repeats")
    ap.add_argument("--min-per-group", type=int, default=30)
    a = ap.parse_args()

    X, y, genes, classes = C.load_data(a.data_dir)
    stg = load_stage(a.data_dir, len(y))
    print("stage groups:", dict(zip(*np.unique(stg, return_counts=True))))
    os.makedirs(f"{a.out}/figures", exist_ok=True)

    # ---------------- Part A: by stage, from saved out-of-fold predictions -----------------
    P = pd.read_csv(f"{a.out}/uncertainty_predictions.csv")
    P["stage"] = stg[P["sample"].values]
    P["abstain"] = ~P.kept_tau
    P = P[P.stage != "unknown"]
    order = ["I", "II", "III", "IV"]
    rows = []
    for (s, k, m), d in P.groupby(["selector", "k", "model"]):
        for g in order:
            e = d[d.stage == g]
            rows.append(dict(selector=s, k=k, model=m, stage=g, n=len(e), accuracy=e.correct.mean(),
                             abstain_rate=e.abstain.mean(), cond_set_size_05=e.size_c05.mean(),
                             cond_coverage_05=e.cov_c05.mean(),
                             error_rate_after_abstain=(1 - e.correct[~e.abstain]).mean()))
    byst = pd.DataFrame(rows).round(4)
    byst.to_csv(f"{a.out}/stage_by_group.csv", index=False)
    print("\n=== accuracy and uncertainty by stage (pooled out-of-fold, stage known) ===")
    print(byst[(byst.k == a.k) & (byst.model == "logreg_l1")].to_string(index=False))

    # early vs late within each cancer type (same model), so the cancer mix cannot explain the gap
    d = P[(P.selector == "l1") & (P.k == a.k) & (P.model == "logreg_l1")].copy()
    d["early"] = d.stage == "I"
    d["late"] = d.stage.isin(["III", "IV"])
    rows = []
    for c, g in d.groupby("true_name"):
        e, l = g[g.early], g[g.late]
        if len(e) >= a.min_per_group and len(l) >= a.min_per_group:
            rows.append(dict(cancer=c, n_early=len(e), acc_early=e.correct.mean(),
                             n_late=len(l), acc_late=l.correct.mean()))
    wc = pd.DataFrame(rows)
    if len(wc):
        wc["diff_early_minus_late"] = wc.acc_early - wc.acc_late
        wc = wc.round(4)
        wc.to_csv(f"{a.out}/stage_within_cancer.csv", index=False)
        print(f"\n=== stage I vs stage III/IV within cancer type (>= {a.min_per_group} each), L1 {a.k} genes ===")
        print(wc.to_string(index=False))
        w = wc.n_early + wc.n_late
        print(f"weighted mean difference (early - late): {np.average(wc.diff_early_minus_late, weights=w):+.4f}")

    # ---------------- Part B: train without stage I, test on stage I -----------------------
    ei = np.flatnonzero(stg == "I")
    rest = np.flatnonzero(stg != "I")
    rng = np.random.default_rng(a.seed)
    jobs = []
    for s in ("anova", "l1"):
        jobs.append((s, a.k, rest, ei, "no_stage_I", 0))
        for r in range(a.reps):          # control: drop the same number of random samples, test on them
            perm = rng.permutation(len(y))
            te = perm[: len(ei)]
            tr = perm[len(ei):]
            jobs.append((s, a.k, tr, te, "random_removal", r))
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(fit_eval)(s, k, tr, te, X, y, a.seed, tag, r) for s, k, tr, te, tag, r in jobs)
    df = pd.DataFrame(res)
    df.to_csv(f"{a.out}/stage_train_without_I_runs.csv", index=False)
    sm = (df.groupby(["selector", "k", "train"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4))
    sm.to_csv(f"{a.out}/stage_train_without_I.csv")
    print(f"\n=== train without stage I, test on stage I (n_test={len(ei)}); control = random removal ===")
    print(sm.to_string())
    cv = P[(P.k == a.k) & (P.model == "logreg_l1") & (P.stage == "I")].groupby("selector").correct.mean()
    print("\nfor reference, cross-validated accuracy on the same stage I samples (stage I WAS in training):")
    print(cv.round(4).to_string())

    # ---------------- figure ---------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    d = byst[(byst.k == a.k) & (byst.model == "logreg_l1")]
    x = np.arange(len(order))
    for j, (s, col) in enumerate((("anova", "#2a78d6"), ("l1", "#eb6834"))):
        v = [d[(d.selector == s) & (d.stage == g)].accuracy.iloc[0] for g in order]
        axes[0].bar(x + (j - 0.5) * 0.38, v, 0.38, color=col, label=s.upper() if s == "l1" else "ANOVA")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"stage {g}\n(n={int(d[d.stage == g].n.iloc[0])})" for g in order], fontsize=8)
    axes[0].set_ylim(max(0.5, d.accuracy.min() - 0.05), 1.0)
    axes[0].set_ylabel(f"accuracy, {a.k}-gene panel")
    axes[0].legend(frameon=False)
    axes[0].set_title("Accuracy by tumor stage", fontsize=10)
    t = df.groupby(["selector", "train"]).accuracy.mean().unstack()
    xs = np.arange(2)
    for j, (tag, col) in enumerate((("random_removal", "#9ca3af"), ("no_stage_I", "#059669"))):
        axes[1].bar(xs + (j - 0.5) * 0.38, [t.loc[s, tag] for s in ("anova", "l1")], 0.38, color=col,
                    label={"random_removal": "random samples held out", "no_stage_I": "stage I held out"}[tag])
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(["ANOVA", "L1"])
    axes[1].set_ylim(max(0.5, t.values.min() - 0.05), 1.0)
    axes[1].set_title("Train without stage I, test on stage I", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.out}/figures/stage_analysis.png", dpi=160)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
