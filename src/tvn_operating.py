"""Detection-style evaluation of the tumor-vs-normal panels.

1) Operating points: threshold chosen from TRAINING data only (inner 3-fold out-of-fold scores of the training
   normals) so that a target fraction of normals is called normal (95% or 99% specificity). The threshold is then
   applied untouched to the outer test fold. Also reported at the fixed 0.5 threshold.
2) Healthy donors: the same models (trained on TCGA tumor vs TCGA adjacent normal only) score GTEx healthy normal
   tissue of the matching organs. We report the fraction of GTEx samples called normal at each threshold, next to
   the fraction of TCGA adjacent normals of the same organs called normal, and tumor-vs-GTEx AUROC per organ.
   Caveat: GTEx differs from TCGA in lab, tissue handling and post-mortem time, so a gap can be batch, not biology.
"""
import argparse, os, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
import tumor_vs_normal as T

KEYS = [("breast", "breast"), ("kidney", "kidney"), ("lung", "lung"), ("thyroid", "thyroid"),
        ("prostate", "prostate"), ("liver", "liver"), ("colon", "colon"), ("stomach", "stomach"),
        ("uterine", "uterus"), ("bladder", "bladder"), ("esophageal", "esophagus")]

def organ_of_cancer(name):
    n = str(name).lower()
    for key, organ in KEYS:
        if key in n:
            return organ
    return None

def inner_thresholds(Xtr, ytr, gtr, kind, k, targets, seed):
    skf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    oof = np.zeros(len(ytr))
    for a, b in skf.split(Xtr, ytr, gtr):
        s, _ = T.fit_score(Xtr[a], ytr[a], Xtr[b], kind, k)
        oof[b] = s
    nor = oof[ytr == 0]
    return {t: float(np.quantile(nor, t)) for t in targets}

def fold_job(f, tr, te, X, y, groups, G, organ_t, organ_g, is1, kinds, ks, targets, seed):
    rows, grows = [], []
    for kind in kinds:
        for k in ks:
            th = inner_thresholds(X[tr], y[tr], groups[tr], kind, k, targets, seed + f)
            ops = {"fixed0.5": 0.5}
            ops.update({f"spec{int(round(t*100))}": v for t, v in th.items()})
            stack = X[te] if G is None else np.vstack([X[te], G])
            s_all, _ = T.fit_score(X[tr], y[tr], stack, kind, k)
            s, sg = s_all[: len(te)], s_all[len(te):]
            yt, ot, st1 = y[te], organ_t[te], is1[te]
            for op, thr in ops.items():
                call_t = s >= thr
                rows.append(dict(fold=f, selector=kind, k=k, op=op, threshold=thr,
                                 sens=call_t[yt == 1].mean(), spec=(~call_t[yt == 0]).mean(),
                                 sens_stageI=call_t[(yt == 1) & st1].mean() if ((yt == 1) & st1).any() else np.nan))
                if G is not None:
                    for o in sorted(set(organ_g)):
                        mg = organ_g == o
                        mn = (yt == 0) & (ot == o)
                        grows.append(dict(fold=f, selector=kind, k=k, op=op, organ=o,
                                          n_gtex=int(mg.sum()), gtex_called_normal=int((sg[mg] < thr).sum()),
                                          n_tcga_normal=int(mn.sum()), tcga_called_normal=int((s[mn] < thr).sum())))
            if G is not None:
                for o in sorted(set(organ_g)):
                    mt = (yt == 1) & (ot == o)
                    mg = organ_g == o
                    if mt.any() and mg.any():
                        auc = roc_auc_score(np.r_[np.ones(mt.sum()), np.zeros(mg.sum())], np.r_[s[mt], sg[mg]])
                        grows.append(dict(fold=f, selector=kind, k=k, op="auroc_tumor_vs_gtex", organ=o,
                                          n_gtex=int(mg.sum()), n_tumor=int(mt.sum()), auroc=auc))
    return rows, grows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="data/toil_prepared")
    ap.add_argument("--gtex", default="data/toil_gtex")
    ap.add_argument("--samples", default="data/pancan/samples.tsv")
    ap.add_argument("--out", default="results_pancan")
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 50])
    ap.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99])
    ap.add_argument("--min-normal", type=int, default=10)
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(f"{a.out}/figures", exist_ok=True)

    X = np.load(f"{a.prep}/X.npy"); meta = pd.read_csv(f"{a.prep}/meta.csv")
    nn = meta[meta.y == 0].groupby("cancer").patient_id.nunique()
    m = meta.cancer.isin(nn[nn >= a.min_normal].index).values
    X, meta = X[m], meta[m].reset_index(drop=True)
    y, groups = meta.y.values, meta.patient_id.values
    organ_t = np.array([organ_of_cancer(c) for c in meta.cancer], dtype=object)
    G, organ_g = None, None
    if os.path.exists(f"{a.gtex}/X.npy"):
        G = np.load(f"{a.gtex}/X.npy"); gm = pd.read_csv(f"{a.gtex}/meta.csv")
        organ_g = gm.organ.values.astype(object)
        print(f"GTEx healthy samples: {len(G)}  by organ: {gm.organ.value_counts().to_dict()}")
    else:
        print("no GTEx file found: running operating points only")
    try:
        st = pd.read_csv(a.samples, sep="\t")
        pid = st["patient_id"] if "patient_id" in st else st["sample_id"].str[:12]
        stg = meta.patient_id.map(dict(zip(pid, st["ajcc_stage"])))
        is1 = stg.map(T.stage_is_I).values.astype(bool)
    except Exception:
        is1 = np.zeros(len(y), dtype=bool)

    kinds = ["anova", "l1"]
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=a.seed)   # same folds as tumor_vs_normal.py
    res = Parallel(n_jobs=a.n_jobs)(delayed(fold_job)(f, tr, te, X, y, groups, G, organ_t, organ_g, is1,
                                                      kinds, a.ks, a.targets, a.seed)
                                    for f, (tr, te) in enumerate(skf.split(X, y, groups)))
    op = pd.DataFrame([r for rr, _ in res for r in rr])
    op.to_csv(f"{a.out}/tvn_operating_per_fold.csv", index=False)
    summ = op.groupby(["selector", "k", "op"])[["threshold", "sens", "spec", "sens_stageI"]].mean().round(4)
    summ.to_csv(f"{a.out}/tvn_operating.csv")
    print("\n=== operating points (threshold from training data only; mean over 5 test folds) ===")
    print(summ.to_string())

    if G is not None:
        gr = pd.DataFrame([r for _, g_ in res for r in g_])
        gr.to_csv(f"{a.out}/tvn_gtex_per_fold.csv", index=False)
        cnt = gr[gr.op != "auroc_tumor_vs_gtex"].groupby(["selector", "k", "op", "organ"])[
            ["n_gtex", "gtex_called_normal", "n_tcga_normal", "tcga_called_normal"]].sum().reset_index()
        cnt["gtex_specificity"] = cnt.gtex_called_normal / cnt.n_gtex.replace(0, np.nan)
        cnt["tcga_normal_specificity"] = cnt.tcga_called_normal / cnt.n_tcga_normal.replace(0, np.nan)
        # n_gtex was added once per fold: each GTEx sample is scored by all 5 fold models
        cnt.to_csv(f"{a.out}/tvn_gtex_by_organ.csv", index=False)
        tot = cnt.groupby(["selector", "k", "op"])[["n_gtex", "gtex_called_normal", "n_tcga_normal",
                                                    "tcga_called_normal"]].sum()
        tot["gtex_specificity"] = (tot.gtex_called_normal / tot.n_gtex).round(4)
        tot["tcga_normal_specificity"] = (tot.tcga_called_normal / tot.n_tcga_normal).round(4)
        tot[["gtex_specificity", "tcga_normal_specificity"]].to_csv(f"{a.out}/tvn_gtex_overall.csv")
        print("\n=== healthy donors (GTEx) vs TCGA adjacent normals: fraction called normal ===")
        print(tot[["gtex_specificity", "tcga_normal_specificity"]].to_string())
        kk = 50 if 50 in a.ks else a.ks[-1]
        sh = cnt[(cnt.selector == "l1") & (cnt.k == kk) & (cnt.op == "spec95")]
        print(f"\n=== per organ, L1 k={kk}, 95%-specificity threshold ===")
        print(sh[["organ", "gtex_specificity", "tcga_normal_specificity"]].round(3).to_string(index=False))
        au = gr[gr.op == "auroc_tumor_vs_gtex"].groupby(["selector", "k", "organ"]).auroc.mean().round(4)
        au.to_csv(f"{a.out}/tvn_tumor_vs_gtex_auroc.csv")
        print(f"\n=== TCGA tumors vs GTEx healthy, AUROC per organ (k={kk}) ===")
        print(au.xs(kk, level="k").unstack(0).to_string())

    # ROC figure from the pooled out-of-fold scores + operating points
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        _, oof = T.cv(X, y, groups, kinds, [5, 10, 20, 50], a.seed, a.n_jobs)
        ncol = 2 if G is not None else 1
        fig, ax = plt.subplots(1, ncol, figsize=(6.2 * ncol, 5.2)); ax = np.atleast_1d(ax)
        styles = [("l1", 5, "#f7c28f"), ("l1", 10, "#f4a45a"), ("l1", 20, "#ef8636"), ("l1", 50, "#b85c12"),
                  ("anova", 50, "#3b75af")]
        for kd, k, c in styles:
            fpr, tpr, _ = roc_curve(y, oof[(kd, k)])
            ax[0].plot(fpr, tpr, color=c, lw=1.8, label=f"{'L1' if kd=='l1' else 'ANOVA'} k={k}")
        for kd, mk, c in [("l1", "o", "#b85c12"), ("anova", "s", "#3b75af")]:
            for o_ in ["spec95", "spec99"]:
                r = summ.loc[(kd, 50, o_)]
                ax[0].scatter(1 - r["spec"], r["sens"], marker=mk, color=c, s=60, edgecolor="k", zorder=5)
        ax[0].set_xlim(0, 0.2); ax[0].set_ylim(0.7, 1.005)
        ax[0].set_xlabel("false-positive rate (1 - specificity)"); ax[0].set_ylabel("sensitivity (true-positive rate)")
        ax[0].set_title("ROC, pooled out-of-fold (zoomed)\nmarkers: 95% / 99% specificity thresholds, k=50")
        from matplotlib.lines import Line2D
        h, l = ax[0].get_legend_handles_labels()
        h += [Line2D([], [], marker="o", ls="", color="#b85c12", markeredgecolor="k", label="L1 at 95% / 99% spec."),
              Line2D([], [], marker="s", ls="", color="#3b75af", markeredgecolor="k", label="ANOVA at 95% / 99% spec.")]
        ax[0].legend(handles=h, loc="lower right", fontsize=8.5); ax[0].grid(color="0.9")
        if G is not None:
            d = cnt[(cnt.selector == "l1") & (cnt.k == kk) & (cnt.op == "spec95")].sort_values("tcga_normal_specificity")
            yy = np.arange(len(d))
            ax[1].hlines(yy, d.gtex_specificity, d.tcga_normal_specificity, color="0.75", lw=2)
            ax[1].scatter(d.tcga_normal_specificity, yy + 0.14, color="#3b75af", s=55, label="TCGA adjacent normal", zorder=3)
            ax[1].scatter(d.gtex_specificity, yy - 0.14, color="#ef8636", s=55, label="GTEx healthy donor", zorder=3)
            ax[1].set_yticks(yy)
            ax[1].set_yticklabels([f"{o} (n={int(round(n / 5))}{', too few' if n / 5 < 30 else ''})"
                                   for o, n in zip(d.organ, d.n_gtex)]); ax[1].axvline(0.95, color="k", ls=":", lw=1)
            ax[1].set_xlabel("fraction called normal (threshold set for 95% on TCGA training normals)")
            ax[1].set_title(f"Healthy donors vs adjacent normals (L1 k={kk})"); ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
            ax[1].grid(axis="x", color="0.9")
        plt.tight_layout(); plt.savefig(f"{a.out}/figures/tvn_operating_gtex.png", dpi=150)
    except Exception as e:
        print("figure skipped:", e)
    print(f"\ndone in {(time.time()-t0)/60:.1f} min -> {a.out}")

if __name__ == "__main__":
    main()
