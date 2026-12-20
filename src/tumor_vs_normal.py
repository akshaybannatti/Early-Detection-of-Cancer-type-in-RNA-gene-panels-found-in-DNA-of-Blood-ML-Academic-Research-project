"""Tumor vs normal detection from minimal gene panels (TCGA primary tumor vs solid tissue normal, one pipeline).

Design choices (all learned steps use training rows only):
  * folds grouped by patient: a patient's tumor and matched normal always sit in the same fold
  * only cancer types with >= --min-normal normal patients are used; otherwise "this cancer type has no
    normals" would itself be a shortcut for "tumor"
  * panels by ANOVA and by L1 (ANOVA prefilter 1000 -> standardize -> L1 logistic -> top-k), classifier =
    standardized logistic regression with balanced class weights
  * metrics: AUROC (threshold-free), balanced accuracy at 0.5, sensitivity and specificity at 0.5
  * per-cancer AUROC, leave-one-cancer-type-out, stage-I tumors vs normals, permuted-label control
"""
import argparse, os, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.environ["PYTHONWARNINGS"] = "ignore"      # joblib workers inherit this
warnings.filterwarnings("ignore")

def rank_genes(X, y, kind, n_pre=1000):
    warnings.simplefilter("ignore")
    F, _ = f_classif(X, y)
    F = np.nan_to_num(F, nan=0.0)
    order = np.argsort(-F, kind="stable")
    if kind == "anova":
        return order
    pre = order[:n_pre]
    Z = StandardScaler().fit_transform(X[:, pre])
    m = LogisticRegression(penalty="l1", solver="liblinear", C=0.05, class_weight="balanced", random_state=0,
                           max_iter=2000).fit(Z, y)
    w = np.abs(m.coef_.ravel())
    return pre[np.argsort(-w, kind="stable")]          # zero weights keep ANOVA order

def fit_score(Xtr, ytr, Xte, kind, k):
    warnings.simplefilter("ignore")
    cols = rank_genes(Xtr, ytr, kind)[:k]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
    clf.fit(Xtr[:, cols], ytr)
    return clf.predict_proba(Xte[:, cols])[:, 1], cols

def metrics(y, s):
    pred = (s >= 0.5).astype(int)
    tp = ((pred == 1) & (y == 1)).sum(); tn = ((pred == 0) & (y == 0)).sum()
    return dict(auroc=roc_auc_score(y, s), bal_acc=balanced_accuracy_score(y, pred),
                sens=tp / max((y == 1).sum(), 1), spec=tn / max((y == 0).sum(), 1))

def one_fold(f, tr, te, X, y, kinds, ks):
    out, scores = [], {}
    for kind in kinds:
        for k in ks:
            s, cols = fit_score(X[tr], y[tr], X[te], kind, k)
            scores[(kind, k)] = s
            out.append(dict(fold=f, selector=kind, k=k, n_test=len(te), **metrics(y[te], s)))
    return out, scores, te

def cv(X, y, groups, kinds, ks, seed, n_jobs, folds=5):
    skf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    res = Parallel(n_jobs=n_jobs)(delayed(one_fold)(f, tr, te, X, y, kinds, ks)
                                  for f, (tr, te) in enumerate(skf.split(X, y, groups)))
    rows = [r for o, _, _ in res for r in o]
    oof = {(kd, k): np.zeros(len(y)) for kd in kinds for k in ks}
    for _, sc, te in res:
        for key, s in sc.items():
            oof[key][te] = s
    return pd.DataFrame(rows), oof

def stage_is_I(s):
    return isinstance(s, str) and bool(pd.Series([s]).str.match(r"^Stage I[ABCS]?$").iloc[0])
def stage_late(s):
    return isinstance(s, str) and bool(pd.Series([s]).str.match(r"^Stage (II|III|IV)").iloc[0])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="data/toil_prepared")
    ap.add_argument("--samples", default="data/pancan/samples.tsv")
    ap.add_argument("--out", default="results_pancan")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 5, 10, 20, 50, 100, 200])
    ap.add_argument("--min-normal", type=int, default=10)
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(f"{a.out}/figures", exist_ok=True)

    X = np.load(f"{a.prep}/X.npy"); meta = pd.read_csv(f"{a.prep}/meta.csv")
    nn = meta[meta.y == 0].groupby("cancer").patient_id.nunique()
    keep_c = nn[nn >= a.min_normal].index
    m = meta.cancer.isin(keep_c).values
    X, meta = X[m], meta[m].reset_index(drop=True)
    y, groups = meta.y.values, meta.patient_id.values
    print(f"cancer types kept (>= {a.min_normal} normal patients): {len(keep_c)}")
    print(f"samples: {len(y)}  tumors: {(y==1).sum()}  normals: {(y==0).sum()}  genes: {X.shape[1]}")
    print(f"patients with both tumor and normal: "
          f"{len(set(meta[meta.y==1].patient_id) & set(meta[meta.y==0].patient_id))}")
    print(f"majority-class accuracy (always 'tumor'): {(y==1).mean():.3f}   <- why we report AUROC / balanced accuracy")

    kinds = ["anova", "l1"]
    # 1) pooled grouped CV
    df, oof = cv(X, y, groups, kinds, a.ks, a.seed, a.n_jobs)
    df.to_csv(f"{a.out}/tvn_per_fold.csv", index=False)
    summ = df.groupby(["selector", "k"])[["auroc", "bal_acc", "sens", "spec"]].agg(["mean", "std"]).round(4)
    summ.to_csv(f"{a.out}/tvn_summary.csv")
    print("\n=== pooled tumor-vs-normal, 5 grouped folds (mean) ===")
    print(df.groupby(["selector", "k"])[["auroc", "bal_acc", "sens", "spec"]].mean().round(4).to_string())
    print("\n=== sd over folds ===")
    print(df.groupby(["selector", "k"])[["auroc", "bal_acc"]].std().round(4).to_string())
    print(f"({(time.time()-t0)/60:.1f} min)", flush=True)

    # 2) per-cancer AUROC from the pooled out-of-fold scores
    rows = []
    for c in keep_c:
        mc = (meta.cancer == c).values
        r = dict(cancer=c, n_tumor=int((y[mc] == 1).sum()), n_normal=int((y[mc] == 0).sum()))
        for (kd, k), s in oof.items():
            r[f"auroc_{kd}_{k}"] = roc_auc_score(y[mc], s[mc])
        rows.append(r)
    pc = pd.DataFrame(rows).sort_values("n_normal", ascending=False)
    pc.to_csv(f"{a.out}/tvn_per_cancer.csv", index=False)
    kk = 50 if 50 in a.ks else a.ks[-1]
    print(f"\n=== per-cancer AUROC (pooled model, out-of-fold), k={kk} ===")
    print(pc[["cancer", "n_tumor", "n_normal", f"auroc_anova_{kk}", f"auroc_l1_{kk}"]].round(4).to_string(index=False))

    # 3) stage I tumors vs normals
    try:
        st = pd.read_csv(a.samples, sep="\t")
        pid = st["patient_id"] if "patient_id" in st else st["sample_id"].str[:12]
        smap = dict(zip(pid, st["ajcc_stage"]))
        stg = meta.patient_id.map(smap)
        is1 = stg.map(stage_is_I).values; late = stg.map(stage_late).values
        rows = []
        for (kd, k), s in oof.items():
            for name, tm in [("stage_I", is1), ("stage_II_to_IV", late)]:
                mk = ((y == 0) | ((y == 1) & tm))
                rows.append(dict(selector=kd, k=k, tumor_group=name, n_tumor=int(((y == 1) & tm).sum()),
                                 n_normal=int((y == 0).sum()), auroc=roc_auc_score(y[mk], s[mk]),
                                 sens_at_0p5=float((s[(y == 1) & tm] >= 0.5).mean())))
        sd = pd.DataFrame(rows); sd.to_csv(f"{a.out}/tvn_stage.csv", index=False)
        print("\n=== normals vs stage I tumors / vs stage II-IV tumors (pooled out-of-fold) ===")
        print(sd[sd.k.isin([5, 10, 20, 50])].round(4).to_string(index=False))
        print("(all panel sizes are in tvn_stage.csv)")
    except Exception as e:
        print("stage step skipped:", e)

    # 4) leave-one-cancer-type-out (does the tumor signal transfer to an unseen organ?)
    def lcto(c, kind):
        te = (meta.cancer == c).values; tr = ~te
        s, _ = fit_score(X[tr], y[tr], X[te], kind, kk)
        return dict(cancer=c, selector=kind, k=kk, n_tumor=int((y[te]==1).sum()), n_normal=int((y[te]==0).sum()),
                    **metrics(y[te], s))
    lc = pd.DataFrame(Parallel(n_jobs=a.n_jobs)(delayed(lcto)(c, kd) for c in keep_c for kd in kinds))
    lc.to_csv(f"{a.out}/tvn_leave_cancer_out.csv", index=False)
    print(f"\n=== leave-one-cancer-type-out, k={kk} ===")
    print(lc.pivot(index="cancer", columns="selector", values="auroc").round(4).to_string())
    print("mean AUROC:", lc.groupby("selector").auroc.mean().round(4).to_dict())

    # 5) permuted-label control (should be ~0.5)
    rng = np.random.RandomState(a.seed)
    yp = rng.permutation(y)
    dfp, _ = cv(X, yp, groups, ["l1"], [kk], a.seed, a.n_jobs)
    print(f"\n=== permuted-label control (l1, k={kk}) ===  AUROC {dfp.auroc.mean():.3f}  "
          f"balanced acc {dfp.bal_acc.mean():.3f}   (chance = 0.5)")
    dfp.to_csv(f"{a.out}/tvn_permuted_control.csv", index=False)

    # panel-size curve
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        g_ = df.groupby(["selector", "k"])[["auroc", "bal_acc"]].agg(["mean", "std"]).reset_index()
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for j, (met, lab_) in enumerate([("auroc", "AUROC"), ("bal_acc", "Balanced accuracy")]):
            for kd, col, nm in [("anova", "#3b75af", "ANOVA panel"), ("l1", "#ef8636", "L1 panel")]:
                d = g_[g_.selector == kd]
                ax[j].errorbar(d.k, d[(met, "mean")], yerr=d[(met, "std")], marker="o", color=col, label=nm, capsize=3)
            ax[j].set_xscale("log"); ax[j].set_xlabel("genes in panel (k)"); ax[j].set_ylabel(lab_)
            ax[j].set_xticks(sorted(df.k.unique())); ax[j].set_xticklabels(sorted(df.k.unique()))
            ax[j].grid(color="0.9"); ax[j].set_axisbelow(True)
        ax[0].legend(loc="lower right")
        fig.suptitle("Tumor vs normal: accuracy against panel size (mean and sd over 5 patient-grouped folds)", fontsize=10)
        plt.tight_layout(); plt.savefig(f"{a.out}/figures/tvn_panel_size.png", dpi=150); plt.close(fig)
    except Exception as e:
        print("panel-size figure skipped:", e)

    # figure: sorted horizontal dot plot, zoomed axis, legend in empty space
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        p_ = pc.set_index("cancer")
        l_ = lc.pivot(index="cancer", columns="selector", values="auroc")
        order = p_[f"auroc_l1_{kk}"].sort_values().index          # worst at the bottom
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True)
        panels = [(axes[0], p_[f"auroc_anova_{kk}"], p_[f"auroc_l1_{kk}"],
                   f"Tumor vs normal inside each cancer type\n(pooled model, out-of-fold, k={kk})"),
                  (axes[1], l_["anova"], l_["l1"],
                   f"Leave-one-cancer-type-out\n(trained without that cancer, k={kk})")]
        ypos = np.arange(len(order))
        for ax, an, l1, title in panels:
            an, l1 = an.loc[order].values, l1.loc[order].values
            ax.hlines(ypos, np.minimum(an, l1), np.maximum(an, l1), color="0.75", lw=2, zorder=1)
            ax.scatter(an, ypos + 0.14, s=55, color="#3b75af", label="ANOVA panel", zorder=3)
            ax.scatter(l1, ypos - 0.14, s=55, color="#ef8636", label="L1 panel", zorder=3)
            ax.set_xlim(0.88, 1.004); ax.set_title(title, fontsize=11)
            ax.set_xlabel("AUROC (axis starts at 0.88)"); ax.grid(axis="x", color="0.9"); ax.set_axisbelow(True)
        axes[0].set_yticks(ypos); axes[0].set_yticklabels(order)
        axes[0].legend(loc="lower left", frameon=True)
        plt.tight_layout(); plt.savefig(f"{a.out}/figures/tumor_vs_normal.png", dpi=150)
    except Exception as e:
        print("figure skipped:", e)
    print(f"\ndone in {(time.time()-t0)/60:.1f} min -> {a.out}")

if __name__ == "__main__":
    main()
