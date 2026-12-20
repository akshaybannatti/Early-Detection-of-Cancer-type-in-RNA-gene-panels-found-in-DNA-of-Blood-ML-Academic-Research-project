"""External validation of tissue-of-origin panels on healthy GTEx tissue.

A cancer-type classifier is trained on TCGA primary tumors only (5-fold CV; panels chosen on training rows).
Each fold model then scores (a) its held-out TCGA tumors and (b) every GTEx healthy sample of the matching organs.
A prediction is "organ-correct" when the predicted cancer type belongs to the sample's organ
(e.g. GTEx lung -> LUAD or LUSC; READ counts as colon).

GTEx is a different cohort (different lab, post-mortem tissue, healthy donors), so organ accuracy there is a test of
whether the panel captures tissue identity that survives a change of cohort, not of cancer detection.
Caveat: tumors can lose tissue identity, so lower organ accuracy on GTEx is not automatically a failure of the panel.
"""
import argparse, os, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import multi_utils as M
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def job(f, tr, te, X, y, classes, class_organ, G, kind, k):
    clf, cols = M.fit_panel_model(X[tr], y[tr], kind, k)
    cls = clf.classes_
    pt = cls[clf.predict_proba(X[te][:, cols]).argmax(1)]
    pg = cls[clf.predict_proba(G[:, cols]).argmax(1)]
    return f, kind, k, te, pt, pg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="data/toil_prepared")
    ap.add_argument("--gtex", default="data/toil_gtex")
    ap.add_argument("--out", default="results_pancan")
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100])
    ap.add_argument("--selectors", nargs="+", default=["anova", "l1"])
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-gtex", type=int, default=30, help="organs with fewer GTEx samples are not averaged")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    t0 = time.time()

    X, meta, genes = M.load_tumors(a.prep)
    G = np.load(os.path.join(a.gtex, "X.npy")).astype(np.float32)
    gm = pd.read_csv(os.path.join(a.gtex, "meta.csv"))
    assert G.shape[1] == X.shape[1], "GTEx and TCGA gene columns differ"
    cancers = meta["cancer"].values
    class_organ = {c: M.organ_of_cancer(c) for c in sorted(set(cancers))}
    organ_t = np.array([class_organ[c] for c in cancers], dtype=object)
    organ_g = gm["organ"].values
    fl = M.folds(cancers, 5, a.seed)
    print(f"TCGA tumors: {len(X)} in {len(class_organ)} cancer types; GTEx: {len(G)} samples; "
          f"organs with a TCGA match: {sorted(o for o in set(organ_g) if o in set(class_organ.values()))}")

    jobs = [(f, tr, te, k, kind) for f, (tr, te) in enumerate(fl) for kind in a.selectors for k in a.ks]
    res = Parallel(n_jobs=a.n_jobs)(delayed(job)(f, tr, te, X, cancers, None, class_organ, G, kind, k)
                                    for f, tr, te, k, kind in jobs)

    rows, conf = [], []
    for kind in a.selectors:
        for k in a.ks:
            parts = [r for r in res if r[1] == kind and r[2] == k]
            # held-out TCGA tumors: each tumor predicted exactly once
            pt_all = np.empty(len(X), dtype=object)
            for f, _, _, te, pt, pg in parts:
                pt_all[te] = pt
            type_acc = float((pt_all == cancers).mean())
            organ_acc_t = np.array([class_organ.get(p) == o for p, o in zip(pt_all, organ_t)])
            for o in sorted(set(organ_g)):
                mt = organ_t == o
                mg = organ_g == o
                if not mt.any():
                    continue
                # GTEx: every fold model predicts all samples -> mean over folds (and keep per-fold spread)
                fa = [np.mean([class_organ.get(p) == o for p in pg[mg]]) for _, _, _, _, _, pg in parts]
                rows.append(dict(selector=kind, k=k, organ=o, n_gtex=int(mg.sum()), n_tcga=int(mt.sum()),
                                 gtex_organ_acc=float(np.mean(fa)), gtex_organ_acc_sd=float(np.std(fa)),
                                 tcga_organ_acc=float(organ_acc_t[mt].mean()), tcga_type_acc_all=type_acc))
            # predicted cancer type distribution for GTEx organs (fold-averaged counts)
            for o in sorted(set(organ_g)):
                mg = organ_g == o
                cnt = {}
                for _, _, _, _, _, pg in parts:
                    for p in pg[mg]:
                        cnt[p] = cnt.get(p, 0) + 1
                tot = sum(cnt.values())
                for p, c in sorted(cnt.items(), key=lambda kv: -kv[1])[:5]:
                    conf.append(dict(selector=kind, k=k, organ=o, predicted_cancer=p, fraction=c / tot))
    # per GTEx sub-site (e.g. "Esophagus - Mucosa" vs "Esophagus - Muscularis"): fraction organ-correct, mean over folds
    site_rows = []
    for kind in a.selectors:
        for k in a.ks:
            parts = [r for r in res if r[1] == kind and r[2] == k]
            corr = np.mean([[class_organ.get(p) == o for p, o in zip(pg, organ_g)] for _, _, _, _, _, pg in parts], axis=0)
            tmp = pd.DataFrame(dict(site=(gm["detail"] if "detail" in gm else gm["site"]).values, organ=organ_g, correct=corr))
            for (o, st), d in tmp.groupby(["organ", "site"]):
                site_rows.append(dict(selector=kind, k=k, organ=o, site=st, n=len(d), organ_acc=float(d.correct.mean())))
    pd.DataFrame(site_rows).to_csv(os.path.join(a.out, "gtex_organ_by_site.csv"), index=False)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "gtex_organ_validation.csv"), index=False)
    pd.DataFrame(conf).to_csv(os.path.join(a.out, "gtex_organ_predicted_types.csv"), index=False)

    # overall (sample-weighted and organ-weighted) over organs with n_gtex >= 30
    summ = []
    for (kind, k), d in df.groupby(["selector", "k"]):
        big = d[d.n_gtex >= a.min_gtex]
        if big.empty:
            continue
        summ.append(dict(selector=kind, k=k, tcga_type_acc=d.tcga_type_acc_all.iloc[0],
                         gtex_sample_weighted=np.average(big.gtex_organ_acc, weights=big.n_gtex),
                         gtex_organ_mean=big.gtex_organ_acc.mean(),
                         tcga_organ_mean=big.tcga_organ_acc.mean(), n_organs=len(big)))
    sm = pd.DataFrame(summ)
    sm.to_csv(os.path.join(a.out, "gtex_organ_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\nSummary (organs with enough GTEx samples):\n", sm.round(4).to_string(index=False))
    kk = 50 if 50 in a.ks else a.ks[len(a.ks) // 2]
    print(f"\nPer organ, k={kk} (GTEx organ accuracy vs held-out TCGA tumors of the same organ):")
    print(df[df.k == kk].round(4).to_string(index=False))

    # figure: per-organ dumbbell for L1 and ANOVA at kk
    sub = df[df.k == kk]
    order = sorted(set(sub.organ), key=lambda o: sub[(sub.organ == o)].gtex_organ_acc.mean())
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    colors = {"anova": "C0", "l1": "C1"}
    for i, o in enumerate(order):
        d = sub[sub.organ == o]
        vals = list(d.gtex_organ_acc) + list(d.tcga_organ_acc)
        ax.plot([min(vals), max(vals)], [i, i], color="0.85", zorder=1)
    for kind, mk in zip(a.selectors, ["o", "s"]):
        d = sub[sub.selector == kind].set_index("organ").reindex(order)
        c = colors.get(kind, "C2")
        ax.scatter(d.gtex_organ_acc, range(len(order)), marker=mk, s=45, color=c, zorder=3,
                   facecolors=c if mk == "o" else "none", label=f"{kind.upper()} panel: GTEx healthy")
        ax.scatter(d.tcga_organ_acc, range(len(order)), marker="|", s=130, color=c, zorder=2,
                   label=f"{kind.upper()} panel: TCGA held-out tumors")
    d0 = sub[sub.selector == a.selectors[0]].set_index("organ").reindex(order)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{o} (n={int(d0.loc[o, 'n_gtex'])}{', too few' if d0.loc[o, 'n_gtex'] < a.min_gtex else ''})" for o in order])
    ax.set_xlabel("Fraction predicted as a cancer type of the correct organ")
    ax.set_title(f"Tissue-of-origin panels (k={kk}):\nhealthy GTEx tissue vs TCGA tumors", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8)
    fig.savefig(os.path.join(a.out, "figures", "gtex_organ_validation.png"), dpi=160, bbox_inches="tight")
    print(f"\nDone in {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
