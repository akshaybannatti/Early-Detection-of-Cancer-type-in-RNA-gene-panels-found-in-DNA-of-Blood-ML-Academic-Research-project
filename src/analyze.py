"""Turn sweep outputs into tables and figures for the report.

    python src/analyze.py [--results results] [--data-dir data/raw]
                          [--cm-selector anova --cm-model logreg_l1 --cm-k 20]
                          [--other-tag _seed7]   # second sweep run -> prediction agreement

Writes tables to results/ and figures to results/figures/.
"""
import argparse
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

import common as C

COLORS = {"logreg_l1": "#1f77b4", "linear_svm": "#d62728", "random_forest": "#2ca02c",
          "mlp": "#9467bd", "tabpfn": "#ff7f0e"}


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


# ------------------------------------------------------------------ curves
def curves(res, outdir):
    m = pd.read_csv(f"{res}/panel_sweep_metrics.csv")
    if os.path.exists(f"{res}/modern_metrics.csv"):      # MLP / TabPFN, if they were run
        m = pd.concat([m, pd.read_csv(f"{res}/modern_metrics.csv")], ignore_index=True)
    summ = m.groupby(["selector", "model", "k"])[["accuracy", "macro_f1"]].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ = summ.reset_index()
    summ.round(4).to_csv(f"{res}/panel_sweep_summary.csv", index=False)

    base = None
    if os.path.exists(f"{res}/baselines_summary.csv"):
        base = pd.read_csv(f"{res}/baselines_summary.csv", header=[0, 1], index_col=0)
        base.columns = ["_".join(c) for c in base.columns]

    for metric, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, sel in zip(axes, ("anova", "l1")):
            for model, d in summ[summ.selector == sel].groupby("model"):
                d = d.sort_values("k")
                ax.errorbar(d.k, d[f"{metric}_mean"], yerr=d[f"{metric}_std"], marker="o", ms=4,
                            capsize=2, label=model, color=COLORS.get(model))
                if base is not None and f"{model}_all_genes" in base.index:
                    ax.axhline(base.loc[f"{model}_all_genes", f"{metric}_mean"], ls="--", lw=1,
                               color=COLORS.get(model), alpha=0.6)
            if base is not None:
                ax.axhline(base.loc["majority", f"{metric}_mean"], ls=":", color="gray",
                           label="majority guess")
            ax.set_xscale("log")
            ax.set_xlabel("panel size (number of genes)")
            ax.set_title(f"{sel.upper()} selector")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel(f"{label} (outer-fold mean ± sd)")
        axes[0].legend(fontsize=8, loc="lower right")
        fig.suptitle("Dashed lines: same model trained on all genes", fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{outdir}/{metric}_vs_panel_size.png", dpi=160)
        plt.close(fig)

    # smallest panel within 1 point of the same model on all genes
    rows = []
    if base is not None:
        for (sel, model), d in summ.groupby(["selector", "model"]):
            key = f"{model}_all_genes"
            if key not in base.index:
                continue
            target = base.loc[key, "accuracy_mean"] - 0.01
            ok = d[d.accuracy_mean >= target].sort_values("k")
            rows.append(dict(selector=sel, model=model, all_genes_acc=base.loc[key, "accuracy_mean"],
                             smallest_k_within_1pt=int(ok.k.iloc[0]) if len(ok) else None))
        pd.DataFrame(rows).round(4).to_csv(f"{res}/min_panel_size.csv", index=False)
        print(pd.DataFrame(rows).round(4).to_string(index=False))


# ------------------------------------------------------------------ stability
def stability(res, data_dir, outdir):
    panels = json.load(open(f"{res}/panel_sweep_panels.json"))
    X, y, genes, classes = C.load_data(data_dir)
    gidx = {g: i for i, g in enumerate(genes)}
    used = sorted({g for p in panels.values() for g in p}, key=gidx.get)

    # group correlated genes (unsupervised, no labels): average linkage, |r| >= 0.8
    Z = X[:, [gidx[g] for g in used]].astype(np.float64)
    R = np.nan_to_num(np.corrcoef(Z, rowvar=False))
    D = 1 - np.abs(R)
    np.fill_diagonal(D, 0)
    labels = fcluster(linkage(squareform(D, checks=False), "average"), t=0.2, criterion="distance")
    cluster_of = dict(zip(used, labels))
    pd.DataFrame({"gene": used, "cluster": labels}).to_csv(f"{res}/gene_clusters.csv", index=False)

    rows = []
    for sel in ("anova", "l1"):
        for k in sorted({int(key.split("|")[2]) for key in panels}):
            ps = [panels[f"{f}|{sel}|{k}"] for f in range(C.N_OUTER) if f"{f}|{sel}|{k}" in panels]
            pairs = list(itertools.combinations(ps, 2))
            if not pairs:
                continue
            gj = np.mean([jaccard(a, b) for a, b in pairs])
            cj = np.mean([jaccard({cluster_of[g] for g in a}, {cluster_of[g] for g in b})
                          for a, b in pairs])
            rows.append(dict(selector=sel, k=k, gene_jaccard=gj, cluster_jaccard=cj,
                             genes_in_all_folds=len(set.intersection(*map(set, ps)))))
    st = pd.DataFrame(rows).round(3)
    st.to_csv(f"{res}/stability.csv", index=False)
    print(st.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, sel in zip(axes, ("anova", "l1")):
        d = st[st.selector == sel]
        ax.plot(d.k, d.gene_jaccard, "o-", label="same gene")
        ax.plot(d.k, d.cluster_jaccard, "s--", label="same correlated-gene group")
        ax.set_xscale("log")
        ax.set_xlabel("panel size")
        ax.set_title(f"{sel.upper()}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean pairwise Jaccard across folds")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{outdir}/stability_jaccard.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ errors
def errors(res, outdir, sel, model, k):
    p = pd.read_csv(f"{res}/panel_sweep_predictions.csv")
    p = p[(p.selector == sel) & (p.model == model) & (p.k == k)]
    if p.empty:
        print("no predictions for", sel, model, k)
        return
    names = sorted(p.y_true_name.unique())
    cm = pd.crosstab(p.y_true_name, p.y_pred_name).reindex(index=names, columns=names, fill_value=0)
    cm.to_csv(f"{res}/confusion_{sel}_{model}_k{k}.csv")
    wrong = p[p.y_true != p.y_pred][["sample", "fold", "y_true_name", "y_pred_name"]]
    wrong.to_csv(f"{res}/misclassified_{sel}_{model}_k{k}.csv", index=False)
    recall = (cm.values.diagonal() / cm.sum(axis=1).values).round(3)
    print(f"{sel}/{model}/k={k}: {len(wrong)} errors of {len(p)}; per-class recall",
          {n: float(r) for n, r in zip(names, recall)})
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm.values / cm.values.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{sel} / {model} / {k} genes")
    fig.tight_layout()
    fig.savefig(f"{outdir}/confusion_{sel}_{model}_k{k}.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ agreement
def agreement(res, tag):
    """Two sweeps with different outer-fold seeds: do different panels predict the same labels?
    Each sample's out-of-fold prediction comes from a model that never saw that sample."""
    a = pd.read_csv(f"{res}/panel_sweep_predictions.csv")
    b = pd.read_csv(f"{res}/panel_sweep_predictions{tag}.csv")
    m = a.merge(b, on=["selector", "k", "model", "sample"], suffixes=("_a", "_b"))
    g = m.groupby(["selector", "model", "k"]).apply(
        lambda d: pd.Series(dict(prediction_agreement=(d.y_pred_a == d.y_pred_b).mean(),
                                 acc_run_a=(d.y_pred_a == d.y_true_a).mean(),
                                 acc_run_b=(d.y_pred_b == d.y_true_b).mean())),
        include_groups=False).round(4).reset_index()
    g.to_csv(f"{res}/prediction_agreement.csv", index=False)
    print(g.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(C.ROOT / "results"))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--cm-selector", default="anova")
    ap.add_argument("--cm-model", default="logreg_l1")
    ap.add_argument("--cm-k", type=int, default=20)
    ap.add_argument("--other-tag", default=None)
    a = ap.parse_args()
    outdir = f"{a.results}/figures"
    os.makedirs(outdir, exist_ok=True)
    curves(a.results, outdir)
    stability(a.results, a.data_dir, outdir)
    errors(a.results, outdir, a.cm_selector, a.cm_model, a.cm_k)
    if a.other_tag:
        agreement(a.results, a.other_tag)


if __name__ == "__main__":
    main()
