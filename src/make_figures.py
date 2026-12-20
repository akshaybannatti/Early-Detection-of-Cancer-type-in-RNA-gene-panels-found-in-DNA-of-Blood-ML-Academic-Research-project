"""Turn the saved result CSVs into report figures and tables.

    python src/make_figures.py --res results_pancan

Reads whatever exists in --res and skips a figure (with a message) if its input file is missing,
so it is safe to run at any point. Writes PNGs to <res>/figures/ and CSV tables to <res>/tables/.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ANOVA, L1, GREY = "#2a78d6", "#eb6834", "#6b7280"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="results_pancan")
a = ap.parse_args()
FIG, TAB = f"{a.res}/figures", f"{a.res}/tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)


def load(name):
    p = f"{a.res}/{name}"
    return pd.read_csv(p) if os.path.exists(p) else None


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{FIG}/{name}.png")


def step(fn):
    try:
        fn()
    except Exception as e:   # one broken figure should not stop the rest
        print(f"{fn.__name__} skipped: {type(e).__name__}: {e}")


sweep = load("panel_sweep_metrics.csv")
modern = load("modern_metrics.csv")
base = load("baselines_top2000_summary.csv")
ceiling = None
if base is not None:
    b = pd.read_csv(f"{a.res}/baselines_top2000_summary.csv", header=[0, 1], index_col=0)
    ceiling = float(b.loc["linear_svm_top2000_genes", ("accuracy", "mean")])


def fig_sweep():
    g = sweep.groupby(["selector", "model", "k"]).accuracy.agg(["mean", "std"]).reset_index()
    models = ["logreg_l1", "linear_svm", "random_forest"]
    models = [m for m in models if m in set(g.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        for sel, col, lab in (("anova", ANOVA, "ANOVA"), ("l1", L1, "L1")):
            d = g[(g.model == m) & (g.selector == sel)].sort_values("k")
            ax.errorbar(d.k, d["mean"], yerr=d["std"], color=col, marker="o", ms=4, lw=1.5,
                        capsize=2, label=lab)
        if ceiling:
            ax.axhline(ceiling, color=GREY, ls="--", lw=1)
        ax.set_xscale("log")
        ks_ = sorted(g.k.unique())
        ax.set_xticks(ks_)
        ax.set_xticklabels(ks_, fontsize=8)
        ax.minorticks_off()
        ax.set_title(m)
        ax.set_xlabel("genes in panel (log scale)")
    axes[0].set_ylabel("accuracy (mean ± sd over 5 outer folds)")
    axes[0].legend(frameon=False, loc="lower right")
    if ceiling:
        axes[0].text(0.03, ceiling + 0.004, "top-2000-gene SVM (96.2%)", color=GREY, ha="left",
                      transform=axes[0].get_yaxis_transform(), fontsize=8)
    save(fig, "fig_accuracy_vs_panel_size")
    t = g.pivot_table(index=["selector", "model"], columns="k", values="mean").round(4)
    t.to_csv(f"{TAB}/table_sweep_accuracy.csv")


def fig_models():
    keep = ["logreg_l1"]
    s = sweep[sweep.model.isin(keep)][["selector", "model", "k", "accuracy"]]
    m = modern[["selector", "model", "k", "accuracy"]]
    d = pd.concat([s, m]).groupby(["selector", "model", "k"]).accuracy.mean().reset_index()
    ks = sorted(m.k.unique())
    d = d[d.k.isin(ks)]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    styles = {"logreg_l1": ("#374151", "o"), "mlp": ("#8b5cf6", "s"), "tabpfn": ("#059669", "^")}
    for ax, (sel, title) in zip(axes, (("l1", "L1 panels"), ("anova", "ANOVA panels"))):
        for mod, (col, mk) in styles.items():
            e = d[(d.selector == sel) & (d.model == mod)].sort_values("k")
            if len(e):
                ax.plot(e.k, e.accuracy, color=col, marker=mk, ms=5, lw=1.5, label=mod)
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_xlabel("genes in panel (log scale)")
        ax.set_xticks(ks)
        ax.set_xticklabels(ks)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, "fig_models_logreg_mlp_tabpfn")
    d.pivot_table(index=["selector", "model"], columns="k", values="accuracy").round(4) \
        .to_csv(f"{TAB}/table_models.csv")


def fig_confusions():
    p = f"{a.res}/panel_sweep_predictions.csv"
    d = pd.read_csv(p)
    d = d[(d.selector == "l1") & (d.model == "logreg_l1") & (d.k == 50)]
    if d.empty:
        raise ValueError("no rows for l1/logreg_l1/k=50")
    w = d[d.y_true_name != d.y_pred_name]
    pairs = w.groupby(["y_true_name", "y_pred_name"]).size().sort_values(ascending=False).head(12)
    pairs = pairs[::-1]
    fig, ax = plt.subplots(figsize=(5.4, 4))
    ax.barh([f"{t} → {p}" for t, p in pairs.index], pairs.values, color=L1)
    ax.set_xlabel("misclassified samples (all 5 folds)")
    ax.set_title(f"Top confusions, L1 panel of 50 genes ({len(w)} errors of {len(d)})", fontsize=10)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_top_confusions")
    pairs[::-1].rename("count").to_csv(f"{TAB}/table_top_confusions.csv")


def fig_fragility():
    f = load("fragility_summary.csv")
    f = f[(f.k == 50) & (f.model == "logreg_l1")]
    f = f[f.scenario != "full"]
    scen = sorted(f.scenario.unique())
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    ls = ["-", "--", ":", "-."]
    for ax, (sel, col, title) in zip(axes, (("anova", ANOVA, "ANOVA panel"), ("l1", L1, "L1 panel"))):
        for i, sc in enumerate(scen):
            d = f[(f.selector == sel) & (f.scenario == sc)].sort_values("n_removed")
            ax.plot(d.n_removed, 100 * d["drop"], color=col, ls=ls[i % 4], marker="o", ms=3.5, label=sc)
        ax.set_title(title)
        ax.set_xlabel("top genes removed")
        ax.set_xticks(sorted(f.n_removed.unique()))
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("accuracy drop (points)")
    save(fig, "fig_fragility")
    f.round(4).to_csv(f"{TAB}/table_fragility_k50_logreg.csv", index=False)


def fig_stability():
    r = load("stable_panel_reproducibility.csv")
    r = r[r.k == r.k.max()] if r.k.nunique() == 1 else r[r.k == 50] if (r.k == 50).any() else r
    meths = sorted(r.method.unique())
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    w = 0.38
    for ax, col, title in zip(axes, ("gene_jaccard", "group_jaccard"),
                              ("same gene", "same correlated group (|r|≥0.8)")):
        x = np.arange(len(meths))
        for j, (sel, c) in enumerate((("anova", ANOVA), ("l1", L1))):
            v = [r[(r.selector == sel) & (r.method == m)][col].mean() for m in meths]
            ax.bar(x + (j - 0.5) * w, v, w, color=c, label=sel.upper() if sel == "l1" else "ANOVA")
        ax.set_xticks(x)
        ax.set_xticklabels(meths)
        ax.set_title(f"Reproducibility: {title}", fontsize=9)
    axes[0].set_ylabel("Jaccard overlap of panels from two data halves")
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(fig, "fig_panel_stability")
    r.to_csv(f"{TAB}/table_stability.csv", index=False)
    acc = load("stable_panel_accuracy.csv")
    if acc is not None:
        acc.to_csv(f"{TAB}/table_stable_panel_accuracy.csv", index=False)


def fig_pairs():
    m = load("pair_panels_min_size.csv")
    m = m[(m.model == "logreg_l1") & (m.selector == "l1")].sort_values("acc_at_largest_k")
    fig, ax = plt.subplots(figsize=(5.4, 0.45 * len(m) + 1.2))
    ax.barh(m.pair, m.acc_at_largest_k, color=L1)
    ax.set_xlim(max(0.5, m.acc_at_largest_k.min() - 0.05), 1.0)
    ax.set_xlabel("balanced accuracy, binary L1 panel at the largest size tried")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_pair_ceilings")
    m.to_csv(f"{TAB}/table_pairs.csv", index=False)


def fig_shared():
    s = load("shared_vs_specific_summary.csv")
    s = s[s.model.isin(sorted(s.model.unique())[:99])]
    cols = ["selector", "budget", "panel_type", "model", "acc", "sd", "macro_f1"]
    s[cols].to_csv(f"{TAB}/table_shared_vs_specific.csv", index=False)
    d = s.groupby(["selector", "budget", "panel_type"]).acc.max().reset_index()
    types = sorted(d.panel_type.unique())
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    w = 0.8 / len(types)
    for ax, (sel, title) in zip(axes, (("anova", "ANOVA"), ("l1", "L1"))):
        e = d[d.selector == sel]
        budgets = sorted(e.budget.unique())
        for j, t in enumerate(types):
            v = [e[(e.budget == b) & (e.panel_type == t)].acc.max() for b in budgets]
            ax.bar(np.arange(len(budgets)) + (j - (len(types) - 1) / 2) * w, v, w, label=t)
        ax.set_xticks(range(len(budgets)))
        ax.set_xticklabels([f"{b} genes" for b in budgets])
        ax.set_title(title)
        ax.set_ylim(max(0, d.acc.min() - 0.08), min(1.0, d.acc.max() + 0.03))
    axes[0].set_ylabel("accuracy (best model per panel type)")
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, "fig_shared_vs_specific")


def fig_scaling():
    s = load("scaling_check.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    names = {"select_anova_s": "ANOVA selection", "select_l1_s": "L1 selection", "logreg_s": "logreg",
             "rforest_s": "random forest", "tabpfn_s": "TabPFN"}
    for c, lab in names.items():
        if c in s:
            axes[0].plot(s.n, s[c], marker="o", ms=4, label=lab)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xticks(list(s.n))
    axes[0].set_xticklabels(list(s.n), fontsize=8)
    axes[0].minorticks_off()
    axes[0].set_xlabel("training samples")
    axes[0].set_ylabel("seconds (50-gene panel, one fold)")
    axes[0].legend(frameon=False, fontsize=8)
    for c, lab in (("logreg_acc", "logreg"), ("rforest_acc", "random forest"), ("tabpfn_acc", "TabPFN")):
        if c in s:
            axes[1].plot(s.n, s[c], marker="o", ms=4, label=lab)
    axes[1].set_xscale("log")
    axes[1].set_xticks(list(s.n))
    axes[1].set_xticklabels(list(s.n), fontsize=8)
    axes[1].minorticks_off()
    axes[1].set_xlabel("training samples")
    axes[1].set_ylabel("test accuracy (fixed test fold)")
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "fig_scaling")
    s.round(3).to_csv(f"{TAB}/table_scaling.csv", index=False)


def ceiling_table():
    rows = []
    if base is not None:
        b = pd.read_csv(f"{a.res}/baselines_top2000_summary.csv", header=[0, 1], index_col=0)
        for name in b.index:
            rows.append(dict(model=name, accuracy=b.loc[name, ("accuracy", "mean")],
                             sd=b.loc[name, ("accuracy", "std")], macro_f1=b.loc[name, ("macro_f1", "mean")]))
    if rows:
        pd.DataFrame(rows).round(4).to_csv(f"{TAB}/table_baselines.csv", index=False)
        print("wrote", f"{TAB}/table_baselines.csv")


for cond, fn in ((sweep is not None, fig_sweep), (sweep is not None and modern is not None, fig_models),
                 (os.path.exists(f"{a.res}/panel_sweep_predictions.csv"), fig_confusions),
                 (os.path.exists(f"{a.res}/fragility_summary.csv"), fig_fragility),
                 (os.path.exists(f"{a.res}/stable_panel_reproducibility.csv"), fig_stability),
                 (os.path.exists(f"{a.res}/pair_panels_min_size.csv"), fig_pairs),
                 (os.path.exists(f"{a.res}/shared_vs_specific_summary.csv"), fig_shared),
                 (os.path.exists(f"{a.res}/scaling_check.csv"), fig_scaling)):
    if cond:
        step(fn)
    else:
        print(f"{fn.__name__}: input file missing, skipped")
step(ceiling_table)
print("done ->", FIG, "and", TAB)
