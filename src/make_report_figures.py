"""Draw the report figures and write the report tables from the existing result files.

Nothing is refit. Writes results_extra/report_figures/*.png and results_extra/report_tables/*.csv.
Run: python src/make_report_figures.py --results results_pancan --extra results_extra
A figure that cannot be drawn says why, and the run goes on.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

BLUE, ORANGE, GREEN, SKY, PURPLE = "#0072B2", "#E69F00", "#009E73", "#56B4E9", "#CC79A7"
INK, MUTED = "#222222", "#777777"
SEL_COLOR = {"l1": BLUE, "anova": ORANGE, "variance": GREEN}
SEL_NAME = {"l1": "L1", "anova": "ANOVA", "variance": "Variance"}
W = 7.2  # full page width, inches


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titleweight": "normal",
        "axes.titlelocation": "left", "legend.fontsize": 8, "legend.frameon": False,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "lines.linewidth": 1.4, "lines.markersize": 4.5, "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42})


def load(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def find(series, *names):
    vals = [str(v) for v in series.dropna().unique()]
    for n in names:
        for v in vals:
            if v.lower() == n.lower():
                return v
    for n in names:
        for v in vals:
            if n.lower() in v.lower():
                return v
    return None


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


def fig1_tcga_sweep(res, out):
    pred = load(f"{res}/panel_sweep_predictions.csv")
    met = load(f"{res}/panel_sweep_metrics.csv")
    bf = load(f"{res}/baselines_top2000_per_fold.csv")
    mod = find(pred["model"], "logreg_l1", "logreg")
    pred = pred[pred["model"] == mod]
    pred = pred.assign(ok=pred["y_true"] == pred["y_pred"])
    pooled = pred.groupby(["selector", "k"])["ok"].mean().reset_index()
    ref = bf[bf["model"].astype(str).str.contains("linear_svm")]["accuracy"].mean()
    met = met[met["model"] == mod]
    fig, ax = plt.subplots(figsize=(W * 0.66, 3.3))
    nudge = {"anova": -0.02, "l1": 0.012}
    for key in ("anova", "l1"):
        sel = find(pooled["selector"], key)
        d = pooled[pooled["selector"] == sel].sort_values("k")
        r = met[met["selector"] == sel].groupby("k")["accuracy"].agg(["min", "max"]).reindex(d["k"])
        ax.fill_between(d["k"], r["min"], r["max"], color=SEL_COLOR[key], alpha=0.2, lw=0)
        ax.plot(d["k"], d["ok"], "o-", color=SEL_COLOR[key])
        ax.text(d["k"].iloc[-1] * 1.1, d["ok"].iloc[-1] + nudge[key], f"{SEL_NAME[key]} panels",
                va="center", color=INK)
        if key == "l1":
            row = d[d["k"] == 50]
            if len(row):
                ax.annotate(f"{row['ok'].iloc[0]:.3f}", (50, row["ok"].iloc[0]), xytext=(0, 17),
                            textcoords="offset points", ha="center", color=INK,
                            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.hlines(ref, 0.85, 105, ls="--", lw=1, color=MUTED)
    ax.text(0.9, ref - 0.012, f"Top 2,000 genes, linear SVM: {ref:.3f}", color=INK, va="top")
    ks = [1, 2, 5, 10, 20, 50, 100]
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(k) for k in ks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.85, 260)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Genes in the panel")
    ax.set_ylabel("Accuracy, 29 cancer types")
    ax.set_title("Accuracy on TCGA rises quickly with panel size")
    save(fig, out, "fig1_tcga_accuracy_vs_panel_size.png")


def fig2_coad_read(res, extra, out):
    pred = load(f"{res}/panel_sweep_predictions.csv")
    bp = load(f"{extra}/baseline_top2000_predictions.csv")
    sel = find(pred["selector"], "l1")
    mod = find(pred["model"], "logreg_l1", "logreg")
    rows = []
    for k in (50, 100):
        d = pred[(pred["selector"] == sel) & (pred["model"] == mod) & (pred["k"] == k)]
        rows.append((f"L1 panel, {k} genes", d["y_true_name"], d["y_pred_name"]))
    rows.append(("Top 2,000 genes, linear SVM", bp["y_true_name"], bp["y_pred_name"]))
    stats = []
    for name, t, p in rows:
        read, coad = find(t, "READ"), find(t, "COAD")
        m = t == read
        a, b = float((p[m] == read).mean()), float((p[m] == coad).mean())
        stats.append((name, int(m.sum()), a, b, max(0.0, 1 - a - b)))
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.3))
    cols = [SKY, ORANGE, "#c8c8c8"]
    labels = ["called READ (correct)", "called COAD", "called another type"]
    for i, (name, n, a, b, c) in enumerate(stats):
        y = len(stats) - 1 - i
        left = 0.0
        for v, col in zip((a, b, c), cols):
            ax.barh(y, v, left=left, color=col, height=0.55, edgecolor="white", linewidth=1.5)
            if v >= 0.07:
                ax.text(left + v / 2, y, f"{v * 100:.0f}%", ha="center", va="center", color=INK)
            left += v
    ax.set_yticks(range(len(stats)))
    ax.set_yticklabels([s[0] for s in stats][::-1])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel(f"Share of true READ tumors (n = {stats[0][1]})")
    ax.set_title("Many READ tumors are called COAD", pad=22)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in cols], labels=labels,
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1, columnspacing=1.2)
    save(fig, out, "fig2_coad_read_outcomes.png")
    return stats


ORDER = [("l1", 50), ("l1", 100), ("anova", 50), ("anova", 100), ("anova", 2000),
         ("variance", 50), ("variance", 100), ("variance", 2000)]


def fig3_cptac_drop(extra, out):
    d = load(f"{extra}/cptac_size_control.csv")
    d = d[d["scaling"].astype(str).str.contains("tcga")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.3), sharey=True)
    for ax, (model, head) in zip(axes, [("logreg_l1", "L1-penalized logistic regression"),
                                         ("linear_svm", "Linear SVM")]):
        for i, (s, k) in enumerate(ORDER):
            r = d[(d["model"] == model) & (d["selection"] == s) & (d["k"] == k)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = len(ORDER) - 1 - i
            ax.plot([r["cptac_acc"], r["tcga_cv_acc"]], [y, y], color="#c4c4c4", lw=2, zorder=1)
            ax.scatter(r["tcga_cv_acc"], y, color="#444444", s=24, zorder=3)
            ax.scatter(r["cptac_acc"], y, color=SEL_COLOR[s], s=30, zorder=3,
                       edgecolor="white", linewidth=0.6)
        ax.set_xlim(0.3, 1.0)
        ax.set_ylim(-0.6, len(ORDER) - 0.4)
        ax.set_xlabel("Accuracy (11 shared cancer groups)")
        ax.set_title(head)
    axes[0].set_yticks(range(len(ORDER)))
    axes[0].set_yticklabels([f"{SEL_NAME[s]}, {k:,} genes" for s, k in ORDER][::-1])
    handles = [Line2D([], [], marker="o", ls="", color="#444444", label="TCGA cross-validation"),
               Line2D([], [], marker="o", ls="", color=MUTED, label="CPTAC (color = selection method)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.14), handletextpad=0.3)
    fig.suptitle("Small panels chosen by L1 or ANOVA lose the most accuracy on CPTAC",
                 x=0.0, ha="left", fontsize=9, y=1.0)
    save(fig, out, "fig3_cptac_accuracy_drop.png")


STEPS = [("tcga29", "29-group\nmodel"), ("tcga11", "11-group\nmodel"),
         ("tcga11_selfscale", "+ rescaling to\nCPTAC statistics"),
         ("pooled_w10", "+ 20 labeled\npatients per class")]
PANELS = [("rank/l1:50", "L1, 50 genes", BLUE, -0.07), ("rank/l1:100", "L1, 100 genes", SKY, 0.0),
          ("rank/l1_ss25:100", "L1 (ss25), 100 genes", PURPLE, 0.07)]


def recovery_table(extra):
    d = load(f"{extra}/cptac_adapt_summary.csv")
    rows = []
    for panel, name, _, _ in PANELS:
        for strat, lab in STEPS:
            r = d[(d["panel"] == panel) & (d["strategy"] == strat)]
            if strat == "pooled_w10" and (r["n_per_class"] == 20).any():
                r = r[r["n_per_class"] == 20]
            if len(r):
                r = r.iloc[0]
                rows.append(dict(panel=name, step=lab.replace("\n", " "), accuracy_mean=r["accuracy_mean"],
                                 accuracy_sd=r["accuracy_sd"], n_test=int(r["n_test"])))
    return pd.DataFrame(rows)


def fig4_recovery(extra, out):
    t = recovery_table(extra)
    fig, ax = plt.subplots(figsize=(W * 0.72, 3.4))
    for panel, name, col, dx in PANELS:
        d = t[t["panel"] == name]
        xs = np.arange(len(d)) + dx
        ys, sd = d["accuracy_mean"].to_numpy(), d["accuracy_sd"].to_numpy()
        ax.plot(xs[:2], ys[:2], ls=":", color=col, lw=1.2)
        ax.plot(xs[1:], ys[1:], color=col)
        ax.errorbar(xs, ys, yerr=sd, fmt="o", color=col, capsize=2, label=name)
        if name == "L1, 50 genes":
            for x, y in zip(xs[1:], ys[1:]):
                ax.annotate(f"{y:.3f}", (x, y), xytext=(8, -12), textcoords="offset points",
                            ha="left", color=INK)
    ax.set_xticks(range(len(STEPS)))
    ax.set_xticklabels([s[1] for s in STEPS])
    ax.set_xlim(-0.4, len(STEPS) - 0.6)
    ax.set_ylim(0.55, 1.0)
    ax.set_ylabel("Accuracy on held-out CPTAC patients")
    ax.set_title("Rescaling and a few labels recover most of the lost accuracy")
    ax.legend(loc="lower right")
    save(fig, out, "fig4_recovery_steps.png")


def fig5_spread(extra, out):
    d = load(f"{extra}/cptac_replication_genes_summary.csv")
    d = d[d["measure"] == "log_sd_ratio"]
    ks = sorted(d["k"].unique())
    fig, ax = plt.subplots(figsize=(W * 0.85, 3.2))
    offs = {"variance": -0.22, "anova": 0.0, "l1": 0.22}
    for i, k in enumerate(ks):
        r = d[d["k"] == k].iloc[0]
        ax.fill_between([i - 0.4, i + 0.4], r["null_p05"], r["null_p95"], color="#dddddd", lw=0)
    for sel in ("variance", "anova", "l1"):
        s = d[d["selection"] == sel].set_index("k").reindex(ks)
        xs = np.arange(len(ks)) + offs[sel]
        ax.errorbar(xs, s["median"], yerr=[s["median"] - s["ci_low"], s["ci_high"] - s["median"]],
                    fmt="o", color=SEL_COLOR[sel], capsize=2, label=SEL_NAME[sel] + "-selected genes")
    ax.axhline(0, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"{k:,}" for k in ks])
    ax.set_xlabel("Genes in the set")
    ax.set_ylabel("Within-class spread, CPTAC vs TCGA\n(median log SD ratio)")
    ax.set_title("ANOVA-selected genes are more spread out in CPTAC, clearly so at 50 to 200 genes")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#dddddd"))
    labels.append("range from TCGA-only controls (5th-95th percentile)")
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, out, "fig5_within_class_spread.png")


def fig6_moderated(extra, out):
    d = load(f"{extra}/cptac_moderated_selector.csv")
    model = find(d["model"], "logreg_l1", "logreg")
    d = d[d["model"] == model]
    names = [("variance", "Variance", GREEN), ("anova", "ANOVA", ORANGE), ("mod25", "Moderated 0.25", "#c9b5e4"),
             ("mod50", "Moderated 0.50", "#9a79cf"), ("mod75", "Moderated 0.75", "#5b2c9f")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.1), sharey=True)
    for ax, col, head in zip(axes, ["cptac_acc", "tcga_cv_acc"], ["On CPTAC", "Inside TCGA (cross-validation)"]):
        for key, lab, c in names:
            s = find(d["selection"], key)
            if s is None:
                continue
            r = d[d["selection"] == s].sort_values("k")
            ax.plot(r["k"], r[col], "o-", color=c, label=lab)
        ax.set_xscale("log")
        ks = sorted(d["k"].unique())
        ax.xaxis.set_major_locator(FixedLocator(ks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(int(k)) for k in ks]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Genes in the panel")
        ax.set_title(head)
    axes[0].set_ylabel("Accuracy")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.17))
    fig.suptitle("Shrinking the within-class variance did not give a consistent gain on CPTAC",
                 x=0.0, ha="left", fontsize=9, y=1.0)
    save(fig, out, "fig6_moderated_selector.png")


def fig7_harmonization(extra, out):
    d = load(f"{extra}/cptac_robust_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W * 0.8, 2.9), sharey=True)
    hs = ["raw", "rank", "quantile"]
    for ax, k in zip(axes, (50, 100)):
        for j, (sel, col) in enumerate([("l1", BLUE), ("anova", ORANGE)]):
            vals = []
            for h in hs:
                r = d[(d["harmonization"] == h) & (d["selection"] == sel) & (d["k"] == k)]
                vals.append(r.iloc[0] if len(r) else None)
            xs = np.arange(len(hs)) + (j - 0.5) * 0.38
            acc = [v["accuracy"] if v is not None else np.nan for v in vals]
            lo = [a - v["ci_lo"] if v is not None else 0 for a, v in zip(acc, vals)]
            hi = [v["ci_hi"] - a if v is not None else 0 for a, v in zip(acc, vals)]
            ax.bar(xs, acc, width=0.34, color=col, label=SEL_NAME[sel])
            ax.errorbar(xs, acc, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=2, lw=0.9)
        ax.set_xticks(range(len(hs)))
        ax.set_xticklabels(["raw values", "rank transform", "quantile"])
        ax.set_title(f"{k} genes")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Accuracy on CPTAC")
    axes[0].legend(loc="upper left")
    fig.suptitle("Accuracy on CPTAC depends strongly on how the cohorts are harmonized",
                 x=0.0, ha="left", fontsize=9, y=1.0)
    save(fig, out, "fig7_harmonization.png")


def tables(res, extra, out, coad_stats):
    pred = load(f"{res}/panel_sweep_predictions.csv")
    pred["ok"] = pred["y_true"] == pred["y_pred"]
    t1 = (pred.groupby(["selector", "model", "k"])["ok"].agg(accuracy="mean", n="size", right="sum").reset_index())
    t1["errors"] = t1["n"] - t1["right"]
    t1.drop(columns="right").to_csv(f"{out}/t1_tcga_pooled_accuracy.csv", index=False)
    if coad_stats:
        pd.DataFrame(coad_stats, columns=["model", "n_read", "called_read", "called_coad", "called_other"]
                     ).to_csv(f"{out}/t2_coad_read_outcomes.csv", index=False)
    sc = load(f"{extra}/cptac_size_control.csv")
    sc = sc[sc["scaling"].astype(str).str.contains("tcga") & sc["k"].isin([50, 100, 2000])]
    sc[["selection", "model", "k", "tcga_cv_acc", "cptac_acc", "drop"]].to_csv(
        f"{out}/t3_cptac_accuracy_drop.csv", index=False)
    recovery_table(extra).to_csv(f"{out}/t4_recovery_steps.csv", index=False)
    parts = []
    for name in ["cptac_size_control_paired", "cptac_replication_genes_contrasts",
                 "cptac_selection_control_contrasts", "cptac_moderated_selector_paired"]:
        d = load(f"{extra}/{name}.csv")
        d = d[d["primary"].astype(str).str.lower().isin(["true", "1"])].copy()
        d.insert(0, "source", name)
        parts.append(d)
    pd.concat(parts, ignore_index=True).to_csv(f"{out}/t5_declared_primary_contrasts.csv", index=False)
    print(f"  wrote tables to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_pancan")
    ap.add_argument("--extra", default="results_extra")
    a = ap.parse_args()
    figs = os.path.join(a.extra, "report_figures")
    tabs = os.path.join(a.extra, "report_tables")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(tabs, exist_ok=True)
    style()
    coad = []

    def step_coad():
        coad.extend(fig2_coad_read(a.results, a.extra, figs))

    steps = [("figure 1", lambda: fig1_tcga_sweep(a.results, figs)), ("figure 2", step_coad),
             ("figure 3", lambda: fig3_cptac_drop(a.extra, figs)), ("figure 4", lambda: fig4_recovery(a.extra, figs)),
             ("figure 5", lambda: fig5_spread(a.extra, figs)), ("figure 6", lambda: fig6_moderated(a.extra, figs)),
             ("figure 7", lambda: fig7_harmonization(a.extra, figs)),
             ("tables", lambda: tables(a.results, a.extra, tabs, coad))]
    for name, fn in steps:
        try:
            fn()
        except Exception as e:
            print(f"  {name} FAILED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
