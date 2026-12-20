"""Cost versus accuracy of minimal panels, in "genes the assay must measure".

Reads the nested-CV panel sweep (panel_sweep_metrics.csv, all panel sizes) and reports, per selector and model:
  * accuracy at every panel size, and the share of a reference accuracy it retains
    (reference = the best large model, e.g. the top-2000-gene linear SVM; pass it with --reference)
  * the smallest panel that retains 90 / 95 / 98 % of the reference
  * the marginal gain per extra gene between neighboring sizes
Cost here is only the NUMBER OF GENES measured (optionally + reference genes for read-out normalization,
--extra-genes); it is not money. Real assay prices would multiply these gene counts.

    python src/cost_curve.py --results results_pancan --reference 0.9619 --extra-genes 10 --out results_extra
Writes <out>/cost_curve.csv, cost_curve_smallest_panel.csv and <out>/figures/cost_curve.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results_pancan")
ap.add_argument("--out", default="results_extra")
ap.add_argument("--reference", type=float, required=True,
                help="accuracy of the large reference model (e.g. top-2000 linear SVM, from results_pancan)")
ap.add_argument("--extra-genes", type=int, default=10, help="reference genes added by refnorm read-out")
ap.add_argument("--model", default="logreg_l1")
ap.add_argument("--shares", type=float, nargs="+", default=[0.90, 0.95, 0.98])
a = ap.parse_args()

m = pd.read_csv(f"{a.results}/panel_sweep_metrics.csv")
m = m[m.model == a.model]
t = m.groupby(["selector", "k"]).accuracy.agg(["mean", "std"]).reset_index()
t = t.rename(columns={"mean": "acc", "std": "acc_sd_over_folds"})
t["share_of_reference"] = t.acc / a.reference
t["genes_measured_refnorm"] = t.k + a.extra_genes
t["marginal_gain_per_gene"] = (t.sort_values("k").groupby("selector").acc.diff()
                               / t.sort_values("k").groupby("selector").k.diff())
t = t.round(4)
rows = []
for sel, g in t.groupby("selector"):
    g = g.sort_values("k")
    for s in a.shares:
        ok = g[g.share_of_reference >= s]
        rows.append(dict(selector=sel, share=s, smallest_k=int(ok.k.min()) if len(ok) else None,
                         accuracy=float(ok.sort_values("k").acc.iloc[0]) if len(ok) else None))
small = pd.DataFrame(rows).round(4)

os.makedirs(f"{a.out}/figures", exist_ok=True)
t.to_csv(f"{a.out}/cost_curve.csv", index=False)
small.to_csv(f"{a.out}/cost_curve_smallest_panel.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 3.8))
style = {"anova": ("#0072B2", "o", "ANOVA"), "l1": ("#D55E00", "s", "L1")}
for sel, g in t.groupby("selector"):
    c, mk, name = style.get(sel, ("gray", "^", sel))
    g = g.sort_values("k")
    ax.plot(g.k, g.acc, marker=mk, color=c, lw=1.6, ms=5, label=name)
ax.axhline(a.reference, color="gray", ls="--", lw=1)
ax.text(1.05, a.reference + 0.008, f"large reference model {a.reference:.3f}", fontsize=7, color="gray")
for s in a.shares:
    ax.axhline(a.reference * s, color="lightgray", lw=0.7, zorder=0)
ax.set_xscale("log")
ax.set_xticks(sorted(t.k.unique()))
ax.set_xticklabels([str(k) for k in sorted(t.k.unique())])
ax.set_xlabel("genes measured (panel size)")
ax.set_ylabel(f"accuracy ({a.model}, nested CV)")
ax.set_ylim(0, 1.02)
ax.grid(alpha=.25)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(f"{a.out}/figures/cost_curve.png", dpi=160)

print(t[["selector", "k", "acc", "share_of_reference", "genes_measured_refnorm", "marginal_gain_per_gene"]]
      .to_string(index=False))
print(f"\nsmallest panel keeping a share of the reference accuracy ({a.reference}):")
print(small.pivot(index="share", columns="selector", values="smallest_k").to_string())
print(f"\nwrote {a.out}/cost_curve.csv, cost_curve_smallest_panel.csv, figures/cost_curve.png")
