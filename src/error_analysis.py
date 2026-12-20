"""Where does a panel make mistakes?  Per-class recall and the most confused class pairs.

    python src/error_analysis.py --results results_pancan [--selector l1] [--model logreg_l1] [--k 50] [--top 12]

Reads panel_sweep_predictions.csv (written by panel_sweep.py; pooled over the 5 outer test folds).
"""
import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--selector", default="l1")
ap.add_argument("--model", default="logreg_l1")
ap.add_argument("--k", type=int, default=50)
ap.add_argument("--top", type=int, default=12)
a = ap.parse_args()

p = pd.read_csv(f"{a.results}/panel_sweep_predictions.csv")
p = p[(p.selector == a.selector) & (p.model == a.model) & (p.k == a.k)]
if p.empty:
    raise SystemExit("no rows for that selector/model/k; check panel sizes in the sweep")
print(f"{a.selector} / {a.model} / k={a.k}: pooled accuracy {(p.y_true_name == p.y_pred_name).mean():.4f} on {len(p)} test samples\n")

rec = (p.assign(ok=p.y_true_name == p.y_pred_name).groupby("y_true_name").agg(n=("ok", "size"), recall=("ok", "mean"))
       .sort_values("recall"))
print("lowest-recall classes:")
print(rec.head(a.top).round(3).to_string())

err = p[p.y_true_name != p.y_pred_name]
pairs = (err.groupby(["y_true_name", "y_pred_name"]).size().sort_values(ascending=False).head(a.top))
print(f"\nmost frequent mistakes (true -> predicted), {len(err)} errors in total:")
print(pairs.to_string())
share = pairs.sum() / max(len(err), 1)
print(f"\nthese {len(pairs)} confusions account for {share:.0%} of all errors")
