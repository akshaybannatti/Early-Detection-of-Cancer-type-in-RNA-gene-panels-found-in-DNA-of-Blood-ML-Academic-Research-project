"""Re-score the saved panel-sweep predictions with colon (COAD) and rectum (READ) merged.

COAD and READ are molecularly near-identical, so the biggest single error (READ -> COAD) may be a labeling
artifact rather than a model failure. This script does NOT retrain anything: it reads
panel_sweep_predictions.csv (pooled outer-test predictions) and relabels both classes as COADREAD.

    python src/merge_coadread.py --results results_pancan --out results_extra

Writes  <out>/coadread_merge.csv  (accuracy and macro-F1, original vs merged, per selector/model/k)
        <out>/coadread_merge_errors.csv  (how many errors disappear when the two are merged)
"""
import argparse
import os

import pandas as pd
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results_pancan")
ap.add_argument("--out", default="results_extra")
ap.add_argument("--pair", nargs=2, default=["COAD", "READ"])
a = ap.parse_args()

A, B = a.pair
MERGED = A + B
p = pd.read_csv(f"{a.results}/panel_sweep_predictions.csv")
for c in ("y_true_name", "y_pred_name"):
    p[f"{c}_m"] = p[c].replace({A: MERGED, B: MERGED})

rows, err_rows = [], []
for (sel, model, k), g in p.groupby(["selector", "model", "k"]):
    fold_acc, fold_acc_m, fold_f1, fold_f1_m = [], [], [], []
    for _, f in g.groupby("fold"):
        fold_acc.append((f.y_true_name == f.y_pred_name).mean())
        fold_acc_m.append((f.y_true_name_m == f.y_pred_name_m).mean())
        fold_f1.append(f1_score(f.y_true_name, f.y_pred_name, average="macro"))
        fold_f1_m.append(f1_score(f.y_true_name_m, f.y_pred_name_m, average="macro"))
    mean = lambda v: sum(v) / len(v)
    rows.append(dict(selector=sel, model=model, k=k,
                     acc=mean(fold_acc), acc_merged=mean(fold_acc_m),
                     macro_f1=mean(fold_f1), macro_f1_merged=mean(fold_f1_m),
                     n_classes=g.y_true_name.nunique(), n_classes_merged=g.y_true_name_m.nunique()))
    wrong = g[g.y_true_name != g.y_pred_name]
    within = wrong[wrong.y_true_name_m == wrong.y_pred_name_m]
    err_rows.append(dict(selector=sel, model=model, k=k, n_test=len(g), errors=len(wrong),
                         errors_within_pair=len(within), errors_after_merge=len(wrong) - len(within),
                         share_of_errors_within_pair=len(within) / max(len(wrong), 1)))

res = pd.DataFrame(rows).round(4)
err = pd.DataFrame(err_rows).round(4)
os.makedirs(a.out, exist_ok=True)
res.to_csv(f"{a.out}/coadread_merge.csv", index=False)
err.to_csv(f"{a.out}/coadread_merge_errors.csv", index=False)

show = (res.query("k in [20, 50, 100]")
        .sort_values(["selector", "model", "k"])
        [["selector", "model", "k", "acc", "acc_merged", "macro_f1", "macro_f1_merged"]])
print(f"merged {A} + {B} -> {MERGED}\n")
print(show.to_string(index=False))
print()
focus = err[(err.selector == "l1") & (err.model == "logreg_l1") & (err.k == 50)]
print("L1 / logreg_l1 / k=50, pooled over the 5 test folds:")
print(focus.to_string(index=False))
print(f"\nwrote {a.out}/coadread_merge.csv and coadread_merge_errors.csv")
