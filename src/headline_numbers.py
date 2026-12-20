"""Print the headline numbers quoted in the write-up, each next to the file it comes from.

Reads existing result files only (no model is fit). Also writes results_extra/headline_numbers.txt.
Run: python src/headline_numbers.py --results results_pancan --extra results_extra
A section that cannot find what it expects says why, and the run goes on.
"""
import argparse
import os

import pandas as pd

LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def show(df, cols=None, indent="  "):
    d = df if cols is None else df[[c for c in cols if c in df.columns]]
    for line in d.to_string(index=False, float_format=lambda x: f"{x:.4f}").split("\n"):
        say(indent + line)


def load(path):
    if not os.path.exists(path):
        say(f"  MISSING FILE: {path}")
        return None
    return pd.read_csv(path)


def find(series, *names):
    """Value in the series equal to (else containing) one of the names, ignoring case."""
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


def tcga_sweep(res, extra):
    say("1. TCGA nested CV (frozen sweep)")
    say("   sources: panel_sweep_predictions.csv, baseline_top2000_predictions.csv, "
        "baselines_top2000_per_fold.csv, baseline_top2000_per_class.csv, pair_panels_min_size.csv")
    pred = load(f"{res}/panel_sweep_predictions.csv")
    bp = load(f"{extra}/baseline_top2000_predictions.csv")
    bf = load(f"{res}/baselines_top2000_per_fold.csv")
    if pred is None:
        return
    pred["ok"] = pred["y_true"] == pred["y_pred"]
    pooled = (pred.groupby(["selector", "model", "k"])["ok"]
              .agg(acc="mean", n="size", right="sum").reset_index())
    pooled["errors"] = pooled["n"] - pooled["right"]
    ref = None
    if bp is not None:
        ref = float((bp["y_true_name"] == bp["y_pred_name"]).mean())
        say(f"   top-2000 variance-gene linear SVM, pooled outer-test accuracy (C=0.1 refit): {ref:.4f}")
    if bf is not None:
        say("   same baseline, mean of the five fold accuracies by model (C tuned per fold):")
        show(bf.groupby("model")["accuracy"].mean().reset_index(), indent="     ")
    sub = pooled[pooled["k"].isin([50, 100])].copy()
    if ref:
        sub["share_of_top2000"] = sub["acc"] / ref
    say("   pooled accuracy by selector/model at k=50 and 100:")
    show(sub[[c for c in sub.columns if c != "right"]], indent="     ")

    sel = find(pred["selector"], "l1")
    mod = find(pred["model"], "logreg_l1", "logreg", "logistic")
    say(f"   COAD/READ below uses selector={sel!r}, model={mod!r}")
    for k in (50, 100):
        d = pred[(pred["selector"] == sel) & (pred["model"] == mod) & (pred["k"] == k)]
        t, p = d["y_true_name"], d["y_pred_name"]
        coad, read = find(t, "COAD"), find(t, "READ")
        n_read, n_coad = int((t == read).sum()), int((t == coad).sum())
        r2c = int(((t == read) & (p == coad)).sum())
        c2r = int(((t == coad) & (p == read)).sum())
        r2r = int(((t == read) & (p == read)).sum())
        errs = int((t != p).sum())
        say(f"   k={k}: READ n={n_read}, called COAD {r2c / n_read:.3f}, recall {r2r / n_read:.3f}; "
            f"COAD n={n_coad}, called READ {c2r / n_coad:.3f}; "
            f"pair errors {r2c + c2r} of {errs} ({(r2c + c2r) / errs:.3f} of errors, "
            f"{(n_read + n_coad) / len(d):.3f} of samples)")
    pc = load(f"{extra}/baseline_top2000_per_class.csv")
    if pc is not None:
        say("   top-2000 baseline, per class:")
        show(pc[pc["cls"].astype(str).str.contains("READ|COAD")], indent="     ")
    pp = load(f"{res}/pair_panels_min_size.csv")
    if pp is not None:
        names = pp["pair"].astype(str)
        say("   COAD vs READ pair-specific panels:")
        show(pp[names.str.contains("COAD") & names.str.contains("READ")], indent="     ")


def cptac_eval(extra):
    say("2. CPTAC-3 external cohort, no adaptation")
    for name in ("cptac_eval_summary.csv", "cptac_size_control.csv", "cptac_robust_summary.csv"):
        say(f"   source: {name}")
        d = load(f"{extra}/{name}")
        if d is None:
            continue
        if "scaling" in d.columns:
            d = d[d["scaling"].astype(str).str.contains("tcga")]
        if "harmonization" in d.columns:
            d = d[d["harmonization"].astype(str) == "rank"]
        sub = d[d["k"].isin([50, 100, 2000])]
        show(sub if len(sub) else d.head(40), indent="     ")


def cptac_adapt(extra):
    say("3. Recovery on the same held-out CPTAC patients   source: cptac_adapt_summary.csv (mean of repeats)")
    d = load(f"{extra}/cptac_adapt_summary.csv")
    if d is None:
        return
    say(f"   panels: {sorted(d['panel'].astype(str).unique())}")
    say(f"   strategies: {sorted(d['strategy'].astype(str).unique())}")
    d["n_test"] = d["n_test"].astype(int)
    keep = d["n_per_class"].isna() | d["n_per_class"].isin([0, 20])
    show(d[keep], cols=["panel", "strategy", "n_per_class", "accuracy_mean", "accuracy_sd", "n_test"],
         indent="   ")


EXT = [("4. Panel size versus gene selection", "cptac_size_control_paired.csv"),
       ("5. Gene-set replication contrasts", "cptac_replication_genes_contrasts.csv"),
       ("6. Selection control contrasts", "cptac_selection_control_contrasts.csv"),
       ("7. Moderated selector contrasts", "cptac_moderated_selector_paired.csv"),
       ("8. Harmonization contrasts", "cptac_robust_paired.csv")]


def extensions(extra):
    for title, name in EXT:
        say(f"{title}   source: {name}")
        d = load(f"{extra}/{name}")
        if d is None:
            continue
        if "primary" in d.columns:
            m = d["primary"].astype(str).str.lower().isin(["true", "1"])
            say(f"   {int(m.sum())} declared-primary row(s) of {len(d)}:")
            show(d[m] if m.any() else d.head(20), indent="   ")
        else:
            if "harmonization" in d.columns:
                d = d[d["harmonization"].astype(str) == "rank"]
            say(f"   no primary flag; first 25 of {len(d)} rows (rank harmonization only):")
            show(d.head(25), indent="   ")
        say()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_pancan")
    ap.add_argument("--extra", default="results_extra")
    a = ap.parse_args()
    steps = (lambda: tcga_sweep(a.results, a.extra), lambda: cptac_eval(a.extra),
             lambda: cptac_adapt(a.extra), lambda: extensions(a.extra))
    for step in steps:
        try:
            step()
        except Exception as e:
            say(f"   STEP FAILED: {type(e).__name__}: {e}")
        say()
    out = os.path.join(a.extra, "headline_numbers.txt")
    with open(out, "w") as f:
        f.write("\n".join(LINES) + "\n")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
