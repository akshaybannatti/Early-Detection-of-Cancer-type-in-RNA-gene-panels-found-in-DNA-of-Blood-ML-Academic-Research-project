"""Control for cptac_replication_genes.py: is the wider spread of ANOVA genes in CPTAC cohort-specific, or just
regression to the mean from selecting genes on a statistic in one dataset?

Any gene chosen for tight within-class spread (or high class separation) in one dataset looks worse in any other
dataset, including a held-out slice of the SAME cohort. This script measures that selection effect inside TCGA and
compares it with the CPTAC numbers computed by identical code.
  CPTAC reference   genes selected on ALL TCGA tumors (29 classes); measures compare CPTAC against TCGA.
  TCGA control      (repeated) draw a random TCGA subset B of the mapped 11 groups, as large as the CPTAC cohort and with
                    the TCGA group mix; select genes on everything else (A, 29 classes); measures compare B against A.
Measures (cancer type held fixed, 11 mapped groups, rank features as in cptac_eval.py):
  profile_r      Pearson r of the 11 group means, evaluation versus selection data
  eta2_ratio     eta-squared (share of variance explained by group) in the evaluation data / in the selection data
                 (eta-squared, not F: F grows with sample size, and the two cohorts differ in size)
  log_sd_ratio   log(pooled within-group sd in evaluation data / in selection data)
Gene sets: variance, anova, l1 (as in cptac_shift_genes.py); statistic = median over the set's genes.

DECLARED PRIMARY (before running): log_sd_ratio at k = 100, anova minus variance. The CPTAC value is compared with the
distribution over control repetitions. Above the whole control range -> the spread excess is specific to the CPTAC cohort;
inside the range -> consistent with a pure selection effect. SECONDARY: eta2_ratio, profile_r, l1, other k.
Descriptive; the control mimics sample size and class mix but cannot mimic differences in assay or sites.

    python src/cptac_selection_control.py --data-dir data/pancan --cptac data/cptac --out results_extra --reps 10
Writes <out>/cptac_selection_control_summary.csv and cptac_selection_control_contrasts.csv
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif

import common as C
import cptac_eval as E
from cptac_replication_genes import pooled_sd
from cptac_shift_genes import gene_sets

MEASURES = ("profile_r", "eta2_ratio", "log_sd_ratio")


def eta2(X, lab, groups):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = np.nan_to_num(f_classif(X, lab)[0])
    d1, d2 = len(groups) - 1, len(lab) - len(groups)
    return F * d1 / (F * d1 + d2)


def measures(Xs, gs, Xe, ge):
    gl = [g for g in sorted(E.GROUPS) if (gs == g).sum() > 1 and (ge == g).sum() > 1]
    sm, em = np.isin(gs, gl), np.isin(ge, gl)
    MS = np.vstack([Xs[gs == g].mean(0) for g in gl])
    ME = np.vstack([Xe[ge == g].mean(0) for g in gl])
    a, b = MS - MS.mean(0), ME - ME.mean(0)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    r = np.where(den > 1e-12, (a * b).sum(0) / np.maximum(den, 1e-12), 0.0)
    sdS, sdE = pooled_sd(Xs[sm], gs[sm], gl), pooled_sd(Xe[em], ge[em], gl)
    es, ee = eta2(Xs[sm], gs[sm], gl), eta2(Xe[em], ge[em], gl)
    return {"profile_r": r, "eta2_ratio": ee / np.maximum(es, 1e-9),
            "log_sd_ratio": np.log(np.maximum(sdE, 1e-9) / np.maximum(sdS, 1e-9))}


def set_medians(vals, sets, ks, source, rep):
    return [dict(source=source, rep=rep, measure=m, selection=s, k=k, median=float(np.median(v[o[:k]])))
            for m, v in vals.items() for s, o in sets.items() for k in ks if len(o) >= k]


def run_control(Xr, y, classes, Xcr, cgroups, ks, reps, seed, log=print):
    inv = {c: g for g, cs in E.GROUPS.items() for c in cs}
    tg = np.array([inv.get(c, "") for c in classes[y]])
    rows = set_medians(measures(Xr, tg, Xcr, cgroups), gene_sets(Xr, y, ks), ks, "cptac", -1)
    mapped = np.flatnonzero(tg != "")
    n_b = len(cgroups)
    for rep in range(reps):
        rng = np.random.default_rng(seed * 1000 + rep)
        B = np.concatenate([rng.choice(mapped[tg[mapped] == g],
                                       max(2, int(round((tg[mapped] == g).sum() * n_b / len(mapped)))), replace=False)
                            for g in sorted(set(tg[mapped]))])
        A = np.setdiff1d(np.arange(len(y)), B)
        rows += set_medians(measures(Xr[A], tg[A], Xr[B], tg[B]), gene_sets(Xr[A], y[A], ks), ks, "tcga_control", rep)
        log(f"control repetition {rep + 1}/{reps} done (|A|={len(A)}, |B|={len(B)})")
    return pd.DataFrame(rows)


def summarize(long):
    cp = long[long.source == "cptac"].set_index(["measure", "selection", "k"])["median"].rename("cptac")
    ct = long[long.source == "tcga_control"]
    st = ct.groupby(["measure", "selection", "k"])["median"].agg(control_mean="mean", control_sd="std",
                                                                 control_min="min", control_max="max")
    s = st.join(cp).reset_index()
    s["share_control_below_cptac"] = [float((ct[(ct.measure == m) & (ct.selection == se) & (ct.k == k)]["median"] < c).mean())
                                      for m, se, k, c in zip(s.measure, s.selection, s.k, s.cptac)]
    piv = ct.pivot_table(index=["measure", "k", "rep"], columns="selection", values="median")
    rows = []
    for (m, k), g in piv.groupby(level=[0, 1]):
        cpm = cp.xs(m, level=0).xs(k, level=1)
        for sel in ("anova", "l1"):
            if sel in g and "variance" in g and sel in cpm.index and "variance" in cpm.index:
                d = (g[sel] - g["variance"]).values
                est = float(cpm[sel] - cpm["variance"])
                rows.append(dict(measure=m, k=k, contrast=f"{sel} minus variance", cptac=est, control_mean=float(d.mean()),
                                 control_sd=float(d.std(ddof=1)) if len(d) > 1 else np.nan,
                                 control_min=float(d.min()), control_max=float(d.max()),
                                 share_control_below_cptac=float((d < est).mean()),
                                 primary=(m == "log_sd_ratio" and k == 100 and sel == "anova")))
    return s, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pancan")
    ap.add_argument("--cptac", default="data/cptac")
    ap.add_argument("--out", default="results_extra")
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100, 200])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    X, y, genes, classes = C.load_data(a.data_dir)
    Xc = np.load(f"{a.cptac}/X.npy")
    meta = pd.read_csv(f"{a.cptac}/meta.csv")
    keep = ~np.isnan(Xc).any(0)
    Xr, Xcr = E.rank_rows(X[:, keep]), E.rank_rows(Xc[:, keep])
    long = run_control(Xr, y, classes, Xcr, meta.cptac_class.values, a.ks, a.reps, a.seed,
                       log=lambda s: print(f"{s} ({(time.time() - t0) / 60:.1f} min)", flush=True))
    os.makedirs(a.out, exist_ok=True)
    s, con = summarize(long)
    s.round(5).to_csv(f"{a.out}/cptac_selection_control_summary.csv", index=False)
    con.round(5).to_csv(f"{a.out}/cptac_selection_control_contrasts.csv", index=False)
    for m in MEASURES:
        print(f"\n{m}: CPTAC value versus TCGA control (mean, sd and range over {a.reps} repetitions)")
        print(s[s.measure == m][["selection", "k", "cptac", "control_mean", "control_sd", "control_min", "control_max",
                                 "share_control_below_cptac"]].round(3).to_string(index=False))
    print("\ncontrasts versus variance-selected genes (primary flagged):")
    print(con.round(3).to_string(index=False))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
