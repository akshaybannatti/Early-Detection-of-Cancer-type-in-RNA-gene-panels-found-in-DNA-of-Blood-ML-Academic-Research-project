"""Mean and sd of the headline accuracies over several CV seeds.

Seed 42 is the frozen run in --base (results_pancan). The other seeds come from run_seeds.sh, which runs
panel_sweep.py with a different --seed (different outer/inner fold splits, different classifier seeds).

    python src/seed_summary.py --base results_pancan --seeds-dir results_extra/seeds --out results_extra

Writes  <out>/multiseed_summary.csv   (selector, model, k: mean, sd, min, max over seeds, plus n_seeds)
        <out>/multiseed_l1_minus_anova.csv  (paired L1 - ANOVA accuracy gap per seed, logreg_l1)
"""
import argparse
import glob
import os
import re

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="results_pancan")
ap.add_argument("--base-seed", type=int, default=42)
ap.add_argument("--seeds-dir", default="results_extra/seeds")
ap.add_argument("--out", default="results_extra")
ap.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50, 100])
a = ap.parse_args()

frames = [pd.read_csv(f"{a.base}/panel_sweep_metrics.csv").assign(seed=a.base_seed)]
for path in sorted(glob.glob(f"{a.seeds_dir}/panel_sweep_metrics_seed*.csv")):
    seed = int(re.search(r"_seed(\d+)\.csv$", path).group(1))
    frames.append(pd.read_csv(path).assign(seed=seed))
m = pd.concat(frames)
m = m[m.k.isin(a.ks)]
seeds = sorted(int(s) for s in m.seed.unique())
print("seeds used:", seeds)

per_seed = m.groupby(["seed", "selector", "model", "k"])[["accuracy", "macro_f1"]].mean().reset_index()

rows = []
for (sel, model, k), g in per_seed.groupby(["selector", "model", "k"]):
    rows.append(dict(selector=sel, model=model, k=k, n_seeds=len(g),
                     acc_mean=g.accuracy.mean(), acc_sd=g.accuracy.std(ddof=1),
                     acc_min=g.accuracy.min(), acc_max=g.accuracy.max(),
                     f1_mean=g.macro_f1.mean(), f1_sd=g.macro_f1.std(ddof=1)))
summ = pd.DataFrame(rows).round(4)

lr = per_seed[per_seed.model == "logreg_l1"].pivot_table(index=["seed", "k"], columns="selector", values="accuracy")
lr["l1_minus_anova"] = lr["l1"] - lr["anova"]
gap = lr.reset_index().groupby("k").l1_minus_anova.agg(["mean", "std", "min", "max"]).round(4)

os.makedirs(a.out, exist_ok=True)
summ.to_csv(f"{a.out}/multiseed_summary.csv", index=False)
gap.to_csv(f"{a.out}/multiseed_l1_minus_anova.csv")

print("\naccuracy, mean +/- sd over seeds (each seed = mean over its 5 outer folds):")
show = summ.copy()
show["acc"] = show.acc_mean.map("{:.4f}".format) + " +/- " + show.acc_sd.map("{:.4f}".format)
print(show.pivot(index=["selector", "model"], columns="k", values="acc").to_string())
print("\nL1 minus ANOVA accuracy gap (logreg_l1), over seeds:")
print(gap.to_string())
print(f"\nwrote {a.out}/multiseed_summary.csv and multiseed_l1_minus_anova.csv")
