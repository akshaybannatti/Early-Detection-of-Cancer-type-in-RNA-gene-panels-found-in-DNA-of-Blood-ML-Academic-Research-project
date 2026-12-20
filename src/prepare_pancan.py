"""Load the TCGA pan-cancer (Project Cognoma) files, align them, report basic facts, and cache them.

    python src/prepare_pancan.py [--dir data/pancan] [--min-class 50]

Reads  data/pancan/expression-matrix.tsv.bz2  (rows = samples, columns = Entrez gene IDs)
       data/pancan/samples.tsv                (one row per sample; 'acronym' = cancer type)
Writes data/pancan/X_float32.npy, genes.txt, labels.csv  (fast to reload; nothing is modified in place)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="data/pancan")
ap.add_argument("--min-class", type=int, default=50, help="report classes below this many samples")
a = ap.parse_args()

t0 = time.time()
print("reading expression (this can take 1-2 minutes) ...")
expr = pd.read_csv(os.path.join(a.dir, "expression-matrix.tsv.bz2"), sep="\t", index_col=0,
                   dtype={"sample_id": str}).astype(np.float32)
print(f"  expression: {expr.shape[0]} samples x {expr.shape[1]} genes  ({time.time() - t0:.0f}s)")

samples = pd.read_csv(os.path.join(a.dir, "samples.tsv"), sep="\t", index_col=0, low_memory=False)
print(f"  samples.tsv: {samples.shape[0]} rows, {samples.shape[1]} columns")

common = expr.index.intersection(samples.index)
print(f"  samples in both files: {len(common)} (expression {len(expr)}, labels {len(samples)})")
expr, samples = expr.loc[common], samples.loc[common]

y = samples["acronym"]
print(f"\nmissing cancer type: {y.isna().sum()}")
keep = y.notna()
expr, y = expr[keep], y[keep]

counts = y.value_counts()
print(f"\n{len(counts)} cancer types; class counts:")
print(counts.to_string())
small = counts[counts < a.min_class]
if len(small):
    print(f"\nclasses with < {a.min_class} samples (consider dropping or merging): {list(small.index)}")

v = expr.to_numpy()
print("\nvalue summary (to tell raw counts from log scale):")
print(f"  min {np.nanmin(v):.3f}  median {np.nanmedian(v):.3f}  mean {np.nanmean(v):.3f}  "
      f"99th pct {np.nanpercentile(v, 99):.3f}  max {np.nanmax(v):.3f}")
print(f"  NaN cells: {int(np.isnan(v).sum())}  ({np.isnan(v).mean() * 100:.3f}%)")
print(f"  genes with zero variance: {int((np.nanstd(v, axis=0) == 0).sum())}")
print(f"  in-memory size as float32: {v.nbytes / 1e9:.2f} GB")

np.save(os.path.join(a.dir, "X_float32.npy"), v)
with open(os.path.join(a.dir, "genes.txt"), "w") as f:
    f.write("\n".join(map(str, expr.columns)))
pd.DataFrame({"sample_id": expr.index, "label": y.values}).to_csv(os.path.join(a.dir, "labels.csv"), index=False)
print(f"\nsaved cache to {a.dir} (X_float32.npy, genes.txt, labels.csv). total {time.time() - t0:.0f}s")
