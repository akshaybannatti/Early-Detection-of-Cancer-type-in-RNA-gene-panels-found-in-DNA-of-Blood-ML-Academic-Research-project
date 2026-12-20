"""Time ONE outer fold of the panel sweep on a dataset, to estimate the full-grid cost before running it.

    python src/time_fold.py --data-dir data/pancan [--ks 10 100]

Runs fold 0 only, one job at a time, for both selectors and the given panel sizes, and prints seconds per cell,
plus a rough estimate of the full sweep (5 folds x 2 selectors x all sizes) with 4 parallel workers.
"""
import argparse
import time

import numpy as np

import common as C
from panel_sweep import run_cell

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=None)
ap.add_argument("--ks", type=int, nargs="+", default=[10, 100])
ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args()

X, y, genes, classes = C.load_data(a.data_dir)
print(f"data {X.shape}, {len(classes)} classes, smallest class {np.bincount(y).min()} samples")
tr, te = C.outer_folds(y, C.SEED)[0]
print(f"fold 0: {len(tr)} train / {len(te)} test")
cells, acc = {}, {}
for sel in ("anova", "l1"):
    for k in a.ks:
        t0 = time.time()
        m, _, _ = run_cell(0, tr, te, sel, k, X, y, genes, C.SEED)
        cells[(sel, k)] = time.time() - t0
        acc[(sel, k)] = {r["model"]: round(r["accuracy"], 4) for r in m}
        print(f"  {sel:5s} k={k:<4d} {cells[(sel, k)]:6.1f}s  acc {acc[(sel, k)]}", flush=True)
mean_cell = np.mean(list(cells.values()))
n_cells = 5 * 2 * len(C.PANEL_SIZES)
print(f"\nmean {mean_cell:.1f}s per cell; full sweep = {n_cells} cells "
      f"=> about {mean_cell * n_cells / a.workers / 60:.0f} min with {a.workers} workers")
