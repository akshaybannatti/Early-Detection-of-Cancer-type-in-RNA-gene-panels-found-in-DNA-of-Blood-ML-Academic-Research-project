import sys, json
from pathlib import Path
import numpy as np, pandas as pd

TIME_WORDS = ("sec", "time", "elapsed", "runtime", "min_taken", "duration")
new, old = Path(sys.argv[1]), Path(sys.argv[2])
same = timing = changed = missing = 0
for f in sorted(list(new.rglob("*.csv")) + list(new.rglob("*.json"))):
    rel = f.relative_to(new); g = old / rel
    if not g.exists():
        print(f"MISSING IN OLD   {rel}"); missing += 1; continue
    if f.suffix == ".json":
        a, b = json.loads(f.read_text()), json.loads(g.read_text())
        if a == b: same += 1
        else: print(f"CHANGED (json)   {rel}"); changed += 1
        continue
    a, b = pd.read_csv(f), pd.read_csv(g)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        print(f"CHANGED (shape)  {rel}: {a.shape} vs {b.shape}"); changed += 1; continue
    bad, tcols = [], []
    for c in a.columns:
        is_time = any(w in c.lower() for w in TIME_WORDS)
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            ok = np.allclose(x.to_numpy(float), y.to_numpy(float), rtol=1e-6, atol=1e-8, equal_nan=True)
            d = np.nanmax(np.abs(x.to_numpy(float) - y.to_numpy(float))) if len(x) else 0
        else:
            ok = x.astype(str).equals(y.astype(str)); d = None
        if not ok:
            (tcols if is_time else bad).append((c, d))
    if bad:
        print(f"CHANGED          {rel}: " + ", ".join(f"{c} (max diff {d:.3g})" if d is not None else c for c, d in bad)); changed += 1
    elif tcols:
        timing += 1
    else:
        same += 1
print(f"\nidentical: {same}   timing-only: {timing}   changed: {changed}   missing in old: {missing}")
