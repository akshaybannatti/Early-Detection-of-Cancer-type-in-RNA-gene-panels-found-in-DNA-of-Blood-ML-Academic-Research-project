"""Make fake data in the same format as the real dataset, ONLY for testing the code.

    python src/make_synthetic.py --out /tmp/fake_raw --genes 3000
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--genes", type=int, default=3000)
a = p.parse_args()

counts = {"BRCA": 300, "KIRC": 146, "LUAD": 141, "PRAD": 136, "COAD": 78}
w = np.array(list(counts.values()), dtype=float)
X, y = make_classification(n_samples=801, n_features=a.genes, n_informative=40,
                           n_redundant=20, n_classes=5, n_clusters_per_class=1,
                           weights=w / w.sum(), class_sep=1.5, flip_y=0.01, random_state=0)
names = list(counts)
idx = [f"sample_{i}" for i in range(801)]
out = Path(a.out) / "fake"
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(X, index=idx, columns=[f"gene_{i}" for i in range(a.genes)]).to_csv(out / "data.csv")
pd.DataFrame({"Class": [names[i] for i in y]}, index=idx).to_csv(out / "labels.csv")
print("wrote", out)
