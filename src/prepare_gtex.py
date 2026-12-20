"""Pull GTEx healthy-donor normal tissue (same Toil pipeline) for the organs that have a TCGA cancer type.

Writes <out>/X.npy (samples x genes, same gene columns/order as data/toil_prepared/genes.txt),
<out>/meta.csv (sample, site, detail, organ). Run after prepare_toil.py.
GTEx caveat: post-mortem tissue and different labs than TCGA, so a gap versus TCGA adjacent normals can come from
batch/preservation as well as from 'healthy vs adjacent-to-tumor'. The Toil recompute reduces, not removes, this.
"""
import argparse, gzip, os, time
import numpy as np, pandas as pd

ORGANS = ["breast", "kidney", "lung", "thyroid", "prostate", "liver", "colon", "stomach",
          "uterus", "bladder", "esophagus"]

def organ_of(site, cat):
    for text in (str(site).lower(), str(cat).lower()):
        for o in ORGANS:
            if o in text:
                return o
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/toil/expression_matrix_metadata.tsv.gz")
    ap.add_argument("--expr", default="data/toil/TcgaTargetGtex_rsem_gene_tpm.gz")
    ap.add_argument("--genes", default="data/toil_prepared/genes.txt")
    ap.add_argument("--out", default="data/toil_gtex")
    ap.add_argument("--chunk", type=int, default=1000)
    a = ap.parse_args()
    t0 = time.time()
    lab = pd.read_csv(a.labels, sep="\t", encoding="latin-1")
    g = lab[(lab["_study"] == "GTEX") & (lab["_sample_type"] == "Normal Tissue")].copy()
    print(f"GTEx normal tissue samples in labels: {len(g)}")
    print("\nGTEx _primary_site counts:\n", g["_primary_site"].value_counts().to_string())
    g["organ"] = [organ_of(s, c) for s, c in zip(g["_primary_site"], g["detailed_category"])]
    g = g[g["organ"].notna()].drop_duplicates("sample")
    print("\nkept for matching organs:\n", g.groupby(["organ", "_primary_site"]).size().to_string())

    genes = open(a.genes).read().split("\n")
    gset = set(genes)
    with gzip.open(a.expr, "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
    g = g[g["sample"].isin(set(header[1:]))]
    ids = list(g["sample"])
    print(f"\nreading {len(ids)} GTEx samples x {len(genes)} genes")
    parts = []
    for ch in pd.read_csv(a.expr, sep="\t", usecols=["sample"] + ids, dtype={i: np.float32 for i in ids},
                          index_col="sample", chunksize=a.chunk):
        parts.append(ch[ch.index.isin(gset)])
    G = pd.concat(parts)
    missing = gset - set(G.index)
    if missing:
        raise SystemExit(f"{len(missing)} panel genes missing from the expression file")
    X = np.ascontiguousarray(G.loc[genes, ids].to_numpy(dtype=np.float32).T)
    os.makedirs(a.out, exist_ok=True)
    np.save(f"{a.out}/X.npy", X)
    pd.DataFrame({"sample": g["sample"].values, "site": g["_primary_site"].values,
                  "detail": g["detailed_category"].values, "organ": g["organ"].values}).to_csv(f"{a.out}/meta.csv", index=False)
    print(f"saved X {X.shape} -> {a.out}   done in {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
