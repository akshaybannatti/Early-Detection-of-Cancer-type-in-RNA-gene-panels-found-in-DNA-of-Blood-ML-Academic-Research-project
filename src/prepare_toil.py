"""Build a tumor-vs-normal matrix from the UCSC Toil recompute (TCGA + GTEx + TARGET, one pipeline).

Keeps ONLY TCGA 'Primary Tumor' and 'Solid Tissue Normal' samples, so tumors and normals went
through exactly the same processing (no pipeline/batch shortcut). GTEx and TARGET samples are dropped.

Input : labels file (expression_matrix_metadata.tsv.gz) and the TPM matrix (genes x samples, log2(TPM+0.001)).
Output: <out>/X.npy (samples x genes, float32), meta.csv, genes.txt
Genes are kept by variance (top --n-genes); this uses no labels, so it cannot leak the answer.
"""
import argparse, gzip, time
import numpy as np, pandas as pd

TUMOR, NORMAL = "Primary Tumor", "Solid Tissue Normal"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/toil/expression_matrix_metadata.tsv.gz")
    ap.add_argument("--expr", default="data/toil/TcgaTargetGtex_rsem_gene_tpm.gz")
    ap.add_argument("--out", default="data/toil_prepared")
    ap.add_argument("--n-genes", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=1000)
    a = ap.parse_args()
    t0 = time.time()

    lab = pd.read_csv(a.labels, sep="\t", encoding="latin-1")   # file has a non-UTF8 byte
    print("label columns:", list(lab.columns))
    print("\nsample counts by study and sample type:")
    print(pd.crosstab(lab["_study"], lab["_sample_type"]).to_string())
    sel = lab[(lab["_study"] == "TCGA") & lab["_sample_type"].isin([TUMOR, NORMAL])].copy()
    sel = sel.drop_duplicates("sample")
    print(f"\nkept TCGA tumor/normal samples: {len(sel)}  (normals: {(sel['_sample_type']==NORMAL).sum()})")

    with gzip.open(a.expr, "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
    ids_in_file = set(header[1:])
    sel = sel[sel["sample"].isin(ids_in_file)]
    print(f"of those, present in the expression file: {len(sel)}")
    # sanity: suffix -01 = primary tumor, -11 = solid tissue normal
    suf = sel["sample"].str[13:15]
    print("barcode suffix vs label:\n", pd.crosstab(suf, sel["_sample_type"]).to_string())

    ids = list(sel["sample"])
    dtypes = {i: np.float32 for i in ids}
    parts, genes = [], []
    n = 0
    for ch in pd.read_csv(a.expr, sep="\t", usecols=["sample"] + ids, dtype=dtypes,
                          index_col="sample", chunksize=a.chunk):
        parts.append(ch[ids].to_numpy(dtype=np.float32))
        genes.extend(ch.index.tolist())
        n += len(ch)
        print(f"  read {n} genes  ({time.time()-t0:.0f}s)", flush=True)
    G = np.vstack(parts)                       # genes x samples
    del parts
    print("matrix genes x samples:", G.shape, " min/median/max:",
          float(G.min()), float(np.median(G[:, :200])), float(G.max()))
    if G.max() > 60:                           # not log-scale yet
        print("values look like raw TPM/counts -> applying log2(x+1)")
        G = np.log2(G + 1).astype(np.float32)

    var = G.var(axis=1)
    keep = np.sort(np.argsort(-var, kind="stable")[: a.n_genes])
    X = np.ascontiguousarray(G[keep].T)        # samples x genes
    genes = np.array(genes)[keep]
    meta = pd.DataFrame({
        "sample": sel["sample"].values,
        "patient_id": sel["sample"].str[:12].values,
        "cancer": sel["detailed_category"].values,
        "sample_type": sel["_sample_type"].values,
        "y": (sel["_sample_type"] == TUMOR).astype(int).values,   # 1 = tumor, 0 = normal
    })
    import os; os.makedirs(a.out, exist_ok=True)
    np.save(f"{a.out}/X.npy", X)
    meta.to_csv(f"{a.out}/meta.csv", index=False)
    open(f"{a.out}/genes.txt", "w").write("\n".join(genes))
    nn = meta[meta.y == 0].groupby("cancer").patient_id.nunique().sort_values(ascending=False)
    print("\nnormal patients per cancer type:\n", nn.to_string())
    print(f"\nsaved X {X.shape} -> {a.out}   done in {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
