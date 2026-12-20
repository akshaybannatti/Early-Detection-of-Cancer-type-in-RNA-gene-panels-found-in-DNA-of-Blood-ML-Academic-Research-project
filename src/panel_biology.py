"""Gene-level biology of the minimal panels (tissue-of-origin classifier on TCGA tumors, Toil data).

For ANOVA and L1 panels of size k:
  * selection frequency of each gene across 5 training folds (stability)
  * a final panel fit on all tumors; for each panel gene, the cancer type where it is highest, with an effect size
    (mean in that type minus mean in all other tumors, divided by the pooled sd) and the runner-up type
  * overlap of the two selectors' panels
  * a sanity check against a short hand-written list of textbook tissue markers (not proof of anything:
    a panel can be accurate without containing the famous markers, and containing them does not validate it)
Gene symbols come from the NCBI file Homo_sapiens.gene_info.gz (Ensembl IDs sit in its dbXrefs column).
Without that file the script still runs and reports Ensembl IDs.
"""
import argparse, gzip, os, re, time
import numpy as np, pandas as pd
import multi_utils as M

KNOWN = {"NKX2-1": "lung/thyroid", "NAPSA": "lung", "SFTPB": "lung", "SFTPC": "lung", "TG": "thyroid", "TPO": "thyroid",
         "TSHR": "thyroid", "KLK3": "prostate", "KLK2": "prostate", "NKX3-1": "prostate", "ALB": "liver", "APOA1": "liver",
         "SERPINA1": "liver", "CDX2": "colon/rectum", "VIL1": "gut", "KRT20": "colon/urothelium", "GATA3": "breast/bladder",
         "ESR1": "breast", "PAX8": "kidney/thyroid/uterus", "UPK1B": "bladder", "UPK2": "bladder", "UPK3A": "bladder",
         "KRT5": "squamous", "TP63": "squamous", "MLANA": "melanoma", "PMEL": "melanoma", "GFAP": "brain", "OLIG2": "brain",
         "PGR": "breast/uterus", "MUC1": "epithelial", "CD19": "lymphoid", "PTPRC": "immune"}

def load_symbols(path, gene_ids):
    """Map gene ids to symbols using NCBI gene_info. Ensembl ids (ENSG..., version stripped) or Entrez ids (digits)."""
    if not path or not os.path.exists(path):
        return {g: g for g in gene_ids}, 0.0
    ens, ent = {}, {}
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        next(fh)
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            ent[p[1]] = p[2]
            m = re.search(r"Ensembl:(ENSG\d+)", p[5])
            if m:
                ens[m.group(1)] = p[2]
    out, hit = {}, 0
    for g in gene_ids:
        base = g.split(".")[0]
        s = ens.get(base) or ent.get(base)
        out[g] = s if s else g
        hit += s is not None
    return out, hit / max(len(gene_ids), 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="data/toil_prepared")
    ap.add_argument("--annotation", default="data/annotation/Homo_sapiens.gene_info.gz")
    ap.add_argument("--out", default="results_pancan")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    X, meta, genes = M.load_tumors(a.prep)
    y = meta["cancer"].values
    sym, frac = load_symbols(a.annotation, genes)
    if frac == 0:
        print("No annotation file found: reporting Ensembl ids. (See README: download Homo_sapiens.gene_info.gz.)")
    else:
        print(f"Gene symbols found for {frac:.1%} of {len(genes)} genes")
    classes = np.array(sorted(set(y)))

    sel, final = {}, {}
    for kind in ("anova", "l1"):
        cnt = np.zeros(X.shape[1], int)
        for tr, _ in M.folds(y, 5, a.seed):
            cnt[M.rank_genes_multi(X[tr], y[tr], kind)[:a.k]] += 1
        sel[kind] = cnt
        final[kind] = M.rank_genes_multi(X, y, kind)[:a.k]

    mu = np.vstack([X[y == c].mean(0) for c in classes])           # classes x genes
    sd = X.std(0) + 1e-6
    rows = []
    for kind in ("anova", "l1"):
        for rank, g in enumerate(final[kind], 1):
            m = mu[:, g]
            order = np.argsort(-m)
            best, runner = order[0], order[1]
            rest = X[y != classes[best], g].mean()
            rows.append(dict(selector=kind, rank=rank, gene_id=genes[g], symbol=sym[genes[g]],
                             folds_selected=int(sel[kind][g]), top_cancer=classes[best],
                             effect=(m[best] - rest) / sd[g], second_cancer=classes[runner],
                             known_marker=KNOWN.get(sym[genes[g]], "")))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "panel_biology.csv"), index=False)

    stab = []
    for kind in ("anova", "l1"):
        c = sel[kind]
        stab.append(dict(selector=kind, k=a.k, in_all_5_folds=int((c == 5).sum()), in_ge3_folds=int((c >= 3).sum()),
                         in_any_fold=int((c >= 1).sum())))
    stab = pd.DataFrame(stab)
    fa, fl = set(final["anova"]), set(final["l1"])
    stab["final_panel_overlap_with_other"] = len(fa & fl)
    stab.to_csv(os.path.join(a.out, "panel_biology_stability.csv"), index=False)

    # how many cancer types does each panel "cover" as top cancer of at least one gene
    cov = df.groupby("selector").top_cancer.nunique().to_dict()
    kn = df[df.known_marker != ""].groupby("selector").symbol.apply(lambda s: sorted(set(s))).to_dict()

    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    print("\nStability across 5 training folds:\n", stab.to_string(index=False))
    print(f"\nCancer types that are the top type of >=1 panel gene (of {len(classes)}): {cov}")
    print(f"Textbook markers found in the final panels: {kn if kn else 'none'}")
    for kind in ("l1", "anova"):
        d = df[df.selector == kind].head(20)
        print(f"\nTop 20 genes, {kind.upper()} panel (k={a.k}):\n",
              d[["rank", "symbol", "folds_selected", "top_cancer", "effect", "second_cancer", "known_marker"]]
              .round(2).to_string(index=False))
    print(f"\nDone in {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
