"""Step 2 of the second-cohort check: build an expression matrix for CPTAC tumors aligned to the TCGA gene columns.

  * picks ONE open STAR-counts primary-tumor file per patient, keeping only sites that map to a TCGA class
    (the mapping below was fixed before any model saw this data)
  * downloads them from the GDC in batches (streamed, parsed, then discarded; finished batches are cached)
  * keeps log2(TPM + 1), maps Ensembl ids to the Entrez ids used by data/pancan via NCBI gene_info

    python src/cptac_build.py --dry-run          # counts and download size only, nothing downloaded
    python src/cptac_build.py                    # download + build   (resumable: rerun after an interruption)
Writes data/cptac/X.npy (patients x TCGA genes, NaN where a gene has no Ensembl mapping), meta.csv, coverage.txt
"""
import argparse
import gzip
import io
import json
import os
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

DATA_URL = "https://api.gdc.cancer.gov/data"
HEAD_NECK = {"Base of tongue", "Floor of mouth", "Gum", "Larynx", "Lip", "Oropharynx", "Tonsil",
             "Other and ill-defined sites", "Other and ill-defined sites in lip, oral cavity and pharynx",
             "Other and unspecified parts of mouth", "Other and unspecified parts of tongue"}


def tcga_class(site, disease):
    """CPTAC primary site / disease type -> TCGA class set (fixed in advance; None = not used)."""
    if site == "Breast":
        return "BRCA"
    if site == "Colon":
        return "COAD"
    if site == "Brain" and disease == "Gliomas":
        return "GBM/LGG"
    if site == "Bronchus and lung":
        return {"Adenomas and Adenocarcinomas": "LUAD", "Squamous Cell Neoplasms": "LUSC"}.get(disease)
    if site == "Kidney" and disease == "Adenomas and Adenocarcinomas":
        return "KIRC"
    if site == "Pancreas":
        return "PAAD"
    if site == "Skin" and disease == "Nevi and Melanomas":
        return "SKCM"
    if site == "Stomach":
        return "STAD"
    if site == "Uterus, NOS" and disease == "Adenomas and Adenocarcinomas":
        return "UCEC"
    if site in HEAD_NECK and disease == "Squamous Cell Neoplasms":
        return "HNSC"
    return None


def select(manifest):
    d = pd.DataFrame(json.load(open(manifest)))
    d = d[(d.workflow == "STAR - Counts") & (d.access == "open") & (d.sample_type == "Primary Tumor")
          & (d.n_samples == 1)].copy()
    d["cptac_class"] = [tcga_class(s, x) for s, x in zip(d.site, d.disease)]
    d = d[d.cptac_class.notna()].sort_values("file_id").drop_duplicates("case")
    return d.reset_index(drop=True)


def ensembl_to_entrez(path, genes):
    keep = set(genes)
    e2g = {}
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if p[1] in keep:
                for e in re.findall(r"Ensembl:(ENSG\d+)", p[5]):
                    e2g.setdefault(e, set()).add(p[1])
    g2e = {}
    for e, gs in e2g.items():
        for g in gs:
            g2e.setdefault(g, set()).add(e)
    ambiguous = {g for g, es in g2e.items() if len(es) > 1}          # one Entrez id, several Ensembl ids
    out = {e: next(iter(gs)) for e, gs in e2g.items() if len(gs) == 1 and next(iter(gs)) not in ambiguous}
    return out, len(ambiguous)


def parse_one(raw, ens2col, n_genes):
    df = pd.read_csv(io.BytesIO(raw), sep="\t", comment="#", usecols=["gene_id", "tpm_unstranded"])
    df = df[df.gene_id.str.startswith("ENSG")]
    df["e"] = df.gene_id.str.split(".").str[0]
    df = df.drop_duplicates("e")
    v = np.full(n_genes, np.nan, dtype=np.float32)
    cols = df.e.map(ens2col)
    ok = cols.notna().values
    v[cols[ok].astype(int).values] = np.log2(df.tpm_unstranded.values[ok] + 1).astype(np.float32)
    return v


def fetch(ids, tries=3):
    body = json.dumps({"ids": list(ids)}).encode()
    for t in range(tries):
        try:
            req = urllib.request.Request(DATA_URL, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f"   download problem ({e}); retry {t + 1}/{tries}", flush=True)
            time.sleep(5 * (t + 1))
    sys.exit("Download failed repeatedly. Check the connection and rerun (finished batches are cached).")


def batch_vectors(ids, blob, ens2col, n_genes):
    out = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile() or "MANIFEST" in m.name:
                    continue
                fid = m.name.split("/")[0]
                out[fid] = parse_one(tf.extractfile(m).read(), ens2col, n_genes)
    except tarfile.ReadError:                                  # a single-file request returns the file itself
        out[ids[0]] = parse_one(blob, ens2col, n_genes)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/cptac/manifest.json")
    ap.add_argument("--genes", default="data/pancan/genes.txt")
    ap.add_argument("--annotation", default="data/annotation/Homo_sapiens.gene_info.gz")
    ap.add_argument("--out", default="data/cptac")
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    sel = select(a.manifest)
    print(f"{len(sel)} patients selected (one open primary-tumor file each); about "
          f"{sel['size'].sum() / 1e9:.1f} GB to download")
    print(sel.groupby("cptac_class").size().to_string())
    if a.dry_run:
        return
    genes = open(a.genes).read().split("\n")                    # same parsing as common._load_pancan
    ens2ent, n_amb = ensembl_to_entrez(a.annotation, genes)
    col = {g: i for i, g in enumerate(genes)}
    ens2col = {e: col[g] for e, g in ens2ent.items()}
    print(f"{len(ens2col)} Ensembl ids map to {len(set(ens2ent.values()))} of {len(genes)} TCGA genes "
          f"({n_amb} Entrez ids dropped as ambiguous)")
    cache = f"{a.out}/cache"
    os.makedirs(cache, exist_ok=True)
    ids = sel.file_id.tolist()
    t0 = time.time()
    for b in range(0, len(ids), a.batch):
        path = f"{cache}/batch_{b // a.batch:04d}.npz"
        if os.path.exists(path):
            continue
        chunk = ids[b:b + a.batch]
        vecs = batch_vectors(chunk, fetch(chunk), ens2col, len(genes))
        missing = [i for i in chunk if i not in vecs]
        if missing:
            sys.exit(f"{len(missing)} files missing from batch {b // a.batch}, e.g. {missing[:2]}")
        np.savez(path, ids=np.array(chunk), X=np.vstack([vecs[i] for i in chunk]))
        print(f"batch {b // a.batch + 1}/{-(-len(ids) // a.batch)} done, {(time.time() - t0) / 60:.1f} min", flush=True)
    parts = [np.load(f"{cache}/batch_{i:04d}.npz") for i in range(-(-len(ids) // a.batch))]
    X = np.vstack([p["X"] for p in parts])
    got = np.concatenate([p["ids"] for p in parts]).tolist()
    assert got == ids, "cache does not match the current selection; delete data/cptac/cache and rerun"
    np.save(f"{a.out}/X.npy", X)
    sel.drop(columns=["name", "workflow", "access", "sample_type", "n_samples"]).to_csv(f"{a.out}/meta.csv", index=False)
    have = ~np.isnan(X).all(0)
    msg = (f"X {X.shape}; {have.sum()} of {len(genes)} TCGA genes have values in CPTAC "
           f"({have.mean():.1%}); NaN cells {np.isnan(X[:, have]).mean():.4f} among those genes")
    open(f"{a.out}/coverage.txt", "w").write(msg + "\n")
    print(msg)


if __name__ == "__main__":
    main()
