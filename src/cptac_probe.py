"""Step 1 of the second-cohort check: ask the GDC what CPTAC RNA-seq exists, WITHOUT downloading any expression.

Sends one small metadata query to the public GDC API (standard library only) and prints counts of files by
project, workflow, access level (open vs controlled), sample type and primary site. Saves the file list so the
next step can download only open, primary-tumor STAR files.

    python src/cptac_probe.py --out data/cptac
Writes <out>/manifest.json
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections import Counter

URL = "https://api.gdc.cancer.gov/files"
FIELDS = ["file_id", "file_name", "file_size", "access", "data_type", "analysis.workflow_type",
          "cases.case_id", "cases.submitter_id", "cases.project.project_id", "cases.primary_site",
          "cases.disease_type", "cases.samples.sample_type", "cases.samples.submitter_id"]


def query(projects, size=5000):
    flt = {"op": "and", "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": projects}},
        {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}}]}
    body = json.dumps({"filters": flt, "fields": ",".join(FIELDS), "format": "JSON", "size": size}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)


def summarize(hits):
    rows = []
    for h in hits:
        cases = h.get("cases") or [{}]
        c = cases[0]
        samples = c.get("samples") or [{}]
        rows.append(dict(file_id=h.get("file_id"), name=h.get("file_name"), size=h.get("file_size"),
                         access=h.get("access"), workflow=(h.get("analysis") or {}).get("workflow_type"),
                         project=(c.get("project") or {}).get("project_id"),
                         site=c.get("primary_site"), disease=c.get("disease_type"),
                         sample_type=samples[0].get("sample_type"), n_samples=len(samples),
                         case=c.get("submitter_id")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/cptac")
    ap.add_argument("--projects", nargs="+", default=["CPTAC-3", "CPTAC-2"])
    a = ap.parse_args()
    try:
        resp = query(a.projects)
    except (urllib.error.URLError, TimeoutError) as e:
        sys.exit(f"Could not reach the GDC API: {e}\nCheck the internet connection / VPN and try again.")
    hits = resp["data"]["hits"]
    total = resp["data"]["pagination"]["total"]
    rows = summarize(hits)
    print(f"GDC returned {len(rows)} of {total} matching files for {a.projects}\n")
    for key in ("project", "workflow", "access", "sample_type"):
        print(f"by {key}:")
        for k, v in Counter(r[key] for r in rows).most_common():
            print(f"   {str(k):45s} {v}")
        print()
    tum = [r for r in rows if r["workflow"] == "STAR - Counts" and r["access"] == "open"
           and r["sample_type"] == "Primary Tumor" and r["n_samples"] == 1]
    print(f"OPEN, STAR - Counts, Primary Tumor, one sample per file: {len(tum)} files")
    print("by project and primary site:")
    for (p, s), v in sorted(Counter((r["project"], r["site"]) for r in tum).items()):
        print(f"   {p:10s} {str(s):40s} {v}")
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/manifest.json", "w") as f:
        json.dump(rows, f)
    print(f"\nwrote {a.out}/manifest.json ({len(rows)} files)")


if __name__ == "__main__":
    main()
