"""
Fix script: parse PyTraceBugs pickle files, download PyPIBugs and ETH Py150k correctly.
Runs after stage1_download.py — assumes BugsInPy and QuixBugs already downloaded fine.
"""

import os
import json
import pickle
import zipfile
import requests
import pandas as pd
from pathlib import Path

BASE   = Path.home() / "code_review_project" / "data"
TRAIN  = BASE / "train_sources"

print("=" * 60)
print("FIXING DATASETS")
print("=" * 60)

# ── 1. Parse PyTraceBugs pickle files ───────────────────────
print("\n[1/3] Parsing PyTraceBugs pickle files...")

ptb_dir = TRAIN / "pytracebugs"
# Find the extracted folder from the GitHub zip
extracted = list(ptb_dir.glob("pytracebugs-master"))
if not extracted:
    extracted = list(ptb_dir.glob("pytracebugs*"))
extracted = [x for x in extracted if x.is_dir()]

if not extracted:
    print(f"  ERROR: No extracted folder found in {ptb_dir}")
    print(f"  Contents: {list(ptb_dir.iterdir())}")
else:
    repo_dir = extracted[0]
    print(f"  Found extracted folder: {repo_dir}")
    print(f"  Contents: {[x.name for x in repo_dir.iterdir()]}")

    # Find pickle files
    pickle_files = list(repo_dir.rglob("*.pkl")) + list(repo_dir.rglob("*.pickle"))
    print(f"  Found pickle files: {[p.name for p in pickle_files]}")

    buggy_rows  = []
    stable_rows = []

    for pkl_path in pickle_files:
        try:
            df = pd.read_pickle(pkl_path)
            print(f"  {pkl_path.name}: {len(df)} rows, columns: {list(df.columns)}")

            is_buggy  = "buggy"  in str(pkl_path).lower()
            is_stable = "stable" in str(pkl_path).lower() or "correct" in str(pkl_path).lower()

            for _, row in df.iterrows():
                before = row.get("before_merge", row.get("buggy_code", row.get("code", "")))
                after  = row.get("after_merge",  row.get("fixed_code", row.get("fix",  "")))
                repo   = row.get("repo", row.get("repository", "unknown"))
                fname  = row.get("filename", "unknown")

                if is_stable or (before == after) or (not after and before):
                    stable_rows.append({
                        "code": str(before) if before else "",
                        "repo": str(repo),
                        "filename": str(fname),
                        "source": "pytracebugs_stable"
                    })
                elif before and after and before != after:
                    buggy_rows.append({
                        "before": str(before),
                        "after":  str(after),
                        "repo":   str(repo),
                        "filename": str(fname),
                    })

        except Exception as e:
            print(f"  ERROR reading {pkl_path.name}: {e}")
            try:
                with open(pkl_path, "rb") as f:
                    obj = pickle.load(f)
                print(f"  Raw type: {type(obj)}")
                if hasattr(obj, "keys"):
                    print(f"  Keys: {list(obj.keys())[:10]}")
            except Exception as e2:
                print(f"  Cannot inspect: {e2}")

    print(f"\n  Parsed {len(buggy_rows)} buggy pairs")
    print(f"  Parsed {len(stable_rows)} stable (clean) snippets")

    if buggy_rows:
        out_path = ptb_dir / "buggy_pairs.jsonl"
        with open(out_path, "w") as f:
            for r in buggy_rows:
                f.write(json.dumps(r) + "\n")
        print(f"  Saved -> pytracebugs/buggy_pairs.jsonl")

    if stable_rows:
        out_path = ptb_dir / "stable_snippets.jsonl"
        with open(out_path, "w") as f:
            for r in stable_rows:
                f.write(json.dumps(r) + "\n")
        print(f"  Saved -> pytracebugs/stable_snippets.jsonl")

    if not buggy_rows and not stable_rows:
        print("  WARNING: No rows parsed. Dumping folder structure for manual inspection:")
        for p in sorted(repo_dir.rglob("*"))[:30]:
            print(f"    {p.relative_to(repo_dir)}")

# ── 2. PyPIBugs via HuggingFace ─────────────────────────────
print("\n[2/3] Downloading PyPIBugs...")
pypi_dir = TRAIN / "pypibugs"

try:
    from datasets import load_dataset
    ds = load_dataset("Nadav-Timor/PyPiBugs", trust_remote_code=True)
    splits = list(ds.keys())
    print(f"  Splits found: {splits}")
    out = []
    for split in splits:
        for row in ds[split]:
            out.append(dict(row))
    print(f"  Sample row keys: {list(out[0].keys()) if out else 'empty'}")
    if out:
        print(f"  Sample row: {json.dumps({k: str(v)[:80] for k,v in out[0].items()}, indent=2)}")
    with open(pypi_dir / "raw.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"  Saved {len(out)} rows -> pypibugs/raw.jsonl")
except Exception as e:
    print(f"  HuggingFace failed: {e}")
    print("  Trying Microsoft download...")
    try:
        url = "https://download.microsoft.com/download/a/9/a/a9a9a5e0-7f10-4c51-87f8-18d2e3a9f3f7/pypibugs.zip"
        r = requests.get(url, stream=True, timeout=120)
        if r.status_code == 200:
            zip_path = pypi_dir / "pypibugs.zip"
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(pypi_dir)
            zip_path.unlink()
            print("  Downloaded from Microsoft")
            for p in sorted(pypi_dir.rglob("*"))[:10]:
                print(f"    {p.relative_to(pypi_dir)}")
        else:
            print(f"  Microsoft returned status {r.status_code}")
    except Exception as e2:
        print(f"  Microsoft fallback failed: {e2}")

# ── 3. ETH Py150k via AISE-TUDelft parquet mirror ────────────
print("\n[3/3] Downloading ETH Py150k (parquet version)...")
py150_dir = TRAIN / "py150k"

try:
    from datasets import load_dataset
    ds = load_dataset("AISE-TUDelft/PY150k", trust_remote_code=True)
    splits = list(ds.keys())
    print(f"  Splits found: {splits}")
    out = []
    for split in splits:
        for row in ds[split]:
            out.append({
                "content":  row.get("content",  row.get("code", row.get("text", ""))),
                "filepath": row.get("filepath", row.get("filename", "")),
                "repo":     row.get("repository_name", row.get("repo", "py150k")),
            })
    print(f"  Sample keys: {list(ds[splits[0]][0].keys())}")
    with open(py150_dir / "raw.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"  Saved {len(out)} files -> py150k/raw.jsonl")
except Exception as e:
    print(f"  AISE-TUDelft failed: {e}")
    print("  Trying direct ETH download...")
    try:
        url = "http://files.srl.inf.ethz.ch/data/py150_files.tar.gz"
        r = requests.get(url, stream=True, timeout=300)
        if r.status_code == 200:
            tar_path = py150_dir / "py150_files.tar.gz"
            with open(tar_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"  Downloaded tar.gz ({tar_path.stat().st_size/1e6:.1f} MB)")
            import tarfile
            with tarfile.open(tar_path) as t:
                t.extractall(py150_dir)
            tar_path.unlink()
            print("  Extracted ETH py150 files")
            for p in list(py150_dir.iterdir())[:5]:
                print(f"    {p.name}")
        else:
            print(f"  ETH returned status {r.status_code}")
    except Exception as e2:
        print(f"  ETH direct download failed: {e2}")

# ── Summary ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("CURRENT DATA STATUS")
print("=" * 60)
for path in sorted(BASE.rglob("*.jsonl")):
    try:
        lines = sum(1 for _ in open(path))
        size  = path.stat().st_size / 1024 / 1024
        print(f"  {path.relative_to(BASE)}: {lines:,} rows  {size:.1f} MB")
    except:
        print(f"  {path.relative_to(BASE)}: (unreadable)")
print()
for path in sorted(BASE.rglob("*")):
    if path.is_dir() and any(path.iterdir()):
        children = list(path.iterdir())
        if len(children) <= 5:
            for c in children:
                size = c.stat().st_size / 1e6 if c.is_file() else 0
                print(f"  {c.relative_to(BASE)}{' (' + str(round(size,1)) + ' MB)' if size > 0 else '/'}")
print("\nDone. Review any ERROR lines above before proceeding.")
