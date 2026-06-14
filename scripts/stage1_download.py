"""
Stage 1: Download and organize all datasets.
Creates this folder structure:
  ~/code_review_project/data/
    train_sources/
      pytracebugs/      <- buggy/fixed Python function pairs
      pypibugs/         <- high-quality single-statement Python bugs
      py150k/           <- clean Python functions for negatives
    eval_only/          <- NEVER used during training, exam set only
      bugsinpy/
      quixbugs/
"""

import os
import json
import zipfile
import tarfile
import shutil
from pathlib import Path
from datasets import load_dataset
import requests
from tqdm import tqdm

BASE = Path.home() / "code_review_project" / "data"

TRAIN = BASE / "train_sources"
EVAL  = BASE / "eval_only"

for d in [
    TRAIN / "pytracebugs",
    TRAIN / "pypibugs",
    TRAIN / "py150k",
    EVAL  / "bugsinpy",
    EVAL  / "quixbugs",
]:
    d.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("STAGE 1: Dataset Download")
print("=" * 60)

# ── 1. PyTraceBugs ──────────────────────────────────────────
print("\n[1/5] Downloading PyTraceBugs from HuggingFace...")
try:
    ds = load_dataset("andreasmadsen/pytracebugs", split="train", trust_remote_code=True)
    out = []
    for row in ds:
        out.append({
            "before": row.get("before_merge") or row.get("buggy_code") or row.get("before"),
            "after":  row.get("after_merge")  or row.get("fixed_code") or row.get("after"),
            "repo":   row.get("repo", "unknown"),
            "filename": row.get("filename", "unknown"),
        })
    with open(TRAIN / "pytracebugs" / "raw.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"  Saved {len(out)} pairs -> pytracebugs/raw.jsonl")
except Exception as e:
    print(f"  ERROR: {e}")
    print("  Will try GitHub download as fallback...")
    try:
        url = "https://github.com/acheshkov/pytracebugs/archive/refs/heads/master.zip"
        r = requests.get(url, stream=True, timeout=60)
        zip_path = TRAIN / "pytracebugs" / "master.zip"
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(TRAIN / "pytracebugs")
        zip_path.unlink()
        print("  Downloaded PyTraceBugs via GitHub zip")
    except Exception as e2:
        print(f"  GitHub fallback also failed: {e2}")

# ── 2. PyPIBugs ─────────────────────────────────────────────
print("\n[2/5] Downloading PyPIBugs from HuggingFace...")
try:
    ds = load_dataset("carolhmj/pypibugs", split="train", trust_remote_code=True)
    out = []
    for row in ds:
        out.append({
            "before": row.get("buggy_code") or row.get("before") or row.get("code"),
            "after":  row.get("fixed_code") or row.get("after") or row.get("fix"),
            "repo":   row.get("repo", "unknown"),
        })
    with open(TRAIN / "pypibugs" / "raw.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"  Saved {len(out)} pairs -> pypibugs/raw.jsonl")
except Exception as e:
    print(f"  ERROR loading PyPIBugs: {e}")
    print("  Trying alternative HuggingFace dataset id...")
    try:
        ds = load_dataset("pypibugs/pypibugs", trust_remote_code=True)
        splits = list(ds.keys())
        print(f"  Found splits: {splits}")
        out = []
        for split in splits:
            for row in ds[split]:
                out.append(dict(row))
        with open(TRAIN / "pypibugs" / "raw.jsonl", "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        print(f"  Saved {len(out)} rows")
    except Exception as e2:
        print(f"  Both attempts failed: {e2}")

# ── 3. ETH Py150k ────────────────────────────────────────────
print("\n[3/5] Downloading ETH Py150k from HuggingFace...")
try:
    ds = load_dataset("eth_py150_open", split="train", trust_remote_code=True)
    out = []
    for row in ds:
        out.append({
            "filepath": row.get("filepath", ""),
            "content":  row.get("content", "") or row.get("code", ""),
            "repo":     row.get("repository_name", "unknown"),
        })
    with open(TRAIN / "py150k" / "raw.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"  Saved {len(out)} files -> py150k/raw.jsonl")
except Exception as e:
    print(f"  ERROR: {e}")
    try:
        ds = load_dataset("Pipper/python-150k", split="train", trust_remote_code=True)
        out = []
        for row in ds:
            out.append({"content": row.get("content", ""), "repo": "py150k"})
        with open(TRAIN / "py150k" / "raw.jsonl", "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        print(f"  Saved {len(out)} files via fallback")
    except Exception as e2:
        print(f"  Both attempts failed: {e2}")

# ── 4. BugsInPy (eval only) ──────────────────────────────────
print("\n[4/5] Downloading BugsInPy (EVAL ONLY)...")
try:
    url = "https://github.com/soarsmu/BugsInPy/archive/refs/heads/master.zip"
    r = requests.get(url, stream=True, timeout=120)
    zip_path = EVAL / "bugsinpy" / "master.zip"
    with open(zip_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(EVAL / "bugsinpy")
    zip_path.unlink()
    print("  Downloaded BugsInPy -> eval_only/bugsinpy/")
except Exception as e:
    print(f"  ERROR: {e}")

# ── 5. QuixBugs (eval only) ──────────────────────────────────
print("\n[5/5] Downloading QuixBugs (EVAL ONLY)...")
try:
    url = "https://github.com/jkoppel/quixbugs/archive/refs/heads/master.zip"
    r = requests.get(url, stream=True, timeout=60)
    zip_path = EVAL / "quixbugs" / "master.zip"
    with open(zip_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(EVAL / "quixbugs")
    zip_path.unlink()
    print("  Downloaded QuixBugs -> eval_only/quixbugs/")
except Exception as e:
    print(f"  ERROR: {e}")

# ── Summary ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("DOWNLOAD SUMMARY")
print("=" * 60)
for path in sorted(BASE.rglob("*.jsonl")):
    lines = sum(1 for _ in open(path))
    size  = path.stat().st_size / 1024 / 1024
    print(f"  {path.relative_to(BASE)}: {lines} rows, {size:.1f} MB")
for path in sorted(BASE.rglob("*.zip")):
    print(f"  {path.relative_to(BASE)}: zip present")
for path in sorted((BASE / "eval_only").rglob("*master*")):
    if path.is_dir():
        print(f"  eval_only/{path.name}: folder present")
print("\nDone. Review any ERROR lines above before proceeding.")
