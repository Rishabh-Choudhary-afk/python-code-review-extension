import json
from pathlib import Path
from datasets import load_dataset

BASE  = Path.home() / "code_review_project" / "data"
TRAIN = BASE / "train_sources"
(TRAIN / "pyresbugs").mkdir(parents=True, exist_ok=True)

print("Downloading OSS-forge/PyResBugs...")
try:
    ds = load_dataset("OSS-forge/PyResBugs", trust_remote_code=True)
    splits = list(ds.keys())
    print(f"Splits: {splits}")

    # Print first row to understand schema
    first = ds[splits[0]][0]
    print(f"Columns: {list(first.keys())}")
    print(f"Sample row:")
    for k, v in first.items():
        print(f"  {k}: {str(v)[:120]}")

    out = []
    for split in splits:
        for row in ds[split]:
            out.append(dict(row))

    with open(TRAIN / "pyresbugs" / "raw.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"\nSaved {len(out)} rows -> pyresbugs/raw.jsonl")

except Exception as e:
    print(f"ERROR: {e}")
