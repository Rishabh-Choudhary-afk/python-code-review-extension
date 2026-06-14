"""
Stage 1: Final dataset assembly.

Merges all validated label sources into instruction-format JSONL
ready for fine-tuning with Unsloth.

Sources:
  validated/bug_labels.jsonl    <- teacher-validated bug examples
  validated/clean_labels.jsonl  <- clean negatives (minimal pairs + silent)
  validated/ruff_labels.jsonl   <- deterministic ruff bug/style labels

Output format (Unsloth/ShareGPT instruction format):
  {
    "conversations": [
      {"from": "system",    "value": "..."},
      {"from": "human",     "value": "Review this function:\n\n<code>"},
      {"from": "gpt",       "value": "[{...findings...}]"}
    ]
  }

Outputs:
  data/final/train.jsonl   <- 90% split by repo
  data/final/val.jsonl     <- 10% split by repo
  data/final/dataset_card.json
"""

import json
import random
import hashlib
from pathlib import Path
from collections import defaultdict

BASE      = Path.home() / "code_review_project" / "data"
VALIDATED = BASE / "validated"
FINAL     = BASE / "final"
FINAL.mkdir(exist_ok=True)

random.seed(42)

SYSTEM_PROMPT = """You are a Python code diagnostics assistant. Given a Python function, identify genuine issues.

If the function is correct, return an empty JSON array: []
If there are issues, return a JSON array of findings. Each finding must have exactly these fields:
  line_quote    : the exact offending line copied verbatim from the code
  severity      : one of "bug", "smell", "style", "nit"
  message       : specific explanation of what is wrong and why
  suggested_fix : the corrected version of that line
  confidence    : float 0.0-1.0

Output ONLY valid JSON. No explanation text, no markdown, no code fences."""

def make_instruction_example(code: str, findings: list) -> dict:
    """Convert a (code, findings) pair into ShareGPT conversation format."""
    user_content = f"Review this function:\n\n```python\n{code}\n```"
    assistant_content = json.dumps(findings, separators=(',', ':'))
    return {
        "conversations": [
            {"from": "system", "value": SYSTEM_PROMPT},
            {"from": "human",  "value": user_content},
            {"from": "gpt",    "value": assistant_content},
        ]
    }

def repo_to_split(repo: str, val_ratio: float = 0.10) -> str:
    """Deterministically assign repo to train or val using hash."""
    h = int(hashlib.md5(repo.encode()).hexdigest(), 16)
    return "val" if (h % 100) < (val_ratio * 100) else "train"

print("=" * 60)
print("STAGE 1: Final Dataset Assembly")
print("=" * 60)

all_examples = []
source_counts = {}

# ── 1. Bug labels (teacher-validated) ────────────────────────
print("\n[1/3] Loading bug labels...")
bug_path = VALIDATED / "bug_labels.jsonl"
bug_count = 0
if bug_path.exists():
    with open(bug_path) as f:
        for line in f:
            row = json.loads(line)
            ex = make_instruction_example(row["code"], row["findings"])
            ex["_meta"] = {
                "id":     row["id"],
                "source": row["source"],
                "repo":   row.get("repo", "unknown"),
                "type":   "bug",
            }
            all_examples.append(ex)
            bug_count += 1
print(f"  Loaded {bug_count:,} bug examples")
source_counts["bug_teacher"] = bug_count

# ── 2. Clean labels (negatives) ──────────────────────────────
print("\n[2/3] Loading clean labels...")
clean_path = VALIDATED / "clean_labels.jsonl"
clean_count = 0
if clean_path.exists():
    with open(clean_path) as f:
        for line in f:
            row = json.loads(line)
            ex = make_instruction_example(row["code"], [])
            ex["_meta"] = {
                "id":     row["id"],
                "source": row["source"],
                "repo":   row.get("repo", "unknown"),
                "type":   "clean",
            }
            all_examples.append(ex)
            clean_count += 1
print(f"  Loaded {clean_count:,} clean examples")
source_counts["clean"] = clean_count

# ── 3. Ruff labels ────────────────────────────────────────────
print("\n[3/3] Loading ruff labels...")
ruff_path = VALIDATED / "ruff_labels.jsonl"
ruff_count = 0
if ruff_path.exists():
    with open(ruff_path) as f:
        for line in f:
            row = json.loads(line)
            ex = make_instruction_example(row["code"], row["findings"])
            ex["_meta"] = {
                "id":     row["id"],
                "source": "ruff",
                "repo":   row.get("repo", "unknown"),
                "type":   "ruff",
            }
            all_examples.append(ex)
            ruff_count += 1
print(f"  Loaded {ruff_count:,} ruff examples")
source_counts["ruff"] = ruff_count

print(f"\n  Total before split: {len(all_examples):,}")

# ── Check clean ratio ─────────────────────────────────────────
total = len(all_examples)
clean_total = clean_count
bug_total   = bug_count + ruff_count
clean_ratio = clean_total / total * 100 if total else 0
print(f"\n  Bug examples:   {bug_total:,} ({100-clean_ratio:.1f}%)")
print(f"  Clean examples: {clean_total:,} ({clean_ratio:.1f}%)")

if clean_ratio < 25:
    print(f"\n  WARNING: Clean ratio {clean_ratio:.1f}% is below 25%.")
    print(f"  Model may over-flag. Consider adding more clean negatives.")
elif clean_ratio > 55:
    print(f"\n  WARNING: Clean ratio {clean_ratio:.1f}% is above 55%.")
    print(f"  Model may under-flag. Consider removing some clean examples.")
else:
    print(f"\n  Clean ratio {clean_ratio:.1f}% is in healthy range (25-55%).")

# ── Repo-based train/val split ────────────────────────────────
print(f"\n  Splitting by repo (90/10)...")
train_examples = []
val_examples   = []

for ex in all_examples:
    repo  = ex["_meta"]["repo"]
    split = repo_to_split(repo)
    # Remove internal meta before saving
    ex_clean = {k: v for k, v in ex.items() if k != "_meta"}
    if split == "val":
        val_examples.append(ex_clean)
    else:
        train_examples.append(ex_clean)

print(f"  Train: {len(train_examples):,}")
print(f"  Val:   {len(val_examples):,}")

# Shuffle training set
random.shuffle(train_examples)

# ── Save ──────────────────────────────────────────────────────
print(f"\n  Saving...")
with open(FINAL / "train.jsonl", "w") as f:
    for ex in train_examples:
        f.write(json.dumps(ex) + "\n")

with open(FINAL / "val.jsonl", "w") as f:
    for ex in val_examples:
        f.write(json.dumps(ex) + "\n")

# Dataset card
card = {
    "total_examples":    total,
    "train_examples":    len(train_examples),
    "val_examples":      len(val_examples),
    "clean_ratio_pct":   round(clean_ratio, 1),
    "source_counts":     source_counts,
    "split_method":      "repo_hash_90_10",
    "format":            "sharegpt_conversations",
    "system_prompt_len": len(SYSTEM_PROMPT),
    "severity_levels":   ["bug", "smell", "style", "nit"],
    "student_model":     "Qwen/Qwen3-14B",
    "teacher_model":     "Qwen/Qwen3-32B",
}
with open(FINAL / "dataset_card.json", "w") as f:
    json.dump(card, f, indent=2)

print("\n" + "=" * 60)
print("ASSEMBLY COMPLETE")
print("=" * 60)
print(f"  data/final/train.jsonl: {len(train_examples):,} examples")
print(f"  data/final/val.jsonl:   {len(val_examples):,} examples")
print(f"  data/final/dataset_card.json: written")
print(f"\n  Sample training example:")

if train_examples:
    sample = train_examples[0]
    for turn in sample["conversations"]:
        role = turn["from"]
        val  = turn["value"][:120] + "..." if len(turn["value"]) > 120 else turn["value"]
        print(f"    [{role}]: {val}")

print(f"""
Stage 1 complete. Next steps:
  Stage 2: Fine-tuning
    pip install unsloth
    python3 stage2_finetune.py
""")
