"""
Stage 2: Validate and assemble final dataset.

Reads stage2_labels.jsonl (diff-anchored CommitPackFT labels),
applies validation gate, merges with ruff labels, caps clean
negatives at 40% ratio, repo-based 90/10 split, outputs
ShareGPT format train.jsonl and val.jsonl.

Context field (imports + class header + function) is used as
the training input, matching inference-time context window.
"""

import json
import random
import hashlib
from pathlib import Path
from collections import defaultdict

random.seed(42)

BASE      = Path.home() / "code_review_project" / "data"
LABELS    = BASE / "labels"
VALIDATED = BASE / "validated"
FINAL     = BASE / "final"
FINAL.mkdir(exist_ok=True)

STAGE2_LABELS = LABELS / "stage2_labels.jsonl"
RUFF_LABELS   = VALIDATED / "ruff_labels.jsonl"

HEDGE_PHRASES = [
    "might be", "could be a problem", "could be an issue",
    "possibly incorrect", "may not work", "may be incorrect",
    "it is possible", "in some cases", "in certain cases",
    "unclear", "not sure", "if the intention", "assumed to",
    "hypothetically", "this might", "this could potentially",
]

def is_specific(message: str) -> bool:
    if len(message.split()) < 8:
        return False
    msg_lower = message.lower()
    return not any(phrase in msg_lower for phrase in HEDGE_PHRASES)

def make_sharegpt(code_with_context: str, findings: list) -> dict:
    """
    Convert a labeled example to ShareGPT conversation format.
    Input turn: the code with context.
    Output turn: JSON array of findings (or [] for clean).
    """
    user_content = (
        "Review this Python code and identify any bugs, code smells, "
        "style issues, or nitpicks. Return a JSON array of findings. "
        "Each finding must have: line_quote (verbatim offending line), "
        "severity (bug|smell|style|nit), message (specific explanation), "
        "suggested_fix (corrected line), confidence (0.7-1.0). "
        "Return [] if no issues found.\n\n"
        f"{code_with_context}"
    )
    assistant_content = json.dumps(findings, indent=None)
    return {
        "conversations": [
            {"from": "human", "value": user_content},
            {"from": "gpt",   "value": assistant_content},
        ]
    }

def repo_hash(repo: str) -> str:
    return hashlib.md5(repo.encode()).hexdigest()

print("=" * 60)
print("Stage 2: Validate and Assemble Final Dataset")
print("=" * 60)

# -- Load stage2 labels -------------------------------------------
print("\n[1/5] Loading stage2 labels...")
stage2_rows = [json.loads(l) for l in open(STAGE2_LABELS)]
print(f"  Loaded: {len(stage2_rows):,} rows")

# -- Validate -----------------------------------------------------
print("\n[2/5] Validating...")
bug_examples   = []
clean_examples = []

stats = {
    "total": len(stage2_rows),
    "silent": 0,
    "has_findings": 0,
    "findings_total": 0,
    "kept": 0,
    "dropped_vague": 0,
    "dropped_not_verbatim": 0,
    "examples_validated": 0,
    "examples_emptied": 0,
}

for row in stage2_rows:
    code    = row.get("code", "")
    context = row.get("context", code)  # use context if available
    paired  = row.get("paired_clean", "")
    repo    = row.get("repo", "unknown")
    findings = row.get("findings", [])

    if not findings:
        stats["silent"] += 1
        # Silent = teacher found nothing = clean negative
        if paired and len(paired.strip()) > 20:
            clean_examples.append({
                "code":    paired,
                "context": paired,  # use fixed version as clean
                "repo":    repo,
                "source":  "commitpackft_clean",
                "origin":  "teacher_silent",
            })
        continue

    stats["has_findings"] += 1
    stats["findings_total"] += len(findings)

    validated = []
    for f in findings:
        lq  = f.get("line_quote", "")
        msg = f.get("message", "")

        # Verbatim check -- should always pass since lq comes from diff
        if lq not in code:
            stats["dropped_not_verbatim"] += 1
            continue

        # Specificity check
        if not is_specific(msg):
            stats["dropped_vague"] += 1
            continue

        stats["kept"] += 1
        validated.append(f)

    if not validated:
        stats["examples_emptied"] += 1
        if paired and len(paired.strip()) > 20:
            clean_examples.append({
                "code":    paired,
                "context": paired,
                "repo":    repo,
                "source":  "commitpackft_clean",
                "origin":  "emptied",
            })
        continue

    stats["examples_validated"] += 1
    bug_examples.append({
        "code":     code,
        "context":  context,
        "findings": validated,
        "repo":     repo,
        "source":   "commitpackft_stage2",
    })

    # Add paired clean negative
    if paired and len(paired.strip()) > 20:
        clean_examples.append({
            "code":    paired,
            "context": paired,
            "repo":    repo,
            "source":  "commitpackft_clean",
            "origin":  "paired",
        })

print(f"  Bug examples validated: {stats['examples_validated']:,}")
print(f"  Findings kept:          {stats['kept']:,}")
print(f"  Findings dropped vague: {stats['dropped_vague']:,}")
print(f"  Findings dropped !verb: {stats['dropped_not_verbatim']:,}")
print(f"  Silent (clean neg):     {stats['silent']:,}")

# -- Load ruff labels ---------------------------------------------
print("\n[3/5] Loading ruff labels...")
ruff_examples = []
for line in open(RUFF_LABELS):
    row = json.loads(line)
    code = row.get("code", "")
    ruff_examples.append({
        "code":     code,
        "context":  code,  # ruff labels have no extra context needed
        "findings": row.get("findings", []),
        "repo":     row.get("repo", "unknown"),
        "source":   "ruff",
    })
print(f"  Ruff examples: {len(ruff_examples):,}")

# -- Cap clean negatives at 40% ratio -----------------------------
print("\n[4/5] Capping clean negatives...")
all_bug = bug_examples + ruff_examples
bug_count  = len(all_bug)
clean_cap  = int(bug_count * 0.667)  # 0.667x bugs = 40% clean ratio

# Shuffle and cap
random.shuffle(clean_examples)
clean_examples = clean_examples[:clean_cap]

total = bug_count + len(clean_examples)
ratio = len(clean_examples) / total * 100 if total else 0
print(f"  Bug+ruff examples: {bug_count:,}")
print(f"  Clean examples:    {len(clean_examples):,}")
print(f"  Clean ratio:       {ratio:.1f}% (target 40%)")
print(f"  Total:             {total:,}")

# -- Repo-based train/val split -----------------------------------
print("\n[5/5] Splitting by repo and assembling...")

# Collect all repos
all_examples = []
for ex in all_bug:
    ex["label_type"] = "bug"
    all_examples.append(ex)
for ex in clean_examples:
    ex["label_type"] = "clean"
    ex["findings"]   = []
    all_examples.append(ex)

# Assign repos to train/val (90/10) by repo hash
repos = list(set(ex.get("repo", "unknown") for ex in all_examples))
random.shuffle(repos)
val_repos  = set(repos[:max(1, len(repos) // 10)])
train_repos = set(repos) - val_repos

train_examples = [e for e in all_examples
                  if e.get("repo", "unknown") not in val_repos]
val_examples   = [e for e in all_examples
                  if e.get("repo", "unknown") in val_repos]

print(f"  Train: {len(train_examples):,} examples "
      f"({len(train_repos)} repos)")
print(f"  Val:   {len(val_examples):,} examples "
      f"({len(val_repos)} repos)")

# Write ShareGPT format
train_path = FINAL / "train.jsonl"
val_path   = FINAL / "val.jsonl"

with open(train_path, "w") as f:
    for ex in train_examples:
        context  = ex.get("context", ex.get("code", ""))
        findings = ex.get("findings", [])
        record   = make_sharegpt(context, findings)
        record["source"] = ex.get("source", "unknown")
        record["repo"]   = ex.get("repo", "unknown")
        f.write(json.dumps(record) + "\n")

with open(val_path, "w") as f:
    for ex in val_examples:
        context  = ex.get("context", ex.get("code", ""))
        findings = ex.get("findings", [])
        record   = make_sharegpt(context, findings)
        record["source"] = ex.get("source", "unknown")
        record["repo"]   = ex.get("repo", "unknown")
        f.write(json.dumps(record) + "\n")

# Final summary
print(f"\n{'='*60}")
print(f"DATASET ASSEMBLY COMPLETE")
print(f"{'='*60}")
print(f"  Train: {len(train_examples):,} -> {train_path}")
print(f"  Val:   {len(val_examples):,} -> {val_path}")
print(f"  Bug+ruff labels: {bug_count:,} ({100*bug_count/total:.1f}%)")
print(f"  Clean labels:    {len(clean_examples):,} ({ratio:.1f}%)")

# Show a sample training example
print(f"\nSample training example (first bug):")
sample = next(e for e in train_examples if e.get("label_type") == "bug")
ctx_preview = sample.get("context","")[:200].replace("\n"," | ")
print(f"  context: {ctx_preview}...")
print(f"  findings: {len(sample.get('findings',[]))} finding(s)")
print(f"  source: {sample.get('source')}")
print(f"\nNext: Stage 3 fine-tuning with Unsloth QLoRA")
