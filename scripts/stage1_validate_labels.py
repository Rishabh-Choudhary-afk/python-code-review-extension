"""
Stage 1: Validation gate — v3 (final).

Gate logic:
  KEEP if: line_quote is verbatim substring of code
           AND message is specific (>=10 words, no hedge phrases)
  DISCARD if: line_quote not in code (hallucination)
  DISCARD if: message is vague/hedged

Confidence: 0.9 for all kept findings (uniform — diff coordinate
mismatch makes per-finding diff alignment unreliable).

Clean negatives capped at 1.5x bug count to enforce ~40% clean ratio.

Why no diff-alignment: diffs are file-level line numbers, extracted
functions are fragment-level. Coordinate mismatch causes false failures.
Verbatim check alone correctly filters hallucinations (teacher invents
a line that doesn't exist in the code).
"""

import json
import re
from pathlib import Path

BASE      = Path.home() / "code_review_project" / "data"
LABELS    = BASE / "labels"
VALIDATED = BASE / "validated"
VALIDATED.mkdir(exist_ok=True)

HEDGE_PHRASES = [
    "might be",
    "could be a problem",
    "could be an issue",
    "possibly incorrect",
    "may not work",
    "may be incorrect",
    "it is possible",
    "in some cases",
    "in certain cases",
    "unclear",
    "not sure",
    "if the intention",
    "assumed to",
    "hypothetically",
    "this might",
    "this could potentially",
]

def is_verbatim(line_quote: str, code: str) -> bool:
    return bool(line_quote) and line_quote in code

def is_specific(message: str) -> bool:
    if len(message.split()) < 10:
        return False
    msg_lower = message.lower()
    return not any(phrase in msg_lower for phrase in HEDGE_PHRASES)

print("=" * 60)
print("STAGE 1 v3: Validation Gate (verbatim + specificity)")
print("=" * 60)

raw_path = LABELS / "commitpackft_labels_filtered.jsonl"
if not raw_path.exists():
    print(f"ERROR: {raw_path} not found.")
    exit(1)

raw_labels = []
with open(raw_path) as f:
    for line in f:
        raw_labels.append(json.loads(line))
print(f"\nLoaded {len(raw_labels):,} raw label rows")

stats = {
    "total": len(raw_labels),
    "api_errors": 0,
    "teacher_silent": 0,
    "teacher_found": 0,
    "findings_total": 0,
    "kept_verbatim_specific": 0,
    "dropped_not_verbatim": 0,
    "dropped_vague": 0,
    "examples_validated": 0,
    "examples_all_dropped": 0,
    "clean_silent": 0,
    "clean_minimal_validated": 0,
    "clean_minimal_miss": 0,
}

bug_labels    = []
clean_pending = []  # collect all, cap later

for row in raw_labels:
    row_id = row["id"]
    source = row["source"]
    code   = row.get("code", "")
    paired = row.get("paired_clean", "")

    if row["status"] == "api_error":
        stats["api_errors"] += 1
        continue

    if row.get("teacher_silent", False):
        stats["teacher_silent"] += 1
        if code and len(code.strip()) > 20:
            clean_pending.append({
                "id":     row_id + "_silent",
                "source": source + "_silent",
                "code":   code,
                "repo":   row.get("repo", "unknown"),
                "type":   "clean",
                "origin": "teacher_silent",
            })
            stats["clean_silent"] += 1
        continue

    stats["teacher_found"] += 1
    raw_findings = row.get("raw_findings", [])
    stats["findings_total"] += len(raw_findings)

    validated = []
    for finding in raw_findings:
        lq  = finding.get("line_quote", "")
        msg = finding.get("message", "")

        if not is_verbatim(lq, code):
            stats["dropped_not_verbatim"] += 1
            continue

        if not is_specific(msg):
            stats["dropped_vague"] += 1
            continue

        stats["kept_verbatim_specific"] += 1
        f_clean = dict(finding)
        f_clean["confidence"] = 0.9
        validated.append(f_clean)

    if not validated:
        stats["examples_all_dropped"] += 1
        # Missed example — paired_clean still valid negative
        if paired and len(paired.strip()) > 20:
            clean_pending.append({
                "id":     row_id + "_clean",
                "source": source + "_clean",
                "code":   paired,
                "repo":   row.get("repo", "unknown"),
                "type":   "clean",
                "origin": "minimal_pair_miss",
            })
            stats["clean_minimal_miss"] += 1
        continue

    stats["examples_validated"] += 1
    bug_labels.append({
        "id":              row_id,
        "source":          source,
        "code":            code,
        "findings":        validated,
        "bug_type":        row.get("bug_type", ""),
        "bug_description": row.get("bug_description", ""),
        "repo":            row.get("repo", "unknown"),
    })

    # Minimal pair negative from validated example
    if paired and len(paired.strip()) > 20:
        clean_pending.append({
            "id":     row_id + "_clean",
            "source": source + "_clean",
            "code":   paired,
            "repo":   row.get("repo", "unknown"),
            "type":   "clean",
            "origin": "minimal_pair_validated",
        })
        stats["clean_minimal_validated"] += 1

# Cap clean labels at 1.5x bug count → ~40% clean ratio
import random
random.seed(42)
bug_count   = len(bug_labels)
clean_cap   = int(bug_count * 0.667)
if len(clean_pending) > clean_cap:
    # Prioritize minimal_pair_validated > minimal_pair_miss > teacher_silent
    priority = {"minimal_pair_validated": 0,
                "minimal_pair_miss":      1,
                "teacher_silent":         2}
    clean_pending.sort(key=lambda x: priority.get(x["origin"], 3))
    clean_labels = clean_pending[:clean_cap]
    print(f"\n  Capped clean labels: {len(clean_pending):,} → {clean_cap:,}")
else:
    clean_labels = clean_pending

# Save
with open(VALIDATED / "commitpackft_bug_labels.jsonl", "w") as f:
    for row in bug_labels:
        f.write(json.dumps(row) + "\n")

with open(VALIDATED / "commitpackft_clean_labels.jsonl", "w") as f:
    for row in clean_labels:
        f.write(json.dumps(row) + "\n")

total = len(bug_labels) + len(clean_labels)
ratio = len(clean_labels) / total * 100 if total else 0

print("\n" + "=" * 60)
print("VALIDATION REPORT v3")
print("=" * 60)
print(f"  Input rows:              {stats['total']:,}")
print(f"  API errors:              {stats['api_errors']:,}")
print(f"  Teacher silent:          {stats['teacher_silent']:,}")
print(f"  Teacher found something: {stats['teacher_found']:,}")
print(f"")
print(f"  Findings total:          {stats['findings_total']:,}")
print(f"  -- kept (verbatim+spec): {stats['kept_verbatim_specific']:,}")
print(f"  -- dropped (not verbat): {stats['dropped_not_verbatim']:,}")
print(f"  -- dropped (vague msg):  {stats['dropped_vague']:,}")
print(f"")
print(f"  Examples validated:      {stats['examples_validated']:,}")
print(f"  Examples all-dropped:    {stats['examples_all_dropped']:,}")
pct = stats['examples_validated']/max(stats['teacher_found'],1)*100
print(f"  Example pass rate:       {pct:.1f}%")
print(f"")
print(f"  Bug labels:              {len(bug_labels):,}")
print(f"  Clean labels:            {len(clean_labels):,}")
print(f"  Clean ratio:             {ratio:.1f}%  (target 35-45%)")
print(f"  Total training cands:    {total:,}")

report = {**stats, "bug_labels": len(bug_labels),
          "clean_labels": len(clean_labels),
          "clean_ratio": round(ratio, 1),
          "validation_version": "v3_verbatim_specificity"}
with open(VALIDATED / "commitpackft_validation_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(f"\n  Saved validation_report.json")
print("\nNext: python3 stage1_assemble_dataset.py")
