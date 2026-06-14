"""
Stage 1: CommitPackFT post-processing filter.

Applied after generation and before validation gate.
Removes two categories of corrupt labels that slip through
the validation gate:

1. Rule 1 failures — teacher flags module-level imports as
   undefined variables. These are correct Python; the import
   is just not visible in the extracted function snippet.

2. Logic misreads — teacher misunderstands a correct construct
   and flags it as wrong. Caught via a known-bad-pattern list
   built from the 83-example analysis.

Input:  data/labels/commitpackft_labels.jsonl
Output: data/labels/commitpackft_labels_filtered.jsonl
"""

import json
import re
from pathlib import Path

BASE   = Path.home() / "code_review_project" / "data"
LABELS = BASE / "labels"

# Names that are almost always module-level imports or builtins,
# never truly undefined when used in a function body.
# Flagging these as NameError/undefined is a Rule 1 violation.
KNOWN_IMPORTED_NAMES = {
    # pytest fixtures and helpers
    "raises", "capsys", "capfd", "tmpdir", "tmp_path", "monkeypatch",
    "mocker", "fixture", "mark", "param",
    # common module-level names
    "debug", "logger", "log", "config", "settings", "app", "db",
    # version patterns
    "__version__", "__name__", "__file__", "__package__",
    # NLP / ML constants (spaCy, etc)
    "IS_ANY_TOKEN", "LOWER", "UPPER", "OP", "TEXT", "LEMMA", "POS",
    "DEP", "ENT_TYPE", "ORTH", "SHAPE", "PREFIX", "SUFFIX",
    # Django / Flask
    "request", "response", "HttpResponse", "JsonResponse",
    "HTTP_200_OK", "HTTP_400_BAD_REQUEST", "HTTP_404_NOT_FOUND",
    # other common patterns
    "release_tag", "VERSION", "BASE_DIR", "ROOT_DIR",
    "behave", "celery", "redis", "boto", "boto3",
}

# Phrases that indicate the teacher is flagging an imported name
# as undefined — Rule 1 violation patterns
RULE1_VIOLATION_PHRASES = [
    "not defined in the current scope",
    "not defined in this scope",
    "without being defined in the current scope",
    "will cause a nameerror",
    "will raise a nameerror",
    "not imported or available",
    "not in scope",
    "referenced but not defined",
    "used without being defined",
    "is not defined in the visible",
    "is not defined in the snippet",
]

# Known logic-misread patterns — teacher confidently flags
# correct Python constructs as wrong
LOGIC_MISREAD_PATTERNS = [
    # getattr with default — correct pattern, teacher often misreads
    r"getattr\(.+,\s*.+,\s*None\)\s*is not None",
    # isinstance checks — teacher sometimes inverts the logic
    r"isinstance.*incorrect.*order",
]

def is_rule1_violation(finding: dict, code: str) -> bool:
    """Check if finding is a Rule 1 violation (flagging an import as undefined)."""
    msg = finding.get("message", "").lower()
    lq  = finding.get("line_quote", "")

    # Check if message contains Rule 1 violation phrases
    has_violation_phrase = any(p in msg for p in RULE1_VIOLATION_PHRASES)
    if not has_violation_phrase:
        return False

    # Extract the alleged undefined name from the line_quote
    # Common patterns: variable names used but not assigned in snippet
    # Check if any known imported name appears in the line_quote
    for name in KNOWN_IMPORTED_NAMES:
        if name in lq or name.lower() in lq.lower():
            return True

    # Also check: if the alleged undefined name appears ONLY once in
    # the code (just the usage line), it's likely an import
    # If it appears 0 times as an assignment, flag as Rule 1
    # Extract capitalized or module-like names from the message
    # Pattern: "The variable 'X' is used without..."
    name_match = re.search(r"variable ['\"](\w+)['\"]", msg)
    if name_match:
        alleged_name = name_match.group(1)
        # If the name is never assigned in the visible code
        # (no 'alleged_name =' or 'alleged_name=') it's likely imported
        assignment_pattern = rf"\b{re.escape(alleged_name)}\s*="
        if not re.search(assignment_pattern, code):
            # Name used but never assigned — assume it's an import
            return True

    return False

def is_logic_misread(finding: dict) -> bool:
    """Check if finding matches known logic-misread patterns."""
    lq  = finding.get("line_quote", "")
    msg = finding.get("message", "").lower()

    for pattern in LOGIC_MISREAD_PATTERNS:
        if re.search(pattern, lq, re.IGNORECASE):
            return True

    return False

def filter_findings(raw_findings: list, code: str) -> tuple[list, list]:
    """
    Filter findings, removing Rule 1 violations and logic misreads.
    Returns (kept_findings, removed_findings).
    """
    kept    = []
    removed = []

    for f in raw_findings:
        if is_rule1_violation(f, code):
            removed.append(("rule1_violation", f))
        elif is_logic_misread(f):
            removed.append(("logic_misread", f))
        else:
            kept.append(f)

    return kept, removed

print("=" * 60)
print("CommitPackFT Post-Processing Filter")
print("=" * 60)

in_path  = LABELS / "commitpackft_labels.jsonl"
out_path = LABELS / "commitpackft_labels_filtered.jsonl"

if not in_path.exists():
    print(f"ERROR: {in_path} not found. Run generation first.")
    exit(1)

rows = []
with open(in_path) as f:
    for line in f:
        rows.append(json.loads(line))

print(f"\nLoaded {len(rows):,} rows")

stats = {
    "total": len(rows),
    "api_errors": 0,
    "silent": 0,
    "processed": 0,
    "rule1_removed": 0,
    "logic_misread_removed": 0,
    "examples_emptied": 0,
    "examples_kept": 0,
}

out_rows = []

for row in rows:
    if row["status"] == "api_error":
        stats["api_errors"] += 1
        out_rows.append(row)
        continue

    if row.get("teacher_silent"):
        stats["silent"] += 1
        out_rows.append(row)
        continue

    stats["processed"] += 1
    code         = row.get("code", "")
    raw_findings = row.get("raw_findings", [])
    kept, removed = filter_findings(raw_findings, code)

    for reason, _ in removed:
        if reason == "rule1_violation":
            stats["rule1_removed"] += 1
        elif reason == "logic_misread":
            stats["logic_misread_removed"] += 1

    # Update the row
    new_row = dict(row)
    new_row["raw_findings"] = kept
    new_row["valid_findings"] = [
        f for f in row.get("valid_findings", [])
        if f in kept or any(
            f.get("line_quote") == k.get("line_quote") and
            f.get("message") == k.get("message")
            for k in kept
        )
    ]

    if not kept and raw_findings:
        # All findings removed — mark as effectively silent
        new_row["teacher_silent"] = True
        stats["examples_emptied"] += 1
    else:
        stats["examples_kept"] += 1

    out_rows.append(new_row)

# Save filtered output
with open(out_path, "w") as f:
    for row in out_rows:
        f.write(json.dumps(row) + "\n")

print("\n" + "=" * 60)
print("FILTER RESULTS")
print("=" * 60)
print(f"  Total rows:              {stats['total']:,}")
print(f"  API errors (unchanged):  {stats['api_errors']:,}")
print(f"  Silent (unchanged):      {stats['silent']:,}")
print(f"  Processed (had findings):{stats['processed']:,}")
print(f"")
print(f"  Rule 1 violations removed:  {stats['rule1_removed']:,}")
print(f"  Logic misreads removed:     {stats['logic_misread_removed']:,}")
print(f"  Examples emptied:           {stats['examples_emptied']:,}")
print(f"  Examples with findings kept:{stats['examples_kept']:,}")
print(f"")
total_removed = stats['rule1_removed'] + stats['logic_misread_removed']
print(f"  Total findings removed: {total_removed:,}")
print(f"  Filtered output: {out_path}")
print("\nNext: run stage1_validate_labels.py on commitpackft_labels_filtered.jsonl")
