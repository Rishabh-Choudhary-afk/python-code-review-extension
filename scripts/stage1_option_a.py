"""
Option A: Coordinate-corrected diff alignment experiment.

For each raw label row, finds the function's start line in the
original source file, offsets the diff changed lines accordingly,
then applies proper Tier 1/2/3 classification.

Does NOT re-run teacher generation — reuses existing raw_labels.jsonl.
Requires re-parsing original source to find function start lines.

Output:
  data/validated_optionA/bug_labels.jsonl
  data/validated_optionA/clean_labels.jsonl
  data/validated_optionA/validation_report.json
"""

import json
import re
import ast
from pathlib import Path
from collections import defaultdict

BASE      = Path.home() / "code_review_project" / "data"
LABELS    = BASE / "labels"
RAW_PYRES = BASE / "train_sources" / "pyresbugs" / "raw.jsonl"
RAW_PYPI  = BASE / "train_sources" / "pypibugs" / "raw.jsonl"
OUT       = BASE / "validated_optionA"
OUT.mkdir(exist_ok=True)

HEDGE_PHRASES = [
    "might", "could", "possibly", "may ", "perhaps", "seems",
    "appears", "unclear", "not sure", "potential", "probably",
]

def unescape(s: str) -> str:
    return s.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "")

def get_changed_lines_from_diff(diff_patch: str) -> set:
    """Parse unified diff, return set of removed (buggy) line numbers."""
    changed = set()
    if not diff_patch or not diff_patch.strip():
        return changed
    current_line = 0
    for line in diff_patch.split('\n'):
        hunk = re.match(r'^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@', line)
        if hunk:
            current_line = int(hunk.group(1))
            continue
        if line.startswith('-') and not line.startswith('---'):
            changed.add(current_line)
            current_line += 1
        elif line.startswith('+') and not line.startswith('+++'):
            pass
        elif line.startswith(' '):
            current_line += 1
    return changed

def find_function_start_in_source(func_code: str, full_source: str) -> int | None:
    """
    Find the 1-based line number where func_code starts in full_source.
    Uses the first line of the function as the anchor.
    Returns None if not found.
    """
    func_first_line = func_code.strip().split('\n')[0].strip()
    source_lines    = full_source.split('\n')
    for i, line in enumerate(source_lines):
        if line.strip() == func_first_line:
            return i + 1  # 1-based
    return None

def find_line_in_fragment(line_quote: str, code: str) -> int | None:
    """Find 1-based line number of line_quote within the fragment."""
    for i, line in enumerate(code.split('\n')):
        if line_quote == line or line_quote.strip() == line.strip():
            return i + 1
        if line_quote in line:
            return i + 1
    return None

def is_specific(message: str) -> bool:
    if len(message.split()) < 10:
        return False
    msg_lower = message.lower()
    return not any(phrase in msg_lower for phrase in HEDGE_PHRASES)

print("=" * 60)
print("OPTION A: Coordinate-Corrected Diff Alignment")
print("=" * 60)

# ── Build source lookup: id -> (full_source, diff_patch) ─────
print("\n[1/3] Building source lookup from raw datasets...")
source_lookup = {}  # raw_id -> {"full_source": str, "diff": str}

# PyResBugs
print("  Loading PyResBugs raw source...")
with open(RAW_PYRES) as f:
    for idx, line in enumerate(f):
        row = json.loads(line)
        before = unescape(str(row.get("Faulty Code", "") or ""))
        diff   = unescape(str(row.get("Diff_patch",  "") or ""))
        key    = f"pyresbugs_{idx:05d}"
        source_lookup[key] = {"full_source": before, "diff": diff}

print(f"  PyResBugs: {sum(1 for k in source_lookup if 'pyresbugs' in k):,} entries")

# PyPIBugs
print("  Loading PyPIBugs raw source...")
with open(RAW_PYPI) as f:
    for idx, line in enumerate(f):
        row  = json.loads(line)
        before = str(row.get("initial_state", "") or "")
        diff   = str(row.get("diff",          "") or "")
        key    = f"pypibugs_{idx:05d}"
        source_lookup[key] = {"full_source": before, "diff": diff}

print(f"  PyPIBugs: {sum(1 for k in source_lookup if 'pypibugs' in k):,} entries")
print(f"  Total entries: {len(source_lookup):,}")

# ── Load raw labels ───────────────────────────────────────────
print("\n[2/3] Loading raw teacher labels...")
raw_labels = []
with open(LABELS / "raw_labels.jsonl") as f:
    for line in f:
        raw_labels.append(json.loads(line))
print(f"  Loaded {len(raw_labels):,} raw label rows")

# ── Validate with coordinate correction ──────────────────────
print("\n[3/3] Validating with coordinate-corrected diff alignment...")

stats = defaultdict(int)
stats["total"] = len(raw_labels)

bug_labels    = []
clean_pending = []
tier_counts   = defaultdict(int)
no_start_line = 0
no_diff       = 0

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
                "id": row_id + "_silent", "source": source + "_silent",
                "code": code, "repo": row.get("repo", "unknown"),
                "type": "clean", "origin": "teacher_silent",
            })
        continue

    stats["teacher_found"] += 1
    raw_findings = row.get("raw_findings", [])
    stats["findings_total"] += len(raw_findings)

    # Get original source and diff
    src_data = source_lookup.get(row_id, {})
    full_source = src_data.get("full_source", "")
    diff_patch  = src_data.get("diff", "") or row.get("diff_patch", "")

    # Find function start line in original source
    start_line = None
    if full_source and code:
        start_line = find_function_start_in_source(code, full_source)

    if start_line is None:
        no_start_line += 1

    # Get file-level changed lines from diff
    file_changed_lines = get_changed_lines_from_diff(diff_patch)

    if not file_changed_lines:
        no_diff += 1

    validated = []
    for finding in raw_findings:
        lq  = finding.get("line_quote", "")
        msg = finding.get("message", "")

        # Must be verbatim
        if lq not in code:
            tier_counts["tier3_not_verbatim"] += 1
            continue

        # Must be specific
        if not is_specific(msg):
            tier_counts["dropped_vague"] += 1
            continue

        # Try coordinate-corrected Tier 1
        tier = 2
        conf = 0.7

        if start_line and file_changed_lines:
            # Find fragment-level line number
            frag_line = find_line_in_fragment(lq, code)
            if frag_line is not None:
                # Convert to file-level line number
                file_line = start_line + frag_line - 1
                # Check against diff changed lines
                if file_line in file_changed_lines:
                    tier = 1
                    conf = 0.9
                    tier_counts["tier1_exact"] += 1
                elif any((file_line + o) in file_changed_lines
                         for o in (-1, 1, -2, 2)):
                    tier = 1
                    conf = 0.9
                    tier_counts["tier1_near"] += 1
                else:
                    tier_counts["tier2_verbatim"] += 1
        else:
            tier_counts["tier2_no_coords"] += 1

        f_clean = dict(finding)
        f_clean["confidence"] = conf
        f_clean["tier"] = tier
        validated.append(f_clean)

    if not validated:
        stats["examples_all_dropped"] += 1
        if paired and len(paired.strip()) > 20:
            clean_pending.append({
                "id": row_id + "_clean", "source": source + "_clean",
                "code": paired, "repo": row.get("repo", "unknown"),
                "type": "clean", "origin": "minimal_pair_miss",
            })
        continue

    stats["examples_validated"] += 1
    bug_labels.append({
        "id": row_id, "source": source, "code": code,
        "findings": validated,
        "bug_type": row.get("bug_type", ""),
        "bug_description": row.get("bug_description", ""),
        "repo": row.get("repo", "unknown"),
    })

    if paired and len(paired.strip()) > 20:
        clean_pending.append({
            "id": row_id + "_clean", "source": source + "_clean",
            "code": paired, "repo": row.get("repo", "unknown"),
            "type": "clean", "origin": "minimal_pair_validated",
        })

# Cap clean at 0.667x bug count -> 40% ratio
import random
random.seed(42)
bug_count  = len(bug_labels)
clean_cap  = int(bug_count * 0.667)
if len(clean_pending) > clean_cap:
    priority = {"minimal_pair_validated": 0,
                "minimal_pair_miss": 1,
                "teacher_silent": 2}
    clean_pending.sort(key=lambda x: priority.get(x["origin"], 3))
    clean_labels = clean_pending[:clean_cap]
else:
    clean_labels = clean_pending

# Save
with open(OUT / "bug_labels.jsonl", "w") as f:
    for row in bug_labels:
        f.write(json.dumps(row) + "\n")

with open(OUT / "clean_labels.jsonl", "w") as f:
    for row in clean_labels:
        f.write(json.dumps(row) + "\n")

total = len(bug_labels) + len(clean_labels)
ratio = len(clean_labels) / total * 100 if total else 0

tier1_total = tier_counts["tier1_exact"] + tier_counts["tier1_near"]
tier2_total = tier_counts["tier2_verbatim"] + tier_counts["tier2_no_coords"]

print("\n" + "=" * 60)
print("OPTION A VALIDATION REPORT")
print("=" * 60)
print(f"  Input rows:              {stats['total']:,}")
print(f"  API errors:              {stats['api_errors']:,}")
print(f"  Teacher silent:          {stats['teacher_silent']:,}")
print(f"  Teacher found:           {stats['teacher_found']:,}")
print(f"  Findings total:          {stats['findings_total']:,}")
print(f"")
print(f"  Tier breakdown:")
print(f"  -- Tier 1 exact match:   {tier_counts['tier1_exact']:,}")
print(f"  -- Tier 1 near match:    {tier_counts['tier1_near']:,}")
print(f"  -- Tier 2 verbatim:      {tier_counts['tier2_verbatim']:,}")
print(f"  -- Tier 2 no coords:     {tier_counts['tier2_no_coords']:,}")
print(f"  -- Tier 3 not verbatim:  {tier_counts['tier3_not_verbatim']:,}")
print(f"  -- Dropped vague:        {tier_counts['dropped_vague']:,}")
print(f"")
print(f"  No start line found:     {no_start_line:,}")
print(f"  No diff available:       {no_diff:,}")
print(f"")
print(f"  Examples validated:      {stats['examples_validated']:,}")
print(f"  Examples all-dropped:    {stats['examples_all_dropped']:,}")
pct = stats['examples_validated']/max(stats['teacher_found'],1)*100
print(f"  Pass rate:               {pct:.1f}%")
print(f"")
print(f"  Bug labels:              {len(bug_labels):,}")
print(f"  Clean labels:            {len(clean_labels):,}")
print(f"  Clean ratio:             {ratio:.1f}%")
print(f"  Total training cands:    {total:,}")
print(f"")

# Compare to v3
print(f"  COMPARISON TO v3 (verbatim-only):")
print(f"  v3 bug labels: 3,138  |  Option A: {len(bug_labels):,}")
print(f"  v3 Tier 1: ~334       |  Option A Tier 1: {tier1_total:,}")
print(f"  Option A Tier 1 improvement: {tier1_total - 334:+,}")

report = {
    **dict(stats), **dict(tier_counts),
    "bug_labels": len(bug_labels),
    "clean_labels": len(clean_labels),
    "clean_ratio": round(ratio, 1),
    "no_start_line": no_start_line,
    "no_diff": no_diff,
    "validation_version": "optionA_coordinate_corrected"
}
with open(OUT / "validation_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(f"\n  Saved to data/validated_optionA/")
print(f"  If Tier 1 count >> 334, Option A is worth using.")
print(f"  To use: copy validated_optionA/ over validated/ and re-run assembly.")
