"""
Stage 1 Day 3: Function extraction and normalization.

Reads raw JSONL files from all three training sources and converts
everything into a single unified format:

  unified/
    buggy_pairs.jsonl     <- one row per bug pair, normalized
    clean_functions.jsonl <- one row per clean function (negatives)

Each buggy_pairs row:
  id, source, code (buggy), paired_clean (fixed), repo,
  diff_patch, bug_description, bug_type, char_len, line_count

Each clean_functions row:
  id, source, code, repo, char_len, line_count
"""

import ast
import json
import re
import hashlib
from pathlib import Path

BASE   = Path.home() / "code_review_project" / "data"
TRAIN  = BASE / "train_sources"
UNIFIED = BASE / "unified"
UNIFIED.mkdir(exist_ok=True)

# ── Filtering thresholds ─────────────────────────────────────
MIN_LINES = 3     # too short to be meaningful
MAX_LINES = 80    # too long — dilutes model attention
MIN_CHARS = 50
MAX_CHARS = 4000

def is_valid_python(code: str) -> bool:
    """Check code parses as valid Python."""
    try:
        ast.parse(code)
        return True
    except:
        return False

def normalize_code(code: str) -> str:
    """Strip trailing whitespace per line, normalize line endings."""
    lines = code.replace('\r\n', '\n').replace('\r', '\n').split('\n')
    lines = [l.rstrip() for l in lines]
    return '\n'.join(lines).strip()

def line_count(code: str) -> int:
    return len([l for l in code.split('\n') if l.strip()])

def make_id(source: str, idx: int) -> str:
    return f"{source}_{idx:05d}"

def passes_filters(code: str) -> tuple[bool, str]:
    """Returns (passes, reason_if_not)."""
    if not code or not code.strip():
        return False, "empty"
    lc = line_count(code)
    if lc < MIN_LINES:
        return False, f"too_short({lc}lines)"
    if lc > MAX_LINES:
        return False, f"too_long({lc}lines)"
    cc = len(code)
    if cc < MIN_CHARS:
        return False, f"too_short({cc}chars)"
    if cc > MAX_CHARS:
        return False, f"too_long({cc}chars)"
    if not is_valid_python(code):
        return False, "invalid_python"
    return True, ""

print("=" * 60)
print("STAGE 1: Function Extraction + Normalization")
print("=" * 60)

buggy_pairs   = []
clean_funcs   = []
stats = {
    "pyresbugs":  {"total": 0, "kept": 0, "dropped": {}},
    "pypibugs":   {"total": 0, "kept": 0, "dropped": {}},
    "py150k":     {"total": 0, "kept": 0, "dropped": {}},
}

# ── 1. PyResBugs ─────────────────────────────────────────────
print("\n[1/3] Processing PyResBugs...")
pyres_path = TRAIN / "pyresbugs" / "raw.jsonl"

with open(pyres_path) as f:
    for idx, line in enumerate(f):
        row = json.loads(line)
        stats["pyresbugs"]["total"] += 1

        before = normalize_code(str(row.get("Faulty Code", "") or ""))
        after  = normalize_code(str(row.get("Fault Free Code", "") or ""))

        ok_before, reason_before = passes_filters(before)
        ok_after,  reason_after  = passes_filters(after)

        if not ok_before:
            stats["pyresbugs"]["dropped"][reason_before] = \
                stats["pyresbugs"]["dropped"].get(reason_before, 0) + 1
            continue
        if not ok_after:
            stats["pyresbugs"]["dropped"][reason_after] = \
                stats["pyresbugs"]["dropped"].get(reason_after, 0) + 1
            continue
        if before == after:
            stats["pyresbugs"]["dropped"]["identical"] = \
                stats["pyresbugs"]["dropped"].get("identical", 0) + 1
            continue

        buggy_pairs.append({
            "id":              make_id("pyresbugs", idx),
            "source":          "pyresbugs",
            "code":            before,
            "paired_clean":    after,
            "repo":            str(row.get("Project", "unknown")),
            "diff_patch":      str(row.get("Diff_patch", "") or ""),
            "bug_description": str(row.get("High-Level Description", "")
                                   or row.get("Bug_Description", "") or ""),
            "bug_type":        str(row.get("Fault_Acronym", "") or ""),
            "char_len":        len(before),
            "line_count":      line_count(before),
        })
        stats["pyresbugs"]["kept"] += 1

print(f"  Kept: {stats['pyresbugs']['kept']} / {stats['pyresbugs']['total']}")
print(f"  Dropped: {stats['pyresbugs']['dropped']}")

# ── 2. PyPIBugs ──────────────────────────────────────────────
print("\n[2/3] Processing PyPIBugs...")
pypi_path = TRAIN / "pypibugs" / "raw.jsonl"

with open(pypi_path) as f:
    for idx, line in enumerate(f):
        row = json.loads(line)
        stats["pypibugs"]["total"] += 1

        before = normalize_code(str(row.get("initial_state", "") or ""))
        after  = normalize_code(str(row.get("final_state",   "") or ""))

        ok_before, reason_before = passes_filters(before)
        ok_after,  reason_after  = passes_filters(after)

        if not ok_before:
            stats["pypibugs"]["dropped"][reason_before] = \
                stats["pypibugs"]["dropped"].get(reason_before, 0) + 1
            continue
        if not ok_after:
            stats["pypibugs"]["dropped"][reason_after] = \
                stats["pypibugs"]["dropped"].get(reason_after, 0) + 1
            continue
        if before == after:
            stats["pypibugs"]["dropped"]["identical"] = \
                stats["pypibugs"]["dropped"].get("identical", 0) + 1
            continue

        buggy_pairs.append({
            "id":              make_id("pypibugs", idx),
            "source":          "pypibugs",
            "code":            before,
            "paired_clean":    after,
            "repo":            str(row.get("repo", "unknown")),
            "diff_patch":      str(row.get("diff", "") or ""),
            "bug_description": "",
            "bug_type":        str(row.get("rewrite", "") or ""),
            "char_len":        len(before),
            "line_count":      line_count(before),
        })
        stats["pypibugs"]["kept"] += 1

print(f"  Kept: {stats['pypibugs']['kept']} / {stats['pypibugs']['total']}")
print(f"  Dropped: {stats['pypibugs']['dropped']}")

# ── 3. ETH Py150k — clean functions only ─────────────────────
print("\n[3/3] Processing ETH Py150k (clean negatives)...")
py150_path = TRAIN / "py150k" / "raw.jsonl"

# We only need ~3000 clean functions — sample evenly
# The format is code-completion: 'input' is prefix, 'gt' is continuation
# We reconstruct by joining input + gt to get a complete code snippet
# then extract individual functions via AST

TARGET_CLEAN = 3000
clean_seen   = 0

with open(py150_path) as f:
    for idx, line in enumerate(f):
        if clean_seen >= TARGET_CLEAN * 3:  # oversample, filter below
            break
        row = json.loads(line)
        stats["py150k"]["total"] += 1

        # Reconstruct full snippet from completion format
        prefix = str(row.get("input", "") or "")
        gt     = str(row.get("gt", "") or "")
        full_code = (prefix + gt).strip()

        if not full_code:
            stats["py150k"]["dropped"]["empty"] = \
                stats["py150k"]["dropped"].get("empty", 0) + 1
            continue

        # Try to extract functions via AST
        try:
            tree = ast.parse(full_code)
            func_nodes = [n for n in ast.walk(tree)
                         if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

            for func_node in func_nodes:
                func_lines = full_code.split('\n')
                start = func_node.lineno - 1
                end   = func_node.end_lineno
                func_code = normalize_code('\n'.join(func_lines[start:end]))

                ok, reason = passes_filters(func_code)
                if not ok:
                    stats["py150k"]["dropped"][reason] = \
                        stats["py150k"]["dropped"].get(reason, 0) + 1
                    continue

                clean_funcs.append({
                    "id":         make_id("py150k", len(clean_funcs)),
                    "source":     "py150k",
                    "code":       func_code,
                    "repo":       str(row.get("repo", "py150k")),
                    "char_len":   len(func_code),
                    "line_count": line_count(func_code),
                })
                stats["py150k"]["kept"] += 1
                clean_seen += 1

        except SyntaxError:
            stats["py150k"]["dropped"]["invalid_python"] = \
                stats["py150k"]["dropped"].get("invalid_python", 0) + 1
            continue

print(f"  Kept: {stats['py150k']['kept']} / {stats['py150k']['total']} scanned")
print(f"  Dropped breakdown: {dict(list(stats['py150k']['dropped'].items())[:5])}")
print(f"  (stopped early — only need {TARGET_CLEAN * 3} candidates)")

# ── Save outputs ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("SAVING UNIFIED FILES")
print("=" * 60)

buggy_out = UNIFIED / "buggy_pairs.jsonl"
with open(buggy_out, "w") as f:
    for row in buggy_pairs:
        f.write(json.dumps(row) + "\n")
print(f"  buggy_pairs.jsonl:    {len(buggy_pairs):,} rows")

clean_out = UNIFIED / "clean_functions.jsonl"
with open(clean_out, "w") as f:
    for row in clean_funcs:
        f.write(json.dumps(row) + "\n")
print(f"  clean_functions.jsonl: {len(clean_funcs):,} rows")

# ── Summary stats ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("EXTRACTION SUMMARY")
print("=" * 60)
total_in  = sum(s["total"] for s in stats.values())
total_kept = len(buggy_pairs) + len(clean_funcs)
print(f"  Total input rows:     {total_in:,}")
print(f"  Buggy pairs kept:     {len(buggy_pairs):,}")
print(f"  Clean functions kept: {len(clean_funcs):,}")
print(f"\n  Per-source buggy breakdown:")
for src in ["pyresbugs", "pypibugs"]:
    s = stats[src]
    pct = 100 * s["kept"] / s["total"] if s["total"] else 0
    print(f"    {src}: {s['kept']}/{s['total']} ({pct:.0f}%) kept")
    for reason, count in sorted(s["dropped"].items(), key=lambda x: -x[1])[:3]:
        print(f"      dropped/{reason}: {count}")

print(f"\n  Line count distribution (buggy pairs):")
buckets = {"3-10": 0, "11-20": 0, "21-40": 0, "41-80": 0}
for r in buggy_pairs:
    lc = r["line_count"]
    if lc <= 10:   buckets["3-10"]  += 1
    elif lc <= 20: buckets["11-20"] += 1
    elif lc <= 40: buckets["21-40"] += 1
    else:          buckets["41-80"] += 1
for bucket, count in buckets.items():
    bar = "█" * (count // 30)
    print(f"    {bucket:6s} lines: {count:4d} {bar}")

print("\nDone. Check numbers before proceeding to dedup.")
