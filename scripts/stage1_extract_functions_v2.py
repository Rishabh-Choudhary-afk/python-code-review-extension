"""
Stage 1: Function extraction and normalization — v2.
Fixes:
  - PyResBugs: unescape \\n -> real newlines before processing
  - PyPIBugs: skip ast.parse, use line/char filters only
  - Clean negatives: use PyResBugs Fault Free Code (minimal pairs)
                     + codeparrot/github-code Python slice as supplement

Output:
  data/unified/buggy_pairs.jsonl
  data/unified/clean_functions.jsonl
"""

import ast
import json
import re
from pathlib import Path
from datasets import load_dataset

BASE    = Path.home() / "code_review_project" / "data"
TRAIN   = BASE / "train_sources"
UNIFIED = BASE / "unified"
UNIFIED.mkdir(exist_ok=True)

MIN_LINES = 3
MAX_LINES = 80
MIN_CHARS = 50
MAX_CHARS = 4000

def unescape(s: str) -> str:
    """Fix double-escaped newlines/tabs from json.dumps on pre-escaped strings."""
    return s.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "")

def normalize_code(code: str) -> str:
    lines = code.replace('\r\n', '\n').replace('\r', '\n').split('\n')
    lines = [l.rstrip() for l in lines]
    return '\n'.join(lines).strip()

def line_count(code: str) -> int:
    return len([l for l in code.split('\n') if l.strip()])

def is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except:
        return False

def passes_filters(code: str, require_valid_python: bool = True) -> tuple:
    if not code or not code.strip():
        return False, "empty"
    lc = line_count(code)
    if lc < MIN_LINES:
        return False, f"too_short_{lc}lines"
    if lc > MAX_LINES:
        return False, f"too_long_{lc}lines"
    cc = len(code)
    if cc < MIN_CHARS:
        return False, f"too_short_{cc}chars"
    if cc > MAX_CHARS:
        return False, f"too_long_{cc}chars"
    if require_valid_python and not is_valid_python(code):
        return False, "invalid_python"
    return True, ""

def make_id(source: str, idx: int) -> str:
    return f"{source}_{idx:05d}"

print("=" * 60)
print("STAGE 1 v2: Function Extraction + Normalization")
print("=" * 60)

buggy_pairs = []
clean_funcs = []
stats = {}

# ── 1. PyResBugs — buggy pairs + clean negatives ─────────────
print("\n[1/3] Processing PyResBugs...")
stats["pyresbugs"] = {"total": 0, "kept_buggy": 0, "kept_clean": 0, "dropped": {}}

pyres_path = TRAIN / "pyresbugs" / "raw.jsonl"
with open(pyres_path) as f:
    for idx, line in enumerate(f):
        row = json.loads(line)
        stats["pyresbugs"]["total"] += 1

        # Fix: unescape before anything else
        before_raw = unescape(str(row.get("Faulty Code",    "") or ""))
        after_raw  = unescape(str(row.get("Fault Free Code","") or ""))

        before = normalize_code(before_raw)
        after  = normalize_code(after_raw)

        ok_b, reason_b = passes_filters(before, require_valid_python=True)
        ok_a, reason_a = passes_filters(after,  require_valid_python=True)

        if not ok_b:
            stats["pyresbugs"]["dropped"][f"before_{reason_b}"] = \
                stats["pyresbugs"]["dropped"].get(f"before_{reason_b}", 0) + 1
            continue
        if not ok_a:
            stats["pyresbugs"]["dropped"][f"after_{reason_a}"] = \
                stats["pyresbugs"]["dropped"].get(f"after_{reason_a}", 0) + 1
            continue
        if before == after:
            stats["pyresbugs"]["dropped"]["identical"] = \
                stats["pyresbugs"]["dropped"].get("identical", 0) + 1
            continue

        # Buggy pair
        buggy_pairs.append({
            "id":              make_id("pyresbugs", idx),
            "source":          "pyresbugs",
            "code":            before,
            "paired_clean":    after,
            "repo":            str(row.get("Project", "unknown")),
            "diff_patch":      unescape(str(row.get("Diff_patch", "") or "")),
            "bug_description": unescape(str(
                row.get("High-Level Description", "") or
                row.get("Bug_Description", "") or "")),
            "bug_type":        str(row.get("Fault_Acronym", "") or ""),
            "char_len":        len(before),
            "line_count":      line_count(before),
        })
        stats["pyresbugs"]["kept_buggy"] += 1

        # Minimal pair: the fixed version becomes a clean negative
        clean_funcs.append({
            "id":         make_id("pyresbugs_clean", idx),
            "source":     "pyresbugs_minimal_pair",
            "code":       after,
            "repo":       str(row.get("Project", "unknown")),
            "char_len":   len(after),
            "line_count": line_count(after),
        })
        stats["pyresbugs"]["kept_clean"] += 1

print(f"  Buggy pairs kept: {stats['pyresbugs']['kept_buggy']} / {stats['pyresbugs']['total']}")
print(f"  Clean negatives:  {stats['pyresbugs']['kept_clean']}")
top_dropped = sorted(stats['pyresbugs']['dropped'].items(), key=lambda x: -x[1])[:5]
print(f"  Top drop reasons: {top_dropped}")

# ── 2. PyPIBugs — buggy pairs only, no ast.parse ─────────────
print("\n[2/3] Processing PyPIBugs...")
stats["pypibugs"] = {"total": 0, "kept": 0, "dropped": {}}

pypi_path = TRAIN / "pypibugs" / "raw.jsonl"
with open(pypi_path) as f:
    for idx, line in enumerate(f):
        row = json.loads(line)
        stats["pypibugs"]["total"] += 1

        before = normalize_code(str(row.get("initial_state", "") or ""))
        after  = normalize_code(str(row.get("final_state",   "") or ""))

        # Fix: no ast.parse for PyPIBugs — use line/char filters only
        ok_b, reason_b = passes_filters(before, require_valid_python=False)
        ok_a, reason_a = passes_filters(after,  require_valid_python=False)

        if not ok_b:
            stats["pypibugs"]["dropped"][f"before_{reason_b}"] = \
                stats["pypibugs"]["dropped"].get(f"before_{reason_b}", 0) + 1
            continue
        if not ok_a:
            stats["pypibugs"]["dropped"][f"after_{reason_a}"] = \
                stats["pypibugs"]["dropped"].get(f"after_{reason_a}", 0) + 1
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
top_dropped = sorted(stats['pypibugs']['dropped'].items(), key=lambda x: -x[1])[:5]
print(f"  Top drop reasons: {top_dropped}")

# ── 3. codeparrot/github-code — supplemental clean negatives ─
print("\n[3/3] Pulling supplemental clean negatives from codeparrot/github-code...")
stats["codeparrot"] = {"total": 0, "kept": 0, "dropped": {}}

TARGET_EXTRA_CLEAN = max(0, 3000 - len(clean_funcs))
print(f"  Need {TARGET_EXTRA_CLEAN} more clean functions (have {len(clean_funcs)} from minimal pairs)")

if TARGET_EXTRA_CLEAN > 0:
    try:
        ds = load_dataset(
            "codeparrot/github-code",
            streaming=True,
            split="train",
            trust_remote_code=True,
        )
        ds_py = ds.filter(lambda x: x.get("language", "") == "Python")

        collected = 0
        for row in ds_py:
            if collected >= TARGET_EXTRA_CLEAN * 4:
                break
            stats["codeparrot"]["total"] += 1

            full_code = str(row.get("code", "") or "")
            if not full_code.strip():
                continue

            # Extract individual functions via AST
            try:
                tree = ast.parse(full_code)
                func_nodes = [
                    n for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                for func_node in func_nodes:
                    if collected >= TARGET_EXTRA_CLEAN:
                        break
                    lines = full_code.split('\n')
                    start = func_node.lineno - 1
                    end   = getattr(func_node, 'end_lineno', start + 20)
                    func_code = normalize_code('\n'.join(lines[start:end]))

                    ok, reason = passes_filters(func_code, require_valid_python=True)
                    if not ok:
                        stats["codeparrot"]["dropped"][reason] = \
                            stats["codeparrot"]["dropped"].get(reason, 0) + 1
                        continue

                    clean_funcs.append({
                        "id":         make_id("codeparrot", len(clean_funcs)),
                        "source":     "codeparrot",
                        "code":       func_code,
                        "repo":       str(row.get("repo_name", "github")),
                        "char_len":   len(func_code),
                        "line_count": line_count(func_code),
                    })
                    stats["codeparrot"]["kept"] += 1
                    collected += 1

            except SyntaxError:
                stats["codeparrot"]["dropped"]["invalid_python"] = \
                    stats["codeparrot"]["dropped"].get("invalid_python", 0) + 1
                continue

        print(f"  Collected {stats['codeparrot']['kept']} extra clean functions")
    except Exception as e:
        print(f"  codeparrot failed: {e}")
        print("  Continuing with minimal-pair negatives only — sufficient for training")
else:
    print(f"  Already have {len(clean_funcs)} clean functions from minimal pairs — skipping")

# ── Save ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SAVING")
print("=" * 60)

with open(UNIFIED / "buggy_pairs.jsonl", "w") as f:
    for row in buggy_pairs:
        f.write(json.dumps(row) + "\n")
print(f"  buggy_pairs.jsonl:     {len(buggy_pairs):,} rows")

with open(UNIFIED / "clean_functions.jsonl", "w") as f:
    for row in clean_funcs:
        f.write(json.dumps(row) + "\n")
print(f"  clean_functions.jsonl: {len(clean_funcs):,} rows")

# ── Final summary ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
total_buggy = len(buggy_pairs)
total_clean = len(clean_funcs)
ratio = total_clean / (total_buggy + total_clean) * 100 if (total_buggy + total_clean) else 0
print(f"  Buggy pairs:     {total_buggy:,}")
print(f"  Clean functions: {total_clean:,}")
print(f"  Clean ratio:     {ratio:.1f}% (target: ~40%)")
print(f"\n  Source breakdown (buggy):")
from collections import Counter
src_counts = Counter(r["source"] for r in buggy_pairs)
for src, count in src_counts.most_common():
    print(f"    {src}: {count:,}")
print(f"\n  Source breakdown (clean):")
src_counts_clean = Counter(r["source"] for r in clean_funcs)
for src, count in src_counts_clean.most_common():
    print(f"    {src}: {count:,}")

print(f"\n  Line count distribution (buggy):")
buckets = {"3-10": 0, "11-20": 0, "21-40": 0, "41-80": 0}
for r in buggy_pairs:
    lc = r["line_count"]
    if   lc <= 10: buckets["3-10"]  += 1
    elif lc <= 20: buckets["11-20"] += 1
    elif lc <= 40: buckets["21-40"] += 1
    else:          buckets["41-80"] += 1
for bucket, count in buckets.items():
    bar = "█" * (count // 20)
    print(f"    {bucket:6s}: {count:4d} {bar}")

print("\nDone. Next step: cross-boundary dedup against eval set.")
