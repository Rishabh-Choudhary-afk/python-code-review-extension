"""
Stage 1: Download CommitPackFT and extract function-level bug pairs.

Downloads bigcode/commitpackft (streaming), filters Python bug-fix commits,
extracts function pairs where exactly ONE function changed using AST.

Target: 4,000 pairs
Output: data/train_sources/commitpackft/buggy_pairs.jsonl
"""

import ast
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

BASE   = Path.home() / "code_review_project" / "data"
OUTDIR = BASE / "train_sources" / "commitpackft"
OUTDIR.mkdir(parents=True, exist_ok=True)

EVAL_DIR = BASE / "eval"

OUT_FILE  = OUTDIR / "buggy_pairs.jsonl"
STATS_FILE = OUTDIR / "download_stats.json"

TARGET_PAIRS = 4000

BUG_KEYWORDS = [
    "fix", "bug", "error", "issue", "problem", "defect",
    "patch", "repair", "correct", "resolve", "crash",
    "fault", "failure", "mistake", "broken", "wrong",
    "exception", "traceback", "regression", "hotfix",
]

MIN_LINES = 3
MAX_LINES = 80
MIN_CHARS = 50
MAX_CHARS = 4000


def is_bug_fix(message: str) -> bool:
    msg = message.lower()
    return any(kw in msg for kw in BUG_KEYWORDS)


def is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def extract_functions(code: str) -> dict[str, str]:
    """Return {func_name: func_source} for all top-level and class functions."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    lines = code.splitlines(keepends=True)
    funcs = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.lineno - 1
            end   = node.end_lineno
            src   = "".join(lines[start:end])
            funcs[node.name] = src
    return funcs


def size_ok(code: str) -> bool:
    n_lines = len(code.splitlines())
    n_chars = len(code)
    return MIN_LINES <= n_lines <= MAX_LINES and MIN_CHARS <= n_chars <= MAX_CHARS


def code_hash(code: str) -> str:
    return hashlib.md5(code.strip().encode()).hexdigest()


def load_eval_hashes() -> set:
    hashes = set()
    if not EVAL_DIR.exists():
        return hashes
    for fpath in EVAL_DIR.glob("*.jsonl"):
        with open(fpath) as f:
            for line in f:
                try:
                    row = json.loads(line)
                    for key in ("code", "buggy", "fixed", "before", "after"):
                        if key in row and row[key]:
                            hashes.add(code_hash(row[key]))
                except Exception:
                    pass
    return hashes


def repo_split_hash(repo: str) -> str:
    return hashlib.md5(repo.encode()).hexdigest()


print("=" * 60)
print("CommitPackFT Download — Function Pair Extraction")
print("=" * 60)

eval_hashes = load_eval_hashes()
print(f"\nLoaded {len(eval_hashes):,} eval hashes (cross-boundary dedup)")

seen_hashes: set = set()
pairs = []
stats = {
    "rows_scanned":         0,
    "skipped_not_bug_fix":  0,
    "skipped_no_py_files":  0,
    "skipped_no_single_fn_change": 0,
    "skipped_size":         0,
    "skipped_invalid_py":   0,
    "skipped_eval_overlap": 0,
    "skipped_duplicate":    0,
    "pairs_saved":          0,
}

# Load existing output to resume
existing_ids: set = set()
if OUT_FILE.exists():
    with open(OUT_FILE) as f:
        for line in f:
            try:
                row = json.loads(line)
                pairs.append(row)
                existing_ids.add(row["id"])
                seen_hashes.add(code_hash(row["code"]))
            except Exception:
                pass
    stats["pairs_saved"] = len(pairs)
    print(f"Resuming: {len(pairs):,} pairs already saved")

print(f"\nDownloading bigcode/commitpackft Python JSONL from HuggingFace Hub...")
print(f"Target: {TARGET_PAIRS:,} pairs\n")
sys.stdout.flush()

# Download the Python JSONL directly — avoids the loading script issue
# (datasets>=5.0 no longer supports custom loading scripts)
cache_path = Path(
    hf_hub_download(
        repo_id="bigcode/commitpackft",
        filename="data/python/data.jsonl",
        repo_type="dataset",
        local_dir=str(OUTDIR / "_hf_cache"),
    )
)
print(f"Downloaded to: {cache_path}")
sys.stdout.flush()

out_fh = open(OUT_FILE, "a")

try:
    def iter_jsonl(path):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except Exception:
                        pass

    for row in iter_jsonl(cache_path):
        if len(pairs) >= TARGET_PAIRS:
            break

        stats["rows_scanned"] += 1

        # Progress every 1000 rows
        if stats["rows_scanned"] % 1000 == 0:
            print(f"  Scanned {stats['rows_scanned']:,} | "
                  f"pairs={len(pairs):,} | "
                  f"not_bugfix={stats['skipped_not_bug_fix']:,} | "
                  f"no_fn={stats['skipped_no_single_fn_change']:,} | "
                  f"size={stats['skipped_size']:,} | "
                  f"dup={stats['skipped_duplicate']:,}")
            sys.stdout.flush()

        # Filter: must be a bug-fix commit
        message = row.get("message", "") or ""
        if not is_bug_fix(message):
            stats["skipped_not_bug_fix"] += 1
            continue

        # Get before/after file content
        old_contents = row.get("old_contents", "") or ""
        new_contents = row.get("new_contents", "") or ""

        if not old_contents or not new_contents:
            stats["skipped_no_py_files"] += 1
            continue

        # Extract functions from both versions
        old_funcs = extract_functions(old_contents)
        new_funcs = extract_functions(new_contents)

        if not old_funcs or not new_funcs:
            stats["skipped_no_py_files"] += 1
            continue

        # Find functions that changed
        all_names = set(old_funcs) & set(new_funcs)
        changed = [
            name for name in all_names
            if old_funcs[name].strip() != new_funcs[name].strip()
        ]

        # Exactly ONE function changed → focused bug
        if len(changed) != 1:
            stats["skipped_no_single_fn_change"] += 1
            continue

        fn_name   = changed[0]
        buggy_src = old_funcs[fn_name]
        fixed_src = new_funcs[fn_name]

        # Size filter on buggy version
        if not size_ok(buggy_src):
            stats["skipped_size"] += 1
            continue

        # Valid Python
        if not is_valid_python(buggy_src) or not is_valid_python(fixed_src):
            stats["skipped_invalid_py"] += 1
            continue

        # Cross-boundary eval dedup
        h = code_hash(buggy_src)
        if h in eval_hashes:
            stats["skipped_eval_overlap"] += 1
            continue

        # Within-set dedup
        if h in seen_hashes:
            stats["skipped_duplicate"] += 1
            continue

        seen_hashes.add(h)

        # Build diff patch
        buggy_lines = buggy_src.splitlines(keepends=True)
        fixed_lines = fixed_src.splitlines(keepends=True)
        diff_patch  = "".join(difflib.unified_diff(
            buggy_lines, fixed_lines,
            fromfile=f"a/{fn_name}",
            tofile=f"b/{fn_name}",
            n=3,
        ))

        repos_raw = row.get("repos", "") or ""
        repo = repos_raw.split(",")[0].strip() or "unknown"
        pair_id = f"commitpackft_{stats['pairs_saved']:05d}"

        pair = {
            "id":              pair_id,
            "source":          "commitpackft",
            "repo":            repo,
            "code":            buggy_src,
            "paired_clean":    fixed_src,
            "diff_patch":      diff_patch,
            "func_name":       fn_name,
            "commit_message":  message[:200],
            "bug_type":        "commit_fix",
            "bug_description": message[:200],
        }

        pairs.append(pair)
        out_fh.write(json.dumps(pair) + "\n")
        out_fh.flush()
        stats["pairs_saved"] += 1

finally:
    out_fh.close()

# Save stats
stats["total_pairs"] = len(pairs)
with open(STATS_FILE, "w") as f:
    json.dump(stats, f, indent=2)

print("\n" + "=" * 60)
print("DOWNLOAD COMPLETE")
print("=" * 60)
print(f"  Rows scanned:          {stats['rows_scanned']:,}")
print(f"  Skipped (not bug-fix): {stats['skipped_not_bug_fix']:,}")
print(f"  Skipped (no py file):  {stats['skipped_no_py_files']:,}")
print(f"  Skipped (not 1 fn):    {stats['skipped_no_single_fn_change']:,}")
print(f"  Skipped (size):        {stats['skipped_size']:,}")
print(f"  Skipped (invalid py):  {stats['skipped_invalid_py']:,}")
print(f"  Skipped (eval dedup):  {stats['skipped_eval_overlap']:,}")
print(f"  Skipped (duplicate):   {stats['skipped_duplicate']:,}")
print(f"  Pairs saved:           {stats['pairs_saved']:,}")
print(f"\n  Output: {OUT_FILE}")
print(f"\nNext: python3 stage1_commitpackft_generate.py")
