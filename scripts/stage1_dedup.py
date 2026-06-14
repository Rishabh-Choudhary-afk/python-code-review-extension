"""
Stage 1: Cross-boundary deduplication.

Goal: remove any training example that is too similar to a BugsInPy
or QuixBugs eval function. This protects the integrity of the eval.

Method:
  1. Extract all Python functions from the eval sets (BugsInPy + QuixBugs)
  2. Build MinHash signatures for every eval function
  3. Build MinHash signatures for every training example
  4. For each training example, check if any eval function has
     Jaccard similarity >= THRESHOLD
  5. Remove training examples that are too similar to any eval function
  6. Also run within-training dedup to remove near-duplicates

Jaccard similarity on character 3-grams is used as the similarity metric.
THRESHOLD = 0.7 means "70% of 3-grams overlap" — conservative enough
to catch paraphrases but not so aggressive it removes unrelated code.
"""

import ast
import json
import re
from pathlib import Path
from datasketch import MinHash, MinHashLSH
from collections import defaultdict

BASE    = Path.home() / "code_review_project" / "data"
UNIFIED = BASE / "unified"
EVAL    = BASE / "eval_only"

THRESHOLD    = 0.7   # Jaccard similarity threshold
NUM_PERM     = 128   # MinHash permutations — higher = more accurate

def normalize_for_hash(code: str) -> str:
    """Strip comments, normalize whitespace, lowercase.
    We want two functions that differ only in variable names or
    comments to still be caught as near-duplicates."""
    # Remove comments
    code = re.sub(r'#[^\n]*', '', code)
    # Remove docstrings
    code = re.sub(r'""".*?"""', '', code, flags=re.DOTALL)
    code = re.sub(r"'''.*?'''", '', code, flags=re.DOTALL)
    # Normalize whitespace
    code = re.sub(r'\s+', ' ', code)
    return code.strip().lower()

def make_minhash(code: str) -> MinHash:
    """Create MinHash from character 3-grams of normalized code."""
    m = MinHash(num_perm=NUM_PERM)
    normalized = normalize_for_hash(code)
    # Character 3-grams
    for i in range(len(normalized) - 2):
        gram = normalized[i:i+3].encode('utf-8')
        m.update(gram)
    return m

def extract_python_functions_from_file(filepath: Path) -> list[str]:
    """Extract individual function source texts from a Python file."""
    try:
        source = filepath.read_text(encoding='utf-8', errors='ignore')
        tree   = ast.parse(source)
        funcs  = []
        lines  = source.split('\n')
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = node.lineno - 1
                end   = getattr(node, 'end_lineno', start + 10)
                func_code = '\n'.join(lines[start:end]).strip()
                if len(func_code) > 30:
                    funcs.append(func_code)
        return funcs
    except Exception:
        return []

print("=" * 60)
print("STAGE 1: Cross-Boundary Deduplication")
print("=" * 60)

# ── Step 1: Extract all eval functions ───────────────────────
print("\n[1/5] Extracting eval functions from BugsInPy + QuixBugs...")
eval_functions = []  # list of (id, code) tuples

# BugsInPy — walk all .py files in the eval directory
bugsinpy_dir = EVAL / "bugsinpy"
py_files = list(bugsinpy_dir.rglob("*.py"))
print(f"  BugsInPy: found {len(py_files)} .py files")
for pyf in py_files:
    funcs = extract_python_functions_from_file(pyf)
    for i, f in enumerate(funcs):
        eval_functions.append((f"bugsinpy_{pyf.stem}_{i}", f))

# QuixBugs — walk all .py files
quixbugs_dir = EVAL / "quixbugs"
py_files_qb  = list(quixbugs_dir.rglob("*.py"))
print(f"  QuixBugs: found {len(py_files_qb)} .py files")
for pyf in py_files_qb:
    funcs = extract_python_functions_from_file(pyf)
    for i, f in enumerate(funcs):
        eval_functions.append((f"quixbugs_{pyf.stem}_{i}", f))

print(f"  Total eval functions extracted: {len(eval_functions)}")

# ── Step 2: Build MinHash LSH index for eval functions ────────
print("\n[2/5] Building MinHash LSH index for eval functions...")
lsh = MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM)

skipped_empty = 0
for eval_id, eval_code in eval_functions:
    normalized = normalize_for_hash(eval_code)
    if len(normalized) < 10:
        skipped_empty += 1
        continue
    m = make_minhash(eval_code)
    try:
        lsh.insert(eval_id, m)
    except Exception:
        pass  # duplicate key — skip

print(f"  Indexed {len(eval_functions) - skipped_empty} eval functions")
print(f"  Skipped {skipped_empty} (too short after normalization)")

# ── Step 3: Load training data ────────────────────────────────
print("\n[3/5] Loading training data...")
buggy_pairs  = []
clean_funcs  = []

with open(UNIFIED / "buggy_pairs.jsonl") as f:
    for line in f:
        buggy_pairs.append(json.loads(line))

with open(UNIFIED / "clean_functions.jsonl") as f:
    for line in f:
        clean_funcs.append(json.loads(line))

print(f"  Loaded {len(buggy_pairs):,} buggy pairs")
print(f"  Loaded {len(clean_funcs):,} clean functions")

# ── Step 4: Check each training example against eval index ────
print("\n[4/5] Checking training examples against eval index...")

def is_too_similar_to_eval(code: str) -> bool:
    """Returns True if this code is too similar to any eval function."""
    normalized = normalize_for_hash(code)
    if len(normalized) < 10:
        return False
    m = make_minhash(code)
    matches = lsh.query(m)
    return len(matches) > 0

# Check buggy pairs
buggy_kept   = []
buggy_removed = 0
for row in buggy_pairs:
    if is_too_similar_to_eval(row["code"]):
        buggy_removed += 1
    else:
        buggy_kept.append(row)

print(f"  Buggy pairs:  removed {buggy_removed}, kept {len(buggy_kept)}")

# Check clean functions
clean_kept   = []
clean_removed = 0
for row in clean_funcs:
    if is_too_similar_to_eval(row["code"]):
        clean_removed += 1
    else:
        clean_kept.append(row)

print(f"  Clean funcs:  removed {clean_removed}, kept {len(clean_kept)}")

# ── Step 5: Within-training dedup ─────────────────────────────
print("\n[5/5] Within-training dedup (remove near-duplicates inside training)...")

WITHIN_THRESHOLD = 0.85  # stricter than cross-boundary
lsh_train = MinHashLSH(threshold=WITHIN_THRESHOLD, num_perm=NUM_PERM)

final_buggy = []
within_removed_buggy = 0
for i, row in enumerate(buggy_kept):
    normalized = normalize_for_hash(row["code"])
    if len(normalized) < 10:
        final_buggy.append(row)
        continue
    m = make_minhash(row["code"])
    matches = lsh_train.query(m)
    if matches:
        within_removed_buggy += 1
    else:
        try:
            lsh_train.insert(row["id"], m)
        except Exception:
            pass
        final_buggy.append(row)

print(f"  Buggy: removed {within_removed_buggy} within-training duplicates")

lsh_clean = MinHashLSH(threshold=WITHIN_THRESHOLD, num_perm=NUM_PERM)
final_clean = []
within_removed_clean = 0
for i, row in enumerate(clean_kept):
    normalized = normalize_for_hash(row["code"])
    if len(normalized) < 10:
        final_clean.append(row)
        continue
    m = make_minhash(row["code"])
    matches = lsh_clean.query(m)
    if matches:
        within_removed_clean += 1
    else:
        try:
            lsh_clean.insert(row["id"], m)
        except Exception:
            pass
        final_clean.append(row)

print(f"  Clean: removed {within_removed_clean} within-training duplicates")

# ── Save deduplicated files ────────────────────────────────────
print("\n" + "=" * 60)
print("SAVING DEDUPLICATED FILES")
print("=" * 60)

dedup_dir = BASE / "deduped"
dedup_dir.mkdir(exist_ok=True)

with open(dedup_dir / "buggy_pairs.jsonl", "w") as f:
    for row in final_buggy:
        f.write(json.dumps(row) + "\n")

with open(dedup_dir / "clean_functions.jsonl", "w") as f:
    for row in final_clean:
        f.write(json.dumps(row) + "\n")

print(f"  deduped/buggy_pairs.jsonl:     {len(final_buggy):,} rows")
print(f"  deduped/clean_functions.jsonl: {len(final_clean):,} rows")

total = len(final_buggy) + len(final_clean)
clean_ratio = len(final_clean) / total * 100 if total else 0
print(f"\n  Final clean ratio: {clean_ratio:.1f}%")
print(f"  Total training candidates: {total:,}")

print("\n" + "=" * 60)
print("DEDUP SUMMARY")
print("=" * 60)
print(f"  Cross-boundary removed (buggy):  {buggy_removed}")
print(f"  Cross-boundary removed (clean):  {clean_removed}")
print(f"  Within-train removed  (buggy):   {within_removed_buggy}")
print(f"  Within-train removed  (clean):   {within_removed_clean}")
print(f"\n  Input  total: {len(buggy_pairs) + len(clean_funcs):,}")
print(f"  Output total: {len(final_buggy) + len(final_clean):,}")
print(f"  Removed:      {(len(buggy_pairs)+len(clean_funcs)) - (len(final_buggy)+len(final_clean)):,}")
print("\nDone. Next step: teacher prompt design + label generation.")
