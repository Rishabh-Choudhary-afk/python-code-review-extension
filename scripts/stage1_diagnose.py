"""
Diagnostic: inspect actual field content of all three raw datasets.
Run this before fixing the extraction script.
"""

import json
import ast
from pathlib import Path

BASE  = Path.home() / "code_review_project" / "data"
TRAIN = BASE / "train_sources"

def show_field(label, value, max_chars=300):
    if value is None:
        print(f"    {label}: None")
        return
    s = str(value)
    escaped = repr(s[:200])
    print(f"    {label} (type={type(value).__name__}, len={len(s)}):")
    print(f"      repr[:200]: {escaped}")
    print(f"      raw[:200]:  {s[:200]}")
    print(f"      newline count: {s.count(chr(10))}")
    print(f"      literal-backslash-n count: {s.count(chr(92)+'n')}")

print("=" * 60)
print("DIAGNOSTIC: RAW FIELD CONTENT")
print("=" * 60)

# ── PyResBugs: first 3 rows ───────────────────────────────────
print("\n[1] PyResBugs — first 3 rows")
pyres = TRAIN / "pyresbugs" / "raw.jsonl"
with open(pyres) as f:
    for i, line in enumerate(f):
        if i >= 3:
            break
        row = json.loads(line)
        print(f"\n  Row {i}:")
        show_field("Faulty Code",    row.get("Faulty Code"))
        show_field("Fault Free Code",row.get("Fault Free Code"))
        show_field("Diff_patch",     row.get("Diff_patch"))
        show_field("High-Level Description", row.get("High-Level Description"))

        # Try ast.parse on raw value
        code = row.get("Faulty Code", "")
        try:
            ast.parse(str(code))
            print(f"    ast.parse(raw): OK")
        except SyntaxError as e:
            print(f"    ast.parse(raw): SyntaxError — {e}")

        # Try with unescaping
        unescaped = str(code).replace("\\n", "\n").replace("\\t", "\t")
        try:
            ast.parse(unescaped)
            print(f"    ast.parse(unescaped): OK  (line_count={len(unescaped.splitlines())})")
        except SyntaxError as e:
            print(f"    ast.parse(unescaped): SyntaxError — {e}")

# ── PyPIBugs: first 3 rows ────────────────────────────────────
print("\n[2] PyPIBugs — first 3 rows")
pypi = TRAIN / "pypibugs" / "raw.jsonl"
with open(pypi) as f:
    for i, line in enumerate(f):
        if i >= 3:
            break
        row = json.loads(line)
        print(f"\n  Row {i}:")
        show_field("initial_state", row.get("initial_state"))
        show_field("final_state",   row.get("final_state"))
        show_field("diff",          row.get("diff"))

        code = row.get("initial_state", "")

        # Try raw
        try:
            ast.parse(str(code))
            print(f"    ast.parse(raw): OK")
        except SyntaxError as e:
            print(f"    ast.parse(raw): SyntaxError — {e.msg} at line {e.lineno}")

        # Try indenting everything by 4 spaces inside a dummy class
        indented = "class _Wrapper:\n" + \
                   "\n".join("    " + l for l in str(code).splitlines())
        try:
            ast.parse(indented)
            print(f"    ast.parse(class-wrapped): OK")
        except SyntaxError as e:
            print(f"    ast.parse(class-wrapped): SyntaxError — {e.msg} at line {e.lineno}")

        # Try indenting inside a dummy function
        func_wrapped = "def _wrapper():\n" + \
                       "\n".join("    " + l for l in str(code).splitlines())
        try:
            ast.parse(func_wrapped)
            print(f"    ast.parse(func-wrapped): OK")
        except SyntaxError as e:
            print(f"    ast.parse(func-wrapped): SyntaxError — {e.msg} at line {e.lineno}")

# ── ETH Py150k: first 5 rows, all fields ─────────────────────
print("\n[3] ETH Py150k — first 5 rows, all fields")
py150 = TRAIN / "py150k" / "raw.jsonl"
with open(py150) as f:
    for i, line in enumerate(f):
        if i >= 5:
            break
        row = json.loads(line)
        print(f"\n  Row {i} — all keys: {list(row.keys())}")
        for key, val in row.items():
            show_field(key, val)
