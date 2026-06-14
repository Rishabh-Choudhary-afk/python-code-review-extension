"""
Stage 1: Ruff label generation v2.
Uses codeparrot/github-code (streaming, Python only) as source
for raw real-world Python functions — these trigger style/smell/nit
rules at much higher rates than already-clean fixed versions.

Runs until caps are hit for each severity level.
Merges output with existing ruff_labels.jsonl.
"""

import json
import subprocess
import tempfile
import ast
from pathlib import Path
import os

BASE      = Path.home() / "code_review_project" / "data"
VALIDATED = BASE / "validated"
VALIDATED.mkdir(exist_ok=True)

RUFF_SEVERITY_MAP = {
    "F841": "bug",   "F811": "bug",  "B006": "bug",
    "B007": "bug",   "E711": "bug",  "E712": "bug",
    "F401": "bug",
    "C901": "smell", "B008": "smell","SIM102": "smell",
    "SIM117": "smell","B019": "smell",
    "UP032": "style","UP034": "style","SIM108": "style",
    "RET504": "style","C401": "style",
    "W291":  "nit",  "W293": "nit",  "RUF100": "nit",
}

# Targets per severity (across ALL ruff labels including existing 175)
TOTAL_TARGETS = {
    "bug":   300,
    "smell": 300,
    "style": 350,
    "nit":   100,
}

def load_existing_counts() -> dict:
    """Count how many of each severity we already have."""
    counts = {s: 0 for s in TOTAL_TARGETS}
    existing = VALIDATED / "ruff_labels.jsonl"
    if existing.exists():
        with open(existing) as f:
            for line in f:
                row = json.loads(line)
                for finding in row.get("findings", []):
                    sev = finding.get("severity", "")
                    if sev in counts:
                        counts[sev] += 1
    return counts

def run_ruff(code: str) -> list[dict]:
    with tempfile.NamedTemporaryFile(
        mode='w', suffix='.py', delete=False
    ) as tmp:
        tmp.write(code)
        tmp_path = tmp.name
    try:
        result = subprocess.run(
            ["ruff", "check", "--output-format=json",
             "--select", ",".join(set(RUFF_SEVERITY_MAP.keys())),
             tmp_path],
            capture_output=True, text=True, timeout=10
        )
        if result.stdout.strip():
            return json.loads(result.stdout)
        return []
    except Exception:
        return []
    finally:
        Path(tmp_path).unlink(missing_ok=True)

def get_line_quote(code: str, line_number: int) -> str | None:
    lines = code.split('\n')
    idx = line_number - 1
    if 0 <= idx < len(lines):
        return lines[idx]
    return None

def is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except:
        return False

def extract_functions(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
        funcs = []
        lines = source.split('\n')
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = node.lineno - 1
                end   = getattr(node, 'end_lineno', start + 20)
                code  = '\n'.join(lines[start:end]).strip()
                lc    = len([l for l in code.split('\n') if l.strip()])
                if 3 <= lc <= 80 and len(code) >= 50:
                    funcs.append(code)
        return funcs
    except:
        return []

def make_suggested_fix(rule_code: str, message: str, line: str) -> str:
    fixes = {
        "E711":  line.replace("== None", "is None").replace("!= None", "is not None"),
        "E712":  line.replace("== True", "is True").replace("== False", "is False"),
        "B006":  line.replace("=[]", "=None").replace("={}", "=None"),
        "UP032": "# Use f-string: " + line.strip(),
        "RET504":"# Return directly instead of assigning then returning",
        "SIM108":"# Use ternary expression instead of if/else block",
        "C901":  "# Refactor to reduce complexity",
        "W291":  line.rstrip(),
        "W293":  line.rstrip(),
    }
    return fixes.get(rule_code, "# Fix: " + message)

print("=" * 60)
print("STAGE 1 v2: Ruff Labels from Real GitHub Python")
print("=" * 60)

# Load existing counts
existing_counts = load_existing_counts()
print(f"\nExisting ruff label counts: {existing_counts}")
print(f"Targets: {TOTAL_TARGETS}")

remaining = {s: max(0, TOTAL_TARGETS[s] - existing_counts[s])
             for s in TOTAL_TARGETS}
print(f"Still needed: {remaining}")

if all(v == 0 for v in remaining.values()):
    print("All caps already reached. Nothing to do.")
    exit(0)

# Stream from codeparrot/github-code Python subset
print(f"\nScanning local Python stdlib and venv packages (no network needed)...")
print(f"Will stop when all severity caps are reached.")

# Collect .py files from stdlib and installed packages
SEARCH_ROOTS = [
    "/usr/lib/python3.10",
    str(Path.home() / "code_review_project" / "venv" / "lib"),
]
py_files = []
for root_dir in SEARCH_ROOTS:
    if os.path.isdir(root_dir):
        for dirpath, _, fnames in os.walk(root_dir):
            for fname in fnames:
                if fname.endswith(".py"):
                    py_files.append(os.path.join(dirpath, fname))

import random as _random
_random.seed(99)
_random.shuffle(py_files)
print(f"Found {len(py_files):,} .py files to scan")

new_labels   = []
severity_new = {s: 0 for s in TOTAL_TARGETS}
files_scanned = 0
funcs_scanned = 0

for filepath in py_files:
    if all(remaining[s] <= severity_new[s] for s in remaining):
        print(f"All targets reached after {files_scanned} files")
        break

    files_scanned += 1
    try:
        source = Path(filepath).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        continue
    if not source.strip():
        continue

    repo = "/".join(filepath.split("/")[-3:-1])  # e.g. "vllm/model_executor"

    funcs = extract_functions(source)
    for func_code in funcs:
        funcs_scanned += 1
        findings = run_ruff(func_code)
        if not findings:
            continue

        for finding in findings:
            rule_code = finding.get("code", "")
            if rule_code not in RUFF_SEVERITY_MAP:
                continue

            severity = RUFF_SEVERITY_MAP[rule_code]
            if severity_new[severity] >= remaining[severity]:
                continue

            line_num   = finding.get("location", {}).get("row", 1)
            message    = finding.get("message", "")
            line_quote = get_line_quote(func_code, line_num)

            if not line_quote or line_quote not in func_code:
                continue

            suggested_fix = make_suggested_fix(rule_code, message, line_quote)

            new_labels.append({
                "id":       f"ruff_v2_{rule_code}_{len(new_labels):05d}",
                "source":   "ruff_local",
                "code":     func_code,
                "findings": [{
                    "line_quote":    line_quote,
                    "severity":      severity,
                    "message":       f"{rule_code}: {message}",
                    "suggested_fix": suggested_fix,
                    "confidence":    1.0,
                }],
                "bug_type":        rule_code,
                "bug_description": message,
                "repo":            repo,
            })
            severity_new[severity] += 1

    if files_scanned % 1000 == 0:
        print(f"  Files: {files_scanned:,}/{len(py_files):,} | Funcs: {funcs_scanned:,} | "
              f"New labels: {len(new_labels):,} | "
              f"bug={severity_new['bug']} smell={severity_new['smell']} "
              f"style={severity_new['style']} nit={severity_new['nit']}")

# Append to existing ruff_labels.jsonl
out_path = VALIDATED / "ruff_labels.jsonl"
with open(out_path, "a") as f:
    for row in new_labels:
        f.write(json.dumps(row) + "\n")

total_ruff = sum(existing_counts.values()) + len(new_labels)
print("\n" + "=" * 60)
print("RUFF v2 SUMMARY")
print("=" * 60)
print(f"  Files scanned:     {files_scanned:,}")
print(f"  Functions scanned: {funcs_scanned:,}")
print(f"  New labels added:  {len(new_labels):,}")
print(f"  Total ruff labels: {total_ruff:,}")
print(f"\n  New per severity:")
for sev, count in sorted(severity_new.items()):
    print(f"    {sev:8s}: +{count:3d} (target was +{remaining[sev]})")
print(f"\n  Appended to: validated/ruff_labels.jsonl")
print("\nRun stage1_assemble_dataset.py after this completes.")
