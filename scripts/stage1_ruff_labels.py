"""
Stage 1: Generate style/smell/nit labels using ruff.

Runs ruff on clean functions (the paired_clean / fixed versions)
and converts findings into training labels using RUFF_SEVERITY_MAP.

These supplement the teacher-generated bug labels with style/smell/nit
examples. Fully deterministic — no model involved.

Output:
  data/validated/ruff_labels.jsonl
"""

import json
import subprocess
import tempfile
import ast
from pathlib import Path

BASE      = Path.home() / "code_review_project" / "data"
DEDUPED   = BASE / "deduped"
VALIDATED = BASE / "validated"
VALIDATED.mkdir(exist_ok=True)

# ── Severity mapping ─────────────────────────────────────────
RUFF_SEVERITY_MAP = {
    # bug
    "F841": "bug",
    "F811": "bug",
    "B006": "bug",
    "B007": "bug",
    "E711": "bug",
    "E712": "bug",
    "F401": "bug",
    # smell
    "C901": "smell",
    "B008": "smell",
    "SIM102": "smell",
    "SIM117": "smell",
    "B019": "smell",
    # style
    "UP032": "style",
    "UP034": "style",
    "SIM108": "style",
    "RET504": "style",
    "C401":   "style",
    # nit
    "W291": "nit",
    "W293": "nit",
    "RUF100": "nit",
}

# Cap per severity to avoid dataset imbalance
MAX_PER_SEVERITY = {
    "bug":   300,
    "smell": 400,
    "style": 400,
    "nit":   150,
}

def run_ruff(code: str) -> list[dict]:
    """Run ruff on a code snippet. Returns list of findings."""
    with tempfile.NamedTemporaryFile(
        mode='w', suffix='.py', delete=False
    ) as tmp:
        tmp.write(code)
        tmp_path = tmp.name

    try:
        result = subprocess.run(
            ["ruff", "check", "--output-format=json", tmp_path],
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
    """Get the exact line text at 1-based line_number."""
    lines = code.split('\n')
    idx = line_number - 1
    if 0 <= idx < len(lines):
        return lines[idx]
    return None

def make_suggested_fix_message(rule_code: str, message: str, line: str) -> str:
    """Generate a suggested_fix for common ruff rules."""
    fixes = {
        "E711": line.replace("== None", "is None").replace("!= None", "is not None"),
        "E712": line.replace("== True", "is True").replace("== False", "is False")
                    .replace("!= True", "is not True").replace("!= False", "is not False"),
        "F401": "# Remove unused import: " + line.strip(),
        "B006": line.replace("=[]", "=None").replace("={}", "=None").replace("=set()", "=None"),
    }
    return fixes.get(rule_code, "# Fix: " + message)

print("=" * 60)
print("STAGE 1: Ruff Label Generation")
print("=" * 60)

# Load clean functions from deduped set
# We run ruff on the paired_clean (fixed) versions
# because those are structurally clean — we want to find
# style/smell issues in otherwise-correct code

clean_path = DEDUPED / "clean_functions.jsonl"
clean_funcs = []
with open(clean_path) as f:
    for line in f:
        clean_funcs.append(json.loads(line))

print(f"\nLoaded {len(clean_funcs):,} clean functions")
print(f"Running ruff over each (this takes ~2-3 minutes)...")

ruff_labels  = []
severity_counts = dict.fromkeys(set(RUFF_SEVERITY_MAP.values()), 0)
skipped_cap  = 0
skipped_norule = 0
no_findings  = 0

for i, row in enumerate(clean_funcs):
    code = row["code"]

    findings = run_ruff(code)
    if not findings:
        no_findings += 1
        continue

    for finding in findings:
        rule_code = finding.get("code", "")
        if rule_code not in RUFF_SEVERITY_MAP:
            skipped_norule += 1
            continue

        severity = RUFF_SEVERITY_MAP[rule_code]

        # Check cap
        if severity_counts[severity] >= MAX_PER_SEVERITY[severity]:
            skipped_cap += 1
            continue

        line_num  = finding.get("location", {}).get("row", 1)
        message   = finding.get("message", "")
        line_quote = get_line_quote(code, line_num)

        if not line_quote:
            continue

        # Verify verbatim
        if line_quote not in code:
            continue

        suggested_fix = make_suggested_fix_message(rule_code, message, line_quote)

        ruff_labels.append({
            "id":       f"ruff_{rule_code}_{i:05d}",
            "source":   "ruff",
            "code":     code,
            "findings": [{
                "line_quote":    line_quote,
                "severity":      severity,
                "message":       f"{rule_code}: {message}",
                "suggested_fix": suggested_fix,
                "confidence":    1.0,
            }],
            "bug_type":        rule_code,
            "bug_description": message,
            "repo":            row.get("repo", "unknown"),
        })
        severity_counts[severity] += 1

    if (i + 1) % 500 == 0:
        print(f"  Processed {i+1:,}/{len(clean_funcs):,} — "
              f"labels so far: {len(ruff_labels):,}")

# Save
out_path = VALIDATED / "ruff_labels.jsonl"
with open(out_path, "w") as f:
    for row in ruff_labels:
        f.write(json.dumps(row) + "\n")

print("\n" + "=" * 60)
print("RUFF LABEL SUMMARY")
print("=" * 60)
print(f"  Functions processed:   {len(clean_funcs):,}")
print(f"  No ruff findings:      {no_findings:,}")
print(f"  Rule not in map:       {skipped_norule:,}")
print(f"  Skipped (cap reached): {skipped_cap:,}")
print(f"  Labels generated:      {len(ruff_labels):,}")
print(f"\n  Per severity:")
for sev, count in sorted(severity_counts.items()):
    cap = MAX_PER_SEVERITY[sev]
    print(f"    {sev:8s}: {count:4d} / {cap} cap")
print(f"\n  Saved to: validated/ruff_labels.jsonl")
print("\nNext step: run stage1_assemble_dataset.py")
