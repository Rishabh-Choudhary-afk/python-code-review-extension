"""
Stage 1: Manual audit helper.

Samples 100 examples from the assembled training set stratified
by type (bug/clean/ruff) and prints them in a readable format
for manual inspection.

Usage:
    python3 stage1_manual_audit.py

Prints each example with a checklist. You mark pass/fail for each.
Results saved to logs/manual_audit_results.jsonl
"""

import json
import random
import sys
from pathlib import Path

BASE  = Path.home() / "code_review_project" / "data"
FINAL = BASE / "final"
LOGS  = Path.home() / "code_review_project" / "logs"

random.seed(99)

CHECKLIST = """
CHECKLIST for this example:
  [ ] 1. Input is code only — no fix, no diff, no hint a bug exists
  [ ] 2. line_quote is a verbatim substring of the code (or [] for clean)
  [ ] 3. message is SPECIFIC — explains what is wrong AND why
         (not just "this might error" or "this could be a problem")
  [ ] 4. severity makes sense (bug=broken, smell=risky, style=convention, nit=trivial)
  [ ] 5. suggested_fix is a plausible correction of that exact line
  [ ] 6. For clean examples: code genuinely has no issues
  [ ] 7. confidence value makes sense (1.0 for ruff, 0.7-0.9 for teacher)
"""

def load_examples():
    train_path = FINAL / "train.jsonl"
    if not train_path.exists():
        print(f"ERROR: {train_path} not found. Run stage1_assemble_dataset.py first.")
        sys.exit(1)

    examples = []
    with open(train_path) as f:
        for line in f:
            examples.append(json.loads(line))
    return examples

def categorize(ex: dict) -> str:
    turns = ex.get("conversations", [])
    for turn in turns:
        if turn.get("from") == "gpt":
            val = turn.get("value", "").strip()
            try:
                findings = json.loads(val)
                if not findings:
                    return "clean"
                sev = findings[0].get("severity", "bug")
                if sev in ("style", "nit", "smell"):
                    return "ruff"
                return "bug"
            except:
                return "unknown"
    return "unknown"

def stratified_sample(examples: list, n: int = 100) -> list:
    buckets = {"bug": [], "clean": [], "ruff": [], "unknown": []}
    for ex in examples:
        cat = categorize(ex)
        buckets[cat].append((cat, ex))

    print(f"\n  Available: bug={len(buckets['bug'])} clean={len(buckets['clean'])} "
          f"ruff={len(buckets['ruff'])} unknown={len(buckets['unknown'])}")

    # Sample proportionally — roughly 50 bug, 35 clean, 15 ruff
    targets = {
        "bug":   min(50, len(buckets["bug"])),
        "clean": min(35, len(buckets["clean"])),
        "ruff":  min(15, len(buckets["ruff"])),
    }

    sampled = []
    for cat, count in targets.items():
        sampled.extend(random.sample(buckets[cat], count))

    random.shuffle(sampled)
    return sampled[:n]

def print_example(i: int, cat: str, ex: dict):
    turns = ex.get("conversations", [])
    user_turn = next((t for t in turns if t["from"] == "human"), None)
    gpt_turn  = next((t for t in turns if t["from"] == "gpt"),  None)

    code = ""
    if user_turn:
        val = user_turn["value"]
        # Extract code from markdown block
        if "```python" in val:
            code = val.split("```python")[1].split("```")[0].strip()
        else:
            code = val

    findings_str = gpt_turn["value"] if gpt_turn else "[]"
    try:
        findings = json.loads(findings_str)
    except:
        findings = []

    print(f"\n{'='*60}")
    print(f"EXAMPLE {i+1}/100  [{cat.upper()}]")
    print(f"{'='*60}")
    print(f"\nCODE:")
    for j, line in enumerate(code.split('\n'), 1):
        print(f"  {j:3d} | {line}")

    print(f"\nEXPECTED OUTPUT ({len(findings)} findings):")
    if not findings:
        print("  [] (clean — model should stay silent)")
    else:
        for fi, finding in enumerate(findings):
            print(f"\n  Finding {fi+1}:")
            print(f"    line_quote:    {repr(finding.get('line_quote',''))}")
            print(f"    severity:      {finding.get('severity','')}")
            print(f"    message:       {finding.get('message','')}")
            print(f"    suggested_fix: {repr(finding.get('suggested_fix',''))}")
            print(f"    confidence:    {finding.get('confidence','')}")

            # Auto-check verbatim
            lq = finding.get("line_quote", "")
            if lq and lq in code:
                print(f"    [AUTO] line_quote verbatim check: PASS")
            elif lq:
                print(f"    [AUTO] line_quote verbatim check: FAIL — not found in code")

    print(CHECKLIST)

def main():
    print("=" * 60)
    print("STAGE 1: Manual Audit (100 examples)")
    print("=" * 60)

    examples = load_examples()
    print(f"\nLoaded {len(examples):,} training examples")

    sampled = stratified_sample(examples)
    print(f"Sampled {len(sampled)} examples for audit")
    print(f"\nYou will review each example and mark pass/fail.")
    print(f"Target: >=80% pass rate overall, >=80% per category.")
    print(f"\nPress Enter to start, Ctrl+C to exit at any time.\n")
    input()

    results = []
    passed  = 0
    failed  = 0

    for i, (cat, ex) in enumerate(sampled):
        print_example(i, cat, ex)

        while True:
            verdict = input(f"\nPass or fail? [p/f/s(skip)]: ").strip().lower()
            if verdict in ('p', 'f', 's'):
                break
            print("Enter p, f, or s")

        if verdict == 'p':
            passed += 1
            note = ""
        elif verdict == 'f':
            failed += 1
            note = input("Brief note on why it failed: ").strip()
        else:
            note = "skipped"

        results.append({
            "index":    i,
            "category": cat,
            "verdict":  verdict,
            "note":     note,
        })

        reviewed = passed + failed
        if reviewed > 0:
            rate = passed / reviewed * 100
            print(f"  Progress: {reviewed}/100 reviewed — "
                  f"{passed} pass, {failed} fail ({rate:.0f}% pass rate)")

        # Early warning
        if reviewed >= 20:
            rate = passed / reviewed * 100
            if rate < 70:
                print(f"\n  ⚠️  WARNING: Pass rate {rate:.0f}% is below 70% after "
                      f"{reviewed} examples.")
                print(f"  Consider stopping and fixing the teacher prompt before continuing.")

    # Save results
    out_path = LOGS / "manual_audit_results.jsonl"
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    reviewed = passed + failed
    rate = passed / reviewed * 100 if reviewed else 0

    print(f"\n{'='*60}")
    print(f"AUDIT COMPLETE")
    print(f"{'='*60}")
    print(f"  Reviewed: {reviewed}/100")
    print(f"  Passed:   {passed}")
    print(f"  Failed:   {failed}")
    print(f"  Rate:     {rate:.0f}%")

    cat_results = {}
    for r in results:
        c = r["category"]
        if c not in cat_results:
            cat_results[c] = {"pass": 0, "fail": 0}
        if r["verdict"] == "p":
            cat_results[c]["pass"] += 1
        elif r["verdict"] == "f":
            cat_results[c]["fail"] += 1

    print(f"\n  Per category:")
    for cat, counts in cat_results.items():
        total_cat = counts["pass"] + counts["fail"]
        cat_rate  = counts["pass"] / total_cat * 100 if total_cat else 0
        print(f"    {cat:8s}: {counts['pass']}/{total_cat} ({cat_rate:.0f}%)")

    if rate >= 80:
        print(f"\n  ✅ GATE PASSED — proceed to fine-tuning")
    else:
        print(f"\n  ❌ GATE FAILED — review failed examples and fix label quality")
        print(f"  Common fixes: tighten teacher prompt, lower confidence threshold,")
        print(f"  re-run label generation on failed subset")

    print(f"\n  Results saved to: {out_path}")

if __name__ == "__main__":
    main()
