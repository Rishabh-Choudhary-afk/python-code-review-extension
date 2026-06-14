"""
30-example spot check for CommitPackFT labels.
Reads from a pre-sampled JSONL file.
Run: python3 stage1_spot_check.py
"""

import json
import sys
from pathlib import Path

LOGS = Path.home() / "code_review_project" / "logs"

CHECKLIST = """
CHECKLIST:
  [ ] 1. Finding is provable from visible code alone (no missing context)
  [ ] 2. line_quote is verbatim in the code
  [ ] 3. message is specific — explains WHAT and WHY
  [ ] 4. No missing-import hallucinations (undefined variable that is likely imported)
  [ ] 5. severity makes sense
  [ ] 6. suggested_fix addresses the actual finding
"""

def main():
    path = Path.home() / "code_review_project/data/validated/commitpackft_spot_check.jsonl"
    if not path.exists():
        print(f"ERROR: {path} not found")
        sys.exit(1)

    rows = [json.loads(l) for l in open(path)]
    print(f"Loaded {len(rows)} examples for spot check")
    print("Focus: are findings provable from visible code? No import hallucinations?")
    print("\nPress Enter to start, Ctrl+C to exit\n")
    input()

    results = []
    passed = failed = 0

    for i, row in enumerate(rows):
        findings = row.get("findings", [])
        code     = row.get("code", "")

        print(f"\n{'='*60}")
        print(f"EXAMPLE {i+1}/30  [CommitPackFT]  {row['id']}")
        print(f"{'='*60}")
        print(f"\nCODE:")
        for j, line in enumerate(code.split('\n'), 1):
            print(f"  {j:3d} | {line}")

        print(f"\nFINDINGS ({len(findings)}):")
        for fi, f in enumerate(findings):
            lq   = f.get("line_quote", "")
            sev  = f.get("severity", "")
            conf = f.get("confidence", 0)
            msg  = f.get("message", "")
            fix  = f.get("suggested_fix", "")
            verbatim = "PASS" if lq in code else "FAIL"
            print(f"\n  Finding {fi+1}: [{sev} conf={conf}]")
            print(f"    line_quote:    {repr(lq[:100])}")
            print(f"    verbatim:      {verbatim}")
            print(f"    message:       {msg[:200]}")
            print(f"    suggested_fix: {repr(fix[:80])}")

        print(CHECKLIST)

        while True:
            v = input(f"Pass or fail? [p/f/s]: ").strip().lower()
            if v in ('p', 'f', 's'):
                break

        note = ""
        if v == 'f':
            note = input("Brief note: ").strip()
            failed += 1
        elif v == 'p':
            passed += 1

        results.append({"index": i, "id": row["id"], "verdict": v, "note": note})
        reviewed = passed + failed
        if reviewed > 0:
            rate = passed / reviewed * 100
            print(f"  Progress: {reviewed}/30 — {passed}p {failed}f ({rate:.0f}%)")
        if reviewed >= 10 and passed/reviewed < 0.70:
            print(f"  WARNING: Pass rate below 70% after {reviewed} — consider stopping")

    out = LOGS / "commitpackft_spot_check_results.jsonl"
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    reviewed = passed + failed
    rate = passed / reviewed * 100 if reviewed else 0
    print(f"\n{'='*60}")
    print(f"SPOT CHECK COMPLETE")
    print(f"{'='*60}")
    print(f"  Passed: {passed}, Failed: {failed}, Rate: {rate:.0f}%")
    if rate >= 80:
        print(f"  PASS -- proceed to assembly")
    else:
        print(f"  FAIL -- review failures before assembly")
    print(f"  Results: {out}")

if __name__ == "__main__":
    main()
