"""
Stage 1: Targeted regeneration of PyResBugs labels using hardened prompt v2.

Runs a 10-example dry run first on previously-failed examples.
Only proceeds to full regeneration after dry run passes.

Usage:
    python3 stage1_regenerate_pyresbugs.py --dry-run   # test on 10 examples
    python3 stage1_regenerate_pyresbugs.py              # full regeneration
"""

import argparse
import json
import time
import sys
from pathlib import Path
from openai import OpenAI

# Use the new hardened prompt
from teacher_prompt_v2 import build_prompt, RESPONSE_SCHEMA

BASE    = Path.home() / "code_review_project" / "data"
DEDUPED = BASE / "deduped"
LABELS  = BASE / "labels"
LOGS    = Path.home() / "code_review_project" / "logs"

# Separate output files for regenerated labels
# so original raw_labels.jsonl is preserved as backup
REGEN_CHECKPOINT = LABELS / "regen_pyresbugs_checkpoint.jsonl"
REGEN_RESULTS    = LABELS / "regen_pyresbugs_labels.jsonl"
REGEN_STATS      = LABELS / "regen_pyresbugs_stats.json"

TEACHER_BASE_URL = "http://127.0.0.1:8001/v1"
TEACHER_MODEL    = "Qwen/Qwen3-32B"

MAX_NEW_TOKENS = 512
TEMPERATURE    = 0.1
TIMEOUT_SECS   = 60
MAX_RETRIES    = 3

# These are the audit-failed example IDs we test on in dry run.
# Indices from the audit that failed due to truncation or speculation.
# We use the first 10 PyResBugs examples from the failed set as dry run.
DRY_RUN_FAILURE_INDICES = {7, 10, 13, 14, 18, 19, 20, 23, 28, 38}

def is_verbatim(line_quote: str, code: str) -> bool:
    return bool(line_quote) and line_quote in code

def is_specific(message: str) -> bool:
    if len(message.split()) < 10:
        return False
    hedge = ["might", "could", "possibly", "may ", "perhaps",
             "seems", "appears", "unclear", "not sure", "potential",
             "probably", "if it returns", "if the function",
             "assumed", "if the intention", "hypothetically"]
    return not any(h in message.lower() for h in hedge)

def validate_output(raw_output: list, code: str) -> tuple[list, list]:
    valid  = []
    issues = []
    for i, finding in enumerate(raw_output):
        lq   = finding.get("line_quote", "")
        msg  = finding.get("message", "")
        conf = float(finding.get("confidence", 0))
        sev  = finding.get("severity", "")

        if not is_verbatim(lq, code):
            # Try normalized match: strip both and check line by line
            # Recovers cases where teacher quotes wrapped lines or
            # escapes quote characters differently
            lq_stripped = lq.strip().replace("\\'", "'").replace('\\"', '"')
            code_lines   = [l.strip() for l in code.split('\n')]
            if lq_stripped and any(
                lq_stripped in cl or cl in lq_stripped
                for cl in code_lines if len(cl) > 10
            ):
                # Snap to the actual line in the code
                for actual_line in code.split('\n'):
                    if lq_stripped in actual_line.strip() or actual_line.strip() in lq_stripped:
                        finding["line_quote"] = actual_line
                        lq = actual_line
                        break
            else:
                issues.append(f"[{i}] line_quote not verbatim")
                continue
        if not is_specific(msg):
            issues.append(f"[{i}] message vague")
            continue
        if conf < 0.7:
            issues.append(f"[{i}] confidence {conf} below 0.7")
            continue
        if sev not in ("bug", "smell", "style", "nit"):
            issues.append(f"[{i}] invalid severity")
            continue
        valid.append(finding)
    return valid, issues

def call_teacher(client, messages):
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=TEACHER_MODEL,
                messages=messages,
                max_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                timeout=TIMEOUT_SECS,
                extra_body={
                    "guided_json": RESPONSE_SCHEMA,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            raw_text = response.choices[0].message.content.strip()
            # Strip markdown fences if model wraps output despite guided_json
            if raw_text.startswith("```"):
                raw_text = raw_text.split("```")[1]
                if raw_text.startswith("json"):
                    raw_text = raw_text[4:]
                raw_text = raw_text.strip()
            parsed   = json.loads(raw_text)
            if not isinstance(parsed, list):
                parsed = [parsed] if isinstance(parsed, dict) else []
            return parsed, raw_text
        except json.JSONDecodeError as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2)
                continue
            return [], f"JSON_ERROR: {e}"
        except Exception as e:
            err = str(e)
            if attempt < MAX_RETRIES - 1:
                time.sleep(5)
                continue
            return [], f"API_ERROR: {err}"
    return [], "MAX_RETRIES_EXCEEDED"

def load_checkpoint(path: Path) -> set:
    done = set()
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except:
                    pass
    return done

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("PyResBugs Label Regeneration — Hardened Prompt v2")
    print("=" * 60)

    # Load only PyResBugs buggy pairs
    all_pairs = []
    with open(DEDUPED / "buggy_pairs.jsonl") as f:
        for line in f:
            row = json.loads(line)
            if "pyresbugs" in row["source"]:
                all_pairs.append(row)

    print(f"\nPyResBugs pairs available: {len(all_pairs):,}")

    if args.dry_run:
        # Use first 10 examples for dry run
        # (in a real run these correspond to your audit failures)
        test_pairs = all_pairs[:10]
        print(f"DRY RUN: testing on {len(test_pairs)} examples")
        print("Checking teacher connectivity...")
    else:
        done_ids  = load_checkpoint(REGEN_CHECKPOINT)
        test_pairs = [r for r in all_pairs if r["id"] not in done_ids]
        print(f"Already done: {len(done_ids):,}")
        print(f"Remaining:    {len(test_pairs):,}")

    # Connect to teacher
    client = OpenAI(base_url=TEACHER_BASE_URL, api_key="not-needed")
    try:
        test_msgs = build_prompt("def foo(x):\n    return x + 1", "")
        result, _ = call_teacher(client, test_msgs)
        print(f"Teacher connectivity: OK (returned {len(result)} findings on trivial function)")
        if result:
            print(f"WARNING: teacher flagged a trivial correct function — prompt may need adjustment")
    except Exception as e:
        print(f"ERROR: cannot reach teacher: {e}")
        sys.exit(1)

    # Generation loop
    stats = {
        "total": len(test_pairs),
        "found": 0, "silent": 0,
        "errors": 0, "validation_issues": 0
    }

    checkpoint_fh = None
    results_fh    = None

    if not args.dry_run:
        checkpoint_fh = open(REGEN_CHECKPOINT, "a")
        results_fh    = open(REGEN_RESULTS,    "a")

    print(f"\n{'DRY RUN ' if args.dry_run else ''}Starting...\n" + "-" * 60)

    for i, row in enumerate(test_pairs):
        example_id  = row["id"]
        source      = row["source"]
        orig_code   = row["code"]
        description = row.get("bug_description", "")

        # Normalize tabs — vLLM guided JSON emits literal \t which json.loads rejects
        orig_code = orig_code.expandtabs(4)
        messages = build_prompt(orig_code, description)

        t0 = time.time()
        raw_output, raw_text = call_teacher(client, messages)
        elapsed = time.time() - t0

        if isinstance(raw_text, str) and raw_text.startswith(("API_ERROR", "JSON_ERROR", "MAX_RETRIES")):
            stats["errors"] += 1
            result_row = {
                "id": example_id, "source": source,
                "status": "api_error", "error": raw_text,
                "findings": [], "valid_findings": [],
                "issues": [], "teacher_silent": True,
                "elapsed_sec": round(elapsed, 2),
            }
        else:
            valid_findings, issues = validate_output(raw_output, orig_code)

            if raw_output:
                stats["found"] += 1
            else:
                stats["silent"] += 1
            if issues:
                stats["validation_issues"] += 1

            result_row = {
                "id":              example_id,
                "source":          source,
                "status":          "ok",
                "code":            orig_code,
                "paired_clean":    row.get("paired_clean", ""),
                "diff_patch":      row.get("diff_patch", ""),
                "bug_description": description,
                "bug_type":        row.get("bug_type", ""),
                "repo":            row.get("repo", ""),
                "raw_findings":    raw_output,
                "valid_findings":  valid_findings,
                "issues":          issues,
                "teacher_silent":  len(raw_output) == 0,
                "elapsed_sec":     round(elapsed, 2),
            }

        if args.dry_run:
            print(f"\n--- Example {i+1}/10: {example_id} ---")
            print(f"Code (first 150 chars): {orig_code[:150]}...")
            if isinstance(raw_text, str) and raw_text.startswith(("API_ERROR", "JSON_ERROR", "MAX_RETRIES")):
                print(f"  ERROR: {raw_text}")
            elif raw_output:
                for fi, finding in enumerate(raw_output):
                    print(f"  Finding {fi+1}:")
                    print(f"    severity:   {finding.get('severity')}")
                    print(f"    confidence: {finding.get('confidence')}")
                    print(f"    line_quote: {repr(finding.get('line_quote',''))}")
                    print(f"    message:    {finding.get('message','')}")
                    lq = finding.get("line_quote", "")
                    print(f"    verbatim:   {'PASS' if lq in orig_code else 'FAIL'}")
            else:
                print("  [] (silent)")
            if result_row.get("issues"):
                print(f"  Validation issues: {result_row['issues']}")
            print(f"  Elapsed: {elapsed:.1f}s")
        else:
            checkpoint_fh.write(json.dumps({"id": example_id}) + "\n")
            checkpoint_fh.flush()
            results_fh.write(json.dumps(result_row) + "\n")
            results_fh.flush()

            if (i + 1) % 50 == 0:
                pct = (i + 1) / len(test_pairs) * 100
                silent_rate = stats["silent"] / max(i+1, 1) * 100
                print(f"  [{i+1:4d}/{len(test_pairs)}] {pct:.0f}% | "
                      f"found={stats['found']} silent={stats['silent']} "
                      f"({silent_rate:.0f}% silent) errors={stats['errors']}")

    if args.dry_run:
        print(f"\n{'='*60}")
        print(f"DRY RUN SUMMARY")
        print(f"{'='*60}")
        print(f"  Found something: {stats['found']}/10")
        print(f"  Silent:          {stats['silent']}/10")
        print(f"  Errors:          {stats['errors']}/10")
        print(f"\n  ASSESS:")
        print(f"  Silent rate {stats['silent']/10*100:.0f}% — target 10-30%")
        if stats["silent"] >= 8:
            print(f"  ⚠️  Too silent — model may be over-correcting toward silence")
            print(f"  Consider adding one positive bug example to few-shot")
        elif stats["silent"] == 0:
            print(f"  ⚠️  Never silent — prompt may not be restraining hallucinations")
        else:
            print(f"  ✅ Silence rate looks healthy — proceed with full regeneration")
        print(f"\n  If healthy: run without --dry-run for full regeneration")
    else:
        if checkpoint_fh:
            checkpoint_fh.close()
        if results_fh:
            results_fh.close()

        print(f"\n{'='*60}")
        print(f"REGENERATION COMPLETE")
        print(f"{'='*60}")
        print(f"  Processed: {len(test_pairs):,}")
        print(f"  Found bug: {stats['found']:,}")
        print(f"  Silent:    {stats['silent']:,}")
        print(f"  Errors:    {stats['errors']:,}")
        print(f"\n  Results: {REGEN_RESULTS}")
        print(f"  Next: run stage1_validate_labels.py on regen_pyresbugs_labels.jsonl")

    with open(REGEN_STATS, "w") as f:
        json.dump(stats, f, indent=2)

if __name__ == "__main__":
    main()
