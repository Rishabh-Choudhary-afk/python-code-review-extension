"""
Stage 1: Batch label generation using self-hosted teacher model.

Reads deduped/buggy_pairs.jsonl, sends each to the teacher via
vLLM OpenAI-compatible API, validates outputs, writes results.

Checkpointed — safe to kill and restart at any time.
All progress is saved to labels/checkpoint.jsonl as we go.

Usage:
    python3 stage1_generate_labels.py [--dry-run] [--limit N]

--dry-run: process first 5 examples and print outputs, no saving
--limit N: process only first N examples (for testing)
"""

import argparse
import ast
import json
import time
import re
import sys
from pathlib import Path
from openai import OpenAI

from teacher_prompt import build_prompt, RESPONSE_SCHEMA

BASE    = Path.home() / "code_review_project" / "data"
DEDUPED = BASE / "deduped"
LABELS  = BASE / "labels"
LABELS.mkdir(exist_ok=True)

CHECKPOINT_PATH = LABELS / "checkpoint.jsonl"
RESULTS_PATH    = LABELS / "raw_labels.jsonl"
STATS_PATH      = LABELS / "generation_stats.json"

TEACHER_BASE_URL = "http://127.0.0.1:8001/v1"
TEACHER_MODEL    = "Qwen/Qwen3-32B"

# Generation settings
MAX_NEW_TOKENS = 512    # enough for 2-3 findings; beyond this is hallucination
TEMPERATURE    = 0.1    # near-deterministic for consistent labels
TIMEOUT_SECS   = 45     # per request
MAX_RETRIES    = 3      # retry on timeout/error

# PyPIBugs fragments get wrapped in a dummy class before sending
# so the teacher sees syntactically coherent Python
PYPIBUGS_WRAPPER = "class _Context:\n"

def wrap_if_fragment(code: str, source: str) -> str:
    """Wrap PyPIBugs fragments in a dummy class for the teacher."""
    if source != "pypibugs":
        return code
    indented = "\n".join("    " + line for line in code.split("\n"))
    return PYPIBUGS_WRAPPER + indented

def unwrap_line_quote(line_quote: str, original_code: str) -> str:
    """
    After teacher reviews a wrapped fragment, its line_quote may have
    4 extra spaces of indentation from the wrapper. Strip them if needed
    so the quote matches the original unindented code.
    """
    if line_quote in original_code:
        return line_quote   # already matches — no unwrapping needed
    # Try stripping 4 spaces of wrapper indentation
    stripped = line_quote[4:] if line_quote.startswith("    ") else line_quote
    if stripped in original_code:
        return stripped
    return line_quote       # return as-is; validation gate will catch it

def is_verbatim_substring(line_quote: str, code: str) -> bool:
    """Check that line_quote appears exactly in the code."""
    return line_quote in code

def validate_output(raw_output: list, original_code: str, source: str) -> tuple[list, list]:
    """
    Validate teacher output. Returns (valid_findings, issues).

    For each finding:
    - Attempt to unwrap line_quote if source is pypibugs
    - Check line_quote is a verbatim substring of original code
    - Confidence must be 0-1
    - Severity must be one of four values

    Returns only findings that pass all checks.
    """
    valid   = []
    issues  = []

    for i, finding in enumerate(raw_output):
        lq  = finding.get("line_quote", "")
        sev = finding.get("severity", "")
        msg = finding.get("message", "")
        fix = finding.get("suggested_fix", "")
        conf = finding.get("confidence", 0)

        # Attempt unwrap for pypibugs
        if source == "pypibugs":
            lq = unwrap_line_quote(lq, original_code)
            finding["line_quote"] = lq

        # Check verbatim match
        if not is_verbatim_substring(lq, original_code):
            issues.append(f"finding[{i}]: line_quote not verbatim substring")
            continue

        # Check severity
        if sev not in ("bug", "smell", "style", "nit"):
            issues.append(f"finding[{i}]: invalid severity '{sev}'")
            continue

        # Check message is non-trivial (more than 5 words)
        if len(msg.split()) < 5:
            issues.append(f"finding[{i}]: message too short")
            continue

        # Check confidence range
        if not (0.0 <= float(conf) <= 1.0):
            issues.append(f"finding[{i}]: confidence out of range")
            continue

        valid.append(finding)

    return valid, issues


def load_checkpoint() -> set:
    """Return set of already-processed example IDs."""
    done = set()
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH) as f:
            for line in f:
                try:
                    row = json.loads(line)
                    done.add(row["id"])
                except:
                    pass
    return done


def call_teacher(client: OpenAI, messages: list, dry_run: bool = False) -> tuple[list, str]:
    """
    Call the teacher model. Returns (parsed_output, raw_text).
    Retries up to MAX_RETRIES times on failure.
    """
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

            # Parse JSON — guided decoding should make this always succeed
            parsed = json.loads(raw_text)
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
            if "timeout" in err.lower() and attempt < MAX_RETRIES - 1:
                time.sleep(5)
                continue
            return [], f"API_ERROR: {err}"

    return [], "MAX_RETRIES_EXCEEDED"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Process first 5 examples, print output, do not save")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N examples")
    args = parser.parse_args()

    # Load data
    print("=" * 60)
    print("STAGE 1: Label Generation")
    print("=" * 60)

    buggy_pairs = []
    with open(DEDUPED / "buggy_pairs.jsonl") as f:
        for line in f:
            buggy_pairs.append(json.loads(line))

    if args.limit:
        buggy_pairs = buggy_pairs[:args.limit]

    print(f"\nLoaded {len(buggy_pairs):,} buggy pairs")

    # Load checkpoint
    done_ids = load_checkpoint()
    # Dry-run always processes fresh examples regardless of checkpoint
    if args.dry_run:
        remaining = buggy_pairs
    else:
        remaining = [r for r in buggy_pairs if r["id"] not in done_ids]
    print(f"Already processed: {len(done_ids):,}")
    print(f"Remaining:         {len(remaining):,}")

    if not remaining:
        print("All examples already processed. Check labels/checkpoint.jsonl")
        return

    # Connect to teacher
    print(f"\nConnecting to teacher at {TEACHER_BASE_URL}...")
    client = OpenAI(base_url=TEACHER_BASE_URL, api_key="not-needed")

    # Quick connectivity test
    try:
        test_messages = build_prompt("def foo(x):\n    return x + 1", "")
        result, _ = call_teacher(client, test_messages, dry_run=True)
        print(f"Teacher connectivity: OK (test returned {len(result)} findings)")
    except Exception as e:
        print(f"ERROR: Cannot reach teacher server: {e}")
        print("Make sure launch_teacher.sh is running in another tmux window.")
        sys.exit(1)

    # Stats tracking
    stats = {
        "total":              len(buggy_pairs),
        "processed":          len(done_ids),
        "teacher_found_bug":  0,
        "teacher_silent":     0,
        "validation_issues":  0,
        "api_errors":         0,
        "source_breakdown":   {},
    }

    # Load existing stats if resuming
    if STATS_PATH.exists():
        with open(STATS_PATH) as f:
            existing = json.load(f)
            stats["teacher_found_bug"] = existing.get("teacher_found_bug", 0)
            stats["teacher_silent"]    = existing.get("teacher_silent", 0)
            stats["api_errors"]        = existing.get("api_errors", 0)

    # Main generation loop
    print(f"\nStarting generation{'  [DRY RUN]' if args.dry_run else ''}...")
    print("-" * 60)

    checkpoint_fh = open(CHECKPOINT_PATH, "a") if not args.dry_run else None
    results_fh    = open(RESULTS_PATH,    "a") if not args.dry_run else None

    try:
        for i, row in enumerate(remaining):
            example_id = row["id"]
            source     = row["source"]
            orig_code  = row["code"]
            description = row.get("bug_description", "")

            # Normalize tabs to spaces — vLLM guided JSON doesn't escape literal
            # \t control chars in string values, causing json.loads to fail.
            orig_code_normalized = orig_code.expandtabs(4)

            # Wrap PyPIBugs fragments (wrap the normalized version)
            code_for_teacher = wrap_if_fragment(orig_code_normalized, source)

            # Build prompt
            messages = build_prompt(code_for_teacher, description)

            # Call teacher
            t0 = time.time()
            raw_output, raw_text = call_teacher(client, messages)
            elapsed = time.time() - t0

            valid_findings = []
            issues = []

            # Handle API error
            if isinstance(raw_text, str) and raw_text.startswith(("API_ERROR", "JSON_ERROR", "MAX_RETRIES")):
                stats["api_errors"] += 1
                result_row = {
                    "id":          example_id,
                    "source":      source,
                    "status":      "api_error",
                    "error":       raw_text,
                    "findings":    [],
                    "issues":      [],
                    "elapsed_sec": round(elapsed, 2),
                }
            else:
                # Validate against normalized code (teacher quotes use spaces)
                valid_findings, issues = validate_output(raw_output, orig_code_normalized, source)

                if raw_output:
                    stats["teacher_found_bug"] += 1
                else:
                    stats["teacher_silent"] += 1

                if issues:
                    stats["validation_issues"] += 1

                # Track per-source
                if source not in stats["source_breakdown"]:
                    stats["source_breakdown"][source] = {
                        "found": 0, "silent": 0, "validation_issues": 0
                    }
                if raw_output:
                    stats["source_breakdown"][source]["found"] += 1
                else:
                    stats["source_breakdown"][source]["silent"] += 1
                if issues:
                    stats["source_breakdown"][source]["validation_issues"] += 1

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

            stats["processed"] += 1

            # Save checkpoint
            if not args.dry_run:
                checkpoint_fh.write(json.dumps({"id": example_id}) + "\n")
                checkpoint_fh.flush()
                results_fh.write(json.dumps(result_row) + "\n")
                results_fh.flush()

            # Progress logging
            if args.dry_run:
                print(f"\n--- Example {i+1}: {example_id} ---")
                print(f"Source: {source}")
                print(f"Code snippet: {repr(orig_code[:120])}")
                if isinstance(raw_text, str) and raw_text.startswith(("API_ERROR", "JSON_ERROR", "MAX_RETRIES")):
                    print(f"ERROR: {raw_text}")
                else:
                    print(f"Teacher output ({len(raw_output)} findings):")
                    print(json.dumps(raw_output, indent=2))
                    if issues:
                        print(f"Validation issues: {issues}")
                print(f"Elapsed: {elapsed:.1f}s")
                if i >= 4:
                    print("\nDry run complete.")
                    break
            else:
                if (i + 1) % 50 == 0 or i == 0:
                    pct = stats["processed"] / stats["total"] * 100
                    silent_rate = stats["teacher_silent"] / max(stats["processed"] - len(done_ids), 1) * 100
                    print(f"  [{i+1:4d}/{len(remaining)}] "
                          f"processed={stats['processed']:,} "
                          f"found_bug={stats['teacher_found_bug']:,} "
                          f"silent={stats['teacher_silent']:,} ({silent_rate:.0f}%) "
                          f"errors={stats['api_errors']:,} "
                          f"last={elapsed:.1f}s")

                    # Save stats snapshot
                    with open(STATS_PATH, "w") as sf:
                        json.dump(stats, sf, indent=2)

    finally:
        if checkpoint_fh:
            checkpoint_fh.close()
        if results_fh:
            results_fh.close()

    # Final stats
    print("\n" + "=" * 60)
    print("GENERATION COMPLETE")
    print("=" * 60)
    processed_this_run = stats["processed"] - len(done_ids)
    print(f"  Processed this run:  {processed_this_run:,}")
    print(f"  Total processed:     {stats['processed']:,}")
    print(f"  Teacher found bug:   {stats['teacher_found_bug']:,}")
    print(f"  Teacher silent:      {stats['teacher_silent']:,}")
    print(f"  API errors:          {stats['api_errors']:,}")
    print(f"  Validation issues:   {stats['validation_issues']:,}")
    print(f"\n  Source breakdown:")
    for src, counts in stats["source_breakdown"].items():
        total_src = counts["found"] + counts["silent"]
        pct = counts["found"] / total_src * 100 if total_src else 0
        print(f"    {src}: {counts['found']}/{total_src} found bug ({pct:.0f}%)")

    with open(STATS_PATH, "w") as sf:
        json.dump(stats, sf, indent=2)
    print(f"\n  Stats saved to: {STATS_PATH}")
    print(f"  Results saved to: {RESULTS_PATH}")
    print("\nNext step: run stage1_validate_labels.py")


if __name__ == "__main__":
    main()
