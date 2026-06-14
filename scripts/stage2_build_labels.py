"""
Stage 2: Diff-anchored label generation from CommitPackFT.

Strategy:
  - Ground truth comes from real human bug-fix diffs, not teacher speculation
  - Teacher acts as EXPLAINER not DETECTOR:
    given (buggy line + fixed line + context), write the message
  - line_quote = actual changed line from diff (verbatim by construction)
  - suggested_fix = actual fixed line from diff (guaranteed correct)
  - message = teacher explanation (constrained by knowing the fix)
  - severity = teacher classifies given both versions

Context window per example (training AND inference):
  - Import block from the file
  - Class header + __init__ if function is a method
  - The function itself
  This resolves 90%+ of audit failures without sending whole files.

Input:  data/train_sources/commitpackft/buggy_pairs.jsonl
        data/train_sources/commitpackft/_hf_cache/data/python/data.jsonl
Output: data/labels/stage2_labels.jsonl
        data/labels/stage2_checkpoint.jsonl
"""

import ast
import difflib
import json
import re
import time
import sys
import argparse
from pathlib import Path
from openai import OpenAI

BASE      = Path.home() / "code_review_project" / "data"
TRAIN_SRC = BASE / "train_sources" / "commitpackft"
LABELS    = BASE / "labels"
LABELS.mkdir(exist_ok=True)

HF_CACHE   = TRAIN_SRC / "_hf_cache" / "data" / "python" / "data.jsonl"
PAIRS_FILE = TRAIN_SRC / "buggy_pairs.jsonl"
OUT_FILE   = LABELS / "stage2_labels.jsonl"
CKPT_FILE  = LABELS / "stage2_checkpoint.jsonl"

TEACHER_BASE_URL = "http://127.0.0.1:8001/v1"
TEACHER_MODEL    = "Qwen/Qwen3-32B"
MAX_RETRIES      = 3
TIMEOUT_SECS     = 60
TEMPERATURE      = 0.1

# Filter out non-bug commits
BAD_DESCRIPTION_PATTERNS = [
    "revert", "merge", "bump version", "update changelog",
    "update readme", "add test", "add tests", "fix test",
    "fix tests", "update test", "refactor test",
    "increase timer", "increase timeout", "increase sleep",
    "fix timer", "fix timeout", "fix flaky", "fix flakey",
    "update version", "pin version", "upgrade version",
]

SEVERITY_SCHEMA = {
    "type": "object",
    "properties": {
        "severity": {
            "type": "string",
            "enum": ["bug", "smell", "style", "nit"]
        },
        "message": {"type": "string"},
    },
    "required": ["severity", "message"]
}

SYSTEM_PROMPT = """You are a precise Python code reviewer. You will be shown:
1. A Python function with its file context (imports, class header if applicable)
2. A specific line that was changed in a real bug-fix commit
3. What that line was changed TO (the fix)

Your job is to write ONE specific sentence explaining why the original line was wrong,
and classify the severity of the issue.

Rules:
- The explanation must reference the visible code directly
- The explanation must be specific -- name the exact problem
- Do not hedge -- this IS a real bug/issue (it was fixed by a human developer)
- severity: bug=runtime error or wrong output, smell=poor practice,
  style=style violation, nit=minor cleanliness issue
- message: one sentence, 10-25 words, specific and concrete

Output ONLY a JSON object with fields: severity, message
No markdown, no code fences, no extra text."""


def get_imports_block(source: str) -> str:
    """Extract import lines from a Python file."""
    import_lines = []
    for line in source.split('\n'):
        stripped = line.strip()
        if (stripped.startswith('import ') or
                stripped.startswith('from ') or
                stripped == '' and import_lines):
            import_lines.append(line)
        elif import_lines and stripped and not stripped.startswith('#'):
            # First non-import, non-blank, non-comment line after imports
            break
    # Remove trailing blank lines
    while import_lines and not import_lines[-1].strip():
        import_lines.pop()
    return '\n'.join(import_lines)


def get_class_context(source: str, func_name: str) -> str:
    """
    If func_name is a method inside a class, return the class header
    and __init__ signature (not the full __init__ body).
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name == func_name:
                        lines = source.split('\n')
                        # Class header
                        class_header = f"class {node.name}"
                        if node.bases:
                            bases = ', '.join(
                                ast.unparse(b) for b in node.bases
                            )
                            class_header += f"({bases})"
                        class_header += ":"
                        # Find __init__ in class
                        for cls_item in node.body:
                            if (isinstance(cls_item, ast.FunctionDef) and
                                    cls_item.name == '__init__'):
                                init_start = cls_item.lineno - 1
                                init_end = min(
                                    init_start + 8,
                                    len(lines)
                                )
                                init_sig = '\n'.join(
                                    lines[init_start:init_end]
                                )
                                return (
                                    f"{class_header}\n"
                                    f"    # ... class body ...\n"
                                    f"{init_sig}\n"
                                    f"    # ... rest of class ..."
                                )
                        return (
                            f"{class_header}\n"
                            f"    # ... class body ..."
                        )
    return ""


def build_context(func_code: str, full_source: str) -> str:
    """
    Build context: imports + class header (if method) + function.
    """
    imports = get_imports_block(full_source)

    # Get function name
    func_name = ""
    try:
        tree = ast.parse(func_code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_name = node.name
                break
    except SyntaxError:
        pass

    class_ctx = ""
    if func_name:
        class_ctx = get_class_context(full_source, func_name)

    parts = []
    if imports:
        parts.append(imports)
    if class_ctx:
        parts.append(class_ctx)
    parts.append(func_code)

    return '\n\n'.join(parts)


def get_changed_lines(buggy: str, fixed: str) -> list[tuple[str, str]]:
    """
    Get (buggy_line, fixed_line) pairs from difflib.
    Handles hunks independently to avoid cross-hunk pairing.
    Returns empty list if diff is too complex (multi-hunk with
    different removed/added counts per hunk).
    Only processes hunks where removed count == added count (clean substitutions).
    """
    diff = list(difflib.unified_diff(
        buggy.split('\n'),
        fixed.split('\n'),
        lineterm=''
    ))

    # Split diff into hunks
    hunks = []
    current_hunk = []
    for line in diff:
        if line.startswith('@@'):
            if current_hunk:
                hunks.append(current_hunk)
            current_hunk = []
        elif current_hunk is not None or line.startswith('@@'):
            current_hunk.append(line)
    if current_hunk:
        hunks.append(current_hunk)

    # If more than 2 hunks, skip — likely a refactor not a focused bug fix
    if len(hunks) > 2:
        return []

    pairs = []
    for hunk in hunks:
        removed = [l[1:] for l in hunk
                   if l.startswith('-') and not l.startswith('---')]
        added   = [l[1:] for l in hunk
                   if l.startswith('+') and not l.startswith('+++')]

        # Only process clean substitutions where counts match
        # Mismatched counts = insertion/deletion, not substitution
        if len(removed) != len(added):
            # If it's a pure substitution of 1 line, pair them
            if len(removed) == 1 and len(added) == 1:
                pairs.append((removed[0], added[0]))
            # Otherwise skip this hunk — too complex
            continue
        else:
            for rem, fix in zip(removed, added):
                pairs.append((rem, fix))

    return pairs


def is_bad_commit(description: str) -> bool:
    desc = description.lower()
    return any(pat in desc for pat in BAD_DESCRIPTION_PATTERNS)


def call_teacher_explainer(
    client: OpenAI,
    context: str,
    buggy_line: str,
    fixed_line: str,
) -> dict | None:
    """
    Ask teacher to explain a known bug and classify severity.
    Teacher is given full context + the actual fix.
    """
    user_content = (
        f"Here is a Python function with its file context:\n\n"
        f"{context}\n\n"
        f"This specific line was changed in a bug fix:\n"
        f"ORIGINAL (buggy): {buggy_line}\n"
        f"FIXED:            {fixed_line if fixed_line else '(line removed)'}\n\n"
        f"Explain in one sentence why the original line was wrong, "
        f"and classify the severity."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=TEACHER_MODEL,
                messages=messages,
                max_tokens=150,
                temperature=TEMPERATURE,
                timeout=TIMEOUT_SECS,
                extra_body={
                    "guided_json": SEVERITY_SCHEMA,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            raw = response.choices[0].message.content.strip()
            # Strip markdown fences
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2)
                continue
            return None
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(5)
                continue
            return None
    return None


def load_checkpoint(path: Path) -> set:
    done = set()
    if path.exists():
        for line in open(path):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    return done


def load_full_files(hf_cache: Path) -> dict:
    """
    Load full file contents from HF cache JSONL.
    Returns dict: commit_hash -> {old_contents, new_contents}
    """
    print("Loading HF cache for full file contents...")
    cache = {}
    with open(hf_cache) as f:
        for line in f:
            try:
                row = json.loads(line)
                if row.get('lang') == 'Python':
                    commit = row.get('commit', '')
                    if commit:
                        cache[commit] = {
                            'old_contents': row.get('old_contents', ''),
                            'new_contents': row.get('new_contents', ''),
                            'repos':        row.get('repos', ''),
                        }
            except Exception:
                pass
    print(f"  Loaded {len(cache):,} Python commits from cache")
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    print("=" * 60)
    print("Stage 2: Diff-Anchored Label Generation")
    print("=" * 60)

    # Load pairs
    pairs = [json.loads(l) for l in open(PAIRS_FILE)]
    print(f"Pairs loaded: {len(pairs):,}")

    # Filter bad commits
    pairs = [p for p in pairs if not is_bad_commit(
        p.get('bug_description', '')
    )]
    print(f"After bad-commit filter: {len(pairs):,}")

    # Load full file contents
    full_files = load_full_files(HF_CACHE)

    # Load checkpoint
    done_ids = load_checkpoint(CKPT_FILE)
    pairs = [p for p in pairs if p['id'] not in done_ids]
    print(f"After checkpoint skip: {len(pairs):,} remaining")

    if args.dry_run:
        pairs = pairs[:10]
        print(f"DRY RUN: processing {len(pairs)} examples")

    if args.limit:
        pairs = pairs[:args.limit]

    # Connect to teacher
    client = OpenAI(base_url=TEACHER_BASE_URL, api_key="not-needed")
    try:
        r = client.chat.completions.create(
            model=TEACHER_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
            timeout=10,
        )
        print(f"Teacher connectivity: OK")
    except Exception as e:
        print(f"ERROR: cannot reach teacher: {e}")
        sys.exit(1)

    stats = {
        "total": len(pairs),
        "no_full_file": 0,
        "no_diff": 0,
        "bad_commit": 0,
        "teacher_ok": 0,
        "teacher_fail": 0,
        "labels_written": 0,
    }

    out_fh  = None if args.dry_run else open(OUT_FILE,  "a")
    ckpt_fh = None if args.dry_run else open(CKPT_FILE, "a")

    print(f"\nStarting label generation...\n" + "-" * 60)

    for i, pair in enumerate(pairs):
        pair_id  = pair['id']
        buggy_fn = pair.get('code', '').expandtabs(4)
        fixed_fn = pair.get('paired_clean', '').expandtabs(4)
        desc     = pair.get('bug_description', '')
        repo     = pair.get('repo', '')

        # Try to find full file contents
        # Match by repo name in the cache
        full_old = ""
        full_new = ""
        for commit_data in full_files.values():
            if repo and repo in commit_data.get('repos', ''):
                old_c = commit_data['old_contents']
                new_c = commit_data['new_contents']
                # Verify our function appears in the file
                if buggy_fn.strip()[:50] in old_c:
                    full_old = old_c
                    full_new = new_c
                    break

        # Fall back to function-only if no full file found
        if full_old:
            context = build_context(buggy_fn, full_old)
        else:
            stats["no_full_file"] += 1
            context = buggy_fn  # function only as fallback

        # Get changed lines from diff
        changed = get_changed_lines(buggy_fn, fixed_fn)
        if not changed:
            stats["no_diff"] += 1
            if not args.dry_run:
                ckpt_fh.write(json.dumps({"id": pair_id}) + "\n")
                ckpt_fh.flush()
            continue

        # For each changed line, get teacher explanation
        findings = []
        for buggy_line, fixed_line in changed[:3]:  # max 3 findings per fn
            buggy_line = buggy_line.rstrip()
            if not buggy_line.strip():
                continue
            if fixed_line:
                fixed_line = fixed_line.rstrip()

            t0 = time.time()
            result = call_teacher_explainer(
                client, context, buggy_line, fixed_line
            )
            elapsed = time.time() - t0

            if result:
                stats["teacher_ok"] += 1
                severity = result.get("severity", "bug")
                message  = result.get("message", "").strip()

                # Basic quality check
                if len(message.split()) < 8:
                    continue

                findings.append({
                    "line_quote":    buggy_line,
                    "severity":      severity,
                    "message":       message,
                    "suggested_fix": fixed_line or "",
                    "confidence":    0.9,
                })
            else:
                stats["teacher_fail"] += 1

        # Deduplicate findings with identical line_quote
        seen_quotes = set()
        deduped = []
        for f in findings:
            if f["line_quote"] not in seen_quotes:
                seen_quotes.add(f["line_quote"])
                deduped.append(f)
        findings = deduped

        if args.dry_run:
            print(f"\n--- Example {i+1}/10: {pair_id} ---")
            print(f"Desc: {desc[:70]}")
            print(f"Context source: {'full file' if full_old else 'function only'}")
            print(f"Buggy fn (first 150): {buggy_fn[:150]}")
            print(f"Changed lines: {len(changed)}")
            print(f"Findings ({len(findings)}):")
            for fi, f in enumerate(findings):
                print(f"  [{f['severity']} {f['confidence']}]")
                print(f"  line_quote: {repr(f['line_quote'][:80])}")
                print(f"  message:    {f['message'][:150]}")
                print(f"  fix:        {repr(f['suggested_fix'][:80])}")
        else:
            label_row = {
                "id":              pair_id,
                "source":          "commitpackft_stage2",
                "code":            buggy_fn,
                "context":         context,
                "paired_clean":    fixed_fn,
                "bug_description": desc,
                "repo":            repo,
                "findings":        findings,
                "teacher_silent":  len(findings) == 0,
                "status":          "ok",
            }
            out_fh.write(json.dumps(label_row) + "\n")
            out_fh.flush()
            ckpt_fh.write(json.dumps({"id": pair_id}) + "\n")
            ckpt_fh.flush()
            stats["labels_written"] += 1

        if not args.dry_run and (i + 1) % 100 == 0:
            pct = (i + 1) / len(pairs) * 100
            print(f"  [{i+1:4d}/{len(pairs)}] {pct:.0f}% | "
                  f"ok={stats['teacher_ok']} "
                  f"fail={stats['teacher_fail']} "
                  f"no_file={stats['no_full_file']} "
                  f"no_diff={stats['no_diff']}")

    if not args.dry_run:
        if out_fh:  out_fh.close()
        if ckpt_fh: ckpt_fh.close()

    if args.dry_run:
        print(f"\n{'='*60}")
        print("DRY RUN SUMMARY")
        print(f"{'='*60}")
        print(f"  Teacher ok:     {stats['teacher_ok']}")
        print(f"  Teacher fail:   {stats['teacher_fail']}")
        print(f"  No full file:   {stats['no_full_file']}")
        print(f"  No diff:        {stats['no_diff']}")
        full_file_rate = (len(pairs) - stats['no_full_file']) / max(len(pairs), 1) * 100
        print(f"  Full file ctx:  {full_file_rate:.0f}% of examples")
        print(f"\n  If teacher_ok > 0 and messages look specific: proceed with full run")
    else:
        print(f"\n{'='*60}")
        print("GENERATION COMPLETE")
        print(f"{'='*60}")
        print(f"  Labels written: {stats['labels_written']:,}")
        print(f"  Teacher ok:     {stats['teacher_ok']:,}")
        print(f"  Teacher fail:   {stats['teacher_fail']:,}")
        print(f"  No full file:   {stats['no_full_file']:,}")
        print(f"  No diff:        {stats['no_diff']:,}")
        print(f"\n  Next: run stage2_validate_assemble.py")

if __name__ == "__main__":
    main()
