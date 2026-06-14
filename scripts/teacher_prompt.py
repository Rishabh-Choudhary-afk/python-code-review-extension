"""
Teacher prompt for label generation.
Imported by the generation script — not run directly.
"""

# ── Few-shot examples (written by hand, verified correct) ────
# One bug example, one clean example.
# These are the most important part of the prompt —
# they show the teacher what "good output" looks like,
# and critically, that returning [] is acceptable.

FEW_SHOT_EXAMPLES = [
    {
        "code": '''def divide_total(values, count):
    total = 0
    for v in values:
        total += v
    return total / count''',
        "description": "",
        "output": [
            {
                "line_quote": "    return total / count",
                "severity": "bug",
                "message": "Divides by count without checking if count is zero. Raises ZeroDivisionError when count is 0.",
                "suggested_fix": "    return total / count if count != 0 else 0",
                "confidence": 0.95
            }
        ]
    },
    {
        "code": '''def get_username(user_id, db):
    user = db.find(user_id)
    if user is None:
        return None
    return user.name''',
        "description": "",
        "output": []
    },
    {
        "code": '''def load_config(filepath):
    with open(filepath) as f:
        data = json.load(f)
    return data.get("settings", {})''',
        "description": "Wrong variable used in function parameter",
        "output": [
            {
                "line_quote": "    with open(filepath) as f:",
                "severity": "bug",
                "message": "File opened without specifying encoding. On systems where default encoding is not UTF-8 this will silently read config files incorrectly.",
                "suggested_fix": "    with open(filepath, encoding='utf-8') as f:",
                "confidence": 0.75
            }
        ]
    },
    {
        "code": '''def merge_lists(list_a, list_b=[]):
    for item in list_a:
        list_b.append(item)
    return list_b''',
        "description": "",
        "output": [
            {
                "line_quote": "def merge_lists(list_a, list_b=[]):",
                "severity": "bug",
                "message": "Mutable default argument list_b=[] is shared across all calls. Appending to it in one call permanently modifies the default for future calls.",
                "suggested_fix": "def merge_lists(list_a, list_b=None):",
                "confidence": 0.97
            }
        ]
    },
]


def build_prompt(code: str, description: str = "") -> list[dict]:
    """
    Build the messages list for the teacher model.
    Returns a list of dicts in OpenAI chat format.

    code:        the buggy (or clean) Python code to review
    description: optional high-level bug description from PyResBugs
                 (never the fix — only what kind of bug it is)
    """

    system_msg = """You are a precise Python code reviewer. Your job is to identify genuine issues in Python code.

RULES — read carefully:
1. If the code looks correct, return an empty JSON array []. This is a valid and expected response.
2. Do NOT invent issues to justify returning something. Silence is better than a false finding.
3. Quote the offending line EXACTLY as it appears — same indentation, same spacing, character for character. Do not paraphrase or reformat the line.
4. Output ONLY a valid JSON array. No markdown, no explanation text before or after, no code fences.
5. Be specific in the message field — explain exactly what is wrong and why, not just "this might error".

OUTPUT FORMAT — a JSON array of objects, each with these exact fields:
  line_quote    : the offending line copied verbatim from the code shown
  severity      : one of "bug", "smell", "style", "nit"
  message       : specific explanation of what is wrong and why
  suggested_fix : the corrected version of that exact line
  confidence    : float 0.0-1.0 representing your certainty"""

    # Build few-shot turns
    messages = [{"role": "system", "content": system_msg}]

    for ex in FEW_SHOT_EXAMPLES:
        # User turn
        user_content = "Review this Python code:\n\n```python\n" + ex["code"] + "\n```"
        if ex["description"]:
            user_content += f"\n\nContext: {ex['description']}"
        messages.append({"role": "user", "content": user_content})

        # Assistant turn — the expected output
        import json
        messages.append({
            "role": "assistant",
            "content": json.dumps(ex["output"], indent=2)
        })

    # Final user turn — the actual code to review
    user_content = "Review this Python code:\n\n```python\n" + code + "\n```"
    if description:
        user_content += f"\n\nContext: {description}"
    messages.append({"role": "user", "content": user_content})

    return messages


# ── JSON schema for guided decoding ─────────────────────────
# vLLM guided decoding enforces this schema on every output token.
# This means the model physically cannot produce malformed JSON.

RESPONSE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "line_quote":    {"type": "string"},
            "severity":      {"type": "string", "enum": ["bug", "smell", "style", "nit"]},
            "message":       {"type": "string"},
            "suggested_fix": {"type": "string"},
            "confidence":    {"type": "number", "minimum": 0.0, "maximum": 1.0}
        },
        "required": ["line_quote", "severity", "message", "suggested_fix", "confidence"]
    }
}
