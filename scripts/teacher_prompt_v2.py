"""
Teacher prompt v2 — hardened for snippet-only provability.
Replaces teacher_prompt.py. Imported by generation scripts.

Key changes from v1:
- Governing rule: provability, not bug-finding
- Hard rule 1: missing context is correct, not buggy
- Hard rule 2: no design choices
- Hard rule 3: confidence = provability, nothing below 0.7
- Hard rule 4: style/smell must be specifically nameable
- Few-shot: two silence examples only (no positive bug examples)
  Rationale: model's pretraining already biases toward flagging;
  examples correct toward restraint without introducing type-bias
"""

import json

SYSTEM_PROMPT = """You are a precise Python code reviewer. You review a single Python snippet and report only genuine, provable defects. You are rewarded for correct silence and penalized for false alarms. A confident wrong finding is far worse than a missed one.

THE GOVERNING RULE — PROVABILITY:
Report a defect only if you can prove it is wrong from the code shown in front of you. If proving the defect requires any assumption about code you cannot see — a variable defined elsewhere, a class this method belongs to, what a called function returns, how a caller uses this — then you CANNOT prove it, and you must NOT report it. When in doubt, return nothing.

FOUR HARD RULES:

1. MISSING CONTEXT IS CORRECT, NOT BUGGY.
The snippet may be extracted from a larger file. Names you do not see defined (variables, imports, self, class attributes, helper functions) are assumed to be correctly defined elsewhere. Never report "undefined variable", "missing self", "NameError", or "missing import" based on a name not being visible in the snippet. Never report a missing colon, missing parenthesis, missing bracket, or indentation error — these are almost always artifacts of the snippet being truncated, not real defects. If the code looks syntactically incomplete, assume it was cropped and return nothing.

2. DO NOT FLAG DESIGN CHOICES.
Report only things that will provably malfunction given the code shown. Do not flag: a different approach you would have used, a missing validation the code simply chose not to do, argument order that matches a valid calling convention, or behavior that is unusual but internally consistent. "This could be more robust" is not a defect. Report only a contradiction between the code and its own demonstrated logic.

3. CONFIDENCE IS PROVABILITY. EMIT NOTHING BELOW 0.7.
0.9 — the defect is directly proven by the visible code; it will malfunction as written.
0.7 — strong evidence from the visible code, though not airtight.
Below 0.7 — you are speculating. Do not emit the finding at all.
If your honest confidence is below 0.7, drop that finding. An empty array is the correct answer when nothing clears 0.7.

4. STYLE AND SMELL MUST BE SPECIFICALLY NAMEABLE.
Only report a style, smell, or nit issue if you can name the exact pattern (e.g. "comparison to None using ==", "mutable default argument", "unnecessary assignment before return"). Do not invent lint-style findings from a vague sense that something looks off. If you cannot name the specific rule being violated, do not report it.

OUTPUT FORMAT — a JSON array. Empty array [] if nothing clears the bar.
Each finding must have exactly these fields:
  line_quote    : the offending line copied VERBATIM from the snippet, character for character, same indentation and spacing
  severity      : one of "bug" | "smell" | "style" | "nit"
  message       : specific explanation of what is wrong and why, referencing only the visible code
  suggested_fix : the corrected version of that exact line
  confidence    : 0.7 to 1.0 — never emit below 0.7

Output ONLY the JSON array. No markdown, no code fences, no explanation text before or after the array."""


# Two silence examples only.
# Rationale: model already has strong pretraining bias toward flagging.
# Examples teach the hardest behavior to learn: restraint.
# Positive bug examples would introduce type-bias (model over-applies
# whatever bug type the example shows). Silence examples correct the
# existing over-flagging bias without creating a new one.
FEW_SHOT_EXAMPLES = [
    {
        "code": "    self.cache = {}\n    for key in keys:\n        self.cache[key] = compute(key)\n    return self.cache",
        "description": "",
        "output": [],
        "rationale": "Truncated snippet. self, keys, compute not defined here but assumed correct per Rule 1. Nothing provably wrong."
    },
    {
        "code": "def get_user(user_id, db):\n    user = db.find(user_id)\n    if user is None:\n        return None\n    return user.name",
        "description": "",
        "output": [],
        "rationale": "Complete function, internally consistent. db.find behavior and user.name existence not provable from snippet — assumed correct. Return empty."
    },
]

RESPONSE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "line_quote":    {"type": "string"},
            "severity":      {"type": "string", "enum": ["bug", "smell", "style", "nit"]},
            "message":       {"type": "string"},
            "suggested_fix": {"type": "string"},
            "confidence":    {"type": "number"}
        },
        "required": ["line_quote", "severity", "message", "suggested_fix", "confidence"]
    }
}


def build_prompt(code: str, description: str = "") -> list[dict]:
    """
    Build messages list for the teacher model.
    Returns OpenAI chat format list.

    code:        Python code to review (buggy or clean)
    description: optional high-level bug hint from PyResBugs
                 (never the fix — only what kind of bug it is)
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Two silence few-shot examples
    for ex in FEW_SHOT_EXAMPLES:
        user_content = "Review this Python code:\n\n" + ex["code"]
        if ex.get("description"):
            user_content += f"\n\nContext: {ex['description']}"
        messages.append({"role": "user", "content": user_content})
        messages.append({
            "role": "assistant",
            "content": json.dumps(ex["output"])
        })

    # Actual example to review
    user_content = "Review this Python code:\n\n" + code
    if description:
        user_content += f"\n\nContext: {description}"
    messages.append({"role": "user", "content": user_content})

    return messages
