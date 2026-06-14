import json
from pathlib import Path
from openai import OpenAI
from teacher_prompt_v2 import build_prompt, RESPONSE_SCHEMA

client = OpenAI(base_url="http://127.0.0.1:8001/v1", api_key="not-needed")

BASE = Path.home() / "code_review_project" / "data"
with open(BASE / "deduped" / "buggy_pairs.jsonl") as f:
    for line in f:
        row = json.loads(line)
        if "pyresbugs" in row["source"]:
            break

code = row["code"].expandtabs(4)
desc = row.get("bug_description", "")
messages = build_prompt(code, desc)

row_id = row.get("id", "unknown")
sys_len = len(messages[0]["content"])
total_chars = sum(len(str(m)) for m in messages)
print(f"Example ID: {row_id}")
print(f"Code (80 chars): {repr(code[:80])}")
print(f"Num messages: {len(messages)}")
print(f"System prompt chars: {sys_len}")
print(f"Total prompt chars: {total_chars}")

print("\n=== TEST 1: No guided_json (free-form) ===")
r1 = client.chat.completions.create(
    model="Qwen/Qwen3-32B", messages=messages,
    max_tokens=256, temperature=0.1,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(f"finish_reason: {r1.choices[0].finish_reason}")
print(f"content: {repr(r1.choices[0].message.content[:300])}")

print("\n=== TEST 2: guided_json + enable_thinking False ===")
r2 = client.chat.completions.create(
    model="Qwen/Qwen3-32B", messages=messages,
    max_tokens=256, temperature=0.1,
    extra_body={"guided_json": RESPONSE_SCHEMA,
                "chat_template_kwargs": {"enable_thinking": False}},
)
print(f"finish_reason: {r2.choices[0].finish_reason}")
print(f"content: {repr(r2.choices[0].message.content[:300])}")

print("\n=== TEST 3: guided_json only (no enable_thinking kwarg) ===")
r3 = client.chat.completions.create(
    model="Qwen/Qwen3-32B", messages=messages,
    max_tokens=256, temperature=0.1,
    extra_body={"guided_json": RESPONSE_SCHEMA},
)
print(f"finish_reason: {r3.choices[0].finish_reason}")
content3 = r3.choices[0].message.content or ""
print(f"content: {repr(content3[:300])}")

print("\n=== TEST 4: Original v1 prompt format, guided_json + no thinking ===")
from teacher_prompt import build_prompt as build_v1, RESPONSE_SCHEMA as RS_V1
msgs_v1 = build_v1(code, desc)
r4 = client.chat.completions.create(
    model="Qwen/Qwen3-32B", messages=msgs_v1,
    max_tokens=256, temperature=0.1,
    extra_body={"guided_json": RS_V1,
                "chat_template_kwargs": {"enable_thinking": False}},
)
print(f"finish_reason: {r4.choices[0].finish_reason}")
print(f"content: {repr(r4.choices[0].message.content[:300])}")
