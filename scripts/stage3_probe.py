#!/usr/bin/env python3
"""
Stage 3 Step 6: 20-example val probe.
Runs BOTH the fine-tuned model AND the prompted baseline (same base model, no fine-tune)
on the same 20 val examples. Prints outputs side by side. Auto-flags:
  - JSON validity
  - Clean-handling (did it stay silent on clean examples?)
  - Specificity (vague hedge phrases)
  - Field completeness (all 5 fields present?)

Usage:
    CUDA_VISIBLE_DEVICES=2 python3 stage3_probe.py
"""

import os
import json
import random
from pathlib import Path

import torch
from unsloth import FastLanguageModel
from datasets import load_dataset

# ---------- Paths ----------
PROJECT      = Path.home() / "code_review_project"
VAL_PATH     = PROJECT / "data" / "final" / "val.jsonl"
FINETUNED    = PROJECT / "models" / "qwen3-14b-code-review"
BASE_MODEL   = "/usershome/cs671_user2/p16_blv/models/.hf_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18"

MAX_SEQ_LEN  = 2048
N_EXAMPLES   = 20
RANDOM_SEED  = 42

# Hedge phrases that signal vague / non-specific findings
HEDGE_PHRASES = [
    "might be", "could be a problem", "could be an issue",
    "possibly incorrect", "may not work", "may be incorrect",
    "it is possible", "in some cases", "in certain cases",
    "unclear", "not sure", "if the intention", "assumed to",
    "hypothetically", "this might", "this could potentially",
]

REQUIRED_FIELDS = {"line_quote", "severity", "message", "suggested_fix", "confidence"}
VALID_SEVERITIES = {"bug", "smell", "style", "nit"}


def load_val_sample(n, seed):
    ds = load_dataset("json", data_files=str(VAL_PATH), split="train")
    random.seed(seed)
    indices = random.sample(range(len(ds)), min(n, len(ds)))
    return [ds[i] for i in indices]


def get_ground_truth_label(example):
    """Returns 'clean' or 'bug' based on the gpt turn in the val example."""
    gpt_val = example["conversations"][1]["value"].strip()
    try:
        findings = json.loads(gpt_val)
        return "clean" if not findings else "bug"
    except Exception:
        return "unknown"


def build_prompt(user_content, tokenizer):
    """Render user message through Qwen3 chat template, enable_thinking=False."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate(model, tokenizer, prompt_text, max_new_tokens=512):
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            use_cache=True,
        )
    return tokenizer.decode(out[0][input_len:], skip_special_tokens=True).strip()


def parse_output(raw):
    """Try to parse model output as JSON array. Returns (findings_list_or_None, error_str)."""
    text = raw.strip()
    # Strip markdown fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
    # Strip think block if leaked
    if "<think>" in text:
        if "</think>" in text:
            text = text.split("</think>", 1)[1].strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed, None
        return None, f"parsed but not a list: {type(parsed)}"
    except json.JSONDecodeError as e:
        return None, str(e)


def audit_findings(findings):
    """Return dict of quality flags for a parsed findings list."""
    flags = []
    for i, f in enumerate(findings):
        missing = REQUIRED_FIELDS - set(f.keys())
        if missing:
            flags.append(f"  finding {i+1}: missing fields {missing}")
        sev = f.get("severity", "")
        if sev not in VALID_SEVERITIES:
            flags.append(f"  finding {i+1}: invalid severity '{sev}'")
        msg = f.get("message", "")
        hedges = [h for h in HEDGE_PHRASES if h in msg.lower()]
        if hedges:
            flags.append(f"  finding {i+1}: vague message (contains: {hedges})")
        if not f.get("line_quote", "").strip():
            flags.append(f"  finding {i+1}: empty line_quote")
    return flags


def run_probe(model, tokenizer, examples, model_label):
    results = []
    for i, ex in enumerate(examples):
        user_content = ex["conversations"][0]["value"]
        ground_truth = get_ground_truth_label(ex)
        prompt = build_prompt(user_content, tokenizer)
        raw = generate(model, tokenizer, prompt)
        findings, parse_err = parse_output(raw)

        result = {
            "index": i + 1,
            "ground_truth": ground_truth,
            "raw_output": raw,
            "findings": findings,
            "parse_err": parse_err,
        }
        results.append(result)

        # Print immediately so you see progress
        print(f"\n{'='*70}")
        print(f"[{model_label}] EXAMPLE {i+1}/{len(examples)} | ground_truth={ground_truth.upper()}")
        print(f"{'='*70}")

        # Show first 400 chars of code for context
        code_preview = user_content[:400].replace("\n", "\n  ")
        print(f"CODE PREVIEW:\n  {code_preview}{'...' if len(user_content) > 400 else ''}")

        print(f"\nRAW OUTPUT:\n{raw[:800]}{'...' if len(raw) > 800 else ''}")

        if parse_err:
            print(f"\n  [FLAG] JSON PARSE ERROR: {parse_err}")
        elif findings is not None:
            if not findings:
                label = "CORRECT SILENCE" if ground_truth == "clean" else "MISSED BUG"
                print(f"\n  Output: [] ({label})")
            else:
                print(f"\n  Output: {len(findings)} finding(s)")
                quality_flags = audit_findings(findings)
                if quality_flags:
                    print("  [FLAGS]:")
                    for flag in quality_flags:
                        print(f"    {flag}")
                else:
                    print("  [OK] all fields present, no hedges, valid severity")
                if ground_truth == "clean":
                    print(f"  [FLAG] FALSE POSITIVE -- emitted findings on clean example")

    return results


def summarize(results, model_label):
    total = len(results)
    json_ok      = sum(1 for r in results if r["parse_err"] is None)
    clean_exs    = [r for r in results if r["ground_truth"] == "clean"]
    bug_exs      = [r for r in results if r["ground_truth"] == "bug"]
    true_silence = sum(1 for r in clean_exs if r["findings"] is not None and not r["findings"])
    false_pos    = sum(1 for r in clean_exs if r["findings"])
    caught_bugs  = sum(1 for r in bug_exs  if r["findings"])
    missed_bugs  = sum(1 for r in bug_exs  if r["findings"] is not None and not r["findings"])

    print(f"\n{'#'*70}")
    print(f"SUMMARY: {model_label}")
    print(f"{'#'*70}")
    print(f"  Total examples:      {total}")
    print(f"  JSON valid:          {json_ok}/{total}")
    print(f"  Clean examples:      {len(clean_exs)}")
    print(f"    Correct silence:   {true_silence}/{len(clean_exs)}  (want high)")
    print(f"    False positives:   {false_pos}/{len(clean_exs)}  (want 0)")
    print(f"  Bug examples:        {len(bug_exs)}")
    print(f"    Caught bugs:       {caught_bugs}/{len(bug_exs)}  (want high)")
    print(f"    Missed bugs:       {missed_bugs}/{len(bug_exs)}  (want low)")
    return {
        "model": model_label,
        "json_valid": json_ok,
        "true_silence": true_silence,
        "false_positives": false_pos,
        "caught_bugs": caught_bugs,
        "missed_bugs": missed_bugs,
    }


def main():
    print(f"GPU: physical {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')} -> cuda:0")
    print(f"Loading {N_EXAMPLES} val examples (seed={RANDOM_SEED})...")
    examples = load_val_sample(N_EXAMPLES, RANDOM_SEED)
    gt_counts = {"clean": sum(1 for e in examples if get_ground_truth_label(e) == "clean"),
                 "bug":   sum(1 for e in examples if get_ground_truth_label(e) == "bug")}
    print(f"Sample: {gt_counts['bug']} bug examples, {gt_counts['clean']} clean examples")

    summaries = []

    # -- FINE-TUNED MODEL --------------------------------------------------
    print(f"\n{'*'*70}")
    print("LOADING FINE-TUNED MODEL")
    print(f"{'*'*70}")
    ft_model, ft_tokenizer = FastLanguageModel.from_pretrained(
        model_name     = str(FINETUNED),
        max_seq_length = MAX_SEQ_LEN,
        dtype          = None,
        load_in_4bit   = True,
    )
    FastLanguageModel.for_inference(ft_model)
    ft_results = run_probe(ft_model, ft_tokenizer, examples, "FINE-TUNED")
    summaries.append(summarize(ft_results, "FINE-TUNED"))

    # Free fine-tuned model before loading baseline
    del ft_model, ft_tokenizer
    torch.cuda.empty_cache()
    print("\nFine-tuned model freed. Loading baseline...")

    # -- BASELINE: same base model, no fine-tune, just prompted ------------
    print(f"\n{'*'*70}")
    print("LOADING BASELINE (prompted, no fine-tune)")
    print(f"{'*'*70}")
    base_model, base_tokenizer = FastLanguageModel.from_pretrained(
        model_name     = BASE_MODEL,
        max_seq_length = MAX_SEQ_LEN,
        dtype          = None,
        load_in_4bit   = True,
    )
    FastLanguageModel.for_inference(base_model)
    base_results = run_probe(base_model, base_tokenizer, examples, "BASELINE")
    summaries.append(summarize(base_results, "BASELINE"))

    # -- COMPARISON --------------------------------------------------------
    print(f"\n{'#'*70}")
    print("FINE-TUNED vs BASELINE COMPARISON")
    print(f"{'#'*70}")
    ft  = summaries[0]
    bas = summaries[1]
    print(f"  {'Metric':<25} {'Fine-tuned':>12} {'Baseline':>12}")
    print(f"  {'-'*50}")
    print(f"  {'JSON valid':<25} {ft['json_valid']:>12} {bas['json_valid']:>12}")
    print(f"  {'Correct silence':<25} {ft['true_silence']:>12} {bas['true_silence']:>12}")
    print(f"  {'False positives':<25} {ft['false_positives']:>12} {bas['false_positives']:>12}")
    print(f"  {'Caught bugs':<25} {ft['caught_bugs']:>12} {bas['caught_bugs']:>12}")
    print(f"  {'Missed bugs':<25} {ft['missed_bugs']:>12} {bas['missed_bugs']:>12}")

    out_path = PROJECT / "logs" / "stage3_probe_results.json"
    with open(out_path, "w") as f:
        json.dump({"fine_tuned": ft_results, "baseline": base_results,
                   "summary": summaries}, f, indent=2, default=str)
    print(f"\nFull results saved to {out_path}")
    print("\nPROBE COMPLETE.")


if __name__ == "__main__":
    main()
