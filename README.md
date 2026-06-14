# Python Code Review Extension

A VS Code extension that reviews Python code on save using a fine-tuned Qwen3-14B model.
Fully local, zero cloud, privacy-preserving.

## What this is
- Fine-tuned Qwen3-14B (QLoRA) on real Python bug-fix commits (CommitPackFT + PyResBugs)
- Structured JSON findings: bug/smell/style/nit with line_quote, message, suggested_fix
- VS Code extension with inline squiggles and sidebar panel
- FastAPI backend with NDJSON streaming
- Zero spend, runs entirely on local hardware via Ollama

## Model
Download the quantized model (Q4_K_M GGUF) from Hugging Face: [coming soon]

## Pipeline stages
- Stage 1: Dataset construction (PyResBugs + CommitPackFT + Ruff labels)
- Stage 2: Diff-anchored teacher labeling (Qwen3-32B)
- Stage 3: QLoRA fine-tuning (Qwen3-14B, Unsloth, single A6000)
- Stage 4: FastAPI backend (coming soon)
- Stage 5: VS Code extension (coming soon)

## Results
Fine-tuned vs prompted baseline (same base model, 20-example val probe):
- JSON valid: 18/20 vs 12/20
- Correct silence on clean code: 5/5 vs 0/5
- False positives: 0/5 vs 2/5
- Bug recall: 13/15 vs 10/15

## Requirements
- Ollama with Qwen3-14B-code-review model loaded
- Python 3.10+, FastAPI, VS Code
