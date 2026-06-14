#!/usr/bin/env python3
"""
Stage 3: QLoRA fine-tuning of Qwen3-14B for Python code review.
Pinned to GPU 2 (teacher freed from GPUs 2+6). Run inside tmux.

Usage:
    python3 stage3_finetune.py --dry-run   # ~8 steps on 10 examples, verify wiring, generate sample, no save
    python3 stage3_finetune.py             # full 3-epoch run, saves merged model
"""

import os
# MUST be set before importing torch/unsloth. Maps physical GPU 2 -> cuda:0 in-process.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import argparse
import json
from pathlib import Path

import torch
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

# ---------- Paths ----------
PROJECT        = Path.home() / "code_review_project"
DATA_DIR       = PROJECT / "data" / "final"
TRAIN_PATH     = DATA_DIR / "train.jsonl"
VAL_PATH       = DATA_DIR / "val.jsonl"
OUTPUT_DIR     = PROJECT / "models" / "qwen3-14b-code-review"
CHECKPOINT_DIR = PROJECT / "checkpoints" / "stage3"

# ---------- Hyperparameters (locked) ----------
MODEL_NAME    = "/usershome/cs671_user2/p16_blv/models/.hf_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18"
MAX_SEQ_LEN   = 2048
LORA_R        = 16
LORA_ALPHA    = 32
LEARNING_RATE = 2e-4
EPOCHS        = 3
BATCH_PER_DEV = 2
GRAD_ACCUM    = 4

# Qwen3 chat-format markers for assistant-only loss masking
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART    = "<|im_start|>assistant\n"


def load_model():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name     = MODEL_NAME,
        max_seq_length = MAX_SEQ_LEN,
        dtype          = None,      # auto (bf16 on A6000)
        load_in_4bit   = True,      # QLoRA
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r                          = LORA_R,
        lora_alpha                 = LORA_ALPHA,
        lora_dropout               = 0,
        bias                       = "none",
        target_modules             = ["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing = "unsloth",
        random_state               = 3407,
    )
    return model, tokenizer


def to_text(example, tokenizer):
    """ShareGPT (from/value) -> Qwen3 chat-template text. enable_thinking=False: no <think> blocks."""
    role_map = {"human": "user", "gpt": "assistant", "system": "system"}
    messages = [{"role": role_map[t["from"]], "content": t["value"]}
                for t in example["conversations"]]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize              = False,
        add_generation_prompt = False,
        enable_thinking       = False,
    )
    return {"text": text}


def build_datasets(tokenizer, dry_run):
    train = load_dataset("json", data_files=str(TRAIN_PATH), split="train")
    val   = load_dataset("json", data_files=str(VAL_PATH),   split="train")
    if dry_run:
        train = train.select(range(min(10, len(train))))
        val   = val.select(range(min(4, len(val))))
    train = train.map(lambda e: to_text(e, tokenizer), remove_columns=train.column_names)
    val   = val.map(  lambda e: to_text(e, tokenizer), remove_columns=val.column_names)
    return train, val


def verify_masking(trainer, tokenizer):
    """Confirm assistant-only loss: unmasked portion must be ONLY the JSON answer (+ end token)."""
    sample = trainer.train_dataset[0]
    kept = [i for i, l in zip(sample["input_ids"], sample["labels"]) if l != -100]
    print("\n" + "=" * 70)
    print("MASKING CHECK - loss is computed ONLY on the text below.")
    print("It should be the assistant JSON array (and end token), nothing else:")
    print("-" * 70)
    print(tokenizer.decode(kept))
    print("=" * 70 + "\n")


def generate_sample(model, tokenizer, n=2):
    """Wiring check: generate on held-out val prompts, print RAW output, flag leakage."""
    val = load_dataset("json", data_files=str(VAL_PATH), split="train").select(range(n))
    FastLanguageModel.for_inference(model)
    for i in range(n):
        user_msg = val[i]["conversations"][0]["value"]
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize              = True,
            add_generation_prompt = True,
            enable_thinking       = False,
            return_tensors        = "pt",
        ).to("cuda")
        out = model.generate(input_ids=ids, max_new_tokens=512, do_sample=False, use_cache=True)
        decoded = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
        print("\n" + "#" * 70)
        print(f"SAMPLE {i+1} - RAW MODEL OUTPUT (special tokens shown):")
        print("#" * 70)
        print(decoded)
        print("-" * 70)
        print(f"  contains <think> ........ {'YES <-- thinking NOT suppressed' if '<think>' in decoded else 'no'}")
        print(f"  contains <|im_start|> ... {'YES <-- role marker LEAKED' if '<|im_start|>' in decoded else 'no'}")
        clean = decoded.replace("<|im_end|>", "").strip()
        print(f"  starts as JSON array .... {'yes' if clean.startswith('[') else 'NO <-- not array-shaped'}")
        try:
            json.loads(clean)
            print("  parses as JSON .......... yes")
        except Exception as ex:
            print(f"  parses as JSON .......... no ({type(ex).__name__}) [shape-only check pre-training]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"GPU visible to process: physical {os.environ['CUDA_VISIBLE_DEVICES']} (-> cuda:0)")
    print("Loading model (first run downloads ~28GB, 20-30 min)...")
    model, tokenizer = load_model()

    train_ds, val_ds = build_datasets(tokenizer, args.dry_run)
    print(f"Train examples: {len(train_ds)} | Val examples: {len(val_ds)}")

    common = dict(
        output_dir                  = str(CHECKPOINT_DIR / ("dryrun" if args.dry_run else "")),
        dataset_text_field          = "text",
        max_seq_length              = MAX_SEQ_LEN,
        per_device_train_batch_size = BATCH_PER_DEV,
        gradient_accumulation_steps = GRAD_ACCUM,
        learning_rate               = LEARNING_RATE,
        logging_steps               = 1,
        optim                       = "adamw_8bit",
        weight_decay                = 0.01,
        lr_scheduler_type           = "linear",
        seed                        = 3407,
        bf16                        = is_bfloat16_supported(),
        fp16                        = not is_bfloat16_supported(),
        report_to                   = "none",
        dataset_num_proc            = 2,
    )
    if args.dry_run:
        cfg = SFTConfig(max_steps=8, warmup_steps=2,
                        eval_strategy="no", save_strategy="no", **common)
    else:
        cfg = SFTConfig(num_train_epochs=EPOCHS, warmup_steps=5,
                        per_device_eval_batch_size=BATCH_PER_DEV,
                        eval_strategy="epoch", save_strategy="epoch", **common)

    trainer = SFTTrainer(
        model         = model,
        tokenizer     = tokenizer,
        train_dataset = train_ds,
        eval_dataset  = val_ds,
        args          = cfg,
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part = INSTRUCTION_PART,
        response_part    = RESPONSE_PART,
    )

    if args.dry_run:
        verify_masking(trainer, tokenizer)

    print("Starting training...")
    stats = trainer.train()
    print(f"\nTrain runtime: {stats.metrics.get('train_runtime', '?')}s "
          f"| final loss: {stats.metrics.get('train_loss', '?')}")

    if args.dry_run:
        print("\nDry run: generating on held-out val prompts to verify template wiring...")
        generate_sample(model, tokenizer, n=2)
        print("\nDRY RUN DONE. PASS = no <think>, no <|im_start|> leak, output is [ ... ]-shaped,")
        print("loss finite, no OOM. Content quality NOT judged here (only ~8 steps trained).")
        return

    print(f"\nSaving merged 16-bit model to {OUTPUT_DIR} ...")
    model.save_pretrained_merged(str(OUTPUT_DIR), tokenizer, save_method="merged_16bit")
    print("Saved. Next: 20-example val probe (Step 6), then GGUF Q4_K_M (Step 7).")


if __name__ == "__main__":
    main()
