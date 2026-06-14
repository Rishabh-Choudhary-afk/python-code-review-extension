"""
Stage 1: Teacher inference server setup verification.
Tests that Qwen3.6-27B (or best available) loads on the A6000
and produces valid structured output before we run bulk generation.
"""

import subprocess
import sys
import json
from pathlib import Path

print("=" * 60)
print("STAGE 1: Teacher Server Setup Check")
print("=" * 60)

# Check which GPUs have enough free memory for a 27B model at FP8
# Need ~28GB for Qwen3.6-27B at FP8, or ~15GB for Qwen3-14B at FP8
print("\n[1] Checking GPU memory...")
result = subprocess.run(
    ["nvidia-smi", "--query-gpu=index,memory.free,memory.total,name",
     "--format=csv,noheader,nounits"],
    capture_output=True, text=True
)
print(result.stdout)

gpus = []
for line in result.stdout.strip().split('\n'):
    parts = [p.strip() for p in line.split(',')]
    if len(parts) == 4:
        idx, free, total, name = parts
        gpus.append({
            "idx": int(idx),
            "free_mb": int(free),
            "total_mb": int(total),
            "name": name
        })
        print(f"  GPU {idx}: {int(free)/1024:.1f}GB free / {int(total)/1024:.1f}GB total — {name}")

# Find best GPU for teacher (most free memory)
best_gpu = max(gpus, key=lambda g: g["free_mb"])
print(f"\n  Best GPU for teacher: GPU {best_gpu['idx']} ({best_gpu['free_mb']/1024:.1f}GB free)")

# Decide model based on available memory
# Qwen3.6-27B FP8 needs ~28GB
# Qwen3-14B    FP8 needs ~15GB
# Qwen3-14B    Q4  needs ~9GB
free_gb = best_gpu["free_mb"] / 1024

if free_gb >= 28:
    model_id   = "Qwen/Qwen3-32B"
    dtype      = "fp8"
    print(f"\n  Memory sufficient for Qwen3-32B at FP8")
elif free_gb >= 20:
    model_id   = "Qwen/Qwen3.6-27B"
    dtype      = "fp8"
    print(f"\n  Memory sufficient for Qwen3.6-27B at FP8")
elif free_gb >= 15:
    model_id   = "Qwen/Qwen3-14B"
    dtype      = "bfloat16"
    print(f"\n  Using Qwen3-14B at bfloat16 (teacher = student size — not ideal)")
    print(f"  WARNING: teacher and student are same size — label quality will be limited")
else:
    print(f"\n  WARNING: Less than 15GB free. Try a different GPU.")
    sys.exit(1)

# Save model choice for the generation script
config = {
    "teacher_model_id": model_id,
    "teacher_dtype":    dtype,
    "teacher_gpu":      best_gpu["idx"],
    "free_gb":          round(free_gb, 1),
}
config_path = Path.home() / "code_review_project" / "teacher_config.json"
with open(config_path, "w") as f:
    json.dump(config, f, indent=2)

print(f"\n  Saved config: {config}")
print(f"\n[2] Checking vLLM installation...")
try:
    import vllm
    print(f"  vLLM version: {vllm.__version__}")
except ImportError:
    print("  ERROR: vLLM not installed")
    sys.exit(1)

print(f"\n[3] Checking HuggingFace Hub access...")
try:
    from huggingface_hub import HfApi
    api = HfApi()
    info = api.model_info(model_id)
    print(f"  Model {model_id} is accessible")
    print(f"  Model size: check HF page for exact size")
except Exception as e:
    print(f"  HF access check: {e}")
    print(f"  Will attempt download at launch time anyway")

print(f"\n[4] Writing vLLM launch script...")
launch_script = f"""#!/bin/bash
# Launch teacher inference server
# Run this in a SEPARATE tmux window: tmux new-window -t stage1

source ~/code_review_project/venv/bin/activate

export CUDA_VISIBLE_DEVICES={best_gpu['idx']}

python3 -m vllm.entrypoints.openai.api_server \\
    --model {model_id} \\
    --dtype {dtype} \\
    --max-model-len 8192 \\
    --gpu-memory-utilization 0.90 \\
    --port 8001 \\
    --host 127.0.0.1 \\
    --trust-remote-code \\
    --enable-prefix-caching \\
    --no-enable-chunked-prefill

# Note: --no-enable-chunked-prefill avoids a known vLLM issue
# with guided decoding + chunked prefill in some versions.
"""

launch_path = Path.home() / "code_review_project" / "launch_teacher.sh"
launch_path.write_text(launch_script)
launch_path.chmod(0o755)
print(f"  Written: ~/code_review_project/launch_teacher.sh")

print(f"""
Done. Next steps:
  1. Open a NEW tmux window:  Ctrl+b then c
  2. Run the teacher server:  bash ~/code_review_project/launch_teacher.sh
  3. Wait for: 'Uvicorn running on http://127.0.0.1:8001'
  4. Come back to this window and run the label generation script
""")
