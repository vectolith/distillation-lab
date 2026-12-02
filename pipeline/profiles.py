"""Training profiles. Torch-free so values can be inspected and asserted anywhere.

ash-prime and fyr-prima reproduce the beta 2.0.0 defaults exactly. ash-prime-8b is the
beta 3.0.0 single-T4 target; it is additive and does not change the other two.

T4 has no bf16: every profile uses fp16 compute and train_student asserts it.
"""
from __future__ import annotations

COMMON = dict(
    epochs=2.0, lora_r=16, lora_alpha=32, lora_dropout=0.05, warmup_ratio=0.03,
    batch_size=1, holdout=0.05,
    quant_type="nf4", double_quant=True, compute_dtype="float16",
    gradient_checkpointing=True, lr_scheduler="cosine",
)

PROFILES = {
    "ash-prime": dict(COMMON, model_id="Qwen/Qwen3-4B-Instruct-2507", lr=1.5e-4, seed=11,
                      max_len=1280, grad_accum=8, save_steps=25),
    "fyr-prima": dict(COMMON, model_id="Qwen/Qwen3-1.7B", lr=2e-4, seed=29,
                      max_len=1280, grad_accum=8, save_steps=25),
    # Qwen3-2507 only exists for 4B / 30B-A3B / 235B-A22B; the 8B is the hybrid
    # Qwen/Qwen3-8B, which honors enable_thinking=False.
        "ash-prime-8b": dict(COMMON, model_id="Qwen/Qwen3-8B", lr=1.5e-4, seed=11,
                             max_len=1024, grad_accum=16, save_steps=100),
        # Same 8B base, higher lr and its own seed so the pair does not collapse together.
        "fyr-prima-8b": dict(COMMON, model_id="Qwen/Qwen3-8B", lr=2e-4, seed=29,
                             max_len=1024, grad_accum=16, save_steps=100),
    }

DRIVE_CHECKPOINT_DIR_8B = "/content/drive/MyDrive/ash-prime-8b/checkpoints"
