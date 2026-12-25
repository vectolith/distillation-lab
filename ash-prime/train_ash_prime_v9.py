#!/usr/bin/env python3
"""ASH PRIME v9 supervised fine-tuning.

Two GPUs, DDP, 4-bit NF4 LoRA over the v9 chat corpus. Every epoch ends with an
evaluation, an adapter save, and a push to the model hub, in that order, so a dead
session never loses a finished epoch.

The checkpoint id is read from MODEL_ID at run time (environment, work/.private/model.env
or a secret). It is never written down and never printed.
"""

from __future__ import annotations

import gc
import inspect
import json
import os
import time
import traceback

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

MAX_SEQ_LENGTH = 1024
FALLBACK_SEQ_LENGTH = 768
PER_DEVICE_BATCH = 1
GRAD_ACCUM = 8
EPOCHS = 3
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.0
MAX_GRAD_NORM = 1.0
LR_FLOOR = 1e-6
LOGGING_STEPS = 10
SAVE_TOTAL_LIMIT = 2
SEED = 42

LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

OUTPUT_DIR = "outputs/ash-prime-v9"
TRAIN_FILE = os.path.join("data", "train.jsonl")
VAL_FILE = os.path.join("data", "val.jsonl")
PACKING = False  # one record per sequence, no packing
OOM_FLAG = os.path.join(OUTPUT_DIR, ".oom")


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #
def resolve_model_id() -> str:
    value = (os.environ.get("MODEL_ID") or "").strip()
    if value:
        return value

    env_file = os.path.join("work", ".private", "model.env")
    if os.path.isfile(env_file):
        with open(env_file, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("MODEL_ID="):
                    value = line.split("=", 1)[1].strip().strip("\"'")
                    if value:
                        return value

    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        value = (UserSecretsClient().get_secret("MODEL_ID") or "").strip()
        if value:
            return value
    except Exception:
        pass

    raise SystemExit(
        "MODEL_ID is not set. Put MODEL_ID=<id> in work/.private/model.env "
        "or export MODEL_ID before running."
    )


def resolve_hf_token() -> str:
    value = (os.environ.get("HF_TOKEN") or "").strip()
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
    except Exception:
        return ""


def ddp_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main() -> bool:
    return ddp_rank() == 0


def say(message: str) -> None:
    if is_main():
        print(message, flush=True)


def require_two_gpus() -> None:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != 2:
        raise SystemExit(
            f"WORLD_SIZE is {world}. Launch with torchrun --nproc_per_node=2; "
            "this run never falls back to a single card."
        )
    if torch.cuda.device_count() < 2:
        raise SystemExit(f"only {torch.cuda.device_count()} visible GPUs, two are required")


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def render(tokenizer, messages: list[dict]) -> str:
    tools = None
    for message in messages:
        if isinstance(message.get("tools"), list):
            tools = message["tools"]
            break
    clean = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
    ]
    kwargs = {"tools": tools} if tools else {}
    return tokenizer.apply_chat_template(
        clean, tokenize=False, add_generation_prompt=False, **kwargs
    )


def build_dataset(rows: list[dict], tokenizer, seq_len: int) -> Dataset:
    features = []
    for row in rows:
        text = render(tokenizer, row["messages"])
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=seq_len,
            return_attention_mask=True,
        )
        ids = encoded["input_ids"]
        if len(ids) < 2:
            continue
        features.append(
            {
                "input_ids": ids,
                "attention_mask": encoded["attention_mask"],
                "labels": list(ids),
            }
        )
    return Dataset.from_list(features)


class PadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        width = max(len(row["input_ids"]) for row in batch)
        input_ids, attention, labels = [], [], []
        for row in batch:
            pad = width - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [self.pad_token_id] * pad)
            attention.append(row["attention_mask"] + [0] * pad)
            labels.append(row["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


# --------------------------------------------------------------------------- #
# callbacks
# --------------------------------------------------------------------------- #
class ThroughputCallback(TrainerCallback):
    """Measures real seconds per iteration and reports an ETA from that number."""

    def __init__(self) -> None:
        self.started = None
        self.measured = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if self.started is None or not is_main():
            return
        if state.global_step < 20:
            return
        if self.measured is None:
            self.measured = (time.time() - self.started) / state.global_step
        if state.global_step == 20 or state.global_step % 100 == 0:
            total = state.max_steps
            remaining = max(total - state.global_step, 0)
            eta = remaining * self.measured
            print(
                f"step {state.global_step}/{total} "
                f"{self.measured:.3f} s/iter "
                f"eta {eta / 60:.1f} min",
                flush=True,
            )


class EpochArtifacts(TrainerCallback):
    """After each epoch evaluation: save the adapter, then push that epoch."""

    def __init__(self, tokenizer, run_config: dict) -> None:
        self.tokenizer = tokenizer
        self.run_config = run_config
        self.pending_epoch = None
        self.failed: list[int] = []

    def on_epoch_end(self, args, state, control, **kwargs):
        self.pending_epoch = int(round(state.epoch or 0))

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if self.pending_epoch is None:
            return
        epoch = self.pending_epoch
        self.pending_epoch = None
        if not state.is_world_process_zero:
            return

        path = os.path.join(OUTPUT_DIR, f"epoch-{epoch}")
        model = kwargs.get("model")
        if model is not None:
            model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        say(f"epoch {epoch}: adapter saved to {path}")

        if not push_epoch(epoch, path, metrics or {}):
            self.failed.append(epoch)


def push_epoch(epoch: int, path: str, metrics: dict | None = None) -> bool:
    try:
        import push_adapters

        push_adapters.push(
            epoch=epoch,
            adapter_dir=path,
            metrics=metrics or {},
            run_config=RUN_CONFIG,
        )
        say(f"epoch {epoch}: pushed to the model hub")
        return True
    except Exception:  # noqa: BLE001
        print(f"epoch {epoch}: push failed, will retry at the end", flush=True)
        traceback.print_exc()
        return False


RUN_CONFIG: dict = {}


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def build_model(model_id: str, rank: int):
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant_config,
        torch_dtype=torch.float16,
        device_map={"": f"cuda:{rank}"},
    )
    model.config.use_cache = False

    kwargs = {"use_gradient_checkpointing": True}
    params = inspect.signature(prepare_model_for_kbit_training).parameters
    if "gradient_checkpointing_kwargs" in params:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    model = prepare_model_for_kbit_training(model, **kwargs)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora)
    return model


def build_training_arguments():
    kwargs = {
        "output_dir": OUTPUT_DIR,
        "per_device_train_batch_size": PER_DEVICE_BATCH,
        "per_device_eval_batch_size": PER_DEVICE_BATCH,
        "gradient_accumulation_steps": GRAD_ACCUM,
        "num_train_epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": WARMUP_RATIO,
        "weight_decay": WEIGHT_DECAY,
        "max_grad_norm": MAX_GRAD_NORM,
        "optim": "paged_adamw_8bit",
        "fp16": True,
        "bf16": False,
        "tf32": False,
        "logging_steps": LOGGING_STEPS,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": SAVE_TOTAL_LIMIT,
        "load_best_model_at_end": False,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "report_to": [],
        "seed": SEED,
        "data_seed": SEED,
        "remove_unused_columns": False,
        "dataloader_pin_memory": True,
    }

    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" not in params and "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    if "tf32" not in params:
        kwargs.pop("tf32", None)

    from transformers.optimization import get_cosine_schedule_with_warmup

    if "min_lr_rate" in inspect.signature(get_cosine_schedule_with_warmup).parameters:
        kwargs["lr_scheduler_kwargs"] = {"min_lr_rate": LR_FLOOR / LEARNING_RATE}

    kwargs = {k: v for k, v in kwargs.items() if k in params}
    return TrainingArguments(**kwargs)


def count_trainable(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def run(seq_len: int, tokenizer, model_id: str):
    rank = local_rank()
    train_rows = read_jsonl(TRAIN_FILE)
    val_rows = read_jsonl(VAL_FILE)
    say(f"train records {len(train_rows)}, val records {len(val_rows)}, seq len {seq_len}")

    train_ds = build_dataset(train_rows, tokenizer, seq_len)
    val_ds = build_dataset(val_rows, tokenizer, seq_len)
    say(f"tokenized train {len(train_ds)}, val {len(val_ds)}")

    model = build_model(model_id, rank)
    trainable, total = count_trainable(model)
    say(f"trainable parameters {trainable:,} of {total:,} ({100 * trainable / total:.3f} percent)")

    collator = PadCollator(tokenizer.pad_token_id)
    artifacts = EpochArtifacts(tokenizer, RUN_CONFIG)
    trainer = Trainer(
        model=model,
        args=build_training_arguments(),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[ThroughputCallback(), artifacts],
    )
    return trainer, artifacts, trainable, total


def is_oom(exc: BaseException) -> bool:
    """OOM reaches us either as a dedicated error or as a RuntimeError with a message."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cuda error: out of memory" in text


def signal_oom(seq_len: int) -> None:
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(OOM_FLAG, "w", encoding="utf-8") as fh:
            fh.write(f"rank={ddp_rank()} seq_len={seq_len}\n")
    except Exception:
        pass


def oom_seen() -> bool:
    return os.path.exists(OOM_FLAG)


def main() -> int:
    started = time.time()
    require_two_gpus()
    rank = local_rank()
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if is_main() and os.path.exists(OOM_FLAG):
        os.remove(OOM_FLAG)

    model_id = resolve_model_id()
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=resolve_hf_token() or None)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    say(f"tokenizer ready, vocab {len(tokenizer)}")

    RUN_CONFIG.clear()
    RUN_CONFIG.update(
        {
            "name": "ASH PRIME v9",
            "epochs": EPOCHS,
            "max_seq_length": MAX_SEQ_LENGTH,
            "per_device_train_batch_size": PER_DEVICE_BATCH,
            "gradient_accumulation_steps": GRAD_ACCUM,
            "effective_batch_size": PER_DEVICE_BATCH * GRAD_ACCUM * 2,
            "learning_rate": LEARNING_RATE,
            "lr_scheduler": "cosine",
            "warmup_ratio": WARMUP_RATIO,
            "weight_decay": WEIGHT_DECAY,
            "optimizer": "paged_adamw_8bit",
            "precision": "fp16",
            "quantization": "4bit-nf4-double",
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "target_modules": TARGET_MODULES,
            "gpus": 2,
            "packing": PACKING,
        }
    )

    trainer = None
    artifacts = None
    trainable = total = 0
    seq_len = MAX_SEQ_LENGTH

    try:
        trainer, artifacts, trainable, total = run(seq_len, tokenizer, model_id)
        trainer.train()
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if not is_oom(exc):
            raise
        print(f"CUDA OOM at seq len {seq_len}: {exc}", flush=True)
        signal_oom(seq_len)
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.barrier()
        except Exception:
            pass
        if trainer is not None:
            del trainer
        trainer = None
        gc.collect()
        torch.cuda.empty_cache()

        seq_len = FALLBACK_SEQ_LENGTH
        if oom_seen():
            say(f"retrying once with max_seq_length {seq_len}")
        trainer, artifacts, trainable, total = run(seq_len, tokenizer, model_id)
        try:
            trainer.train()
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not is_oom(exc):
                raise
            print(f"CUDA OOM again at seq len {seq_len}, stopping.", flush=True)
            print(f"{type(exc).__name__}: {exc}", flush=True)
            return 1

    if trainer is None or artifacts is None:
        return 1

    # retry any epoch whose push failed, once, before finishing
    if artifacts.failed and is_main():
        say(f"retrying {len(artifacts.failed)} failed push(es)")
        for epoch in list(artifacts.failed):
            path = os.path.join(OUTPUT_DIR, f"epoch-{epoch}")
            if push_epoch(epoch, path, {}):
                artifacts.failed.remove(epoch)

    wall = time.time() - started
    train_losses = [
        entry["loss"] for entry in trainer.state.log_history if "loss" in entry and "eval_loss" not in entry
    ]
    final_loss = train_losses[-1] if train_losses else float("nan")
    peak = torch.cuda.max_memory_allocated(rank) / 1e9

    say("")
    say("=== ASH PRIME v9 run summary ===")
    say(f"total optimizer steps: {trainer.state.global_step}")
    say(f"final train loss: {final_loss:.4f}")
    say(f"trainable parameters: {trainable:,} of {total:,}")
    say(f"peak VRAM GPU {rank}: {peak:.2f} GB")
    say(f"wall clock: {wall / 60:.1f} min")
    if artifacts.failed:
        say(f"pushes still failing: {artifacts.failed}")
    say(f"max_seq_length used: {seq_len}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
