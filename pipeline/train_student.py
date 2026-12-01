"""QLoRA SFT for one student, crash-safe and version-tolerant.

  * Only assistant tokens contribute to the loss (prompt tokens are masked, the response
    is never truncated). Formatting lives in chat_format.py and is parity-checked first.
  * The 5% holdout is the eval set: eval_loss is logged next to train loss and the best
    checkpoint (lowest eval_loss) is restored at the end.
  * Checkpoints land in --checkpoint-dir (default out/checkpoints) every --save-steps and
    resume from the newest one with --resume (starts fresh if none exists).
  * fp16 compute only (T4 has no bf16); bf16 is asserted off.
  * --probe-only runs a few optimizer steps on the longest records and prints peak VRAM.
  * metrics.json carries the real train_loss / eval_loss / step / epoch numbers.

Corpus loading is in sft_data.py (torch-free, accepts a file or a shard directory).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                          TrainingArguments)

from chat_format import encode, render_prompt, run_parity
from profiles import PROFILES
from sft_data import build_rows, load_corpus

# Silently dropping these would turn a requested guarantee into a no-op.
REQUIRED_TRAINING_ARGS = {"eval_strategy", "load_best_model_at_end", "metric_for_best_model",
                          "save_strategy", "fp16", "bf16"}
T4_USABLE_FRACTION = 0.92


def log(msg: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def filtered_kwargs(cls, kwargs):
    allowed = set(inspect.signature(cls.__init__).parameters)
    missing = sorted(k for k in kwargs if k in REQUIRED_TRAINING_ARGS and k not in allowed)
    if missing:
        raise SystemExit("installed transformers lacks required TrainingArguments %s; "
                         "install pipeline/requirements.txt" % (missing,))
    dropped = sorted(k for k in kwargs if k not in allowed)
    if dropped:
        log("TrainingArguments drops unsupported: %s" % (dropped,))
    return {k: v for k, v in kwargs.items() if k in allowed}


def assert_no_bf16(targs, bnb_compute_dtype, model_dtype) -> None:
    if getattr(targs, "bf16", False):
        raise SystemExit("bf16 requested in TrainingArguments; T4 has no bf16")
    if torch.bfloat16 in (bnb_compute_dtype, model_dtype):
        raise SystemExit("bfloat16 requested for compute/model dtype; T4 has no bf16")


def build_quantization_config(cfg: dict):
    compute_dtype = getattr(torch, cfg["compute_dtype"])
    if compute_dtype != torch.float16:
        raise SystemExit("T4 requires fp16 quantization compute")
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=cfg["quant_type"],
                              bnb_4bit_use_double_quant=cfg["double_quant"],
                              bnb_4bit_compute_dtype=compute_dtype)


def latest_checkpoint(ckpt_dir: Path):
    found = sorted((p for p in Path(ckpt_dir).glob("checkpoint-*") if p.name.split("-")[-1].isdigit()),
                   key=lambda p: int(p.name.split("-")[-1]))
    return found[-1] if found else None


def build_training_args(cfg: dict, ckpt_dir: Path, has_eval: bool, total_steps: int,
                        max_steps: int = -1, fp16: bool = True):
    eval_on = has_eval and max_steps < 0
    raw = dict(
        output_dir=str(ckpt_dir),
        num_train_epochs=cfg["epochs"],
        max_steps=max_steps,
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["lr"],
        lr_scheduler_type=cfg["lr_scheduler"],
        warmup_ratio=cfg["warmup_ratio"],
        warmup_steps=max(1, int(total_steps * cfg["warmup_ratio"])),
        logging_steps=10,
        save_steps=cfg["save_steps"],
        save_total_limit=3,
        save_strategy="steps" if max_steps < 0 else "no",
        eval_strategy="steps" if eval_on else "no",
        eval_steps=cfg["save_steps"],
        load_best_model_at_end=eval_on,
        metric_for_best_model="eval_loss" if eval_on else None,
        greater_is_better=False if eval_on else None,
        fp16=fp16,
        bf16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=cfg["gradient_checkpointing"],
        report_to=[],
        seed=cfg["seed"],
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    raw = {k: v for k, v in raw.items() if v is not None}
    return TrainingArguments(**filtered_kwargs(TrainingArguments, raw))


class EvalLossLogger(TrainerCallback):
    """Print eval_loss next to the most recent train loss."""

    def __init__(self):
        self.last_train_loss = None

    def on_log(self, args, state, control, logs=None, **kw):
        logs = logs or {}
        if "loss" in logs:
            self.last_train_loss = logs["loss"]
        if "eval_loss" in logs:
            log("step %d  train_loss=%s  eval_loss=%.4f" % (
                state.global_step,
                "%.4f" % self.last_train_loss if self.last_train_loss is not None else "n/a",
                logs["eval_loss"]))


class VramProbe(TrainerCallback):
    """Report peak VRAM after N optimizer steps; optionally stop the run there."""

    def __init__(self, steps: int = 5, stop: bool = False):
        self.steps, self.stop, self.result = steps, stop, None

    def on_train_begin(self, args, state, control, **kw):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_step_end(self, args, state, control, **kw):
        if state.global_step != self.steps or not torch.cuda.is_available():
            return
        gib = 1024 ** 3
        total = torch.cuda.get_device_properties(0).total_memory
        peak_alloc = torch.cuda.max_memory_allocated()
        peak_res = torch.cuda.max_memory_reserved()
        self.result = {
            "after_steps": self.steps,
            "peak_allocated_gib": round(peak_alloc / gib, 2),
            "peak_reserved_gib": round(peak_res / gib, 2),
            "device_total_gib": round(total / gib, 2),
            "fits": peak_res <= T4_USABLE_FRACTION * total,
        }
        log("VRAM after %d steps: %s" % (self.steps, json.dumps(self.result)))
        if self.stop:
            control.should_training_stop = True


def resolve_config(args) -> dict:
    cfg = dict(PROFILES[args.student])
    for key in ("model_id", "lr", "seed", "epochs", "max_len", "batch_size", "grad_accum",
                "save_steps", "holdout", "warmup_ratio", "lora_r", "lora_alpha"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, choices=sorted(PROFILES))
    ap.add_argument("--model-id", dest="model_id", default=None)
    ap.add_argument("--corpus-dir", default="/kaggle/working/corpus",
                    help="a corpus .jsonl file, or a directory of corpus-*.jsonl shards")
    ap.add_argument("--out-dir", default="/kaggle/working/students")
    ap.add_argument("--checkpoint-dir", default="",
                    help="default <out-dir>/<student>/checkpoints; point at Drive on Colab")
    ap.add_argument("--init-adapter", default="")
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-len", dest="max_len", type=int, default=None)
    ap.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    ap.add_argument("--grad-accum", dest="grad_accum", type=int, default=None)
    ap.add_argument("--save-steps", dest="save_steps", type=int, default=None)
    ap.add_argument("--holdout", type=float, default=None)
    ap.add_argument("--warmup-ratio", dest="warmup_ratio", type=float, default=None)
    ap.add_argument("--resume", action="store_true",
                    help="continue from the newest checkpoint if one exists")
    ap.add_argument("--lora-r", dest="lora_r", type=int, default=None)
    ap.add_argument("--lora-alpha", dest="lora_alpha", type=int, default=None)
    ap.add_argument("--vram-probe-steps", type=int, default=5)
    ap.add_argument("--probe-only", action="store_true",
                    help="train vram-probe-steps steps on the longest records, print peak VRAM, exit")
    ap.add_argument("--parity-samples", type=int, default=3)
    args = ap.parse_args()
    cfg = resolve_config(args)
    log("profile %s: %s" % (args.student, json.dumps(cfg, sort_keys=True)))

    out_dir = Path(args.out_dir) / args.student
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_rows, holdout_rows = load_corpus(Path(args.corpus_dir), cfg["holdout"], cfg["seed"])
    log("%s: train=%d holdout=%d" % (args.student, len(train_rows), len(holdout_rows)))

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    step = max(1, len(train_rows) // max(1, args.parity_samples))
    from generate_corpus_hf import render as generation_render
    run_parity(tokenizer, train_rows[::step][:args.parity_samples],
               lambda tok, rec: generation_render(tok, {"prompt": rec["prompt"]}))

    rows, stats = build_rows(train_rows, tokenizer, cfg["max_len"])
    eval_rows, eval_stats = build_rows(holdout_rows, tokenizer, cfg["max_len"])
    log("tokenized train=%s eval=%s" % (json.dumps(stats), json.dumps(eval_stats)))
    if not rows:
        raise SystemExit("tokenization produced no rows: %s" % (stats,))

    compute_dtype = getattr(torch, cfg["compute_dtype"])
    bnb = build_quantization_config(cfg)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"], quantization_config=bnb, device_map={"": 0}, dtype=compute_dtype)
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=cfg["gradient_checkpointing"])
    model.config.use_cache = False

    start_adapter = None
    if args.init_adapter:
        from peft import PeftModel
        log("continuing from adapter %s" % args.init_adapter)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        start_adapter = args.init_adapter
    else:
        lora = LoraConfig(
            r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
            bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds = Dataset.from_list(rows)
    eval_ds = Dataset.from_list(eval_rows) if eval_rows else None

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (cfg["batch_size"] * cfg["grad_accum"])))
    total_steps = max(1, int(steps_per_epoch * cfg["epochs"]))
    log("steps/epoch=%d total=%d warmup=%d" % (
        steps_per_epoch, total_steps, max(1, int(total_steps * cfg["warmup_ratio"]))))

    max_steps = -1
    if args.probe_only:
        need = args.vram_probe_steps * cfg["batch_size"] * cfg["grad_accum"]
        longest = sorted(rows, key=lambda r: len(r["input_ids"]), reverse=True)
        train_ds = Dataset.from_list([longest[i % len(longest)] for i in range(need)])
        eval_ds, max_steps = None, args.vram_probe_steps
        log("probe-only: %d optimizer steps on the %d longest records (max len %d)" % (
            max_steps, min(need, len(longest)), len(longest[0]["input_ids"])))

    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100,
                                      pad_to_multiple_of=8)
    targs = build_training_args(cfg, ckpt_dir, eval_ds is not None, total_steps, max_steps)
    assert_no_bf16(targs, compute_dtype, compute_dtype)

    vram = VramProbe(args.vram_probe_steps, stop=args.probe_only)
    trainer_kw = {"model": model, "args": targs, "train_dataset": train_ds,
                  "data_collator": collator, "callbacks": [EvalLossLogger(), vram]}
    if eval_ds is not None:
        trainer_kw["eval_dataset"] = eval_ds
    tk_allowed = set(inspect.signature(Trainer.__init__).parameters)
    trainer_kw["processing_class" if "processing_class" in tk_allowed else "tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kw)

    resume_from = None
    if args.resume and not args.probe_only:
        resume_from = latest_checkpoint(ckpt_dir)
        log("resuming from %s" % resume_from if resume_from else "no checkpoint found; starting fresh")

    started = time.time()
    result = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    seconds = time.time() - started

    if args.probe_only:
        if vram.result is None:
            raise SystemExit("VRAM probe produced no measurement (is CUDA available?)")
        verdict = "PASS" if vram.result["fits"] else "FAIL"
        log("VRAM PROBE %s: peak reserved %.2f GiB of %.2f GiB (limit %.0f%%)" % (
            verdict, vram.result["peak_reserved_gib"], vram.result["device_total_gib"],
            T4_USABLE_FRACTION * 100))
        return 0 if vram.result["fits"] else 2

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics = {
        "student": args.student,
        "base_model": cfg["model_id"],
        "init_adapter": start_adapter,
        "train_records": len(train_ds),
        "build_stats": stats,
        "eval_records": len(eval_rows),
        "eval_build_stats": eval_stats,
        "holdout_records": len(holdout_rows),
        "epochs": cfg["epochs"],
        "lr": cfg["lr"],
        "seed": cfg["seed"],
        "max_len": cfg["max_len"],
        "batch_size": cfg["batch_size"],
        "grad_accum": cfg["grad_accum"],
        "lora": {"r": cfg["lora_r"], "alpha": cfg["lora_alpha"], "dropout": cfg["lora_dropout"]},
        "quant": {"type": cfg["quant_type"], "double": cfg["double_quant"],
                  "compute_dtype": cfg["compute_dtype"]},
        "train_seconds": round(seconds, 1),
        "train_loss": result.training_loss,
        "best_eval_loss": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "vram_probe": vram.result,
        "global_step": trainer.state.global_step,
        "epochs_done": trainer.state.epoch,
        "log_history": trainer.state.log_history,
        "corpus_sha256": hashlib.sha256(
            "".join(json.dumps(r, sort_keys=True) for r in train_rows).encode()).hexdigest(),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "holdout.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in holdout_rows) + "\n")
    log(json.dumps({k: metrics[k] for k in
                    ("train_loss", "best_eval_loss", "global_step", "train_seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
