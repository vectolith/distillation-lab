"""QLoRA SFT for one student, crash-safe and version-tolerant.

  * Only assistant tokens contribute to the loss (prompt tokens are masked).
  * Checkpoints land in out/checkpoints every --save-steps and resume with --resume.
  * metrics.json carries the real train_loss / step / epoch numbers from the trainer.

Corpus loading and tokenization live in sft_data.py (no torch import there, so it is
unit-testable). TrainingArguments kwargs are filtered against the installed
signature so renamed arguments cannot break a run.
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
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments)

from sft_data import build_rows, load_corpus


def log(msg: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def filtered_kwargs(cls, kwargs):
    allowed = set(inspect.signature(cls.__init__).parameters)
    dropped = sorted(k for k in kwargs if k not in allowed)
    if dropped:
        log("TrainingArguments drops unsupported: %s" % (dropped,))
    return {k: v for k, v in kwargs.items() if k in allowed}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, choices=["ash-prime", "fyr-prima"])
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--corpus-dir", default="/kaggle/working/corpus")
    ap.add_argument("--out-dir", default="/kaggle/working/students")
    ap.add_argument("--init-adapter", default="")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-len", type=int, default=1280)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--holdout", type=float, default=0.05)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    args = ap.parse_args()

    out_dir = Path(args.out_dir) / args.student
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows, holdout_rows = load_corpus(Path(args.corpus_dir), args.holdout, args.seed)
    log("%s: train=%d holdout=%d" % (args.student, len(train_rows), len(holdout_rows)))

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, quantization_config=bnb, device_map={"": 0}, dtype=torch.float16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    start_adapter = None
    if args.init_adapter:
        from peft import PeftModel
        log("continuing from adapter %s" % args.init_adapter)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        start_adapter = args.init_adapter
    else:
        lora = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    rows, skipped = build_rows(train_rows, tokenizer, args.max_len)
    log("tokenized rows=%d skipped=%s" % (len(rows), skipped))
    if not rows:
        raise SystemExit("tokenization produced no rows: %s" % (skipped,))
    train_ds = Dataset.from_list(rows)

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (args.batch_size * args.grad_accum)))
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    log("steps/epoch=%d total=%d warmup=%d" % (steps_per_epoch, total_steps, warmup_steps))

    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100,
                                      pad_to_multiple_of=8)
    raw = dict(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        warmup_steps=warmup_steps,
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=4,
        save_strategy="steps",
        fp16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        report_to=[],
        seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    targs = TrainingArguments(**filtered_kwargs(TrainingArguments, raw))

    trainer_kw = {"model": model, "args": targs, "train_dataset": train_ds,
                  "data_collator": collator}
    tk_allowed = set(inspect.signature(Trainer.__init__).parameters)
    trainer_kw["processing_class" if "processing_class" in tk_allowed else "tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kw)

    started = time.time()
    result = trainer.train(resume_from_checkpoint=True if args.resume else None)
    seconds = time.time() - started

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics = {
        "student": args.student,
        "base_model": args.model_id,
        "init_adapter": start_adapter,
        "train_records": len(train_ds),
        "skipped": skipped,
        "holdout_records": len(holdout_rows),
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": 0.05},
        "train_seconds": round(seconds, 1),
        "train_loss": result.training_loss,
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
    log(json.dumps({k: metrics[k] for k in ("train_loss", "global_step", "train_seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
