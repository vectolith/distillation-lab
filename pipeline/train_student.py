"""QLoRA SFT for one student, crash-safe.

  * Only assistant tokens contribute to the loss (prompt tokens are masked).
  * --save-steps is deliberately small; checkpoints land in out/checkpoints and the
    latest one can be resumed with --resume.
  * Writes metrics.json with the real train_loss / epoch / step numbers that came back
    from the trainer, plus the corpus digest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def load_corpus(corpus_dir: Path, holdout: float, seed: int):
    rows = []
    for path in sorted(corpus_dir.glob("corpus-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("dry_run"):
                raise SystemExit("corpus contains dry-run stubs; generate a real corpus first")
            if rec.get("response_sha256") and rec["response_sha256"] != sha_text(rec["response"]):
                raise SystemExit(f"response hash mismatch for {rec.get('seed_id')}")
            rows.append(rec)
    if not rows:
        raise SystemExit(f"no corpus shards in {corpus_dir}")
    seen, unique = set(), []
    for rec in rows:
        key = (rec["seed_id"], rec["prompt"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(rec)
    rng = random.Random(seed)
    rng.shuffle(unique)
    cut = int(len(unique) * holdout)
    return unique[cut:], unique[:cut]


def to_dataset(rows, tokenizer, max_len: int):
    def render(rec):
        user_msgs = [{"role": "system", "content": rec["system"]},
                     {"role": "user", "content": rec["prompt"]}]
        prompt_ids = tokenizer.apply_chat_template(user_msgs, tokenize=True, add_generation_prompt=True)
        full_ids = tokenizer.apply_chat_template(
            user_msgs + [{"role": "assistant", "content": rec["response"]}], tokenize=True)
        labels = list(full_ids)
        for i in range(min(len(prompt_ids), len(labels))):
            labels[i] = -100
        full_ids = full_ids[:max_len]
        labels = labels[:max_len]
        if all(l == -100 for l in labels):
            return None
        return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids)}
    out = []
    for rec in rows:
        item = render(rec)
        if item:
            out.append(item)
    return Dataset.from_list(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, choices=["ash-prime", "fyr-prima"])
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--corpus-dir", default="/kaggle/working/corpus")
    ap.add_argument("--out-dir", default="/kaggle/working/students")
    ap.add_argument("--init-adapter", default="", help="optional existing adapter to continue from")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-len", type=int, default=1280)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--holdout", type=float, default=0.05)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    args = ap.parse_args()

    out_dir = Path(args.out_dir) / args.student
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows, holdout_rows = load_corpus(Path(args.corpus_dir), args.holdout, args.seed)
    log(f"{args.student}: train={len(train_rows)} holdout={len(holdout_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.float16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    start_adapter = None
    if args.init_adapter:
        from peft import PeftModel
        log(f"continuing from adapter {args.init_adapter}")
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

    train_ds = to_dataset(train_rows, tokenizer, args.max_len)
    log(f"tokenized rows={len(train_ds)}")

    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8)
    targs = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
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

    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      data_collator=collator, tokenizer=tokenizer)
    started = time.time()
    result = trainer.train(resume_from_checkpoint=args.resume)
    seconds = time.time() - started

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics = {
        "student": args.student,
        "base_model": args.model_id,
        "init_adapter": start_adapter,
        "train_records": len(train_ds),
        "holdout_records": len(holdout_rows),
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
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
