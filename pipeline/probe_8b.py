"""Peak-VRAM probe for a 4-bit QLoRA student before a real run.

Loads the base model in NF4 exactly as train_student.py does, attaches the same LoRA,
then runs one forward+backward+optimizer step at each candidate max_len from largest to
smallest. The first length that survives becomes the run's max_len, and the measured
peak is written to probe.json. Nothing here is estimated.

  python pipeline/probe_8b.py --model-id Qwen/Qwen3-8B-Instruct-2507 \
      --corpus-dir /kaggle/working/corpus --candidates 1280,1152,1024,896,768 \
      --out /kaggle/working/probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from sft_data import build_rows, load_corpus, text_of

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(msg: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--candidates", default="1280,1152,1024,896,768,640")
    ap.add_argument("--out", default="probe.json")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: this probe must run on a GPU")
    dev = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    log("device=%s total=%.2f GiB torch=%s" % (dev, total, torch.__version__))

    train_rows, _ = load_corpus(Path(args.corpus_dir), 0.0, 1)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    template = tokenizer.chat_template or ""
    log("chat_template sha256 prefix=%s len=%d" % (
        __import__("hashlib").sha256(template.encode()).hexdigest()[:16], len(template)))

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, quantization_config=bnb, device_map={"": 0}, dtype=torch.float16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                      bias="none", task_type="CAUSAL_LM", target_modules=TARGETS)
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    base_gib = torch.cuda.memory_allocated() / 2**30
    log("trainable_params=%d weights_gib=%.2f" % (trainable, base_gib))

    result = {"model_id": args.model_id, "device": dev, "device_total_gib": round(total, 2),
              "torch": torch.__version__, "trainable_params": trainable,
              "weights_gib": round(base_gib, 2),
              "chat_template_sha256_16": __import__("hashlib").sha256(
                  template.encode()).hexdigest()[:16],
              "attempts": [], "chosen_max_len": None}

    chosen = None
    for cand in [int(c) for c in args.candidates.split(",") if c.strip()]:
        rows, skipped = build_rows(train_rows, tokenizer, cand)
        if not rows:
            result["attempts"].append({"max_len": cand, "ok": False, "error": "no rows"})
            continue
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        attempt = {"max_len": cand, "rows": len(rows), "skipped": skipped}
        started = time.time()
        try:
            batch = [dict(rows[0])]
            ids = torch.tensor([r["input_ids"] for r in batch], device=0)
            mask = torch.ones_like(ids)
            labels = torch.tensor([r["labels"] for r in batch], device=0)
            model.train()
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            out.loss.backward()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
            attempt.update(ok=True, seq_len=int(ids.shape[1]),
                           peak_gib=round(peak, 2), loss=round(float(out.loss), 4),
                           seconds=round(time.time() - started, 2))
            log("max_len=%d ok seq=%d peak=%.2f GiB loss=%.4f %.1fs" % (
                cand, ids.shape[1], peak, float(out.loss), time.time() - started))
            result["attempts"].append(attempt)
            chosen = cand
            del out, ids, mask, labels
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            break
        except torch.cuda.OutOfMemoryError as exc:
            attempt.update(ok=False, error="out_of_memory: %s" % str(exc)[:200])
            result["attempts"].append(attempt)
            log("max_len=%d OOM" % cand)
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

    result["chosen_max_len"] = chosen
    result["peak_gib"] = next((a["peak_gib"] for a in result["attempts"] if a.get("ok")), None)
    Path(args.out).write_text(json.dumps(result, indent=2))
    log(json.dumps({"chosen_max_len": chosen, "peak_gib": result["peak_gib"]}))
    if chosen is None:
        raise SystemExit("every candidate max_len ran out of memory")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
