"""Corpus generation with plain transformers (no vLLM).

Same contract as generate_corpus_vllm.py: identical SYSTEM_PROMPT, identical
record fields, same reject/think-strip rules, resumable, checkpointed every N
records. Exists because vLLM 0.34 pins torchvision==0.29.0 and Colab ships
0.29.1+cu130, which leaves torch uninstalled when pip resolves.

Batched: --batch-size N generates N prompts per forward pass with left padding.
On a single T4 a 14B 4-bit model is unusably slow one prompt at a time; batching
is what makes a 1350-record corpus fit in a session.

    python pipeline/generate_corpus_hf.py --model Qwen/Qwen3-14B --load-4bit \
        --batch-size 8 --out-dir /content/work/corpus --copy-to /content/drive/MyDrive/distillation-lab-work/corpus
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are a direct, competent assistant. Answer the question that was asked. "
    "Lead with the answer, then the reasoning that matters, then the one caveat that "
    "changes the decision. No preamble, no filler, no lists of generic advice. If the "
    "facts are insufficient, say what is missing and what you can still conclude. "
    "Never invent numbers, sources or completions."
)

REJECT_PATTERNS = [
    r"\bas an ai\b",
    r"\bi cannot assist\b",
    r"\bi'm sorry, but i can't\b",
    r"\bi am unable to browse\b",
]
THINK_RE = re.compile(r"<(think|analysis)>.*?</\1>", re.S | re.I)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean(text: str) -> str:
    return THINK_RE.sub("", text).strip()


def load_done(out_dir: Path) -> set[str]:
    done: set[str] = set()
    for path in sorted(out_dir.glob("corpus-*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["seed_id"])
                except Exception:
                    continue
    return done


def render(tok, seed) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": seed["prompt"]},
    ]
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--seeds", default=str(Path(__file__).parent / "seeds.jsonl"))
    ap.add_argument("--out-dir", default="/content/work/corpus")
    ap.add_argument("--copy-to", default="")
    ap.add_argument("--checkpoint-every", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=700)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--load-4bit", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    copy_to = Path(args.copy_to) if args.copy_to else None
    if copy_to:
        copy_to.mkdir(parents=True, exist_ok=True)

    seeds = [json.loads(l) for l in Path(args.seeds).read_text(encoding="utf-8").splitlines() if l.strip()]
    done = load_done(out_dir)
    todo = [s for s in seeds if s["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[init] seeds={len(seeds)} done={len(done)} todo={len(todo)} batch={args.batch_size}", flush=True)
    if not todo:
        print("[init] nothing to do", flush=True)
        return 0

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = {"torch_dtype": torch.float16, "device_map": "cuda"}
    if args.load_4bit:
        from transformers import BitsAndBytesConfig

        kwargs.pop("torch_dtype", None)
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.eval()
    print(f"[load] {args.model} ready in {time.time() - t0:.1f}s", flush=True)

    shard = out_dir / "corpus-000.jsonl"
    fh = shard.open("a", encoding="utf-8")
    kept = 0
    gen_tokens = 0
    started = time.time()

    def flush_ckpt() -> None:
        total = len(done) + kept
        (out_dir / "checkpoint.json").write_text(json.dumps({
            "records": total,
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "teacher": args.model,
        }, indent=2))
        elapsed = time.time() - started
        print(
            f"[ckpt] {total} records | {gen_tokens / max(elapsed, 1):.1f} tok/s | "
            f"{elapsed / max(kept, 1):.1f}s/record",
            flush=True,
        )
        if copy_to:
            shutil.copy2(shard, copy_to / shard.name)
            shutil.copy2(out_dir / "checkpoint.json", copy_to / "checkpoint.json")
            print(f"[ckpt] copied shard to {copy_to}", flush=True)

    bs = max(1, args.batch_size)
    for start in range(0, len(todo), bs):
        batch = todo[start : start + bs]
        texts = [render(tok, s) for s in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        input_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                pad_token_id=tok.pad_token_id,
            )
        new = out[:, input_len:]
        gen_tokens += int(new.numel())
        for seed, row in zip(batch, new):
            response = clean(tok.decode(row, skip_special_tokens=True))
            low = response.lower()
            if not response or any(re.search(p, low) for p in REJECT_PATTERNS):
                print(f"[skip] {seed['id']} rejected", flush=True)
                continue
            fh.write(json.dumps({
                "seed_id": seed["id"],
                "domain": seed["domain"],
                "prompt": seed["prompt"],
                "system": SYSTEM_PROMPT,
                "response": response,
                "response_sha256": sha(response),
                "teacher": args.model,
            }, ensure_ascii=False) + "\n")
            kept += 1
        fh.flush()
        os.fsync(fh.fileno())
        if kept and kept % args.checkpoint_every < bs:
            flush_ckpt()

    fh.close()
    flush_ckpt()
    elapsed = time.time() - started
    print(
        f"[done] wrote {kept} records in {elapsed / 60:.1f} min "
        f"({gen_tokens / max(elapsed, 1):.1f} tok/s) -> {shard}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
