"""Corpus loading and tokenization for the distilled students.

Free of torch/peft/transformers imports so it can be unit-tested on a CPU-only box.

transformers 5 broke the old assumption that apply_chat_template(tokenize=True)
returns a list of ids - it returns a BatchEncoding - so templating is done as text
and tokenized here.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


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
                raise SystemExit("response hash mismatch for %s" % rec.get("seed_id"))
            rows.append(rec)
    if not rows:
        raise SystemExit("no corpus shards in %s" % corpus_dir)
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


def text_of(tokenizer, msgs, add_generation_prompt):
    out = tokenizer.apply_chat_template(msgs, tokenize=False,
                                        add_generation_prompt=add_generation_prompt)
    if isinstance(out, dict):
        out = out.get("text", "")
    if not isinstance(out, str):
        out = str(out)
    return out


def encode(tokenizer, text):
    value = tokenizer(text, add_special_tokens=False)["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], (list, tuple)):
        value = value[0]
    return [int(t) for t in value]


def render_record(tokenizer, rec, max_len):
    """Return a dict of tensors, or a string naming why the record was skipped."""
    response = (rec.get("response") or "").strip()
    if not response:
        return "empty_response"
    msgs = [{"role": "system", "content": rec.get("system") or ""},
            {"role": "user", "content": rec["prompt"]}]
    prompt_text = text_of(tokenizer, msgs, True)
    full_text = text_of(tokenizer, msgs + [{"role": "assistant", "content": response}], False)
    if not full_text.rstrip().endswith(response.rstrip()):
        full_text = prompt_text + response + (tokenizer.eos_token or "")
    prompt_ids = encode(tokenizer, prompt_text)
    full_ids = encode(tokenizer, full_text)
    if not full_ids:
        return "empty_response"
    labels = list(full_ids)
    mask = min(len(prompt_ids), len(labels))
    for i in range(mask):
        labels[i] = -100
    full_ids = full_ids[:max_len]
    labels = labels[:max_len]
    if all(l == -100 for l in labels):
        return "all_masked"
    return {"input_ids": full_ids, "labels": labels,
            "attention_mask": [1] * len(full_ids)}


def build_rows(rows, tokenizer, max_len):
    out, skipped = [], {}
    for rec in rows:
        item = render_record(tokenizer, rec, max_len)
        if isinstance(item, str):
            skipped[item] = skipped.get(item, 0) + 1
            continue
        out.append(item)
    return out, skipped
