"""Corpus loading for the distilled students.

Free of torch/peft/transformers imports so it can be unit-tested on a CPU-only box.
Chat formatting and tokenization live in chat_format.py (shared with generation and eval).
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from chat_format import build_rows  # noqa: F401  (re-exported for callers)


def sha_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def corpus_files(source: Path) -> list[Path]:
    """A file path is used as-is; a directory falls back to its corpus-*.jsonl shards."""
    source = Path(source)
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(source.glob("corpus-*.jsonl"))
    raise SystemExit("corpus source does not exist: %s" % source)


def load_corpus(source: Path, holdout: float, seed: int):
    rows = []
    for path in corpus_files(source):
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
        raise SystemExit("no corpus records in %s" % source)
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
