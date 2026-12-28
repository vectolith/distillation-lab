#!/usr/bin/env python3
"""Rebuild the corpus in place.

One teacher: every record kept has teacher == "vectolith". Source is kept per
record (handwritten, ash-sft, self-distilled). Records are either single-turn (prompt, response)
or multi-turn (messages: list of user/assistant turns).

What it does:
  1. reads every ash-prime/corpus/corpus-*.jsonl file
  2. checks required fields, recomputes response_sha256, drops duplicate first-user
     prompts and duplicate seed_ids (first copy read wins)
  3. shuffles everything into train with seed 11 (no holdout)
  4. rewrites ash-prime/corpus/corpus-NNN.jsonl (60 per shard), deleting stale shards
  5. writes ash-prime/corpus/manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO / "ash-prime" / "corpus"
MANIFEST = CORPUS_DIR / "manifest.json"
KEEP_TEACHER = "vectolith"
KEEP_SOURCES = {"handwritten", "ash-sft", "self-distilled"}
DEFAULT_SOURCE = "handwritten"
SHARD_SIZE = 60
SEED = 11


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_prompt(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def first_user_text(rec: dict) -> str:
    if "messages" in rec:
        for m in rec["messages"]:
            if m.get("role") == "user":
                return m.get("content", "")
        return ""
    return rec.get("prompt", "")


def answer_text(rec: dict) -> str:
    if "messages" in rec:
        return rec["messages"][-1].get("content", "")
    return rec.get("response", "")


def load(verbose: bool = True) -> list[dict]:
    files = sorted(CORPUS_DIR.glob("corpus-*.jsonl"))
    if not files:
        raise SystemExit("no corpus files under %s" % CORPUS_DIR)

    teachers: Counter = Counter()
    kept: list[dict] = []
    fixed = 0
    seen_prompt: set[str] = set()
    seen_id: set[str] = set()
    dups = 0

    for path in files:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            teachers[rec.get("teacher")] += 1
            if rec.get("teacher") != KEEP_TEACHER:
                continue
            for field in ("domain", "seed_id"):
                if not isinstance(rec.get(field), str) or not rec[field].strip():
                    raise SystemExit("%s:%d missing %s" % (path.name, lineno, field))
            if "messages" in rec:
                msgs = rec["messages"]
                if not isinstance(msgs, list) or len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                    raise SystemExit("%s:%d bad messages" % (path.name, lineno))
                for m in msgs:
                    if m.get("role") not in ("user", "assistant") or not str(m.get("content", "")).strip():
                        raise SystemExit("%s:%d bad turn" % (path.name, lineno))
            else:
                for field in ("prompt", "response"):
                    if not isinstance(rec.get(field), str) or not rec[field].strip():
                        raise SystemExit("%s:%d missing %s" % (path.name, lineno, field))
            actual = sha256_text(answer_text(rec))
            if rec.get("response_sha256") and rec["response_sha256"] != actual:
                fixed += 1
            rec["response_sha256"] = actual
            if rec.get("source") not in KEEP_SOURCES:
                rec["source"] = DEFAULT_SOURCE
            key = norm_prompt(first_user_text(rec))
            if key in seen_prompt or rec["seed_id"] in seen_id:
                dups += 1
                continue
            seen_prompt.add(key)
            seen_id.add(rec["seed_id"])
            kept.append(rec)

    if verbose:
        print("[rebuild] teachers in source: %s" % dict(teachers.most_common()))
        print("[rebuild] kept %d records, dropped %d duplicates (%d response_sha256 corrected)"
              % (len(kept), dups, fixed))
    if not kept:
        raise SystemExit("no records with teacher %s found" % KEEP_TEACHER)
    return kept


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    args = ap.parse_args(argv)

    records = load()
    train = list(records)
    random.Random(args.seed).shuffle(train)
    per_domain = Counter(r["domain"] for r in train)
    per_source = Counter(r["source"] for r in train)

    print("[rebuild] %d records, %d domains, %d sources, %d shards at %d each"
          % (len(train), len(per_domain), len(per_source),
             (len(train) + args.shard_size - 1) // args.shard_size, args.shard_size))
    print("[rebuild] by source: %s" % dict(per_source.most_common()))
    for d in sorted(per_domain):
        print("  %-24s %4d" % (d, per_domain[d]))

    if args.dry_run:
        print("[rebuild] dry run: nothing written")
        return 0

    for stale in CORPUS_DIR.glob("corpus-*.jsonl"):
        stale.unlink()
    paths = []
    for i in range(0, len(train), args.shard_size):
        chunk = train[i:i + args.shard_size]
        path = CORPUS_DIR / ("corpus-%03d.jsonl" % (i // args.shard_size))
        with path.open("w", encoding="utf-8") as fh:
            for rec in chunk:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        paths.append(path)

    manifest = {
        "schema": "vectolith/distillation-lab-corpus/3.0",
        "teacher": KEEP_TEACHER,
        "total_records": len(train),
        "train_records": len(train),
        "holdout_records": 0,
        "holdout_rule": "none; every record is in train",
        "shuffle_seed": args.seed,
        "domains": len(per_domain),
        "sources": dict(per_source.most_common()),
        "shards": len(paths),
        "shard_size": args.shard_size,
        "per_domain": {d: {"train": per_domain[d]} for d in sorted(per_domain)},
        "files": {
            "train_shards": [{"path": str(p.relative_to(REPO)),
                              "records": sum(1 for _ in p.open(encoding="utf-8")),
                              "sha256": sha256_file(p)} for p in paths],
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[rebuild] wrote %d shards, manifest updated" % len(paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
