#!/usr/bin/env python3
"""relabel_corpus.py - merge the whole corpus into one, relabel and re-split.

Reads every record currently in:
  data/corpus/corpus-*.jsonl   (olly train shards)
  data/corpus/pally/*.jsonl    (pally expansion)
  data/holdout/holdout.jsonl   (holdout)
and rewrites one corpus where every record has:
  teacher = "vectolith"
  source  = "handwritten"
All records go into the train shards data/corpus/corpus-NNN.jsonl (60 per shard);
the holdout file is removed; the pally folder is removed and
data/corpus/manifest.json is rewritten.

Run from the repo root:
  python3 pipeline/relabel_corpus.py
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO / "data" / "corpus"
PALLY_DIR = CORPUS_DIR / "pally"
HOLDOUT_FILE = REPO / "data" / "holdout" / "holdout.jsonl"
MANIFEST = CORPUS_DIR / "manifest.json"
KEEP_TEACHER = "vectolith"
NEW_SOURCE = "handwritten"
SHARD_SIZE = 60
SPLIT_SEED = 11


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_all() -> list[dict]:
    files = sorted(CORPUS_DIR.glob("corpus-*.jsonl"))
    if PALLY_DIR.exists():
        files += sorted(PALLY_DIR.glob("*.jsonl"))
    if HOLDOUT_FILE.exists():
        files.append(HOLDOUT_FILE)
    rows: list[dict] = []
    seen: set[str] = set()
    fixed = [0]
    for path in files:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sid = rec.get("seed_id")
            if not isinstance(sid, str) or not sid:
                raise SystemExit(f"{path}:{lineno} missing seed_id")
            if sid in seen:
                continue
            seen.add(sid)
            actual = sha256_text(rec["response"])
            if rec.get("response_sha256") and rec["response_sha256"] != actual:
                print(f"{path.name}:{lineno} {sid}: response_sha256 fixed")
                fixed[0] += 1
            rec["response_sha256"] = actual
            rec["teacher"] = KEEP_TEACHER
            rec["source"] = NEW_SOURCE
            rows.append(rec)
    print(f"response_sha256 recomputed for {fixed[0]} records")
    return rows


def main() -> int:
    records = load_all()
    print(f"loaded {len(records)} records")
    train = list(records)
    random.Random(SPLIT_SEED).shuffle(train)

    for stale in CORPUS_DIR.glob("corpus-*.jsonl"):
        stale.unlink()
    paths = []
    for i in range(0, len(train), SHARD_SIZE):
        chunk = train[i:i + SHARD_SIZE]
        path = CORPUS_DIR / ("corpus-%03d.jsonl" % (i // SHARD_SIZE))
        with path.open("w", encoding="utf-8") as fh:
            for rec in chunk:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        paths.append(path)
    if HOLDOUT_FILE.exists():
        HOLDOUT_FILE.unlink()

    if PALLY_DIR.exists():
        for p in sorted(PALLY_DIR.iterdir(), reverse=True):
            p.unlink()
        PALLY_DIR.rmdir()

    per_domain = Counter(r["domain"] for r in train)
    manifest = {
        "schema": "vectolith/distillation-lab-corpus/3.0",
        "teacher": KEEP_TEACHER,
        "release": "4.0.0",
        "total_records": len(train),
        "train_records": len(train),
        "holdout_records": 0,
        "holdout_rule": "none; every record is in train",
        "shuffle_seed": SPLIT_SEED,
        "domains": len(per_domain),
        "shards": len(paths),
        "shard_size": SHARD_SIZE,
        "per_domain": {d: {"train": per_domain[d]} for d in sorted(per_domain)},
        "files": {
            "train_shards": [{"path": str(p.relative_to(REPO)),
                              "records": sum(1 for _ in p.open(encoding="utf-8")),
                              "sha256": sha256_file(p)} for p in paths],
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(paths)} shards ({len(train)} train), no holdout; manifest updated")
    print(json.dumps(dict(sorted(per_domain.items())), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
