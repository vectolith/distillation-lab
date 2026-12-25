"""Corpus -> supervised fine-tuning files.

Reads ash-prime/corpus/corpus-*.jsonl, writes ash-prime/vertex/train.jsonl in the shape the
tuning service accepts: one user turn, one model turn, nothing else. If a
holdout file exists at ash-prime/holdout/holdout.jsonl it is exported as val.jsonl;
with no holdout, train covers the whole corpus.

Every record is validated. A record with a thinking field, a reasoning part, a
missing response, an extra turn or a duplicated id fails the build - the service
would reject it anyway, and a silent drop changes the domain counts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TRAIN_DIR = REPO / "ash-prime" / "corpus"
HOLDOUT = REPO / "ash-prime" / "holdout" / "holdout.jsonl"
OUT_DIR = REPO / "ash-prime" / "vertex"
KEEP_TEACHER = "vectolith"
BANNED_KEYS = {"thinking", "reasoning", "thought", "reasoning_content", "chain_of_thought"}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for lineno, line in enumerate(source, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno} is not JSON: {exc}")
    return rows


def load_train() -> list[dict]:
    files = sorted(TRAIN_DIR.glob("corpus-*.jsonl"))
    if not files:
        raise SystemExit(f"no shards in {TRAIN_DIR}")
    rows: list[dict] = []
    for path in files:
        rows.extend(read_jsonl(path))
    return rows


def to_example(record: dict, where: str) -> dict:
    for key in BANNED_KEYS:
        if key in record and record[key]:
            raise SystemExit(f"{where}: {key} present - thinking responses are not tunable")
    prompt = record.get("prompt")
    response = record.get("response")
    if not isinstance(prompt, str) or not prompt.strip():
        raise SystemExit(f"{where}: empty prompt")
    if not isinstance(response, str) or not response.strip():
        raise SystemExit(f"{where}: empty response")
    if record.get("teacher") not in (None, KEEP_TEACHER):
        raise SystemExit(f"{where}: teacher {record['teacher']!r} is not {KEEP_TEACHER}")
    # Vertex supervised tuning reads contents/parts, not messages/content.
    return {"contents": [
        {"role": "user", "parts": [{"text": prompt.strip()}]},
        {"role": "model", "parts": [{"text": response.strip()}]},
    ]}


def build(records: list[dict], label: str) -> tuple[list[dict], Counter]:
    seen: set[str] = set()
    examples = []
    domains: Counter = Counter()
    for index, record in enumerate(records):
        rid = record.get("seed_id") or f"{label}-{index}"
        if rid in seen:
            raise SystemExit(f"{label}: duplicate id {rid}")
        seen.add(rid)
        domain = record.get("domain")
        if not isinstance(domain, str) or not domain:
            raise SystemExit(f"{label}: {rid} has no domain")
        domains[domain] += 1
        examples.append(to_example(record, f"{label}:{rid}"))
    if not examples:
        raise SystemExit(f"{label}: no records")
    return examples, domains


def write_jsonl(path: Path, rows: list[dict]) -> str:
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--allow-small", action="store_true",
                    help="accept fewer than 100 training examples")
    args = ap.parse_args()

    out = Path(args.out_dir)
    train, train_domains = build(load_train(), "train")
    if len(train) < 100 and not args.allow_small:
        raise SystemExit(f"train set has {len(train)} examples; pass --allow-small to override")

    val: list[dict] = []
    val_domains: Counter = Counter()
    if HOLDOUT.exists():
        val, val_domains = build(read_jsonl(HOLDOUT), "val")
        only_train = sorted(set(train_domains) - set(val_domains))
        only_val = sorted(set(val_domains) - set(train_domains))
        if only_train or only_val:
            raise SystemExit(f"domain coverage gap: train-only {only_train}, val-only {only_val}")

    out.mkdir(parents=True, exist_ok=True)
    train_sha = write_jsonl(out / "train.jsonl", train)
    val_sha = write_jsonl(out / "val.jsonl", val) if val else None
    manifest = {
        "train_examples": len(train),
        "val_examples": len(val),
        "domains": len(train_domains),
        "per_domain": {k: {"train": train_domains[k], "val": val_domains[k]}
                       for k in sorted(train_domains)},
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "train_path": str((out / "train.jsonl").relative_to(REPO)),
        "val_path": str((out / "val.jsonl").relative_to(REPO)) if val else None,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("train_examples", "val_examples", "domains",
                                              "train_sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
