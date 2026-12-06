"""Build the Gemini supervised-tuning dataset from the olly-only corpus.

Only records whose teacher is "olly" are eligible: the whole point of this corpus is
that one teacher produced every answer, so a mixed-teacher file cannot be shipped.

Output (Gemini supervised tuning JSONL, one example per line):
  {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "model", ...}]}

Splitting is stratified per domain with a hard floor of 2 validation examples, so a
domain with 20 records still appears on both sides of the split and can be scored.
Nothing is hardcoded: every count in the report comes from the corpus on disk.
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

REPO = Path(__file__).resolve().parent.parent
CORPUS = REPO / "data" / "corpus"
OUT = REPO / "data" / "vertex"
TEACHER = "olly"
VAL_FLOOR = 2


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load(directory: Path) -> tuple[list[dict], Counter]:
    rows, skipped = [], Counter()
    for path in sorted(directory.glob("corpus-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("teacher") != TEACHER:
                skipped[str(rec.get("teacher"))] += 1
                continue
            if rec.get("dry_run"):
                raise SystemExit("dry-run stub in corpus: %s" % rec.get("seed_id"))
            if rec.get("response_sha256") and rec["response_sha256"] != sha(rec["response"]):
                raise SystemExit("hash mismatch: %s" % rec.get("seed_id"))
            for key in ("seed_id", "domain", "prompt", "system", "response"):
                if not rec.get(key):
                    raise SystemExit("missing %s in %s" % (key, rec.get("seed_id")))
            rows.append(rec)
    seen, unique = set(), []
    for rec in rows:
        key = re.sub(r"\s+", " ", rec["prompt"].strip().lower())
        if key in seen:
            continue
        seen.add(key)
        unique.append(rec)
    return unique, skipped


def split(rows: list[dict], holdout: float, seed: int) -> tuple[list[dict], list[dict], dict]:
    rng = random.Random(seed)
    by_domain: dict[str, list[dict]] = {}
    for rec in rows:
        by_domain.setdefault(rec["domain"], []).append(rec)
    train, val, table = [], [], {}
    for domain in sorted(by_domain):
        items = sorted(by_domain[domain], key=lambda r: r["seed_id"])
        rng.shuffle(items)
        n_val = max(VAL_FLOOR, int(round(len(items) * holdout)))
        n_val = min(n_val, max(1, len(items) - 1))
        val.extend(items[:n_val])
        train.extend(items[n_val:])
        table[domain] = {"total": len(items), "train": len(items) - n_val, "val": n_val}
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val, table


def example(rec: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": rec["system"]},
            {"role": "user", "content": rec["prompt"]},
            {"role": "model", "content": rec["response"]},
        ]
    }


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for rec in rows:
            fh.write(json.dumps(example(rec), ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    rows, skipped = load(CORPUS)
    if not rows:
        raise SystemExit("no %s records in %s" % (TEACHER, CORPUS))
    train, val, table = split(rows, args.holdout, args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "train.jsonl", train)
    write(OUT / "val.jsonl", val)
    write(OUT / "all.jsonl", train + val)

    coverage = {
        "teacher": TEACHER,
        "records": len(rows),
        "train": len(train),
        "val": len(val),
        "domains": len(table),
        "holdout": args.holdout,
        "seed": args.seed,
        "val_floor": VAL_FLOOR,
        "skipped_by_teacher": dict(skipped),
        "per_domain": table,
    }
    (OUT / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")

    print("teacher        ", TEACHER)
    print("records        ", len(rows), "(skipped:", dict(skipped) or "none", ")")
    print("train / val    ", len(train), "/", len(val))
    print("domains        ", len(table))
    print()
    print(f"{'domain':28s} {'total':>6s} {'train':>6s} {'val':>4s}")
    for domain, c in sorted(table.items(), key=lambda kv: kv[1]["total"]):
        print(f"{domain:28s} {c['total']:6d} {c['train']:6d} {c['val']:4d}")
    thin = [d for d, c in table.items() if c["total"] < 40]
    if thin:
        print()
        print("thin domains (<40 records):", ", ".join(sorted(thin)))
    if len(train) < 100:
        print("warning: fewer than 100 training examples, tuning will be weak", file=sys.stderr)


if __name__ == "__main__":
    main()
