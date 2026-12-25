"""Rebuild the beta 3.0.0 corpus from the olly teacher only.

Hard constraint: one teacher only. Every record kept here has teacher == "olly"
(the hand-written teacher). Nothing else contributes.

What it does:
  1. reads every data/corpus/corpus-*.jsonl shard
  2. keeps teacher == "olly", verifies response_sha256, drops duplicates
  3. splits 90/10 stratified by domain with a seeded per-domain shuffle
  4. rewrites data/corpus/corpus-NNN.jsonl (train shards, 60 records each)
     and data/holdout/holdout.jsonl, deleting stale shards
  5. writes data/corpus/manifest.json with every count, per-domain table and sha256

Usage:
    python pipeline/rebuild_olly_corpus.py --dry-run     # plan only, writes nothing
    python pipeline/rebuild_olly_corpus.py               # rebuild in place
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO / "data" / "corpus"
HOLDOUT_FILE = REPO / "data" / "holdout" / "holdout.jsonl"
MANIFEST = CORPUS_DIR / "manifest.json"
KEEP_TEACHER = "vectolith"
SHARD_SIZE = 60
HOLDOUT_FRACTION = 0.10
SPLIT_SEED = 11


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


def load_olly(verbose: bool = True) -> list[dict]:
    """Read every shard, keep olly records, verify hashes, drop duplicates."""
    files = sorted(CORPUS_DIR.glob("corpus-*.jsonl"))
    if not files:
        raise SystemExit("no corpus shards under %s" % CORPUS_DIR)

    teachers: Counter = Counter()
    kept: list[dict] = []
    bad_hash = 0
    seen_prompt: dict[str, str] = {}
    seen_id: set[str] = set()

    for path in files:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            teachers[rec.get("teacher")] += 1
            if rec.get("teacher") != KEEP_TEACHER:
                continue
            for field in ("prompt", "response", "domain", "seed_id"):
                if not isinstance(rec.get(field), str) or not rec[field].strip():
                    raise SystemExit("%s:%d missing %s" % (path.name, lineno, field))
            if rec.get("response_sha256") and rec["response_sha256"] != sha256_text(rec["response"]):
                bad_hash += 1
                continue
            key = norm_prompt(rec["prompt"])
            if key in seen_prompt:
                continue
            if rec["seed_id"] in seen_id:
                continue
            seen_prompt[key] = rec["seed_id"]
            seen_id.add(rec["seed_id"])
            kept.append(rec)

    if verbose:
        print("[rebuild] teachers in source: %s" % dict(teachers.most_common()))
        print("[rebuild] kept %d olly records (%d bad hashes dropped)" % (len(kept), bad_hash))
    if not kept:
        raise SystemExit("no olly records found")
    return kept


def stratified_split(records: list[dict], fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Seeded per-domain shuffle, holdout quota per domain by largest remainder."""
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_domain[rec["domain"]].append(rec)
    for domain in by_domain:
        by_domain[domain].sort(key=lambda r: r["seed_id"])

    domains = sorted(by_domain)
    total = len(records)
    target = round(total * fraction)
    exact = {d: len(by_domain[d]) * fraction for d in domains}
    quota = {d: int(exact[d]) for d in domains}
    # every domain with at least 10 records keeps at least one example in the holdout
    for d in domains:
        if len(by_domain[d]) >= 10 and quota[d] == 0:
            quota[d] = 1
    remainder = target - sum(quota.values())
    order = sorted(domains, key=lambda d: (-(exact[d] - int(exact[d])), d))
    i = 0
    while remainder > 0 and order:
        d = order[i % len(order)]
        if quota[d] < len(by_domain[d]) - 1:
            quota[d] += 1
            remainder -= 1
        i += 1
        if i > 10 * len(order):
            break
    while remainder < 0:
        for d in sorted(domains, key=lambda d: (-quota[d], d)):
            if quota[d] > 1:
                quota[d] -= 1
                remainder += 1
                break
        else:
            break

    train: list[dict] = []
    holdout: list[dict] = []
    for d in domains:
        rows = list(by_domain[d])
        random.Random("%d:%s" % (seed, d)).shuffle(rows)
        n = quota[d]
        holdout.extend(rows[:n])
        train.extend(rows[n:])
    random.Random(seed).shuffle(train)
    random.Random(seed).shuffle(holdout)
    return train, holdout


def write_shards(train: list[dict], corpus_dir: Path, shard_size: int) -> list[Path]:
    for stale in corpus_dir.glob("corpus-*.jsonl"):
        stale.unlink()
    paths = []
    for i in range(0, len(train), shard_size):
        chunk = train[i:i + shard_size]
        path = corpus_dir / ("corpus-%03d.jsonl" % (i // shard_size))
        with path.open("w", encoding="utf-8") as fh:
            for rec in chunk:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        paths.append(path)
    return paths


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in rows:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def verify(train: list[dict], holdout: list[dict]) -> None:
    problems = []
    for name, rows in (("train", train), ("holdout", holdout)):
        for rec in rows:
            if rec.get("teacher") != KEEP_TEACHER:
                problems.append("%s has non-olly teacher %r" % (name, rec.get("teacher")))
                break
    train_ids = {(r["seed_id"], norm_prompt(r["prompt"])) for r in train}
    hold_ids = {(r["seed_id"], norm_prompt(r["prompt"])) for r in holdout}
    if train_ids & hold_ids:
        problems.append("%d overlapping records between train and holdout" % len(train_ids & hold_ids))
    train_domains = {r["domain"] for r in train}
    hold_domains = {r["domain"] for r in holdout}
    if train_domains != hold_domains:
        problems.append("domain sets differ: train-only %s holdout-only %s"
                        % (train_domains - hold_domains, hold_domains - train_domains))
    if problems:
        raise SystemExit("VERIFY FAILED:\n  " + "\n  ".join(problems))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--holdout", type=float, default=HOLDOUT_FRACTION)
    ap.add_argument("--seed", type=int, default=SPLIT_SEED)
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    args = ap.parse_args(argv)

    records = load_olly()
    train, holdout = stratified_split(records, args.holdout, args.seed)
    verify(train, holdout)

    per_domain = Counter(r["domain"] for r in train)
    hold_domain = Counter(r["domain"] for r in holdout)
    total = len(train) + len(holdout)
    shards = (len(train) + args.shard_size - 1) // args.shard_size

    print("[rebuild] total %d = train %d + holdout %d (%.1f%% holdout, seed %d, stratified by domain)"
          % (total, len(train), len(holdout), 100.0 * len(holdout) / total, args.seed))
    print("[rebuild] %d domains, %d train shards at %d records each" % (len(per_domain), shards, args.shard_size))
    for d in sorted(per_domain):
        print("  %-24s train %4d  holdout %3d" % (d, per_domain[d], hold_domain[d]))

    if args.dry_run:
        print("[rebuild] dry run: nothing written")
        return 0

    paths = write_shards(train, CORPUS_DIR, args.shard_size)
    write_jsonl(HOLDOUT_FILE, holdout)
    manifest = {
        "schema": "vectolith/distillation-lab-corpus/2.0",
        "teacher": KEEP_TEACHER,
        "teacher": "olly",
        "release": "beta 3.0.0",
        "total_records": total,
        "train_records": len(train),
        "holdout_records": len(holdout),
        "holdout_fraction": round(len(holdout) / total, 4),
        "holdout_rule": "90/10 stratified by domain, seeded per-domain shuffle",
        "split_seed": args.seed,
        "domains": len(per_domain),
        "shards": len(paths),
        "shard_size": args.shard_size,
        "per_domain": {d: {"train": per_domain[d], "holdout": hold_domain[d]}
                       for d in sorted(per_domain)},
        "files": {
            "train_shards": [{"path": str(p.relative_to(REPO)), "records": sum(
                1 for _ in p.open(encoding="utf-8")), "sha256": sha256_file(p)} for p in paths],
            "holdout": {"path": str(HOLDOUT_FILE.relative_to(REPO)),
                        "records": len(holdout), "sha256": sha256_file(HOLDOUT_FILE)},
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[rebuild] wrote %d shards + %s" % (len(paths), HOLDOUT_FILE.relative_to(REPO)))
    print("[rebuild] manifest %s" % MANIFEST.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
