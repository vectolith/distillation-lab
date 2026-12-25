#!/usr/bin/env python3
"""Import the released Ash Prime SFT records into the corpus.

Reads ash-prime's training/v0.1.1-sft.jsonl (messages, source, task_id, category)
and writes ash-prime/corpus/corpus-ash-sft-001.jsonl in corpus shape. Duplicates
are removed by rebuild_corpus.py, which keeps the first copy it reads.

usage: import_ash_sft.py --src v0.1.1-sft.jsonl [--out ash-prime/corpus/corpus-ash-sft-001.jsonl]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "ash-prime" / "corpus" / "corpus-ash-sft-001.jsonl"

# Ash Prime's own categories -> corpus domains. Three persona domains are new:
# the capability domains describe tasks, these describe who the model is.
CATEGORY_DOMAIN = {
    "identity": "persona_identity",
    "register": "persona_register",
    "skill": "persona_skill",
}


def domain_for(rec: dict) -> str:
    cat = (rec.get("category") or "").strip().lower()
    if cat in CATEGORY_DOMAIN:
        return CATEGORY_DOMAIN[cat]
    src = (rec.get("source") or "").strip().lower()
    if src == "run42":
        return "persona_skill"
    return "persona_identity"


def to_record(rec: dict, index: int) -> dict | None:
    msgs = [m for m in rec.get("messages", [])
            if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()]
    if len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant":
        return None
    task_id = str(rec.get("task_id") or "").strip()
    seed_id = "ash-" + (task_id if task_id else "%05d" % index)
    return {
        "seed_id": seed_id,
        "domain": domain_for(rec),
        "messages": [{"role": m["role"], "content": m["content"]} for m in msgs],
        "teacher": "vectolith",
        "source": "ash-sft",
        "response_sha256": hashlib.sha256(msgs[-1]["content"].encode("utf-8")).hexdigest(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="path to v0.1.1-sft.jsonl")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    rows, skipped = [], 0
    for i, line in enumerate(Path(args.src).read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        rec = to_record(json.loads(line), i)
        if rec is None:
            skipped += 1
            continue
        rows.append(rec)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("[import] wrote %d records to %s (%d skipped)" % (len(rows), out.relative_to(REPO), skipped))
    for d, n in sorted(Counter(r["domain"] for r in rows).items()):
        print("  %-22s %4d" % (d, n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
