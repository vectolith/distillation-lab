"""Build the v9 SFT splits in chat-messages format.

Source of truth is the checked-in corpus (data/corpus/*.jsonl, train side) and
data/holdout/holdout.jsonl (val side). Output is one JSONL record per example:

    {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}

Usage:
    python3 ash-prime/tools/build_v9_data.py --out /path/to/out_dir
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def to_messages(rec: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": rec["system"]},
            {"role": "user", "content": rec["prompt"]},
            {"role": "assistant", "content": rec["response"]},
        ]
    }


def load(paths: list[Path]) -> list[dict]:
    out = []
    for p in paths:
        with p.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(to_messages(json.loads(line)))
    return out


def write(rows: list[dict], path: Path) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = load(sorted(Path(p) for p in glob.glob(str(ROOT / "data/corpus/corpus-*.jsonl"))))
    val = load([ROOT / "data/holdout/holdout.jsonl"])

    write(train, out / "train.jsonl")
    write(val, out / "val.jsonl")

    meta = {
        "schema": "vectolith/distillation-lab-v9/1.0",
        "train_records": len(train),
        "val_records": len(val),
        "format": "chat-messages",
    }
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
