#!/usr/bin/env python3
"""Export the distillation-lab corpus to Hugging Face datasets (parquet files).

Writes datasets/ash-prime-sft/ and datasets/ash-prime-eval/ so the repo is
consumable with datasets.load_dataset("parquet", data_files=...) and the
hf-sync workflow can mirror them to the Hugging Face dataset repo.
"""
import glob
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_ROOT = os.path.join(BASE, "datasets")


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_corpus():
    rows = []
    for path in sorted(glob.glob(os.path.join(BASE, "data", "corpus", "**", "*.jsonl"), recursive=True)):
        if os.path.basename(path) == "manifest.json":
            continue
        rows.extend(read_jsonl(path))
    return rows


def load_holdout():
    return read_jsonl(os.path.join(BASE, "data", "holdout", "holdout.jsonl"))


def write_dataset(name, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = os.path.join(OUT_ROOT, name)
    os.makedirs(out, exist_ok=True)
    columns = {
        "seed_id": [r.get("seed_id") for r in rows],
        "domain": [r.get("domain") for r in rows],
        "prompt": [r.get("prompt") for r in rows],
        "system": [r.get("system") for r in rows],
        "response": [r.get("response") for r in rows],
    }
    table = pa.table(columns)
    path = os.path.join(out, "data.parquet")
    pq.write_table(table, path, compression="zstd")
    print(name, len(rows), "->", path)


def main():
    corpus = load_corpus()
    holdout = load_holdout()
    write_dataset("ash-prime-sft", corpus)
    write_dataset("ash-prime-eval", holdout)


if __name__ == "__main__":
    main()
