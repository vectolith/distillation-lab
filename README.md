# distillation-lab

Datasets and tuning files for the ASH PRIME models.

## Layout

    ash-prime/corpus/    24 shards (corpus-000.jsonl … corpus-023.jsonl), 1404 records, 24 domains, manifest.json
    ash-prime/eval/      items_30.json, items_extra.json, run_eval.py
    ash-prime/pipeline/  rebuild_corpus.py, sft_dataset.py, build_seeds.py, seeds.jsonl, taxonomy.json

## Record

    seed_id, domain, prompt, system, response, teacher, source, response_sha256

Teacher `vectolith`, source `handwritten`. All 1404 records are in train.

## Commands

    python3 ash-prime/pipeline/rebuild_corpus.py --dry-run
    python3 ash-prime/pipeline/rebuild_corpus.py

## Links

- Dataset: https://huggingface.co/datasets/vectolith/distillation-lab (mirrors ash-prime/, synced on push)
- Model: https://huggingface.co/vectolith/ash-prime

Licence: Apache-2.0, Copyright 2026 Vectolith.
