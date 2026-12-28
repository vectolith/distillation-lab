# distillation-lab

Datasets and tuning files for the ASH PRIME models.

## Layout

    ash-prime/corpus/     corpus shards (corpus-000.jsonl …), manifest.json
    ash-prime/eval/       items_30.json, items_extra.json, long_context_items.json, run_eval.py, README.md
    ash-prime/pipeline/   rebuild_corpus.py, sft_dataset.py, build_seeds.py, import_ash_sft.py, seeds.jsonl, seeds.manifest.json, taxonomy.json

## Record

    seed_id, domain, prompt, system, response, teacher, source, response_sha256

Teacher `vectolith`. Source `handwritten`, `ash-sft` (imported released SFT records) or `self-distilled` (self-improvement loop winners). Every record is in train; counts are in ash-prime/corpus/manifest.json.

## Commands

    python3 ash-prime/pipeline/rebuild_corpus.py --dry-run
    python3 ash-prime/pipeline/rebuild_corpus.py

## Links

- Dataset: https://huggingface.co/datasets/vectolith/distillation-lab (mirrors ash-prime/, synced on push)
- Model: https://huggingface.co/vectolith/ash-prime

Licence: Apache-2.0, Copyright 2026 Vectolith.
