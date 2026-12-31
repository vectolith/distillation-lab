---
license: apache-2.0
language:
  - en
task_categories:
  - text-generation
tags:
  - ash-prime
  - sft
  - instruction-tuning
  - assistant
size_categories:
  - 10K<n<100K
---

# distillation-lab

Datasets and tuning files for the ASH PRIME models by Vectolith.

## ASH PRIME 1.1 dataset

`ash-prime/1.1/` — the current training corpus, fresh-run on **Qwen/Qwen3.5-9B** (Apache-2.0):

- `dataset-1.1-train.jsonl` — **40,000** training rows
- `dataset-1.1-val.jsonl` — **2,000** held-out validation rows
- `dataset-1.1-new.jsonl` — 34,000 newly built rows (subset source of the above)
- `eval-100.json`, `eval-hard-20.json`, `eval-harness.py` — 120-item evaluation
- `README-1.1.md` — full plan, dataset audit, training package, ship gate
- `ash-prime-1.1-kaggle.ipynb` — Kaggle QLoRA training notebook (10,000 steps)

Built for mastery across: multi-turn conversation, tool use, adaptability/roles, voice evolution (upbeat, warm, own personality), arithmetic (machine-verified), coding, no-fabrication, reasoning/planning, writing, summarization faithfulness.

Quality controls: eval contamination removed (0 overlap with eval prompts), 0 duplicate prompts, train/val overlap 0, place-generalized (no single home place), template artifacts stripped, 24,238 rows intelligently rewritten for voice and clarity.

Record format (1.1): `{"category": ..., "messages": [{"role": "system|user|assistant", "content": ...}]}`

Ship gate: legacy eval **50+/56** (current ASH PRIME baseline 44/56), zero fabrication and zero hallucinated-tool fails.

## Layout

    ash-prime/1.1/        ASH PRIME 1.1 dataset, eval, training notebook, README-1.1.md
    ash-prime/corpus/     original corpus shards (corpus-000.jsonl …), manifest.json
    ash-prime/eval/       items_30.json, items_extra.json, long_context_items.json, run_eval.py, README.md
    ash-prime/pipeline/   rebuild_corpus.py, sft_dataset.py, build_seeds.py, import_ash_sft.py, seeds.jsonl, seeds.manifest.json, taxonomy.json

## Original corpus record

    seed_id, domain, prompt, system, response, teacher, source, response_sha256

Teacher `vectolith`. Source `handwritten`, `ash-sft` (imported released SFT records) or `self-distilled` (self-improvement loop winners). Counts are in ash-prime/corpus/manifest.json.

## Sync

GitHub is the source of truth. Every push to `ash-prime/**` mirrors to Hugging Face automatically and verifies file-for-file identical.

## Links

- GitHub: https://github.com/vectolith/distillation-lab
- Dataset: https://huggingface.co/datasets/vectolith/distillation-lab
- Model: https://huggingface.co/vectolith/ash-prime

Licence: Apache-2.0, Copyright 2026 Vectolith.
