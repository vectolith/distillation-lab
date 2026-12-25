---
license: other
task_categories:
  - text-generation
language:
  - en
tags:
  - ash-prime
  - distillation
  - olly
  - sft
size_categories:
  - 1K<n<10K
---

# distillation-lab / ash-prime-sft

Hand-written olly teacher records for the ASH PRIME supervised fine-tuning line.
Every record is authored by olly; no third-party teacher contributes.

## Columns

- seed_id: stable record id
- domain: one of the 24 corpus domains
- prompt: user turn
- system: the ASH PRIME voice contract (answer first, reasoning second, one caveat)
- response: olly response

## Loading

    from datasets import load_dataset
    ds = load_dataset("parquet", data_files="data.parquet")

## Rebuild

    python3 pipeline/to_hf_datasets.py

Generated from data/corpus/ by pipeline/to_hf_datasets.py.
