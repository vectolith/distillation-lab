---
license: other
task_categories:
  - text-generation
language:
  - en
tags:
  - ash-prime
  - evaluation
size_categories:
  - n<1K
---

# distillation-lab / ash-prime-eval

Held-out records (90/10 stratified by domain, seed 11) used to grade ASH PRIME.

## Columns

- seed_id, domain, prompt, system, response

## Loading

    from datasets import load_dataset
    ds = load_dataset("parquet", data_files="data.parquet")
