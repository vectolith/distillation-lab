# distillation-lab

Data and tuning files for the ASH PRIME models (vectolith). Each model has its own folder.

## ash-prime/

- `ash-prime/corpus/` — 1404 records, 24 domains, 24 shards of 60, teacher vectolith, source handwritten, all in train (no holdout); `manifest.json` inside.
- `ash-prime/eval/` — the 30 eval items, 18 extra items, and the eval harness.
- `ash-prime/pipeline/` — `rebuild_corpus.py` (verify + reshuffle + manifest), `sft_dataset.py` (export), `build_seeds.py` + `seeds.jsonl` (seed bank), `taxonomy.json` (24 domains).

## Hugging Face

`vectolith/distillation-lab` mirrors `ash-prime/`; `.github/workflows/hf-sync.yml` uploads on push to main and mirrors deletions.

## Licence

Apache License 2.0, Copyright 2026 Vectolith.
