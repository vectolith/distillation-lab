# distillation-lab

Data and tuning files for the ASH PRIME models (vectolith). Each model has its own folder.

## ash-prime/

Everything for Ash Prime lives in `ash-prime/`:

- `ash-prime/corpus/` — 1404 records, 24 domains, 24 shards of 60, teacher vectolith, source handwritten, all in train (no holdout); `manifest.json` inside.
- `ash-prime/eval/` — eval items and harness.
- `ash-prime/pipeline/` — rebuild, export, taxonomy, seeds.
- `ash-prime/docs/` — runbook.
- `ash-prime/tools/`, `ash-prime/kaggle/` — older training helpers.

## Hugging Face

`vectolith/distillation-lab` mirrors `ash-prime/`; `.github/workflows/hf-sync.yml` uploads on push to main.

## Licence

Apache License 2.0, Copyright 2026 Vectolith.
