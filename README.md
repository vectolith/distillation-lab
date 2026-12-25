# distillation-lab

Corpus and tuning path for the ASH PRIME / FYR PRIMA line. No weights live here.

One corpus, one teacher: every record has `teacher: "vectolith"` and `source:
"handwritten"`. Version 4.0.0, 1404 records, 24 domains, every record in train.

## Corpus

- `ash-prime/corpus/corpus-000.jsonl` … `corpus-023.jsonl` — 24 shards of 60 records (last 24), 1404 total.
- `ash-prime/corpus/manifest.json` — counts, per-domain table, sha256 per shard.
- Record schema: `seed_id`, `domain`, `prompt`, `system`, `response`, `teacher`, `source`, `response_sha256`.
- No holdout: the holdout split was retired in 4.0.0 and every record is in train.

The corpus is materialized in the repo, not re-rolled at train time.
`pipeline/rebuild_corpus.py` checks every record, recomputes `response_sha256`,
shuffles all records with seed 11, rewrites the shards and the manifest.

## Layout

    ash-prime/corpus/                 24 train shards + manifest
    pipeline/rebuild_corpus.py   verify, reshuffle, rewrite shards + manifest
    pipeline/sft_dataset.py      corpus -> ash-prime/vertex/train.jsonl (+ val if a holdout exists)
    pipeline/vertex_sft.py       Vertex supervised tuning submit/poll
    pipeline/taxonomy.json       24 domains, subtopics, weights
    pipeline/build_seeds.py      seed bank (prompts + composition)
    ash-prime/eval/items_30.json           the 30 eval items + rubrics
    ash-prime/eval/items_extra.json        18 more items (reasoning, tools, calibration)
    ash-prime/eval/run_eval.py             transcripts + deterministic defect flags
    tools/                       older shard/vertex helpers
    docs/RUNBOOK.md              exact commands

## Commands (no GPU needed)

    python3 pipeline/rebuild_corpus.py --dry-run    # per-domain counts, writes nothing
    python3 pipeline/sft_dataset.py                 # exports ash-prime/vertex/train.jsonl
    python3 ash-prime/eval/run_eval.py --help                 # eval harness

## Grading

No local judge model. `ash-prime/eval/run_eval.py` produces transcripts and deterministic
defect flags (think_tag_leak, ends_with_question, hedging_opener, empty,
refusal_phrase); those counts are reproducible and are checked before any
reading. The 30 responses are then graded against the rubric by hand, and nothing
gets a version tag until the per-item table exists.

## Hugging Face dataset

`vectolith/distillation-lab` (Apache-2.0) mirrors `ash-prime/corpus/` and `eval/`.
`.github/workflows/hf-sync.yml` uploads on push to main and mirrors deletions.

## Notes

- Nothing in this repo contains a token, a key or a secret.
- Tuned model artifacts stay on the Hub; this repo holds data and code.

## Licence

Apache License 2.0, Copyright 2026 Vectolith.
