# ASH PRIME / FYR PRIMA — LoRA adapters

Adapters from the Colab T4 run, 2026-11-29 09:43–10:16 UTC.

| Adapter | Base model | Teachers | Records | Epochs | Steps | Train loss | Seed |
|---|---|---|---|---|---|---|---|
| ASH PRIME | Qwen3-4B-Instruct-2507 | 5 | 324 | 2 | 82 | 0.8967 | 11 |
| FYR PRIMA | Qwen3-1.7B | 3 | 210 | 2 | 54 | 1.0237 | 29 |

Teacher panel (corpus): granite-3.1-3b-a800m, granite-4.2-3b, minicpm5-2b, lfm2.5-2.6b, phi-4-mini-instruct.
Grader: local Qwen3.5-2B (ash-prime-semantic-grader-v2), 3 criteria per case.
ASH PRIME trained on all 5 teachers; FYR PRIMA on granite-4.2-3b, minicpm5-2b, phi-4-mini-instruct.
Whole run: 1577.4 s. ASH PRIME train 559.8 s, FYR PRIMA train 178.8 s.

## Where the binaries live

Adapter weights are NOT in this repo (GitHub rejects/distorts repos at this size).
Get them from the Kaggle dataset: https://www.kaggle.com/datasets/vectolith/ash-prime-fyr-prima-adapters
(fyr-prima-adapter.zip 63.5MB, ash-prime-adapter.zip 119MB)

Verify anything you download against SHA256SUMS.txt.

## In this repo

- ash-prime-sft.jsonl, fyr-prima-sft.jsonl — exact training records
- ash-prime-training-manifest.json, fyr-prima-training-manifest.json
- ash-prime-evaluation.json, fyr-prima-evaluation.json — 30 outputs per student
- run-summary.json — timings, loss, seeds, hardware
- SHA256SUMS.txt — checksums of the published adapters

## Eval status

Generation completed; no rubric scores have been recorded yet. No accuracy numbers are claimed here.
