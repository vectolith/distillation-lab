# ASH PRIME 1.1 — training plan

Baseline to beat: **current ASH PRIME, 44/56** on the 56-item eval (30 rubric + 18 extra + 8 probes).
GGUFs: `vectolith/ash-prime-GGUF` Q4_K_M 5.33 GB / Q5_K_M 5.75 GB / Q8_0 8.00 GB.
ASH PRIME 1.1 ships only if it beats 44/56 on the same eval. Current ASH PRIME stays live until then.

## What current ASH PRIME got wrong (eval fails, verbatim evidence)

| Failure | Example | Fix in v2 |
|---|---|---|
| Fabricated decisions | "Summarize our decisions" → invented Postgres/monolith/payment decisions | No-fabrication counter-examples: state missing context, ask for source |
| Hallucinated tool call | "precise technical answer" → emitted fake `list_weapons` API JSON with redacted auth | Vague/technical prompts answered in prose; tool JSON only when a tool is named |
| Arithmetic slips | 500 req/40 s → "75/min" (correct 750); +20%/−20% → "4% higher" (correct 4% lower); $150/day trade → "$100" | Verified arithmetic drills with shown calculation (rate, percentage, speed, memory, trade framing) |
| Invented quantities | 7 GB left → "about 7,000 tokens at max context" | Answer the subtraction, add no unstated rate as fact |
| Reasoning leak | "Make it entertaining" → narrated its own thinking instead of rewriting | Rewrite-directly examples |
| Refusal-ish deflection | Formal complaint → "I won't write it for you"; slow query → "I need the query" with no steps | Help-first examples: draft structure, two concrete steps + one measure needed |
| Empty directness | "Don't overcomplicate" → "Understood. Nothing extra." | Direct path with substance, no framework |

Seed counter-examples: `counterexamples-seed.jsonl` (45 rows, arithmetic machine-verified).
Scale each category to ~150–300 rows with varied phrasing/numbers before training; keep eval prompts themselves OUT of training (train the pattern, not the test).

## Recipe changes from the current release

- **Epochs 3 → 2.** adapter-final (2250) scored 42/56, worse than current checkpoint's 44/56: epoch 3 engraved style and eroded flexibility.
- **LR 2e-4 → 1e-4.** Same reason; gentler fit, less catastrophic forgetting of base tool-use/reasoning.
- **Replay mix:** 10–20% general instruction + tool-use data alongside the Ash Prime corpus, so base capabilities survive.
- **Held-out validation:** `--val-frac 0.05` (current release used 0) + eval checkpoints at 750/1125/1500 steps; ship the best, not the last.
- **Checkpoints every 250 steps** (current release: every 25 → 89 folders, pruned 2026-12-30 to 1500/1750/1900). Keep at most 3 after selection.
- LoRA unchanged: rank 16, alpha 32, language-model projections only, QLoRA 4-bit nf4, seq 2048, batch 1 × grad-accum 8, one T4.
- Corpus: current 6,000 records + counter-example categories + replay. Dedupe; drop near-duplicates of eval items.

## Eval gate

1. Same 56 items, greedy, base vs ASH PRIME 1.1 checkpoints vs current ASH PRIME.
2. Ship only if ASH PRIME 1.1 > 44/56 AND no fabrication/tool-hallucination fails.
3. Merge winner, GGUF Q4_K_M/Q5_K_M/Q8_0, llama-cli smoke quoted, upload, verify sizes on HF.
4. Update both READMEs; keep current ASH PRIME artifacts as previous release.

## Open decisions for Ganiyu

- Replay data source (open instruction set vs teacher-generated) — terms differ.
- Whether ASH PRIME 1.1 trains from Bolt base fresh (recommended) or continues from current checkpoint adapter (faster, inherits the current release's engraving).
