# ASH PRIME 1.1 — new-data dataset report

File: `dataset-point-1-new.jsonl` — **34,000 rows**.
History: 6,000 → 18,000 (mastery) → **34,000 new** on 2026-12-30
(Ganiyu: "If it needs more, feed it" + "make it 10,000 steps").
Total corpus with existing 6,000 = **40,000**.
Training: 40,000 × 2 epochs ÷ 8 examples/step = **10,000 steps**.
Not uploaded, not trained.

## Dedupe pass (2026-12-30)
Downloaded all 100 corpus shards (6,000 records) from
vectolith/distillation-lab ash-prime/corpus + 48 eval prompts.
Checked every user turn in the 18,000-row set: normalized exact match
and token Jaccard ≥ 0.80. **26 rows flagged and removed** (incl. verbatim
eval prompts that had leaked via seed rows), replaced in expansion.
Final recheck over all 34,000: **0 flagged** vs corpus+eval.

## Expansion families added (16,026 rows)
Reasoning/planning 2,000 · explainers (science/tech/money/health) 1,800 ·
reading comprehension 1,500 · writing forms 1,500 · coding in more
languages 1,500 · multi-turn extra 1,398 · advice/trade-offs 1,200 ·
tool chains 1,200 · role depth 1,200 · summarization faithfulness 1,200 ·
voice-evolution 1,000 · conversation repair 528.
Voice-evolution: core upbeat voice persists, adapts to user-set style,
warms over turns, remembers settings; serious topics calm.

## Final validation
- Exactly 34,000 rows; schema {category, messages} asserted.
- 0 duplicate first prompts; 0 Lagos/Nigeria; 0 system prompts.
- Assistant length median 171 chars, mean 228;
  short/medium/long 15,396 / 13,626 / 4,978 (45%/40%/15%).
- Turns: 25,864 single-exchange, 2,552 four-message,
  4,463 six-message, 1,121 eight-message.
- Arithmetic computed in code; clean JSON only when tool named.

## Known limits
- Template-generated: frames repeat, some rows carry "(case N)" style
  uniquifiers that should be stripped/rephrased in a rewrite pass.
- Knowledge/explainer slices hand-written and shallow.
- 10,000 steps on one T4 is a long run: checkpoint-push every 250 steps
  and resume planning are mandatory; consider LR schedule for 10k steps
  (cosine to near-zero, warmup ~200) rather than reusing the 2,250-step one.
- Sample human/teacher rewrite pass recommended before training.

## Final data prep + intelligent improvement (2026-12-30)
Data prep only — no training started.

### Rewrite pass (34,000 new rows)
- Stripped 14,532 template-artifact messages: `(case N)`, `(explainer N)`,
  `(example N)`, `(request N)`, `(scenario N)`, `(chain N)`, `(session N)`,
  `(version N)`, `(chat N)`, `(Context: …, attempt N.)` (context kept as a
  natural "I'm X, based in Y" clause).
- Stripping created 6,480 duplicate first prompts; all rephrased naturally
  with situational context (no uniquifiers). Final: 34,000 rows, 34,000
  unique first prompts, 0 artifacts, 0 Lagos/Nigeria rows.

### Combined pool, val split, top-up (per TRAINING-PACKAGE.md)
TRAINING-PACKAGE.md requires a 42,000-row pool for 40,000 train + 2,000
held-out val at exactly 10,000 steps. Built accordingly:
existing corpus 6,000 (100 shards downloaded from
vectolith/distillation-lab ash-prime/corpus, converted to
{category, messages}: system if present + user + assistant, or messages
as-is) + new 34,000 + 2,000 fresh top-up rows (same slice balance,
unique prompts) = 42,000 pool. Stratified-by-category 2,000-row val split
removed; train topped back to 40,000. Shuffle seed 20261230.
- `dataset-point-1-train.jsonl`: 40,000 rows, sha256 c9f9b97bddf7adaf…
- `dataset-point-1-val.jsonl`: 2,000 rows, sha256 577b402775378d74…
- Train/val prompt overlap: 0. Steps: 40,000 × 2 ÷ 8 = 10,000.

### Intelligent improvement across all 40,000 (+val/top-up pool)
Applied to existing 6,000 + new 34,000 + top-up 2,000 before splitting:
- Rows rewritten: 24,238 of 42,000 pool rows (first-pass audit).
- Stiff system prompts warmed to upbeat Ash Prime voice: 4,464.
- Warm openers added where answers were stiff (serious/formal/format-locked/
  JSON/code/faithful-summarization excluded): 21,855 first pass.
- Contractions humanized: 1,548 messages. Short answers widened with a
  helpful follow-up (no new facts): 638.
- Errors fixed: "The a …" grammar 2,400 messages; "day(s)" 1,370 messages.
- Assistant length: median 138 → 146 chars, mean 177.3 → 184.0 (pool,
  first pass). Final train median 142, mean 183.9; val median 143.
- Sample audit caught and fixed: warm openers on faithful-summarization
  rows (1,200 removed — summarization adds nothing) and lowercased
  sentence starts after openers (normalized to "Nice one! …").
- Serious register preserved (grief/formal/overwhelm/health excluded from
  upbeat openers); format-locked rows (exact/one-sentence/JSON/translate/
  brief/formal) untouched by voice edits.

### Validation
- Schema {category, messages} asserted on new/train/val; last message
  always assistant; roles only system/user/assistant; non-empty content.
- Compatible with train_bolt_e4b_lora_resume.py JsonlSFT: it reads
  r["messages"], prompt = all but last, loss on final assistant answer.
  Note: multi-turn rows therefore train loss on the final turn only.
- Unique first prompts: new 34,000/34,000, train 40,000/40,000,
  val 2,000/2,000. Artifacts: 0 everywhere.
- Flag: the pre-existing 6,000 corpus contains 44 Lagos/Nigeria rows
  (incl. world_englishes and weather/population questions); 42 landed in
  train, 2 in val. New + top-up data: 0. Existing rows were converted
  as-is per instructions, not place-edited — decision for Ganiyu/parent
  if the place rule should also purge/replace those 44.

## Lagos/Nigeria purge (2026-12-30, Ganiyu approved)
Removed every row mentioning Lagos or Nigeria (case-insensitive, any
message): **42 from train, 2 from val, 0 from new** (44 total, all from
the pre-existing corpus). Each replaced in-place with a fresh
place-generalized row in the same category/style using varied worldwide
places (Paris, Tokyo, Toronto, Sydney, Berlin, Lisbon, Seoul, Nairobi,
Mumbai, São Paulo, Cairo, Jakarta, etc.), preserving system prompt where
present. Train stays exactly **40,000**, val exactly **2,000**, new
34,000. Validation: 0 Lagos/Nigeria in train/val/new, unique first
prompts in each file, train/val prompt overlap 0, schema valid, last
message always assistant.

## Shards for upload
`shards/` contains train/val/new split into 6 shards, each < 8 MiB,
with row counts and SHA-256 in `shards/MANIFEST.md`:
train-000 (16,802), train-001 (16,866), train-002 (6,332),
val-000 (2,000), new-000 (17,379), new-001 (16,621).
Not uploaded, not trained.
