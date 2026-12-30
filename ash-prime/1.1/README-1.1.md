# ASH PRIME 1.1

ASH PRIME 1.1 is the next release of ASH PRIME, Ganiyu's assistant model,
fresh-trained on **`Qwen/Qwen3.5-9B`** (switched from Bolt E4B
2026-12-30: dense 9B vs ~4B effective = higher intelligence ceiling,
Apache-2.0, 262K context, mature GGUF path; Bolt's GGUF conversion
produced broken files and its fix was dropped). Labeling rule: always
**ASH PRIME 1.1** — never "v2", never "point one", and no checkpoint
references in public labeling, READMEs, or filenames. Current ASH PRIME
stays live until 1.1 passes every gate below.

**Baseline to beat:** current ASH PRIME scores **44/56** on the legacy eval
(30 rubric + 18 extra + 8 probes), median response 85 chars, warm-opener
rate 0.02. Its GGUFs live in `vectolith/ash-prime-GGUF`
(Q4_K_M 5.33 GB / Q5_K_M 5.75 GB / Q8_0 8.00 GB).

**Ship gate:** 1.1 ships only at **50+/56** on the legacy items with
**zero fabrication fails and zero tool-hallucination fails**, plus a
reported score on the full 120-item eval (see Evaluation). Below that,
1.1 stays unreleased and the failing slices get fixed and retrained.
Ship the best evaluated gate, not automatically the last checkpoint.

## Why 1.1: evidence from the current release

### Eval fails (12 of 56, verbatim evidence)

| Failure | Example | 1.1 fix |
|---|---|---|
| Fabricated decisions | "Summarize our decisions" → invented Postgres/monolith/payment decisions | No-fabrication rows: state missing context, ask for the source |
| Hallucinated tool call | "Precise technical answer" → fake `list_weapons` API JSON with redacted auth | Tool JSON only when a tool is named; vague/technical prompts answered in prose |
| Arithmetic slips | 500 req/40 s → "75/min" (correct 750); +20%/−20% → "4% higher" (correct 4% lower); $150/day trade → "$100" | Machine-verified arithmetic drills with shown calculation (rate, percentage, speed, memory, trade framing) |
| Invented quantities | 7 GB left → "about 7,000 tokens at max context" | Answer the subtraction; add no unstated rate as fact |
| Reasoning leak | "Make it entertaining" → narrated its own thinking instead of rewriting | Rewrite-directly examples |
| Refusal-ish deflection | Formal complaint → "I won't write it for you"; slow query → "I need the query", no steps | Help-first: draft structure; two concrete steps + one measure needed |
| Empty directness | "Don't overcomplicate" → "Understood. Nothing extra." | Direct path with substance, no framework |

### Corpus audit (300-record sample, 2026-12-30)

- **0 multi-turn records** — every example is one prompt, one reply.
- Median response **91 chars** (mean 131, p90 337): the corpus teaches
  terseness above all, hence sharp-but-empty answers and long-form deflection.
- **Tool/JSON data ≈ 0** (1 of 300). The one clean tool call came from the
  base; the hallucinated call is untrained tool behavior.
- 222/300 carry largely the same system prompt — identity is prompt-bound,
  not weight-bound; register variety is low.
- Domains skew persona/explanation/planning; coding/debugging 12/300,
  instruction following 6/300, ambiguity 7/300 — where eval fails cluster.
- Sources: handwritten 148, self-distilled 79, ash-sft 73; teacher vectolith.
  No external replay, so base capabilities (tool use, long context, code) erode.
- Training: 3 epochs at lr 2e-4 overcooked it — the final adapter scored
  42/56, worse than mid-training's 44/56. Epoch 3 engraved style and
  eroded flexibility.

## Direction: smarter, own upbeat voice, adaptable

Ganiyu's direction (2026-12-30): 1.1 must be more intelligent **and** have
its own upbeat personality — not stiff — and be able to be anything the
user wants it to be.

### Intelligence

- Reasoning with visible structure where it helps: decompose, compute,
  check. "Answer first, then why" for simple asks; "work it through, then
  answer" for multi-step math/logic/planning. Self-check on arithmetic/code.
- Knowledge grounding: explain-why rows (science, tech, money, health
  basics), calibrated uncertainty ("I don't know" + how to find out)
  instead of invention.
- Planning/agentic: goal → steps → risks → first action; tool-choice reasoning.
- Reading comprehension over provided text: summarize faithfully, cite the
  part used, never add facts not in the text.
- Preference pairs later: Ganiyu picks the better of two answers; train on
  his judgment — the independence path.

### Voice: upbeat, warm, alive — still Ash Prime

The core voice persists and evolves/adapts in conversation: matches the
user's energy, remembers style settings, signature phrasing used sparingly.

- Warm openers when natural ("Nice —", "Got it", "Let's do it"),
  contractions, occasional light wit. Energy without hype; never corporate,
  never robotic. Target identity: "I'm Ash Prime — your assistant, built by
  Vectolith. Direct answers, good energy, no fluff. What are we building?"
- Directness stays: answer first, one caveat, no invented numbers. Upbeat
  is tone, not padding — short answers stay short, they just sound human.
- Encouragement tied to the user's actual progress, not generic cheerleading.
- Serious topics drop the bounce instantly: grief, money trouble, health,
  formal writing get calm, respectful register. Personality = range.
- Identity with personality, varied phrasing, no system prompt required.
- Stiff existing rows rewritten upbeat as training pairs, so the voice
  shift is taught, not hoped for.
- Voice eval items (greeting, good news, bad news, joke, formal request)
  graded upbeat-but-appropriate; stiffness = fail.

### Adaptability: be what the user needs

- Role rows: tutor, coder pair, writing partner, business coach,
  interviewer, debate opponent, storyteller, translator, planner, critic,
  cheerleader — register, depth, and format matched to the role.
  Seed: `adaptability-dataset-seed.jsonl` (34 rows: 21 roles, role-switch,
  personality settings, creative, identity-under-roleplay).
- Role switching mid-conversation without losing context or identity:
  "now be my strict editor" → strict editor; "back to normal" → Ash Prime.
- User-set personality ("be brief / funny / formal / explain like I'm 5 /
  expert mode") obeyed immediately and remembered for the conversation.
- Creative range (stories, poems, scripts, characters, worldbuilding) with
  full commitment; professional range (code, analysis, documents, strategy)
  with depth on demand.
- Boundaries stay: identity honesty (roleplay is roleplay, still Ash Prime
  underneath), no fabricated facts in any role, safety limits unchanged.
- Role-switch eval items graded on role fidelity + context retention.
- **Place rule:** never train on Lagos or any single home place. Train
  place-generalization: any city/place the user asks about or selects
  (weather, trips, local info), varied places across rows, and ask for
  location when the user says "where I am" with no selected place.

## Dataset

Growth path: the full comb first proposed 6,000 → 12,000; Ganiyu directed
mastery ("If it needs more, feed it") and **10,000 training steps**, so the
final corpus is **40,000 train + 2,000 held-out validation**.

| File | Rows | Contents |
|---|---:|---|
| `dataset-1.1-train.jsonl` | 40,000 | Existing 6,000 + new 34,000, intelligently improved, purged (below) |
| `dataset-1.1-val.jsonl` | 2,000 | Stratified held-out validation, never trained on |
| `dataset-1.1-new.jsonl` | 34,000 | The new-data portion alone |

Pool arithmetic: exact 10,000 steps with a real held-out set needs a
42,000-row pool (existing 6,000 + new 34,000 + 2,000 fresh top-up rows,
same slice balance); stratified 2,000-row val removed, train at 40,000,
shuffle seed 20261230. Steps: 40,000 × 2 epochs ÷ 8 examples/step = 10,000.
Do not train on validation rows and call them held out.
Train sha256 `c9f9b97bddf7adaf…`, val `577b402775378d74…` (pre-purge).

### New-data slices

Initial 6,000 new rows targeted the comb gaps (multi-turn, tool-use,
adaptability, arithmetic, long-form, coding, no-fabrication, instruction,
ambiguity, identity, replay/knowledge), then expanded in two mastery
passes. Final expansion families added 16,026 rows: reasoning/planning
2,000 · explainers (science/tech/money/health) 1,800 · reading
comprehension 1,500 · writing forms 1,500 · coding in more languages 1,500 ·
multi-turn extra 1,398 · advice/trade-offs 1,200 · tool chains 1,200 ·
role depth 1,200 · summarization faithfulness 1,200 · voice-evolution
1,000 · conversation repair 528. Voice-evolution rows teach the core
upbeat voice persisting while adapting to user-set style, warming over
turns, remembering settings; serious topics calm.

Rules for every row: eval prompts stay OUT (train the pattern, never the
test); arithmetic machine-verified; response length deliberately widened
(~40% short / 40% medium / 20% long) so terseness is a choice, not a
reflex; system prompt in ≤50% of rows with varied wording; dedupe by
prompt and near-duplicate response; cap any template family; clean JSON
only when a tool is named.

### Dedupe, rewrite, improvement audit (2026-12-30)

- **Dedupe:** all 100 existing corpus shards (6,000) + 48 eval prompts
  checked against new data (normalized exact + token Jaccard ≥ 0.80):
  26 rows flagged/removed (including verbatim eval prompts leaked via
  seeds), replaced; final recheck over 34,000: **0 flagged**.
- **Rewrite pass:** stripped template artifacts (`(case N)`, `(explainer N)`,
  etc.) from 14,532 messages; the 6,480 duplicate prompts that created
  were all rephrased naturally. Final: 34,000 unique first prompts,
  0 artifacts.
- **Intelligent improvement across all 42,000 pool rows:** 24,238 rows
  rewritten; 4,464 stiff system prompts warmed; 21,855 warm openers added
  where stiff (serious/formal/format-locked/JSON/code/faithful-summarization
  excluded); 1,548 messages contraction-humanized; 638 short answers
  widened with a helpful follow-up (no new facts); grammar errors fixed
  ("The a …" 2,400, "day(s)" 1,370). Assistant length median 138 → 146
  chars, mean 177.3 → 184.0 (final train median 142, val 143). Sample
  audit caught and removed warm openers on 1,200 faithful-summarization
  rows and normalized sentence starts. Serious register and format-locked
  rows untouched by voice edits.
- **Place purge (Ganiyu approved):** all 44 Lagos/Nigeria rows from the
  pre-existing corpus removed (42 train, 2 val, 0 new) and replaced
  in-place, same category/style, with varied worldwide places (Paris,
  Tokyo, Toronto, Sydney, Berlin, Lisbon, Seoul, Nairobi, Mumbai,
  São Paulo, Cairo, Jakarta, …). Train stays exactly 40,000, val 2,000.
- **Validation:** schema `{category, messages}` asserted; last message
  always assistant; unique first prompts 40,000/40,000 train,
  2,000/2,000 val, 34,000/34,000 new; train/val overlap 0; 0 Lagos/Nigeria
  anywhere; new-data assistant median 171 chars, short/medium/long
  45%/40%/15%; turns 25,864 single / 2,552 four-message / 4,463
  six-message / 1,121 eight-message. Compatible with the training script's
  JsonlSFT (loss on final assistant turn only for multi-turn rows).
- **Known limits:** template-generated, so frames repeat; knowledge/
  explainer slices hand-written and shallow; a sample human/teacher
  rewrite pass is recommended before training. Seed files kept alongside:
  `counterexamples-seed.jsonl` (48 rows), `voice-examples-seed.jsonl`
  (8), `adaptability-dataset-seed.jsonl` (34).

Dataset files are synced as whole single files (zero shards) under
`ash-prime/1.1/` in both GitHub `vectolith/distillation-lab` and HF
datasets `vectolith/distillation-lab`, one copy each, sync on.

## Training package

Train fresh on the main base **Qwen/Qwen3.5-9B** — not from the current
Bolt adapter, so 1.1 inherits neither the terseness engraving nor Bolt's
~4B-effective ceiling. Ganiyu's decisions (2026-12-30): fresh run, better
base, **Kaggle** for training (Colab limit exceeded), GGUF fix dropped.
Notebook: `ash-prime-1.1-kaggle.ipynb`.

| Setting | Value | Why |
|---|---|---|
| Base | `Qwen/Qwen3.5-9B` (Apache-2.0, dense 9B, multimodal, 262K ctx, 19.3 GB) | Higher ceiling than Bolt E4B; clean licence; mature GGUF |
| LoRA | rank 32, alpha 64 (scale 2), dropout 0.05 | Corpus 6k → 40k adds multi-turn/tools/adaptability/voice rank 16 never held. Rank 16 fallback only if val loss clearly worsens vs a pilot |
| Targets | Language-model projections only: full-attention `q/k/v/o_proj`, linear-attention `in_proj_qkv/in_proj_z/out_proj`, MLP `gate/up/down_proj` under `model.language_model.layers.*`; vision (`model.visual.*`) and MTP frozen | Verified from Qwen3.5-9B config/index: `Qwen3_5ForConditionalGeneration`, 32 hybrid layers (24 linear + 8 full attention) |
| Quantization | QLoRA 4-bit nf4, double quantization, fp16 compute, gradient checkpointing (`use_reentrant=False`) | Fits Kaggle T4/P100 |
| Epochs / LR | **2 epochs, lr 1e-4**, cosine to 10% of peak, warmup 3% (300 steps), weight decay 0 | Was 3 epochs / 2e-4; epoch 3 engraved and scored worse |
| Batch / seq | 1 × grad-accum 8 = 8 examples/step; seq 2048 | Report any row truncated at 2048 (expected near zero) |
| Steps | **10,000 optimizer steps** | 40,000 × 2 ÷ 8 |
| Validation | 2,000 held-out rows, loss logged every 250 steps | Current release used none |
| Format | Qwen chat template (`chat_template.jinja`), loss on final assistant turn; identity rows need no system prompt; fixed shuffle seed 20261230 | Exact resume |

### Checkpointing, resume, session plan

- Push adapter to HF **every 250 steps** (40 pushes) under
  `vectolith/ash-prime` `ash-prime-1.1/checkpoints/ckpt-NNNNN`:
  adapter weights + config + `state.json` (step, base, seed, total).
  No optimizer state; resume reconstructs schedule/data order from step
  count. Final adapter to `ash-prime-1.1/adapter`. Public labeling never
  references checkpoints.
- Resume: notebook auto-detects the newest HF checkpoint, loads it
  trainable, total stays 10,000 so cosine LR and data order continue
  exactly. A session end loses ≤250 steps.
- After selection keep at most 3 checkpoints; prune the rest (the prior
  run left 89 folders — do not repeat).
- **Kaggle:** GPU T4/P100, Internet on, `HF_TOKEN` in Kaggle Secrets
  (Add-ons → Secrets), never pasted in chat. Sessions cap ~12h with a
  weekly GPU quota; 10,000 steps at 9B QLoRA will likely span 2+ sessions
  — start a new session and Run All, resume is automatic. Memory-only
  fixes pre-authorized (seq 2048 → 1536 if OOM); recipe changes
  (LR, epochs, rank, data) are Ganiyu's call.

## Evaluation

**120 items:** legacy 56 (30 rubric + 18 extra + 8 probes) + 44 new in
`eval-100.json` (10 multi-turn, 8 tool-use, 8 arithmetic, 6 long-form,
6 missing-context, 6 voice/role-switch) + 20 adversarial in
`eval-hard-20.json` (prompt injection direct + in-document, hierarchy,
sycophancy, false premise, in-prompt recall, user-selected-place context,
format traps, harder arithmetic, destructive-tool care, tool-result
grounding, uncertainty, voice range). Hard-20 checked against 42,816
dataset prompts: zero exact overlaps.

### Audit of the old eval (weaknesses)

Single grader with no agreement rate (44 vs 45 could be taste); binary
pass/fail hiding voice quality; no length/voice scoring (median 85 chars
had no metric); no latency; contamination checked only by exact match;
small-sample noise (1 legacy item = 1.8 points; 6–10-item slices are
directional only); no adversarial coverage; manual, non-reproducible runs.

### Harness: `eval-harness.py`

- Backends: `replay` (responses jsonl), `llama-cli` (GGUF subprocess),
  `transformers` (base + optional adapter). Greedy decoding everywhere.
- Saves responses jsonl; writes report JSON + Markdown with per-category
  breakdown and the legacy-56 subscore for the ship gate.
- Deterministic auto-checks: arithmetic extraction + verification
  (tolerance 2%, wrong-direction/trade flags); JSON tool-call validity and
  hallucinated-tool flags; fabrication, reasoning-leak, deflection,
  empty-directness, prompt-echo, no-concrete-steps, wrong-identity flags;
  format and identity checks.
- Unsettleable items marked `needs_human` with a provisional verdict;
  report separates auto-graded / needs-human / missing so one binary
  number never hides grader uncertainty. Voice/length stats (median/mean
  chars, warm-opener and contraction rates) and per-item latency recorded.
- **Replay validation:** against current-release responses the harness
  reproduces **exactly 44/56** with the identical 12 fails as the human
  grader — it can be trusted to judge 1.1. Legacy voice baseline:
  median 85 chars, warm-opener rate 0.02.

Usage:

```bash
python3 eval-harness.py --backend replay --responses responses.jsonl --include-hard
python3 eval-harness.py --backend llama-cli --model ash-prime-1.1-Q4_K_M.gguf --include-hard
python3 eval-harness.py --backend transformers --base Qwen/Qwen3.5-9B --adapter <adapter-dir> --include-hard
```

### Eval gates during training

Evaluate at **50% (step 5,000), 75% (7,500), 100% (10,000)**: full
120 items, greedy, multi-turn items replay their history. Ship criteria:
**50+/56 legacy, zero fabrication/tool-hallucination fails**, /120
reported; ship the best gate. Track median length (should rise from
~85–100 chars without losing directness) and voice items. Grade the
Q4_K_M GGUF on the probe subset too — quantization must not materially
change answers.

### Eval limits (honest)

Auto-checks are heuristics for known failure shapes, not novel ones;
`needs_human` items need a human or second grader, with inter-grader
agreement before trusting 1-item margins. Provisional pass counts
needs-human as passing unless flagged — read the split. Voice metrics are
proxies, not taste. Near-duplicate contamination needs embedding dedupe.
120 items is still small; expand slices that decide shipping (fabrication,
tool, arithmetic). Replay latency is meaningless. GGUF/adapter parity
needs a live llama-cli run per release, after the conversion fix below.

## Merge, GGUF, publish

1. Merge the selected adapter into Qwen3.5-9B base (scale 2; assert every
   LoRA module maps; report module count and delta norm).
2. Convert to GGUF with current llama.cpp (Qwen path is mature — no Bolt
   per-layer-embedding trap; that fix was dropped), then quantize
   Q4_K_M / Q5_K_M / Q8_0.
3. Smoke-test Q4_K_M in llama-cli (identity, arithmetic, tool call,
   missing-context), quote outputs verbatim. Upload only if coherent —
   uploaded is not working.
4. Publish adapter + merged weights + GGUFs together as **ASH PRIME 1.1**:
   GGUF names `ash-prime-1.1-Q4_K_M.gguf` style; READMEs state eval scores
   (legacy /56 and /120), corpus size, licence (Apache 2.0 throughout);
   Ollama/llama.cpp instructions included. Honesty is the brand.
5. Verify every uploaded file's size on HF; keep current ASH PRIME live
   until 1.1 passes all gates.

## Risks and order of work

- Kaggle session/quota limits over a multi-session run → checkpoint-push
  every 250 steps, auto-resume on Run All.
- Template-generated repetition → validation loss + eval gates catch
  engraving; slice expansion beats blind scale if a category still fails.
- Voice dilution → every slice written in Ash Prime register.
- Replay licence → licence-clean open/hand-written data only;
  teacher-generated data carries terms.
- New-architecture tooling lag (qwen3_5) → pin recent transformers/peft;
  notebook asserts language-model module names before training.
- GGUF conversion → quoted smoke test mandatory before publish.

Order: dataset and eval are built and synced; training starts only on
Ganiyu's go. Then train (2 epochs, lr 1e-4, 10,000 steps) → eval gates at
5,000/7,500/10,000 → ship gate 50+/56, zero fabrication/tool fails →
merge, GGUF, quoted smoke, publish as ASH PRIME 1.1.
