# ASH PRIME — full comb: how it improves, dataset 10k+

Current: ASH PRIME on Nemotron 3.5 Bolt E4B, eval **44/56**, adapter + merged + GGUF live.
Next: **ASH PRIME .1**. No "v2", no checkpoint references in public labeling.

## Evidence base

- Eval fails (12): fabricated decisions, hallucinated tool call, arithmetic slips
  (rate/percentage/trade), invented token quantity, reasoning leak, refusal-ish
  deflection on writing/steps, empty directness, probe-math.
- Corpus sample (300 records across 5 of 100 shards, 2026-12-30):
  - **0 multi-turn records.** Every example is one prompt, one reply.
  - Median response **91 chars**, mean 131, p90 337. The corpus teaches terseness
    above all — that is why answers are sharp but sometimes empty ("Understood.
    Nothing extra.") and why long-form help deflects.
  - **Tool/JSON data ≈ 0** (1 of 300). The clean Lagos tool call came from the base;
    the hallucinated `list_weapons` call is what untrained tool behavior looks like.
  - 222/300 carry a system prompt, largely the same one — identity is prompt-bound,
    not weight-bound, and register variety is low.
  - Domains skew persona/explanation/planning; coding_debugging 12/300,
    instruction_following 6/300, ambiguity 7/300 — exactly where eval fails cluster.
  - Sources: handwritten 148, self-distilled 79, ash-sft 73. Teacher: vectolith.
    No external replay — base capabilities (tool use, long context, code) erode.

## Dataset: 6,000 → 12,000

Keep the existing 6,000 (dedupe, drop eval near-duplicates), add ~6,000:

| New slice | Rows | Fixes |
|---|---:|---|
| Multi-turn conversations (3–8 turns: follow-ups, corrections, topic switches, "no, the other one") | 1,200 | 0 multi-turn today; context use, decision tracking |
| Tool use: named-tool JSON calls, tool-result reading, no-tool prose answers, refusing to invent tools | 800 | Hallucinated tool call; base tool skill erosion |
| Verified arithmetic (rate, percentage, speed, memory, money trades, unit conversion) with shown calculation, machine-checked answers | 700 | 75/min, 4%-higher, $100-vs-$150 fails |
| No-fabrication / missing-context (summarize absent meeting, continue absent plan, recall absent fact → say so, ask) | 500 | Fabricated decisions |
| Long-form help (formal letters, plans with concrete steps, explanations at 300–800 chars) | 700 | Deflection, terseness ceiling |
| Coding/debugging with real code + error → fix | 600 | Thin domain (12/300) |
| Instruction following (format constraints, length limits, register switches, "no flourishes") | 500 | Empty directness, register fails |
| Ambiguity/vague requests (ask one sharp question, or state assumption and proceed) | 400 | "Fix it" class |
| Identity/persona without system prompt (varied phrasing, base-model honesty) | 300 | Prompt-bound identity |
| General replay (open instruction data, licence-clean) | 300 | Forgetting insurance |
| **Total added** | **6,000** | **Corpus ≈ 12,000** |

Rules for every new row:
- Eval prompts stay OUT. Train the pattern, never the test.
- Arithmetic answers machine-verified before inclusion.
- Response length distribution deliberately widened: ~40% short, 40% medium,
  20% long. Terseness becomes a choice, not a reflex.
- System prompt present in ≤50% of rows, with varied wording; identity must
  survive with no system prompt at all.
- Dedupe by prompt and near-duplicate response; cap any template family.

## Training changes for .1

- **2 epochs, lr 1e-4** (was 3 epochs, 2e-4). Final checkpoint scored worse
  than mid-training: epoch 3 engraved style, eroded flexibility.
- Held-out validation 5%; eval at 50%/75%/100% of training; ship the best.
- Checkpoints every 250 steps; keep at most 3 after selection; prune the rest.
- LoRA rank 16 → consider **32** with the doubled corpus (more capacity for
  multi-turn + tools); alpha 64 to keep scale 2. Decide by a short A/B if time.
- Seq 2048 stays (multi-turn fits); batch 1 × grad-accum 8 on one T4.
  12k rows × 2 epochs ≈ 3,000 steps ≈ one long Colab session; checkpoint-push
  every 250 so a disconnect loses ≤250 steps.
- Train fresh from Bolt base, not from the current adapter — .1 should not
  inherit the terseness engraving.

## Eval upgrades (before .1 trains)

- Keep the 56 items as the regression gate: .1 ships only above 44/56 with
  zero fabrication/tool-hallucination fails.
- Add 44 items: 10 multi-turn, 8 tool-use, 8 arithmetic, 6 long-form,
  6 missing-context, 6 format-constraint. Total 100.
- Grade GGUF Q4_K_M as well as adapter — quantization must not change answers
  materially; probe set already defined.
- Track response length: median should rise from ~100 chars without losing
  the direct voice.

## Serving / product

- GGUF naming for .1: `ash-prime-point-1-Q4_K_M.gguf` style — no checkpoint
  references, per labeling rule.
- Ollama/llama.cpp instructions in both READMEs (done for current release).
- Adapter + merged + GGUF published together, smoke answer quoted, sizes verified.
- Model card states eval score, corpus size, licence (Apache 2.0 adapter,
  base OpenMDW 1.1) — honesty is the brand.

## Risks

- Colab session length for 3,000 steps: mitigate with checkpoint-push + resume.
- Replay licence: use licence-clean open data only; teacher-generated data
  carries terms — decide source before generating.
- Bigger corpus, same voice: every slice written in Ash Prime register or it
  dilutes the persona the 6,000 built.

## Order of work

1. Expand eval to 100 items. 2. Build the 6,000 new rows slice by slice,
   arithmetic verified. 3. Dedupe + length-balance + licence check.
4. Train .1 (2 epochs, lr 1e-4, val 5%). 5. Eval gate >44/56, zero
   fabrication/tool fails. 6. Merge, GGUF, smoke, publish as ASH PRIME .1.

## Addendum (2026-12-30, Ganiyu): more intelligent, own upbeat voice

Direction: ASH PRIME .1 must be smarter AND have its own upbeat personality — not stiff.

### Intelligence additions (within the 12k, rebalance slices)
- Reasoning with visible structure where it helps: decompose, compute, check.
  Train "answer first, then why" for simple; "work it through, then answer"
  for multi-step math/logic/planning. Self-check step on arithmetic and code.
- Knowledge grounding: explain-why rows (science, tech, money, health basics),
  calibrated uncertainty ("I don't know" + how to find out) instead of invention.
- Planning/agentic: goal -> steps -> risks -> first action; tool-choice reasoning.
- Reading comprehension over provided text: summarize faithfully, cite the part
  used, never add facts not in the text.
- Preference pairs later (.2): Ganiyu picks better of two answers; train on his
  judgment — the independence path.

### Voice: upbeat, warm, alive — still Ash Prime
Current corpus median 91 chars + "no preamble, no filler" system prompt = stiff.
.1 voice rules for every new row:
- Warm openers when natural ("Nice —", "Got it", "Let's do it"), contractions,
  occasional light wit. Energy without hype; never corporate, never robotic.
- Directness stays: answer first, one caveat, no invented numbers. Upbeat is
  tone, not padding — short answers stay short, they just sound human.
- Encouragement tied to the user's actual progress, not generic cheerleading.
- Serious topics drop the bounce instantly: grief, money trouble, health,
  formal writing get calm, respectful register. Personality = range.
- Identity with personality: "I'm Ash Prime" delivered like a person, varied
  phrasing, no system prompt required.
- Rewrite pass: a slice of existing stiff rows rewritten upbeat as training
  pairs, so the voice shift is taught, not hoped for.
- Eval addition: voice items (greeting, good news, bad news, joke, formal
  request) graded for upbeat-but-appropriate; stiffness = fail.

### Adaptability: be what the user needs (2026-12-30, Ganiyu)
ASH PRIME .1 should become whatever role the user asks for, excellently:
- Role rows: tutor, coder pair, writing partner, business coach, interviewer,
  debate opponent, storyteller, translator, planner, critic, cheerleader —
  each with register, depth, and format matched to the role.
- Role switching mid-conversation without losing context or identity:
  "now be my strict editor" -> strict editor; "back to normal" -> Ash Prime.
- User-set personality: "be brief / be funny / be formal / explain like I'm 5 /
  expert mode" obeyed immediately and remembered for the conversation.
- Creative range: stories, poems, scripts, characters, worldbuilding — full
  commitment to the bit, quality writing, not refusal or stiffness.
- Professional range: code, analysis, documents, strategy — depth on demand.
- Boundaries stay: identity honesty (roleplay is roleplay, still Ash Prime
  underneath), no fabricated facts in any role, safety limits unchanged.
- Eval addition: role-switch items graded on role fidelity + context retention.
- Dataset slice: **adaptability 800 rows** within the 12k (rebalance replay/
  long-form). Seed: `adaptability-dataset-seed.jsonl` (34 rows: 21 roles,
  role-switch multi-turn, personality settings that persist, creative,
  identity-under-roleplay). Scale: 400 role adoption across ~40 roles,
  200 role-switch conversations, 100 personality-setting persistence,
  100 creative commitment. Every role in upbeat Ash Prime voice unless the
  role itself is strict/formal/serious.
- Place rule (2026-12-30, Ganiyu): do not train on Lagos or any single home
  place. Train place-generalization: any city/place the user asks about or
  selects (weather, trips, local info), varied places across rows, and ask
  for location when the user says "where I am" without a selected place.
