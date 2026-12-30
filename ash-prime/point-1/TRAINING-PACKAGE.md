# ASH PRIME .1 — training package

Exact spec for the .1 run. Labeling: **ASH PRIME .1** (never "v2"); no
checkpoint references in any public labeling, README, or filename.

## Corpus

| Part | Rows |
|---|---:|
| Existing Ash Prime corpus (distillation-lab) | 6,000 |
| New .1 dataset (`dataset-point-1-new.jsonl`) | 34,000 |
| **Total corpus** | **40,000** |

- Dedupe before training: within the 40,000, against the eval-100 prompts
  (`eval-100.json`), and drop eval near-duplicates. Eval prompts never train.
- Place rule: no Lagos/home-place-specific rows; any place the user asks
  about or selects, varied places, ask when location is unknown.
- Format: chat template of the Bolt base; loss on assistant tokens only;
  multi-turn rows keep full turn structure. No system prompt required for
  identity rows.
- Max sequence length **2048**; report (do not silently keep) any row
  truncated at 2048 — expected near zero; long-form rows fit.
- Shuffle with a fixed seed; record the seed and data order so resume is exact.

### Validation split — arithmetic that must stay honest

5% held-out validation = 2,000 rows. If those 2,000 come out of the 40,000,
training rows are 38,000 and the run is 38,000 × 2 ÷ 8 = **9,500 steps**, not
10,000. To hit Ganiyu's **10,000 steps** exactly with a real held-out set:
hold out 2,000 validation rows **and** top training back up to 40,000 rows
(2,000 fresh rows, same slice balance) — 42,000-row pool, 40,000 train,
2,000 validation. Do not train on the validation rows and call it held out.

## Model and LoRA

- Base: `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`, fresh — not from the
  current adapter, so .1 does not inherit the terseness engraving.
- **LoRA rank 32, alpha 64** (scale alpha/r = 2, same as current release).
  Rationale: corpus grows 6,000 → 40,000 and adds multi-turn, tool-use,
  adaptability, and voice behavior the rank-16 adapter never had to hold;
  rank 32 doubles adapter capacity (~280 MB) for that. Overfit risk is
  controlled by lr 1e-4, 2 epochs, and the validation/eval gates — the
  current release's failure was epochs/LR, not rank. Rank 16 remains the
  fallback only if validation loss clearly worsens vs a short pilot.
- Dropout 0.05. Targets: language-model projections only
  (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
  Vision/audio towers frozen.
- QLoRA 4-bit nf4, double quantization; fp16 compute on T4 (as prior run);
  gradient checkpointing `use_reentrant=False`, `enable_input_require_grads`.

## Optimization

| Setting | Value |
|---|---|
| Epochs | 2 |
| Learning rate | **1e-4**, cosine decay to 10% of peak |
| Warmup | 3% (300 steps) |
| Batch | 1 × gradient accumulation 8 = 8 examples/step |
| Steps | 40,000 × 2 ÷ 8 = **10,000 optimizer steps** |
| Sequence length | 2048 |
| Weight decay | 0 |
| Validation | 2,000 held-out rows; loss logged every 250 steps |

Prior run was 3 epochs at lr 2e-4 and the final checkpoint scored worse
(42/56) than mid-training (44/56): epoch 3 engraved style and eroded
flexibility. .1 fixes that with 2 epochs, half the LR, and gates below.

## Checkpointing and resume

- Push adapter checkpoint to HF **every 250 steps** (40 pushes) under an
  internal training path; public labeling never references checkpoints.
- Each push: adapter weights + config + `state.json` (step, seed, data-order
  offset, LR-schedule position). No optimizer state (too large); resume
  reconstructs schedule from step count.
- Resume procedure: load newest pushed adapter, set `--start-step` to its
  step, keep total steps at 10,000 so cosine LR and data order continue
  exactly (the patched resume script from the prior run does this; the
  original `--resume` restarted step counting and LR — do not use it).
- A disconnect loses at most 250 steps (~8 minutes).
- After selection, keep at most 3 checkpoints; prune the rest (prior run
  left 89 folders; do not repeat that).

## Colab T4 session plan

Prior run: 2,250 steps took roughly **1h15m** of training (~30 steps/min).
At that rate 10,000 steps ≈ **5h33m** of pure training. .1 rows are longer
(multi-turn, long-form; median assistant length up from 91 to ~240 chars),
so plan **5.5–7 hours** wall-clock including setup, pushes, and evals.

- One T4 (15.6 GB) is enough: QLoRA nf4 + seq 2048 + batch 1 fit, as proven.
- Expect 2–3 Colab sessions; checkpoint-push/resume makes that safe.
- Keep the runtime alive, dismiss idle dialogs, reconnect and resume from
  the newest HF checkpoint on any disconnect — standing orders from the
  prior run. Pause only for: no free GPU after retries, a Google
  verification code, HF token failure, or a fix that changes the recipe.
- HF token from Colab Secrets (`HF_TOKEN`); never paste tokens in chat.
- Memory-only fixes are pre-authorized (gradient checkpointing, allocator
  settings); recipe changes (LR, epochs, rank, data) are not.

## Eval gates

Evaluate at **50% (step 5,000), 75% (7,500), and 100% (10,000)**:

- Full `eval-100.json`: legacy 56 (30 rubric + 18 extra + 8 probes) plus
  44 new .1 items (10 multi-turn, 8 tool-use, 8 arithmetic, 6 long-form,
  6 missing-context, 6 voice/role-switch). Greedy decoding, same harness
  as the prior eval; multi-turn items replay their message history.
- **Ship criteria:** beat **44/56** on the legacy items, **zero**
  fabrication or tool-hallucination fails, and report the score on all 100.
  Ship the best gate, not automatically the last — if step 7,500 beats
  10,000, 7,500 is .1.
- Track median response length and voice items: upbeat and warm, serious
  topics calm, stiffness is a fail.
- Grade the Q4_K_M GGUF on the probe subset too; quantization must not
  materially change answers.

## Merge, GGUF, publish

1. Merge the selected adapter into the Bolt base (streaming merge, scale 2;
   assert every LoRA module maps, report module count and delta norm).
2. Convert to GGUF **bf16 intermediate** (as ggml-org does for this base),
   then quantize Q4_K_M / Q5_K_M / Q8_0.
   - Known trap from the current release: conversion OOMed on the 5.6 GB
     per-layer embedding tensor and a chunked-writer patch produced GGUFs
     that generate repeated `<unused32>` — including for the unmerged base.
     Do not reuse that patch. Use swap/larger-RAM handling, verify against
     the official ggml-org Bolt GGUF metadata, and smoke-test before upload.
3. Smoke test Q4_K_M in llama-cli: identity, arithmetic, tool call,
   missing-context — quote outputs verbatim. Upload only if coherent.
4. Publish adapter + merged weights + GGUFs together as **ASH PRIME .1**:
   GGUF names `ash-prime-point-1-Q4_K_M.gguf` style; READMEs updated with
   eval score (legacy /56 and /100), corpus size, licence (Apache 2.0
   adapter; base OpenMDW 1.1). No checkpoint references anywhere public.
5. Verify every uploaded file's size on HF after upload; keep the current
   ASH PRIME release live until .1 passes all gates.

## Risks

- Colab session limits over a 5.5–7h run: checkpoint-push every 250 steps.
- Template-generated data repetition: validation loss + eval gates catch
  engraving; slice expansion beats blind scale if a category still fails.
- GGUF conversion bug recurring: bf16 route + official-metadata diff +
  quoted smoke test are mandatory, not optional.
