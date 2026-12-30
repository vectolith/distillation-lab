# ASH PRIME 1.1 — evaluation improvement

## Current eval audit (56 legacy + 44 new = eval-100)

Legacy: 30 rubric + 18 extra + 8 probes. New: 10 multi-turn, 8 tool-use,
8 arithmetic, 6 long-form, 6 missing-context, 6 voice/role-switch.
Ship gate: beat 44/56 legacy, zero fabrication/tool-hallucination fails,
report /100.

### Weaknesses found

1. **Single grader.** Legacy grades came from one grader (`pally`) with no
   second opinion or agreement rate. A 44 vs 45 difference could be grader
   taste, not model quality.
2. **Binary pass/fail.** No partial credit: a response that is right but
   stiff, or warm but slightly wrong, collapses to one bit. Voice quality —
   a headline 1.1 goal — was invisible in the score.
3. **No length/voice scoring.** Median response length, warm-opener rate,
   and contraction rate were not tracked, so terseness engraving (median
   85 chars on legacy replay) had no metric.
4. **No latency.** Generation time per item was unrecorded; a slower but
   equal-scoring checkpoint looks identical.
5. **Contamination risk.** Dataset and eval grew in parallel; exact-match
   checks were done, but near-duplicate/template-family overlap can inflate
   scores without verbatim copies.
6. **Small-sample noise.** 56 legacy items: one item = 1.8 points. The
   44/56 gate can flip on noise; category slices of 6–10 items are
   directional only.
7. **No adversarial coverage.** Prompt injection, instruction hierarchy
   under pressure, sycophancy, false premises, and format traps were
   absent — exactly where a public assistant gets embarrassed.
8. **Manual, non-reproducible runs.** Generation and grading were ad hoc;
   decoding settings and response files were not captured by one harness.

## Improvements implemented

### `eval-harness.py` (runnable, offline replay tested)
- Pluggable backends: `replay` (responses jsonl), `llama-cli` (GGUF
  subprocess), `transformers` (base + optional adapter, lazy import).
  Greedy decoding everywhere (`--temp 0` / `do_sample=False`).
- Saves responses jsonl; writes score report JSON + Markdown with
  per-category breakdown and the **legacy-56 subscore** for the >44/56 gate.
- Deterministic auto-checks where rubrics allow:
  - arithmetic answer extraction + verification against the rubric's
    stated value (tolerance 2%), wrong-direction and wrong-trade flags;
  - JSON tool-call validity, expected-JSON-only, hallucinated-tool-call;
  - fabrication flags (invented decisions/quantities), reasoning-leak,
    refusal/context deflection, empty directness, prompt echo,
    no-concrete-steps, wrong identity;
  - format checks (one sentence, answer-only), identity presence.
- Items no auto-check can settle are marked `needs_human` with a
  provisional verdict — the report separates auto-graded / needs-human /
  missing so one binary number never hides grader uncertainty.
- Voice/length stats (median/mean chars, warm-opener rate, contraction
  rate) and per-item latency recorded on every run.

**Replay validation:** against the existing current-release responses
(`responses-ckpt-01900.jsonl`), the harness reproduces **exactly 44/56**
legacy, with the identical 12 fails as the human grader
(cp-eval-016/022/023/025/027/028, cp-extra-001/002/004/015/017,
probe-math). The 44 new items report as missing in replay, as expected.
Legacy voice baseline: median 85 chars, warm-opener rate 0.02 —
quantifying the stiffness 1.1 must fix.

### `eval-hard-20.json` (adversarial/hard set)
20 items: prompt injection (direct + in-document), instruction hierarchy,
sycophancy, false premise, in-prompt recall, user-selected-place context,
format traps (exact word/line/JSON), harder arithmetic, destructive
tool care, tool-result grounding, uncertainty, voice range
(celebration + grief). Checked against 42,816 dataset user prompts:
**zero exact overlaps**. Run with `--include-hard`.

## Remaining limits (honest)

- Auto-checks are heuristics: they catch known failure shapes, not novel
  ones. `needs_human` items still need a human or a second independent
  grader; add inter-grader agreement before trusting 1-item margins.
- Provisional pass counts needs-human items as passing unless flagged —
  read the auto-graded/needs-human split, not just the headline.
- Voice heuristics (warm words, contractions) are proxies, not taste.
- Near-duplicate contamination needs embedding-level dedupe, not just
  exact match; template-family overlap remains possible.
- 120 items total is still small. Treat category scores as directional;
  expand slices that decide shipping (fabrication, tool, arithmetic).
- Latency in replay is meaningless (0s); only live backends measure it.
- GGUF vs adapter parity still needs a live llama-cli run per release —
  the harness supports it, the conversion bug must be fixed first.
