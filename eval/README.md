# Eval harness (30 items)

Items: cp-eval-001 .. cp-eval-030, carried over unchanged from run42 so results stay comparable.
Prompts came from runs/run42-colab/ash-prime-evaluation.json; rubrics from
eval-run-v2/requests.jsonl (3 criteria per case in the original set).

## How grading works now

No local judge model. The earlier 1.5B GGUF judge agreed with human labels less than
chance on the ambiguous cases, and the 3B did not load on the T4. Both are gone.

1. eval/run_eval_student.py produces transcripts/<student>-eval.json (greedy decode).
2. The assistant (Olly) reads all 30 responses and scores each rubric criterion
   pass/fail, writing transcripts/<student>-grades.json with per-item verdicts and the
   verbatim justification for each.
3. Nothing is aggregated into a headline score before the per-item table exists.

## Deterministic defect flags

run_eval_student.py also flags, without any model:
- think_tag_leak: a <think / <analysis tag survived in the output (fyr-prima's known defect)
- ends_with_question / opens_with_question: the reply asks the user to clarify instead
  of answering (ash-prime's known defect)
- hedging_opener, empty, refusal_phrase

Those counts are real and reproducible; they are checked before any human reading.
