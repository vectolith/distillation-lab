# Eval harness (30 items)

Items: cp-eval-001 .. cp-eval-030, unchanged so results stay comparable across
versions. Rubrics live in eval/items_30.json.

## How grading works

No judge model. Deterministic checks first, human rubric second.

1. Generate responses from the tuned endpoint (eval/run_eval.py --items ... --endpoint ...),
   or pass an existing jsonl with --responses.
2. The script writes a per-domain table of deterministic defect flags.
3. All 30 responses are then graded against the rubric by hand, per item, writing
   per-item verdicts with the verbatim justification for each.
4. Nothing is aggregated into a headline score before the per-item table exists.

## Deterministic defect flags

Computed without any model:
- think_tag_leak: a thinking tag survived in the output
- ends_with_question / opens_with_question: the reply asks the user to clarify
  instead of answering
- hedging_opener, empty, refusal_phrase

Those counts are reproducible and are checked before any human reading.

## Commands

    python3 eval/run_eval.py --run-tag <tag> --responses responses.jsonl
    python3 eval/run_eval.py --run-tag <tag> --items eval/items_30.jsonl \
        --endpoint <tuned-endpoint> --project "$GOOGLE_CLOUD_PROJECT" --location us
