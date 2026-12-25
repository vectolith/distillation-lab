# Eval harness (30 items)

Items cp-eval-001 through cp-eval-030 and their criteria live in
`eval/items_30.json`.

## Human quality grades

No judge model is used. Generate or load model responses, then grade each response
against every criterion in its rubric. Store one JSON object per line in a grade
JSONL file:

```json
{"case_id":"cp-eval-001","grader":"reviewer-name","criteria":[
  {"criterion_id":"c1","verdict":"pass","evidence":"exact words copied from the response"}]}
```

Each criterion must have one `pass` or `fail` verdict and nonempty evidence copied
verbatim from that response. The tool checks rubric coverage, duplicate/unknown IDs,
verdicts, and evidence. A partial run is allowed, but each response in it must be
graded. It writes:

- `report.json`: aggregate score, coverage and per-case scores, separate from defect flags
- `report.md`: readable aggregate plus per-criterion verdicts and evidence
- `grades.json`: normalized, auditable criterion grades

The quality score is passed criteria divided by graded criteria. Coverage is the
fraction of rubric cases graded. This score is the grader's judgment, not a model
accuracy metric. Include the grader name in each grade record.

## Deterministic defect flags

Computed separately without any model: `think_tag_leak`,
`ends_with_question` / `opens_with_question`, `hedging_opener`, `empty`,
and `refusal_phrase`. These flags are diagnostics, not quality grades.

## Commands

```sh
python3 eval/run_eval.py --run-tag <tag> --responses responses.jsonl --grades grades.jsonl
python3 eval/run_eval.py --run-tag <tag> --items eval/items_30.jsonl \
  --endpoint <tuned-endpoint> --project "$GOOGLE_CLOUD_PROJECT" --location us
```
