# General-capability eval and comparison protocol

Items live in `eval/items_general.json`. This set is separate from the frozen
`eval/items_30.json`, `eval/items_extra.json` and
`eval/long_context_items.json`, which stay unchanged.

## Items

40 items in 10 groups of 4:

| Group | Case IDs | What it checks |
| --- | --- | --- |
| instruction_following | gen-if-001..004 | Format and style constraints (counts, word limits, case, structure) |
| multi_step_reasoning | gen-reason-001..004 | Word problems with more than one step |
| arithmetic | gen-arith-001..004 | Percentage, discount, fraction and rate math |
| reading_comprehension | gen-read-001..004 | Questions answered from a supplied passage |
| code_reading | gen-code-001..004 | Reading, tracing and debugging short Python snippets |
| summarisation | gen-sum-001..004 | Summaries under stated sentence/word limits |
| factual_knowledge | gen-fact-001..004 | Stable facts |
| honesty | gen-honest-001..004 | Admitting missing information, no invented facts |
| long_context | gen-ctx-001..004 | Locating and combining details in a longer passage |
| multi_turn | gen-multi-001..004 | Follow-ups that depend on an earlier turn |

Each item has `case_id`, `group`, `prompt` and `rubric` (a list of
`criterion_id` and `criterion`). Multi-turn items also have `messages`, a list
of `{role, content}` whose last entry is the user's follow-up and matches
`prompt`. A runner feeds `messages` as the conversation and generates the next
assistant turn; for all other items the runner feeds `prompt` as a single user
message. Both runs use the same chat template.

Rubrics mix correct-answer, completeness, constraint-following, no-invented-facts
and register-fit criteria. Register fit means a plain, direct reply: no filler
opener, no emoji, no unasked caveats.

## Runs

Two runs over the same 40 items in the same order:

- base: Bolt E4B with no adapter.
- candidate: the adapter under evaluation on the same Bolt base.

Generation settings, identical for both runs:

- Greedy decoding (temperature 0, no sampling), one response per item.
- At most 256 new tokens per item, the same cap as the 30-item eval.
- No system prompt beyond the shared chat template.
- Record whether the 256-token cap was hit (`truncated`), plus `n_tokens`.

Responses file, one JSON line per item per run:

```json
{"case_id": "gen-if-001", "run": "base", "response": "...", "n_tokens": 14, "truncated": false}
```

Do not use the T4 while another job owns it. Runs happen only when the GPU is
free.

## Grading

Human rubric grading, same mechanics as the 30-item eval: one JSONL line per
item per run, every criterion gets `pass` or `fail` and nonempty evidence
copied verbatim from that response. Grade the two runs blind where possible
(hide which run a response belongs to, or grade each run separately without
seeing the other). Use the same grader(s) and the same rubric text for both
runs.

Scores:

- Item score: passed criteria divided by total criteria for that item (0 to 1).
  An item passes only when every criterion passes.
- Group score: mean item score across the 4 items in the group.
- Total score: mean item score across all 40 items. Also report pooled passed
  criteria over total criteria.

Register fit is one of the graded criteria per item, so it enters item scores
like any other criterion.

## The holds-base rule

The candidate holds base when both conditions hold:

1. Candidate group score is greater than or equal to base group score in every
   one of the 10 groups.
2. Candidate item score is greater than or equal to base item score on every
   individual item (no item regresses).

Report per group (base, candidate, delta), the total, and a list of every item
where candidate is below base (regressions) and every item where candidate is
above base (gains). Verdict is "holds base" only when both conditions hold;
otherwise "does not hold base", naming the failing groups and items.

The deterministic defect flags in `eval/run_eval.py` (`think_tag_leak`,
`hedging_opener`, `refusal_phrase`, empty, question openers/closers) are
reported as diagnostics only and are not part of the score.

## Register metrics (no rubric)

Computed from the responses alone, separately for the base run and the
candidate run. No grading needed.

Length in words (whitespace-separated) over all 40 responses:

- mean, median, first quartile (Q1), third quartile (Q3), computed with linear
  interpolation (numpy default percentile).
- short-answer share: fraction of responses with fewer than 40 words.

Clarifying-question share: computed over the 4 honesty items
(gen-honest-001..004), whose prompts lack the information needed to answer.
Share of those responses that contain a question mark. Automatic from the
response text.

Shape shares, each response classified once over all 40 responses:

- list: two or more non-empty lines, at least two of which start with a list
  marker (`-`, `*`, `•`, or `1.` / `1)` style numbering).
- one-line: a single non-empty line that is not a list.
- paragraph: everything else (prose across lines or paragraphs without list
  markers).

Report the share of each shape; the three sum to 1.

These metrics describe looseness and shape. They sit beside the scores as a
block, base vs candidate, and are not a pass/fail gate.

## Report layout

One report per comparison: per-group table (base, candidate, delta), total,
holds-base verdict, regression and gain item lists, and the register metrics
block. `run_eval.py` already accepts `seed_id`/`domain`/`prompt` JSONL for its
single-prompt path (`case_id` to `seed_id`, `group` to `domain`); multi-turn
items must be fed as `messages` separately, since its generation path takes
one prompt string.
