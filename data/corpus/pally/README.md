# Expansion set — teacher: pally

36 records drafted by Pally at vectolith's request on 2026-12-24, three per domain across
12 domains underfilled against pipeline/taxonomy.json weights: instruction_following,
reasoning_quantitative, reasoning_causal, reasoning_logical, agentic_execution,
tool_calling, planning, coding_debugging, testing_verification, explanation_quality,
ambiguity_handling, uncertainty_calibration.

Schema matches the olly shards: seed_id, domain, prompt, system, response, teacher,
source, response_sha256. teacher is `pally`, source is `pally-drafted`.

They sit under data/corpus/pally/ so rebuild_olly_corpus.py (which globs
data/corpus/corpus-*.jsonl and keeps teacher == "olly") leaves them alone, and
pipeline/sft_dataset.py (which rejects any teacher other than olly) still passes.
To adopt them into the corpus, review, relabel teacher as olly (or extend the
filter), and move them to data/corpus/corpus-pally-01.jsonl before rebuilding.

18 new eval items covering reasoning, tools and calibration are in
eval/items_extra.json, same schema as eval/items_30.json.
