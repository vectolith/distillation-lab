# distillation-lab

Shared pipeline for the ASH PRIME / FYR PRIMA line: teacher panel, corpus generation,
QLoRA training, eval harness. No weights live here - see the per-model repos.

- Weights + cards: [ash-prime](https://github.com/vectolith/ash-prime/releases), [fyr-prima](https://github.com/vectolith/fyr-prima/releases)
- Adapter archive (private, only copy): [ash-prime-fyr-prima-artifacts](https://github.com/vectolith/ash-prime-fyr-prima-artifacts/releases/tag/adapters-v1) - single-file zips, digests in docs/adapters.md
- Tools: tools/save_adapters.sh (archive + release asset + git pointer), tools/session_guard.sh (one session at a time) - see docs/adapters.md

## Releases

| Model | Tag | Base | Corpus | Notes |
|---|---|---|---|---|
| ASH PRIME | beta 1.0.0 | Qwen3-4B-Instruct-2507 | 324 records | 82 steps, train_loss 0.8967, fresh run not superseded by 2.0.0 |
| ASH PRIME | beta 2.0.0 | Qwen3-4B-Instruct-2507 | 1350 records | 322 steps, train_loss 0.8687 |
| FYR PRIMA | beta 1.0.0 | run42 adapter | 210 records | first FYR release |
| FYR PRIMA | beta 2.0.0 | Qwen3 | 1350 records | 392 tensors, 196 A/B pairs over 28 layers |
| ASH PRIME | beta 3.0.0 | gemini-2.5-flash | 1500 records | Vertex supervised tuning, adapter size 4, dataset built and validated, not submitted yet |

None of the 2.0.0 tags are renames of a 1.0.0 run. The beta 1.0.0 weights are a separate
run with a separate digest.

## Corpus (the beta 3.0.0 target)

1500 records in data/corpus/, 24 domains, every domain between 49 and 84 records.
One teacher: olly, hand-authored, no distillation from another model. Stratified 10%
holdout at seed 11 with a floor of 2 validation examples per domain, so 1349 train /
151 val and every domain is scored. The per-domain table is generated, never typed:
python pipeline/vertex_dataset.py prints it and writes data/vertex/coverage.json.

The 1350 Qwen3-14B-Instruct-2507 records are archived at data/archive/qwen3-14b/ and are
not part of any dataset. data/corpus.jsonl is the older 1350-record 2.0.0 corpus, kept
because the 2.0.0 runs were trained on it.

## Where it actually runs

Current target: Vertex AI supervised tuning of gemini-2.5-flash, us multi-region, no
GPU of ours involved. Dataset build, submission and evaluation are in docs/vertex.md.

The Colab T4 student path below is retired for beta 3.0.0 and kept because the 2.0.0
4B adapters were trained that way. No Kaggle kernels: the 2x T4 path in the old docs
is gone, and nothing here needs a second card.

| Piece | Choice |
|---|---|
| Hardware | Colab free, one Tesla T4 16 GB, started from the phone |
| Teacher | Qwen/Qwen3-14B-Instruct-2507 @ 4-bit, 4096 context |
| Student 4B | Qwen/Qwen3-4B-Instruct-2507, QLoRA r16 alpha32 dropout 0.05, 4-bit nf4 double-quant, fp16 compute |
| Student 8B | Qwen/Qwen3-8B, same QLoRA profile, max_len decided by the VRAM probe |
| Eval | the same 30 run42 items, graded by reading responses against a fixed rubric |

max_len is not assumed. The probe in cell 6 tries candidates and keeps the first whose
5-step peak reserved stays under 0.92 of device memory; training refuses to start
without a passing probe.

## Layout

    pipeline/taxonomy.json          24 domains, subtopics, weights
    pipeline/build_seeds.py         seed bank = real run42 prompts + deterministic composition
    pipeline/seeds.jsonl            1350 prompts (+ sha256 manifest)
    pipeline/generate_corpus_vllm.py   batched generation, dedupe, checkpoint every N records
    pipeline/train_student.py       QLoRA, assistant-token loss only, crash-safe checkpoints
    pipeline/run_session.py         probe -> generate -> train -> eval -> pack
    data/corpus/                    2744 records, 48 shards (beta 3.0.0 corpus)
    data/corpus.jsonl               1350 records (2.0.0 corpus)
    eval/items_30.json              the 30 eval items + rubrics
    eval/run_eval_student.py        transcripts + deterministic defect flags
    colab/single_t4_train_8b.ipynb  the beta 3.0.0 notebook
    colab/single_t4_colab.ipynb     the 4B single-T4 notebook
    docs/beta-3.0.0-colab-runbook.md  exact cell order for the 8B run
    docs/RUNBOOK.md                 API commands and click path
    runs/run42-colab/               the archived closed run, comparison only

## Grading

No local judge model. eval/run_eval_student.py produces transcripts and deterministic
defect flags (think_tag_leak, ends_with_question, hedging_opener, empty, refusal_phrase);
those counts are reproducible and are checked before any reading. The 30 responses are
then graded against the rubric by hand, and nothing gets a version tag until the
per-item table exists.

## Quick check on the box (no GPU needed)

    python pipeline/build_seeds.py            # rebuild the seed bank, prints per-domain counts
    python pipeline/generate_corpus_vllm.py --dry-run --out-dir /tmp/c --target 20
    wc -l data/corpus/*.jsonl | tail -1      # must print 2744

## Notes

- Nothing in this repo contains a token, a key or a secret.
- LoRA deltas are tens of MB, so GitHub Releases is enough for now; Hugging Face is the
  better long-term host once download counts matter.
- Keep one GPU session alive at a time and kill background jobs when a run ends.
