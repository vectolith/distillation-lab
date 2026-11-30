# distillation-lab

Shared pipeline for the ASH PRIME / FYR PRIMA line: teacher panel, corpus generation,
QLoRA training, eval harness. No weights live here - see the per-model repos.

- Weights + model cards: [ash-prime](https://github.com/vectolith/ash-prime), [fyr-prima](https://github.com/vectolith/fyr-prima)
- Kaggle adapters: [ash-prime](https://www.kaggle.com/datasets/vectolith/ash-prime-adapter-v2), [fyr-prima](https://www.kaggle.com/datasets/vectolith/fyr-prima-adapter-v2)
- Corpus checkpoints: [ash-prime-corpus-v2](https://www.kaggle.com/datasets/vectolith/ash-prime-corpus-v2)

## Run v2 (this pipeline, not yet executed)

The closed run42 experiment (324 records, 5 small teachers, Colab T4) is archived under
runs/run42-colab/ for comparison only. Run v2 is one teacher, many more records, more
tokens per response.

| Piece | Choice |
|---|---|
| Hardware | Kaggle free tier: 2x Tesla T4 (16 GB each), 30 GPU h/week, 12 h max session, no card |
| Teacher, first choice | cpatonn/Qwen3-30B-A3B-Instruct-2507-AWQ, TP=2, 18.09 GB of weights measured from the HF index |
| Teacher, fallback | Qwen/Qwen3-14B-AWQ (9.98 GB), then Qwen/Qwen3-4B-Instruct-2507 (8.04 GB bf16) |
| Corpus | 1350 prompts from pipeline/seeds.jsonl, coverage across 24 domains, 200-350 token answers |
| Students | Qwen/Qwen3-4B-Instruct-2507 (ash-prime), Qwen/Qwen3-1.7B (fyr-prima), QLoRA, 2 epochs |
| Eval | the same 30 items as run42, graded by reading responses; deterministic defect flags first |

Why not gpt-oss-20b: its MXFP4 path needs attention backends (FlashAttention 3 / Triton)
that do not run on Turing T4 - people hit exactly this and got a hard failure
(https://discuss.vllm.ai/t/build-issues-when-serving-gpt-oss-20b-on-tesla-t4-gpus-with-vllm/1673).
Qwen3-30B-A3B AWQ is a plain W4A16 GEMM and fits 2x T4 with room for KV cache.

The teacher is not assumed: run_session.py probes the candidates in order, serves each one,
and measures completion tokens/sec under 20 concurrent requests. The first candidate that
serves and produces output wins, and its measured tok/s goes into teacher-probe.json.

## Layout

    pipeline/taxonomy.json         24 domains, subtopics, weights
    pipeline/build_seeds.py        seed bank = real run42 prompts + deterministic composition
    pipeline/seeds.jsonl           1350 prompts (+ sha256 manifest)
    pipeline/generate_corpus_vllm.py   batched generation, dedupe, checkpoint every N records
    pipeline/train_student.py      QLoRA, assistant-token loss only, crash-safe checkpoints
    pipeline/run_session.py        probe -> generate -> train -> eval -> pack
    pipeline/publish_kaggle.py     create/version Kaggle datasets
    eval/items_30.json             the 30 eval items + rubrics
    eval/run_eval_student.py       transcripts + deterministic defect flags
    notebooks/kaggle_real_run.ipynb  the notebook to run on Kaggle
    notebooks/kernel-metadata.json   for kaggle kernels push
    docs/RUNBOOK.md                exact click path and API commands

## Quick check on the box (no GPU needed)

    python pipeline/build_seeds.py            # rebuild the seed bank, prints per-domain counts
    python pipeline/generate_corpus_vllm.py --dry-run --out-dir /tmp/c --target 20

## Notes

- Hugging Face is the better long-term host for adapter weights (versioned, LFS, download
  counts). GitHub Releases handles a few hundred MB fine for now; the LoRA deltas here are
  tens of MB each.
    - Nothing in this repo contains a token, a key or a secret. The notebook clones it publicly.

    ## Plan B: single T4 (Colab free)

    Kaggle's 2x T4 is the primary target. If the free GPU queue stalls there, the same
    pipeline runs on one 16 GB T4 with a smaller teacher panel:

        python scripts/generate_colab_notebook.py    # writes colab/single_t4_colab.ipynb
        python pipeline/run_session.py --single-gpu --work /content/work

    --single-gpu filters the teacher candidates to tp=1 (Qwen3-14B-AWQ first, then
    Qwen3-4B-Instruct-2507), caps concurrent requests to 16 and lowers max-num-seqs so
    a single card can hold the KV cache. What you give up: the 30B-AWQ teacher never
    loads, generation is several times slower, and Colab free has no headless API, so
    the browser tab has to stay open (90 min idle disconnect, 12 h session cap). The
    corpus still checkpoints every 250 records, so a disconnect resumes instead of
    restarting.
