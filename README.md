# distillation-lab

Corpus and tuning path for the ASH PRIME / FYR PRIMA line. No weights live here.

The teacher is olly, and olly only: every record in the corpus is hand-written.
The tuning targets are ASH PRIME and FYR PRIMA, each produced by a supervised
fine-tuning run over this corpus. Nothing is trained on a local GPU and no
third-party teacher contributes to the corpus.

## Corpus

Hand-written olly records under data/corpus/, 24 domains. pipeline/rebuild_olly_corpus.py
regenerates the shards and fails the build if any teacher other than olly shows up.

The split is materialized in the repo, not re-rolled at train time: 90/10
stratified by domain with a seeded per-domain shuffle (seed 11). data/corpus/manifest.json
carries the counts, the per-domain table and a sha256 per file.

## Tuning path

| Piece | Choice |
|---|---|
| Adapters | ASH PRIME (Vertex run), FYR PRIMA (free-tier run) |
| Base checkpoint | MODEL_ID, supplied at run time, never stored in this repo |
| Method | supervised fine-tuning on Vertex AI |
| Region | us (multi-region) |
| Adapter size | 4 |
| Data | data/vertex/train.jsonl + data/vertex/val.jsonl, one user/model turn pair per record |
| Epochs | provider default |

No examples are trimmed by the provider, and all 24 domains are present on both
sides of the split.

## Layout

    data/corpus/                    train shards
    data/holdout/holdout.jsonl      holdout records (90/10 stratified, seed 11)
    data/vertex/                    exported tuning files + manifest
    pipeline/rebuild_olly_corpus.py olly-only rebuild + stratified split + manifest
    pipeline/sft_dataset.py         corpus -> train.jsonl / val.jsonl, validates every record
    pipeline/vertex_sft.py          submits the tuning job, polls it, prints the endpoint
    pipeline/taxonomy.json          24 domains, subtopics, weights
    pipeline/build_seeds.py         seed bank = prompts + deterministic composition
    eval/items_30.json              the 30 eval items + rubrics
    eval/run_eval.py                transcripts + deterministic defect flags
    tools/run_vertex_sft.sh         one tuning session, start to finish
    docs/RUNBOOK.md                 exact commands and the click path

## Commands (no GPU needed)

    python3 pipeline/rebuild_olly_corpus.py --dry-run    # per-domain counts, writes nothing
    python3 pipeline/sft_dataset.py                      # writes data/vertex/
    ./tools/run_vertex_sft.sh dry-run                    # export + config, submits nothing
    ./tools/run_vertex_sft.sh                            # export, upload, submit, poll

## Grading

No local judge model. eval/run_eval.py produces transcripts and deterministic
defect flags (think_tag_leak, ends_with_question, hedging_opener, empty,
refusal_phrase); those counts are reproducible and are checked before any
reading. The 30 responses are then graded against the rubric by hand, and nothing
gets a version tag until the per-item table exists.

## Notes

- Nothing in this repo contains a token, a key or a secret.
- Tuned model artifacts stay in the Vertex project; this repo holds data and code.

## ASH PRIME v9

The v9 run turns the hand-written corpus into ASH PRIME adapters on two GPUs, four
bits, LoRA, three epochs. Nothing leaves the run except the adapter of a finished
epoch, and each epoch is pushed the moment it ends, so a killed session costs at
most the epoch in flight.

| Setting | Value |
|---|---|
| Quantization | 4-bit NF4, double quant, fp16 compute (no bf16 on this hardware) |
| LoRA r / alpha / dropout | 32 / 64 / 0.05, bias `none`, task `CAUSAL_LM` |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Max sequence length | 1024 (OOM fails loudly with per-GPU VRAM diagnostics; no fallback) |
| Per-device batch / grad accum | 1 / 8 |
| Effective batch | 16 across two cards |
| Epochs | 3, no wall-clock budget and no time-based early stop |
| Learning rate | 2e-4, cosine to a 1e-6 floor, warmup 0.03 |
| Optimizer | paged_adamw_8bit, weight decay 0.0, grad norm 1.0 |
| GPUs | 2 x T4, DDP via `torchrun --nproc_per_node=2` |
| Precision / packing | fp16, tf32 off, packing off, long samples truncated to 1024 |
| Data | `work/corpus/train.jsonl` (1172) + `work/corpus/val.jsonl` (130), 24 domains, 90/10, seed 42 |

### How to run

1. Open the private notebook `vectolith/ash-prime-v9` on Kaggle (GPU T4 x2, internet on).
2. Run cell 1, then **restart the session** before cell 2. The install is not live
   in the running process.
3. Cell 2 clones branch `v9` and builds the deterministic corpus under `work/corpus/`.
4. Cell 3 launches `scripts/train_sft.py` with two-GPU DDP. Cell 4 verifies and archives all three epoch adapters.

The session needs two Kaggle secrets: `HF_TOKEN`, which reads the corpus from the hub
and writes the adapters back, and `MODEL_ID`, the checkpoint id. A read-only
`GITHUB_TOKEN` is optional: with it, cell 2 takes the corpus straight from this repo
instead of the hub. The checkpoint id is never in this repo: it lives in
`work/.private/model.env` on the machine that runs the job (or in `MODEL_ID`) and is
never printed, logged or committed.

### Expected output

About 222 optimizer steps for the three epochs (74 per epoch), with a seconds-per-
iteration figure and an ETA printed from step 20 onward. Train loss starts around
1.6 to 2.4 and ends around 0.5 to 1.0 on this corpus; eval loss is logged at each
epoch boundary. Adapters land in `work/adapters/epochN` locally and in
`vectolith/ash-prime-v9` at `epoch-1/`, `epoch-2/`, `epoch-3/` on the hub, each
folder holding the adapter, the tokenizer and the run config for that epoch.


### v9 notebook workflow

The notebook is private at `vectolith/ash-prime-v9`, configured for two T4 GPUs and internet access. Cell 2 validates the required secrets before cloning, stores the checkpoint pointer only in the ignored private file, and builds the corpus. Cell 3 launches the two-GPU trainer. Cell 4 verifies all three epoch adapters and creates a non-empty downloadable archive.
