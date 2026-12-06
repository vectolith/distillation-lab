# ASH PRIME beta 3.0.0: Vertex supervised tuning of gemini-2.5-flash

No student model, no GPU box, no QLoRA. The base model is Google's
gemini-2.5-flash, tuned with supervised tuning on Vertex AI, us multi-region.
Everything the model learns comes from the 1500 hand-authored olly records in
data/corpus/. Nothing from Qwen3-14B is used: those records are archived under
data/archive/qwen3-14b/ and the dataset builder refuses any teacher other than
"olly".

## 1. Build the dataset

    python pipeline/vertex_dataset.py            # 10% stratified holdout, seed 11
    python pipeline/vertex_dataset.py --holdout 0.05 --seed 7

Writes, all regenerated from the corpus on disk:

    data/vertex/train.jsonl     1349 examples
    data/vertex/val.jsonl        151 examples
    data/vertex/all.jsonl        both, for a single-file submission
    data/vertex/coverage.json    per-domain counts + split, the source of truth

Each line is one example in the supervised-tuning format:

    {"messages": [
      {"role": "system", "content": "You are a direct, competent assistant..."},
      {"role": "user",   "content": "..."},
      {"role": "model",  "content": "..."}
    ]}

The split is stratified per domain with a floor of 2 validation examples, so a
domain with 49 records still contributes 5 to validation. A domain can never be
missing from the val file, which is the point: you need to be able to see which
domains the adapter actually moved.

## 2. Upload to GCS

    gcloud storage cp data/vertex/train.jsonl gs://BUCKET/ash-prime/beta-3.0.0/train.jsonl
    gcloud storage cp data/vertex/val.jsonl   gs://BUCKET/ash-prime/beta-3.0.0/val.jsonl

The tuning service needs read access to that bucket in the project that runs the
job. Same project is simplest.

## 3. Submit the tuning job

Vertex tuning jobs live on v1beta1. The REST shape for supervised tuning:

    POST https://us-aiplatform.googleapis.com/v1beta1/projects/PROJECT/locations/us-central1/tuningJobs
    Authorization: Bearer $(gcloud auth print-access-token)

    {
      "baseModel": "gemini-2.5-flash",
      "supervisedTuningSpec": {
        "trainingDatasetUri": "gs://BUCKET/ash-prime/beta-3.0.0/train.jsonl",
        "validationDatasetUri": "gs://BUCKET/ash-prime/beta-3.0.0/val.jsonl",
        "hyperParameters": {
          "adapterSize": "ADAPTER_SIZE_FOUR",
          "epochCount": "2",
          "learningRateMultiplier": "1.0"
        }
      },
      "tunedModelDisplayName": "ash-prime-beta-3.0.0"
    }

Check the field names against the SDK version you pin before submitting: Google
renames these between releases and a wrong enum silently changes the adapter
size. The Python SDK path is client.tunings.tune(...) with the same config; use
whichever you can verify against the docs for the version you installed.

Why adapter size 4 and 2 epochs: 1349 examples is a small corpus, so the larger
adapter has room to absorb the style without needing more passes over the data.
Two epochs on 1349 examples is roughly what the 4B runs used at 322 steps on
1350 records; three epochs on this corpus will start memorising the prompts.

## 4. Evaluate before shipping

    # batch prediction against the val split, then score by reading
    gcloud ai endpoints ...   # or the SDK's batch predict on the tuned model

The rubric is the same one used for the 4B runs: directness, whether the answer
is actually correct, whether the caveat is the one that changes the decision,
and whether anything was invented. Grade per domain from coverage.json so a
regression in a thin domain cannot hide inside a good average.

## 5. Honest limits

- 1500 records across 24 domains is about 60 per domain. The adapter will learn
  voice and shape well and domain depth unevenly; coding_debugging and
  agentic_execution sit at 50 each and are the shallowest.
- Supervised tuning changes behaviour and style, not knowledge. Anything that
  requires facts the base model does not have will still fail, and tuning will
  not fix it.
- The val split is 151 examples, so per-domain val is 5 to 8. That is enough to
  catch a broken adapter, not enough to rank two close variants.
