# RUNBOOK - ASH PRIME supervised fine-tuning

One session, one job. Everything below runs on the box or from the Google Cloud
console; nothing needs a GPU.

## 0. One-time setup

    gcloud auth login
    gcloud auth application-default login
    gcloud config set project "$GOOGLE_CLOUD_PROJECT"
    gcloud services enable aiplatform.googleapis.com storage.googleapis.com

    BUCKET="gs://$GOOGLE_CLOUD_PROJECT-sft"
    gcloud storage buckets create "$BUCKET" --location=us --uniform-bucket-level-access

The account needs roles/aiplatform.admin and roles/storage.objectAdmin on that
bucket.

## 1. Export the data

    python3 ash-prime/pipeline/sft_dataset.py

Writes ash-prime/vertex/train.jsonl plus manifest.json (and ash-prime/vertex/val.jsonl only
when a holdout file exists; 4.0.0 has no holdout, so train is the whole corpus). The
exporter refuses a record that is not exactly one user turn followed by one model
turn, and refuses a thinking response, because supervised tuning rejects
reasoning parts. It also fails if a split has a domain on one side only.

Check the manifest before submitting: 1404 train, 24 domains, val_examples 0.

## 2. Submit and poll

    ./ash-prime/tools/run_vertex_sft.sh

That runs the export, uploads the files to $BUCKET/data/, submits the job to
the base checkpoint named by MODEL_ID in us with adapter size 4, and polls until the job leaves the
running state. It prints the tuned endpoint resource name when it finishes, and
writes the job name to ash-prime/vertex/job.json.

    ./ash-prime/tools/run_vertex_sft.sh dry-run     # export + config only, submits nothing
    ./ash-prime/tools/run_vertex_sft.sh status      # poll an existing job, no resubmit

## 3. Use the tuned model

    from google import genai

    client = genai.Client(vertexai=True, project=PROJECT, location="us")
    r = client.models.generate_content(
        model="<tuned endpoint from step 2>",
        contents="your prompt",
    )
    print(r.text)

## 4. Eval

    python3 ash-prime/eval/run_eval.py --responses responses.jsonl --out eval/reports/<tag>

responses.jsonl is one object per eval item: seed_id, domain, prompt, response,
reference. The script writes per-domain flag counts and a markdown report. The 30
items are then graded against the rubric by hand, per item, before any version
tag.

## Resume after a failure

- Export: rerun ash-prime/pipeline/sft_dataset.py, it overwrites cleanly.
- Upload: rerun ash-prime/tools/run_vertex_sft.sh, gcloud storage rsync skips identical files.
- Job: ./ash-prime/tools/run_vertex_sft.sh status polls the job named in ash-prime/vertex/job.json.
  A failed job is reported with its error message; nothing is resubmitted silently.
