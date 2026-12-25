"""Submit and track an ASH PRIME supervised fine-tuning job on Vertex AI.

    python3 ash-prime/pipeline/vertex_sft.py --project "$GOOGLE_CLOUD_PROJECT" --bucket gs://...
    python3 ash-prime/pipeline/vertex_sft.py --project ... --bucket ... --dry-run
    python3 ash-prime/pipeline/vertex_sft.py --project ... --status
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VERTEX = REPO / "data" / "vertex"
JOB_FILE = VERTEX / "job.json"
PRIVATE_ENV = Path.home() / "work" / ".private" / "model.env"


def model_id() -> str:
    """Base checkpoint id, kept out of the repo in a private env file."""
    value = os.environ.get("MODEL_ID", "").strip()
    if value:
        return value
    if PRIVATE_ENV.exists():
        for line in PRIVATE_ENV.read_text().splitlines():
            if line.startswith("MODEL_ID="):
                return line.split("=", 1)[1].strip().strip('"')
    return ""


BASE_MODEL = model_id()
ADAPTER_SIZE = "ADAPTER_SIZE_FOUR"
TUNING_MODE = "TUNING_MODE_PEFT_ADAPTER"
TERMINAL = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED", "JOB_STATE_PARTIALLY_SUCCEEDED"}
SUCCESS = "JOB_STATE_SUCCEEDED"


def state_name(job) -> str:
    """Normalise the SDK enum names (TUNING_JOB_STATE_*) to the API form (JOB_STATE_*)."""
    state = getattr(job, "state", None)
    name = getattr(state, "name", None) or str(state)
    return name.replace("TUNING_JOB_STATE_", "JOB_STATE_")


def upload(bucket: str, files: dict[str, Path]) -> dict[str, str]:
    from google.cloud import storage

    name = bucket.replace("gs://", "").rstrip("/")
    client = storage.Client()
    blk = client.bucket(name)
    uris = {}
    for key, path in files.items():
        blob = blk.blob(f"data/{path.name}")
        blob.upload_from_filename(str(path), content_type="application/jsonl")
        uris[key] = f"gs://{name}/data/{path.name}"
        print(f"[upload] {path.name} -> {uris[key]} ({path.stat().st_size} bytes)", flush=True)
    return uris


def submit(args, uris: dict[str, str]):
    from google import genai
    from google.genai import types

    client = genai.Client(vertexai=True, project=args.project, location=args.location)
    config = types.CreateTuningJobConfig(
        tuned_model_display_name=args.display_name,
        adapter_size=types.AdapterSize(ADAPTER_SIZE),
        tuning_mode=types.TuningMode(TUNING_MODE),
        validation_dataset=types.TuningValidationDataset(gcs_uri=uris["val"]),
    )
    if args.epochs:
        config.epoch_count = args.epochs
    job = client.tunings.tune(
        base_model=BASE_MODEL,
        training_dataset=types.TuningDataset(gcs_uri=uris["train"]),
        config=config,
    )
    return job


def poll(client, job, timeout_s: int, interval_s: int):
    started = time.time()
    while True:
        job = client.tunings.get(name=job.name)
        state = state_name(job)
        print(f"[poll] {state} ({int(time.time() - started)}s)", flush=True)
        if state in TERMINAL:
            return job
        if time.time() - started > timeout_s:
            raise SystemExit(f"timed out after {timeout_s}s, job still {state}")
        time.sleep(interval_s)


def record(job) -> dict:
    payload = {
        "name": getattr(job, "name", None),
        "state": state_name(job),
        "tuned_model_endpoint": getattr(job, "tuned_model", None),
        "error": getattr(job, "error", None),
        "experiment": getattr(job, "experiment", None),
    }
    if hasattr(payload["error"], "to_json_dict"):
        payload["error"] = payload["error"].to_json_dict()
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT"))
    ap.add_argument("--bucket", default=os.environ.get("SFT_BUCKET"))
    ap.add_argument("--location", default="us")
    ap.add_argument("--display-name", default="ash-prime")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--timeout", type=int, default=6 * 3600)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    if not args.project:
        ap.error("--project or GOOGLE_CLOUD_PROJECT is required")
    if not BASE_MODEL:
        raise SystemExit("MODEL_ID is not set (put it in ~/work/.private/model.env)")

    from google import genai

    client = genai.Client(vertexai=True, project=args.project, location=args.location)

    if args.status:
        if not JOB_FILE.exists():
            raise SystemExit(f"no job recorded at {JOB_FILE}")
        saved = json.loads(JOB_FILE.read_text())
        job = poll(client, type("J", (), {"name": saved["name"]})(), args.timeout, args.interval)
        payload = record(job)
        payload["previous_state"] = saved.get("state")
        JOB_FILE.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(json.dumps(payload, indent=2))
        return 0 if payload["state"] == SUCCESS else 4

    manifest_path = VERTEX / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit("run ash-prime/pipeline/sft_dataset.py first")
    manifest = json.loads(manifest_path.read_text())
    files = {"train": VERTEX / "train.jsonl", "val": VERTEX / "val.jsonl"}
    for path in files.values():
        if not path.exists():
            raise SystemExit(f"missing {path}")

    print(json.dumps({"base_model": BASE_MODEL, "adapter_size": ADAPTER_SIZE,
                      "train_examples": manifest["train_examples"],
                      "val_examples": manifest["val_examples"],
                      "domains": manifest["domains"],
                      "train_sha256": manifest["train_sha256"],
                      "val_sha256": manifest["val_sha256"]}, indent=2))
    if args.dry_run:
        from google.genai import types

        types.CreateTuningJobConfig(tuned_model_display_name=args.display_name,
                                   adapter_size=types.AdapterSize(ADAPTER_SIZE),
                                   tuning_mode=types.TuningMode(TUNING_MODE),
                                   validation_dataset=types.TuningValidationDataset(
                                       gcs_uri="gs://placeholder/data/val.jsonl"))
        print("[dry-run] config builds, nothing uploaded or submitted")
        return 0

    if not args.bucket:
        ap.error("--bucket or SFT_BUCKET is required to submit")
    uris = upload(args.bucket, files)
    job = submit(args, uris)
    print(f"[submit] {job.name}", flush=True)
    job = poll(client, job, args.timeout, args.interval)
    payload = record(job)
    payload["train_sha256"] = manifest["train_sha256"]
    payload["val_sha256"] = manifest["val_sha256"]
    payload["base_model"] = BASE_MODEL
    JOB_FILE.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2))
    return 0 if payload["state"] == SUCCESS else 4


if __name__ == "__main__":
    sys.exit(main())
