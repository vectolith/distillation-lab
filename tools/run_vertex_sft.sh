#!/usr/bin/env bash
# One Gemini supervised fine-tuning session, start to finish.
#
#   ./tools/run_vertex_sft.sh            export, upload, submit, poll
#   ./tools/run_vertex_sft.sh dry-run    export and config check, submits nothing
#   ./tools/run_vertex_sft.sh status     poll the job recorded in data/vertex/job.json
#
# Needs: gcloud auth application-default login, GOOGLE_CLOUD_PROJECT, SFT_BUCKET.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-run}"
PY="${PYTHON:-python3}"

if [ -z "${GOOGLE_CLOUD_PROJECT:-}" ]; then
  echo "GOOGLE_CLOUD_PROJECT is not set" >&2
  exit 2
fi

echo "== export =="
"$PY" pipeline/gemini_sft_data.py

case "$MODE" in
  dry-run)
    "$PY" pipeline/vertex_sft.py --project "${GOOGLE_CLOUD_PROJECT}" --dry-run
    ;;
  status)
    "$PY" pipeline/vertex_sft.py --project "${GOOGLE_CLOUD_PROJECT}" --status
    ;;
  run)
    if [ -z "${SFT_BUCKET:-}" ]; then
      echo "SFT_BUCKET is not set (e.g. gs://my-project-sft)" >&2
      exit 2
    fi
    "$PY" pipeline/vertex_sft.py --project "${GOOGLE_CLOUD_PROJECT}" --bucket "${SFT_BUCKET}"
    ;;
  *)
    echo "usage: $0 [run|dry-run|status]" >&2
    exit 2
    ;;
esac
