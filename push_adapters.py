#!/usr/bin/env python3
"""Push an ASH PRIME v9 epoch adapter to the model hub.

Uploads one epoch per call into epoch-N/, verifies the upload against the hub API,
and refreshes the top-level run summary table. Failures raise so the caller can
retry; nothing here reports success without reading the file list back.

The checkpoint id is only ever read from MODEL_ID at run time and is never printed.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import traceback

REPO_ID = "vectolith/ash-prime-v9"
REPO_TYPE = "model"

TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "tokenizer.model",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
]

ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"]

README_HEADER = """# ASH PRIME v9

Adapters produced by the ASH PRIME v9 supervised fine-tuning run. One folder per
finished epoch, each written the moment that epoch ends.

## Run summary

| Epoch | Eval loss | Train loss | Trainable params | Steps | Adapter |
|---|---|---|---|---|---|
"""


def resolve_hf_token() -> str:
    value = (os.environ.get("HF_TOKEN") or "").strip()
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
    except Exception:
        return ""


def resolve_model_id() -> str:
    value = (os.environ.get("MODEL_ID") or "").strip()
    if value:
        return value
    env_file = os.path.join("work", ".private", "model.env")
    if os.path.isfile(env_file):
        with open(env_file, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("MODEL_ID="):
                    value = line.split("=", 1)[1].strip().strip("\"'")
                    if value:
                        return value
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return (UserSecretsClient().get_secret("MODEL_ID") or "").strip()
    except Exception:
        return ""


def sanitize_adapter_config(path: str, model_id: str) -> None:
    """Keep the checkpoint pointer private and drop any other model-naming key."""
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as fh:
        config = json.load(fh)

    cleaned = {}
    for key, value in config.items():
        lowered = key.lower()
        if key == "base_model_name_or_path":
            continue
        if "base_model" in lowered or "model_name" in lowered or "checkpoint" in lowered:
            continue
        cleaned[key] = value

    if model_id:
        cleaned["base_model_name_or_path"] = model_id

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cleaned, fh, indent=2, sort_keys=True)
        fh.write("\n")


def stage_epoch(adapter_dir: str, epoch: int, metrics: dict, run_config: dict) -> str:
    if not os.path.isdir(adapter_dir):
        raise RuntimeError(f"adapter directory missing: {adapter_dir}")

    staged = tempfile.mkdtemp(prefix=f"ash-v9-epoch-{epoch}-")
    copied = []

    for name in ADAPTER_FILES:
        source = os.path.join(adapter_dir, name)
        if os.path.isfile(source):
            shutil.copy(source, os.path.join(staged, name))
            copied.append(name)

    if "adapter_model.safetensors" not in copied:
        raise RuntimeError(f"adapter_model.safetensors not found in {adapter_dir}")

    for name in TOKENIZER_FILES:
        source = os.path.join(adapter_dir, name)
        if os.path.isfile(source):
            shutil.copy(source, os.path.join(staged, name))
            copied.append(name)

    sanitize_adapter_config(os.path.join(staged, "adapter_config.json"), resolve_model_id())

    with open(os.path.join(staged, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "name": "ASH PRIME v9",
                "epoch": epoch,
                "metrics": metrics,
                "run": run_config,
            },
            fh,
            indent=2,
            sort_keys=True,
        )
        fh.write("\n")

    return staged


def verify_upload(api, repo_id: str, epoch: int) -> list[str]:
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type=REPO_TYPE)
    except Exception as exc:  # noqa: BLE001
        status = getattr(getattr(exc, "response", None), "status_code", "unknown")
        raise RuntimeError(f"verification call failed with HTTP {status}: {exc}") from exc

    prefix = f"epoch-{epoch}/"
    epoch_files = [name for name in files if name.startswith(prefix)]
    if not epoch_files:
        raise RuntimeError(f"no files under {prefix} after upload")
    if f"{prefix}adapter_model.safetensors" not in epoch_files:
        raise RuntimeError(f"{prefix}adapter_model.safetensors missing after upload")
    return epoch_files


def collect_runs(api, repo_id: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    runs = []
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type=REPO_TYPE)
    except Exception:  # noqa: BLE001
        return runs
    for name in files:
        if not (name.startswith("epoch-") and name.endswith("/config.json")):
            continue
        try:
            local = hf_hub_download(repo_id=repo_id, filename=name, repo_type=REPO_TYPE)
            with open(local, "r", encoding="utf-8") as fh:
                runs.append(json.load(fh))
        except Exception:  # noqa: BLE001
            continue
    runs.sort(key=lambda item: item.get("epoch", 0))
    return runs


def update_readme(api, repo_id: str) -> None:
    runs = collect_runs(api, repo_id)
    lines = [README_HEADER]
    for run in runs:
        epoch = run.get("epoch")
        metrics = run.get("metrics") or {}
        config = run.get("run") or {}
        eval_loss = metrics.get("eval_loss")
        train_loss = metrics.get("train_loss")
        lines.append(
            "| {epoch} | {eval_loss} | {train_loss} | {params} | {steps} | `epoch-{epoch}/` |\n".format(
                epoch=epoch,
                eval_loss=f"{eval_loss:.4f}" if isinstance(eval_loss, (int, float)) else "-",
                train_loss=f"{train_loss:.4f}" if isinstance(train_loss, (int, float)) else "-",
                params=config.get("trainable_params", "-"),
                steps=config.get("steps", "-"),
            )
        )
    lines.append(
        "\nAdapters are LoRA (r=32, alpha=64, dropout=0.05) over seven projections, "
        "4-bit NF4 with fp16 compute, trained on two GPUs at an effective batch of 16.\n"
    )
    api.upload_file(
        path_or_fileobj="\n".join(lines).encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type=REPO_TYPE,
        commit_message="v9: refresh run summary",
    )


def push(epoch: int, adapter_dir: str, metrics: dict | None = None, run_config: dict | None = None, repo_id: str = REPO_ID) -> list[str]:
    from huggingface_hub import HfApi

    token = resolve_hf_token()
    if not token:
        raise RuntimeError("HF_TOKEN is not available")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type=REPO_TYPE, private=True, exist_ok=True)

    staged = stage_epoch(adapter_dir, epoch, metrics or {}, run_config or {})
    try:
        api.upload_folder(
            folder_path=staged,
            path_in_repo=f"epoch-{epoch}",
            repo_id=repo_id,
            repo_type=REPO_TYPE,
            commit_message=f"v9: epoch {epoch} adapter",
        )
        uploaded = verify_upload(api, repo_id, epoch)
        try:
            update_readme(api, repo_id)
        except Exception:  # noqa: BLE001
            print(f"epoch {epoch}: adapter verified, run summary not refreshed", flush=True)
            traceback.print_exc()
        return uploaded
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def main() -> int:
    argv = sys.argv[1:]
    epoch = None
    adapter_dir = None
    for index, arg in enumerate(argv):
        if arg == "--epoch" and index + 1 < len(argv):
            epoch = int(argv[index + 1])
        elif arg.startswith("--epoch="):
            epoch = int(arg.split("=", 1)[1])
        elif arg == "--adapter-dir" and index + 1 < len(argv):
            adapter_dir = argv[index + 1]
        elif arg.startswith("--adapter-dir="):
            adapter_dir = arg.split("=", 1)[1]

    if epoch is None or adapter_dir is None:
        print("usage: push_adapters.py --epoch N --adapter-dir PATH")
        return 2

    try:
        uploaded = push(epoch=epoch, adapter_dir=adapter_dir)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1

    print(f"epoch {epoch}: verified {len(uploaded)} files under epoch-{epoch}/")
    for name in uploaded:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
