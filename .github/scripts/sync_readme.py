"""Sync README between GitHub and the Hugging Face dataset repo.

MODE=push (GitHub -> HF): upload the local README body, keeping HF's YAML front matter.
MODE=pull (HF -> GitHub): if the HF README body differs, write it to README.md
for the workflow to commit.
"""
import os
import pathlib
import sys

from huggingface_hub import CommitOperationAdd, HfApi

repo_id = os.environ["HF_REPO"]
repo_type = os.environ.get("HF_REPO_TYPE", "model")
mode = os.environ.get("MODE", "pull")
token = os.environ["HF_TOKEN"]
api = HfApi(token=token)
local_path = pathlib.Path("README.md")


def split_front_matter(text):
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            return text[: end + 5], text[end + 5 :]
    return "", text


def norm(text):
    return text.strip() + "\n"


remote_file = api.hf_hub_download(
    repo_id=repo_id, filename="README.md", repo_type=repo_type, token=token
)
remote_text = pathlib.Path(remote_file).read_text(encoding="utf-8")
local_text = local_path.read_text(encoding="utf-8")

remote_front, remote_body = split_front_matter(remote_text)
local_front, local_body = split_front_matter(local_text)

if mode == "push":
    new_text = remote_front + norm(local_body)
    if norm(remote_text) != new_text:
        api.create_commit(
            repo_id=repo_id,
            repo_type=repo_type,
            operations=[CommitOperationAdd("README.md", new_text.encode("utf-8"))],
            commit_message="README: sync from GitHub",
        )
        print("pushed GitHub README to HF")
    else:
        print("HF README already matches")
else:
    if norm(local_body) != norm(remote_body):
        new_local = (local_front + norm(remote_body)) if local_front else norm(remote_body)
        local_path.write_text(new_local, encoding="utf-8")
        print("pulled HF README to GitHub")
    else:
        print("GitHub README already matches")
        sys.exit(0)
