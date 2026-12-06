# Adapter and weight storage

This repo is the one home for the work. The trained SFT adapters live here as files,
under adapters/, tracked with git-lfs.

## Files

| File | Bytes | sha256 |
|---|---|---|
| adapters/ash-prime-adapter.zip | 124,254,855 | a6500118efb4e758dee820be3cb90405c44708bd05c676c19a2c1ff4f3281020 |
| adapters/fyr-prima-adapter.zip | 66,543,439 | a215d74eed0ddec62b70b984a8d248b9ada7e668e7aac59811fbe23a58906d82 |

Each zip unzips to a single directory containing adapter_model.safetensors,
adapter_config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja,
training_args.bin and README.md.

- ash-prime-adapter/adapter_model.safetensors = 132,187,888 B
- fyr-prima-adapter/adapter_model.safetensors = 69,782,384 B

## Local mirror on the box

    /home/sprite/work/adapters-archive/ash-prime-adapter.zip
    /home/sprite/work/adapters-archive/fyr-prima-adapter.zip
    /home/sprite/work/adapters-archive/SHA256SUMS.txt
    /home/sprite/work/adapters-archive/run42/          # sft script, run manifest, graded corpus

The local copies are byte-identical to the repo files and were verified with
sha256sum -c against the original archive checksum manifest, then unzip -t.

## Verifying a copy

    cd adapters && sha256sum ash-prime-adapter.zip fyr-prima-adapter.zip
    unzip -t ash-prime-adapter.zip
    unzip -t fyr-prima-adapter.zip

Expected digests are the table above. A clone needs git lfs install first, otherwise
the zips come down as pointer files.

## Storage note

191 MB of LFS objects total, inside the 1 GB free LFS storage. No release assets and
no extra URLs are used for weights.

## Saving a new adapter

    ./tools/save_adapters.sh <adapter_dir> <tag> "notes"           # local archive + git commit
    ./tools/save_adapters.sh <adapter_dir> <tag> "notes" --dry-run # local only

The script refuses a directory with no adapter weights, adapter_config.json or GGUF,
and refuses anything under 100 KB, so a crashed run cannot be recorded as saved.
It writes ~/work/adapters-archive/<tag>/ with SHA256SUMS and manifest.json, zips it,
copies the zip into adapters/ here, and commits that one file.

## Session rule

One GPU session at a time. tools/session_guard.sh claim <name> kills every other trainer
or watcher and registers the new one; tools/session_guard.sh release frees it.

## Hugging Face

Not wired up. Nothing here pushes to the Hub; the local archive and this repo are the
only stores.
