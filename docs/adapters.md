# Adapter and weight storage

Nothing in this repo is a new home for weights. Weights live in the model repos that
already exist, and this page is the index so a fresh box can find everything.

## Where things live

| What | Where | Size |
|---|---|---|
| ASH PRIME beta 1.0.0 / 2.0.0 adapter | vectolith/ash-prime-fyr-prima-artifacts, release adapters-v1, ash-prime-adapter.zip | 124,254,855 B |
| FYR PRIMA beta 1.0.0 / 2.0.0 adapter | vectolith/ash-prime-fyr-prima-artifacts, release adapters-v1, fyr-prima-adapter.zip | 66,543,439 B |
| Merged GGUF / model cards | vectolith/ash-prime, vectolith/fyr-prima releases | per tag |
| Corpus, eval items, notebooks, tooling | this repo | 3.1 MB |

Single download, no part files:
https://github.com/vectolith/ash-prime-fyr-prima-artifacts/releases/tag/adapters-v1

The two split parts under adapters/ash-prime/ in that repo are the same bytes and still
verify, but the release asset is the one to use.

## Verified digests

    ash-prime-adapter.zip   sha256 a6500118...81020   124,254,855 B
    fyr-prima-adapter.zip   sha256 a215d74e...06d82    66,543,439 B

Both were reassembled (ash-prime) and unzipped clean before the release was published.

## Saving a new adapter

    ./tools/save_adapters.sh <adapter_dir> <tag> "notes"          # archive + release + pointer
    ./tools/save_adapters.sh <adapter_dir> <tag> "notes" --dry-run # local only, no GitHub write

The script refuses a directory with no adapter weights, adapter_config.json or GGUF, and
refuses anything under 100 KB, so a crashed run cannot be recorded as saved.

It writes the weights to ~/work/adapters-archive/<tag>/ with SHA256SUMS and manifest.json,
uploads the zip as a release asset on this repo (tag adapters-<tag>), and commits only the
manifest, checksums and a pointer.json under adapters/<tag>/ to git. Release assets carry no
LFS quota; git-lfs free tier is 1 GB of storage and 1 GB of monthly bandwidth, which one
8B adapter pair already eats.

## Session rule

One GPU session at a time. tools/session_guard.sh claim <name> kills every other trainer or
watcher and registers the new one; tools/session_guard.sh release frees it.

## Hugging Face

Not wired up. A new HF account is being created separately, so nothing here pushes to the
Hub yet. When the account exists, the push path is a single hf upload call on the archive
directory produced above; no change to the archive layout is needed.
