#!/usr/bin/env bash
# save_adapters.sh - never let a trained adapter die on ephemeral GPU storage.
#
#   ./tools/save_adapters.sh <adapter_dir> <tag> [notes] [--dry-run]
#
# Everything lands in the existing repo vectolith/distillation-lab. This script
# never creates a repository and never uses git-lfs (free LFS quota is 1 GB and
# adapters are tens of MB each; release assets have no such quota).
#
# 1. refuses empty / truncated / weightless dirs
# 2. local archive  ~/work/adapters-archive/<tag>/  + <tag>.zip  (survives the box)
# 3. SHA256SUMS + manifest.json written next to the weights
# 4. zip uploaded as a GitHub release asset, tag adapters-<tag>, in distillation-lab
# 5. small pointer (manifest + checksums + notes) committed to distillation-lab
set -eo pipefail

DRY=0
ARGS=()
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    *) ARGS+=("$a") ;;
  esac
done

DIR="${ARGS[0]:-}"
TAG="${ARGS[1]:-}"
NOTES="${ARGS[2]:-}"
REPO="vectolith/distillation-lab"
WORKDIR="/home/sprite/work/.distill-lab"
ARCHIVE="/home/sprite/work/adapters-archive"

if [ -z "$DIR" ] || [ -z "$TAG" ]; then
  echo "usage: save_adapters.sh <adapter_dir> <tag> [notes] [--dry-run]" >&2
  exit 2
fi
[ -d "$DIR" ] || { echo "FATAL: $DIR is not a directory" >&2; exit 2; }

# --- 1. is there anything real in there? ---
WEIGHTS=$(find "$DIR" -maxdepth 2 -type f \( -name 'adapter_model*.safetensors' -o -name 'adapter_model*.bin' \
        -o -name 'adapter_config.json' -o -name '*.gguf' -o -name 'pytorch_model*.bin' \) | wc -l)
SIZE=$(du -sb "$DIR" | cut -f1)
if [ "$WEIGHTS" -eq 0 ]; then
  echo "FATAL: no adapter weights/config in $DIR - refusing to call this saved." >&2
  find "$DIR" -maxdepth 2 -type f | head -20 >&2
  exit 3
fi
if [ "$SIZE" -lt 100000 ]; then
  echo "FATAL: $DIR is only $SIZE bytes - looks empty or truncated." >&2
  exit 4
fi
echo "[save] $DIR -> $TAG ($WEIGHTS files, $SIZE bytes)"

# --- 2. local archive ---
mkdir -p "$ARCHIVE"
DEST="$ARCHIVE/$TAG"
rm -rf "$DEST"
cp -a "$DIR" "$DEST"
( cd "$DEST" && find . -type f ! -name SHA256SUMS -exec sha256sum {} + | sort -k2 > SHA256SUMS )
python3 - "$DEST" "$TAG" "$NOTES" <<'PY'
import json, os, sys, time
dest, tag, notes = sys.argv[1], sys.argv[2], sys.argv[3]
files = []
for root, _, names in os.walk(dest):
    for n in names:
        p = os.path.join(root, n)
        files.append({"path": os.path.relpath(p, dest), "bytes": os.path.getsize(p)})
m = {"tag": tag, "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
     "notes": notes, "total_bytes": sum(f["bytes"] for f in files),
     "files": sorted(files, key=lambda f: f["path"])}
json.dump(m, open(os.path.join(dest, "manifest.json"), "w"), indent=2)
PY
( cd "$ARCHIVE" && rm -f "$TAG.zip" && zip -qr "$TAG.zip" "$TAG" )
echo "[save] local archive: $DEST ($(du -sh "$DEST" | cut -f1)), zip: $ARCHIVE/$TAG.zip"

if [ "$DRY" = "1" ]; then echo "[save] dry-run: stopping before any GitHub write"; exit 0; fi

# --- 3. release asset on the existing repo ---
command -v gh >/dev/null || { echo "FATAL: gh missing, local archive only" >&2; exit 5; }
gh repo view "$REPO" >/dev/null 2>&1 || { echo "FATAL: $REPO not reachable - this script never creates repos" >&2; exit 5; }

REL="adapters-$TAG"
if gh release view "$REL" -R "$REPO" >/dev/null 2>&1; then
  gh release upload "$REL" "$ARCHIVE/$TAG.zip" -R "$REPO" --clobber >/dev/null
  echo "[save] re-uploaded asset to existing release $REL"
else
  gh release create "$REL" "$ARCHIVE/$TAG.zip" -R "$REPO" \
    --title "adapters $TAG" --notes "${NOTES:-adapter checkpoint}" >/dev/null
  echo "[save] created release $REL"
fi
URL="https://github.com/$REPO/releases/download/$REL/$TAG.zip"

# --- 4. small pointer committed to the repo ---
[ -d "$WORKDIR/.git" ] || { echo "FATAL: $WORKDIR is not the distillation-lab clone" >&2; exit 6; }
cd "$WORKDIR"
git pull -q --ff-only 2>/dev/null || true
mkdir -p "adapters/$TAG"
cp "$DEST/manifest.json" "$DEST/SHA256SUMS" "adapters/$TAG/"
python3 - "$TAG" "$URL" "$SIZE" <<'PY'
import json, sys, pathlib
tag, url, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
p = pathlib.Path("adapters") / tag / "pointer.json"
p.write_text(json.dumps({"tag": tag, "asset": url, "uncompressed_bytes": size,
                         "note": "weights live as a release asset, not in git"}, indent=2) + "\n")
PY
git add -A "adapters/$TAG"
if git diff --cached --quiet; then
  echo "[save] pointer unchanged"
else
  git -c user.name=vectolith -c user.email=vectolith@users.noreply.github.com \
      commit -q -m "adapters: $TAG ($SIZE bytes, $WEIGHTS files)${NOTES:+ - $NOTES}"
  git push -q origin HEAD:main && echo "[save] pointer pushed to $REPO"
fi
echo "[save] DONE $TAG -> $URL"