#!/usr/bin/env bash
# Commit real adapter weights (safetensors) from /content/work into the model repos.
set -u
TOK=""
for c in /content/code/.gh_token /tmp/ghtok; do
  if [ -f "$c" ]; then TOK=$(cat "$c"); break; fi
done
if [ -z "$TOK" ] && [ -n "$GH_TOKEN" ]; then TOK="$GH_TOKEN"; fi
if [ -z "$TOK" ]; then echo "no token"; exit 1; fi
for S in ash-prime fyr-prima; do
  SRC="/content/work/students/$S/adapter"
  if [ ! -d "$SRC" ]; then echo "$S: no adapter dir"; continue; fi
  echo "== $S source:"
  ls -l "$SRC" | awk '{print $5, $9}'
  D="/tmp/push-$S"
  rm -rf "$D"
  git clone -q "https://x-access-token:$TOK@github.com/vectolith/$S.git" "$D" || { echo "$S: clone fail"; continue; }
  mkdir -p "$D/adapter"
  cp -f "$SRC"/* "$D/adapter"/ 2>/dev/null
  cd "$D" || continue
  git add -f adapter >/dev/null 2>&1
  git -c user.email=vectolith@users.noreply.github.com -c user.name=vectolith commit -qm "adapter: weights trained on 1350 distilled records" || echo "$S: nothing new"
  git push -q origin HEAD:main && echo "$S: PUSHED" || echo "$S: PUSH FAIL"
  cd / || true
done
echo "== remote contents:"
for S in ash-prime fyr-prima; do
  echo -n "$S adapter: "
  curl -s "https://api.github.com/repos/vectolith/$S/contents/adapter" | grep -o '"name": "[^"]*"' | cut -d'"' -f4 | tr '\n' ' '
  echo
done
