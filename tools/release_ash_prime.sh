#!/usr/bin/env bash
# ash-prime weights exceed GitHub's 100MB file cap: publish as a release asset.
set -u
TOK=""
if [ -f /tmp/ghtok ]; then TOK=$(cat /tmp/ghtok); fi
if [ -z "$TOK" ] && [ -n "$GH_TOKEN" ]; then TOK="$GH_TOKEN"; fi
if [ -z "$TOK" ]; then echo "no token"; exit 1; fi
S=ash-prime
F="/content/work/students/$S/adapter/adapter_model.safetensors"
ls -l "$F" || exit 1
TAG="adapter-v1"
# create release (ignore error if it exists)
curl -s -X POST \
  -H "Authorization: token $TOK" \
  -H "Accept: application/vnd.github+json" \
  https://api.github.com/repos/vectolith/$S/releases \
  -d "{\"tag_name\":\"$TAG\",\"name\":\"ash-prime QLoRA adapter v1\",\"body\":\"QLoRA r=16 adapter trained on 1350 Qwen3-14B distilled records, 322 steps, 2 epochs, final train_loss 0.8687. Base model Qwen/Qwen3-4B-Instruct-2507.\"}" \
  > /tmp/rel.json
grep -o '"id": [0-9]*' /tmp/rel.json | head -1
RID=$(head -c 400 /tmp/rel.json | grep -o '"id":[0-9]*' | head -1 | cut -d: -f2)
if [ -z "$RID" ]; then
  RID=$(curl -s -H "Authorization: token $TOK" https://api.github.com/repos/vectolith/$S/releases/tags/$TAG | grep -o '"id":[0-9]*' | head -1 | cut -d: -f2)
fi
echo "release id: $RID"
curl -s -X POST \
  -H "Authorization: token $TOK" \
  -H "Content-Type: application/octet-stream" \
  --data-binary "@$F" \
  "https://uploads.github.com/repos/vectolith/$S/releases/$RID/assets?name=adapter_model.safetensors" \
  | head -c 300
echo
echo "== assets:"
curl -s -H "Authorization: token $TOK" https://api.github.com/repos/vectolith/$S/releases/tags/$TAG | grep -oE '"(name|size|browser_download_url)": *("[^"]*"|[0-9]+)' | head -12
