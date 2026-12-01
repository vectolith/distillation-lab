#!/usr/bin/env bash
# One-shot Colab boot: restore state from GitHub, then run the pipeline.
# Safe to re-run after a VM reclaim; every skip decision comes from files on disk.
set -u

if [ -z "$GH_TOKEN" ]; then echo "GH_TOKEN missing"; exit 1; fi
REPO="https://x-access-token:$GH_TOKEN@github.com/vectolith/distillation-lab.git"
WORK=/content/work

rm -rf /content/code
git clone -q "$REPO" /content/code || exit 1
cd /content/code || exit 1

mkdir -p "$WORK/corpus" "$WORK/students" "$WORK/logs"
if [ -f data/corpus.jsonl ]; then
  cp -f data/corpus.jsonl "$WORK/corpus/corpus-000.jsonl"
fi
echo "restored records: $(cat $WORK/corpus/*.jsonl 2>/dev/null | wc -l)"

pip install -q "bitsandbytes>=0.46.1" >/tmp/bnb.log 2>&1

nohup bash -c '
while true; do
  sleep 300
  cd /content/code || exit 1
  for f in /content/work/corpus/*.jsonl; do [ -f "$f" ] && cp -f "$f" data/; done
  mkdir -p students logs
  for d in /content/work/students/*/; do
    n=$(basename "$d")
    if [ -d "$d/adapter" ]; then mkdir -p "students/$n"; cp -r "$d/adapter" "students/$n/"; fi
    if [ -f "$d/metrics.json" ]; then mkdir -p "students/$n"; cp -f "$d/metrics.json" "students/$n/"; fi
  done
  cp -f /content/work/logs/*.log logs/ 2>/dev/null
      git pull -q --rebase origin run >/dev/null 2>&1
      git add -f data students logs >/dev/null 2>&1
  git -c user.email=bot@l -c user.name=bot commit -qm "run $(date -u +%H%M)" >/dev/null 2>&1
  git push -qf origin HEAD:run >/dev/null 2>&1
done' >"$WORK/logs/push.log" 2>&1 &

nohup python pipeline/colab_run.py --work "$WORK" --load-4bit --only generate,train,push \
  >"$WORK/logs/driver.log" 2>&1 &

echo "booted"
tail -3 "$WORK/logs/driver.log" 2>/dev/null
