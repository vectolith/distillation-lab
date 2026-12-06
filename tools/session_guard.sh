#!/usr/bin/env bash
# session_guard.sh - enforce "one session at a time".
#
#   ./session_guard.sh status        # what is running right now
#   ./session_guard.sh claim <name>  # kill everything else, then register <name>
#   ./session_guard.sh release
#
# Training runs, kernel watchers and log tailers all count as a session.
# The Olly proxy (px.mjs) and agent-browser are infrastructure and are never touched.
set -o pipefail

STATE=/home/sprite/.olly/session
PATTERNS='watch_kernel|watch2\.sh|watch4\.sh|watchk\.sh|watch_kaggle|run_kaggle|kaggle kernels (push|output)|train\.py|finetune|sft\.py|accelerate launch|torchrun|jupyter|ipykernel|colab'

running() {
  pgrep -af "$PATTERNS" 2>/dev/null | grep -v 'session_guard' | grep -v 'grep'
}

MODE="$1"
NAME="$2"
if [ -z "$MODE" ]; then MODE=status; fi

case "$MODE" in
  status)
    echo "== claimed session =="
    if [ -f "$STATE" ]; then cat "$STATE"; else echo "(none)"; fi
    echo "== live sessions =="
    OUT=$(running)
    if [ -n "$OUT" ]; then echo "$OUT"; else echo "(none)"; fi
    ;;
  claim)
    if [ -z "$NAME" ]; then NAME=session; fi
    OUT=$(running)
    if [ -n "$OUT" ]; then
      echo "killing these before starting $NAME:"
      echo "$OUT"
      echo "$OUT" | awk '{print $1}' | xargs -r kill -TERM 2>/dev/null
      sleep 3
      LEFT=$(running)
      if [ -n "$LEFT" ]; then
        echo "$LEFT" | awk '{print $1}' | xargs -r kill -KILL 2>/dev/null
        sleep 1
      fi
    else
      echo "nothing else running - clean start"
    fi
    mkdir -p /home/sprite/.olly
    printf '%s\nstarted=%s\n' "$NAME" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$STATE"
    echo "claimed: $NAME"
    ;;
  release)
    rm -f "$STATE"
    echo "released"
    ;;
  *)
    echo "usage: session_guard.sh [status|claim <name>|release]" >&2
    exit 2
    ;;
esac
