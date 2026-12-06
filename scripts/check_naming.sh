#!/usr/bin/env bash
set -u
F="$HOME/work/.private/model.env"
[ -f "$F" ] || { echo "blocked: no model.env"; exit 1; }
MID=$(sed -n 's/^MODEL_ID=//p' "$F" | tr -d '\r\n')
[ -n "$MID" ] || { echo "blocked: empty MODEL_ID"; exit 1; }
RC=0; git grep -q -Ini -- "$MID" HEAD || RC=$?
[ "$RC" -eq 1 ] && { echo "naming gate passed"; exit 0; }
echo "blocked: rc=$RC"; exit 1
