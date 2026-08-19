#!/bin/bash
# supervisor for fetch_proteingym.py — keeps retrying until all 217 done
# Usage: bash tools/fetch_supervisor.sh
cd "$(dirname "$0")/.." || exit 1
PY="C:/Users/叶泳峰/.workbuddy/binaries/python/envs/default/Scripts/python.exe"
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
TREE_URL="https://huggingface.co/api/datasets/viral-data-safety/evaluation-datasets/tree/main/proteingym_dms"
MANIFEST="data/pg_tree.json"

MAX_ROUNDS=40
for round in $(seq 1 $MAX_ROUNDS); do
  echo "[supervisor] round $round @ $(date +%H:%M:%S)"
  # 1) ensure cached manifest (curl, retries)
  if [ ! -s "$MANIFEST" ]; then
    for i in 1 2 3 4 5 6; do
      code=$(curl -sSL -m 30 -A "$UA" "$TREE_URL" -o "$MANIFEST" -w "%{http_code}" 2>/dev/null)
      echo "  manifest curl attempt $i -> HTTP=$code size=$(wc -c < "$MANIFEST" 2>/dev/null)"
      [ "$code" = "200" ] && break
      sleep 8
    done
  else
    echo "  manifest cached ($(wc -c < "$MANIFEST") bytes)"
  fi
  # 2) run downloader
  "$PY" -u tools/fetch_proteingym.py --workers 8 >> data/fetch_console.log 2>&1
  rc=$?
  echo "  downloader rc=$rc @ $(date +%H:%M:%S)"
  if [ -f data/fetch_status.json ]; then
    ok=$( "$PY" -c "import json;d=json.load(open('data/fetch_status.json'));print(d['ok']+d['exist'], d['fail'])" 2>/dev/null)
    okc=${ok%% *}; failc=${ok##* }
    echo "  status: ok+exist=$okc fail=$failc"
    [ "${failc:-1}" = "0" ] && [ "${okc:-0}" -gt 0 ] && echo "[supervisor] ALL DONE" && exit 0
  fi
  sleep 45
done
echo "[supervisor] rounds exhausted"
exit 1
