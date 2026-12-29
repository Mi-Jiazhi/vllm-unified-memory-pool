#!/usr/bin/env bash
# Freeze watchdog for one run (on A): when P's engine log ("Engine 000" stats
# line, normally every 10 s) goes silent for STALL_S while the case runs, dump
# py-spy stacks of every process in P's session into CASE/freeze_dumps/<time>/.
# Usage: freeze_watch.sh RUN_DIR [STALL_S]
set -u
RUN=${1:?run dir}; STALL=${2:-180}
SPY=$(dirname "${VLLM_PYTHON:?set VLLM_PYTHON}")/py-spy
P_PORT=${UKV_P_PORT:-8100}
last_dump=0
while ! tail -1 "$RUN/orchestrator.log" 2>/dev/null | grep -q 'all done'; do
  sleep 30
  log=$(ls -t "$RUN"/p*/*/prefill.log 2>/dev/null | head -1)
  [[ -n "$log" ]] || continue
  case_dir=$(dirname "$log")
  stamp=$(grep 'Engine 000' "$log" | tail -1 | grep -oE '[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}' | head -1)
  [[ -n "$stamp" ]] || continue
  then=$(date -d "$(date +%Y)-${stamp/ /T}" +%s 2>/dev/null) || continue
  now=$(date +%s)
  (( now - then < STALL || now - last_dump < 600 )) && continue
  api=$(pgrep -f -- "serve .*--port $P_PORT" | head -1)
  [[ -n "$api" ]] || continue
  sid=$(ps -o sid= -p "$api" | tr -d ' ')
  out="$case_dir/freeze_dumps/$(date +%H%M%S)"
  mkdir -p "$out"
  echo "$(date -Is) P log silent for $((now - then)) s (last $stamp); dumping session $sid" | tee -a "$RUN/freeze_watch.log"
  for pid in $(pgrep -s "$sid"); do
    timeout 60 "$SPY" dump --pid "$pid" > "$out/$pid.txt" 2>&1
  done
  last_dump=$now
done
