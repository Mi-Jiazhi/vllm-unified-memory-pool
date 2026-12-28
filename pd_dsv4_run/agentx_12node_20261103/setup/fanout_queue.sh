#!/usr/bin/env bash
# Work queue: every host with a complete copy serves one pending node at a time.
# Usage: fanout_queue.sh "SRC..." "PENDING..." ["BUSY_SRC:BUSY_DST ..."]
# COPY: the per-pair copy script (default ./copy_node.sh).
cd "$(dirname "$0")"
COPY=${COPY:-./copy_node.sh}
read -ra free <<<"$1"; read -ra pending <<<"$2"; read -ra busy <<<"${3:-}"
declare -A running  # pid -> "src dst"
for pair in "${busy[@]}"; do
  src=${pair%%:*} dst=${pair##*:}
  # Wait for the already running copy, then the destination becomes a source.
  ( while pgrep -f "copy_node.sh $src $dst" >/dev/null; do sleep 10; done
    grep -q "rc=0" /root/.ukv12/copylog/${src}_to_${dst}.log ) & running[$!]="$src $dst"
done
start() { $COPY "$1" "$2" & running[$!]="$1 $2"; echo "$(date +%T) start $1 -> $2"; }
while ((${#pending[@]} > 0 || ${#running[@]} > 0)); do
  while ((${#free[@]} > 0 && ${#pending[@]} > 0)); do
    start "${free[0]}" "${pending[0]}"; free=("${free[@]:1}"); pending=("${pending[@]:1}")
  done
  wait -n -p done_pid; rc=$?
  read -r src dst <<<"${running[$done_pid]}"; unset "running[$done_pid]"
  if ((rc == 0)); then echo "$(date +%T) done $src -> $dst"; free+=("$src" "$dst")
  else echo "$(date +%T) FAILED $src -> $dst (rc=$rc), requeue"; free+=("$src"); pending+=("$dst"); fi
done
echo "$(date +%T) all copies done"
