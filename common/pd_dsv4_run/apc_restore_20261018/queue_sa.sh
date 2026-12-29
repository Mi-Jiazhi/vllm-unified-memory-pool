#!/usr/bin/env bash
# After T1: standalone prefix-hit control (cache on, then off), then release
# the T3/T2 queue.
set -u
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261018
LOG="$HERE/queue_sa.log"
while pgrep -f queue_t1.sh > /dev/null; do sleep 30; done
for spec in "SA1 1" "SA0 0"; do
  read -r name pc <<< "$spec"
  echo "$(date +%T) start $name" >> "$LOG"
  bash "$HERE/run_standalone.sh" "$name" "$pc" > /dev/null 2>&1
  echo "$(date +%T) $name rc=$?" >> "$LOG"
  sleep 20
done
touch "$HERE/GO_T3"
echo "$(date +%T) released T3" >> "$LOG"
