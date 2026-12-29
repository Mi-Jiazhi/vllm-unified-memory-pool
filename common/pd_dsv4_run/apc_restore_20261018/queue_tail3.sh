#!/usr/bin/env bash
# A/B/A with both D-side terminal fixes, after queue_tail2.
set -u
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261018
LOG="$HERE/queue_t3_t2.log"
# (queue_tail2 already finished)
for spec in "PA5 1" "PB3 0" "PA6 1"; do
  read -r name restore <<< "$spec"
  sleep 15
  echo "$(date +%T) start $name" >> "$LOG"
  UKV_DRIVER="$HERE/perf_driver.py" bash "$HERE/run.sh" "$name" 1 1 1 "$restore" > /dev/null 2>&1
  echo "$(date +%T) $name rc=$?" >> "$LOG"
done
