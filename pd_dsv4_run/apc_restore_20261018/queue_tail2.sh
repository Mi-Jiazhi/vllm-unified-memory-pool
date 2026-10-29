#!/usr/bin/env bash
# Restore-on perf launches with the archive drain fix, after queue_tail.
set -u
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261018
LOG="$HERE/queue_t3_t2.log"
while pgrep -f queue_tail.sh > /dev/null; do sleep 30; done
for name in PA3 PA4; do
  sleep 15
  echo "$(date +%T) start $name" >> "$LOG"
  UKV_DRIVER="$HERE/perf_driver.py" bash "$HERE/run.sh" "$name" 1 1 1 1 > /dev/null 2>&1
  echo "$(date +%T) $name rc=$?" >> "$LOG"
done
