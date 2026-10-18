#!/usr/bin/env bash
# Localize the restore-on TPOT cost.
set -u
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261018
LOG="$HERE/queue_t3_t2.log"
for spec in "PX1 1 0 1 1" "PX2 1 1 1 1 UNIFIED_KV_APC_RESTORE_TIMEOUT_S=0.05"; do
  read -r -a args <<< "$spec"
  sleep 10
  echo "$(date +%T) start ${args[*]}" >> "$LOG"
  UKV_DRIVER="$HERE/perf_driver.py" bash "$HERE/run.sh" "${args[@]}" > /dev/null 2>&1
  echo "$(date +%T) ${args[0]} rc=$?" >> "$LOG"
done
