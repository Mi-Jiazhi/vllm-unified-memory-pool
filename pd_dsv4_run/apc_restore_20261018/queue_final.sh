#!/usr/bin/env bash
# Final validation of the row-based restore (no consumer mirrors).
set -u
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261018
LOG="$HERE/queue_t3_t2.log"
echo "$(date +%T) start R1e_final" >> "$LOG"
bash /dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261017/run_restore.sh R1e_final 1 1 \
  UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1 > /dev/null 2>&1
echo "$(date +%T) R1e_final rc=$?" >> "$LOG"
for spec in "perf PA7 1" "perf PB4 0" "perf PA8 1" "cc CC6 1" "cc_hash CC5 1"; do
  read -r kind name restore <<< "$spec"
  sleep 15
  echo "$(date +%T) start $name" >> "$LOG"
  case "$kind" in
    perf) UKV_DRIVER="$HERE/perf_driver.py" bash "$HERE/run.sh" "$name" 1 1 1 "$restore" > /dev/null 2>&1 ;;
    cc) UKV_DRIVER="$HERE/concurrency_driver.py" bash "$HERE/run.sh" "$name" 1 1 1 1 > /dev/null 2>&1 ;;
    cc_hash) UKV_DRIVER="$HERE/concurrency_driver.py" bash "$HERE/run.sh" "$name" 1 1 1 1 \
      UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1 > /dev/null 2>&1 ;;
  esac
  echo "$(date +%T) $name rc=$?" >> "$LOG"
done
echo "$(date +%T) final queue done" >> "$LOG"
