#!/usr/bin/env bash
set -u
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261018
LOG="$HERE/queue_t3_t2.log"
echo "$(date +%T) start PX3 (no consumer mirrors)" >> "$LOG"
UKV_DRIVER="$HERE/perf_driver.py" bash "$HERE/run.sh" PX3 1 1 1 1 UKV_INJECT_NO_MIRROR=1 \
  PYTHONPATH="$HERE/inject_no_mirror:/dockerdata/vllm-unified-memory-pool" > /dev/null 2>&1
echo "$(date +%T) PX3 rc=$?" >> "$LOG"
