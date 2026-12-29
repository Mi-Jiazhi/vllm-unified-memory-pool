#!/usr/bin/env bash
# After everything else: standalone chunk-size control for the hit-path shift.
set -u
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261018
LOG="$HERE/queue_t3_t2.log"
while pgrep -f queue_rest2.sh > /dev/null; do sleep 30; done
echo "$(date +%T) start SAc" >> "$LOG"
bash "$HERE/run_standalone.sh" SAc 0 --max-num-batched-tokens 4096 > /dev/null 2>&1
echo "$(date +%T) SAc rc=$?" >> "$LOG"
sleep 20
echo "$(date +%T) start R1c_final" >> "$LOG"
bash /dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261017/run_restore.sh R1c_final 1 1 \
  UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1 > /dev/null 2>&1
echo "$(date +%T) R1c_final rc=$?" >> "$LOG"
