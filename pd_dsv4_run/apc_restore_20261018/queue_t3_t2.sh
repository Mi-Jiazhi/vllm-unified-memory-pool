#!/usr/bin/env bash
# After the T1 queue: T3 robustness launches, then the T2 restore on/off ABAB.
set -u
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261018
LOG="$HERE/queue_t3_t2.log"
while pgrep -f queue_t1.sh > /dev/null || [[ ! -f "$HERE/GO_T3" ]]; do sleep 30; done
HASH="UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1"
CC="UKV_DRIVER=$HERE/concurrency_driver.py"
PERF="UKV_DRIVER=$HERE/perf_driver.py"
PRESS="UKV_DRIVER=$HERE/pressure_driver.py"
PERF_LOAD="UKV_PERF_WORKLOADS=warm:4:1:12000_distinct:48:1:16000_reuse:12:4:16000"
runs=(
  "$CC|CC1 1 1 1 1 $HASH"
  "$CC|CC2 1 1 1 1 $HASH UNIFIED_KV_ARCHIVE_TIMEOUT_S=0.03 UNIFIED_KV_APC_RESTORE_MAX_INFLIGHT=2 UKV_CC_SCENARIOS=distinct:8:16000_distinct:4:32000"
  "$CC|CC3 1 1 1 1 $HASH UKV_INJECT_RESTORE_DROP=1 PYTHONPATH=$HERE/inject_drop_page:/dockerdata/vllm-unified-memory-pool UKV_CC_SCENARIOS=distinct:4:12000_distinct:2:32000"
  "$PRESS|PR_C0 0 1 0 0 UKV_P_BLOCKS=38000 UKV_PR_FILLERS=0_1_2_3_4_5_6"
  "$PRESS|PR_R1 1 1 1 1 UKV_P_BLOCKS=38000 UKV_PR_FILLERS=0_1_2_3_4_5_6"
  "$PRESS|PR_R2 1 1 0 1 UKV_P_BLOCKS=38000 UKV_PR_FILLERS=0_1_2_3_4_5_6"
  "$PERF|PA1 1 1 1 1 $PERF_LOAD"
  "$PERF|PB1 1 1 1 0 $PERF_LOAD"
  "$PERF|PA2 1 1 1 1 $PERF_LOAD"
  "$PERF|PB2 1 1 1 0 $PERF_LOAD"
)
for spec in "${runs[@]}"; do
  driver="${spec%%|*}"
  read -r -a args <<< "${spec#*|}"
  # Scenario/workload lists use "_" so they survive word splitting.
  for i in "${!args[@]}"; do
    case "${args[$i]}" in
      UKV_CC_SCENARIOS=*|UKV_PERF_WORKLOADS=*|UKV_PR_FILLERS=*)
        value="${args[$i]#*=}"
        args[$i]="${args[$i]%%=*}=${value//_/ }" ;;
    esac
  done
  echo "$(date +%T) start ${args[*]}" >> "$LOG"
  env "$driver" bash "$HERE/run.sh" "${args[@]}" > /dev/null 2>&1
  echo "$(date +%T) ${args[0]} rc=$?" >> "$LOG"
  sleep 15
done
echo "$(date +%T) queue done" >> "$LOG"
