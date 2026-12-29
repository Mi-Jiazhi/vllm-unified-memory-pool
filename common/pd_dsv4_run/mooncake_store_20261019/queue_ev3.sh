#!/usr/bin/env bash
# Store-export producers default to replay-boundary window tails, and a prompt
# ending on a boundary keeps the tail at its end: EV8 and EV9 (pressure, as
# EV5), m2_v8 (conversations, put / get SHAs, as m2_v7), PA12 (perf, as PA11).
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
APC="$HERE/../apc_restore_20261018"
cd "$HERE"

wait_free() {
  for _ in $(seq 90); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk '{s+=$1} END{print s}')
    [[ "$used" -lt 4000 ]] && break
    sleep 2
  done
  sleep 10
}

pressure() {
  wait_free
  mkdir -p "$1"
  UKV_DRIVER="$APC/concurrency_driver.py" bash run_pd.sh "$1" 1 1 1 1 1 \
    UKV_STORE_FRESH=1 UKV_P_BLOCKS=38000 UKV_EVICT_TRACE=1 UKV_LOOKUP_TRACE=light \
    UKV_CC_SCENARIOS="distinct:16:8000 multiturn:8:12000 abort:8:12000 shared:8:16000" \
    > "$1/wrapper.log" 2>&1
}

pressure EV8

wait_free
UKV_DRIVER="$HERE/multiturn_driver.py" bash run_pd.sh m2_v8 1 1 1 1 1 \
  UKV_STORE_FRESH=1 "UKV_MC_SHA=$HERE/m2_v8/sha" \
  "UKV_MT_LENGTHS=12000 32000 44000" "UKV_MT_MODES=chat thinking tools" \
  > m2_v8.launch.log 2>&1

pressure EV9

wait_free
mkdir -p PA12
UKV_DRIVER="$HERE/combo_driver.py" bash run_pd.sh PA12 1 1 0 1 1 \
  UKV_STORE_FRESH=1 \
  UKV_COMBO_DRIVERS="$APC/perf_driver.py $HERE/export_driver.py" \
  UKV_PERF_OUT="$HERE/PA12/perf.jsonl" UKV_PERF_WORKLOADS="distinct:32:1:16000" \
  UKV_PERF_CONCURRENCY=8 UKV_EXPORT_LENGTHS="12000 32000 44000" \
  UKV_EXPORT_WAIT_S=60 > PA12/wrapper.log 2>&1
