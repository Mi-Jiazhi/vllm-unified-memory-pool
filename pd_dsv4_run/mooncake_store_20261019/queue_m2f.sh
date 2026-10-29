#!/usr/bin/env bash
# Generated exports share the original's prompt pages: PA5 (PA4's perf
# workload), PR8 (PR7's pressure) and m2_v4 (m2_v1's conversations, with put /
# get SHAs), each on a fresh store.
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

wait_free
mkdir -p PA5
UKV_DRIVER="$HERE/combo_driver.py" bash run_pd.sh PA5 1 1 0 1 1 \
  UKV_STORE_FRESH=1 \
  UKV_COMBO_DRIVERS="$APC/perf_driver.py $HERE/export_driver.py" \
  UKV_PERF_OUT="$HERE/PA5/perf.jsonl" UKV_PERF_WORKLOADS="distinct:32:1:16000" \
  UKV_PERF_CONCURRENCY=8 UKV_EXPORT_LENGTHS="12000 32000 44000" \
  UKV_EXPORT_WAIT_S=60 > PA5/wrapper.log 2>&1

wait_free
mkdir -p PR8
UKV_DRIVER="$APC/concurrency_driver.py" bash run_pd.sh PR8 1 1 1 1 1 \
  UKV_STORE_FRESH=1 UKV_P_BLOCKS=38000 \
  UKV_CC_SCENARIOS="distinct:16:8000 multiturn:8:12000 abort:8:12000" \
  > PR8/wrapper.log 2>&1

wait_free
UKV_DRIVER="$HERE/multiturn_driver.py" bash run_pd.sh m2_v4 1 1 1 1 1 \
  UKV_STORE_FRESH=1 "UKV_MC_SHA=$HERE/m2_v4/sha" \
  "UKV_MT_LENGTHS=12000 32000 44000" "UKV_MT_MODES=chat thinking tools" \
  > m2_v4.launch.log 2>&1
