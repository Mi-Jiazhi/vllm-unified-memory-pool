#!/usr/bin/env bash
# After m2_v1: PR4 (PR3's concurrent pressure, with generated-prefix export
# and repair) and PA3 (PA2's perf workload with them), each on a fresh store.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
APC="$HERE/../apc_restore_20261018"
cd "$HERE"

wait_done() {
  until grep -q "^exit=" "$HERE/$1/run.log" 2>/dev/null; do sleep 20; done
  for _ in $(seq 90); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk '{s+=$1} END{print s}')
    [[ "$used" -lt 4000 ]] && break
    sleep 2
  done
  sleep 10
}

wait_done m2_v1
mkdir -p PR4
UKV_DRIVER="$APC/concurrency_driver.py" bash run_pd.sh PR4 1 1 1 1 1 \
  UKV_STORE_FRESH=1 UKV_P_BLOCKS=38000 \
  UKV_CC_SCENARIOS="distinct:16:8000 multiturn:8:12000 abort:8:12000" \
  > PR4/wrapper.log 2>&1

wait_done PR4
mkdir -p PA3
UKV_DRIVER="$HERE/combo_driver.py" bash run_pd.sh PA3 1 1 0 1 1 \
  UKV_STORE_FRESH=1 \
  UKV_COMBO_DRIVERS="$APC/perf_driver.py $HERE/export_driver.py" \
  UKV_PERF_OUT="$HERE/PA3/perf.jsonl" UKV_PERF_WORKLOADS="distinct:32:1:16000" \
  UKV_PERF_CONCURRENCY=8 UKV_EXPORT_LENGTHS="12000 32000 44000" \
  UKV_EXPORT_WAIT_S=60 > PA3/wrapper.log 2>&1
