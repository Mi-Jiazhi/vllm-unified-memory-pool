#!/usr/bin/env bash
# After PA: PB (store off baseline), then memory pressure with the store,
# C4A permutation off (PR1) and on (PR2).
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

wait_done PA
mkdir -p PB
UKV_DRIVER="$HERE/combo_driver.py" bash run_pd.sh PB 1 1 0 1 0 \
  UKV_COMBO_DRIVERS="$APC/perf_driver.py $HERE/export_driver.py" \
  UKV_PERF_OUT="$HERE/PB/perf.jsonl" UKV_PERF_WORKLOADS="distinct:32:1:16000" \
  UKV_PERF_CONCURRENCY=8 UKV_EXPORT_LENGTHS="12000 32000 44000" \
  UKV_EXPORT_WAIT_S=0 > PB/wrapper.log 2>&1

for spec in PR1:0 PR2:1; do
  name="${spec%%:*}"; permute="${spec##*:}"
  wait_done "$([[ $name == PR1 ]] && echo PB || echo PR1)"
  mkdir -p "$name"
  bash master.sh "$HERE/$name/store" "64 GB" rdma
  UKV_DRIVER="$HERE/pressure_store_driver.py" bash run_pd.sh "$name" 1 1 \
    "$permute" 1 1 UKV_P_BLOCKS=38000 UKV_PR_FILLERS="0 3 5" \
    UKV_PR_LENGTH=20000 > "$name/wrapper.log" 2>&1
done
