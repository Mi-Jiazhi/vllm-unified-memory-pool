#!/usr/bin/env bash
# After PR2: PA2 (store on, chunk-0 lookup probe) and PB2 (store off) for a
# second A/B pair on the distinct workload.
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

run_perf() {
  local name="$1" store="$2" wait_s="$3"
  mkdir -p "$name"
  [[ "$store" == "1" ]] && bash master.sh "$HERE/$name/store" "64 GB" rdma
  UKV_DRIVER="$HERE/combo_driver.py" bash run_pd.sh "$name" 1 1 0 1 "$store" \
    UKV_COMBO_DRIVERS="$APC/perf_driver.py $HERE/export_driver.py" \
    UKV_PERF_OUT="$HERE/$name/perf.jsonl" UKV_PERF_WORKLOADS="distinct:32:1:16000" \
    UKV_PERF_CONCURRENCY=8 UKV_EXPORT_LENGTHS="12000 32000 44000" \
    UKV_EXPORT_WAIT_S="$wait_s" > "$name/wrapper.log" 2>&1
}

wait_done PR2
run_perf PA2 1 60
wait_done PA2
run_perf PB2 0 0
