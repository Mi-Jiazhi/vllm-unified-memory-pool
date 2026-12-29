#!/usr/bin/env bash
# After PR5: m2_v2b, m2_v2 with page hashing actually on (PAGE_HASH_ALL only
# widens UNIFIED_KV_PAGE_HASH).
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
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

wait_done PR5
UKV_DRIVER="$HERE/multiturn_driver.py" bash run_pd.sh m2_v2b 1 1 1 1 1 \
  UKV_STORE_FRESH=1 UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1 \
  "UKV_MT_LENGTHS=12000 32000 44000" "UKV_MT_MODES=chat" UKV_MT_RECOMPUTE=0 \
  > m2_v2b.launch.log 2>&1
