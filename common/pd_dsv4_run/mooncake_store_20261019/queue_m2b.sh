#!/usr/bin/env bash
# m2_v0: m2_v1 without generated-token export (turn 2 reuses only turn 1's
# prompt), to calibrate turn-2 output agreement. m2_v2: chat turns with page
# hashes, so store-loaded prompt pages can be compared with turn 1's.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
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
UKV_DRIVER="$HERE/multiturn_driver.py" bash run_pd.sh m2_v0 1 1 1 1 1 \
  UKV_STORE_FRESH=1 UNIFIED_KV_STORE_GENERATED=0 \
  "UKV_MT_LENGTHS=12000 32000 44000" "UKV_MT_MODES=chat tools" \
  > m2_v0.launch.log 2>&1

wait_free
UKV_DRIVER="$HERE/multiturn_driver.py" bash run_pd.sh m2_v2 1 1 1 1 1 \
  UKV_STORE_FRESH=1 UNIFIED_KV_PAGE_HASH_ALL=1 \
  "UKV_MT_LENGTHS=12000 32000 44000" "UKV_MT_MODES=chat" UKV_MT_RECOMPUTE=0 \
  > m2_v2.launch.log 2>&1
