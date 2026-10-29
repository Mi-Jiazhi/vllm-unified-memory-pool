#!/usr/bin/env bash
# After m2_v2, with unfilled exports naming their first page without a
# source: m2_v3 (m2_v1's 12K tools conversation, whose exports were unfilled)
# and PR5 (PR4 again).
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

wait_done m2_v2
UKV_DRIVER="$HERE/multiturn_driver.py" bash run_pd.sh m2_v3 1 1 1 1 1 \
  UKV_STORE_FRESH=1 "UKV_MT_LENGTHS=12000" "UKV_MT_MODES=tools chat" \
  > m2_v3.launch.log 2>&1

wait_done m2_v3
mkdir -p PR5
UKV_DRIVER="$APC/concurrency_driver.py" bash run_pd.sh PR5 1 1 1 1 1 \
  UKV_STORE_FRESH=1 UKV_P_BLOCKS=38000 \
  UKV_CC_SCENARIOS="distinct:16:8000 multiturn:8:12000 abort:8:12000" \
  > PR5/wrapper.log 2>&1
