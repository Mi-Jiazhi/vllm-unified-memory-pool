#!/usr/bin/env bash
# After m2_v2b, with the partial last prompt page kept warm for store
# exports: PR6 (PR4/PR5 again) and m2_v3b (m2_v3 again).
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

wait_done m2_v2b
mkdir -p PR6
UKV_DRIVER="$APC/concurrency_driver.py" bash run_pd.sh PR6 1 1 1 1 1 \
  UKV_STORE_FRESH=1 UKV_P_BLOCKS=38000 \
  UKV_CC_SCENARIOS="distinct:16:8000 multiturn:8:12000 abort:8:12000" \
  > PR6/wrapper.log 2>&1

wait_done PR6
UKV_DRIVER="$HERE/multiturn_driver.py" bash run_pd.sh m2_v3b 1 1 1 1 1 \
  UKV_STORE_FRESH=1 "UKV_MT_LENGTHS=12000 32000 44000" "UKV_MT_MODES=tools chat" \
  > m2_v3b.launch.log 2>&1
