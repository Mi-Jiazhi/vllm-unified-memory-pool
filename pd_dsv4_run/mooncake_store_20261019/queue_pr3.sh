#!/usr/bin/env bash
# After PB2: concurrent traffic under producer memory pressure with C4A
# permutation on, to measure how often a warm page's block is reallocated
# before the restore commits (export skipped).
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
APC="$HERE/../apc_restore_20261018"
cd "$HERE"
until grep -q "^exit=" "$HERE/PB2/run.log" 2>/dev/null; do sleep 20; done
for _ in $(seq 90); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
    | awk '{s+=$1} END{print s}')
  [[ "$used" -lt 4000 ]] && break
  sleep 2
done
sleep 10
mkdir -p PR3
bash master.sh "$HERE/PR3/store" "64 GB" rdma
UKV_DRIVER="$APC/concurrency_driver.py" bash run_pd.sh PR3 1 1 1 1 1 \
  UKV_P_BLOCKS=38000 \
  UKV_CC_SCENARIOS="distinct:16:8000 multiturn:8:12000 abort:8:12000" \
  > PR3/wrapper.log 2>&1
