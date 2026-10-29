#!/usr/bin/env bash
# §9.13: the pressure load of EV8 with no retention variable set, so the new
# store-export default (a window tail every 4096 tokens) applies: RTdef.
# Starts after queue_ps2.sh exits.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
APC="$HERE/../apc_restore_20261018"
cd "$HERE"

while pgrep -f 'bash queue_ps2.sh' > /dev/null; do sleep 10; done
for _ in $(seq 90); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
    | awk '{s+=$1} END{print s}')
  [[ "$used" -lt 4000 ]] && break
  sleep 2
done
sleep 10
mkdir -p RTdef
UKV_DRIVER="$APC/concurrency_driver.py" bash run_pd.sh RTdef 1 1 1 1 1 \
  UKV_STORE_FRESH=1 UKV_P_BLOCKS=38000 UKV_EVICT_TRACE=1 UKV_LOOKUP_TRACE=light \
  UKV_CC_SCENARIOS="distinct:16:8000 multiturn:8:12000 abort:8:12000 shared:8:16000" \
  > RTdef/wrapper.log 2>&1
