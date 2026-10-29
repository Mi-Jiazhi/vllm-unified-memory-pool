#!/usr/bin/env bash
# Window tails only at replay boundaries (VLLM_PREFIX_CACHE_RETENTION_INTERVAL=0)
# against the dense default, same pressure load plus a shared-document round
# at the end (its hits land on intermediate boundaries): EV5, EV6 sparse, EV7
# dense. Starts after queue_ev.sh exits.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
APC="$HERE/../apc_restore_20261018"
cd "$HERE"

while pgrep -f 'bash queue_ev.sh' > /dev/null; do sleep 10; done

wait_free() {
  for _ in $(seq 90); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk '{s+=$1} END{print s}')
    [[ "$used" -lt 4000 ]] && break
    sleep 2
  done
  sleep 10
}

for spec in EV5:0 EV7:dense EV6:0; do
  name=${spec%%:*}
  retention=${spec##*:}
  extra=()
  [[ "$retention" != "dense" ]] && extra=(VLLM_PREFIX_CACHE_RETENTION_INTERVAL="$retention")
  wait_free
  mkdir -p "$name"
  echo "retention=$retention" > "$name/retention.txt"
  UKV_DRIVER="$APC/concurrency_driver.py" bash run_pd.sh "$name" 1 1 1 1 1 \
    UKV_STORE_FRESH=1 UKV_P_BLOCKS=38000 UKV_EVICT_TRACE=1 UKV_LOOKUP_TRACE=light \
    UKV_CC_SCENARIOS="distinct:16:8000 multiturn:8:12000 abort:8:12000 shared:8:16000" \
    ${extra[@]+"${extra[@]}"} > "$name/wrapper.log" 2>&1
done
