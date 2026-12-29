#!/usr/bin/env bash
# Who evicts round-one prompt keys under pressure (§9.9 step 1): the PR3 load
# with UKV_EVICT_TRACE=1 and the light lookup trace, alternating the current
# forced-warm partial tail (EV1, EV3) with UKV_FORCE_TAIL_COLD=1 (EV2, EV4).
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
APC="$HERE/../apc_restore_20261018"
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

for spec in EV1:0 EV2:1 EV3:0 EV4:1; do
  name=${spec%%:*}
  cold=${spec##*:}
  extra=()
  [[ "$cold" == "1" ]] && extra=(UKV_FORCE_TAIL_COLD=1)
  wait_free
  mkdir -p "$name"
  UKV_DRIVER="$APC/concurrency_driver.py" bash run_pd.sh "$name" 1 1 1 1 1 \
    UKV_STORE_FRESH=1 UKV_P_BLOCKS=38000 UKV_EVICT_TRACE=1 UKV_LOOKUP_TRACE=light \
    UKV_CC_SCENARIOS="distinct:16:8000 multiturn:8:12000 abort:8:12000" \
    ${extra[@]+"${extra[@]}"} > "$name/wrapper.log" 2>&1
done
