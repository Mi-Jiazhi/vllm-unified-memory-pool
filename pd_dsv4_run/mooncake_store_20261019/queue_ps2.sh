#!/usr/bin/env bash
# §9.13, second length: a 14,500-token cut of the shared document shares about
# 14,960 tokens, between the 2048 and 4096 multiples (expected round-one hits
# 14,848 dense, 14,336 at 2048, 12,288 at 4096). PSbD, PSb2048, PSb4096.
# Starts after queue_ps.sh exits.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
APC="$HERE/../apc_restore_20261018"
cd "$HERE"

while pgrep -f 'bash queue_ps.sh' > /dev/null; do sleep 10; done

wait_free() {
  for _ in $(seq 90); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk '{s+=$1} END{print s}')
    [[ "$used" -lt 4000 ]] && break
    sleep 2
  done
  sleep 10
}

shared_prefix() {
  local name=$1
  shift
  wait_free
  mkdir -p "$name"
  UKV_DRIVER="$APC/concurrency_driver.py" bash run_pd.sh "$name" 1 1 1 1 1 \
    UKV_STORE_FRESH=1 UKV_LOOKUP_TRACE=1 UKV_CC_SEQ_SETTLE_S=6 \
    UKV_CC_PREFIX_DOC_MIN=36000 UKV_CC_SCENARIOS="prefixseq:6:14500:3000" \
    "$@" > "$name/wrapper.log" 2>&1
}

shared_prefix PSbD UNIFIED_KV_STORE_EXPORT_SPARSE_TAILS=0
shared_prefix PSb2048 VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048
shared_prefix PSb4096 VLLM_PREFIX_CACHE_RETENTION_INTERVAL=4096
