#!/usr/bin/env bash
# §9.13: sequential requests sharing a document, no memory pressure: six
# prompts of one 12K-token document (taken from those of at least 36K tokens,
# which no other scenario uses) plus a different 3K-token document each, sent
# one after another with a settle so the previous request's blocks are free.
# PSD dense, PS0, PS2048, PS4096. Starts after queue_tail_rt.sh exits.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
APC="$HERE/../apc_restore_20261018"
cd "$HERE"

while pgrep -f 'bash queue_tail_rt.sh' > /dev/null; do sleep 10; done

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
    UKV_CC_PREFIX_DOC_MIN=36000 UKV_CC_SCENARIOS="prefixseq:6:12000:3000" \
    "$@" > "$name/wrapper.log" 2>&1
}

shared_prefix PSD UNIFIED_KV_STORE_EXPORT_SPARSE_TAILS=0
shared_prefix PS0
shared_prefix PS2048 VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048
shared_prefix PS4096 VLLM_PREFIX_CACHE_RETENTION_INTERVAL=4096
