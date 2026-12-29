#!/usr/bin/env bash
# §9.12: (1) the partial last prompt page, restore-only deployment: TREF (every
# page warm), TAILC (last page not forced warm, the old default), TAILW (forced,
# the new default), accuracy driver with the consumer's steady miss trace and
# UKV_TAIL_TRACE; PBW / PBC (perf, as PB2). (2) window-tail retention under
# the pressure load plus sequential requests sharing a document: RTD (dense),
# RT0, RT2048, RT4096.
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

accuracy() {
  local name=$1
  shift
  wait_free
  mkdir -p "$name"
  UKV_DRIVER="$APC/accuracy_driver.py" bash run_pd.sh "$name" 1 1 1 1 0 \
    UNIFIED_KV_MISS_TRACE_STEADY=1 "UNIFIED_KV_MISS_TRACE_STEPS=*" \
    UNIFIED_KV_MISS_TRACE_LAYERS=2,16,42 UNIFIED_KV_MISS_TRACE_MIN_BS=1 \
    "UNIFIED_KV_MISS_TRACE_FILE=$HERE/$name/miss_trace.jsonl" UKV_TAIL_TRACE=1 \
    "$@" > "$name/wrapper.log" 2>&1
}

perf() {
  local name=$1
  shift
  wait_free
  mkdir -p "$name"
  UKV_DRIVER="$HERE/combo_driver.py" bash run_pd.sh "$name" 1 1 0 1 0 \
    UKV_COMBO_DRIVERS="$APC/perf_driver.py $HERE/export_driver.py" \
    UKV_PERF_OUT="$HERE/$name/perf.jsonl" UKV_PERF_WORKLOADS="distinct:32:1:16000" \
    UKV_PERF_CONCURRENCY=8 UKV_EXPORT_LENGTHS="12000 32000 44000" \
    UKV_EXPORT_WAIT_S=0 "$@" > "$name/wrapper.log" 2>&1
}

retention() {
  local name=$1
  shift
  wait_free
  mkdir -p "$name"
  UKV_DRIVER="$APC/concurrency_driver.py" bash run_pd.sh "$name" 1 1 1 1 1 \
    UKV_STORE_FRESH=1 UKV_P_BLOCKS=38000 UKV_EVICT_TRACE=1 UKV_LOOKUP_TRACE=light \
    UKV_CC_SCENARIOS="distinct:16:8000 multiturn:8:12000 abort:8:12000 prefixseq:6:12000:3000" \
    "$@" > "$name/wrapper.log" 2>&1
}

accuracy TREF UNIFIED_KV_RESIDENT_PAGE_RATIO=1.0
accuracy TAILC UKV_FORCE_TAIL_COLD=1
accuracy TAILW
perf PBW
perf PBC UKV_FORCE_TAIL_COLD=1
retention RTD UNIFIED_KV_STORE_EXPORT_SPARSE_TAILS=0
retention RT0
retention RT2048 VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048
retention RT4096 VLLM_PREFIX_CACHE_RETENTION_INTERVAL=4096
