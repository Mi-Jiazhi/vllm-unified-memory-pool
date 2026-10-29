#!/usr/bin/env bash
# Pro shape x PP on one host: the 31-layer half of DeepSeek V4 Pro (the M5a
# model) with P and D each PP2 x TP2 + EP (P GPU 0-3, D GPU 4-7), from the
# frozen headpp4 tree. Each GPU still holds about 101 GiB of weights.
# Usage: queue_m5p.sh CASE...
#   M5p_1   plain NIXL P/D: accuracy + single / distinct perf
#   M5p_2   Unified KV conserve pool, no store: the same
#   M5p_3S1 / M5p_3S5b / M5p_3MF   + Mooncake store: byte check, gate-off
#           counterexample, mid-prompt fork
#   M5p_2s  Unified KV, 30 min stress, with the PP broadcast trace
# The host is shared: a case starts only after every GPU has been idle for
# IDLE_SECONDS in a row, and the queue never starts on busy GPUs.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027
ROOT=/dockerdata/vllm-unified-memory-pool
APC=$ROOT/pd_dsv4_run/apc_restore_20261018
MS=$ROOT/pd_dsv4_run/mooncake_store_20261019
IDLE_SECONDS=${IDLE_SECONDS:-600}
cd "$HERE"

wait_idle() {
  local idle=0
  while [[ "$idle" -lt "$IDLE_SECONDS" ]]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk '{s+=$1} END{print s}')
    if [[ "$used" -lt 4000 ]] && ! pgrep -f "vllm.entrypoints|vllm serve" >/dev/null; then
      idle=$((idle + 10))
    else
      idle=0
    fi
    sleep 10
  done
}

PRO=(UKV_TREE=/dockerdata/agentx_repro/trees/headpp4 UKV_MODEL_KIND=pro
  UNIFIED_KV_PD_MODEL=/dockerdata/models/DeepSeek-V4-Pro-L31
  UKV_MAX_NUM_SEQS=64 UKV_D_CAPTURE=64
  UKV_P_GPU_MEM_UTIL=0.92 UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.9
  UKV_P_PP=2 UKV_P_TP=2 UKV_D_PP=2 UKV_D_TP=2)
UKV_PP=(UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1 UNIFIED_KV_WARM_RELEASE_TRACE=1)
# The half model's output has no meaning: fixed output lengths everywhere.
ACC=(UKV_ACC_LENGTHS="12000 32000 44000" UKV_ACC_MAX_TOKENS=128 UKV_ACC_IGNORE_EOS=1)
COMBO=(UKV_DRIVER=$MS/combo_driver.py
  "UKV_COMBO_DRIVERS=$APC/accuracy_driver.py $APC/perf_driver.py"
  "UKV_PERF_WORKLOADS=single:4:1:16000:1 distinct:32:1:16000:16"
  UKV_PERF_MAX_TOKENS=256)
STRESS=(UKV_DRIVER=$HERE/stress_driver.py UKV_STRESS_SECONDS=1800
  UKV_STRESS_CONCURRENCY=32 RUN_TIMEOUT=4200)
SHA=(UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1)
STORE=(UKV_STORE_FRESH=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 UKV_EXPORT_IGNORE_EOS=1)
GATE_LOAD=(UKV_EXPORT_LENGTHS=44000 "UKV_EXPORT_PHASES=miss reset store"
  UKV_EXPORT_MAX_TOKENS=2048 UKV_INJECT_HANDOFF_PUT_DELAY_MS=15000)
MIDFORK=(UKV_MF_LENGTH=44000 UKV_MF_FORK=21000 UKV_MF_DOCS=2)

run() {
  local name=$1
  shift
  echo "$(date -Is) waiting for ${IDLE_SECONDS}s of idle GPUs before $name"
  wait_idle
  rm -rf "runs/$name"
  mkdir -p "runs/$name"
  echo "$(date -Is) start $name"
  bash case.sh "$name" "$@" > "runs/$name.wrapper.log" 2>&1
  echo "$(date -Is) end $name exit=$?"
  dmesg -T 2>/dev/null | grep -E "Xid" | tail -5 > "runs/$name/xid_tail.txt"
}

for c in "$@"; do
  case "$c" in
    M5p_1*) run "$c" 0 0 0 0 0 "${PRO[@]}" "${ACC[@]}" "${COMBO[@]}" \
      UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl ;;
    M5p_2s*) run "$c" 1 1 1 1 0 "${PRO[@]}" "${UKV_PP[@]}" "${STRESS[@]}" \
      UKV_SYNC_TRACE=producer UKV_SYNC_TRACE_PHASES=none \
      "UKV_PP_BCAST_TRACE=$HERE/runs/$c/ppb"
      "$ROOT/.venv/bin/python" pp_bcast_pairs.py "runs/$c/ppb" \
        > "runs/$c/ppb_pairs.txt" 2>&1 ;;
    M5p_2*) run "$c" 1 1 1 1 0 "${PRO[@]}" "${UKV_PP[@]}" "${ACC[@]}" "${COMBO[@]}" \
      UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl ;;
    M5p_3S1*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${UKV_PP[@]}" "${STORE[@]}" "${SHA[@]}" \
      UKV_DRIVER=$MS/export_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" \
      UKV_EXPORT_MAX_TOKENS=128 ;;
    M5p_3S5b*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${UKV_PP[@]}" "${STORE[@]}" "${SHA[@]}" \
      UKV_DRIVER=$MS/export_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" \
      "${GATE_LOAD[@]}" UKV_INJECT_HANDOFF_GATE_OFF=1 ;;
    M5p_3MF*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${UKV_PP[@]}" "${STORE[@]}" \
      UKV_DRIVER=$MS/midfork_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" "${MIDFORK[@]}" ;;
    *) echo "unknown case $c" ;;
  esac
done
echo "$(date -Is) queue done"
