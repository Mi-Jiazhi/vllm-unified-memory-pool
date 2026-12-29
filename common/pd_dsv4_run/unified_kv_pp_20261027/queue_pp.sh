#!/usr/bin/env bash
# M1-M3 (PLAN_unified_kv_pipeline_parallel.md §7.1): DeepSeek V4 Flash on one
# host, P on GPU 0-3 and D on GPU 4-7, each PP2 x TP2 (the *_pp1 cases are the
# same deployment at PP1 x TP4 for reference).
# Usage: UKV_TREE=<frozen tree> queue_pp.sh CASE...
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027
ROOT=/dockerdata/vllm-unified-memory-pool
APC=$ROOT/pd_dsv4_run/apc_restore_20261018
MS=$ROOT/pd_dsv4_run/mooncake_store_20261019
TREE=${UKV_TREE:?set UKV_TREE to a frozen tree}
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

PP2=(UKV_P_PP=2 UKV_P_TP=2 UKV_D_PP=2 UKV_D_TP=2)
PP1=(UKV_P_PP=1 UKV_P_TP=4 UKV_D_PP=1 UKV_D_TP=4)
COMMON=("UKV_TREE=$TREE" UKV_MAX_NUM_SEQS=128 UKV_D_CAPTURE=128)
ACC=(UKV_DRIVER=$APC/accuracy_driver.py "UKV_ACC_LENGTHS=12000 32000 44000"
  UKV_ACC_MAX_TOKENS=128)
# Accuracy, then single-stream and 16-client throughput.
PERF=(UKV_DRIVER=$MS/combo_driver.py
  "UKV_COMBO_DRIVERS=$APC/accuracy_driver.py $APC/perf_driver.py"
  "UKV_ACC_LENGTHS=12000 32000 44000" UKV_ACC_MAX_TOKENS=128
  "UKV_PERF_WORKLOADS=single:4:1:16000:1 distinct:32:1:16000:16"
  UKV_PERF_MAX_TOKENS=256)
STRESS=(UKV_DRIVER=$HERE/stress_driver.py UKV_STRESS_SECONDS=1800
  UKV_STRESS_CONCURRENCY=32 RUN_TIMEOUT=4200)
# The pipeline-stage host identity proves stage-by-stage pairing; the trace
# logs the worker ranks behind every warm release.
DEBUG_ID=(UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1 UNIFIED_KV_WARM_RELEASE_TRACE=1)
SHA=(UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1)
MIDFORK=(UKV_MF_LENGTH=44000 UKV_MF_FORK=21000 UKV_MF_DOCS=2)
# Handoff export under a 3 s injected put delay (PLAN_store_export_at_handoff
# §7.1 S5): the gate keeps writebacks off the pages being copied.
GATE_LOAD=(UKV_EXPORT_LENGTHS=44000 "UKV_EXPORT_PHASES=miss reset store"
  UKV_EXPORT_MAX_TOKENS=512 UKV_INJECT_HANDOFF_PUT_DELAY_MS=3000)

run() {
  local name=$1
  shift
  wait_free
  rm -rf "runs/$name"
  mkdir -p "runs/$name"
  echo "$(date -Is) start $name"
  bash case.sh "$name" "$@" > "runs/$name.wrapper.log" 2>&1
  echo "$(date -Is) end $name exit=$?"
}

for c in "$@"; do
  case "$c" in
    # M1: plain NIXL P/D (Unified KV off)
    M1_pp1*) run "$c" 0 0 0 0 0 "${COMMON[@]}" "${PP1[@]}" "${PERF[@]}" \
      UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl ;;
    M1_pp2*) run "$c" 0 0 0 0 0 "${COMMON[@]}" "${PP2[@]}" "${PERF[@]}" \
      UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl ;;
    # M2: Unified KV conserve pool + producer APC + restore, no store
    M2_pp1*) run "$c" 1 1 1 1 0 "${COMMON[@]}" "${PP1[@]}" "${PERF[@]}" \
      UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl ;;
    M2_pp2*) run "$c" 1 1 1 1 0 "${COMMON[@]}" "${PP2[@]}" "${DEBUG_ID[@]}" \
      "${PERF[@]}" UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl ;;
    # Counterexample: D asks for the other stage's producer workers.
    M2_cross*) run "$c" 1 1 1 1 0 "${COMMON[@]}" "${PP2[@]}" "${DEBUG_ID[@]}" \
      "${ACC[@]}" UNIFIED_KV_DEBUG_CROSS_PP_PAIRING=1 \
      UNIFIED_KV_PD_PEER_FETCH_WARMUP_TIMEOUT=120 RUN_TIMEOUT=1500 ;;
    M2_stress*) run "$c" 1 1 1 1 0 "${COMMON[@]}" "${PP2[@]}" "${DEBUG_ID[@]}" \
      "${STRESS[@]}" ;;
    # M3: + Mooncake store (handoff export, checkpoint step writes)
    M3_S1*) run "$c" 1 1 1 1 1 "${COMMON[@]}" "${PP2[@]}" "${DEBUG_ID[@]}" \
      UKV_STORE_FRESH=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 \
      UKV_DRIVER=$MS/export_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" "${SHA[@]}" ;;
    # Counterexample: the gate off lets writebacks rewrite pages mid-copy.
    M3_S5b*) run "$c" 1 1 1 1 1 "${COMMON[@]}" "${PP2[@]}" "${DEBUG_ID[@]}" \
      UKV_STORE_FRESH=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 \
      UKV_DRIVER=$MS/export_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" "${SHA[@]}" \
      "${GATE_LOAD[@]}" UKV_INJECT_HANDOFF_GATE_OFF=1 ;;
    M3_MF*) run "$c" 1 1 1 1 1 "${COMMON[@]}" "${PP2[@]}" "${DEBUG_ID[@]}" \
      UKV_STORE_FRESH=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 \
      UKV_DRIVER=$MS/midfork_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" "${MIDFORK[@]}" ;;
    *) echo "unknown case $c" ;;
  esac
done
echo "$(date -Is) queue done"
