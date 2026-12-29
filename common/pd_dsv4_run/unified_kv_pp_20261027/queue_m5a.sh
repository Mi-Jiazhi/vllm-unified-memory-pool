#!/usr/bin/env bash
# M5a (PLAN_unified_kv_pipeline_parallel.md §7.2): the 31-layer half of
# DeepSeek V4 Pro on one host, P on GPU 0-3 and D on GPU 4-7, each TP4 + EP,
# PP=1, from the frozen headpp0 tree.
# Usage: queue_m5a.sh CASE...   (M5a_1: plain NIXL P/D; M5a_2: Unified KV
#        conserve pool, no store; M5a_3*: the store smokes)
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027
ROOT=/dockerdata/vllm-unified-memory-pool
APC=$ROOT/pd_dsv4_run/apc_restore_20261018
MS=$ROOT/pd_dsv4_run/mooncake_store_20261019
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

PRO=(UKV_TREE=/dockerdata/agentx_repro/trees/headpp0 UKV_MODEL_KIND=pro
  UNIFIED_KV_PD_MODEL=/dockerdata/models/DeepSeek-V4-Pro-L31
  UKV_MAX_NUM_SEQS=64 UKV_D_CAPTURE=64
  UKV_P_GPU_MEM_UTIL=0.92 UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.9)
# The half model's output has no meaning: fixed output lengths everywhere.
ACC=(UKV_ACC_LENGTHS="12000 32000 44000" UKV_ACC_MAX_TOKENS=128 UKV_ACC_IGNORE_EOS=1)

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

# Accuracy (3 prompts, twice each), then single-stream TTFT / TPOT, then 32
# distinct 16K prompts at 16 clients for prefill throughput.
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

for c in "$@"; do
  case "$c" in
    # plain NIXL P/D
    M5a_1*) run "$c" 0 0 0 0 0 "${PRO[@]}" "${ACC[@]}" "${COMBO[@]}" \
      UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl ;;
    # Unified KV conserve pool + producer APC + restore, no store
    M5a_2s*) run "$c" 1 1 1 1 0 "${PRO[@]}" "${STRESS[@]}" ;;
    M5a_2*) run "$c" 1 1 1 1 0 "${PRO[@]}" "${ACC[@]}" "${COMBO[@]}" \
      UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl ;;
    # + Mooncake store: S1 byte check, gate-off counterexample, mid-prompt fork
    M5a_3S1*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${STORE[@]}" "${SHA[@]}" \
      UKV_DRIVER=$MS/export_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" \
      UKV_EXPORT_MAX_TOKENS=128 ;;
    M5a_3S5b*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${STORE[@]}" "${SHA[@]}" \
      UKV_DRIVER=$MS/export_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" \
      "${GATE_LOAD[@]}" UKV_INJECT_HANDOFF_GATE_OFF=1 ;;
    M5a_3MF*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${STORE[@]}" \
      UKV_DRIVER=$MS/midfork_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" "${MIDFORK[@]}" ;;
    *) echo "unknown case $c" ;;
  esac
done
echo "$(date -Is) queue done"
