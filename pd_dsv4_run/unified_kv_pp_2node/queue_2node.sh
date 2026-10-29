#!/usr/bin/env bash
# Two-node cases of PLAN_unified_kv_pp_2node.md (§6 M4 Flash, §7 M5b full
# Pro): P and D each PP2 x TP4, stage 0 on A, stage 1 on B, from the frozen
# headpp4 tree. Run on A. Usage: queue_2node.sh CASE...
# A case starts only after both hosts' GPUs have been idle for IDLE_SECONDS
# in a row; `touch runs/PAUSE` holds the queue between cases.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_2node
SP=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027
ROOT=/dockerdata/vllm-unified-memory-pool
APC=$ROOT/pd_dsv4_run/apc_restore_20261018
MS=$ROOT/pd_dsv4_run/mooncake_store_20261019
IDLE_SECONDS=${IDLE_SECONDS:-30}
source "$HERE/env_2node.sh"
cd "$HERE"

host_idle() {  # host_idle <command prefix>: GPU memory < 4000 MiB and no engine
  "$@" "used=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=\$1} END{print s}');
    [[ \$used -lt 4000 ]] && ! pgrep -f 'vllm.entrypoint[s]|vllm serv[e]' >/dev/null"
}
wait_idle() {
  local idle=0 waited=0
  while [[ "$idle" -lt "$IDLE_SECONDS" ]]; do
    if host_idle bash -c && host_idle $SSH_B; then
      idle=$((idle + 10))
    else
      idle=0
      if (( waited % 600 == 0 )); then
        echo "$(date -Is) GPUs busy on A or B, waiting"
      fi
    fi
    waited=$((waited + 10))
    sleep 10
  done
}

COMMON=(UKV_TREE=/dockerdata/agentx_repro/trees/headpp4
  UKV_P_PP=2 UKV_P_TP=4 UKV_D_PP=2 UKV_D_TP=4)
FLASH=("${COMMON[@]}" UKV_MAX_NUM_SEQS=128 UKV_D_CAPTURE=128)
PRO=("${COMMON[@]}" UKV_MODEL_KIND=pro
  UNIFIED_KV_PD_MODEL=/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1
  UKV_MAX_NUM_SEQS=64 UKV_D_CAPTURE=64
  UKV_P_GPU_MEM_UTIL=0.92 UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.9)
# Two hosts have two boot ids: no UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP.
TRACE=(UNIFIED_KV_WARM_RELEASE_TRACE=1)
ACC=(UKV_DRIVER=$APC/accuracy_driver.py "UKV_ACC_LENGTHS=12000 32000 44000"
  UKV_ACC_MAX_TOKENS=128)
PERF_ONLY=("UKV_PERF_WORKLOADS=single:4:1:16000:1 distinct:32:1:16000:16"
  UKV_PERF_MAX_TOKENS=256)
COMBO=(UKV_DRIVER=$MS/combo_driver.py
  "UKV_COMBO_DRIVERS=$APC/accuracy_driver.py $APC/perf_driver.py" "${PERF_ONLY[@]}")
FLASH_COMBO=("${COMBO[@]}" "UKV_ACC_LENGTHS=12000 32000 44000" UKV_ACC_MAX_TOKENS=128)
# Full Pro: 32 samples (8 per length, a distinct sample each), natural stop.
PRO_LENGTHS="$(for l in 12000 24000 32000 44000; do printf '%s ' $l $l $l $l $l $l $l $l; done)"
PRO_COMBO=("${COMBO[@]}" "UKV_ACC_LENGTHS=${PRO_LENGTHS% }" UKV_ACC_MAX_TOKENS=384)
STRESS=(UKV_DRIVER=$SP/stress_driver.py UKV_STRESS_SECONDS=1800
  UKV_STRESS_CONCURRENCY=32 RUN_TIMEOUT=4200
  UKV_SYNC_TRACE=producer UKV_SYNC_TRACE_PHASES=none)
SHA=(UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1)
STORE=(UKV_STORE_FRESH=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1)
GATE_LOAD=(UKV_EXPORT_LENGTHS=44000 "UKV_EXPORT_PHASES=miss reset store"
  UKV_EXPORT_MAX_TOKENS=2048 UKV_EXPORT_IGNORE_EOS=1 UKV_INJECT_HANDOFF_PUT_DELAY_MS=15000)
MIDFORK=(UKV_MF_LENGTH=44000 UKV_MF_FORK=21000 UKV_MF_DOCS=2)
MULTITURN=(UKV_DRIVER=$MS/multiturn_driver.py "UKV_MT_LENGTHS=12000 32000 44000"
  "UKV_MT_MODES=chat thinking tools" UKV_MT_RESET=1 UKV_MT_ISOLATE=1 UKV_MT_RECOMPUTE=1)

run() {
  local name=$1
  shift
  if [[ -f runs/PAUSE ]]; then
    echo "$(date -Is) runs/PAUSE present, holding before $name"
    while [[ -f runs/PAUSE ]]; do sleep 30; done
  fi
  echo "$(date -Is) waiting for ${IDLE_SECONDS}s of idle GPUs on A and B before $name"
  wait_idle
  rm -rf "runs/$name"
  mkdir -p "runs/$name"
  echo "$(date -Is) start $name"
  bash case_2node.sh "$name" "$@" > "runs/$name.wrapper.log" 2>&1
  echo "$(date -Is) end $name exit=$? orphans: $(tr '\n' ' ' < "runs/$name/orphans.txt" | cut -c1-80)"
}

bash "$HERE/push_b.sh"
for c in "$@"; do
  case "$c" in
    # M4: Flash
    M4_0*) run "$c" 0 0 0 0 0 "${FLASH[@]}" "${FLASH_COMBO[@]}" \
      UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl ;;
    M4_1*) run "$c" 1 1 1 1 0 "${FLASH[@]}" "${TRACE[@]}" "${FLASH_COMBO[@]}" \
      UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl ;;
    # Counterexample: D asks for the other stage's producer workers.
    M4_cross*) run "$c" 1 1 1 1 0 "${FLASH[@]}" "${TRACE[@]}" "${ACC[@]}" \
      UNIFIED_KV_DEBUG_CROSS_PP_PAIRING=1 \
      UNIFIED_KV_PD_PEER_FETCH_WARMUP_TIMEOUT=120 RUN_TIMEOUT=1500 ;;
    # B's stage-1 consumer workers raise in their 40th forward step.
    M4_fault_head*) run "$c" 1 1 1 1 0 "${FLASH[@]}" "${TRACE[@]}" "${ACC[@]}" \
      UKV_DRIVER=$HERE/fault_head_driver.py RUN_TIMEOUT=2400 ;;
    M4_fault*) run "$c" 1 1 1 1 0 "${FLASH[@]}" "${TRACE[@]}" "${ACC[@]}" \
      UKV_INJECT_STEP_FAULT=consumer:1:40 RUN_TIMEOUT=1500 ;;
    M4_3S1*) run "$c" 1 1 1 1 1 "${FLASH[@]}" "${TRACE[@]}" "${STORE[@]}" "${SHA[@]}" \
      UKV_DRIVER=$MS/export_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" \
      UKV_EXPORT_MAX_TOKENS=128 ;;
    # Counterexample: the gate off lets writebacks rewrite pages mid-copy.
    M4_3S5b*) run "$c" 1 1 1 1 1 "${FLASH[@]}" "${TRACE[@]}" "${STORE[@]}" "${SHA[@]}" \
      UKV_DRIVER=$MS/export_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" \
      "${GATE_LOAD[@]}" UKV_INJECT_HANDOFF_GATE_OFF=1 ;;
    M4_3MF*) run "$c" 1 1 1 1 1 "${FLASH[@]}" "${TRACE[@]}" "${STORE[@]}" \
      UKV_DRIVER=$MS/midfork_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" "${MIDFORK[@]}" ;;
    M4_stress*) run "$c" 1 1 1 1 0 "${FLASH[@]}" "${TRACE[@]}" "${STRESS[@]}" \
      "UKV_PP_BCAST_TRACE=$HERE/runs/$c/ppb"
      "$ROOT/.venv/bin/python" "$SP/pp_bcast_pairs.py" "runs/$c/ppb" \
        > "runs/$c/ppb_pairs.txt" 2>&1 ;;
    # M5b: full Pro
    M5b_1*) run "$c" 0 0 0 0 0 "${PRO[@]}" "${PRO_COMBO[@]}" \
      UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl ;;
    M5b_2s*) run "$c" 1 1 1 1 0 "${PRO[@]}" "${TRACE[@]}" "${STRESS[@]}" \
      "UKV_PP_BCAST_TRACE=$HERE/runs/$c/ppb"
      "$ROOT/.venv/bin/python" "$SP/pp_bcast_pairs.py" "runs/$c/ppb" \
        > "runs/$c/ppb_pairs.txt" 2>&1 ;;
    M5b_2*) run "$c" 1 1 1 1 0 "${PRO[@]}" "${TRACE[@]}" "${PRO_COMBO[@]}" \
      UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl ;;
    M5b_3S1*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${TRACE[@]}" "${STORE[@]}" "${SHA[@]}" \
      UKV_DRIVER=$MS/export_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" \
      UKV_EXPORT_MAX_TOKENS=128 ;;
    M5b_3S5b*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${TRACE[@]}" "${STORE[@]}" "${SHA[@]}" \
      UKV_DRIVER=$MS/export_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" \
      "${GATE_LOAD[@]}" UKV_INJECT_HANDOFF_GATE_OFF=1 ;;
    M5b_3MF*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${TRACE[@]}" "${STORE[@]}" \
      UKV_DRIVER=$MS/midfork_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" "${MIDFORK[@]}" ;;
    M5b_mt*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${TRACE[@]}" UKV_STORE_FRESH=1 \
      "UKV_MC_SHA=$HERE/runs/$c/sha" "${MULTITURN[@]}" ;;
    *) echo "unknown case $c" ;;
  esac
done
echo "$(date -Is) queue done"
