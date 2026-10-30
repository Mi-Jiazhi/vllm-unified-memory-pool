#!/usr/bin/env bash
# Two-node full-Pro cases of PLAN_rebase_transfer_opt.md §3.E (R0-R5): P and
# D each PP2 x TP4, stage 0 on A, stage 1 on B, from the frozen headrb1 tree
# (the milestones rebased onto transfer_opt). Run on A. Usage: queue_rb.sh
# CASE...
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

COMMON=(UKV_TREE=/dockerdata/agentx_repro/trees/headrb1
  UKV_P_PP=2 UKV_P_TP=4 UKV_D_PP=2 UKV_D_TP=4)
PRO=("${COMMON[@]}" UKV_MODEL_KIND=pro
  UNIFIED_KV_PD_MODEL=/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1
  UKV_MAX_NUM_SEQS=64 UKV_D_CAPTURE=64
  UKV_P_GPU_MEM_UTIL=0.92 UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.9)
# wo_a in FP8 through DeepGEMM fp8_einsum: P's dense linears on DeepGEMM too.
FP8=(UKV_DSV4_O_PROJ_FP8=1 UKV_P_DEEP_GEMM=1)
TB256=(UNIFIED_KV_TOKEN_BUFFER_SLOTS=256)
TB512=(UNIFIED_KV_TOKEN_BUFFER_SLOTS=512)
# Two hosts have two boot ids: no UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP.
TRACE=(UNIFIED_KV_WARM_RELEASE_TRACE=1)
PERF_ONLY=("UKV_PERF_WORKLOADS=single:4:1:16000:1 distinct:32:1:16000:16"
  UKV_PERF_MAX_TOKENS=256)
COMBO=(UKV_DRIVER=$MS/combo_driver.py
  "UKV_COMBO_DRIVERS=$APC/accuracy_driver.py $APC/perf_driver.py" "${PERF_ONLY[@]}")
# 32 samples (8 per length, a distinct sample each), natural stop, room to
# answer (M5b_*L).
PRO_LENGTHS="$(for l in 12000 24000 32000 44000; do printf '%s ' $l $l $l $l $l $l $l $l; done)"
PRO_COMBO_LONG=("${COMBO[@]}" "UKV_ACC_LENGTHS=${PRO_LENGTHS% }" UKV_ACC_MAX_TOKENS=2048
  RUN_TIMEOUT=10800)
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
stress() {  # stress <name> <case args...>: then pair the PP broadcasts
  local name=$1
  run "$@" "UKV_PP_BCAST_TRACE=$HERE/runs/$name/ppb"
  "$ROOT/.venv/bin/python" "$SP/pp_bcast_pairs.py" "runs/$name/ppb" \
    > "runs/$name/ppb_pairs.txt" 2>&1
}

bash "$HERE/push_b.sh"
for c in "$@"; do
  perf=UKV_PERF_OUT=$HERE/runs/$c/perf.jsonl
  case "$c" in
    # R0: native, bf16 O projection (M5b_1L on the new tree), then FP8.
    RB_0bf*) run "$c" 0 0 0 0 0 "${PRO[@]}" "${PRO_COMBO_LONG[@]}" "$perf" ;;
    # Native with P prefix caching (M5b_1La), for the second-request TV.
    RB_0a*) run "$c" 0 0 1 0 0 "${PRO[@]}" "${FP8[@]}" "${PRO_COMBO_LONG[@]}" "$perf" ;;
    RB_0*) run "$c" 0 0 0 0 0 "${PRO[@]}" "${FP8[@]}" "${PRO_COMBO_LONG[@]}" "$perf" ;;
    # R1: Unified KV, staging addressing left to auto (token + hot).
    RB_1page*) run "$c" 1 1 1 1 0 "${PRO[@]}" "${FP8[@]}" "${TRACE[@]}" \
      "${PRO_COMBO_LONG[@]}" "$perf" UNIFIED_KV_STAGING_ADDRESSING=page ;;
    RB_1*) run "$c" 1 1 1 1 0 "${PRO[@]}" "${FP8[@]}" "${TRACE[@]}" \
      "${PRO_COMBO_LONG[@]}" "$perf" ;;
    # No UNIFIED_KV_DEBUG_CHECK_FAULT=1 in these PP cases: its world-group
    # reduce runs before stage 0 sends its activations and deadlocks the first
    # decode step.
    # R2 observation: the token buffer counters only reach the log through a
    # miss record window. P's serial prefill keeps D's batch at 1-2, so each
    # window opens on one request (64 steps; 7 windows cover the warm-up and
    # the six accuracy requests). RB_2rec512: the same with 512 slots (R5b).
    RB_2rec512*) run "$c" 1 1 1 1 0 "${PRO[@]}" "${FP8[@]}" "${TB512[@]}" "${TRACE[@]}" \
      "${COMBO[@]}" "UKV_ACC_LENGTHS=12000 32000 44000" UKV_ACC_MAX_TOKENS=128 "$perf" \
      "UNIFIED_KV_MISS_RECORD_DIR=$HERE/runs/$c/miss_record" \
      UNIFIED_KV_MISS_RECORD_MIN_BS=1 UNIFIED_KV_MISS_RECORD_STEPS=64 \
      UNIFIED_KV_MISS_RECORD_WINDOWS=7 ;;
    RB_2rec*) run "$c" 1 1 1 1 0 "${PRO[@]}" "${FP8[@]}" "${TB256[@]}" "${TRACE[@]}" \
      "${COMBO[@]}" "UKV_ACC_LENGTHS=12000 32000 44000" UKV_ACC_MAX_TOKENS=128 "$perf" \
      "UNIFIED_KV_MISS_RECORD_DIR=$HERE/runs/$c/miss_record" \
      UNIFIED_KV_MISS_RECORD_MIN_BS=1 UNIFIED_KV_MISS_RECORD_STEPS=64 \
      UNIFIED_KV_MISS_RECORD_WINDOWS=7 ;;
    # R2: plus the token buffer.
    RB_2*) run "$c" 1 1 1 1 0 "${PRO[@]}" "${FP8[@]}" "${TB256[@]}" "${TRACE[@]}" \
      "${PRO_COMBO_LONG[@]}" "$perf" ;;
    # R3: store cases of M5b plus FP8 and the token buffer.
    RB_3S1*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${FP8[@]}" "${TB256[@]}" "${TRACE[@]}" \
      "${STORE[@]}" "${SHA[@]}" UKV_DRIVER=$MS/export_driver.py \
      "UKV_MC_SHA=$HERE/runs/$c/sha" UKV_EXPORT_MAX_TOKENS=128 ;;
    # Counterexample: the gate off lets writebacks rewrite pages mid-copy.
    RB_3S5b*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${FP8[@]}" "${TB256[@]}" "${TRACE[@]}" \
      "${STORE[@]}" "${SHA[@]}" UKV_DRIVER=$MS/export_driver.py \
      "UKV_MC_SHA=$HERE/runs/$c/sha" "${GATE_LOAD[@]}" UKV_INJECT_HANDOFF_GATE_OFF=1 ;;
    RB_3MF*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${FP8[@]}" "${TB256[@]}" "${TRACE[@]}" \
      "${STORE[@]}" UKV_DRIVER=$MS/midfork_driver.py "UKV_MC_SHA=$HERE/runs/$c/sha" \
      "${MIDFORK[@]}" ;;
    RB_mt*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${FP8[@]}" "${TB256[@]}" "${TRACE[@]}" \
      UKV_STORE_FRESH=1 "UKV_MC_SHA=$HERE/runs/$c/sha" "${MULTITURN[@]}" ;;
    # R4: the full stack.
    RB_acc*) run "$c" 1 1 1 1 1 "${PRO[@]}" "${FP8[@]}" "${TB256[@]}" "${TRACE[@]}" \
      "${STORE[@]}" "${PRO_COMBO_LONG[@]}" "$perf" ;;
    # R5: 30 min at 32 clients; then 512 buffer slots, then without FP8.
    RB_stress_tb512*) stress "$c" 1 1 1 1 1 "${PRO[@]}" "${FP8[@]}" "${TB512[@]}" \
      "${TRACE[@]}" "${STORE[@]}" "${STRESS[@]}" ;;
    RB_stress_bf*) stress "$c" 1 1 1 1 1 "${PRO[@]}" "${TB256[@]}" \
      "${TRACE[@]}" "${STORE[@]}" "${STRESS[@]}" ;;
    RB_stress*) stress "$c" 1 1 1 1 1 "${PRO[@]}" "${FP8[@]}" "${TB256[@]}" \
      "${TRACE[@]}" "${STORE[@]}" "${STRESS[@]}" ;;
    *) echo "unknown case $c" ;;
  esac
done
echo "$(date -Is) queue done"
