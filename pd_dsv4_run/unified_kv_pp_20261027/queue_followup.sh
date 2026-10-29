#!/usr/bin/env bash
# Follow-up cases after queue_long1 (PLAN_unified_kv_pipeline_parallel.md):
# M3_S5b2  the gate-off counterexample with the 15 s put delay that lands the
#          export read inside the decode (3 s finishes before it starts).
# M2_fault the stage-0 consumer workers raise in their 40th forward step; the
#          engine must go down and leave no worker behind (trees/headpp3).
# Then the M5a Unified KV stress and store smokes, and the AgentX p64 pair.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027
ROOT=/dockerdata/vllm-unified-memory-pool
APC=$ROOT/pd_dsv4_run/apc_restore_20261018
MS=$ROOT/pd_dsv4_run/mooncake_store_20261019
TREE=/dockerdata/agentx_repro/trees/headpp3
cd "$HERE"

wait_free() {
  for _ in $(seq 300); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk '{s+=$1} END{print s}')
    [[ "$used" -lt 4000 ]] && break
    sleep 2
  done
  sleep 10
}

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

PP2=("UKV_TREE=$TREE" UKV_MAX_NUM_SEQS=128 UKV_D_CAPTURE=128
  UKV_P_PP=2 UKV_P_TP=2 UKV_D_PP=2 UKV_D_TP=2
  UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1 UNIFIED_KV_WARM_RELEASE_TRACE=1)

run M3_S5b2 1 1 1 1 1 "${PP2[@]}" UKV_STORE_FRESH=1 \
  UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 UKV_DRIVER=$MS/export_driver.py \
  "UKV_MC_SHA=$HERE/runs/M3_S5b2/sha" UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1 \
  UKV_EXPORT_LENGTHS=44000 "UKV_EXPORT_PHASES=miss reset store" \
  UKV_EXPORT_MAX_TOKENS=512 UKV_INJECT_HANDOFF_PUT_DELAY_MS=15000 \
  UKV_INJECT_HANDOFF_GATE_OFF=1

run M2_fault 1 1 1 1 0 "${PP2[@]}" UKV_DRIVER=$APC/accuracy_driver.py \
  "UKV_ACC_LENGTHS=12000 32000 44000" UKV_ACC_MAX_TOKENS=128 \
  UKV_INJECT_STEP_FAULT=consumer:0:40 RUN_TIMEOUT=1500
# Any worker left behind holds its GPU: list them, then clean up.
sleep 120
echo "$(date -Is) workers left after M2_fault: $(pgrep -fc 'VLLM::Worker' || true)"
pgrep -fa 'VLLM::Worker' || true
pkill -9 -f 'VLLM::Worker' || true

# M2 stability: 30 min of 32 clients, mixed 4K-24K prompts, 256 tokens each.
run M2_stress2 1 1 1 1 0 "${PP2[@]}" UKV_DRIVER=$HERE/stress_driver.py \
  UKV_STRESS_SECONDS=1800 UKV_STRESS_CONCURRENCY=32 RUN_TIMEOUT=4200

bash queue_m5a.sh M5a_2s M5a_3S1 M5a_3S5b M5a_3MF
bash sweep_agentx_pp.sh 64
echo "$(date -Is) followup done"
