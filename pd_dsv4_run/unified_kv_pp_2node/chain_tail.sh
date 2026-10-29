#!/usr/bin/env bash
# After queue_m5b_long.sh (pid $1): the AgentX p128 pair on two nodes
# (PLAN_unified_kv_pp_2node.md §6.1), then M4_fault_head last (its stop
# condition, B's workers outliving a dead head, must not hold up the rest).
# `touch runs/PAUSE` holds the chain between steps.
set -u
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_2node
WAIT_PID=${1:?pid to wait for}
cd "$HERE"
hold() {
  while [[ -f runs/PAUSE ]]; do sleep 30; done
}
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
echo "$(date -Is) queue_m5b_long done"

cd /dockerdata/agentx_repro
COMMON=(UKV_VARIANT_OVERRIDE=headpp4 UKV_APC_RESTORE_TIMEOUT_S=60
  UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2
  UKV_PP=2 UKV_TP=4 UKV_NNODES=2)
for r in r1 r2; do
  hold
  run=/dockerdata/agentx_repro/runs/sweep_headpp4_2node_pp2tp4_$r
  echo "$(date -Is) start AgentX $r -> $run"
  env "${COMMON[@]}" bash scripts/run_sweep_2node.sh "$run" ukv-store 128
  echo "$(date -Is) end AgentX $r exit=$? status=$(cat "$run"/ukv_store_p128/ukv_store_p128/status.json 2>/dev/null | grep -o '"status": "[a-z]*"')"
done

cd "$HERE"
hold
echo "$(date -Is) start M4_fault_head"
bash queue_2node.sh M4_fault_head
echo "$(date -Is) chain done"
