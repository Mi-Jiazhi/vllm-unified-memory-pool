#!/usr/bin/env bash
# The optional single-host checks of PLAN_rebase_transfer_opt.md §3.C, run on
# B after the two-node cases, DeepSeek V4 Flash:
#   #4 store export under token-addressed staging: M3_S1rb / M3_MFrb (PP2 x
#      TP2 on headrb1, vs 10-27's M3_S1 / M3_MF) and CKR_S1 / CKR_S8_1 (TP4 on
#      the working tree, vs 10-25's CK_S1 / CK_S8_1);
#   #6 AgentX p128 ukv-store, staging addressing auto (token), then page.
# Usage: queue_c_extra.sh [store] [agentx]
set -uo pipefail
ROOT=/dockerdata/vllm-unified-memory-pool
STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(store agentx)

wait_free() {
  for _ in $(seq 180); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk '{s+=$1} END{print s}')
    [[ "$used" -lt 4000 ]] && ! pgrep -f 'vllm.entrypoint[s]|vllm serv[e]' >/dev/null && break
    sleep 10
  done
  sleep 10
}

AGENTX=(UKV_VARIANT_OVERRIDE=headrb1 UKV_APC_RESTORE_TIMEOUT_S=60
  UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2
  UKV_STORE_CHECKPOINT_STEP_WRITE=1)

for step in "${STEPS[@]}"; do
  case "$step" in
    store)
      wait_free
      echo "$(date -Is) start M3_S1rb M3_MFrb"
      (cd "$ROOT/pd_dsv4_run/unified_kv_pp_20261027" &&
        UKV_TREE=/dockerdata/agentx_repro/trees/headrb1 bash queue_pp.sh M3_S1rb M3_MFrb)
      wait_free
      echo "$(date -Is) start CKR_S1 CKR_S8_1"
      (cd "$ROOT/pd_dsv4_run/mooncake_store_20261019" && bash queue_ck.sh CKR_S1 CKR_S8_1)
      ;;
    agentx)
      for addressing in token page; do
        wait_free
        run=/dockerdata/agentx_repro/runs/sweep_headrb1_p128_$addressing
        extra=()
        [[ "$addressing" == page ]] && extra=(UKV_D_STAGING_ADDRESSING=page)
        echo "$(date -Is) start AgentX $addressing -> $run"
        (cd /dockerdata/agentx_repro &&
          env "${AGENTX[@]}" "${extra[@]}" bash scripts/run_sweep.sh "$run" ukv-store 128)
        echo "$(date -Is) end AgentX $addressing exit=$? status=$(grep -o '"status": "[a-z]*"' \
          "$run"/ukv_store_p128/ukv_store_p128/status.json 2>/dev/null)"
      done
      ;;
    *) echo "unknown step $step" ;;
  esac
done
echo "$(date -Is) queue done"
