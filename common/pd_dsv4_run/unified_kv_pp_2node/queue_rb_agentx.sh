#!/usr/bin/env bash
# R6 of PLAN_rebase_transfer_opt.md: AgentX p64 ukv-store twice on two nodes,
# full Pro from the frozen headrb1 tree with the FP8 O projection and a
# 256-slot token buffer. Run on A after the queue_rb.sh cases.
# `touch runs/PAUSE` holds it between runs.
set -u
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_2node
cd /dockerdata/agentx_repro
COMMON=(UKV_VARIANT_OVERRIDE=headrb1 UKV_MODEL_KIND=pro
  UKV_MODEL_PATH=/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1
  UKV_MAX_NUM_SEQS=64 UKV_D_CAPTURE=64 UKV_P_GPU_MEM_UTIL=0.92 UKV_DECODE_GPU_MEM_UTIL=0.9
  UKV_PP=2 UKV_TP=4 UKV_NNODES=2 UKV_APC_RESTORE_TIMEOUT_S=60
  UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2
  UKV_DSV4_O_PROJ_FP8=1 UKV_P_DEEP_GEMM=1 UKV_D_DEEP_GEMM=1 UKV_TOKEN_BUFFER_SLOTS=256)
RUNS=("$@")
[[ ${#RUNS[@]} -eq 0 ]] && RUNS=(r1 r2)
for r in "${RUNS[@]}"; do
  while [[ -f "$HERE/runs/PAUSE" ]]; do sleep 30; done
  run=/dockerdata/agentx_repro/runs/sweep_headrb1_2node_pro_pp2tp4_$r
  echo "$(date -Is) start AgentX $r -> $run"
  env "${COMMON[@]}" bash scripts/run_sweep_2node.sh "$run" ukv-store 64
  echo "$(date -Is) end AgentX $r exit=$? status=$(grep -o '"status": "[a-z]*"' \
    "$run"/ukv_store_p64/ukv_store_p64/status.json 2>/dev/null)"
done
echo "$(date -Is) queue done"
