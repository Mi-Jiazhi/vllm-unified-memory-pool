#!/usr/bin/env bash
# M3 reuse check (PLAN_unified_kv_pipeline_parallel.md §4.6): AgentX p64 with
# Unified KV + Mooncake store, PP2 x TP2 against PP1 x TP4 on one host, the
# same code (trees/headpp4) and the headck4 final settings.
# Usage: sweep_agentx_pp.sh [PARALLEL]   (default 64)
set -u
# Queued here so it runs before the two long AgentX cases.
bash /dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027/queue_followup2.sh
cd /dockerdata/agentx_repro
PARALLEL=${1:-64}
TS=$(date +%Y%m%d_%H%M)
COMMON=(UKV_VARIANT_OVERRIDE=headpp4 UKV_APC_RESTORE_TIMEOUT_S=60
  UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2)
for layout in pp2 pp1; do
  run=$PWD/runs/sweep_headpp4_${layout}_${TS}
  if [[ "$layout" == pp2 ]]; then
    shape=(UKV_PP=2 UKV_TP=2)
  else
    shape=(UKV_PP=1 UKV_TP=4)
  fi
  env "${COMMON[@]}" "${shape[@]}" bash scripts/run_sweep.sh "$run" ukv-store "$PARALLEL"
done
