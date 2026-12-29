#!/usr/bin/env bash
# T0 (PLAN §4.5) on one pair: DEPLOYMENT at 8192 with the smoke + T0 hooks
# (plus a short AgentX when SMOKE_AGENTX=1), then at 4096 with the T0 hook only.
# Usage: t0.sh PAIR_FILE DEPLOYMENT RUN_PREFIX
set -u
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
PAIR=${1:?pair file}; DEPLOYMENT=${2:?deployment}; PREFIX=${3:?run prefix}
SMOKE='"$VLLM_PYTHON" "$AGX_ROOT/scripts3m/smoke_3m.py"'
BENCH='"$VLLM_PYTHON" "$AGX_ROOT/scripts3m/bench_prefill_chunk.py"'
CASE8=4:0
[[ "${SMOKE_AGENTX:-0}" == 1 ]] && CASE8=4:180
UKV_MAX_BATCHED_TOKENS=8192 bash "$SCRIPTS/run_3m.sh" "$PAIR" "${PREFIX}_8k" "$DEPLOYMENT" "$CASE8" -- "$SMOKE" "$BENCH"
UKV_MAX_BATCHED_TOKENS=4096 bash "$SCRIPTS/run_3m.sh" "$PAIR" "${PREFIX}_4k" "$DEPLOYMENT" 4:0 -- "$BENCH"
