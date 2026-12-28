#!/usr/bin/env bash
# One 2P1D case with the q17 P1 / D configuration (SM cut, early install, C4A
# permutation, L5 loads, K6 post-dispatch work), without diagnostic hooks.
# Usage: queue_p2i.sh NAME POLICY CASE [VAR=VALUE ...] [-- HOOK ...]
#   POLICY: none | all | followup (AGX_IMPORT_POLICY)
#   CASE:   PARALLEL:DURATION (1:0 = hooks only)
# Run on A from the scripts directory's parent run root (R below).
set -u
S=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=/dev/null
source "$S/group_g.env"
R=${P2I_RUN_ROOT:-$AGX_ROOT/runs_p2i}
name=${1:?name}; policy=${2:?policy}; case=${3:?case}; shift 3
EXTRA=(); HOOKS=()
while [[ $# -gt 0 && "$1" != -- ]]; do EXTRA+=("$1"); shift; done
[[ "${1:-}" == -- ]] && shift && HOOKS=("$@")
T=$AGX_ROOT/trees/$UKV_TREE_NAME
CUT="SMCUT_RESERVE=5 SMCUT_MARLIN_RESERVE=5 LD_PRELOAD=$AGX_ROOT/diag_smcut/smcut_shim.so"
L5CFG="UNIFIED_KV_LATE_RECV_POLL=1 UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0 VLLM_MOONCAKE_LOAD_RECV_THREADS=4 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=2 UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=4096 UNIFIED_KV_STORE_LOOKUP_PREFETCH=1"
K6CFG="UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees"
# P2 loads store hits the same way when UKV_P2_STORE=1.
export UKV_P2_EXTRA_ENV="$L5CFG ${UKV_P2_EXTRA_ENV:-}"
mkdir -p "$R"
echo "$(date -Is) begin $name policy=$policy case=$case extra=${EXTRA[*]}" >> "$R/queue.log"
env UKV_EXTRA_ENV="PYTHONPATH=$AGX_ROOT/diag_smcut:$T:${T}_ext $CUT UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1 UNIFIED_KV_PRODUCER_C4A_PERMUTE=1 $L5CFG $K6CFG ${EXTRA[*]}" \
  AGX_IMPORT_POLICY="$policy" \
  bash "$S/run_p2i.sh" group_g.env "$R/$name" "$case" -- "${HOOKS[@]}"
echo "$(date -Is) end $name failed=$(ls "$R/$name"/FAILED_* 2>/dev/null | wc -l)" >> "$R/queue.log"
