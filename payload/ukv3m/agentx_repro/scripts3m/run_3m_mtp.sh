#!/usr/bin/env bash
# run_3m.sh with common_mtp.env (Unified KV + MTP k=2, 64-card 4P4D) after common.env;
# UKV_MODE_ENV names another such file in this directory (common_nomtp.env: no MTP).
# Run cases of one deployment on one pair (on the pair's A host).
# Usage: run_3m.sh PAIR_FILE RUN_DIR DEPLOYMENT CASE [CASE ...] [-- HOOK ...]
#   CASE: PARALLEL:DURATION_SECONDS (duration 0 = hooks only, no AIPerf)
#   HOOK: shell command run after the proxy is up (see run_case_3m.py --hook)
# Writes RUN_DIR/orchestrator.log; `touch RUN_DIR/PAUSE` holds between cases.
# Diagnostics: UKV_OVERRIDE_ENV (VAR=VALUE words) is applied after common.env.
set -u
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
PAIR=${1:?pair file}; RUN=${2:?run dir}; DEPLOYMENT=${3:?deployment}
shift 3
CASES=(); HOOKS=()
while [[ $# -gt 0 && "$1" != -- ]]; do CASES+=("$1"); shift; done
[[ "${1:-}" == -- ]] && shift && HOOKS=("$@")
# shellcheck source=/dev/null
source "$SCRIPTS/$PAIR"
# shellcheck source=/dev/null
source "$SCRIPTS/common.env"
# shellcheck source=/dev/null
source "$SCRIPTS/${UKV_MODE_ENV:-common_mtp.env}"
# Diagnostics: UKV_OVERRIDE_ENV words (VAR=VALUE) win over common.env.
for kv in ${UKV_OVERRIDE_ENV:-}; do export "$kv"; done
mkdir -p "$RUN"
exec >>"$RUN/orchestrator.log" 2>&1
hook_args=()
for hook in "${HOOKS[@]}"; do hook_args+=(--hook "$hook"); done
for case in "${CASES[@]}"; do
  while [[ -f "$RUN/PAUSE" ]]; do sleep 30; done
  name="${case%%:*}"
  echo "$(date -Is) start $DEPLOYMENT p$name on $PAIR_A+$PAIR_B (chunk $UKV_MAX_BATCHED_TOKENS)"
  "$CLIENT_PY" "$SCRIPTS/run_case_3m.py" --run-root "$RUN/p$name" --cases "$case" --deployment "$DEPLOYMENT" \
    --scripts-dir "$SCRIPTS" --model-path "$MODEL_PATH" --dataset-dir "$DATASET_DIR" \
    --hf-home "$HF_HOME" --vllm-python "$VLLM_PYTHON" --client-python "$CLIENT_PY" "${hook_args[@]}"
  rc=$?
  echo "$(date -Is) end $DEPLOYMENT p$name exit=$rc"
  [[ $rc -ne 0 ]] && touch "$RUN/FAILED_p$name"
done
echo "$(date -Is) all done"
