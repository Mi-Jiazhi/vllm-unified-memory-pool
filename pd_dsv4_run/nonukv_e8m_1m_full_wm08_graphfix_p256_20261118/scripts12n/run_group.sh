#!/usr/bin/env bash
# Run cases of one group on its head host, one run_case_12n.py per case.
# Usage: run_group.sh GROUP RUN_DIR CASE [CASE ...] [-- HOOK ...]
#   CASE: PARALLEL:DURATION_SECONDS (duration 0 = hooks only, no AIPerf)
# Writes RUN_DIR/orchestrator.log; `touch RUN_DIR/PAUSE` holds between cases.
# RUN_LAYOUT runs another group's layout on this group's hosts; RUN_LABEL names
# the case directories (<label>_p<parallel>).
set -u
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
GROUP=${1:?group A|B|C}; RUN=${2:?run dir}
shift 2
CASES=(); HOOKS=()
while [[ $# -gt 0 && "$1" != -- ]]; do CASES+=("$1"); shift; done
[[ "${1:-}" == -- ]] && shift && HOOKS=("$@")
# shellcheck source=/dev/null
source "$SCRIPTS/common12n.env"
for kv in ${UKV_OVERRIDE_ENV:-}; do export "$kv"; done
# The proxy, store binaries and smoke hooks then run on the main venv too.
[[ "${UKV_STACK:-ukv}" == main ]] && export VLLM_PYTHON=$MAIN_VLLM_PYTHON
hosts_var=GROUP_${GROUP}_HOSTS
export GROUP_HOSTS=${!hosts_var}
mkdir -p "$RUN"
exec >>"$RUN/orchestrator.log" 2>&1
hook_args=()
for hook in "${HOOKS[@]}"; do hook_args+=(--hook "$hook"); done
for case in "${CASES[@]}"; do
  while [[ -f "$RUN/PAUSE" ]]; do sleep 30; done
  name="${case%%:*}"
  echo "$(date -Is) start $GROUP p$name on $GROUP_HOSTS (stack ${UKV_STACK:-ukv}," \
    "chunk ${MAIN_MAX_BATCHED_TOKENS:-8192} main / $UKV_MAX_BATCHED_TOKENS ukv)"
  "$CLIENT_PY" "$SCRIPTS/run_case_12n.py" --run-root "$RUN" --group "$GROUP" --cases "$case" \
    ${RUN_LAYOUT:+--layout "$RUN_LAYOUT"} ${RUN_LABEL:+--label "$RUN_LABEL"} \
    --scripts-dir "$SCRIPTS" --model-path "$MODEL_PATH" --dataset-dir "$DATASET_DIR" \
    --hf-home "$HF_HOME" --vllm-python "$VLLM_PYTHON" --client-python "$CLIENT_PY" "${hook_args[@]}"
  rc=$?
  echo "$(date -Is) end $GROUP p$name exit=$rc"
  [[ $rc -ne 0 ]] && touch "$RUN/FAILED_p$name"
done
echo "$(date -Is) all done"
exit "${rc:-0}"
