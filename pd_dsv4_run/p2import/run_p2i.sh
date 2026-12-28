#!/usr/bin/env bash
# Run 2P1D import cases on one group (on the group's head host A).
# Usage: run_p2i.sh GROUP_FILE RUN_DIR CASE [CASE ...] [-- HOOK ...]
#   GROUP_FILE: sets PAIR_A/B/C, ssh ports, AGX_ROOT, VLLM_PYTHON, CLIENT_PY
#   CASE: PARALLEL:DURATION_SECONDS (duration 0 = hooks only, no AIPerf)
#   HOOK: shell command run after the warmups (see run_case_p2i.py --hook)
# Writes RUN_DIR/orchestrator.log; `touch RUN_DIR/PAUSE` holds between cases.
# UKV_OVERRIDE_ENV (VAR=VALUE words) is applied after common.env;
# AGX_IMPORT_POLICY picks the proxy's import rule (default followup).
set -u
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
GROUP=${1:?group file}; RUN=${2:?run dir}
shift 2
CASES=(); HOOKS=()
while [[ $# -gt 0 && "$1" != -- ]]; do CASES+=("$1"); shift; done
[[ "${1:-}" == -- ]] && shift && HOOKS=("$@")
# shellcheck source=/dev/null
source "$SCRIPTS/$GROUP"
# shellcheck source=/dev/null
source "$SCRIPTS/common.env"
for kv in ${UKV_OVERRIDE_ENV:-}; do export "$kv"; done
mkdir -p "$RUN"
exec >>"$RUN/orchestrator.log" 2>&1
hook_args=()
for hook in "${HOOKS[@]}"; do hook_args+=(--hook "$hook"); done
for case in "${CASES[@]}"; do
  while [[ -f "$RUN/PAUSE" ]]; do sleep 30; done
  name="${case%%:*}"
  echo "$(date -Is) start p$name import=${AGX_IMPORT_POLICY:-followup} on $PAIR_A+$PAIR_B, P2 $PAIR_C"
  "$CLIENT_PY" "$SCRIPTS/run_case_p2i.py" --run-root "$RUN/p$name" --cases "$case" \
    --scripts-dir "$SCRIPTS" --model-path "$MODEL_PATH" --dataset-dir "$DATASET_DIR" \
    --hf-home "$HF_HOME" --vllm-python "$VLLM_PYTHON" --client-python "$CLIENT_PY" "${hook_args[@]}"
  rc=$?
  echo "$(date -Is) end p$name exit=$rc"
  [[ $rc -ne 0 ]] && touch "$RUN/FAILED_p$name"
done
echo "$(date -Is) all done"
