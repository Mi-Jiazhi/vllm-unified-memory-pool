#!/usr/bin/env bash
# Run 4P4D AgentX cases for several deployments one after another (30 min send
# window each) and summarize them. Deployments rotate inside each parallel level
# so every level finishes with all of them before the next one starts.
# Usage: run_sweep.sh RUN_DIR "DEPLOYMENT ..." PARALLEL [PARALLEL ...]   (run inside tmux)
# Two-node copy: runs run_case_2node.py (UKV_NNODES=2 spans A and B).
#   DEPLOYMENT: ukv-post | ukv-pre | ukv-head | ukv-store | mooncake | mooncake-store
set -u

RUN=${1:?usage: $0 RUN_DIR "DEPLOYMENT ..." PARALLEL [PARALLEL ...]}
DEPLOYMENTS=(${2:?deployments})
shift 2
PARALLELS=("$@")
[[ ${#PARALLELS[@]} -eq 0 ]] && PARALLELS=(64 128 256)

SCRIPTS=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=/dev/null
. "$SCRIPTS/../env.sh"
# UKV_MODEL_PATH: another checkpoint than env.sh's Flash (with UKV_MODEL_KIND=pro).
MODEL_PATH=${UKV_MODEL_PATH:-$MODEL_PATH}

mkdir -p "$RUN"
exec >>"$RUN/orchestrator.log" 2>&1

label() {
  case "$1" in
    mooncake) echo 4p4d ;;
    mooncake-store) echo 4p4d_store ;;
    ukv-pre) echo ukv_pre ;;
    ukv-post) echo ukv_post ;;
    ukv-head) echo ukv_head ;;
    ukv-store) echo ukv_store ;;
  esac
}

for parallel in "${PARALLELS[@]}"; do
  for deployment in "${DEPLOYMENTS[@]}"; do
    name="$(label "$deployment")_p$parallel"
    if [[ "$deployment" == mooncake* ]]; then
      vllm_py=$BASE_PY
    else
      vllm_py=$UKV_PY
    fi
    # The reference run raised the Mooncake KV wait timeout only for p192/p256;
    # the single-node store baseline queues far longer, so it follows the
    # launcher's advice (3600 from p128).
    timeout_env=()
    if [[ ( "$deployment" == mooncake && "$parallel" -ge 192 ) ||
          ( "$deployment" == mooncake-store && "$parallel" -ge 128 ) ]]; then
      timeout_env=(VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=3600)
    fi
    # `touch $RUN/PAUSE` holds the queue between cases (GPUs free for manual tests).
    while [[ -f "$RUN/PAUSE" ]]; do sleep 30; done
    echo "$(date -Is) start $name"
    env "${timeout_env[@]}" "$CLIENT_PY" "$SCRIPTS/run_case_2node.py" --run-root "$RUN/$name" \
      --cases "$parallel:1800" --deployment "$deployment" \
      --scripts-dir "$SCRIPTS" --model-path "$MODEL_PATH" --dataset-dir "$DATASET_DIR" \
      --hf-home "$HF_HOME" --vllm-python "$vllm_py" --client-python "$CLIENT_PY"
    rc=$?
    echo "$(date -Is) end $name exit=$rc"
  done
done

args=()
for parallel in "${PARALLELS[@]}"; do
  for deployment in "${DEPLOYMENTS[@]}"; do
    name="$(label "$deployment")_p$parallel"
    case_dir="$RUN/$name/$name"
    [[ -f "$case_dir/status.json" ]] && args+=(--case "$name" "$case_dir")
  done
done
if "$CLIENT_PY" "$SCRIPTS/analyze.py" --output "$RUN/summary.json" "${args[@]}"; then
  touch "$RUN/DONE"
else
  touch "$RUN/SUMMARY_FAILED"
fi
echo "$(date -Is) all done"
