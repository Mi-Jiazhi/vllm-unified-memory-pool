#!/usr/bin/env bash
# Start run_stair_case.py in the background on a pair's P host (run from the
# workspace host). The 6-layer settings of the 2026-10-29 staircase are the
# defaults; extra KEY=VALUE arguments override them or add start_spec.sh knobs.
# Usage: launch_stair.sh LABEL P_HOST D_HOST MODEL(l6|l6mtp) [KEY=VALUE ...]
#   Env: P_PORT (8100), MAX_TOKENS (32768), RUNNER_ARGS (more run_stair_case.py
#   arguments, e.g. "--max-running 76 --profile-at 64,68").
set -euo pipefail
LABEL=$1 P=$2 D=$3 MODEL=$4
shift 4
case $MODEL in
  l6) MP=/dockerdata/models/DeepSeek-V4-Pro-L6-from3 ;;
  l6mtp) MP=/dockerdata/models/DeepSeek-V4-Pro-L6-from3-MTP ;;
  *) echo "unknown model $MODEL" >&2; exit 2 ;;
esac
ROOT=/dockerdata/ukv3m/agentx_repro/spec1p1d
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
CG4=$(python3 -c 'print("[" + ",".join(str(b) for b in range(4, 257, 4)) + "]")')
KNOBS=(
  'HF_OVERRIDES={"num_hidden_layers":6,"num_hash_layers":0,"compress_ratios":[128,4,128,4,128,4,0]}'
  D_KV_CACHE_MEMORY=25769803776 P_GPU_MEM_UTIL=0.35 P_STORE=0 RETENTION=16384
  D_MAX_BATCHED_TOKENS=8192 GC_FREEZE_INTERVAL=16 "D_CG_SIZES=$CG4" SPEC_METHOD=none
  "$@"
)
ENV_FILE=$(for kv in "${KNOBS[@]}"; do printf 'export %s=%q\n' "${kv%%=*}" "${kv#*=}"; done)
# shellcheck disable=SC2029
$SSH root@"$P" "mkdir -p $ROOT/runs && cat > $ROOT/runs/$LABEL.env" <<<"$ENV_FILE"
# shellcheck disable=SC2029
$SSH root@"$P" "cd $ROOT && ( setsid nohup bash -c 'source runs/$LABEL.env && exec /dockerdata/.vllm_main/bin/python \
  run_stair_case.py --run-root $ROOT/runs --label $LABEL --p-host $P --p-port ${P_PORT:-8100} --d-host $D \
  --model-path $MP --max-tokens ${MAX_TOKENS:-32768} ${RUNNER_ARGS:-}' > runs/$LABEL.runner.log 2>&1 < /dev/null & ) ; echo started $LABEL on $P '->' $D"
