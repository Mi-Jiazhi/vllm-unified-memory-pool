#!/usr/bin/env bash
# Start run_spec_case.py in the background on a pair's P host (run from the
# workspace host). Extra KEY=VALUE arguments become start_spec.sh knobs.
# Usage: launch_case.sh LABEL P_HOST D_HOST MODEL(dspark|base) PARALLEL [KEY=VALUE ...]
set -euo pipefail
LABEL=$1 P=$2 D=$3 MODEL=$4 PAR=$5
shift 5
case $MODEL in
  dspark) MP=/dockerdata/models/DeepSeek-V4-Pro-b5968e91-DSpark ;;
  base) MP=/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1 ;;
  *) echo "unknown model $MODEL" >&2; exit 2 ;;
esac
DS=/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740
ROOT=/dockerdata/ukv3m/agentx_repro/spec1p1d
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
# shellcheck disable=SC2029
$SSH root@"$P" "mkdir -p $ROOT/runs && cd $ROOT && ( setsid nohup env $* /dockerdata/.vllm_main/bin/python run_spec_case.py \
  --run-root $ROOT/runs --label $LABEL --p-host $P --p-port ${P_PORT:-8100} --d-host $D --parallel $PAR \
  --duration ${DURATION:-900} --grace ${GRACE:-600} --model-path $MP --dataset-dir $DS \
  > runs/$LABEL.runner.log 2>&1 < /dev/null & ) ; echo started $LABEL on $P '->' $D: $*"
