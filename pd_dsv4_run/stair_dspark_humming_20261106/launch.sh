#!/usr/bin/env bash
# Run from the workspace host. Start one staircase instance on a remote host.
# Usage: launch.sh HOST ROLE RUN_TAG MODEL_PATH [KEY=VALUE ...]
#   ROLE prefill (port 8100, bootstrap 8998) | decode (port 8200)
set -euo pipefail
HOST=$1 ROLE=$2 TAG=$3 MODEL=$4
shift 4
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
GROUP_HOSTS="28.12.27.241 28.12.27.103 28.12.130.9 28.12.24.230 28.12.25.175 28.12.131.87"
PORT=8200; [[ $ROLE == prefill ]] && PORT=8100
ROOT=/dockerdata/ukv3m/agentx_repro/stair_dsh
# shellcheck disable=SC2029
$SSH root@"$HOST" "mkdir -p $ROOT/runs/$TAG && cd $ROOT && ( setsid env MODEL_PATH='$MODEL' INST_PORT=$PORT \
  INST_BOOTSTRAP_PORT=8998 GROUP_HOSTS='$GROUP_HOSTS' $* bash start_stair.sh $ROLE \
  > runs/$TAG/${ROLE}.log 2>&1 < /dev/null & ) ; echo started $ROLE on $HOST: $*"
