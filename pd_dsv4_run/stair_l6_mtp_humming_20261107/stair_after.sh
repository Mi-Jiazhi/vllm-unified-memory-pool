#!/usr/bin/env bash
# Wait until no run_stair_case.py runs on P_HOST, then launch_stair.sh with the
# same arguments (run from the workspace host, in the background; P_PORT,
# MAX_TOKENS and RUNNER_ARGS pass through the environment).
# Usage: stair_after.sh LABEL P_HOST D_HOST MODEL [KEY=VALUE ...]
set -uo pipefail
P=$2
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
while :; do
  n=$($SSH root@"$P" 'ps -eo cmd | grep -c "^/dockerdata/.vllm_main/bin/python run_stair_case.py"; true') || n=1
  [[ "$n" == 0 ]] && break
  sleep 30
done
exec bash "$(dirname "$0")/launch_stair.sh" "$@"
