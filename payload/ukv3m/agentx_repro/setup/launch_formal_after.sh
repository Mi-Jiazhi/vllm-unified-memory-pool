#!/usr/bin/env bash
# Wait until a case of a running chain has finished its teardown on the group
# head and no run_case_12n.py is left there, then launch_main_formal.sh GROUP
# (RUN_NAME / R1_SPEC from the environment). Run from the workspace host in the
# background.
# Usage: RUN_NAME=... R1_SPEC=... launch_formal_after.sh GROUP CASE_DIR
#   CASE_DIR: e.g. /dockerdata/ukv3m/agentx_repro/runs12n/main_formal/mtp_modeA_U/B8m_5p3d_p256
set -uo pipefail
GROUP=${1:?group} CASE=${2:?case dir}
declare -A HEADS=([U]=28.12.27.241 [V]=28.12.25.175)
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
while :; do
  # shellcheck disable=SC2029
  state=$($SSH root@"${HEADS[$GROUP]}" "grep -q teardown_end_wall $CASE/status.json 2>/dev/null && echo done;
    ps -eo args= | grep -c '^/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python .*run_case_12n.py'; true") || state=
  [[ "$state" == $'done\n0' ]] && break
  sleep 60
done
echo "$(date -Is) $CASE finished, launching $GROUP $RUN_NAME"
exec bash "$(dirname "$0")/launch_main_formal.sh" "$GROUP"
