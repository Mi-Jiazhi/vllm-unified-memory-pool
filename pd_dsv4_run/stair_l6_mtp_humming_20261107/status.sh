#!/usr/bin/env bash
# One status block per staircase case. Usage: status.sh LABEL:P_HOST ...
ROOT=/dockerdata/ukv3m/agentx_repro/spec1p1d/runs
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
for spec in "$@"; do
  IFS=: read -r L P <<<"$spec"
  echo "=== $L ($P) $(date +%T)"
  # shellcheck disable=SC2029
  $SSH root@"$P" "cd $ROOT; tail -n 2 $L.runner.log 2>/dev/null | cut -c1-200;
    python3 -c 'import json;s=json.load(open(\"$L/status.json\"));print(\"status:\",s[\"status\"],s.get(\"error\",\"\"))' 2>/dev/null;
    for t in p0 d0; do f=$L/parts/\$t.log; [ -f \$f ] || continue;
      echo \"[\$t] \$(grep -c -E 'Error|Traceback' \$f) err-lines; \$(grep -v 'GET /metrics' \$f | tail -n 1 | cut -c1-200)\";
      grep -E 'Error|Traceback' \$f | grep -v -E 'serving.py|NoneType: None' | tail -n 2 | cut -c1-220; done;
    [ -f $L/client.log ] && tail -n 3 $L/client.log | cut -c1-200"
done
