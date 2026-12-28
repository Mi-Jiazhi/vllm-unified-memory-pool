#!/usr/bin/env bash
# Copy a finished case from its P host into data/LABEL (engine logs gzipped).
# Usage: pull_case.sh LABEL P_HOST
set -euo pipefail
L=$1 P=$2
DST=$(dirname "$0")/data/$L
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
mkdir -p "$DST"
# shellcheck disable=SC2029
$SSH root@"$P" "cd /dockerdata/ukv3m/agentx_repro/spec1p1d/runs/$L && cp ../$L.runner.log runner.log 2>/dev/null; \
  tar -cf - --exclude='parts/*.log' --exclude='parts/*.pgid' . && \
  for f in parts/*.log; do grep -v 'GET /metrics' \$f | gzip -c > /tmp/\$(basename \$f).gz; done" | tar -C "$DST" -xf -
for f in p0 d0; do
  $SSH root@"$P" "cat /tmp/$f.log.gz" > "$DST/parts/$f.log.gz"
done
du -sh "$DST"
