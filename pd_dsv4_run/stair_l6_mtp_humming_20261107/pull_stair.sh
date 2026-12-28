#!/usr/bin/env bash
# Copy a finished staircase case from its P host into data/LABEL (engine logs gzipped).
# Usage: pull_stair.sh LABEL P_HOST
set -euo pipefail
L=$1 P=$2
DST=$(dirname "$0")/data/$L
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
mkdir -p "$DST"
# shellcheck disable=SC2029
$SSH root@"$P" "cd /dockerdata/ukv3m/agentx_repro/spec1p1d/runs/$L && cp ../$L.runner.log runner.log 2>/dev/null; \
  cp ../$L.env knobs.env 2>/dev/null; tar -cf - --exclude='parts/*.log' --exclude='parts/*.pgid' ." | tar -C "$DST" -xf -
for f in p0 d0; do
  $SSH root@"$P" "grep -v 'GET /metrics' /dockerdata/ukv3m/agentx_repro/spec1p1d/runs/$L/parts/$f.log | gzip -c" \
    > "$DST/parts/$f.log.gz"
done
du -sh "$DST"
