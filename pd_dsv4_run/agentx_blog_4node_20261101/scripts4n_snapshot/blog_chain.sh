#!/usr/bin/env bash
# Wait for pair 丙's run (its orchestrator.log ends with "all done"), then S0,
# then the S1 smoke when S0 passes. The formal cases start by hand after review.
# Usage: blog_chain.sh BING_RUN_DIR OUT_ROOT
set -u
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
BING_RUN=${1:?pair bing run dir}; OUT=${2:?out root}
# shellcheck source=/dev/null
source "$SCRIPTS/quad_yibing.env"
mkdir -p "$OUT"
log() { echo "$(date -Is) $*" | tee -a "$OUT/chain.log"; }
D_A_SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p "$QUAD_D_A_SSH_PORT" "root@$QUAD_D_A")
log "waiting for $BING_RUN"
until "${D_A_SSH[@]}" "tail -1 $BING_RUN/orchestrator.log" 2>/dev/null | grep -q 'all done'; do sleep 30; done
log "pair bing run done"
# S0 exits 1 while any GPU is still busy: retry for up to 10 minutes.
for attempt in $(seq 60); do
  rm -rf "$OUT/s0"
  bash "$SCRIPTS/blog_s0.sh" "$OUT/s0"
  rc=$?
  [[ $rc != 1 ]] && break
  sleep 10
done
if [[ $rc != 0 ]]; then log "S0 failed (exit $rc after $attempt attempts), stop"; exit 1; fi
log "S0 passed, smoke starts"
bash "$SCRIPTS/blog_smoke.sh" "$OUT/smoke"
log "smoke finished: $(tail -1 "$OUT/smoke/orchestrator.log")"
