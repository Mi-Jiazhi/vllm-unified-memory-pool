#!/usr/bin/env bash
# run_case_3m.py hook: mark the pair READY, sample its P / D at 1 Hz into
# CASE_DIR/metrics.jsonl, and keep the deployment up until STOP_FILE exists.
# Usage: pair_hold.sh STOP_FILE   (env from run_case_3m.py: CASE_DIR, PAIR_B, ...)
set -u
STOP=${1:?stop file}
SSH_B="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -p ${PAIR_B_SSH_PORT:-22} root@$PAIR_B"
"$CLIENT_PY" "$AGX_ROOT/scripts3m/kv_sampler_mtp.py" --prefill-port 8100 --decode-port 8200 \
  --decode-host 127.0.0.1 --remote-gpu-ssh "$SSH_B" --interval 1 --duration 30000 \
  --output "$CASE_DIR/metrics.jsonl" > "$CASE_DIR/sampler.log" 2>&1 &
sampler=$!
date -Is > "$CASE_DIR/READY"
while [[ ! -e "$STOP" ]]; do
  if ! kill -0 "$sampler" 2>/dev/null; then
    echo "sampler exited" >&2
    exit 1
  fi
  sleep 5
done
kill "$sampler" 2>/dev/null
wait "$sampler" 2>/dev/null
exit 0
