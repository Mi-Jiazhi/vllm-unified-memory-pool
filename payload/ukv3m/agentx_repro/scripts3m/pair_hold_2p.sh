#!/usr/bin/env bash
# run_case_3m.py hook for ukv-2p-store (two pure Store-Prefill PP2xTP4 engines on
# :8100 and :8101): verify both engines answer chat completions, sample :8100 ("prefill")
# and :8101 ("decode") + both hosts' GPUs at 1 Hz into CASE_DIR/metrics.jsonl, and
# hold READY until STOP_FILE exists.
set -euo pipefail
STOP=${1:?stop file}
"$VLLM_PYTHON" - <<'PY'
import json, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for port in (8100, 8101):
    req = urllib.request.Request(
        f'http://127.0.0.1:{port}/v1/chat/completions',
        data=json.dumps({
            'model': 'dsv4-flash',
            'messages': [{'role': 'user', 'content': '法国的首都是哪座城市？只回答城市名。'}],
            'max_tokens': 1,
            'temperature': 0,
            'return_token_ids': True,
        }).encode(),
        headers={'Content-Type': 'application/json'},
    )
    resp = json.loads(opener.open(req, timeout=120).read().decode())
    assert resp.get('prompt_token_ids'), f'port {port} missing prompt_token_ids: {resp}'
print('ukv-2p-store smoke ok on :8100 and :8101')
PY
set +e
SSH_B="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -p ${PAIR_B_SSH_PORT:-22} root@$PAIR_B"
"$CLIENT_PY" "$AGX_ROOT/scripts3m/kv_sampler_mtp.py" --prefill-port 8100 --decode-port 8101 \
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
