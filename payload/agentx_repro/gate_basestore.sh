#!/usr/bin/env bash
# Smoke (p2, 240 s) the Mooncake baseline with P's CPU offload replaced by the
# Mooncake store (mooncake-store); if it passes the guide's section 5.1 checks,
# P wrote to the store and no engine died, run p128 REPEATS times back to back.
# Usage: gate_basestore.sh [REPEATS]   (run inside tmux)
. /dockerdata/agentx_repro/env.sh
S=/dockerdata/agentx_repro/scripts
REPEATS=${1:-2}
TS=$(date +%Y%m%d_%H%M)
R=/dockerdata/agentx_repro/runs/gate_basestore_$TS
mkdir -p "$R"
exec >>"$R/orchestrator.log" 2>&1
echo "$(date -Is) start mooncake-store smoke"
"$CLIENT_PY" "$S/run_case.py" --run-root "$R/mooncake-store" --cases 2:240 --deployment mooncake-store \
  --model-path "$MODEL_PATH" --dataset-dir "$DATASET_DIR" --hf-home "$HF_HOME" \
  --vllm-python "$BASE_PY" --client-python "$CLIENT_PY"
rc=$?
echo "$(date -Is) end mooncake-store smoke exit=$rc"
C=$(ls -d "$R/mooncake-store"/*_p2)
if [[ $rc -eq 0 ]] && "$CLIENT_PY" "$S/analyze.py" --output "$R/summary_mooncake-store.json" --case "$(basename "$C")" "$C" &&
   "$CLIENT_PY" - "$R/summary_mooncake-store.json" "$C" <<'PY'
import json, re, sys
from pathlib import Path
r = json.load(open(sys.argv[1]))[0]
case = Path(sys.argv[2])
h = r['kv_handoff']
ok = (r['lanes'].get('profiling_errors') == 0 and h['p_missing_transfer_id_warnings'] == 0
      and h['p_send_timeouts'] == 0 and h['p_ready_timeouts'] == 0 and h['d_external_hit_rate'] == 1.0
      and r['thinking_high_injected'] and r['profile_requests'] > 0)
last = None
for line in open(case / 'metrics.jsonl'):
    if line.strip():
        rec = json.loads(line)
        if rec.get('prefill'):
            last = rec['prefill']
saved = sum(v for k, v in (last or {}).items()
            if k.startswith('vllm:mooncake_store_operation_bytes_total') and 'save_put' in k)
failed = sum(v for k, v in (last or {}).items()
             if k.startswith('vllm:mooncake_store_operation_failed_keys_total'))
fatal = len(re.findall(r'EngineCore encountered a fatal error|Traceback', (case / 'prefill.log').read_text(errors='ignore')))
ok = ok and saved > 0 and failed == 0 and fatal == 0
print('gate', r['case'], 'PASS' if ok else 'FAIL', r['profile_requests'], h, r['lanes'],
      f'store_saved_GiB={saved / 2**30:.2f}', 'failed_keys', failed, 'fatal', fatal)
sys.exit(0 if ok else 1)
PY
then
  touch "$R/SMOKE_PASSED"
  for i in $(seq "$REPEATS"); do
    SW=runs/sweep_basestore_${TS}_r$i
    echo "$(date -Is) starting sweep $SW"
    echo "$SW" > /dockerdata/agentx_repro/CURRENT_SWEEP
    "$S/run_sweep.sh" "/dockerdata/agentx_repro/$SW" "mooncake-store" 128
  done
  echo "$(date -Is) all repeats done"
else
  touch "$R/SMOKE_FAILED"
fi
