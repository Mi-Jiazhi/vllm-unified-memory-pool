#!/usr/bin/env bash
# Smoke (p2, 240 s) Unified KV with the Mooncake store off (ukv-head) and on
# (ukv-store); if both pass the guide's section 5.1 checks (and the store case
# exported prefixes), run both at the given parallel levels.
# Usage: gate_store.sh PARALLEL [PARALLEL ...]   (run inside tmux)
. /dockerdata/agentx_repro/env.sh
S=/dockerdata/agentx_repro/scripts
PARALLELS=("$@")
[[ ${#PARALLELS[@]} -eq 0 ]] && PARALLELS=(128)
TS=$(date +%Y%m%d_%H%M)
R=/dockerdata/agentx_repro/runs/gate_store_$TS
mkdir -p "$R"
exec >>"$R/orchestrator.log" 2>&1
ok=1
for dep in ukv-head ukv-store; do
  echo "$(date -Is) start $dep smoke"
  "$CLIENT_PY" "$S/run_case.py" --run-root "$R/$dep" --cases 2:240 --deployment "$dep" \
    --model-path "$MODEL_PATH" --dataset-dir "$DATASET_DIR" --hf-home "$HF_HOME" \
    --vllm-python "$UKV_PY" --client-python "$CLIENT_PY"
  rc=$?
  echo "$(date -Is) end $dep smoke exit=$rc"
  C=$(ls -d "$R/$dep"/*_p2)
  if [[ $rc -eq 0 ]] && "$CLIENT_PY" "$S/analyze.py" --output "$R/summary_$dep.json" --case "$(basename "$C")" "$C" &&
     "$CLIENT_PY" - "$R/summary_$dep.json" "$C" "$dep" <<'PY'
import json, re, sys
from pathlib import Path
r = json.load(open(sys.argv[1]))[0]
case, dep = Path(sys.argv[2]), sys.argv[3]
h = r['kv_handoff']
ok = (r['lanes'].get('profiling_errors') == 0 and h['p_missing_transfer_id_warnings'] == 0
      and h['p_send_timeouts'] == 0 and h['p_ready_timeouts'] == 0 and h['d_external_hit_rate'] == 1.0
      and r['thinking_high_injected'] and r['profile_requests'] > 0)
log = (case / 'prefill.log').read_text(errors='ignore')
exports = {kind: len(re.findall(rf'Mooncake export {kind}:', log)) for kind in ('queued', 'done', 'skipped')}
fatal = len(re.findall(r'EngineCore encountered a fatal error', log))
if dep == 'ukv-store':
    ok = ok and exports['done'] > 0
ok = ok and fatal == 0
print('gate', r['case'], 'PASS' if ok else 'FAIL', r['profile_requests'], h, r['lanes'], exports, 'fatal', fatal)
sys.exit(0 if ok else 1)
PY
  then :; else ok=0; break; fi
done
if [[ $ok -eq 1 ]]; then
  touch "$R/SMOKE_PASSED"
  echo "$(date -Is) starting sweep sweep_store_$TS"
  echo "runs/sweep_store_$TS" > /dockerdata/agentx_repro/CURRENT_SWEEP
  "$S/run_sweep.sh" "/dockerdata/agentx_repro/runs/sweep_store_$TS" "ukv-head ukv-store" "${PARALLELS[@]}"
else
  touch "$R/SMOKE_FAILED"
fi
