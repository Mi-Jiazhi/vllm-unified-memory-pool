#!/usr/bin/env bash
# Diagnostics only: collect and summarise one T2 churn case (churn_decode_hook +
# diag_dstep), run from the B host of pair jia.
# Usage: t2_collect.sh RUN_NAME CASE_NAME [OUT_ROOT]
#   RUN_NAME   runs3m/<RUN_NAME> (e.g. m3opt_base_1104), CASE_NAME e.g. t2_q2opt
# Copies A's dstep to OUT/a, B's (local) to OUT/b, churn.json to OUT/, then
# prints the churn ITL summary, report_data_q2.py's long-step classes over the
# churn window (OUT.json) and worker_segs.py (OUT/worker_segs.json).
set -eu
RUN=${1:?run}; NAME=${2:?case}; ROOT=${3:-/tmp/t2}
A=/dockerdata/agentx_repro; PY=/dockerdata/vllm-unified-memory-pool/.venv/bin/python
SRC=$A/runs3m/$RUN/$NAME; OUT=$ROOT/$NAME
mkdir -p "$OUT/a" "$OUT/b"
scp -q "28.12.25.181:$SRC/dstep/*.jsonl" "$OUT/a/"
cp "$SRC"/dstep/*.jsonl "$OUT/b/"
scp -q "28.12.25.181:$SRC/p*/*/churn.json" "$OUT/churn.json"
read -r T0 T1 < <("$PY" -c "import json; w=json.load(open('$OUT/churn.json'))['window_epoch']; print(w[0], w[1])")
"$PY" - "$OUT/churn.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print('steady_itl', d['steady_itl'])
print('per_minute', d['steady_itl_per_minute'])
print('churn', {k: v for k, v in d['churn'].items() if k != 'itl'}, 'churn_itl_mean', d['churn']['itl']['itl_ms_mean'])
print('d_running', d['d_running'], 'errors', d['errors'][:3])
EOF
"$PY" "$A/diag_dstep/report_data_q2.py" "$OUT.json" "$NAME=$OUT:$T0:$T1" | tail -1
"$PY" - "$OUT.json" "$NAME" <<'EOF'
import json, sys
v = json.load(open(sys.argv[1]))[sys.argv[2]]
print({k: v[k] for k in ('steps', 'median_ms', 'mean_ms', 'max_ms', 'batch_mean', 'long', 'long_total')})
print('seg_ms_per_step', v['seg_ms_per_step'])
for k in ('slow_schedule', 'slow_free'):
    print(k, {x: v[k][x] for x in ('count', 'p50_ms', 'p90_ms', 'max_ms')}, list(v[k]['stack_share'].items())[:4])
for w in v['worker_pairs'][:6]:
    print('  ', w)
print(v['workers'])
EOF
"$PY" "$A/diag_dstep/worker_segs.py" "$OUT" "$T0" "$T1" > "$OUT/worker_segs.json"
"$PY" - "$OUT/worker_segs.json" <<'EOF'
import json, sys
for stage, v in json.load(open(sys.argv[1])).items():
    print(stage, 'normal', v['normal'], 'long', v['long'])
    for k, s in list(v['segments'].items())[:7]:
        print(f'   {k:34s} {s}')
EOF
