#!/usr/bin/env bash
# Diagnostics only: long-step report of AgentX p64 runs (T3), run from the B
# host of pair jia.
# Usage: t3_report.sh OUT_DIR NAME=RUNS3M_REL [NAME=RUNS3M_REL ...]
#   e.g. t3_report.sh /tmp/t3rep g1=m3opt_t3_1104/g1_m3_p64_q2opt4 \
#        f1=q2c_opt_1103/f1_m3_p64_q2opt e2=q2b_dstep_1102/e2_m2_p64
# Copies A's dstep to OUT/NAME/a, B's (local) to OUT/NAME/b and the AIPerf
# export to OUT/NAME/case/, then runs report_data_q2.py over the AIPerf formal
# window (start_time + 1800 s) minus 120 s after the D profile trigger
# (dprof_started), writing OUT/report.json. Each run's window goes to
# OUT/NAME/window ("T0 T1 X0 X1"), reusable by retire_long.py, retire_corr.py,
# cross_stage.py and seg_quantiles.py.
set -eu
OUT=${1:?out dir}; shift
A=/dockerdata/agentx_repro
PY=/dockerdata/vllm-unified-memory-pool/.venv/bin/python
mkdir -p "$OUT"
SPECS=""
for spec in "$@"; do
  name=${spec%%=*}; rel=${spec#*=}; src=$A/runs3m/$rel; dst=$OUT/$name
  mkdir -p "$dst/a" "$dst/b" "$dst/case/perf_out/aiperf"
  scp -q "28.12.25.181:$src/dstep/*.jsonl" "$dst/a/"
  cp "$src"/dstep/*.jsonl "$dst/b/"
  scp -q "28.12.25.181:$src/p64/*/perf_out/aiperf/profile_export_aiperf.json" "$dst/case/perf_out/aiperf/"
  prof=$(ssh 28.12.25.181 "head -1 $src/p64/*/dprof_started")
  read -r T0 T1 X0 X1 < <("$PY" - "$dst/case/perf_out/aiperf/profile_export_aiperf.json" "$prof" <<'EOF'
import datetime, json, sys
start = json.load(open(sys.argv[1]))['start_time']
t0 = datetime.datetime.fromisoformat(start).replace(
    tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp()
x0 = datetime.datetime.fromisoformat(sys.argv[2]).timestamp()
print(t0, t0 + 1800, x0, x0 + 120)
EOF
)
  echo "$T0 $T1 $X0 $X1" > "$dst/window"
  SPECS="$SPECS $name=$dst:$T0:$T1:$X0:$X1"
done
# shellcheck disable=SC2086
"$PY" "$A/diag_dstep/report_data_q2.py" "$OUT/report.json" $SPECS
