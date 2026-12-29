#!/usr/bin/env bash
# Analyze the finished main-baseline cases on each group head and pull the
# results to agentx_12node_20261103/data/main_<sub>/: summary_<case>.json
# (analyze_12n.py), bn_<case>.json (extract_bn_12n.py, cases with an AIPerf
# window), and status / smoke / chunk_bench / orchestrator logs.
# Usage: collect_main.sh RUN_SUBDIR DIR [DIR ...]   (e.g. main_formal r1_A r1_B)
# WINDOW_SKIP=N: the three analyzers drop the first N s of the AIPerf window.
set -uo pipefail
SUB=${1:?run subdir}; shift
declare -A HEADS=([A]=28.12.130.71 [B]=28.12.131.123 [C]=28.12.26.15 [M]=28.12.25.175 [N]=28.12.27.241
                  [X]=28.12.27.241 [Y]=28.12.25.24
                  [U]=28.12.27.241 [V]=28.12.25.175 [G]=28.12.25.175 [W]=28.12.25.81
                  [Q]=28.12.27.241 [R]=28.12.128.59 [S]=28.12.26.15 [T]=28.12.26.15 [K]=28.12.25.88)
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
OUT=$(cd "$(dirname "$0")/.." && pwd)/data/$SUB
mkdir -p "$OUT"
for dir in "$@"; do
  head=${HEADS[${dir: -1}]}
  # shellcheck disable=SC2016
  $SSH root@"$head" bash -s -- "/dockerdata/ukv3m/agentx_repro/runs12n/$SUB/$dir" "${WINDOW_SKIP:-0}" <<'EOF' | tar -C "$OUT" -xf -
R=$1; SKIP=(--skip-seconds "$2"); S=/dockerdata/ukv3m/agentx_repro/scripts12n; PY=/dockerdata/.vllm_main/bin/python
T=$(mktemp -d); cd "$S"
cp "$R/orchestrator.log" "$T/orchestrator_$(basename "$R").log" 2>/dev/null
for case in "$R"/*_p*/; do
  c=$(basename "$case")
  # Only cases whose teardown finished (logs pulled from every host).
  grep -q teardown_end_wall "$case/status.json" 2>/dev/null || continue
  $PY analyze_12n.py --output "$T/summary_$c.json" "${SKIP[@]}" "$case" > "$T/analyze_$c.txt" 2>&1
  grep -q PROFILING "$case/perf_out/aiperf/logs/aiperf.log" 2>/dev/null \
    && $PY extract_bn_12n.py --output "$T/bn_$c.json" "${SKIP[@]}" "$case" > "$T/bn_$c.txt" 2>&1 \
    && $PY step_time_12n.py --output "$T/steptime_$c.json" "${SKIP[@]}" "$case" > "$T/steptime_$c.txt" 2>&1
  cp "$case/status.json" "$T/status_$c.json"
  for f in smoke chunk_bench; do [[ -f $case/$f.json ]] && cp "$case/$f.json" "$T/${f}_$c.json"; done
  # Per-P smokes of multi-P layouts (hooks with CASE_DIR=<case>/p<i>).
  for p in "$case"/p[0-9]; do [[ -f $p/smoke.json ]] && cp "$p/smoke.json" "$T/smoke_${c}_$(basename "$p").json"; done
done
tar -C "$T" -cf - . ; rm -rf "$T"
EOF
  echo "$dir: $(ls "$OUT" | grep -c "^summary_")" summaries in "$OUT"
done
