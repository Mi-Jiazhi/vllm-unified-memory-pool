#!/usr/bin/env bash
# Diagnostics only: once the AIPerf profiling bar of a formal run's case reaches
# AT_PCT, torch-profile D (UKV_D_PROFILER_ITERS steps; needs UKV_D_PROFILER_DIR
# on the engines). One capture per case.
# Usage: dprof_watch.sh RUN_DIR [AT_PCT] [D_URL]
set -u
RUN=${1:?run dir}; AT=${2:-40}; D_URL=${3:-http://127.0.0.1:8200}
while ! tail -1 "$RUN/orchestrator.log" 2>/dev/null | grep -q 'all done'; do
  sleep 20
  for log in "$RUN"/p*/*/client.log; do
    [[ -f "$log" ]] || continue
    case_dir=$(dirname "$log")
    [[ -f "$case_dir/dprof_started" ]] && continue
    pct=$(grep -ao 'Profiling: *[0-9]*%' "$log" | tail -1 | grep -o '[0-9]*')
    [[ -n "$pct" && "$pct" -ge "$AT" ]] || continue
    {
      date -Is
      curl -s --noproxy '*' -X POST "$D_URL/start_profile" -o /dev/null -w 'start %{http_code}\n'
      sleep 60
      curl -s --noproxy '*' -X POST "$D_URL/stop_profile" -o /dev/null -w 'stop %{http_code}\n'
      date -Is
    } > "$case_dir/dprof_started" 2>&1
  done
done
