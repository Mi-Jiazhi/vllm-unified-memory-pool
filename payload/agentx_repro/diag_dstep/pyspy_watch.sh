#!/usr/bin/env bash
# Diagnostics only: once the AIPerf profiling bar of a formal run reaches
# AT_PCT, py-spy-record (native frames, idle threads, per thread) the TP0
# decode worker of each pipeline stage for DUR seconds. Writes
# <case>/pyspy_<host>_<pid>.txt (collapsed stacks). One capture per case.
# Usage: pyspy_watch.sh RUN_DIR [AT_PCT] [DUR]
set -u
RUN=${1:?run dir}; AT=${2:-50}; DUR=${3:-60}
PYSPY=${PYSPY:-/dockerdata/vllm-unified-memory-pool/.venv/bin/py-spy}
source "$(dirname "$0")/../scripts3m/pair_jia.env"
while ! tail -1 "$RUN/orchestrator.log" 2>/dev/null | grep -q 'all done'; do
  sleep 20
  for log in "$RUN"/p*/*/client.log; do
    [[ -f "$log" ]] || continue
    case_dir=$(dirname "$log")
    [[ -f "$case_dir/pyspy_started" ]] && continue
    pct=$(grep -ao 'Profiling: *[0-9]*%' "$log" | tail -1 | grep -o '[0-9]*')
    [[ -n "$pct" && "$pct" -ge "$AT" ]] || continue
    date -Is > "$case_dir/pyspy_started"
    # Decode workers are the TP0 workers whose engine was started as kv_consumer.
    capture="for p in \$(ps -eo pid,args | grep -E 'VLLM::Worker_PP[01]_TP0' | grep -v grep | awk '{print \$1}'); do
      ps -o args= -p \$(ps -o ppid= -p \$p) | grep -q kv_consumer || continue
      $PYSPY record --native --idle --threads --rate 20 --duration $DUR --format raw \
        --output $case_dir/pyspy_\$(hostname -s)_\$p.txt --pid \$p > $case_dir/pyspy_\$(hostname -s)_\$p.log 2>&1 &
    done; wait"
    bash -c "$capture" &
    ssh -p "$PAIR_B_SSH_PORT" "root@$PAIR_B" "$capture" &
    wait
    ls "$case_dir"/pyspy_* >> "$case_dir/pyspy_started" 2>&1
  done
done
