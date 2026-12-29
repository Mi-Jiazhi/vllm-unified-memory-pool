#!/usr/bin/env bash
# After C4 (sweep_spy_pair.sh's first run) is done, stop its E3 run cleanly
# and run sweep_spy_pair2.sh (C5 / E4 on headck4) instead.
set -u
cd /dockerdata/agentx_repro
R1=runs/sweep_headck3_ck1_spy_20261025_1853
until grep -q "all done" "$R1/orchestrator.log" 2>/dev/null; do sleep 20; done
for _ in $(seq 60); do
  pid=$(pgrep -f "run_case.py --run-root /dockerdata/agentx_repro/runs/sweep_headck3_ck0_spy_20261025_1853" | head -1)
  [[ -n "$pid" ]] && break
  sleep 5
done
if [[ -n "${pid:-}" ]]; then
  sleep 30
  kill -INT "$pid"
fi
while tmux has-session -t agentx_spy 2>/dev/null; do sleep 20; done
pkill -f "spy_window.sh /dockerdata/agentx_repro/runs/sweep_headck3_ck0" 2>/dev/null
bash /dockerdata/agentx_repro/sweep_spy_pair2.sh
