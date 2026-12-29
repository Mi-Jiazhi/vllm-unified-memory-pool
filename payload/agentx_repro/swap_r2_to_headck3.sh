#!/usr/bin/env bash
# When the headck2 sweep's r1 is done, stop its r2 cleanly (SIGINT to
# run_case.py: engines, store and MPS are torn down) and run headck3 with
# the local-hit probe instead.
set -u
cd /dockerdata/agentx_repro
R1=runs/sweep_headck2_ck1_t60_20261025_1552_r1
until grep -q "all done" "$R1/orchestrator.log" 2>/dev/null; do sleep 20; done
for _ in $(seq 60); do
  pid=$(pgrep -f "run_case.py --run-root /dockerdata/agentx_repro/runs/sweep_headck2_ck1_t60_20261025_1552_r2" | head -1)
  [[ -n "$pid" ]] && break
  sleep 5
done
if [[ -n "${pid:-}" ]]; then
  sleep 30
  kill -INT "$pid"
fi
while tmux has-session -t agentx_ck2 2>/dev/null; do sleep 20; done
UKV_HIT_PROBE=1 bash /dockerdata/agentx_repro/sweep_headck.sh 1 1 headck3
