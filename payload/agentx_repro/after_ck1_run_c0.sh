#!/usr/bin/env bash
# Wait for the agentx_ck1 tmux session (C1 r1/r2) to end, then run C0
# (headck, step writes off) once on the same day as the control.
while tmux has-session -t agentx_ck1 2>/dev/null; do sleep 60; done
bash /dockerdata/agentx_repro/sweep_headck.sh 1 0
