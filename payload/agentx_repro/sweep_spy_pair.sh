#!/usr/bin/env bash
# C4 (headck3, step writes on) then E3 (headck3, off), probe on, py-spy at
# each window start. Usage: sweep_spy_pair.sh   (run inside tmux)
set -u
cd /dockerdata/agentx_repro
TS=$(date +%Y%m%d_%H%M)
for step in 1 0; do
  run=$PWD/runs/sweep_headck3_ck${step}_spy_${TS}
  echo "$run" > CURRENT_SWEEP
  bash /dockerdata/agentx_repro/spy_window.sh "$run" "$run.spy" &
  env UKV_VARIANT_OVERRIDE=headck3 UKV_APC_RESTORE_TIMEOUT_S=60 \
    UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2 \
    UKV_STORE_CHECKPOINT_STEP_WRITE="$step" UKV_HIT_PROBE=1 \
    bash scripts/run_sweep.sh "$run" ukv-store 128
  kill %1 2>/dev/null
done
