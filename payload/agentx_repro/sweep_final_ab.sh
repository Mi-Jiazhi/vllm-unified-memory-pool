#!/usr/bin/env bash
# Final A/B on headck4 (step writes + offer dedup): step writes on / off,
# alternating, twice each, D staging sized for 128 decode rows. No probe, no
# py-spy. Waits for the running agentx_swap2 queue to finish first.
# Usage: sweep_final_ab.sh   (run inside tmux)
set -u
cd /dockerdata/agentx_repro
while tmux has-session -t agentx_swap2 2>/dev/null; do sleep 30; done
TS=$(date +%Y%m%d_%H%M)
for r in 1 2; do
  for step in 1 0; do
    run=$PWD/runs/sweep_headck4_final_ck${step}_${TS}_r$r
    echo "$run" > CURRENT_SWEEP
    env UKV_VARIANT_OVERRIDE=headck4 UKV_APC_RESTORE_TIMEOUT_S=60 \
      UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2 \
      UKV_STORE_CHECKPOINT_STEP_WRITE="$step" UKV_D_STAGING_MAX_BYTES=671088640 \
      bash scripts/run_sweep.sh "$run" ukv-store 128
  done
done
