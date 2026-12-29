#!/usr/bin/env bash
# p128 AgentX for checkpoint step writes (PLAN_store_checkpoint_step_write.md
# §7.2): C1 = E1 (handoff export, 2 trailing tails) + step writes, REPEATS
# runs back to back so the GPUs never sit idle between them.
# Usage: sweep_headck.sh [REPEATS] [STEP_WRITE] [VARIANT]   (run inside tmux)
set -u
cd /dockerdata/agentx_repro
REPEATS=${1:-2}
STEP=${2:-1}
VARIANT=${3:-headck}
TS=$(date +%Y%m%d_%H%M)
for r in $(seq "$REPEATS"); do
  run=$PWD/runs/sweep_${VARIANT}_ck${STEP}_t60_${TS}_r$r
  echo "$run" > CURRENT_SWEEP
  env UKV_VARIANT_OVERRIDE=$VARIANT UKV_APC_RESTORE_TIMEOUT_S=60 \
    UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2 \
    UKV_STORE_CHECKPOINT_STEP_WRITE="$STEP" \
    bash scripts/run_sweep.sh "$run" ukv-store 128
done
