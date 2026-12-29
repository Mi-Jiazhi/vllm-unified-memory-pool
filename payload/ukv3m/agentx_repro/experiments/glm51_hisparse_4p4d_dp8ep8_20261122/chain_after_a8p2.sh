#!/usr/bin/env bash
set -euo pipefail

A8P2_DIR=/dockerdata/ukv3m/agentx_repro/runs12n/glm51_hisparse_4p4d_A8p2_nomtp_humming_u93_wm05_nostore_sweep_p64_256_320_384_20261122
DP8_SCRIPT=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_dp8ep8_20261122/run_glm51_hisparse_4p4d_a8dp8_nomtp_sweep_p64_128_192_256_320_384.sh
DP8_DIR=/dockerdata/ukv3m/agentx_repro/runs12n/glm51_hisparse_4p4d_A8dp8_nomtp_humming_p93_d93_wm05_nostore_sweep_p64_128_192_256_320_384_20261122

echo "$(date -Is) [chain] Waiting for A8p2 sweep ($A8P2_DIR) to complete..."
while true; do
  if grep -q "all done" "$A8P2_DIR/orchestrator.log" 2>/dev/null; then
    echo "$(date -Is) [chain] Detected 'all done' in A8p2 orchestrator.log"
    break
  fi
  sleep 30
done

# Give teardown a moment to ensure all GPUs are clean
sleep 15
echo "$(date -Is) [chain] Launching A8dp8 (DP8+EP8) sweep: P64/128/192/256/320/384..."
mkdir -p "$DP8_DIR"
exec bash "$DP8_SCRIPT" > "$DP8_DIR/driver.log" 2>&1
