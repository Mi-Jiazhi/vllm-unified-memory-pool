#!/usr/bin/env bash
# DeepSeek-V3.2 Base3 (Non-UKV PP2xTP4) 4P4D AgentX sweep on Cluster 1 (g1..g4).
# Fully detached: launched with setsid nohup so a parent shell SIGTERM cannot kill it.
set -uo pipefail

PY=/dockerdata/ukv3m/venv_hk0118/bin/python
B3_SCRIPT=/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_dsv32_base3.py
RUN_ROOT=/dockerdata/ukv3m/agentx_repro/runs4p4d
LOG=/tmp/dsv32_c1_base3_sweep.log

C1_PAIRS="g1:28.12.27.89:28.12.130.156 g2:28.12.25.24:28.12.131.237 g3:28.12.131.123:28.12.24.176 g4:28.12.129.138:28.12.26.16"
B3_COMMON="--pp-partition 31,30 --p-util 0.90 --d-util 0.90 --d-watermark 0.05 --p-chunk 8192 --duration 1800 --grace 600"

{
  echo "$(date -Is) === BASE3 SWEEP START ==="

  TAG_B192=dsv32_base3_pp2_3130_u90_wm05_p192_20261125
  rm -rf "$RUN_ROOT/$TAG_B192" && mkdir -p "$RUN_ROOT/$TAG_B192"
  echo "$(date -Is) === Base3 P192 (4x450GB = 1.8TB) ==="
  $PY -u "$B3_SCRIPT" --tag "$TAG_B192" --parallel 192 --front-port 8312 \
    --pool-gb 450 $B3_COMMON --pairs $C1_PAIRS \
    > "$RUN_ROOT/$TAG_B192/driver.log" 2>&1
  RC_B192=$?
  echo "$(date -Is) === Base3 P192 DONE rc=$RC_B192 ==="
  sleep 20

  TAG_B256=dsv32_base3_pp2_3130_u90_wm05_p256_20261125
  rm -rf "$RUN_ROOT/$TAG_B256" && mkdir -p "$RUN_ROOT/$TAG_B256"
  echo "$(date -Is) === Base3 P256 (4x600GB = 2.4TB) ==="
  $PY -u "$B3_SCRIPT" --tag "$TAG_B256" --parallel 256 --front-port 8312 \
    --pool-gb 600 $B3_COMMON --pairs $C1_PAIRS \
    > "$RUN_ROOT/$TAG_B256/driver.log" 2>&1
  RC_B256=$?
  echo "$(date -Is) === Base3 P256 DONE rc=$RC_B256 ==="

  echo "$(date -Is) DSV32_BASE3_SWEEP_DONE rc_p192=$RC_B192 rc_p256=$RC_B256"
} >> "$LOG" 2>&1
