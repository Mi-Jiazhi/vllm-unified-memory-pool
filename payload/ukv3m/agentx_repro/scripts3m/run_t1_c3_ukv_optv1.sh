#!/usr/bin/env bash
# Task 1 Queue on Cluster 3 (28.12.131.79, 28.12.129.205, 28.12.26.57, 28.12.25.81)
# Runs UKV TP4 Opt v1 for DS-V3.2 (P40/56/72/88) and GLM-5.1 (P8/16/24)
set -uo pipefail

S3=/dockerdata/ukv3m/agentx_repro/scripts3m
P1_A=28.12.131.79
P1_B=28.12.129.205
P2_A=28.12.26.57
P2_B=28.12.25.81
PORT=8351

for P in 40 56 72 88; do
  echo "[$(date -Is)] === [C3 UKV Opt v1] START DS-V3.2 P${P} ==="
  bash "$S3/run_dsv32_isl135k_ukv_opt_v1_point.sh" "$P" "$PORT" "$P1_A" "$P1_B" "$P2_A" "$P2_B" \
    || echo "[$(date -Is)] WARN: DS-V3.2 UKV P${P} exited with $?"
done

for P in 8 16 24; do
  echo "[$(date -Is)] === [C3 UKV Opt v1] START GLM-5.1 P${P} ==="
  bash "$S3/run_glm51_isl149k_ukv_opt_v1_point.sh" "$P" "$PORT" "$P1_A" "$P1_B" "$P2_A" "$P2_B" \
    || echo "[$(date -Is)] WARN: GLM-5.1 UKV P${P} exited with $?"
done

echo "[$(date -Is)] === [C3 UKV Opt v1] ALL 7 TASK-1 RUNS COMPLETE ==="
