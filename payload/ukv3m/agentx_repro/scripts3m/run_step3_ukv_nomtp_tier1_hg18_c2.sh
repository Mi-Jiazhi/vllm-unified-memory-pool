#!/usr/bin/env bash
set -euo pipefail

PY=/dockerdata/ukv3m/venv_hk0118/bin/python
SCRIPT=/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py
RUN_ROOT=/dockerdata/ukv3m/agentx_repro/runs4p4d

for P in 192 256 128; do
  TAG="glm51_ukv_dp4ep4_nomtp_tier1_hg18_4038_p${P}_20261122"
  mkdir -p "${RUN_ROOT}/${TAG}"
  echo "$(date -Is) === Starting 64-card 4P4D UKV No-MTP Tier1+hg18 (40,38) P${P} (${TAG}) ==="
  "$PY" "$SCRIPT" \
    --tag "$TAG" \
    --parallel "$P" \
    --duration 1800 \
    --grace 600 \
    --ratio 0.20 \
    --tb-slots 1024 \
    --p-util 0.94 \
    --d-util 0.90 \
    --p-chunk 4096 \
    --sync-bq 1 \
    --pp-max-pending-sends 2 \
    --pp-partition 40,38 \
    --no-mtp \
    --producer-sjf 1 \
    --producer-sjf-aging-tok-s 4096.0 \
    --c4a-permute 1 \
    --ws-mult 2 \
    --warm-read-chunk 2048 \
    --warm-max-inflight 2 \
    --hg18-decode-opts 1 \
    --max-new-reqs-per-decode-step 2 \
    --decode-token-soft-cap 2350000 \
    --dp-kv-token-soft-cap 880000 \
    --handoff-inflight-soft-cap 10 \
    --metrics-poll-interval 0.5 \
    > "${RUN_ROOT}/${TAG}/driver.log" 2>&1
  echo "$(date -Is) === Finished P${P} (${TAG}) exit=$? ==="
done
echo "$(date -Is) === ALL STEP 3 UKV NO-MTP RUNS COMPLETED ==="
