#!/usr/bin/env bash
# UKV TP4 P96 with 4 targeted Prefill/Proxy fixes on 32 GPUs (28.12.131.79, 28.12.129.205, 28.12.26.57, 28.12.25.175):
#   Fix 1: Keep c2k + SJF1 + MAX_COLD_RUNNING=1 + COLD_PROGRESS_EVERY=3 (bounded cold WIP + stride progress, zero convoy)
#   Fix 2: UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512 (skip tiny L3 loads -> compute inline)
#   Fix 3: UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1 (unblock async L3 prefetch for short hot reqs behind cold running)
#   Fix 4: UKV_PROXY_STICKY_P_KV_CAP=0.92 + UKV_PROXY_STICKY_IGNORE_P_WAIT=1 (protect L1-warm sticky sessions)
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-160k-win-isl135k
HOSTS=(28.12.131.79 28.12.129.205 28.12.26.57 28.12.25.175)
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

TAG="p96_r12_popt_c2k_4fix_v2"
mkdir -p "$BASE/ukv_tp4"

for h in "${HOSTS[@]}"; do
  timeout 20 "${SSH_CMD[@]}" root@"$h" \
    'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
done
wait
sleep 5

rm -rf "$BASE/ukv_tp4/$TAG"
echo "[$(date -Is)] === DS-V3.2 P96 (ISL~135K) UKV TP4 4-Fix ($TAG) on ${HOSTS[*]} ==="

export UKV_PROXY_STICKY_P_KV_CAP=0.92
export UKV_PROXY_STICKY_IGNORE_P_WAIT=1

"$PY" -u "$S3/run_4p4d_dsv32_dp4.py" \
  --run-root "$BASE/ukv_tp4" \
  --tag "$TAG" \
  --dataset-dir "$DATASET_DIR" \
  --front-port 8344 \
  --pairs p1:28.12.131.79:28.12.129.205 p2:28.12.26.57:28.12.25.175 \
  --parallel 96 --duration 1800 --grace 600 \
  --max-context-length 160000 \
  --enable-mtp --mtp-k 1 \
  --sticky-prefill --c4a-permute-keys swap \
  --nvls --nvls-leader-only --persistent-ctas 4 \
  --ratio 0.12 --p-util 0.94 --d-util 0.93 --d-watermark 0.02 \
  --p-chunk 2048 --pp-async-metadata 1 \
  --producer-sjf 1 --producer-sjf-aging-tok-s 512.0 \
  --pp-partition 31,30 \
  --pool-all-hosts --pool-gb 600 \
  --max-new-reqs-per-decode-step 4 \
  --numa-pin --live-soft-caps-only --session-balance-weight 2.0 \
  --extra-p-env "UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=0.0 UNIFIED_KV_PRODUCER_SJF_STARVE_AFTER_S=0.0 UNIFIED_KV_PRODUCER_SJF_MAX_KV_USAGE=0.0 UNIFIED_KV_PRODUCER_SJF_MAX_COLD_RUNNING=2 UNIFIED_KV_PRODUCER_SJF_COLD_THRESHOLD_TOKENS=16384 UNIFIED_KV_PRODUCER_SJF_COLD_PROGRESS_EVERY=2 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512 UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1" \
  --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1" \
  || echo "WARN: UKV TP4 P96 4-Fix exited with $?"

echo "[$(date -Is)] === ANALYZING $BASE/ukv_tp4/$TAG ==="
"$PY" "$SC/analyze_12n.py" --output "$BASE/ukv_tp4/$TAG/summary_full.json" "$BASE/ukv_tp4/$TAG" || true
"$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$BASE/ukv_tp4/$TAG/summary_steady900.json" "$BASE/ukv_tp4/$TAG" || true
echo "[$(date -Is)] === DONE ($TAG) ==="
