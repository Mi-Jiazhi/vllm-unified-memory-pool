#!/usr/bin/env bash
# 32-Card (4x8 H20-3e) 2P2D Mistral-Large-4-1T-A52B-NVFP4 (No-MTP, 786K max_len, ISL ~512K)
# Formal 3-Way Comparison Suite: Base DP8 / HiSparse DP8 (64G/rank) / UKV TP4 (P-Opt: c2k+SJF+MinL)
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
SM=/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n

RUN_BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_isl512k_20261129/mistral4
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-750k-win-isl512k

# 32-card dedicated Taiji cluster (8b1d8045a1f3303101a2245eab38570d)
H0=28.12.130.156
H1=28.12.26.167
H2=28.12.25.181
H3=28.12.129.138
HOSTS=("$H0" "$H1" "$H2" "$H3")

PARALLEL=${PARALLEL:-32}
DURATION=${DURATION:-1800}
GRACE=${GRACE:-600}
MAX_MODEL_LEN=786432
MAX_CTX_LEN=750000

mkdir -p "$RUN_BASE/base_dp8" "$RUN_BASE/hisparse_dp8" "$RUN_BASE/ukv_tp4"

drop_caches_cluster() {
  for h in "${HOSTS[@]}"; do
    ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p 36022 root@"$h" \
      'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait
  sleep 5
}

analyze_case() {
  local dir=$1
  echo "[$(date -Is)] === ANALYZING $dir ==="
  "$PY" "$SC/analyze_12n.py" --output "$dir/summary_full.json" "$dir" || true
  "$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$dir/summary_steady900.json" "$dir" || true
}

# 1) UKV TP4 (P-Opt: WP-P1~P4 c2k+SJF+MinL + NVLS v4 + BSI + IPC Warm + Deferred Ring)
echo "[$(date -Is)] === [1/3] Mistral-4 2P2D P${PARALLEL} (ISL~512K) UKV TP4 (P-Opt) ==="
drop_caches_cluster
rm -rf "$RUN_BASE/ukv_tp4/p${PARALLEL}_r12_popt_c2k_minl"
MISTRAL_MAX_MODEL_LEN="$MAX_MODEL_LEN" MISTRAL_CSA_PAGE_SIZE=16 \
  "$PY" -u "$SM/run_4p4d_mistral4_dp4.py" \
  --run-root "$RUN_BASE/ukv_tp4" \
  --tag "p${PARALLEL}_r12_popt_c2k_minl" \
  --dataset-dir "$DATASET_DIR" \
  --front-port 8375 \
  --pairs "t1:${H0}:${H1}" "t2:${H2}:${H3}" \
  --parallel "$PARALLEL" --duration "$DURATION" --grace "$GRACE" \
  --max-context-length "$MAX_CTX_LEN" \
  --sticky-prefill --c4a-permute-keys swap \
  --nvls --persistent-ctas 4 \
  --ratio 0.12 --p-util 0.94 --d-util 0.93 --d-watermark 0.02 \
  --p-chunk 2048 --pp-async-metadata 1 \
  --producer-sjf 1 --producer-sjf-aging-tok-s 512.0 \
  --pp-partition 35,37 \
  --pool-all-hosts --pool-gb 600 \
  --max-new-reqs-per-decode-step 4 \
  --numa-pin --live-soft-caps-only --session-balance-weight 2.0 \
  --decode-token-soft-cap 2400000 --dp-kv-token-soft-cap 1150000 \
  --extra-p-env "UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=0.0 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512" \
  --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1" \
  || echo "WARN: UKV TP4 P-Opt exited with $?"
analyze_case "$RUN_BASE/ukv_tp4/p${PARALLEL}_r12_popt_c2k_minl"

# 2) Base DP8 (pure HBM, PP1 x DP8+EP8)
echo "[$(date -Is)] === [2/3] Mistral-4 2P2D P${PARALLEL} (ISL~512K) Base DP8 ==="
drop_caches_cluster
rm -rf "$RUN_BASE/base_dp8/p${PARALLEL}/base_dp8_p${PARALLEL}"
"$PY" -u "$SM/run_2p2d_mistral4_dp8_agentx.py" \
  --sys-tag base_dp8 \
  --run-dir "$RUN_BASE/base_dp8/p${PARALLEL}/base_dp8_p${PARALLEL}" \
  --dataset-dir "$DATASET_DIR" \
  --p-hosts "$H0" "$H1" \
  --d-hosts "$H2" "$H3" \
  --proxy-port 8198 \
  --store-master-port 50058 \
  --store-shard-gb 600 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-context-length "$MAX_CTX_LEN" \
  --p-util 0.95 --d-util 0.93 --d-watermark 0.05 \
  --parallel "$PARALLEL" --duration "$DURATION" --grace "$GRACE" \
  || echo "WARN: Base DP8 exited with $?"
analyze_case "$RUN_BASE/base_dp8/p${PARALLEL}/base_dp8_p${PARALLEL}"

# 3) HiSparse DP8 (64 GiB/rank = 512 GiB/node Host pool, strict 1-bit parity with Base DP8)
echo "[$(date -Is)] === [3/3] Mistral-4 2P2D P${PARALLEL} (ISL~512K) HiSparse DP8 ==="
drop_caches_cluster
rm -rf "$RUN_BASE/hisparse_dp8/p${PARALLEL}/hisparse_dp8_p${PARALLEL}"
"$PY" -u "$SM/run_2p2d_mistral4_dp8_agentx.py" \
  --sys-tag hisparse_dp8 \
  --run-dir "$RUN_BASE/hisparse_dp8/p${PARALLEL}/hisparse_dp8_p${PARALLEL}" \
  --dataset-dir "$DATASET_DIR" \
  --p-hosts "$H0" "$H1" \
  --d-hosts "$H2" "$H3" \
  --proxy-port 8198 \
  --store-master-port 50058 \
  --store-shard-gb 600 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-context-length "$MAX_CTX_LEN" \
  --p-util 0.95 --d-util 0.93 --d-watermark 0.05 \
  --host-pool-gib-per-dp 64 \
  --parallel "$PARALLEL" --duration "$DURATION" --grace "$GRACE" \
  || echo "WARN: HiSparse DP8 exited with $?"
analyze_case "$RUN_BASE/hisparse_dp8/p${PARALLEL}/hisparse_dp8_p${PARALLEL}"

echo "[$(date -Is)] === ALL 3 MISTRAL-4 2P2D P${PARALLEL} (ISL~512K) RUNS COMPLETED ==="
