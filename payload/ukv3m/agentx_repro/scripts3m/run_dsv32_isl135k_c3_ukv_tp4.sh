#!/usr/bin/env bash
# Cluster 3 (28.12.128.230, 28.12.25.24, 28.12.27.109, 28.12.131.138): DeepSeek-V3.2 ISL~135K UKV TP4 (P32 -> P64)
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-160k-win-isl135k
C3_HOSTS=(28.12.128.230 28.12.25.24 28.12.27.109 28.12.131.138)
SSH_C3=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

mkdir -p "$BASE/ukv_tp4"

drop_caches_c3() {
  for h in "${C3_HOSTS[@]}"; do
    timeout 20 "${SSH_C3[@]}" root@"$h" \
      'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait
  sleep 5
}

analyze_run() {
  local dir=$1
  echo "[$(date -Is)] === [C3 UKV TP4] ANALYZING $dir ==="
  "$PY" "$SC/analyze_12n.py" --output "$dir/summary_full.json" "$dir" || true
  "$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$dir/summary_steady900.json" "$dir" || true
}

for PAR in 32 64; do
  TAG="p${PAR}_r12_popt_c2k"
  echo "[$(date -Is)] === [C3 UKV TP4] Starting DS-V3.2 P${PAR} (ISL~135K) on ${C3_HOSTS[*]} ==="
  drop_caches_c3
  rm -rf "$BASE/ukv_tp4/$TAG"
  "$PY" -u "$S3/run_4p4d_dsv32_dp4.py" \
    --run-root "$BASE/ukv_tp4" \
    --tag "$TAG" \
    --dataset-dir "$DATASET_DIR" \
    --front-port 8342 \
    --pairs u1:28.12.128.230:28.12.25.24 u2:28.12.27.109:28.12.131.138 \
    --parallel "$PAR" --duration 1800 --grace 600 \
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
    --extra-p-env "UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=0.0 UNIFIED_KV_PRODUCER_SJF_STARVE_AFTER_S=0.0 UNIFIED_KV_PRODUCER_SJF_MAX_KV_USAGE=0.0 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=0" \
    --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1" \
    || echo "WARN: C3 UKV TP4 P${PAR} exited with $?"
  analyze_run "$BASE/ukv_tp4/$TAG"
done

echo "[$(date -Is)] === [C3 UKV TP4] ALL P32 & P64 DONE ==="
