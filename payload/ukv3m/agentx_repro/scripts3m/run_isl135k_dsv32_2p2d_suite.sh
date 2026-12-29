#!/usr/bin/env bash
# 32-Card (4x8 H20-3e) 2P2D DeepSeek-V3.2 (MTP=1, native 160K max_ctx / 163,840 max_model_len, ISL ~135K)
# Formal 3-Way Comparison Suite: Base DP8 / HiSparse DP8 (64G/rank) / UKV TP4 (r=0.12 + WP-P3: c2k+SJF1 + IPC Warm)
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n

BASE=${RUN_BASE:-/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32}
export DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-160k-win-isl135k
export AGX_DATASET_SHA256=b47e0e474ad4788854c09969f2796da743ef724041cf2d79a61977ec557a945e
export AGX_STORE_POOL_PORT=${AGX_STORE_POOL_PORT:-19554}

HOST_GROUP=${HOST_GROUP:-H2D4}
PAIRS_SPEC=${PAIRS_SPEC:-"h1:28.12.25.175:28.12.25.81 h2:28.12.128.166:28.12.131.87"}
FRONT_PORT=${FRONT_PORT:-8342}
DURATION=${DURATION:-1800}
GRACE=${GRACE:-600}
CONCURRENCIES=${CONCURRENCIES:-"32 48 64 80 96"}
SYSTEMS=${SYSTEMS:-"ukv_tp4 base_dp8 hisparse_dp8"}

read -ra PAIR_ARR <<< "$PAIRS_SPEC"
CLUSTER_HOSTS=()
for p in "${PAIR_ARR[@]}"; do
  IFS=':' read -r _ ha hb <<< "$p"
  CLUSTER_HOSTS+=("$ha" "$hb")
done

mkdir -p "$BASE/ukv_tp4" "$BASE/base_dp8" "$BASE/hisparse_dp8"

drop_caches_cluster() {
  for h in "${CLUSTER_HOSTS[@]}"; do
    timeout 20 ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p 36022 root@"$h" \
      'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait
  sleep 5
}

analyze_run() {
  local dir=$1
  echo "[$(date -Is)] === ANALYZING $dir ==="
  "$PY" "$SC/analyze_12n.py" --output "$dir/summary_full.json" "$dir" || true
  "$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$dir/summary_steady900.json" "$dir" || true
}

run_ukv_case() {
  local par=$1
  local tag="p${par}_r12_popt_c2k"
  echo "[$(date -Is)] === DS-V3.2 P${par} (ISL~135K) UKV TP4 (r=0.12 + WP-P3: c2k+SJF1) ==="
  drop_caches_cluster
  rm -rf "$BASE/ukv_tp4/$tag"
  "$PY" -u "$S3/run_4p4d_dsv32_dp4.py" \
    --run-root "$BASE/ukv_tp4" \
    --tag "$tag" \
    --dataset-dir "$DATASET_DIR" \
    --front-port "$FRONT_PORT" \
    --pairs "${PAIR_ARR[@]}" \
    --parallel "$par" --duration "$DURATION" --grace "$GRACE" \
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
    || echo "WARN: UKV TP4 P${par} exited with $?"
  analyze_run "$BASE/ukv_tp4/$tag"
}

run_dp8_case() {
  local sys=$1 par=$2
  local out_root="$BASE/$sys/p$par"
  local case_dir="$out_root/${sys}_p$par"
  echo "[$(date -Is)] === DS-V3.2 P${par} (ISL~135K) $sys ==="
  drop_caches_cluster
  rm -rf "$out_root"
  bash "$S3/run_2p2d_dp8_mtp1.sh" \
    dsv32 "$sys" \
    "$out_root" \
    "$sys" \
    "${par}:${DURATION}" "$GRACE" 0 "$HOST_GROUP" \
    || echo "WARN: $sys P${par} exited with $?"
  analyze_run "$case_dir"
}

for par in $CONCURRENCIES; do
  for sys in $SYSTEMS; do
    case "$sys" in
      ukv_tp4)
        run_ukv_case "$par"
        ;;
      base_dp8|hisparse_dp8)
        run_dp8_case "$sys" "$par"
        ;;
      *)
        echo "Unknown system: $sys" >&2
        exit 2
        ;;
    esac
  done
done

echo "[$(date -Is)] === DS-V3.2 ISL~135K 2P2D SUITE DONE ==="
