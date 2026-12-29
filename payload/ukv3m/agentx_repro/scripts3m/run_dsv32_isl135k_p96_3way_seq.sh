#!/usr/bin/env bash
# Sequential 3-way DeepSeek-V3.2 (Native 160K · MTP=1 · ISL ~135K) P96 sweep on 32 GPUs (4 hosts):
#   28.12.131.79, 28.12.129.205, 28.12.26.57, 28.12.25.175
# Order: Base DP8 -> HiSparse DP8 -> UKV TP4
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-160k-win-isl135k
DATASET_SHA=b47e0e474ad4788854c09969f2796da743ef724041cf2d79a61977ec557a945e
HEAD=28.12.131.79
HOSTS=(28.12.131.79 28.12.129.205 28.12.26.57 28.12.25.175)
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

mkdir -p "$BASE/base_dp8" "$BASE/hisparse_dp8" "$BASE/ukv_tp4"

drop_caches_all() {
  for h in "${HOSTS[@]}"; do
    timeout 20 "${SSH_CMD[@]}" root@"$h" \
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

run_dp8_p96() {
  local sys=$1 step=$2
  echo "[$(date -Is)] === [$step/3] DS-V3.2 P96 (ISL~135K) $sys on ${HOSTS[*]} ==="
  drop_caches_all
  rm -rf "$BASE/$sys/p96"
  "${SSH_CMD[@]}" root@"$HEAD" "bash -lc '
    set -uo pipefail
    export DATASET_DIR=$DATASET_DIR
    export AGX_DATASET_SHA256=$DATASET_SHA
    export AGX_STORE_POOL_PORT=19554
    rm -rf \"$BASE/$sys/p96\"
    bash /dockerdata/ukv3m/agentx_repro/scripts3m/run_2p2d_dp8_mtp1.sh \
      dsv32 $sys \
      \"$BASE/$sys/p96\" \
      $sys \
      96:1800 600 0 D32P96
  '" || echo "WARN: $sys P96 exited with $?"

  echo "[$(date -Is)] === [$step/3] Syncing $sys P96 artifacts from $HEAD to local ==="
  mkdir -p "$BASE/$sys/p96"
  "${SSH_CMD[@]}" root@"$HEAD" "tar -C \"$BASE/$sys/p96\" -cf - ." | tar -C "$BASE/$sys/p96" -xf -
  analyze_run "$BASE/$sys/p96/${sys}_p96"
}

run_dp8_p96 base_dp8 1
run_dp8_p96 hisparse_dp8 2

TAG="p96_r12_popt_c2k"
echo "[$(date -Is)] === [3/3] DS-V3.2 P96 (ISL~135K) UKV TP4 (r=0.12 + WP-P3: c2k+SJF1) on ${HOSTS[*]} ==="
drop_caches_all
rm -rf "$BASE/ukv_tp4/$TAG"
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
  --extra-p-env "UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=0.0 UNIFIED_KV_PRODUCER_SJF_STARVE_AFTER_S=0.0 UNIFIED_KV_PRODUCER_SJF_MAX_KV_USAGE=0.0 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=0" \
  --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1" \
  || echo "WARN: UKV TP4 P96 exited with $?"
analyze_run "$BASE/ukv_tp4/$TAG"

echo "[$(date -Is)] === ALL 3-WAY P96 (Base DP8 / HiSparse DP8 / UKV TP4) DONE ==="
