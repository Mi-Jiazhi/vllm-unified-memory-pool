#!/usr/bin/env bash
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51

export DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k
export AGX_DATASET_SHA256=69b71b16ea82268d8789c4da4ac5c925078636185f8d24d28538a834e0bb094a
export AGX_STORE_POOL_PORT=50054

mkdir -p "$BASE"

drop_caches_all() {
  for h in 28.12.25.175 28.12.25.81 28.12.128.166 28.12.131.87; do
    ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p 36022 root@$h \
      'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait
  sleep 5
}

analyze_run() {
  local dir=$1
  echo "=== ANALYZING $dir ==="
  $PY "$SC/analyze_12n.py" --output "$dir/summary_full.json" "$dir" || true
  $PY "$SC/analyze_12n.py" --skip-seconds 900 --output "$dir/summary_steady900.json" "$dir" || true
}

echo "$(date -Is) === [1/3] GLM-5.1 P32 (Scheme B ISL~149K) Base DP8 ==="
drop_caches_all
rm -rf "$BASE/base_dp8/p32"
bash "$S3/run_2p2d_dp8_mtp1.sh" \
  glm51 base_dp8 \
  "$BASE/base_dp8/p32" \
  base_dp8 \
  32:1800 600 0 || echo "WARN: Base DP8 P32 exited with $?"
analyze_run "$BASE/base_dp8/p32/base_dp8_p32"

if [[ ! -f "$BASE/hisparse_dp8/p32/.claimed_by_g2" ]]; then
  echo "$(date -Is) === [2/3] GLM-5.1 P32 (Scheme B ISL~149K) HiSparse DP8 ==="
  drop_caches_all
  rm -rf "$BASE/hisparse_dp8/p32"
  bash "$S3/run_2p2d_dp8_mtp1.sh" \
    glm51 hisparse_dp8 \
    "$BASE/hisparse_dp8/p32" \
    hisparse_dp8 \
    32:1800 600 0 || echo "WARN: HiSparse DP8 P32 exited with $?"
  analyze_run "$BASE/hisparse_dp8/p32/hisparse_dp8_p32"
else
  echo "$(date -Is) === [2/3] HiSparse DP8 claimed by Group 2, skipping on Group 1 ==="
fi

if [[ ! -f "$BASE/ukv_tp4/.claimed_by_g2" ]]; then
  echo "$(date -Is) === [3/3] GLM-5.1 P32 (Scheme B ISL~149K) UKV TP4 Opt (r=0.12) ==="
  drop_caches_all
  rm -rf "$BASE/ukv_tp4/p32_r12_opt"
  $PY -u "$S3/run_4p4d_glm51_dp4.py" \
    --run-root "$BASE/ukv_tp4" \
    --tag p32_r12_opt \
    --dataset-dir "$DATASET_DIR" \
    --pairs h1:28.12.25.175:28.12.25.81 h2:28.12.128.166:28.12.131.87 \
    --parallel 32 --duration 1800 --grace 600 \
    --max-context-length 196000 \
    --enable-mtp --mtp-k 1 \
    --sticky-prefill --c4a-permute-keys swap \
    --nvls --nvls-leader-only --persistent-ctas 4 \
    --ratio 0.12 --p-util 0.94 --d-util 0.93 --d-watermark 0.02 \
    --pp-partition 40,38 \
    --pool-all-hosts --pool-gb 600 \
    --max-new-reqs-per-decode-step 4 \
    --numa-pin --live-soft-caps-only --session-balance-weight 2.0 \
    --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1" \
    || echo "WARN: UKV TP4 Opt P32 exited with $?"
  analyze_run "$BASE/ukv_tp4/p32_r12_opt"
else
  echo "$(date -Is) === [3/3] UKV TP4 Opt claimed by Group 2, skipping on Group 1 ==="
fi

echo "$(date -Is) === GROUP 1 DONE ==="
