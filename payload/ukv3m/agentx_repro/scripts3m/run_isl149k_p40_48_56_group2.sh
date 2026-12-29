#!/usr/bin/env bash
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k
G2_HEAD=28.12.131.79
SSH_G2=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p 36022)

mkdir -p "$BASE/ukv_tp4" "$BASE/hisparse_dp8"

drop_caches_g2() {
  for h in 28.12.131.79 28.12.129.205 28.12.26.57 28.12.25.214; do
    timeout 20 "${SSH_G2[@]}" root@$h \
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

run_ukv_case() {
  local idx=$1 par=$2
  local tag="p${par}_r12_popt_c2k"
  echo "$(date -Is) === [G2 $idx/4] GLM-5.1 P$par (ISL~149K) UKV TP4 + WP-P3 (c2k+SJF1) ==="
  drop_caches_g2
  rm -rf "$BASE/ukv_tp4/$tag"
  $PY -u "$S3/run_4p4d_glm51_dp4.py" \
    --run-root "$BASE/ukv_tp4" \
    --tag "$tag" \
    --dataset-dir "$DATASET_DIR" \
    --front-port 8340 \
    --pairs g1:28.12.131.79:28.12.129.205 g2:28.12.26.57:28.12.25.214 \
    --parallel "$par" --duration 1800 --grace 600 \
    --max-context-length 196000 \
    --enable-mtp --mtp-k 1 \
    --sticky-prefill --c4a-permute-keys swap \
    --nvls --nvls-leader-only --persistent-ctas 4 \
    --ratio 0.12 --p-util 0.94 --d-util 0.93 --d-watermark 0.02 \
    --p-chunk 2048 --pp-async-metadata 1 \
    --producer-sjf 1 --producer-sjf-aging-tok-s 512.0 \
    --pp-partition 40,38 \
    --pool-all-hosts --pool-gb 600 \
    --max-new-reqs-per-decode-step 4 \
    --numa-pin --live-soft-caps-only --session-balance-weight 2.0 \
    --extra-p-env "UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=0.0 UNIFIED_KV_PRODUCER_SJF_STARVE_AFTER_S=0.0 UNIFIED_KV_PRODUCER_SJF_MAX_KV_USAGE=0.0 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=0" \
    --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1" \
    || echo "WARN: UKV P$par exited with $?"
  analyze_run "$BASE/ukv_tp4/$tag"
}

run_ukv_case 1 40
run_ukv_case 2 48
run_ukv_case 3 56

echo "$(date -Is) === [G2 4/4] GLM-5.1 P56 (ISL~149K) HiSparse DP8 (on Group 2 head $G2_HEAD) ==="
drop_caches_g2
rm -rf "$BASE/hisparse_dp8/p56"
"${SSH_G2[@]}" root@"$G2_HEAD" "bash -lc '
  set -uo pipefail
  export DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k
  export AGX_DATASET_SHA256=69b71b16ea82268d8789c4da4ac5c925078636185f8d24d28538a834e0bb094a
  export AGX_STORE_POOL_PORT=19554
  rm -rf \"$BASE/hisparse_dp8/p56\"
  bash /dockerdata/ukv3m/agentx_repro/scripts3m/run_2p2d_dp8_mtp1.sh \
    glm51 hisparse_dp8 \
    \"$BASE/hisparse_dp8/p56\" \
    hisparse_dp8 \
    56:1800 600 0 G2D4
'" || echo "WARN: HiSparse DP8 P56 exited with $?"

echo "$(date -Is) === Syncing HiSparse DP8 P56 artifacts from $G2_HEAD to local $BASE/hisparse_dp8/p56 ==="
mkdir -p "$BASE/hisparse_dp8/p56"
"${SSH_G2[@]}" root@"$G2_HEAD" "tar -C \"$BASE/hisparse_dp8/p56\" -cf - ." | tar -C "$BASE/hisparse_dp8/p56" -xf -
analyze_run "$BASE/hisparse_dp8/p56/hisparse_dp8_p56"

echo "$(date -Is) === GROUP 2 (P40/48/56 UKV + P56 HiSparse DP8) DONE ==="
