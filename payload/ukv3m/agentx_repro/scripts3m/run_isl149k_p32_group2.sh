#!/usr/bin/env bash
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k

mkdir -p "$BASE/ukv_tp4"
touch "$BASE/ukv_tp4/.claimed_by_g2"

drop_caches_g2() {
  for h in 28.12.131.79 28.12.129.205 28.12.26.57 28.12.25.214; do
    timeout 15 ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p 36022 root@$h \
      'echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait
  sleep 2
}

analyze_run() {
  local dir=$1
  echo "=== ANALYZING $dir ==="
  $PY "$SC/analyze_12n.py" --output "$dir/summary_full.json" "$dir" || true
  $PY "$SC/analyze_12n.py" --skip-seconds 900 --output "$dir/summary_steady900.json" "$dir" || true
}

for attempt in 1 2; do
  echo "$(date -Is) === [Group 2 attempt $attempt] GLM-5.1 P32 (Scheme B ISL~149K) UKV TP4 Opt (r=0.12) ==="
  drop_caches_g2
  rm -rf "$BASE/ukv_tp4/p32_r12_opt"
  if $PY -u "$S3/run_4p4d_glm51_dp4.py" \
    --run-root "$BASE/ukv_tp4" \
    --tag p32_r12_opt \
    --dataset-dir "$DATASET_DIR" \
    --front-port 8310 \
    --pairs g1:28.12.131.79:28.12.129.205 g2:28.12.26.57:28.12.25.214 \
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
    --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1"; then
    analyze_run "$BASE/ukv_tp4/p32_r12_opt"
    break
  fi
  echo "$(date -Is) WARN: Group 2 attempt $attempt failed, retrying..."
  sleep 10
done

echo "$(date -Is) === GROUP 2 DONE ==="
