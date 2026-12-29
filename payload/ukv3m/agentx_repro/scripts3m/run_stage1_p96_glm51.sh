#!/usr/bin/env bash
set -euo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128/glm51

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

echo "$(date -Is) === [Stage 1.7] GLM-5.1 P96 UKV TP4 (r=0.12) ==="
drop_caches_all
rm -rf "$BASE/ukv_tp4/p96_r12"
$PY -u "$S3/run_4p4d_glm51_dp4.py" \
  --run-root "$BASE/ukv_tp4" \
  --tag p96_r12 \
  --pairs h1:28.12.25.175:28.12.25.81 h2:28.12.128.166:28.12.131.87 \
  --parallel 96 --duration 1800 --grace 600 \
  --max-context-length 196000 \
  --enable-mtp --mtp-k 1 \
  --sticky-prefill --c4a-permute-keys swap \
  --nvls --nvls-leader-only --persistent-ctas 4 \
  --ratio 0.12 --p-util 0.94 --d-util 0.93 --d-watermark 0.02 \
  --pp-partition 40,38 \
  --pool-all-hosts --pool-gb 600
analyze_run "$BASE/ukv_tp4/p96_r12"

echo "$(date -Is) === [Stage 1.8] GLM-5.1 P96 HiSparse DP8 ==="
drop_caches_all
rm -rf "$BASE/hisparse_dp8/p96"
bash "$S3/run_2p2d_dp8_mtp1.sh" \
  glm51 hisparse_dp8 \
  "$BASE/hisparse_dp8/p96" \
  hisparse_dp8 \
  96:1800 600 0
analyze_run "$BASE/hisparse_dp8/p96/hisparse_dp8_p96"

echo "$(date -Is) === [Stage 1.9] GLM-5.1 P96 Base DP8 ==="
drop_caches_all
rm -rf "$BASE/base_dp8/p96"
bash "$S3/run_2p2d_dp8_mtp1.sh" \
  glm51 base_dp8 \
  "$BASE/base_dp8/p96" \
  base_dp8 \
  96:1800 600 0
analyze_run "$BASE/base_dp8/p96/base_dp8_p96"

echo "$(date -Is) === ALL STAGE 1 P96 DONE ==="
