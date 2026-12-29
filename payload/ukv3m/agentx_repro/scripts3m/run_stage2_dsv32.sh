#!/usr/bin/env bash
set -euo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128/dsv32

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

for P in 64 96; do
  echo "$(date -Is) === [Stage 2] DS-V3.2 P${P} UKV TP4 (r=0.15) ==="
  drop_caches_all
  rm -rf "$BASE/ukv_tp4/p${P}_r15"
  $PY -u "$S3/run_4p4d_dsv32_dp4.py" \
    --run-root "$BASE/ukv_tp4" \
    --tag "p${P}_r15" \
    --pairs h1:28.12.25.175:28.12.25.81 h2:28.12.128.166:28.12.131.87 \
    --parallel "$P" --duration 1800 --grace 600 \
    --max-context-length 160000 \
    --enable-mtp --mtp-k 1 \
    --sticky-prefill --c4a-permute-keys swap \
    --nvls --nvls-leader-only --persistent-ctas 4 \
    --ratio 0.15 --p-util 0.94 --d-util 0.93 --d-watermark 0.02 \
    --pp-partition 31,30 \
    --pool-all-hosts --pool-gb 600
  analyze_run "$BASE/ukv_tp4/p${P}_r15"

  echo "$(date -Is) === [Stage 2] DS-V3.2 P${P} Base DP8 ==="
  drop_caches_all
  rm -rf "$BASE/base_dp8/p${P}"
  bash "$S3/run_2p2d_dp8_mtp1.sh" \
    dsv32 base_dp8 \
    "$BASE/base_dp8/p${P}" \
    base_dp8 \
    "${P}:1800" 600 0
  analyze_run "$BASE/base_dp8/p${P}/base_dp8_p${P}"

  echo "$(date -Is) === [Stage 2] DS-V3.2 P${P} HiSparse DP8 ==="
  drop_caches_all
  rm -rf "$BASE/hisparse_dp8/p${P}"
  bash "$S3/run_2p2d_dp8_mtp1.sh" \
    dsv32 hisparse_dp8 \
    "$BASE/hisparse_dp8/p${P}" \
    hisparse_dp8 \
    "${P}:1800" 600 0
  analyze_run "$BASE/hisparse_dp8/p${P}/hisparse_dp8_p${P}"
done

echo "$(date -Is) === ALL STAGE 2 DS-V3.2 DONE ==="
