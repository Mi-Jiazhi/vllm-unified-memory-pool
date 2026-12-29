#!/usr/bin/env bash
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51

export DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k
export AGX_DATASET_SHA256=69b71b16ea82268d8789c4da4ac5c925078636185f8d24d28538a834e0bb094a
export AGX_STORE_POOL_PORT=19554

mkdir -p "$BASE"

drop_caches_g1() {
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

run_dp8_case() {
  local idx=$1 sys=$2 par=$3
  local out_root="$BASE/$sys/p$par"
  local case_dir="$out_root/${sys}_p$par"
  echo "$(date -Is) === [G1 $idx/5] GLM-5.1 P$par (ISL~149K) $sys ==="
  drop_caches_g1
  rm -rf "$out_root"
  bash "$S3/run_2p2d_dp8_mtp1.sh" \
    glm51 "$sys" \
    "$out_root" \
    "$sys" \
    "${par}:1800" 600 0 H2D4 || echo "WARN: $sys P$par exited with $?"
  analyze_run "$case_dir"
}

run_dp8_case 1 base_dp8 40
run_dp8_case 2 hisparse_dp8 40
run_dp8_case 3 base_dp8 48
run_dp8_case 4 hisparse_dp8 48
run_dp8_case 5 base_dp8 56

echo "$(date -Is) === GROUP 1 (P40/48/56 Base+HiSparse DP8) DONE ==="
