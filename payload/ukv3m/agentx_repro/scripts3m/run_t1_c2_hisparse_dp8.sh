#!/usr/bin/env bash
# Task 1 Queue on Cluster 2 (28.12.130.156, 28.12.26.167, 28.12.25.181, 28.12.129.138)
# Runs HiSparse DP8 for DS-V3.2 (P40/56/72/88) and GLM-5.1 (P8/16/24)
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
HOSTS=(28.12.130.156 28.12.26.167 28.12.25.181 28.12.129.138)
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

drop_caches() {
  for h in "${HOSTS[@]}"; do
    timeout 20 "${SSH_CMD[@]}" root@"$h" 'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait
  sleep 5
}

run_case() {
  local model=$1 par=$2 run_root=$3 ds_dir=$4 ds_sha=$5
  local out_root="$run_root/hisparse_dp8/p${par}"
  local case_dir="$out_root/hisparse_dp8_p${par}"
  echo "[$(date -Is)] === [C2 HiSparse DP8] START $model P${par} -> $case_dir ==="
  drop_caches
  rm -rf "$out_root"
  mkdir -p "$out_root"
  (
    export DATASET_DIR="$ds_dir"
    export AGX_DATASET_SHA256="$ds_sha"
    export AGX_STORE_POOL_PORT=19554
    bash "$S3/run_2p2d_dp8_mtp1.sh" \
      "$model" hisparse_dp8 \
      "$out_root" \
      hisparse_dp8 \
      "${par}:1800" 600 0 G2D4
  ) || echo "[$(date -Is)] WARN: $model hisparse_dp8 P${par} exited with $?"
  echo "[$(date -Is)] === [C2 HiSparse DP8] ANALYZE $case_dir ==="
  "$PY" "$SC/analyze_12n.py" --output "$case_dir/summary_full.json" "$case_dir" || true
  "$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$case_dir/summary_steady900.json" "$case_dir" || true
  echo "[$(date -Is)] === [C2 HiSparse DP8] DONE $model P${par} ==="
}

DSV_BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32
DSV_DS=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-160k-win-isl135k
DSV_SHA=b47e0e474ad4788854c09969f2796da743ef724041cf2d79a61977ec557a945e

GLM_BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51
GLM_DS=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k
GLM_SHA=69b71b16ea82268d8789c4da4ac5c925078636185f8d24d28538a834e0bb094a

for P in 40 56 72 88; do
  run_case dsv32 "$P" "$DSV_BASE" "$DSV_DS" "$DSV_SHA"
done

for P in 8 16 24; do
  run_case glm51 "$P" "$GLM_BASE" "$GLM_DS" "$GLM_SHA"
done

echo "[$(date -Is)] === [C2 HiSparse DP8] ALL 7 TASK-1 RUNS COMPLETE ==="
