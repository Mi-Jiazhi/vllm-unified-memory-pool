#!/usr/bin/env bash
# Cluster 1 (28.12.25.175, 28.12.25.81, 28.12.24.7, 28.12.131.87): DeepSeek-V3.2 ISL~135K Base DP8 (P32 -> P64)
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32
C1_HEAD=28.12.25.175
C1_HOSTS=(28.12.25.175 28.12.25.81 28.12.24.7 28.12.131.87)
SSH_C1=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

mkdir -p "$BASE/base_dp8"

drop_caches_c1() {
  for h in "${C1_HOSTS[@]}"; do
    timeout 20 "${SSH_C1[@]}" root@"$h" \
      'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait
  sleep 5
}

analyze_run() {
  local dir=$1
  echo "[$(date -Is)] === [C1 Base DP8] ANALYZING $dir ==="
  "$PY" "$SC/analyze_12n.py" --output "$dir/summary_full.json" "$dir" || true
  "$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$dir/summary_steady900.json" "$dir" || true
}

for PAR in 32 64; do
  echo "[$(date -Is)] === [C1 Base DP8] Starting DS-V3.2 P${PAR} (ISL~135K) on ${C1_HOSTS[*]} ==="
  drop_caches_c1
  rm -rf "$BASE/base_dp8/p${PAR}"
  "${SSH_C1[@]}" root@"$C1_HEAD" "bash -lc '
    set -uo pipefail
    export DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-160k-win-isl135k
    export AGX_DATASET_SHA256=b47e0e474ad4788854c09969f2796da743ef724041cf2d79a61977ec557a945e
    export AGX_STORE_POOL_PORT=19554
    rm -rf \"$BASE/base_dp8/p${PAR}\"
    bash /dockerdata/ukv3m/agentx_repro/scripts3m/run_2p2d_dp8_mtp1.sh \
      dsv32 base_dp8 \
      \"$BASE/base_dp8/p${PAR}\" \
      base_dp8 \
      ${PAR}:1800 600 0 C1D4
  '" || echo "WARN: C1 Base DP8 P${PAR} exited with $?"

  echo "[$(date -Is)] === [C1 Base DP8] Syncing P${PAR} artifacts from $C1_HEAD to local ==="
  mkdir -p "$BASE/base_dp8/p${PAR}"
  "${SSH_C1[@]}" root@"$C1_HEAD" "tar -C \"$BASE/base_dp8/p${PAR}\" -cf - ." | tar -C "$BASE/base_dp8/p${PAR}" -xf -
  analyze_run "$BASE/base_dp8/p${PAR}/base_dp8_p${PAR}"
done

echo "[$(date -Is)] === [C1 Base DP8] ALL P32 & P64 DONE ==="
