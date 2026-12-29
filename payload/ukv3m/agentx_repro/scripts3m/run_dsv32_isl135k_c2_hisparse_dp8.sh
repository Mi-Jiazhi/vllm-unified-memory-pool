#!/usr/bin/env bash
# Cluster 2 (28.12.131.79, 28.12.129.205, 28.12.26.57, 28.12.25.214): DeepSeek-V3.2 ISL~135K HiSparse DP8 (P32 -> P64)
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32
C2_HEAD=28.12.131.79
C2_HOSTS=(28.12.131.79 28.12.129.205 28.12.26.57 28.12.25.214)
SSH_C2=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

mkdir -p "$BASE/hisparse_dp8"

drop_caches_c2() {
  for h in "${C2_HOSTS[@]}"; do
    timeout 20 "${SSH_C2[@]}" root@"$h" \
      'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait
  sleep 5
}

analyze_run() {
  local dir=$1
  echo "[$(date -Is)] === [C2 HiSparse DP8] ANALYZING $dir ==="
  "$PY" "$SC/analyze_12n.py" --output "$dir/summary_full.json" "$dir" || true
  "$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$dir/summary_steady900.json" "$dir" || true
}

for PAR in 32 64; do
  echo "[$(date -Is)] === [C2 HiSparse DP8] Starting DS-V3.2 P${PAR} (ISL~135K) on ${C2_HOSTS[*]} ==="
  drop_caches_c2
  rm -rf "$BASE/hisparse_dp8/p${PAR}"
  "${SSH_C2[@]}" root@"$C2_HEAD" "bash -lc '
    set -uo pipefail
    export DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-160k-win-isl135k
    export AGX_DATASET_SHA256=b47e0e474ad4788854c09969f2796da743ef724041cf2d79a61977ec557a945e
    export AGX_STORE_POOL_PORT=19554
    rm -rf \"$BASE/hisparse_dp8/p${PAR}\"
    bash /dockerdata/ukv3m/agentx_repro/scripts3m/run_2p2d_dp8_mtp1.sh \
      dsv32 hisparse_dp8 \
      \"$BASE/hisparse_dp8/p${PAR}\" \
      hisparse_dp8 \
      ${PAR}:1800 600 0 G2D4
  '" || echo "WARN: C2 HiSparse DP8 P${PAR} exited with $?"

  echo "[$(date -Is)] === [C2 HiSparse DP8] Syncing P${PAR} artifacts from $C2_HEAD to local ==="
  mkdir -p "$BASE/hisparse_dp8/p${PAR}"
  "${SSH_C2[@]}" root@"$C2_HEAD" "tar -C \"$BASE/hisparse_dp8/p${PAR}\" -cf - ." | tar -C "$BASE/hisparse_dp8/p${PAR}" -xf -
  analyze_run "$BASE/hisparse_dp8/p${PAR}/hisparse_dp8_p${PAR}"
done

echo "[$(date -Is)] === [C2 HiSparse DP8] ALL P32 & P64 DONE ==="
