#!/usr/bin/env bash
# Cluster A (28.12.24.7, 28.12.27.109, 28.12.131.138, 28.12.129.234): DeepSeek-V3.2 ISL~135K Base DP8 P80
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-160k-win-isl135k
DATASET_SHA=b47e0e474ad4788854c09969f2796da743ef724041cf2d79a61977ec557a945e
HEAD=28.12.24.7
HOSTS=(28.12.24.7 28.12.27.109 28.12.131.138 28.12.129.234)
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

mkdir -p "$BASE/base_dp8"

for h in "${HOSTS[@]}"; do
  timeout 20 "${SSH_CMD[@]}" root@"$h" 'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
done
wait
sleep 5

echo "[$(date -Is)] === [P80 Base DP8] Starting DS-V3.2 P80 (ISL~135K) on ${HOSTS[*]} ==="
rm -rf "$BASE/base_dp8/p80"
"${SSH_CMD[@]}" root@"$HEAD" "bash -lc '
  set -uo pipefail
  export DATASET_DIR=$DATASET_DIR
  export AGX_DATASET_SHA256=$DATASET_SHA
  export AGX_STORE_POOL_PORT=19554
  rm -rf \"$BASE/base_dp8/p80\"
  bash /dockerdata/ukv3m/agentx_repro/scripts3m/run_2p2d_dp8_mtp1.sh \
    dsv32 base_dp8 \
    \"$BASE/base_dp8/p80\" \
    base_dp8 \
    80:1800 600 0 C1D4
'" || echo "WARN: Base DP8 P80 exited with $?"

echo "[$(date -Is)] === [P80 Base DP8] Syncing artifacts from $HEAD to local ==="
mkdir -p "$BASE/base_dp8/p80"
"${SSH_CMD[@]}" root@"$HEAD" "tar -C \"$BASE/base_dp8/p80\" -cf - ." | tar -C "$BASE/base_dp8/p80" -xf -

echo "[$(date -Is)] === [P80 Base DP8] ANALYZING ==="
"$PY" "$SC/analyze_12n.py" --output "$BASE/base_dp8/p80/base_dp8_p80/summary_full.json" "$BASE/base_dp8/p80/base_dp8_p80" || true
"$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$BASE/base_dp8/p80/base_dp8_p80/summary_steady900.json" "$BASE/base_dp8/p80/base_dp8_p80" || true
echo "[$(date -Is)] === [P80 Base DP8] DONE ==="
