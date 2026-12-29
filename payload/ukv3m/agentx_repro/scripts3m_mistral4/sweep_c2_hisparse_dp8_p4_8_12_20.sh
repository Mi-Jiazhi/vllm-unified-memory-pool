#!/usr/bin/env bash
set -uo pipefail
RUN_BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-750k-win-isl512k
PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
SCRIPT=/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_2p2d_mistral4_dp8_agentx.py

for P in 4 8 12 20; do
  CASE_DIR="$RUN_BASE/hisparse_dp8/p${P}/hisparse_dp8_dspark3_p${P}"
  rm -rf "$CASE_DIR/perf_out"
  echo "[$(date -Iseconds)] === [Cluster 2: hisparse_dp8] Starting P=${P} -> ${CASE_DIR} ==="
  "$PY" -u "$SCRIPT" \
    --sys-tag hisparse_dp8 \
    --run-dir "$CASE_DIR" \
    --dataset-dir "$DATASET_DIR" \
    --p-hosts 28.12.130.156 28.12.26.167 \
    --d-hosts 28.12.25.181 28.12.129.138 \
    --proxy-port 8193 \
    --store-master-port 50056 \
    --store-shard-gb 600 --lease-ttl 60000 \
    --max-model-len 786432 --max-context-length 750000 \
    --parallel "$P" --duration 1800 --grace 600 \
    --p-util 0.97 --d-util 0.97 --d-watermark 0.05 \
    --p-chunk 2048 --d-chunk 2048 \
    --host-pool-gib-per-dp 64 \
    --spec-method dspark --spec-k 3 \
    --runner-branch v2_upstream || true

  echo "[$(date -Iseconds)] === [Cluster 2: hisparse_dp8] Analyzing P=${P} ==="
  "$PY" "$SC/analyze_12n.py" --output "$CASE_DIR/summary_full.json" "$CASE_DIR" || true
  "$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$CASE_DIR/summary_steady900.json" "$CASE_DIR" || true
  sleep 8
done
echo "[$(date -Iseconds)] === [Cluster 2: hisparse_dp8] ALL P=4,8,12,20 DONE ==="
