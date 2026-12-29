#!/usr/bin/env bash
# 32-Card (4x8 H20-3e, Cluster 1) 2P2D Mistral-Large-4-1T-A52B-NVFP4
# UKV TP4 + DSpark (k=3) + Producer SJF Livelock Fix (Gate 4 v2)
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
VLLM_PY=/dockerdata/ukv3m/venv_hk0118/bin/python
SM=/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n

RUN_BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-750k-win-isl512k

H0=${H0:-28.12.24.7}
H1=${H1:-28.12.27.109}
H2=${H2:-28.12.131.138}
H3=${H3:-28.12.129.234}
HOSTS=("$H0" "$H1" "$H2" "$H3")

PARALLEL=${PARALLEL:-32}
DURATION=${DURATION:-1800}
GRACE=${GRACE:-600}
TAG=${TAG:-p${PARALLEL}_r12_popt_c2k_minl_csa16_safenvls_dspark3_sjffix}

for h in "${HOSTS[@]}"; do
  ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p 36022 root@"$h" \
    'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
done
wait
sleep 3

echo "[$(date -Iseconds)] === [UKV TP4 + DSpark k=3 + SJF-Fix] Mistral-4 2P2D P=${PARALLEL} (ISL~512K) ==="
echo "Hosts: t1=${H0}:${H1} t2=${H2}:${H3} | Tag: ${TAG}"

MISTRAL_MAX_MODEL_LEN=786432 \
MISTRAL_CSA_PAGE_SIZE=16 \
"$VLLM_PY" -u "$SM/run_4p4d_mistral4_dp4.py" \
  --tag "$TAG" \
  --run-root "$RUN_BASE/ukv_tp4" \
  --dataset-dir "$DATASET_DIR" \
  --max-context-length 750000 \
  --pairs "t1:${H0}:${H1}" "t2:${H2}:${H3}" \
  --parallel "$PARALLEL" --duration "$DURATION" --grace "$GRACE" \
  --ratio 0.12 --tb-slots 1024 \
  --p-util 0.88 --d-util 0.90 --d-watermark 0.05 \
  --staging-max-decode-rows 96 \
  --p-chunk 2048 --sync-bq 1 --pp-max-pending-sends 2 --pp-async-metadata 1 \
  --pp-partition 35,37 \
  --pool-gb 600 --pool-all-hosts --lease-ttl 60000 \
  --front-port 8375 \
  --enable-mtp --mtp-k 3 \
  --sticky-prefill \
  --producer-sjf 1 --producer-sjf-aging-tok-s 512 \
  --c4a-permute 0 \
  --ws-mult 2 --warm-read-chunk 2048 --warm-max-inflight 2 \
  --hg18-decode-opts 1 --max-new-reqs-per-decode-step 4 \
  --persistent-ctas 4 --nvls \
  --numa-pin \
  --extra-p-env "UNIFIED_KV_DYNAMIC_PREFILL_CHUNK=1 UNIFIED_KV_DYNAMIC_CHUNK_MAX=8192 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=8 UNIFIED_KV_STORE_LOOKUP_THREADS=8 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1" \
  --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1 VLLM_DSPARK_CUDAGRAPH=1" \
  --live-soft-caps-only \
  --session-balance-weight 1.0 \
  --max-pair-decode-inflight 0 \
  --decode-token-soft-cap 2400000 \
  --dp-kv-token-soft-cap 1150000 \
  --handoff-inflight-soft-cap 10 \
  --metrics-poll-interval 0.5 || true

CASE_DIR="$RUN_BASE/ukv_tp4/$TAG"
echo "[$(date -Iseconds)] === ANALYZING $CASE_DIR ==="
"$PY" "$SC/analyze_12n.py" --output "$CASE_DIR/summary_full.json" "$CASE_DIR" || true
"$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$CASE_DIR/summary_steady900.json" "$CASE_DIR" || true
echo "[$(date -Iseconds)] === UKV TP4 + DSpark k=3 SJF-Fix DONE ==="
