#!/usr/bin/env bash
# P=12 NVLS Persistent Fetch Per-Round & IPC Handoff Conflict Attribution Run
# Uses isolated tree kc1_mistral4_p16_dp4_786k_nvlstrace (branch ukv-mistral4-nvls-trace)
# Parameters are 100% identical to Opt v1 P=12 except trace env vars.
set -uo pipefail

PARALLEL=12
FRONT_PORT=${FRONT_PORT:-8371}
H0=${H0:-28.12.24.7}
H1=${H1:-28.12.27.109}
H2=${H2:-28.12.131.138}
H3=${H3:-28.12.129.234}

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
VLLM_PY=/dockerdata/ukv3m/venv_hk0118/bin/python
SM=/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n

RUN_BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-750k-win-isl512k
HOSTS=("$H0" "$H1" "$H2" "$H3")
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)
SCP_CMD=(scp -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -P 36022)

DURATION=${DURATION:-1800}
GRACE=${GRACE:-600}
TAG=${TAG:-p12_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v1_nvlstrace}
LOOKAHEAD_STEPS=${LOOKAHEAD_STEPS:-8}
NODE_TRACE_DIR="/tmp/ukv_nvlstrace_${TAG}"

export MISTRAL_TREE_OVERRIDE="/dockerdata/ukv3m/agentx_repro/diag_smcut:/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_nvlstrace:/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_nvlstrace_ext"

mkdir -p "$RUN_BASE/ukv_tp4"

for h in "${HOSTS[@]}"; do
  timeout 20 "${SSH_CMD[@]}" root@"$h" \
    "rm -rf '${NODE_TRACE_DIR}' && mkdir -p '${NODE_TRACE_DIR}' && sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true" &
done
wait
sleep 3

rm -rf "$RUN_BASE/ukv_tp4/$TAG"

echo "[$(date -Iseconds)] === [UKV TP4 + DSpark k=3 + Opt v1 + NVLS/IPC Trace] Mistral-4 2P2D P=${PARALLEL} ==="
echo "Hosts: t1=${H0}:${H1} t2=${H2}:${H3} | Port: ${FRONT_PORT} | Tag: ${TAG} | Dur: ${DURATION}+${GRACE}"
echo "Tree: ${MISTRAL_TREE_OVERRIDE}"
echo "Node trace dir: ${NODE_TRACE_DIR}"

export UKV_PROXY_STICKY_P_KV_CAP=0.92
export UKV_PROXY_STICKY_IGNORE_P_WAIT=1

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
  --front-port "$FRONT_PORT" \
  --enable-mtp --mtp-k 3 \
  --sticky-prefill \
  --producer-sjf 1 --producer-sjf-aging-tok-s 512 \
  --c4a-permute 0 \
  --ws-mult 2 --warm-read-chunk 2048 --warm-max-inflight 2 \
  --hg18-decode-opts 1 --max-new-reqs-per-decode-step 4 \
  --persistent-ctas 4 --nvls \
  --numa-pin \
  --extra-p-env "UNIFIED_KV_DYNAMIC_PREFILL_CHUNK=1 UNIFIED_KV_DYNAMIC_CHUNK_MAX=8192 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=${LOOKAHEAD_STEPS} UNIFIED_KV_STORE_LOOKUP_THREADS=8 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512 UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1 UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2 VLLM_HOST_STEP_TRACE=1 VLLM_HOST_STEP_TRACE_WINDOW=100 UNIFIED_KV_NVLS_TRACE_DIR=${NODE_TRACE_DIR} UNIFIED_KV_NVLS_TRACE_CAPACITY=262144" \
  --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1 VLLM_DSPARK_CUDAGRAPH=1 UNIFIED_KV_IPC_WARM_TRACE_DIR=${NODE_TRACE_DIR} UNIFIED_KV_LOG_MISS_STATS=1" \
  --live-soft-caps-only \
  --session-balance-weight 1.0 \
  --max-pair-decode-inflight 0 \
  --decode-token-soft-cap 2400000 \
  --dp-kv-token-soft-cap 1150000 \
  --handoff-inflight-soft-cap 10 \
  --metrics-poll-interval 0.5 || echo "WARN: Mistral-4 P${PARALLEL} nvlstrace exited with $?"

CASE_DIR="$RUN_BASE/ukv_tp4/$TAG"
mkdir -p "$CASE_DIR/nvls_trace"

echo "[$(date -Iseconds)] === COLLECTING TRACE FILES FROM 4 HOSTS -> $CASE_DIR/nvls_trace ==="
for h in "${HOSTS[@]}"; do
  mkdir -p "$CASE_DIR/nvls_trace/$h"
  "${SCP_CMD[@]}" root@"$h":"${NODE_TRACE_DIR}/*" "$CASE_DIR/nvls_trace/$h/" 2>/dev/null || echo "WARN: scp from $h had partial/no files"
done

echo "[$(date -Iseconds)] === ANALYZING $CASE_DIR ==="
"$PY" "$SC/analyze_12n.py" --output "$CASE_DIR/summary_full.json" "$CASE_DIR" || true
"$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$CASE_DIR/summary_steady900.json" "$CASE_DIR" || true
echo "[$(date -Iseconds)] === NVLS TRACE P12 RUN DONE ($TAG) ==="
