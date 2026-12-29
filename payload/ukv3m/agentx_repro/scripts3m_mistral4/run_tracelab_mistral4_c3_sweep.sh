#!/usr/bin/env bash
# TraceLab Ultra-Long (ISL ~489K, 750K) 3-System Sweep on Cluster 3 (32x H20-3e, 2P2D)
# Model: Mistral-Large-4-1T-A52B-NVFP4 + DSpark (k=3) | Systems: UKV TP4 Opt v3, Base DP8, HiSparse DP8
# Concurrencies: P16 -> P8 -> P32 -> P4 -> P24 (interleaved 3 systems per concurrency)
set -uo pipefail
ulimit -c 0

H0=28.12.130.156
H1=28.12.26.167
H2=28.12.25.181
H3=28.12.129.138
HOSTS=("$H0" "$H1" "$H2" "$H3")
FRONT_PORT=8193

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
VLLM_PY=/dockerdata/ukv3m/venv_hk0118/bin/python
SM=/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
RUN_BASE=/dockerdata/ukv3m/agentx_repro/runs12n/tracelab_2p2d_mistral4_nvfp4_dspark3_isl512k_20261205/mistral4
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/tracelab-750k-v2-isl512k
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

PARS=("$@")
if [ "${#PARS[@]}" -eq 0 ]; then
  PARS=(16 8 32 4 24)
fi

mkdir -p "$RUN_BASE/ukv_tp4" "$RUN_BASE/base_dp8" "$RUN_BASE/hisparse_dp8"

drop_caches() {
  for h in "${HOSTS[@]}"; do
    timeout 20 "${SSH_CMD[@]}" root@"$h" \
      'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait
  sleep 3
}

analyze_dir() {
  local dir=$1
  echo "[$(date -Is)] === [TL-Mistral4] ANALYZING $dir ==="
  "$PY" "$SC/analyze_12n.py" --output "$dir/summary_full.json" "$dir" || true
  "$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$dir/summary_steady900.json" "$dir" || true
}

run_ukv() {
  local PAR=$1
  local TAG="p${PAR}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v3"
  local OUT="$RUN_BASE/ukv_tp4/$TAG"
  if [[ -f "$OUT/summary_steady900.json" ]]; then
    echo "[$(date -Is)] SKIP [TL-Mistral4 UKV] P${PAR}: already has summary_steady900.json"
    return 0
  fi
  drop_caches
  rm -rf "$OUT"
  echo "[$(date -Is)] === [TL-Mistral4 UKV Opt v3] START P${PAR} on ${HOSTS[*]} (port=$FRONT_PORT) ==="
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
    --parallel "$PAR" --duration 1800 --grace 600 \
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
    --extra-p-env "UNIFIED_KV_DYNAMIC_PREFILL_CHUNK=1 UNIFIED_KV_DYNAMIC_CHUNK_MAX=8192 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=8 UNIFIED_KV_STORE_LOOKUP_THREADS=8 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512 UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1 UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2 VLLM_HOST_STEP_TRACE=1 VLLM_HOST_STEP_TRACE_WINDOW=100" \
    --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1 VLLM_DSPARK_CUDAGRAPH=1 UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe UNIFIED_KV_EARLY_DPM_SHARED_IDX=1 UNIFIED_KV_EARLY_DPM_NATIVE_IDX=1 UNIFIED_KV_DPM_ACTIVE_PAGES_BUCKET=16384" \
    --live-soft-caps-only \
    --session-balance-weight 1.0 \
    --max-pair-decode-inflight 0 \
    --decode-token-soft-cap 2400000 \
    --dp-kv-token-soft-cap 1150000 \
    --handoff-inflight-soft-cap 10 \
    --metrics-poll-interval 0.5 || echo "WARN: [TL-Mistral4 UKV] P${PAR} exited with $?"
  analyze_dir "$OUT"
}

run_dp8() {
  local SYS=$1 PAR=$2
  local CASE_DIR="$RUN_BASE/$SYS/p${PAR}/${SYS}_dspark3_p${PAR}"
  if [[ -f "$CASE_DIR/summary_steady900.json" ]]; then
    echo "[$(date -Is)] SKIP [TL-Mistral4 $SYS] P${PAR}: already has summary_steady900.json"
    return 0
  fi
  drop_caches
  rm -rf "$CASE_DIR"
  local MAX_LEN=768000 D_UTIL=0.955 HOST_POOL=0 MASTER_PORT=50059
  if [[ "$SYS" == "hisparse_dp8" ]]; then
    MAX_LEN=786432
    D_UTIL=0.97
    HOST_POOL=64
    MASTER_PORT=50056
  fi
  echo "[$(date -Is)] === [TL-Mistral4 $SYS] START P${PAR} on ${HOSTS[*]} (port=$FRONT_PORT) ==="
  "$PY" -u "$SM/run_2p2d_mistral4_dp8_agentx.py" \
    --sys-tag "$SYS" \
    --run-dir "$CASE_DIR" \
    --dataset-dir "$DATASET_DIR" \
    --p-hosts "$H0" "$H1" \
    --d-hosts "$H2" "$H3" \
    --proxy-port "$FRONT_PORT" \
    --store-master-port "$MASTER_PORT" \
    --store-shard-gb 600 --lease-ttl 60000 \
    --max-model-len "$MAX_LEN" --max-context-length 750000 \
    --parallel "$PAR" --duration 1800 --grace 600 \
    --p-util 0.97 --d-util "$D_UTIL" --d-watermark 0.05 \
    --p-chunk 2048 --d-chunk 2048 \
    --host-pool-gib-per-dp "$HOST_POOL" \
    --spec-method dspark --spec-k 3 \
    --runner-branch v2_upstream || echo "WARN: [TL-Mistral4 $SYS] P${PAR} exited with $?"
  analyze_dir "$CASE_DIR"
}

echo "[$(date -Is)] === Starting TraceLab Mistral-4 3-System Sweep: PARS=(${PARS[*]}) ==="
for PAR in "${PARS[@]}"; do
  run_ukv "$PAR"
  run_dp8 base_dp8 "$PAR"
  run_dp8 hisparse_dp8 "$PAR"
done
echo "[$(date -Is)] === ALL TraceLab Mistral-4 SWEEP DONE ==="
