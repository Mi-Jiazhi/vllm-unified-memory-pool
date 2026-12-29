#!/usr/bin/env bash
# Mistral-Large-4 TraceLab UKV Opt v7 (Opt v6 + Decode EngineCore Arrival/Finish Bulk Optimization)
# Eliminates ~213ms Arrival and ~208ms Finish Decode EngineCore main-thread stalls via:
#   - Skip dead get_block_ids() in consumer _connector_finished()
#   - O(1) resident block tracking in PartialResidencyManager.pop_blocks_for_free()
#   - Bulk C4ABundleAllocator acquire_many() / free_request_bulk() + BlockPool.free_blocks_counted()
#   - Zero-copy int32 numpy block_ids_np mirror in PartialResidencyManager -> KVCacheBlocks -> NewRequestData
# Usage: run_tracelab_mistral4_ukv_v7_ecfast_point.sh <PAR> <FRONT_PORT> <H0> <H1> <H2> <H3> [DURATION]
set -uo pipefail
ulimit -c 0

if [ "$#" -lt 6 ] || [ "$#" -gt 7 ]; then
  echo "Usage: $0 <PAR> <FRONT_PORT> <H0> <H1> <H2> <H3> [DURATION]" >&2
  exit 2
fi

PAR="$1"
FRONT_PORT="$2"
H0="$3"
H1="$4"
H2="$5"
H3="$6"
DURATION="${7:-1800}"
HOSTS=("$H0" "$H1" "$H2" "$H3")

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
VLLM_PY=/dockerdata/ukv3m/venv_hk0118/bin/python
SM=/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
RUN_BASE=/dockerdata/ukv3m/agentx_repro/runs12n/tracelab_2p2d_mistral4_nvfp4_dspark3_isl512k_20261205/mistral4
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/tracelab-750k-v2-isl512k
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

TAG="p${PAR}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v7_ecfast"
OUT="$RUN_BASE/ukv_tp4/$TAG"
mkdir -p "$RUN_BASE/ukv_tp4"

echo "[$(date -Is)] === Dropping caches on ${HOSTS[*]} ==="
for h in "${HOSTS[@]}"; do
  timeout 20 "${SSH_CMD[@]}" root@"$h" 'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
done
wait
sleep 3

rm -rf "$OUT"
echo "[$(date -Is)] === [TL-Mistral4 UKV Opt v7 ECFast] START P${PAR} ($TAG) on ${HOSTS[*]} (port=$FRONT_PORT, dur=$DURATION) ==="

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
  --parallel "$PAR" --duration "$DURATION" --grace 600 \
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
  --extra-p-env "UNIFIED_KV_DYNAMIC_PREFILL_CHUNK=1 UNIFIED_KV_DYNAMIC_CHUNK_MAX=8192 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=8 UNIFIED_KV_STORE_LOOKUP_THREADS=8 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512 UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1 UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2 UNIFIED_KV_VECTORIZE_WARM_META=1" \
  --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_IPC_WARM_MAX_INFLIGHT=0 UNIFIED_KV_IPC_WARM_L2_BYPASS=1 UNIFIED_KV_IPC_WARM_SHARDED=1 UNIFIED_KV_IPC_WARM_NVLS=1 UNIFIED_KV_PACK_IPC_ARRAYS=1 UNIFIED_KV_VECTORIZE_WARM_META=1 VLLM_DSPARK_CUDAGRAPH=1 UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe UNIFIED_KV_EARLY_DPM_SHARED_IDX=1 UNIFIED_KV_EARLY_DPM_NATIVE_IDX=1 UNIFIED_KV_DPM_ACTIVE_PAGES_BUCKET=16384" \
  --live-soft-caps-only \
  --session-balance-weight 1.0 \
  --max-pair-decode-inflight 0 \
  --decode-token-soft-cap 2400000 \
  --dp-kv-token-soft-cap 1150000 \
  --handoff-inflight-soft-cap 10 \
  --metrics-poll-interval 0.5 || echo "WARN: Mistral-4 Opt v7 ECFast P${PAR} exited with $?"

echo "[$(date -Is)] === ANALYZING $OUT ==="
"$PY" "$SC/analyze_12n.py" --output "$OUT/summary_full.json" "$OUT" || true
"$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$OUT/summary_steady900.json" "$OUT" || true
echo "[$(date -Is)] === DONE ($TAG) ==="
