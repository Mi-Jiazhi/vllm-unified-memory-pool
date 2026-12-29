#!/usr/bin/env bash
# Stage 3 Acceptance Run: Full 1800s + 600s UKV TP4 P96 with all Stage 2 root-cause fixes:
#   - A1: BlockPool O(1) _prefix_counts + HybridKVCacheCoordinator.find_longest_cache_hit_length
#         + BlockPool.cache_full_blocks_bundle + fast _remove_cached_block_hashes
#         + C4ABundleAllocator fast path 2 + KVCacheBlocks.get_block_ids + as_rows + pin_export_blocks
#         + UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2
#   - A2: _handle_warm_done shared-NVLS early skip + flat dict send_warm_release + from_validated
#   - B1: _prepare_producer_sjf per-running-eff reserve anti-poisoning + per-req needed_blocks
#   - B2: UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1 with O(1) cold/L1-skip before get_computed_blocks()
# 32 GPUs: p1=(28.12.131.79, 28.12.129.205), p2=(28.12.26.57, 28.12.131.87)
set -uo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-160k-win-isl135k
HOSTS=(28.12.131.79 28.12.129.205 28.12.26.57 28.12.131.87)
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

TAG="p96_r12_popt_c2k_minl512_sticky_opt_v1"
mkdir -p "$BASE/ukv_tp4"

for h in "${HOSTS[@]}"; do
  timeout 20 "${SSH_CMD[@]}" root@"$h" \
    'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
done
wait
sleep 5

rm -rf "$BASE/ukv_tp4/$TAG"
echo "[$(date -Is)] === Stage 3 Acceptance: DS-V3.2 P96 UKV TP4 ($TAG) on ${HOSTS[*]} ==="

export UKV_PROXY_STICKY_P_KV_CAP=0.92
export UKV_PROXY_STICKY_IGNORE_P_WAIT=1

"$PY" -u "$S3/run_4p4d_dsv32_dp4.py" \
  --run-root "$BASE/ukv_tp4" \
  --tag "$TAG" \
  --dataset-dir "$DATASET_DIR" \
  --front-port 8344 \
  --pairs p1:28.12.131.79:28.12.129.205 p2:28.12.26.57:28.12.131.87 \
  --parallel 96 --duration 1800 --grace 600 \
  --max-context-length 160000 \
  --enable-mtp --mtp-k 1 \
  --sticky-prefill --c4a-permute-keys swap \
  --nvls --nvls-leader-only --persistent-ctas 4 \
  --ratio 0.12 --p-util 0.94 --d-util 0.93 --d-watermark 0.02 \
  --p-chunk 2048 --pp-async-metadata 1 \
  --producer-sjf 1 --producer-sjf-aging-tok-s 512.0 \
  --pp-partition 31,30 \
  --pool-all-hosts --pool-gb 600 \
  --max-new-reqs-per-decode-step 4 \
  --numa-pin --live-soft-caps-only --session-balance-weight 2.0 \
  --extra-p-env "UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=0.0 UNIFIED_KV_PRODUCER_SJF_STARVE_AFTER_S=0.0 UNIFIED_KV_PRODUCER_SJF_MAX_KV_USAGE=0.0 UNIFIED_KV_PRODUCER_SJF_MAX_COLD_RUNNING=0 UNIFIED_KV_PRODUCER_SJF_COLD_PROGRESS_EVERY=0 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512 UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1 UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2 VLLM_HOST_STEP_TRACE=1 VLLM_HOST_STEP_TRACE_WINDOW=100" \
  --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1" \
  || echo "WARN: Stage 3 acceptance exited with $?"

echo "[$(date -Is)] === ANALYZING $BASE/ukv_tp4/$TAG ==="
"$PY" "$SC/analyze_12n.py" --output "$BASE/ukv_tp4/$TAG/summary_full.json" "$BASE/ukv_tp4/$TAG" || true
"$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$BASE/ukv_tp4/$TAG/summary_steady900.json" "$BASE/ukv_tp4/$TAG" || true
echo "[$(date -Is)] === DONE ($TAG) ==="
