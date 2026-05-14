#!/bin/bash
#SBATCH --job-name=longbench-lserve
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --partition=normal
#SBATCH --account=peilab

printf "\n\n\n"
printf "============================================================\n"
printf "LongBench Accuracy Test — vLLM PD Disaggregation + LSERVE backend\n"
printf "============================================================\n"
set -euo pipefail

module load nvhpc-hpcx-cuda12/23.11
export CC
CC=$(which gcc)
export CXX
CXX=$(which g++)
export CUDA_HOME=/cm/shared/apps/nvhpc/23.11/Linux_x86_64/23.11/cuda/12.3
export CFLAGS="-I$CUDA_HOME/targets/x86_64-linux/include"
export CXXFLAGS="-I$CUDA_HOME/targets/x86_64-linux/include"

PYTHON=/project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python
VLLM_ROOT=/home/jmiad/vllm
SCRIPT_DIR="${VLLM_ROOT}/.sisyphus/test/longbench"
PROXY_SCRIPT="${VLLM_ROOT}/benchmarks/disagg_benchmarks/disagg_prefill_proxy_server.py"
export PYTHONPATH="${VLLM_ROOT}:${VLLM_ROOT}/Lserve/omniserve:${VLLM_ROOT}/lserve-kernels:${PYTHONPATH:-}"
cd "${SCRIPT_DIR}"

MODEL_ID=gradientai/Llama-3-8B-Instruct-Gradient-1048k
BASE_MODEL=Llama-3-8B-Instruct-Gradient-1048k
FULL_ATTENTION_HEADS_FILE="${VLLM_ROOT}/Lserve/omniserve/attn_patterns/Llama-3-8B-Instruct-Gradient-1048k/full_attention_heads.tsv"

# TASK_LIST="2wikimqa+dureader+hotpotqa+multi_news+qasper+qmsum+samsum+triviaqa"
TASK_LIST=${TASK_LIST:-"2wikimqa"}
# 默认切到 LSERVE；如需临时回退 baseline，可在提交前覆盖
# `ATTN_BACKEND=FLASH_ATTN sbatch ...`
ATTN_BACKEND=${ATTN_BACKEND:-"LSERVE"}     # FLASH_ATTN / LSERVE
# The current LSERVE+PD sparse-decode path produces corrupted text on
# LongBench (e.g. repeated "!"). Default to full dense LServe KV for accuracy;
# set SPARSE_DECODE_MODE=sparse STATIC_SPARSITY=0.5 explicitly when debugging
# the sparse PD path.
SPARSE_DECODE_MODE=${SPARSE_DECODE_MODE:-"sparse"}  # dense / sparse / pure_dense
STATIC_SPARSITY=${STATIC_SPARSITY:-0.5}
LSERVE_KV_DTYPE=${LSERVE_KV_DTYPE:-"int8"}  # int4 / int8
SYNC_REQUESTS=${SYNC_REQUESTS:-0}
CLIENT_CONCURRENCY=${CLIENT_CONCURRENCY:-6}
if [ "${SYNC_REQUESTS}" = "1" ]; then
    REQUEST_MODE_SUFFIX="sync"
else
    REQUEST_MODE_SUFFIX="async_c${CLIENT_CONCURRENCY}"
fi
if [ "${ATTN_BACKEND}" = "FLASH_ATTN" ]; then
    SUFFIX="flash_attn_pd_p2pnccl_${REQUEST_MODE_SUFFIX}"
else
    SUFFIX="lserve_pd_p2pnccl_sparse${STATIC_SPARSITY}_${SPARSE_DECODE_MODE}_${LSERVE_KV_DTYPE}_${REQUEST_MODE_SUFFIX}"
fi
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
DATA_DIR=${DATA_DIR:-/project/peilab/mijiazhi/huggingface/hub/datasets--THUDM--LongBench/snapshots/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/longbench_extracted/data}

# export CUDA_LAUNCH_BLOCKING=1
export VLLM_HOST_IP=${VLLM_HOST_IP:-$(hostname -I | awk '{print $1}')}
# P/D connector matches tensors by request_id; disable per-engine random suffixes
# so the producer and consumer derive the same tensor ids from X-Request-Id.
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1

PREFILL_HTTP_PORT=${PREFILL_HTTP_PORT:-8100}
DECODE_HTTP_PORT=${DECODE_HTTP_PORT:-8200}
PROXY_PORT=${PROXY_PORT:-8000}
PREFILL_KV_PORT=${PREFILL_KV_PORT:-14579}
DECODE_KV_PORT=${DECODE_KV_PORT:-14580}
GPU_MEMORY_UTIL_PREFILL=${GPU_MEMORY_UTIL_PREFILL:-0.40}
GPU_MEMORY_UTIL_DECODE=${GPU_MEMORY_UTIL_DECODE:-0.40}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-32768}
DISABLE_ASYNC_SCHEDULING=${DISABLE_ASYNC_SCHEDULING:-1}
ENFORCE_EAGER=${ENFORCE_EAGER:-0}
LSERVE_SIM_UNIFIED_KV=${LSERVE_SIM_UNIFIED_KV:-0}
LSERVE_SIM_LOCAL_KV_FRACTION=${LSERVE_SIM_LOCAL_KV_FRACTION:-3}
LSERVE_SIM_MISS_FALLBACK_PAGE=${LSERVE_SIM_MISS_FALLBACK_PAGE:-0}
# Keep this default aligned with the PD-vs-standalone compare scripts. Prefix
# caching can change which prompt chunks are actually computed on prefill, while
# the LServe PD first-token hidden path expects one final hidden row per request.
ENABLE_PREFIX_CACHING=${ENABLE_PREFIX_CACHING:-0}
# Optional correctness diagnostics. Set these to 1 before sbatch to trace
# PD KV transfer, LServe metadata, and selected cache readback details.
export LSERVE_PD_DEBUG=${LSERVE_PD_DEBUG:-0}
export LSERVE_PD_DEBUG_CHECKSUM=${LSERVE_PD_DEBUG_CHECKSUM:-0}
export LSERVE_PD_DEBUG_MAX_EVENTS=${LSERVE_PD_DEBUG_MAX_EVENTS:-256}
export LSERVE_RUNTIME_DEBUG=${LSERVE_RUNTIME_DEBUG:-0}
export LSERVE_RUNTIME_DEBUG_LAYER=${LSERVE_RUNTIME_DEBUG_LAYER:-0}
export LSERVE_RUNTIME_DEBUG_MAX_EVENTS=${LSERVE_RUNTIME_DEBUG_MAX_EVENTS:-64}
export LSERVE_RUNTIME_DEBUG_SELECTOR=${LSERVE_RUNTIME_DEBUG_SELECTOR:-0}
export LSERVE_RUNTIME_DEBUG_KV=${LSERVE_RUNTIME_DEBUG_KV:-0}
export LSERVE_RUNTIME_DEBUG_KV_BLOCK=${LSERVE_RUNTIME_DEBUG_KV_BLOCK:-0}
export LSERVE_RUNTIME_DEBUG_RECOMPUTE=${LSERVE_RUNTIME_DEBUG_RECOMPUTE:-0}
export LSERVE_LOGIT_DEBUG=${LSERVE_LOGIT_DEBUG:-0}
export LSERVE_LOGIT_DEBUG_TOPK=${LSERVE_LOGIT_DEBUG_TOPK:-20}
export LSERVE_LOGIT_DEBUG_MAX_EVENTS=${LSERVE_LOGIT_DEBUG_MAX_EVENTS:-32}
export LSERVE_HIDDEN_DEBUG=${LSERVE_HIDDEN_DEBUG:-0}
export LSERVE_HIDDEN_DEBUG_MAX_EVENTS=${LSERVE_HIDDEN_DEBUG_MAX_EVENTS:-64}
export LSERVE_PD_PREFILL_HIDDEN_RECV_TIMEOUT_SEC=${LSERVE_PD_PREFILL_HIDDEN_RECV_TIMEOUT_SEC:-120}
PIDS=()

# 清理后台服务，避免作业退出后残留 vLLM / proxy 进程。
cleanup() {
    for pid in "${PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
        fi
    done
}

trap cleanup EXIT

# 等待 HTTP 服务监听成功，确保后续请求不会在服务未启动时失败。
wait_for_http_endpoint() {
    local url="$1"
    local max_wait="${2:-300}"
    local start_ts
    start_ts=$(date +%s)
    while true; do
        if curl -sS -o /dev/null --max-time 2 "${url}" >/dev/null 2>&1; then
            return 0
        fi
        if [ $(( $(date +%s) - start_ts )) -ge "${max_wait}" ]; then
            echo "Timed out waiting for endpoint ${url}" >&2
            return 1
        fi
        sleep 2
    done
}

printf "\nRunning predictions for tasks: %s\n" "${TASK_LIST}"
printf "Model: %s\n" "${MODEL_ID}"
printf "Attention backend: %s\n" "${ATTN_BACKEND}"
printf "Max model len: %s\n" "${MAX_MODEL_LEN}"
printf "Sparse decode mode: %s\n" "${SPARSE_DECODE_MODE}"
printf "Static sparsity: %s\n" "${STATIC_SPARSITY}"
printf "LServe KV dtype: %s\n" "${LSERVE_KV_DTYPE}"
printf "Disable async scheduling: %s\n" "${DISABLE_ASYNC_SCHEDULING}"
printf "Enforce eager: %s\n" "${ENFORCE_EAGER}"
printf "Enable prefix caching: %s\n" "${ENABLE_PREFIX_CACHING}"
printf "Sync requests: %s\n" "${SYNC_REQUESTS}"
printf "Client concurrency: %s\n" "${CLIENT_CONCURRENCY}"
printf "Suffix: %s\n\n" "${SUFFIX}"
printf "VLLM_HOST_IP: %s\n" "${VLLM_HOST_IP}"
printf "Prefill port: %s, Decode port: %s, Proxy port: %s\n\n" \
    "${PREFILL_HTTP_PORT}" "${DECODE_HTTP_PORT}" "${PROXY_PORT}"

LSERVE_ARGS=()
if [ "${ATTN_BACKEND}" = "LSERVE" ]; then
    LSERVE_ARGS=(
        --full-attention-heads-file "${FULL_ATTENTION_HEADS_FILE}"
        --static-sparsity "${STATIC_SPARSITY}"
        --dynamic-sparse-token-budget "${DYNAMIC_SPARSE_TOKEN_BUDGET:-4096}"
        --sparse-decode-mode "${SPARSE_DECODE_MODE}"
        --sparse-context-mode block_sparse
        --lserve-kv-cache-dtype "${LSERVE_KV_DTYPE}"
    )
fi

SCHEDULER_ARGS=()
if [ "${DISABLE_ASYNC_SCHEDULING}" = "1" ]; then
    SCHEDULER_ARGS=(--no-async-scheduling)
fi

PREFIX_CACHE_ARGS=()
if [ "${ENABLE_PREFIX_CACHING}" = "0" ]; then
    PREFIX_CACHE_ARGS=(--no-enable-prefix-caching)
fi

EAGER_ARGS=()
if [ "${ENFORCE_EAGER}" = "1" ]; then
    EAGER_ARGS=(--enforce-eager)
fi

PREFILL_KV_CONFIG=$(cat <<EOF
{"kv_connector":"P2pNcclConnector","kv_role":"kv_producer","kv_rank":0,"kv_parallel_size":2,"kv_buffer_size":"1e9","kv_port":"${PREFILL_KV_PORT}","kv_connector_extra_config":{"proxy_ip":"${VLLM_HOST_IP}","proxy_port":"30001","http_ip":"${VLLM_HOST_IP}","http_port":"${PREFILL_HTTP_PORT}","send_type":"PUT_ASYNC","nccl_num_channels":"16"}}
EOF
)

DECODE_KV_CONFIG=$(cat <<EOF
{"kv_connector":"P2pNcclConnector","kv_role":"kv_consumer","kv_rank":1,"kv_parallel_size":2,"kv_buffer_size":"8e9","kv_port":"${DECODE_KV_PORT}","kv_connector_extra_config":{"proxy_ip":"${VLLM_HOST_IP}","proxy_port":"30001","http_ip":"${VLLM_HOST_IP}","http_port":"${DECODE_HTTP_PORT}","send_type":"PUT_ASYNC","nccl_num_channels":"16"}}
EOF
)

printf "\n============================================================\n"
printf "Starting PD-disaggregated vLLM services...\n"
printf "============================================================\n"

LSERVE_SIM_UNIFIED_KV=0 CUDA_VISIBLE_DEVICES=0 vllm serve "${MODEL_ID}" \
    --host 0.0.0.0 \
    --port "${PREFILL_HTTP_PORT}" \
    --tensor-parallel-size 1 \
    --attention-backend "${ATTN_BACKEND}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
    "${SCHEDULER_ARGS[@]}" \
    "${EAGER_ARGS[@]}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTIL_PREFILL}" \
    --trust-remote-code \
    --seed 42 \
    --kv-transfer-config "${PREFILL_KV_CONFIG}" \
    "${PREFIX_CACHE_ARGS[@]}" \
    "${LSERVE_ARGS[@]}" \
    > prefill.log 2>&1 &
PIDS+=($!)

LSERVE_SIM_UNIFIED_KV="${LSERVE_SIM_UNIFIED_KV}" \
LSERVE_SIM_LOCAL_KV_FRACTION="${LSERVE_SIM_LOCAL_KV_FRACTION}" \
LSERVE_SIM_MISS_FALLBACK_PAGE="${LSERVE_SIM_MISS_FALLBACK_PAGE}" \
CUDA_VISIBLE_DEVICES=1 vllm serve "${MODEL_ID}" \
    --host 0.0.0.0 \
    --port "${DECODE_HTTP_PORT}" \
    --tensor-parallel-size 1 \
    --attention-backend "${ATTN_BACKEND}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
    "${SCHEDULER_ARGS[@]}" \
    "${EAGER_ARGS[@]}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTIL_DECODE}" \
    --trust-remote-code \
    --seed 42 \
    --kv-transfer-config "${DECODE_KV_CONFIG}" \
    "${PREFIX_CACHE_ARGS[@]}" \
    "${LSERVE_ARGS[@]}" \
    > decode.log 2>&1 &
PIDS+=($!)

wait_for_http_endpoint "http://127.0.0.1:${PREFILL_HTTP_PORT}/v1/models"
wait_for_http_endpoint "http://127.0.0.1:${DECODE_HTTP_PORT}/v1/models"

${PYTHON} "${PROXY_SCRIPT}" \
    --port "${PROXY_PORT}" \
    --prefill-url "http://127.0.0.1:${PREFILL_HTTP_PORT}" \
    --decode-url "http://127.0.0.1:${DECODE_HTTP_PORT}" \
    --kv-host "${VLLM_HOST_IP}" \
    --prefill-kv-port "${PREFILL_KV_PORT}" \
    --decode-kv-port "${DECODE_KV_PORT}" \
    > proxy.log 2>&1 &
PIDS+=($!)

wait_for_http_endpoint "http://127.0.0.1:${PROXY_PORT}/v1/completions"

printf "\n============================================================\n"
printf "Running LongBench prediction through disagg proxy...\n"
printf "============================================================\n"

PRED_EXTRA_ARGS=()
if [ "${SYNC_REQUESTS}" = "1" ]; then
    PRED_EXTRA_ARGS+=(--sync-requests)
fi

${PYTHON} pred_longbench_vllm_disagg.py \
    --model "${MODEL_ID}" \
    --base-model "${BASE_MODEL}" \
    --task "${TASK_LIST}" \
    --model-name-suffix "${SUFFIX}" \
    --output-dir ./pred \
    --config-dir ./config \
    --data-dir "${DATA_DIR}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --data-fraction 1 \
    --seed 42 \
    --api-base-url "http://127.0.0.1:${PROXY_PORT}" \
    --request-timeout 3600 \
    --client-concurrency "${CLIENT_CONCURRENCY}" \
    --overwrite-existing \
    "${PRED_EXTRA_ARGS[@]}"

printf "\n============================================================\n"
printf "Running evaluation...\n"
printf "============================================================\n"

${PYTHON} eval.py --results_path "./pred/${BASE_MODEL}/" --file-suffix "${SUFFIX}"

printf "\n============================================================\n"
printf "Done! Results saved to ./pred/%s/result.json\n" "${BASE_MODEL}"
printf "============================================================\n"
