#!/bin/bash
#SBATCH --job-name=lserve-ukv-stats
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --partition=preempt
#SBATCH --account=peilab

set -euo pipefail

printf "\n============================================================\n"
printf "LServe Unified KV remote-stats minimal validation\n"
printf "============================================================\n"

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
PROXY_SCRIPT="${VLLM_ROOT}/benchmarks/disagg_benchmarks/disagg_prefill_proxy_server.py"
VERIFY_SCRIPT="${VLLM_ROOT}/.sisyphus/test/verify_lserve_unified_kv_remote_stats.py"
LONGBENCH_PRED_SCRIPT="${VLLM_ROOT}/.sisyphus/test/longbench/pred_longbench_vllm_disagg.py"
LONGBENCH_CONFIG_DIR="${VLLM_ROOT}/.sisyphus/test/longbench/config"
export PYTHONPATH="${VLLM_ROOT}:${VLLM_ROOT}/Lserve/omniserve:${VLLM_ROOT}/lserve-kernels:${PYTHONPATH:-}"
cd "${VLLM_ROOT}"

MODEL_ID=${MODEL_ID:-gradientai/Llama-3-8B-Instruct-Gradient-1048k}
BASE_MODEL=${BASE_MODEL:-Llama-3-8B-Instruct-Gradient-1048k}
FULL_ATTENTION_HEADS_FILE=${FULL_ATTENTION_HEADS_FILE:-${VLLM_ROOT}/Lserve/omniserve/attn_patterns/Llama-3-8B-Instruct-Gradient-1048k/full_attention_heads.tsv}
DATA_DIR=${DATA_DIR:-/project/peilab/mijiazhi/huggingface/hub/datasets--THUDM--LongBench/snapshots/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/longbench_extracted/data}
LONGBENCH_TASK=${LONGBENCH_TASK:-2wikimqa}
LONGBENCH_MIN_PROMPT_TOKENS=${LONGBENCH_MIN_PROMPT_TOKENS:-2048}
LONGBENCH_DATA_FRACTION=${LONGBENCH_DATA_FRACTION:-1}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-1}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-131072}
SPARSE_DECODE_MODE=${SPARSE_DECODE_MODE:-sparse}
STATIC_SPARSITY=${STATIC_SPARSITY:-0.5}
DYNAMIC_SPARSE_TOKEN_BUDGET=${DYNAMIC_SPARSE_TOKEN_BUDGET:-256}
LSERVE_KV_DTYPE=${LSERVE_KV_DTYPE:-int8}
GPU_MEMORY_UTIL_PREFILL=${GPU_MEMORY_UTIL_PREFILL:-0.45}
GPU_MEMORY_UTIL_DECODE=${GPU_MEMORY_UTIL_DECODE:-0.45}
RUN_BASELINE=${RUN_BASELINE:-1}
SYNC_REQUESTS=${SYNC_REQUESTS:-1}
CLIENT_CONCURRENCY=${CLIENT_CONCURRENCY:-1}
RUN_EVAL=${RUN_EVAL:-1}
PROXY_TIMEOUT=${PROXY_TIMEOUT:-7200}
PROXY_HEARTBEAT_INTERVAL=${PROXY_HEARTBEAT_INTERVAL:-30}

PREFILL_HTTP_PORT=${PREFILL_HTTP_PORT:-8110}
DECODE_HTTP_PORT=${DECODE_HTTP_PORT:-8210}
PROXY_PORT=${PROXY_PORT:-8010}
PREFILL_KV_PORT=${PREFILL_KV_PORT:-14679}
DECODE_KV_PORT=${DECODE_KV_PORT:-14680}
export VLLM_HOST_IP=${VLLM_HOST_IP:-$(hostname -I | awk '{print $1}')}
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1

RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
OUT_DIR="${VLLM_ROOT}/.sisyphus/test/unified_kv_remote_stats/${RUN_ID}"
mkdir -p "${OUT_DIR}"

PIDS=()

# Terminate background servers for the active validation phase.
cleanup() {
    for pid in "${PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
        fi
    done
}

trap cleanup EXIT

# Stop servers and wait for process exit before starting the next phase.
stop_servers() {
    cleanup
    for pid in "${PIDS[@]:-}"; do
        wait "${pid}" 2>/dev/null || true
    done
    PIDS=()
}

# Poll an HTTP endpoint until vLLM or the proxy is ready.
wait_for_http_endpoint() {
    local url="$1"
    local max_wait="${2:-420}"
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

LSERVE_ARGS=(
    --full-attention-heads-file "${FULL_ATTENTION_HEADS_FILE}"
    --static-sparsity "${STATIC_SPARSITY}"
    --dynamic-sparse-token-budget "${DYNAMIC_SPARSE_TOKEN_BUDGET}"
    --sparse-decode-mode "${SPARSE_DECODE_MODE}"
    --sparse-context-mode block_sparse
    --lserve-kv-cache-dtype "${LSERVE_KV_DTYPE}"
)

SCHEDULER_ARGS=(--no-async-scheduling)

PREFILL_KV_CONFIG=$(cat <<EOF
{"kv_connector":"P2pNcclConnector","kv_role":"kv_producer","kv_rank":0,"kv_parallel_size":2,"kv_buffer_size":"1e9","kv_port":"${PREFILL_KV_PORT}","kv_connector_extra_config":{"proxy_ip":"${VLLM_HOST_IP}","proxy_port":"30001","http_ip":"${VLLM_HOST_IP}","http_port":"${PREFILL_HTTP_PORT}","send_type":"PUT_ASYNC","nccl_num_channels":"16"}}
EOF
)

DECODE_KV_CONFIG=$(cat <<EOF
{"kv_connector":"P2pNcclConnector","kv_role":"kv_consumer","kv_rank":1,"kv_parallel_size":2,"kv_buffer_size":"8e9","kv_port":"${DECODE_KV_PORT}","kv_connector_extra_config":{"proxy_ip":"${VLLM_HOST_IP}","proxy_port":"30001","http_ip":"${VLLM_HOST_IP}","http_port":"${DECODE_HTTP_PORT}","send_type":"PUT_ASYNC","nccl_num_channels":"16"}}
EOF
)

# Start a P/D pair plus proxy, then run one LongBench task through the proxy.
run_phase() {
    local phase="$1"
    local unified="$2"
    local phase_dir="${OUT_DIR}/${phase}"
    local phase_suffix="unified_kv_${phase}"
    mkdir -p "${phase_dir}"

    printf "\n============================================================\n"
    printf "Phase: %s unified=%s\n" "${phase}" "${unified}"
    printf "============================================================\n"

    export LSERVE_PD_DEBUG=1
    export LSERVE_PD_DEBUG_MAX_EVENTS=10000
    export LSERVE_PD_PROFILE=1
    export LSERVE_PD_PROFILE_SYNC=1
    export LSERVE_PREFILL_PROFILE=1
    export LSERVE_PREFILL_PROFILE_SYNC=1
    export LSERVE_API_PROFILE=1
    export LSERVE_SCHEDULER_PROFILE=1
    export LSERVE_UNIFIED_KV_DEBUG=1
    export LSERVE_UNIFIED_KV_FETCH_MODE=host
    export LSERVE_UNIFIED_KV_FETCH_RECV_TIMEOUT_SEC=300
    export LSERVE_UNIFIED_KV_SERVICE_POLL_MS=1
    export LSERVE_UNIFIED_KV_WARM_POLICY=recent
    export LSERVE_UNIFIED_KV_WARM_PAGE_BUDGET=1

    if [ "${unified}" = "1" ]; then
        export LSERVE_UNIFIED_KV=1
        export LSERVE_UNIFIED_KV_DECODE_RESIDENCY=1
    else
        export LSERVE_UNIFIED_KV=0
        export LSERVE_UNIFIED_KV_DECODE_RESIDENCY=0
    fi

    printf "Starting prefill server...\n"
    CUDA_VISIBLE_DEVICES=0 vllm serve "${MODEL_ID}" \
        --host 0.0.0.0 \
        --port "${PREFILL_HTTP_PORT}" \
        --tensor-parallel-size 1 \
        --attention-backend LSERVE \
        --max-model-len "${MAX_MODEL_LEN}" \
        --max-num-seqs "${MAX_NUM_SEQS}" \
        --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
        "${SCHEDULER_ARGS[@]}" \
        --gpu-memory-utilization "${GPU_MEMORY_UTIL_PREFILL}" \
        --trust-remote-code \
        --seed 42 \
        --enable-log-requests \
        --no-enable-prefix-caching \
        --kv-transfer-config "${PREFILL_KV_CONFIG}" \
        "${LSERVE_ARGS[@]}" \
        > "${phase_dir}/prefill.log" 2>&1 &
    PIDS+=($!)

    printf "Starting decode server...\n"
    CUDA_VISIBLE_DEVICES=1 vllm serve "${MODEL_ID}" \
        --host 0.0.0.0 \
        --port "${DECODE_HTTP_PORT}" \
        --tensor-parallel-size 1 \
        --attention-backend LSERVE \
        --max-model-len "${MAX_MODEL_LEN}" \
        --max-num-seqs "${MAX_NUM_SEQS}" \
        --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
        "${SCHEDULER_ARGS[@]}" \
        --gpu-memory-utilization "${GPU_MEMORY_UTIL_DECODE}" \
        --trust-remote-code \
        --seed 42 \
        --enable-log-requests \
        --no-enable-prefix-caching \
        --kv-transfer-config "${DECODE_KV_CONFIG}" \
        "${LSERVE_ARGS[@]}" \
        > "${phase_dir}/decode.log" 2>&1 &
    PIDS+=($!)

    wait_for_http_endpoint "http://127.0.0.1:${PREFILL_HTTP_PORT}/v1/models"
    wait_for_http_endpoint "http://127.0.0.1:${DECODE_HTTP_PORT}/v1/models"

    printf "Starting proxy...\n"
    "${PYTHON}" "${PROXY_SCRIPT}" \
        --port "${PROXY_PORT}" \
        --prefill-url "http://127.0.0.1:${PREFILL_HTTP_PORT}" \
        --decode-url "http://127.0.0.1:${DECODE_HTTP_PORT}" \
        --kv-host "${VLLM_HOST_IP}" \
        --prefill-kv-port "${PREFILL_KV_PORT}" \
        --decode-kv-port "${DECODE_KV_PORT}" \
        --timeout "${PROXY_TIMEOUT}" \
        --heartbeat-interval "${PROXY_HEARTBEAT_INTERVAL}" \
        > "${phase_dir}/proxy.log" 2>&1 &
    PIDS+=($!)

    wait_for_http_endpoint "http://127.0.0.1:${PROXY_PORT}/v1/completions"

    printf "Running LongBench task through disagg proxy...\n"
    PRED_EXTRA_ARGS=()
    if [ "${SYNC_REQUESTS}" = "1" ]; then
        PRED_EXTRA_ARGS+=(--sync-requests)
    fi

    "${PYTHON}" "${LONGBENCH_PRED_SCRIPT}" \
        --model "${MODEL_ID}" \
        --base-model "${BASE_MODEL}" \
        --task "${LONGBENCH_TASK}" \
        --model-name-suffix "${phase_suffix}" \
        --output-dir "${phase_dir}/pred" \
        --config-dir "${LONGBENCH_CONFIG_DIR}" \
        --data-dir "${DATA_DIR}" \
        --max-model-len "${MAX_MODEL_LEN}" \
        --min-prompt-tokens "${LONGBENCH_MIN_PROMPT_TOKENS}" \
        --data-fraction "${LONGBENCH_DATA_FRACTION}" \
        --seed 42 \
        --api-base-url "http://127.0.0.1:${PROXY_PORT}" \
        --request-timeout "${PROXY_TIMEOUT}" \
        --client-concurrency "${CLIENT_CONCURRENCY}" \
        --overwrite-existing \
        "${PRED_EXTRA_ARGS[@]}" \
        > "${phase_dir}/longbench.log" 2>&1

    if [ "${RUN_EVAL}" = "1" ]; then
        "${PYTHON}" "${VLLM_ROOT}/.sisyphus/test/longbench/eval.py" \
            --results_path "${phase_dir}/pred/${BASE_MODEL}/" \
            --file-suffix "${phase_suffix}" \
            > "${phase_dir}/eval.log" 2>&1
    fi

    stop_servers
}

printf "Run id: %s\n" "${RUN_ID}"
printf "Output dir: %s\n" "${OUT_DIR}"
printf "Model: %s\n" "${MODEL_ID}"
printf "LongBench task: %s\n" "${LONGBENCH_TASK}"
printf "LongBench data dir: %s\n" "${DATA_DIR}"
printf "LongBench min prompt tokens: %s\n" "${LONGBENCH_MIN_PROMPT_TOKENS}"
printf "LongBench data fraction: %s\n" "${LONGBENCH_DATA_FRACTION}"
printf "Max model len: %s\n" "${MAX_MODEL_LEN}"
printf "Max num batched tokens: %s\n" "${MAX_NUM_BATCHED_TOKENS}"
printf "Dynamic sparse token budget: %s\n" "${DYNAMIC_SPARSE_TOKEN_BUDGET}"
printf "Sync requests: %s\n" "${SYNC_REQUESTS}"
printf "Client concurrency: %s\n" "${CLIENT_CONCURRENCY}"
printf "Proxy timeout: %s\n" "${PROXY_TIMEOUT}"

case "${LONGBENCH_TASK}" in
    *+*)
        echo "This Unified KV validation script expects one LongBench task; got ${LONGBENCH_TASK}" >&2
        exit 1
        ;;
esac

if [ "${RUN_BASELINE}" = "1" ]; then
    run_phase baseline 0
fi
run_phase unified 1

printf "\n============================================================\n"
printf "Checking outputs and Unified KV logs\n"
printf "============================================================\n"

if [ "${RUN_BASELINE}" = "1" ]; then
    "${PYTHON}" "${VERIFY_SCRIPT}" \
        --compare-jsonl-left "${OUT_DIR}/baseline/pred/${BASE_MODEL}/${LONGBENCH_TASK}-unified_kv_baseline.jsonl" \
        --compare-jsonl-right "${OUT_DIR}/unified/pred/${BASE_MODEL}/${LONGBENCH_TASK}-unified_kv_unified.jsonl"
fi

"${PYTHON}" "${VERIFY_SCRIPT}" \
    --log "${OUT_DIR}/unified/prefill.log" \
    --log "${OUT_DIR}/unified/decode.log" \
    --require-pattern "kind=1" \
    --require-pattern "kind=0" \
    --require-pattern "phase3 fetch request" \
    --require-pattern "phase3 fetch response"

printf "\nUnified KV remote-stats validation finished. Outputs: %s\n" "${OUT_DIR}"
