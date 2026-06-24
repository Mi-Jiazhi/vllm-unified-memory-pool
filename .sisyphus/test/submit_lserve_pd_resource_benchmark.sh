printf "\n============================================================\n"
printf "LSERVE PD Disaggregation Resource Benchmark Sweep\n"
printf "============================================================\n\n"


VLLM_ROOT=/root/mount_data/vllm-unified-memory-pool
SCRIPT_DIR="${VLLM_ROOT}/.sisyphus/test/longbench"
BENCHMARK_DIR="${VLLM_ROOT}/benchmarks/disagg_benchmarks"
PROXY_SCRIPT="${BENCHMARK_DIR}/disagg_prefill_proxy_server.py"
GPU_COLLECTOR="${BENCHMARK_DIR}/gpu_metrics_collector.py"
SUMMARIZER="${BENCHMARK_DIR}/summarize_pd_resource_results.py"
PLOTTER="${BENCHMARK_DIR}/plot_pd_resource_results.py"

export PYTHONPATH="${VLLM_ROOT}:${VLLM_ROOT}/Lserve/omniserve:${VLLM_ROOT}/lserve-kernels:${PYTHONPATH:-}"
cd "${SCRIPT_DIR}"

MODEL_ID=${MODEL_ID:-gradientai/Llama-3-8B-Instruct-Gradient-1048k}
BASE_MODEL=${BASE_MODEL:-Llama-3-8B-Instruct-Gradient-1048k}
FULL_ATTENTION_HEADS_FILE=${FULL_ATTENTION_HEADS_FILE:-"${VLLM_ROOT}/Lserve/omniserve/attn_patterns/Llama-3-8B-Instruct-Gradient-1048k/full_attention_heads.tsv"}

ATTN_BACKEND=${ATTN_BACKEND:-LSERVE}
SPARSE_DECODE_MODE=${SPARSE_DECODE_MODE:-sparse}
STATIC_SPARSITY=${STATIC_SPARSITY:-0.5}
DYNAMIC_SPARSE_TOKEN_BUDGET=${DYNAMIC_SPARSE_TOKEN_BUDGET:-4096}
SPARSE_CONTEXT_MODE=${SPARSE_CONTEXT_MODE:-block_sparse}
LSERVE_KV_DTYPE=${LSERVE_KV_DTYPE:-int8}

DATASET_NAME=${DATASET_NAME:-sonnet}
SONNET_REPEAT_FACTOR=${SONNET_REPEAT_FACTOR:-32}
PREFIX_LEN=${PREFIX_LEN:-50}
INPUT_LENS=${INPUT_LENS:-"1024 4096 8192 16384"}
OUTPUT_LENS=${OUTPUT_LENS:-"16 128 512"}
REQUEST_RATES=${REQUEST_RATES:-"1 2 4 6"}
export VLLM_LOG_STATS_INTERVAL=${VLLM_LOG_STATS_INTERVAL:-0.5}
GPU_SAMPLE_INTERVAL=${GPU_SAMPLE_INTERVAL:-0.5}
WARMUP_SECONDS=${WARMUP_SECONDS:-10}
MEASUREMENT_SECONDS=${MEASUREMENT_SECONDS:-60}
# 1 = enable torch profiler (decode --profiler-config + /start_profile / /stop_profile); 0 = off.
ENABLE_PROFILE=${ENABLE_PROFILE:-0}

MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-60}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-32768}

GPU_MEMORY_UTIL_PREFILL=${GPU_MEMORY_UTIL_PREFILL:-0.40}
GPU_MEMORY_UTIL_DECODE=${GPU_MEMORY_UTIL_DECODE:-0.40}
LSERVE_SIM_UNIFIED_KV=${LSERVE_SIM_UNIFIED_KV:-0}
LSERVE_SIM_LOCAL_KV_FRACTION=${LSERVE_SIM_LOCAL_KV_FRACTION:-3}
LSERVE_SIM_MISS_FALLBACK_PAGE=${LSERVE_SIM_MISS_FALLBACK_PAGE:-0}
RESULT_ROOT=${RESULT_ROOT:-"${BENCHMARK_DIR}/results/lserve_pd_resource_${SLURM_JOB_ID:-manual}_$(date +%Y%m%d_%H%M%S)"}



PORT_BASE=${PORT_BASE:-$((20000 + ((${SLURM_JOB_ID:-$$}) % 20000)))}
PREFILL_HTTP_PORT=${PREFILL_HTTP_PORT:-$((PORT_BASE + 0))}
DECODE_HTTP_PORT=${DECODE_HTTP_PORT:-$((PORT_BASE + 1))}
PROXY_PORT=${PROXY_PORT:-$((PORT_BASE + 2))}
PREFILL_KV_PORT=${PREFILL_KV_PORT:-$((PORT_BASE + 3))}
DECODE_KV_PORT=${DECODE_KV_PORT:-$((PORT_BASE + 4))}
PREFILL_KV_PROXY_PORT=${PREFILL_KV_PROXY_PORT:-$((PORT_BASE + 5))}
DECODE_KV_PROXY_PORT=${DECODE_KV_PROXY_PORT:-$((PORT_BASE + 5))}
mkdir -p "${RESULT_ROOT}/logs"

export VLLM_HOST_IP=${VLLM_HOST_IP:-$(hostname -I | awk '{print $1}')}
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
# Avoid local health checks and profile-control requests being routed through HTTP proxies.
export no_proxy="127.0.0.1,localhost,${VLLM_HOST_IP},${no_proxy:-}"
export NO_PROXY="${no_proxy}"
# Large torch traces can take a long time to flush on stop_profile (see docs/contributing/profiling.md).
export VLLM_RPC_TIMEOUT=${VLLM_RPC_TIMEOUT:-1800000}
VLLM_PROFILE_STOP_TIMEOUT=${VLLM_PROFILE_STOP_TIMEOUT:-1800}

PIDS=()
COLLECTOR_PIDS=()

# Stop background metric collectors and serving processes when the job exits.
cleanup() {
    for pid in "${COLLECTOR_PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
            wait "${pid}" 2>/dev/null || true
        fi
    done
    for pid in "${PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
            wait "${pid}" 2>/dev/null || true
        fi
    done
}

trap cleanup EXIT

# Poll an HTTP endpoint until vLLM is ready.
# Usage: wait_for_http_endpoint <url> [max_wait_sec] [match_pattern] [watch_pid ...] [-- log_file ...]
wait_for_http_endpoint() {
    local _restore_e=0
    if [[ $- == *e* ]]; then
        _restore_e=1
        set +e
    fi

    local url="${1:?url is required}"
    local max_wait="${2:-300}"
    local match_pattern="${3:-}"
    local i=4
    local watch_pids=()
    local watch_logs=()
    local seen_dash=0
    while [ "${i}" -le "$#" ]; do
        local arg="${!i}"
        if [ "${arg}" = "--" ]; then
            seen_dash=1
        elif [ "${seen_dash}" -eq 0 ]; then
            watch_pids+=("${arg}")
        else
            watch_logs+=("${arg}")
        fi
        i=$((i + 1))
    done

    local start_ts
    start_ts=$(date +%s)
    local last_status="-"
    local last_body_head="-"
    local rc=0
    local tmp
    tmp="$(mktemp 2>/dev/null)"
    if [ -z "${tmp}" ]; then
        tmp="/tmp/wait_for_http.$$.${RANDOM}"
    fi

    echo "[wait] polling ${url} (max_wait=${max_wait}s, match='${match_pattern}')" >&2

    local _result=0
    while true; do
        : > "${tmp}" 2>/dev/null
        local status
        status="$(curl -sS --noproxy '*' -o "${tmp}" -w '%{http_code}' --max-time 5 "${url}" 2>/dev/null)"
        rc=$?
        if [ -z "${status}" ]; then
            status="000"
        fi
        last_status="${status}"
        if [ -s "${tmp}" ]; then
            last_body_head="$(head -c 200 "${tmp}" 2>/dev/null | tr '\n\r' '  ')"
        fi
        if [ "${status}" = "200" ]; then
            if [ -z "${match_pattern}" ] || grep -qE -- "${match_pattern}" "${tmp}" 2>/dev/null; then
                _result=0
                break
            fi
        fi

        local pid_dead=""
        for pid in "${watch_pids[@]:-}"; do
            if [ -n "${pid}" ] && ! kill -0 "${pid}" 2>/dev/null; then
                pid_dead="${pid}"
                break
            fi
        done
        if [ -n "${pid_dead}" ]; then
            echo "Background process pid=${pid_dead} exited before ${url} became ready." >&2
            echo "Last HTTP curl rc=${rc} status=${last_status} body=${last_body_head}" >&2
            for f in "${watch_logs[@]:-}"; do
                if [ -n "${f}" ] && [ -f "${f}" ]; then
                    echo "----- tail -n 80 ${f} -----" >&2
                    tail -n 80 "${f}" >&2
                fi
            done
            _result=2
            break
        fi

        local now elapsed
        now="$(date +%s)"
        elapsed=$((now - start_ts))
        if [ "${elapsed}" -ge "${max_wait}" ]; then
            echo "Timed out (${elapsed}s) waiting for ${url}" >&2
            echo "Last HTTP curl rc=${rc} status=${last_status} body=${last_body_head}" >&2
            for f in "${watch_logs[@]:-}"; do
                if [ -n "${f}" ] && [ -f "${f}" ]; then
                    echo "----- tail -n 80 ${f} -----" >&2
                    tail -n 80 "${f}" >&2
                fi
            done
            _result=1
            break
        fi

        if [ $((elapsed % 30)) -lt 2 ] && [ "${elapsed}" -gt 0 ]; then
            echo "[wait] still waiting ${url} elapsed=${elapsed}s last_status=${last_status} body_head=${last_body_head}" >&2
        fi
        sleep 2
    done

    rm -f "${tmp}" 2>/dev/null
    if [ "${_restore_e}" -eq 1 ]; then
        set -e
    fi
    return "${_result}"
}

# Ensure target ports are not already occupied by stale processes.
ensure_port_free() {
    local port="$1"
    local label="${2:-port ${port}}"
    if command -v ss >/dev/null 2>&1; then
        if ss -ltn "( sport = :${port} )" 2>/dev/null | tail -n +2 | grep -q "."; then
            echo "ERROR: ${label} (:${port}) is already in use. Kill the leftover process first." >&2
            ss -ltnp "( sport = :${port} )" 2>&1 | sed 's/^/  /' >&2 || true
            return 1
        fi
    elif command -v lsof >/dev/null 2>&1; then
        if lsof -iTCP:"${port}" -sTCP:LISTEN >/dev/null 2>&1; then
            echo "ERROR: ${label} (:${port}) is already in use. Kill the leftover process first." >&2
            lsof -iTCP:"${port}" -sTCP:LISTEN 2>&1 | sed 's/^/  /' >&2 || true
            return 1
        fi
    fi

    if command -v python >/dev/null 2>&1; then
        python - "${port}" "${label}" "${VLLM_HOST_IP}" <<'PY'
import socket
import sys

port = int(sys.argv[1])
label = sys.argv[2]
host = sys.argv[3]
checked_hosts = []
for bind_host in (host, "127.0.0.1", "0.0.0.0"):
    if bind_host and bind_host not in checked_hosts:
        checked_hosts.append(bind_host)

for bind_host in checked_hosts:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((bind_host, port))
    except OSError as exc:
        print(
            f"ERROR: {label} (:{port}) cannot bind on {bind_host}: {exc}. "
            "Kill the leftover process first or choose another PORT_BASE.",
            file=sys.stderr,
        )
        sys.exit(1)
    finally:
        sock.close()
PY
        return $?
    fi
    return 0
}

# The disaggregated proxy returns 404/405 for simple probes; any HTTP response means the socket is ready.
wait_for_proxy_ready() {
    local port="$1"
    local proxy_pid="$2"
    local proxy_log="$3"
    sleep 2
    if ! kill -0 "${proxy_pid}" 2>/dev/null; then
        echo "ERROR: proxy pid=${proxy_pid} exited right after launch." >&2
        echo "----- tail -n 80 ${proxy_log} -----" >&2
        tail -n 80 "${proxy_log}" >&2 || true
        return 1
    fi
    (
        set +e
        for _ in $(seq 1 60); do
            _code="$(curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${port}/" 2>/dev/null)"
            if [ -n "${_code}" ] && [ "${_code}" != "000" ]; then
                exit 0
            fi
            if ! kill -0 "${proxy_pid}" 2>/dev/null; then
                echo "ERROR: proxy pid=${proxy_pid} exited while waiting for socket." >&2
                echo "----- tail -n 80 ${proxy_log} -----" >&2
                tail -n 80 "${proxy_log}" >&2
                exit 2
            fi
            sleep 2
        done
        exit 1
    )
    local rc=$?
    if [ "${rc}" -ne 0 ]; then
        if [ "${rc}" -eq 1 ]; then
            echo "ERROR: proxy did not start listening on :${port} within 120s." >&2
            echo "----- tail -n 80 ${proxy_log} -----" >&2
            tail -n 80 "${proxy_log}" >&2 || true
        fi
        return 1
    fi
    return 0
}

# Convert a request rate and duration into the number of prompts to issue.
calc_num_prompts() {
    local request_rate="$1"
    local duration_seconds="$2"
    python -c "import math; print(max(1, int(math.ceil(float('${request_rate}') * float('${duration_seconds}')))))"
}

# Build the repeated sonnet dataset used by vllm bench serve.
prepare_dataset() {
    local dataset_path="${VLLM_ROOT}/benchmarks/sonnet_${SONNET_REPEAT_FACTOR}x.txt"
    : > "${dataset_path}"
    for _ in $(seq 1 "${SONNET_REPEAT_FACTOR}"); do
        cat "${VLLM_ROOT}/benchmarks/sonnet.txt" >> "${dataset_path}"
    done
    echo "${dataset_path}"
}

# Record immutable environment metadata for later result comparison.
capture_environment() {
    local output_path="$1"
    local git_sha="unknown"
    local gpu_names="unknown"
    local driver_version="unknown"
    local cuda_version="unknown"

    git_sha=$(git -C "${VLLM_ROOT}" rev-parse HEAD 2>/dev/null) || git_sha="unknown"
    if command -v nvidia-smi >/dev/null 2>&1; then
        gpu_names=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd "|" -) || gpu_names="unknown"
        driver_version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1) || driver_version="unknown"
        cuda_version=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version:[[:space:]]*\([0-9.]*\).*/\1/p' | head -n 1)
        [ -n "${cuda_version}" ] || cuda_version="unknown"
    fi

    cat > "${output_path}" <<EOF
{
  "git_commit_sha": "${git_sha}",
  "hostname": "$(hostname)",
  "gpu_names": "${gpu_names}",
  "driver_version": "${driver_version}",
  "cuda_version": "${cuda_version}",
  "slurm_job_id": "${SLURM_JOB_ID:-manual}"
}
EOF
}

# Write the benchmark configuration associated with one measurement directory.
write_run_config() {
    local output_path="$1"
    local run_id="$2"
    local trial_id="$3"
    local input_len="$4"
    local output_len="$5"
    local request_rate="$6"
    local warmup_num_prompts="$7"
    local measurement_num_prompts="$8"
    cat > "${output_path}" <<EOF
{
  "run_id": "${run_id}",
  "trial_id": ${trial_id},
  "serving_mode": "pd_disagg_lserve",
  "model": "${MODEL_ID}",
  "base_model": "${BASE_MODEL}",
  "dataset_name": "${DATASET_NAME}",
  "input_len": ${input_len},
  "output_len": ${output_len},
  "request_rate": ${request_rate},
  "prefix_len": ${PREFIX_LEN},
  "warmup_seconds": ${WARMUP_SECONDS},
  "measurement_seconds": ${MEASUREMENT_SECONDS},
  "warmup_num_prompts": ${warmup_num_prompts},
  "measurement_num_prompts": ${measurement_num_prompts},
  "enable_profile": $( [ "${ENABLE_PROFILE}" = "0" ] && echo false || echo true ),
  "gpu_sample_interval_seconds": ${GPU_SAMPLE_INTERVAL},
  "attention_backend": "${ATTN_BACKEND}",
  "full_attention_heads_file": "${FULL_ATTENTION_HEADS_FILE}",
  "static_sparsity": ${STATIC_SPARSITY},
  "dynamic_sparse_token_budget": ${DYNAMIC_SPARSE_TOKEN_BUDGET},
  "sparse_decode_mode": "${SPARSE_DECODE_MODE}",
  "sparse_context_mode": "${SPARSE_CONTEXT_MODE}",
  "lserve_kv_cache_dtype": "${LSERVE_KV_DTYPE}",
  "port_base": ${PORT_BASE},
  "prefill_http_port": ${PREFILL_HTTP_PORT},
  "decode_http_port": ${DECODE_HTTP_PORT},
  "proxy_port": ${PROXY_PORT},
  "prefill_kv_port": ${PREFILL_KV_PORT},
  "decode_kv_port": ${DECODE_KV_PORT},
  "prefill_kv_proxy_port": ${PREFILL_KV_PROXY_PORT},
  "decode_kv_proxy_port": ${DECODE_KV_PROXY_PORT},
  "gpu_memory_utilization_prefill": ${GPU_MEMORY_UTIL_PREFILL},
  "gpu_memory_utilization_decode": ${GPU_MEMORY_UTIL_DECODE},
  "max_model_len": ${MAX_MODEL_LEN},
  "max_num_seqs": ${MAX_NUM_SEQS},
  "max_num_batched_tokens": ${MAX_NUM_BATCHED_TOKENS},
  "lserve_sim_unified_kv": "${LSERVE_SIM_UNIFIED_KV}",
  "lserve_sim_local_kv_fraction": ${LSERVE_SIM_LOCAL_KV_FRACTION},
  "lserve_sim_miss_fallback_page": ${LSERVE_SIM_MISS_FALLBACK_PAGE}
}
EOF
}

LSERVE_ARGS=()
if [ "${ATTN_BACKEND}" = "LSERVE" ]; then
    LSERVE_ARGS=(
        --full-attention-heads-file "${FULL_ATTENTION_HEADS_FILE}"
        --static-sparsity "${STATIC_SPARSITY}"
        --dynamic-sparse-token-budget "${DYNAMIC_SPARSE_TOKEN_BUDGET}"
        --sparse-decode-mode "${SPARSE_DECODE_MODE}"
        --sparse-context-mode "${SPARSE_CONTEXT_MODE}"
        --lserve-kv-cache-dtype "${LSERVE_KV_DTYPE}"
    )
fi

PREFILL_KV_CONFIG=$(cat <<EOF
{"kv_connector":"P2pNcclConnector","kv_role":"kv_producer","kv_rank":0,"kv_parallel_size":2,"kv_buffer_size":"1e9","kv_port":"${PREFILL_KV_PORT}","kv_connector_extra_config":{"proxy_ip":"${VLLM_HOST_IP}","proxy_port":"${PREFILL_KV_PROXY_PORT}","http_ip":"${VLLM_HOST_IP}","http_port":"${PREFILL_HTTP_PORT}","send_type":"PUT_ASYNC","nccl_num_channels":"16"}}
EOF
)

DECODE_KV_CONFIG=$(cat <<EOF
{"kv_connector":"P2pNcclConnector","kv_role":"kv_consumer","kv_rank":1,"kv_parallel_size":2,"kv_buffer_size":"8e9","kv_port":"${DECODE_KV_PORT}","kv_connector_extra_config":{"proxy_ip":"${VLLM_HOST_IP}","proxy_port":"${DECODE_KV_PROXY_PORT}","http_ip":"${VLLM_HOST_IP}","http_port":"${DECODE_HTTP_PORT}","send_type":"PUT_ASYNC","nccl_num_channels":"16","mem_pool_size_gb": "192"}}
EOF
)

# Start prefill, decode, and proxy services for PD-disaggregated serving.
launch_pd_services() {
    local -a decode_profiler_args=()
    if [ "${ENABLE_PROFILE}" != "0" ]; then
        decode_profiler_args=(--profiler-config '{"profiler": "torch", "torch_profiler_dir": "/dockerdata/vllm_profile"}')
    fi

    ensure_port_free "${PREFILL_HTTP_PORT}" "Prefill HTTP" || return 1
    ensure_port_free "${DECODE_HTTP_PORT}"  "Decode HTTP"  || return 1
    ensure_port_free "${PROXY_PORT}"        "Proxy HTTP"   || return 1
    ensure_port_free "${PREFILL_KV_PORT}"   "Prefill KV"   || return 1
    ensure_port_free "${DECODE_KV_PORT}"    "Decode KV"    || return 1
    ensure_port_free "${PREFILL_KV_PROXY_PORT}" "P/D KV proxy" || return 1
    if [ "${DECODE_KV_PROXY_PORT}" != "${PREFILL_KV_PROXY_PORT}" ]; then
        ensure_port_free "${DECODE_KV_PROXY_PORT}" "Decode KV proxy" || return 1
    fi

    local prefill_log="${RESULT_ROOT}/logs/prefill.log"
    local decode_log="${RESULT_ROOT}/logs/decode.log"
    local proxy_log="${RESULT_ROOT}/logs/proxy.log"

    printf "Starting prefill server...\n"
    LSERVE_SIM_UNIFIED_KV=0 CUDA_VISIBLE_DEVICES=0 vllm serve "${MODEL_ID}" \
        --host 0.0.0.0 \
        --port "${PREFILL_HTTP_PORT}" \
        --tensor-parallel-size 1 \
        --attention-backend "${ATTN_BACKEND}" \
        --max-model-len "${MAX_MODEL_LEN}" \
        --max-num-seqs "${MAX_NUM_SEQS}" \
        --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
        --gpu-memory-utilization "${GPU_MEMORY_UTIL_PREFILL}" \
        --trust-remote-code \
        --seed 42 \
        --kv-transfer-config "${PREFILL_KV_CONFIG}" \
        "${LSERVE_ARGS[@]}" \
        > "${prefill_log}" 2>&1 &
    local prefill_pid=$!
    PIDS+=("${prefill_pid}")

    printf "Starting decode server...\n"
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
        --gpu-memory-utilization "${GPU_MEMORY_UTIL_DECODE}" \
        --trust-remote-code \
        --seed 42 \
        "${decode_profiler_args[@]}" \
        --kv-transfer-config "${DECODE_KV_CONFIG}" \
        "${LSERVE_ARGS[@]}" \
        > "${decode_log}" 2>&1 &
    local decode_pid=$!
    PIDS+=("${decode_pid}")

    local _models_ready_re='"object"[[:space:]]*:[[:space:]]*"model"'
    wait_for_http_endpoint "http://127.0.0.1:${PREFILL_HTTP_PORT}/v1/models" 600 \
        "${_models_ready_re}" "${prefill_pid}" -- "${prefill_log}" || return 1
    wait_for_http_endpoint "http://127.0.0.1:${DECODE_HTTP_PORT}/v1/models" 600 \
        "${_models_ready_re}" "${decode_pid}" -- "${decode_log}" || return 1

    printf "Starting proxy...\n"
    python "${PROXY_SCRIPT}" \
        --port "${PROXY_PORT}" \
        --prefill-url "http://127.0.0.1:${PREFILL_HTTP_PORT}" \
        --decode-url "http://127.0.0.1:${DECODE_HTTP_PORT}" \
        --kv-host "${VLLM_HOST_IP}" \
        --prefill-kv-port "${PREFILL_KV_PORT}" \
        --decode-kv-port "${DECODE_KV_PORT}" \
        > "${proxy_log}" 2>&1 &
    local proxy_pid=$!
    PIDS+=("${proxy_pid}")

    wait_for_proxy_ready "${PROXY_PORT}" "${proxy_pid}" "${proxy_log}" || return 1
}

# Start per-GPU utilization and memory metric collection.
start_collectors() {
    local run_dir="$1"
    COLLECTOR_PIDS=()
    python "${GPU_COLLECTOR}" \
        --gpu-id 0 \
        --role prefill \
        --interval "${GPU_SAMPLE_INTERVAL}" \
        --output "${run_dir}/prefill_gpu_metrics.csv" \
        > "${run_dir}/prefill_gpu_metrics.log" 2>&1 &
    COLLECTOR_PIDS+=($!)

    python "${GPU_COLLECTOR}" \
        --gpu-id 1 \
        --role decode \
        --interval "${GPU_SAMPLE_INTERVAL}" \
        --output "${run_dir}/decode_gpu_metrics.csv" \
        > "${run_dir}/decode_gpu_metrics.log" 2>&1 &
    COLLECTOR_PIDS+=($!)
}

# Stop metric collectors after one measurement phase.
stop_collectors() {
    for pid in "${COLLECTOR_PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
            wait "${pid}" 2>/dev/null || true
        fi
    done
    COLLECTOR_PIDS=()
}

# PD proxy does not expose /start_profile or /stop_profile; hit the decode vLLM HTTP port directly.
decode_start_profile() {
    local code
    code=$(
        curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' \
            -X POST "http://127.0.0.1:${DECODE_HTTP_PORT}/start_profile"
    )
    printf '[decode] POST /start_profile -> HTTP %s\n' "${code}"
    if [[ "${code}" != "200" ]]; then
        printf '[decode] ERROR: start_profile expected HTTP 200\n' >&2
        return 1
    fi
}

decode_stop_profile() {
    local code
    code=$(
        curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' \
            --max-time "${VLLM_PROFILE_STOP_TIMEOUT}" \
            -X POST "http://127.0.0.1:${DECODE_HTTP_PORT}/stop_profile"
    )
    printf '[decode] POST /stop_profile -> HTTP %s\n' "${code}"
    if [[ "${code}" != "200" ]]; then
        printf '[decode] ERROR: stop_profile expected HTTP 200\n' >&2
        return 1
    fi
}

# Run one vllm bench serve phase against the disaggregated proxy endpoint.
# Profiling is driven by decode_start_profile / decode_stop_profile (not --profile), because
# vllm bench would otherwise call those routes on the proxy and get 404.
run_benchmark_phase() {
    local input_len="$1"
    local output_len="$2"
    local request_rate="$3"
    local num_prompts="$4"
    local result_dir="$5"
    local filename="$6"
    vllm bench serve \
        --backend vllm \
        --model "${MODEL_ID}" \
        --dataset-name "${DATASET_NAME}" \
        --dataset-path "${DATASET_PATH}" \
        --sonnet-input-len "${input_len}" \
        --sonnet-output-len "${output_len}" \
        --sonnet-prefix-len "${PREFIX_LEN}" \
        --num-prompts "${num_prompts}" \
        --port "${PROXY_PORT}" \
        --request-rate "${request_rate}" \
        --save-result \
        --result-dir "${result_dir}" \
        --result-filename "${filename}"
}

DATASET_PATH=$(prepare_dataset)

printf "Model: %s\n" "${MODEL_ID}"
printf "Attention backend: %s\n" "${ATTN_BACKEND}"
printf "Sparse decode mode: %s\n" "${SPARSE_DECODE_MODE}"
printf "Static sparsity: %s\n" "${STATIC_SPARSITY}"
printf "LSERVE KV dtype: %s\n" "${LSERVE_KV_DTYPE}"
printf "Input lengths: %s\n" "${INPUT_LENS}"
printf "Output lengths: %s\n" "${OUTPUT_LENS}"
printf "Request rates: %s\n" "${REQUEST_RATES}"
printf "Port base: %s\n" "${PORT_BASE}"
printf "Prefill HTTP: %s, Decode HTTP: %s, Proxy: %s\n" \
    "${PREFILL_HTTP_PORT}" "${DECODE_HTTP_PORT}" "${PROXY_PORT}"
printf "Prefill KV: %s, Decode KV: %s, KV proxy: %s\n" \
    "${PREFILL_KV_PORT}" "${DECODE_KV_PORT}" "${PREFILL_KV_PROXY_PORT}"
printf "Result root: %s\n" "${RESULT_ROOT}"
printf "no_proxy: %s\n" "${no_proxy}"
printf "Enable profile: %s (set ENABLE_PROFILE=0 to disable)\n\n" \
    "$([ "${ENABLE_PROFILE}" = "0" ] && echo off || echo on)"

if ! command -v vllm >/dev/null 2>&1; then
    echo "ERROR: 'vllm' command not found on PATH. Activate the correct venv before running this script." >&2
    echo "Current PATH=${PATH}" >&2
    exit 127
fi

launch_pd_services || exit 1

trial_id=0
for input_len in ${INPUT_LENS}; do
    for output_len in ${OUTPUT_LENS}; do
        for request_rate in ${REQUEST_RATES}; do
            rate_token=${request_rate//./p}
            run_id="lserve_in${input_len}_out${output_len}_qps${rate_token}_trial${trial_id}"
            run_dir="${RESULT_ROOT}/${run_id}"
            mkdir -p "${run_dir}"

            warmup_num_prompts=$(calc_num_prompts "${request_rate}" "${WARMUP_SECONDS}")
            measurement_num_prompts=$(calc_num_prompts "${request_rate}" "${MEASUREMENT_SECONDS}")

            write_run_config \
                "${run_dir}/config.json" \
                "${run_id}" \
                "${trial_id}" \
                "${input_len}" \
                "${output_len}" \
                "${request_rate}" \
                "${warmup_num_prompts}" \
                "${measurement_num_prompts}"
            capture_environment "${run_dir}/environment.json"

            printf '\n------------------------------------------------------------\n'
            printf 'Running %s\n' "${run_id}"
            printf 'Warmup prompts: %s, measurement prompts: %s\n' \
                "${warmup_num_prompts}" "${measurement_num_prompts}"
            printf '%s\n' '------------------------------------------------------------'

            run_benchmark_phase \
                "${input_len}" "${output_len}" "${request_rate}" \
                "${warmup_num_prompts}" "${run_dir}" "warmup_result.json"

            start_collectors "${run_dir}"
            if [ "${ENABLE_PROFILE}" != "0" ]; then
                decode_start_profile
            fi
            run_benchmark_phase \
                "${input_len}" "${output_len}" "${request_rate}" \
                "${measurement_num_prompts}" "${run_dir}" "serving_result.json"
            if [ "${ENABLE_PROFILE}" != "0" ]; then
                decode_stop_profile
            fi
            stop_collectors

            trial_id=$((trial_id + 1))
            sleep 5
        done
    done
done

python "${SUMMARIZER}" --results-root "${RESULT_ROOT}"
python "${PLOTTER}" --results-root "${RESULT_ROOT}"

printf "\n============================================================\n"
printf "LSERVE PD benchmark complete. Results saved under %s\n" "${RESULT_ROOT}"
printf "============================================================\n"
