#!/usr/bin/env bash

printf "\n============================================================\n"
printf "LServe PD Disaggregation Resource Benchmark Sweep\n"
printf "============================================================\n"
# Self-identification: print the running script path/mtime/md5 so that sbatch
# snapshots, stale copies, or cached versions can be told apart.
_THIS_SCRIPT="${BASH_SOURCE[0]:-$0}"
printf "[script] path=%s\n" "${_THIS_SCRIPT}"
printf "[script] mtime=%s\n" "$(stat -c '%y' "${_THIS_SCRIPT}" 2>/dev/null || echo unknown)"
printf "[script] md5=%s\n"   "$(md5sum "${_THIS_SCRIPT}" 2>/dev/null | awk '{print $1}')"
printf "[script] host=%s pid=%s\n" "$(hostname)" "$$"

# ---- CLI argument parsing ----
_CLI_ENABLE_NSYS_PROFILER=0
while [ $# -gt 0 ]; do
    case "$1" in
        --enable-profiler|--enable_profiler)
            _CLI_ENABLE_NSYS_PROFILER=1
            shift
            ;;
        *)
            shift
            ;;
    esac
done
# ---- end CLI argument parsing ----

VLLM_ROOT=${VLLM_ROOT:-/dockerdata/vllm-unified-memory-pool}
SCRIPT_DIR="${VLLM_ROOT}/.sisyphus/test/longbench"
BENCHMARK_DIR="${VLLM_ROOT}/benchmarks/disagg_benchmarks"
PROXY_SCRIPT="${BENCHMARK_DIR}/disagg_prefill_proxy_server.py"
GPU_COLLECTOR="${BENCHMARK_DIR}/gpu_metrics_collector.py"
SUMMARIZER="${BENCHMARK_DIR}/summarize_pd_resource_results.py"
PLOTTER="${BENCHMARK_DIR}/plot_pd_resource_results.py"

export PYTHONPATH="${VLLM_ROOT}:${VLLM_ROOT}/Lserve/omniserve:${VLLM_ROOT}/lserve-kernels:${PYTHONPATH:-}"
cd "${VLLM_ROOT}"

MODEL_ID=${MODEL_ID:-gradientai/Llama-3-8B-Instruct-Gradient-1048k}
BASE_MODEL=${BASE_MODEL:-Llama-3-8B-Instruct-Gradient-1048k}
FULL_ATTENTION_HEADS_FILE=${FULL_ATTENTION_HEADS_FILE:-${VLLM_ROOT}/Lserve/omniserve/attn_patterns/Llama-3-8B-Instruct-Gradient-1048k/full_attention_heads.tsv}

ATTN_BACKEND=${ATTN_BACKEND:-LSERVE}
SPARSE_DECODE_MODE=${SPARSE_DECODE_MODE:-sparse}
STATIC_SPARSITY=${STATIC_SPARSITY:-0.5}
DYNAMIC_SPARSE_TOKEN_BUDGET=${DYNAMIC_SPARSE_TOKEN_BUDGET:-4096}
SPARSE_CONTEXT_MODE=${SPARSE_CONTEXT_MODE:-block_sparse}
LSERVE_KV_DTYPE=${LSERVE_KV_DTYPE:-int8}

# ---- Sonnet workload sweep knobs ----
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

MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-60}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-32768}

GPU_MEMORY_UTIL_PREFILL=${GPU_MEMORY_UTIL_PREFILL:-0.40}
GPU_MEMORY_UTIL_DECODE=${GPU_MEMORY_UTIL_DECODE:-0.40}

# ---- Phase selection: baseline (LSERVE_UNIFIED_KV=0) vs unified (=1) ----
RUN_BASELINE=${RUN_BASELINE:-1}

# ---- Torch profiler modes (mutually composable; ENABLE_PROFILE=1 -> both) ----
ENABLE_PROFILE=${ENABLE_PROFILE:-0}
ENABLE_PROFILE_prefill=${ENABLE_PROFILE_prefill:-0}
ENABLE_PROFILE_decode=${ENABLE_PROFILE_decode:-0}
PROFILE_PREFILL=0
PROFILE_DECODE=0
if [ "${ENABLE_PROFILE}" != "0" ]; then
    PROFILE_PREFILL=1
    PROFILE_DECODE=1
fi
if [ "${ENABLE_PROFILE_prefill}" != "0" ]; then
    PROFILE_PREFILL=1
fi
if [ "${ENABLE_PROFILE_decode}" != "0" ]; then
    PROFILE_DECODE=1
fi

# ---- Unified KV / TMA fetch / compile knobs (must be exported for vLLM) ----
export VLLM_DISABLE_COMPILE_CACHE=${VLLM_DISABLE_COMPILE_CACHE:-1}
export LSERVE_TORCH_COMPILE_SM_CARVEOUT=${LSERVE_TORCH_COMPILE_SM_CARVEOUT:-4}
export LSERVE_TORCH_COMPILE_GEMM_MODE=${LSERVE_TORCH_COMPILE_GEMM_MODE:-tma}
export LSERVE_TMA_FETCH_NUM_SMS=${LSERVE_TMA_FETCH_NUM_SMS:-4}
export LSERVE_UNIFIED_KV_PK_LAUNCH_AFTER_PREFILL=${LSERVE_UNIFIED_KV_PK_LAUNCH_AFTER_PREFILL:-0}
export LSERVE_UNIFIED_KV_EVICTION_POLICY=${LSERVE_UNIFIED_KV_EVICTION_POLICY:-lru}
export LSERVE_UNIFIED_KV_FETCH_MODE=${LSERVE_UNIFIED_KV_FETCH_MODE:-tma}
if [ "${LSERVE_UNIFIED_KV_FETCH_MODE}" = "tma" ]; then
    export LSERVE_TMA_FETCH_WORKER_MODE=${LSERVE_TMA_FETCH_WORKER_MODE:-mps}
fi
export LSERVE_UNIFIED_KV_FETCH_RECV_TIMEOUT_SEC=${LSERVE_UNIFIED_KV_FETCH_RECV_TIMEOUT_SEC:-300}
export LSERVE_UNIFIED_KV_SERVICE_POLL_MS=${LSERVE_UNIFIED_KV_SERVICE_POLL_MS:-1}
export LSERVE_UNIFIED_KV_WARM_POLICY=${LSERVE_UNIFIED_KV_WARM_POLICY:-score_topk}
export LSERVE_UNIFIED_KV_WARM_PAGE_BUDGET=${LSERVE_UNIFIED_KV_WARM_PAGE_BUDGET:-0}
export LSERVE_PD_DEBUG=${LSERVE_PD_DEBUG:-0}
export LSERVE_PD_DEBUG_MAX_EVENTS=${LSERVE_PD_DEBUG_MAX_EVENTS:-10000}
export LSERVE_PD_PROFILE=${LSERVE_PD_PROFILE:-0}
export LSERVE_PD_PROFILE_SYNC=${LSERVE_PD_PROFILE_SYNC:-0}
export LSERVE_PREFILL_PROFILE=${LSERVE_PREFILL_PROFILE:-0}
export LSERVE_PREFILL_PROFILE_SYNC=${LSERVE_PREFILL_PROFILE_SYNC:-0}
export LSERVE_API_PROFILE=${LSERVE_API_PROFILE:-0}
export LSERVE_SCHEDULER_PROFILE=${LSERVE_SCHEDULER_PROFILE:-0}
export LSERVE_UNIFIED_KV_DEBUG=${LSERVE_UNIFIED_KV_DEBUG:-0}
export LSERVE_PK_FIRE_AND_WAIT_RECORD_METRICS=${LSERVE_PK_FIRE_AND_WAIT_RECORD_METRICS:-0}

# ---- Server / proxy timeouts ----
PROXY_TIMEOUT=${PROXY_TIMEOUT:-7200}
VLLM_SERVER_STARTUP_TIMEOUT=${VLLM_SERVER_STARTUP_TIMEOUT:-1800}

# ---- Nsight Compute on the prefill vLLM server (off by default) ----
ENABLE_NCU_PREFILL=${ENABLE_NCU_PREFILL:-0}
NCU_PREFILL_PHASE=${NCU_PREFILL_PHASE:-all}  # unified, baseline, or all
NCU_PREFILL_KERNEL_NAME=${NCU_PREFILL_KERNEL_NAME:-regex:triton_tem_fused__to_copy_add_mean_mm_mul_pow_rsqrt_t_2|triton_mm_persistent_tma}
NCU_PREFILL_LAUNCH_SKIP=${NCU_PREFILL_LAUNCH_SKIP:-128}
NCU_PREFILL_LAUNCH_COUNT=${NCU_PREFILL_LAUNCH_COUNT:-3}
NCU_PREFILL_SECTIONS=${NCU_PREFILL_SECTIONS:-LaunchStats,Occupancy,SpeedOfLight,SchedulerStats,WarpStateStats,MemoryWorkloadAnalysis}
NCU_PREFILL_EXTRA_ARGS=${NCU_PREFILL_EXTRA_ARGS:---replay-mode kernel}
NCU_PREFILL_SHUTDOWN_GRACE=${NCU_PREFILL_SHUTDOWN_GRACE:-120}
PROCESS_CLEANUP_GRACE=${PROCESS_CLEANUP_GRACE:-5}

# ---- Nsight Systems profiler (off by default) ----
ENABLE_NSYS_PROFILER=${ENABLE_NSYS_PROFILER:-${_CLI_ENABLE_NSYS_PROFILER}}
NSYS_PROFILER_PHASE=${NSYS_PROFILER_PHASE:-all}   # unified, baseline, or all
NSYS_PROFILER_ROLE=${NSYS_PROFILER_ROLE:-all}      # prefill, decode, or all
NSYS_PROFILER_TRACE=${NSYS_PROFILER_TRACE:-cuda,nvtx}
NSYS_PROFILER_CAPTURE_RANGE=${NSYS_PROFILER_CAPTURE_RANGE:-cudaProfilerApi}
NSYS_PROFILER_EXTRA_ARGS=${NSYS_PROFILER_EXTRA_ARGS:---gpu-metrics-devices=cuda-visible --gpu-metrics-frequency=10000}

# ---- Ports (fixed; overridable for SLURM multi-job) ----
PREFILL_HTTP_PORT=${PREFILL_HTTP_PORT:-8110}
DECODE_HTTP_PORT=${DECODE_HTTP_PORT:-8210}
PROXY_PORT=${PROXY_PORT:-8010}
PREFILL_KV_PORT=${PREFILL_KV_PORT:-14679}
DECODE_KV_PORT=${DECODE_KV_PORT:-14680}
LSERVE_KV_ENGINE_ID=${LSERVE_KV_ENGINE_ID:-$(cat /proc/sys/kernel/random/uuid)}
export VLLM_HOST_IP=${VLLM_HOST_IP:-$(hostname -I | awk '{print $1}')}
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1

# This machine's shell sets http_proxy/https_proxy (Squid); without no_proxy,
# curl http://127.0.0.1:<port> gets intercepted and returns 503, making the
# wait loop never see vLLM's own 200. Put local addresses on no_proxy.
export no_proxy="127.0.0.1,localhost,${VLLM_HOST_IP},${no_proxy:-}"
export NO_PROXY="${no_proxy}"
export VLLM_RPC_TIMEOUT=${VLLM_RPC_TIMEOUT:-1800000}
VLLM_PROFILE_START_TIMEOUT=${VLLM_PROFILE_START_TIMEOUT:-300}
VLLM_PROFILE_STOP_TIMEOUT=${VLLM_PROFILE_STOP_TIMEOUT:-1800}

RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
OUTPUT_DIR=${OUTPUT_DIR:-/root/mount_data/vllm-unified-memory-pool/.sisyphus/test/pd_resource_results}
RESULT_ROOT=${RESULT_ROOT:-${OUTPUT_DIR}/lserve_pd_resource_${SLURM_JOB_ID:-manual}_${RUN_ID}}

# MPS pipe dir MUST be a SHORT path on a LOCAL filesystem: Unix-socket sun_path
# is capped at ~108 bytes, and networked/overlay mounts cannot host the named
# pipes, so the daemon silently fails to start there. Keep it in /tmp or a
# local disk; only point these at custom dirs if they satisfy both constraints.
export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-/dockerdata/tmp/nvidia-mps}
export CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY:-/dockerdata/tmp/nvidia-mps-log}
mkdir -p "${RESULT_ROOT}/logs" "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"
# Start the MPS control daemon idempotently (no-op if one is already running on
# this pipe dir), then print the server list to confirm it is reachable.
if ! echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1; then
    nvidia-cuda-mps-control -d || true
fi
echo get_server_list | nvidia-cuda-mps-control || true

TORCH_PROFILER_DIR=${TORCH_PROFILER_DIR:-/dockerdata/vllm_profile/${RUN_ID}}
_DEFAULT_PREFILL_PROFILER_CONFIG=$(cat <<EOF
{"profiler":"torch","torch_profiler_dir":"${TORCH_PROFILER_DIR}/prefill","torch_profiler_with_stack":true,"torch_profiler_record_shapes":true,"torch_profiler_use_gzip":true,"torch_profiler_dump_cuda_time_total":true,"ignore_frontend":true}
EOF
)
_DEFAULT_DECODE_PROFILER_CONFIG=$(cat <<EOF
{"profiler":"torch","torch_profiler_dir":"${TORCH_PROFILER_DIR}/decode","torch_profiler_with_stack":true,"torch_profiler_record_shapes":true,"torch_profiler_use_gzip":true,"torch_profiler_dump_cuda_time_total":true,"ignore_frontend":true}
EOF
)
prefill_profiler_config="${PREFILL_PROFILER_CONFIG:-${_DEFAULT_PREFILL_PROFILER_CONFIG}}"
decode_profiler_config="${DECODE_PROFILER_CONFIG:-${_DEFAULT_DECODE_PROFILER_CONFIG}}"

export LSERVE_PK_FIRE_AND_WAIT_METRICS_FILE=${LSERVE_PK_FIRE_AND_WAIT_METRICS_FILE:-${RESULT_ROOT}/lserve_pk_fire_and_wait_metrics.jsonl}
export LSERVE_PK_LRU_METRICS_FILE=${LSERVE_PK_LRU_METRICS_FILE:-${RESULT_ROOT}/lserve_pk_lru_metrics.jsonl}

PIDS=()
NCU_PIDS=()
COLLECTOR_PIDS=()

is_ncu_pid() {
    local needle="$1"
    local pid
    for pid in "${NCU_PIDS[@]:-}"; do
        if [ "${pid}" = "${needle}" ]; then
            return 0
        fi
    done
    return 1
}

child_pids() {
    local pid="$1"
    pgrep -P "${pid}" 2>/dev/null || true
}

kill_process_tree() {
    local signal="$1"
    local pid="$2"
    local child
    for child in $(child_pids "${pid}"); do
        kill_process_tree "${signal}" "${child}"
    done
    if kill -0 "${pid}" 2>/dev/null; then
        kill "-${signal}" "${pid}" 2>/dev/null || true
    fi
}

pids_listening_on_port() {
    local port="$1"
    if command -v ss >/dev/null 2>&1; then
        ss -ltnp "( sport = :${port} )" 2>/dev/null \
            | awk 'match($0, /pid=[0-9]+/) { print substr($0, RSTART + 4, RLENGTH - 4) }' \
            | sort -u
    elif command -v lsof >/dev/null 2>&1; then
        lsof -tiTCP:"${port}" -sTCP:LISTEN 2>/dev/null | sort -u
    fi
}

kill_known_port_listeners() {
    local signal="$1"
    local port pid
    for port in \
        "${PREFILL_HTTP_PORT}" "${DECODE_HTTP_PORT}" "${PROXY_PORT}" \
        "${PREFILL_KV_PORT}" "${DECODE_KV_PORT}"
    do
        for pid in $(pids_listening_on_port "${port}"); do
            if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
                kill_process_tree "${signal}" "${pid}"
            fi
        done
    done
}

# Stop background servers + metric collectors when the job exits.
cleanup() {
    local ncu_signaled=0
    for pid in "${NCU_PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill -INT "${pid}" 2>/dev/null || true
            ncu_signaled=1
        fi
    done
    if [ "${ncu_signaled}" = "1" ]; then
        sleep "${NCU_PREFILL_SHUTDOWN_GRACE}"
    fi
    for pid in "${COLLECTOR_PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
            wait "${pid}" 2>/dev/null || true
        fi
    done
    for pid in "${PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            if is_ncu_pid "${pid}"; then
                :
            fi
            kill_process_tree TERM "${pid}"
        fi
    done
    kill_known_port_listeners TERM
    sleep "${PROCESS_CLEANUP_GRACE}"
    for pid in "${PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill_process_tree KILL "${pid}"
        fi
    done
    kill_known_port_listeners KILL
}

trap cleanup EXIT

# Stop servers and wait for process exit before starting the next phase.
stop_servers() {
    cleanup
    local pid
    for pid in "${NCU_PIDS[@]:-}"; do
        if [ -n "${pid}" ]; then
            wait "${pid}" 2>/dev/null || true
        fi
    done
    for pid in "${PIDS[@]:-}"; do
        wait "${pid}" 2>/dev/null || true
    done
    PIDS=()
    NCU_PIDS=()
    COLLECTOR_PIDS=()
}

# Poll an HTTP endpoint until vLLM or the proxy is ready.
# Usage: wait_for_http_endpoint <url> [max_wait_sec] [match_pattern] [watch_pid ...] [-- log_file ...]
wait_for_http_endpoint() {
    local _restore_e=0
    if [[ $- == *e* ]]; then
        _restore_e=1
        set +e
    fi

    local url="${1:?url is required}"
    local max_wait="${2:-420}"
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
    return 0
}

ncu_prefill_enabled_for_phase() {
    local phase="$1"
    local enabled
    local phase_selector
    enabled="$(printf '%s' "${ENABLE_NCU_PREFILL}" | tr '[:upper:]' '[:lower:]')"
    phase_selector="$(printf '%s' "${NCU_PREFILL_PHASE}" | tr '[:upper:]' '[:lower:]')"
    case "${enabled}" in
        1|true|yes|on) ;;
        *) return 1 ;;
    esac
    case "${phase_selector}" in
        all|"${phase}") return 0 ;;
        *) return 1 ;;
    esac
}

build_ncu_prefill_cmd() {
    local phase_dir="$1"
    local -n out_cmd="$2"
    local -a section_args=()
    local section
    local old_ifs="${IFS}"
    IFS=','
    for section in ${NCU_PREFILL_SECTIONS}; do
        if [ -n "${section}" ]; then
            section_args+=(--section "${section}")
        fi
    done
    IFS="${old_ifs}"

    # shellcheck disable=SC2206
    local -a extra_args=( ${NCU_PREFILL_EXTRA_ARGS} )
    out_cmd=(
        ncu
        --target-processes all
        --kernel-name "${NCU_PREFILL_KERNEL_NAME}"
        --launch-skip "${NCU_PREFILL_LAUNCH_SKIP}"
        --launch-count "${NCU_PREFILL_LAUNCH_COUNT}"
        --force-overwrite
        -o "${phase_dir}/prefill_ncu"
        "${section_args[@]}"
        "${extra_args[@]}"
    )
}

# Check whether nsys profiler is enabled for a given phase and role.
# Usage: nsys_profiler_enabled_for_phase <phase> <role>
nsys_profiler_enabled_for_phase() {
    local phase="$1"
    local role="${2:-all}"
    local enabled
    local phase_selector
    local role_selector
    enabled="$(printf '%s' "${ENABLE_NSYS_PROFILER}" | tr '[:upper:]' '[:lower:]')"
    phase_selector="$(printf '%s' "${NSYS_PROFILER_PHASE}" | tr '[:upper:]' '[:lower:]')"
    role_selector="$(printf '%s' "${NSYS_PROFILER_ROLE}" | tr '[:upper:]' '[:lower:]')"
    case "${enabled}" in
        1|true|yes|on) ;;
        *) return 1 ;;
    esac
    case "${phase_selector}" in
        all|"${phase}") ;;
        *) return 1 ;;
    esac
    case "${role_selector}" in
        all|"${role}") return 0 ;;
        *) return 1 ;;
    esac
}

# Usage: build_nsys_profiler_cmd <role> <phase_dir> <nameref_out_cmd>
build_nsys_profiler_cmd() {
    local role="$1"       # "prefill" or "decode"
    local phase_dir="$2"
    local -n out_cmd="$3"
    # shellcheck disable=SC2206
    local -a extra_args=( ${NSYS_PROFILER_EXTRA_ARGS} )
    local -a capture_args=()
    if [ -n "${NSYS_PROFILER_CAPTURE_RANGE}" ] && \
       [ "${NSYS_PROFILER_CAPTURE_RANGE}" != "none" ]; then
        capture_args=(--capture-range="${NSYS_PROFILER_CAPTURE_RANGE}")
    fi
    out_cmd=(
        nsys profile
        -t "${NSYS_PROFILER_TRACE}"
        "${capture_args[@]}"
        --force-overwrite=true
        -o "${phase_dir}/${role}_nsys_${RUN_ID}"
        "${extra_args[@]}"
    )
}

# The disaggregated proxy returns 404/405 for simple probes; any HTTP response
# (non-000) + PID alive means the socket is ready.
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

# Build the repeated sonnet dataset used by `vllm bench serve`.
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
    local phase="$2"
    local unified="$3"
    local trial_id="$4"
    local input_len="$5"
    local output_len="$6"
    local request_rate="$7"
    local warmup_num_prompts="$8"
    local measurement_num_prompts="$9"
    cat > "${output_path}" <<EOF
{
  "phase": "${phase}",
  "unified_kv": ${unified},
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
  "gpu_sample_interval_seconds": ${GPU_SAMPLE_INTERVAL},
  "attention_backend": "${ATTN_BACKEND}",
  "full_attention_heads_file": "${FULL_ATTENTION_HEADS_FILE}",
  "static_sparsity": ${STATIC_SPARSITY},
  "dynamic_sparse_token_budget": ${DYNAMIC_SPARSE_TOKEN_BUDGET},
  "sparse_decode_mode": "${SPARSE_DECODE_MODE}",
  "sparse_context_mode": "${SPARSE_CONTEXT_MODE}",
  "lserve_kv_cache_dtype": "${LSERVE_KV_DTYPE}",
  "lserve_kv_engine_id": "${LSERVE_KV_ENGINE_ID}",
  "prefill_http_port": ${PREFILL_HTTP_PORT},
  "decode_http_port": ${DECODE_HTTP_PORT},
  "proxy_port": ${PROXY_PORT},
  "prefill_kv_port": ${PREFILL_KV_PORT},
  "decode_kv_port": ${DECODE_KV_PORT},
  "gpu_memory_utilization_prefill": ${GPU_MEMORY_UTIL_PREFILL},
  "gpu_memory_utilization_decode": ${GPU_MEMORY_UTIL_DECODE},
  "max_model_len": ${MAX_MODEL_LEN},
  "max_num_seqs": ${MAX_NUM_SEQS},
  "max_num_batched_tokens": ${MAX_NUM_BATCHED_TOKENS},
  "lserve_unified_kv_fetch_mode": "${LSERVE_UNIFIED_KV_FETCH_MODE}",
  "lserve_tma_fetch_worker_mode": "${LSERVE_TMA_FETCH_WORKER_MODE:-unset}",
  "lserve_tma_fetch_num_sms": "${LSERVE_TMA_FETCH_NUM_SMS}",
  "lserve_unified_kv_warm_policy": "${LSERVE_UNIFIED_KV_WARM_POLICY}",
  "lserve_unified_kv_warm_page_budget": "${LSERVE_UNIFIED_KV_WARM_PAGE_BUDGET}",
  "lserve_unified_kv_eviction_policy": "${LSERVE_UNIFIED_KV_EVICTION_POLICY}",
  "lserve_unified_kv_pk_launch_after_prefill": "${LSERVE_UNIFIED_KV_PK_LAUNCH_AFTER_PREFILL}",
  "lserve_torch_compile_sm_carveout": "${LSERVE_TORCH_COMPILE_SM_CARVEOUT}",
  "lserve_torch_compile_gemm_mode": "${LSERVE_TORCH_COMPILE_GEMM_MODE}",
  "vllm_disable_compile_cache": "${VLLM_DISABLE_COMPILE_CACHE}"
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

SCHEDULER_ARGS=(--no-async-scheduling)

# KV transfer staging buffer sizes. Defaults match the longbench script
# (1e9 prefill / 8e9 decode), which is tuned for single-request-in-flight. At
# high concurrency with large contexts, the prefill buffer should be raised so
# the producer does not skip/evict in-flight tensors; see
# p2p_nccl_engine.py send_store / buffer_size_threshold logic.
PREFILL_KV_BUFFER_SIZE=${PREFILL_KV_BUFFER_SIZE:-1e9}
DECODE_KV_BUFFER_SIZE=${DECODE_KV_BUFFER_SIZE:-8e9}

PREFILL_KV_CONFIG=$(cat <<EOF
{"kv_connector":"P2pNcclConnector","engine_id":"${LSERVE_KV_ENGINE_ID}","kv_role":"kv_producer","kv_rank":0,"kv_parallel_size":2,"kv_buffer_size":"${PREFILL_KV_BUFFER_SIZE}","kv_port":"${PREFILL_KV_PORT}","kv_connector_extra_config":{"proxy_ip":"${VLLM_HOST_IP}","proxy_port":"30001","http_ip":"${VLLM_HOST_IP}","http_port":"${PREFILL_HTTP_PORT}","send_type":"PUT_ASYNC","nccl_num_channels":"16"}}
EOF
)

DECODE_KV_CONFIG=$(cat <<EOF
{"kv_connector":"P2pNcclConnector","engine_id":"${LSERVE_KV_ENGINE_ID}","kv_role":"kv_consumer","kv_rank":1,"kv_parallel_size":2,"kv_buffer_size":"${DECODE_KV_BUFFER_SIZE}","kv_port":"${DECODE_KV_PORT}","kv_connector_extra_config":{"proxy_ip":"${VLLM_HOST_IP}","proxy_port":"30001","http_ip":"${VLLM_HOST_IP}","http_port":"${DECODE_HTTP_PORT}","send_type":"PUT_ASYNC","nccl_num_channels":"16"}}
EOF
)

# PD proxy does not expose /start_profile or /stop_profile; hit each vLLM HTTP
# port directly.
prefill_start_profile() {
    local code
    code=$(
        curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' \
            --max-time "${VLLM_PROFILE_START_TIMEOUT}" \
            -X POST "http://127.0.0.1:${PREFILL_HTTP_PORT}/start_profile"
    )
    printf '[prefill] POST /start_profile -> HTTP %s\n' "${code}"
    if [[ "${code}" != "200" ]]; then
        printf '[prefill] ERROR: start_profile expected HTTP 200\n' >&2
        return 1
    fi
}

prefill_stop_profile() {
    local code
    code=$(
        curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' \
            --max-time "${VLLM_PROFILE_STOP_TIMEOUT}" \
            -X POST "http://127.0.0.1:${PREFILL_HTTP_PORT}/stop_profile"
    )
    printf '[prefill] POST /stop_profile -> HTTP %s\n' "${code}"
    if [[ "${code}" != "200" ]]; then
        printf '[prefill] ERROR: stop_profile expected HTTP 200\n' >&2
        return 1
    fi
}

decode_start_profile() {
    local code
    code=$(
        curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' \
            --max-time "${VLLM_PROFILE_START_TIMEOUT}" \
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

# Start prefill, decode, and proxy services for one phase (baseline or unified).
# Servers are kept up across all sweep grid points in the phase; collectors are
# started/stopped per grid point by the caller.
launch_pd_services() {
    local phase="$1"
    local unified="$2"
    local phase_dir="$3"
    local -a prefill_profiler_args=()
    local -a decode_profiler_args=()
    local -a prefill_ncu_cmd=()
    local -a prefill_nsys_cmd=()
    local -a decode_nsys_cmd=()
    mkdir -p "${phase_dir}"

    if [ "${PROFILE_PREFILL}" = "1" ]; then
        prefill_profiler_args=(--profiler-config "${prefill_profiler_config}")
    fi
    if [ "${PROFILE_DECODE}" = "1" ]; then
        decode_profiler_args=(--profiler-config "${decode_profiler_config}")
    fi
    if nsys_profiler_enabled_for_phase "${phase}" prefill && \
       [ "${PROFILE_PREFILL}" != "1" ]; then
        prefill_profiler_args=(--profiler-config '{"profiler":"cuda"}')
    fi
    if nsys_profiler_enabled_for_phase "${phase}" decode && \
       [ "${PROFILE_DECODE}" != "1" ]; then
        decode_profiler_args=(--profiler-config '{"profiler":"cuda"}')
    fi

    if [ "${unified}" = "1" ]; then
        export LSERVE_UNIFIED_KV=1
        export LSERVE_UNIFIED_KV_DECODE_RESIDENCY=1
    else
        export LSERVE_UNIFIED_KV=0
        export LSERVE_UNIFIED_KV_DECODE_RESIDENCY=0
    fi
    # Per-phase score-topk sidecar log so baseline/unified do not overwrite.
    export LSERVE_UNIFIED_KV_SCORE_TOPK_FILE="${phase_dir}/lserve_unified_kv_score_topk_pages.jsonl"
    rm -f "${LSERVE_UNIFIED_KV_SCORE_TOPK_FILE}"

    printf "\n============================================================\n"
    printf "Phase: %s unified=%s\n" "${phase}" "${unified}"
    printf "============================================================\n"
    printf "which vllm: %s\n" "$(command -v vllm || echo '<not found>')"
    printf "LServe KV engine_id: %s\n" "${LSERVE_KV_ENGINE_ID}"
    printf "LServe Unified KV fetch mode: %s, worker mode: %s\n" \
        "${LSERVE_UNIFIED_KV_FETCH_MODE}" "${LSERVE_TMA_FETCH_WORKER_MODE:-unset}"
    printf "TMA fetch SMs: %s, compile carveout: %s, gemm mode: %s\n" \
        "${LSERVE_TMA_FETCH_NUM_SMS}" "${LSERVE_TORCH_COMPILE_SM_CARVEOUT}" "${LSERVE_TORCH_COMPILE_GEMM_MODE}"
    printf "Unified KV: %s, residency: %s, warm policy: %s, eviction: %s\n" \
        "${LSERVE_UNIFIED_KV}" "${LSERVE_UNIFIED_KV_DECODE_RESIDENCY}" \
        "${LSERVE_UNIFIED_KV_WARM_POLICY}" "${LSERVE_UNIFIED_KV_EVICTION_POLICY}"

    if ncu_prefill_enabled_for_phase "${phase}"; then
        if ! command -v ncu >/dev/null 2>&1; then
            echo "ERROR: ENABLE_NCU_PREFILL is set but 'ncu' is not on PATH." >&2
            return 1
        fi
        build_ncu_prefill_cmd "${phase_dir}" prefill_ncu_cmd
        printf '%q ' "${prefill_ncu_cmd[@]}" > "${phase_dir}/prefill_ncu_cmd.txt"
        printf "NCU prefill: enabled for phase=%s\n" "${phase}"
        printf "  output: %s\n" "${phase_dir}/prefill_ncu.ncu-rep"
    fi
    if nsys_profiler_enabled_for_phase "${phase}" prefill; then
        if ! command -v nsys >/dev/null 2>&1; then
            echo "ERROR: ENABLE_NSYS_PROFILER is set but 'nsys' is not on PATH." >&2
            return 1
        fi
        build_nsys_profiler_cmd prefill "${phase_dir}" prefill_nsys_cmd
        printf "NSYS profiler: prefill enabled for phase=%s\n" "${phase}"
        printf "  prefill output: %s\n" "${phase_dir}/prefill_nsys_${RUN_ID}.nsys-rep"
    fi
    if nsys_profiler_enabled_for_phase "${phase}" decode; then
        build_nsys_profiler_cmd decode  "${phase_dir}" decode_nsys_cmd
        printf "NSYS profiler: decode  enabled for phase=%s\n" "${phase}"
        printf "  decode  output: %s\n" "${phase_dir}/decode_nsys_${RUN_ID}.nsys-rep"
    fi

    ensure_port_free "${PREFILL_HTTP_PORT}" "Prefill HTTP" || return 1
    ensure_port_free "${DECODE_HTTP_PORT}"  "Decode HTTP"  || return 1
    ensure_port_free "${PROXY_PORT}"        "Proxy HTTP"   || return 1
    ensure_port_free "${PREFILL_KV_PORT}"   "Prefill KV"   || return 1
    ensure_port_free "${DECODE_KV_PORT}"    "Decode KV"    || return 1

    local prefill_log="${phase_dir}/prefill.log"
    local decode_log="${phase_dir}/decode.log"
    local proxy_log="${phase_dir}/proxy.log"

    local prefill_eager_cuda_profiler=0
    if nsys_profiler_enabled_for_phase "${phase}" prefill && \
       [ "${PROFILE_PREFILL}" != "1" ]; then
        prefill_eager_cuda_profiler=1
    fi

    printf "Starting prefill server...\n"
    LSERVE_EAGER_START_TORCH_PROFILER="${PROFILE_PREFILL}" \
    LSERVE_EAGER_START_CUDA_PROFILER="${prefill_eager_cuda_profiler}" \
    CUDA_VISIBLE_DEVICES=0 "${prefill_ncu_cmd[@]}" "${prefill_nsys_cmd[@]}" vllm serve "${MODEL_ID}" \
        --host 0.0.0.0 \
        --port "${PREFILL_HTTP_PORT}" \
        --tensor-parallel-size 1 \
        --attention-backend "${ATTN_BACKEND}" \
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
        "${prefill_profiler_args[@]}" \
        "${LSERVE_ARGS[@]}" \
        > "${prefill_log}" 2>&1 &
    local prefill_pid=$!
    PIDS+=("${prefill_pid}")
    if ncu_prefill_enabled_for_phase "${phase}"; then
        NCU_PIDS+=("${prefill_pid}")
    fi

    printf "Starting decode server...\n"
    CUDA_VISIBLE_DEVICES=1 "${decode_nsys_cmd[@]}" vllm serve "${MODEL_ID}" \
        --host 0.0.0.0 \
        --port "${DECODE_HTTP_PORT}" \
        --tensor-parallel-size 1 \
        --attention-backend "${ATTN_BACKEND}" \
        --max-model-len "${MAX_MODEL_LEN}" \
        --max-num-seqs "${MAX_NUM_SEQS}" \
        --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
        "${SCHEDULER_ARGS[@]}" \
        --gpu-memory-utilization "${GPU_MEMORY_UTIL_DECODE}" \
        --trust-remote-code \
        --seed 42 \
        --enable-log-requests \
        --no-enable-prefix-caching \
        "${decode_profiler_args[@]}" \
        --kv-transfer-config "${DECODE_KV_CONFIG}" \
        "${LSERVE_ARGS[@]}" \
        > "${decode_log}" 2>&1 &
    local decode_pid=$!
    PIDS+=("${decode_pid}")

    local _models_ready_re='"object"[[:space:]]*:[[:space:]]*"model"'
    wait_for_http_endpoint "http://127.0.0.1:${PREFILL_HTTP_PORT}/v1/models" "${VLLM_SERVER_STARTUP_TIMEOUT}" \
        "${_models_ready_re}" "${prefill_pid}" -- "${prefill_log}" || return 1
    wait_for_http_endpoint "http://127.0.0.1:${DECODE_HTTP_PORT}/v1/models" "${VLLM_SERVER_STARTUP_TIMEOUT}" \
        "${_models_ready_re}" "${decode_pid}" -- "${decode_log}" || return 1

    # Start torch/cuda profiler before proxy warmup so the first request is
    # captured. Profiling is wrapped around the whole sweep for this phase;
    # nsys capture-range profiling is started here and stopped in stop_servers.
    if [ "${PROFILE_PREFILL}" = "1" ]; then
        prefill_start_profile || true
    fi
    if [ "${PROFILE_DECODE}" = "1" ]; then
        decode_start_profile || true
    fi

    printf "Starting proxy...\n"
    python "${PROXY_SCRIPT}" \
        --port "${PROXY_PORT}" \
        --prefill-url "http://127.0.0.1:${PREFILL_HTTP_PORT}" \
        --decode-url "http://127.0.0.1:${DECODE_HTTP_PORT}" \
        --kv-host "${VLLM_HOST_IP}" \
        --prefill-kv-port "${PREFILL_KV_PORT}" \
        --decode-kv-port "${DECODE_KV_PORT}" \
        --timeout "${PROXY_TIMEOUT}" \
        > "${proxy_log}" 2>&1 &
    local proxy_pid=$!
    PIDS+=("${proxy_pid}")

    wait_for_proxy_ready "${PROXY_PORT}" "${proxy_pid}" "${proxy_log}" || return 1

    if nsys_profiler_enabled_for_phase "${phase}" prefill && \
       [ "${PROFILE_PREFILL}" != "1" ]; then
        prefill_start_profile || true
    fi
    if nsys_profiler_enabled_for_phase "${phase}" decode && \
       [ "${PROFILE_DECODE}" != "1" ]; then
        decode_start_profile || true
    fi
}

# Start per-GPU utilization and memory metric collection into run_dir.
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

# Run one `vllm bench serve` phase against the disaggregated proxy endpoint.
# Profiling is driven by decode_start_profile/decode_stop_profile (not --profile),
# because vllm bench would otherwise call those routes on the proxy and get 404.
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

printf "Run id: %s\n" "${RUN_ID}"
printf "Result root: %s\n" "${RESULT_ROOT}"
printf "Model: %s\n" "${MODEL_ID}"
printf "Attention backend: %s\n" "${ATTN_BACKEND}"
printf "Sparse decode mode: %s\n" "${SPARSE_DECODE_MODE}"
printf "Static sparsity: %s\n" "${STATIC_SPARSITY}"
printf "LSERVE KV dtype: %s\n" "${LSERVE_KV_DTYPE}"
printf "Dataset: %s (%sx repeat), prefix_len=%s\n" \
    "${DATASET_PATH}" "${SONNET_REPEAT_FACTOR}" "${PREFIX_LEN}"
printf "Input lengths: %s\n" "${INPUT_LENS}"
printf "Output lengths: %s\n" "${OUTPUT_LENS}"
printf "Request rates: %s\n" "${REQUEST_RATES}"
printf "Warmup seconds: %s, measurement seconds: %s\n" \
    "${WARMUP_SECONDS}" "${MEASUREMENT_SECONDS}"
printf "Prefill HTTP: %s, Decode HTTP: %s, Proxy: %s\n" \
    "${PREFILL_HTTP_PORT}" "${DECODE_HTTP_PORT}" "${PROXY_PORT}"
printf "Prefill KV: %s, Decode KV: %s\n" \
    "${PREFILL_KV_PORT}" "${DECODE_KV_PORT}"
printf "Run baseline: %s\n" "${RUN_BASELINE}"
printf "VLLM_HOST_IP: %s\n" "${VLLM_HOST_IP}"
printf "no_proxy: %s\n" "${no_proxy}"
printf "http_proxy=%s https_proxy=%s\n" "${http_proxy:-<unset>}" "${https_proxy:-<unset>}"
_profile_status="off"
if [ "${PROFILE_PREFILL}" = "1" ] || [ "${PROFILE_DECODE}" = "1" ]; then
    _profile_parts=()
    if [ "${PROFILE_PREFILL}" = "1" ]; then
        _profile_parts+=("prefill")
    fi
    if [ "${PROFILE_DECODE}" = "1" ]; then
        _profile_parts+=("decode")
    fi
    _profile_status="${_profile_parts[*]}"
fi
printf "Enable profile: %s (ENABLE_PROFILE=1 / ENABLE_PROFILE_prefill=1 / ENABLE_PROFILE_decode=1)\n" \
    "${_profile_status}"
printf "Enable NCU prefill: %s phase=%s\n" "${ENABLE_NCU_PREFILL}" "${NCU_PREFILL_PHASE}"
printf "Enable NSYS profiler: %s phase=%s role=%s trace=%s\n" \
    "${ENABLE_NSYS_PROFILER}" "${NSYS_PROFILER_PHASE}" "${NSYS_PROFILER_ROLE}" "${NSYS_PROFILER_TRACE}"

if ! command -v vllm >/dev/null 2>&1; then
    echo "ERROR: 'vllm' command not found on PATH. Activate the correct venv before running this script." >&2
    echo "Current PATH=${PATH}" >&2
    exit 127
fi

# Outer loop: baseline (optional) then unified. Each phase starts its own
# P/D pair + proxy, sweeps the full input_len x output_len x request_rate grid
# reusing those servers, then stops them before the next phase.
PHASES=()
if [ "${RUN_BASELINE}" = "1" ]; then
    PHASES+=("baseline:0")
fi
PHASES+=("unified:1")

trial_id=0
for _phase_spec in "${PHASES[@]}"; do
    _phase="${_phase_spec%%:*}"
    _unified="${_phase_spec##*:}"
    _phase_dir="${RESULT_ROOT}/${_phase}"
    mkdir -p "${_phase_dir}"

    if ! launch_pd_services "${_phase}" "${_unified}" "${_phase_dir}"; then
        echo "ERROR: launch_pd_services failed for phase=${_phase}" >&2
        stop_servers
        exit 1
    fi

    for input_len in ${INPUT_LENS}; do
        for output_len in ${OUTPUT_LENS}; do
            for request_rate in ${REQUEST_RATES}; do
                rate_token=${request_rate//./p}
                run_id="phase_${_phase}_in${input_len}_out${output_len}_qps${rate_token}_trial${trial_id}"
                run_dir="${_phase_dir}/${run_id}"
                mkdir -p "${run_dir}"

                warmup_num_prompts=$(calc_num_prompts "${request_rate}" "${WARMUP_SECONDS}")
                measurement_num_prompts=$(calc_num_prompts "${request_rate}" "${MEASUREMENT_SECONDS}")

                write_run_config \
                    "${run_dir}/config.json" \
                    "${_phase}" "${_unified}" "${trial_id}" \
                    "${input_len}" "${output_len}" "${request_rate}" \
                    "${warmup_num_prompts}" "${measurement_num_prompts}"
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
                run_benchmark_phase \
                    "${input_len}" "${output_len}" "${request_rate}" \
                    "${measurement_num_prompts}" "${run_dir}" "serving_result.json"
                stop_collectors

                trial_id=$((trial_id + 1))
                sleep 5
            done
        done
    done

    # Stop torch/cuda/nsys profiling and tear down this phase's servers before
    # starting the next phase (or finishing).
    if [ "${PROFILE_DECODE}" = "1" ]; then
        decode_stop_profile || true
    fi
    if [ "${PROFILE_PREFILL}" = "1" ]; then
        prefill_stop_profile || true
    fi
    if nsys_profiler_enabled_for_phase "${_phase}" decode && \
       [ "${PROFILE_DECODE}" != "1" ]; then
        decode_stop_profile || true
    fi
    if nsys_profiler_enabled_for_phase "${_phase}" prefill && \
       [ "${PROFILE_PREFILL}" != "1" ]; then
        prefill_stop_profile || true
    fi
    stop_servers
    sleep 5
done

python "${SUMMARIZER}" --results-root "${RESULT_ROOT}"
python "${PLOTTER}" --results-root "${RESULT_ROOT}"

printf "\n============================================================\n"
printf "LServe PD resource benchmark complete. Results saved under %s\n" "${RESULT_ROOT}"
printf "============================================================\n"
