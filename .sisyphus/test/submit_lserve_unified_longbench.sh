#!/usr/bin/env bash

printf "\n============================================================\n"
printf "LServe Unified KV remote-stats minimal validation\n"
printf "============================================================\n"
# 自我标识：把当前正在执行的脚本路径、mtime、md5 打印出来，
# 方便区分 sbatch 快照、不同副本或缓存版本，避免改完脚本却跑了旧版的迷惑。
_THIS_SCRIPT="${BASH_SOURCE[0]:-$0}"
printf "[script] path=%s\n" "${_THIS_SCRIPT}"
printf "[script] mtime=%s\n" "$(stat -c '%y' "${_THIS_SCRIPT}" 2>/dev/null || echo unknown)"
printf "[script] md5=%s\n"   "$(md5sum "${_THIS_SCRIPT}" 2>/dev/null | awk '{print $1}')"
printf "[script] host=%s pid=%s\n" "$(hostname)" "$$"



VLLM_ROOT=/dockerdata/vllm-unified-memory-pool
PROXY_SCRIPT="${VLLM_ROOT}/benchmarks/disagg_benchmarks/disagg_prefill_proxy_server.py"
VERIFY_SCRIPT="${VLLM_ROOT}/.sisyphus/test/verify_lserve_unified_kv_remote_stats.py"
LONGBENCH_PRED_SCRIPT="${VLLM_ROOT}/.sisyphus/test/longbench/pred_longbench_vllm_disagg.py"
LONGBENCH_CONFIG_DIR="${VLLM_ROOT}/.sisyphus/test/longbench/config"
export PYTHONPATH="${VLLM_ROOT}:${VLLM_ROOT}/Lserve/omniserve:${VLLM_ROOT}/lserve-kernels:${PYTHONPATH:-}"
cd "${VLLM_ROOT}"

MODEL_ID=${MODEL_ID:-gradientai/Llama-3-8B-Instruct-Gradient-1048k}
BASE_MODEL=${BASE_MODEL:-Llama-3-8B-Instruct-Gradient-1048k}
FULL_ATTENTION_HEADS_FILE=${FULL_ATTENTION_HEADS_FILE:-${VLLM_ROOT}/Lserve/omniserve/attn_patterns/Llama-3-8B-Instruct-Gradient-1048k/full_attention_heads.tsv}
DATA_DIR=${DATA_DIR:-/dockerdata/.cache/huggingface/datasets/downloads/extracted/43b5247cb67c11d14221be6ecde565177a7bcdc796534584a0254ccfbf9ee3ee/data}

LONGBENCH_MIN_PROMPT_TOKENS=${LONGBENCH_MIN_PROMPT_TOKENS:-2048}
LONGBENCH_DATA_FRACTION=${LONGBENCH_DATA_FRACTION:-1}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-1}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-131072}
SPARSE_DECODE_MODE=${SPARSE_DECODE_MODE:-sparse}
STATIC_SPARSITY=${STATIC_SPARSITY:-0.5}
DYNAMIC_SPARSE_TOKEN_BUDGET=${DYNAMIC_SPARSE_TOKEN_BUDGET:-4096}
LSERVE_KV_DTYPE=${LSERVE_KV_DTYPE:-int8}
GPU_MEMORY_UTIL_PREFILL=${GPU_MEMORY_UTIL_PREFILL:-0.45}
GPU_MEMORY_UTIL_DECODE=${GPU_MEMORY_UTIL_DECODE:-0.45}
RUN_BASELINE=${RUN_BASELINE:-1}
SYNC_REQUESTS=${SYNC_REQUESTS:-1}
CLIENT_CONCURRENCY=${CLIENT_CONCURRENCY:-1}
LONGBENCH_TASK=${LONGBENCH_TASK:-2wikimqa}
# 1 = enable torch profiler on decode server; 0 = off.
ENABLE_PROFILE=${ENABLE_PROFILE:-0}


RUN_EVAL=${RUN_EVAL:-1}
PROXY_TIMEOUT=${PROXY_TIMEOUT:-7200}

PREFILL_HTTP_PORT=${PREFILL_HTTP_PORT:-8110}
DECODE_HTTP_PORT=${DECODE_HTTP_PORT:-8210}
PROXY_PORT=${PROXY_PORT:-8010}
PREFILL_KV_PORT=${PREFILL_KV_PORT:-14679}
DECODE_KV_PORT=${DECODE_KV_PORT:-14680}
export VLLM_HOST_IP=${VLLM_HOST_IP:-$(hostname -I | awk '{print $1}')}
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1

# 这台机器的 shell 环境里设置了 http_proxy / https_proxy（指向 Squid），
# 否则 curl http://127.0.0.1:8110/... 会被 Squid 转发并回 503，wait 循环
# 永远等不到 vLLM 自己的 200。把本机地址加入 no_proxy 列表，确保所有
# curl/python 客户端访问 prefill/decode/proxy 端口时直连本机。
export no_proxy="127.0.0.1,localhost,${VLLM_HOST_IP},${no_proxy:-}"
export NO_PROXY="${no_proxy}"
# Large torch traces can take a long time to flush on stop_profile.
export VLLM_RPC_TIMEOUT=${VLLM_RPC_TIMEOUT:-1800000}
VLLM_PROFILE_STOP_TIMEOUT=${VLLM_PROFILE_STOP_TIMEOUT:-1800}

RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
OUTPUT_DIR=${OUTPUT_DIR:-/root/mount_data/vllm-unified-memory-pool/.sisyphus/test/unified_kv_remote_stats}
OUT_DIR="${OUTPUT_DIR}/${RUN_ID}"
mkdir -p "${OUT_DIR}"

export LSERVE_PK_FIRE_AND_WAIT_RECORD_METRICS=${LSERVE_PK_FIRE_AND_WAIT_RECORD_METRICS:-0}
export LSERVE_PK_FIRE_AND_WAIT_METRICS_FILE=${LSERVE_PK_FIRE_AND_WAIT_METRICS_FILE:-${OUT_DIR}/lserve_pk_fire_and_wait_metrics.jsonl}
USER_LSERVE_UNIFIED_KV_MISS_RATE_FILE="${LSERVE_UNIFIED_KV_MISS_RATE_FILE:-}"
USER_LSERVE_UNIFIED_KV_FETCH_LATENCY_FILE="${LSERVE_UNIFIED_KV_FETCH_LATENCY_FILE:-}"
USER_LSERVE_UNIFIED_KV_SCORE_TOPK_FILE="${LSERVE_UNIFIED_KV_SCORE_TOPK_FILE:-}"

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
# 用法: wait_for_http_endpoint <url> [max_wait_sec] [match_pattern] [watch_pid ...] [-- log_file ...]
# - match_pattern 非空时，必须 GET 到 HTTP 200 且响应 body 命中该 ERE 正则才算就绪；
#   留空则要求 HTTP 200 但不校验 body 内容。
# - 任一被监视的 PID 中途退出，立刻 fail-fast 并 dump 对应日志末尾。
wait_for_http_endpoint() {
    # 在函数内禁用 errexit。否则 curl 在 vLLM 还在 warmup 期间连不上端口
    # 时返回 7，会让 set -e 静默杀死外层脚本，连诊断输出都来不及打印。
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
        # --noproxy '*' 强制不走 HTTP 代理，否则 Squid 会拦截 127.0.0.1 探活请求并回 503。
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
            if [ -z "${match_pattern}" ]; then
                _result=0
                break
            fi
            if grep -qE -- "${match_pattern}" "${tmp}" 2>/dev/null; then
                _result=0
                break
            fi
        fi

        # 任一后台进程已退出 -> 立刻报错，避免吃满 timeout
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

        # 每 ~30 秒在 stderr 打一行心跳，方便定位"卡在哪儿"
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

# 启动子服务前先确认端口未被别人占用，否则 wait_for_http_endpoint 极易
# 拿到旧进程/无关服务的响应，假装就绪。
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

# 等待 disagg proxy 端口能被 connect。proxy 自身只注册 POST /v1/completions，
# GET / 会返回 404 —— 因此就绪判据是"任意 HTTP 响应（非 000）+ PID 存活"，
# 用子 shell 套住 set +e，避免 curl 非 0 退出码触发外层 set -e 静默退出。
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

# PD proxy does not expose /start_profile or /stop_profile; hit the decode
# vLLM HTTP port directly.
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

# Start a P/D pair plus proxy, then run one LongBench task through the proxy.
run_phase() {
    local phase="$1"
    local unified="$2"
    local phase_dir="${OUT_DIR}/${phase}"
    local phase_suffix="unified_kv_${phase}"
    local -a decode_profiler_args=()
    mkdir -p "${phase_dir}"

    if [ "${ENABLE_PROFILE}" != "0" ]; then
        decode_profiler_args=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/dockerdata/vllm_profile"}')
    fi

    export LSERVE_UNIFIED_KV_RECORD_METRICS=${LSERVE_UNIFIED_KV_RECORD_METRICS:-0}
    local metrics_enabled
    metrics_enabled="$(printf '%s' "${LSERVE_UNIFIED_KV_RECORD_METRICS}" | tr '[:upper:]' '[:lower:]')"
    case "${metrics_enabled}" in
        1|true|yes|on)
            export LSERVE_UNIFIED_KV_MISS_RATE_FILE="${USER_LSERVE_UNIFIED_KV_MISS_RATE_FILE:-${phase_dir}/lserve_unified_kv_miss_rate.jsonl}"
            export LSERVE_UNIFIED_KV_FETCH_LATENCY_FILE="${USER_LSERVE_UNIFIED_KV_FETCH_LATENCY_FILE:-${phase_dir}/lserve_unified_kv_fetch_latency.jsonl}"
            ;;
        *)
            unset LSERVE_UNIFIED_KV_MISS_RATE_FILE
            unset LSERVE_UNIFIED_KV_FETCH_LATENCY_FILE
            ;;
    esac

    printf "\n============================================================\n"
    printf "Phase: %s unified=%s\n" "${phase}" "${unified}"
    printf "============================================================\n"
    printf "Unified KV metrics: %s\n" "${LSERVE_UNIFIED_KV_RECORD_METRICS}"
    if [ -n "${LSERVE_UNIFIED_KV_MISS_RATE_FILE:-}" ]; then
        printf "Unified KV miss-rate file: %s\n" "${LSERVE_UNIFIED_KV_MISS_RATE_FILE}"
        printf "Unified KV fetch-latency file: %s\n" "${LSERVE_UNIFIED_KV_FETCH_LATENCY_FILE}"
    fi

    export LSERVE_PD_DEBUG=${LSERVE_PD_DEBUG:-0}
    export LSERVE_PD_DEBUG_MAX_EVENTS=${LSERVE_PD_DEBUG_MAX_EVENTS:-10000}
    export LSERVE_PD_PROFILE=${LSERVE_PD_PROFILE:-1}
    export LSERVE_PD_PROFILE_SYNC=${LSERVE_PD_PROFILE_SYNC:-1}
    export LSERVE_PREFILL_PROFILE=${LSERVE_PREFILL_PROFILE:-1}
    export LSERVE_PREFILL_PROFILE_SYNC=${LSERVE_PREFILL_PROFILE_SYNC:-1}
    export LSERVE_API_PROFILE=${LSERVE_API_PROFILE:-1}
    export LSERVE_SCHEDULER_PROFILE=${LSERVE_SCHEDULER_PROFILE:-1}
    export LSERVE_UNIFIED_KV_DEBUG=${LSERVE_UNIFIED_KV_DEBUG:-0}
    export LSERVE_UNIFIED_KV_FETCH_MODE=${LSERVE_UNIFIED_KV_FETCH_MODE:-tma}
    export LSERVE_UNIFIED_KV_FETCH_RECV_TIMEOUT_SEC=${LSERVE_UNIFIED_KV_FETCH_RECV_TIMEOUT_SEC:-300}
    export LSERVE_UNIFIED_KV_SERVICE_POLL_MS=${LSERVE_UNIFIED_KV_SERVICE_POLL_MS:-1}
    export LSERVE_UNIFIED_KV_WARM_POLICY=${LSERVE_UNIFIED_KV_WARM_POLICY:-score_topk}
    export LSERVE_UNIFIED_KV_WARM_PAGE_BUDGET=${LSERVE_UNIFIED_KV_WARM_PAGE_BUDGET:-0}
    export LSERVE_UNIFIED_KV_SCORE_TOPK_FILE="${USER_LSERVE_UNIFIED_KV_SCORE_TOPK_FILE:-${phase_dir}/lserve_unified_kv_score_topk_pages.jsonl}"
    rm -f "${LSERVE_UNIFIED_KV_SCORE_TOPK_FILE}"

    if [ "${unified}" = "1" ]; then
        export LSERVE_UNIFIED_KV=1
        export LSERVE_UNIFIED_KV_DECODE_RESIDENCY=1
    else
        export LSERVE_UNIFIED_KV=0
        export LSERVE_UNIFIED_KV_DECODE_RESIDENCY=0
    fi

    printf "Starting prefill server...\n"
    # 启动前确认目标端口未被占用，避免 wait_for_http_endpoint 拿到
    # 旧进程/无关服务的响应被误判为"已就绪"。proxy 端口同时检查。
    printf "which vllm: $(which vllm)\n"
    ensure_port_free "${PREFILL_HTTP_PORT}" "Prefill HTTP" || return 1
    ensure_port_free "${DECODE_HTTP_PORT}"  "Decode HTTP"  || return 1
    ensure_port_free "${PROXY_PORT}"        "Proxy HTTP"   || return 1
    ensure_port_free "${PREFILL_KV_PORT}"   "Prefill KV"   || return 1
    ensure_port_free "${DECODE_KV_PORT}"    "Decode KV"    || return 1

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
    local prefill_pid=$!
    PIDS+=("${prefill_pid}")

    printf "Starting decode server...\n"
    # CUDA_VISIBLE_DEVICES=1 nsys profile \
    # --force-overwrite=true \
    # --trace=cuda,nvtx,osrt,cublas,cudnn \
    # --sample=none \
    # --cpuctxsw=none \
    # --delay 120 \
    # --duration 180 \
    # -o "${phase_dir}/decode_nsys" \
    # vllm serve "${MODEL_ID}" \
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
        "${decode_profiler_args[@]}" \
        --kv-transfer-config "${DECODE_KV_CONFIG}" \
        "${LSERVE_ARGS[@]}" \
        > "${phase_dir}/decode.log" 2>&1 &
    local decode_pid=$!
    PIDS+=("${decode_pid}")

    # vLLM 启动完成后 /v1/models 必然返回形如
    #   {"object":"list","data":[{"id":"...","object":"model",...}]}
    # 用 `"object"[[:space:]]*:[[:space:]]*"model"` 作判据即可稳定检测就绪。
    local _models_ready_re='"object"[[:space:]]*:[[:space:]]*"model"'
    wait_for_http_endpoint "http://127.0.0.1:${PREFILL_HTTP_PORT}/v1/models" 600 \
        "${_models_ready_re}" "${prefill_pid}" -- "${phase_dir}/prefill.log" || return 1
    wait_for_http_endpoint "http://127.0.0.1:${DECODE_HTTP_PORT}/v1/models" 600 \
        "${_models_ready_re}" "${decode_pid}" -- "${phase_dir}/decode.log" || return 1

    printf "Starting proxy...\n"
    python "${PROXY_SCRIPT}" \
        --port "${PROXY_PORT}" \
        --prefill-url "http://127.0.0.1:${PREFILL_HTTP_PORT}" \
        --decode-url "http://127.0.0.1:${DECODE_HTTP_PORT}" \
        --kv-host "${VLLM_HOST_IP}" \
        --prefill-kv-port "${PREFILL_KV_PORT}" \
        --decode-kv-port "${DECODE_KV_PORT}" \
        --timeout "${PROXY_TIMEOUT}" \
        > "${phase_dir}/proxy.log" 2>&1 &
    local proxy_pid=$!
    PIDS+=("${proxy_pid}")

    wait_for_proxy_ready "${PROXY_PORT}" "${proxy_pid}" "${phase_dir}/proxy.log" || return 1

    printf "Running LongBench task through disagg proxy...\n"
    PRED_EXTRA_ARGS=()
    if [ "${SYNC_REQUESTS}" = "1" ]; then
        PRED_EXTRA_ARGS+=(--sync-requests)
    fi

    if [ "${ENABLE_PROFILE}" != "0" ]; then
        decode_start_profile
    fi
    python "${LONGBENCH_PRED_SCRIPT}" \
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
    if [ "${ENABLE_PROFILE}" != "0" ]; then
        decode_stop_profile
    fi

    if [ "${RUN_EVAL}" = "1" ]; then
        python "${VLLM_ROOT}/.sisyphus/test/longbench/eval.py" \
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
printf "VLLM_HOST_IP: %s\n" "${VLLM_HOST_IP}"
printf "no_proxy: %s\n" "${no_proxy}"
printf "http_proxy=%s https_proxy=%s\n" "${http_proxy:-<unset>}" "${https_proxy:-<unset>}"
if [ "${ENABLE_PROFILE}" = "0" ]; then
    _profile_status=off
else
    _profile_status=on
fi
printf "Enable profile: %s; set ENABLE_PROFILE=1 to enable\n" "${_profile_status}"

# 提前确认 vllm 可执行命令存在；否则 vllm serve 会瞬间退出，
# 让等待循环进入"端口被占用者假阳性"或"傻等到 timeout"的迷惑路径。
if ! command -v vllm >/dev/null 2>&1; then
    echo "ERROR: 'vllm' command not found on PATH. Activate the correct venv before running this script." >&2
    echo "Current PATH=${PATH}" >&2
    exit 127
fi

case "${LONGBENCH_TASK}" in
    *+*)
        echo "This Unified KV validation script expects one LongBench task; got ${LONGBENCH_TASK}" >&2
        exit 1
        ;;
esac

if [ "${RUN_BASELINE}" = "1" ]; then
    run_phase baseline 0 || exit $?
fi
run_phase unified 1 || exit $?

printf "\n============================================================\n"
printf "Checking outputs and Unified KV logs\n"
printf "============================================================\n"

if [ "${RUN_BASELINE}" = "1" ]; then
    python "${VERIFY_SCRIPT}" \
        --compare-jsonl-left "${OUT_DIR}/baseline/pred/${BASE_MODEL}/${LONGBENCH_TASK}-unified_kv_baseline.jsonl" \
        --compare-jsonl-right "${OUT_DIR}/unified/pred/${BASE_MODEL}/${LONGBENCH_TASK}-unified_kv_unified.jsonl"
fi

python "${VERIFY_SCRIPT}" \
    --log "${OUT_DIR}/unified/prefill.log" \
    --log "${OUT_DIR}/unified/decode.log" \
    --require-pattern "kind=1" \
    --require-pattern "kind=0" \
    --require-pattern "phase3 fetch request" \
    --require-pattern "phase3 fetch response"

_metrics_enabled="$(printf '%s' "${LSERVE_UNIFIED_KV_RECORD_METRICS:-0}" | tr '[:upper:]' '[:lower:]')"
case "${_metrics_enabled}" in
    1|true|yes|on)
        _miss_file="${USER_LSERVE_UNIFIED_KV_MISS_RATE_FILE:-${OUT_DIR}/unified/lserve_unified_kv_miss_rate.jsonl}"
        _latency_file="${USER_LSERVE_UNIFIED_KV_FETCH_LATENCY_FILE:-${OUT_DIR}/unified/lserve_unified_kv_fetch_latency.jsonl}"
        if [ ! -s "${_miss_file}" ]; then
            echo "ERROR: Unified KV miss-rate metrics file is missing or empty: ${_miss_file}" >&2
            exit 1
        fi
        if [ ! -s "${_latency_file}" ]; then
            echo "ERROR: Unified KV fetch-latency metrics file is missing or empty: ${_latency_file}" >&2
            exit 1
        fi
        printf "Unified KV miss-rate metrics: %s\n" "${_miss_file}"
        printf "Unified KV fetch-latency metrics: %s\n" "${_latency_file}"
        ;;
esac

printf "\nUnified KV remote-stats validation finished. Outputs: %s\n" "${OUT_DIR}"
