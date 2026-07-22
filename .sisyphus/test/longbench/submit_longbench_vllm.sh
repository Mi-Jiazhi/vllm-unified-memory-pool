printf "============================================================\n"
printf "LongBench Accuracy Test — vLLM PD Disaggregation + LSERVE backend\n"
printf "============================================================\n"
# 自我标识：把当前正在执行的脚本路径、mtime、md5 打印出来，
# 方便区分 sbatch 快照、不同副本或缓存版本，避免改完脚本却跑了旧版的迷惑。
_THIS_SCRIPT="${BASH_SOURCE[0]:-$0}"
printf "[script] path=%s\n" "${_THIS_SCRIPT}"
printf "[script] mtime=%s\n" "$(stat -c '%y' "${_THIS_SCRIPT}" 2>/dev/null || echo unknown)"
printf "[script] md5=%s\n"   "$(md5sum "${_THIS_SCRIPT}" 2>/dev/null | awk '{print $1}')"
printf "[script] host=%s pid=%s\n" "$(hostname)" "$$"
set -e
# 固定仓库与日志目录：无论从何处执行本脚本，服务日志与产物都落在此路径下。
VLLM_ROOT=/root/mount_data/vllm-unified-memory-pool
SCRIPT_DIR="${VLLM_ROOT}/.sisyphus/test/longbench"
LOG_DIR="${SCRIPT_DIR}"
PREFILL_LOG="${LOG_DIR}/prefill.log"
DECODE_LOG="${LOG_DIR}/decode.log"
PROXY_LOG="${LOG_DIR}/proxy.log"
PROXY_SCRIPT="${VLLM_ROOT}/benchmarks/disagg_benchmarks/disagg_prefill_proxy_server.py"
export PYTHONPATH="${VLLM_ROOT}:${VLLM_ROOT}/lserve-kernels:${PYTHONPATH:-}"
mkdir -p "${LOG_DIR}"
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
REPEAT_FIRST_INPUT=${REPEAT_FIRST_INPUT:-0}
if [ "${SYNC_REQUESTS}" = "1" ]; then
    REQUEST_MODE_SUFFIX="sync"
else
    REQUEST_MODE_SUFFIX="async_c${CLIENT_CONCURRENCY}"
fi
if [ "${REPEAT_FIRST_INPUT}" = "1" ]; then
    REQUEST_INPUT_SUFFIX="_repeat_first"
else
    REQUEST_INPUT_SUFFIX=""
fi
if [ "${ATTN_BACKEND}" = "FLASH_ATTN" ]; then
    SUFFIX="flash_attn_pd_p2pnccl_${REQUEST_MODE_SUFFIX}${REQUEST_INPUT_SUFFIX}"
else
    SUFFIX="lserve_pd_p2pnccl_sparse${STATIC_SPARSITY}_${SPARSE_DECODE_MODE}_${LSERVE_KV_DTYPE}_${REQUEST_MODE_SUFFIX}${REQUEST_INPUT_SUFFIX}"
fi
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
DATA_DIR=${DATA_DIR:-/dockerdata/.cache/huggingface/datasets/downloads/extracted/43b5247cb67c11d14221be6ecde565177a7bcdc796534584a0254ccfbf9ee3ee/data}

# export CUDA_LAUNCH_BLOCKING=1
export VLLM_HOST_IP=${VLLM_HOST_IP:-$(hostname -I | awk '{print $1}')}

# 这台机器的 shell 环境里设置了 http_proxy / https_proxy（指向 Squid），
# 否则 curl http://127.0.0.1:8100/... 会被 Squid 转发并回 503，wait 循环
# 永远等不到 vLLM 自己的 200。把本机地址加入 no_proxy 列表，确保所有
# curl/python 客户端访问 prefill/decode/proxy 端口时直连本机。
export no_proxy="127.0.0.1,localhost,${VLLM_HOST_IP},${no_proxy:-}"
export NO_PROXY="${no_proxy}"

# P/D connector matches tensors by request_id; disable per-engine random suffixes
# so the producer and consumer derive the same tensor ids from X-Request-Id.
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
# Large torch traces can take a long time to flush on stop_profile.
export VLLM_RPC_TIMEOUT=${VLLM_RPC_TIMEOUT:-1800000}
VLLM_PROFILE_STOP_TIMEOUT=${VLLM_PROFILE_STOP_TIMEOUT:-1800}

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
# 1 = enable torch profiler on the decode vLLM server; 0 = off.
ENABLE_PROFILE=${ENABLE_PROFILE:-0}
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
# 用法: wait_for_http_endpoint <url> [max_wait_sec] [match_pattern] [watch_pid ...] [-- log_file ...]
# - match_pattern 非空时，必须 GET 到 HTTP 200 且响应 body 命中该 ERE 正则才算就绪；
#   留空则要求 HTTP 200 但不校验 body 内容（适用于没有内容契约的端点）。
# - 任一被监视的 PID 中途退出，立刻 fail-fast 并 dump 对应日志末尾，
#   避免 vllm serve 已经挂掉但端口被占用者假装成功的情况。
wait_for_http_endpoint() {
    # 在函数内禁用 errexit。否则 curl 在 vLLM 还在 warmup 期间连不上端口
    # 时返回 7，会让 set -e 静默杀死外层脚本，连诊断输出都来不及打印。
    # 这正是这次"卡住没报错"现象的根因。
    local _restore_e=0
    if [[ $- == *e* ]]; then
        _restore_e=1
        set +e
    fi

    # 显式按索引取参，避免 `shift N` 在参数不足时的不可预测行为；
    # 同时让 match_pattern 自带斜杠的字符串也能稳妥传递。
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

# PD proxy does not expose /start_profile or /stop_profile; hit the decode vLLM HTTP port directly.
decode_start_profile() {
    local code
    code=$(
        curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' \
            -X POST "http://127.0.0.1:${DECODE_HTTP_PORT}/start_profile"
    ) || code="000"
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
    ) || code="000"
    printf '[decode] POST /stop_profile -> HTTP %s\n' "${code}"
    if [[ "${code}" != "200" ]]; then
        printf '[decode] ERROR: stop_profile expected HTTP 200\n' >&2
        return 1
    fi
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
printf "Enable profile: %s (set ENABLE_PROFILE=1 to enable)\n" \
    "$([ "${ENABLE_PROFILE}" = "0" ] && echo off || echo on)"
printf "Sync requests: %s\n" "${SYNC_REQUESTS}"
printf "Client concurrency: %s\n" "${CLIENT_CONCURRENCY}"
printf "Repeat first input: %s\n" "${REPEAT_FIRST_INPUT}"
printf "Suffix: %s\n\n" "${SUFFIX}"
printf "VLLM_HOST_IP: %s\n" "${VLLM_HOST_IP}"
printf "no_proxy: %s\n" "${no_proxy}"
printf "http_proxy=%s https_proxy=%s\n" "${http_proxy:-<unset>}" "${https_proxy:-<unset>}"
printf "Prefill port: %s, Decode port: %s, Proxy port: %s\n" \
    "${PREFILL_HTTP_PORT}" "${DECODE_HTTP_PORT}" "${PROXY_PORT}"
printf "Log dir: %s\n" "${LOG_DIR}"
printf "  prefill.log -> %s\n" "${PREFILL_LOG}"
printf "  decode.log  -> %s\n" "${DECODE_LOG}"
printf "  proxy.log   -> %s\n\n" "${PROXY_LOG}"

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

DECODE_PROFILER_ARGS=()
if [ "${ENABLE_PROFILE}" != "0" ]; then
    DECODE_PROFILER_ARGS=(--profiler-config '{"profiler": "torch", "torch_profiler_dir": "/dockerdata/vllm_profile"}')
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

# 提前确认 vllm 可执行命令存在；否则两个后台进程会瞬间退出，
# 让等待循环进入"端口被占用者假阳性"或"傻等到 timeout"的迷惑路径。
if ! command -v vllm >/dev/null 2>&1; then
    echo "ERROR: 'vllm' command not found on PATH. Activate the correct venv before running this script." >&2
    echo "Current PATH=${PATH}" >&2
    exit 127
fi

# 启动前确认目标端口未被占用。这次失败就是 :8100/:8200/:8000 被旧进程
# 占住，wait_for_http_endpoint 1 秒就 return 0，client 实际打到一个
# 既不是 vLLM 也不是本次 proxy 的对端。
ensure_port_free "${PREFILL_HTTP_PORT}" "Prefill HTTP" || exit 1
ensure_port_free "${DECODE_HTTP_PORT}"  "Decode HTTP"  || exit 1
ensure_port_free "${PROXY_PORT}"        "Proxy HTTP"   || exit 1
ensure_port_free "${PREFILL_KV_PORT}"   "Prefill KV"   || exit 1
ensure_port_free "${DECODE_KV_PORT}"    "Decode KV"    || exit 1

PREFILL_PID=""
DECODE_PID=""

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
    > "${PREFILL_LOG}" 2>&1 &
PREFILL_PID=$!
PIDS+=("${PREFILL_PID}")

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
    "${DECODE_PROFILER_ARGS[@]}" \
    --kv-transfer-config "${DECODE_KV_CONFIG}" \
    "${PREFIX_CACHE_ARGS[@]}" \
    "${LSERVE_ARGS[@]}" \
    > "${DECODE_LOG}" 2>&1 &
DECODE_PID=$!
PIDS+=("${DECODE_PID}")

# vLLM 启动完成后 /v1/models 必然返回形如
#   {"object":"list","data":[{"id":"...","object":"model",...}]}
# 用 `"object"[[:space:]]*:[[:space:]]*"model"` 作判据即可稳定检测就绪，
# 同时避开 MODEL_ID 含 `/` 之类的字符在 ERE 里造成误命中或漏命中的边界。
_MODELS_READY_RE='"object"[[:space:]]*:[[:space:]]*"model"'
wait_for_http_endpoint "http://127.0.0.1:${PREFILL_HTTP_PORT}/v1/models" 600 \
    "${_MODELS_READY_RE}" "${PREFILL_PID}" -- "${PREFILL_LOG}"
wait_for_http_endpoint "http://127.0.0.1:${DECODE_HTTP_PORT}/v1/models" 600 \
    "${_MODELS_READY_RE}" "${DECODE_PID}" -- "${DECODE_LOG}"

python "${PROXY_SCRIPT}" \
    --port "${PROXY_PORT}" \
    --prefill-url "http://127.0.0.1:${PREFILL_HTTP_PORT}" \
    --decode-url "http://127.0.0.1:${DECODE_HTTP_PORT}" \
    --kv-host "${VLLM_HOST_IP}" \
    --prefill-kv-port "${PREFILL_KV_PORT}" \
    --decode-kv-port "${DECODE_KV_PORT}" \
    > "${PROXY_LOG}" 2>&1 &
PROXY_PID=$!
PIDS+=("${PROXY_PID}")

# Proxy 自身只注册了 POST /v1/completions 路由，GET /v1/models 会 404；
# 因此这里只能用"任意 HTTP 响应（非 000）+ PID 存活"作为就绪判据。
# 留空 match_pattern，wait_for_http_endpoint 仅校验 HTTP 状态码 200。
# 但 proxy 在收到 GET 时会 404；为了仍能做就绪检查，这里直接探一个会被
# 路由匹配但参数错的 POST：proxy 应回 4xx/5xx，但 socket 层一定可达。
# 简单起见，先用 sleep + PID 检查替代严格 HTTP 校验。
sleep 2
if ! kill -0 "${PROXY_PID}" 2>/dev/null; then
    echo "ERROR: proxy pid=${PROXY_PID} exited right after launch." >&2
    echo "----- tail -n 80 ${PROXY_LOG} -----" >&2
    tail -n 80 "${PROXY_LOG}" >&2 || true
    exit 1
fi
# 进一步等 proxy 端口能被 connect。这里 match_pattern 留空也不行（proxy 会
# 对 GET / 返回 404 + body "...not found"），改为用 "/" 路径并接受 404 状态。
# 用子 shell 套住 set +e，避免 curl 非 0 退出码触发外层 set -e 静默退出。
_proxy_ready=0
(
    set +e
    for _ in $(seq 1 60); do
        _code="$(curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${PROXY_PORT}/" 2>/dev/null)"
        if [ -n "${_code}" ] && [ "${_code}" != "000" ]; then
            exit 0
        fi
        if ! kill -0 "${PROXY_PID}" 2>/dev/null; then
            echo "ERROR: proxy pid=${PROXY_PID} exited while waiting for socket." >&2
            echo "----- tail -n 80 ${PROXY_LOG} -----" >&2
            tail -n 80 "${PROXY_LOG}" >&2
            exit 2
        fi
        sleep 2
    done
    exit 1
)
_proxy_rc=$?
if [ "${_proxy_rc}" -ne 0 ]; then
    if [ "${_proxy_rc}" -eq 1 ]; then
        echo "ERROR: proxy did not start listening on :${PROXY_PORT} within 120s." >&2
        echo "----- tail -n 80 ${PROXY_LOG} -----" >&2
        tail -n 80 "${PROXY_LOG}" >&2 || true
    fi
    exit 1
fi

printf "\n============================================================\n"
printf "Running LongBench prediction through disagg proxy...\n"
printf "============================================================\n"

PRED_EXTRA_ARGS=()
if [ "${SYNC_REQUESTS}" = "1" ]; then
    PRED_EXTRA_ARGS+=(--sync-requests)
fi
if [ "${REPEAT_FIRST_INPUT}" = "1" ]; then
    PRED_EXTRA_ARGS+=(--repeat-first-input)
fi

if [ "${ENABLE_PROFILE}" != "0" ]; then
    decode_start_profile
fi
set +e
python pred_longbench_vllm_disagg.py \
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
_pred_rc=$?
set -e
if [ "${ENABLE_PROFILE}" != "0" ]; then
    decode_stop_profile
fi
if [ "${_pred_rc}" -ne 0 ]; then
    exit "${_pred_rc}"
fi

printf "\n============================================================\n"
printf "Running evaluation...\n"
printf "============================================================\n"

python eval.py --results_path "./pred/${BASE_MODEL}/" --file-suffix "${SUFFIX}"

printf "\n============================================================\n"
printf "Done! Results saved to ./pred/%s/result.json\n" "${BASE_MODEL}"
printf "============================================================\n"
