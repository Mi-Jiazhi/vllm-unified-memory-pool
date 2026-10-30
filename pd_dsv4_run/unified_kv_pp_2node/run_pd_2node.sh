#!/usr/bin/env bash
# One two-node P/D launch (PLAN_unified_kv_pp_2node.md §5.3), derived from
# unified_kv_pp_20261027/run_pd_pp.sh. Each engine runs PP2 x TP4 over two
# hosts: stage 0 of P (GPU 0-3) and D (GPU 4-7) on A, stage 1 on B (headless).
#   A (NODE_RANK=0, default): run_pd_2node.sh [driver args]
#     needs UKV_OUT (the case directory, same path on both hosts) plus the
#     run_pd_pp.sh env; exports the case env to B, starts its own halves,
#     starts B's over SSH, follows B's logs into prefill.log / decode.log,
#     then proxy, warmup and driver as on one host.
#   B: NODE_RANK=1 run_pd_2node.sh <out>          start the headless halves
#      NODE_RANK=1 run_pd_2node.sh --stop <out>   stop them
set -euo pipefail

REPO_ROOT=/dockerdata/vllm-unified-memory-pool
HERE="$REPO_ROOT/pd_dsv4_run/unified_kv_pp_2node"
NODE_RANK="${NODE_RANK:-0}"
source "$HERE/env_2node.sh"

# Stop B's headless halves: TERM each session leader (uv forwards it to the
# engine; a group-wide signal also hits the workers and peer-fetch children
# mid-operation, which faults their teardown), then KILL what is left after
# the worker shutdown grace period.
stop_b() {
  local out="$1" grace="${VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS:-90}" pg f left
  set +e
  for f in b_p.pgid b_d.pgid; do
    [[ -s "$out/$f" ]] || continue
    pg=$(cat "$out/$f")
    kill -TERM "$pg" 2>/dev/null
  done
  for _ in $(seq "$grace"); do
    left=0
    for f in b_p.pgid b_d.pgid; do
      [[ -s "$out/$f" ]] || continue
      pgrep -s "$(cat "$out/$f")" >/dev/null && left=1
    done
    (( left == 0 )) && break
    sleep 1
  done
  for f in b_p.pgid b_d.pgid; do
    [[ -s "$out/$f" ]] || continue
    pg=$(cat "$out/$f")
    if pgrep -s "$pg" >/dev/null; then
      echo "$(date -Is) B: session $pg still alive after ${grace}s, KILL:"
      ps -o pid,pgid,sid,etimes,args -s "$pg" | cut -c1-200
      pkill -KILL -s "$pg"
    fi
  done
  pkill -f "tail -n \+1 -F $out/" 2>/dev/null
  echo "$(date -Is) B: stopped"
}

if [[ "$NODE_RANK" != "0" ]]; then
  if [[ "${1:-}" == "--stop" ]]; then
    stop_b "${2:?out dir}"
    exit 0
  fi
  OUT="${1:?out dir}"
  # The case env exported by A; this host's network settings win below.
  source "$OUT/env_export.sh"
else
  OUT="${UKV_OUT:?set UKV_OUT to the case directory}"
fi
export "${NET_ENV[@]}"

CODE_ROOT="${UKV_TREE:-$REPO_ROOT}"
cd "$CODE_ROOT"
if [[ -n "${UKV_TREE:-}" ]]; then
  # The frozen tree and its extensions shadow the editable install.
  export PYTHONPATH="${UKV_HOOKS:+$UKV_HOOKS:}$UKV_TREE:${UKV_TREE}_ext"
else
  export PYTHONPATH="${UKV_HOOKS:+$UKV_HOOKS:}$REPO_ROOT"
fi

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="localhost,127.0.0.1,$A_IP,$B_IP"
export NO_PROXY="$no_proxy"

MODEL="${UNIFIED_KV_PD_MODEL:-/dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17}"
export UNIFIED_KV_PD_MODEL="$MODEL"
PY="${UNIFIED_KV_PD_PYTHON:-$REPO_ROOT/.venv/bin/python}"
PY_CMD=(uv run --offline --no-project --python "$PY" "$PY")
P_PORT="${UNIFIED_KV_PD_PREFILL_PORT:-8100}"
D_PORT="${UNIFIED_KV_PD_DECODE_PORT:-8200}"
PROXY_PORT="${UNIFIED_KV_PD_PROXY_PORT:-8192}"
UKV_ENABLE="${UKV_ENABLE:-1}"
P_PP="${UKV_P_PP:-2}"; P_TP="${UKV_P_TP:-4}"
D_PP="${UKV_D_PP:-2}"; D_TP="${UKV_D_TP:-4}"

export HF_HOME="${HF_HOME:-/dockerdata/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_DEEP_GEMM=0
export VLLM_MOE_USE_DEEP_GEMM=0
# UKV_DSV4_O_PROJ_FP8=1: wo_a runs in FP8 through DeepGEMM fp8_einsum. Only for
# a checkpoint whose wo_a is FP8 (Pro), and both roles need DeepGEMM linears
# (D has them; P with UKV_P_DEEP_GEMM=1).
export VLLM_DSV4_USE_DEEP_GEMM_O_PROJ="${UKV_DSV4_O_PROJ_FP8:-0}"
export VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS="${VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS:-90}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-all}"
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_SERVER_DEV_MODE=1
export UNIFIED_KV="$UKV_ENABLE"
if [[ "$UKV_ENABLE" == "1" ]]; then
  export UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16
  export UNIFIED_KV_WARM_POLICY=score_topk
  export UNIFIED_KV_WARM_PAGE_BUDGET="${UNIFIED_KV_WARM_PAGE_BUDGET:-0}"
  export UNIFIED_KV_RESIDENT_PAGE_RATIO="${UNIFIED_KV_RESIDENT_PAGE_RATIO:-0.4}"
  export UNIFIED_KV_REQUIRE_HANDOFF=1
  export UNIFIED_KV_CONSERVE_POOL="${UNIFIED_KV_CONSERVE_POOL:-1}"
  export UNIFIED_KV_PEER_FETCH="${UNIFIED_KV_PEER_FETCH:-1}"
else
  export UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0
fi

COMMON_ARGS=(
  --trust-remote-code
  --tokenizer-mode deepseek_v4
  --linear-backend triton
  --kv-cache-dtype fp8
  --enable-expert-parallel
  --distributed-executor-backend mp
  --no-enable-prefix-caching
  --max-model-len "${UNIFIED_KV_PD_MAX_MODEL_LEN:-16384}"
  --shutdown-timeout "${UNIFIED_KV_PD_SHUTDOWN_TIMEOUT:-120}"
  --dynamic-sparse-token-budget 0
)
case "${UKV_MODEL_KIND:-flash}" in
  flash)
    # This checkpoint's config.json carries no expert_dtype; the default "fp4"
    # misroutes FP8 experts to the mxfp4 triton kernel (SWIGLUOAI-only).
    COMMON_ARGS+=(--moe-backend triton --hf-overrides '{"expert_dtype":"fp8"}')
    ;;
  pro)
    # MXFP4 experts on SM90: the oracle's automatic choice is Marlin (Batched
    # Marlin under EP's batched activation format); "marlin" pins MARLIN only.
    if [[ -n "${UKV_PRO_MOE_BACKEND:-}" ]]; then
      COMMON_ARGS+=(--moe-backend "$UKV_PRO_MOE_BACKEND")
    fi
    ;;
  *) echo "unknown UKV_MODEL_KIND=${UKV_MODEL_KIND}" >&2; exit 2 ;;
esac
if [[ -n "${UKV_MAX_NUM_SEQS:-}" ]]; then
  COMMON_ARGS+=(--max-num-seqs "$UKV_MAX_NUM_SEQS")
fi

P_PREFIX_ARGS=()
P_PRODUCER_APC=0
if [[ "${UNIFIED_KV_PD_PREFILL_PREFIX_CACHING:-0}" == "1" ]]; then
  P_PREFIX_ARGS=(--enable-prefix-caching)
  P_PRODUCER_APC=1
fi

P_KV_TRANSFER_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
if [[ -n "${UNIFIED_KV_PD_PREFILL_KV_TRANSFER_CONFIG:-}" ]]; then
  P_KV_TRANSFER_CONFIG="$UNIFIED_KV_PD_PREFILL_KV_TRANSFER_CONFIG"
fi

# Stage k of every engine runs on host k; non-zero ranks are headless.
if [[ "$NODE_RANK" == "0" ]]; then
  P_NODE_ARGS=(--port "$P_PORT"); D_NODE_ARGS=(--port "$D_PORT")
  P_LOG="${UNIFIED_KV_PD_PREFILL_LOG:-$OUT/prefill.log}"
  D_LOG="${UNIFIED_KV_PD_DECODE_LOG:-$OUT/decode.log}"
else
  P_NODE_ARGS=(--headless); D_NODE_ARGS=(--headless)
  P_LOG="$OUT/prefill_b.log"
  D_LOG="$OUT/decode_b.log"
fi
P_NODE_ARGS+=(--nnodes 2 --node-rank "$NODE_RANK" --master-addr "$A_IP"
  --master-port "$P_MASTER_PORT")
D_NODE_ARGS+=(--nnodes 2 --node-rank "$NODE_RANK" --master-addr "$A_IP"
  --master-port "$D_MASTER_PORT")

P_PID=""
D_PID=""
PROXY_PID=""
TAIL_PIDS=()
B_STARTED=0
cleanup() {
  set +e
  for pid in "$PROXY_PID" "$P_PID" "$D_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  if [[ "$B_STARTED" == "1" ]]; then
    $SSH_B "NODE_RANK=1 bash $HERE/run_pd_2node.sh --stop $OUT" || true
  fi
  for pid in "$P_PID" "$D_PID" "$PROXY_PID"; do
    if [[ -n "$pid" ]]; then
      wait "$pid" 2>/dev/null || true
    fi
  done
  sleep 2
  for pid in "${TAIL_PIDS[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || true
  done
}
if [[ "$NODE_RANK" == "0" ]]; then
  trap cleanup EXIT INT TERM
fi

# Peer fetch resolves the other side's GPU by UUID, so both roles see every
# GPU and pin their compute with --device-ids.
ALL_GPUS="0,1,2,3,4,5,6,7"
MPS_PIPE_DIR="${UNIFIED_KV_PD_MPS_PIPE_DIRECTORY:-/tmp/ukv-mps/pipe}"
MPS_LOG_DIR="${UNIFIED_KV_PD_MPS_LOG_DIRECTORY:-/tmp/ukv-mps/log}"
if [[ "${UNIFIED_KV_PEER_FETCH:-0}" == "1" && ! -S "$MPS_PIPE_DIR/control" ]]; then
  echo "FATAL: start an MPS daemon at $MPS_PIPE_DIR before running this test (rank $NODE_RANK)" >&2
  exit 1
fi

source "$REPO_ROOT/pd_dsv4_run/numa_bind.sh"
P_GPUS="${UNIFIED_KV_PD_PREFILL_GPUS:-0,1,2,3}"
D_GPUS="${UNIFIED_KV_PD_DECODE_GPUS:-4,5,6,7}"
pd_numa_launch P_NUMA prefill "${UNIFIED_KV_PD_PREFILL_NUMA_NODE:-}" "$P_GPUS"
pd_numa_launch D_NUMA decode "${UNIFIED_KV_PD_DECODE_NUMA_NODE:-}" "$D_GPUS"

# CUDA_HOME on both roles: TileLang JIT-compiles kernels for new shapes (the
# Pro hidden size) and the pip nvcc it falls back to lacks the CCCL headers.
P_ENV=(CUDA_VISIBLE_DEVICES="$ALL_GPUS"
  CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  VLLM_NIXL_SIDE_CHANNEL_PORT="${UNIFIED_KV_PD_PREFILL_SIDE_PORT:-5559}"
  CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG_DIR")
D_ENV=(CUDA_VISIBLE_DEVICES="$ALL_GPUS"
  CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  VLLM_NIXL_SIDE_CHANNEL_PORT="${UNIFIED_KV_PD_DECODE_SIDE_PORT:-5659}"
  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0)
# UKV_P_DEEP_GEMM=1: P's dense FP8 linears run on DeepGEMM like D's (the later
# --linear-backend overrides COMMON_ARGS' triton).
P_LINEAR_ARGS=()
if [[ "${UKV_P_DEEP_GEMM:-0}" == "1" ]]; then
  P_ENV+=(VLLM_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax)
  P_LINEAR_ARGS=(--linear-backend deep_gemm)
fi
if [[ "$UKV_ENABLE" == "1" ]]; then
  P_ENV+=(UNIFIED_KV_ROLE=producer
    UNIFIED_KV_PRODUCER_APC="${UNIFIED_KV_PRODUCER_APC:-$P_PRODUCER_APC}")
  D_ENV+=(UNIFIED_KV_ROLE=consumer UNIFIED_KV_PAGE_PLACEMENT=worker
    UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_PREFIX_CACHE_RATIO=0
    CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG_DIR")
fi

if [[ "$NODE_RANK" == "0" ]]; then
  # B rebuilds the same launch from the case env (its network env wins).
  mkdir -p "$OUT"
  export -p | grep -E '^declare -x (UNIFIED_KV|UKV|VLLM|NIXL|UCX|MOONCAKE|MC_|PYTHONHASHSEED|HF_|CUDA_HOME|TRANSFORMERS)' \
    | grep -v '^declare -x VLLM_HOST_IP=' > "$OUT/env_export.sh"
  $SSH_B "mkdir -p $OUT && cat > $OUT/env_export.sh" < "$OUT/env_export.sh"
fi

# Both writers of a merged log (the engine and the follower of B's log) must
# append, or the engine's file offset overwrites the followed lines.
: > "$P_LOG"
: > "$D_LOG"
env "${P_ENV[@]}" setsid "${P_NUMA[@]}" "${PY_CMD[@]}" -m vllm.entrypoints.cli.main \
  serve "$MODEL" "${P_NODE_ARGS[@]}" "${COMMON_ARGS[@]}" "${P_LINEAR_ARGS[@]}" \
  --pipeline-parallel-size "$P_PP" --tensor-parallel-size "$P_TP" \
  --gpu-memory-utilization "${UKV_P_GPU_MEM_UTIL:-0.9}" \
  --device-ids "$P_GPUS" \
  --enforce-eager \
  "${P_PREFIX_ARGS[@]}" \
  ${UNIFIED_KV_PD_PREFILL_EXTRA_ARGS:-} \
  --kv-transfer-config "$P_KV_TRANSFER_CONFIG" \
  >>"$P_LOG" 2>&1 < /dev/null &
P_PID=$!

# Decode keeps FULL_AND_PIECEWISE (the fused split path needs the FULL pass)
# and DeepGEMM dense linears with the relaxed warmup.
if [[ "${UNIFIED_KV_PD_DECODE_DEEP_GEMM:-1}" == "1" ]]; then
  D_DG_USE=1; D_DG_WARMUP=relax; D_LINEAR_BACKEND=deep_gemm
else
  D_DG_USE=0; D_DG_WARMUP=skip; D_LINEAR_BACKEND=triton
fi
DECODE_CC="{\"max_cudagraph_capture_size\":${UKV_D_CAPTURE:-512},\"cudagraph_mode\":\"FULL_AND_PIECEWISE\"}"
env "${D_ENV[@]}" VLLM_USE_DEEP_GEMM="$D_DG_USE" VLLM_DEEP_GEMM_WARMUP="$D_DG_WARMUP" \
  setsid "${D_NUMA[@]}" "${PY_CMD[@]}" -m vllm.entrypoints.cli.main \
  serve "$MODEL" "${D_NODE_ARGS[@]}" "${COMMON_ARGS[@]}" \
  --pipeline-parallel-size "$D_PP" --tensor-parallel-size "$D_TP" \
  --linear-backend "$D_LINEAR_BACKEND" \
  --gpu-memory-utilization "${UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL:-0.85}" \
  --device-ids "$D_GPUS" \
  --compilation-config "$DECODE_CC" \
  ${UNIFIED_KV_PD_DECODE_EXTRA_ARGS:-} \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
  >>"$D_LOG" 2>&1 < /dev/null &
D_PID=$!

if [[ "$NODE_RANK" != "0" ]]; then
  # setsid execs in place (a background job is no group leader): pid = pgid.
  echo "$P_PID" > "$OUT/b_p.pgid"
  echo "$D_PID" > "$OUT/b_d.pgid"
  echo "$(date -Is) B: P pid/pgid $P_PID, D pid/pgid $D_PID"
  exit 0
fi

echo "$(date -Is) A: P pid $P_PID, D pid $D_PID; starting B"
B_STARTED=1
$SSH_B "NODE_RANK=1 bash $HERE/run_pd_2node.sh $OUT"
# Follow B's logs into the merged logs, whole lines per write.
for pair in "prefill_b.log:$P_LOG" "decode_b.log:$D_LOG"; do
  setsid bash -c "$SSH_B \"tail -n +1 -F $OUT/${pair%%:*}\" | awk '{print; fflush()}' >> ${pair#*:}" \
    < /dev/null > /dev/null 2>&1 &
  TAIL_PIDS+=($!)
done

b_alive() {
  $SSH_B "kill -0 \$(cat $OUT/b_p.pgid) 2>/dev/null && kill -0 \$(cat $OUT/b_d.pgid) 2>/dev/null"
}
wait_server() {
  local port="$1" n=0
  local deadline=$((SECONDS + ${UNIFIED_KV_PD_STARTUP_TIMEOUT:-2400}))
  until curl --noproxy '*' -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; do
    if (( SECONDS >= deadline )); then
      echo "Timed out waiting for port ${port}" >&2
      return 1
    fi
    if ! kill -0 "$P_PID" 2>/dev/null || ! kill -0 "$D_PID" 2>/dev/null; then
      echo "P/D process exited before port ${port} became ready" >&2
      return 1
    fi
    if (( n++ % 10 == 0 )) && ! b_alive; then
      echo "B's P/D process exited before port ${port} became ready" >&2
      return 1
    fi
    sleep 2
  done
}
wait_server "$P_PORT"
wait_server "$D_PORT"
echo "$(date -Is) engines ready"

PROXY_ARGS=()
if [[ "$UKV_ENABLE" == "1" ]]; then
  PROXY_ARGS+=(--require-unified-kv-handoff)
fi
setsid "${PY_CMD[@]}" "$REPO_ROOT/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py" \
  --port "$PROXY_PORT" \
  --prefiller-hosts 127.0.0.1 --prefiller-ports "$P_PORT" \
  --decoder-hosts 127.0.0.1 --decoder-ports "$D_PORT" \
  "${PROXY_ARGS[@]}" \
  >"${UNIFIED_KV_PD_PROXY_LOG:-$OUT/proxy.log}" 2>&1 < /dev/null &
PROXY_PID=$!

until curl --noproxy '*' -fsS "http://127.0.0.1:${PROXY_PORT}/healthcheck" >/dev/null 2>&1; do
  if ! kill -0 "$PROXY_PID" 2>/dev/null; then
    echo "P/D proxy exited before becoming ready" >&2
    exit 1
  fi
  sleep 1
done

warm_request() {
  curl --noproxy '*' -fsS --max-time 600 -X POST \
    "http://127.0.0.1:${PROXY_PORT}/v1/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\": \"$MODEL\", \"prompt\": \"Unified KV peer fetch warmup.\", \"max_tokens\": 16, \"temperature\": 0}" \
    >/dev/null || true
}
if [[ "$UKV_ENABLE" == "1" && "${UNIFIED_KV_PEER_FETCH:-1}" == "1" ]]; then
  # Count distinct decode workers (Worker_PP<k>_TP<i>) that reported READY in
  # the merged log; every one of the D_PP x D_TP workers negotiates its own.
  warmup_deadline=$((SECONDS + ${UNIFIED_KV_PD_PEER_FETCH_WARMUP_TIMEOUT:-300}))
  expected_ready="${UNIFIED_KV_PD_PEER_FETCH_WARMUP_READY:-$((D_PP * D_TP))}"
  echo "=== Peer-fetch warmup: negotiating until ${expected_ready} ranks READY ==="
  while true; do
    ready_count=$(grep "peer fetch READY" "$D_LOG" 2>/dev/null \
      | grep -oP "Worker_(PP\d+_)?TP\d+" | sort -u | wc -l || true)
    ready_count=${ready_count:-0}
    if (( ready_count >= expected_ready )); then
      echo "Peer fetch READY on ${ready_count} rank(s); starting driver."
      break
    fi
    if (( SECONDS >= warmup_deadline )); then
      echo "FATAL: peer fetch negotiation did not converge in time " \
        "(${ready_count}/${expected_ready} READY)" >&2
      exit 1
    fi
    warm_request
    sleep 2
  done
else
  warm_request
fi

DRIVER="${UNIFIED_KV_PD_DRIVER:?set UNIFIED_KV_PD_DRIVER}"
status=0
UNIFIED_KV_PD_PROXY_URL="http://127.0.0.1:${PROXY_PORT}" \
UNIFIED_KV_PD_DECODE_URL="http://127.0.0.1:${D_PORT}" \
UNIFIED_KV_PD_PREFILL_URL="http://127.0.0.1:${P_PORT}" \
UKV_P_PID="$P_PID" UKV_D_PID="$D_PID" \
  "${PY_CMD[@]}" "$DRIVER" "$@" || status=$?
exit "$status"
