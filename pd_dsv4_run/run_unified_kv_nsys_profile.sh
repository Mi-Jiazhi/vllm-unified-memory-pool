#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="localhost,127.0.0.1"
export NO_PROXY="$no_proxy"

MODEL="${MODEL:-/dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17}"
OUT="${OUT:-$REPO_ROOT/pd_dsv4_run/nsys_unified_kv_piecewise_$(date +%Y%m%d_%H%M%S)}"
P_PORT="${P_PORT:-18100}"
D_PORT="${D_PORT:-18200}"
PROXY_PORT="${PROXY_PORT:-18192}"

mkdir -p "$OUT"
echo "$OUT" > /tmp/dsv4_unified_kv_nsys_outdir

export MODEL
export HF_HOME="${HF_HOME:-/dockerdata/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_DEEP_GEMM=0
export VLLM_MOE_USE_DEEP_GEMM=0
export VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_SERVER_DEV_MODE=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export OPENAI_API_KEY="${OPENAI_API_KEY:-token}"
export UNIFIED_KV=1
export UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16
export UNIFIED_KV_WARM_POLICY=score_topk
export UNIFIED_KV_WARM_PAGE_BUDGET="${UNIFIED_KV_WARM_PAGE_BUDGET:-0}"
export UNIFIED_KV_RESIDENT_PAGE_RATIO="${UNIFIED_KV_RESIDENT_PAGE_RATIO:-0.4}"
export UNIFIED_KV_REQUIRE_HANDOFF=1
export UNIFIED_KV_RECORD_RUNTIME_METRICS=0

COMMON_ARGS=(
  --trust-remote-code
  --tokenizer-mode deepseek_v4
  --moe-backend triton
  --linear-backend triton
  --kv-cache-dtype fp8
  --tensor-parallel-size 4
  --enable-expert-parallel
  --disable-custom-all-reduce
  --gpu-memory-utilization 0.92
  --no-enable-prefix-caching
  --max-model-len 16384
  --dynamic-sparse-token-budget 0
  --compilation-config '{"cudagraph_capture_sizes":[4]}'
)

P_PID=""
D_PID=""
PROXY_PID=""
cleanup() {
  set +e
  for pid in "$PROXY_PID" "$D_PID" "$P_PID"; do
    if [[ -n "$pid" ]]; then
      kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

wait_server() {
  local port="$1"
  local pid="$2"
  local log="$3"
  local deadline=$((SECONDS + 1800))
  until curl --noproxy '*' -fsS "http://127.0.0.1:${port}/health" >/dev/null; do
    if ! kill -0 "$pid" 2>/dev/null; then
      tail -n 100 "$log" >&2 || true
      return 1
    fi
    if ((SECONDS >= deadline)); then
      return 1
    fi
    sleep 2
  done
}

env CUDA_VISIBLE_DEVICES=0,1,2,3 \
  UNIFIED_KV_ROLE=producer \
  VLLM_NIXL_SIDE_CHANNEL_PORT=15559 \
  .vllm/bin/vllm serve "$MODEL" --port "$P_PORT" "${COMMON_ARGS[@]}" \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' \
  >"$OUT/prefill.log" 2>&1 &
P_PID=$!

env CUDA_VISIBLE_DEVICES=4,5,6,7 \
  UNIFIED_KV_ROLE=consumer \
  VLLM_NIXL_SIDE_CHANNEL_PORT=15659 \
  nsys profile \
  --trace=cuda,nvtx,nccl \
  --nccl-trace=all \
  --cuda-trace-scope=process-tree \
  --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop-shutdown \
  --sample=none \
  --cpuctxsw=none \
  --python-sampling=false \
  --force-overwrite=true \
  --output="$OUT/decode" \
  .vllm/bin/vllm serve "$MODEL" --port "$D_PORT" "${COMMON_ARGS[@]}" \
  --profiler-config '{"profiler":"cuda"}' \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
  >"$OUT/decode.log" 2>&1 &
D_PID=$!

wait_server "$P_PORT" "$P_PID" "$OUT/prefill.log"
wait_server "$D_PORT" "$D_PID" "$OUT/decode.log"

.vllm/bin/python \
  tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
  --port "$PROXY_PORT" \
  --prefiller-hosts 127.0.0.1 --prefiller-ports "$P_PORT" \
  --decoder-hosts 127.0.0.1 --decoder-ports "$D_PORT" \
  --require-unified-kv-handoff \
  >"$OUT/proxy.log" 2>&1 &
PROXY_PID=$!

until curl --noproxy '*' -fsS \
  "http://127.0.0.1:${PROXY_PORT}/healthcheck" >/dev/null; do
  sleep 1
done

UNIFIED_KV_PROFILE_PROXY_URL="http://127.0.0.1:${PROXY_PORT}" \
  .vllm/bin/python -c \
  'from pd_dsv4_run.unified_kv_nsys_client import run_batch; import os; run_batch(os.environ["UNIFIED_KV_PROFILE_PROXY_URL"], label="warmup", max_tokens=4)' \
  | tee "$OUT/warmup.log"

curl --noproxy '*' -fsS -X POST \
  "http://127.0.0.1:${D_PORT}/start_profile"

UNIFIED_KV_PROFILE_PROXY_URL="http://127.0.0.1:${PROXY_PORT}" \
  .vllm/bin/python -c \
  'from pd_dsv4_run.unified_kv_nsys_client import run_batch; import os; run_batch(os.environ["UNIFIED_KV_PROFILE_PROXY_URL"], label="profile", max_tokens=16)' \
  | tee "$OUT/profile_client.log"

curl --noproxy '*' -fsS -X POST \
  "http://127.0.0.1:${D_PORT}/stop_profile" || true

wait "$D_PID" || true
find "$OUT" -maxdepth 1 -type f -printf '%f %s bytes\n' | sort
