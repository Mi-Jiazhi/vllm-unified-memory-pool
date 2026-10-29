#!/usr/bin/env bash
# Single DeepSeek V4 engine (no P/D, no Unified KV) on GPUs 0-3 running the
# accuracy driver, to tell a prefix-hit numerics shift in plain vLLM apart
# from one in the P/D producer path.
# Usage: run_standalone.sh <name> <prefix_caching 0|1> [extra serve args...]
set -uo pipefail
NAME="$1"; PREFIX_CACHING="$2"; shift 2
for var in $(compgen -e | grep -E '^(UNIFIED_KV|DSV4_REGRESSION|UKV_)'); do unset "$var"; done
ROOT=/dockerdata/vllm-unified-memory-pool
HERE="$ROOT/pd_dsv4_run/apc_restore_20261018"
OUT="$HERE/$NAME"
mkdir -p "$OUT"
cd "$ROOT"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="localhost,127.0.0.1" NO_PROXY="localhost,127.0.0.1"
export PYTHONPATH="$ROOT" HF_HOME=/dockerdata/.cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0
export VLLM_DEEP_GEMM_WARMUP=skip VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_KV_CACHE_LAYOUT=HND UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0
MODEL=/dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17
PORT=8300
if [[ "$PREFIX_CACHING" == "1" ]]; then PC=--enable-prefix-caching; else PC=--no-enable-prefix-caching; fi
CUDA_VISIBLE_DEVICES=0,1,2,3 setsid .venv/bin/python -m vllm.entrypoints.cli.main serve "$MODEL" \
  --port "$PORT" --trust-remote-code --tokenizer-mode deepseek_v4 \
  --moe-backend triton --linear-backend triton --kv-cache-dtype fp8 \
  --tensor-parallel-size 4 --enable-expert-parallel --gpu-memory-utilization 0.9 \
  "$PC" --max-model-len 49152 --dynamic-sparse-token-budget 0 --enforce-eager \
  --hf-overrides '{"expert_dtype":"fp8"}' "$@" > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null' EXIT
start=$SECONDS
until curl --noproxy '*' -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
  if ! kill -0 "$SERVER" 2>/dev/null || (( SECONDS - start > 1800 )); then
    echo "server failed to start" | tee -a "$OUT/run.log"; exit 1
  fi
  sleep 5
done
UNIFIED_KV_PD_PROXY_URL="http://127.0.0.1:$PORT" \
UNIFIED_KV_PD_PREFILL_URL="http://127.0.0.1:$PORT" \
UNIFIED_KV_PD_MODEL="$MODEL" UKV_ACC_OUT="$OUT/outputs.jsonl" \
  timeout 3600 .venv/bin/python "$HERE/accuracy_driver.py" > "$OUT/run.log" 2>&1
echo "exit=$? elapsed=$((SECONDS - start))s" | tee -a "$OUT/run.log"
