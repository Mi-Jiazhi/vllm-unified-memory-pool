#!/usr/bin/env bash
# One DeepSeek V4 engine (no P/D, no Unified KV) with a KV connector, in the
# foreground. Usage: serve.sh <log> <gpus> <port> <tp> <kv_transfer_json> \
#                             [extra serve args...]
# The diagnostics hook (hooks/sitecustomize.py) is on PYTHONPATH; enable it
# with UKV_MC_LAYOUT=1 / UKV_MC_SHA=<dir>.
set -uo pipefail
LOG="$1"; GPUS="$2"; PORT="$3"; TP="$4"; KVT="$5"; shift 5
ROOT=/dockerdata/vllm-unified-memory-pool
HERE="$ROOT/pd_dsv4_run/mooncake_store_20261019"
cd "$ROOT"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="localhost,127.0.0.1" NO_PROXY="localhost,127.0.0.1"
export PYTHONPATH="$HERE/hooks:$ROOT" HF_HOME=/dockerdata/.cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0
export VLLM_DEEP_GEMM_WARMUP=skip VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_KV_CACHE_LAYOUT=HND VLLM_SERVER_DEV_MODE=1
export UNIFIED_KV="${UNIFIED_KV:-0}" UNIFIED_KV_CONSERVE_POOL="${UNIFIED_KV_CONSERVE_POOL:-0}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export MOONCAKE_CONFIG_PATH="${MOONCAKE_CONFIG_PATH:-$HERE/mooncake_tcp.json}"
MODEL=/dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17
CUDA_VISIBLE_DEVICES="$GPUS" exec .venv/bin/python -m vllm.entrypoints.cli.main serve "$MODEL" \
  --port "$PORT" --trust-remote-code --tokenizer-mode deepseek_v4 \
  --moe-backend triton --linear-backend triton --kv-cache-dtype fp8 \
  --tensor-parallel-size "$TP" --enable-expert-parallel --gpu-memory-utilization 0.9 \
  --max-model-len 49152 --dynamic-sparse-token-budget 0 --enforce-eager \
  --hf-overrides '{"expert_dtype":"fp8"}' \
  --kv-transfer-config "$KVT" "$@" > "$LOG" 2>&1
