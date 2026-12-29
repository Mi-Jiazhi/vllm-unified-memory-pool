#!/usr/bin/env bash
# Reference server: Mistral-Large-4-NVFP4 on the upstream MRV2 tree.
set -u
PORT="${1:?port}"; LOG_DIR="${2:?log dir}"; shift 2
PY=/dockerdata/.vllm_qwen38_hs/bin/python
MODEL_PATH=/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4
HOST_IP=$(hostname -I | tr ' ' '\n' | grep '^28\.' | head -1)
mkdir -p "$LOG_DIR"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
unset VLLM_PORT VLLM_PP_LAYER_PARTITION VLLM_KV_CACHE_LAYOUT
export no_proxy="127.0.0.1,localhost"
export NO_PROXY="127.0.0.1,localhost"
export PYTHONPATH=/dockerdata/vllm_qwen38_hisparse
export VLLM_HOST_IP="$HOST_IP"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_DEEP_GEMM_WARMUP=relax
export NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond
export NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0
ulimit -l unlimited 2>/dev/null || true
set -x
exec "$PY" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name mistral-large-4 --language-model-only \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --kv-cache-dtype fp8_ds_mla --moe-backend humming \
  --seed 42 --no-enable-log-requests --host 0.0.0.0 --port "$PORT" \
  "$@"
