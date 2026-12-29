#!/usr/bin/env bash
# Launch a Mistral-Large-4-NVFP4 vLLM server from the UKV worktree runtime tree.
# usage: serve_m4.sh <role: base3|ukv> <port> <log_dir> [extra vllm args...]
set -u
ROLE="${1:?role}"; PORT="${2:?port}"; LOG_DIR="${3:?log dir}"; shift 3
T=/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4
X=${T}_ext
PY=/dockerdata/ukv3m/venv_hk0118/bin/python
MODEL_PATH=/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4
HOST_IP=$(hostname -I | tr ' ' '\n' | grep '^28\.' | head -1)

mkdir -p "$LOG_DIR"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
PP_PARTITION="${VLLM_PP_LAYER_PARTITION:-}"
unset VLLM_PORT VLLM_PP_LAYER_PARTITION VLLM_PREFIX_CACHE_RETENTION_INTERVAL
[ -n "$PP_PARTITION" ] && export VLLM_PP_LAYER_PARTITION="$PP_PARTITION"
unset VLLM_KV_CACHE_LAYOUT VLLM_USE_V2_MODEL_RUNNER VLLM_HUMMING_INPUT_QUANT_CONFIG
export no_proxy="127.0.0.1,localhost"
export NO_PROXY="127.0.0.1,localhost"
export PYTHONPATH="$T:$X"
export VLLM_HOST_IP="$HOST_IP"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0
export VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax
export VLLM_HUMMING_MOE_GEMM_TYPE=${VLLM_HUMMING_MOE_GEMM_TYPE:-indexed}
export VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2
export NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond
export NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0
if [ "$ROLE" = "base3" ]; then
  export UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0
fi
ulimit -l unlimited 2>/dev/null || true

set -x
exec "$PY" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name mistral-large-4 --language-model-only \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --kv-cache-dtype fp8_ds_mla --moe-backend humming \
  --seed 42 --no-enable-log-requests --host 0.0.0.0 --port "$PORT" \
  "$@"
