#!/usr/bin/env bash
# Start one half of the 4P4D Mooncake deployment for the 256K AgentX test.
# Required env: MODEL_PATH (DeepSeek-V4-Flash-FP8 snapshot dir), VLLM_PYTHON.
# Optional env: NUMA_NODE_P / NUMA_NODE_D (default 0 / 1, match `nvidia-smi topo -m`),
#               VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT (default 480; use 3600 for parallel >= 128).
set -euo pipefail

ROLE=${1:?usage: $0 prefill|decode}
MODEL=${MODEL_PATH:?set MODEL_PATH}
PY=${VLLM_PYTHON:?set VLLM_PYTHON}

export MC_INTRANODE_NVLINK=true
unset MC_FORCE_MNNVL MC_FORCE_TCP

numa_cmd() {
  if command -v numactl >/dev/null 2>&1; then
    echo "numactl --cpunodebind=$1 --preferred=$1"
  fi
}

COMMON=(
  "$MODEL" --served-model-name dsv4-flash --trust-remote-code
  --max-model-len 262144 --max-num-batched-tokens 8192
  --enable-chunked-prefill --seed 42 --no-enable-log-requests
  --reasoning-parser deepseek_v4
)

CLEAN_ENV=(env -u VLLM_KV_CACHE_LAYOUT -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY
  no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
  VLLM_ENGINE_READY_TIMEOUT_S=1800)

if [[ "$ROLE" == prefill ]]; then
  # shellcheck disable=SC2046
  exec "${CLEAN_ENV[@]}" CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_PORT=20000 \
    $(numa_cmd "${NUMA_NODE_P:-0}") \
    "$PY" -m vllm.entrypoints.cli.main serve \
      "${COMMON[@]}" --port 8100 \
      --hf-overrides '{"expert_dtype":"fp8"}' --kv-cache-dtype fp8_ds_mla \
      --tensor-parallel-size 4 --enable-expert-parallel \
      --gpu-memory-utilization 0.90 --max-num-seqs 128 --enforce-eager \
      --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "connectors": [
            {"kv_connector": "MooncakeConnector", "kv_role": "kv_producer",
             "kv_connector_extra_config": {"mooncake_protocol": "nvlink_intra"}},
            {"kv_connector": "SimpleCPUOffloadConnector", "kv_role": "kv_both",
             "kv_connector_extra_config": {"cpu_bytes_to_use": 549755813888,
                                           "kv_offload_backend": "cpu"}}
          ]
        }
      }'
elif [[ "$ROLE" == decode ]]; then
  # shellcheck disable=SC2046
  exec "${CLEAN_ENV[@]}" CUDA_VISIBLE_DEVICES=4,5,6,7 VLLM_PORT=30000 \
    $(numa_cmd "${NUMA_NODE_D:-1}") \
    "$PY" -m vllm.entrypoints.cli.main serve \
      "${COMMON[@]}" --port 8200 \
      --hf-overrides '{"expert_dtype":"fp8"}' \
      --attention-config '{"backend":"FLASHMLA_SPARSE_DSV4"}' \
      --moe-backend deep_gemm --kv-cache-dtype fp8_ds_mla \
      --tensor-parallel-size 4 --enable-expert-parallel \
      --gpu-memory-utilization 0.95 --max-num-seqs 128 \
      --no-enable-prefix-caching --distributed-executor-backend mp \
      --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY",
                             "cudagraph_capture_sizes":[1,4,8,16,32,64,128]}' \
      --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer",
                            "kv_connector_extra_config":{"mooncake_protocol":"nvlink_intra"}}'
else
  echo "unknown role: $ROLE" >&2
  exit 2
fi
