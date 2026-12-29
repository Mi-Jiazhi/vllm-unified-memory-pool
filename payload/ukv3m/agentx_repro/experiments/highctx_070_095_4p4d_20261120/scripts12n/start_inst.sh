#!/usr/bin/env bash
# Start one host's part of one native (no Unified KV) vLLM P or D instance for
# the 12-node layout comparison; derived from scripts4n/start_3m.sh (quad).
# Usage: start_inst.sh prefill|decode
# Required env: MODEL_PATH, VLLM_PYTHON, AGX_ROOT, GROUP_HOSTS (space-separated,
#   for no_proxy), INST_TP, INST_PP, INST_HOSTS (space-separated, stage k on
#   host k), INST_NODE_RANK, INST_GPUS (--device-ids on this host), INST_PORT,
#   INST_MASTER_PORT, INST_SIDE_PORT (NIXL handshake listener on INST_HOSTS[0]).
# Optional env: UKV_STORE (1 = P runs MultiConnector[Nixl, MooncakeStore]),
#   UKV_TREE_NAME (headrb1_fix), UKV_MAX_NUM_SEQS (128), UKV_D_MAX_NUM_SEQS,
#   UKV_MAX_BATCHED_TOKENS (8192), UKV_D_CAPTURE (128), UKV_P_EP / UKV_D_EP
#   (1 = --enable-expert-parallel), UKV_P_GPU_MEM_UTIL (0.92),
#   UKV_DECODE_GPU_MEM_UTIL (0.90), UKV_DSV4_O_PROJ_FP8, UKV_P_DEEP_GEMM,
#   UKV_D_DEEP_GEMM, UKV_P_RETENTION_INTERVAL (4096), UKV_EXTRA_ENV,
#   UKV_PD_CONNECTOR (nixl | mooncake; mooncake needs INST_BOOTSTRAP_PORT on P),
#   UKV_D_PREFIX_CACHE (0), UKV_D_CG_MODE (FULL_AND_PIECEWISE).
set -euo pipefail

ROLE=${1:?usage: $0 prefill|decode}
MODEL=${MODEL_PATH:?set MODEL_PATH}
PY=${VLLM_PYTHON:?set VLLM_PYTHON}
read -ra HOSTS <<<"${INST_HOSTS:?set INST_HOSTS}"
NODE_RANK=${INST_NODE_RANK:?set INST_NODE_RANK}
HEAD=${HOSTS[0]}

TREE=${AGX_ROOT:?set AGX_ROOT}/trees/${UKV_TREE_NAME:-headrb1_fix}
export PYTHONPATH="$TREE:${TREE}_ext"
cd "$TREE"

for var in $(compgen -e | grep -E '^(UNIFIED_KV|UKV_INJECT)'); do unset "$var"; done
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
export VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=${UKV_DSV4_O_PROJ_FP8:-0} VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=90
export VLLM_KV_CACHE_LAYOUT=HND VLLM_SERVER_DEV_MODE=1
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
export PYTHONHASHSEED=0
export NIXL_BACKEND=UCX
# The handoff crosses hosts on the eight bonded RoCE ports (GID 3, as NCCL).
# Each rail's /25 is reached through the port's own gateway while the host
# route to 28.0.0.0/8 is on bond1, so UCX's route check must be off.
export UCX_NET_DEVICES=${UKV_UCX_NET_DEVICES:-mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1}
export UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all
export UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0
# --device-ids pins this instance's GPUs; all GPUs stay visible.
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

MY_IP=$(ifconfig bond1 | awk '/inet /{print $2}')
# VLLM_HOST_IP: the scheduler-output queue and the Mooncake store client take
# this host's address from get_ip(). Under PP every stage's NIXL handshake is
# served by the head's EngineCore, so the side-channel host is INST_HOSTS[0].
export VLLM_HOST_IP="$MY_IP" NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 \
  NCCL_IB_GID_INDEX=3 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0 \
  VLLM_NIXL_SIDE_CHANNEL_HOST="$HEAD" VLLM_NIXL_SIDE_CHANNEL_PORT="${INST_SIDE_PORT:?set INST_SIDE_PORT}" \
  MC_MAX_MR_SIZE=1073741824 MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json
NO_PROXY_HOSTS="127.0.0.1,localhost,${GROUP_HOSTS// /,}"
export no_proxy="$NO_PROXY_HOSTS" NO_PROXY="$NO_PROXY_HOSTS"

P_KV_TRANSFER_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
D_KV_TRANSFER_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
if [[ "${UKV_STORE:-0}" == 1 ]]; then
  P_KV_TRANSFER_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_producer"},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"lookup_rpc_port":11}}]}}'
fi
if [[ "${UKV_PD_CONNECTOR:-nixl}" == mooncake ]]; then
  # As report_agentx_pd_store_pro_layouts_xnode: the proxy sends each request to
  # P and D at once, D reserves the prompt's KV and fetches it from P's
  # bootstrap (MooncakeConnector, RDMA on all bonds); P keeps the store
  # (sub-connector first: mounting the segment holds the GIL, and P's bootstrap
  # must only start after it); D's store only writes (decode KV), never loads.
  P2P_EXTRA='{"mooncake_protocol":"rdma","device_name":"mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"}'
  P_KV_TRANSFER_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"lookup_rpc_port":11}},{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":'"$P2P_EXTRA"'}]}}'
  D_KV_TRANSFER_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_connector_extra_config":'"$P2P_EXTRA"'},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"enable_lookup":false,"lookup_rpc_port":12}}]}}'
  export VLLM_MOONCAKE_BOOTSTRAP_PORT="${INST_BOOTSTRAP_PORT:-8998}"
  export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT="${UKV_MOONCAKE_ABORT_TIMEOUT:-10800}"
fi
D_PREFIX=(--no-enable-prefix-caching)
[[ "${UKV_D_PREFIX_CACHE:-0}" == 1 ]] && D_PREFIX=(--enable-prefix-caching)
P_ENV=("VLLM_PREFIX_CACHE_RETENTION_INTERVAL=${UKV_P_RETENTION_INTERVAL:-4096}")
D_ENV=()
P_LINEAR=()
D_LINEAR=()
if [[ "${UKV_P_DEEP_GEMM:-0}" == 1 ]]; then
  P_ENV+=(VLLM_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax)
  P_LINEAR=(--linear-backend deep_gemm)
fi
if [[ "${UKV_D_DEEP_GEMM:-0}" == 1 ]]; then
  D_ENV+=(VLLM_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax)
  D_LINEAR=(--linear-backend deep_gemm)
fi
for kv in ${UKV_EXTRA_ENV:-}; do export "$kv"; done

COMMON=(
  "$MODEL" --served-model-name dsv4-flash --trust-remote-code
  --max-model-len 262144 --max-num-batched-tokens "${UKV_MAX_BATCHED_TOKENS:-8192}"
  --enable-chunked-prefill --seed 42 --no-enable-log-requests
  --reasoning-parser deepseek_v4
  --tokenizer-mode deepseek_v4 --linear-backend triton
  --kv-cache-dtype fp8 --tensor-parallel-size "${INST_TP:?set INST_TP}"
  --shutdown-timeout 120 --dynamic-sparse-token-budget 0
  --device-ids "${INST_GPUS:?set INST_GPUS}"
)
NODE=(--port "${INST_PORT:?set INST_PORT}")
if [[ "${INST_PP:?set INST_PP}" != 1 ]]; then
  COMMON+=(--pipeline-parallel-size "$INST_PP" --distributed-executor-backend mp)
  [[ "$NODE_RANK" != 0 ]] && NODE=(--headless)
  NODE+=(--nnodes "${#HOSTS[@]}" --node-rank "$NODE_RANK" --master-addr "$HEAD"
    --master-port "${INST_MASTER_PORT:?set INST_MASTER_PORT}")
fi
P_PAR=(--max-num-seqs "${UKV_MAX_NUM_SEQS:-128}")
D_PAR=(--max-num-seqs "${UKV_D_MAX_NUM_SEQS:-${UKV_MAX_NUM_SEQS:-128}}")
[[ "${UKV_P_EP:-0}" == 1 ]] && P_PAR+=(--enable-expert-parallel)
[[ "${UKV_D_EP:-0}" == 1 ]] && D_PAR+=(--enable-expert-parallel)

if [[ "$ROLE" == prefill ]]; then
  exec env "${P_ENV[@]}" "$PY" -m vllm.entrypoints.cli.main serve \
    "${COMMON[@]}" "${P_PAR[@]}" "${P_LINEAR[@]}" "${NODE[@]}" \
    --gpu-memory-utilization "${UKV_P_GPU_MEM_UTIL:-0.92}" --enforce-eager --enable-prefix-caching \
    --kv-transfer-config "$P_KV_TRANSFER_CONFIG"
elif [[ "$ROLE" == decode ]]; then
  exec env VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 "${D_ENV[@]}" \
    "$PY" -m vllm.entrypoints.cli.main serve \
    "${COMMON[@]}" "${D_PAR[@]}" "${D_LINEAR[@]}" "${NODE[@]}" \
    --gpu-memory-utilization "${UKV_DECODE_GPU_MEM_UTIL:-0.90}" \
    "${D_PREFIX[@]}" \
    --compilation-config "{\"max_cudagraph_capture_size\":${UKV_D_CAPTURE:-128},\"cudagraph_mode\":\"${UKV_D_CG_MODE:-FULL_AND_PIECEWISE}\"}" \
    --kv-transfer-config "$D_KV_TRANSFER_CONFIG"
else
  echo "unknown role: $ROLE" >&2
  exit 2
fi
