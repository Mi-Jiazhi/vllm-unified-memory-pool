#!/usr/bin/env bash
# Start one P or D (single-host TP8, or PP across hosts) on the upstream vLLM main tree (cc1d020 +
# main_baseline_fixes.patch, MAIN_TREE=/dockerdata/vllm_main, imported ahead of
# the venv's editable /dockerdata/vllm through PYTHONPATH) with the cu129 venv
# at MAIN_PYTHON's /dockerdata/.vllm_main (a copy on hosts whose own
# /dockerdata/.vllm is another environment, else a link to it), wired as
# report_agentx_pd_store_pro_layouts_xnode: P -> D over MooncakeConnector (the
# proxy sends to P and D at once, D reserves the prompt KV and fetches it from
# P's bootstrap), P with MooncakeStore, D with a MooncakeStore sub-connector.
# Arguments and env follow the reference launcher
# (25.181:/dockerdata/evalscope/history_script/start_pd_agentx_1p1d_xnode.sh).
# Usage: start_main.sh prefill|decode
# Required env: MODEL_PATH, GROUP_HOSTS (no_proxy), INST_PORT,
#   INST_BOOTSTRAP_PORT (P: its bootstrap; D: unused).
# PP across hosts (layout E): INST_TP, INST_PP, INST_HOSTS (stage k on host k),
#   INST_NODE_RANK, INST_GPUS (--device-ids on this host), INST_MASTER_PORT.
#   INST_PP > 1 with a single host in INST_HOSTS: PP x TP on this host's 8 GPUs.
# Knobs: MAIN_EP (1 = --enable-expert-parallel), MAIN_KV_DTYPE (fp8_ds_mla;
#   with fp8 main's D does not start),
#   MAIN_D_PREFIX_CACHE (1), MAIN_D_CG_MODE (FULL_DECODE_ONLY),
#   MAIN_D_STORE_ROLE (kv_consumer; none = omit MooncakeStoreConnector on D), MAIN_D_MAX_NUM_SEQS (256),
#   MAIN_D_GPU_MEM_UTIL (0.93), MAIN_P_GPU_MEM_UTIL (0.90),
#   MAIN_D_WATERMARK (unset = vLLM default 0.0; e.g. 0.08 -> --watermark 0.08),
#   MAIN_P_WATERMARK (unset = vLLM default 0.0),
#   MAIN_MAX_BATCHED_TOKENS (8192), MAIN_RETENTION (16384),
#   MAIN_RUNNER_V2 (0), MAIN_PP_SKIP_FINISHING (0),
#   MAIN_STORE_NS_BY_LAYOUT (0; 1 = store keys under cache_prefix tp<TP>pp<PP>:
#   a store object is one packed block of the writer's PP stage, so instances
#   with different PP sizes must not share keys),
#   MAIN_SPEC_METHOD (none | mtp | dspark, P and D alike: the draft layers carry
#   KV), MAIN_SPEC_K, MAIN_SPEC_DRAFT_SAMPLE (probabilistic),
#   MAIN_D_MOE (marlin | humming: W4A8 with MAIN_D_W4A8=1, indexed GEMM),
#   MAIN_D_MAX_BATCHED_TOKENS (MAIN_MAX_BATCHED_TOKENS), MAIN_D_CG_SIZES
#   (cudagraph capture sizes in tokens; with k drafts a decode step is k + 1
#   tokens, and the default batch 1-256 list is scaled by k + 1).
# HiSparse round (PLAN_hisparse_dsv4_flash_1p1d.md, PR #53592 tree):
#   MAIN_PD_TRANSPORT (mooncake | nixl: P -> D over NixlConnector, the proxy
#   sends to P first and passes its kv_transfer_params to D; INST_SIDE_PORT is
#   the handshake listener), MAIN_D_HISPARSE (1 = D adds HiSparseConnector),
#   MAIN_D_HISPARSE_GIB (256, host pool in /dev/shm), MAIN_HS_RUNTIME (dir with
#   lib/ = newer libstdc++, gccshim/ = gcc-13 for DeepGEMM's JIT, dg_cache/),
#   MAIN_RETENTION_CLI (1 = --prefix-cache-retention-interval; the PR tree has
#   no retention env), MAIN_HUMMING_GEMM_TYPE (1; the PR tree takes "indexed"),
#   MAIN_EXTENSIBLE_KV (0 = --no-enable-extensible-kv-cache: the PR tree's
#   MooncakeConnector registers its VMM-backed cache only through DMA-BUF, which
#   these hosts' 5.4 kernel lacks), MAIN_P_MOE (P's --moe-backend; unset = the
#   tree's default, Marlin on vllm_main_ab and Humming on the PR tree).
# MAIN_MODEL_KIND (dsv4 | glm51: GLM-5.1-FP8, 202752 context, glm45 parser,
#   the generic sparse-MLA backend on D), MAIN_SERVED_MODEL (dsv4-flash).
set -euo pipefail

ROLE=${1:?usage: $0 prefill|decode}
PY=${MAIN_PYTHON:-/dockerdata/.vllm_main/bin/python}
TREE=${MAIN_TREE:-/dockerdata/vllm_main}
[[ -f $TREE/vllm/__init__.py ]] || { echo "no vLLM tree at $TREE" >&2; exit 2; }
export PYTHONPATH="$TREE${MAIN_TREE_EXT:+:$MAIN_TREE_EXT}"
MODEL=${MODEL_PATH:?set MODEL_PATH}
RDMA_DEVS=mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8
MY_IP=$(ifconfig bond1 | awk '/inet /{print $2}')
NO_PROXY_HOSTS="127.0.0.1,localhost,${GROUP_HOSTS// /,}"

unset MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="$NO_PROXY_HOSTS" NO_PROXY="$NO_PROXY_HOSTS"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# cc1d020 has no --prefix-cache-retention-interval; it reads only the env.
# GLM-5.1 has no sliding-window or Mamba KV cache group, so any non-None
# VLLM_PREFIX_CACHE_RETENTION_INTERVAL is rejected at scheduler startup.
if [[ "${MAIN_MODEL_KIND:-dsv4}" == glm51 || "${MAIN_MODEL_KIND:-dsv4}" == dsv32 || "${MAIN_RETENTION:-}" == none ]]; then
  unset VLLM_PREFIX_CACHE_RETENTION_INTERVAL
else
  export VLLM_PREFIX_CACHE_RETENTION_INTERVAL=${MAIN_RETENTION:-16384}
fi
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export NCCL_SOCKET_IFNAME=bond1 NCCL_IB_GID_INDEX=3
# /reset_prefix_cache for the smoke's store-hit check.
export VLLM_SERVER_DEV_MODE=1
# Dense FP8 block-scaled linears on the vendored DeepGEMM kernel, as the
# reference runs: the venv's FlashInfer 0.6.13 would otherwise be preferred,
# and its DeepGEMM cubins are not installed on these hosts.
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0
if [[ -n "${MAIN_HS_RUNTIME:-}" ]]; then
  export LD_LIBRARY_PATH="$MAIN_HS_RUNTIME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PATH="$MAIN_HS_RUNTIME/gccshim:$PATH"
  export DG_JIT_CACHE_DIR="$MAIN_HS_RUNTIME/dg_cache" DG_CACHE_DIR="$MAIN_HS_RUNTIME/dg_cache"
fi
# Same block hashes (store keys) on every P; get_ip() for the store client and
# the transfer engine.
export PYTHONHASHSEED=0 VLLM_HOST_IP="$MY_IP"
export MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824
export VLLM_MOONCAKE_BOOTSTRAP_PORT="${INST_BOOTSTRAP_PORT:-8998}"
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=${MAIN_MOONCAKE_ABORT_TIMEOUT:-10800}
# PP sampled-token broadcast A/B (off by default): Model Runner V2, and the V1
# skip for steps whose samples all stop on max_tokens (needs MAIN_TREE with it).
[[ "${MAIN_RUNNER_V2:-0}" == 1 ]] && export VLLM_USE_V2_MODEL_RUNNER=1
[[ "${MAIN_PP_SKIP_FINISHING:-0}" == 1 ]] && export VLLM_PP_SKIP_FINISHING_BROADCAST=1
[[ -n "${MAIN_ESTIMATE_CUDAGRAPHS:-}" ]] && export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="$MAIN_ESTIMATE_CUDAGRAPHS"

SPEC=()
case "${MAIN_SPEC_METHOD:-none}" in
  none) ;;
  mtp|dspark)
    SPEC=(--speculative-config "{\"method\":\"$MAIN_SPEC_METHOD\",\"num_speculative_tokens\":${MAIN_SPEC_K:?set MAIN_SPEC_K},\"draft_sample_method\":\"${MAIN_SPEC_DRAFT_SAMPLE:-probabilistic}\"}")
    # Fix ⑨: with a drafter the store never hits unless it ignores EAGLE
    # (both roles carry a store sub-connector).
    export VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1
    ;;
  *) echo "unknown MAIN_SPEC_METHOD: $MAIN_SPEC_METHOD" >&2; exit 2 ;;
esac

P2P_EXTRA="{\"mooncake_protocol\": \"rdma\", \"device_name\": \"$RDMA_DEVS\"}"
case "${MAIN_PD_TRANSPORT:-mooncake}" in
  mooncake)
    P_XFER="{\"kv_connector\": \"MooncakeConnector\", \"kv_role\": \"kv_producer\", \"kv_connector_extra_config\": $P2P_EXTRA}"
    D_XFER="{\"kv_connector\": \"MooncakeConnector\", \"kv_role\": \"kv_consumer\", \"kv_connector_extra_config\": $P2P_EXTRA}"
    ;;
  nixl)
    # The handoff crosses hosts on the eight bonded RoCE ports (GID 3, as NCCL);
    # each rail's /25 has its own gateway, so UCX's route check must be off.
    export NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all
    export UCX_NET_DEVICES=mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1
    side_host=${INST_HOSTS:-$MY_IP}
    export VLLM_NIXL_SIDE_CHANNEL_HOST="${side_host%% *}" VLLM_NIXL_SIDE_CHANNEL_PORT="${INST_SIDE_PORT:?set INST_SIDE_PORT}"
    P_XFER='{"kv_connector": "NixlConnector", "kv_role": "kv_producer"}'
    D_XFER='{"kv_connector": "NixlConnector", "kv_role": "kv_consumer"}'
    ;;
  *) echo "unknown MAIN_PD_TRANSPORT: $MAIN_PD_TRANSPORT" >&2; exit 2 ;;
esac
D_HISPARSE=""
[[ "${MAIN_D_HISPARSE:-0}" == 1 ]] && \
  D_HISPARSE=", {\"kv_connector\": \"HiSparseConnector\", \"kv_role\": \"kv_both\", \"kv_connector_extra_config\": {\"host_pool_gib\": ${MAIN_D_HISPARSE_GIB:-256}}}"
STORE_EXTRA=""
[[ "${MAIN_STORE_NS_BY_LAYOUT:-0}" == 1 ]] && \
  STORE_EXTRA=", \"kv_connector_extra_config\": {\"cache_prefix\": \"tp${INST_TP:-8}pp${INST_PP:-1}\"}"
case "${MAIN_MODEL_KIND:-dsv4}" in
  dsv4) PARSER=deepseek_v4 MAX_LEN=${MAIN_MAX_MODEL_LEN:-262144} D_ATTN=(--attention-config '{"backend":"FLASHMLA_SPARSE_DSV4"}') EXTRA_TOK=() ;;
  glm51) PARSER=glm45 MAX_LEN=202752 D_ATTN=() EXTRA_TOK=() ;;
  dsv32) PARSER=deepseek_v3 MAX_LEN=${MAIN_MAX_MODEL_LEN:-163840} D_ATTN=() EXTRA_TOK=(--tokenizer-mode deepseek_v32) ;;
  *) echo "unknown MAIN_MODEL_KIND: $MAIN_MODEL_KIND" >&2; exit 2 ;;
esac
# MAIN_EXTRA_ENV: space-separated VAR=VALUE words exported last (ablations).
for kv in ${MAIN_EXTRA_ENV:-}; do export "$kv"; done
if [[ "$ROLE" == prefill ]]; then
  for kv in ${MAIN_P_EXTRA_ENV:-}; do export "$kv"; done
else
  for kv in ${MAIN_D_EXTRA_ENV:-}; do export "$kv"; done
fi
COMMON=(
  "$MODEL" --served-model-name "${MAIN_SERVED_MODEL:-dsv4-flash}" --trust-remote-code
  --reasoning-parser "$PARSER" "${EXTRA_TOK[@]}" --kv-cache-dtype "${MAIN_KV_DTYPE:-fp8_ds_mla}"
  --max-model-len "$MAX_LEN" --enable-chunked-prefill
  --tensor-parallel-size "${INST_TP:-8}" --seed 42 --no-enable-log-requests --host 0.0.0.0
  "${SPEC[@]}"
)
if [[ "$ROLE" == prefill ]]; then
  ROLE_EP=${MAIN_P_EP:-${MAIN_EP:-1}}
else
  ROLE_EP=${MAIN_D_EP:-${MAIN_EP:-1}}
fi
[[ "$ROLE_EP" == 1 ]] && COMMON+=(--enable-expert-parallel)
[[ "${MAIN_RETENTION_CLI:-0}" == 1 ]] && COMMON+=(--prefix-cache-retention-interval "${MAIN_RETENTION:-16384}")
[[ "${MAIN_EXTENSIBLE_KV:-}" == 0 ]] && COMMON+=(--no-enable-extensible-kv-cache)
NODE=(--port "${INST_PORT:?set INST_PORT}")
P_PORT_ENV=(VLLM_PORT=20000)
D_PORT_ENV=(VLLM_PORT=30000)
read -ra INST_HOST_LIST <<<"${INST_HOSTS:-$MY_IP}"
if [[ "${INST_PP:-1}" != 1 && ${#INST_HOST_LIST[@]} == 1 ]]; then
  # PP x TP on this host's GPUs (CUDA_VISIBLE_DEVICES above), no multi-node args.
  P_PORT_ENV=()
  D_PORT_ENV=()
  unset VLLM_PORT
  export GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
  COMMON+=(--pipeline-parallel-size "$INST_PP")
  [[ "$ROLE" == prefill ]] && COMMON+=(--distributed-executor-backend mp)
elif [[ "${INST_PP:-1}" != 1 ]]; then
  # Multi-node workers open TCP message queues from get_open_port(); a fixed
  # VLLM_PORT makes every worker on a host race for the same port.
  P_PORT_ENV=()
  D_PORT_ENV=()
  unset VLLM_PORT
  # Stage k runs on INST_HOSTS[k]; non-zero stages join the head's engine
  # headless. The head (master_addr) is also every P rank's Mooncake bootstrap.
  export GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
  COMMON+=(--pipeline-parallel-size "$INST_PP" --device-ids "${INST_GPUS:?set INST_GPUS}")
  [[ "$ROLE" == prefill ]] && COMMON+=(--distributed-executor-backend mp)
  [[ "${INST_NODE_RANK:?set INST_NODE_RANK}" != 0 ]] && NODE=(--headless)
  NODE+=(--nnodes "${#INST_HOST_LIST[@]}" --node-rank "$INST_NODE_RANK"
    --master-addr "${INST_HOST_LIST[0]}" --master-port "${INST_MASTER_PORT:?set INST_MASTER_PORT}")
fi
COMMON+=("${NODE[@]}")

if [[ "$ROLE" == prefill ]]; then
  # Store first: mounting its segment holds the GIL, and P's bootstrap server
  # must only start after it (otherwise D's registrations time out).
  P_KV="{\"kv_connector\": \"MultiConnector\", \"kv_role\": \"kv_both\", \"kv_connector_extra_config\": {\"connectors\": [
    {\"kv_connector\": \"MooncakeStoreConnector\", \"kv_role\": \"kv_both\"$STORE_EXTRA},
    $P_XFER]}}"
  P_MOE=()
  if [[ -n "${MAIN_P_MOE:-}" ]]; then
    P_MOE=(--moe-backend "$MAIN_P_MOE")
    if [[ "$MAIN_P_MOE" == humming ]]; then
      export VLLM_HUMMING_MOE_GEMM_TYPE=${MAIN_P_HUMMING_GEMM_TYPE:-${MAIN_HUMMING_GEMM_TYPE:-1}}
      [[ "${MAIN_P_W4A8:-1}" == 1 ]] && export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
    fi
  fi
  P_WM=()
  [[ -n "${MAIN_P_WATERMARK:-}" ]] && P_WM=(--watermark "$MAIN_P_WATERMARK")
  P_DP=()
  if [[ "${INST_DP:-1}" -gt 1 ]]; then
    P_PORT_ENV=()
    unset VLLM_PORT
    export GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
    P_DP=(
      --data-parallel-size "$INST_DP"
      --data-parallel-size-local "$INST_DP"
      --api-server-count "${MAIN_P_API_SERVERS:-1}"
      --no-async-scheduling
    )
  fi
  P_ATTN=()
  [[ -n "${MAIN_P_ATTN_CFG:-}" ]] && P_ATTN=(--attention-config "$MAIN_P_ATTN_CFG")
  exec env "${P_PORT_ENV[@]}" "$PY" -m vllm.entrypoints.cli.main serve "${COMMON[@]}" \
    --max-num-batched-tokens "${MAIN_MAX_BATCHED_TOKENS:-8192}" --enable-prefix-caching \
    --gpu-memory-utilization "${MAIN_P_GPU_MEM_UTIL:-0.90}" --max-num-seqs 128 --enforce-eager \
    "${P_WM[@]}" "${P_MOE[@]}" "${P_DP[@]}" "${P_ATTN[@]}" --kv-transfer-config "$P_KV"
elif [[ "$ROLE" == decode ]]; then
  D_PREFIX=(--enable-prefix-caching)
  [[ "${MAIN_D_PREFIX_CACHE:-1}" == 0 ]] && D_PREFIX=(--no-enable-prefix-caching)
  D_STORE_SPEC=", {\"kv_connector\": \"MooncakeStoreConnector\", \"kv_role\": \"${MAIN_D_STORE_ROLE:-kv_consumer}\"$STORE_EXTRA}"
  [[ "${MAIN_D_STORE_ROLE:-kv_consumer}" == none ]] && D_STORE_SPEC=""
  D_KV="{\"kv_connector\": \"MultiConnector\", \"kv_role\": \"kv_consumer\", \"kv_connector_extra_config\": {\"connectors\": [
    $D_XFER$D_STORE_SPEC$D_HISPARSE]}}"
  # Default: batch 1-256, i.e. 256 x (k + 1) tokens with k drafts per step.
  STEP=1
  [[ ${#SPEC[@]} -gt 0 ]] && STEP=$((MAIN_SPEC_K + 1))
  D_CG=${MAIN_D_CG_SIZES:-[$(for b in 1 4 8 16 32 64 96 128 160 192 224 256; do printf '%s' "${sep:-}$((b * STEP))"; sep=,; done)]}
  D_COMPILE="{\"mode\":0,\"cudagraph_mode\":\"${MAIN_D_CG_MODE:-FULL_DECODE_ONLY}\",\"cudagraph_capture_sizes\":$D_CG}"
  if [[ "${MAIN_D_HISPARSE:-0}" == 1 ]]; then
    # Pinning the host pool (cudaHostRegister on every TP rank) takes order-10
    # kernel allocations in the NVIDIA driver, which fail on a fragmented host.
    t0=$SECONDS
    echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true
    echo "compacted host memory for the HiSparse pool in $((SECONDS - t0)) s"
  fi
  D_MOE=${MAIN_D_MOE:-marlin}
  if [[ $D_MOE == humming ]]; then
    # Indexed GEMM: the auto (grouped) choice costs 39% of D's KV and is slower
    # than Marlin (stair_dspark_humming_20261106).
    export VLLM_HUMMING_MOE_GEMM_TYPE=${MAIN_HUMMING_GEMM_TYPE:-1}
    [[ "${MAIN_D_W4A8:-1}" == 1 ]] && export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
  fi
  D_WM=()
  [[ -n "${MAIN_D_WATERMARK:-}" ]] && D_WM=(--watermark "$MAIN_D_WATERMARK")
  D_DP=()
  if [[ "${INST_DP:-1}" -gt 1 ]]; then
    D_PORT_ENV=()
    unset VLLM_PORT
    export GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
    D_DP=(
      --data-parallel-size "$INST_DP"
      --data-parallel-size-local "$INST_DP"
      --api-server-count "${MAIN_D_API_SERVERS:-1}"
    )
  fi
  exec env "${D_PORT_ENV[@]}" "$PY" -m vllm.entrypoints.cli.main serve "${COMMON[@]}" "${D_PREFIX[@]}" \
    --max-num-batched-tokens "${MAIN_D_MAX_BATCHED_TOKENS:-${MAIN_MAX_BATCHED_TOKENS:-8192}}" \
    "${D_ATTN[@]}" --moe-backend "$D_MOE" "${D_DP[@]}" \
    --gpu-memory-utilization "${MAIN_D_GPU_MEM_UTIL:-0.93}" --max-num-seqs "${MAIN_D_MAX_NUM_SEQS:-256}" \
    "${D_WM[@]}" --distributed-executor-backend mp --compilation-config "$D_COMPILE" --kv-transfer-config "$D_KV"
else
  echo "unknown role: $ROLE" >&2
  exit 2
fi
