#!/usr/bin/env bash
# Cross-node 1P1D Mooncake RDMA deployment for the AgentX 256K runs.
#   P host: GPUs 0-7, TP8+EP, HTTP 8100, Mooncake bootstrap 8998, 800 GiB CPU prefix-cache offload
#   D host: GPUs 0-7, TP8+EP, HTTP 8200, GPU prefix cache on
# usage: start_pd_agentx_1p1d_xnode.sh dsv4|dsv4pro|m3 prefill|decode
# The orchestrator forwards PD_NO_PROXY_HOSTS / PD_RDMA_DEVS and the tuning knobs below to both hosts.
# PD_KV_BACKEND=mooncake_store replaces the P-local CPU offload with a MooncakeStoreConnector pool that every P and D
# rank joins (embedded mode, STORE_SEGMENT_BYTES per host); P->D hand-off stays on MooncakeConnector.
# PD_KV_BACKEND=mooncake keeps only the P->D MooncakeConnector (no P CPU offload, no MultiConnector).
# PD_KV_BACKEND=decode_bench / decode_bench_store run D without any P (DecodeBenchConnector fills the prompt KV), the
# latter adding D's MooncakeStoreConnector writer. PD_KV_BACKEND=none runs either role without a KV connector (a
# standalone P for kernel measurements). D_PROFILER_DIR / P_PROFILER_DIR enable POST /start_profile torch traces.
# Layout / kernel experiments: PD_TP_SIZE (default 8), PD_PP_SIZE (default 1), D_MOE_BACKEND (DSv4 D, default deep_gemm),
# DSV4_D_COMPILE (DSv4 D --compilation-config), DSV4_LAYER_SUBSET (both roles: load only these checkpoint layers, e.g.
# 3-8, with matching hf overrides; needs the VLLM_DSV4_LAYER_SUBSET loader patch). D-only: D_MOE_TUNED_CONFIG_FOLDER (VLLM_TUNED_CONFIG_FOLDER for the Triton
# fused-MoE tiles) and D_PREFILL_TAIL_AS_DECODE=1 (VLLM_PREFILL_TAIL_AS_DECODE: a request admitted with its prompt KV
# already pulled replays the decode CUDA graph instead of making that whole step eager). P-only: P_PREFILL_TOKEN_SHARD=1
# (VLLM_DSV4_PREFILL_TOKEN_SHARD: pure-prefill steps run the sparse indexer and MLA on a token shard with all heads),
# P_SCHED_ADMIT_DIAG=1 (VLLM_SCHED_ADMIT_DIAG: log ADMIT_DIAG lines when an idle P scheduler admits no waiting request).
# D-only: D_SCHED_ADMIT_EVENTS=1 (VLLM_SCHED_ADMIT_EVENTS: log one ADMIT_EVENT line when D admits a request and one when
# its remote KV has arrived, with the router's transfer_id). D_GC_FREEZE_INTERVAL=N (VLLM_ENGINE_GC_FREEZE_INTERVAL: the
# engine core calls gc.freeze() every N model steps). D_NO_PREFIX_CACHE=1 runs D without a prefix cache, so
# requests sharing a long prefix each hold (and pull from P) their own copy of its KV.
# D_DP_SIZE>1 turns D into one multi-node data-parallel instance (attention DP, TP1 per rank, MoE EP over all ranks):
# D_DP_SIZE_LOCAL ranks per host, D_DP_ADDRESS / D_DP_RPC_PORT of the head host; D_DP_START_RANK>0 runs a headless node.
# D_PP_SIZE>1 (with D_NNODES / D_NODE_RANK / D_MASTER_ADDR) makes it one multi-node pipeline-parallel instance instead.
set -euo pipefail

MODEL_KEY=${1:?usage: $0 dsv4|dsv4pro|m3 prefill|decode}
ROLE=${2:?usage: $0 dsv4|dsv4pro|m3 prefill|decode}
HUB=/dockerdata/.cache/huggingface/hub
# The decode host keeps its own vLLM install untouched; a byte-identical copy of the P stack lives beside it.
if [[ -x /dockerdata/.vllm_p1p1d/bin/python ]]; then
  PY=/dockerdata/.vllm_p1p1d/bin/python
else
  PY=/dockerdata/.vllm/bin/python
fi

RDMA_DEVS=${PD_RDMA_DEVS:-mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8}
NO_PROXY_HOSTS=${PD_NO_PROXY_HOSTS:-127.0.0.1,localhost,28.12.25.181,28.12.131.19}
CPU_OFFLOAD_BYTES=${CPU_OFFLOAD_BYTES:-858993459200}  # 800 GiB across the 8 P ranks
RETENTION=${PREFIX_CACHE_RETENTION_INTERVAL:-16384}
D_MAX_SEQS=${D_MAX_NUM_SEQS:-256}
KV_BACKEND=${PD_KV_BACKEND:-simple_cpu}
STORE_MASTER=${PD_STORE_MASTER:-28.12.25.181:18051}
STORE_SEGMENT_BYTES=${STORE_SEGMENT_BYTES:-1649267441664}  # 1.5 TiB per host across the 8 ranks
STORE_LOCAL_BUFFER=${STORE_LOCAL_BUFFER:-4GB}  # per rank
STORE_D_SAVE_DECODE=${PD_STORE_D_SAVE_DECODE:-1}
STORE_D_LOOKUP=${PD_STORE_D_LOOKUP:-0}
TP_SIZE=${PD_TP_SIZE:-8}
PP_SIZE=${PD_PP_SIZE:-1}
D_DP_SIZE=${D_DP_SIZE:-1}
LOCAL_RANKS=$TP_SIZE
D_DP_ARGS=()
if [[ "$ROLE" == decode ]] && (( D_DP_SIZE > 1 )); then
  TP_SIZE=1
  LOCAL_RANKS=${D_DP_SIZE_LOCAL:?D_DP_SIZE_LOCAL is required with D_DP_SIZE}
  D_DP_ARGS=(
    --data-parallel-size "$D_DP_SIZE" --data-parallel-size-local "$LOCAL_RANKS"
    --data-parallel-address "${D_DP_ADDRESS:?}" --data-parallel-rpc-port "${D_DP_RPC_PORT:-13345}"
  )
  if (( ${D_DP_START_RANK:-0} > 0 )); then
    D_DP_ARGS+=(--headless --data-parallel-start-rank "$D_DP_START_RANK")
  else
    # One frontend: the default under internal load balancing is one API server per DP rank.
    D_DP_ARGS+=(--api-server-count 1)
  fi
fi
# D_PP_SIZE>1 turns D into one multi-node pipeline-parallel instance: TP_SIZE ranks per host and stage, D_NNODES hosts,
# D_MASTER_ADDR / D_MASTER_PORT of the head host; D_NODE_RANK>0 runs a headless node.
if [[ "$ROLE" == decode ]] && (( ${D_PP_SIZE:-1} > 1 )); then
  PP_SIZE=$D_PP_SIZE
  D_DP_ARGS=(
    --nnodes "${D_NNODES:?}" --node-rank "${D_NODE_RANK:-0}"
    --master-addr "${D_MASTER_ADDR:?}" --master-port "${D_MASTER_PORT:-13355}"
  )
  if (( ${D_NODE_RANK:-0} > 0 )); then
    D_DP_ARGS+=(--headless)
  fi
fi

unset MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP

case "$MODEL_KEY" in
  dsv4)
    MODEL=$HUB/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17
    HF_OVERRIDES='{"expert_dtype":"fp8"}'
    COMMON=(
      "$MODEL" --served-model-name dsv4-flash --trust-remote-code
      --reasoning-parser deepseek_v4 --kv-cache-dtype fp8_ds_mla
    )
    D_EXTRA=(--attention-config '{"backend":"FLASHMLA_SPARSE_DSV4"}' --moe-backend "${D_MOE_BACKEND:-deep_gemm}")
    D_COMPILE=${DSV4_D_COMPILE:-'{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,4,8,16,32,64,96,128,160,192,224,256]}'}
    ;;
  dsv4pro)
    MODEL=$HUB/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1
    HF_OVERRIDES='{}'
    COMMON=(
      "$MODEL" --served-model-name dsv4-pro --trust-remote-code
      --reasoning-parser deepseek_v4 --kv-cache-dtype fp8_ds_mla
    )
    # MXFP4 routed experts: the DeepGEMM FP4 path needs SM100, so on Hopper they run on Marlin (W4A16).
    D_EXTRA=(--attention-config '{"backend":"FLASHMLA_SPARSE_DSV4"}' --moe-backend "${D_MOE_BACKEND:-marlin}")
    D_COMPILE=${DSV4_D_COMPILE:-'{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,4,8,16,32,64,96,128,160,192,224,256]}'}
    ;;
  m3)
    MODEL=$HUB/models--MiniMaxAI--MiniMax-M3/snapshots/f0e1c1e04d40177e4673a22097036854f536e9c0
    COMMON=(
      "$MODEL" --served-model-name minimax-m3 --trust-remote-code --language-model-only
      --reasoning-parser minimax_m3 ${M3_EXTRA_ARGS:-}
    )
    D_EXTRA=()
    D_COMPILE=${M3_D_COMPILE:-'{"cudagraph_capture_sizes":[1,4,8,16,32,64,96,128,192,256]}'}
    ;;
  *)
    echo "unknown model: $MODEL_KEY" >&2
    exit 2
    ;;
esac

PREFIX_ARGS=(--enable-prefix-caching --prefix-cache-retention-interval "$RETENTION")
VLLM_SRC=$("$PY" -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("vllm").origin))')
if ! grep -q -- '--prefix-cache-retention-interval' "$VLLM_SRC/engine/arg_utils.py"; then
  # Older trees (e.g. cc1d020) have no such flag and read only VLLM_PREFIX_CACHE_RETENTION_INTERVAL, set in ENV below.
  PREFIX_ARGS=(--enable-prefix-caching)
fi
if [[ "$ROLE" == decode && "${D_NO_PREFIX_CACHE:-0}" == 1 ]]; then
  PREFIX_ARGS=(--no-enable-prefix-caching)
fi
COMMON+=(
  --max-model-len 262144 --max-num-batched-tokens 8192 --enable-chunked-prefill
  "${PREFIX_ARGS[@]}"
  --tensor-parallel-size "$TP_SIZE" --enable-expert-parallel
  --seed 42 --no-enable-log-requests --host 0.0.0.0
)
if (( PP_SIZE > 1 )); then
  COMMON+=(--pipeline-parallel-size "$PP_SIZE")
fi

ENV=(
  env -u VLLM_KV_CACHE_LAYOUT -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY
  no_proxy="$NO_PROXY_HOSTS" NO_PROXY="$NO_PROXY_HOSTS"
  HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  VLLM_PREFIX_CACHE_RETENTION_INTERVAL=16384 VLLM_ENGINE_READY_TIMEOUT_S=3600
  NCCL_SOCKET_IFNAME=bond1 NCCL_IB_GID_INDEX=3
)

if [[ -n "${DSV4_LAYER_SUBSET:-}" ]]; then
  # Load only these checkpoint layers (e.g. 3-8), renumbered from 0; P and D must keep the same subset so their KV
  # layouts match. The overrides give the kept layers their original attention type and routing.
  [[ "$MODEL_KEY" == dsv4 || "$MODEL_KEY" == dsv4pro ]] || { echo "DSV4_LAYER_SUBSET needs a DSv4 model" >&2; exit 2; }
  HF_OVERRIDES=$("$PY" - "$MODEL/config.json" "$DSV4_LAYER_SUBSET" "$HF_OVERRIDES" <<'EOF'
import json, sys
config = json.load(open(sys.argv[1]))
layers = [i for part in sys.argv[2].split(',') for lo, _, hi in [part.strip().partition('-')]
          for i in range(int(lo), int(hi or lo) + 1)]
total, hashed = config['num_hidden_layers'], config['num_hash_layers']
assert layers and all(0 <= i < total for i in layers), f'layers must lie in [0, {total})'
kept_hash = [i for i in layers if i < hashed]
assert layers[: len(kept_hash)] == kept_hash, 'hash-routed layers must come first in the subset'
ratios = config['compress_ratios']
overrides = json.loads(sys.argv[3])
overrides.update(
    num_hidden_layers=len(layers),
    num_hash_layers=len(kept_hash),
    compress_ratios=[ratios[i] for i in layers] + ratios[total:],
)
print(json.dumps(overrides, separators=(',', ':')))
EOF
  )
  ENV+=(VLLM_DSV4_LAYER_SUBSET="$DSV4_LAYER_SUBSET")
  echo "DSV4_LAYER_SUBSET=$DSV4_LAYER_SUBSET hf_overrides=$HF_OVERRIDES"
fi
if [[ -n "${HF_OVERRIDES:-}" && "$HF_OVERRIDES" != '{}' ]]; then
  COMMON+=(--hf-overrides "$HF_OVERRIDES")
fi

if (( ${#D_DP_ARGS[@]} )); then
  # Cross-node NCCL (DP's EP collectives, PP's stage sends): nvidia_peermem cannot register NCCL's cuMem-allocated
  # buffers on this driver / kernel (ibv_reg_mr EINVAL), and only the mlx5_bond_* NICs carry RDMA between the hosts.
  ENV+=(NCCL_CUMEM_ENABLE=0 NCCL_IB_HCA=mlx5_bond)
fi

P2P_EXTRA="{\"mooncake_protocol\": \"rdma\", \"device_name\": \"$RDMA_DEVS\"}"
bool() { [[ "$1" == 1 ]] && echo true || echo false; }

write_store_config() {
  # Every rank mounts an equal share of the host's pool; the master places objects across all mounted segments.
  STORE_CONFIG=${MOONCAKE_STORE_CONFIG_OUT:-/tmp/agentx_mooncake_store_${ROLE}.json}
  cat > "$STORE_CONFIG" <<EOF
{
  "mode": "embedded",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "$STORE_MASTER",
  "global_segment_size": $((STORE_SEGMENT_BYTES / LOCAL_RANKS)),
  "local_buffer_size": "$STORE_LOCAL_BUFFER",
  "protocol": "rdma",
  "device_name": "$RDMA_DEVS",
  "enable_offload": false
}
EOF
  echo "MOONCAKE_CONFIG_PATH=$STORE_CONFIG"
  cat "$STORE_CONFIG"
  # Each segment is registered with every listed NIC. As single 192 GiB MRs, deregistering them at exit soft-locked
  # CPUs for 20+ s, stalled the hosts for minutes and tripped NIC firmware health checks; 1 GiB MRs do not.
  ENV+=(MOONCAKE_CONFIG_PATH="$STORE_CONFIG" MC_MAX_MR_SIZE="${STORE_MAX_MR_SIZE:-1073741824}")
}

case "$KV_BACKEND" in
  simple_cpu)
    P_KV_CONFIG="{
      \"kv_connector\": \"MultiConnector\", \"kv_role\": \"kv_both\",
      \"kv_connector_extra_config\": {\"connectors\": [
        {\"kv_connector\": \"MooncakeConnector\", \"kv_role\": \"kv_producer\", \"kv_connector_extra_config\": $P2P_EXTRA},
        {\"kv_connector\": \"SimpleCPUOffloadConnector\", \"kv_role\": \"kv_both\",
         \"kv_connector_extra_config\": {\"cpu_bytes_to_use\": $CPU_OFFLOAD_BYTES, \"kv_offload_backend\": \"cpu\"}}
      ]}}"
    D_KV_CONFIG="{\"kv_connector\": \"MooncakeConnector\", \"kv_role\": \"kv_consumer\", \"kv_connector_extra_config\": $P2P_EXTRA}"
    ;;
  mooncake)
    # P -> D hand-off only, no MultiConnector: trees without the multi_connector.py Prometheus patch (e.g. cc1d020)
    # assert when MooncakeConnector reports transfer stats through it.
    P_KV_CONFIG="{\"kv_connector\": \"MooncakeConnector\", \"kv_role\": \"kv_producer\", \"kv_connector_extra_config\": $P2P_EXTRA}"
    D_KV_CONFIG="{\"kv_connector\": \"MooncakeConnector\", \"kv_role\": \"kv_consumer\", \"kv_connector_extra_config\": $P2P_EXTRA}"
    ;;
  mooncake_store)
    write_store_config
    # Store first: sub-connectors are built in list order, and mounting a segment (minutes for 192 GiB) holds the
    # GIL. Built after it, MooncakeConnector starts TP0's bootstrap server only once TP0 has mounted; otherwise peers
    # that POST /register meanwhile hit a read timeout, give up, and hang that rank in register_kv_caches forever.
    P_KV_CONFIG="{
      \"kv_connector\": \"MultiConnector\", \"kv_role\": \"kv_both\",
      \"kv_connector_extra_config\": {\"connectors\": [
        {\"kv_connector\": \"MooncakeStoreConnector\", \"kv_role\": \"kv_both\"},
        {\"kv_connector\": \"MooncakeConnector\", \"kv_role\": \"kv_producer\", \"kv_connector_extra_config\": $P2P_EXTRA}
      ]}}"
    # D takes every prompt from P over MooncakeConnector, so its store connector only writes (decode KV plus any
    # missing prompt blocks); lookups on D would never be chosen by MultiConnector.
    D_KV_CONFIG="{
      \"kv_connector\": \"MultiConnector\", \"kv_role\": \"kv_consumer\",
      \"kv_connector_extra_config\": {\"connectors\": [
        {\"kv_connector\": \"MooncakeConnector\", \"kv_role\": \"kv_consumer\", \"kv_connector_extra_config\": $P2P_EXTRA},
        {\"kv_connector\": \"MooncakeStoreConnector\", \"kv_role\": \"kv_consumer\",
         \"kv_connector_extra_config\": {\"save_decode_cache\": $(bool "$STORE_D_SAVE_DECODE"),
                                         \"enable_lookup\": $(bool "$STORE_D_LOOKUP")}}
      ]}}"
    ;;
  decode_bench|decode_bench_store)
    # D alone: DecodeBenchConnector fills every prompt's KV with constants instead of pulling it from a P. Both
    # variants wrap it in MultiConnector so they differ only by the store sub-connector.
    [[ "$ROLE" == decode ]] || { echo "$KV_BACKEND is decode-only" >&2; exit 2; }
    SUBS='{"kv_connector": "DecodeBenchConnector", "kv_role": "kv_consumer",
           "kv_connector_extra_config": {"fill_mean": 0.015, "fill_std": 0.0}}'
    if [[ "$KV_BACKEND" == decode_bench_store ]]; then
      write_store_config
      SUBS+=", {\"kv_connector\": \"MooncakeStoreConnector\", \"kv_role\": \"kv_consumer\",
               \"kv_connector_extra_config\": {\"save_decode_cache\": $(bool "$STORE_D_SAVE_DECODE"),
                                               \"enable_lookup\": $(bool "$STORE_D_LOOKUP")}}"
    fi
    D_KV_CONFIG="{\"kv_connector\": \"MultiConnector\", \"kv_role\": \"kv_consumer\",
                  \"kv_connector_extra_config\": {\"connectors\": [$SUBS]}}"
    ;;
  none)
    P_KV_CONFIG=
    D_KV_CONFIG=
    ;;
  *)
    echo "unknown PD_KV_BACKEND: $KV_BACKEND" >&2
    exit 2
    ;;
esac

# Idle until POST /start_profile; workers stop by themselves after max_iterations.
profile_config() {
  echo "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$1\",
      \"torch_profiler_with_stack\": false, \"max_iterations\": 30, \"ignore_frontend\": true}"
}

if [[ "$ROLE" == prefill ]]; then
  P_EXTRA=()
  if [[ -n "$P_KV_CONFIG" ]]; then
    P_EXTRA+=(--kv-transfer-config "$P_KV_CONFIG")
  fi
  if [[ -n "${P_PROFILER_DIR:-}" ]]; then
    P_EXTRA+=(--profiler-config "$(profile_config "$P_PROFILER_DIR")")
  fi
  if [[ "${P_PREFILL_TOKEN_SHARD:-0}" == 1 ]]; then
    ENV+=(VLLM_DSV4_PREFILL_TOKEN_SHARD=1)
  fi
  if [[ "${P_SCHED_ADMIT_DIAG:-0}" == 1 ]]; then
    ENV+=(VLLM_SCHED_ADMIT_DIAG=1)
  fi
  exec "${ENV[@]}" VLLM_PORT=20000 \
    "$PY" -m vllm.entrypoints.cli.main serve "${COMMON[@]}" --port 8100 \
      --gpu-memory-utilization "${P_GPU_MEM_UTIL:-0.90}" --max-num-seqs 128 --enforce-eager "${P_EXTRA[@]}"
elif [[ "$ROLE" == decode ]]; then
  D_PROFILE=()
  if [[ -n "$D_KV_CONFIG" ]]; then
    D_PROFILE+=(--kv-transfer-config "$D_KV_CONFIG")
  fi
  if [[ -n "${D_PROFILER_DIR:-}" ]]; then
    D_PROFILE+=(--profiler-config "$(profile_config "$D_PROFILER_DIR")")
  fi
  if [[ -n "${D_SPEC_CONFIG:-}" ]]; then
    D_PROFILE+=(--speculative-config "$D_SPEC_CONFIG")
  fi
  if [[ -n "${D_WATERMARK:-}" ]]; then
    D_PROFILE+=(--watermark "$D_WATERMARK")
  fi
  if [[ -n "${D_KV_CACHE_MEMORY:-}" ]]; then
    # A fixed KV budget skips the pre-allocation CUDA graph memory profile, whose placeholder KV cache cc1d020's
    # DSv4 FlashMLA decode rejects ("kv must have shape ..."); graphs are then captured on the real KV cache.
    D_PROFILE+=(--kv-cache-memory-bytes "$D_KV_CACHE_MEMORY")
  fi
  if [[ -n "${D_MOE_TUNED_CONFIG_FOLDER:-}" ]]; then
    ENV+=(VLLM_TUNED_CONFIG_FOLDER="$D_MOE_TUNED_CONFIG_FOLDER")
  fi
  if [[ "${D_PREFILL_TAIL_AS_DECODE:-0}" == 1 ]]; then
    ENV+=(VLLM_PREFILL_TAIL_AS_DECODE=1)
  fi
  if [[ "${D_SCHED_ADMIT_EVENTS:-0}" == 1 ]]; then
    ENV+=(VLLM_SCHED_ADMIT_EVENTS=1)
  fi
  if [[ -n "${D_GC_FREEZE_INTERVAL:-}" ]]; then
    ENV+=(VLLM_ENGINE_GC_FREEZE_INTERVAL="$D_GC_FREEZE_INTERVAL")
  fi
  exec "${ENV[@]}" VLLM_PORT=30000 \
    "$PY" -m vllm.entrypoints.cli.main serve "${COMMON[@]}" --port 8200 "${D_EXTRA[@]}" \
      --gpu-memory-utilization "${D_GPU_MEM_UTIL:-0.93}" --max-num-seqs "$D_MAX_SEQS" \
      --distributed-executor-backend mp --compilation-config "$D_COMPILE" "${D_DP_ARGS[@]}" "${D_PROFILE[@]}"
else
  echo "unknown role: $ROLE" >&2
  exit 2
fi
