#!/usr/bin/env bash
# Launch Mistral-Large-4-1T-A52B-NVFP4 (No-MTP) Base DP8 or HiSparse DP8
# 1P1D (2 nodes / 16 GPUs), 2P2D (4 nodes / 32 GPUs), or 4P4D (8 nodes / 64 GPUs).
#
# Strict 1-bit parity between Base DP8 and HiSparse DP8:
#   - P nodes: single-node PP1 x (DP8+EP8, TP1), BLHNC, MooncakeConnector RDMA (8 NIC)
#              (+ optional shared MooncakeStoreConnector L3 when USE_STORE=1)
#   - D nodes: single-node PP1 x (DP8+EP8, TP1), BLHNC, FULL_DECODE_ONLY
#              Base DP8:     MooncakeConnector(consumer)
#              HiSparse DP8: MultiConnector[MooncakeConnector(consumer), HiSparseConnector(host_pool_gib=64/rank = 512G/node)]
#   - Proxy:   mc_proxy.py (--prefiller-dp-size 8 --pd-protocol mooncake)
#
# Usage:
#   P_HOSTS="28.12.x.a,28.12.x.b" D_HOSTS="28.12.x.c,28.12.x.d" \
#     bash run_mistral4_dp8_cluster.sh <base_dp8|hisparse_dp8> <run_dir> [proxy_port]
#
# Optional env overrides:
#   MODEL_PATH=/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4
#   PY_BIN=/dockerdata/.vllm_qwen38_hs/bin/python
#   P_GPU_UTIL=0.93  D_GPU_UTIL=0.93  HOST_POOL_GIB_PER_DP=64
#   USE_STORE=0      STORE_SHARD_GB=600  STORE_MASTER_PORT=50051
#   PREFILL_ROUTING=session  DECODE_ROUTING=least_loaded
set -euo pipefail

SYS_TAG=${1:?usage: P_HOSTS=ip1[,ip2] D_HOSTS=ip3[,ip4] $0 <base_dp8|hisparse_dp8> <run_dir> [proxy_port]}
RUN_DIR=${2:?run_dir required}
PROXY_PORT=${3:-8192}

if [[ "$SYS_TAG" != "base_dp8" && "$SYS_TAG" != "hisparse_dp8" ]]; then
  echo "ERROR: SYS_TAG must be base_dp8 or hisparse_dp8 (got: $SYS_TAG)" >&2
  exit 2
fi

: "${P_HOSTS:?set P_HOSTS=ip1[,ip2,...]}"
: "${D_HOSTS:?set D_HOSTS=ip3[,ip4,...]}"

IFS=',' read -ra P_ARR <<<"$P_HOSTS"
IFS=',' read -ra D_ARR <<<"$D_HOSTS"

MODEL_PATH="${MODEL_PATH:-/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4}"
SERVED_MODEL="${SERVED_MODEL:-mistral-large-4}"
PY_BIN="${PY_BIN:-/dockerdata/.vllm_qwen38_hs/bin/python}"
PROXY_SCRIPT="${PROXY_SCRIPT:-/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_dp8ep8_20261122/scripts12n/mc_proxy.py}"
P_GPU_UTIL="${P_GPU_UTIL:-0.93}"
D_GPU_UTIL="${D_GPU_UTIL:-0.93}"
HOST_POOL_GIB_PER_DP="${HOST_POOL_GIB_PER_DP:-64}"
USE_STORE="${USE_STORE:-0}"
STORE_SHARD_GB="${STORE_SHARD_GB:-600}"
STORE_MASTER_PORT="${STORE_MASTER_PORT:-50051}"
PREFILL_ROUTING="${PREFILL_ROUTING:-session}"
DECODE_ROUTING="${DECODE_ROUTING:-least_loaded}"
REMOTE_LOG_ROOT="${REMOTE_LOG_ROOT:-/tmp/mistral4_dp8_$(basename "$RUN_DIR")}"

DEVS_8NIC="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)
ALL_HOSTS=("${P_ARR[@]}" "${D_ARR[@]}")
NO_PROXY_STR="127.0.0.1,localhost,$(IFS=','; echo "${ALL_HOSTS[*]}")"

mkdir -p "$RUN_DIR"

rssh() {
  local host=$1; shift
  ssh "${SSH_OPTS[@]}" "root@${host}" "$@"
}

echo "[$(date +%T)] Cleaning hosts: ${ALL_HOSTS[*]}"
for h in "${ALL_HOSTS[@]}"; do
  rssh "$h" "/tmp/killvllm.sh >/dev/null 2>&1 || true; rm -rf /dev/shm/hisparse_* /dev/shm/ukv_* ${REMOTE_LOG_ROOT} && mkdir -p ${REMOTE_LOG_ROOT}" &
done
wait
sleep 3

# Optional shared RDMA MooncakeStore L3 across all hosts (for online multi-turn AgentX prefix caching)
if [[ "$USE_STORE" == "1" ]]; then
  MASTER_IP="${P_ARR[0]}"
  MC_DIR=$(rssh "$MASTER_IP" "$PY_BIN -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))'")
  echo "[$(date +%T)] Starting shared MooncakeStore L3 (master=${MASTER_IP}:${STORE_MASTER_PORT}, ${STORE_SHARD_GB}GB/host)"
  for h in "${ALL_HOSTS[@]}"; do
    rssh "$h" "cat > /tmp/mooncake_mistral4_dp8.json <<EOF
{
  \"mode\": \"standalone-store\",
  \"metadata_server\": \"P2PHANDSHAKE\",
  \"master_server_address\": \"${MASTER_IP}:${STORE_MASTER_PORT}\",
  \"local_hostname\": \"${h}\",
  \"global_segment_size\": 0,
  \"local_buffer_size\": \"2GB\",
  \"protocol\": \"rdma\",
  \"device_name\": \"${DEVS_8NIC}\",
  \"enable_offload\": false
}
EOF"
  done
  rssh "$MASTER_IP" "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; (setsid nohup ${MC_DIR}/mooncake_master --rpc_address ${MASTER_IP} --rpc_port ${STORE_MASTER_PORT} --default_kv_lease_ttl 60000 > ${REMOTE_LOG_ROOT}/mc_master.log 2>&1 < /dev/null &)"
  sleep 2
  idx=0
  for h in "${ALL_HOSTS[@]}"; do
    p=$((19552 + idx))
    rssh "$h" "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; export MC_MAX_MR_SIZE=1073741824; (setsid nohup ${MC_DIR}/mooncake_client --host ${h} --port ${p} --master_server_address ${MASTER_IP}:${STORE_MASTER_PORT} --metadata_server P2PHANDSHAKE --protocol rdma --device_names ${DEVS_8NIC} --global_segment_size '${STORE_SHARD_GB} GB' > ${REMOTE_LOG_ROOT}/mc_client_${idx}.log 2>&1 < /dev/null &)"
    idx=$((idx + 1))
  done
  sleep 5
fi

COMMON_ENV="unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY VLLM_PORT VLLM_PP_LAYER_PARTITION VLLM_PREFIX_CACHE_RETENTION_INTERVAL VLLM_HUMMING_INPUT_QUANT_CONFIG MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP; \
ulimit -l unlimited 2>/dev/null || true; \
export no_proxy='${NO_PROXY_STR}' NO_PROXY='${NO_PROXY_STR}'; \
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600; \
export VLLM_KV_CACHE_LAYOUT=BLHNC VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_DEEP_GEMM_WARMUP=relax VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1; \
export NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0; \
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800 VLLM_MOONCAKE_CONNECTOR_TIMEOUT=120;"
if [[ "$USE_STORE" == "1" ]]; then
  COMMON_ENV="${COMMON_ENV} export MOONCAKE_CONFIG_PATH=/tmp/mooncake_mistral4_dp8.json MC_MAX_MR_SIZE=1073741824;"
fi

MISTRAL_FLAGS="--served-model-name ${SERVED_MODEL} --language-model-only --tokenizer-mode mistral --config-format mistral --load-format mistral"

# Launch P nodes: PP1 x (DP8+EP8, TP1)
P_PORTS=()
B_PORTS=()
for i in "${!P_ARR[@]}"; do
  h="${P_ARR[$i]}"
  pport=$((8100 + i))
  bport=$((8998 + i))
  P_PORTS+=("$pport")
  B_PORTS+=("$bport")
  if [[ "$USE_STORE" == "1" ]]; then
    P_KV="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"MooncakeStoreConnector\",\"kv_role\":\"kv_both\"},{\"kv_connector\":\"MooncakeConnector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"mooncake_protocol\":\"rdma\",\"device_name\":\"${DEVS_8NIC}\"}}]}}"
  else
    P_KV="{\"kv_connector\":\"MooncakeConnector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"mooncake_protocol\":\"rdma\",\"device_name\":\"${DEVS_8NIC}\"}}"
  fi
  echo "[$(date +%T)] Launching P${i} (DEP8) on ${h}:${pport} (bootstrap=${bport})"
  rssh "$h" "${COMMON_ENV} export VLLM_HOST_IP='${h}' VLLM_MOONCAKE_BOOTSTRAP_PORT=${bport}; \
    (setsid nohup ${PY_BIN} -m vllm.entrypoints.cli.main serve '${MODEL_PATH}' ${MISTRAL_FLAGS} \
      --tensor-parallel-size 1 --pipeline-parallel-size 1 \
      --data-parallel-size 8 --data-parallel-size-local 8 \
      --data-parallel-address '${h}' --data-parallel-rpc-port 29550 \
      --enable-expert-parallel --api-server-count 1 --port ${pport} \
      --kv-cache-dtype fp8_ds_mla --max-model-len 202752 \
      --max-num-batched-tokens 4096 --max-num-seqs 128 \
      --enable-chunked-prefill --enable-prefix-caching --enforce-eager \
      --no-enable-extensible-kv-cache --no-async-scheduling \
      --gpu-memory-utilization ${P_GPU_UTIL} \
      --attention-config '{\"sparse_mla_prefill_workspace_factor\":2}' \
      --seed 42 --no-enable-log-requests --host 0.0.0.0 \
      --kv-transfer-config '${P_KV}' \
      > ${REMOTE_LOG_ROOT}/prefill_${i}.log 2>&1 < /dev/null &)"
done

# Launch D nodes: PP1 x (DP8+EP8, TP1) — Base DP8 vs HiSparse DP8 (1-bit parity)
D_PORTS=()
D_COMP='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,6,8,10,12,16,20,24,28,32,40,48,64]}'
for i in "${!D_ARR[@]}"; do
  h="${D_ARR[$i]}"
  dport=$((8200 + i))
  D_PORTS+=("$dport")
  if [[ "$SYS_TAG" == "hisparse_dp8" ]]; then
    D_KV="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_both\",\"kv_buffer_device\":\"cuda\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"MooncakeConnector\",\"kv_role\":\"kv_consumer\",\"kv_connector_extra_config\":{\"mooncake_protocol\":\"rdma\",\"device_name\":\"${DEVS_8NIC}\"}},{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":${HOST_POOL_GIB_PER_DP}}}]}}"
    D_ATTN="--attention-config '{\"hisparse_config\":{}}'"
    D_COMPACT='timeout 30 sh -c "echo 1 > /proc/sys/vm/compact_memory" 2>/dev/null || true;'
  else
    D_KV="{\"kv_connector\":\"MooncakeConnector\",\"kv_role\":\"kv_consumer\",\"kv_connector_extra_config\":{\"mooncake_protocol\":\"rdma\",\"device_name\":\"${DEVS_8NIC}\"}}"
    D_ATTN=""
    D_COMPACT=""
  fi
  echo "[$(date +%T)] Launching D${i} (${SYS_TAG}, DEP8) on ${h}:${dport}"
  rssh "$h" "${D_COMPACT} ${COMMON_ENV} export VLLM_HOST_IP='${h}' VLLM_MOONCAKE_BOOTSTRAP_PORT=8998; \
    (setsid nohup ${PY_BIN} -m vllm.entrypoints.cli.main serve '${MODEL_PATH}' ${MISTRAL_FLAGS} \
      --tensor-parallel-size 1 --pipeline-parallel-size 1 \
      --data-parallel-size 8 --data-parallel-size-local 8 \
      --data-parallel-address '${h}' --data-parallel-rpc-port 29650 \
      --enable-expert-parallel --api-server-count 1 --port ${dport} \
      --kv-cache-dtype fp8_ds_mla --max-model-len 202752 \
      --max-num-batched-tokens 2048 --max-num-seqs 256 \
      --enable-chunked-prefill --no-enable-prefix-caching \
      --no-enable-extensible-kv-cache \
      --gpu-memory-utilization ${D_GPU_UTIL} --watermark 0.05 \
      ${D_ATTN} \
      --compilation-config '${D_COMP}' \
      --seed 42 --no-enable-log-requests --host 0.0.0.0 \
      --kv-transfer-config '${D_KV}' \
      > ${REMOTE_LOG_ROOT}/decode_${i}.log 2>&1 < /dev/null &)"
done

echo "[$(date +%T)] Waiting for all P and D health endpoints..."
for i in "${!P_ARR[@]}"; do
  until curl -sf --noproxy '*' "http://${P_ARR[$i]}:${P_PORTS[$i]}/health" >/dev/null; do sleep 5; done
  echo "[$(date +%T)]   P${i} (${P_ARR[$i]}:${P_PORTS[$i]}) READY"
done
for i in "${!D_ARR[@]}"; do
  until curl -sf --noproxy '*' "http://${D_ARR[$i]}:${D_PORTS[$i]}/health" >/dev/null; do sleep 5; done
  echo "[$(date +%T)]   D${i} (${D_ARR[$i]}:${D_PORTS[$i]}) READY"
done

echo "[$(date +%T)] Starting mc_proxy on :${PROXY_PORT} (--prefiller-dp-size 8 --pd-protocol mooncake)..."
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="${NO_PROXY_STR}" NO_PROXY="${NO_PROXY_STR}"
setsid nohup "$PY_BIN" "$PROXY_SCRIPT" \
  --port "$PROXY_PORT" \
  --prefiller-hosts "${P_ARR[@]}" --prefiller-ports "${P_PORTS[@]}" \
  --decoder-hosts "${D_ARR[@]}" --decoder-ports "${D_PORTS[@]}" \
  --prefiller-bootstrap-ports "${B_PORTS[@]}" \
  --prefiller-dp-size 8 \
  --prefill-routing "$PREFILL_ROUTING" --decode-routing "$DECODE_ROUTING" \
  --pd-protocol mooncake \
  > "${RUN_DIR}/proxy.log" 2>&1 < /dev/null &
PROXY_PID=$!
echo "$PROXY_PID" > "${RUN_DIR}/proxy.pid"

for _ in $(seq 1 60); do
  if curl -sf --noproxy '*' "http://127.0.0.1:${PROXY_PORT}/healthcheck" >/dev/null; then
    break
  fi
  sleep 1
done

echo "[$(date +%T)] Running cross-route QA handshake (19 * 27 = 513)..."
"$PY_BIN" - "$PROXY_PORT" "$SERVED_MODEL" "${#P_ARR[@]}" "${#D_ARR[@]}" <<'PY'
import json, sys, urllib.request
port, model, np_, nd_ = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for p in range(np_):
    for d in range(nd_):
        req = urllib.request.Request(
            f'http://127.0.0.1:{port}/v1/chat/completions',
            data=json.dumps({
                'model': model,
                'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
                'max_tokens': 256,
                'temperature': 0.0,
            }).encode(),
            headers={'Content-Type': 'application/json', 'X-PD-Route': f'{p}:0,{d}'},
        )
        with opener.open(req, timeout=300) as resp:
            out = json.loads(resp.read().decode())
        msg = out['choices'][0]['message']
        txt = (msg.get('content') or '') + (msg.get('reasoning') or '') + (msg.get('reasoning_content') or '')
        assert '513' in txt, f'QA failed on route P{p}:0->D{d}: {txt[:200]!r}'
        print(f'  QA route P{p}:0 -> D{d} PASS (513)')
PY

echo "[$(date +%T)] CLUSTER READY! Proxy URL: http://127.0.0.1:${PROXY_PORT} (pid=${PROXY_PID})"
