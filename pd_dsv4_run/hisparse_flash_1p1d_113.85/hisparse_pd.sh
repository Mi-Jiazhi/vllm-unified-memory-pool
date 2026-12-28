#!/bin/bash
# DSv4-Flash-FP8 1P1D (TP4+TP4) on one 8xH20 node, upstream PR e75ab15c tree.
#   P = GPUs 0-3 (kv_producer), D = GPUs 4-7 (kv_consumer).
#   Store: local mooncake_master(:50051) + pool owner(:50052, 400GB).
#   ON=1 adds HiSparseConnector(host_pool_gib=256) to D's MultiConnector.
# Usage: ON=1|0 MAXLEN=65536 OUT=8192 ./hisparse_pd.sh
set -u
ON=${ON:-1}
MAXLEN=${MAXLEN:-65536}
OUT=${OUT:-1024}
RUN=/dockerdata/hisparse_run
MODEL=/dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17
PYDIR=/dockerdata/.vllm_hisparse
VLLM=$PYDIR/bin/vllm
LOGD=$RUN/logs_on=$([ "$ON" = 1 ] && echo 1 || echo 0)
mkdir -p "$LOGD"

export HF_HUB_OFFLINE=1
export VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0
export VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export UCX_NET_DEVICES=all
export VLLM_KV_CACHE_LAYOUT=HND
export MOONCAKE_CONFIG_PATH=$RUN/mooncake_config.json
export MOONCAKE_PREFERRED_SEGMENT=127.0.0.1:50052

DSV4_ARGS="--trust-remote-code --tokenizer-mode deepseek_v4 \
--linear-backend triton --kv-cache-dtype fp8 \
--enforce-eager --tensor-parallel-size 4 --enable-expert-parallel \
--gpu-memory-utilization 0.9 --max-model-len $MAXLEN --block-size 256 \
"

HISPARSE_SUB='{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":256}}'
if [ "$ON" = 1 ]; then
  KV_D='{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_consumer"},'"$HISPARSE_SUB"']}}'
else
  KV_D='{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_consumer"}]}}'
fi
KV_P='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'

bash $RUN/store.sh $LOGD/store 400GB || exit 1

wait_server() { timeout 3600 bash -c "until curl --noproxy '*' -s 127.0.0.1:$1/v1/completions >/dev/null 2>&1; do sleep 5; done"; }

echo "########## PREFILL P (GPUs 0-3, :8100) ##########"
env CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_NIXL_SIDE_CHANNEL_PORT=5559 \
  $VLLM serve $MODEL --port 8100 $DSV4_ARGS \
  --kv-transfer-config "$KV_P" > "$LOGD/p.log" 2>&1 &
echo "########## DECODE D (GPUs 4-7, :8200) ON=$ON ##########"
env CUDA_VISIBLE_DEVICES=4,5,6,7 VLLM_NIXL_SIDE_CHANNEL_PORT=5659 \
  $VLLM serve $MODEL --port 8200 $DSV4_ARGS \
  --kv-transfer-config "$KV_D" > "$LOGD/d.log" 2>&1 &

echo "waiting prefill(8100)..."; wait_server 8100 || { echo "P failed"; exit 1; }
echo "waiting decode(8200)...";  wait_server 8200 || { echo "D failed"; exit 1; }

echo "########## PROXY :8192 ##########"
$PYDIR/bin/python $RUN/toy_proxy_server.py --port 8192 \
  --prefiller-hosts 127.0.0.1 --prefiller-ports 8100 \
  --decoder-hosts 127.0.0.1 --decoder-ports 8200 > "$LOGD/proxy.log" 2>&1 &
sleep 8
curl --noproxy '*' -s 127.0.0.1:8192/v1/completions >/dev/null 2>&1
echo "UP: proxy 8192 -> P 8100 / D 8200 (HiSparse ON=$ON). logs in $LOGD"
wait
