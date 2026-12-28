#!/bin/bash
# Launch P/D DSv4-Flash-FP8 1P1D on the 8xH20 box (store assumed up).
#   ON=1 adds HiSparseConnector(host_pool_gib=256) to D's MultiConnector;
#   P_ON=1 adds it to P's as well.
# Starts only D (P assumed up); used to stagger host-pool pinning.
set -u
ON=${ON:-0}
P_ON=${P_ON:-0}
# Each HiSparse instance backs its host pool with a /dev/shm mmap (~1.07x the
# pool); two 256 GiB pools exceed this box's 494 GB /dev/shm.
P_POOL_GIB=${P_POOL_GIB:-128}
MAXLEN=${MAXLEN:-65536}
RUN=/dockerdata/hisparse_run
MODEL=/dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17
PYDIR=/dockerdata/.vllm_hisparse
VLLM=$PYDIR/bin/vllm
TAG=on$([ "$ON" = 1 ] && echo 1 || echo 0)$([ "$P_ON" = 1 ] && echo _p1)
LOGD=$RUN/logs_$TAG
mkdir -p "$LOGD"

export LD_LIBRARY_PATH=/dockerdata/hisparse_run/lib:${LD_LIBRARY_PATH:-}
export PATH=/dockerdata/hisparse_run/gccshim:$PATH
export DG_JIT_CACHE_DIR=/dockerdata/hisparse_run/dg_cache
export DG_CACHE_DIR=/dockerdata/hisparse_run/dg_cache
export FLASHINFER_WORKSPACE=/dockerdata/hisparse_run/fi_workspace
export FLASHINFER_JIT_VERBOSE=0
export HF_HUB_OFFLINE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export UCX_NET_DEVICES=all
export MOONCAKE_CONFIG_PATH=$RUN/mooncake_config.json
export MOONCAKE_PREFERRED_SEGMENT=127.0.0.1:50052

# The sgl-project FP8 checkpoint stores FP8 block experts and an unquantized
# BF16 wo_a (its index lists wo_a.scale entries that no shard contains).
HF_OVERRIDES=$(cat $RUN/hf_overrides.json)
DSV4_ARGS=(--trust-remote-code --tokenizer-mode deepseek_v4
  --hf-overrides "$HF_OVERRIDES"
  --linear-backend triton --moe-backend deep_gemm --kv-cache-dtype fp8
  --enforce-eager --tensor-parallel-size 4 --enable-expert-parallel
  --gpu-memory-utilization 0.9 --max-model-len "$MAXLEN" --block-size 256)

HISPARSE_SUB='{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":256}}'
if [ "$ON" = 1 ]; then
  KV_D="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_consumer\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_consumer\"},{\"kv_connector\":\"MooncakeStoreConnector\",\"kv_role\":\"kv_consumer\"},$HISPARSE_SUB]}}"
else
  KV_D="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_consumer\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_consumer\"},{\"kv_connector\":\"MooncakeStoreConnector\",\"kv_role\":\"kv_consumer\"}]}}"
fi
if [ "$P_ON" = 1 ]; then
  HISPARSE_SUB_P="{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":$P_POOL_GIB}}"
  KV_P="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"MooncakeStoreConnector\",\"kv_role\":\"kv_both\"},{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_producer\"},$HISPARSE_SUB_P]}}"
else
  KV_P='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
fi

wait_server() { timeout 3600 bash -c "until curl --noproxy '*' -s 127.0.0.1:$1/v1/completions >/dev/null 2>&1; do sleep 5; done"; }

env CUDA_VISIBLE_DEVICES=4,5,6,7 VLLM_NIXL_SIDE_CHANNEL_PORT=5659 \
  $VLLM serve $MODEL --port 8200 "${DSV4_ARGS[@]}" --kv-transfer-config "$KV_D" > $LOGD/d.log 2>&1 &
wait
