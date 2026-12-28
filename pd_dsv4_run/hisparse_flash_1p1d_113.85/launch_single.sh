#!/bin/bash
# Single-instance DSv4-Flash-FP8 TP4 (no P/D, no store) to validate HiSparse alone.
# Usage: HS=0|1 GPUS=0,1,2,3 PORT=8300 MAXLEN=65536 ./launch_single.sh
set -u
HS=${HS:-1}
GPUS=${GPUS:-4,5,6,7}
PORT=${PORT:-8300}
MAXLEN=${MAXLEN:-65536}
RUN=/dockerdata/hisparse_run
MODEL=/dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17
PYDIR=/dockerdata/.vllm_hisparse
LOGD=$RUN/logs_single_hs$HS
mkdir -p "$LOGD"

export LD_LIBRARY_PATH=/dockerdata/hisparse_run/lib:${LD_LIBRARY_PATH:-}
export PATH=/dockerdata/hisparse_run/gccshim:$PATH
export DG_JIT_CACHE_DIR=/dockerdata/hisparse_run/dg_cache
export DG_CACHE_DIR=/dockerdata/hisparse_run/dg_cache
export HF_HUB_OFFLINE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn

HF_OVERRIDES=$(cat $RUN/hf_overrides.json)
ARGS=(--trust-remote-code --tokenizer-mode deepseek_v4
  --hf-overrides "$HF_OVERRIDES"
  --linear-backend triton --moe-backend deep_gemm --kv-cache-dtype fp8
  --enforce-eager --tensor-parallel-size 4 --enable-expert-parallel
  --gpu-memory-utilization 0.9 --max-model-len "$MAXLEN" --block-size 256
  --port "$PORT")
if [ "$HS" = 1 ]; then
  ARGS+=(--kv-transfer-config
    '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":256}}')
fi

CUDA_VISIBLE_DEVICES=$GPUS exec $PYDIR/bin/vllm serve $MODEL "${ARGS[@]}" > $LOGD/serve.log 2>&1
