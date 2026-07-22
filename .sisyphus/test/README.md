# LServe Unified KV — 运行说明

## 跑之前（每个新终端先执行一次）

```bash
export PATH=/project/peilab/mijiazhi/.conda/envs/ye_vllm/bin:$PATH
cd /project/peilab/mijiazhi/vllm-unified-memory-pool/.sisyphus/test
```

---

## 1. 普通跑（不抓 trace）

```bash
DATA_DIR=/project/peilab/mijiazhi/longbench_dl/data \
OUTPUT_DIR=/project/peilab/mijiazhi/vllm-unified-memory-pool/.sisyphus/test/unified_kv_remote_stats \
ENABLE_PROFILE_decode=0 \
CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-jmiad \
CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log-jmiad \
HF_HOME=/project/peilab/mijiazhi/huggingface \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
VLLM_DISABLE_COMPILE_CACHE=1 \
LSERVE_TORCH_COMPILE_SM_CARVEOUT=4 \
LSERVE_TORCH_COMPILE_GEMM_MODE=tma \
DYNAMIC_SPARSE_TOKEN_BUDGET=512 \
LONGBENCH_DATA_FRACTION=0.02 \
LSERVE_UNIFIED_KV_LRU_INSTALL_MODE=thread \
LSERVE_UNIFIED_KV_LRU_THREAD_FUSED=1 \
LSERVE_UNIFIED_KV_PK_FETCH_OVERLAP=1 \
LSERVE_UNIFIED_KV_PK_FETCH_NOSYNC=1 \
RUN_BASELINE=0 \
RUN_ID=normal_run \
MAX_NUM_BATCHED_TOKENS=32768 \
MAX_MODEL_LEN=16384 \
LSERVE_TMA_FETCH_NUM_SMS=4 \
SYNC_REQUESTS=0 \
CLIENT_CONCURRENCY=4 \
MAX_NUM_SEQS=4 \
LSERVE_UNIFIED_KV_PK_LAUNCH_AFTER_PREFILL=0 \
bash submit_lserve_unified_longbench.sh 2>&1 | tee /project/peilab/mijiazhi/normal_run.log
```

---

## 2. 跑 trace（抓 torch profiler）

```bash
PROF=/project/peilab/mijiazhi/vllm-unified-memory-pool/.sisyphus/test/torch_profiles/$(date +%Y%m%d_%H%M%S)_nosync

DATA_DIR=/project/peilab/mijiazhi/longbench_dl/data \
OUTPUT_DIR=/project/peilab/mijiazhi/vllm-unified-memory-pool/.sisyphus/test/unified_kv_remote_stats \
TORCH_PROFILER_DIR=$PROF \
ENABLE_PROFILE_decode=1 \
CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-jmiad \
CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log-jmiad \
HF_HOME=/project/peilab/mijiazhi/huggingface \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
VLLM_DISABLE_COMPILE_CACHE=1 \
LSERVE_TORCH_COMPILE_SM_CARVEOUT=4 \
LSERVE_TORCH_COMPILE_GEMM_MODE=tma \
DYNAMIC_SPARSE_TOKEN_BUDGET=512 \
LONGBENCH_DATA_FRACTION=0.02 \
LSERVE_UNIFIED_KV_LRU_INSTALL_MODE=thread \
LSERVE_UNIFIED_KV_LRU_THREAD_FUSED=1 \
LSERVE_UNIFIED_KV_PK_FETCH_OVERLAP=1 \
LSERVE_UNIFIED_KV_PK_FETCH_NOSYNC=1 \
RUN_BASELINE=0 \
RUN_ID=nosync_trace \
MAX_NUM_BATCHED_TOKENS=32768 \
MAX_MODEL_LEN=16384 \
LSERVE_TMA_FETCH_NUM_SMS=4 \
SYNC_REQUESTS=0 \
CLIENT_CONCURRENCY=4 \
MAX_NUM_SEQS=4 \
LSERVE_UNIFIED_KV_PK_LAUNCH_AFTER_PREFILL=0 \
bash submit_lserve_unified_longbench.sh 2>&1 | tee /project/peilab/mijiazhi/nosync_trace.log
```

> 普通跑与 trace 跑的唯一区别：trace 版多了 `PROF` 变量、`TORCH_PROFILER_DIR=$PROF`，并把 `ENABLE_PROFILE_decode` 设为 `1`。trace 结果写在 `$PROF` 目录下。
