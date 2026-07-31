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
export PATH=/project/peilab/mijiazhi/.conda/envs/ye_vllm/bin:$PATH
cd /project/peilab/mijiazhi/vllm-unified-memory-pool/.sisyphus/test
pkill -9 -f "vllm serve"; sleep 15; nvidia-smi

PROF=/project/peilab/mijiazhi/vllm-unified-memory-pool/.sisyphus/test/torch_profiles/$(date +%Y%m%d_%H%M%S)_64k_bs4

DATA_DIR=/project/peilab/mijiazhi/longbench_dl/data \
OUTPUT_DIR=/project/peilab/mijiazhi/vllm-unified-memory-pool/.sisyphus/test/unified_kv_remote_stats \
TORCH_PROFILER_DIR=$PROF \
ENABLE_PROFILE_decode=1 \
DECODE_PROFILER_CONFIG='{"profiler":"torch","torch_profiler_dir":"'"$PROF"'/decode","torch_profiler_with_stack":true,"torch_profiler_record_shapes":true,"torch_profiler_use_gzip":true,"torch_profiler_dump_cuda_time_total":true,"ignore_frontend":true,"delay_iterations":300,"max_iterations":20}' \
GPU_MEMORY_UTIL_PREFILL=0.85 \
CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-jmiad \
CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log-jmiad \
HF_HOME=/project/peilab/mijiazhi/huggingface \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_DISABLE_COMPILE_CACHE=1 \
LSERVE_TORCH_COMPILE_SM_CARVEOUT=4 LSERVE_TORCH_COMPILE_GEMM_MODE=tma \
DYNAMIC_SPARSE_TOKEN_BUDGET=4096 \
LONGBENCH_TASK=narrativeqa \
LONGBENCH_DATA_FRACTION=1 \
LONGBENCH_MIN_PROMPT_TOKENS=55000 \
LONGBENCH_FORCE_MAX_TOKENS=512 \
LSERVE_UNIFIED_KV_LRU_INSTALL_MODE=thread LSERVE_UNIFIED_KV_LRU_THREAD_FUSED=1 \
LSERVE_UNIFIED_KV_PK_FETCH_OVERLAP=1 LSERVE_UNIFIED_KV_PK_FETCH_NOSYNC=1 \
RUN_BASELINE=0 RUN_ID=len64k_bs4_trace \
MAX_NUM_BATCHED_TOKENS=65536 MAX_MODEL_LEN=65536 \
LSERVE_TMA_FETCH_NUM_SMS=4 \
SYNC_REQUESTS=0 \
CLIENT_CONCURRENCY=8 \
MAX_NUM_SEQS=4 \
LSERVE_UNIFIED_KV_PK_LAUNCH_AFTER_PREFILL=0 \
bash submit_lserve_unified_longbench.sh 2>&1 | tee /project/peilab/mijiazhi/len64k_bs4_trace.log
```
