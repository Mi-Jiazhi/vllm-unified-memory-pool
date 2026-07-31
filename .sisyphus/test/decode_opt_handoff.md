# LServe Decode 优化 — 交接说明

> 本文档用于换新 AI 窗口时快速交接。记录当前状况、本轮结论、以及普通跑/trace 命令。

## 0. 一句话背景

优化 LServe Unified-KV **decode 路径**。decode 是 **launch-bound**(CPU ~145µs/step > GPU 忙 ~56µs),目标是减小 GPU bubble / 每步 CPU 时间。P/D 分离:prefill=GPU0,decode=GPU1,2 卡 + proxy。模型 `gradientai/Llama-3-8B-Instruct-Gradient-1048k`。

## 1. 当前代码状态(重要)

**所有本轮的 C++ 改动都已回退,代码是干净的原始状态。**
- `Lserve/omniserve/kernels/csrc/fused_attention/fused_attention_fine_grained/sparse_attention/fused_attention.cpp` 第 401-417 行:multi-block 路径仍是原始的 **4 个 `torch::zeros`** 现场分配。
- `vllm/v1/attention/backends/lserve.py`:`forward` 里有 `_cast_reuse` helper(输入 Q/K/V fp16 转换用它,已在),输出回转 `result = result.to(orig_dtype)`(10102/10153)未改。

## 2. 本轮关键结论(供下一步参考)

### 2.1 batch 4 + 64k 怎么调出来(已验证)
- **根因**:64k 下 decode batch 卡在 2,是因为 prefill 的 `GPU_MEMORY_UTIL_PREFILL` 默认 **0.45**,装不下多条 64k 的权威 KV(Unified-KV 里 prefill 要为每个在解码的请求保留 KV)。
- **解法**:`GPU_MEMORY_UTIL_PREFILL=0.85` → prefill 能同时 hold 4+ 条 → decode 稳定 batch 4。
- 诊断:decode `Waiting:0`(被饿)+ prefill `Running:0/Waiting:N/KV~74%`(装满)。
- 请求长度 = min(文档 token, MAX_MODEL_LEN),不补长;要 64k 用 `narrativeqa` + `MIN_PROMPT_TOKENS` 卡长度。`MIN_PROMPT_TOKENS=55000`≈27 条(撑 batch4);63000≈9 条。
- 「64k + batch4」能同时要,但「再要请求数很少」不行(供给不足 batch 掉回 2)。

### 2.2 trace 抓法(已跑通,小而全)
- profiler 是 `/start_profile`→跑→`/stop_profile` **全程连续录**,窗口大会几 GB、flush 超 `VLLM_PROFILE_STOP_TIMEOUT=1800` 被杀 → trace 丢。
- 用 `DECODE_PROFILER_CONFIG` 覆盖,加 **`delay_iterations`(跳过 ramp)+ `max_iterations`(只录 N 步自动停)**;`with_stack/record_shapes` 保持 true(否则丢 CPU 算子调用栈,定位不到 `.to()`)。见下方 trace 命令。
- 实现在 `vllm/profiler/wrapper.py`(`max_iterations` 录满自停、`delay_iterations` 延迟启动)。

### 2.3 发现的优化点(本轮验证过思路,代码已回退)
1. **multi-block scratch 每步重分配 4 个 buffer**:budget≥`multiblock_switch(2048)` 时进多块路径,`fused_attention.cpp:407-412` 每次 attention 现场 `torch::zeros` 4 个 buffer(`partial_out/sum/max/block_counter`)。budget=4096 会触发,budget=512 不会("原来没有 zero")。
   - trace 实测:一次 `single_query_attention` ~53µs CPU 里,真 attention 只 ~12µs,**~40µs 是清零+分配+launch stall**。
   - **候选改法 A**:4 个 buffer 改成 `static` 持久复用(empty 只在形状变时,泄漏指针避免退出崩溃)→ 去掉每步分配(消 allocator 锁 stall)。
   - **候选改法 B**(更狠):读过归约 kernel `decoderMaskedMultiheadAttentionTemplate.hpp:3260-3335`,确认 `partial_out/sum/max` **归约只读 `tidx/oo < gridDim.z`(写过的槽),不读未初始化槽 → 不用预清零**;只有 `block_counter`(原子计数器)需清零(且 kernel 末尾 3400 会自重置)。→ **4 个 zero_ 可减到 1 个**,消掉 3 个大 fill kernel + launch。
   - **状态:A+B 都试写过,但已回退。需要重编 kernel 验证。正确性验证方法见 §5。**
2. **输出回转 `.to()`**:`forward` 里 `result = result.to(orig_dtype)`(fp16→bf16,因 kernel 只支持 fp16)每步新分配。当 `output is not None`(decode 常态),下面 `output.copy_(result)` **本身会做 dtype 转换**,所以那句 `.to()` 多余,可删。
3. **CUDA graph**:主 decode 路径 `lserve.py:2495` 声明 `AttentionCGSupport.NEVER`(host 编排的 pk_fetch 有 D2H→CPU→H2D 往返,graph 录不了)。selector-postprocess 已用手写 graph(`lserve.py:7228`)。要上 graph 得先:消每步分配(复用)、固定 grid、把 host 往返挪出捕获区。近期可行是 **piecewise graph** 包纯 GPU 段。

## 3. 重编 kernel(改了 C++ 才需要)

```bash
# 必须在 GPU 节点
module load cuda12.2/toolkit/12.2.2
export TORCH_CUDA_ARCH_LIST="9.0"
cd /project/peilab/mijiazhi/vllm-unified-memory-pool/Lserve/omniserve/kernels
/project/peilab/mijiazhi/.conda/envs/ye_vllm/bin/python setup.py clean --all
rm -rf build
/project/peilab/mijiazhi/.conda/envs/ye_vllm/bin/python setup.py install
pkill -9 -f "vllm serve"   # 重启服务加载新 .so
```
验证装上:`python -c "import torch, omniserve_backend.fused_attention_fine_grained_sparse as m; print(m.__file__)"`(必须先 import torch,否则 `libc10.so` 报错)。

## 4. 普通跑命令(不抓 trace,64k + batch4)

```bash
export PATH=/project/peilab/mijiazhi/.conda/envs/ye_vllm/bin:$PATH
cd /project/peilab/mijiazhi/vllm-unified-memory-pool/.sisyphus/test
pkill -9 -f "vllm serve"; sleep 15; nvidia-smi

DATA_DIR=/project/peilab/mijiazhi/longbench_dl/data \
OUTPUT_DIR=/project/peilab/mijiazhi/vllm-unified-memory-pool/.sisyphus/test/unified_kv_remote_stats \
ENABLE_PROFILE_decode=0 \
GPU_MEMORY_UTIL_PREFILL=0.85 \
CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-jmiad CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log-jmiad \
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
RUN_BASELINE=0 RUN_ID=normal_64k_bs4 \
MAX_NUM_BATCHED_TOKENS=65536 MAX_MODEL_LEN=65536 \
LSERVE_TMA_FETCH_NUM_SMS=4 \
SYNC_REQUESTS=0 CLIENT_CONCURRENCY=8 MAX_NUM_SEQS=4 \
LSERVE_UNIFIED_KV_PK_LAUNCH_AFTER_PREFILL=0 \
bash submit_lserve_unified_longbench.sh 2>&1 | tee /project/peilab/mijiazhi/normal_64k_bs4.log
```
盯 batch(另开终端):
```bash
tail -F /project/peilab/mijiazhi/vllm-unified-memory-pool/.sisyphus/test/unified_kv_remote_stats/normal_64k_bs4/unified/decode.log | grep --line-buffered -oE "Running: [0-9]+ reqs"
```

## 5. Trace 命令(64k + batch4,小 trace,CPU 栈全在)

与普通跑只差 3 行:`TORCH_PROFILER_DIR` / `ENABLE_PROFILE_decode=1` / `DECODE_PROFILER_CONFIG`。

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
CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-jmiad CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log-jmiad \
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
SYNC_REQUESTS=0 CLIENT_CONCURRENCY=8 MAX_NUM_SEQS=4 \
LSERVE_UNIFIED_KV_PK_LAUNCH_AFTER_PREFILL=0 \
bash submit_lserve_unified_longbench.sh 2>&1 | tee /project/peilab/mijiazhi/len64k_bs4_trace.log
```
拿 trace:
```bash
P=$(ls -dt /project/peilab/mijiazhi/vllm-unified-memory-pool/.sisyphus/test/torch_profiles/*_64k_bs4/ | head -1)
ls -laR "$P/decode/"    # rank0.*.pt.trace.json.gz(几十 MB)拖进 https://ui.perfetto.dev
# 文字算子表:$P/decode/profiler_out_0.txt
```
- 看到 `Starting profiler after delay` → `Max profiling iterations reached` 即 profiler 正常自停;出现 `Max...reached` + `.json.gz` 后可 `pkill -9 -f "vllm serve"` 收工。
- 若录到的 20 步 batch 不是 4 → `delay_iterations` 调大(500)重跑。

日志路径通式:`OUTPUT_DIR/<RUN_ID>/unified/{decode,prefill,longbench}.log`,预测在 `.../unified/pred/Llama-3-8B-Instruct-Gradient-1048k/narrativeqa-unified_kv_unified.jsonl`。

## 6. 正确性验证方法(改了 kernel 数值语义时用)

思路:同确定性配置(`SYNC_REQUESTS=1 CLIENT_CONCURRENCY=1`、**不带 `LONGBENCH_FORCE_MAX_TOKENS`** 跑真实答案、budget=4096 保证走多块)下,**改前跑一份基准预测,改后跑一份,`diff` 两份 jsonl,必须一致**。§2.3 改法 B 是真语义改动(跳过清零),务必这样验;改法 A(仅复用+保留清零)是逐位一致的安全改动。**顺序:先跑基准 → 再重编 → 再跑测试**(别先重编,否则基准的 .so 被覆盖)。

## 7. 下一步建议(优先级)

1. 先把 §2.3 改法 A+B(scratch 复用 + 免清零 partial,只留 block_counter)重新做上,按 §6 验证 diff 一致,看 trace 里 `aten::zero_` 4→1、attention 段 CPU 时间下降。
2. 再考虑 §2.3.2 的 `.to()` 输出回转删除(当 `output is not None`)。
3. 长远:piecewise CUDA graph 包纯 GPU 段(需先把上面这些分配都消掉、地址稳定)。

相关 memory:`lserve-64k-decode-batch-prefill-mem`、`lserve-decode-torch-profiler-trace-size`、`lserve-lru-install-modes`、`superpod-vllm-setup`。
