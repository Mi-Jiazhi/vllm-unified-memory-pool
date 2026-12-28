# 实施计划：Decode TP Batch-Split Indexer（`p2p_allgather_topk`）与 `MTP=1` 低延迟 SLA 帕累托验证

- **文档日期**：2026-11-27
- **前置分析文档**：[`ANALYSIS_decode_dp_vs_tp_hisparse_ukv_20261127.md`](ANALYSIS_decode_dp_vs_tp_hisparse_ukv_20261127.md)
- **目标代码工作树与部署树**：
  - UKV / Base3 开发树：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`，当前 `HEAD: 4e286b5221`；同步部署树 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` + `_ext`）
  - HiSparse 对照树：`/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull`（如需公平对比，可同步评估或对照 `PrefillRowShard` 思路）
- **核心目标**：
  1. **WP1（核心编码）**：消除 Decode TP 下 `DeepseekV32Indexer` 的全副本 `TP×` 重复计算，实现兼容 Full CUDA Graph、MTP（`next_n >= 1`）与 Route 2 NVLS 硬件组播的 **Decode Batch-Split Indexer + NVLS `p2p_allgather_topk`**；
  2. **WP2（16 卡门控与定批 A/B）**：验证 4-DP 精度（算术 + 10K 针检索 100% PASS）、Full CUDA Graph 0 崩溃、`torch.profiler` 确认 Indexer 耗时下降至 `~1/TP`，并在 `DeepSeek-V3.2`（61L, 原生 `MTP=1`）与 `GLM-5.1`（78L, `No-MTP` & `MTP=1`）的 `72K / 128K / 192K` 固定 `bs` 曲线上量化延迟与吞吐收益；
  3. **WP3（论文标准 SLA 帕累托与 64 卡在线验证）**：完整绘制 `Base3 TP4` / `HiSparse TP8` / `HiSparse DP8` / `UKV TP4 (+ Batch-Split Indexer)` 四线 Pareto 前沿，用 **SemiAnalysis InferenceX (`28.6 ms` = `35 tok/s/user`)** 与 **MLPerf Interactive (`15 / 30 / 40 ms`)** 标准线验证黄金区间全面领先，并在 64 卡 `4P4D` AgentX 上补齐对应 SLA Goodput / Attainment 数据。

---

## 1. 背景与设计约束

### 1.1 为什么要做 Decode Batch-Split Indexer？
1. 当前 `DeepseekV32Indexer`（`vllm/models/deepseek_v32/nvidia/attention.py:52-75`）对投影层和 64/32 个索引头采用全卡副本执行（`ReplicatedLinear` + `disable_tp=True`）。在 `H20-3e`（FP8 算力 `296 TFLOPS`、HBM `4.8 TB/s`，拐点 `61.7 FLOP/Byte`）上，Indexer 的计算访存比高达 `124.1 FLOP/Byte`（严格算力受限），在长上下文（`72K–192K+`）下随 `bs × L` 线性膨胀。
2. 现有 `nvls_skip_slave_indexer`（`vllm/model_executor/layers/sparse_attn_indexer.py:784-925`）仅让 `TP0` 独算全批后通过 `p2p_broadcast_topk` 广播给 `TP1..3`，省了从卡功耗但**关键路径仍由 `TP0` 承担 `100%` 计算量**。
3. 升级为 **TP 组内按请求均分切片 + 对称 `p2p_allgather_topk`** 后：
   - 在 `PP2×TP4`（每微批次 `bs/2` × `TP4` 切分）下，单步关键路径 Indexer 计算量降至 \(\lceil \text{bs}/8 \rceil\)，与 `PP1×DP8` 完全对齐，**延迟交叉点 \(\text{bs}^*\) 彻底与上下文长度 \(L\) 解耦**；
   - 单卡本地行数缩小 `4×`，使 `bs` 放大 `4×` 后仍能命中高速 `cooperative_topk`（`num_rows <= 32` 约束自动扩展至全局微批 `128` 行，尤其利好 `MTP=1/2`）；
   - 四张 TP 卡拿到的 `topk_indices` 仍保持**逐比特完全一致**，无损保留 Route 2 NVLS 硬件组播 `~100%` 命中率。

### 1.2 硬性工程约束（不可违背）
- **100% 兼容 Full CUDA Graph（`FULL_AND_PIECEWISE` 与 `UNIFIED_KV_FULL_STEP_GRAPH=1`）**：所有切片边界、工作区地址、通信缓冲地址必须在图捕获时完全静态化，禁止图内动态 `torch.empty` 或变长 `all_gatherv`。
- **小批不倒退（门限控制）**：当微批请求数 `batch_size < min_batch`（默认 `min_batch = tp_size`，例如 `TP4` 时 `batch_size < 4`；若 `batch_size == 2..3` 也可按 `min(batch_size, tp_size)` 切分，但 `batch_size == 1` 必须跳过切分直接走原路径），避免 `bs = 1` 白加同步屏障。
- **支持 `No-MTP` (`next_n = 1`) 与 `MTP` (`next_n = 2, 3`)**：切分粒度必须以**请求（`batch_size`）**为单位（不是随意在一条请求的 `next_n` 个草稿 token 中间劈开），确保 `seq_lens` 形状 `(local_B, next_n)` 与 `block_table` 形状 `(local_B, max_blocks)` 对齐且满足 `fp8_fp4_paged_mqa_logits` 约束。
- **同时兼容 `UKV=1`（NVLS 通道）与 `UKV=0`（`Base3 TP4` 对照组）**：通过独立环境变量 `VLLM_INDEXER_TP_DECODE_BATCH_SPLIT=1`（或 `UNIFIED_KV_INDEXER_BATCH_SPLIT=1`）统一控制；当 `nvls_p2p_bcast` 通道就绪时走超低延迟 NVLS `multimem.st` AllGather（`~3–5 μs/层`），未就绪时回退到 `tp_group.all_gather` / PyNCCL（图安全静态缓冲版本），确保 `Base3 TP4` 也能公平开启做对照。
- **绝不触碰历史归档目录**：所有改动仅在 `/dockerdata/wt-ukv-glm51-dp4` 开发，同步编译至独立部署树（或确认增量备份后再更新 `trees/kc1_glm_p16_dp4`）。

---

## 2. WP1：Decode Batch-Split Indexer 详细代码改造方案

### 2.1 环境变量与配置开关
- **文件**：`/dockerdata/wt-ukv-glm51-dp4/vllm/v1/unified_kv/config.py`（及 `vllm/envs.py`）
- **新增开关**：
  - `UNIFIED_KV_INDEXER_BATCH_SPLIT`（默认 `0`，开关门控，方便 1-bit A/B 消融）
  - `UNIFIED_KV_INDEXER_BATCH_SPLIT_MIN_REQS`（默认 `2`，当微批 `batch_size >= min_reqs` 且 `tp_size > 1` 时启用切片；`batch_size == 1` 自动回退原路径）
  - `UNIFIED_KV_INDEXER_SNAKE_ORDER`（默认 `0`，阶段 1.5 可选优化：在线变长请求按 `seq_len` 蛇形重排抗倾斜）

### 2.2 CUDA 扩展层：新增对称 NVLS/P2P `ukv_p2p_allgather_i32`
- **文件**：`/dockerdata/wt-ukv-glm51-dp4/csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`（紧邻现有 `ukv_p2p_bcast_i32`，行 `10160–10260` 与 pybind 行 `15673`）
- **现有基础**：`UkvP2pBcastRegion` 已包含同步计数与双/多槽控制区；`_setup_nvls_payload()` 已将 `mc_fd` 分发给所有 `world_size` 个 TP 秩。
- **改造内容**：
  1. 在 `nvls_p2p_bcast.py` 的 `ensure_nvls_p2p_bcast()` 与 `_setup_nvls_payload()` 中：
     - 让 **全部 `rank = 0..world_size-1`** 都映射 `mc_payload_ptr`（原实现仅 rank 0 映射 `mc_payload_ptr`，其余秩只映射到 `local_payload_ptr`；实际上所有秩都已收到 `mc_fd`，只需在非 0 秩同样调用 `ext.nvls_map_multicast(mc_obj_id, ...)`）；
     - 让 **全部 `rank = 0..world_size-1`** 互相 `open_region` 获得全互联的 `peer_ptrs[0..world_size-1]`（用于轻量 4-GPU 到达/完成屏障）。
  2. 在 `unified_kv_peer_fetch.cu` 新增对称内联核函数与绑定 `p2p_allgather_i32`:
     ```cpp
     void ukv_p2p_allgather_i32(
         const torch::Tensor& full_tensor,  // [total_rows, topk], int32 contiguous
         int64_t local_elem_offset,         // rank r's start offset in int32 elems
         int64_t local_elem_count,          // rank r's valid elems (0 if idle rank)
         int64_t rank, int64_t world_size,
         int64_t local_ptr,
         const std::vector<int64_t>& peer_ptrs,
         int64_t mc_payload_ptr,
         int64_t local_payload_ptr,
         bool use_pdl);
     ```
     - **内核执行流程（单 kernel 完成，无需多次启动）**：
       - **Phase 0（槽位回收等待）**：取环形槽 `slot = step & (UKV_P2P_BCAST_NVLS_SLOTS - 1)`，等待所有 peer 上一轮该槽读完（`peer_done >= step - SLOTS`）；
       - **Phase 1（写入本地分片）**：若 `local_elem_count > 0`，rank `r` 将 `full_tensor[local_elem_offset : +local_elem_count]` 按 `uint4` 向量化写入：
         - NVLS 模式：直接 `multimem.st` 写入 `mc_payload_ptr + slot * MAX_ELEMS + local_elem_offset`（一次写入同时落盘 4 卡 HBM）；
         - Unicast P2P 回退模式：写入其余 `world_size - 1` 张卡的 `peer->slots[slot] + local_elem_offset`；
       - **Phase 2（4 卡释放/获取屏障）**：本地全部 CTA 完成后，向所有 peer 的 `ready_seq[rank]` 执行 `release_store(step)`，并轮询本地 `ready_seq[0..world_size-1] >= step`；
       - **Phase 3（拉回远端分片）**：各 CTA 将 `local_payload_ptr + slot * MAX_ELEMS` 中**除自己分片外**的 `[0 : local_elem_offset)` 与 `[local_elem_offset + local_elem_count : total_elems)` 向量化拷贝回 `full_tensor`；最后全部 CTA 完成后释放 `done_seq[rank] = step`。
     - **性能预期**：`bs=24, K=2048` 仅 `192 KB`，单卡仅写 `48 KB`（`multimem.st`），单层耗时约 **`3–5 μs`**（61 层合计 `~0.25 ms`，78 层合计 `~0.35 ms`），且全静态地址 100% 兼容 Full CUDA Graph。
     - **回退路径**：当 `mc_payload_ptr == 0` 且无 P2P 时（如 `Base3` 未启用 NVLS IPC），在 `nvls_p2p_bcast.py` 中提供 `allgather_topk()` 封装，自动回退至预分配静态缓冲的 `pynccl_comm.all_gather`（`bs` 对齐 `pad_slice = ceil(total_rows / tp_size)` 后切回 `[:total_rows]`）。

### 2.3 元数据构建层：本地切片 `schedule_metadata`
- **文件**：`/dockerdata/wt-ukv-glm51-dp4/vllm/v1/attention/backends/mla/indexer.py`
- **现状分析**：
  - 行 `572`（常规构建）与行 `885`（Full CUDA Graph 步前重放 `replay_decode_metadata`）目前对全量 `seq_lens[:batch_size]` 调用 `get_paged_mqa_logits_metadata(seq_lens, ...)` 写入 `self.scheduler_metadata_buffer`。
- **改造内容**：
  1. 封装统一的静态分片计算函数 `compute_decode_tp_shard(batch_size: int, rank: int, world_size: int, min_reqs: int) -> tuple[int, int]`：
     ```python
     # 返回 (req_start, req_end)，满足 sum(end - start) == batch_size，
     # 前 rem = batch_size % world_size 个秩分 base + 1 条，其余分 base 条。
     # 例：bs=12, TP4 -> [0:3], [3:6], [6:9], [9:12]
     # 例：bs=2,  TP4 -> [0:1], [1:2], [2:2], [2:2]
     ```
     - 对每一个固定的 CUDA Graph 捕获 `batch_size`，`(req_start, req_end)` 是**纯编译期常量**，完全满足 CUDA Graph 静态化要求！
  2. 在 `DeepseekV32IndexerMetadata`（`indexer.py:206-225`）中记录 `shard_req_start: int`、`shard_req_end: int`（或独立 `local_schedule_metadata` 缓冲，避免破坏非切片路径）。
  3. 在行 `572` 与行 `885`（**两处都要改！尤其是行 `885` 的 CUDA Graph 步前 replay 路径**）：
     - 当启用 Batch-Split 且 `req_end > req_start` 时，仅对本地切片 `seq_lens[req_start:req_end]` 调用 `get_paged_mqa_logits_metadata(...)` 填入 `self.scheduler_metadata_buffer`；
     - 当 `req_end == req_start`（例如 `bs = 2, TP4` 的 rank 2/3）时，跳过计算，只参与后续 `p2p_allgather_topk` 屏障接收结果。

### 2.4 Indexer 执行层：切片调用 `fp8_fp4_paged_mqa_logits` + `cooperative_topk` + `p2p_allgather_topk`
- **文件**：`/dockerdata/wt-ukv-glm51-dp4/vllm/model_executor/layers/sparse_attn_indexer.py`（行 `755–930`）
- **改造内容**：
  1. 计算本秩的请求切片 `[req_start : req_end]` 及对应的 token 行切片：
     `tok_start = req_start * next_n`，`tok_end = req_end * next_n`（`local_B = req_end - req_start`，`local_rows = tok_end - tok_start`）。
  2. 在 `decode_topk()` 内：
     - **若启用 Batch-Split**：
       - **切记关闭 `nvls_skip_slave`**（因为现在 4 张卡各算 1/4，不再由 rank 0 独算！）；
       - 若 `local_rows > 0`：
         - 对 `padded_q_quant_cast[req_start:req_end]`、`padded_q_scale[req_start:req_end]`（若非 None）、`weights[tok_start:tok_end]`、`seq_lens[req_start:req_end]`、`decode_metadata.block_table[req_start:req_end]` 调用 `fp8_fp4_paged_mqa_logits(..., decode_metadata.schedule_metadata)`；
         - 输出写入本地目标切片 `local_topk_out = topk_indices[tok_start:tok_end]`（仍指向 `topk_indices_buffer` 原地切片，零额外拷贝）；
         - `use_cooperative_topk` 判断改为基于 `local_rows <= 32`（`TP4` 下全局微批高达 `128` 行仍命中高速 `cooperative_topk`！注意检查 `logits.stride(0) % 4 == 0` 对齐要求）；
       - 随后 4 张卡共同调用 **`p2p_allgather_topk(bcast_buf, tok_start * topk_tokens, local_rows * topk_tokens, tp_group)`**（当 `topk_indices` 非连续时先对齐至 `topk_indices_buffer[:num_padded_tokens]`）；
       - 同步完成后，4 张卡的 `topk_indices_buffer[:num_padded_tokens, :topk_tokens]` 内容**逐比特完全一致**，直接送入下游 `SparseMLAUnifiedKVDecoder`（含 NVLS 组播）或原生 `FlashMLA`。
  3. **检查 `use_decode_graph` 捕获张量签名**（`sparse_attn_indexer.py:928-965`）：
     - 确保 `req_start / req_end / tok_start / tok_end` 纳入 `LayoutGraphCache` 的 `scalars` 键，防止不同 `bs` 桶串图；
     - 若开启 `UNIFIED_KV_FULL_STEP_GRAPH=1`（全层单图），确认 `p2p_allgather_topk` 内无任何 `cudaStreamSynchronize` 或 host-device 隐式同步，且 `join_nvls_p2p_bcast` 路径在 Batch-Split 模式下无需 side-stream fork（因为 4 卡是对称 AllGather，所有卡都需等其余 3 卡到位后再进入 DPM）。

### 2.5 扩展编译与同步脚本
- 编译 `unified_kv_peer_fetch` 扩展（在 `/dockerdata/wt-ukv-glm51-dp4` 使用 `/dockerdata/ukv3m/venv_hk0118/bin/python`）并同步修改的 `.py` 与 `.so` 到 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` 和 `trees/kc1_glm_p16_dp4_ext`（及实验涉及的所有 GPU 节点，确保 MD5 全节点一致）。

---

## 3. WP2：门控验证与定批 A/B 实验计划（16 卡）

### 3.1 阶段 A：功能、精度与 CUDA Graph 单元测试（单机/双机 16 卡，~15 分钟）
1. **CUDA Kernel 独立单测**：编写微测试脚本验证 `ukv_p2p_allgather_i32` 在 `TP=4`、不同 `batch_size = 1, 2, 3, 4, 5, 7, 8, 12, 16, 24, 32, 48`、`next_n = 1, 2, 3`、以及 `CUDA Graph capture + 1000x replay` 下，4 卡输出张量与参考答案 `torch.equal` 100% 逐比特一致，并测量单次调用延迟（目标 `< 6 μs`）。
2. **端到端精度门控（DeepSeek-V3.2 61L）**：
   - 运行 `bench_fixed_bs_dsv32_1p1d.py --accuracy-check`（4-DP 算术 QA `19*27=513` + 4-DP `10K` 针检索 **8/8 PASS**）；
   - 开启 `UNIFIED_KV_NVLS_MULTICAST=1` 与 `UNIFIED_KV_INDEXER_BATCH_SPLIT=1`，核对日志确认：
     - `FULL` CUDA Graph 全部捕获成功（0 fallback）；
     - NVLS 硬件组播命中率仍维持 `~99–100%`（证明四卡 `topk_indices` 逐比特一致）。

### 3.2 阶段 B：Torch Profiler 归因验证（`DeepSeek-V3.2`, `72K` & `128K`, `bs=24/32`）
- 在同一对机器上对 `UKV TP4` 跑 `UNIFIED_KV_INDEXER_BATCH_SPLIT=0` vs `=1` 严格 A/B，采集 `with_stack=False` `torch.profiler`：
  - **验收指标 1**：`sm90_fp8_paged_mqa_logits` + `cooperative_topk` 合计每步耗时下降 **`65%–75%`**（接近 `1/4`）；
  - **验收指标 2**：新增 `ukv_p2p_allgather_i32` 通信耗时 **`≤ 0.5 ms/step`**；
  - **验收指标 3**：`bs=1` 无倒退（差值 `< 0.2 ms`）。

### 3.3 阶段 C：核心论文定批 Pareto 曲线补全（`72K` & `128K` & `192K`，`No-MTP` & `MTP=1`）

使用现有固定 `bs` 脚本，补齐以下三组高价值对照（均在模型原生上下文窗口内，零外推争议）：

| 实验组 | 模型 & 长度 | 解码模式 | 对比四线（单 D 8 卡） | 目标标准 SLA 切面 |
| :--- | :--- | :---: | :--- | :--- |
| **曲线组 1** | `DeepSeek-V3.2` (`128K`) | **`MTP = 1`** *(模型原生)* | `Base3 TP4 (+BSI)` / `HiSparse TP8` / `HiSparse DP8` / **`UKV TP4 (+BSI)`** | `15 / 20 / 25 / 28.6 / 30 ms` |
| **曲线组 2** | `GLM-5.1` (`128K` & `192K`) | **`No-MTP`** | `Base3 TP4 (+BSI)` / `HiSparse TP8` / `HiSparse DP8` / **`UKV TP4 (+BSI)`** | `28.6 / 30 / 35 / 40 ms` |
| **曲线组 3** | `GLM-5.1` (`128K`) | **`MTP = 1`**（及可选 `MTP = 2`） | `Base3 TP4 (+BSI)` / `HiSparse TP8` / `HiSparse DP8` / **`UKV TP4 (+BSI)`** | `15 / 20 / 25 / 28.6 / 30 ms` |

> *公平性纪律*：所有对比表中均大方展示 **`HiSparse DP8`**（绝不隐藏）；在 `TP` 内部 `Base3 TP4` 与 `UKV TP4` 同步开启 `Batch-Split Indexer`；并在评估时用统一脚本按 SemiAnalysis `28.6 ms` 与 MLPerf `15 / 30 / 40 ms` 切面自动输出各系统的 Goodput 与 Pareto 图。

---

## 4. WP3：64 卡 `4P4D` AgentX 在线验证（可选冲刺阶段）

完成 WP2 并锁定最优 `MTP=1` + `Batch-Split Indexer` 配置后，在 64 卡集群（`8×H20-3e × 8`）上运行 `P64 / P128 / P192 / P256` 在线 AgentX 压测：
1. 对比 **`UKV TP4 (+BSI, MTP=1)`** vs **`HiSparse D-DP8EP8 (MTP=1)`** vs **`Base3 TP4 (+BSI, MTP=1)`**；
2. 同时输出三类顶会标准图表：
   - **主图 1**：`ITL vs. 4D Throughput` 完整 Pareto 轨迹（标注 `20 / 25 / 28.6 / 30 ms` 垂直参考线）；
   - **主图 2**：`P64–P256` 逐请求联合 **SLO Attainment**（`ITL ≤ 28.6 ms ∧ TTFT ≤ 15 s` 达标率 ≥ 90% 的最大并发与 Goodput）；
   - **讨论图**：长尾 `P320` 宽松延迟档位下 `HiSparse D-DP8EP8` 反超边界 + 无 HiSparse `D-DP8EP8` 多小池装箱碎片分析（已于 2026-11-26 实测完毕归档）。

---

## 5. 新 Session 快速启动指引

新开 Session 时，直接从以下步骤开始即可：
1. 阅读本计划文件与前置分析 [`ANALYSIS_decode_dp_vs_tp_hisparse_ukv_20261127.md`](ANALYSIS_decode_dp_vs_tp_hisparse_ukv_20261127.md)；
2. 检查 `/dockerdata/wt-ukv-glm51-dp4` 中未提交的 `vllm/v1/core/sched/scheduler.py` 改动（确认是否需要保留或暂存），避免污染新提交；
3. 按 **§2.1 → §2.2 → §2.3 → §2.4 → §2.5** 顺序实现 `Decode Batch-Split Indexer`（`ukv_p2p_allgather_i32` + `indexer.py` 切片元数据 + `sparse_attn_indexer.py` 切片执行），先跑通 **§3.1** 的微单测与 16 卡精度门控；
4. 用空余的 16 卡节点执行 **§3.2（torch.profiler A/B）** 与 **§3.3（`128K` `MTP=1` / `No-MTP` 四线曲线）**。
