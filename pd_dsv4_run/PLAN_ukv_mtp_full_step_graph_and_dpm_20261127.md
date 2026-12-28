# 实施计划：UKV `MTP` 单体 Full-Step CUDA Graph 与多 Token 融合 DPM 改造（消除 `MTP=1` 分段图回退）

- **文档日期**：2026-11-27
- **问题来源**：[`REPORT_decode_batch_split_indexer_wp1_wp2_20261127.md`](REPORT_decode_batch_split_indexer_wp1_wp2_20261127.md)（WP2-C `MTP=1` 四线实测）
- **目标工作树与部署树**：
  - 开发树：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`，已含 WP1 Decode Batch-Split Indexer 改动）
  - 同步部署树：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` + `kc1_glm_p16_dp4_ext`
- **核心目标**：
  1. **解除 `MTP`（`next_n = 2, 3`）下 `FullStepUKVGraphManager` 与融合内核 `ukv_detect_publish_map_p16_kernel`（DPM）的 `1-token-per-request` 硬限制**，消除 61/78 层 `BreakableCUDAGraphWrapper` 分段图回退，恢复单体全层图 + SM90 `cooperative_topk_pdl -> p2p_allgather -> DPM` PDL 流水线 + `hoist_tokbuf_join`；
  2. **消除 `PP2` 下 MTP draft 层导致的 PP0/PP1 负载失衡气泡**（实测 `3.28 ms/微批` `ncclDevKernel_SendRecv` 等待）；
  3. **排查并消除 `MTP=1` 下 UKV 与 Base3 的投机接受率差异**（实测 DS-V3.2 128K 上 UKV 平均接受长度 `~1.74` vs Base3 `~1.98`）；
  4. **验收目标**：将 `UKV TP4 (+BSI)` 在 `MTP=1` 下的单步 ITL 压低 **`~4–6 ms`**（与 `Base3 TP4` 的差距从 `+5.8~6.5 ms` 收敛回与 `No-MTP` 一致的 `+1.5~2.5 ms`），使 `UKV TP4 (+BSI, MTP=1)` 在 **`DeepSeek-V3.2 128K`** 与 **`GLM-5.1 128K`** 的 **`15 / 20 / 25 / 28.6 / 30 ms`** 全档位反超 `HiSparse DP8`、实现四线全面领先。

---

## 1. 现象与精确根因诊断（基于 WP2 实测与 `torch.profiler`）

### 1.1 `No-MTP` vs `MTP=1` 下的异常差距对比

| 场景（单 D `8×H20-3e`, `PP2×TP4 (+BSI)`） | `Base3 TP4 (+BSI)` ITL（步长） | `UKV TP4 (+BSI)` ITL（步长） | UKV 相对 Base3 差值 | `HiSparse DP8` ITL |
| :--- | :---: | :---: | :---: | :---: |
| `GLM-5.1 128K No-MTP` (`bs=8`, **Full-Step ON**) | `23.69 ms` (`23.7 ms`) | `25.21 ms` (`25.2 ms`) | **`+1.52 ms`** *(正常 UKV 代价)* | `33.89 ms` |
| `GLM-5.1 192K No-MTP` (`bs=4`, **Full-Step ON**) | `20.85 ms` (`20.8 ms`) | `22.96 ms` (`23.0 ms`) | **`+2.11 ms`** *(正常 UKV 代价)* | `~31.5 ms` |
| **`DS-V3.2 128K MTP=1` (`bs=8`, Full-Step OFF)** | **`13.36 ms` (`26.51 ms`)** | **`19.90 ms` (`34.53 ms`)** | **`+6.54 ms` (`+8.02 ms/步`)** | `19.11 ms` (`33.84 ms`) |
| **`GLM-5.1 128K MTP=1` (`bs=4`, Full-Step OFF)** | **`12.91 ms` (`25.31 ms`)** | **`19.01 ms` (`33.89 ms`)** | **`+6.10 ms` (`+8.58 ms/步`)** | `~18.9 ms` |

### 1.2 源码与 Trace 锁定的四大直接根因

1. **根因 A — `FullStepUKVGraphManager` 硬编码禁止 `num_decode_tokens != num_decodes`**：
   - `vllm/v1/unified_kv/full_step_graph.py:463`（`_probe_step`）与 `line 237`（`prepare_replay`）强制检查 `ukv.num_decode_tokens != ukv.num_decodes` 直接 `return None / False`；
   - 结果：所有 `MTP` 步骤零命中单体全层图（WP2 日志证实 `Captured monolithic full-step` 为 0 条），全部退化为每层 1 次 `BreakableCUDAGraphWrapper` 断图 + 独立 `LayoutGraphCache` 捕获，丢失 `defer_kv_cache_update`、`hoist_tokbuf_join` 与全层免 Python 调度红利。
2. **根因 B — 融合内核 `ukv_detect_publish_map_p16_kernel`（DPM）硬编码 1 行/请求**：
   - `vllm/v1/unified_kv/sparse_mla_split.py:1528` 检查 `num_tokens == reservation.num_requests` 与 `provider._rows_are_ordinals(reservation.identity)`；
   - `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu:4757` 硬编码 `const int row = request;`、`line 12735` 硬编码 `TORCH_CHECK(num_tokens == num_requests)`；
   - 结果：`MTP=1` 退回多内核分离路径（`ukv_detect` + `ukv_token_rows_fused_publish_kernel` + `ukv_map_staging_token_indices`），不仅多出每层 2 次内核启动与全局位图/掩码读写，还无法被 `UkvDpmBatchUpdater` 纳入单体图，同时禁用 SM90 `cooperative_topk_pdl -> p2p_allgather -> DPM` PDL 重叠。
3. **根因 C — `PP2` 分区未计入 PP1 的 MTP Draft 层引发流水线气泡**：
   - `dsv32_128k_mtp1_ukv_tp4_bsi1`（`bs=24`, 分区 `31,30`）的 `torch.profiler` 显示：PP0 上 `ncclDevKernel_SendRecv` 每微批消耗 **`3.28 ms`**（全步 2 微批约 `6.5 ms`），根源在于 PP1 除 30 个主层外还串行执行 1 个 MTP Draft 层 + 拒绝采样，使 PP1 单微批明显慢于 PP0。
4. **根因 D — `MTP=1` 平均接受长度差异待排查**：
   - 同一批 `DeepSeek-V3.2 128K` 提示词下，`Base3 TP4` 步长/ITL 比为 `26.51 / 13.36 = 1.984`，而 `UKV TP4` 为 `34.53 / 19.90 = 1.735`（`HiSparse DP8` 为 `1.771`、`HiSparse TP8` 为 `1.787`）。需核查差异来源（是 `Base3` D 端 `--enable-prefix-caching` / `VLLM_MOONCAKE_STORE_IGNORE_EAGLE` 导致 prompt 分布不同，还是 UKV MTP Draft 层的 KV cache 驻留/拉取存在精度偏移），确保严格同口径且零精度损失。

---

## 2. 详细改造方案（按执行顺序分为 4 个工作包）

### WP-M1：扩展 `ukv_detect_publish_map_p16_kernel` 与 `UkvDpmBatchUpdater` 支持均匀多 Token（`next_n ∈ {1, 2, 3}`）

- **目标文件**：`/dockerdata/wt-ukv-glm51-dp4/csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`
- **关键架构优势**：
  - 保持 **1 CTA = 1 Request**（`const int request = blockIdx.x`）不变；
  - 同一请求的 `next_n` 个草稿 token 共享**完全相同的** `block_table[req]`、`tb_row_ids[req]`、`s_bits[active_words]`、`s_row_masks_u16[active_pages]` 与 `s_hash_packed` 令牌缓冲哈希表！
  - **零额外 SMEM 开销**，且每个请求只构建一次 `s_hash_packed`（`tokbuf` 哈希构建开销降低 `next_n×`），同一请求多个草稿 token 命中的重叠冷页在 SMEM 内自动并集去重，不会重复向 Prefill 发请求！
- **具体改动**：
  1. 在 `UkvDetectPublishMapArgs` 中新增 `int32_t next_n;`（默认 `1`，满足 `a.num_tokens == a.num_requests * a.next_n`）。
  2. 将 `ukv_detect_publish_map_p16_kernel` 扩展模板参数：
     ```cpp
     template <bool kTokbuf, bool kWaitPdl, int kThreads, int kNextN = 1>
     __global__ void ukv_detect_publish_map_p16_kernel(UkvDetectPublishMapArgs a)
     ```
     - **`kNextN == 1`**：与现有机器码逐指令一致，保证 `No-MTP` 零回归；
     - **`kNextN == 2`（原生 `MTP=1`）**（及可选 `kNextN == 3` 供 `MTP=2`）：
       - 推荐对 `kNextN >= 2` 固定使用 `kThreads = 1024`（`kMaxPerThread = 2`），使每线程寄存器数组 `int32_t t_vals[kNextN][kMaxPerThread]`、`local_slots[kNextN][kMaxPerThread]` 仅 `4–6` 个寄存器，零寄存器溢出；
       - **Phase 0（行 4740–4835）**：`const int row0 = request * kNextN;`，检查任意 `j ∈ [0, kNextN)` 的 `is_valid[row0 + j]` 以确定 `req`；`s_bits` / `s_row_masks_u32` 清零与 `s_hash_packed` 哈希表构建**完全不变（每请求只执行一次）**！
       - **Phase 1（行 4844–5060）**：外层 `#pragma unroll for (int j = 0; j < kNextN; ++j)` 遍历 `row = row0 + j`：
         - 仅当 `a.is_valid[row] != 0` 时加载 `a.topk[row * topk_stride + col_begin..col_end]`；
         - 查 `block_table[req]` 与 `s_hash_packed`，本地命中记入 `local_slots[j][i]` / `keep_local_mask[j]`，远端缺失记入 `keep_remote_mask[j]` 并对**请求共享的** `s_bits` 与 `s_row_masks_u32` 执行 `atomicOr`（自动对 `kNextN` 个 token 的冷页/冷行取并集！）；
         - 若写 `mask_out` / `cand_out`，按 `row` 独立写出。
       - **Phase 2（行 5065–5585）**：**100% 不变**！仍按请求粒度紧缩 `s_pages / s_masks16 / s_rows_local`、跨 CTA 前缀和并发布 `FetchRequest`。
         - *边界检查*：确认 `kDpmMaxCompactPages`（当前 `2048`）在 `next_n=2` 下的安全性——两条相邻草稿 token 的 Top-2048 重叠率通常 `>90%`，独特缺失页数远低于 `2048`；即便极端随机测试下超过 `kDpmMaxCompactPages`，检查并确保走既有 `page_ovf` 容错路径而非越界写 SMEM（或在 SMEM 预算允许时将 `kNextN >= 2` 的 `kDpmMaxCompactPages` 设为 `2560`/`3072`）。
       - **Phase 3（行 5590–5725）**：
         - 可选 `plan_out` 写出（按请求，不变）；
         - 外层 `#pragma unroll for (int j = 0; j < kNextN; ++j)` 遍历 `row = row0 + j`，对每条 token 行独立完成 warp-scan 紧缩与写出 `a.global_out[row_base_j + loc_pos]`、`a.staging_token_indices[map_row_base_j + rem_pos]`、`a.len_out[row]`、`a.staging_token_counts[row]`（及可选 tail fill）。
  3. **Host 入口与 `UkvDpmBatchUpdater` 注册**：
     - 在 `ukv_detect_publish_map`（行 `12735`）将 `TORCH_CHECK(num_tokens == num_requests)` 放宽为：
       `num_tokens % num_requests == 0` 且 `next_n = num_tokens / num_requests` 属于 `{1, 2, 3}`；
     - 在 `ukv_can_detect_publish_map`（行 `12672`）新增可选参数 `int64_t next_n = 1`（查询对应 `kNextN` 实例的 cooperative occupancy）；
     - 在 `ukv_is_dpm_function`（行 `12938`）注册 `kNextN = 2`（及 `3`）的全部实例化函数指针，使 `UkvDpmBatchUpdater` 自动识别并逐层修补参数。

### WP-M2：放宽 Python 侧 DPM 与 `FullStepUKVGraphManager` 的多 Token 门控

1. **`vllm/v1/unified_kv/staging_provider.py`**（行 `2477` 附近）：
   - 新增 `_rows_are_uniform_ordinals(self, identity: _TokenIdentity, rows_per_req: int) -> bool`（仿照 `_rows_are_ordinals` 做 identity 级 memoize）：验证 `len(identity.token_request_ids) == len(identity.ordinal_to_request) * rows_per_req`，且对所有 `r, j` 满足 `token_request_ids[r * rows_per_req + j] == ordinal_to_request[r]`（含 generation 一致）。
   - 检查 `_peer_fetch_preamble` 与 `_peer_fetch_token_to_request`：确认当 `topk_shape = (num_requests * rows_per_req, topk_width)` 时，`token_to_request` 长度为 `num_tokens`、而 `prefill_request_ids` 与 `req_producer_slots` 长度为 `num_requests`（现已如此设计，核验无隐含 `len == num_tokens` 断言）。
2. **`vllm/v1/unified_kv/sparse_mla_split.py`**（行 `1520–1595`）：
   - 将 `num_tokens == reservation.num_requests` 与 `provider._rows_are_ordinals(reservation.identity)` 升级为：
     - `rows_per_req = num_tokens // reservation.num_requests`（要求整除且 `rows_per_req in (1, 2, 3)`）；
     - `provider._rows_are_uniform_ordinals(reservation.identity, rows_per_req)`；
     - 调用 `can_detect_publish_map(..., next_n=rows_per_req)`。
   - **检查 `_staging_claim` 与 `staging_units`**：
     - 当 `MTP=1`（`rows_per_req=2`）且 `UNIFIED_KV_STAGING_MAX_DECODE_ROWS=64` 时，微批 `bs <= 32`（全局 `PP2` `bs <= 64`）均有 `num_tokens <= 64`，确认 `_staging_claim` 返回 `staging_units == 1`（`FullStepUKVGraphManager` 要求 `staging_units == 1`）。
3. **`vllm/v1/unified_kv/full_step_graph.py`**（行 `200–310`, `460–545`, `645–710`）：
   - 在 `FullStepGraphEntry` 中同时记录 `self.num_requests`、`self.num_tokens`、`self.rows_per_req`；
   - `_probe_step`（行 `463`）：将 `ukv.num_decode_tokens != ukv.num_decodes` 改为：
     ```python
     rows_per_req = (
         ukv.num_decode_tokens // ukv.num_decodes
         if ukv.num_decodes > 0 and ukv.num_decode_tokens % ukv.num_decodes == 0
         else 0
     )
     if rows_per_req not in (1, 2, 3) or getattr(meta, "num_actual_tokens", -1) != ukv.num_decode_tokens or getattr(meta, "block_size", 0) != 16:
         return None
     ```
   - 将 `rows_per_req` 加入缓存 `key`（行 `527`），防止不同 `next_n` 串图；
   - `_capture_and_replay`（行 `653–688`）与 `prepare_replay`（行 `235–285`）：
     - `req_id_per_token = meta0.req_id_per_token[:num_tokens]`，`n_tokens=num_tokens`，`topk_shape=(num_tokens, topk_width)`；
     - 校验 `provider._rows_are_uniform_ordinals(identity, rows_per_req)` 与 `len(identity.ordinal_to_request) == num_requests`；
   - **检查 `token_buffer.py` 在 `FullStepUKVGraphManager` 下对 `rows_per_req > 1` 的兼容性**：
     - 确认 `token_buffer.active(num_decodes)`、`fork_handles`、`ukv_tokbuf_fill_kernel` 的入参张量（`topk_indices[:num_tokens]`、`is_remote[:num_tokens]`、`staging_token_indices[:num_tokens]`）在全层图捕获与重放中地址全静态、无 host-sync。
   - **检查 `sparse_attn_indexer.py` + `nvls_p2p_bcast.py` PDL 链**：
     - 启用 `FullStepUKVGraphManager` 后，`is_full_step_capturing()` 在 `MTP=1` 下将自动变为 `True`，从而自动激活 `cooperative_topk_pdl -> ukv_p2p_allgather_kernel(WaitPdl=True, TriggerPdl=True) -> ukv_detect_publish_map_p16_kernel(WaitPdl=True)` 三段 SM90 PDL 流水线！
     - *特别验证*：`cooperative_topk_pdl` 对 `local_seq_lens` 形状 `(local_B, next_n)`（2D）是否已正确支持（检查 `csrc/libtorch_stable/cooperative_topk.cuh` 或 `unified_kv_detect` 中 `cooperative_topk_pdl` 绑定，若其仅支持 1D `seq_lens` 则需同步放宽为支持 2D `(B, next_n)` 展平为 `B * next_n`！**务必在编码第一步核验！**）。

### WP-M3：`PP2` MTP 分区均衡与接受率口径核查

1. **检查 `MTP=1` 下的 `VLLM_PP_LAYER_PARTITION`**：
   - 在 `DeepSeek-V3.2`（61 主层 + 1 MTP 层 = 62 层等价计算）上，对比 `31,30` vs **`32,29`**（让 PP0 多 1 层以抵消 PP1 的 MTP Draft 层 + 拒绝采样，消除 `3.28 ms/微批` `ncclDevKernel_SendRecv` 气泡）；
   - 在 `GLM-5.1`（78 主层 + 1 MTP 层）上，对比 `40,38` vs **`41,37`**。
2. **排查 `MTP=1` Draft 层图捕获与接受率差异**：
   - 检查 `vllm/v1/spec_decode/eagle.py`（或 MTP proposer）在 `UKV=1` 下是否捕获了 `FULL` CUDA Graph（而非 eager 执行）；
   - 在完全相同的 Prompt 与 `temperature=0.0`（确定性贪心）和 `temperature=0.6` 下，对比 `Base3 TP4 (+BSI)` vs `UKV TP4 (+BSI)` 在 `MTP=1` 下的 `spec_decode_num_accepted_tokens / spec_decode_num_draft_tokens`（Prometheus 指标），确认 MTP Draft 层的 KV cache 是否全驻留/正确拉取、是否存在任何 `1-ULP` 或冷页漏拉导致的接受率折损。

---

## 3. 验证与验收计划（16 卡 / 32 卡）

### 阶段 1：CUDA 内核独立单测（单卡 / 4 卡，~5 分钟）
- 编写微单测覆盖 `ukv_detect_publish_map`（`next_n = 1, 2, 3`，含/不含 `tokbuf`、含/不含多 Producer、`follower_only` 模式）：
  - 构造带重叠冷页与独立冷页的 `topk_indices[B * next_n, 2048]`，将融合 DPM 输出的 `offsets_out / page_ids_out / masks_out / staging_token_indices / staging_token_counts / global_out / len_out` 与现有分离参考路径（`detect + fused_publish + map`）**100% 逐元素比对一致**；
  - 验证 `UkvDpmBatchUpdater` 对 `kNextN=2` 捕获的 CUDA Graph 可无错更新并连续重放 `500×`。

### 阶段 2：16 卡端到端精度与图捕获门控（`DeepSeek-V3.2 128K MTP=1`）
- 运行 `bench_bsi_ab_dsv32.py --mode ukv_tier1_hg18 --model-family dsv32 --prompt-len 128000 --mtp 1 --accuracy-check --nvls --nvls-leader-only --p0p1 --persistent-ctas 4 --extra-d-env "UNIFIED_KV_INDEXER_BATCH_SPLIT=1"`：
  1. 4-DP QA（4/4）+ 串行 10K 针（4/4）+ **并发 `bs=4` 10K 针（4/4）全部 PASS**；
  2. `decode_pp0.log` 明确打印 **`Captured monolithic full-step UKV CUDA graph: layers=31, bs=..., next_n=2`**（0 fallback）；
  3. `prefill_dp0_pp0.log` 确认 **`mc_hit = 100.00%` (`mismatch = 0`)**；
  4. 核对 `MTP=1` 接受率与 `Base3 TP4 (+BSI)` 统计一致。

### 阶段 3：`torch.profiler` 归因与四线帕累托复测（`DS-V3.2 128K MTP=1` & `GLM-5.1 128K MTP=1`）
- 在 `DeepSeek-V3.2 128K MTP=1`（`bs=24`）上与本报告基线 `dsv32_128k_mtp1_ukv_tp4_bsi1` 做严格 A/B 对比：
  - **验收指标 1**：`torch.profiler` 确认 `ukv_detect_publish_map_p16_kernel` 取代 `ukv_token_rows_fused_publish_kernel`，`cooperative_topk_pdl -> p2p_allgather -> DPM` PDL 链路生效；
  - **验收指标 2**：`32,29` 分区下 `ncclDevKernel_SendRecv` 气泡从 `3.28 ms/微批` 显著下降至 `< 1.0 ms/微批`；
  - **验收指标 3（核心性能目标）**：
    - `DeepSeek-V3.2 128K MTP=1`：`bs=8` ITL 从 `19.90 ms` 压至 **`~14.5–15.5 ms`**、`bs=24` 从 `26.61 ms` 压至 **`~21–22 ms`**、`bs=32` 从 `30.88 ms` 压至 **`~25–26 ms`（`~1,250+ tok/s`）**，在 **`15 / 20 / 25 / 28.6 / 30 ms`** 全线反超 `HiSparse DP8`（`0 / 419 / 710 / 1,145 / 1,145 tok/s`）；
    - `GLM-5.1 128K MTP=1`：`bs=24` ITL 从 `29.64 ms` 压至 **`~24–25 ms`（`~960+ tok/s`）**，在 **`15 / 20 / 25 / 28.6 ms`** 全面领先 `HiSparse DP8`。

---

## 4. 新 Session 快速启动清单

新 Session 启动后按以下顺序直接推进：
1. 阅读本计划与前置实验报告 [`REPORT_decode_batch_split_indexer_wp1_wp2_20261127.md`](REPORT_decode_batch_split_indexer_wp1_wp2_20261127.md)；
2. **第一步先检查 `cooperative_topk_pdl`**（`vllm/v1/unified_kv/detect_kernel.py` 与 `csrc/unified_kv_detect/`），确认其对 2D `seq_lens (B, next_n)` 的支持情况（若不支持则同步补齐）；
3. **第二步检查 `MTP=1` 接受率差异**（1 次快速诊断脚本对比 `Base3` vs `UKV` 在 `temperature=0.0` 与 `0.6` 下的 Prometheus `spec_decode` 接受率），排除 Draft 层 KV 隐患；
4. 按 **WP-M1（`unified_kv_peer_fetch.cu` 多 Token DPM + `UkvDpmBatchUpdater`）→ WP-M2（`staging_provider.py` + `sparse_mla_split.py` + `full_step_graph.py`）→ WP-M3（`32,29` / `41,37` 分区）** 顺序编码、编译并同步 4 节点；
5. 跑通 **阶段 1 单测 → 阶段 2 16 卡门控 → 阶段 3 复测 `DS-V3.2 128K MTP=1` & `GLM-5.1 128K MTP=1`**（可直接复用 `/dockerdata/ukv3m/agentx_repro/runs4p4d/bsi_wp2_20261127/` 中已测完毕的 `Base3` / `HiSparse TP8` / `HiSparse DP8` 曲线数据做直接对标，无需重复跑基线！）。
