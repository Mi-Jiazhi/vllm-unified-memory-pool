# RESULTS：D 侧 50 GiB/机轻量原位 Host Swap + `5P3D` 两项 Prefill 提效实验报告（`hg15` / `P2-Import v3`，2026-11-16）

- **关联设计计划**：[`pd_dsv4_run/PLAN_ukv_d_host_swap_and_5p3d_prefill_opt_20261115.md`](PLAN_ukv_d_host_swap_and_5p3d_prefill_opt_20261115.md)
- **M2 门禁验收报告（32 卡 `2P1D` + `torch.profiler` Host 开销剖析）**：[`pd_dsv4_run/RESULTS_m2_gate_hg15_d_host_swap_cow_prof_20261115.md`](RESULTS_m2_gate_hg15_d_host_swap_cow_prof_20261115.md)
- **前序对比基线（`hg14` / `P2-Import v2`）**：[`pd_dsv4_run/RESULTS_ukv_5p3d_zero_token_oob_import_20261115.md`](RESULTS_ukv_5p3d_zero_token_oob_import_20261115.md)（`ukvhg14_p2imp_v2_r3_5p3d_p320`）
- **KV 时间线诊断产物**：[`pd_dsv4_run/figs_ukv_p_kv_timeline/out_ukvhg15_swap_p2imp_v3_r5_5p3d_p320/`](figs_ukv_p_kv_timeline/out_ukvhg15_swap_p2imp_v3_r5_5p3d_p320/)
- **测试集群**：
  - **M2 门禁（32 卡 `2P1D`）**：`g1 = 28.12.128.166 + 28.12.131.87`（同机 `P0+D0`），`pe = 28.12.25.175 + 28.12.25.81`（独立 `P3+P4`）
  - **M3 全量压测（64 卡 `5P3D`）**：8 台 × 8 卡 H20-3e（头节点 `28.12.27.89`），Decode `gpu_memory_utilization=0.90`，正式运行标签 `ukvhg15_swap_p2imp_v3_r5_5p3d_p320`

---

## 0. 执行摘要与核心突破

本轮完整落地了 `PLAN_ukv_d_host_swap_and_5p3d_prefill_opt_20261115.md` 全部五大工作包（**WP1–WP5**），一次性闭环 **D 侧 `50 GiB/机` 原位锁页 DRAM 异步换出/换入（方案 B）**、**`torch.profiler` Decode Host 端零瓶颈验证**、**代理跨跳计算配额与 RDMA 租约配额解耦** 以及 **`P3/P4` C4A 本地 HBM APC 写时复制（CoW）私有化 + OOB 步中切穿**（冻结树 `hg15`）。按 `|Δ| > 3%` 显著性准则：

1. **D 侧峰值抢占 100% 无感原位吸收，彻底消灭杀流重提（`ukv_resubmits = 0`）**：
   - 在 64 卡 `5P3D P320` 30 分钟实测中，3 台解码节点 `D0..D2` 在 `100.0%` HBM 水位尖峰下累计触发 **`216 次` 原位 Swap-Out 与 `216 次` 原位 Swap-In（100% 成对恢复，`197,611` 个物理块 / 单实例合计 `~248 GiB` 双工 PCIe Gen5 异步搬运）**；
   - **`ukv_preempted` 杀流重提从 `hg14` 的 `15 次` 归零为 `0 次`**；被挂起解码流平均在 `0.44–0.61 s`（p50）内无缝恢复上卡续跑，同机 `P` 冷页底座与 `peer_fetch` 契约 **0 扰动**，排水后 `D0..D2` `D_KV` 精确归 **`0.00%`**。
2. **`torch.profiler` 证实异步换出在 Decode Host 端零新增瓶颈**：
   - M2 门禁实测 `submit_swap_out` 主线程 CPU 中位数仅 **`0.409 ms`**（`256 MiB` HBM Staging 聚合成 **单次连续大块 `cudaMemcpyAsync`**，驱动提交仅 `9 µs`），`cudaGraphLaunch` CPU 发射耗时 **`0.028 ms` vs 基线 `0.037 ms`（零恶化）**；PCIe `D2H`（`1.435 ms`）在独立 `_swap_stream` 上占用 **`0` GPU SM**，与解码计算完全重叠。
3. **两项 Prefill 提效消除双轨拥塞，端到端 TTFT 再降 `-17% ~ -20%`**：
   - **`P3/P4` 算力与本地缓存双释放**：`P3/P4` 的 **`HTTP 500` 失败数从 `15 次` 降至 `0 次`**，本地零拷贝 HBM 前缀命中率从 `1.4%` 跃升至 **`21.1% / 19.4%`**（单前缀风暴门禁达 `81.25%`），`g4` 稳态 GPU 利用率从 `73.3% / 75.3%` 提升至 **`84.6% / 85.3%`（`+10.6 pp`）**，分流请求数从 `3,250` 条增至 **`3,803` 条（`+17.0%`，占比 `49.0%`）**；
   - **`P0..P2` 排队大幅退潮**：共置预填充门口排队总条数从 `79.5–91.6` 条暴降 **`-28% ~ -39%`** 至 **`53.2–65.3` 条**，直连路径 TTFT p50 从 `44.68 s` 骤降 **`-39.6%`** 至 **`26.97 s`**；
   - **客户端全量 TTFT 再创历史新低**：TTFT p50 从 `hg14` 的 `23.40 s` 降至 **`18.68 s`（`-20.2%`，首次快于 4 路原生 `4P4D Baseline` 的 `19.74 s`！）**；TTFT 均值从 `41.27 s` 降至 **`34.20 s`（`-17.1%`）**；TTFOT p50 从 `52.97 s` 降至 **`46.21 s`（`-12.8%`）**！
4. **全窗口完成量与吞吐再上台阶**：
   - 30 分钟窗口完成请求数从 `hg14` 的 `7,433` 条增至 **`7,755` 条（`+4.3%`，较 `4P4D Baseline` 的 `7,262` 条高 `+6.8%`，甚至超越 4 路满编 `4P4D UKV` 的 `7,500` 条 `+3.4%`！）**；
   - 全窗口输出吞吐达 **`2,764.40 tok/s`（较 `4P4D Baseline` `+10.1%`，较 `hg14` `+2.8%`）**；vLLM 服务端稳态生成吞吐 `[300, 1800)s` 达 **`3,573.1 tok/s`**，`[900, 1800)s` 达 **`3,663.5 tok/s`**，`[1200, 1500)s` 峰值窗口冲上 **`3,711.2 tok/s`**；3 台 D 稳态活跃并发从 `72.9/D` 推升至 **`80.8/D`（3D 合计 `242.3` 条，D 池稳态利用率充实至 `85.0%`）**！

---

## 1. M3 正式压测全景对比（64 卡 `P320`，`util=0.90`）

| 指标维度（64 卡 `P320`，`util=0.90`） | **`4P4D Baseline`**<br>`E8m_u90_4p4d_p320` | **`4P4D UKV (hg11)`**<br>`ukvhg11_fs_4p4d_p320` | **`5P3D P2-Imp v2 (hg14)`**<br>`ukvhg14_p2imp_v2_r3_5p3d_p320` | **`5P3D Swap+P2-Imp v3 (hg15)`**<br>`ukvhg15_swap_p2imp_v3_r5_5p3d_p320` | **`hg15` vs `hg14`** | **`hg15` vs `4P4D Base`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **客户端错误 / `P3,P4` 500 / 引擎崩溃** | `0 / — / 0` | `0 / — / 0` | `0 / 15 / 0` | **`0 / 0 / 0`** | **消除全部 15 次 500** | 零错误 |
| **D 侧杀流重提 (`ukv_preempted`)** | — | `0` | `15` | **`0`**（**`216` 次原位 Swap 吸收**） | **`-100%`（零重算）** | — |
| **全窗口完成请求数** | `7,262` | `7,500` | `7,433` | **`7,755`** | **`+4.3%` (`+322` 条)** | **`+6.8%` (超 4D UKV!)** |
| **全窗口输出吞吐 (`tok/s`)** | `2,510.51` | `2,795.53` | `2,689.29` | **`2,764.40`** | `+2.8%` (波动边缘偏优) | **`+10.1%` (少 1 路 D!)** |
| **服务端稳态 `[300, 1800)s` (`tok/s`)** | `3,446.8` | `3,763.0` | `3,479.0` | **`3,573.1`** | `+2.7%` | **`+3.7%`** |
| **服务端后半稳态 `[900, 1800)s` (`tok/s`)** | `3,544.0` | `4,041.7` | `3,570.5` | **`3,663.5`** (峰值窗 **`3,711.2`**) | `+2.6%` | **`+3.4%`** |
| **客户端 TTFT p50 (`s`)** | `19.74` | `41.40` | `23.40` | **`18.68`** | **`-20.2%` (`-4.72 s`)** | **`-5.4%` (快于 4D Base!)** |
| **客户端 TTFT 均值 / p90 (`s`)** | `29.81 / —` | `52.68 / —` | `41.27 / 87.95` | **`34.20 / 73.23`** | **`-17.1% / -16.7%`** | **`-35.1%` vs 4P4D UKV** |
| **导入轨 vs 直连轨 TTFT p50 (`s`)** | — | — | `15.32` vs `44.68` | **`15.44` vs `26.97`** | **直连轨快 `-39.6%`!** | 双轨鸿沟基本弥合 |
| **客户端 TTFOT 均值 / p50 (`s`)** | `91.23 / —` | `72.79 / —` | `69.24 / 52.97` | **`62.65 / 46.21`** | **`-9.5% / -12.8%`** | **`-31.3%`** |
| **客户端总时延均值 / p50 (`s`)** | — | — | `88.17 / 57.93` | **`83.88 / 50.78`** | **`-4.9% / -12.3%`** | — |
| **客户端 ITL 均值 / p50 (`ms`)** | `79.04 / 78.36` | `42.39 / 43.58` | `57.87 / 58.30` | **`62.09 / 63.47`** | `+7.3%` (因 `D_run +11%`) | **`-21.4% / -19.0%`** |
| **`g4` (`P3 / P4`) GPU 利用率** | — | — | `73.3% / 75.3%` | **`84.6% / 85.3%`** | **`+11.3 / +10.0 pp`** | — |
| **`g4` (`P3 / P4`) 本地 HBM APC 命中率** | — | — | `1.4% / 1.4%` | **`21.1% / 19.4%`** | **`+19.7 / +18.0 pp`** | — |
| **`P0..P2` 门口排队总条数 (`[900,1800)s`)** | — | — | `86.9` | **`53.2`** | **`-38.8%`** | — |
| **活跃解码并发 `D_run` (`[900,1800)s`)** | — | `39.0/D` (`156`) | `72.8/D` (`218.3`) | **`80.8/D` (`242.3`)** | **`+11.0%`** | — |
| **D 池 KV 均值 (`[900,1800)s`)** | `98.9%` (`100%`) | `54.3%` | `75.3%` | **`85.0%`** (峰值 `100.0%` 无损换出) | **`+9.7 pp` 容量打满** | `-13.9 pp` |

---

## 2. D 侧 50 GiB/机 Host Swap 运行态账本与 KV 时间线剖析

### 2.1 三台 Decode 实例原位 Swap 实测统计

| 解码对 | 原位换出次数 (`total_out`) | 原位换入次数 (`total_in`) | 累计搬运物理块 (`blocks`) | 单流块数均值 / 最大 | 挂起驻留时长 `held` (`p50 / p90 / max`) | Host Slab 峰值占用 (`85,504` 块 = `50 GiB/机`) | `ukv_preempted` 杀流重提 | 排水后 `D_KV` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`g1` (`D0`)** | **`56`** | **`56`** | `57,329` | `1,024 / 2,650` | **`0.53 s`** / `1.24 s` / `3.24 s` | `7,024` 块 (**`8.2%`**, `~4.1 GiB/机`) | **`0`** | **`0.00%`** |
| **`g2` (`D1`)** | **`65`** | **`65`** | `51,918` | `799 / 2,640` | **`0.44 s`** / `1.42 s` / `3.21 s` | `5,172` 块 (**`6.0%`**, `~3.0 GiB/机`) | **`0`** | **`0.00%`** |
| **`g3` (`D2`)** | **`95`** | **`95`** | `88,364` | `930 / 2,711` | **`0.61 s`** / `1.50 s` / `1.79 s` | `9,436` 块 (**`11.0%`**, `~5.5 GiB/机`) | **`0`** | **`0.00%`** |
| **全集群合计** | **`216`** | **`216`** | **`197,611`** | `915 / 2,711` (`~220K tok`) | **`~0.53 s`** | 峰值余量 **`> 88.9%`**（可抗 `P384+` 极端雪崩） | **`0`** | **`0.00%`** |

### 2.2 P 池与 D 池 KV 时间线图（`[300, 1800]s`）

1. **各 P 节点 KV 池构成**：`g1..g3` 稳态使用率 `74.7%–78.8%`（其中借给 `D` 的 `0.60×C4A` 冷页底座稳定在 `46.4%–50.0%`，证明 `216` 次 `D` 侧换出期间 `P` 侧冷页与 `peer_fetch` 契约零释放、零重建）；`g4`（`P3/P4`）依托 `36` 条租约上限将显存平稳控制在均值 `18.5%–19.6%`（峰值 `45.3%`）。

![P 池时间线](/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/figs_ukv_p_kv_timeline/out_ukvhg15_swap_p2imp_v3_r5_5p3d_p320/ukvhg15_swap_p2imp_v3_r5_5p3d_p320_p_pool_split_timeline.png)

2. **各 D 节点 KV 池构成**：得益于无损原位 Host Swap 托底，`g1 / g2 / g3` 三台解码器得以安全运行在 `77.1%–81.5%` 全程高水位（后半程 `85.0%`），每当触及 `100%` 顶棚时由 `ConsumerHostSwapPool` 在毫秒级内弹出 1–5 条最新流腾出空间，并在 `~0.5 s` 内无缝换回，全程无任何冻结或跌落断崖。

![D 池时间线](/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/figs_ukv_p_kv_timeline/out_ukvhg15_swap_p2imp_v3_r5_5p3d_p320/ukvhg15_swap_p2imp_v3_r5_5p3d_p320_d_pool_split_timeline.png)

3. **代表节点 `pair_g1` P+D+并发三联对照**：

![pair_g1 三联时间线](/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/figs_ukv_p_kv_timeline/out_ukvhg15_swap_p2imp_v3_r5_5p3d_p320/ukvhg15_swap_p2imp_v3_r5_5p3d_p320_pair_g1_pd_both_timeline.png)

---

## 3. M3 64 卡实测过程中捕获并根治的 5 项生产级深水区缺陷

在真实 64 卡 `PP=2 × TP=4 + AsyncScheduler + MTP(k=2) + C++ Native Writeback` 全栈高并发冲顶（`D_KV = 100%`）过程中，先后暴露并彻底修复了 5 项单机/低并发下无法触发的深层交互缺陷：

1. **`P3/P4` 同步 `collective_rpc` 排在 `VLLM_ENGINE_SCHEDULE_AHEAD` 已派发长预填步之后引发头阻塞（`r1 -> r2` 修复）**：
   - 将 `engine/core.py` 中独立源端的 C4A CoW + `swap_packed_slots` 改为走 OOB ZMQ `CMD_HANDOFF_AND_C4A_SWAPS` + `C4A_SWAP_DONE` 跨步切穿同步等待（并在 `base_worker.py` 增加等待异步 `step_report` 写入 `_pending_c4a_swaps` 的微秒级同步门），使 `P3/P4` 单次预填耗时从 `18.8 s` 骤降至 **`8.3 s`**。
2. **超长序列（`>105K` tokens，`>1,664` 块）分块换出时单槽 `_idx_pinned` 锁页缓冲主机覆写竞态（`r2 -> r3` 修复）**：
   - `d_host_swap.py` `_run_staged_cuda` 对超过 `256 MiB` staging 容量的超长请求分多 chunk 执行 `non_blocking=True` H2D 索引拷贝时，单槽锁页内存在第 2 个 chunk 被 CPU 提前改写；升级为 **16 槽 CUDA Event 栅栏环形缓冲（`_NUM_PINNED_IDX_SLOTS = 16`）** 后彻底消除。
3. **`PP=2` 双相位持久批（`_pp_phase_batches`）跨批移除换出请求未执行 `condense()` 导致采样广播越界（`r3 -> r4` 修复）**：
   - 当本拍运行相位批 `B0` 却换出对端相位批 `B1` 中的请求时，`B1.remove_request` 留下 `_req_ids[idx] = None` 空洞而未压缩，下一拍 `B1` 轮值时 `len(_req_ids) > num_reqs` 触发 `ScatterGatherKernel.cu:163` 断言；在 `_select_pp_phase_batch` 与 `_update_states` 尾部对非当值批补齐 `condense() + refresh_metadata()` 后修复。
4. **`AsyncScheduler` 共享草稿占位列表 `_spec_token_placeholders` 被原地 `.clear()` 污染同拍全部对等请求（`r4 -> r5` 修复）**：
   - `AsyncScheduler` 将同一个 `[-1, -1]` 列表引用赋给所有运行请求的 `request.spec_token_ids`；换出时调用 `request.spec_token_ids.clear()` 会把同拍已调度的数十条兄弟请求的草稿列表一并原地清空，诱发 `num_scheduled_tokens=1` 却登记 `2` 个草稿的张量越界；改为重绑定新空列表 `[]` 且每请求独立拷贝占位列表后彻底根治。
5. **跨拍驻留态（`parked_block_rows`）请求换出时跳过 C++ 写回块表同步导致 `fault=15` 远端页校验异常（`r4 -> r5` 修复）**：
   - 在 `PP=2` 交替步中，处于 `parked` 状态的请求其最新写回置换块表保存在 `parked_block_rows` numpy 快照中而非 `holding_batch`；换出路径原先因 `holding_batch is None` 跳过了 `_snapshot_unified_kv_block_ids` 并直接置空 `parked_block_rows = None`，导致换入双射重映射回退到写回前的旧逻辑页位置，在下一轮写回时触发 Producer Row-Engine `UKV_FAULT_WRITEBACK_VALIDATION (15)`；改为无条件先调用 `sync_parked_block_ids` 再执行双射替换后，`216` 次生产级高频 Swap **零故障通过**。

---

## 4. 产物与代码索引

- **M3 64 卡正式压测产物**（`28.12.27.89`）：`/dockerdata/ukv3m/agentx_repro/runs4p4d/ukvhg15_swap_p2imp_v3_r5_5p3d_p320/`
- **M2 32 卡门禁与 `torch.profiler` Trace 产物**（`28.12.128.166`）：`/dockerdata/ukv3m/agentx_repro/runs4p4d/m2_gate_hg15_swap_cow_prof/`
- **KV 时间线图与统计 JSON**：`/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/figs_ukv_p_kv_timeline/out_ukvhg15_swap_p2imp_v3_r5_5p3d_p320/`
- **集群同步冻结树**：`/dockerdata/ukv3m/agentx_repro/trees/hg15`（源树 `/dockerdata/wt-ukv-hg`，分支 `ukv-p-host-gap`）
- **新增/更新单测（全部 PASS）**：
  - `/dockerdata/wt-ukv-hg/tests/v1/unified_kv/test_d_host_swap.py`
  - `/dockerdata/wt-ukv-hg/tests/v1/unified_kv/test_c4a_cow_privatize.py`
