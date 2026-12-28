# DeepSeek-V4-Pro 4P4D · 1M 上下文 · No-MTP（`P256`, `0.35–0.65`）三版本压测对比与 ITL 异常根因剖析报告

生成日期：2026-11-20  
实验集群：128 卡 `H20-3e`（2 组 64 卡独立 8 节点集群并行执行）  
关联基线规范：[`BASELINE_NIXL_SPEC_ab12_and_pr53592_20261115.md`](BASELINE_NIXL_SPEC_ab12_and_pr53592_20261115.md) · [`REPORT_fixed_bs_1p1d_itl_and_torch_profile_20261119.md`](REPORT_fixed_bs_1p1d_itl_and_torch_profile_20261119.md)

---

## 0. 执行摘要

本报告总结了在 **DeepSeek-V4-Pro 原生 1M 上下文（**`1,048,576` **tokens）**、**4P4D（64 卡）**、**并发度** `P256`、**关闭投机采样（No-MTP）** 及 **中后段长上下文切点（**`--trajectory-start-min-ratio 0.35 --trajectory-start-max-ratio 0.65`**）** 条件下，**HiSparse**、**Baseline 3（Non-UKV** `E8m`**）** 与 **UKV** `hg20_1m` 三个版本的完整 AgentX 压测结果，并针对数据中暴露出的两大异常现象给出基于 Profiler Trace、Prometheus 计数器与源码级的定量归因：

1. **三版本均以 0 D 端抢占稳定完赛，但吞吐与 ITL 出现显著倒挂**：
   - `[900, 1800)s` 后半稳态输出吞吐：**HiSparse** `3,784.5 tok/s` > **Baseline 3** `3,470.4 tok/s` **(**`−8.3%`**)** > **UKV** `hg20_1m` ****`2,680.3 tok/s` **(**`−29.2%` **vs HS /** `−22.8%` **vs B3)**。
   - `[900, 1800)s` 稳态 ITL 均值：**HiSparse** `46.84 ms` < **Baseline 3** `47.71 ms` << **UKV** `hg20_1m` ****`61.64 ms`。
2. **为何 HiSparse 平均输入更长（**`114.0K` **vs** `106.9K`**），ITL 却低于原生不卸载的 Baseline 3？**
   - **HiSparse 加载核实际净开销仅** `~1.5–2.5 ms/step`（No-MTP 单 token/step 下，设备热缓冲命中率高达 `87.6%–88.3%`，单卡 H2D 仅 `1.54–1.67 GB/s` / `~77 MB/step`，且在独立 `copy_stream` 上重叠；`bs=32` `MTP k=2` Trace 实测 `hisparse_gather_compact_kernel` `2.57–2.98 ms` + `hisparse_resolve_residency_kernel` `0.85 ms`）。
   - **Baseline 3 背负两项共** `+6–8 ms/step` **的额外拖累**：① D 端未剥离 `MooncakeStoreConnector`，在 95% 水位排队（`D_wait=38.6`）下 900 s 内触发 `213,976` **次同步** `lookup_exists` **RPC（累计阻塞** `447.93 s` **≈** `+5–6 ms/step`**）** 及 `2,750` 次 `nixl_p_expired`；② `PP2×TP4` 相对 `TP8×PP1` 存在双倍单卡权重读取（Humming MoE `476.3 vs 300.4 µs/层`）与跨机通信成本。
3. **为何 UKV** `hg20_1m` **的 ITL 高达** `61.64 ms`**（高并发下比同构** `PP2×TP4` **Baseline 3 慢** `+15.5 ~ +23.6 ms`**）？**
   - **头号元凶（**`+6–12 ms/step`**，随并发线性放大）**：为规避 1M 下 HBM 不足临时关闭 `UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=0`，使 UKV 17+ 张非堆叠 standalone 块表退回 `BlockTable.commit_block_table()`（`block_table.py:756`）的**无** `active_cols` **裁剪全宽拷贝**；1M 列宽扩大 `4×` 后，每步两阶段 H2D 拷贝暴涨至 `330–495 MiB/step`**（单机 4 卡** `1.32–1.98 GB/step`**）**。
   - **次要叠加（**`+6.5–9.5 ms/step`**）**：`get_mla_metadata_kernel` 35 次/微批重复调用（`+1.21 ms/step`）+ 16384 页位图/共享内存翻倍 + 双趟 FlashMLA 归并底座（合计 `+4–5.5 ms/step`），叠加 `4P4D` 同机 P 卡 `100.0%` 满载（`P_wait=87.7`）争抢 MPS Peer Fetch 拷贝核、4 对负载不均及运行期懒捕图尖峰（`+2.5–4 ms/step`）。

---

## 1. 实验配置与 1M 工程适配记录

### 1.1 公共压测口径

| 配置维度 | 统一取值 |
| :--- | :--- |
| 模型权重与推理格式 | `DeepSeek-V4-Pro`（`--served-model-name dsv4-flash`，`Humming W4A8 Indexed`，`EP=0`，`retention=2048`） |
| 上下文与投机采样 | `--max-model-len 1048576` / `--max-context-length 1048576`；**关闭 MTP（No-MTP）** |
| 硬件规模与共享 Store | 64 卡 `H20-3e`（`4P4D`）；`8-NIC (mlx5_bond_1..8) × 4 Pool Owner × 450 GB = 1800 GB` 共享 Mooncake Store |
| D 端防抢占水位 | 三线统一 `--watermark 0.05`（准入上限 `95%`） |
| 压测数据集与切点 | 完整 1M AgentX（`semianalysisai/cc-traces-weka-062126`，`393` traces，`SHA256=29b6a19e...`），`--num-dataset-entries 393`，`--concurrency 256`，`--trajectory-start-min-ratio 0.35 --trajectory-start-max-ratio 0.65`，`1800 s` 发压 + `600 s` grace + `--burst-phase-starts` |

### 1.2 三版本拓扑与关键工程适配（均隔离在实验目录与 `trees/hg20_1m`，未污染原树）

1. **HiSparse 4P4D（**`A8p2` **布局，Cluster 2 头节点** `28.12.25.175`**）**：
   - 基于 `trees/hisparse_pp_pull`（PR #53592 + PP-aware NIXL Pull），在实验脚本 `run_case_12n.py` 新增 `A8p2` 布局：4 台单机 8 卡 `PP2×TP4` P（`u=0.90`）+ 4 台单机 8 卡 `TP8` D（`u=0.97`、`MAIN_D_HISPARSE=1`、`host_pool_gib=256`、`device_buffer_size=2048`、`MAIN_D_STORE_ROLE=none`、`FULL_DECODE_ONLY`）。
   - 修复了 `store_12n.sh` 中异步 `pkill` 未 `wait` 导致本机新拉起 `mooncake_client` 被误杀的竞态，并将 AIPerf `mmap` 缓存目录迁至 `/dockerdata`（`AIPERF_DATASET_MMAP_BASE_PATH`）规避 `/tmp` 截断损坏。
2. **Baseline 3 4P4D（**`E8m` **布局，Cluster 2 头节点** `28.12.25.175`**）**：
   - 基于 `trees/hg20` + `trees/hg20_ext`（`UNIFIED_KV=0`，`venv_hk0118`），4 对跨双机 `PP2×TP4` 共置 P+D（P/D `u=0.90`、`FULL_AND_PIECEWISE` 捕获桶 `[1,2,4,8,12,16,24,32,40,48,56,64,80,96,128]`）。
   - 显式设置 `UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=0`，规避 `trees/hg20` 中 `gpu_model_runner.py:_init_pp_phase_batches` 对 Non-UKV 混合 KV Group 调用 `transfer_mode_for_kv_cache_spec()` 抛出的 `ValueError`。
   - **重要遗留差异**：本次 Baseline 3 沿用了默认 `MAIN_D_STORE_ROLE=kv_consumer`（未设为 `none`），成为后续分析的关键发现。
3. **UKV** `hg20_1m` **4P4D（4 对共置** `PP2×TP4`**，Cluster 1 头节点** `28.12.27.89`**）**：
   - **16,384 页（1M）编译期扩展**：将 `csrc/unified_kv_mark.cuh:UKV_MAX_PAGES_PER_REQUEST`、`csrc/unified_kv_lru/unified_kv_lru.cu:kMaxPages`、`vllm/v1/unified_kv/staging_registry.py:_MAX_PAGES_PER_REQUEST` 与 `vllm/v1/unified_kv/fused_publish.py:_MAX_PAGE_STRIDE` 由 `8192`（512K 上限）扩展至 `16384`（1M），为 `ukv_mark_miss_pages_counted_kernel`（64 KiB 动态共享内存）与 `ukv_detect_mark_kernel` 增加 `cudaFuncAttributeMaxDynamicSharedMemorySize` opt-in，并重编三套 `sm_90` 扩展部署至 `trees/hg20_1m_ext`。
   - **修复 16,384 页跨界乱序 Bug（根因定位并验证）**：`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` 中 `ukv_emit_group_pages_kernel` 原先采用跨步分配 `w = threadIdx.x + i * blockDim.x`。在 8,192 页（`kWordsPerThread=1`）下天然有序；但扩至 16,384 页（`kWordsPerThread=2`）后，同一线程同时输出 `w=0`（页 0–31）和 `w=256`（页 8192–8223），导致发出的 `miss_pages` 破坏升序不变量，使 `unified_kv_lru.cu` 中 `std::lower_bound` 查不到页、`compact_slot=-1` 并触发 `RuntimeError: writeback copy slot exceeds int32`。改为连续块分配 `w = threadIdx.x * kWordsPerThread + i` 后通过了 `[0..16383]` 跨界 GPU 单测，全链路 0 故障跑通。
   - **1M HBM 适配（引发后续 HtoD 回归的直接诱因）**：1M 块表与双倍位图缓冲额外占用 HBM，为确保 15 档图捕获与热身不 OOM，临时关闭了 `UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=0` 并下调 `UKV_DECODE_GPU_MEM_UTIL=0.88`（保留 `UNIFIED_KV_DSV4_GRAPH_FRONT=1`，实测 `Available KV = 17.34 GiB / 5,083,063 tokens`，`Graph capture = 4.87 GiB`）。

---

## 2. 4P4D · P256 · No-MTP · 1M（`0.35–0.65`）三版本实测总表

| 指标                                           | 统计窗口           | **HiSparse (**`A8p2`**,** `u97`**,** `nostore`**)** | **Baseline 3 (**`E8m`**,** `u90`**, 含 D-Store)** | **UKV** `hg20_1m` **(**`4P4D`**,** `u88`**,** `shadow=0`**)** |
| :------------------------------------------- | :------------- | --------------------------------------------------: | -----------------------------------------------: | ------------------------------------------------------------: |
| **后半稳态输出吞吐 (**`tok/s`**)**                   | `[900, 1800)s` | **3,784.5**                                         | **3,470.4** (`−8.3%` vs HS)                      | **2,680.3** (`−29.2%` vs HS / `−22.8%` vs B3)                 |
| **稳态发压输出吞吐 (**`tok/s`**)**                   | `[300, 1800)s` | **3,530.4**                                         | **3,233.6** (`−8.4%`)                            | **2,347.2** (`−33.5%`)                                        |
| **全发压窗输出吞吐 (**`tok/s`**)**                   | `[0, 1800)s`   | **3,248.3**                                         | **2,974.6** (`−8.4%`)                            | **2,187.9** (`−32.6%`)                                        |
| **AIPerf 全窗输出吞吐（含 grace）(**`tok/s`**)**      | `0–2400s`      | **2,590.3**                                         | **2,395.7** (`−7.5%`)                            | **1,761.3** (`−32.0%`)                                        |
| **后半稳态完成请求数**                                | `[900, 1800)s` | **3,657**                                           | **3,411**                                        | **2,701**                                                     |
| **全窗完成 / 错误 / 取消**                           | `0–2400s`      | **6,399 / 0 / 1**                                   | **5,787 / 1 / 0**                                | **4,301 / 1 / 0**                                             |
| **TTFT 均 / p50 / p90 / p99 (**`s`**)**       | `[900, 1800)s` | **14.33 / 8.16 / 27.73 / 193.9**                    | **22.68 / 17.20 / 39.95 / 202.6**                | **40.62 / 22.53 / 104.04 / 221.7**                            |
| **ITL 均 / p50 / p90 / p99 (**`ms`**)**       | `[900, 1800)s` | **46.84 / 47.45 / 53.06 / 59.36**                   | **47.71 / 47.78 / 53.77 / 62.55**                | **61.64 / 61.79 / 71.25 / 79.04**                             |
| **输入序列长度 均 / p50 / p99 / 最大 (**`tokens`**)** | `[900, 1800)s` | `114.0K / 71.2K / 634.3K / 839.8K`                  | `106.9K / 69.8K / 599.8K / 834.3K`               | `110.5K / 69.1K / 614.2K / 834.8K`                            |
| **稳态 D 活跃并发 (**`D_run` **均值 / 峰值)**          | `[900, 1800)s` | **43.9/D**（合计 `175.8`，峰 `76`）                       | **40.9/D**（合计 `163.7`，峰 `62`）                    | **40.8/D**（合计 `163.2`，峰 `70`）                                 |
| **稳态 D 排队 (**`D_wait` **合计均值)**              | `[900, 1800)s` | **0.8**                                             | **38.6**                                         | **3.5**                                                       |
| **稳态 D GPU KV 利用率（均 / 峰）**                   | `[900, 1800)s` | **46.7% / 66.6%**（Host `11.0%`）                     | **88.5% / 95.1%**（顶 `95%` 水位）                    | **63.8% / 95.0%**（0 次 Host Swap）                              |
| **稳态 P 排队 (**`P_wait` **合计均值) / P GPU 利用率**  | `[900, 1800)s` | `38.5` / `79.8%`                                    | `34.3` / `76.9%`                                 | `87.7` **/** `100.0%`                                         |
| **D 端抢占 / NIXL 过期 (**`nixl_p_expired`**)**   | 全程             | **0 / 0**                                           | **0 /** `2,750`                                  | **0 / 0**                                                     |

> **口径一致性说明**：UKV `[900, 1800)s` 稳态吞吐经双口径交叉核验——引擎 10 s 日志积分口径为 `2,680.3 tok/s`，AIPerf 请求区间重叠估算口径为 `2,676.5 tok/s`（偏差 `0.14%`），与 `analyze_12n.py` 口径一致。

---

## 3. 根因剖析一：HiSparse KV 加载 Kernel 耗时与为何 ITL 反超 Baseline 3

### 3.1 HiSparse KV 加载内核实测开销

1. `bs=32`**（96K、**`MTP k=2`**，**`23` **个 verify step ×** `30` **稀疏层）**`torch.profiler` **精确耗时**（来源：`fixedbs_traces_bs32_20261119/{hisparse_u90,hisparse_u93}`）：

| Kernel 名称                                  | 调用次数 / 步 | 均值 / p50 (`µs`)  | **单步 30 层总耗时 (**`MTP k=2`**)** | 职责说明                                                                |
| :----------------------------------------- | :------: | :--------------: | :----------------------------: | :------------------------------------------------------------------ |
| `hisparse_gather_compact_kernel` (`u90`)   | `30`     | `99.3 / 80.9 µs` | `2.98 ms / verify-step`        | Zero-copy 从 `/dev/shm` 锁页池直读未命中行并压缩写入设备热缓冲                          |
| `hisparse_gather_compact_kernel` (`u93`)   | `30`     | `85.6 / 78.5 µs` | `2.57 ms / verify-step`        | 显存池扩容后未命中减少                                                         |
| `hisparse_resolve_residency_kernel<64>`    | `30`     | `28.3 / 28.4 µs` | `0.85 ms / verify-step`        | 查询设备热缓冲并生成未命中物理地址表                                                  |
| `hisparse_invalidate_written_slots_kernel` | `1`      | `9.7 / 9.7 µs`   | `0.01 ms / verify-step`        | 失效已覆写槽位                                                             |
| **加载路径合计（**`MTP k=2`**, 3 tokens/step）**   | —        | —                | `3.43 – 3.84 ms / verify-step` | 发射于 `vllm/v1/hisparse/runtime.py:1100` 的独立 `copy_stream` 上，与计算流部分重叠 |

2. **本次 1M** `No-MTP`**（**`[900, 1800)s`**）Prometheus 实时卸载流量统计**：

| 实例   | `D_run` | GPU / Host KV   | `hisparse_cache_hits` / `misses` | **热缓冲命中率** | 8 卡总 H2D 带宽  | **单卡每步加载量**     |
| :--- | :-----: | :-------------: | :------------------------------: | :--------: | :----------: | :-------------: |
| `d0` | `49.8`  | `48.1% / 10.8%` | `153.35B / 20.34B`               | `88.29%`   | `13.20 GB/s` | `~83.1 MB/step` |
| `d1` | `40.8`  | `44.6% / 10.6%` | `143.17B / 19.02B`               | `88.27%`   | `12.34 GB/s` | `~70.0 MB/step` |
| `d2` | `41.6`  | `47.5% / 11.6%` | `144.57B / 20.48B`               | `87.59%`   | `13.29 GB/s` | `~76.6 MB/step` |
| `d3` | `43.6`  | `46.8% / 11.2%` | `150.65B / 20.60B`               | `87.97%`   | `13.37 GB/s` | `~78.4 MB/step` |

- 由于 No-MTP 每步仅 1 个查询 token（约为 `MTP k=2` 时的 `1/3`），且设备热缓冲（`device_buffer_size=2048`）吸收了 `~88%` 访存，单卡每稀疏层实际跨 PCIe 加载仅 `~2.56 MB`，净暴露在关键路径上的加载延迟仅约 `~1.5 – 2.5 ms/step`。

### 3.2 为什么 Baseline 3（原生无卸载）反而比 HiSparse 慢 `0.87 ms`？

Baseline 3 背负了两项合计 `+6 ~ +8 ms/step` 的额外成本，彻底掩盖了 HiSparse 的加载开销：

1. **配置失配导致的同步 RPC 风暴（主因，约** `+5–6 ms/step`**）**：
   - HiSparse 显式配置了 `MAIN_D_STORE_ROLE=none`（D 端 0 次 Store 调用），而 Baseline 3 D 端仍保留了 `MooncakeStoreConnector(kv_consumer)`。
   - Baseline 3 D 端 KV 水位持续紧贴 `95.0%` 防抢占线，导致平均 `D_wait = 38.6` 条请求在 D 端排队等待准入；调度器在每个步进周期对等待队列反复发起同步 `lookup_exists` RPC。
   - `[900, 1800)s` 实测统计：Baseline 3 4 台 D 共发出 `213,976` **次** `lookup_exists` **RPC（扫描** `2.506 亿` **key），累计同步阻塞** `447.93 s`（均值 `2.09 ms/次`，折合每台 D 每秒阻塞 `124 ms` **=** `12.4%` **墙钟时间**），直接推高单步 ITL `~5–6 ms/step`；并因排队过长引发 `2,750` 次 `nixl_p_expired`（NIXL 平均传输耗时 `27.5 ms` vs HiSparse `20.5 ms`）。
2. **并行拓扑差距（约** `+2–3 ms/step`**）**：
   - Decode 属显存带宽受限负载：`TP8 × PP1` 单卡 MoE/Dense 权重读取量仅为 `PP2 × TP4` 的一半（`bs=32` Trace：`Humming MoE` `300.4 µs/层` vs `476.3 µs/层`），同时 `PP2` 还额外引入跨机 `ncclSendRecv` 通信开销。

---

## 4. 根因剖析二：UKV `hg20_1m` 的 ITL 为什么慢到 `61.64 ms`？

### 4.1 同构 `PP2×TP4` 按 `Running` 并发桶对比（UKV `hg20_1m` vs Baseline 3）

从本次实测日志（`pair_g1 decode.log` vs Baseline 3 `d0_r0.log`，`[300, 1800)s` 有效区间）按相同 `Running` 并发分桶计算隐含单步耗时（\(\text{step\_ms} = \text{Running} / \text{gen\_tok\_s} \times 1000\)）：

| `Running` 并发桶         | **Baseline 3 No-MTP** `step_ms` (均 / p50) | **UKV** `hg20_1m` **No-MTP** `step_ms` (均 / p50) | **同并发增量 (**`UKV − Base 3`**)**        |
| :-------------------: | :---------------------------------------: | :----------------------------------------------: | :-----------------------------------: |
| `[0, 10)` (均 `6.6`)   | `17.88 / 17.88 ms`                        | `26.41 / 23.80 ms`                               | `+8.53 ms` **(**`p50 +5.92 ms`**)**   |
| `[10, 20)` (均 `15`)   | `27.72 / 26.36 ms`                        | `34.89 / 35.45 ms`                               | `+7.17 ms` **(**`p50 +9.09 ms`**)**   |
| `[20, 30)` (均 `24`)   | `38.02 / 38.58 ms`                        | `43.28 / 42.68 ms`                               | `+5.26 ms` **(**`p50 +4.10 ms`**)**   |
| `[30, 40)` (均 `35`)   | `45.50 / 44.68 ms`                        | `53.82 / 53.11 ms`                               | `+8.32 ms` **(**`p50 +8.43 ms`**)**   |
| `[40, 50)` (均 `44.5`) | `49.86 / 48.50 ms`                        | `65.40 / 60.80 ms`                               | `+15.54 ms` **(**`p50 +12.30 ms`**)** |
| `[50, 60)` (均 `52.5`) | `53.42 / 52.80 ms`                        | `68.54 / 70.24 ms`                               | `+15.12 ms` **(**`p50 +17.44 ms`**)** |
| `[60, 70)` (均 `63`)   | `56.95 / 56.95 ms`                        | `80.58 / 80.58 ms`                               | `+23.63 ms`**!**                      |

> **关键形态**：低并发已有 `+5–6 ms` 底座差；一旦 `Running >= 40`，差距呈**显著超线性放大至** `+15.5 ~ +23.6 ms`（而在 256K 开启 `PP_BLOCK_TABLE_SHADOW=1` 的离线 `bs=64` 对标中，`UKV hg20` 反而比 `Baseline 3` 快 `−5.4 ms`）。

### 4.2 三大定量根因拆解

#### 根因 ①（头号元凶，`+6 ~ +12 ms/step`，随并发线性爆炸）：1M 下关闭 `PP_BLOCK_TABLE_SHADOW=0` 引发的无裁剪全宽块表 H2D 拷贝风暴

- **机制定位**：Baseline 3 的堆叠表（stacked family）在 `vllm/v1/worker/block_table.py:1500` 执行 `family.commit_rows(start, end, active_cols=active_cols)`，按当前批次最长序列裁剪列宽；而 UKV 拆分出的 **17+ 张 standalone** `BlockTable` 在 `UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=0` 时全部回退到 `block_table.py:756`：
  ```python
  self.block_table.gpu[start:end].copy_(self.block_table.cpu[start:end], non_blocking=True)
  ```

  此处**完全没有** `active_cols` **裁剪**，且 `PP2` 每次相位切换 `_claim_device_block_tables()` 都会把全部活跃行重新标脏！
- **精确字节核算（由** `ukv_hg18_pp0` **256K Trace 反推 1M 实测）**：
  - 在 256K（`bs=32` = `16` 行/微批）下，单微批固定拷贝 `5×4 MiB`（`block_size=4`）+ `4×2 MiB`（`block_size=8`）+ `8×256 KiB`（`block_size=64`）= `30.0 MiB / 16 行 = 1.875 MiB/行/微批`；
  - 扩至 **1M（列宽** `×4`**）** 后，膨胀为 `7.5 MiB/行/微批`：
    - `Run = 44`（每 phase `22` 行）→ 单微批 `165 MiB`，两阶段合计 `330 MiB/step`（单机 4 张 D 卡并发 `1.32 GB/step` 争抢同一 NUMA PCIe 根复合体）；
    - `Run = 66`（每 phase `33` 行）→ 单微批 `247.5 MiB`，两阶段合计 `495 MiB/step`（单机 4 卡 `1.98 GB/step`）；
  - 而在 256K 开启 `PP_BLOCK_TABLE_SHADOW=1` 的 `ukv_hg20` 中，每微批 H2D 仅 `1.61 MiB`（`0.14 ms/mb`），降幅达 `−95.1%`。

#### 根因 ②（固定底座，`+4 ~ +5.5 ms/step`）：UKV 双趟稀疏 Attention 与 16,384 页位图/元数据额外核开销

由 `ukv_hg20_v2_pp0/pp1` 的 `bs=32` Trace 归一化到单步（2 微批）：

- `get_mla_metadata_kernel` **重复发射**：每微批调用 `35` 次（`1.37 ms/step` vs Baseline 3 `0.16 ms/step`），净多耗 `+1.21 ms/step`；
- **UKV 检测/发布/映射/分组/写回 +** `tokbuf_fill`：8,192 页下合计 `~3.28 ms/step`（含 `ukv_tokbuf_fill` `~1.04 ms/step` + `ukv_publish_miss_pages` `~0.66 ms/step` + `ukv_detect/mark/map/group` `~1.58 ms/step`）；扩展至 **16,384 页** 后，`ukv_mark_miss_pages_counted_kernel` 共享内存清零翻倍（`32 KB → 64 KB`），`ukv_publish_miss_pages_kernel` 与 `ukv_emit_group_pages_kernel` 扫描位图字数翻倍（`256 → 512` words）；
- **双趟 FlashMLA + Merge**：每层拆分 local + remote 两趟稀疏注意力并合并，相比单趟原生 FlashMLA 多出额外核启动与归并开销。

#### 根因 ③（在线运行劣化，`+2.5 ~ +4 ms/step`）：同机 P 卡 100% 满载争抢 Peer Fetch + 负载不均 + 懒捕图尖峰

- **同机 P 卡 100% 满载**：`4P4D` 1M 下 UKV 的 P 卡全部打满 `P_gpu_util = 100.0%`、`P_wait = 87.7`（HiSparse `79.8% / 38.5`，Baseline 3 `76.9% / 34.3`）。UKV Peer Fetch 持久拷贝核驻留在 P 卡 MPS 上下文中，P 卡 100% 满载直接拉长拷贝响应时间并阻塞 D 卡 `ukv_wait_completion_in_graph_kernel`；
- **4 对并发不均与在线懒捕图**：4 对 Pair 间稳态步时分化显著（`pair_g4` `49.3 ms`、`pair_g1` `56.9 ms`、`pair_g2` `59.9 ms`、`pair_g3` `63.7 ms`），且 `hg20` 尚未将 `graph-front` 捕获前移至 warmup，运行期首次命中新 `(bucket, num_decodes)` 会触发一次性 `~800 ms` 捕图停顿，拉高客户端 p90/均值。

---

## 5. 优先整改清单（消除数据失真与解锁 1M 性能）

| 优先级    | 目标版本              | 具体改动                                                                                                                                                                                    | 预期收益                                                                                                                   |
| :----: | :---------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------- |
| **P0** | **UKV** `hg20_1m` | 在 `vllm/v1/worker/block_table.py:756` 对 standalone `BlockTable.commit_block_table()` 增加 `active_cols` 列宽裁剪（0 额外 HBM），或将 `shadow_rows` 缩至 `64` 重新开启 `UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1` | 1M 每步 H2D 拷贝骤降 **85–95%**（`330–495 MiB → <30 MiB`），高并发 ITL 立降 `~8–12 ms`                                               |
| **P0** | **Baseline 3**    | 统一对齐 `MAIN_D_STORE_ROLE=none`（与 HiSparse、UKV 完全对称）                                                                                                                                      | 消除 `213,976` 次无效 `lookup_exists` RPC 阻塞与 `2,750` 次 `nixl_p_expired`，还原真实 ITL（预计 `~41–43 ms`，恢复原生基线快于 HiSparse 卸载的合理排序） |
| **P1** | **UKV** `hg20_1m` | 将 `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` 中 `ukv_emit_group_pages_kernel` 的连续块分配修复与 `16384` 页 opt-in 改动合入主线树                                                              | 彻底根治 1M 上下文跨 8192 页边界的 `writeback copy slot exceeds int32` 崩溃                                                          |
| **P1** | **UKV** `hg20_1m` | 将 `graph-front` 捕获前移至启动 warmup（消除运行期 `~800 ms` 懒捕图尖峰），并在 1M 高上下文压测中同步对标 `5P3D` 缓解 P 卡 100% 满载对同机 Peer Fetch 持久核的争抢                                                                      | 消除在线 p90/p99 抖动并显著降低 TTFT 与 `wait_completion` 尾延迟                                                                      |

---

## 6. 实验归档与日志索引

### 6.1 本次主实验归档（`4P4D · P256 · No-MTP · 1M · 0.35–0.65`）

- **HiSparse (**`A8p2`**,** `u97`**,** `wm05`**,** `nostore`**)**：  
`28.12.25.175:/dockerdata/ukv3m/agentx_repro/runs12n/hisparse_4p4d_nomtp_A8p2_u97_wm05_nostore_1m_traj035_065_p256_20261120/`
- **Baseline 3 (**`E8m`**,** `u90`**,** `wm05`**)**：  
`28.12.25.175:/dockerdata/ukv3m/agentx_repro/runs12n/baseline3_nonukv_nomtp_4p4d_E8m_wm05_8nic_1m_traj035_065_p256_20261120/`
- **UKV** `hg20_1m` **(**`4P4D`**,** `u88`**,** `wm05`**,** `shadow=0`**)**：  
`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs4p4d/ukvhg20_1m_nomtp_4p4d_wm05_8nic_1m_traj035_065_p256_r4_20261120/`

### 6.2 隔离编排脚本与 1M 编译产物

- 编排目录：`{28.12.27.89, 28.12.25.175}:/dockerdata/ukv3m/agentx_repro/experiments/highctx_070_095_4p4d_20261120/`
- UKV 1M 树与扩展：Cluster 1 全 8 节点 `/dockerdata/ukv3m/agentx_repro/trees/{hg20_1m, hg20_1m_ext}`（本地编译源码 `/dockerdata/ukv_hg20_1m_build/csrc/`）
- `bs=32` `torch.profiler` 参照 Trace：`/dockerdata/ukv3m/agentx_repro/runs4p4d/fixedbs_traces_bs32_20261119/`

### 6.3 附：取消前已自然完赛的 `0.70–0.95` + MTP `4P4D` HiSparse 归档（参考）

- `P256`：`28.12.25.175:/dockerdata/ukv3m/agentx_repro/runs12n/hisparse_4p4d_A8p2_u97_wm05_nostore_1m_traj070_095_p256_20261120/`（`[900,1800)s` 输出 `3,667.7 tok/s`，TTFT `38.15 s`，ITL `27.6 ms`，0 抢占）
- `P320`：`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs12n/hisparse_4p4d_A8p2_u97_wm05_nostore_1m_traj070_095_p320_20261120/`（`[900,1800)s` 输出 `3,378.4 tok/s`，TTFT `70.26 s`，ITL `24.9 ms`，0 抢占）
