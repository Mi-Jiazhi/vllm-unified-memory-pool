# PLAN：GLM-5.1 Unified KV (`page=16` + `addressing=token`) 解码 ITL 根因拆解与双方向优化方案（2026-11-13）

## 0. 背景、核心结论与目标

### 0.1 问题起源

在 [`REPORT_glm51_ukv_kc1_adaptation_and_2p2d_20261112.md`](REPORT_glm51_ukv_kc1_adaptation_and_2p2d_20261112.md) §4.4 的 32 卡 `2P2D`（`PP2 × TP4`）AgentX 实测中，将 GLM-5.1-FP8 的 39 个 Partial MLA 层存储页从 `64` token 缩小至 `16` token 并开启词元级暂存区（`UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16` + `UNIFIED_KV_STAGING_ADDRESSING=token`）完美兑现了显存容量目标（单 P 容量 `600K → 960K tokens` **+60%**；单 D Staging 从 `6.0 GiB` 降至 `186.3 MiB`，D 容量 `491.9K → 980.5K tokens` **+99%**），但线上 AIPerf 客户端观测到单用户解码 **ITL p50 从 `35.06 ms`（`UKV-64`）上升至 `45.33 ms`（`UKV-16`）**（原生 `Baseline` 为 `25.28 ms`）。

从算法与硬件微架构第一性原理出发，DeepSeek Sparse Attention（DSA / `FlashMLASparse`）在解码阶段本身就是 **Token-Level 间接寻址**（按扁平词元索引表逐行 TMA 加载 `656 B`），不存在按页遍历的核内开销；因此物理页从 `64` 缩至 `16` 理应不会拖慢解码算子。

### 0.2 `torch.profiler` 受控稳态实验与线上遥测交叉验证结论

通过构建无预填充干扰、无在途 Handoff 的受控纯解码稳态实验（`16K` 上下文、`ignore_eos=True`、`bs=8` 与 `bs=16` 严格同并发对齐，采集 `Worker_PP0_TP0` Kineto Timeline），并与线上 AgentX 1Hz 遥测交叉切片，**100% 证伪了“稀疏注意力算子因页变小而变慢”的旧假设**，精确定位出 `25 ms → 35 ms → 45 ms` 三级延迟的真实构成：

1. **在无新请求接入的纯 Decode 稳态下，`page=16 + token寻址` 完全不比 `page=64` 慢，在 `bs=16` 下反而比 `page=64` 快 18%（有效 ITL `32.59 ms` vs `39.58 ms`）**：
   - **稀疏注意力算子大幅加速（`2.9×`）**：单趟融合 `flash_fwd_splitkv_mla_fp8_sparse_kernel`（含核内 `extra_kv_wait` 等待远端持久化拷贝）单层中位耗时从 `page=64, page寻址` 的 **`266.3 us`** 降至 `page=16, page寻址` 的 **`189.2 us`**，并在开启 `addressing=token` 后进一步骤降至 **`92.0 us`**（39 层合计从 `11.64 ms` 降至 **`3.64 ms`**，几乎追平 `UKV=OFF` 本地全驻留的 `84.9 us` / `3.31 ms`！）。原因是：① 整页搬运的热候选页从 64 行减至 16 行，远端 NVLink TMA 传输字节数锐减；② 暂存区从 `6.0 GiB` 压缩 $33\times$ 至 `186.3 MiB`，远端稀疏行紧凑排布，极大提升了 GPU L2 Cache 命中率。
   - **但 `addressing=token` 引入了 `+4.19 ms/stage` 的次要 Host 发射空泡**：因 `peer_fetch.py:1180` 对 `token_rows` 禁用了 `supports_fused_publish`，连带关闭了 `FUSED_PUBLISH`、`FUSED_GROUPING` 与 `GRAPH_FRONT`，使每层从 2 次内核发射退化为 **主线程 4 次发射 + C++ 准入线程 3 次分组发射（共 7 次发射，双线程争抢 CUDA Driver Mutex）**，单步 `cudaLaunchKernel` 从 `397.8` 增至 `503.1` 次，PP0 39 层 GPU 空闲空泡从 `1.77 ms` 增至 `5.96 ms`。
2. **线上 AgentX ITL p50 从 `35.1 ms` 升至 `45.3 ms` 的真正元凶（占 100% 线上劣化）：新请求 Handoff 接入 D 时的 `NixlPullConnectorWorker` 描述符 $4\times$ 扇出与模型主线程同步阻塞**：
   - 线上 1Hz 遥测按 `D_wait`（在途 Handoff 请求数）切分证实：当 **`D_wait == 0`**（无在途 Handoff）时，`UKV-16` 线上实时 ITL p50 仅为 **`30.5–32.5 ms`**，与 `UKV-64`（`29.6–30.4 ms`）完全一致！
   - 一旦有新请求接入（占 `P128` 窗口 **84%** 的时间），`page=16` 使单条 `68K` 请求在每个 TP Rank 上的 NIXL 静态热页散列描述符暴增至 **`~87,540` 个**（按 `_WARM_READ_CHUNK=1024` 切成 **86 个 UCX 传输句柄**）；而 D 容量翻倍至 `980K` 后消除了容量排队，使并发处于 `WAITING_FOR_REMOTE_KVS` 的请求数从 `0.66` 增至 `3.29` 条。模型执行主线程在每步 `run_host_slack_tasks()`（同步调用 `make_prepped_xfer` + `transfer`）和 `get_finished()`（同步遍历数十个句柄调用 `check_xfer_state`）上被严重阻塞，将单步间隔从 `77 ms` 直接拖慢至 **`117–167 ms`**（对应 ITL `43–66 ms`）。

### 0.3 本计划优化目标

在不损失任何精度与容量收益（保持 P `960K` / D `980K` tokens）的前提下，分两个正交方向彻底消除解码侧 Host 阻塞与发射空泡：

| 优化方向 | 解决的核心瓶颈 | 预期收益（可独立验证） |
| :--- | :--- | :--- |
| **方向 1：D 侧静态热页 Handoff 区域合并 + 独立后台 NIXL 线程** | 消除单请求 `87.5K` 微描述符扇出，并将 `make_prepped_xfer` / `transfer` / `check_xfer_state` 100% 移出模型主线程 | 单请求 NIXL 描述符减少 **~$30\times$**（`87.5K → ~2.8K`），模型主线程 Handoff 阻塞降至 **`< 0.05 ms/步`**，线上 `UKV-16` ITL p50 从 **`45.3 ms` 压回 `~30–32 ms`**（单用户解码提速 **+40%+**） |
| **方向 2：`addressing=token` 融合发布/分组 + `GRAPH_FRONT` 整段捕获** | 为 `token_rows` 恢复 `detect_mark` 融合、恢复 `FUSED_GROUPING`（消除 C++ 线程 3 个分组核与驱动锁竞争）并收入 `LayoutGraph` | 单步 `cudaLaunchKernel` 从 **`503` 降至 `< 30` 次**，每阶段 39 层 Host 空泡从 **`5.96 ms` 压至 `< 1.0 ms`**，纯解码稳态 ITL 再降 **`~3–4 ms`**（至 **`~27–28 ms`**，逼近原生全驻留 `25.3 ms`！） |

### 0.4 实验纪律

- 所有测试机器（8×H20-3e 141 GB 同构节点）硬件、驱动、镜像、权重与数据完全一致，**不安排任何测量机器间差异或交换机器重跑的档位**。
- 单次运行波动参考为 **±2%**，判定阈值统一采用 **3%**：`|差| > 3%` 下结论，以内记为“在波动内”。
- 每个优化方向均提供独立环境变量开关，先用 `< 5 分钟` 受控微基准 + `torch.profiler` 门禁验证微观指标达标，再合入跑 32 卡 `2P2D` AgentX 端到端验证。

---

## 1. 实验数据基线存档（2026-11-13 实测）

所有受控实验脚本、汇总 JSON 与原始 `*.pt.trace.json.gz` 均已归档于 `/dockerdata/ppbubble_val/ctb/decode_prof_20261113/`：

- 压测驱动脚本：[`run_true_bs32_profile.py`](file:///dockerdata/ppbubble_val/ctb/decode_prof_20261113/run_true_bs32_profile.py)
- Kineto 微秒级拆解脚本：[`dissect_decode_traces.py`](file:///dockerdata/ppbubble_val/ctb/decode_prof_20261113/dissect_decode_traces.py)
- 四组 Trace 目录：`bs16_ukv_off/`、`bs16_p64_page/`、`bs16_p16_page/`、`bs16_p16_token/`（以及满载 `true_ukv_off/`）

### 1.1 受控纯 Decode 稳态四臂对照表（`16K` 上下文，MTP `k=2`，`D_wait == 0`）

> 注：在 `PP=2` 交替解码节拍（`VLLM_V1_PP_DECODE_CADENCE=1`）下，`bs=16` 在跑请求对应每个节拍相位 `8` 条请求、`8 × 3 = 24` 个查询词元，恰好对齐线上 AgentX 高负载单相位批次规模。

| 指标维度 | ① `UKV=OFF` (原生静态全图) | ② `UKV page=64` (`addressing=page`) | ③ `UKV page=16` (`addressing=page` 消融) | ④ `UKV page=16` (`addressing=token` 现网) |
| :--- | ---: | ---: | ---: | ---: |
| **`bs=8` 每请求步间隔 p50** | 40.64 ms | 68.84 ms | 74.82 ms | 72.87 ms |
| **`bs=8` 有效 ITL p50** (`step / MTP_acc`) | **15.27 ms** | **28.83 ms** | 31.32 ms | **30.77 ms** |
| **`bs=8` 解码总产出吞吐** | 523.4 tok/s | 277.0 tok/s | 254.8 tok/s | 260.5 tok/s |
| **`bs=16` 每请求步间隔 p50** | 49.62 ms | 97.24 ms | 91.47 ms | **79.99 ms** (**−17.7%** vs ②) |
| **`bs=16` 有效 ITL p50** (`step / MTP_acc`) | **18.89 ms** | 39.58 ms | 37.11 ms | **32.59 ms** (**−17.7%** vs ②) |
| **`bs=16` 解码总产出吞吐** | 851.0 tok/s | 406.1 tok/s | 430.4 tok/s | **487.7 tok/s** (**+20.1%** vs ②) |
| **PP0 39 层前向总跨度 p50** (`bs=16` Trace) | **24.90 ms** | 35.48 ms | 34.56 ms | 36.22 ms |
| ├─ **PP0 39 层 GPU 算子忙碌时间** (`GPU_busy`) | **24.13 ms** | 33.44 ms | 33.23 ms | **29.73 ms** (**−3.71 ms** vs ②) |
| └─ **PP0 39 层 Host 发射/同步空泡** (`Bubble`) | **0.76 ms** | **1.77 ms** | **1.27 ms** | **5.96 ms** (**+4.19 ms** vs ②) |
| **单层 `FlashMLA` 稀疏核耗时 p50** | **84.9 us** (`3.31 ms`/步) | **266.3 us** (`11.64 ms`/步) | **189.2 us** (`7.43 ms`/步) | **92.0 us** (`3.64 ms`/步) |
| **单步 `Humming MoE` 总耗时** (64 次调用) | 12.30 ms | 10.70 ms | 10.92 ms | 10.33 ms |
| **单步 `Indexer` (`mqa_logits` + `topk`)** | 1.83 ms | 1.99 ms | 1.98 ms | 2.01 ms |
| **单步 `UKV Detect` + `TokBuf Fill`** | 0 | `0.56 + 2.03 = 2.59 ms` | `0.54 + 1.65 = 2.19 ms` | `0.46 + 1.48 = 1.93 ms` |
| **单步 `UKV Publish & Map`** | 0 | `0.77 ms` (`publish_and_map`) | `0.71 ms` (`publish_and_map`) | **`1.33 ms`** (3 个非融合核) |
| **单步 `UKV Group & Writeback`** | 0 | 1.72 ms | 2.45 ms | 1.33 ms |
| **单步 `cudaLaunchKernel` 调用次数** | **17.8** | 397.8 | 399.1 | **503.1** (**+105.3** vs ②) |
| **单步 `cudaGraphLaunch` 调用次数** | **0.9** (整段单图) | 70.2 | 70.2 | 70.2 |

### 1.2 线上 32 卡 AgentX `P128` 遥测按在途 Handoff (`D_wait`) 切分表

对 [`ukv_2p2d_glm51_hum2_p128`](file:///dockerdata/ppbubble_val/ctb/remote/runs/ukv_2p2d_glm51_hum2_p128)（64-tok）与 [`ukv_2p2d_glm51_p16_hum3_p128`](file:///dockerdata/ppbubble_val/ctb/remote/runs/ukv_2p2d_glm51_p16_hum3_p128)（16-tok）在 `[300, 1800)s` 稳态窗口内的 1,500 个 1Hz 采样点逐秒计算真实步间耗时与实时 ITL：

| `D_wait` 分桶（D 等待队列深度） | `UKV-64` 样本占比 | `UKV-64` 步间隔 p50 | `UKV-64` 实时 ITL p50 | `UKV-16` 样本占比 | `UKV-16` 步间隔 p50 | `UKV-16` 实时 ITL p50 | 物理含义与差异解释 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`D_wait == 0`** | 5.8% | `71.4–74.6 ms` | **`29.6–30.4 ms`** | 16.0% | `76.9–80.2 ms` | **`30.5–32.5 ms`** | **无 Handoff 纯解码：两者 ITL 完全一致（~31 ms）** |
| **`D_wait == 1`** | 10.3% | `76.9–84.5 ms` | `31.9–35.2 ms` | 16.6% | `94.1–95.8 ms` | **`37.0–38.8 ms`** | 1 条请求分片拉取热页，`UKV-16` 描述符 $4\times$ 开始阻塞主线程 |
| **`D_wait == 2..3`** | 36.8% | `80.0–83.3 ms` | `33.3–33.5 ms` | 30.0% | **`105.9 ms`** | **`42.9–43.1 ms`** | `UKV-16` 2–3 条请求均在跑 UCX 分片；`UKV-64` 多为容量排队 |
| **`D_wait >= 4`** | 47.0% | `79.6–83.3 ms` | `32.3–32.7 ms` | 37.4% | **`155.2–166.7 ms`** | **`64.3–66.1 ms`** | `UKV-64` 因 `capacity` 挂起（`deferred=0.66`）；`UKV-16` 全部并发跑 UCX（`deferred=3.29`），主线程严重停顿 |
| **`[300,1800)s` NIXL 汇总** | — | `143K–154K` 句柄 | `xfer_sum = 5.5K s`<br>`post_sum = 446 s` | — | **`262K–292K` 句柄** | **`xfer_sum = 15.6K s`**<br>**`post_sum = 872 s`** | 单句柄平均 `1,018` 个 `10.5 KB` 微描述符，UCX 带宽从 `502 MB/s` 跌至 `188 MB/s` |

---

## 2. 方向 1 设计：消除 D 侧静态热页 Handoff 描述符膨胀与模型主线程阻塞

### 2.1 宏观设计原理

在分离式推理的预填充至解码交接（Handoff）阶段，数据面传输与模型前向计算共享同一 Worker 进程的地址空间，但在硬件资源（RDMA/NVLink DMA 引擎 vs. SM Tensor Core）上完全正交。要实现“零主线程干扰”的静态热集交接，需同时在**空间粒度**与**控制线程**两个维度解耦：
1. **按物理连续区域聚合散列描述符（Contiguous Region Coalescing）**：当生产者与消费者均采用重叠通用块（Universal Block）布局且生产者已完成跨层冷热重排（Permutation）时，同一通用块内同属一个区域的数十个模型层在源端与目的端均物理连续，应合并为单条百 KB 级连续块传输描述符，从源头将散列描述符数量削减一个数量级以上。
2. **单所有者后台传输线程（Single-Owner Background Transfer Thread）**：将底层通信库（如非线程安全的 UCX Worker）的所有描述符准备、分片投递、完成状态轮询与句柄释放集中到单一专用后台线程执行，模型主线程仅通过无锁队列/轻量互斥字典投递任务并读取已完成请求集合，使每步主线程控制面开销恒定为 $O(1)$ 微秒级。

### 2.2 代码现状定位与瓶颈量化

在 `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py` 与 `base_worker.py` 中：
1. **双倍微描述符拆分（`pull_worker.py:681-712` `_read_static_warm_blocks`）**：
   - **Group 0（全量组：每阶段 19/20 个 Indexer 层 + 1 个 MTP 草稿层）**：这 20–21 层在每个 Universal Block 的 `Region 0`（共 `379,904 B`）内**严格物理相邻**，且 `source_block` 与 `target_block` 对组内所有层完全相同。但当前循环 `for layer_name in group.layer_names:` 将每个块拆成了 **20–21 个 `8,448 B`–`41,984 B` 的独立层描述符**（`68K` 请求单阶段产生 `1,062 × 20 = 21,240` 个描述符）。
   - **Groups 1..39（39 个 Partial MLA 层，`16` tok/页 = `10,496 B`）**：开启 `UNIFIED_KV_PRODUCER_C4A_PERMUTE=1` 后，Producer 已将每层的私有热页全部置换至请求尾部的同一批物理 Universal Block $B^{\text{src}}_k$；Consumer 的 `C4ABundleAllocator` 同样按层同步分配同一批物理 Universal Block $B^{\text{dst}}_k$。在这批块上，39 个层的 `10,496 B` 切片在 P 与 D 两侧都连续拼成完整的 **`409,344 B` `Region 1` 块**！但当前代码仍逐层生成 `39 × 1,700 = 66,300` 个 `10,496 B` 微描述符。
   - 两者合计每条 `68K` 请求每个 TP Rank 生成 **`87,540` 个描述符**，按 `_WARM_READ_CHUNK=1024` 切成 **86 个 NIXL 句柄**！
2. **模型主线程同步分片与轮询阻塞**：
   - 首片在 `start_load_kv → _read_static_warm_blocks`（主线程）同步调 `make_prepped_xfer` + `transfer`（`~3 ms`）；
   - 后续 85 片挂入 `register_host_slack_task(self._post_warm_slack)`，在每步 `PP0` `gpu_model_runner.py:6601` / `PP1` `gpu_worker.py:1145` 等待对端阶段前同步耗费至多 `_WARM_SLACK_BUDGET_MS = 10 ms` 调 `make_prepped_xfer`（一旦本阶段计算未完全被对端掩盖，这 `6–10 ms` 直接计入步长！）；
   - 每步 `get_finished`（`base_worker.py:2283 → _pop_done_transfers`）在主线程同步遍历所有在途请求的数十个句柄调用 `nixl_wrapper.check_xfer_state(handle)`、`get_xfer_telemetry(handle)` 与 `release_xfer_handle(handle)`。

### 2.3 具体实施方案

#### 模块 1A：Universal Block 级 `Region 0` / `Region 1` 描述符聚合（开关：`UNIFIED_KV_NIXL_COALESCE_REGIONS=1`，默认开启）

1. **握手阶段注册 Region 级 DList（`base_worker.py`）**：
   - 在 `register_kv_caches`（`base_worker.py:1145`）与 `_nixl_handshake`（`base_worker.py:1880`）中，除保留细粒度 `packed_layer_regions`（用于未重排的前缀缓存命中页回退）外，针对 Packed Universal Block 布局额外构建一张 **`packed_bundle_regions` 描述符表**：
     - 对 `Region 0`（Full/Indexer + Draft MLA 连续区，偏移 `0`，长度 `379,904 B`）每个物理块注册 1 个描述符；
     - 对 `Region 1`（本阶段 39 个 Partial MLA 连续区，偏移 `0`，长度 `39 × 10,496 = 409,344 B`）每个物理块注册 1 个描述符。
   - 内存注册零额外开销（复用已注册的同一块 `kv_caches_base_addr` 大虚拟区，仅增加 `prep_xfer_dlist` 索引表，`75,002 × 2` 项远小于原 `75,002 × 60` 项！）。
2. **`_read_static_warm_blocks` 智能聚合（`pull_worker.py:680`）**：
   - **Group 0（多同构层共享同一组块表）**：直接发射 `Region 0` 块级描述符，每 64 tokens 从 **20–21 个描述符降为 1 个描述符**；
   - **Groups 1..39（单层 Partial MLA 组）**：按热页序号 $i \in [0, W)$ 扫描本阶段 39 个组：
     - 若在位置 $i$ 上，本阶段全部 39 个层的 `source_block_ids[i]` 全相等（记为 $s_i$）且 `target_block_ids[i]` 全相等（记为 $t_i$）——这在 `C4A_PERMUTE` 私有热块上 **100% 成立**——则直接发射 **1 个 `Region 1` 块级描述符 `(t_i, s_i)`**（单次连续搬运 `409,344 B`），替代原来的 **39 个 `10,496 B` 层级描述符**！
     - 仅对不满足跨层同块条件的位置（例如未参与重排的 APC 本地前缀命中块 $[0, h)$），回退发射原有的 `packed_layer_regions` 层级描述符。
   - **进一步合并相邻物理块**：对连续递增的 `(s_i, t_i)` 区间，在单次 `prep_xfer_dlist` 粒度固定时，仍按块描述符批量传入，但单请求总描述符数已从 **`87,540` 暴降至 `1,062 + 1,700 = 2,762` 个（压缩 $31.7\times$！）**，配合 `_WARM_READ_CHUNK = 2048` 仅需 **2 个 NIXL 句柄**即可发完整个 `68K` 请求！

#### 模块 1B：`NixlPullConnectorWorker` 独立后台传输与轮询线程（开关：`UNIFIED_KV_NIXL_BG_PULL_THREAD=1`，默认开启）

1. **UCX 线程安全边界与单所有者模型**：
   - 注意 `pull_worker.py:62` 历史注释指出的关键约束：当多个线程并发操作同一个 `nixl_wrapper`（底层同一个 UCX `ucp_worker_h`）时，`ucp_worker_arm` / `make_prepped_xfer` 会触发竞态崩溃。
   - 因此严禁“主线程调 `check_xfer_state` 的同时后台线程调 `make_prepped_xfer`”！必须采用 **带细粒度可重入互斥锁 `self._nixl_lock` 的后台驱动模型**：
     - 握手期（`add_remote_agent` / `prep_xfer_dlist`，低频）与后台线程共享 `self._nixl_lock`；
     - 稳态运行期的 **全部静态热页 `make_prepped_xfer`、`transfer`、`check_xfer_state`、`get_xfer_telemetry`、`release_xfer_handle` 以及 `_flush_warm_releases` 的 `send_notif`** 统一交由单驻留后台线程 `_NixlWarmPullThread` 串行推进！
2. **数据流与主线程 $O(1)$ 交互协议**：
   - `start_load_kv → _read_static_warm_blocks`（主线程）：仅在纯 Python 中生成（已由模块 1A 压缩至 `~2.8K` 项的）`(req_id, local_handle, local_ids, remote_handle, remote_ids, release_payload)` 元组，推入 `self._warm_pull_queue: queue.Queue`，**不在主线程调用任何 `nixl_wrapper` C++ 方法，也不再注册 `host_slack` 任务**（主线程耗时 **`< 30 us`**）。
   - `_NixlWarmPullThread` 循环（释放 GIL 的 C++ 调用与 `0.5 ms` 条件等待交替）：
     1. 从 `_warm_pull_queue` 取出新请求，按 `_WARM_READ_CHUNK`（默认提至 `2048`）分片调 `make_prepped_xfer` + `transfer`（同时限制全局在途未完成分片句柄数上限 `_WARM_MAX_INFLIGHT_HANDLES = 8`，避免打爆 UCX 队列且保护 Peer-Fetch NVLink 带宽）；
     2. 轮询所有已投递句柄的 `check_xfer_state(handle)`，完成即回收句柄并累加遥测；
     3. 当某请求的所有分片均 `DONE` 时，将其 `req_id` 推入线程安全的 `self._bg_done_recving: queue.SimpleQueue[str]`（失败推入 `_failed_recv_reqs`）。
   - `get_finished`（主线程，每步调用）：仅非阻塞 `get_nowait()` 排空 `self._bg_done_recving`（耗时 **`< 5 us`**）！若请求在完成前被抢占/取消（`abort`），主线程将 `req_id` 加入取消集合，后台线程在下一轮循环跳过剩余分片并安全释放已投递句柄。

---

## 3. 方向 2 设计：支持 `addressing=token` 的融合发布/分组与 `GRAPH_FRONT` 整段图捕获

### 3.1 宏观设计原理

在分段图捕获的稀疏解码流水线中，每一层的理想执行形态是 **“1 次轻量 Host 元数据指针刷新 + 1 次包含‘缺失检测 $\rightarrow$ 请求发布 $\rightarrow$ 词元映射 $\rightarrow$ 融合注意力 $\rightarrow$ 亚页缓冲回填’的单图重放（Single Segment-Graph Replay）”**。要让词元级紧凑暂存区（`addressing=token`）也进入这一形态，必须解决两个耦合断点：
1. **消除重复遍历与跨线程分组驱动竞争**：缺失检测算子在扫描 `topk_indices` 时已掌握所有选中页与缺失页信息，应直接复用检测阶段产出的位图与行掩码累加器，单趟生成远端请求与准入规划器的压缩稀疏行（CSR）分组结构，使后台 C++ 准入线程无需在侧流上额外发射分组内核去争抢主线程的 CUDA Driver 锁。
2. **两阶段设备端前缀映射入图**：词元寻址下，各页在暂存区内的起始行号由全局“整页数 + 部分页置位行数”前缀和决定。由于所有缓冲区地址在步内固定、动态变化量全部驻留在设备内存中，该“前缀扫描发布 + 词元索引映射”完全满足静态 CUDA Graph 捕获条件（无 Host 条件分支、无动态形状分配），可直接并入每层的段内 CUDA Graph。

### 3.2 代码现状定位与瓶颈拆解

在 `bs16_p16_token` 的 Kineto Timeline 中，PP0 每步多出的 `4.19 ms` Host 空泡与 `105.3` 次 `cudaLaunchKernel` 精确来源于 `vllm/v1/unified_kv/peer_fetch.py:1180`：
```python
@property
def supports_fused_publish(self) -> bool:
    return hasattr(self._ext, "publish_and_map") and not self.token_rows
```
因为 `self.token_rows == True` 时返回 `False`，引发了**三重退化连锁反应**：
1. **`detect_mark` 退化为双核重扫**：`sparse_mla_split.py:1266` 中 `reservation = None`，导致先跑 `ukv_detect_compact_global_tokbuf`，紧接着在 `_publish_peer_fetch` 中又发射 `ukv_mark_miss_pages_counted_kernel` 从 HBM 重新读一遍 `[num_tokens, 2048]` 的 `topk_indices` 与 `is_remote`（每步多 39 次发射 + 重复读写）；
2. **`FUSED_GROUPING` 被迫失效（最大的驱动锁竞争源！）**：因为 `reservation` 为空，`prepared.fused_grouping` 为 `None`，导致后台 C++ 准入线程 `AdmissionWorker::group_pages_on_device`（`csrc/unified_kv_lru/unified_kv_lru.cu:8983`）在侧流上为每一层独立发射 3 个内核（`ukv_mark_group_pages`、`ukv_count_group_pages`、`ukv_emit_group_pages`），每阶段每步在后台线程多出 **117 次 CUDA Driver 发射**，直接与主线程的 `LayoutGraph` 重放争抢 CUDA Context 锁，制造了 Timeline 中 `per_token_group_quant_8bit_kernel` 与 `nvjet` 前平均 `90–130 us` 的大量微小空泡（累计 `~3.5 ms/stage`）！
3. **`GRAPH_FRONT` 无法开启**：检测与发布的 4 个内核全部留在 `LayoutGraph` 之外由 Python 逐个发射。

### 3.3 具体实施方案（开关：`UNIFIED_KV_TOKEN_FUSED_PUBLISH=1` & `UNIFIED_KV_MLA_GRAPH_FRONT=1`）

#### 模块 2A：为 `token_rows` 实现 `publish_and_group_token_rows` + 恢复 `FUSED_GROUPING=1`

1. **复用 `detect_mark_tokbuf`（零改动直接兼容）**：
   - `csrc/unified_kv_detect/unified_kv_detect.cu` 中的 `ukv_detect_mark_kernel`（已在提交 `42ad134263` 修复 >48 KiB 动态共享内存属性）完全独立于暂存区寻址方式：它单趟完成本地/远端分类、Token Buffer 命中解析，并同时向 `FusedPublishAccumulators` 写入 `bitmap`、`selected`、`row_mask_acc` 与 `selected_counts`！
2. **新增 `publish_token_rows_and_map`（`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`）**：
   - 为什么原 `ukv_publish_and_map_kernel`（`num_requests` 个 CTA 单核完成 publish + map）不支持 `token_rows`？仅因为 `ukv_emit_staging_rows` 需要跨所有请求的 `whole_out[0..total)` 与 `masks_out[0..total)` 做一次全局前缀和才能确定每页的 `staging_rows[p]`，单个请求的 CTA 在全局前缀和完成前无法立即做 `map`。
   - **最简零同步两核设计**（直接组合现有设备原语，无需跨 CTA Cooperative Launch）：
     - **Kernel 1：`ukv_publish_and_group_token_rows_kernel<<<1, 1024, 0, stream>>>`**（单 CTA 32 Warps，与现有 `ukv_publish_miss_pages_kernel` 完全同构，并合入 `ukv_publish_and_map_kernel` 的 `FUSED_GROUPING` 分支）：
       1. 读取 `acc.bitmap`、`acc.row_mask_acc`、`acc.selected_counts`，每请求 1 个 Warp 并行完成缺失页偏移扫描、Top-`full_pages` 整页拓宽（Widening），并调用现有的 `ukv_emit_staging_rows` 计算全局 `staging_rows_out[0..total)` 与 `wire_request->staging_rows[0..total)`，检查 `total_rows > max_staging_rows` 容量边界；
       2. 写入 IPC `FetchRequest` 并执行系统域 `ukv_release_store_u32(&control->request_ready, 1u)`（第一时间唤醒 Producer 侧持久化 TMA 行引擎开始跨卡拷贝！）；
       3. 紧接着（与 Producer 跨卡拷贝完全重叠！）扫描 `acc.selected` 与 `acc.selected_counts`，向 `packed` 缓冲区写出准入线程所需的 `selected_pages`、`miss_pages`、`token_counts` 与 `whole_flags`，并将 `acc.bitmap` / `acc.selected` 清零供下一层复用！
     - **Kernel 2：`ukv_map_staging_token_indices_kernel`**（复用现有已验证内核）：读取 Kernel 1 产出的 `offsets_out`、`page_ids_out`、`row_masks_out`、`staging_rows_out`，将 `(topk_indices, is_remote)` 映射为紧凑词元索引 `staging_token_indices` 与 `staging_token_counts`。
3. **打通 Python 预约链路（`peer_fetch.py` & `staging_provider.py`）**：
   - 将 `peer_fetch.py:1180` `supports_fused_publish` 放开支持 `self.token_rows`（受 `UNIFIED_KV_TOKEN_FUSED_PUBLISH=1` 控制，默认开启）；
   - 在 `staging_provider.py:reserve_publish` 中为 `token_rows` 传入 `step_row_bound` 进行预检；在 `_publish_peer_fetch` 的 `reservation is not None` 分支中，当 `token_rows=True` 时调用 `session.publish_token_rows_and_map(...)` 并填充 `fused_grouping` 返回给 `AdmissionWorker`！
   - **直接效果**：每层立即省去 `ukv_mark_miss_pages_counted_kernel`（-39 次发射/阶段）**并 100% 恢复 `FUSED_GROUPING=1`（彻底消灭后台 C++ 准入线程每阶段 117 次分组核发射与 CUDA Driver 锁争用！）**。

#### 模块 2B：开启 `UNIFIED_KV_MLA_GRAPH_FRONT=1` 将整条分裂解码链收入单张 `LayoutGraph`

1. 在 `staging_provider.py` 中，当 `reservation.deferred == True`（即 `GRAPH_FRONT=1`）且 `token_rows == True` 时，`FusedPublishLaunch.launch` 封装上述 `(ukv_publish_and_group_token_rows_kernel, ukv_map_staging_token_indices_kernel)` 两次内核发射（所有输入输出均为预分配持久张量，`fetch_seq` 通过 `before_replay` 回调或设备端自增槽位更新）。
2. 在 `sparse_mla_split.py:1765` 的 `segment()` 闭包中：
   - `front.launch()`（`detect_mark_tokbuf`）
   - `fused_launch.launch()`（`publish_and_group_token_rows` + `map_staging_token_indices`）
   - `io.pre()`（`Q` 吸收投影）
   - `_attend_single()`（单趟融合 `FlashMLA` + `extra_kv_wait`）
   - `tokbuf_fill`（亚页热词元缓冲回填）
   - `io.post()`（`V` 上投影）
   **全部 7 个算子被捕获进同一张 `LayoutGraph`**，每层在稳态解码时仅需 **1 次 `cudaGraphLaunch`**！
3. **配置默认化**：在 `common_mtp_burst_glm51_hum_p16.env` 的 `UKV_D_EXTRA_ENV` 中默认加入 `UNIFIED_KV_MLA_GRAPH_FRONT=1`。

---

## 4. 实施步骤、验证门禁与预期指标里程碑

### Step 1：实现并单测方向 2（`token_rows` 融合发布/分组 + `GRAPH_FRONT`）
1. **涉及文件**：
   - `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`（新增 `publish_token_rows_and_map`）
   - `vllm/v1/unified_kv/peer_fetch.py`、`vllm/v1/unified_kv/staging_provider.py`、`vllm/v1/unified_kv/sparse_mla_split.py`
   - `tests/kernels/test_unified_kv_peer_fetch.py`（新增 `test_publish_token_rows_and_map_matches_unfused_and_packs_grouping`，覆盖 `16,384` 页与 MTP $s_q=3$ 逐比特对齐）
2. **微基准 + `torch.profiler` 门禁（`< 5 分钟`）**：
   - 运行 `run_true_bs32_profile.py --mode ukv_p16_token_opt2 --target-bs 16`；
   - **通过标准**：
     - `dissect_decode_traces.py` 中单步 `cudaLaunchKernel` 从 `503.1` 降至 **`< 60`**（开启 `GRAPH_FRONT=1` 后 **`< 30`**）；
     - PP0 39 层 `GPU_idle_bubble` 从 `5.96 ms` 降至 **`< 1.5 ms`**；
     - 单层 `FlashMLA` 保持 **`~92 us`**，`bs=16` 稳态有效 ITL 从 `32.59 ms` 降至 **`~28–29 ms`**，`smoke_3m.py` 精度零误差。

### Step 2：实现并单测方向 1（D 侧 Handoff Region 聚合 + 独立后台 NIXL 线程）
1. **涉及文件**：
   - `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py`（注册 `packed_bundle_regions` + `_nixl_lock`）
   - `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`（Region 0/1 块级描述符聚合 + `_NixlWarmPullThread` 后台分片投递与完成轮询）
   - `tests/v1/unified_kv/` 新增静态热页 Region 聚合与取消/并发轮询单元测试（含 `UNIFIED_KV_PAGE_HASH=1` 逐页 SHA-256 校验，确保聚合传输与逐层传输字节 100% 一致！）
2. **Handoff 并发干扰微探针门禁（`< 5 分钟`）**：
   - 保持 `8` 条长请求处于持续解码（`ignore_eos=True`），同时连续注入 `16` 条 `64K` 新请求触发密集 NIXL Handoff（复现 `D_wait >= 4` 工况）；
   - **通过标准**：
     - `decode.log` 中 `KV Transfer metrics` 的单请求句柄数下降 **$> 15\times$**，单次传输吞吐从 `~190 MB/s` 提升至 **`> 1,500 MB/s`**；
     - 在密集 Handoff 注入期间，在跑 `8` 条解码请求的实时步间隔波动 **`< +5%`**（彻底消除此前 `77 ms → 167 ms` 的 `+116%` 停顿尖峰！）。

### Step 3：32 卡 `2P2D` AgentX 端到端回归（`P128` & `P192`）
- 在 32 卡（`g0` + `g1`）上运行 `P128` 与 `P192`（1800s 正式窗口，0 错误率）：
  - **解码侧验收指标**：AIPerf 端到端 **ITL p50 从 `45.3 ms` 降至 `~29–32 ms`（改善 −30%~−35%，优于 `UKV-64` 的 `35.1 ms`！）**，ITL p90 从 `70.4–80.9 ms` 压回 **`< 40 ms`**，单用户输出吞吐从 `22.1 tok/s/u` 提升至 **`31–34 tok/s/u`（+40%~+50%）**。
  - *(附注：与 P 侧协同演进)* 本计划聚焦解决解码侧 ITL；正如报告 §4.4 所量化，32 卡闭环总吞吐的另一独立上限是 P 侧 `MooncakeStore` 对 39 个 Partial MLA 层的 `4×` 散列微键放大（`734K–806K` 次 `load_get` RPC）。方向 1A 建立的“同阶段 Universal Block `Region 1` 跨 39 层连续切片聚合”机制同样可直接复用于 `mooncake/store/worker.py` 的 `_layer_slices` 读写路径，后续串联后可一并释放 P 侧 `960K` 容量带来的全局总吞吐增益。
