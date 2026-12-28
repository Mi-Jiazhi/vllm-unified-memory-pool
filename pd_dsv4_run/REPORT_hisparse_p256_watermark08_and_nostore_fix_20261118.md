# DeepSeek-V4-Pro `5P3D` HiSparse 零改码公平配置破壁报告：原生 `--watermark 0.08` 消除抢占与剥离 D 端冗余 `MooncakeStore` 同步探询风暴（2026-11-18）

前序根因剖析报告：[`pd_dsv4_run/REPORT_hisparse_d_preemption_cliff_and_upstream_status_20261117.md`](REPORT_hisparse_d_preemption_cliff_and_upstream_status_20261117.md)  
统一基线规范：[`pd_dsv4_run/BASELINE_NIXL_SPEC_ab12_and_pr53592_20261115.md`](BASELINE_NIXL_SPEC_ab12_and_pr53592_20261115.md)  
UKV 同口径对照报告：[`pd_dsv4_run/REPORT_nixlspec_aligned_4p4d_baseline_vs_5p3d_ukv_p384_20261116.md`](REPORT_nixlspec_aligned_4p4d_baseline_vs_5p3d_ukv_p384_20261116.md)  
实测归档目录：`28.12.25.81:/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/nixl_5p3d_hs_20261117/`

---

## 0. 核心结论摘要

针对前序报告揭示的 **`5P3D` HiSparse 在 `gpu_memory_utilization=0.90` 统一基线下于 `P256` 触发抢占后吞吐腰斩（稳态从峰值 `~3,800 tok/s` 暴跌至 `2,396.1 tok/s`）** 这一问题，为确保与 Unified KV（UKV）对标时**绝对公平、不引入任何代理侧硬编码条数限流（如 `<= 50` 条）且不修改一行引擎源码**，本报告系统完成了三阶段递进式机理验证与 64 卡实测破壁：

1. **排除热缓冲裁剪路线（理论与代码核算）**：
   - DeepSeek-V4-Pro（`index_topk = 1024`）开启 `MTP k=2`（`max_decode_query_len = 3`）时，默认 `device_buffer_size = 4,096` 行由 **`3,072` 行单步融合验证并集硬下界 + `1,024` 行跨步 LRU 滞留余量** 组成（`vllm/v1/hisparse/runtime.py:193-211` 强制校验 `>= 3,072`，无法在不拆碎融合算子或关闭 MTP 的前提下砍掉 `2K`）。
   - 单请求 GPU 池占用（`~800` 块）中热缓冲仅占 `32%`（`256` 块），其余 `68%`（`~544` 块）为未卸载的 \(O(L)\) Indexer/C128/SWA 常驻块；即便合法砍掉 `1K` 余量（`4,096 -> 3,072`），3 台 D 的无抢占上限仅从 `~180` 条微升至 `~197` 条（`+9%`），仍会被 `P256` 稳态 `~214–240` 条在途请求击穿，且牺牲跨步 LRU 命中率。

2. **阶段一实测（`B8m_5p3d_hs_wm08_nixl_p256`）：启用 vLLM 官方原生 `--watermark 0.08` 彻底清零抢占，但暴露出第二重控制面瓶颈**：
   - 核查确认 UKV 未使用 `--watermark`（保持 `0.0`，依靠专用 `50 GiB/机` 原位 Host Swap 吸收峰值）；对 HiSparse D 启用引擎原生公开参数 `--watermark 0.08`（对应实际 `48,458` 块池的 `10.0%` = `4,849` 块空闲保底余量，不含任何人工并发常数）。
   - **实测效果**：3 台 D 的 GPU KV 被精准钳制在 **`90.8%` 均值 / `91.90%` 峰值**，**全周期 30 分钟抢占从 `42` 次精确归 `0`**，脏页写回积压 `pending_page_transfers` 从 `18.5` 恢复至 `4.1`，最大词元间延迟 `ITL max` 从 `6,135.5 ms` **暴降 $37\times$ 至 `166.0 ms`**。
   - **新暴露的第二重瓶颈（控制面同步 `MooncakeStore` 空查风暴）**：稳态吞吐仍停留在 `2,397.3 tok/s`（单步耗时从 `95.5 ms` 涨至 `162–179 ms`）。定位根因为：当请求被水位门控拦截在 D 的 `waiting` 队列时，`Scheduler.schedule` **每一步**都先对队头请求调用 `MultiConnector.get_num_new_matched_tokens`；而 `MultiConnector` **无短路遍历全部子连接器**，导致即便第 0 个 `NixlConnector` 已 100% 匹配，仍继续调用第 1 个 `MooncakeStoreConnector` 对远端 Master 发起阻塞式 `lookup_exists` RPC（`[900, 1800)s` 内 3 台 D 发起 **`17,684` 次必不命中的无效探询，扫描 `6.70 亿` 个异构 key，CPU 主线程累计同步阻塞 `816.6 秒` = 单实例时间占比 `30.2%`**）。

3. **阶段二实测（`B8m_5p3d_hs_wm08_nostore_nixl_p256`）：移除 HiSparse D 上恒定 `0%` 命中的冗余 `MooncakeStoreConnector` + `--watermark 0.08`，稳态吞吐飙升 `+69.1%` 至 `4,053.2 tok/s`**：
   - 由于 HiSparse D 与非 HiSparse P 的 `@group` 异构导致 D 侧 `MooncakeStoreConnector` 永远 `0` 命中（`load_get:ok == 0`），而跨轮次全局前缀复用完全由 5 台 P 承担（且对照组 UKV 的 D 端同样不挂载 `MooncakeStoreConnector`），通过 `MAIN_D_STORE_ROLE=none` 将 D 简化为 `MultiConnector[NixlConnector, HiSparseConnector]`（纯配置调整、零改码、连接器职责与 UKV 完全对称）。
   - **实测效果**：D 侧同步 RPC 阻塞从 `816.6 s` **彻底归 `0.0 s`**，单步验证耗时回归纯硬件 CUDA Graph 步长（`78–88 ms`），**`[900, 1800)s` 后半稳态输出吞吐从 `2,397.3` 跃升 `+69.1%` 达 `4,053.2 tok/s`（领先 `5P3D Baseline` `+31.8%`，第 22–27 分钟峰值达 `4,212–4,226 tok/s`）**；全周期完成请求数达 **`7,211` 条（`+23.7%` vs Base）**，全程 **`0` 抢占、`0` 错误、`TTFT p50 = 17.35 s`（`−65.3%` vs Base）、`ITL max = 55.55 ms`**。

---

## 1. 宏观系统机理剖析

在分离式推理架构中，评估与调优异构分层键值缓存系统需遵循三项核心系统工程机理：

### 1.1 投机融合验证的工作集并集下界与显存阿姆达尔定律
在投机步数为 \(k\) 的目标模型验证阶段，单条会话在一次融合稀疏注意力算子发射中并行验证 \(q = 1 + k\) 个候选词元。由于同一算子周期内 \(q\) 个查询共享会话的设备端热缓冲区，热缓冲槽位数 \(C_{\text{hot}}\) 必须满足最坏情况下的非相交 Top-\(K\) 集合并集下界 \(C_{\text{hot}} \ge (1 + k) \cdot K\)，否则后解析查询的换入行会在注意力读取前覆写先解析查询所需的物理槽位。同时，单会话设备显存由 \(O(1)\) 固定热缓冲与 \(O(L)\) 未卸载在线索引器及局部滑窗状态线性叠加而成；在十万词元级长上下文下，\(O(L)\) 项占据约七成份额，仅靠压缩热缓冲的跨步平滑余量无法实质性改变系统的满载容量边界。

### 1.2 动态空闲块水位门控的公平性与闭环防抖机理
在架构横向对标中，外部网关硬编码并发条数上限属于依赖特定负载先验知识的静态节流；而分页缓存管理器内部的**空闲块比例水位（Free-Block Watermark \(w\)）**则是与负载无关的操作系统级标准准入原语：仅当空闲块比例大于 \(w\) 时接纳等待队列中的新序列，而允许已运行序列自由消耗剩余 \(w\) 比例空间以完成自回归增长与异步写回周转。该机制在不预设任何序列长度或并发常数的前提下，从根源上切断了满载抢占与动态图重算退化。

### 1.3 复合连接器无短路同步探询与闭环排队自稳定效应
在单线程事件循环驱动的调度器中，当水位门控将瞬态超额请求拦截在等待队列时，若调度器每步均以“先执行外部连接器同步匹配探询、后执行本地物理块水位校验”的次序重试队头请求，且复合连接器未在点对点连接器全额命中后短路返回，便会引发**每步重复的跨网段分布式存储存在性 RPC 阻塞**，使 GPU 前向周期被控制面网络往返时延严重拉长。一旦剥离解码端恒定零命中的冗余存储子连接器，准入重试退化为纳秒级进程内字典读取，解码服务率瞬间恢复硬件上限；依据利特尔法则（Little's Law），翻倍的服务率迅速排空解码侧瞬态排队并加速闭环周转，使系统在更高吞吐水平上实现低排队的自稳定均衡。

---

## 2. 实验设计与代码链路核查

### 2.1 对标公平性审计（HiSparse vs. Baseline vs. UKV）

| 审计维度 | `5P3D Baseline` (`PR #53592`) | `5P3D HiSparse` (默认) | `5P3D HiSparse` (`wm=0.08`) | **`5P3D HiSparse` (`wm=0.08 + no-D-Store`)** | 参考：`5P3D UKV` (`hg15`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **引擎代码改动** | 0 改码 | 0 改码 | **0 改码** | **0 改码（纯 CLI / JSON 配置）** | UKV 分支 |
| **人工硬编码条数限制** | 无 | 无 | **无** | **无** | 无 |
| **P / D 显存利用率** | `0.90 / 0.90` | `0.90 / 0.90` | **`0.90 / 0.90`** | **`0.90 / 0.90`** | `0.90 / 0.90` |
| **并行与算子栈** | `TP8, EP=0`, Humming W4A8, `MTP k=2` | 完全一致 | **完全一致** | **完全一致** | `PP2×TP4, EP=0`, Humming W4A8, `MTP k=2` |
| **P 端连接器配置** | `Multi[MooncakeStore(kv_both), Nixl(producer)]` | 完全一致 | **完全一致** | **完全一致（5P 共享 `1800GB` Store）** | `Multi[Nixl(producer), MooncakeStore]` |
| **D 端连接器配置** | `Multi[Nixl(consumer), MooncakeStore(consumer)]` | `Multi[Nixl, MooncakeStore, HiSparse(256G)]` | `Multi[Nixl, MooncakeStore, HiSparse(256G)]` | **`Multi[Nixl(consumer), HiSparse(256G)]`** | `Nixl(consumer)`（同样无 `MooncakeStore`） |
| **D 端满载防崩盘原语** | 抢占后从 `MooncakeStore` 拉回 | 无（触发 20s Eager 重算） | **原生 `--watermark 0.08`** | **原生 `--watermark 0.08`** | `50 GiB/机` 锁页原位 Host Swap |

### 2.2 两处关键代码执行链定位

1. **为什么 `--watermark 0.08` 恰好对应实际 GPU 池 `10.0%` 保底余量**：
   - 在 `vllm/v1/engine/core.py:193` 中，`KVCacheManager` 在可扩展 KV 缓存收缩前初始化，按预估块数 `60,613` 计算出 `self.watermark_blocks = int(0.08 * 60613) = 4,849` 块；
   - 随后 `vllm/v1/worker/extensible_kv_cache.py:480` 在扣除 `1.71 GiB` CUDA Graph 后将实际物理块池定格为 `48,458` 块（`15.21 GiB`）；
   - 因此在 `KVCacheManager.allocate_slots`（`vllm/v1/core/kv_cache_manager.py:520-585`）中，新请求准入需保留 `4,849 / 48,458 = 10.0%` 空闲块（与 `HiSparseCoordinator` 的 `transition_watermark = num_blocks // 10` 完全吻合），将实际 `kv_cache_usage_perc` 严格封顶在 **`~90.8%–91.9%`**，同时允许已在跑请求不受水位限制自由消耗这 `4,849` 块。

2. **为什么保留 D 端 `MooncakeStoreConnector` 会在水位拦截时触发每步 `~46 ms` 主线程阻塞**：
   - 在 `Scheduler.schedule`（`vllm/v1/core/sched/scheduler.py:1171-1505`）中，等待队列循环对队头 `request` **先调用 `self.connector.get_num_new_matched_tokens(request, ...)`（第 1172 行），再调用 `self.kv_cache_manager.allocate_slots(...)`（第 1479 行）**；当 `allocate_slots` 因触发 `watermark_blocks` 返回 `None` 时（第 1497 行），循环直接 `break` 并将该请求留在队头，但**不缓存本次外部探询结果**。
   - 而在 `MultiConnector.get_num_new_matched_tokens`（`vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py:475-488`）中：
     ```python
     for i, c in enumerate(self._connectors):
         toks, load_async = c.get_num_new_matched_tokens(request, num_computed_tokens)
         if toks is None:
             return (None, False)
         if to_return[0] == 0 and toks > 0:
             self._requests_to_connector[request.request_id] = i
             to_return = (toks, load_async)
     return to_return
     ```
     即使 `i=0` 的 `NixlConnector` 已同步返回整条 Prompt 匹配（`to_return = (90000, True)`），循环**并未 `break`**，仍继续调用 `i=1` 的 `MooncakeStoreConnector.get_num_new_matched_tokens`，向头节点 `MooncakeMaster` 同步发起 ~37,800 个异构 `@group` 键的 `batch_is_exist` RPC（耗时 `~46.2 ms`，且因组号异构 100% 返回 0 命中）。下一解码步该请求仍在队头，主线程遂周而复始每步空等 `46 ms`。

---

## 3. 64 卡 `5P3D`（`P256`，`util=0.90`）五组完整实测结果对比

全部实验均在同一套 8 机 64 卡 `H20-3e` 集群（`Group S`，头节点 `28.12.25.81`）、同一 AgentX 256K 数据集、`1800s` 正式发压 + `600s` 排空、`STORE_DROP_CACHES=1` 下完成，所有实验 `profiling_errors == 0`、`nixl_xfer_failures == 0`、`nixl_p_expired == 0`。

### 3.1 三大时间窗口核心性能与健康度总表

| 指标维度（64 卡 `P256`，`util=0.90`） | 统计窗口 | **`5P3D Base`**<br>`base_nixl_p256` | **`5P3D HiSparse`**<br>默认 `hs_nixl_p256` | **`5P3D HiSparse`**<br>`wm=0.08` 留 D-Store | **`5P3D HiSparse`**<br>**`wm=0.08` 去 D-Store** | 同口径参考：<br>**`5P3D UKV` (`hg15`)** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **客户端输出吞吐 (`tok/s`)** | **`[900, 1800)s`** | `3,075.39` | `2,396.11` (−22.1%) | `2,397.25` (−22.1%) | **`4,053.24` (+31.8% vs Base)** | `3,578.14` |
| **3D 引擎实测生成吞吐 (`tok/s`)** | **`[900, 1800)s`** | `~3,040` | `2,248.11` | `2,249.99` | **`3,969.30` (+76.4% vs 默认 HS)** | `3,451.22` |
| **客户端输出吞吐 (`tok/s`)** | **`[300, 1800)s`** | `3,135.93` | `2,835.66` (−9.6%) | `2,706.06` (−13.7%) | **`3,856.20` (+23.0% vs Base)** | `3,515.25` |
| **客户端输出吞吐 (`tok/s`)** | **`[0, 1800)s`** | `2,941.70` | `2,684.46` (−8.7%) | `2,564.58` (−12.8%) | **`3,542.36` (+20.4% vs Base)** | `3,295.01` |
| **AIPerf 全周期输出吞吐 (`tok/s`)** | **`0–2400s`** | `2,325.91` | `2,148.72` (−7.6%) | `2,065.60` (−11.2%) | **`2,834.87` (+21.9% vs Base)** | `2,619.08` |
| **全周期请求吞吐 QPS / 完成数** | **`0–2400s`** | `2.43` (`5,830`) | `2.28` (`5,469`) | `2.22` (`5,321`) | **`3.01` (`7,211`, +23.7%)** | `2.86` (`6,883`) |
| **后半窗内完成请求数** | **`[900, 1800)s`** | `2,994` | `2,299` | `2,330` | **`4,044` (+35.1% vs Base)** | `3,541` |
| **预填充输入吞吐 (`tok/s`)** | **`[900, 1800)s`** | `285,937` | `217,174` | `222,003` | **`387,833` (+35.6% vs Base)** | — |
| **客户端 TTFT 均 / p50 / p90 (`s`)** | **`[900, 1800)s`** | `54.36 / 49.97 / 83.78` | `46.30 / 39.36 / 93.32` | `43.27 / 41.29 / 61.36` | **`21.21 / 17.35 / 41.90`** | `13.88 / 12.26 / 24.22` |
| **客户端 TTFT 均 / p50 / p90 (`s`)** | **`[300, 1800)s`** | `53.73 / 49.85 / 81.11` | `39.72 / 33.19 / 74.92` | `38.37 / 36.41 / 59.06` | **`27.19 / 23.48 / 51.20`** | `16.59 / 13.75 / 28.26` |
| **客户端 ITL 均 / p50 / p90 (`ms`)** | **`[900, 1800)s`** | `26.63 / 26.16 / 31.26` | `68.54 / 55.89 / 109.46` | `74.43 / 74.87 / 88.60` | **`36.20 / 36.36 / 39.88`** | `56.87 / 56.15 / 63.53` |
| **客户端 ITL p99 / `max` (`ms`)** | **`[900, 1800)s`** | `40.09 / 101.93` | `176.94 / 6,135.49` | `112.69 / 166.04` | **`43.18 / 55.55`（全场最稳）** | `~70 / —` |
| **端到端 E2E 均 / p50 / p90 (`s`)** | **`[900, 1800)s`** | `76.57 / 66.43 / 123.50` | `105.57 / 70.89 / 201.63` | `100.81 / 75.06 / 176.74` | **`51.02 / 37.06 / 96.34`** | `60.42 / 37.11 / 122.92` |
| **全周期 D 端抢占总数 (`0–30m`)** | 全发压窗 | `299` (后半) | `34` (采样) / `42` | **`0`** | **`0`** | **`0`** |
| **D 端 Store `lookup` 次数 / 阻塞总时** | **`[900, 1800)s`** | `44,358 / 775.2s` (有效) | `8,346 / 370.0s` (0 命中) | `17,684 / 816.6s` (0 命中) | **`0 / 0.0s`** | **`0 / 0.0s`** |
| **D 端单步验证耗时 (`15–30m`)** | **`[900, 1800)s`** | `~63 ms` | `~200–210 ms` (Eager) | `~162–180 ms` (RPC 阻塞) | **`76–89 ms` (纯 CUDA Graph)** | — |
| **P 端等待均值 `P_wait` / KV 均值** | **`[900, 1800)s`** | `111.4 / 82.4%` | `43.4 / 73.1%` | `23.7 / 75.8%` | **`75.8 / 74.2%`** | `15.2 / —` |
| **D 端在跑 `D_run` / 等待 `D_wait`** | **`[900, 1800)s`** | `79.5 / 59.1` | `150.3 / 61.9` | `167.9 / 80.8` | **`141.2 / 3.6`** | `193.5 / —` |
| **D 端 GPU KV 均值 / 峰值** | **`[900, 1800)s`** | `96.7% / 99.86%` | `87.2% / 99.33%` | `90.8% / 91.90%` | **`77.0% / 91.90%`** | `67.2% / —` |
| **HiSparse 热缓冲 Miss Rate (`d0/d1/d2`)** | **`[900, 1800)s`** | — | `3.94% / 4.27% / 4.48%` | `~4.2%–4.4%` | **`4.48% / 4.21% / 4.42%`** | — |

---

### 3.2 每 5 分钟分桶演化对比（清晰展示三阶段破壁过程）

对比三组 `5P3D HiSparse` 在 `0–30m` 六个 5 分钟切片内的行为差异：

| 5 分钟切片 | **默认 HiSparse** (`wm=0.0`, 含 D-Store) | **阶段一：`wm=0.08` (含 D-Store)** | **阶段二：`wm=0.08 + 去 D-Store`（最终态）** |
| :---: | :--- | :--- | :--- |
| **`0–5m`** | 新完结 `808` 条 · TTFT `p50=88.9s` · `D_run=33.6` | 新完结 `801` 条 · TTFT `p50=97.2s` · `D_run=33.8` | 新完结 `829` 条 · TTFT `p50=88.1s` · `D_run=30.5` |
| **`5–10m`** | 新完结 `1,028` 条 · TTFT `p50=39.7s` · `D_run=108.6` | 新完结 `1,038` 条 · TTFT `p50=34.6s` · `D_run=115.5` | 新完结 `1,043` 条 · TTFT `p50=41.1s` · `D_run=97.8` |
| **`10–15m`** | 新完结 `1,334` 条 · TTFT `p50=22.9s` · `D_kv=73.6%` | 新完结 `1,152` 条 · `D_kv` 触 `90.8%`，RPC 风暴初现 | 新完结 `1,295` 条 · TTFT `p50=30.9s` · `D_kv=62.9%` |
| **`15–20m`** | 新完结 `1,238` 条 · 第 20m 触 `99.3%` 抢占崩盘开始 | 新完结 `825` 条 · `0` 抢占，但每步被 RPC 拖至 `162ms` | **新完结 `1,267` 条 · TTFT `p50=24.7s` · 引擎 `3,837 tok/s`** |
| **`20–25m`** | 新完结跌至 **`584` 条** · Eager 重算死循环（`1,540 tok/s`） | 新完结 **`749` 条** · `0` 抢占，RPC 锁死在 `2,235 tok/s` | **新完结 `1,419` 条 · TTFT `p50=13.9s` · 引擎 `4,036 tok/s`** |
| **`25–30m`** | 新完结跌至 **`477` 条** · TTFT `p50` 恶化至 `70.0s` | 新完结 **`756` 条** · `0` 抢占，RPC 锁死在 `2,176 tok/s` | **新完结 `1,358` 条 · TTFT `p50=14.7s` · 引擎 `4,037 tok/s`** |

---

### 3.3 `B8m_5p3d_hs_wm08_nostore_nixl_p256` 逐分钟稳态轨迹实录

在第 `15–29` 分钟的后半稳态区间内，三台 HiSparse D 的步长、显存水位、主机池占用与异步写回页数全程高度平稳：

```text
min=15  gen=3642.2 tok/s  step=76.3ms  P_wait=133.4  D_run=118.2  D_wait= 1.0  D_kv=65.5%  pend=3.1  host=6.8%  pre=0
min=16  gen=3848.9 tok/s  step=79.5ms  P_wait= 99.9  D_run=131.8  D_wait= 1.2  D_kv=69.0%  pend=3.7  host=6.7%  pre=0
min=17  gen=4044.7 tok/s  step=83.7ms  P_wait= 90.8  D_run=145.6  D_wait= 2.0  D_kv=78.2%  pend=4.2  host=7.8%  pre=0
min=20  gen=3767.7 tok/s  step=79.0ms  P_wait= 84.6  D_run=126.8  D_wait= 1.2  D_kv=68.5%  pend=3.5  host=6.9%  pre=0
min=21  gen=4091.8 tok/s  step=85.9ms  P_wait= 55.4  D_run=150.5  D_wait= 5.3  D_kv=82.2%  pend=3.8  host=8.3%  pre=0
min=22  gen=4212.0 tok/s  step=88.6ms  P_wait= 45.6  D_run=158.7  D_wait= 5.0  D_kv=87.3%  pend=4.0  host=8.9%  pre=0
min=23  gen=4143.0 tok/s  step=87.4ms  P_wait= 58.3  D_run=154.7  D_wait= 2.1  D_kv=84.6%  pend=3.6  host=8.6%  pre=0
min=26  gen=4225.7 tok/s  step=88.6ms  P_wait= 45.5  D_run=159.3  D_wait= 9.2  D_kv=87.1%  pend=4.2  host=8.9%  pre=0
min=27  gen=4217.3 tok/s  step=88.6ms  P_wait= 38.2  D_run=159.8  D_wait=17.0  D_kv=87.6%  pend=4.1  host=8.9%  pre=0  <-- 局部触及 91.90% 水位线无感拦住 17 条，0ms RPC 阻塞，0 抢占
min=28  gen=3857.5 tok/s  step=80.1ms  P_wait= 85.6  D_run=131.4  D_wait= 1.3  D_kv=71.9%  pend=3.6  host=7.3%  pre=0
min=29  gen=3901.3 tok/s  step=84.0ms  P_wait= 61.6  D_run=140.5  D_wait= 1.9  D_kv=79.0%  pend=4.2  host=8.2%  pre=0
```

- **PCIe H2D 带宽与热缓冲命中率核验**：在 `[900, 1800)s` 高吞吐稳态下，`d0 / d1 / d2` 的热缓冲未命中率分别为 `4.48% / 4.21% / 4.42%`（Hit Rate `95.52%–95.79%`），单台 D 的主机至 GPU 换入带宽为 `8.36–10.19 GB/s`（折合单卡 PCIe 仅 **`1.04–1.27 GB/s`**，远低于 PCIe Gen5 带宽上限）。
- **全局共享 Mooncake Store 状态**：5 台 P 共享的 `1800 GB`（实际挂载 `1760 GiB`）Store 峰值与终态占用 `1220.0 GB`（`1,163,458` 个 key），P 侧跨轮次前缀命中率稳定在 **`92.55%–94.01%`**，与此前各轮严格一致。

---

## 4. 标准启动配置与一键复现脚本

[`pd_dsv4_run/agentx_12node_20261103/scripts12n/start_main.sh`](agentx_12node_20261103/scripts12n/start_main.sh) 已合入以下两个纯可选配置开关（默认行为保持与历史完全一致）：
- `MAIN_D_WATERMARK=0.08`：向 Decode 实例追加 vLLM 原生 `--watermark 0.08`；
- `MAIN_D_STORE_ROLE=none`：在 Decode 实例的 `MultiConnector` 中省略恒定零命中的 `MooncakeStoreConnector`，生成 `MultiConnector[NixlConnector(kv_consumer), HiSparseConnector(host_pool_gib=256)]`。

### 4.1 展开后的 HiSparse Decode 实例核心 CLI 差异项
相较于 [`BASELINE_NIXL_SPEC_ab12_and_pr53592_20261115.md`](BASELINE_NIXL_SPEC_ab12_and_pr53592_20261115.md) §3.3 的标准 Decode 启动命令，公平调优后的 HiSparse Decode 仅变更以下两项参数：
```bash
  --watermark 0.08 \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"},{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":256}}]}}'
```

### 4.2 头节点一键复现脚本
```bash
#!/usr/bin/env bash
set -euo pipefail
cd /dockerdata/ukv3m/agentx_repro
R="/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/nixl_5p3d_hs_20261117"

UKV_OVERRIDE_ENV="UKV_STACK=main \
MAIN_PD_TRANSPORT=nixl \
MAIN_EP=0 \
MAIN_P_GPU_MEM_UTIL=0.90 \
MAIN_D_GPU_MEM_UTIL=0.90 \
MAIN_D_WATERMARK=0.08 \
MAIN_D_STORE_ROLE=none \
MAIN_RUNNER_V2=1 \
MAIN_SPEC_METHOD=mtp \
MAIN_SPEC_K=2 \
MAIN_P_MOE=humming \
MAIN_D_MOE=humming \
MAIN_P_W4A8=1 \
MAIN_D_W4A8=1 \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_RETENTION=2048 \
MAIN_RETENTION_CLI=1 \
MAIN_HUMMING_GEMM_TYPE=indexed \
MAIN_TREE=/dockerdata/.vllm_hisparse/lib/python3.12/site-packages \
MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_HS_RUNTIME=/dockerdata/hisparse_run \
AGX_STORE_POOL=1800GB \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1 \
MAIN_D_HISPARSE=1" \
RUN_LAYOUT=B8m \
RUN_LABEL=B8m_5p3d_hs_wm08_nostore_nixl \
bash scripts12n/run_group.sh S "$R" 256:1800
```

### 4.3 归档产物清单（头节点 `28.12.25.81`）
- 阶段一（仅 `--watermark 0.08`）：
  - 原始目录：`/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/nixl_5p3d_hs_20261117/B8m_5p3d_hs_wm08_nixl_p256/`
  - 三窗口汇总：`summary_B8m_5p3d_hs_wm08_nixl_p256_skip{900,300,0}.json`
- 阶段二（`--watermark 0.08` + 去 D 端 `MooncakeStoreConnector`）：
  - 原始目录：`/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/nixl_5p3d_hs_20261117/B8m_5p3d_hs_wm08_nostore_nixl_p256/`
  - 三窗口汇总：`summary_B8m_5p3d_hs_wm08_nostore_nixl_p256_skip{900,300,0}.json`
