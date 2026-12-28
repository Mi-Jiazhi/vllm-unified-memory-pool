# UKV vs. HiSparse 深度 Breakdown 报告：Handoff 冲突归因、两级 Miss Rate、纯传输延迟与 Peer-Fetch (`mode 9 + NVLS`) 带宽剖析

- **报告日期**：2026-12-04
- **测试平台**：32 卡 `2P2D` H20-3e 集群（单卡 141 GiB HBM3e / 4.8 TB/s，单机 8×H20 NV18 全互联单向理论 `450 GB/s` / 实测纯写上限 `373 GB/s`，PCIe Gen5 ×16 线速 `~63 GB/s` / 有效上限 `~50 GB/s`，`4×600 GB` RDMA MooncakeStore）
- **覆盖模型与并发**：
  1. **Mistral-Large-4-1T-A52B-NVFP4**（`72L`, 63 独立 MLA 层 + 9 共享层, `ISL ~512K`, `DSpark k=3 / next_n=4`, `CSA=16`, `P=12` 深度采样 + `P=4..32` 全 8 档历史日志核对）
  2. **GLM-5.1-FP8**（`78L + 1L MTP`, `ISL ~149K`, `MTP=1 / next_n=2`, `CSA=16`, `P=40` 双 32 卡集群并行对决：`UKV TP4 Opt v2 / WS-1A` vs. `HiSparse DP8`）
- **隔离开发 Worktree（不污染原生产树）**：
  - Mistral-4 分支：`/dockerdata/wt-ukv-mistral4-nvls-trace`（分支 `ukv-mistral4-nvls-trace`，提交 `fc1b8c759e` / `3652055de9` / `e0a5a7d8ec`）
  - GLM-5.1 分支：`/dockerdata/wt-ukv-glm51-p40-bd`（分支 `ukv-glm51-p40-bd`，提交 `facafbf740`）

---

## 0. 核心结论总览（Executive Summary）

1. **PD Handoff 传输路径核查与冲突归因（Mistral-4 `P=12`, `377 万` 轮实测）**：
   - 线上稳态 **100% 走未分块的 WP-O2b CUDA IPC 直拷**（`UNIFIED_KV_IPC_WARM_PULL=1`, `UNIFIED_KV_IPC_WARM_CTAS=8`），启动脚本中保留的 `UNIFIED_KV_WARM_READ_CHUNK=2048` / `MAX_INFLIGHT=2` 仅作用于冷启动握手前的 NIXL 回退路径。
   - 通过亚毫秒级 `%globaltimer` 跨卡对时（不确定度 `23–32 us`），在全部 6 个等载荷分桶下，同 P 卡正被 4×D TP 秩并行拉取 `~135 GB/s` IPC Handoff 时，P 端常驻核的 `copy_us P50` 仅增加 **`+0.4 ~ +1.2 us`（`1.02×–1.06×`）**，`BW_tx` 仅降 `3%–6%`。因 `135 GB/s + ~50 GB/s ≪ 373–450 GB/s` NV18 上限，**无需为 `P=12` 强行开启 IPC 分块或回退 NIXL 分块**。
2. **GLM-5.1 `P=40` 同并发两级 Miss Rate 与无掩盖纯传输延迟对决（双 32 卡集群并行实测）**：
   - **Miss Rate（严格同口径）**：UKV 端到端逻辑 Miss Rate 为 **`13.19%`**（一级 12% 热页未命中 `32.87%` × 二级 1,024-slot `TokenBuffer` 未命中 `40.14%`；经 `MTP=1` 去重后实际远程拉取 **`11.11%`**，合 **`22.21 MB/req-step`**）；HiSparse DP8 因拥有超大设备热缓冲与本地常驻页，端到端逻辑 Miss Rate 仅 **`6.83%–6.99%`**（Host 溢出查表占 `67.7%–73.6%`，Host 区热缓冲未命中率 `9.49%–10.08%`，合 **`14.31–14.64 MB/req-step`**，约为 UKV 的 `0.65×`）。
   - **纯传输时间（完全不计流水线掩盖，78 层完整单步）**：
     - 纯搬运核两者同处 `~1 ms` 量级：UKV P 端 NVLS 纯 `copy` 为 **`1.328 ms/step`**（含 `snap_us` 为 **`1.724 ms/step`**），HiSparse DP8 的 `hisparse_gather_compact_kernel` 8 秩均 **`1.073 ms/step`**（最慢木桶秩 DP6 为 **`1.377 ms/step`**）。
     - 叠加查表与缓冲维护（无掩盖）：HiSparse DP8 `resolve (1.796 ms) + gather (1.073 ms)` 合计 **`2.869 ms/step`**（最慢秩 **`3.268 ms/step`**）；UKV `DPM (2.562 ms) + P-xfer (1.724 ms)` 为 **`4.286 ms/step`**（若再算上运行时在旁路流重叠执行的 `ukv_tokbuf_fill_kernel` `2.874 ms` 则原始核总和为 `7.160 ms/step`）。
   - **活跃有效传输带宽**：UKV 单 P 卡活跃物理出向 `BW_tx =` **`26.2 GB/s`**（仅占 NV18 理论值 **`5.8%`**），**4-TP NVLS 硬件组播等效接收 `104.8 GB/s`**；HiSparse DP8 单 D 卡活跃 PCIe H2D 带宽 **`18.3 GB/s`**（已占 PCIe Gen5 有效上限 `~37%`，8 卡节点突发 `~147 GB/s`）。
3. **Peer-Fetch (`mode 9 + NVLS`) 为何不是“单播 `118 GB/s` → 组播 `400+ GB/s`”的定量根因**：
   - 历史 `118 / 127 GB/s` 测的是 **`mode 6`（整页 9.3 KB 1D TMA）**；而 **`mode 9`（稀疏按行）早在单播空闲微基准下就只有 `mode 6` 的 `0.31–0.42×`**（`19.8–35.9 GB/s`）。
   - 对 GLM-5.1 `P=40` `325 万` 轮实测拟合得到精确 LogGP 线性律：
     - **安静 P 卡 (`P10`)**：\(\text{copy\_us} = 5.83 + \text{Bytes} / (62.5\text{ GB/s})\)（**4-TP 组播边际 `250.1 GB/s`**）；
     - **线上中位 (`P50`)**：\(\text{copy\_us} = 7.66 + \text{Bytes} / (54.2\text{ GB/s})\)（**4-TP 组播边际 `216.6 GB/s`**）。
   - 表观均值落到 `26.2 GB/s`（源端 1×）由四刀叠加导致：① NVLS `multimem.st` 禁用 TMA + `4 CTA` + `TwoStage=true` 2 级流水 + `1.58 行/页` 非对齐 `656 B` 慢循环（`v / 41` 除法）将源端边际上限锁在 `~62.5 GB/s`；② P 卡 Prefill 满载计算争用带来 `-13.3%` 边际带宽损失与 `+1.83 us` 底噪；③ 线上 4 P 卡并行分摊使每轮均载荷仅 **`435.6 KiB`**（`73.9% < 512 KiB`），被 `7.66 us` 固定唤醒/解析/双 `__threadfence_system()` 底噪直接腰斩；④ 汇报口径为 `1×` 源端而非 `4×` 组播接收端（`4×` 等效已达 `104.8 GB/s` 均值、`183.6 GB/s` 大载荷实测、`250.1 GB/s` 边际）。

---

## 1. 无损观测工具链设计与隔离实现

为确保在**零改动生产传输路径、近零性能扰动（`< 0.1%`）**下采集逐次微秒级数据，我们在新建隔离 Worktree 中实现了三项由环境变量门控（默认关闭）的观测能力：

1. **P 端逐轮 `%globaltimer` 无锁环形采样器**（`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` + `vllm/distributed/kv_transfer/kv_connector/v1/nixl/unified_kv_mps_worker.py`）：
   - 在 `ukv_peer_fetch_nvls_persistent_kernel` 的 `snapshot_from_consumer()` 中，对寄存器内已加载的 `row_masks[i]` 顺手做 `__popcll` 块内归约，**零额外 HBM/NVLink 访存**获取每轮真实搬运的 miss token 行数 `total_rows`；
   - 在全部 4 张 Decode 卡的 `completion_seq` 释放完毕**之后**（不增加关键路径延迟），由 CTA 0 单线程顺序写入 `64 B` 定长 `UkvNvlsTraceRecord` 到 `262,144` 槽位（`16 MiB`）设备环形缓冲；后台控制线程每 `15 s` 经 `ctrl_stream` 异步抽干落盘（两次长跑实测 **`total_lost = 0`**），并通过核内 `nvls_clock_req` 握手刷新无 kernel 启动开销的 `(host_wall_ns, gpu_globaltimer_ns)` 时钟锚点（不确定度 **`23.5–32.2 us`**）。
2. **D 端 IPC Handoff GPU 时间戳对齐**（`vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`）：
   - 在 `_try_ipc_warm_pull()` 的 `_ipc_warm_stream` 核函数前后调用 `stamp_globaltimer_on_stream` 并异步拷回 pinned host 内存，零同步记录每次 IPC Handoff 的精确 GPU 执行区间 `[gpu_start_ns, gpu_end_ns]`、`producer_gpu` 与传输字节数。
3. **D 端两级 Miss Rate 精确计数器读取**（`vllm/v1/unified_kv/sparse_mla_split.py` + `vllm/v1/unified_kv/full_step_graph.py`）：
   - 开启 `UNIFIED_KV_LOG_MISS_STATS=1` 时保留融合核 `ukv_detect_publish_map_p16_kernel`（DPM）对 `TokenBuffer.stats` 的写入（不置位 `_DPM_FLAG_SKIP_TB_STATS`），在 `FullStepGraphCache._record_stat()` 中每 `10 s` 读回 `64 B` 汇总打印 `[ukv-miss-stats]`。

---

## 2. 实验一：Mistral-Large-4 (`ISL ~512K · DSpark k=3`) Handoff 冲突归因与 Miss Rate

### 2.1 Handoff 传输路径代码与日志实证

在运行时树 `kc1_mistral4_p16_dp4_786k` 中，`NixlPullConnectorWorker._read_static_warm_blocks()` 优先调用 `_try_ipc_warm_pull()`：
- 全 8 档 `Opt v1` 运行日志（`P=4..32`）核验显示，NIXL 分块路径（`ukv-warm-pull-stats`）每档严格仅有 `16` 条（4 个 P DP rank × 4 个 D TP rank 首次 IPC 握手前的冷启动请求），稳态下 **100% 走未分块的 CUDA IPC 直拷**（`ukv-ipc-warm-stats` `188–564` 条，按字节宽度分 2–3 桶一次性发射 `ukv_ipc_warm_pull_uniform_kernel<<<ctas=8, 256>>>`）。
- 实测 `P=12` 稳态 `376` 次 rank 级 IPC Handoff：单 rank 载荷 `mean = 2,501 MB`（`P90 = 3,765 MB`），GPU 耗时 `P50 = 78.9 ms / P90 = 118.7 ms`，单 rank 带宽均 `33.8 GB/s`（4 TP rank 同步拉取同张 P 卡聚合约 **`~135 GB/s`**）。

### 2.2 `P=12` 稳态 P 端逐轮传输时间与三态 Handoff 冲突归因（`n = 3,766,867` 轮）

![Mistral-4 P=12 NVLS Persistent Fetch & IPC Handoff Breakdown](fig_mistral4_p12_nvls_handoff_breakdown_20261202.png)

- **全量稳态分段耗时**（`[1080, 1445)s`, Safe NVLS `leader_only=0`）：
  - `copy_us`: `mean = 14.83 us`, `P50 = 12.99 us`, `P90 = 23.42 us`, `P99 = 44.42 us`, `max = 158.75 us`
  - 控制面：`gather_us = 2.09 us`, `snap_us = 4.21 us`, `cmp_us = 2.60 us`（合计 `8.90 us`，占 `tot_us = 23.72 us` 的 `37.5%`）
  - 真实载荷：`mean = 339.2 KiB`（`P50 = 162.7 KiB`, `P99 = 1,733.5 KiB`），均触碰 `417.1` 页、真实搬运 `529.5` 行（**`1.27 / 16` 行/页**）
  - 带宽：字节加权物理 `BW_tx =` **`23.4 GB/s`**（占 `450 GB/s` 的 **`5.2%`** / `373 GB/s` 的 **`6.3%`**），`4×` 组播等效 **`93.7 GB/s`**。

- **等载荷分桶冲突对照（`Clean` vs. `Same-P Handoff`）**：

| 载荷分桶 (`payload_bytes`) | `Clean`（无 Handoff）<br>`n` / `copy P50` / `P99` / `BW_tx` | `Same-P Handoff`（同 P 卡被 4×D 拉取）<br>`n` / `copy P50` / `P99` / `BW_tx` | `P50` 慢化倍率 |
| :--- | :---: | :---: | :---: |
| **`< 64 KiB`** | `1,358,172` / `8.8 us` / `18.7 us` / `1.7 GB/s` | `443` / `9.2 us` / `18.2 us` / `1.5 GB/s` | **`1.04×`** (`+0.4 us`) |
| **`64–128 KiB`** | `366,350` / `10.3 us` / `19.2 us` / `8.5 GB/s` | `117` / `10.8 us` / `24.7 us` / `8.2 GB/s` | **`1.05×`** (`+0.5 us`) |
| **`128–256 KiB`** | `466,298` / `11.9 us` / `20.6 us` / `15.0 GB/s` | `143` / `12.4 us` / `20.1 us` / `14.9 GB/s` | **`1.05×`** (`+0.5 us`) |
| **`256–512 KiB`** | `631,583` / `14.5 us` / `23.9 us` / `25.2 GB/s` | `172` / `14.9 us` / `23.4 us` / `24.4 GB/s` | **`1.03×`** (`+0.4 us`) |
| **`512–1024 KiB`** | `622,498` / `18.8 us` / `31.7 us` / `36.8 GB/s` | `184` / `20.0 us` / `31.9 us` / `35.4 GB/s` | **`1.06×`** (`+1.2 us`) |
| **`>= 1024 KiB`** | `312,183` / `29.8 us` / `66.3 us` / `46.2 GB/s` | `71` / `30.3 us` / `51.3 us` / `43.7 GB/s` | **`1.02×`** (`+0.5 us`) |

### 2.3 Mistral-4 全 8 档 (`P=4..32`) 跨并发指标与 `P=12` 两级 Miss Rate

- **UKV `P=12` 两级 Miss Rate（`34.96 B` Top-K 查表）**：一级热页 `warm_miss = 20.35%`（PP0 `21.93%` / PP1 `18.85%`），二级 1,024-slot `TokenBuffer` `tb_hit = 61.97%` / `tb_miss = 38.03%`（满槽丢弃率 `65.8%`），**端到端逻辑 `e2e_miss = 7.74%`**（总命中 `92.26%`），经 `DSpark (next_n=4)` 去重（压缩比 `1.31×`）后实际远程拉取 **`5.91%`**（`484.5` 行/req/层/步）。
- **全 8 档对比汇总**（UKV 纯搬运取自现有 `Opt v1` 稳态 `ukv-nvls-stats`；HiSparse 取自现有 `metrics.jsonl`）：

| 并发 (`2P2D`) | UKV 纯搬运 `copy_us/L` (`63L`) | UKV P 端总耗时 `tot_us/L` (`63L`) | UKV `pages/rnd` | HiSparse Host 热缓冲 `MissRate` | HiSparse Host 溢出查表占比 | HiSparse H2D (`MB/req-step`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P=4`** | `18.36 us` (`1.16 ms`) | `27.98 us` (`1.76 ms`) | `440.6` | `2.82%` | `7.2%` | `0.96 MB` |
| **`P=8`** | `16.16 us` (`1.02 ms`) | `25.11 us` (`1.58 ms`) | `416.9` | `2.84%` | `2.9%` | `0.39 MB` |
| **`P=12`** | `16.09 us` (`1.01 ms`) | `25.05 us` (`1.58 ms`) | `425.3` | `3.51%` | `2.9%` | `0.49 MB` |
| **`P=16`** | `15.42 us` (`0.97 ms`) | `24.01 us` (`1.51 ms`) | `437.2` | `2.72%` | `3.1%` | `0.39 MB` |
| **`P=20`** | `15.27 us` (`0.96 ms`) | `23.90 us` (`1.51 ms`) | `426.8` | `3.15%` | `4.7%` | `0.70 MB` |
| **`P=24`** | `15.17 us` (`0.96 ms`) | `23.61 us` (`1.49 ms`) | `443.2` | `2.75%` | `6.3%` | `0.80 MB` |
| **`P=28`** | `15.00 us` (`0.94 ms`) | `23.31 us` (`1.47 ms`) | `462.1` | `2.94%` | `11.7%` | `1.57 MB` |
| **`P=32`** | `15.26 us` (`0.96 ms`) | `26.85 us` (`1.69 ms`) | `475.0` | `3.01%` | `13.8%` | `1.87 MB` |

---

## 3. 实验二：GLM-5.1-FP8 (`ISL ~149K · MTP=1 · P=40`) UKV TP4 vs. HiSparse DP8 并行深度对决

![GLM-5.1 P=40 UKV vs HiSparse Breakdown & NVLS Mode 9 Roofline](fig_glm51_p40_ukv_vs_hisparse_breakdown_20261204.png)

### 3.1 Miss Rate 严格同口径对比

| 指标维度 | **`UKV TP4 (Opt v2)`**<br>(`r=12%` 常驻页 + `1,024` 槽 `TokenBuffer`, `100.64B` 查表) | **`HiSparse DP8`**<br>(`64 GiB/rank` Host 池 + GPU 热缓冲, 实时 `42.1B` / 30m `97.0B` 查表) |
| :--- | :---: | :---: |
| **一级常驻池未命中 / Host 溢出占比** | **`32.87%`**（PP0 `32.47%` / PP1 `33.30%`） | **`67.7%`**（实时） / **`73.6%`**（30m 稳态） |
| **二级令牌热缓冲未命中率** | **`40.14%`**（`tb_hit = 59.86%`, 满槽丢弃 `39.9%`） | **`10.08%`**（实时） / **`9.49%`**（30m 稳态） |
| **端到端全局逻辑 Miss Rate** (`÷ 78L×2×2048`) | **`13.19%`**（总命中 `86.81%`; PP0 `11.28%` / PP1 `15.20%`） | **`6.83%`**（实时） / **`6.99%`**（30m 稳态, 总命中 `93.0%–93.2%`） |
| **去重后实际搬运率 & 单步字节量** | **`11.11%`**（`455.0` 行/req/层, `1.58` 行/页, 去重 `1.19×`）<br>**`22.21 MB / req-step`**（NVLS 1× 组播给 4 TP 卡） | **`14.31 – 14.64 MB / req-step`**（严格 **`656.0 B/miss`**，约 UKV 的 `0.65×`） |

### 3.2 纯核执行时间对比（完全不计重叠掩盖，78 层完整单步）

| 阶段 / 核函数 | **`UKV TP4 (Opt v2)`**（PP0 40L + PP1 38L, `125` 步 Trace + `13.27M` 轮 P 端环） | **`HiSparse DP8`**（D0 全 8 DP 秩 `63` 步 × `79` 层 = `39,816` 次核样本） |
| :--- | :--- | :--- |
| **① 查表与缺页检测** | `ukv_detect_publish_map_p16_kernel`：**`32.83 us/L`** → **`2.562 ms/step`**<br>*(PP0: `32.56 us/L` / `1.303 ms`；PP1: `33.12 us/L` / `1.259 ms`)* | `hisparse_resolve_residency_kernel`：**`23.03 us/L`**（`P50=24.13`, `P99=26.21 us`）<br>→ 8 秩均 **`1.796 ms/step`**（79L `1.819 ms`；最慢秩 **`1.904 ms`**） |
| **② 纯数据搬运** | `ukv_peer_fetch_nvls_persistent_kernel` 纯 `copy_us`：<br>**`17.03 us/L`**（`P50=14.66`, `P90=27.78`, `P99=47.14 us`）→ **`1.328 ms/step`**<br>另含 `snap_us = 5.07 us/L`（`0.395 ms/step`, `leader_only=1` 故 `gather=cmp=0`），**P 端总计 `22.10 us/L` / `1.724 ms/step`** | `hisparse_gather_compact_kernel`（PCIe H2D 搬运 + 热缓冲回填）：<br>**`13.75 us/L`**（`P50=10.66`, `P90=27.49`, `P99=49.23`, `Max=72.8 us`）<br>→ 8 秩均 **`1.073 ms/step`**（79L `1.086 ms`；**最慢木桶秩 DP6 `1.377 ms`**；`run=1` 均 `0.943 ms`, `run=2` 均 `1.289 ms`） |
| **③ 独立热缓冲回填** | `ukv_tokbuf_fill_kernel`（运行时走旁路流）：**`36.85 us/L`** → **`2.874 ms/step`** | *(已融合在 `hisparse_gather_compact_kernel` 内部)* |
| **④ 原始核时间总计** | • **查表 + P 端搬运**：**`4.286 ms/step`**<br>• **再计入旁路 `tokbuf_fill`**：**`7.160 ms/step`** | • **`resolve + gather`**：8 秩均 **`2.869 ms/step`**（79L `2.905 ms`），**最慢秩 `3.268 ms/step`** |

### 3.3 传输带宽与链路利用率对比

| 带宽指标 | **`UKV TP4 (Opt v2)`**（同机 NVLink 4.0 + NVLS 组播） | **`HiSparse DP8`**（主机内存 PCIe Gen5 H2D） |
| :--- | :--- | :--- |
| **活跃搬运期有效带宽** | • 单 P 卡物理出向 `BW_tx`：**`26.2 GB/s`**（`P50=21.1`, `P90=39.8`, `P99=51.2`, `Max=68.9 GB/s`；含 `snap` `20.2 GB/s`）<br>• **4-TP NVLS 组播等效接收（`4×`）**：**`104.8 GB/s`** | • 单 D 卡 PCIe H2D：**`18.3 GB/s` / GPU**（`run=1` 约 `15.2 GB/s`, `run=2` 约 `22.2 GB/s`）<br>• 8 卡 D 节点瞬时突发聚合：**`~147 GB/s`** |
| **物理单向链路利用率** | **`5.8%`**（占 NV18 `450 GB/s`） / **`7.0%`**（占 `373 GB/s` 实测上限） | **`~29%`**（占 PCIe Gen5 `63 GB/s`） / **`~37%`**（占 `~50 GB/s` 有效上限） |
| **稳态持续平均带宽** | `0.62 GB/s` / P 卡（单 D 引擎 8 P 卡 `4.93 GB/s`，`4×` 组播等效 `19.7 GB/s`） | `0.31 GB/s` / D 卡（单台 8 卡 D 节点 `2.45 GB/s`，2D 16 卡总计 `4.90 GB/s`） |

---

## 4. Peer-Fetch Kernel (`mode 9 + NVLS`) 性能根因分析：为何不是“单播 `118` → 组播 `400+ GB/s`”？

### 4.1 325 万轮实测按载荷分桶与 LogGP 线性拟合（GLM-5.1 `P=40` Host `28.12.24.7`）

| 真实载荷分桶 | 轮次占比 | 均载荷 (`KiB`) | `rows/pg` | `copy P10` *(安静卡)* | `copy P50` *(线上中位)* | `copy P90` *(繁忙卡)* | `BW_tx P50` *(1×)* | `BW_tx P90` *(安静 1×)* | 加权 `BW_tx` *(1×)* | **4-TP 组播 (`4×`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`< 64 KiB`** | `15.3%` | `32.1` | `1.19` | `7.87 us` | `8.86 us` | `13.50 us` | `3.4 GB/s` | `6.2 GB/s` | `3.4 GB/s` | `13.5 GB/s` |
| **`64–128 KiB`** | `14.2%` | `94.9` | `1.28` | `8.99 us` | `10.18 us` | `14.37 us` | `9.2 GB/s` | `12.0 GB/s` | `9.0 GB/s` | `35.8 GB/s` |
| **`128–256 KiB`** | `20.7%` | `187.0` | `1.40` | `10.30 us` | `11.87 us` | `16.16 us` | `15.5 GB/s` | `20.0 GB/s` | `15.2 GB/s` | `61.0 GB/s` |
| **`256–512 KiB`** | `23.7%` | `368.9` | `1.57` | `12.42 us` | `14.98 us` | `19.65 us` | `24.6 GB/s` | `30.5 GB/s` | `24.2 GB/s` | `96.7 GB/s` |
| **`512–1024 KiB`** | `18.4%` | `717.0` | `1.71` | `16.86 us` | `21.15 us` | `27.39 us` | `34.3 GB/s` | `41.5 GB/s` | `33.6 GB/s` | `134.4 GB/s` |
| **`1–2 MiB`** | `7.1%` | `1,336.4` | `1.78` | `24.83 us` | `30.85 us` | `41.12 us` | `43.8 GB/s` | `51.2 GB/s` | `42.5 GB/s` | `170.2 GB/s` |
| **`2–3 MiB`** | `0.5%` | `2,333.3` | `1.79` | `40.22 us` | `50.50 us` | `68.51 us` | `46.6 GB/s` | `55.9 GB/s` | `45.2 GB/s` | `180.9 GB/s` |
| **`>= 3 MiB`** | `0.02%` | `3,294.8` | `1.83` | `63.64 us` | `71.62 us` | `83.97 us` | **`47.0 GB/s`** | `52.8 GB/s` | **`45.9 GB/s`** | **`183.6 GB/s`** |

线性回归精确解耦出固定协议底噪与真实边际拷贝速率：
- **线上中位 (`P50`)**：\(\text{copy\_us} = \mathbf{7.66\;\mu\text{s}} + \text{Bytes} / (\mathbf{54.2\;\text{GB/s}})\)（**4-TP 组播边际 `216.6 GB/s`**）
- **安静卡 (`P10`)**：\(\text{copy\_us} = \mathbf{5.83\;\mu\text{s}} + \text{Bytes} / (\mathbf{62.5\;\text{GB/s}})\)（**4-TP 组播边际 `250.1 GB/s`**）

### 4.2 四层折损的精确代码级归因账本

1. **基线对象不同：`118 / 127 GB/s` 是 `mode 6`（整页 1D TMA），而非 `mode 9`（稀疏按行）**
   - `REPORT_peer_fetch_engine_optimization.md` 的 `118–127 GB/s` 是 4 CTA `mode 6` 整页 `9,344 B` 线性 `cp.async.bulk` 单播；
   - `profile_analysis/ukv_dsv4_mode9_token_staging_results.md` 已在同等 4 CTA 空闲单播下实测：`mode 9` 的每字节带宽仅为 `mode 6` 的 **`0.31–0.42×`**（`bs48` 单事件 `19.8 GB/s`，`K=0` 仅 `11.7 GB/s`，4 事件合并 `5.32 MB` 仅 `35.9 GB/s`），它胜在把总字节数砍掉 `73%–88%` 而使总延迟缩短 `16%–39%`。
2. **`mode 9 + NVLS` 边际发射上限卡在 `~62.5 GB/s` 源端（`250 GB/s` 4× 组播）的三处核内约束**（`unified_kv_peer_fetch.cu:8109-8439`）：
   - Hopper NVLS 组播地址无法走 TMA，只能由 SM 线程执行 `LDG.128` → `multimem.st.relaxed.sys.global.v4.f32`；
   - 为严格守住 `4 CTA` 且将 512 线程压入 `≤128 regs/thread`（消除 `2,336 B/thread` stack spill），核内强制采用 `TwoStage=true` 2 级寄存器缓冲（较单播 3-stage 少 1/3 访存掩盖深度）；
   - `1.58 行/页` 的极低密度既把 7 跳 `ukv_resolve_row` 地址解析分摊到了仅 `1.04 KiB` 有效载荷上，又令核函数几乎无法命中 7 行连续的 `run_start` 快路径，落入包含 `v / 41` 整数除法与 `__shfl_sync` 逐向量寻址的慢循环。
3. **P 卡共置 Prefill 满载计算争用**：对比 `P10` 与 `P50` 回归，MPS 共置的密集 Prefill GEMM/FlashMLA 共享 HBM3e、L2 与功耗墙，带来 **`-13.3%`** 边际带宽折损（`62.5 → 54.2 GB/s`）与 **`+1.83 us`** 固定底噪抬升（`5.83 → 7.66 us`）。
4. **线上小载荷被 `7.66 us` 固定底噪腰斩**：由于 4 张 P 卡并行服务，单 P 卡每轮平均仅 `1.49` 条请求、均载荷 **`435.6 KiB`**（`73.9% < 512 KiB`）。纯数据搬运约 `8.0 us`，而 `copy_end - copy_start` 包含的 follower CTA `__nanosleep(128)` 唤醒、首次 `claim_block` 解析链、末尾双 `__threadfence_system()` 与 `done_count` 栅栏固定占 **`7.66 us`**，直接把 `54.2 GB/s` 稀释为 **`26.2 GB/s`** 源端表观均值（`4×` 组播等效 **`104.8 GB/s`**）。

### 4.3 后续优化 ROI 判断

- **纯提大载荷边际带宽（如 `4 → 8 CTA` 或重构 `ukv_copy_round_rows` 消除 `v / 41` 除法）**：即使将源端边际带宽翻倍至 `108 GB/s`（`4×` 组播 `432 GB/s`），在当前 `435.6 KiB` 均载荷下，单轮 `copy_us` 仅从 `15.7 us` 降至 `11.7 us`（78 层整步仅省 **`0.31 ms/step`**），且增加 CTA 会直接挤占 P 端 Prefill 算力；
- **压缩 `7.66 us` 固定协议底噪 + `5.07 us` 元数据快照**：合计 `12.73 us/L`（`0.99 ms/step`）对占 `74%` 的 `< 512 KiB` 轮次收益远高于拉升边际带宽；
- **适度扩大 `TokenBuffer` 槽位（`1,024 → 2,048/4,096`）**：当前 GLM-5.1 `drop=39.9%`、Mistral-4 `drop=65.8%`，扩容可直接压低 `tb_miss`（`38%–40%`），同步削减搬运量与 `ukv_tokbuf_fill_kernel` 的淘汰/回填压力。

---

## 5. 原始数据与产物索引

- **报告与可视化图表**：
  - 本报告：`pd_dsv4_run/REPORT_ukv_vs_hisparse_miss_rate_and_fetch_kernel_breakdown_20261204.md`
  - 图 1（Mistral-4 `P=12` NVLS + IPC Handoff 归因）：`pd_dsv4_run/fig_mistral4_p12_nvls_handoff_breakdown_20261202.png`（JSON：`fig_mistral4_p12_nvls_handoff_breakdown_20261202.json`）
  - 图 2（GLM-5.1 `P=40` UKV vs. HiSparse 综合对比与 Mode 9 Roofline）：`pd_dsv4_run/fig_glm51_p40_ukv_vs_hisparse_breakdown_20261204.png`
- **原始实验落盘目录**：
  - Mistral-4 `P=12` NVLS + IPC Trace：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/ukv_tp4/p12_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v1_nvlstrace/`
  - GLM-5.1 `P=40` UKV Breakdown（`2.14 GB` NVLS Trace + `462 MB` D Trace + 两级 Miss Rate）：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51/ukv_tp4/p40_r12_popt_c2k_minl512_sticky_opt_v2_bsmla_bd20261204/`
  - GLM-5.1 `P=40` HiSparse DP8 8 秩稳态 Trace：`/tmp/glm51_p40_hs_dprof_local/`（对照组全量 30m `metrics.jsonl`：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51/hisparse_dp8/p40/hisparse_dp8_p40/metrics.jsonl`）
- **分析脚本**：`/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/analyze_nvls_handoff_breakdown.py`
