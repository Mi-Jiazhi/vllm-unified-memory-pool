# DeepSeek-V4-Pro 统一 NIXL 实验配置与启动规范（Baseline 1/2/3 · HiSparse · UKV `hg20`）

生成日期：2026-11-15（更新：2026-11-20，补充 **UKV** `hg20`**（**`5P3D` **+** `--watermark 0.05` **+** `8-NIC Store` **+ P0/P1 优化）** 标准参数、一键启动脚本与展开命令，实现 **Baseline / HiSparse / UKV 三条实验线单文档统一管理**；同日将 Baseline 3 代码树统一收口至全集群 16 节点已同步的标准 `trees/hg20` + `trees/hg20_ext`——已原生合入 `layout_graph.py` 池修复 `0d4dec89...`；补充三线共享的 1M 完整 AgentX 长上下文压测档改动；将 HiSparse D 端标准显存水位上调至 `0.97`，并将 **Baseline 1 / 2 / 3、HiSparse 与 UKV** `hg20` **的 D 端防抢占水位统一对齐为** `--watermark 0.05`；此前于 2026-11-19 补充 Baseline 3 `Non-UKV E8m` 与 HiSparse `hisparse_pp_pull` P=`PP2×TP4` / D=`TP8` 规范）  
验证实验归档：

- Baseline 1 & 2（`2P2D` 对齐）：`28.12.25.175:/dockerdata/ukv3m/agentx_repro/runs12n/align_2p2d_20261115/{exp1_ab12_nixl_p128, exp3_pr_nixl_p128}`
- Baseline 3（`4P4D E8m` 256K 消融 / 1M 双修复）：
  - 256K：`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs12n/ablation_4p4d_layout_store_p320_20261117/hg15_nonukv_4p4d_E8m_8nic_p320`
  - 1M 完整 AgentX：`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs12n/nonukv_e8m_1m_full_wm08_graphfix_p{128,256,320}_20261118/`
- 关联分析与复现文档：[`REPORT_4p4d_pr53592_vs_ukv_layout_store_ablation_and_hg16_20261119.md`](REPORT_4p4d_pr53592_vs_ukv_layout_store_ablation_and_hg16_20261119.md) · [`REPRO_nonukv_e8m_8nic_p320_20261118.md`](REPRO_nonukv_e8m_8nic_p320_20261118.md) · [`REPORT_nonukv_e8m_1m_full_agentx_graphfix_wm08_20261119.md`](REPORT_nonukv_e8m_1m_full_agentx_graphfix_wm08_20261119.md) · [`report_baseline_nonukv_1m.html`](report_baseline_nonukv_1m.html)

---

## 0. 目的、三套 Baseline 定义与验证结论

为统一 Unified KV (UKV) 实验线与 HiSparse (PR #53592) 实验线的原生 Baseline 性能基准，消除此前因并行切分、显存水位、交接协议、Model Runner 版本与统计窗口不一致导致的 >20% 基线偏差，后续所有 DSv4-Pro 原生 Baseline 统一遵循本规范（**统一使用** `NixlConnector` **拉取交接 +** `MooncakeStoreConnector` **全局前缀共享**），按代码树与并行布局划分为三套标准基线：

| 命名                   | 简称                        | 代码树                                                  | 并行布局                                         | Runner | 核心定位                                                                                                        |
| :------------------- | :------------------------ | :--------------------------------------------------- | :------------------------------------------: | :----: | :---------------------------------------------------------------------------------------------------------- |
| **Baseline 1**       | `ab12 + NIXL`             | `/dockerdata/vllm_main_ab12`                         | `A8m`（`PP1 × TP8` 分机）                        | V2     | UKV 对照原生基线（单机 8 卡整实例）                                                                                       |
| **Baseline 2**       | `PR #53592 + NIXL`        | `/dockerdata/.vllm_hisparse/...`                     | `A8m`（`PP1 × TP8` 分机）                        | V2     | HiSparse 关档基线（开启 HiSparse 见 §1.3）                                                                           |
| **Baseline 3**       | `Non-UKV E8m + NIXL`      | `trees/hg20`（`UNIFIED_KV=0`，已原生含 `layout_graph` 池修复） | `E8m`（`PP2 × TP4` 共置）                        | V1     | 原生非守恒 `PP2 × TP4` 消融基线（剥离并行布局与 UKV 守恒池贡献；D 端统一 `--watermark 0.05`，与 Baseline 1/2、HiSparse 及 UKV 对齐）         |
| **HiSparse**         | `hisparse_pp_pull + NIXL` | `trees/hisparse_pp_pull`（基于 PR #53592）               | `5P3D`（P 单机 `PP2×TP4`，D 单机 `TP8`）            | V2     | 主机锁页池卸载对比线（`host_pool_gib=256`、`u=0.97`、`--watermark 0.05`、`nostore`，详见 §1.3）                               |
| **UKV (**`hg20`**)** | `Unified KV 5P3D + NIXL`  | `trees/hg20` + `trees/hg20_ext`（`UNIFIED_KV=1`）      | `5P3D`（3 对 `PP2×TP4` P+D 共置 + 1 对双 P Helper） | V1     | 统一内存池主线（`40%` 热页驻留 + 同机 Peer Fetch + `50 GiB/节点` Host Swap + OOB/P0/P1 优化 + D 端 `--watermark 0.05`，详见 §1.5） |

> **为何 Baseline 3 必须基于** `trees/hg20` **（**`UNIFIED_KV=0`**）而非 Baseline 1/2 原生树**：`PR #53592` 树的 `NixlConnector`（拉取）在 `base_worker.py:956` 明确拒绝 `PP > 1` + 混合 KV（HMA），同树 `NixlPushConnector` 在 `base_worker.py:970` 禁止解码端 `PP > 1`；`ab12` 树的 `MooncakeStoreConnector` 亦在 `base.py:668` 拒绝 `pp_rank > 0` 元数据。因此，原生 `PP2 × TP4` 消融基线采用全集群已同步、具备 PP-aware NIXL Pull 与 PP-aware MooncakeStore 的标准 `trees/hg20` 树（内置 `layout_graph.py` 池修复 `0d4dec89...`），并显式关闭全部 UKV 特性（`UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0`）。

### 0.1 Baseline 1 vs Baseline 2 对齐验证（`2P2D`、`P128`）

在 `2P2D`（32 卡 `H20-3e`）、`PP1 × TP8`、`MAIN_EP=0`（TP 切分）、`gpu_memory_utilization=0.90`、`Model Runner V2`、`MTP k=2`、`Humming W4A8`、`retention=2048`、`1800s` 发压窗口下，Baseline 1 与 Baseline 2 的实测稳态吞吐严格对齐（落在 ±3% 单次运行波动内）：

| 指标                         | 统计窗口           | **Baseline 1：**`ab12 + NIXL` | **Baseline 2：**`PR #53592 + NIXL` | **跨树差异**       |
| :------------------------- | :------------- | --------------------------: | ---------------------: | -------------: |
| **后半稳态输出吞吐 (tok/s)**       | `[900, 1800)s` | **1,741.4**                 | **1,782.2**            | **−2.3%（波动内）** |
| **后半稳态输入吞吐 (tok/s)**       | `[900, 1800)s` | **157,306**                 | **159,719**            | **−1.5%（波动内）** |
| **后半稳态完成请求数**              | `[900, 1800)s` | **1,586**                   | **1,604**              | **−1.1%（波动内）** |
| **稳态输出吞吐 (tok/s)**         | `[300, 1800)s` | 1,680.1                     | 1,776.6                | −5.4%          |
| **AIPerf 全窗口输出吞吐 (tok/s)** | `0–2400s`      | 1,238.3                     | 1,278.7                | −3.2%          |
| **全窗口完成请求数 (**`err=0`**)** | `0–2400s`      | **2,883**                   | **2,910**              | **−0.9%（波动内）** |
| **TTFT 均 / p50 / p90 (s)** | `[900, 1800)s` | 36.52 / 35.96 / 54.48       | 51.77 / 49.54 / 70.18  | —              |
| **ITL 均 / p50 (ms)**       | `[900, 1800)s` | 32.7 / 32.0                 | 15.8 / 15.6            | —              |
| **P / D 稳态 KV 均值**         | `[900, 1800)s` | 76.8% / 93.6%               | 76.7% / 54.7%          | —              |

### 0.2 Baseline 3（`Non-UKV E8m`）实测特征与已知风险（`4P4D`、`P320`）

在 `4P4D`（64 卡 `H20-3e`）、`E8m`（`PP2 × TP4` 共置）、`8-NIC × 4 池 × 450 GB` Store、`P320`、`u90`、`retention=2048`、`1800s + 600s` 下，Baseline 3 展现出“高稳态吞吐潜力 + 非守恒峰值撞池崩溃”的典型双面特征：

| 指标                                           | **Baseline 1 (**`ab12 A8m`**)** | **Baseline 2 (**`PR #53592 A8m`**)** | **Baseline 3 (**`Non-UKV E8m + 8-NIC`**)** |
| :------------------------------------------- | ------------------------------: | -----------------------------------: | -----------------------------------------: |
| **P / D 单实例逻辑 KV 容量**                        | `793.9K / 2,062.9K`             | `404.9K / 1,209.3K`                  | `**1,607.0K / 4,123.7K`**                  |
| `**[600, 1200)s` 满血稳态 (`tok/s`)**            | `3,050.2`                       | `3,046.1`                            | `**4,345.1`（`+42.6%` vs Base 2）**          |
| `**[900, 1800)s` 后半稳态 (`tok/s`)**            | `3,035.6`                       | `2,893.3`                            | `3,478.4`*（`t=1,321s` `d1` 崩溃后仅剩 3D）       |
| `**[300, 1800)s` 稳态 (`tok/s`)**              | `2,882.2`                       | `2,809.5`                            | `3,740.3`*                                 |
| **全窗完成数 / 错误数**                              | `5,496` / `0`                   | `5,297` / `0`                        | `8,308` / `**680`**                        |
| **稳态** `P_wait` **/** `D_run` **/ TTFT p50** | `292.5` / `18.3/D` / `81.67 s`  | `344.5` / `9.4/D` / `98.99 s`        | `**139.6` / `45.4/D` / `27.10 s`**         |

> **致命短板说明**：`PP2 × TP4` 将 P 端容量翻倍并把 `45–66 条/D` 活跃长会话灌入非守恒模式的 D 实例后，缺乏 UKV 守恒池（`40%` 热页驻留 + 同机 Peer Fetch + Host Swap）兜底的 Baseline 3 会在长序列重尾波峰撞击 GPU KV 显存墙：`d1` 在压测第 `1,321.2 s` 冲顶 `99.9%` KV 水位并连续触发 `176` 次原生重算抢占，进而引发混合步 JIT 与 `layout_graph.py:118` 延迟捕图下的 PyTorch `CUDACachingAllocator` 断言（`it->second->use_count > 0`）及采样器 `Offset increment outside graph capture encountered unexpectedly` 崩溃，最终导致 `d1` 进程退出、`680` 条请求失败、末段 `[1500, 1800)s` 吞吐跌至 `2,592.1 tok/s`。

### 0.3 Baseline 3 双修复后在 1M 完整 AgentX 下的实测基线（`4P4D`、`P128 / P256 / P320`）

为根治 §0.2 的撞池抢占与图池崩溃，**Baseline 3 现默认合入两项公共修复**（同时适用于 256K 与 1M）：① `vllm/compilation/layout_graph.py` 共享图池生命周期修复（`hg15_layout_graph.patch`）；② D 端 `--watermark 0.08`（保留 FULL/PIECEWISE 主图、layout graph 与 MTP k=2）。在该标准配置下叠加 §1.4 的 1M 完整 AgentX 压测档（`--max-model-len 1048576`、`semianalysisai/cc-traces-weka-062126` 全部 393 条 trace），P/D 启动逻辑容量分别为 `3,519,946 tokens`（`16.91 GiB/卡`）与 `5,806,306 tokens`（`19.02 GiB/卡`），三档实测均 **0 错误、0 取消、0 D 侧抢占**：

| 指标                                     | **原始 1M P320（无修复）**          | **双修复 P128**               | **双修复 P256（推荐）**             | **双修复 P320**               |
| :------------------------------------- | ---------------------------: | -------------------------: | ---------------------------: | -------------------------: |
| `**[900, 1800)s` 后半稳态 (`tok/s`)**      | `894.83`*                    | `3,067.29`                 | `**3,864.49`**               | `3,850.15`                 |
| `**[300, 1800)s` 稳态 (`tok/s`)**        | `1,431.47`*                  | `3,125.50`                 | `**3,636.09`**               | `3,548.43`                 |
| **全窗口输出吞吐，含排空 (**`tok/s`**)**          | `1,145.82`*                  | `2,310.96`                 | `2,598.97`                   | `2,611.57`                 |
| **成功 / 错误 / 取消请求**                     | `2,625 / 1,147 / 214`        | `5,598 / 0 / 0`            | `**6,083 / 0 / 0`**          | `5,939 / 0 / 0`            |
| **TTFT 均 / p50 / p99 (**`s`**)**       | `109.58 / 69.80 / 556.07`    | `8.47 / 3.58 / 117.08`     | `**42.48 / 23.65 / 368.94`** | `72.97 / 51.00 / 481.31`   |
| **ITL 均 / p99 (**`ms`**)**             | `23.76 / 50.08`              | `27.49 / 43.89`            | `35.72 / 60.70`              | `35.06 / 51.76`            |
| **成功请求输入均值 / p99 / 最大 (**`tokens`**)** | `141.3K / 703.7K / 950.8K`   | `106.1K / 666.8K / 807.5K` | `121.6K / 683.2K / 950.8K`   | `125.7K / 669.4K / 950.8K` |
| **D 累计抢占 / D KV 峰值**                   | `172`（`d1, d3` 崩溃）/ `100.0%` | `**0`** / `82.64%`         | `**0`** / `92.12%`           | `**0`** / `92.11%`         |
| **P 累计抢占合计**                           | `28`                         | `1`                        | `**9`**                      | `57`                       |

> **关键说明**：
>
> - **默认推荐点为** `P256`：`P256 → P320` 吞吐已进入平台期（`3,864 → 3,850 tok/s`），但平均 TTFT 上升 `+71.8%`、P 侧抢占由 `9` 增至 `57`。
> - **实测均长与全集均长的差异**：完整 `cc-traces-weka-062126` 静态全集输入均值为 `**218.9K`**（`>256K` 占 `30.0%`），而标准 `inferencex-agentx-mvp`（默认切点比例 `0.0–1.0`）在 `1800s` 闭环压测下仅推进约 `6%` 请求且短请求周转更快，实际在途输入均值落在 `106K–126K`（`>256K` 占 `7.6%–12.1%`），使每台 D 在 `92.1%` 水位下稳态可容纳 `33–37` 条并发。若需专项压测逼近 `~200K+` 在途均长的容量极限，可在 AIPerf 侧配置中后段切点比例（见 §1.4）。

---

## 1. 三套 Baseline 的公共对齐参数与差异对照表

### 1.1 必须严格锁死的一致项（公共配置）

| 维度                      | 参数 / 环境变量                                                             | 统一取值                                                               | 说明                                                                                                                                               |
| :---------------------- | :-------------------------------------------------------------------- | :----------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------- |
| **模型权重**                | `MODEL_PATH`                                                          | `.../DeepSeek-V4-Pro/snapshots/b5968e91...`                        | 官方 Pro 格式（`--served-model-name dsv4-flash`）                                                                                                      |
| **MoE 并行切分**            | `MAIN_EP`                                                             | `0`                                                                | 全部三套均关闭 `--enable-expert-parallel`；拓扑切分见 §1.2（Base 1/2 为 `PP1×TP8`，Base 3 为 `PP2×TP4`）                                                           |
| **显存水位**                | `MAIN_P_GPU_MEM_UTIL` / `MAIN_D_GPU_MEM_UTIL`                         | Baseline：`0.90` / `0.90`；HiSparse D：`**0.97`**（备选 `0.95` / `0.93`） | Baseline 1/2/3 P 与 D 严格对齐 `0.90`；HiSparse D 因可扩展 KV 收缩后余量充裕，标准档上调至 `0.97`（见 §1.3）                                                                |
| **D 端防抢占水位**            | `MAIN_D_WATERMARK` / `UKV_D_EXTRA_ARGS`（`--watermark`）                | `0.05`（P 保持 `0.0`）                                                 | Baseline 1 / 2 / 3、HiSparse 与 UKV `hg20` 公平对齐统一设为 `0.05`（准入上限 `95%`；1M 实测运行态穿透准入线峰值仅 `+0.22%`，`0.05` 仍具 `~22×` 安全余量且较 `0.08` 额外释放 `+3.3%` 可用 KV） |
| **投机采样**                | `MAIN_SPEC_METHOD` / `MAIN_SPEC_K`                                    | `mtp`, `k=2`, `probabilistic`                                      | 同时自动导出 `VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1`                                                                                                      |
| **MoE 算子后端**            | `MAIN_P_MOE` / `MAIN_D_MOE` / `W4A8`                                  | `humming`, `MAIN_P_W4A8=1`, `MAIN_D_W4A8=1`                        | P、D 均使用 Humming W4A8（`float8e4m3` 输入量化 + Indexed GEMM）                                                                                           |
| **注意力与 KV 类型**          | `--kv-cache-dtype` / D `--attention-config`                           | `fp8_ds_mla` / `FLASHMLA_SPARSE_DSV4`                              | 256K 版 `--max-model-len 262144`；1M 长上下文版 `--max-model-len 1048576`（见 §1.4）                                                                       |
| **批处理与序列数**             | `P` / `D` `max_batched_tokens` & `max_num_seqs`                       | P: `8192` & `128`（`--enforce-eager`） D: `2048` & `256`             | D 端 CUDA Graph 模式与捕获桶因 Runner 版本略有差异，详见 §1.2                                                                                                     |
| **滑窗保留周期**              | `MAIN_RETENTION`                                                      | `2048`                                                             | 禁止使用 `start_main.sh` 旧默认 `16384`                                                                                                                 |
| **P→D 交接与前缀池**          | `MAIN_PD_TRANSPORT`                                                   | `nixl`                                                             | P: `MultiConnector[MooncakeStore(kv_both), Nixl(kv_producer)]` D: `MultiConnector[Nixl(kv_consumer), MooncakeStore(kv_consumer)]`                |
| **全局共享 Mooncake Store** | `AGX_STORE_DEVICES` / `AGX_STORE_PAIR_POOLS` / `AGX_STORE_SHARD_POOL` | **64 卡：**`8 NIC × 4 池 × 450 GB`（共 `1800 GB`） 32 卡：`8 NIC × 700 GB` | 64 卡默认在 4 个偶数节点（`HOSTS[0,2,4,6]`）各起 1 个 8-NIC（`mlx5_bond_1..8`）`450 GB` Pool Owner，共享头节点 `:50051` Master；`STORE_DROP_CACHES=1`                   |
| **网络与哈希确定性**            | RDMA / UCX / Hash                                                     | `8 × mlx5_bond_{1..8}`, `GID=3`, `PYTHONHASHSEED=0`                | `UCX_IB_ROCE_REACHABILITY_MODE=all`                                                                                                              |
| **压测与统计口径**             | AIPerf `inferencex-agentx-mvp`                                        | `--benchmark-duration 1800` + `grace 600` + `--burst-phase-starts` | 统一报 `[900,1800)s`、`[300,1800)s`、全窗口（注：§0.1 旧 `2P2D` 对齐归档使用单 NIC；Base 3 另附 `[600,1200)s` 满血窗）                                                     |

### 1.2 三套 Baseline 的环境与配置差异对照表

> **严禁混用警告**：Baseline 1（`ab12`）必须使用 `/dockerdata/vllm_main_ab12`（含补丁 ①–⑫），**严禁使用裸** `/dockerdata/vllm_main`（裸树缺补丁 ⑨ `IGNORE_EAGLE` 会导致 MTP 下 Store 命中率归 0%，缺 V2 补丁会导致启动崩溃）。Baseline 3 必须使用 `**/dockerdata/ukv3m/venv_hk0118/bin/python`（含 `humming-kernels 0.1.18` 新核，严禁使用旧 `/dockerdata/ukv3m/venv/bin/python` 的 `0.1.6` 旧 `128×128` 核）**，且必须显式导出 `MAIN_EXTRA_ENV` 关闭 UKV，否则会退化为 UKV 守恒池模式。

| 适配项                                | **Baseline 1：**`ab12 + NIXL`（`PP1×TP8`）                          | **Baseline 2：**`PR #53592 + NIXL`（`PP1×TP8`）                                                                                                                                                                                                                                               | **Baseline 3：**`Non-UKV E8m + NIXL`（`PP2×TP4`）                                                                                                                                                                               |
| :--------------------------------- | :--------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **布局与并行切分**                        | `RUN_LAYOUT=A8m`（`PP=1, TP=8` 分机）                                | `RUN_LAYOUT=A8m`（`PP=1, TP=8` 分机）                                                                                                                                                                                                                                                          | `**RUN_LAYOUT=E8m`**（`PP=2, TP=4` 共置：每对双机 GPU `0-3` 跑 P、GPU `4-7` 跑 D）                                                                                                                                                       |
| `MAIN_TREE`                        | `/dockerdata/vllm_main_ab12`                                     | `/dockerdata/.vllm_hisparse/lib/python3.12/site-packages`                                                                                                                                                                                                                                  | `/dockerdata/ukv3m/agentx_repro/trees/hg20`（全集群 16 节点已同步，原生合入 `layout_graph.py` 池修复 `0d4dec89...`）                                                                                                                                         |
| `MAIN_TREE_EXT`                    | *(不设)*                                                           | *(不设)*                                                                                                                                                                                                                                                                                     | `/dockerdata/ukv3m/agentx_repro/trees/hg20_ext`（全集群自包含 C++/CUDA 扩展）                                                                                                                                                                                 |
| `MAIN_PYTHON` / `MAIN_VLLM_PYTHON` | `/dockerdata/.vllm_main/bin/python` (cu129)                      | `/dockerdata/.vllm_hisparse/bin/python` (torch 2.14+cu130)                                                                                                                                                                                                                                 | `**/dockerdata/ukv3m/venv_hk0118/bin/python**`（`humming-kernels 0.1.18`；严禁使用旧 `venv` `0.1.6`）                                                                                                                                |
| `MAIN_HS_RUNTIME`                  | *(不设)*                                                           | `/dockerdata/hisparse_run`（`libstdc++`、`gcc-13` shim、`dg_cache`）                                                                                                                                                                                                                           | *(不设)*                                                                                                                                                                                                                       |
| `MAIN_RUNNER_V2`                   | `1`（V2 Model Runner）                                             | `1`（V2 Model Runner）                                                                                                                                                                                                                                                                       | `**0`（V1 Model Runner）**                                                                                                                                                                                                     |
| `MAIN_HUMMING_GEMM_TYPE`           | `1`（整数枚举）                                                        | `indexed`（字符串枚举）                                                                                                                                                                                                                                                                           | `indexed`（字符串枚举）                                                                                                                                                                                                             |
| `MAIN_RETENTION_CLI`               | *(不设，走 env* `VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048`*)*       | `1`（走 CLI `--prefix-cache-retention-interval 2048`）                                                                                                                                                                                                                                        | *(不设，走 env* `VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048`*)*                                                                                                                                                                   |
| **D 端 CUDA Graph**                 | `FULL_DECODE_ONLY`，`[3,12,24,48,96,192,288,384,480,576,672,768]` | `FULL_DECODE_ONLY`，`[3,12,24,48,96,192,288,384,480,576,672,768]`                                                                                                                                                                                                                           | `FULL_AND_PIECEWISE`，`[3,6,12,24,36,48,72,96,120,144,168,192,240,288]`，`MAIN_ESTIMATE_CUDAGRAPHS=0`                                                                                                                          |
| **专属开关 / 附加项**                     | `MAIN_D_WATERMARK=0.05`（公共继承，P 保持 `0.0`）                      | `MAIN_D_WATERMARK=0.05`（公共继承）；*(开启 HiSparse 时切换* `MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull`*，P 设* `INST_TP=4 INST_PP=2`*，D 设* `INST_TP=8 INST_PP=1` `MAIN_D_GPU_MEM_UTIL=0.97` `MAIN_D_HISPARSE=1` `MAIN_D_HISPARSE_GIB=256` `MAIN_D_WATERMARK=0.05` `MAIN_D_STORE_ROLE=none`*，见 §1.3)* | `MAIN_D_WATERMARK=0.05`（公共继承，P 保持 `0.0`） `MAIN_EXTRA_ENV="UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 VLLM_DISABLE_LAYOUT_GRAPH=0"` `MAIN_D_EXTRA_ENV="VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1"` |

### 1.3 `HiSparse (wm=0.05 + nostore + u=0.97 + P PP2×TP4 / D TP8)` 标准实验参数规范（基于 `hisparse_pp_pull` 覆盖树）

在 **Baseline 2 (**`PR #53592 + NIXL`**)** 基础上开启 HiSparse 进行公平横向对标（如 `5P3D` `P256 / P320 / P384` 或 `1P1D` 离线定批）时，使用已同步至全集群 16 节点的 `**hisparse_pp_pull` 覆盖树**，使 **Prefill 实例升级为单机 8 卡** `PP2 × TP4`（NIXL Pull 支持跨 `PP2→PP1` 异构拉取），**Decode 实例保持单机 8 卡** `PP1 × TP8` 并上调 D 端显存水位至 `**0.97`**（保守备选 `0.95` / `0.93`；历史 `wm=0.08 + nostore` 消融依据见 [`REPORT_hisparse_p256_watermark08_and_nostore_fix_20261118.md`](REPORT_hisparse_p256_watermark08_and_nostore_fix_20261118.md)）：

| 类别               | 参数 / 环境变量                                                | 默认 / 标准取值                                               | 说明与实测生效值（`probe_hisparse_pp2_u95_20261119` 与 1M `P320` 日志核验）                                                                                                                                                                                                                                                                                                                                  |
| :--------------- | :------------------------------------------------------- | :------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **代码覆盖树**        | `MAIN_TREE`                                              | `/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull` | 全集群 16 台节点已同步；在 PR #53592 树上补丁 `nixl/{base_worker,pull_worker}.py` 与 `base.py`，支持 P 端 `PP2 × TP4` 与 D 端 `TP8` 异构 NIXL Pull 交接                                                                                                                                                                                                                                                                 |
| **异构 P/D 拓扑**    | P: `INST_TP` / `INST_PP` D: `INST_TP` / `INST_PP`        | P: `4` / `2`（单机 8 卡） D: `8` / `1`（单机 8 卡）               | `scripts12n/start_main.sh` 单机 `INST_HOSTS="<p_host>"` + `INST_TP=4 INST_PP=2` 自动启用单机 `PP2 × TP4`（`GPU KV cache size: 534,622 tokens / 2.04× 262K`，较原 `TP8` `404,884 tokens` 扩容 `**+32.0%`**）；D 保持 `TP8 × PP1`                                                                                                                                                                                 |
| **D 端显存水位**      | `MAIN_D_GPU_MEM_UTIL` (`--gpu-memory-utilization`)       | `**0.97`**（保守备选 `0.95` / `0.93`）                        | 1M 档下实测 `u=0.95`（配额 `132.74 GiB`）热身后仅提交 `57,725` blocks（`18.12 GiB`），满载峰值 `133.72/140.40 GiB` 仍留 `6.69 GiB` 物理余量；上调至 `**u=0.97`**（配额 `135.54 GiB`）可回收 `+2.80 GiB`（GPU KV 池增至 `~20.91 GiB / ~66,610` blocks，`+15.4%`），仍保留 `~3.9 GiB` 物理余量（含 `1.23 GiB` 瞬态预留）。256K 历史核验参考：`u=0.95` 热身收缩后可用 `70,720` blocks（`22.19 GiB`），1P1D `96K` `bs=64/76` 均 `0` 抢占 `0` OOM；P 端保持 `MAIN_P_GPU_MEM_UTIL=0.90` |
| **启用开关**         | `MAIN_D_HISPARSE`                                        | `1`                                                     | 在 D 端 `MultiConnector` 中挂载 `HiSparseConnector`（`kv_role="kv_both"`），启动前自动执行 `echo 1 > /proc/sys/vm/compact_memory` 避免 `cudaHostRegister` 碎片失败                                                                                                                                                                                                                                                 |
| **主机卸载池**        | `MAIN_D_HISPARSE_GIB` (`host_pool_gib`)                  | `256`                                                   | 每台 D 在 `/dev/shm` 创建共享 mmap 锁页池，实测 `**255.8 GiB`（`244,922` blocks）**；仅** `TP rank 0` **执行 NIXL DRAM 注册与拉取；单 D 稳态最大并发** `**6.01×` `****262,144` **tokens**                                                                                                                                                                                                                                     |
| **防抢占水位**        | `MAIN_D_WATERMARK` (`--watermark`)                       | `0.05`（与 Baseline 1/2/3 对齐）                             | vLLM 原生空闲块准入水位（无人工并发常数）；1M `P320`（`u=0.95, wm=0.08`）实测运行态解码增长穿透准入线峰值仅 `+0.22%`（`92.0% -> 92.22%`），下调至 `0.05` 在 `u=0.97`（`~66,610` 块）下仍保留 `~3,330` 保底块（`~1.05 GiB`，安全倍率 `~22×`），同时较 `0.08` 额外释放 `+3.3%` 可用 GPU KV（历史 `0.08` 消融参考见前文报告）                                                                                                                                                         |
| **剥离 D 端 Store** | `MAIN_D_STORE_ROLE`                                      | `none`                                                  | 省略 D 端因 `@group` 异构恒定 `0%` 命中的 `MooncakeStoreConnector`，消除水位门控下每步 `~46 ms` 的 `lookup_exists` 同步 RPC 风暴（与 UKV D 端无 Store 职责对称）                                                                                                                                                                                                                                                                 |
| **热缓冲尺寸**        | `attention_config.hisparse_config.device_buffer_size`    | `None`（自动推导）                                            | 默认按 `(max_query_len + 1) × index_topk = (3 + 1) × 1024 = 4096` 行自动配置（`MTP k=2` 下单步融合验证硬下界为 `3072` 行 + `1024` 行跨步 LRU 余量）                                                                                                                                                                                                                                                                      |
| **可扩展 KV 缓存**    | `MAIN_EXTENSIBLE_KV`                                     | *(不设，默认开启)*                                             | NIXL 传输下保持开启；`u=0.95` 下热身后将 GPU 池由 `82,876` 块（`26.01 GiB`）精简为 `70,720` 块（`22.19 GiB`）以容纳 CUDA Graph（保留 `0.98 GiB` 瞬态激活余量）                                                                                                                                                                                                                                                                     |
| **其余自动适配**       | `flashinfer_all_reduce` / `VLLM_USE_BREAKABLE_CUDAGRAPH` | `trtllm` / `1`                                          | 引擎检测到 HiSparse 时自动规避 `mnnvl` 融合 all-reduce 崩溃（`vllm#64327`）并启用可中断 CUDA Graph                                                                                                                                                                                                                                                                                                                  |

> **注**：2026-11-18/19 归档的 `5P3D HiSparse (wm08+nostore)`（`P256 / P320 / P384`）在 `run_group.sh` 中沿用了 `AGX_STORE_POOL=1800GB`（单池单 NIC `mlx5_bond_1`），其中 Store 峰值仅 `1,220–1,440 / 1,760 GB` 且无淘汰；若需与 `UKV` 8-NIC 四池 Store 完全同构，按 §2.2 额外导出 `AGX_STORE_DEVICES=mlx5_bond_1..8`、`AGX_STORE_PAIR_POOLS=1`、`AGX_STORE_SHARD_POOL="450 GB"` 即可。

### 1.4 1M 长上下文压测档改动（Baseline / HiSparse / UKV 共享）

在 DeepSeek-V4-Pro 原生 1M 上下文（`max_position_embeddings=1048576`，YaRN `factor=16`）与完整版 AgentX 数据集下进行长上下文压测时，**Baseline / HiSparse / UKV 共享以下统一的压测档覆盖项**（其余服务端拓扑、并行切分与各自特性配置均保持不变）：

| 类别                 | 参数 / 环境变量                                                      | 标准取值                                                                                                              | 说明与校验要求                                                                                                                                                                                                                                                |
| :----------------- | :------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **服务端与客户端上下文**     | `MAIN_MAX_MODEL_LEN`（`--max-model-len`） `--max-context-length` | `1048576` / `1048576`                                                                                             | P 与 D 服务端以及 AIPerf 客户端同步放开至 1M（替代 256K 档的 `262144`）                                                                                                                                                                                                    |
| **完整 AgentX 数据集**  | `DATASET_DIR` / `AGX_DATASET_ENTRIES`                          | `semianalysisai/cc-traces-weka-062126` rev `23f152f6f0f9399a85901b89a6458def0ef16729` `--num-dataset-entries 393` | `traces.jsonl`（`1,847,151,435 B`，SHA256 `29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276`）；共 `393` 条 trace / `98,827` 条请求，全集静态输入均值 `218.9K`，最大 `989,824` tokens，`>256K` 占 `30.0%`；显式设 `AGX_DATASET_ENTRIES=393` 与并发解耦                 |
| **推荐压测并发点**        | `--concurrency`                                                | `**256`**（延迟优先 `128`，高压参考 `320`）                                                                                  | 1M 下 P256 为当前最佳吞吐—延迟折中；P320 吞吐趋于平台但 TTFT 与 P 侧排队明显增加                                                                                                                                                                                                   |
| **可选：中后段长上下文压力切点** | `--trajectory-start-min-ratio` `--trajectory-start-max-ratio`  | 标准 MVP：`0.0` / `1.0`（默认） 长上下文专项压力：如 `**0.5` / `0.85`**                                                            | `inferencex-agentx-mvp` 属于 `AGENTIC_REPLAY` 模式（`--fixed-schedule-start-offset` 不生效），这两个参数为软默认，CLI 显式传入即可覆盖。标准 `0.0–1.0` 在 `1800s` 闭环下实测输入均值约 `106K–126K`；提高切点下界可避开早段短请求、把在途均长推向全集 `~200K+` 以压测 D 侧容量极限（注意：warmup 变长，且**不可与标准** `0.0–1.0` **口径横向混比吞吐**） |

### 1.5 `UKV hg20 (5P3D + wm=0.05 + 8-NIC Store + OOB/P0/P1)` 标准实验参数规范

`UKV hg20` 与 Baseline 3 共享同一份已同步至全集群 16 节点的 `trees/hg20` + `trees/hg20_ext` 代码树及 `/dockerdata/ukv3m/venv_hk0118/bin/python`（`humming-kernels 0.1.18`），通过 `scripts3m/common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3_nixlspec_8nic_hg20.env` 统一管理全部参数：

| 类别                                 | 参数 / 环境变量                                                                                                          | 标准取值                                                                                    | 说明与对齐口径                                                                                                                                                     |
| :--------------------------------- | :----------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **代码树与环境**                         | `UKV_TREE_NAME` / `VLLM_PYTHON`                                                                                    | `hg20`（`trees/hg20` + `trees/hg20_ext`） / `/dockerdata/ukv3m/venv_hk0118/bin/python`    | 全集群 16 节点已同步（含 P1 新编 `unified_kv_peer_fetch` `sm_90` 扩展与 `humming-kernels 0.1.18`）                                                                          |
| **标准配置 Env**                       | `UKV_MODE_ENV`                                                                                                     | `common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3_nixlspec_8nic_hg20.env` | 全集群 16 节点 `scripts3m/` 已同步；继承 `hg18` 全栈参数并叠加 `--watermark 0.05` 与 `hg19/hg20` P0/P1 开关                                                                      |
| **64 卡 5P3D 拓扑**                   | `--pairs` / `--helper-pairs` / `--helper-mode`                                                                     | 3 对共置 P+D（`P0..P2` GPU `0-3`、`D0..D2` GPU `4-7`） + 1 对双 P Helper（`P3, P4`） / `import`   | 所有 P/D 均为跨双机 `PP2 × TP4`；Helper `P3/P4` 通过 8-NIC NIXL 零词元 OOB `ukv_import` 导入共置 `P0..P2`（`--helper-max-compute-inflight 10 --helper-max-lease-inflight 36`） |
| **显存与防抢占水位**                       | `UKV_P_GPU_MEM_UTIL` / `UKV_DECODE_GPU_MEM_UTIL` / `UKV_D_EXTRA_ARGS`                                              | `0.90` / `0.90` / 附带 `--watermark 0.05`                                                 | 与 Baseline 1/2/3 及 HiSparse 严格对齐：P/D `0.90`，D 端准入水位统一 `--watermark 0.05`                                                                                    |
| **UKV 守恒池与热页**                     | `UNIFIED_KV_RESIDENT_PAGE_RATIO` / `UNIFIED_KV_CONSERVE_POOL` / `UNIFIED_KV_PEER_FETCH`                            | `0.4` / `1` / `1`                                                                       | C4A 稀疏层按 `40%` 局部热页驻留 + 同机 NVLink Peer Fetch（仅 P 端拷贝子进程入 MPS，D 端由 `drop_consumer_mps_environment()` 自动移出 MPS）；D 端配 `256` 槽 Token Buffer（`fill_mode=stream`） |
| **D 端原位 Host Swap**                | `UNIFIED_KV_D_HOST_SWAP` / `UNIFIED_KV_D_HOST_SWAP_BLOCKS` / `WATERMARK`                                           | `1` / `85504`（`~50 GiB/节点`）/ `512`                                                      | 长尾高峰触发原位锁页内存换出/换入，避免原生重算抢占                                                                                                                                  |
| **Prefill OOB (**`hg18`**)**       | `UNIFIED_KV_OOB_BG_POLL` / `UNIFIED_KV_CTRL_CHANNEL`                                                               | `1` / `1`（主题过滤 ZMQ 多帧通道）                                                                | 步末 `peer_fetch_installs` 走 OOB 通道消除 PP2 流水线排空，Producer 后台线程 `0.5 ms` 推进跨机导入                                                                                 |
| **Decode Host (**`hg18`**)**       | `UNIFIED_KV_TRIM_DECODE_PROMPT_IDS` / `UNIFIED_KV_NIXL_BG_BUILD_DESCS` / `UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP` | `1` / `1` / `2`                                                                         | `O(1)` 词元切片与 `condense`、静态热页描述符后台构造、单步入批节流 `<=2`、Append-Only 延迟写回退休                                                                                         |
| **Decode P0/P1 (**`hg19/hg20`**)** | `UNIFIED_KV_REMOTE_TAIL_SINGLE_CACHE` / `UNIFIED_KV_PP_BLOCK_TABLE_SHADOW` / `UNIFIED_KV_DSV4_GRAPH_FRONT`         | `1` / `1` / `1`                                                                         | `_remote_tail` 单缓存直通、18 个非偏置独立页表 PP HBM Shadow + 单发射 Triton D2D（`HtoD −95.1%`）、DSv4 每层 `detect+mark+publish+map+split_attn` 单图融合 + 高优先级旁路流 `tokbuf_fill`    |
| **全局共享 Store 与路由**                 | `AGX_STORE_POOL` / `AGX_STORE_DEVICES` / `--front-proxy`                                                           | `4 × 450 GB = 1800 GB` / `mlx5_bond_1..8` / `ukv_pair_proxy_rs.py`                      | 4 个宿主对 A 机各起 1 个 8-NIC `450 GB` Pool Owner；路由 `--prefill-routing token_aware --decode-token-soft-cap 5000000 --handoff-inflight-soft-cap 12`                |
| **1M 上下文覆盖**                       | `CTX_1M=1`（`UKV_MAX_MODEL_LEN=1048576`）                                                                            | 与 §1.4 完全同口径                                                                            | 同步切换 `DATASET_DIR` 至 1M 完整 AgentX 数据集并设 `AGX_DATASET_ENTRIES=393`                                                                                           |

---

## 2. 一键编排启动脚本（推荐生产压测用法）

脚本目录位于每台机器的 `/dockerdata/ukv3m/agentx_repro/scripts12n/`（与仓库 `pd_dsv4_run/agentx_12node_20261103/scripts12n/` 同步）。

### 2.1 前置检查：设置机器组 `GROUP_<G>_HOSTS`

在头节点 `/dockerdata/ukv3m/agentx_repro/scripts12n/common12n.env` 中确认目标组主机列表（头节点排第 1 位）：

- **32 卡** `2P2D`**（4 台机器，布局** `RUN_LAYOUT=A`**：前 2 台** `P0, P1`**，后 2 台** `D0, D1`**）**：例如 `GROUP_M_HOSTS="28.12.25.175 28.12.25.81 28.12.128.166 28.12.131.87"`，Store 池默认 `700 GB`（8 NIC）。
- **64 卡** `4P4D` **分机（Baseline 1/2，8 台机器，布局** `RUN_LAYOUT=A8m`**：前 4 台** `P0..P3`**，后 4 台** `D0..D3`**）** 或 `5P3D`（`RUN_LAYOUT=B8m`：前 5 台 `P0..P4`，后 3 台 `D0..D2`）：默认启用 `8 NIC × 4 池 × 450 GB`（`AGX_STORE_POOL=1800GB`、`AGX_STORE_PAIR_POOLS=1`、`AGX_STORE_SHARD_POOL="450 GB"`）。
- **64 卡** `4P4D` **共置（Baseline 3，8 台机器，布局** `RUN_LAYOUT=E8m`**：4 个主机对，每对双机 GPU** `0–3` **跑 P、GPU** `4–7` **跑 D，P 与 D 均为** `PP2 × TP4`**，stage 0 在 A 机、stage 1 在 B 机）**：同样启用 `8 NIC × 4 池 × 450 GB`（池主落于 4 个主机对的 A 机 `HOSTS[0,2,4,6]`）。

### 2.2 一键启动脚本模板（在头节点执行）

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /dockerdata/ukv3m/agentx_repro

# 1. 选择机器组与拓扑：
#   - 32 卡 2P2D (Base 1/2):  GROUP=M, LAYOUT=A,   STORE_POOL="700GB",  PAIR_POOLS=0, CASES="128:1800"
#   - 64 卡 4P4D (Base 1/2):  GROUP=S, LAYOUT=A8m, STORE_POOL="1800GB", PAIR_POOLS=1, CASES="256:1800 320:1800 384:1800"
#   - 64 卡 5P3D (Base 2/HS): GROUP=S, LAYOUT=B8m, STORE_POOL="1800GB", PAIR_POOLS=1, CASES="256:1800 320:1800 384:1800"
#   - 64 卡 4P4D (Base 3):    GROUP=S, LAYOUT=E8m, STORE_POOL="1800GB", PAIR_POOLS=1, CASES="256:1800 320:1800"
#   - 切换 1M 完整 AgentX 长上下文压测档（Baseline / HiSparse / UKV 共享）：设置 CTX_1M=1（推荐 CASES="256:1800"）
GROUP=${GROUP:-S}
LAYOUT=${LAYOUT:-A8m}
STORE_POOL=${STORE_POOL:-1800GB}
CASES=${CASES:-"256:1800 320:1800 384:1800"}
CTX_1M=${CTX_1M:-0}
RUN_DIR=${RUN_DIR:-/dockerdata/ukv3m/agentx_repro/runs12n/nixl_baseline_$(date +%Y%m%d_%H%M)}
mkdir -p "$RUN_DIR"

# 1.5 默认 Mooncake Store 规格：8 NIC × 4 池 × 450 GB（64 卡）
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
export AGX_STORE_PAIR_POOLS=${AGX_STORE_PAIR_POOLS:-1}
export AGX_STORE_SHARD_POOL=${AGX_STORE_SHARD_POOL:-"450 GB"}

# 2. 三套 Baseline 严格共享的公共环境变量（Runner 版本由各方案显式指定）
COMMON_ENV="UKV_STACK=main \
MAIN_PD_TRANSPORT=nixl \
MAIN_EP=0 \
MAIN_P_GPU_MEM_UTIL=0.90 \
MAIN_D_GPU_MEM_UTIL=0.90 \
MAIN_D_WATERMARK=0.05 \
MAIN_SPEC_METHOD=mtp \
MAIN_SPEC_K=2 \
MAIN_P_MOE=humming \
MAIN_D_MOE=humming \
MAIN_P_W4A8=1 \
MAIN_D_W4A8=1 \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_RETENTION=2048 \
AGX_STORE_POOL=$STORE_POOL \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1"

# 2.5 1M 完整 AgentX 长上下文压测档覆盖（Baseline / HiSparse / UKV 共享）
if [[ "$CTX_1M" == "1" ]]; then
  COMMON_ENV="$COMMON_ENV \
MAIN_MAX_MODEL_LEN=1048576 \
DATASET_DIR=${DATASET_DIR_1M:-/dockerdata/ukv3m/agentx_repro/experiments/nonukv_e8m_1m_full_wm08_graphfix_p128_20261118/dataset} \
AGX_DATASET_ENTRIES=393"
fi

# ------------------------------------------------------------------------------
# Baseline 1：ab12 + NIXL（PP1 × TP8，V2 Runner）
# ------------------------------------------------------------------------------
BASELINE1_ENV="$COMMON_ENV \
MAIN_RUNNER_V2=1 \
MAIN_TREE=/dockerdata/vllm_main_ab12 \
MAIN_PYTHON=/dockerdata/.vllm_main/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/.vllm_main/bin/python \
MAIN_HUMMING_GEMM_TYPE=1"

UKV_OVERRIDE_ENV="$BASELINE1_ENV" \
RUN_LAYOUT="$LAYOUT" \
RUN_LABEL="baseline1_ab12_nixl" \
bash scripts12n/run_group.sh "$GROUP" "$RUN_DIR" $CASES

# ------------------------------------------------------------------------------
# Baseline 2：PR #53592 + NIXL（PP1 × TP8，V2 Runner，HiSparse 关档）
# ------------------------------------------------------------------------------
BASELINE2_ENV="$COMMON_ENV \
MAIN_RUNNER_V2=1 \
MAIN_TREE=/dockerdata/.vllm_hisparse/lib/python3.12/site-packages \
MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_HS_RUNTIME=/dockerdata/hisparse_run \
MAIN_RETENTION_CLI=1 \
MAIN_HUMMING_GEMM_TYPE=indexed"

UKV_OVERRIDE_ENV="$BASELINE2_ENV" \
RUN_LAYOUT="$LAYOUT" \
RUN_LABEL="baseline2_pr53592_nixl" \
bash scripts12n/run_group.sh "$GROUP" "$RUN_DIR" $CASES

# ------------------------------------------------------------------------------
# Baseline 2 + HiSparse (wm=0.05 + nostore + u=0.97 + P PP2×TP4 / D TP8) 标准档
# 注：使用 hisparse_pp_pull 覆盖树；start_main.sh 单机启动时：
#   - P 节点: MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull INST_TP=4 INST_PP=2 INST_HOSTS="<p_host>"
#   - D 节点: MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull INST_TP=8 INST_PP=1 INST_HOSTS="<d_host>" \
#             MAIN_D_GPU_MEM_UTIL=0.97 MAIN_D_HISPARSE=1 MAIN_D_HISPARSE_GIB=256 MAIN_D_WATERMARK=0.05 MAIN_D_STORE_ROLE=none
# （保守备选：MAIN_D_GPU_MEM_UTIL=0.95 / 0.93；若经 run_group.sh 走 B8m 需确保 P 实例以 INST_TP=4 INST_PP=2 拉起）
# ------------------------------------------------------------------------------
HISPARSE_NIXL_ENV="$BASELINE2_ENV \
MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull \
MAIN_D_GPU_MEM_UTIL=0.97 \
MAIN_D_HISPARSE=1 \
MAIN_D_HISPARSE_GIB=256 \
MAIN_D_WATERMARK=0.05 \
MAIN_D_STORE_ROLE=none"

UKV_OVERRIDE_ENV="$HISPARSE_NIXL_ENV" \
RUN_LAYOUT="$LAYOUT" \
RUN_LABEL="${LAYOUT}_5p3d_hs_pp2p_u97_wm05_nostore_nixl" \
bash scripts12n/run_group.sh "$GROUP" "$RUN_DIR" $CASES

# ------------------------------------------------------------------------------
# Baseline 3：Non-UKV E8m + NIXL（PP2 × TP4 共置，V1 Runner，关闭 UKV）
# 注意：必须使用 venv_hk0118 (humming-kernels 0.1.18)，强制 RUN_LAYOUT=E8m，
#       MAIN_TREE 使用全集群已同步的标准 trees/hg20（已原生合入 layout_graph.py 池修复 0d4dec89...），
#       D 端统一继承 MAIN_D_WATERMARK=0.05，并注入 MAIN_EXTRA_ENV / MAIN_D_EXTRA_ENV。
# ------------------------------------------------------------------------------
BASELINE3_ENV="$COMMON_ENV \
MAIN_RUNNER_V2=0 \
MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hg20 \
MAIN_TREE_EXT=/dockerdata/ukv3m/agentx_repro/trees/hg20_ext \
MAIN_PYTHON=/dockerdata/ukv3m/venv_hk0118/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/ukv3m/venv_hk0118/bin/python \
MAIN_HUMMING_GEMM_TYPE=indexed \
MAIN_D_WATERMARK=0.05 \
MAIN_D_CG_MODE=FULL_AND_PIECEWISE \
MAIN_D_CG_SIZES=[3,6,12,24,36,48,72,96,120,144,168,192,240,288] \
MAIN_ESTIMATE_CUDAGRAPHS=0"

MAIN_EXTRA_ENV="UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 VLLM_DISABLE_LAYOUT_GRAPH=0" \
MAIN_D_EXTRA_ENV="VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1" \
UKV_OVERRIDE_ENV="$BASELINE3_ENV" \
RUN_LAYOUT=E8m \
RUN_LABEL="baseline3_nonukv_e8m_nixl" \
bash scripts12n/run_group.sh "$GROUP" "$RUN_DIR" $CASES

# ------------------------------------------------------------------------------
# UKV hg20：5P3D + wm=0.05 + 8-NIC Store + OOB/P0/P1（PP2 × TP4，V1 Runner）
# 说明：与 Baseline 3 共享 trees/hg20 + trees/hg20_ext 与 venv_hk0118，
#       统一使用 scripts3m/launch_5p3d_hg20_nixlspec_8nic_wm05.sh 一键拉起
#       （支持 PARALLEL=256/320/384 与 CTX_1M=1 切 1M 完整 AgentX 压测档）。
# ------------------------------------------------------------------------------
PARALLEL=320 CTX_1M="$CTX_1M" \
TAG="ukvhg20_nixlspec_8nic_5p3d_wm05_p320_$(date +%Y%m%d)" \
bash /dockerdata/ukv3m/agentx_repro/scripts3m/launch_5p3d_hg20_nixlspec_8nic_wm05.sh
```

后台常驻运行方式（防止 SSH 断连）：

```bash
(setsid nohup bash run_nixl_baselines.sh > "$RUN_DIR/chain.log" 2>&1 < /dev/null &)
```

---

## 3. 展开后的底层各组件独立启动命令明细（供单步排障与核对）

`run_case_12n.py` + `start_main.sh` 在后台实际展开执行的 4 个核心组件命令如下：

### 3.1 全局共享 Mooncake Store（头节点 Master `:50051` + 4 节点 Pool Owner `:50052`）

由 `scripts12n/store_12n.sh <LOG_DIR> <POOL_SIZE>` 启动，并在所有节点生成 `/tmp/mooncake_12n.json`（`device_name` 为 `mlx5_bond_1..8`）：

```bash
# Master（头节点 HOSTS[0]）
mooncake_master --rpc_address <HEAD_IP> --rpc_port 50051

# Pool Owners（64 卡默认 4 × 450 GB，分别运行于 HOSTS[0], HOSTS[2], HOSTS[4], HOSTS[6]）
MC_MAX_MR_SIZE=1073741824 mooncake_client --host <POOL_HOST_IP> --port 50052 \
  --master_server_address <HEAD_IP>:50051 \
  --metadata_server P2PHANDSHAKE \
  --protocol rdma \
  --device_names mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8 \
  --global_segment_size "450 GB"
```

### 3.2 Prefill 实例展开命令（Baseline 1/2：单机 8 卡 `PP1 × TP8`）

```bash
export PYTHONPATH="$MAIN_TREE"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1
export PYTHONHASHSEED=0 VLLM_HOST_IP="<THIS_HOST_IP>"
export NCCL_SOCKET_IFNAME=bond1 NCCL_IB_GID_INDEX=3
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0
export MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1
export VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048
export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
# Baseline 1 (ab12) 设 1；Baseline 2 (PR #53592) 设 indexed（且额外导出 LD_LIBRARY_PATH / PATH / DG_JIT_CACHE_DIR 指向 /dockerdata/hisparse_run）
export VLLM_HUMMING_MOE_GEMM_TYPE=1   # 或 indexed

# NIXL 跨机 8 口 RoCE 配置
export NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all
export UCX_NET_DEVICES=mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1
export VLLM_NIXL_SIDE_CHANNEL_HOST="<THIS_HOST_IP>"
export VLLM_NIXL_SIDE_CHANNEL_PORT=5559   # p0=5559, p1=5569, ...

VLLM_PORT=20000 "$MAIN_PYTHON" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name dsv4-flash --trust-remote-code \
  --reasoning-parser deepseek_v4 --kv-cache-dtype fp8_ds_mla \
  --max-model-len 262144 --enable-chunked-prefill \
  --tensor-parallel-size 8 --seed 42 --no-enable-log-requests --host 0.0.0.0 \
  --port 8100 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}' \
  --max-num-batched-tokens 8192 --enable-prefix-caching \
  --gpu-memory-utilization 0.90 --max-num-seqs 128 --enforce-eager \
  --moe-backend humming \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
  # 注：Baseline 2 (PR #53592) 树额外附带 CLI 参数 --prefix-cache-retention-interval 2048
```

### 3.3 Decode 实例展开命令（Baseline 1/2：单机 8 卡 `PP1 × TP8`）

```bash
# 继承与 P 相同的公共环境变量，Side Channel 端口 d0=5659, d1=5669, ...
export VLLM_NIXL_SIDE_CHANNEL_HOST="<THIS_HOST_IP>"
export VLLM_NIXL_SIDE_CHANNEL_PORT=5659

VLLM_PORT=30000 "$MAIN_PYTHON" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name dsv4-flash --trust-remote-code \
  --reasoning-parser deepseek_v4 --kv-cache-dtype fp8_ds_mla \
  --max-model-len 262144 --enable-chunked-prefill \
  --tensor-parallel-size 8 --seed 42 --no-enable-log-requests --host 0.0.0.0 \
  --port 8200 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}' \
  --enable-prefix-caching \
  --max-num-batched-tokens 2048 \
  --attention-config '{"backend":"FLASHMLA_SPARSE_DSV4"}' \
  --moe-backend humming \
  --gpu-memory-utilization 0.90 --max-num-seqs 256 --watermark 0.05 \
  --distributed-executor-backend mp \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[3,12,24,48,96,192,288,384,480,576,672,768]}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_consumer"}]}}'
  # 注：Baseline 2 (PR #53592) 树额外附带 --prefix-cache-retention-interval 2048
```

#### 3.3.1 `HiSparse (hisparse_pp_pull: P PP2×TP4 / D TP8 + u=0.97 + wm=0.05 + nostore)` 差异展开命令

相对 §3.2 / §3.3 的 Baseline 2（`PR #53592`）命令，统一将 `MAIN_TREE` 指向 `/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull`（全集群 16 台节点已同步），并通过 `scripts12n/start_main.sh` 将 P 切为单机 8 卡 `PP2 × TP4`、D 保持 `TP8` 并上调显存至 `0.97`（保守备选 `0.95` / `0.93`）：

```bash
# 公共切换（P 与 D 共享）
export MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull
export PYTHONPATH="$MAIN_TREE"

# 1) Prefill（单机 8 卡 PP2 × TP4；start_main.sh 传 INST_TP=4 INST_PP=2 INST_HOSTS="<p_host>"）
export GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
unset VLLM_PORT
# 相对 §3.2 将 --tensor-parallel-size 8 替换为：
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --distributed-executor-backend mp \
  --gpu-memory-utilization 0.90 --prefix-cache-retention-interval 2048

# 2) Decode（单机 8 卡 PP1 × TP8 + HiSparse u=0.97；start_main.sh 传 INST_TP=8 INST_PP=1 INST_HOSTS="<d_host>"）
# 启动前紧缩主机页表，确保 256 GiB /dev/shm 锁页池 cudaHostRegister 成功
echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true

# 在 §3.3 Baseline 2 Decode 命令基础上调整 --gpu-memory-utilization、保留 --watermark 0.05 并替换 --kv-transfer-config：
  --gpu-memory-utilization 0.97 \
  --watermark 0.05 \
  --prefix-cache-retention-interval 2048 \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"},{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":256}}]}}'
```

#### 3.3.2 Baseline 3（`Non-UKV E8m`，`PP2 × TP4` 跨双机共置）差异展开命令

相对 §3.2 / §3.3 的 Baseline 1/2 命令，Baseline 3 每个实例横跨同一主机对的 A 机（`--node-rank 0`，提供 HTTP 端口）与 B 机（`--node-rank 1 --headless`），P 占 GPU `0,1,2,3`、D 占 GPU `4,5,6,7`，使用 V1 Runner 并关闭全部 UKV 特性（不固定 `VLLM_PORT`，避免同机多 worker 端口争用）：

```bash
# 公共环境变量差异（P 与 D 共享；trees/hg20 已原生合入 layout_graph.py 池修复 0d4dec89...）
export PYTHONPATH="/dockerdata/ukv3m/agentx_repro/trees/hg20:/dockerdata/ukv3m/agentx_repro/trees/hg20_ext"
export GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
export VLLM_HUMMING_MOE_GEMM_TYPE=indexed
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
export UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 VLLM_DISABLE_LAYOUT_GRAPH=0
unset VLLM_USE_V2_MODEL_RUNNER VLLM_PORT
# VLLM_NIXL_SIDE_CHANNEL_HOST 统一指向本实例 A 机 IP（INST_HOSTS[0]）

# 1) Prefill（A 机 node-rank 0 传 --port 8100；B 机 node-rank 1 传 --headless；GPU 0,1,2,3）
/dockerdata/ukv3m/venv_hk0118/bin/python -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  ... \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 0,1,2,3 \
  --distributed-executor-backend mp \
  --nnodes 2 --node-rank <0|1> --master-addr <PAIR_HOST_A_IP> --master-port <P_MASTER_PORT> \
  [--port 8100 | --headless] \
  --max-num-batched-tokens 8192 --max-num-seqs 128 --gpu-memory-utilization 0.90 --enforce-eager \
  --moe-backend humming --kv-transfer-config '<与 §3.2 相同>'

# 2) Decode（额外导出 PP 解码步调与 --watermark 0.05；A 机 --port 8200 / B 机 --headless；GPU 4,5,6,7）
export VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1
/dockerdata/ukv3m/venv_hk0118/bin/python -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  ... \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 4,5,6,7 \
  --distributed-executor-backend mp \
  --nnodes 2 --node-rank <0|1> --master-addr <PAIR_HOST_A_IP> --master-port <D_MASTER_PORT> \
  [--port 8200 | --headless] \
  --max-num-batched-tokens 2048 --max-num-seqs 256 --gpu-memory-utilization 0.90 --watermark 0.05 \
  --attention-config '{"backend":"FLASHMLA_SPARSE_DSV4"}' --moe-backend humming \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[3,6,12,24,36,48,72,96,120,144,168,192,240,288]}' \
  --kv-transfer-config '<与 §3.3 相同>'
```

#### 3.3.3 UKV `hg20`（`5P3D`：3 对 `PP2 × TP4` 共置 P+D + 1 对双 P Helper）展开命令明细

由 `scripts3m/launch_5p3d_hg20_nixlspec_8nic_wm05.sh` → `run_pairs.py` → `pair_up.sh` → `start_3m.sh` 展开；底层核心进程命令如下：

```bash
# 公共环境变量（P0..P4 与 D0..D2 共享）
export PYTHONPATH="/diag_smcut:/dockerdata/ukv3m/agentx_repro/trees/hg20:/dockerdata/ukv3m/agentx_repro/trees/hg20_ext"
export GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1
export VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048 VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
export VLLM_HUMMING_INPUT_QUANT_CONFIG=/humming/w4a8_input.json
export UNIFIED_KV=1 UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16 UNIFIED_KV_RESIDENT_PAGE_RATIO=0.4
export UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0 UNIFIED_KV_REQUIRE_HANDOFF=1
export UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_OOB_BG_POLL=1
export NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all

# 1) 共置 Prefill P0..P2（A 机 --port 8100 / B 机 --headless；GPU 0,1,2,3；启用 MPS 供同机拷贝子进程使用）
export UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 UNIFIED_KV_CTRL_CHANNEL=1
export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps/log
export UCX_NET_DEVICES="bond1,mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1"
/dockerdata/ukv3m/venv_hk0118/bin/python -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name dsv4-flash --trust-remote-code --reasoning-parser deepseek_v4 \
  --kv-cache-dtype fp8 --max-model-len 262144 --max-num-batched-tokens 8192 --enable-chunked-prefill \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 0,1,2,3 --distributed-executor-backend mp \
  --nnodes 2 --node-rank <0|1> --master-addr <PAIR_A_IP> --master-port 29610 [--port 8100 | --headless] \
  --gpu-memory-utilization 0.90 --max-num-seqs 128 --enforce-eager --enable-prefix-caching \
  --no-async-scheduling --moe-backend humming \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_producer"},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"save_on_finalize":true,"lookup_rpc_port":11}}]}}'

# 2) 共置 Decode D0..D2（A 机 --port 8200 / B 机 --headless；GPU 4,5,6,7；启动时自动移出 MPS）
export UNIFIED_KV_ROLE=consumer UNIFIED_KV_PAGE_PLACEMENT=worker
export UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_PREFIX_CACHE_RATIO=0
export VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1 VLLM_HUMMING_MOE_GEMM_TYPE=1
export UNIFIED_KV_D_HOST_SWAP=1 UNIFIED_KV_D_HOST_SWAP_BLOCKS=85504 UNIFIED_KV_D_HOST_SWAP_WATERMARK=512
export UNIFIED_KV_SHARDED_SPEC_SAMPLE=1 UNIFIED_KV_NIXL_BG_PULL_THREAD=1
export UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1 UNIFIED_KV_NIXL_BG_BUILD_DESCS=1 UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP=2
export UNIFIED_KV_REMOTE_TAIL_SINGLE_CACHE=1 UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1 UNIFIED_KV_DSV4_GRAPH_FRONT=1
/dockerdata/ukv3m/venv_hk0118/bin/python -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name dsv4-flash --trust-remote-code --reasoning-parser deepseek_v4 \
  --kv-cache-dtype fp8 --max-model-len 262144 --max-num-batched-tokens 2048 --enable-chunked-prefill \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 4,5,6,7 --distributed-executor-backend mp \
  --nnodes 2 --node-rank <0|1> --master-addr <PAIR_A_IP> --master-port 29710 [--port 8200 | --headless] \
  --gpu-memory-utilization 0.90 --max-num-seqs 256 --watermark 0.05 --no-enable-prefix-caching \
  --moe-backend humming \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[3,6,12,24,36,48,72,96,120,144,168,192,240,288],"max_cudagraph_capture_size":288}' \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'

# 3) 双 P Helper 对（P3 占 GPU 0-3 :8100、P4 占 GPU 4-7 :8101；UKV_PURE_STORE_P=1 UKV_HELPER_IMPORT_SRC=1，无 MPS）
#    通过 8-NIC NIXL + MooncakeStore 完成源端 C4A 置换并经 OOB ukv_import 直导 P0..P2；
#    头节点前端路由使用 scripts3m/ukv_pair_proxy_rs.py（--prefill-routing token_aware --helper-mode import）。
```

### 3.4 NIXL 两阶段路由代理与 AIPerf 压测命令（头节点运行）

> ```bash
> # 1. NIXL 两阶段拉取代理（先发 P 取 kv_transfer_params，返回后再发 D）
> "$MAIN_VLLM_PYTHON" scripts12n/mc_proxy.py --port 8192 \
>   --prefiller-hosts <P0_IP> <P1_IP> ... --prefiller-ports 8100 8101 ... \
>   --decoder-hosts <D0_IP> <D1_IP> ...   --decoder-ports 8200 8201 ... \
>   --prefiller-bootstrap-ports 8998 8999 ... \
>   --inject-thinking-high \
>   --prefill-routing session --decode-routing least_loaded \
>   --pd-protocol nixl \
>   --request-log "$CASE_DIR/requests.jsonl" \
>   --handoff-log "$CASE_DIR/handoff.jsonl"
>
> # 2. AIPerf 压测客户端（1800s 发送窗口 + 600s grace + burst 同步起跑）
> /dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python -m aiperf profile \
>   --scenario inferencex-agentx-mvp \
>   --url http://127.0.0.1:8192 --endpoint-type chat --model dsv4-flash \
>   --concurrency <PARALLEL> --benchmark-duration 1800.0 --benchmark-grace-period 600.0 \
>   --random-seed 42 --use-server-token-count --ui simple \
>   --tokenizer sgl-project/DeepSeek-V4-Flash-FP8 \
>   --request-timeout-seconds 10800 --max-context-length 262144 \
>   --num-dataset-entries <PARALLEL> \
>   --hf-weka-dataset "$DATASET_DIR" \
>   --unsafe-override --burst-phase-starts \
>   --artifact-dir "$CASE_DIR/perf_out/aiperf"
>
> # 2b. 1M 完整 AgentX 长上下文压测档改动（Baseline / HiSparse / UKV 共享）：
> #   - 服务端（P 与 D 均适用）：将 --max-model-len 262144 改为 --max-model-len 1048576
> #   - 客户端：将 --max-context-length 改为 1048576，--num-dataset-entries 固定为 393（与并发解耦），
> #             --hf-weka-dataset 指向完整 semianalysisai/cc-traces-weka-062126 (rev 23f152f6...)
> #   - [可选：高上下文容量极限专项压测，非标准 MVP 吞吐对标口径] 追加中后段切点比例以避开早段短请求：
> #       --trajectory-start-min-ratio 0.7 --trajectory-start-max-ratio 0.95
> ```

---

## 4. 统一统计与验收脚本（三窗口口径）

跑完后统一使用 `analyze_12n.py` 提取与 UKV 报告严格一致的三个时间窗口指标（且正常稳定基线须确认 `profiling_errors == 0`、`nixl_xfer_failures == 0`；Baseline 3 在 `P320` 高压长尾下可能触发 D 侧撞池崩溃，需同时记录 `[600, 1200)s` 满血稳态窗及故障时间戳）：

```bash
PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
AN=/dockerdata/ukv3m/agentx_repro/scripts12n/analyze_12n.py

# 1. 后半稳态窗口 [900, 1800)s（主对标窗口）
$PY $AN --skip-seconds 900 --output "$RUN_DIR/summary_skip900.json" "$RUN_DIR"/baseline*

# 2. 稳态发压窗口 [300, 1800)s
$PY $AN --skip-seconds 300 --output "$RUN_DIR/summary_skip300.json" "$RUN_DIR"/baseline*

# 3. 全发送窗口 [0, 1800)s（同时输出 AIPerf 0–2400s 全窗口吞吐）
$PY $AN --skip-seconds 0   --output "$RUN_DIR/summary_skip0.json"   "$RUN_DIR"/baseline*
```
