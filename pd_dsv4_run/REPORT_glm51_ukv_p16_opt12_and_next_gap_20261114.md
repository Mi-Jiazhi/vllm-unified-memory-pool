# GLM-5.1 Unified KV (`page=16` + `addressing=token`) 优化阶段性实验报告与下一阶段瓶颈拆解（2026-11-14）

本文档归档 [`PLAN_glm51_ukv_p16_decode_itl_optimization_20261113.md`](PLAN_glm51_ukv_p16_decode_itl_optimization_20261113.md) 中**方向 1**、**方向 2**及 **FlashMLA 单趟死锁修复**的全部代码改动、受控单节点/单对诊断数据以及 **32 卡 `2P2D` AgentX 全量压测结果**，并对**优化后吞吐、TTFT 与 ITL 仍显著落后于原生 Baseline 的深层根因**给出定量拆解，供下一个优化 Session 直接承接推进。

---

## 0. 一页核心结论

1. **方向 1 + 方向 2 + FlashMLA 单趟死锁修复已全部落地并通过 32 卡 `2P2D` 端到端压测（0 报错）**：
   - **方向 1**（NIXL Universal Block `Region 0/1` 描述符聚合 + 单所有者后台传输线程 `_NixlWarmPullThread`）将单句柄传输量放大 **`~6.4×`**（`10.05 → 61.1–68.4 MB`）、NIXL 句柄数压降 **`79.7%`**（`554.6K → 112.4K`）、有效传输带宽提升 **`~10.8×`**（`185 → 1,893–2,109 MB/s`）、累计传输时间下降 **`88.0%`**。
   - **方向 2**（`token_rows` 融合 `publish_and_map` + `FUSED_GROUPING=1` + `GRAPH_FRONT=1` + 32-Warp 自适应稀疏清零）将受控稳态 `cudaLaunchKernel` 次数从 `503.1` 降至 **`191.1 / step`（−62.0%）**，消除了 `AdmissionWorker` 侧流 3 个分组核，并将并发 Handoff 对解码步长的干扰（`8+24` 探针）从 **`+20.0%` 压至 `+1.5%`**。
   - **根除 `flashmla-sm90-v32-single-pass.patch` 死锁**：定位并修复 `Warpgroup 0` 在 0 块缩容计划项切换至 `extra` 项时未同步即覆盖 `plan.bar_q` 引发的 `b >= 40` 随机挂死，使 `UNIFIED_KV_MLA_SINGLE_PASS=1` 在 `bs=32` 与 32 卡全量压测下全程稳定通过。
2. **相比优化前 `UKV-16`（`hum3`），端到端性能全面显著跃升**：
   - **AIPerf 全程输出吞吐**：`315.18 → 418.89 tok/s`（**`+32.9%`**），完成请求 `859 → 1,136`（**`+32.3%`**），错误 `13 → 0`；
   - **固定稳态窗 `[300, 1800)s` / `[900, 2700)s` 输出吞吐**：`385.0 → 488.5 tok/s`（**`+26.9%`**） / `421.3 → 528.7 tok/s`（**`+25.5%`**）；
   - **同进度切片 `matched2`（`300..850`）**：`399 → 508 tok/s`（**`+27.3%`**），`req/s` `0.456 → 0.575`（**`+26.1%`**）；
   - **客户端 ITL p50 / p90 / p99**：`45.33 / 70.44 / 107.22 ms` → **`35.41 / 42.25 / 50.45 ms`**（p50 **`−21.9%`**，p99 **`−52.9%`**），单用户解码速度 `22.06 → 28.24 tok/s/u`（**`+28.0%`**）；
   - **客户端 TTFT p50 / p90**：`329.74 / 458.62 s` → **`249.67 / 311.40 s`**（**`−24.3%` / `−32.1%`**）。
3. **但与原生全量 Humming Baseline（`E2p2d_glm51_hum_b_p128`）相比，仍存在明显全链路差距**：
   - **稳态吞吐差 −32% ~ −36%**：`[300, 1800)s` `488.5` vs `759 tok/s`（**−35.6%**）；`matched2`（`300..850`）`508` vs `748 tok/s`（**−32.1%**）；
   - **TTFT 慢 +55.7%**：`249.67 s` vs `160.39 s`（**+89.3 s**）；
   - **ITL 慢 +40.1%**：`35.41 ms` vs `25.28 ms`（**+10.13 ms**）。
4. **下一阶段核心瓶颈定性（已由日志与 Trace 精确锁定）**：
   - **P 侧吞吐 / TTFT 瓶颈已不再是 P 容量不足，而是 `page=16` 导致的 Mooncake Store `210×` 小键 RPC 扇出爆炸 + `require_free_cache_hits` 禁止在途冻结块共享**：`opt12` 中 `P_run` 已反超 Baseline（`1.78` vs `1.44`）、`Run==0` 气泡降至 `15.2%`（低于 Baseline 的 `27.2%`），但两台 P 读取 `11.39 TiB` Store 数据发起了 **`1,931,180` 次 `load_get` RPC**（Baseline 读取 `16.59 TiB` 仅 **`9,194` 次 RPC**），每对 4 条加载线程在 `1500 s` 内累计阻塞 **`5,516–5,591 s`（92% 饱和）**，叠加无法本地共享只读冻结块导致的 `+17.3%` 额外重算（`computed/req = 5.89K` vs `5.02K`）。
   - **D 侧 ITL +10.1 ms 瓶颈来自 78 层分段图宿主同步与 `AllReduce` 路径退化**：受控 `bs=16` Trace 显示单个 39 层 PP 阶段 Span 为 **`35.86 ms` vs `24.62 ms`（`+11.24 ms/阶段`）**，其中 `FlashMLA` 注意力仅差 **`+0.36 ms`**，真正差距集中在 **`AllReduce` 退化（`+3.31 ms`，`multimem` vs `trtllm_mnnvl`）**、**分段图 `Host_bubble`（`+3.74 ms`）**以及 **UKV 检测/发布/回填内核串行耗时（`+4.42 ms`）**。

---

## 1. 本轮代码改动与验证清单

### 1.1 方向 1 & 方向 2 与死锁修复（分支 `/dockerdata/wt-ukv-glm51` `ukv-glm51-adapt`）

| 模块 | 修改文件 | 核心改动摘要 |
| :--- | :--- | :--- |
| **方向 1：NIXL Region 0/1 聚合** | `vllm/distributed/kv_transfer/kv_connector/v1/nixl/metadata.py`<br>`base_worker.py` | 新增 `NixlPackedBundleRegion`，在握手期为 Universal Block 的 `group:{ns}`（Region 0）和 `partial_csa`（Region 1）注册块级描述符表；引入 `self._nixl_lock` 可重入锁。 |
| **方向 1：后台传输线程** | `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`<br>`peer_fetch_negotiation.py` | 新增 `_NIXL_COALESCE_REGIONS=1`、`_NIXL_BG_PULL_THREAD=1`、`_BG_WARM_READ_CHUNK=2048`、`_WARM_MAX_INFLIGHT_HANDLES=8`；`_NixlWarmPullThread` 单线程独占执行 `make_prepped_xfer` / `transfer` / `check_xfer_state` / 句柄回收，主线程 `get_finished()` 仅非阻塞出队。 |
| **方向 2：`token_rows` 融合发布与 32-Warp 优化** | `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` | 新增 `ukv_publish_and_group_token_rows_kernel` 与 `ukv_emit_row_masks_untagged_multiwarp`，支持 `FUSED_GROUPING=1` 导出与双节点图参数重写（`ukv_fused_publish_node` / `ukv_fused_map_node`）；`num_requests <= 16` 时多 Warp 协同并按置位比特稀疏清零 `selected_counts`。 |
| **方向 2：Python 与图前端接通** | `vllm/v1/unified_kv/{fused_publish.py,peer_fetch.py,staging_provider.py,sparse_mla_split.py}` | 开启 `TOKEN_FUSED_PUBLISH=1`，为 `token_rows` 启用 `supports_fused_publish` 与多行 MTP `step_row_bound` 校验；`common_mtp_burst_glm51_hum_p16.env` 开启 `UNIFIED_KV_MLA_GRAPH_FRONT=1`。 |
| **FlashMLA 单趟死锁修复** | `cmake/external_projects/patches/flashmla-sm90-v32-single-pass.patch`<br>`tests/v1/unified_kv/test_flashmla_single_pass.py` | 在 `splitkv_mla.cuh` `Warpgroup 0` 发起下一项 `Q` 的 TMA 拷贝前插入 `NamedBarrier::arrive_and_wait(128, NamedBarriers::warpgroup0_sync)`，防止 0 块缩容计划项下 Warp 0 提前翻转 `plan.bar_q` 相位导致同组 Warp 1..3 永久卡死；重编 `_flashmla_C.abi3.so`（`md5=ccfd8955`）。 |

### 1.2 单元测试门禁结果（全部通过）

- `tests/kernels/test_unified_kv_fused_publish.py` + `tests/v1/unified_kv/test_staging.py`：**`203 passed`**
- `tests/v1/kv_connector/unit/test_nixl_unified_kv_batching.py`：**`37 passed`**
- `tests/v1/unified_kv/test_flashmla_single_pass.py`（含新增 `test_zero_block_planned_item_before_extra_item_graph_replay`）：**`21 passed`**
- CUDA Graph 压力回归：`b=40` / `b=42` 各 40,000 次连续回放（恒定与随机变长）**0 挂死**。

---

## 2. 全量实验数据汇总

### 2.1 32 卡 `2P2D` AgentX 端到端全表（`P128`，`PP2 × TP4`，`Humming FP8 + MTP k=2`）

| 指标维度 | 原生 Baseline (`E2p2d_glm51_hum_b_p128`) | `UKV-64` (`ukv_2p2d_glm51_hum2_p128`) | `UKV-16 BEFORE` (`ukv_2p2d_glm51_p16_hum3_p128`) | **`UKV-16 AFTER` (`ukv_2p2d_glm51_p16_opt12_p128`)** | `opt12 vs hum3` | **`opt12 vs Baseline`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **P / D 单实例 KV 容量 (tokens)** | `883,776` / `1,052,992` | `600,000` / `491,872` | `960,025` / `980,531` | **`960,025` / `980,531`** | 持平 | `+8.6%` / `−6.9%` |
| **AIPerf 全程输出 (`out_tok/s`)** | `619.77` | — | `315.18` | **`418.89`** | **`+32.9%`** | **`−32.4%`** |
| **AIPerf 完成请求 / 错误数** | `1,593` / `0` | — | `859` / `13` | **`1,136` / `0`** | **`+32.3%` / 清零** | `−28.7%` / `0` |
| **固定窗 `[300, 1800)s` 输出 (`tok/s`)** | **`759`** | `379` | `385.0` | **`488.5`** | **`+26.9%`** | **`−35.6%`** |
| **固定窗 `[900, 2700)s` 输出 (`tok/s`)** | **`767`** | `402` | `421.3` | **`528.7`** | **`+25.5%`** | **`−31.1%`** |
| **固定窗 `[300, 1800)s` 请求率 (`req/s`)** | **`0.858`** | `0.423` | `0.430` | **`0.586`** | **`+36.3%`** | **`−31.7%`** |
| **AIPerf 客户端 TTFT p50 / p90 (`s`)** | **`160.39` / `206.23`** | `348.3` / — | `329.74` / `458.62` | **`249.67` / `311.40`** | **`−24.3%` / `−32.1%`** | **`+55.7%` / `+51.0%`** |
| **AIPerf 客户端 ITL p50 / p90 / p99 (`ms`)** | **`25.28` / `35.41` / `49.27`** | `35.06` / — / — | `45.33` / `70.44` / `107.22` | **`35.41` / `42.25` / `50.45`** | **`−21.9%` / `−40.0%` / `−52.9%`** | **`+40.1%` / `+19.3%` / `+2.4%`** |
| **单用户解码 (`1000 / ITL p50`, `tok/s/u`)** | **`39.56`** | `28.53` | `22.06` | **`28.24`** | **`+28.0%`** | **`−28.6%`** |

### 2.2 同进度切片对照（`matched2.py`，消除快慢进度错位）

| 切片范围 | 系统 | 耗时 (`s`) | `req/s` | 切片输出 (`tok/s`) | 固有必算 (`intr/req`) | P 实算 (`comp/req`) | 实算/必算比 | 两台 P 合计实算 (`P rate`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SLICE=250..750` ($n=500$) | **Baseline** | `643` | `0.778` | **675** | `8.03K` | `6.45K` | `0.80` | **`5.02K tok/s`** |
| `SLICE=250..750` ($n=500$) | `UKV-64` | `1213` | `0.412` | `375` | `8.21K` | `6.77K` | `0.82` | `2.79K tok/s` |
| `SLICE=250..750` ($n=500$) | `UKV-16 BEFORE` | `1152` | `0.434` | `373` | `8.25K` | `6.47K` | `0.78` | `2.81K tok/s` |
| `SLICE=250..750` ($n=500$) | **`UKV-16 AFTER`** | **`935`** | **`0.535`** | **`465`** (`−31.1%` vs Base) | `8.54K` | `7.13K` | `0.84` | **`3.81K tok/s`** (`−24.1%` vs Base) |
| `SLICE=300..850` ($n=550$) | **Baseline** | `641` | `0.858` | **748** | `7.14K` | `5.25K` | `0.74` | **`4.50K tok/s`** |
| `SLICE=300..850` ($n=550$) | `UKV-64` | `1288` | `0.427` | `390` | `7.12K` | `5.69K` | `0.80` | `2.43K tok/s` |
| `SLICE=300..850` ($n=550$) | `UKV-16 BEFORE` | `1207` | `0.456` | `399` | `6.99K` | `5.56K` | `0.80` | `2.53K tok/s` |
| `SLICE=300..850` ($n=550$) | **`UKV-16 AFTER`** | **`956`** | **`0.575`** | **`508`** (`−32.1%` vs Base) | `7.07K` | `5.34K` | `0.75` | **`3.07K tok/s`** (`−31.8%` vs Base) |

### 2.3 P/D 内部引擎状态、Mooncake Store 与 NIXL 传输统计（`[300, 1800)s`）

| 内部维度 (`pair 0 / pair 1`) | **Baseline** | `UKV-64` (`hum2`) | `UKV-16 BEFORE` (`hum3`) | **`UKV-16 AFTER` (`opt12`)** |
| :--- | ---: | ---: | ---: | ---: |
| **P 平均在跑 (`P_run`) / 空转占比 (`Run==0`)** | `1.55 / 1.32` (`24.5% / 29.8%`) | `0.66 / 0.79` (`50.7% / 42.7%`) | `1.03 / 1.27` (`36.2% / 31.3%`) | **`2.03 / 1.53` (`11.7% / 18.6%`)** |
| **P 两台实算速率 (`decomp.py`, `tok/s`)** | **`4.31K`** (`2.24K + 2.06K`) | `2.73K` (`1.21K + 1.52K`) | `2.75K` (`1.27K + 1.48K`) | **`3.45K`** (`1.85K + 1.61K`) |
| **P 每请求实算 (`computed/req`)** | **`5.02K`** | `6.45K` | `6.39K` | `5.89K`（vs Base **`+17.3%`**） |
| **P Store `load_get` RPC 次数（单对）** | **`4,808 / 4,386`** | `182,990 / 193,896` | `694,643 / 798,570` | **`966,038 / 965,142`**（**`210×` Base**） |
| **P Store `load_get` 键数 / 加载量** | `4.80M / 4.35M` (`8.70 / 7.89 TiB`) | `93.2M / 98.7M` (`4.23 / 4.47 TiB`) | `355.2M / 408.3M` (`4.10 / 4.71 TiB`) | **`493.9M / 493.5M`** (`5.70 / 5.69 TiB`) |
| **P Store `load_get` 4 线程累计耗时** | `2,353 s / 1,572 s` | `1,103 s / 1,237 s` | `3,727 s / 4,522 s` | **`5,591 s / 5,516 s`**（**92% 线程饱和**） |
| **D 平均并发 (`D_run`) / 产出 (`tok/s`)** | `9.2 / 10.2` (`372.0 / 383.9`) | `6.5 / 6.1` (`197.2 / 186.3`) | `8.37 / 8.84` (`189.9 / 195.6`) | **`8.83 / 7.94` (`250.7 / 238.1`)** |
| **D MTP 接受长度 (`acc`)** | `2.47 / 2.53` | `2.50 / 2.44` | `2.51 / 2.48` | `2.50 / 2.48` |
| **D NIXL 句柄数（单对）** | — | `~148K` | `262,472 / 292,091` | **`58,824 / 53,544`**（**`−79.7%`**） |
| **D NIXL 单次大小 / 带宽** | — | `~502 MB/s` | `10.05 MB` / `181–188 MB/s` | **`61.1–68.4 MB` / `1,893–2,109 MB/s`** |
| **D `D_wait`（在途 Handoff 均深）** | — | — | `3.29 / 2.98` | **`0.90 / 0.77`**（**`−73.4%`**） |
| **D 实时 ITL 分桶 (`Dw=0` / `1` / `2..3` / `>=4`)** | — | `29.6–30.4` / `32–35` / `33` / `32 ms` | `28.9–31.8` (`17%`) / `36.7–38.0` / `43.2` / `67.2 ms` (`35%`) | **`29.4–31.1` (`54%`) / `33.8–34.3` (`24%`) / `37.7–39.6` (`18%`) / `58–87 ms` (`3.7%`)** |

### 2.4 受控纯解码与 `bs=16` `torch.profiler`（`PP0_TP0`，单相位 39 层）

| 指标 (`16K` 上下文，`MTP k=2`，`SINGLE_PASS=1`) | `UKV=OFF` (`bs16_ukv_off`) | `UKV-16 BEFORE` (`before_sp_fixed`) | **`UKV-16 AFTER` (`opt12_sp_fixed`)** |
| :--- | ---: | ---: | ---: |
| **受控 `bs=8` 有效 ITL p50** | `15.27 ms` (`523.4 tok/s`) | `27.40 ms` (`289.8 tok/s`) | **`27.66 ms`** (`289.0 tok/s`) |
| **受控 `bs=16` 有效 ITL p50** | `18.89 ms` (`851.0 tok/s`) | `31.88 ms` (`501.2 tok/s`) | **`31.88 ms`** (`499.6 tok/s`) |
| **受控 `bs=32` 有效 ITL p50** | `27.91 ms` (`1147.8 tok/s`) | `44.27 ms` (`725.1 tok/s`) | **`42.65 ms`** (`745.0 tok/s`, **`−3.7%`**) |
| **`8+24` Handoff 干扰（8 路 Clean → Handoff 步间隔）** | — | `74.16 → 89.00 ms` (**`+20.0%`**) | `73.47 → 74.54 ms` (**`+1.5%`**) |
| **`bs=16` `cudaLaunchKernel` / step** | `17.8` (`0.14 ms`) | `503.1` (`2.73 ms`) | **`191.1`** (**`1.12 ms`**, `−62%`) |
| **`bs=16` PP0 39 层 Span p50 (`GPU_busy` + `Bubble`)** | **`24.62 ms`** (`24.06 + 0.57`) | — | **`35.86 ms`** (`31.02 + 4.31`) |
| └─ `FlashMLA + Combine` | `3.59 ms` | — | **`3.95 ms`**（仅 `+0.36 ms`） |
| └─ `Indexer` + `Humming_MoE` + `DenseGEMM` | `2.09 + 12.59 + 8.25 ms` | — | `2.06 + 10.97 + 8.91 ms` |
| └─ **`AllReduce` (39 层)** | **`1.03 ms`** (`trtllm_mnnvl_allreduce`) | — | **`4.34 ms`** (`multimem_all_reduce_kernel`, **`+3.31 ms`**) |
| └─ **`UKV_Detect` + `PubMap` + `TokBuf`** | `0` | — | **`0.66 + 2.35 + 1.41 = 4.42 ms`** |

---

## 3. 为什么吞吐、TTFT 和 ITL 依然明显落后于 Baseline？

### 3.1 P 侧与全链路吞吐 / TTFT 差距拆解（`488.5` vs `759 tok/s`；TTFT `249.7` vs `160.4 s`）

对比 `opt12` 与 `Baseline` 的内部运行状态可以推翻“P 侧容量不够导致空转”的旧印象：**`opt12` 中 P 侧平均并发 `P_run` 已反超 Baseline（`1.78` vs `1.44`），`Run==0` 气泡比例甚至只有 Baseline 的一半（`15.2%` vs `27.2%`）**。但在 `P_run` 更高的情况下，两台 P 的实算速率仍慢 `20%–32%`（`3.45K` vs `4.31K tok/s`；`matched2` `3.07K–3.81K` vs `4.50K–5.02K`），根本原因叠加为三层：

1. **Mooncake Store `210×` 微键 RPC 扇出爆炸（最直接的主因）**：
   - `page=16` 下 39 个 Partial MLA 层各自独立注册存储键，每个 `64K` 请求需加载约 `~6,000` 个 `10.5 KB` 碎片键；两台 P 在 `1500 s` 窗口内共发起了 **`1,931,180` 次 `load_get` RPC**（近 10 亿个键），而 Baseline 读取更大总字节（`16.59 TiB` vs `11.39 TiB`）仅需 **`9,194` 次 RPC**（单键覆盖全 78 层）。
   - 尽管每组配备 `VLLM_MOONCAKE_LOAD_RECV_THREADS=4`，但近 200 万次 RPC 在 `1500 s` 窗内消耗了 **`5,591 s / 5,516 s` 的线程总等待时间（3.7/4 核持续饱和阻塞）**，造成请求大量积压在 `WAITING_FOR_REMOTE_KVS`（`wait_deferred = 5.8`）及 `Running` 加载等待中。
2. **守恒池 `require_free_cache_hits=True` 禁止在途冻结块本地共享**：
   - `opt12` 相比 Baseline 仍多算 **`+17.3%` 的预填充 token**（`computed/req = 5.89K` vs `5.02K`），因为共享前缀的子智能体请求无法复用同对上已被先行请求占用、正在导出或等待解码的只读完整块，只能排队或重复计算/经 Store 二次搬运。
3. **持久化 Peer-Fetch 的 SM 预留 + 分片调度开销**：
   - 持久化 Peer-Fetch 内核在 P 侧常驻 `3+1` 个 CTA（`SMCUT_RESERVE=4`，占 `4/78 = 5.1%` SM 算力），加上部分长请求被 Store 加载拖成小残块微批，进一步拉低有效 MFU。

### 3.2 D 侧 ITL 差距拆解（`35.41 ms` vs `25.28 ms`，差 `+10.13 ms`）

`bs=16` 受控 Trace 已经证明，**单层稀疏注意力本身几乎没有慢**（`FlashMLA + Combine` 合计 `3.95` vs `3.59 ms`，仅差 `+0.36 ms`）。`+10.13 ms` 的 ITL 差距来自**每阶段 39 层累加的 `+11.24 ms`**（双阶段合计 `+22.5 ms/step`，除以 MTP `~2.5` 约 **`+9 ms`**）叠加线上残余 Handoff 干扰（`~1–1.5 ms`）：

1. **`Host_bubble`（`+3.74 ms/阶段`，`4.31` vs `0.57 ms`）**：即便开启 `GRAPH_FRONT=1`，每层仍要退出静态全图，整步执行 `70.2` 次 `cudaGraphLaunch`、`36.4` 次 `cudaEventSynchronize`（CPU `14.88 ms`）、`96` 次 `cudaMemcpyAsync`（CPU `6.85 ms`：每层 `FUSED_GROUPING` D2H + `FusedPublish` 参数更新）以及 `cudaDeviceSynchronize`（CPU `8.32 ms`）。
2. **`AllReduce` 退化与 TP Rank 同步抖动（`+3.31 ms/阶段`，`4.34` vs `1.03 ms`）**：`UKV=OFF` 整图走 `flashinfer::trtllm_mnnvl_allreduce`（39 层仅 `1.03 ms`），而分段图走 `multimem_all_reduce_kernel`（`4.34 ms`），既受不同 TP Rank 上宿主发射气泡不同步引发的 `AllReduce` 相互空等放大，也受通信内核差异影响。
3. **UKV 辅助内核占用主计算流（`+4.42 ms/阶段`）**：`detect_mark`（`0.66 ms`）+ `ukv_publish_and_group_token_rows`（`1.84 ms`）+ `ukv_map`（`0.51 ms`）+ `tokbuf_fill`（`1.41 ms`）。
4. **线上残余 `D_wait > 0` 长尾（`~46%` 采样时刻仍有 1–3 个在途 Handoff）**：虽然 `D_wait == 0` 占比已升至 `51–57%`（ITL `29.4–31.1 ms`），但在 `D_wait = 1..3`（占 `42%`）时实时 ITL 仍升至 `33.8–39.6 ms`，原因在于主线程仍需构建每请求 ~2K 项的 Python 块列表、`get_finished` 触发激活状态切换以及部分请求跨卡网络/UCX 竞争。

---

## 4. 下一阶段优化路线图（建议优先顺序）

1. **【P0 — 直击 TTFT 与吞吐 `-32%` 差距】消除 Mooncake Store 百万级小键 RPC 扇出**：
   - **路线 1A（Store 侧 Universal Block 跨层聚合作单键）**：在 `MooncakeStore` 导出/加载侧，将同物理 Universal Block 内连续的 39 个 `10.5 KB` Partial MLA 切片打包成 **单条 `~409 KB` 聚合键**（并增大 `max_keys_per_batch` / `RECV_THREADS`），直接将 `load_get` RPC 从 `1.93M` 压降 **`39×`** 至 `~50K` 级，释放被阻塞的 `5,500+ s` 加载线程时间。
   - **路线 1B（架构对比备选：MLA 保持 `64`-tok 页 + Group 0 `4:1` 子槽位打包 + 仅 D 保留 `addressing=token`）**：若无需 `page=16` 即可拿回 P `~930K` 容量并直接将 Store 键数天然降 `4×`，可做快速 A/B 对比。
2. **【P0 — 消除 `+17.3%` 冗余重算与前缀排队】P 侧冻结块只读共享（`require_free_cache_hits` 放宽）**：
   - 允许已写完进入 Handoff 阶段的只读完整块被同对新请求本地共享命中（尾块写时复制），直接提升前缀复用率并压低 `computed/req`。
3. **【P1 — 直击 ITL `+10 ms` 差距】压缩 D 侧每阶段 `35.86 ms → ~26–28 ms`**：
   - **修复/对齐 `AllReduce` 路径（潜在 `-3.3 ms/阶段`）**：核查为何启用 UKV 后 D 侧从 `trtllm_mnnvl_allreduce`（`1.03 ms`）回退至 `multimem_all_reduce`（`4.34 ms`）以及多 Rank `Host_bubble` 导致的 `AllReduce` 放大。
   - **将 `tokbuf_fill` 异步移出主计算流 / 精简 `publish_and_group_token_rows`（潜在 `-1.5 ~ 2.0 ms/阶段`）**：避免每层 39 次在主计算流上串行执行 `1.41 ms` 的 `tokbuf_fill` 与重型 `selected` CSR 扫描。
   - **合并层间宿主同步（潜在 `-2.0 ~ 2.5 ms/阶段`）**：减少每层 `cudaEventSynchronize`（`36.4` 次/步）与 D2H/H2D `cudaMemcpyAsync`（`96` 次/步）对 `BreakableCUDAGraph` 发射流水线的打断。

---

## 5. 归档产物与复现索引

| 项目 | 路径 |
| :--- | :--- |
| **本次 `opt12` 32 卡全量压测产物** | `/dockerdata/ukv3m/agentx_repro/runs4p4d/ukv_2p2d_glm51_p16_opt12_p128/`（含 `pair_g0`、`pair_g1`、`perf_out/aiperf/`、`status.json`、`front_proxy.log`） |
| **优化前 `UKV-16` (`hum3`) 归档** | `/dockerdata/ppbubble_val/ctb/remote/runs/ukv_2p2d_glm51_p16_hum3_p128/` |
| **原生 Baseline (`Humming`) 归档** | `/dockerdata/ppbubble_val/ctb/native_ref/E2p2d_glm51_hum_b_p128/` |
| **`UKV-64` (`hum2`) 归档** | `/dockerdata/ppbubble_val/ctb/remote/runs/ukv_2p2d_glm51_hum2_p128/` |
| **受控 `bs=8/16/32` 与 Kineto 产物** | `/tmp/run_verify_opt12_sp/verify_opt12_sp.json`、`/tmp/ukv_prof_p16_opt12/`、`/dockerdata/ppbubble_val/ctb/decode_prof_20261113/bs16_ukv_off/` |
| **开发源码 Worktree** | `/dockerdata/wt-ukv-glm51`（分支 `ukv-glm51-adapt`）；补丁同步在主仓库 `cmake/external_projects/patches/flashmla-sm90-v32-single-pass.patch` |
| **4 台测试机部署树** | `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_opt12` + `kc1_glm_p16_opt12_ext`（`28.12.25.81`、`28.12.25.175`、`28.12.128.166`、`28.12.131.87`） |
