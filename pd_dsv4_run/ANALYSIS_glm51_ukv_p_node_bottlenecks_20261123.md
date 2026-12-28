# GLM-5.1-FP8 UKV 架构 P 节点性能瓶颈与问题全景总结

- **创建日期**：2026-11-23
- **适用范围**：`GLM-5.1-FP8`（78 层全无压缩稀疏 MLA，No-MTP，`humming 0.1.18`），UKV 异构拓扑 `P = PP2×(DP4+EP4) → D = PP2×TP4`（64 卡 `4P4D`）
- **代码基线**：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`，提交 `6fd148f3b3` + `0d824e1132`）
- **关联数据归档**：
  - 72K / 16K 分 `bs` 冷 Prefill 专项基准：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_prefill_bs_ukv_vs_base3_20261123/`
  - 64 卡 `4P4D` AgentX `fullopt` 压测（`P128 / P192` 已完赛，`P256 / P320` 早期遥测）：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_ukv_dp4ep4_nomtp_fullopt_4038_p{128,192,256,320}_20261123/`
  - 前序 64 卡对比基线：[`REPORT_glm51_dp4_tier1_hg18_nomtp_gate1_and_p192_20261122.md`](REPORT_glm51_dp4_tier1_hg18_nomtp_gate1_and_p192_20261122.md)、[`REPORT_glm51_fixedbs_7arms_nomtp_20261121.md`](REPORT_glm51_fixedbs_7arms_nomtp_20261121.md)

---

## 1. 核心结论：为什么 Decode 已大幅领先，整机吞吐却被 P 节点锁死？

经过本轮 Decode 全链优化（`6fd148f3b3`：单核 DPM 死写裁剪 + 全层单图 + SM90 PDL + `post_moe` 旁路 `tokbuf_fill` + Q-absorb 并行），UKV 解码端相对 HiSparse 已经建立起绝对优势：
- **离线同批未满载对比（72K 上下文）**：`bs=24` 单 D 达 **`630.4 tok/s` / `38.07 ms`**（vs HiSparse `429.2 tok/s` / `55.91 ms`，吞吐 **`+46.9%`**、ITL **`-31.9%`**）；`bs=32` 达 **`719.8 tok/s` / `44.46 ms`**（vs HiSparse `470.0 tok/s` / `68.08 ms`，吞吐 **`+53.1%`**、ITL **`-34.7%`**）；且两者单 D 最大并发容量均为 `~35 条/D`，优势 100% 来自 NVLink TMA Peer-Fetch 相对 PCIe H2D 的带宽红利。
- **在线 64 卡 `4P4D` 稳态对比**：UKV `fullopt` 在 `P128 / P192` 上将客户端稳态 ITL 压至 **`39.89 / 48.34 ms`**，比 HiSparse `A8dp8`（`54.04 / 69.95 ms`）快 **`26.2% / 30.9%`**。

然而在闭环定并发压测（Little 定律：\(P = L_P + L_D + Z_{\text{client}}\)，吞吐 \(X \propto P / (\overline{\text{TTFT}} + \overline{T}_{\text{decode}} + \overline{Z})\)）中，**P 节点的效率损失完全吞噬了 Decode 省出的时间**：
- 在 `P192` 下，UKV 单轮 Decode 耗时比 HiSparse `A8dp8` 少 **`18.2 s`**（`37.8 s` vs `~56.0 s`），但平均 TTFT 反高出 **`+21.0 s`**（`40.63 s` vs `19.61 s`），导致 **`84.7` 个并发槽位（`51.8%`）滞留在 P 端**，下游 4 台 D 仅被喂到 **`20.7 条/D`（`D_kv = 70.8%`）**，整机吞吐被锁死在 `1,763.8 tok/s`（服务端）/ `1,680.7 tok/s`（客户端），仅与 HiSparse `A8dp8`（`1,775.7 / 1,668.6 tok/s`）持平（尽管 UKV 4D 瞬时峰值已摸到 **`2,082.8 tok/s`**）；
- 到更高并发 `P320` 时，P 端高水位拥堵（`P_kv_avg = 76%–85%`、`dp_sp = 0.54–0.64`）甚至将下游 4D 彻底饿死至 `D_run = 6–10`、`D_kv = 2%–15%`、输出跌至 `205–473 tok/s`。

**与设计红线的差距**：常驻 Peer-Fetch 内核的理论代价本应控制在 **`4%–5%`（每张 P 卡 `3–4 / 78` SM）**，但当前在线 `P192` Warmup 实测 UKV P 端仅跑出 **`4,678 tok/s/P`**，相对无常驻核的 HiSparse `A8dp8`（`6,238 tok/s/P`）落后 **`-25.0%`**。其中 **约一半（`-11% ~ -13%`）是完全可消除的工程自伤，另一半（`-12% ~ -14%`）来自拓扑、锁步与导出持驻开销**。

---

## 2. P 节点 6 大问题总账本

| 编号 | 问题类别 | 量化影响 | 本质归属 | 精确代码定位 | 治理优先级 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **P1** | **常驻 CTA 按 4 路 TP 扇出乘以 4 倍 + 4 个空转 Writeback CTA + cuBLAS `2×` SM 扣减** | 单卡实际锁死 **`16/78` SM (`20.5%`)**；cuBLAS 被砍 **`24/78` SM (`30.8%`)**；72K 冷 Prefill **`-10.5% ~ -12.5%`**；`P192` Warmup 慢 **`+133 s` (`-13.3%`)**、TTFT 增 **`+6.9 s`** | **纯工程自伤（可根治回 `3.8%–5.1%`）** | `unified_kv_mps_worker.py:478,719-727`<br>`unified_kv_peer_fetch.cu:12809`<br>`peer_fetch.py:590,867`<br>`run_4p4d_glm51_dp4.py:259,351`<br>`diag_smcut/sitecustomize.py:26,48,68` | **P0（最高）** |
| **P2** | **`PP2×(DP4+EP4)` 跨 4 DP 锁步同步木桶效应 + 外部缓存加载空步** | `P192` 稳态 `h2` 4 个 DP 出现 **`18%–30%` 采样窗零计算吞吐**；每 DP 均值 `wait=1.4–1.6, deferred=0.6–1.1`；叠加 `VLLM_PP_EXTRA_INFLIGHT_BATCHES=0` 压低流水深度 | 拓扑 + 调度耦合 | `vllm/v1/engine/core.py:247-259`<br>`run_4p4d_glm51_dp4.py:359,369` | **P1** |
| **P3** | **解码全周期冷页持驻导致 P 端显存水位高企、跨 DP 倾斜并在高并发下饿死 D 端** | `P192` 稳态 `P_kv = 66.1%`（vs `A8dp8` `20.0%`），`>=80%` 占 `22.6%`；`P256` 跨 DP 极差 `dp_sp` 飙至 `0.40–0.87`；`P320` 直接堵死 P 队列饿空 D（`D_run=6–10`） | UKV 架构固有约束 + 路由/导出放大 | `scripts3m/ukv_pair_proxy_rs.py`（两级软上限与路由）<br>`run_4p4d_glm51_dp4.py`（`--dp-kv-token-soft-cap`） | **P1** |
| **P4** | **MooncakeStore `save_on_finalize` 导出长尾 + `c4k` / `C4A_PERMUTE` 连接器开销** | `h2 dp0` 267 次导出均值 **`3.03 s`**（p50 `2.78 s`, p90 `4.78 s`, max `8.28 s`，均 `76.5K` tokens）；`72K E2E - P_only` 交接增量达 **`+4.0 ~ +9.9 s`**（vs `Base3` `< 0.5 s`） | 存储导出 & 交接管线 | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/`<br>`run_4p4d_glm51_dp4.py:331,355` | **P2** |
| **P5** | **`PP2×(DP4+EP4)` 相对单机 `DP8+EP8 (PP1)` 的结构性副本数减半与单请求延迟代差** | `72K bs=1` 单请求冷 Prefill **`31.4–42.6 s`**（vs `Base3 PP2×TP4` `16.8 s`）；`P128` 轻载无显存墙下 TTFT p50 仍为 **`15.77 s`**（vs `A8dp8` `4.60 s`） | 物理拓扑约束（同机 P/D 4+4 分卡） | 集群 4P+4D 同机物理布局 | 架构权衡（可由 P1/P2/P4 缓解或 `5P3D` 对冲） |
| **P6** | **DP 空闲 `_dummy_run` 伪 OOM（`3.5 GiB` 临时工作区误分配）** | 任一 DP 空闲触发 `_dummy_run` 时瞬时多占 `3.5 GiB` 显存，在 `p_util=0.94` + MPS 上下文下直接 OOM 崩溃（曾导致 `P128/P192` 首跑及 Prefill `16K bs=8` 全挂） | **已修复**（`0d824e1132`） | `vllm/model_executor/layers/attention/mla_attention.py:682-699` | 已闭环（需补单测防回归） |

---

## 3. 实测数据漏斗：P 端吞吐是如何从 `9,465` 跌到 `4,678 tok/s/P` 的？

### 3.1 离线 72K / 16K 唯一首块冷 Prefill 对照（8 卡 P，2026-11-23 实测）

| 对照臂（均为 8 卡 P） | P 端常驻 CTA / `SMCUT` / cuBLAS 目标 SM | 72K 冷 P-only `bs=1` (`wall / tok/s`) | 72K 冷 P-only `bs=4` (`wall / tok/s`) | 72K 冷 P-only `bs=8` (`wall / tok/s`) | 72K 冷 P-only `bs=16` (`wall / tok/s`) | 72K E2E `bs=4 / 16` 交接增量 (`Δwall`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Base3` (`PP2×TP4`, `c8k`)** | `0` / `0` / `78` | **`16.8 s` / `4,294`** | `63.2 s` / `4,558` | `124.5 s` / `4,627` | `247.7 s` / `4,652` | `-0.08 s` / `+0.49 s` |
| **UKV `DP4+EP4` (`CTA=1`, `c4k`)** | `8` / `4` / `70` | `31.4 s` / `2,292` | **`44.6 s` / `6,455`** (`+41.6%` vs Base3) | **`87.1 s` / `6,614`** (`+42.9%`) | **`171.8 s` / `6,704`** (`+44.1%`) | `+5.64 s` / *(OOM前)* |
| **UKV `DP4+EP4` (`CTA=2`, `c4k`)** | `12` / `8` / `62` | `33.5 s` / `2,150` | `47.2 s` / `6,102` (`-5.5%` vs CTA1) | `97.0 s` / `5,935` (`-10.3%`) | `182.4 s` / `6,315` (`-5.8%`) | `+3.99 s` / `+9.70 s` |
| **UKV `DP4+EP4` (`CTA=3`, `c4k`)** | **`16` / `12` / `54`** | `42.6 s` / `1,689` | **`49.8 s` / `5,780`** (`-10.5%` vs CTA1) | **`99.5 s` / `5,787`** (`-12.5%`) | **`191.5 s` / `6,017`** (`-10.3%`) | `+6.09 s` / `+9.90 s` |

> **关键观察**：
> 1. **在 `bs >= 4` 满 DP 负载下，UKV `DP4+EP4 (CTA=1)` 原本比 `Base3 PP2×TP4` 快 `+42%~+44%`（`6,704` vs `4,652 tok/s/P`）**，说明 `DP4+EP4` 本身的底层算力非常强；
> 2. **但从 `CTA=1` 升到 `CTA=3`，仅仅因为 SM 扣减就白白丢掉了 `-10.3% ~ -12.5%` 的纯 Prefill 算力**；
> 3. `bs=1` 单请求下，UKV（`31.4–42.6 s`）比 `Base3 PP2×TP4`（`16.8 s`）慢 `1.9×–2.5×`，这是单副本 `TP1` 计算 + `c4k` + `CTA` 扣减的直接体现；
> 4. `E2E - P_only` 交接增量在 UKV `bs=4 / 16` 上高达 **`+4.0 ~ +9.9 s`**（`Base3` 不足 `0.5 s`），反映出 `C4A` 导出、热页交接与代理/调度队列在突发批次下的额外延迟。

### 3.2 在线 64 卡 Warmup 冷预填充吞吐对比（同数据集 `seed=42`）

| 方案（8 卡 P 口径） | `P128` Warmup (`~3.17M tok/P`) | `P192` Warmup (`~4.68M tok/P`) | 相对 `A8dp8` 差距 (`P192`) |
| :--- | :---: | :---: | :---: |
| **裸跑无连接器 `P8` (`DP4+EP4, c8k, 32K`)** | — | *`9,465 tok/s/P`（离线极限参考）* | — |
| **HiSparse `A8dp8` (`DP8+EP8, PP1`)** | `546.2 s` / **`5,796 tok/s/P`** | `750.2 s` / **`6,238 tok/s/P`** | 基线 (`0.0%`) |
| **UKV `DP4+EP4` (`CTA=1, 11-22 r3`)** | `629.7 s` / `5,027 tok/s/P` | `867.8 s` / `5,393 tok/s/P` | **`-13.5%`** |
| **UKV `DP4+EP4` (`CTA=1, 11-22 Tier1`)** | — | `907.4 s` / `5,157 tok/s/P` | `-17.3%` |
| **UKV `DP4+EP4` (`CTA=3, 11-23 fullopt`)** | `680.5 s` / `4,652 tok/s/P` | `1,000.4 s` / **`4,678 tok/s/P`** | **`-25.0%`** |
| **HiSparse `A8p2` (`PP2×TP4`)** | `787.8 s` / `4,018 tok/s/P` | `1,132.7 s` / `4,132 tok/s/P` | `-33.8%` |

### 3.3 稳态 `[900, 1800)s` 闭环并发分配（Little 定律实证）

| 档位 / 方案 | `TTFT` 均 / p50 (`s`) | `Decode` 均 (`s`) | 闭环并发 `L_P + L_D + Z` | 4D `D_run` (`单D`) | `D_kv` / `P_kv` | 4D 稳态输出 (`tok/s`) | 客户端 ITL (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P128` HiSparse `A8dp8` | `7.13 / 4.60` | `~43.2` | `~13 + ~79 + ~36` | `83.3 (20.8)` | `61.7% / 5.0%` | `1,545.8` | `54.04` |
| `P128` **UKV `fullopt` (`CTA=3`)** | **`20.52 / 15.77`** | **`32.57`** | **`36.8 + 58.5 + 32.7`** | `61.5 (15.4)` | `53.0% / 40.6%` | **`1,572.6`** | **`39.89`** (`-26.2%`) |
| `P192` 旧 UKV (`11-22 CTA=1`) | `33.73 / 24.45` | `49.52` | `66.9 + 98.2 + 27.0` | `102.7 (25.7)` | `85.7% / 67.2%` | `1,642.4` | `63.86` |
| `P192` HiSparse `A8dp8` | `19.61 / 14.49` | `~56.0` | `~41 + ~118 + ~33` | `123.8 (31.0)` | `91.5% / 20.0%` | `1,775.7` | `69.95` |
| `P192` **UKV `fullopt` (`CTA=3`)** | **`40.63 / 26.33`** | **`37.82`** | **`84.7 + 78.9 + 28.4`** | **`82.7 (20.7)`** | **`70.8% / 66.1%`** | **`1,763.8`** (峰 `2,083`) | **`48.34`** (`-30.9%`) |

---

## 4. 六大问题微观代码级剖析

### 4.1 问题 P1（最严重工程自伤）：常驻 CTA `4×` 乘数膨胀 + 空转 Writeback 尾 CTA + cuBLAS `2×` 扣减

这是导致 P 端损失远超 `4%–5%` 红线的**第一元凶**，由三层叠加放大造成：

1. **每张 P 卡为 4 个下游 TP Consumer 各自拉起 1 套独立常驻核**：
   - 在 `vllm/distributed/kv_transfer/kv_connector/v1/nixl/unified_kv_mps_worker.py`（lines `719–727`, `478–520`）中，同一个 MPS 子进程虽已复用了 CUDA 上下文，但对 `slot = 0, 1, 2, 3`（对应同机 `decode_dev = 4, 5, 6, 7`）分别调用了 4 次 `ext.prefill_start_worker(...)`，在 4 条独立流上同时常驻 4 个持久 TMA 内核。
2. **每个常驻核都额外多占 1 个在多生产者模式下永不执行的 Writeback 尾 CTA**：
   - 在 `vllm/v1/unified_kv/peer_fetch.py:590` 中，`self._writeback_enabled = bool(config.conserve_pool)` 无条件为 `True`（尽管 `sparse_mla_split.py` 在 `is_multi_producer` 下已跳过全部 `plan_pipeline` 写回）；
   - 在 `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu:12809` 中：
     ```cpp
     const int grid_ctas = static_cast<int>(persistent_ctas) +
                           (conserve_pool && writeback_enabled ? 1 : 0);
     ```
   - 于是 `pair_h2/prefill_dp0_pp0.log` 实测单张 GPU 0 上同时常驻 `4 × (3 + 1) = 16` 个 CTA（**占 78 SM 的 `20.5%`**），其中 4 个 Writeback 尾 CTA 纯属死占 SM。
3. **外围 `SMCUT_RESERVE` + `SMCUT_CUBLAS_FACTOR=2` 二次腰斩 cuBLAS 算力**：
   - `scripts3m/run_4p4d_glm51_dp4.py` 设置 `p_reserved_sms = max(4, 4 * persistent_ctas) = 12`；
   - `diag_smcut/sitecustomize.py:26,48,68` 默认 `_CUBLAS_FACTOR = 2`（为 2-CTA Cluster 留倍增余量），实测日志输出：
     ```text
     [smcut] device=0 total_sms=78 reserve=12 cublaslt_carveout=24 deep_gemm_num_sms=66
     [smcut] cublasSetSmCountTarget(54) rc=0
     Humming MoE grids use 66 of 78 SMs (VLLM_HUMMING_MOE_RESERVED_SMS=12)
     ```
   - 最终导致 **DeepGEMM / Humming MoE 丢 `15.4%` SM，cuBLAS 丢 `30.8%` SM**。

### 4.2 问题 P2：跨 4 DP 锁步同步木桶效应与外部缓存加载空步

在 `P = PP2×(DP4+EP4)` 下，由于 `EP=4` 要求同一 PP 阶段的 4 张卡在每个 MoE 层执行全对全通信，所有 4 个 DP 副本必须严格步调一致：
- `run_4p4d_glm51_dp4.py` 在 P 端配置了 `VLLM_DP_PP_SYNC_BATCH_QUEUE=1`（`vllm/v1/engine/core.py:247-259`）且 `VLLM_PP_EXTRA_INFLIGHT_BATCHES=0`（批队列深度等于 `pp_size=2`）；
- 当 4 个 DP 中任意 1 个正在等待外部 MooncakeStore 异步拉取（`Deferred` 状态）或处于单条请求最后 1 个短尾分块（如 `500` tokens）时，其余 3 个 DP 若无新请求或处于不对齐状态就会走 `execute_dummy_batch()` 陪跑，形成木桶效应；
- 对 `fullopt P192` 的 `pair_h2/prefill_dp0..3_pp0.log` 稳态窗（`09:19–09:34`）抽样统计：
  - 4 个 DP 的平均 `prompt_tps` 仅 `749–1,260 tok/s`（外置缓存命中率 `83.3%–86.7%`，即约 85% token 从 MooncakeStore 加载、仅 ~15% 需计算）；
  - **`18%–30%` 的 10s 统计窗口出现 `Avg prompt throughput = 0.0 tokens/s`**，但同时每个 DP 上仍有 **`wait = 1.36–1.60` 条 + `deferred = 0.57–1.07` 条**积压请求，说明加载等待、锁步同步与下游交接之间仍存在明显气泡。

### 4.3 问题 P3：冷页持驻导致 P 端显存高水位、跨 DP 失衡与高并发饿死 D 端

- **持驻周期耦合**：HiSparse `A8dp8` 的 P 端算完交接后立即释放显存，因此在 `P192` 下 `P_kv` 仅 **`20.0%`**；而 UKV 的 P 端必须在整个解码生命周期内替 D 端托管 80% 冷页，导致 `P192` 下 `P_kv = 66.1%`（`>=80%` 占 `22.6%`）；
- **高并发失速**：在 `P256` 遥测中，单 Pair 内 4 个 DP 的 KV 极差 `dp_sp` 频繁飙升至 `0.40–0.87`（部分 DP 顶满而另一些仍空闲）；到 `P320` 时，大量长请求在 P 端占坑等待交接与导出，4 组 P 均值 `P_kv` 锁死在 `76%–85%`，反向阻塞新 Prefill 准入，把下游 4 台 D 彻底饿死在 `D_run = 6–10`（`D_kv = 2%–15%`）。

### 4.4 问题 P4：MooncakeStore 导出长尾与 `c4k` / `C4A_PERMUTE` 连接器开销

- 对 `fullopt P192` 的 `pair_h2/prefill_dp0_pp0.log` 全程 267 次 `Mooncake export done` 统计：
  - 平均导出长度 `76,480` tokens，耗时均值 **`3.033 s`**（p50 `2.782 s`，p90 **`4.784 s`**，max **`8.275 s`**）；
  - 虽然 `export_gate` 几乎零阻塞（`waited_s` 均值 `0.001 s`），但长达 `3–5 s` 的异步导出期间 P 端必须持续 pin 住这些 KV 块并占用 32 MiB bounce buffer 与 GPU/PCIe 拷贝引擎，叠加 `C4A_PERMUTE` 重排与 `p_chunk=4096`（相比 `Base3` `c8k` chunk 数翻倍），共同造成了：
    1. 冷预填充峰值从裸跑 `P8`（无连接器、`c8k`、`32K`）的 `9,465 tok/s/P` 降至全栈 `CTA=1` 的 `6,455–6,704 tok/s/P`（72K 冷 Prefill）和在线 Warmup `5,393 tok/s/P`；
    2. 72K `E2E - P_only` 在 `bs=4 / 16` 上多出 `+4.0 ~ +9.9 s` 的交接增量。

### 4.5 问题 P5：拓扑结构性代差（`PP2×(DP4+EP4)` vs `DP8+EP8 PP1`）

由于 UKV 要求 P/D 同机共享 NVLink，每台 8 卡节点切分为 `4P + 4D`，导致 8 卡 P 必须跨双机做 `PP2×(DP4+EP4)`：
- **DP 副本数减半（`4` vs `8`）**：单个 72K 请求的调度粒度更粗，排队放大效应更强；
- **单请求延迟更高**：无 PP 跨机且 8 副本全开的 `A8dp8` 在 `P128` 轻载无显存墙下 TTFT p50 仅 `4.60 s`，而 UKV 在 `P128`（`P_kv=40.6%` 无墙）下 TTFT p50 仍达 `15.77 s`；
- 这部分属于物理拓扑权衡，**不能单靠调参抹平，只能通过先彻底消除 P1–P4 并将常驻 SM 压回 `4%–5%` 来逼近其物理上限**。

### 4.6 问题 P6（已修复）：DP 空闲 `_dummy_run` 触发 `3.5 GiB` 伪 OOM

- **根因**：`vllm/model_executor/layers/attention/mla_attention.py:682-695` 在 `attn_metadata is None` 时无条件分配 `(chunked_prefill_workspace_size, num_heads, qk_nope + v)` 约 `3.50 GiB` 临时张量；该分配原本仅用于启动阶段显存探针（`is_profile=True`），但在线 `DP+EP` 下空闲 DP 副本的 `_dummy_run` 也会以 `attn_metadata=None, is_profile=False` 触发它，在 `p_util=0.94` + MPS 多槽位常驻内存（`~2.5 GiB`）下直接 OOM。
- **状态**：已由 commit `0d824e1132` 加上 `if get_forward_context().is_profile:` 修复，全 16 节点同步后 `P128 / P192` 跑满全程零 OOM；后续需补充单元测试守卫。

---

## 5. 分阶段治理路线图（目标：把 P 端 UKV 额外损耗严格守在 `4%–5%` 内）

### 阶段 A（立竿见影，零 CUDA 核重写，预计直接回血 `+10% ~ +12%` P 算力）
1. **关闭多生产者无用 Writeback 尾 CTA**：在 `peer_fetch.py:590`（或经 `UNIFIED_KV_PEER_FETCH_WRITEBACK=0`）对 `DP > 1` 多生产者场景置 `writeback_enabled = False`，立刻释放每张 P 卡 **4 个纯空转 CTA**。
2. **修正 `SMCUT` 过度扣减**：评估将 `SMCUT_CUBLAS_FACTOR` 从 `2` 降至 `1`（先在 16 卡验证无 2-CTA Cluster 死锁/长尾），并在聚合核落地前将 `UNIFIED_KV_PERSISTENT_CTAS` 与 `SMCUT_RESERVE` 做精准对齐（例如 `CTA=2` + 无 Writeback = `8` CTA，相比当前 `16` CTA 直接腰斩，D 端 `bs=24` ITL 仅多 `0.85 ms`）。
3. **补齐 UKV 侧 P 端 `torch.profiler`（`bs=4 @ 72K`）**：利用已修复 OOM 的 `0d824e1132` 树重跑 `bench_prefill_bs_ukv_vs_base3_c2.py`，抓取 UKV `prefill_dp0_pp0` 逐核 trace 与 `Base3` 逐层对账（确认 `FlashMLA / Indexer / Humming MoE / C4A / Export` 各项精确毫秒账本）。

### 阶段 B（架构根治：把 P 端常驻 SM 严格锁死在 `3–4 / 78 = 3.8%–5.1%`）
- **实现 Producer 端“单常驻内核多消费者聚合轮询”（Multi-Consumer Aggregated Persistent Kernel）**：
  - 将 `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` 中的常驻 TMA 拷贝核升级为单核接受 `num_consumers <= 4` 组 `(control[c], request[c], staging[c], slot_table[c])`；
  - 每张 P GPU 仅启动 **1 个 `gridDim = 3`（或 `4`）的常驻内核**，循环轮询 4 个同机 TP Consumer 的 `request_ready`（因为同机 4 个 TP Consumer 步调一致且共享同一张 P 卡的 HBM + NVLink 物理出口，3–4 个 CTA 已足以打满单卡出口带宽）；
  - 彻底将单张 P 卡常驻 CTA 从 **`16` 压回 `3–4`（`3.8%–5.1%` SM）**，`SMCUT_RESERVE` 永久锁定在 `3–4`，从根源上满足“P 端 Prefill 效率损失不超过 `4%–5%`”的架构红线。

### 阶段 C（在线调度与系统配比验证）
1. **治理 P 端 `18%–30%` 零计算空步与跨 DP 倾斜**：排查 `VLLM_DP_PP_SYNC_BATCH_QUEUE=1` 下 `Deferred` 加载请求阻塞同组其他 DP 的具体触发条件，并收紧代理侧按单 DP 实时 `P_kv + inflight_load` 路由，避免 `P256 / P320` 出现 `dp_sp > 0.5` 饿死下游 D；
2. **双轨终局验证**：
   - **轨道 1（公平 `4P4D` 对决）**：在阶段 B 把 P 端损耗压回 `≤ 5%` 后，用标准 `4P4D` 正面重测 `P128 / P192 / P256`，验证 UKV 在同等配比下是否能够同时实现 **ITL 低 `25%–30%` 且吞吐反超 HiSparse `A8dp8`**；
   - **轨道 2（发挥解码红利的 `5P3D` 验证）**：依托 UKV 单 D 吞吐高出 HiSparse `+36%–53%` 的物理优势，部署 `3 对同机 Pair + 2 台纯 P DP8+EP8 Helper（helper_mode=store）`，把瓶颈干净推至 D 端，展示同 64 卡预算下 UKV 的全局最高吞吐上限。
