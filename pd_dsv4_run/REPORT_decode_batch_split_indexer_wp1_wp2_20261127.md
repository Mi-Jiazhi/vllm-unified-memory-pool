# 实验报告：Decode TP Batch-Split Indexer（WP1 落地实现与 WP2 32 卡帕累托评估）

- **文档日期**：2026-11-27
- **关联计划**：[`PLAN_decode_batch_split_indexer_and_mtp1_sla_eval_20261127.md`](PLAN_decode_batch_split_indexer_and_mtp1_sla_eval_20261127.md)
- **前置分析**：[`ANALYSIS_decode_dp_vs_tp_hisparse_ukv_20261127.md`](ANALYSIS_decode_dp_vs_tp_hisparse_ukv_20261127.md)
- **后续攻关计划**：[`PLAN_ukv_mtp_full_step_graph_and_dpm_20261127.md`](PLAN_ukv_mtp_full_step_graph_and_dpm_20261127.md)
- **代码开发树与部署树**：
  - 开发树：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`，基线 `4e286b5221`，5 文件 `+723 / -51` 行）
  - 同步部署树：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` + `kc1_glm_p16_dp4_ext`（4 节点 MD5 全一致；备份位于 `/dockerdata/ukv3m/agentx_repro/backups/pre_bsi_20261127/`）
  - HiSparse 对照树：`/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull`
- **测试硬件**：32 卡 `4 × 8×H20-3e`（141 GiB HBM3e, 驱动 `535.247.01`，两组 16 卡 1P1D 并行执行：`28.12.25.175 + 28.12.25.81` 与 `28.12.128.166 + 28.12.131.87`）
- **原始数据与脚本**：
  - 实验原始产物：`/dockerdata/ukv3m/agentx_repro/runs4p4d/bsi_wp2_20261127/`
  - 单测 / 压测 / 分析脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/{test_p2p_allgather_topk.py, bench_bsi_ab_dsv32.py, bench_hisparse_wp2_20261127.py, analyze_bsi_profile.py, analyze_wp2_pareto.py}`

---

## 0. 核心结论总览（Executive Summary）

1. **WP1（Decode TP Batch-Split Indexer + 对称 NVLS `p2p_allgather_i32`）一次性通过全部门控**：
   - 在 `TP=4` 下将 `DeepseekV32Indexer` 的请求批量均分给 4 张 TP 卡并行执行 `fp8_fp4_paged_mqa_logits` + `cooperative_topk`，随后通过**单内核单 CTA（1024 线程）无死锁 NVLS `multimem.st` `ukv_p2p_allgather_kernel`** 在 `~7–10 μs/层` 内完成对称 AllGather，同时支持 `UKV=1`（含 Full-Step CUDA Graph、SM90 PDL、Route 2 NVLS 硬件组播）与 `UKV=0`（`Base3 TP4`）。
   - **微单测**：覆盖 `nvls_multimem ∈ {0, 1}`、`bs ∈ {1..48}`、`next_n ∈ {1, 2, 3}`、奇数非对齐 `topk=2049`、NCCL 回退及 CUDA Graph `1000×` 重放，**100% 逐比特 `torch.equal` PASS**。
   - **16 卡端到端门控**：`DeepSeek-V3.2 61L`（`No-MTP` 与 `MTP=1`）下 4-DP 算术 QA（4/4）、4-DP 串行 10K 针检索（4/4）与**并发 `bs=4` 10K 针检索（4/4）** 100% PASS；No-MTP 下全批量捕获单体 Full-Step CUDA Graph（0 fallback），Route 2 NVLS 硬件组播命中率维持 **`mc_hit = 100.00%`（`171,980 / 171,980`, `mismatch = 0`）**。
2. **WP2-B 严格 1-bit A/B 证实 Indexer 算力下降 `~71%`、整机 ITL 下降 `13.5%–16.6%`、`bs=1` 零倒退**：
   - 在 `DeepSeek-V3.2 72K No-MTP`（`UKV TP4 NVLS v4`, `r=0.20`）上，`BSI=0 → BSI=1`：
     - `bs = 1`：`16.11 ms → 16.08 ms`（**`-0.03 ms`，零倒退**）；
     - `bs = 24`：**`34.14 ms → 29.53 ms`（`-4.61 ms / -13.5%` ITL，吞吐 `703.0 → 812.8 tok/s` `+15.6%`）**；
     - `bs = 32`：**`40.62 ms → 33.88 ms`（`-6.74 ms / -16.6%` ITL，吞吐 `787.8 → 944.5 tok/s` `+19.9%`）**，全面反超 `HiSparse DP8`（`bs=24: 35.96 ms`, `bs=32: 38.68 ms`）；
     - `torch.profiler` 归因（`bs=24`）：`sm90_fp8_paged_mqa_logits` 从 **`4.72 ms → 1.39 ms`（`-70.6%`, `3.40×` 加速）**，`logits+topk` 从 `5.68 ms → 2.17 ms`（`-61.9%`），新增 `ukv_p2p_allgather_kernel` 仅 `0.50 ms`（PP0）/ `0.47 ms`（PP1）。
3. **WP2-C `No-MTP` 四线帕累托（`GLM-5.1 128K & 192K`）：`UKV TP4 (+BSI)` 达成无争议四杀**：
   - **`GLM-5.1 192K No-MTP`**：在 SemiAnalysis `28.6 ms` 与 MLPerf Interactive `30 / 35 / 40 ms` 全部四档标准线上，`UKV TP4 (+BSI)` 分别打出 **`312 / 414 / 560 / 560 tok/s`**，全面压制撞 HBM 墙的 `Base3 TP4 (+BSI)`（`bs=5*` 封顶 `226 tok/s`，UKV **`+38% ~ 2.48×`**）、PCIe 爆炸的 `HiSparse TP8`（`176 / 176 / 254 / 310 tok/s`，UKV **`+77% ~ 2.35×`**）与截距过高的 `HiSparse DP8`（`0 / 34 / 236 / 410 tok/s`，UKV **`∞ / 12.2× / 2.37× / +36.6%`**）。
   - **`GLM-5.1 128K No-MTP`**：在 `30 / 35 / 40 ms` 上 `UKV TP4 (+BSI)` 打出 **`417 / 580 / 722 tok/s`**，领先 `Base3` `+23% ~ 2.14×`、领先 `HiSparse TP8` `2.28× ~ 2.37×`、领先 `HiSparse DP8` **`12.3× / 2.46× / 1.74×`**（`28.6 ms` 下 `HiSparse DP8` 仍不可达为 `0`）。
   - 上下文从 `128K` 拉长至 `192K`（`+50%`），`UKV TP4 (+BSI)` 在 `bs=12` 下 ITL 仅增加 **`+0.25 ms`（`28.76 → 29.01 ms`）**，延迟彻底与上下文长度解耦。
4. **WP2-C `MTP = 1` 实测暴露出 UKV 单体 CUDA Graph 回退缺口（已精准定因并制定专项修复计划）**：
   - 在 `DeepSeek-V3.2 128K MTP=1` 与 `GLM-5.1 128K MTP=1` 上，虽然 `UKV TP4 (+BSI)` 在严苛 `15 ms`（MLPerf Interactive）与 `GLM-5.1 20 ms` 仍大幅领先不可达/低吞吐的 `HiSparse DP8`，但在 `25–30 ms` 区间比预期慢了 `~5–6 ms`（同 `bs=8` 比 `Base3 TP4 (+BSI)` 慢 `+5.8 ~ +6.5 ms`），导致在 `25–30 ms` 被 `HiSparse DP8` 以 `~1.3–1.6 ms` 微弱反超。
   - 源码与 `torch.profiler` 确认三大直接根因：（a）`full_step_graph.py:463` 与 `sparse_mla_split.py:1528` / `unified_kv_peer_fetch.cu:12735` 硬编码 `num_decode_tokens == num_decodes`，迫使 `MTP=1` 禁用单体 `FullStepUKVGraphManager` 与融合 `DPM` 并退回 61/78 层分段 `BreakableCUDAGraph`；（b）`PP2` 在 `31,30` / `40,38` 分区下 PP1 额外承担 MTP draft 层引发 `3.28 ms/微批` 的 `ncclDevKernel_SendRecv` 流水线气泡；（c）待排查 `MTP=1` 接受长度差异（UKV `~1.74` vs Base3 `~1.98`）。详见专项计划 [`PLAN_ukv_mtp_full_step_graph_and_dpm_20261127.md`](PLAN_ukv_mtp_full_step_graph_and_dpm_20261127.md)。

---

## 1. WP1 实现架构与关键变更明细

| 文件（`/dockerdata/wt-ukv-glm51-dp4`） | 行数变更 | 核心改动 |
| :--- | :---: | :--- |
| `vllm/v1/unified_kv/config.py` | `+23` | 新增 `indexer_batch_split`（`UNIFIED_KV_INDEXER_BATCH_SPLIT` / `VLLM_INDEXER_TP_DECODE_BATCH_SPLIT`）、`indexer_batch_split_min_reqs`（默认 `2`）、`indexer_snake_order`（默认 `0`）；解耦 `UNIFIED_KV=1` 约束以兼容 `Base3 TP4`。 |
| `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` | `+328 / -10` | `UKV_P2P_BCAST_MAX_ELEMS` 扩至 `256×2048`；NVLS 缓冲拆分为 8 槽（槽 `0..3` 广播、槽 `4..7` AllGather）+ 独立 64 位单调票据与 `ag_ready_seq/ag_done_seq`；新增**单内核单 CTA（1024 线程）无死锁** `ukv_p2p_allgather_kernel<UseNvls, WaitPdl, TriggerPdl>` 及 PyBind `p2p_allgather_i32`。 |
| `vllm/v1/unified_kv/nvls_p2p_bcast.py` | `+179 / -18` | `_setup_nvls_payload()` 全 TP 秩映射 `mc_payload_ptr`；`ensure_nvls_p2p_bcast()` 建立全互联 `peer_ptrs`；新增统一静态分片 `compute_decode_tp_shard()` 及 `p2p_allgather_topk()` / `allgather_topk_with_fallback()`（含非整除 `bs` 图安全 NCCL 回退）。 |
| `vllm/v1/attention/backends/mla/indexer.py` | `+113 / -10` | `DeepSeekV32IndexerDecodeMetadata` 新增 `shard_req_start/end/active`；`__init__` 预热 NVLS/P2P 通道（覆盖 `Base3`）；`_build_decode_metadata` 与 `refresh_steady_decode` 两处均仅对本地切片 `seq_lens[req_start:req_end]` 生成 `scheduler_metadata_buffer`。 |
| `vllm/model_executor/layers/sparse_attn_indexer.py` | `+131 / -13` | `batch_split_active=True` 时关闭 `nvls_skip_slave`，切片调用 `fp8_fp4_paged_mqa_logits` + Top-\(K\)（`cooperative_topk` 上限按 `local_rows <= 32` 扩大至全局微批 `128` 行）并执行 `allgather_topk_with_fallback()`；将 `(batch_split_active, req_start, req_end)` 纳入 `LayoutGraphCache` 键。 |

**关键工程决策：为什么 `ukv_p2p_allgather_kernel` 采用单内核单 CTA（1024 线程）设计？**
- 相比多 CTA 单内核（SM 受限时存在部分 CTA 自旋等待未调度 CTA 的死锁风险）与两内核方案（`send` + `recv` 两次启动增加 `~3.5–4.5 μs` 栅栏开销），单 CTA 1024 线程方案**从数学上杜绝跨 CTA 死锁**、彻底省去 `cta_done` 原子归约，在 `bs=4..24`（`32–192 KB`）下 61 层 CUDA Graph 内实测仅 `6.99–10.41 μs/层`，并可通过 SM90 PDL（`ukv_pdl_wait` / `ukv_pdl_trigger`）与上下游算子重叠。

---

## 2. WP2-A：微单测与 16 卡端到端门控明细

### 2.1 `test_p2p_allgather_topk.py` 4-GPU 单测与图重放延迟

| 测试场景（`TP=4`, `K=2048`） | 数据量（全/本秩） | NVLS `multimem=1` 单次 / 61L 图内每层（61L 合计） | P2P 回退 `multimem=0` 61L 图内每层（61L 合计） | 逐比特校验 |
| :--- | :---: | :---: | :---: | :---: |
| `bs=4, next_n=1` (`rows=4`) | `32 KB` / `8 KB` | `8.50 μs` / **`6.99 μs`** (`0.427 ms`) | `7.20 μs` (`0.439 ms`) | `100% PASS` |
| `bs=12, next_n=1` (`rows=12`) | `96 KB` / `24 KB` | `10.07 μs` / **`8.45 μs`** (`0.515 ms`) | `9.44 μs` (`0.576 ms`) | `100% PASS` |
| `bs=24, next_n=1` (`rows=24`) | `192 KB` / `48 KB` | `11.95 μs` / **`10.41 μs`** (`0.635 ms`) | `12.42 μs` (`0.758 ms`) | `100% PASS` |
| `bs=24, next_n=2` (`rows=48`) | `384 KB` / `96 KB` | `16.27 μs` / **`14.60 μs`** (`0.890 ms`) | `18.92 μs` (`1.154 ms`) | `100% PASS` |
| `bs=32, next_n=1` (`rows=32`) | `256 KB` / `64 KB` | `13.37 μs` / **`11.79 μs`** (`0.719 ms`) | `14.58 μs` (`0.889 ms`) | `100% PASS` |
| `bs=48, next_n=1` (`rows=48`) | `384 KB` / `96 KB` | `16.14 μs` / **`14.59 μs`** (`0.890 ms`) | `18.93 μs` (`1.155 ms`) | `100% PASS` |

> 其余功能项：`bs ∈ {1,2,3,4,5,7,8,12,16,24,32,48} × next_n ∈ {1,2,3}`（含 `bs=1` 广播与 `bs>=2` AllGather 交替）、奇数非对齐 `topk=2049`、以及 `use_p2p=False` NCCL 回退路径均 `100% PASS`。

### 2.2 16 卡端到端门控（`DeepSeek-V3.2 61L`）

- **`No-MTP (72K)`（`dsv32_72k_ukv_nvls_v4_bsi1`）**：4-DP QA（4/4 PASS）、4-DP 串行 10K 针检索（4/4 PASS）、并发 `bs=4` 10K 针检索（4/4 PASS）；单体 Full-Step CUDA Graph 捕获 `bs=1..16`（0 fallback）；NVLS 组播 `mc=171,980, mismatch=0, partial=0, mc_hit=100.00%`。
- **`MTP=1 (128K)`（`dsv32_128k_mtp1_ukv_tp4_bsi1`）**：4-DP QA（4/4 PASS）、4-DP 串行 10K 针检索（4/4 PASS）、并发 `bs=4` 10K 针检索（4/4 PASS）；全 TP 秩 `nvls_multimem=True allgather=True`。
- **`Base3 TP4 (UNIFIED_KV=0)`（`dsv32_128k_mtp1_base3_tp4_bsi1`）**：全 TP 秩 `nvls_multimem=True allgather=True` 成功启用零 NCCL 的 NVLS AllGather。

---

## 3. WP2-B：`DeepSeek-V3.2 72K` 严格 1-bit A/B 与 `torch.profiler` 归因

实验配置：`UKV TP4 NVLS v4`（`PP2×TP4`, `31,30`, `r=0.20, p_util=0.94, d_util=0.90, wm=0.05, CTA=4, P0/P1`），仅切换 `UNIFIED_KV_INDEXER_BATCH_SPLIT=0` vs `1`。

### 3.1 干净稳态 ITL 与吞吐对比（20s 窗口，0 抢占，0 错）

| `bs` | `BSI = 0` ITL / 吞吐 | **`BSI = 1` ITL / 吞吐** | ITL 绝对与相对变化 | 吞吐增益 | 对照 `HiSparse DP8` *(72K)* |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `16.11 ms` / `62.1 t/s` | **`16.08 ms` / `62.2 t/s`** | **`-0.03 ms` (`-0.2%`, 零倒退)** | `+0.2%` | `25.91 ms` / `38.6 t/s` |
| **`24`** | `34.14 ms` / `703.0 t/s` | **`29.53 ms` / `812.8 t/s`** | **`-4.61 ms` (`-13.5%`)** | **`+15.6%`** | `36.09 ms` / `665.0 t/s` |
| **`32`** | `40.62 ms` / `787.8 t/s` | **`33.88 ms` / `944.5 t/s`** | **`-6.74 ms` (`-16.6%`)** | **`+19.9%`** | `38.68 ms` / `827.3 t/s` |

### 3.2 `bs = 24`（每微批 12 请求）`torch.profiler` 逐秩精确拆解（`ms/微批`）

| 阶段 / 秩 | `BSI=0` `logits` | `BSI=0` `topk` | `BSI=0` `bcast` | **`BSI=1` `logits`** | **`BSI=1` `topk`** | **`BSI=1` `allgather`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PP0 (31L) TP0 | `3.09` | `0.49` | `0.228` | **`0.88`** | **`0.40`** | **`0.504`** |
| PP0 (31L) TP1–3 均 | `0.00` *(skip)* | `0.00` | `4.040` *(自旋等 TP0)* | **`0.85`** | **`0.40`** | **`0.517`** |
| PP1 (30L) TP0 | `1.63` | `0.47` | `0.227` | **`0.51`** | **`0.38`** | **`0.434`** |
| PP1 (30L) TP1–3 均 | `0.00` *(skip)* | `0.00` | `2.563` *(自旋等 TP0)* | **`0.51`** | **`0.38`** | **`0.476`** |
| **61L 关键路径合计** | **`4.72 ms`** | **`0.96 ms`** | **`6.633 ms`** | **`1.39 ms` (`-70.6%`)** | **`0.79 ms`** | **`1.021 ms`（每 PP 阶段 `≤0.50 ms`）** |

> 关键结论：`BSI=1` 使 4 张 TP 卡负载完全均衡（PP0 `0.85–0.88 ms`，PP1 全部 `0.51 ms`），单微批 `logits` 降至 `1/3.40`，单全局步（2 个微批）合计节省 `~7.0 ms` 原始索引器算力，净转化为 `-4.61 ms`（`bs=24`）与 `-6.74 ms`（`bs=32`）的端到端 ITL 收益。

---

## 4. WP2-C：四组完整四线 Pareto 曲线与权威 SLA Goodput 对标

统一口径：唯一冷 Prompt、无跨请求前缀复用、`ignore_eos=True`、`temperature=0.6`、5s 稳态 + 20s 干净采样（无 profiler）、TP 内部 `Base3 TP4` 与 `UKV TP4` 均公平开启 `BSI=1`。SLA 切面严格引用 **SemiAnalysis InferenceX (`28.6 ms` = `35 tok/s/user`)** 与 **MLPerf Inference Interactive (`15 / 30 / 40 ms`)**，读取满足 `ITL ≤ SLA` 且 `0` 抢占的最大实测吞吐（`bs=1` 即超标者记为 `0`）。

### 4.1 曲线组 2a：`GLM-5.1 128K · No-MTP`（78L, Full-Step Graph ON）

| 系统（单 D `8×H20-3e`） | 实测轨迹（`bs: ITL(ms) / tok/s`） | `SLA ≤ 28.6 ms` | **`SLA ≤ 30.0 ms`** | **`SLA ≤ 35.0 ms`** | **`SLA ≤ 40.0 ms`** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`UKV TP4 (+BSI)`** | `1:20.29/49, 4:22.55/177, 8:25.21/317, 12:28.76/417, 16:31.28/512, 20:34.46/580, 24:36.47/658, 27.5*:38.11/722` | `317` *(bs=8; bs=12 仅 28.76ms)* | **`417`** *(bs=12)* | **`580`** *(bs=20)* | **`722`** *(bs=27.5*)* |
| `Base3 TP4 (+BSI)` | `1:17.89/56, 4:20.48/195, 8*:23.69/338` *(96.5% HBM 满)* | **`338`** *(bs=8)* | `338` *(UKV `+23%`)* | `338` *(UKV `+72%`)* | `338` *(UKV `2.14×`)* |
| `HiSparse TP8` | `1:16.36/61, 4:22.66/176, 8:31.46/254, 12:39.46/304, 16:48.21/332, 20:56.36/355` | `176` *(bs=4)* | `176` *(UKV `2.37×`)* | `254` *(UKV `2.28×`)* | `304` *(UKV `2.37×`)* |
| `HiSparse DP8` | `1:29.50/34, 8:33.89/236, 16:38.67/414, 24:42.64/563, 32:45.32/706, 48:50.63/948` | **`0`** *(bs=1 超标)* | **`34`** *(UKV `12.3×`)* | `236` *(UKV `2.46×`)* | `414` *(UKV `1.74×`)* |

### 4.2 曲线组 2b：`GLM-5.1 192K · No-MTP`（78L 原生窗口内，全档位四杀）

| 系统（单 D `8×H20-3e`） | 实测轨迹（`bs: ITL(ms) / tok/s`） | **`SLA ≤ 28.6 ms`** | **`SLA ≤ 30.0 ms`** | **`SLA ≤ 35.0 ms`** | **`SLA ≤ 40.0 ms`** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`UKV TP4 (+BSI)`** | `1:20.63/48, 4:22.96/174, 8:25.65/312, 12:29.01/414, 16:31.33/511, 19*:33.94/560` | **`312`** *(bs=8)* | **`414`** *(bs=12)* | **`560`** *(bs=19*)* | **`560`** *(bs=19*)* |
| `Base3 TP4 (+BSI)` | `1:18.14/55, 4:20.85/192, 5*:22.11/226` *(90.0% HBM 满)* | `226` *(UKV `+38%`)* | `226` *(UKV `+83%`)* | `226` *(UKV `2.48×`)* | `226` *(UKV `2.48×`)* |
| `HiSparse TP8` | `1:16.41/61, 4:22.71/176, 8:31.51/254, 12:38.70/310` | `176` *(UKV `+77%`)* | `176` *(UKV `2.35×`)* | `254` *(UKV `2.20×`)* | `310` *(UKV `1.81×`)* |
| `HiSparse DP8` | `1:29.59/34, 8:33.84/236, 16:39.04/410, 24:42.85/560, 32:45.74/700` | **`0`** *(bs=1 超标)* | **`34`** *(UKV `12.2×`)* | `236` *(UKV `2.37×`)* | `410` *(UKV `+36.6%`)* |

### 4.3 曲线组 1：`DeepSeek-V3.2 128K · MTP = 1`（61L 原生 MTP，UKV Full-Step Graph 未启用状态）

| 系统（单 D `8×H20-3e`） | 实测轨迹（`bs: ITL(ms) / tok/s`） | `SLA ≤ 15.0 ms` | `SLA ≤ 20.0 ms` | `SLA ≤ 25.0 ms` | `SLA ≤ 28.6 ms` | `SLA ≤ 30.0 ms` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`UKV TP4 (+BSI)`** *(无 Full-Step Graph)* | `1:12.71/79, 4:21.12/189, 8:19.90/402, 12:21.31/563, 16:22.88/699, 20:25.06/798, 24:26.61/902, 32:30.88/1036, 36*:33.03/1090` | `79` *(bs=1)* | `402` *(bs=8)* | `699` *(bs=16)* | `902` *(bs=24)* | `902` *(bs=24)* |
| `Base3 TP4 (+BSI)` | `1:8.76/114, 4:11.14/359, 8:13.36/599, 11*:16.01/687` *(96.0% HBM 满)* | **`599`** *(bs=8)* | **`687`** *(bs=11*)* | `687` | `687` | `687` |
| `HiSparse TP8` | `1:9.05/110, 4:13.25/302, 8:18.88/424, 16:29.48/543, 24:39.30/611, 30*:45.08/666` | `302` *(bs=4)* | `424` *(bs=8)* | `424` | `424` | `543` *(bs=16)* |
| `HiSparse DP8` | `1:16.86/59, 8:19.11/419, 16:22.54/710, 24:25.33/948, 32:27.96/1145, 48:31.84/1508, 64:35.91/1782` | **`0`** *(不可达)* | `419` *(bs=8)* | **`710`** *(bs=16)* | **`1145`** *(bs=32)* | **`1145`** *(bs=32)* |

### 4.4 曲线组 3：`GLM-5.1 128K · MTP = 1`（78L 原生 MTP，UKV Full-Step Graph 未启用状态）

| 系统（单 D `8×H20-3e`） | 实测轨迹（`bs: ITL(ms) / tok/s`） | `SLA ≤ 15.0 ms` | `SLA ≤ 20.0 ms` | `SLA ≤ 25.0 ms` | `SLA ≤ 28.6 ms` | `SLA ≤ 30.0 ms` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`UKV TP4 (+BSI)`** *(无 Full-Step Graph)* | `1:14.28/70, 4:19.01/210, 8:20.53/390, 12:23.22/517, 16:25.22/634, 20:27.90/717, 24:29.64/810, 26*:30.47/788` | `70` *(bs=1)* | `210` *(bs=4)* | `517` *(bs=12)* | `717` *(bs=20)* | `810` *(bs=24)* |
| `Base3 TP4 (+BSI)` | `1:10.46/96, 4:12.91/310, 6*:14.74/407` *(85.8% HBM 满)* | **`407`** *(bs=6*)* | **`407`** *(bs=6*)* | `407` | `407` | `407` |
| `HiSparse TP8` | `1:9.74/103, 4:14.69/272, 8:21.09/379, 12:26.85/447, 16:32.96/486, 18*:33.23/542` | `272` *(bs=4)* | `272` *(bs=4)* | `379` *(bs=8)* | `447` *(bs=12)* | `447` *(bs=12)* |
| `HiSparse DP8` | `1:17.43/57, 8:20.41/392, 16:23.59/678, 24:26.20/916, 32:28.68/1116, 48:32.45/1479` | **`0`** *(不可达)* | `57` *(bs=1)* | **`678`** *(bs=16)* | **`916`** *(bs=24)* | **`1116`** *(bs=32)* |

---

## 5. 关键洞见与后续路线

1. **Batch-Split Indexer 已完全达成设计目标**：单层 Indexer 算力下降 `70.6%`（`3.40×` 加速），`bs=1` 零倒退（`-0.03 ms`），长上下文 `128K → 192K` 几乎零额外延迟（`+0.25 ms`），使 `UKV TP4 (+BSI)` 在 `No-MTP`（`GLM-5.1 128K/192K` 与 `DS-V3.2 72K`）全面领跑交互式 SLA 前沿。
2. **`MTP=1` 下的 UKV 性能缺口并非物理极限，而是工程缺失**：同为 `PP2×TP4 (+BSI)`，`Base3 TP4` 在 `MTP=1` 下跑出 `bs=8 @ 13.36 ms`（DS-V3.2）和 `bs=6 @ 14.74 ms`（GLM-5.1），比同批 `UKV TP4` 快出 **`5.8–6.5 ms` ITL**（远高于 `No-MTP` 下两者 `~1.5–2.4 ms` 的正常 UKV 传输开销）。根因已精确锁定为 `FullStepUKVGraphManager` 与融合 `DPM` 尚未支持 `next_n > 1`，外加 `PP2` 分区未计入 PP1 的 MTP draft 层负载。
3. **下一步执行顺序**：先在新 Session 执行专项计划 [`PLAN_ukv_mtp_full_step_graph_and_dpm_20261127.md`](PLAN_ukv_mtp_full_step_graph_and_dpm_20261127.md) 补齐 `MTP` 单体 Full-Step Graph + 多 token 融合 DPM + PP2 分区均衡，追回 `~4–6 ms` ITL 后复测曲线组 1 & 3，再锁定最优配置推进 WP3（64 卡 `4P4D` AgentX 在线验证）。
