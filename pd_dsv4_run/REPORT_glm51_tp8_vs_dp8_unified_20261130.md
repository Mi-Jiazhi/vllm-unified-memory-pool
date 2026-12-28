# 统一 HiSparse 分支对比报告：GLM-5.1-FP8（78L, No-MTP）Decode TP8 vs DP8+EP8 vs TP+DCP+EP8

- **文档日期**：2026-11-30（**2026-12-02 更新**：同树同口径追加 **`DP2×TP4 + DCP4 + EP8`** 与 **`TP8 + DCP8 + EP8`** 两条纯 HBM DCP 曲线）
- **统一分支与环境**：全部 6 组实验均运行于同一 `hisparse_pp_pull_tp_idx` 代码树（基于 `trees/hisparse_pp_pull`，含 **Decode TP Batch-Split DSA Indexer + Hopper NVLS `multimem.st` P2P AllGather** 与 **NVLink Direct Symmetric-Memory DCP A2A / Q-Gather + CuteDSL Top-K Merge**）。
- **测试节点与统一口径**：
  - 原 4 组：`P = 28.12.128.166`, `D = 28.12.25.81`；新增 DCP 两组：`DP2×TP4+DCP4+EP8`（`P = 28.12.24.7`, `D = 28.12.27.109`）、`TP8+DCP8+EP8`（`P = 28.12.130.156`, `D = 28.12.26.167`），均为同构 8×H20-3e；
  - 模型：`zai-org/GLM-5.1-FP8`（78 层，block FP8，No-MTP，`humming 0.1.18`，`fp8_ds_mla`）；
  - 负载：`72,000` token 唯一冷 Prompt、`ignore_eos=True`、`temperature=0.6`、D 端 `--gpu-memory-utilization 0.93 --watermark 0.05`、每点稳定 `5 s` + 干净测窗 `20 s`；
  - 正确性门禁：全部 6 组均通过 `bs=1` 短 QA（`19×27=513`）+ **4 并发 10K Needle Recall**，全部测点 **`0` 抢占 / `0` 错误**。
- **对比图表**：`pd_dsv4_run/glm51_tp8_vs_dp8_unified_20261130.png`

![GLM-5.1-FP8 Unified HiSparse Tree: TP8 vs DP8+EP8 vs TP+DCP+EP8](/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/glm51_tp8_vs_dp8_unified_20261130.png)

---

## 1. 核心结论（Executive Summary）

1. **TP 切分 DSA Indexer 迁移收益显著（`HiSparse TP8` 满批 `bs=32` ITL `-6.10 ms / -9.0%`）**：
   - 在 `hisparse_pp_pull` 上启用 TP8 Batch-Split DSA Indexer + Hopper NVLS `multimem.st` 1-CTA AllGather（8 卡 `bs=32` 实测仅 `14.44 µs/layer`、`78L` 合计 `1.13 ms`）后，`HiSparse TP8` 在 `bs=32` 的 ITL 从 `67.85 ms` 降至 **`61.75 ms`**（`-9.0%`），吞吐从 `471.6` 升至 **`518.2 tok/s`**（`+9.9%`）；顶墙稳态点（`bs=35*`）从 `536.8 tok/s @ 65.20 ms` 升至 **`608.8 tok/s @ 57.49 ms`**（`+13.4%`）。
   - `Baseline TP8`（纯显存、含 TP-Split Indexer）在极低并发下打出全局最低延迟：**`bs=1: 13.68 ms`**、**`bs=8`（显存上限 `94.6%`）: `20.91 ms` / `382.7 tok/s`**。

2. **即便加上 TP 切分 DSA Indexer，TP8 与 DP8+EP8 在大容量/中高并发下依然存在本质鸿沟**：
   - **Baseline（纯显存无卸载）**：
     - **`TP8`** 受限于 MLA 单 KV 头在 8 卡全量复制（单卡仅 `620K` tokens），在 **`bs=8`** 即撞上显存墙，峰值吞吐止步于 **`382.7 tok/s @ 20.91 ms`**；
     - **`DP8+EP8`** 消除 KV 复制后，虽然非 MoE 权重全副本使单卡可用 KV 降至 `17.9 GiB`（约 `305K` tokens/卡），但 8 卡无冗余聚合容量放大 **`4×`**，满批直达 **`bs=32`**（`94.1%` KV），峰值吞吐 **`817.8 tok/s @ 39.13 ms`**（**`+113.7%`** 于 `Baseline TP8`）；且在 `bs=1..8` 区间，两者截距差距为 `13.68 → 25.92 ms`（`+12.24 ms`），斜率差距为 `0.971 vs 0.423 ms/req`。
   - **HiSparse（Host 内存卸载）**：
     - **`HiSparse TP8`（含 TP-Split Indexer）**：虽然 Indexer 计算已按 `1/8` 切分，但 **8 卡仍需经 PCIe 重复拉取同一批 `bs` 请求的冷页**（实测热命中率 `~85.3–86.1%`，即 ~14% 缺失全部 8× 重复经 PCIe H2D 拉取）且 MLA KV 访存仍 8× 重复，导致斜率仍高达 **`1.476 ms/req`**；在 **`bs=12`** 即被 `Baseline DP8+EP8` 反超（`33.51` vs `33.22 ms`），在 **`bs=16`** 即被 `HiSparse DP8+EP8` 反超（`39.31` vs `37.81 ms`），到 `bs=32` 落后 `HiSparse DP8+EP8` 达 **`+17.73 ms`（`61.75` vs `44.02 ms`）**。
     - **`HiSparse DP8+EP8`**：单卡仅服务 `bs/8` 请求，PCIe H2D 压力与 MLA 访存同步降为 **`1/8`**，拟合斜率仅 **`0.345 ms/req`**（仅为 `HiSparse TP8` 的 **`23.4%`**）；在 `bs=80`（`D_kv = 55.1%`，远未顶墙）即打出 **`1,397.4 tok/s @ 57.25 ms`**（是 `HiSparse TP8` `bs=32` 吞吐的 **`2.70×`**、且 ITL 反而低 `4.50 ms`）。

3. **新增两路纯 HBM DCP 曲线（`DP2×TP4+DCP4+EP8` & `TP8+DCP8+EP8`）实证结论：容量翻倍，但 Pareto 前沿被彻底夹击**：
   - **KV 容量确有大幅提升（因切分非 MoE 权重 + 零 KV 复制）**：在 `u=0.93` 下，`DP2×TP4+DCP4+EP8` 单卡可用 KV 升至 `30.81 GiB`（聚合 `4.31M tokens`，实测满批直达 **`bs=56`** / `94.9%`，为 `Base DP8` `bs=32` 的 `1.75×`）；`TP8+DCP8+EP8` 单卡可用 KV 升至 `36.73 GiB`（聚合 `5.13M tokens`，实测直达 **`bs=64`** / `90.9%`，为 `Base DP8` 的 `2.0×`）。
   - **但 78 层稀疏 MLA 下的 DCP 通信与同步税彻底侵蚀了低延迟与高吞吐两头**：即便启用了最先进的 **Direct Symmetric-Memory NVLink DCP A2A / Q-Gather + CuteDSL Top-K Merge**：
     - **`TP8 + DCP8 + EP8`**：空载截距从 `Baseline TP8` 的 `13.68 ms` 暴涨至 **`20.54 ms`**（**`+6.86 ms / +50.1%`**，几乎完全吞掉 TP8 低延迟优势），且斜率 `0.655 ms/req` 仍高于 `DP8+EP8`（`0.423`）与 `HiSparse DP8+EP8`（`0.345`）；在 `bs=16` 即被 `Base DP8+EP8` 反超（`35.35` vs `34.25 ms`），在 `bs=32` 落后于 `HiSparse DP8+EP8`（`46.21` vs `44.02 ms`），满批 `bs=64` 仅 `1,046.0 tok/s @ 61.19 ms`（对比 `HiSparse DP8+EP8` 同 `bs=64` 为 `1,204.4 tok/s @ 53.14 ms`，**慢 `8.05 ms`、吞吐低 `-13.2%`**）。
     - **`DP2×TP4 + DCP4 + EP8`**：截距高达 **`26.79 ms`**（甚至高于纯 `Base DP8+EP8` 的 `25.92 ms`），且斜率 `0.493 ms/req` 也高于 `Base DP8+EP8`（`0.423`）；在 `bs=1..32` 全程严格弱于 `Base DP8+EP8`（`bs=32`: `44.17` vs `39.13 ms`），在 `bs=36..56` 又被 `HiSparse DP8+EP8` 反超（`bs=48`: `49.53` vs `48.55 ms`；满批 `bs=56`: `1,038.2 tok/s @ 53.94 ms`，对比 `HiSparse DP8+EP8 @ bs=64` 的 `1,204.4 tok/s @ 53.14 ms` 低 **`-13.8%`**）。
   - **Pareto 结论**：两条 DCP 曲线虽然靠切分非 MoE 权重把纯 HBM 容量从 `bs=32` 扩至 `bs=56–64`，但在 **整个 `13 ms → 62 ms` 的 ITL-Throughput Pareto 前沿上几乎没有任何一段处于支配地位**——低延迟端（`≤21 ms`）远不如无 DCP 的 `TP8`，中延迟端（`28–39 ms`）全面落后于 `Base DP8+EP8`，高吞吐端（`>40 ms`）全面落后于 `HiSparse DP8+EP8`。

4. **Pareto 前沿分段统治规律**：
   - **`ITL ≤ 21 ms`（极低延迟区）**：`Baseline TP8 (TP-Split)` 独占前沿（`bs=1..8`, `13.68–20.91 ms`, 最高 `382.7 tok/s`）。
   - **`21 ms < ITL ≤ 28 ms`**：`HiSparse TP8 (TP-Split)` 填补 `Baseline TP8` 撞墙后到 `DP8` 底座延迟（`25.9 ms`）之间的窄带（`bs=4..8`, `21.72–27.48 ms`），`TP8+DCP8+EP8` 在 `24–29 ms` 略微贴近但未超过前沿。
   - **`28 ms < ITL ≤ 39 ms`**：**`Baseline DP8+EP8`** 全面统治前沿（`bs=8..32`, `30.31–39.13 ms`, 峰值 **`817.8 tok/s`**，无任何 Host 拉取与 DCP 通信开销）。
   - **`ITL > 40 ms`（高吞吐区）**：**`HiSparse DP8+EP8`** 独占全局前沿（`bs=24..80+`, `41.22–57.25 ms`, 最高 **`1,397.4 tok/s`**），显著领先 `DP2×TP4+DCP4+EP8`（峰值 `1,038.2 @ 53.94 ms`）与 `TP8+DCP8+EP8`（峰值 `1,046.0 @ 61.19 ms`）。

---

## 2. 完整实测数据表（GLM-5.1-FP8, 78L, 72K 冷 Prompt, 单 D 8 卡）

> 每格格式：`单 D 8 卡总吞吐 (tok/s) / 平均 ITL (ms) / D_kv%`。

| `bs` (`d_running`) | `1. Baseline TP8`<br>*(TP-Split Indexer)* | `2. Baseline DP8+EP8` | `3. HiSparse TP8`<br>*(TP-Split Indexer)* | `4. HiSparse DP8+EP8` | `5. DP2×TP4+DCP4+EP8`<br>*(纯 HBM, No-Offload)* | `6. TP8+DCP8+EP8`<br>*(纯 HBM, No-Offload)* |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`73.1` / `13.68` / `11.9%`** | `38.6` / `25.92` / `2.9%` | `63.1` / `15.85` / `2.7%` | `34.3` / `29.12` / `0.7%` | `37.3` / `26.79` / `1.7%` | `48.7` / `20.54` / `1.4%` |
| **2** | **`127.2` / `15.72` / `23.8%`** | — | — | — | — | — |
| **4** | **`229.7` / `17.41` / `47.5%`** | `140.2` / `28.54` / `11.8%` | `184.1` / `21.72` / `10.7%` | `127.1` / `31.47` / `2.8%` | `138.7` / `28.83` / `6.8%` | `165.5` / `24.16` / `5.7%` |
| **6** | **`315.5` / `19.02` / `71.0%`** | — | — | — | — | — |
| **8** | **`382.7` / `20.91` / `94.6%`** *(cap)* | `263.9` / `30.31` / `23.5%` | `291.1` / `27.48` / `21.4%` | `239.5` / `33.40` / `5.5%` | `260.7` / `30.69` / `13.6%` | `279.5` / `28.62` / `11.4%` |
| **12** | *(显存顶墙于 `bs=8`)* | `361.2` / `33.22` / `35.3%` | `358.1` / `33.51` / `32.0%` | `327.6` / `36.62` / `8.3%` | `350.8` / `34.21` / `20.3%` | **`377.3` / `31.81` / `17.1%`** |
| **16** | — | **`467.1` / `34.25` / `47.0%`** | `407.0` / `39.31` / `42.7%` | `423.2` / `37.81` / `11.0%` | `441.4` / `36.25` / `27.1%` | `452.6` / `35.35` / `22.8%` |
| **20** | — | **`549.1` / `36.42` / `58.8%`** | `436.8` / `45.78` / `53.3%` | `492.2` / `40.64` / `13.8%` | `512.7` / `39.01` / `33.9%` | `510.8` / `39.15` / `28.5%` |
| **24** | — | **`647.9` / `37.04` / `70.5%`** | `469.0` / `51.17` / `63.9%` | `582.2` / `41.22` / `16.5%` | `602.1` / `39.86` / `40.7%` | `586.6` / `40.92` / `34.2%` |
| **28** | — | **`722.5` / `38.75` / `82.3%`** | `492.6` / `56.84` / `74.5%` | `644.2` / `43.47` / `19.3%` | `639.5` / `43.79` / `47.4%` | `628.4` / `44.56` / `39.8%` |
| **32** | — | **`817.8` / `39.13` / `94.1%`** *(cap)* | `518.2` / `61.75` / `85.1%` | `726.9` / `44.02` / `22.0%` | `724.4` / `44.17` / `54.2%` | `692.5` / `46.21` / `45.5%` |
| **36** | — | *(显存顶墙于 `bs=32`)* | `608.8` / `57.49` / `93.5%`\* *(bs=35)* | — | `755.6` / `47.64` / `60.9%` | `764.7` / `47.08` / `51.2%` |
| **40** | — | — | *(显存顶墙于 `bs=35`)* | **`846.5` / `47.25` / `27.5%`** | `839.6` / `47.64` / `67.7%` | `749.7` / `53.35` / `56.8%` |
| **48** | — | — | — | **`988.6` / `48.55` / `33.0%`** | `969.1` / `49.53` / `81.3%` | `846.8` / `56.69` / `68.2%` |
| **56** | — | — | — | — | `1,038.2` / `53.94` / `94.9%` *(cap)* | `948.8` / `59.02` / `79.5%` |
| **64** | — | — | — | **`1,204.4` / `53.14` / `44.0%`** | *(显存顶墙于 `bs=56`)* | `1,046.0` / `61.19` / `90.9%` |
| **80** | — | — | — | **`1,397.4` / `57.25` / `55.1%`** | — | *(显存接近上限)* |

> *注*：`bs=35*`（`target_bs=36`, `d_running=35, d_waiting=1`）为 `HiSparse TP8` 触发 25 s 容量顶墙探测等待的稳态点，同口径严格对比应看 `bs=32`；`DP2×TP4+DCP4+EP8` 在 `target_bs=64` 时触发顶墙（`d_running=56, d_waiting=3, d_kv=95.5%`）。

---

## 3. 线性模型拟合（\(\text{ITL}(\text{bs}) \approx T_0 + \alpha \cdot \text{bs}\)）

| 配置（均为单 D 8 卡, 统一 `hisparse_pp_pull_tp_idx`） | 截距 \(T_0\) | 斜率 \(\alpha\) (`ms/req`) | 有效最大稳态 `bs` | 峰值吞吐 (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: |
| `1. Baseline TP8` *(TP-Split Indexer)* | **`13.27 ms`** | `0.971` | `8` | `382.7` (`@ 20.91 ms`) |
| `2. Baseline DP8+EP8` | `26.92 ms` | **`0.423`** | `32` | `817.8` (`@ 39.13 ms`) |
| `3. HiSparse TP8` *(TP-Split Indexer)* | `15.49 ms` | `1.476` | `32` (`35*`) | `518.2` (`608.8*`) |
| `4. HiSparse DP8+EP8` | `31.84 ms` | **`0.345`** | `80+` *(未顶墙)* | **`1,397.4`** (`@ 57.25 ms`) |
| **`5. DP2×TP4 + DCP4 + EP8` *(纯 HBM)*** | `27.85 ms` | `0.493` | `56` | `1,038.2` (`@ 53.94 ms`) |
| **`6. TP8 + DCP8 + EP8` *(纯 HBM)*** | `23.86 ms` | `0.655` | `64` | `1,046.0` (`@ 61.19 ms`) |
| *参考：旧 `HiSparse TP8` (无 TP-Split)* | `14.67 ms` | `1.674` | `32` (`35*`) | `471.6` (`536.8*`) |

---

## 4. 代码迁移清单与原始产物路径

### 4.1 从 `/dockerdata/wt-ukv-glm51-dp4` 迁移至统一 HiSparse 分支的改动
- 统一分支树：`/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull_tp_idx/`
- 独立编译的 SM90a NVLS/P2P AllGather 扩展（`torch 2.14.0+cu130`）：
  - `/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull_tp_idx_ext/tp_indexer_nvls_ag.cu`
  - `/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull_tp_idx_ext/tp_indexer_nvls_ag.so`
  - 8×H20-3e `torchrun` 独立单测（`bs=2..64` 含非均匀分片与 CUDA Graph 1000× 重放）全部 bitwise 精确通过；`bs=32` 纯 NVLS `multimem.st` AllGather 仅 `14.44 µs/layer`（78 层合计 `1.13 ms`）。
- Python 侧迁移文件：
  - `vllm/v1/attention/backends/mla/tp_decode_indexer_split.py`（新增：分片计算 + NVLS/P2P 通道初始化 + NCCL 自动回退）
  - `vllm/v1/attention/backends/mla/indexer.py`（`DeepSeekV32IndexerDecodeMetadata` 分片边界字段、`build()` / `update_draft_decode_metadata()` 仅计算本地分片 `get_paged_mqa_logits_metadata`、启动前预初始化 NVLS 通道）
  - `vllm/model_executor/layers/sparse_attn_indexer.py`（Decode 路径仅对 `[req_start:req_end)` 执行 `fp8_fp4_paged_mqa_logits` 与 `get_indexer_topk`，再对称 AllGather 回填全量 `topk_indices_buffer`，下游 HiSparse 与 FlashMLA 零侵入透明受益）

### 4.2 压测脚本与原始 JSON 产物
- 统一压测脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/bench_glm51_tp8_vs_dp8_unified.py`、`/dockerdata/ukv3m/agentx_repro/scripts3m/bench_glm51_dcp_arms.py`
- 原始结果目录：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_tp8_vs_dp8_unified_20261130/`
  - `baseline_tp8/summary.json`
  - `baseline_dp8_ep8/summary.json`
  - `hisparse_tp8/summary.json`
  - `hisparse_dp8_ep8/summary.json`
  - `dp2_tp4_dcp4_ep8/summary.json`
  - `tp8_dcp8_ep8/summary.json`
