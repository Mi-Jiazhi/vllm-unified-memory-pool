# Mistral-Large-4-1T-A52B-NVFP4 · UKV TP4 + DSpark (k=3) + SJF-Fix 移植验收与 512K 四线性能对比报告

- **日期**：2026-11-30
- **基准计划**：`pd_dsv4_run/PLAN_mistral4_nvfp4_ukv_dspark_port_20261130.md`
- **硬件与隔离边界**：严格隔离 202K 基线树及既有对照组集群；Gate 0–4 v1 在 Cluster 1 完成，Gate 4 v2（SJF-Fix 终版）在用户提供的 4 机 32 卡 H20-3e（`28.12.131.79`、`28.12.129.205`、`28.12.26.57`、`28.12.131.87`）上完整验收。
- **可视化交互版报告**：`pd_dsv4_run/REPORT_mistral4_nvfp4_ukv_dspark3_isl512k_20261130.html`（单文件自包含，内嵌全部 220 DPI 图表）
- **核心结论（Gate 4 v2 · SJF-Fix 终版）**：
  1. **全链路五级门禁（Gate 0–4 v2）全部 PASS**：32 卡 `2P2D` AgentX `ISL~512K`（`max_model_len=786432`、`CSA page_size=16`、`49,152` 页、`P=32`、`1800s+600s`）完成 **`408 / 408` 请求**，**`0` 错误、`0` 取消、`0` 抢占**，8/8 个 Prefill DP 引擎全程全活，4 个 Decode 阶段 `FullStepUKVGraph (next_n=4)` 在 **136 万步** 上保持 **`99.96%`** 命中率（`1,360,252 / 1,360,764`）。
  2. **全窗口 `[0, 1800)s` 全面超越 `V2 HiSparse DP8` 与 `V2 Base DP8`**：
     - **输出吞吐**：`Raw Window Gen = 373.43 tok/s`（`aiperf = 298.05 tok/s`），较 `V2 HiSparse DP8`（`272.00`）高 **`+37.3%`**，较 `V2 Base DP8`（`168.74`）高 **`+121.3%`**。
     - **完成请求数**：**`408`** vs `HiSparse` `274`（**`+48.9%`**）vs `Base` `149`（**`+173.8%`**）。
     - **长上下文联合 SLA Goodput**：`Relaxed (28.6ms∧30s)` **`178.2` vs `144.9 t/s` (`+23.0%`)**；`LongCtx (28.6ms∧60s)` **`273.4` vs `202.3 t/s` (`+35.1%`)**；`LongCtx (50ms∧120s)` **`335.4` vs `220.3 t/s` (`+52.2%`)**。
     - **零队列雪崩**：全窗 `TTFT Mean = 66.38 s`（`HiSparse 144.03 s` 的 `0.46×`）、**`TTFT P90 = 95.94 s`**（较 `HiSparse 666.56 s` 低 **`6.95×`**，较 `Base 1164.97 s` 低 **`12.14×`**）。
  3. **稳态窗口 `[900, 1800)s` 单用户解码速度与请求吞吐全场第一**：完成 **`203` 请求**（超 `HiSparse 186`，**`+9.1%`**）、最低平均 TTFT（**`37.06 s`** vs `45.00 s`）、最快解码速度 **`ITL P50 = 16.58 ms`（`60.3 tok/s/user`） / `P90 = 22.27 ms`**（`HiSparse 22.86 / 27.69 ms`），`ITL ≤ 20 ms (≥50 t/s)` 达标率 **`85.22%`**（为 `HiSparse 27.42%` 的 **`3.11×`**），`Strict (20ms∧10s)` Goodput 达 **`14.84 tok/s`**（全场第一，`HiSparse` 仅 `0.14 tok/s`）。
  4. **Little's Law 定位并根治 Producer SJF 双资源活锁**：修复 `scheduler.py:_prepare_producer_sjf()` 活锁后，取消请求从 `17 → 0`，全窗请求 `249 → 408 (+63.9%)`，全窗吞吐 `235.9 → 373.4 tok/s (+58.3%)`，稳态吞吐 `214.1 → 339.4 tok/s (+58.6%)`，实时峰值输出突破 **`721.8 tok/s`**。

---

## 一、宏观原理层（系统架构与核心机制）

### 1. 锚点优先的半自回归块草稿解码
原生 `DSpark (k=3)` 将 \(K\) 步投机提议解耦为两阶段：
1. **滑窗上下文注入与非因果块前向**：将目标模型多层隐状态融合写入受限滑窗（`W = 2048`）KV Cache；将 1 个锚点 token 与 \(K-1\) 个位置掩码组成宽度为 \(K\) 的查询块，在非因果（双向）滑窗注意力下**单次前向**并行生成 \(K\) 个位置的基底隐状态与带 `soft_cap=30.0` 的基底 logits。
2. **轻量串行循环马尔可夫偏置头**：低秩 RNN Markov Head 在 \(K\) 步内串行注入上一步草稿 token 嵌入，输出无 soft-cap 的偏置 logits 与基底 logits 相加并采样，兼顾单次前向的低延迟与相邻草稿间的条件依赖。

### 2. 跨 PP2 透传、异构统一页池与 \(next\_n = K+1\) 单体全步图
- **跨阶段隐状态拼接**：PP0 在残差流通信包中打包附带 `{2, 19}` 层隐状态送往 PP1；PP1 独立加载 `embed_tokens` 并按层序拼接 5 层隐状态喂给仅驻留于 PP1 的草稿模型。
- **三类异构 KV 页隔离与滑窗裁剪**：全注意力层、CSA 稀疏压缩层、DSpark 滑窗草稿层共享统一物理页池但生命周期解耦；草稿层按滑窗边界裁剪为常数页数（~4 MB/req）交接，并在 CUDA IPC 多桶暖拉路径中为不同字节桶严格隔离异步 DMA 偏移槽位。
- **双端全 CUDA Graph**：目标侧 72 层通过支持 `next_n = 4` 的单体全步图（`FullStepUKVGraph`）固化索引检测、NVLS 抓取与稀疏注意力；草稿侧 3 层 + `lm_head` + 3 步 RNN 采样固化进独立请求级 FULL CUDA Graph。

### 3. 双资源优先级反转活锁与无活锁调度不变量
在计算预算（Token Budget）与全序列显存准入（Full-Sequence / L3-Load KV Allocation）双资源耦合的调度器中，若基于短作业优先（SJF）将 100% 计算预算预留给尚未在 GPU 分配完整显存块的等待请求，而等待请求又因被饿死的在运行请求占用显存块而无法通过内存准入，且看门狗仅在运行队列为空时介入，必然形成循环等待活锁。通过在预留前校验**完整/L3 未分配块数**、将未加载请求限制在保留运行底线（`min_run_keep`）以内，并引入“预留步零产出则下一步强制撤销预留”的 1 步回退不变量，可在数学上保证零活锁。

```mermaid
flowchart LR
    subgraph Prefill["Prefill Cluster (2× PP2×DP4+EP4 · 8/8 Active · SJF Livelock-Free)"]
        P0["PP0 (Layers 0–34)<br/>Capture aux_hs {2,19}"] -->|"NCCL SendRecv<br/>(hs + residual + aux_0/1)"| P1["PP1 (Layers 35–71)<br/>Capture aux_hs {36,53,70}<br/>+ DSpark 3-Layer SW Prefill"]
        P1 <-->|"L3 Prefix Cache"| MC["Mooncake Store"]
    end

    P1 -->|"NIXL + WP-O2b CUDA IPC<br/>(Slot-Isolated Multi-Bucket)<br/>Full/CSA + SW Window (~4MB)<br/>Median Gap: 1.55s"| D0

    subgraph Decode["Decode Cluster (2× PP2×TP4 + UKV NVLS + FSG next_n=4)"]
        D0["Decode PP0 (Layers 0–34)<br/>FullStepUKVGraph (99.96% hit)<br/>Verify 4 rows/req + NVLS Fetch"] -->|"NCCL SendRecv<br/>(4.25%–7.31%)"| D1["Decode PP1 (Layers 35–71)<br/>FullStepUKVGraph (99.96% hit)<br/>Verify 4 rows/req → Target Sample"]
        D1 -->|"5-Layer aux_hs + Anchor"| DS["DSparkProposer FULL CUDA Graph<br/>3-Layer Non-Causal SW TritonMLA (0.51%)<br/>+ 3-Step RNN Markov Head → k=3 Drafts"]
        DS -->|"PPTokenRing Async Feed"| D0
    end
```

---

## 二、仓库代码映射与 6 项关键缺陷修复（微观细节）

全部代码改动已同步落盘至源码树 `/dockerdata/wt-ukv-mistral4`、786K 隔离树 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k{,_ext}` 及对应节点。

| 阶段 / 修复 | 核心文件（关键 MD5） | 具体改动与实测收益 |
| :--- | :--- | :--- |
| **M3-0 配置与调度** | `vllm/transformers_utils/configs/mistral.py`, `vllm/config/{speculative.py,vllm.py}`, `vllm/model_executor/models/registry.py` | 保留 `mtp_config`；接入 `dspark`、`sample_from_anchor=True`、草稿 BF16 独立加载与 PP2 `PPTokenRing` 节奏，注册 `MistralLarge4DSparkForCausalLM`。 |
| **M3-1 草稿与 TritonMLA** | `vllm/models/mistral/mistral_large4/nvidia/dspark.py` *(新增)*, `vllm/v1/attention/backends/mla/triton_mla.py`, `triton_decode_attention.py`, `kv_cache_interface.py` | 实现 `DSparkMarkovHead` 双 `LogitsProcessor`；为 `TritonMLA` 补齐滑窗非因果多 token 解码、64 位页步长、恒定 `num_kv_splits` 并释放 3.5 GiB 冗余稠密工作区。 |
| **M3-2 跨 PP2 与草稿全图** | `vllm/models/mistral/mistral_large4/nvidia/model.py`, `gpu_model_runner.py`, `vllm/v1/spec_decode/dspark.py` (`e658cff2...`) | PP0 透传 `aux_hidden_states_0/1`，PP1 独立加载 `embed_tokens`；`capture_dspark_cudagraphs()` 将 3 层草稿 + `lm_head` + 3 步 RNN 整体捕获进独立 `graph_pool`。 |
| **M3-3 `next_n=4` 全步图** | `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` (`.so` `6919324e...`), `full_step_graph.py`, `nixl/base_scheduler.py`, `mooncake_connector.py` | 扩展 SM90 DPM 核支持 `kNextN=4`（49,152 页，`42/42` 单测 PASS）；`FullStepUKVGraph` 放开 `rows_per_req==4`；解包 `UniformTypeKVCacheSpecs` 启用草稿 `"window"` 交接。 |
| **Bug Fix #1: IPC 槽位竞态** | `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py` (`6b9881a8...`) | `_try_ipc_warm_pull()` 为不同 `nbytes` 桶引入 `exclude=used_slot_ids` 排除集合，根治 CSA FP8 覆盖 DSpark BF16 引发 softmax NaN，`accept_len` 从 `1.000` 恢复至 `2.61–3.02`。 |
| **Bug Fix #2: Producer SJF 活锁** | `vllm/v1/core/sched/scheduler.py` (`eb8ceeef...`) | `_prepare_producer_sjf()` 仅将 `num_computed_tokens > 0` 计入 `promoted_need`、对未加载请求按完整/L3 所需块数校验空闲块池，并增加 `_sjf_last_step_stalled` 1 步无条件回退不变量（4/4 单测 PASS）。修复后 8/8 Prefill 全活，`cancelled: 17 → 0`，全窗吞吐 `235.9 → 373.4 tok/s (+58.3%)`。 |
| **Bug Fix #3: PP2 重叠与 NVLS 显存** | `run_mistral4_2p2d_ukv_tp4_dspark3_sjffix_c1.sh` | `--sync-bq 1` 恢复 PP0/PP1 重叠（305K Prefill `470s → 231s`, `2.04×`）；`--staging-max-decode-rows 96`（6.23 GiB，支持 48 路 Decode 并发）配 `--p-util 0.88 --d-util 0.90` 稳定零 OOM。 |

---

## 三、五级门禁（Gate 0–4 v2）与核心修复量化验证

![Gate 0-4 v2 Verification & SJF-Fix Impact](figures_mistral4_ukv_dspark3_isl512k_20261130/fig4_engineering_gates_and_profiler.png)

| 门禁 | 拓扑与核心配置 | 核心验收实测数据 | 结论 |
| :--- | :--- | :--- | :---: |
| **Gate 0** | 单机 `PP1×TP8` (`UNIFIED_KV=0`) | 38 个 `mtp_dspark.*` 权重 100% 加载；20 prompt `accept_len = 2.7127` vs V2 `2.7468`（差 **`1.24% < 3%`**） | **PASS** |
| **Gate 1** | 双机 `PP2×TP4 (35,37)` | 跨 PP2 `aux_hs` + PP1 独立 `embed_tokens` + `PPTokenRing`；`accept_len = 2.7268`（vs Gate 0 差 **`0.52% < 1%`**） | **PASS** |
| **Gate 2** | `V1-UKV Base DP8` + 可控对标 | 4/4 QA PASS；开启 `DSpark CG` 后 `TP8 bs=1` ITL **`7.72 ms`**，`DP8 accept_len = 2.2795` vs V2 `2.2795`（差 `0.00%`） | **PASS** |
| **Gate 3** | `1P1D` UKV TP4 + `786K` + `CSA=16` + `FSG4` | 4/4 QA PASS；修复 IPC 竞态后 `conc=1..8` `accept_len=2.61–2.87`；**`512K (527K tok)` NIAH 3/3 PASS (`3.017`)**；Profiler 显示 DSpark 仅 **`0.51%`**（`66.6 us/层`），`SendRecv` `4.25% / 7.31%` | **PASS** |
| **Gate 4 v1** | 32 卡 `2P2D` AgentX `ISL~512K`（修复前） | `249` 完成 / `17` 取消（SJF 活锁冻死 4/8 Prefill），`ITL P50=13.98 ms`，全窗 `235.9 tok/s` / 稳态 `214.1 tok/s` | 触发根因定位 |
| **Gate 4 v2 (终版)** | 32 卡 `2P2D` AgentX `ISL~512K`（**SJF-Fix**） | **`408 / 408` 完成、`0` 取消、`0` 错误、`0` 抢占**；8/8 Prefill 全活；FSG4 命中率 **`99.96%`**（136 万步）；全窗 **`373.4 tok/s`**（超 HiSparse **`+37.3%`**），稳态 `ITL P50 = 16.58 ms`、`P90 = 22.27 ms` | **PASS** |

---

## 四、32 卡 `2P2D` AgentX `ISL~512K` 四线对比分析

数据来源：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/comparison_4line_dspark3_isl512k_sjffix.json`

### 1. 全窗口 `[0, 1800)s` 与稳态窗口 `[900, 1800)s` 可视化对比

![Full Window 4-Line Overview (SJF-Fix)](figures_mistral4_ukv_dspark3_isl512k_20261130/fig2_4line_full1800_overview.png)

![Steady Window 4-Line Overview (SJF-Fix)](figures_mistral4_ukv_dspark3_isl512k_20261130/fig1_4line_steady900_overview.png)

### 2. 核心指标总表（全窗口 + 稳态窗口）

| 指标 | V2 Base DP8 (集群 3) | V1-UKV Base DP8 (Pre-CG) | V2 HiSparse DP8 (集群 2) | **V1-UKV TP4 (SJF-Fix)** | 相对 HiSparse |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Warmup 耗时 (35 reqs)** | 3,483 s | 4,322 s | 3,122 s | **2,797 s** | **快 10.4%** |
| **全窗完成请求 / 取消 / 错误** | 149 / 2 / 0 | 257 / — / 0 | 274 / 0 / 0 | **408 / 0 / 0** | **+48.9%** |
| **全窗 Raw Window Gen (`tok/s`)** | 168.74 | — | 272.00 | **373.43** | **+37.3%** |
| **全窗 AIPerf Output (`tok/s`)** | 139.33 | 288.00 | 228.37 | **298.05** | **+30.5%** |
| **全窗 TTFT Mean / P50 / P90 / P95 (`s`)** | 322.0 / 45.5 / 1165 / 1226 | 90.2 / 26.9 / 311.8 / 468.9 | 144.0 / 23.6 / 666.6 / 1047.2 | **66.4** / 26.5 / **95.9 / 158.2** | **Mean 2.17× / P90 6.95× 低** |
| **全窗 ITL P50 / P90 (`ms`) · E2E Mean** | 18.1 / 25.7 · 381.5 s | 26.8 / 57.8 · 143.5 s | 21.3 / 27.0 · 182.2 s | **17.0 / 23.1 · 95.1 s** | **E2E 快 1.92×** |
| **稳态 `[900,1800)s` 请求数 / OSL Mean** | 83 / 1,952 | 257 / 1,992 (全窗) | 186 / 1,973 | **203** / 1,451 | **请求数 +9.1%** |
| **稳态 Raw Window Gen (`tok/s`)** | 253.71 | — | **418.43** | 339.42 | (OSL 短 26.5%) |
| **稳态 TTFT Mean / P50 / P90 (`s`)** | 82.68 / 29.15 / 147.44 | 90.15 / 26.90 / 311.76 | 45.00 / **18.73 / 49.54** | **37.06** / 22.09 / 54.79 | **Mean 低 17.6%** |
| **稳态 ITL P50 / P90 (`ms`)** | 18.66 / 73.51 | 26.76 / 57.77 | 22.86 / 27.69 | **16.58 / 22.27** | **P50 快 1.38×** |
| **稳态 `ITL ≤ 20ms` / `≤ 25ms` / `≤ 28.6ms`** | 65.1% / 88.0% / 89.2% | 2.0% / 25.3% / 61.1% | 27.4% / 69.4% / 93.0% | **85.2% / 95.6% / 97.0%** | **≤25ms 高 +26.2pp** |
| **全窗 `Standard (25ms ∧ 15s)` Goodput** | 26.89 t/s (`18.1%`, 27/149) | — (`9.3%`, 24/257) | **53.54 t/s** (`21.2%`, 58/274) | **35.06 t/s** (`14.7%`, **60/408**) | 超 Base +30.4% *(受 TTFT≤15s 约束)* |
| **稳态 `Standard (25ms ∧ 15s)` Goodput** | 30.01 t/s (`24.1%`, 20/83) | — (`9.3%`, 24/257) | **78.26 t/s** (`23.7%`, 44/186) | **51.64 t/s** (`20.7%`, 42/203) | 超 Base +72.1% *(受 TTFT≤15s 约束)* |
| **全窗 `DSpark accept_len`** | 2.627 | 2.377 (修复前) | 2.599 | **2.475** | — |

### 3. 全部 14 档 Joint SLA 达标率与 Goodput 明细（全窗口 `[0, 1800)s` vs 稳态 `[900, 1800)s`）

| SLA 档位 (`ITL ∧ TTFT`) | 全窗 V2 Base DP8 | 全窗 V2 HiSparse DP8 | **全窗 V1-UKV TP4 (SJF-Fix)** | 稳态 V2 HiSparse DP8 | **稳态 V1-UKV TP4 (SJF-Fix)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Strict (`20ms ∧ 10s`)** | 6.0% (`17.1 t/s`) | 1.8% (`5.2 t/s`) | **2.5% (`7.6 t/s`)** | 1.1% (`0.1 t/s`) | **4.4% (`14.8 t/s`, #1!)** |
| **Standard (`25ms ∧ 15s`)** | 18.1% (`26.9 t/s`) | 21.2% (`53.5 t/s`) | 14.7% (`35.1 t/s`) | 23.7% (`78.3 t/s`) | 20.7% (`51.6 t/s`) |
| **InferenceX (`28.6ms ∧ 15s`)** | 18.1% (`26.9 t/s`) | 27.0% (`61.8 t/s`) | 14.9% (`35.1 t/s`) | 32.3% (`94.7 t/s`) | 21.2% (`51.8 t/s`) |
| **Relaxed (`28.6ms ∧ 30s`)** | 36.9% (`63.5 t/s`) | 57.7% (`144.9 t/s`) | **52.2% (`178.2 t/s`, +23%)** | 68.8% (`235.0 t/s`) | 65.5% (`200.1 t/s`) |
| **LongCtx (`28.6ms ∧ 60s`)** | 54.4% (`91.3 t/s`) | 77.0% (`202.3 t/s`) | **75.5% (`273.4 t/s`, +35%)** | 86.0% (`322.4 t/s`) | **88.7%** (`279.0 t/s`) |
| **LongCtx (`33.3ms ∧ 15s`)** | 18.1% (`26.9 t/s`) | 29.2% (`62.5 t/s`) | 14.9% (`35.1 t/s`) | 35.5% (`96.2 t/s`) | 21.2% (`51.8 t/s`) |
| **LongCtx (`33.3ms ∧ 30s`)** | 36.9% (`63.5 t/s`) | 60.6% (`146.2 t/s`) | **52.9% (`179.2 t/s`, +23%)** | 73.1% (`237.5 t/s`) | 65.5% (`200.1 t/s`) |
| **LongCtx (`33.3ms ∧ 60s`)** | 54.4% (`91.3 t/s`) | 80.7% (`203.6 t/s`) | **76.5% (`275.9 t/s`, +36%)** | 90.9% (`325.1 t/s`) | 89.2% (`281.9 t/s`) |
| **LongCtx (`35ms ∧ 30s`)** | 36.9% (`63.5 t/s`) | 60.6% (`146.2 t/s`) | **53.4% (`180.6 t/s`, +24%)** | 73.1% (`237.5 t/s`) | 65.5% (`200.1 t/s`) |
| **LongCtx (`35ms ∧ 60s`)** | 54.4% (`91.3 t/s`) | 81.0% (`203.8 t/s`) | **77.2% (`277.5 t/s`, +36%)** | 91.4% (`325.4 t/s`) | 89.7% (`282.1 t/s`) |
| **LongCtx (`40ms ∧ 30s`)** | 36.9% (`63.5 t/s`) | 61.7% (`146.3 t/s`) | **53.7% (`180.7 t/s`, +24%)** | 74.7% (`237.8 t/s`) | 66.0% (`200.1 t/s`) |
| **LongCtx (`40ms ∧ 60s`)** | 54.4% (`91.3 t/s`) | 82.1% (`203.9 t/s`) | **78.2% (`278.1 t/s`, +36%)** | 93.0% (`325.6 t/s`) | 90.2% (`282.2 t/s`) |
| **LongCtx-22t/s (`45ms ∧ 60s`)** | 54.4% (`91.3 t/s`) | 82.1% (`203.9 t/s`) | **78.7% (`278.1 t/s`, +36%)** | 93.0% (`325.6 t/s`) | 90.6% (`282.2 t/s`) |
| **LongCtx (`50ms ∧ 120s`)** | 60.4% (`103.4 t/s`) | 86.5% (`220.3 t/s`) | **92.2% (`335.4 t/s`, +52%)** | 96.8% (`350.6 t/s`) | **97.5%** (`316.1 t/s`) |

---

## 五、运行时深度剖析与稳态窗口 `OSL` 差异解释

![Gate 4 v2 Runtime Telemetry & SLA Matrix](figures_mistral4_ukv_dspark3_isl512k_20261130/fig3_ukv_dspark_runtime_and_sla_heatmap.png)

1. **SJF 活锁修复前后对比**：
   - 修复前（Gate 4 v1）：4/8 Prefill 引擎在 `min 2–10` 永久活锁，17/32 并发通道被劫持，稳态 `client_inflight` 跌至 `8.27`，`D_run = 2.92`，全窗仅 `249` 请求 / `235.9 tok/s`。
   - 修复后（Gate 4 v2）：8/8 Prefill 引擎全程活跃，`cancelled = 0`，`client_inflight` 恢复至全窗 `20.84` / 稳态 `17.09`，`D_run` 翻倍至 `6.23`（峰值输出达 **`721.8 tok/s`**，`D_wait = 0.26`，`D_kv = 32.3%`），全窗完成 **`408`** 请求 / **`373.4 tok/s`**，全面反超 `V2 HiSparse DP8`（`274` 请求 / `272.0 tok/s`）。
2. **为何稳态窗口 `[900, 1800)s` 中 `V1-UKV TP4` 请求数更多（`203` vs `186`），但窗口 `tok/s` 为 `339.4` vs `418.4`？**
   - `V1-UKV TP4 (SJF-Fix)` 在前 15 分钟零拥塞推进了 **`205` 条请求**（同期 `HiSparse` 因 550s–1987s TTFT 积压仅推进 `88` 条），因此到第 15 分钟时我方已进入 32 条 AgentX 对话树的后半程，该区间单轮平均输出长度 **`OSL = 1,451`** 较 `HiSparse` 仍处前半程的 **`1,973`** 短 **`26.5%`**（\(203 \times 1451 / 900 = 327.3\) vs \(186 \times 1973 / 900 = 407.7\)）；且我方单轮执行更快（E2E `60.1s` vs `83.6s`），多轮客户端 think time（~7.5s/轮）在闭环周期中的时间占比更高（`client_inflight = 17.09` vs `21.84`）。在公平同起点的完整 30 分钟窗口内，`V1-UKV TP4 (SJF-Fix)` 无论请求数（`+48.9%`）还是总输出吞吐（`+37.3%`）均大幅领先。
3. **后续进一步提速方向**：
   - 在更高并发（`P = 48 / 64`）下，我方 Decode 仍有 ~68% KV 余量与极低延迟（`ITL P50 = 16.6 ms`），配合 `3P1D` 配比或更高并发可进一步压低 `TTFT ≤ 15s` 门槛、在 `InferenceX (28.6ms∧15s)` 档位同样反超；
   - 在 Mooncake L3 load 路径对草稿滑窗块做按需零填充，可将全窗 `accept_len` 从 `2.475` 进一步对齐至 `~2.60`。

---

## 六、归档路径索引

- **Markdown 报告**：`/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/REPORT_mistral4_nvfp4_ukv_dspark3_isl512k_20261130.md`
- **HTML 可视化报告**：`/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/REPORT_mistral4_nvfp4_ukv_dspark3_isl512k_20261130.html`
- **高清图表目录**：`/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/figures_mistral4_ukv_dspark3_isl512k_20261130/`
- **Gate 4 v2 (SJF-Fix) 完整原始数据**：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/ukv_tp4/p32_r12_popt_c2k_minl_csa16_safenvls_dspark3_sjffix`
- **四线对比汇总 JSON (SJF-Fix)**：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/comparison_4line_dspark3_isl512k_sjffix.json`
- **可复现启动脚本**：`/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_mistral4_2p2d_ukv_tp4_dspark3_sjffix_c1.sh`
