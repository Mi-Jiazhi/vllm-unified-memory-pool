# Decode DP Attention vs. TP Attention 深度机理剖析、实测验证与论文叙事策略总结

- **文档日期**：2026-11-27
- **涵盖模型与硬件**：`DeepSeek-V3.2`（61L, 64 索引头, 原生 `MTP=1`, `max_len=163,840`）与 `GLM-5.1-FP8`（78L, 32 索引头, `max_len=202,752`），`8×H20-3e`（141 GiB HBM3e, `4.8 TB/s`, `296 TFLOPS` FP8, 拐点 `61.7 FLOP/Byte`）
- **关联报告**：
  - [`REPORT_dp_decode_curve_round1_20261126.md`](REPORT_dp_decode_curve_round1_20261126.md)（首轮 Decode DP vs. TP 固定 `bs` 曲线）
  - [`REPORT_glm51_ukv_nvls_v3_p0p1_full_sweep_p64_to_p384_20261124.md`](REPORT_glm51_ukv_nvls_v3_p0p1_full_sweep_p64_to_p384_20261124.md)（64 卡 `4P4D` AgentX `P64–P384` 三线全景对标）
  - [`REPORT_dsv32_fixedbs_ukv_base3_hisparse_curve_20261124.md`](REPORT_dsv32_fixedbs_ukv_base3_hisparse_curve_20261124.md) / [`REPORT_glm51_fixedbs_ukv_base3_hisparse_curve_20261125.md`](REPORT_glm51_fixedbs_ukv_base3_hisparse_curve_20261125.md)

---

## 0. 核心结论总览（Executive Summary）

1. **大 `bs` 下 `HiSparse DP8` 延迟反超 `UKV TP4` 是必然的物理交叉律（非测量误差）**：
   - 将单步 ITL 写为 `ITL(bs) ≈ T_0 + α · bs`。TP 赢在零负载截距 `T_0`（线性层权重 `1/TP` + 轻量 `AllReduce`，约 `13–17 ms` vs DP8 的 `26–29 ms`）；但在长上下文（72K）+ 稀疏注意力（DSA）+ MLA + MoE 架构下，`DP8+EP8` 把不可 TP 切分的 **DSA 索引器算力**、**MLA 单头 KV 访存**、**PCIe 冷页卸载** 全部除以 `8`，并享有 `PP1×EP8` 全卡 MoE 带宽，斜率 `α` 压至 `0.27–0.32 ms/req`（仅为 `UKV TP4` `0.78 ms/req` 的约 `1/3`），导致两条直线在 `bs* ≈ 24`（DSV3.2）/ `~30`（GLM-5.1）必然交叉。
2. **实测证实 `DP8` 下 HiSparse 的 KV Offloading IO 已退居次要地位**：
   - 重跑 `DeepSeek-V3.2 HiSparse DP8` 全档位 `torch.profiler`（`with_stack=False`, `bs = 1..80`）：即便在 `bs = 80`（`1,529 tok/s @ 52.3 ms`），61 层 HiSparse 卸载总开销仅 **`2.97 ms/step`**（关键路径暴露 **`2.89 ms`，仅占 `5.5%`**），其中真正的 PCIe H2D 搬运 `hisparse_gather_compact` 仅 **`1.56 ms`**（`2.9%`），跨 DP0~DP7 木桶极差仅 `+0.24 ms`。
3. **64 卡 `4P4D` AgentX `P320` 实测证实 `HiSparse + D-DP8EP8` 形成强互补**：
   - 在 `GLM-5.1-FP8` 真实 64 卡在线 `P320` 压测中，仅将 D 端从 `TP8` 改为 `DP8+EP8`（实验 1），4D 稳态输出从 `1,799.3 tok/s` 暴涨至 **`3,636.5 tok/s`（`+102.1%`，10s 峰值 `4,296 tok/s`）**，ITL 降至 `52.34 ms`，TTFT p50 骤降至 `13.1 s`，全面领先原报告 `UKV NVLS v3 + P0/P1`（`2,469.4 tok/s @ 64.35 ms`）；
   - 关闭 HiSparse 的对照实验 2（同为 `D-DP8EP8` 纯 HBM）虽然在同并发分桶下 ITL 快了 `~3.2–3.7 ms`（证明 HiSparse 在线纯 IO 代价仅 `~7%–9%`），但因每张 D 卡仅剩 `18.96 GiB`（`1.54×` 最大上下文）在变长 AgentX 请求流下遭遇**多孤立小池装箱碎片墙**（平均 `D_kv = 75.1%` 时最忙 DP 秩已达 `94.8%`，`D_wait = 81.6`），4D 稳态吞吐反跌 `-38.2%` 至 **`2,249.1 tok/s`**。
4. **修复 TP 的 Indexer 冗余（Batch-Split Indexer）+ 选准“标准低延迟 SLA × 原生长上下文 × MTP 档位”是 UKV 不可替代的论文主战场**：
   - 切忌以“300K–400K 下 TP 更好”为由强行禁止基线使用 DP（审稿必被质疑为弱基线/场景偷换）；
   - 正确叙事是**大方将 `HiSparse DP8` 放入完整 Pareto 前沿图**，引用 **SemiAnalysis InferenceX（`35 tok/s/user = 28.6 ms`）** 与 **MLPerf Inference v5.1/v6.0（`Interactive 15–40 ms` vs `Server 80 ms`）** 标准线划定清晰的工作区边界；
   - **`MTP = 1`（DeepSeek-V3.2 原生支持）+ `128K` 上下文 + `SLA = 20–30 ms`**（或 **`MTP = 2` + `SLA = 15–20 ms`**，以及 **GLM-5.1 `No-MTP` + `128K–192K` + `SLA = 28.6–35 ms`**），配合 TP 侧 **Batch-Split Indexer**，构成 `UKV TP4` 同时完胜 `Base3`、`HiSparse TP8` 与 `HiSparse DP8` 的无争议黄金区间。

---

## 1. 为什么大 `bs` 下 `HiSparse DP8` 延迟反而低于 `UKV TP4`？

### 1.1 延迟曲线交叉律：截距 \(T_0\) vs 斜率 \(\alpha\)

把单步 Decode ITL 近似拆为零负载底座截距 \(T_0\) 与单请求并发斜率 \(\alpha\)：
\[
\text{ITL}(\text{bs}) \approx T_0 + \alpha \cdot \text{bs}
\]
对 `REPORT_dp_decode_curve_round1_20261126.md` 中 DeepSeek-V3.2（61L, 72K, 8×H20-3e）四条实测曲线做线性拟合：

| 方案（单 D 8 卡） | 拟合截距 \(T_0\) | 拟合斜率 \(\alpha\) (`ms/req`) | `bs=1` 实测 | `bs=24` 实测 | `bs=48` 实测 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base3 TP4` (`PP2×TP4`) | `13.2 ms` | **`0.93`** | `14.52 ms` | *(22 cap `33.74`)* | *(OOM)* |
| `UKV TP4 NVLS` (`PP2×TP4`) | `16.0 ms` | **`0.78`** | `16.76 ms` | `34.64 ms` | `53.57 ms` |
| `HiSparse TP8` (`PP1×TP8`) | `13.6 ms` | **`1.05`** | `12.94 ms` | `39.95 ms` | `64.15 ms` |
| `HiSparse DP8` (`PP1×DP8+EP8`) | `27.2 ms` | **`0.32`** (`bs≥32` 仅 `0.27`) | `26.06 ms` | `35.96 ms` | **`42.99 ms`** |

因为 \(T_{0,\text{DP8}} > T_{0,\text{TP}}\) 且 \(\alpha_{\text{DP8}} \ll \alpha_{\text{TP}}\)，两者必然在交点
\[
\text{bs}^* = \frac{T_{0,\text{DP8}} - T_{0,\text{UKV}}}{\alpha_{\text{UKV}} - \alpha_{\text{DP8}}} = \frac{27.2 - 16.0}{0.78 - 0.32} \approx \mathbf{24.3}
\]
处发生反转（与实测 `bs=24` 打平、`bs≥32` 全面反超完全吻合）。导致斜率悬殊的四大核心机理：

1. **DSA 索引器在 TP 下全副本执行（`4×–8×` 算力冗余）**：`DeepseekV32Indexer`（`vllm/models/deepseek_v32/nvidia/attention.py:52-75`）显式关闭 TP（`ReplicatedLinear` + `disable_tp=True`），每卡均跑全量 64 头 `sm90_fp8_paged_mqa_logits`。在 `L = 72K` 下单请求跨 61 层计算量为 `0.0720 TFLOP`、读 K-Cache `0.580 GB`，**计算访存比达 `124.1 FLOP/Byte`**，远超 H20-3e 的 Roofline 拐点（`61.7 FLOP/Byte`），呈纯算力受限。`bs=48` 时 `TP8` 需算 `48` 条、`PP2×TP4` 微批关键路径需算 `24` 条（约 `10–12 ms`），而 `DP8` 每卡仅算 `6` 条（约 `2.6 ms`）。
2. **MLA 单 KV 头不可 TP 切分与 HiSparse PCIe 卸载 `8×` 减压**：`TP8` 下 8 卡重复读取全批 KV 并重复经 PCIe 拉取冷页（`HiSparse TP8` 斜率高达 `1.05 ms/req`）；切到 `DP8` 后单卡只负责 `bs/8` 请求，PCIe 压力直接降至 `1/8`。
3. **`PP1×EP8` 全卡 MoE 带宽 vs `PP2×TP4` 串行半宽带宽**：`bs=48` 时，`PP1×(DP8+EP8)` 8 卡按 `1/8` 分摊 58 层 MoE 权重，单卡读量约 `63.9 GB`（HBM 下限 `13.3 ms`）；而 `PP2×TP4` 即使拆为两个 `bs/2 = 24` 微批次，单请求仍串行跨过两个 4 卡阶段（`1/4` 切分），等效单卡 MoE 权重读量达 `87.2 GB`（下限 `18.2 ms`，多出 `+36%`）。
4. **DP 线性层权重的免费摊销**：`DP8` 在 `T_0` 里已付出全量读取 Attention/Dense 权重的代价，当全局 `bs` 从 `8` 涨到 `80` 时，单卡仅从 `1` 涨到 `10`，线性层仍处于深度带宽受限区，耗时几乎保持水平（实测 `13.00 → 13.45 ms`）。

---

### 1.2 三个关键技术追问的精确解答

#### 追问 A：为什么标准 TP 不切分 DSA Indexer？真的不能切吗？
- **数学上完全可切，但“按头维 TP 切分”行不通**：索引器公式为 \(I_{t,s} = \sum_{h=1}^{H_{\text{idx}}} w_{t,h}\operatorname{ReLU}(\mathbf{q}_{t,h}\cdot \mathbf{k}_s)\)。若按头维切 TP，在 Top-\(K\) 前必须对整张 `[bs, L]` 的 FP32 logits 矩阵做跨卡 `AllReduce`（`bs=48, L=72K` 下每层高达 `13.8 MB`，61 层合计 **`843 MB/step`**，是常规隐状态 `AllReduce` 的 `20×`）；且单 KV 头导致 K-Cache 访存一字节不省，还会跌破 Hopper WGMMA 的 64-head tile 粒度（`sm90_fp8_paged_mqa_logits.cuh:42, 299-327`）。
- **真正可行的修复方案是“按请求批量维切分（Batch-Split Indexer）+ `AllGather(topk_indices)`”**：每层只交换 `bs × 2048 × 4 B` 整数索引（`bs=48` 仅 `393 KB`，小 `35×`，与 `L` 无关）。
- **为何 vLLM/SGLang 尚未在 Decode TP 上修？** 源码实证表明，上游 vLLM 在 `trees/hisparse_pp_pull/vllm/model_executor/layers/sparse_attn_indexer.py:486-525` **已经为 Prefill 实现了完全相同的 `PrefillRowShard` + `all_gatherv`**，但在 `indexer.py:251-268` 显式排除了 `CUDAGraphMode.FULL`。原因在于：（1）Decode 强依赖 Full CUDA Graph 静态地址与静态切片，难以像 Eager Prefill 那样按 `seq_len` 做动态变长均衡切分；（2）`bs < TP` 时无收益反多同步开销；（3）上游主力卡 H200/B200 算力拐点高（`412–560 FLOP/Byte`），Indexer 远不如 H20-3e（`61.7 FLOP/Byte`）痛；（4）社区 Decode 主线已转向 `DP+EP`。
- **本仓库落地路径**：`kc1_glm_p16_dp4` 已具备 CUDA Graph 友好的 `nvls_skip_slave_indexer` 与静态缓冲 `p2p_broadcast_topk`（`sparse_attn_indexer.py:784-925`），只需升级为 `bs >= tp_size` 时各卡算静态切片 + **`p2p_allgather_topk`**（并在 CPU 元数据准备期按 `seq_len` 蛇形重排抗变长倾斜），即可与 Full CUDA Graph 和 NVLS 组播无缝兼容。

#### 追问 B：不考虑 Indexer 和 MoE，单看 Attention 的“权重 + KV”数据读取量，DP 是否必然反超 TP？
- **前提**：仅在 **单 KV 头架构（MLA / MQA）** 下成立（常规 MHA / 宽 GQA 下 TP 同样切分 KV，读取量恒小于 DP）。
- **并行度无关的精确反转定律**：
  \[
  B_{\text{TP}}(\text{bs}) = \frac{W_{\text{shard}}}{n} + \text{bs}\cdot V_{\text{kv}}, \qquad
  B_{\text{DP}}(\text{bs}) = W_{\text{shard}} + \frac{\text{bs}}{n}\cdot V_{\text{kv}}
  \]
  \[
  B_{\text{TP}}(\text{bs}) - B_{\text{DP}}(\text{bs}) = \left(1 - \frac{1}{n}\right)\!\left(\text{bs}\cdot V_{\text{kv}} - W_{\text{shard}}\right) > 0
  \iff \text{bs} > \text{bs}^* = \frac{W_{\text{shard}}}{V_{\text{kv}}}
  \]
- 代入 DeepSeek-V3.2 单层可切分注意力权重 \(W_{\text{shard}} \approx 172\text{--}189\text{ MB}\)（`q_b_proj + kv_b_proj + o_proj`）：
  - **稠密 MLA（全量 `72K`, `47.23 MB/req`）**：**`bs* ≈ 4`**（极早反转）；
  - **仅稀疏主 MLA（`Top-2048`, `1.343 MB/req`）**：**`bs* ≈ 128–140`**（含 Shared Expert 约 `160`）——因此**无卸载的纯 Baseline `PP1×TP8` 在修复 Indexer 后，在其自身容量上限内（`72K` 约 `bs≤25`）ITL 永远比 `DP8` 快 `12–15 ms`，唯一短板仅剩显存容量墙**；
  - **稀疏主 MLA + Indexer 全长 K-Cache（`72K`, `10.85 MB/req`）**：**`bs* ≈ 16–21`**。

#### 追问 C：保持 Attention=TP，仅把 MoE 从 TP 换成 EP（TEP）会有多大改变？
- **结论：收益极小，无法改变格局**。`DP=1` 时每卡已持有全批隐状态，EP 不需要 Dispatch `All2All`，末尾仍是与 TP 完全相同的单次 `AllReduce`（`moe_runner.py:454-461`），通信量不变；期望权重读取量也完全相同，但引入了跨卡路由负载不均衡（256 专家 Top-8 在最理想均匀路由下，`EP4` 在 `bs=1/8/24` 的最大/均值倍率达 `1.76× / 1.24× / 1.12×`，`EP8` 达 `2.55× / 1.48× / 1.23×`）。仅在 `TP8 → TP8+EP8` 的大 `bs` 区间因 `W2` 归约维从 `K=256` 扩回 `2048` 能抠出 `~2–4 ms`；而在 `kc1_glm_p16_dp4` 下开启 `EP4` 还会迫使 `humming` 从 `indexed` 退回带重排开销的 `grouped_contiguous`（`fused_humming_moe.py:112-126`）。

---

## 2. 实测验证一：`HiSparse DP8` 全档位 `torch.profiler` KV Offloading IO 拆解

- **实验条件**：`DeepSeek-V3.2`（61L, 72K 唯一冷 Prompt, No-MTP, `8×H20-3e`, P=`28.12.25.175`, D=`28.12.25.81`），每个 `bs` 先做干净 20 s 稳态采样，随后采集 `1.2 s` `torch.profiler`（`with_stack=False`，拉回全部 8 个 DP 秩 trace）。
- **脚本与产物**：
  - 压测脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/bench_hisparse_dp8_profile.py`
  - 分析脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/analyze_hisparse_dp8_io.py`
  - 原始产物：`/dockerdata/ukv3m/agentx_repro/runs4p4d/dp_decode_curve_20261126/dsv32_hisparse_dp8_prof_20261126/`（含 `summary.json`、`hisparse_dp8_io_analysis.json`、`torch_profile/bs{1..80}/*.pt.trace.json.gz`）

### 2.1 全档位 HiSparse KV Offloading IO 实测明细（61 层精确对齐）

| 全局 `bs` | 单卡 `bs/8` | 干净 ITL (`ms`) | Trace 步长 (`ms`) | PCIe 搬运 `gather_compact` (`ms`, 均/最慢) | 热缓存查表 `resolve_residency` (`ms`) | HiSparse 总 IO (`ms`, 均/最慢) | **关键路径暴露 IO (`ms`, 均/最慢)** | **暴露 IO 占步长** | 重叠率 | 稳态热命中率 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** *(DP1)* | `1` | `25.91` | `26.31` | `0.34` | `0.86` | `1.21` | **`1.15`** | **`4.4%`** | `4.4%` | — |
| **8** | `1` | `28.66` | `29.10` | `0.39` / `0.43` | `0.89` | `1.28` / `1.32` | **`1.22`** / `1.27` | **`4.2%`** | `4.3%` | `93.92%` |
| **16** | `2` | `32.73` | `33.24` | `0.52` / `0.68` | `0.91` | `1.43` / `1.60` | **`1.35`** / `1.52` | **`4.1%`** | `5.7%` | `93.58%` |
| **24** | `3` | `36.09` | `36.77` | `0.66` / `0.74` | `0.93` | `1.59` / `1.67` | **`1.49`** / `1.57` | **`4.1%`** | `6.1%` | `92.83%` |
| **32** | `4` | `38.68` | `39.59` | `0.74` / `0.96` | `0.93` | `1.67` / `1.90` | **`1.56`** / `1.80` | **`3.9%`** | `6.4%` | `93.25%` |
| **48** | `6` | `43.38` | `43.94` | `0.97` / `1.07` | `1.33` | `2.30` / `2.41` | **`2.23`** / `2.33` | **`5.1%`** | `3.4%` | `93.77%` |
| **64** | `8` | `48.15` | `48.89` | `1.22` / `1.47` | `1.36` | `2.58` / `2.85` | **`2.51`** / `2.77` | **`5.1%`** | `2.9%` | `93.21%` |
| **80** | `10` | `52.32` | `52.94` | **`1.56`** / `1.82` | **`1.41`** | **`2.97`** / `3.21` | **`2.89`** / `3.13` | **`5.5%`** | `2.8%` | `93.24%` |

### 2.2 全步长子模块拆解对比（`ms/step`）

| 全局 `bs` | 步长 | **HiSparse IO (暴露)** | DSA Indexer + TopK | MLA Attention | MoE Compute | EP 通信 (`AG+RS`) | Linear GEMM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8** | `29.10` | **`1.22` (`4.2%`)** | `1.65` | `0.82` | `5.34` | `5.76` | `13.00` |
| **32** | `39.59` | **`1.56` (`3.9%`)** | `2.46` | `1.79` | `12.22` | `6.82` | `12.90` |
| **80** | `52.94` | **`2.89` (`5.5%`)** | `4.28` | `3.79` | **`17.78`** | **`8.60`** | **`13.45`** |

**关键结论**：`bs = 80` 时单卡每步缺失量仅 `55.4 MB`（PCIe 有效突发带宽约 `35.5 GB/s/GPU`），暴露在关键路径上的 HiSparse IO 仅 `2.89 ms`（`5.5%`），且其中近一半（`1.41 ms`）是元数据查表而非 PCIe 搬运；主耗时已被 MoE + Linear GEMM + EP 通信（合计 `> 75%`）主导。

---

## 3. 实测验证二：64 卡 `4P4D` AgentX `P320` A/B 压测（GLM-5.1-FP8）

- **实验设计**：在同一套 64 卡（8 节点 `8×H20-3e`：`28.12.128.166 / 25.81 / 131.87 / 24.101` 为 D0~D3，`28.12.25.175 / 130.121 / 129.189 / 25.88` 为 P0~P3；`4.8 TB` 8 节点分片 RDMA MooncakeStore，全程 `0` 淘汰）上，严格控制变量连续完成两组 64 卡 `4P4D` AgentX `P320`（`1800 s` Profiling + `600 s` Grace, No-MTP, `VLLM_KV_CACHE_LAYOUT=BLHNC`, `u_d=0.93, wm=0.05`, `humming indexed`）：
  - **实验 1**：`P = 4×(DP8+EP8)`、`D = 4×(DP8+EP8)` + **开启 HiSparse**（`64 GiB/秩 = 512 GiB/D`）；
  - **实验 2**：与实验 1 **完全相同**，仅 **关闭 HiSparse**（`MAIN_D_HISPARSE=0`，纯 GPU HBM）。
- **脚本与产物**：
  - 编排目录：`/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/`
  - 原始归档：`/dockerdata/ukv3m/agentx_repro/runs12n/glm51_4p4d_d_dp8ep8_ab_p320_20261126/{exp1_hisparse, exp2_nohisparse}/`（两轮 `smoke_3m.py` 均 `0 failures`，Profiling 全程 `0` 抢占、`0` 报错、`0` handoff 失败）

### 3.1 五线同口径 `P320` 全景对标（`[900, 1800) s` 稳态主口径）

| 方案（64 卡 `4P4D` `P320`, GLM-5.1-FP8） | D 端并行与卸载 | 服务端 4D `[900,1800)` (`tok/s`) *(peak / `[600,1800)`)* | 客户端稳态 (`tok/s`) | AIPerf 全程 (`tok/s` / 完成数 / 错) | 稳态 `D_run` (`每D` / `D_wait`) | 稳态 ITL 均/p50/p90 (`ms`) | 稳态 TTFT 均/p50/p90 (`s`) | 稳态 `D_kv` (`均` / `最忙DP`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base3` *(原报告)* | `PP2×TP4` 无卸载 | `1,547.6` (`1,729` / `1,524.6`) | `1,485.3` | `1,200.8` (`3,318` / `0`) | `46.5` (`11.6` / `0.5`) | **`29.88`** / `29.40` / `33.52` | `214.8` / `212.5` / `271.7` | `85.7%` |
| `HiSparse A8dp8` *(原报告)* | `PP1×TP8` + HiSparse | `1,799.3` | `1,679.9` | — | `128.4` (`32.1`) | `72.02` | — / `102.9` | — |
| `UKV NVLS v3 + P0/P1` *(原报告)* | `PP2×TP4` + UKV NVLS | `2,469.4` (`2,580` / `2,481.0`) | `2,293.4` | `1,915.2` (`5,787` / `1`) | `158.0` (`39.5` / `4.9`) | `64.35` / `64.04` / `71.03` | `56.5` / `52.9` / `94.2` | `91.9%` |
| **实验 2：无 HiSparse Baseline** | **`PP1×(DP8+EP8)` 无卸载** | **`2,249.1`** (`2,622` / `2,253.4`) | **`2,128.5`** | **`1,724.6`** (`5,044` / `0`) | `92.7` (`23.2` / **`81.6`**) | **`40.87`** / `40.95` / `42.61` | `94.1` / `71.2` / `190.2` | `75.1%` / **`94.8%`** |
| **实验 1：HiSparse D-DP8EP8** | **`PP1×(DP8+EP8)` + HiSparse** | **`3,636.5`** (**`4,296`** / `3,619.9`) | **`3,519.7`** | **`2,602.4`** (**`8,019`** / `0`) | **`191.9`** (**`48.0`** / **`1.5`**) | **`52.34`** / `52.84` / `54.54` | **`19.4`** / **`13.1`** / **`42.0`** | **`36.5%`** / **`51.6%`** |

### 3.2 核心结论
1. **同并发在线纯 IO 代价极轻**：按 `10 s` 切片对单 D 活跃并发 `bs/D` 分桶对齐，实验 1 vs 实验 2 在 `15–20` / `20–25` / `25–30` 桶下的实测 ITL 分别为 `41.32 vs 38.56`（`+2.76 ms`）、`44.24 vs 41.01`（`+3.23 ms`）、`45.72 vs 42.01`（`+3.71 ms`）——即在 78 层 GLM-5.1 真实在线热命中率 `87.45%`、单卡仅 `1.03 GB/s` PCIe 流量下，HiSparse 在线纯 IO 代价仅 **`+3.2 ~ +3.7 ms`（`~7%–9%`）**。
2. **纯 HBM DP8 的致命隐忧——多孤立小池装箱碎片墙**：GLM-5.1 权重占 `109.54 GiB`，实验 2 单卡仅剩 `18.96 GiB`（`312,768` tok/秩 = 仅 **`1.54×`** 最大上下文），在变长 AgentX 轨迹下虽然平均 `D_kv` 仅 `75.1%`，最忙 DP 秩均值已达 `94.8%`（`14.5%` 秩 `≥90%`），造成 `D_wait = 81.6` 严重背压、吞吐被钉在 `2,249.1 tok/s`（甚至不如 `UKV TP4`）；而开启 HiSparse 将单秩容量扩至 `6.62×` 最大上下文后，彻底拆除装箱墙，吞吐跃升 `+61.7%` 至 **`3,636.5 tok/s`**。

---

## 4. 超长上下文（`300K–400K+`）、DCP 与高 Miss Rate 的系统边界

### 4.1 仅拉长上下文而不修 Indexer，无法救 TP；修完 Batch-Split Indexer 后呈现“延迟胜、极限吞吐仍让给 DP”
- **未修 Indexer**：\(L\) 放大 `5×`（`72K → 360K–400K`）时，虽然容量按 `1/L` 缩水，但全副本 Indexer 计算同样按 `L` 放大 `5×`，把延迟交叉点 \(\text{bs}^*(L)\) 同步向左压到 `8–10`；
- **修完 Batch-Split Indexer 后**：\(\Delta\alpha\) 彻底与 \(L\) 解耦，常数交叉点固定在 **`bs* ≈ 31`（DSV3.2）/ `21`（GLM-5.1）**（若 `400K` 下 HiSparse 稳态 Miss Rate 升至现实的 **`25%`**，则微升至 **`37.7 / 25.5`**，刚好超过 `HiSparse DP8` 在 `400K` 下的 `64G/秩` 容量上限 `32 / 24`！）。
- **满足 \(\text{bs}_{\max,\text{DP8}}(L) < \text{bs}^*\) 的精确相图（修完 Batch-Split Indexer 后）**：
  - **GLM-5.1（78L, `bs* ≈ 21–25`）**：`300K` 以上纯 HBM `DP8` 直接 OOM（单条 `17.2–22.9 GiB > 18.96 GiB`）；`HiSparse DP8` 在 **`400K`（在线装箱 `~17`）~ `500K–600K`（严格定批，含无限 Host GPU 硬墙 `16`）** 严格跌破 `bs*`。
  - **DeepSeek-V3.2（61L, `bs* ≈ 31–38`）**：`HiSparse DP8` 在 **`400K`（在线装箱 `~22`）~ `500K`（`64G/秩` 满容 `24`）~ `1000K`（无限 Host GPU 硬墙 `24`）** 严格跌破 `bs*`。
- **注意区分“延迟胜”与“峰值吞吐胜”**：进入 \(\text{bs}_{\max,\text{DP8}} < \text{bs}^*\) 后，TP 在自身全部可运行并发区间 ITL 全面快于 DP8；但只要 DP8 单卡还能装 `≥ 2` 条，放宽延迟 SLA 到 `40–45 ms` 时 DP8 仍凭 `2.5×` 总容量领先峰值吞吐。

### 4.2 为什么 HiSparse 主推 DP 而非 `TP + DCP`？引入 DCP 难度几何？
- **为什么主推 DP**：`TP + DCP` 虽然能把 Indexer 算力和 K-Cache 显存同步切为 `1/P`，但在 Sparse MLA 下每层 Attention 内部被迫新增 **3 次串行集合通信**（`AllGather Q` + `_merge_dcp_topk_global` 候选归并 + 局部 `(O, LSE)` 跨卡归并），整层达 5 次同步屏障；同时 Top-\(K\) 热点倾斜会击穿 DCP 负载均衡，且跨卡交错 KV 撕裂了 P/D 解耦并破坏 MTP 元数据增量更新（`indexer.py:1192`）。
- **本仓库三路线改造难度**：
  - **纯 Baseline 无卸载（`trees/hisparse_pp_pull`）**：**半天可测**（上游已原生实现 `_merge_dcp_topk_global`、`triton_filter_and_convert_dcp_index` 及异构 P→D NIXL 交错映射，可先做低成本天花板摸底）；
  - **`HiSparse`（`trees/hisparse_pp_pull`）**：**中等（1–2 周）**（解除 `use_shared_hisparse_host_pool` 限制，改造 `resolve_residency/gather_compact` 适配稀疏 `-1` 掩码与 DCP 坐标）；
  - **`UKV`（`trees/kc1_glm_p16_dp4`）**：**极高（3–5 周+）且有架构冲突**（旧树缺 Sparse DCP 底座，且开 DCP 后 4 张 D 卡索要互不相交的冷页，会**直接废掉 UKV 核心的 Route 2 NVLS 1:4 硬件组播**）。

### 4.3 全员转向 DP + 高 Miss Rate 路线判断
- 在当前 **单机 `8×H20-3e`（8 卡 NVLink 域）** 上跑 700GB 级模型，UKV 共置被迫拆成 `PP2×(DP4+EP4)`，先背 `+15–30 ms` 拓扑劣势且 P 端 GPU HBM 容量在 `400K` 下远不及 Host DRAM，即使 `miss = 25%–60%` 也无法压制单机 `PP1×(DP8+EP8)` 的 HiSparse；
- 只有在 **跨节点大 NVLink 域超节点（如 NVL72 / 16+ 卡 NVLink 域，让 UKV 与 HiSparse 同在 `PP1×DP8+EP8` 起跑线）** + 高 Miss Rate 或 MTP 场景下，`UKV DP` 才能干净兑现 NVLink 相对 PCIe 的 `7×–10×` 带宽优势。

---

## 5. 顶会论文实验设计与叙事策略（权威 SLA、评估范式与黄金甜点）

### 5.1 为什么不能用“`300K–400K` 下 TP 更好”去禁止主实验测 `DP8`？
审稿人会立即指出三个硬伤：（1）`300K–400K` 下若不修 Indexer，TP 并不更好；即使修了，放宽延迟后 `DP8` 峰值吞吐仍更高；（2）用超出模型原生窗口的非主实验长度去限制 `72K` 主实验基线，属于典型的场景偷换与构造稻草人基线；（3）回避 `DP8` 会导致 Rebuttal 阶段极其被动。

### 5.2 权威可引用的行业 SLA 标准与规范评估方法
1. **公开权威 SLA 切面（非自定）**：
   - **SemiAnalysis InferenceX v2（OpenRouter 线上 DeepSeek 商业厂商中位交互速度）**：**`35 tok/s/user`（`TPOT ≤ 28.6 ms`）**；
   - **MLCommons MLPerf Inference v5.1 / v6.0 / v6.1 官方标准（p99 TPOT）**：
     - 交互低延迟档（Interactive）：`DeepSeek-R1-Interactive` **`15 ms`**（允许 MTP）、`GPT-OSS-120B-Interactive` **`15–20 ms`**、`Llama3.1-8B-Interactive` **`30 ms`**、`Llama2-70B-Interactive` **`40 ms`**；
     - 高吞吐服务档（Server）：`DeepSeek-R1-Server` **`80 ms`**。
2. **标准评估方法（严禁过载后剔除超标请求）**：
   - **开环到达率扫描（Goodput）**：要求 `≥90% / 95% / 99%` 请求同时满足 `TTFT ≤ SLO_TTFT ∧ TPOT ≤ SLO_TPOT` 的最大到达率与吞吐；
   - **闭环并发扫描（Pareto 切面）**：画出全部方案（含 `HiSparse DP8`）的完整 **ITL–Throughput Pareto 前沿图**，叠加上述权威垂直参考线，读取各系统满足 `ITL ≤ SLA` 的最大合法吞吐（若 `bs=1` 已超 SLA 则严格记为 `0`）。

### 5.3 MTP 档位与 SLA 的配套规律及论文“四杀”黄金甜点

开启投机解码（平均接受长度 \(\bar{a}\)）会将单步物理耗时预算放大 \(\bar{a}\) 倍（\(T_{\text{step}} \le \bar{a}\cdot\text{SLA}\)），因此 **MTP 档位必须与 SLA 配套**：

| 投机解码模式 | 等效单步预算规律 | `UKV TP4 (+ Batch-Split Indexer)` 无争议通杀窗口 | 关键对比结论（`8×H20-3e` 单 D） |
| :--- | :--- | :--- | :--- |
| **`No-MTP`** (\(\bar{a}=1.0\)) | `30 ms → 30 ms/步` | **GLM-5.1 (`128K–192K`) · `SLA = 28.6–35 ms`** | `Base3` 在 `bs=5–7` 撞墙，`HiSparse DP8` 在 `28.6 ms` 不可达、`30 ms` 仅 `67–100 tok/s`，`UKV TP4` 打出 `351–544 tok/s` 四杀 |
| **`MTP = 1`** (\(\bar{a}\approx 1.78\), **DSV3.2 原生**) | `15–30 ms → 26.7–53.4 ms/步` | **GLM-5.1 & DeepSeek-V3.2 (`72K–192K`) · `SLA = 20–30 ms`** *(最稳最宽甜点!)* | 精准覆盖 `20 / 25 / 28.6 / 30 ms` 连续四档标准线；**`128K` 下双模型通杀**：GLM-5.1 净超 `DP8` `+26% ~ 3.0×`、超 `Base3` `+45% ~ +98%`；DSV3.2 净超 `DP8` `+25% ~ 2.5×`、超 `Base3` `+22% ~ +70%` |
| **`MTP = 2`** (\(\bar{a}\approx 2.45\)) | `15–20 ms → 36.8–49.0 ms/步`<br>*(注：`30 ms` 放宽至 `73.5 ms/步`，`DP8` 反超!)* | **GLM-5.1 & DeepSeek-V3.2 (`72K–192K`) · `SLA = 15–20 ms`** *(对齐 MLPerf `15 ms`)* | 在 `15–20 ms` 严苛交互档，`UKV TP4` 净超 `HiSparse DP8` **`+83% ~ 4.8×`**，并大幅领先撞墙的 `Base3` 与 PCIe 爆炸的 `HiSparse TP8` |

### 5.4 推荐的论文主线叙事框架
1. **大方放上 `HiSparse DP8`**：不隐藏最强吞吐基线，完整绘制 `Base3 TP4` / `HiSparse TP8` / `HiSparse DP8` / `UKV TP4` 的 ITL–Throughput Pareto 前沿；
2. **用权威标准 SLA 切出 UKV 的不可替代区**：在 `128K–192K` 原生长上下文与标准交互 SLA（No-MTP `28.6–35 ms`、`MTP=1` `20–30 ms`、`MTP=2` `15–20 ms`）下，证明 **`DP8` 因高零负载截距无法满足低延迟 SLA、`Base3` 因 KV 副本过早撞显存墙、`HiSparse TP8` 因 `TP×` 冗余 PCIe 拉取崩盘，唯有 `UKV` 凭借机内 NVLink + NVLS 硬件组播（叠加 Batch-Split Indexer）独占低延迟高吞吐前沿**；
3. **坦诚划定边界与超节点展望（Discussion 加分项）**：明确指出在宽松延迟的纯吞吐档（如 MLPerf `Server 80 ms` 或 AgentX 无 SLA 约束 `P320`），单机受限的 `PP2×TP4` 会被单机 `PP1×(DP8+EP8) + HiSparse` 反超（并引用本次 64 卡 `P320` 实测的 `3,636` vs `2,469 tok/s` 与多池装箱墙洞察），最后指出在跨节点大 NVLink 域超节点（NVL72）下 UKV 可自然延伸至 `PP1×DP8`，兼得无冗余容量与 NVLink 带宽红利。
