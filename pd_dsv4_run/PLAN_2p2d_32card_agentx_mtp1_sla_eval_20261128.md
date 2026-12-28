# 实施计划：32 卡 `2P2D` AgentX（`MTP = 1`）在线联合 SLA（`TTFT + ITL`）对比验证

- **文档日期**：2026-11-28
- **关联前置文档**：
  - [`REPORT_ukv_mtp_full_step_graph_and_dpm_20261127.md`](REPORT_ukv_mtp_full_step_graph_and_dpm_20261127.md)（UKV `MTP=1` 单体 Full-Step CUDA Graph 与多 Token 融合 DPM 实测）
  - [`REPORT_decode_batch_split_indexer_wp1_wp2_20261127.md`](REPORT_decode_batch_split_indexer_wp1_wp2_20261127.md)（Decode TP Batch-Split Indexer 落地与 16 卡固定 `bs` 帕累托）
  - [`REPORT_dsv32_ukv_hisparse_base3_4p4d_agentx_20261126.md`](REPORT_dsv32_ukv_hisparse_base3_4p4d_agentx_20261126.md)（64 卡 `4P4D` No-MTP AgentX 闭环归因与 `C4A_PERMUTATION_STATS` 修复）
  - [`ANALYSIS_decode_dp_vs_tp_hisparse_ukv_20261127.md`](ANALYSIS_decode_dp_vs_tp_hisparse_ukv_20261127.md)（`DP8` vs `TP4` 物理边界、`Base DP8` 孤立小池装箱碎片墙与权威 SLA 叙事）
- **目标硬件（4 节点 `32 × H20-3e`）**：
  - **Pair 0 (`h1`)**：`28.12.25.175` + `28.12.25.81`
  - **Pair 1 (`h2`)**：`28.12.128.166` + `28.12.131.87`
  - 单机 `8 × H20-3e`（141 GiB HBM3e, NV18, `8 × 400 GbE RoCEv2`）
- **代码部署树**：
  - UKV / Base3：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` + `kc1_glm_p16_dp4_ext`（4 节点 MD5 全一致；开发源树 `/dockerdata/wt-ukv-glm51-dp4`，**已全量合入并默认启用以下五项最新优化**：
    1. **WP1**：Decode TP Batch-Split Indexer（`UNIFIED_KV_INDEXER_BATCH_SPLIT=1` + 对称 NVLS `p2p_allgather_topk`）；
    2. **WP-M1/M2**：`MTP` 多 Token 融合 DPM（`ukv_detect_publish_map_p16_kernel<kNextN=2>`）+ 单体 `FullStepUKVGraphManager` + 三段 SM90 PDL 重叠；
    3. **WP-M4**：`PPTokenRing` **方案 A（`VLLM_PP_TOKEN_RING_MODE=deferred`）已设为默认**，彻底消除 PP0 1-SM `Broadcast_RING_LL` 常驻忙等，同时**移除 `UNIFIED_KV_DEEPGEMM_RESERVED_SMS`** 并将 Decode 端 `VLLM_HUMMING_MOE_RESERVED_SMS` 归零（双阶段全 78 SM 满血）；
    4. **WP-M5**：`vllm/config/speculative.py` 默认解除 `deepseek_v32` MTP Draft 层 `enforce_eager=True` 硬编码（`VLLM_DSV32_MTP_ENFORCE_EAGER=0`），PP1 第 62 层 MTP Draft 层与 GLM-5.1 一致全面启用 `BreakableCUDAGraphWrapper` + Inductor 编译（`vllm::moe_forward_shared` / `humming` / `fp8_gemm` Eager 调用清零，`bs=4/8` 尾延迟 `p99` 大幅下降）；
    5. **`C4A_PERMUTATION_STATS`** 延迟释放计数修复。）
  - HiSparse / Base DP8：`/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull`（运行环境 `/dockerdata/.vllm_hisparse/bin/python` + `/dockerdata/hisparse_run`）

---

## 0. 核心目标与评测理念

1. **填补离线固定 `bs` 与真实在线 Agent 服务之间的鸿沟**：
   - 离线固定等长 `bs` 曲线无法暴露真实多轮变长 Agent 流量中的两大决定性现象：① 纯 HBM `Base DP8` 在变长上下文下的**多孤立小池装箱碎片墙**（平均 KV 仅 `70%–75%` 时最忙秩已触顶，引发严重 `D_wait` 排队与 TTFT 崩塌）；② 闭环 Little's Law 下 **P 端前景计算 / L1-L3 前缀命中** 与 **D 端解码速率 / 准入背压** 的强耦合。
2. **建立生产级联合 SLA（`TTFT + ITL`）评估口径**：
   - 摒弃“只看 ITL 或只看无延迟约束峰值吞吐”的片面口径，同时衡量 **TTFT（`p50 / p90 / p95`）**、**ITL（`mean / p50 / p90 / p99`）** 以及**同时满足 `TTFT ≤ SLO_TTFT ∧ ITL ≤ SLO_ITL` 的联合达标率与联合 Goodput（`tok/s`）**。
3. **验证 `UKV TP4 (BSI + FSG + deferred 78 SM)` 在真实交互式在线 SLA 区间对 `Base DP8` 与 `HiSparse DP8` 的综合优势**：
   - 先在 32 卡 `2P2D` 完成全流程打通、代理亲和路由对齐与核心并发扫点，验证无瓶颈后再无缝扩展至 64 卡 `4P4D`。

---

## 1. 对比系统矩阵（32 卡 `2P2D`，统一 `MTP = 1`）

全部系统统一开启原生投机解码 `MTP = 1`（`--speculative-config '{"method":"mtp","num_speculative_tokens":1,"draft_sample_method":"probabilistic"}'`）、`humming 0.1.18`、`fp8_ds_mla`、`seed=42`，并共享同规模 **4 节点分片 RDMA MooncakeStore（`4 × 600 GB = 2.4 TB`，全程 0 淘汰）**：

| 系统编号 | 名称 | P 端部署（16 卡） | D 端部署（16 卡） | 关键运行参数 |
| :---: | :--- | :--- | :--- | :--- |
| **S1** | **`UKV TP4`** *(主力)* | 2 对 × `PP2×(DP4+EP4)`（GPUs `0..3`） | 2 对 × `PP2×TP4`（GPUs `4..7`） | `UNIFIED_KV_INDEXER_BATCH_SPLIT=1`, `FSG=1`, 默认 `VLLM_PP_TOKEN_RING_MODE=deferred`, **默认 `MTP Draft CG`（`VLLM_DSV32_MTP_ENFORCE_EAGER=0`）**, **全 78 SM（`VLLM_HUMMING_MOE_RESERVED_SMS=0`, 不设 `UNIFIED_KV_DEEPGEMM_RESERVED_SMS`）**, `NVLS CTA=4`, `d_util=0.93`, `wm=0.02`; GLM-5.1 `r=0.12`（备选 `0.15`）, DS-V3.2 `r=0.15` |
| **S2** | **`Base DP8`** *(纯 HBM 强基线)* | 2 机 × `PP1×(DP8+EP8)`（`25.175`, `128.166`） | 2 机 × `PP1×(DP8+EP8)` 纯 HBM（`25.81`, `131.87`） | `VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_KV_CACHE_LAYOUT=BLHNC`, `humming indexed`, `d_util=0.93`, `wm=0.05`, `MAIN_D_HISPARSE=0` |
| **S3** | **`HiSparse DP8`** *(最强卸载基线)* | 同 S2 | 2 机 × `PP1×(DP8+EP8)` + HiSparse `64 GiB/秩`（每 D `512 GiB` Host） | 与 S2 **严格 1-bit 对照**，仅设 `MAIN_D_HISPARSE=1`, `MAIN_D_HISPARSE_GIB=64` |
| **S4** *(可选)* | **`Base3 TP4`** *(纯 HBM TP 基线)* | 2 对 × `PP2×TP4` | 2 对 × `PP2×TP4` 纯 HBM | `UNIFIED_KV_INDEXER_BATCH_SPLIT=1`, 默认 `deferred + 78 SM + MTP Draft CG`, `d_util=0.93`, `wm=0.02`（用于对照 TP 显存墙） |

---

## 2. 工作负载、上下文窗口与并发度设计

- **压测客户端**：`/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python -m aiperf profile --scenario inferencex-agentx-mvp`
- **数据集**：`/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740`
- **通用压测参数**：`--random-seed 42 --burst-phase-starts --use-server-token-count --benchmark-duration 1800 --benchmark-grace-period 600 --request-timeout-seconds 10800`
- **模型与原生上下文上限**：
  1. **第一优先级：`GLM-5.1-FP8`（78L, 原生 `202,752`）**：`--max-context-length 196000`
     - *原因*：单秩 HBM 紧约束（`Base DP8` 单秩仅 `17.1 GiB / 271K` tok），最能直观呈现 `Base DP8` 的多池装箱碎片墙（TTFT 崩塌）与 `HiSparse DP8` 在低延迟交互档的 ITL 劣势。
  2. **第二优先级：`DeepSeek-V3.2`（61L, 原生 `163,840`）**：`--max-context-length 160000`
- **闭环并发扫描档位（按 4P4D 的 `1/2` 等比缩放）**：

| 档位 | `--concurrency` | 预期单 D 稳态并发 (`D_run / D`) | 重点观测与验证目标 |
| :---: | :---: | :---: | :--- |
| **低并发严苛交互档** | **`P32`** | `~10–14` | 验证 **`ITL ≤ 20 ms` ∧ `TTFT p90 ≤ 10 s`** 下 `UKV TP4` 相对 `Base DP8 / HiSparse DP8` 的低延迟绝对领先 |
| **中并发黄金交互档** | **`P64`** | `~18–26` | 验证 **`ITL ≤ 25 ms` ∧ `TTFT p90 ≤ 15 s`** 黄金甜点：观测 `Base DP8` 是否因装箱背压在 TTFT 违约、`HiSparse DP8` 是否在 ITL 违约 |
| **高压交叉边界档** | **`P96`** | `~28–38` | 探测 **`ITL ≤ 28.6–30 ms`** 边界，检验 `UKV (r=0.12/0.15)` 容量承载力、TTFT 队列行为与 `HiSparse DP8` 交叉点 |
| **极限饱和档** *(按需)* | **`P128`** | `~40–55` | 摸底宽松 SLA 下 `UKV` 与 `HiSparse DP8` 的极限吞吐与 P 端负载平衡 |

---

## 3. 前置代码与编排准备（WP-A0）

正式开跑前需完成 4 项轻量工程准备（均不改核心 CUDA 计算核）：

1. **对齐并清理 UKV 2P2D 启动脚本中的旧硬编码（确保 100% 复用最新优化！）**：
   - 核查现有 `/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_dsv32_dp4.py` 与 `run_4p4d_glm51_dp4.py` 已发现 3 处必须修正的遗留硬编码（两文件均已原生支持 `--pairs h1:28.12.25.175:28.12.25.81 h2:28.12.128.166:28.12.131.87` 直接拉起 2P2D）：
     - **解除 D 端旧 SM 预留**：`run_4p4d_dsv32_dp4.py:451` 与 `run_4p4d_glm51_dp4.py:443` 仍硬编码了 `VLLM_HUMMING_MOE_RESERVED_SMS=1`，必须改为 **`VLLM_HUMMING_MOE_RESERVED_SMS=0`**（P 端第 `393/385` 行保持 `{p_reserved_sms}` 以服务持久化拉取 CTA 不动），且不注入 `UNIFIED_KV_DEEPGEMM_RESERVED_SMS`，确保 D 端双阶段吃满 **78 SM**；
     - **显式开启 Batch-Split Indexer**：两脚本当前未设置 `UNIFIED_KV_INDEXER_BATCH_SPLIT`（默认 `0`），必须在 D 端环境补充 **`UNIFIED_KV_INDEXER_BATCH_SPLIT=1`**；
     - **参数化 `MTP` 深度**：`run_4p4d_dsv32_dp4.py:346` 与 `run_4p4d_glm51_dp4.py:344` 硬编码了 `"num_speculative_tokens":2`，需改为支持 `--mtp-k 1`（生成 `MTP = 1` 配置）；
     - **复用默认优化校验**：不覆盖 `VLLM_PP_TOKEN_RING_MODE`（自动走默认 `deferred`）与 `VLLM_DSV32_MTP_ENFORCE_EAGER`（自动走默认 `0`，即开启 PP1 MTP Draft `BreakableCUDAGraph` + Inductor）。
   - 同时确认四节点 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` 与 `/dockerdata/wt-ukv-glm51-dp4` 最新改动 MD5 100% 一致。
2. **修复 `UKV` 代理的会话亲和路由（消除 TTFT 暗亏，高优先级！）**：
   - **现状问题**：`mc_proxy.py`（`HiSparse / Base DP8` 使用）默认开启 `--prefill-routing session`，同 P 会话粘滞率达 `84.3%`，L1 GPU 前缀命中率 `74%–85%`；而 `/dockerdata/ukv3m/agentx_repro/scripts3m/ukv_pair_proxy_rs.py:639-641` 在启用 `--token-aware-least-loaded` 时直接 `return`，**完全绕过了第 `645–668` 行的 `--sticky-prefill` 逻辑**，导致此前测试中 UKV 同 P 率仅 `10.2%`、L1 命中率 `0%`、外部回载暴增 `5×`，人为抬高了 TTFT。
   - **改造方案**：在 `ukv_pair_proxy_rs.py` 的 `_route_prefill()` 中新增**“会话亲和优先 + 水位超阈溢出”模式**（当 `--sticky-prefill` 与 `--token-aware-least-loaded` 同时开启时：若会话已有归属 P 且该 pair 的 `decode_tokens` 与 `dp_kv_tokens` 均未超过软上限，则优先路由回原 P 命中 L1 GPU 前缀缓存；否则平滑溢出到 `_token_aware_pair(app)` 选出的最轻载 pair），并在 Stage 0 中验证 L1 命中率恢复至 `≥ 60%` 且无负载失衡。
3. **新增 HiSparse / Base DP8 2P2D 编排布局**：
   - **HiSparse / Base DP8 侧**：在 `/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n/run_case_12n.py` 中新增 4 节点布局 **`A4dp8d`**（`hosts[0..1]` 为 2 台 D `PP1×DP8+EP8`，`hosts[2..3]` 为 2 台 P `PP1×DP8+EP8`，`HOSTS_NEEDED['A4dp8d'] = 4`），透传 `MAIN_SPEC_METHOD=mtp`、`MAIN_SPEC_K=1`、`MAIN_D_CG_SIZES=[2,4,6,8,10,12,16,20,24,28,32,40,48,64,96,128]`，以 `MAIN_D_HISPARSE ∈ {0, 1}` 1-bit 切换 `Base DP8` 与 `HiSparse DP8`。
4. **升级分析脚本 `analyze_12n.py`（补齐联合 SLA Goodput 口径）**：
   - 在现有服务端/客户端稳态吞吐（`[900, 1800)s`）与 TTFT/ITL 分位数基础上，新增逐请求联合 SLA 统计：
     - 计算多组联合阈值下的 **Joint SLO Attainment（%）** 与 **Joint Goodput（`tok/s`）**：
       - 严苛交互档：`ITL ≤ 20.0 ms ∧ TTFT ≤ 10.0 s`
       - 标准交互档：`ITL ≤ 25.0 ms ∧ TTFT ≤ 15.0 s`
       - InferenceX 档：`ITL ≤ 28.6 ms ∧ TTFT ≤ 15.0 s`
     - 自动提取 Prometheus `spec_decode_num_accepted_tokens / spec_decode_num_draft_tokens`（在线真实平均接受长度）、`prefix_cache_hit_rate`（L1 命中率）、`external_prefix_cache_hit_rate`（L3 命中率）、`D_kv`（均值与最忙秩最大值）及 `D_wait`。

---

## 4. 分阶段执行顺序与门控（预计总耗时 ~5–6 小时）

### Stage 0：三系统快速冒烟与 L1 亲和验证（~30 分钟，Go/No-Go 门控）
分别对 `UKV TP4 (2P2D)`、`Base DP8 (A4dp8d)`、`HiSparse DP8 (A4dp8d)` 在 `GLM-5.1` 上运行短窗冒烟（`P32`, `duration=180s`, `grace=120s` + 全链路 QA `19*27=513`）：
- **通过标准**：
  1. 全路由 QA 100% PASS，`0` 客户端错误，`0` 抢占；
  2. UKV 侧逐项日志门控（确保五大优化 100% 生效、无旧环境变量回退）：
     - `PPTokenRing initialized: mode=deferred`（方案 A 默认生效）；
     - D 端日志无 `Humming MoE grids use 77` 及 `DEEPGEMM_RESERVED_SMS` 输出（确认全 78 SM）；
     - `Captured monolithic full-step UKV CUDA graph ... next_n=2`（0 fallback）且 `nvls_multimem=True allgather=True`（BSI + 多 Token DPM + FSG 全生效）；
     - `decode_pp1.log` 确认 PP1 MTP Draft 层走 `BreakableCUDAGraphWrapper`（无 `enforce_eager=True` 回退）；
     - `prefill_dp*.log` 确认 `mc_hit = 100.00%`（`mismatch = 0`）且 L1 前缀命中率显著抬升；
  3. 4 节点 `2.4 TB` MooncakeStore `0` 淘汰；
  4. 三系统 `MTP = 1` 在线平均接受长度一致（约 `1.85–1.95`）。

### Stage 1：主力模型 `GLM-5.1-FP8`（`196K · MTP=1`, 32 卡 `2P2D`）三线扫描
按收益最高、最能区分三系统的并发档位优先推进（每轮 `1800s + 600s` ≈ 45 分钟）：
1. **`P64`（黄金交互档）**：依次运行 `UKV TP4 (r=0.12)` → `Base DP8` → `HiSparse DP8`（共 3 轮，~2.25 小时）；
2. **`P32`（严苛低延迟档）**：依次运行 `UKV TP4 (r=0.12)` → `Base DP8` → `HiSparse DP8`（共 3 轮，~2.25 小时）；
3. **`P96`（高压边界档）**：运行 `UKV TP4 (r=0.12)` vs `HiSparse DP8`（若 `Base DP8` 在 `P64` 已发生严重 `D_wait` 背压与 TTFT 崩塌，则跳过 `Base DP8 P96`）。

### Stage 2：第二模型 `DeepSeek-V3.2`（`160K · MTP=1`, 32 卡 `2P2D`）核心档验证
- 在 **`P64`** 与 **`P96`** 两档运行 `UKV TP4 (r=0.15)` vs `Base DP8` vs `HiSparse DP8`（视 Stage 1 曲线形态决定是否补测 `P32` 或 `Base3 TP4`）。

### Stage 3（进阶可选）：开环泊松到达 + 准入控制保 SLA 验证
- 在 Stage 1 锁定 `GLM-5.1` 满足联合 SLA（`ITL ≤ 25 ms ∧ TTFT p90 ≤ 15 s`）的最优工作点后，针对 `UKV TP4` 与 `HiSparse DP8` 补充一组 **开环 QPS 扫描（Open-Loop Request Rate Sweep）**，并在代理/引擎层配置对应 D 端最大活跃并发门限（保护 ITL 严格不违约），直接测出真实生产限流保护下的最大可持续 QPS 与联合 Goodput。

---

## 5. 归档目录与交付报告

- **原始产物目录**：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128/{glm51,dsv32}/{ukv_tp4,base_dp8,hisparse_dp8}/`
- **最终汇总报告**：`pd_dsv4_run/REPORT_2p2d_32card_agentx_mtp1_sla_eval_20261128.md`
  - 含完整三线稳态指标表（`[900, 1800)s`）：服务端 2D 吞吐、客户端吞吐、ITL（均/p50/p90/p99）、TTFT（均/p50/p90/p95）、三档联合 SLA 达标率与联合 Goodput、`D_run / D_wait / D_kv(均/最忙秩) / P_kv`、L1/L3 命中率与抢占数；
  - 配套绘制 2P2D 在线 **ITL–Throughput** 与 **TTFT–Throughput** 双帕累托对比图，作为扩至 64 卡 `4P4D` 最终论文主实验的直接依据。
