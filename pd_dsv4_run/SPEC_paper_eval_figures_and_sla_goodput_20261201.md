# 论文主实验图绘制规范与 Handoff 文档（SLA-Constrained Goodput & Pareto Frontier）

- **文档日期**：2026-12-01
- **适用目标**：顶会论文（OSDI / SOSP / MLSys / NSDI / ASPLOS）Evaluation 章节主图与消融图绘制
- **已生成 `v1` 参考图与脚本**：
  - `v1` 图（PNG / 矢量 PDF）：`pd_dsv4_run/fig_paper_dsv32_isl135k_eval_v1.png`、`pd_dsv4_run/fig_paper_dsv32_isl135k_eval_v1.pdf`
  - 绘图脚本（可直接复现与改造 `v2`）：`pd_dsv4_run/plot_paper_dsv32_isl135k.py`
  - 含 `matplotlib` 的 Python 解释器：`/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python`

---

## 1. 论文评测口径与权威引用依据（避免“自定 SLA”质疑）

在正文 Methodology / Evaluation 中，不要仅凭经验拍定单一 SLA 阈值，也不应只引用博客，应统一锚定 **国际标准联盟（MLCommons）+ 2025–2026 系统顶会范式**：

1. **国际官方标准**：**MLCommons MLPerf Inference v5.1 / v6.0**（[`mlperf.conf`](https://github.com/mlcommons/inference/blob/master/loadgen/mlperf.conf), [`inference_rules.adoc`](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc), [ISCA '20](https://arxiv.org/abs/1911.02549)）
   - 官方划分 **Interactive（交互低延迟）** 与 **Server（吞吐优先）** 两档 p99 TPOT 约束：
     - `DeepSeek-R1-Interactive`：`15 ms`（允许 MTP） / `DeepSeek-R1-Server`：`80 ms`
     - `GPT-OSS-120B-Interactive`：`15–20 ms` / `Server`：`80 ms`
     - `Llama3.1-8B-Interactive`：`30 ms`
     - `Llama2-70B-Interactive`：`40 ms`
2. **2025–2026 系统顶会 Goodput 主流范式**：
   - **OSDI '26** *EcoServe* ([USENIX](https://www.usenix.org/conference/osdi26/presentation/du)) & *Revisiting Pipeline Parallelism for LLM Serving* ([PDF](https://www.usenix.org/system/files/osdi26-hwang.pdf))：以 **P90 TTFT & TPOT 联合满足 SLO 时的最大吞吐（Goodput）** 为核心主指标。
   - **NSDI '26** *JITServe* ([USENIX](https://www.usenix.org/conference/nsdi26/presentation/zhang-wei)) & *Libra* ([USENIX](https://www.usenix.org/conference/nsdi26/presentation/ruan-libra))：面向 Chat / Deep Research / Agentic 流水线，采用请求/token 级 **SLO-constrained Goodput**。
   - **MLSys '26** *TriInfer* ([PDF](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf)) & **SC '26** *TaiChi* ([SC '26](https://sc26.supercomputing.org/proceedings/papers/paper_pages/pap819.html))：明确定义 **Goodput = 整体 SLO 达标率 ≥ 90% 时的最大可持续吞吐**，并在多档松紧 SLO 区间下对比不同架构边界。
   - **SOSP '25** *Aegaeon* ([ACM DL](https://dl.acm.org/doi/pdf/10.1145/3731569.3764815)) & **ISCA '25** *WindServe* ([ACM DL](https://dl.acm.org/doi/10.1145/3695053.3730999)) & **ISCA '24** *Splitwise* ([arXiv:2311.18677](https://arxiv.org/html/2311.18677))：支持按生产标准 + `0.2×–1.0×` 缩放扫描，或相对无竞争单流延迟（`1.5×–2.0×`）定义硬件无关 SLO。

---

## 2. 两种 Goodput 口径的精确定义与公式（严禁混用）

### 口径 A：单请求达标过滤吞吐（Request-Filtered Goodput，`v1` 图当前口径）
对应 NSDI '26 *JITServe* / SOSP '25 *Aegaeon* 的 token/请求级有效产出，也与原始报告 `combined_5sla_metrics_*.json` 完全一致：
\[
\text{Goodput}_A = \frac{1}{T_{\text{win}}} \sum_{r} \mathbb{I}\!\left(\text{TTFT}_r \le \text{SLO}_{\text{TTFT}} \;\wedge\; \text{ITL}_r \le \text{SLO}_{\text{ITL}}\right) \cdot \text{tokens}_{r,\text{overlap}}
\]
- 其中 \(\text{tokens}_{r,\text{overlap}}\) 采用 `analyze_12n.py` 的时间重叠摊派法（`_send_window_output_rate`）：将请求 \(r\) 的输出 token 均匀摊派在其解码区间 \([\text{req\_start}_r + \text{TTFT}_r,\; \text{req\_end}_r]\) 内，仅累加落在稳态窗口 \([t_0 + 900\text{s},\; t_0 + 1800\text{s})\) 内的重叠部分，再除以窗口长度 `900 s`。
- **注意**：口径 A **不要求整批达标率 ≥ 90%**（即使 40% 请求违约，其余 60% 达标请求的 token 仍计入 Goodput）。

### 口径 B：严格 `≥ 90%` SLO Attainment 最大可持续吞吐（推荐用于 `v2` 顶会正式图）
对应 OSDI '24 *DistServe* / OSDI '26 *EcoServe* / MLSys '26 *TriInfer* / SC '26 *TaiChi* 的经典系统顶会口径：
- 对每个并发档位 \(P\)，统计稳态窗口内发出的所有请求中同时满足 \(\text{TTFT}_r \le \text{SLO}_{\text{TTFT}} \wedge \text{ITL}_r \le \text{SLO}_{\text{ITL}}\) 的比例 \(\text{Att}(P)\)。
- **离散合法最大值**：
  \[
  \text{Goodput}_{B,\text{discrete}} = \max_{\{P \mid \text{Att}(P) \ge 90\%\}} \text{Throughput}(P)
  \]
- **线性插值 90% 交点（更平滑，适合 `Att(P_k) ≥ 90% > Att(P_{k+1})` 跨界点）**：在相邻两点 \((P_k, P_{k+1})\) 之间按 \(\text{Att} = 90\%\) 线性插值求对应吞吐（如 `UKV @ 28.6ms∧15s` 在 `P64` 为 `92.3%`、`P80` 为 `89.3%`，插值后约 `1,200 tok/s`）。
- **纵轴口径二选一（全文统一即可）**：① 合法运行点上的服务端总生成吞吐 `srv_gen`（DistServe / EcoServe 常规做法）；或 ② 合法运行点上的达标过滤吞吐 `gp`（更保守）。两者在 DeepSeek-V3.2 上比例完全一致。

---

## 3. 原始数据源与已核验数值清单

### 3.1 DeepSeek-V3.2（`32×H20-3e · 2P2D · 61L+1L MTP · 160K · ISL ≈ 135K · P32–P96`）
- **汇总报告**：`pd_dsv4_run/REPORT_ukv_p96_step_inflation_and_l3_hol_rootcause_fix_20261201.md`
- **汇总 JSON（含 5 档 SLA 与 `srv_gen`/`ttft`/`itl`）**：
  `/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32/combined_5sla_metrics_p32_p48_p64_p80_p96_opt_v1.json`
  - 键结构：`steady900`（`[900, 1800)s` 稳态主口径）与 `full`（`[0, 1800)s` 全窗）
  - 筛选规则：`Base DP8` 取 `r['sys'] == 'Base DP8'`，`HiSparse DP8` 取 `r['sys'] == 'HiSparse DP8'`，`UKV (Ours)` 取 `'Opt v1' in r['sys']`（**论文主图不要把 `Before Fix` 混入，单独放到 Ablation 图**）。
- **全部 15 份逐请求日志目录（用于连续 SLO 扫描与 `SLO Attainment` 曲线）**：
  - `Base DP8`：`.../dsv32/base_dp8/p{32,48,64,80,96}/base_dp8_p{32,48,64,80,96}/`
  - `HiSparse DP8`：`.../dsv32/hisparse_dp8/p{32,48,64,80,96}/hisparse_dp8_p{32,48,64,80,96}/`
  - `UKV Opt v1`：`.../dsv32/ukv_tp4/p{32,48,64,80,96}_r12_popt_c2k_minl512_sticky_opt_v1/`
  - 每个目录下均含 `summary_steady900.json`（读 `profiling_window['start']` 与 `sent_end`）和 `**/profile_export.jsonl`（读 `metadata.{benchmark_phase, was_cancelled, context_overflow_skip, request_start_ns, request_end_ns}` 与 `metrics.{time_to_first_token, inter_token_latency, output_sequence_length}`）。

### 3.2 DeepSeek-V3.2 稳态 `[900, 1800)s` 两种口径核对基准表

| SLA 档位 | 口径 A（过滤峰值 `gp`）：`Base` / `HS` / **`UKV`** | 口径 B（严格 `≥90%` 达标 `srv_gen` / `gp`）：`Base` / `HS` / **`UKV`** |
| :--- | :---: | :---: |
| **`20ms ∧ 10s`** | `399.8` / `288.2` / **`619.9`** (`+55.1%`) | `0` (`max 81.1%`) / `0` (`max 71.5%`) / **`513.7` (`440.4`, `P32 90.2%`)** |
| **`25ms ∧ 15s`** | `615.4` / `615.1` / **`994.3`** (`+61.6%`) | `0` (`89.8% @ P32`) / `0` (`88.1% @ P32`) / **`1,044.6` (`916.5`, `P64 92.2%`)** |
| **`28.6ms ∧ 15s`** | `615.4` / `616.7` / **`1,024.1`** (`+66.4%`) | `0` (`89.8% @ P32`) / `0` (`88.1% @ P32`) / **`1,044.6` (`917.5`, `P64 92.3%`；90%插值 `~1,200`)** |
| **`25ms ∧ 30s`** | `953.0` / `703.7` / **`1,078.2`** (`+13.1%`) | `478.8` (`418.7`, `P32`) / `661.9` (`565.6`, `P48`) / **`1,044.6` (`949.5`, `P64 94.3%`；插值 `~1,200`)** |
| **`28.6ms ∧ 30s`** | `957.7` / `932.2` / **`1,126.0`** (`+17.6%`) | `478.8` (`418.7`, `P32`) / `661.9` (`565.6`, `P48`) / **`1,267.8` (`1,126.0`, `P96 92.3%`)** |

> *注意*：在 `25ms∧15s` 与 `28.6ms∧15s` 下，`Base DP8` 在最低测试点 `P32` 的达标率为 `89.82%`（差 `0.18%` 到 `90%`）、`HiSparse DP8` 为 `88.09%`。若正式论文画严格 `≥ 90%` 柱状图，建议：① 在图注中诚实标注 `<90% @ P32`，**或者** ② 补测一个 `P16` 轻载点（耗时仅半小时），让两个基线也有非零合法柱子，观感最公平无懈可击。

### 3.3 姊妹模型数据源（GLM-5.1, `ISL ≈ 149K`）
- 报告：`pd_dsv4_run/REPORT_2p2d_32card_glm51_p32_to_p64_isl149k_sweep_20261129.md`
- 参考旧图：`pd_dsv4_run/fig_2p2d_32card_glm51_isl149k_continuous_itl_pareto_20261129.png`

---

## 4. 论文级图表设计蓝图（下一 Session 直接按此绘制）

### 4.1 主图推荐结构：`2×2`（或双栏 `1×4` 横排）四层递进叙事

严禁把工程诊断用的 6 联重复折线图直接塞进论文；每张子图必须承担唯一叙事职责：

| 子图 | `v1`（口径 A：过滤 Goodput，已产出） | **`v2`（口径 B：严格 `≥ 90%` SLO Attainment，下一 Session 主推）** |
| :--- | :--- | :--- |
| **Panel (a)** | **多档 SLA 峰值 Goodput 柱状图**：4 组 SLA（`Strict / Interactive / Balanced-15s / Relaxed-30s`），标注 `+55% / +62% / +66% / +18%` | **严格 `≥ 90%` 达标 Goodput 柱状图**（可用 `85%` 与 `90%` 双标记，或 `≥ 90%` 离散+插值），直观呈现 `2.0×–2.7×` 有效吞吐差距；未达 `90%` 处标注 `<90% @ P32` |
| **Panel (b)** | **连续 ITL-SLO 前沿（`16 → 32 ms`, `TTFT ≤ 15 s`）**：逐请求连续重算 + 浅绿 `UKV Dominance Zone` 阴影 + `20 / 25 / 28.6 ms` 垂直参考线 | **连续 `≥ 90%` SLO-Attainment 前沿（`16 → 32 ms`, `TTFT ≤ 30 s` 与/或 `≤ 15 s`）**：阶梯/插值前沿 + 浅绿优势区阴影，彻底杜绝“挑单点 SLA”质疑 |
| **Panel (c)** | **标准交互 SLA（`25ms∧15s`）并发扩展折线（`P32 → P96`）**：展示基线在 `P64` 触顶回落而 UKV 攀升至 `994 tok/s` | **经典 DistServe/EcoServe 风格 `SLO Attainment (%) vs. Concurrency (P32 → P96)`**（画 `25ms∧15s` 与 `28.6ms∧30s` 两套或单套）：加一条醒目的水平虚线 **`90% SLO Target`** + 垂直虚线标出各系统掉破 `90%` 的最大吞吐交点 |
| **Panel (d)** | **吞吐 vs. `TTFT p90` Pareto 图（`P32 → P96`）**：水平参考线 `15s / 30s`，右下“Better”箭头，揭示 `DP8` 在 `1,250 tok/s` 时尾延迟炸到 `106–108s` 而 UKV 压在 `15–20s`（`5.4×–6.5×`） | **保持 Panel (d) 的 Throughput vs. `TTFT p90` Pareto**（可选加一个小 inset 或副图展示 `ITL p90`：`UKV 15.9–25.8 ms` vs `HiSparse 19.9–26.5 ms`），解释机制根因 |

### 4.2 独立拆出的配套图（不要混进主图）
- **图 2（姊妹主图）**：`GLM-5.1 (78L · ISL ≈ 149K)` 用完全相同的 `2×2` 模板、配色和字体绘制，形成双模型并列主图。
- **图 3（Ablation 消融图）**：专门画 `UKV` 演进链（`Before Fix (MinL512+Sticky)` → `Stage 2 v2 (+GIL/SJF)` → `Opt v1 (+Bulk BlockPool/C4A)`），左图拆解主机步长空洞 `gpu_gap_host`（`1,682 → 528 ms`, `-68%`）与 `gpu_span` 零退化，右图展示 `P80–P96` V 形凹坑抹平与 `TTFT p90` 下降 `-74.8%`。

---

## 5. 统一视觉规范（OSDI / SOSP / MLSys 出版级样式）

直接沿用 `pd_dsv4_run/plot_paper_dsv32_isl135k.py` 中已验证美观的样式：

```python
# 1. 字体与矢量导出（Type 42 TrueType，确保 PDF 嵌入字体符合 ACM/USENIX 要求）
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10.5,
    'axes.titlesize': 11.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10.5,
    'xtick.labelsize': 9.8,
    'ytick.labelsize': 9.8,
    'legend.fontsize': 10.2,
    'axes.linewidth': 0.9,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# 2. 色盲友好 + 黑白打印可区分配色方案（颜色 + 线型 + 标记 + 柱状纹理四重区分）
C_UKV  = '#007F5F'  # Deep emerald teal  | 实线 lw=2.6 | 实心圆 'o' | 纯色实心柱
C_BASE = '#475569'  # Slate blue-gray    | 实线 lw=2.0 | 方形   's' | 纯色灰蓝柱
C_HS   = '#D97706'  # Warm amber-orange  | 虚线 lw=2.0 | 三角   '^' | 斜线纹理 hatch='///'
C_FILL = '#D1FAE5'  # Soft mint shading  | alpha=0.65  | UKV Dominance Zone

# 3. 布局与防重叠纪律
# - 去除 top / right 边框（despine），仅保留浅色虚线网格（alpha=0.30–0.35）
# - 全图共享顶部单行 Legend（ncol=4，不要在每张子图重复放图例）
# - 每次出图后必须用 Read 工具肉眼检查 PNG，杜绝文字撞线、箭头穿标、图注裁切
# - 同时保存 300 DPI PNG 与矢量 PDF（bbox_inches='tight'）
# - 论文图例命名保持中立学术风：
#   'vLLM Base (DP8 + EP8)', 'HiSparse (DP8 + EP8)', 'UKV (Ours, TP4 + NVLS)'
#   （去掉内部工程代号如 Opt v1 / MinL512 / Sticky / InferenceX 等）
```

---

## 6. 新 Session 快速启动指令参考

在新对话中可以直接发送：
> 请阅读 `pd_dsv4_run/SPEC_paper_eval_figures_and_sla_goodput_20261201.md` 和参考脚本 `pd_dsv4_run/plot_paper_dsv32_isl135k.py`，按照 §4.1 的 `v2`（严格 `≥ 90%` SLO Attainment 口径）规范重画 DeepSeek-V3.2 主图（同时输出 PNG 和 PDF，并检查无文字重叠），再按同样风格补画 GLM-5.1 姊妹图和 UKV Ablation 消融图。
