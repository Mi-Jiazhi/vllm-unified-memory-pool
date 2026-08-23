# Unified KV 解码期页访问特性实验报告

**日期**：2026-08-20
**代码分支**：`unified_kv_deepseekV4_flash`（工作区状态，conserve pool 已启用）
**模型**：DeepSeek-V4-Flash-FP8（TP=4，P/D 分离，经 proxy 非流式请求）

---

## 1. 实验设置

| 项 | 值 |
|---|---|
| 并发（batch size） | 16（**16 个互不相同的请求**） |
| 请求来源 | LongBench v2 最短的 16 个条目，prompt 10,250–14,471 tokens |
| 输出 | thinking 模式开启，`max_tokens=1792`，实际共生成 16,024 tokens |
| 模式 | `UNIFIED_KV_CONSERVE_POOL=1`（部分驻留 + warm 所有权转移 + 写回） |
| Warm 预算 | 32 页/层；页大小 = 16 压缩 token（`UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16`） |
| 运行结果 | 16/16 成功、0 故障；steady 94.1 tok/s、peak 138.5 tok/s |
| Trace 规模 | 1,799 个 decode step × 21 个 CSA 层 = 37,779 条记录 |
| 吞吐对照 | 同配置 conserve=0（OFF）时 bs=16 peak 138.5→246.5 tok/s（历史对照） |

**Trace 方法**：在 `flashmla.py` 的 miss 检测点（`_detect_split_and_resolve_local` 返回处，`UNIFIED_KV_MISS_TRACE` 环境变量开启）快照每步每层的 top-k 选中 token index（int32）与 remote mask（uint8）。快照必须在全局槽位解析**之前**做——解析后命中与未命中不可区分。仅 TP rank-0 记录。

**关键范围限定**：miss 检测只存在于 **21 个 CSA 层（compress_ratio=4）**；HCA(ratio-128)/SWA 层在 decode 侧全驻留，不产生 miss。本报告所有结论均针对 CSA 层。

---

## 2. Miss Ratio（条目级）

**定义**：miss 率 = miss 的选中条目数 / 有效选中条目数（token 粒度）。

| 粒度 | 结果 |
|---|---|
| **整体** | **51.66%**（172,419,072 选中 / 89,077,229 miss） |
| 每层 | 38.4%（L42）– 58.6%（L34），层间无明显深度趋势 |
| 按时间 | 开局 ~63% → 中段 ~60% → 尾段 ~36% |
| 每请求 | 42.7%–69.9%（越早进池越高） |

- 开局高是结构性的：warm 预算 32 页/层 vs 每请求压缩后 ~700–900 页，16 并发严重超订阅。
- 尾段下降是负载效应（请求陆续完成），不是策略收敛。

---

## 3. 页粒度统计

**页映射**：页号 = `token_id // 16`。页号空间**每请求独立**（token index 是请求内位置），去重统计按 (请求， 页) 进行，跨请求不能直接并集。

三个口径：

| 口径 | 选中总页数 | Miss 总页数 | Miss ratio |
|---|---|---|---|
| 条目级（不去重） | 172,419,072 | 89,077,229 | 51.66% |
| 事件级去重（Σ 每 (step,层，请求) 唯一页） | 39,653,574 | 27,311,334 | **68.87%** |
| 全程去重（不同 (请求，页)） | 3,278 | 3,005 | **91.67%** |

**要点**：

1. **页级 miss 率 (68.9%) 高于条目级 (51.7%)** —— miss 整页聚集：一个 token miss 意味着同页其它选中 token 大概率也 miss。
2. **全程 91.7% 的选中页至少被 miss 过一次**：每请求选择足迹 168–231 页（16 请求共 3,278 页），几乎全部被 LRU 反复逐出/重取，没有稳定驻留的"核心集"。
3. **工作集**：批内所有请求合计每步每层触摸 950–1,230 个唯一页（每请求平均 ~70 页/步/层）。

---

## 4. 页内密度与按页管理的冗余

**定义**：密度 = 一次访问（一个 (step, 层， 请求) 事件）中该页被选中的 token 数（页容量 16）。

| 集合 | 平均密度 | 页利用率 | 冗余倍数 |
|---|---|---|---|
| 选中 token 所在页 | **4.35** / 16 | 27.2% | **3.68×** |
| miss token 所在页 | **3.26** / 16 | 20.4% | **4.91×** |

密度分布（每页被选中 token 数 k → 页占比）：

```
k=1 : 30.1% (选中) / 36.0% (miss)   ← 三成以上 miss 页只服务 1 个 token
k=2 : 18.2% / 20.6%
k=3 : 11.8% / 12.8%
...单调递减...
k=15:  1.5% / 0.5%
k=16:  4.2% / 0.9%   ← 少数"整页全选中"热区
```

**要点**：

1. **peer fetch 每取回一页平均只用 ~3.3 个 token**，其余 ~12.7 个白搬运（4.91× 冗余）。
2. miss 页系统性比选中页更稀疏（3.26 vs 4.35）：驻留页偏"整页热"，miss 的是散点。
3. 存在 k=16 满页凸起（选中侧 4.2%）：有完全致密的热区，页粒度对它们零浪费。

---

## 5. 页密度的跨时间稳定性

**检验**：按 (层, 请求, 页) 聚合（68,690 页、39.65M 次访问，中位 450 次/页，最多 1,792 次），比较同一页相邻两次访问的密度。

| 指标 | 值 |
|---|---|
| 相邻访问 Pearson r | **0.875** |
| E[下次密度 \| 当前密度区间] | 2.32 / 5.63 / 9.35 / 12.91 / 15.28（当前为 1-4 / 5-8 / 9-12 / 13-15 / 16） |
| 平均密度 ≥8 的页 | **9.7%**（按访问加权 13.0%） |
| 平均密度 ≥12 的页 | 4.7%（访问加权 6.5%） |
| 平均密度 1–4 的页 | 73.4% |
| 稳定稠密页（mean≥8 且 CV≤0.5） | 8.7% 页 / 11.8% 访问 |

**要点**：

1. **密度是页的稳定属性**：条件转移接近恒等（密页持续密、稀页持续稀），可提前分类。
2. 但"好局部性"页只占一成；73% 的页长期密度 1–4。
3. 注意 CV 的解释陷阱：低均值页的 CV 天然放大（均值 2、std 1.2 → CV 0.6），条件期望表是更可靠的稳定性证据。

---

## 6. 页密度的跨层相似性

**检验**：3,278 个 (请求， 页) × 21 层的页平均密度矩阵。

| 指标 | 值 |
|---|---|
| 层间平均 Pearson r | **0.865**（相邻层 0.90–0.955，最远层对 ~0.84） |
| P(某层稠密(≥8) \| 其它层稠密) | **83.4%** |
| 跨层的层均值波动 std | 0.89 |
| 单层内的时间波动 std | 1.94 |

从第一个 CSA 层预测其它层：

| 首层密度 | 页数 | 其它层平均密度 | 其它层也稠密(≥8)概率 |
|---|---|---|---|
| 1–4 | 2,655 | 2.82 | 0.9% |
| 5–8 | 257 | 4.33 | 7.5% |
| 9–12 | 196 | 9.40 | 66% |
| 13–15 | 163 | 11.33 | **84.8%** |
| 16 | 7 | 10.13 | 65% |

**要点**：

1. **密度跨层高度可迁移**：时间波动（1.94）是层间系统差异（0.89）的 2.2 倍——"哪一层"贡献的信息远小于"哪个页"。
2. **一层观测、全层受益**：prefill 时在第一个 CSA 层对每页做一次密度分类，即可指导全部 21 层的驻留/预取策略。

---

## 7. 页内 token 身份的稳定性

**检验**：对 68,215 页做对半实验——偶数次访问统计 16 个槽位的被选频率、选出热 token 集（K=该页密度，平均 4.28），看它覆盖奇数次访问实际选中的比例。完全稳定 → 100%；完全随机 → K/16 ≈ 26.8%。

| 指标 | 值 |
|---|---|
| 热集覆盖率（token 加权） | **69.2%**（随机基线 26.8%，提升 2.58×） |
| 按页中位覆盖率 | 59.6%（p10=42.4%，p90=84.4%） |
| 覆盖率 ≥90% 的页 | **仅 5.6%** |
| 页内最热 token 被选概率（中位） | 0.698 |
| 存在"几乎必选"token (p≥0.9) 的页 | 21.7% |
| 归一化熵（中位） | 0.835（固定集合 ~0.54，均匀 1.0） |

固定缓存粒度 K 的覆盖曲线（token 加权）：

| K（缓存的 token 数） | 覆盖未来选中 | 随机基线 |
|---|---|---|
| 2 | 29.3% | 12.5% |
| 4 | 47.9% | 25.0% |
| 8（半页） | 73.2% | 50.0% |
| 12 | 89.9% | 75.0% |

**要点**：

1. **密度稳定 ≠ 身份稳定**："每页每次选 ~4 个 token"很稳定，但*是哪 4 个*只有中等稳定性。
2. 形态是"偏好子集 + 槽位轮换"（最热 token 在 ~70% 访问中被选），而非固定锁定某几个 token；"page1 一直只访问 token3/token4"式的页只占 ~6%。
3. **token 级子页驻留收益有限**：缓存热集仍有 ~31% 选中落在外面；缓存半页也只覆盖 73%。

---

## 8. 综合结论与设计含义

### 事实链条

1. bs=16 thinking、conserve 模式下，**每步约一半的选中 token 是 miss**（51.7%），且这些 miss 整页聚集（页级 68.9%）。
2. 每请求的全部选择足迹（~200 页）在运行期间**几乎全部**被逐出重取过（91.7%）——工作集远超驻留预算，LRU 持续抖动。
3. 页密度是**稳定**（时间 r=0.875）、**跨层可迁移**（r=0.865）的页属性，但好密度页只占 ~10%。
4. 页内 token **身份**只有中等稳定性（覆盖 69%，仅 6% 的页达到 90%+）。
5. 按页管理的结构性冗余：fetch 侧 4.91×（取 16 用 3.3）。

### 设计建议

| 方向 | 依据 | 预期 |
|---|---|---|
| **按页分类策略**（一层观测全层共享） | §5 密度稳定 + §6 跨层可迁移 | 稳定稠密页（~9%）整页驻留零浪费；稳定稀疏页（~73%）可放弃页粒度 |
| **减小页或对稀疏页细粒度** | §4 fetch 冗余 4.91× | 页 16→8 大致减半传输冗余，代价是页表/元数据翻倍 |
| **token 级补取** | §4 36% miss 页是 singleton | 对 singleton 页有局部收益，但受 §7 身份不稳定限制，不能做固定 token 集预取 |
| **提高稠密页驻留优先级 / 预算再分配** | §5+§6 稠密页可提前识别 | 把 LRU 从"反复逐出整足迹"（§3 91.7%）中解放出来 |
| 不建议：依赖固定 token 集的子页缓存 | §7 覆盖率仅 69% | miss 仍会落到缓存外，收益封顶 |

### 局限

- 单次运行、单一负载（LongBench v2 thinking、bs=16、conserve=1）；数值会随负载变化，但结构性结论（密度稳定/跨层可迁移/身份中等稳定）基于 68k 页、39.65M 次访问的统计，应可泛化。
- 仅 CSA 层有 miss 概念；HCA/SWA 层全驻留。
- rank-0 视角（TP 各 rank 的逻辑页集合一致，结论不受影响）。
- 密度统计基于组级 top-k 集合语义（每 token 每事件计一次）。

---

## 9. 产物与复现

### 数据与结果文件（`pd_dsv4_run/miss_trace_bs16/`）

| 文件 | 内容 |
|---|---|
| `miss_trace.jsonl` + `.bin`（862MB） | 原始 trace：每 step 每层选中 token index + remote mask |
| `throughput.json` / `run.log` | 本次吞吐与运行日志 |
| `analysis/report.json`、`per_step_layer.csv`、`miss_indices.jsonl.gz`（306MB） | 条目级 miss 统计、明细 |
| `analysis_pages/page_report.json`、`per_step_layer_request_pages.csv` | 页粒度统计 |
| `analysis_pages/page_density.json` | 页内密度分布 |
| `analysis_pages/page_locality.json` | 跨时间稳定性 |
| `analysis_pages/page_crosslayer.json` | 跨层相似性（含 21×21 相关矩阵） |
| `analysis_pages/token_identity.json` | token 身份稳定性（含 K 覆盖曲线） |

### 工具链

| 脚本 | 用途 |
|---|---|
| `pd_dsv4_run/decode_throughput_bench.py` | bench 驱动（`UKV_THROUGHPUT_MAX_PROMPT_TOKENS` 扩池到 16 条不同 prompt） |
| `flashmla.py` `_trace_decode_miss`（env `UNIFIED_KV_MISS_TRACE`） | trace 采集钩子（默认零开销，写失败自动禁用） |
| `pd_dsv4_run/analyze_decode_miss_trace.py` | 条目级 miss 分析 |
| `pd_dsv4_run/analyze_decode_miss_pages.py` | 页粒度分析 |
| `pd_dsv4_run/analyze_page_redundancy.py` | 页内密度/冗余分析 |
| `pd_dsv4_run/analyze_page_locality.py` | 跨时间稳定性分析 |
| `pd_dsv4_run/analyze_page_crosslayer.py` | 跨层相似性分析 |
| `pd_dsv4_run/analyze_page_token_identity.py` | token 身份稳定性分析 |

### 复现命令

```bash
# 运行（bs=16 thinking，conserve，miss trace）
UNIFIED_KV_PD_THROUGHPUT=1 UNIFIED_KV_PD_BATCH_SIZES=16 \
UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_STAGING_MAX_DECODE_ROWS=32 \
UNIFIED_KV_PD_PREFILL_EXTRA_ARGS="--gpu-memory-utilization 0.85" \
UNIFIED_KV_MISS_TRACE=$PWD/pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl \
UKV_THROUGHPUT_MAX_TOKENS=1792 UKV_THROUGHPUT_PROMPT_POOL=16 \
UKV_THROUGHPUT_MAX_PROMPT_TOKENS=14480 \
UKV_THROUGHPUT_OUTPUT=$PWD/pd_dsv4_run/miss_trace_bs16/throughput.json \
bash pd_dsv4_run/run_unified_kv_pd_longbench.sh

# 分析（依次）
.vllm/bin/python pd_dsv4_run/analyze_decode_miss_trace.py \
  pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl --output-dir <dir>
.vllm/bin/python pd_dsv4_run/analyze_decode_miss_pages.py \
  pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl --output-dir <dir>
.vllm/bin/python pd_dsv4_run/analyze_page_redundancy.py \
  pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl --output <file>
.vllm/bin/python pd_dsv4_run/analyze_page_locality.py \
  pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl --output <file>
.vllm/bin/python pd_dsv4_run/analyze_page_crosslayer.py \
  pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl --output <file>
.vllm/bin/python pd_dsv4_run/analyze_page_token_identity.py \
  pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl --output <file>
```
