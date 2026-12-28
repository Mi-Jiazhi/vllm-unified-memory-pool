# Unified KV P 端优化（二）：PP 气泡、P 的 GPU，以及 D 侧抢占修复（2026-11-09）

接 `RESULTS_ukv_p_side_opt_20261109.md` §0.2 / §5。机器：太极 8b1d89cc（组 R，r0–r3 四对，64 张 H20）。
单对 p64 burst，DUR 1800 / GRACE 300，比较客户端窗口 [300, 1800) s（第 5–30 分钟）；对照为同轮并行的两次
（`q1b_r2` 诊断树对照 516.6 tok/s、`q1_r0` 带 profiler 516.3 tok/s）。判定阈值 3%。

## 0. 结论

**64 卡 4 对 p256（与上一份文档同口径，15–45 min）：输出 tok/s 2,126 → 3,087（+45%；相对最初基线 2,071 +49%），req/s
2.30 → 3.42（+49%），TTFT 103 → 44 s；首次超过原生同布局（3,018）。ITL 25.0 → 33.7 ms（P 变快后 D 并发上升）。**
来自 P 的两项改动（Humming W4A8 MoE + TP 切分 MoE），外加一个非阻塞 PP metadata（单独有效、叠加后在波动内）。

1. **P 的 GPU：前向内部不空闲；满步每 token 的 GPU 时间在测量阶段并不比 warmup 高**（torch profiler，stage 0 满步
   211–226 µs/token）。"测量阶段 0.25 ms/token"来自不满的步（每次前向约 240 ms 与 token 数无关的固定开销）和长上下文位置
   （attention + indexer 随位置增长）。kernel 构成：Marlin W4A16 MoE 46%，稠密 FP8 GEMM 16%，attention + indexer 13–27%，
   TP all-reduce 11%。
   - **EP 专家负载倾斜占 P kernel 时间 9.4%**（all-reduce 等最慢 rank；372/372 次最晚到的就是该层 MoE 最长的 rank，逐层
     倾斜中位 38%）。P 改 TP 切分 MoE（`UKV_P_NO_EP=1`，同 D）：单对输出 tok/s **+11.4%**、TTFT −15%。
   - **MoE 换 Humming W4A8（与 D 同后端，H20 的 FP8 是 FP16 的 2 倍）**：warmup 满步 −37%、P tok/s +58%；单对输出 tok/s
     **+39%**、req/s +46%、TTFT 减半（含 TP MoE 与非阻塞 metadata）。数值从 W4A16 变为 W4A8（D 早已如此），smoke 通过，
     上线前建议做质量评测。
2. **PP 气泡**：引擎周转在"在飞批次 3"下已藏住；剩下的是 stage 0 同步发 metadata 时等 stage 1。非阻塞 metadata 单独
   **+7.8%**（相对两次并行对照；相对上一份的对照 +4.9%），叠在 TP MoE 上不再加分（两者都在减少 stage 0 的停顿）。更深的
   解耦（`VLLM_PP_MAX_PENDING_SENDS=2` + 4 在飞）步间隔 1.64 → 1.24 s 但空步 2.3 倍，吞吐不变——被第 3 条吃掉。
3. **"前向之间空闲"的根因是 P 的 KV 被在飞 chunk 的瞬时槽位占满**（更正上一份"P 不是 KV 受限"）。DeepSeek V4 的
   compressor state（C4：4 token/块，C128：8 token/块）给 chunk 的每个 token 写状态，一个计算 token 瞬时 1.9 块（≈570 KB），
   存储一个前缀 token 只要 0.02 块；8K chunk 要池子的 22%，3 个在飞批次最多 2/3。测量阶段 71% 的时间空闲块 < 8K，已加载
   请求的 8K chunk（15.2K 块）放不下就被跳过，于是不满步 / 空步。加 KV、挪冷页、KV 感知切分（`UNIFIED_KV_FIT_CHUNKS_TO_KV`，
   三次 +3.8 / −3.5 / +5.8%）都只在边际上。Humming 之后这是 P 侧最大的剩余杠杆：测量阶段 P 只跑出 warmup 的 56%、空步 32%。
   根治需要 compressor 只为 chunk 尾部窗口写状态（改 kernel 与 KV spec），本轮未做。
4. **D 侧抢占 bug 已在新分支 `ukv-d-preempt-resubmit` 修复**（调度器以 `abort / "ukv_preempted"` 结束、proxy 经 P 接续、
   流式结束块修复）：强制抢占 18 次、常驻比例 0.6 自然抢占 5 次与 20 次、4 对 p256 57 次——D 0 崩溃、0 次 warm 页数不符；
   接续命中 store、只算已生成部分；逐 token 差异不超过系统自身的两遍差异。常驻比例 0.6 不提吞吐（+4.0% / −2.4%），ITL 更高。

## 1. 原理

- **流水线的步长 = max(各 stage 的 GPU 时间, 生产者能多快喂进下一批)**。同步调度、在飞批次 = k 时，引擎周转
  每 k 步暴露一次；在飞批次 > k 时被藏住，但 stage 间的点对点发送若是阻塞的，前一级最多领先后一级一个批次，
  相邻两批大小不同时（满步后接半步）前一级要等后一级做完大批。
- **固定开销与批大小**：MoE 的专家 GEMM 在小批上按专家权重/tile 计费，每次前向有与 token 数无关的固定成本；
  批越不满，每 token 成本越高。保持步满比任何单 kernel 优化都重要。
- **集合通信的时间里包含等待**：all-reduce kernel 的时长 = 等最慢 rank 到达 + 传输。用"同一次集合在各 rank
  上的最短时长"近似传输，其余就是负载不均。EP 下每个 rank 只算自己的专家，路由倾斜直接变成等待；TP 切分
  专家（每个 rank 算所有专家的 1/4 宽度）FLOPs 与权重字节都相同，但负载天然均衡。
- **KV 准入要看瞬时峰值而不只是常驻量**：滑动窗口类缓存（SWA、压缩器的部分状态）常驻只需窗口大小，但一个
  chunk 计算时要为 chunk 内每个 token 写槽位；这些槽位在该步输出回来之前不能释放。流水线越深，被钉住的瞬时
  槽位越多（≈ 在飞批次 × 每批 token × 每 token 瞬时块数）。
- **抢占在跨节点状态下必须走"结束"语义**：被抢占请求的远端状态（静态 warm 契约、对端行表、P 上的冷页）无法
  在原地重放；有序结束再从源头（P + store）重建是最成熟的路径。

## 2. P 的 GPU：剖析

### 2.1 方法

- torch profiler（`--profiler-config`，`prof_capture.sh` 经 P 的 `/start_profile` 抓 12 个 worker 步）：warmup +12 / +24 min、
  测量 +8 / +18 min，8 个 rank 全抓（`runs/q1_r0_prof/`）。`ctb/torch_steps.py` 按 worker 的
  `execute_context_<n>(<tokens>)` 注解切步，kernel 经 correlation id 归到发起它的步（runtime **和 driver** launch——
  Triton / CuTe DSL kernel 走 driver API，只看 runtime 会漏掉 1/3 的 kernel，误判成"前向内 35% 空闲"）。
- `ctb/tp_skew.py`：同一 stage 4 个 TP rank 的第 k 次 all-reduce 是同一次集合；各 rank 最短时长 ≈ 传输，其余为等待。

### 2.2 每 token 的 GPU 时间（stage 0，TP0，满 8192 token 步）

| | warmup +12 min | 测量 +18 min |
| --- | ---: | ---: |
| busy / span（µs/token） | 225.1 / 226.0 | 211.5 / 215.0 |
| Marlin W4A16 MoE | 104.1 | 104.2 |
| 稠密 FP8 GEMM（DeepGEMM / nvjet） | 36.3 | 36.1 |
| sparse attention | 30.4 | 25.5 |
| TP all-reduce（含等待） | 25.4 | 25.0 |
| indexer（fp8_mqa_logits + topk） | 16.7 | 8.4 |
| norm / quant / act / 其它 | 12.1 | 12.1 |

- 前向内 GPU 不空闲（busy ≈ span）。两次抓到的都是"单请求从 0 开始算长 prompt"的满步；attention 和 indexer 随
  位置增长（同一请求单步 indexer 16 → 226 ms、attention 177 → 290 ms；+8 min 那次在约 200K 位置上两者各约 360 ms）。
- 不满的步：822 token 的步 410 ms（499 µs/token）。按两点拟合，每次前向 MoE ≈ 212 ms + 0.078 ms/token、稠密 GEMM ≈
  18 ms + 0.034 ms/token：**每次前向约 240 ms 固定开销**，满步占 14%，3.3K token 的步占约 30%。

### 2.3 EP 负载倾斜

| （warmup 12 步，stage 0） | tp0 | tp1 | tp2 | tp3 |
| --- | ---: | ---: | ---: | ---: |
| all-reduce 总时长 / 其中等待（ms） | 2,493 / 2,081 | 2,457 / 2,045 | 2,398 / 1,986 | 2,656 / 2,244 |
| Marlin 总时长（ms） | 10,141 | 10,063 | 10,152 | 9,873 |

传输（4 rank 最短）545 µs/次；MoE 结束处的 all-reduce 平均每 rank 等 5.5 ms，其它 all-reduce 0.13 ms。
各 rank 的 Marlin 总量相近，但逐层倾斜（(max−min)/mean 中位 38%，p90 56%），且 372/372 次最晚到的都是该层 Marlin
最长的 rank——路由倾斜而不是通信慢。stage 1 每步比 stage 0 快约 6%（31 层 vs 30 层 + MTP），warmup 下 stage 1
忙碌 91.6%（stage 0 98.6%）。

## 3. 结果（3.1–3.3 单对 p64，[300, 1800) s；3.4 四对 p256）

### 3.1 各项单独

| 运行 | 改动（P 侧） | 输出 tok/s | 相对对照 | req/s | TTFT | ITL | P tok/s | 步间隔 | 满/不满/空步 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `q1b_r2` | 对照（诊断树） | 516.6 | — | 0.549 | 87.5 s | 25.7 | 3,225 | 1.64 s | 470 / 288 / 153 |
| `q1_r0` | 对照（+profiler） | 516.3 | — | 0.548 | 87.6 s | 25.5 | 3,210 | 1.59 s | 460 / 318 / 162 |
| `q1_r1` | 非阻塞 metadata | **556.8** | **+7.8%** | 0.594 | 78.6 s | 26.6 | 3,286 | 1.47 s | 459 / 352 / 209 |
| `q1b_r3` | + 2 待发送 + 4 在飞 | 517.4 | +0.2% | 0.552 | 85.7 s | 26.7 | 3,253 | 1.24 s | 457 / 390 / 359 |
| `q2_r2` | TP 切分 MoE | **575.5** | **+11.4%** | 0.619 | 74.6 s | 26.8 | 3,356 | 1.36 s | 466 / 376 / 261 |
| `q3_r1` | KV 感知 chunk | 536.2 | +3.8% | 0.563 | 85.0 s | 25.7 | 3,208 | 1.72 s | 375 / 408 / 89 |
| `q3_r0` | 非阻塞 metadata + KV 感知 chunk | 537.2 | −3.5%（对 `q1_r1`） | 0.569 | 83.0 s | 26.1 | 3,283 | 1.67 s | 395 / 418 / 85 |
| `q2_r3` | 常驻比例 0.6（D 修复树） | 537.2 | +4.0% | 0.570 | 81.0 s | 27.9 | 3,220 | 1.69 s | 470 / 284 / 135 |

（上一份文档的对照 `po4_px` 同窗口 530.9 tok/s；三次对照 516–531，差 3%。）

- TP 切分 MoE 的 warmup（同一批 seeded 请求，第 2–10 分钟）：满步间隔 1.851 → 1.705 s（−7.9%），stage 0 每次前向
  GPU 1,848 → 1,654 ms（−10.5%），P tok/s 4,400 → 4,767（+8.3%）；stage 1 忙碌 91.6% → 94.4%。
- KV 感知 chunk：空步 153 → 89、不满步从 3.4K 涨到 4.2K token，但步也变长，P 计算速率不变（3,208 vs 3,225）：
  在飞 chunk 钉住的瞬时 KV 总量才是上限，切分只是把它重新分配。叠加在非阻塞 metadata 上反而 −3.5%（在波动边缘）。
  **不建议开**。

### 3.2 为什么步不满：P 的 KV 被在飞 chunk 的瞬时槽位占住

`q1b_r2`（`UNIFIED_KV_KV_CENSUS_EVERY=20`，[300, 1800) s，45 次普查；池子 70,677 块，每块 299,520 B）：

| 空闲块 | 次数 | 空闲 | running | 冷页（D decode 中） | 等 warm release | 加载中 | 已加载 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 8K | 32（71%） | 3,593 | 23,940（34%） | 17,633（25%） | 9,519（13%） | 8,333（12%） | 5,364（8%） |
| ≥ 8K | 13 | 19,140 | 25,202（36%） | 9,791（14%） | 5,872（8%） | 4,658（7%） | 3,192（5%） |

准入失败（每次 `schedule()` 记每类第一个）：

| 类型 | 次数 | chunk token（p50） | 需要块（p50） | 每 token 块 | 当时空闲（p50） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 已加载请求的计算 | 317 | 8,035 | 15,236 | 1.90 | 5,252 |
| 新 prompt 的计算 | 99 | 4,621 | 8,768 | 1.90 | 4,256 |
| store 加载（前缀 120K token） | 452 | 0 | 2,432 | 0.02 / 前缀 token | 1,872 |

每个计算 token 1.9 块的构成（`UNIFIED_KV_ALLOC_TRACE` 的 48 个 KV 组；bundle 内取 max）：C4 compressor state
（4 token/块，5 组）1.25 块，C128 compressor state（8 token/块，4 组）0.5 块，SWA（64 token/块）0.125 块，full attention
0.02 块——**compressor state 占 92%**。这些都是滑动窗口 spec（窗口 8 / 128），常驻只要窗口，但 chunk 内每个 token 的
部分状态都要写进缓存（`save_partial_states` 每 token 一个 program），压缩 kernel 再从缓存读回；槽位要到该步输出回来、
下一次 `allocate_slots` / 请求结束时才按窗口释放。于是一个 8K chunk 瞬时约 4.7 GB，3 个在飞批次最多约 14 GB（池子
21.2 GB）。另外 `scheduler_reserve_full_isl` 对每次准入按 `window − 1 + max_num_batched_tokens` 收取这类槽位，
剩余计算只有 5K 的请求也要按 8K 算。

推论：在飞批次越多，可承载的每步 token 越少（2 待发送 + 4 在飞的 `q1b_r3`：空步 2.3 倍）；加显存（0.94）、
挪冷页（比例 0.5/0.6）、KV 感知切分都只在边际上起作用。真正的杠杆是让 compressor 只为每个请求 chunk 末尾的
窗口写状态（chunk 内的完整分组直接从激活压缩），把计算 token 的瞬时成本从 1.9 块降到约 0.15 块——这需要改
compressor 的状态写入与压缩 kernel 及其 KV spec，本轮未做。

### 3.3 组合

| 运行 | 改动（P 侧） | 输出 tok/s | 相对对照 | req/s | TTFT | ITL | P tok/s | 步间隔 | 满/不满/空步 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `q4_r2` | 非阻塞 metadata + TP MoE | 564.8 | +9.3% | 0.604 | 75.6 s | 26.9 | 3,339 | 1.39 s | 473 / 364 / 239 |
| `q5_r1` | + KV 感知 chunk | 597.5 | +15.7% | 0.639 | 70.1 s | 27.3 | 3,492 | 1.51 s | 381 / 504 / 106 |
| `q5_r0` | + 常驻比例 0.6（`qd1`，接续 proxy） | 583.4 | +12.9% | 0.627 | 70.8 s | 31.6 | 3,416 | 1.63 s | 408 / 429 / 81 |
| `q4_r3` | 非阻塞 metadata + TP MoE + **Humming W4A8 MoE** | **720.2** | **+39.4%** | **0.800** | **44.9 s** | 32.0 | **4,208** | 0.86 s | 542 / 630 / 576 |

- **Humming W4A8 MoE（与 D 相同的后端，激活 FP8，H20 的 FP8 张量核是 FP16 的 2 倍）是本轮最大的单项**：warmup 满步
  1.705 → 1.068 s（−37%），stage 0 每次前向 1,714 → 1,034 ms，P tok/s 4,767 → 7,517（+58%）；测量阶段输出 tok/s +39%、
  req/s +46%、TTFT 减半，0 错误，smoke 三项通过。代价是 ITL 25.7 → 32.0 ms：P 供给变快后 D 的并发变大，D 成了更紧的一侧。
  测量阶段 P 只跑到 4,208 tok/s（warmup 7,517）、空步 576：第 3.2 节的瞬时 KV 上限在更快的步上更早到达——**compressor
  state 的瞬时槽位现在是 P 侧最大的剩余杠杆**。
- 非阻塞 metadata 叠在 TP MoE 上不再有增益（564.8 vs 575.5，−1.9%）：两者都在减少 stage 0 的停顿（TP MoE 去掉了层内
  等最慢 rank 的时间，也就减小了相邻步的时长差），收益重叠。
- KV 感知 chunk 三次比较 +3.8% / −3.5% / +5.8%，方向不一致，在波动内。
- 常驻比例 0.6 在这套配置上 −2.4%（波动内）、ITL +16%；D 修复使它可用（20 次自然抢占、20 次接续、0 错误），但不提吞吐。

### 3.4 4 对 p256（64 卡，2,700 s + 600 s grace，与上一份文档同口径）

`ukvbopt2_p256`：组 R 四对，树 `qd1`，`common_mtp_burst_opt2.env`（= `common_mtp_burst_opt.env` + 非阻塞 metadata + TP 切分 Humming
W4A8 MoE），接续 proxy，常驻比例 0.4。

| 窗口 | 基线 `ukvb_p256` | 上一轮优化 `ukvbopt_p256` | 本轮 `ukvbopt2_p256` | 相对基线 | 相对上一轮 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15–45 min 输出 tok/s | 2,070.9 | 2,126.2 | **3,086.5** | **+49.0%** | **+45.2%** |
| 15–45 min req/s | 2.171 | 2.301 | **3.421** | +57.6% | +48.7% |
| 15–45 min TTFT | 113.3 s | 103.1 s | **43.8 s** | −61% | −58% |
| 15–45 min ITL | 24.2 ms | 25.0 ms | 33.7 ms | +39% | +35% |
| 15–30 min 输出 tok/s | 2,107.1 | 2,211.4 | 2,992.6 | +42.0% | +35.3% |

- 交接文档里原生 E8m 同布局 p256 为 3,018 tok/s：**Unified KV 第一次超过原生**。warmup（247 个首轮请求）18.5 min 跑完（上一轮约 30 min）。
- D 以"抢占→结束"处理了 57 次（r3 一对 48 次），proxy 接续 52 次、0 次接续失败、9 次接续中再被抢占、1 个请求用完 3 次上限；
  0 次 `Static warm handoff logical page count mismatch`，D 无崩溃。
- 客户端错误 4 / 6,158（基线两次各 1 个 500）：其中 2 个是 D 在 **0 个输出 token** 时就被结束——vLLM 的流式 chat/completion
  对"没有文本、没有 token、之前也没出过 token"的输出直接跳过（为 chunked prefill 设计），于是结束块（带 `stop_reason`）没发出来，
  proxy 看不到标记、没接续，客户端收到空流。运行后已修（`ffd4f5d727`：仅在 `finish_reason` 未设时跳过；单测在修复前失败、
  修复后通过）。另 2 个 D 正常解码、无抢占、未经接续，原因未查明（D 日志里只有每个请求都有的 MTP 告警），列为后续。

## 4. D 侧抢占修复（分支 `ukv-d-preempt-resubmit`，`/dockerdata/wt-ukv-dpreempt`）

按 `PLAN_ukv_d_preempt_resubmit_to_p.md` 实现，基于 `000e118b90`：

| 提交 | 内容 |
| --- | --- |
| `6dcd11118e` | 把各机部署的 `scripts3m/ukv_pair_proxy.py` 原样纳入 `pd_dsv4_run/ukv_preempt_resubmit/`，后续改动可看 diff |
| `d86b3c47e1` | 调度器：consumer 上持有交接的请求在两个抢占点（运行队列分配失败的抢占循环、空转时驱逐已加载请求）改为 `FINISHED_ABORTED` + `stop_reason="ukv_preempted"` 结束，走正常结束路径（P 的 terminal、写回退役、静态 warm 契约随之清理）；error 输出补 `stop_reason`；结束的 victim 若没立刻还块（在飞步的延迟释放），本次分配不再继续结束别的请求，且本步不准入等待请求（与抢占后一致）；`UNIFIED_KV_PREEMPT_RESUBMIT`（consumer，默认开）、`UNIFIED_KV_DEBUG_PREEMPT_EVERY=N`（测试用）。单测 6 个 |
| `67cc603418` | proxy：流式请求的 D 腿加 `return_token_ids`；见到标记后把 `prompt_token_ids + 已生成 token_ids` 以 `/v1/completions` 发给同一对的 P（`max_tokens=1`）与 D，拼进客户端的流（同 id/created/model；思考结束 token 的 id 取自 D 的 `/tokenize`，之前算 reasoning、之后算 content；`max_tokens`/`min_tokens` 扣减、采样字段照抄；一个 usage、一个 `[DONE]`）；最多 `--ukv-max-resubmits`（默认 3）次，超限发 abort；客户端没要的 token id 不转发。单测 8 个（假 P/D） |
| `62ac7e86b7` | proxy 按 `b"\n"` 切 SSE：httpx 的 `aiter_lines()` 还会在 U+2028/U+2029/`\x85` 处断行，而 JSON 不转义它们（常驻比例 0.6 那次 855 个请求里 1 个因此断流） |
| `ffd4f5d727` | 流式 chat / completion：在第一个 token 之前就结束的请求（如 0 token 时被 D 结束）也发结束块（之前被"chunked prefill 空块"分支吞掉，4 对 p256 里 2 个请求因此空流）。单测 1 个 |

P 侧分支上的组合（`ukv-p-opt-dfix-combo`，`/dockerdata/wt-ukv-combo`，= `ukv-p-profile` + 挑入的 `79ac245c00`（调度器）与
`c9b352d72b`（流式结束块））。

**为什么正常结束够用**：被结束的 abort 请求不走 archive（只对 STOPPED / LENGTH_CAPPED），块经延迟释放在 1–2 个在飞步后
回池；原来的抢占在 PP + 异步调度下所有运行请求都有在飞步、块全是延迟释放，重试分配会一路抢占到底——新逻辑每次分配
最多结束一个。

验证：

- 单测：新增调度器 6 个、proxy 8 个、流式结束块 1 个，全部通过（结束块的测试在修复前失败）；`tests/v1/core/test_scheduler.py`、`test_async_scheduler.py`、`test_v1_pp_decode_cadence.py`、
  `test_deferred_block_free.py`、`tests/v1/unified_kv/` 与基线树失败集合完全一致（116 个既有离线失败）。
- 强制抢占（`q2_r1`，`UNIFIED_KV_DEBUG_PREEMPT_EVERY=400`，24 个贪心请求、并发 1、600 token）：D 结束 18 次，0 崩溃、
  0 错误（关停时的 `native writeback close requires verified remote stop` 在不抢占的对照里同样有 8 条，是既有关停噪声）；
  24 个请求都以 stop/length 正常结束、usage 正确；13 个请求被接续（共 17 次，含同一请求两次）。接续请求在 P 上 store
  命中原 prompt（例如 53,314 token 的接续：ext 52,736、只算 578）。逐 token：与不抢占对照完全一致 6/24，而对照自己的
  两遍之间也只有 5/24（第二遍命中缓存、chunk 边界不同，贪心输出在前 7–25 token 就分叉）——抢占没有带来超出系统固有
  非确定性的差异；接续 prompt 的 token 精确性由构造保证、由单测覆盖。
- 自然抢占（`q2_r3`，常驻比例 0.6 + 当前最优 P 配置，p64 burst 全程）：此前 3/3 崩溃，本次 D 抢占 5 次、5 次接续全部
  成功、0 次 `Static warm handoff logical page count mismatch`，运行正常结束。吞吐 +4.0%、TTFT −7.4%，ITL +8.6%
  （D 常驻更多页）。代价：接续在 P 上排队（P 腿中位 25 s，与正常请求同排）；计划 §1.4 的 P 优先级可以去掉这段停顿。

## 5. 改动与分支（均未 push）

**P 侧**：`ukv-p-profile`（`/dockerdata/wt-ukv-pprof`），在 `000e118b90` 之上：

| 提交 | 内容 | 开关 / 默认 |
| --- | --- | --- |
| `e4992f139e` | 诊断：`ukvsched` 带每类第一个准入失败的每池需要/空闲/预留块；`UNIFIED_KV_KV_CENSUS_EVERY=N` 打 KV 普查 | `UNIFIED_KV_REQ_TRACE` 下 |
| `fbb8f3c40f` | `VLLM_PP_MAX_PENDING_SENDS`：stage 可保留 N 步待完成的发送（metadata 需配合 `VLLM_PP_ASYNC_METADATA`） | 默认 1（不变）；不建议开 |
| `38c71fd5c3` | `UNIFIED_KV_FIT_CHUNKS_TO_KV`：prefill chunk 放不下时切成放得下的最大 chunk（≥256、64 对齐），等待请求不做 full-sequence 检查，运行请求先切再抢占。单测 4 个 | 默认关；不建议开 |

非代码改动（`scripts3m/`，已同步到 8 台）：`start_3m.sh` 新增 `UKV_P_NO_EP=1`（P 去掉 `--enable-expert-parallel`，同 D 的
`UKV_D_NO_EP`）；`run_pairs.py --front-proxy`；`dfix_e2e.py`、`ukv_pair_proxy_rs.py`；mode env
`common_pprof_hstbq3pcla4{prof,amd,diag,dec,noep,fit,amdfit,amdnoep,amdfitnoep,amdnoephum,amdfitnoepr06}.env`、
`common_dfix_dbg.env`、`common_mtp_burst_opt2.env`。

**D 侧**：`ukv-d-preempt-resubmit`（`/dockerdata/wt-ukv-dpreempt`），见 §4。

**组合**：`ukv-p-opt-dfix-combo`（`/dockerdata/wt-ukv-combo`）= `ukv-p-profile` + D 修复的调度器提交（`79ac245c00`，
冲突为相邻插入、两边都保留）+ 流式结束块（`c9b352d72b`）；树 `qd1`（不含 `c9b352d72b`，4 对 p256 用的就是它）。proxy 不在 vLLM 树里，
以 `scripts3m/ukv_pair_proxy_rs.py` 部署（= D 分支 `pd_dsv4_run/ukv_preempt_resubmit/ukv_pair_proxy.py`）。

树：`qopt1`（诊断 + 待发送）、`qopt2`（+ KV 感知 chunk）、`dfix1`（D 修复）、`qd1`（组合），本地 `/dockerdata/ppbubble_val/tree_frozen_*`，
远端 `trees/`，均核对过 .py 哈希；扩展沿用 `ext_popt1`。

## 6. 建议

1. **上线**：P 用 Humming W4A8 MoE + TP 切分 MoE（`UKV_P_EXTRA_ARGS+=--moe-backend humming`、`UKV_P_NO_EP=1`、
   `VLLM_HUMMING_INPUT_QUANT_CONFIG=…/w4a8_input.json VLLM_HUMMING_MOE_RESERVED_SMS=4`，GEMM 类型自动选；见
   `common_mtp_burst_opt2.env`）。P 的数值从 W4A16 变为 W4A8（D 早已如此）；本轮只跑了 smoke 三项，正式上线前建议
   做一次质量评测（长上下文召回 / 推理题）。非阻塞 metadata（`VLLM_PP_ASYNC_METADATA=1`）在 TP MoE 之上不再加分，
   可开可不开（单独 +5–8%，无副作用）。
2. **D 修复**：合入 `ukv-d-preempt-resubmit`（调度器 + proxy）。默认常驻比例 0.4 下 D 很少抢占，但一旦抢占原来是
   EngineCore 退出；修复后只是那一个请求多一段停顿。后续：给接续请求 P 侧优先级（计划 §1.4），P 腿中位 25 s 主要是排队。
3. **下一步最值得做（P 侧）**：compressor state 只为每个请求的 chunk 尾部窗口分配/写入状态（chunk 内的完整分组直接
   从激活压缩），把计算 token 的瞬时 KV 从 1.9 块降到约 0.15 块。Humming 之后 P 在测量阶段只跑出 warmup 的 56%
   （4,208 vs 7,517 tok/s，空步 576），差距几乎都在这里；同时 `scheduler_reserve_full_isl` 对窗口类缓存按整个 budget 计费
   也应改为按实际 chunk。
4. **不建议**：`VLLM_PP_MAX_PENDING_SENDS>1` / 更多在飞批次（加深流水线会钉住更多瞬时 KV）、`UNIFIED_KV_FIT_CHUNKS_TO_KV`
   （波动内）、常驻比例 0.6（不提吞吐、ITL +16%）。
5. **次要**：PP 层划分 31/30 让 stage 1 每步空 6–8%（warmup，Humming 前）；`VLLM_PP_LAYER_PARTITION` 可调，但 unified KV
   要求 P 与 D 同一层落在同一台机器（peer fetch 走 CUDA IPC），只能 P、D 一起改，D 的 stage 1 本来更重，需单独评估。

## 7. 数据与脚本

- 运行（本地 `/dockerdata/ppbubble_val/ctb/remote/runs/`）：`q1_r0_hstbq3pcla4prof`（含 torch trace：`q1_r0_prof/{warmup_720,
  profiling_480,profiling_1080}`）、`q1_r1_hstbq3pcla4amd`、`q1b_r2_hstbq3pcla4diag`、`q1b_r3_hstbq3pcla4dec`、`q2_r2_hstbq3pcla4noep`、
  `q2_r3_hstbq3r06pcla4`、`q2_r1_common_dfix_dbg` / `q2_r0_common_pprof_hstbq3pcla4`（接续 e2e）、`q3_r1_hstbq3pcla4fit`、
  `q3_r0_hstbq3pcla4amdfit`、`q4_r2_hstbq3pcla4amdnoep`、`q4_r3_hstbq3pcla4amdnoephum`、`q5_r1_hstbq3pcla4amdfitnoep`、
  `q5_r0_hstbq3pcla4amdfitnoepr06`、4 对 `ukvbopt2_p256`；远端头节点 `runs4p4d/`。
- 驱动：`remote/q_driver.sh`（`runs_q{2..5}.txt`，支持 `burst` / `e2e` 两类与 front proxy 字段）、`popt_driver.sh`（`runs_q1*.txt`）、
  `burst_opt2_driver.sh`（组 R 四对）、`prof_capture.sh`（profiler 窗口）、`scripts3m/dfix_e2e.py`。
- 分析：`ctb/torch_steps.py`（trace 按步：busy/span/间隙/类别；`--by-kernel`）、`ctb/tp_skew.py`（TP 集合的传输与等待）、
  `ctb/cmp_runs.py`（同窗口：输出 tok/s、req/s、TTFT、ITL、P tok/s、步构成）、`ctb/dfix_compare.py`（接续 e2e 逐 token）、
  `ctb/sched_state.py`（`ukvsched` 与其后第一条 `ukvstep` 配对——`ukvstep` 在第 N 步输出回来时记，已是 N+2 调度之后，
  按"最近一条"配对会错位两步）、`ctb/warm_steps.py`（warmup 满步间隔与 stage 0 GPU span）。
