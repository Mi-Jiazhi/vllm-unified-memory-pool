# DeepSeek V4 compressor 窗口携带（halo）：P 侧瞬时 KV 与剩余瓶颈（2026-11-09）

分支 `ukv-compressor-halo`（worktree `/dockerdata/wt-ukv-halo`，基于 `ukv-d-preempt-resubmit` 的 `5c036e68e3`），提交 `dcf52b5204`。
开关 `VLLM_DSV4_COMPRESSOR_HALO=1`（默认关；只在 P 上开，D 保持原路径）。

## 0. 结论

公平配置（P：Marlin W4A16 + EP、非阻塞 PP metadata；**不开** Humming W4A8、**不开** TP 切分 MoE），单对 p64，[300, 1800) s：

| | 对照 `h1_r1` | halo `h4_r2` | 变化 |
| --- | ---: | ---: | ---: |
| 输出 tok/s | 543 | **603** | **+11.0%** |
| req/s | 0.567 | 0.643 | +13.4% |
| TTFT | 84.0 s | 65.5 s | −22% |
| ITL | 25.9 ms | 28.3 ms | +9%（D 并发变大） |
| P 计算 tok/s | 3,203 | 3,645 | +13.8% |
| 每步 token / 空步 | 5,153 / 17% | 6,890 / 7% | |

- 机制得到证实：失败准入时每个计算 token 需要的块 **1.897 → 0.168**（11×）；计算类准入失败 461 → 1；空闲块中位 2,875 → 7,340；running 请求持有 22.3K → 10.6K 块。
- 正确性：6 种 kernel 布局 × 稠密 / 稀疏块表逐位一致；e2e（同树开 / 关）P 首 token 48/48 一致，查找题 8/8，D 的 MTP 接受率 67.9% vs 68.6%，store 命中率与 checkpoint 导出数一致。
- kernel 性能：生产形状（8K chunk）每层 C4 主压缩器 71.9 → 48.5 µs、C128 226.5 → 172.6 µs、indexer 23.2 → 23.1 µs；在线每步 6.2 → 5.9 ms（步时 ~1.9 s 的 0.3%）。压缩 kernel 单独慢 4–44%，被省掉的状态写抵消。
- 16K token 预算 + halo：−4.2%（激活工作区变大，KV 池缩到 53K 块）。保持 8K。
- P 端剩余瓶颈（第 6 节）：UKV 专属的是 worker 每步阻塞读 APC 换出环（前向之间 GPU 空闲约 8% / 13%）和结束请求占住 44% 的 KV；通用的是 MoE 47%、EP 路由倾斜、PP stage 不均衡约 6%。
- 4 对 p256（64 卡，15–45 min）：输出 tok/s 2,264.6 → **2,451.4（+8.2%）**，req/s +10.9%，TTFT 96.7 → 77.6 s，ITL 25.6 → 29.2 ms，P 抢占 87 → 0，0 错误（第 7 节）。
- 相对原生（非 Unified KV）：halo 达到原生 E8m p256 的 **81%**（2,451 / 3,018），对照是 75%；差距几乎全在 D 上同时在解码的请求数（每台 D 为 16.9 vs 35.2），而它被 P 上"已结束请求仍占 44% KV"卡住，单步速度我们更快（ITL 29 vs 44 ms）。见第 7.1 节。

## 1. 原理

压缩器是沿序列的窗口归约（stencil）：边界位置 p 的压缩项是窗口内 W 个逐 token 部分状态的 softmax 加权和（C4 重叠窗 W=8，C128 W=128）。chunked prefill 等于沿序列做区域分解，跨 chunk 只需要宽 W−1 的 halo；chunk 内部的部分状态在同一层、同一对 kernel 里产生并消费，生命周期不到一层，本该只存在于激活里。

原实现的成本不在显存生命周期，而在分页块池的预留：块 ID 由调度器在 host 上、kernel 启动前授予，一个 ID 覆盖该组所有层和所有 PP stage，归还发生在请求下一次分配时。所以要降的是预留本身——不分配。由此三件耦合的事：kernel 两源读取（chunk 内行读激活，之前的行读分页状态）；分配器只物化 halo 与检查点尾巴，需求与实际分配用同一判定；整序列准入按新的每请求峰值计费。

## 2. 实现

kernel（`vllm/models/deepseek_v4/`）：

- `kv_score`（`torch.mm(..., out_dtype=float32)`）的行布局 `[kv | score]` 与状态行一致，状态里只多一次 `score + ape`。压缩 kernel 对边界 token t（位置 p、请求 r）窗口里的行 q：`p − q ≤ t − query_start[r]` 时读 `kv_score[t − (p − q)]` 并加 `ape[q % R]`，否则按块表读状态。改了 CuTe `SparseAttnCompressNormRopeStoreC4Kernel`、`SparseAttnCompressC128Block8Kernel`，Triton 三个 kernel 共用新的 `_load_window`。全缓存（FlashInfer）C4 store 在开关下拒绝。
- `save_partial_states(skip_null_block=True)` 跳过块号为 null 块（0）的 token。共享 `slot_mapping` 不置 −1（压缩 kernel 用它判断真 token）。
- 关闭开关时 CuTe kernel 以 `None` 编译新输入、Triton 以 `HALO=False` 编译，原路径不变。

分配器（`vllm/v1/core/`）：

- `SlidingWindowMLASpec.carry_window_only`（由 `CompressorStateCache` 按开关设置；不进 P/D 兼容性哈希）选择 `CarryWindowManager`。
- 新块下标区间里只物化：窗口尾 `[(N − W + 1) // bs, …)`（即 `remove_skipped_blocks` 保留、handoff 发送的页）、前缀缓存 `reachable_block_mask`（retention 4096 边界尾巴 + replay 边界）、store checkpoint 掩码；其余填 null，返回给 worker 的新块含 null 以保持块表对齐（与 Mamba align 模式同一做法）。
- 释放按存活下标队列（稠密窗口的反向遍历遇 null 即停，会漏放上一个尾巴和检查点尾巴）。
- 连接器加载 token 的窗口块按稠密计数（`allocate_external_computed_blocks` 稠密分配），保持"预测 = 实分配"。
- 整序列准入上限 = (上一尾巴 + 新尾巴 + 一个 chunk 内的检查点尾巴) × 窗口块数，不再按 `W − 1 + max_num_batched_tokens` 收；`note_num_prompt_tokens` 让 replay 边界尾巴在 `allocate_slots` 内可算。

## 3. 正确性

- `tests/kernels/test_dsv4_compressor_halo.py`（H20）：CuTe C4 / C128 主压缩器、Triton indexer FP8、Triton head-512 C4 / C128，各自在稠密块表和"chunk 内部块为 null 且 null 块填 NaN"两种块表下，压缩 KV 字节与稠密路径逐位相等，已分配状态块内容相等，null 块未被写；chunk 起点不对齐、短于窗口、从 0 开始、单 token 都覆盖。11 passed；MXFP4 indexer 2 skipped（其 E2M1 转换要 sm_100，基线同样编不过）。
- `tests/v1/core/test_carry_window_manager.py`（CPU）：7 passed（只物化窗口尾、空洞后的旧尾巴被释放、检查点尾巴物化且后续释放、连接器加载计数一致、准入上限）。既有 `test_single_type_kv_cache_manager.py` / `test_prefix_caching.py` / `test_kv_cache_utils.py` 失败集合与基线相同（8 个既有失败）；`test_compressor_kv_cache.py` 等同（6 个既有 MXFP4 失败）。
- e2e `h2`（同树 `hk1`，r2 关 / r3 开，24 个贪心请求 × 2 遍、15–60K token 上下文、并发 1）：基线自身两遍之间只有 5/24 逐 token 一致（D 的 decode 不是 batch-invariant，第二遍读 store 加载的 KV），所以逐 token 比较不能作判据。可判的：P 产出的首 token 48/48 一致；分歧起点分布与基线自身噪声相同（最早都在第 7 个 token）；查找题 8/8（四组都是）；D 的 MTP 接受率 67.9% / 68.6%（P 的 draft 层 KV 正常）；store 命中率 48.9% / 49.8%，checkpoint 导出 160 / 160。

## 4. kernel 性能

H20，torch profiler 设备时间，每层每次调用（µs）：

| 形状 | C4 主（CuTe） | C128 主（CuTe） | C4 indexer（Triton） |
| --- | ---: | ---: | ---: |
| 8K，1 请求 @64K | 71.9 → 48.5 | 226.5 → 172.6 | 23.2 → 23.1 |
| 4 × 2K | 72.2 → 48.5 | 223.8 → 174.0 | 22.7 → 23.0 |
| decode 128 × 3（D 不开） | 10.7 → 11.3 | 12.3 → 12.9 | 6.0 → 7.3 |

拆开看：`save_partial_states` 34.7 → 6.4 µs（C4 主），压缩 kernel +5–6 µs（多读 ape、索引计算）。在线（warmup trace，12 步）压缩器相关 kernel 每步 6.2 → 5.9 ms。kernel 层面既不构成风险也不是收益来源，收益全部来自 KV 池。

## 5. 吞吐 A/B 与 KV 普查

| | `h1_r1` 对照 | `h4_r2` halo | `h4_r3` halo + 16K |
| --- | ---: | ---: | ---: |
| 输出 tok/s | 543 | 603 | 520 |
| 调度停止：kv_alloc / kv_alloc_load / lookahead | 115 / 495 / 311 | 1 / 397 / 394 | 15 / 641 / 32 |
| 失败准入每 token 块 | 1.897 | 0.168 | 0.171 |
| 空闲块 p50（< 8K 的比例） | 2,875（72%） | 7,340（51%） | 1,852（94%） |
| KV 池总块 | 70,677 | 70,677 | 53,360 |
| 持有：running / loading / loaded | 22.3K / 9.6K / 5.0K | 10.6K / 9.6K / 3.8K | 9.2K / 7.7K / 0.9K |
| 持有：结束待 warm release / 冷页（D decode 中） | 8.8K / 15.9K | 12.1K / 18.8K | 13.6K / 16.3K |
| stage 0 / 1 GPU 忙碌（host-step，稳态） | 80–90% / 74–84% | 87–96% / 81–88% | |

|差| = 11% > 3%，结论成立，未重测。

## 6. P 端剩余瓶颈（`h3b` halo / `h3c` 对照：py-spy 60 s + 测量期一个 torch 窗口）

测量期 trace（stage 0，12 步）：halo 12 步全是满 8K 步；对照里有 4,966 / 2,332 token 的不满步和一个空步（之后 GPU 空 0.77–1.0 s），2,332 token 那步每 token 370 µs（每次前向约 240 ms 的固定 MoE 开销被少数 token 摊）。

UKV 专属（对原生不适用，可以单边做）：

1. **worker 每步阻塞读 APC 换出环**：`drain_swapped_block_ring` 第一行 `ring[0:2].cpu()` 在计算流上同步，worker 主线程 63–75% 的样本都在这里等本步前向结束，结束后才取下一步、准备输入、开始发 kernel——前向之间 GPU 空着。halo 运行里 stage 0 每步约 150 ms / 1.95 s（~8%），stage 1 约 260 ms（~13%）。环由拷贝引擎（另一个进程）异步写，与本 worker 的前向无序依赖：改在旁路流上读计数（或 pinned 缓冲 + event、下一步消费），worker 就能把第 N+1 步排在第 N 步后面。预期 P 计算吞吐 +5–10%。
2. **结束请求占 P 的 KV**：halo 后 running 只占 15%，结束请求占 44%（D decode 中的冷 C4A 页 26.6% + 等 D warm release 17%；结束 → warm release 8.1 s、→ 释放 34 s）。store 加载准入仍有一半调度调用停在 `kv_alloc_load`。方向：缩短 warm release 延迟；冷页不放 P 的 GPU。
3. **SWA 的瞬时 KV**：0.125 块 / 计算 token，现在是每 token 瞬时量里最大的一项。同样的 halo 做法需要稀疏 SWA 注意力从激活读 chunk 内的 K。
4. **engine host 工作**（halo 下主线程 8% `update_from_output`、6% `schedule`，导出 pin、handoff、`cache_full_blocks` / 插 hash）：engine 82% 时间在等 worker，多出的一个在飞批次已把它藏在 GPU 后面，优先级低。

通用（原生同样受益，不能只在 UKV 侧开）：

5. MoE 47%（Marlin W4A16），EP 路由倾斜让 all-reduce 等待（comm 12%，大部分是等）。
6. PP stage 不均衡：stage 0 每 token 多 6 µs MoE、多 6 µs all-reduce（含 MTP 层），stage 1 每步固定等 ~100 ms（~6%）。调 `VLLM_PP_LAYER_PARTITION` 可以缓解，但要两边同时改。

## 7. 4 对 p256（64 卡，2,700 s + 600 s grace）

两组在不同机器上并行，树都是 `hk1`，只差 P 上的 `VLLM_DSV4_COMPRESSOR_HALO`；D 都保持原路径。

- **halo**：`ukvfairhalo2_p256`，组 S（用户新给的两个太极任务 `8b1d89f7` + `8b1d89ae`，s0–s3，头节点 28.12.27.241），`common_mtp_burst_fairhalo.env`。18:27 起，20:00 结束。
- **对照**：`ukvfair_p256`，组 R（r0–r3，11-08 原生 E8m 的同 8 台），`common_mtp_burst_fair.env`。18:46 起（等两个 profiling 运行腾出 GPU），20:19 结束。
- 两侧 4,000 条以上请求、0 引擎错误、0 客户端错误（halo 有 1 次 AIPerf 收尾取消，与对照的发送窗口一致）。

15–45 min 窗口（与原生 E8m 的统计口径相同：send window 内每条请求的输出 token 摊在首 token 到结束之间）：

| | `ukvfair_p256` 对照 | `ukvfairhalo2_p256` halo | 变化 |
| --- | ---: | ---: | ---: |
| 输出 tok/s | 2,264.6 | **2,451.4** | **+8.2%** |
| req/s | 2.38 | 2.64 | +10.9% |
| TTFT | 96.7 s | 77.6 s | −20% |
| ITL | 25.6 ms | 29.2 ms | +14% |
| 每台 D 在跑 | 13.7 | 16.9 | +23% |
| D KV 均值 / 峰值 | 0.35 / 0.82 | 0.44 / 0.91 | |
| P running / waiting（其中 capacity） | 10.9 / 205.0（177.7） | 14.9 / 174.9（144.2） | |
| P KV 均值 / 峰值 | 0.79 / — | 0.72 / — | |
| P 抢占 | 87 | 0 | |
| P store 命中 | 0.54 | 0.64 | |
| 5 min 段输出 tok/s | 2,099–2,377 | 2,362–2,526 | |

逐个 5 min 段 halo 都高于对照；|差| 8.2% > 3%，结论成立。ITL 上升是 P 变快后 D 每对在跑请求从 13.7 涨到 16.9 的结果，D 的 GPU 利用率两组都是 94–95%，D 成了更紧的一侧。

### 7.1 相对原生（非 Unified KV）baseline 的位置

| p256，15–45 min | 原生 E8m PP2×TP4 4P4D（11-08，组 R，`vllm_main_ab12`） | UKV 对照 | UKV halo |
| --- | ---: | ---: | ---: |
| 输出 tok/s | **3,018** | 2,265（**75%**） | 2,451（**81%**） |
| req/s | 3.36 | 2.38 | 2.64 |
| TTFT | 29.3–37.6 s | 96.7 s | 77.6 s |
| ITL | 44.2 ms | 25.6 ms | 29.2 ms |
| 每台 D 在跑 | 35.2（4 台合计 140.9） | 13.7 | 16.9 |
| D KV 均值 | 0.73 | 0.35 | 0.44 |
| P running / waiting（其中 capacity） | 15.7 / 67.0 | 10.9 / 205.0（177.7） | 14.9 / 174.9（144.2） |
| P KV 均值 | 0.40 | 0.79 | 0.72 |
| 客户端在途 | 241.6 | 285 | 276 |

- 口径核对：原生数字由 `scripts12n/analyze_12n.py --skip-seconds 900` 重算（`send_window.output_tok_s_est`），与 UKV 侧 `analyze_burst.py` 的 `window_output_tok_s` 是同一段代码的同一公式，可直接比较。注意这不是 AIPerf 的 `output_token_throughput`（它按请求完成时间算，本负载下低约 25%，原生 2,292、halo 1,915）——两轮文档一直用前者。
- **差距几乎全在"D 上同时在解码多少请求"，而不是单步速度**：我们每步更快（ITL 29 vs 44 ms），但在跑请求只有原生的一半。用 Little 定律核对：4 台 D × 16.9 在跑 ÷ 29.2 ms ≈ 2,310 tok/s（实测 2,451），原生 4 × 35.2 ÷ 44.2 ms ≈ 3,186（实测 3,018）——吞吐 ≈ 在跑数 ÷ ITL，我们卡在在跑数上。
- **在跑数被 P 的 KV 卡住**。分离式部署里 P 的 KV 是"所有正在解码的请求"的共享池：halo 去掉了 compressor state 的瞬时占用（第 5 节），但普查显示 P 的 70.7K 块里仍有约 31K（44%）属于**已经结束**的请求——D 解码中、只留在 P 上的冷 C4A 页（26.6%），以及等 D warm release 的块（17%）。所以 P KV 均值 0.72、排队 175（其中 144 是 capacity），而原生 P 只持有到交接为止（KV 均值 0.40、排队 67），请求全在 D 上（D KV 0.73）。
- 结论：**halo 把 UKV 从原生的 75% 推到 81%，但要追上原生，剩下的杠杆不是 P 的算力，而是让 P 不再当"全局 KV 保管者"。** 按收益预计排序：
  1. 冷页不占 P 的 GPU（按需回取，对应 P 上 26.6% 的池子）；
  2. 缩短 D 的 warm release 往返（结束 → warm release 8.1 s、p90 9.8 s，占 17%）；
  3. store 加载准入放开（仍有一半调度调用停在 `kv_alloc_load`）；
  4. SWA 的瞬时占用（0.125 块/token，halo 后每 token 瞬时量里最大的一项）；
  5. worker 每步阻塞读 APC 换出环（前向之间 GPU 空闲 8–13%，直接压低 P 的供给速率）。
- 另外两项不是 UKV 侧能单方面改的：P 的 MoE 是 Marlin W4A16（原生 D 用 Humming W4A8、P 用非 EP 的 main 树），以及 PP stage 不均衡（第 6 节第 5、6 项）——只在 UKV 侧开 Humming/TP 切分 MoE 就回到"不公平比较"，所以本轮坚持同一 MoE 配置。

## 8. 复现与注意

- 树：`WT=/dockerdata/wt-ukv-halo bash /dockerdata/ppbubble_val/ctb/build_tree_wt.sh tree_frozen_hk1 /dockerdata/ppbubble_val/ext_popt1`，`atrex_remote/deploy_tree.sh` 部署为 `hk1`（`csrc` 未改，扩展沿用 `ext_popt1`）。`hb0` 是基线树（= `5c036e68e3`）。
- mode env（`/dockerdata/ppbubble_val/ctb/remote/`，已同步到 16 台 `scripts3m/`）：`common_pprof_hstbq3pcla4amd{,diag,prof,halo,halodiag,haloprof,halodiag16k}.env`、`common_mtp_burst_fair{,halo}.env`。halo 变体在 `UKV_EXTRA_ENV` 设 1、在 `UKV_D_EXTRA_ENV` 设 0（D 不开）。
- 单对运行：`q_driver.sh` + `runs_h{1..4}.txt`；拉取分析 `SKIP=300 pull_pprof.sh`、`ukv_kv_window.py`、`host_steps.py`、`torch_steps.py`、`pyspy_agg.py`；kernel 基准 `bench_compressor_halo.py`。
- **torch profiler 在同一 P 进程里第二次 `/start_profile` 会让一个 worker 段错误**（`h1_r0`、`h3_r0` 都复现，基线树同样），P 随之退出。`prof_capture.sh` 现在接受 `-` 表示该阶段不抓；每个运行只抓一次。
- 组 S：环境从开发机 tar 分发（`provision_s.sh`，每台约 35 s），JIT 缓存从组 R 拷；太极 `8b1d89f7` 的主机没有 AIPerf 用的 `sgl-project/DeepSeek-V4-Flash-FP8` 缓存，头节点要用 `8b1d89ae` 的主机。
