# Unified KV 的 P 端优化：结果与更正（2026-11-08 / 09）

接 `HANDOFF_ukv_p_side_profile_20261108.md`。代码在 `ukv-p-profile`（`/dockerdata/wt-ukv-pprof`）上 5 个提交 `dc7ec7ab6f..000e118b90`（基于 `c4a4c3a8f8`），未 push、未挑回生产分支 `ukv-mtp-c4a-tokbuf`。

## 0. 结论

1. 交接文档把 P 慢归因于 warm 页标记（worker 主线程 32%）。**标记确实可以压掉（32% → 0.1%），但它大部分与 GPU 前向重叠，不在关键路径上**：单独修它只带来 +4%（req/s 0.539 → 0.563）。
2. P 的关键路径有两段：
   - **PP2 流水线的引擎周转气泡**：同步调度下引擎只允许 pp_size=2 个批次在飞，stage 0 要等引擎处理完批次 N 的输出、调度出 N+2 才能开工，每两步暴露一次引擎 host 时间（测量阶段约 0.6 s/步）。多放一个在飞批次后 P 步间隔 2.07 → 1.44 s。
   - **P 的 GPU**（不是 P 的 KV）：步子变快后调度器的放行停止原因多半变成 KV 分配（28–57%），但改变 KV 余量的实验——显存利用率 0.94（空闲块 +43%）、常驻比例 0.5（冷页挪到 D）、水位 1024/8192——都不改变 P 吞吐（±1–2%），每算一个 token 的步时稳定在约 0.31 ms（5–30 min）。KV 停止是症状：松掉它，放行就停在下一个约束上。测量阶段 P 每个 stage 的 GPU 忙碌只有 73–80%（前向之间空闲），每 token 前向 GPU 时间约 0.25 ms（warmup 0.22 ms）。剩下的空间在这两项里。
3. 单对 p64 burst（对照 = 原 `pp1_*_ctl`，同一窗口 15–30 min）：P 侧最优组合（批量标记 + 多一个在飞批次 + lookahead 越过计算请求、4 步）**输出 tok/s +11.7%、req/s +11%、TTFT −21%**。4 对 p256（64 卡）：**req/s 2.17 → 2.30（+6.0%）、TTFT 113 → 103 s、输出 tok/s 2,071 → 2,126（+2.7%）**（15–45 min；15–30 min 为 +7.6% / +5.0%）。4 对的增益小于单对：P 的 KV 压力更大（P KV 0.68 → 0.78、P 抢占 27 → 82 次）。
4. **D 侧抢占 bug**——D 一旦抢占持有静态 warm 交接的请求就 `ValueError: Static warm handoff logical page count mismatch`，EngineCore 退出。常驻比例 ≥0.6（含 1.0）时 D 的 KV 峰值触发抢占，本轮 3 次复现。它是稳定性问题（默认 0.4 下 4 对 p256 的 D KV 峰值也到 0.77–0.80），但由于 P 不是 KV 受限（见上），修它对吞吐的直接收益很小（常驻比例 0.5 只 +1.4%）。

## 1. 原理

- 流水线式 prefill 的吞吐 = 每步 token ÷ 步长。步内 host 工作只有落在**两次 GPU 前向之间**的部分才拉长步长；与前向并行执行的 host 工作（发起前向后、等 GPU 之前）被 GPU 时间遮住。判断一项开销是否值得优化，要看它是否位于关键路径，而不是它在线程采样里的占比。
- 同步调度的 PP-k 流水线中，引擎在批次 N 的输出返回之后才能调度 N+k；若在飞批次数 = k，引擎的周转时间 H 每 k 步暴露一次（步长 ≈ T_stage + H/k）。在飞批次 = k+1 可以把 H 藏在一个 stage 的 GPU 时间里（只要 H < T_stage）。
- P 的 KV 是一个排队系统的"占用"：占用 = Σ 请求速率 × 每阶段持有时间 × 持有份额（Little 定律）。步子变快会提高请求速率，因此 KV 占用随吞吐同比上升；缩短持有时间（尤其整份 KV 的持有）比加容量更有效。
- 跨进程的控制消息若只在步边界收发，每次往返至少一个步长；当步长是秒级时，几次往返就把一份资源的持有时间拖长数秒。

## 2. 对交接文档的更正

| 交接文档的说法 | 实测 |
| --- | --- |
| warm 页标记是最大单项，批量化收益最大 | 标记与前向重叠；修掉后 +4%。py-spy 中它的 32% 转成了等 GPU（ring drain 20% → 78%） |
| `drain_swapped_block_ring` 的 `.cpu()` 值得改异步 | stage 0 在它之后本来就要等调度（23%），stage 1 之后要等采样 token；不在关键路径。另外 P 是同步调度，去掉这次同步会让下一步覆盖尚未拷完的 pinned 输入 |
| P 并不缺活（放行一半停在 lookahead，空步 9%） | 测量阶段 40–60% 的步不满（部分步约 3.9K token）。空步也要 1.4 s：空步上标记无 GPU 可遮 |
| P 的 KV 容量不是瓶颈 | 在飞批次增加后成为主瓶颈（见 §0.2） |
| P 每 token GPU 时间远慢于原生 | 11-01 的旧 trace（未加 SM 预留 shim）里 Marlin MoE 慢 54%、all-reduce 慢 46%；当前 warmup 满步前向约 1.8 s/8192 token/stage，与原生旧 trace 1.71 s 接近。差距主要在供给与气泡，而非 kernel |

## 3. 改动

| 提交 | 内容 | 开关 |
| --- | --- | --- |
| `dc7ec7ab6f` | 一个 WARM_DONE 一次命令；扩展里 `prefill_mark_pages_decode_layers` 先一次 D2H 读出该请求的行与 epoch、全部校验（失败则一行不写），再用 stream write-value 操作分三段发布（奇 epoch → 屏障 → `OWNED_BY_DECODE` → 屏障 → 偶 epoch），每 2048 行一组。GPU 前端执行，不占 SM——拷贝引擎进程里不能再起第二个 kernel（会与常驻 kernel 一起卡死 DMA） | 常开 |
| `e5da2416a1` | `VLLM_PP_EXTRA_INFLIGHT_BATCHES`：PP 且同步调度时在飞批次 = pp_size + N | env，P 设 1 |
| `052cc4bb39` | `UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE`：预算用完后放行 store 加载时，越过需要计算的新 prompt（它保留队头位置） | env |
| `4cd8ca57f7` | `UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY`：P worker 在本步 GPU 工作期间轮询 NIXL 通知（owner bind、WARM_DONE），并在之后再取 warm release，使其随本步输出上报。warm release 缩短 1.5 s，吞吐无变化（§4.4） | env，不建议开 |
| `000e118b90` | 诊断：`UNIFIED_KV_WARM_TIMING`（D 侧 `ukvwarmd`、P 侧 `ukvwarmp`） | env |

试过并放弃：post-dispatch 结算结束请求（把 handoff/导出 pin/C4A 结算挪到下一批派发之后）——它把交接推迟一步，warm release 跟着推迟，P 多占 KV，−3%，已从代码中移除。

测试：新增 kernel 测试 3 个（批量标记与逐层等价、校验失败零发布 ×4、标记后写回仍可用），调度/连接器单测新增 5 个；相关套件与基线树失败集合一致（39 个既有失败，离线缺 Llava 等）。

## 4. 结果

### 4.1 单对 p64（每对等于 4 对 p256 的负载），客户端窗口 15–30 min

| 配置（P 侧） | 输出 tok/s | req/s | TTFT | ITL | 相对对照 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 对照 `pp1_px_ctl` / `pp1_r0_ctl` | 509 / 511 | 0.55 | 91–92 s | 25.3 ms | — |
| 批量标记 `po1_px_ctl` | 529 | 0.58 | 84.0 s | 26.3 ms | +3.8% |
| + post-dispatch finish（放弃） | 518 | 0.55 | 88.2 s | 25.5 ms | +1.6% |
| + 在飞批次 3 `po2_r0_hstbq3` | 552 | 0.61 | 74.4 s | 28.4 ms | +8.3% |
| + 在飞批次 3 + lookahead 越过计算请求 4 步 `po4_px_hstbq3pcla4` | **569** | 0.61 | **72.4 s** | 27.7 ms | **+11.7%** |
| + 在飞批次 3 + 常驻比例 0.5 `po4_r2_hstbq3r05` | 576 | 0.63 | 70.7 s | 28.4 ms | +13.0%（有 D 崩溃风险） |

P 侧（15–45 min，`analyze_pprof.py`）：对照 P 2,829 tok/s、步间隔 2.17 s；批量标记 2,969 / 2.02 s；在飞批次 3：3,089 / 1.44 s（空步 23%）。

其它（同窗口，均在"在飞批次 3"之上）：P `--gpu-memory-utilization` 0.92 → 0.94（KV +13%，空闲块 +43%）无收益——多出的 KV 被更多加载占满；加载水位 4096 → 1024 −3%；lookahead 8 +1%；常驻比例 0.6 两次 D 崩溃（`po4_py`、`po4_pw`），1.0 一次（`po1_r1`）。

### 4.2 warm release 链路拆解（`po5_r1_hstbq3wt`，测量阶段 5 min 之后，60 个请求）

| P 结束 → D 发起读 | 读 | 读完 → D 发 WARM_DONE | → P 最后一个 rank 收到 | 标记 | → 调度器 release | 合计 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.77 | 0.48 | **4.02**（p90 9.98） | 1.91 | 0.03 | 1.42 | **8.63 s** |

"读完 → 发 WARM_DONE"是 D 在等 owner binding（D 读完才发 OWNER_BIND）；"→ P 收到"是 P 只在步边界读通知。轮询（`4cd8ca57f7`）的效果与 binding 真正等的东西见 §4.4。

### 4.3 4 对 p256（64 卡）

`ukvbopt_p256`：树 `popt4`，`common_mtp_burst_opt.env`（= 基线的 `common_mtp_burst.env` + `VLLM_PP_EXTRA_INFLIGHT_BATCHES=1 UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4`，无 trace）。基线 `ukvb_p256` 用 px/py/pe/pz，本次 pe、pz 被别的任务占用，换成 pw、r0（单对对照显示不同对之间差 <1%）。

| 窗口 | 基线 输出 tok/s | 优化 输出 tok/s | 基线 req/s | 优化 req/s | 基线 TTFT | 优化 TTFT | ITL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 15–45 min | 2,071 | 2,126（+2.7%） | 2.17 | 2.30（+6.0%） | 113.3 s | 103.1 s | 24.2 → 25.0 ms |
| 15–30 min | 2,107 | 2,211（+5.0%） | 2.11 | 2.27（+7.6%） | 118.4 s | 105.5 s | 24.5 → 25.1 ms |

输出 tok/s 按 5 min 波动在 1,900–2,350 之间，req/s 更稳。P：KV 0.68 → 0.78、抢占 27 → 82（4 个 P 合计）、running 8.5 → 10.9。两次各有 1 个请求因"C4A 重排缺 warm 候选"被 fail closed（基线在 pe、优化在 r0），是既有问题。`store_hit` 指标从 0.70 降到 0.54 是计数口径：lookahead 对暂时放不进的请求重复查询，分母变大；单对 trace 显示每请求 store 命中（约 95K token）与计算量（约 5K）不变。

### 4.4 通知轮询与加载水位（单对，P 侧 5–30 min）

| 配置（均含在飞批次 3） | P tok/s | 对照（同配置不含该项） |
| --- | ---: | ---: |
| + 通知轮询 `po6_r2` | 3,127 | 3,193（`po2_r0`） |
| + lookahead 越过计算 4 步 + 通知轮询 `po6_r3` | 3,262 | 3,229（`po4_px`） |
| + 上一行 + 水位 8192 `po7_r1`（全窗口） | 3,247 | 3,262（`po6_r3`） |

水位 8192 反而更差：空步 17.5%、放行停在 KV 分配 56%（3,262 时为 51%/空步 18.6%），空闲块均值 8,432（`po4_px` 同窗口 11,188）——水位抬高后能放行的加载更少，已加载请求拿不到计算块的问题没有缓解，只是把加载推晚。

轮询把"WARM_DONE → P 收到"从 1.58 s 压到 0.014 s（warmup 阶段 warm release 合计 6.6 → 5.1 s），但吞吐无变化；"读完 → 发 WARM_DONE"仍约 3 s——P 的 OWNER_BIND 处理在两个条件满足前不接受绑定：调度器的页表更新已到 worker，且交接导出（store 写）已读完该 rank 的页（`export_gate.may_bind`）。也就是说 warm release 实际被交接导出串行地挡住。不建议上线轮询（无收益）。

## 5. 剩余瓶颈与建议

1. **P 的 GPU 剖析**（下一步最值得做）：在测量阶段对 P 抓几步 torch profiler trace，与 warmup 步对比，拆开 (a) 每 stage 20–27% 的前向间空闲来自哪里（stage 间耦合 + 批次大小波动、前向之间的 host 串行工作如 C4A 重排同步），(b) 每 token GPU 时间为何比 warmup 高约 15%（更长上下文的注意力/indexer、拷贝引擎与 peer fetch 的带宽干扰、SM 预留）。
1b. **修 D 侧抢占 bug**（`single_type_kv_cache_manager._select_warm_pages`：抢占把 computed token 清零而静态 warm 交接契约仍在）：按稳定性问题处理，不是吞吐手段。
2. ~~把 warm release 从交接导出上解耦~~（不做）：warm 页是交接导出范围的子集，物理块被导出 pin 占到 store 写完为止，回收时间 = max(warm release, 导出完成)。提前 warm release 不会让块更早回到空闲池，只省"导出完成 → release 落到调度器"那段控制面延迟；它也不在 GPU 关键路径上，而 P 当前不是 KV 受限。若以后要缩短 P 对已结束请求的持有，先测交接导出本身的耗时，对象是导出，而不是这个门。
3. **P 端 KV**：本工作负载每请求约 100K token 上下文、只算约 5K，P 的 KV 主要被加载中/已加载/待 release/decode 冷页占用，调度器的放行常停在 KV 上；但加 KV 或腾 KV 都不提高吞吐，当前不是瓶颈。若 GPU 侧（第 1 项）提速后再出现 KV 受限，再回到常驻比例与 warm release 解耦。
4. 上线建议：`VLLM_PP_EXTRA_INFLIGHT_BATCHES=1`（P）+ 批量标记；`UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4` 单对 +1–3%、4 对与前者一起验证。不建议：post-dispatch finish、通知轮询、P 显存利用率 0.94、降低/提高加载水位、常驻比例 ≥0.6（D bug 修好前）。

## 6. 数据与脚本

- 运行：`/dockerdata/ppbubble_val/ctb/remote/runs/{po1,po2,po4}_*`（`summary.json`、`pprof.json`）、4 对 `runs/ukvbopt_p256/`（基线 `runs/ukvb_p256/`）；warm 时序原始记录 `runs/po5_live/`、`runs/po6_live/`；`po6_*`、`po7_*` 仅在远端 `runs4p4d/`；py-spy：`runs/po1_spy/`、`runs/po4_spy/`。
- 驱动：`remote/popt_driver.sh` + `runs_po*.txt`（每行：head、port、pair、tree、cfg），4 对：`remote/burst_opt_driver.sh`；mode env：`remote/common_pprof_*.env`、`common_mtp_burst_opt.env`。
- 分析：`ctb/step_mix.py`（满/部分/空步与放行停止原因）、`ctb/step_windows.py`、`ctb/host_steps.py`（`VLLM_HOST_STEP_TRACE` 的每 stage GPU span 与间隙）、`ctb/engine_series.py`、`ctb/warm_timing.py`、`remote/peek_mix.sh`（运行中按 profiling 起点对齐查看）；`ctb/analyze_burst.py` 新增 `--until-seconds`。
- 树：`tree_frozen_popt{1..5}`（远端 `trees/popt*`），扩展 `ext_popt1`（peer-fetch `.so` 由本分支 `csrc/unified_kv_peer_fetch` 构建）。
