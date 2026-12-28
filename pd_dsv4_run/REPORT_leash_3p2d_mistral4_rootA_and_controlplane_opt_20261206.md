# 40 卡 `3P2D` Mistral-Large-4 (`512K`) LEASH：根因 A 与高分组控制面放大优化实测报告（2026-12-06）

> **用途**：本文件汇总 2026-12-06 晚在双 40 卡（10 节点 × 8 卡 H20-3e）`3P2D` 集群上，对 LEASH 端到端吞吐瓶颈实施的**两阶段根因修复**及其 80 卡干净 A/B 实测结果，供后续会话直接接续。两阶段分别为：
> - **阶段 1（根因 A）**：消除 `p_import` 0-token 导入回导等待（handoff 文档中的优化方向 1A）。
> - **阶段 2（根因 A′，本报告首次定位并修复）**：消除高分组 packed KV 布局下**控制面元数据放大**导致的单步主机停顿，以及 `h1` 侧冗余同步写回屏障。
>
> 两阶段叠加后，端到端活跃稳态吞吐首次取得 **`+6.1% ~ +7.0%`** 的论文级明确正收益（相对无约束 Baseline）。

---

## 0. 12 月 7 日复核结论：先查交接，不追本地命中率

**结论：没有证据表明从 Mooncake 异步读回缓存使预填充显卡停工；有直接证据表明，旧请求算完后仍占着名额，能挡住下一条预填充。提前放行能否提高吞吐，尚无真机对照结果。** 第 1–7 节是 12 月 6 日已有优化的实测，不能把其中的吞吐提升算到提前放行上。

### 等待发生在哪一步？

核查对象是推荐配置 `ab_p32_rootA_fastcp_guard55`。排除 35 条预热请求后，正式测量共 164 条，其中 145 条交给辅助预填充节点（下文的 `h1`）。须区分三段时间：

| 阶段 | 这轮看到了什么 | 能下什么结论 |
| --- | --- | --- |
| 算之前：从共享缓存读回已有前缀 | 本地显存命中率为 2.6%–8.4%，共享缓存命中率为 99.1%–99.6%；报告记录的读取耗时约为每请求 0.66–0.84 秒 | 读取耗时不是显卡空等时间。日志没有把同一请求的读完时刻、可开算时刻和显卡是否还有别的活对齐；既不能证明读取阻塞了计算，也不能断言全部读取都被计算遮住。 |
| 算完后：代理为结果找接收位置 | 145 条中，78 条立即找到，52 条等过但不到 20 秒，15 条等满 20 秒后改选接收位置。合计等了 524.1 请求秒 | 这是计算完成后的选址等待，不是从 Mooncake 读数据；也不包含在表 1 的接收端导入耗时里。等满 20 秒不等于请求失败，也不都等于物理显存放不下：代理还会为在途和正在计算的请求预留空间。 |
| 后续请求：在代理等辅助节点的名额 | 64 条请求在送入辅助节点前排过队，合计 1,368.4 请求秒 | 代理不是在旧请求算完时归还名额，而是在接收端返回时才归还。前一条交接慢，可以让后一条连计算都开不了。 |

**可以直接核对的时刻：12 月 6 日 22:13:06（北京时间）。** 入口有 4 条请求排队。4 个辅助计算位置各挂着 2 条旧请求，8 条都已算完：4 条还在选接收端，4 条已提交、等接收端返回。直到 22:13:07.867 才释放下一个名额。这个瞬间证明的是**代理没有把新活送进去**，不需要从显卡利用率猜原因。

这不是单个偶例。34 个入口有排队的采样时刻中，26 个时刻至少有一个位置的两个名额都被已算完的请求占着。另用逐请求时间戳做更保守的核算：只计入口确定有人排队、同一位置两条旧结果都已提交且都没收到返回的重叠区间，每段首尾各扣 0.5 秒，仍有约 **288 请求秒**，占入口总等待的约 **21%**；首尾各扣 1 秒，仍有约 **241 请求秒（18%）**。这里 4 条请求同时等 1 秒算 4 请求秒。**这是状态重叠的下界，不是能省下的时间**：算力位置空出来，不代表显存还能放下新请求。两段队列也不能相加当作整机停顿。

### 能否让下一条请求提前计算？

已实现一个**默认关闭**的策略：旧结果在接收端确认前继续占显存；只有该位置已无计算、且能为新请求留足空间和 10% 余量时，才额外放行。监控可能返回上一个计算步的旧读数，因此还要独立核算每条未确认结果的占用。68 项不使用显卡的回归测试通过；没有因此取得新的首字延迟或吞吐数字。

用同一轮历史记录检查这个策略，以下两种结论不能混用：

- **按模型最长输入预留：56 个候选均不能放行。** 这里按“位置 × 采样时刻”计数，不是 56 个请求：46 个候选挂着两条已算完的旧结果，10 个挂着一条。同一时刻可以有多个位置，所以与上面的 34 个时刻不矛盾。这只覆盖采样点，不能据此宣布整轮绝无机会。
- **按实际输入长度核算：至少存在一次机会。** 正式测量开始约 12 秒时有 15 条请求排队；其中一个位置还挂着两条旧结果，但剩余空间足以容纳至少一条较短请求。这里用的是事后已知的长度，**不是线上已经放行，也不是吞吐收益**。

**决策：**撤回“把本地命中率提高到 40%”这一验收条件，不为提高命中率而固定会话路由。下一步先验证能否在放行前可靠、低开销地获得本次请求的实际输入长度；不能确定时仍按模型上限预留。再用相同负载比较实际提前放行了多少条、它们是否更早开算、首字是否更早返回，以及整机吞吐、错误和显存抢占是否恶化。如果几乎没有请求触发，就不把吞吐差异归因于这项改动。

**复核入口：**第 7.3 节给出了原始运行目录。`client.log` 区分预热与正式测量；`metrics_timeline.jsonl` 保存队列计数和各位置占用；`requests.jsonl`、`handoff.jsonl` 与辅助节点的 `pair_h1/prefill_dp*_pp0.log` 可按请求编号对齐交接。新旧策略的对照入口是 [实验启动脚本](run_leash_idle_fit_ab_20261207.sh)。截至本次复核，目标卡有非本轮进程占用，且缺少可信的远端主机公钥，未启动真机对照。

---

## 1. 核心结论速览（12 月 6 日真机实验）

1. **端到端吞吐正式突破 `+5%` 门禁**（`P = 32`, `3P2D`, Mistral-4 `512K`，Profiling 窗 `[+60, +600]s`）：

| 策略 | 活跃稳态吞吐 | AIPerf 总吞吐 | 请求完成速率 | `TTFT` p50 / p90 | `avg_h1_pre` | `avg_p_import` (均/p90) | 借出方硬停顿 `≥50%`/`≥70%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline `ab_p32_baseline_lwfree` | 538.4 tok/s | 399.1 tok/s | 0.2093 req/s | 36.24 / 109.28 s | 27.08 s | 32.14 / 55.71 s | 26.7% / 18.3% |
| 原 LEASH `ab_p32_atlive_cap85` | 528.9 (`-1.8%`) | 397.4 (`-0.4%`) | 0.1868 (`-10.8%`) | 32.75 / 103.49 s | 18.59 s | 28.99 / 38.88 s | 23.9% / 9.1% |
| 仅根因 A `ab_p32_rootA_noguard` | 533.2 (`-1.0%`) | 389.1 (`-2.5%`) | 0.2133 (`+1.9%`) | 34.01 / **75.98 s** | 20.94 s | 10.94 / 12.14 s | 11.4% / 6.5% |
| **根因 A + 快控制面** `..._fastcp_noguard` | **571.4 (`+6.1%`)** | **421.7 (`+5.7%`)** | 0.2092 | **24.09 / 88.14 s** | **11.16 s** | 11.47 / 25.24 s | 9.9% / **6.5%** |
| **根因 A 完整 + 快控制面** `..._fastcp_guard55` | **576.2 (`+7.0%`)** | 417.0 (`+4.5%`)** | **0.2474 (`+18.2%`)** | **23.56 / 82.50 s** | 14.43 s | **9.97 / 9.92 s** | **9.1% / 6.7%** |

2. **`TTFT p50` 从 `36.24s → 23.56s`（`-35.0%`），`TTFT p90` 从 `109.28s → 82.50s`（`-24.5%`）**；`avg_p_import p90` 从 `55.71s → 9.92s`（`-5.6×`）。

3. **借出方显存压力显著缓解**：硬停顿（`KV≥50%`）从 `26.7% → 9.1%`（`-66%`）、高水位硬停顿（`KV≥70%`）从 `18.3% → 6.7%`（`-63%`）；`guard=0.55` 下借出方前缀缓存自旋查询 `spin_q` 从 `229.4M → 8.9M`（`-25.8×`）。

4. **关键认知纠正**：此前 handoff 文档中“`h1` 每轮支付 `~20s` Mooncake L3 重载”的表述**不成立**。实测 Mooncake DRAM → HBM 的 RDMA 加载本身仅 **`0.6–0.85 s/请求`（`18–23 GB/s`，`300–580 GB`/秩/10min）**。真正的 `~20s` 来自**高分组元数据放大 + DP/EP 锁步 + 同步写回屏障 + 导出租约排队**四层控制面开销（详见第 3 节）。

5. **全部 80 卡实测均 `0` 错误、`0` P 抢占、`0` D 抢占**；全部实验在 `tmux` 中托管执行，结束后 10 节点 GPU 已统一清理（MooncakeStore 保留在线）。

---

## 2. 宏观原理：两阶段修复的计算机系统机制

### 2.1 阶段 1（根因 A）：0-Token 导入的两层策略失配

在异构 Prefill/Decode 解耦架构中，远端计算节点完成长上下文 KV 计算后向本地借出节点执行 0-token 异步显存导入时，若底层传输为亚秒级而端到端延迟达数十秒，本质是**控制面两层策略失配**：

1. **路由层过早绑定与优先级倒置**：在远端计算开始前数十秒提前锁定目标借出节点，会导致真正开始导入时目标节点显存水位已剧烈漂移；若二次选址把“当前无在途计算请求”排在“物理空闲显存余量”之前，且低估导入时的瞬时全量块需求，系统会持续把大体积导入投递给“算力空闲但显存已满”的节点。
2. **调度器层悲观全量预留与双水位叠加**：普通异步加载请求传输完成后仍需本地分块计算并动态增长显存，故为其扣除所有在途预填充的**全序列剩余块数**、前瞻加载水位（Lookahead Watermark）与准入保护水位（Admission Watermark）。但 0-token 导入在分配完成后不再产生任何前向计算增长，沿用悲观预留会使节点即便有超过一半物理空闲显存也拒绝导入，并把远端导出租约槽位长期锁死。

**修复机制**：两阶段解耦（远端计算槽位准入与本地着陆选址分离）+ 有界滑道预留（Bounded Runway）+ 软水位着陆带（Landing Strip）。

### 2.2 阶段 2（根因 A′）：高分组分页元数据的乘法级放大

在多分组紧凑显存布局（Multi-Group Packed KV Layout）与 `DP+EP` 锁步执行结合的长上下文系统中，单条序列跨越数万物理块、数十注意力层被建模为独立 KV 分组时，控制面元数据沿“层数 × 块数”二维呈**乘法级膨胀**（百万量级 Python 对象操作）：

1. **紧致捆绑索引与惰性物化（Compact Bundle Indexing + Lazy Materialization）**：同构分组共享同一组物理块且联合提交/命中时，为每块重复写入 \(G\) 条带分组后缀的哈希键会使注册/淘汰操作放大 \(G\) 倍。收敛为“单代表键 + 整组完备标记”的紧致表示，仅在单层局部驱逐/重定位时按需展开，可将 `O(G·N) → O(N)`。
2. **批量分配/释放与位图占位（Bulk Acquire/Free + Bitmask Occupancy）**：同构分组对齐到同一连续后缀时，以整组批量申请/批量引用计数增减替代逐层循环，用整数位图替代每块独立 `set`，同样 `O(G·N) → O(N)`。
3. **连续物理切片预合并（Precomputed Contiguous Slice Coalescing）**：跨层打包布局中若同块内各层字节区域地址连续且块号同构，可预先把多层偏移合并为单一连续区间，消除逐块 × 逐层的地址拼接循环。
4. **已加载前缀跳过 + 写回解耦（Loaded-Prefix Save Skip + Async Post-Dispatch）**：对已确认从外部内存池命中的前缀区间直接推进写回起始偏移，关闭步尾同步队列排空屏障并开启后置元数据派发，消除对十万级已存键的重复查重与 `DP+EP` 步尾阻塞。
5. **锁步木桶效应**：`DP4+EP4` 共享通信组时，每步墙钟由各秩控制面开销最大值 \(\max_i T_{\text{host}, i}\) 决定。单秩 1–1.8s 的主机停顿会把整组步周期拖到 `3.5 s/step`；把主机开销压至 `~100ms` 后步周期回落至 `~1.5 s/step`。

---

## 3. 代码实现：具体文件与关键改动

### 3.1 阶段 1：根因 A（`p_import` 阻塞 + `ukv_import` 预留放宽）

| 文件 | 关键改动 |
| :--- | :--- |
| `trees/.../vllm/v1/core/sched/scheduler.py` | 新增 `_import_reserved_blocks()`（受 `UNIFIED_KV_IMPORT_MAX_RESERVE_BLOCKS` 控制，默认 `8192` 块 ≈ `7.2%` 池，无在途计算时为 `0`），替代对全序列剩余块的无界累加；`_admit_waiting_imports()` 与 `schedule()` 的 `is_unified_kv_import` 分支移除 `_with_load_lookahead_watermark(...)`，并 `allocate_slots(..., has_scheduled_reqs=False)` 关闭 `watermark_blocks`。 |
| `scripts3m/ukv_pair_proxy_leash.py` | 遥测补充解析 `vllm:num_requests_running`（`live_p_run`）；账本拆分为 `direct_inflight` / `import_inflight` / `import_inflight_frac`；新增 `_leash_import_need_frac()`（按 `cdiv(n,16)+cdiv(n,64)` 精确全量块数）、`_leash_eff_import_kv()`、`_acquire_helper_slot()`（仅锁 h1 租约）、`_acquire_import_lender_slot()`（h1 算完后基于 0.2s 遥测动态探测 `eff_kv + need ≤ leash_import_kv_cap`）；`at_live`/`ft_live` 接入 `--leash-local-kv-guard` 软水位护栏；暴露 `import_probe_{fast_hits,waits,wait_s_sum,timeouts}`。 |
| `scripts3m_mistral4/run_3p2d_mistral4_leash.py` | `--metrics-poll-interval` 默认降至 `0.2s`；新增并透传 `--leash-local-kv-guard`、`--leash-import-kv-cap`、`--leash-import-probe-timeout`、`--import-max-reserve-blocks`；实时日志增加 `probe=<waits>/<wait_s>`。 |

### 3.2 阶段 2：根因 A′（控制面元数据放大 + `h1` 同步写回屏障）

| 文件 | 关键改动 |
| :--- | :--- |
| `trees/.../vllm/v1/core/block_pool.py` | 新增 `_compact_bundle_blocks` 与 `_materialize_compact_bundle()` 惰性展开；`cache_full_blocks_bundle()` 与 `_remove_cached_block_hashes()` 对完整捆绑块仅维护单一代表键（`_prefix_counts` 一次性加/减整组数）；新增 `free_blocks_multi(blocks, ref_dec)` 批量引用递减，并兼容 `capture_frees` / `release_captured_frees` 三元组延迟释放；`recount_block_key_groups` / `indexed_block_key_groups` / `relocate_block_keys` / `swap_block_keys` / `uncache_if_duplicate` / `evict_block_groups_keys` / `evict_block_suffix_keys` 全部对紧致条目做惰性物化或整体快路径；`reset_prefix_cache()` 清理新索引。 |
| `trees/.../vllm/v1/core/kv_cache_coordinator.py` | `allocate_new_blocks()` 增加 `acquire_bundle()` 整组批量路径（≥32 块且全部同构分组对齐时启用）；`free()` 增加 `free_bundle()` + `free_blocks_multi()` 整组批量回收；`evict_block_slots()` / `restore_block_keys()` / `pin_export_blocks()` 兼容紧致捆绑条目（`_compact_bundle_blocks.get(bid) == page_hash`）。 |
| `trees/.../vllm/v1/unified_kv/bundle_allocator.py` | `_RequestBundle.holders` 从每块 `set[int]` 改为整数位图（`bit_count()` 取占用度）；新增 `acquire_bundle()`（整组批量申请 + 一次性引用计数）与 O(1) `free_bundle()`。 |
| `trees/.../mooncake/store/worker.py` | 新增 `_coalesced_fast_slices()` 预合并同构连续层切片；`RecvThread._handle_request()` 在单一连续切片且块号同构时走免循环快路径（33K 块 × 35 层免 116 万次 `prepare_value`）；`StoreSendThread._handle_request()` 接入 `req_meta.save_start_offset`，跳过已加载前缀。 |
| `trees/.../mooncake/store/data.py` | `ReqMeta` 新增 `save_start_offset` 字段，`from_request_tracker()` 透传。 |
| `trees/.../mooncake/store/scheduler.py` | 新增 `_skip_save_offset()`（按 `_ext_loaded_tokens` 与 `_had_kv_load_failure` 计算已加载前缀对齐值），在三处 `from_request_tracker()` 调用点注入。 |
| `scripts3m_mistral4/run_3p2d_mistral4_leash.py` | `launch_standalone_free_p()` 中为 `h1` 补齐 `UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees`；`UNIFIED_KV_STORE_SYNC_FINAL_PUT` 从 `1 → 0`；`h1 dp0` 开启 `VLLM_EC_PHASE_TRACE=1`。 |

---

## 4. 单机微基准：Mistral-4 真机规模（63 分组 × 37,000 块）

| 操作 | 优化前 | 优化后 | 提速 |
| :--- | :---: | :---: | :---: |
| `C4ABundleAllocator.acquire` → `acquire_bundle` | 597.1 ms | **12.5 ms** | **47.8×** |
| `BlockPool.cache_full_blocks_bundle` | 1,004.4 ms | **19.0 ms** | **52.9×** |
| `free_request + free_blocks` → `free_bundle + free_blocks_multi` | 210.2 ms | **3.6 ms** | **58.4×** |
| `get_new_blocks` 驱逐 37K 缓存块（×63 键） | 900.1 ms | **26.4 ms** | **34.1×** |
| `RecvThread` 连续切片准备（33K 块 × 35 层） | 609.0 ms | **23.8 ms** | **25.6×** |
| **单请求控制面纯 Python 合计** | **3,320.8 ms** | **85.3 ms** | **38.9×** |

**正确性验证**：紧致捆绑条目在 `get_cached_block`（联合命中）、`evict_block_groups_keys`（单层局部驱逐后整组自动失效并正确降 `_prefix_counts`）、`get_new_blocks` 驱逐（`_compact_bundle_blocks` / `_prefix_counts` / `_cache` 全清空）三条路径上均通过断言；`free_blocks_multi(reversed(blocks), 63)` 后 `ref_cnt == 0` 且空闲块数精确回到 `POOL_SIZE - 1`；`_coalesced_fast_slices` 产生的 `(base, stride, nbytes)` 与 `_prepare_coalesced_value` 在块 0 / 17 / 33021 上数值逐位一致。

---

## 5. 真机内部验证（`ab_p32_rootA_fastcp_guard55`, `h1 dp0`）

| 指标 | 优化前（`ec-phase` 追迹） | 优化后 | 提速 |
| :--- | :---: | :---: | :---: |
| `ec-phase postdisp`（`cache_blocks` 注册） | 1,058–1,379 ms | **0.0–37.2 ms** | **30×–100×** |
| `ec-phase update`（`update_from_output` + `free_blocks`） | 966–1,228 ms | **0.1–124 ms** | **10×–100×** |
| `Mooncake save_exists` 每 RPC 检查键数 | 100K–208K keys（80–120 ms） | **231–693 keys（0.53–0.95 ms）** | **~200×** |
| `h1` 锁步步频 | 3–4 steps / 13s（`~3.5 s/step`） | **6–7 steps / 10s（`~1.5 s/step`）** | **2.3×** |
| Mooncake `load_get`（读取耗时；未测出其中有多少让显卡空等） | 657–844 ms/req | 657–844 ms/req | 不变 |

注：`ec-phase` 中 `wait` 仍达 `0.4–4.0 s`，这是 `DP4+EP4` 通信组内其他秩（借出方或对端 PP）的锁步等待，属跨秩同步而非本秩主机开销。

---

## 6. `h1` 秩状态分解（Profiling 窗内 4 秩 × 全部采样）

| 运行 | 有运行中请求 | 有等待请求且缓存占用 ≥70% | 有等待请求且缓存占用 <70% | 无运行或等待请求且缓存占用 ≥70% |
| :--- | :---: | :---: | :---: | :---: |
| `ab_p32_baseline_lwfree` | 30.2% | 4.7% | 7.8% | 12.5% |
| `ab_p32_atlive_cap85` | 23.3% | 11.2% | 9.9% | 19.0% |
| `ab_p32_rootA_noguard` | 31.9% | 9.5% | 15.5% | 13.4% |
| `ab_p32_rootA_fastcp_noguard` | 22.8% | 5.6% | 8.2% | 20.7% |
| **`ab_p32_rootA_fastcp_guard55`** | **38.8%** | **5.2%** | **6.0%** | 21.1% |

推荐配置中，采样时有运行中请求的比例从 30.2% 升到 **38.8%**。6.0% 表示有请求在等且缓存占用低于 70%；仅凭这两个条件无法知道它是否在等 Mooncake，也不能据此计算显卡空等时间。

---

## 7. 当前环境、集群与代码状态

### 7.1 集群拓扑（10 节点 × 8 卡 H20-3e，全部空闲，两套 MooncakeStore 在线）

| 集群 | 角色 | 主机 IP（SSH 端口 `36022`） | GPU / 端口 |
| :--- | :--- | :--- | :--- |
| **Cluster A** | Lender Pair `g1` | `28.12.25.175` (PP0) + `28.12.25.81` (PP1) | GPUs 0–7, P:`8100..8103`, D:`8200` |
| **Cluster A** | Lender Pair `g2` | `28.12.128.166` (PP0) + `28.12.131.87` (PP1) | GPUs 0–7, P:`8100..8103`, D:`8200` |
| **Cluster A** | Free P `h1` | `28.12.128.85` (PP0) + `28.12.27.86` (PP1) | GPUs 0–3, P:`8100..8103` |
| **Cluster B** | Lender Pair `g1` | `28.12.24.218` (PP0) + `28.12.128.37` (PP1) | GPUs 0–7, P:`8100..8103`, D:`8200` |
| **Cluster B** | Lender Pair `g2` | `28.12.27.154` (PP0) + `28.12.27.87` (PP1) | GPUs 0–7, P:`8100..8103`, D:`8200` |
| **Cluster B** | Free P `h1` | `28.12.128.85` (PP0) + `28.12.27.86` (PP1) | GPUs 4–7, P:`8300..8303` |

MooncakeStore：Cluster A `28.12.25.175:50061`（pool `19552`）、Cluster B `28.12.24.218:50062`（pool `19553`），均 `6 × 600 GB`。

### 7.2 已修改资产与最终 MD5（已同步全部 10 节点）

| 文件 | 最终 MD5 | 阶段 |
| :--- | :--- | :--- |
| `trees/kc1_mistral4_p16_dp4_786k_leash/vllm/v1/core/sched/scheduler.py` | `18024ee5be6ecdd64d2f6a8a43c1c42c` | 阶段 1 |
| `scripts3m/ukv_pair_proxy_leash.py` | `fed2963cfababd6fa1f890ac588baa1a` | 阶段 1 |
| `trees/.../vllm/v1/core/block_pool.py` | `c460448a7871ec20868439e483d12c35` | 阶段 2 |
| `trees/.../vllm/v1/core/kv_cache_coordinator.py` | `dac34c7525d1f411873479de5afe81be` | 阶段 2 |
| `trees/.../vllm/v1/unified_kv/bundle_allocator.py` | `d15265a361cf689bb6ec5cd3862c7e12` | 阶段 2 |
| `trees/.../mooncake/store/data.py` | `b1aaf10fd6bdc2472a80d5526d844798` | 阶段 2 |
| `trees/.../mooncake/store/scheduler.py` | `791f8de608352c18d3fbe82d08b246ff` | 阶段 2 |
| `trees/.../mooncake/store/worker.py` | `6caff3ae25f639efc00b6b82c30ad3f2` | 阶段 2 |
| `scripts3m_mistral4/run_3p2d_mistral4_leash.py` | `2870b12fc191400e0f863ca7d23dd25d` | 阶段 1 + 2 |
| **6 个树文件组合校验** | `1d6183487f9bb5add0d27036a890c2d8` | 阶段 2 |

### 7.3 运行目录与复现命令

所有运行位于 `/dockerdata/ukv3m/agentx_repro/runs12n/leash_3p2d_mistral4_512k_20261206/`：

```
ab_p32_baseline_lwfree          # 无约束 Baseline（lw_free）
ab_p32_atlive_cap85             # 原自适应 LEASH（at_live θ=20, spill=0.85）
ab_p32_rootA_noguard            # 阶段 1（根因 A）
ab_p32_rootA_fastcp_noguard     # 阶段 1 + 2（guard=0.0）
ab_p32_rootA_fastcp_guard55     # 阶段 1 + 2（guard=0.55，推荐配置）
```

驱动脚本 `/tmp/run_fastcp_dual_p32.sh`（双集群并行，含 10 节点统一清理）。关键参数：

```bash
--parallel 32 --duration 600 --grace 240 --lend-frac 0.0 \
--leash-policy at_live --leash-theta 20 \
--leash-spill-kv-cap 0.85 --leash-local-kv-guard 0.55 \
--leash-import-kv-cap 0.96 --leash-import-probe-timeout 20.0 \
--import-max-reserve-blocks 8192 --metrics-poll-interval 0.2 \
--benchmark-id <全新未污染 ID> --also-run-20k-gate \
--skip-cleanup-before --keep-mooncake --leave-servers-up
```

观测与审计：

```bash
/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python \
  /dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/inspect_leash_run.py <run_dir>
```

### 7.4 已踩过且严禁复发的坑

1. **双集群并行必须带 `--leave-servers-up`** 并在外层 `wait` 两边都结束后统一清理；若某一方先结束并跑 `safe_cleanup_host` 会误杀另一方的共享 `h1` 进程。
2. **严禁复用已跑过 Profiling 的 `benchmark_id`**（会让 Profiling 冷请求伪命中 MooncakeStore）。
3. **严禁给无约束 Baseline 挂 `LeashLedger`**（`UNIFIED_KV_LEASH_LEND_FRAC` 必须为 `0`）。
4. **必须保留 `"engine_ttl": 86400.0`**：`P = 32` 的冷 Warmup + Profiling 总时长会超过 60 分钟，默认 `3600s` 会让 NIXL 驱逐远程引擎并永久卡死。
5. **所有 GPU 实验必须在 `tmux` 中运行**；严禁 `killall`，统一用 `ps + awk + xargs -r kill -9`。
6. **`h1` 侧修改 `_compact_bundle_blocks` 相关逻辑后必须做三项断言验证**：联合命中一致、单层局部驱逐后整组失效、驱逐后索引全清空。任一失败即为静默 KV 错误（解码出“看似合理”的乱码），不可放行。

---

## 8. 剩余问题与备选方向

### 8.1 本地显存命中率：保留观测，不作为优化目标

每个辅助计算位置最多同时保留约两条 52 万词元的完整会话；更多会话轮换时，本地命中率低并不意外。要重新考虑固定会话路由，先证明数据来晚时显卡确实没有其他预填充可算，并量出这段空等。第 0 节说明了现有记录缺哪一段证据。

### 8.2 等接收位置：有超时，但原因不止一种

推荐配置下有 15 次等满 20 秒，关闭本地保护水位的对照配置有 20 次。不能把超时一概归为物理显存不足。例如，一条约 55.9 万词元的请求需要接收端缓存池的 38.3%；等待期间，一个位置实测已用 51.1%，二者相加是 89.4%，低于 96% 的上限。但该位置仍在处理其他请求，代理再预留 7.2 个百分点后超过上限。这证明预留规则参与了判断，不证明它可以安全取消。

**建议**：推进 handoff 文档的方案 1B（Zero-Import Handoff / 免回导跨节点 Peer-Fetch），彻底免除“把 520K 冷页导回借出方 HBM”，使送去 `h1` 的请求真正 0 字节占用借出方显存。注意日志中 `UKV install SKIPPED: peer_fetch_enabled=False` 表明 `h1` 的 peer-fetch 通路当前被显式关闭（`UNIFIED_KV_PEER_FETCH=0`），这是方案 1B 的现成开关。

### 8.3 可选：`ec-phase wait` 仍达 `0.4–4.0 s`

这是 `DP4+EP4` 通信组内最慢秩的锁步等待。若进一步将借出方（同样是 `DP4+EP4`）的控制面也做同等优化（本轮的 `block_pool` / `bundle_allocator` / `coordinator` 改动已全节点生效，故借出方应已受益），或改用 `TP4` 拓扑，`h1` 单步时间仍有下降空间。

### 8.4 可选：备选论文赛道（对齐模拟器 \(C/L\) 比例）

若在 Mistral-4 `512K` 上继续受限于“单请求占 `36% C`”的物理粒度，可切一条对齐 `leash_sim/sim.py` 尺度比的验证曲线（`128K–200K` 上下文，单条占 `10%–14% C`），保留 `fig_baseline_p32_kv_stall_timeline.png` 作为超长上下文显存硬停顿的动机图。

---

## 9. 接续时先看什么

先看第 0 节的逐请求证据。下一次比较以同一推荐配置、同一负载、仅改变是否允许提前放行为准，不以本地缓存命中率验收。分别报告：有几条请求实际提前放行、少排了多久、首字等待和持续吞吐是否改善，以及是否新增错误或显存抢占。第 1 节的历史数字用于对照，不替代这次验证。
