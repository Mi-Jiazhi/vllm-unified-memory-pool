# PP 解码节奏（A2）在 Unified KV D 上的主机开销优化：交接文档

日期：2026-11-06　｜　承接：`pd_dsv4_run/REPORT_pp_bubble_progress.html`（A1/A2/停放的上一阶段报告）

## 0. 现状一句话

A2（每个请求每 `pp_size` 步解码一次、两段流水线并行）在 DSv4 Flash Unified KV 的 D 上，TPOT 从上一阶段的 **39.7 ms** 降到 **28–30 ms**，已追平（多数运行略优于）A1 的 30.6–30.9 ms。
全部改动**尚未提交**，在 worktree `/dockerdata/wt-ukv-ppbubble`（分支 `ukv-q2opt-ppbubble`，HEAD `9f62ece543`）的未提交改动里，另存补丁 `/dockerdata/ppbubble_val/ukv-ppbubble-uncommitted-20261106.patch`。

---

## 1. 背景与问题

### 1.1 原理

流水线并行解码时，两段轮流等对方的采样 token，形成空泡。A2 把请求分成 `pp_size` 个微批交替调度，空泡消失，但每个 token 要走 `pp_size` 步。只有当每步主机工作 \(C\) 小于半批 GPU 前向 \(G(B/2)\) 时 A2 才赢：

\[
\mathrm{TPOT_{A2}} \approx 2\cdot\max\big(C(B/2),\,G(B/2)\big)
\]

Unified KV 部分驻留的 D 是主机受限的，\(C\) 和 \(G\) 同量级，所以上一阶段 A2 比 A1 慢约 30%。
本阶段拆出 \(C\) 里能消掉的三块：

1. **增量缓存的工作集抖动**：持久化批次、注意力元数据复用都假设相邻两步请求集合相同；A2 下相邻两步完全不重叠，缓存每步失效。
2. **步边界的同步过度**：换微批时，为防止上一微批还在飞的 writeback 写坏共享 GPU 块表，每步开头要阻塞等完上一步所有 writeback。
3. **暂存槽复用时的同步过度**：延后边界后的第一次取页会等完上一步所有 writeback，而不只是这个槽的上一个读者。

还没动的大头是"前向主机驱动"（逐层的 UKV 控制面：检测缺页、发起取页、两遍注意力、准入、写回、等暂存槽），占第 0 段 worker 时间约一半。

### 1.2 术语对照

| 本文用语 | 含义 |
|---|---|
| A1 | `VLLM_PP_SKIP_FINISHING_BROADCAST`（默认开）：P 端跳过无人读的采样 token 广播 |
| A2 / cadence | `VLLM_V1_PP_DECODE_CADENCE=1`：每个请求每 `pp_size` 步解码一次 + 旁路流 token ring |
| 停放（park） | 上一阶段 commit `9f62ece543`：本步轮空的请求整步存出/写回块表行 |
| 相位批次（phase batch） | 本阶段第 2 项：每个 cadence 相位一份持久化批次 |
| 汇缓冲（sink） | 本阶段第 3 项：原生 writeback 的 GPU 补丁被重定向到的、无人读取的缓冲 |
| 第 0 段 / 第 1 段 | PP stage 0 / 1；py-spy 采的是各段 TP rank 0 的 worker |

---

## 2. 结果总览

负载统一为：DSv4 Flash，P、D 各 PP2×TP2（单机 8×H20，P 用 GPU 0–3，D 用 4–7），`decode:96:1:2000:64`（96 条请求、64 并发、2K 上下文），输出 1024 token。所有运行 0 请求错误。

| 时间 / 会话 | 配置 | 代码树 | TPOT 均值 | 输出吞吐 | 运行目录（`runs/` 下） |
|---|---|---|---|---|---|
| 11-05 上一阶段 | A1 | tree_frozen4 | 30.6 ms | 1342 | `M2_pp2_park4_dec2k_a1` |
| 11-05 上一阶段 | A2 + 停放 | tree_frozen4 | 39.7 ms | 1070 | `M2_pp2_park4_dec2k_a1a2` |
| 11-05 22:28 | A2 + 停放 + 第 1 项 | tree_frozen5（`VLLM_PP_PHASE_BATCHES=0`） | 38.6 ms | 1109 | `M2_pp2_phase5_dec2k_a1a2_park` |
| 11-05 22:28 | A2 + 第 1、2 项 | tree_frozen5 | 34.3 ms | 1208 | `M2_pp2_phase5_dec2k_a1a2_phase` |
| 11-05 22:43 | A1 | tree_frozen5 | 30.7 ms | 1343 | `M2_pp2_phase5_dec2k_a1` |
| 11-06 03:13 | A2 + 第 1–3 项 | tree_frozen6 | 30.4 ms | 1326 | `M2_pp2_phase6_dec2k_phase6` |
| 11-06 03:22 | A2 + 第 1、2 项（对照） | tree_frozen5 | 34.1 ms | 1211 | `M2_pp2_phase6_dec2k_phase5` |
| 11-06 03:41 | A1 | tree_frozen6 | 30.8 ms | 1343 | `M2_pp2_phase6_dec2k_a1` |
| 11-06 04:41 ※ | A2 + 第 1–4 项 | tree_frozen7 | 28.7 ms | 1407 | `M2_pp2_phase7_a2_t7` |
| 11-06 04:51 ※ | A1 | tree_frozen7 | 30.6 ms | 1362 | `M2_pp2_phase7_a1_t7` |
| 11-06 04:58 ※ | A2 + 第 1–3 项 | tree_frozen6 | 28.3 ms | 1418 | `M2_pp2_phase7_a2_t6` |
| 11-06 05:04 ※ | A1 | tree_frozen6 | 30.9 ms | 1336 | `M2_pp2_phase7_a1_t6` |
| 11-06 05:46 | A2 + 第 1–3 项 | tree_frozen6 | 30.4 ms | 1323 | `M2_pp2_phase7r_a2_t6` |
| 11-06 05:52 | A2 + 第 1–4 项 | tree_frozen7 | 28.0 ms | 1438 | `M2_pp2_phase7r_a2_t7` |

※ 这四次用 combo driver：先跑串行贪心精度驱动（4 个 LongBench 样本，12K–44K），再跑同一 perf 负载。

读法：

- 第 1 项单独约 −1 ms；第 2 项约 −4 ms；第 3 项约 −4 ms（34.1 → 30.4，同会话对照）。
- 第 4 项（缩窄第一次取页的 retire）：tree7 两次 28.7/28.0，tree6 同期 28.3/30.4。**单次运行之间有约 2 ms 波动（像是 28.x / 30.x 两档）**，现有样本不足以定量，只能确定没有退化。
- A1 在所有树上都稳定在 30.6–30.9 ms，说明这些改动没有影响 A1。

---

## 3. 改动详解

下面每项先讲原理，再讲代码。行号会变，以函数名为准。

### 3.1 第 1 项：注意力元数据"每布局一份"复用计划

**原理。** 稳态解码的元数据可以从上一步同布局的结果刷新，不必完整重建。A2 下两个相位交替，原来单槽的复用计划每步都未命中。改成按布局保存多份计划。前提是刷新路径不能假设"后端自有缓冲里还是本布局的内容"，因为另一个相位的构建会覆盖它们。

**代码。**

- `gpu_model_runner.py`
  - `_steady_decode_attn_plans`：`OrderedDict` LRU，键是布局 `(num_reqs, num_reqs_padded, num_tokens_padded, request_ids, generations)`。容量 `_steady_decode_plan_capacity` 在开启 cadence 时为 `pp_size`，否则为 1。
  - `_steady_decode_last_layout`：给未声明多布局安全的计划用，退化成原来"只能复用紧邻上一次"的语义。
  - `_build_attention_metadata`：查表、刷新；非稳态构建时调用 `_clear_steady_decode_attn_plans`。
  - `_record_steady_decode_attn_plan`：插入计划并做 LRU 淘汰；`_SteadyDecodeAttnPlan.multi_layout` 记录"计划里所有 builder 是否都声明多布局安全"。
  - `_refresh_steady_decode_attn_metadata`：**补上 `token_buffer.sync_rows`**。原来只有完整构建会做这一步，多计划交替时不补会让 UKV token buffer 的行号映射错位。
- `vllm/v1/attention/backend.py`：新增类属性 `steady_decode_refresh_multi_layout`（默认 False），并更新 `refresh_steady_decode` 的契约说明。
- 各后端（都声明了 `steady_decode_refresh_multi_layout = True`）：
  - **DSv4 sparse MLA**（`models/deepseek_v4/sparse_mla.py`）：类共享的 `req_id_per_token` 缓冲增加按内容缓存（`_req_id_cache_value`），内容相同就跳过上传；刷新时调用 `_shared_req_id_per_token` 重新确立内容。
  - **Compressor**（`models/deepseek_v4/compressor.py`）：`_token_to_req_host` 在内容相同时复用同一个 pinned 张量；刷新时由缓冲属主（`token_to_req_indices` 的 data_ptr 匹配者）在映射对象变化时重新上传；新增 `_token_to_req_src`。
  - **Indexer**（`attention/backends/mla/indexer.py`）：`decode_lens_buffer` 按布局键 `_steady_decode_lens_layout` 判断，变了就重算。
  - **SWA**（`attention/backends/mla/sparse_swa.py`）：decode group 每步本来就因 query 布局对象变化而重算，只需声明。
- FlashMLASparse（V3.2）没有声明，保持单布局语义。

**开关。** 沿用 `VLLM_STEADY_DECODE_REFRESH`（默认 1）。

### 3.2 第 2 项：每个 cadence 相位一份持久化批次

**原理。** 不再每步整批换出换入，而是每个相位各有一份 CPU 侧行状态（token、采样参数、块表 CPU 行等）。GPU 块表和 slot mapping 只有一份，各相位共享，因为 FULL CUDA graph 按地址读它们。哪个相位接管 GPU 行，就先把自己的行整体上传一次。

**代码（`gpu_model_runner.py`）。**

- `_init_pp_phase_batches`（在 `initialize_kv_cache` 里调用）：创建 `pp_size` 份 `InputBatch`；其余相位通过 `MultiGroupBlockTable.share_device_buffers`（`block_table.py`）共享第 0 份的 GPU 缓冲，并复制 incremental-commit 标记。
  - 启用条件：开启 cadence、`VLLM_PP_PHASE_BATCHES=1`、非 pooling、无 LoRA、`UNIFIED_KV_DRAIN_AT_STEP_START=1`。
- `_select_pp_phase_batch`（在 `_update_states` 里，处理完已结束请求之后调用）：
  - 选出已持有本步最多请求的相位批次；平手时选请求更少的。
  - 其他相位里属于本步的请求通过 park 迁移过来，保留块表行；被抢占或恢复的请求做快照后移除。
- 调度器重发了 `all_token_ids` 的请求（说明错过了自己的轮次）会被并入 unscheduled 集合，走重新加入路径，从而读取重发的 token。
- `_batch_holding(req_id)`：结束、快照、streaming 更新都改为在持有该请求的相位批次上操作。
- `_claim_device_block_tables`（在 `_commit_block_table` 和 dummy run 提交前调用）：把当前相位的行全部标脏，让提交整体上传。第 3 项之后改成每次提交都这么做。
- 静态缓存按相位批次暂存在 `_pp_phase_static_caches`；slot mapping 缓存的键改用第 0 份块表（GPU 共享）。
- `post_kv_cache_wake_up` 会对其他相位重新做 share 并重新注册汇缓冲。
- `envs.py` 新增 `VLLM_PP_PHASE_BATCHES`（默认 1，只在 cadence 下生效）。

**效果（py-spy，第 0 段）。** `_update_states` 的占比从 21% 降到 1.3%。

### 3.3 第 3 项：换相位时不再在步开头等完上一步的 writeback（汇缓冲）

**原理。** 共享 GPU 块表变成纯缓存，权威副本是各相位的主机行。原生 writeback 对设备侧的补丁一律重定向到无人读取的汇缓冲，只保留主机行补丁；相位每次提交都从主机行整体重传。这样换相位时，旧相位还在飞的 writeback 不会写坏新相位的 GPU 行，步开头的完整 drain 就可以改成延后：等待挪到下一步第一次取页时，和下一步的准备工作重叠。

**为什么不用改 CUDA。** 原生执行器对 `table_gpu` 只写不读（`ukv_writeback_patch_kernel` / `index_copy_`），这个句柄是 Python 每次提交时传进去的。kernel 读的是元数据里的 `block_table_tensor`（共享表）。`unified_kv_block_table_gpu` 本身保持不变，因为 `CommonAttentionMetadata._host_block_table_rows` 的快路径依赖它与 `block_table_tensor` 指向同一块内存。

**代码。**

- `worker_placement.py`
  - `_WRITEBACK_PATCH_SINKS`、`set_writeback_patch_sinks`、`writeback_patch_target`：按设备块表张量的 `id()` 重定向补丁目标。
  - 两个原生提交点改走 `writeback_patch_target`：`_scan_writeback_step_cohorts`（per-step prepare）和 `AdmissionPipeline.submit_writeback`（`submit_plan` 的 args）。
  - `AdmissionPipeline.parked_row_maps` 和 `deferred_writeback_row_maps`：用停放 ticket 的 `task.row_map` 对象身份，判断它属于哪个相位批次。
- `gpu_model_runner.py`
  - `_register_pp_writeback_patch_sinks`：按设备块表布局分配一份汇缓冲（stacked family 一块，standalone 表各一块），所有相位批次的表对象都映射到它。只在 `get_unified_kv_config().enabled` 时生效。
  - `_claim_device_block_tables`：相位模式下每次提交都整体重传。
  - `_unified_kv_rows_stable`：以"持有本步请求的相位批次"为准判断，干净的换相位因此被判为稳定，从而延后 drain。
  - `_retire_writebacks_before_commit`：相位模式下，只有停放的 writeback 属于当前相位时才全量 retire。
- **保守规则**：
  - 有请求结束、新加入、被抢占、恢复、迁移的步，仍然完整 drain。
  - 同一相位连续两步时，提交前先 retire 自己的 writeback 再重传。
  - 延后只在原生 ledger 路径下发生（`_writeback_retire_deferrable` 要求 native ledger）。

**代价。** 多一份与设备块表等大的显存。

### 3.4 第 4 项：延后边界后的第一次取页只等自己的暂存槽

**原理。** 取页复用一个暂存槽时，真正的依赖只有两条：这个槽的上一个读者已经读完；本层上一步的 writeback 已经落地。两条在代码里都已有专门机制：

- **逐层屏障**：每个 C4A 层 detect 之前的 `drain_pending_remaps(wait=True, layer_name=...)`，等到本层任务达到 terminal 状态。
- **按分区 retire**：而且 arena 拒绝重复占用未释放的分区。原生 ledger 在提交时还会挡住同层、块表或暂存区重叠且未完成的前驱任务。

DSv4 每次取页事件只占一个分区。原来"第一次复用时全部 retire 并全局 drain"是从早期"步边界全部 retire"继承下来的保守做法。

**代码（`worker_placement.py`）。**

- `AdmissionPipeline.retire_staging_partition`：去掉 `_retire_deferred` 分支，统一只 retire 本分区的停放任务。
- `_retire_deferred` 的含义改为"上一个步边界是延后的"，只在提交前的判断里使用。
- `retire_deferred_writebacks`（提交前、dummy run 用）仍然全量等待。

**效果。** py-spy 显示每步 retire 总等待不变（第 0 段每步采样 0.227 → 0.238）：第一次取页处的全量等待（0.098）没了，但后面各层取页时等"8 个事件之前那一层"的 writeback 同量增加。也就是说，卡住主机的是每个槽上一个读者本身还没读完（多槽轮转同时限制了主机能领先 GPU 多远），而不是那些多出来的任务。TPOT 变化在噪声内，见第 2 节。

---

## 4. 相位模式下必须保持的不变式

1. **(I1)** 共享 GPU 块表只由 runner 写入：提交时的 H2D、padding 行置 NULL、Compressor 的 clamp。原生 writeback 只写主机行和汇缓冲。
2. **(I2)** 相位 X 提交读取自己的主机行之前，X 的所有 writeback 都已 retire（主机行补丁已落地）。由 `_retire_writebacks_before_commit` 保证；同时延后边界后的复用点也会按分区 retire。
3. **(I3)** 相位 X 的行被改位置（remove / condense / park / 迁移）之前，X 停放的 writeback 都已 retire。由"有请求进出的步一律完整 drain"保证。
4. **(I4)** 相位模式下每次提交都整体重传当前相位的行，因为原生补丁不再写共享表。
5. 一个请求同一时刻最多只在一个相位批次里。
6. 非活跃相位的 `batch_update_builder` 可以累积 removed，直到它再次成为活跃相位时才 condense / refresh。前提是活跃时每步都以 `condense()` + `refresh_metadata()` 收尾。

---

## 5. 正确性验证

| 验证 | 结果 | 产物 |
|---|---|---|
| Qwen3-0.6B PP2 逐 token 等价（`VLLM_BATCH_INVARIANT=1`，96 条混合请求） | 相位批次与原路径 3835 token 完全一致 | `/dockerdata/ppbubble_val/bi_pp2_phase.json` vs `bi_pp2_orig.json`，`eq_phase.log` |
| 同上，KV 限 140 块强制抢占（`PPB_BLOCKS=140 PPB_MAXLEN=2048`） | 相位批次（6 次抢占）、停放、原路径三者 96/96 一致 | `pre_pp2_phase.json`、`pre_pp2_park5.json`、`pre_pp2_orig5.json` |
| UKV 共享设备块表不变式插桩（汇缓冲开） | 4 个 rank 各 4,600 步，共享表被改动 **0 格** | `M2_pp2_phase6_dec2k_chk_sink/decode.log`（`UKV phase devcheck`） |
| 阳性对照（汇缓冲关） | 每 rank 4,400 步中 3,866–3,923 步被改动，37,902–44,990 格；**请求错误仍为 0** | `M2_pp2_phase6_dec2k_chk_nosink/decode.log` |
| 单测 | 新增十余个用例（见 7.3）；与改动前的树逐一对比失败集合，无新增失败，并修好 27 个原本就因 fake runner 过期而失败的用例 | — |
| 端到端 | 上表所有运行 0 请求错误；长上下文串行贪心输出可读、连贯 | — |

插桩只存在于 `/dockerdata/ppbubble_val/tree_frozen6chk`（环境变量 `VLLM_PHASECHK=1`、`VLLM_PHASECHK_NOSINK=1`），工作树没有这段代码。做法：每步前向前快照共享 GPU 块表的 `[:num_reqs]` 行，下一步开头 `synchronize` 后逐格比对。

**没做 / 做不了的：**

- **UKV 路径上的逐 token 对比**：串行贪心输出在同一棵树的 A1 与 A2 之间也会分叉，部分第二次请求（走 P 端前缀命中）在第 0 个 token 就不同，而这个 token 由 P 端生成。所以这里的输出不可复现，不能拿来当证据。
- 新代码在 32K 长上下文负载（`reuse:2:48:32000:48`）、到达/结束频繁的负载、sleep/wake 下都还没跑过。
- Qwen 等价测试不经过 UKV writeback（第 3、4 项），这两项之后没有重跑。

---

## 6. Profile 结论（py-spy，第 0 段 worker，占 execute_model 采样）

| 环节 | A2 停放（prof3） | 第 1、2 项（prof5） | 第 1–3 项（prof6） |
|---|---|---|---|
| 前向主机驱动 `_model_forward` | 34.8% | 46.0% | 52.4% |
| `_update_states` | 21.2% | 1.3% | 3.2% |
| 注意力元数据 | 17.2% | 18.0% | 16.3% |
| 步开头 drain | 9.0% | 12.1% | 1.4% |
| 准备输入 `_prepare_inputs` | 8.8% | 10.6% | 12.7% |

- 第 3 项之后，原来步开头的等待挪进了前向里第一次取页处（`retire_deferred_writebacks`，7.2%）。主机还是会等，但那时下一步的工作已经排进 GPU，所以 TPOT 降得比 py-spy 占比显示的多。第 4 项去掉了这 7.2%，但等待同量出现在后续各层的取页处（见 3.4）。
- 前向主机驱动内部（prof5）：`retire_staging_partition` 约 18%、`_forward_decode_split` 自身约 17%、取页提交约 13%、准入加写回提交约 12%、检测约 10%、graph 片段回放约 15%。
- 带 py-spy 的运行 TPOT：停放 41.7 → 第 1、2 项 36.3 → 第 1–3 项 31.4 → 第 1–4 项 30.0 ms；A1（prof2）32.9 ms。
- **py-spy 的绝对毫秒不可靠**：GIL 释放的原生等待会被算作 idle 而丢掉。只看相对占比，或按 TPOT 折算成"每步采样数"比较。

---

## 7. 代码与产物位置

### 7.1 代码

| 内容 | 位置 |
|---|---|
| worktree / 分支 | `/dockerdata/wt-ukv-ppbubble`，`ukv-q2opt-ppbubble`，HEAD `9f62ece543`（上一阶段的 5 个提交已在其中） |
| 本阶段改动 | 未提交，14 个文件，+836/−84；补丁 `/dockerdata/ppbubble_val/ukv-ppbubble-uncommitted-20261106.patch` |
| 改动前基线树 | `/dockerdata/ppbubble_val/tree_frozen4`（与 HEAD 只差 `block_table.py` 里一处格式化） |
| 第 1、2 项 | `/dockerdata/ppbubble_val/tree_frozen5` |
| 第 1–3 项 | `/dockerdata/ppbubble_val/tree_frozen6`（与 tree7 只差第 4 项和一处 docstring） |
| 第 1–3 项 + 不变式插桩 | `/dockerdata/ppbubble_val/tree_frozen6chk` |
| 第 1–4 项（= 当前 worktree） | `/dockerdata/ppbubble_val/tree_frozen7` |

### 7.2 改动的源文件

`vllm/v1/worker/gpu_model_runner.py`、`vllm/v1/worker/block_table.py`、`vllm/v1/unified_kv/worker_placement.py`、`vllm/v1/attention/backend.py`、`vllm/v1/attention/backends/mla/indexer.py`、`vllm/v1/attention/backends/mla/sparse_swa.py`、`vllm/models/deepseek_v4/sparse_mla.py`、`vllm/models/deepseek_v4/compressor.py`、`vllm/envs.py`

### 7.3 改动 / 新增的测试

- `tests/models/deepseek_v4/test_per_layer_block_tables.py`：fake runner 补齐属性（修好 27 个原本就失败的用例）；计划断言改为 `_plan(runner)`；新增 `test_steady_decode_keeps_a_plan_per_cadence_layout`。
- `tests/models/deepseek_v4/test_compressor_token_to_req.py`：新增内容复用、被覆盖后恢复。
- `tests/v1/worker/test_gpu_input_batch.py`：`test_shared_device_block_tables_keep_own_host_rows`。
- `tests/v1/worker/test_gpu_model_runner.py`：`test_pp_phase_batches_keep_rows_between_turns`、`test_pp_phase_batch_writebacks_patch_a_sink`。
- `tests/v1/unified_kv/test_worker_placement.py`：停放 writeback 的归属、汇缓冲重定向、相位模式行稳定判定、相位模式提交前 retire 判定；`test_steady_boundary_parks_writebacks_until_next_claim` 改为按分区 retire 的新语义。

### 7.4 脚本与数据（`/dockerdata/ppbubble_val/`）

| 文件 | 用途 |
|---|---|
| `run_ukv_phase5.sh` | tree5：A1 / A2 停放 / A2 相位批次 |
| `run_ukv_phase6.sh` | 不变式检查（汇缓冲开/关）+ tree6 / tree5 性能 |
| `run_ukv_phase6c.sh` | tree6 的 A1 + profile |
| `run_ukv_phase7.sh` | combo（精度 + 性能），tree7 / tree6 × A1 / A2 |
| `run_ukv_phase7r.sh` | 只跑性能的 A2 复测对 |
| `profile_ukv_decode{5,6,7}.sh` | py-spy 采 EngineCore + 两段 worker 各 20 s，输出到 `prof{5,6,7}_ukv_a1a2/` |
| `pyspy_breakdown.py` | 按锚点函数拆分 py-spy raw 输出：`python pyspy_breakdown.py <raw.txt> "<锚点帧前缀>" <深度>` |
| `pp_equiv.py` | Qwen 逐 token 等价测试 |

运行目录都在 `/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027/runs/`，名字见第 2 节表格；带 profile 的运行是 `M2_pp2_phase{5,6,7}_prof_a1a2`。

---

## 8. 复现方法

### 8.1 单测

```bash
cd /dockerdata/wt-ukv-ppbubble
env PYTHONPATH=$PWD /dockerdata/vllm-unified-memory-pool/.venv/bin/python -m pytest -q \
  tests/v1/unified_kv/test_worker_placement.py tests/models/deepseek_v4/test_per_layer_block_tables.py \
  tests/models/deepseek_v4/test_compressor_token_to_req.py tests/v1/worker/test_gpu_input_batch.py \
  tests/v1/worker/test_gpu_model_runner.py -p no:cacheprovider
```

判断有没有回归：在 `tree_frozen4` 上用同样命令跑一遍（`PYTHONPATH` 指向该树），比较两边 `FAILED/ERROR` 的集合。很多失败是原本就有的（V2 runner、opt-125m fixture 的 pydantic 报错、UKV grouping 配置校验等）。

### 8.2 Qwen 等价

```bash
cd /dockerdata/ppbubble_val
CUDA_VISIBLE_DEVICES=0,1 env -u PYTHONPATH HF_HOME=/dockerdata/.cache/huggingface \
  PYTHONPATH=<tree> UNIFIED_KV_CONSERVE_POOL=0 VLLM_USE_V2_MODEL_RUNNER=0 \
  VLLM_BATCH_INVARIANT=1 VLLM_V1_PP_DECODE_CADENCE=1 \
  /dockerdata/vllm-unified-memory-pool/.venv/bin/python pp_equiv.py <tag> 2 <out.json>
# 强制抢占：再加 PPB_BLOCKS=140 PPB_MAXLEN=2048；原路径去掉 VLLM_V1_PP_DECODE_CADENCE
```

### 8.3 UKV P/D 端到端

```bash
# 冻结当前 worktree（本机没有 rsync）
cd /dockerdata/ppbubble_val && mkdir tree_frozenN && \
  (cd /dockerdata/wt-ukv-ppbubble && tar --exclude=.git --exclude=__pycache__ -cf - .) | tar -xf - -C tree_frozenN
# 参考 run_ukv_phase7r.sh：改 VARIANTS / 树路径即可
VARIANTS="a2_t6 a2_t7" ./run_ukv_phase7r.sh
```

`case.sh` 的签名是 `case.sh <name> <ukv> <conserve> <apc> <restore> <store> [VAR=val...]`。每次运行约 5.5–7 分钟，会占满 8 张卡。

---

## 9. 坑

- **`case.sh` 会 unset 所有 `UNIFIED_KV*` / `UKV_*` 开头的环境变量。** 要传给引擎的开关，要么作为 `VAR=val` 位置参数传给 `case.sh`，要么换一个不带这些前缀的名字（插桩因此改成了 `VLLM_PHASECHK`）。`VLLM_*` 可以直接放在 `env` 里传。
- 只杀包装脚本**不会**停掉 `case.sh` 和引擎。要连 API server（`vllm.entrypoints.cli.main serve`，端口 8100/8200）、`run_pd_pp.sh` 和 `VLLM::EngineCore` 一起杀，然后用 `nvidia-smi` 确认显存已释放。
- 在这台机器上跑 Qwen 或非 UKV 测试，要加 `UNIFIED_KV_CONSERVE_POOL=0`（否则配置校验报 "pool conservation requires UNIFIED_KV=1"）和 `VLLM_USE_V2_MODEL_RUNNER=0`（否则默认走 V2 runner，那边 capture 会出错，而且 cadence 只在 V1 上实现）。
- 原生 LRU 扩展 `unified_kv_lru` 是从 venv 的 site-packages 加载的，所有冻结树共用。要改 CUDA 代码，必须另行构建，并通过 `PYTHONPATH` 抢先加载。
- 性能在运行之间有约 2 ms 的波动，要交替多跑几组再下结论；跨会话的绝对值不要直接比。
- 关闭时 `peer_fetch.py:2036` 和 `peer_fetch_negotiation.py:1638` 的 ERROR 回溯是原本就有的关闭噪声。
- ruff format 在 `sparse_mla.py`、`sparse_swa.py`、`block_table.py`（triton kernel 处）、`worker_placement.py`（`_run_writeback_step_prepare`）和几个测试文件里报出的差异是原本就有的，不是本阶段引入的。
- 上一轮讨论里有个结论是错的，已更正：UKV 的置换只发生在**同一请求自己的块**之间（见 `_snapshot_unified_kv_block_ids` 的 docstring），不会改到别的请求的块表行。

---

## 10. 下一步建议（按优先级）

1. **把复用暂存槽时的主机阻塞改成 GPU 流依赖。**
   - 现状：`retire_staging_partition` → `ticket.retire()` → `wait_staging_both_readers_done`，主机阻塞到上一读者 `inputs_retired` + `gpu_retired`，之后才 `release_after_host_sync`。py-spy（prof7）显示这部分每步约 0.24 个采样，约占前向主机驱动的三分之一（两段都是约 34%）。
   - arena 已有 `begin_event(stream_ordered=True)` 和 `release_after_stream` 的围栏机制。需要查清：`inputs_retired` 的读者是谁（主机拷贝线程读的是否就是暂存字节）；原生 writeback 的完成事件能否交给主流 `wait_event`。
2. **前向主机驱动**（第 0 段约一半时间）：`_forward_decode_split` 的逐层 Python 编排（检测 → 取页 → 两遍注意力 → 准入 → 写回）下沉到原生代码，或者跨层批处理。
3. **元数据刷新的逐组固定开销**（约 16%）。
4. **补齐验证**：32K 长上下文、到达/结束频繁的负载、抢占下的 UKV、sleep/wake；第 4 项再交替跑至少 3 组定量。
5. **提交**：建议按 4 项拆成 4 个 commit，带 AI 协作 trailer（见 `AGENTS.md`）；把本文的数据同步进 `REPORT_pp_bubble_progress.html`。
