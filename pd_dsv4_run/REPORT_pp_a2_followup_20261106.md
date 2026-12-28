# PP 解码节奏（A2）后续优化实验报告：主机侧三项 + 相位均衡

日期：2026-11-06　｜　承接：`pd_dsv4_run/HANDOFF_pp_phase_batches_20261106.md`（下称"交接文档"）第 10 节的前三条建议

## 0. 结论

1. 交接文档建议的三项主机侧优化都已实现，测试与基线一致，端到端 0 请求错误；但 **A2 TPOT 没有可测改善**。基线 tree7 三次平均 28.92 ms，新树 tree10 三次平均 29.09 ms，都在当时 28.x/30.x 两档噪声以内。
2. 原因已量化。A2 下每段 GPU 前向约 13 ms，占步周期约 91%，主机侧最多只能回收步间约 1.5 ms 的 GPU 空闲。复用暂存槽时剩下的主机等待主要是写回规划的延迟，它在起流控作用：把超前量放大（16 个暂存分区）反而慢 5 ms，减到 4 个分区也慢 6 ms，默认的 8 个已是最优。
3. **28.x/30.x 两档噪声的来源已查清**：两个 cadence 相位的请求数失衡，失衡程度由到达时机随机决定，之后不会自行恢复。
4. 在调度器里加入**相位均衡**之后，两档噪声消失。4 次运行 TPOT 平均 27.96 ms（27.62–28.43），6 次不均衡运行平均 29.15 ms（28.06–30.22），即平均快约 1.2 ms，最坏情况快约 2.3 ms，输出吞吐从 1351–1386 tok/s 提到 1404–1441 tok/s。

全部改动仍未提交，在 worktree `/dockerdata/wt-ukv-ppbubble`（分支 `ukv-q2opt-ppbubble`）里，叠在交接文档的未提交改动之上。

---

## 1. 结果总览

负载与交接文档一致：DSv4 Flash，P、D 各 PP2×TP2（单机 8×H20），`decode:96:1:2000:64`，输出 1024 token，A2 = `VLLM_V1_PP_DECODE_CADENCE=1` + 相位批次。所有运行 0 请求错误。

| 树 / 配置 | 内容 | A2 TPOT（ms） | 运行目录（`runs/` 下） |
|---|---|---|---|
| tree_frozen7 | 交接文档的状态（第 1–4 项） | 28.97, 28.23, 29.56 | `M2_pp2_phase8_t7_r1/_r2/_r1b` |
| tree_frozen8 | + 暂存槽复用改为流依赖 + padding 行一次置空 | 29.26, 28.47 | `M2_pp2_phase8_t8_r1/_r2` |
| tree_frozen10 | + 第 2、3 项全部 | 28.85, 30.29, 28.14※ | `M2_pp2_phase8_t10_r1b_first/_r1b`、`M2_pp2_span10_a2` |
| tree_frozen8，16 分区 | `UNIFIED_KV_STAGING_PARTITIONS=16` | 34.18, 33.88 | `M2_pp2_phase8_t8p16_r1/_r2` |
| tree_frozen10，6 分区 | | 30.24 | `M2_pp2_phase8_t10p6_r1` |
| tree_frozen10，4 分区 | | 35.06 | `M2_pp2_phase8_t10p4_r1` |
| tree10 + 每相位插桩，均衡关 | | 29.50, 28.06, 29.51, 28.96 | `M2_pp2_bimodal_r1..r4` |
| tree11 + 每相位插桩，均衡关 | `VLLM_PP_DECODE_PHASE_BALANCE=0` | 28.63, 30.22 | `M2_pp2_balance_off_r2/_r4` |
| **tree11 + 每相位插桩，均衡开** | 默认 | **28.43, 27.86, 27.62, 27.94** | `M2_pp2_balance_on_r1/_r3/_r5/_r6` |

※ 带 CUDA event 插桩，开销可忽略。A1（tree10，带插桩）为 30.51 ms，与交接文档的 30.6–30.9 ms 一致，没有退化。

---

## 2. 第 1 项：复用暂存槽时的主机阻塞改为 GPU 流依赖

### 2.1 原理

生产者-消费者共享缓冲的复用，正确性只要求"新写入发生在旧读取完成之后"。新写入如果是由某条 GPU 流上的操作触发的，这个先后关系就可以表达成该流上的一次事件等待，CPU 不必阻塞。前提是下发等待时，被等待的事件已经记录，也就是读者的 GPU 工作已经入队。所以等待分成两段：读者入队之前只能由主机等，入队之后到执行完才能交给流。能交给 GPU 的只有后一段。

### 2.2 交接文档里的两个问题

- **`inputs_retired` 的读者是谁，主机拷贝线程读的是不是暂存字节。** 不是。暂存分区的读者只有执行器流上的 GPU 拷贝：原生 `process()` 在 `s.stream` 上 `enqueue_copies`，最后 `cudaEventRecord(done)`。主机拷贝线程（执行器）不读暂存字节。规划侧读的是检测输出和每分区的 whole-page 标志，走 lane 流上的分组 D2H 并同步，在 `host_enqueued` 之前就已结束。账本里，已启动任务的 `inputs_retired` 和 `gpu_retired` 由 `publish_ready_signal_for_staging` 在同一次 `done` 查询中一起置位，所以原来的等待本质上就是"等拷贝跑完"。
- **原生 writeback 的完成事件能否交给主流 `wait_event`。** 能，条件是先等到 `host_enqueued`。之后在持有执行器锁的情况下对调用方流做 `cudaStreamWaitEvent(done)`；在 GPU 退休之前槽位不会被回收，`done` 也不会被重新记录。

### 2.3 实现

- **原生**（`csrc/unified_kv_lru/unified_kv_lru.cu`）
  - 新增 `WritebackWorker::order_staging_reuse_on_stream(ticket, stream, timeout_s)`：等 `host_enqueued`，然后对 `stream` 做 `cudaStreamWaitEvent(job.done)`，并把账本任务标为 `staging_fenced`。任务已取消或失败时返回 False，由调用方回退到主机等待。
  - 账本 `try_submit` 的暂存重叠前驱检查跳过 `staging_fenced` 的任务。否则下一层注册写回时，会以 `predecessor_pending/inputs_retired` 把主机等待加回来。别名检查保持不变。
  - `task_state` 增加 `staging_fenced`。
- **Python**
  - `NativeCopyWorker.order_staging_reuse`（`writeback_worker.py`）：旧 `.so` 没有这个调用，或当前流正在被 CUDA graph 捕获时，返回 False。
  - `AdmissionWritebackTicket.retire_on_stream`（`worker_placement.py`）：只用于 peer-fetch 的 workspace 事件。它用 `release_after_current_stream(stream_ordered_reuse=True)` 释放分区：arena 记录一个围栏，下一次 `begin_event(stream_ordered=True)` 就变成流等待。
  - `retire_staging_partition` 优先走流依赖路径。`retire_parked_writebacks`（步边界、提交前、关闭）仍做主机全量 retire。
  - 开关：`UNIFIED_KV_STREAM_ORDERED_STAGING_REUSE`（默认 1）。
- **构建**：扩展需要重新编译。产物在 `/dockerdata/ppbubble_val/ext8/`，冻结树通过 `tree_frozenN_ext/` 抢先加载（见 `run_pd_pp.sh` 里的 `${UKV_TREE}_ext`）。venv 里共享的 `.so` 没有改动；用旧 `.so` 时 Python 侧自动回退。

### 2.4 测量：等待到底在等什么

插桩树 `tree_trace7` 在复用点把等待拆成两段（运行 `M2_pp2_trace8_a2`、`M2_pp2_trace8b_a2`）：

| 指标（每 4000 次复用调用，约 5.5 s 墙钟） | 数值 |
|---|---|
| 等"执行器入队"（`host_enqueued`） | 平均 250–370 µs/次，合计 1.0–1.5 s，约占 worker 墙钟 23% |
| 入队之后再等 GPU 拷贝完成 | 平均 10–13 µs/次，约 1% |
| 已经入队、无需等待的调用 | 约 2200 次 |
| 需要等待时，GPU 落后超过 8 层的调用 | 300–430 次，合计 0.5–0.8 s |
| 需要等待、但 GPU 并不落后的调用 | 约 1400 次，平均约 550 µs |

原生 admission trace：规划 lane 持有 plan 锁 p50 0.22 ms、p99 2.1–3.5 ms；默认只有 1 条 lane。

结论：流依赖只拿掉了约 1% 那段，TPOT 不变（tree8 29.26/28.47 ms）。剩下的大头是写回规划的延迟。

### 2.5 为什么没有继续做"设备侧信号量"

要拿掉那 23%，需要一个不依赖规划完成的设备侧信号：执行器拷完后写一个 flag，主流用 `cuStreamWaitValue` 等它。这和"增加超前量"的效果相同，所以先用暂存分区数做了廉价验证：

| 暂存分区数 | TPOT（ms） |
|---|---|
| 4 | 35.06 |
| 6 | 30.24 |
| 8（默认） | 28.14–30.29 |
| 16 | 34.18, 33.88 |

超前量过小时，拷贝流水线被饿住；过大时同样明显变慢，怀疑是在飞的 fetch/writeback 更多、争用更重，未进一步验证。这个等待实际在起流控作用，因此没有实现设备侧信号量。16 个分区额外占用 342 MiB/GPU（每事件 42.7 MiB）。

---

## 3. 第 2 项：前向主机驱动

### 3.1 原理

逐层编排里，凡是对同一步所有层都相同的计算，应提到步级别做一次、跨层共享，每层只保留真正依赖本层输入的部分。

### 3.2 实现

prof7 的行级拆分显示，`_forward_decode_split` 自身时间里约 7–9% 花在 CUDA graph 填充回放时 `token_to_req` 的 `new_zeros + torch.cat` 上，每个 C4A 层都重做一遍。各 SWA 组的 `token_to_req_indices` 是各自的 buffer，内容却是同一个步级映射。

现在改为 `_padded_token_to_req`（`flashmla.py`），按每步新建的 forward context（`additional_kwargs`）缓存一份。

其余热点（fetch publish、graph 回放、native arm）都是原生工作本身，Python 层没有可省的。把整条逐层编排下沉到原生代码没有做：按第 5 节的 GPU 占比，它的收益上限也只是步间那约 1.5 ms。

---

## 4. 第 3 项：元数据刷新的逐组固定开销

### 4.1 原理

每组启动一个小 kernel 时，瓶颈是主机侧的启动开销（Python 加 launch，每次约 5–30 µs），而不是 GPU。办法是用描述符数组（每组一行：指针、步长、几何参数）加一次 (token, 组) 网格的启动。内容相同的组只算一次，其余用多张量 copy。

### 4.2 实现

以下改动只作用于 steady-decode refresh 路径，完整构建不变，都通过已有的 `defer_step_work/flush_step_work` 挂到刷新末尾。

| 改动 | 位置 | 主机开销（微基准） |
|---|---|---|
| CUDA graph padding 行置空：逐组 `fill_` 改为一次 `_zero_rows_kernel` | `batched_row_zeroer`（`block_table.py`）、`_SteadyDecodeAttnPlan.zero_padding` | 51 组：200 → 7 µs |
| 非 stacked 组（C128A 主组、C4A indexer）的 compressed slot mapping：每组 fill + clamp + triton 改为一次启动，kernel 内 clamp | `defer_compressed_slot_mapping`、`_compressed_slot_mapping_batched_kernel`（`compressor_utils.py`） | 20 组：373 → 64 µs |
| indexer 的 seq_lens 派生 buffer（expanded seq lens、DeepGEMM paged-MQA metadata）：首组计算，其余组 `_foreach_copy_` | indexer `refresh_steady_decode` | 18 次 copy：67 → 6 µs；DeepGEMM 调用 10 → 1 次/步 |
| C128A topk 元数据（只做 decode 分支）：每组 triton 改为一次启动 | `_c128a_decode_topk_batched_kernel`、`_build_c128a_metadata`（`sparse_mla.py`） | 未单独测 |

合计约 0.7–1 ms/步的主机时间。延后执行的条目连同张量引用一起入队，保证在 flush 之前内存不被回收；描述符按几何参数缓存，steady decode 时不重复上传。

---

## 5. 为什么削减主机工作没有降低 TPOT

插桩树 `tree_trace10`、`tree_trace7s` 在前向前后记录 CUDA event（环境变量 `VLLM_GPU_SPAN_TRACE=1`），每 400 步汇总一次：

| 第 0 段稳态（每步） | A2 | A1 |
|---|---|---|
| 步周期 | ≈14.3 ms | ≈33 ms |
| GPU 前向跨度 | ≈13 ms | ≈16.9 ms |
| 前向之间的 GPU 空闲 | ≈1.3 ms | ≈16.8 ms（流水线空泡） |
| 主机前向时间 | ≈7.5 ms | ≈10 ms |

- A2 消除了空泡，但批量减半，GPU 前向只从约 17 ms 降到约 13 ms：在这个批量下 decode 主要受权重带宽限制，\(G(B/2) \approx 0.77\,G(B)\)。A2 的下限约为 \(2 \times 13 = 26\) ms。
- 主机循环（约 7.5 ms 前向加约 6.8 ms 其他工作）与 GPU 大致平衡，而且主机前向时间里包含等待 GPU 进度的那部分。省下的主机时间会转化为更长的等待。主机侧能回收的上限是每步约 1.5 ms 的 GPU 空闲，折合 TPOT 约 3 ms。
- 进一步降低 TPOT 的杠杆在缩短 GPU 前向本身。

---

## 6. 28.x/30.x 两档噪声的来源：相位失衡

### 6.1 原理

两相位轮转时，每个请求每两步出一个 token，它的 token 间隔等于"本相位一步 + 另一相位一步"之和。如果单步时间关于批大小是线性的，怎么拆分都一样；这里单步时间是凸的，均分时和最小，任何失衡都会增加每个请求的延迟：

- 大相位的 GPU 前向增长比小相位缩短得多：失衡时大相位约 13.6 ms、小相位约 12.0 ms，均衡时两边都约 12.3–12.6 ms。
- 大相位前面的 GPU 空闲更长（2.5–2.7 ms，小相位 1.3–1.8 ms）：主机侧每步准备工作随请求数增长，超过了前一个小步留在 GPU 上的尾巴。

相位归属是"粘性"的，只由请求第一次解码落在哪一步决定。爬坡阶段到达是成批的，哪个相位抢到更多请求带有随机性；同一批进来的请求输出长度相同，也会同时结束，所以失衡会一直保持到运行结束。

### 6.2 测量

插桩树 `tree_trace10b`：每步记录相位批次下标、两相位的 `num_reqs`、`num_tokens_padded`、`cudagraph_mode`、是否命中 steady refresh、GPU 跨度和间隙，每 400 步按相位汇总。同一棵树连跑 4 次：

| 运行 | 平台期两相位请求数（padding） | 平均 \|a−b\|（按请求加权） | 由每步时间推算的 TPOT | 实测 TPOT |
|---|---|---|---|---|
| r2 | ≈31 / 33（32 / 40） | 3.1 | 28.06 | 28.06 |
| r4 | ≈28 / 35（32 / 40） | 6.1 | 29.40 | 28.96 |
| r1 | ≈27 / 37（32 / 40） | 9.5 | 29.62 | 29.50 |
| r3 | ≈41 / 23（48 / 24） | 10.2 | 30.01 | 29.51 |

- 每差 1 个请求，TPOT 多约 0.2 ms。"推算 TPOT"只用第 0 段每个窗口的 (span + gap) 之和按请求数加权，就能对上实测值。
- 排除项：所有步都是 FULL 图，refresh 命中率约 0.95–1.0，所以图模式和元数据重建不是原因。padding 浪费也不是主因：r2 和 r3 平台期的 padding 总量都是 72。

---

## 7. 相位均衡

### 7.1 原理

cadence 下，请求在第 s 步调度后，第 s + pp_size 步才再次可调度，所以它属于"上次调度步的余数"那个相位。把一个本步到期的请求推迟 k 步，它就永久移到 k 步之后的相位。代价是这个请求一次性多等一步，并且它会错过 worker 的 token ring，需要重发 token ids。

### 7.2 实现

- **`Scheduler._balance_pp_decode_phases`**（`vllm/v1/core/sched/scheduler.py`）：在 `schedule()` 开头、调度 running 队列之前执行，只在 V1 cadence 下生效。
  - 由 `next_decode_eligible_step - current_step` 得到每个 running decode 请求所在的相位（不计 prefill chunk 和已无剩余 token 的请求）。
  - 本步到期相位比最轻相位多 2 个及以上时，挪走差值的一半，把它们的 `next_decode_eligible_step` 改到最轻相位的那一步。
  - 优先挪剩余 token 最多的请求；剩余不超过 `2 × pp_size` 个 token 的请求不挪。
- **重发与迁移走已有路径**：被挪的请求不在 token ring 里，`_make_cached_request_data` 会重发 `all_token_ids`；worker 侧并入 unscheduled 集合走重新加入路径，`_select_pp_phase_batch` 把它迁到另一个相位批次。
- **时序保证**：batch queue 深度为 `pp_size + 1`，调度第 s+1 步之前第 s−2 步的输出必定已处理，所以重发的 token ids 里一定包含它上一步采样的 token。
- **开关**：`VLLM_PP_DECODE_PHASE_BALANCE`（默认 1，`envs.py`，已列入编译缓存哈希的忽略项）。只在 `use_v1_pp_decode_cadence` 下生效，A1 不受影响。

### 7.3 结果

| 配置 | TPOT（ms） | 平均 \|a−b\| | 输出吞吐（tok/s） | TTFT 均值（s） |
|---|---|---|---|---|
| 均衡开（4 次） | 28.43, 27.86, 27.62, 27.94（均值 27.96） | 0.1–0.2 | 1404–1441 | 8.55–8.87 |
| 均衡关（同一会话 2 次） | 28.63, 30.22 | 5.4, 14.9 | 1386, 1351 | 8.55–8.84 |
| 均衡关（前一会话 4 次） | 29.50, 28.06, 29.51, 28.96 | 3.1–10.2 | — | — |

开启后平台期稳定在 32/32，两相位都 pad 到 32，不再出现 40/48 档。最差的不均衡运行（off_r4）中，一个相位约 44 个请求（pad 到 48），另一个约 20 个（pad 到 24）。

---

## 8. 验证

| 验证 | 结果 |
|---|---|
| 交接文档那组单测 + `test_stacked_block_table` | 失败集合与 tree7 完全一致（20 个原有失败：pydantic fixture、V2 runner 等），新增用例全部通过 |
| 原生：`test_worker_lru_cpp` + `test_writeback_per_layer` | 新旧 `.so` 失败集合一致（7 个原有失败）；新增 `test_s2_staging_reuse_*` 两个用例通过 |
| 新 kernel | 批量 slot mapping、C128A topk、padding 置空都有与逐组路径逐元素相等的用例；indexer 去重用真实 builder 与完整构建对比 |
| 调度器：`test_scheduler`、`test_async_scheduler`、`test_v1_pp_decode_cadence` | 失败集合与 tree10 一致（35 个原有失败）；新增 4 个均衡用例通过 |
| 端到端 | 所有运行 0 请求错误；回溯与基线相同（关闭时已知的 c10d send/recv 和 `native writeback close` 噪声） |
| 风格 | ruff check 通过；ruff format 剩下的差异都在既有代码里 |

---

## 9. 代码与产物位置

### 9.1 改动文件（相对交接文档的状态）

- **第 1 项**：`csrc/unified_kv_lru/unified_kv_lru.cu`、`vllm/v1/unified_kv/writeback_worker.py`、`vllm/v1/unified_kv/worker_placement.py`
- **第 2 项**：`vllm/models/deepseek_v4/nvidia/flashmla.py`
- **第 3 项**：`vllm/v1/worker/block_table.py`、`vllm/v1/worker/gpu_model_runner.py`、`vllm/v1/attention/backends/mla/compressor_utils.py`、`vllm/v1/attention/backends/mla/indexer.py`、`vllm/models/deepseek_v4/sparse_mla.py`
- **相位均衡**：`vllm/v1/core/sched/scheduler.py`、`vllm/envs.py`
- **测试**：`tests/v1/unified_kv/test_worker_placement.py`、`tests/v1/unified_kv/test_worker_lru_cpp.py`、`tests/v1/unified_kv/test_stacked_block_table.py`、`tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py`、`tests/v1/core/test_v1_pp_decode_cadence.py`

### 9.2 补丁与冻结树（`/dockerdata/ppbubble_val/`）

| 内容 | 位置 |
|---|---|
| 第 1–3 项增量补丁（相对 tree_frozen7） | `ukv-ppbubble-items1to3-20261106.patch` |
| 相位均衡增量补丁（相对 tree_frozen10） | `ukv-ppbubble-phase-balance-20261106.patch` |
| 交接文档的原补丁 | `ukv-ppbubble-uncommitted-20261106.patch` |
| 第 1 项 + padding 一次置空 | `tree_frozen8`（扩展在 `tree_frozen8_ext`） |
| 第 1–3 项（不含 C128A 批量） | `tree_frozen9` |
| 第 1–3 项 | `tree_frozen10` |
| 全部改动（= 当前 worktree） | `tree_frozen11`（扩展用 `tree_frozen10_ext`） |
| 重编译的扩展 | `ext8/unified_kv_lru.cpython-312-x86_64-linux-gnu.so` |

### 9.3 插桩树（不要用于正式数据）

| 树 | 插桩 | 开关 |
|---|---|---|
| `tree_trace7` | 复用点等待拆分、GPU 是否落后 8 层 | `VLLM_RETIRE_TRACE=1` |
| `tree_trace7s`、`tree_trace10` | 前向 GPU 跨度、间隙、主机前向时间 | `VLLM_GPU_SPAN_TRACE=1` |
| `tree_trace10b`、`tree_trace11` | 上面一行 + 每相位请求数、padding、图模式、refresh 命中；tree_trace11 含相位均衡 | `VLLM_GPU_SPAN_TRACE=1` |

### 9.4 脚本（`/dockerdata/ppbubble_val/`）

| 文件 | 用途 |
|---|---|
| `run_ukv_trace8.sh <name> <tree> [VAR=val...]` | 单次 A2 运行（`A1=1` 时跑 A1），可附加引擎环境变量 |
| `run_ukv_phase8.sh` / `run_ukv_phase8b.sh` | 多棵树、多个配置交替运行 |
| `run_ukv_bimodal.sh` | 同一棵树重复 4 次（相位失衡分析） |
| `run_ukv_balance.sh` | 均衡开/关交替 |
| `phase_balance_summary.py <run>...` | 从 decode.log 汇总每相位失衡、推算 TPOT 与平台期 padding |

---

## 10. 复现方法

```bash
# 单测（UKV 相关）
cd /dockerdata/wt-ukv-ppbubble
env PYTHONPATH=$PWD:/dockerdata/ppbubble_val/ext8 /dockerdata/vllm-unified-memory-pool/.venv/bin/python -m pytest -q \
  tests/v1/unified_kv/test_worker_placement.py tests/v1/unified_kv/test_stacked_block_table.py \
  tests/models/deepseek_v4/test_per_layer_block_tables.py -p no:cacheprovider

# 调度器单测（非 UKV，需关闭池守恒校验）
env UNIFIED_KV_CONSERVE_POOL=0 PYTHONPATH=$PWD /dockerdata/vllm-unified-memory-pool/.venv/bin/python -m pytest -q \
  tests/v1/core/test_v1_pp_decode_cadence.py -p no:cacheprovider

# 重编译扩展（不覆盖 venv 里共享的 .so）
cd csrc/unified_kv_lru && TORCH_CUDA_ARCH_LIST=9.0 /dockerdata/vllm-unified-memory-pool/.venv/bin/python setup.py \
  build_ext --build-lib /dockerdata/ppbubble_val/extN --build-temp /tmp/ukvbuildN

# 冻结并运行
cd /dockerdata/ppbubble_val && mkdir tree_frozenN && \
  (cd /dockerdata/wt-ukv-ppbubble && tar --exclude=.git --exclude=__pycache__ -cf - .) | tar -xf - -C tree_frozenN
ln -s /dockerdata/ppbubble_val/extN tree_frozenN_ext
./run_ukv_trace8.sh M2_pp2_xxx /dockerdata/ppbubble_val/tree_frozenN [VLLM_PP_DECODE_PHASE_BALANCE=0]
```

---

## 11. 坑

- **gated 原生用例在本机会挂住。** `test_worker_lru_cpp.py` 里用 `cuStreamWaitValue32` gate 的用例（18 个），用原版 `.so` 也会挂在 `release.synchronize()`，是环境问题。新增的原生用例改用 `torch.cuda._sleep` 压住拷贝。批量跑原生测试时可以按函数体里是否含 `words.wait(` 来排除它们。
- **单测的环境设置。** 非 UKV 单测要加 `UNIFIED_KV_CONSERVE_POOL=0`。`tests/v1/attention` 的 `create_vllm_config` 默认用 gated 的 Llama-3-8B，本机要换成缓存里的 `Qwen/Qwen3-0.6B` 才能跑。
- **MPS 守护进程。** `case.sh` 结束后 MPS 守护进程仍在运行；跑 GPU 单测前可以先 `echo quit | CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe nvidia-cuda-mps-control`，下一个 case 会自动重启它。
- **不要编辑正在运行的 bash 脚本。** bash 会按字节偏移继续读，循环结束后可能执行错位的命令。要改就复制一份新文件。
- **排队脚本不要用 `pgrep -f "case.sh M2_"` 判断空闲。** 等待者自己的命令行里也包含这个字符串，会互相卡死。把串行队列写成脚本文件，或者等前一个队列的 PID 退出。
- **同名运行会覆盖结果。** `run_ukv_phase8.sh` 的运行名是 `<variant>_r<round><TAG>`，同一轮里同一个 variant 出现两次时，第二次会 `rm -rf` 掉第一次的结果。
- **单次运行不能下结论。** 相位均衡之前的波动主要来自相位失衡（第 6 节）；均衡之后剩余的波动约 0.8 ms，比较时仍应交替多跑。

---

## 12. 下一步建议

1. **提交。** 建议拆成 4 个 commit：暂存槽复用流依赖（含原生改动）、元数据刷新批量化、逐层 `token_to_req` 缓存、相位均衡。都带 AI 协作 trailer（见 `AGENTS.md`）。原生改动要说明需要重编扩展、旧 `.so` 会自动回退。
2. **补齐相位均衡的验证。** 到达/结束频繁的负载、32K 长上下文（`reuse:2:48:32000:48`）、抢占；Qwen PP2 逐 token 等价测试加上均衡后重跑一遍（被挪的请求走重发 token ids 路径）。
3. **缩短 GPU 前向。** 这是 A2 剩下的主要杠杆（第 5 节）：查清第 0 段 13 ms 前向里 fetch 等待、写回拷贝争用和计算各占多少，以及超前量大时变慢的具体机制。
4. **主机侧只剩步间约 1.5 ms 可回收。** 如果还要做，应针对大相位之前那段主机准备工作（第 6.1 节），而不是前向内部的逐层编排。
