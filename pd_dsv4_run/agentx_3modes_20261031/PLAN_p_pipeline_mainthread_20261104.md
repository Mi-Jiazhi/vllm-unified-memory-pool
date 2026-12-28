# 计划：P 端流水线的两处串行——主线程派活与采样 token 广播（2026-11-04）

## 0. 目标与结论先行

模式 3 在 AgentX p64 下受 P 限制（P GPU 100%、P 排队 8.6–9.7、TTFT 49–54 s）；模式 2 的 P 不是
瓶颈（GPU 77–78%、排队 2.2、TTFT 12 s，窗口里有 414 s P 上一个请求都没有，瓶颈在 D）。两种模式
P 每个请求实际计算的 token 相当（中位数都是 1.93K），差别在 P 的时间去向。

用同一套 trace 跑了一次模式 2（Q10，见 1.1），对比后的结论：

1. **主线程是模式 3 P 的首要瓶颈。** 每个计算步主线程 `schedule()` + `update_from_output()` 在

   模式 3 约 1.74 s，模式 2 约 0.07 s（约 25 倍）。模式 3 两步之间第 0 级空等的 461 s 中 89% 是
    主线程在调度或处理输出；模式 2 的 311 s 中 93% 是在等更早一步的输出（流水线本身），主线程只占
    5%。
2. **采样 token 广播两种模式都有**（含"某请求最后一块"的步：模式 2 65%、模式 3 53%）。在模式 3

   它让第 0 级每个窗口额外等约 160 s；模式 2 的 P 有余量，所以不影响吞吐。
3. **第 0 级每个满 8192 token 步的 GPU 时间**：模式 2 1.72–1.76 s，模式 3 1.93–1.94 s（+11%，原因

   未查，推测是 unified KV 的额外 kernel 与 SM 扣减）。不在本计划内。

模式 3（L4，`runs3m/q9_samestep_1103/l4_look_m3_p64`）第 0 级在正式窗口内的时间：

| 去向 | 窗口合计 | 每请求（494 个） |
|---|---|---|
| GPU 计算（各步 GPU 跨度之和；与主机执行时间 988 s 之差即下一行） | 824 s | 1.67 s |
| 执行中等末级采样 token 广播（见 1.3） | 162 s | 0.33 s |
| 两个计算步紧挨着、等主线程派活 | 461 s | 0.93 s |
| 夹着空步（等加载 154、分配失败 91、其他 47） | 296 s | 0.60 s |

本计划按收益排序处理第 3、第 2 行：**B（主线程）优先，A（广播）其次**。第 4 行（加载与显存）
不在本计划内，见 `PLAN_same_step_load_report_20261103.md` §8.8、§9。

## 1. 背景数据

### 1.1 模式 2 trace（Q10）

`runs3m/q10_m2why_1104/m2w_m2_p64`：配置与 `q1_prefix_1102/a2_m2_p64` 相同（树 `headrb1_leakfix`、
`native-pp2-store`、64:1800），加 `diag_why`（`WHY_TRACE=1`）与 `diag_census` 的执行记录。模式 2 中
P、D 都不设 `UNIFIED_KV_ROLE`，用 `diag_m2gate/sitecustomize.py` 按 D 的 NIXL 端口（5659）关掉 D 上的
追踪。结果复现 a2：332 / 336 tok/s、TTFT 12.3 / 11.6 s、ITL 68.6 / 68.5 ms。

**缺口：** gate 目录只放在了 A 机，B 机（第 1 级）没有 trace，所以模式 2 没有末级执行记录，
`pp_bcast.py` 的"相对末级上一步结束"那一列只有模式 3 有。

| 指标（正式窗口） | 模式 2（Q10） | 模式 3（L4） |
|---|---|---|
| 吞吐 / 完成请求 | 332 / 776 | 208 / 494 |
| P GPU / P 排队 / D GPU | 77% / 2.2 / 100% | 100% / 8.6 / 69% |
| 每计算步 `schedule()` 均值（p50） | **0.060 s**（0.017） | **0.839 s**（0.473） |
| 每计算步 `update_from_output()` 均值（p50） | **0.012 s**（0.006） | **0.901 s**（0.704） |
| 第 0 级紧挨步间空闲：合计 / 缝数 / 均值 | 311 s / 486 / 0.64 s | 461 s / 402 / 1.15 s |
| └ 主线程在 `schedule()` 下一步 | 4% | 56% |
| └ 主线程在 `update_from_output()` | 1% | 33% |
| └ 主线程在等更早一步的输出 | 93% | 8% |
| └ 调度完 → worker 开始执行 | 2% | 2% |
| 含某请求最后一块的计算步 | 65% | 53% |
| 第 0 级满步 GPU 跨度 p50（前一步中间块 / 前一步含最后一块） | 1.72 / 1.76 s | 1.93 / 1.94 s |
| 第 0 级满步主机时间 p50（同上） | 0.56 / 2.25 s | 1.93 / 2.55 s |
| 调度 → 输出往返 | 3.59 s | 5.87 s |
| 窗口内计算 token / 计算步 | 4.24M / 735 | 3.14M / 466 |
| 夹着空步的空闲 / 其中 P 上没有请求 | 614 s / 414 s | 296 s / 4 s |
| P 交接 → D 首 token | 0.73 s | 5.75 s |

说明：

- "主机时间"是 `execute_model` 的墙钟时间（`cpu_s`），"GPU 跨度"是入口与出口 CUDA 事件之间的
时间（`gpu_ms`）。模式 2 的 `execute_model` 只发射不等 GPU（满步主机 0.56 s < GPU 1.72 s），
模式 3 的 `execute_model` 要等本步 GPU 做完（中间块之后两者都是 1.93 s）。所以**两种模式的主机
时间不能直接比**；`idle_split.py` 的"计算"一项在模式 2 上是主机时间，不是 GPU 时间。
- 最后一行在 D 侧，不在本计划内，但它是模式 3 TTFT 的一大块。

### 1.2 模式 3 主线程：两步之间的空闲落在 `schedule()` 与 `update_from_output()` 上

`diag_why/gap_split.py`：对第 0 级每个"紧挨着的两个计算步"之间的空闲，按同一时刻引擎主线程在
做什么切分（数字见 1.1 表）。L3 与 L4 几乎相同。

已有的主线程 profile（`runs3m/q8_prof_1103/f1_m3_p64/prof`，`headrb1_permpp`、e2 配置，py-spy
900 s 墙钟采样，占主线程样本比例）：

| 位置 | 占比 | 说明 |
|---|---|---|
| `schedule()` 合计 | 23.9% | |
| └ store 查命中 `get_num_new_matched_tokens` | 14.5% | 叶子是 `threading.wait`：经 zmq REQ 发给 worker rank 0 的 `LookupKeyServer` 同步等回复；`lookup_async` 默认关；结果不缓存，分配失败后每次重访都重查 |
| └ `_try_promote_blocked_waiting_request` | 5.5% | 加载完成后的放行（逐块哈希入缓存） |
| └ 提前安装 / 分配 | 1.6% / 1.5% | |
| `update_from_output()` 合计 | 22.6% | |
| └ `_free_request` | 13.8% | 其中交接 `_offer_unified_kv_handoff` 7.8%（store 导出排队，torch profile 中每次约 0.6 s）、C4A 置换结算 3.0%、`request_finished_all_groups` 2.7% |
| └ `_apply_unified_kv_swapped_block_evictions` | 5.4% | torch profile 9 步内 `evict_block_group_keys` 约 90 万次、`get_group_id` 约 690 万次 |
| └ `_update_from_kv_xfer_finished` | 2.2% | |
| 其他（等 zmq 输入 40.7%、`warm_metadata.aggregate` 4.5% 等） | 52.6% | |

模式 2 的主线程每步只有约 0.07 s，所以上表中的大项几乎都是 unified KV / store 在 P 上新增的工作。

### 1.3 采样 token 广播把第 0 级串到第 1 级后面

V1 GPU model runner 在异步调度 + PP 下：只要本步不全是 prefill 中间块，末级在 `sample_tokens`
里广播本步采样 token（`gpu_model_runner.py` 约 5773 行 `_pp_broadcast_prev_sampled_token_ids`），
非末级在 `sample_tokens` 里同步接收（5736 行 → 6023–6033 行，`torch.distributed.broadcast`，
无 `async_op`），第 0 级下一步的 kernel 排在接收之后。上游 `v0.33.0rc3` 的 V1 是
`async_op=True`、到 `_prepare_input_ids()` 才 `wait()`；V2 runner 用旁路流、到第 k+PP 步才等，
并按请求长度判断是否需要回传（`vllm/v1/worker/gpu/pp_utils.py` `compute_need_sampled_mask`）。
P 走 V1 runner；P 上每个请求 `max_tokens=1`，采样出的 token 不会被第 0 级用到。

代价的量法（`diag_why/bcast_wait.py`）：模式 3 的 `execute_model` 要等本步 GPU 做完，所以在
"前一步全是中间块"的步上主机时间与 GPU 跨度相等；在"前一步含最后一块"的步上，两者之差就是
第 0 级流在广播上的等待。

| 指标（模式 3） | L3 | L4 |
|---|---|---|
| 前一步含最后一块：主机时间 − GPU 跨度，合计 / 均值 | 160 s / 0.62 s（257 步） | 162 s / 0.68 s（238 步） |
| 前一步全是中间块：同上 | 0 s（221 步） | 0 s（212 步） |
| 第 0 级一步结束减末级上一步结束 p50（前一步含最后一块 / 中间块） | 2.12 / 0.55 s | 2.00 / 0.75 s |
| L1 场景 B：X 那一步在第 0 级 | 4.97 s 开始，主机 1.46 s，结束 = 末级算完上一步 + 0.61 s | |

中位数为 0：只有第 0 级领先于末级时才真正等到。此前按"满步主机时间 2.4–2.6 s 对 1.9 s"得出的
估计用的是主机时间，口径不对；用上面的差值重新量，结论量级相同（每窗口约 160 s）。

模式 2 的同一代价无法用这个方法量（它的主机时间不等 GPU），需要末级记录（见 6 中步骤 0'）。

## 2. 原理

- **主线程是第三个流水级。** 批队列深度 2 时，第 0 级算完第 k 步若要立刻接上第 k+1 步，主线程
必须在这之前完成"处理第 k−1 步输出 + 调度第 k+1 步"。模式 3 主线程每步约 1.74 s，第 0 级 GPU
每步约 1.93 s，主线程稍有波动第 0 级就空等；模式 2 主线程每步约 0.07 s，从不在关键路径上。缩短
关键路径有三条路：把不影响下一步内容的工作移到派活之后（与 GPU 重叠）；把同步等待改成异步并
提前发起；把逐块的 Python 循环批量化。
- **流水线重叠的前提。** PP 的收益来自"第 0 级算第 k+1 步时第 1 级在算第 k 步"。任何让第 0 级
第 k+1 步依赖第 1 级第 k 步结束的同步（这里是采样 token 的回传），都把这两步变成串行。数据依赖
只对"下一步还要用这个 token 的请求"成立；P/D 的 producer 上没有这种请求。
- **瓶颈决定收益。** 广播在模式 2 更频繁却不影响吞吐，因为模式 2 的 P 有余量。模式 3 先缩短主线程，
P 的有效容量才会接近 GPU 计算时间；之后广播造成的等待才会成为下一个限制。

## 3. 设计

### 3.1 B：缩短主线程关键路径（优先）

目标：模式 3 每计算步主线程 `schedule()` + `update_from_output()` 从约 1.74 s 降到 0.5 s 以下，
紧挨步间空闲从 461 s 降到 200 s 以下。按 1.2 的占比排序；每项都要先用 3.3 的计时确认收益再合入。

**B1：store 命中查询移出关键路径（14.5%）。**

- 打开已有的 `lookup_async`（`kv_connector_extra_config`），查询在 `MooncakeLookupClient` 线程里跑，
未完成时返回 `None`、本步跳过该请求。
- 新增"到达即预查"：`add_request` 时提交查询，等到调度循环访问时结果多半已就绪，不增加一步延迟。
- 结果按请求缓存，直到准入成功、请求结束或超时（例如 2 s）；分配失败后的重访不再重查。现在每次
重访都重查，也是 vLLM 前缀缓存计数在模式 3 上被放大 3–5 倍的原因。
- 与前瞻准入兼容：预取扫描只用已就绪的结果，未就绪的跳过。

**B2：派活优先，非关键工作推迟到派活之后。**

- 在 `step_with_batch_queue` 中：`update_from_output()` 先只做决定下一步内容所必需的部分（请求
完成状态、加载完成通知、块释放），交接导出排队、C4A 置换结算、swapped-block 驱逐、warm 元数据
汇总放进一个"派活后队列"，在 `execute_model(...)` 发出之后、阻塞等下一份输出之前执行。
- 需要逐项确认推迟的安全性：被推迟的工作不能改变本步调度要用的块池/哈希状态；swapped-block 驱逐
若会让本步的前缀命中变化，就只能推迟到"下一次调度之前"而不是任意时刻。
- 预期把 `update_from_output()` 在关键路径上的 0.90 s（交接 + 驱逐约占其 60%）降到约 0.3 s。

**B3：批量化逐块循环。**

- `_apply_unified_kv_swapped_block_evictions` → `evict_block_keys`：按块分组一次处理所有 group，
缓存 `get_group_id`，去掉每 (块, group) 的 Python 调用。
- `_try_promote_blocked_waiting_request` 的逐块入缓存与 `_offer_unified_kv_handoff` → `_queue_export`
构造 `ReqMeta`：同样按 group 批量化；导出元数据可在后台线程构造，主线程只入队。

**B4（结构性，备选）：P 的批队列深度 3。** 让主线程多领先一步，主线程每步 ≤ 第 0 级每步时即可被
完全掩盖。代价：加载从准入到首算的结构性下限从 k+2 变成 k+3，前瞻步数要相应加 1；V1 runner 下
`max_concurrent_batches` 对 PP 固定为 `pp_size`，需要改配置逻辑并确认 V1 在 PP 深度 > 级数时的
正确性。只有 B1–B3 之后主线程仍是瓶颈才做。

### 3.2 A：去掉 producer 上不需要的采样 token 广播（其次）

目标：模式 3 中前一步含最后一块时第 0 级的等待（`bcast_wait.py`，L4 162 s）降到接近 0。

**A1（不改代码）：P 关异步调度。** 收发两端都在 `if self.use_async_scheduling` 内，
`--no-async-scheduling` 一致地去掉广播；V1 runner、PP=2 时 `max_concurrent_batches` 开关前后都是
2（`vllm/config/vllm.py` 504–514 行），流水深度不变。代价：末级每步末尾 `_bookkeeping_sync` 要把
采样 token 拷回 CPU（`.tolist()`），末级 worker 不能在 GPU 还在算时就发射下一步。需要
`start_3m.sh` 增加只作用于 P 的参数入口（`UKV_EXTRA_ENV` 对 P、D 都生效）。

**A2（代码，按 V2 的判据移植到 V1）：按请求长度判断是否需要回传。**

- 在 `_prepare_inputs` 构造 `discard_request_mask` 的同一处（2442 行）算
`need_sampled = ~discard & (len(output_token_ids) + 1 < max_tokens)`（`max_tokens` 取
`self.requests[req_id].sampling_params`；没有 `max_tokens` 视为需要）。两端只依赖同一份调度结果，
各 rank 判断一致。
- `_pp_broadcast_prev_sampled_token_ids` 与 `_pp_receive_prev_sampled_token_ids_to_input_batch`
的跳过条件从"全是中间块"改成"没有请求需要回传"。
- 接收被跳过时 `prev_sampled_token_ids` 不得被读到：保留 `recv` 但标记无效，`_prepare_input_ids`
遇到需要它的请求时断言失败（不应发生）。
- 开关 `UNIFIED_KV_PP_SKIP_UNNEEDED_SAMPLED_BCAST`（默认关；打开后对任意请求都按长度判断，P/D 的
producer 上整批跳过）。

**A3（可选，与上游对齐）：** 接收改 `async_op=True`、在 `_prepare_input_ids()` 开头 `wait()`。
对 V1 来说下一步仍可能需要这些 token，等待最多推迟到准备输入；A2 生效后 P 上已不再触发，A3 只对
混合部署有意义，排在最后。

### 3.3 计时口径（所有项共用）

- 主线程：`gap_split.py`（紧挨步间空闲按主线程状态切分、每步 `schedule()`/`update_from_output()`）。
- 广播：`bcast_wait.py`（模式 3，主机时间 − GPU 跨度）；`pp_bcast.py`（需要末级记录）。
- 总体：`idle_split.py`（注意：只在 `execute_model` 等 GPU 的配置上代表 GPU 时间）、`cmp_samestep.py`。
- 每个 B 项在 `diag_why` 中加函数级计时（只记 P 主线程，按步汇总），并在改动前后各做一次 py-spy
采样（沿用 `runs3m/q8_prof_1103/queue.sh` 的做法），确认占比变化与预期一致。

## 4. 风险与对策

| 风险 | 对策 |
|---|---|
| B1：异步查询使准入晚一步 | 到达即预查；测"到达 → 准入"不变长 |
| B1：缓存的命中结果过期（store 内容在等待期间变化） | 准入时加载失败走已有的 invalid-block 恢复路径；缓存设上限时长 |
| B2：推迟的工作改变块池状态的时序 | 逐项列出读写的状态；推迟项不得在下一次 `schedule()` 之后执行；保留开关可逐项关闭 |
| B4：更深的批队列与加载、前瞻的交互 | 只在 B1–B3 之后仍需要时做；前瞻步数 +1 |
| A：两级对"跳过广播"判断不一致 → NCCL 挂死 | 判断只依赖调度结果与请求状态；单测构造两个 rank 的输入批次比对；L1 先跑 |
| A：跳过后 `prev_sampled_token_ids` 被误用 | 标记无效 + 断言；混合负载（P 上直接发 `max_tokens>1` 的请求，如 L1 的冷 prompt Y）覆盖 |
| A1：末级主机同步带来新空闲；unified KV 交接、提前安装、晚查、前瞻只在异步调度下测过 | 冒烟 + L1 正确性（答案、与 HBM 命中逐 token 一致）后才跑 AgentX；对比末级每步 `samp_s` |
| 单次 AgentX 波动（TTFT ±3 s、吞吐 ±2%） | 以机制指标（缝、主线程时间、广播等待）为主判据，吞吐作参考 |

## 5. 验证

1. **单测**：B1 预查/缓存/失效；B2 推迟队列顺序与块池状态；B3 批量化前后块池状态逐项相同；A2 掩码

   （中间块、最后一块且 `max_tokens=1`、`max_tokens>1`、混合批）与收发两端调用一致。回归同
    `PLAN_same_step_load_report_20261103.md` §9.2 的套件，失败集合不变。
2. **L1（丙对，每项约 15 分钟）**：`schedule()`/`update_from_output()` 单次耗时下降（B）；场景 B 中

   X 那一步在第 0 级主机时间回到约 0.6 s、P 交接提前约 0.6 s（A）；答案与 HBM 命中逐 token 一致。
3. **AgentX p64（每项约 1.5 小时）**：与 L4 对比。B：每计算步主线程 < 0.5 s，`gap_split.py` 紧挨步间

   空闲 < 200 s。A：`bcast_wait.py` 162 s → 接近 0。P 两级都在跑的比例、吞吐、TTFT 作参考。

## 6. 步骤

| 步骤 | 内容 | 状态 / 依赖 |
|---|---|---|
| 0 | 模式 2 trace（Q10） | 完成（1.1） |
| 0' | （可选）补跑模式 2，gate 同时放到 B 机，量模式 2 的广播代价 | 约 1.5 小时；不影响 B 的优先级 |
| 1 | B1 第一步：只开 `lookup_async`，AgentX 看 `schedule()` 变化 | 不做：离线验证中只开异步使命中请求晚约 0.7 步且仍重查（8.3） |
| 2 | B1 预查与缓存、B3 批量化（各自单测 + py-spy 对比） | B1 完成（8）；B3 待做 |
| 3 | B2 派活后队列 | 2 |
| 4 | 量一次：主线程每步与紧挨步间空闲是否达标；广播等待是否成为第 0 级最大的空闲来源 | 3 |
| 5 | A1（P 关异步调度）L1 → AgentX | `start_3m.sh` 加 P 专用参数；可与 1–3 并行在另一对机器上做 |
| 6 | A2 实现 + 单测 + L1 + AgentX | 5 的结果决定是否仍需要（A1 净收益足够且无副作用时，A2 作为保留异步调度时的方案） |
| 7 | B4（视 4 之后的 `gap_split.py` 决定） | 4 |

## 7. 产物

| 内容 | 位置（丙 A） |
|---|---|
| 模式 2 trace 运行 | `runs3m/q10_m2why_1104/{queue_m2.sh,analyze_m2.sh,m2w_m2_p64/}` |
| 模式 2 追踪 gate | `diag_m2gate/sitecustomize.py`（只在 A 机；B 机需补） |
| 主线程缝切分 | `diag_why/gap_split.py NAME=RUN_DIR ...` |
| 广播等待（模式 3） | `diag_why/bcast_wait.py NAME=RUN_DIR ...` |
| 广播对末级时序 | `diag_why/pp_bcast.py NAME=RUN_DIR ...`（需要 `diag_b` 执行记录） |
| 主线程 profile | `runs3m/q8_prof_1103/f1_m3_p64/prof/{pyspy_report.txt,trace_report.txt}` |
| B1 树 | `trees/headrb1_prefetch`（甲 B、丙两机） |
| B1 L1 运行 | `runs3m/q11_prefetch_1104/{queue_l1.sh,p1_pre/,p2_exact/}` |
| 两阶段查询树 | `trees/headrb1_prefetch2`（甲 B、丙两机） |
| AgentX L5 | `runs3m/q11_prefetch_1104/{queue_l5.sh,analyze_l5.sh,l5_exact_m3_p64/}`（`quick.txt`、`gap_split.txt`、`bcast_wait.txt`、`idle_split.txt`、`cmp_samestep.txt`、`lookup.txt`、`replay_lookups.txt`） |
| 查询诊断 / 分析 | `diag_lookup/{sitecustomize.py,analyze_lookup.py,replay_lookups.py}`（丙两机） |
| 离线机制验证 | 甲 B `/tmp/bench_prefetch_sched.py`、`/tmp/bench_store_lookup{,_opt}.py` |

## 8. 执行结果：B1 到达即预查（2026-11-04）

### 8.1 实现

- 开关默认关闭。`kv_connector_extra_config` 的 `lookup_async` / `lookup_prefetch` /
`lookup_refresh_s` 优先，未设时取 `UNIFIED_KV_STORE_LOOKUP_ASYNC`、
`UNIFIED_KV_STORE_LOOKUP_PREFETCH`、`UNIFIED_KV_STORE_LOOKUP_REFRESH_S`（默认 10 s）。
- 请求到达时，`MooncakeStoreScheduler.on_new_request`（经 `MooncakeStoreConnector` 转发，调度器
`add_request` 本来就调用）用 `LookupKeyClient.prefetch` 提交查询；`get_num_new_matched_tokens`
以 `keep=True` 读取，结果读后不删，分配失败后的重访直接复用；准入成功（`update_state_after_alloc`）
和请求结束（`build_connector_meta`）时丢弃。
- 结果超过 `refresh_s` 时照用，同时后台重查供下次读取。没有按计划设 2 s 超时：P 上到达 → 准入
16–20 s，2 s 过期会让预查几乎全部作废。
- 核心调度器不改；改动文件为 `mooncake/store/{worker,scheduler,connector}.py` 与
`vllm/v1/unified_kv/config.py`。推荐组合：开预查、不开 `lookup_async`（8.3）。

### 8.2 单测与回归

- 新增 `tests/v1/kv_connector/unit/test_mooncake_store_lookup_prefetch.py`（11 项）：预查结果就绪时
不等待、不重查；在途时异步返回 `None`、同步则等待；过期照用并后台刷新；丢弃；长度变化重查；失败
返回 0；store 调度器接线与环境变量默认值；真实 `Scheduler` + `MooncakeStoreConnector` 上开预查时
第一次 `schedule()` 即准入，不开时要第二次。`test_mooncake_store_scheduler.py` 的裸调度器与查询桩
补上 `lookup_prefetch` / `keep`。
- 回归（mooncake store / multi / invalid blocks / load failure / remote prefill / stalled load，以及
`tests/v1/unified_kv` 的 config / lookahead / late recv / drain / early install / install flush；
`UNIFIED_KV_CONSERVE_POOL=0 CUDA_VISIBLE_DEVICES=`）：52 项失败，与换回原文件后逐项相同，均为既有
失败。ruff 通过；mypy（`tools/pre_commit/mypy.py 3.12`）的 3 个错误与改动前相同。

### 8.3 离线机制验证

`/tmp/bench_prefetch_sched.py`：真实 `Scheduler` + store 连接器调度侧，查询用按比例缩小的假 socket
（一步 0.2 s、查询 30 ms，对应线上约 2 s / 0.3 s），前瞻 2 步，块池偏紧，忙闲交替使队列积压。

| 模式 | 每请求查询 | 首访未就绪 | `schedule()` 均值 | 命中请求到达 → 首算（步） | 全部请求到达 → 首算（墙钟） |
|---|---|---|---|---|---|
| 同步（现状） | 1.90 | 0 | 29.0 ms | 11.00 | 2.19 s |
| 只开异步 | 1.73 | 104 | 0.3 ms | 11.73 | 2.13 s |
| 异步 + 预查 | 1.00 | 6 | 0.2 ms | 12.00 | 2.01 s |
| 预查、不开异步 | 1.00 | 0 | 2.8 ms | 11.00 | 1.82 s |

只开异步时主线程不阻塞，但命中请求首算晚约 0.7 步，重访仍然重查。异步 + 预查只在"刚到达就被扫到"
时晚一步，但饱和时这一步追不回来（整条队列后移 1 步）。预查、不开异步时，结果已就绪就不阻塞，刚到达
时只等剩余的查询时间，不丢步。

### 8.4 L1（丙对，`runs3m/q11_prefetch_1104/p1_pre`，17:28–17:46）

配置同 `n2_look`（晚查 1、drain 0、读线程 4、前瞻 2 / 4096），加 `UNIFIED_KV_STORE_LOOKUP_PREFETCH=1`；
树 `headrb1_prefetch`（`headrb1_lookahead` + 上述 4 个文件，`.py` 汇总哈希
`c73ee7a0e0999d538742ae46850658ab`，甲 B 与丙两机一致；`headrb1_lookahead` 仍为 `b79c02e1…`）；诊断链
加 `diag_lookup`（`LOOKUP_TRACE=1`）。

| 指标 | `n2_look` | `p1_pre` |
|---|---|---|
| 答案正确 / store 命中 | 10/10、每轮 64512 token | 10/10、每轮 64512 token |
| TTFT 中位数 A / B | 2.343 / 7.640 s | 2.299 / 7.603 s |
| 准入 → 首算（步） | 2 | 2 |
| 准入加载那一步的 `schedule()`（均值 / p50） | 233 / 241 ms | 212 / 216 ms |
| 每请求查询次数 / 首访已就绪 | — | 1.00 / 36 of 36 |
| 到达 → 首次访问（p50） | — | 0.020 s |
| 查询往返 / rank 0 一次查询（p50，约 6.6 万 token） | — | 0.172 / 0.170 s |

load error、`UKV_FAULT`、查询失败均为 0；Traceback 都在关停之后，数量与 `n2_look` 相同（8 / 12）。
L1 里 P 的等待队列始终为空，请求到达约 20 ms 后就被访问，预查只与这 20 ms 重叠。所以 L1 只验证正确性
与机制，收益要在排队时才体现（8.5）。

### 8.5 用 L4 的逐步记录估算 AgentX 下的收益

`diag_lookup/replay_lookups.py`：请求准入前每被访问一次，就是一次同步查询。

- L4：565 个请求共 767 次查询（每请求 1.36 次，p90 3 次，最多 11 次）。本步查询 0 / 1 / 2 / 3 / 4+ 次时
`schedule()` 均值为 31 / 439 / 1262 / 1755 / 2956 ms，最小二乘约每次 0.46 s（含同一步的其它准入工作，
偏上限）。
- 现在查询占主线程 153–356 s（每次按 0.2–0.46 s 计）。预查后不再重查，只有到达后 0.2–0.46 s 内就被访问
的请求（198/565）要等剩余时间，估计剩 39–92 s（−74%）。L3 结果相同（279 → 90 s）。

### 8.6 后续

- 剩下的部分来自刚到达即被访问的请求，要进一步降低需要缩短查询本身：拼 key 去重加窗口类组两阶段查询，
离线基准中 Python 部分约 180 → 4 ms，key 数 8.4 万 → 4.9 万。（已做，见 9。）
- AgentX 闭环确认可与 B2 / B3 合并跑一次，看 `gap_split.py` 里 `schedule()` 的占比与 `lk_q` 总时长。（已跑，见 9.4。）

## 9. 执行结果：查询本身提速——结果不变的两阶段查询（2026-11-04）

### 9.1 实现与"结果不变"的保证

约束：不接受任何"偶尔加载失败、走重算恢复"的做法（代表 key、本地索引等都排除），只做与原查询结果逐位
相同的优化。

- **两阶段。** rank 0 上 `MooncakeStoreWorker.lookup` 先查全注意力组（整段，同原来），得到它们的连续前缀
上界；窗口类组（SWA、压缩器状态）只查上界往下 `retention_interval + 4 × lcm + 窗口` 一段内、原掩码选中
的块（P 上约 5.2K token，覆盖每 4096 token 一处的检查点尾块），上端多查一个 lcm 以覆盖 EAGLE 的越界一块。
- **守卫。** 最长命中仍用原协调器算法求，但所用的块池（`_RangeCheckedPool`）记录算法是否读到窗口类组在
这段之外的块；只要读到一次，就退回原来的全量查询 `_lookup_all` 重算。于是算法读到的每个块，回答都与
全量查询相同，结果必然相同，不依赖对各 manager 搜索范围的推理。
- **Python 开销。** 每个块的哈希与 hex 按块大小只算一次、各组共用；只为需要的组计算区间掩码
（`MooncakeStoreCoordinator.lookup_mask_range`）；"存在"改为每组一个哈希集合（`compress` 一次构造）；
最长命中只取长度（`find_longest_cache_hit_length`），不构造用不上的掩码。
- 改动文件：`mooncake/store/{worker,coordinator}.py`；树 `trees/headrb1_prefetch2`（`headrb1_prefetch` +
这两个文件，`.py` 汇总哈希 `a99741d7d5df633093729d7997548acc`，甲 B 与丙两机一致）。

### 9.2 单测与离线测量

- 新增 `tests/v1/kv_connector/unit/test_mooncake_store_lookup_exact.py`（11 项）：四种布局（模式 3 稀疏
/ 稠密尾块、EAGLE、每组两个 TP 命名空间）各 60 个随机 store（多次导出 + 0–20% 随机驱逐）上
`lookup` 与"探针 + `_lookup_all`"结果相同；窗口命中远低于全注意力上界时必定回退且结果相同；区间掩码等于
整段掩码的切片；store 失败时返回 0。另做一次不入库的扩大比对：14000 个随机用例（含 30% 全注意力前缀
远超窗口尾块的构造），0 个不一致，回退路径触发 12–88 次 / 布局。
- `test_mooncake_store_worker.py::test_lookup_checks_all_potential_swa_hit_boundaries` 原来写死"一次调用、
6 个 key"，改为按 key 应答的 mock，保留原意并断言与 `_lookup_all` 相同。
- 回归同 8.2：失败集合与改动前逐项相同；ruff 通过；mypy 无新增（`coordinator.py` 的 `zip` 报错改动前就有）。
- 模式 3 完整组布局、约 10 万 token、上一轮导出比本轮短 2K token（存储调用为桩）：rank 0 上 Python
191 → 14 ms，key 83888 → 49880；6.5 万 token 时 121 → 10 ms，54784 → 33288。

### 9.3 L1（丙对，`runs3m/q11_prefetch_1104/p2_exact`，带影子校验）

配置同 8.4 的 `p1_pre`，树换为 `headrb1_prefetch2`，加 `LOOKUP_SHADOW=1`（诊断钩子在每次查询后再跑一次
`_lookup_all` 比对；会拖慢查询回复，所以本次时延不作比较）。

- 35 次查询影子校验 35/35 相同，回退 0 次；10/10 答案正确、与 HBM 命中逐 token 一致、每轮 store 命中 64512；
load error / 钩子报错 0；Traceback 都在关停之后，数量与基线相同。
- rank 0 一次查询（约 6.6 万 token，P 空闲）p50 170 → 51 ms。

### 9.4 AgentX（丙对，`runs3m/q11_prefetch_1104/l5_exact_m3_p64`，18:31–19:58）

配置同 L4（树 `headrb1_lookahead`，晚查 1、drain 0、读线程 4、前瞻 2 / 4096），差别只在树
`headrb1_prefetch2` 和 `UNIFIED_KV_STORE_LOOKUP_PREFETCH=1`（不开 `lookup_async`）；诊断链加 `diag_lookup`。
冒烟通过；`failed=0`、`cancel=0 err=0`；store `load_get` 失败 key 0，查询失败 0，回退 0。

| 指标（正式窗口） | L4 | L5 |
|---|---|---|
| 输出吞吐 / 完成请求 | 207.6 / 494（1 错） | **216.5 / 508（0 错）** |
| TTFT 均值 / p90 | 48.7 / 82.2 s | **40.4 / 65.3 s** |
| ITL | 95.8 ms | 100.6 ms（D 并发 24.1 → 26.2） |
| P 排队（capq / defq） | 5.1 / 3.4 | 4.0 / 2.8 |
| rank 0 一次查询 p50（有命中的，约 10 万 token） | — | 89 ms（105 ms） |
| store 存在性查询：调用 / key / 耗时（整个 case） | 551 / 5134 万 / 85.9 s | 1182 / 3159 万 / 58.8 s |
| 调度器在查询调用里的总时间 | 估计 153–356 s（8.5） | **10.5 s**（793 次，p50 0.08 ms） |
| 首访已就绪 / 每请求访问次数 | — | 579/579 / 1.37 |
| 每计算步 `schedule()` 均值（p50） | 0.839 s（0.473） | **0.464 s（0.335）** |
| 每计算步 `update_from_output()` 均值 | 0.901 s | 0.907 s |
| 第 0 级紧挨步间空闲：合计 / 均值 | 461 s / 1.15 s | **376 s / 0.88 s** |
| └ 在 `schedule()` / 在 `update_from_output()` | 56% / 33% | 36% / 47% |
| 准入 → 得知 / 准入 → 首算（秒，均值） | 8.69 / 15.06 | 6.27 / 11.18 |
| 准入当步得知 | 247/439 | 313/447 |
| 第 0 级忙 / 夹空步空闲（其中"只剩加载"） | 988 / 296（154）s | 1089 / 348（202）s |
| 前一步含最后一块时的广播等待 | 162 s（238 步） | 209 s（279 步） |

- 吞吐 +4.3%、TTFT −17% / −21%，都超出单次运行的波动（吞吐约 ±2%、TTFT 约 ±3 s）。
- 存在性查询的调用数翻倍（每次查询两段，另有约 0.3 次 / 请求的过期后台刷新），但 key 数降 38%、耗时降 32%。
- 8.5 的回归斜率（每次查询约 0.46 s）大半其实是同一步的其它准入工作：L5 中查询只占调度器 10.5 s，但
准入加载的那一步 `schedule()` 仍为 p50 464 ms（每次准入访问约 0.16 s）。

### 9.5 下一步

主线程上现在最大的一项是 `update_from_output()`（每步 0.91 s，占紧挨步间空闲 47%），即 B2；其次是
`schedule()` 中剩余的准入工作（长前缀的块分配、`_try_promote_blocked_waiting_request`），即 B3。广播等待
随吞吐上升到 209 s，A1 / A2 的收益会比 L4 时更大。

后续的 py-spy 采样（`runs3m/q12_prof_1104/p6_m3_p64`，不开 diag_why）把这两项拆到了函数级：最大头是"写回覆盖
槽位"的键驱逐（`update_from_output` 的 50%）及其在 worker 输出合并时的集合 + 排序（主线程 4.2%），其次是交接导出
钉块、C4A 置换键交换、缓存登记里的 `get_group_id`。执行计划见 `PLAN_mainthread_keys_20261105.md`。
