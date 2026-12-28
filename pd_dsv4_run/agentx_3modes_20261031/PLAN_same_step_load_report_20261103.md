# 计划：DRAM 加载"本步上报、下一步就算"（2026-11-03）

## 0. 目标

P 从 Mooncake store（DRAM）加载前缀时，现在是"第 i 步发起，第 i+3 步才算"。本计划实现：

1. 第 i 步发起的读取，在第 i 步结尾再检查一次；读完了就跟着第 i 步的结果一起上报。
2. 下一步塞不满 token 预算、且有加载在途时，主线程先取最老一步的结果，再调度下一步，而不是"先补满批队列再取结果"。

预期：加载完成的请求在第 i+1 步就参与计算，加载不再额外等任何一轮；剩下的只有任意两步之间都有的
"主线程派活"间隔（收结果 → 处理结果 → 调度）。主线程本身的开销不在本计划范围内。

验证不依赖数小时的 AgentX 压测：单测分钟级，真机定向微场景每个版本约 15 分钟。

## 1. 背景数据（e2，`runs3m/q7_permpp_1103/e2_m3_p64`）

- 请求 d：在 #1913 准入，#1916 才算。P 最后一个计算步结果回到主线程（39.38 s）到调度算 d 的步
  （43.81 s）共 4.43 s，其中主线程忙 4.10 s，等 worker 0.26 s；d 的数据 39.77 s 就读完了。
- 请求 c：B 机在 #1907 的检查点（21.67 s）发起读取并立即检查，22.08 s 读完，#1907 的结果 22.62 s
  才发出——读完比结果发出早约 0.5 s，但名单已封口，只能由 #1908 报告。
- A 机 GPU 在正式窗口 1944 s 里：算 994 s；两步紧挨着却在等主线程派活 403 s；中间夹着空步
  （没活可算，等加载或等请求）415 s。本计划只针对最后这类里"等加载"的部分。

## 2. 原理

两处"多等一轮"的来源：

- **检查与发起同在一个检查点。** worker 每步只在前向发射后调用一次连接器的 `get_finished`：
  先把本步的读取交给读线程，紧接着收集已完成的读取。本步发起的读取不可能出现在本步的名单里。
- **先补满队列再取结果。** PP2 下批队列深度为 2，主线程处理第 j 步结果之前，第 j+1 步已经调度；
  处理完后先调度第 j+2 步再取第 j+1 步的结果。所以第 j 步结果里的消息，最早只能被第 j+2 步用上。

两处各去掉一轮：本步结尾再查一次，消息进入第 i 步的结果；塞不满时先取结果，第 i+1 步就能用上。

## 3. 设计

### 3.1 Worker：本步结尾再查一次

- **位置。** `GPUModelRunner.sample_tokens`（`vllm/v1/worker/gpu_model_runner.py:5729`）开头。PP 的
  非末级 rank 在这里通过 `ModelRunnerOutput.with_kv_conn_output_only` 交回 KV 连接器输出（:5733–5740），
  末级 rank 在 :5923–5938 交回；两条路径都先经过开头。此时前向已完成（实测：A 机检查点到
  `execute_model` 返回约 1.3 s，B 机约 0.95 s；读取约 0.4 s）。
- **新接口。** `KVConnectorBase_V1.poll_late_recv() -> tuple[set[str], set[int]]`，默认返回空。
  `MultiConnector` 对子连接器取并集；`MooncakeStoreConnector` 转给 worker：
  **先** `recv_thread.get_and_clear_finished_requests()`，**后**
  `get_and_clear_block_ids_with_load_errors()`。读线程在加载失败时先登记出错块、再标记完成
  （`mooncake/store/worker.py` `_handle_request`），所以这个顺序保证完成集合里每个请求的出错块
  都在同一份输出里。现有 `get_finished` 路径也是这个顺序。
- **合并。** 结果并入 `self.kv_connector_output.finished_recving` 和 `invalid_block_ids`
  （为 `None` 时新建）。`get_and_clear` 保证每个 worker 对每个请求只报一次，`KVOutputAggregator`
  按"凑满 8 个 worker"计数的逻辑（`kv_connector/utils.py:50`）不用改。
- **空步。** 空步不走 `sample_tokens`（引擎直接用 `execute_model` 的结果），检查点就是发起的
  瞬间。在 `kv_connector_no_forward`（`kv_connector_model_runner_mixin.py:36`）里：本步若发起了
  读取，带上限地等这些读取完成（默认 500 ms，`UNIFIED_KV_EMPTY_STEP_LOAD_WAIT_MS`），再调用一次
  `poll_late_recv()`。读线程需要提供"等待指定请求完成"的方法（条件变量）。
- **开关。** `UNIFIED_KV_LATE_RECV_POLL=1`，默认关闭，只在 P（producer）上生效。

### 3.2 引擎与调度器：塞不满时先取结果

- **位置。** `EngineCore.step_with_batch_queue`（`vllm/v1/engine/core.py:692`）开头的
  `if self.scheduler.has_requests():`。改为：批队列非空且 `scheduler.should_drain_before_schedule()`
  为真时，本次不调度，直接走下面的 `batch_queue.pop()` → `update_from_output()`。
- **判断条件** `Scheduler.should_drain_before_schedule()`，三者同时成立才返回真：
  1. 有请求处于 `WAITING_FOR_REMOTE_KVS` 且不在 `finished_recving_kv_req_ids` 里（加载在途）；
  2. 下一步塞不满：运行队列未调度的 token（与 `schedule()` 第 620 行同一公式）加上等待队列中
     可直接计算的请求的 token，小于 `max_num_scheduled_tokens`。新到达、可能需要加载的请求按
     prompt 长度计入（保守：有新活时不启用）；
  3. 开关打开。
- **安全性。** 队列为空时一定调度，不会死等；每次最多多等一份结果。只在塞不满时启用，满载时
  行为与现在完全相同。
- **开关。** `UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=1`，默认关闭，只在 P 上生效。

### 3.3 不改的部分

准入受 token 预算约束、store 同步查询、主线程上的统一 KV 逻辑、D 侧行为，都不在本计划里。

## 4. 风险与对策

| 风险 | 对策 / 验证 |
|---|---|
| 同一请求被某个 worker 报两次，汇总计数错乱 | `get_and_clear` 语义；单测覆盖"`get_finished` 与 `poll_late_recv` 不重复" |
| 完成先上报、出错块晚一步上报，调度器把失败的加载当成功 | 先取完成、后取出错；单测构造"失败加载在两次查询之间完成" |
| 非末级 PP rank 的输出路径漏掉合并 | 单测分别覆盖 `execute_model_state is None` 与正常分支；真机检查 A/B 两机的上报时刻 |
| 空步等待拖慢紧随其后的计算步 | 只在本步发起了读取时等待，有上限；微场景测量 |
| 先取结果使 PP 流水线变空 | 只在塞不满时启用；微场景 B 测量 GPU 空闲 |
| 抢占或中止中的加载 | 走原有路径：`_update_from_kv_xfer_finished` 对非 `WAITING_FOR_REMOTE_KVS` 的请求只释放块 |

## 5. 快速验证

### 5.1 L0：单测（本地 CPU，分钟级）

- `tests/v1/kv_connector/unit/test_mooncake_store_worker.py` 新增：读取在 `get_finished` 之后完成，
  `poll_late_recv` 能收到；失败加载的出错块与完成在同一次返回；两次查询不重复报告。
- `tests/v1/unified_kv/test_drain_before_schedule.py`（新）：沿用
  `tests/v1/unified_kv/test_peer_fetch_install_flush.py` 里 `_make_engine_core_stub` 的写法驱动
  `step_with_batch_queue`：条件为真且队列非空时不调用 `schedule()`、先 `update_from_output()`；
  队列为空时照常调度；开关关闭时与现状一致。
- 调度器层：用 `tests/v1/kv_connector/unit/utils.py` 的 `create_scheduler` / `create_request` /
  `create_model_runner_output`，构造异步加载请求在第 i 步结果里报完成，断言下一次 `schedule()`
  就给它分配 token；覆盖判断条件的各分支（运行中 prefill 剩余 token、等待队列、无加载在途）。
- 回归：`tests/v1/unified_kv/test_peer_fetch_install_flush.py`、`test_early_peer_fetch_install.py`、
  `tests/v1/kv_connector/unit/test_mooncake_store_scheduler.py`、`test_mooncake_store_worker.py`、
  `test_invalid_blocks_correctness.py`、`test_kv_load_failure_recovery.py`。

### 5.2 L1：真机定向微场景（丙对，每个版本约 15 分钟）

不跑 AIPerf，只跑钩子脚本：`run_3m.sh pair_bing.env RUN ukv-store 1:0 -- probe_dram_hit.py`。
开 `diag_why` 与 `diag_census` 的逐步记录（同 e2），加 `VLLM_SERVER_DEV_MODE=1` 以开放
`/reset_prefix_cache`（默认 `reset_external=false`，只清 P 显存里的前缀缓存，不动 store）。

`scripts3m/probe_dram_hit.py`（新）：

- **场景 A：P 空闲时的 DRAM 命中。** 经代理（`PROXY_URL`，完整 P→D 路径，触发交接导出）发 64K
  token 的前缀 X → 等导出完成 → `POST $P_URL/reset_prefix_cache` → 经代理发 X + 2K 新 token
  （`max_tokens=16`，`temperature=0`）。每轮换新前缀，重复 5 次。
- **场景 B：P 忙时，在最后一块准入。** 同样先种好 X 并清显存缓存；直接向 P 发 32K token 的冷
  prompt Y（4 块），在 Y 开始计算约一个步长后经代理发 X + 2K。重复 5 次。
- **正确性。** 场景 A 的探针输出，与不清显存缓存（HBM 命中）的同一 prompt 逐 token 对比，必须
  一致；日志中不得出现 load error 或 connector fault。

`diag_why/analyze_probe.py`（新）：对每个探针，从 `why_step` / `why_out` / `why_load` / `exec` 记录
算出准入步 k、得知步、首次计算步、k 到首算的步数、首算前 A/B 两机的 GPU 空闲、TTFT。

判定标准：

| 指标 | 旧版（预期） | 新版（通过条件） |
|---|---|---|
| 场景 A：准入到首算的步数 | k+3 | k+1 |
| 场景 A：读完到首算 | 约 3 轮主线程工作（d：4.1 s） | 约一次派活间隔 |
| 场景 B：Y 最后一步到 X 首算之间的 GPU 空闲 | 含 2–3 轮空步 | 无空步，只剩一次派活间隔 |
| 输出一致性、错误日志 | — | 一致、无错误 |

两个版本在同一对机器、用同一脚本和同一随机种子各跑一次：旧版 `trees/headrb1_permpp`，
新版 `trees/headrb1_samestep`（在前者基础上同步本计划的改动，两机都要同步）。

### 5.3 L2：闭环确认（可选，L1 通过后只跑一次）

AgentX p64 正式窗口前有约 47 分钟的预热，不适合迭代。L1 通过后按 e2 配置跑一次 `64:1800`，
用 `analyze_why.py` 看"加载中 → 得知"各段，用 A 机空闲拆分脚本（`/tmp/idle_split.py` 的做法）
看"夹着空步的空闲"是否下降，TTFT 与吞吐作为参考。

## 6. 步骤

| 步骤 | 内容 | 预计 |
|---|---|---|
| 1 | 3.1 worker 侧改动 + L0 worker 单测 | 半天 |
| 2 | 3.2 引擎/调度器改动 + L0 引擎与调度器单测 + 回归 | 半天 |
| 3 | `probe_dram_hit.py`、`analyze_probe.py`；先在旧版树上跑 L1，确认能稳定复现 k+3 | 1 小时 |
| 4 | 同步新树，跑 L1 新版，对比判定 | 30 分钟 |
| 5 | （可选）L2 一次 | 约 1.5 小时 |

## 7. 后续（不在本计划内）

本计划完成后，剩余空泡主要是主线程派活间隔：e2 中两步紧挨着却空等的 403 s，以及得知完成
后那一次派活。对应主线程开销优化（`EngineCore` profile：统一 KV 新增逻辑 27.3%、"每层一组"
放大 7.5%、store 同步查询 14.5%），另立计划。

## 8. 执行结果（2026-11-03 夜）

### 8.1 实现

两个开关都默认关闭，只在 `UNIFIED_KV_ROLE=producer` 上生效（`UKV_EXTRA_ENV` 会同时传给 D，
D 上不起作用）。

- **Worker（3.1）。** `KVConnectorBase_V1.poll_late_recv(wait_s=0.0)`，`MultiConnector` 取并集，
  `MooncakeStoreConnector` 转给 `MooncakeStoreWorker.poll_late_recv`：先取完成集合、后取出错块。
  `get_finished` 记下本步发起的读取（`_step_issued_loads`，并扣掉本步已报告的）；读线程共享一个
  条件变量，每完成一个读取 `notify_all`，`_wait_for_recving` 据此带上限地等。
  `KVConnectorModelRunnerMixin.poll_late_kv_recv` 把结果并入本步输出；调用点为
  `GPUModelRunner.sample_tokens` 开头（两条 PP 输出路径都经过）与 `kv_connector_no_forward`
  末尾（空步，`wait_s = UNIFIED_KV_EMPTY_STEP_LOAD_WAIT_MS / 1000`，只在本步发起了读取时等）。
- **引擎与调度器（3.2）。** `SchedulerInterface.should_drain_before_schedule()` 默认 False；
  `Scheduler` 实现三条件判断（`_num_next_step_tokens` 对运行队列沿用 `schedule()` 的跳过条件与
  公式；等待队列中在途加载与等待流式输入的记 0，其余按剩余 token 记，至少 1）。
  `EngineCore.step_with_batch_queue` 在批队列非空且判断为真时不调度，直接取最老一步的结果。
- 改动文件（工作区，未提交）：`vllm/v1/unified_kv/config.py`、`kv_connector/v1/base.py`、
  `multi_connector.py`、`mooncake/store/{connector,worker}.py`、
  `vllm/v1/worker/{gpu_model_runner,kv_connector_model_runner_mixin}.py`、
  `vllm/v1/core/sched/{interface,scheduler}.py`、`vllm/v1/engine/core.py`。

### 8.2 L0 单测

- 新增 `tests/v1/unified_kv/test_late_recv_poll.py`（17 项：开关门控、`MultiConnector` 并集、
  合并到本步输出、空步等待时长、`sample_tokens` 的 `execute_model_state is None` 分支与正常分支）、
  `tests/v1/unified_kv/test_drain_before_schedule.py`（12 项：引擎不调度先取结果 / 队列空照常调度 /
  开关关闭与现状一致；调度器"第 k 步结果报完成 → 下一次 `schedule()` 就算"，以及运行中 prefill
  剩余 token、新请求、已加载请求、最后分块等输出、无加载在途、开关关、D 角色、暂停各分支）；
  `test_mooncake_store_worker.py` 新增 7 项（读取在 `get_finished` 之后完成能被收到；两次查询
  不重复；失败加载的出错块与完成同一次返回；读完介于两次读取之间时出错块不晚于完成；带上限的
  等待；本步已报告的不再等）。
- 回归（`UNIFIED_KV_CONSERVE_POOL=0 CUDA_VISIBLE_DEVICES=`，`tests/v1/unified_kv` 全部、
  mooncake store / multi / invalid blocks / load failure / output aggregator / remote prefill /
  stalled load 等 connector 单测、`tests/v1/core/test_scheduler.py`）：改动前 108 failed / 2023
  passed，改动后 108 failed / 2059 passed，失败集合逐项相同（均为既有失败），多出的 36 项即新增
  单测。不设 `UNIFIED_KV_CONSERVE_POOL=0` 时 `test_mooncake_store_worker.py` 有 11 项既有失败，
  改动前后相同。
- ruff check / format、typos 无新增问题；mypy（`tools/pre_commit/mypy.py 3.12`，10 个改动文件）
  相对改动前无新增错误。

### 8.3 树与诊断

- 新树 `trees/headrb1_samestep`（`headrb1_permpp` 的硬链接副本，10 个改动文件单独替换），
  `.py` 汇总哈希 `dd2a6329b38d3384414db203f0a859bf`，甲 B 机（本机）与丙两机一致；三机
  `headrb1_permpp` 仍为 `02e8d1c6255bc72ff1204834fd90a595`。
- 丙两机 `diag_why/sitecustomize.py`：同时包装 `poll_late_recv`，晚到的读取照样写 `why_load`
  （带 `late: true`），空步等待写 `why_late`；`diag_census/sitecustomize.py`：
  `UKV_DIAG_FLUSH_N`（默认 50，短跑用 1）。原件存为 `*.pre_samestep`。

### 8.4 L1 结果（丙对，`runs3m/q9_samestep_1103/{o1_old,n1_new}`）

配置同 e2（`diag_why` + SM 扣减 + 普查，提前安装 1，C4A 置换 1），只跑 hook。每个场景 5 轮，
两版同一种子、同一组 prompt。探针 X 约 64.5K token（`chat` 模板、非思考模式、问 X 中某条记录的
颜色），新 token 2048；场景 B 的冷 prompt Y 为 28672 token（3 × 8192 + 4096），使 X 能和 Y 的
最后一块同一步准入。

| 指标（中位数） | 旧版 o1 | 新版 n1 |
|---|---|---|
| 场景 A：准入到首算（`schedule()` 次数） | 84（83–86，空步空转） | **1**（5/5） |
| 场景 A：得知完成的那一步（相对准入步） | 准入后若干空步 | **0**（8 个 worker 全部由本步晚查报告） |
| 场景 A：读完 → 首算 | 0.002 s | 0.002 s |
| 场景 A：TTFT | 2.29 s | 2.30 s（A0 6.14 s，见下） |
| 场景 B：X 准入步相对 Y 最后一步 | 0（5/5） | 0（5/5） |
| 场景 B：准入到首算 | **k+3**（5/5） | **k+1**（5/5） |
| 场景 B：得知完成的那一步 | k+1 | **k** |
| 场景 B：Y 最后一步与 X 首算之间的空步 | 2 | **0** |
| 场景 B：读完 → 首算 | 0.62 s | 0.60 s |
| 场景 B：A 机 GPU 在 X 首算前的空闲 / B 机 | 1.05 / 0.11 s | 1.04 / 0.11 s |
| 场景 B：P 侧 发送 → 首算 / 发送 → 交接 | 5.76–5.84 / 7.12–7.21 s | 5.73–5.75 / 7.11–7.13 s |
| 场景 B：TTFT | 7.63 s | 7.62 s |
| 答案正确 / 与 HBM 命中逐 token 一致 / store 命中 | 10/10、10/10、每轮 64512 token | 10/10、10/10、每轮 64512 token |
| 日志（load error、`UKV_FAULT`、Traceback） | 0 | 0 |

判定：步数指标全部达到（A：→ k+1；B：k+3 → k+1、空步 2 → 0），正确性通过。时间上的收益在
微场景里只有几十毫秒，原因如下：

1. **场景 A 的旧版并不是 k+3。** P 空闲时，引擎在加载期间不停地调度空步（每个往返几毫秒），
   约 0.39 s 的加载里转了 80 多个空步；读完后最多 2 个空步就得知并调度，读完 → 首算只有 2 ms。
   计划里"约 3 轮主线程工作（d：4.1 s）"来自 e2 的忙时，空闲 P 上复现不出来。
2. **场景 B 少掉的两轮是空步。** 旧版多出的两轮（k+1、k+2）在空闲主线程上只要约 35 ms；
   新版在 k 的结果里就得知，P 侧首算早 20–90 ms。
3. **A 机约 1 s 的空闲是流水线结构造成的。** B 机（第 1 级）要先跑完第 k−1 步才能处理第 k 步的
   元数据，B 机的读取在第 k 步检查点（准入后约 1.98 s）才发起，约 2.13 s 读完；第 k 步结果约
   2.72 s 回到调度器。X 的首算最早只能在这之后调度，所以 A 机从 Y 最后一块算完（约 1.78 s）到
   X 首算之间约 1 s 的空闲两版都有。
4. 加载与计算重叠时变慢（准入 → 全部读完：空闲 0.39 s，与 Y 最后一块重叠时 2.15 s），主要是
   B 机读取发起得晚；单个 worker 的读取本身仍约 0.15 s。

新版 A0 的 TTFT 6.14 s 来自 P 上 X 首算那一步（及紧接的参考请求那一步）的 `execute_model`
本身变慢（A 机 2.43 s、B 机 4.84 s，其余各轮 0.6 s / 1.4 s），不在调度或等待路径上，计算步上
新增的只是 `sample_tokens` 开头一次不等待的查询；判断为一次性干扰。B3、B4 的 TTFT 高出约
0.3 s 全部在 D 侧（交接 → 首 token 0.90 / 0.78 s，其余 0.50 s），D 上两个开关不生效。

### 8.5 L2（丙对，`runs3m/q9_samestep_1103/l2_m3_p64`，2026-11-04 00:23–01:49）

配置同 e2 加 `UNIFIED_KV_LATE_RECV_POLL=1 UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=1`，树
`headrb1_samestep`。冒烟通过；`status=completed`，`FAILED_*=0`，`cancel=0 err=0`；提前安装
`mismatches=0 fallback_flushes=0`；置换路径沿用 e2；`UKV_FAULT` / 闸门超时 / shutdown 前
Traceback 均为 0。

| 指标 | e2（旧版） | L2（本计划） |
|---|---|---|
| 输出吞吐 / 完成请求 | 209.4 tok/s / 490 | 211.2 / 488 |
| TTFT 均值 / p90 | 49.9 / 85.7 s | 53.1 / 83.5 s |
| ITL / 按 e2 批分布重加权 | 96.0 / 93.5 ms | 91.9 / 90.7 ms |
| P 两级都在跑 | 51% | 50% |
| 准入 → 调度器得知（p50） | 9.18 s | 10.15 s |
| 读完 → 上报（慢工人，p50） | 2.55 s | 2.43 s |
| 最后上报 → 调度器得知（p50） | 2.09 s | 2.52 s |
| A 机：紧挨 token 步之间的空闲（等主线程） | 403 s / 394 缝 | 486 s / 398 缝 |
| A 机：夹着空步的空闲（等加载/请求） | 415 s / 71 缝 | **360 s / 52 缝** |
| 普查：自由块带哈希 / C4A 占比 | 13.2% / 38.6% | 13.8% / 37.9% |

机制确认（`why_load` / `why_late`）：

- 3472 条加载记录中 **1546（44.5%）带 `late: true`**；空步等待 `why_late` 368 条（上限
  0.5 s）。
- 被晚查抓住的 worker：`end→reported` 均值 0.49 s / p50 0.39 s；走原 `get_finished` 路径的
  仍为 3.33 / 3.00 s。e2 全体为 2.11 / 1.96 s。
- 按请求看最慢 worker：182/431（42%）一个晚查都没有，139/431（32%）八个 worker 全是晚查；
  因此 per-req `max(end→reported)` 几乎没动（e2 2.55 → L2 2.43 s）。

按步计数（`analyze_probe.py` 的口径套到窗口内全部加载请求，`real` 含 quiet 空步）：

| 指标 | e2 | L2 |
|---|---|---|
| 准入同一步的结果里就得知 | 0 / 436 | **132 / 430（31%）** |
| 准入 → 得知（步，均值；分布） | 1.38；1:299 2:122 3+:15 | 0.84；0:132 1:233 2:65 |
| 得知 → 首算（步，p50） | 3 | 3 |
| 准入 → 首算（步，均值 / p50） | 6.14 / 4 | 4.81 / 4 |
| 准入 → 首算（秒，均值 / p50） | 19.6 / 15.5 | 18.3 / 15.4 |

8 个 worker 全被晚查抓住的 139 个请求准入 → 得知 7.1 s，其余约 12 s。

代价：`drain_before_schedule` 在窗口内触发 36 次，每次主线程阻塞均 3.07 s（共 111 s），
其间 A 机 GPU 空闲 97 s；drain 之后那一步平均 4624 token（p50 4740），本可与在途那步重叠。
扣掉正常约 1 s 的派活间隔仍约 60 s，与"夹着空步的空闲"省下的 55 s 相当（紧挨步之间的空闲
+83 s）。空步等待每 rank 共 11.5 s（A）/ 15.7 s（B）。

判定：正确性通过；机制在闭环里生效（同步得知 0 → 31%，准入 → 首算步数均值 −22%），但没有
转化为吞吐/TTFT：(1) 请求级要 8 个 worker 都赶上本步 `sample_tokens`，B 机元数据晚到（准入 →
最后入队 3.8 s）、读线程排队均值 0.84 s，覆盖只有约 1/3；(2) 得知后仍要等 2 步结构性流水
（队列深度 2）加约 1 步预算/分配；(3) P 是闭环里的瓶颈，GPU 忙时 994 → 980 s、总空闲
818 → 846 s 没有下降，省下的时延被准入前排队吸收（arrive → admitted 16.6 → 19.7 s）；
(4) drain 在满负载下把空步空闲换成了主线程空闲。建议保留晚查，drain 收紧为"下一步本来为空
才 drain"或关闭。

### 8.6 与计划的差异


- 晚查放在 `sample_tokens` 开头，对两条 PP 输出路径只有一个调用点。
- 空步等待只等"本步发起、且 `get_finished` 尚未报告"的读取；`get_finished` 本身已收集到的从
  等待集合里扣掉，否则会白等到上限。
- 场景 B 的冷 prompt 用 28672 token（最后一块不满），否则 Y 的最后一块占满预算，X 要等到下一步
  才能准入。
- 正确性检查改为 chat 模板（非思考模式）下问 X 中的一条记录：答案只依赖从 DRAM 载入的 KV；
  "与 HBM 命中逐 token 对比"作为附加项保留（参考请求在探针之后不清缓存重发）。
- `diag_why` 需要同时包装 `poll_late_recv`，否则晚到的读取没有 `why_load` 记录。

### 8.7 产物

| 内容 | 位置 |
|---|---|
| 代码与单测 | 工作区（未提交），见 8.1、8.2 |
| 树 | 甲 B 机、丙两机 `trees/headrb1_samestep` |
| L1 探针 | 丙 A `scripts3m/probe_dram_hit.py`（hook；环境变量 `PROBE_ROUNDS`、`PROBE_SCENARIOS`、`PROBE_PREFIX_TOKENS`、`PROBE_NEW_TOKENS`、`PROBE_COLD_TOKENS`、`PROBE_B_DELAY_S`、`PROBE_EXPORT_WAIT_S`、`PROBE_SEED`） |
| L1 分析 | 丙 A `diag_why/analyze_probe.py CASE_DIR DIAG_A DIAG_B [--json OUT]` |
| 运行脚本 | 丙 A `runs3m/q9_samestep_1103/queue_l1.sh NAME TREE [VAR=VALUE ...]`、`queue_l2.sh` |
| L1 运行 | 丙 A `runs3m/q9_samestep_1103/{o1_old,n1_new}`（`analyze_probe.{txt,json}`、`diag`、`diag_b`、`p1/ukv_store_p1/{probes.jsonl,probe.json}`） |
| L2 运行 | 丙 A `runs3m/q9_samestep_1103/l2_m3_p64`（`quick.txt`、`analyze_{why,engine,early}.txt`、`idle_split.txt`、`census_mean.txt`、`itl_vs_batch.txt`、`summary.json`、`diag`/`diag_b`） |
| 多 run 对比 | 丙 A `diag_why/cmp_samestep.py NAME=RUN_DIR ...`（晚查覆盖按级/按同批位置、读线程排队与读取、准入 → 得知/首算步数、A 机空闲拆分与空步空闲按队列状态归类、drain 与空步等待代价） |
| L3 运行 | 丙 A `runs3m/q9_samestep_1103/{queue_l3.sh,analyze_l3.sh}`，结果 `l3_rt4_m3_p64/cmp_samestep.txt` 等 |

### 8.8 空步的成因与 L3（2026-11-04）

L2 的逐步记录（`cmp_samestep.py`）给出的空步成因：

- 夹着空步的 A 机空闲 360 s 中，58% 时队列里只剩在途加载，31% 是显存块分配失败，约 1% 是 P 上
  没有请求。
- 结构性下限：批队列深度 2，主线程调度第 k+1 步时还没收到第 k 步结果，所以第 k 步准入的加载
  即使读取耗时为 0，最早也在第 k+2 步计算。而等待队列只在本步预算有剩余时才被扫描
  （`scheduler.py` 第 807 行 `token_budget > 0`；异步加载本身 `num_new_tokens = 0`，不占预算），
  即准入时本步已不满，第 k+1 步常为空步。
- "只剩加载"的空闲段里，在途加载中位数 4.5 个，来自 1–2 个准入步，空闲开始前约 5 s 才准入；
  它们准入前 96–99% 的时间处于"未被扫到"。若到达即准入且延迟不变，最多消掉这部分空闲的 2/3
  （L2 132 / 197 s），其余是请求到得太晚。得知完成后，结束空闲的那个加载中位数 0.5–0.7 s 内
  就被调度，不再额外等预算。
- 晚查覆盖低的原因是每个 worker 只有一个读线程（`VLLM_MOONCAKE_LOAD_RECV_THREADS=1`），同一
  检查点交入的多个读取串行：同批第 1 个排队 0 s、被抓住 69%，第 4 个起排队 1.41 s、18%。单次
  store 调用约 6.1 MB / 4.3 ms（约 1.4 GB/s），受调用延迟限制而非带宽。

L3（`l3_rt4_m3_p64`）：配置同 L2，`UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0`、
`VLLM_MOONCAKE_LOAD_RECV_THREADS=4`，代码与树不变。8 个 P worker 均启动 4 个读线程，冒烟通过
（含 21760 token store 命中）。新增单测
`test_store_worker_late_recv_with_two_recv_threads_reports_each_load_once`（两个读线程共享队列：
`get_finished` 与 `poll_late_recv` 每个加载只报一次、失败块不晚于完成）。

结果（2026-11-04 03:29–04:55，`failed=0`，`cancel=0 err=0`，提前安装 `mismatches=0
fallback_flushes=0`，`UKV_FAULT` / 闸门超时 / shutdown 前 Traceback 均为 0）：

| 指标 | e2 | L2 | L3 |
|---|---|---|---|
| 输出吞吐 / 完成请求 | 209.4 / 490 | 211.2 / 488 | 206.5 / 485 |
| TTFT 均值 / p90（s） | 49.9 / 85.7 | 53.1 / 83.5 | 53.5 / 93.5 |
| ITL / 按 e2 批分布重加权（ms） | 96.0 / 93.5 | 91.9 / 90.7 | 93.5 / 92.9 |
| 晚查覆盖（A 级 / B 级 worker） | — | 49% / 39% | **70% / 56%** |
| 同批第 4 个起被抓住 / 排队 p50 | — | 18% / 1.41 s | 53% / 0.73 s |
| 读线程排队 p50 / 单次读取 p50 | 0.49 / 0.27 s | 0.47 / 0.27 s | **0.02 / 0.49 s** |
| 准入同一步就得知 | 0 / 436 | 132 / 430 | 169 / 428（39%） |
| 准入 → 得知（慢 worker，均值） | 10.38 s | 10.01 s | 9.80 s |
| A 机：计算 / 紧挨步间空闲 / 夹空步空闲 | 994 / 403 / 415 s | 980 / 486 / 360 s | 1015 / 455 / 342 s |
| 夹空步空闲中"只剩加载" / 分配失败 | 271 / 111 s | 208 / 112 s | 212 / 102 s |
| drain 次数 | 0 | 36 | 0 |

- 满 8192 token 的一步：A 机 exec p50 2.00 / 2.01 / 1.97 s，B 机 3.29 / 3.21 / 3.19 s，多读线程
  没有拖慢前向；L3 的 A 机计算时间多出来是因为同样 3.16M token 分成了更多步（478 vs 450）。
- 多读线程消掉了排队，但单次读取变慢约一倍（batch_get 慢 worker 0.23 → 0.44 s），并发读取之间
  存在共享瓶颈（单一池所有者 / 传输引擎），所以同批读完的总时间缩短有限；请求级同步得知只从
  31% 升到 39%。此前"受调用延迟限制、多线程大概率有效"的判断只对了一半。
- 关闭 drain 收回了紧挨步间空闲 31 s（486 → 455 s）；"只剩加载"的空闲 208 → 212 s 没有变化。
  A 机总空闲 819 / 846 / 797 s，吞吐与 TTFT 在单次运行的波动范围内。

判定：不改代码的两个开关解决不了"等加载"的空泡。覆盖率提高只能把部分加载的报告提前一步，
而空泡的主因是准入晚（预算门控）加上批队列深度 2 的结构性 k+2，需要前瞻准入（代码改动）。
`VLLM_MOONCAKE_LOAD_RECV_THREADS` 取 4 无副作用，可保留；`UNIFIED_KV_DRAIN_BEFORE_SCHEDULE`
应保持关闭。

## 9. 前瞻准入（2026-11-04）

### 9.1 离线回放

`diag_why/replay_lookahead.py`（丙 A，结果 `runs3m/q9_samestep_1103/replay_lookahead.txt`），
在记录的时间线上做一阶反事实：每个记录的 `schedule()` 步上，已知工作量 = 已到达且无需加载或
加载已准入的请求在本步之后还要算的 token；不足 H × 8192 时，按到达顺序准入尚未准入的加载，直到
补足，且本步空闲块减去提前占用的块再减去该请求的块不低于水位 W。提前准入的加载按准入提前量
提前开始计算（准入 → 首算延迟不变）；每个"只剩在途加载"的 A 机空闲段内用流体服务器（速率 =
窗口 token /（计算 + 紧挨步间空闲）≈ 2140–2220 tok/s）重放；内存代价 = 记录中成功、但扣掉提前
占用的块后会失败的分配。

| H | W（块） | e2 消掉 / 267 s | L2 / 197 s | L3 / 194 s | 平均多占块（e2 / L2 / L3） | 新增分配失败 |
|---|---|---|---|---|---|---|
| 1 | 4000 | 39 s | 18 s | 37 s | 226 / 264 / 198 | 12 / 9 / 7 |
| 2 | 4000 | 57 s | 41 s | 63 s | 467 / 726 / 414 | 21 / 23 / 11 |
| 2 | 8000 | 53 s | 37 s | 55 s | 446 / 616 / 339 | 18 / 22 / 6 |
| 3 | 4000 | 61 s | 47 s | 69 s | 676 / 1314 / 711 | 25 / 35 / 16 |
| 99（≈到达即准入） | 4000 | 97 s | 53 s | 84 s | 4870 / 6976 / 6263 | 137 / 154 / 164 |

- 窗口内成功分配约 1130 次、已有失败 350–470 次；块池 80463。
- 不计工作量上限（第一个提前就绪的加载一到即认为空闲段被填满）时 H = 2 可消掉 91–110 s；计入
  后减半，因为一个加载只带中位数 1.9K token 的计算，GPU 很快又空下来。
- 选 H = 2、W = 4096：多于 2 步收益很小、内存代价翻倍。

### 9.2 实现

- 开关：`UNIFIED_KV_LOAD_LOOKAHEAD_STEPS`（默认 0 关闭，只在 producer 生效，
  `config.load_lookahead_steps()`）、`UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS`（默认 4096）。
- `Scheduler.schedule()` 等待循环：原来 `while ... and token_budget > 0`。改为预算用完后进入
  "只准入加载"模式：首次进入时用 `_load_lookahead_tokens()` 算缺口（H × `max_num_scheduled_tokens`
  减去运行中请求本步之后的剩余 token、在途/已加载请求的剩余 token），缺口 ≤ 0 即退出（关闭时恒为
  0，行为与原来一致）。此模式下：已加载/恢复的请求（`num_computed_tokens > 0`）原样移到本步跳过
  队列，继续往后找；新请求查完命中后若不是异步加载则停止（保持先来先服务）；异步加载走原有准入
  路径，`reserved_blocks` 在主块池（namespace `None`，与诊断 hook 的空闲块口径一致）上加水位
  （`_with_load_lookahead_watermark`）；准入后缺口减去该请求的剩余 token。
- 单测 `tests/v1/unified_kv/test_load_lookahead.py`（15 项：开关与解析、关闭时不准入、缺口内准入
  且不占预算、只准入补足缺口的最少个数、已知工作量够时不准入、在途加载计入已知工作量、需要计算的
  新请求挡住后面的加载、已加载请求不挡且保持队首、水位、consumer 不生效、预算有剩余时照旧）。
- 回归（同 8.2 的套件加 store connector / coordinator / export）：108 failed / 2104 passed；
  108 项在去掉本改动的 `scheduler.py`/`config.py` 上同样失败（逐项相同）。mypy 无新增错误。
- 树 `trees/headrb1_lookahead`：`headrb1_samestep` 的硬链接副本，`scheduler.py`（本改动作为补丁
  打在 samestep 版上，不含工作区里无关的 stall-evict 改动）与 `config.py` 单独替换；`.py` 汇总哈希
  `b79c02e1ff8c9e5a624b9b3474fe488c`，甲 B 机、丙两机一致；`headrb1_samestep` 不变（`dd2a6329…`）。

### 9.3 L1（丙对，`runs3m/q9_samestep_1103/{n2_look,n2_base}`）

配置：树 `headrb1_lookahead`，晚查 1、drain 0、读线程 4、水位 4096；`n2_look` 前瞻 2 步，
`n2_base` 前瞻 0（其余相同）。两次各 10 轮答案全部正确、与 HBM 命中逐 token 一致，无 load error /
`UKV_FAULT`。

场景 B（Y 28672 token 正在算时 X 到达）：

| 指标（中位数，从 X 发送起） | n2_base（前瞻 0） | n2_look（前瞻 2） |
|---|---|---|
| X 准入 | 3.00 s（与 Y 最后一块同一步） | **1.26 s（Y 最后一块之前一步）** |
| X 首算调度 | 5.77 s | **4.89 s** |
| Y 最后一块与 X 首算之间 A 机 GPU 空闲 | 1.04 s | **0.07 s** |
| X 那一步在 A 机的执行 | 5.83 + 0.61 s | 4.97 + **1.46 s** |
| X 那一步在 B 机的执行 | 5.84 + 1.22 s | 5.83 + 1.20 s |
| P 交接 / TTFT | 7.13 / 7.67 s | 7.11 / 7.64 s |

（L1 时的 n1_new——samestep 树、drain 1——与 n2_base 几乎相同：首算 5.74 s、交接 7.11 s。）

前瞻按设计工作（提前一步准入、A 机空闲 1.04 → 0.07 s），但 P 交接时刻没变：X 那一步在 A 机
提前 0.85 s 开始，执行却从 0.61 s 变成 1.46 s，结束时刻相同（6.43 s）——它要等 B 机算完 Y 的
最后一块（5.82 s）才能开始算。

### 9.4 新发现：PP 下采样 token 广播把 A 机串到 B 机后面

`GPUModelRunner.sample_tokens` 在异步调度 + PP 下，非末级 rank 调用
`_pp_receive_prev_sampled_token_ids_to_input_batch()`：只要本步不全是分块 prefill 的中间块
（`_is_all_reqs_chunked_prefill()` 为假，即有请求的最后一块），就从末级 rank 广播接收本步采样的
token。A 机下一步的 kernel 排在这个广播后面，所以要等 B 机算完本步才能开始。AgentX 中：

| | L2 | L3 |
|---|---|---|
| 含某个请求最后一块（触发广播）的计算步 | 233 / 450（52%） | 235 / 450（52%） |
| 其后 A 机满 8192 token 的一步：exec p50 / 均值 | 2.38 / 2.72 s | 2.38 / 2.81 s |
| 对照（前一步全是中间块）：exec p50 / 均值 | 1.92 / 1.96 s | 1.91 / 1.97 s |
| A 机这一步结束减 B 机上一步结束（p50） | 2.10 s（对照 0.55 s） | 2.12 s（对照 0.55 s） |

即半数步之后 A 机实际上串行在 B 机之后，每个满步多约 0.8 s；A 机"计算 980 s"里有约 100–190 s
是在等广播。producer 上请求在第一个 token 后即交接，这个 token 不会被 A 机用于下一步，广播多半
可以省掉（条件须在两级上一致，例如由调度器在 `SchedulerOutput` 中给出"本步无请求继续 decode"）。
这也限制了前瞻的收益：空闲段之前的最后一步几乎总含最后一块，提前就绪的加载仍要等 B 机算完那一步。

### 9.5 L4（AgentX，`runs3m/q9_samestep_1103/l4_look_m3_p64`，2026-11-04 09:49–11:16）

配置同 L3，树 `headrb1_lookahead`，`UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=2`、
`UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=4096`。`failed=0`；冒烟通过；提前安装 `mismatches=0
fallback_flushes=0`；`UKV_FAULT` / 闸门超时 / shutdown 前 Traceback 0；store 加载失败 0。正式窗口
494 个请求中 1 个出错：代理向 D 发起流式请求时 `httpx.ReadError`（`ukv_proxy.py` `generate_stream`），
D 日志里没有这个请求，P 已正常交接并导出——与 e2 那次一样是代理到后端的连接错误，与调度无关。
`scripts3m/analyze.py` 遇到这条无指标的记录会崩，已改为跳过 `None`（原件 `analyze.py.pre_none`）。

| 指标 | L3 | L4（前瞻 2） |
|---|---|---|
| 输出吞吐 / 完成请求 | 206.5 / 485 | 207.6 / 494（1 错） |
| TTFT 均值 / p90 | 53.5 / 93.5 s | **48.7 / 82.2 s** |
| ITL / 按 e2 批分布重加权 | 93.5 / 92.9 ms | 95.8 / 93.0 ms |
| 预算用完后准入的加载（前瞻生效次数） | 0 | 152 |
| 准入同一步就得知 | 169 / 428（39%） | 247 / 439（56%） |
| 同批第 4 个起的读取 / 读线程排队均值 | 1438 / 0.39 s | 831 / 0.17 s |
| 准入 → 得知（慢 worker，均值） | 9.80 s | **8.30 s** |
| 准入 → 首算（每个加载，均值 / p50） | 18.8 / 14.7 s | **15.1 / 11.1 s** |
| 到达 → P 交接（均值 / p90） | 45.4 / 85.9 s | 40.7 / 74.3 s |
| A 机：计算 / 紧挨步间空闲 / 夹空步空闲 | 1015 / 455 / 342 s | 988 / 461 / 296 s |
| 夹空步空闲中"只剩加载" / 分配失败 | 212 / 102 s | **154** / 91 s |
| 普查空闲块 / P 抢占 | 18.7% / 3 | 18.1% / 6 |
| 含最后一块的步 / 其后 A 机满步 exec p50 | 52% / 2.38 s | 53% / 2.55 s |

- "只剩加载"的空闲减少 58 s，与离线回放对 L3 的预测（H = 2、W = 4000 时 63 s）一致。
- 前瞻把准入摊开到更多步，同一检查点交入的读取变少，读线程排队减半，晚查覆盖从 39% 升到 56%，
  准入 → 得知也随之缩短 1.5 s。内存代价不可见（空闲块、分配失败空闲都没有变差）。
- 吞吐没有变化。A 机总空闲 797 → 757 s，但半数步之后 A 机要等 B 机的采样 token 广播（9.4），
  空出来的时间被这种串行和主线程派活吸收；P 仍是闭环里的瓶颈。TTFT 降 9% 与机制方向一致，
  但单次运行之间 TTFT 波动可达约 3 s（e2 49.9、L2 53.1、L3 53.5），只能算方向性证据。

判定：前瞻准入实现正确、按预期工作，可以保留（默认关闭，P 上建议 2 步 / 4096 块）；它缩短了加载
路径和 TTFT，但不提高吞吐。下一步最值得做的是 9.4：在 producer 上省掉不需要的采样 token 广播，
让 A、B 两级恢复重叠。
