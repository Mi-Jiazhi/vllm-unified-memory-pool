# GLM-5.1-FP8 `P = PP2 × (DP4 + EP4)` 跨 DP 同步流水队列（`batch_queue_size = 2`）实施计划

- **创建日期**：2026-11-21
- **前置基线与报告**：
  - [`REPORT_glm51_ukv_dp4ep4_e2e_and_4p4d_20261121.md`](REPORT_glm51_ukv_dp4ep4_e2e_and_4p4d_20261121.md)（首轮 64 卡 `4P4D P128` 完成 `2,468` 请求、`0` 错误/`0` 抢占，P KV 水位从 `94.1%` 降至 `52.5%`、ITL 压至 `27.17 ms`，但受 `batch_queue_size = 1` 的 50% PP 气泡拖累，单 P 在线冷预填充仅 `2,617 tok/s`，4D 稳态并发被饿在 `29.7` 条、输出 `1,257.8 tok/s`）
  - [`REPORT_glm51_fixedbs_7arms_and_dp4_gate_20261121.md`](REPORT_glm51_fixedbs_7arms_and_dp4_gate_20261121.md)（门禁 2 裸 P `PP2×(DP4+EP4)` 在全流水下冷预填充可达 `9,465 tok/s/P`；`1P1D` 4D 等效解码潜能达 `3,084 tok/s`）
- **开发工作区与部署树**：
  - Git Worktree：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`，当前 `HEAD: 5f010bd842`；**严禁改动 `/dockerdata/wt-ukv-glm51` 与 `trees/kc1_glm_p16_p10_hk0118`**）
  - 集群部署树：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4{,_ext}`
  - Python 环境：`/dockerdata/ukv3m/venv_hk0118/bin/python`（`humming-kernels 0.1.18`）
- **配置对称性原则**：坚持 **P 与 D 双端对称启用 `MTP k=2`**（不引入“P 关 MTP / D 开 MTP”的异构失真配置）。

---

## 1. 问题本质与四大失步根因剖析

在 `P = PP2 × (DP4 + EP4)` 拓扑中，每个 DP 副本独立运行一个 `DPEngineCoreProc`（分别管理 PP0 与 PP1 两个 worker 进程），而 4 个 DP 副本在 PP0 阶段共享 `_DP_PP0` / `_EP_PP0` 通信组、在 PP1 阶段共享 `_DP_PP1` / `_EP_PP1` 通信组。

上游 vLLM V1 的 `step_with_batch_queue()` 与 `DPEngineCoreProc.run_busy_loop()` 存在 **4 个结构性失步源**，导致此前开启 `batch_queue_size > 1` 时在 Warmup 尾部必然触发跨 DP 集合通信死锁（我们在 `5f010bd842` 中临时将 `DP>1 && PP>1` 的 `batch_queue_size` 强降为 `1` 才换取了 0 死锁，但也付出了 50% PP0/PP1 串行气泡的代价）：

1. **真批非阻塞入队 vs 空闲 DP 阻塞 `execute_dummy_batch()` 的队列深度漂移**
   - `core.py:727-744`：有请求的 DP 在 `len(batch_queue) < batch_queue_size` 时执行非阻塞 `_dispatch_next_batch()` 后立刻返回 `(None, True)`（不等待 PP1 完成）；
   - `core.py:2215-2224`：无请求的 DP 在 `step_with_batch_queue()` 返回 `(None, False)` 后调用 `self.execute_dummy_batch()`——而 `MultiprocExecutor.execute_dummy_batch()`（`multiproc_executor.py:338`）是**同步阻塞**（`non_block=False`）的，必须等 PP0+PP1 全部跑完才返回，且不占用 `batch_queue` 槽位。结果真 DP 与空 DP 的在途微批序号立刻错位。
2. **`step_with_batch_queue()` 队列满且 `schedule_ahead=0` 时误报 `model_executed=False`**
   - `core.py:719-824`：当 `len(batch_queue) == batch_queue_size` 且 `VLLM_ENGINE_SCHEDULE_AHEAD=0` 时，函数只执行 `batch_queue.pop()` 回收最老批次而不新派发，最终返回 `model_executed = False`；外层 `DPEngineCoreProc.run_busy_loop()` 误以为本轮没跑前向，又插队调用一次阻塞的 `execute_dummy_batch()`，瞬间破坏锁步。
3. **`total_num_scheduled_tokens == 0`（MooncakeStore 异步加载 / 交接排空期）跳过 DP/EP 集合通信**
   - 当某 DP 副本上的所有请求都处于 `WAITING_FOR_REMOTE_KVS`（正从 MooncakeStore RDMA 加载前缀）或已完成等待清理时，`scheduler.has_requests()` 为 `True`，但 `scheduler.schedule()` 返回 `total_num_scheduled_tokens == 0`；
   - `gpu_model_runner.py:5865-5895` 在非 `external_launcher` 模式下仅调用 `kv_connector_no_forward()`（**不调用 `_dummy_run`**），而 `_dispatch_next_batch()`（`core.py:849-867`）却仍把一个 `model_executed = False` 的 future 塞入 `batch_queue`，造成 `batch_queue` 长度多算了 1 个未参与 DP/EP 通信的伪槽位。
4. **波次结束（`sync_dp_state`）时 `batch_queue` 残留未排空的在途微批**
   - `core.py:2227-2250` 每 32 步调用 `ParallelConfig.sync_dp_state()` 协商是否结束当前波次；若仅检查 `self.scheduler.has_unfinished_requests()`，当各 DP 队列里还挂着 `Q - 1` 个在途微批时直接停波次，将留下未回收的 `FutureWrapper`（`futures_queue`）与未完成的 GPU 核，下一波次立刻串台死锁。

---

## 2. 跨 DP 严格锁步流水队列设计（核心协议与不变式）

### 2.1 数学不变式（Lockstep Microbatch Stream Invariant）

记固定流水深度 \(Q = \text{batch\_queue\_size} = \text{pp\_size}\)（在 GLM-5.1 `PP2` 下默认 \(Q = 2\)；协议同时天然兼容 \(Q = \text{pp\_size} + \text{extra}\)，推荐先验证 \(Q = 2\)，再消融 \(Q = 3\)）。

在同一个 Active Wave 中，所有 DP 副本 \(r \in \{0, \dots, D-1\}\) 必须严格满足三条不变式：

1. **同频步进不变式**：第 \(t\) 轮循环（\(t = 0, 1, 2, \dots\)），**每一个 DP 副本**都向 `batch_queue` **精确非阻塞入队 1 个逻辑微批槽位** \(m_t\)。
2. **集体通信等价不变式**：任意逻辑微批槽位 \(m_t\)（无论该 DP 处于“真实计算 / 空调度连接器轮询 / 纯空闲”三态中的哪一种），都在其 Worker 上按完全一致的顺序执行相同次数的跨 DP/EP 集合通信：
   - **PP0 阶段**：`1× coordinate_batch_across_dp(_DP_PP0)` + `PP0 全部 MoE 层 (_EP_PP0)`；
   - **PP1 阶段**：`1× coordinate_batch_across_dp(_DP_PP1)` + `PP1 全部 MoE 层 (_EP_PP1)` +（开启 MTP 时）`num_spec_tokens × drafter (_DP_PP1, _EP_PP1)`。
3. **同深排空不变式**：
   - 在波次预填充期（\(t < Q - 1\)，即 `Q=2` 时的 \(t=0\)）：所有 DP 副本只入队不 `pop()`，全员 `len(batch_queue)` 同步由 `0 → 1`；
   - 在稳态期（\(t \ge Q - 1\)）：所有 DP 副本先入队 \(m_t\)（`len: Q-1 → Q`），再 `pop()` 回收 \(m_{t-(Q-1)}\)（`len: Q → Q-1`）；
   - 在波次退出检查点（`step_counter % 32 == 0`）：`local_active` 必须同时涵盖本地调度器工作与队列中尚未回收的真实微批；仅当全部 DP 达成 `has_unfinished == False`（此时所有 DP 队列中剩余的 \(Q-1\) 个槽位必全为纯 Dummy 槽位）时，**全员在退出波次前同步排空并等待剩余的 \(Q-1\) 个 Dummy Future 完成**，确保停波次瞬间全员 `len(batch_queue) == 0` 且 `futures_queue` 为空。

### 2.2 PP0 / PP1 全双工重叠时空图（\(Q = 2\)，DP0 真计算、DP1 纯空闲或正在 Load）

```text
时间轴 ──►   [t0: Fill m0]           [t1: Fill m1 + Pop m0]        [t2: Fill m2 + Pop m1]
────────────────────────────────────────────────────────────────────────────────────────────
EngineCore:
  DP0        enqueue(real m0)        enqueue(real m1) -> wait(m0)  enqueue(real m2) -> wait(m1)
  DP1        enqueue(dummy m0)       enqueue(dummy m1)-> wait(m0)  enqueue(real m2) -> wait(m1)
  len(q)     0 -> 1 (不阻塞)          1 -> 2 -> 1                   1 -> 2 -> 1

Workers (全双工重叠，0 气泡):
  PP0 (DP0..3):  [=== m0 (_DP0/_EP0) ===][=== m1 (_DP0/_EP0) ===][=== m2 (_DP0/_EP0) ===]
                                \  isend(m0)          \  isend(m1)          \  isend(m2)
                                 ▼                     ▼                     ▼
  PP1 (DP0..3):                  [=== m0 (_DP1/_EP1+MTP) ===][=== m1 (_DP1/_EP1+MTP) ===]
```

### 2.3 单微批入队的三种互斥分派态

| 槽位类型 | 触发条件 | 入队调用（全部 `non_block=True`） | `batch_queue` 存入元组 | Worker 侧行为（PP0 & PP1） |
| :--- | :--- | :--- | :--- | :--- |
| **态 A：真实前向批** | `scheduler.has_requests()` 且 `sched_out.total_num_scheduled_tokens > 0` | `exec_fut = execute_model(sched_out, non_block=True)`<br>`sample_fut = sample_tokens(grammar, non_block=True)` | `(sample_fut, sched_out, exec_fut)` | 正常前向 + `isend/irecv` + `sample_tokens` + MTP drafter；`kv_output_aggregator` 汇总 PP0+PP1 |
| **态 B：空调度连接器批** | `scheduler.has_requests()` 且 `sched_out.total_num_scheduled_tokens == 0` | `exec_fut = execute_model(sched_out, non_block=True)`（不发 `sample_tokens`） | `(exec_fut, sched_out, exec_fut)` | Worker 侧 `with maybe_get_kv_connector_output(sched_out, defer_finalize=False): self._dummy_run(...)` —— **启动/轮询 MooncakeStore 异步 Load 与 `_dummy_run` 重叠执行**，并参与全部 DP/EP/MTP 集合通信！ |
| **态 C：纯空闲 Dummy 批** | `not scheduler.has_requests()` | `dummy_fut = execute_dummy_batch(non_block=True)` | `(dummy_fut, None, dummy_fut)` | Worker 侧执行 `_dummy_run(...)` 参与全部 DP/EP/MTP 集合通信；PP1（`output_rank`）回复 `dummy_fut` |

> **态 B 的额外红利**：旧逻辑中当 DP 正在等 MooncakeStore RDMA 加载前缀时，先走一次 `kv_connector_no_forward` 再补一次阻塞 `execute_dummy_batch`，不仅增加一次 RPC 往返，还串行阻塞；合并到态 B 后，**MooncakeStore 的 `start_load_kv` 异步加载与 `_dummy_run` 在 GPU 上并行重叠**，并在退出 `with` 块时立刻通过 `get_finished` 上报本步完成的加载块，下一微批即可直接进入计算！

---

## 3. 逐文件精确改造清单（`/dockerdata/wt-ukv-glm51-dp4`）

### 3.1 `vllm/v1/executor/abstract.py` 与 `vllm/v1/executor/multiproc_executor.py`
- **锚点**：
  - `vllm/v1/executor/abstract.py:249`
  - `vllm/v1/executor/multiproc_executor.py:338`
- **改动**：为 `execute_dummy_batch` 增加 `non_block: bool = False` 参数（向后兼容原签名）：
  ```python
  # multiproc_executor.py
  def execute_dummy_batch(self, non_block: bool = False) -> Future[None] | None:
      return self.collective_rpc(
          "execute_dummy_batch",
          unique_reply_rank=self.output_rank,
          non_block=non_block,
          timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
      )
  ```
- **检查点**：
  - `MultiprocExecutor.collective_rpc` 在 `non_block=True` 且 `unique_reply_rank=self.output_rank` 时，会向 `self.futures_queue` 入队一个只等待 `response_mqs[output_rank]`（即 PP1）的 `FutureWrapper`，与态 A/态 B 共享同一 FIFO `futures_queue`，调用 `dummy_fut.result()` 时严格按序消费、绝不越过后续微批。
  - `abstract.py` 中同步更新基类 `execute_dummy_batch(self, non_block: bool = False)`（以及若 `uniproc_executor.py` / `ray_executor.py` 有覆写则同步兼容）。

### 3.2 `vllm/v1/worker/gpu_model_runner.py`
- **锚点 1（态 B：空调度步合并连接器轮询与 `_dummy_run`）**：`gpu_model_runner.py:5865-5895`
  - 当前逻辑只在 `distributed_executor_backend == "external_launcher"` 时调用 `self._dummy_run(1)`，对 `mp` 后端直接走 `kv_connector_no_forward` 跳过 `_dummy_run`。
  - **改动**：当 `not num_scheduled_tokens` 且 `self.parallel_config.data_parallel_size > 1 and self.parallel_config.pipeline_parallel_size > 1`（或统一由环境变量/配置启用 `dp_pp_sync_batch_queue`）时：
    1. 若 `has_kv_transfer_group()`：
       ```python
       with (
           set_forward_context(None, self.vllm_config),
           self.maybe_get_kv_connector_output(
               scheduler_output, defer_finalize=False
           ) as kv_connector_output,
       ):
           self._dummy_run(
               self.uniform_decode_query_len,
               uniform_decode=True,
           )
       output = ModelRunnerOutput.with_kv_conn_output_only(
           self.poll_late_kv_recv(kv_connector_output, wait_s=0.0)
       )
       ```
       注意：`wait_s=0.0`（绝不在空步内 `sleep`，避免拖慢跨 DP 节拍），且保留紧随其后的 `take_connector_fault()` 故障检查！
       *(需核查 `maybe_get_kv_connector_output` 在 `set_forward_context(None, ...)` 与 `_dummy_run` 内部嵌套 `set_forward_context(...)` 时的上下文栈行为：`set_forward_context` 是可重入的上下文管理器，仍需在单测中确认进入 `_dummy_run` 时不会覆盖或提前清空 `connector._connector_metadata`，或在 `with self.maybe_get_kv_connector_output(...)` 外部不额外套 `set_forward_context(None)`，因为 `start_load_kv` 在 `_get_kv_connector_output` 入口只读取 `kv_connector_metadata`，`_dummy_run` 自带自己的 `set_forward_context`！若 `get_finished` 依赖 `forward_context`，只需在 `_dummy_run` 结束后恢复即可。)*
    2. 若 `not has_kv_transfer_group()`：调用 `self._dummy_run(self.uniform_decode_query_len, uniform_decode=True)` 后返回 `EMPTY_MODEL_RUNNER_OUTPUT`。
- **锚点 2（极长序列 `not input_fits_in_drafter` 防护）**：`gpu_model_runner.py:6480-6495`
  - 当 `self.has_drafter`、`not input_fits_in_drafter` 且 `self.parallel_config.data_parallel_size > 1` 时，补充调用 `self.drafter.dummy_run(self.uniform_decode_query_len)`（使用与 `_dummy_run` 一致的 `use_cudagraphs`），防止某 DP 副本恰好遇到逼近 `202,752` 上限的请求跳过 MTP 集合通信而与其余 DP 死锁。

### 3.3 `vllm/v1/engine/core.py`
- **锚点 1（恢复 `batch_queue_size` 并显式标记同步队列模式）**：`core.py:240-260`
  - 移除此前临时强制 `self.batch_queue_size = 1` 的硬编码，新增可控开关（默认开启，支持环境变量 `VLLM_DP_PP_SYNC_BATCH_QUEUE=1/0` 一键回退至 `batch_queue_size=1` 做严格 A/B 对比！）：
    ```python
    self._dp_pp_sync_queue = (
        vllm_config.parallel_config.data_parallel_size > 1
        and vllm_config.parallel_config.pipeline_parallel_size > 1
        and os.environ.get("VLLM_DP_PP_SYNC_BATCH_QUEUE", "1") == "1"
    )
    if (
        vllm_config.parallel_config.data_parallel_size > 1
        and vllm_config.parallel_config.pipeline_parallel_size > 1
        and not self._dp_pp_sync_queue
    ):
        self.batch_queue_size = 1
    else:
        self.batch_queue_size = vllm_config.max_concurrent_batches
    ```
  - 当 `self._dp_pp_sync_queue` 且 `self.batch_queue_size > 1` 时：
    - 将 `self.step_fn` 绑定至专用方法 `self.step_with_dp_pp_sync_batch_queue`（**完全不干扰单 DP 的既有 `step_with_batch_queue` 路径**，零回归风险！）。
- **锚点 2（实现 `step_with_dp_pp_sync_batch_queue`）**：`core.py`（紧邻 `step_with_batch_queue`）
  - 严格执行单一清晰的“1 入队 +（满则）1 出队”状态机：
    ```python
    def step_with_dp_pp_sync_batch_queue(
        self,
    ) -> tuple[dict[int, EngineCoreOutputs] | None, bool]:
        batch_queue = self.batch_queue
        assert batch_queue is not None
        assert len(batch_queue) < self.batch_queue_size

        # Phase A: ALWAYS dispatch exactly ONE non-blocking microbatch
        # (State A: real forward, State B: empty-sched connector + dummy, State C: pure dummy)
        if self.scheduler.has_requests():
            # NOTE: never trigger should_drain_before_schedule() skip here;
            # every DP rank must advance batch_queue in 1-to-1 lockstep.
            _, deferred_sched, exec_fut = self._dispatch_next_batch()
            assert deferred_sched is None, (
                "DP+PP synchronized batch queue does not yet support "
                "deferred structured-output sampling"
            )
            self.scheduler.run_post_dispatch_work()
        else:
            dummy_fut = self.model_executor.execute_dummy_batch(non_block=True)
            batch_queue.appendleft((dummy_fut, None, dummy_fut))

        # Phase B: During wave ramp-up (first Q-1 steps), fill pipeline without popping.
        if len(batch_queue) < self.batch_queue_size:
            return None, True

        # Phase C: Steady state — pop oldest microbatch and retire it.
        future, scheduler_output, exec_model_fut = batch_queue.pop()
        if scheduler_output is None:
            # Pure dummy slot (State C)
            future.result()
            self._process_aborts_queue()
            return None, True

        with (
            self.log_error_detail(scheduler_output),
            self.log_iteration_details(scheduler_output),
        ):
            model_output = future.result()
            if model_output is None:
                exec_model_fut.result()
                raise RuntimeError("unexpected error")

        self._process_aborts_queue()
        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output
        )
        self._flush_pending_peer_fetch_installs()
        return engine_core_outputs, True
    ```
  - **注意返回值 `model_executed = True`**：因为每个微批槽位（态 A/B/C）都确实执行了 1 次完整的跨 DP/EP 前向，所以 `step_with_dp_pp_sync_batch_queue` 始终返回 `executed = True`，外层 `DPEngineCoreProc.run_busy_loop()` **永远不会再重复插队调用阻塞的 `execute_dummy_batch()`**！
- **锚点 3（`DPEngineCoreProc.run_busy_loop` 波次起停与排空）**：`core.py:2195-2255`
  - 当 `self._dp_pp_sync_queue and self.batch_queue is not None` 时：
    1. 在调用 `_process_engine_step()` 前，先检查是否全部处于空闲态：
       ```python
       if not self.engines_running and not self.scheduler.has_requests() and not self.batch_queue:
           continue
       ```
       （当有本地新请求到达、或收到 `START_DP_WAVE` 使 `self.engines_running = True` 时，全体 DP 同步进入波次。）
    2. 调用 `_process_engine_step()`（内部执行 `step_with_dp_pp_sync_batch_queue`）。
    3. 计算本 DP 是否仍有未完成工作（**必须把 `batch_queue` 中残留的非 Dummy 槽位计入**）：
       ```python
       has_inflight_real = any(
           sched is not None for _, sched, _ in self.batch_queue
       )
       local_unfinished_reqs = (
           self.scheduler.has_requests() or has_inflight_real
       )
       ```
    4. 调用 `self.engines_running = self._has_global_unfinished_reqs(local_unfinished_reqs)`。
    5. **波次退出前同步排空残余 Dummy 槽位**：
       ```python
       if not self.engines_running and self.batch_queue:
           while self.batch_queue:
               fut, sched, _ = self.batch_queue.pop()
               assert sched is None, "wave ended with real batch still in queue"
               fut.result()
       ```
    6. **注意 `self.scheduler.has_requests()` 与 `self.engines_running` 的启动对齐**：如果 DP0 在空闲时收到本地请求（`has_requests() = True`），`add_request()` 会向 coordinator 发 `start_wave`（或唤醒其余 DP），确保所有 DP 在同一 `wave` 进入循环；在 `step_counter == 0` 的首轮，DP0 立刻设 `self.engines_running = True`。
- **锚点 4（检查 `_flush_pending_peer_fetch_installs` 的异步性）**：`core.py:650-677`
  - 确认在运行配置中 `UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1` 且 `UNIFIED_KV_CTRL_CHANNEL=1`（`ukv_cmd` 已启用），因此 99.9% 的请求不会触发同步 `apply_peer_fetch_installs_now`；即便极少数兜底分支触发了 `apply_peer_fetch_installs_now`，因为微批 `k+1` 已被全部 4 个 DP 入队，它只会短暂排空 `k+1` 而不会死锁。建议在日志中打一行 `logger.warning_once` 监控该兜底分支是否被高频触发；若频繁触发，再将其改为经 `ukv_cmd` 异步下发。

### 3.4 `vllm/v1/engine/core.py`（检查 `has_work()` 与 shutdown 排空）
- 检查 `EngineCoreProc.has_work()`（`core.py:1507`）：已包含 `self.engines_running or self.scheduler.has_requests() or bool(self.batch_queue)`，天然兼容。
- 检查 `DPEngineCoreProc` 收到 `pause`（`_pause_complete`）或 `shutdown` 时，若 `batch_queue` 非空，按同样的 `sync_dp_state` 停波后排空逻辑退出，不留悬挂 Future。

### 3.5 启动脚本与调优参数（`/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py`）
- 保持 P 端 `VLLM_PP_EXTRA_INFLIGHT_BATCHES=0`（即 `batch_queue_size = pp_size = 2`）、`VLLM_ENGINE_SCHEDULE_AHEAD=0`、`UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0`；
- 显式导出 `VLLM_DP_PP_SYNC_BATCH_QUEUE=1` 与 `VLLM_PP_MAX_PENDING_SENDS=2`（允许 `isend(m_k)` 在 `PP1` 尚未 post `irecv(m_k)` 时也不阻塞 `PP0` 进入 `m_{k+1}`）；
- 同步排查 P 端分块尺寸：`--max-num-batched-tokens` 在 `4096`（单 P 容 `2.68M`）与 `6144` / `8192`（单 P 容 `~2.0M`）之间做一次快速对比，选择“不触发 P 容量排队 + 最高单 P 预填充算力”的最佳甜点。

---

## 4. 三级验证与验收门禁（新 Session 执行顺序）

### Step 1：轻量级单元测试与代码静态检查（开发机 `28.12.128.166`，约 5 分钟）
1. 在 `/dockerdata/wt-ukv-glm51-dp4/tests/v1/engine/test_dp_pp_sync_batch_queue.py` 编写纯 Python mock executor 单元测试（无需 GPU，秒级跑完），严格覆盖 6 个场景：
   - 4 个 DP 副本从空闲启动波次，DP0 有 5 批真请求、DP1 有 2 批空调度连接器请求（`total_num_scheduled_tokens=0`）、DP2/DP3 纯空闲；
   - 断言**每一步** 4 个 DP 副本向 mock worker 投递的 `(PP0_step_idx, PP1_step_idx)` 严格 1-to-1 相等；
   - 断言稳态下 `len(batch_queue)` 在全员上均为 `Q - 1 = 1` 且 `PP0` 与 `PP1` 处于并发重叠态；
   - 断言波次在 `step_counter = 32` 结束时，全部 4 个 DP 正确排空剩余 `Q - 1` 个 Dummy Future，`len(batch_queue) == 0` 且 `futures_queue` 清空；
   - 连续跑 3 个独立 Wave（空闲 → 突发 → 排空 → 空闲 → 突发），验证无状态泄漏；
   - 校验 `VLLM_DP_PP_SYNC_BATCH_QUEUE=0` 回退至 `batch_queue_size=1` 的兼容性。
2. 运行单测：
   ```bash
   /dockerdata/ukv3m/venv_hk0118/bin/python -m pytest \
     /dockerdata/wt-ukv-glm51-dp4/tests/v1/engine/test_dp_pp_sync_batch_queue.py -v
   ```

### Step 2：16 卡 `h4`（`28.12.129.189 + 28.12.24.101`）双门禁实机验收（约 15 分钟）
将改动文件同步至 `trees/kc1_glm_p16_dp4` 并分发到 Cluster 2 8 节点后，先在 `h4` 跑 16 卡验证：
1. **门禁 A（不均匀负载 + 多波次死锁压测 + 预填充提速实测）**：
   - 启动 `P = PP2×(DP4+EP4)`（`MTP k=2`, `42,36`, `c4k` 与 `c8k` 各测一组）+ `D = PP2×TP4`（`MTP k=2`, `r=0.20`）；
   - **非对称负载测试**：仅向 `dp0` 发 4 条 `64K` 并发请求（`dp1..3` 纯空闲）、然后全停止等 15 秒触发 Wave 结束、再向 `dp0+dp2` 发混合长度（`4K/32K/96K`）请求触发态 A/B/C 频繁切换、再 4 DP 满载并发 `4 × (4 × 64K)`；
   - **量化验收判据**：
     - 0 死锁、0 挂起、跨 4 DP 短问答与 `10K` 召回 `100% PASS`；
     - 单 P 满载冷预填充吞吐相对 `batch_queue_size=1`（`2,617 tok/s/P`）提升 **`≥ +65% ~ +90%`**（达到 **`4,500–6,000+ tok/s/P`**，含 MTP 开销）；
     - 通过 `torch.profiler` 或 `PP0`/`PP1` 时间戳确认 `PP0` 与 `PP1` 实际重叠运行（气泡 `< 15%`）。

### Step 3：Cluster 2 64 卡 `4P4D` AgentX 正式压测（`P128` 主线 + 可选 `P192` 冲高，约 50 分钟/轮）
1. 严格对齐 `BASELINE_NIXL_SPEC_glm51_20261120.md` 与 `ukv_4p4d_glm51_dp4ep4_r20_mtp_42_36_c4k_p128_20261121` 口径：
   - `duration=1800s`, `grace=600s`, `seed=42`, `max-context-length=200000`, `--burst-phase-starts`；
   - P：`PP2×(DP4+EP4)`, `MTP k=2`, `42,36`, `u=0.94`, `VLLM_DP_PP_SYNC_BATCH_QUEUE=1`, `VLLM_PP_MAX_PENDING_SENDS=2`, 8-NIC MooncakeStore `4×450GB` (`lease_ttl=60000`)；
   - D：`PP2×TP4`, `MTP k=2`, `42,36`, `u=0.90`, `--watermark 0.05`, `r=0.20`, `VLLM_NIXL_ENABLE_PROG_THREAD=0`, `num_threads=0`。
2. **终极验收目标（与前轮及 HiSparse `A8p2` 正面对比）**：
   - **Warmup 阶段**：144 条冷预填充耗时从 `1,210 s` 压缩至 **`< 600–700 s`**（单 P 冷预填充实算翻倍）；
   - **稳态 `[900, 1800)s` 窗口**：
     - P 端平均 KV 水位保持 **`< 65%`**，`0` 错误、`0` 抢占；
     - TTFT p50 从 `48.78 s` 显著压降至 **`< 20–25 s`**；
     - 4D 稳态并发从 `29.7` 抬升至 **`55–75+` 条**（`14–19 条/D`）；
     - **4D 稳态输出吞吐从 `1,257.8 tok/s` 冲破 `2,100–2,500+ tok/s`**（正面净超同核 HiSparse `A8p2` 的 `1,986.5 tok/s`），且 ITL 保持在 **`< 32 ms`**（优于 HiSparse `36.64 ms`）。
   - 若 `P128` 跑完后 P/D KV 与 ITL 仍有明显裕度（如 `D_kv < 65%`, `ITL < 30 ms`），立即追加一轮 **`P192`** 压测探索 64 卡吞吐天花板。
3. 产出最终对比报告：`pd_dsv4_run/REPORT_glm51_ukv_dp4ep4_sync_bq2_4p4d_20261121.md`。

---

## 5. 新 Session 必守安全红线与潜在风险预案

1. **隔离红线**：仅修改 `/dockerdata/wt-ukv-glm51-dp4` 并部署至 `trees/kc1_glm_p16_dp4`；严禁触碰 `/dockerdata/wt-ukv-glm51` 与 `trees/kc1_glm_p16_p10_hk0118`；Python 统一使用 `/dockerdata/ukv3m/venv_hk0118/bin/python`；清理进程用 `/tmp/killvllm.sh`，远程启动用 `(setsid nohup ... > LOG 2>&1 < /dev/null &)`。
2. **风险 1（`maybe_get_kv_connector_output` 与 `_dummy_run` 的 `forward_context` 嵌套冲突）**：
   - 若态 B 下 `start_load_kv` 或 `get_finished` 对外层 `set_forward_context` 有副作用，改为显式两步：先在 `set_forward_context(None)` 中调用 `connector.bind_connector_metadata(...)` + `connector.start_load_kv(...)`，随后脱离该上下文执行 `self._dummy_run(...)`，最后在 `set_forward_context(None)` 中调用 `get_finished()` + `clear_connector_metadata()`（等价于把 `kv_connector_no_forward` 拆成前/后两段包住 `_dummy_run`）。
3. **风险 2（某 DP 副本在 `update_from_output` 中因本地 `apply_peer_fetch_installs_now` 阻塞拖慢同步）**：
   - 保持 `UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1` 与 `UNIFIED_KV_CTRL_CHANNEL=1`；如日志发现仍有同步 `apply_peer_fetch_installs_now` 频繁触发，优先将其走 `ukv_cmd` 异步下发。
4. **风险 3（Warmup 尾波次退出时机）**：
   - `sync_dp_state` 每 32 步触发一次，若 144 条 Warmup 结束后剩余纯 Dummy 步最多不超过 31 步（约 `< 0.5 s`），可忽略；但务必确保**所有 DP 的 `self.step_counter` 严格同增同清零**（包括 Fill 阶段 `t = 0` 也正常递增 `step_counter`），防止某 DP 错过 `step_counter % 32 == 0` 栅栏！
