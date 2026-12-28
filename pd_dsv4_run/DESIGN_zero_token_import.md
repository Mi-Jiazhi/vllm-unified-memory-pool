# 设计简稿：P1 导入请求跳过末尾单 token 前向（零计算直接交接）

## 1. 宏观原理

在标准的预填/解码（P/D）分离架构中，当接收端通过异步 RDMA 拉取完远端生成的整段 $N$ 个提示词 token 的 KV 缓存后，调度器会将“已计算长度”回退为 $N-1$，强制在本地执行一步单 token 前向计算。这一设计的**唯一前提是接收端本身需要产出首个生成 token**：跨机传输只搬运了 KV 缓存而未搬运第 $N$ 个位置的隐藏态或对数几率（Logits），接收端必须重算第 $N$ 个提示词位置才能完成首次采样。

然而，在“独立预填节点 P2 计算 $\rightarrow$ 借出方预填节点 P1 导入寄存 $\rightarrow$ 解码节点 D 生成”的三段式通路中，**P1 并非最终解码器，而是一个带所有权状态的 KV 中转借出站**：

1. **KV 数据已完整覆盖 $1\dots N$**：P2 已完成全部 $N$ 个提示词位置的前向计算，P1 通过 RDMA 将包含第 $N$ 个位置在内的整段物理块完整拉入本地块池，无需再写一遍第 $N$ 个槽位。
2. **稀疏注意力热页列表已由源端给定**：交接所需的第 $N$ 个位置稀疏热页索引已在 P2 上算出并随请求参数传入 P1（况且单 token 行在稀疏检索器中按解码行处理，原本也不会产出热页候选）。
3. **P1 的采样输出在协议上无消费者**：反向代理收到 P1 的响应后仅提取跨机交接元数据转发给 D，P1 采样出的 token 被直接丢弃；真正的首个生成 token 由 D 在拉取热页后重算第 $N$ 个位置产出。

因此，在 P1 上执行末尾单 token 前向在数据与语义上均属冗余。将其消除后，请求在 P1 上的生命周期简化为纯控制面状态迁移：**“准入分配物理块并发起异步拉取 $\rightarrow$ 步边界收到拉取完成信号当场生成交接元数据并返回”**。这不仅使导入请求在 P1 上实现真正的 **0 token 前向计算**，还能在 P1 并发执行首轮长预填（单步耗时 2~2.5 s）时，直接省去“等待下一步调度进运行队列 + 等待该步前向执行完毕”整整一个调度步的排队延迟与全量中转占块时间。

---

## 2. 代码映射与改动设计

当前 `wt-p2import` 分支之所以多跑了一步单 token 前向，是因为复用了 `Scheduler` 仅在模型前向采样停止后才触发 `_free_request() -> request_finished()` 的既有路径。核对 `Scheduler`、`EngineCore` 与 `NixlConnector` 的内部状态机后，所有下游不变量在拉取完成的那一刻均已就绪，只需在 `vllm/v1/core/sched/scheduler.py` 中接入一条约 30 行的短路完成分支。

### 2.1 状态流转对比

```text
现状（需跨过额外 1 个调度步）：
  step K update_from_output: 收到 finished_recving ──▶ 记入 finished_recving_kv_req_ids
  step K+1 schedule        : _update_waiting_for_remote_kv 将 num_computed_tokens 置为 N-1，进 running 跑 1 token
  step K+1 update_from_output: 拿到采样 token ──▶ stopped ──▶ _free_request() 生成交接参数并返回

改为零计算直接交接（step K 当步闭环）：
  step K update_from_output: 收到 finished_recving 且为成功导入请求
                             ──▶ 保持 num_computed_tokens = N，登记本地前缀缓存
                             ──▶ 从 skipped_waiting 移除，置 FINISHED_LENGTH_CAPPED
                             ──▶ 直接调用 _free_request() 生成交接参数，装入当步 EngineCoreOutputs 返回
```

### 2.2 具体修改点（仅 `vllm/v1/core/sched/scheduler.py`）

#### 修改点 1：在 `_apply_kv_xfer_finished` / `update_from_output` 中短路完成导入请求

在 `Scheduler.update_from_output()`（约第 2817 行调用 `self._update_from_kv_xfer_finished(kv_connector_output)` 处），当遍历 `kv_connector_output.finished_recving` 时，对满足以下条件的请求直接执行完成交接，不再放入 `self.finished_recving_kv_req_ids`：

- `req.status == RequestStatus.WAITING_FOR_REMOTE_KVS`
- `is_unified_kv_import(req.kv_transfer_params)` 为真
- `req_id not in self.failed_recving_kv_req_ids`（若拉取失败仍走原有错误处理路径）

短路分支按顺序执行以下 5 个动作：

1. **缓存块登记（不回退 `num_computed_tokens`）**：
   准入时 `req.num_computed_tokens` 已被设为 `N`（`request.num_tokens`）。直接复用 `_update_waiting_for_remote_kv` 中的成功分支登记缓存（若启用了 `"promote_keys"` 则记入 `_pending_promotions`，否则调用 `self.kv_cache_manager.cache_blocks(req, req.num_computed_tokens)`），**跳过 `req.num_computed_tokens = req.num_tokens - 1`**，确保后续 `pull_scheduler.request_finished` 读到的 `remote_num_tokens = request.num_computed_tokens` 恰好等于完整的 `N`。
2. **移出等待队列**：
   导入请求在准入拉取时被放入了 `self.skipped_waiting`（见第 1281 行），此处调用 `self.skipped_waiting.remove_request(req)`（或按队列接口移除）并从 `self._inflight_prefills` 中丢弃。
3. **补齐终止状态与占位输出 token**：
   调用 `req.append_output_token_ids(0)` 塞入一个占位 token，并将 `req.status = RequestStatus.FINISHED_LENGTH_CAPPED`。
   - *原因*：API Server 的 `/v1/chat/completions` 与 `/v1/completions` 对 `max_tokens=1` 的完成响应预期存在 1 个输出 token；`p2i_proxy.py` 只读取响应中的 `kv_transfer_params` 并丢弃文本，占位 token `0` 不会进入下游 D。
4. **触发连接器交接与块延迟释放**：
   直接调用现有的 `kv_transfer_params = self._free_request(req)`。该函数内部会依次完成：
   - `_connector_finished(req)` $\rightarrow$ `remove_skipped_blocks` $\rightarrow$ `NixlConnector.request_finished_all_groups`：利用 `imported_warm_pages` 生成指向 P1 的 `unified_kv_handoff`，将请求记入 `_reqs_need_send`（开启租约保护），并把 peer-fetch 页表排入 `_pending_peer_fetch_installs`；
   - 返回 `connector_delay_free_blocks = True`，保持 P1 池中的物理块不释放，等待 D 读取冷热页。
5. **写入当步 `EngineCoreOutput`**：
   向 `outputs[req.client_index]` 追加一条 `EngineCoreOutput(request_id=req_id, new_token_ids=[0], finish_reason=req.get_finished_reason(), kv_transfer_params=kv_transfer_params, events=req.take_events(), trace_headers=req.trace_headers)`。

#### 修改点 2：清理不再需要的单 token 步兼容代码

短路后，正常的导入请求永远不会带着 `num_computed_tokens = N - 1` 回到 `schedule()`，此前为单 token 步添加的辅助逻辑可一并简化：

- 删除 `Scheduler._num_imports_ready_to_compute()` 以及 `schedule()` 开头为导入请求预留 1-token 计算预算的 `import_reserve` 逻辑（保留 `prefetch_only` 下对新到达导入请求放行 `lookahead_tokens` 的逻辑，使拉取准入仍不受长预填阻塞）。
- `_runs_final_producer_chunk` 中 `not is_unified_kv_import(params)` 可保留作防御性断言（导入请求不再进入 `running`）。

---

## 3. 下游与 Worker 侧不变量核对（无需额外改动的原因）

跳过模型前向一步最容易引入隐式时序问题，逐一核对现有实现如下：

1. **P1 Worker 的 peer-fetch 页表必须在交接参数到达 D 之前生效**：
   在 `EngineCore.step_with_batch_queue`（`vllm/v1/engine/core.py:761-764`）中，`self.scheduler.update_from_output(...)` 返回后的**下一行**就是 `self._flush_pending_peer_fetch_installs()`，它会立即通过同步 `collective_rpc("apply_peer_fetch_installs_now", ...)` 将 `_free_request` 刚刚排队的页表刷入全部 P1 Worker，随后才把 `engine_core_outputs` 返回给 API Server。因此 D 拿到 `prefill_request_id` 时，P1 Worker 上的页表必然已经就位。
2. **P1 Worker 的 `_reqs_to_process` 与 `_reqs_to_send` 生命周期一致**：
   - 在导入请求**准入分配块**的那一步，`pull_scheduler.update_state_after_alloc`（`pull_scheduler.py:193-196`）已经因为 `params.get("do_remote_decode")` 为真执行了 `self._reqs_in_batch.add(req_id)`，并在当步 `build_connector_meta` 中随 `meta.reqs_in_batch` 下发给所有 P1 Worker，使 Worker 将 `req_id` 加入了 `self._reqs_to_process`（`pull_worker.py:565-566`）。
   - 因此，哪怕 D 极快读完热页并发回通知时尚未经历下一次 `build_connector_meta`（`req_id` 还在 `_reqs_need_send` 尚未拷入 Worker 的 `_reqs_to_send`），`pull_worker.py:1239` 的检查 `req_id not in self._reqs_to_send and req_id not in self._reqs_to_process` 依然认识该请求，不会误报过期。
3. **P1 完全空闲时的引擎保活与完成回收**：
   `_free_request` 将块设为 `delay_free_blocks=True` 后，请求仍留在 `self.scheduler.requests` 字典中，`scheduler.has_finished_requests()` 为真，进而 `scheduler.has_requests()`（`scheduler.py:3289-3300`）保持为真。即便此时 P1 上没有任何其他新请求，`EngineCore` 仍会继续驱动空步（`total_num_scheduled_tokens == 0`），把 `_reqs_need_send` 与 `unified_kv_lease_exempt` 刷给 Worker，并持续轮询 D 发回的 `UKV_WARM_DONE` 与终止释放通知，直到块真正归还池子。
4. **Mooncake Store 连接器兼容性**：
   导入请求在准入时由 NIXL 接手，Mooncake 未为其创建 `RequestTracker`，`MooncakeStoreScheduler.request_finished`（`mooncake/store/scheduler.py:907-912`）见到 `tracker is None` 直接返回 `(False, None)`，不会干扰释放计数。

---

## 4. 验证要点

1. **单元测试（`tests/v1/unified_kv/test_import_handoff.py`）**：
   - 验证导入请求在 `schedule()` 准入后进入 `WAITING_FOR_REMOTE_KVS`；
   - 下一步 `update_from_output` 传入 `finished_recving={imported.request_id}` 时，**当步即返回包含 `kv_transfer_params`（内含 `unified_kv_handoff` 且 `remote_num_tokens == PROMPT`）的 `EngineCoreOutput`**，且全程 `imported.request_id` 从未出现在任何一步 `SchedulerOutput.num_scheduled_tokens` 中（验证 0 token 前向计算）；
   - 验证在随后传入 `finished_sending={imported.request_id}` 后，P1 块池空闲块数完整恢复至初始值。
2. **真机回归（2P1D）**：
   - 先跑 `smoke_p2i.py` 的 4 组探针（`9,216 / 65,536 / 131,072 / 65,537`），确认 `same_as_ref` 全部为真、P1 与 P2 最终 KV 占用归零；
   - 再跑一轮 AgentX `p64` 对比导入请求的 `loaded -> done` 延迟（预期从原来的 1.5~3.6 s 直接降到毫秒级）。
