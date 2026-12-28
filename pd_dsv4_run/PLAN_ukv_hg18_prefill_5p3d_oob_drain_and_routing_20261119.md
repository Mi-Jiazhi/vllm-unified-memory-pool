# Plan：UKV `hg18` Prefill 侧优化 —— 消除 `5P3D` 共置 P 同步流水线排空（`2.1 s` 气泡）与离线快验方案（2026-11-19）

> **目标与定位**：本计划专攻 **`5P3D` 拓扑下 3 台共置 P 节点实测计算吞吐比 `4P4D` 暴跌 `−39% ~ −45%`（`6,787 -> 3,700–4,100 tok/s/台`）** 的代码级根因。遵循“**离线确定性微基准快验优先、达标后再合入 64 卡全量压测**”的迭代原则，充分利用当前闲置的 128 卡（8 对 16 节点）并行推进开发与验证。
>
> **姊妹计划（Decode 侧独立并行轨道）**：[`pd_dsv4_run/PLAN_ukv_hg18_decode_host_spike_and_itl_20261119.md`](PLAN_ukv_hg18_decode_host_spike_and_itl_20261119.md)  
> **代码基线**：`/dockerdata/wt-ukv-hg` 分支 `ukv-hg16-decode-opt` commit `e40a524f4a`（`hg17`）

---

## 1. 宏观问题本质与既有实证根因

### 1.1 通用系统原理
在多级流水线并行（Pipeline Parallelism）叠加超前调度队列（Batch Queue Depth = \(\text{PP} + 1\)）的架构中，控制面必须严禁向单线程 FIFO 执行的计算工作队列插入同步阻塞的控制面 RPC。一旦步末收割逻辑误向计算 FIFO 队列尾端塞入同步 RPC，控制面主循环会被钉死直至队列中全部在途计算批依次排干归零（Full Pipeline Drain），由此制造长达数秒的流水线真空气泡，并连带拖慢后续异步块重排与显存回收。

### 1.2 本仓库代码级定位（已由 `[900, 1800)s` 全量日志 100% 证实）
1. **绝对主因（占比 `~75%–85%`）：`core.py:777` 步末刷盘漏走 OOB 通道**
   - 在 `5P3D` 模式下，独立辅助节点 `g4 (P3/P4)` 算完后发给共置 `g1..g3` 的零词元导入请求（`ukv_import`）没有预填充计算 chunk，因此无法走 `UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1` 提前捎带页表行；
   - 凡是未在 `_wait_model_future_with_oob_imports()` 期间收割、而落到 `update_from_output()`（`scheduler.py:3573` `_complete_ready_zero_token_imports`）才完结的 `ukv_import`，都会把页表行写入 `_pending_peer_fetch_installs`；
   - 紧随其后的 `_flush_pending_peer_fetch_installs()`（`vllm/v1/engine/core.py:770-780`）**未复用第 `692–700` 行的 OOB ZMQ 通道 `CMD_PEER_FETCH_INSTALLS`**，而是直接调用了同步阻塞的 `self.collective_rpc("apply_peer_fetch_installs_now", ...)`；
   - 该调用排在 `rpc_broadcast_mq` 中 3 个在途前向批之后，强行排空整条 PP2 流水线：
     - **实测因果铁证**（`g1/g2/g3` 全周期数千条请求）：同一步**无**零词元导入完结时，`export_queued -> swap_done` 中位数仅 **`316–380 ms`**；同一步**有**零词元导入完结时，中位数暴涨 **`6×` 至 `2,017–2,177 ms`**（`p90 = 2.81–2.95 s`）；
     - 900 秒稳态窗内，共置 `g1/g2/g3` 各自触发 `92–139` 次 `>=2s` 卡死，累计冻结 **`235–354 s`**（占全部墙钟时间的 **`26%–39%`**），而无零词元导入的 `4P4D g1..g4` 与 `5P3D g4 (P3/P4)` 的 `>=3s` 卡死几乎为 **`0 s`**。
2. **次要根因（占比 `~10%–15%`）：`OOB` 导入轮询盲窗与路由瞬态断流**
   - 在 `pull_worker.py:481`，`_poll_oob_nixl_imports` 目前挂载在 `host_slack` 上（仅在 PP 阶段等待空隙或 `poll_late_recv` 时被调用）；如果一条 `ukv_import` 的跨机 NIXL READ 在 forward 末尾才完成，它在 `poll_late_recv` 中被上报进 `kv_connector_output.finished_recving`，必然落入步末 `update_from_output()`；
   - 同时，共置 `g2/g3` 在 `5P3D r55` 下有 `13%–19.7%` 的时间处于 `run==0 && cap_w==0`（说明前端 `ukv_pair_proxy_rs.py` 在 `token_aware` + `r55/h14` 下存在把过量短时请求导向辅助节点而令共置节点短时饿空的路由波动）。

---

## 2. 工程改造工作包（WP）

### WP-P1（核心，P0）：统一 `_flush_pending_peer_fetch_installs()` 走 OOB 通道 `CMD_PEER_FETCH_INSTALLS`
- **修改文件**：`vllm/v1/engine/core.py`（`_flush_pending_peer_fetch_installs`，第 752–785 行）
- **具体改动**：
  1. 当 `ukv_cmd = getattr(self.scheduler, "_ukv_cmd", None)` 非空且 `pending = pop_pending()` 非空时，直接复用 `_flush_oob_peer_fetch_installs_mid_step()` 的安全协议：
     - 将 `installs`、`export_holds` 以及 `pop_pending_oob_send_leases()` 得到的 `(send_leases, lease_exempt)` 打包为 `(batch_id, installs, export_holds, send_leases, lease_exempt)`，通过 `ukv_cmd.publish(ctrl_channel.CMD_PEER_FETCH_INSTALLS, ...)` 走独立 ZMQ 侧通道直达 8 个 Worker 的后台 `CommandSubscriber` 线程；
     - 调用 `self.scheduler.wait_for_oob_peer_fetch_install_ack(batch_id, timeout_s=2.0)`（实测 `< 1 ms` 完成 8-rank 页表写入栅栏，**完全不进 `rpc_broadcast_mq`，零流水线排空**）；若极端情况超时才回退 `collective_rpc`；
     - **关键安全不变量**：与 `core.py:675-688` 保持一致，若 `removals` 非空，必须把 `removals` 归还给 `connector_scheduler._pending_peer_fetch_removals`，留待下一步常规 `build_connector_meta` 在 Worker 主线程上安全执行 `host.remove_request`（绝不把 `removals` 放进后台线程）。
  2. 同步补齐 `update_from_output()` 后的顺序：先 OOB 安装页表（`< 1 ms`），紧接着第 805 行 OOB 下发 `CMD_HANDOFF_AND_C4A_SWAPS`，彻底消除 2 秒连带延迟。

### WP-P2（增强，P1）：在 Worker 侧为 OOB `ukv_import` 引入独立微秒级轮询，减少 `poll_late_recv` 逃逸
- **修改文件**：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`
- **具体改动**：
  - 核查 `_oob_import_inflight` 的 NIXL `READ` 是否也应由独立轻线程（或复用 `_NixlWarmPullThread` / `_nixl_lock`）持续在 forward 期间推进并第一时间通过 `ctrl_channel.send_load_done()` 回报给 `EngineCore`；
  - 好处：① 跨机 RDMA 导入（`~350–650 ms`）无需等待每次 `host_slack` 回调才能推进 `check_xfer_state`，大幅缩短导入尾延迟；② `LOAD_DONE` 绝大多数都在 `_wait_model_future_with_oob_imports()` 内即被收割并当场向代理回传 HTTP 交接响应，彻底解放步末路径。

### WP-P3（联合调优，P1）：`5P3D` `r55/h14` 与 `token_aware` 防饿空配平
- **修改对象**：运行配置 + `scripts3m/ukv_pair_proxy_rs.py`（先在离线探针观察 `run==0 && cap_w==0` 占比，仅在确认仍存在明显断流时再动代理代码）
- **具体策略**：
  - WP-P1 修复后，共置 P 吞吐预期从 `~3.8K` 跃升至 `~6.5K tok/s/台`，共置 P 的 KV 驻留压力也会因 `export_done` 从 `1.49 s` 回落至 `~0.7 s` 而大幅减轻；
  - 需在离线探针上重新标定 `UNIFIED_KV_RESIDENT_PAGE_RATIO`（`0.40` vs `0.50` vs `0.55`）与辅助节点准入上限 `helper-max-compute-inflight`（`10` vs `14`），并验证 `token_aware` 是否存在“优先打满辅助节点导致共置 P 瞬态饿空”的阈值偏差。

---

## 3. 离线优先快速验证方案（5–8 分钟闭环，不跑 40 分钟大压测）

### 3.1 构造确定性 `3P1D`（32 卡 = 2 对）离线 Prefill + OOB Import 探针
- **新增脚本**：`/dockerdata/ukv3m/agentx_repro/scripts3m/probe_prefill_5p3d_oob_96k.py`
- **最小复现拓扑**（仅需 **2 对 = 32 卡**，可在 128 卡闲置集群上同时并行跑 **2 套对照组**，或与 Decode 探针共享集群）：
  - **Pair A（16 卡，如 `m1: 28.12.128.166 + 28.12.131.87`）**：共置 `P0 + D0`（`PP2×TP4`）；
  - **Pair B（16 卡，如 `m4: 28.12.129.189 + 28.12.24.101`）**：独立辅助 `P3 + P4`（`pair_up_2p.sh`，`--helper-mode import`）。
- **确定性压测波形（总发压仅 `120 s`，含启停全程 `~7 min`）**：
  1. 预热一条 `96K` 共享前缀入共享 Mooncake Store；
  2. 以固定高并发（如 `32` 并发短输出 `max_tokens=16`，`prompt = 90K 共享前缀 + 6K 唯一后缀`，即每条必算 `~6K` 新 token + 触发 1 次 `96K` 交接）持续打压 `120 s`，确保 `P0` 与 `P3/P4` 入口持续有排队（`cap_w >= 8`，杜绝路由饿空）；
  3. 同时开启 `VLLM_ENGINE_STEP_TRACE=1 VLLM_ENGINE_STEP_TRACE_WINDOW=50`，自动采集四项硬指标：
     - **指标 1**：`P0` 实测有效计算吞吐 `Avg prompt throughput`（目标：从 `~3,800` 恢复至 **`>= 6,200 tok/s`**，追平 `4P4D` 同口径）；
     - **指标 2**：`P0` `EngineCore` `>=2s` 卡死总秒数（目标：从 `~35%` 降至 **`< 3%`**，`>=3s` 卡死 **`0 次`**）；
     - **指标 3**：同一步含零词元导入时 `export_queued -> swap_done` p50（目标：从 **`~2,100 ms`** 降至 **`<= 400 ms`**）；
     - **指标 4**：`VLLM_ENGINE_STEP_TRACE` 中 `update>flush` 平均与 p90 耗时（目标：从 **`> 1,500 ms`** 降至 **`< 5 ms`**）。

### 3.2 单测门禁（本地 1 分钟）
- `tests/v1/unified_kv/test_zero_token_p2_import.py`（新增用例：验证步末 `update_from_output` 收割 `ukv_import` 后，`_flush_pending_peer_fetch_installs` 走 `CMD_PEER_FETCH_INSTALLS` 且正确保留 `removals`、绝不调用 `collective_rpc("apply_peer_fetch_installs_now")`）；
- `tests/v1/unified_kv/test_c4a_export_before_swap.py`、`tests/v1/unified_kv/test_c4a_cow_privatize.py`。

---

## 4. 128 卡并行实验排期与门禁标准

| 阶段 | 占用资源 | 耗时 | 执行内容 | 通过门禁（Pass Criteria） |
| :---: | :--- | :---: | :--- | :--- |
| **Stage 0** | 本地单机 | `10 min` | 写 WP-P1 代码 + 单测 + `probe_prefill_5p3d_oob_96k.py` | 新增单测 + 既有 `p2_import / c4a` 单测 100% PASS |
| **Stage 1** | 64 卡（2 组 `3P1D` 并行：<br>`m1+m4` 跑 `hg17` 基线，<br>`m2+m3` 跑 `hg18-wp1`） | `~8 min` | 离线 `3P1D` 96K 探针 A/B 对照（同时间并行出结果） | `P0` `prompt_tok/s` 提升 **`>= +40%`**（达到 `>= 6,000`）；`export_q->swap_done` p50 从 `~2.1s` 降至 **`<= 450ms`**；`0` 错误 |
| **Stage 2** | 64 卡（2 组 `3P1D` 并行） | `~8 min` | 验证 WP-P2（OOB 导入轮询加速）与 `r40 vs r55` 在无排空阻塞下的共置 P 水位表现 | 导入耗时下降且 `P0` 吞吐不退化、`0` OOB ACK 超时 |
| **Stage 3** | **与 Decode 计划合流**<br>128 卡（GROUP_M `P320` + GROUP_S `P384` 并行） | `~75 min` | `hg18`（Prefill + Decode 合体）全量 64 卡 `5P3D` `P320 / P384` AgentX 正式验收 | `[900, 1800)s` 稳态输出吞吐突破 **`4,400–4,600+ tok/s`**（相对 `hg17` 显著 `+8% ~ +15%`，相对 `HiSparse` 领先 **`+20% ~ +28%`**），`0` 错 `0` 抢占 |
