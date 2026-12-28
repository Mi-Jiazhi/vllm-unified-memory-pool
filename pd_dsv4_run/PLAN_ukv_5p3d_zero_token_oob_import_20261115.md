# PLAN：`5P3D` 源端预置换 + 零计算交接 + OOB 跨步直通导入方案（`P2-Import v2`，2026-11-15）

- **目标代码树**：`/dockerdata/wt-ukv-hg`（分支 `ukv-p-host-gap`，对应集群树 `hg14`）及工作区同步备份 `/dockerdata/vllm-unified-memory-pool`
- **前序基线**：
  - `hg13 + B3`：[`pd_dsv4_run/RESULTS_ukv_c4a_export_before_swap_20261114.md`](RESULTS_ukv_c4a_export_before_swap_20261114.md)（`ukvhg13_c4a_b3_5p3d_p320`）
  - 原型参考：`/dockerdata/wt-p2import`（`PLAN_p2_import_handoff.md`、`REPORT_p2_import_handoff.html`、`DESIGN_zero_token_import.md`）
- **验证集群**：太极 64 卡 H20-3e（8 台 × 8 卡，头节点 `28.12.27.89`）

---

## 1. 背景与要彻底解决的三大核心瓶颈

在 `ukvhg13_c4a_b3_5p3d_p320` 中，虽然 C4A 导出先于置换 + Worker NIXL `/dev/shm` 屏障已将 `P0..P2` 借出占比压回 `35.1%`、稳态吞吐推至 `3,382 tok/s`，但遥测揭示了制约 `5P3D` 进一步逼近 3D 物理极限的**两跳拓扑漏斗**：
1. **`P3/P4` 半闲置（GPU 利用率仅 `44%–56%`），而共置咽喉 `P0..P2` 算力 98% 顶死、门口积压 `~120` 条请求**：旧 Store 两跳模式下，`P3/P4` 算完写 Store 后，100% 请求仍须进 `P0..P2` 拉回全量前缀并重算末尾未对齐块的全上下文 `97K` Attention + Indexer。
2. **原型 `wt-p2import` 虽改为 RDMA 直拉，但存在三处高并发致命短板**：
   - **未做导入请求的 C4A 置换**（且跨机整帧读未去重 bundle 块，导致每个 C4A 块重复 RDMA 读取 $15\times$，浪费 85%+ 跨机带宽，同时使 `P0..P2` 丧失 40% 整块回收能力）；
   - **冗余的末尾 `1-token` 前向步**（占用 `P0..P2` 调度批次并多等 1 个步边界）；
   - **同步步边界对齐放大（`1.5 s` 拉取变 `8.6–12.2 s` 滞留）**：当 `P0..P2` 正在执行耗时 `2.0–2.5 s` 的直连 chunked prefill 步时，导入请求的“准入下发”与“完成收割”被迫卡在 `EngineCore` 的 `future.result()` 步边界上干等。

本计划一次性落地以下三大核心改造：
1. **把 C4A 置换与 Store 保存彻底卸给 `P3/P4`（源端预置换 + 单次去重整帧 RDMA + `P0..P2` 纯 CPU 同态块表复刻）**；
2. **合入 `0-token` 零计算直接交接设计（`P0..P2` 对导入请求 0 GPU 前向、0 GPU 置换、0 Store 导出）**；
3. **打通 OOB 跨步直拉与步中即时吐出流水线（消除第 ①、② 步的步末等待）**。

---

## 2. 四大工作包详细设计（WP0 – WP4）

### WP0：基础导入协议与连接器健壮性修复移植
1. **新增 `vllm/v1/unified_kv/import_handoff.py`**：
   - 定义 `UKV_IMPORT_PARAM = "ukv_import"`、`UKV_IMPORT_HANDOFF_PARAM = "ukv_import_handoff"`、`UKV_IMPORT_C4A_BUNDLE_FRAMES_PARAM = "ukv_import_c4a_bundle_frames"`、`UKV_IMPORT_C4A_FIRST_PRIVATE_PAGE_PARAM = "ukv_import_c4a_first_private_page"`。
   - 实现 `is_unified_kv_import()` 与 `imported_warm_pages()`，在准入时严格校验层名、逻辑页数、存储页大小与页号范围，不匹配则单请求 fail-closed（`_reject_invalid_unified_kv_import`）。
2. **合入 3 处连接器修复**：
   - `mooncake/store/scheduler.py`：被其他连接器接管的请求（`not load_spec.can_load`）在未调度分支跳过创建空 `ReqMeta`，防止误报 `finished_sending` 提前释放冷页；`_lookup_tokens` 对 `do_remote_decode` 预留末尾 token 保证稀疏 Indexer 产出 top-$k$。
   - `nixl/peer_fetch_negotiation.py` & `nixl/base_worker.py`：新增 `PeerFetchNegotiator.serves_consumer(engine_id)`，在 1 小时 `_evict_stale_engines` TTL 扫描时保护活跃下游 D 引擎不被误清理。

### WP1：源端 `P3/P4` 预置换 + 去重整帧 RDMA + `P0..P2` 同态块表映射
1. **源端 `P3/P4` 开启独立生产者 C4A 置换**：
   - `UnifiedKVConfig` 新增 `standalone_c4a_permute`（`UNIFIED_KV_STANDALONE_C4A_PERMUTE=1`），允许 `CONSERVE_POOL=0` 的独立生产者开启 `UNIFIED_KV_PRODUCER_C4A_PERMUTE=1` 与 `UNIFIED_KV_C4A_PERMUTE_KEYS=evict`。
   - 时序安全保证：在 `P3/P4` 末 chunk 步尾，`MooncakeStoreConnector.get_finished`（配合 `UNIFIED_KV_STORE_SYNC_FINAL_PUT=1`）先将重排前的同构复合键块完整写入 Mooncake Store；紧接着 `NixlBaseConnectorWorker._finish_unified_kv_worker_meta` 在同一步内执行 inline `swap_packed_slots` 并 `done.synchronize()`。
   - 源端在 `_settle_unified_kv_c4a_permutation` 修改 `req_to_blocks` 前记录重排前同构 bundle 物理块序列 `c4a_bundle_frames = [R_0, ..., R_{K-1}]` 与 `first_private_page`，随 `NixlPullConnectorScheduler.request_finished` 写入 `output_params` 返回给代理。
2. **`P0..P2` 去重整帧 RDMA 读取（消除 $15\times$ 重复传输）**：
   - `P0..P2` 准入导入请求时跳过本地 APC，分配全量同构物理块（其中 C4A bundle 分配得到 `[L_0, ..., L_{K-1}]`）。
   - 若请求携带 `ukv_import_c4a_bundle_frames = [R_0, ..., R_{K-1}]`，`NixlPullConnectorScheduler` 将 C4A 代表组的源端帧设为 `[R_0, ..., R_{K-1}]`；在 `pull_worker._read_blocks`（`num_regions == 1` 打包全帧路径）中按 `(local_frame, remote_frame)` 对跨组块对做保序去重，使每个物理帧 `(L_p, R_p)` **仅跨机 RDMA 读取 1 次**（单条 97K 请求跨机流量从 `~7.6 GB` 降至 `~1.0 GB`）。
3. **`P0..P2` 纯 CPU 同态块表复刻（0 GPU 置换）**：
   - 当 `P0..P2` 拉取完成时，其本地帧 `L_p` 已精确承载 `P3/P4` 重排后的字节镜像。
   - `P0..P2` 调度器直接用 `(imported_warm_pages, first_private_page)` 生成确定性一致的 `C4APermutePlan`，调用 `kv_cache_manager.permute_unified_kv_pages(req, plan, key_mode="evict", defer_keys=False)` 原地交换 `P0..P2` 的 CPU `req_to_blocks` 引用（耗时 `< 100 µs`，**不向 Worker 下发任何 GPU swap**，`c4a_swap_pending=False`）。
   - 下游 `D0..D2` 拉完热页发回 `WARM_DONE` 时，`P0..P2` 尾部的纯热 bundle 帧在全部 15 层同时归零，**自动回收 40% 整块**！

### WP2：`0-token` 零计算直接交接（消除第 ③ 步前向）
1. 在 `vllm/v1/core/sched/scheduler.py` 新增 `Scheduler._complete_zero_token_import(self, req: Request) -> EngineCoreOutput`：
   - 保持 `req.num_computed_tokens == req.num_tokens == N`（不回退 $N-1$，不登记 `P0..P2` 本地前缀缓存键）；
   - 执行 `self.skipped_waiting.remove_requests([req])` 与 `self._inflight_prefills.discard(req)`；
   - 填充占位输出 `req.append_output_token_ids(0)`，置 `req.status = RequestStatus.FINISHED_LENGTH_CAPPED`；
   - 调用 `kv_transfer_params = self._free_request(req)`（内部对导入请求跳过 Store 导出、执行 WP1 的纯 CPU C4A 块表复刻、生成指向 `P0..P2` 的 `unified_kv_handoff` 并排队 `peer_fetch` 页表，保持 `delay_free_blocks=True`）；
   - 构造并返回带 `kv_transfer_params` 的 `EngineCoreOutput`。
2. 在 `schedule()` 等待队列循环中，当 `prefetch_only and lookahead_tokens <= 0` 时对 `is_unified_kv_import` 请求豁免 `break`，使其不受 `8192` 计算预算与前瞻额度阻塞。

### WP3：OOB 跨步直拉 + 步中完成直通吐出（消除第 ①、② 步的步末等待）
1. **带外指令与状态扩展（`vllm/v1/unified_kv/ctrl_channel.py`）**：
   - 新增 EngineCore $\rightarrow$ Worker 广播命令：`CMD_NIXL_IMPORT_READS = "nixl_import_reads"` 与 `CMD_PEER_FETCH_INSTALLS = "peer_fetch_installs"`。
2. **消除启动等待（OOB 准入下发 + Worker Slack 驱动）**：
   - `Scheduler.admit_oob_waiting_imports()`：允许在常规 `schedule()` 或 `EngineCore` 等待 GPU 步完成期间，对新到达等待队列的 `ukv_import` 请求立即分配物理块，生成 NIXL `ReqMeta` 并通过 `_ukv_cmd.publish(CMD_NIXL_IMPORT_READS, ...)` 广播给全体 Worker。
   - Worker 侧严守 UCX 单调用线程安全：`CommandSubscriber` 收到 `CMD_NIXL_IMPORT_READS` 后仅推入线程安全队列 `_oob_import_recv_queue`（同时收到 `CMD_PEER_FETCH_INSTALLS` 时直接调用线程安全的 `negotiator.apply_page_table_updates`）；
   - Worker 主线程通过 `register_host_slack_task`（涵盖 PP 通信空隙及模型层间空隙钩子，节流间隔 `>= 2 ms`）弹出 `_oob_import_recv_queue` 发起异步 RDMA `READ`（若首次握手未完成则走后台握手队列），同时轮询 `_pop_done_transfers` 检查导入句柄状态！
3. **消除第 ② 步的步末等待（OOB `LOAD_DONE` + `EngineCore` 等待循环切穿）**：
   - Worker 一旦在空隙轮询或步间检出导入请求句柄完成，立即调用 `ctrl_channel.send_load_done(req_id, rank, world)` 推送至 `EngineCore`；
   - 改造 `EngineCore.step` 与 `EngineCore.step_with_batch_queue` 中等待 `future.result()` 的阻塞点：当启用 OOB 导入直通时，以 `5 ms` 步长轮询 `future.done()`，期间：
     1. 非阻塞拉取 `input_queue` 新请求并调用 `admit_oob_waiting_imports()` 即刻启动 RDMA；
     2. 调用 `scheduler.drain_oob_completed_imports()` 收割凑齐 8 个 rank `LOAD_DONE` 的导入请求，触发 WP2 `_complete_zero_token_import`；
     3. 若有完成项，通过 `CMD_PEER_FETCH_INSTALLS`（加微秒级同机 Worker 确认栅栏确保页表 100% 先于客户端可见）刷入 `peer_fetch` 页表，并当场 `self.output_queue.put_nowait(...)` 将交接响应推回 API Server！

### WP4：`5P3D` 三腿直通代理与集群编排升级
1. 更新 `start_3m.sh` / `pair_up_2p.sh` 支持 `ukv-2p-import-src` 模式（`g4` 双实例 `PP2×TP4` 开启 `NixlConnector(producer)` + `MooncakeStoreConnector` + 8 张 `mlx5_bond` RDMA + `UNIFIED_KV_STANDALONE_C4A_PERMUTE=1`；`P0..P2` 开启 8 张 `mlx5_bond` RDMA + OOB 通道）。
2. 更新 `ukv_pair_proxy_rs.py`：支持 `--helper-mode import`，在目标 Pair P 存在在途预填充负载且 `P3/P4` 在途租约未达上限时，执行 `P3/P4 (Prefill + Store Put + C4A Permute)` $\rightarrow$ `P0..P2 (0-token OOB RDMA Import)` $\rightarrow$ `D0..D2 (Decode)` 三腿直通。

---

## 3. 执行与验收里程碑

1. **M1（本地单测与静态检查）**：完成 WP0–WP3 编码，新增 `tests/v1/unified_kv/test_zero_token_p2_import.py` 覆盖源端预置换去重映射、0-token 完成、OOB 步中直通吐出与 3 项连接器修复；通过 `pytest` 与 `ruff`。
2. **M2（集群 `2P1D` 逐字正确性与长步重叠延迟门禁）**：在 `g1 + g4` 上验证 `9K / 64K / 128K / 65,537` 温度 0 输出与直连 `100%` 逐字一致；验证 `P0` 正在跑 `2.5 s` 长步时并发导入请求的 `P0` 段驻留耗时压降至 `< 1.5 s`；验证 `WARM_DONE` 后 `P0` 释放 40% C4A 整块且排水后全部节点 KV 归 `0`。
3. **M3（64 卡 `5P3D P320` 正式压测）**：运行 `ukvhg14_p2imp_v2_5p3d_p320`（`1800s + 600s`），对比 `ukvhg13_c4a_b3_5p3d_p320` 与 `4P4D UKV`，输出完整指标报告。
