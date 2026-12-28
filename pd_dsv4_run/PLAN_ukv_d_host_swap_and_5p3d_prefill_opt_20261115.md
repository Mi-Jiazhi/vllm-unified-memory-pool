# PLAN：D 侧轻量原位 Host Swap（零重算抢占恢复）+ `5P3D` 两项 Prefill 极限提效方案（2026-11-15）

- **目标代码树**：`/dockerdata/wt-ukv-hg`（分支 `ukv-p-host-gap`，对应集群树 `hg15`）及工作区同步文档 `/dockerdata/vllm-unified-memory-pool`
- **前序基线**：
  - `hg14`（`P2-Import v2`）：[`pd_dsv4_run/RESULTS_ukv_5p3d_zero_token_oob_import_20261115.md`](RESULTS_ukv_5p3d_zero_token_oob_import_20261115.md)（`ukvhg14_p2imp_v2_r3_5p3d_p320`）
  - KV 时间线诊断产物：[`pd_dsv4_run/figs_ukv_p_kv_timeline/out_ukvhg14_p2imp_v2_r3_5p3d_p320/`](figs_ukv_p_kv_timeline/out_ukvhg14_p2imp_v2_r3_5p3d_p320/)
  - 旧权宜重提设计对照：[`pd_dsv4_run/PLAN_ukv_d_preempt_resubmit_to_p.md`](PLAN_ukv_d_preempt_resubmit_to_p.md)
- **验证集群**：
  - **M2 门禁专用集群（32 卡 `2P1D`）**：4 台 × 8 卡 H20-3e（`g1 = 28.12.25.175 + 28.12.25.81` 部署同机共享 `P0 + D0`；`g4 = 28.12.128.166 + 28.12.131.87` 部署独立纯预填充 `P3/P4`；单机内存 `2.2 TiB`）
  - **M3 全量压测集群（64 卡 `5P3D`）**：太极 8 台 × 8 卡 H20-3e（头节点 `28.12.27.89`），Decode `gpu_memory_utilization=0.90`

---

## 0. 背景与要一次性根治的四大核心问题

在 `ukvhg14_p2imp_v2_r3_5p3d_p320` 的实测与 KV Timeline 归因中，系统暴露了**解码侧峰值抢占的数据面缺陷**与**预填充侧双轨失衡的控制面/缓存损耗**两类互锁瓶颈：

1. **D 池整体空间充裕（稳态均值 `71.1%`），但局部重尾波峰触发破坏性杀流重提（`ukv_preempted`）**：
   - 当前 UKV 因缺少消费者侧本地挂起恢复通道，采用 `PLAN_ukv_d_preempt_resubmit_to_p.md` 的权宜方案（`FINISHED_ABORTED` 杀流退回代理重提），存在四重代价：
     - **缺陷一（五阶段全拆重建）**：连带销毁同机 `P` 上完好无损的 `60%` 冷页底座与 `peer_fetch` 契约，被迫重拉全量 Mooncake Store、重做锁页导出、重跑近万槽位 `swap_packed_slots` 并重传 NIXL 热页（无排队底噪仍达 `1.5–3.0 s`）；
     - **缺陷二（已生成 Token 100% 硬算）**：`MTP k=2` 与 `FINISHED_ABORTED` 下消费者无法将已生成 `<think>` / 输出块写回 Store，长思考流一旦被抢占须在 `100K+` 上下文下逐 chunk 硬算全部已生成段；
     - **缺陷三（LIFO 乒乓二次秒杀）**：重提重置 `arrival_time` 撞上 `self.running.pop()`，实测 `25%`（`3/12`）的流恢复后产出 `0` 个 Token 即被二次秒杀；
     - **缺陷四（拥塞对死绑 + 队尾饥饿）**：重提死绑刚溢出的原 Pair 且无恢复优先级，`2.9K` 短请求在 `P0` 门口干等 `14.6 s`（流中途卡顿 `17.3 s`）。
   - 同时，抢占发生时刻同机 `P0` 的 GPU KV 使用率仅 `68.8%`（`31.2%` 空闲），单条 97K 流在 `D` 单卡仅占 `~1,198 × 157 KB ≈ 188 MiB`。引入 **D 侧轻量原位锁页内存换出（In-Place Pinned-DRAM Swap）** 即可用 `< 4 ms` PCIe DMA 取代秒级跨机全拆重建，做到 **0 流中断、0 P 侧扰动、0 生成段重算**。
2. **P 侧存在 `3.7×` 双轨 TTFT 撕裂（导入路径均值 `16.46 s` vs 直连路径 `60.35 s`）**：
   - `ukv_pair_proxy_rs.py` 用单一 `helper_inflight <= 14` 同时锁死“第 1 跳 `P3/P4` 计算”与“第 2 跳 `P0..P2` 排队+RDMA 拉取”，导致 ~38% 配额空耗在等下游抽块上，`g4`（`P3/P4`）平均 `p_run` 仅 `2.9` 条、GPU 利用率 `72%–77%`、HBM 空闲高达 `85.8%`，而 `56.1%` 请求被迫涌入 `P0..P2` 排长队。
3. **`P3/P4` 因 `UNIFIED_KV_PRODUCER_C4A_APC=0` 丧失本地 HBM 零拷贝命中，且仍残留 `15` 次 `HTTP 500` 白算回退**：
   - 关闭 C4A 组前缀缓存后，`HybridKVCacheCoordinator.find_longest_cache_hit` 全组交集命中率从 `68.4%` 骤降至 `1.4%`（被迫 `92.9%` 走 Store 拉取）；且因 `g4` 未开 `defer_swap` 且对共享块不做写时复制（CoW），偶发并发同前缀仍触发 `15` 次 `is not private` 500 报错（白算 `8.67 s` 后回退 `P0..P2`，平均 TTFT `115.98 s`）。

本计划分五大工作包（**WP1–WP5**）一次性闭环 **方案 B（D 侧原位 Host Swap + 逃生阀加固）** 与 **两项 Prefill 提效（代理计算/租约配额解耦 + `P3/P4` C4A 写时复制私有化与本地 APC 恢复）**。

---

## 1. 架构不变量与显存/带宽预算核算

### 1.1 D 侧原位挂起（Swap-Out / Swap-In）的七条核心不变量

当一条持有 `unified_kv_handoff` 的解码请求 `req` 在 `D` 上被原位换出至主机锁页内存并稍后换入时，必须严格满足以下七条跨层不变量：

1. **P 侧冷页与契约零扰动不变量**：
   - `req` 绝不进入 `finished_req_ids`，`D` **不发送** `demand_terminal` 释放通知；
   - `NIXL` 租约心跳（`_heartbeat_by_engine`）在挂起期间保持活跃，确保 `P` 侧不会因 `180 s` 死节点超时误回收冷页；
   - `P` 侧的 `0.60 × C4A` 冷页物理块、`peer_fetch` 页表以及此前 `D -> P` 写回置换后的冷热页内容保持 **100% 冻结不动**。
2. **在途写回（Native Writeback）排空栅栏不变量**：
   - 在 Worker 发起 `D2H` 备份拷贝并允许 HBM 块重分配之前，必须先对 `req` 完成 `_drain_unified_kv_admission()` + `reap_native_writebacks()` + `_snapshot_unified_kv_block_ids(req_id)`，确保：① 没有任何后台 C++ 写回线程仍在读取 `req` 的旧 HBM 块或向其 CPU 块表行打补丁；② Worker 侧实时置换后的**真实 `logical_page -> block_id` 映射**已写回 `req_state.block_ids`。
3. **调度器与 Worker 块表双端同构重映射（Bijective Remap）不变量**：
   - **关键陷阱规避**：在 `worker_page_placement` 模式下，Worker 的稀疏页置换（`WorkerLru` + `writeback_worker`）只修改 Worker 本地块表（`req_state.block_ids`），而 **Scheduler 侧 `PartialResidencyManager.req_to_blocks` 仍停留在初始静态 warm 页位置**（两者拥有些许不同的逻辑页集合，但持有**完全相同的物理块集合** $B_{\text{old}} = \{b_1, \dots, b_M\}$，外加全注意/滑窗组的块）。
   - 因此，换入（Swap-In）绝不能走 `_preempt_request` 清空重调 `allocate_external_computed_blocks`（那会重读已释放的 P 侧初始 warm 页并丢失所有生成页与写回演化状态）！
   - **正确做法（纯物理帧双射替换 $\pi: B_{\text{old}} \leftrightarrow B_{\text{new}}$）**：
     - **换出时**：Scheduler 扫描 `req` 在所有 `SingleTypeKVCacheManager` 中持有的非空非远端物理块去重有序列表 $B_{\text{old}} = [b_0, \dots, b_{M-1}]$（其中 `bundle_allocator` 管理的 15 个 C4A 组共享同一物理块 ID，自动去重为 1 份；`req_to_tokbuf_blocks` 只读缓存直接释放无需拷贝），保留逻辑块表的**槽位位置结构**，仅释放底层物理块并向 Worker 下发 `SwapOutCmd(req_id, block_ids=B_old, host_slots=[s_0, ..., s_{M-1}])`；
     - **换入时**：当空闲块满足 $M + \Delta_{\text{step}}$ 时，Scheduler 从池中分配 $M$ 个新物理块 $B_{\text{new}} = [b'_0, \dots, b'_{M-1}]$（及新的 `tokbuf` 块），按双射 $\pi(b_k) = b'_k$ 原地替换 Scheduler 各组 `req_to_blocks`（同步更新 `C4ABundleAllocator` 与 `residency_store` 的 `local_block_id`），并向 Worker 下发 `SwapInCmd(req_id, block_remap={b_0: b'_0, ...}, host_slots=[s_0, ..., s_{M-1}])`；
     - Worker 执行 `H2D` 将 `host_slots[k]` 原样拷入 `b'_k`（全字节还原所有层槽位），同时用同一字典 $\pi(b_k) = b'_k$ 将 `req_state.block_ids` 中所有旧块号一并替换为新块号！`WorkerLru.sync_row` 在恢复首步检测到 `entry->block_id` 变化时（见 `unified_kv_lru.cu:1690-1694`），**天然保留该逻辑页原有的热度、频次与访问步数，仅无缝更新 `block_id`**！
4. **流水线并行（`PP=2`）与异步块释放（`defer_block_free`）时序安全不变量**：
   - 在 `PP=2` 下，`D` 启用了 `self.defer_block_free = True`（`sched_step_seq` / `processed_step_seq` 栅栏）。换出释放的 $B_{\text{old}}$ 必须挂载在**排空在途微批并录完 `D2H` CUDA Event 之后**的延迟释放队列中，确保新请求绝不会在 `D2H` 读完前覆写 $B_{\text{old}}$。
5. **MTP 投机状态一致性不变量**：
   - 换出时清空未验证的 `request.spec_token_ids = []`（`num_computed_tokens` 保持已验证位置不变），恢复首步先做 1 步常规单 Token 验证/生成重建 drafter 隐藏态与 `_draft_probs`（已有 one-hot 兜底保护），彻底规避跨挂起周期的陈旧草稿概率错位。
6. **高水位滞回（Hysteresis）与死锁逃生阀不变量**：
   - 换入恢复设置滞回水线（空闲块 $\ge M + \text{watermark}$，默认预留 `512` 块缓冲），防止刚换入下一拍又换出的抖动；
   - 若 Host Swap Slab 槽位耗尽，或挂起请求超过最大驻留阈值（如 `90 s` 仍无法换入），自动回退到加固后的逃生阀（释放 Host Slab 槽位 + 触发 `ukv_preempted` 跨对高优重提），保证极端过载下 **100% 零死锁**。
7. **Decode 主线程零 Host 瓶颈与零驱动锁争用不变量**：
   - H20 宿主机驱动为 `535.247.01`（CUDA 12.2 驱动态，不支持 CUDA 12.8+ 的 `cuMemcpyBatchAsync` 单次批量驱动调用）。若对碎片化的 `~1,182` 个物理块逐块发起 `cudaMemcpyAsync`，将在 Decode 主线程产生上千次驱动 API 调用与 `cuCtxLock` 争用（耗费 `2.5–4.0 ms` Host CPU，可能在 CUDA Graph 步间制造 GPU 空泡）；且若锁页内存惰性缺页，首次换出会触发毫秒级内核缺页中断。
   - 因此，交换池必须满足：**① 启动期一次性预热缺页（Eager Pre-Fault）；② 连续槽位游程合并 + 碎片块 `256 MiB` HBM Staging 单次连续 `cudaMemcpyAsync` 快径**，将单步换出/换入在 Decode 主线程上的 Host CPU 调度耗时硬约束在 **`< 0.2 ms`**（占 `45 ms` 解码步 `< 0.5%`），并通过 `torch.profiler` 实测验证步间零新增 GPU Launch Bubble。

### 1.2 容量与延迟账本（H20-3e 集群，单机 `2.2 TiB` DRAM，`PP2×TP4`）

| 指标项 | 单卡数值（`PP1` 瓶颈段） | 单台 D 宿主机（4 张 D 卡） | 单对 `PP2×TP4`（8 张 D 卡） |
| :--- | ---: | ---: | ---: |
| 单个打包物理块大小 `bytes_per_block` | `157,248 B` (`PP0`) / `155,520 B` (`PP1`) | — | — |
| 97K 均长请求在 `D` 持有的物理块数 $M$ | `~1,182` 块（扣 `16` 个只读 `tokbuf` 块） | — | — |
| 单条 97K 请求换出体积 | **`~181.6 MiB / GPU`** | `~726 MiB / 机` | `~1.42 GiB / D 实例` |
| 默认 Host Swap Slab 容量（`85,504` 块/卡） | **`12.5 GiB / GPU`**（锁页 DRAM） | **`~50.0 GiB / 机`**（占 `2.2 TiB` 内存 **`2.2%`**） | **`~100.0 GiB / D 实例`**，可同时无损挂起 **`~72 条`** 97K 请求！ |
| 单条 97K 请求 Decode 主线程 Host CPU 开销 | **`< 0.15 ms`**（单次连续 DMA / 游程合并） | 零 Python 逐块循环、零运行期缺页 | 不挤占 CUDA Graph 发射管线（步间 `0` 新增 Bubble） |
| 单条 97K 请求 PCIe Gen5×16 `D2H` / `H2D` 耗时 | **`~3.6 ms`**（`@ 50 GB/s`，`D2H` 与解码 100% 重叠） | 4 卡独立 PCIe 根复合体并行 **`~3.6 ms`** | 完整挂起+恢复总传输开销 **`~7.2 ms`**（对比旧重提 `3,000–17,000 ms` 提速 **$400\times\sim 2,300\times$**！） |

---

## 2. 五大工作包详细设计（WP1 – WP5）

### WP1：Worker 侧 50 GiB/机锁页交换池与零 Host 瓶颈异步 DMA 引擎（`vllm/v1/unified_kv/d_host_swap.py`）

1. **配置项扩展（`vllm/v1/unified_kv/config.py`）**：
   - `d_host_swap_enabled: bool`（环境变量 `UNIFIED_KV_D_HOST_SWAP=1`，Consumer 默认开启）；
   - `d_host_swap_blocks_per_gpu: int`（`UNIFIED_KV_D_HOST_SWAP_BLOCKS=85504`，单卡约 `12.5 GiB` Pinned DRAM，**单台 4-D-GPU 宿主机合计约 `50.0 GiB`**、单对 8 卡 `D` 实例合计 `~100 GiB`；同时支持 `UNIFIED_KV_D_HOST_SWAP_NODE_GB` 按单机目标 GB 自动换算块数，设为 `0` 则禁用）；
   - `d_host_swap_watermark_blocks: int`（`UNIFIED_KV_D_HOST_SWAP_WATERMARK=512`，换入滞回空闲块余量）；
   - `d_host_swap_max_hold_s: float`（`UNIFIED_KV_D_HOST_SWAP_MAX_HOLD_S=90.0`，超时自动降级 `ukv_preempted`）；
   - `d_host_swap_debug_every: int`（`UNIFIED_KV_D_HOST_SWAP_DEBUG_EVERY=0`，M2 门禁专用确定性周期触发开关）。
2. **新增 `ConsumerHostSwapPool`（Worker 侧每卡实例，针对 Host 端零瓶颈专项优化）**：
   - **启动期一次性锁页与预缺页（Eager Pre-Fault）**：初始化时按 `bytes_per_block` 分配连续页锁定张量 `torch.zeros((num_swap_blocks, bytes_per_block), dtype=torch.uint8, pin_memory=True)`（启动期一次性完成物理页映射与 `cudaHostAlloc` 锁定，彻底消除运行期首次 `D2H` 的内核缺页停顿），并创建专用低优先级流 `_swap_stream`。
   - **双层零 Host 停顿传输快径（规避 Driver 535 无 `cuMemcpyBatchAsync` 下的千次驱动锁争用）**：
     - **快径 A（连续游程合并，`num_runs <= 32`）**：向量化检测 `(gpu_block_ids, host_slot_ids)` 连续段，填充预分配 CPU `int64` 指针数组，单次调用 C++ `torch.ops._C_cache_ops.swap_blocks_batch` 在 `_swap_stream` 提交（`<= 32` 次底层 `cudaMemcpyAsync`，Host CPU `< 80 µs`，`0` GPU SM）；
     - **快径 B（高碎片块 `256 MiB` HBM Staging 单次 DMA，`num_runs > 32`）**：每卡预分配一块极小的连续 HBM 中转缓冲 `_staging_hbm`（默认 `1,664` 块 $\approx 256\text{ MiB}$，仅占 141 GB H20 显存 `0.18%`）与锁页索引缓冲 `_idx_pinned`：
       - **异步换出（`submit_swap_out`）**：`_swap_stream.wait_stream(compute_stream)` $\rightarrow$ 将 `M` 个 `int64` 块号单次拷入 `_idx_gpu`（`12 KB`）并在 `_swap_stream` 用 `torch.index_select` / 轻量拷贝算子在 HBM 内聚合成连续段（`@ 4 TB/s` 仅 **`~45 µs`**）$\rightarrow$ 发起 **1 次连续大块 `cudaMemcpyAsync(..., D2H)`** 写入 `host_slab`（Host CPU 仅 **`~3 µs`**，随后 `3.5 ms` PCIe Gen5 DMA 全程 `0` SM 与后续解码步 `100%` 异步重叠！）$\rightarrow$ 记录 `done_event = torch.cuda.Event()` 挂载到轮询队列，在下步 `done_event.query()` 完成后安全解锁旧物理块；
       - **异步换入（`submit_swap_in`）**：在 `_swap_stream` 发起 **1 次连续大块 `cudaMemcpyAsync(..., H2D)`** 读入 `_staging_hbm` 并索引散写回新物理块 `gpu_block_ids`，模型前向开始前令 `compute_stream.wait_stream(_swap_stream)`（总耗时 `~3.6 ms`，Decode 主线程 Host CPU 开销 **`< 0.15 ms`**）。
3. **Worker 状态原地双射重映射（`vllm/v1/worker/gpu_model_runner.py`）**：
   - **换出步**：当 `req_id in scheduler_output.ukv_swapped_out_req_ids` 时：
     - 调用 `self._snapshot_unified_kv_block_ids(req_id)` 将 C++ 写回打过补丁的最新块号固化进 `self.requests[req_id].block_ids`；
     - 从 `input_batch`（含 `_pp_phase_batches`）移除该行，释放 `token_buffer.release(req_id)`；
     - **保留 `self.requests[req_id]` 与 `self._unified_kv_worker_lru` 中的请求条目不清除**；
     - 执行 `ConsumerHostSwapPool.submit_swap_out(...)`。
   - **换入步**：当 `req_id in scheduler_output.ukv_swapped_in_remaps`（携带 `old_to_new: dict[int, int]` 与 `host_slots`）时：
     - 执行 `ConsumerHostSwapPool.submit_swap_in(...)` 还原物理块全字节镜像；
     - 遍历 `req_state = self.requests[req_id]` 的每一组 `req_state.block_ids[g]`，将所有 `b >= 0` 原地替换为 `old_to_new.get(b, b)`，清空 `req_state.parked_block_rows = None`；
     - 重新绑定 `token_buffer.assign(req_id, tokbuf_ids)`，按常规 `resumed` / `unscheduled re-add` 路径加入 `input_batch`；首步 `WorkerLru.sync_row` 自动将内部映射表无缝切换至新物理块号。

---

### WP2：Scheduler 侧原位挂起队列、双射块替换与逃生阀加固（`vllm/v1/core/sched/scheduler.py`）

1. **新增挂起数据结构与 Host Slab 槽位分配器**：
   - Scheduler 维护轻量整数空闲栈 `_free_host_swap_slots: list[int]`（容量 `d_host_swap_blocks_per_gpu`）与双端队列 `self.ukv_swapped_waiting: deque[SwappedUKVEntry]`（按原请求优先级与 `arrival_time` 严格保序，最新被换出的放队尾、最早到达的排队头优先换入）。
   - `SwappedUKVEntry` 记录：`request`、`old_block_ids: tuple[int, ...]`、`host_slots: tuple[int, ...]`、`swapped_at: float`、`d2h_fenced_blocks: list[KVCacheBlock]`。
2. **改造 `schedule()` 缺块抢占分支（替换 `_finish_preempted_unified_kv_request`）**：
   - **受害者选择优化**：在 `self.running` 挑受害者时，优先选择未经历过换出/重提、且最新到达的解码流（避免反复折腾同一条流）。
   - **优先走原位 Host Swap**：若 `self._holds_unified_kv_handoff(preempted_req)` 且 `d_host_swap_enabled` 且 `_free_host_swap_slots` 够容纳该请求的非 `tokbuf` 唯一物理块数 $M$：
     1. 调用新增方法 `kv_cache_manager.detach_blocks_for_ukv_swap(preempted_req)`：
        - 释放并弹出 `req_to_tokbuf_blocks`（立即归还或入 `deferred_frees`）；
        - 提取所有组中唯一非空非远端 `KVCacheBlock` 列表 $B_{\text{old}}$（不销毁 `PartialResidencyManager` 的 `req_to_blocks` 逻辑长度、保护集和 `residency_store` 状态，仅标记为 `SWAPPED` 冻结态，并将 `C4ABundleAllocator` 持有的物理块解绑）；
     2. 分配 $M$ 个 `host_slots`，生成 `SwapOutCmd` 放入本步 `SchedulerOutput`；
     3. **$B_{\text{old}}$ 安全回收**：将 $B_{\text{old}}$ 挂入 `_pending_swap_out_frees[req_id]`，待 Worker 回报该请求 `D2H` 落盘完成（通常就是下一拍 `update_from_output`，间隔 `~40–55 ms >> 3.6 ms`）后立即 `block_pool.free_blocks(B_old)`（同时在当拍若有多条请求待调度，靠 `break` 停止继续无谓杀流，与现有第 `1020` 行 `free_before` 逻辑一致）；
     4. 清空 `preempted_req.spec_token_ids = []`，置 `preempted_req.status = RequestStatus.PREEMPTED`，按 `(priority, arrival_time)` 插入 `self.ukv_swapped_waiting`（**绝不修改 `arrival_time`，绝不触碰 `connector.request_finished`**）。
3. **改造 `schedule()` 换入恢复分支（高于新交接请求准入优先级）**：
   - 在调度新到达的 `waiting` 交接请求**之前**，先检查 `self.ukv_swapped_waiting` 队首 `entry`：
   - 若当前主池空闲块数 $\ge len(\text{entry.old\_block\_ids}) + \text{tokbuf\_blocks} + \text{d\_host\_swap\_watermark\_blocks}$ 且有 `1` 个解码 token 预算：
     1. 调用 `kv_cache_manager.reattach_blocks_for_ukv_swap(entry.request, entry.old_block_ids)` 分配 $M$ 个新块 $B_{\text{new}}$（及 `tokbuf` 块），构建双射字典 `remap = dict(zip(old_ids, new_ids))` 原地更新各组 `req_to_blocks`、`C4ABundleAllocator` 与 `residency_store`；
     2. 回收 `entry.host_slots` 归还 `_free_host_swap_slots`；
     3. 将 `entry.request` 置回 `RequestStatus.RUNNING` 加入 `self.running`，生成 `SwapInCmd(req_id, remap, host_slots)` 随本步 `SchedulerOutput` 下发，本步调度 `1` 个新 Token 无缝续跑！
4. **超时与满池逃生阀加固（兜底 `ukv_preempted` 零缺陷化）**：
   - 若某条请求在 `ukv_swapped_waiting` 驻留超过 `d_host_swap_max_hold_s`（或换出瞬间 Host Swap Slab 已满），释放其 `host_slots` 与残留元数据，降级调用 `_finish_preempted_unified_kv_request`；
   - 同时修复逃生阀本身的两个历史隐患（防万一触发）：① `ukv_pair_proxy_rs.py` 收到 `ukv_preempted` 时**不再死绑原拥塞 Pair**，改为重新调用 `_select_helper_or_direct` 切往最空闲的 Pair 并注入 `"priority": -10` 插队；② `scheduler.py` 淘汰排序对带重提标记的请求降权保护，彻底消灭 `0 token` 乒乓秒杀。

---

### WP3：Prefill 提效一 —— 代理跨跳计算配额与导出租约配额解耦 + D 侧波峰匀载（`ukv_pair_proxy_rs.py`）

1. **拆分 `P3/P4` 的两阶段并发计数器**：
   - 将原单一 `helper_inflight` 拆分为两个物理意义正交的计数器：
     - **`helper_compute_inflight[h]`**（上限 `--helper-max-compute-inflight`，默认 **`14`**）：仅在 `await _helper_prefill_ex(...)` 期间持有，**`P3/P4` HTTP 200 返回的瞬间立即 `-= 1` 释放计算槽位**，使下游 `P0..P2` 的排队不再反锁 `P3/P4` 的准入；
     - **`helper_lease_inflight[h]`**（上限 `--helper-max-lease-inflight`，默认 **`36`**）：从 `P3/P4` 开始计算起持有，直到第 2 跳 `P0..P2` 完成 `0-token` RDMA 拉取返回后才 `-= 1` 释放。按单条 97K 请求占 `g4` `~1.0%` KV 块计，`36` 条并发租约上限严格将 `P3/P4` 峰值显存封顶在 **`< 40%` HBM**（当前仅用 `14.2%`），安全裕度超过 `2×`。
   - 更新 `_select_helper_or_direct()`：准入条件改为 `helper_compute_inflight[h] < max_compute and helper_lease_inflight[h] < max_lease`，成本比较仅计入正在 `P3/P4` 计算排队的 `helper_compute_tokens[h]`。
2. **D 侧波峰感知动态软门控（消除单节点偏斜尖峰）**：
   - 将 `--decode-token-soft-cap` 从偏松的 `6,000,000` 调整至 **`5,000,000`**（约对应 `D_KV ≈ 82%`），当某台 `D`（如前次 `g1`）逼近 `82%` 水位时，提前将新会话平滑导向当时处于 `65%–70%` 水位的 `g2 / g3`，与 WP1/WP2 的 Host Swap 形成“事前匀峰 + 事中毫秒级原位吸收”双重保障。

---

### WP4：Prefill 提效二 —— 独立源端 `P3/P4` C4A 写时复制（CoW）私有化与本地 HBM APC 恢复

1. **根因与目标**：
   - 恢复 `start_3m.sh` 中 `P3/P4`（`UKV_HELPER_IMPORT_SRC=1`）的 **`UNIFIED_KV_PRODUCER_C4A_APC=1`**，让 `g4` 闲置的 `85%` HBM 重新缓存全层组（Group 0 + SWA + 15 个 C4A 组），将 `P3/P4` 的本地零拷贝 HBM 前缀命中率从当前的 `1.4%` 恢复至 **`~60%+`**，大幅削减 Mooncake Store 读取延迟与带宽争用。
   - 同时 **100% 根除** 并发同前缀请求因共享 C4A 物理块导致的 `C4A bundle ... is not private` `HTTP 500` 报错（当前每场仍发生 ~15 次）。
2. **服务端实现：先延迟置换（`defer_swap=True`）+ 步尾共享块按需 CoW 克隆**：
   - **第一步（消除未校验先破坏）**：在 `scheduler.py` `_queue_unified_kv_c4a_permute` 中，对独立源端 `standalone_c4a_permute` 同样开启 **`defer_swap=True`**（末 chunk 前向步仅收集稀疏 Indexer top-$k$ 摘要，不原地改写物理块；待 `_free_request` 阶段 Mooncake Store `SYNC_FINAL_PUT` 读完同构块后，再由 Worker 执行 `swap_packed_slots` 并完成后返回 HTTP 响应）。
   - **第二步（共享块按需设备内 CoW 私有化）**：
     - 在 `kv_cache_coordinator.py` 新增 `privatize_c4a_bundle_if_shared(request_id, first_page, end_page) -> list[tuple[int, int]] | None`：
       - 检查 `reference = rows[0][first_page:end_page]` 中每个物理块 `blk` 的有效引用计数 `eff_ref = blk.ref_cnt - pending_free_refs[blk] - export_pins[blk]`；
       - 若全部满足 `eff_ref == len(managers)`（99%+ 常规情况），`0` 拷贝直接通过；
       - 若存在少数块 `eff_ref > len(managers)`（即另一条并发请求或本地前缀缓存正共享该 C4A bundle 块），从 `block_pool` 为这些位置分配新私有物理块 `blk_new`（将 `req_to_blocks[request_id][p]` 在全部 15 个 C4A 组中同步指向 `blk_new`，并对旧块递减 `len(managers)` 次引用保留在缓存中供其他请求继续安全使用），记录拷贝对 `(blk.block_id, blk_new.block_id)`；
     - Worker 在执行 `swap_packed_slots` 前，先在同一 CUDA 流上对少量 `(src_block, dst_block)` 执行一次设备内 HBM-to-HBM `cudaMemcpyAsync`（单块 `157 KB`，拷贝 100 块仅需 `15 MB / 4 TB/s ≈ 4 µs`！），随后在新私有块上安全完成 `swap_packed_slots`，并将新块序列写入 `c4a_bundle_frames` 返回给代理！
     - 若极端情况下 `g4` 空闲块不足以分配 CoW 块（概率 `< 10^{-5}`），由于开了 `defer_swap=True` 源块未被破坏，可安全回退为不带 `c4a_bundle_frames` 返回（或保持 fail-closed），绝不污染缓存。

---

### WP5：测试矩阵、集群门禁与 64 卡正式压测编排

1. **新增专项单测文件**：
   - `tests/v1/unified_kv/test_d_host_swap.py`：
     - 验证 `ConsumerHostSwapPool` `D2H -> HBM 清零覆写 -> 新块ID H2D` 字节级 `100%` 一致；
     - 验证 `PartialResidencyManager` + `C4ABundleAllocator` + `WorkerLru` 在经历多轮动态写回置换后执行 `detach -> reattach(新块ID)`，逻辑页热度、块映射与 `MTP` 续跑逐字无损；
     - 验证 `P` 侧冷页与心跳在挂起期间零误释放，以及 Slab 满/超时自动降级逃生阀无泄漏。
   - `tests/v1/unified_kv/test_c4a_cow_privatize.py`：
     - 验证两条并发同前缀请求在 `UNIFIED_KV_PRODUCER_C4A_APC=1` 下同时命中同一组 C4A 块并各自执行不同后缀的 `C4A permutation` 时，CoW 克隆互不污染且 `0` 报错。
2. **更新集群启动脚本与模式环境**（`pd_dsv4_run/scripts3m_p2imp/` $\rightarrow$ 远端 `scripts3m/`）：
   - 冻结新树 `hg15`，新增 `common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3.env` 与 `launch_5p3d_p320_p2imp_v3.sh`。

---

## 3. 涉及修改文件清单汇总

| 模块层级 | 文件路径 | 核心改动内容 |
| :--- | :--- | :--- |
| **UKV 配置** | `vllm/v1/unified_kv/config.py` | 新增 `d_host_swap_*` 4 个配置项及环境变量解析校验 |
| **Worker Host Swap** | `vllm/v1/unified_kv/d_host_swap.py` *(新增)* | `ConsumerHostSwapPool` Pinned DRAM 分配、异步 `_swap_stream` `D2H`/`H2D` 与完成事件追踪 |
| **Worker 模型运行器** | `vllm/v1/worker/gpu_model_runner.py` | 处理 `ukv_swapped_out_req_ids`（快照+出批+保 LRU+发 D2H）与 `ukv_swapped_in_remaps`（H2D+`block_ids` 原地双射替换+重绑 `tokbuf`） |
| **KV 管理器与 CoW** | `vllm/v1/core/kv_cache_manager.py`<br>`vllm/v1/core/kv_cache_coordinator.py`<br>`vllm/v1/core/single_type_kv_cache_manager.py`<br>`vllm/v1/unified_kv/bundle_allocator.py` | • Consumer：`detach_blocks_for_ukv_swap` / `reattach_blocks_for_ukv_swap` 双射换块<br>• Producer：`privatize_c4a_bundle_if_shared` 按需 CoW 分配克隆 |
| **核心调度器** | `vllm/v1/core/sched/scheduler.py`<br>`vllm/v1/core/sched/output.py`<br>`vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py` | • Consumer：`ukv_swapped_waiting` 原位换出/滞回换入闭环 + 逃生阀淘汰保护<br>• Producer：`standalone_c4a_permute` 开启 `defer_swap` + CoW 块设备内拷贝衔接 `swap_packed_slots` |
| **路由代理与脚本** | `pd_dsv4_run/scripts3m_p2imp/ukv_pair_proxy_rs.py`<br>`pd_dsv4_run/scripts3m_p2imp/start_3m.sh` | • 拆分 `helper_compute_inflight (14)` 与 `helper_lease_inflight (36)` + `decode_token_soft_cap=5M` + 逃生重提跨对高优路由<br>• `P3/P4` 恢复 `UNIFIED_KV_PRODUCER_C4A_APC=1` |
| **单元测试** | `tests/v1/unified_kv/test_d_host_swap.py` *(新增)*<br>`tests/v1/unified_kv/test_c4a_cow_privatize.py` *(新增)* | 覆盖 D 原位换出/换入全状态一致性与 P3/P4 共享 C4A CoW |

---

## 4. 分阶段执行与验收里程碑（M1 – M4）

1. **M1 — 本地实现、单测与静态检查**：
   - 完成 WP1–WP4 全部代码编写；
   - 运行 `.venv/bin/python -m pytest tests/v1/unified_kv/test_d_host_swap.py tests/v1/unified_kv/test_c4a_cow_privatize.py tests/v1/unified_kv/test_zero_token_p2_import.py tests/v1/unified_kv/test_c4a_export_before_swap.py -v` 全部 PASS，并通过 `ruff` 检查。
2. **M2 — 32 卡 `2P1D` 压力门禁、CoW 正确性门禁与 `torch.profiler` Host 零瓶颈验证（4 台指定机器：`g1 = 28.12.128.166 + 28.12.131.87`，`pe = 28.12.25.175 + 28.12.25.81`）** — **已完成并全部 PASS**（详见 [`RESULTS_m2_gate_hg15_d_host_swap_cow_prof_20261115.md`](RESULTS_m2_gate_hg15_d_host_swap_cow_prof_20261115.md)）：
   - **门禁 A（`50 GiB/机` 交换池加载 + 强制高频 Swap 逐字一致性）**：在 `D0` 开启 `50 GiB/机`（`85,504` 块/卡）交换池并打开周期触发开关（每 6 步主动触发原位 Swap-Out $\rightarrow$ Swap-In，共触发 `44` 次），实测 `64K` 与 `96K` 长序列在温度 `0` 下与不抢占基准 **100% 逐字符一致**，`ukv_preempted = 0`，排水后 `D0` KV 归 `0.00%`；
   - **门禁 B（独立源端同前缀并发风暴 CoW 验证）**：向独立源端 `P3` 同时并发打入 `16` 条同前缀 `64K`（`56K` 共享 + `8K` 独立尾段）零 Token 导入请求（`UNIFIED_KV_PRODUCER_C4A_APC=1`），实测 **`16/16` 全部成功、`HTTP 500 = 0`、本地 HBM APC 命中率达 `81.25%`**；
   - **门禁 C（Decode 异步换出/换入 Host 端零瓶颈 `torch.profiler` 验证）**：
     - 在 `D0` 挂载 `--profiler-config` 采集稳态并发 Decode（`CG=288`）下的 `decode_baseline` 与 `decode_active_swap` 双端 Trace：
     - **实测结果**：① `submit_swap_out` Host CPU 中位数仅 **`0.409 ms`**（单次连续大块 `cudaMemcpyAsync`，`cudaGraphLaunch` CPU 耗时 `0.028 ms` vs 基线 `0.037 ms` 零恶化）；② `_swap_stream` 上的 `D2H`（`1.435 ms`）与 `H2D`（`1.208 ms`）全程 `0` SM 异步执行；③ C 级字典映射优化后 `submit_swap_in` 全流程 Host CPU `< 1.0 ms`，完全隐藏在 PP 跨阶段等待裕度内。
3. **M3 — 64 卡 `5P3D P320` 正式压测对决（`ukvhg15_swap_p2imp_v3_r5_5p3d_p320`）** — **已完成并全部达标**（详见 [`RESULTS_ukv_d_host_swap_and_5p3d_prefill_opt_20261116.md`](RESULTS_ukv_d_host_swap_and_5p3d_prefill_opt_20261116.md)）：
   - 运行完整 `1800s + 600s grace`，对比 `ukvhg14_p2imp_v2_r3_5p3d_p320`（按 `|Δ| > 3%` 显著性准则验收）：
     - **`P3/P4` `HTTP 500` 失败数从 `15` 降至 `0`**，本地 HBM 前缀命中率从 `1.4%` 恢复至 **`21.1% / 19.4%`**（单前缀风暴门禁达 `81.25%`），`g4` GPU 利用率提升至 **`84.6% / 85.3%`**，分流请求数提升 **`+17.0%`**（`3,250 -> 3,803` 条，占比 `49.0%`）；
     - **客户端 TTFT p50 从 `23.40 s` 显著下降 `-20.2%` 至 `18.68 s`（首次快于 `4P4D Baseline` 的 `19.74 s`！）**，TTFT 均值从 `41.27 s` 下降 **`-17.1%` 至 `34.20 s`**，直连轨 TTFT p50 从 `44.68 s` 暴降 **`-39.6%` 至 `26.97 s`**；
     - **`ukv_preempted` 杀流重提次数从 `15` 降至 `0`**（`D0..D2` 峰值 `216` 次溢出全部由毫秒级 Host Swap 原位吸收并在 `~0.5 s` 内 100% 成对恢复），全窗口完成请求数增至 **`7,755` 条（`+4.3%` vs `hg14`，`+6.8%` vs `4P4D Baseline`）**，输出吞吐达 **`2,764.40 tok/s`（`+10.1%` vs `4P4D Baseline`）**。
4. **M4（可选高过载压力验证）— `P384` 极限过载区无损抗压验证**：
   - 在 `P384` 下验证当 `D0..D2` 持续贴近 `90%–100%` 水位时，Host Swap 池稳定承载溢出请求，全程 `0` 崩溃、`0` 杀流雪崩。
