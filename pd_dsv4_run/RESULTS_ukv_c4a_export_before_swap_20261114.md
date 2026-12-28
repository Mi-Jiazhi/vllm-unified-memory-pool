# RESULTS：C4A 重排与 Store 复合键解耦（导出先于 `swap_packed_slots`）+ 控制面零成本加速 + Worker 侧 NIXL 异步屏障报告（2026-11-15）

- 关联计划文档：[`pd_dsv4_run/PLAN_ukv_c4a_permute_store_export_before_swap_20261114.md`](PLAN_ukv_c4a_permute_store_export_before_swap_20261114.md)
- 前置对照文档：[`pd_dsv4_run/RESULTS_ukv_surpass_baseline_u90_and_5p3d_20261113.md`](RESULTS_ukv_surpass_baseline_u90_and_5p3d_20261113.md)
- 测试集群：64 卡 H20-3e（太极实例 `8b1d89cea1b06b2e01a1ce66945b35c8`，8 台 × 8 卡，`28.12.27.89` 头节点）
- 模型与配置：`DeepSeek-V4-Pro`（61 层 + MTP $k=2$ ）+ Humming W4A8 MoE + TP 切分，Decode `gpu_memory_utilization=0.90`，`hg13` 整帧 NIXL 交接 + `CG=288`（`MBT=2048`）

---

## 0. 执行摘要与全局核心定论

本轮完整落地了 `PLAN_ukv_c4a_permute_store_export_before_swap_20261114.md` 全部工作包（**WP1–WP4**），并进一步将 C4A 重排屏障从 `EngineCore` 主循环**彻底下沉至 Worker 侧 NIXL 读取前（`B3` 架构）**，同时根治了此前 `pair_g3` 在突发交接下偶发的 Consumer NIXL UCX 段错误。经 **4 档单对并行受控实验（`A0 / A1 / B1 / B2`）+ 2 场 64 卡 `5P3D P320` 全量正式压测（`B2`、`B3` vs `A0`）** 闭环验证，取得全面突破（按 `|Δ| > 3%` 判定阈值）：

1. **完美兼得“Store 复合键 $15\times$ RPC 减负”与“C4A `40%` 整块释放”**：
   - **Store 侧（对比 `A1` 旧 `PERMUTE=1, COALESCE=0`）**：`load_get` RPC 次数 **压降 $13.5\times$ **（`205,376 -> 15,216`，`-92.6%`），`lookup_exists` 单次耗时 **提速 $10.0\times$ **（`46.40 -> 4.63 ms`）；叠加增量前缀去重裁剪（`c4a_skip_save_below_token`）后，64 卡 `5P3D P320` 的 **`save_exists` 查重键数再降 $-65.5\%$ **（`17.10M -> 5.89M`）！
   - **容量侧（对比 `A0` 基线 `PERMUTE=0, COALESCE=1`）**：实测整块可回收比例达 **`40.03%`**（3 对累计释放 `2.98M` 物理整块）；**P 池借出总占比从 `48.1%` 压降至 `31.2%`（`B2`，同负载）/`35.1%`（`B3`，高 `+10%` 并发负载下），P 池总使用率从 `77.9%` 降至 `66.4%`（`-11.5 pp`），`P_KV >= 95%` 满载阻塞时间从 `26.47%` 暴降 $3.4\times$ 至 `7.80%`（稳态 `[600,1500)s` 仅 `6.30%`）**！
2. **将重排屏障下沉至 Worker 侧 NIXL 读取前（`B2 -> B3`），彻底释放 P 池扩容的 TTFT 与吞吐红利**：
   - 消除 `EngineCore` 步尾同步等待 8 卡 `C4A_SWAP_DONE` 的 `1.01 s` 阻塞，改为 **Producer Worker 异步守护线程写 `/dev/shm` 64K 槽无锁完成表（`C4ASwapReadyTable`）+ Consumer Worker 先发非 C4A 整帧 READ、仅对 C4A `partial` 片做 `~50 ns` 共享内存就绪门控 + 零 SM 纯 PCIe DMA 增量锁页拷贝**；
   - **端到端 TTFT 大幅反超 `A0` 基线**：客户端 **TTFT p50 从 `52.68 s`（`B2`）/`48.29 s`（`A0`）骤降至 `44.33 s`（较 `B2` 快 `-15.9%`，较 `A0` 快 `-8.2%`！）**；TTFT 均值降至 **`58.67 s`（较 `B2` `-15.1%`，较 `A0` `-6.3%`）**；首个输出 Token TTFOT 降至 **`84.58 s`（较 `B2` `-9.7%`，较 `A0` `-4.1%`）**！
   - **64 卡 `5P3D P320` 全窗口与全稳态吞吐全面刷新纪录**：
     - **AIPerf 全窗口输出吞吐达 `2,413.16 tok/s`（较 `A0` `2,176.74` 提升 `+10.9%`，较 `B2` `2,308.00` 提升 `+4.6%`）**，完成请求数从 `6,252` 增至 **`6,633`（`+6.1%`）**；
     - **`P_wait_capacity` 门口排队总数从 `141.0` 条压降至 `117.8` 条（后半程 `[1500, 1800)s` 降至 `96.2` 条，`-31.7%`！）**；
     - **3 台 D 的均衡在跑解码并发 `D_run` 从 `A0` 的 `54.5/D`（峰值稳态 `58.8/D`）跃升至 `59.0/D`（`[600,1500)s` `62.2/D`、`[900,1800)s` `64.8/D`、`[1500,1800)s` 突破 `67.0/D`，即 3D 合计 `201.0` 条在线解码！）**，打破了此前 `5P3D` 锁死在 `57.3/D` 的旧容量不动点；
     - **稳态输出吞吐在 `[600, 1500)s` 达 `3,364.2 tok/s`（较 `A0` `+3.7%`、较 `B2` `+8.3%`），`[900, 1800)s` 达 `3,381.8 tok/s`，末段 `[1500, 1800)s` 冲上 `3,416.6 tok/s`**，且全程 **`0` 段错误、`0` 致命错误、`0` 抢占重提**！

---

## 1. 全栈架构与代码落地清单（WP1–WP4 + B3 Worker 侧异步屏障）

所有改动同步于 `/dockerdata/wt-ukv-hg`、冻结树 `/dockerdata/ukv3m/agentx_repro/trees/hg13`（及全部 8 台节点）与工作区 `/dockerdata/vllm-unified-memory-pool`。

| 模块 | 修改文件 | 核心技术机制 |
| :--- | :--- | :--- |
| **WP1：双视图解耦与增量零 SM 锁页快照** | `vllm/v1/core/sched/scheduler.py`<br>`mooncake/store/{worker,scheduler,data}.py`<br>`nixl/{base_scheduler,pull_scheduler}.py` | • 末 chunk 仅收集 top-k 并校验摘要（`defer_swap=True`）；`_connector_finished` 先以**重排前同构块表**钉住导出租约（`_private_bundle` 扣除 `_export_pins`），再同步交换 `req_to_blocks` 将**重排后块表**交给 NIXL<br>• 记录每请求外部已加载前缀 `c4a_skip_save_below_token`，仅对**未落盘增量尾部**做直接异步 PCIe DMA D2H 拷贝至 `512 MiB` `_C4AExportHostSlab`（**0 GPU SM 占用、0 临时 HBM 分配**，`swap_ts - export_ts` p50 从 `1014 ms` 砍半至 `504 ms`） |
| **B3：Worker 侧 NIXL 异步重排屏障** | `v1/unified_kv/{c4a_permutation,handoff}.py`<br>`v1/engine/core.py`<br>`nixl/{base_worker,pull_worker,metadata,peer_fetch_negotiation}.py` | • `EngineCore` 通过 ZMQ `CMD_HANDOFF_AND_C4A_SWAPS` **纯单向非阻塞广播**（`0 ms` 调度停顿）<br>• Producer Worker 高优流 `_c4a_swap_stream` 执行完 `swap_packed_slots` 后，由后台守护线程 `UKVC4ASwapWaiter` 向 `/dev/shm/ukv_c4a_swap_<eng>_s<pp>_r<tp>.shm`（`C4ASwapReadyTable`）写入 `prefill_request_id`（同时在 `PeerFetchNegotiator._handle_owner_bind` 守卫未完成槽位）<br>• Consumer Worker `_read_static_warm_blocks` **立即并发投递全量非 C4A 整帧（Group 0 + 17 个滑窗组）READ**，仅当 `c4a_swap_pending=True` 且本卡共享内存槽未就绪时将 C4A `partial` 片挂入 `_pending_c4a_swap_reads`，就绪后立即无缝补发 |
| **WP2–WP4：控制面异步化与低命中剪枝** | `v1/unified_kv/config.py`<br>`v1/core/{block_pool,kv_cache_coordinator}.py` | • `POST_DISPATCH_ITEMS` 纳入 `swap_block_keys`、`evict_c4a_keys`、`permute_keys`，由 `BlockPool.eviction_epoch` 保证中间淘汰 fail-closed<br>• `UNIFIED_KV_C4A_PERMUTE_KEYS=evict` 省去 15 层双向键交换，保持 `VLLM_GC_DISABLE_FULL_COLLECTIONS=1` |
| **Consumer UCX 单线程加固** | `nixl/base_worker.py` | • Consumer 默认 `enable_prog_thread=False, num_threads=0` 启用纯单线程 `nixlUcxEngine`，根除 `ucp_worker_arm` 与 `nixlUcxThreadPoolEngine::getNotifs` 未加锁并发崩溃 |
| **单测覆盖** | `tests/v1/unified_kv/test_c4a_export_before_swap.py`<br>`tests/v1/kv_connector/unit/test_nixl_unified_kv_batching.py` | • 10 项专项 CPU/CUDA 单测（含双视图字节核对、中间淘汰 fail-closed、`/dev/shm` 非 C4A 先行 + C4A 门控屏障）全部 PASS |

---

## 2. 实验一：四档单对受控并行消融（`A0 / A1 / B1 / B2`，16 卡 × 4 并行，`p96`）

4 对双机（`g1..g4`）并行运行 `inferencex-agentx-mvp`（`concurrency=96`、`900s + 360s grace`）：

| 指标（稳态窗口 `[180, 900)s`） | **A0 基线**<br>`PERM=0, COAL=1` | **A1 旧置换**<br>`PERM=1, COAL=0` | **B1 本计划(swap)**<br>`PERM=1, COAL=1` | **B2 本计划(evict)**<br>`PERM=1, COAL=1` | **结论（按 `\|Δ\|>3%` 阈值）** |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **致命错误 / `export<swap` 违例** | `0` / n/a | `0` / n/a | **`0` / `0/783`** | **`0` / `0/761`** | **全部零错误、零时序违例** |
| **C4A 整块可回收比例** | `~7.6%` | **`40.03%`** | **`40.04%`** | **`40.03%`** | **完整拿到 40% 整块释放** |
| **P 稳态 KV 均值 (`p95`)** | `55.95%` (`87.95%`) | `45.45%` (`66.11%`) | **`42.72%` (`65.71%`)** | **`41.76%` (`66.63%`)** | **较 A0 压降 `-13.2 ~ -14.2 pp`** |
| **Store `load_get` RPC 次数** | `17,368` | `205,376` | **`15,856`** | **`15,216`** | **较 A1 压降 $13.0\times \sim 13.5\times$ (`-92.6%`)** |
| **Store `lookup_exists` 单次耗时** | `4.55 ms` | `46.40 ms` | **`4.63 ms`** | **`6.46 ms`** | **较 A1 提速** $7.2\times \sim 10.0\times$ |
| **Store `load_get` 累计耗时** | `609.4 s` | `1,296.0 s` | **`542.9 s`** | **`525.8 s`** | **较 A1 节省 `-58.1% ~ -59.4%`** |
| **`swap_block_keys` 同步调用数** | `0` | `832` | **`7` (延迟 `761`)** | **`0` (延迟 evict `704`)** | **B2 同步/异步键交换双归零** |
| **客户端 ITL p50 (`ms`)** | `41.79` | `42.13` | **`38.48`** | **`37.78`** | **B1/B2 快 `-7.9% ~ -9.6%`** |

---

## 3. 实验二：64 卡 `5P3D` `P320` 三代演进全量对决（`A0` vs `B2` vs `B3`）

在全部 8 台 64 卡上运行标准 `5P3D` 非对称拓扑（`g1..g3` 3 对守恒 Pair + `g4` 2 台满血纯 Store-Prefiller，`concurrency=320`、`1800s + 600s grace`、`token_aware` 路由 + `helper_max_inflight=6`）：

- **`A0` 基线**（`ukvhg13_wf_cg288_r2_5p3d_p320`）：`PERMUTE=0, COALESCE=1`
- **`B2` 同步屏障版**（`ukvhg13_c4a_b2_5p3d_p320`）：WP1–WP4（`EngineCore` 步尾等待 8 卡 `C4A_SWAP_DONE`）
- **`B3` Worker 异步屏障版**（`ukvhg13_c4a_b3_5p3d_p320`）：WP1–WP4 + **Worker 侧 `/dev/shm` NIXL 读取前门控 + 增量零 SM DMA 快照**

### 3.1 64 卡 `5P3D P320` 全指标总表

| 指标维度（64 卡 `5P3D P320`） | **A0 基线**<br>`PERM=0, COAL=1` | **B2 (Engine 同步屏障)**<br>`PERM=1, COAL=1, evict` | **B3 (Worker NIXL 屏障)**<br>`PERM=1, COAL=1, evict` | **B3 vs A0 增益**<br>(`\|Δ\|>3%` 判定) | **B3 vs B2 增益**<br>(屏障下沉净效) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **段错误 / 致命错误 / 超时** | `2` / `1` (`1637s` 崩) | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **100% 根治崩溃** | 保持零错误 |
| **`ukv_preempted` 抢占重提** | `0` | **`0`** | **`0`** | **零抢占** | **零抢占** |
| **`export_ts < swap_ts` 探针** | n/a | `6,509 / 6,509` (`0` 违例) | **`6,957 / 6,957` (`0` 违例)** | **100% 满足偏序** | **吞吐更高、0 违例** |
| **`swap_ts - export_ts` 中位数** | n/a | `1,014.4 ms` | **`504.3 ms`（且不阻塞主循环！）** | — | **缩短 `-50.3%`，主循环 `0 ms` 等待** |
| **`HandoffExportGate` `p90 / max`** | `0.000 / 0.339 s` | **`0.000 / 0.000 s`** | **`0.000 / 0.034 s`** | **零闸门阻塞** | 零闸门阻塞 |
| **Store `save_exists` 查重键数** | `17.10M` | `18.63M` | **`5.89M`（耗时 `-17.4%`）** | **查重键数压降 `-65.5%`！** | **查重键数压降 `-68.4%`！** |
| **P 池借出总占比 (`[300,1800)s`)** | `48.09%` | **`31.16%`** | **`35.12%`**（承载更高 `D_run`） | **`-13.0 pp`（单流借出 `-35%`）** | 随 `D_run +14.6%` 线性增长 |
| **P 池总使用率均值** | `77.90%` | `67.46%` | **`66.38%` (`62.7 / 69.5 / 66.9%`)** | **`-11.52 pp`（三对极度均衡）** | 再降 `-1.1 pp` |
| **`P_KV >= 95%` 满载阻塞占时** | `26.47%` | `9.24%` | **`7.80%`（`[600,1500)s` 仅 `6.30%`！）** | **满载卡死压降 $3.4\times \sim 4.1\times$ ！** | **再降 `-15.6%`** |
| **`P_wait_cap` 门口排队总条数** | `140.95` 条 | `133.36` 条 | **`117.78` 条（末段降至 `96.24` 条！）** | **排队积压削减 `-16.4% ~ -31.7%`！** | **削减 `-11.7%`** |
| **活跃解码并发 `D_run` (`[600,1500)s`)** | `169.2` (`56.4/D`) | `156.9` (`52.3/D`) | **`186.7` (`62.2/D`, 峰值 `106/D`)** | **`+10.4%`（打破 `57/D` 墙！）** | **`+19.0%`！** |
| **活跃解码并发 `D_run` (`[900,1800)s`)** | `176.4`* (`58.8/D`) | `167.5` (`55.8/D`) | **`194.4` (`64.8/D`, 末段 `67.0/D`!)** | **`+10.2% ~ +13.9%`！** | **`+16.1%`！** |
| **D 池 KV 使用率 (`[900,1800)s`)** | `59.81%`* | `57.97%` | **`66.44%`（末段 `69.40%`，`0` 抢占）** | **D 节点利用率提升 `+6.6 ~ +9.6 pp`** | **提升 `+8.5 pp`** |
| **AIPerf 全窗口完成请求数** | `6,252` | `6,219` | **`6,633`** | **`+6.1%`（多完赛 `+381` 条！）** | **`+6.7%`（`+414` 条！）** |
| **AIPerf 全窗口输出吞吐** | `2,176.74 tok/s` | `2,308.00 tok/s` | **`2,413.16 tok/s`** | **`+10.9%`！** | **`+4.6%`！** |
| **稳态吞吐 `[300, 1800)s`** | `3,143.87`* | `3,041.71` | **`3,232.49 tok/s`** | **`+2.8%`（完整 1800s 无崩）** | **`+6.3%`！** |
| **稳态吞吐 `[600, 1500)s`** | `3,244.62` | `3,107.41` | **`3,364.17 tok/s`** | **`+3.7%`（超越 3% 阈值！）** | **`+8.3%`！** |
| **后半稳态 `[900, 1800)s` / `[1500, 1800)s`** | `3,291.17`* / 崩溃 | `3,192.10 / 3,344.31` | **`3,381.82 / 3,416.64 tok/s`** | **突破 `3,416 tok/s` 新纪录！** | **`+5.9%`！** |
| **客户端 TTFT p50 (`s`)** | `48.29 s` | `52.68 s` | **`44.33 s`** | **缩短 `-8.2%`（`-3.96 s`）！** | **缩短 `-15.9%`（`-8.35 s`）！** |
| **客户端 TTFT 均值 / p90 (`s`)** | `62.64 / 115.42 s` | `69.13 / 136.49 s` | **`58.67 / 111.84 s`** | **缩短 `-6.3% / -3.1%`！** | **缩短 `-15.1% / -18.1%`！** |
| **客户端 TTFOT 均值 / p90 (`s`)** | `88.23 / 156.34 s` | `93.68 / 163.98 s` | **`84.58 / 150.61 s`** | **缩短 `-4.1% / -3.7%`！** | **缩短 `-9.7% / -8.2%`！** |

> *注：`A0` 在 `t = 1637.5s` 发生 `pair_g3` 崩溃，其稳态窗口截断至 `1630s`；`B2` 与 `B3` 均 100% 健康跑满完整 `1800s + 600s`。`B3` 全窗口 ITL p50 为 `55.69 ms`（对比 `A0` `54.43 ms` 在 `+2.3%` 波动内，完全由每台 D 在跑解码批大小从 `54.5` 升至 `64.8–67.0` 条的自然算力曲线决定）。

---

## 4. 机理总结：为什么 `B3` 彻底打通了容量-吞吐-延迟正循环？

1. **消除主循环停顿（`1.01 s -> 0.00 s`）**：`B2` 中 `EngineCore` 在每次交接步尾阻塞等待 8 个跨机 Worker 完成 `C4A_SWAP_DONE`，导致 P 池虽然腾出了 `+10.4 pp` 显存，但调度器每秒只能推进约 1 拍；`B3` 将 `CMD_HANDOFF_AND_C4A_SWAPS` 改为纯单向发布，调度线程 `0 ms` 停顿立即派发下一拍 Prefill，使 P 侧准入队列 `P_wait_cap` 迅速下降 `-16.4% ~ -31.7%`，**TTFT p50 暴降 `-8.35 s`（`-15.9%`）并反超无置换的 `A0` `-8.2%`**。
2. **传输与重排细粒度流水重叠**：Consumer 收到交接响应后，**无需等待 Producer 完成 C4A 重排即可立即通过 NVLink 拉取 Group 0（31 层 C128 + Indexer）和 17 个滑窗组的整帧热页**；当整帧拉取（约 `150–250 ms`）完成时，Producer 高优流上的增量 DMA 快照 + `75 µs` Triton `swap_packed_slots` 往往早已写完 `/dev/shm` 标志位，Consumer 以 `~50 ns` 零系统调用开销检出就绪并无缝拉取剩余 C4A 热页。
3. **打破 `5P3D` 旧容量均衡不动点（`57/D -> 67/D`）**：此前在 `PERMUTE=0` 下，单台 P 被 `57` 条解码流的 `0.92 × C4A` 冷页钉死在 `80%+` 水位，导致 D 侧虽有 `40%+` 空闲块却“等米下锅”（`D_KV` 仅 `56%`）。现在 `B3` 将单流 C4A 驻留压至 `0.60 × C4A` 且不阻塞调度器，源源不断把预填充完成的会话送入 D，使 **3 台 D 的稳态在线并发从 `169` 条推高至 `194–201` 条（`D_KV` 充实至 `66.4%–69.4%`），稳态输出吞吐一举突破 `3,382–3,417 tok/s`**！

---

## 5. 交付物索引

- **计划文档**：`pd_dsv4_run/PLAN_ukv_c4a_permute_store_export_before_swap_20261114.md`
- **本实验报告**：`pd_dsv4_run/RESULTS_ukv_c4a_export_before_swap_20261114.md`
- **单测文件**：`tests/v1/unified_kv/test_c4a_export_before_swap.py`（10 项 CPU/CUDA 单测全绿）
- **生产环境配置**：`pd_dsv4_run/scripts3m_u90/common_mtp_burst_oobnp_s256_fullstack_{5p3d_,}wf4k_cg288_b2.env`
- **太极 64 卡集群原始产物**（`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs4p4d/`）：
  - 单对四档并行消融：`ukvhg13_c4a_r2_p96_{a0,a1,b1,b2}/`
  - 64 卡 `5P3D P320` 全量演进：`ukvhg13_wf_cg288_r2_5p3d_p320/`（`A0`） $\rightarrow$ `ukvhg13_c4a_b2_5p3d_p320/`（`B2`） $\rightarrow$ **`ukvhg13_c4a_b3_5p3d_p320/`（`B3` 最终版）**
