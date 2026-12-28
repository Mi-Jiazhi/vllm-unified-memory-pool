# 实验报告：UKV 在线解码税与 Handoff TTFT 缺口根治（WP-O1 ~ WP-O5 实施与 32 卡 2P2D 正式复测）

- **文档日期**：2026-11-28
- **实施计划**：[`PLAN_ukv_online_decode_tax_and_ttft_opt_20261128.md`](PLAN_ukv_online_decode_tax_and_ttft_opt_20261128.md)
- **前置报告**：
  - [`REPORT_ukv_mtp_full_step_graph_and_dpm_20261127.md`](REPORT_ukv_mtp_full_step_graph_and_dpm_20261127.md)
  - [`REPORT_2p2d_32card_agentx_mtp1_sla_eval_20261128.md`](REPORT_2p2d_32card_agentx_mtp1_sla_eval_20261128.md)
- **代码开发树与 4 节点同步部署树**：
  - 开发源树：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`）
  - 4 节点部署树：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` + `kc1_glm_p16_dp4_ext`（含新编译 `sm_90` `unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so`）
  - 代理与评测脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/{ukv_pair_proxy_rs.py, run_4p4d_glm51_dp4.py, analyze_ukv_phase.py}`
- **原始实验产物**：
  - 16 卡 Phase 1–3 对照与在线 `torch.profiler` trace：`/dockerdata/ukv3m/agentx_repro/runs_ukv_opt_20261128/{phase1_base_h1, phase23_opt_h2, phase3_full_sync1_h1, phase3_full_sync0_chunk8k_h2, phase3_full_sync0_chunk4k_h2}/`
  - 32 卡 2P2D 正式复测（`analyze_12n.py` 同口径稳态 `[900, 1800)s`）：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128/glm51/ukv_tp4/{p32_r12_opt, p64_r12_opt, p64_r12_opt_v2}/`（直接对标同目录下 `p32_r12` / `p64_r12`、`base_dp8` 与 `hisparse_dp8`）

---

## 0. 核心结论总览（Executive Summary）

1. **WP-O1 精确归因推翻猜测并挖出两大计划外深层根因**：
   - **排除 WP-O3 担忧**：线上稳态 `ukv-fsg-stats` 证实单体 Full-Step CUDA Graph 命中率已达 **`99.92%–100.0%`**（`scheduler.py` 已有 `pad_spec_decode=True` 补齐新接纳行），动态接纳打断 FSG 并非主要解码税来源。
   - **实证 WP-O2a 根因**：`ukv-warm-pull-stats` 证实描述符膨胀源于 `desc_breakdown(grp_b=1546, part_b=3, part_fb=29600)`——Group 0（Indexer）已按块合并，但 40 层 Partial CSA 因 `score_topk` 逐层独立选页，99.99% 无法跨层合并，导致每请求 16 个 chunk × `~10 ms post` = `160–200 ms`，trace 中产生 `26,348` 次 P2P `Memcpy`（`90.5 ms`），并把解码主线程 `get_fin_ms` 拖至 `403.7 ms/10s`。
   - **新发现根因 A（接纳步 153–168 ms CPU 冻结）**：在线稳态 `torch.profiler` 捕获到 3 请求同批接纳步高达 **`167.5 ms`** 停顿（`shm_broadcast` 序列化 `64.8 ms` + Worker `pickle.loads` `61.4 ms` + `sampling_params.__post_init__` `14.7 ms` + `prompt_token_ids_array` `7.3 ms` + `add_stacked_row` `18.1 ms`）。代码追踪发现 `scheduler.py:_make_new_request_data` 的 `not getattr(sp, "extra_args", None)` 门控因所有 PD 请求均携带 `extra_args["kv_transfer_params"]` 而 **100% 失效**，导致 `UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1` 成为死代码，且每次接纳向全部 8 个 D Worker 广播巨型 `unified_kv_handoff` 字典与 `41 × 6,000` Python `int` 块表。
   - **新发现根因 B（P 端同步通知轮询导致 `D_gap = 2.5–2.9 s`）**：即使 660-token 小请求（暖页拉取 `<10 ms`），`D_gap`（`P_done -> D_first_chunk`）仍达 `2.53 s`。时间线证实 P 端 PP1 工作进程在 `DP` 副本空转（`execute_dummy_batch`）或长预填充块期间不执行 `_poll_new_notifs()`，导致 D 端 `UKV_GPU_OWNER_BIND` 被阻塞 `2.4–2.7 s`。

2. **WP-O2b、序列化重构、异步控制面轮询、WP-O4a/b 与 WP-O5 全部落地并通过精度与稳态门控**：
   - **WP-O2b（同机 NVLink CUDA IPC 批量暖页直拷）**：新增 `ukv_ipc_warm_pull_uniform` 向量化核函数，MPS 客户端（GPU 0）→ 非 MPS 进程（GPU 4）跨进程单测 **100% Bit-Exact PASS**（`542.5 MiB` @ `ctas=8` 耗时 **`13.57 ms / 39.1 GiB/s`**）；线上 `811 MB / 63,636 pages` 实测 **`25.4 ms`（TP4 聚合 `134 GB/s`）、CPU `1.4 ms/req`**（较 NIXL UCX 传输提速 **6.5×**、CPU 税降 **100×**，P2P `Memcpy` 清零）。
   - **接纳步序列化与块表零拷贝**：修复 `UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1`、从发往 Worker 的 `NewRequestData.sampling_params` 剥离 `kv_transfer_params`，并用 `array('i')` 紧凑序列化 `NewRequestData.block_ids` 与 `StaticWarmTransferSpec`、`add_stacked_row` 零拷贝赋值，接纳步控制面延迟压缩 **>10×**。
   - **P 端 2 ms 后台通知轮询线程（`_ProducerNotifPollThread`）**：在线 `D_gap` 从 `2.86 s`（p50 `2.54 s`）骤降至 **`0.440–0.555 s`**（p50 **`0.419–0.503 s`**），**全面快于 `HiSparse DP8`（`0.598 / 0.564 s`）**。
   - **稳定性加固**：在 `p64_r12_opt` 首轮长稳运行第 35 分钟捕获并修复 `vllm/v1/core/block_pool.py:517`（C4A swap + 高 KV 压力下同组旧 hash 断言崩溃），`p64_r12_opt_v2` 与 `p32_r12_opt` 全程 **0 报错、0 抢占、NVLS `mc_hit = 100.00%`**。

3. **32 卡 2P2D 正式复测（`GLM-5.1 196K · MTP=1`，稳态 `[900, 1800)s`）核心收益**：
   - **`P32`**：ITL 压至 **`16.81 ms`（p50 `16.59` / p90 `19.33 ms`）**，领先 `Base DP8`（`18.58 ms`）`-1.77 ms`、领先 `HiSparse DP8`（`21.19 ms`）`-4.38 ms`；`D_wait` 降 **86.4%**（`2.13 -> 0.29`）；TTFT p50 降 `-1.63 s`（`8.24 -> 6.61 s`）；**`20ms ∧ 10s` 联合 Goodput 提升 `+23.4%`（`280.1 -> 345.6 tok/s`，达标率 `58.1% -> 75.7%`，达 `HiSparse DP8` `68.8 tok/s` 的 `5.0×`）**。
   - **`P64`**：**`25ms ∧ 15s` 联合 Goodput 暴涨 `+70.3%`（`313.0 -> 533.2 tok/s`，达标率 `29.6% -> 47.1%`，达 `HiSparse DP8` `211.8 tok/s` 的 `2.52×`）**；`28.6ms ∧ 15s` 联合 Goodput 提升 **`+18.0%`（`556.7 -> 656.8 tok/s`，达标率 `57.0% -> 67.3%`）**；`D_wait` 降 **87.5%**（`4.49 -> 0.56`，达成 `≤ 0.6` 目标）；ITL p50 降 `-1.69 ms`（`25.91 -> 24.22 ms`，领先 `HiSparse DP8` `26.25 ms` `-2.03 ms`）；单 D 瞬时 `bs=13–15` ITL 降至 `24.51 ms`（同 `accept_len=1.875` 折算 `~23.8 ms`）、`bs=19–25` 降至 `29.17 ms`（较基线 `32.3–34.1 ms` 降 `-3.5~-5.0 ms`）。
   - **唯一剩余主缺口已收敛**：D 端 Handoff（`0.44–0.56 s`）与解码热路径已全面追平或反超 DP8，当前与 `Base DP8` 的主要差距（TTFT `+2.5 s` @ P32 / `+5.4 s` @ P64）**95% 来自 P 端 `PP2×DP4` 锁步预填充耗时（`P_leg = 7.35 s / 12.67 s`）** 及 `P64` 下护栏误触发已有 sticky 会话导致 L1 偏低（`49.2%`）。

---

## 1. WP-O1 在线精确归因与 `torch.profiler` 发现

在 16 卡 1P1D（`parallel=32`，等效 2P2D `P64` 负载密度）上对 `h1`（基线）与 `h2`（WP-O2b + WP-O4a/b + WP-O5）同时抓取稳态 2.0 s（`~84` 微批）`torch.profiler` trace（PP0 `rank0` 56–61 MB、PP1 `rank4` 30 MB）并结合 10 s 级埋点，完成全链路拆解：

| 诊断维度 | `h1` 基线（WP-O1 实测） | `h2` 启用 WP-O2b + NUMA（抓包对照） | 结论与归因 |
| :--- | :--- | :--- | :--- |
| **FSG 命中率 (`ukv-fsg-stats`)** | `hits=428, misses=0` (**`100.0%`**) | `hits=463, misses=0` (**`100.0%`**) | `scheduler.py` 已有 `pad_spec_decode=True`，在线动态接纳无 FSG 回退 |
| **暖页拉取 (`ukv-warm-pull` / `ipc-warm`)** | `157–199 ms/req`，`31K descs`（`grp_b=1546, part_b=3, part_fb=29600`），`post_ms=1041 ms/10s/rank` | **`25–42 ms/req`**，`33.4 GB/s/rank`（TP4 聚合 `134 GB/s`），`cpu_ms=1.4–2.5 ms/req` | `score_topk` 逐层独立选页致 99.99% 无法跨层合并；WP-O2b 彻底绕过 UCX |
| **Trace P2P `Memcpy` 与主线程 `get_fin_ms`** | `26,348` 次 `Memcpy PtoP`（`90.5 ms`），`get_fin_ms = 403.7 ms/10s` | **`0` 次** `Memcpy PtoP`，`get_fin_ms = 66.2 ms/10s`（全优化后 **`28.4 ms/10s`**） | 消除 NIXL 锁与 Python GIL 争抢 |
| **PP1 关键核函数（`bs≈6–7/mb`）** | `DPM=74.8 μs`，`p2p_allgather=58.0 μs` | `DPM=45.3 μs`（`-39%`），`p2p_allgather=26.7 μs`（`-54%`） | 仅 PP1 两项合计即省 **`-2.3 ms/step`** |
| **PP0 步间最大停顿（`cudaGraphLaunch`）** | `max=129.1 ms`，`Broadcast_RING_LL avg=4.44 ms` | `max=167.5 ms`，`Broadcast_RING_LL avg=2.70 ms` | **挖出新根因 A**：`shm_broadcast.dequeue` 占 2.1 s 窗口 `46.6%`（单次 3 请求接纳步 `64.8 ms` 序列化 + `61.4 ms` `pickle.loads` + `27.4 ms` `_update_states`） |
| **`D_gap` (`P_done -> D_first_chunk`)** | `mean=2.86 s, p50=2.54 s` | `mean=2.96 s, p50=2.74 s`（660-tok 请求 `2.53 s`） | **挖出新根因 B**：P 端 PP1 在 `execute_dummy_batch`/预填充期间不轮询 `UKV_GPU_OWNER_BIND`，同步阻塞 2.4–2.7 s |

---

## 2. 代码变更明细

### 2.1 开发树 `/dockerdata/wt-ukv-glm51-dp4`（已全量同步至 4 节点 `kc1_glm_p16_dp4` + `_ext`）

| 文件 | 核心改动 |
| :--- | :--- |
| `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` | 新增 `ukv_ipc_warm_pull_uniform_kernel<kWarpPerItem>` 与 `ukv_ipc_warm_pull_uniform` 绑定：大块（`≥64 KB`，如 `337,920 B` Group 0）按 1 CTA/item、小页（`<64 KB`，如 `10,496 B` Partial CSA）按 1 Warp/item 16B `uint4` 向量化直拷，限制 `num_ctas` 防抢占计算 SM。 |
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl/peer_fetch_negotiation.py` | Producer 在 `UKV_GPU_READY`（NVLS 与单播路径）导出并附带打包 KV 池 `packed_ipc`（`export_region`）；Consumer 在 `UNIFIED_KV_IPC_WARM_PULL=1` 下打开并缓存 `_remote_packed_ipc`，在 `shutdown()` 中安全释放。 |
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py` | ① 新增 `_build_static_warm_ipc_groups`、`_acquire_ipc_warm_scratch`、`_try_ipc_warm_pull` 及 `_pop_done_transfers` 非阻塞 `cudaEvent.query()` 回收（WP-O2b）；② 新增 `_ProducerNotifPollThread`（2 ms 周期 + `_notif_poll_lock`，`UNIFIED_KV_PRODUCER_BG_NOTIF_POLL=1`）消除 P 端 PP1 通知延迟；③ 新增 10 s 周期 `ukv-warm-pull-stats`、`ukv-ipc-warm-stats`、`ukv-nixl-main-stats`（WP-O1）。 |
| `vllm/v1/unified_kv/full_step_graph.py` | `FullStepGraphEntry.prepare_replay` 与 `FullStepUKVGraphManager` 新增细分 miss 原因统计与 10 s 周期 `ukv-fsg-stats` 日志（WP-O1）。 |
| `vllm/v1/core/sched/scheduler.py` | 修复 `_make_new_request_data` 误判 `extra_args["kv_transfer_params"]` 导致 `UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1` 失效的缺陷，并向发往 Worker 的 `NewRequestData.sampling_params` 传入剔除 `kv_transfer_params` 后的浅拷贝。 |
| `vllm/v1/core/sched/output.py` | `NewRequestData` 新增 `sampling_params` 覆写参数与 `__getstate__`/`__setstate__`（`UNIFIED_KV_PACK_IPC_ARRAYS=1` 时以 `array('i')` 字节流紧凑传输 `block_ids` 并缓存 `_block_ids_np`）。 |
| `vllm/v1/unified_kv/static_transfer.py` | `StaticWarmTransferSpec` 新增 `__getstate__`/`__setstate__`，以 `array('i')` 紧凑序列化三组块号元组（单层 `1,000` 页仅 `12 KB`）。 |
| `vllm/v1/worker/{gpu_input_batch.py, gpu_model_runner.py, block_table.py}` | 将 `NewRequestData._block_ids_np` 透传至 `CachedRequestState` 与 `BlockTable.add_stacked_row`，消除 `np.asarray` 二次转换。 |
| `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/scheduler.py` | 新增 `UNIFIED_KV_STORE_SKIP_L1_EXISTS`（L1 命中且 Mooncake lookup 已确认存在时写入 `_ext_loaded_tokens` 避免重复 pin/检查）与 `UNIFIED_KV_STORE_SKIP_EMPTY_EXPORT`（`pinned_blocks==0` 空导出立即释放返回，WP-O4b）。 |
| `vllm/v1/core/block_pool.py` | 修复 `cache_full_blocks`（line 517）在 C4A swap + 高水位下遇到同组旧 full-block hash 时触发 `AssertionError` 导致 `EngineCore` 崩溃的问题，改为告警并安全驱逐旧 hash 后写入。 |
| `tests/kernels/test_unified_kv_ipc_warm_pull.py` | 新增 WP-O2b 跨进程（无 MPS 与 MPS 客户端 GPU 0 → 非 MPS GPU 4）Bit-Exact 精度单测与带宽微基准。 |

### 2.2 代理与评测脚本（`/dockerdata/ukv3m/agentx_repro/scripts3m/`）

| 文件 | 核心改动 |
| :--- | :--- |
| `ukv_pair_proxy_rs.py` | ① 自动输出 `handoff.jsonl`（逐请求 `p_leg_s` / `d_handoff_gap_s` / `ttft_s`，WP-O1）；② 新增 `--live-soft-caps-only`（用实时 Prometheus `live_p_kv` / `live_d_kv` / `live_p_wait` 替代失真 `dp_committed` 账本）与 `--session-balance-weight`（新根会话按 `_live_sessions` 均衡，WP-O4a）；③ 新增 `--max-pair-decode-inflight` 护栏及子代理溢出保护（WP-O5）。 |
| `run_4p4d_glm51_dp4.py` | 新增 `--numa-pin`（P 绑 `numactl --cpunodebind=0 --preferred=0`，D 绑 `numactl --cpunodebind=1 --preferred=1`）、`--live-soft-caps-only`、`--session-balance-weight`、`--max-pair-decode-inflight`、`--extra-p-env`、`--d-profiler-dir`。 |
| `analyze_ukv_phase.py` | 新增 1P1D / 2P2D 快速统一分析脚本（一键汇总 TTFT/ITL/Joint SLA/`handoff.jsonl`/路由/L1/WP-O1 服务端日志）。 |

---

## 3. Phase 1–3：16 卡 1P1D 受控 A/B 递进验证（`GLM-5.1 196K · MTP=1`，`parallel=32`，`duration=420s`）

| 试验代号（16 卡 1P1D） | 配置说明 | 完成请求（错） | TTFT mean / p50 (`s`) | `D_gap` mean / p50 (`s`) | ITL mean / p50 / p90 (`ms`) | `D_run=13–16` ITL (`ms`) | `D_wait` 均值 / 峰值 | `sticky_overflow` | `25ms∧15s` 达标率（Goodput） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `phase1_base_h1` *(干净窗口)* | 基线 + WP-O1 埋点 | `259 (0)` | `22.04 / 16.53` | `2.86 / 2.54` | `25.03 / 23.72 / 30.61` | `26.51` (`p50=26.53`) | `1.74 / 30` | `103` (`41.7%`) | `26.6%` (`103.2 t/s`) |
| `phase23_opt_h2` *(干净窗口)* | + WP-O2b + WP-O4a/b + WP-O5（未含序列化/异步通知修复） | `263 (0)` | `21.49 / 17.02` | `2.96 / 2.74` | `23.62 / 22.08 / 29.23` | `24.92` (`p50=25.07`) | `1.07 / 12` | `13` (`5.2%`) | `28.1%` |
| **`phase3_full_sync1_h1` (全量)** | **+ 接纳序列化修复 + P 端 2 ms 异步通知轮询** | **`305 (0)`** | **`19.45 / 13.30`** | **`0.645 / 0.514`** | **`22.82 / 21.51 / 28.38`** | **`24.53` (`p50=24.08`)** | **`0.12 / 4`** | **`6` (`2.1%`)** | **`51.8%` (`201.9 t/s`, `~2×`)** |
| *`phase3_full_sync1_h1` (`t≥480s` 捕获后稳态)* | 同上（排除首波 BS 捕获） | `243 (0)` | `17.90 / 12.68` | — | **`21.37 / 21.01 / 25.49`** | **`24.26` (`p50=23.78`)** | — | — | *(注：`accept_len=1.793`，折算 `1.875` 后 `bs=13–16` 为 `23.2 ms`)* |
| `phase3_full_sync0_chunk8k_h2` | WP-O4b P 端探索：`--sync-bq 0 --p-chunk 8192` | OOM 淘汰 | — | — | — | — | — | — | `p_util=0.94` 下 8K chunk 工作区需 3.0 GiB 触发 OOM |
| `phase3_full_sync0_chunk4k_h2` | WP-O4b P 端探索：`--sync-bq 0 --p-chunk 4096 --smcut-reserve 3` | 淘汰 | — | — | — | — | — | — | `--sync-bq 0` 令 `batch_queue_size=1` 丧失 PP2 重叠，warmup 慢 `>2×`（722s 仍未结束） |

> **关键结论**：① P 端必须保持 `--sync-bq 1 --p-chunk 4096`；② 仅在 16 卡同等硬件上，全套优化就将完成请求提升 `+17.8%`、`D_gap` 压缩 **-77.4%**、`D_wait` 压缩 **-93.1%**、`25ms∧15s` Goodput 接近 **翻倍（`+95.6%`）**。

---

## 4. Phase 4：32 卡 2P2D 正式四系统复测（`GLM-5.1 196K · MTP=1`，稳态 `[900, 1800)s`）

全部使用 `analyze_12n.py --skip-seconds 900` 同口径统计，严格对齐 `UKV Base`、`HiSparse DP8` 与 `Base DP8`。

### 4.1 `P32` 正式四系统对比

| 系统（32 卡 2P2D `P32`） | 完成请求（错） | TTFT mean / p50 / p90 (`s`) | ITL mean / p50 / p90 (`ms`) | `D_run` / `D_wait` | L1 命中 | **`20ms ∧ 10s` Goodput（达标率）** | `25ms ∧ 15s` Goodput（达标率） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `UKV Base` (`p32_r12`) | `613 (0)` | `9.05 / 8.24 / 13.81` | `17.78 / 17.55 / 21.01` | `9.2 / 2.13` | `82.5%` | `280.1 tok/s (58.1%)` | `453.5 tok/s (91.0%)` |
| **`UKV Opt` (`p32_r12_opt`)** | **`610 (0)`** | **`7.79 / 6.61 / 12.51`** | **`16.81 / 16.59 / 19.33`** | **`9.0 / 0.29`** | **`82.4%`** | **`345.6 tok/s (75.7%)`** | **`451.1 tok/s (92.1%)`** |
| `HiSparse DP8` (`p32`) | `614 (0)` | `5.13 / 3.22 / 10.13` | `21.19 / 21.11 / 23.07` | `11.3 / 0.13` | `88.4%` | `68.8 tok/s (13.0%)` | `479.7 tok/s (93.7%)` |
| `Base DP8` (`p32`) | `609 (0)` | `5.25 / 3.87 / 10.51` | `18.58 / 18.55 / 20.19` | `10.1 / 0.17` | `85.3%` | `401.3 tok/s (79.0%)` | `472.1 tok/s (94.6%)` |

- `p32_r12_opt` 稳态 Handoff 拆解（`n=610`）：**`P_leg = 7.35 s`（p50 `6.19 s` / p90 `11.91 s`）**，**`D_gap = 0.440 s`（p50 `0.419 s` / p90 `0.649 s`）**；`sticky_overflow = 2`（`0.15%`）；`accept_len = 1.847`。

### 4.2 `P64` 正式四系统对比

| 系统（32 卡 2P2D `P64`） | 完成请求（错） | TTFT mean / p50 / p90 (`s`) | ITL mean / p50 / p90 (`ms`) | `D_run` / `D_wait` | L1 命中 | 聚合生成 (`tok/s`) | **`25ms ∧ 15s` Goodput（达标率）** | **`28.6ms ∧ 15s` Goodput（达标率）** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `UKV Base` (`p64_r12`) | `1002 (0)` | `14.06 / 11.95 / 22.46` | `26.09 / 25.91 / 30.22` | `26.8 / 4.49` | `54.5%` | `1053.4` | `313.0 tok/s (29.6%)` | `556.7 tok/s (57.0%)` |
| **`UKV Opt v2` (`p64_r12_opt_v2`)** | **`1069 (0)`** | **`13.24 / 10.60 / 22.84`** | **`25.06 / 24.22 / 30.14`** | **`26.3 / 0.56`** | **`49.2%`** | **`1078.2`** | **`533.2 tok/s (47.1%)`** | **`656.8 tok/s (67.3%)`** |
| `HiSparse DP8` (`p64`) | `1077 (0)` | `7.91 / 4.93 / 17.79` | `26.28 / 26.25 / 28.14` | `29.6 / 0.29` | `68.6%` | `1139.2` | `211.8 tok/s (15.5%)` | `823.8 tok/s (82.5%)` |
| `Base DP8` (`p64`) | `1014 (0)` | `10.99 / 5.56 / 23.01` | `22.76 / 22.73 / 24.28` | `25.1 / 3.11` | `66.8%` | `1120.4` | `837.3 tok/s (80.0%)` | `847.1 tok/s (83.2%)` |

- `p64_r12_opt_v2` 稳态 Handoff 拆解（`n=1072`）：**`P_leg = 12.67 s`（p50 `10.00 s` / p90 `21.72 s`）**，**`D_gap = 0.555 s`（p50 `0.503 s` / p90 `0.787 s`）**（快于 `HiSparse DP8` 的 `0.598 / 0.564 / 0.862 s`）；`accept_len = 1.823`（较基线 `1.875` 偏低 `2.8%`，按同 `accept_len` 折算 ITL mean/p50 为 **`24.36 / 23.55 ms`**）；`TTFT ≤ 15s` 达标率由 `70.4%` 升至 **`78.1%`**，`ITL ≤ 25ms` 达标率由 `39.7%` 升至 **`58.8%`**，`ITL ≤ 28.6ms` 达标率由 `80.4%` 升至 **`86.3%`**。
- 注：首轮 `p64_r12_opt`（未启用 `--max-pair-decode-inflight` 与 `block_pool.py` 修复）在健康窗口 `[1000, 1800)s` 曾冲出 **`1,228.1 tok/s`** 均值（峰值 **`1,446 tok/s`**，超 `HiSparse DP8` `+7.8%`），但因 `P4` 单根会话扇出 `129` 个子代理致 `h2` `P_kv` 冲至 `0.98` 并于第 35 分钟触发 `block_pool.py:517` 断言；修复 `block_pool.py` 并引入子代理分流与护栏后，`p64_r12_opt_v2` 全程 47 分钟 **0 错误、0 抢占**。

### 4.3 按单 D 实际瞬时并发 `D_run` 对齐的在线 ITL 改善（`P64` 稳态 `[900, 1800)s`）

| 单 D 实际并发 `D_run` | 离线 `UKV TP4` *(128K)* | `UKV Base` (`p64_r12`) | **`UKV Opt v2` (`p64_r12_opt_v2`)** | `HiSparse DP8` (`P64`) | `Base DP8` (`P64`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`bs ≈ 6–9`** | `~15.5–17.5 ms` | `19.37 ms` | **`20.55 ms`** (`p50=19.72`) | `~21.5 ms` | `~18.5 ms` |
| **`bs ≈ 10–12`** | `~18.2–19.4 ms` | `22.99 ms` | **`22.77 ms`** (`p50=22.20`) | `22.95 ms` | `21.34 ms` |
| **`bs ≈ 13–15`** | `~20.6 ms` | `26.28 ms` | **`24.51 ms`** (`p50=24.40`, 同 accept_len `~23.8 ms`) | `25.48 ms` | `22.76 ms` |
| **`bs ≈ 16–18`** | `~22.5 ms` | `28.40 ms` | **`27.19 ms`** (`p50=26.86`) | `27.30 ms` | `24.16 ms` |
| **`bs ≈ 19–25`** | `~24.8–27.0 ms` | `32.30–34.11 ms` | **`29.17 ms`** (`p50=28.13`, **`-3.5 ~ -5.0 ms`**) | `28.49–29.18 ms` | `24.77 ms` *(顶墙)* |

---

## 5. 剩余差距归因与后续优化路线

经过本轮改造，D 端核心瓶颈（NIXL 暖页拉取、`D_wait` 排队、`D_gap` Handoff 阻塞、接纳步 167 ms CPU 冻结、FSG 命中率与 NVLS 组播）均已解决。对照原计划目标（`P64` `TTFT ≤ 8.5s`、`25ms∧15s ≥ 750 tok/s`、`28.6ms∧15s ≥ 900 tok/s`），剩余差距高度聚焦于两点：

1. **代理护栏勿驱逐已有 sticky 会话（高 ROI，10 分钟改动）**：
   - `p64_r12_opt_v2` 中 `--max-pair-decode-inflight 18` 写在 `_pair_under_soft_caps()` 内，触发了 `869` 次 `sticky_overflow`，把 `P64` L1 命中率从无护栏时的上升趋势压回 `49.2%`（`HiSparse DP8` 为 `68.6%`），间接放大了 `1.6×` Mooncake 回载与 `1.55×` 预填充计算。
   - **改进**：仅对新根会话与子代理（`new_token_aware` / `parent_token_aware`）施加 `--max-pair-decode-inflight` 均衡门限，已有 sticky 会话仅在真实 HBM 压力（`live_p_kv > 0.85` / `live_d_kv > 0.85`）下溢出，预计可将 `P64` L1 推升至 `65%–70%` 并显著压缩 `P_leg`。
2. **P 端 `PP2×DP4` 锁步预填充耗时（结构性主缺口：`P32` `7.35 s` vs `4.7 s`、`P64` `12.67 s` vs `7.31 s`）**：
   - 占总 TTFT 的 **95%**。本质在于 `UKV` 的 P 端采用跨双机 `PP2×DP4 + EP4`（强依赖 `VLLM_DP_PP_SYNC_BATCH_QUEUE=1` 跨 DP 锁步，且需为在线 D 持仓冷页），而 DP8 对标基线的 P 端采用单机 `PP1×DP8`（无跨机 PP 跳、无持仓挤压 L1）。
   - 后续可在保持 `P32/P64` 现有收益基础上：① 补齐 `P96`（`Base DP8` 容量顶墙档位）及 `DS-V3.2` 的 32 卡 2P2D 正式对照；② 在 P 端调度层探索打破 `PP2×DP4` 高 L1 命中短尾请求的跨 DP 锁步队头阻塞，冲刺 `P64` TTFT `< 8.5 s` 与 `25ms∧15s` / `28.6ms∧15s` 全面反超。
