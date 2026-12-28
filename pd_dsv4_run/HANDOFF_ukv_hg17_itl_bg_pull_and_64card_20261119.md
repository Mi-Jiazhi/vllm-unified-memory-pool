# Handoff：UKV `hg17` 交接期 ITL 降噪优化进度与下一 Session 接力计划（2026-11-19）

> **下一 Session 核心任务**：在 `/dockerdata/wt-ukv-hg` 当前 `hg17` 改动的基础上，移植 `_NixlWarmPullThread` 独立后台拉取线程（+ `_nixl_lock`），通过 `96K` 带背景交接探针验证剩余 `~2.6 ms/tok` 交接惩罚的进一步压降效果（目标砍到 `~1.0–1.5 ms/tok` 以内），随后在闲置的 64 卡新集群上运行 `5P3D UKV hg17 (P320 / P384)`，并与另一套集群上的 `5P3D HiSparse (wm08+nostore)` 正面对决。

---

## 1. 本轮已完成的核心工作与实验结论

### 1.1 并行切分与 `PP1` 算子天花板排查（已定论）
1. **排除了更换并行切分（`DP2×TP4 + EP8` / 跨机 RDMA `TP8`）**：
   - `DP2×TP4 + EP8` 每步需经历 `62 × 2 = 124` 次跨 `200 Gb/s` RoCE 同步屏障（无 `deep_ep`/`nvshmem`），同步延迟 `+10～19 ms/步` 远超省下的权重读取时间；
   - 跨机单卡 RDMA 线速仅 `25 GB/s`（`200 Gb/s`），仅为本地锁页 DRAM（`~49 GB/s`）的一半、同机 `NV18 NVLink`（`450 GB/s`，`peer_fetch` 实测 `127 GB/s`）的 `1/18`；
   - **`96K` 隔离探针实测证明 `PP2×TP4` 本身不慢**：因 `PP2` 每卡仅扫描一半层（`0.5×` $O(L)$ KV/Indexer），`96K bs=32/64` 隔离稳态 ITL 分别为 `25.14 / 35.59 ms`（线性内插 `bs=47` 为 `~30.1 ms`，快于同并发 `5P3D HiSparse TP8` 的 `36.36 ms`）。
2. **排除了 `MTP FULL` 图融合与 `PR #53592` 算子移植**：
   - `96K bs=16/32/64` A/B 实测开启 MTP `FULL` 图收益在 `±1%` 波动内；`PP1` `torch.profiler` 显示 `conc=64 @ 96K` 下 GPU 忙碌率已达 **`97.3%`**（`gpu_idle` 仅 `1.16 ms/微批`）；
   - `PR #53592` 的 `fused_mqa_topk` / `deep_select_topk` / `rope_quant_attn_out` 均限定 `SM100`（Blackwell）或 `n_local_heads=128`，在当前 `H20-3e (SM90)` `TP=4` 下不可触发。

### 1.2 定位并首轮攻克线上交接期 `+6.13 ms/tok`（`+14 ms/步`）惩罚（树 `hg17`）
- **新构造探针**：`/dockerdata/ukv3m/agentx_repro/scripts3m/probe_handoff_itl_96k.py`（已同步至 `28.12.25.88`）。在 `conc=32 / 56` 条 `96K` 稳态解码流不停的前提下，对比 **Phase A（`QUIET`，`12s`）** 与 **Phase B（`HANDOFF`，`20s`，4 线程以 `1.05–1.40 req/s` 持续打入全新 `96K` 请求触发预填+NIXL 静态热页拉取+入批）**。
- **已合入 `/dockerdata/wt-ukv-hg`（分支 `ukv-hg16-decode-opt` 当前未提交工作区，已过 21 项 UKV 单测）**：
  1. `vllm/v1/core/sched/scheduler.py` + `vllm/v1/unified_kv/handoff.py`：`_ukv_handoff_applied` 跳过等待期重复反序列化 + `_HANDOFF_DECODE_CACHE`。
  2. `vllm/v1/core/single_type_kv_cache_manager.py` + `vllm/v1/unified_kv/bundle_allocator.py` + `vllm/v1/unified_kv/static_transfer.py`：`page_placement="worker"` 惰性驻留投影（注意通过 `os.environ.get("UNIFIED_KV_PAGE_PLACEMENT", "").strip() == "worker"` 判断以兼容单测）、`C4ABundleAllocator` 批量快速路径、NumPy 向量化校验。
  3. `vllm/v1/worker/gpu_model_runner.py` + `vllm/v1/worker/block_table.py` + `vllm/v1/worker/gpu_input_batch.py`：MTP 叠族代表层 `build()` 扇出、跨 PP 空组剪枝 `inactive_groups`、按活跃列裁剪页表 H2D 拷贝（`commit_rows(..., active_cols)`）。
  4. `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py` + `pull_worker.py` + `warm_pins.py`：向量化描述符构建、`presorted=True`、`UNIFIED_KV_WARM_FRAME_CHUNK` 独立整帧分片旋钮与 `UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES` 并发句柄上限。
- **`96K` 交接探针实测结果（`28.12.25.88 + 28.12.130.121`）**：

| 指标（`96K` 探针） | `hg16` 基线<br>`FRAME=4096` | `hg17_fast`<br>`FRAME=256, INFLIGHT=6` | **`hg17_mid`（当前最佳）**<br>`FRAME=128, INFLIGHT=4` | `hg17_paced`<br>`FRAME=64, INFLIGHT=2` | **`hg17_mid` vs `hg16`** |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`conc=32` `QUIET` / `HANDOFF` ITL** | `24.30 / 30.91 ms` (`+6.61`) | `24.52 / 29.17 ms` (`+4.65`) | **`24.69 / 27.83 ms` (`+3.14`)** | `24.65 / 27.33 ms` (`+2.68`) | **惩罚 `-52.5%`** |
| **`conc=32` 交接态吞吐 / 步 p90** | `1,051.4 tok/s` / `102.5 ms` | `1,114.2` / `87.2 ms` | **`1,149.8 tok/s` / `84.5 ms`** | `1,171.0` / `83.3 ms` | **`+9.4%` / `-17.5%`** |
| **`conc=56` `QUIET` / `HANDOFF` ITL** | `35.22 / 41.35 ms` (`+6.13`) | `35.24 / 38.30 ms` (`+3.06`) | **`35.27 / 37.91 ms` (`+2.64`)** | `36.33 / 37.85 ms` (`0.95/s`) | **惩罚 `-56.9%`** |
| **`conc=56` 交接态吞吐 / 步 p90** | `1,366.3 tok/s` / `129.6 ms` | `1,475.3` / `110.8 ms` | **`1,477.1 tok/s` / `106.9 ms`** | `1,492.7` / `103.0 ms` | **`+8.1%` / `-17.5%`** |

### 1.3 为什么还要移植 `_NixlWarmPullThread`（预期再降 `~1.0–1.5 ms/tok`）？
- 目前 `hg17_mid` 仍由**模型主线程**在 `start_load_kv` 同步发起首片 `make_prepped_xfer + transfer`，且后续分片只能在每 `~42 ms` 一次的 `_post_warm_slack` 中投递；因此一旦把分片缩到 `FRAME_CHUNK=64`（`hg17_paced`），交接吞吐就会从 `1.40 req/s` 跌至 `0.95 req/s`。
- 引入 `_NixlWarmPullThread` 后：① 模型主线程从毫秒级 `make_prepped_xfer / transfer / check_xfer_state` 降为 `~20 µs` 入队；② 后台线程每 `0.5–1 ms` 即可连续补发下一个极小分片（如 `FRAME_CHUNK=32~64, MAX_INFLIGHT=2~3`），从而**在不降低 `1.40 req/s` 交接吞吐的前提下把 NVLink 突发粒度也压到最小**。

---

## 2. 集群与资产当前状态（截至 2026-11-19 03:52）

### 2.1 新 64 卡集群（全部空闲，专供 `hg17` 探针与后续 `5P3D UKV` 压测）
- **8 台节点（已引导 `36022` SSH 与互信）**：
  - 4 卡/机 task (`8b1d89f6a1cfaa4801a1e5dc2d8722f5`)：`28.12.25.88`, `28.12.130.121`, `28.12.129.189`, `28.12.24.101`
  - 4 个单节点 task：`28.12.131.87`, `28.12.25.175`, `28.12.25.81`, `28.12.128.166`
- **注意路径差异**：`28.12.25.88` 组 4 台目前**只有** `trees/hg16`（及 `hg17` 在 `28.12.25.88` + `28.12.130.121`），`venv_hk0118` 全部 8 台已就绪，跑 64 卡前需把定型后的 `hg17` 树同步至全部 8 台。

### 2.2 老 64 卡集群 `GROUP_S`（头节点 `28.12.27.89`）正在后台跑 `5P3D HiSparse`
- **任务**：`/dockerdata/ukv3m/agentx_repro/runs12n/run_hs_wm08_nostore_p320_p384.sh`（输出至 `runs12n/main_formal/nixl_5p3d_hs_wm08_nostore_p320_p384_20261119/`）
- **`P320` 已跑完（`rc=0`，`0` 错，`0` 抢占）**：初步摘要 `[900, 1800)s` 输出吞吐 **`3,704.72 tok/s`**（相比 `P256` 的 `4,053.2` 出现倒退，且低于 `5P3D UKV hg16` 的 `3,884.5 tok/s`），全窗完成 `6,852` 条（`hg16` 为 `7,732` 条）；三窗口 JSON 已生成（`summary_B8m_5p3d_hs_wm08_nostore_nixl_p320_skip{900,300,0}.json`）。
- **`P384` 正在运行中**（`03:36` 启动），**勿扰该集群**，下一 Session 直接检查其结束结果即可。

---

## 3. 下一 Session 精确执行步骤（接力施工手册）

### Step 1：把 `_NixlWarmPullThread` 移植进 `/dockerdata/wt-ukv-hg`
- **参考源实现**：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p9hostopt/vllm/distributed/kv_transfer/kv_connector/v1/nixl/{base_worker.py, pull_worker.py}`（以及 `metadata.py` / `connector.py` 中对应清理/取消调用）。
- **必须注意的 DSv4 专属兼容点（关键！）**：
  1. `wt-ukv-hg` 支持 `P2-Import v3` 的 **`c4a_must_wait` 延迟拉取机制**（`pull_worker.py:1141-1285`，当 `c4a_swap_pending=True` 且共享内存标志未就绪时，暂不能提交 `c4a_pieces`）。移植时：
     - **方案 A（最稳妥）**：当 `not c4a_must_wait`（`4P4D` 及 `5P3D` 直连轨全部属于此类，及大部分已交换完成的导入轨）走 `_bg_warm_pull.submit_pieces(req_id, bg_pieces)`；仅当 `c4a_must_wait=True` 时，可等 `_drain_ready_c4a_swap_reads` 就绪后再调用 `self._bg_warm_pull.submit_pieces(req_id, c4a_pieces)`（或保留原 `_pending_c4a_swap_reads` 由 `host_slack` 唤醒后转交 `_bg_warm_pull`），切勿在 C4A swap 未完成前就读取 `partial` 块！
  2. **`_nixl_lock = threading.RLock()` 全覆盖**：除 `_NixlWarmPullThread` 与 `pull_worker.py` 外，需把 `base_worker.py` 中**所有**多线程可能并发触碰的 `self.nixl_wrapper.*` 调用（握手线程 `add_remote_agent` / `prep_xfer_dlist`、主线程 `get_new_notifs` / `check_xfer_state` / `send_notif` / `release_xfer_handle`）全部用 `with self._nixl_lock:` 保护，避免 `ucp_worker_arm` 并发段错误。
  3. **`_resolve_enable_prog_thread`**：参考 `p9hostopt` `base_worker.py:293`，当 `UNIFIED_KV_NIXL_BG_PULL_THREAD=1` 时保持 `enable_prog_thread=True`（`num_threads=4`）与 `torch.cuda.set_device(device_id)` 绑定。

### Step 2：单测与 `96K` 交接探针验证
1. **单测门禁**：运行 `test_d_host_swap.py`、`test_c4a_cow_privatize.py`、`test_zero_token_p2_import.py`、`test_v1_sharded_rejection_sampler.py`，确保 100% PASS（覆盖 `c4a_must_wait` 与 `bg_warm_pull` 交互）。
2. **同步到 `hg17` 并跑 `96K` 探针**：
   - 将修改同步至 `28.12.25.88` 和 `28.12.130.121` 的 `trees/hg17/`；
   - 使用 `probe_handoff_itl_96k.py` 测试两档后台线程配置：
     - `UNIFIED_KV_NIXL_BG_PULL_THREAD=1 UNIFIED_KV_WARM_FRAME_CHUNK=64 UNIFIED_KV_WARM_READ_CHUNK=1024 UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=2`
     - `UNIFIED_KV_NIXL_BG_PULL_THREAD=1 UNIFIED_KV_WARM_FRAME_CHUNK=32 UNIFIED_KV_WARM_READ_CHUNK=512 UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=2`
   - 核验 `conc=56` 下是否能在保持 `handoff_rate >= 1.40 req/s` 的同时把 `HANDOFF ITL` 从 `37.91 ms` 进一步压进 `<= 36.8 ms`（接近 `35.2 ms` 静默下界）。

### Step 3：提交 `hg17` 并执行 64 卡 `5P3D UKV (P320 / P384)` 全量压测
- 探针达标后，在 `/dockerdata/wt-ukv-hg` 提交为正式 commit，将 `hg17` 树同步至新 64 卡集群全部 8 台节点；
- 按 `BASELINE_NIXL_SPEC` 对齐配置跑 `5P3D UKV hg17`（`P320` 与 `P384`，`1800s + 600s`），并与 `28.12.27.89` 跑出的 `5P3D HiSparse (wm08+nostore) P320/P384` 三窗口结果汇总对比。
