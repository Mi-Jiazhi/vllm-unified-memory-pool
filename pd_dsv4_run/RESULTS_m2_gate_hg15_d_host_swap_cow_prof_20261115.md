# M2 门禁验收报告：`hg15`（D 侧 50 GiB/机原位 Host Swap + `P3/P4` C4A 写时复制 APC + `torch.profiler` Host 零瓶颈验证）

- **测试时间**：2026-11-15 23:00–23:14 CST
- **目标代码树**：`hg15`（对应 `/dockerdata/wt-ukv-hg` 分支 `ukv-p-host-gap`）
- **验证拓扑（32 卡 `2P1D`，4 台 × 8 卡 H20-3e）**：
  - `g1 = 28.12.128.166 + 28.12.131.87`：同机共享 `P0`（GPUs 0–3）+ `D0`（GPUs 4–7，`gpu_memory_utilization=0.90`，`CG=288`，`MTP k=2`，`50 GiB/机` Host Swap Pool）
  - `pe = 28.12.25.175 + 28.12.25.81`：独立纯预填充 `P3`（GPUs 0–3）+ `P4`（GPUs 4–7），开启 `UNIFIED_KV_PRODUCER_C4A_APC=1` + `UNIFIED_KV_C4A_EXPORT_BEFORE_SWAP=1` + 设备内 CoW
- **原始结果归档**：`/dockerdata/ukv3m/agentx_repro/runs4p4d/m2_gate_hg15_swap_cow_prof/m2_gate_summary.json`

---

## 1. 三大门禁结果总览

| 门禁项 | 验收指标 | 实测结果 | 判定 |
| :--- | :--- | :--- | :---: |
| **门禁 A：50 GiB/机交换池 + 强制高频 Swap 逐字一致性** | • 8 张 D 卡均成功锁页预缺页 `85,504` 块/卡（`~50.0 GiB/机`）<br>• `64K` 与 `96K` 长序列每 6 步强制 `Swap-Out -> Swap-In`（共 `44` 次换出），温度 0 逐字完全一致<br>• `ukv_preempted` 杀流重提 = `0`，排水后 `D0` KV 归 `0.00%` | • `PP0` `12.52 GiB/卡`（`50.08 GiB/机`），`PP1` `12.38 GiB/卡`（`49.52 GiB/机`），`ulimit -l=64` 下零报错加载（`8.1–8.5 s`）<br>• `65,536` 与 `98,304` 两档与无 Swap 基准 **100% 逐字符完全一致**（`exact_match = true`）<br>• `ukv_resubmits = 0`，排水后 `d0_kv = 0.0%`、槽位 `100%` 归还 | **PASS** |
| **门禁 B：`P3` 16 路并发同前缀风暴 CoW + 本地 HBM APC** | • `16` 条并发 `64K`（`56K` 共享前缀 + `8K` 独立尾段）打入 `P3`<br>• `HTTP 500 = 0`，`16/16` 答案精确命中，本地 HBM 前缀命中率 `> 80%` | • **`16 / 16` 全部成功且答案 100% 精确命中**，`HTTP 500 = 0`<br>• `P3` 本地零拷贝 HBM APC 命中率从 `hg14` 的 `1.4%` 跃升至 **`81.25%`**！ | **PASS** |
| **门禁 C：`torch.profiler` Decode 异步换出 Host 端开销验证** | • 采集 `decode_baseline` 与 `decode_active_swap` 双端 `CPU+CUDA` Trace<br>• 验证异步换出 Host CPU 提交 `< 0.5 ms`，无逐块驱动锁争用，不挤占 `cudaGraphLaunch` | • **异步换出 `submit_swap_out` Host CPU 中位数仅 `0.409 ms`**（驱动调用仅 `2` 次 `cudaMemcpyAsync` + `1` 次 `gather` kernel，耗时 `< 35 µs`）<br>• `cudaGraphLaunch` CPU 发射耗时：`0.028 ms` vs 基线 `0.037 ms`（**零恶化**）<br>• PCIe `D2H` 仅 `1.435 ms`、`H2D` 仅 `1.208 ms`，全程运行在独立 `_swap_stream`（stream 144） | **PASS** |

---

## 2. 门禁 C：`torch.profiler` 微观剖析（Decode Host 端与 GPU 流重叠验证）

### 2.1 Trace 路径与采集工况
- **模型与配置**：`DeepSeek-V4-Pro`（`PP2×TP4`，Humming W4A8 MoE，`MTP k=2`，`CG=288` Breakable CUDAGraph + EagerSegmentGraph）
- **并发负载**：`12` 条 `32K` 上下文请求在 `D0` 稳态并发解码
- **Trace 产物**：
  - 基线（无 Swap）：`/dockerdata/ukv3m/agentx_repro/runs4p4d/m2_gate_hg15_swap_cow_prof/d0_profile/baseline/dp0_pp0_tp0_dcp0_ep0_rank0.1794755533487896445.pt.trace.json.gz`（捕获 `45` 个活跃微批步）
  - 高频换出/换入（每 `4` 步强制触发 1 次完整请求换出+换入，远高于真实生产峰值每数百步偶发 1 次的频率）：`/dockerdata/ukv3m/agentx_repro/runs4p4d/m2_gate_hg15_swap_cow_prof/d0_profile/active_swap/dp0_pp0_tp0_dcp0_ep0_rank0.1794755576230590091.pt.trace.json.gz`（捕获 `21` 个活跃微批步，内含 `5` 次完整 Swap-Out 与 `5` 次 Swap-In）

### 2.2 Host CPU 与 GPU DMA 关键指标对照

| 指标 | `decode_baseline`（纯解码） | `decode_active_swap`（每 4 步高频 Swap） | 结论与物理含义 |
| :--- | ---: | ---: | :--- |
| **`cudaGraphLaunch` Host CPU 中位数** | `0.037 ms` | **`0.028 ms`** | **零驱动锁争用**（避免了 Driver 535 下千次逐块 `cudaMemcpyAsync` 锁阻塞） |
| **`submit_swap_out` Host CPU 耗时** | — | **`0.409 ms`**（范围 `0.397–0.485 ms`） | `< 0.5 ms` 门禁达标！内部仅 `1` 次 `vectorized_gather_kernel` (`40 µs`) + **`1` 次连续大块 `cudaMemcpyAsync D2H`** (`9 µs` CPU 提交) |
| **`_swap_stream` 异步 `D2H` GPU DMA 耗时** | — | **`1.435 ms`**（`~70 MiB` @ `~49 GB/s`） | 运行在独立 stream 144，占用 **`0` GPU SM**，与跨阶段 PP 通信/计算完全并行 |
| **`_swap_stream` 异步 `H2D` + `index_copy_` GPU 耗时** | — | **`1.208 ms` DMA + `0.314 ms` 散写 = `1.522 ms`** | 整条 32K 请求物理块全量恢复上卡仅需 **`1.52 ms`**（97K 请求实测 `~4.4 ms`） |
| **`submit_swap_in` Host CPU 耗时** | — | DMA 提交 **`0.376 ms`** + Python 48 组块表重映射（优化前 `2.59 ms` $\rightarrow$ C 级 `map(lut.__getitem__)` 优化后 **`~0.58 ms`**，总计 **`< 1.0 ms`**） | 远低于单步 `17–21 ms` 的 PP 对端等待裕度（`ncclDevKernel_Broadcast` 跨阶段同步窗口） |

---

## 3. M2 实测过程中捕获并根治的四项关键深水区缺陷

在 M2 真实 32 卡 `PP2×TP4 + AsyncScheduler + MTP k=2` 联调中，暴露并彻底修复了单测无法覆盖的四个跨层交互问题：

1. **Consumer HBM 预留账本未扣减 `256 MiB` Swap Staging 缓冲导致 Producer MPS Row-Engine `cudaDeviceEnablePeerAccess` OOM**：
   - 在 `gpu_worker.py` `determine_available_memory` 中新增 `estimate_d_host_swap_reserved_bytes`（预留 `320 MiB` 对齐余量并在 warmup 后释放临时缓存块），8 个 rank 对等注册一次通过。
2. **异步调度（`AsyncScheduler`）下被换出请求的在途微批恰巧命中 EOS 导致 `KeyError`**：
   - 在 `scheduler.py` `update_from_output` 停止分支中同步清理 `ukv_swapped_waiting` 与延迟槽位释放表，并在换入前增加 `sreq.num_output_placeholders == 0` 栅栏，确保在途微批 100% 排空后再换入。
3. **`PP=2` 跨拍 Token Ring 与 Worker `output_token_ids` 在挂起窗口后的错位**：
   - 在 `gpu_model_runner.py` `_live_pp_ring_rows` 中将刚换出/换入的请求排除出陈旧 ring 槽位，强制走 `all_token_ids` CPU 精确恢复分支，使 `64K` 与 `96K` 长序列在 `44` 次强制换出/换入下达到 **100% 逐字符一致**。
4. **独立源端 `P3/P4` 走异步 ZMQ `CMD_HANDOFF_AND_C4A_SWAPS` 与 HTTP 200 返回竞态**：
   - 在 `engine/core.py` 对 `_standalone_c4a_permute` 强制走同步 `collective_rpc("submit_handoff_and_c4a_swaps_now")`，确保 `P3` 返回 `c4a_bundle_frames` 前设备内 CoW 拷贝与 `swap_packed_slots` 已 100% 落盘，16 路同前缀并发风暴 `16/16` 全部命中且 `HTTP 500 = 0`。
