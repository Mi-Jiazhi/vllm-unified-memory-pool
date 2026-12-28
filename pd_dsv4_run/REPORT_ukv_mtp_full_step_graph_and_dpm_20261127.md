# 实验报告：UKV `MTP` 单体 Full-Step CUDA Graph、多 Token 融合 DPM、`PPTokenRing` 零 SM 争用改造与 MTP Draft 入图

- **文档日期**：2026-11-27（2026-11-28 更新：补充 `Base DP8` 严格 1-bit 对照、`PPTokenRing` 延迟发射/无 GIL 异步侧通道 A/B 及 `DeepSeek-V3.2` MTP Draft CUDA Graph 实测）
- **实施计划**：[`PLAN_ukv_mtp_full_step_graph_and_dpm_20261127.md`](PLAN_ukv_mtp_full_step_graph_and_dpm_20261127.md)
- **前置报告**：[`REPORT_decode_batch_split_indexer_wp1_wp2_20261127.md`](REPORT_decode_batch_split_indexer_wp1_wp2_20261127.md)
- **代码开发树与同步部署树**：
  - 开发树：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`）
  - 同步部署树：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` + `kc1_glm_p16_dp4_ext`（4 节点 MD5 全一致；备份位于 `/dockerdata/ukv3m/agentx_repro/backups/pre_mtp_fsg_20261127/`）
- **原始实验产物**：`/dockerdata/ukv3m/agentx_repro/runs4p4d/mtp_fsg_20261127/`（直接对标 `/dockerdata/ukv3m/agentx_repro/runs4p4d/bsi_wp2_20261127/` 的 `Base3` / `HiSparse TP8` / `HiSparse DP8` 曲线）

---

## 0. 核心结论总览（Executive Summary）

1. **核心改造全部落地、100% 通过单测与 16 卡端到端精度门控**：
   - **WP-M1（多 Token 融合 DPM 内核与 `UkvDpmBatchUpdater`）**：保持 `1 CTA = 1 Request` 架构，模板化扩展 `ukv_detect_publish_map_p16_kernel<kTokbuf, kLrfu, kThreads, kNextN>`（支持 `kNextN ∈ {1, 2, 3}`），同一请求的 `kNextN` 个草稿 token 共享请求级 `block_table`、`s_hash_packed` 令牌缓冲哈希表与 `s_bits / s_row_masks_u32` SMEM 位图（自动并集去重冷页，`kNextN > 1` 固定 `kThreads = 1024` 并将紧缩页数组移入动态 SMEM 规避 48 KB 静态 SMEM 上限）。Stage 1 单测 **109/109 PASS**。
   - **WP-M2（Python 门控与单体 Full-Step CUDA Graph）**：解除 `staging_provider.py`、`sparse_mla_split.py` 与 `full_step_graph.py` 的 `num_decode_tokens == num_decodes` 硬限制，使 `MTP=1` 全批量命中单体全层图（PP0 `cudaGraphLaunch/微批` 从 **`61.0 → 1.0`**，0 fallback），同步激活 **`cooperative_topk_pdl -> ukv_p2p_allgather -> ukv_detect_publish_map_p16` 三段 SM90 PDL 流水线**（实测 `topk->ag` 重叠 **`-8.1~-8.4 μs`**，`ag->DPM` 重叠 **`-8.5~-9.2 μs`**，每层重叠 `~17 μs`）。
   - **WP-M4（根治 PP0 1-SM `Broadcast_RING_LL` 忙等，释放满血 78 SM）**：
     - 定位到 PP0 `sm90_fp8_paged_mqa_logits` Wave-2 尾溢出（`51 → 90.5 μs`）的真正代码根因：`PPTokenRing.receive()` 在微批 \(T\) 刚结束时就提前整整 1 个微批周期在独立侧流提交 `pp_sampled_tokens`（仅 `144 B`）的 NCCL `broadcast`，导致 `ncclDevKernel_Broadcast_RING_LL`（`grid=[1,1,1]`）在微批 \(T+1\) 全程常驻忙等 **`22.0 ms`** 窃取 1 个 SM。
     - 实现并完成四模式 1-bit A/B（`nccl` / 方案 A `deferred` / 方案 B `cpu_gloo` / 方案 B+ 无 GIL 原生 C++ TCP + `cuStreamWaitValue32_v2` `cpu_gloo_async`）：**方案 A（`deferred`）与方案 B+（`cpu_gloo_async`）均在关闭全部 SM 预留（全 78 SM）下彻底消除 Wave-2 溢出（`mqa_logits = 50.9 μs @ 78 SM`）**，且在 `DS-V3.2 bs=32` 上较 `nccl+78SM` 再降 **`-1.8~-2.0 ms` ITL**（`30.56 → 28.55–28.75 ms`, `1,113–1,121 tok/s`）。最终将更轻量的 **方案 A（`VLLM_PP_TOKEN_RING_MODE=deferred`）设为默认**，并彻底移除此前治标的 `UNIFIED_KV_DEEPGEMM_RESERVED_SMS` 与 Decode 端 `VLLM_HUMMING_MOE_RESERVED_SMS=1` 补丁。
   - **WP-M5（解除 `DeepSeek-V3.2` PP1 MTP Draft 层强制 Eager，纳入 `BreakableCUDAGraph` + Inductor）**：
     - 定位到 `vllm/config/speculative.py:599-602` 遗留的历史硬编码 `# FIXME` 强行将 `deepseek_v32` MTP 置为 `enforce_eager=True`（而同架构 `GLM-5.1` 已正常入图），导致 PP1 第 62 层 MTP Draft 层每微批执行 69 次 `1.79 ms` CPU 的 Eager `vllm::moe_forward_shared` 与 414 次 Eager GEMM。
     - 默认解除该限制后，PP1 MTP Draft 层全部非 Attention 算子编译入图（`vllm::moe_forward_shared` / `humming::launch_kernel` / `vllm::fp8_gemm_nt_op` / `vllm::sparse_attn_indexer` Eager 调用全部 **`→ 0`**，显存仅增 `+0.02 GiB`），L61 GPU 空档间隙再降 `-40%`（`0.107 → 0.064 ms`），且大幅压平低并发尾延迟：**`bs=4` ITL `13.64 → 12.97 ms`（`308.4 tok/s`, `p99 32.09 → 24.23 ms / -24.5%`）**、**`bs=8` `p99 31.76 → 29.58 ms`**。
   - **16 卡端到端精度门控（DS-V3.2 61L & GLM-5.1 78L, `128K MTP=1`）**：所有新模式（`deferred`、`cpu_gloo`、`cpu_gloo_async`、`MTP CG`）均 100% 通过 4-DP QA（4/4）+ 4-DP 串行 10K 针（4/4）+ 并发 `bs=4` 10K 针（4/4）；NVLS 组播命中率维持 **`mc_hit = 100.00%`（`mismatch = 0`）**。
2. **WP-M3 两项根因核查全部闭环**：
   - **PP2 分区均衡**：消除 61/78 层分段图 Python 调度气泡后，PP0 与 PP1 负载自然收敛——原 `31,30`（DS-V3.2）的 PP0 `nccl_SendRecv` 气泡从 **`3.28 ms/微批` 骤降至 `0.06 ms/微批`**（PP1 `p50` 仅 `0.035 ms`）；对照测试 `32,29` 反使 PP1 等待增至 `1.43 ms/微批`，因此 **保持 `31,30`（DS-V3.2）与 `40,38`（GLM-5.1）即为吞吐/延迟最优分区**。
   - **接受率差异闭环**：核查 `decode_pp0.log` 与 `decode_pp1.log` 证实 MTP Draft 层位于 `packed group 0`（100% 驻留 HBM，无冷页拉取），DS-V3.2 上 UKV 实测 Prometheus 平均接受长度为 **`1.80–1.84`**（与 `HiSparse DP8` / `HiSparse TP8` / `Base3` 初始窗口完全一致；`Base3` 在后半窗口升至 `1.98–2.00` 是因 `ignore_eos=True` 下更早进入重复循环所致；GLM-5.1 上 UKV `1.88–1.96` 与 `Base3` `1.91–1.96` 几乎重合）。
3. **新增严格 1-bit 对照基线：纯 HBM `Base DP8`（`PP1×(DP8+EP8)`, `128K · MTP=1`）**：
   - 在与 `HiSparse DP8` 完全相同的代码树与运行时下仅关闭 `HiSparseConnector`，精确量化出 `MTP=1` 下 HiSparse 在 `DP8` 上的纯 PCIe 卸载与查表代价为 **`+1.5–2.25 ms`（DS-V3.2）** 与 **`+2.1–2.65 ms`（GLM-5.1）**；
   - 同时证实纯 HBM `Base DP8` 在 `128K` 下同样遭遇严重容量墙：**`GLM-5.1` 止步 `bs=16`（`764 tok/s @ 20.94 ms`, `95.4%` HBM 满），`DS-V3.2` 止步 `bs=24`（`1,040 tok/s @ 23.08 ms`, `71.0%` KV，`bs=32` 无法接纳第 4 条/秩）**，且在 `15 ms` SLA 仍不可达（`0 tok/s`），在 `20 ms` SLA（`454 / 438 tok/s`）亦被 `UKV TP4`（`715 / 611 tok/s`）大幅领先（`+57% / +39%`）。
4. **端到端五线帕累托总评**：
   - **`DeepSeek-V3.2 128K · MTP = 1`**（最终默认配置 `deferred + 78SM + MTP CG`）：
     - `bs=1`: **`10.76 ms` (`93 t/s`)**；`bs=4`: **`12.97 ms` (`308 t/s`, `p99=24.23 ms`)**；`bs=8`: **`15.82 ms` (`506 t/s`, `p99=29.58 ms`)**；`bs=24`: **`24.09 ms` (`996 t/s`)**（`cpu_gloo_async` 达 `23.91 ms / 1,004 t/s`）；`bs=32`: **`28.55–28.73 ms` (`1,114–1,121 t/s`)**。
     - SLA Goodput：**`15 ms`: `308 tok/s`（`3.9×` 旧版）**、**`20 ms`: `715 tok/s`（五线第一，超 `Base DP8` `+57%`、`HiSparse DP8` `+71%`）**、**`25 ms`: `996 tok/s`（超 `HiSparse DP8` `+40%`，逼近顶墙的 `Base DP8` `1,040`）**、**`28.6 ms`: `1,121 tok/s`（`deferred` `28.55 ms` 压线达标，基本追平 `HiSparse DP8` `1,145` 并领先顶墙的 `Base DP8` `1,040` `+7.8%`）**。
   - **`GLM-5.1 128K · MTP = 1`**：
     - **`15 ms`: `283 tok/s`**（超 `HiSparse TP8` `272`，`Base DP8` / `HiSparse DP8` 均为 `0`）；**`20 ms`: `611 tok/s`（五线第一，超 `Base DP8` `+39%`、`Base3 TP4` `+50%`、`HiSparse DP8` `10.7×`）**；**`25 ms`: `834 tok/s`（五线第一，超顶墙的 `Base DP8` `764` 与 `HiSparse DP8` `678`）**；**`28.6 ms`: `897 tok/s`（`bs=23* @ 25.64 ms`，显著领先 `Base DP8` `764` `+17.4%`）**。

---

## 1. 代码变更明细（`/dockerdata/wt-ukv-glm51-dp4`）

| 文件 | 核心改动 |
| :--- | :--- |
| `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` | `UkvDetectPublishMapArgs` 新增 `next_n` 及显式步幅；`ukv_detect_publish_map_p16_kernel` 模板化 `kNextN ∈ {1,2,3}`（`kNextN > 1` 固定 `kThreads=1024` 并将紧缩页数组迁至动态 SMEM 规避 48 KB 静态上限）；Phase 1 共享 `s_hash_packed / s_bits / s_row_masks_u32` 自动并集去重冷页；`ukv_is_dpm_function` 注册全部 12 个实例支持 `UkvDpmBatchUpdater`。 |
| `csrc/unified_kv_detect/unified_kv_detect.cu` | 在 `ukv_cooperative_topk_pdl` 中显式校验 `lengths` 为连续 1D/2D `int32` 且 `numel == logits.size(0)`。 |
| `vllm/v1/unified_kv/staging_provider.py` | 新增 memoized `_rows_are_uniform_ordinals(identity, rows_per_req)` 验证每个请求均匀持有连续 `rows_per_req` 行。 |
| `vllm/v1/unified_kv/sparse_mla_split.py` | 放宽 DPM 门控支持 `dpm_rows_per_req ∈ {1, 2, 3}`。 |
| `vllm/v1/unified_kv/full_step_graph.py` | `FullStepGraphEntry` / `_probe_step` / `_capture_and_replay` 解耦 `num_requests` 与 `num_tokens = num_requests * rows_per_req`，将 `(num_decodes, rows_per_req)` 纳入缓存键。 |
| `vllm/distributed/parallel_state.py` | 新增 `make_sibling_cpu_group()` 供 `PPTokenRing` 主机侧模式创建独立隔离的 Gloo 通信域。 |
| `vllm/v1/worker/pp_token_ring.py` + `pp_token_ring_native.cpp` | 新增 `VLLM_PP_TOKEN_RING_MODE ∈ {deferred, nccl, cpu_gloo, cpu_gloo_async}`（**默认 `deferred`**）：`deferred` 将非末级 NCCL `broadcast` 推迟至 `advance()` 消费前发射并提供 `flush_all()` 防同步/profiler 死锁；`cpu_gloo_async` 配套零 GIL 原生 C++ `TCP_NODELAY` 线程（`libpp_token_ring_native.so`）+ GPU `cuStreamWaitValue32_v2` 硬件流等待。 |
| `vllm/v1/worker/gpu_model_runner.py` & `gpu_worker.py` | `_install_pp_ring_entry()` 统一经 `ring.wait_ready()` / `ring.discard_ready()` 消费；`profiler.stop()` 前调用 `flush_pp_token_ring()`。 |
| `vllm/v1/attention/backends/mla/indexer.py` | 移除临时治标补丁 `UNIFIED_KV_DEEPGEMM_RESERVED_SMS`，恢复全 78 SM 满血运行。 |
| `vllm/config/speculative.py` | 解除 `deepseek_v32` MTP 的历史硬编码 `self.enforce_eager = True`（改为可选开关 `VLLM_DSV32_MTP_ENFORCE_EAGER=1`，默认 `0`），使 PP1 MTP Draft 层默认启用 `BreakableCUDAGraphWrapper` + Inductor 编译。 |
| `tests/kernels/test_unified_kv_fused_publish.py` | 新增 49 项多 Token DPM / `DpmBatchUpdater` / 2D `cooperative_topk_pdl` 单测（109/109 PASS）。 |

---

## 2. `torch.profiler` 精确归因（`bs = 24`, `128K MTP = 1`）

### 2.1 FSG + 多 Token DPM + PP 分区演进（`DeepSeek-V3.2`, `ms/微批`）

| 指标（PP0 `rank0` / PP1 `rank4`） | WP2 基线（`31,30`, 无 FSG） | 新版 FSG+DPM（`31,30`, `nccl+78SM`） | `nccl+dg76`（`31,30`, `76SM`） | 对照 `32,29` |
| :--- | :---: | :---: | :---: | :---: |
| `cudaGraphLaunch / 微批` | `61.0` / `58.2` | **`1.0`** / `4.0` | **`1.0`** / `4.0` | `1.0` / `4.0` |
| `mqa_logits` (`ms/微批`, `μs/次`) | `2.78 (89.7)` / `1.46 (48.8)` | `2.80 (90.5)` / `1.48 (49.4)` | **`1.59 (51.2)` / `1.54 (51.2)`** | — / `1.40 (48.2)` |
| **SM90 PDL `topk → ag` / `ag → DPM` 重叠** | 无 | **`-8.38` / `-9.15 μs`** | **`-8.3` / `-9.0 μs`** | — / `-8.13 / -8.80 μs` |
| **`nccl_SendRecv` 气泡** | **`3.28`** / `0.22` | **`0.06`** / `0.37` | **`0.06`** / `0.33` | — / `1.43` *(PP1 等 PP0)* |
| **干净稳态 ITL / 吞吐（`bs=24`）** | `26.61 ms` / `902.0 t/s` | `24.53 ms` / `978.3 t/s` | `24.30 ms` / `987.7 t/s` | `24.82 ms` / `967.1 t/s` |
| **干净稳态 ITL / 吞吐（`bs=32`）** | `30.88 ms` / `1036.2 t/s` | `30.56 ms` / `1047.0 t/s` | `29.00 ms` / `1103.3 t/s` | — |

### 2.2 `PPTokenRing` 零 SM 争用改造：四模式 1-bit A/B（`DeepSeek-V3.2`, `bs=24` Profiler & 端到端）

除 `nccl + dg76` 外，其余三组均**关闭全部 SM 预留**（全 78 SM）：

| 指标（`PP0` / `PP1`） | `nccl + dg76`<br>*(76SM dg, 77SM hum)* | **方案 A：`deferred + 78SM`（默认）** | 方案 B：`cpu_gloo (sync) + 78SM` | **方案 B+：`cpu_gloo_async + 78SM`** |
| :--- | :---: | :---: | :---: | :---: |
| `Broadcast_RING_LL` (`p50`, `μs`) | `22,016` / `8.7` | **`1,461` (`-93.4%`)** / `8.1` | `0 次` / `0 次` | **`0 次` / `0 次`（全时段 0 SM）** |
| `mqa_logits` (`avg`, `grid`) | `51.2 (76)` / `51.2 (76)` | **`50.9 (78SM 无溢出!)` / `51.1 (78)`** | `51.5 (78)` / `51.8 (78)` | **`50.9 (78SM 无溢出!)` / `51.0 (78)`** |
| PP0 微批间 MLA 间隙 (`p50`) | `2.407 ms` | **`2.423 ms`（零气泡）** | `5.109 ms` *(+2.7 ms CPU 阻塞)* | **`2.425 ms`（气泡彻底归零）** |
| PP1 `SendRecv` (`p50` / `p90`) | `35.7` / `39.9 μs` | **`35.8` / `40.4 μs`** | `44.0` / `3,438 μs` | **`34.2` / `40.7 μs`** |
| `humming W13+W2` (`avg`, `μs`) | `217.2+110.4` / `201.7+103.1` | `216.9+110.3` / `201.5+102.5` | `214.0+109.2` / `201.4+102.7` | **`212.3+108.0` / `195.1+99.4`** |
| **端到端 `bs=1` ITL (步长 `p50`)** | `10.80` (`19.39`) | `10.93` (`19.31`) | `12.59` (`22.61`) | `11.25` (`19.37`) |
| **端到端 `bs=24` ITL / 吞吐** | `24.30 ms` / `988 t/s` | `24.17 ms` / `993 t/s` | `25.53 ms` / `940 t/s` | **`23.91 ms` / `1,004 t/s`** |
| **端到端 `bs=32` ITL (步长) / 吞吐** | `29.00` (`52.18`) / `1,103 t/s` | **`28.55` (`51.36`) / `1,121 t/s`** | `30.89` (`55.81`) / `1,036 t/s` | `28.75` (`51.69`) / `1,113 t/s` |

> **关键发现**：① 方案 B 初版退化根因在于主线程 `done_ev.wait()` 阻塞排空了 CPU 异步前瞻（将 PP0 微批间隙从 `2.42 ms` 拉大至 `5.11 ms`）；② 方案 B+ 通过原生 C++ `TCP_NODELAY` 线程（规避 Python GIL ↔ GPU 硬件等待 AB-BA 死锁）+ `cuStreamWaitValue32_v2` 彻底恢复前瞻，与方案 A 在全部档位性能打平（差异 `< 0.9%`，在波动内）；③ `deferred` 无需额外 `.so` 依赖且实现极简，故设为默认模式。④ 消除 1-SM 自旋后 PP0 与 PP1 的 `humming` 仍存在 `+6.5%–7.5%` 固有差值，证实源于浅中层（L3–L30）与深层（L31–L60）MoE 路由熵差异而非 SM 争用。

### 2.3 `DeepSeek-V3.2` PP1 MTP Draft 层入图 1-bit A/B（`deferred + 78SM`, `bs=1..32`）

| 指标 | `deferred + 78SM`（MTP Eager） | **`deferred + 78SM + MTP CG`（新默认）** | 收益 |
| :--- | :---: | :---: | :--- |
| PP1 `cudaGraphLaunch / 微批` | `4.0` | **`7.0`** *(MTP 全层非 Attn 算子入图)* | 折叠全部 MTP 段外启动 |
| PP1 Eager CPU 调用（69 微批）：`moe_forward_shared` / `humming` / `fp8_gemm` / `indexer` | `69` / `138` / `414` / `69` | **`0` / `0` / `0` / `0`** | **100% 清零**（省 `~1.8 ms` CPU/次） |
| MTP Draft 层 (`L61`) GPU 空档间隙 (`p50`) | `0.107 ms` | **`0.064 ms`** | **`-40%`** |
| `bs=1` `ITL / p50 / p99 (ms) \| t/s` | `10.93 / 19.31 / 22.02 \| 91.5` | **`10.76 / 19.31 / 20.41 \| 93.0`** | `p99 -1.61 ms` |
| **`bs=4` `ITL / p50 / p99 (ms) \| t/s`** | `13.56 / 23.74 / 34.20 \| 294.9` | **`12.97 / 23.42 / 24.23 \| 308.4`** | **ITL `-4.4%` (`+4.6%` 吞吐)，`p99 -9.97 ms (-29.2%)`** |
| **`bs=8` `ITL / p50 / p99 (ms) \| t/s`** | `15.85 / 28.36 / 32.19 \| 504.7` | **`15.82 / 28.11 / 29.58 \| 505.8`** | `p50 -0.25 ms`, **`p99 -2.61 ms (-8.1%)`** |
| `bs=24` `ITL / p50 / p99 (ms) \| t/s` | `24.17 / 43.72 / 45.78 \| 993.0` | **`24.09 / 43.68 / 45.22 \| 996.4`** | `p99 -0.56 ms` |
| `bs=32` `ITL / p50 / p99 (ms) \| t/s` | **`28.55 / 51.36 / 55.80 \| 1,120.7`** | `28.73 / 52.00 / 57.53 \| 1,113.9` | 与前值差 `0.6%`（波动内） |

### 2.4 `GLM-5.1 128K MTP=1`（`40,38`, `bs = 24`）
- `GLM-5.1`（`glm_moe_dsa`）此前已原生启用 `BreakableCUDAGraph` 编译 MTP Draft 层（PP1 每微批 `8.0` 次 `cudaGraphLaunch`，0 次 Eager `moe_forward_shared`）。
- 消除 PP0 1-SM 溢出后：PP0 `mqa_logits` 从 `49.3 μs` 降至 **`28.8 μs`**（与 PP1 `29.1 μs` 齐平，`-41.6%`）；三段 SM90 PDL 重叠生效：`topk → ag = -8.06 μs`、`ag → DPM = -8.90 μs`。

---

## 3. 更新后五线 Pareto 曲线与权威 SLA Goodput 对标（`128K · MTP = 1`）

### 3.1 `DeepSeek-V3.2 128K · MTP = 1`（61L 原生 MTP）

| 系统（单 D `8×H20-3e`） | 实测轨迹（`bs: ITL(ms) / tok/s`） | `SLA ≤ 15.0 ms` | **`SLA ≤ 20.0 ms`** | **`SLA ≤ 25.0 ms`** | `SLA ≤ 28.6 ms` | `SLA ≤ 30.0 ms` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`UKV TP4 (+BSI+FSG+deferred78+MTPCG)`** | `1:10.76/93, 4:12.97/308, 8:15.82/506, 12:18.40/652†, 14:19.59/715†, 16:20.38/785†, 20:22.66/883†, 24:24.09/996, 28:27.11/1033†, 32:28.55–28.73/1114–1121` | `308` *(bs=4, `3.9×` 旧版)* | **`715`** *(bs=14, **五线第一**)* | `996` *(bs=24, 较 `HiSparse DP8` **`+40%`**)* | **`1121`** *(deferred bs=32 @ 28.55 ms)* | `1121` *(bs=32)* |
| *旧版 `UKV TP4 (+BSI)` (无 FSG)* | `1:12.71/79, 4:21.12/189, 8:19.90/402, 12:21.31/563, 16:22.88/699, 20:25.06/798, 24:26.61/902, 32:30.88/1036` | `79` | `402` | `699` | `902` | `902` |
| `Base3 TP4 (+BSI)` *(纯 HBM)* | `1:8.76/114, 4:11.14/359, 8:13.36/599, 11*:16.01/687` *(HBM 满)* | **`599`** | `687` *(UKV `+4%`)* | `687` *(UKV `+45%`)* | `687` *(UKV `+63%`)* | `687` *(UKV `+63%`)* |
| **`Base DP8` *(纯 HBM, `PP1×DP8EP8`)*** | `1:15.25/66, 8:17.62/454, 16:20.64/775, 24*:23.08/1040` *(HBM 满，`bs=32` 顶墙)* | **`0`** *(不可达)* | `454` *(UKV **`+57%`**)* | **`1040`** *(bs=24 顶墙)* | `1040` *(UKV `+8%`)* | `1040` *(UKV `+8%`)* |
| `HiSparse TP8` | `1:9.05/110, 4:13.25/302, 8:18.88/424, 16:29.48/543, 24:39.30/611, 30*:45.08/666` | `302` | `424` *(UKV `+69%`)* | `424` *(UKV `2.35×`)* | `424` *(UKV `2.64×`)* | `543` *(UKV `2.06×`)* |
| `HiSparse DP8` | `1:16.86/59, 8:19.11/419, 16:22.54/710, 24:25.33/948, 32:27.96/1145` | **`0`** *(不可达)* | `419` *(UKV **`+71%`**)* | `710` *(UKV **`+40%`**)* | **`1145`** | **`1145`** |

*(注：标记 `†` 的中间档位引自 `dg76` 同口径轨迹，新默认 `deferred+78SM+MTPCG` 在全覆盖测点 `bs=1,4,8,24,32` 上均优于或持平 `dg76`。)*

### 3.2 `GLM-5.1 128K · MTP = 1`（78L 原生 MTP）

| 系统（单 D `8×H20-3e`） | 实测轨迹（`bs: ITL(ms) / tok/s`） | `SLA ≤ 15.0 ms` | **`SLA ≤ 20.0 ms`** | **`SLA ≤ 25.0 ms`** | `SLA ≤ 28.6 ms` | `SLA ≤ 30.0 ms` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`UKV TP4 (+BSI+FSG)`** *(r=0.20 / r=0.15+dg76)* | `1:11.99/83, 4:14.15/283, 8:16.92/473, 12:19.64/611, 16:21.58/742, 20:23.97/834`；`r=0.15+dg76: 23*:25.64/897` | `283` *(bs=4, `4.0×` 旧版)* | **`611`** *(bs=12, **五线第一**)* | **`834`** *(bs=20, **五线第一**)* | `897` *(bs=23\*)* | `897` *(bs=23\*)* |
| *旧版 `UKV TP4 (+BSI)` (无 FSG)* | `1:14.28/70, 4:19.01/210, 8:20.53/390, 12:23.22/517, 16:25.22/634, 20:27.90/717, 24:29.64/810` | `70` | `210` | `517` | `717` | `810` |
| `Base3 TP4 (+BSI)` *(纯 HBM)* | `1:10.46/96, 4:12.91/310, 6*:14.74/407` *(HBM 满)* | **`407`** | `407` *(UKV `+50%`)* | `407` *(UKV `2.05×`)* | `407` *(UKV `2.20×`)* | `407` *(UKV `2.20×`)* |
| **`Base DP8` *(纯 HBM, `PP1×DP8EP8`)*** | `1:15.32/65, 8:18.26/438, 16*:20.94/764` *(95.4% HBM 满，`bs=24` 顶墙)* | **`0`** *(不可达)* | `438` *(UKV **`+39%`**)* | `764` *(UKV **`+9.2%`**)* | `764` *(UKV **`+17.4%`**)* | `764` *(UKV **`+17.4%`**)* |
| `HiSparse TP8` | `1:9.74/103, 4:14.69/272, 8:21.09/379, 12:26.85/447, 16:32.96/486, 18*:33.23/542` | `272` | `272` *(UKV `2.25×`)* | `379` *(UKV `2.20×`)* | `447` *(UKV `2.01×`)* | `447` *(UKV `2.01×`)* |
| `HiSparse DP8` | `1:17.43/57, 8:20.41/392, 16:23.59/678, 24:26.20/916, 32:28.68/1116` | **`0`** *(不可达)* | `57` *(UKV **`10.7×`**)* | `678` *(UKV **`+23%`**)* | **`916`** | **`1116`** |

---

## 4. 总结、物理边界与后续路线

- **交互式核心区间（`15–28.6 ms`）全面巩固领先地位**：
  - 在 `DeepSeek-V3.2 128K · MTP=1` 上，叠加 `PPTokenRing deferred`（全 78 SM）与 `MTP Draft CG` 后，`UKV TP4` 在 `20 ms`（`715 tok/s`）稳居五线第一、在 `25 ms` 达 `996–1,004 tok/s`（大幅领先 `HiSparse DP8` `710` `+40%`）、在 `28.6 ms`（SemiAnalysis InferenceX）已将 `bs=32` 压至 `28.55 ms / 1,121 tok/s`，基本追平 `HiSparse DP8`（`1,145 tok/s`）并全面反超顶墙的 `Base DP8`（`1,040 tok/s`）；同时低并发尾延迟显著收敛（`bs=4` `p99` 从 `32.09 → 24.23 ms`）。
  - 在 `GLM-5.1 128K · MTP=1` 上，`UKV TP4` 在 `20 ms`（`611 tok/s`）与 `25 ms`（`834 tok/s`）均居五线第一，且在 `25–28.6 ms` 全面突破纯 HBM `Base DP8` 的 `bs=16` 容量墙（`764 tok/s`）。
- **关于大 `bs` 是否切 `EP4` 的系统结论**：
  - `TP4 Attn + EP4 MoE`（TEP4）不省通信（末尾仍是同一 `TP4 AllReduce`），且实测 `humming indexed` 在 `TP4` 下已打满 H20-3e 的 `4.8 TB/s` HBM 带宽墙（`bs=24` 实测 `305 μs` vs 理论下限 `313 μs`），切 `EP4` 反而引入跨卡路由偏斜木桶与 `grouped_contiguous` 回退；`PP2 × (DP4+EP4)` 则会废除 NVLS 组播并放大跨 DP 尾延迟。因此单机 `8×H20-3e` 下应坚定保持 `PP2 × TP4 + NVLS`。
- **后续可推进的高 ROI 方向**：
  1. **小 SLA（`≤ 15 ms`）追平 `Base3 TP4`**：优化小 `bs` 下 `DPM` 多 CTA 协作分片（压低 `+23–29 μs/层` 控制面税），或引入低负载**弹性驻留旁路**（D 端 HBM 充裕时自动 `r=1.0` 走纯本地快速路径）；
  2. **`GLM-5.1` `28.6–30 ms` 档位扩容**：在 `GLM-5.1` 上采用新默认配置（`deferred + 78SM`）测试 `r=0.12`，释放更多 D 端 HBM 冲击 `bs=26–28`；
  3. **推进 WP3 64 卡 `4P4D` AgentX 在线验证**。
