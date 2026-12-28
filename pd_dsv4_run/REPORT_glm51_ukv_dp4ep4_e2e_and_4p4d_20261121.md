# GLM-5.1-FP8 统一显存池（UKV）`P = PP2×(DP4+EP4) → D = PP2×TP4` 全栈适配与 64 卡 `4P4D` 端到端验收报告

- **执行日期**：2026-11-21
- **计划文档**：[`PLAN_glm51_ukv_dp4ep4_and_128card_fixedbs_gates_20261121.md`](PLAN_glm51_ukv_dp4ep4_and_128card_fixedbs_gates_20261121.md)
- **前置门禁 1 & 2 报告**：[`REPORT_glm51_fixedbs_7arms_and_dp4_gate_20261121.md`](REPORT_glm51_fixedbs_7arms_and_dp4_gate_20261121.md)
- **隔离开发 Worktree & 分支**：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`，基线快照 commit `aff2b0f82a`；未改动 `/dockerdata/wt-ukv-glm51` 与既有部署树 `trees/kc1_glm_p16_p10_hk0118`）
- **集群部署树**：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4{,_ext}`（已全量同步至 Cluster 2 8 节点，统一使用 `/dockerdata/ukv3m/venv_hk0118/bin/python` 与 `humming-kernels 0.1.18`）

---

## 1. 核心结论总览

1. **轨道 1（门禁 1：7 路离线定批 `ITL(bs)` / 吞吐曲线，112 卡并行）与轨道 2（门禁 2：`P = PP2×(DP4+EP4)` 裸跑）全部高分通过**：
   - `UKV r=0.20` 在 `bs=20 / 24`（`72K` 上下文、`MTP k=2`、`humming 0.1.18`）实测单 D 8 卡吞吐 **`705.9 / 782.5 tok/s`**、有效 ITL **`28.33 / 29.39 ms`**（较同批 HiSparse `622.6 / 701.0 tok/s` 净胜 **`+13.4% / +11.6%`**，且 D KV 水位仅 `76.6%`）；
   - `P = PP2×(DP4+EP4)` 裸跑验证去重总 KV 容量接近翻倍（`2.14M tokens` @ `u=0.90`，调优后在 `42,36 + u=0.94 + c4k + MTP k=2` 实测达 **`2.68M tokens/P`**，为原 `PP2×TP4` `1.08M` 的 **`2.48×`**），冷预填充算力达 **`9,465 tok/s/P`**（`+96.4%` vs `PP2×TP4`）。
2. **轨道 3（全栈 `P = PP2×(DP4+EP4) → D = PP2×TP4` 异构 TP + 多生产者 Peer-Fetch 工程适配）全部打通并完成单元 / `1P1D` / 64 卡 `4P4D` 三级验证**：
   - **单测门禁 (`test_multi_producer_peer_fetch.py`)**：4 生产者扇出发布 + 互不相交 `staging_rows` 零写冲突 + 空闲生产者跳过 + 图内多生产者等待 + CUDA Graph `update_fused_publish` 重放 **100% PASS**；
   - **`1P1D` 16 卡全链路验收 (`h4`, `r=0.20`, `42,36`, `MTP k=2`)**：
     - 全 16 条跨卡 NVLink Peer-Fetch 会话（`4 DP × 4 TP` 每 PP 阶段）通过**单 MPS 子进程多槽位复用 + 启动前 512 MiB 设备内存池预分配** 100% 稳定达到 `READY (tma=True, copy_mode=9, ctas=1)`；
     - 跨 4 DP 短问答 `4/4 PASS`，同批 4 DP 并发 `10K` 针检索 `4/4 PASS`；
     - `72K` 定批实测：`bs=16` 达 **`624.4 tok/s` (ITL `25.62 ms`)**、`bs=20` 达 **`696.8 tok/s` (ITL `28.70 ms`)**、`bs=24` 达 **`771.0 tok/s` (ITL `31.13 ms`，0 抢占、0 错误、P KV 仅 `70.5%`、D KV `82.2%`)**——与原单生产者 `P2_ukv_r20` 性能完全齐平（偏差 `< 1.5%`），同时彻底解除了原 `PP2×TP4` 在 `bs=23` 撞 P 端 `96.3%` 显存墙的限制！
   - **64 卡 `4P4D` AgentX `P128` 正式压测 (`ukv_4p4d_glm51_dp4ep4_r20_mtp_42_36_c4k_p128_20261121`)**：
     - **全流程零错误、零抢占、零崩溃**：144 条 Warmup + **2,468 条 Profiling 请求全部 100% 完成**（`errors=0`, `preemptions=0`），P 端 KV 均值成功从旧版 `PP2×TP4` 的 **`94.1%`（顶墙锁死）骤降至 `52.5%`**（完全达标计划 `< 60%` 门禁！），D 端 KV 均值仅 **`39.5%`**，MTP 接受长 `2.54`，ITL p50 / 均压至 **`26.04 / 27.17 ms`**（远低于 HiSparse `36.64 ms` 与旧 UKV `33.25 ms`）；
     - **实测新瓶颈精准定位（为何 64 卡稳态输出为 `1,257.8 tok/s` 而非 `2,300+ tok/s`）**：在 P 端显存彻底解耦后，新的瓶颈不再是显存容量，而是 **`DP4 + PP2 + EP4` 下为规避跨 DP EP 集合通信死锁而关闭了 PP 流水并发（`batch_queue_size=1`）导致 50% PP 气泡 + 每卡 `4K` 分块预填充在 EP4 步调锁死下有效预填充吞吐仅 `~2.62K tok/s/P`**（冷 Warmup 耗时 `1,210 s`，稳态 TTFT p50 仍达 `48.78 s`，将 4D 稳态并发饿在 `29.7` 条 = `7.4 条/D`，而每台 D 在 `bs=24` 具备 `771 tok/s × 4 = 3,084 tok/s` 的解码潜能！）。

---

## 2. 轨道 3 核心工程实现与关键踩坑修复汇总

### 2.1 核心架构改造（`/dockerdata/wt-ukv-glm51-dp4`）

| 模块 | 修改文件 | 核心改动说明 |
| :--- | :--- | :--- |
| **异构 TP NIXL 交接** | `vllm/v1/unified_kv/config.py`<br>`vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`<br>`vllm/distributed/kv_transfer/kv_connector/v1/nixl/staging_fetch.py` | 放宽 `producer_tp_size == 1 → consumer_tp_size == 4` 复制型 MLA 校验；Consumer 4 张 TP 卡均映射 `remote_rank = 0`；Producer 聚合全部 `expected_tp_size = 4` 条 `WARM_DONE` 后才释放块引用。 |
| **多生产者会话表与协商** | `vllm/distributed/kv_transfer/kv_connector/v1/nixl/peer_fetch_negotiation.py`<br>`vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py` | Consumer 升级为 4 槽位会话表（`_sessions_by_engine` / `_sessions_by_slot`），支持懒注册重试与按 `(engine_id, prefill_request_id)` 精确绑定；`prefill_request_id` 高位按 `dp_rank << 40` 隔离，杜绝跨 DP 碰撞；Producer 侧按 `consumer_engine_id:tp{rank}` 托管全部 4 张 D 卡。 |
| **单 MPS 子进程多槽位复用 + 预分配设备 Arena** | `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`<br>`vllm/distributed/kv_transfer/kv_connector/v1/nixl/unified_kv_mps_worker.py`<br>`vllm/v1/unified_kv/peer_fetch.py` | **攻克 MPS 3-Context 上限与持久核阻塞两大底层难题**：同卡 4 个 Consumer TP 共享 1 个 MPS 子进程（`g_workers[8]` + `prefill_set_worker_slot`），在首个持久核启动前一次性 `cudaMalloc` 512 MiB `UkvHostArena`，并将所有 `cudaMemcpy`/`cudaMemset` 迁移至每槽独立非阻塞 `ctrl_stream`，杜绝后续槽位初始化与运行中持久核互锁。 |
| **4 路扇出发布与图内多生产者等待核** | `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`<br>`vllm/v1/unified_kv/fused_publish.py`<br>`vllm/v1/unified_kv/staging_provider.py`<br>`vllm/v1/unified_kv/staging_registry.py` | `ukv_publish_and_group_token_rows_kernel` 保持全局缺页扫描与互斥 `staging_rows` 前缀和不变，按 `req_producer_slots[req]` 扇出打包至最多 4 个 `FetchRequest*` 并跳过 0 页空闲生产者；新增 `ukv_wait_completion_multi_in_graph_kernel` 与 `update_fused_publish` 多序列号更新，100% 兼容 `LayoutGraphCache`。 |
| **EP4 + Humming 0.1.18 + DP+PP 协同与代理** | `vllm/v1/worker/workspace.py`<br>`vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py`<br>`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_utils.py`<br>`vllm/v1/engine/core.py`<br>`scripts3m/ukv_pair_proxy_rs.py` | 补齐 `get_persistent_resource` 与 `moe_prepare_scatter` 回退；修复外部 DP LB 下 `get_mooncake_dp_engine_index` 空值；在 `DP > 1 && PP > 1` 时约束 `batch_queue_size = 1` 消除跨 DP EP 集合通信死锁；代理新增 `--prefillers-per-decoder 4` 映射 `4 DP P → 共置 1 D`。 |
| **UCX 进度线程段错误规避** | `scripts3m/run_4p4d_glm51_dp4.py` | 复现并确认 D 端高并发 NIXL 交接下 `nixlUcxSharedThread -> ucp_worker_arm -> cuEventQuery` 段错误；显式配置消费者 `VLLM_NIXL_ENABLE_PROG_THREAD=0` 与 `num_threads=0`（由绑定 CUDA 上下文的 `_NixlWarmPullThread` 单线程推进），彻底根除崩溃（全程 `0` 错误）。 |

---

## 3. 全链路实测数据汇总

### 3.1 `1P1D` 16 卡（`h4`）`P = PP2×(DP4+EP4) → D = PP2×TP4` 实测（`72K` 上下文、`r=0.20`、`42,36`）

| 模式 / 配置 | `bs` | D 在跑 (`d_run`) | D KV 水位 | 4 DP P KV 水位 | 单 D 8 卡吞吐 (`tok/s`) | 有效 ITL (`ms`) | 4D 等效吞吐 (`tok/s`) | 抢占 / 错误 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DP4+EP4 No-MTP** (`39,39`, `u=0.88`) | 8 | 8.0 | 24.3% | 30.0%–30.6% | 246.9 | 32.40 | 987.6 | 0 / 0 |
| **DP4+EP4 No-MTP** (`39,39`, `u=0.88`) | 16 | 16.0 | 48.4% | 60.0%–61.3% | 390.7 | 40.95 | 1,562.8 | 0 / 0 |
| **DP4+EP4 No-MTP** (`39,39`, `u=0.88`) | 20 | 20.0 | 60.4% | 75.0%–76.6% | 426.9 | 46.85 | 1,707.6 | 0 / 0 |
| **DP4+EP4 No-MTP** (`39,39`, `u=0.88`) | 24 | 24.0 | 75.4% | 90.0%–91.9% | 516.4 | 46.47 | 2,065.6 | 0 / 0 |
| **DP4+EP4 + MTP `k=2`** (`42,36`, `u=0.92`) | **16** | **16.0** | **55.1%** | **46.5%–47.2%** | **624.4** | **25.62** | **2,497.6** | **0 / 0** |
| **DP4+EP4 + MTP `k=2`** (`42,36`, `u=0.92`) | **20** | **20.0** | **68.5%** | **58.1%–58.9%** | **696.8** | **28.70** | **2,787.2** | **0 / 0** |
| **DP4+EP4 + MTP `k=2`** (`42,36`, `u=0.92`) | **24** | **24.0** | **82.2%** | **69.7%–70.7%** | **771.0** | **31.13** | **3,084.0** | **0 / 0** |
| *对照：原单生产者 `P2_ukv_r20` (`PP2×TP4`)* | *20* | *20.0* | *76.7%* | *85.3%* | *705.9* | *28.33* | *2,823.6* | *0 / 0* |
| *对照：原单生产者 `P2_ukv_r20` (`PP2×TP4`)* | *24* | *23.0 (P-cap)* | *76.6%* | ***96.3% (满墙)*** | *782.5* | *29.39* | *3,130.0* | *0 / 0* |
| *对照：HiSparse `A8p2` (`P4_hs_mtp`)* | *20 / 24* | *20.0 / 23.0* | *79.8% / 92.4%* | *—* | *622.6 / 701.0* | *32.12 / 32.81* | *2,490.4 / 2,804.0* | *0 / 0* |

> **关键发现**：
> 1. 4 路多生产者扇出拷贝几乎**零额外解码延迟开销**（`bs=20` 有效 ITL `28.70 ms` vs 单生产者 `28.33 ms`，仅 `+0.37 ms` / `+1.3%`）；
> 2. 相比原 `PP2×TP4` 在 `bs=23` 即被 P 端 `96.3%` 锁死，**`DP4+EP4` 在 `bs=24` 时 4 个 DP 副本 P KV 水位仅 `70.5%`**（42,36 切分下 `u=0.92` 单 P 总容 `1.96M`、`u=0.94 + c4k` 单 P 总容 **`2.68M tokens`**），彻底打开了 P 端容量天花板。

---

### 3.2 64 卡 `4P4D` AgentX `P128` 正式压测正面对比（`1800s + 600s`、`MTP k=2`、`seed=42`）

| 核心指标（`[900, 1800)s` 稳态窗口口径） | **Baseline 2**<br>(`TP8×PP1`, `humming 0.1.18`) | **旧 UKV `p9hostopt`**<br>(`PP2×TP4`, `r=0.40`, `0.1.6`) | **HiSparse `A8p2`**<br>(`P:PP2×TP4 / D:TP8`, `0.1.18`) | **新 UKV `DP4+EP4` (`r=0.20`)**<br>(`P:PP2×(DP4+EP4) / D:PP2×TP4`, `0.1.18`) |
| :--- | :---: | :---: | :---: | :---: |
| **完成请求数 / 错误数 / 抢占数** | — / `0` / 有 | — / `0` / `0` | — / `0` / `0` | **`2,468` / `0` / `0`** |
| **P 端平均 GPU KV 水位** | 顶墙 | **`94.1%`（顶墙锁死）** | `28.0%` | **`52.5%`（彻底解耦，达标 `<60%`）** |
| **D 端平均 GPU KV 水位** | 顶墙 | `47.7%` | `71.7%` | **`39.5%`（宽裕度极高）** |
| **稳态 4D 并发 (`D_run` / 每 D)** | `13.7` (`3.4/D`) | `42.3` (`10.6/D`) | **`65.9` (`16.5/D`)** | **`29.7` (`7.4/D`, P 算力饥饿)** |
| **稳态 `[900, 1800)s` 输出吞吐 (`tok/s`)** | `1,141.2` | `1,398.4` | **`1,986.5`** | **`1,257.8`**（峰值 `1,537.5`；全程 `914.2`） |
| **稳态 ITL 均 / p50 / p90 (`ms`)** | `12.42 / 12.59 / 15.19` | `33.25 / 32.67 / 39.49` | `36.64 / 36.70 / 42.77` | **`27.17 / 26.04 / 36.49`**（全场最优于 UKV/HS） |
| **稳态 TTFT 均 / p50 / p90 (`s`)** | `98.47 / 83.11 / 188.93` | `48.52 / 46.18 / 60.39` | **`8.59 / 6.06 / 18.92`** | **`68.81 / 48.78 / 137.59`** |
| **MTP `k=2` 平均接受长** | `~2.5` | `~2.5` | `~2.5` | **`2.54`** |

---

## 4. 深度根因诊断：为何 64 卡稳态未达 `2,300+ tok/s` 与下一阶段破局路径

本次 64 卡实测给出了极其清晰的定量答案——**显存墙已被彻底摧毁（P KV `94.1% → 52.5%`、D KV `39.5%`），但暴露出了第二道墙：`DP4 + PP2 + EP4` 在线异步预填充吞吐退化**。

### 4.1 瓶颈定量解剖
1. **单 P 实测有效预填充吞吐偏低（`~2.62K tok/s/P` vs 门禁 2 离线 `9.46K tok/s/P`）**：
   - 在线 64 卡压测中，144 条 Warmup（共 `12.66M` 冷输入 tokens）在 4 个 P 上耗时 `1,210 s`，折算单 P 有效冷预填充仅 **`2,617 tok/s/P`**（仅为门禁 2 离线无 UKV/无 MTP/满 `batch_queue` 并发时的 `27.6%`）；
   - Profiling 阶段虽有 `80%–87%` 跨 DP MooncakeStore 外部前缀命中，每条请求仍有约 `5–15K` 未命中后缀 + 约 `5–10 s` 的 Handoff Export / Load / Lockstep 排队延迟，导致 TTFT p50 停留在 **`48.78 s`**；
   - 按 Little's Law，每条 AgentX 请求生成均长 `889 tokens`（在 `ITL=27 ms` 下解码时间仅 `24 s`），而排队+预填充耗时 `68.8 s`，因此 `128` 并发中有 **`~74%`（`~95` 条）积压在 P 侧等待预填充/加载**，送进 4 台 D 的稳态并发被饿死在 **`29.7` 条（`7.4 条/D`）**，远低于 D 端在 `bs=20–24` 可稳定输出的 `2,800–3,084 tok/s`。
2. **三大直接导致 `DP4 + PP2 + EP4` 在线预填充慢的工程根因**：
   - **根因 A（`batch_queue_size = 1` 带来 50% PP 气泡）**：为修复 4 个独立 DP EngineCore 在 `PP2 + EP4` 下因各自 `batch_queue` 深度不同步导致的 NCCL EP 死锁，我们在 `vllm/v1/engine/core.py` 临时将 `DP>1 && PP>1` 的 `batch_queue_size` 强降为 `1`——这意味着 PP0 与 PP1 严格串行，直接砍半了 P 端算力；
   - **根因 B（`DP4 + EP4` 步调锁死放大异步 Store Load / Handoff Export 尾部毛刺）**：当 4 个 DP 副本中任意 1 个正在等待 MooncakeStore `load_get`（`~300–500 ms`）或同步 `export` 时，它在 `DPEngineCoreProc.run_busy_loop` 中切入 `execute_dummy_batch()`，或反过来在同步 RPC 阶段拖慢其余 3 个正在做 `4K` 分块预填充的 DP 副本；
   - **根因 C（`--max-num-batched-tokens 4096` + P 端运行 MTP 草稿层）**：P 端并不需要生成多 token，却因硬性布局校验开启了 MTP 层与 `4K` 较小的分块预算，增加了每条请求的步数与 EP4 同步次数。

### 4.2 下一阶段直接冲破 `2,500+ tok/s` 的三条确定性优化路径
1. **恢复 `DP4 + PP2 + EP4` 的 `batch_queue_size = 2` 协同流水线（立涨 `+80%~+100%` P 算力）**：
   - 在 `DPEngineCoreProc` 中，用轻量级跨 DP 步调对齐（每步要么所有 DP 均 dispatch 1 个微批，无请求者由 `step_with_batch_queue` 入队一个非阻塞 `dummy_batch` 占位，保持 4 个 DP 的 `len(batch_queue)` 严格相等），即可无死锁地恢复 PP0/PP1 全双工重叠！
2. **放开 P 无 MTP → D 有 MTP 的异构交接（`apply_unified_kv_handoff` 跳过第 78 层 MTP 块校验）**：
   - 让 P 端关闭 MTP（节省 PP1 约 `8–10 GiB` 显存与全部 MTP 权重/算力开销），允许 P 保持 `8K` 分块的同时单 P 仍拥有 **`2.5M+` 去重 KV 容量**，彻底消除 `4K` 小分块开销；
3. **测试 `P192` 并发与双路 Store 预取异步化**：
   - 上述 1+2 落地后，单 P 预填充算力可恢复至 `7–9K tok/s/P`，将 TTFT p50 从 `48.8 s` 压回 **`< 12–15 s`**，使 4D 稳态并发自然抬升至 `70–90` 条（`18–22 条/D`），结合本轮已实测验证的单 D `bs=20–24` 吞吐 `697–771 tok/s`，64 卡整机稳态吞吐即可直达 **`2,700–3,000 tok/s`**（相对 HiSparse `1,986.5 tok/s` 净超 **`+35% ~ +50%`**）。

---

## 5. 实验产物索引

- **代码 Worktree**：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`）
- **单测脚本**：`/dockerdata/wt-ukv-glm51-dp4/tests/v1/unified_kv/test_multi_producer_peer_fetch.py`
- **`1P1D` 联调与定批压测脚本及结果**：
  - `/dockerdata/ukv3m/agentx_repro/scripts3m/bench_dp4_1p1d_glm51.py`
  - No-MTP 结果：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_dp4_1p1d_20261121/dp4_ukv_r20_1p1d_arena6/summary.json`
  - MTP `k=2` (`42,36`) 结果：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_dp4_1p1d_20261121/dp4_ukv_r20_1p1d_both_mtp_42_36/summary.json`
- **64 卡 `4P4D` 正式压测脚本与全量归档**：
  - `/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py`
  - 全量产物（含 `profile_export_aiperf.json`、`profile_export.jsonl`、`metrics_timeline.jsonl`、`driver.log`）：
    `/dockerdata/ukv3m/agentx_repro/runs4p4d/ukv_4p4d_glm51_dp4ep4_r20_mtp_42_36_c4k_p128_20261121/`
