# 实施计划：消除 UKV 在线解码税（`+5–7.5 ms`）与 TTFT 缺口（`+4–6 s`），冲刺 2P2D 联合 SLA Goodput 全面反超

- **文档日期**：2026-11-28
- **问题来源**：[`PLAN_2p2d_32card_agentx_mtp1_sla_eval_20261128.md`](PLAN_2p2d_32card_agentx_mtp1_sla_eval_20261128.md) Stage 0 / Stage 1 实测数据归因（原始产物：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128/glm51/`）
- **关联前置报告**：[`REPORT_ukv_mtp_full_step_graph_and_dpm_20261127.md`](REPORT_ukv_mtp_full_step_graph_and_dpm_20261127.md)
- **代码开发树与部署树**：
  - 开发源树：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`）
  - 4 节点同步部署树：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` + `kc1_glm_p16_dp4_ext`
  - 代理与启动脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/{ukv_pair_proxy_rs.py, run_4p4d_glm51_dp4.py, run_4p4d_dsv32_dp4.py}`
- **测试硬件**：
  - 16 卡快速闭环验证（1P1D，等效 2P2D 的 `1/2` 并发）：`h1` (`28.12.25.175` + `28.12.25.81`) 或 `h2` (`28.12.128.166` + `28.12.131.87`)
  - 32 卡正式对照验证（2P2D）：`h1 + h2`

---

## 0. 核心诊断：为什么必须同时消除“D 端在线解码税”与“P/Handoff TTFT 缺口”

在 `GLM-5.1-FP8 (196K · MTP=1, 32 卡 2P2D)` Stage 1 实测（稳态 `[900, 1800)s`）中，UKV 暴露出两个相互叠加、**缺一不可**的在线瓶颈：

### 0.1 关键实测铁证（按单 D 瞬时并发 `D_run` 对齐）

| 单 D 并发 `D_run` | 离线 `UKV TP4` *(128K)* | **在线 `UKV P32`** | **在线 `UKV P64`** | 在线 `Base DP8` (`P64`) | 在线 `HiSparse DP8` (`P64`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`bs ≈ 6–7`** | `~15.5 ms` | `18.38 ms` (`+2.9`) | `19.37 ms` (`+3.9`) | `~18.5 ms` | `~21.5 ms` |
| **`bs ≈ 10`** | `~18.2 ms` | `20.99 ms` (`+2.8`) | **`22.99 ms` (`+4.8`)** | `21.34 ms` (`+2.2`) | `22.95 ms` (`+1.7`) |
| **`bs ≈ 14`** | `~20.6 ms` | — | **`26.28 ms` (`+5.7`)** | **`22.76 ms`** (`+2.6`) | **`25.48 ms`** (`+2.7`) |
| **`bs ≈ 17.5`** | `~22.5 ms` | — | **`28.40 ms` (`+5.9`)** | **`24.16 ms`** (`+2.8`) | **`27.30 ms`** (`+3.1`) |
| **`bs ≈ 21.5`** | `~24.8 ms` | — | **`32.30 ms` (`+7.5`)** | **`24.77 ms`** | **`28.49 ms`** (`+3.0`) |
| **`bs ≈ 25.5`** | `~27.0 ms` | — | **`34.11 ms` (`+7.1`)** | — *(99.8% 顶墙)* | **`29.18 ms`** (`+2.7`) |

### 0.2 量化归因摘要（已从 `p32_r12` / `p64_r12` 日志直接证实）

1. **D 端在线解码税高达 `+4.8 ~ +7.5 ms/tok`（DP8 仅 `+1.7 ~ +3.1 ms/tok`）**，已排除 NVLS 组播冷页搬运本身（`p64_r12` `ukv-nvls-stats` 为 `tot=26.0 μs, pages=573`，与离线 `r=0.15` `26.5 μs` 一致），锁定三大直接根因：
   - **根因 D1（最重头：NIXL 暖页拉取高频 CPU Post + GIL/锁争抢）**：`p64_r12/pair_h2/decode_pp0.log` 实测每 10 秒执行 **`515.1` 次 NIXL 传输**，`Avg number of descriptors = 1,916.3`，`Avg post time = 10.02 ms`（`Avg xfer time = 10.07 ms`，带宽仅 `~5.0 GB/s`）。合计每 10 秒耗费 **`5.16 s`（`51.6%` 满核 CPU！）** 在 D 端 4 个 TP Worker 进程内高频构造描述符并持有 `_nixl_lock` / Python GIL（平均每 `19 ms` 撞击一次，恰好等于每个 Decode 步长！），同时造成 **`D_wait = 4.49`**（`HiSparse DP8` 仅 `0.29`）。
   - **根因 D2（动态接纳步打断单体 Full-Step CUDA Graph 与融合 DPM）**：`MTP=1` 下新接纳请求首步只有 `1` 个 token，而存量解码请求为 `2` 个 token（`next_n=2`），导致 `full_step_graph.py:266,686` 与 `sparse_mla_split.py:1538` 的 `_rows_are_uniform_ordinals(identity, rows_per_req)` 返回 `False`，在每次新请求进入 D 时整步回退至 40/38 层分段 `BreakableCUDAGraph` 与非融合路径。
   - **根因 D3（同机 P+D 强耦合资源争抢）**：在完全相同的 `D_run ≈ 9–10` 下，`p32_r12`（同机 `P_run=1.1, D_wait=0.7`）ITL 为 `20.99 ms`，而 `p64_r12`（同机 `P_run=3.7, D_wait=3.3`）立刻恶化至 **`22.99 ms`（`+2.0 ms`）**，说明同机 P 的高频预填充、Mooncake RDMA 与 Python 线程在主机 CPU/NUMA/PCIe/NVSwitch 层面对 D 造成显著干扰。
2. **TTFT 缺口（`+3.8 ~ +6.1 s`）通过 Little's Law 吞噬了 `14 pp` 有效解码并发度（`D_run/inflight = 63.7%` vs `HiSparse DP8 78.1%`）**：
   - **根因 P1（NIXL 暖页拉取排队 `D_wait = 2.13–4.49`）**：与 D1 同源，拉长了 `P_done -> D_first_token` 达数秒；
   - **根因 P2（代理 `sticky_overflow` 误触发 `1,286` 次）**：`ukv_pair_proxy_rs.py` 在 `dp_committed` 账本中把命中 L1 缓存的共享前缀重复计入，提前触碰 `dp_kv_token_soft_cap = 620,000`，将 `P64` L1 命中率从 `82.5%` 压低至 `54.5%`（`Base/HiSparse DP8` 为 `66.8%–68.6%`）；
   - **根因 P3（P 端 `PP2×DP4` 同步队头阻塞与导出开销）**：`p32_r12` 实测 `front_proxy` 平均 `_prefill_ex` 耗时高达 **`10.74 s`**（`Base DP8` 仅 `4.65 s`），`Mooncake export` 均值 `1.15–1.88 s`（峰值 `8.61 s`，`export gate` 峰值等待 `2.26 s`），且 `VLLM_DP_PP_SYNC_BATCH_QUEUE=1` 在长冷 Prompt 到来时锁死同对其余 3 个高 L1 命中 DP 秩。

---

## 1. 目标验收指标（Target KPIs，`GLM-5.1 196K · MTP=1 · 2P2D` 稳态 `[900, 1800)s`）

| 指标 | 当前基线 (`UKV P64`) | **改造目标 (`UKV P64`)** | 对标 `HiSparse DP8 P64` | 对标 `Base DP8 P64` *(顶墙前)* |
| :--- | :---: | :---: | :---: | :---: |
| **`bs ≈ 14` 在线瞬时 ITL** | `26.28 ms` *(税 `+5.7`)* | **`≤ 22.8 ms`** *(税 `≤ +2.2`)* | `25.48 ms` | `22.76 ms` |
| **稳态 ITL 均值 / p90 (`ms`)** | `26.1 / 30.2` | **`≤ 23.0 / 26.0`** | `26.3 / 28.1` | `22.8 / 24.3` |
| **稳态 TTFT 均值 / p50 (`s`)** | `14.06 / 11.95` | **`≤ 8.5 / 5.5`** | `7.91 / 4.93` | `10.99 / 5.56` |
| **`D_wait` 均值** | `4.49` | **`≤ 0.6`** | `0.29` | `3.11` |
| **L1 命中率 (`P64`)** | `54.5%` | **`≥ 70%`** | `68.6%` | `66.8%` |
| **`25ms ∧ 15s` 联合 Goodput** | `313 tok/s` (`29.6%`) | **`≥ 750–850 tok/s` (`≥ 70%`)** | `212 tok/s` (`15.5%`) | `837 tok/s` (`80.0%`) |
| **`28.6ms ∧ 15s` 联合 Goodput** | `557 tok/s` (`57.0%`) | **`≥ 900–1,000 tok/s` (`≥ 85%`)** | `824 tok/s` (`82.5%`) | `847 tok/s` (`83.2%`) |
| **`P32` `20ms ∧ 10s` 联合 Goodput** | `280 tok/s` (`58.1%`) | **`≥ 430 tok/s` (`≥ 85%`)** | *(待完成，冒烟 `6.8%`)* | `401 tok/s` (`79.0%`) |

---

## 2. 分模块工程实施路径（按 ROI 严格排序）

### WP-O1：在线 `torch.profiler` 与步级埋点精确归因（前置必做，~1 小时）

在动手改代码前，先用 16 卡 1P1D（`h2: 128.166 + 131.87`, `parallel=32`, 等效 2P2D `P64` 负载密度，`duration=300s`）抓出在线 `+5.5 ms/tok` 解码税与 `10.74 s` P 端耗时的精确占比：

1. **新增轻量步级诊断计数器（无运行时开销，仅每 10s 打一行日志）**：
   - 在 `vllm/v1/unified_kv/full_step_graph.py` 统计 `fsg_hits` vs `fsg_misses_by_reason`（区分 `non_uniform_ordinals`、`staging_units!=1`、`mixed_prefill`、`bs_out_of_range`）；
   - 在 `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py` 统计：每请求暖页拉取总耗时（`enqueue -> done`）、`_nixl_lock` 等待时间、主线程 `start_load_kv` / `get_finished` 耗时、描述符总条数与 coalesce 压缩率；
   - 在 `ukv_pair_proxy_rs.py` 的 `requests.jsonl` 中记录每请求的 `t_recv`、`t_p_done`、`t_d_first_chunk`（补齐与 `mc_proxy.py` 同口径的 `handoff_wait` 拆解：`P_leg` vs `D_handoff_gap`）。
2. **抓取在线稳态 `torch.profiler`（D 端 PP0/PP1 连续 50 步，同机 P 正在运行真实 AgentX 流量）**：
   - 使用 `llm-torch-profiler-analysis` 技能对比“离线 `bs=14` trace”与“在线 `D_run=14` trace”，把 `+5.5 ms/tok`（`+10.5 ms/step`）精确拆分到：
     - (a) CPU 调度/GIL 间隙（GPU idle gap）；
     - (b) FSG 回退步占比与单步惩罚；
     - (c) Kernel 自身变慢（同机 NVLink / 供电 / 频率 / 内存带宽干扰）；
     - (d) 暖页 NIXL 拉取与 NVLS 组播争抢。
   - **门控产出**：明确四项各自贡献的毫秒数，按最大项优先执行 WP-O2 ~ WP-O5。

---

### WP-O2：根治 D 端暖页 NIXL 拉取瓶颈（高 ROI，同时打掉 D 端解码税 + `D_wait` TTFT）

当前 `decode_pp0.log` 已暴露：`515 xfers/10s × 10.02 ms post = 5.16 s/10s` CPU 消耗，且每块仅 `52 MB / 1,916 descs`（单描述符仅 `27 KB`），带宽仅 `5.0 GB/s`。分两步彻底根治：

#### WP-O2a（快速止血，纯 Python/配置，0.5 天）
1. **查明 `UNIFIED_KV_NIXL_COALESCE_REGIONS=1` 为何在暖页上失效**：
   - 检查 `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py` 中 `_NIXL_COALESCE_REGIONS` 逻辑：为什么 `UNIFIED_KV_C4A_PERMUTE_KEYS=swap` / `evict` 下仍然每个 transfer 有 `~1,916` 条描述符（预期跨 40 层打包后应压缩 `~30×` 至 `< 100` 条）？
   - 核查是否为 `UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0` 导致按单层逐页构造描述符，而非按打包帧（packed frame）或物理连续块区间合并！若开启整帧/层间合并，可将单请求描述符数从 `~30,000` 骤降至 `~750`，`Avg post time` 从 `10 ms` 压至 `< 0.5 ms`！
2. **调优 Chunk 与 Inflight 并发**：
   - 在解决描述符膨胀后，测试 `UNIFIED_KV_WARM_READ_CHUNK ∈ {4096, 8192, 16384}`、`UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES ∈ {4, 6}` 与 `UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP ∈ {4, 8}`，压低 `D_wait` 从 `4.49 -> < 1.0`。
3. **检查 `nixl_wrapper` Python GIL 释放**：
   - 确认 `make_prepped_xfer` / `transfer` / `check_xfer_state` 在 C++ 绑定层是否释放了 GIL（`py::gil_scoped_release`）；若未释放，立刻在 `_NixlWarmPullThread` 或绑定层解耦，消除每 `19 ms` 一次对主线程的 `10 ms` GIL 冻结！

#### WP-O2b（架构级根治：同机 NVLink CUDA IPC 批量暖页直拷，1–2 天）
- **核心原理**：UKV 的 P（GPUs `0..3`）与 D（GPUs `4..7`）**本就在同一台物理机的 NVLink 全互联域内**，且 `unified_kv_peer_fetch` 在握手阶段已经打开了完整的跨 GPU CUDA IPC 显存句柄（`peer_ptrs` / NVLS multicast 通道）！用 NIXL UCX（走 CPU 描述符组装 + 软协议栈，`5 GB/s`）去做同机 GPU→GPU 暖页搬运属于严重绕路。
- **实现方案**：
  - 在 `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` 新增轻量批量拷贝入口 `ukv_ipc_warm_pull_pages(...)`（单次核函数或低优先级 copy stream 上的批量 gather-copy，直接从 P 的 CUDA IPC 源页地址表读入 D 的目标页地址表，支持多页×多层 2D grid 并发，限制在 2–4 CTA 或独立 low-priority stream 以避免抢占计算 SM）；
  - 当检测到 `P` 与 `D` 存在有效同机 CUDA IPC / NVLS peer-fetch 注册时，静态暖页拉取自动走 **CUDA IPC 直拷快路径**，完全绕过 NIXL UCX 描述符与 `_NixlWarmPullThread` CPU post；跨机场景保留原 NIXL 回退路径；
  - 预期收益：单请求 `r=12%` 暖页（`~500 MB`）传输从 `~300–600 ms` 降至 **`< 5–10 ms`（`50×` 加速）**，D 端后台 CPU 占用从 **`51.6% -> ~0%`**，`D_wait` 从 `4.49 -> < 0.2`。

---

### WP-O3：消除在线动态接纳对 Full-Step CUDA Graph 与 DPM 的打断（中-高 ROI，0.5–1 天）

基于 WP-O1 的 `fsg_misses_by_reason` 数据，针对性修复在线变长接纳造成的图回退：

1. **诊断并修复 `MTP=1` 新请求接纳步的 `non_uniform_ordinals` 回退**：
   - 在 `MTP=1` 下，存量解码请求占 `2` 行（`rows_per_req = 2`），新进入的解码请求首步仅占 `1` 行，导致 `full_step_graph.py:686` 与 `sparse_mla_split.py:1538` 拒绝走单体 Full-Step CUDA Graph 与融合 DPM。
   - **方案 1（极简，优先）**：在 `gpu_model_runner.py` 的 decode 输入准备阶段，当 `speculative_config.num_spec_tokens == 1` 且微批含既有 `2`-token 解码请求和少量 `1`-token 新接纳请求时，对新接纳请求补 1 个 masked/dummy draft token（或直接以 `next_n=2` 槽位对齐并在后处理丢弃第 2 槽输出），使整批 `rows_per_req` 严格保持 `2`，**在线 FSG 命中率从 `~85%–90%` 提升至 `99.9%+`**。
   - **方案 2（通用）**：扩展 `UkvDetectPublishMapArgs` 支持 per-req `token_offset / token_count`（`1` 或 `2`），使 `FullStepUKVGraphManager` 与融合 DPM 原生支持混合 `1/2` 行微批。
2. **动态 `active_pages` 与 `LayoutGraph` 抗抖动核查**：
   - 核查在线 `bs=1..28` 下 `full_step_graph.py` 是否全部捕获无驱逐、是否存在 `bs > 15`（`P64` 峰值 `D_run = 28`，即单微批 `14` 请求；`P96` 单微批可达 `18–22` 请求！）触及 `UNIFIED_KV_STAGING_MAX_DECODE_ROWS` 或 `d_comp_sizes` 边界的问题。

---

### WP-O4：修复 P 端 TTFT 与代理亲和溢出（打掉 `+4–6 s` TTFT 缺口，1 天）

#### WP-O4a：修复 `ukv_pair_proxy_rs.py` `sticky_overflow` 误触发（~2 小时）
- **问题**：`P64` 下触发了 `1,286` 次 `sticky_overflow`（与 `199` 次 `parent_overflow`），将 L1 命中率从 `82.5%` 压低至 `54.5%`，且把同一会话打散到不同 DP 秩放大了 L3 回载与 P 端负载抖动。
- **修复**：
  - 在 `_pair_under_soft_caps()` 中，移除对失真的 `dp_committed > 620_000` 累计估算（该账本未扣除 L1 共享前缀，严重高估实际 HBM 占用）；
  - 改用真实 Prometheus 闭环水位作为唯一溢出门限：当且仅当 **`live_p_kv[p_idx] > 0.88` 或 `live_d_kv[d_i] > 0.85` 或 `live_p_wait[p_idx] >= 6`** 时才触发平滑溢出；
  - 对新根会话引入 `_live_sessions` 均衡加权，避免突发到达时会话倾斜集中在少数 DP 秩（如 `p32` 出现 `[4,4,9,3,10,3,3,2]` 的 `5×` 会话不均！）。
- **验证目标**：`P64` 下 `sticky_overflow < 10%`，L1 命中率恢复至 **`≥ 70%`**，8 个 DP 秩会话数方差收敛至 `±15%` 内。

#### WP-O4b：压降 P 端预填充耗时与 Mooncake 导出阻塞（~0.5–1 天）
1. **消除 `VLLM_DP_PP_SYNC_BATCH_QUEUE=1` 跨 DP 队头阻塞（A/B 验证）**：
   - 当前 `P32` 仅 8 个活跃请求分摊到 8 个 P 副本，平均 `_prefill_ex` 却高达 `10.74 s`（而 DP8 仅 `4.65 s`）。核查 `prefill_dp*_pp0.log` 确认是否是 `VLLM_DP_PP_SYNC_BATCH_QUEUE=1` 在一个 DP 秩跑冷长 Prompt（或 L3 回载）时阻塞了其余 3 个高 L1 命中 DP 秩的调度步！
   - 做 1-bit A/B：`--sync-bq 0` vs `1`、`--p-chunk 8192` vs `4096`、`--smcut-reserve 2/3` vs `4`（评估在保持 NVLS `mc_hit=100%` 且不劣化 D 端 ITL 下的最佳 P 吞吐）。
2. **解耦 `Mooncake export` 对 handoff 的阻塞**：
   - 日志显示 `p64` 下 `Mooncake export` 均值 `1.88 s`、峰值 `8.61 s`，`export gate` 峰值等待 `2.26 s`。
   - 核查为何在 `L1 = 82.5%` 时仍有 `mean = 1.15 s` 的 handoff 导出：确认 `UNIFIED_KV_STORE_SKIP_LOADED_PREFIX=1` 是否正确跳过了 **L1 已缓存且已导出过的历史前缀块**（目前 `skip_below` 仅跳过从 Mooncake 加载的块，可能重复扫描/导出了已命中 L1 的前缀！）。只导出**本轮新增增量尾块**可将 `export` 耗时压降至 `< 0.1 s`！

---

### WP-O5：同机 P+D 主机资源隔离与在线 SLA 准入护栏（0.5 天）

1. **NUMA / CPU 核心严格隔离（消除同机 CPU/GIL 与内存控制器争抢）**：
   - 检查 4 节点 `lscpu` / `nvidia-smi topo -m` 的 GPU ↔ NUMA 映射（通常 GPUs `0..3` 归属 NUMA 0，GPUs `4..7` 归属 NUMA 1）；
   - 在 `run_4p4d_glm51_dp4.py` / `run_4p4d_dsv32_dp4.py` 中使用 `numactl --cpunodebind=0 --membind=0` 绑定 P 进程（GPUs `0..3`），使用 `numactl --cpunodebind=1 --membind=1` 绑定 D 进程（GPUs `4..7`），并限制 P 端 `VLLM_MOONCAKE_LOAD_RECV_THREADS` 与 UCX 线程不跨 NUMA 侵占 D 端核心。
2. **D 端并发尖峰软护栏（可选，用于保护 `25 ms` 联合 SLA）**：
   - `P64` 下单台 UKV D 瞬时 `D_run` 曾冲到 `28`（把 ITL 推到 `36 ms`）。在代理层增加可选 `--max-pair-decode-inflight`（如 `20` 或 `22`）软门限，对比“无门限”与“护栏模式”在 `25ms ∧ 15s` 下的联合 Goodput。

---

## 3. 分阶段验证路线与 Go/No-Go 门控（总计 ~1.5–2 天）

| 阶段 | 硬件与耗时 | 验证内容 | 通过门控 |
| :--- | :---: | :--- | :--- |
| **Phase 1：归因摸底** | 16 卡 1P1D（`h2`），~1 小时 | 完成 WP-O1 埋点与 `GLM-5.1 P32`（等效 2P2D `P64`）在线 `torch.profiler` 抓包 | 输出精确毫秒级分解表：明确 NIXL pull / FSG fallback / NUMA 共置干扰各自占 `+5.5 ms` 中的比例 |
| **Phase 2：快赢验证** | 16 卡 1P1D，~2 小时 | 依次落地 **WP-O2a**（coalesce + chunk/inflight + GIL 核查）、**WP-O4a**（proxy 软上限）、**WP-O5**（NUMA 绑定）、**WP-O4b**（P 端 `sync_bq` / L1 跳过重复导出） | 单 D `bs=14` 在线 ITL 从 `26.3 ms` 压至 **`≤ 23.5 ms`**，`TTFT p50` 从 `11.95 s` 压至 **`≤ 7.0 s`**，`D_wait ≤ 1.0`，`L1 ≥ 70%` |
| **Phase 3：架构根治** | 16 卡 1P1D，~1 天 | 落地 **WP-O2b**（同机 CUDA IPC 批量暖页直拷）与 **WP-O3**（在线动态接纳零 FSG 回退）；全路由 QA + 10K 针 + `1000×` 并发精度回归 | 100% 精度 PASS；在线 FSG 命中率 `≥ 99%`；暖页拉取 CPU post `→ 0`；单 D `bs=14` 在线 ITL **`≤ 22.8 ms`**（在线税 `≤ +2.2 ms`，追平 DP8） |
| **Phase 4：32 卡 2P2D 正式复测** | 32 卡 2P2D（`h1+h2`），~3 小时 | 复测 `GLM-5.1`（`P32 / P64 / P96`）与 `DS-V3.2`（`P64 / P96`），与现有 `Base DP8`、`HiSparse DP8` 同数据直接对比 | `GLM-5.1 P32` `20ms∧10s` 反超 `Base DP8` 与 `HiSparse DP8`；`P64` `25ms∧15s` 与 `28.6ms∧15s` 全面反超 `HiSparse DP8` 并追平/逼近 `Base DP8`；`P96` 全面反超撞墙的 `Base DP8` 并领先/打平 `HiSparse DP8` |

---

## 4. 新会话启动速查（Cold-Start Checklist）

在新会话开始时，直接按以下顺序切入：
1. 阅读本计划及已有基线产物：
   - `/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128/glm51/{ukv_tp4,base_dp8,hisparse_dp8}/` 下所有 `summary_steady900.json`；
2. 优先检查两处高概率“一刀见血”的源码位置：
   - `/dockerdata/wt-ukv-glm51-dp4/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`（检查 `_NIXL_COALESCE_REGIONS` 为何仍输出 `1,916 descs/xfer` 及 `_NixlWarmPullThread` GIL/锁行为）；
   - `/dockerdata/wt-ukv-glm51-dp4/vllm/v1/unified_kv/full_step_graph.py:266,686` 与 `sparse_mla_split.py:1538`（在线动态接纳 `rows_per_req` 混合步回退统计）；
3. 改动统一在 `/dockerdata/wt-ukv-glm51-dp4` 开发与单测，确认通过后再同步至 4 节点 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4`（以及如修改 `.cu` 则同步编译产物至 `kc1_glm_p16_dp4_ext`）。
