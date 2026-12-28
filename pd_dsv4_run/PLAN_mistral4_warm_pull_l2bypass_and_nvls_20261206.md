# 执行方案与交接计划：`Mistral-Large-4 (530K · DSpark k=3)` Static Warm-Pull `st.global.cs` L2-Bypass 与 TP4 分片拉取 / NVLS 硬件组播优化

- **文档日期**：2026-12-06
- **交接目标**：彻底消除 `Mistral-Large-4`（`72L`, `530K` 上下文, `DSpark k=3`）在 `TraceLab Ultra-Long`（短 OSL `~700`、高交接频次）与 `AgentX (512K)` 高并发突发期（`P16 / P24 / P32`）的解码尾延迟毛刺（`ITL p90 = 33.3–45.8 ms`），使 `UnifiedKV (PP2×TP4)` 在 `Mistral-Large-4` TraceLab 上对 `vLLM (DP8×EP8)` 的峰值领先由当前 `+3.9%`（`P24` 倒挂 `229.3` vs `254.1`）提升至全并发 `P4–P32` 全面反超（目标 `P24` `25ms/30s ≥ 275 tok/s`、`ITL p90 ≤ 23 ms`、`0` 挂死 `0` 错）。
- **核心代码树与产物路径**：
  - 主目标代码树：`/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k`
  - 扩展二进制目录：`/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_ext`
  - CUDA 源码：`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`（当前 `ukv_ipc_warm_pull_uniform_kernel` 位于 L18082–18190；既有 Hopper NVLS `multimem.st` 与 VMM API 位于 L11970–12600）
  - 扩展编译脚本：`csrc/unified_kv_peer_fetch/setup.py`
  - Python 数据面与注册：
    - `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`（`_build_static_warm_ipc_groups` L1509–1690，`_try_ipc_warm_pull` L1716–1825，`_pop_done_transfers` L2266–2345）
    - `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py`（`register_kv_caches` L1334–1355，`_register_packed_kv_cache` L1218–1310）
    - `vllm/v1/unified_kv/nvls_p2p_bcast.py` & `vllm/v1/unified_kv/nvls_fd_broker.py`（同节点 TP4 POSIX FD 交换与 NVLS 组播现成模板）
  - 运行与分析环境：
    - 编译与推理 Python：`/dockerdata/ukv3m/venv_hk0118/bin/python`
    - 压测与绘图 Python：`/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python`
  - 既有 TraceLab 语料与基线产物：
    - 语料：`/dockerdata/ukv3m/agentx_repro/datasets/tracelab-750k-v2-isl512k`
    - 产物根目录：`/dockerdata/ukv3m/agentx_repro/runs12n/tracelab_2p2d_mistral4_nvfp4_dspark3_isl512k_20261205/mistral4/`
    - 论文绘图刷新脚本：`/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/plot_paper_tracelab_eval.py`
- **可用 32 卡集群（已全部打通 SSH 免密 `36022` 且全部预装 `Mistral-Large-4-1T-A52B-NVFP4` 权重与双 venv）**：
  - **Cluster 2**：`28.12.24.7 28.12.27.109 28.12.131.138 28.12.129.234`（默认 front port `8192`）
  - **Cluster 3**：`28.12.130.156 28.12.26.167 28.12.25.181 28.12.129.138`（默认 front port `8193`）
  - *(注：Cluster 1 `28.12.24.218 28.12.128.37 28.12.27.154 28.12.27.87` 仅预装了 DeepSeek-V3.2，无 Mistral-4 权重，勿用于 Mistral-4)*

---

## 0. 已实证根因与关键避坑清单（新 Session 必读）

### 0.1 问题定量画像（来自 `p24_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v3` 原始日志）

在 `Mistral-Large-4` TraceLab（`ISL ~530K`, `OSL ~700`）的 `P24` 下：
- **稳态 `[900, 1800)s`**：`UKV Opt v3` 已经显著领先 `Base DP8`（`25ms/30s` Goodput `224.5` vs `193.1` **`+16.3%`**，总吞吐 `280.3` vs `223.2` **`+25.6%`**，`ITL p50` `16.8` vs `17.1 ms`）；
- **全窗 `[0, 1800)s` 倒挂根因**：前半段突发期 `[0, 900)s` 内，每条 `530K` 请求需在静态交接阶段向 Decode 迁入 **`~3.05 GB`（PP0, 35L）+ `~2.48 GB`（PP1, 37L）**（其中 **100% Indexer K 占 `~2.0 GB`**，`r=0.12` 静态 MLA 占 `~1.0 GB`）。
- 当前 `ukv_ipc_warm_pull_uniform_kernel` 存在三大物理缺陷：
  1. **`4×` 源端单播读放大**：Decode 的 `TP0..TP3` 各自独立向**同一张 Producer GPU** 拉取完全相同的 `3.05 GB`（单请求源端读出 `12.2 GB`，10 秒突发 `5–7` 条请求 = 单阶段 **`75+ GB`** 跨卡拷贝），导致有效带宽 `eff_bw` 从平滑期 `31 GB/s` 暴跌至 **`3.9–10.4 GB/s`**，`req_ms` 飙至 `705–2,207 ms`；
  2. **L2 缓存完全冲刷**：核函数使用普通 `d4[j] = s4[j]`（`unified_kv_peer_fetch.cu:18111`）连续写入 `3.05 GB` 到本地 HBM，是 H20/Hopper `50 MB` L2 容量的 **`60×`**，彻底冲刷前景 MoE / FlashMLA 的 L2 热点，实测使同 10 秒窗内 Decode `ukv-fsg-stats` 步数从 **`538` 步/10s（`18.6 ms/step`）腰斩至 `267` 步/10s（`37.5 ms/step`，整整慢 `2.0×`）**，`[0, 300)s` 内 `ITL p90` 冲高至 **`45.8 ms`**（`ITL > 25 ms` 占 `27.1%`）；
  3. **主线程同步构造偏移表气泡**：`_build_static_warm_ipc_groups`（`pull_worker.py:1509–1690`）在 Decode 主线程的 `start_load_kv` 内用 NumPy 同步构造 35 层偏移表（`~10 ms/req`），突发 `5–6` 条时累计冻结主线程 `42–61 ms`。

### 0.2 前序 Tier-1 实验已验证的避坑红线（严禁重踩）

1. **严禁将 `--p-util` 提高到 `0.88` 以上**：实测 H20-3e（`139.73 GiB`）上 NVLS MPS Worker 占用 `8.57 GiB`（`8.31 GB` VMM staging），`--p-util 0.90` 在首个 `8192`-token 动态 Prefill chunk 的 `fused_humming_moe` `moe_permute` 中即精确 OOM（差 `~100 MiB`）；**全线必须保持 `--p-util 0.88`**。
2. **不要盲降 `UNIFIED_KV_IPC_WARM_CTAS` 到 `4` 以下或强开 `UNIFIED_KV_IPC_WARM_MAX_INFLIGHT=1`**：前序实验（`p16/p24_r08_la4_ipc1_c4_dasync1_opt_v3_tier1`）证明：
   - 仅降 `ratio`（`0.12 → 0.08`）+ 串行化（`MAX_INFLIGHT=1`）只能将单请求体量从 `3.03 GB` 减至 `2.49 GB`（`-18%`，因为 Indexer K 占大头），且 `CTAS=4` 把单次速率从 `27.3` 压低至 `17.5 GB/s`，`P24` 突发期 `[0, 300)s` 的 `ITL p90` 仍有 `42.1 ms`；
   - 且 `P24` 该组合在 31 分钟后触发 `pair_t1` P/D 联合 `shm_broadcast` 300s 超时挂死。**开始本计划前，务必保持 `UNIFIED_KV_IPC_WARM_MAX_INFLIGHT=0`（默认关闭）或直接清理 `pull_worker.py` 中未经稳态验证的 `_ipc_warm_pending` 改动，并恢复已验证 45/45 零挂死的基线参数（`--ratio 0.12`, `--p-util 0.88`, `LOOKAHEAD_STEPS=8`）作为干净对照组**。
3. **驱动约束**：节点驱动为 `535.247.01`（`NCCL_CUMEM_ENABLE=0`）；Decode 侧 NIXL 使用 `NIXL_BACKEND=UCX UCX_NET_DEVICES=bond1`（不走 RDMA `nvidia_peermem`），且 `staging_registry.py` 已在同驱动上稳定使用 `cuMemCreate` VMM + Hopper NVLS 多播对象（`8.31 GB`）。
4. **所有 GPU 实验必须在独立 `tmux` 会话中运行并 `tee` 落盘日志**，修改 `.cu` 后全 8 节点同步并校验 `.so` MD5。

---

## 1. 总体架构设计（分 3 个渐进 Wave，独立门禁验收）

### Wave 1：零分配器风险的数据面核与主机控制面提速（预计 2–3 小时）

#### 1.1 `ukv_ipc_warm_pull_uniform_kernel` 升级为 `ld.global.nc` + `st.global.cs`（L2-Bypass）
- **修改文件**：`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`（L18082–18190）
- **改动细节**：
  - 新增模板参数 `bool kBypassL2`（由环境变量 `UNIFIED_KV_IPC_WARM_L2_BYPASS=1` 控制，便于严格 A/B 对比，默认开启）：
  - 在 16-byte 对齐主循环内（L18110 与 L18134），将 `d4[j] = s4[j]` 替换为显式 PTX 内联汇编：
    ```cpp
    uint32_t v0, v1, v2, v3;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
        : "l"(s4 + j));
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(d4 + j), "r"(v0), "r"(v1), "r"(v2), "r"(v3)
        : "memory");
    ```
  - **额外指令级展开（ILP=4）**：在每个 warp/block 内循环展开 `4×`（先发 4 组 `ld.global.nc.v4.u32` 隐藏 NVLink `~1–2 µs` 读往返延迟，再连续发 4 组 `st.global.cs.v4.u32`），使 `CTAS = 4` 即可打满与原 `CTAS = 8` 相当甚至更高的 NVLink 带宽，同时把 SM 占用减半且 **0% 污染 Decode GPU 的 50 MB L2 Cache**！

#### 1.2 消除 Decode 主线程 `_build_static_warm_ipc_groups` `10 ms/req` 同步气泡
- **修改文件**：`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`（可选增轻量 C++ helper）或 `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`（L1509–1690）
- **现状痛点**：每条请求 `start_load_kv` 时，4 个 Decode TP 秩各自在主线程用 Python+NumPy 对 35 层执行 `np.asarray`、`eq_mask`、`np.concatenate` 与 `h_src.copy_`，耗时 `9–11 ms/req`，突发 5 条即卡住主线程 `50+ ms`。
- **改法**：
  - 将 `s_off / d_off` 生成逻辑向量化或下沉为 30 行 C++ Pybind 函数（直接接收 `source_block_ids` / `target_block_ids` 整数数组并直接写入 pinned `h_src` / `h_dst` 缓冲区，消除所有临时 NumPy 数组与二次 `h_src.copy_`）；预期单请求 `cpu_ms` 由 `10 ms` 压至 **`< 0.5 ms`**。

---

### Wave 2（核心突破）：TP4 分片拉取（消除 `4×` Producer 读放大）+ Decode 组内 4 卡广播（预计 0.5–1 天）

Wave 2 提供两条实现路径，**强烈建议先做 10 分钟硬件预检（Gate 2.0）决定主路径**：
- **若 Gate 2.0 通过 → 直接走 Path 2B（VMM NVLS `multimem.st` 零中转硬件组播）**：理论最优——Producer 读流量降 **`4×`**，Decode NVLink TX 流量降 **`4×`**，本地 HBM 写保持 **`1×`**，零额外 bounce buffer 显存！
- **若 Gate 2.0 发现 Decode `_packed_kv_storage` 切 VMM 与 NIXL/UCX 冲突或显存粒度损耗 `> 2 GB` → 走 Path 2A（TP4 分片拉取 + 1-Hop Direct CUDA IPC 4-Peer `st.global.cs` 扇出）**：零 VMM 改动、零额外 HBM 开销，立刻将瓶颈端的 Producer GPU 读流量降 **`4×`**！

#### Gate 2.0：10 分钟硬件预检（在 Cluster 3 空闲节点上用 `tmux` 跑独立小脚本）
验证 3 个问题：
1. 在 `H20-3e`（`drv=535.247.01`）上，4 张 Decode GPU（`cuda:4,5,6,7`）用既有 `ukv_nvls_create_multicast` / `ukv_nvls_import_multicast` / `ukv_nvls_map_multicast` 映射一个 `45 GiB` 级 VMM 缓冲区（按 `cuMemGetAllocationGranularity(MC_GRANULARITY_RECOMMENDED)` 对齐）的实际对齐损耗是多少 MB？
2. `nixl_wrapper.register_memory`（`NIXL_BACKEND=UCX UCX_NET_DEVICES=bond1`）是否接受该 VMM 指针？或者当 `UNIFIED_KV_IPC_WARM_PULL=1` 且同节点 co-located 时，Decode 侧是否完全不需要 NIXL 注册 `_packed_kv_storage`（仅需确认 warm-pull 以外是否存在 NIXL RDMA fallback）？
3. 在 `4` 张 Decode GPU + `1` 张 Producer GPU（`cuda:0`）上用微基准实测 `3.0 GB`（`76,000` 个 `40 KB` 项）搬运的耗时与带宽：
   - 基线（当前 4× unicast，`CTAS=8`）
   - Wave 1（4× unicast + `nc/cs` L2-bypass + ILP=4）
   - Path 2A（TP4 分片读 + 4-peer IPC `st.global.cs` 写）
   - Path 2B（TP4 分片读 + NVLS `multimem.st` 硬件组播）

#### Path 2A 详细设计：TP4 分片拉取 + 1-Hop Direct CUDA IPC 4-Peer `st.global.cs` 扇出（兜底 / 零 VMM 风险）
1. **初始化握手（每 Decode 进程一次，位于 `base_worker.py:register_kv_caches` 或 `pull_worker.py` 首次握手）**：
   - 复用节点内现有 `nvls_fd_broker.py` 或 `torch.distributed` TP group（`get_tp_group()`），让同节点 Decode `TP0..TP3` 互相交换：
     1. 各自 `_packed_kv_storage` 的 `cudaIpcMemHandle` → 每个 rank 调用 `cudaIpcOpenMemHandle` 得到 `peer_kv_ptrs[4]`（`peer_kv_ptrs[tp_rank] == local_ptr`）；
     2. 一个极小的 `4 KB` 设备端完成计数环（`peer_done_ptrs[4]`，每槽 `uint32_t done_cnt[64]`）用于无锁跨秩完成同步。
   - **前提校验**：确认 4 个 TP 秩的 `local_packed_layer_regions` 与 `target_block_ids` 字节偏移完全一致（在 MLA TP4 复制 KV 架构下天然逐字节一致，但首次初始化需 `assert` 校验 `frame_stride_bytes` 与 `layer_offset_bytes`）。
2. **CUDA 核函数 `ukv_ipc_warm_pull_sharded_p2p_kernel`**（新增于 `unified_kv_peer_fetch.cu`）：
   - 输入：`remote_base`, `uint8_t* peer_kv_ptrs[4]`, `src_offsets`, `dst_offsets`, `num_items`, `nbytes`, `tp_rank`, `tp_size`, `uint32_t* peer_done_ptrs[4]`, `uint32_t done_slot`。
   - **分片**：`tp_rank` 只处理 `item ∈ [shard_begin, shard_end)`（精确 `1/4` 条目，Producer GPU 总读量严格降 **`4×`**，从 `12.2 GB → 3.05 GB`！）。
   - **主循环（L2-bypass + 错峰环序防 NVSwitch 端口热点）**：
     ```cpp
     // 读一次远程 Producer，向 4 张 Decode 卡依次流式写（绕过 L2）
     // 写序按 (tp_rank + k) % 4 错峰，避免 4 个 TP 秩同时轰炸同一目标卡
     for (int64_t j = lane; j < vec16_count; j += 32) {
       uint32_t v0, v1, v2, v3;
       asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "l"(s4 + j));
       #pragma unroll
       for (int k = 0; k < 4; ++k) {
         const int dst_r = (tp_rank + k) & 3;
         uint4* d4 = reinterpret_cast<uint4*>(peer_kv_ptrs[dst_r] + d_off);
         asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                      :: "l"(d4 + j), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
       }
     }
     ```
   - **零死锁跨秩完成通知（绝不在 GPU 核内跨秩自旋！）**：
     - 在 `_ipc_warm_stream` 上紧接核函数之后 launch 一个 1-thread epilogue 核 `ukv_ipc_warm_signal_done_kernel`，执行 `__threadfence_system()` 确保所有 P2P 写对全 4 卡全局可见，再对 4 个 `peer_done_ptrs[r][done_slot]` 各自执行 `atomicAdd_system(&peer_done_ptrs[r][done_slot], 1u)`；
     - Host 侧 `_pop_done_transfers()` 只需以零阻塞方式读取本秩的 mapped pinned/device `local_done_cnt[done_slot]`（或 4 字节 D2H / pinned host `cudaHostAllocMapped` 内存！直接让 epilogue 向 4 个 rank 各自的 mapped host 内存做 `atomicAdd_system` → Host 侧纯 CPU 读内存判断 `== tp_size`，**0 CUDA API 调用、0 同步、0 死锁**！）；
     - 只有当 `local_done_cnt[done_slot] == tp_size`（即全 4 个 TP 秩各自的 `1/4` 分片均已写完且 fence 可见）时，才将该 `req_id` 从 `_ipc_warm_inflight` 移入 `done` 并触发 `_send_pending_warm_releases`！

#### Path 2B 详细设计：TP4 分片拉取 + Direct NVLS `multimem.st` 硬件组播（首选，若 Gate 2.0 通过）
1. **Decode `_packed_kv_storage` 接入 Hopper VMM NVLS 组播对象**：
   - 在 Decode 侧（仅当 `UNIFIED_KV_NVLS_WARM_PULL=1` 且 `tp_size > 1`）构造 `_packed_kv_storage` 时，仿照 `staging_registry.py:759–810` 调用 `ext.nvls_create_multicast` / `ext.nvls_import_multicast` / `ext.nvls_map_multicast` 绑定 4 张 Decode GPU 的物理 KV 存储，拿到共享组播虚拟地址 `mc_kv_ptr`（同时每张卡保留其本地 unicast `local_ptr` 供 FlashMLA / DSpark 正常读写，零影响现有计算图！）。
2. **CUDA 核函数 `ukv_ipc_warm_pull_sharded_nvls_kernel`**：
   - `tp_rank` 只读取自己的 `1/4` 分片 `item ∈ [shard_begin, shard_end)`（`ld.global.nc.v4.u32`），随后向组播地址 `mc_kv_ptr + d_off` 发 **单条 `multimem.st.relaxed.sys.global.v4.f32`** 指令（与 `unified_kv_peer_fetch.cu:12053` 完全一致）！
   - 硬件 NVSwitch 在交换芯片层自动完成 `1 → 4` 扇出写入，**Producer 读降 `4×`、Decode NVLink TX 降 `4×`、单请求 `3.05 GB` 耗时理论从 `95–126 ms` 降至 `~25–35 ms`（`3–4×` 提速），突发 6 条请求从 `705–2,207 ms` 骤降至 `~150–200 ms`**！
3. **完成通知**：完全复用 Path 2A 的 1-thread epilogue `__threadfence_system()` + `atomicAdd_system`（确认全 4 个分片落盘后再释放 `done`）。

---

## 2. 分阶段执行与硬门禁清单

### Stage 0：环境复位与微基准建设（0.5 小时）
1. 检查 `pull_worker.py`：确保 `UNIFIED_KV_IPC_WARM_MAX_INFLIGHT` 默认 `= 0`（或显式验证 `= 0` 路径与原 `Opt v3` 字节等价）。
2. 在 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k/tests/v1/unified_kv/bench_ipc_warm_pull_micro.py` 编写独立微基准与 Gate 2.0 探针（在 Cluster 3 单节点 `28.12.130.156` 用 `tmux` 运行，使用 `cuda:0` 模拟 Producer、`cuda:4,5,6,7` 模拟 Decode TP4）：
   - 构造 `num_items = 76,000, nbytes = 40,960`（`3.11 GB`）真实离散页偏移，测量：
     1. 当前基线 `ipc_warm_pull_uniform`（4 卡同拉 `3.11 GB`，`CTAS = 4 / 8`）的端到端延迟、有效带宽与**并发前景模拟 FlashMLA/GEMM 的 L2 退化幅度**；
     2. Gate 2.0：验证 4 卡 `45 GiB` VMM NVLS multicast 绑定与 NIXL/UCX 兼容性；
     3. **Bitwise 校验**：随机初始化 Producer `3.11 GB` 缓冲区，校验所有 4 张 Decode 卡目标页与源页 **0-bit 误差**（`torch.equal` / SHA256 全匹配）。

### Stage 1：实现 Wave 1（`nc/cs` L2-Bypass + ILP=4 + C++ 偏移表构建）并过微基准门禁（2 小时）
1. 修改 `unified_kv_peer_fetch.cu` 与 `pull_worker.py`，编译命令：
   ```bash
   cd /dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k/csrc/unified_kv_peer_fetch
   TORCH_CUDA_ARCH_LIST="9.0" /dockerdata/ukv3m/venv_hk0118/bin/python setup.py build_ext --inplace
   cp -f unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so \
     /dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_ext/
   ```
2. 跑 `bench_ipc_warm_pull_micro.py` 验收门禁：
   - Bitwise **100% 通过**；
   - 前景并发 GEMM/Attention L2 退化显著下降；
   - `cpu_ms` 降至 `< 1 ms/req`。

### Stage 2：实现 Wave 2（按 Gate 2.0 结果选 Path 2B NVLS `multimem.st` 或 Path 2A 4-Peer IPC `st.global.cs`）并过微基准 + 1P1D 烟测（0.5 天）
1. 新增核函数 `ukv_ipc_warm_pull_sharded_{nvls,p2p}_kernel` + `ukv_ipc_warm_signal_done_kernel` 与 Pybind 接口，编译并更新 `_ext/*.so`。
2. **必须通过的微基准验收门禁**：
   - Bitwise 全 4 卡 **0-bit 误差**（覆盖奇偶 `num_items`、边界 `num_items < 4`、大/小 `nbytes`、多请求连续并发提交与乱序完成、请求中途 cancel 安全清理）；
   - `3.11 GB` 4-TP 并发拉取端到端延迟较基线提速 **`≥ 2.5×`**（Path 2B 目标 **`< 40 ms`**，Path 2A 目标 **`< 55 ms`**）；
   - 模拟 `5` 条请求背靠背突发时，前景解码模拟核延迟增幅 **`< 10%`**（当前基线为 `+100%`）。
3. 全 8 节点同步树与 `.so` 并校验全节点 MD5 一致：
   ```bash
   # 目标：Cluster 2 (28.12.24.7 28.12.27.109 28.12.131.138 28.12.129.234)
   #    + Cluster 3 (28.12.130.156 28.12.26.167 28.12.25.181 28.12.129.138)
   ```

### Stage 3：32 卡 `2P2D` 双集群并行全量回归（TraceLab `P16 / P24 / P32`，预计 2.5 小时）
- 保持已验证稳定的核心参数（`--ratio 0.12`, `--p-util 0.88`, `--d-util 0.90`, `LOOKAHEAD_STEPS=8`, `UNIFIED_KV_IPC_WARM_MAX_INFLIGHT=0`），**仅开启新开关**（如 `UNIFIED_KV_IPC_WARM_L2_BYPASS=1 UNIFIED_KV_IPC_WARM_SHARDED=1`），使用新 Tag `p${PAR}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v4_warmnvls`：
  - **Batch 1 并行（45 min）**：Cluster 2 跑 **`P16`**，Cluster 3 跑 **`P24`**（独立 `tmux` 会话 `tl_m4_v4_p16_c2` & `tl_m4_v4_p24_c3`）；
  - **Batch 2（45 min）**：若 `P16 / P24` 达标，继续在 Cluster 3 补 **`P32`**（以及按需补 `P4 / P8` 与 AgentX `512K` 关键点 `P16 / P32` 复核）。
- **端到端硬验收门禁**：
  1. `0` 错误、`0` 抢占、`0` 挂死、`Full-Step Graph = 100.0%`、`accept_len ≈ 2.45–2.55` 对齐；
  2. **`P24` 全窗 `[0, 1800)s`**：
     - `ukv-ipc-warm-stats` `max_req_ms` 从 `2,206 ms` 压至 **`< 250 ms`**；
     - `[0, 300)s` 突发期 `ITL p90` 从 `45.8 ms` 压至 **`≤ 24 ms`**（全窗 `ITL ≤ 25 ms` 达标率从 `82.8%` 提升至 **`≥ 94%`**）；
     - `25ms/30s` Goodput 从 `229.3 tok/s` 跃升至 **`≥ 265–280 tok/s`**，**正面反超 `vLLM Base DP8 P24`（`254.1`）`+5% ~ +10%+`**；
  3. **`P16` 全窗 `[0, 1800)s`**：`25ms/30s` Goodput 突破 **`≥ 270–280 tok/s`**（超 `Base DP8` 峰值 `254.1` **`≥ +10%`**），`25ms/15s` 突破 **`≥ 225 tok/s`**；
  4. **自动刷新论文图**：更新 `/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/plot_paper_tracelab_eval.py` 指向 `opt_v4_warmnvls` 并重出全部 PNG + Type-42 PDF，肉眼检视无重叠后沉淀验收报告。

---

## 3. 新 Session 快速启动指令

在新对话中直接发送即可启动执行：
> 请阅读 `/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/PLAN_mistral4_warm_pull_l2bypass_and_nvls_20261206.md`，严格按 Stage 0 → Stage 1 → Stage 2 → Stage 3 推进：先在 Cluster 3 单机用 `tmux` 跑 Gate 2.0 与微基准（含 Bitwise 校验），根据 Gate 2.0 结果实现 `st.global.cs` L2-Bypass + TP4 分片拉取 / NVLS 广播，同步至 Cluster 2 & Cluster 3 后并行压测 TraceLab `Mistral-Large-4 P16 / P24` 并刷新论文图。
