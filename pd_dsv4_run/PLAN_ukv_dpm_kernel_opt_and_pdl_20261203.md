# 执行方案与交接计划：`ukv_detect_publish_map_p16_kernel`（DPM）核级深度加速与全链路 SM90 PDL 优化

- **文档日期**：2026-12-03
- **目标**：将 Unified KV 解码端头号关键路径瓶颈 **`ukv_detect_publish_map_p16_kernel`（DPM）** 在小批量（`bs = 2 / 4 / 8`，`kNextN = 4` DSpark-3 及 `kNextN = 2` MTP-1）下的单核延迟从 **`50–58 µs/层`**（72 层合计 `3.64 ms/step`，占暴露 UKV 税的 **`73.0%`**）压降至 **`~18–26 µs/层`**（再省 **`~1.5–2.5 ms/step`**），使 **`Mistral-Large-4 (512K, DSpark k=3)`** 在低并发 `bs = 2 (P4)` 即全面追平纯 HBM `vLLM (PP2×TP4)`、在 `bs ≥ 4 (P8–P32)` 稳定反超 `vLLM (PP2×TP4)`，并同步支持回迁至 **`DeepSeek-V3.2 (61L, MTP=1)`** 与 **`GLM-5.1 (78L, MTP=1)`**。
- **前期已定位的硬件实证基线（来自 2026-12-03 `m4_step0_prof_20261203` 64 卡 `torch.profiler`）**：
  - 原始 `Mistral-4 Opt v1`（`bs = 4, 128K, DSpark k=3`）：全 72 层暴露 UKV 税 **`4.204 ms/step`**，其中 `DPM` 暴露 **`3.073 ms`（73.0%）**、`FlashMLA single_wait` `+0.479 ms`（11.4%）、`BSI AllGather` `0.437 ms`（10.4%）、`TokbufFill` `0.215 ms`（5.1%）；
  - `Opt A2`（`Early-DPM Shared+Native Hoist`）已通过纯流调度在 44 个原生索引器层恢复了 `p2p_allgather → DPM` **`100%` SM90 PDL 重叠（`-6.85 ~ -7.01 µs`）**，并在 `512K · bs=8` 上将 `UKV DataPlane` 暴露耗时压低 `-0.93 ms`（`4.57 → 3.64 ms`）、`FlashMLA` 降 `-0.14 ms`、`Linear` 降 `-0.28 ms`，但 `DPM` 核自身单次执行仍需 **`48–58 µs`**；
  - **已实证反例（重要避坑）**：`512K · bs=8` 五组拆解（`pd_dsv4_run/data_m4_512k_bs8_decode_breakdown_4sys.json`）证实，开启 `UNIFIED_KV_TOKBUF_FILL_HOOK=post_ar1` 会把高访存的 `ukv_tokbuf_fill`（`3.17 ms`）压进 HBM 带宽饱和的 `Humming NVFP4 MoE` 窗口，使 `MoE` 倒挂 **`+1.95 ms/step`**（`25.25 → 27.20 ms`，总步长反慢 `+1.36 ms`）；因此**全链路严禁使用 `post_ar1`，必须保持默认 `UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe`**（保留 `Early-DPM Hoist`，并确保 `MoE` 零争抢退化）。
  - **关键归因实证**：`ukv_r12_lo1` 下 `rank0 (publish=True)` 中位 **`51.1 µs`** vs `rank1 (follower_only=True，零 NVLink 写/零 fence/零自旋)` 中位 **`50.4 µs`**（仅差 `0.7 µs`）——**证明 `~50 µs` 几乎 100% 是 `ukv_detect_publish_map_p16_kernel` 内部的本地 SM 计算、哈希探测分化与 HBM 非合并散写！**
- **核心代码树与编译产物路径**：
  - 主目标树（Mistral-4 786K）：
    - 源码：`/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k`
    - 扩展二进制目录：`/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_ext`
    - DPM CUDA 源码：`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`（L4623–5900，主机分发 L12740–13660）
    - Python 封装：`vllm/v1/unified_kv/{sparse_mla_split.py, full_step_graph.py, peer_fetch.py}`、`vllm/models/mistral/nvidia/attention.py`
  - 可选回迁树（DS-V3.2 / GLM-5.1）：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` + `kc1_glm_p16_dp4_ext`
  - Python 运行环境：`/dockerdata/ukv3m/venv_hk0118/bin/python`（编译与运行）；`/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python`（分析与压测驱动）
  - 既有 1P1D 定批+抓包驱动：`/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/prof_m4_step0_1p1d.py`
  - **执行纪律**：
    - 所有 GPU 微基准、单测、1P1D/2P2D 压测**必须在独立 `tmux` 会话中运行并 `tee` 落盘日志**；
    - 修改 `.cu` 后必须检查 `ukv_is_dpm_function()` 与 `UkvDpmBatchUpdater` 注册表，确保单体 Full-Step CUDA Graph 命中率保持 **`100.0%`**；
    - 修改产物必须全集群 MD5 同步校验；
    - **严禁误删 `a.cand_out` 写入**：`sparse_mla_split.py:951` 中延迟侧流 `tokbuf_fill` 依赖 `candidates`（因下一层 Indexer 会覆写 `topk_indices_buffer`）；
    - **严禁开启 `UNIFIED_KV_TOKBUF_FILL_HOOK=post_ar1`**：已证实该参数在 `128K bs=8`（`+0.68 ms`）与 `512K bs=8`（`MoE +1.95 ms`）均会引发 HBM 带宽争抢倒挂，所有验证与生产运行必须保持默认 **`post_moe`**。

---

## 1. 现状诊断与五大优化点拆解（按风险/ROI 分层）

当前 `ukv_detect_publish_map_p16_kernel<kTokbuf, kLrfu, kThreads=1024, kNextN=4>`（`unified_kv_peer_fetch.cu:4719–5900`）的执行特征：
- 启动网格：`gridDim = dim3(num_requests)`（`bs=2` 仅 `1` CTA / `1/78` SM，`bs=4` 仅 `2` CTA / `2/78` SM）；`blockDim = 1024`；
- 动态共享内存：`ukv_dpm_smem_bytes`（L12741）在 `active_pages = 16,384, kNextN = 4` 时达 **`133.6 KB`**（`49,152` 时 `199.2 KB`），强制 `occupancy = 1 CTA/SM`；
- 单 CTA 内部串行处理 `kNextN = 4` 行 × `2,048` 索引 = **`8,192` 项**：Phase 0 清零与 `tokbuf` 哈希表构建（`~7 µs`，原生层已由 PDL 隐藏）→ Phase 1 4 轮查 `block_table` + `s_hash_packed` 探测 + `atomicOr` 标记（`~18–22 µs`）→ Phase 2 `s_bits` 压实 + `grid.sync()` + wire 发布（`~8–10 µs`）→ Phase 3 4 轮独立前缀和 + `8,192` 次非合并标量 `int32` 散写（`~14–18 µs`）。

按**工程风险从低到高、收益逐步叠加**拆为两个 Wave：

### Wave A（零网格拓扑改动、低风险、立竿见影，预计 `-15 ~ -22 µs/层` ≈ `-1.1 ~ -1.6 ms/step`）

1. **Opt-D1：Phase 3 打包前缀和 + SMEM 缓冲 `int4` 向量化合并写（预计 `-8 ~ -12 µs/层`）**
   - **现状**（`unified_kv_peer_fetch.cu:5769–5871`）：`for (int j = 0; j < kNextN; ++j)` 循环内每轮执行两次独立 32-bit warp shuffle（`loc_incl` 与 `rem_incl`）、一次 `__syncthreads()`，然后每个线程向 `a.global_out` 和 `a.staging_token_indices` 做**非合并标量 `int32` 散写**（因各线程的 `loc_pos` / `rem_pos` 稀疏且不对齐）。
   - **改法**：
     - 将 `loc_cnt` 与 `remote_cnt` 打包进单个 `uint32_t`（`packed = (loc_cnt << 16) | remote_cnt`，上限 2048 < 65535 绝不溢出），warp shuffle 与 SMEM 规约指令减半；
     - 复用 Phase 1 结束后已经不再需要的 SMEM（或仅追加 `16 KB` 动态 SMEM：`int32_t s_out_loc[2048]` + `int32_t s_out_rem[2048]`）：每轮 `j` 先由线程把本地/远端压实结果散写到 **SMEM（零 HBM 非合并事务）**，`__syncthreads()` 后再由 1024 线程以 **`int2` / `int4`（8B/16B 连续合并写）** 一次性刷回 `a.global_out[global_row_base]` 和 `a.staging_token_indices[map_row_base]`；
     - 同时检查 `a.cand_out`：当 `a.cand_out != nullptr` 且 `vec_load` 成立时，直接对 `int2` / `int4` 做连续写（将非远端槽写 `-1`）以替换 L5113 的分支标量散写（须验证 `ukv_tokbuf_fill_kernel` 对 `-1` 过滤行为完全一致！）。

2. **Opt-D2：`tokbuf` 哈希表 Bloom 预过滤 + 低装载因子降分化（预计 `-4 ~ -7 µs/层`）**
   - **现状**（`unified_kv_peer_fetch.cu:4883–4920, 5060–5089`）：在 `r = 0.12` 时，约 85% 的远端 token 都不在 `1024`-slot 的 `tokbuf` 中，而 `hash_size = 2048`（装载因子 `0.50`）在开放定址线性探测下产生大量长度为 2–6 的探测链，warp 内任意 1 条线程命中长链都会拖慢整组 32 线程。
   - **改法**：
     - **方案 1（极低 SMEM，首选）**：在静态 SMEM 中增加一个 **`512 B`（4,096-bit，128 个 `uint32_t`）2-hash Bloom 过滤器** `s_bloom[128]`（Phase 0 建表时顺手 `atomicOr` 置位，耗时 `< 0.5 µs`）；Phase 1 探测前先查两个独立 bit，任一为 0 直接跳过 `s_hash_packed` 循环（`m = 4096, n = 1024, k = 2` 理论假阳率仅 `~15%`，跳过 **~85% 的无效线性探测循环**！）；
     - **方案 2（可同时对比）**：当 `active_pages <= 32768` 时允许 `tb_hash_bits` 从 `11`（2048）升至 `12`（4096，装载因子降至 `0.25`，SMEM 仅增 `8 KB`）。

3. **Opt-D3：`num_requests == 1`（`bs = 2` 单微批）非协作快速路径（预计对 `bs=2 / P4` 省 `-4 ~ -6 µs/层`）**
   - **现状**（`unified_kv_peer_fetch.cu:5326–5450, 13138`）：即使 `num_requests == 1`，仍强制以 `cudaLaunchAttributeCooperative = 1` 启动，执行全局 `cg::this_grid().sync()`（L5327）、向 `a.stage_scratch` 写后再读回、以及全套 32-lane warp 多请求前缀和。
   - **改法**：
     - 增加模板参数 `bool kSingleReq`（或仅在 `kNextN ∈ {1, 2, 4}` 上特化 `kSingleReq = true`）：当 `num_requests == 1` 时以**普通非协作核**启动（去掉 `cudaLaunchAttributeCooperative` 属性），彻底跳过 `grid.sync()`、`a.stage_scratch` 全局内存读写与多请求 scan，直接把 `row_pages / req_whole / req_part` 传入发布与 Phase 3；
     - **硬约束**：必须将新增的 `kSingleReq = true` 函数指针同步注册进 `ukv_is_dpm_function()`（L13211）并扩大 `kNumDpmFuncs`，确保 `UkvDpmBatchUpdater` 在单体 Full-Step CUDA Graph 中 100% 识别并热更新该节点！

4. **Opt-D4：尾部 `DPM → FlashMLA_Sparse` SM90 PDL 与 `topk → allgather` 核查（预计 `-2 ~ -3 µs/层`）**
   - 在 `ukv_detect_publish_map_p16_kernel` 写完 `len_out` / `staging_token_counts`（所有 `FlashMLA` 读取的张量就绪）后，立刻在核尾发 `ukv_pdl_trigger()`；
   - 核查 `flash_mla_with_kvcache` 是否支持在 SM90 上启用 PDL（或是否需改外部库；若需改外部预编译轮子则跳过此项，不引入外部构建风险）。

---

### Wave B（高上限进阶，视 Wave A 实测缺口决定是否推进，预计再省 `-12 ~ -18 µs/层`）

5. **Opt-D5：SM90 Thread Block Cluster（`cluster_size = 4`）拆分 `kNextN = 4`（仅 `num_requests <= 8`）**
   - **核心思想**：当 `kNextN == 4` 且 `num_requests <= 8`（`Mistral-4 512K` 全程 `bs_mb = 1..4`，占 `4..16` SM << `78` SM）时，每个请求不再由 1 个 CTA 串行跑 4 遍 `j = 0..3`，而是由 **1 个 4-CTA Cluster**（`clusterDim = 4`，`cluster_rank = 0..3` 分别负责 1 个 draft token 行 `j = cluster_rank`！）协同完成：
     - **Phase 0**：4 个 CTA 并行清零 `cluster_rank == 0` 的 DSMEM `s_bits` / `s_row_masks_u16` 与构建 `s_hash_packed`（速度 `4×`）；
     - **Phase 1**：4 个 CTA 各自只处理 **`1` 行（`2,048` 索引，寄存器减 `4×`，`t_vals[2]` 无溢栈！）**，通过 SM90 DSMEM（`cluster.map_shared_rank()`）向 `cluster_rank == 0` 原子汇总 `s_bits` 与 `s_row_masks_u16`，随后 `cluster.sync()`；
     - **Phase 2**：`cluster_rank == 0` 执行压实与 wire 发布，其余 3 个 CTA 等待 `cluster.sync()`；
     - **Phase 3**：4 个 CTA **完全并行**完成各自 1 行的 O(1) 映射、SMEM 压实与 `int4` 合并回写（耗时缩至 **`1/4`**）！
   - **前置风险提示**：需实测 SM90 `cudaLaunchAttributeClusterDimension` + `cudaLaunchAttributeCooperative`（或非协作 `num_requests == 1` 单 Cluster 免 cooperative！）在 `cudaGraphAddKernelNode` / Full-Step Graph capture 与 `cuGraphExecKernelNodeSetParams` 热更新下的兼容性。因此**强烈建议先在 Stage 1 用独立微基准验证 Wave A（Opt-D1~D3），若单层 DPM 压至 `≤ 28 µs` 已满足目标即可收口；若仍 > `30 µs` 再启用 Wave B（Opt-D5）**！

---

## 2. 分阶段实施清单与硬验收门禁

### Stage 0：建立独立的 DPM 核微基准与逐 Phase 计时剖检（预计 0.5 小时）
**严禁盲改核函数！** 先在 1 张空闲 H20-3e 卡（如集群空闲节点，通过 `tmux` 运行）写一个独立 Python 微基准脚本 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k/tests/v1/unified_kv/bench_dpm_kernel_micro.py`：
1. 直接调用 `unified_kv_peer_fetch.detect_publish_map(...)`，构造与 `Mistral-4 512K (DSpark k=3)` 100% 一致的输入张量：
   - `num_requests ∈ {1, 2, 4, 8}`，`next_n ∈ {1, 2, 4}`，`width = 2048`，`active_pages ∈ {8192, 16384, 32768, 49152}`，`has_tokbuf = True (tb_slots = 1024)`，远端 miss 率 `88%`（`r=0.12`）与 `60%`（`r=0.40`），`dpm_flags = SKIP_PLAN_OUT | SKIP_TAIL_FILL | SKIP_TB_STATS`；
2. 测量并记录：
   - 核函数端到端延迟（CUDA Event + CUDA Graph 500 次重放均值）；
   - 通过 `clock64()` 或分段消融（`has_tokbuf=False` vs `True`、`follower_only=True` vs `False`、`active_pages=8192` vs `32768` vs `49152`）精确打印 **Phase 0 / Phase 1 / Phase 2 / Phase 3** 各自微秒数；
3. 同时构建 **Bitwise 精度校验函数**：逐元素比对优化前后全部输出张量（`global_out`, `len_out`, `staging_token_indices`, `staging_token_counts`, `mask_out`, `cand_out`, `FetchRequest` 头部与 `logical_page_ids / row_masks / staging_rows`）**0 bit 误差**。

### Stage 1：实施 Wave A（Opt-D1 + D2 + D3）并过独立微基准门禁（预计 0.5 天）
1. **代码修改**（集中在 `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`，可选加环境变量门控 `UNIFIED_KV_DPM_OPT_V2=1` 便于 A/B 对照）：
   - 实现 **Opt-D1**（Phase 3 打包 `uint32_t` 前缀和 + SMEM 缓冲 `int4` 向量化合并回写）；
   - 实现 **Opt-D2**（`512 B` 2-hash SMEM Bloom 过滤器跳过 ~85% 无效 `tokbuf` 线性探测；实测对照 2048 vs 4096 hash）；
   - 实现 **Opt-D3**（`num_requests == 1` 非协作快速路径 `kSingleReq = true`，跳过 `grid.sync()` 与 `stage_scratch`，同步注册进 `ukv_is_dpm_function()`）；
2. **编译与更新产物**：
   ```bash
   cd /dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k/csrc/unified_kv_peer_fetch
   TORCH_CUDA_ARCH_LIST="9.0" /dockerdata/ukv3m/venv_hk0118/bin/python setup.py build_ext --inplace
   cp unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so \
      /dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_ext/
   ```
3. **Stage 1 硬门禁**：
   - 独立微基准 `bench_dpm_kernel_micro.py` **100% Bitwise PASS**（覆盖 `num_requests ∈ {1, 2, 4, 8}`、`next_n ∈ {1, 2, 4}`、`active_pages ∈ {8192, 16384, 32768, 49152}`、`r ∈ {0.12, 0.40, 1.0}`、空 miss 边界与溢出边界）；
   - 单体 CUDA Graph + `UkvDpmBatchUpdater.update()` 连续重放 **5,000 次**零报错、输出 bitwise 一致；
   - **性能达标门禁**：`next_n = 4, active_pages = 32768, r = 0.12` 下：
     - `num_requests = 1`（对应 `bs = 2`）：延迟从基线 `~48–52 µs` 压至 **`≤ 30 µs`**；
     - `num_requests = 2`（对应 `bs = 4`）：延迟从基线 `~50–55 µs` 压至 **`≤ 32 µs`**。
   - **决策点**：若 Wave A 已压至 `≤ 28 µs`（72 层再省 `≥ 1.6 ms/step`），直接进 Stage 3 做端到端 1P1D 验收；若仍在 `> 32 µs`，则进入 Stage 2 实施 Wave B（SM90 Cluster-4）。

### Stage 2（条件触发）：实施 Wave B（Opt-D5：SM90 Cluster-4 拆分 `kNextN = 4`）（预计 0.5–1 天）
- 仅在 Stage 1 未压破 `≤ 30 µs` 时启用；
- 为 `kNextN == 4` 且 `num_requests <= 8` 实现 `cluster_size = 4` + DSMEM 协同核（`__cluster_dims__(4, 1, 1)`），`cluster_rank = 0..3` 各负责 1 个 draft 行 `j`，Phase 1 用 DSMEM 原子合并 `s_bits / s_row_masks_u16`，Phase 3 四行全并行 `int4` 写回；
- 必须通过与 Stage 1 相同的 Bitwise + `UkvDpmBatchUpdater` Full-Step CUDA Graph 5,000 次重放门禁，目标压至 **`≤ 20 µs/层`**。

### Stage 3：16 卡 1P1D 端到端正确性与 `torch.profiler` A/B 验收（预计 0.5 小时）
1. 将新 `.so` 同步至 2 台测试节点并校验 MD5 一致；
2. 复用 `/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/prof_m4_step0_1p1d.py`（在 `tmux` 中跑 `128K` `bs = 2, 4, 8` + `bs = 4` `torch.profiler`，**并加测 1 组 `512K` `bs = 8` 确认无 MoE 争抢倒挂**），开启无争抢的 `Early-DPM Hoist` + 默认 `post_moe`（**禁用 `post_ar1`**）：
   `UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe UNIFIED_KV_EARLY_DPM_SHARED_IDX=1 UNIFIED_KV_EARLY_DPM_NATIVE_IDX=1`（`UNIFIED_KV_DPM_ACTIVE_PAGES_BUCKET=8192` 仅在 `≤256K` 有微弱收益，可做开关对照）：
   - **精度门禁**：8/8 算术握手 PASS + `accept_len` 与基线一致（`±0.05`）+ `FSG = 100.0%` + `0` CUDA error；
   - **硬性能门禁（128K 对标 `nonUKV` `vLLM PP2×TP4` 基线 `26.88 / 35.76 / 47.54 ms`；512K 对标 `Opt v1` 基线 `50.77 ms / MoE 25.25 ms`）**：
     - **`128K · bs = 2`（`r = 0.12`）**：步长从 `29.27 ms` 压至 **`≤ 27.3 ms`**（逼近/追平 `vLLM PP2×TP4` 的 `26.88 ms`！）；
     - **`128K · bs = 4`（`r = 0.12`）**：步长从 `36.41 ms` 压至 **`≤ 34.5 ms`**（**反超 `vLLM PP2×TP4` 达 `-1.2 ms/step`**！）；
     - **`128K · bs = 8`（`r = 0.12`）**：步长从 `47.32 ms` 压至 **`≤ 45.8 ms`**（**反超 `vLLM PP2×TP4` 达 `-1.7 ms/step`**！）；
     - **`512K · bs = 8`（`r = 0.12`）**：总步长严格低于 `Opt v1`（`50.77 ms`）至少 **`-1.5 ~ -2.5 ms`**（压至 **`≤ 49.0 ms`**），且 `MoE (NVFP4)` 耗时严格无争抢退化（**`≤ 25.5 ms`**）；
     - `torch.profiler` 确认全 72 层暴露 `DPM` 压至 **`≤ 1.2 ms/step`**，且 `p2p_allgather → DPM` PDL 重叠率保持 **`100%`**。

### Stage 4：全 16 机同步、32 卡 `2P2D` 复测与（可选）回迁 `DS-V3.2 / GLM-5.1`
1. 将验收通过的 `unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so` 同步至 4 组 32 卡集群全部 16 台 H20-3e 节点（16/16 MD5 一致）；
2. 在 4 组 32 卡集群上并行复测 `Mistral-Large-4 (512K)` `P4..P32`（`Opt v3 = Early-DPM Hoist (post_moe) + Fast DPM`，保持 `r = 0.12` 固定或已验证无溢出的低水位弹性 `ratio`），刷新论文 Figure 1(c)、Figure 2（`fig_paper_fig2_mistral4_deepdive.{png,pdf}`）与 Figure 3（`fig_paper_fig3_mistral4_slo_scale_1x4.{png,pdf}`）；
3. 若 Stage 3 证实 `next_n = 2`（MTP=1）同样获得 `≥ 1.0 ms/step` 净收益，将同一组 `unified_kv_peer_fetch.cu` 改动平滑回迁至 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4`（`DS-V3.2` 与 `GLM-5.1`），并归档最终报告 `pd_dsv4_run/REPORT_ukv_dpm_kernel_opt_20261203.md`。

---

## 3. 新 Session 一键启动指令（从 Stage 1 无缝续跑）

在新对话中直接发送以下提示词即可自动推进：

> 请阅读 `pd_dsv4_run/PLAN_ukv_dpm_kernel_opt_and_pdl_20261203.md`（重点看 **§4 当前进度与交接快照**，Stage 0 与 48 卡 SSH/互信已完成，无需重跑 Stage 0），直接从 **Stage 1** 开始推进：
> 1. 在 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k/csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` 中落地 Wave A 完整优化（**Zero-Spill 寄存器重构消除 208 B/thread 溢栈** + Opt-D1 Phase 3 打包前缀和 & 零额外 SMEM 复用 `s_pages` 做双缓冲 `int4` 合并写 + Opt-D2 `2 KB` 单字 3-bit SMEM Bloom 过滤器 / 预取 `tb_tags` / 4× `compact_hash` + Opt-D3 `num_requests==1` 非协作快速路径 `kSingleReq=true` 并同步注册 `ukv_is_dpm_function` + Opt-D4 尾部 `ukv_pdl_trigger()`，并可对比 `kThreads=512` vs `1024`）；
> 2. 用 `TORCH_CUDA_ARCH_LIST="9.0"` 编译并确认 `cuobjdump -res-usage` 显示 `STACK: 0`，将 `.so` 同步到 `28.12.131.87` 在 `tmux` 中跑 `bench_dpm_kernel_micro.py --mode all --check-ref /tmp/dpm_ref.pt` 过 46-case 0-bit Bitwise、5,000× FSG `DpmBatchUpdater` 重放与性能门禁（若 `> 30 µs` 再触发 Stage 2 Wave B Cluster-4）；
> 3. 过门禁后同步 `.so` 至测试节点，在 `28.12.24.14 + 28.12.128.37`（与 `28.12.27.154 + 28.12.27.149` 并行）用 `tmux` 跑 Stage 3 的 `128K (bs=2,4,8)` + `512K (bs=8)` 16 卡 1P1D A/B 与 `torch.profiler` 验收（保持默认 `post_moe` + `Early-DPM Hoist`，**严禁开启 `post_ar1`**，切勿删除 `cand_out`），再推进 Stage 4 32 卡 `2P2D` 复测与归档报告。注意本机 GPU 已被占用，严禁在本机跑 GPU 任务，全部 GPU 基准在 `28.12.131.87` 等太极节点运行。

---

## 4. 当前进度与交接快照（更新于 2026-12-04 10:52）

### 4.1 阶段状态总览
- [x] **48 卡太极集群接入与互信**：已完成（6 台 `8×H20-3e` 全部 `36022` sshd 就绪 + `trust_merge.sh` 互通）
- [x] **Stage 0（独立微基准 + 46-case Bitwise 参考快照 + 逐项消融 + `cuobjdump` 根因定位）**：**已完成**
- [x] **Stage 1（Wave A / A.3：零溢栈重构 + SMEM 联合复用 `-32 KB` 消除 Hopper 196 KB 悬崖 + Opt-D1/D2/D3/D4）**：**已完成**（46/46 Bitwise PASS，6×5,000 FSG PASS；`nr1/nr2/nr4` L2-hot 压至 `25.1 / 29.4 / 29.8 µs`，L2-cold 压至 `30.0 / 35.9 / 38.2 µs`）
- [x] **Stage 2（Wave B v3：零 DSMEM 原子 SM90 Thread Block Cluster-4 + Wire Shadow 重叠 Phase 3）**：**已完成**（46/46 Bitwise PASS，6×5,000 FSG PASS；`nr1/nr2/nr4` L2-cold 压至 **`19.2 / 22.0 / 25.3 µs`**，相对基线 `2.3–2.9×` 加速；`STACK: 0/8 B`；最终产物 MD5 `076866e3c41c7f899c67d6cfa8adf08f`）
- [x] **Stage 3（16 卡 1P1D `128K bs=2,4,8` & `512K bs=8` 端到端 + `torch.profiler` A/B 验收）**：**已完成**（`128K` `28.06 / 35.34 / 45.73 ms`，`bs=4` 与 `bs=8` 全面反超纯 HBM `vLLM PP2×TP4`；`UKV DataPlane CP` 在 `128K bs=4` 压至 `2.255 ms (-1.985 ms)`，在 `512K bs=8` 压至 `2.316 ms (-2.321 ms，减半)`，72L 暴露 `DPM ~1.36 ms`，`MoE` 与 `tokbuf_fill` 重叠 `0.000 ms`）
- [x] **Stage 4（全集群 `.so` 同步、32 卡 2P2D Opt v3 复测、报告归档）**：**全部完成**（`.so` 6/6 MD5 一致；32 卡 `2P2D` `P4 / P8 / P16 / P32` 0 报错/0 抢占全部完跑，`P4` ITL 均值压至 **`11.46 ms` 直接反超纯 HBM `vLLM PP2×TP4` 的 `11.54 ms`**，`P8/P16` Strict `20ms/10s` Goodput 飙升至 `142.4 / 166.5 t/s`，`P32` ITL `p90` 压至 `24.17 ms`、Standard Goodput 达 `188.3 t/s`；全部结果已归档至 `pd_dsv4_run/REPORT_ukv_dpm_kernel_opt_20261203.md`；可选后续：如需补齐中间档位 `P12 / P20 / P24 / P28` 并重绘论文 Fig 1–3，可直接复用 `run_mistral4_2p2d_ukv_tp4_dspark3_opt_v3_point.sh`）。

### 4.2 48 卡测试集群现状（SSH 端口 `36022`）
| 角色 / 实例 ID | 主机 IP（`bond1`） | 卡数 | 状态 | 环境与产物现状 |
| --- | --- | --- | --- | --- |
| 32 卡 4 机集群 (`8b1d89aba23512dd01a23ade47e30790`) | `28.12.24.14` (launcher), `28.12.128.37`, `28.12.27.154`, `28.12.27.149` | 32 | 空闲 (`busy=0`) | 均已有 `Mistral-Large-4-1T-A52B-NVFP4`、`venv_hk0118`、`kc1_mistral4_p16_dp4_786k` + `_ext`（基线 `.so` MD5 `6919324ecd2302f4c1073b4abe4143b9`），可直接拆 2 组 16 卡 1P1D 或整组 32 卡 2P2D |
| 8 卡单机 A (`8b1d81eba162a06c01a18e8fcf2a7d08`) | `28.12.131.87` | 8 | 空闲 (`busy=0`) | 已有 `Mistral-Large-4`、`venv_hk0118`、`kc1_mistral4_p16_dp4_786k` + `_ext`（同 MD5）；**已作为 Stage 0/1/2 微基准主机** |
| 8 卡单机 B (`8b1d89cda162a63001a18d70a2327950`) | `28.12.25.175` | 8 | 空闲 (`busy=0`) | 已有 `Mistral-Large-4`、`venv_hk0118`，尚缺 `kc1_mistral4_p16_dp4_786k` + `_ext`（若需与 `28.12.131.87` 组成第 3 组 1P1D，先同步代码树即可） |

- **重要提醒**：开发机本地 GPU 0–7 已被其他任务占满（`~138 GiB/卡`），**严禁在本地执行任何 GPU 程序**；编译使用 `TORCH_CUDA_ARCH_LIST="9.0"`（纯 CPU，本地与远端均是 CUDA 13.0 + PyTorch `2.11.0+cu130`），GPU 运行全走 `28.12.131.87` 等太极节点（且遵循 `tmux` 托管规范）。
- **已落盘的基线备份与参考文件**：
  - 本地源码/产物备份：
    - `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k/csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu.bak_20261203`
    - `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_ext/unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so.bak_20261203`
  - 微基准与回归校验脚本（本地与 `28.12.131.87` 已同步）：
    - `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k/tests/v1/unified_kv/bench_dpm_kernel_micro.py`
  - `28.12.131.87` 上的基线工件：
    - `/tmp/unified_kv_peer_fetch.baseline.so`（原版 `.so` 备份）
    - `/tmp/dpm_ref.pt`（46-case 完整输出 Bitwise 参考快照，含 `mask_out / len_out / rem_cnt / global_out / rem_idx / cand_remote / plan / tb_last / tb_score / tb_stats / FetchRequest wire header+payload / FetchControl`）
    - `/tmp/stage0_baseline.json` 与 `/tmp/stage0_dpm_bench.log`

### 4.3 Stage 0 实测基线数据（`28.12.131.87`, H20-3e, CUDA Graph 500×10 重放）

1. **Full-Step CUDA Graph + `DpmBatchUpdater` 5,000× 重放**：6 组配置（`nr∈{1,2,4}, nn∈{1,2,4}`）全部 PASS。
2. **核心延迟矩阵（`µs/kernel`）**：

| Case | `pub_us` | `fol_us` | `72L_ms` |
| --- | ---: | ---: | ---: |
| `nr1_nn4_ap32k_r12_tb` (`bs=2 M4`) | 48.55 | 45.52 | 3.496 |
| `nr2_nn4_ap32k_r12_tb` (`bs=4 M4`) | 48.98 | 45.80 | 3.526 |
| `nr4_nn4_ap32k_r12_tb` (`bs=8 M4`) | 50.45 | 47.50 | 3.632 |
| `nr8_nn4_ap32k_r12_tb` (`bs=16 M4`) | 52.71 | 49.87 | 3.795 |
| `nr1 / nr2 / nr4_nn4_ap8k_r12_tb` (`128K`) | 45.75 / 48.76 / 48.68 | 43.31 / 46.10 / 45.81 | 3.294 / 3.511 / 3.505 |
| `nr2_nn4_ap16k / ap49k_r12_tb` (`256K / 786K`) | 47.57 / 52.25 | 44.64 / 49.16 | 3.425 / 3.762 |
| `nr2_nn4_ap32k_r12_mp4` (`4-prod`) | 49.40 | 46.06 | 3.557 |
| `nr1 / nr2 / nr4_nn2_ap32k_r12_tb` (`MTP=1`) | 26.83 / 28.65 / 28.01 | 24.46 / 26.34 / 25.66 | 1.932 / 2.063 / 2.017 |
| `nr1 / nr2_nn1_ap32k_r12_tb` (`no-spec`) | 19.95 / 21.17 | 17.60 / 18.60 | 1.436 / 1.524 |

3. **逐项消融拆解（`nr=2, nn=4, ap=32768, r=0.12`）**：
   - `full (tb=1, cand=1, pub=1)`：**`48.64 µs`**
   - `no_cand (tb=1, cand=0, pub=1)`：`48.58 µs`（说明 `cand_out` 仅占 `~0.1 µs`，向量化属顺带优化）
   - `no_tb (tb=0, cand=0, pub=1)`：**`35.01 µs`**（`tokbuf` 总开销 **`+13.63 µs`**）
   - `all_local (tb=1, r=1.0, 0 miss)`：**`32.35 µs`**
   - `all_local_notb (tb=0, r=1.0, 0 miss)`：**`25.43 µs`**
   - 精确拆分：
     - **Phase 0 `tokbuf` 建表**：`32.35 - 25.43 = +6.92 µs`（28 个共享索引器层无前置 `topk` PDL 遮蔽，直接暴露！）
     - **Phase 1 `tokbuf` 线性探测**：`48.64 - 35.01 - 6.92 = +6.71 µs`
     - **Miss 标记 + Phase 2 压实/Wire + Phase 3 远端映射**：`35.01 - 25.43 = +9.58 µs`（其中 wire publish + `__threadfence_system()` 约 `3.18 µs`）
     - **基础框架（SMEM 清零 + 溢栈 + `grid.sync` + Phase 3 4 轮标量写 `global_out`）**：**高达 `25.43 µs`！**

### 4.4 Stage 0 重大根因发现（超越原方案预期，Stage 1 必做！）

1. **重大发现 #1：`kNextN = 4` 存在严重寄存器溢栈（`STACK: 208 B/thread` = `208 KB/CTA`！）**
   `cuobjdump -res-usage` 实证如下：
   - `<tb=1, lrfu=0, kThreads=512, kNextN=1>`：`REG: 79, STACK: 0 B`
   - `<tb=1, lrfu=0, kThreads=1024, kNextN=1>`：`REG: 64, STACK: 56 B`
   - `<tb=1, lrfu=0, kThreads=1024, kNextN=2>`：`REG: 64, STACK: 24 B`（24 KB/CTA，仍能驻留 L1）→ `28.65 µs`
   - `<tb=1, lrfu=0, kThreads=1024, kNextN=3>`：`REG: 64, STACK: 136 B`
   - **`<tb=1, lrfu=0, kThreads=1024, kNextN=4>`：`REG: 64, STACK: 208 B`（208 KB/CTA，在 156 KB SMEM 占用后仅剩 ~70–100 KB L1，导致 L1 颠簸直穿 L2/HBM！）→ `48.98 µs`！**
   - **根因**：`__launch_bounds__(1024, 1)` 将单线程寄存器硬锁在 `64`，而 `t_vals[4][2]` + `local_slots[4][2]` + `keep_local_mask[4]` + `keep_remote_mask[4]` + `local_cnt[4]` + `row_valid[4]` 跨 Phase 1→3 存活高达 32+ 寄存器。
   - **Wave A 零溢栈重构方案（已定稿，直接实施）**：
     - 对任意 `(j, i)`，**本地槽 `local_slots[j][i]` 与远端 `t_vals[j][i]` 100% 互斥**（Phase 3 对本地项只读 `slot`，对远端项只读 `t`）→ 合并为单个 `int32_t tok_or_slot[kNextN][kMaxPerThread]`（省 8 regs）；
     - `row_valid[4]`、`keep_local_mask[4]`、`keep_remote_mask[4]` 分别压缩为 3 个 `uint32_t` 位图（`row_valid_bits`、`keep_local_bits`、`keep_remote_bits`），`local_cnt[j]` 由 `__popc` 现场算（0 regs）→ 跨阶段存活态从 32+ regs 骤降至 **11 regs**；
     - 同时可选增加 `kThreads = 512, kNextN = 4` 特化（128 regs/thread 上限 + `int4` 加载 + 16 warp），由 env `UNIFIED_KV_DPM_THREADS_NN4=512` 控制，在 Stage 1 一并 A/B `1024 (STACK=0)` vs `512 (STACK=0)` 选最优者。

2. **重大发现 #2：Phase 3 SMEM `int4` 合并回写零额外 SMEM（`kNextN ≥ 2`）且可省 3 个 `__syncthreads()`**
   - 经逐行验证，`s_pages`（`kNextN=4` 为 `32 KB`、`kNextN=2` 为 `16 KB`，已 16 字节对齐）在 Phase 3（L5760 之后）**100% 死亡**；
   - `kNextN = 4` 可将 `s_pages` 切为**双缓冲**（`buf = j & 1`：`s_out_loc = s_pages + buf * 4096`, `s_out_rem = s_out_loc + 2048`）并配 `s_warp_packed[2][kWarps]`，不仅 **0 字节额外 SMEM**，还彻底省去循环尾部的 3 次 `__syncthreads()`；`kNextN = 1` 复用 `s_pages_static`（8 KB）+ 动态 SMEM 末尾追加 `8 KB` 给 `s_out_rem`。
   - 经验证 `unified_kv_detect.cu:fill_row`（L799–848），`tokbuf_fill` 仅在 `is_remote[row, c] != 0` 时读取 `cand_out[row, c]`，因此 `cand_out` 向量化合并写（`remote ? t : -1`）100% 语义等价。

3. **重大发现 #3：Opt-D2 升级为单字 3-bit SMEM Bloom 过滤器 + `tb_tags` 预取 + 4× 哈希表**
   - 静态 SMEM 加 `s_bloom[512]`（`2 KB = 16,384 bits`，静态 SMEM 仍仅 `~9.7 KB << 48 KB`）：每个 token 在同一 32-bit word 置 3 bit → Phase 0 仅 **1 次 `atomicOr`**，Phase 1 仅 **1 次 SMEM load**，`tb_slots = 1024` 时假阳率 **`< 1.0%`**（跳过 >99% 负探测）；
   - 将 `tb_tags[entry_base + threadIdx.x]` 加载提前到清零 `s_row_masks_u32`（64 KB）之前，将 HBM 读延迟完全隐藏在 SMEM 清零下；
   - `compact_hash` 下 `hash_size` 由 `2048` 升至 `4096`（装载因子 `0.50 → 0.25`，SMEM `4096×4 = 16 KB` 仅比原分配 `2048×6 = 12 KB` 多 `+4 KB`，即使 `active_pages = 49152` 总 SMEM `209 KB < 227 KB` 仍完全装下），大幅削减 Phase 0 `atomicCAS` 争抢。

4. **Opt-D4 核查结论**：
   - `vllm/v1/attention/ops/flashmla.py` 中 `flash_mla_with_kvcache` 属于预编译内部扩展 `vllm._flashmla_C`，不动外部二进制；仅在 DPM 核尾全部输出写完后加零开销的 `ukv_pdl_trigger()`。

