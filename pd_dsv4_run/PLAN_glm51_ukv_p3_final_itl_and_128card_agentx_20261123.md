# GLM-5.1-FP8 UKV 终局 Decode ITL 压榨（抓手 1–4）与 128 卡全并发 AgentX 压测执行计划

- **创建日期**：2026-11-23
- **定位**：新 Session 自包含执行与交接文档（接续 `P8c` 全层单图 + SM90 `topk→DPM` PDL 里程碑）
- **工作树与代码基线**：
  - Git Worktree：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`）
  - 最新基线提交：`8484d0b4c3`（`perf(unified-kv): monolithic full-step CUDA graph, SM90 topk->DPM PDL & DPM kernel opts`）
  - 前置提交链：`859acbacb8`（Tier 1 + `hg18` 主机侧优化）→ `ed6c3521f9`（P2-B）→ `9eafce885d`（P4_final）→ `19e5a9a089`（路线 A+B）→ `2d027e7658`（路线 C 单趟 FlashMLA）→ `8484d0b4c3`（P8 全层单图 + PDL + DPM 核优）
- **关联前置报告**：
  - 路线 A/B/C 报告：[`REPORT_glm51_ukv_p2_routeABC_decode_itl_20261123.md`](REPORT_glm51_ukv_p2_routeABC_decode_itl_20261123.md)
  - 最近一次 64 卡 UKV AgentX `P192` 与 HiSparse 全并发对照报告：[`REPORT_glm51_dp4_tier1_hg18_nomtp_gate1_and_p192_20261122.md`](REPORT_glm51_dp4_tier1_hg18_nomtp_gate1_and_p192_20261122.md)
  - 10 层同构 `Base3 vs UKV` 归因报告：[`REPORT_glm51_10layer_highbs_base_vs_ukv_profile_20261122.md`](REPORT_glm51_10layer_highbs_base_vs_ukv_profile_20261122.md)
- **集群资源（128 卡全空闲，全部 H20-3e 141 GB，8-NIC RDMA，SSH 端口 `36022` 免密）**：
  - **Cluster 2（`h1..h4`，64 卡）**：
    - `h1`: `28.12.25.175` + `28.12.25.81`
    - `h2`: `28.12.128.166` + `28.12.131.87`
    - `h3`: `28.12.25.88` + `28.12.130.121`
    - `h4`: `28.12.129.189` + `28.12.24.101`
    - Shared Mooncake Master：`28.12.25.175:50061`；Front Proxy：`:8300`
  - **Cluster 1（`g1..g4`，64 卡）**：
    - `g1`: `28.12.27.89` + `28.12.130.156`
    - `g2`: `28.12.25.24` + `28.12.131.237`
    - `g3`: `28.12.131.123` + `28.12.24.176`
    - `g4`: `28.12.129.138` + `28.12.26.16`
    - Shared Mooncake Master：`28.12.27.89:50061`；Front Proxy：`:8301`
  - **部署树**：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` 与 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext`（以及 `diag_smcut`、`scripts3m`）

---

## 1. 当前基线与剩余 `~3.1 ms` 精确账本

### 1.1 78 层固定 `bs` 纯净 ITL 演进表（`GLM-5.1-FP8`, No-MTP, `PP2×TP4 (40,38)`, `72K`, `humming 0.1.18`）

| 阶段 | `bs=8` (`ms / tok/s`) | `bs=16` (`ms / tok/s`) | `bs=24` (`ms / tok/s`) | `bs=32` (`ms / tok/s`) |
| :--- | :---: | :---: | :---: | :---: |
| `Base3 PP2×TP4` (`UKV=0`, 理论无限显存) | `23.48 / 340.7` | `31.26 / 447.8` *(d=14满)* | *~36.4 ms* *(10L折合)* | *~41.4 ms* *(10L折合)* |
| 优化前 UKV (`A3`, `CTA=1`) | `32.93 / 242.9` | `41.38 / 386.7` | `48.79 / 491.9` | `55.65 / 575.0` |
| `P7`（路线 A+B+C, `CTA=2`） | `28.16 / 284.1` | `35.69 / 448.3` | `41.51 / 578.2` | `48.03 / 666.2` |
| `P8b`（全层单图 + SM90 PDL, `CTA=2`） | `26.73 / 299.3` | `34.23 / 467.5` | `39.98 / 600.3` | `46.63 / 686.2` |
| **当前起点 `P8c`（全层单图 + PDL, `CTA=3`）** | **`26.43 / 302.7`** | **`33.77 / 473.9`** | **`39.50 / 607.6`** | **`46.15 / 693.4`** |
| **本轮优化后目标（`P9`, `CTA=3`）** | **`~24.8–25.2 ms`** | **`~32.0–32.4 ms`** | **`~37.4–37.9 ms`** | **`~44.0–44.6 ms`** |

### 1.2 `P8c`（`39.50 ms @ bs=24`）距理论 `Base3`（`~36.4 ms`）的 `~3.1 ms` 逐段账本

| 剩余差距项（`bs=24`, `PP0 TP0` 实测） | `Base3` (`µs/L`) | `P8c` (`CTA=3`) | `P8c - Base3`（折合 78L） | 对应优化抓手 |
| :--- | :---: | :---: | :---: | :---: |
| ① `o_proj_GEMM` (`6144×4096`, `grid=78`) 被高优先级 `tokbuf_fill` 劈成 2 波 | `17.47` | `32.16` *(无 fill 时 `17.43`)* | **`+14.69 µs/L` (`+1.15 ms`)** | **抓手 1** |
| ② `topk_end → FlashMLA_start`（DPM Phase 1–3 净暴露 `19.58 µs` + 串行 `concat/W_UK/ConcatMLAQ`） | `16.15` | `29.46` | **`+13.31 µs/L` (`+1.04 ms`)** | **抓手 2 + 抓手 3** |
| ③ `FlashMLA`（含 `CTA=3` 下 `22.9%` 层的 TMA 核内等待长尾） | `55.45` | `59.43` | **`+3.98 µs/L` (`+0.31 ms`)** | **抓手 2 联动 + 抓手 4** |
| ④ `AllReduce` 轻度争用 + 步级 PP 截距 | — | — | **`~+0.60 ms`** | 抓手 1 顺带缓解 |

---

## 2. 总体执行路线（四阶段闭环）

1. **阶段 I（必做）**：实施 **抓手 1（消除 `tokbuf_fill` 劈裂 `o_proj_GEMM`）+ 抓手 2（DPM Phase 1–3 死写裁剪与核内优化）** → 本地 H20-3e 单测门禁 → Cluster 2 78 层固定 `bs=8,16,24,32` + `bs=24` `torch.profiler` 验收（里程碑 `P9a`）。
2. **阶段 II（数据驱动决策）**：根据 `P9a` 的 `bs=24` `torch.profiler` 逐层账本，定量判断 **抓手 3（`concat_and_cache + W_UK + ConcatMLAQ` 与 DPM Phase 3 并发）** 与 **抓手 4（压缩 TMA 长尾 / `CTA=2` vs `CTA=3` 终选）** 是否有 `> 0.3 ms` 净收益；若有则立刻落地提交并锁定终版 Decode 代码与 `CTA` 配置。
3. **阶段 III（压测前双端基准门禁：分 `bs` Decode ITL + 分 `bs` Prefill 耗时 UKV vs `Base3`）**：
   - 在全部优化锁定后的终版树上，先跑一组完整 **分 `bs`（`bs = 1, 4, 8, 16, 24, 32`）纯净 Decode ITL 验收**；
   - **同步补齐分 `bs`（`bs = 1, 4, 8, 16`）Prefill 耗时（TTFT & 有效 Prefill 吞吐）与 `Base3`（`PP2×TP4, UKV=0`）直接对照**（涵盖纯净冷 Prefill 与 D 端满载 Decode 下的同机并发 Prefill 两种工况），并对差异项抓取 P 端 `torch.profiler` 完成归因（若发现高收益 P 端瓶颈可先修再进压测）。
4. **阶段 IV（128 卡全并发 AgentX 正式压测）**：同步最终代码与扩展至**全部 16 节点（Cluster 1 + Cluster 2 = 128 卡）**，补齐 `run_4p4d_glm51_dp4.py` 中的全部 Decode 优化开关，利用 128 卡（2 套 64 卡 `4P4D` 集群）分 **2 轮并行跑完 `P128 / P192 / P256 / P320` 四档并发**（`r=0.20`，与前序报告同口径直接对比；可视 `P192/P256` 水位追加一档 `r=0.15` 探索），输出最终综合报告。

---

## 3. 阶段 I：抓手 1 + 抓手 2 详细实施方案

### 3.1 抓手 1：消除 `ukv_tokbuf_fill` 对 `o_proj_GEMM` 的 SM 波次分裂（预计净省 `~1.0–1.15 ms/tok`）

#### 根因与安全窗口分析（基于 `P8c` 逐核时间线）
- 当前 `vllm/v1/unified_kv/token_buffer.py:436` 创建的 `_fill_stream` 使用了**最高流优先级** `priority=torch.cuda.Stream.priority_range()[1]`，且在 `sparse_mla_split.py:2190`（`W_UV` 结束后、`o_proj_GEMM` 开始前 `2.5 µs`）立刻发射 `ukv_tokbuf_fill_kernel<1024>`（`grid=[12,1,1]`, `blk=1024`, `smem=46 KB`, `dur=31.1 µs`）。
- 紧随其后的 `o_proj_GEMM`（`grid=[78,1,1]`）需要恰好占满 H20-3e 的全部 78 SM；高优先级 `tokbuf_fill` 抢走 12 SM 后，`o_proj_GEMM` 被劈成 `66 + 12` 两波，从 `17.43 µs` 暴涨至 `32.53 µs`（净亏 **`+15.1 µs/L`**）。
- **无争用低 SM 空档验证**：查阅 `P8c` 层内时间线：
  - `o_proj_GEMM` (`grid=78`, `17.4 µs`) 之后到 `humming MoE W13` (`grid=154`, 满 2 波) 之间仅有 `~29 µs`（且 `shared_experts` 在流 6064 上有 `78`-CTA `gate_up GEMM`）；
  - **`humming MoE W2` (`grid=308`) 结束之后**的 `[335.5 .. 361.9 µs]` 区间（`26.4 µs`）包含：`moe_fused_mul_sum` (`grid=12`, `9.1 µs`) → `memcpy32_post` (`1.1 µs`) → `triton_add_mul` (`1.6 µs`) → `AllReduce2` (`grid=48`, `10.6 µs`) → `quant` (`grid=36`, `2.8 µs`)——**全程零 78-CTA GEMM，且始终有 `30–66` SM 空闲**！紧接着 `qkv_a_proj` 之后的 `[380.3 .. 395.8 µs]`（`15.5 µs`）也全部是 `<= 32` CTA 的小核。
- **安全性保证**：Staging arena 有 12 个分区，本层 staging 数据直到 12 层后才会被复用；`candidates` 缓冲区按层独立，直到下一层 DPM 之前才 join；因此把 `tokbuf_fill` 延迟至本层 `o_proj_GEMM` 之后或 `MoE` 尾部再 fork 到旁路流 **100% 等价安全**（末层除外，末层仍在全步图结束前 `join_fill()` 汇合）。

#### 具体改造步骤
1. **降低 `_fill_stream` 优先级并支持延迟 Fork**：
   - **文件**：`vllm/v1/unified_kv/token_buffer.py`
   - 将 `_fill_stream` 的优先级改为默认/低优先级（`priority=0`，可通过 `UNIFIED_KV_TOKBUF_FILL_PRIORITY` 控制，默认 `0`）；
   - 新增轻量状态 `defer_fork_fill(layer: int, launch_fn: Callable[[], None])` 与 `flush_deferred_fork_fill()`（与现有 `defer_fill` 解耦，专用于延迟到层内低 SM 窗口再向旁路流发射）。
2. **在无 Inductor 融合冲突的层内锚点触发 `flush_deferred_fork_fill()`**：
   - **关键防坑**：绝不可把 Python/custom op 插在 `o_proj` 的 `RowParallelLinear` 和 `post_attention_layernorm` 之间，否则会打断 Inductor 的 `AllReduceFusionPass`（`AllReduce1 + post_attention_layernorm` 融合）。
   - **推荐锚点（二选一，优先 B，可由环境变量 `UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe|post_ar1|inline_pre` 切换 A/B 实测）**：
     - **锚点 A（`post_ar1`）**：在 `vllm/model_executor/models/deepseek_v2.py` `DeepseekV2DecoderLayer.forward()` 中 `post_attention_layernorm` 之后、`self.mlp(hidden_states)` 之前（或在 `DeepseekV2MoE.forward()` 入口），此时 `o_proj_GEMM + AllReduce1` 均已完成；
     - **锚点 B（`post_moe`，首选）**：在 `DeepseekV2DecoderLayer.forward()` 中 `self.mlp(hidden_states)` 之后、`return hidden_states, residual` 之前（借助不破坏 FX 融合的透明自定义 op 或在 `FullStepCaptureContext` 下于 `fused_moe` 退出后立刻 fork），使 `tokbuf_fill` 精准落入 `AllReduce2` + `qkv_a_proj` 后的低 SM 空档，既不撞 `o_proj_GEMM` 也不撞 `humming MoE`！
     - **注意**：在 `vllm/v1/unified_kv/full_step_graph.py` 捕获末尾，在 `token_buffer.join_fill()` 之前务必先调用 `token_buffer.flush_deferred_fork_fill()`，保证末层与所有层均正确执行并汇合回主捕获流。
3. **顺带压缩 `ukv_tokbuf_fill_kernel` 自身占用（`csrc/unified_kv_detect/unified_kv_detect.cu`）**：
   - 检查 `ukv_tokbuf_fill_kernel<1024>`（当前 `31.1 µs`）：针对 `policy=lru`（线上默认 `policy=lru`）且 `slots=1024`，评估把 1024-element 完整 bitonic sort 优化为“仅对 `num_cands` 个候选做局部挑选或 512 线程双元素/warp 归约”，把 `tokbuf_fill` 时长压至 `~15 µs` 内，使其完全塞进 `AllReduce2` 窗口不溢出到 `qkv_a_proj`。

---

### 3.2 抓手 2：压榨 `ukv_detect_publish_map_p16_kernel` Phase 1–3 净暴露（预计净省 `~0.50–0.80 ms/tok`）

**目标文件**：`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`、`vllm/v1/unified_kv/{peer_fetch,sparse_mla_split,full_step_graph}.py`

在 `P8c` 中，`DPM` 在 `cudaGridDependencySynchronize()` 之后的净暴露仍为 **`19.58 µs/L`**（`1.53 ms/78L`）。分 4 项确定性优化（全部保持 318+ 原有单测比特精确，死写裁剪通过开关/标志位仅在无消费者路径启用）：

1. **裁剪无消费者死写（Dead-Store Pruning，通过 `UkvDetectPublishMapArgs.flags` 位掩码控制）**：
   - `kDpmFlagSkipPlanOut`（`nostore` 下无页级准入/写回消费者）：跳过 Phase 3 中 `a.page_ids_out / a.masks_out / a.whole_out / a.rows_out` 的全局写回（lines `5293–5304`），以及 `a.offsets_out / a.total_out` 的冗余写入（仍保持 `FetchRequest` wire 完整写出）；
   - `kDpmFlagSkipTailFill`（单趟 FlashMLA 已显式传 `topk_length` / `extra_topk_length`，且 `tokbuf_fill` 校验并使用 `remote_lens`）：跳过 Phase 3 末尾把 `global_out[loc_total..width)` 与 `staging_token_indices[rem_total..width)` 填 `-1` 的循环（lines `5394–5401`，每层省约 `~96 KB` 全局写流量）；
   - `kDpmFlagSkipTbStats`（生产 `_SPLIT_STATS_EVERY == 0` 时）：跳过 Phase 3 末 12 CTA 争抢同一 `a.tb_stats + a.tb_layer * 8` 的 3 次全局 `atomicAdd`（lines `5415–5421`）以及对应的 warp shuffle 归约。
   - **安全校验**：必须核实 `ukv_tokbuf_fill_kernel`（`unified_kv_detect.cu:783, 812, 823`）和 `flash_fwd_splitkv_mla_fp8_sparse_kernel` 确实绝不越界读取 `>= len_out[row]` 或 `>= staging_token_counts[row]` 的元素（已确认：FlashMLA 单趟使用 `topk_length` / `extra_topk_length` 截断，且 `tokbuf_fill` 按 `is_remote[c]` 扫描前 `remote_lens[r]` 个槽位，均不读尾部 `-1`）。
2. **模板特化 `kLrfu=false`（生产默认 `policy=lru`）**：
   - 把 `ukv_detect_publish_map_p16_kernel<kTokbuf>` 扩展为 `<kTokbuf, kLrfu>`（仅当 `tb_policy == 1` 时走 `kLrfu=true`）；
   - 热循环裁剪掉 `atomicExch`、`exp2f` 与 `tb_score` 读写，进一步降低寄存器压力并缩短 Phase 1 指令流。
   - **注意**：同步更新 `ukv_is_dpm_function()` 以识别全部模板实例，保证 `DpmBatchUpdater` 正确发现节点。
3. **Phase 1 页掩码聚合（减少共享内存 `atomicOr` 争用）**：
   - 稀疏 MLA 选中的 token 在页内高度聚集。每线程持有的 4 个 token（`t_vals[0..3]`）先在寄存器内合并同页掩码，或在 warp 内使用 `__match_any_sync` 对同页 lane 做 warp 级按位或归并，仅由 leader lane 发射一次 `atomicOr(&s_row_masks_u32[page >> 1], ...)` 与 `atomicOr(&s_bits[page >> 5], ...)`。
4. **`grid.sync()` 后的 Warp 并行前缀和 + `blockDim=1024` 探索**：
   - 将 `unified_kv_peer_fetch.cu:5022–5046` 中 `threadIdx.x == 0` 串行扫描 `num_requests` 次的循环，改为 warp 0（32 线程，覆盖 `num_requests <= 32`）用 `__shfl_up_sync` 并行完成 `scan_begin / whole_before / part_before / per-producer offset` 计算，缩短 `st.release.sys` 发射前关键路径 `~1–2 µs`；
   - 在本地 H20-3e 微基准上实测 `kDpmThreads = 512` vs `1024`（`bs=24 @ PP2` 仅 12 CTA，`1024` 线程下每线程只处理 2 token，SMEM 清零/哈希建表/Phase 1 吞吐翻倍，且单 SM 1 CTA 仍支持最高 78 reqs = `bs=156 @ PP2`），择优保留。

> **本地门禁与 `P9a` 验收**：
> - 重新编译 `unified_kv_peer_fetch.so` 与 `unified_kv_detect.so`（`TORCH_CUDA_ARCH_LIST="9.0"`）；
> - 全量通过本地 H20-3e 318+ GPU 单测（新增 `flags` 死写裁剪模式的 bit-exact 对比测试）；
> - 同步到 Cluster 2 并运行 `bench_fixed_bs_tier1_hg18_vs_base_c2.py`（`--tag P9a_lever12_cta3_prof24 --persistent-ctas 3 --accuracy-check --levels 8,16,24,32 --profile-bs 24`，同步在另一对节点并行跑 `P9a_lever12_cta2_prof24 --persistent-ctas 2`），验证 `o_proj_GEMM` 是否回落至 `~17.5 µs/L` 以及 `DPM` 净暴露降幅。

---

## 4. 阶段 II：基于 `P9a` Trace 决策是否执行抓手 3 / 抓手 4

拿到 `P9a` 的 `bs=24` `torch.profiler` 逐层账本后，按以下定量门控决定是否继续执行抓手 3/4：

### 4.1 抓手 3：`concat_and_cache + W_UK + ConcatMLAQ` 与 DPM Phase 3 并行（触发条件：`P9a` 下 `FlashMLA_fwd` 在 `CTA=3` 中位已贴近 `Base3` `~52.5 µs` 且 `DPM` 净暴露仍 `> 10 µs`）
- **机制**：在 `sparse_mla_split.py` 全步单图路径中，`concat_and_cache (2.1 µs) + W_UK_bmm (3.6 µs, grid=64) + ConcatMLAQ (2.0 µs)` 共约 `~8.0 µs`，与 DPM 完全无数据依赖，且 `12 (DPM) + 64 (W_UK) = 76 <= 78 SM` 无波次冲突。
- **实现**：复用单图内独立辅助流（类似 `_q_absorb_handles`），在 `cooperative_topk_cs4` 之后（或 `concat_and_cache` 之后）分叉执行 `io.pre()` + `concat_and_cache` 与 `DPM` 并行，在进入 `FlashMLA_fwd` 前汇合。
- **权衡验收**：实测确认“省下的 `~6–8 µs` 串行前处理”是否大于“`FlashMLA_fwd` 提前启动导致 TMA 飞行窗缩窄带来的核内 wait 增量”。若净收益 `> 0.3 ms/tok`（`> 0.8%`）则保留并提交；否则关闭开关跳过。

### 4.2 抓手 4：收窄 `FlashMLA_fwd` 核内等待长尾 & `CTA=2` vs `CTA=3` 终选（触发条件：`P9a/P9b` 中 `FlashMLA_fwd` 均值相对中位仍有 `> 4 µs/L` 长尾）
- **评估点 1（`CTA=2` vs `CTA=3` 对 AgentX 整机吞吐权衡）**：
  - 在 `P8b` vs `P8c` 固定 `bs=24` 测试中，`CTA=3` 比 `CTA=2` 快 `-0.48 ms`（`39.50` vs `39.98 ms`，`+1.2%`），但在 P 端多占 1 个常驻 SM（78 → 74 SM 仍够，因 `SMCUT_RESERVE=4` 已预留 4 SM：3 拷贝 CTA + 1 写回 CTA，**不额外增加 P 端 SM 扣减**！需在 `run_4p4d_glm51_dp4.py` 中核实 `UNIFIED_KV_PERSISTENT_CTAS=3` 与 `SMCUT_RESERVE=4` 完全匹配，P 端 0 算力折损）。
- **评估点 2（可选 Atrex AKA 单卡精调）**：
  - 若 `P9a` 落地抓手 2 后 DPM 裸耗时（Phase 1–3）仍 `> 12 µs/L`（即净暴露仍 `> 0.9 ms`），再考虑用本机已就绪的 Atrex Kernel Agent（`/root/mount_data/atrex-kernel-agent`）以精简契约自动寻优 DPM；若已压至 `<= 10–12 µs/L`，直接进入阶段 III 双端基准门禁。

---

## 5. 阶段 III：压测前双端基准门禁（分 `bs` Decode ITL 全谱 + 分 `bs` Prefill 耗时 UKV vs `Base3`）

在进入 128 卡 AgentX 压测之前，用 2 对（32 卡）空闲节点并行完成终版代码的 **Decode 全谱 ITL 验收** 与 **Prefill 全谱（UKV vs `Base3`）对照归因**：

### 5.1 终版分 `bs` Decode ITL 全谱验收（里程碑 `P9_final`）
- **配置**：终版代码（阶段 I+II 全部合入 + 终选 `CTA`）、`GLM-5.1-FP8`（78 层）、No-MTP、`PP2×TP4 (40,38)`、`72K` 唯一首块。
- **档位**：`--levels 1,4,8,16,24,32 --profile-bs 24 --accuracy-check`（补齐小批 `bs=1,4` 到满载 `bs=32` 的完整 ITL 曲线，确认全段零错误、零抢占且 4-DP QA + 10K 针检索 100% PASS，并与 `Base3` 在 `bs=1,4,8,14` 及 `10L` 折合 `bs=24,32` 闭合）。

### 5.2 分 `bs` Prefill 耗时专项基准：UKV (`PP2×(DP4+EP4)`) vs `Base3` (`PP2×TP4, UKV=0`)

此前一直聚焦优化 Decode 延迟，尚未在同构硬件、相同 `72K` 唯一首块口径下系统量化 UKV Prefill 与 `Base3` Prefill 的逐 `bs` 耗时差与内部构成。

#### 实验设计与对照矩阵（两对节点并行执行，约 20–25 分钟）
新增或扩展独立轻量基准脚本 `/dockerdata/ukv3m/agentx_repro/scripts3m/bench_prefill_bs_ukv_vs_base3_c2.py`（直接复用 `bench_fixed_bs_tier1_hg18_vs_base_c2.py` 的 `launch_base3_pp2` 与 `launch_ukv_tier1_hg18`）：

| 对照臂 | 节点对（16 卡） | P 端拓扑与关键参数（均占 GPUs `0–3` × 2 节点 = 8 卡） | 测点 |
| :--- | :---: | :--- | :--- |
| **Arm A: `Base3 PP2×TP4`** | `h3` (`25.88 + 130.121`) | `PP2×TP4`, `UKV=0`, `max_num_batched_tokens=8192`, `u=0.90`, `40,38`, 无 MPS / 无 SM 预留, MooncakeStore 256 GB | ① 纯净冷 Prefill（D 空闲）<br>② P 端 `torch.profiler` (`bs=4, 72K`) |
| **Arm B: `UKV Final`** | `h4` (`129.189 + 24.101`) | `4×(PP2×TP1+EP4)`, `UKV=1`, `max_num_batched_tokens=4096`, `u=0.94`, `40,38`, `SMCUT_RESERVE=4`, `C4A_PERMUTE=1`, `CTA=终选`, MooncakeStore 192 GB | ① 纯净冷 Prefill（D 空闲）<br>② 带载并发 Prefill（D 维持 `bs=24` 持续 Decode，测同机 MPS 拷贝引擎并发干扰）<br>③ P 端 `torch.profiler` (`bs=4, 72K`) |

#### 测量口径与防污染约束
1. **Prompt 构造**：每条请求使用全局唯一的 `72,000`-token 文本（首 128 token 严格唯一，彻底避免 prefix cache / Mooncake Store 命中导致虚快），`max_tokens=1`, `ignore_eos=True`, `temperature=0.0`；可选追加一组 `prompt_len=16,000` 短上下文对照以区分固定开销与 \(O(L)\) 线性斜率。
2. **并发档位**：`bs = 1, 4, 8, 16`（对 UKV `4×DP` 分别对应每 DP `1 活 3 闲 / 每 DP 1 条 / 每 DP 2 条 / 每 DP 4 条`——重点观察 `bs=1` 单请求延迟与 `bs=4/8/16` 满 DP 并行吞吐）：
   - **口径 1（纯 P 端计算 + Export，直连 P 端 / Proxy 仅做 Prefill）**：测整批 `bs` 条请求同时发出至全部返回首 token 的 **整批墙钟耗时 `batch_wall_s`**、**单请求 TTFT 均/p50/p90 (`s`)** 与 **整 P 有效 Prefill 吞吐 `bs × prompt_len / batch_wall_s` (`tok/s`)**；
   - **口径 2（端到端首 token，含 P→D NIXL 交接）**：经 Front Proxy 同时发出 `bs` 条请求并等待 D 端返回首 token，拆出 `TTFT_e2e - TTFT_p_only` 量化热页 NIXL 交接耗时；
   - **口径 3（带载并发退化，仅 Arm B）**：在 D 端先稳定跑满 `bs=24` 长解码（与 ITL 基准同口径），再向 P 端并发注入 `bs = 1, 4, 8` 唯一 `72K` 冷 Prefill 请求，直接量化 **同机 MPS 常驻拷贝核 + HBM/NVLink 竞争** 对 P 端 Prefill 吞吐与 D 端 ITL 的双向影响。
3. **P 端逐层 `torch.profiler` 归因（`bs=4 @ 72K`）**：
   - 分别在 `Arm A (Base3 prefill_pp0)` 与 `Arm B (UKV prefill_dp0_pp0)` 开启短窗 `torch.profiler(with_stack=False)`（或通过 `/start_profile` + `/stop_profile` 抓单次 chunked prefill 步），逐项对比：
     - `FlashMLA / Indexer` Prefill 计算耗时（`TP4` vs `DP4+EP4`）；
     - `MoE / GEMM` 耗时（验证 `SMCUT_RESERVE=4` 的 `~5%` 折损及 `EP4` 相对 `TP4` 的通信/GEMM 差异）；
     - UKV 独有开销：`C4A_PERMUTE` 重排、Mooncake Store 导出（`save_on_finalize`）、`step_report` / 主机空泡与 `chunk=4096 vs 8192` 的影响。
   - **前置门控决策**：若在 `bs=4/8/16` 下 UKV Prefill 吞吐相比 `Base3` 存在超出 `SMCUT_RESERVE=4`（`~5%`）之外的异常回退（如 `> 12%`），先据此定位根因并评估是否可快速修复（例如调整 `p_chunk` 或消除主机空泡），再进入阶段 IV 128 卡正式压测。

---

## 6. 阶段 IV：128 卡全并发 AgentX 正式压测（`P128 / P192 / P256 / P320`）

### 6.1 压测脚本升级（极其关键——避免遗漏最新 Decode 优化开关！）

检查 `/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py` 发现该脚本仍停留在 `2026-11-22 06:41` 版本，**尚未接入 P0+P1 及后续全部 Decode 优化开关**。开跑前必须先在 `run_4p4d_glm51_dp4.py` 中补齐以下 5 项：

1. **参数化 `--persistent-ctas`（默认取阶段 II 胜出值 `3`，原脚本硬编码 `UNIFIED_KV_PERSISTENT_CTAS=1`！）**：
   - 将 line 282 的 `UNIFIED_KV_PERSISTENT_CTAS=1` 改为 `UNIFIED_KV_PERSISTENT_CTAS={persistent_ctas}`（确认 `SMCUT_RESERVE=4` 已覆盖 `3+1` CTA，P 端无额外 SM 折损）。
2. **补齐 P0+P1 Decode 开关**（对标 `bench_fixed_bs_tier1_hg18_vs_base_c2.py:581–583`）：
   - `UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1`
   - `UNIFIED_KV_PP_STACKED_BLOCK_TABLE_SHADOW=1`
   - `UNIFIED_KV_TOKEN_ROWS_MULTI_CTA=1`
3. **显式固化本轮全套 Decode 加速开关**：
   - `VLLM_BREAKABLE_CUDAGRAPH_COMPILE=1`（路线 B Inductor 融合）
   - `UNIFIED_KV_DETECT_PUBLISH_MAP=1`（路线 A 单核 DPM）
   - `UNIFIED_KV_MLA_SINGLE_PASS=1`（路线 C 交错单趟 FlashMLA）
   - `UNIFIED_KV_MLA_OVERLAP_Q_ABSORB=0`
   - `UNIFIED_KV_FULL_STEP_GRAPH=1`（P8 全层单图）
   - `UNIFIED_KV_DEFER_KV_CACHE_UPDATE=1`
   - `UNIFIED_KV_HOIST_TOKBUF_JOIN=1`
   - `UNIFIED_KV_TOPK_DPM_PDL=1`（SM90 `topk→DPM` PDL）
   - 以及阶段 I/II 新增的抓手 1/2/3 开关。
4. **补齐稠密 CUDA Graph 捕获档位**（line 290）：
   - 将 `d_comp_sizes` 从稀疏 `[1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64]` 改为与 `bench_fixed_bs` 一致的稠密 `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 28, 32, 48, 64]`（甚至补全 `1..32` 连续整数，彻底消除 AgentX 动态批大小下的图 padding 损耗，且单卡 141 GB 显存富余充足）。
5. **保持与前序 `P192` 完全一致的基准口径（苹果对苹果）**：
   - `--pp-partition 40,38`、`--ratio 0.20`、`--p-util 0.94`、`--d-util 0.90`、`--p-chunk 4096`、`--no-mtp`、`--c4a-permute 1`、`--ws-mult 2`、`--warm-read-chunk 2048`、`--warm-max-inflight 2`、`--hg18-decode-opts 1`、`--max-new-reqs-per-decode-step 2`、`--decode-token-soft-cap 2350000`、`--dp-kv-token-soft-cap 880000`、`--handoff-inflight-soft-cap 10`、`--duration 1800`、`--grace 600`、`--seed 42`。

### 6.2 全 16 节点（128 卡）代码与扩展同步核验

开跑前务必完成全 16 节点一致性同步并校验 MD5（包括 Cluster 1 全部 8 节点）：
- 同步内容：
  1. `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4`（含全部最新 `.py` 与重编的 `vllm/_flashmla_C.abi3.so`！）
  2. `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext`（`unified_kv_peer_fetch.*.so`、`unified_kv_detect.*.so`、`unified_kv_lru.*.so`）
  3. `/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py`（及 `ukv_pair_proxy_rs.py`）
- **特别提醒**：不要漏同步 `vllm/_flashmla_C.abi3.so`（路线 C 交错单趟 FlashMLA 内核，Cluster 1 尚未同步过！），同步后在全部 16 台机器上同时 `md5sum` 核对 `vllm/_flashmla_C.abi3.so`、`unified_kv_peer_fetch.*.so`、`unified_kv_detect.*.so`、`full_step_graph.py` 100% 一致。
- 检查全部 16 台机器 `nvidia-smi` 空闲（`0%` util, `0 MiB` mem）。

### 6.3 128 卡双集群并行排程（`P128 / P192 / P256 / P320` 四档并发）

每套 `4P4D`（`4 × (PP2×(DP4+EP4) P + PP2×TP4 D)`）占 64 卡（8 节点），128 卡共 2 套独立 64 卡集群（Cluster 1 与 Cluster 2，硬件/环境完全同构，可直接并行对比），**分 2 波共约 2 小时完成全部 4 档正式压测**：

| 波次 | 集群（64 卡） | 并发档位 | Front Proxy 端口 | Shared Master | Run Tag（归档于 `/dockerdata/ukv3m/agentx_repro/runs4p4d/`） |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **第 1 波（并行）** | **Cluster 2** (`h1..h4`) | **`P192`** | `8300` | `28.12.25.175:50061` | `glm51_ukv_dp4ep4_nomtp_fullopt_4038_p192_20261123` |
| **第 1 波（并行）** | **Cluster 1** (`g1..g4`) | **`P128`** | `8301` | `28.12.27.89:50061` | `glm51_ukv_dp4ep4_nomtp_fullopt_4038_p128_20261123` |
| **第 2 波（并行）** | **Cluster 2** (`h1..h4`) | **`P256`** | `8300` | `28.12.25.175:50061` | `glm51_ukv_dp4ep4_nomtp_fullopt_4038_p256_20261123` |
| **第 2 波（并行）** | **Cluster 1** (`g1..g4`) | **`P320`** | `8301` | `28.12.27.89:50061` | `glm51_ukv_dp4ep4_nomtp_fullopt_4038_p320_20261123` |

> **启动命令模板（两集群可从本机同时后台启动，注意 `--front-port` 分别为 `8300` 与 `8301` 互不冲突）**：
>
> ```bash
> # Cluster 2 (h1..h4) 示例：P192
> /dockerdata/ukv3m/venv_hk0118/bin/python -u /dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py \
>   --tag glm51_ukv_dp4ep4_nomtp_fullopt_4038_p192_20261123 \
>   --parallel 192 --duration 1800 --grace 600 --ratio 0.20 --pp-partition 40,38 \
>   --p-util 0.94 --d-util 0.90 --p-chunk 4096 --no-mtp --persistent-ctas 3 \
>   --c4a-permute 1 --ws-mult 2 --warm-read-chunk 2048 --warm-max-inflight 2 \
>   --hg18-decode-opts 1 --max-new-reqs-per-decode-step 2 \
>   --decode-token-soft-cap 2350000 --dp-kv-token-soft-cap 880000 \
>   --handoff-inflight-soft-cap 10 --metrics-poll-interval 0.5 --front-port 8300
>
> # Cluster 1 (g1..g4) 示例：P128（通过 --pairs 指定 Cluster 1 节点）
> /dockerdata/ukv3m/venv_hk0118/bin/python -u /dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py \
>   --tag glm51_ukv_dp4ep4_nomtp_fullopt_4038_p128_20261123 \
>   --parallel 128 --duration 1800 --grace 600 --ratio 0.20 --pp-partition 40,38 \
>   --p-util 0.94 --d-util 0.90 --p-chunk 4096 --no-mtp --persistent-ctas 3 \
>   --c4a-permute 1 --ws-mult 2 --warm-read-chunk 2048 --warm-max-inflight 2 \
>   --hg18-decode-opts 1 --max-new-reqs-per-decode-step 2 \
>   --decode-token-soft-cap 2350000 --dp-kv-token-soft-cap 880000 \
>   --handoff-inflight-soft-cap 10 --metrics-poll-interval 0.5 --front-port 8301 \
>   --pairs \
>     g1:28.12.27.89:28.12.130.156 \
>     g2:28.12.25.24:28.12.131.237 \
>     g3:28.12.131.123:28.12.24.176 \
>     g4:28.12.129.138:28.12.26.16
> ```
>
> **压测过程监控要点**：
> 1. 确认每轮启动后 `All 16 P -> 4 D peer-fetch sessions READY & accuracy verified (16/16 = 513)!` 通过；
> 2. 检查任一 `decode_pp0.log` 确认日志出现 `Captured monolithic full-step UKV CUDA graph: layers=40, ...`，验证全层单图在 AgentX 真实在线多批流量下正常命中；
> 3. 观察 `metrics_timeline.jsonl` 中 `preempt=0`、无报错、稳态 `[900, 1800)s` 4D 吞吐与 ITL 表现；
> 4. **可选加测**：若第 1–2 波 `P192 / P256` 在 `r=0.20` 下依然呈现 `D_kv >= 90%` 顶墙而 `P_kv < 75%`（即 D 端容量仍是主要天花板），可额外用空闲集群加跑一档 **`r=0.15` 的 `P192 / P256`** 验证容量解锁上限。

---

## 7. 最终交付物与验收标准

1. **代码与测试交付（`/dockerdata/wt-ukv-glm51-dp4`, 分支 `ukv-glm51-dp4ep4`）**：
   - 阶段 I（抓手 1+2）与阶段 II（若执行的抓手 3/4）干净提交，通过 `ruff-check / ruff-format / clang-format / SPDX` 检查与全量 `318+` 本地 H20-3e GPU 单测；
   - 新增分 `bs` Prefill 对照脚本 `bench_prefill_bs_ukv_vs_base3_c2.py`，并完成 `run_4p4d_glm51_dp4.py` 全部 Decode 优化参数补齐与 16 节点 MD5 一致性部署。
2. **最终综合报告**（写至 `pd_dsv4_run/REPORT_glm51_ukv_p3_final_itl_and_128card_agentx_20261123.md`）：
   - **Part A（Decode ITL 全谱）**：固定 `bs=1,4,8,16,24,32` 纯净 ITL 演进全表（`Base3` vs `A3` vs `P7` vs `P8b/P8c` vs `P9_final`）及 `bs=24` `torch.profiler` 逐层闭环账本；
   - **Part B（Prefill 耗时与 `Base3` 对照归因）**：固定 `bs=1,4,8,16`（`72K` 唯一首块，含纯净冷 Prefill、端到端含 NIXL 交接 TTFT 及 D 端 `bs=24` 带载并发 Prefill）的 UKV (`DP4+EP4`) vs `Base3` (`PP2×TP4`) 全表，以及 `bs=4 @ 72K` P 端 `torch.profiler` 逐层差值归因；
   - **Part C（128 卡全并发 AgentX 压测）**：64 卡 `4P4D` AgentX `P128 / P192 / P256 / P320` 完整实测表（Warmup、服务端 4D `[900,1800)s` 输出 `tok/s`、客户端输出 `tok/s`、AIPerf 全程输出、`D_run`、ITL 均/p50/p90、TTFT 均/p50/p90、`P_kv` / `D_kv`、错误/抢占），并与：
     1. 前序 UKV `P192`（`Tier1+hg18`, `1,642.4 tok/s`, ITL `63.86 ms`）直接量化对比全部 Decode 优化带来的在线压测提升；
     2. 同口径 HiSparse No-MTP `A8p2`（`P128/192/256/320` = `1,562.3 / 1,718.7 / 1,647.5 / 677.1 tok/s`）与 `A8dp8`（`1,545.8 / 1,775.7 / 1,784.7 / ... tok/s`）形成全并发区间对标。
