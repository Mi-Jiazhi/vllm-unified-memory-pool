# Decode ITL 深度优化技术方案与交接文档（Batch-Split MLA · Linear SP · TEP）

- **文档日期**：2026-12-01
- **适用模型与硬件**：`GLM-5.1-FP8`（78L, 64 Q-heads, 256×Top-8 MoE, `kv_lora_rank=512, qk_rope_head_dim=64`）与 `DeepSeek-V3.2`（61L, 128 Q-heads, 256×Top-8 MoE），`8×H20-3e`（SM90a, `78 SMs`, `4.8 TB/s` HBM3e, `296 TFLOPS` FP8, Roofline 拐点 `61.7 FLOP/Byte`, NVSwitch 全互联）。
- **关联代码树**：
  - 统一 HiSparse / Baseline 树：`/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull_tp_idx` + `hisparse_pp_pull_tp_idx_ext`
  - UKV 主线树：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4`（源 `/dockerdata/wt-ukv-glm51-dp4`）
  - 工作区主仓库：`/dockerdata/vllm-unified-memory-pool`
- **前序基线报告与产物**：
  - [`REPORT_glm51_tp8_infinite_hbm_extrap_20261130.md`](REPORT_glm51_tp8_infinite_hbm_extrap_20261130.md)（72K Split-KV 修复前后对比）
  - [`REPORT_glm51_128k_5way_tp8_vs_dp8_20261130.md`](REPORT_glm51_128k_5way_tp8_vs_dp8_20261130.md)（128K 五线 80 卡实测与外推）
  - [`ANALYSIS_decode_dp_vs_tp_hisparse_ukv_20261127.md`](ANALYSIS_decode_dp_vs_tp_hisparse_ukv_20261127.md)（TP vs DP+EP 物理交叉律与 IO 剖检）

---

## 0. 背景与总览：已解决与待攻克的瓶颈

### 0.1 已完成（Workstream 0，无需重复做）
1. **TP Decode Batch-Split DSA Indexer + Hopper NVLS `multimem.st` AllGather**：已在 `hisparse_pp_pull_tp_idx` 与 `kc1_glm_p16_dp4` 落地，消除 Indexer 的 `TP×` 算力冗余（8 卡 `bs=32` AllGather 仅 `14.44 µs/layer`）。
2. **`FlashMLA_Sparse` 纯 Decode `fp8_use_mixed_batch` Split-KV 退化修复**：已在 `hisparse_pp_pull_tp_idx/vllm/v1/attention/backends/mla/flashmla_sparse.py`（10 机 MD5 `e2a1951e`）与主仓库落地。将纯 Decode 从 `(b=1, s_q=bs)` 修正为 `(b=bs, s_q=decode_query_len)` 后，GLM-5.1 72K 外推 `bs=40` 降 **`-5.03 ms (-11.8%)`**、`bs=80` 降 **`-12.52 ms (-18.2%)`**，全曲线锯齿与 78-SM 2-wave 崖彻底消失。

### 0.2 剩余差距（128K 实测）与三大待办 Workstream
即使修完 Indexer 与 Split-KV，128K 实测显示无限显存 `TP8`（`T_0 = 14.16 ms`）在 `bs = 16..80` 的斜率仍为 **`0.481 ms/req`**，高于 `HiSparse DP8+EP8` 的 **`0.306 ms/req`**（`+0.175 ms/req`，到 `bs = 80` 差距从 `15.4 ms` 收窄至仅 `1.7 ms`）。按 ROI 排序，剩余差距由以下三项工作流攻克：

| 优先级 | Workstream | 目标瓶颈 | 核心机制 | 预估 ITL 收益（78L GLM-5.1） |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **WS-1A: Batch-Split MLA（计算层）** | `FlashMLA_Sparse` `TP×` KV 读量 + `8→64` (`87.5%`) / `16→64` (`75%`) 头补零浪费 | 注意力前后插入机内 P2P `All-to-All`：`(B, H/N, D) ↔ (B/N, H, D)`；顺带**消除 Indexer `AllGather`** | `TP8 @ bs=80`: **`-10 ~ -12 ms`**<br>`TP8 @ bs=32`: **`-3.5 ~ -4.5 ms`**<br>`UKV TP4 @ bs=40`: **`-5 ~ -7 ms`**<br>`UKV TP4 @ bs=8 (MTP=1)`: **`-1.0 ~ -1.5 ms`** |
| **P0+** | **WS-1B: Hybrid TP-Linear + DP-Attention（KV 按请求分片）** | TP 端 `N×` KV 复制导致 HBM 墙与 `N×` PCIe/Peer-Fetch 流量 | 在 WS-1A 基础上将 D 端 KV（含 Indexer K-Cache 与热 MLA KV）按请求分片存储/拉取 | **D 端 HBM 容量 `N×` 放大**（`TP8` `bs=4→16+`，`UKV TP4` `r=12%→50%+`），`HiSparse TP8` 斜率从 `1.65` 暴降至 `~0.35 ms/req` |
| **P1** | **WS-2: 非 MoE 线性层减冗与尾瓦片平滑** | ① `fused_qkv_a_proj` `ReplicatedLinear` `TP×` 重复算力；② `DeepGEMM` `BLOCK_M=64` 尾瓦片税 | ① `fused_qkv_a_proj` 按批维切分 + 轻量 NVLS `AllGather`；② `M ∈ (64, 96]` 尾批切更小 `tile_m` 核或对齐调度 | `TP8 @ bs=80`: **`-2.0 ~ -3.5 ms`**<br>（小 `bs ≤ 32` 收益 `< 0.5 ms`） |
| **P2** | **WS-3: MoE `TP → TP+EP` (TEP) 条件启用** | `TP8` 下 `256×256` 窄专家 GEMM 碎片（`W2` 归约维 `K=256`） | 开启 `--enable-expert-parallel`（`DP=1` 无需 Dispatch A2A，仅本地过滤 + `AllReduce`）+ `indexed` 核验证 + EPLB | `TP8 @ bs ≥ 32`: **`-2.0 ~ -4.0 ms`**<br>（`bs < 24` 因路由不均衡可能负收益，须做门控对照） |

---

## 1. Workstream 1（P0）：Head-to-Batch `All-to-All` MLA（Batch-Split MLA）

### 1.1 物理本质与为什么必须做 `All-to-All`
- Hopper SM90 的 `FlashMLA_Sparse` 使用 `wgmma.m64nNkK` 指令，核函数硬约束 `h_q ∈ {64, 128}`（见 `flashmla_sparse.py:725` `_compute_fp8_decode_padded_heads()`）。
- `GLM-5.1` 总头数 `H = 64`：
  - `TP8` 单卡仅 `8` 头 → 补零至 `64` 头（**`87.5%` 计算浪费**），且每卡读取全部 `bs` 条请求的 Top-2048 KV（`8×` 访存冗余）；
  - `TP4` 单卡 `16` 头 → 补零至 `64` 头（**`75.0%` 计算浪费**），`4×` KV 访存冗余。
- `DeepSeek-V3.2` 总头数 `H = 128`：
  - `TP4` 单卡 `32` 头 → 补零至 `64` 头（**`50.0%` 浪费**），`4×` KV 访存冗余；
  - `TP8` 单卡 `16` 头 → 补零至 `64` 头（**`75.0%` 浪费**），`8×` KV 访存冗余。
- 无法靠“把 8 条不同请求的 8 个头拼成 `M = 64`”解决，因为不同请求 KV 不共享；唯有在进入 `FlashMLA_Sparse` 前做 **Head-to-Batch `All-to-All`**，才能**同时实现 0% 头补零浪费与 `1/TP` KV 访存**。

### 1.2 端到端数据流与张量形状变换（以 `GLM-5.1 TP8, H=64, H_local=8` 为例）

设总解码请求数为 `B`，单请求解码查询长度为 `S`（`No-MTP: S=1`，`MTP=1: S=2`），总解码 Token 数 `T = B · S`。利用与 `tp_decode_indexer_split.py` **完全一致的静态请求分片函数** `compute_decode_tp_shard(B, rank, tp_size)`：
\[
[\text{req\_start}_r, \text{req\_end}_r), \qquad B_r = \text{req\_end}_r - \text{req\_start}_r, \qquad T_r = B_r \cdot S
\]
（当 `B < min_reqs` 例如 `B < 2` 或 `B < tp_size` 时直接旁路退回原路径，确保 `bs = 1` 零开销、`T_0` 不回归）。

1. **DSA Indexer（零通信直通！）**：
   - 文件：`vllm/model_executor/layers/sparse_attn_indexer.py`（约第 1137–1245 行）
   - 现况：各卡只算 `[req_start_r : req_end_r)` 的 Top-K，随后调 `allgather_topk_with_fallback()` 拼齐全部 `B` 行。
   - **改动**：当 `batch_split_mla_active == True` 时，**直接跳过 `allgather_topk_with_fallback()`**！每张卡仅保留本地 `topk_indices_local = topk_indices_buffer[tok_start_r : tok_end_r, :2048]`（**直接白赚回原本 78 层 `1.1–2.5 ms` 的 Indexer AllGather 耗时**）。
2. **Q 投影与吸收（保持 `TP` 切分，不改动权重与低截距）**：
   - 文件：`vllm/model_executor/layers/attention/mla_attention.py`（第 1085–1116 行）
   - `q_b_proj` + `torch.bmm(mqa_q_nope, W_UK_T)` + `concat(mqa_ql_nope, mqa_q_pe)` 产出：
     - `mqa_q`: 形状 `(T, H_local, 576)`（`bf16`，连续）。
3. **前向 `All-to-All`（Head → Batch 重分布）**：
   - **触发位置**：`mla_attention.py:1135`（`self.impl.forward_mqa` 调用前，或在 `FlashMLASparseImpl.forward_mqa` 入口）。
   - **变换**：将所有 `tp_size` 张卡的 `(T, H_local, 576)` 按 `T` 维分片 `[tok_start_p : tok_end_p)` 发送给目标秩 `p`，并在秩 `r` 上按头维拼接为：
     - `mqa_q_local`: 形状 **`(T_r, H_total, 576)`**（`bf16`，`H_total = H_local × tp_size` = `64` 或 `128`）。
   - **通信载荷**：`bs = 80, S = 1, TP8` 下单卡发送 `7 × 10 × 8 × 576 × 2 B = 645 KB`；在 8×H20-3e NVSwitch（`~400 GB/s` 双向有效带宽）上理论传输仅 `~1.6 µs`，含内核同步总计约 **`5–8 µs/层`**。
4. **`FlashMLA_Sparse` 局部解码**：
   - **输入**：
     - `q_in = mqa_q_local.view(B_r, S, H_total, 576)`
     - `topk_in = topk_indices_local.view(B_r, S, 2048)`
     - `kv_cache`（Phase 1A 仍复用复制 KV；Phase 1B 切换为本卡独占分片 KV）
   - **关键细节**：
     - 逻辑→物理块表映射 `_convert_logical_to_physical_topk` 仅对本地切片 `[tok_start_r : tok_end_r)` 执行（对应 `req_id_per_token[tok_start_r : tok_end_r]` 与 `block_table`）；
     - 由于 `H_total = 64`（GLM-5.1）或 `128`（DS-V3.2），`_fp8_flash_mla_kernel()` **彻底跳过 `q_padded` 分配与零填充拷贝**；
     - `scheduler_metadata` 由 `(B_r, S, H_total)` 惰性初始化，走已修复的 `(b=B_r, s_q=S)` 路径，全卡 78 SM 1 波均衡拉满；
     - **边界处理（`B_r == 0` 的空分片秩，如 `B = 4, TP8` 的 rank `4..7`）**：跳过 `FlashMLA_Sparse` 调用（输出全零占位缓冲），直接参与逆向 `All-to-All`，避免空张量触发底层 assert。
   - **输出**：`attn_out_local` 形状 `(T_r, H_total, 512)`（`bf16`）。
5. **逆向 `All-to-All`（Batch → Head 重分布）**：
   - 将 `attn_out_local: (T_r, H_total, 512)` 按头维切片 `[:, p*H_local : (p+1)*H_local, :]` 发回给秩 `p` 的 `[tok_start_r : tok_end_r)` 槽位，拼回：
     - `attn_out`: 形状 `(T, H_local, 512)`（`bf16`）。
   - **通信载荷**：`bs = 80, TP8` 下单卡 `573 KB`（同样约 **`5–8 µs/层`**）。
6. **`_v_up_proj` + `o_proj`（保持 `TP` 切分，完全不改）**：
   - `mla_attention.py:1166` `self._v_up_proj(attn_out, out=mqa_output_slice)` → `o_proj`（`RowParallelLinear` + `AllReduce`）。

### 1.3 自定义 SM90 机内 P2P `All-to-All` CUDA 扩展设计（CUDA Graph 安全）

**不要直接用 `torch.distributed.all_to_all_single`（NCCL）做小包解码同步**：78 层 × 2 次 = 156 次调用，NCCL 在 `50–600 KB` 小包上有 `15–25 µs`/次的额外协议延迟（累计吃掉 `2.5–4 ms`）。

**推荐直接复用 `tp_indexer_nvls_ag.cu` 的对称 P2P 内存环设计**（新增 `tp_mla_p2p_a2a.cu` / 并入 `tp_indexer_nvls_ag.cu`）：
- **通信拓扑**：`All-to-All` 是点对点单播（非组播），**不需要 `cuMulticast*`**，仅需现有代码中已经打通的 **`cudaIpcGetMemHandle` / `cuMemExportToShareableHandle` 对称 P2P 映射**（支持 `TP ≤ 8`，与 NVLink 全互联完美匹配）。
- **数据结构（对称 Ring Buffer，4 槽流水消除写后读竞争）**：
  ```cpp
  constexpr int MLA_A2A_SLOTS = 4;
  // 每槽最大容量：max_tokens_per_rank * H_total * 576 * 2B
  // 例：max_B=128, TP=8 -> B_r<=16, H=64 -> 16*64*576*2B = 1.18 MB/槽 -> 4 槽仅 ~4.7 MB/卡！
  struct alignas(128) MlaA2aRegion {
    unsigned long long step_ticket;
    uint32_t _pad0[30];
    uint32_t ready_seq[8][32];  // peer p 写完发给本卡的数据后 release_store step32
    uint32_t done_seq[8][32];   // 本卡读完 peer p 数据后 release_store step32
    // 紧接 4 槽 bf16 payload 区域
  };
  ```
- **单核执行流程（1~4 CTA，例如 `grid = (tp_size - 1, 1, 1)` 或固定 `4` CTA，每 CTA 1024 线程，向量化 `int4` 16B 读写）**：
  1. `atomicAdd(&local_reg->step_ticket, 1ULL) + 1ULL` 获取单调递增 `step32`（**无任何 Host 同步，100% Full CUDA Graph 可捕获与重放**）；
  2. 检查 `step64 > 4` 时等待所有 peer 的 `done_seq[p]` 追上 `step32 - 4`（流控防覆盖）；
  3. **Phase 1（P2P Push）**：本卡线程直接将本地 `src` 中属于 peer `p` 的分片用 `int4` 写入 `peer_ptrs[p]->slots[slot][rank]`（或本地拷贝 `p == rank` 切片）；`__threadfence_system()` 后向 `peer_ptrs[p]->ready_seq[rank]` 执行 `st.release.sys.global.u32`；
  4. **Phase 2（Local Gather）**：轮询 `ld.acquire.sys.global.u32(&local_reg->ready_seq[p]) >= step32`，随后将本卡 `local_reg->slots[slot][p]` 拷入目标输出张量 `dst` 的对应头/批切片，向 `peer_ptrs[p]->done_seq[rank]` 写 `done_seq`。
- **关键兼容项**：
  - 支持非均匀分片（通过 `int32_t shard_starts[9]` 常量数组传入 kernel，CUDA Graph 捕获时每个 `bs` 桶固化自己的静态 `shard_starts`）；
  - 当检测到非全互联 P2P 或 `world_size > 8` 时自动回退到 `dist.all_to_all_single`；
  - 环境变量开关：
    - `VLLM_MLA_TP_DECODE_BATCH_SPLIT=1`（总开关）
    - `VLLM_MLA_TP_DECODE_BATCH_SPLIT_MIN_REQS=4`（低于阈值自动旁路，保护 `bs=1, 2` 极低延迟）
    - `VLLM_MLA_TP_DECODE_P2P_A2A=1`（默认走自定义 P2P，设 `0` 强制走 NCCL 对照调试）。

### 1.4 与 UKV（`kc1_glm_p16_dp4`）的集成要点
1. **Phase 1A（纯计算层集成，零改动调度器/KV 分配）**：
   - 在 `vllm/v1/unified_kv/sparse_mla_split.py` 中，`SparseMLAUnifiedKVDecoder` 原本在 4 张 TP 卡上各自执行 `detect_remote_pages` + `peer_fetch` + `flash_mla_with_kvcache`。
   - 启用 Batch-Split MLA 后，每张 D 卡只需为自己的 `[req_start_r : req_end_r)` 执行：
     - 局部 `topk`（跳过 Indexer `bcast` / `allgather`）→ 局部 `detect_remote_pages` → 局部 `peer_fetch`（Peer-Fetch 请求数降为 `1/4`，且发往本卡的单播量直接降为 `1/4`！）→ `flash_mla_with_kvcache`（`H_total = 64` 零补零！）→ 逆向 `All-to-All`。
   - **注意**：`SparseMLAUnifiedKVDecoder` 当前依赖 `UNIFIED_KV_FULL_STEP_GRAPH=1`（全层单图），自定义 P2P `All-to-All` 的 `step_ticket` 机制与 `tp_indexer_nvls_ag.cu` 一致，天然兼容 Full-Step CUDA Graph；但需注意 **SM90 PDL** 与 **`post_moe` 延迟 `tokbuf_fill`** 仅对本卡分片 `[req_start_r : req_end_r)` 写入本卡 Token Buffer（若采用 Phase 1A 复制 KV，需决定是否仅本地更新或保持全量更新）。
2. **Phase 1B（进阶：Hybrid TP-Linear + DP-Attention，消除 D 端 `4×` / `8×` KV 复制）**：
   - **核心改动**：在 vLLM Scheduler / KV Cache Manager 侧将请求按 `req_idx % tp_size`（或负载最轻秩）静态绑定到某一张 TP 卡的 KV 池，每张 TP 卡仅分配并维护分给自己的请求的 Indexer KV 与 MLA KV（而非全副本）；
   - **巨大收益**：
     - 纯 HBM `TP8` 显存容量直接扩大 **`8×`**（128K `Baseline TP8` 上限从 `bs = 4` 暴涨至 `bs ≈ 32`，彻底超越 `Baseline DP8` 的 `bs = 16`！）；
     - `HiSparse TP8` 的 8× 重复 PCIe 搬运直接降为 `1×`，斜率从 `1.65 ms/req` 骤降至 `~0.35 ms/req`；
     - `UKV TP4` D 端热页驻留率 `r` 从 `12%` 提升至 **`48%–100%`**，直接解除 `DS-V3.2 P96` 的 P 端冷页溢出墙！
   - **前置难度**：涉及 EngineCore 跨 TP 秩独立 `block_table` 管理、P→D NIXL 按目标秩定向拉取以及动态请求增删时的分片表同步，建议**先完成 Phase 1A 拿纯计算 ITL 收益并打通 P2P `All-to-All` 基础设施，再立项 Phase 1B**。

---

## 2. Workstream 2（P1）：非 MoE 线性层优化

### 2.1 `fused_qkv_a_proj` 批维切分（消除 `ReplicatedLinear` 的 `TP×` 重复算力）
- **代码位置**：`vllm/model_executor/models/deepseek_v2.py`（第 1051–1065 行 `DeepSeekV2FusedQkvAProjLinear` / `ReplicatedLinear`，维度 `6144 → 2048 + 576 = 2624`，FP8 权重 `16.1 MB/层`，78 层共 `1.26 GB`）。
- **问题**：当前 8 张 TP 卡每张都对全部 `bs` 行执行 `hidden_states @ W_qkv_a`，在 `bs = 64..80` 跨过 H20-3e `61.7 FLOP/Byte` 拐点后，8 卡重复做 `8×` 有效算力。
- **优化做法**：
  - 在 `bs >= 16`（或 `32`）的 Decode CUDA Graph 中，每张卡仅对本地切片 `hidden_states[tok_start_r : tok_end_r]` 做 `fused_qkv_a_proj`（输出 `(T_r, 2624)`），随后复用 P2P/NVLS `AllGather` 拼回 `(T, 2624)`（`bs = 80` 时单层载荷仅 `80 × 2624 × 2 B = 420 KB`，约 `4–6 µs/层`）；
  - **额外联动**：如果同时启用了 **WS-1A（Batch-Split MLA）**，`kv_a` 写入本卡分片 KV Cache 甚至只需要本地 `T_r` 行！只有 `q_a` 需要 `AllGather`（`328 KB`）喂给 `ColumnParallelLinear` 的 `q_b_proj`。
- **预估收益**：`TP8 @ bs = 64..80` 约 **`-0.8 ~ -1.5 ms`**。

### 2.2 `DeepGEMM` `BLOCK_M = 64` 尾瓦片平滑
- **代码位置**：`vllm/model_executor/kernels/linear/scaled_mm/deep_gemm.py`、`vllm/utils/deep_gemm.py`（`fp8_gemm_nt`）。
- **现象**：72K 剖检证实 `bs = 64 → 80` 跨过 Hopper `wgmma` `BLOCK_M = 64` 分块边界带来 `+2.5 ms`（78L 全部线性层合计）。
- **优化手段**：
  1. **调度层（零代码）**：在在线服务代理层或 `--max-num-seqs` 控制单卡 Decode Token 数 `T = bs × (1 + MTP)` 优先停留在 `64` 的整数倍（如 `≤ 64` 或 `128`）；
  2. **算子层 A/B**：在 `vllm/model_executor/kernels/linear/scaled_mm/` 中测试对 `M ∈ (64, 96]`（或小 `N` 投影）回退至 CUTLASS / cuBLASLt `block_scaled_mm`（检查 `VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER` 或 CUTLASS `tile_m=16/32` 核）是否能抹平 `64 → 80` 的 `+2.5 ms` 阶跃。

---

## 3. Workstream 3（P2）：MoE `TP8 → TP8 + EP8`（TEP）验证与护栏

- **动机**：GLM-5.1 有 256 个路由专家（`moe_intermediate_size = 2048`）。`TP8` 将每个专家切窄为 `256`（`W2` 归约维 `K = 256`），在大 `bs` 下分组 GEMM 利用率不如 `EP8` 的 `32 × 2048` 全宽专家。
- **原理优势（`DP=1` 下的 TEP）**：每张卡已持有全部 `bs` 个 Token 的隐状态，**不需要 Dispatch `All-to-All`**；仅需本地过滤路由到本卡 32 个专家的 Token，计算完毕后执行一次与 `TP8` 完全相同的 `AllReduce`。
- **必须验证的三项护栏**：
  1. **核函数不退化**：检查 `vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py`（第 113–126 行），确保 `--tensor-parallel-size 8 --enable-expert-parallel` 在 `VLLM_HUMMING_MOE_GEMM_TYPE=indexed` 下仍走最快的 `indexed` 核而非带重排开销的 `grouped_contiguous`；
  2. **全 `bs` 交叉点实测**：分别测 `bs = 1, 4, 8, 16, 24, 32, 48, 64, 80`（18L + 30L 差分），定量确认小 `bs`（`1..16`）的路由木桶损失（理论最大/均值 `1.48×–2.55×`）与大 `bs`（`32..80`）的净收益（预计 `-2 ~ -4 ms`）；
  3. **真实流量热点防护**：在线压测前必须验证开启 **EPLB**（Expert Parallelism Load Balancer）或统计真实 trace 的跨秩负载极差，避免真实语料下某几张卡成为永久热点。

---

## 4. 新 Session 推荐实施路线图与验收门禁

### 阶段 1：独立 P2P `All-to-All` 内核开发与单测（预计 0.5 天）
1. 基于 `/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull_tp_idx_ext/tp_indexer_nvls_ag.cu` 编写对称 P2P `All-to-All` 核函数（支持 `bf16` 任意 `(T, H_local, D)` ↔ `(T_r, H_total, D)`，非均匀分片，4-slot ring，CUDA Graph 安全）。
2. 在 8×H20-3e 上用 `torchrun --nproc_per_node=8` 跑独立单测：
   - **正确性**：`bs ∈ {2, 3, 4, 7, 8, 12, 16, 20, 31, 32, 40, 48, 64, 80}` × `S ∈ {1, 2}` × `D ∈ {576, 512}`，与 `dist.all_to_all_single` 参考实现 **bitwise 精确一致**；
   - **CUDA Graph 稳定性**：捕获后连续重放 `2000×` 验证 ring slot 回绕无死锁、无脏数据；
   - **微基准**：确认 `bs = 80, D = 576` 单次 `All-to-All` 延迟 `≤ 10 µs`（`bs = 32` `≤ 6 µs`）。

### 阶段 2：WS-1A 接入 `hisparse_pp_pull_tp_idx` 并验证 72K/128K 外推（预计 0.5–1 天）
1. 修改 `sparse_attn_indexer.py`（Batch-Split MLA 激活时跳过 `allgather_topk`）、`mla_attention.py` / `flashmla_sparse.py`（在 `forward_mqa` 前后插入 P2P `All-to-All` 并仅对本地分片执行 `topk` 映射与 `_fp8_flash_mla_kernel`）。
2. **正确性门禁**：在 `bench_glm51_tp8_vs_dp8_unified.py` 上跑真实 78L `Baseline TP8`：
   - `bs = 1` 短 QA（`19×27=513`）；
   - 4 并发 + **16 并发**（在截断层或短上下文下）Needle Recall 100% 通过，验证 `bs ≥ 8` 跨卡转置精度无损。
3. **性能验证**：重跑 128K `baseline_tp8_{18L, 30L, 12L, 6L}`（对照 `/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_128k_5way_20261130/`）：
   - **验收目标**：`bs = 1..4` 零回归（`±0.1 ms`）；`bs = 32` 降 `≥ 3.5 ms`；`bs = 80` 降 `≥ 10 ms`（校准 78L ITL 从 `57.3 ms` 压至 `≤ 47 ms`，`bs = 16..80` 斜率从 `0.481` 压至 `≤ 0.34 ms/req`）。

### 阶段 3：WS-2 & WS-3 快速 A/B 消融（预计 0.5 天）
1. 在阶段 2 基础上单独开关 **WS-3 (`--enable-expert-parallel`)** 跑 `baseline_tp8_18L` (`bs=1..48`)，确认 `humming` 核形态及交叉点 `bs`；
2. 单独验证 **WS-2 (`fused_qkv_a_proj` 批维切分)** 与 `BLOCK_M=64` 尾瓦片替代核在 `bs=64, 80` 的净增益，仅保留净增益 `> 1.0 ms` 且无小 `bs` 回归的改动。

### 阶段 4：将收益迁移至 UKV 主线（`kc1_glm_p16_dp4`）与 Phase 1B 预研
1. 将阶段 1–2 的 Batch-Split MLA 接入 `vllm/v1/unified_kv/sparse_mla_split.py`（支持 `TP4` + `MTP=1` + `Full-Step Graph`），先验收 GLM-5.1 & DS-V3.2 离线定批 ITL 与在线 `20ms` 严苛档 Goodput；
2. 若需进一步打破 `DS-V3.2 P96` P 端显存溢出壁垒与 `4P4D` D 端容量墙，再基于阶段 1 的 `All-to-All` 通道推进 **WS-1B（D 端 KV 按请求分片）**。
