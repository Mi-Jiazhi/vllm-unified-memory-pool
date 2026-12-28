# MiniMax-M3 Unified KV 支持与性能优化计划（No-MTP）

- **日期**：2026-11-24
- **基线 Worktree / 分支**：`/dockerdata/wt-ukv-glm51-dp4`（`ukv-glm51-dp4ep4` @ `0d824e1132`）
- **目标模型**：`MiniMaxAI/MiniMax-M3`（`MiniMaxM3SparseForConditionalGeneration` / `MiniMaxM3SparseForCausalLM`，纯文本 `--language-model-only`）
- **范围约束**：**不包含 MTP / 推测解码**（严格锁定 `decode_query_len == 1`，不处理 draft 层分组与多行去重）

---

## 1. 宏观原理：块级稀疏 GQA 与 Token 级稀疏 MLA 的系统性差异

把面向 GLM-5.1（Token 级稀疏 MLA）沉淀的 Unified KV 全栈优化迁移到 MiniMax-M3（Block 级稀疏 GQA），首先要区分两类稀疏注意力在**访存粒度、并行拓扑、前向依赖图、KV 内存布局**四个维度上的本质差异：

1. **稀疏粒度与页利用率**
   - **Token 级稀疏 MLA（GLM-5.1）**：索引器从历史中挑选 2048 个离散 token，落到数百个非驻留页中，每页往往仅有 1–4 个命中 token。如果不做子页裁剪，互联带宽和暂存区（Staging Arena）的 80%–90% 都会被未选中的冷 token 浪费。因此衍生出**16-token 缩页、按行掩码拷贝（`copy_mode 9`）、按 Token 紧凑寻址暂存（`staging_addressing="token"`）、Token-Granular Miss Buffer**。
   - **Block 级稀疏 GQA（MiniMax-M3）**：索引器以完整的 128-token 稀疏块为单位挑选 `topk = 16` 块（1 块 = 1 KV 物理页），注意力消费选中页内全部 128 个 token（**页内有效率 100%**）。因此既不可缩页也无需行掩码/Token Buffer；其数据面性能的核心是**整页大块 TMA 流水深度、单步元数据融合、本地/远端计算与 P2P 传输重叠、以及全步静态 CUDA Graph**。

2. **张量并行下的 KV 拓扑：复制型扇出（1-to-K） vs. 分片型点对点（1-to-1）**
   - **MLA** 跨 TP 全量复制 KV，Prefill 可采用 `DP4+EP4 (attn TP=1)`，Decode 采用 `TP4`，形成 1 个 Prefill 源向 4 个 Decode 副本广播同一份字节的扇出墙，因此需要 **NVLS 硬件多播、TP0 单点索引 + P2P top-k 广播、多生产者扇入**。
   - **GQA** 的 `num_key_value_heads = 4`、`sparse_num_index_heads = 4`。当 `TP = 4` 时，每个 TP rank 持有互不相交的 1 个 KV head 和 1 个 index head，各 Decode rank 选出的稀疏页与所需字节均不同，**天然不适用同数据多播**。在对称 `P = PP2 × (TP4+EP4) → D = PP2 × (TP4+EP4)` 拓扑下，`P(pp, tp=r) → D(pp, tp=r)` 形成 4 条独立 1-to-1 NVLink 通道，无 1-to-K 发送端拥塞。

3. **前向计算依赖图（Attention DAG）**
   - **MLA** 在索引器后有独立的 `W_UK` Query Absorption BMM 与 KV 写入解耦窗口，可把 `concat_and_cache` + `Q-absorb` 分叉至侧流与 DPM 并行。
   - **GQA** 在索引器前已通过单次融合内核完成 Q/K/V + index_q/index_k 的 QK-Norm、RoPE 与 KV 写入，无独立 `W_UK` 吸收步骤；其核心重叠窗口位于 **索引器 top-k 归约 → 未命中发布（SM90 PDL）** 以及 **本地驻留页注意力计算 ↔ 远端缺页 NVLink P2P 拉取**。

4. **KV Layout 五维结构差异（详见 §3）**
   - 块大小由“异构缩页（64 + 16）”变为“同构大页（128）”；
   - 页内形态由“扁平潜变量行 `[tokens, 656]`”变为“K/V + Head 五维张量 `[2, 128, H_kv, 128]`（物理 NHD/HND）”；
   - **通用打包池（Universal Block Pool）出现块级稀疏特有的 2:1 跨区宽度失衡**（同块长下主 KV 含 K+V，索引器仅含单头 K），若不做处理，BF16+BF16 或 FP8+FP8 下 Decode 端有效 KV 显存将白白损失 **35.7%**；
   - Staging 采用**整页寻址**（`bs=32 × 16 页 × 8 分区 × 64 KiB` 仅 256 MiB，FP8 仅 128 MiB）；
   - 不需要 Token Buffer。

---

## 2. 仓库现状调研与模型规格

### 2.1 模型结构与本地缓存权重

本地 `/dockerdata/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-M3` 存在两个完全一致的 snapshot（`8f11016727d9e05be3ca12d45ce8ad88ccb2bafe`、`d95e30cb912fe3021bb9c2ba66a8ce60b6c937a9`）：

| 属性 | GLM-5.1-FP8（已深度优化） | MiniMax-M3（目标） |
| --- | --- | --- |
| 架构类 | `GlmMoeDsaForCausalLM` | `MiniMaxM3SparseForConditionalGeneration` / `CausalLM` |
| 层分布 | 78 层（3 稠密 + 75 MoE），78 层全稀疏 MLA | 60 层（`0..2` 稠密 GQA+MLP，`3..59` 共 **57 层**稀疏 GQA+MoE） |
| 注意力几何 | MLA `h_q=64, kv_lora=512, rope=64` | GQA `h_q=64, h_kv=4, head_dim=128`（GQA 组=16） |
| 索引器几何 | `index_n_heads=32, dim=128, topk=2048` | `sparse_num_index_heads=4, dim=128, topk=16 blocks, block_size=128` |
| 权重精度与体积 | FP8 block-quant（支持 Humming MoE） | **BF16**，全量 809.5 GiB，`--language-model-only` ~799 GiB（0 scale keys） |
| 主 KV 页几何（TP4） | `fp8_ds_mla`，`page=16`，**10.5 KiB/页**（跨 TP 复制） | BF16 `page=128`，**64 KiB/页**；FP8 `page=128`，**32 KiB/页**（每卡 1 KV head） |
| 索引器页几何 | `page=64`，8.25 KiB/页（FP8 + scale） | BF16 `page=128`，**32 KiB/页**；FP8 `page=128`，**16 KiB/页**（单共享头） |
| 推荐 H20-3e (141 GiB) 拓扑 | `P=PP2×(DP4+EP4) → D=PP2×TP4` | **`P=PP2×(TP4+EP4) → D=PP2×(TP4+EP4)`**（单卡权重 ~100 GiB，**零 CPU Offload**） |

> 注：原 `pd_minimax_m3_run/run_minimax_m3_pd.sh` 在 4 卡/角色上受 200 GiB/卡权重限制被迫开启 `--cpu-offload-gb 100 --offload-backend uva`，仅适用于功能精度冒烟；真实性能评估与调优应基于 **16 卡（2 节点）`PP2 × (TP4+EP4)` 零 offload 拓扑**。

### 2.2 当前代码库中 MiniMax-M3 已具备的基础 vs. 缺失的 GLM-5.1 优化

本 worktree 在早期提交 `33b426d61d` 已合入 MiniMax-M3 第一版基础 UKV 功能（`BlockSparseAttentionSpec`、`_split_unified_kv_partial_groups`、`MiniMaxM3IndexerImpl.observe_warm_pages`、`vllm/v1/unified_kv/sparse_gqa_split.py`、`TWO_SOURCE` 版 `_gqa_sparse_decode_kernel`、packed HND reshape 及 `fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu` 步长修复），但落后于随后为 GLM-5.1 做的全部深度优化（`d93c53724e..0d824e1132`），主要存在 **7 个性能与能力缺口**：

1. **逐层 Graph Break + 6 个 eager kernel + 阻塞式 `wait_stream`（0% 本地/远端重叠）**：
   - `vllm/models/minimax_m3/nvidia/model.py:624` 标记 `@eager_break_during_capture(always=True)`。
   - 每稀疏层执行：`BreakableCUDAGraph` 截断 → `MiniMaxM3IndexerTritonImpl._decode_graphs` 重放 → `SparseGQAUnifiedKVDecoder.forward()` 依次发射 `_row_topk`、`detect_compact_global`、`mark_miss_pages`、`build_and_publish_plan`、`map_staging_token_indices`、侧流 `ukv_wait_completion` → **主流阻塞 `provider.wait_stream(prepared)`** → `_tail_graphs`（`_resolve_sources_kernel` + `_gqa_sparse_decode_kernel` + `_merge_topk_attn_out_kernel`）。
   - PP2 单阶段（30 层）每步产生 **~90 次 `cudaGraphLaunch` + ~180 次 eager kernel launch**（GLM-5.1 仅 **1 次 `cudaGraphLaunch`/步**）。
2. **堆叠块表与 PP HBM Shadow 排除 `BlockSparseAttentionSpec`**：
   - `vllm/v1/worker/gpu_model_runner.py:9450` 的 `_compute_stacked_block_table_families` 硬编码 `isinstance(layer_spec, MLAAttentionSpec)`，导致 M3 无法使用堆叠块表、批量 `compute_slot_mapping` 与 `UNIFIED_KV_PP_STACKED_BLOCK_TABLE_SHADOW=1`。
3. **稳态解码元数据刷新（Steady-Decode Refresh）缺失**：
   - `MiniMaxM3SparseMetadataBuilder`、`MiniMaxM3IndexerTritonMetadataBuilder` 及 PP0 稠密层的 `FlashAttentionMetadataBuilder` 均未实现 `supports_steady_decode_refresh` / `refresh_steady_decode`（及 `build_stacked_view` + 批量 `_flush_is_valid`）。
4. **守恒池（`UNIFIED_KV_CONSERVE_POOL=1`）与写回路径未接通**：
   - `vllm/v1/unified_kv/sparse_gqa_split.py:201` 显式抛出 `NotImplementedError`；
   - `vllm/v1/unified_kv/worker_placement.py:836` 的 `_scan_writeback_step_cohorts` 未扫描 `MiniMaxM3SparseAttention`；
   - `vllm/v1/unified_kv/staging_registry.py:145,740` 的 `_resolve_staging_units` 仅放行 `is_token_sparse_mla_spec`。
5. **通用打包池在 BF16+BF16 / FP8+FP8 下存在 2:1 跨区宽度失衡**：
   - 造成 PP1 端 Decode KV 容量 **35.7% 内部碎片浪费**（详见 §3.2）。
6. **`copy_mode 6` 在 64 KiB 大页下退化为 `kRing = 1` 无流水线**：
   - `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu:6556`（`ukv_pc_pipeline_copy`）在 Hopper 228 KiB opt-in SMEM 下仅容纳 3 个 64 KiB 槽位，分给 3 个 consumer warp 后每 warp 只有 1 个槽位，丧失 TMA load/store 双缓冲重叠。
7. **FP8 主 KV 与 Hopper FP8 Indexer 存在阻断点**：
   - `tests/kernels/test_fused_minimax_m3_qknorm_rope_kv_insert.py` 存在 8 个 `test_sparse_full[fp8-*]` 既有失败；
   - `vllm/models/minimax_m3/common/indexer.py:610`（`select_indexer_impl_cls`）在非 SM100 平台拒绝 `indexer_kv_dtype="fp8"`，尽管 `_decode_index_score_kernel` 已实现 FP8 加载 + FP32 累加。

---

## 3. KV Layout 深度设计与定量分析（GLM-5.1 vs. MiniMax-M3）

### 3.1 五维 KV Layout 对比

| 布局维度 | GLM-5.1（Token 级稀疏 MLA） | MiniMax-M3（Block 级稀疏 GQA，TP=4） |
| --- | --- | --- |
| **逻辑/物理页长** | 异构：主 KV 缩至 `block_size=16`，索引器保持 `64` | **同构大页**：稠密/稀疏主 KV/索引器统一 `block_size=128`（受稀疏块大小硬绑定） |
| **单页物理形状** | `(B, 16, 656)` `uint8`，每 token 连续一行，无 head/KV 轴 | 主 KV `(B, 2, 128, 1, 128)`（物理 NHD/HND，packed 下先按物理形状 view 再 permute）；索引 `(B, 128, 128)` |
| **打包区域宽度比** | Region 0（39 索引 `322 KiB`）vs Region 1（39 主 `400 KiB`）≈ **1 : 1.24**（天然接近平衡，总碎片 ~7.5%） | BF16+BF16：Region 0（`960 KiB`）vs Region 1（`1,920 KiB`）= **1 : 2.00**（严重失衡，Decode 浪费 **35.7%**） |
| **Staging 寻址** | `addressing="token"`（`copy_mode 9` 行引擎，按选中 token 紧凑排布） | **`addressing="page"`**（`copy_mode 6` 整页 TMA，槽位布局与主 KV 页完全同构） |
| **辅助缓存池** | `TokenBuffer`（每请求固定 bundle 块存零散冷页热 token） | **无**（整页级 Hot/LRU 替换已覆盖热点复用） |

### 3.2 通用打包池（Universal Block Pool）2:1 失衡问题与两种零碎片方案

在 `vllm/v1/core/kv_cache_utils.py:1507-1680` 中，所有物理块来自同一片定长步长（`block_stride = max(region_bytes)`）的连续显存。PP2 下 `PP0` 含 `3 稠密 + 27 稀疏 + 27 索引`（权重少 3 个 MoE 层，更轻），`PP1` 含 `30 稀疏 + 30 索引`（权重更重且区域更宽，**决定全局 `min(num_blocks)`**）。

对比 PP1 在三种 KV/Index 精度配置与 **Partial 子绑定（Sub-Bundling, `K` 路拆分）** 下的精确内存账（Decode 侧按 `UNIFIED_KV_RESIDENT_PAGE_RATIO=0.4`）：

| 精度组合（主 KV / 索引） | 布局策略 | PP1 各 Region 宽度（KiB） | `block_stride` | Prefill 耗用 / 128 tok（碎片） | Decode 耗用 / 128 tok（碎片） | 相对现行 BF16 Decode 容量 |
| --- | --- | --- | --- | --- | --- | --- |
| **BF16 (64K) / BF16 (32K)** | 现行 2-Region（`K=1`） | Full `960` \| Partial `1,920` | `1,920 KiB` | `3,840 KiB`（浪费 25.0%） | `2,688 KiB`（浪费 **35.7%**） | **1.00×** |
| **BF16 (64K) / BF16 (32K)** | **3-Region（`K=2` 子绑定 `15+15`）** | Full `960` \| P0 `960` \| P1 `960` | **`960 KiB`** | **`2,880 KiB`（0.0%）** | **`1,728 KiB`（0.0%）** | **1.56×（+55.6%）** |
| **FP8 (32K) / BF16 (32K)** | **现行 2-Region（`K=1` 天然平衡）** | Full `960` \| Partial `960` | **`960 KiB`** | **`1,920 KiB`（0.0%）** | **`1,344 KiB`（0.0%）** | **2.00×（+100%）** |
| **FP8 (32K) / FP8 (16K)** | 现行 2-Region（`K=1`） | Full `480` \| Partial `960` | `960 KiB` | `1,920 KiB`（浪费 25.0%） | `1,344 KiB`（浪费 35.7%） | 2.00× |
| **FP8 (32K) / FP8 (16K)** | **3-Region（`K=2` 子绑定 `15+15`）** | Full `480` \| P0 `480` \| P1 `480` | **`480 KiB`** | **`1,440 KiB`（0.0%）** | **`864 KiB`（0.0%）** | **3.11×（+211%）** |

#### Partial 子绑定（Sub-Bundling）实现原理与约束
- **机制**：将部分驻留稀疏层均分为 `K` 个不相交子集合（`K=2` 时 PP0 为 `14+13` 层、PP1 为 `15+15` 层），在 `partition_packed_regions` 中作为 `K` 个互斥区域（偏移各自从 0 起步）；每个子集合拥有独立的 `C4ABundleAllocator`，全部从同一个共享 `BlockPool` 申请物理块。单层张量仍然保持严格恒定的 `block_stride`。
- **数据面零改动**：在 `UNIFIED_KV_CONSERVE_POOL=1` 下，`vllm/distributed/kv_transfer/kv_connector/v1/nixl/peer_fetch_negotiation.py:1376-1406` 的 `_install_rows` **已按层独立安装每个层的物理块行**到 `args.block_rows`，GPU 内核 `ukv_resolve_page` 按 `(physical_block_id * frame_stride_bytes + layer_offset)` 寻址，对不同子绑定区使用不同 `block_id` 完全透明，**无需修改任何 C++/CUDA 拷贝协议**。
- **重要不变式**：`UNIFIED_KV_CONSERVE_POOL=0` 时 `_assert_peer_fetch_groups_agree` 要求所有层共享单一行列表，因此 **`K > 1` 子绑定显式门控于 `conserve_pool == True`**（或 `UNIFIED_KV_PARTIAL_SUB_BUNDLES=1` 时回退原单区行为）。

### 3.3 GQA 页内头耦合与对称 TP 选型说明
- 在 `TP=4` 时每卡恰好持有 `1 个 KV head + 1 个 index head`，页内 `[2, 128, 1, 128]` 退化为单头连续 `[K | V]`，既无跨头 over-fetch，也不存在 NHD vs. HND 差异。
- 若未来需跑 `TP=2`（2 KV heads/rank），不同 index head 会选出不同页导致单页打包传输放大，首版以 `TP=4` 为标准配置。
- 若未来需跑非对称 `P=DP4(TP1) → D=TP4`，常规 `[2, H=4, N=128, D=128]` 中单头 K 与 V 物理不连续，需要新增 Head-Outermost 布局 `[H, 2, N, D]` 与多生产者扇出；由于对称 `PP2 × (TP4+EP4)` 已可零 offload 驻留且提供 4 条满速 1-to-1 NVLink 通道，本计划不将非对称 DP→TP 纳入主路径。

---

## 4. GLM-5.1 全量优化项的可迁移性分级矩阵

### 4.1 第一类：架构无关，直接复用（零代码或仅配置启用）

| 优化项 | 来源提交 | 说明与 M3 生效条件 |
| --- | --- | --- |
| Decode 主机热路径（WP-D1/D2/D3/D4） | `859acbacb8` | `UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1`（`--language-model-only` 下 `uses_mrope=False` 直接生效）、`UNIFIED_KV_NIXL_BG_BUILD_DESCS=1`、`UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP`、append-stable 行表与 NumPy 暖页校验 |
| 非阻塞消费者通知轮询 | `859acbacb8` | `UNIFIED_KV_NIXL_NONBLOCK_NOTIF_POLL=1`（防止后台暖页描述符锁阻塞 decode 步） |
| 步首准入 drain + Gloo CPU fault 共识 + 解码尾部 Graph | `aff2b0f82a` | `UNIFIED_KV_DRAIN_AT_STEP_START=1`、`_precapture_tail_graphs`（`compute_logits` + greedy sampler） |
| Group 0 大帧暖读分块 | `aff2b0f82a` | `UNIFIED_KV_WARM_FRAME_CHUNK=256`（防止 ~1 MiB 帧突发读取饿死活跃 decode peer-fetch） |
| Prefill 调度与外部存储优化 | `5c87694847`, `38c71fd5c3`, `052cc4bb39`, `22ba8db74f` | `UNIFIED_KV_PRODUCER_SJF=1`、`UNIFIED_KV_FIT_CHUNKS_TO_KV`、`UNIFIED_KV_EARLY_PEER_FETCH_INSTALL`、`UNIFIED_KV_POST_DISPATCH`、`UNIFIED_KV_PREEMPT_RESUBMIT=1`、最终块防退化 + 尾页 pin |
| PP 解码节拍与异步通信 | `2b95951185`, `399d88b90a`, `fbb8f3c40f`, `759f03d5aa` | `VLLM_PP_DECODE_CADENCE`、分相位持久 batch、异步 PP 元数据、`VLLM_PP_MAX_PENDING_SENDS`、`UNIFIED_KV_ASYNC_TABLE_COMMIT=1`、`UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1`（Group 0） |
| 稳定性与容量上限修复 | `997f8fa9ce`, `a9e8511b64`, `9eb4cea51a`, `0b12bbf220`, `c9ec14f91d` | `LayoutGraphCache` pool 保护、256 层 swapped-block ring、16384 页 CSR 升序（M3 page=128 支持达 2M token）、PP 抢占修复 |
| Humming MoE + SM 预留（未来 FP8/MXFP8 权重） | `f830f269c5`, `d4cb653886` | `humming/activation.py` 已支持 `SWIGLUOAI_UNINTERLEAVE`；当前 BF16 权重走 Triton MoE，未来换量化权重可直接启用 `--moe-backend humming` + `VLLM_HUMMING_MOE_RESERVED_SMS` |

### 4.2 第二类：机制通用，需按块级 GQA 特化移植（本计划核心工作）

| 优化项 | 对应 GLM-5.1 来源 | MiniMax-M3 移植设计与预期收益 |
| --- | --- | --- |
| **堆叠块表 + PP HBM 影子副本** | `ad28b0de06` (P0-B) | 泛化 `_compute_stacked_block_table_families` 支持 `BlockSparseAttentionSpec`，消减 PP 切换时多 MB 块表 H2D 至 KB 级 |
| **稳态解码元数据刷新** | `085f3e4860`, `aff2b0f82a` | 为 `MiniMaxM3SparseMetadataBuilder`、`MiniMaxM3IndexerTritonMetadataBuilder`、`FlashAttentionMetadataBuilder` 补齐 `build_stacked_view` + 批量 `_flush_is_valid` + `refresh_steady_decode` |
| **守恒池 + 异步写回 + Hot 驱逐 + APC/C4A 重排** | `d93c53724e`, `4061d1270a` | 打通 `SparseGQAUnifiedKVDecoder` 与 `worker_placement.py` 的 native writeback 链路，解锁 `CONSERVE_POOL=1`、`hot` 置换与生产侧缓存复用 |
| **KV Layout：Partial 子绑定（`K=2`）** | M3 块级稀疏特有 | 消除 BF16+BF16 / FP8+FP8 下 2:1 跨区宽度失衡，**Decode 显存容量 +55.6%，Prefill +33.3%** |
| **Route A 等价：单核 GQA DPM + SM90 PDL** | `19e5a9a089`, `ed6c3521f9`, `6fd148f3b3` | 新建 `ukv_detect_publish_resolve_gqa_kernel`，直接吃 16-block `topk_pages`、绕过 16384 页位图扫描、PDL 紧贴 `_topk_index_merge_kernel`，6 kernel → 1 kernel（**~45–60 µs/L → ~3–6 µs/L**） |
| **Route C 等价：本地/远端重叠注意力** | `2d027e7658` | 消除阻塞 `wait_stream`：先 `LOCAL_ONLY` Triton pass（与 NVLink 拷贝并行）→ 图内 `wait_completion_in_stream` → `REMOTE_ONLY` pass → 复用原 merge 核（`bs<=16` 保持逐位一致） |
| **全步单张静态 CUDA Graph** | `8484d0b4c3` | 泛化 `FullStepUKVGraphManager` + 新增 `GqaDpmBatchUpdater`，旁路内层 `_decode_graphs`/`_tail_graphs` 嵌套，PP stage 30 层合并为 **1 次 `cudaGraphLaunch`/步** |
| **64 KiB 大页 `copy_mode 6` 子块流水** | M3 大页特有 | 将 64 KiB 页拆为 2×32 KiB / 4×16 KiB TMA 传输单元，SMEM 槽位从 3 扩至 6–12，恢复 `kRing=2..4` 真双缓冲 TMA 流水 |
| **FP8 主 KV + Hopper FP8 Indexer** | — | 修复 `fused_minimax_m3_qknorm_rope_kv_insert` FP8 单测，放开 Triton Indexer FP8，获得 **2×–3.11× KV 容量 + 2× Peer-Fetch 带宽** |
| **Route B（`VLLM_COMPILE` + Breakable Graph）** | `19e5a9a089` | **可选低优先级**：M3 已手写融合 QK-norm/RoPE/KV-insert 与 AR+GemmaRMSNorm，待 Milestone 3+4 后看 trace 决定是否投入 |

### 4.3 第三类：绑定 MLA / Token 级稀疏，明确不移植

- **16-token 缩页（`UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16`, `89692ca849`）**：M3 稀疏核固定 `block_size=128`。
- **`copy_mode 9` 行掩码拷贝 & `token` 寻址暂存（`45aa992b85`, `ba663a7c3f`）**：块级稀疏页内利用率 100%，无冷 token 可裁。
- **Token Buffer & `post_moe` `tokbuf_fill`（`d93c53724e`, `6fd148f3b3` Lever 1）**：无零散单 token 复用层次。
- **FlashMLA 单遍补丁 / Q-Absorption 侧流分叉 / 延迟 `concat_and_cache_ds_mla`（`6fd148f3b3` Lever 3）**：GQA 无 `W_UK` 吸收，且融合 insert 需在 indexer 前输出 `index_q`。
- **Route 2 NVLS 硬件多播 & TP0 广播 / 从卡跳过索引器**：TP=4 时每 rank KV 头与索引头互异（仅未来若跑 Decode TP=8 时在 2-way 副本对内有意义）。
- **DSV4 Compressor Halo & `UNIFIED_KV_PP_BALANCED_WINDOW_GROUPS`**：M3 无滑动窗口 / 压缩层。
- **全部 MTP / 推测解码优化**（按需求排除）。

---

## 5. 分阶段实施路线（5 个里程碑）

建议从 `/dockerdata/wt-ukv-glm51-dp4` 的稳定提交切出独立 worktree（如 `/dockerdata/wt-ukv-minimax-m3`，分支 `ukv-minimax-m3`）推进。所有精度门禁**必须在生产配置下运行**（关闭 `UNIFIED_KV_DEBUG_CHECK_FAULT`、`UNIFIED_KV_DEBUG_VERIFY_PAGES`、`UNIFIED_KV_SPLIT_STATS_EVERY`），以严格 **logprob margin** 而非仅 argmax 验收。

### Milestone 0：基线回归与 `PP2 × (TP4+EP4)` 零 Offload 基准（1–2 天）

**目标**：验证当前基线 MiniMax-M3 UKV 正确性，建立 16 卡（2 节点）无 CPU offload 的性能基线与首份 `torch.profiler` trace。

- **具体任务**：
  1. 运行既有 MiniMax-M3 单测与共享单测基线：
     - `tests/v1/unified_kv/test_minimax_m3_grouping.py`
     - `tests/v1/unified_kv/test_minimax_m3_split_attention.py`
     - `tests/kernels/test_fused_minimax_m3_qknorm_rope_kv_insert.py::test_sparse_insert_packed_layout`
  2. 更新 `pd_minimax_m3_run/run_minimax_m3_pd.sh` 默认模型路径至当前缓存 snapshot（`8f11016727...`），并新增 `pd_minimax_m3_run/run_minimax_m3_pp2_pd.sh` 支持 `P=PP2×(TP4+EP4) → D=PP2×(TP4+EP4)`（无 `--cpu-offload-gb`，开启全部 §4.1 架构无关宿主/调度/PP 开关）。
  3. 核验 PP2 下 `kv_cache_utils.py` 跨阶段分组投影、`MiniMaxM3Model` 跨 PP stage 前向与 `PeerFetchNegotiator.packed_layout()` 握手。
- **验收门禁**：
  - `UKV=0` vs `UKV=1 (CONSERVE_POOL=0)` 在 PP2×TP4 上 `tests/models/minimax_m3/run_unified_kv_pd_regression.py`（bs=1/2）**严格 margin 逐位一致**，`remote_page_count_peak > 0`。
  - 采集基线 `torch.profiler`（记录单层 metadata / wait / attend / graph launch 次数与 TPOT）。

### Milestone 1：宿主与块表零开销——堆叠块表、PP HBM Shadow 与稳态元数据刷新（2 天）

**目标**：消除逐层块表 commit/slot_mapping、PP 切换大块 H2D 及每步 30+ 组元数据重建。

- **改动文件**：
  1. `vllm/v1/worker/gpu_model_runner.py`：
     - `_compute_stacked_block_table_families`（约 L9448）：将 `isinstance(layer_spec, MLAAttentionSpec)` 泛化为 `is_sparse_main_spec(layer_spec)`；`key` 中 `getattr(layer_spec, "compress_ratio", 1)` 与 `layer_spec.storage_block_size` 兼容 `BlockSparseAttentionSpec`。解锁 `UNIFIED_KV_PP_STACKED_BLOCK_TABLE_SHADOW=1`。
  2. `vllm/models/minimax_m3/common/sparse_attention.py`：
     - `MiniMaxM3SparseMetadataBuilder` 新增 `stacked_view_takes_step_objects = True`、`build_stacked_view(template, cm, step_objects)`（复用 `sparse_mla_split._flush_is_valid` 批量 Triton 生成 `is_valid`）。
     - 新增 `steady_decode_refresh_multi_layout = True`、`supports_steady_decode_refresh(metadata)`（限定纯单 token decode：`num_prefills == 0`、`decode_query_len == 1`）与 `refresh_steady_decode(...)`。
  3. `vllm/models/minimax_m3/common/indexer.py`：
     - `MiniMaxM3IndexerTritonMetadataBuilder` 新增 `steady_decode_refresh_multi_layout = True`、`supports_steady_decode_refresh` 与 `refresh_steady_decode`（原地更新 `context_len_buffer` 及返回更新后的 `max_seq_len`）。
  4. `vllm/v1/attention/backends/flash_attn.py`：
     - `FlashAttentionMetadataBuilder` 新增纯单 token decode 的 `steady_decode_refresh_multi_layout = True`、`supports_steady_decode_refresh` 与 `refresh_steady_decode`（更新 `max_seq_len` 及在 `aot_schedule` 下刷新 `scheduler_metadata`），确保 PP0 前 3 层稠密层不阻断整阶段 `_record_steady_decode_attn_plan`。
- **验收门禁**：
  - 单测验证 M3 堆叠家族创建、PP HBM shadow D2D 与 PP0/PP1 steady-decode refresh 命中。
  - Profiler 确认块表单 microbatch H2D 降至 KB 级，宿主 `r.meta` 开销显著下降，严格 margin 100% 一致。

### Milestone 2：守恒显存池（`CONSERVE_POOL=1`）+ 异步写回 + Partial 子绑定布局优化（3–4 天）

**目标**：打通 M3 池守恒与生产侧缓存闭环，并通过 Partial 子绑定消除 2:1 跨区内部碎片（+55.6% Decode 容量）。

- **2A. 守恒池与异步写回**：
  1. `vllm/v1/unified_kv/sparse_gqa_split.py`：
     - 移除 `__init__` 中对 `conserve_pool` 的 `NotImplementedError`。
     - 在 `forward()` 接入 `provider.drain_pending_remaps(wait=True, layer_name=self.layer_name)`、`get_conserve_admission_pipeline(ukv.worker_lru)`、`get_bg_copy_worker()`、`plan_pipeline.retire_staging_partition(partition)`、`plan_pipeline.submit_writeback(...)`（传 `self._persistent_view(kv_cache)` 与 `get_prepared_writeback_layer(...)`）、`admission_plan.arm()`、`provider.release_after_current_stream(prepared, stream_ordered_reuse=True)` 以及步级 `_staging_claim`。
  2. `vllm/v1/unified_kv/worker_placement.py`：
     - 新增 `_split_gqa_writeback_layers` / `_split_gqa_writeback_candidates` 并挂入 `_scan_writeback_step_cohorts`，让 `MiniMaxM3SparseAttention` 复用 `start_unified_kv_writeback_step_prepare` 后台线程与 native writeback ledger（传入 `persistent_page_view(layer.kv_cache, block_size)`，与 `SparseGQAUnifiedKVDecoder` 共享同一 view 缓存以避免 `is not` 指针失配）。
  3. `vllm/v1/unified_kv/staging_registry.py`：
     - `_resolve_staging_units`（L145）与校验（L740）将 `is_token_sparse_mla_spec` 泛化为 `is_sparse_main_spec`，使整页 M3 支持 `staging_units = 2 * partitions` 步级精细声明。
  4. 启动参数适配：PP2 下 `UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS >= 30`（单机 57 层 `>= 57`），合理配置 `UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC`（如 64–128，控制 64 KiB 页 scratch 显存 ≤ 120–240 MiB）。
- **2B. Partial 子绑定布局优化（`UNIFIED_KV_PARTIAL_SUB_BUNDLES`）**：
  1. `vllm/v1/unified_kv/config.py`：新增 `partial_sub_bundles: int = 1`（支持 `UNIFIED_KV_PARTIAL_SUB_BUNDLES=auto|1|2|...`，`auto` 在 `conserve_pool=1` 且 `region_bytes(partial) >= 1.5 * region_bytes(full)` 时自动取 `K = round(partial / full)`；非 `conserve_pool` 强制保持 1）。
  2. `vllm/v1/core/kv_cache_utils.py`：
     - `partition_packed_regions` 将 `partial_groups` 均分为 `K` 个连续子区，每区偏移从 0 独立起步。
     - `_max_memory_usage_bytes_from_groups` 按子区分别取 `max(partial_pages)` 求和，与实际分配块数精确一致。
  3. `vllm/v1/core/kv_cache_coordinator.py`：
     - 将单个 `self.bundle_allocator` 泛化为按子区索引的 `C4ABundleAllocator` 集合，共享同一个 `self.block_pool`；更新 `get_num_blocks_to_allocate`、释放、prefix hit 检查及 `c4a_permutation` 调用点。
  4. `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py`：
     - `_build_packed_bundle_regions` 按每个子区分别构建连续 `partial_csa:{sub_idx}` bundle 描述符。
  5. `vllm/v1/unified_kv/c4a_permutation.py`：校验多子区 64 KiB 槽位重排单测。
- **验收门禁**：
  - 新增布局与分配器单测：验证 BF16+BF16 下 `K=2` 将 PP1 `block_stride` 从 `1,920 KiB` 降至 `960 KiB`、无跨区地址别名、Decode `num_blocks` 按理论公式提升 +55%。
  - `UNIFIED_KV_CONSERVE_POOL=1 + hot + PRODUCER_APC=1`（含 `K=1` 与 `K=2`）e2e 20/20 轮严格 margin 逐位一致，GLM-5.1 / DSV4 既有单测零回归。

### Milestone 3：GPU 解码热路径重构——GQA 单核 DPM + 本地/远端重叠 + 全步单张 CUDA Graph（5 天）

**目标**：将单步 90+ 次 `cudaGraphLaunch` + 180 次 eager launch + 阻塞等待，收敛为 **1 次全步 `cudaGraphLaunch` + 真实 PDL 与本地/远端计算重叠**。

- **3A. 单核 `ukv_detect_publish_resolve_gqa_kernel` + SM90 PDL（Route A 等价）**：
  - 在 `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` 实现专用于块级稀疏 GQA（`decode_query_len == 1`）的融合内核，取代 `_row_topk + detect + mark + publish + map + resolve_sources` 共 6 个 kernel：
    - 输入：`topk_pages [H, bs, K]`（直接页号，TP4 下 `H=1, K=16`）、`block_table [bs, max_pages]`、`is_valid [bs]`、`prefill_request_ids [bs]`、`FetchControl*`、`FetchRequest*`、`layer_index`、`fetch_seq`、`staging_slot_base`。
    - 调度属性：开启 `cudaLaunchAttributeProgrammaticStreamSerialization`，在 SMEM 初始化之后、读 `topk_pages` 之前执行 `cudaGridDependencySynchronize()`，与 `_topk_index_merge_kernel`（已发射 `gdc_launch_dependents()`）形成真实硬件 PDL 重叠。
    - 算子内部流程（单 CTA 覆盖 `bs <= 128` 即可满速，无需 `grid.sync()` 同步开销！）：
      1. 每个 warp 或线程组负责 1 个请求：读 `K=16` 个逻辑页号，查 `block_table`，判定 local/remote（`H > 1` 时在小寄存器/SMEM 内去重），统计每请求 miss 页数（`<= 16`）。
      2. CTA 内 block prefix-sum 算出 `request_page_offsets[0..bs]` 与 `total_miss_pages`。
      3. 仅由 thread 0 检查 `request_ready == 0`（bounded spin），全 CTA 并行写入 NVLink `FetchRequest`（`logical_page_ids`、`request_page_offsets`、`prefill_request_ids`、头字段），`__threadfence_system()` + `st.release.sys(&control->request_ready, 1)` **立即唤醒 Producer Copy Engine**。
      4. 在 Producer TMA 飞行阴影内，写出 `(local_pages, staging_slots)` 给下游注意力内核；若开启写回准入，同时顺带写出 `offsets_out / page_ids_out / total_out` 与紧凑 `fused_grouping`（未开启时通过 `flags` 做 dead-store 裁剪）。
  - 预期收益：单层 UKV 元数据链从 ~45–60 µs 压至 **~3–6 µs**（PP2 30 层节省 ~1.2–1.5 ms/tok）。

- **3B. 本地/远端注意力与 Peer-Fetch 并行重叠（Route C 等价）**：
  - **第一版（低风险、纯 Triton 扩展）**：在 `vllm/models/minimax_m3/common/ops/sparse_attn.py` 为 `_gqa_sparse_decode_kernel` 增加 `SOURCE_FILTER: tl.constexpr`（`0=ALL`、`1=LOCAL_ONLY`、`2=REMOTE_ONLY`）：
    1. GQA DPM 发布后**零等待**立即启动 `LOCAL_ONLY` pass（仅计算 `local_pages >= 0` 的块；若该 chunk 无本地块则直接跳过写 `-inf`/0 或仅在有远端块时由 `REMOTE_ONLY` 覆盖），与 Producer NVLink 传输完全重叠。
    2. 图内插入 `session.wait_completion_in_stream()`。
    3. 启动 `REMOTE_ONLY` pass（仅计算 `staging_slots >= 0` 的块）。
    4. 复用现有 `_merge_topk_attn_out_kernel` 合并。
    - 特别性质：当 `bs <= 16` 时 `num_topk_chunks = 16`（每个 chunk 恰好 1 个 top-k 块），本地块与远端块落在**完全不相交的 chunk 槽位**，两遍分别只写自己负责的 chunk，最终 merge 输入与单遍 `TWO_SOURCE` **逐位完全一致**！当 `bs > 16` 时分配 `2 × num_topk_chunks`（前一半 local，后一半 remote）并一次 merge。
  - **第二版（Profiling 驱动可选升级）**：若 3B 第一版 trace 显示 `wait_completion_in_stream` + 二次 Q 读取在 `bs >= 16` 下仍有 >5 µs/L 可优化空间，升级为内核内按需 `ld.acquire.sys` 等待的单遍融合解码核（每 CTA 先算本地块 → 仅含远端块的 CTA 内核内等 `completion_seq` → 同寄存器累加器继续算远端块）。

- **3C. 全步单张静态 CUDA Graph（`FullStepUKVGraphManager` + `GqaDpmBatchUpdater`）**：
  1. `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`：新增 `UkvGqaDpmBatchUpdater`（或复用 `UkvDpmBatchUpdater` 同时匹配 `ukv_detect_publish_resolve_gqa_kernel`），单次 C++ 调用原地更新全 PP 阶段 27/30 层节点的 `(fetch_seq, staging_slot_base, max_miss_pages, page_ids_capacity)`。
  2. `vllm/v1/unified_kv/full_step_graph.py`：将 `_probe_step`、`FullStepGraphEntry`、`_capture_and_replay` 从 MLA p16 硬编码解耦，抽离 `mode = "mla_p16" | "gqa_p128"` 策略分支（GQA 模式允许 `block_size == 128`、`token_rows == False`、无 `TokenBuffer`、并把 `max_block` 分桶值纳入图 cache key；放行 `conserve_pool=1` 时注意仅在不涉及逐层 host writeback 提交或支持图外统一提交时启用全步图，具体按实测准入方式分流）。
  3. `vllm/models/minimax_m3/common/indexer.py` & `ops/index_topk.py`：
     - `is_full_step_capturing()` 期间旁路 `self._decode_graphs`，将 `minimax_m3_index_decode` 直接录进外层全步图。
     - 对 `max_block = cdiv(max_seq_len, 128)` 按 **64 块（8,192 token）分桶**，防止每增长 128 token 触发一次全步图重捕获；`score` / `topk_score_partial` / `topk_idx_partial` 复用持久化工作区缓冲。
  4. `vllm/v1/unified_kv/sparse_gqa_split.py` & `ops/sparse_attn.py`：
     - `is_full_step_capturing()` 期间旁路 `_tail_graphs`，将 `GQA DPM → Local Attn → Wait → Remote Attn → Merge` 全链录进全步图并注册 `FullStepLayerRecord`；`o_partial` / `lse_partial` 改为复用持久化缓冲以控制 graph pool 内存。
- **验收门禁**：
  - 新增 GPU 单测（`tests/kernels/test_unified_kv_gqa_dpm.py`）：覆盖单核 GQA DPM + `GqaDpmBatchUpdater` 多轮图回放 bit-exact、PDL 与非 PDL bit-exact、`SOURCE_FILTER` 两遍与单遍 bit-exact。
  - `torch.profiler` 确认：`cudaGraphLaunch` 降至 **1 次/步**，`topk_merge → GQA DPM` 存在真实 PDL 重叠，Local Attn 与 NVLink 拷贝重叠。
  - 生产配置 20/20 轮回归全过。

### Milestone 4：数据面大页吞吐与 FP8 KV / FP8 Indexer 倍增（3 天）

**目标**：打通 64 KiB 大页 TMA 真双缓冲流水，并解锁 FP8 主 KV（32 KiB）与 Hopper FP8 Indexer（16 KiB）的容量与带宽倍增。

- **4A. `copy_mode 6` 大页子块流水优化**：
  - `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`（`ukv_pc_pipeline_copy`，约 L6556）：当 `payload_bytes > 32768`（例如 64 KiB）且按 32 KiB / 16 KiB 整除时，将每页拆为 `2 × 32 KiB`（或 `4 × 16 KiB`）流水微单元，使 Hopper 228 KiB SMEM 槽位从 3 扩至 **6–12 个**（`kRing` 从 1 恢复到 **2–4**），实现真双缓冲 load/store 重叠。
  - 扩展 `pd_minimax_m3_run/check_peer_fetch_m3_geometry.py` 增加吞吐量与单轮延迟统计，对比改进前后 `copy_mode 6` 在 `CTA=3/4` 下的有效 NVLink GB/s。
- **4B. 修复 FP8 主 KV 融合写入并端到端打通 `--kv-cache-dtype fp8`**：
  - 诊断并修复 `tests/kernels/test_fused_minimax_m3_qknorm_rope_kv_insert.py` 中 8 个 `test_sparse_full[fp8-*]` 失败（检查 `csrc/libtorch_stable/fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu` 与 `reshape_and_cache_flash` 的饱和/舍入/dtype 映射差异）。
  - 端到端验证 `--kv-cache-dtype fp8`（32 KiB 页：与 BF16 索引天然 1:1 零碎片平衡、`copy_mode 6` 天然 6 槽 `kRing=2`、KV 容量 2×、Peer-Fetch 带宽 2×）的 LongBench / 精度基准。
- **4C. 放开 Hopper 上 Triton Indexer 的 `indexer_kv_dtype="fp8"`**：
  - 审计 `vllm/models/minimax_m3/common/ops/index_topk.py` 中 prefill `_index_block_score_kernel`（L149）与 decode `_decode_index_score_kernel`（L379）的 FP8 `tl.dot(..., out_dtype=tl.float32)` 语义，补齐 FP8 Indexer 单元测试。
  - 放开 `vllm/models/minimax_m3/common/indexer.py:610` 对 SM90 `indexer_kv_dtype in ("fp8", "fp8_e4m3")` 的限制。配合 Milestone 2B 的 `K=2` 子绑定，实现 **3.11× KV 容量** 与 **~1.7–2× 索引器解码提速**。
- **4D.（按需可选，视 Milestone 3+4 后 Profiler 结果决定）**：
  - 若非注意力算子在 trace 中仍有 >5% 的元素级/Norm 碎片开销，再评估为 `MiniMaxM3Model` 补充 `@support_torch_compile` 以启用 Route B（`VLLM_BREAKABLE_CUDAGRAPH_COMPILE=1`）。
  - 若后续切换到 FP8/MXFP8 版 MiniMax-M3 权重，直接启用 `--moe-backend humming` + `VLLM_HUMMING_MOE_RESERVED_SMS`。

---

## 6. 全程验证与防回归策略

1. **共享代码防回归门禁**（Milestone 1/2/3C 涉及共享文件，每阶段提交前必跑）：
   - `tests/v1/unified_kv/` 全量（失败集合不得新增，与基线 `before_failed.txt` 严格一致）
   - `tests/kernels/test_unified_kv_fused_publish.py`
   - `tests/models/deepseek_v4/test_unified_kv_grouping.py`
   - 新增 MiniMax-M3 专属单测：`test_minimax_m3_grouping.py`（含 `K=2` 子绑定）、`test_minimax_m3_split_attention.py`（含 `SOURCE_FILTER` 与写回）、`test_unified_kv_gqa_dpm.py`（含 PDL 与 `GqaDpmBatchUpdater`）、`test_fused_minimax_m3_qknorm_rope_kv_insert.py`（含 FP8 全通过）。
2. **端到端性能与精度闭环**：
   - **精度门禁**：生产配置（零同步调试开关）下 bs=1/2 × 32 / ignore_eos 64，对比 plain NIXL baseline 的 logprob margin（BF16 + `bs <= 16` 逐位一致；FP8 评估任务准确率与长上下文 needle/LongBench 回归）。
   - **性能判定**：按固定批量（`bs = 1, 4, 8, 16, 24, 32`，长上下文 32K–128K）对比各里程碑的 TPOT、吞吐与 `torch.profiler` 分段耗时，`|差| > 3%` 记为明确收益。
3. **编译注意**：
   - 修改 `csrc/unified_kv_peer_fetch` 后需按 `TORCH_CUDA_ARCH_LIST="9.0"` 重编并原子替换 `.venv` 中的 `.so`；
   - 修改 `csrc/libtorch_stable/fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu` 后需带 `-DFETCHCONTENT_FULLY_DISCONNECTED=ON` 重编 `_C_stable_libtorch`。
