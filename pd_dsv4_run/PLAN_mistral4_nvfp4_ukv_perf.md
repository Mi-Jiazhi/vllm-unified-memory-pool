# `Mistral-Large-4-1T-A52B-NVFP4` Unified KV 支持与全栈优化迁移计划（No-MTP）

- **日期**：2026-11-25
- **基线 Worktree / 分支**：`/dockerdata/wt-ukv-glm51-dp4`（`ukv-glm51-dp4ep4` @ `4e286b5221`，V1 Runner + Route 2 NVLS v4 + Monolithic Full-Step CUDA Graph）
- **参考上游实现**：`/dockerdata/vllm_qwen38_hisparse`（`upstream-vllm/main` + PR `#64534` / `#68103` / `#68586` / `#68820` / `#67240`）
- **目标模型**：`mistralai/Mistral-Large-4-1T-A52B-NVFP4`（`568.21 GiB`，32 分片，ModelOpt `MIXED_PRECISION`：128 路由专家 NVFP4 + Attention/Shared Expert `FP8_PB_WO`，`--language-model-only`，**No-MTP / No-DSpark**）
- **基线实测对照**：`pd_dsv4_run/REPORT_mistral4_nvfp4_72k_base3_vs_hisparse_20261125.md`（单机 8×H20-3e `Base3 PP1×TP8` vs `HiSparse PP1×TP8`，已测至 `bs=64`）

---

## 1. 宏观原理：为何 Mistral-Large-4 几乎可 100% 继承 GLM-5.1 的 UKV 全栈优化？

将针对 Token 级稀疏 MLA 模型沉淀的分层显存池优化栈迁移到新架构时，决定底层数据面（C++/CUDA 内核、暂存区几何、多播传输协议、全步静态图）可复用率的核心因素，不是上层模型代码的文件路径，而是**三个物理不变量**：

1. **KV 物理行格式与稀疏选择粒度是否一致**：
   - 当新模型同样采用 **Token 级 Top-K 稀疏潜空间注意力（MLA + DSA Indexer）**、且具有完全相同的潜变量维度与索引器头宽时，单 token 主 KV 行字节数（`656 B`）、索引器行字节数（`132 B`）、Top-K 宽度（`2048`）以及吸收后的 MQA Query 宽度（`576`）全部严格不变。这意味着面向离散 Token 访存设计的**16-token 缩页、`copy_mode 9` 行掩码拷贝引擎、Token 寻址暂存区、单遍融合解码核、Token Buffer 与全步静态图修补器**全部可以在零内核重写的前提下直接复用。
2. **张量并行下的 KV 复制拓扑是否一致**：
   - 由于潜空间单头 KV 无法沿 TP 切分，所有 Decode TP 副本读取同一份缺失 KV 字节。只要通过 4-bit 权重量化将半模型（`PP2` 单级）压入单节点 4 张卡，就能在每台 8 卡节点内部构造完全对称的 `4P + 4D` NVLink 域，直接复用 **Route 2 NVLS 硬件组播（4-GPU `multimem.st` 将 4× 冗余读折叠为 1×）** 以及 **TP0 单点索引 + NVLS top-k 广播 + 从卡跳过索引器**。
3. **新增结构原语（跨层 KV 共享 & 跨层索引器共享）的系统含义**：
   - **跨层 KV 共享**意味着若干消费者层没有独立的物理 KV 存储、不执行 KV 写入，而是以自己的稀疏索引去读锚点层的 KV；在统一显存池中，只要在控制面将消费者层的物理存储、远端层号、块表与 TokenBuffer 目录全部别名绑定到锚点层，即可**天然免去 9 层的显存与写回开销，且还能跨层共享热 Token 缓存**。
   - **跨层索引器共享**意味着近四成解码层直接复用前驱 Leader 层的 `topk_indices`，无需运行索引器、无需存索引器 KV、也无需做跨 TP 广播——这不仅直接省去 39% 的索引器与广播开销，更提供了**跨层提前预取（Early Multi-Layer Prefetch）**的额外优化红利。

---

## 2. 仓库现状调研与 GLM-5.1 vs. Mistral-Large-4 精确对照

### 2.1 模型几何与 H20-3e (141 GiB) 显存账本

| 属性 | GLM-5.1-FP8（已深度优化） | Mistral-Large-4-1T-A52B-NVFP4（目标） | 对 UKV 内核的影响 |
| :--- | :--- | :--- | :--- |
| 架构与层数 | `GlmMoeDsaForCausalLM`，78L（3 稠密 + 75 MoE） | `MistralLarge4ForCausalLM`，72L（1 稠密 + 71 MoE） | 同属 MLA+DSA+MoE |
| **PP2 合法切分** | `40, 38` | **`35, 37`**（硬约束：Layer 35 为全部 9 个 KV 共享层的锚点，且每 Stage 首层必为 full indexer） | `PP0=0..34`, `PP1=35..71` |
| **独立 MLA KV 层** | 78 层（PP0: 40, PP1: 38） | **63 层**（PP0: 35 独立；PP1: **28 独立 + 9 共享 Layer 35**） | **PP1 省 24% KV 内存与写回** |
| **独立 Indexer 层** | 78 层（PP0: 40, PP1: 38） | **44 层**（PP0: 25 独立 + 10 共享；PP1: 19 独立 + 18 共享） | **省 39% 索引器计算、KV 与 NVLS 广播** |
| **主 KV 行格式** | `fp8_ds_mla`：`512 + 16 + 128 = 656 B/tok` | `fp8_ds_mla`：`512 + 16 + 128 = 656 B/tok`（NoPE 层 128B 置零） | **逐字节一致，零 C++ 内核改动** |
| **索引器 KV 格式** | `128 + 4 = 132 B/tok`，`n_heads=32, topk=2048` | `128 + 4 = 132 B/tok`，`n_heads=32, topk=2048` | **逐字节一致，零 C++ 内核改动** |
| **吸收后 MQA Query 宽** | `kv_lora_rank(512) + rope(64) = 576` | `kv_lora_rank(512) + rope(64) = 576`（`qk_nope=64` 吸收后仍为 `512`） | **FlashMLA 单遍补丁直接复用** |
| 特殊算子 | 标准 YaRN + Sigmoid Grouped Top-K MoE | `q_lora_rank=None`、NoPE（每 4 层）、LeRoPE、SSMax、`soft_cap=30`、Softmax Top-4 MoE | 均为纯 Triton / Python 算子 |
| 权重与 MoE 后端 | FP8 block `[128,128]`，`Humming` (`W8A8`) | ModelOpt `MIXED_PRECISION`：路由专家 NVFP4 + 其余 `FP8_PB_WO`，**`Humming W4A16`**（SM90 已验证） | 需向 `wt-ukv-glm51-dp4` 移植 `NvFp4MoeBackend.HUMMING` |
| **UKV 16 卡拓扑** | 2 机 `4P+4D/机`：`P=PP2×(DP4+EP4) → D=PP2×TP4` | **完全同构**：2 机 `4P+4D/机`，`P=PP2×(DP4+EP4) → D=PP2×TP4 (35,37)` | 单卡权重：D `67.3/72.9 GiB`（KV ~`61/55 GiB`），P `75.4/81.0 GiB`（KV ~`52/46 GiB`） |

### 2.2 `/dockerdata/wt-ukv-glm51-dp4` 代码现状与精确缺口盘点

逐文件核查 `/dockerdata/wt-ukv-glm51-dp4`（`4e286b5221`）与 `/dockerdata/ukv3m/venv_hk0118` 后，识别出 **5 类明确缺口**（其余全部已有）：

1. **模型与配置层缺失（尚未合入 Mistral Large 4）**：
   - `vllm/transformers_utils/configs/mistral.py` 缺少 `dsa` / `kv_sharing` / `lerope` / `ssmax_scaling` / `nope` / `apply_scale: false` 映射；
   - 缺少 `vllm/models/mistral/`（`common/layer_spec.py`, `common/rope.py`, `nvidia/ops/{ssmax,layernorm,indexer}.py`, `nvidia/{ssmax,indexer,attention,mlp,moe}.py`, `mistral_large4/nvidia/model.py`）；
   - `venv_hk0118` 当前安装 `mistral_common == 1.12.0`（Mistral Large 4 需要 `>= 1.13.0`）与 `humming == 0.1.18`（已含 `ModeloptNvfp4WeightSchema`，但需确认是否升至 `0.1.20` 以规避 NVRTC bug #190）。
2. **NVFP4 MoE 缺少 `Humming` 后端接入**：
   - `wt-ukv-glm51-dp4` 已具备 `ModelOptMixedPrecisionConfig` 和 `ModelOptFp8PbWoLinearMethod`（`vllm/model_executor/layers/quantization/modelopt.py`），且 `fused_humming_moe.py` 已内置 `VLLM_HUMMING_MOE_RESERVED_SMS`（SMCUT 预留）。
   - 但 `vllm/model_executor/layers/fused_moe/oracle/nvfp4.py` 尚未接通 `NvFp4MoeBackend.HUMMING`（目前只有 FlashInfer / CUTLASS / Marlin / Emulation），需从上游移植约 ~60 行枚举与 `convert_to_humming_moe_kernel_format` 胶水。
3. **V1 `MLAAttention` 尚未支持跨层 KV 共享（`kv_sharing_target_layer_name`）**：
   - `vllm/model_executor/layers/attention/mla_attention.py:2207` 当前硬抛出 `NotImplementedError("KV sharing is not supported for MLA")`；
   - `gpu_model_runner.py` 已具备 `self.shared_kv_cache_layers`、`bind_kv_cache` 别名和 `add_kv_sharing_layers_to_kv_cache_groups`，但 `MLAAttention` 需补齐 PR `#64095` 的 3 处逻辑：① 共享层跳过 `do_kv_cache_update`；② 共享层在 Prefill 时走 `forward_mqa`（`sparse_mla_force_mqa`）读取锚点层缓存；③ `get_kv_cache_spec` / `shared_kv_cache_layers` 扫描覆盖 `AttentionLayerBase`（而不仅是 `Attention`）。
4. **UKV 运行时对“跨层 KV 共享（9 层）”与“跨层 Indexer 共享（28 层）”的 6 处边界处理**：
   - **边界 ①（Prefill 暖页收集）**：`vllm/model_executor/layers/sparse_attn_indexer.py:69-105` 的 `_csa_layer_name_from_indexer()` 目前假设“1 个 indexer → 1 个同名 main layer”。对于 Mistral-Large-4：
     - Leader Indexer（如 L16）选出的 `topk_indices` 必须扇出记录给其所有共享 Follower（`L16, L17, L18`）；
     - KV 共享层（如 L39）的 Indexer 选出的 `topk_indices` 必须归并记录到锚点层 **`L35`**！
   - **边界 ②（Staging Provider 与远端层号别名）**：`vllm/v1/unified_kv/staging_registry.py:638-965` 仅遍历拥有独立物理槽位的 `csa_groups`。9 个 KV 共享层（`L39..L71`）必须将其 `staging_provider`（以及 `peer_fetch` 远端 `layer_index`）注册别名指向 `L35` 的 provider / `layer_index`，同时在 `full_step_graph.py` 中各自占用独立的 `FullStepLayerRecord` 与连续 staging 分区槽位。
   - **边界 ③（Writeback / LRU 去重）**：`vllm/v1/unified_kv/worker_placement.py:820`（`_scan_writeback_step_cohorts`）需按物理 KV owner 去重，确保 `L35` 每步仅被写回扫描一次，而不是被 `L35..L71` 重复扫描 10 次。
   - **边界 ④（`TokenBuffer` 跨层共享复用）**：`L35` 与 `L39..L71` 读取的是完全相同的物理 KV 字节；将这 10 层映射到同一个 `token_buffer_layer_ordinal(L35)`，不仅节省 9 层的 TokenBuffer 目录显存，而且任意一层拉取的热 token 会立即命中后续共享层，进一步提高命中率（保留独立目录开关做 A/B 对比）。
   - **边界 ⑤（28 个共享 Indexer 层的 `FullStepUKVGraphManager` 与 `hoist_tokbuf_join`）**：这 28 层不调用 `SparseAttnIndexer`（直接复用前驱 Leader 留在 `topk_indices_buffer` 中的结果）。因此：① 它们天然跳过 `nvls_p2p_bcast` 与 `cooperative_topk_pdl`；② 必须在进入其 MLA 前显式执行 `hoist_tokbuf_join`（若前一层通过 `post_moe` 在侧流延迟发射了 `tokbuf_fill`），确保图内流同步完整；③ `DPM` 核不依赖已不存在的 `cooperative_topk_pdl` PDL 前驱。
   - **边界 ⑥（Universal Block Pool 跨区宽度比优化）**：因 28 层去掉了 Indexer Cache，默认 2-Region 打包下 `Region 0 (Indexer p64)` 与 `Region 1 (MLA p16)` 宽度比为 `1 : 1.74`（PP0: `206.2 vs 358.8 KiB`）和 `1 : 1.83`（PP1: `156.8 vs 287.0 KiB`），造成 Decode `r=0.20` 约 `24%–25%` 跨区碎片；后续可通过 **Partial Sub-Bundling (`K=2`)** 把 MLA 拆成两半（PP0 `18+17` = `184.5/174.3 KiB`，PP1 `14+14` = `143.5/143.5 KiB`），将碎片压至 `< 6%`、Decode 显存容量再增 **`+25%`**！
5. **与 `MistralMoE` 协同的 `post_moe` `tokbuf_fill` 钩子**：
   - `vllm/v1/unified_kv/sparse_mla_split.py:821` 通过检查 `{layer_prefix}.mlp.` 是否在 `no_compile_layers` 中判断是否有 MoE 层，并在 `vllm/model_executor/layers/fused_moe/runner/moe_runner.py:135,172` 中调用 `flush_deferred_tokbuf_fill("post_moe")`。只要 `MistralLarge4DecoderLayer` 使用与 `DeepseekV2` 一致的 `.self_attn.attn` / `.mlp.experts` 命名并走标准 `FusedMoE`，**`post_moe` `tokbuf_fill` 钩子将零代码修改自动生效**！

---

## 3. GLM-5.1 全量优化项的可迁移性分级矩阵

### 3.1 第一类：架构无关，直接零改动或仅配置复用（100% 保留）

| 优化项 | 来源提交 | 在 Mistral-Large-4 上的生效方式 |
| :--- | :--- | :--- |
| **16-token 缩页 + `copy_mode 9` 行掩码拷贝 + `token` 寻址暂存** | `89692ca849`, `45aa992b85` | `fp8_ds_mla`（656 B/tok）逐字节一致，直接生效 |
| **Route A：单核融合 `ukv_detect_publish_map_p16` (DPM) + 死写裁剪** | `19e5a9a089`, `6fd148f3b3` | 直接生效（63 独立 + 9 共享全覆盖） |
| **Route C：SM90 FlashMLA 单遍交错解码核 (`flashmla-sm90-v32-single-pass`)** | `2d027e7658` | 吸收后 `q` 宽为 `576`（`512+64`），直接生效 |
| **Route 2 NVLS v3/v4：硬件组播 + Leader-only Publish + Zero-Gather** | `f9e283e3aa`, `4e286b5221` | `P=PP2×(DP4+EP4) → D=PP2×TP4` 同机 4-GPU NVLS 直接生效 |
| **SMCUT P 端 SM 预留 (`VLLM_HUMMING_MOE_RESERVED_SMS=4`) + 4-CTA 持久化引擎** | `f9e283e3aa`, `5f010bd842` | 经 `fused_humming_moe.py` 直接生效，保护 P 端零干扰 |
| **多生产者 `PP2×(DP4+EP4)` 锁步 `batch_queue` + 多生产者 Peer-Fetch 扇入** | `545ca834ba`, `5f010bd842` | 直接生效 |
| **Decode 主机热路径（WP-D1..D4）+ 非阻塞消费者通知轮询** | `859acbacb8` | `--language-model-only` 下全量直接生效 |
| **PP HBM 堆叠块表 Shadow + 稳态解码元数据刷新 + 异步 PP 元数据** | `ad28b0de06`, `3533efea75` | `MLAAttentionSpec` + `DeepseekV32IndexerMetadataBuilder` 原生兼容，直接生效 |
| **Prefill 调度与 MooncakeStore 优化（SJF / `FIT_CHUNKS_TO_KV` / `EARLY_PEER_FETCH_INSTALL` / `PREEMPT_RESUBMIT` / 尾块防退化）** | `5c87694847`, `38c71fd5c3`, `22ba8db74f` | 直接生效 |
| **守恒显存池 (`CONSERVE_POOL=1`) + C4A 重排 + Hot 驱逐 + 异步写回** | `aff2b0f82a`, `4e286b5221` | 63 个独立 MLA 层直接生效（9 共享层去重跳过） |
| **稳定性修复（256 层 ring / 16384 页 CSR 升序 / `LayoutGraphCache` 保护 / PP 抢占修复）** | `a9e8511b64`, `9eb4cea51a`, `0b12bbf220` | 直接生效 |

### 3.2 第二类：GLM-5.1 核心优化，需针对 Mistral-Large-4 跨层共享做轻量适配（核心移植项）

| 优化项 | 来源提交 | Mistral-Large-4 适配要点 |
| :--- | :--- | :--- |
| **Monolithic 全步静态 CUDA Graph (`FullStepUKVGraphManager` + `DpmBatchUpdater`)** | `8484d0b4c3`, `f9e283e3aa` | ① `expected_layers` 覆盖全部 35(PP0)/37(PP1) 层，9 个 KV 共享层绑定 `L35` 的 `layer_index`；② 28 个共享 Indexer 层前补 `hoist_tokbuf_join`；③ 关闭 `VLLM_ML4_FUSIONS` 中的 `indexer_k_cache`（确保走 `SparseAttnIndexer` 的统一图内路径） |
| **NVLS TP0 单点索引 + `nvls_p2p_bcast` + `nvls_skip_slave_indexer` + SM90 `cooperative_topk_pdl -> DPM`** | `f9e283e3aa`, `8484d0b4c3` | ① 44 个 Leader Indexer 层直接复用 `SparseAttnIndexer` 完整链路；② 28 个 Follower 层自动零广播、零索引器计算；③ `MistralIndexer` 在 `nvls_skip_slave=True` 时连前置 `wq_b / wk / ssmax / rope` 一起跳过（**额外省下从卡全部 Indexer 前置 GEMM 与 Triton 核！**） |
| **`TokenBuffer` + `post_moe` 侧流 `tokbuf_fill`** | `6fd148f3b3` | ① 9 个 KV 共享层复用 `L35` 的 `TokenBuffer` 目录 ordinal（零额外显存 + 跨层热命中）；② Layer 0 为稠密 MLP（无 MoE），`_has_moe_layer()` 自动识别回退 inline，Layers 1..71 全部命中 `post_moe` |
| **Prefill 暖页采集 (`_collect_dsv4_prefill_warm_metadata`)** | `sparse_attn_indexer.py` | 扩展索引器→主层映射为**一对多 + KV 源重定向**：Leader Indexer 扇出至组内全部层，KV 共享层重定向并归并至 `L35` |
| **`Humming` NVFP4 MoE (`W4A16`) + `VLLM_HUMMING_MOE_RESERVED_SMS`** | 上游 `oracle/nvfp4.py` | 向 `wt-ukv-glm51-dp4` 移植 `NvFp4MoeBackend.HUMMING`，确保 P 端 `SMCUT` 与 D 端 `indexed` GEMM 全部生效 |
| **Universal Block Pool Partial 子绑定 (`K=2`)** | Mistral 44/63 比例特有 | 将 MLA p16 Region 拆成 2 个子组，消除 `1 : 1.83` 失衡，**Decode 有效 KV 容量 +25%** |

### 3.3 第三类：Mistral-Large-4 专属增量优化机会（GLM-5.1 没有的额外红利）

1. **从卡跳过全套 `MistralIndexer` 前置投影（`q_input_norm + wq_b + wk_weights_proj + ssmax + rope`）**：
   - 在 NVLS `nvls_skip_slave_indexer=1` 下，TP1..3 不仅跳过 `fp8_paged_mqa_logits` 和 `topk`，在纯 Decode 步（无需写新 K 到 `k_cache`？注意：**从卡仍需维护 `k_cache` 以防状态切换，或仅写 K、跳过全部 Q 路径 `q_input_norm + wq_b + fused_indexer_q_ssmax_rope_quant`**！）——跳过从卡的 `wq_b`（`6144 × 4096` ReplicatedLinear）和 Q 融合核，44 层可再省约 **`1.0–1.5 ms/step`**。
2. **28 个共享 Indexer Follower 层的跨层提前预取（Early Multi-Layer Prefetch，可选 Milestone 5）**：
   - Leader `L`（如 `L16`）算完 `cooperative_topk` 后，`L17` 和 `L18` 的 `topk_indices` 已完全确定；可探索将 `L17` 的 DPM + NVLS peer-fetch 提前至 `L16` MLA 之后 / MoE 之前发射，把 39% 层的 NVLink 拉取彻底隐藏在上一层 MoE 计算（~`0.4 ms/层`）背后。

### 3.4 第四类：明确不移植项

- **MTP / DSpark 投机解码**（本阶段锁定 No-MTP，待主线稳定后再另开阶段评估）；
- **DSV4 Compressor Halo & 滑动窗口分组**（Mistral-Large-4 无 SWA/压缩层）；
- **Q-Absorption 侧流分叉**（GLM-5.1 实测 `9eafce885d` 已证明关闭更优，`UNIFIED_KV_MLA_OVERLAP_Q_ABSORB=0`）；
- **Route B (`VLLM_COMPILE`)**（低优先级：Mistral-Large-4 已手写全套 Triton 融合算子，先靠 Monolithic Full-Step Graph 吃满收益）。

---

## 4. 分阶段实施路线（5 个里程碑，预计 7–9 个工作日）

建议从 `/dockerdata/wt-ukv-glm51-dp4`（`4e286b5221`）切出独立 worktree（如 `/dockerdata/wt-ukv-mistral4`，分支 `ukv-mistral4-nvfp4`），使用 `venv_hk0118`（升级 `mistral_common>=1.13.0`；评估 `humming 0.1.18` vs `0.1.20`）。全部精度门禁须在**生产配置**下执行，以 **logprob 严格对齐 + GSM8K / NIAH** 验收。

### Milestone 0：模型加载、Humming NVFP4 后端与 Base3 (`UNIFIED_KV=0`) 对齐（2 天）

**目标**：在 V1 worktree 上跑通 `Mistral-Large-4-1T-A52B-NVFP4` 的单机 `TP8` 与双机 `PP2×TP4 (35,37)`，打通 `Base3 (UNIFIED_KV=0)` 1P1D（NIXL），精度与上游 `vllm_qwen38_hisparse` 逐 token 对齐。

- **具体任务**：
  1. **环境对齐**：在 `venv_hk0118` 升级 `mistral_common>=1.13.0`；验证 `humming 0.1.18`（若遇 NVRTC `#190` 则升级至 `0.1.20` 并核验 `VLLM_HUMMING_MOE_RESERVED_SMS` 仍生效）。
  2. **配置与模型移植**：
     - 同步 `vllm/transformers_utils/configs/mistral.py` 中 `MistralLarge4` 配置解析逻辑；
     - 移植 `vllm/models/mistral/`（`common/`, `nvidia/ops/`, `nvidia/`, `mistral_large4/nvidia/model.py`）适配 V1 Runner 接口（`MistralIndexerCache.get_kv_cache_spec()`、`FusedMoE` 构造、注册 `MistralLarge4ForCausalLM` 与 `PixtralForConditionalGeneration` `--language-model-only` 路由）。
  3. **NVFP4 `Humming` 后端移植**：
     - 向 `vllm/model_executor/layers/fused_moe/oracle/nvfp4.py` 移植 `NvFp4MoeBackend.HUMMING`、`prioritize_humming` 及 `convert_to_humming_moe_kernel_format`（复用已有 `fused_humming_moe.py` 与 `utils/humming/`）。
  4. **V1 `MLAAttention` 跨层 KV 共享支持（移植 PR `#64095` 精简版）**：
     - `vllm/model_executor/layers/attention/mla_attention.py`：解除 `kv_sharing_target_layer_name` 禁用；共享层跳过 `do_kv_cache_update`；Prefill 强制走 `forward_mqa`（`sparse_mla_force_mqa`）；
     - `vllm/v1/worker/gpu_model_runner.py`：确保 `shared_kv_cache_layers` 扫描包含 `MLAAttention`（`AttentionLayerBase`）。
- **验收门禁**：
  - 单机 `TP8` 与双机 `PP2×TP4 (35,37)` 成功加载 `Mistral-Large-4-1T-A52B-NVFP4`（单卡权重验证：`PP0 ≈ 67 GiB`、`PP1 ≈ 73 GiB`，使用 `Humming W4A16 indexed GEMM`）。
  - 1P1D `Base3 (UNIFIED_KV=0)` 与上游 `vllm_qwen38_hisparse` 贪婪解码 + 72K NIAH 精度一致，产出 `Base3 PP2×TP4` `bs=4..32` 基准曲线。

### Milestone 1：UKV 基础闭环——跨层 KV/Indexer 共享适配 + `PP2×(DP4+EP4) → PP2×TP4`（2 天）

**目标**：打通 `Mistral-Large-4-NVFP4` 的 16 卡（2 机 `4P+4D/机`）UKV 守恒池（`CONSERVE_POOL=1`、`page=16`、`copy_mode 9`、`TokenBuffer`、`C4A`），不含 NVLS/Full-Step Graph 先过功能与严格精度门禁。

- **具体任务**：
  1. **跨层 Indexer 共享暖页扇出 & KV 源重定向**（`vllm/model_executor/layers/sparse_attn_indexer.py`）：
     - 注册 `index_group_targets: dict[str, list[str]]`（`leader_indexer_name -> [kv_owner_layer_names]`），在 `_collect_dsv4_prefill_warm_metadata` 中对所有目标层调用 `observe()`；
     - 确保 `MistralIndexer` 在 UKV 启用时调用标准 `SparseAttnIndexer`（关闭绕过 `SparseAttnIndexer` 的 `fuse_k_cache` 旁路，或将 `unified_kv_prefill_chunk` 暖页观察接入）。
  2. **跨层 KV 共享的 UKV Provider / Peer-Fetch / Writeback / TokenBuffer 别名绑定**：
     - `vllm/v1/unified_kv/staging_registry.py`：在 `register_staging_providers` 末尾遍历 `shared_kv_cache_layers`，为 9 个共享层 `L` 注册指向 `L35` 的 provider 别名（或轻量 wrapper，复用 `L35` 的 `peer_fetch` `layer_index` 与 `namespace_id`），并将 `token_buffer_layer_ordinal(L)` 别名绑定至 `L35`；
     - `vllm/v1/unified_kv/worker_placement.py`：`_split_mla_writeback_candidates` 跳过 `kv_sharing_target_layer_name is not None` 的层，确保 `L35` 每步仅写回一次；
     - `vllm/v1/core/kv_cache_utils.py`：确认 `add_kv_sharing_layers_to_kv_cache_groups` 将 9 个共享层挂入 `L35` 所在的 partial CSA group，且 `partition_packed_regions` 仅按 28 个独立 MLA 层计算 `PP1` 区域宽度（不重复分配 9 层物理槽位）。
  3. **P 端 `PP2×(DP4+EP4)` 兼容性核验**：确认 `DP4+EP4` 下 `Humming NVFP4`（`TP=1, EP=4`）正确路由（无 SM90 FlashInfer cubin 缺失问题）。
- **验收门禁**：
  - 16 卡 `1P1D` (`P=PP2×(DP4+EP4) → D=PP2×TP4`) 在 `r=0.20, CONSERVE_POOL=1` 下通过 72K NIAH 与 `UKV=0 vs UKV=1` 贪婪输出 + logprob 严格对齐；
  - 确认 9 个共享层与 28 个共享 Indexer 层均出现非零 `remote_miss_tokens` 且 0 fault / 0 NaN。

### Milestone 2：全套 GLM-5.1 终版加速全开——Route 2 NVLS v3/v4 + Monolithic Full-Step Graph + SM90 PDL（1.5–2 天）

**目标**：把 GLM-5.1 最强组合（**Route 2 NVLS v3/v4 `CTA=4` + `nvls_p2p_bcast` + `nvls_skip_slave_indexer` + Monolithic `FullStepUKVGraphManager` + `post_moe` `tokbuf_fill` + Route C 单遍 FlashMLA + `SMCUT=4`**）完整点亮在 `Mistral-Large-4-NVFP4` 上。

- **具体任务**：
  1. **`FullStepUKVGraphManager` 适配 9 个 KV 共享层与 28 个共享 Indexer 层**：
     - `vllm/v1/unified_kv/full_step_graph.py`：核验 `_probe_step` 对 PP1 全部 37 层构建独立 `FullStepLayerRecord`（共享层 `layer_index = session.layer_index(L35)`，但 `partition_table` 独立递增防 staging 槽位踩踏）；
     - `vllm/v1/unified_kv/sparse_mla_split.py`：在共享 Indexer Follower 层进入 DPM 前插入 `hoist_tokbuf_join`（等价于 `sparse_attn_indexer.py:585`），并允许非 Leader 层走常规 DPM（不依赖前置 `cooperative_topk_pdl`）。
  2. **从卡跳过 `MistralIndexer` Q-path 投影优化**：
     - `vllm/models/mistral/nvidia/indexer.py`：在 Decode 步且 `nvls_skip_slave=True` 时，TP1..3 仅完成 K 写入 `k_cache`（保持状态一致），直接跳过 `q_input_norm + wq_b + fused_indexer_q_ssmax_rope_quant` 与 `fp8_paged_mqa_logits + topk`，直接等待 TP0 的 4-GPU NVLS `multimem.st` top-k 广播。
  3. **NVLS v4 Leader-only Publish & Zero-Gather Multicast 核验**：
     - 开启 `UNIFIED_KV_NVLS_MULTICAST=1`, `UNIFIED_KV_NVLS_CTAS=4`, `UNIFIED_KV_FULL_STEP_GRAPH=1`, `UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe`, `VLLM_HUMMING_MOE_RESERVED_SMS=4`。
- **验收门禁**：
  - `torch.profiler` 确认 PP0/PP1 每步均坍缩为 **1 次 `cudaGraphLaunch`**、零 graph-break、零 H2D 块表抖动、44 个 Leader 层命中 `cooperative_topk_pdl -> nvls_p2p_bcast -> DPM`、28 个 Follower 层零索引器/零广播开销；
  - 对比 `pd_dsv4_run/REPORT_mistral4_nvfp4_72k_base3_vs_hisparse_20261125.md` 的单机 `HiSparse PP1×TP8` 曲线，跑完 `bs = 4, 8, 12, 16, 24, 32, 48, 64` 全档位 Fixed-BS ITL 与吞吐曲线。

### Milestone 3：容量与深度调优——Partial Sub-Bundling (`K=2`) + `TokenBuffer` 共享消融 + 跨层提前预取评估（1–2 天）

**目标**：针对 Milestone 2 采集的 `torch.profiler` 榨干 Mistral-Large-4 架构特有红利。

- **具体任务**：
  1. **Universal Block Pool `K=2` Partial Sub-Bundling**（`vllm/v1/core/kv_cache_utils.py`）：
     - 在 `conserve_pool=1` 下将 PP0（35 MLA）拆为 `18+17`、PP1（28 MLA）拆为 `14+14`，消除 `1:1.83` 跨区碎片，释放 **+25% Decode HBM 有效容量**（使 `r=0.12..0.20` 轻松撑过 `bs=64..80`）。
  2. **消融实验（按需保留最优）**：
     - 9 个 KV 共享层 `TokenBuffer` 共享 `L35` ordinal vs. 独立 ordinal 的命中率与 ITL 对比；
     - 若 trace 显示 28 个共享 Indexer Follower 层仍有可观 `wait_completion` 暴露，则评估将 Follower 的 DPM 提前至前一层 MoE 前发射的跨层重叠方案。
  3. **P 端 72K 冷 Prefill 无干扰门控**：核验 `CTA=4 + SMCUT=4` 下 P 端 Prefill 吞吐 ≥ 0-CTA 基线的 `95%`。

### Milestone 4：64 卡 `4P4D` AgentX 在线压测（UKV vs. 满血 HiSparse）（1–2 天）

**目标**：与 GLM-5.1、DeepSeek-V3.2 构成**完全同构的三模型论文主实验铁三角**（均使用 64 卡 `4P4D`、零跨机 TP 通信、零解码 RDMA、`cc-traces-weka-062126-256k`）。

- **对照口径（严格公平，堵死审稿质疑）**：
  - **HiSparse 强基线**：`4 × (P: 单机 DEP8 + 450GB MooncakeStore → D: 单机 PP1×TP8 + 256 GiB 共享 Host 池)`，**已合入 [PR #68820](https://github.com/vllm-project/vllm/pull/68820)（修复 AgentX 长前缀 0% 命中 Bug）与 [PR #67240](https://github.com/vllm-project/vllm/pull/67240)**；
  - **UKV 终版**：`4 × (2 机共置 4P+4D：P = PP2×(DP4+EP4) + 450GB MooncakeStore → D = PP2×TP4 (35,37) + NVLS v3/v4 CTA=4 + Full-Step Graph + K=2 Sub-Bundling)`；
  - 压测档位：`P192`、`P256`（视 `D_kv` 裕度延伸至 `P320`），输出与 GLM-5.1 / DSV3.2 同口径的稳态 `[900, 1800)s` 服务端/客户端吞吐、ITL、TTFT、Warmup 与 0 抢占验证报告。

---

## 5. 风险清单与对策

| 风险项 | 概率 | 影响 | 缓解与兜底对策 |
| :--- | :---: | :---: | :--- |
| `humming 0.1.18` 在 `venv_hk0118` 下 JIT 编译 NVFP4 MoE 触发上游 NVRTC bug `#190` | 中 | 阻塞 M0 启动 | 先做 5 秒单核冒烟测试；如触发则设置 `HUMMING_COMPILER=nvcc` 或将 `venv_hk0118` 升级至已在 H20-3e 实测通过的 `humming 0.1.20` |
| `P = PP2×(DP4+EP4)` 下 `Humming NVFP4` 与 `EP=4` 组合出现未知路由/对齐问题 | 中 | 阻塞 M1 P 端 | M0 启动前先跑单机 `DEP4` 冒烟；如 `Humming NVFP4 + EP4` 有问题，检查 `oracle/nvfp4.py` 中 `activation_format` 与 `fused_humming_moe.py` 的 EP 路径（上游 `DEP8` 在本轮基准已实测 100% 通过） |
| 9 个 KV 共享层在 `FullStepUKVGraphManager` 中复用 `L35` provider 引发 staging partition 槽位冲突 | 中 | M2 精度错乱 | 确保 `FullStepLayerRecord` 按**执行层序号（0..36）**轮转 staging partition，而不是按 `provider` 对象计数，并在 M2 用 `UNIFIED_KV_DEBUG_VERIFY_PAGES=1` 做首轮校验 |
| `Mistral-Large-4-NVFP4` 在 H20-3e 上走 `Humming W4A16` 导致 MoE 计算占比较高，压低吞吐相对百分比 | 确定 | 影响绝对增益幅度 | 实测 `HiSparse TP8` 在 `bs=64` 仅暴露回填就占 `15.8%`（原始 `23.9%`）且 `trtllm` AR 占 `9.0%`；叠加 UKV `PP2×TP4` 4-GPU NVLS 后仍可稳拿 `+20%–35%` 吞吐与 `-25%–35%` ITL 优势 |
