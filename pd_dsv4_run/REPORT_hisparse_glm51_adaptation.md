# GLM-5.1-FP8 适配 HiSparse 技术评估与验证报告

状态：已完成代码核查、真实权重分片加载验证、端到端功能验证与全尺寸容量核算（2026-11-11）；
16 卡 1P1D TP8（NIXL + MooncakeStore，MTP k=2）AgentX burst p32 开 / 关已实测跑通，见 `PLAN_hisparse_dsv4_flash_1p1d.md` §11。

- **本地模型路径**：`/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db`（142 个 safetensors 分片，总计 `704.23 GiB`）
- **运行环境与代码基线**：`/dockerdata/.vllm_hisparse`（上游 PR [#53592](https://github.com/vllm-project/vllm/pull/53592) head `e75ab15c` + 本地补丁 `pd_dsv4_run/hisparse_nixl_pd_fix.patch`）
- **关联前序文档**：`pd_dsv4_run/PLAN_hisparse_dsv4_flash_1p1d.md`

---

## 0. 核心结论

1. **零代码改动直接可用**：`zai-org/GLM-5.1-FP8`（`GlmMoeDsaForCausalLM`，`model_type="glm_moe_dsa"`）在当前已打补丁的 `/dockerdata/.vllm_hisparse` 环境中**可直接开启 HiSparse**（支持单实例及 NIXL + MooncakeStore 的 P/D 分离），无需修改模型代码、无需修改算子内核、也无需像第三方 DSv4-Flash 权重那样添加 `hf_overrides` 或量化兼容补丁。唯一的启动参数限制：**不能设 `--prefix-cache-retention-interval`**（GLM 没有滑窗组，PR 树拒绝非零值，见 §5）。
2. **比 DSv4-Pro 更适合 HiSparse，静态并发上限提升 2.5–2.65 倍**：GLM-5.1 全部 78 层主干 + 1 层 MTP 均为非压缩（`tokens_per_state=1`）稀疏 MLA，潜在 KV（`656 B/tok`）占总 KV 字节的 **83.2%** 且在 TP8 各卡间全量复制。在 8×H20-3e（141 GB）TP8 下：
   - **不开 HiSparse**：单实例总 KV 容量仅约 **63.8–64.6 万 token**（不到 DSv4-Pro 151.2 万 token 的一半），在 `202,752` 满上下文下最大并发仅 **3.15x–3.19x**，长上下文压测会比 DSv4-Pro 更早把 D 端显存打满；
   - **开启 HiSparse（`host_pool_gib=256`）**：主机池可容纳约 **530–537 万 token**，GPU 仅留 `132 B/tok` 的 Indexer 与每请求固定大小热缓冲，稳态最大并发提升至 **8.01x–8.46x（+154% ~ +165%）**（对比 DSv4-Pro 上仅为 `+32%`）。
3. **硬件与配置硬约束**：
   - TP8 每卡权重估算约 `89.9 GiB`（实测含 MTP 层 92.5–93.3 GiB，HiSparse D 95.35 GiB），**必须使用 141 GB H20-3e**（96 GB H20 无法放下 TP8 KV 池）；
   - P/D 分离下原版未打补丁的 PR `#53592` 仍会因 `BLHNC` 打包布局导致 NIXL 握手失败（`local=1385472, remote=8448`），但当前环境的 `hisparse_nixl_pd_fix.patch` 已完整覆盖该路径；
   - 启动参数须与 DSv4-Pro 区分：`--max-model-len <= 202752`、块大小保持默认 `64`、MTP 建议 `num_speculative_tokens=1`（模型仅 1 层 MTP），解析器改用 `glm45` / `glm47`。

---

## 1. 架构原理：GLM-5.1 与 DSv4-Pro 在 HiSparse 下的本质差异

稀疏多头潜在注意力（Sparse MLA / DSA）将每层的历史状态拆成两条通路：
- **Lightning Indexer 缓存**：每个解码步都需扫描完整历史序列以选出 Top-\(k\) 位置，访问密度为 \(O(L)\)，必须常驻 GPU HBM；
- **MLA 潜在 KV 缓存**：仅被选中的 Top-\(k\) 个历史位置读取，访问量与序列长度 \(L\) 解耦，适合卸载至锁页主机内存（Pinned Host DRAM），在 GPU HBM 侧只保留每请求固定大小的 LRU 热缓冲（Hot Buffer）与活跃尾页（Resident Tail Pages）。

两款模型在 KV 结构与卸载比例上的差异决定了 HiSparse 的容量放大倍数截然不同：

| 维度 | DeepSeek-V4-Pro | GLM-5.1-FP8 | 对 HiSparse 的影响 |
| --- | --- | --- | --- |
| 架构类 / `model_type` | `DeepseekV4ForCausalLM` / `deepseek_v4` | `GlmMoeDsaForCausalLM` / `glm_moe_dsa` | GLM-5.1 直接复用 `deepseek_v32` CUDA DSA 路径 |
| 层构成 | SWA 局部滑窗层 + 4× 时域压缩 C4 层（21 层）+ 压缩器环缓冲 | **全层同构**：78 层主干（0–2 稠密，3–77 MoE）+ 1 层 MTP（层 78） | GLM-5.1 无滑窗层与压缩器状态分流 GPU 显存 |
| 单层单 token KV（`fp8_ds_mla`） | C4 每 4 token 存 1 行（`584 B/state`） | 每 token 存 1 行：MLA `656 B` + Indexer `132 B` = `788 B` | GLM-5.1 可卸载部分占总 KV 字节的 **83.2%**（`656 / 788`） |
| `index_topk` | `1024` | `2048` | GLM-5.1 单请求热缓冲行数翻倍（MTP `k=1` 时为 `6144` 行） |
| 最大原生上下文 | `262,144` | `202,752` | `--max-model-len` 上限为 `202752` |
| 专家权重量化 | `MXFP4`（384 专家） | `FP8 E4M3` `[128, 128]` 块量化（256 路由专家 + 1 共享专家） | 走 FP8 MoE 后端（`triton` / `deep_gemm`），不用 MXFP4 Humming W4A8 |

---

## 2. 代码链路核查与实测验证

### 2.1 模型注册、注意力接线与 CUDA Graph 支持

1. **模型类映射**：在 `vllm/model_executor/models/registry.py` 与 `vllm/models/deepseek_v32/__init__.py` 中，`GlmMoeDsaForCausalLM` 在 CUDA 平台直接指向 `vllm.models.deepseek_v32.nvidia.model.DeepseekV32ForCausalLM`；开启 `--speculative-config '{"method":"mtp", ...}'` 时，`vllm/config/speculative.py`（第 802–831 行）自动将 `glm_moe_dsa` 映射为 `DeepseekV32MTPModel`（`vllm/models/deepseek_v32/nvidia/mtp.py`）。
2. **RoPE 与超参对齐**：`GLM-5.1-FP8` 的 `config.json` 配置 `rope_interleave=true`、`indexer_rope_interleave=true`、`rope_type="default"`、`kv_lora_rank=512`、`qk_rope_head_dim=64`、`qk_nope_head_dim=192`、`v_head_dim=256`。`DeepseekV32Attention` 对主干 RoPE 固定使用 `is_neox_style=False`（即交错式），对 Indexer RoPE 读取 `not config.indexer_rope_interleave`（同为交错式），与 HuggingFace `modeling_glm_moe_dsa.py` 的 `apply_rotary_pos_emb_interleave` 完全一致。
3. **HiSparse 前向与主机镜像接线**：`DeepseekV32Attention` 继承自 `MLAAttention`。开启 HiSparse 时，`fused_norm_rope` 不直接写全局 `kv_cache`，而是由 `DeepseekV32Attention.forward`（第 398–407 行）调用 `MLAAttention.update_kv_cache` 写入 `HiSparseCacheHandle.write_target` 指向的 GPU Resident 页，并在步末（主模型层在 `finish_forward`，MTP 草稿层在下一步起始 `_finish_previous_step`）镜像至锁页主机池。
4. **Breakable CUDA Graph**：`GlmMoeDsaForCausalLM` 与 `DeepseekV32MTPModel` 均已列入 `DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES`（`vllm/config/vllm.py` 第 87–103 行），在 `FULL_DECODE_ONLY` 或默认 `FULL_AND_PIECEWISE` 下自动开启 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`。

### 2.2 本地真实权重分片加载校验

抽取本地快照的真实 safetensors 分片，分别实例化 `DeepseekV32ForCausalLM`（覆盖层 0–2 稠密 MLP、层 3 含 256 路由专家 + `shared_experts` 的 MoE）与 `DeepseekV32MTP`（第 78 层），验证 `load_weights` 与 `process_weights_after_loading`：

- **非 128 整倍数投影**：`kv_a_proj_with_mqa.weight` 形状为 `[576, 6144]`（`F8_E4M3`），对应 `weight_scale_inv` 为 `[5, 48]`（`ceil(576/128) = 5`），与 `q_a_proj` `[2048, 6144]` 融合为 `fused_qkv_a_proj` `[2624, 6144]` 后由 `DeepGemmFp8BlockScaledMMKernel` 正常加载与后处理；
- **混合精度 Indexer 投影**：checkpoint 中 `indexer.wk.weight` 为 `F8_E4M3` `[128, 6144]`（带 `[1, 48]` scale），而 `indexer.weights_proj.weight` 为 `BF16` `[32, 6144]`（在 `modules_to_not_convert` 中）。加载器通过 `_try_load_fp8_indexer_wk` 自动将 `wk` 反量化为 `BF16` 并拼入 `wk_weights_proj` `[160, 6144]`；
- **MTP 词表头共享**：第 78 层包含 `eh_proj`、`enorm`、`hnorm`、`shared_head.norm` 及完整自注意力与 256 专家权重，不含独立的 `shared_head.head.weight`；主模型与草稿模型全部参数（主干验证集 `93/93`，MTP `32/32` + 自动绑定主模型 `lm_head`）零缺失加载通过。

### 2.3 `index_topk=2048` 下的热缓冲与 GPU Shared Memory 边界核算

`GLM-5.1` 的 `index_topk = 2048`。在 `vllm/v1/hisparse/runtime.py` 中：
- 单步最大查询长度 `max_query_len = 1 + num_speculative_tokens`；
- 单请求并集上限 `max_union_rows = max_query_len * index_topk`；
- 默认单请求热缓冲行数 `device_buffer_size = (max_query_len + 1) * index_topk`（上限为 `int16` 槽位限制 `32,768`）；
- 解码驻留解析内核 `hisparse_resolve_residency_kernel`（`csrc/hisparse_kernels.cu`）每个线程块所需的最小动态共享内存为：
  \[
  \text{SharedMem}_{\min} = 4 \times \bigl(2(\text{max\_union\_rows} + 1) + 3\lceil \text{hot\_size} / 32 \rceil + 7\bigr) + 2 \times \text{hot\_size}
  \]

各投机步数在 H20-3e（单线程块最大共享内存 `232,448 B`，约 `227 KiB`）上的核算值：

| 投机配置 | `max_query_len` | `max_union_rows` | 默认 `device_buffer_size` | 所需 Shared Memory / Block | 是否满足硬件上限 |
| --- | --- | --- | --- | --- | --- |
| 无 MTP（`k=0`） | `1` | `2,048` | `4,096` 行（64 块/组） | `26,148 B`（25.5 KiB） | 通过 |
| MTP `k=1` | `2` | `4,096` | `6,144` 行（96 块/组） | `47,396 B`（46.3 KiB） | 通过 |
| MTP `k=2` | `3` | `6,144` | `8,192` 行（128 块/组） | `68,644 B`（67.0 KiB） | 通过 |
| MTP `k=3` | `4` | `8,192` | `10,240` 行（160 块/组） | `89,892 B`（87.8 KiB） | 通过 |

### 2.4 单卡缩层端到端运行实测

在本机空闲 H20-3e 单卡上，使用 `GLM-5.1-FP8` 配置启动 V2 Model Runner + `FLASHMLA_SPARSE` + `fp8_ds_mla` + `MTP(k=1)` + `FULL_DECODE_ONLY` CUDA Graph + `HiSparseConnector(host_pool_gib=2)`，并压小 GPU 块池（`num_gpu_blocks_override=1200`）运行 4 条 3,000-token 并发请求：
- 自动解析块大小 `64`、布局 `BLHNC`、热缓冲 `top_k=2048, device_buffer_size=6144`；
- 主干与 autoregressive speculator 的 CUDA Graph 均正常完成捕获；
- 4 条请求全部正常生成完成，触发 **188 次** GPU Resident \(\rightarrow\) Host DRAM 页面 Spill，解码阶段从锁页主机池按需换入热缓冲且草稿层正常镜像，退出时主机池正常解绑释放。

---

## 3. 硬件门槛与 78 层全尺寸 KV 容量核算

### 3.1 显存预算（TP8 / EP8）

- **权重占用**：总权重 `704.23 GiB`。其中每层在 TP 各 rank 复制的权重（`fused_qkv_a_proj`、Indexer `wq_b` 与 `wk_weights_proj`、LayerNorm、Router Gate）共约 `2.1 GiB`，其余约 `702.1 GiB` 按 TP8/EP8 八路切分（`87.8 GiB/卡`），合计每卡权重约 **`89.9 GiB`**。
- **显卡选型**：
  - **96 GB H20**：不可跑单机 TP8（仅权重已占 ~90 GiB，无 KV 空间；而 HiSparse 禁止 PP>1，无法用双机 PP2×TP4 跑 HiSparse D）；
  - **141 GB H20-3e**：`gpu_memory_utilization=0.93` 下总预算约 `130.6 GiB`，扣除 `~89.9 GiB` 权重及 `~3.5 GiB` 运行时工作区 / 激活 / CUDA Graph 后，每卡约有 **`~37 GiB`** 可用于 KV Cache。

### 3.2 全尺寸容量与并发上限对比（TP8 单实例，每卡 37 GiB KV 预算，`fp8_ds_mla`，`host_pool_gib=256`）

开启 HiSparse 后（以 78 层 + 1 层 MTP = 79 层为例）：
- **Host Source 组**（1 组，79 个 MLA 层）：`LBNHC` 布局，每块 64 token × `656 B` = `41,984 B/层`；单机共享锁页池（`/dev/shm` mmap）下每块跨 79 层共 `3.16 MiB`，`256 GiB` 主机池可分配 **`82,850` 块（`5,302,400` token）**；
- **GPU 共享池**（7 组共用同一 `BLHNC` 物理池，单块跨度 `1,385,472 B` = `1.32 MiB`，`37 GiB` 共 **`28,675` 块**）：
  - 1 个 `hisparse_indexer` 组（79 个 Indexer 层，每块 `667,392 B`，填充对齐到 `1,385,472 B`）：每 `1,000` token 占 `21.1 MiB`；
  - 3 个 `HiSparseResidentSpec` 组（按每组最多容纳 `1,385,472 // 41,984 = 33` 层拆分为 `33 + 33 + 13` 层）；
  - 3 个 `HiSparseHotSpec` 组（同上拆分为 3 组）：每请求固定占用 `3 × (device_buffer_size / 64)` 个块。

调用 `vllm.v1.core.kv_cache_planning` 与 `vllm.v1.hisparse.layout` 实算结果如下：

| 配置（TP8 单实例，37 GiB GPU KV） | HiSparse | GPU 块数 | 单请求热缓冲 | 序列增长开销（每 1K token） | 入场最大并发 | 稳态最大并发 |
| --- | --- | --- | --- | --- | --- | --- |
| `max_len=202,752`，无 MTP | 关 | 10,097（64.6 万 tok） | — | 60.0 MiB | 3.19x | **3.19x** |
| `max_len=202,752`，无 MTP | **开** | 28,675（+主机 536.9 万 tok） | 254 MiB | 21.1 MiB | 8.07x | **8.46x（+165%）** |
| `max_len=202,752`，MTP `k=1` | 关 | 9,968（63.8 万 tok） | — | 60.8 MiB | 3.15x | **3.15x** |
| `max_len=202,752`，MTP `k=1` | **开** | 28,675（+主机 530.2 万 tok） | 381 MiB | 21.1 MiB | 7.86x | **8.23x（+161%）** |
| `max_len=202,752`，MTP `k=2` | 关 | 9,968（63.8 万 tok） | — | 60.8 MiB | 3.15x | **3.15x** |
| `max_len=202,752`，MTP `k=2` | **开** | 28,675（+主机 530.2 万 tok） | 507 MiB | 21.1 MiB | 7.66x | **8.01x（+154%）** |
| `max_len=131,072`，MTP `k=1` | 关 | 9,968（63.8 万 tok） | — | 60.8 MiB | 4.87x | **4.87x** |
| `max_len=131,072`，MTP `k=1` | **开** | 28,675（+主机 530.2 万 tok） | 381 MiB | 21.1 MiB | 11.34x | **12.16x（+150%）** |

**实测（1P1D TP8，MTP k=2，D `gpu_memory_utilization=0.93`）与上表估算的差异**：关档 D 每卡 KV 36.39 GiB、559,424 token（202,752 下 2.76x），低于估算的 63.8 万；
开档 GPU 共享池 33.47 GiB 分成 53,497 块（每块跨度约 672 KB，等于 79 层 Indexer 的页长，而不是上文假设的 1.32 MiB），主机池 82,850 块，
GPU + 主机共 2,304,977 token、202,752 下 11.37x，高于估算的 8.01x。AgentX p32 下每个在跑请求占 D 显存：关约 14.2%、开约 4.0%；
开相对关吞吐 +9.6% / +15.7%（两次）、TTFT −30% / −35%、ITL +47% / +62%（`PLAN_hisparse_dsv4_flash_1p1d.md` §11）。

按 AgentX 压测常见的平均在途上下文 `~65K` token 估算：
- **关 HiSparse**：单请求占 `~3.86 GiB`，单台 TP8 D 最多只能同时跑 **约 9–10 个请求**即打满显存触发抢占；
- **开 HiSparse（MTP `k=1`）**：单请求 GPU 稳态占用 = `381 MiB`（热缓冲）+ `1.34 GiB`（Indexer）+ 尾页 `~24 MiB` \(\approx\) **`1.74 GiB`**，单台 TP8 D 可同时跑 **约 21–22 个请求**（翻倍以上），且 256 GiB 主机池（530 万 token）对 20+ 并发留有超过 3 倍余量。

---

## 4. P/D 分离（NIXL + MooncakeStore）兼容性分析

以 MTP `k=1`（共 79 层 = 158 个可传输 KV 层）为例，非 HiSparse P 与 HiSparse D 两端的物理缓存与传输组结构如下：

| 端 | `transfer_groups` | 物理张量布局 | 页字节数（64 tok/块） |
| --- | --- | --- | --- |
| **P（HiSparse 关）** | **1 组**（`default`，含全部 158 层） | 1 个 `BLHNC` 显存打包块（`block_stride = 3,985,344 B`），公布 158 层页内偏移 | MLA `41,984 B`，Indexer `8,448 B` |
| **D（HiSparse 开）** | **2 组**：组 0 `hisparse_source`（主机 79 层 MLA）+ 组 1 `hisparse_indexer`（显存 79 层 Indexer） | 组 0 为主机 `LBNHC`（`block_stride = 41,984 B`）；组 1 为显存 `BLHNC`（`block_stride = 1,385,472 B`） | MLA `41,984 B`，Indexer `8,448 B` |

1. **为什么不能用未打补丁的原版 PR `#53592`**：原版 `NixlBaseConnectorWorker.register_kv_caches` 会把 D 端组 1 的 `BLHNC` 显存池按整行（`1,385,472 B`）注册成单个 region，而把 P 端展开为逐层 region（Indexer `8,448 B`），握手第一条请求即报 `KV cache sizes must match (local=1385472, remote=8448)`。
2. **为什么现有 `hisparse_nixl_pd_fix.patch` 零改动兼容**：
   - `base_worker.py` 中的 `hisparse_per_layer` 分支将 D 端的 79 个 Indexer 层逐层注册为 `(ptr, 8448, 1385472)`，与 79 个主机 MLA 层（`41,984 B`）一起按层序组成 `0..157` 共 158 个 region，与 P 端展开后的 158 个 region 一一对齐；
   - 两端 MLA 页字节数完全相等（均为 `41,984 B`，无 DSv4 C4 的 576 B 尾部对齐差）；
   - `pull_worker.py` 在 `not pairs.groups_match` 下自动将 P 端组 0 的块号分别拉入 D 端组 0（主机池）与组 1（显存池）；且 GLM-5.1 无滑窗组，所有组的块大小均为 `64`，前缀裁剪完全对齐。
3. **MooncakeStore 兼容**：`MooncakeStoreCoordinator.from_kv_cache_config` 实测在 P 端生成 1 个组（158 层）、在 HiSparse D 端生成 2 个组（79 主机层 + 79 显存层）；补丁中“用 `kv_cache_config.num_blocks` 替代扩展前 `num_gpu_blocks`”、“P 端 10 s 停摆释放兜底”以及“`start_main.sh` 启动前 `compact_memory` 防驱动 order-10 锁页失败”对 GLM-5.1 同样生效且必需。
4. **约束保持不变**：P 端不能开 HiSparse（NIXL 不支持混合内存生产者）；Mooncake P2P（`MooncakeConnector`）不支持 HiSparse，P\(\rightarrow\)D 必须走 NIXL 两阶段代理（`mc_proxy.py --pd-protocol nixl`）。

---

## 5. 启动与压测配置指南（对比 DSv4-Pro 的改动项）

从现有 DSv4-Pro 脚本（如 `agentx_12node_20261103/scripts12n/start_main.sh`）切换到 `GLM-5.1-FP8` 时，需调整以下 6 项：

| 配置项 | DSv4-Pro 原配置 | GLM-5.1-FP8 应配值 | 原因 |
| --- | --- | --- | --- |
| `--max-model-len` | `262144` | **`202752`**（或 `131072`） | `config.json` 的 `max_position_embeddings=202752`，超出会报错 |
| `--attention-config` | `{"backend":"FLASHMLA_SPARSE_DSV4"}` | **去掉 backend 指定**（自动选 `FLASHMLA_SPARSE`） | `FLASHMLA_SPARSE_DSV4` 仅限 DSv4；GLM-5.1 用通用 `FLASHMLA_SPARSE` |
| `--moe-backend` 与环境变量 | `--moe-backend humming` + `VLLM_HUMMING_*` | **`--moe-backend deep_gemm`**（P、D 都设）；去掉 `VLLM_HUMMING_*` | 专家是 FP8 `[128,128]` 块量化而非 MXFP4。不指定时 SM90 + EP 自动选 FlashInfer CUTLASS（这些机器未验证）；`deep_gemm` 即 `TritonOrDeepGemmExperts`，1P1D 实测可用 |
| `--speculative-config` | `{"method":"mtp","num_speculative_tokens":2,...}` | 优先 **`"num_speculative_tokens": 1`** | 权重仅 1 层 MTP（`num_nextn_predict_layers=1`）；`k=2` 会循环跑同一层且每请求多占 126 MiB 热缓冲 |
| `--reasoning-parser` / `--tool-call-parser` | `--reasoning-parser deepseek_v4` | **`--reasoning-parser glm45`**（或 `glm47`）、需要工具解析时加 **`--tool-call-parser glm47`** | `chat_template.jinja` 使用 `<think>...</think>` 与 `<tool_call>...<arg_key>...` XML 格式 |
| 代理思考注入开关 | `--inject-thinking-high`（注入 `thinking=true, reasoning_effort="high"`） | **去掉 `--inject-thinking-high`** | GLM-5.1 模板默认已在 `<|assistant|>` 后拼 `<think>`（模板开关名为 `enable_thinking`，默认开启） |

> 注：**不要传 `--prefix-cache-retention-interval`**：retention 只作用于滑窗 / Mamba 组，GLM 全是普通 MLA 层，PR 树在调度器初始化时拒绝非零值（`prefix_cache_retention_interval is set but this model has no sliding-window or Mamba KV cache group`；HiSparse D 不走这条检查，P 与非 HiSparse D 会启动失败）。线性层建议保留 `VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0`。
>
> P/D 下另需加大 Mooncake store 租约：GLM 每 token KV 约 62 KB，P 从 store 读回 17 万 token 以上的前缀时（每 TP rank 约 11 GB）可能超过 master 默认 10 s 的 `default_kv_lease_ttl`，报 `LEASE_EXPIRED` 并让请求失败（p32 两档共 3 次）。
> `mooncake_master --default_kv_lease_ttl 60000`（`store_12n.sh` 的 `STORE_LEASE_TTL`）后重跑两档 0 失败。

### 参考启动命令（单机 8×H20-3e TP8，D 节点 / 单实例开启 HiSparse）

```bash
MODEL=/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db
PY=/dockerdata/.vllm_hisparse/bin/python

export LD_LIBRARY_PATH=/dockerdata/hisparse_run/lib:${LD_LIBRARY_PATH:-}
export PATH=/dockerdata/hisparse_run/gccshim:$PATH
export DG_JIT_CACHE_DIR=/dockerdata/hisparse_run/dg_cache
export DG_CACHE_DIR=/dockerdata/hisparse_run/dg_cache
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1

# 避免碎片化宿主机上 8 个 TP rank cudaHostRegister 256 GiB 共享池触发内核 order-10 分配失败
echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true

"$PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --served-model-name glm-5.1 \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --kv-cache-dtype fp8_ds_mla \
  --max-model-len 202752 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"draft_sample_method":"probabilistic"}' \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.93 \
  --distributed-executor-backend mp \
  --kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":256}}' \
  --port 8200
```

若组成 1P1D 或多机 P/D（加 MooncakeStore + NIXL），只需照 `start_main.sh` 将 `--kv-transfer-config` 替换为：
- **P 端**（`--enforce-eager --max-num-batched-tokens 8192 --gpu-memory-utilization 0.90`）：`MultiConnector[MooncakeStoreConnector(kv_both), NixlConnector(kv_producer)]`；
- **D 端**：`MultiConnector[NixlConnector(kv_consumer), MooncakeStoreConnector(kv_consumer), HiSparseConnector({"host_pool_gib": 256})]`。
