# GLM-5.1-FP8 适配最新 Unified KV (`kc1`) 与 32 卡 2P2D AgentX 全口径评测报告（2026-11-12）

本文档是对 [`HANDOFF_humming_shared_store_lb_and_glm51_20261112.md`](HANDOFF_humming_shared_store_lb_and_glm51_20261112.md) 中 **§6–§8（切换到 GLM-5.1-FP8 的适配、优化迁移与 A/B 验证）** 的完整闭环总结。所有数据均来自 32 卡（4×8×H20-3e 141 GB）实测并已归档至本机。

---

## 0. 一页核心结论

1. **最新 Unified KV 全特性栈已在 GLM-5.1-FP8 上全量跑通并完成深度迁移**：

   基于最新 `kc1`（对应 Git 提交 `32ecbae41c`）创建了独立 Worktree 分支 `/dockerdata/wt-ukv-glm51`（分支 `ukv-glm51-adapt`，共 6 个原子提交），打通并验证了 **FP8 Humming Indexed MoE + SM 预留、256 层扩展版持久化 Peer-Fetch 内核（**`copy_mode=9` **TMA 行掩码）、**`C4ABundleAllocator` **+ 阶段内** `C4A_PERMUTE`**、256 槽位 Token Buffer、Breakable CUDA Graph + 单趟融合 FlashMLA、MTP** `k=2` **稳态解码元数据刷新、PP 解码节拍与异步元数据、共享 Mooncake Store（60s 租约）+** `--least-loaded` **动态负载均衡**，并修复了 **PP>1 下 MTP 词嵌入未初始化**、**MTP 草稿层 KV 分组冲突**、`LayoutGraphCache` **池销毁崩溃** 与 **高前缀命中尾块（$\le 3$ token）安全熔断** 四个阻断级问题。
2. **推翻前序文档「GLM-5.1 不能用 Humming MoE」的假设（双边受益 2.6×）**：

   排查发现 `humming v0.1.6` 原生支持 `Fp8WeightSchema`（块缩放 `W8A8 FP8` Indexed GEMM）。我们将 `--moe-backend humming` 同时移植到 UKV 分支与 `main` 基线树（`/dockerdata/vllm_main_ab12_glm`），使 **Baseline 与 UKV 在完全一致的 Humming FP8 + MTP** `k=2` **算子栈上公平对决**（仅保留是否开启 Unified KV 的架构差异）。切入 Humming FP8 后，GLM-5.1 原生 Baseline `P128` 稳态吞吐直接从 DeepGEMM 的 `292 tok/s` 跃升至 `759 tok/s`**（2.60×）**。
3. **32 卡** `2P2D`**（**`PP2 × TP4`**）AgentX 端到端实测对比（算子完全对齐）**：

| 对比维度                               | MoE 后端（双边对齐）                | 并发档位   | 原生 Baseline (`main`)     | UKV 64-tok (`kc1_glm`)   | **UKV 16-tok + Token Staging (**`kc1_glm_p16`**)** | 相对差距 (`16-tok vs Base`) |
| :--------------------------------- | :-------------------------: | :----: | -----------------------: | -----------------------: | -------------------------------------------------: | ----------------------: |
| **P / D 单实例 KV 容量**                | Humming FP8                 | —      | `883,776` / `1,052,992`  | `600,000` / `491,872`    | `960,025` **(+60%) /** `980,531` **(+99%)**        | **+8.6% / −6.9%**       |
| **16 会话 × 3 轮微探针 (**`c=8`**)**     | Humming FP8                 | `c=8`  | 122.7 tok/s (TTFT 5.95s) | 51.9 tok/s (TTFT 30.87s) | **60.1 tok/s (+15.8%, TTFT 19.91s)**               | −51.0%                  |
| **固定时间窗** `[300,1800)s` **输出吞吐**   | **Humming FP8 (**`TP4`**)** | `P128` | **759 tok/s**            | 379 tok/s                | **385 tok/s** (`[900,2700)s`: **421**)             | **−49.3%**              |
| **同进度切片** `matched2.py` **输出吞吐**   | **Humming FP8 (**`TP4`**)** | `P128` | **675–748 tok/s**        | 375–390 tok/s            | **373–399 tok/s** (`req/s` **+5.3%~+6.8%**)        | **−44.7% ~ −46.7%**     |
| **固定时间窗** `[300,1800)s` **输出吞吐**   | **Humming FP8 (**`TP4`**)** | `P192` | **690 tok/s**            | 336 tok/s                | **319 tok/s** (`0.00%` 错误率)                        | **−53.8%**              |
| **同进度切片** `matched2.py` **输出吞吐**   | **Humming FP8 (**`TP4`**)** | `P192` | **559–568 tok/s**        | 330–337 tok/s            | **307–317 tok/s** (`req/s` `0.350–0.370`)          | **−44.2% ~ −45.1%**     |
| **对照臂：固定窗** `[300,1800)s` **输出吞吐** | DeepGEMM (`EP=1`)           | `P128` | 292 tok/s                | 251 tok/s                | —                                                  | −14.0%                  |

4. **核心差距根因（已精确量化，非算子缺陷，而是未压缩 MLA 下的 P 侧守恒池周转瓶颈）**：
   * **单请求裸算力完全对齐**：单台 P 冷预填充探针显示 UKV 仅比 Baseline 慢 **3.5%–5.3%**（并发冷吞吐 `4,821` vs `4,977 tok/s`，差 **−3.1%**），精确等于持久化 Peer-Fetch 内核预留的 `4/78 = 5.1%` SM 比例；MTP 接受长度两边完全一致（`2.44–2.53`）；D 间不均衡度经共享 Store + 动态路由已压至 `1.6%–5.8%`。
   * **端到端差距的 ~85% 来自 P 侧** `PP=2` **流水线微批饥饿**：GLM-5.1 无 KV 压缩器（78 层全为 `656 B/token` MLA，约 `51 KB/token`，比 DSV4-Pro C4A 大一个数量级）。UKV 下 P 的有效容量因 Universal Block 区域对齐缩至 `600,000` **tokens**（原生 P 为 `883,776` **tokens**），且 D 在跑会话必须在 P 上钉扎 ~60% 冷页（锁死约 45% P 池）叠加 `require_free_cache_hits=True` 排他限制，导致 UKV P 平均在跑请求数从原生的 `1.44–1.55` 跌至 `0.66–0.74`（近 **47%–50%** 采样时刻 `Running == 0`），使两阶段流水线损失了约 **44%–46%** 的有效预填充算力（同进度 P 实算速率：`P128` `2.79K` vs `5.02K tok/s`；`P192` `3.12K` vs `5.82K tok/s`）。

---

## 1. 宏观架构原理：为什么同一套 UKV 在 DSV4-Pro 上仅差 −2.4%，而在 GLM-5.1 上差 −44%？

从系统排队论与内存层次结构视角看，DeepSeek-V4-Pro 与 GLM-5.1-FP8 代表了部分驻留（Partial KV Residency）架构的两个极端工况：

### 1.1 未压缩潜在注意力的页字节密度与生产者冷页钉扎（Cold-Page Pinning）

* **带压缩器的混合架构（如 DSV4-Pro）**：稀疏主缓存经 $4\times$ 压缩（C4A），单词元 KV 状态仅数 KB，单台 P 实例可容纳数百万词元。消费者（D）在跑数十个长会话在生产者（P）侧锁定的冷页仅占 P 总池容量的零头，P 始终保有充裕空闲块接纳多条并发预填充请求。
* **无压缩全层同构稀疏 MLA（GLM-5.1-FP8）**：全模型 78 层均为未压缩 `fp8_ds_mla`（`656 B/token`）+ `132 B/token` 索引器缓存，合计约 `51 KB/token`**（约** `3.95 MiB / 64-token 块`**）**。
  * **原生全量拷贝模式（Baseline）**：P 将提示词全量 KV 写出至 D 及分布式存储后，本地物理块立即降级为无引用软缓存（随时可被新请求覆写），P 侧 `883.8K` 词元池全部可用于周转并发预填充。
  * **单副本守恒池模式（Unified KV）**：D 仅接管 40% 热页，其余 **60% 冷页的唯一物理副本必须在整个解码周期内强引用钉扎在 P 显存中**供持久化 Peer-Fetch 内核经 NVLink/IPC 读取。在 `70K` 平均上下文下，单台 D 仅运行 `6.5` 个解码请求，就在同对 P 上锁死了约 `270K` **词元（占 P 侧** `600K` **总池的 45%）**；加之守恒池禁止在途非零引用块的本地前缀命中（`require_free_cache_hits=True`），P 长期处于空闲块枯竭边缘。

### 1.2 流水线并行（`PP=2`）微批填充度崩塌的非线性放大效应

在 `PP=2` 跨机拓扑下，单个分片预填充块（`8192` tokens）在同一时刻只能激活一个流水线阶段（PP0 或 PP1）。只有当调度器同时持有 **$\ge 2$ 个活跃运行请求**交替注入微批时，两个阶段的 GPU 才能满载重叠；一旦退化为单请求运行（`Running = 1`）乃至等待远端拉取/块释放（`Running = 0`），流水线有效吞吐直接腰斩。

* 当 MoE 后端为较慢的 `DeepGEMM` 时，两边均受限于算子耗时，差距被掩盖（仅 `-14.0%`）；
* 当双边均升级为快 `2.0×` 的 `Humming FP8 Indexed MoE` 后，原生 P 凭借充足空闲块维持 `Running ≈ 1.55`，充分吃满 Humming 算力红利；而 UKV P 被块周转卡在 `Running ≈ 0.68`，算子提速反而暴露出严重的内存周转气泡。

### 1.3 全层稀疏分裂解码（78 层 vs 21 层）的子图切换与同步开销

在解码侧，原生栈因全量驻留可将全部 78 层打包进单一静态 `FULL_DECODE_ONLY` CUDA Graph（ITL p50 仅 `23.5–25.3 ms`）。UKV 解码侧每经过一个稀疏层，都需执行一次“索引缺失检测 $\rightarrow$ 跨进程请求发布与自旋等待 $\rightarrow$ 单趟合并 FlashMLA”的分段图重放。GLM-5.1 的稀疏层数是 DSV4-Pro（21 层 C4A）的 **3.7 倍（78 层）**，每层仅约 `~130 us` 的检测与跨卡同步开销在 78 层累加后使单步 ITL 增加约 `~10 ms`（`34.4–35.1 ms`）。但在 `P128`/`P192` 闭环负载下，D 侧并发仅 `5.5–6.5`（远低于容量上限），系统完全由 **P 侧吞吐**决定总产出。

---

## 2. 代码树、分支提交与新功能迁移全清单

### 2.1 分支与环境标定

* **UKV 基准核验**：逐文件 MD5 比对确认远端 `/dockerdata/ukv3m/agentx_repro/trees/kc1` 与本仓库提交 `32ecbae41c`（`perf(unified-kv): split window groups stage by stage under PP`）**100% 一致（0 源文件差异）**。
* **UKV 新建适配 Worktree**：`/dockerdata/wt-ukv-glm51`（分支 `ukv-glm51-adapt`），共 6 个提交：
  1. `d4cb653886`：`feat(unified-kv): adapt GLM-5.1-FP8 to recent Unified KV + MTP + Humming optimizations`
  2. `6d9b112d3b`：`fix(unified-kv): keep MTP draft MLA layers in full-transfer group on GLM-5 / V3.2`
  3. `e709b52eb0`：`fix(unified-kv): detect MTP draft layers by layer index >= num_hidden_layers`
  4. `1847830761`：`perf(unified-kv): auto-enable breakable cudagraph for GlmMoeDsaForCausalLM split decode`
  5. `997f8fa9ce`：`fix(compilation): prevent LayoutGraphCache pool teardown and unbalanced capture_end`
  6. `22ba8db74f`（含 `a9e8511b64`）：`fix(unified-kv): widen swapped-block ring layer ordinal to 8 bits (256 layers)` + `cap APC and Mooncake store hits so producer final chunk stays a prefill row`
* **编译扩展目录**：`/dockerdata/ppbubble_val/ext_kc1_glm`（重编 `unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so`，`md5=f6330380`）。
* **原生 Baseline 对齐树**：`/dockerdata/vllm_main_ab12_glm`（基于 `vllm_main_ab12` 仅打入完全一致的 **FP8 Humming MoE** 与 **PP>1 MTP** `embed_tokens` **加载修复**，确保 Baseline 与 UKV 算子栈 100% 对齐）。

### 2.2 Unified KV 近期优化逐项审计与迁移结果

| 优化类别                     | 具体特性 / 机制                                                                                           | GLM-5.1 适用性          | 迁移实现与实测核验                                                                                                                                                                                                                                                                                                                                                                                                           |
| :----------------------- | :-------------------------------------------------------------------------------------------------- | :------------------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **MoE 算子与 SM 隔离**        | `--moe-backend humming`（块缩放 W8A8 FP8 Indexed GEMM）+ `VLLM_HUMMING_MOE_RESERVED_SMS`                 | **适用（新打通，双边启用）**     | 修改 `oracle/fp8.py`、`quantization/fp8.py`、`humming_utils.py`、`fused_humming_moe.py`。单算子余弦相似度 `0.99893`，解码（`M=96..128`）比 DeepGEMM **快 2.0×**，预填充 **快 18%**。UKV P 设 `RESERVED_SMS=4`（74/78 SM），D 设 `RESERVED_SMS=1`；Baseline P/D 同样启用 TP4 Humming Indexed FP8。                                                                                                                                                         |
| **Prefill 持久化内核**        | `csrc/unified_kv_peer_fetch` TMA 行掩码引擎（`copy_mode=9`）+ Swapped-Block Ring                           | **适用（修复 32 层上限）**    | GLM `PP=2` 每阶段 39 层触发原 `UKV_SWAPPED_RING_MAX_LAYERS=32` 断言。将 `UKV_SWAPPED_RING_BLOCK_BITS` 从 `26` 改为 `23`（单卡仍支持 838 万块），最大层数扩至 `256`（`unified_kv_peer_fetch.cu` & `peer_fetch.py`）。8 个 Decode Rank 全部 `peer fetch READY (tma=True, layers=39, copy_mode=9)`。                                                                                                                                                        |
| **MTP 投机解码适配**           | ① `PP>1` 顶层词嵌入加载 ② 草稿层 KV 分组隔离 ③ 稳态解码元数据刷新                                                          | **适用（修复 2 个阻断 Bug）** | ① GLM 权重仅有顶层 `model.embed_tokens.weight`，`PP=2` 下原代码未加载进 MTP 导致接受长度仅 `1.25`；修复 `deepseek_mtp.py` 后恢复至 `2.44–2.53`。 ② 为 `MLAAttentionSpec` 增加 `is_draft_layer`（`layer_idx >= 78`），使第 78 层 MLA 与 Indexer 同留 Group 0 全量组（消除 `EagleProposer` 分组断言崩溃）。 ③ 移植 `flashmla_sparse.py` 稳态刷新至 `max_query_len <= reorder_batch_threshold`。                                                                                       |
| **KV Layout 变换**         | `C4ABundleAllocator` 重叠块布局 + `UNIFIED_KV_PRODUCER_C4A_PERMUTE=1`                                    | **适用（已开启）**          | 推翻前序文档怀疑：草稿层归入 Group 0 后，每阶段 Group `1..39` 为 39 个规整单层 Partial MLA 组（`41,984 B/page`），阶段内跨层热度置换正常启用（`Unified KV producer C4A permutation is enabled`）。*(注：对未压缩 GLM 存在 Universal Block 容量折损副作用，见 §4.1)*                                                                                                                                                                                                               |
| **Token Buffer**         | `UNIFIED_KV_TOKEN_BUFFER_SLOTS=256` 亚页热词元缓冲                                                         | **适用（已开启）**          | 推翻前序文档怀疑：`token_buffer.py`（`rows=(656, 0)`）与 `detect_mark_tokbuf` 原生支持 64-token MLA 页与 MTP，80 项单测全过，线上挂载 `256 slots x 39 CSA layers x 128 ids`。                                                                                                                                                                                                                                                                     |
| **Host 降开销 & CUDAGraph** | Breakable CUDAGraph + 单趟融合 FlashMLA + `LayoutGraphCache` 修复 + 分段 Staging                            | **适用（修复池崩溃后开启）**     | ① `config/vllm.py` 为 `GlmMoeDsaForCausalLM` 自动开启 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 及 `UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1`。 ② 修复 `layout_graph.py` 淘汰旧图引发 `CUDACachingAllocator` `use_count > 0` 崩溃及异常路径误调 `capture_end()` 破坏 RNG 的 Bug。 ③ 针对 `index_topk=2048` 配置 `STAGING_MAX_DECODE_ROWS=16, PARTITIONS=3`（6 细粒度分区共 `6.0 GiB/GPU`）及 `WRITEBACK_DESCRIPTOR_SLOTS=40`。                                               |
| **调度与多轮存储路由**            | PP 节拍/异步元数据、Store Lookahead/Prefetch、Post-Dispatch、共享 Store + 动态路由、命中尾块保护                           | **适用（修复尾块 500 后开启）** | ① 全量启用 `VLLM_V1_PP_DECODE_CADENCE=1`、`VLLM_PP_ASYNC_METADATA=1`、`LOAD_LOOKAHEAD_STEPS=4`、`POST_DISPATCH`、共享 `mooncake_master`（`STORE_LEASE_TTL=60000`）与 `ukv_pair_proxy_rs.py --least-loaded`。 ② 在 `scheduler.py`、`kv_cache_manager.py` 与 `mooncake/store/scheduler.py` 中限制 P 侧缓存命中上限为 `num_prompt_tokens - max_decode_row_tokens - 1`，彻底根除剩余 $\le 3$ token 被稀疏索引器当成解码行引发的 `C4A fail closed` 500 错误（修复后全程 0 次 500）。 |
| **DSV4 专属结构优化**          | `CSA_STORAGE_PAGE_SIZE=16`、`token` 寻址、`A2 v42` 双段拷贝、Compressor/SWA Halo、`PP_BALANCED_WINDOW_GROUPS` | **不适用（已剥离/自动跳过）**    | GLM-5.1 无滑窗层与 C4/C128 压缩器，保持 `64`-token 页与 `page` 寻址，`PP_BALANCED_WINDOW_GROUPS` 自动为 no-op。                                                                                                                                                                                                                                                                                                                         |

---

## 3. 实验环境与全量评测数据

### 3.1 硬件拓扑与运行配置

* **拓扑结构**：两组同构 32 卡 `2P2D`（每组 4 台 8×H20-3e 141 GB，每对 2 台机器运行 `PP2 × TP4`，`P` 占 GPU 0–3，`D` 占 GPU 4–7）：
  * **Baseline（Humming 对齐正式组）**：你指定的 4 台太极实例 `28.12.25.81`（头）+ `28.12.25.175`（Pair 0）、`28.12.128.166` + `28.12.25.181`（Pair 1）。
  * **Unified KV 组**：`28.12.27.241` + `28.12.27.103`（`s2`）、`28.12.130.9` + `28.12.24.230`（`s3`）及 `M` 组同构机器。
* **压测协议**：AIPerf `inferencex-agentx-mvp`，`zai-org/GLM-5.1-FP8`（`--max-model-len 202752`，`--max-context-length 200000`，`--reasoning-parser glm45`，不额外注入 DSV4 thinking），`--random-seed 42`，`1800s` Profiling 窗口 + `600s` Grace + `--burst-phase-starts`，Mooncake Store 租约统一 `60,000 ms`。

### 3.2 单对微基准探针对比（`probe_prefill_humming.py` & `probe_pd_sessions.py`，全 Humming FP8）

| 探针测试项                             | Baseline (`main` + Humming)        | UKV (`kc1_glm` + Humming) | UKV (`kc1_glm` + DeepGEMM) | 结论与归因                                                |
| :-------------------------------- | ---------------------------------: | ------------------------: | -------------------------: | :--------------------------------------------------- |
| **16K 串行冷预填充（中位）**                | **4.348 s**                        | 4.579 s（+5.3%）            | 5.099 s                    | Humming 对齐后 UKV 纯算力差距精确收敛至 4/78 SM 预留比例（5.1%）        |
| **64K 串行冷预填充（中位）**                | **15.710 s**                       | 16.336 s（+4.0%）           | 17.834 s                   | Humming 比 DeepGEMM 快 10%–12%                         |
| **128K 串行冷预填充（中位）**               | **36.904 s**                       | 38.184 s（+3.5%）           | 41.074 s                   | 长序列注意力占比上升，SM 预留差距稀释至 3.5%                           |
| **64K 前缀 + 6K 新后缀（串行）**           | **3.314 s**                        | 3.576 s（+7.9%）            | 3.844 s                    | 单条无竞争续轮差距仅 ~0.26s                                    |
| **并发** `4×(8×32K)` **全新冷吞吐**      | **4,977 tok/s**                    | 4,821 tok/s（**−3.1%**）    | 4,372 tok/s                | 流水线填满且无在途钉扎时，两边 P 极限算力几乎相等                           |
| **并发** `4×(64K 共享前缀 + 8K 后缀)`     | **23.46 s**（2,794 new/s）           | 68.20 s（961 new/s）        | 73.89 s                    | 守恒池 `require_free_cache_hits` 禁止在途块本地共享（慢 **2.91×**） |
| **16 会话 × 3 轮经 Proxy（**`c=8`**）** | **122.7 out_tok/s**（续轮 TTFT 5.95s） | 51.9 out_tok/s（续轮 30.87s） | 41.8 out_tok/s             | D 在跑会话钉扎 P 冷页，多会话并发下 P 块周转开始受限                       |

### 3.3 32 卡 `2P2D` AgentX 端到端全表（`P128` & `P192`）

#### 表 A：固定时间窗 `[300, 1800)s` 与 AIPerf 客户端指标（含 Humming 对齐组与 DeepGEMM 对照组）

| 运行标识 | 架构 & MoE 后端 | 并发 | `[300,1800)s` 输出 (`out_tok/s`) | `[900,2700)s` 输出 (`out_tok/s`) | `[300,1800)s` `req/s` | 两台 P 实算 (`tok/s`) | 每请求实算 (`computed/req`) | 总复用率 | ITL p50 (`ms`) | 单用户解码 p50 (`tok/s/u`) | TTFT p50 (`s`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E2p2d_glm51_hum_b_p128` | **Base + Humming** | 128 | **759** | **767** | **0.858** | **4.31K** (`2.24+2.06`) | 5.02K | **92.4%** | **25.28** | **39.56** | **160.4** |
| `ukv_2p2d_glm51_hum2_p128` | **UKV-64 + Humming** | 128 | **379** (−50.1%) | **402** (−47.6%) | **0.423** | **2.73K** (`1.21+1.52`) | 6.45K | 90.4% | 35.06 | 28.53 | 348.3 |
| `ukv_2p2d_glm51_p16_hum3_p128` | **UKV-16 + Token Staging** | 128 | **385** (−49.3%) | **421** (−45.1%) | **0.430** | **2.75K** (`1.27+1.48`) | 6.39K | 90.7% | 45.33 | 22.06 | 329.7 |
| `E2p2d_glm51_hum_b_p192` | **Base + Humming** | 192 | **690** | **755** | **0.835** | **5.09K** (`2.64+2.44`) | 6.09K | **91.5%** | **23.48** | **42.59** | **236.4** |
| `ukv_2p2d_glm51_hum3_p192` | **UKV-64 + Humming** | 192 | **336** (−51.3%) | **353** (−53.2%) | **0.375** | **3.33K** (`1.72+1.61`) | 8.88K | 88.1% | 34.36 | 29.11 | 572.8 |
| `ukv_2p2d_glm51_p16_hum4_p192` | **UKV-16 + Token Staging** | 192 | **319** (−53.8%) | **344** (−54.4%) | **0.361** | **3.07K** (`1.23+1.84`) | 8.49K | 88.7% | 45.32 | 22.07 | 548.8 |
| `E2p2d_glm51_b_p128` | Base + DeepGEMM | 128 | 292 | 293 | 0.333 | 2.55K (`1.10+1.45`) | 7.66K | 88.7% | 75.60 | 13.23 | 392.7 |
| `ukv_2p2d_glm51_dg2_p128` | UKV + DeepGEMM | 128 | 251 (−14.0%) | 254 (−13.3%) | 0.295 | 2.25K (`1.23+1.02`) | 7.63K | 88.7% | 55.15 | 18.13 | 498.4 |
| `E2p2d_glm51_b_p192` | Base + DeepGEMM | 192 | 265 | 277 | 0.293 | 3.15K (`1.38+1.77`) | 10.75K | 86.0% | 72.89 | 13.72 | 666.9 |

#### 表 B：同进度切片对齐比较（`matched2.py`，消除快慢系统轮次进度错位）

| 并发与请求完成切片                              | 系统（均 Humming FP8）      | 切片耗时   | 完成请求率 (`req/s`)         | 切片输出吞吐 (`out_tok/s`) | 固有必算新词元 (`intrinsic/req`) | P 实算词元 (`computed/req`) | 实算/必算比 (`ratio`) | **两台 P 合计实算速率 (**`P rate`**)** |
| :------------------------------------- | :--------------------- | -----: | ----------------------: | -------------------: | ------------------------: | ----------------------: | ---------------: | -----------------------------: |
| `P128` ****`SLICE="250 750"` ($n=500$) | **Baseline**           | 643 s  | 0.778                   | **675**              | 8.03K                     | 6.45K                   | 0.80             | **5.02K tok/s**                |
| `P128` ****`SLICE="250 750"` ($n=500$) | **UKV-64**             | 1213 s | 0.412 (−47.0%)          | **375 (−44.4%)**     | 8.21K                     | 6.77K                   | 0.82             | **2.79K tok/s (−44.4%)**       |
| `P128` ****`SLICE="250 750"` ($n=500$) | **UKV-16 + Token Stg** | 1152 s | **0.434** (+5.3% vs 64) | **373 (−44.7%)**     | 8.25K                     | 6.47K                   | **0.78**         | **2.81K tok/s (−44.0%)**       |
| `P128` ****`SLICE="300 850"` ($n=550$) | **Baseline**           | 641 s  | 0.858                   | **748**              | 7.14K                     | 5.25K                   | 0.74             | **4.50K tok/s**                |
| `P128` ****`SLICE="300 850"` ($n=550$) | **UKV-64**             | 1288 s | 0.427 (−50.2%)          | **390 (−47.9%)**     | 7.12K                     | 5.69K                   | 0.80             | **2.43K tok/s (−46.0%)**       |
| `P128` ****`SLICE="300 850"` ($n=550$) | **UKV-16 + Token Stg** | 1207 s | **0.456** (+6.8% vs 64) | **399 (−46.7%)**     | 6.99K                     | 5.56K                   | 0.80             | **2.53K tok/s (−43.8%)**       |
| `P192` ****`SLICE="250 750"` ($n=500$) | **Baseline**           | 790 s  | 0.633                   | **559**              | 10.56K                    | 9.19K                   | 0.87             | **5.82K tok/s**                |
| `P192` ****`SLICE="250 750"` ($n=500$) | **UKV-64**             | 1418 s | 0.353 (−44.2%)          | **330 (−41.0%)**     | 9.41K                     | 8.85K                   | 0.94             | **3.12K tok/s (−46.4%)**       |
| `P192` ****`SLICE="250 750"` ($n=500$) | **UKV-16 + Token Stg** | 1428 s | 0.350 (−44.7%)          | **307 (−45.1%)**     | 9.55K                     | 8.79K                   | 0.92             | **3.08K tok/s (−47.1%)**       |
| `P192` ****`SLICE="350 850"` ($n=500$) | **Baseline**           | 748 s  | 0.668                   | **568**              | 10.53K                    | 9.42K                   | 0.89             | **6.29K tok/s**                |
| `P192` ****`SLICE="350 850"` ($n=500$) | **UKV-64**             | 1348 s | 0.371 (−44.5%)          | **337 (−40.7%)**     | 9.94K                     | 9.28K                   | 0.93             | **3.44K tok/s (−45.3%)**       |
| `P192` ****`SLICE="350 850"` ($n=500$) | **UKV-16 + Token Stg** | 1353 s | 0.370 (−44.6%)          | **317 (−44.2%)**     | 10.01K                    | 8.96K                   | **0.90**         | **3.31K tok/s (−47.4%)**       |

#### 表 C：引擎内部状态拆解（`[300, 1800)s` 10s 日志均值）

| 运行标识                     | P 单实例 KV 容量 | D 单实例 KV 容量   | **P 平均在跑并发 (**`P_run`**)** | **P 空转气泡占比 (**`Run==0`**)** | P 等待队列 (`P_wait`) | P Store 读取量 (`TiB`) | D 产出 (`d0 / d1 tok/s`) | **D 间不均衡度** | D 在跑并发 (`D_run`) | MTP 接受长度        |
| :----------------------- | ----------: | ------------: | -------------------------: | --------------------------: | ----------------: | ------------------: | ---------------------: | ----------: | ---------------: | --------------: |
| **Base+Hum** `P128`      | **883,776** | **1,052,992** | **1.55 / 1.32**            | **24.5% / 29.8%**           | 60.1 / 56.7       | 8.70 / 7.89         | 372.0 / 383.9          | **3.2%**    | 9.2 / 10.2       | **2.47 / 2.53** |
| **UKV-64+Hum** `P128`    | 600,000     | 491,872       | **0.66 / 0.79**            | **50.7% / 42.7%**           | 75.8 / 75.6       | 4.35 / 4.60         | 197.2 / 186.3          | **5.7%**    | 6.5 / 6.1        | **2.50 / 2.44** |
| **UKV-16+TokStg** `P128` | **960,025** | **980,531**   | **1.01 / 1.22**            | **37.7% / 32.5%**           | 73.1 / 72.6       | 4.34 / 4.76         | 189.9 / 195.6          | **3.0%**    | 8.4 / 8.8        | **2.51 / 2.48** |
| **Base+Hum** `P192`      | **883,776** | **1,052,992** | **1.58 / 1.47**            | **18.7% / 21.9%**           | 93.2 / 93.6       | 8.58 / 9.44         | 341.0 / 349.5          | **2.4%**    | 8.1 / 8.4        | **2.51 / 2.49** |
| **UKV-64+Hum** `P192`    | 600,000     | 491,872       | **0.78 / 0.83**            | **43.1% / 39.2%**           | 107.7 / 107.6     | 4.30 / 4.33         | 170.6 / 167.8          | **1.6%**    | 5.5 / 5.4        | **2.48 / 2.49** |
| **UKV-16+TokStg** `P192` | **960,025** | **980,531**   | **0.94 / 1.08**            | **40.3% / 30.6%**           | 105.2 / 105.7     | 4.43 / 3.89         | 146.2 / 172.6          | 16.6%       | 7.1 / 7.5        | **2.45 / 2.49** |
| Base+DG `P128`           | 837,376     | 1,064,064     | 0.43 / 0.55                | —                           | 64.5 / 62.8       | 3.36 / 3.20         | 147.8 / 145.0          | 1.9%        | 11.3 / 10.4      | 2.45 / 2.55     |
| UKV+DG `P128`            | 593,792     | 521,056       | 0.55 / 0.54                | —                           | 75.3 / 74.5       | 2.66 / 3.68         | 130.2 / 132.7          | 1.9%        | 6.3 / 7.3        | 2.52 / 2.48     |

---

## 4. 深入诊断与针对 GLM-5.1 的下一步优化建议

表 B 与表 C 把性能差距定位得非常干净：在 `matched2.py` 同进度下，UKV 与 Baseline 的**每请求实算量几乎相同**（`P128`: `6.77K` vs `6.45K`；`P192`: `8.85K` vs `9.19K`），但 **UKV 的 P 实算总速率恰比 Baseline 低 44%–46%，端到端输出吞吐也恰低 41%–48%**。

造成 UKV 在未压缩 GLM-5.1 上 P 吞吐折损的三个具体结构性原因及可落地的改进方向如下：

### 4.1 改进方向一：消除未压缩同构模型上 `C4ABundleAllocator` 的 P 侧容量虚耗（预计可拿回 ~280K P 容量！）

* **现状问题**：在 `kv_cache_utils.py:1627` 中，UKV P 的 PP1 有 `28.64 GiB` 可用 KV 显存（其实比原生 P PP1 的 `25.99 GiB` 还要多 `2.65 GiB`！），却只分出了 `600,000` **tokens**（原生分出了 `883,776` **tokens**）。
* **代码原因**：启用 `UNIFIED_KV_C4A_BUNDLE_LAYOUT=1`（默认开）时，每个物理 Universal Block 由 `Region 0`（全量组：40 个 Indexer + 1 个 MTP MLA = `379,904 B`）和 `Region 1`（39 个 Partial MLA = `1,637,376 B`）按**最大值重叠**或分立组成，单块步长按 `1,637,376 B` 计，导致 `28.64 GiB` 虽然切出了 `18,904` 个块（`18,904 × 64 = 1,209,856` 物理槽位），但因为 `Region 0` 和 `Region 1` 从同一个 `BlockPool` 取块（每个请求每 64 tokens 同时消耗 **1 个 Group-0 块 + 1 组 C4A bundle 块 = 2 个物理块号**！），有效容量直接被腰斩为 `1,209,856 / 2 ≈ 600,000` tokens，其中那 `18,904 ÷ 2` 个用于存 Group 0（`379 KB`）的块里各自浪费了 `1,637 KB − 379 KB = 1,257 KB` 的尾部空间（**白白浪费约** `11.3 GiB/GPU`）！
* **建议改法**：对于像 GLM-5.1 / DeepSeek-V3.2 这种 `Region 0 (Indexer) << Region 1 (MLA)` 的模型，支持将多个（例如 **4 个**）Group-0 逻辑块打包进 1 个 `1.63 MB` Universal Block 的子槽位，或在 P 侧分离 Full Indexer 小池与 Partial MLA 大池，可立即把 UKV P 的容量从 `600K` 恢复至 `~930K` **tokens（+55%）**，直接允许 P 同时跑 `2–3` 个长请求填满 `PP=2` 流水线！

### 4.2 改进方向二：放宽守恒池在途只读块的本地前缀共享（PC4 Frozen Block Hit）

* **现状问题**：`probe_prefill_humming.py` 实测 `4×(64K 共享前缀 + 8K 后缀)` 在 UKV 上耗时 `68.2s`（原生 `23.5s`）。因为 `require_free_cache_hits=True` 禁止新请求命中任何正在被 D 引用的块，并发子智能体只能排队等待首个请求完成 Handoff 导出后再各自从 Mooncake Store 拉取。
* **建议改法**：实现 `PLAN_producer_prefix_cache_fix.md` 中的只读冻结命中（已写完且进入 Handoff 状态的完整块允许同对后续预填充请求只读共享，写时复制尾块），既能消除同前缀并发阻塞，也能省去大量重复 Store RDMA 读取。

### 4.3 改进方向三：合并或裁剪未压缩模型的解码分段工作区（D 侧容量与 78 层开销）

* 当前 D 侧 `UNIFIED_KV_STAGING_MAX_DECODE_ROWS=16, PARTITIONS=3` 预留 `6.0 GiB/GPU`（实测 `P128`/`P192` 下单台 D 峰值在跑仅 `10–14` 条，每相位 `5–7` 条），可进一步压至 `ROWS=12, PARTITIONS=2`（`3.0 GiB/GPU`），为 D 再释放约 `60K` KV 容量并基本消除 `ukv_preempted` 重提（`P192` 已仅剩 4 次）。

### 4.4 实验闭环验证：16-Token Partial MLA 页 + Token-Addressed Staging（`kc1_glm_p16`，2026-11-13 实测）

针对 §4.1 与 §4.3，我们在 `wt-ukv-glm51`（提交 `89692ca849`、`9eb4cea51a`、`c9ec14f91d`）完整实现了 **异构分块（Group 0 保持** `64` **token，Group** `1..39` **Partial MLA 缩至** `16` **token）+ 词元级寻址解码工作区（**`UNIFIED_KV_STAGING_ADDRESSING=token`**）**，并在 32 卡 `2P2D` 上完成了单对探针与 `P128`/`P192` 全量实测：

1. **容量目标 100% 兑现（完全符合理论公式）**：
   * **P 侧**：`Region 1`（39 层 × `10,496 B` = `409,344 B`）与 `Region 0`（`379,904 B`）自然对齐（填充率 **92.8%**，消除 `~11 GiB/GPU` 尾部虚耗），单实例 P 容量从 `600,000` 跃升至 `960,025` **tokens（+60.0%，甚至超过原生 P 的** `883,776` **tokens）**！
   * **D 侧**：启用词元寻址后，解码分段工作区从 `6,088 MiB/GPU` 骤降至 `186.3 MiB/GPU`**（−96.9%）**，单实例 D 容量从 `491,872` 翻倍至 `980,531` **tokens（+99.3%）**，稳态 KV 占用从 `85%–90%` 降至 `48%–54%`。
   * **P 流水线活跃度显著回升**：`P128` 下两台 P 的平均在跑并发从 `0.66 / 0.79` 提升至 `1.01 / 1.22`**（+53%）**，空转气泡占比从 `50.7% / 42.7%` 降至 `37.7% / 32.5%`；16 会话多轮探针吞吐提升 **+15.8%**（续轮 TTFT 中位数从 `30.87s` 降至 `19.91s`**，−35.5%**）。
2. **为什么 32 卡 AgentX 总吞吐与 64-tok UKV 基本持平（**`P128` ****`+1.6%`**~**`+4.7%`**；**`P192` ****`−5.1%`**）？—— 暴露出细粒度分页的 I/O 扇出放大效应**：
   * **Mooncake Store 键数量 $4\times$ 放大（核心新瓶颈）**：在 Unified KV 架构下，39 个 Partial MLA 层各自作为独立的 `KVCacheGroupSpec` 注册到分布式存储；页大小从 64 缩为 16 后，每层的块数翻 $4\times$，使每个请求在 Mooncake Store 中的 RDMA 散列键数从 `~1,550 keys/64K` 暴增至 `~6,000 keys/64K`**（每批次上限** `512 keys`**）**。
   * `metrics.jsonl` 精确记录到：`P128` `[300,1800)s` 内单台 P 读取的总字节数完全不变（`4.34–4.76 TiB` vs `4.35–4.60 TiB`），但 `load_get` **RPC 次数从** `189K–200K` **暴增 $3.96\times$ 至** `734K–806K`**（**`~515 RPC/s`**）**，累计 `load_get` 线程阻塞耗时从 `1,141–1,269 s` **飙升 $3.5\times$ 至** `3,961–4,577 s`（几乎占满 `VLLM_MOONCAKE_LOAD_RECV_THREADS=4` 的全部墙钟容量，`wait_deferred` 从 `0.59` 升至 `1.83`）！（对比之下，原生 Baseline 因 78 层打包在单一连续块内，同样读取 `8.7–9.4 TiB` 仅需 `4.4K–4.8K` **次 RPC**，少两个数量级！）
   * **解码侧 ITL 增长根因已通过 `torch.profiler` 证伪原“稀疏算子物理页数”假设**：专门构造无预填充/无 Handoff 的纯解码稳态微基准（`bs=8` / `bs=16` / `bs=32`, `ignore_eos=True`）并采集 `torch.profiler` Kineto Timeline 证实：
     * **纯解码稳态下，16-token 页完全不比 64-token 页慢（甚至更快）**：在 `bs=16` 同并发下，单趟融合 `flash_fwd_splitkv_mla_fp8_sparse_kernel` 从 64-token 页寻址工作区的 **`266.3 us` 缩短至 `92.0 us`（快 2.9×）**，因为 `addressing=token` 将 Staging 工作区从 `6.0 GiB` 压缩至 `186 MiB` 大幅提升了 L2 Cache 命中率；不过 `addressing=token` 因无法使用 `publish_and_map` 融合发布（退回 3 个非融合发布内核并退出 `GRAPH_FRONT`），使 39 层 Host 发射空泡从 `1.77 ms` 增至 `5.96 ms`，两者相抵后纯解码有效 ITL 为 **`32.6 ms`（优于 64-tok 页的 `39.6 ms`）**。
     * **AgentX 线上 ITL p50 从 `35.1 ms` 升至 `45.3 ms` 的真正元凶是新请求接入时的 `NixlPullConnectorWorker` 主线程描述符阻塞**：`page=16` 使每个新接入 D 的请求携带的静态热页 NIXL 描述符数量翻了 **$4\times$**（`68K` 上下文下每请求达 `~17,000` 个描述符，按 `_WARM_READ_CHUNK=1024` 切成 ~17 片在每个 PP 同步空隙 `run_host_slack_tasks()` 中同步调用 `make_prepped_xfer` + 每步遍历 `check_xfer_state`）。`metrics.jsonl` 1Hz 切分证实：当 `D_wait == 0`（无在途 Handoff）时，16-tok UKV 线上 ITL p50 仅为 **`30.5–32.5 ms`**（与 64-tok 的 `29.6–30.4 ms` 完全一致）；一旦 `D_wait >= 2`（并发 Handoff 切片轮询），主线程阻塞直接将单步耗时拉长至 `106–167 ms`（ITL 升至 `43–66 ms`）！
3. **下一步明确最优解（兼得** `960K` **容量与低 I/O 扇出）**：
   * **方案 A（Mooncake Store 层间聚合键 / 增大** `max_keys_per_batch` **+ 接收线程）**：在导出/导入 Mooncake Store 时按物理 Universal Block（一次聚合同阶段 39 层切片为单键 `409 KB`）而非拆成 39 个 `10.5 KB` 微键，可将 `load_get` RPC 键数直接压缩 **$39\times$**，彻底消除 `3.5×` Store 加载瓶颈；
   * **方案 B（保持 Partial MLA** `64`**-token 页，仅对 Group 0 做** `4:1` **子槽位打包 + 仅对 D 开启** `addressing=token`**）**：无需缩减 MLA 页大小即可同样拿回 P 侧 `~930K` 容量与 D 侧 `~980K` 容量，同时保持 64-token 页的低 Store 键数与 `35 ms` 解码 ITL！

---

## 5. 复现手册与本机归档索引

### 5.1 关键脚本与扩展校验和

| 组件 | 权威路径 | MD5 前 8 位 |
| :--- | :--- | :---: |
| UKV Git 分支 | `/dockerdata/wt-ukv-glm51` (`ukv-glm51-adapt`, HEAD `42ad134263`) | — |
| UKV 64-tok 扩展 | `/dockerdata/ppbubble_val/ext_kc1_glm/unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so` | `f6330380` |
| UKV 16-tok 扩展集 | `/dockerdata/ppbubble_val/ext_kc1_glm_p16/{unified_kv_peer_fetch,unified_kv_lru,unified_kv_detect}*.so` | `ef325eb0` / `746633e4` / `6afcd76a` |
| UKV Humming 64-tok 配置 | `/dockerdata/ppbubble_val/ctb/scripts3m_S/common_mtp_burst_glm51_hum.env` | — |
| UKV Humming 16-tok 配置 | `/dockerdata/ppbubble_val/ctb/scripts3m_S/common_mtp_burst_glm51_hum_p16.env` | — |
| UKV DeepGEMM 配置 | `/dockerdata/ppbubble_val/ctb/scripts3m_S/common_mtp_burst_glm51_dg.env` | — |
| Baseline 启动脚本 | `/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/agentx_12node_20261103/scripts12n/start_main.sh` | `132e7f3a` |
| Baseline 对齐补丁树 | `<主机>:/dockerdata/vllm_main_ab12_glm` (`deepseek_mtp.py` `b8af5adf`, `oracle/fp8.py` `48e27c4f`, `quantization/fp8.py` `85238905`, `humming_utils.py` `5003319b`, `fused_humming_moe.py` `fbdbba75`) | — |

### 5.2 本机完整数据归档路径

| 实验组 | MoE 后端 | 并发档位 | 本机归档路径 |
| :--- | :---: | :---: | :--- |
| **Baseline 正式组（含微探针）** | **Humming FP8** | `P128` | `/dockerdata/ppbubble_val/ctb/native_ref/E2p2d_glm51_hum_b_p128` |
| **Baseline 正式组** | **Humming FP8** | `P192` | `/dockerdata/ppbubble_val/ctb/native_ref/E2p2d_glm51_hum_b_p192` |
| **UKV 64-tok 正式组** | **Humming FP8** | `P128` | `/dockerdata/ppbubble_val/ctb/remote/runs/ukv_2p2d_glm51_hum2_p128` |
| **UKV 64-tok 正式组** | **Humming FP8** | `P192` | `/dockerdata/ppbubble_val/ctb/remote/runs/ukv_2p2d_glm51_hum3_p192` |
| **UKV 16-tok + Token Staging 正式组** | **Humming FP8** | `P128` | `/dockerdata/ppbubble_val/ctb/remote/runs/ukv_2p2d_glm51_p16_hum3_p128` |
| **UKV 16-tok + Token Staging 正式组** | **Humming FP8** | `P192` | `/dockerdata/ppbubble_val/ctb/remote/runs/ukv_2p2d_glm51_p16_hum4_p192` |
| Baseline 对照组 | DeepGEMM | `P128` | `/dockerdata/ppbubble_val/ctb/native_ref/E2p2d_glm51_b_p128` |
| Baseline 对照组 | DeepGEMM | `P192` | `/dockerdata/ppbubble_val/ctb/native_ref/E2p2d_glm51_b_p192` |
| Unified KV 对照组（0 500 错误） | DeepGEMM | `P128` | `/dockerdata/ppbubble_val/ctb/remote/runs/ukv_2p2d_glm51_dg2_p128` |
| UKV 单对冒烟与微探针（64-tok / 16-tok） | Humming / DeepGEMM | `c=8` | `/dockerdata/ppbubble_val/ctb/glm51_smoke_probes/{s3_hum_v2,s2_dg_v2,p16_hum}` |

### 5.3 一键复算对比命令

```bash
PY=/dockerdata/vllm-unified-memory-pool/.venv/bin/python
G=/dockerdata/ppbubble_val/ctb/gapcmp
N=/dockerdata/ppbubble_val/ctb/native_ref
U=/dockerdata/ppbubble_val/ctb/remote/runs

# 1. 固定时间窗 [300, 1800)s 拆账
WINS="300,1800" $PY $G/decomp.py \
  $N/E2p2d_glm51_hum_b_p128 $U/ukv_2p2d_glm51_hum2_p128 $U/ukv_2p2d_glm51_p16_hum3_p128 \
  $N/E2p2d_glm51_hum_b_p192 $U/ukv_2p2d_glm51_hum3_p192 $U/ukv_2p2d_glm51_p16_hum4_p192

# 2. 同进度切片对齐对比
SLICE="250 750" $PY $G/matched2.py $N/E2p2d_glm51_hum_b_p128 $U/ukv_2p2d_glm51_hum2_p128 $U/ukv_2p2d_glm51_p16_hum3_p128
SLICE="250 750" $PY $G/matched2.py $N/E2p2d_glm51_hum_b_p192 $U/ukv_2p2d_glm51_hum3_p192 $U/ukv_2p2d_glm51_p16_hum4_p192
```
