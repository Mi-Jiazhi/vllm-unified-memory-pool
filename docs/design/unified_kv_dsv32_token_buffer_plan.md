# Unified KV: DeepSeek V3.2 Token Buffer 移植计划

> 目标：把上游已为 DeepSeek V4 实现的 token buffer（decode 侧 token 粒度缺页缓存）接到 DeepSeek V3.2 的拆分解码路径上。
> 状态：第 0~4 阶段已实施并验证（见第 7 节）；第 0 阶段量化结果低于继续门槛，第 5 阶段未做。

---

## 1. 原理

**token buffer 做什么：** 给每个请求、每个部分驻留层留 S 个按 token 寻址的槽位，缓存最近缺失过的单个 token。

- 检测缺页时，一个被选中的 token 如果既不在常驻页里、又命中 buffer，就当作本地 token 处理。
- 只有当某页存在"不常驻、也不在 buffer 里"的被选中 token 时，才拉这一页。
- 远端那一遍注意力算完后，把本步仍然缺失的 token 从 staging 拷进 buffer（按 LRU 或 LRFU 选择被替换的槽位）。

**为什么能做成只读缓存、并且注意力内核不用改：**

1. **只读缓存。** prompt 的 KV 在 prefill 之后不再改变，所以 buffer 条目可以直接覆盖，不需要写回，也不参与守恒池的所有权协议。
2. **注意力内核不用改。** buffer 槽位放在 KV 池里，由调度器给每个请求额外分配 `S / 页大小` 个块。bundle 分配器保证所有部分驻留层拿到的是同一批物理块（各层在块内按自己的偏移存放），所以槽位 j 等价于块 `blocks[j // page]` 里的第 `j % page` 个 token。本地注意力本来就按"块号 × 页大小 + 偏移"的全局槽号读取，buffer 命中的 token 直接用这个槽号读即可。
3. **检测和回填必须一致。** 同一层同一步里，两者要采用相同的批大小门控和相同的批内行号到 buffer id 的映射，否则会重复缓存或读错槽位。

**V3.2 上的收益条件：** 一页能省掉不拉，前提是这页上所有"不常驻"的被选中 token 都已在 buffer 里。V3.2 一页 64 个条目，DSV4 一页 16 个；页越大，越难做到整页都被覆盖。收益取决于两点：

- 被拉取的页里，每页有多少个被选中 token。
- 相邻步之间被选中 token 的重合度。

这是第 0 阶段先量化的理由。

---

## 2. 现状对照

| 组成部分 | DSV4 的实现 | V3.2 现状 | 需要的工作 |
|---|---|---|---|
| 配置校验 | `_validate_token_buffer`：要求页大小 16/32、bundle 布局开启 | 页为 64，启动时被拒（`config.py:556`） | 改成结构性校验（第 1 阶段） |
| 调度器分配 buffer 块 | `PartialResidencyManager.tokbuf_blocks_per_request`，依赖 bundle 分配器 | V3.2 consumer 默认开启 bundle，部分驻留层都在 bundle 里 | 无（配置放行后即生效） |
| 运行时生命周期 | `gpu_model_runner`：分配/释放 buffer id、`sync_rows` | 与模型无关 | 无 |
| 层序号注册 | `register_token_buffer_layer` 在 DSV4 模型构造时调用 | V3.2 解码器在首次 decode 时才懒构造；buffer 目录在第一层检测时按当时已注册的层数分配，后面的层会越界 | 改为在 staging 注册时登记（第 3 阶段） |
| 带 buffer 查找的检测 | `ext.detect_compact_global_tokbuf` | V3.2 调用 `detect_compact_global`，参数顺序相同 | 直接替换并补齐目录参数 |
| 检测内核 | 只处理索引，与字节布局无关；行宽上限 128 × 16 = 2048 | V3.2 行宽正好 2048 | 无 |
| 回填 | `ext.tokbuf_fill`，支持 inline / stream / merged | 完全没有 | 先接 inline（第 3 阶段） |
| 回填内核的字节布局 | 写死 DSV4 页内结构：前半每 token 576 B 值行，后半每 token 8 B scale 行；`check_paged_cache` 要求 `[blocks, page, 584]` | V3.2 每 token 连续 656 B（512 B fp8 NoPE、16 B fp32 scale、128 B bf16 RoPE） | 泛化（第 2 阶段） |
| 参考实现与测试 | `reference_fill`、`test_token_buffer_kernels.py` 只覆盖 DSV4 布局 | 无 | 补 V3.2 布局用例 |
| 缺页录制工具 | `miss_record.py` 只接在 DSV4 上 | 无 | 第 0 阶段可选接入 |

---

## 3. 分阶段计划

### 第 0 阶段：量化收益上限（约 0.5 天，先做，用来决定是否继续）

- **要量什么：** 在现有 V3.2 配置（REAP、算子优化、bs=4/8/16/24）下，每层每步统计：
  - 被拉取页里"被选中 token 数"的分布；
  - 第 t+1 步的远端 token 里，有多少在第 t 步也是远端 token（时间重用率）。
- **怎么量：** 二选一。
  - 把 `miss_record.py` 的 `observe` 接进 `sparse_mla_split.py`（加一个适配层把 V3.2 metadata 转成它要的字段），再用 `pd_dsv4_run/simulate_token_lru.py` 离线回放，算出 S = 256/512/1024 时的命中率和少拉的页比例。
  - 在解码器里加一个仅调试用的统计开关，直接在 GPU 上算直方图。
- **继续的门槛：** 合理的 S 下，模拟出的"拉取页数"降幅明显（建议 30% 以上）再继续；否则价值有限，停在这里。

### 第 1 阶段：配置与结构校验（约 0.5 天）

- 改 `vllm/v1/unified_kv/config.py` 的 `_validate_token_buffer`：去掉"页大小为 64 就拒绝"，保留"S 必须是页大小的整数倍"和"S ≤ 1024"。
- 在 `vllm/v1/core/kv_cache_utils.py` 加结构性检查，与 `check_conserve_pool_groups` 并列，在 `get_kv_cache_configs` 里调用：
  - 每个部分驻留层独占一个 KV cache group（DSV4 在默认页大小下多层共用 group，照旧被拒）；
  - 部分驻留层的实际每页 token 数等于 `csa_storage_page_size`（`TokenBuffer` 的页大小和每请求 buffer 块数都取自这个配置；V3.2 两者都是 64）。
- 测试：补 V3.2 的接受用例和 DSV4 默认页大小的拒绝用例。

### 第 2 阶段：泛化回填内核（约 1 天，需要重编 `unified_kv_detect`）

- `csrc/unified_kv_detect/unified_kv_detect.cu`：
  - `FillArgs` 增加 `value_bytes`、`scale_bytes`。`scale_bytes > 0` 表示 DSV4 的"值行区 + scale 行区"拆分布局；`scale_bytes = 0` 表示每 token 一整行连续存放。
  - 回填拷贝循环改用这两个参数：值段按 `value_bytes / 16` 个 16 字节向量拷贝（656、576 都能被 16 整除）；scale 段只在拆分布局下拷贝。
  - `check_paged_cache` 改为校验 `[blocks, page, value_bytes + scale_bytes]`，行跨度等于行宽，保留 16 字节对齐检查。
  - pybind 里两个参数默认 576 和 8，DSV4 现有调用处不用改，行为逐位不变。
- `vllm/v1/unified_kv/token_buffer.py`：
  - `TokenBuffer` / `TokenBufferTables` 增加行布局字段，由运行时按层 spec 传入：DSV4 为 (576, 8)，V3.2 为 (656, 0)。
  - `reference_fill` 的分段逻辑改为按布局参数生成。
- 测试 `tests/v1/unified_kv/test_token_buffer_kernels.py`：增加 V3.2 参数化用例（每页 64 token、行宽 2048、每 token 连续 656 B、S = 64…1024），检测和回填都要求 CUDA 结果与参考实现逐元素一致；DSV4 原有用例必须原样通过。

### 第 3 阶段：V3.2 解码器接入（约 1 天）

1. **层序号注册：** 在 `register_csa_staging_providers`（`staging_registry.py`）里，开启 token buffer 时对每个部分驻留层调用 `register_token_buffer_layer`。`setdefault` 幂等，DSV4 已在模型构造时注册过，不会改变其顺序。staging 注册发生在 KV cache 初始化阶段，早于第一次 decode，buffer 目录会按完整的 61 层分配。
2. **metadata：** `SparseMLAUnifiedKVMetadata`（`sparse_mla_split.py`）增加 GPU 上的 `seq_lens`（取自 `cm.seq_lens[:num_decodes]`），作为 LRU/LRFU 的时钟，对应 DSV4 里用的 `swa_metadata.seq_lens`。
3. **检测：** `detect_split_misses` 增加 buffer 分支。当 `get_token_buffer()` 存在且 `active(num_decodes)` 成立时，改调 `detect_compact_global_tokbuf`，传入目录表、`seq_lens`、层序号、策略和衰减参数；inline 模式下候选缓冲传 `None`。命中的 token 以 buffer 槽号出现在本地索引里，本地注意力那一遍不用改。
4. **回填（先只做 inline）：** 在 `SparseMLAUnifiedKVDecoder.forward` 里，等远端那一遍（含合并的 segment graph）结束之后、记录 `consumed_event` 或 `signal_consumed` 之前，在当前流上调 `ext.tokbuf_fill(...)`，参数为 `topk_indices`、`miss.is_remote`、`prepared.remote_indices`、`prepared.remote_lens`、块表、`token_to_req`、`is_valid`、持久化 KV cache、`prepared.staging_cache`、页大小、目录表和行布局。回填会读 staging，必须排在释放 staging 分区之前。
5. **故障路径：** 在 `_abandon` 里补 `get_token_buffer().drain_fill()`。inline 模式下是空操作，为第 5 阶段的 stream/merged 模式预留。
6. **与现有功能的交互（只需验证，不需要改代码）：**
   - buffer 块不在块表里，换页规划器看不到它们，守恒写回和 hot 换页都不受影响。
   - 某页后来被准入为常驻页时，对应 buffer 条目会在下一次回填时失效；在那之前检测优先读常驻页，两边存的是同一份数据，结果仍然正确。
   - decode 只会往末尾那个 prompt 页写入新 token，这一页永远常驻，不会进 buffer。

### 第 4 阶段：验证（约 1 天）

- **单元与内核：** 跑第 1、2 阶段新增用例，加整套 Unified KV 测试，与 rebase 后的 204 个失败做集合对比，不得出现新增失败。
- **端到端：** 在 REAP 上跑 bs=1/2/4 的逐 token 回归，复用 `/dockerdata/perf_sweep/regress/fixtures_reap`。覆盖三种组合：只开 token buffer、加守恒、加守恒和 hot 换页。
  - 判定标准：首个 EOS 之前，除已知平局位置（样本 `66f41348` 第 6 个 token）外全部一致。
  - 同时读取 `TokenBuffer.snapshot_stats()`：`fill_mismatch` 必须为 0，`hits` 必须大于 0。
- **几何与拷贝：** 拉取路径没有改动，`pd_dsv32_run/check_peer_fetch_v32_geometry.py` 回归跑一次即可。

### 第 5 阶段：性能与调参（约 1 天）

- **扫描：** S ∈ {256, 512, 1024}、策略 LRU/LRFU、`UNIFIED_KV_TOKEN_BUFFER_MIN_BATCH`，与当前 copy mode 6 基线对比。
- **指标：** ITL、每步拉取页数和 staging 字节数、命中率、KV 占用。
- **可选：** 接入 stream 或 merged 回填模式，把回填挪出关键路径。merged 模式要求每层保存候选 token（top-k 缓冲会被下一层覆盖），接法参照 DSV4 的 `_fill_token_buffer`。

---

## 4. 资源估算

| 项目 | S = 256 | S = 1024 | 说明 |
|---|---|---|---|
| 每请求额外的 buffer 块 | 4 块，约 10 MB | 16 块，约 41 MB | 每个 bundle 块覆盖 61 层，约 2.56 MB；12K 上下文的常驻约 75 块，约 192 MB |
| 每 rank 的 GPU 目录表 | 约 48 MB | 约 192 MB | 最大请求数 256 × 61 层 × S × 12 B（tag、last、score） |
| 回填内核共享内存 | 约 18 KB | 约 38 KB | 在默认 48 KB 上限之内 |

buffer 块从 decode 侧 KV 池里扣，会占掉一部分可常驻容量。S 要在命中率和常驻容量之间权衡，第 5 阶段的扫描用来找平衡点。

---

## 5. 风险与待确认

1. **插入优先级：** 候选 token 多于可替换槽位时，回填按 top-k 列顺序插入。V3.2 indexer 输出是否按分数排序，决定先进 buffer 的是不是最重要的 token，需要确认，必要时调整插入顺序。
2. **投机解码：** 运行时在开启投机解码时直接拒绝 token buffer（检测和回填都假设每请求一行 decode）。V3.2 若开 MTP 则用不了。
3. **检测行宽：** 已卡在 2048 上限。将来 top-k 再加大，需要提高 `kMaxColsPerThread`。
4. **DSV4 回归：** 内核泛化后 DSV4 必须逐位不变，靠"pybind 参数默认值等于 DSV4 布局"和原有内核测试保证。
5. **与 copy mode 6 改动并行：** 两者改的是不同扩展（拉取引擎与检测内核），互不依赖；性能对比基线统一用 mode 6。

---

## 6. 工作量与改动范围

总计约 4~5 个工作日：第 0 阶段 0.5 天、第 1 阶段 0.5 天、第 2 阶段 1 天、第 3 阶段 1 天、第 4 阶段 1 天、第 5 阶段 1 天。

涉及文件：

- `vllm/v1/unified_kv/config.py`
- `vllm/v1/core/kv_cache_utils.py`
- `vllm/v1/unified_kv/token_buffer.py`
- `vllm/v1/unified_kv/staging_registry.py`
- `vllm/v1/unified_kv/sparse_mla_split.py`
- `csrc/unified_kv_detect/unified_kv_detect.cu`
- 对应测试

prefill 侧和拉取引擎不需要改动。

---

## 7. 实施记录

与计划的出入：

- 结构检查 `check_token_buffer_groups` 另外要求部分驻留层的行布局能被回填内核拷贝（`token_buffer_row_layout`），MiniMax M3 等布局在启动时被拒。
- 层序号只为 token 级稀疏 MLA 主缓存（`is_token_sparse_mla_spec`）登记，放在 staging provider 注册完成之后；DSV4 的 staging 层含 C4 indexer 缓存，不能整体登记。
- CUDA graph 显存 profiling 用的最小 KV cache 不注册 staging，`TokenBuffer.sync_rows` 在尚无层登记时跳过。
- V3.2 只做 inline 回填，`UNIFIED_KV_TOKEN_BUFFER_FILL` 设为其他值时告警一次。
- 第 0 阶段选了解码器内的调试开关：`UNIFIED_KV_SPLIT_STATS_EVERY=N` 在第 0 层每 N 步输出拉取页数、每页被选 token 数直方图、远端 token 跨步重用率和全层 buffer 计数。

验证：

- 内核：V3.2 布局的检测/回填与参考实现逐元素一致（S = 64…1024，含快速选槽与排序两条路径、合并启动）；DSV4 输出与改动前的扩展逐字节一致（264 个数组）。
- 整套 Unified KV 测试：改动前后失败集合相同（均为 204 个），无新增失败。
- REAP 端到端 bs=1/2/4（只开 buffer、S=1024、加守恒、加守恒和 hot）：首个 EOS 前唯一不一致是已知平局位置（`66f41348` 第 6 个 token），关 buffer 的对照组同样出现；`fill_mismatch` 均为 0。

第 0 阶段量化（第 0 层、TP0，整轮回归累计）：

| 配置 | 拉取页数 | 相对关 buffer | 全层 token 命中率 |
|---|---|---|---|
| 关 buffer | 52820 | — | — |
| S = 256 | 52449 | −0.7% | 28% |
| S = 1024 | 48272 | −8.6% | 81% |
| S = 256 + 守恒 + hot | 51942 | −1.7% | 35% |

关 buffer 时每个被拉取页平均带 11.3 个被选 token，只有约 1% 的页带 2 个以下；相邻步远端 token 重合约 60%。token 命中很多，但一页要所有不常驻的被选 token 都在 buffer 里才能免拉，64 token 的页很难满足，降幅远低于 30% 的门槛，第 5 阶段不再进行。

长输入补充（REAP，8 条 LongBench-v2 请求，上下文 34.7K–78.2K，bs=8，缺页录制器 15 步 × 61 层）：关 buffer 时被拉取页平均只带 2.8 个被选 token（52% 只有 1 个），相邻步 miss token 重合 49%，降幅超过门槛：

| 配置 | 每层每步拉取页数 | 等待（ms/步） | ITL（ms） | 窗口命中率 |
|---|---|---|---|---|
| 关 buffer | 826 | 10.1 | 50.4 | — |
| S = 256 | 520（−37%） | 4.9 | 47.2 | 35% |
| S = 1024 | 315（−62%） | 2.1 | 45.1 | 68% |

两组 `fill_mismatch` 均为 0。是否默认开启宜按上下文长度区分。
