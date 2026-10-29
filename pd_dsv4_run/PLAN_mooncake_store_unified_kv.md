# PLAN：Conserve pool 下接入 MooncakeStoreConnector（prompt 与生成内容的外部前缀缓存）

2026-10-19 起草，同日按用户决定更新（§7）。前置工作：`pd_dsv4_run/PLAN_producer_prefix_cache_fix.md`（PC1 精确作废 + restore，已完成，未提交）。本文自包含，供新 session 接手执行。

**目标**：P/D 分离 + unified KV（conserve pool）下，把一个请求结束后的完整前缀（prompt，以及可复用的生成内容）写进 Mooncake store，使后续请求（包括其他 P 实例，含 TP 规模不同的实例，§3.9）从 store 命中，减少 prefill 计算。

**非目标**：

- 不 cherry-pick 上游的 `save_decode_cache`（bf2866f、dc9ae4b）。两个补丁对本仓库 `git apply --check` 全部失败，上游在 dc9ae4b 之后又有 162 个提交改过 store 目录和单测，并依赖本仓库没有的核心接口（`partial_tail_offloads`、`bind_gpu_block_pool`、`KVConnectorWorkerMetadata` 聚合等）。而且它的语义是 D 端实时按块保存，正是本计划要避免的。
- 不做 PC4（解码期间的并发共享命中）、PC5（CPU offload）。
- 不改 D 端：D 不接 Mooncake。

---

## 1. 原理

### 1.1 为什么现有的"边算边存"在 conserve pool 下不安全

外部 store 要求写入的字节在写入窗口内与内容哈希一致。conserve pool 下 P+D 只保留一份 KV：D 解码时按 LRU 换页，把换出页写进 P 上即将换入页原来的槽位。所以 P 上一个槽位在请求生命周期内并不稳定。producer 在 prefill 期间异步保存，只要保存落后于 D 的首次写回，就会存下"哈希正确、字节已被覆盖"的页。store 没有作废通道，这类错误会被其他实例命中，是**错误命中**，不只是少命中。

### 1.2 稳定导出点

请求在 D 上结束、restore 提交之后，到 P 释放之前，有一个天然的稳定点：

- D 已结束，不再有写回。
- restore 已把被挤走的 prompt 页搬回 home，并补登记 key。
- 原请求在 P 上的块仍被持有。

在这个点上整体导出，就不需要对 store 做任何作废。restore 失败（超时、拒绝、fail-closed）就不导出，安全语义直接继承。

### 1.3 prompt 页的三种状态（与 restore 的关系）

| 类别 | handoff 后的位置 | 解码期间 | restore | 导出时的状态 |
|---|---|---|---|---|
| 留在 P、未被换动 | P 的 home | 不变 | 不动 | 在 home，被请求持有 |
| 留在 P、被 D 换入 | 原始字节只在 D；P 的 home 槽位被 victim 覆盖 | — | D 写回 home，或 P 本地搬移 | 在 home，被请求持有 |
| handoff 时划给 D（代码里的 `warm`） | D；P 在 warm release 时释放这些页的块 | P 上的已释放块不会被写回改写 | 不处理（home 为 0） | **字节和 key 仍在已释放的块里，但没有被持有** |

最后一行在正确性上是安全的：块被重新分配前，`get_new_blocks` → `_maybe_evict_cached_block` 会删掉它的全部 key（包括 bundle 兄弟 key），不会出现"key 在、字节已变"的中间态。但导出期间块可能被重新分配，所以导出前**必须先重新持有**这些块，或者补写（§3.3）。

### 1.4 生成内容能否被复用（已验证，2026-10-19）

生成内容的 KV 能被复用，前提是下一轮 prompt 逐 token 包含"上一轮 prompt + 生成"。用 DSV4 tokenizer 和 C0a 的 8 条真实生成做了重分词实验，脚本在 `/tmp/decode_reuse/check.py`（只用 CPU）：

- **聊天模式**（`thinking=False`，服务默认）：8/8 条从头一致到 EOS（2,542 个生成 token 全部复现），按 256 块对齐后每条多命中 0–512 token。
- **思考模式，`drop_thinking=True`（默认）**：下一轮把历史里的 `<think>…</think>` 删掉，并把第一轮 prompt 末尾的 `<think>` 改成 `</think>`。可复用的生成为 0。
- **思考模式，`drop_thinking=False`**：全部可复用。`encode_messages` 在任一消息带 `tools` 时强制 `effective_drop_thinking=False`，所以 agent / 工具调用负载会落在这一类。

结论：生成内容的保存只对聊天模式和带工具的负载有收益，要按请求决定（§3.7）。

---

## 2. 代码现状

### 2.1 MooncakeStoreConnector（`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/`）

它做三件事：查询、加载、保存。放置、副本、淘汰由 Mooncake master 负责，connector 只带 `store_replicate_config`。

- **查询**：`MooncakeStoreScheduler.get_num_new_matched_tokens` 通过 `LookupKeyClient` 用 `request.block_hashes` 查命中长度；worker 侧 `coordinator.py` 用 `(group_id, hash)` 存在集合模拟 BlockPool，跑 hybrid 的 `find_longest_cache_hit`。
- **加载**：`update_state_after_alloc` 记录外部命中分配到的本地块号；worker 的接收线程按 `db.prepare_value(start, end, block_ids[g])` 算地址，批量读入。`load_mask` 跳过各 group 不需要的块（例如 SWA 窗口外）。
- **保存**：
  - `build_connector_meta` 每步为 producer 生成 `ReqMeta`（`kv_role == "kv_consumer"` 时 `force_skip_save`）。
  - worker 发送线程 `_handle_request` → `batch_put_from_multi_buffers`，`store_mask` 只存各 group 需要的块。
  - `request_finished`：consumer 直接返回 `(False, None)`；producer 在已有保存时返回 `delay_free=True`，由 worker 的 `get_finished` 上报 `finished_sending` 后释放。
- **地址注册**：`register_kv_caches` 按 `untyped_storage().data_ptr()` 去重，每个 storage 注册一次；`page_size_bytes = region_len // num_blocks`，再按 stride 推断是"块在最外层"还是"K/V 在最外层"。
- **限制**：`_validate_kv_cache_config` 拒绝 CrossAttention、非 align 的 Mamba、hybrid 下 PCP/DCP > 1。
- **与上游的差距**：本仓库没有上游 `#55027`（按 `prefix_cacheable` 排除不可缓存的 group）、DSV4 相关的 coordinator 修改、finish 时保存（`#54643`、`#52832`）。
- **环境**：`.venv` 里没有 `mooncake` Python 包，只有 `/usr/local/bin/mooncake_master`。

### 2.2 MultiConnector

- `_aggregate_request_finished`：任一子 connector 要求延迟释放，整体就延迟；多个都要求时，用 `_extra_async_saves` 计数，`get_finished` 等所有子 connector 都报完才放行。
- 只允许一个子 connector 返回 `kv_transfer_params`。P 上 Nixl 返回 handoff 参数，Mooncake 返回 `None`，不冲突。

### 2.3 unified KV 一侧可复用的机制

- **restore**（`nixl/archive_scheduler.py`、`nixl/archive_worker.py`）：提交点在 `_restore_keys` → `kv_cache_manager.restore_block_keys`。P 侧按引擎行表规划（`_restore_plan`），D 不需要镜像。
- **archive**（生成 token 归档，`kind="archive"`，默认关闭 `UNIFIED_KV_ARCHIVE_ENABLED=0`）：
  - D 侧 `_start_archive` 要求 `PYTHONHASHSEED` 固定（`archive_hash_fingerprint`），且边界超过 prompt 至少一个对齐块。
  - P 侧 `_allocate` 为合成请求分配**全新**的块（`allocate_slots(..., num_external_computed_tokens=plan.num_tokens, delay_cache_blocks=True)`），整份 prompt + 生成都重新拷一遍。
  - D 侧用 `ArchiveSourceMirror.snapshot()` 定位 producer 页。开启 archive 就会注册镜像（`_archive_tracks_sources = archive_enabled`），这正是 T2 查出的 TPOT +25–30% 的根因。
- **事件转发模式**：PC1 的 `take_unified_kv_swapped_blocks`（connector → `base.py` / `multi_connector.py` → `scheduler._apply_unified_kv_swapped_block_evictions`）是"connector 产生事件，engine 调度器拉取再分发"的现成模式，新事件照此实现。
- **BlockPool**：`get_cached_block`、`touch`、`require_free_cache_hits`（只允许命中 `ref_cnt == 0` 的块）。

---

## 3. 设计

### 3.1 部署拓扑

- P：`MultiConnector[NixlConnector(kv_producer), MooncakeStoreConnector(kv_producer)]`，Mooncake 新增选项 `save_on_finalize: true`。
- D：只有 Nixl，与现在相同。
- 生成内容的 KV 由 D 经 restore 的扩展（§3.4）写进 P，再由 P 统一导出。整个系统只有 P 一个写者。

### 3.2 finalize 事件与"结束时保存"

1. `archive_scheduler` 在 restore（或 §3.4 的扩展事务）**提交**时，产生一个 `UnifiedKVFinalizedPrefix(request_id, block_ids_by_group, block_hashes, num_tokens, pinned_blocks)`：
   - `num_tokens`：可导出的 token 数，按 lcm 对齐。
   - `pinned_blocks`：§3.3 为导出临时持有的块。
   - 事务失败、超时或被拒绝时不产生事件。
2. 沿用 `take_unified_kv_swapped_blocks` 的模式：在 `base.py` / `multi_connector.py` / Nixl connector 上加 `take_unified_kv_finalized_prefixes()`，engine 调度器每步拉取，再交给 Mooncake 调度器的 `on_unified_kv_finalized()`。
3. Mooncake 调度器在 `save_on_finalize` 模式下：
   - 不再按步保存（prefill 和后续步都 `skip_save`）。
   - `request_finished` 对 unified KV producer 请求一律返回 `delay_free=True`，因为保存要等到 D 结束。
   - 收到 finalize 事件后，放进一个"结束时保存"队列，下一次 `build_connector_meta` 生成一个覆盖 `[0, num_tokens)` 的保存 `ReqMeta`（`can_save=True`）。
   - worker 存完后经 `get_finished` 上报 `finished_sending`。
4. 释放顺序由 `MultiConnector` 的计数保证：Nixl（D 终止通知）和 Mooncake（保存完成）都报完，P 才释放原请求的块，并释放 `pinned_blocks`。
5. 没有 finalize 事件（abort、抢占、restore 失败、超时）时，Mooncake 必须在原请求释放时直接报完，否则块永远不放。为此要加一个超时（例如复用 `UNIFIED_KV_APC_RESTORE_TIMEOUT_S` 的量级），并在 finalize 等待被取消时立即报完。

### 3.3 handoff 时划给 D 的页：先重新持有，否则补写（补写在 M2 实现）

在 restore 提交、产生 finalize 事件之前，P 调度器对每个 restore group 中 home 为 0 的整页做：

1. **重新持有**：用 `(block_hash, group_id)` 查 `get_cached_block`。找到且 key 完整时，`touch` 持有（bundle 块按物理块只持有一次），把块号填进 finalize 事件的 `block_ids_by_group`，并记入 `pinned_blocks`。不需要传输。
2. **补写**（PC3，"合并到新块"，**必需**，排在 M2 的 T10）：块已被重新分配时，在同一个 restore 事务里为这些页分配新块，由 D 写入。D 在 restore 时仍持有这批页，`_plan_unified_kv_restore` 已经把它们报给 P，所以只是让 D 多写一批页，复用 restore 的写入通道。
3. **放弃**：第 1 步失败且补写尚未实现（M1），或补写本身失败时，**整个请求不导出**，不产生 finalize 事件。

为什么是"放弃"而不是"截断"：DSV4 的 P 侧命中是全有或全无的（前置计划 §3.4）。滑动窗口和压缩器 state 这类 group 只在 prompt 末尾那个边界上保留，store 里也只能存到这个边界。截断到中间的前缀没有可命中的边界，存进去也没用。所以只要有一页 warm 块被重新分配、又没有补写，这个请求就完全进不了 store。M1 的导出率因此取决于 T0 第 ④ 项测出的 warm 块存活比例；补写在 M2 把这部分请求也补回来。

### 3.4 生成内容：restore 的尾部扩展（已决定）

沿用 restore 的"P 按行表规划、D 只报持有页、不注册镜像"的做法，只为生成部分分配新块：

1. D 侧 `request_finished`：当请求的生成内容满足保存条件（§3.7）且边界超过 prompt 一个对齐块时，restore 事务带上生成部分：
   - 边界：`plan_archive_pages` 的对齐规则。
   - 哈希链：`request.block_hashes[: computed // hash_size]`，需要 `PYTHONHASHSEED` 固定，沿用 `archive_hash_fingerprint`。
   - D 持有的生成页：C4A 页、边界处的 SWA 窗口块、压缩器 / indexer state。
2. P 侧在 prompt 部分 restore 完成后，建一个合成请求（prompt + 生成 token），分配块：
   - prompt 部分命中原请求刚补登记好的块。原请求已经冻结（D 已结束，没有写者），所以这里要对 `require_free_cache_hits` 开一个窄的例外：只放行"处于 finalize 中的原请求"持有的块。
   - 生成部分分配新块，由 D 写入（与 restore 的 D 写入走同一条 NIXL 通道）。
3. 提交时对合成请求 `cache_blocks` 登记完整哈希链，并产生覆盖合成请求的 finalize 事件。Mooncake 导出后，原请求和合成请求一起释放。

与现有 archive 相比：不需要镜像（没有 TPOT 代价），P 上不重复拷贝 prompt（只为生成部分占块）。代价是 restore 事务变长，要处理"prompt 已提交、生成部分失败"的部分成功：只导出 prompt。

**备选 B（D 端直接保存生成页，已否决）**：D 接 Mooncake，按 `request.block_hashes` 保存自己持有的生成页。省掉 D→P 传输和 P 的块，但会带来以下问题：

- 系统里有了两个写者。
- D 的生成页可能已被 LRU 写回到 P 的槽位。
- D 的 unified 布局要单独适配 `store_mask` 和地址。
- 链条的完整性需要两端协调。

### 3.5 store 的存取单位与地址

bundle 布局下一个物理块（帧）装 21 个 C4A 层各一页：第 L 层第 b 块的偏移是 `layer_offset[L] + b * frame_stride`。`register_kv_caches` 按 storage 去重后，如果这 21 层共享一个 storage，每个 group 的 `prepare_value` 拿到的都是整帧：

- **正确性**：每个 group 的 key 存的都是同一整帧。加载时若各 group 落在同一个块，结果正确。
- **代价**：每帧会被写 21 次、读 21 次。

**改法**：给 token database 加"按层切片"的地址模式。group g 的块 b 对应地址 `base + b * frame_stride + layer_offset[g]`，大小为 `payload_bytes`，用 `peer_fetch.py` 里已有的布局描述（`frame_stride_bytes`、`layer_offsets`）。这样每个 `(group, hash)` key 只存自己那一层的页，与 Mooncake 的按 group 键模型一致，也不受 PC5 那种"只读 primary key"问题的影响：Mooncake 的 key 由 `request.block_hashes` 和 group 号组成（`PoolKey` 里带 `@group:{group_id}`），不读 `block.block_hash`。

非 C4A 的 group（SWA、压缩器 state、indexer）走各自的 storage，先验证 stride 推断是否正确（T0）。

### 3.6 P 侧从 store 加载

- 外部命中经 `allocate_slots(num_external_computed_tokens=…)` 分配块，bundle group 由 bundle allocator 分配同一个物理块。T3 要验证，外部命中块的安装是否满足 bundle 一致性检查。
- 加载与 P 本地前缀缓存共存：本地命中先算（`num_computed_tokens`），store 只补后面的部分。
- **warm 页选择**：从 store 加载的页在本次 prefill 里没有被计算，没有注意力分数。要确认现有的"P 本地命中页"在 warm 候选选择里怎么处理，再让外部命中走同一路径。
- 加载完成后，handoff 给 D 的流程不变：D 照常拉取 warm 页，冷页留在 P。

### 3.7 生成内容的保存策略

engine 只看到 token，看不到消息里有没有 `tools`。已决定由 proxy 提供请求级标志。策略按优先级：

1. **请求级标志（主路径）**：proxy 在发给 P、D 的 `kv_transfer_params` 里带 `ukv_store_generated: true/false`。proxy 能看到原始请求，可以按"聊天模式，或带 `tools`"置 true，按"思考模式且不带工具"置 false。D 读这个标志决定 restore 是否带上生成部分。
2. 没有标志时（兜底，例如绕过 proxy 的请求）用启发式：prompt 以 `<｜Assistant｜></think>` 结尾（聊天模式）就保存；以 `<｜Assistant｜><think>` 结尾（思考模式）就不保存。带工具的思考模式需要显式标志才保存。
3. 全局开关 `UNIFIED_KV_STORE_GENERATED`：`auto`（上面两条）、`0`、`1`。

prompt 部分无条件保存（只要 finalize 成功）。

### 3.8 失败语义汇总

| 情况 | 结果 |
|---|---|
| restore 失败、超时、拒绝 | 不导出；Mooncake 立即报完，原请求正常释放 |
| 有 warm 页无法重新持有，且补写未实现（M1）或补写失败 | 整个请求不导出（§3.3）；Mooncake 立即报完 |
| 生成部分失败，prompt 已提交 | 只导出 prompt |
| Mooncake 写入失败 | 该请求不重试；store 里缺的 key 只会让后续命中变短 |
| abort / 抢占 | 不 restore，不导出 |

### 3.9 不同 TP 规模的 P 实例共享 store

**原理**：KV 按注意力头切分到各 rank 时（GQA 且 KV 头数 ≥ TP），不同 TP 规模的切分方式不同，跨规模共享要在存取时拆分、合并头，比较复杂（上游 `#53129` 约 1,800 行）。只有一个 KV 头时，每个 rank 存同一份完整 KV，跨 TP 共享和同 TP 共享没有区别。

**DSV4 属于后者**：`num_key_value_heads = 1`。本仓库 Mooncake worker 已对这种情况去重：`num_kv_head < tp_size` 时 `put_step = tp_size`，`head_or_tp_rank = tp_rank // put_step = 0`，所有 rank 的 key 都落在 `@tp_rank:0`，各 rank 分摊写入不同的 key。所以 TP=4 与 TP=8 的实例算出的 key 相同，key 层面已经与 TP 无关，不需要移植 `#53129`。

**前提（T0 第 ⑤ 项验证）**：

1. 各 rank 上同一页的字节相同。现有去重本来就依赖这一点（rank 0 写的 key 其他 rank 也会读），但之前证实过各 rank 的索引器 top-k 不同，所以要用 `UNIFIED_KV_PAGE_HASH_ALL` 按 group（C4A、SWA、压缩器 state、indexer）逐一比较。某个 group 若不是复制的，该 group 回到按 rank 存（key 带真实 `tp_rank`），跨 TP 时这个 group 不共享。
2. 所有 P 实例的块大小、哈希块大小、KV 数据类型、`PYTHONHASHSEED` 一致；不用 PCP/DCP。
3. 页内容与实例的帧布局无关：T4 的按层切片地址让 store 里的值只是"一层的一页"，不受各实例 bundle 帧排布影响。

---

## 4. 任务分解

### 阶段 1：prompt 导出（里程碑 M1）

| 任务 | 内容 | 验收 | 估计 |
|---|---|---|---|
| **T0 基线与布局调研** | ① 在 `.venv` 装 mooncake（`uv pip install … --python .venv/bin/python`），起 `mooncake_master`。② **不开 unified KV**，用 P/D + `MultiConnector[Nixl, MooncakeStore]` 跑 DSV4，确认 store 能存能取、第二个 P 实例能命中；若 DSV4 的 group 被拒绝或命中为 0，评估回移 `#55027` 和 DSV4 相关的 coordinator 改动。③ 打印 P 上 `register_kv_caches` 收到的各 storage 的形状、stride、去重结果，确认 §3.5 的推断。④ 统计 restore 提交时 warm 页的数量，以及它们的块是否仍带完整 key，换算成"可整体导出的请求比例"（§3.3），分别在常规负载和内存压力下测。⑤ 跨 TP 前提（§3.9）：按 group 比较各 rank 同一页的哈希；用 TP=4 与 TP=8（或 TP=2）两个 P 实例互相加载。 | DSV4 + Mooncake 基线命中且字节一致；④⑤ 的数据写回本文 | 4–5 天 |
| **T1 finalize 事件** | `archive_scheduler` 提交时产生事件；`base.py` / `multi_connector.py` / Nixl connector 加 `take_unified_kv_finalized_prefixes`；engine 调度器拉取并分发 | 单测：restore 提交产生事件、失败不产生；多 connector 分发 | 2 天 |
| **T2 Mooncake 结束时保存** | `save_on_finalize`：关闭按步保存、`request_finished` 延迟释放、结束时保存队列、finalize 超时与取消时报完 | 单测：释放顺序（Nixl、Mooncake 都报完才释放）、无事件时超时释放、保存失败不阻塞释放 | 3 天 |
| **T3 warm 页重新持有** | §3.3 第 1、3 步；`pinned_blocks` 随原请求释放；有页无法持有时整个请求不导出 | 单测：持有、放弃导出、bundle 块只持有一次；内存压力下不泄漏块 | 2–3 天 |
| **T4 按层切片地址** | §3.5；token database 增加切片模式，P 的 C4A storage 用它 | 单测：地址与 `move_packed_slots` 用的布局一致；GPU 测试：存一帧的某层、读回另一个块，字节一致 | 2–3 天 |
| **T5 P 侧加载** | §3.6：外部命中的 bundle 安装、warm 候选、与本地 APC 共存 | 单测加端到端：P1 导出，P2（或清空本地缓存的 P1）从 store 满命中 | 3–4 天 |
| **T6 M1 端到端验证** | 见 §5 | §5 的 M1 验收 | 3–4 天 |

### 阶段 2：生成内容与补写（里程碑 M2）

| 任务 | 内容 | 验收 | 估计 |
|---|---|---|---|
| **T7 restore 尾部扩展** | §3.4：D 侧带上生成页与哈希链；P 侧合成请求、`require_free_cache_hits` 的窄例外、生成部分 D 写入、部分成功处理 | 单测：边界对齐、窄例外只放行冻结请求、部分成功只导出 prompt；端到端：生成部分在 P 本地命中，字节一致 | 5–7 天 |
| **T8 保存策略** | §3.7：proxy 置请求级标志（`toy_proxy_server.py` 或实际 proxy）、engine 读标志、启发式兜底、全局开关 | 单测：标志优先于启发式；两种 prompt 结尾的判断；端到端：proxy 按 `tools` 和模式置位 | 1–2 天 |
| **T10 PC3 补写（必需）** | §3.3 第 2 步：restore 事务里为已被重新分配的 warm 页分配新块，D 写入；与 T7 共用"restore 中由 D 写入新块"的路径，建议和 T7 一起做 | 单测：补写与重新持有混合；内存压力下可整体导出的请求比例接近 100% | 3 天 |
| **T9 M2 端到端验证** | 多轮聊天、带工具的负载、内存压力下的导出率，见 §5 | §5 的 M2 验收 | 3–4 天 |

合计：M1 约 19–24 天；M2 约 13–17 天（含 T10）。

---

## 5. 验证

沿用 `PLAN_producer_prefix_cache_fix.md` 的方法和脚本（`pd_dsv4_run/apc_restore_20261018/`）。

- **字节核对**（`UNIFIED_KV_PAGE_HASH_ALL=1`，只用于核对）：从 store 加载的页，必须与第一次 prefill 时 P 安装的页逐字节一致，生成部分则与 D 上的页一致。验收：0 不同。注意跨实例时 token 2048 之后的 KV 本来就不同（前置计划 §5.5 的已知陷阱），所以核对要用"同一实例导出、再由同一实例清空本地缓存后加载"的方式。
- **精度**：复用 `accuracy_driver.py` / `compare_accuracy.py`。store 命中与本地 APC 命中相比的 TV，要落在命中请求自身的 A/A 范围内（约 0.07–0.17）。
- **并发与故障**：复用 `concurrency_driver.py`。在 restore 超时、in-flight 拒绝、abort、注入 D 少报一页的情况下，store 里不能出现错误命中。另外新增两种注入：Mooncake 写入失败、finalize 超时，验证块都会释放。
- **性能**：复用 `perf_driver.py` 做 ABAB。无复用负载下，TPOT 要和关闭时相同，TTFT 和吞吐的代价要在 2% 以内。复用负载要分别报告"P 本地命中"和"store 命中"的 TTFT。
- **导出率**：每个请求在 restore 提交时是否整体导出，以及放弃原因（warm 块已被重新分配、restore 失败、超时）。M1 记录基线；M2 在内存压力下（沿用前置计划 T4 的 `pressure_driver.py`，`UKV_P_BLOCKS` 缩小 P 容量）验证补写后接近 100%。
- **跨 TP**：TP=4 的 P 导出，TP=8（或 TP=2）的 P 加载，命中长度与同 TP 相同，字节核对 0 不同。
- **M2 专项**：
  - 多轮聊天：第二轮 prompt = 第一轮 prompt + 回答 + 新问题，P 侧命中要覆盖到回答结束（按块对齐）。
  - 带工具的思考模式：同上。
  - 不带工具的思考模式：不保存生成部分，P 侧命中只覆盖 prompt。

**M1 验收**：P1 导出、P2 加载后满命中（与本地 APC 的命中长度相同）；0 字节不同；精度在 A/A 内；TPOT 不变；跨 TP 加载同样满命中（或明确列出不共享的 group）；常规负载下导出率已测并记录。
**M2 验收**：多轮聊天和带工具的负载，第二轮的 P 侧命中比 M1 多出"回答长度（对齐向下）"；不带工具的思考模式不保存生成部分；内存压力下导出率接近 100%（补写生效）；其余同 M1。

---

## 6. 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| 本仓库的 Mooncake store 对 DSV4 的 group 类型支持不足 | M1 阻塞 | T0 先做基线，必要时回移上游 `#55027` 和 DSV4 相关改动 |
| `register_kv_caches` 对 unified 布局的推断不对 | 存错地址 | T0 打印布局；T4 用显式布局替代推断 |
| 结束时保存让 P 多持有块（保存期间） | P 的有效容量下降 | 只在保存窗口内持有；加超时；ABAB 测吞吐 |
| `require_free_cache_hits` 的窄例外用错 | 错误命中 | 只放行处于 finalize 状态、且 D 已结束的原请求；单测覆盖；字节核对 |
| 重分词在真实负载上不稳定（客户端 strip、特殊字符） | M2 收益下降 | 上线前用真实 trace 重跑 `/tmp/decode_reuse/check.py` 的方法 |
| 某些 group 在各 rank 上不是复制的 | 现有去重会让 rank 读到别的 rank 写的字节；跨 TP 共享失效 | T0 第 ⑤ 项按 group 验证；不复制的 group 改回按 rank 存 |
| M1 期间 warm 块被重新分配的请求整体不导出 | M1 在内存压力下导出率低 | 已知并接受；M2 的 T10 补写解决 |
| store 命中的数值偏移叠加 T1 发现的命中路径偏移 | 精度 | 和本地 APC 命中比较，而不是和完整 prefill 比较；单独跟踪上游问题 |

---

## 7. 决定记录（2026-10-19）

1. 生成内容走 §3.4 的 restore 尾部扩展（单写者），备选 B（D 端直接保存）否决。
2. 保存生成内容与否由 proxy 在 `kv_transfer_params` 里带请求级标志 `ukv_store_generated`；启发式只作兜底（§3.7）。
3. 跨 TP 规模共享：DSV4 只有一个 KV 头，key 已与 TP 无关，纳入目标，只需 T0 第 ⑤ 项验证（§3.9）。
4. PC3 补写是必需的，放在 M2（T10）实现；M1 中 warm 块已被重新分配的请求整体不导出（§3.3）。

---

## 8. 操作要点

- Python 一律用 `.venv/bin/python`；装包用 `uv pip install … --python .venv/bin/python`。
- 端到端要固定 `PYTHONHASHSEED`（P、D、所有 P 实例都要一致，否则 store 的哈希链对不上；archive 也要求这一点）。
- `/tmp/decode_reuse/check.py` 在 `/tmp` 下，可能被清理；正式开工时先拷到 `pd_dsv4_run/` 下的运行目录。
- 本计划的所有改动都属于 fork 上的私有特性，不向上游开 PR；提交前由人逐行 review，提交说明写明 AI 协助。
