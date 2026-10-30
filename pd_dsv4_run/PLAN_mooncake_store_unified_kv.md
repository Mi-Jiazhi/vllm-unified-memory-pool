# PLAN：Conserve pool 下接入 MooncakeStoreConnector（prompt 与生成内容的外部前缀缓存）

2026-10-19 起草，同日按用户决定更新（§7）。前置工作：`pd_dsv4_run/PLAN_producer_prefix_cache_fix.md`（PC1 精确作废 + restore，已完成，未提交）。本文自包含，供新 session 接手执行。

**执行现状（2026-10-21，详见 §9）**：M1（T0–T6）已实现并在 8×H20 上端到端验证：store 命中长度与本地 APC 相同，同实例与跨实例的字节核对 0 不同，精度在 A/A 内，TPOT 不变、TTFT/吞吐代价 <1%，store 命中的 TTFT 比重算低 79–86%；导出率在常规与顺序压力下 100%，并发压力下约 55%。实现与本文原设计有三处有意的偏离（§9.2）。M2（T7–T10）已实现并验证，见 §9.7、交接见 §9.9。2026-10-20：压力下第二轮本地复用消失的根因已查清（dense 窗口尾块保留 + prefill 临时分配的 LRU 驱逐，不是尾页强制 warm），见 §9.10；store export 的 P 改为默认只在 replay 边界保留窗口尾块、并修了 prompt 恰好落在边界时丢末尾尾块的问题，压力下第二轮本地复用 8/8、导出覆盖 99%，见 §9.11。之后：partial 尾页对所有部署强制 warm（不强制时 D 每步从 P 读到陈旧的 decode 写入项，§9.12）；窗口尾块默认改为每 4096 token 一处（共享前缀最多少命中 4,095 token，压力下与只留 replay 边界相当，§9.13）。2026-10-21：AgentX p128 上复用率 79% 的主因不是 store 容量，而是 **producer APC 驱逐环溢出清空整个前缀缓存**（加行元数据 arena 64 MiB 装不下并发安装）；环扩到 2^23、arena 按请求表整份分配后，导出成功 250 → 449（10 s）/ 532（60 s），复用 79.4% → 83.8% / 86.6%，见 §9.14。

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

---

## 9. 执行记录（2026-10-19）

运行目录：`pd_dsv4_run/mooncake_store_20261019/`（脚本说明见 §9.8）。

### 9.1 T0 结果

**① 环境**。PyPI 的 `mooncake-transfer-engine` 链接 CUDA 12（`libcudart.so.12`），本环境是 CUDA 13，导入失败；改装 `mooncake-transfer-engine-cuda13==0.3.13.post1`。store 用独立的 pool owner（`mooncake_client`，64 GB）承载数据，vLLM 各 rank 只做请求方（`standalone-store`，`global_segment_size=0`），这样数据在实例退出后仍在，才能做跨实例、跨 TP 的验证。

**② 不开 unified KV 的基线**（单机 TP=4，`MooncakeStoreConnector` 作为 `kv_both`）：

| 场景 | 结果 |
|---|---|
| A 计算并按步保存，B（另一实例，本地 APC 关）加载 | 12K/32K 外部命中 12032/31232，与 A 的本地 APC 命中长度相同 |
| A 重启后加载上一次启动存的 key | 同上，满命中 |
| store 往返 | 213 个 key 的 put/get SHA 全部相同 |
| B 的 store 命中 vs A 的本地命中 | 32K 128 token 完全相同（平均 TV 0.012）；12K（已知近似平局）在第 29 个 token 分叉，TV 0.069 |

同时发现**上游按步保存有一个写后竞态**（与 unified KV 无关）：分块 prefill 中，滑动窗口类 group（SWA、压缩器 state）在窗口外的块会被回收并分给下一个 chunk，而上一个 chunk 的异步 put 可能还没读完。delay-free 只覆盖请求结束，不覆盖 prefill 中途的回收。在 put 前后各取一次 SHA，SWA group 约 37% 的 key 字节已变（压缩 KV/indexer 所在的 group 0 一直不变）；变了的值仍以正确的哈希写进 store，形成错误命中，T0b→T0c 的 20K/24K 首 token TV 达到 0.89/0.62 就是这个原因（诊断钩子拖慢了 put，放大了窗口）。这正是 §1.1 "边算边存不安全" 的直接证据；M1 的结束时导出不走按步保存，不受影响。非 unified 的按步保存路径本身未修。

**③ 布局**。非 unified：一个 57 GB storage、块在最外层，帧 1,039,680 B，5 个 group 共用（HMA：一个块只属于一个 group，帧尾是小 group 的 padding）。unified KV 的 P：一个 storage，帧 216,000 B（`bytes_per_block`），42 个 group：group 0 为 indexer（41 层，块 256），1–21 为单层 C4A（bundle，共用物理块），22–31 为 SWA，32–41 为压缩器 state（块 4/8）。原地址模式（整帧）下，21 个 bundle group 每个 key 都存同一整帧，44K prompt 光 C4A 就约 3 GB；按层切片后每个 C4A key 只有 9,344 B（约 140 MB）。

**④ warm 页存活**（M1c 与压力测试）：每次导出有 1,718（12K）/ 4,295（32K）/ 6,022（44K）个页不在原请求的块表里（warm 页交给 D 后表项变成远端哨兵），全部解析到仍带 key 的稳定块上。permutation 关时，这些块多半仍被同一请求的兄弟层持有；开时整块空闲但仍带 key。常规负载与顺序内存压力（P 容量约 100K token）下导出率均为 100%；并发压力下约 55%，放弃的全是 group 0 与 SWA 尾块，不是 C4A warm 页（§9.5 PR3）。

**⑤ 跨 TP**（非 unified 布局）：TP=8 实例加载 TP=4 实例存入的 12K/32K/20K/24K，全部满命中（`put_step` 去重使 key 统一落在 `@tp_rank:0`，帧大小相同）。各 rank 字节比较：group 0（压缩 KV + indexer，从不回收）TP=4 下 337/337、TP=8 下 508/508 个 key 各 rank 完全一致；SWA/state group 有少量 key 各 rank 不同，但这些 key 正是被 ② 的竞态污染的（各 rank 取样时刻不同），不能据此判断是否复制。unified KV 下跨 TP 在单机上做不了：DSV4 放不进 2 卡，TP=8 的 P 会占满 8 卡、没有 D。key 的 TP 无关性与 TP 规模无关，结论同非 unified。

### 9.2 实现与原设计的偏离

1. **释放用"导出租约"，不用 delay-free + finalize 超时**（§3.2 第 3–5 条）。finalize 事件在 restore 提交的同一个调度步内交给 Mooncake；Mooncake 当场对要导出的块 `touch`（钉住），把块号写进导出的 `ReqMeta`；各 worker 都报告存完（worker metadata 跨 rank 聚合，不走 `finished_sending`）后释放。原请求的生命周期完全不变（Nixl 照常等 D 的终止通知再释放）。好处：没有 finalize 事件时（abort、D 拒绝 restore、超时）Mooncake 什么都不持有，不需要超时；导出慢也不拖住原请求。安全性来自"同一步钉住"：D 的终止通知在 restore ACK 之后才发，原请求在这一步一定还持有它的块。
2. **只导出 replay 边界**（§3.3 的语义，掩码改为显式）。store 的默认掩码（dense retention）要求 SWA/state group 在每个 256 token 边界都有窗口尾块，而这些块在 prefill 中途就回收了，只剩空闲队列里带 key 的块；按默认掩码导出，任一中间尾块被重新分配就会放弃整个导出。改为只要求 prompt 最后一个对齐边界需要的页（`MooncakeStoreCoordinator.replay_mask`），并把掩码随 `ReqMeta.page_masks` 发给 worker，worker 只存钉住的页。DSV4 的 P 侧命中本来就是全有或全无，这与本地 APC 的行为一致。44K 的钉住块数从 17,372 降到 956。
3. **按层切片对非 unified 布局也生效**。group 的值只包含它自己各层的页（合并相邻段），整帧模式只在 K/V 在外层等无法切片的布局下保留。

另外两处为验证中发现的问题而加：

- **每次 put/get 最多 512 个 key**（`max_keys_per_batch`）。TCP 传输一次几千个小 key 会溢出 lane 队列、整批失败（离线复现：8000 个 9 KB key 一次 put 必失败，分 512 一批全部成功）。端到端里即使分批，TCP 在 4 个 rank 并发时仍会断（两个 rank 的 lane 挂 67 s 后一直失败），最终改用 RDMA（GPUDirect，`nvidia_peermem` 已加载）：4 rank 并发 put 约 1.1 GB/s/rank、get 约 1.8 GB/s/rank，0 失败。分批同时修了加载路径原有的一个问题：某个子批失败后，后面没尝试的子批的块既没加载也没报错（rank 轮转可能让它们排在失败块之前），现在一并报告。
- **lookup 先探测 chunk 0**。PA/PB 显示开 store 后 TTFT +3.3%、吞吐 −3%，主要来自 P 调度器线程上的同步 lookup：每个请求约 1.1 万个 key 的存在性查询（RPC 6–20 ms，p90 50 ms，加上 rank 0 上的 Python 拼 key 与命中计算）。full attention 类 group 的命中一定包含 chunk 0，所以先只查这些 group 的 chunk 0（约 40 个 key），缺任一个就返回 0；新 prompt 的 lookup 因此几乎不花时间。效果见 PA2/PB2（§9.5）。

### 9.3 代码改动

| 位置 | 改动 |
|---|---|
| `vllm/v1/unified_kv/finalize.py`（新） | `UnifiedKVFinalizedPrefix`（`pin(num_tokens, page_masks)`）与 `UnifiedKVExportLease`（`release()`） |
| `nixl/archive_scheduler.py` | `_restore_keys` 补登记 key 后产生 finalize 事件；`take_finalized()` |
| `nixl/base_scheduler.py`、`nixl/connector.py`、`base.py`、`multi_connector.py` | `take_unified_kv_finalized_prefixes()`、`on_unified_kv_finalized()`（base 默认空实现，Multi 汇总/广播） |
| `vllm/v1/core/sched/scheduler.py` | `advance_unified_kv_archives` 之后、同一步内把 finalize 事件交给 connector |
| `kv_cache_coordinator.py` / `kv_cache_manager.py` | `pin_export_blocks` / `release_export_blocks`：页先用原请求自己的块（须带该页的 key 且稳定），否则按 `(hash, group)` 找带 key 的稳定块；稳定 = `ref_cnt` 等于原请求持有数 + 其他导出的钉住数；每个物理块只钉一次；任一必需页找不到就整个放弃、不钉任何块 |
| `block_pool.py` | `BlockHashToBlockMap.get_all_blocks` |
| `mooncake/store/scheduler.py` | `save_on_finalize`：不按步保存、`request_finished` 不延迟释放、`on_unified_kv_finalized`（replay 掩码 + 钉住 + 导出 `ReqMeta`）、按 worker 数聚合完成后释放、`has_pending_exports` |
| `mooncake/store/worker.py` | 按层切片地址（`_layer_slices`）；导出完成走 `MooncakeStoreWorkerMetadata`，不进 `finished_sending`；`page_masks`；`max_keys_per_batch` 分批与未尝试子批的错误报告；lookup 的 chunk-0 探测 |
| `mooncake/store/data.py` | `ChunkedTokenDatabase.layer_slices`、`ReqMeta.is_export` / `page_masks`、`MooncakeStoreWorkerMetadata` |
| `mooncake/store/coordinator.py` | `make_store_coordinator`（两端共用）、`replay_mask`、`prefix_group_ids` |
| `mooncake/store/connector.py` | 转发 `on_unified_kv_finalized`、`update_connector_worker_meta`、`build_connector_worker_meta`、`has_pending_push_work` |
| `pd_dsv4_run/run_unified_kv_pd_longbench.sh` | `UNIFIED_KV_PD_PREFILL_KV_TRANSFER_CONFIG` 可替换 P 的 connector 配置 |

P 的 connector 配置：`MultiConnector[NixlConnector(kv_producer), MooncakeStoreConnector(kv_both, save_on_finalize=true, lookup_rpc_port=11)]`，`MOONCAKE_CONFIG_PATH` 指向 `mooncake_rdma.json`，`PYTHONHASHSEED=0`。D 不变。

### 9.4 测试

- 新增 `tests/v1/kv_connector/unit/test_mooncake_store_export.py`（13 个）：切片地址；packed storage 按 group 切片与 K/V 在外层时回退整帧；worker metadata 聚合；导出一次、所有 worker 报完才释放；钉不住时不导出；不延迟释放；未开 `save_on_finalize` 时忽略；worker 不把导出报成 `finished_sending`；导出只存钉住的页；put 分批；get 子批失败时报告未尝试的块；新 prompt 的 lookup 只探测 chunk 0。
- `tests/v1/unified_kv/test_c4a_permutation_manager.py` 新增 4 个（真实 producer KVCacheManager + bundle）：warm 页整块释放 / 被兄弟层持有两种情况都解析到原块且每块只钉一次、释放后 key 仍可命中；块被重新分配时拒绝且不改任何引用计数、掩码外的页不需要；被其他持有者引用的块不算稳定、并发导出可以共享钉住。
- `tests/v1/unified_kv/test_archive_scheduler.py`：restore 全部 rank 完成后才产生 finalize 事件且只产生一次；restore 被拒时不产生。
- `test_mooncake_store_worker.py`：一个原有测试的期望改为同时报告未尝试的子批（行为有意改变）。
- Mooncake 四个测试文件 116 个全部通过；CPU 回归 `tests/v1/unified_kv` + `tests/v1/core` 的失败集合与基线完全相同（88 个原有失败），1928 个通过。

### 9.5 端到端结果（8×H20，P、D 各 TP=4+EP，NIXL PULL + peer fetch + conserve + restore，置换关，store 走 RDMA）

**M1c：导出 → 清空 P 本地缓存 → 从 store 加载**（`UNIFIED_KV_PAGE_HASH_ALL=1`）：

| prompt | 首次（miss） | 清空后（store） | 再发（本地） | 导出耗时 | 钉住块 |
|---|---|---|---|---|---|
| 12K | 0 | 外部 12032 | 本地 12032 | 0.15 s | 331 |
| 32K | 0 | 外部 31232 | 本地 31232 | 0.34 s | 706 |
| 44K | 0 | 外部 44032 | 本地 44032 | 0.47 s | 956 |

- 字节：store 命中范围内全部 42 个 group、4 个 rank 的页与首次 prefill 逐字节一致：119,756 / 310,856 / 438,256 页，0 不同。store 往返 29,273 个 key，117,092 次 get 全部一致。
- 已存在的前缀再次导出只做存在性检查，16–63 ms。
- 精度（首个不同 token 之前的 top-5 TV 均值）：store vs 本地 32K 0.048、44K 0.047，与 miss vs 本地（0.049、0.044）同一水平；12K 是已知近似平局的 prompt（miss vs 本地同样 0.46）。

**M1d：跨实例**（新启动的 P/D，store 保留 M1c 的数据）：首次请求即外部满命中 12032/31232/44032；加载的页与 M1c 首次 prefill 逐字节一致（同上页数，0 不同）。跨实例 store 命中 vs store 命中的 TV 0.028/0.045/0.036。

**性能**（无诊断；`perf_driver.py` distinct 负载：32 条不同的 16K prompt，并发 8，128 token；之后用流式请求测单请求 TTFT）：

| 启动 | store | TPOT 均值 / p90 | TTFT 均值 | 吞吐 |
|---|---|---|---|---|
| PA | 开 | 11.83 / 12.61 ms | 12.95 s | 0.508 req/s |
| PB | 关 | 11.87 / 12.48 ms | 12.54 s | 0.523 req/s |
| PA2（+ chunk-0 探测） | 开 | 11.89 / 12.34 ms | 12.62 s | 0.520 req/s |
| PB2 | 关 | 12.18 / 12.73 ms | 12.52 s | 0.522 req/s |

store 关的两次启动（PB、PB2）给出 A/A 范围：TTFT 12.52–12.54 s，吞吐 0.522–0.523，TPOT 11.87–12.18 ms。加上 chunk-0 探测后，store 开（PA2）的 TTFT 高 0.7%、吞吐低 0.5%，TPOT 在 A/A 范围内，满足 §5 "TPOT 不变、TTFT/吞吐代价 2% 以内"。没有探测时（PA）分别是 +3.3% / −3.0%。

单请求 TTFT（PA，空载）：

| prompt | miss | store 命中 | 本地命中 |
|---|---|---|---|
| 12K | 1.87 s | 0.39 s | 0.33 s |
| 32K | 4.29 s | 0.71 s | 0.57 s |
| 44K | 6.45 s | 0.91 s | 0.72 s |

**内存压力**（`UKV_P_BLOCKS=38000`，P 约 100K token；先发 A，再发 X 条 20K 填充，再发 A）：

| X（填充 token） | PR1 置换关：A 第二次 | PR2 置换开：A 第二次 |
|---|---|---|
| 0 | 本地 19456，TTFT 0.42 s | 本地 19456，0.46 s |
| 3（58K） | 本地 19712，0.42 s | 本地 19712，0.42 s |
| 5（99K） | 本地 0，**store 19200**，0.52 s | 本地 0，**store 19200**，0.53 s |

两次运行各 14 个导出、0 放弃（第 15 个 restore 是不足一个 256 边界的 warmup 请求，没有可导出的内容）。本地缓存被挤掉之后，store 以接近本地命中的 TTFT 补回了前缀（miss 约 2.6 s）。

**PR3：并发 + 内存压力 + 置换开**（`concurrency_driver.py`：distinct 16×8K、multiturn 8×12K、abort 8×12K，各两轮）：

- 57 个 restore 全部提交（56 个请求 + warmup；abort 第一轮的 8 个请求不 restore，也不导出）。
- 导出 31 个、放弃 25 个，导出率约 55%。放弃原因：18 个 `unpinnable_page:group=0`，7 个 `unpinnable_page:group=22`；**没有一个是 C4A warm 页**。group 0（indexer / 压缩 KV，full 传输）和 SWA 窗口尾块在 handoff 后由 P 释放（D 持有副本），并发 prefill 在 restore 提交前把这些块重新分配掉了。
- 第二轮从 store 加载 114,296 个 key（240 个子批），0 失败。

结论：常规与顺序压力下导出率 100%，并发压力下 55%。放弃的页 D 上都有副本，所以 T10 的"restore 事务里由 D 补写"仍然适用，只是对象不是原计划设想的 C4A warm 页，而是 group 0 和 SWA 尾块。

### 9.6 已知问题

- 非 unified 的按步保存竞态（§9.1 ②）未修。修法是把 prefill 中途回收的窗口块也纳入 delay-free，或者同样改成结束时导出。
- Mooncake TCP 传输在 vLLM worker 内多 rank 并发时不可靠，生产上需用 RDMA。
- unified KV 下的跨 TP 验证受单机 8 卡限制（§9.1 ⑤）。
- 12K 测试 prompt 是近似平局，不能作为精度回归证据（前置计划 §5.5 同）。
- **（M2 发现，基础行为，未改）partial 尾页可能是冷页**：handoff 只在需要"D 的追加写必须落地"时才强制 partial 尾页 warm（原来只有 archive，M2 加上 store export，§9.7.2 第 4 条）。两者都关时尾页可能留在 P，D 的行表项是远端哨兵（−1），decode 写进这一页的生成 token（最多 63 个）的 C4A KV 落到负 slot 被跳过；D 之后的稀疏注意力若选中这些压缩位置，读到的是 P 上这一页的旧字节。PR5 中 33 个带生成边界的 restore 有 31 个是这种情况，即这类部署下大多数请求都受影响。是否对所有部署都强制尾页 warm，需要单独决定。（2026-10-20：已改为所有部署都强制，§9.12。）
- 并发 + 内存压力下仍有约 12% 的请求整体导不出（§9.7.5）：生成内容没有跨过下一个 256 边界、且 prompt 边界处的 SWA 尾块在 P 上已被重新分配。D 从来不持有这些尾块（handoff 只给 D 最后 128 token 的窗口），无法补写。要补上，需要 P 在 handoff 后继续持有 prompt 边界的窗口尾块直到 restore。（2026-10-20：store export 的 P 默认只在 replay 边界保留窗口尾块后，这些尾块不再被挤掉，同一负载下导不出的降到 1/72，§9.11。）
- 聊天模式第二轮的首 token 在本测试集上是"I / The"的近似平局：即使只复用 prompt（V0），store 命中与完整 prefill 的首 token TV 也有 0.50/0.72。精度结论只能说"在同一噪声范围内"，样本量小。
- 带工具的思考模式要求客户端把上一轮的 reasoning 与回答分开回传（`reasoning` 字段）；本部署没有 reasoning parser，driver 按 `</think>` 自己切分。
- 生成导出的窗口尾块按整块 payload 写（C128 state 每组 16 页），一次带生成边界的 restore 的 D 写入约 90 MB（普通 restore 约 27 MB），RDMA 上约几毫秒，未见对 TTFT 的影响。

### 9.7 M2 执行记录

M2 由四部分组成：D 侧保留生成边界的窗口尾块（T7a）、restore 尾部扩展与合成请求（T7）、保存策略（T8）、补写（T10）。

#### 9.7.1 原理与实现

**原理**。生成内容的 KV 只存在于 D（`worker_lru` 只在 prompt 页里选 victim，生成页不会写回 P）。要让 store 里出现"prompt + 回答"的前缀，P 必须在某个稳定点拿到这些字节，并配上完整的哈希链。restore 事务正好是这个点：D 已结束、仍持有全部页，P 正在接收 D 写回的页。于是在同一个事务里让 D 多写一批页、P 把它们装进一个"合成请求"，提交时登记 key 并发 finalize 事件，Mooncake 按 M1 的路径导出。

**D 侧**（`archive_scheduler._export_fields`、`pull_worker._export_offer`、`SlidingWindowManager`）：

1. P 在 handoff 的 `kv_transfer_params` 里声明 `ukv_export`；D 只对这样的 P 扩展 restore。
2. 生成边界 B = `min(num_computed_tokens, num_tokens)` 按 lcm（256）向下对齐，且 B > prompt 长度。异步调度下，结束的请求还有一步在途（`num_output_placeholders` = 1，`num_computed_tokens` 含这一步）。这一步的 KV 一定在 D 写出之前落盘：批队列深度为 2，ACCEPT 最早在第 N+3 步处理，此时第 N+1 步的输出（以及 GPU 工作）已经回收。D 的窗口尾块保留用的也是同一个计数。
3. spec 里带上 groups、对齐、`num_tokens=B` 和 prompt 之后的 token（不带哈希，P 自己算）；D 的 offer 增加三类页：restore 层以外的 full-attention prompt 页（g0，按 group 只列一次）、prompt 之后到 B 的页、窗口组在 B 处的尾块。
4. **窗口尾块保留（T7a）**：consumer 开 store export 时，SWA / 压缩器 state 组在 decode 中保留"最新一个超过 prompt 的对齐边界"的窗口尾块（被新边界取代时逐块释放旧尾块，因为 `_remove_blocks_in_range` 遇到第一个 null 就停）。

**P 侧**（`archive_scheduler._prepare_export` / `_commit_export`、`archive_worker._export_plan`）：

1. 边界须对齐；合成请求的 token = 原请求的 prompt + D 给的生成 token，哈希链接着原请求 prompt 的链只算生成部分（16K prompt 下几十次 SHA-256，而不是约 4,000 次）。
2. 来源钉住：非 restore、非窗口组（g0）的整页 prompt 页用 `pin_export_blocks(allow_missing=True)` 解析并钉到事务结束。
3. 合成请求 `ukv-export:<archive_id>`：`allocate_slots(num_external_computed_tokens=B, delay_cache_blocks=True)`，窗口组只分到 B 处的尾块。每个 worker 逐页选来源：restore 层的页按引擎行（P 的块本地复制，或 D 持有则由 D 写），其他 prompt 页按钉住的 P 块复制，其余由 D 写。复制与 restore 的移动合并在同一次 gather 里（复制可能读到 restore 马上要覆盖的 home）。任一页没有来源，该 rank 报 `export_ok=False` 和第一个缺失页，整个合成请求不登记。
4. 提交：所有 rank 都填满时 `cache_blocks(synthetic, B)`，产生 finalize（`replay_tokens=B+1`，让更长的 prompt 在 B 处命中）。合成请求在下一步释放，释放前对"每个 key 都还有别的块持有"的块去掉 key（`uncache_duplicate_blocks`），避免 prompt 部分在 LRU 里占双份。原请求的 prompt 导出（M1 路径）照常进行，所以"生成部分失败、prompt 已提交"自然退化为只导出 prompt。

**保存策略（T8）**：全局 `UNIFIED_KV_STORE_GENERATED`（`0`/`1` 覆盖一切）> 请求标志 `ukv_store_generated`（toy proxy：chat 端点；带 `tools` 为 true；`thinking`/`enable_thinking` 为 false；否则 true；P、D 都带）> 启发式（prompt 以 `<｜Assistant｜></think>` 结尾）。

**补写（T10）**：两条路径共用"restore 里由 D 写新块"。① 生成导出中钉不住的 g0 prompt 页由 D 写。② 没有生成边界时，若 g0 prompt 页钉不住，建 `repair` 合成请求（prompt replay 边界，replay = prompt 长度），成功则替代原请求的导出；窗口组的 prompt 尾块丢失时无法补写（`repair_window_tail_lost`）。

#### 9.7.2 与原设计的偏离、执行中发现并修正的问题

1. **合成请求默认共享原请求的 prompt 页**（§3.4 第 2 条的设计；`UNIFIED_KV_STORE_EXPORT_SHARE=0` 改回复制）：prompt replay 边界以下的页留空，导出时以原请求为 co-owner 钉住它的块，只为 [PB, B) 分配新块；不需要 `require_free_cache_hits` 的例外（合成请求不走 cache lookup）。只要有 prompt 页钉不住，就退回复制，由 D 补写。最初默认是复制，改成共享的原因（§9.7.5）：复制每次 restore 都要再分配整个 prompt，调度器准备时间多一倍以上；在内存压力下，这些分配会把别的请求在 handoff 后释放、仍带 key 的 prompt 块挤掉（PR11 的 lookup 记录里第二轮多数是 group 0 第 0 页 `absent`）。代价是压力下有 2–3 个合成导出在派发时钉不住（页已被重新分配），复制为 0。另试过让合成请求直接接管 g0 块，结果原请求自己的导出因 g0 块被占而大量钉不住（PR9：46 个），已撤回。
2. **T10 的对象**是 g0 与 SWA 尾块（M1 PR3 的放弃原因），不是 C4A warm 页。
3. **异步调度**：D 侧原先用 `_unsupported` 拒绝 `num_output_placeholders > 0` 的请求，导致所有生成边界被丢掉（第一次端到端 m2_mt1 命中只到 prompt 边界）。改为对导出放行在途的最后一步（`in_flight_ok`），理由见 §9.7.1 D 侧第 2 条。
4. **partial 尾页**：handoff 原来只在 archive 开启时强制 partial 尾页 warm。restore-only 部署下尾页可能是冷页，D 写进去的生成 KV 被丢弃，合成请求在这一页没有来源（PR5：33 个生成导出中 31 个 unfilled，缺失页全部是 `prompt // 64` 那一页）。现在 store export 开启时同样强制（`UnifiedKVConfig.writable_prompt_tail`，scheduler 的 handoff 与 worker 的 permutation 共用）；修正后 PR6 33/33 填满。archive 与 store export 都关时的行为未改（§9.6）。
5. **合成请求的重复 key**：修正第 4 条后合成请求大量登记成功，复制出来的 prompt 页与原请求的块共享 key，释放后在 LRU 里占双份，压力下本地缓存抖动（PR6：多轮两轮本地命中都是 0）。释放前去掉重复 key 后恢复（PR7）。
6. **诊断**：restore 日志的 `export=<kind>:<B>:unfilled:<layer>:<page>:<row|source>` 给出第一个缺失页；`UKV export ... skipped: <原因>` 给出放弃原因。
7. P 侧 restore 准备时间（调度器线程）：复制版本 16K prompt 约 23 ms（每个 C4A 层 253 页的 bundle 分配 + 5,544 个 target），共享版本约 8 ms（66 个 target）。
8. **restore 计划的大小**（性能的主要来源，py-spy 定位，§9.7.5）。P 的 worker 主线程在 `get_finished` 里解码、校验 D 的 OFFER，这一步挡在 prefill 的步进路径上；M2 的计划比 M1 大一倍以上，worker 主线程在这里的时间从 2.6% 升到 8.3%。三处改动：
   - 计划只带 prompt 之后的生成 token，不带哈希链；P 用原请求 prompt 的链接着算生成部分（16K prompt：约 1.6 万个 token 与 4 千个哈希 → 几百个 token）。D 不再需要 hash fingerprint。
   - restore 不覆盖的多层 group（g0，41 层共用一张块表）的页只列一次，挂在第一层名下；计划的 `group_layers` 说明这一点，P 的 `_export_plan` 与 D 的 `_restore_writes` 按它映射（16K prompt：约 2,500 页 → 62 页）。
   - P 收到的计划只校验一次（原来 `from_wire` 与 `_validate_endpoint` 各一次）。

#### 9.7.3 代码改动

| 位置 | 改动 |
|---|---|
| `vllm/v1/unified_kv/config.py` | `store_export`（`UNIFIED_KV_STORE_EXPORT`，需要 `apc_restore`）、`store_generated`（`auto`/`0`/`1`）、`store_export_share`；`writable_prompt_tail` |
| `vllm/v1/unified_kv/c4a_permutation.py`、`nixl/base_scheduler.py`、`nixl/base_worker.py` | `finalize_warm_pages(writable_tail=...)`：archive 或 store export 时强制 partial 尾页 warm |
| `vllm/v1/core/single_type_kv_cache_manager.py` | `SlidingWindowManager.export_tail_alignment`：保留最新生成边界的窗口尾块 |
| `vllm/v1/core/kv_cache_coordinator.py` | consumer 开 store export 时设置尾块对齐；`pin_export_blocks(allow_missing, co_owner)`；`uncache_duplicate_blocks` |
| `vllm/v1/core/block_pool.py` | `uncache_if_duplicate`：每个 key 都有别的块持有时去掉这个块的 key（不发 removed 事件） |
| `vllm/v1/core/kv_cache_manager.py` | 上述两个方法的转发 |
| `vllm/v1/unified_kv/archive.py` | restore plan 可以带生成尾部（`token_ids` 只是 prompt 之后的 token，`block_hashes` 为空）；`group_layers` 与 `representatives()` |
| `vllm/v1/unified_kv/finalize.py` | `replay_tokens`、`co_owner` |
| `nixl/archive_scheduler.py` | D：`_export_fields`、`_stores_generated`、`_unsupported(in_flight_ok)`；P：`_prepare_export`、`_replay_mask`、`_drop_export`、`_commit_export`、`_free_synthetics`；事务的 `export` / `export_pins` |
| `nixl/archive_worker.py` | `_export_plan`（逐页选来源，返回第一个缺失页）、`_prepare` 合并复制与 restore 移动、`_slot_moves` 按 payload 分组、done 里的 `export_ok` / `export_missing`；`group_layers` 映射；收到的计划只校验一次 |
| `nixl/pull_scheduler.py`、`nixl/pull_worker.py` | P 声明 `ukv_export`；D 的 `_export_offer`（`group_layers` 里的 group 只列第一层） |
| `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py` | `ukv_store_generated` 请求标志 |

#### 9.7.4 测试

- `test_single_type_kv_cache_manager.py`：窗口尾块保留到最新生成边界、被取代时释放；没有超过 prompt 的边界时不保留。
- `test_archive.py`：restore plan 可以带生成尾部。
- `test_archive_worker.py`：合成请求的页分别来自 P 的引擎行、钉住的 P 块与 D；缺来源时整个不填并报告缺失页。
- `test_archive_scheduler.py`：D 在 restore 里带上生成边界（同步与异步调度两种计数）；标志 / 启发式 / 全局开关的优先级；只对声明 `ukv_export` 的 P 扩展；D offer 的页集合。
- `test_c4a_permutation_manager.py`（真实 producer KVCacheManager）：生成导出默认复制、释放时去掉重复 key、本地命中到 B；共享版本只为 [PB, B) 分配新块、导出经 co-owner 钉住；共享遇到钉不住的 prompt 页时退回复制；伪造的生成哈希链被拒绝；只有 prompt 时 repair 只在有页钉不住时启用。
- `test_block_pool_namespaces.py`：只有重复的副本被去掉 key，去掉后最先被复用。
- `test_config.py`：store export 让 partial 尾页可写。
- CPU 回归：`tests/v1/unified_kv`、`tests/v1/core`、Mooncake 与 Nixl unified 相关单测共 2,096 个通过；失败集合与基线完全相同（88 个原有失败）。

#### 9.7.5 端到端结果（8×H20，配置同 §9.5，store 走 RDMA；多轮与压力置换开，性能置换关，与 M1 对应的运行相同）

**多轮对话**（`multiturn_driver.py`；每段对话前后清空 store，第二轮前清空 P 本地缓存，所以第二轮的前缀只能来自 store；m2_v6 为最终代码）：

| prompt | 模式 | 第一轮 prompt / 生成 | 第二轮 store 命中 | M1 能到的（prompt 边界） | 回答边界 |
|---|---|---|---|---|---|
| 12K | chat | 12090 / 494 | **12544** | 12032 | 12544 |
| 12K | thinking | 12090 / 512 | 12032 | 12032 | 不保存 |
| 12K | tools | 12361 / 104 | 12288 | 12288 | 12288 |
| 32K | chat | 31354 / 467 | **31744** | 31232 | 31744 |
| 32K | thinking | 31354 / 512 | 31232 | 31232 | 不保存 |
| 32K | tools | 31625 / 512 | **32000** | 31488 | 32000 |
| 44K | chat | 44132 / 421 | **44544** | 44032 | 44544 |
| 44K | thinking | 44132 / 512 | 44032 | 44032 | 不保存 |
| 44K | tools | 44403 / 140 | 44288 | 44288 | 44288 |

chat 与 tools 的第二轮命中都等于回答边界（比 M1 多出回答长度，按 256 向下对齐；回答不足以跨过下一个边界时两者相同）；thinking 只到 prompt 边界。m2_v1、m2_v3b、m2_v4 结果相同。重算对照（再清空 store 后重发第二轮）的本地 / store 命中都是 0。第一次端到端（m2_mt1）命中只到 prompt 边界，原因是 §9.7.2 第 3 条。

**字节**：

- store 往返：m2_v1 / m2_v4 / m2_v6 各约 35.5 万次 get，全部与该 key 最近一次 put 的字节一致（包括合成请求写入的 key；store 在对话之间被清空，所以按时间匹配）。
- 页字节（m2_v2b，`UNIFIED_KV_PAGE_HASH=1` 与 `_ALL`）：第二轮从 store 加载、落在第一轮 prompt 内的页，与第一轮 prefill 安装的页逐字节一致：119,820 / 311,556 / 438,788 页，0 不同。哈希不同的只有第一轮 prompt 边界处的窗口尾块，第二轮命中在回答边界、不加载它们（行里是 null 块）。
- 生成部分由 D 的 decode 算出，与 P 的 prefill 不会逐字节一致（同一实例上，长度不同的两次 prefill 在第一个 chunk 之后的页本来就不同，thinking 对照里同样如此），只做精度比较。

**精度**（第二轮：store 命中 vs 同实例清空 store 后完整 prefill；首个不同 token 之前的 top-5 TV）：

| 运行 | 第二轮复用 | chat 首 token TV（12K/32K/44K） | tools 首 token TV |
|---|---|---|---|
| m2_v0（`UNIFIED_KV_STORE_GENERATED=0`） | 只有 prompt | 0.504 / 0.033 / 0.724 | 0.004 / 0.124 / 0.001 |
| m2_v1 | prompt + 回答 | 0.605 / 0.116 / 0.432 | — / 0.003 / 0.007 |
| m2_v4 | prompt + 回答 | 0.594 / 0.683 / 0.366 | 0.086 / 0.198 / 0.121 |
| m2_v6 | prompt + 回答 | 0.467 / 0.563 / 0.774 | 0.030 / 0.027 / 0.037 |

chat 第二轮首 token 是"I / The"的近似平局，只复用 prompt 也有同样幅度的 TV；复用 D 算出的回答 KV 没有测出额外偏移（每组 3 段对话，样本小）。

**导出率与内存压力**（PR3 的负载：`concurrency_driver.py` distinct 16×8K、multiturn 8×12K、abort 8×12K 各两轮，`UKV_P_BLOCKS=38000`，置换开；"有 store 前缀" = 合成请求或原请求至少一个导出成功）：

| 运行 | 代码 | 生成导出填满 | 有 store 前缀 | 多轮第二轮 P 本地命中 / 耗时 |
|---|---|---|---|---|
| PR3 | M1 | — | 31/56（55%） | 81,664 / 4.8 s |
| PR4 | M2 初版 | 3/33 | 34/56（61%） | 93,184 / 3.7 s |
| PR5 | + 缺失页诊断 | 2/33（31 个缺 partial 尾页） | 31/56（55%） | 58,624 / 6.5 s |
| PR6 | + 尾页 warm | 33/33 | 47/56（84%） | 0 / 8.7 s |
| PR7 | + 去重复 key | 33/33 | 49/56（88%） | 82,176 / 5.1 s |
| PR8 | 共享 | 33/33，2 个导出钉不住 | 47/56（84%） | 0 / 8.6 s |
| PR10 | 复制 | 33/33 | 46/56（82%） | 0 / 8.6 s |
| PR14、PR15 | 最终（共享 + 计划瘦身） | 33/33，各 3 个导出钉不住 | 47/56（84%） | 0 / 8.4–8.6 s |

剩下导不出的全部是"没有生成边界、prompt 边界的 SWA 尾块已被重新分配"（`repair_window_tail_lost`，7–9 个），D 无法补写（§9.6）。

**压力下第二轮的 P 本地命中**（这个负载里第二轮的 8 个请求要么命中整段 prompt，要么完全不中，下面记"命中的请求数 / 8"）：

| partial 尾页 | 运行（含 lookup 记录的标 *） | 第二轮命中 |
|---|---|---|
| 不强制 warm（M1；M2 修正前；M2 + `UKV_FORCE_TAIL_COLD=1`） | PR3、PR13*、PR4、PR5、PR17* | 7、5、8、5、5 |
| 强制 warm，替换最低分页（当前代码） | PR6、PR7、PR8、PR10、PR11*、PR12*、PR14、PR15、PR16* | 0、7、0、0、0、7、0、0、0 |
| 强制 warm，额外加一页（实验，`UKV_TAIL_WARM_ADD=1`） | PR18*、PR19 | 6、0 |

查到的：

- 不是"块正被占用"：第二轮的 lookup 里没有一次是 `busy`（被持有或被导出钉住）。全部是 `absent`：第一轮 prompt 的 g0、C4A 第 0 页或 prompt 边界的窗口尾块已经不在 P 的缓存里。
- 全有或全无来自级联：第二轮第一个到的请求只要不中，就做一次完整的 12K prefill，分配挤掉其余请求的前缀，后面的全部不中。
- 复制版本的整段 prompt 分配是一个来源（PR11 里多数是 g0 第 0 页被挤掉），共享版本去掉了它，但没有解决问题。
- 与"partial 尾页强制 warm"强相关（上表），与复制 / 共享、替换 / 额外无关。强制 warm 时 P 的 C4A permutation 统计也变了（同样 64 个请求：private pages 5,468 → 7,155、released blocks 2,005 → 2,635），但这更像是本地命中变少的结果而不是原因。具体是哪一步让第一轮的 prompt 块更早被挤掉，还没有定位；下一步需要记录每次驱逐的发起方（新分配，还是 D 的 writeback 让 P 去掉 key）。
- 结果对调度时序敏感：加 lookup 记录（多花几毫秒调度时间）就能改变个别运行的结局（PR12、PR18），所以单次运行的结论不可靠，上表每组都至少两次。

**性能**（`perf_driver.py` distinct：32 条不同的 16K prompt，并发 8，128 token；无复用，单次启动）：

| 启动 | 代码 | TTFT 均值 | TPOT 均值 / p90 | 吞吐 | restore 准备（调度器，中位数 / p90） |
|---|---|---|---|---|---|
| PB2 | store 关 | 12.52 s | 12.18 / 12.73 ms | 0.522 req/s | — |
| PA2 | M1 | 12.62 s | 11.89 / 12.34 ms | 0.520 req/s | 5.9 / 7.5 ms |
| PA9 | 当前代码，`UNIFIED_KV_STORE_EXPORT=0` | 12.63 s | 11.85 / 12.89 ms | 0.519 req/s | — |
| PA4 / PA7 | M2 复制 | 12.89 s | 12.21–12.23 ms | 0.508 req/s | 22.8 / 39.0 ms |
| PA5 / PA8 | M2 共享 | 12.81 s | 12.11 ms | 0.512 req/s | 12.5 / 18.5 ms |
| **PA11** | **最终（共享 + 计划瘦身）** | **12.75 s** | **11.77 / 12.78 ms** | **0.514 req/s** | — |

- PA9 与 PA2 相同：export 关时 M2 的代码没有开销。
- 最终代码相对 store 关：TTFT +1.9%、吞吐 −1.6%，TPOT 在 A/A 范围内，满足 2% 的目标；相对 M1：TTFT +1.0%、吞吐 −1.1%。
- 剖析（py-spy，200 Hz，P 的 EngineCore 与 TP0 worker 各 50 s）：EngineCore 上 M2 多出约 0.8 个百分点（archive 的 advance 与导出钉住）；worker 主线程上处理 D 的 OFFER 从 2.6% 升到 8.3%（`from_wire` + `validate` 占大头），是此前开销的主因，由 §9.7.2 第 8 条消除。
- 单请求 TTFT 与 M1 相同（store 命中 0.38 / 0.71 / 0.90 s，本地 0.33 / 0.57 / 0.72 s）。

#### 9.7.6 验收对照

| §5 M2 验收项 | 结果 |
|---|---|
| 多轮聊天、带工具：第二轮 P 侧命中比 M1 多出回答长度（对齐向下） | 达到（上表全部） |
| 不带工具的思考模式不保存生成部分 | 达到 |
| 内存压力下导出率接近 100% | 部分：55% → 82–88%；剩余为 SWA prompt 尾块丢失，D 无法补写。2026-10-20 改为稀疏窗口尾块后达到：99%（71/72，§9.11） |
| 字节核对 0 不同 | 达到（store 往返、加载页 vs 首次 prefill） |
| 精度在 A/A 内 | 与"只复用 prompt"同一噪声范围，样本小 |
| TPOT 不变；TTFT / 吞吐代价 2% 以内 | 达到：TTFT +1.9%、吞吐 −1.6%（相对 store 关，PA11） |
| 跨 TP | 未测（单机 8 卡限制，同 M1） |

未完成项与下一步：

1. 压力下下一轮的 P 本地命中（§9.7.5）：记录每次驱逐的发起方，查清强制 partial 尾页 warm 为什么让第一轮的 prompt 块更早被挤掉。在查清之前，这类部署需要在"生成内容可导出"（要求尾页 warm）与"压力下的本地多轮复用"之间取舍。
2. 导出率：P 在 handoff 后继续持有 prompt 边界的窗口尾块直到 restore（g0 / SWA 尾块是并发压力下放弃的全部来源），也会减少上一条里的驱逐。
3. partial 尾页：决定是否对所有部署强制 warm（§9.6）；做之前先解决第 1 条。

### 9.8 运行手册

| 脚本（`mooncake_store_20261019/`） | 用途 |
|---|---|
| `master.sh <log_dir> [pool] [tcp\|rdma] [device]` | 重启 master（:50051）与 pool owner（:50052）；会杀掉旧的二进制（`bin/` 下的入口会 exec 包目录里的真二进制） |
| `serve.sh`、`store_driver.py` | 非 unified 的单机基线（T0） |
| `run_pd.sh <name> <conserve> <apc> <permute> <restore> <store> [VAR=val...]` | unified P/D；store=1 时 P 用 MultiConnector、两端 `UNIFIED_KV_STORE_EXPORT=1`，必要时启动 store（RDMA）；`UKV_STORE_FRESH=1` 每次清空 store（store 跨启动保留，不清会让上一轮的 key 混进命中） |
| `multiturn_driver.py` | 两轮对话（chat / thinking / tools）：第一轮导出 → 清 P 本地缓存 → 第二轮从 store 命中；`UKV_MT_RECOMPUTE=1` 再清 store 重发第二轮作对照；`UKV_MT_ISOLATE=1` 每段对话后清 store |
| `analyze_multiturn.py <run>` | 第二轮命中 vs prompt / 回答边界、导出结果、store 往返（按时间匹配最近一次 put）、第二轮 store vs 重算的 TV |
| `export_driver.py` | miss → reset → store → local 四个阶段，记录本地/外部命中、TTFT、logprobs |
| `pressure_store_driver.py` | 内存压力：A、X 条填充、A |
| `combo_driver.py` | 一次启动里依次跑多个 driver |
| `analyze_export.py <run> [<base_run>]` | 命中表、导出/restore 统计、字节核对（可跨实例）、store 往返、TV |
| `bench_store_keys.py` | Mooncake 传输的离线微基准（TCP/RDMA、批大小、混合值大小） |
| `hooks/sitecustomize.py` | `UKV_MC_LAYOUT=1` 打印布局；`UKV_MC_SHA=<dir>` 记录 put/get 的 SHA（带时间戳）；`UKV_MC_RANKSHA=1` 各 rank 全量哈希；`UKV_LOOKUP_TRACE=1` / `light` 记录 P 本地 lookup 断在哪一页、为什么（`light` 只看三页，几乎不改变调度时序）；`UKV_EVICT_TRACE=1` 记录长请求的 replay key 被哪条路径、哪个请求去掉（`UKVWATCH` / `UKVEVICT` / `UKVFREE`，lookup 行带上对应的第一轮请求与它死掉的 key），`UKV_TRACE_MIN_TOKENS` 改长请求阈值（单测用）；`UKV_TAIL_TRACE=1`（配合 D 的 `UNIFIED_KV_MISS_TRACE_STEADY=1`）每个 trace 记录加 `tail_sel`：选中的 partial 尾页 decode 写入部分的压缩 id；实验开关 `UKV_FORCE_TAIL_COLD=1`（partial 尾页不强制 warm，即 §9.12 之前的默认；只作用于 score_topk）、`UKV_TAIL_WARM_ADD=1` |
| `analyze_tail.py <run>...` | `UKV_TAIL_TRACE` 运行的 partial 尾页陈旧读：尾页是否被 miss、从 P 读到 decode 写入项的步数（远端陈旧读）、换入后读到陈旧项的步数 |
| `../apc_restore_20261018/concurrency_driver.py` | 新增 `prefixseq:N:tokens:suffix`（同一文档 + 各自不同的后缀文档与问题，顺序发两轮，每行记自己的 P 本地命中）；`UKV_CC_SEQ_SETTLE_S`（顺序请求之间等待，让上一个请求的 P 块释放）、`UKV_CC_PREFIX_DOC_MIN`（共享文档取自至少这么长的文档，避开其他场景用的文档） |
| `analyze_evict.py <run>...` | `UKV_EVICT_TRACE` 运行的汇总：各轮命中、第二轮每个 lookup 对应的第一轮请求与死掉的 key、第一轮 replay key 按（时段、路径、发起方、key 类）的移除计数、释放时的空闲块 |
| `queue_*.sh` | 本轮的排队脚本（`queue_ev.sh`、`queue_ev2.sh` 是 §9.10 的 EV1–EV7，`queue_ev3.sh` 是 §9.11 的 EV8、m2_v8、EV9、PA12，`queue_tail_rt.sh` 是 §9.12–9.13 的 TREF / TAILC / TAILW / PBW / PBC / RT*，`queue_ps.sh`、`queue_ps2.sh`、`queue_rtdef.sh` 是 §9.13 的 PS* / PSb* / RTdef） |

注意：运行中不要原地编辑正在执行的 bash 脚本（bash 按偏移增量读取，M1b 第一次就因此作废）；启动前确认 shell 里没有残留的 `CUDA_VISIBLE_DEVICES`（MPS 守护进程会继承它，客户端只看到一张卡）；`PAGE_HASH_ALL` 会让 TTFT 数字失真，只用于字节核对（`UNIFIED_KV_PAGE_HASH=1` 与 `_ALL` 要同时开）。

### 9.9 当前进度与交接（2026-10-19 晚，下一个 session 从这里继续）

**提交**（全部在当前分支，未推送）：

| commit | 内容 |
|---|---|
| `33a2946a9a`、`8a95bfa0f7` | M1：finalize 导出、Mooncake `save_on_finalize`、实验与 §9.1–9.6 |
| `24062a9f41`、`585fbe9bff` | M2：D 侧窗口尾块保留、restore 尾部扩展与合成请求、保存策略、补写、partial 尾页强制 warm、去重复 key；实验与 §9.7 |
| `599b1a85ab`、`1b4b6975c9` | M2 性能：默认共享 prompt 页、计划只带生成 token、按 group 列页、只校验一次；本地复用问题的排查记录 |

工作区没有未提交的代码；运行目录（`mooncake_store_20261019/` 下的 `PR*`、`PA*`、`m2_*`）只在本地。GPU 空闲，没有在跑的任务；Mooncake master / pool owner 可能还在 :50051 / :50052（`run_pd.sh` 带 `UKV_STORE_FRESH=1` 会重启它们）。

**当前默认行为**（store=1 的 `run_pd.sh`）：两端 `UNIFIED_KV_STORE_EXPORT=1`；`UNIFIED_KV_STORE_GENERATED=auto`（proxy 标志 > 模板启发式）；`UNIFIED_KV_STORE_EXPORT_SHARE=1`（共享，钉不住时退回复制）；store export 开启时 partial 尾页在 warm 预算内强制 warm（`writable_prompt_tail`）；2026-10-20 起 store export 的 P 只在 replay 边界保留窗口尾块（`UNIFIED_KV_STORE_EXPORT_SPARSE_TAILS=1`，`VLLM_PREFIX_CACHE_RETENTION_INTERVAL` 设置时以它为准，§9.11）。（2026-10-20 再改：partial 尾页对所有部署都强制 warm，`writable_prompt_tail` 已删除，§9.12；store export 的 P 默认在 replay 边界之外每 4096 token 再保留一处窗口尾块，§9.13。）

**验收**：见 §9.7.6。达到：多轮 / 工具第二轮命中到回答边界、思考模式不保存生成部分、字节一致、精度在只复用 prompt 的噪声范围内、性能 2% 以内。未达到：压力下导出率 82–88%（不是接近 100%）、压力下第二轮的 P 本地复用、跨 TP。（2026-10-20：前两项已达到——导出率 99%、第二轮本地复用 8/8，§9.11；剩跨 TP。）

**下一步（按顺序）**：

1. ~~压力下第二轮 P 本地复用消失的根因~~：已查清（2026-10-20），见 §9.10。不是尾页强制 warm，而是 dense 窗口尾块保留把 LRU 灌满、prefill 的临时分配按 LRU 挤掉第一轮 handoff 时释放的尾块，再级联。后续步骤以 §9.10 末尾的列表为准。
2. **结构性修复候选**：P 在 handoff 后继续持有 prompt 边界的 g0 页与窗口尾块，直到 restore 结束（现在 handoff 后就释放，只留作可驱逐的缓存）。预期同时改善导出率（压力下放弃的 7–9 个全是 `repair_window_tail_lost`）和第 1 条的驱逐；代价是 P 的有效容量，需要量。（§9.10：稀疏保留下这类放弃已从 24–32 降到 3，是否还需要待定。）
3. partial 尾页是否对所有部署强制 warm（§9.6 的基础问题：不开 archive / store export 时，D 写进冷尾页的生成 KV 被丢弃）。§9.10 表明它与压力下的本地复用无关，可以按正确性单独决定。
4. 跨 TP 验证需要多于 8 卡的环境。

**复现**（在 `pd_dsv4_run/mooncake_store_20261019/` 下；`APC=../apc_restore_20261018`）：

```bash
# 多轮对话（正确性 + store 往返）
UKV_DRIVER=$PWD/multiturn_driver.py bash run_pd.sh <name> 1 1 1 1 1 UKV_STORE_FRESH=1 \
  UKV_MC_SHA=$PWD/<name>/sha "UKV_MT_LENGTHS=12000 32000 44000" "UKV_MT_MODES=chat thinking tools"
.venv/bin/python analyze_multiturn.py <name>        # 在仓库根目录用 ../../.venv/bin/python
# 并发 + 内存压力（导出率、第二轮本地复用）
UKV_DRIVER=$APC/concurrency_driver.py bash run_pd.sh <name> 1 1 1 1 1 UKV_STORE_FRESH=1 \
  UKV_P_BLOCKS=38000 "UKV_CC_SCENARIOS=distinct:16:8000 multiturn:8:12000 abort:8:12000"
# 性能（无复用，与 PA2/PB2/PA11 对比；置换关）
UKV_DRIVER=$PWD/combo_driver.py bash run_pd.sh <name> 1 1 0 1 1 UKV_STORE_FRESH=1 \
  "UKV_COMBO_DRIVERS=$APC/perf_driver.py $PWD/export_driver.py" UKV_PERF_OUT=$PWD/<name>/perf.jsonl \
  UKV_PERF_WORKLOADS=distinct:32:1:16000 UKV_PERF_CONCURRENCY=8 "UKV_EXPORT_LENGTHS=12000 32000 44000" UKV_EXPORT_WAIT_S=60
```

压力运行的汇总（导出覆盖率、第二轮命中）可以照 §9.7.5 的方式从 `prefill.log` 的 `status=committed ... reason=` 行与 `run.log` 的 `UKV_CC ... "summary": true` 行统计。

**踩过的坑**：store 跨启动保留，不清空会让上一轮的 key 混进命中（m2_mt2 的 thinking 32K）；启动中途不要改 `vllm/` 下的代码（engine 在启动时导入）；排队脚本里的 `wait_free` 等 3 分钟就放行，不能用来等一个还在跑的任务；单元测试 CPU 回归的失败基线是 `apc_restore_20261017/tools/cpu_regress_preexisting_failures.txt`（88 个）；单测要用 `regress.sh` 的环境（`UNIFIED_KV_CONSERVE_POOL=0 CUDA_VISIBLE_DEVICES=""`），否则 `test_native_allocator_skips_window_heads_and_hashes_only_after_done` 会因 "pool conservation requires UNIFIED_KV=1" 失败。

### 9.10 压力下本地复用消失的根因（2026-10-20，§9.9 第 1 条）

运行 EV1–EV7（`queue_ev.sh`、`queue_ev2.sh`）：PR3 的负载（distinct 16×8K、multiturn 8×12K、abort 8×12K，各两轮；EV5–EV7 末尾再加 shared 8×16K），`UKV_P_BLOCKS=38000`，置换开，`UKV_EVICT_TRACE=1` 加 `UKV_LOOKUP_TRACE=light`，汇总用 `analyze_evict.py`。

**原理**。LRU 前缀缓存里，一个空闲缓存块能活多久，取决于每次分配要从缓存里挖走多少块、以及缓存里排在它前面的块有多少。P 上两者都被滑动窗口类 group 放大了：

- **每个 prefill 步的临时需求很大**。P 的 chunk 是 8192 token；压缩器 state 组的块只有 4 / 8 token（group 32–37 块 4，38–41 块 8），一个 chunk 要 6×2048 + 4×1024 ≈ 16K 块，加上 SWA（10 组 × 128）和 C4A，一步约 20K 块，超过池子（38,000）的一半，步后大部分归还。EV2 中第一轮最后两个请求的一步把空闲块从 20,092 压到 536。
- **dense 保留把 LRU 灌满**。`VLLM_PREFIX_CACHE_RETENTION_INTERVAL` 未设时，每个 SWA / state 组在每个 256 边界都登记窗口尾块：一个 12K prompt 留下约 47 × 96 ≈ 4.5K 个带 key 的尾块，对多轮有用的只有 prompt 末尾那一组。空闲队列里的缓存块因此有 21–27K，未缓存的空闲块盖不住一步的临时需求，每个 prefill 步都要按 LRU 驱逐几千个最旧的缓存块。
- **handoff 时释放的块最先被挤掉**。第一轮的请求在 handoff 时就释放了 g0、SWA / state 尾块和 warm 的 C4A 页（只留 key），比它在 D 上结束早几秒（EV2：mt1#2 早 7 s）。同一轮后面请求的 prefill 步会把较早 handoff 的请求的这些块挤掉。

**移除路径**（只计"移除后这个 key 下已没有任何块"的 key）：

| 运行 | 保留 | 分配路径（`get_new_blocks` → `_maybe_evict_cached_block`） | writeback | 其他路径 |
|---|---|---|---|---|
| EV1–EV4、EV7 | dense | 167K–225K | 37K–42K | 0 |
| EV5、EV6 | 只留 replay 边界（`=0`） | 37K–53K | 40K–42K | 0 |

"其他路径"指 restore 的 copy source 失效、C4A regroup、去重复 key、quota、ring overflow（各运行均无 overflow）。writeback 去掉的是 D 换入页在 P 上的 home 槽位，由 restore 补回；第一轮请求的 replay key 只有 0–2 个死于 writeback。

**第一轮的 replay key 何时、被谁去掉**（每个请求监视 140 个 key：每个 full-attention 组的第 0 页与最后一页、每个窗口组在 prompt 边界的尾块）：

| 运行 | 尾页 | mt 第一轮命中 | 第二轮命中的请求 | D 上未结束时被第一轮其他请求的分配去掉 | 被第二轮 miss 的 prefill 去掉 |
|---|---|---|---|---|---|
| EV1 | warm | 23,040 | 8/8 | 0 | 0 |
| EV2 | cold | 0 | 0/8 | 251 | 686 |
| EV3 | warm | 14,848 | 7/8 | 33 | 0 |
| EV4 | cold | 0 | 0/8 | 230 | 686 |

（另有 writeback 去掉的 C4A key：EV2 2 个、EV4 2 个。）

- EV2：mt1#2、#0、#3、#1（最早 handoff 的四个）的 251 个 key（state 168、C4A 41、SWA 40、g0 2）都在同一个 0.1 s 窗口内被 mt1#6、#7 的 prefill 分配去掉，释放时分别只剩 9 / 44 / 124 / 132 个。
- 第二轮先到的 mt2#1、#2、#3 对应的第一轮前缀已不完整，miss；它们的整段 12K prefill 把空闲块压到约 6.5K，挤掉 mt1#4–#7 释放时还完整的全部 key，之后的 5 个请求也 miss。
- EV3：只有 mt1#2 丢了 33 个窗口尾 key，mt2#2 miss，但其余 7 个在同一秒内 lookup、赶在 miss 的分配之前，全部命中。

**跨运行规律**：21 次 dense 运行（§9.7.5 的 PR3–PR19 加 EV1–EV4、EV7）里，第一轮命中与第二轮命中完全对应：第一轮为 0 的 10 次，第二轮都是 0；第一轮 > 0 的 11 次，第二轮为 58K–94K。第一轮的命中来自 distinct 轮留下的、同一文档前 8K 的前缀；它命中得越多，第一轮的 prefill 步越少，较早 handoff 的请求的尾块就越能活过这一轮。第一轮能否命中，又是同一机制在 distinct 轮上的结果。

**尾页强制 warm 不是原因**：带追踪的四次里 warm 为 8/8、7/8，cold 为 0/8、0/8，与 §9.7.5 的相关性相反；全部 21 次里第一轮有命中的比例 warm 5/12、cold 5/7，样本内不显著。之前的相关性来自小样本与时序（追踪本身也会改变时序）。

**验证：只保留 replay 边界的窗口尾块**（`VLLM_PREFIX_CACHE_RETENTION_INTERVAL=0`，尾页 warm，其余同 EV7）：

| 运行 | 保留 | distinct 第二轮 | mt 第一轮 | mt 第二轮 | abort 第二轮 | shared 一 / 二轮 | 最大缓存块 | 原请求导出放弃 |
|---|---|---|---|---|---|---|---|---|
| EV7 | dense | 0（14.9 s） | 14,080（9.9 s） | 59,136（6.3 s） | 23,296 | 0 / 31,232 | 23.0K | 32 |
| EV5 | 0 | 84,736（6.5 s） | 60,928（6.6 s） | 93,184（3.7 s） | 35,328 | 0 / 31,232 | 8.3K | 3 |
| EV6 | 0 | 39,168（6.9 s） | 60,928（6.6 s） | 93,184（3.8 s） | 11,520 | 0 / 31,232 | 8.8K | 3 |

- 第一轮 replay key 在 D 上未结束时被去掉的个数：dense 33–252，稀疏 0；第二轮 8/8 命中。distinct 第二轮（重发同样的 16 条）在所有 dense 运行里都是 0，稀疏下为 39K–85K。
- 原请求的 Mooncake 导出放弃从 24–32 降到 3（压力下 g0 / SWA 尾块钉不住的那一类）。
- shared（同一文档的 8 个问题并发）两种保留结果相同：并发到达时谁都来不及命中别人的中间边界。顺序到达的共享文档负载会损失中间边界命中，本测试没有覆盖。

**稀疏保留暴露的问题：生成导出在 B 处没有窗口尾块**。生成导出的合成请求的 prompt 就是 prompt + 生成到 B（长度恰好是 B，B 是 256 的倍数）；稀疏保留把 replay 尾块放在 `(num_prompt_tokens − 1) // 256 × 256 = B − 256`，B 处的窗口尾块不登记。EV5 / EV6 的 49 个生成导出在 restore 里全部填满，但 Mooncake 钉住时 47–49 个报 `unpinnable_page:group=22`；第二轮本地也只命中到 prompt 边界（mt2#5 11,264、mt2#7 11,776；dense 的 EV1 是回答边界 11,520 / 12,032）。普通请求的 prompt 恰好是 256 倍数时也一样：后续扩展这个 prompt 的请求命中不到它的末尾。修法：稀疏保留的 replay 尾块在 `num_prompt_tokens % 256 == 0` 时同时保留 `num_prompt_tokens` 处的一组（`SlidingWindowManager` 与 `MambaManager` 的 `reachable_block_mask`）。

**下一步**（替代 §9.9 的第 1–3 条）：

1. ~~修上面的 B 处尾块，再把 store export 部署的默认保留改为稀疏，重跑 EV5 的负载~~：已完成（2026-10-20），见 §9.11，三项验收都达到。
2. 量稀疏保留的代价：顺序到达的共享文档负载（需要给 driver 加场景）、无复用负载的 TTFT / 吞吐（`perf_driver.py`，与 PA11 对照）。（无复用负载已量：PA12 与 PA11 在噪声内，§9.11；顺序共享文档未量。）
3. §9.9 第 2 条（P 在 handoff 后持有边界尾块直到 restore）是否还需要，等第 1 条的结果再定。（§9.11：同一负载下 72 个请求只有 1 个导不出、第一轮 replay key 不再被分配路径去掉，暂不需要。）
4. partial 尾页是否对所有部署强制 warm，与压力下的本地复用无关，可以按 §9.6 的正确性问题单独决定。（已改为强制，§9.12。）

### 9.11 稀疏窗口尾块成为 store export 的默认（2026-10-20）

**原理**。稀疏保留（只在 replay 边界登记窗口尾块）里，"replay 边界"原来只有一个：`(num_prompt_tokens − 1)` 向下对齐，即同一 prompt 精确重放能命中的位置。prompt 恰好落在对齐边界上时，另一个有用的位置——prompt 末尾，下一轮扩展这个 prompt 时命中的位置——就没有尾块。普通请求很少恰好落在边界上，但生成导出的合成请求总是（它的 prompt 是原 prompt + 生成到 B），所以 §9.10 里稀疏保留让生成导出全部钉不住。修法是 prompt 落在边界上时两处都保留（多一组尾块）。

**代码**：

| 位置 | 改动 |
|---|---|
| `vllm/v1/core/single_type_kv_cache_manager.py` | `SlidingWindowManager` 与 `MambaManager` 的 `reachable_block_mask`：稀疏保留时，replay 边界取 `{(P − 1) // A × A, P // A × A}` 两处 |
| `vllm/v1/unified_kv/config.py` | `store_export_sparse_tails`（`UNIFIED_KV_STORE_EXPORT_SPARSE_TAILS`，默认开）；`default_prefix_cache_retention_interval`：producer APC + store export + 该开关时为 `0`，否则 `None`（dense） |
| `vllm/v1/core/kv_cache_coordinator.py`、`mooncake/store/coordinator.py` | `VLLM_PREFIX_CACHE_RETENTION_INTERVAL` 未设时用上面的默认，两处取值一致 |

D 不受影响（没有 producer APC）。不开 store export 的 unified KV producer 仍是 dense，虽然 §9.10 的机制同样适用于它们；要用稀疏需显式设 `VLLM_PREFIX_CACHE_RETENTION_INTERVAL=0`。

**测试**：`test_prefix_caching.py` 三个稀疏保留用例的期望改为同时保留 prompt 末尾（prompt 恰好落在边界上），并加"扩展这个 prompt 的请求命中到末尾"的断言；`test_mamba_reachable_block_mask_sparsifies_retention` 加不落在边界上时不变的断言；新增 `test_store_export_producer_defaults_to_replay_boundary_tails`（默认 0、开关关掉为 dense、不开 store export 为 dense、显式值优先）与 `test_config.py::test_store_export_producer_defaults_to_sparse_window_tails`。CPU 回归（`regress.sh`，`tests/v1/unified_kv` + `tests/v1/core`）：1,961 通过，失败集合与基线完全相同（88 个）。

**端到端**（EV8、EV9 = EV5 的负载、不设任何保留变量；m2_v8 = m2_v7；PA12 = PA11）：

| 运行 | 保留 | distinct 第二轮 | mt 第一轮 | mt 第二轮 | 第二轮在回答边界命中 | 最大缓存块 | 原请求 / 生成导出放弃 | 有 store 前缀 |
|---|---|---|---|---|---|---|---|---|
| EV7 | dense | 0 | 14,080 | 59,136 | — | 23.0K | 32 / 7 | 56/72（78%） |
| EV5、EV6 | `=0`，未修 | 39K–85K | 60,928 | 93,184 | 否（停在 prompt 边界） | 8.3–8.8K | 3 / 47–49 | 69/72（96%） |
| EV8 | 默认（修后） | 76,800 | 60,928 | 93,696 | 是（同 dense 的 EV1） | 10.2K | 4 / 0 | 71/72（99%） |
| EV9 | 默认（修后） | 39,680 | 52,992 | 93,696 | 是 | 9.3K | 3 / 1 | 71/72（99%） |

- 第一轮 replay key 在 D 上未结束时被分配路径去掉的个数：EV8、EV9 都是 0（dense 下 0–251）。分配路径去掉的 key 总数 42K–60K（dense 167K–225K）。
- EV9 唯一放弃的生成导出是 `group=1`（C4A 页在派发前被重新分配，§9.7.2 第 1 条已知的共享版本情况），不是窗口尾块。
- "有 store 前缀"按 §9.7.5 的口径（原请求或合成请求至少一个导出成功）；EV1–EV4（dense，无 shared 轮）为 50–82%。
- m2_v8：chat / tools 第二轮 store 命中都到回答边界，thinking 只到 prompt 边界，与 m2_v7 相同；导出 0 放弃；store 往返 354,676 次 get 与最近一次 put 全部一致。32K tools 的命中 31,744 高于 driver 估的回答边界 31,488：driver 按"最后一个生成 token 没算 KV"估（`p1 + gen − 1`），而异步调度下在途的最后一步把它算了（§9.7.1 D 侧第 2 条），`p1 + gen = 31,744` 正好落在边界上，正是这次修的情况；store 命中要求 token 哈希链一致，首 token TV 0.002。
- 性能（PA12 vs PA11，单次启动）：TTFT 12.80 / 12.75 s，TPOT 11.86 / 11.77 ms，吞吐 0.513 / 0.514 req/s，在噪声内；相对 store 关（PB2）TTFT +2.2%、吞吐 −1.7%（PA11 为 +1.9% / −1.6%）。单请求 store 命中 0.41 / 0.72 / 0.90 s、本地命中 0.32 / 0.57 / 0.72 s，与 PA11 相同。

**下一步**：

1. ~~顺序到达的共享文档负载~~：已量（2026-10-20），默认改为每 4096 token 一处窗口尾块，§9.13。
2. 不开 store export 的 unified KV producer 是否也默认稀疏（§9.10 的机制与 store export 无关）。
3. ~~partial 尾页是否对所有部署强制 warm~~：已改为强制（2026-10-20），§9.12。
4. 跨 TP 验证需要多于 8 卡的环境。

### 9.12 partial 尾页对所有部署强制 warm（2026-10-20）

**原理**。部分驻留下，D 只持有 warm 页，冷页的行表项是远端哨兵。decode 往一个页里追加写时，若这一页是冷的，写入落到负 slot 被丢弃；之后读这些位置只能从 P 取，而 P 从来没有这些字节（它们只在 D 上被算过）。prompt 最后一页不满时，decode 的前几十个 token 正好写进这一页，所以它是否 warm 决定了这些位置的 KV 是否存在。D 的 native LRU 一直保护最后一个 prompt 页不被换出（`protected_tail_page`），但保护只对已驻留的页有效；冷页的读走每步的远端读，不会把页换入，所以这个洞从 handoff 起一直存在。

原来只在 archive 或 store export 开启时强制这一页 warm（它们要读回这些字节）；其余部署（restore-only、纯 conserve、非 conserve 的部分驻留）由 score_topk 决定，而 prompt 刚越过页边界时这一页只有很少的 prompt 项、分数低，恰恰最容易是冷的，同时 decode 写入的项最多。

**实验**（restore-only 部署：conserve + APC + 置换 + restore，不开 store；`accuracy_driver.py`，8 个 prompt 各两次、384 token；D 开 `UNIFIED_KV_MISS_TRACE_STEADY=1`、trace 层 2/16/42、`UKV_TAIL_TRACE=1`，`analyze_tail.py`）：TREF 所有页 warm（`UNIFIED_KV_RESIDENT_PAGE_RATIO=1.0`，参照）；TAILC 尾页不强制（`UKV_FORCE_TAIL_COLD=1`，即原来的默认）；TAILW 强制（新默认）。

| 运行 | 尾页被 miss 的（请求, 层, rank） | 其中的 decode 步 | 从 P 读到 decode 写入项的步 |
|---|---|---|---|
| TREF | 0 / 204 | — | 0 |
| TAILC | 32 / 204 | 12,288 | 12,088 |
| TAILW | 0 / 204 | — | 0 |

- 三次运行里约 97% 的 decode 步都选中了尾页的 decode 写入项（最近的压缩位置几乎总在 top-k 里），所以只要尾页是冷的，陈旧读几乎每步都发生。
- TAILC 中受影响的是 16K、28K 两个 prompt（各两次）：尾页的 prompt 项只有 4 / 2 个（压缩后 4,020 % 16、7,010 % 16），decode 写入 12 / 14 个；层 2、16 在 4 个 rank 上都是冷的，层 42 不是。每一步都 miss（384/384），从未换入。12K prompt 的尾页有 15 个 prompt 项，本来就 warm。
- 输出（与 TREF 比，首个不同 token / 之前的 top-5 TV 均值）：受影响的 4 个 decode，TAILC 为 4 / 0.136、27 / 0.100、4 / 0.165、5 / 0.213，TAILW 为 25 / 0.029、124 / 0.027、12 / 0.053、3 / 0.027（TV 均值 0.154 vs 0.034）；16K 第一次的答案 TREF / TAILW 为 D，TAILC 没有给出答案。其余 12 个 decode 两者都在跨实例噪声内（跨实例输出本来就在几十个 token 内分叉）。

**性能**（restore-only，置换关，`perf_driver.py` distinct 32×16K、并发 8，同 PB2；单次启动）：

| 运行 | 尾页 | TTFT | TPOT 均值 / p90 | 吞吐 |
|---|---|---|---|---|
| PB、PB2 | 旧代码（不强制） | 12.52–12.54 s | 11.87–12.18 / 12.48–12.73 ms | 0.522–0.523 req/s |
| PBC | 不强制 | 12.54 s | 11.89 / 12.62 ms | 0.522 req/s |
| PBW | 强制 | 12.54 s | 11.68 / 12.13 ms | 0.523 req/s |

在 A/A 范围内。单请求 TTFT 也相同，只有 PBW 的 32K 本地命中一次是 0.67 s（其余三次约 0.51 s），单样本。

**代码**：`finalize_warm_pages` 去掉 `writable_tail` 参数，partial 尾页一律强制 warm（替换分数最低的页，预算不变）；`ProducerLayerGeometry.finalize_partial_warm_pages`、`base_scheduler._finalize_producer_warm_pages`、`base_worker` 的置换路径不再传它；删除 `UnifiedKVConfig.writable_prompt_tail`。测试：`test_c4a_permutation.py` 的 legacy 对照去掉 archive 参数、尾页规则无条件；`test_archive_integration.py` 中 archive 关闭的用例改为同样强制（改名 `test_handoff_keeps_partial_prompt_tail_warm_within_budget`）；删除 `test_config.py` 中 `writable_prompt_tail` 的用例。

顺带修了 D 侧稳态 miss trace 的一个问题：`flashmla.py` 里另一个 trace（`UNIFIED_KV_MISS_TRACE`）的按层步数字典与 `UNIFIED_KV_MISS_TRACE_STEPS` 的解析结果同名（`_MISS_TRACE_STEPS`），后者在 import 时被覆盖成空字典，`UNIFIED_KV_MISS_TRACE_STEADY=1` 从此只写 armed 事件、不记录任何步（8ef40c3be4 起）。字典改名为 `_MISS_TRACE_LAYER_STEPS`。

### 9.13 窗口尾块默认每 4096 token 一处（2026-10-20）

**原理**。稀疏保留只在 replay 边界登记窗口尾块时，一个请求只能在别的请求的 prompt 末尾（对齐后）命中。几个请求共享一段前缀、之后各不相同（同一文档不同问题、同一 system prompt 加不同输入）时，命中点在前一个请求的中间边界上，没有尾块就整段不中。每 I 个 token 留一处尾块，最多少命中 I − 1 个 token（平均约 I/2），代价是每个 prompt 多 L/I 组尾块（DSV4 每组约 96 块）；dense（I = 256）是这个区间的另一端，§9.10 已说明它在压力下的问题。

**顺序共享前缀**（`prefixseq:6:<tokens>:3000`：同一文档（取自至少 36K token 的文档、截到 tokens）加各自不同的 3K 文档与问题，顺序发两轮，请求之间等 6 s；不加内存压力，store export 部署）：

| 共享前缀 | dense | `=0` | 2048 | 4096 |
|---|---|---|---|---|
| 12,339 token（PS*） | 12,288 | 0 | 12,288 | 12,288 |
| 14,958 token（PSb*） | 14,848 | 未跑（同一机制，应为 0） | 14,336 | 12,288 |

表中是第一轮第 2–6 个请求的 P 本地命中（5 个请求都相同）；第一个请求 0，第二轮每个请求都命中到自己的 replay 边界（四种设置相同）。12,339 正好越过 12,288（2048 与 4096 的倍数），所以三种粗粒度相同；14,958 处 2048 少 512、4096 少 2,560 token。

第一次放在压力负载末尾的 `prefixseq` 不可用：共享文档与 multiturn / abort 用的是同一篇，第一个请求就命中了 abort 轮留下的 replay 边界；请求之间没有等待，上一个请求在 P 上的块还没释放（restore 之后才释放），P 只允许命中空闲块，第二、三个请求在所有设置下都是 0。上表的运行加了等待、换了文档。

**内存压力**（PR3 负载 + 末尾 `prefixseq:6:12000:3000`，置换开，`UKV_EVICT_TRACE`；RTdef 用 EV8 的场景列表、不设任何保留变量，即新默认）：

| 运行 | 保留 | distinct 第二轮 | mt 第一轮 | mt 第二轮 | 有 store 前缀 | 原请求 / 生成导出放弃 | 最大缓存块 |
|---|---|---|---|---|---|---|---|
| RTD | dense | 0 | 0 | 0（0/8） | 56/68 | 28 / 3 | 27.5K |
| RT0 | `=0` | 84,736 | 60,928 | 93,696（8/8） | 67/68 | 3 / 1 | 13.4K |
| RT2048 | 2048 | 15,872 | 29,440 | 93,696（8/8） | 58/68 | 22 / 4 | 15.5K |
| RT4096 | 4096 | 69,120 | 60,928 | 93,696（8/8） | 66/68 | 5 / 1 | 16.2K |
| RTdef | 默认（4096） | 53,760 | 60,928 | 93,696（8/8） | 71/72 | 5 / 0 | 10.0K |

- 所有稀疏设置下第一轮 replay key 都没有被分配路径在 D 结束前去掉，第二轮 8/8 都命中到回答边界（RTdef 与 EV8 逐请求相同）。
- 2048 的原请求导出放弃 22 个，全部在 distinct 的两轮（16×8K 并发，约 128K token，超过 P 的约 100K）：一个 8K prompt 多 3 组尾块（约 290 块），16 个并发请求多约 4.6K 个缓存块，又开始挤掉 handoff 时释放的边界尾块；`=0` 的 6 次运行（EV5、EV6、EV8、EV9、RT0）都是 3–5 个，所以这是 2048 的真实代价，不是波动。4096 与 `=0` 相当。
- distinct 第二轮与 mt 第一轮在稀疏设置下本来就波动大（`=0` 的运行里 39K–85K、53K–61K）。

**决定**：store export 的 P 默认每 4096 token 一处窗口尾块（加 replay 边界）。共享前缀最多少命中 4,095 token；压力下与只留 replay 边界相当，而 2048 在最重的并发突发下导出覆盖明显下降。`VLLM_PREFIX_CACHE_RETENTION_INTERVAL` 仍可覆盖（`0` 只留 replay 边界，`2048` 等更细），`UNIFIED_KV_STORE_EXPORT_SPARSE_TAILS=0` 回到 dense。

**代码**：`config.STORE_EXPORT_TAIL_INTERVAL = 4096`；`default_prefix_cache_retention_interval(config, scheduler_block_size)` 返回它，不是 `scheduler_block_size` 的倍数时退回 `0`；核心与 Mooncake 两处 coordinator 传入各自的 `scheduler_block_size`。测试：默认 4096、块大小不整除时为 0、开关关掉为 dense、显式值（含 `0`）优先。

**CPU 回归**（`regress.sh`，含 §9.12 与本节的改动）：1,956 通过，失败集合与基线完全相同（88 个）；比 §9.11 少的 5 个是删掉 / 合并的尾页用例减去新增的默认值用例。

**下一步**：

1. 不开 store export 的 unified KV producer 是否也默认稀疏（§9.10 的机制与 store export 无关；这类部署在压力下同样会丢 handoff 时释放的边界尾块）。
2. 跨 TP 验证需要多于 8 卡的环境。
3. AgentX 导出覆盖与复用：见 §9.14（环溢出与行 arena 已修；60 s restore 超时在修后变为净收益）。

### 9.14 AgentX p128：导出覆盖与复用率（2026-10-21）

报告：`pd_dsv4_run/mooncake_store_20261019/agentx_store_p128_report.html`（`runs/sweep_store_20261020_1152`、`runs/sweep_store1t_t60_20261020_1802`）。结论是 store 收益确定、容量不是瓶颈（0 淘汰），复用 79.4% 对上 baseline 93% 的缺口主要是导出覆盖约 43%，并指向"P 在 handoff 后持有 g0 / 窗口尾块直到 restore"或修 T10 repair。

**实测拆解（256 GB、restore 超时 10 s）**：prepare 时 301 次 `repair_window_tail_lost`，commit 时 208 次 `unpinnable_page:group=0`；二者高度重合。成功导出的 restore 中位耗时 2.5 s，失败的 4.5 s。但整档还有 **56 次 producer APC 驱逐环溢出**，合计清空约 1.44 M 个缓存块（第一次就清了 233,777）；store 关的同负载 0 次溢出。溢出后 60 s 窗口内 skip:ok ≈ 154:16，溢出是导出失败的主因，不是"慢 restore 自然挤掉 g0"本身。

**原理**。consumer writeback 覆写 P 上某一层的槽位后，必须精确作废该 `(group, block)` 的前缀键。引擎把事件写进每 rank 一个有界环，P 的 worker 每步 drain；环满则丢弃通知、调度器只能整池清空。默认容量 2^18：每步最多约 24 × 300 条 writeback，AgentX 下 P 一步可到数秒，环被灌满。清空后 handoff 时释放的 g0 / 窗口尾块立刻失去 key，restore 提交时钉不住 → 整请求不导出。扩 store 到 1 TB、超时到 60 s 无效：溢出照旧，超时只把失败从 restore 挪到钉页。

第二道天花板：行元数据 arena 默认 64 MiB。256K 上下文下一 chunk ≈ 4096 页 × 21 层 × 8 B ≈ 688 KiB，只能装约 97 个已安装请求。环修后 D 并发升高，arena 先满（`row metadata arena is full with 97 live request chunks`），EngineCore 崩溃。

**改动**（未提交；AgentX 用冻结树 `trees/headring` = `headfix` + `ring_fix.diff`）：

| 位置 | 改动 |
|---|---|
| `vllm/v1/unified_kv/config.py` | `swapped_ring_capacity`（`UNIFIED_KV_SWAPPED_RING_CAPACITY`，默认 2^23）；`row_metadata_max_bytes` 默认 `None`（按请求表整份分配，0=不封顶，显式值仍可用） |
| `vllm/v1/unified_kv/peer_fetch.py` | 环按配置分配；drain 向量化（`.cpu()` + nonzero 找洞）；积压日志；`row_metadata_arena_bytes()` |
| `nixl/peer_fetch_negotiation.py` | 每 host drain 后对原始 entry 去重再解码 |
| 测试 | `test_swapped_ring_capacity_*`、`test_row_metadata_cap_*`、`test_drain_takes_a_wrapped_backlog_*`、`test_negotiator_evicts_each_overwritten_slot_once` |

环默认 8,388,608 条 / rank（约 32 MiB int32）；256 × 4096 × 21 × 8 ≈ 168 MiB 的 arena。环境变量可覆盖。

**端到端**（同 AgentX p128、`ukv-store`、256 GB RDMA store、`VLLM_PREFIX_CACHE_RETENTION_INTERVAL=4096`；`headring`）：

| 运行 | 溢出 / fatal | 成功导出 | 钉不住 | restore 失败 | 复用（本地+store） | 重算 | 因未导出多算 | 吞吐 tok/s | TTFT 均值 |
|---|---|---|---|---|---|---|---|---|---|
| 报告 store 开（10 s） | 56 / 0 | 250 | 210 | 128 | 79.4%（5.1+74.2） | 20.6% | 5.7% | 182.4 | 293 s |
| 报告 1 TB + 60 s | 90 / 0 | 232 | 304 | 0 | 79.5% | 20.5% | 5.5% | 164.0 | 355 s |
| 只修环（10 s，中途 arena 崩） | 0 / 1 | 388 | 29 | 192 | 82.8%（34.3+48.5） | 17.2% | 2.8% | — | — |
| 环 + arena（10 s）`sweep_ringarena_*` | 0 / 0 | 449 | 22 | 194 | **83.8%**（42.9+40.9） | **16.2%** | **2.6%** | **210.4** | **233 s** |
| 环 + arena（60 s）`sweep_ringarena_t60_*` | 0 / 0 | 532 | 146 | **0** | **86.6%**（36.3+50.3） | **13.4%** | **0.7%** | **214.1** | **219 s** |

- 环积压峰值 0.71 M（10 s）/ 1.37 M（60 s）/ 1.07 M（只修环），是旧容量 262,144 的 2.7–5.2 倍，新容量 8.39 M 下最高用到约 16%，从未溢出；行 arena 实测 `row_metadata_max_bytes=176160768`。60 s 档 P 的 KV 占用峰值 78.6%（10 s 档 46.6%）：长 restore 让请求在 P 上停留更久。
- 60 s 钉不住变多（长 restore 仍会挤掉 g0），但 restore 全部提交，总导出与复用都更好；报告里"放宽超时没用"是溢出掩盖后的结论，修后不成立。
- 本地命中从 5% 回到 36–43%：不再被周期性整池清空。store 命中占比下降是本地能留住前缀，不是 store 变差。
- 相对报告 store 开：吞吐 +15–17%，TTFT −20–25%，完成请求 462 → 534 / 547。相对 store 关仍是约 ×2.3 吞吐。
- 与每轮都导出成功的理论上限（约 91.5%）还差约 5 个点；60 s 下因未导出多算只剩 0.7%，其余主要是新增内容与未归因口径。

**CPU 回归**：最终代码跑全量 `regress.sh`：1,962 通过，86 失败 + 2 错误，与基线的 88 个完全相同；`tests/kernels/test_unified_kv_peer_fetch.py -k "swapped or ring"`（GPU）5 通过。ruff 对改动文件通过。完整报告：`pd_dsv4_run/mooncake_store_20261019/agentx_ring_fix_report.html`（`scripts/render_ring_report.py` 生成）。

**决定**：

1. 默认 `UNIFIED_KV_SWAPPED_RING_CAPACITY=2^23`、`UNIFIED_KV_ROW_METADATA_MAX_BYTES` 未设时按请求表整份分配。
2. AgentX 这类过载 + 长 restore 负载上，restore 超时 60 s 优于 10 s（导出与复用都更好）；引擎默认仍 10 s，由部署覆盖。
3. §9.9 第 2 条（handoff 后持有边界页直到 restore）在 AgentX 上暂不优先：修环 + arena + 60 s 后未导出损失已到 0.7%。若要逼近 91.5% 上限，再考虑持有或加强 repair。

**下一步**：

1. 人工 review 后提交环与 arena 改动（含 bundle 联合解析若尚未提交）。
2. ~~把 §9.14 的结果写成 HTML 报告~~：已完成，`agentx_ring_fix_report.html`。
3. 不开 store export 的 producer 是否默认稀疏；跨 TP 验证（同前）。

### 9.15 handoff 时导出完整 prompt，绑定确认闸门（2026-10-24）

计划：`pd_dsv4_run/PLAN_store_export_at_handoff.md`；结果摘要与下一步：`pd_dsv4_run/REPORT_store_export_at_handoff.md`。§9.14 之后剩下的缺口是导出覆盖率（headsr3：66%，197/232 次放弃是 g0 页在 decode 期间被淘汰）。prompt KV 在 prefill 结束时就已确定，store 按前缀内容哈希建 key，所以可以在 handoff 时就导出；唯一的风险是导出从物理块异步读取，而守恒池的 swap 会把另一个逻辑页写回同一个 P 块（冷 CSA 页是唯一的写回落点），store 无作废通道。D 拿到 `OWNER_BOUND` 之前不发 fetch、不 swap、不写回，所以 P 在本 rank 的这次写入读完之前不确认绑定即可保证快照是 prefill 的原始字节。

**改动**（未提交；AgentX 用冻结树 `trees/headho` = `headsr` + `headho/handoff_export.diff`，17 个文件）：

| 位置 | 改动 |
|---|---|
| `vllm/v1/unified_kv/config.py` | `store_export_at_handoff`（`UNIFIED_KV_STORE_EXPORT_AT_HANDOFF`，默认 0；producer 上要求 `STORE_EXPORT`、`PRODUCER_APC`、守恒池、peer fetch，与 `PRODUCER_C4A_PERMUTE` 互斥，fail-closed；consumer 上惰性）、`store_export_tail_segments`（原 `os.environ`，默认 2，≥ −1）、`store_export_gate_expect_timeout_s`（默认 60，须在 (0, 300)） |
| `vllm/v1/unified_kv/export_gate.py`（新） | 进程内闸门 `EXPECTED → IN_FLIGHT → RELEASED`：negotiator 侧 `hold / may_bind / forget`（按 prefill_request_id），Mooncake 发送线程侧 `start / finish`（按 request_id）；只有 EXPECTED 有保险丝，超时放行后 `start()` 拒绝；IN_FLIGHT > 30 s 打 error 不放行；放行时记 `UKV handoff export gate released: request=%d waited_s=%.3f`；`UKV_INJECT_HANDOFF_GATE_OFF=1`（负对照） |
| `vllm/v1/unified_kv/finalize.py` | `UnifiedKVHandoffPrefix`（与 `UnifiedKVFinalizedPrefix.pin` 共用钉页 helper） |
| `vllm/v1/core/sched/scheduler.py` | `_free_request`：连接器延迟释放、状态 `LENGTH_CAPPED / STOPPED`、有 producer handoff 时 `on_unified_kv_handoff`，排队成功再 `hold_peer_fetch_binding`（与页表同一次 `_free_request` 入队） |
| `vllm/v1/engine/core.py`、`vllm/v1/worker/gpu_worker.py` | eager 推送：`apply_peer_fetch_installs_now(installs, removals, export_holds)`，随后 `submit_handoff_exports_now(exports)` |
| `kv_connector/v1/base.py`、`multi_connector.py`、Nixl / Mooncake `connector.py` | 四个新钩子及转发（MultiConnector 按子连接器拆分 eager 导出） |
| `nixl/base_scheduler.py`、`metadata.py`、`pull_worker.py` | `_pending_peer_fetch_export_holds`：`pop_pending_peer_fetch_installs` 与 `build_connector_meta` 两条路径与页表同行；`retire_prefill_request_id` 取消尚未推送的 hold |
| `nixl/peer_fetch_negotiation.py` | `apply_page_table_updates` 处理 holds / removals → `forget`；`_handle_owner_bind` 在写 `_request_owners`、装行之前检查 `may_bind` |
| `mooncake/store/scheduler.py` | `on_unified_kv_handoff`（`boundary = prompt // 256 * 256`，full / partial 组全部页严格，窗口 / state 组 replay 尾严格 + 末尾 2 段 checkpoint 尾尽力而为）；finalize 对已覆盖的原始请求 `reason=covered_at_handoff phase=finalize`；`resolve_export_masks` 统计所有组的缺页（`missing_by_group=`）；日志行尾 `phase=handoff/full`；worker 报告写入不完整（`failed_exports`）时删掉覆盖记录，finalize 回退完整导出；覆盖记录 TTL 3600 s |
| `mooncake/store/worker.py`、`data.py` | `_SendQueue`：handoff 导出排在所有普通写入之前（彼此 FIFO）；发送线程读之前 `start()`、结束 `finish()`；`ReqMeta.handoff_of`；`UKV_INJECT_HANDOFF_PUT_DELAY_MS` |
| 文档 | `docs/design/unified-kv-conserve-pool-writeback.md` §3.10 与 §6.1 |
| 测试 | `tests/v1/unified_kv/test_export_gate.py`、`test_handoff_export.py`（新）；`test_mooncake_store_export.py` +14、`test_warm_release.py` +1、`test_nixl_unified_kv_batching.py` +1、`test_peer_fetch_install_flush.py`（3 元组、holds、退役取消、导出提交）、`test_config.py` +3 |

harness：`scripts/start_ukv_4p4d.sh`（`headho`；`UKV_STORE_EXPORT_AT_HANDOFF` / `UKV_STORE_EXPORT_TAIL_SEGMENTS` 只透传给 P）、`run_case.py`（`env_overrides`）、`store_report.py`（按 phase 统计、导出覆盖率、闸门等待 p50 / p90 / max、过期 / 丢弃 / 不完整计数；旧日志按 `full`）、`export_loss.py`；仓库内 `gap_analysis/attrib.py`、`bucket_export.py`（按请求而非按行统计）、新增 `xfer_time.py`；smoke 驱动 `tailfork_driver.py`、`siblings_driver.py`、`wbprobe_driver.py`、队列 `queue_ho.sh`；`hooks/sitecustomize.py` 新增 `UKV_INJECT_PUT_FAIL=handoff|all`、`UKV_GATE_TRACE=1`。

**与计划的偏离**：

1. 开关只在 producer 角色上校验：`run_pd.sh` 把尾部参数同时导出给 P 和 D，D 没有 producer APC，按计划的 fail-closed 会让 D 起不来；consumer 上开关不起作用（钩子只对 producer handoff 生效）。
2. 写入失败（含闸门超时后拒绝启动、put 部分失败、异常）由 worker 在 `MooncakeStoreWorkerMetadata.failed_exports` 里报告，调度器删掉 `_handoff_exports` 记录，让 finalize 回退完整导出（计划只说按记录跳过）。
3. `finish()` 在发送线程读完时立即调用，而不是等主线程 `get_finished` 看到 `stored_requests == 0`，闸门不再受 P 步长影响。
4. T11（generated 只导后缀、跳过 repair）未做：本负载 repair 为 0，generated 导出在原始 prompt 已覆盖时靠 `save_exists` 去重。
5. S3 用并发负载（`concurrency_driver.py` `distinct:16:8000 multiturn:8:12000 abort:8:12000`，P 38000 块）而不是 `pressure_store_driver.py`：后者是串行的，请求 decode 期间没有别的分配，复现不出淘汰。

**单测与回归**：Mooncake 导出 / coordinator 61 通过（基线 47）；绑定协议 50 通过（基线 48）；`tests/v1/kv_connector/unit -k "mooncake or nixl"` 失败集合与基线完全相同（28 失败 + 7 个缺 `ray` 的收集错误）；`regress.sh` 1,992 通过，86 失败 + 2 错误，与 88 个已知失败完全相同（基线文件的 grep 要限定 `^(FAILED|ERROR) tests/`，否则会把日志里的 `ERROR` 行算进去）；`tests/kernels/test_unified_kv_peer_fetch.py -k "swapped or ring"` 5 通过；ruff 对改动只剩既有问题。

**smoke**（工作区，`run_pd.sh`，conserve + APC + restore + store，置换关，每次 `UKV_STORE_FRESH=1`）：

| 用例 | 结果 |
|---|---|
| S1 字节核对（`HO_S1`，export_driver 12K / 32K / 44K） | store 命中 12032 / 31232 / 44032 = 本地命中；store 加载页与 prefill 安装页 119,756 / 310,856 / 438,256 页全部一致；put / get 29,849 键 0 差异；TV miss vs store 0.085 / 0.040 / 0.046（A/A 内）；handoff 写入 0.16–0.49 s，闸门等待全部 0 s，finalize 全部 `covered_at_handoff` |
| S2 多轮（`HO_S2`，`UKV_MT_RESET=1`） | 第二轮 store 命中 12544 / 12032 / 31744 / 31232，覆盖上一轮的 answer（generated 导出）或 prompt 边界；put / get 0 差异。chat 模式第二轮首 token TV ≈ 0.8 是既有现象（`m2_v4` 0.59、`m2_v8` 0.42，同样首 token 即分叉），thinking 0.08 / 0.22 |
| S3 池压力（`HO_S3_0` / `HO_S3_1`） | 开关 0：finalize 严格放弃 8 次（g22 × 6、g1 × 2）。开关 1：64 次 handoff 导出 0 严格放弃，56 个原始请求全部 `covered_at_handoff`；唯一一次放弃是 generated 合成导出（21 个 C4A 组各缺 7 页，新日志列出全部组）；256 次闸门放行全部 0 s，handoff 写入 p50 0.38 s / p90 1.85 s |
| S4 尾部分叉（`HO_S4_0` / `HO_S4_1`，A ≈ 19.5K，B 在 A 末尾前约 200 token 分叉） | 两个文档、两个开关，B 的 store 命中都是 16384 = 期望值，本地命中 0。第一次开关 0 的 doc 1 为 0 是驱动的等待判定被上一个 B 的异步 restore 计数误触发，修正（每个 B 之后也等它 settle）后重跑通过 |
| S5 闸门（44K，1024 输出，`PAGE_HASH_ALL`） | 见下 |
| S6 并发兄弟（`HO_S6_0` / `HO_S6_1`，共享 16K 文档 + 各自 1.5K 后缀，B 在 A 首 token 后立即发出） | A 仍在解码时，开关 0：B 的 store 命中 0 / 0；开关 1：12288 / 12288 |
| S7 故障 | ① abort（`HO_S7a`，`UKV_GATE_TRACE=1`）：96 次 hold / 96 次 forget，结束时每个 rank 闸门表为空，P KV 占用 0.0%，0 次过期。② restore 失败：0.5 s 超时下空闲 restore 只需 0.06–0.08 s，7 个全部提交（`HO_S7b`）；改 0.01 s（`HO_S7b2`）后 7 个全部 `rejected`（`remote_cancelled`），没有任何 finalize，store 阶段仍满命中 12032 / 31232 / 44032（只靠 handoff 写入），P KV 0.0%。③ handoff 写入失败（`HO_S7c`，`UKV_INJECT_PUT_FAIL=handoff`）：68 次注入失败，3 个 handoff 导出报告不完整 → finalize 对这 3 个原始请求回退完整导出；24 次闸门正常放行、0 过期、D 0 次绑定超时；store 阶段满命中，0 页差异，put / get 0 差异 |

**S5 闸门与负对照**。D 的初始 READ 不等绑定，但守恒下 P 在 D 的 `OWNER_BIND` 到达时才安装行表并确认；开 `PAGE_HASH_ALL` 时这一步要哈希约 11 万页 / rank，约 10 s，所以 D 在 handoff 后约 11 s 才开始解码。注入延迟 3 s、8 s 的负对照（`HO_S5b`、`HO_S5b2`、`HO_S5b3`）里导出在 D 解码之前就读完了，0 差异，不能说明问题（`wbprobe_driver.py` 测到这一请求 D 共提交 761,673 次 writeback，restore 也搬回了约 225 MB 被换走的页）。把延迟加到 15 s，读取落在 D 解码约 5 s 处：

| 运行 | 闸门 | 与 prefill 不一致的 store 页 | put / get | miss TTFT |
|---|---|---|---|---|
| `HO_S5b4` 负对照 | 关 | **23,876 页**，全部在 g1–g21（C4A，写回落点） | 4,400 次 get 与 put 不一致（写入期间字节在变） | 20.4 s |
| `HO_S5a2` | 开 | **0** / 438,256 | 0 差异 | 35.3 s（等待 14.5–21.7 s） |
| `HO_S5a`（3 s） | 开 | 0 / 438,256 | 0 差异 | 22.9 s（第二个请求等待 2.45 s） |

负对照只在写回落点组出错，与 `PLAN_store_export_at_handoff.md` §2.2 的 ABA 分析完全一致；闸门开时同一条件下 0 差异。

**AgentX p128**（冻结树 `headho`，`ukv-store`，256 GB RDMA store，restore 超时 60 s，`VLLM_PREFIX_CACHE_RETENTION_INTERVAL=4096`，单次运行；E1 `runs/sweep_headho_t60_20261024_1102`、E2 `runs/sweep_headho_all_t60_20261024_1240`、E0 `runs/sweep_headho_off_t60_20261024_1532`）：

| 发送窗口内 | headsr3（参照） | **E1** handoff，尾 2 段 | E2 handoff，全部尾 | E0 开关关 |
|---|---|---|---|---|
| 本地 / store 命中 | 27.1 / 59.9% | 26.4 / 62.3% | 11.3 / 65.9% | 33.4 / 55.7% |
| 总复用 | 87.0% | **88.7%** | 77.2% | 89.1% |
| 导出 handoff / full 排队；严格放弃 | 0 / 459；232 | 727 / 0；**0** | 699 / 0；2 | 0 / 461；229（g0 205、g22 12、g1 7、g32 5） |
| 导出覆盖率（已提交 restore 中原始请求有导出） | 66.3% | **99.9%** | 99.7% | 66.7% |
| 因未导出多算（`export_loss.py`） | 2.4% | **0.1%** | 0.1% | 1.6% |
| 闸门等待 p50 / p90 / max（次数） | — | 0 / 0 / 0 s（2,908） | 0 / 0 / 0 s（2,796） | — |
| 闸门过期 / 慢写 / 丢弃 / 不完整 | — | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | — |
| 导出完成（含上报）p50 / p90 / max | 4.5 / 17.2 / 41.7 s（finalize） | 4.8 / 17.1 / 45.7 s | 2.8 / 15.9 / 38.0 s | 4.7 / 26.5 / 49.4 s（finalize） |
| restore 提交 / 失败 | 692 / 0 | 710 / 10 | 691 / 2 | 691 / 4 |
| restore 耗时 p50 / p90 / p99 | 5.1 / 16.4 / 34.6 s | 5.8 / 20.3 / 51.9 s | 4.1 / 24.0 / 40.2 s | 5.4 / 24.0 / 43.2 s |
| 完成请求 / 吞吐 tok/s / TTFT 均值 | 560 / 217.4 / 207 s | 588 / **234.1** / **184 s** | 561 / 223.1 / 228 s | 563 / 223.6 / 209 s |
| P KV 均值 / 峰值 | 62.5 / 93.0% | 63.2 / 99.3% | 78.1 / 100% | 59.0 / 99.1% |
| D `nixl_xfer_time` p50 / p90 | 161 / 300 ms | 168 / 393 ms | 158 / 303 ms | 158 / 299 ms |
| store 峰值 / 淘汰 | 74.6 GB / 0 | 87.1 GB / 0 | 138.8 GB / 0 | 74.9 GB / 0 |

三档都是 0 致命错误、0 次环溢出、0 次 `owner binding timed out`、AIPerf 0 错误。

按时段（`time_slices.py`；括号内为该时段导出成功率 / 每次导出平均丢弃的 checkpoint 尾页数，`bucket_export.py`）：

| | 0–10 min | 10–20 min | 20–30 min |
|---|---|---|---|
| headsr3 | 91.9%（97% / 35） | 85.4%（56% / 67） | 80.2%（46% / 68） |
| E1 | 92.0%（100% / 30） | 90.7%（100% / 78） | 83.2%（100% / 89） |
| E2 | 92.9%（100% / 1290） | 81.2%（99% / 1740） | 58.9%（100% / 1737） |
| E0 | 92.1%（100% / 35） | 88.6%（77% / 59） | 84.8%（29% / 85） |

缺口模型（`tails_model.py`，新增"只有末尾 2 段 checkpoint 尾"一档，与 E1 的导出一致）：

| | 理想 | 只有 replay 边界 | + 末尾 2 段尾 | + 全部尾 | 实测 |
|---|---|---|---|---|---|
| headsr3 | 92.3% | 83.3% | 88.4% | 88.9% | 87.0% |
| E1 | 92.5% | 88.3% | 92.0% | 92.3% | 88.7% |
| E2 | 92.8% | 88.2% | 92.1% | 92.4% | 77.2% |
| E0 | 92.3% | 84.9% | 90.0% | 90.4% | 89.1% |

（均按实际导出；E1 / E2 的"每个请求都导出"与之相差 ≤ 0.3 个点。模型只算 store 能给的；E0 的本地缓存在它之上又补了约 4 个点，E1 没有。）

**读法**：

- 噪声比计划假设的大：E0 与 headsr3 代码路径相同（只多了发送队列与日志），复用 89.1% vs 87.0%，相差 2.1 个点，导出行为则完全复现（覆盖率 66.7% vs 66.3%，g0 放弃 205 vs 197）。所以单次运行的复用差异在 ±2 个点内都不能下结论。
- 导出覆盖问题已解决：E1 每个时段 100% 导出、0 严格放弃，因未导出多算 1.6–2.4% → 0.1%。闸门 2,908 次放行全部是 0 s：D 第一次发 `OWNER_BIND` 时本 rank 的写入总是已经结束（D 自己的初始 READ 比写入长），所以 handoff 导出没有拖慢解码起步。
- 但总复用没有超出噪声：E1 88.7%、同日 E0 89.1%。两者都比理想（92.3–92.5%）低约 3.3 个点，原因不同：E0 的 store 只能到 84.9–90.0%（三分之一请求未导出），本地前缀缓存在其上补了约 4 个点（本地 33.4%）；E1 的 store 能到 92.0%，实测只兑现 88.7%，本地缓存（26.4%）没有额外补充。E1 的缺口主要在 checkpoint 尾：40% 的导出丢了尾页，且随时间增加（每次 30 → 78 → 89 页）——尾页在 prefill 过程中就被释放回空闲队列，P 占用高时（后 10 分钟均值 89%）到 handoff 时已被挤掉；在可归因的调度事件里，尾部那一份收益约兑现 60%（headsr3 约 72%）。
- 吞吐 / TTFT：E1 234.1 tok/s、184 s，E0 223.6、209 s，E2 223.1、228 s（E1 比 E0 +4.7% / −12%，完成请求 588 vs 563）；方向一致但同样是单次运行。
- 钉页成本：钉页要等 scheduler 在步边界收到所有 worker 的完成上报才释放，P 步长在这个负载下常有 30–80 s 的停顿（headsr3、E0 同样有），所以"导出完成"p90 17 s、最长 46 s，而 smoke 里实际写入只需 0.2–2 s。E1 的钉页块·秒是 headsr3 的 1.4–2.9 倍（headsr3 只导出了 2/3 的请求）。P KV 峰值 E1 99.3%，但 E0 也是 99.1%，headsr3 的 93.0% 是那一次运行偏低，不是 handoff 导出带来的。
- 全部尾（E2）明显更差：每次导出要钉上千个窗口 / state 页，P 均值占用 78%，后期接近满池，出现重算与抢占（prefix 查询 51.1 M，多于 E1 的 47.2 M 但完成请求更少），复用 77.2%，与 §9.13 之前"全部尾"的结论一致。
- restore 失败：E1 10 个、E0 4 个、E2 2 个（headsr3 0 个），都是 P 长停顿期间超时或被取消，开关关时同样出现。E1 的 10 个集中在 12:16:10–20 一次约 40 s 的停顿，且都已在 handoff 导出（`rejected:exported_handoff`），不损失 store 复用。restore p99 E1 51.9 s、E0 43.2 s、E2 40.2 s。D 的 `nixl_xfer_time` p90 E1 393 ms，E0 / E2 / headsr3 都约 300 ms；只有 E1 一档偏高，可能是 store 写入与 D 读取共用网卡（风险 2），也可能是 E1 负载更高（完成请求最多），单次运行无法区分。

**验收对照（§7.4，E1 对比 headsr3）**：

| 条件 | 结果 |
|---|---|
| 0 致命 / 0 环溢出 / 0 绑定超时 / AIPerf 0 错误 | 通过 |
| restore 提交率不低于 headsr3（692/692） | **未通过**：710/720（开关关的 E0 也有 4 个失败；这 10 个已在 handoff 导出） |
| handoff 严格放弃 ≤ 1%；覆盖率 ≥ 97% | 通过：0%；99.9% |
| 闸门 p90 ≤ 1 s、max ≤ 30 s、0 次 EXPECTED 超时 | 通过：0 / 0 s，0 次 |
| S1、S3、S5-① 0 差异；S5-② 复现差异；TV 在 A/A 内；S7 无泄漏无误命中 | 通过（S5-② 需 15 s 延迟，见上） |
| 吞吐 ≥ 210、TTFT 均值 ≤ 225 s | 通过：234.1、184 s |
| P KV 峰值 ≤ 95% | **未通过**：99.3%（E0 开关关也是 99.1%） |
| store 0 淘汰 | 通过 |
| 目标：复用 ≥ 90% | 未达到：88.7%（headsr3 87.0%，同日 E0 89.1%） |
| 目标：后 10 分钟 ≥ 86% | 未达到：83.2%（headsr3 80.2%，E0 84.8%） |
| 目标：模型"按实际导出"与实测差 < 2 点 | 未达到：3.3 点（2 段尾模型 92.0%） |
| 目标：D `nixl_xfer_time` p90 恶化 ≤ 20% | 未达到：+31%（E2 +1%，E0 0%） |

**E0（开关关）**：同一冻结树、开关关，导出行为与 headsr3 一致（覆盖率 66.7%，`unpinnable_page:group=0` 205 次，0 handoff 行、0 闸门记录），即回滚路径（§9）有效；复用 89.1% 与 headsr3 的 87.0% 相差 2.1 个点，就是本负载的单次噪声量级。

**结论**：

1. 闸门正确且必要：负对照在写入期间写回发生时稳定产生错误命中（23,876 页，只在写回落点组），闸门开时 0 差异；p128 下闸门从未真正拖慢 D（等待全为 0 s）。
2. handoff 导出把导出覆盖率从 66% 提到 99.9%，未导出损失从 1.6–2.4% 降到 0.1%，不再依赖 restore 提交（restore 失败的请求也已在 store 里）。但在 AgentX p128 单次运行上，总复用没有超出噪声（E1 88.7% vs 同日 E0 89.1%）：开关关时本地前缀缓存补上了大部分未导出的损失。吞吐 / TTFT 在 E1 最好，需重复确认。
3. 尾 2 段（E1）是可用配置，全部尾（E2）不可用。
4. 剩余约 3.3 个点的缺口（两种配置都有）在 checkpoint 尾页与 P 驻留：尾页在 prefill 中途就被释放，handoff 时已有一部分被挤掉；钉页按 P 步长释放带来额外驻留。

**下一步**：

1. 人工逐行 review 后提交（commit 需带 AI 协助 trailer）。
2. 钉页按写入完成即释放：现在 lease 要等 P 的步边界收到所有 worker 的完成上报（p90 17 s），而写入本身只需 0.2–2 s；把完成通知改成带外（或在 EngineCore 主循环里轮询）可以直接降低 P 驻留。
3. checkpoint 尾在 prefill 中途导出：窗口 / state 页没有写者，释放前就可以写进 store（或在释放时钉住），不必等到 handoff。
4. 在同一负载上再各跑一次 E1 / E0，分辨复用、吞吐 / TTFT 与 D `nixl_xfer_time` 的差异是否超出噪声；若 D 传输时间的恶化可复现，考虑 handoff 写入限速或错开网卡。

### 9.16 checkpoint 尾在计算它的那一步钉住并写入 store（2026-10-25）

计划：`pd_dsv4_run/PLAN_store_checkpoint_step_write.md`。§9.15 之后剩下的缺口在 checkpoint 尾：分块 prefill 中，滑窗 / 压缩器 state 组每 4096 token 的 checkpoint 尾在窗口滑过时就被 `free_blocks` 回空闲队列，handoff 导出只能事后按哈希找，P 越满找到的越少（E1 40% 的导出丢尾页，30 → 78 → 89 页/次）。这些页在 P 上没有写者，字节在被计算的那一步之后就不再变，唯一的风险是物理块被重新分配；所以在它被释放之前钉住、写进 store、写完再放，就从"尽力而为"变成"确定写入"。

**T0 核实**：

1. g32–41（`CompressorStateCache`）的 spec 是 `SlidingWindowMLASpec`，走 `SlidingWindowManager`；每个 token 按 slot_mapping 写自己的一格状态（`save_partial_states`），不是原地更新的递归状态，钉页即可保证字节不变。
2. worker 写前 `batch_is_exist`，已存在的键不再 put：handoff 导出与按步写同一页不会重复传字节，T5 不需要。
3. 完成上报沿用 `finished_exports` / `failed_exports`，与 finalize / handoff 导出同一路径。

**改动**（未提交；AgentX 用冻结树 `trees/headck` = `headho` + `headck/checkpoint_step_write.diff`，10 个文件，752 行 diff）：

| 位置 | 改动 |
|---|---|
| `vllm/v1/unified_kv/config.py` | `store_checkpoint_step_write`（`UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE`，默认 0；仅 producer 校验，要求 `STORE_EXPORT`、`PRODUCER_APC`、守恒池、peer fetch；consumer 惰性） |
| `vllm/v1/core/kv_cache_coordinator.py` | `CheckpointPin`；`checkpoint_interval`（开关开 + producer + 有窗口组时 = `STORE_EXPORT_TAIL_INTERVAL` 4096）；`pin_checkpoint_tails(request, num_computed, num_cached)`：只看本步前向写的 token 范围，按请求游标增量处理新越过的段，每段用 `SlidingWindowManager.reachable_block_mask(retention_interval=4096)` 定位尾页、`touch` 并计入 `_export_pins`（与 handoff 导出的 `stable()` 判断共用账本）；`take_checkpoint_pins`；`free` / `pop_blocks_for_free` 丢弃未交接的钉页 |
| `vllm/v1/core/kv_cache_manager.py` | `allocate_slots` 在 `cache_blocks` 之后调用 `pin_checkpoint_tails`；`take_checkpoint_tails()` 把钉页包装成 `UnifiedKVCheckpointTail`（lease 复用 `UnifiedKVExportLease`） |
| `vllm/v1/unified_kv/finalize.py` | `UnifiedKVCheckpointTail`；lease 的 `block_ids` 允许按页的稀疏映射 |
| `vllm/v1/core/sched/scheduler.py` | `schedule()` 末尾、`build_connector_meta` 之前 `_offer_unified_kv_checkpoint_tails`：交给连接器，没人接的立即释放 |
| `kv_connector/v1/base.py`、`multi_connector.py`、Mooncake `connector.py` | `on_unified_kv_checkpoint_tail(tail) -> bool`；MultiConnector 交给第一个接收者（lease 只能有一个主人） |
| `mooncake/store/scheduler.py` | 每段一个 `phase="step"` 导出（`ukv-export:<rid>:ckpt<segment>:<uuid>`）；收齐所有 worker 才释放；失败保留钉页下一步重发同一 `ReqMeta`，最多 3 次，之后释放并 `gave up`；300 s TTL 强制释放（`expired`，视为 bug）；钉页不完整的段直接释放并记 `skipped`；请求结束且无在途导出时打 `summary` |
| `mooncake/store/data.py` | `SparsePageMask` / `SparseBlockHashes`：每个 step 导出只携带被钉的页、对应的哈希与块号（每段 96 页），`process_tokens` 只遍历这些页；否则 4-token 的 state 组一个 8 万 token 的段就是 2 万项 × 10 组 |
| 文档 | `docs/design/unified-kv-conserve-pool-writeback.md` §3.11 与 §6.1 |
| 测试 | `tests/v1/unified_kv/test_checkpoint_step_write.py`（新，7 项，真实 `KVCacheManager`）、`test_mooncake_store_export.py` +11、`test_config.py` +1 |

日志（行尾 `phase=step`）：`Mooncake checkpoint queued: request= segment= pages= attempt=`、`done: … seconds=`、`gave up: … attempts=`、`skipped: … missing_pages=`、`expired: …`、`summary: request= segments= written= failed=`。

harness（仓库外，改前副本 `*.pre_headck`）：`scripts/start_ukv_4p4d.sh`（`headck`；`UKV_STORE_CHECKPOINT_STEP_WRITE` 只进 `P_ENV`）、`run_case.py`（`env_overrides`）、`store_report.py`（`checkpoints`：段 / 写成 / 失败 / 覆盖率、排队 / 重试 / 完成 / 放弃 / 跳过 / 过期、写完耗时；handoff 的 `dropped_tails` 单独打印并注明"开关开时不是丢失指标"）；`sweep_headck.sh`（同一 tmux 里连跑 N 次）；冻结脚本 `freeze_headck.sh`；`trees/README.md` 加一行。仓库内：smoke 驱动 `midfork_driver.py`（含同一 B 换 `cache_salt` 从头算一遍作对照）、队列 `queue_ck.sh`；`run_pd.sh` 透传 `UKV_MF_OUT`。

**与计划的偏离**：

1. **不滞后一步，在钉页的同一步入队**。P 开着异步调度，step N+1 的 `schedule()` 可能在 forward N 结束之前运行，所以"滞后一步"本身什么也保证不了；真正保证"读到的是算完的字节"的是 worker 在 `get_finished` 里记录的 CUDA event——它在本步 forward 发射之后记录，发送线程读之前先等它。按这个顺序，钉页那一步的元数据就可以带上导出。好处：最后一个分块不需要 `_free_request` 兜底，且"本步被抢占"的情况可以干净处理——同一个 `schedule()` 里先钉页、后抢占的请求，其钉页在 `free` 里被丢弃（这些 token 不会被计算），从不进入导出。
2. **只钉本步前向写的范围** `(num_computed, num_cached]`，不按 `cache_blocks` 的新登记区间：连接器从 store 加载的范围也会被登记，但加载只填最后一个窗口尾，中间 checkpoint 的尾块未必有字节，钉它们会把未初始化的字节以正确的 key 写进 store。前缀命中的范围同样不钉（本地已有、store 多半也有）。
3. **每段一个导出，不合并**：重试粒度更细，日志与覆盖率按段统计；同一步越过两个段时就是两个导出。
4. 钉页登记直接复用 `_export_pins` 账本与 `release_export_blocks`，不另设回调；lease 复用 `UnifiedKVExportLease`。

**单测与回归**：新增 19 项全过；Mooncake 导出 / coordinator 72 过（基线 61 + 11）；`tests/kernels/test_unified_kv_peer_fetch.py -k "swapped or ring"` 5 过；`tests/v1/unified_kv tests/v1/core` 2,000 过、86 失败 + 2 错误：比 `gap_analysis/regress_baseline_failures.txt`（44 条，只含 unified_kv）多出的 48 个全部在 `tests/v1/core`，在冻结树 headho 上复跑失败集合完全相同（Llava 离线取不到配置、ec_connector 等，既有）；`tests/v1/kv_connector/unit -k "mooncake or nixl"` 比基线多 2 个 `test_mooncake_connector.py::test_register_kv_caches*`，headho 上同样失败（`CUDA_VISIBLE_DEVICES=""` 下 "No CUDA GPUs"）。ruff 对改动文件通过。注意：kv_connector 单测要 `HF_HUB_OFFLINE=1`，否则卡在访问 HF。

**smoke**（工作区，`queue_ck.sh`：conserve + APC + restore + store + handoff 导出（尾 2 段），置换关，每次 `UKV_STORE_FRESH=1`）：

| 用例 | 结果 |
|---|---|
| S8 中间分叉（`CK_S8_1` / `CK_S8_0`；A ≈ 43.3K / 43.7K，B = A 的前 ~21K + 不同问题） | 开关 1：B 的 store 命中 **16384 / 20480** = 期望（B 的 prompt 18,805 / 21,099），本地 0；A 各越过 10 段，10/10 写成功，每段 96 页，写完到释放 2–3 s。开关 0：B 的 store 命中 **0 / 0**（handoff 只导出末尾 2 段，远在分叉点之上）。put / get：49,728 次 get 全部与 put 一致，0 冲突 |
| S9 中间分叉 + 池压力（`CK_S9_*`：P 38000 块、A 与 B 之间 16 个 12K 并发填充；`CK_S9b_*`：28 个、每个解码 128 token） | 开关 1：命中仍为 16384 / 20480；95/95、143/143 段写成功，0 放弃 / 跳过 / 过期；put / get 0 差异。开关 0：0 / 0。**P KV 峰值只到 52–55%**（计划要 > 85%），高占用下的表现以 p128 为准 |
| B 的字节对照（S8 / S9 同一 B 换 `cache_salt` 从头算） | 开关 1 的 store 命中 B vs 从头算 B：平均 top-5 TV 0.043–0.076，首个分叉 token 13–36；开关 0（两次都从头算）0.039 / 0.411（后者首 token 平局即分叉）。在 A/A 噪声内 |
| S1 字节核对（`CK_S1`） | store 命中 12032 / 31232 / 44032 = 本地命中；store 加载页与 prefill 安装页 119,756 / 310,856 / 438,256 页全部一致；117,092 次 get 0 差异；finalize 全部 `covered_at_handoff`。12K 样本首 token TV 0.556，但不经过 store 的 miss vs local 也有 0.375（该样本首 token 接近平局） |
| S4 尾部分叉（`CK_S4`） | 16384 / 16384 = 期望 |
| S6 并发兄弟（`CK_S6`） | A 仍在解码时 B 命中 12288 / 12288（同 `HO_S6_1`） |

**AgentX p128 第一次（C1，冻结树 `headck`，`runs/sweep_headck_ck1_t60_20261025_1333_r1`）：按步写本身达标，但总复用下降**。段覆盖率 100%（4,498 / 4,498 段，0 重试 / 放弃 / 跳过 / 过期），写完到释放 p50 / p90 / max 3.9 / 6.0 / 56 s，钉页同时占用峰值 672 块、平均 329 块（池约 9.4 万块，< 1%）；store `save_put` 32.4 GB（E1 26.8 GB）。可是发送窗口内本地 / store 命中 11.9 / 72.8%，总复用 **84.7%**（E1 88.7%），P KV 均值 / 峰值 **77.8 / 99.9%**（E1 63.2 / 99.3%），吞吐 227.7 tok/s、TTFT 均值 210 s、完成 573（E1 234.1 / 184 s / 588）。D 侧不慢（`nixl_xfer_time` p50 / p90 168 / 352 ms，ITL 128.8 ms，与 E1 持平）。AIPerf 2 个连接重置（代理↔P `httpcore.ReadError` 被代理包成 500、客户端↔代理 reset），P / D 日志 0 报错，同附录 B 的代理连接复用竞态；`analyze.py` 在这 2 条无指标记录上崩溃，剔除后生成 `summary.json`（标记文件 `SUMMARY_EXCLUDED_ERRORS`）。

按分钟拆（`gap_analysis` 的 `samples` / `window`）：E1 与 E0（不同代码路径）在发送窗口前 9 分钟逐分钟重合（本地 55–70%、store 20–40%、P KV 0.19 → 0.53）；C1 前 2 分钟也与它们重合，**第 2 分钟起本地命中 70% → 15%，store 同步升到 80%，总量不变**，P KV 随即陡升（0.39 → 0.52 → 0.62 …），之后两者都靠 store、本地缓存基本被挤空。钉页本身占不了这么多池子，所以是本该本地命中的前缀被拒绝、改从 store 加载——加载要另分配新块，不能共用缓存里那份，于是占用上升、淘汰加剧，本地命中继续下降（`repair_window_tail_lost` 278 → 391 次也说明淘汰更激烈）。

**根因**：P（producer APC + 守恒池）开着 `require_free_cache_hits`——只命中没有任何持有者的缓存块，防止命中一个随后会被 D 写回改掉字节的块。checkpoint 钉页是持有者，所以钉着的段尾在 put 完成之前一律不能本地命中；AgentX 的下一轮常在上一轮结束后几秒到达，此时上一轮新算出的 checkpoint 尾大多还钉着，本地命中只能退回到更早的边界。单测 `test_checkpoint_pinned_tails_still_serve_local_hits` 确定性复现：同一场景下把钉页当持有者，B 的本地命中是 0，应为 8192。

**修复**（冻结树 `headck2` = `headck` + `headck2/checkpoint_hit_readers.diff`，4 个文件）：滑窗 / state 块在 P、D 两侧都没有写者（D 的写回只落 C4A 页），所以 checkpoint 钉页单独记账（`KVCacheCoordinator._checkpoint_pins`，开关开时挂为 `BlockPool.reader_pins`），命中判定改为"持有者只有 checkpoint 钉页"即可命中（`BlockHashToBlockMap.get_one_block(readers=)`、`_get_bundle_block`）；lease 释放走 `release_checkpoint_blocks`。**其他导出钉页（handoff / finalize）仍算持有者**：它们钉的 C4A 页若被另一个请求命中，那个请求的 consumer 就可能在导出读取期间写回它（handoff 闸门只扣住被导出的那个请求的绑定）。开关关时 `reader_pins` 为空，行为与 `headho` 相同。新增单测 2 项；`tests/v1/unified_kv tests/v1/core` 2,002 过，失败集合与修复前完全相同；`kv_connector` 子集不变；smoke `CK2_S8_1`（16384 / 20480，10/10 段，put / get 0 差异）、`CK2_S1`（86.8 万页一致、117,092 次 get 0 差异）通过。

C1 的第二次运行（修复前代码）在预热 31% 时用 SIGINT 提前结束（`sweep_headck_ck1_t60_20261025_1333_r2`，无发送窗口数据）：机制已由分钟级数据与单测确认，GPU 让给修复版。

**更正（同日）：上面"钉页挡住本地命中"不是主因**。修复版 C2（`headck2`，`runs/sweep_headck2_ck1_t60_20261025_1552_r1`）在发送窗口第 2 分钟同样出现本地命中 68% → 15%、store 26% → 75%，P KV 均值 78.3%（C1 77.8%），其余指标与 C1 一致（段覆盖率 4,503 / 4,503，0 放弃 / 过期；吞吐 223.9 tok/s，TTFT 均值 200 s，完成 569；AIPerf 1 个连接错误）。最后 2 分钟的查询量 7,184 万是计数假象（P 在 98% 占用下反复尝试调度同一批请求，每次尝试都计一次查询），`store_report.py` 的发送窗口数字因此不可用，分时段以前 28 分钟为准。修复本身保留（它在单测里确定性地成立，且没有回归），但它不是复用下降的原因。

**直接证据（探针，`headck3` = `headck2` + `headck3/hit_probe.diff`，`UNIFIED_KV_HIT_PROBE=1`，`runs/sweep_headck3_ck1_t60_20261025_1729_r1`）**：P 每接一个新请求记录实际本地命中、store 命中、"若允许命中被占用的块"本地能到多长，以及挡住的块由谁持有。发送窗口前 12 分钟（每 2 分钟一档）本地命中短缺的部分占 prompt 的 21–41%，**几乎全部是"被某个请求持有"**（每档 7–39 万块），导出钉页至多 192 块，checkpoint 钉页 0。

**链条（按请求对齐的时间线，`attrib.pkl`）**：下一轮在客户端收到上一轮完整回复后立即发出，此时上一轮在 D 上已解码完，但 P 还没把它退役（restore 提交后块才回到可命中的缓存）。"客户端结束 → P restore 提交"的中位延迟，发送窗口前 4 分钟 E1 11.7 s、C1 **46.4 s**（D 解码时长 33 vs 35 s 相同）；拆开看，D 冻结几乎在结束时立即发生，延迟在"D 冻结 → P prepared"（E1 6 s / C1 31 s）与"prepared → committed"（7 / 14 s）。restore 本身只要几十毫秒；P 要收齐 D 各 rank 的回传计划才 prepare，而这些事件经 worker 每步汇报，所以是 P 的步进 / 事件处理变慢了。C2 同样（"交接 → restore 提交"前 2 分钟中位 98 s vs E1 60 s，handoff 导出完成 p90 24 s vs 9 s）。延迟一长还会连锁：D 的 restore 60 s 超时取消、P 稍后提交、两边对不上而被拒绝，D 放弃终止通知，P 改靠 NIXL 租约续期（每次 20 s、最多 150 次）继续持有这些块。一旦本地命中被 store 加载替代，加载要另分配新块，占用上升、淘汰加剧，形成正反馈。

**已排除**：钉页占池（峰值 672 块）；钉页挡命中（探针 0 块）；P 预填充本身变慢（串行预热段 131 个相同请求的首 token 延迟，E0 / C1 / C2 与 E1 的逐请求比值中位数 0.99 / 1.00 / 1.00）；D 解码变慢（ITL、`nixl_xfer_time` 持平）；调度器同步 store 查询变慢（前 4 分钟 `lookup_exists` 105 vs 110 ms）。**未定**：并发阶段 P 处理 restore 变慢的直接原因（候选：按步写给 P worker 发送线程 / 主线程带来的争用——发送线程对每个 step 导出要等本步 CUDA 事件，且与 handoff 导出共用一个线程；store 加载次数前 4 分钟多 42%）。下一步是在发送窗口开头对 P 的调度进程与 worker 做栈采样，E / C 各一次对照。

**新的致命错误（未解决）**：C3 在 18:35:49 P 致命退出：`RuntimeError: Missing Unified KV warm candidates for producer request 'chatcmpl-0546ba98-…'`（`nixl/base_scheduler.py:82`，交接时 21 个 C4A 层全部缺 warm 候选）。该请求 prompt 252,716 token，store 命中 250,880、本地 0，只现算 1,836 token，现算范围内没有 checkpoint 边界（按步写没碰它），store 加载 0 失败，期间 0 抢占。此前所有运行（含 E0 / E1 / E2 / C1 / C2）从未出现。已排除：探针（`find_longest_cache_hit` 是纯函数）、批内"短查询按解码处理"阈值（为 1）。它在按步写开启的运行里出现，但发生在我没有改动的 C4A warm 候选路径上；在定位之前不能判定与本改动无关，**它阻塞 p128 验收（0 致命错误）**。

**中期验收对照（C1 / C2 对比 E1，去重修复之前；已被文末最终对照取代）**：段覆盖率 ≥ 99%：**通过**（100%，0 放弃 / 0 TTL）；钉页排空：通过；S1 / S8 / S9 字节核对：通过；吞吐 ≥ 227：C1 227.7 通过、C2 223.9 **未通过**；TTFT ≤ 184 s：**未通过**（210 / 200 s）；P KV 均值 ≤ 65%：**未通过**（77.8 / 78.3%）；0 致命错误：C1 / C2 通过，**C3 未通过**；总复用 ≥ 90.5%：**未通过**（C1 84.7%，C2 前 28 分钟与 C1 同形）。结论：按步写把 checkpoint 尾可靠地写进了 store（store 命中份额明显上升），但在本负载上触发了 P restore 变慢 → 本地命中被 store 加载替代 → P 池压力上升的连锁，总效果为负；**开关保持默认关闭**，在找到并消除 restore 变慢的原因之前不建议在 AgentX 部署中打开。

**P restore 变慢的根因已定位并修复（2026-10-25 晚）**。取证对照 C4（`headck3`，按步写开，探针 + 发送窗口前 6 分钟 py-spy 非阻塞采样，`runs/sweep_headck3_ck1_spy_20261025_1853`）：P worker 0 的主线程 52% 的采样在"每步收尾读对端通知"（`get_finished` → `handle_notification`），其中 30% 在**收下 D 发来的回传请求（archive offer）时把整份逐页计划解码并校验**（`_receive_offer` → `ArchivePlan.from_wire` / `validate` / 相等比较）；P 调度进程 46% 在等 worker 回话（`_flush_pending_peer_fetch_installs` → `collective_rpc`）。机制：D 在 P 答复之前每 0.1 s 重发一次同一份请求（最多 64 次），P 每步才读一次通知，一步慢了，积压的副本就多；而每份副本——哪怕 P 早已收下——都要先完整解码才发现是重复的，于是下一步更慢，形成正反馈。按步写只是给 P 每步多加了一点工作（step 导出的元数据、`save_exists` 等），把它推过了临界点；不开按步写时同样的机制也在（E1 的"D 冻结 → P prepared"中位 6 / 11 s）。

**修复**（`headck4` = `headck3` + `headck4/offer_dedup.diff`，1 个文件；工作区完整 CPU 回归 2,004 过，失败集合与改动前相同）：`nixl/archive_worker.py` 的 `handle_notification` 对回传请求先算内容摘要（blake2b，16 字节），已收下的同字节副本按原逻辑直接重发待发答复后返回，不再解码计划；摘要表有上限（1,024 项），对应的事务与墓碑都不在时自动失效，内容不同的同名请求仍走原来的完整校验路径。新单测 `test_resent_offer_copies_are_answered_without_decoding`；`test_archive_worker.py` 64 过，归档 / 绑定相关 4 个文件 227 过。

**效果（C5，`headck4`，按步写开，`runs/sweep_headck4_ck1_spy2_20261025_2030`）**：worker 主线程花在解码回传请求上的采样 30% → 0.6%；"D 冻结 → P prepared"中位 C4 18.5 / 10 s → **5 / 3 s**；客户端收到回复到 P 回收完成（restore 提交）的中位时间：

| 发送窗口内（客户端结束时刻） | 0–4 min | 4–10 min | 10–20 min |
|---|---|---|---|
| E1（headho，按步写关） | 11.7 s（53 个） | 21.1 s（99） | 29.2 s（163） |
| C1（headck，按步写开） | 46.4 s（53） | 29.6 s（89） | 22.1 s（159） |
| C4（headck3，按步写开） | 36.3 s（54） | 26.2 s（91） | 28.8 s（175） |
| **C5（headck4，按步写开）** | **9.0 s（69）** | **5.2 s（145）** | **7.1 s（266）** |

括号内是该时段完成的请求数：C5 第 10–20 分钟完成 266 个，E1 163 个。分时段复用（每 4 分钟）C5 为 93 / 94 / 91 / 91 / 85 / 91%（E1 90 / 91 / 95 / 91 / 90 / 86%），本地命中前 8 分钟 55–59%（C1 / C4 降到 13–24%），P KV 0.29 → 0.60（E1 同期 0.22 → 0.85）。

**新暴露的 D 端容量上限**：C5 在发送窗口第 24 分钟 D 致命退出：`Unified KV peer fetch ineligible on model.layers.2.attn after READY: staging workspace cannot cover this step's static miss-page upper bound (capacity=54784 pages, bound=57344 pages)` → fault 1002。D 的取页暂存区按"每个解码行最多选 512 页"预留，默认每份 512 MB（9,792 B/页）只够 107 行；P 变快后 D 同时解码的请求升到 105（此前所有运行 ≤ 65），按显卡图档位补齐到 112 行就超了。这是部署配置问题，与按步写无关：harness 新增 `UKV_D_STAGING_MAX_BYTES`（只给 D 的 `UNIFIED_KV_STAGING_MAX_BYTES`），最终对照用 640 MiB/份（133 行，8 份共 4.97 GiB，比默认多 0.97 GiB/卡）。

**C3 的 warm 候选缺失致命错误**：C4 / C5 / E4（均 `headck3+`）未再出现，仍未定位。

**最终对照（`headck4`，按步写 开 / 关 交替各 2 次，D 暂存区 640 MiB / 份，无探针无采样；`runs/sweep_headck4_final_ck{1,0}_20261025_2346_r{1,2}`，`/dockerdata/agentx_repro/sweep_final_ab.sh`）**：

| 发送窗口内 | E1（参照，headho） | F1 开 | F1 关 | F2 开 | F2 关 | 开 / 关均值 |
|---|---|---|---|---|---|---|
| 总复用 | 88.7% | **92.1%** | 91.8% | **92.1%** | 91.7% | 92.1 / 91.8% |
| 本地 / store 命中 | 26.4 / 62.3% | 38.5 / 53.6% | 37.2 / 54.7% | 36.2 / 55.9% | 40.1 / 51.6% | — |
| 时段复用 0–10 / 10–20 / 20–30 min | 92.0 / 90.7 / 83.2 | 93.0 / 89.3 / 93.4 | 92.0 / 88.9 / 93.8 | 92.8 / 89.4 / 93.4 | 92.0 / 89.0 / 93.2 | — |
| 完成请求 / 吞吐 tok/s | 588 / 234.1 | 894 / 315.0 | 879 / 307.4 | 897 / 316.0 | 891 / 315.2 | 896 / 315.5 vs 885 / 311.3 |
| TTFT 均值 / ITL 均值 | 184 s / 132 ms | 33.9 s / 209 ms | 32.6 s / 216 ms | 33.7 s / 206 ms | 35.8 s / 206 ms | 33.8 / 34.2 s |
| P KV 均值 / 峰值 | 63.2 / 99.3% | 45.4 / 64.7% | 44.7 / 62.9% | 45.7 / 65.1% | 44.8 / 65.0% | — |
| restore 提交 / 拒绝 | 709 / 10 | 1,025 / 0 | 1,010 / 0 | 1,028 / 0 | 1,022 / 0 | — |
| D `nixl_xfer_time` p50 / p90 | 168 / 393 ms | 198 / 421 ms | 204 / 430 ms | 196 / 422 ms | 201 / 441 ms | — |
| store 写入（`save_put`） | 26.8 GB | 51.3 GB | 41.7 GB | 51.8 GB | 41.8 GB | +9.8 GB（+23%） |
| 段覆盖率（按步写） | — | 4,833 / 4,833 | — | 4,857 / 4,857 | — | 100%，0 重试 / 放弃 / 过期 |
| handoff 导出丢段尾（次 / 页） | 293 / — | 297 / 38,344 | 282 / 36,146 | 312 / 40,414 | — | 开时已由按步写供给 |
| 缺口模型：末尾 2 段尾 / 全部尾 / 实测 | 92.0 / 92.3 / 88.7 | 92.3 / 92.4 / 92.1 | 92.2 / 92.4 / 91.8 | 92.1 / 92.3 / 92.1 | 92.1 / 92.3 / 91.7 | — |
| 致命 / 环溢出 / 绑定超时 / AIPerf 错误 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | — |

D 并发峰值 115（640 MiB 暂存区下未再出现 fault 1002）。F1 开有 1 个 AIPerf 连接错误（代理↔P 连接复用，同附录 B），剔除后汇总；其余三档汇总直接成功。

**结论**：

1. **复用、吞吐、首 token 的大幅改善来自重复回传请求去重（`archive_worker.py`），不来自按步写**。修复后两档相对 E1：总复用 88.7% → 91.7–92.1%，完成请求 588 → 879–897，吞吐 234 → 307–316 tok/s，TTFT 均值 184 → 33–36 s，P KV 均值 63% → 45%，最后 10 分钟复用 83% → 93%（不再随 P 填满而衰减），restore 拒绝 10 → 0。这些变化在开 / 关两档里同样出现。
2. **按步写本身的净效应在本负载上是 +0.3 个点复用**（两轮同方向：+0.3 / +0.4），在单次噪声（≥ 2 点）之内，吞吐 / TTFT 差异同样在噪声内；代价是 store 写入 +23%（+9.8 GB / 30 min）。缺口模型给出同样的上限："全部段尾"比"末尾 2 段尾"只多 0.1–0.2 个点——AgentX 的会话几乎都在上一轮 prompt 结尾两个段之内分叉，handoff 导出已覆盖。按步写在机制上完全达标（段覆盖率 100%，中间分叉 smoke 从 0 → 16384 / 20480），它的价值在"中途分叉多、或 P 池长期满载导致 handoff 前段尾大量被挤掉"的负载上，本负载修复后 P KV 均值只有 45%，没有这种压力。
3. **修复后实测已贴近 store 可达上限**：实测与"末尾 2 段尾"模型的差从 E1 的 3.3 个点降到 0–0.4 个点，与理想（92.7–92.9%）只差 0.6–1.1 个点。
4. **建议**：`archive_worker.py` 的去重修复保留并优先 review（独立于按步写，不改协议语义）；`UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE` 保持默认关闭，代码保留（含"checkpoint 钉页不挡本地命中"与命中探针），在中途分叉多的负载上再评估；AgentX 部署 D 需 `UNIFIED_KV_STAGING_MAX_BYTES ≥ 640 MiB`（并发 > 107 行），否则 P 变快后 D 会在 fault 1002 上致命退出。
**最终验收对照（PLAN_store_checkpoint_step_write.md §7.4，F1 / F2 按步写开对比 E1）**：0 致命 / 0 环溢出 / 0 绑定超时：通过（AIPerf 1 个代理连接错误，同附录 B）；段覆盖率 ≥ 99%、gave up = 0、TTL 释放 = 0、结束时排空：通过；S1 / S8 / S9 字节核对 0 差异、TV 在 A/A 内：通过；吞吐 ≥ 227：通过（315 / 316）；TTFT ≤ 184 s：通过（34 s）；P KV 均值 ≤ 65%：通过（45%）；store 0 淘汰：通过；D `nixl_xfer_time` p90 恶化 ≤ 20%：通过（+7%）；目标总复用 ≥ 90.5%（力争 92%）：通过（92.1 / 92.1%）；最后 10 分钟 ≥ 88%：通过（93.4%）；`tails_model` 可达 ≥ 91.5% 且与实测差 < 2 点：通过（92.1–92.3%，差 0–0.2 点）。但各项达标的主因是去重修复：同代码按步写关的 F1 / F2 关也全部通过（复用 91.8 / 91.7%）。

5. **未解决**：C3 的 warm 候选缺失致命错误（`base_scheduler.py:82`，几乎全部从 store 加载的 25 万 token 请求）在此后 7 次 p128 运行（C4 / C5 / E4 / F1–F2 四档）中未再出现，仍未定位，应作为单独问题追踪。D `nixl_xfer_time` 中位数比 E1 高约 30 ms（两档相同，随 D 并发上升，与按步写无关），未深究。

**缺口模型（`tails_model.py`，按实际导出，r1）**：

| | 理想 | 只有 replay 边界 | + 末尾 2 段尾 | + 全部尾 | 实测 |
|---|---|---|---|---|---|
| E1（headho） | 92.5% | 88.3% | 92.0% | 92.3% | 88.7% |
| F1on（headck4，按步写开） | 92.8% | 89.1% | 92.3% | 92.4% | 92.1% |
| F1off（headck4，按步写关） | 92.9% | 89.3% | 92.2% | 92.4% | 91.8% |

读法：E1 的实测比它自己的 store 可达值低 3.3 个点，是 P 回收慢、本地命中被挤掉造成的（见上文去重修复）；修复后实测与"末尾 2 段尾"一档的差距缩到 0.2–0.4 个点。"全部尾"比"末尾 2 段尾"只多 0.1–0.2 个点——这就是按步写在本负载上能争取的全部空间：AgentX 的会话分叉几乎都发生在上一轮 prompt 结尾的两个段之内，handoff 导出已经覆盖。按步写开时 handoff 仍有 297 / 1,034 次导出丢段尾（共 38,344 页），关时 282 / 1,017（36,146 页）；开时这些段已由按步写写入，关时就是真丢了，但它们对应的复用只占上表那 0.1–0.2 个点。

### 9.17 流水线并行（PP）支持与半模型 Pro（2026-10-27）

计划：`pd_dsv4_run/PLAN_unified_kv_pipeline_parallel.md`。目标部署是 DeepSeek V4 Pro 的 PP2 × TP4 P/D：P、D 用相同的 PP × TP 与层切分，第 k 段的 P、D 在同一台机器上，数据面只在 `D(k,i) ↔ P(k,i)` 之间配对；调度器只有一个块池，所以块的释放、warm release、restore 提交、导出放钉都要收齐全部 PP × TP 个 worker。本节记录 Phase 0–4 的实现、单机 PP2 × TP2 的 M1–M3，以及单机 8 卡跑 Pro 前 31 层的 M5a。双机的 M4 / M5b 需要第二台机器，未做。

**改动**（未提交；E2E 用冻结树 `trees/headpp0`–`headpp4`，见 `trees/README.md`）：

| 位置 | 改动 |
|---|---|
| `vllm/config/vllm.py` | `_validate_unified_kv_pipeline_parallel`：PP > 1 且 Unified KV 开时只接受 `--distributed-executor-backend mp`（Ray 的 compiled DAG 只收末段输出），且拒绝 DCP / PCP |
| `vllm/v1/kv_cache_interface.py`、`vllm/v1/core/kv_cache_utils.py` | `KVCacheConfig.layer_pp_ranks`（全模型每层所在段）、`kv_cache_group_pp_ranks`（每组的层落在哪些段；worker 的组只列本段层名，这是它知道其余段的唯一途径）、`pp_layer_split`（切分指纹）；`get_kv_cache_configs` 按 worker rank 顺序推出并校验（同段 worker 层集合相同、段间不相交）；`generate_scheduler_kv_cache_config` 的每组层名取所有 worker 的并集（原来复制 worker 0，PP 下第 1 段的层全丢）。PP = 1 时三个字段为空，配置与原来逐字节相同 |
| `nixl/base_scheduler.py`、`connector.py`、`metadata.py` | 监听按 `(pp, tp)` 存元数据，接受 `(GET_META, tp)`（单段对端）与 `(GET_META, pp, tp)`；未知 worker 回空包而不是让监听线程 `KeyError`；`NixlAgentMetadata` 加 `pp_rank / pp_size / pp_layer_split`；`kv_transfer_params` 在 PP > 1 时带 `pp_size`、`pp_layer_split`；warm release 的 quorum 改用 `expected_world_size`（缺省回落到 TP 大小）；`UNIFIED_KV_WARM_RELEASE_TRACE=1` 打印每次收齐的 rank |
| `nixl/base_worker.py`、`kv_connector/utils.py` | worker 记 `pp_rank / pp_size / pp_layer_split`；握手只问本段（PP = 1 时仍发两字段消息），对端 PP 身份 / 切分不一致即拒绝（`_validate_remote_pipeline_stage`）；`TransferTopology.pp_rank`，远端段号缺省取本段；上报给调度器的 rank 用全局 worker 号 `pp × tp_size + tp`、期望数 `pp_size × tp_size`（模块级 `pipeline_stage` / `unified_kv_worker_rank` / `unified_kv_world_size`，PP = 1 时就是 `tp_rank` / TP 大小）；调试开关 `UNIFIED_KV_DEBUG_CROSS_PP_PAIRING=1`（故意问另一段，反例用） |
| `nixl/peer_fetch_negotiation.py`、`pull_worker.py`、`unified_kv/warm_metadata.py` | REGISTER / OWNER_BIND / WARM_DONE 带 `consumer_pp_rank / consumer_pp_size`（PP = 1 时不带），P 端段不同即 REJECT；属主元组的 consumer rank 用全局 worker 号（PP = 1 时元组不变）；`UnifiedKVWarmRelease.expected_world_size`；D 端 handoff 参数的 PP 布局与本地不同即判该请求失败；`UNIFIED_KV_PAGE_HASH` 诊断对本段为空的组跳过 |
| `nixl/archive_scheduler.py`、`archive_worker.py`、`unified_kv/archive.py` | `ArchivePlan.pp_rank`（线格式新增字段），rank = `pp_rank × tp_size + tp_rank`，事务按 PP × TP 收齐计划和事件；去掉 `_unsupported` 里的 `pipeline_parallel_size`；D 侧 restore / 导出 offer 只出本段层，P 侧 homes / targets / sources 只处理本段层；`group_layers` 的代表层改为"组内第一个本段层"（组的第一层可能在另一段）；生成内容 archive（`UNIFIED_KV_ARCHIVE_ENABLED`，默认关）在 PP 下拒绝（`pipeline_parallel_archive`：各段会各自找生成边界） |
| `mooncake/store/worker.py`、`data.py`、`connector.py` | 查找按组只要求"拥有该组层的段"的命名空间（原来所有段都要有，Unified 布局下每个 C4A 层一组，PP 下命中率为 0）；本段没有层的组不 put 不 get（`ChunkedTokenDatabase.holds_layers`），全部组都在别段时加载直接完成；PP > 1 时把切分指纹并入 key 前缀（`ppsplit:<16 hex>@…`），PP = 1 时 key 不变；`MooncakeStoreConnector.set_xfer_handshake_metadata_pp_aware` 为空操作（MultiConnector 会把 NIXL 的 PP 元数据也转给它，基类遇到 `pp_rank > 0` 会抛异常） |
| `vllm/v1/worker/gpu_model_runner.py` | 调试故障共识（`UNIFIED_KV_DEBUG_CHECK_FAULT=1`）在 PP > 1 时用 world group |
| `vllm/v1/executor/multiproc_executor.py` | 父进程退出时 worker 设 `alarm(VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS)`：卡在集合通信或设备同步里的 worker 收不到关停、也跑不了 Python 信号处理，原来会变成占着 GPU 的孤儿（见下文 M2 故障注入） |
| `vllm/v1/unified_kv/peer_fetch.py` | `UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1`：host identity 末尾拼 `#pp<k>`，单机模拟"每段一台机器"，跨段配对会被 boot id 校验拒绝 |
| `vllm/models/deepseek_v4/quant_config.py` | `wo_a` 的量化方法跟随 checkpoint 里 `wo_a.weight` 的 safetensors dtype：DeepSeek-V4-Pro 的 `wo_a` 是 FP8 + E8M0 缩放，原来无条件按 bf16 建参数，加载时 `KeyError: wo_a.weight_scale_inv`（上游同样如此）；Flash-FP8 的 `wo_a` 是 bf16，行为不变 |
| 测试 | `tests/v1/unified_kv/test_pipeline_parallel.py`（新，42 项：握手寻址与拒绝、对称性 / 执行器校验、全局层视图、warm release PP × TP quorum 与按 TP 折叠的反例、属主 / 注册 / WARM_DONE 的段校验、安装行按段、archive 计划按 `(pp, tp)` 收齐与按段出页、store 命名空间 / 空组 / 指纹、聚合、调试 host identity、worker 退出兜底）；`test_mooncake_store_worker.py` 两处断言改为按组前缀数 |

**单测与回归**：§6.2 的集合（`tests/v1/unified_kv`、Mooncake 导出、NIXL Unified KV batching、`tests/v1/core` 的 prefix caching / kv_cache_utils）第二次跑 2,273 过 / 44 失败，失败集合与 `pp_regression_baseline_20261026.txt` **逐条相同**（第一次多出的 6 个失败是测试用 `SimpleNamespace` 当 `self`、缺新属性，已改成带缺省的模块级函数）。ruff 对改动文件通过（HEAD 时就未格式化的文件只检查改动行）。

**运行手册**（`pd_dsv4_run/unified_kv_pp_20261027/`）：`run_pd_pp.sh`（P / D / 代理 / 驱动；`UKV_TREE`、`UKV_ENABLE`、`UKV_MODEL_KIND=flash|pro`、`UKV_{P,D}_{PP,TP}`、`UKV_MAX_NUM_SEQS`、`UKV_D_CAPTURE`；两角色都设 `CUDA_HOME`），`case.sh`（同 `run_pd.sh` 的用例封装，输出在 `runs/<name>/`），`queue_pp.sh`（M1–M3），`queue_m5a.sh`（M5a），`queue_followup*.sh`，`stress_driver.py`（定时闭环压测，混合 4K–24K prompt，固定输出长度），`freeze_tree.sh`，`sweep_agentx_pp.sh`。AgentX harness：`start_ukv_4p4d.sh` 支持 `headpp*` 树、`UKV_PP / UKV_TP / UKV_MODEL_KIND / UKV_MAX_NUM_SEQS / UKV_D_CAPTURE`；`run_case.py` 的 READY 计数认 `Worker_PP<k>_TP<i>`、期望 PP × TP。分析脚本 `analyze_export.py` 的页哈希正则认 PP 进程名（在 PP1 的 `CK_S1` 上复现原数字）。驱动：`accuracy_driver.py` 加 `UKV_ACC_IGNORE_EOS`，`export_driver.py` 加 `UKV_EXPORT_IGNORE_EOS`，`perf_driver.py` 的 workload 可带第 5 字段（并发）。诊断钩子加 `UKV_INJECT_STEP_FAULT=<role>:<pp>:<step>`、`UKV_SYNC_TRACE=<role>`（+ `UKV_SYNC_TRACE_LAYERS` / `UKV_SYNC_TRACE_PHASES`）、`UKV_PP_BCAST_TRACE=<dir>`（配对脚本 `pp_bcast_pairs.py`）；`stress_driver.py` 的 `UKV_STRESS_MAX_ERROR_RUN`（默认连续 64 个失败即停）。

#### M1：Flash 原生 P/D，两侧 PP2 × TP2（Unified KV 关）

`M1_pp2` 与参照 `M1_pp1`（两侧 TP4），同一冻结树 `headpp1`，`--max-num-seqs 128`。能启动；两段的 packed 布局不同（每块 515,520 / 524,160 B，块数取两者最小），P / D 每卡 KV 53.0 / 36.1 GiB。

| | PP1 × TP4 | PP2 × TP2 |
|---|---|---|
| 单流 16K：TTFT / TPOT | 1.75 s / 8.2 ms | 1.68 s / 9.2 ms |
| 32 个 16K、16 客户端：墙钟 / TTFT p50 / TPOT | 53.8 s / 23.7 s / 8.5 ms | 52.8 s / 22.5 s / 10.1 ms |
| P prompt 吞吐峰值（10 s 窗口） | 9.6K tok/s | 11.1K tok/s |

精度（`compare_accuracy.py`，前 5 候选 TV 均值）：PP1 vs PP2 跨启动 0.072 / 0.077（第一 / 第二次请求），各自启动内 A/A 0.038 / 0.032，在 0.04–0.08 的参考区间内。`finished_sending` 只在全部 P worker 上报后释放：由单测 `test_finished_sending_waits_for_every_pipeline_worker` 钉住（NIXL 的 `get_finished_count` 为 None，聚合器按 `world_size` = PP × TP 收齐）。**通过**。

#### M2：Unified KV 守恒池（无 store），PP2 × TP2

`M2_pp2`（`UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1`）与参照 `M2_pp1`，冻结树 `headpp2`：

- 4 个 D worker 全部 peer fetch READY：D(0, i)（GPU 4 / 5）配 P(0, i)（GPU 0 / 1）、10 个 C4A 层；D(1, i)（GPU 6 / 7）配 P(1, i)（GPU 2 / 3）、11 个 C4A 层。host identity 按段区分，所以这也证明配对是按段进行的。
- 43 次 warm release，**每次都是 `ranks=[0, 1, 2, 3] expected=4`**。
- 第二次请求的 P 命中 12,032 / 31,232 / 44,032（restore 生效，与 PP1 相同）。
- 性能（单流 16K / 32 个 16K 16 客户端）：PP2 TTFT 1.96 s、TPOT 12.9 ms / 墙钟 78.8 s、TPOT 13.6 ms；PP1 2.07 s、10.5 ms / 62.8 s、11.5 ms。
- 精度：第一次请求（全量 prefill）PP2 vs PP1 0.035、PP2 Unified KV vs PP2 原生 0.033；第二次请求（restore 命中）各自启动内 0.175 / 0.163（12K 样本首 token 近似平局，TV 0.42，PP1 同样如此），同一水平。
- 运行期间 P / D 日志 0 故障；关停时的 "session retained its IPC regions on shutdown" 与 PP1 运行相同（每个 TP4 运行 4 条），是既有行为。

**交叉配对反例**（`M2_cross`，D 设 `UNIFIED_KV_DEBUG_CROSS_PP_PAIRING=1`，D(k, i) 去问 P(1−k, i)）：4 个 D worker 握手全部失败，0 / 4 READY，FATAL 退出，没有任何 KV 被读取。最先挡住它的是 NIXL 兼容性哈希——两段的哈希本身就不同（哈希含首层的注意力后端，第 0 段首层是纯滑窗层）——在 PP 身份校验之前；PP 身份 / 切分校验本身由单测覆盖。

**故障注入**（§4.4，`UKV_INJECT_STEP_FAULT=consumer:0:40`：第 0 段 D worker 在第 40 个前向步、发出本段激活之前抛异常）：

- `M2_cross` 与 `M2_fault`（`headpp3`）先暴露了一个孤儿问题：第 0 段抛异常后没有发激活，第 1 段卡在 `irecv_tensor_dict`；第 0 段接着在 `sample_tokens` 里等第 1 段广播采样结果，互等。engine core 报致命错误并退出，执行器还在等 worker 优雅退出时就被 API server 关掉，没人再 SIGKILL，4 个 worker 成了孤儿占着 GPU 4–7（`ppid = 1`，`py-spy` 见上述两个调用栈）。
- 第一版兜底（`headpp3`：父进程退出后监视线程睡宽限期再 `os._exit`）让第 1 段的 worker 在 90 s 后退出，但第 0 段的 worker 卡在解释器收尾：释放一块对称内存张量时 `cudaDeviceSynchronize`，GPU 上挂着一个等已退出对端的广播内核；收尾阶段 daemon 线程不再运行。
- 第二版（`headpp4`）改成父进程退出时设内核定时器 `alarm(宽限期)`，到期按默认处置终止进程，不依赖 Python 线程。复验 `M2_fault2`：12:15:37 第 0 段两个 D worker 注入故障，4 个 D worker 都打印 `Worker is terminated in 90s unless it exits by then`；卡住的第 0 段 worker 在约 90 s 后被定时器终止（`dmesg` 同时刻 GPU 4 / 5 各一条 MPS 的 READ fault，形态与 `M2_fault` 手动 `kill -9` 时相同），用例结束 120 s 后 **残留 worker 0 个**，GPU 全部释放，后续用例正常启动。**通过**。

**压测**（`stress_driver.py`：32 客户端闭环，4K / 8K / 16K / 24K 各 24 个 prompt 交错、每个复用数次，每个请求固定 256 token；`--max-num-seqs 128`）：

| 运行 | 配置 | 时长 | 成功 / 错误 | 输出 tok/s | TTFT p50 | TPOT p50 | warm release（全部 `ranks=[0..3]`） / restore 提交 |
|---|---|---|---|---|---|---|---|
| `M2_stress2` | PP2 × TP2，`headpp3` | **第 ~8.5 min 死亡** | 222 / — | 138.7（前 6 min） | 54.0 s | 15.1 ms | 223 / 219 |
| `M2_stress3` | PP2，`headpp4`，`UKV_SYNC_TRACE=producer` + 逐层同步 | 31 min | 932 / 0 | 128.3 | 60.0 s | 14.6 ms | 933 / 933 |
| `M2_stress5` | PP2，`headpp4`（`M2_stress2` 原样） | 21 min | 695 / 0 | 141.8 | 53.6 s | 15.2 ms | 696 / 696 |
| `M2_stress6` | PP2，`headpp4`，`UKV_PP_BCAST_TRACE` | 31 min | 1,030 / 0 | 142.1 | 53.6 s | 15.2 ms | 1,031 / 1,031 |
| `M2_stress_pp1` | PP1 × TP4，`headpp4` | 31 min | 1,203 / 0 | 166.8 | 45.6 s | 13.3 ms | — / 1,204 |
| `M1_stress` | PP2 × TP2 原生 NIXL（Unified KV 关，P 前缀缓存开），`headpp4` | 30 min | 7,978 / 0 | 1,131 | 0.38 s | 25.1 ms | — |
| `M1_stress_noapc` | PP2 × TP2 原生 NIXL（Unified KV 关，P 前缀缓存关） | 31 min | 1,418 / 0 | 197.2 | 38.6 s | 11.0 ms | — |

吞吐由 P 决定（P 侧 1–3 个请求在跑、25 个以上在等，KV 使用率仅 6.6%，restore 从 freezing 到 committed 每次 4–6 s，PP1 同样如此）；PP2 比 PP1 低约 15%，TPOT 高约 1.9 ms（与 M1 / M2 冒烟一致，见下方遗留中的 fused split 后台发布）。

**`M2_stress2` 的崩溃（未定位，低频）**：08:32:12 P 的 `Worker_PP0_TP0`（GPU 0）报 `CUDA error: an illegal memory access`（在每步末尾 `drain_swapped_block_ring` 的 `ring[0:2].cpu()` 处暴露，这只是第一个同步点），同一秒 GPU 0 的 peer-fetch MPS worker 在 `prefill_remove_request` 的 `cudaMemcpy` 处报同一错误，3 s 后 D 的 `Worker_PP0_TP0`（GPU 4）写回 drain 报 `unspecified launch failure`，两个 engine 都死，驱动随后对着死引擎空转（因此加了 `UKV_STRESS_MAX_ERROR_RUN`，连续 64 个失败即停）。证据与排查：

- MPS server 日志（`/tmp/ukv-mps/log/server.log`）：`Client {PID: <P Worker_PP0_TP0>, Context: 1} encountered a fatal GPU error`，随后拆掉 device 0 与 4——GPU 0 的 peer-fetch MPS worker 同时在 GPU 4 上有上下文，所以 D 侧是连带。`dmesg` 同时刻一条 `Xid 31 ... PCI 0000:03:00 (GPU 0) ... ACCESS_TYPE_VIRT_WRITE`：**是 P 第 0 段 TP0 自己上下文里的一个 SM 写**，不是 peer-fetch 引擎、不是 D 的写回内核。
- 不是块号越界：调度器与 4 个 P worker 的块数都是 304,018（两段各自算出 304,018 / 304,029 / 317,289，取最小），崩溃前 KV 使用率 6.6%。引擎侧 fetch / 写回的源、目的地址都按 `packed_bytes` / `staging_bytes` / scratch 字节数检查；restore 本地搬页（`move_packed_slots`）的块号在 Python 侧检查（几乎每次 restore 都有本地搬页，219 次中 218 次，是常规路径）。
- 不是 PP 采样 token 广播错位：PP + async scheduling 下末段广播 `[num_reqs, 1]`、其余段按各自的 `num_reqs` 收，两边各自判断"本步是否全是非末块 prefill"再决定跳过；一次判断不一致会让之后所有 NCCL 配对错一位，较大的广播写过接收缓冲区，与"第 0 段 TP0、低频、写"的现象吻合，而且只在 PP 下存在。`M2_stress6` 用 `UKV_PP_BCAST_TRACE` 记下两边每次调用并逐条配对（`pp_bcast_pairs.py`）：P 1,618 次（891 次实际广播）、D 126,856 次，**0 次不一致**。
- 低频：不加同步的 PP2 压测共约 60 min（`M2_stress2` / `M2_stress5` / `M2_stress6`）出现 1 次；加了逐步 / 逐层同步的 `M2_stress3` 31 min 0 次（样本太少，不能说明同步消除了它）。`dmesg` 自 10-21 起的 55 条 Xid 31 中，其余 54 条都是各次运行关停时的 ATOMIC / READ（既有行为），这是唯一一条运行期 WRITE；此前 6 天大量 PP1 压测（AgentX p128 等）从未出现。PP1 的 `M2_stress_pp1`（Flash）与 `M5a_2s`（半 Pro）各 30 min 0 次，但同样不足以排除同等频率。PP2 原生 NIXL 对照 `M1_stress` 30 min 0 次、请求量是 Unified KV 运行的约 8 倍——但原生下 P 自己保留前缀缓存，复用的 prompt 几乎全命中（TTFT p50 0.38 s），P 实际做的长 prefill 远少于 Unified KV 运行（那里 P 的块在 handoff 后交给 D，复用要靠 4–6 s 的 restore），所以它只说明 PP2 第 0 段的通信 / 采样广播路径在高请求率下无事；关掉 P 前缀缓存的 `M1_stress_noapc`（每个请求都是完整长 prefill，P 负载形态与 Unified KV 运行相近，TTFT p50 38.6 s）31 min 同样 0 次。
- 结论：**PP2 下存在一个低频（约每小时 1 次量级）的非法写，根因未定位**；不能排除是 PP2 × TP2 / EP2 形状下模型或通信内核本身的问题（与 Unified KV 无关），也不能排除与本次改动有关。复现所需的诊断已就绪：`UKV_SYNC_TRACE=producer`（`UKV_SYNC_TRACE_PHASES` 可选 `start,forward,layers,archive`；出错时打印最近 8 步的批次与最大块号，首步打印 KV storage 地址区间，可与 `dmesg` 的 Xid 地址对照——KV 基址每次启动不同，`M2_stress2` 的地址无法回推）、`UKV_PP_BCAST_TRACE=<dir>`。按约每小时 1 次的频率，单个 30 min 的干净运行只能排除约 40% 的可能，所以 Unified KV 与原生两边都还需要多轮长压测（带上这两个开关）才能判断归属。

#### M3：Unified KV + Mooncake store，PP2 × TP2

handoff 导出 + 按步写（默认开），每例 `UKV_STORE_FRESH=1`：

| 用例 | 结果 |
|---|---|
| S1 字节核对（`M3_S1`） | store 命中 12,032 / 31,232 / 44,032 = 本地命中（与 PP1 的 `CK_S1` 相同）；store 加载页与 prefill 安装页 66,740 / 173,240 / 244,240 页全部一致（每个 worker 只哈希本段的组，页数约为 TP4 的一半），0 差异；31,570 个 key 写入、59,264 次 get 全部与 put 一致；第 0 段写了 22 个组、第 1 段 24 个（两段都有层的组两边都写），key 形如 `ppsplit:ad500aae588a8a85@…@pp_rank:1@group:24@…`；finalize 全部 `covered_at_handoff`；TV store vs local 0.452 / 0.039 / 0.044（12K 为既有近似平局） |
| 中间分叉（`M3_MF`，A ≈ 43.3K / 43.7K，B = A 的前 ~21K + 不同问题） | B 的 store 命中 **16,384 / 20,480 = 期望**，`pass: true`；A 各 10 段 10 / 10 写成功，0 放弃；B vs 从头算 TV 0.058 / 0.070（PP1 的 `CK_S8_1` 为 0.050 / 0.073） |
| 关闸门反例 | 3 s 与 15 s 注入延迟（`M3_S5b` / `M3_S5b2`）都是 0 差异，不能说明问题：PP2 下 D 在 handoff 后约 7 s 开始解码、12.6 s 自然停止，15.5 s 的延迟读取时解码与 restore 都已结束，页已回到原位（PP1 下解码更晚开始，15 s 恰好落在解码中，即 §9.15 的 `HO_S5b4`）。改为 2,048 token、`ignore_eos`（解码覆盖读取）的 `M3_S5b3`：**16,008 页不同**（共 244,240），恰好落在第 1–21 组，即两段合计的 21 个 C4A 组（第 0 段 10 个、第 1 段 11 个），1,574 次 get 与 put 不一致；store 命中那次的输出退化成 `" C C C C …"`，miss 那次是正常回答——PP 下闸门同样必需，按段的字节核对能看见它 |
| AgentX p64，PP2 × TP2 对 PP1 × TP4（`headpp4`，ukv-store，`runs/sweep_headpp4_{pp2,pp1}_20261027_1219`） | 发送窗口内 P 的总复用 **PP2 94.3%**（本地 76.8% + store 17.5%）对 **PP1 93.5%**（73.0% + 20.5%），不低于 PP1，**通过**。两者都 0 致命、0 抢占；restore 800 / 800 对 621 / 621 提交，导出 807 / 807 对 624 / 624，闸门等待全部 0 s、0 过期，按步写段覆盖 100%（2,860 / 2,704 段，0 失败）。请求 734 对 555，输出 312.6 对 218.8 tok/s，TTFT 均值 / p50 14.7 / 11.7 s 对 11.0 / 8.0 s（PP2 单请求 prefill 要串行经过两段、每段只有 TP2），ITL 均值 / p90 77.5 / 91 ms 对 131.6 / 147 ms（PP2 每张 D 卡只承担约一半 C4A 层的 peer fetch 与 staging；AgentX 是 64 条闭环 lane，decode 快则完成数多），P / D KV 均值 11.6% / 9.6% 对 12.9% / 11.2%。各只跑一次（复用噪声 ≥ 2 个点）；PP2 运行期间 0 次非法访问 |

#### M5a：单机 8 卡跑 Pro 的前 31 层（PP = 1，各 TP4 + EP）

派生目录 `/dockerdata/models/DeepSeek-V4-Pro-L31`：软链 shard 1–32（embedding + 层 0–30）与 63（`norm` / `head` / `hc_head_*`），`num_hidden_layers = 31`，`compress_ratios` 取前 31 项加 MTP 的 0（15 个 C4A 层在 2..30），index 只留这 33 个 shard（72,558 / 145,116 个条目），405 GiB。冻结树 `headpp0`（= HEAD + 上面的 `wo_a` 修复），`--max-num-seqs 64`，D 图捕获到 64，P / D `--gpu-memory-utilization` 0.92 / 0.90，MoE 后端自动选择。

起步时的两个"Pro 形状"问题：（1）`wo_a` 是 FP8，见上表；（2）P 进程没设 `CUDA_HOME` 时 TileLang 用 pip 包里的 nvcc 编译 hidden 7168 的 `hc_prenorm_gemm`，缺 CCCL 头文件（`cuda/atomic: No such file`）；Flash 的同名内核早已缓存所以以前没暴露。harness 给两个角色都设 `CUDA_HOME=/usr/local/cuda`。

| | 第 1 步：原生 NIXL P/D（`M5a_1b`） | 第 2 步：Unified KV 守恒池（`M5a_2`） |
|---|---|---|
| MoE 后端 | `MARLIN`（P、D 均为自动选择） | 同左 |
| 每卡权重 / KV 可用 | 103.1 GiB / P 20.1、D 17.2 GiB | 103.1 GiB / P 20.1、D 13.6 GiB |
| D staging | — | 64 行 × 768 页，每事件 459 MiB，8 分区共 3,672 MiB |
| 单流 16K：TTFT / TPOT | 3.47 s / 8.6 ms | 4.69 s / 10.6 ms |
| 32 个 16K、16 客户端：墙钟 / TPOT | 108.8 s / 8.6 ms | 147.3 s / 10.6 ms |
| P prompt 吞吐峰值 | 4.8K tok/s（Flash TP4 为 9.6K） | 4.8K tok/s |
| 精度 | 启动内 A/A 0.110（乱码输出分布平，噪声比 Flash 大） | 与第 1 步跨启动 0.118 / 0.138，同一水平 |

第 2 步 peer fetch READY、每个 worker 15 个 C4A 层，第二次请求 restore 命中 31,232 / 44,032。第 2 步的 30 分钟压测（`M5a_2s`，与 `M2_stress2` 同一驱动，32 客户端）：523 个请求 0 错误，输出 70.0 tok/s，TTFT p50 113.7 s（P 的 prefill 吞吐是瓶颈），TPOT p50 10.9 ms，restore 提交 33 次；P 日志 0 错误，D 只有关停时的 IPC 保留报错。

第 3 步（Unified KV + Mooncake store，`UKV_STORE_FRESH=1`，handoff 导出 + 按步写，输出固定长度 `ignore_eos`）：

| 用例 | 结果 |
|---|---|
| S1 字节核对（`M5a_3S1`） | store 命中 12,032 / 31,232 / 44,032 = 本地命中；store 加载页与 prefill 安装页 101,708 / 264,008 / 372,208 页全部一致，0 差异；22,781 个 key 写入、84,284 次 get 全部与 put 一致，0 put / get 失败；9 次导出全部 `covered_at_handoff`，restore 10 / 10 提交；TV 在半模型的噪声内（miss vs store 0.126 / 0.090 / 0.074，A/A 0.110） |
| 关闸门反例（`M5a_3S5b`，2,048 token、15 s 注入延迟） | **19,160 页不同**（共 372,208），全部在第 1–15 组，即 15 个 C4A 层；4,452 次 get 与 put 不一致——闸门在 Pro 形状上同样是必需的（同 §9.15 的 `HO_S5b4`） |
| 中间分叉（`M5a_3MF`，A ≈ 43.3K / 43.7K） | B 的 store 命中 **16,384 / 20,480 = 期望**，`pass: true`；A 各 10 / 10 个检查点写成，0 放弃；B vs 从头算 TV 0.080 / 0.172 |

#### M5p：半 Pro × PP2（单机，P / D 各 PP2 × TP2 + EP，2026-10-29）

用 M5a 的 31 层半模型把 "Pro 形状" 与 PP 组合起来测（计划 §4.10 的可选项）：P 用 GPU 0–3、D 用 GPU 4–7，各 PP2 × TP2 + EP，冻结树 `headpp4`，`--max-num-seqs 64`，其余同 M5a；脚本 `queue_m5p.sh`（只在 GPU 连续空闲后开跑——本机当时与跨机 1P1D 实验共用）。

- **切分与显存**：第 0 段层 0–15（16 层，含 embedding），第 1 段层 16–30（15 层，含 `norm` / `head`）；第 0 段每卡权重 105.0 GiB（PP1 × TP4 为 103.1 GiB）。D 第 0 段每 worker 7 个 C4A 层、第 1 段 8 个；D staging 每卡仍 3,672 MiB（不随层数减半，同 §4.8 预估）。
- **KV 容量反而比 PP1 大**：MLA 的潜在 KV 在 TP 各 rank 上复制而不切分，PP2 × TP2 每份只复制 2 次（PP1 × TP4 是 4 次）。按两段中较小的一段计：原生 P / D 689,393 / 581,586 token（PP1 432,322 / 369,094，+59% / +58%），Unified KV P / D 539,680 / 350,279 token（PP1 410,579 / 277,264，+31% / +26%）。代价是两段块数不同时只能取最小值（一个块池），较大那一段闲置 Unified KV 下 P 约 22%、D 约 30% 的 KV 显存。

| 用例 | 结果 |
|---|---|
| 原生 P/D（`M5p_1`） | 精度：与 PP1（`M5a_1b`）跨启动 TV 0.095 / 0.144，启动内 A/A 0.097（PP1 0.110），同一水平；单流 16K TTFT 4.09 s / TPOT 10.9 ms（PP1 3.47 s / 8.6 ms），32 个 16K 墙钟 130.1 s（PP1 108.8 s） |
| Unified KV（`M5p_2`） | 4 个 D worker 全部 peer fetch READY（按段配对），43 次 warm release 全部 `ranks=[0..3]`，restore 命中 12,032 / 31,232 / 44,032；TV vs 原生 PP2 0.077 / 0.136、vs PP1 Unified KV（`M5a_2`）0.088 / 0.080；单流 5.65 s / 14.0 ms（PP1 4.71 s / 10.6 ms），32 个 16K 墙钟 232.8 s（PP1 147.3 s） |
| S1 字节核对（`M5p_3S1`） | store 命中 = 本地命中；59,972 / 155,672 / 219,472 页全部一致，0 差异（每个 worker 只哈希本段的组）；23,518 个 key 写入、42,932 次 get 全部与 put 一致；key 全部带 `ppsplit:6aca9327c44de39f`，第 0 段 11,253 个 key / 18 个组、第 1 段 12,265 个 / 18 个组（跨段的组 0、26、30 两边都写）；restore 10 / 10 |
| 关闸门反例（`M5p_3S5b`） | **10,868 页不同**（共 219,472），恰好在第 1–15 组 = 15 个 C4A 层（每组只在一段有层）；1,766 次 get 与 put 不一致 |
| 中间分叉（`M5p_3MF`） | B 的 store 命中 **16,384 / 20,480 = 期望**，`pass: true`；A 各 10 / 10 个检查点，0 放弃；B vs 从头算 TV 0.055 / 0.143 |
| 30 分钟压测（`M5p_2s`，同 `M5a_2s` 的驱动，带 `UKV_PP_BCAST_TRACE`） | 342 个请求 **0 错误**，0 次非法访问、无新 Xid；343 次 warm release 全部 `ranks=[0..3]`，restore 提交 102 次；P 日志 0 错误，D 只有关停时的 IPC 保留报错；采样 token 广播逐条配对 P 537 次（296 次实际广播）、D 69,610 次，0 不一致。输出 44.4 tok/s，TTFT p50 180.9 s，TPOT p50 14.7 ms（PP1 的 `M5a_2s`：523 个，70.0 tok/s，113.7 s，10.9 ms） |

**结论**：Pro 形状下的 PP 代码路径在单机上全部走通——按段配对、PP × TP 全员确认、按段 restore、store 按段命名空间与字节核对、闸门反例、中间分叉、30 分钟压测都通过，精度在半模型噪声内。性能上 PP2 × TP2 比 PP1 × TP4 慢（P prefill 与 TPOT），但 KV 容量多 26–59%。仍未覆盖的是跨机（多机 mp 启动、每机 MPS、跨机 NIXL 控制通道与 Mooncake RDMA）、完整 61 层模型的绝对精度与"回答写入 store"，即 M5b。

P 的 prefill 吞吐（16K prompt 每 10 s 完成数，稳态）：原生 PP1 约 3 个、原生 PP2 约 2.5 个、Unified KV PP1 约 2 个、Unified KV PP2 约 1.5 个——Unified KV 在 P 侧约 1/3 的开销 PP1 时已存在，PP2 自身约 1/6，两者叠加就是 `M5p_2` 相对 `M5a_2` 的退化。

起步时的一个环境问题：`M5p_3S1` 第一次因 `mooncake_master did not come up` 失败。主机上一条看不到属主的出向连接正好以 50051 为本地临时端口（`28.12.128.166:50051 → 28.174.13.76:6921`），master 绑 `0.0.0.0:50051` 失败后静默 `exit 1`。`master.sh` 改为 `--rpc_address ${MOONCAKE_MASTER_RPC_ADDRESS:-127.0.0.1}`（本机客户端本来就连 127.0.0.1；跨机部署时设成网卡地址）。

#### 未做 / 遗留

- M4、M5b 需要第二台机器（双机多机 mp、每台一个 MPS daemon、各自的 Mooncake RDMA 配置）。2026-10-29 已在双机上完成，见 §9.18。
- 生成内容 archive 在 PP 下拒绝（默认关，部署不用）；PP 下的 restore（含生成边界的导出）可用。
- D 侧 C4A 堆叠 block table 会把本段为空的组也纳入（多算 slot mapping，不影响正确性）；`flashmla.py` 在 PP > 1 时关闭 fused split 后台发布（§4.8），TPOT 的增量部分来自这里，未评估放开。
- 一段在步中途故障时，engine core 要等前序 future 才发现（本次 `M2_cross` 约 5 分钟，`M2_fault` 即时）；兜底只保证 worker 不会成为孤儿。
- **PP2 下低频的非法写（`M2_stress2`，P 第 0 段 TP0）根因未定位**，见 M2 压测一段；诊断开关 `UKV_SYNC_TRACE` / `UKV_PP_BCAST_TRACE` 与 `pp_bcast_pairs.py` 已就绪，需要多轮 PP2 长压测（含 Unified KV 关的原生对照）复现后再定位。
- 吞吐与时延的 PP 对比都只有单次运行；PP2 在压测驱动下比 PP1 低约 15%，在 AgentX p64 下反而更高（ITL 更低、TTFT 更高），两种负载的瓶颈不同，未深入分析。

### 9.18 双机 PP2 × TP4（M4 Flash / M5b 完整 Pro，2026-10-29）

计划：`pd_dsv4_run/PLAN_unified_kv_pp_2node.md`。在第二台机器 A（`28.12.25.181`，头节点）上执行，B（`28.12.128.166`）承载第 1 段。P、D 各 PP2 × TP4、world size 8：第 0 段（rank 0–3）的 P 在 A 的 GPU 0–3、D 在 A 的 GPU 4–7，第 1 段（rank 4–7）在 B 的同样位置（headless）；数据面 D(k, i) ↔ P(k, i) 全在机内，跨机只有流水线激活 / 采样广播（NCCL over RoCE）、控制面（进程组、调度结果消息队列、NIXL 握手）与 B 上第 1 段对 A 上 Mooncake pool owner 的 RDMA 读写。代码全部来自冻结树 `trees/headpp4`（未改产品代码）。

**环境与框架**（只改测试框架；单机脚本不动）：

| 项 | 内容 |
|---|---|
| A 的环境 | B 的 `/dockerdata/.vllm` 拷到 A 的 `/dockerdata/.vllm_ukvpp`（A 原有的 `/dockerdata/.vllm` 是另一套环境，未动），改 65 个 shebang 与 5 个 activate，仓库 `.venv` 指向它；仓库、`trees/{headpp4,headfix_ext}`、AgentX、数据集经 `tar` + SSH 同步。指纹 A = B：`headpp4 6d9dd4077e2c46f6`、`headfix_ext 7cef8af4f921a710`、各脚本目录、venv 文件清单；两个模型 snapshot 本来就一致 |
| 跨机 NCCL 自检 | `nccl_2node_check.py`：`NET/IB`（RoCE + GDRDMA，`mlx5_bond_1..8`），1 GiB bf16 all_reduce 22.6 GB/s、send/recv 33.0 GB/s，结果 PASS |
| `pd_dsv4_run/unified_kv_pp_2node/` | `env_2node.sh`（`VLLM_HOST_IP` 每机自己的 bond1 地址、`VLLM_NIXL_SIDE_CHANNEL_HOST=A`、NCCL 走 `mlx5_bond`、`NCCL_CUMEM_ENABLE=0`、`MC_MAX_MR_SIZE=1 GiB`）；`run_pd_2node.sh`（由 `run_pd_pp.sh` 改写：A 导出用例环境给 B、起本机两段、经 SSH 起 B 的 headless 两段、`tail -F` 把 B 的日志按整行追加进 A 的 `prefill.log` / `decode.log`——引擎日志必须以追加方式打开，否则它的文件偏移会覆盖并入的行）；`case_2node.sh`（两机 MPS 重启、双机 store、用例后 120 s 两机孤儿计数、两机 Xid 与 MPS 日志尾、B 的产物拷回）；`mooncake_2node.sh`（master `--rpc_address A`、pool owner `--host A`、先试绑端口、两机各写自己的 `/tmp/mooncake_2node.json`）；`queue_2node.sh`、`queue_m5b_long.sh`、`chain_tail.sh`；`summarize_case.py`（判据摘要）、`score_longbench.py`（LongBench-v2 绝对正确率）、`fault_head_driver.py` |
| AgentX 双机副本 | `/dockerdata/agentx_repro/scripts/{run_sweep_2node.sh, run_case_2node.py, start_ukv_4p4d_2node.sh, store_master_2node.sh}`（原件不动；也放到了 B 的同一路径） |

框架上遇到并修掉的问题：

- **关停期的 illegal memory access**：`M4_1` 起每个双机 Unified KV 用例在关停触发之后，B 上 P 第 1 段的 4 个 worker 各报 2 条 `CUDA error: an illegal memory access`（`model_runner.shutdown → _cleanup_profiling_kv_cache → synchronize`，B 的 MPS 日志 "encountered a fatal GPU error"，随后是 ATOMIC 型 Xid）；运行期 0 条，单机运行也 0 条。原因是 B 端停止逻辑对整个进程组发 SIGTERM，worker 与 peer-fetch 子进程同时被打断（AgentX `run_case.py` 的 `_stop_engines` 注释里记过同一现象）。改成只给 B 上每个角色的会话首进程（uv → 引擎）发 SIGTERM、宽限期后再整组 KILL（`run_case_2node.py` 同改）后，复验 `M4_1b` 及其后所有用例（含 AgentX 两次）关停期 0 条；此后两机的 Xid 只出现在 AgentX 两次与 `M4_fault_head` 的拆除时刻，全部是 ATOMIC 型（§9.17 所说的既有关停现象），M5b 各用例期间 0 条，全程 0 条运行期 WRITE。
- B 的 headless 进程收到 SIGTERM 后，worker 总要等满 90 s 宽限期（"workers still running after grace period"）才被收掉，由框架 KILL；用例结束 120 s 后两机残留 worker 始终为 0。
- A 第一次启动 D 时 DeepGEMM 要 JIT 编译（B 已有缓存），只影响 A 的第一次启动。

#### N1 冒烟

- 单引擎多机（Flash，PP2 × TP4，原生，无 connector）：头节点 `DP group leader: ... mq_connect_ip=28.12.25.181, world_size=8, local_world_size=4`；B 的第 1 段落在 B 的 GPU 0–3（`--device-ids` 在多机下按本机编号生效）；每卡权重 35.2 / 33.7 GiB（第 0 / 1 段，单机 PP2 × TP2 的一半，符合 TP 2 → 4）；3 个请求答对；用例后两机 0 worker。
- 原生 P/D 即 `M4_0`。

#### M4：Flash，P / D 各 PP2 × TP4，双机

`UKV_MAX_NUM_SEQS=128 UKV_D_CAPTURE=128`，Unified KV 用例带 `UNIFIED_KV_WARM_RELEASE_TRACE=1`（不设 `UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP`：两台机器 boot id 本来就不同）。

| | 单机 PP1 × TP4 | 单机 PP2 × TP2 | 双机 PP2 × TP4 |
|---|---|---|---|
| 原生：单流 16K TTFT / TPOT，32 × 16K 墙钟 | 1.75 s / 8.2 ms，53.8 s | 1.68 s / 9.2 ms，52.8 s | **1.36 s / 8.6 ms，41.8 s**（`M4_0`） |
| Unified KV：同上 | 2.07 s / 10.5 ms，62.8 s | 1.96 s / 12.9 ms，78.8 s | **1.63 s / 11.1 ms，63.3 s**（`M4_1`；`M4_1b` 1.65 s / 11.1 ms，63.1 s） |
| 每卡权重 / KV 可用（第 0 段） | | | 原生 35.2 GiB / P 87.5、D 70.7 GiB；Unified KV P 87.5、D 65.9 GiB |
| KV 容量（两段，取小） | | | 原生 P 2,755,850 / 2,838,985、D 2,227,152 / 2,294,338 token；Unified KV P 2,190,571 / 1,853,142、D 1,649,070 / 1,395,052（较大一段闲置约 15%） |

| 用例 | 结果 |
|---|---|
| `M4_0` 原生 | 跑通，0 孤儿；跨启动 TV vs 单机 `M1_pp2` 0.033 / 0.032、vs `M1_pp1` 0.117 / 0.095（单机 `M1_pp1` vs `M1_pp2` 0.072 / 0.077；3 个样本）；关停期 worker 的 `libcudart_stub ... cudaDeviceReset` Traceback 是既有行为（单机每次 4 条）。**通过** |
| `M4_1` Unified KV | 8 个 D worker 全部 peer fetch READY，第 0 段（A）每个 10 个 C4A 层、第 1 段（B）11 个；43 次 warm release **全部 `ranks=[0, 1, 2, 3, 4, 5, 6, 7] expected=8`**；第二次请求 restore 命中 12,032 / 31,232 / 44,032；TV vs `M4_0` 第一次请求 0.026、第二次（restore 命中）0.152（单机 `M1_pp2` vs `M2_pp2` 0.033 / 0.162），启动内 0.163（单机 `M2_pp2` 0.175）；运行期 0 故障。**通过** |
| `M4_cross` 跨段配对反例 | 8 个 D worker 握手全部 `NIXL compatibility hash mismatch`，**0 / 8 READY**，FATAL 退出，没有任何 KV 被读取（与单机一样最先由兼容性哈希挡住）。**通过** |
| `M4_fault`（`consumer:1:40`，B 上第 1 段 D worker） | 4 个 worker `UKVSTEPFAULT injected at step 40`；EngineCore `Worker failed with error 'UKV_INJECT_STEP_FAULT injected fault'` → `EngineDeadError`；两段 8 个 D worker 都打印 `Worker is terminated in 90s unless it exits by then`；用例结束 120 s 后**两机残留 worker 0**。**通过** |
| `M4_3S1` 字节核对 | store 命中 = 本地 12,032 / 31,232 / 44,032；store 加载页 133,480 / 346,480 / 488,480 页全部一致，**0 差异**；31,570 个 key 写入、118,528 次 get **全部等于 put**，0 put / get 失败；key 全带 `ppsplit:ad500aae588a8a85`，第 0 段（A）15,081 个 key / 22 组，第 1 段（B，跨机 RDMA）16,489 个 / 24 组——与单机 `M3_S1` 的 key 数、指纹、组数完全相同，页数与 get 数正好是 TP2 的 2 倍。**通过** |
| `M4_3S5b` 关闸门反例（2,048 token，15 s 延迟） | **31,664 页不同**，恰在第 1–21 组（21 个 C4A 组，同单机）；2,036 次 get ≠ put；store 命中那次输出退化。**反例成立** |
| `M4_3MF` 中间分叉 | B 的 store 命中 **16,384 / 20,480 = 期望**，`pass: true`；A 的检查点 10 / 10；B vs 从头算 TV 0.052 / 0.075 |
| `M4_stress`（30 min，32 并发，`UKV_SYNC_TRACE=producer PHASES=none` + `UKV_PP_BCAST_TRACE`） | 3,427 个请求 **0 错误**、运行期 0 次非法访问；3,428 次 warm release 全部 `ranks=[0..7]`；广播逐条配对 P 每个 TP 2,483 次、D 39,624 次，**0 不一致**。485 tok/s，TTFT p50 1.05 s，TPOT p50 58 ms（单机 PP2 × TP2 `M2_stress6`：1,030 个，142 tok/s，53.6 s，15.2 ms）。负载形态不同：双机下 P 有 8 卡，restore 中位 0.34 s（单机 2.55 s），P 前缀命中率均值 84%（单机 0%），复用闭合，瓶颈从 P 的排队转到 D 的 32 路并发解码 |

#### M5b：完整 Pro（61 层），P / D 各 PP2 × TP4，双机

`UKV_MODEL_KIND=pro`、`UKV_MAX_NUM_SEQS=64 UKV_D_CAPTURE=64`、P / D `--gpu-memory-utilization` 0.92 / 0.90，MoE 后端自动选择（`MARLIN`）。

- **切分**：两段 D worker 各 15 个 C4A 层，即第 0 段层 0–30（31 层，含 embedding，等于单机验证过的半模型）、第 1 段层 31–60（含 `norm` / `head`）。
- **显存**：每卡权重第 0 段 102.2 GiB、第 1 段 99.4 GiB。原生 P / D 可用 KV（第 0 段）21.5 / 18.6 GiB，容量 P 462,050 / 469,871、D 399,610 / 406,374 token（较大一段闲置约 1.7%）；Unified KV P / D 21.5 / 15.0 GiB，容量 P 343,970 / 339,922、D 240,059 / 237,234（约 1.2%）；D 的 C4A staging 每卡 3,672 MiB（64 行 × 768 页），与单机半模型相同。
- **性能**：原生单流 16K TTFT 5.13 s / TPOT 17.2 ms，32 × 16K 墙钟 165.3 s；Unified KV 7.17 s / 21.3 ms，289.4 s。

| 用例 | 结果 |
|---|---|
| `M5b_1` 原生（32 样本 × 2，`UKV_ACC_MAX_TOKENS=384`） | 跑通、0 孤儿；但 64 个回答 50 个 `finish=length`（384 token 不够"逐步推理后给出答案"，文本连贯、无空回答），能解析出选项的只有 11 / 8 个——**格式判据（≥ 90%）因 token 上限无法评估**，补跑 `M5b_*L`（见下表） |
| `M5b_2` Unified KV（同上） | 8 个 READY（两段各 15 个 C4A 层）；101 次 warm release 全部 `ranks=[0..7] expected=8`；第二次请求 32 / 32 命中到 prompt 边界（12,032 / 23,552 / 31,232 / 44,032）；第一次请求跨启动 TV 0.079（原生启动内 A/A 0.066），第二次（restore 命中）0.245——归因见下 |
| `M5b_3S1` 字节核对 | store 命中 = 本地；125,960 / 326,960 / 460,960 页 **0 差异**；43,670 个 key 写入、167,536 次 get **全部等于 put**，0 put / get 失败；`ppsplit:39f0deaa8977919e`，第 0 段 21,813 个 key / 25 组、第 1 段 21,857 个 / 26 组；store 命中 vs 本地命中 TV 0.035 / 0.034 / 0.059。**通过** |
| `M5b_3S5b` 关闸门反例 | **45,776 页不同**，恰在第 1–30 组（30 个 C4A 层，两段各 15）；4,912 次 get ≠ put；store 命中那次输出退化成 `". 1. 1. 1."`。**反例成立** |
| `M5b_3MF` 中间分叉 | B 的 store 命中 **16,384 / 20,480 = 期望**，`pass: true`；A 的检查点 10 / 10、0 放弃；B vs 从头算 TV 0.036 / 0.405（第二篇首 token 近似平局） |
| `M5b_mt` 回答写入 store | chat 第二轮 store 命中 12,288 / 31,744 / 44,544、tools 12,800 / 32,000 / 44,800，**都到第一轮回答的边界**；thinking 12,032 / 31,232 / 44,032，只到 prompt 边界——与单机 Flash 多轮表同一模式；91,062 个 key 写入、509,440 次 get 全部一致；重算对照（清空 store）命中 0 / 0；第二轮 store vs 重算 TV 9 段中 7 段 0.009–0.065，tools 12K / 44K 0.297 / 0.140（首 token 近似平局）。**通过** |
| `M5b_2s` 压测（30 min，32 并发，两个诊断开关） | 283 个请求 **0 错误**，运行期与关停期 0 次非法访问；284 次 warm release 全部 `ranks=[0..7]`；广播逐条配对 P 每个 TP 445 次、D 57,118 次，**0 不一致**。35.8 tok/s，TTFT p50 222.8 s，TPOT p50 22.2 ms，restore 提交 5 次（P 的 prefill 饱和；单机半 Pro PP2 `M5p_2s`：342 个，44.4 tok/s，180.9 s，14.7 ms） |

**绝对正确率**（补跑，同 32 个样本各两次，只跑精度驱动，自然停止、上限 2,048 token；`score_longbench.py`。严格 = `compare_accuracy.py` 的正则；宽松 = 另外接受 `The correct answer is **(C)**` 这种 Markdown 粗体，`M5b_1La` 中没被严格正则解析的 13 个全是这种写法）：

| 用例 | 第一次请求 正确（严格 / 宽松） | 第二次请求 | 宽松可解析 | `finish=length` |
|---|---|---|---|---|
| `M5b_1L` 原生 | 20 / **22** | 18 / **20** | 31 / 32、28 / 32 | 5 / 64 |
| `M5b_2L` Unified KV | 19 / **23** | 16 / **21** | 29 / 32、32 / 32 | 3 / 64 |
| `M5b_1La` 原生 + P 前缀缓存 | 20 / **25** | 17 / **23** | 32 / 32、32 / 32 | 0 / 64 |

Unified KV 与原生的正确率差在 2 / 32 以内（宽松口径 +1 / +1，严格口径 −1 / −2），都远高于随机的 25%（驱动把上下文截到目标长度，部分题目本就无从回答）；两次请求选项一致 21 / 32，原生 24 / 32、原生 + 前缀缓存 25 / 32，差异在 32 个样本的噪声内（±3）。

**第二次请求 TV 偏高的归因**（`compare_accuracy.py`，前 5 候选 TV 均值）：

| 对比 | 第一次请求 | 第二次请求 |
|---|---|---|
| 原生启动内 A/A（`M5b_1L`，两次都是整段 prefill） | 0.060 | — |
| `M5b_1L` vs `M5b_2L`（原生 vs Unified KV） | 0.070 | 0.236 |
| `M5b_1L` vs `M5b_1La`（原生 vs 原生 + 前缀缓存） | 0.084 | 0.261 |
| **`M5b_2L` vs `M5b_1La`（Unified KV restore 命中 vs 原生前缀命中）** | 0.058 | **0.049** |
| 启动内两次请求：`M5b_2L` / `M5b_1La` | 0.244 / 0.245 | |

第二次请求"命中前缀、只重算尾部"，与整段 prefill 的数值路径不同（DSV4 的稀疏 top-k 选择放大微小差异），原生前缀缓存同样如此；Unified KV 的 restore 命中与原生前缀命中之间是 A/A 水平。拿 384 token 的 `M5b_1` / `M5b_2` 与 `M5b_1La` 比，结论相同（第二次请求 `M5b_1` vs `M5b_2` 0.245、`M5b_1` vs `M5b_1La` 0.249、`M5b_2` vs `M5b_1La` 0.044）。单机 Flash 的同类对照（`M1_pp2` vs `M2_pp2` 第二次请求 0.162）是同一现象。**M5b 精度判据通过。**

#### AgentX p128 × 2（Flash，ukv-store，双机 PP2 × TP4）

`run_sweep_2node.sh`（`UKV_VARIANT_OVERRIDE=headpp4 UKV_APC_RESTORE_TIMEOUT_S=60 UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2 UKV_PP=2 UKV_TP=4 UKV_NNODES=2`，store 256 GB 在 A），结果在 `/dockerdata/agentx_repro/runs/sweep_headpp4_2node_pp2tp4_r{1,2}`：

| | r1 | r2 | 单机 PP1 × TP4 参照（`headck4` final，r1 / r2） |
|---|---|---|---|
| 发送窗口总复用（本地 + store） | **92.0%**（72.8 + 19.2） | **91.9%**（71.6 + 20.3） | 92.1%（38.5 + 53.6）/ 92.1%（36.2 + 55.9） |
| 致命 / 抢占 / handoff 失败 | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| restore / 导出 / 按步写 | 1,139 / 1,139；1,148 / 1,148（handoff 覆盖 99.8%）；5,027 / 5,027 段 | 1,144 / 1,144；1,149 / 1,149（99.8%）；5,051 / 5,051 段 | 全部成功 |
| 闸门等待 | 9,128 次，全部 0 s、0 过期 | 9,168 次，全部 0 s、0 过期 | |
| 请求 / 输出 tok/s | 1,007 / 382.4 | 1,012 / 387.2 | r2：897 / 316 |
| TTFT 均值 / p50，ITL 均值 / p90 | 36.7 / 32.3 s，173.2 / 264.9 ms | 41.1 / 38.0 s，160.8 / 226.8 ms | r2：33.7 s，206 ms |
| P / D KV 均值 | 12.0% / 10.0% | 12.4% / 9.8% | |
| store 峰值 | 162.8 GB / 7.71 M key | 163.7 GB / 7.76 M key | |

两次都 0 致命，复用与单机 PP1 差 0.1 / 0.2 个点（判据 ≤ 2），**通过**。双机下 P 有 8 卡、KV 容量大，本地命中占比从单机的约 37% 升到约 72%，store 补的部分相应变少；输出吞吐比单机 r2 高 21–23%、ITL 均值低 16–22%，TTFT 均值高 9–22%。两次运行期间 0 次非法访问。

#### 头节点故障（`M4_fault_head`）——需要修的缺陷

`fault_head_driver.py`：精度驱动跑起来后对 A 上 D 的 EngineCore `kill -9`，每 5 s 记录两机 D 会话里的进程（时间线在 `runs/M4_fault_head/outputs.jsonl`）。

- t = 0 杀掉 `VLLM::EngineCore`；D 的 API server 立即 "engine core exited unexpectedly"，A 上第 0 段 4 个 D worker 在 10 s 内全部退出。
- **B 上第 1 段的 4 个 D worker 在 600 s 观察窗内一直存活**（B 的 D 会话 7 个进程：uv、headless 主进程、resource tracker、`VLLM::Worker_PP1_TP0..3_EP*`），占着 B 的 GPU 4–7。直到观察结束、框架对 B 发 SIGTERM，它们才打印 `Parent process exited` / `terminated in 90s`，90 s 后由框架 KILL；用例结束 120 s 后两机残留 0 是框架清理的结果，不是自愈。
- 机理：headless 节点的执行器只监视本机 worker 的存活（`run_headless` → `start_worker_monitor(inline=True)`）；worker 阻塞在从头节点接收调度结果的消息队列上（`shm_broadcast` 远端读者是 ZMQ，对端进程消失不会让 `dequeue` 返回）；`headpp4` 的 `alarm` 兜底只在 worker 的本机父进程退出时触发。头节点一死，B 上没有任何一方会发现。
- 修复方向（未做，属于产品代码）：headless 执行器对头节点做存活检查（例如 TCPStore / 控制面心跳，或 `dequeue` 带超时后探测头节点），发现头节点消失即走正常关停；或在 worker 的忙循环里对远端消息队列加超时。按计划这是停止条件，记录后汇报。
- 第一次运行（`runs/M4_fault_head_driverbug`）无效：驱动在 A 上读 B 的会话号文件（运行期间只在 B 上），启动即退出；改为经 SSH 读取后重跑。

#### 未做 / 遗留

- **头节点故障后 headless 节点的 worker 不退出**（见上），需要改 `vllm/v1/executor/multiproc_executor.py` / `vllm/entrypoints/cli/serve.py` 的 headless 路径；本计划不改产品代码。
- B 的 headless 进程收到 SIGTERM 后 worker 总要等满 90 s 宽限期才退出（正常关停路径也如此），由框架 KILL；未查原因。
- 完整 Pro 的绝对正确率是 32 个样本、上下文按目标长度截断的 LongBench-v2 子集，只用于"原生与 Unified KV 是否同一水平"；384 token 的 `M5b_1` / `M5b_2` 不足以写到答案，判据改用 2,048 token 的 `M5b_*L`。
- 第二次请求（前缀命中、重算尾部）的输出分布与整段 prefill 偏离约 0.24（TV），原生前缀缓存同样如此，与 Unified KV 无关；是否需要让命中路径与整段 prefill 数值一致，未评估。
- `analyze.py` 的 GPU 遥测只认本机，AgentX 表里没有 B 的 GPU 数据。
- 吞吐与时延的双机数字都是单次运行（AgentX 两次）；完整 Pro 的压测下 P 的 prefill 饱和（TTFT p50 222.8 s，restore 仅 5 次），复用路径在这个负载下几乎没被走到。
- 单机 `M2_stress2` 那次 PP2 低频非法写本次未复现：双机 Flash 30 min 与完整 Pro 30 min 压测、AgentX 2 × 30 min 发送窗口，运行期 0 次（样本仍不足以排除同等频率）。

### 9.19 rebase 后的双机 Pro 验证（FP8 O 投影 + token 寻址 staging + token buffer，2026-10-30）

计划：`pd_dsv4_run/PLAN_rebase_transfer_opt.md`。本地五个里程碑压缩后 rebase 到上游 `transfer_opt`（`45aa992b85`），得到 `ukv/rebased`：M1 `4c801ad8c2`、M2 `ea7d051f8d`、M3 `53d930c959`、M4 `a0132acd6b`、M5 `5500443e07`；树与参照合并 `tmp/merge-oracle`（`a610f19dfe`）相同。三个 Unified KV 扩展与 CMake 扩展按新树重编，冻结为 `trees/headrb1` + `headrb1_ext`（A = B：`a25da86ef97c51ba` / `74e7cdbcc5aded77`）。部署与 §9.18 的 M5b 相同：完整 Pro，P / D 各 PP2 × TP4，第 0 段在 A、第 1 段在 B；`UKV_MAX_NUM_SEQS=64 UKV_D_CAPTURE=64`，P / D `--gpu-memory-utilization` 0.92 / 0.90。

**相对 M5b（`headpp4`）的产品行为变化**

| 项 | 内容 |
|---|---|
| 拷贝模式 | 上游默认 copy mode 9 |
| staging 寻址 | DSV4 consumer 默认 `UNIFIED_KV_STAGING_ADDRESSING=auto`：前置条件满足时解析为 token + hot（日志 "auto -> token, eviction policy hot"），否则回退按页并告警；按页路径行数取 `max_num_seqs`、不再补齐到捕获档位，并带每步页数上界；字节预算只作上限 |
| token buffer | 上游的按 token 缺页缓冲（`UNIFIED_KV_TOKEN_BUFFER_SLOTS`，DSV4 上 fill 自动为 inline），本节第一次在 DSV4 / Pro / PP 上运行 |
| `wo_a` | 保留本地按 checkpoint dtype 建 FP8 块量化参数，删掉上游的加载时 bf16 反量化；`VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=1` + `VLLM_USE_DEEP_GEMM=1` + DeepGEMM linear 后端时 Pro 的 `wo_a` 走 `fp8_einsum`；不是三维 DeepGEMM FP8 布局时第一次调用即报错 |
| ABI | `UKV_PEER_FETCH_ABI_VERSION` 5 → 6 |

**测试框架**（只改框架）：`run_pd_2node.sh` 加 `UKV_DSV4_O_PROJ_FP8`、`UKV_P_DEEP_GEMM`；新 `queue_rb.sh`（R0–R5 及观测用例 `RB_2rec` / `RB_2rec512`）、`queue_rb_agentx.sh`（R6）；AgentX 双机副本 `start_ukv_4p4d_2node.sh` 加 `headrb1`、`UKV_DSV4_O_PROJ_FP8`、`UKV_P_DEEP_GEMM` / `UKV_D_DEEP_GEMM`、`UKV_TOKEN_BUFFER_SLOTS`、`UKV_P_GPU_MEM_UTIL`，`run_sweep_2node.sh` 加 `UKV_MODEL_PATH`（`env.sh` 写死 Flash 路径），`run_case_2node.py` 记录这些变量（原件 `*.pre_rb1`）。精度一律报 `score_longbench.py` 的严格 / 宽松两种口径：FP8 路径更常写成 `**(C)**`，严格口径可解析只有 22–24 / 32。

**用例**（结果在 A 的 `pd_dsv4_run/unified_kv_pp_2node/runs/RB_*`，已拷回 B 同一路径）

| 层 | 用例 | 结果 |
|---|---|---|
| R0 | `RB_0bf` 原生，bf16 O 投影 | 每卡权重 102.24 / 99.41 GiB、KV token 数与 M5b 原生逐个相同；5.14 s / 17.2 ms / 165.3 s（M5b 5.13 / 17.2 / 165.3）；严格 21/21、宽松 24/23（`M5b_1L` 20/18、22/20）；启动内 TV 0.060（M5b A/A 0.060）。**通过** |
| R0' | `RB_0` 原生，FP8 O 投影 | 两段日志 "wo_a checkpoint dtype F8_E4M3: fp8 block quant"，P 选 `DeepGemmFp8BlockScaledMMKernel`，`O_PROJ=1` 下 0 报错；每卡可用 KV 多约 0.9 GiB（P 22.39 / 21.48，D 19.51 / 18.58，即无 bf16 缓存）；TTFT 4.66 s（快于 bf16）、TPOT 17.4 ms、墙钟 149.9 s；宽松 23/24；与 `RB_0bf` TV 0.27 / 0.28（数值路径不同）。**通过** |
| R1 | `RB_1` Unified KV，`auto` | 8 READY，两段各 15 个 C4A 层；101 次 warm release 全部 `ranks=[0..7] expected=8`；8 个 worker "auto -> token, eviction policy hot"、copy mode 9；arena 64 行 × 1084 行，每卡 324 MiB（M5b 按页 3,672 MiB），D 可用 KV 19.2 GiB（M5b 15.0），KV 307,439 / 303,821 token；第二次请求 32/32 命中到边界；7.42 s / 20.8 ms / 283.8 s（M5b 7.17 / 21.3 / 289.4）；宽松 25/18，与 `RB_0` TV 0.068 / 0.057。**通过**（第二次请求的 18 由 `RB_1page` 判为样本噪声） |
| R1p | `RB_1page` 显式按页 | 64 行 × 768 页，每卡 3,672 MiB，D 可用 KV 15.93 GiB；8 READY、quorum 全齐、32/32 命中、性能同 `RB_1`；宽松 24/24；与 `RB_1` TV 0.050 / 0.054。**通过** |
| R2 | `RB_2` + 256 槽 token buffer | 8 个 D worker "256 slots x 15 CSA layers x 64 ids"；READY、quorum、命中与 `RB_1` 逐条相同；0 错误、0 孤儿、0 Xid；D 的 KV 容量不变；宽松 24/22；TV 对 `RB_1` 0.070 / 0.053；TPOT 21.2 ms（`RB_1` 20.8，bs1 下约 +2%）。原定的 `UNIFIED_KV_DEBUG_CHECK_FAULT=1` 在 PP 下死锁（见遗留），PP 用例里去掉。**通过** |
| R2 | `RB_2rec` 观测（miss record，7 窗口 × 64 步，bs1） | 56 行 `UKV token buffer window` 全部 `hits > 0`；12,078,146 个远端 token 命中 6,160,739 个（**51.0%**），`fill_mismatch` 全为 0 |
| R3 | `RB_3S1` | store 命中 = 本地 12,032 / 31,232 / 44,032；125,960 / 326,960 / 460,960 页 **0 差异**；43,670 个 key、167,536 次 get 全部等于 put，0 失败——与 `M5b_3S1` 完全相同；store vs 本地 TV 0.175 / 0.049 / 0.042（12K 页逐字节一致、前 3 token 相同，单样本近似平局）。**通过** |
| R3 | `RB_3S5b` 关闸门 | 34,088 页不同，恰在第 1–30 组；428 次 get ≠ put（M5b 45,776 页、4,912 次：token buffer 让约一半远端 token 不再换页，15 s 延迟窗口内回写变少）。**反例成立** |
| R3 | `RB_3MF` | B 的 store 命中 16,384 / 20,480 = 期望，`pass: true`；A 检查点 10/10；TV 0.032 / 0.095。第二篇 B 段 34.6 s（M5b 3.2 s）是 P 两段对新 token 数做 TileLang JIT（`mhc_pre_big_fuse_with_norm_tilelang`，PP 下串行叠加约 17 s 编译），与 Unified KV 无关。**通过** |
| R3 | `RB_mt` | chat 12,288 / 31,744 / 44,544、tools 12,800 / 32,000 / 44,800（= 回答边界），thinking 12,032 / 31,232 / 44,032（= prompt 边界），与 `M5b_mt` 逐个相同；重算 0/0；90,786 个 key、509,440 次 get 全部一致；TV 7/9 在 0.010–0.066，thinking 12K / 32K 0.170 / 0.220（首 token 相同）。**通过** |
| R4 | `RB_acc` 全栈 | 8 READY、101 次 quorum 全齐、命中与 `RB_1` 逐条相同；导出 170 / 170；宽松 25/25、严格 17/18（`RB_0` 23/24、16/17，`M5b_2L` 23/21、19/16）；两次请求一致 25/32（M5b 原生 24/32）；TV 对 `RB_0` 0.060 / 0.069；restore 28 次 `remote_cancelled`（32×16K 段，`RB_1`、`RB_2` 与旧树 `M5b_2` 都是同样的 28 次）。**通过** |
| R5 | `RB_stress`（30 min，32 并发，store + TB256 + FP8） | 1,405 个请求 **0 错误**，196.9 tok/s，TTFT p50 7.8 s，TPOT p50 71.4 ms；1,406 次 quorum 全齐；广播配对 D 每 TP 35,935、P 567 次，**0 不一致**；导出 2,564 / 2,564，0 TRANSFER_FAIL；restore 1,160 / 1,306 committed（211 `remote_cancelled`、35 timeout，回退重算）；0 非法访问。`M5b_2s`（无 store）283 个、35.8 tok/s、222.8 s、22.2 ms：开 store 后 P 不再饱和，瓶颈转到 D 的 32 路并发解码（同 `M4_stress`）。**通过** |
| R5b | `RB_stress_tb512` | 1,605 个请求 0 错误，226.6 tok/s，6.94 s，71.5 ms；quorum、广播配对（D 36,364 / P 688）、导出 3,117 / 3,117 全部正常。TPOT 与 256 槽相同；吞吐 +14% 来自 P 端 restore 提交率（94% 对 89%），单次运行不足以归因 |
| R5b | `RB_2rec512` 观测 | 12,284,508 个远端 token 命中 8,682,406 个（**70.7%**）；因无可淘汰槽位丢弃的从 1,902,724 降到 41,811；`fill_mismatch` 0；bs1 TPOT 21.2 ms 不变 |
| R5c | `RB_stress_bf`（去掉 FP8） | 1,616 个请求、4 个错误（代理连接池竞争，见遗留），227.2 tok/s，5.75 s，74.1 ms；其余判据同 R5。FP8 的贡献：D 的 TPOT −3.7%（71.4 对 74.1 ms），每卡 KV 多约 0.9 GiB（D 307,439 对 292,423 token） |
| R6 | AgentX p64 ukv-store × 2（`/dockerdata/agentx_repro/runs/sweep_headrb1_2node_pro_pp2tp4_r{1,2}`；FP8、TB256、P / D 0.92 / 0.90、store 256 GB 在 A） | 两次都 `completed`、**0 致命**、0 profiling 错误、handoff 各项失败 0；restore 401/401、388/388；导出 400/400（覆盖 99.8%）、386/386（99.5%，另有 1 个请求在 handoff 与完整导出两次因 `unpinnable_page` 跳过——P 已回收它的部分页，导出拒绝写不完整的前缀）；闸门 3,200 / 3,088 次全部 0 s、0 过期；按步写 2,522/2,522、2,524/2,524。发送窗口总复用 **73.5% / 76.2%**（本地 1.7 / 1.8 + store 71.8 / 74.4；Flash 双机 92%，只作参考）；请求 335 / 322，输出 157.1 / 155.0 tok/s，TTFT 均值 150.6 / 156.2 s，ITL 均值 65.3 / 64.3 ms、p90 83.1 / 81.9 ms；P / D KV 均值 42% / 11%（发送窗口内 P 约 83%）；store 峰值 116 / 115 GB；65 个预热请求各用 54 min。**P 各抢占 20 次**（D 0 次），不满足 "0 抢占"：输入均值 99K、p90 181K、最大 249K token，Pro 每卡只剩约 22 GiB 做 KV，P 的 KV 在发送窗口内基本占满。作为 Pro 的首个 AgentX 基线 |

全部用例 0 孤儿；Xid 只出现在关停之后（ATOMIC 型），运行期 0 条。

**单机补充（B，Flash，按 token 寻址下重跑 store 导出）**：`M3_S1rb` / `M3_MFrb`（PP2 × TP2，`headrb1`）与 10-27 按页的 `M3_S1` / `M3_MF` 逐项相同（66,740 / 173,240 / 244,240 页 0 差异，31,570 个 key、59,264 次 get 全部一致；中间分叉 16,384 / 20,480 = 期望，检查点 10/10）；`CKR_S1` / `CKR_S8_1`（TP4，handoff 导出 + 按步写）与 10-25 的 `CK_S1` / `CK2_S1` / `CK_S8_1` 逐项相同（119,756 / 310,856 / 438,256 页 0 差异，31,097 个 key、117,092 次 get 全部一致）。

**单机 AgentX p128**（B，Flash，`headrb1`，ukv-store，handoff 导出 + 按步写，`/dockerdata/agentx_repro/runs/sweep_headrb1_p128_{token,page}`；不再设 `UKV_D_STAGING_MAX_BYTES`）：

| | 默认（auto → token） | 显式按页 | `headck4` 参照（640 MiB / 分区，r1 / r2） |
|---|---|---|---|
| D staging | 128 行 × 572 行，每事件 42.7 MiB，共 341.9 MiB | 128 行 × 512 页，**每事件 612.0 MiB**，共 4,896 MiB | 每分区 640 MiB |
| 致命 / 抢占 / handoff 失败 / fault 1002 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0（30 min 发送窗口全程无 1002） | 0（旧的 512 MiB 默认在第 20–24 min 出现 1002） |
| restore / 导出 / 按步写 | 1,124/1,124；1,123/1,123（覆盖 99.8%）；5,065/5,065 | 1,001/1,001；999/999（99.8%）；4,892/4,892 | 全部成功 |
| 发送窗口总复用 | **92.3%**（本地 66.3 + store 26.0） | **91.9%**（67.8 + 24.1） | 92.1% / 92.1% |
| 请求 / 输出 tok/s | 992 / 511.9 | 869 / 470.2 | r2：897 / 316 |
| TTFT 均值，ITL 均值 / p90 | 127.0 s，45.1 / 57.5 ms | 154.9 s，39.8 / 50.6 ms | r2：33.7 s，206 ms |
| P / D KV 均值 | 13.1% / 6.6% | 13.1% / 6.4% | |

复用与参照差 0.2 个点以内。D 的 ITL 从约 206 ms 降到 40–45 ms，会话推进变快、P 收到的请求增多，工作点移到 P 端排队（TTFT 上升、吞吐 +49–62%）；两种寻址的差别在单次闭环运行的波动内，不做归因。拆除时 B 上 4 条 ATOMIC 型 Xid，运行期 0 条。

#### 未做 / 遗留

- **PP 下 `UNIFIED_KV_DEBUG_CHECK_FAULT=1` 死锁（M5 的缺陷，rebase 前就有）**：PP > 1 时 fault 共识在 world group 上做 gloo all-reduce（`gpu_model_runner.py` 约第 5596 行），位置在非最后一段返回 `IntermediateTensors`、由 `gpu_worker` 发出激活之前，于是第 0 段卡在 all-reduce、第 1 段卡在接收，第一个真实解码步必然挂住（profile / dummy run 不走这段，启动正常；现场 A 的 `runs/RB_2_checkfault_deadlock`）。以前的 PP 用例都没开过这个开关。修复方向：PP 下改用本段 TP 组做共识，或把 world group 的共识挪到激活发出之后。本节的 PP 用例都不设这个开关，即 D 端不在步内读 fault 状态。
- token buffer：256 槽对 Pro 偏小（命中 51% 对 512 槽 71%，丢弃 190 万对 4 万）；bs1 下开 buffer 的 TPOT 约 +2%，压测下 256 / 512 槽 TPOT 相同，buffer 对解码步时延的收益在这两种负载下都没有显现。
- 压测下 restore 有 8–19% 没有提交（`remote_cancelled` 为主，回退重算，请求成功）；32×16K 段的 28 次在旧树上同样存在。
- R5c 的 4 个请求错误：测试代理 `toy_proxy_server.py` 在复用的 keep-alive 连接上向 D 发请求，恰逢 D 的 uvicorn 在空闲 5 s（`VLLM_HTTP_TIMEOUT_KEEP_ALIVE`）后关闭该连接，读响应头时 `httpcore.ReadError`；请求没进到 D，代理已回 200，客户端看到分块传输不完整。可在代理里对"响应头之前的 ReadError"重试，或把代理连接池的空闲超时设得比 5 s 短。
- P 端 TileLang 对新 token 数形状的冷编译在 PP 下串行叠加（一次约 17 s），预热没覆盖这些形状。
- 框架：B 上某个 worker 卡死时它最后几行日志要到关停才并入 A 的合并日志，`run_pd_2node.sh` 的 READY 计数会少算（`RB_2_checkfault_deadlock` 报 7/8，实际 8 个都 READY）。
- 完整 Pro 的 AgentX 在 P 端 KV 不足：每段 4 卡、每卡约 22 GiB KV，扛不住平均 99K token 的 64 路负载，两次各 20 次 P 抢占，本地前缀命中只剩约 2%，复用几乎全靠 store。要么给 P 更多卡 / 更大 `--gpu-memory-utilization`，要么降并发。
- V3.2 REAP 回归（计划 §3.C L3 #7）没跑：这两台机器上没有 V3.2 / REAP 检查点和参照 fixture。
- 吞吐与时延都是单次运行。
