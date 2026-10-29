# PLAN：Conserve pool 下 Producer 前缀缓存修复（完整计划与进度，2026-10-18 更新）

本文档自包含，供新 session 接手执行。前置工作（方案 B：C4A 页发布前置换）见 `pd_dsv4_run/PLAN_producer_c4a_prefill_permutation.md`；本文取代其 §8。

**一句话现状**：PC1（按 `(layer, block)` 精确作废）和 restore（D 结束时把被挤走的 prompt 页搬回 home，代替原 PC2）已实现并验证。10-18 这一轮完成了 T1–T7 的实验，并完成了 T2、T3、T5 的代码改动：

- **T2 性能**：44K restore 的 P 侧耗时从 0.25 s 降到 43–55 ms，D 侧从 0.35 s 降到 81–89 ms；P 调度器每次 restore 的 CPU 从约 40 ms 降到约 3 ms。期间发现并修复了开启 restore 时 TPOT 上升 25–30% 的问题：根因是 D 为每个请求注册了 P 行表镜像，强制写回走慢速退役路径。改为由 P 按自己的引擎行表规划后，TPOT 与关闭时相同；无复用负载的 TTFT/吞吐代价约 1%，复用负载 TTFT −31%、吞吐 +33%（§3.1）。
- **T1 精度**：restore 不引入额外偏差，重复请求与 C0 的重复请求处于同一 A/A 噪声水平。另外发现：前缀命中路径本身会系统性地改变输出分布，单机原生 vLLM 同样如此，与 restore 和 unified KV 无关，也不是一般的 chunk 边界效应（§3.2）。
- **T3 并发**：bs=4/16、共享前缀、多轮、abort、超时、in-flight 拒绝、注入不一致，全部 0 错误命中；无诊断负载时 restore 100% 提交。restore 有了独立超时（默认 10 s）（§3.3）。
- **T4**：内存压力下没有出现"warm 家块先被回收导致提前截断"，DSV4 的 P 侧命中是全有或全无，合并修复不需要（§3.4）。
- **T5**：restore 默认值、P 端逐请求声明、启动脚本开关、README（§3.5）。
- **T6/T7**：PC4 设计方案和 PC5 根因（bundle 兄弟 key 丢失）（§3.6、§3.7）。

**代码均未提交**（拆分建议见 §3.8）。

---

## 1. 原理

### 1.1 问题本质

单副本池（conserve pool）要求 P+D 合起来只保留一份 KV。D 解码时按自己的 LRU 换页：把要换出的页 V 写进 P 上即将换入页 I 原来所在的槽位（写回交换），I 从此只在 D 上。这个槽位的字节变了，登记在它上面的前缀缓存 key 必须作废，否则下一次命中会读到错误的 KV。

原实现有两个问题叠加：

1. **作废粒度太粗。** 引擎只上报块号，调度器按块作废，并扇出到所有 namespace 池。bundle 布局下一个块装着 21 个 C4A 层各一页，一次写回只改了其中一层的一个槽位，却作废了全部 21 个 key。
2. **被挤走的页再也回不来。** 即使作废精确，被换到 D 上的 prompt 页在 D 结束时随 D 的块一起释放，P 上那个位置的 key 已经没了。多组联合命中取最小值，第一个被换出的页（替换策略保护前 10 页，所以约在第 10 页）就把整条命中截断在 512 token。

### 1.2 修复原则

- **不违背单副本。** 不让 P 长期保留整份副本。原文档的"方案 A"（ownership 回家、P 保留 warm 页租约）会抵消方案 B 的容量收益，不采用。
- **key 必须描述字节的真实位置。** 作废只针对真正被改写的 `(层, 块)` 槽位；字节恢复后再登记。
- **在 D 结束、P 释放请求之前，把每个被挤走的 prompt 页搬回它的原位置（home）。** 此时没有任何读者，home 块仍由该请求持有，搬回后整条 key 链重新成立，然后 P 正常释放，块带着完整 key 进入空闲队列。
- **以 P 引擎自己的行表为准。** 搬运计划由 P 在拷贝前读回引擎真实行表制定，D 只报出它本地持有哪些页；任何不一致（页没有来源、源不在持有块里、别名）都 fail-closed（不登记 key，只损失命中，不会产生错误命中）。

### 1.3 为什么原计划的 PC2（哈希跟着字节走）不可行

各 TP rank 的索引器 top-k 不同（方案 B 的 e2e 已证实），D 的换页决策在每个 worker 上独立做（`worker_lru.py`："a worker owns the page-access signal"），所以各 rank 的写回序列不同。调度器只有一张跨 rank 共享的块表和一套 key，只有当所有 rank 都把同一个 victim 写进同一个槽位时，才能把槽位的 key 改成 victim 的 key，这种情况很少发生。restore 让每个 rank 各自把页搬回同一个 home，从而重新得到跨 rank 一致的状态，绕开了这个问题。

---

## 2. 已完成的工作

### 2.1 PC1：作废精确到 `(group, block)`

数据流：引擎 ring 条目编码层序号，经 worker 映射成 KV group，调度器只删除这个 group 在这个块上的 key。

| 位置 | 改动 |
|---|---|
| `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` | ring 条目 = `(layer << 26) \| destination_block`（`UKV_SWAPPED_RING_BLOCK_BITS=26`、`UKV_SWAPPED_RING_MAX_LAYERS=32`），bit 31 保持为 0，使 -1 空洞哨兵不变；无法编码的条目计入 dropped（主机按溢出处理，清空全部 key）。启动时检查层数 ≤ 32、块数 ≤ 2^26。 |
| `vllm/v1/unified_kv/peer_fetch.py` | `SWAPPED_RING_BLOCK_BITS`、`decode_swapped_ring_entry()`。`drain_swapped_block_ring()` 仍返回原始 ring 字。 |
| `nixl/peer_fetch_negotiation.py` | `drain_swapped_block_rings()` 返回 `(layer_ordinal, block)`。 |
| `nixl/base_worker.py` | `_swapped_slot_groups()`：用 `packed_layout().layer_index_by_name` 把层序号映射成 group id；未知序号按溢出处理。 |
| `vllm/v1/unified_kv/warm_metadata.py` | worker meta 字段改名 `swapped_blocks: tuple[(group_id, block_id), ...]`，跨 rank 取并集。 |
| `nixl/base_scheduler.py`、`connector.py`、`multi_connector.py`、`base.py` | `take_unified_kv_swapped_blocks()` 返回 `set[(group, block)]`。 |
| `vllm/v1/core/sched/scheduler.py` | `_apply_unified_kv_swapped_block_evictions()` 调 `kv_cache_manager.evict_block_keys(slots)`。 |
| `vllm/v1/core/block_pool.py` | 从 `relocate_block_keys` 抽出 `_detach_block_key()`；新增 `evict_block_group_keys(block_id, group_id)`：只删该 group 的 key，其余兄弟 key 保留（必要时提升为 primary），并发出 BlockRemoved 事件。 |
| `kv_cache_coordinator.py` / `kv_cache_manager.py` | `evict_block_keys(slots)`，按 group 找到所属池。 |

`BlockPool.evict_blocks` 的扇出没有删除，因为它仍被 KV 加载失败路径使用；写回路径已经不再调用它。

### 2.2 restore：D 结束时把被挤走的 prompt 页搬回 home

restore 复用归档（archive）的传输通道，作为一种新的事务类型 `kind="restore"`。下面描述的是 10-18 精简后的协议（演进过程见 §3.1）。

**开关**：

- `UNIFIED_KV_APC_RESTORE`：未设置时，守恒池 consumer 默认开启；守恒池 producer 在 `UNIFIED_KV_PRODUCER_APC=1` 时默认开启；`role=auto` 或 conserve 关闭时默认关闭。显式设 1 要求 `UNIFIED_KV=1` 且开启 conserve，显式设 0 关闭。
- P 端还需要 `--enable-prefix-caching`。启动脚本里 `UNIFIED_KV_PD_PREFILL_PREFIX_CACHING=1` 会同时加上 `--enable-prefix-caching` 和 `UNIFIED_KV_PRODUCER_APC=1`。
- 每个请求由 P 声明是否服务 restore：P 只有在 restore、producer APC、前缀缓存三者都开启时，才在 `kv_transfer_params` 里带 `apc_restore: true`（`pull_scheduler._serves_apc_restore`）。D 只对带这个标志的请求发起 restore；不带时（restore 是唯一功能的情况下）直接返回，不记日志。握手字段 `NixlAgentMetadata.apc_restore` 仍作为 worker 侧的第二道检查。
- `UNIFIED_KV_APC_RESTORE_MAX_INFLIGHT`（默认 64）。`UNIFIED_KV_APC_RESTORE_TIMEOUT_S`（默认 10 s）：restore 跨越好几个 P step，P 有 prefill 负载时每个 step 约 1 s；归档仍用 `UNIFIED_KV_ARCHIVE_TIMEOUT_S`（3 s）。

`UnifiedKVConfig.archive_transport_enabled = archive_enabled or apc_restore`。原先只看 `archive_enabled` 的 5 处入口（scheduler、pull_scheduler、pull_worker、staging_provider、archive_scheduler）改为看它。

**协议**（时序）：

```
D 请求结束 (STOPPED / LENGTH_CAPPED)，且 kv_transfer_params 带 apc_restore
  D 调度器 NixlArchiveScheduler.request_finished
    先尝试生成 token 归档 (_start_archive)；不适用时 _start_restore
    → 延迟释放 D 的块，下发 freeze(spec kind=restore)
  D worker prepare_unified_kv_archives
    drain_archive_remaps(wait=True)                  # 写回全部落地
    _plan_unified_kv_restore：报出本 rank 在 restore 层上本地持有的每个整页
      （D 块表中 block > 0 的页，source=decode；必须在 freeze 时调度器持有的块里，
      否则 decode_source_not_held）。不需要 P 行表的镜像。
    → offer：UKV_ARCHIVE_OFFER 通知把这份"持有页清单"发给 P worker；
      给 D 调度器的 offered 事件只带去掉页的计划摘要（_scheduler_plan）
  P worker 收到 OFFER → offer 事件（同样只带摘要）
    （D 在收到答复前每 0.1 s 重发同一份 OFFER，最多 64 次；P 每步才读一次通知。
      2026-10-25 起 P 按内容摘要识别已收下的同字节副本，只重发待发答复，
      不再逐份解码校验清单——否则一步慢了积压的副本更多、下一步更慢，
      见 PLAN_mooncake_store_unified_kv.md §9.16）
  P 调度器 _prepare_restore（凑齐所有 rank 的摘要后）
    校验原请求、prefill id、handoff epoch、prompt 长度
    homes[层] = 原请求块表中持有的整页块（warm 已释放的页为 0）；held[层] = 该层持有的全部块
    → prepare(plans=摘要, homes, held)               # 调度器不经手逐页计划
  P worker _prepare
    _restore_plan：读引擎真实行表（prefill_request_rows，numpy），逐层向量化：
      home > 0 且 行 == home → 原位
      home > 0 且 行 == 另一个块 → 本地搬移（源必须在 held 里，否则 restore_source_not_held）
      home > 0 且 行 == -2（D 拥有）→ 由 D 写回；D 的持有页清单里必须有这一页
      其余（行为 -1/0 等）→ displaced page has no source；行或 home 在层内重复 → alias
      任何一条不成立 → failed → 事务取消，不登记 key
    move_packed_slots：一个 Triton kernel 把全部本地源收集到暂存区，第二个写回 home
      （home 之间可能互为源，形成环）
    本地拷贝完成后才发 ACCEPT（带 writes：每层要 D 写的页和它们的 home），
      因此 D 的写入不会抢先覆盖尚未读出的源
  D worker _write：按 writes 在自己的持有页清单里找到本地块，按层向量化生成 NIXL 描述符，
    WRITE 写进 P 的 home（clean 请求没有 writes 时直接报 sender_done/no_write）
  P 全部 rank done → _restore_keys → kv_cache_manager.restore_block_keys(原请求, C4A groups)
    对持有的整页块补登记缺失的 key（cache_full_blocks + block_mask，已有的 key 不动）
  → ACK → D retire/release → D 发终止通知 → P 正常释放（块带完整 key 进入空闲队列）
```

**为什么由 P 按引擎行表规划**（10-18 的最后一版）：早先的版本由 D 根据它对 P 行表的镜像（`ArchiveSourceMirror`，每次写回交换都更新）制定计划，P 再拿引擎行表核对。但 D 上只要注册了镜像，写回 worker 就必须在退役时逐条回放 remap（`_replays_remaps()`），同时关闭 step 末尾延迟退役的快路径（`_writeback_retire_deferrable()`）。结果是只要开了 restore，D 每个解码 step 都变慢，bs≈1 时 TPOT +25–30%（§3.1）。改成 P 直接按自己的行表规划之后，D 只需报出自己持有哪些页，不再需要镜像（只有生成 token 归档才创建镜像，`_archive_tracks_sources`）；P 的计划也不会再和行表不一致。

P 调度器每条 restore 日志带 `worker_s`（各 rank 最长的 worker 耗时）和 `stages_ms`。后者按阶段列出各 rank 的最大值，单位是距 offer 到达 P worker 的毫秒数，阶段依次为：`prepare`（prepare 命令到达）、`enqueued`（拷贝入队）、`local`（本地拷贝完成）、`accept`、`write`（D 的写入完成通知）、`sender`。

**涉及文件**：

| 位置 | 改动 |
|---|---|
| `vllm/v1/unified_kv/config.py` | `apc_restore`（三态默认）、`apc_restore_max_inflight`、`apc_restore_timeout_s`、`archive_transport_enabled`、校验 |
| `vllm/v1/unified_kv/archive.py` | `ArchivePlan.kind`（restore 计划不带 token/hash，`num_tokens == num_prompt_tokens`，页可以为空）、`from_wire` 快路径 |
| `vllm/v1/unified_kv/c4a_permutation.py` | `move_packed_slots()`（先收集后写回的批量槽位拷贝，Triton kernel 由 `_build_copy_kernel` 构建，CPU 回退），与 `swap_packed_slots` 共用 `_slot_words()` |
| `nixl/archive_scheduler.py` | `_archive_enabled` / `_restore_enabled`；`request_finished` 拆成 `_start_archive` / `_start_restore`，restore 需要 `apc_restore` 标志；`_check_remote_identity`、`_layer_block_sizes`、按 kind 统计 in-flight 和超时；`_validate_frozen` 的 restore 分支（只核对身份，摘要不得带页）；P 侧 `_restore_original`、`_restore_groups`、`_prepare_restore`（homes/held）、`_restore_keys`；缓存各 rank 的 wire 计划；日志带 `kind=`、`worker_s`、`stages_ms` |
| `nixl/archive_worker.py` | `_scheduler_plan()`（restore 摘要）；按 kind 计 in-flight；restore 分支：`_restore_plan`（按引擎行表规划）、`_layer_offsets`、`_restore_move`、`_restore_writes`、`_restore_descriptors`；ACCEPT 带 writes；`start()` 用缓存的 wire 计划快速比较；阶段计时 |
| `nixl/pull_worker.py` | `_plan_unified_kv_restore`（报出本地持有页，含持有检查）、freeze 的 restore 分支（不需要镜像）、`_archive_peer_restore`；只在生成 token 归档时创建源镜像（`_archive_tracks_sources`）；`_poll_archives` 和终止通知在请求被 restore 持有时不做写回排空 / reap |
| `nixl/pull_scheduler.py` | `_serves_apc_restore`，在 `kv_transfer_params` 里声明 `apc_restore` |
| `nixl/metadata.py`、`nixl/base_worker.py` | 握手字段 `NixlAgentMetadata.apc_restore`；P 端 `_serves_apc_restore()`；启动时预编译 restore 拷贝 kernel（`_warm_unified_kv_restore_copy`） |
| `csrc/.../unified_kv_peer_fetch.cu` | `ukv_prefill_request_rows(prefill_request_id) -> int32[layers, pages]`，按 seqlock 方式读取（epoch 前后一致且为偶数，否则报错）；pybind `prefill_request_rows` |
| `nixl/unified_kv_mps_worker.py` | MPS 子进程新增 `request_rows` 命令（直接回 numpy 数组）；ABI 检查要求 `prefill_request_rows`，这也用来拒绝旧二进制（旧二进制 ring 不带层号，会导致漏作废） |
| `vllm/v1/unified_kv/peer_fetch.py` | `PeerFetchProducerHost.installs()` / `request_rows()` |
| `nixl/peer_fetch_negotiation.py` | `request_rows(prefill_request_id) -> {layer: row}`；`UNIFIED_KV_PAGE_HASH` 的安装历史按请求保存、移除时丢弃，conserve 下跳过"安装后被改写"检查（写回本来就会改写） |
| `kv_cache_coordinator.py` / `kv_cache_manager.py` | `restore_block_keys(request, group_ids)` |
| `pd_dsv4_run/run_unified_kv_pd_longbench.sh`、`bench_pd_ttft_tpot.sh` | `UNIFIED_KV_PD_PREFILL_PREFIX_CACHING=1` 开关 |

### 2.3 测试（均已通过）

- **新增/扩展的单测**：
  - `tests/v1/core/test_block_pool_namespaces.py::test_evict_block_group_keys_spares_bundle_siblings`
  - `tests/v1/unified_kv/test_swapped_block_ring.py`：编码往返、worker 序号映射与未知序号按溢出处理
  - `tests/v1/unified_kv/test_warm_metadata.py::test_swapped_blocks_union_and_overflow_across_ranks`
  - `tests/v1/unified_kv/test_c4a_permutation_manager.py::test_overwritten_slot_loses_only_its_key_until_restored`（真实 KVCacheManager，permute×restore 4 组）
  - `tests/v1/unified_kv/test_c4a_permutation.py::test_slot_move_reads_every_source_before_writing`（CPU 和 CUDA：3 环、互换、单向搬移）
  - `tests/v1/unified_kv/test_archive.py`：restore 计划的 wire 校验（不带 token、可以为空）
  - `tests/v1/unified_kv/test_archive_scheduler.py`：P 侧 prepare 只带 homes/held、全部 done 后补登记 key；restore 关闭时拒绝；D 侧在归档关闭时走 restore；P 未声明时 D 静默跳过；带页的摘要被拒；restore 只在自己的超时到期时取消；D 只报出本地持有的整页，并拒绝调度器不持有的块
  - `tests/v1/unified_kv/test_archive_worker.py`：事件只带摘要而 OFFER 带完整清单；P 按行表规划，环形互换加 D 写入的搬回（CPU 张量），用不到的持有页不写；5 种行表无法复原的情况（源不在 held ×2、行重复、行无来源、清单缺 D 拥有的页）拒绝且不拷贝；home 不安全（源不在 held、home 重复）拒绝且不拷贝；D 侧 payload 大小不一致拒绝写入；全部原位时不拷贝
  - `tests/v1/unified_kv/test_config.py`：restore 默认值随角色和 producer APC 变化、显式开启要求 conserve、超时默认值和校验
  - `tests/v1/unified_kv/test_archive_integration.py`：只开 restore 的 consumer 不注册源镜像；被 restore 持有的终止请求不触发写回排空和 reap
- **GPU 内核测试** `tests/kernels/test_unified_kv_peer_fetch.py -k "ring or writeback or request_rows"`：48 个全部通过（含 `test_writeback_ring_entry_names_the_overwritten_layer`、`test_request_rows_follow_warm_marks_and_writeback_swaps`）。
- **CPU 回归**：`tests/v1/unified_kv` + `tests/v1/core`，最终工作树的失败集合与 HEAD 完全相同（88 个，均为环境原有问题，清单见 `pd_dsv4_run/apc_restore_20261017/tools/cpu_regress_preexisting_failures.txt`），1854 个通过。
- **lint**：`uvx ruff@0.14.0`（与 pre-commit 版本一致）。改动文件里剩下的 4 个报错（`peer_fetch_negotiation.py` 的 I001/E501、`unified_kv_mps_worker.py` 和 `peer_fetch.py` 的 SIM115）在 HEAD 上原样存在。

### 2.4 验证结果

**离线复现**（真实代码路径，11817-token 解码 trace，4201 次写回交换）：
`PYTHONPATH=$PWD .venv/bin/python pd_dsv4_run/apc_restore_20261017/tools/repro_pc1_restore.py`

| 场景 | 丢失 key | 其中完好槽位上的 | 第二次命中 |
|---|---|---|---|
| 修复前（按块作废） | 2793 | 1846 | 512 |
| 仅 PC1 | 947（= 恰好 947 个被改写槽位） | 0 | 512 |
| PC1 + restore | 947 个全部补登记 | 0 | 11776（满） |

**端到端**（8×H20，P、D 各 TP=4+EP，NIXL PULL + peer fetch + conserve，`max_model_len=49152`，每个 prompt 先后发两次，`max_tokens=64`、`ignore_eos`；数据在 `pd_dsv4_run/apc_restore_20261017/`）：

| 运行 | 配置 | 第二次 P 侧命中（12K / 32K / 44K） |
|---|---|---|
| R0 | 置换开、restore 关（仅 PC1） | 512 / 512 / 512 |
| R1 | 置换开、restore 开，全页哈希 | 12032 / 32000 / 43264（满，256 对齐） |
| R2 | 置换关、restore 开 | 12032 / 32000 / 43264 |
| C0 | conserve 关（对照：无写回、无需 restore） | 12032 / 32000 / 43264 |

- R1、R2 各 7 个 restore 事务全部 committed，无拒绝。每次补登记 1169–6411 个 key。
- **字节级**（R1，同一实例内比较）：第二次请求命中范围内，全部 42 个 group 的页与第一次 prefill 逐字节一致（只算 C4A：12K 15792、32K 42000、44K 56784 个页，0 不同）。D 收到的页与 P 安装时的哈希 0 不一致（每个请求最多 23992 页）。只有命中边界之后被重算的尾页不同，这是预期的。
- **restore 开销**（R1 / R2，4 rank 合计）：

| prompt | 耗时 | D→P 写入 | P 本地拷贝 |
|---|---|---|---|
| 12K | 50–67 ms | 约 20 MB | 约 24 MB |
| 32K | 180–230 ms | 52–72 MB | 100–123 MB |
| 44K | 240–280 ms | 78–112 MB | 97–123 MB |

  实机上每个 rank 约 19% 的 C4A 槽位被挤走，远高于离线复现的 5%。restore 在响应完成之后执行，不在 TTFT/TPOT 关键路径上，但 D 的块会多持有最多约 0.28 s。（这是 10-17 的数字，10-18 优化后的数字见 §3.1。）
- **输出**：各配置第一次与第二次请求的答案字母一致；唯一例外是 R0 的 12K 第二次翻成 B，这是已知的近似平局 prompt（logprob 差 ≤ 0.25 nat）。答案之后的文本在部分重复请求里很乱（R1 44K："(C)## User# Assistant# User#"，R2 44K："(C).## 8< Respect for the Creative Com…"）。原因很可能是 `ignore_eos` 强制在 EOS 之后继续生成：早上不开前缀缓存的 bench 也出现过同类垃圾（"…step.# 2024-10-17 C C 8 0 0 0…"）。10-18 的 T1 用自然停止和 logprobs 做了严格比较，见 §3.2。

---

## 3. 10-18 这一轮的工作与结果

数据都在 `pd_dsv4_run/apc_restore_20261018/`（脚本说明见 §5.4）。

### 3.1 T2：restore 性能

**代码改动**（按落地顺序）：

1. **P 本地拷贝批量化**。新增 `c4a_permutation.move_packed_slots`：一个 Triton kernel 把全部本地源收集到暂存区，第二个写回 home，取代逐页 `copy_`；每层只做一次张量几何校验。启动时 `_warm_unified_kv_restore_copy` 预编译这个 kernel，否则第一次 restore 会在 serving step 里 JIT 0.3–0.5 s。
2. **精简协议**。逐页计划不再经过调度器：worker 只上报去掉页的摘要（`_scheduler_plan`）；prepare 命令只带 `homes` / `held`；P worker 自己做原来调度器做的持有检查；D 的 decode 源检查放到 D worker 规划时（`_plan_unified_kv_restore`）。
3. **worker 路径向量化**。`_restore_plan`、`_layer_offsets`、`_restore_writes`、`_restore_descriptors` 都按层用 numpy。`request_rows` 改为 MPS 子进程直接回 numpy 数组：原来回的是 `[层 × 固定容量]` 的嵌套 list，再在主机侧复制一遍，每次约 5 ms。
4. **其他**。`ArchivePlan.from_wire` 走快路径；调度器缓存各 rank 的 wire 计划，命令里原样回发，worker 先比较 wire 再决定要不要解码；`drain_archive_remaps` 每个 coordinator 只问一次 `has_pending`。
5. **观测**。调度器日志新增 `worker_s` 和 `stages_ms`（§2.2）。
6. **按行表规划（最终）**。P 按自己的引擎行表决定每页是原地、本地搬移还是由 D 写回，D 只报出本地持有的页，ACCEPT 带回 D 要写的 `writes`；D 不再为 restore 注册源镜像（§2.2，TPOT 排查第 4–5 条）。

**结果**（44K prompt，4 rank）：

| 指标 | 10-17 | 批量拷贝 | 精简协议 | 向量化（R1c） | 按行表规划（最终，R1e） |
|---|---|---|---|---|---|
| P worker prepare CPU，单 rank（微基准，GPU） | 95 ms | 13 ms | — | 6.6 ms | — |
| P 调度器每次 restore 的 CPU（解码 4 个计划、生成 prepare、序列化） | ~40 ms | ~40 ms | 2.6 ms | 2.6 ms | 2.6 ms |
| prepare 命令大小 | 1.1 MB | 1.1 MB | 86 KB | 86 KB | 86 KB |
| 端到端 P 侧耗时（首个 offer 到 ACK，`duration`） | 240–280 ms | 113–117 ms | 61–76 ms | 53–54 ms | **43–55 ms** |
| 端到端 D 侧耗时（freeze 到全部 retired） | 340–365 ms | 172–177 ms | 111–127 ms | 89–95 ms | **81–89 ms** |
| 12K / 32K 端到端 P 侧耗时 | 50–67 / 180–230 ms | 28–33 / 76–83 ms | 19 / 48–58 ms | 21–28 / 35–37 ms | 19–24 / 40–59 ms |

数据来源：10-17 是 R1（`apc_restore_20261017/R1_perm_restore`）；"批量拷贝"是 R1b_batched；"精简协议"是 T1 的 R1b（未做向量化）；"向量化"是 R1c_final；"最终"是 R1e_final（`apc_restore_20261017/`）。微基准为 `apc_restore_20261017/tools/bench_restore_{prepare,cpu,scheduler}.py`。

"精简协议"那一档 44K 的阶段分解（R1b，`stages_ms`）：调度器往返（prepare）约 5.5 ms，worker prepare 约 16 ms（其中 `request_rows` 约 5 ms），D 处理加 DMA（accept→write）约 19 ms，其余是各侧 step 的边界等待。向量化去掉了 worker prepare 里约 10 ms，以及 D 侧 `_write` 里约 7 ms 的 CPU。

**验收**：44K restore ≤ 50 ms，基本达到（最终 P 侧 43–55 ms，D 侧 81–89 ms）。R1c_final 与 R1e_final 都是 7 个 restore 全部提交，第二次请求满命中，命中范围内 114,576 个 C4A 页 0 不同。R1c_final 的阶段分解：prepare 命令在 offer 到达后 16–17 ms 才到（主要是等最慢的 D rank 的 offer；各 rank 的规划和 freeze 时的写回排空耗时不同），worker prepare 约 8 ms，D 处理加 DMA 约 13–15 ms，其余是 done 事件回调度器和 ACK。

**TTFT/TPOT/吞吐（restore 开/关 ABAB）**：`perf_driver.py`，闭环并发 8，每请求 128 token（`ignore_eos`），两个负载：`distinct`（48 条不同的 16K prompt，restore 纯属开销）和 `reuse`（12 条 16K prompt 轮流发 4 遍，第 2–4 遍应命中）。PA1/PA2 开 restore，PB1/PB2 关 restore，交替启动。（排队脚本的 bug 使 warm 负载没生效，A、B 两边相同，不影响对比。）

P 是瓶颈（8 个并发的 16K prefill 在 P 上排队，TTFT 约 12 s），D 实际上一次只解码约 1 个请求（D 日志 `Running: 1 reqs`），所以 D 每个 step 的任何额外 CPU 都会直接计入 TPOT。

| 启动 | restore | distinct：TPOT 均值 / p90 | distinct：TTFT 均值 | distinct：吞吐 | reuse：P 侧命中 | reuse：TTFT 均值 | reuse：吞吐 |
|---|---|---|---|---|---|---|---|
| PB1 / PB2 / PB3 / PB4 | 关 | 13.73–13.79 ms / 14.1–14.2 ms | 12.49–12.51 s | 0.530–0.532 req/s | 1.7–2.5% | 12.1–12.2 s | 0.541–0.545 |
| PA1 / PA2（D 侧镜像版） | 开 | 17.22 / 17.33 ms | 12.36–12.38 s | 0.518 | 14.5% / 35.0% | 10.6 / 8.3 s | 0.577 / 0.718 |
| PA3 / PA4（+ `_poll_archives` 不排空） | 开 | 16.48 / 16.53 ms | 12.44–12.46 s | 0.518 | 12.5% / 35.0% | 11.0 / 8.5 s | 0.572 / 0.720 |
| PA5 / PA6（+ 终止通知跳过 reap） | 开 | 18.17 / 18.01 ms | 12.29–12.32 s | 0.516–0.517 | 24.7% / 24.8% | 8.9 s | 0.642–0.644 |
| PX1（开 restore，但 P 不声明，从不 restore） | 开 | 18.22 ms | 11.82 s | 0.535 | 0% | — | — |
| PX2（restore 超时 50 ms，全部取消） | 开 | 18.23 ms | 12.21 s | 0.520 | 1.6% | — | — |
| PX3（注入：D 不注册镜像） | 开 | 13.52 ms | 12.53 s | 0.530 | — | — | — |
| **PA7 / PA8（最终：按行表规划）** | 开 | **13.71 / 13.71 ms** / 14.1–14.2 ms | 12.61–12.62 s | 0.527 | **33.3%** | **8.39 s** | **0.724** |

**排查过程**：

1. PA1/PA2：开 restore 时，无复用负载的 TPOT 上升 25%。py-spy 显示 D worker 主线程 21% 的时间在 `_poll_archives → drain_archive_remaps`，其中大部分是每个 staging provider 各取一次原生 ledger 快照（`has_pending`）。修复：每个 coordinator 只问一次；请求被 restore 持有时不排空。PA3/PA4 的 TPOT 只降到 16.5 ms。
2. 终止通知在 restore 持有期间每步 reap（8%）。修复：被 archive 持有的请求不 reap。PA5/PA6 反而升到 18.1 ms，说明剩下的开销不在这些调用里。
3. PX1：开 restore 但从不发生 restore，TPOT 也是 18.2 ms。PX2：restore 50 ms 就取消，同样 18.2 ms。开销与 restore 本身和持有时长都无关，只取决于"开了"。
4. 根因：D 为每个请求注册 `ArchiveSourceMirror`。只要有镜像注册，写回 worker 就走 `_replays_remaps()` 的逐条回放退役，并关闭 step 末尾延迟退役（`_writeback_retire_deferrable()`）。PX3 用注入关掉镜像注册，TPOT 回到 13.5 ms，得到证实。
5. 修复：restore 改为由 P 按自己的引擎行表规划（§2.2），D 只报出本地持有的页，不再注册镜像（只有生成 token 归档才注册）。PA7/PA8 的 TPOT 与关闭时相同。

**结论**：restore 开启后，无复用负载的 TPOT 与关闭时相同（13.71 vs 13.73–13.79 ms，在 A/A 范围内）。TTFT 高约 1%（12.61 vs 12.49–12.51 s），吞吐低约 0.8%（0.527 vs 0.530–0.532），两次启动一致，是 P 上 restore 的 CPU 开销（每次 restore P 调度器约 3 ms，P worker 约 7 ms）。复用负载上，restore 把 TTFT 降低 31%（8.39 vs 12.1 s），吞吐提高 33%（0.724 vs 0.545 req/s）。

复用负载的命中率（PA7 为 33%，理论上限 75%）受时序限制：在 P 满载时一次 restore 要 3 个 P step，约 4 s，重复请求如果在前一个实例的 restore 完成、P 释放之前被调度，就命中不到（这期间块仍被持有，`require_free_cache_hits` 不允许共享）。PA1 与 PA2 之间 14.5% 对 35.0% 的差异也说明它对时序敏感。缩短 restore 的 step 往返（§4 第 5 条）能提高这一项。

**策略开关（只对可能复用的请求 restore）**：不做。无复用负载上的代价只有约 1% 的 TTFT/吞吐，TPOT 没有变化；按请求开关需要客户端标注，收益不足以抵消复杂度。如果以后在更高的 P 负载下这 1% 变大，再按 `cache_salt` 或会话 id 加开关。

### 3.2 T1：重复请求的输出精度

**方法**：`pd_dsv4_run/apc_restore_20261018/accuracy_driver.py`。8 条 LongBench-v2 样本各一条（12K、16K、20K、24K、28K、32K、38K、44K），prompt 要求"先逐步解释再给答案"，自然停止（不用 `ignore_eos`），`max_tokens=384`，`logprobs` + `top_logprobs=5`。每条 prompt 在同一实例内先后发两次（第二次命中第一次留在 P 上的前缀）。每种配置启动两次：

- **C0**：conserve 关、P 前缀缓存开（命中路径参照）。
- **R1**：置换开、restore 开。R1a 带全页哈希。
- **R2**：置换关、restore 开。
- **B0**：conserve 开、P 前缀缓存关，两次都完整 prefill（确定性基线）。

另外两个对照：**SA1 / SA0** 是单机原生 vLLM（无 P/D、无 unified KV，TP=4），前缀缓存分别开/关。

**指标**（`compare_accuracy.py`）：到第一个不同 token 为止（含该位置）两次请求的上下文完全相同，所以逐位置比较 top-5 分布的总变差（TV）是纯数值偏差。表中为 8 条 prompt 的均值。

| 运行 | 请求 1 与请求 2 同实例比较：首 token TV | 共享上下文上的平均 TV |
|---|---|---|
| C0a / C0b（命中 vs 未命中） | 0.31 / 0.33 | 0.34 / 0.33 |
| R1a / R1b（命中 vs 未命中） | 0.36 / 0.34 | 0.40 / 0.31 |
| R2a / R2b（命中 vs 未命中） | 0.28 / 0.30 | 0.27 / 0.24 |
| B0a / B0b（未命中 vs 未命中） | 0.15 / 0.07 | 0.08 / 0.06 |
| SA1（单机，命中 vs 未命中） | 0.43 | 0.24 |
| SA0（单机，未命中 vs 未命中） | 0.15 | 0.11 |

| 跨实例比较（同一请求） | 平均 TV |
|---|---|
| 命中 vs 命中：C0a↔C0b 0.11，R1a↔R1b 0.07，R2a↔R2b 0.17（A/A） | 0.07–0.17 |
| 命中 vs 命中：R1/R2 ↔ C0（8 组） | 0.07–0.18 |
| 未命中 vs 未命中（各配置的请求 1） | 0.05–0.13 |
| 命中 vs 未命中（任一配置请求 2 ↔ B0a 请求 2） | 0.20–0.32 |
| 单机：SA1 请求 2（命中）↔ SA0 请求 2（未命中） | 0.26 |

**结论**：

1. **restore 不引入额外偏差。** R1/R2 的重复请求与 C0 的重复请求之间的差异（0.07–0.18）落在命中请求自身的 A/A 范围（0.07–0.17）内；R1/R2 的"请求 2 vs 请求 1"与 C0 处于同一水平。没有 EOS 前就退化的样本：重复短语循环在所有配置（包括 C0 和 B0 的未命中请求）里出现率相近，内容连贯，是贪心解码在同两条 prompt（16K、28K）上的固有行为。T1 按计划的验收标准（与 C0 同一噪声水平）通过。
2. **前缀命中路径本身会系统性改变输出分布（新发现，与 restore 无关）。** 命中与未命中之间的差异（0.20–0.40）明显大于各自的 A/A 噪声（约 0.1），而且方向一致。例如 20K 那条：未命中时首 token "The" 的概率在所有实例里都是 0.91–0.94，命中后 "Let" 变成 0.70–0.93。单机原生 vLLM（SA1/SA0）同样如此，所以这是 vLLM 的 DSV4 前缀缓存行为，不是 unified KV 或 restore 引入的。最可能的机制是 fp8 KV 加 chunk 边界：完整 prefill 时，prompt 末尾的 token 在同一个 chunk 内互相 attention，用的是刚算出来的高精度值；命中后，这部分前缀只能从缓存里的 fp8 副本读取。但 SAc（单机、无前缀缓存、`--max-num-batched-tokens 4096`）否定了这个解释：只把 chunk 从 8192 改成 4096，与 SA0 的差异只有 0.07–0.13（噪声水平），而命中与未命中的差异是 0.21–0.26。所以偏移不是一般的 chunk 边界效应，而是命中路径特有的：在长缓存前缀上只重算很短的最后一个 chunk（45–135 token）。可能是短 chunk 走了不同的 kernel 路径，也可能是命中时某些状态（压缩器 / indexer）没有完全复原。这一点需要单独排查（§4）。
3. **实例内也不完全确定。** B0（两次都完整 prefill）同实例 TV 仍有 0.06–0.08，单机 SA0 为 0.11（上一份文档记录的跨实例差异之外，实例内同样存在）。所以任何精度比较都必须有 A/A 基线。

### 3.3 T3：并发与健壮性

**驱动**：`concurrency_driver.py`。一次启动顺序跑 5 个场景，每个场景两轮，第二轮在第一轮全部返回、等 5 s 后发出：

- `distinct:4:16000`、`distinct:16:8000`：不同文档并发。
- `shared:8:16000`：同一文档、8 个不同问题并发。
- `multiturn:8:12000`：第二轮把第一轮的回答和一个新问题接在后面。
- `abort:8:12000`：第一轮流式读 8 个 chunk 后断开（D 侧 abort，不 restore），第二轮正常重发。

每个请求 128 token，`ignore_eos`。CC1–CC4 跑的是 D 侧镜像版的规划，CC5/CC6 是最终的"P 按行表规划"版本。**分析**：`analyze_concurrency.py`。字节核对用全页哈希：第二轮从第 0 页起与第一轮落在同一物理块上的连续页就是缓存命中，其字节必须与第一轮相同。

| 启动 | 条件 | restore 结果 | 第二轮命中（distinct bs=4 / bs=16 / multiturn） | 字节核对 |
|---|---|---|---|---|
| CC1 | 全页哈希 | 32 提交，49 超时取消 | 0% / 35% / 51% | 202,640 页，0 不同；D 收到的页 77,956 页与 P 一致 |
| CC4 | 无诊断 | **81/81 提交**，0 拒绝 | **99.1% / 98.0% / 97.8%** | （无哈希） |
| CC2 | 全页哈希，restore 超时 30 ms，in-flight 上限 2 | 11 提交，130 超时，14 次 in-flight 拒绝 | 0% / 17.5% / 16.1% | 85,340 页，0 不同 |
| CC3 | 全页哈希，注入"D 少报一页" | 5 提交（计划为空的请求），76 次 fail-closed | 0% / 6.5% / 16.1% | 52,020 页，0 不同 |
| **CC6**（最终设计） | 无诊断 | **81/81 提交**，0 拒绝 | **99.1% / 98.0% / 97.8%** | （无哈希） |
| **CC5**（最终设计） | 全页哈希 | 73 提交，8 超时（哈希卡顿使个别 restore 超过 10 s） | 0% / 98.0% / 0% | **243,440 页，0 不同**；D 收到的页 78,936 页与 P 一致 |

- **0 错误命中**：两种规划版本下，所有超时、取消（包括 prepare 之后的取消）、in-flight 拒绝、abort、注入不一致的情况下，字节核对都是 0 不同（合计 583,440 页）。
- **CC1/CC5 的超时是诊断负载造成的**：全页哈希在每次安装时同步哈希所有 group 的所有页，P worker 每秒写约 1.6 万行日志，offer 通知被压住 3 s 以上。CC4/CC6 去掉哈希后 100% 提交。
- **并发下 restore 会排队**（CC4，D 侧 freeze→release）：p50 0.14 s，p90 3.8 s，最大 4.1 s。阶段日志显示 P 在 prepare 阶段排队 1.0–1.3 s（等其他请求的 prefill step），D 的写入阶段排队约 0.5 s（等 decode step）。按原来 3 s 的归档超时，约 10% 会被取消，所以给 restore 单独加了 `UNIFIED_KV_APC_RESTORE_TIMEOUT_S`，默认 10 s。restore 在响应之后执行，等待只是让 D 晚释放该请求的本地块。
- **shared 场景第二轮只命中 37%**（CC4、CC6）：8 个同文档请求并发，`require_free_cache_hits` 只允许命中无人持有的块；第一轮留下了 8 份副本，但 bundle 布局下各 C4A group 各自挑"第一个空闲副本"，并发时彼此错开，命中被截断。这是 PC4 的问题（§3.6），restore 本身全部提交。
- **abort**：abort 的请求不 restore（只对 STOPPED / LENGTH_CAPPED 发起），第二轮命中只剩约 1900 token/请求（被挤走页的 key 丢了），字节核对 0 不同。
- **warm release 竞态**：镜像版的自然运行（CC1、CC2、CC4）中"行表与计划不一致"的次数为 0，CC3 中的 150 次全部来自注入。最终设计由 P 直接按行表规划，不再有这种不一致；CC5/CC6 的取消原因只有 `timeout` 和 `remote_cancelled`，没有任何 fail-closed（"清单缺 D 拥有的页"、"页没有来源"）。不需要额外的等待逻辑。
- **租约**：P worker 在 restore 事务持有请求期间会续租（`base_worker` 中 `archive.holds_request(req_id)` 分支），所以"restore 进行中 P 租约到期"在设计上不会释放块；调度器侧若原请求已退役则 `producer_request_retired`，事务取消，只丢 key。
- **抢占**：D 侧被抢占的请求不是 STOPPED / LENGTH_CAPPED，不发起 restore（与 abort 同一路径），未单独做端到端测试。

### 3.4 T4：内存压力下 warm 页"家块被回收"

**方法**：`pressure_driver.py`。P 用 `--num-gpu-blocks-override 38000`，容量约 99.7K token（正常是 694K）。对每个 X：先发新文档 A（约 20K token），再顺序发 X 个不同的 20K 填充 prompt，最后重发 A，记录 A 第二次的 P 侧命中。每次请求 64 token。

| 填充数 X（填充 token） | PR_C0（conserve 关） | PR_R1（置换 + restore） | PR_R2（restore，无置换） |
|---|---|---|---|
| 0 | 19456 / 19544 | 19456 / 19544 | 19456 / 19544 |
| 1（19.5K） | 19712 / 19786 | 19712 / 19786 | 19712 / 19786 |
| 2（38.6K） | 19200 / 19367 | 19200 / 19367 | 19200 / 19367 |
| 3（59.2K） | 0 | 0 | 0 |
| 4（77.9K） | 0 | 0 | 0 |
| 5（97.8K） | 0 | 0 | 0 |

**结论**：

1. **R1、R2 与 C0 的淘汰曲线完全相同**（两次 conserve 运行各 28 个 restore 全部提交），没有观察到"warm 家块先被回收、命中提前截断"。
2. **DSV4 的 P 侧前缀缓存是"全有或全无"的**：所有命中都是满命中或 0，没有部分命中。原因在 hybrid 结构：SWA 和压缩器 state 这类滑动窗口 group 只缓存最后一个窗口的块（prefill 过程中窗口外的块已回收），所以只有 prompt 末尾这一个边界可以命中。只要 prompt 的任意一个块被回收，整个命中就没了；warm 块比 cold 块早释放几秒，在顺序流量下它们在 LRU 空闲队列里的位置几乎一样，淘汰点也一样。
3. 并发流量下，warm 块会比同请求的 cold 块"老"一个解码时长，淘汰点可能略微提前，但仍然是整条命中一起丢，与 C0 的差别只是早晚，不是部分截断。
4. **决定**：原 PC3 的"合并到新块"（restore 事务里为家块已被回收的 warm 页分配新块，由 D 写入）目前没有必要，不实现。若以后滑动窗口 group 改为保留中间边界的窗口块（使部分命中成为可能），再重新评估。

### 3.5 T5：默认值、启动脚本与文档

- **默认值**（`config._parse_unified_kv_config`）：`UNIFIED_KV_APC_RESTORE` 改为三态。未设置时：守恒池 consumer 开启；守恒池 producer 在 producer APC 开启时开启；其余情况关闭。显式值优先，显式设 1 仍要求 conserve。D 端默认开启是安全的：只有 P 在 `kv_transfer_params` 里声明 `apc_restore` 时才会发起，否则 `request_finished` 直接返回、不记日志；D 上不再为 restore 注册源镜像，所以开启本身没有每步开销（PA7/PA8 的 TPOT 与关闭时相同，§3.1）。
- **P 端声明**：`pull_scheduler._serves_apc_restore`（restore、producer APC、`enable_prefix_caching` 三者都开）。
- **超时**：新增 `UNIFIED_KV_APC_RESTORE_TIMEOUT_S`（默认 10 s，理由见 §3.3）。
- **启动脚本**：`run_unified_kv_pd_longbench.sh` 和 `bench_pd_ttft_tpot.sh` 新增 `UNIFIED_KV_PD_PREFILL_PREFIX_CACHING=1`：P 加 `--enable-prefix-caching`，`UNIFIED_KV_PRODUCER_APC` 默认设为 1（可被显式值覆盖）。原来的 `UNIFIED_KV_PD_PREFILL_EXTRA_ARGS="--enable-prefix-caching"` 写法仍然有效。
- **文档**：`README_UNIFIED_KV.md` §7 增加 producer APC 与 restore 一段，环境变量表增加 `UNIFIED_KV_PRODUCER_APC`、`UNIFIED_KV_PRODUCER_C4A_PERMUTE`、`UNIFIED_KV_APC_RESTORE`、`UNIFIED_KV_APC_RESTORE_MAX_INFLIGHT` / `UNIFIED_KV_APC_RESTORE_TIMEOUT_S`。`docs/getting_started/unified_kv_dsv4_env_setup.md` 只在 `exp/unified-kv-miss-rate-study` 分支上，本分支没有，未改；该分支合入时需要补上同样的变量说明。

### 3.6 T6（PC4）：解码期间的并发命中——设计方案（研究结论，未实现）

**现象**：conserve + producer APC 下 `BlockPool(require_free_cache_hits=True)`，前缀命中只能落在 `ref_cnt == 0` 的块上（`block_pool.py` `get_one_block(require_free=True)`）。一个请求还在 D 上解码时，它的 cold 页仍由 P 持有，且是写回目标，所以同前缀的新请求在 P 上命中为 0。CC4 的 `shared` 场景直接体现了这一点：8 个共享 16K 文档的请求并发，第二轮只命中 37%；`distinct` 和 `multiturn` 的第二轮在 98–99%。bundle 布局还有一层叠加效应：每个 C4A group 各自挑"第一个空闲副本"，多个副本并存时不同 group 可能挑到不同的物理块，bundle 一致性检查会截断命中。

**为什么不能直接放开**：被持有块里的 cold 槽位随时可能被 D 写回改写。共享读者在 attention 读取期间，槽位内容可能变成别的页（写回交换）；PC1 只能事后作废 key，没法保护正在读的请求。

**方案**（按块冻结写回，按需付出远端读取代价）：

1. **冻结协议**。P 调度器想让新请求 B 命中正在解码的请求 A 的前缀块时，先向 A 所在的 D 发 `FREEZE(prefill_request_id, layer, pages[0:k))`。D worker 等 A 在这些页上已排队的写回全部退役（复用 `drain_archive_remaps(wait=True)` 的语义），然后把这些页标为只读：此后命中这些页走"拒绝换页、临时读取"路径（peer fetch 只读拉取，不交换），并回 `FROZEN(k')`，`k'` 为实际冻结到的页数（遇到已被挤走的页即停止）。
2. **P 侧命中放宽**。`BlockPool` 增加按块的 `frozen` 标记（或者按 `(group, block)` 槽位标记）：`require_free` 只拦未冻结的被持有块。B 的命中长度取 `min(k', 现有 key 链)`；已被挤走的槽位 key 早已被 PC1 作废，命中自然截断在那里。
3. **D 侧替换策略**。`worker_lru` 的 victim/incoming 选择跳过只读页；只读页缺页时只做临时读，不占 D 的常驻预算。
4. **解冻**。A 结束时 restore 照常进行（冻结页从未被挤走，不在计划里）；B 结束、A 结束后，块的 `frozen` 随引用计数归零清除。
5. **代价与风险**：冻结页的远端读取变多，A 的 TPOT 上升；冻结握手增加 B 的 TTFT（一次 D 往返，约 1–2 个 D step）；需要处理 A 在冻结途中结束或被 abort 的竞态（以 FROZEN 的 epoch 为准，超时则 B 不命中）。
6. **验证**：同前缀并发请求的 P 侧命中从 0 提升到冻结长度；`UNIFIED_KV_PAGE_HASH_ALL` 下命中范围 0 不一致；A 的 TPOT 回归在 A/A 噪声内（或明确记录代价）。

工作量估计 5–8 天（协议、D 侧只读页路径、调度器标记、测试）。在共享 system prompt 的多 agent 负载上收益最大；单会话重复请求（restore 已覆盖）收益为零。

### 3.7 T7（PC5）：CPU offload 命中为 0——根因（排查结论，未修）

原计划的解释（offloader 看不到 C4A 哈希）不成立，复现里根池上 184/184 个 C4A 哈希可见。代码排查找到三个叠加原因，第一个足以单独把命中压到 0：

1. **bundle 兄弟 key 丢失（主因）**。bundle 布局下一个物理块装 21 个 C4A 层各一页，挂 21 个 `(hash, group)` key：第一个存在 `block.block_hash`，其余 20 个存在 `BlockPool.cached_block_hashes_by_block[block_id]`（`block_pool.py` `_insert_block_hash`）。`SimpleCPUOffloadScheduler._prepare_eager_store_specs`（`simple_kv_offload/manager.py`）只读 `gpu_block.block_hash`。处理第 2..21 个 C4A group 时，看到的是同一个物理块、同一个 primary 哈希，判定"已在 CPU 缓存"就跳过了。结果 CPU 侧只有一个 C4A group 的 key。CPU coordinator 是普通的 hybrid coordinator，`find_longest_cache_hit` 要求所有 group 都命中，所以命中为 0。lazy 模式（`_prepare_lazy_store_specs` 读 `node.block_hash`）有同样的问题。
2. **CPU coordinator 不认 bundle**。即使把兄弟 key 都登记到同一个 CPU 块上，加载时 hybrid coordinator 也会给每个 group 分配不同的 GPU 块；而 bundle 布局要求 21 个 C4A group 的第 k 页落在同一个物理块（要走 `C4ABundleAllocator.install_hit_blocks`）。CPU 帧按整帧拷贝（packed，`block_stride`），所以正确的做法是"一个 CPU 帧对应一个 GPU bundle 块"，并且所有兄弟 key 都指向这个帧。
3. **eager 模式漏存最后一个 chunk**。eager 只存"上一步已确认算完"的块；P/D 的 producer 请求（`max_tokens=1`）在最后一个 prefill chunk 的同一步就结束了，`request_finished` 在没有在途 store 时直接清理状态（代码里有 `TODO: flush on finish`）。P 的 chunk 为 8192 token，所以每个 prompt 的最后最多 8192 token 永远不会被 offload。另外，开启置换时 WP6 让 C4A group 完全不进 eager store。

**修复方向**（估计 4–6 天）：

- store 时把一个块的全部 key（primary 和 `cached_block_hashes_by_block`）登记到同一个 CPU 帧。
- CPU 侧 coordinator 对 bundle group 共享帧，加载时经 bundle allocator 安装命中块。
- `request_finished` 时对未存的已计算块先 `touch` 再在下一步 flush（必须先 pin，否则调度器释放后块可能被重新分配）。
- 置换开启时，在置换完成后再存 C4A group（替代 WP6 的整体排除）。

验收沿用原计划：offload 开启时，重复请求在 GPU 未命中的部分从 CPU 命中，字节核对 0 不一致。

### 3.8 T8：提交准备（未提交）

- **验证**：CPU 回归的失败集合与 HEAD 相同（88 个，1854 通过）；GPU 内核测试 48 个通过；`test_c4a_permutation.py -k slot` 在 CUDA 上通过；lint 无新增报错（§2.3）。
- **AGENTS.md 约束**：本分支是 fork 上的私有特性分支（大量 unified KV 代码不在上游），不应向 `vllm-project/vllm` 开 PR。按 AGENTS.md，提交前必须由人逐行 review、自己跑相关测试，提交说明写明 AI 协助（`Co-authored-by: Claude`）。
- **拆分建议**（三份，按依赖顺序；共享文件需要按 hunk 拆，`git add -p`）：
  1. **方案 B：C4A 页发布前置换**：`vllm/v1/unified_kv/c4a_permutation.py`（不含 `move_packed_slots` / `_build_copy_kernel`；`_slot_words` 被 `swap_packed_slots` 用到，留在这一份）、`bundle_allocator.py`、`handoff.py`、`warm_pages.py`、`warm_metadata.py` 中的候选部分、`scheduler.py` 的 `_connector_finished` 置换插入点、`base_scheduler.py` / `base_worker.py` 的置换部分（`_apply_unified_kv_c4a_permutations`、`_init_unified_kv_c4a_permutation`）、`kv_cache_manager.py` / `kv_cache_coordinator.py` 的置换部分、`simple_kv_offload/manager.py`（WP6）、`config.py` 的 `producer_c4a_permute`；测试 `test_c4a_permutation*.py`、`test_c4a_bundle_allocator.py`、`tests/v1/simple_kv_offload/test_scheduler.py`。
  2. **PC1：按 `(group, block)` 作废**：`.cu` 的 ring 条目编码、`peer_fetch.py` 的 `decode_swapped_ring_entry`、`peer_fetch_negotiation.py` 的 `drain_swapped_block_rings`、`base_worker._swapped_slot_groups`、`warm_metadata.py` 的 `swapped_blocks`、`base.py` / `multi_connector.py` / `connector.py` / `base_scheduler.py` 的 `take_unified_kv_swapped_blocks`、`scheduler._apply_unified_kv_swapped_block_evictions`、`block_pool.evict_block_group_keys` / `_detach_block_key`、coordinator / manager 的 `evict_block_keys`；测试 `test_swapped_block_ring.py`、`test_block_pool_namespaces.py`、`test_warm_metadata.py` 的并集测试、内核测试的 ring 用例。必须和重编译的扩展一起发布（ABI 检查会拒绝旧二进制）。
  3. **restore**：`archive.py`、`archive_scheduler.py`、`archive_worker.py`、`pull_worker.py`、`pull_scheduler.py`、`metadata.py`、`base_worker.py` 的 `_serves_apc_restore` / `_warm_unified_kv_restore_copy`、`.cu` 的 `prefill_request_rows`、`unified_kv_mps_worker.py`、`peer_fetch.py` / `peer_fetch_negotiation.py` 的 `request_rows` 和页哈希历史、coordinator / manager 的 `restore_block_keys`、`config.py` 的 `apc_restore*`、`staging_provider.py`、`c4a_permutation.move_packed_slots`、两个启动脚本、README；测试 `test_archive*.py`、`test_config.py`、内核测试的 `request_rows` 用例。`.cu` 和 MPS ABI 检查同时覆盖 PC1 和 restore，两份如果分开发布，扩展要按第三份的版本构建。
- 实验脚本和数据（`pd_dsv4_run/apc_restore_2026101{7,8}/`、两份 PLAN）不进上述提交。

---

## 4. 剩余工作

按优先级排列：

1. **review 与提交**（§3.8）。由人逐行 review，按三份拆分提交；PC1 和 restore 依赖重编译的扩展。
2. **PC4：解码期间的并发命中**（§3.6 的冻结协议，5–8 天）。在共享前缀并发的负载上收益最大（CC4 的 `shared` 场景第二轮只有 37%）。
3. **PC5：CPU offload 与 bundle 布局兼容**（§3.7，4–6 天）。
4. **前缀命中的数值偏移**（§3.2 结论 2）：上游 vLLM DSV4 前缀缓存的行为（单机同样存在），不属于本计划，但偏移量（首 token TV 约 0.25，噪声约 0.1）大到值得单独排查。SAc 已排除"一般的 chunk 边界效应"。下一步的判别实验：单机、无前缀缓存，让最后一个 chunk 恰好与命中时相同（同一条 prompt，`--max-num-batched-tokens` 设成命中长度，使最后一个 chunk 也只有 45–135 token）。如果这样也复现偏移，问题在短 chunk 的 kernel 路径；如果不复现，问题在命中时的状态复原（压缩器 state、indexer 缓存、SWA 窗口块）。
5. **restore 延迟的进一步下降**（可选）：现在主要由 P 和 D 的 step 边界等待构成（P 有 prefill 负载时单次排队可达 1 s 以上）。如果要再降，方向是减少 P 调度器往返（例如让 P worker 在 handoff 时就拿到 homes/held，收到 offer 后直接 prepare，调度器只在提交时登记 key）。
6. **T4 的合并修复**：当前不需要（§3.4）；滑动窗口 group 若改为保留中间边界的窗口块，需重新评估。

---

## 5. 操作手册

### 5.1 环境

- Python 一律用 `.venv/bin/python`；安装依赖用 `uv pip install ... --python .venv/bin/python`。nixl 1.3.0 已装进 venv；py-spy 0.4.2 也装进了 venv（排查挂起时用 `.venv/bin/py-spy dump --pid <pid>`）。
- MPS daemon 在 `/tmp/ukv-mps/pipe`；包装脚本每次运行前会重启它。
- 分支 `unified_kv_deepseekV4_flash`（HEAD `7df816aa60`），所有改动未提交。早期未提交的实验改动已保存在 `exp/unified-kv-miss-rate-study`（提交 `65bcc106af`）。

### 5.2 重编译 peer-fetch 扩展（改了 `.cu` 之后）

```bash
cd csrc/unified_kv_peer_fetch
TORCH_CUDA_ARCH_LIST=9.0 ../../.venv/bin/python setup.py build_ext --inplace
cp unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so ../../.venv/lib/python3.12/site-packages/
```

运行时加载的是 site-packages 里的 `unified_kv_peer_fetch`。旧二进制备份在 `/tmp/pcfix/unified_kv_peer_fetch.installed-20261008.so`。`UKV_WRITEBACK_MAX_ENTRIES` 保持 32，与旧二进制一致。10-18 没有改 `.cu`。

### 5.3 单测与回归

```bash
# conserve 默认开启时，很多测试的配置校验会失败（HEAD 上就如此），所以关掉
UNIFIED_KV_CONSERVE_POOL=0 CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q \
  tests/v1/unified_kv/test_archive.py tests/v1/unified_kv/test_archive_scheduler.py \
  tests/v1/unified_kv/test_archive_worker.py tests/v1/unified_kv/test_swapped_block_ring.py \
  tests/v1/unified_kv/test_c4a_permutation.py tests/v1/unified_kv/test_c4a_permutation_manager.py \
  tests/v1/core/test_block_pool_namespaces.py tests/v1/unified_kv/test_warm_metadata.py \
  tests/v1/unified_kv/test_config.py
# GPU 内核（ring / writeback / 行表读回）和槽位拷贝
.venv/bin/python -m pytest -q tests/kernels/test_unified_kv_peer_fetch.py -k "ring or writeback or request_rows"
UNIFIED_KV_CONSERVE_POOL=0 .venv/bin/python -m pytest -q tests/v1/unified_kv/test_c4a_permutation.py -k slot
```

`test_config.py` 有 30 个、`test_warm_metadata.py` 有 3 个失败，HEAD 上同样失败，与本工作无关（都在 88 个原有失败里）。

**回归对照**：

- 运行 `pd_dsv4_run/apc_restore_20261017/tools/regress.sh <tree> <out>`，把 `FAILED/ERROR tests/...` 集合与 `cpu_regress_preexisting_failures.txt`（HEAD 上的 88 个）比较。HEAD 的干净 worktree 在 `/tmp/pcfix/base`，不需要时用 `git worktree remove /tmp/pcfix/base` 清理。
- **端到端运行期间改代码**：各引擎只在启动时 import，正在跑的引擎不受影响，但下一次启动会读到磁盘上的代码。这一轮的做法是：在 `/tmp/ukv-dev`（`vllm/`、`tests/`、`pd_dsv4_run/*.py` 的副本）里改、用 `PYTHONPATH=/tmp/ukv-dev` 跑单测，等某次启动进入稳态后再用"拷到临时文件再 `mv`"的方式同步回主树。正在执行的 bash 脚本同理，只能用 `mv` 原子替换，不能原地编辑。

### 5.4 端到端

两套包装脚本：

- `pd_dsv4_run/apc_restore_20261017/run_restore.sh <name> <permute> <restore> [VAR=val ...]`：原来的 restore 检查（12K/32K/44K 各两次，`restore_driver.py`），分析用同目录 `analyze.py`。
- `pd_dsv4_run/apc_restore_20261018/run.sh <name> <conserve> <apc> <permute> <restore> [VAR=val ...]`：通用版。driver 默认 `accuracy_driver.py`，用 `UKV_DRIVER=<path>` 换成其他 driver；`UKV_P_BLOCKS=<n>` 给 P 加 `--num-gpu-blocks-override`。

| 脚本（`apc_restore_20261018/`） | 用途 | 分析 |
|---|---|---|
| `accuracy_driver.py` | T1：8 条 prompt × 2 次，自然停止，带 logprobs | `compare_accuracy.py <run>...` |
| `concurrency_driver.py` | T3：并发场景（`UKV_CC_SCENARIOS`） | `analyze_concurrency.py <run>`（字节核对需全页哈希） |
| `pressure_driver.py` | T4：内存压力（`UKV_PR_FILLERS`、`UKV_PR_LENGTH`） | 直接看 `outputs.jsonl` |
| `perf_driver.py` | T2：闭环 TTFT/TPOT/吞吐（`UKV_PERF_WORKLOADS`） | `compare_perf.py <run>...` |
| `run_standalone.sh <name> <prefix_caching> [serve args]` | 单机原生 vLLM 对照（GPU 0-3） | `compare_accuracy.py` |
| `inject_drop_page/sitecustomize.py` | 故障注入：D 每层少报一页（`UKV_INJECT_RESTORE_DROP=1`，并把目录放到 `PYTHONPATH` 最前；作用于镜像版规划） | 看 restore 拒绝原因 |
| `inject_no_mirror/sitecustomize.py` | 诊断：D 不注册源镜像（`UKV_INJECT_NO_MIRROR=1`），用于确认 TPOT 开销来源 | `compare_perf.py` |
| `queue_*.sh` | 这一轮的排队脚本（参数列表里用 `_` 代替空格） | — |

- 各运行目录：`C0a/C0b/R1a/R1b/R2a/R2b/B0a/B0b/SA0/SA1/SAc`（T1）；`CC1-CC4`（T3，镜像版）、`CC5/CC6`（T3，最终版）；`PR_C0/PR_R1/PR_R2`（T4）；`PA1-PA8`、`PB1-PB4`、`PX1-PX3`（T2 性能与 TPOT 排查，PA7/PA8/PB4 为最终版；`PA5_aborted_duplicate` 是排队脚本重复启动造成的作废运行）；另有 `apc_restore_20261017/R1b_batched`、`R1c_final`、`R1e_final`（T2 延迟，R1e 为最终版）。
- 包装脚本固定了：`max_model_len=49152`、D 的 `gpu_memory_utilization=0.78`（0.85 时 CUDA graph 捕获 OOM）。
- 端到端里看 restore：`rg "kind=restore" prefill.log`，committed 行的 `stages_ms` 给出各阶段耗时；拒绝原因在 `status=cancelling|rejected` 行的 `reason=`。

### 5.5 已知陷阱

- **跨实例和实例内都有数值不确定性。** 每次服务启动后，prefill 中 token 2048 之后的 KV 字节都不同（稀疏 top-k 从这里开始真正筛选，`index_topk=512` × 压缩比 4）；同一实例内两次完整 prefill 的输出分布也有差异（§3.2）。字节比较只能在同一实例内做，精度判断必须有 A/A 基线。
- **前缀命中会系统性改变输出分布**（§3.2），比较"命中 vs 未命中"时这不是回归。
- **12K 测试 prompt（`66f9625f`）的答案是近似平局**，不能当作回归证据。
- **`ignore_eos` 会在答案之后产生垃圾文本**，比较输出时用自然停止。
- **全页哈希（`UNIFIED_KV_PAGE_HASH_ALL=1`）在并发下会把 P worker 卡住数秒**，导致 restore 超时。只用于字节核对，不要拿来测延迟或提交率。
- **C0（conserve 关）的第一个请求要 150 s 左右**（一次性预热），之后正常。
- **`UNIFIED_KV=0` 时必须同时设 `UNIFIED_KV_CONSERVE_POOL=0`**，否则配置校验失败（conserve 默认开启）。
- 偶发：D 启动后约 20 s 被外部 SIGTERM（原因不明，与功能无关），整次运行作废重跑。
- 同节点其他 pod 有周期性的 memcg OOM kill，不影响本容器。
- 引擎退出时 worker 关闭路径会打印若干 traceback（`cumem` import、`writeback_worker.close`），各次运行都有，与功能无关。

### 5.6 数据与工具位置

| 路径 | 内容 |
|---|---|
| `pd_dsv4_run/apc_restore_20261017/{R0,R1,R2,C0}_*/`、`R1b_batched/`、`R1c_final/`、`R1e_final/` | restore 检查的端到端运行（R1e 为最终设计） |
| `pd_dsv4_run/apc_restore_20261018/` | 这一轮全部运行与脚本（§5.4） |
| `pd_dsv4_run/apc_restore_20261017/tools/repro_pc1_restore.py` | 离线复现（依赖同目录上级的 `csa-topk-record-20261010/lru_replay.py` 和 `trace_b1.npz`）；原始版本在 `exp/unified-kv-miss-rate-study` 分支的 `profile_analysis/trace128-12k-f542/prefix-cache-conserve-repro-20261016/` |
| `pd_dsv4_run/apc_restore_20261017/tools/bench_restore_{prepare,cpu,scheduler}.py` | restore 各阶段的 CPU 微基准（44K 规模，单 rank） |
| `pd_dsv4_run/apc_restore_20261017/tools/cpu_regress_preexisting_failures.txt` | HEAD 上原有的 88 个失败 |
| `pd_dsv4_run/c4aperm_20261017/` | 方案 B 的端到端数据 |
