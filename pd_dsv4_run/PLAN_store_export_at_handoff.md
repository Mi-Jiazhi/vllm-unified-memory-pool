# 计划：在 PD handoff 时导出完整 prompt KV（绑定确认闸门）

> 交给新 session 实现与验证。写于 2026-10-24，接续 `PLAN_mooncake_store_unified_kv.md` §9.14 与
> `pd_dsv4_run/mooncake_store_20261019/agentx_checkpoint_tail_progress.html`。
> 本文所有行号对应写作时的工作区（与冻结树 `/dockerdata/agentx_repro/trees/headsr` 逐文件一致）。

---

## 0. 交接摘要

**一句话**：P 的 prefill 一结束（构造 handoff 的那一步），就把这个请求**完整的 prompt KV** 写进 Mooncake store。为了保证写进去的字节正确，P 在本 rank 的这次写入**读完之前，不给 D 发 `OWNER_BOUND`**。D 本来就要等这个确认才会开始解码，而不解码就不会换页、也就不会改写 P 上的页。D 跑完后，finalize 只需按现有逻辑补上生成部分（本负载里生成部分没有复用价值，见 §2.4）。

**为什么能这样做**：prompt KV 在 prefill 结束时就已经确定。unified KV（守恒池、换页、写回）只改变 KV 存在哪块显存，不改变内容。store 按**前缀内容哈希**建 key，与物理位置无关，所以一份正确的快照可以被任何请求安全复用。唯一的风险在“快照怎么拍”：导出是从物理地址出发的异步拷贝，必须在那块物理槽位被换页复用之前读完。闸门保证的就是这一点（§2.2）。

**现状（headsr3，AgentX p128，单次运行）**：前缀复用 87.0%（本地 27.1% + store 59.9%），导出成功 459 / 放弃 232，其中 197 个是 `unpinnable_page:group=0`：indexer 页在 handoff 后被交还分配器，decode 期间被淘汰。在同一请求序列上，“每个请求都导出 + 4096 checkpoint 尾”的理论上限是 **92.1%**。

**目标**：导出覆盖率 66% → ≥ 97%；复用率 ≥ 90%（力争 92%）；D 的解码起步只多等一次写入的时间（p90 ≤ 1 s）；吞吐、TTFT、正确性不退化。

**起点**：工作区当前状态（未提交，含 ring / arena / bundle 修复和 headsr3 的 checkpoint 尾导出），与冻结树 `trees/headsr` 一致。

**你要交付**：代码 + 单测（不提交，见 §10）；冻结树 `trees/headho` 与 harness 改动；smoke 与 p128 AgentX 结果；在 `PLAN_mooncake_store_unified_kv.md` 新增 §9.15。

**硬约束**：
1. **闸门在本 rank 的这次写入读完之前，绝不放行**。超时只能放行“写入还没开始”的状态，而且放行之后写入必须拒绝启动（§4.2 的状态机）。违反这一条会导致**错误命中**：store 里存下“X 的 key + Y 的字节”，所有命中这个前缀的请求都会读错，而 store 没有作废机制。
2. **任何请求的闸门持有时间必须远小于 300 s**：D 等绑定超过 300 s 会抛 RuntimeError（`pull_worker.py:1341-1344`）。因此 handoff 导出必须通过 eager 推送立即提交，并在发送线程里优先执行（§4.3）。
3. 不改原生扩展（`csrc/`），本计划只改 Python。不改 store 容量和 restore 超时，不把 indexer 改成 partial（§4.8）。

---

## 1. 背景

### 1.1 四档数据（AgentX 256K，单机 4P4D，p128，store 256 GB RDMA，restore 超时 60 s）

| 发送窗口内 | fix60（replay 边界） | headsr1（全部尾，严格） | headsr2（全部尾，尽力而为） | headsr3（尾部 2 段，尽力而为） |
|---|---|---|---|---|
| 本地 / store 命中 | 36.3 / 50.3% | 19.6 / 66.8% | 18.6 / 66.6% | 27.1 / 59.9% |
| 总复用 | 86.6% | 86.4% | 85.2% | **87.0%** |
| 导出成功 / 放弃 | 532 / 146 | 259 / 417 | 343 / 311 | 459 / 232 |
| 吞吐 tok/s / TTFT 均值 | 214.1 / 219 s | 214.4 / 227 s | —（客户端卡死） | 217.4 / 207 s |
| P KV 均值 / 峰值 | 47.2 / 78.6% | 59.6 / 82.4% | 73.8 / 99.9% | 62.5 / 93.0% |

产物：`/dockerdata/agentx_repro/runs/sweep_{ringarena_t60_20261020_2221, headsr_t60_20261021_1214, headsr2_t60_20261021_1403, headsr3_t60_20261021_1730}`。

### 1.2 放弃原因随时间的分布（发送窗口内）

| | 0–10 min | 10–20 min | 20–30 min |
|---|---|---|---|
| fix60 | 无 | g0 24, g1 3 | g0 34, g1 3, g22 2 |
| headsr1 | **g22 61**, g0 3 | g22 85, g0 57 | g22 78, g0 38 |
| headsr2 | g0 6, g22 4 | **g0 86** | **g0 90** |
| headsr3 | g0 4 | g0 57, g1 9, g22 7 | g0 68, g1 4 |

导出成功率随时间：fix60 100 / 83 / 73%，headsr3 97 / 56 / 46%。headsr3 前 10 分钟的复用是 **91.9%**，贴近上限；之后 P 池被填满，g0 页被淘汰，复用逐段降到 80.2%。

**日志口径陷阱**：`pin_export_blocks` 在**第一个**解析失败的组就抛错（`kv_cache_coordinator.py:1041`），而 g0 排在最前，所以 `group=0` 会掩盖其他组的缺页。本计划要求记录所有组的缺页数（T3）。

### 1.3 缺口模型（`gap_analysis/`，按 AIPerf 记录的 `hash_ids` 回放原始轨迹）

| headsr3 的请求序列 | 复用 |
|---|---|
| 内容可复用上界（会话树内 LCP） | 92.3% |
| 只有 replay 边界，按实际导出 | 83.3% |
| 只有 replay 边界，每个请求都导出 | 87.5% |
| + 4096 尾，按实际导出（上界） | 88.9% |
| **+ 4096 尾，每个请求都导出** | **92.1%** |
| 实测 | 87.0% |

checkpoint 尾已经证明有效，剩下的瓶颈是导出覆盖率；覆盖率低，是因为 finalize 时有一部分页已经不在了。另外，handoff 后立刻可命中，还能拿到“并发的兄弟子 agent 在来源请求还在飞时就共享前缀”这一块（模型估计约 0.5 个点，原方案拿不到）。

---

## 2. 原理

### 2.1 内容寻址缓存：逻辑不变，物理可变

store 的 key 形如：

```text
ae01d80c…@tp_rank:0@pcp0@dcp0@pp_rank:0@group:1@cdefbd92116d2950…
  模型版本    TP rank              KV 组    前缀哈希（本块 + 之前所有 token 的链式哈希）
```

同一前缀在任何实例上都得到同一个 key。prompt KV 在 prefill 结束时就确定了，守恒池的 warm handoff、换页和写回只是在 P / D 的物理块之间**搬运**逻辑页，从不修改逻辑页的内容。所以一份在正确时刻拍下的快照可以永久、安全地被任何请求复用。

P 本地还有一层索引：`(前缀哈希, 组) → 物理块号`（`BlockHashToBlockMap`）。物理块被重新分配给别的请求之前，会先删掉这条索引（`block_pool.py:942`，`_maybe_evict_cached_block`）。之前导出失败的直接原因，就是 finalize 时这条索引已经不在，导出找不到字节在哪块显存。store 本身从没存错，只是缺了这些前缀。

### 2.2 唯一的风险：异步拷贝与物理槽位复用（ABA）

导出是从**物理地址**出发的异步 RDMA 读，耗时毫秒到秒级：

```text
t0  逻辑页 X 在 P 的物理块 B_P 上，导出开始从 B_P 读
t1  D 第一次换页：取走 X，把它换出的页 Y 写回 B_P（守恒池 swap，writeback 设计 §1.2 / §3.2）
t2  导出这时才读到 B_P  →  store 里存下“X 的 key + Y 的字节”  →  错误命中，且无法作废
```

这不是“逻辑内容变了”，而是**同一个物理槽位换了一个逻辑页**。这种情况只会发生在 **CSA 冷页**上，因为只有它们是换页的写回落点。其余页（indexer、滑窗尾、压缩器状态、CSA warm 页）在 P 上没有写者，只会被重新分配，而重新分配前会先删索引，所以导出要么找不到它们，要么读到的是对的。它们的风险只是“被挤掉”，用钉页解决。

### 2.3 闸门把快照和换页隔开

D 发布任何取页（fetch）之前，必须先拿到 P 的 `OWNER_BOUND`（`peer_fetch_negotiation.py:301-350`，D 侧 `_ensure_owner_bindings`）。D 的请求在完成初始 READ 之后，也要等这个确认才进入解码（`pull_worker.py:1330-1348`，commit `8442ff5f52` 引入）。没有取页就没有换页，没有换页就没有写回。所以：

> P 在本 rank 上这个请求的导出读完之前不发 `OWNER_BOUND` ⇒ 导出读到的每一页都是 prefill 的原始字节。

D 的初始 NIXL READ 不需要绑定（`pull_worker.py:69`），与导出并行进行。只有 D 的第一步解码要多等“写完”的那段时间。

D 在没拿到确认时，每一步都会重发 `OWNER_BIND`（`_ensure_owner_bindings` 只有在已绑定时才跳过）。P 端也早就有“页表还没到就先不确认、让 D 下一步重试”的分支（`:781-788`）。闸门复用这条路径，**不需要新增协议**。

### 2.4 生成部分

现有 restore 的 `generated` 导出会在 D 跑完后补上生成部分，这一点保留不变。但在 AgentX 上它没有收益：下一轮 prompt 用的是轨迹记录的回复，不是模型这次的输出；thinking 模式默认的 `drop_thinking` 也会删掉推理段（`PLAN_mooncake_store_unified_kv.md` §1.4）。本负载的复用全部来自 prompt。

---

## 3. 本仓库中的页生命周期

### 3.1 DSV4-Flash 的 KV 组（P 日志 `packed group` 行，42 组）

| 组 | 内容 | block_size | transfer mode | handoff 后 P 侧 | 之后的写者 | handoff 导出时的保护 |
|---|---|---|---|---|---|---|
| 0 | `indexer.k_cache`（41 层合并） | 256 | full | D 初始 READ 后**整组释放**，只留索引 | 无 | **钉页**（挡住重新分配） |
| 1–21 | C4A 主压缩 KV（每组 1 层） | 64 | partial | warm 页 READ 后释放；**冷页一直由请求持有** | 冷页：**D 换页写回**；warm 页：无 | warm 页：钉页；冷页：**闸门** |
| 22–31 | `swa_cache` | 64 | full（窗口） | 窗口尾 READ 后释放；更早的块在 prefill 中已释放（checkpoint 尾带索引） | 无 | 钉页；没解析到的 checkpoint 尾直接丢弃 |
| 32–41 | `compressor.state_cache` | 4 / 8 | full（状态） | 同窗口组 | 无 | 同上 |

证据：
- transfer mode 判定：`vllm/v1/unified_kv/policy.py:43-52`（indexer 与 C128A 为 full）。
- handoff 后释放哪些页：`pull_worker.py:691-746`，注释原文 *Full/indexer and window pages have no producer-side reader after this READ; CSA warm pages are decode-owned, leaving only the non-resident CSA complement on the producer.* 引擎侧执行：`scheduler.py:3504-3609`。
- 写回只落在 P 拥有的行（`docs/design/unified-kv-conserve-pool-writeback.md` §3.3 校验点 4）。warm 行在 WARM_DONE 时已标记为 D 拥有（-2）；full 层与窗口层不在 peer-fetch 行表里。
- 开启 producer APC 时，滑窗历史块直接 `free_blocks` 回全局空闲队列（`single_type_kv_cache_manager.py:133-137, 700`）；checkpoint 尾与 replay 尾带索引（`:2385-2418`）。

### 3.2 新时序（单个 P 请求，单个 rank）

```text
prefill 结束 step N
  Scheduler.update_from_output → _free_request                      scheduler.py:2913
    _connector_finished                                              :3301
      remove_skipped_blocks / 结算 C4A 置换 / request_finished_all_groups
        Nixl request_finished：构造 handoff，record_peer_fetch_page_table   pull_scheduler.py:370-407
    ★ handoff 导出：钉住完整 prompt（掩码见 §4.1）；成功时登记一个“绑定闸门” hold
  EngineCore._flush_pending_peer_fetch_installs                     core.py:600 / :724
    ★ 同一次 eager 推送：页表 + hold → negotiator（闸门 = IN_FLIGHT）
    ★ 同一次推送（或紧随其后的 RPC）：handoff 导出 ReqMeta → Mooncake worker，优先写入
  本步输出返回 → proxy → D 拿到 prefill_request_id
D：初始 NIXL READ（与导出并行）
D：每步发 OWNER_BIND → P negotiator：闸门 IN_FLIGHT ⇒ 不确认，D 下一步再问
P Mooncake worker：本 rank 写完（成功或失败）→ 闸门 RELEASED
D：下一次 OWNER_BIND → OWNER_BOUND → 开始解码（开始换页）
P：WARM_DONE → 释放 g0 / 窗口 / state / warm（被钉的块等所有 rank 写完后才回空闲队列）
D 结束 → restore → finalize：原始请求的 prompt 已覆盖 ⇒ 跳过；generated 合成导出照旧
```

---

## 4. 设计

### 4.1 handoff 导出：选哪些页

触发（`Scheduler._free_request`，`scheduler.py:2925` 之后），需同时满足：
- `get_unified_kv_config().store_export_at_handoff` 为真；
- `connector_delay_free_blocks` 为真；
- 状态为 `FINISHED_LENGTH_CAPPED` 或 `FINISHED_STOPPED`；
- `connector.get_unified_kv_producer_handoff(request_id)` 有值（`multi_connector.py:669`）。

满足时构造 `UnifiedKVHandoffPrefix(request, num_tokens=request.num_prompt_tokens, kv_cache_manager, handoff)`，调用 `connector.on_unified_kv_handoff(prefix) -> bool`，返回值表示导出是否已排队。

边界与 finalize 相同：`boundary = num_prompt_tokens // lcm * lcm`（lcm = 256），replay 掩码按 `num_prompt_tokens` 计算。

```text
wanted = coord.tail_mask(boundary, P, tail_segments)   # None 表示全部页
strict = coord.replay_mask(boundary, P)                # None 表示全部页
# full 组（g0）与 partial 组（C4A，warm + 冷页）：wanted = strict = None，全部页严格
# 窗口 / state 组：strict = replay 尾；wanted = replay 尾 ∪ checkpoint 尾（尽力而为）
lease = prefix.pin(boundary, wanted, allow_missing=True)
若某个 strict 页未解析：lease.release()，记录 skipped（phase=handoff，带所有组的缺页数），
    返回 False → 不加闸门，由 finalize 回退到现有的完整导出
否则：掩码收缩为“已解析的页”，生成 ReqMeta(is_export=True, handoff_of=request_id)，
    记 _handoff_exports[request_id] = (boundary, monotonic())，返回 True
```

现有的 `tail_mask` 已经给出“full 组 None、窗口组 replay 尾 + 末尾 N 段 checkpoint 尾”。partial 组的 spec 不是窗口型，掩码天然为 None（全部页），不需要再按 warm / 冷页拆分。

**钉页**：`pin_export_blocks` 会 `touch` 被钉的块（`ref_cnt + 1`，`kv_cache_coordinator.py:1046-1049`）。所以 WARM_DONE 释放请求的引用时，块仍被导出持有，不会进入空闲队列；所有 rank 写完后，`update_connector_worker_meta` 释放 lease。CSA 冷页本来就由请求持有，钉页只是多一份保险。

### 4.2 绑定闸门（每个 P worker rank 一份）

新模块 `vllm/v1/unified_kv/export_gate.py`，进程内共享。Nixl negotiator 和 Mooncake worker 在同一个 worker 进程里。

```text
键：prefill_request_id（negotiator 侧），同时记录 engine request_id（Mooncake 侧）
状态：EXPECTED → IN_FLIGHT → RELEASED
  hold(pfid, rid, deadline)   negotiator 在 apply_page_table_updates 时调用（hold 与页表同一次推送）
                              → EXPECTED（若 Mooncake 已先 start，则保持 IN_FLIGHT）
  start(rid) -> bool          Mooncake worker 在提交 handoff 写入前调用
                              EXPECTED 或尚无记录 → IN_FLIGHT，返回 True
                              RELEASED（超时放行过）→ 返回 False：丢弃这次导出，什么都不读，直接报完成
  finish(rid)                 写入结束（成功或失败）→ RELEASED
  may_bind(pfid) -> bool      negotiator 在 _handle_owner_bind 中对每个 binding 调用
                              无记录 / RELEASED → True
                              EXPECTED 且超过 deadline → 置 RELEASED，记 warning，返回 True
                              IN_FLIGHT → False（绝不因超时放行）
  forget(pfid)                apply_page_table_updates 的 removals（请求退役）时调用
```

接入点：
- `peer_fetch_negotiation.py:781-788` 旁加一个条件：`if not export_gate.may_bind(request_id): continue`。它必须放在 `_request_owners` 写入和 `_install_rows` **之前**，这样未放行的请求不会产生任何所有权状态。
- `apply_page_table_updates`（`:1297`）接收 holds 参数（来自同一次推送），对每个 hold 调用 `hold(...)`；对 removals 调用 `forget(...)`。
- Mooncake worker：对 `handoff_of` 不为空的导出，先调用 `start(rid)`；返回 False 时直接把这个 export 记为完成，不调用 Mooncake。写完（`stored_requests == 0`，`worker.py:1536-1541`）时调用 `finish(rid)`。

`EXPECTED` 的 deadline 默认 60 s（`UNIFIED_KV_STORE_EXPORT_GATE_EXPECT_TIMEOUT_S`）。它只是“导出请求丢了”的保险丝；正常情况下 eager 推送会让状态在 D 拿到 id 之前就进入 IN_FLIGHT。IN_FLIGHT 超过 30 s 时打 error 日志（说明写入异常慢），**但不放行**。

### 4.3 及时性：eager 推送 + 发送优先

D 在闸门放行前不会解码，所以写入的启动延迟会直接加到 TTFT 上。按普通 `build_connector_meta` 的节奏，导出要晚 1–2 个 P step 才到 worker（过载时一步可达数秒到十余秒），这不可接受。因此：
- **holds 与页表一起推送**：Nixl scheduler 新增 `_pending_peer_fetch_export_holds: dict[int, str]`。`pop_pending_peer_fetch_installs` 一并返回它（`base_scheduler.py:532-547`）；按步走的元数据路径也要携带（`:854-859`，`NixlConnectorMetadata` 加 `unified_kv_peer_fetch_export_holds`，`metadata.py:230`）。引擎调度器在 handoff 导出排队成功后调用 `connector.hold_peer_fetch_binding(request_id)`，它和页表记录在同一次 `_free_request` 里入队，必然被同一次 flush 带走。
- **handoff 导出 eager 提交**：新增 `pop_pending_handoff_exports()`（Mooncake scheduler 侧）与 `submit_handoff_exports_now(reqmetas)`（worker 侧），由 `EngineCore._flush_pending_peer_fetch_installs` 在推送页表之后、本步输出返回之前，通过 `collective_rpc` 下发（与 `apply_peer_fetch_installs_now` 同一模式：`core.py:604-624` → `gpu_worker.py:736-747` → `multi_connector.py:687-692`）。eager 提交成功的导出不再进入普通元数据；如果连接器不支持 eager，就退回元数据路径，靠 EXPECTED 状态兜底。
- **发送优先**：Mooncake 发送线程目前单队列、先进先出。handoff 导出要插到队首（或用单独的发送线程），不能排在 finalize 的 generated 导出后面。
- **CUDA 可见性**：eager 提交时，step N 的前向已经完成（`update_from_output(N)` 拿到了本步采样结果的 D2H），这个请求的 KV 写入已经可见。不要在 RPC 里对当前 stream 同步（会阻塞正在跑的 step N+1）。正确性由 smoke S1 的字节核对验证。

### 4.4 finalize

`MooncakeStoreScheduler.on_unified_kv_finalized`（`store/scheduler.py:212`）：
- 原始请求且 `_handoff_exports` 中有记录、边界一致：跳过 prompt 导出，记 `phase=finalize reason=covered_at_handoff`，并 `pop` 掉记录；
- 原始请求但没有记录（handoff 导出被跳过或开关关闭）：现有完整导出，`phase=full`；
- 合成请求（`ukv-export:`，generated / repair）：照旧。可选优化 T11：原始请求已在 handoff 覆盖时，generated 导出只选 prompt 边界之后的页（`store_mask(..., start_token=prompt_boundary)`），避免为了重写已在 store 里的 prompt 页而去钉可能已被淘汰的页。

`_handoff_exports` 在 `build_connector_meta` 里按 TTL（3600 s）清理，对应 restore 失败或 abort 的请求。

### 4.5 正确性论证

| 页类 | 读取时 | 写入期间 | 结论 |
|---|---|---|---|
| g0 / C128A（full） | 请求持有，prefill 已完成 | 钉住；D 不写回 full 层 | 安全 |
| SWA / state 尾页 | 请求持有，或在空闲队列里带索引 | 钉住；D 不写回窗口层 | 安全；没解析到的尾页丢弃 |
| C4A warm 页 | 请求持有 | 钉住；WARM_DONE 后这些行属于 D，不是写回目的地 | 安全 |
| C4A 冷页 | 请求持有 | **闸门**：本 rank 写完之前 D 拿不到绑定 ⇒ 无 fetch ⇒ 无换页 ⇒ 无写回 | 安全 |

补充：
- **TP**：每个 rank 只写自己的分片（key 带 `tp_rank`），D 的每个 rank 与同号 P rank 绑定，闸门按 rank 各自放行，互不依赖。
- **bundle 块**：多层共用一个物理块，导出按层寻址；写回只写冷页所在层的槽位。闸门放行之前没有写回，放行之后本 rank 已经读完。
- **环溢出兜底**（`evict_all_cached_blocks`）会删掉索引，但不影响被钉块的字节；导出用的是 lease 里的块号和请求自己的 block_hashes。
- **abort / 抢占**：请求退役会走 `apply_page_table_updates` 的 removals → `forget`。D 不会再绑定；写入可能还在读，但钉页保证块不被复用。

### 4.6 store 可见性

一次写入就包含了所有组，**写完即可命中**（D 可能还在解码），不存在“只有部分组 key”的孤儿状态。唯一例外是批量写入中途失败，可能留下部分 key；查找要求所有组都在，所以不会误命中，只是浪费一点空间。现有指标 `failed_keys` 一直是 0。

### 4.7 配置

| 开关 | 默认 | 说明 |
|---|---|---|
| `UNIFIED_KV_STORE_EXPORT_AT_HANDOFF` | `0` | 新增。`UnifiedKVConfig.store_export_at_handoff`。要求 `store_export`（后者已要求 `apc_restore`）、`producer_apc`、`conserve_pool` 与 `peer_fetch`；与 `producer_c4a_permute` 冲突，冲突时 fail-closed。 |
| `UNIFIED_KV_STORE_EXPORT_TAIL_SEGMENTS` | `2` | 现在由 `store/scheduler.py:111` 直接读 `os.environ`。挪进 `UnifiedKVConfig.store_export_tail_segments`；`-1` 表示全部 checkpoint 尾。 |
| `UNIFIED_KV_STORE_EXPORT_GATE_EXPECT_TIMEOUT_S` | `60` | 闸门 EXPECTED 状态的保险丝；必须小于 D 的 300 s 绑定期限。 |
| 测试专用：`UKV_INJECT_HANDOFF_PUT_DELAY_MS`、`UKV_INJECT_HANDOFF_GATE_OFF` | 未设 | 只用于 smoke S5，验证闸门和负对照；生产代码里用 env 读取并在日志中醒目提示。 |

### 4.8 不做的事

| 方向 | 为什么不做 |
|---|---|
| 给 store key 加作废通道 | 闸门已经保证不写错，不需要作废 |
| indexer 改成 partial | 会增加 P 常驻量；有 `model_version` 的限制 |
| 扩 store、放宽 restore 超时、加密 checkpoint 尾 | 已排除：0 淘汰；60 s 档 0 失败；4096 → 1024 → 256 的模型收益几乎没有差别 |
| 跳过 archive 的 repair 合成导出 | 可选（T11 一并处理）；AgentX 下 repair 导出一直是 0 |

---

## 5. 实现任务

建议顺序：T0 → T1 → T2 → T3 → T4 → T5 → T6，跑 §6，再做 T7–T10。

**T0. 配置**（`vllm/v1/unified_kv/config.py`）：新增三个字段，解析参照 `:1187-1195`，校验参照 `:458-459`；`store/scheduler.py:111` 改为读配置（`kv_connector_extra_config["export_tail_segments"]` 保留为覆盖项）。单测加在 `tests/v1/unified_kv/test_config.py`。

**T1. Prefix 类型**（`vllm/v1/unified_kv/finalize.py`）：新增 `UnifiedKVHandoffPrefix`（`request`、`num_tokens`、`kv_cache_manager`、`handoff`），`pin()` 与 `UnifiedKVFinalizedPrefix.pin`（`:81`）同签名、同语义，可以提取共用 helper。

**T2. 连接器接口**：
- `base.py`：`on_unified_kv_handoff(prefix) -> bool`（默认 False）、`hold_peer_fetch_binding(request_id) -> None`、`pop_pending_handoff_exports()`（默认 None），worker 侧 `submit_handoff_exports_now(reqmetas)`；
- `multi_connector.py`：逐子连接器转发（参照 `:678-692, 707-709`）；
- Nixl `connector.py`：`hold_peer_fetch_binding` 转给 scheduler（参照 `:304-318`）；
- Mooncake `connector.py`：`on_unified_kv_handoff` / `pop_pending_handoff_exports` 转给 scheduler，`submit_handoff_exports_now` 转给 worker（参照 `:204-206`）。

**T3. Mooncake 调度器**（`mooncake/store/scheduler.py`）：
- `on_unified_kv_handoff`，按 §4.1 实现；`_handoff_exports`；`_pending_handoff_exports` 队列，由 `pop_pending_handoff_exports` 取走；
- `on_unified_kv_finalized` 按 §4.4 分支；`_Export` 加 `phase` 字段；`ReqMeta` 加 `handoff_of: str | None`（`store/data.py`）；
- 抽一个共用 helper：输入 `(wanted, strict, lease.block_ids)`，输出 `(ok, resolved_masks, dropped_tails, missing_by_group)`；`missing_by_group` 统计**所有**组；
- 日志。`phase=` 放在行尾，保证现有解析器的前缀正则不会失配：
  - `Mooncake export queued: request=%s export=%s tokens=%d pinned_blocks=%d relocated_pages=%d dropped_tails=%d phase=%s`
  - `Mooncake export skipped: request=%s tokens=%d reason=%s phase=%s missing_by_group=%s`
  - `Mooncake export done: request=%s export=%s tokens=%d seconds=%.3f phase=%s`
  - phase 取值：`handoff`、`finalize`（只出现在 skipped 行，reason=covered_at_handoff）、`full`。

**T4. 引擎调度器与 EngineCore**：
- `scheduler.py` `_free_request`：按 §4.1 的条件调用 `on_unified_kv_handoff`；返回 True 时调用 `connector.hold_peer_fetch_binding(request_id)`；
- `core.py` `_flush_pending_peer_fetch_installs`（`:604-624`）：推送 installs / removals / holds 之后，再取 `pop_pending_handoff_exports()`，通过 `collective_rpc("submit_handoff_exports_now", ...)` 下发；
- `gpu_worker.py:736-747`：新增同名转发；`apply_peer_fetch_installs_now` 增加 `export_holds=None` 参数（保持向后兼容）。

**T5. 闸门**：
- 新模块 `vllm/v1/unified_kv/export_gate.py`，按 §4.2 实现，线程安全（negotiator 回调和 Mooncake 发送线程不在同一线程）；
- Nixl `base_scheduler.py`：`_pending_peer_fetch_export_holds`，`pop_pending_peer_fetch_installs` 与 `build_connector_meta` 两条路径都携带；`retire_prefill_request_id` 同步取消尚未推送的 hold；
- `metadata.py`：`unified_kv_peer_fetch_export_holds`；
- `pull_worker.py:516-546`：两条路径都把 holds 交给 negotiator；
- `peer_fetch_negotiation.py`：`apply_page_table_updates` 处理 holds / forget；`_handle_owner_bind` 在 `:781` 前插入 `may_bind` 检查；未放行时记 debug 日志，并累计每个请求的等待时间（第一次被拒到放行），放行时记一行 info：`UKV handoff export gate released: request=%d waited_s=%.3f`；
- Mooncake `worker.py`：`submit_handoff_exports_now` 入队（优先）；发送线程在处理 `handoff_of` 导出前先 `start()`，返回 False 时跳过；结束时 `finish()`；`UKV_INJECT_HANDOFF_PUT_DELAY_MS` 在 `start()` 之后、读之前 sleep（测试专用）；`UKV_INJECT_HANDOFF_GATE_OFF` 让 `may_bind` 恒为 True（负对照，测试专用）。

**T6. 单测**：见 §6.1。

**T7. 文档**：`docs/design/unified-kv-conserve-pool-writeback.md` 的开关说明处补上新开关，并写一段“handoff 导出与绑定闸门”，说明不变量：闸门在 IN_FLIGHT 期间绝不放行。

**T8. harness（`/dockerdata/agentx_repro`，仓库外）**：
- 冻结树：`cp -al trees/headsr trees/headho && ln -sfn headsr_ext trees/headho_ext`。**硬链接树，绝不能原地编辑**，替换文件要先 `rm` 再 `cp`。生成 `trees/headho/handoff_export.diff`（`diff -ruN trees/headsr/vllm trees/headho/vllm`）和 `COMMIT`，在 `trees/README.md` 加一行；
- `scripts/start_ukv_4p4d.sh`：在 `case` 列表（`:43`）加 `headho`。脚本开头会 `unset` 所有 `UNIFIED_KV*`，新开关要通过 `UKV_*` 透传：`UKV_STORE_EXPORT_AT_HANDOFF` → `UNIFIED_KV_STORE_EXPORT_AT_HANDOFF`、`UKV_STORE_EXPORT_TAIL_SEGMENTS` → `UNIFIED_KV_STORE_EXPORT_TAIL_SEGMENTS`，只给 P（加进 `P_ENV`，参照 `:80-85`）；
- `scripts/run_case.py`：两个 `UKV_*` 加进 `env_overrides`（`:250-258`）；
- `scripts/store_report.py`、`scripts/export_loss.py`：解析 `phase=`，旧日志没有时按 `full` 处理。原始请求“已导出”的判定是：有 `phase=handoff` 的 queued，或者有 `phase=full` 的 queued。分阶段统计，并汇总闸门等待（`gate released ... waited_s`）的 p50 / p90 / max；
- `pd_dsv4_run/mooncake_store_20261019/gap_analysis/attrib.py` 的 `parse_p`：按上面同样的规则设置 `exported` 和 `export_done`（handoff 的 done 时间就是可命中时间）。

**T9. 定向 smoke 驱动**（新文件 `pd_dsv4_run/mooncake_store_20261019/tailfork_driver.py`，结构参照 `pressure_store_driver.py`）：第一轮发约 20K token 的长文档 A，等写入完成；重置 P 本地缓存，或给 P 设 `VLLM_PREFIX_CACHE_SKIP_GPU_HITS=1`；第二轮发 B = A 去掉末尾约 200 token、再接一个不同结尾。期望 B 的 store 命中 ≥ `floor((len(A) − 200) / 4096) * 4096`。

**T10. 并发兄弟用例**：复用 `apc_restore_20261018/concurrency_driver.py` 的 `prefixseq:N:tokens:suffix`，`UKV_CC_SEQ_SETTLE_S` 设得很小，让第二个请求在第一个还在解码时到达。期望第二个请求命中 store，而旧代码要等第一个 restore 完才能命中。

**T11（可选）**：generated 导出在 prompt 已覆盖时只导后缀；同时跳过 repair 合成导出。

---

## 6. 测试

### 6.1 新增单测（CPU）

放在 `tests/v1/kv_connector/unit/test_mooncake_store_export.py`、新文件 `tests/v1/unified_kv/test_export_gate.py`，需要真实 coordinator 的用例放 `tests/v1/unified_kv/`（复用 `test_c4a_permutation_manager.py` 构造 bundle / partial 组的 helper）。

| # | 用例 | 验证什么 |
|---|---|---|
| 1 | `test_handoff_export_selects_full_prompt` | 每组都按 tail_mask 选页；partial 组（含冷页）全部页严格 |
| 2 | `test_handoff_export_strict_miss_skips_and_reports_every_group` | strict 缺页时释放 lease，返回 False，`missing_by_group` 覆盖所有组 |
| 3 | `test_handoff_export_drops_missing_checkpoint_tails` | 尽力而为 |
| 4 | `test_finalize_skips_prompt_covered_at_handoff` / `test_finalize_without_handoff_export_falls_back_to_full_export` | finalize 分支；后者行为与 headsr3 完全一致 |
| 5 | `test_free_request_queues_handoff_export_and_hold_together` | mock 连接器：同一次 `_free_request` 内先 `on_unified_kv_handoff` 后 `hold_peer_fetch_binding`；D 节点、abort、开关关闭时不调用 |
| 6 | `test_pop_pending_installs_carries_holds` / `test_build_connector_meta_carries_holds` / `test_retire_cancels_unsent_hold` | 闸门与页表在两条路径上原子同行 |
| 7 | `test_gate_state_machine` | EXPECTED / IN_FLIGHT / RELEASED 的全部转移；IN_FLIGHT 超时不放行；超时放行后 `start()` 返回 False；`forget` 清理；并发调用 |
| 8 | `test_owner_bind_withheld_until_export_finishes`（放在 `tests/v1/unified_kv/test_warm_release.py`，照 `:519` 的 `test_owner_bind_waits_for_page_table_rows` 写） | negotiator：hold 存在时 `_handle_owner_bind` 不写 `_request_owners`、不 `_install_rows`、不确认；`finish` 之后下一次 bind 才确认 |
| 8b | `test_owner_recv_waits_for_handoff_export_gate`（放在 `tests/v1/kv_connector/unit/test_nixl_unified_kv_batching.py`，照 `:277` 的 `test_owner_recv_waits_for_ready_and_owner_bound` 写） | D 侧：P 未确认期间请求停在 `_pending_owner_recvs`，确认后进入解码；多 rank 各自独立 |
| 9 | `test_handoff_export_dropped_after_gate_timeout` | Mooncake worker：`start` 为 False 时不调用 store，export 直接报完成，lease 正常释放 |
| 10 | `test_handoff_exports_jump_the_send_queue` | 发送优先 |
| 11 | `test_handoff_pins_survive_warm_release`（真实 coordinator） | 钉住 → `release_unified_kv_pages` → 块不进空闲队列 → lease 释放后带索引回到空闲队列 |
| 12 | `test_store_hit_after_handoff_export_alone` | 一次 handoff 写入后，`ExternalCachedBlockPool` 查找命中到新边界 |
| 13 | `test_multiconnector_forwards_handoff_hooks` | 转发 |
| 14 | T0 配置用例（含与 `producer_c4a_permute` 冲突时报错、超时必须 < 300） | 配置 |

### 6.2 既有测试与基线

```bash
cd /dockerdata/vllm-unified-memory-pool
# 改动直接相关（当前基线 47 passed）
UNIFIED_KV_CONSERVE_POOL=0 .venv/bin/python -m pytest \
  tests/v1/kv_connector/unit/test_mooncake_store_export.py \
  tests/v1/kv_connector/unit/test_mooncake_store_coordinator.py -q
# 其他 Mooncake / NIXL 单测（scheduler 文件有 9 个既有失败，先记下基线再比较）
UNIFIED_KV_CONSERVE_POOL=0 .venv/bin/python -m pytest tests/v1/kv_connector/unit -k "mooncake or nixl" -q
# CPU 回归（tests/v1/unified_kv + tests/v1/core），失败集合必须与 88 个已知失败完全一致
bash pd_dsv4_run/apc_restore_20261017/tools/regress.sh $PWD /tmp/regress_headho
diff <(grep -E "^(FAILED|ERROR) " /tmp/regress_headho | sed 's/ - .*//' | sort) \
     <(sort pd_dsv4_run/apc_restore_20261017/tools/cpu_regress_preexisting_failures.txt)
# 绑定协议（CPU）：现有的 owner bind / owner recv 用例（当前基线 48 passed）
UNIFIED_KV_CONSERVE_POOL=0 .venv/bin/python -m pytest tests/v1/unified_kv/test_warm_release.py \
  tests/v1/kv_connector/unit/test_nixl_unified_kv_batching.py -q
# 真实拷贝引擎（GPU，writeback / 驱逐环；确认没有破坏写回路径）
.venv/bin/python -m pytest tests/kernels/test_unified_kv_peer_fetch.py -k "swapped or ring" -q
# lint（.venv 里没有 ruff）
uvx ruff@latest check <改动的 .py 文件> && uvx ruff@latest format --check <改动的 .py 文件>
```

`regress.sh` 的基线文件每行是 `FAILED <nodeid>` 或 `ERROR <nodeid>`，不带原因后缀；上面的 `sed` 去掉的是 pytest 摘要行里的 ` - 原因`。只含 `tests/v1/unified_kv` 的 44 个失败列表在 `gap_analysis/regress_baseline_failures.txt`。

---

## 7. 端到端验证

### 7.1 smoke（工作区，`run_pd.sh`，小规模）

用法见 `run_pd.sh` 文件头和 `PLAN_mooncake_store_unified_kv.md` §9.8。参数顺序是 `<name> <conserve> <apc> <permute> <restore> <store> [VAR=val...]`；脚本会先 unset 再 export 尾部参数，所以开关直接写在参数里即可。每次都设 `UKV_STORE_FRESH=1`。

| 用例 | 命令要点 | 通过标准 |
|---|---|---|
| S1 字节核对 + 精度 | `run_pd.sh HO_S1 1 1 0 1 1 UKV_STORE_FRESH=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 UKV_MC_SHA=<out>/sha UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1`（默认 driver `export_driver.py`）；`analyze_export.py HO_S1` | store 命中长度等于本地 APC 命中长度；put / get 的 sha 0 差异；store 加载页与 prefill 安装页 0 差异；TV 在 A/A 内（约 0.07–0.17）。`PAGE_HASH_ALL` 会让 TTFT 失真，只用于这一项 |
| S2 多轮 | `UKV_DRIVER=multiturn_driver.py`；`analyze_multiturn.py` | 第二轮命中覆盖上一轮的 prompt 边界 |
| S3 内存压力（**g0 淘汰的小规模复现**） | `UKV_DRIVER=pressure_store_driver.py UKV_P_BLOCKS=<小值> UKV_PR_FILLERS="0 3 5 10"`，开关 0 / 1 各跑一次 | 开关 0：出现 `unpinnable_page:group=0`，第二次 A 的 store 命中下降。开关 1：handoff 导出 0 严格放弃，第二次 A 满命中 |
| S4 尾部分叉 | `UKV_DRIVER=tailfork_driver.py`（T9），开关 0 / 1 | 开关 1：B 的命中 ≥ 期望值 |
| **S5 闸门** | ① `UKV_INJECT_HANDOFF_PUT_DELAY_MS=3000`，配合会触发换页的解码长度（驻留比 0.4，长 prompt + 较长输出），开 `UKV_MC_SHA` + `PAGE_HASH` | ① D 的第一步解码比 READ 完成晚 ≥ 3 s（D 日志 / TTFT）；`gate released waited_s ≈ 3`；字节核对 0 差异 |
| | ② **负对照**：同 ①，再加 `UKV_INJECT_HANDOFF_GATE_OFF=1` | ② 字节核对**应出现差异**（证明风险真实存在、闸门确实在起作用）。如果始终 0 差异，说明负对照没有触发换页，要加大压力，直到能稳定复现为止 |
| S6 并发兄弟 | `UKV_DRIVER=concurrency_driver.py`，`prefixseq`（T10） | 开关 1：第二个请求在第一个还在解码时就命中 store |
| S7 故障 | ① prefill 一结束就 abort；② `UNIFIED_KV_APC_RESTORE_TIMEOUT_S=0.5` 让 restore 失败；③ Mooncake 写入失败注入（让 put 返回错误，可在 hooks 里 monkeypatch） | 无块泄漏（结束时 P 空闲块回到基线，`has_pending_exports()` 能清空）；无闸门遗留（gate 记录被 forget）；② 下 handoff 写入的前缀仍可命中（不再依赖 restore）；③ 下 D 正常绑定和解码，store 无误命中 |

### 7.2 p128 AgentX 档位（冻结树 `headho`，每档约 1.6 小时，独占 8 卡）

开跑前确认 GPU 空闲（`nvidia-smi` 显存约为 0），并且没有其他 agentx 的 tmux 会话。

```bash
cd /dockerdata/agentx_repro
# E1：主结果
tmux new -d -s agentx_ho1 "env UKV_VARIANT_OVERRIDE=headho UKV_APC_RESTORE_TIMEOUT_S=60 \
  UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2 \
  bash scripts/run_sweep.sh $PWD/runs/sweep_headho_t60_$(date +%Y%m%d_%H%M) ukv-store 128"
# E2：全部 checkpoint 尾 —— 同上，UKV_STORE_EXPORT_TAIL_SEGMENTS=-1，目录名 sweep_headho_all_t60_*
# E0：关闭开关（UKV_STORE_EXPORT_AT_HANDOFF=0），应复现 headsr3（87.0% ± 约 1 个点），同时测噪声
```

顺序 E1 → E2 → E0。

### 7.3 分析流程

```bash
CASE=/dockerdata/agentx_repro/runs/<sweep>/ukv_store_p128/ukv_store_p128
cd /dockerdata/agentx_repro
aiperf-venv/bin/python scripts/store_report.py $CASE        # token 构成、各阶段导出、闸门等待、store 占用
grep -c "ring overflowed; cleared" $CASE/prefill.log        # 必须为 0
grep -c "owner binding timed out" $CASE/decode.log           # 必须为 0
grep -c "EngineCore encountered a fatal error" $CASE/prefill.log $CASE/decode.log

# 分析脚本：pickle 写在 /tmp/gap，先把仓库里的副本拷过去
mkdir -p /tmp/gap && cp /dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019/gap_analysis/*.py /tmp/gap/
export GAP_CASES="ho1=$CASE"
cd /tmp/gap && PY=/dockerdata/vllm-unified-memory-pool/.venv/bin/python
$PY time_slices.py headsr3 ho1
$PY build_traces.py fix60 headsr3 ho1
# 以下几步传同一组名字（attrib.pkl 每次会被覆盖）
$PY attrib.py fix60 headsr3 ho1 && $PY sim.py fix60 headsr3 ho1 && \
$PY sim2.py fix60 headsr3 ho1 && $PY decomp.py fix60 headsr3 ho1 && $PY tails_model.py fix60 headsr3 ho1
cd /dockerdata/agentx_repro/runs && export GAP_RUNS="ho1=<sweep 目录名>"
$PY /tmp/gap/bucket_export.py && $PY /tmp/gap/pin_cost.py && $PY /tmp/gap/exposure.py
```

另外要对比 D 侧 `vllm:nixl_xfer_time_seconds`（decode 的 `metrics.jsonl`）的 p50 / p90，用来判断 RDMA 争用（风险 2）。

### 7.4 验收标准（E1 对比 headsr3）

**必须满足**：
- P / D 0 个致命错误、0 次环溢出、0 次 `owner binding timed out`、AIPerf 0 错误；restore 提交率不低于 headsr3（692/692）；
- handoff 导出严格放弃 ≤ handoff 数的 1%；导出覆盖率（原始请求有 handoff 或 full 导出排队 / 已提交 restore）≥ **97%**（headsr3 为 66%）；
- 闸门等待 p90 ≤ 1 s，max ≤ 30 s；0 次 EXPECTED 超时放行（出现就要查导出丢在了哪里）；
- S1、S3、S5-① 字节核对 0 差异；S5-② 负对照能复现差异；TV 在 A/A 内；S7 无泄漏、无误命中；
- 输出吞吐 ≥ 210 tok/s，TTFT 均值 ≤ 225 s（headsr3 为 217.4 / 207，留约 3% 噪声余量）；P KV 峰值 ≤ 95%；store 0 淘汰。

**目标**：
- 发送窗口总复用 ≥ **90%**，力争 92%（headsr3 87.0%；模型上界 92.1%，再加并发兄弟约 0.5）；
- 最后 10 分钟总复用 ≥ 86%（headsr3 80.2%），说明不再随时间衰减；
- `tails_model.py` 的“按实际导出”与实测相差 < 2 个点；
- D 的 `nixl_xfer_time` p90 恶化 ≤ 20%。

---

## 8. 风险与缓解

| # | 风险 | 怎么看出来 | 缓解 |
|---|---|---|---|
| 1 | **闸门实现错误导致提前放行 → 错误命中** | S5-① 字节核对；单测 7–9；负对照 S5-② | 状态机由单测锁定（IN_FLIGHT 绝不因超时放行；放行后 `start` 拒绝）；hold 与页表原子同行；字节核对不过就不上 p128 |
| 2 | 写入与 D 的初始 READ 争用同一张网卡（NIXL 走 `UCX_NET_DEVICES=bond1`，store 走 RDMA `mlx5_bond_1`），而且写入现在在 D 解码起步的关键路径上 | 闸门等待、D 的 `nixl_xfer_time`、TTFT | 发送优先；按增量写入（`save_exists` 去重，后续轮次通常只有几千 token 的新块）；必要时把写入顺序调成冷页优先，冷页写完就放行（其余组不影响闸门） |
| 3 | 闸门等待逼近 D 的 300 s 期限 → D 抛 RuntimeError | `gate waited_s` max、IN_FLIGHT > 30 s 的 error 日志 | eager 提交 + 发送优先；EXPECTED 超时 60 s；如果 IN_FLIGHT 异常久，要查 store 侧，不能放行 |
| 4 | 钉页让 g0 / 窗口 / warm 页晚还几秒，P 有效容量下降 | `pin_cost.py`、P KV、本地命中 | 钉页只持续到写完（秒级）；现在的暴露窗口是分钟级，P 有效容量预期反而更好 |
| 5 | eager RPC 增加 EngineCore 主循环耗时 | P 步长、吞吐 | RPC 只入队、不做 I/O；ReqMeta 体积与现有 finalize 导出相同 |
| 6 | 调度器多做一次钉页（Python，约 42 组 × 页数） | P 步长 | 与现在一次 finalize 导出的工作量相同（finalize 侧对已覆盖的请求直接跳过） |
| 7 | `require_free_cache_hits` 下，被钉块在写入期间不能被并发请求本地命中 | 本地命中率 | 只影响写入的那几秒，之后 store 可以命中 |
| 8 | 与 bundle 联合解析修复（`BundleConsistencyError`）相互作用 | P 日志 | S1–S7 与 p128 中 0 次出现；出现就停下排查 |

---

## 9. 回滚

`UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=0`（默认）时：没有 handoff 导出，没有 hold，`may_bind` 恒为 True，finalize 走 `phase=full`，行为与 headsr3 完全相同。E0 用来验证这一点。冻结树 `trees/headsr` 保持不动。

---

## 10. 交付物与记录

1. 仓库改动保持**未提交**，等人工逐行 review（AGENTS.md：人类提交者必须理解并审阅每一行）。如果被要求提交，commit 消息要带 AI 协助的 trailer。
2. `trees/headho`（含 `handoff_export.diff`、`COMMIT`），`trees/README.md` 加一行。
3. harness 与 `gap_analysis/attrib.py` 的改动。
4. `PLAN_mooncake_store_unified_kv.md` §9.15：改动摘要、smoke 结果（含负对照）、E1 / E2 /（E0）的指标表（与 §1.1 同列，另加闸门等待和导出覆盖率）、按时段的放弃原因表、缺口模型表、结论与下一步。
5. 可选：更新 `agentx_checkpoint_tail_progress.html`，或另写一份结果 HTML。

---

## 附录 A：关键代码位置（写作时的工作区）

| 位置 | 作用 |
|---|---|
| `vllm/v1/core/sched/scheduler.py:2913` `_free_request`；`:2925` 调 `_connector_finished` | **handoff 导出挂钩点** |
| `scheduler.py:3301-3333` `_connector_finished` | `remove_skipped_blocks` → C4A 置换结算 → `request_finished_all_groups` |
| `scheduler.py:2314-2323`；`:3504-3609` | worker meta → `_apply_unified_kv_warm_releases` |
| `scheduler.py:563-566` | finalize 事件分发 |
| `vllm/v1/engine/core.py:600, 604-624, 724` | `_flush_pending_peer_fetch_installs`（**eager 推送点**） |
| `vllm/v1/worker/gpu_worker.py:736-747` | `apply_peer_fetch_installs_now` 转发 |
| `kv_connector/v1/multi_connector.py:669, 678-692, 701-709` | handoff 获取、installs 转发、finalize 转发 |
| `kv_connector/v1/nixl/base_scheduler.py:508-530, 532-547, 549-565, 854-859` | 页表入队、eager 弹出、退役、按步元数据 |
| `kv_connector/v1/nixl/metadata.py:230` | `unified_kv_peer_fetch_installs` |
| `kv_connector/v1/nixl/pull_scheduler.py:267-414` | `request_finished`：handoff 与页表记录（`:370-407`） |
| `kv_connector/v1/nixl/pull_worker.py:69-70, 516-546, 691-746, 1327-1348` | 待绑定接收、installs 应用、初始 READ 后的释放、**D 侧等待绑定（300 s）** |
| `kv_connector/v1/nixl/peer_fetch_negotiation.py:301-350, 370-397` | D 侧绑定请求与重试 |
| `peer_fetch_negotiation.py:713-811`（**`:781-788` 闸门插入点**）、`:1297-1333` | P 侧 `_handle_owner_bind`、`apply_page_table_updates` |
| `kv_connector/v1/nixl/archive_scheduler.py:1133-1148, 1150-1210, 1212-1372, 1404-1452` | restore 的层选择、prepare、repair / generated、finalize 事件 |
| `vllm/v1/unified_kv/policy.py:43-52`；`handoff.py:20-34` | transfer mode；handoff 结构 |
| `vllm/v1/unified_kv/finalize.py:47-101` | `UnifiedKVFinalizedPrefix`（新 prefix 的模板） |
| `kv_connector/v1/mooncake/store/scheduler.py:111, 212, 308-330, 332` | 尾段数、finalize 导出、lease 释放、元数据 |
| `kv_connector/v1/mooncake/store/coordinator.py:192, 214, 228, 276, 433` | `store_mask` / `replay_mask` / `tail_mask` / `lookup_mask` / 工厂 |
| `kv_connector/v1/mooncake/store/worker.py:684, 1447-1464, 1527-1563` | 发送线程等 event；保存入队；导出完成判定 |
| `vllm/v1/core/kv_cache_coordinator.py:951-1050` | `pin_export_blocks`（`:1041` 遇到第一个缺页组即抛错） |
| `vllm/v1/core/block_pool.py:942, 1003-1049` | 重新分配前删索引；空闲队列顺序 |
| `vllm/v1/core/single_type_kv_cache_manager.py:133-137, 657-700, 2355-2420` | 窗口块释放；SWA 可达掩码 |
| `vllm/v1/unified_kv/config.py:345-366, 458-459, 1187-1195` | store 相关配置 |

## 附录 B：已知坑

- **AIPerf 客户端卡死**（headsr2 出现过）：grace 结束后 `client.log` 停在 `Processing Records: 0/N`。如果它的修改时间超过 30 分钟不变，就 `kill -TERM $(pgrep -f "aiperf system_controller")`。`run_case.py` 会正常拆除引擎（`status=failed`），P / D 指标仍可用，但 `summary.json` 里没有 AIPerf 的吞吐和 TTFT。同一时段 pod 里出现过 memcg OOM kill，开跑前看一下 `dmesg` 和内存余量。
- `start_ukv_4p4d.sh`、`run_pd.sh` 一开头就会 unset 所有 `UNIFIED_KV*` / `UKV_*`，新开关要在脚本内部显式透传（`run_pd.sh` 的尾部参数是在 unset 之后才 export 的）。
- 不要原地编辑正在运行的 bash 脚本；不要原地改硬链接冻结树里的文件；启动中途不要改 `vllm/`。
- `PAGE_HASH_ALL` 会让 TTFT 失真，只用于字节核对。
- 节点与其他 pod 共享（load average 100+），单次运行的复用率波动约 ±1 个点。
- 单测需要 `UNIFIED_KV_CONSERVE_POOL=0`；`.venv` 里没有 ruff，用 `uvx ruff@latest`。

## 附录 C：分析脚本（`pd_dsv4_run/mooncake_store_20261019/gap_analysis/`）

| 脚本 | 输入 → 输出 | 用途 |
|---|---|---|
| `common.py` | — | 运行列表（`GAP_CASES` 追加）、发送窗口、1 Hz 采样、`measured_reuse` |
| `time_slices.py` | 运行名 | 每 10 分钟的本地 / store / 总复用与 P KV |
| `build_traces.py` | 运行名 → `/tmp/gap/traces.pkl` | 缓存这些运行用到的数据集轨迹 |
| `attrib.py` | 运行名 → `attrib.pkl` | 把 AIPerf 记录、代理请求与 P 日志关联起来 |
| `sim.py` → `sim2.py` → `decomp.py` | pickle 链 | 理想上界、replay 边界模型、缺口拆解 |
| `tails_model.py` | `decomp.pkl` | 加 checkpoint 尾后，按实际导出或全部导出的可达复用 |
| `bucket_export.py` / `pin_cost.py` / `exposure.py` | 运行目录（`GAP_RUNS` 追加，工作目录为 `runs/`） | 按时段的导出成功率、钉页成本、handoff → restore 的暴露窗口 |
| `regress_baseline_failures.txt` | — | 只含 `tests/v1/unified_kv` 的 44 个既有失败 |
