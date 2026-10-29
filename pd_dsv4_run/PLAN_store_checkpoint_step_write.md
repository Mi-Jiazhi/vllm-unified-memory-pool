# 计划：在分块 prefill 中钉住 checkpoint 尾并按步写入 Mooncake store

> 交给新 session 实现与验证。写于 2026-10-25，接续 `REPORT_store_export_at_handoff.md`
> （handoff 导出，§9.15）与 `PLAN_mooncake_store_unified_kv.md` §5.2 的未实施方案。
> 本文所有行号对应写作时的工作区（已含 headho 的未提交改动，与冻结树
> `/dockerdata/agentx_repro/trees/headho` 逐文件一致）。

---

## 0. 交接摘要

**一句话**：滑窗 / 压缩器 state 组的 checkpoint 尾不再等到 handoff 时去空闲队列里
按哈希碰运气，而是在它被 `cache_blocks` 登记哈希的那一步就钉住（pin），下一步
立即写入 Mooncake store，写成功才释放钉页。全注意力类组（g0、C4A）维持现有的
handoff 导出不变。

**为什么**：checkpoint 尾的生命周期在 prefill 中途就结束了——窗口滑过后
`remove_skipped_blocks` 把它 `free_blocks` 回空闲队列，只带哈希。handoff 导出
只能按哈希找，找到就钉、找不到就丢（`dropped_tails`）。P 池越满，空闲队列越短，
丢得越多。E1 的数据：40% 的导出丢尾页，每次导出丢弃 30 → 78 → 89 页（三个时段
递增），同期 P KV 均值 24% → 91%。钉页只能保护还没被重新分配的块；把钉的时机
从 handoff 提前到释放之前，这类页就从"尽力而为"变成"确定写入"，写完之后本地
是否被驱逐无关紧要。

**这不是 E2 的重演**：E2（handoff 时钉全部尾）在 handoff 时刻才钉，丢弃已达
1290–1740 页/次，且钉页要持有到整请求导出完成，P KV 均值涨到 78%、总复用
77.2%。本方案每个 checkpoint 只钉几十页、只持有到一次小 put 返回（秒级），
且钉在被重新分配之前。E2 的失败不构成本方案的反证。

**现状（AgentX p128，单机 4P4D，30 min 发送窗口）**：

| | E1（handoff，尾 2 段） | E0（开关关） | baseline 4P4D + store（2 次） |
|---|---|---|---|
| 总复用（本地 / store） | 88.7%（26.4 / 62.3） | 89.1%（33.4 / 55.7） | 92.3–92.4%（84.5 / 7.9） |
| 本序列天花板（同会话树 / 全局） | 92.2 / 94.9% | 92.4 / 94.9% | 93.6 / 95.7% |
| 导出丢尾页 | 40% 的导出；30→78→89 页/次 | —（finalize 时代同类问题） | —（本地缓存兜底） |

baseline 的中间检查点靠 P 本地缓存存活（P KV 只占 16–17%）；Unified KV 的 P
被守恒池占满（59–63%），本地命中在 10 分钟后跌到 0–6%，这是设计上接受的代价。
**本项目的目标口径是 store 命中，不是 HBM 本地命中**：让 store 把 baseline 靠
本地缓存拿到的那部分复用接住。

**缺口模型（`tails_model.py`，E1 请求序列，只算 store 可达）**：只有 replay
边界 88.3%；+ 末尾 2 段 checkpoint 92.0%；+ 全部 4096 checkpoint 92.3%。
E1 实测 88.7% 基本只兑现了第一档。本方案把第三档变成可达成的工程目标。

**目标**：checkpoint 段写覆盖率（已写段 / 已越过段）≥ 99%；总复用 ≥ 90.5%
（力争 92%）；最后 10 分钟复用 ≥ 88%（E1 为 83.2%）；吞吐不低于 E1 的 97%；
P KV 均值不比 E1 高 2 个点以上；正确性（字节核对 0 差异）不退化。

**起点**：工作区当前状态（未提交）= 冻结树 `trees/headho`。handoff 导出与绑定
闸门已实现且默认关闭，本方案在其之上叠加，不改其行为。

**你要交付**：代码 + 单测（不提交，见 §10）；冻结树 `trees/headck` 与 harness
改动；smoke 与 p128 AgentX 结果（至少 1 次，建议 2 次）；在
`PLAN_mooncake_store_unified_kv.md` 新增 §9.16。

**硬约束**：
1. **钉页释放只能由 put 成功触发**（或达到重试上限后报错释放，见 §4.4）。
   put 失败就放钉 = 退回 best-effort，中间 checkpoint 一旦被重新分配，
   handoff / finalize 都无法补回（这是与现有尾页逻辑的本质区别）。
2. **钉页必须在调度器线程内、块被重新分配之前同步完成**；put 入队必须滞后
   到内容所在分块的前向完成之后（§3 的一步滞后）。从 worker / 异步线程
   事后补钉是无效的。
3. **只钉滑窗 / state 组的 checkpoint 尾**，不按步写全注意力类组、不按步钉
   全量分块 KV（§4.6）。违反这条会把每步调度开销和写流量放大一个量级。
4. 不改原生扩展（`csrc/`），只改 Python。不改 store 容量（256 GB）与 restore
   超时（60 s）。

---

## 1. 背景

### 1.1 四档对照（AgentX 256K，单机 4P4D，p128）

| 发送窗口内 | E1 | E0 | E2（全部尾，handoff 钉） | baseline（原生 PD + store） |
|---|---|---|---|---|
| 本地 / store 命中 | 26.4 / 62.3% | 33.4 / 55.7% | 11.3 / 65.9% | 84.5 / 7.9% |
| 总复用 | 88.7% | 89.1% | 77.2% | 92.3–92.4% |
| TTFT 均值 / 完成请求 | 184 s / 588 | 209 s / 563 | 228 s / 561 | 18 s / ≈2250 |
| P KV 均值 / 峰值 | 63.2 / 99.3% | 59.0 / 99.1% | 78.1 / 100% | ≈16% / — |
| 时段复用 0–10 / 10–20 / 20–30 min | 92.0 / 90.7 / 83.2 | 92.1 / 88.6 / 84.8 | 92.9 / 81.2 / 58.9 | 各 5 min 切片 90–95% |

baseline 运行：`/dockerdata/agentx_repro/runs/sweep_basestore_20261024_1937_r{1,2}`
（部署 `mooncake-store`，harness 已支持，见 agentx_repro 的 README 部署表）。
注意 baseline 的内核配置与 Unified KV 不同（DeepGEMM / FlashMLA vs Triton、
DeepGEMM off），TTFT 与吞吐不可直接归因；命中率与其构成可比。

### 1.2 checkpoint 尾丢失的机制（已在代码中核实）

- 部署开了分块 prefill：`--max-num-batched-tokens 8192 --enable-chunked-prefill`
  （`scripts/start_ukv_4p4d.sh:115-116`），85K 平均 prompt 要跨约 3–13 步。
- 每步为下一分块分配时，先释放窗口外块、再分配新块、最后登记已算块的哈希：
  `kv_cache_manager.py:472`（`remove_skipped_blocks`）→ `:516`
  （`allocate_new_blocks`）→ `:537`（`cache_blocks`，把
  `total_computed_tokens + num_new_tokens` 登记为已缓存——哈希在本步前向
  *之前* 就按 token 链预登记，内容在本步前向写入）。
- 滑窗管理器的 `remove_skipped_blocks`（`single_type_kv_cache_manager.py:2206`，
  基类 `:702`）把窗口外块替换为 `null_block` 后 `free_blocks`；每 4096 token
  一个的 checkpoint 尾靠可达掩码保留哈希（`:2385-2418` 的语义），但块本身进
  空闲队列、引用计数归零，可被任何后续分配拿走，拿走即删哈希
  （`block_pool.py` 的 `_maybe_evict_cached_block`）。
- handoff 导出的 `pin_export_blocks`（`kv_cache_coordinator.py:951`）对窗口 /
  state 组按哈希解析：解析不到就记 `dropped_tails` 并收缩掩码。这就是
  30 → 78 → 89 页/次的来源；越早越过段的 checkpoint 在空闲队列里排得越久，
  存活概率越低。

### 1.3 上游的两个参照（不要照搬）

- **上游按步保存**（baseline 的 store 写入方式）就是在分块算完后写 store，
  但没有钉页。T0 实测（`PLAN_mooncake_store_unified_kv.md` §9.1②）：滑窗类
  组约 37% 的 key 字节已变——块被下一分块回收复用时异步 put 还没读完，错的
  字节以正确的哈希存进 store 且无法作废。本方案与它的唯一区别就是钉页，
  这是硬约束 2 的由来。
- **上游的中间位置保留靠分叉点**（junction）：`retention_interval` 默认 0，
  只保留 replay 边界 + `shared_prefix_boundary`（某个组命中更深时在该位置
  为滑窗组留尾）。我们的树没有这套机制；4096 周期 checkpoint 是替代品。
  本方案只负责让周期 checkpoint 可靠落盘，不移植分叉点机制（§4.6）。

---

## 2. 原理

**按生命周期分两类页**。全注意力类组的页引用计数活到请求结束，事后（handoff）
钉页足够，覆盖率已经 99.9%。滑窗 / state 组的 checkpoint 尾在窗口滑过时就
"逻辑定型、物理释放"：内容从此不变（P 上没有写者，D 的写回只落 C4A 冷页，
见 REPORT §1），唯一的风险是物理块被重新分配。对这类页，正确的捕获点是
释放之前，不是使用端的 handoff。

**钉页 = 给异步拷贝持有引用**。与 DMA 前 pin 页同理：拷贝完成前持有者不能
回收。钉的持有时间应等于拷贝时间（秒级），而不是"到某个业务事件"（handoff
在分钟级）。这也是本方案与 E2 的根本区别：E2 钉的是同一批页，但持有到整请求
导出完成，且钉的时刻晚于大量重新分配。

**写完即与本地存活解耦**。checkpoint 尾一旦进 store，后续请求在该段边界的
命中由 store 供给；本地块被驱逐只影响本地命中率（本项目接受其低）。handoff
导出之后仍会尝试同一批尾（其 `tail_mask`），按哈希解析不到也无妨——查找要求
所有组在同一边界齐全才算命中，全注意力页由 handoff 导出供给、尾由按步写
供给，两份在 store 里拼齐即可。

**不需要绑定闸门**。按步写发生在 handoff 之前，D 尚未拿到该请求、不存在
换页写回；窗口 / state 页在 P 上本来就没有写者。闸门继续只保护 handoff
导出的 C4A 冷页，两者互不影响。

**孤儿键无害**。尾先于全注意力页到达 store 时，查找因组不齐全不算命中，
不产生误命中；请求中途 abort 留下的部分前缀是内容寻址的确定字节，可保留。

---

## 3. 时序（单个 P 请求，单个 rank）

```text
step N  schedule() → allocate_slots（kv_cache_manager.py:461-539）
          :472 remove_skipped_blocks   ← 上一分块越过的尾在此释放（已被钉则不被回收）
          :516 allocate_new_blocks
          :537 cache_blocks            ← 本步新登记范围内的段尾在此 ★钉住★ 并登记到待写表
        forward N                      ← 内容写入（含 :537 预登记的块）
step N+1 schedule() → build_connector_meta
          ★ 把待写表里"内容已完成"的段尾入队为 step 导出（一步滞后）★
        Mooncake 发送线程 put（页已被钉，读到的必然是定型字节）
        worker 完成上报 → update_connector_worker_meta（store/scheduler.py:411）
          收齐 4 个 worker → ★释放钉页★（失败则保留钉页重试，§4.4）
请求结束 _free_request
        尚在待写表里的段尾（最后一分块的）随 handoff flush 一并入队；
        handoff 导出照旧（全注意力页 + replay 尾严格，尾 best-effort）
```

要点：
- **钉在 `:537`**：块还在请求块表里，钉 = `touch`（`ref_cnt + 1`）。此后
  `:472` 的 `free_blocks` 扣掉请求自身引用后引用仍 > 0，块不进可驱逐集合。
- **put 滞后一步**：`:537` 登记的范围包含本步待算 token，其内容要等 forward N
  结束才定型。所以入队点放在 step N+1 的 `build_connector_meta`
  （`store/scheduler.py:449`），与现有 `_pending_exports` 的排空点相同。
  最后一分块没有下一步，由 `_free_request` 的 flush 兜底（handoff eager 推送
  的同一条路径，见 REPORT §2 的 `submit_handoff_exports_now`）。
- **段的定义**：边界 `c = k · 4096`（段长取 store 侧既有
  `STORE_EXPORT_TAIL_INTERVAL` 口径，与 harness 的
  `VLLM_PREFIX_CACHE_RETENTION_INTERVAL=4096` 一致）；要钉的是窗口 / state 组
  在 `[c − need, c)` 的尾块集合，`need` 由既有可达掩码逻辑给出（复用
  `SlidingWindowManager.reachable_block_mask`，显式传
  `retention_interval=4096` 计算，不要依赖本地 retention 的取值——本地
  retention 为 `None`（dense）时本地掩码是全选，按步写仍只选段尾）。

---

## 4. 设计

### 4.1 选哪些页

仅滑窗组（g22–31）与压缩器 state 组（g32–41）在每个段边界 `c` 的尾块，
且只处理本步新登记范围（`cache_blocks` 的
`num_cached_blocks → num_full_blocks` 区间）跨过的段。全注意力类组在 step
导出中的掩码为空。每个段生成一份写记录 `(request_id, c, {group: [block_id]})`；
同一步跨多个段时合并成一个 `ReqMeta`（`page_masks` 覆盖这些段）。

段尾块的定位复用导出既有路径：`pin_export_blocks`
（`kv_cache_coordinator.py:951`）已经会按组解析块并 `touch`。但它按整请求
掩码工作且第一个缺页组就抛错；本方案需要的是"按新登记区间、按组返回块号"
的增量版本——从它拆出按组解析的 helper 复用，不要整段复制。

### 4.2 钉页登记与所有权移交

- 登记表放在 `KVCacheCoordinator`：`{request_id: [CheckpointPin]}`，
  `CheckpointPin` 至少含 `segment`、`block_ids_by_group`、创建时间。
  钉页在 `cache_blocks`（`kv_cache_coordinator.py:1396`，各单类管理器缓存
  之后）执行。
- 移交：调度器在 `build_connector_meta` 前（或经连接器钩子在同一步）把
  "内容已完成"的 pin 列表交给 Mooncake store 调度器，同时给一个释放回调
  （Mooncake 调度器与 `KVCacheManager` 同在 EngineCore 进程，可直接持有
  回调，不要绕 worker RPC）。store 调度器据此构造 `_Export`（复用现有类，
  `phase="step"`），其 `lease.release()` 走这个回调把 `ref_cnt` 扣回去。
- 请求 abort / 抢占 / 未被移交就结束时，`Scheduler._free_request` 路径必须
  释放该请求的全部未移交 pin（参照 `_free_request` 对连接器延迟释放的处理）；
  已移交的由 store 调度器的 TTL 兜底（§4.4）。

### 4.3 store 调度器：step 导出

新钩子（参照 `on_unified_kv_handoff`，`store/scheduler.py:263`）：

```text
on_unified_kv_checkpoint_tails(request_id, pins, release) -> None
    为每个 pin 段构造 ReqMeta(is_export=True, page_masks=段尾掩码,
    token_len_chunk=segment, block_hashes=前缀哈希截断到 segment,
    phase 记为 step)，export_id 用 ukv-export:<rid>:ckpt<segment>:<uuid>
    登记 _exports[export_id] = _Export(lease=回调适配, phase="step", attempts=0)
    记 _step_segments[request_id].add(segment)（覆盖统计 + TTL 清理，仿 _handoff_exports）
```

`finished_exports` 的收齐与释放走现有 `update_connector_worker_meta`
（`:411`）不改语义，只按 `phase` 分派失败处理（§4.4）。

### 4.4 失败语义（与现有 best-effort 的关键区别）

- worker 在 `failed_exports` 里报告失败时：`phase="step"` 的导出**不释放钉页**，
  `attempts += 1` 后在下一步 `build_connector_meta` 重新入队同一 `ReqMeta`；
  上限 3 次。达到上限才释放钉页并打 error 日志
  `Mooncake checkpoint export gave up: request=%s segment=%d`。
- TTL 兜底：`build_connector_meta` 的周期清扫（仿 `_handoff_exports` 的
  3600 s 清理，但 pin 的 TTL 用 300 s）强制释放超时 pin 并打 error。
  正常路径下 pin 存活应为秒级；TTL 触发即视为 bug，上 p128 前必须清零。
- handoff / finalize 的现有失败回退不变，但要明确：它补不回已丢的段尾。
  所以验收看的是 step 写的段覆盖率，而不是 handoff 的 `dropped_tails`
  （开关打开后该计数会把"已由 step 写供给"的段也算作 dropped，口径变化
  要在 `store_report.py` 里处理，见 T7）。

### 4.5 日志与统计

`phase=` 放行尾，保持现有解析器兼容：

- `Mooncake checkpoint queued: request=%s segment=%d pages=%d attempt=%d phase=step`
- `Mooncake checkpoint done: request=%s segment=%d seconds=%.3f phase=step`
- `Mooncake checkpoint gave up: request=%s segment=%d attempts=%d phase=step`
- 请求结束汇总：`Mooncake checkpoint summary: request=%s segments=%d written=%d failed=%d phase=step`
  （`segments` = 该请求越过的段数，由登记表计数；覆盖率 = written / segments）

### 4.6 配置

| 开关 | 默认 | 说明 |
|---|---|---|
| `UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE` | `0` | 新增，`UnifiedKVConfig.store_checkpoint_step_write`。仅 producer 校验：要求 `store_export`、`producer_apc`、守恒池、peer fetch（consumer 上惰性，参照 `store_export_at_handoff` 在 `config.py:480` 的处理）。与 `store_export_at_handoff` 独立，可单独开；p128 主档位两者都开。 |
| 段长 | 4096 | 复用既有 `STORE_EXPORT_TAIL_INTERVAL` 口径，本期不新增配置项。 |

### 4.7 不做的事

| 方向 | 为什么不做 |
|---|---|
| 全注意力类组按步写 | 它们活到 handoff，覆盖已 99.9%；按步写只增加每步调度开销与 RDMA 流量 |
| 本地 retention 改回全部尾 / 改 `tail_segments=-1` | E2 已证伪（handoff 时刻钉 + 长持有）；本方案下 handoff 的尾参数维持 2 段作兜底 |
| 移植上游分叉点（junction）保留 | 我们的树没有 `shared_prefix_boundary` 机制，是另一个独立改动；段 checkpoint 落盘后若缺口仍在尾部对齐，再评估 |
| 改 store key / 加作废通道 | 内容寻址 + 钉页已保证字节正确，不需要 |

---

## 5. 实现任务

建议顺序：T0 → T1 → T2 → T3 → T4 → T5 → T6，跑 §6，再做 T7–T9。

**T0. 前置核实（不过关就停下来改设计）**：
1. g32–41 的 `state_cache` 组走哪个单类管理器（预期
   `SlidingWindowManager`）：打印 `packed group` 的 spec 类与
   `KVCacheCoordinator` 里对应的 manager 类确认。若是原地更新的递归状态
   （类 Mamba），钉页防不了内容变化，需要写时复制——停下并在
   `PLAN_mooncake_store_unified_kv.md` 记录，不要硬做。
2. worker 的保存去重：handoff 导出与 step 写对同一 key 重复 put 时，
   worker 是否先 `save_exists` 跳过（看 `mooncake/store/worker.py` 的保存
   路径与 `save_exists_count` 指标）。若不去重，量一下重复字节占比再决定
   是否要在 handoff 掩码里减掉已写段（默认先不减）。
3. `finished_exports` 的产生点（`worker.py` 的 `_get_and_clear_finished_sending`
   一带）与现有导出"一步滞后入队"是否相容（finalize 导出就是这么走的，
   预期无问题，确认即可）。

**T1. 配置**（`vllm/v1/unified_kv/config.py`）：新增
`store_checkpoint_step_write`（字段参照 `:373-377`，解析参照 `:1249` 一带，
producer 校验参照 `:480`）。单测加在 `tests/v1/unified_kv/test_config.py`。

**T2. 核心钉页登记**（`vllm/v1/core/kv_cache_coordinator.py`）：
- `cache_blocks`（`:1396`）在各管理器缓存之后，若开关开且本步新登记区间
  跨过段边界，对窗口 / state 组按 §4.1 定位尾块并 `touch`，登记
  `CheckpointPin`。从 `pin_export_blocks`（`:951`）拆出按组解析 helper 复用。
- 提供 `drain_checkpoint_pins(request_id, upto_tokens)`（返回内容已完成的
  pin 并转出所有权）与 `release_checkpoint_pins(pins)`（扣回引用）。
- 增量计算：只看新登记区间，禁止按整 prompt 遍历页（§8 风险 1）。

**T3. 连接器 plumbing**：
- `kv_connector/v1/base.py`：`on_unified_kv_checkpoint_tails(request_id, pins, release)`
  （默认 no-op）；`multi_connector.py` 转发（参照 handoff 钩子的转发）。
- Mooncake `connector.py`：转给 scheduler。
- 引擎调度器：在 `build_connector_meta` 之前把各请求的已完成 pin drain
  给连接器（请求结束时在 `_free_request` 里 flush 剩余 pin 并释放未移交的）。

**T4. Mooncake 调度器 step 导出**（`mooncake/store/scheduler.py`）：按 §4.3、
§4.4 实现；`_Export` 复用，`phase="step"`；`update_connector_worker_meta`
（`:411`）对 step 导出分派重试 / 释放；TTL 清扫并入 `build_connector_meta`
（`:449`）既有清扫点。日志按 §4.5。

**T5. worker**：预期不改。若 T0.2 显示不去重且重复字节显著（> step 写总量的
20%），在保存路径对 step 已写 key 做 exists 跳过，并加单测。

**T6. 单测**：见 §6.1。

**T7. harness（`/dockerdata/agentx_repro`，仓库外）**：
- 冻结树：参照 `freeze_headho.sh` 做 `freeze_headck.sh`：
  `cp -al trees/headho trees/headck`，生成 `headck/checkpoint_step_write.diff`。
  **硬链接树绝不原地编辑**，替换文件先 `rm` 再 `cp`；`trees/README.md` 加一行。
- `scripts/start_ukv_4p4d.sh`：`case` 列表加 `headck`；`UKV_STORE_CHECKPOINT_STEP_WRITE`
  → `UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE` 只进 `P_ENV`（脚本会 unset 所有
  `UNIFIED_KV*`，必须显式透传）。
- `scripts/run_case.py`：`UKV_STORE_CHECKPOINT_STEP_WRITE` 加进 `env_overrides`。
- `scripts/store_report.py`：解析 `phase=step` 的 queued / done / gave up 与
  summary 行，输出段覆盖率；开关打开时 handoff 的 `dropped_tails` 单独标注
  口径（不再当作丢失指标）。

**T8. smoke 驱动**（`pd_dsv4_run/mooncake_store_20261019/`）：新驱动
`midfork_driver.py`（结构参照 `tailfork_driver.py`）：A 约 44K；等 A 的 step
写与 handoff 都 settle；可选地用并发填充把 P 顶到高占用（参照
`concurrency_driver.py` 的填充方式）；重置 P 本地缓存后发
B = A 的前约 21K + 不同结尾。期望见 §7.1 S8。

**T9. 文档**：`docs/design/unified-kv-conserve-pool-writeback.md` §3.10 一带
补一段"checkpoint 尾按步捕获"，写明不变量：段尾在释放前钉住、put 成功才
释放、失败有界重试。

---

## 6. 测试

### 6.1 新增单测（CPU 为主）

放在 `tests/v1/kv_connector/unit/test_mooncake_store_export.py`、
`tests/v1/unified_kv/`（需要真实 coordinator 的用例复用既有 helper）。

| # | 用例 | 验证什么 |
|---|---|---|
| 1 | `test_checkpoint_tail_pinned_before_skipped_free` | 真实 coordinator：让一段尾被 `cache_blocks` 登记后，强制 `remove_skipped_blocks` + 大量分配施压，钉住的块不被重新分配、哈希仍在 |
| 2 | `test_step_export_selects_only_window_state_tails` | step 导出的掩码只含窗口 / state 组段尾；全注意力组为空；同一步多段合并 |
| 3 | `test_step_pin_released_only_after_all_workers_finish` | 收齐 4 个 worker 前不释放；收齐后引用回到钉前 |
| 4 | `test_step_export_failure_keeps_pin_and_retries` | `failed_exports` 后 pin 仍在、下一步重入队；3 次后释放并打 gave up |
| 5 | `test_abort_releases_untransferred_checkpoint_pins` | 请求 abort 后未移交 pin 全部释放，空闲块数回到基线，无泄漏 |
| 6 | `test_store_hit_at_checkpoint_from_step_write_alone` | 只有 step 写（无 handoff 导出）时，查找能在段边界命中（组齐全后） |
| 7 | `test_checkpoint_step_write_config` | 开关校验：非 producer / 缺 store_export 时 fail-closed；consumer 惰性 |
| 8 | `test_handoff_export_unchanged_with_step_write_on` | handoff 导出的严格部分、闸门行为与 headho 一致（回归） |

### 6.2 既有测试与基线（数字来自 REPORT §2，跑前先复核）

```bash
cd /dockerdata/vllm-unified-memory-pool
# Mooncake 导出 / coordinator（headho 基线 61 passed）
UNIFIED_KV_CONSERVE_POOL=0 .venv/bin/python -m pytest \
  tests/v1/kv_connector/unit/test_mooncake_store_export.py \
  tests/v1/kv_connector/unit/test_mooncake_store_coordinator.py -q
UNIFIED_KV_CONSERVE_POOL=0 .venv/bin/python -m pytest \
  tests/v1/kv_connector/unit -k "mooncake or nixl" --continue-on-collection-errors -q
# CPU 回归：失败集合必须与 88 个已知失败完全一致（grep 要限定 ^(FAILED|ERROR) tests/）
bash pd_dsv4_run/mooncake_store_20261019/regress.sh   # 以仓库内现行脚本为准
# GPU kernel（写回 / 驱逐环）
.venv/bin/python -m pytest tests/kernels/test_unified_kv_peer_fetch.py -k "swapped or ring" -q
uvx ruff@latest check <改动的 .py 文件>
```

---

## 7. 端到端验证

### 7.1 smoke（工作区 `run_pd.sh`，参数与既有 HO_* 相同，每次 `UKV_STORE_FRESH=1`）

先重跑 S1（字节核对）、S4（尾部分叉）、S6（并发兄弟）在开关开下的版本，
确认无回归；再跑两个新用例：

| 用例 | 要点 | 通过标准 |
|---|---|---|
| S8 中间分叉（新，`midfork_driver.py`） | A 44K → B = 前 21K + 异尾；开关 0 / 1 各一次 | 开关 1：B 的 store 命中 ≥ 20480（`floor(21K/4096)·4096`）；开关 0：显著低于此（预期只有本地或 0） |
| S9 中间分叉 + 池压力（新） | S8 基础上，A 与 B 之间用并发填充把 P KV 顶到 > 85% 再发 B | 开关 1：B 的 store 命中仍 ≥ 20480，put/get SHA 0 差异；开关 0：命中塌陷（复现丢尾） |

字节正确性：S8 / S9 都开 `UKV_MC_SHA`，put/get 0 差异；条件允许时对 B 的
store 加载页做 `PAGE_HASH` 与 prefill 安装页比对（注意 `PAGE_HASH_ALL` 会让
D 晚约 10 s 才解码，注入类等待要 ≥ 15 s，见 REPORT §6 坑 3）。

### 7.2 p128 AgentX（冻结树 `headck`，每档约 1.6 h，独占 8 卡）

开跑前 `nvidia-smi` 显存约为 0、无其他 agentx tmux。主档位 C1 = E1 配置 +
按步写；同一脚本里紧接着跑第二次（避免两档之间 GPU 空闲，见 REPORT §5.1）：

```bash
cd /dockerdata/agentx_repro
tmux new -d -s agentx_ck1 "env UKV_VARIANT_OVERRIDE=headck UKV_APC_RESTORE_TIMEOUT_S=60 \
  UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2 \
  UKV_STORE_CHECKPOINT_STEP_WRITE=1 \
  bash scripts/run_sweep.sh $PWD/runs/sweep_headck_t60_$(date +%Y%m%d_%H%M) ukv-store 128"
# 对照（可选，若需隔离按步写的净效应）：同上但 UKV_STORE_CHECKPOINT_STEP_WRITE=0，
# 应复现 E1（88.7% ± 噪声）
```

### 7.3 分析

沿用 REPORT §7 的流程（`store_report.py`、`export_loss.py`、`gap_analysis/`
的 `tails_model.py` 等，`GAP_CASES` 追加 C1）。新增必看指标：段覆盖率
（summary 行汇总）、gave up 次数、step 写总量与 handoff 重复 put 字节
（`metrics.jsonl` 的 `mooncake_store_operation_bytes_total{operation="save_put"}`，
与 E1 的 25.0 GB 对比）、D 的 `nixl_xfer_time` p50 / p90、P 的步长冻结
（`gap_analysis` 的 gauge 冻结口径：≥10 s 冻结段总时长，E1 为 461 s）。

### 7.4 验收标准（C1 对比 E1）

**必须满足**：
- P / D 0 致命错误、0 环溢出、0 `owner binding timed out`、AIPerf 0 错误；
- 段覆盖率 ≥ 99%，gave up = 0，step pin 的 TTL 强制释放 = 0，运行结束时
  待处理 pin / export 全部排空；
- S1 / S8 / S9 字节核对 0 差异，TV 在 A/A 内；
- 输出吞吐 ≥ E1 的 97%（≥ 227 tok/s），TTFT 均值 ≤ E1（184 s）；
  P KV 均值 ≤ E1 + 2 个点（≤ 65%）；store 0 淘汰；
  D `nixl_xfer_time` p90 恶化 ≤ 20%。

**目标**：
- 发送窗口总复用 ≥ **90.5%**，力争 92%（E1 88.7%；`tails_model` 全 checkpoint
  上界 92.3% + 本地补充）；
- 最后 10 分钟总复用 ≥ 88%（E1 83.2%），即不再随 P 填充衰减；
- `tails_model.py`"按实际导出"的 store 可达 ≥ 91.5%，且与实测差 < 2 个点。

若总复用落在 ±2 个点噪声带内（E1 vs E0 同代码差 2.1 点的教训），以段覆盖率、
每次导出的丢弃量、`tails_model` 可达 vs 实测差这三个低噪声指标下结论，
并用第二次运行复核。

---

## 8. 风险与缓解

| # | 风险 | 怎么看出来 | 缓解 |
|---|---|---|---|
| 1 | 每步钉页计算拖慢 P 调度（现有 `pin_export_blocks` 对 state 组遍历全 prompt 页，是 §5.4 的长停顿候选） | P 步长、gauge 冻结总时长 vs E1 的 461 s | 只处理新登记区间（T2 硬性要求）；单测里给 cache_blocks 加页数上限断言 |
| 2 | pin 泄漏（abort / 异常路径没释放）→ P 池被钉死 | 空闲块基线、TTL 释放计数、S7 类故障 smoke | 移交前在 `_free_request` 释放、移交后 TTL 兜底；单测 5；p128 验收含"结束排空" |
| 3 | state 组字节在缓存后仍被原地改写（T0.1 不过关） | put/get SHA、S8 字节核对 | 停下改写时复制设计，不要用"钉页 + 直接读"硬上 |
| 4 | put 读到未算完的块（入队太早） | S1 / S8 字节核对 | 一步滞后入队（§3）；最后一分块在 `_free_request` flush（此时前向已完成） |
| 5 | put 失败后钉页长期持有 → 池压力反升 | gave up / TTL 计数、P KV | 有界重试 3 次 + 300 s TTL；段尾总量小（每段几十页），即使全滞留也可控 |
| 6 | 与 handoff 导出的重复 put 浪费 RDMA（store 走 `mlx5_bond_1`，与 NIXL 的 `bond1` 争用，REPORT §4 E） | save_put 字节 vs E1、D `nixl_xfer_time` p90 | 先测（T0.2 / T5）；显著才在 handoff 掩码里减已写段 |
| 7 | 本地 retention 为 dense 的部署下选段口径漂移 | 单测 2 覆盖 retention=None 的情形 | 显式传 `retention_interval=4096` 算掩码，不依赖本地 retention（§3） |

---

## 9. 回滚

`UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE=0`（默认）：不钉段尾、不产生 step
导出，`cache_blocks` 与 store 调度器行为与 headho 完全一致。冻结树
`trees/headho` 保持不动，E1 配置即回滚态。

---

## 10. 交付物与记录

1. 仓库改动保持**未提交**，等人工逐行 review（AGENTS.md）。如被要求提交，
   commit 消息带 AI 协助 trailer。
2. `trees/headck`（含 `checkpoint_step_write.diff`），`trees/README.md` 加一行。
3. harness 改动（`start_ukv_4p4d.sh`、`run_case.py`、`store_report.py`）与
   smoke 驱动 `midfork_driver.py`。
4. `PLAN_mooncake_store_unified_kv.md` §9.16：改动摘要、T0 核实结论、smoke
   结果、p128 指标表（与 REPORT §0 同列，另加段覆盖率与 step/handoff 写字节）、
   结论与下一步。
5. 可选：一份结果 HTML 报告（参照 `REPORT_store_export_at_handoff.md` 的形态）。

---

## 附录 A：关键代码位置（写作时的工作区）

| 位置 | 作用 |
|---|---|
| `vllm/v1/core/kv_cache_manager.py:472, 516, 537` | 每步分配三段式：释放窗口块 → 分配新块 → 登记缓存（**钉页挂钩 :537**） |
| `vllm/v1/core/kv_cache_coordinator.py:951` `pin_export_blocks`；`:1396` `cache_blocks` | 现有整请求钉页（拆按组 helper 的来源）；**登记表宿主** |
| `vllm/v1/core/single_type_kv_cache_manager.py:702, 2195, 2206, 2385-2418` | 滑窗管理器与可达掩码（段尾定义） |
| `vllm/v1/core/block_pool.py`（`free_blocks` / `_maybe_evict_cached_block`） | 释放进空闲队列、重新分配前删哈希 |
| `vllm/v1/core/sched/scheduler.py` `_free_request` | 请求结束：flush 剩余 pin、释放未移交 pin |
| `kv_connector/v1/mooncake/store/scheduler.py:263, 309, 411, 449` | handoff 钩子（新钩子模板）、`_queue_export`、完成收齐释放（**step 失败分派点**）、元数据构建与清扫 |
| `kv_connector/v1/mooncake/store/coordinator.py:214, 228` | `replay_mask` / `tail_mask`（段口径来源） |
| `kv_connector/v1/mooncake/store/worker.py`（`_SendQueue`、`_get_and_clear_finished_sending`、保存路径） | 发送队列、完成上报、save_exists 去重（T0.2 核实点） |
| `vllm/v1/unified_kv/config.py:373-377, 480, 1249` | handoff 导出配置（新开关的字段 / 校验 / 解析模板） |
| `vllm/v1/unified_kv/finalize.py` | `UnifiedKVFinalizedPrefix.pin` 与 lease 语义（step lease 适配的参照） |

## 附录 B：已知坑（沿用 REPORT §6，仍适用）

- `regress.sh` 基线比较要 `grep -E "^(FAILED|ERROR) tests/"`；`-k "mooncake or nixl"`
  要加 `--continue-on-collection-errors`（缺 `ray`）。
- 不要在 `trees/*` 里以其为 cwd 跑工具（会生成 `.ruff_cache`）；冻结树是硬链接，
  替换文件先 `rm` 再 `cp`；`diff -rq` 有差异返回 1，`set -e` 脚本要 `|| true`。
- `run_pd.sh` / `start_ukv_4p4d.sh` 会 unset 全部 `UNIFIED_KV*` / `UKV_*`，
  新开关必须在脚本内显式透传，且只给 P 的开关在 consumer 上保持惰性。
- smoke 驱动按日志行计数等待会被异步导出误触发，每个请求后要等 settle。
- `PAGE_HASH_ALL` 让 D 在 handoff 后约 11 s 才解码，注入类等待 ≥ 15 s。
- AgentX p128 单次运行噪声 ≥ 2 个点；结论优先用低噪声指标（§7.4）。
- AIPerf 偶发个别请求连接错误（代理连接复用竞态）会让 `analyze.py` 在缺
  指标的记录上崩溃；排除该条记录后生成 `summary.json` 即可，不必改脚本。

## 附录 C：分析脚本

沿用 `pd_dsv4_run/mooncake_store_20261019/gap_analysis/` 与 REPORT §7 的流程；
本方案新增的只是 `store_report.py` 的 step 段统计（T7）。`tails_model.py` 的
"全部 checkpoint 尾 + 按实际导出"一档即本方案的模型预期（92.3%）。
