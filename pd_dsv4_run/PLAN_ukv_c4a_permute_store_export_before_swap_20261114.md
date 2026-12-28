# PLAN：C4A 重排与 Store 复合键解耦（导出先于 `swap_packed_slots`）+ 控制面零成本加速

- 日期：2026-11-14
- 工作树：`/dockerdata/ukv3m/agentx_repro/trees/hg13`（实现以此为准；工作区 `/dockerdata/vllm-unified-memory-pool` 对齐时同步）
- 证据跑次：`ukvhg13_wf_cg288_r2_5p3d_p320`（5P3D / P320；P 本地 APC ≈ 0.2%，外部 Store 命中 ≈ 76%–93%）
- 前置：
  - `PLAN_producer_c4a_prefill_permutation.md`（置换 → warm_release 整块回收）
  - `PLAN_store_export_at_handoff.md`（handoff 闸门导出）
  - `RESULTS_ukv_surpass_baseline_u90_and_5p3d_20261113.md`（`COALESCE` 15× 键减负 vs `PERMUTE` 互斥）
  - `SUMMARY_glm51_ukv_p16_full_optimization_20261114.md`（P0：关 permute 开 coalesce）

---

## 0. 一句话目标

**同时拿到两件事**：Store 侧复合键（`cprefix`）在未打散物理布局上做 handoff 增量导出（≈15× RPC/键减负）；GPU 侧仍执行 C4A `swap_packed_slots`，使 `warm_release` 实打实收回 ≈0.40 × C4A 整块，把 5P3D 下 P 池借出占比从 ~50% 压回 ~32%。控制面再用已有开关把 `swap_block_keys` / `evict` 与 GPU 前向重叠，并在低本地命中场景直接淘汰键。

---

## 1. 问题本质（宏观）

### 1.1 同构打包 vs 跨层重排的物理互斥

DeepSeek-V 系 C4A 在 conserve 池里以「页索引对齐的跨层打包块」分配：同一物理块在 15 个 C4A 层上持有同序号页。这样 Store 可以把同掩码语义的多层收成一个复合键（scatter-gather 一段大 RDMA），键数降一个数量级。

Warm handoff 的目标相反：每层只把 ~40% warm 页交给 Decode；若不重排，warm 集合在层间错位，打包块要等全部 holder 释放才能回池，实测几乎收不回整块（P 侧红带长期钉在 ~0.95·⌈L/64⌉）。跨层 `swap_packed_slots` 把 cold 集中到前段、warm 集中到后段，释放才变成整块。

因此：**复合键读的是「层同构」快照；NIXL/warm_release 需要的是「层错位后的」布局。** 二者不是功能互斥，而是**时间序互斥**——只要导出视图在重排之前提交（或拷贝完成），就可以串行兼得。

### 1.2 为何导出量很小

外部命中 76%–93% 时，命中前缀已在 Store；`UKV_STORE_EXPORT_AT_HANDOFF` 真正要写的是末尾尚未落盘的增量（量级：数千 tokens / 请求，而非整段 prompt）。闸门仍须保证：导出读完物理槽之前不放行 `OWNER_BOUND`（见 `PLAN_store_export_at_handoff.md` §2.2）。

### 1.3 控制面成本与本地 APC 性价比

`swap_packed_slots`（Triton）本身是百微秒级；瓶颈在调度器侧 `permute_unified_kv_pages` → `swap_block_keys` 的 Python 哈希表维护，以及偶发的 gen2 GC（实测可占该路径 69%–89% 停顿）。向 Decode 交接只依赖改完后的 `req_to_blocks`；本地 APC 表更新不在 NIXL 关键路径上。5P3D 下 P 本地命中仅 ~0.2%，为这点命中维护 15 层双向键交换性价比极低。

---

## 2. 现状映射（微观）

### 2.1 今日顺序（互斥成立的原因）

| 阶段 | 位置 | 行为 |
|---|---|---|
| 末 chunk 入队 | `Scheduler._queue_unified_kv_c4a_permutations` | 把 `C4APermuteSpec` 放进 connector meta |
| 末 chunk 步（forward 前） | `base_worker._apply_unified_kv_c4a_permutations` | `swap_packed_slots` + peer-fetch 行表 regroup |
| 请求结束 | `Scheduler._connector_finished` → `_settle_unified_kv_c4a_permutation` | `permute_unified_kv_pages`（行表交换 + **同步** `swap_block_keys`） |
| 随后 | `_offer_unified_kv_handoff` → `on_unified_kv_handoff` | 按**已重排**布局排队 Store 导出 |
| 步后 flush | `EngineCore` → `submit_handoff_exports_now` | 发送线程优先 `batch_put` |

`UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1` 依赖层同构打包；`PRODUCER_C4A_PERMUTE=1` 后同块多层页号不一致，coalesce 路径要么关掉要么走 per-layer 寻址（`store/worker.py` 在非 page-contiguous 时对 permute 直接 `RuntimeError`）。P0 文档因此写成「关 permute 开 coalesce」。

### 2.2 已具备、几乎零改动的开关

| 开关 | 现状 | 本计划动作 |
|---|---|---|
| `VLLM_GC_DISABLE_FULL_COLLECTIONS=1`（`env_b.sh` 经 `UKV_GC_DISABLE_FULL_COLLECTIONS`） | 已开 | **保持**；消除 permute 路径 gen2 全量 GC |
| `UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees` | 已开；白名单在 `config.POST_DISPATCH_ITEMS` | **扩展**白名单：加入 `swap_block_keys`、`evict_c4a_keys`（或统一名 `permute_keys`） |
| `UKV_STORE_EXPORT_AT_HANDOFF=1` + `TAIL_SEGMENTS` | 已开 | 保留闸门语义；**提前**到 `swap_packed_slots` 之前提交增量导出 |
| `UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK` | 与 permute **互斥** | 解耦后允许 **两者同开** |

### 2.3 容量账（目标态）

- 置换开启 + warm_release：P 在 D 解码期对单请求 C4A 持有 ≈0.60·n（释放 ≈0.40·n 整块）。
- 5P3D 借出占比经验值：~50%（`PERMUTE=0` / 冷钉扎）→ ~32%（`PERMUTE=1` 实释放）。
- Store 复合键：键数 / `load_get` 量级继续享受 coalesce 的 ~15×（导出只扫增量尾，绝对字节更小）。

---

## 3. 目标架构

```
末 prefill chunk 计算完成（层同构打包仍在）
        │
        ▼
┌───────────────────────────────────────┐
│  A. Store 增量导出（复合键 / coalesce） │  ← pin + 排队 batch_put
│     或异步快照视图（addr/size 列表拷贝） │     闸门 hold 绑定
└───────────────────────────────────────┘
        │  导出已提交（读侧持有 pin / 快照）
        ▼
┌───────────────────────────────────────┐
│  B. swap_packed_slots（GPU）          │  ← 供 NIXL / peer-fetch 行表
│     + req_to_blocks 行交换（调度器）   │
└───────────────────────────────────────┘
        │
        ├─► NIXL handoff / OWNER_BOUND（等导出闸门）
        ├─► warm_release → 整块回 P 池
        └─► C. swap_block_keys / evict  → POST_DISPATCH（与下步 GPU 重叠）
```

**不变量**：

1. Store 读到的物理字节 = 重排前布局；NIXL 读者看到的 = 重排后布局。
2. 导出 pin / 快照在 `swap_packed_slots` 改字节之前建立；闸门在本 rank 写完前不放行绑定。
3. 交给 Decode 的 block id 必须已反映行表交换；APC 键维护可晚于派发。

---

## 4. 工作包

### WP1 — 核心解耦：导出提交 ≺ `swap_packed_slots`

**目标**：`COALESCE=1` 与 `PERMUTE=1` 可同时开启；handoff 增量导出读未打散布局。

**做法（推荐路径：延迟 GPU 重排到导出提交之后）**：

1. **拆开「末 chunk 步」里的 permute 时机**  
   - 今日：`_apply_unified_kv_c4a_permutations` 在末 chunk 的 connector 元数据路径上、与该步 forward 绑定前执行。  
   - 改为：末 chunk 只收集 top-k / 算 plan / 准备 offsets；**不**调用 `swap_packed_slots`。  
   - 在 `request_finished` / handoff 路径上：先 `_offer_unified_kv_handoff`（或等价的「仅排队导出」），确保 `on_unified_kv_handoff` → pin + `add_priority_request` 已提交；再 RPC/本地执行 `swap_packed_slots` + peer-fetch `permute_page_table_rows`。

2. **调度器 settle 顺序翻转**（`scheduler.py` `_connector_finished` / `_free_request`）  
   - 今日：`_settle`（行表+keys）→ `request_finished` → `_offer_unified_kv_handoff`。  
   - 目标：  
     - （可选）先用**重排前** block ids 构造 handoff 导出租约（Store 只关心内容哈希 + 物理 addr）；  
     - 提交导出 / 建立 pin；  
     - 再 settle：行表交换（同步）+ keys（见 WP3 可 defer）；  
     - 再把**重排后** block ids 交给 NIXL `request_finished_all_groups`。  
   - 若 handoff 前缀对象今日从 `get_block_ids` 取重排后表，需明确：导出租约用「重排前快照的 `(group, block_id)` 或 worker 侧 layer_slices 地址」，NIXL 元数据用重排后表——两套视图，禁止混用。

3. **Worker 导出地址**  
   - coalesce 路径继续用打包块 base + 段列表；必须在 `swap_packed_slots` 之前采样 `addr/size`（或持有 pin 使拷贝与交换在不同 stream 上有事件序：`export_copy.wait() → swap`）。  
   - 最小正确性：同一 CUDA stream 上 `export_d2h/rdma_reg` 完成后再 launch swap；或 pin 页直到 `batch_put` 读完（已有 export gate）。

4. **配置门闩**  
   - 删除 / 放宽「permute ⇒ 禁止 coalesce」的硬失败；改为断言：**若两者同开，则导出提交必须 happens-before swap**（debug 下用 epoch / 序列号检查）。  
   - `UNIFIED_KV_PERMUTE_VERIFY=1` 仍可在 swap 后做槽位对拍；与 Store 无关。

**验收微探针**：

- 日志：`handoff_export_queued` 时间戳 < `c4a_swap_packed_slots` 时间戳（同 request_id）。  
- Store 侧随机抽检：导出块内容哈希 == 重排前对应逻辑页（可用 `UNIFIED_KV_PAGE_HASH` 或离线 dump）。  
- 打开 `COALESCE+PERMUTE` 不再 RuntimeError；`load_get` / 键数相对「仅 permute、无 coalesce」下降一个数量级量级。

**风险**：

- 末 chunk 若仍有 kernel 写 KV，必须等该步 device event 后再导出再 swap（今日 export 已假设「finished 步 device 已完成」）。  
- Early peer-fetch install 与行表 regroup 的时序：行表 regroup 必须与 `swap_packed_slots` 同临界区，仍在导出之后、NIXL 读之前。

---

### WP2 — 控制面：保持 GC 冻结全量回收

**目标**：不引入新代码路径，固定消除 permute 相关 gen2 停顿。

**做法**：

- 所有 5P3D / P320 及后续对比档位的 `env_b.sh` **继续**导出 `UKV_GC_DISABLE_FULL_COLLECTIONS=1` → `VLLM_GC_DISABLE_FULL_COLLECTIONS=1`。  
- 长稳跑观察 RSS / Python 堆；若需补救，仅在维护窗口显式 `gc.collect()`，不在 hot path 打开全量自动回收。

**验收**：Kineto / `VLLM_GC_DEBUG` 下 permute settle 区间不再出现数百 ms gen2；TTFT 尾部尖峰下降（与历史 69%–89% GC 占比对照）。

---

### WP3 — `swap_block_keys` / `evict` 进入 `UNIFIED_KV_POST_DISPATCH`

**目标**：交接临界路径只做 `req_to_blocks` 交换；哈希表维护与下一拍 GPU 前向重叠。

**做法**：

1. 扩展 `vllm/v1/unified_kv/config.py`：  
   `POST_DISPATCH_ITEMS` 增加 `swap_block_keys`、`evict_c4a_keys`（或合并为 `permute_keys`）。  
2. 拆分 `KVCacheCoordinator.permute_unified_kv_pages`：  
   - **同步必须**：`row[a], row[b] = row[b], row[a]`（以及 `_assert_no_block_aliasing` 若仍需要）。  
   - **可延迟**：`block_pool.swap_block_keys(key_swaps)`；失败/discard 路径的 `evict_unified_kv_c4a_keys`。  
3. `Scheduler._settle_unified_kv_c4a_permutation`：行交换后  
   `self._defer_to_post_dispatch(partial(pool.swap_block_keys, key_swaps))`  
   （与 `promote_keys` / `frees` 相同队列：`run_post_dispatch_work()` @ `scheduler.py` ~4417）。  
4. env 示例：  
   `UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees,swap_block_keys,evict_c4a_keys`

**正确性约束（必须写进实现注释与测试）**：

- 原 `PLAN_producer_c4a_prefill_permutation.md` 曾指出：写回作废（swapped ring）按块删 key，若延迟迁移可能把旧 key 挂回已被覆盖的块。  
- 本场景缓解条件：  
  1. 导出闸门未放行前 D 不写回；  
  2. post_dispatch 保证在「下一 schedule 开始前」跑完（现有队列语义：`ready`/`due` 绑 `_num_schedules`）；  
  3. 若该请求在 keys 完成前被 discard/abort，改为 **evict** 而非 swap（与今日 `_discard` 一致）。  
- 单测：模拟「行已交换、keys 未跑、中间有 `evict_blocks`」→ keys 闭包必须 no-op 或 fail-closed evict，禁止复活陈旧映射。

**验收**：

- settle 同步段 ≤ 行交换成本（目标 ≪ 原 5 ms APC key 路径）。  
- `swap_block_keys` 墙钟与 GPU forward 重叠；调度线程 CPU 剖析中该符号移出 critical section。

---

### WP4 — 低本地命中：`evict` 替代 `swap_block_keys`

**目标**：5P3D 类「本地 APC ≈ 0.2%、复用几乎全靠 Store」档位，去掉 15 层键双向交换。

**做法**：

1. 启发式（实现时做成显式开关 + 可选自动）：  
   - `UNIFIED_KV_C4A_PERMUTE_KEYS=swap|evict|auto`  
   - `auto`：当滑动窗口内 P 本地前缀命中率 < τ（默认 τ=1% 或 0.5%）时走 evict。  
2. `evict` 路径：settle 时只做行表交换；对私有区间 `[first_private_page, num_pages)` 调用已有 `evict_unified_kv_c4a_keys`（可 post_dispatch）。  
3. 更强选项（可选 WP4b）：P 侧 C4A 组 `enable_caching=False`（或对 bundled groups 禁用 APC），彻底不注册这些 key——Store 已覆盖前缀复用时损失可忽略。  
4. **不要**在高本地命中档（例如单机高 APC）默认 evict；由 env 按拓扑选择。

**验收**（`ukvhg13_wf_cg288_r2_5p3d_p320` 同负载）：

- `swap_block_keys` 调用次数 ≈ 0（或仅非 C4A）；`evict_unified_kv_c4a_keys` 覆盖私有区间。  
- 端到端 Store 命中 / 总复用不降（阈值 3%）；本地命中可降到 ≈0，可接受。  
- P 池借出占比仍应体现 WP1 的 warm_release（与 keys 策略无关）。

---

## 5. 建议落地顺序

| 里程碑 | 内容 | 依赖 | 预估 |
|---|---|---|---|
| M0 | 文档 + 探针点（export_ts / swap_ts / post_dispatch 计数） | — | 0.5 d |
| M1 | WP2 确认 env；WP3 白名单 + 拆分 settle（功能等效） | M0 | 1–2 d |
| M2 | WP4 `evict` 开关在 5P3D 打开，微基准 settle CPU | M1 | 0.5–1 d |
| M3 | WP1 导出≺swap + 允许 `COALESCE∧PERMUTE` | M1 | 2–3 d |
| M4 | 5P3D P320 A/B：容量红带 + Store RPC + TTFT/吞吐 | M2+M3 | 1–2 d 机时 |

**推荐实验矩阵**（同机环境，配置并行，不测机器差）：

| 档 | PERMUTE | COALESCE | EXPORT≺SWAP | KEYS | 期望 |
|---|---|---|---|---|---|
| A0 基线（今日互斥） | 0 | 1 | n/a | n/a | Store 快；P 借出 ~50% |
| A1 今日 permute | 1 | 0 | n/a | sync swap | P 借出 ~32%；Store 慢 |
| B1 本计划 | 1 | 1 | 是 | post_dispatch swap | 两者兼得 |
| B2 本计划+evict | 1 | 1 | 是 | evict | B1 + 更低 settle CPU |

判定：|Δ| > 3% 下结论；否则写「在波动内」。主指标：P 池借出占比（或红带 C4A hold）、Store `load_get` 次数 / `lookup_exists`、吞吐 tok/s、TTFT p50、正确性（既有 A/B token 协议）。

---

## 6. 风险与非目标

| 风险 | 缓解 |
|---|---|
| 导出与 swap 并发读改同一槽 | pin + CUDA 事件，或同 stream 严格序；闸门不放行 |
| 延迟 `swap_block_keys` 与写回删 key 竞态 | post_dispatch 期限 + abort→evict；单测强制覆盖 |
| Handoff 对象混用重排前后 block id | 导出租约与 NIXL meta 分类型/分字段；断言 epoch |
| PP>1 / 投机解码 | 沿用今日 permute 自动关闭条件，本计划不扩大使能面 |
| 关闭 P 侧 C4A APC | 仅低本地命中拓扑；高 APC 档禁止默认开启 |

**非目标**：改 Triton swap 内核；改 D 侧 warm 集合语义；扩大 store 容量；把 LOOKAHEAD / compressor 窗口迁回 P。

---

## 7. 代码锚点（实现时）

- `vllm/v1/core/sched/scheduler.py`：`_queue/_settle/_discard_unified_kv_c4a_permutation`，`_offer_unified_kv_handoff`，`_connector_finished`，`_defer_to_post_dispatch` / `run_post_dispatch_work`  
- `vllm/v1/core/kv_cache_coordinator.py`：`permute_unified_kv_pages`，`evict_unified_kv_c4a_keys`  
- `vllm/v1/core/block_pool.py`：`swap_block_keys`  
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py`：`_apply_unified_kv_c4a_permutations` / `swap_packed_slots`  
- `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/{scheduler,worker}.py`：`on_unified_kv_handoff`，`submit_handoff_exports_now`，`_build_coalesced_bundles` / `_prepare_coalesced_value`  
- `vllm/v1/unified_kv/config.py`：`POST_DISPATCH_ITEMS`，`producer_c4a_permute`  
- `vllm/v1/engine/core.py`：handoff export flush / OOB `CMD_HANDOFF_EXPORTS`

---

## 8. 交付物

1. 本 PLAN（本文）。  
2. hg13（及工作区同步）上的 WP1–WP4 补丁 + 单测。  
3. 探针日志字段与一份 5P3D P320 的 A0/A1/B1/B2 对照短报（`RESULTS_ukv_c4a_export_before_swap_*.md`）。  
4. `env_b.sh` 片段：`COALESCE=1`、`PERMUTE=1`、`EXPORT_AT_HANDOFF=1`、`POST_DISPATCH=…,swap_block_keys` 或 `…,evict_c4a_keys`、`GC_DISABLE_FULL_COLLECTIONS=1`。

---

## 9. 决策摘要（供评审）

| 议题 | 决策 |
|---|---|
| COALESCE ⊥ PERMUTE？ | **否**；改为导出 happens-before swap |
| 控制面 permute 能否提前到 prefill 中段？ | **否**；字节与 top-k 在末 chunk 才齐；仅 keys 可 post_dispatch |
| 5P3D 默认 keys 策略 | **evict**（或 auto）；高 APC 拓扑保留 swap |
| GC 全量回收 | **保持禁用** |
