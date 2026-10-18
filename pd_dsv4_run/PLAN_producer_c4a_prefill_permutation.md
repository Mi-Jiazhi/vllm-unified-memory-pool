# PLAN：Producer 侧 C4A 页「发布前置换」（方案 B）与后续前缀缓存修复

- 日期：2026-10-17
- 分支：`unified_kv_deepseekV4_flash`
- 前置材料：
  - `profile_analysis/trace128-12k-f542/prefix-cache-conserve-repro-20261016/repro_producer_prefix_hit.py`（调度器层复现脚本，本文所有"实测"数字的来源）
  - `profile_analysis/.../bundle_vs_namespace_capacity_explained.html`（bundle 整块回收问题图解）
  - `profile_analysis/.../prefix_cache_bug_explained.html`（前缀缓存失效图解）
  - `pd_dsv4_run/REPORT_universal_block_session.md`（窄块 / bundle 布局的由来与块数实测）
- 前提断言：**conserve pool 下，P 侧显存在 D 解码期间是瓶颈**（本计划不再单独验证这一点）。

---

## 实施状态（2026-10-17）

**已完成代码：WP0–WP7（M1、M2、M3 的代码部分）；§5.3–§5.5 端到端已在 8×H20 上跑完，结果见本节末尾"端到端验证"。未做：bs=4 的 3×3 A/A–A/B、LongBench 任务分数、容量墙扫描。** 开关 `UNIFIED_KV_PRODUCER_C4A_PERMUTE` 默认 0；调试校验 `UNIFIED_KV_PERMUTE_VERIFY=1`。

与原设计的偏差：

1. **`h` 和块序列由调度器下发，而不是 worker 自己推导。** 调度器在排入最后一个 prefill chunk 的那一步，把 `C4APermuteSpec(h, n, block_ids, epoch)` 放进 `NixlConnectorMetadata.unified_kv_c4a_permutes`。两侧输入因此逐字节相同；调度器也确切知道哪些请求的字节已被 worker 移动，可以处理下面第 4 条的竞态。
2. **TP 候选聚合。** 调度器看到的 top-k 是各 rank 按 rank 顺序拼接的结果（`aggregate`）。实机上各 rank 的索引器 top-k 并不相同：最初按"索引器在各 rank 复制、worker 用 `np.tile` 复现"实现，首轮 e2e 所有请求 digest 不一致、全部 fail-closed。现在 worker 在 TP CPU 组（gloo）上 `all_gather_object` 各 rank 的 top-k，按 rank 顺序拼接后再算 plan。带 spec 的那一步，所有 rank 都必须进入 `build_connector_worker_meta` 里的这次集合通信。digest 比对保留，任何不一致仍 fail-closed。
3. **WP6 改为整体排除。** 在 `_connector_finished` 才停止 eager 跟踪太晚：async 调度下，下一步的 store spec 已经生成；而且更早 chunk 的 store 在 store stream 上可能与置换并发读同一块。开关打开时，C4A 组直接不进 eager store。C4A 的 CPU 命中本来就是 0（见 PC5），没有损失。
4. **额外的安全处理。**
   - spec 已下发后请求被 abort 或抢占：worker 可能已经移动了字节，因此清除该请求私有 C4A 块上的全部 key。
   - 迟到的 digest 按 epoch 判为陈旧，同一 meta 里的候选一并丢弃。
   - PP>1、DCP/PCP>1 或开启投机解码（drafter 会用旧块表再写一次）时，功能自动关闭。
   - 只对 `do_remote_decode` 且 `max_tokens == 1` 的请求置换。
5. **WP4 仅在开关打开时启用**（命中按层安装）。同时修正了准入计数：命中按层安装后，被取出空闲队列的块是各层命中块的并集，而不是单层数量，否则空闲块紧张时 `get_new_blocks` 会失败。
6. `finalize_warm_pages` 改为 numpy 批量实现。与旧路径（`select_warm_pages` 加归档尾页规则）逐元素一致，有随机对拍测试覆盖，所以开关关闭时 handoff 的 warm 集合不变。

实测（44K prompt = 688 页 × 21 层，40% warm；GPU 为 H20）：

| 项 | 目标 | 实测 |
|---|---|---|
| 调度器置换（无 APC） | ≤ 1 ms | 0.82 ms |
| 调度器置换（APC，含 key 迁移 6964 个） | ≤ 1 ms | 5.0 ms（未达标；Python 逐 key 维护的下限，见下） |
| worker 侧 plan（finalize + plan + offsets/digest） | ≤ 0.5 ms | ≈ 1.0 ms（未达标） |
| GPU 置换（64K，5154 对，Triton） | ≤ 200 µs | 75 µs |
| 离线回收（`h = 0`，各层 warm 数相同） | ≈ 单层 warm 数 | 恰为 `n − freed_from` = 最小单层 warm 数 |

key 迁移不能延迟执行：写回作废（swapped ring）会按块删除 key，延迟迁移会把失效 key 重新挂回已被写回覆盖的块上。

代码位置：`vllm/v1/unified_kv/c4a_permutation.py`（纯函数、plan、digest、Triton 交换）；`base_scheduler.py`（spec、digest、校验）；`base_worker.py::_apply_unified_kv_c4a_permutations`；`Scheduler._queue/_settle/_discard_unified_kv_c4a_permutation`；`KVCacheCoordinator.permute_unified_kv_pages`；`BlockPool.swap_block_keys / relocate_block_keys`；`C4ABundleAllocator(external_hits=True)`。

测试：`tests/v1/unified_kv/test_c4a_permutation.py`、`test_c4a_permutation_manager.py`，以及 bundle allocator、block pool、archive scheduler、simple_kv_offload 中新增的用例。

### 端到端验证（2026-10-17）

配置：8×H20，P、D 各 TP=4+EP，NIXL PULL（UCX），peer fetch + conserve pool，`max_model_len=49152`，D 的 `gpu_memory_utilization=0.78`（0.85 时 CUDA graph 捕获 OOM）。脚本与原始数据在 `pd_dsv4_run/c4aperm_20261017/`。

**精度（bs=1，6 条 LongBench-v2，12K/32K/44K 各 2 条，32 token）**

| 对比 | token 完全一致 |
|---|---|
| A/A（开关 0 vs 0） | 5/6 |
| A/B（开关 0 vs 1，共 4 组） | 每组 5/6 |
| 开关 1 vs 1 | 5/6 |

唯一不一致的是 44K 的 `66f7a96c…`，在 A/A 里同样不一致，分叉点在答案之后（第 15–26 个 token）。置换计数 `mismatches=0`、`discarded=0`，`UNIFIED_KV_PERMUTE_VERIFY=1` 通过，`UNIFIED_KV_ASSERT_NO_ALIAS=1` 无报错。

**页内容校验。** §5.3"开关 0/1 每个逻辑页哈希完全相同"的验收标准在实机上做不到：P 每次启动后，prefill 中 token 2048 之后的 KV 字节都不同，A/A 也一样（12K prompt 全页哈希：前 32 页在所有运行间逐字节相同，之后 C4A 层每 rank 157/189 页不同，A/A 与 A/B 的差异页数和分布完全相同）。改用以下判据：

- D 收到的 warm 页与 P 安装时的哈希逐页一致：12K 全页模式每次 7040/7040，开关 0/1 各两次。
- 非 C4A 组（索引器、SWA、压缩器状态）的行表在开关 0/1 下逐项相同（84/84 个 rank×组）；C4A 组的块集合相同，只是顺序被置换。说明 prefill 期间的分配不受开关影响。
- warm 集合在 A/A 与 A/B 下的差异量相同（每对约 1170–1210 页，84 个 rank×层集合），没有系统偏移。
- copy engine 的取页与写回在 conserve 下都按层查行表（`ukv_layer_row`），不依赖各层行表相同。

**bench 输出（512 token、`ignore_eos`，47 个 prompt × 每模式 3 轮）。** 前 40 字符：18 个 prompt 六轮全同，28 个在同一模式内就不一致，1 个恰好按模式分开（12K bs=1：开关 0 三轮答 B，开关 1 三轮答 A）。按随机计算，这种按模式分开的情况期望约 0.9 个。对这个 prompt 又补了 7 次启动。前 3 次（开全页哈希）延续了 B/A 的分法；后 4 次在 bench 请求之前先发一个同 prompt、带 `top_logprobs` 的请求：

| 启动 | 先发请求的答案 | logprob(A) − logprob(B) | 同一实例上 bench 请求的答案 |
|---|---|---|---|
| 开关 0 第 1 次 | A | +0.125 | A |
| 开关 0 第 2 次 | A | 0.000 | A |
| 开关 1 第 1 次 | B | −0.250 | A |
| 开关 1 第 2 次 | A | +0.125 | B |

答案前的 token 概率都在 99.5% 以上，只有字母这一步是近似平局（A 35–47%，B 39–45%），差值落在 bf16 的 1–2 个量化步长内（0.125）。同一次启动里两个相同 prompt 的请求也会给出不同字母，两种模式都出现了 A 和 B，所以与开关无关。

**性能（ABAB，每模式 3 轮，512 token）**

| 点 | TTFT p50 Δ | TPOT p50 Δ |
|---|---|---|
| 12K × {1, 4, 16} | +0.3%, +0.3%, +0.2% | +0.7%, −0.7%, 0.0% |
| 32K × {1, 4, 16} | +3.5%, 0.0%, +0.1% | +0.7%, 0.0%, +0.7% |
| 44K × {1, 4} | +0.3%, +3.2% | +0.7%, +0.7% |

TPOT 的 0.7% 是 13.5 ms 上 0.1 ms 的报告精度。两个 TTFT 超出 2% 的点，其模式内运行间极差本身就是 3.2–5.8%（两种模式都有，每轮取值呈双峰），未超过 `ε_p50`。

**容量：D 解码期间 P 持有的 C4A 块（每请求）**

| prompt | 开关 0 | 开关 1 | 变化 | 计划预期（0.92n → 0.6n） |
|---|---|---|---|---|
| 12K（n=189） | ≈180 | 112.6 | −37% | 174 → 113 |
| 32K（n=500） | ≈490 | 300 | −39% | 460 → 300 |
| 44K（n=688） | ≈615 | 410 | −33% | 633 → 413 |

warm release 释放的整块数等于 `n − freed_from`（如 12K 释放 74 块）。P 的峰值占用不变，因为峰值出现在 prefill 阶段。本配置下 D 是容量瓶颈（32K 时 D 约 330 并发，P 开关 0 约 540、开关 1 约 880），所以容量墙扫描看不到 P 侧收益，没有跑。

**e2e 中发现并已修复的问题**

1. TP 各 rank top-k 不同导致 digest 全部不一致（见上面偏差第 2 条）。
2. `pull_worker.py::_read_static_warm_blocks` 的 `UNIFIED_KV_PAGE_HASH` 调试路径，在 1 页请求上 IndexError（与开关无关，调试代码原有问题），已加越界保护。

---

## 0. 摘要

conserve pool 的目标是让 P+D 合起来只保留一份 KV。默认的 producer 布局（region split + C4A bundle 分配器）把 21 个 C4A 层的第 k 页放在同一个物理块里。warm handoff 时每层各自选 40% 的页交给 D，但各层选的页不同，一个块要等 21 层全部释放才能回收。实测只回收了 **14/185 ≈ 7.6%** 的 C4A 块，单副本的容量目标基本落空。

方案 B：**在 prefill 结束、把 block id 交给 D 之前，按层把页在本请求自己的块之间重新排布**——cold 页集中到前段块，warm 页集中到后段块。之后 warm release 释放的页恰好落在同一批块上，现有释放路径不用改，就会整块回收约 40% 的私有 C4A 块。

因为置换发生在任何外部读者（D 的 NIXL 读、peer fetch、写回）看到这个请求之前，所以：
- 没有并发，不需要序号锁更新，不需要宽限期；
- D 侧零改动；
- TTFT 只多一次卡内显存拷贝（百微秒级）加调度器侧的一次表重排；
- TPOT 理论上不受影响。

本计划包括：设计（§3）、实现分解（§4）、精度/性能/容量验证（§5）、风险（§6）、里程碑（§7），以及完成方案 B 之后修复前缀缓存的计划（§8）。

---

## 1. 背景

### 1.1 原理

把多个对象打包进同一个物理容器，可以减少元数据、缩小块宽，但容器只能在其中所有对象都死亡时才能回收。如果各对象的死亡时间相互独立，"全部同时死亡"的容器比例会远低于单个对象的死亡比例。

这里有个可利用的特点：每个对象的死亡时间在它对外发布之前就已经知道了。所以可以在发布前按死亡时间重新分组，让同时死亡的对象落在同一个容器里。这样回收比例就从"交集"变回"单层比例"，而且因为还没有外部读者，不需要任何并发控制。

### 1.2 本仓库现状（实测）

| 项 | 数值 | 来源 |
|---|---|---|
| producer 默认 C4A 布局 | bundle（`UNIFIED_KV_PRODUCER_BUNDLE_ALLOC=1`，`UNIFIED_KV_PRODUCER_REGION_SPLIT=1`） | `vllm/v1/unified_kv/config.py:783-791` |
| 每层交给 D 的 warm 页 | 74/185（40%） | 复现脚本，trace_b1 |
| 21 层都交出的页（即可回收的块） | 14/185（7.6%） | 同上 |
| 换成按层分池布局后可回收比例 | 1554/3885（40%） | 同上，`--layout namespace` |
| 但按层分池布局的 P 总块数 | 93,933（region split 后是 264,763） | `REPORT_universal_block_session.md` §7 |

结论：不能靠关闭 bundle 来换取回收率，要在 bundle 布局之内解决。

---

## 2. 目标与非目标

**目标**
1. conserve pool 下，P 侧每个请求在 warm release 后，**私有 C4A 块**的回收比例从约 7.6% 提升到接近该层的 warm 比例（约 40%）。
2. TTFT、TPOT 与改动前一致（验收标准见 §5.4）。
3. 输出逐 token 一致（验收标准见 §5.3）。
4. 不破坏现有功能：前缀缓存命中路径、归档、CPU offload、多卡 TP、中止与抢占。

**非目标**
- 不修复"写回覆盖导致前缀缓存失效"（见 §8，这是后续工作）。
- 不改 D 侧任何逻辑。
- 不支持非 conserve 模式、非 bundle 布局（这些情况下功能自动关闭）。

---

## 3. 设计

### 3.1 核心思想

一个请求的私有 C4A 块，从 bundle 的角度看是一组位置 `[h, n)`：第 k 个位置是一个物理块，21 层各占其中一个槽位。`h` 是该请求 prefill 时前缀命中的页数（命中的块是共享块，不能动），`n` 是 prompt 的逻辑页数。

置换前，第 L 层的逻辑页 p 位于位置 p。置换后，第 L 层的逻辑页 p 位于位置 `σ_L(p)`。`σ_L` 是一组互不相交的对换，规则如下：

```
私有区间 = [h, n)
C_L       = 第 L 层在私有区间里的 cold 页数
头部      = [h, h + C_L)      尾部 = [h + C_L, n)
A_L = 头部中的 warm 页位置（升序）
B_L = 尾部中的 cold 页位置（升序）
|A_L| == |B_L|（按构造必然相等）
σ_L = 把 A_L[i] 与 B_L[i] 对换，i = 0..|A_L|-1；其余页不动
```

置换后，第 L 层的 cold 页全部位于 `[h, h + C_L)`，warm 页全部位于 `[h + C_L, n)`。所有层的 warm 页都落在位置 `≥ h + max_L C_L` 的块上，这些块会在 21 层都完成 release 后被整块回收。

选择对换而不是任意置换，有三个原因：
- 只有长度为 2 的循环，GPU 上可以原地两两交换，不需要额外的 scratch；
- 移动的页数最少；
- 规则简单，worker 和调度器都能独立、确定地算出完全相同的结果。

示意（6 个私有位置，第 L 层 warm = {1, 4}）：

```
置换前  位置: 0  1  2  3  4  5      C_L = 4，头部 = [0,4)，尾部 = [4,6)
        页  : c  W  c  c  W  c      A_L = [1]（头部中的 warm），B_L = [5]（尾部中的 cold）
置换后  页  : c  c  c  c  W  W      对换位置 1 ↔ 5
```

### 3.2 时序（不增加调度步数）

同一个调度步内，在请求的最后一个 prefill chunk 上：

```
Worker（每个 TP rank）                                       调度器
──────────────────────────────────                           ───────────────────────────────
forward（最后一个 chunk）
  └─ 索引器把 top-k 交给 warm 收集器（仍在 GPU 上，不做 D2H）
build_connector_worker_meta()
  ├─ 取出候选，D2H（原本就会做）
  ├─ finalize_warm_pages()   ← 共享纯函数（WP1）
  ├─ plan_c4a_permutation()  ← 共享纯函数（WP1）
  ├─ 在 compute stream 上发起置换拷贝（WP3）
  ├─ 记 event 并同步（保证在输出返回前完成）
  └─ 在 worker meta 里附上 plan 摘要（digest）
                                                              update_connector_output(meta)
                                                                └─ 收下候选 + 各 rank 的 digest
                                                              _connector_finished(request)
                                                                ├─ 用同一共享函数算出 plan
                                                                ├─ 与各 rank 的 digest 比对（不一致 → fail-closed）
                                                                ├─ kv_cache_manager.permute_unified_kv_pages(...)
                                                                │    （改各层块表 + 迁移哈希 key，WP2）
                                                                ├─ get_block_ids()  ← 拿到的已经是置换后的 id
                                                                └─ connector.request_finished(...)
                                                                     ├─ 构建 handoff（warm 页集合不变）
                                                                     └─ 记录 peer-fetch 行表（置换后的行）
输出返回 → API 响应 → proxy → D
D 拿到 block id 后才开始 NIXL 读       ← 此时 GPU 拷贝早已完成
```

已确认的事实：
- warm 候选只在最后一个 prefill chunk 产生：`warm_metadata.py` 约 446 行判断 `is_final_prefill_chunk`。
- producer 的 `_build_unified_kv_producer_handoff` 要求同一步内候选已经到达，缺失就抛错（`base_scheduler.py` 约 553-559 行）。所以调度器在 `_connector_finished` 里一定能拿到候选。
- `_connector_finished` 先调用 `get_block_ids`，再调用 `connector.request_finished`（`scheduler.py` 约 3193-3203 行），置换可以插在两者之间。

实现前需要确认：worker 在 `build_connector_worker_meta` 之后到输出返回之间，是否已经有隐式同步（如采样结果的 D2H）。如果没有，就用显式的 `event.synchronize()`，代价是几十微秒。

### 3.3 不变量

| 编号 | 不变量 | 保证方式 |
|---|---|---|
| I1 | 置换只在任何外部读者看到该请求之前发生 | 在 `request_finished` 生成 block id 之前完成；D 只能在收到 block id 后开始读 |
| I2 | worker 的物理置换与调度器的逻辑置换完全一致 | 同一个纯函数、同一份输入；用 digest 比对，不一致就 fail-closed |
| I3 | 不移动共享块 | 只在私有区间 `[h, n)` 内置换；`h` 由 admission 时的命中长度决定，两侧都能拿到 |
| I4 | 每个物理块仍然恰好被 21 层各占一个槽位 | 对换是在同一组位置之间进行的，bundle 的 `holders` 和 `index_by_block_id` 都不变 |
| I5 | 哈希 key 永远描述它所在块里的字节 | 调度器在置换时同步对换 key |
| I6 | 非 conserve、非 bundle、非 producer 时功能关闭 | 开关检查（WP0） |

---

## 4. 实现分解

工作量是粗估（人日），只用于排期参考。

### WP0：开关与 fail-closed（0.5 天）

- 新增环境变量 `UNIFIED_KV_PRODUCER_C4A_PERMUTE`，初始默认 0，验证通过后改为 1。
- 只有同时满足以下条件才启用，否则启动时报错，或打 warning 并自动关闭：`enabled`、`role == "producer"`、`conserve_pool`、`use_c4a_bundle_allocator(config)`。
- 文件：`vllm/v1/unified_kv/config.py`（字段、解析、`__post_init__` 校验、谓词 `use_producer_c4a_permutation(config)`）。

### WP1：共享纯函数（1.5 天）

新文件 `vllm/v1/unified_kv/c4a_permutation.py`：

1. `finalize_warm_pages(candidates, layer_policies, logical_page_count_by_layer, storage_page_size_by_layer, archive_enabled) -> dict[layer, list[int]]`
   - 把当前分散在 `build_unified_kv_request_handoff`（`handoff.py:82`）和 `_build_unified_kv_producer_handoff` 的归档尾页规则（`base_scheduler.py` 约 609-631 行）里的 warm 集合最终化逻辑抽出来。调度器构建 handoff 时也改为调用它，保证两侧逐字节一致。
2. `plan_c4a_permutation(warm_pages_by_layer, num_pages, first_private_page) -> C4APermutationPlan`
   - 实现 §3.1 的对换规则。
   - 输出：每层的对换对 `(pos_a, pos_b)` 列表，以及 `freed_from = h + max_L C_L`。
   - `digest()`：对输入和输出做稳定哈希（如 sha256 后取前 8 字节），用于 I2 校验。
3. 纯 Python 加 numpy 实现，不依赖 torch 设备，方便单测。

验收：单测覆盖确定性、对换合法性（不相交、只发生在私有区间、头部全 cold、尾部全 warm）、`h > 0`、各层 warm 数不等、最后一个 prompt 页是不完整页、空 warm 集合等情况。

### WP2：调度器侧逻辑置换（3 天）

1. **入口**：`Scheduler._connector_finished`（`vllm/v1/core/sched/scheduler.py` 约 3173 行），在 `get_block_ids` 之前调用：

   ```python
   plan = connector.plan_unified_kv_producer_layout(request)  # 新增，返回 None 表示不置换
   if plan is not None:
       self.kv_cache_manager.permute_unified_kv_pages(request.request_id, plan)
   ```

   - 连接器侧 `plan_unified_kv_producer_layout`：放在 `base_scheduler.py`，**读取但不弹出** `_unified_kv_warm_candidates`，并比对各 rank 的 digest。
   - `MultiConnector` 必须补上委托（`multi_connector.py`）。之前就发生过缺委托导致 P 失败的问题，见原分析文档 §2.5。
   - digest 缺失或不一致时：中止该请求（标记失败，不发 block id），记 error 计数，**绝不发布不一致的布局**。
2. **KV 管理器 API**：`KVCacheManager.permute_unified_kv_pages(request_id, plan)` → `KVCacheCoordinator.permute_unified_kv_pages` → 对每个 C4A group 的 `SingleTypeKVCacheManager`：
   - 按对换重排 `req_to_blocks[request_id]`：对换 `blocks[pos_a]` 与 `blocks[pos_b]`。
   - 校验置换前 21 个 C4A group 的块表在私有区间内完全相同（bundle 的位置不变量）；不同就抛错。
3. **哈希 key 迁移**：在 `BlockPool` 新增 `swap_group_keys(group_id, pairs: list[tuple[KVCacheBlock, KVCacheBlock]])`：
   - 对每对 `(a, b)`，把 a 上 group 为 `group_id` 的 key 与 b 上同 group 的 key 互换，同时维护 `cached_block_hash_to_block`、`block_hash`（主 key）、`cached_block_hashes_by_block`（附加 key），以及 `cached_block_count`。
   - 只有已经登记的满页才有 key，未满的最后一页没有 key。
   - 主 key 的处理：先收集受影响块上的全部 key，清空后重新插入，这样实现最不容易出错。
4. **bundle 分配器**：按 I4，`holders` 和 `index_by_block_id` 不变，**不需要修改**。在 `_check_occupancy` 附近加一条断言测试，确认置换后 release 和 free 都正常。
5. **性能要求**：44K token 的 prompt（688 页 × 21 层）在调度器侧总耗时 ≤ 1 ms。对换对数用 numpy 计算，key 迁移只处理真正移动的页（每层约 24%）。

### WP3：worker 侧 GPU 置换拷贝（3–4 天）

1. **触发点**：`base_worker.py` 的 `build_connector_worker_meta`（约 3016 行）。目前它在这里 `take_all()` 取候选，改为：先对每个产生了候选的请求计算 plan、发起拷贝，再构建 meta。
2. **输入**：
   - 该请求的 C4A bundle 块序列：worker 侧 input batch 里任意一个 C4A group 的块表行，置换前 21 层相同。
   - `h`：admission 时的命中页数。worker 从 `NewRequestData.num_computed_tokens` 得到，需要在请求状态里保存下来。
   - 候选：已经在内存里。
3. **拷贝内核**：对 packed KV 张量的 C4A 区，用 `[num_blocks, 21, slot_bytes]` 视图（slot = 9792 B，见 `REPORT_universal_block_session.md` §2.2）。
   - 首选：一个小的 CUDA/Triton 内核，输入 `(layer, block_a, block_b)` 三元组数组，原地交换两个槽位。只有对换，不需要 scratch。
   - 过渡实现：`torch` 高级索引，先 gather 到临时张量再 scatter 回去，代价是双倍流量和临时显存。可以先用它跑通正确性。
   - 放在 compute stream 上，自然排在本步 forward 的 KV 写入之后。
4. **完成保证**：拷贝之后记录 event，在返回输出之前同步（见 §3.2 末尾的待确认项）。
5. **digest**：放进 `UnifiedKVWarmPageWorkerMetadata`（`vllm/v1/unified_kv/warm_metadata.py`），按请求附上，合并多个 rank 时保留 per-rank 信息。
6. **调试校验模式**：`UNIFIED_KV_PERMUTE_VERIFY=1` 时，拷贝前后按 `(layer, logical page)` 计算每个槽位的校验和，断言"逻辑页 → 内容"不变。慢路径，只在测试中开启。
7. **数据量估算**：每层约 24% 的页参与对换（读写 2 次）。44K token 约 688 × 21 × 0.24 × 9792 B × 2 ≈ 68 MB 读写，按 HBM 带宽是数十微秒量级；11.8K token 约为其 1/4。目标：64K prompt ≤ 200 µs。

### WP4：命中安装按层化（2–3 天，必需）

这一项**不做就会崩**：置换后的请求退役，它的块带着 key 进入空闲队列；下一个请求命中这些块时，同一页的 21 层会落在不同的块上。`C4ABundleAllocator.install_hit_blocks`（`bundle_allocator.py` 约 135-197 行）要求兄弟层在同一 bundle 下标处是同一个块，否则抛 `BundleConsistencyError`。

改法：
- 命中区间 `[0, h)` 不再进入 bundle 的位置配对：各层把命中块挂进自己的 `req_to_blocks`，只对池做 `touch` 增加引用计数，bundle 里这些下标记为"外部"。
- 所有 C4A group 的命中长度相同（联合查询保证），所以 bundle 的游标统一从 `h` 开始，后续 `acquire` 保持原来的位置配对。
- `free_request` 与 `release` 只处理 bundle 自己发出的块；外部命中块由 manager 的 `free_blocks` 逐层释放（引用计数本来就是逐层计的）。
- 复核调用点：`single_type_kv_cache_manager.py` 约 291-299 行。

### WP5：归档校验按层化（1 天）

- `archive_scheduler.py` 约 664-676 行要求同一 bundle 下各层持有的块序列完全相同，置换后必然失败。
- 改为：逐层校验每个页的块非空、`block_id > 0`、属于本请求（引用计数检查维持原样）。
- 和 WP1 一起：归档开启时尾页强制为 warm 的规则只在 `finalize_warm_pages` 里实现一次。

### WP6：CPU offload 交互（1 天）

- `SimpleCPUOffloadScheduler` 的 eager 模式按调度器下发的 block id 累积待存块，存的时候再读块上的哈希（`simple_kv_offload/manager.py` 约 539-640 行）。最后一个 chunk 的块可能在置换之后才被存。
- 处理：在 `_connector_finished` 置换之前，对该请求的 C4A group 停止 eager 跟踪；或者置换时通知 offloader 同步更新它记录的 block id。优先前者，改动最小。
- 验证：开启 `MultiConnector[Nixl, SimpleCPUOffload]` 时，GPU 侧置换后，CPU 侧存下的 `(hash → 内容)` 正确（校验模式下比对）。

### WP7：观测（0.5 天）

- 计数器：每请求的私有页数、对换页数、`freed_from`、warm release 后实际回收的 C4A 块数、digest 不一致次数。
- 日志：开关打开时，启动打印一行配置；每 N 个请求打印一次汇总。
- 复现脚本：增加 `--permute` 场景，离线验证 WP1、WP2 逻辑。预期 `c4a_blocks_freed_by_release` 从 14 提升到约 74（trace_b1，`h = 0`）。

---

## 5. 验证

### 5.1 单元测试（CPU，进 CI）

| 文件 | 内容 |
|---|---|
| `tests/v1/unified_kv/test_c4a_permutation.py`（新） | WP1 纯函数：确定性、对换合法性、边界情况、digest 稳定 |
| `tests/v1/unified_kv/test_c4a_bundle_managers.py`（扩） | 置换后：块表、bundle 记账、release 后整块回收 `n - freed_from` 个块；中止和抢占路径正常 |
| `tests/v1/core/test_block_pool_namespaces.py`（扩）或新文件 | `swap_group_keys`：主 key 和附加 key、计数、兄弟 key 互不干扰 |
| `tests/v1/unified_kv/test_c4a_bundle_allocator.py`（扩） | WP4：命中块各层不同时安装成功，游标从 `h` 开始，释放正确 |
| `tests/v1/unified_kv/test_archive_scheduler.py`（扩） | WP5：置换后的请求能通过归档校验 |
| 复现脚本 `--permute` | 回收数与预期一致，前缀命中不回退（无写回场景仍为满命中） |

### 5.2 GPU 组件测试

- 置换内核：随机生成对换（含 `h > 0`、各层数量不等、最大 prompt），与 CPU 参考实现逐字节比对。
- 校验模式（`UNIFIED_KV_PERMUTE_VERIFY=1`）下跑一条完整的 P/D 请求，断言"逻辑页 → 内容"不变。
- 多卡：TP=4 时，各 rank 的 digest 一致，各 rank 拷贝后内容一致。

### 5.3 精度验证（端到端）

| 项 | 方法 | 验收 |
|---|---|---|
| 逐 token 一致（主判据） | 同一个模型和配置，开关 0 / 1 各跑一次，greedy 采样，固定种子；bs=1，prompt 取 12K / 32K / 44K 各若干条 | bs=1 **完全一致**。注意：`REPORT_universal_block_session.md` §4 说明 bs=1 是稳定配置，bs=4 存在已知抖动，不能作为证据 |
| bs=4 一致性 | 开关 0/0（A/A）与 0/1（A/B）各跑 3 次 | A/B 的不一致率不高于 A/A |
| 页内容交叉校验 | 开 `UNIFIED_KV_PAGE_HASH=1`（`peer_fetch_negotiation.py` 的 `_dump_page_hashes`），对比开关 0/1 下每个 `(layer, logical page)` 的内容哈希 | 完全相同（布局变了，逻辑内容不变） |
| 别名检查 | 开 `UNIFIED_KV_ASSERT_NO_ALIAS=1` 跑上面所有用例 | 无报错 |
| 任务精度 | `pd_dsv4_run/run_unified_kv_pd_longbench.sh` 开关 0/1 | 分数差在 A/A 噪声范围内 |
| D 读到的 warm 页 | D 侧在 warm 安装后，对 warm 页内容做哈希，与 P 侧逻辑页哈希比对（调试模式） | 完全一致 |

### 5.4 性能验证（TTFT、TPOT 不变）

**方法**
- 工具：`pd_dsv4_run/bench_pd_ttft_tpot.sh`（客户端 `bench_pd_ttft_tpot.py`）。
- 先做 A/A：开关 0 跑两轮，得到运行间噪声 `ε_p50`、`ε_p99`。
- 再做 A/B：开关 0 与 1 按 ABAB 交替，每组 3 轮。
- 负载点：固定在**容量墙以下**的并发，排除"容量变大 → 准入变化"带来的干扰；容量收益在 §5.5 单独测。
- 矩阵：输入 {12K, 32K, 44K} × 输出 {512, 1K} × 并发 {1, 4, 16, 32}。

**验收**

| 指标 | 标准 |
|---|---|
| TTFT p50 / p99 | `|Δ| ≤ max(2%, ε_p50)` / `|Δ| ≤ max(5%, ε_p99)` |
| TPOT p50 / p99 | 同上 |
| P 侧单步耗时 | 同上（从引擎日志或 profiler 取） |
| 置换 GPU 耗时 | 64K prompt ≤ 200 µs（CUDA event 或 nsys） |
| 调度器置换开销 | 44K prompt ≤ 1 ms（插桩计时） |
| worker 侧 plan 计算 | 44K prompt ≤ 0.5 ms |

**已知陷阱（来自既有报告）**
- 客户端 `aiohttp` 默认连接池上限 100，会伪装成容量墙（`REPORT_universal_block_session.md` §11 第 6 条），并发超过 100 前必须确认已修复。
- UCX 日志风暴轮必须作废重跑（`docs/getting_started/unified_kv_dsv4_env_setup.md`，判断方法 `rg -c UCX decode.log`）。
- 引擎日志里的 `GPU KV cache size` 不能当容量用。

**TPOT 不变的理由与重点检查项**：D 侧零改动；P 侧对 D 拉取和写回的服务路径不变（行表从发布起就是最终形态）。重点检查 P 的 peer-fetch 内核：cold 页现在集中在前段块，访问的块集合变小，理论上只会更好；如果出现变化，要能解释。

### 5.5 容量验证（收益）

- 单请求：P 侧 warm release 后，该请求持有的 C4A 块数从约 `0.92n` 降到约 `0.6n`（计数器加 `kv_cache_usage_perc`）。
- 容量墙：`pd_dsv4_run/sweep_ttft_tpot_capacity.sh`，开关 0/1 对比：P 侧出现抢占或准入阻塞时的最大并发、P 的 `kv_cache_usage_perc` 峰值、`num_preemptions_total`。
- 预期：D 解码期间 P 持有的显存下降；在 P 显存是瓶颈的前提下，容量墙相应右移。

---

## 6. 风险与缓解

| 风险 | 后果 | 缓解 |
|---|---|---|
| worker 与调度器的 plan 不一致 | P 发出的 block id 指向错误内容，输出静默出错 | 共享纯函数；同步比对 digest，不一致就中止请求；校验模式进 CI |
| 拷贝没完成 D 就开始读 | 读到半成品 | 输出返回前显式同步 event；端到端页哈希校验 |
| 误置换共享块 | 污染其他请求或缓存 | 只在私有区间置换；单测覆盖 `h > 0`；断言私有区间内的块引用计数恰好等于 21 |
| 命中安装没改（WP4） | 下一个命中请求抛 `BundleConsistencyError` | WP4 列为必需，与 WP2 同批合入 |
| 归档、offload 遗漏 | 归档一律被拒；offload 存错块 | WP5、WP6；对应用例 |
| `MultiConnector` 漏委托 | P 启动或运行失败 | 补委托，加启动自检 |
| 调度器开销超标 | TTFT 上升 | numpy 向量化；只处理移动的页；超标时把 key 迁移改为延迟执行 |
| 候选与 `request_finished` 不在同一步（极端情况） | 拿不到候选 | 现有代码缺候选会直接抛错，行为与改动前一致；加计数观察 |

---

## 7. 里程碑

| 阶段 | 内容 | 退出标准 |
|---|---|---|
| M1 | WP0 + WP1 + 复现脚本 `--permute` | 单测全绿；离线复现回收约 74/185 |
| M2 | WP2 + WP4 + WP5 + WP6（调度器侧完整，worker 侧用 torch 过渡实现） | §5.1 全绿；bs=1 逐 token 一致；页哈希一致 |
| M3 | WP3 正式内核 + WP7 | §5.2 全绿；置换 ≤ 200 µs |
| M4 | 全量验证 | §5.3、§5.4 全部达标；§5.5 收益数据入报告 |
| M5 | 默认开启 | `UNIFIED_KV_PRODUCER_C4A_PERMUTE` 默认改为 1，保留开关可回退 |

粗估：开发约 12–15 人日，验证约 5 人日。

---

## 8. 后续：前缀缓存修复计划

> **2026-10-18 更新**：本节已被 `pd_dsv4_run/PLAN_producer_prefix_cache_fix.md` 取代。PC1 和"D 结束时搬回 home"（代替 PC2）已经实现并端到端验证，剩余工作和进度以新文档为准。下面保留原始规划，供参考。

方案 B 只解决容量问题。前缀缓存失效的根因是解码期间的写回交换：D 驱逐页时把内容写进 P 的 cold 槽位，按块 id 作废哈希，联合查询被截断在约第 10 页（复现：命中 11776 → 512）。

修复的原则是**不违背单副本**：哈希要描述字节的真实位置；D 结束时把数据合并回 P，而不是让 P 长期保留整份副本。以下各阶段依次依赖。

### PC1：作废精确到 `(layer, block)`（3 天）

- 原理：一次写回只改了一层的一个槽位，作废范围也应该只到这一层。
- 改动：
  - ring 条目从只带 `destination_block`（`unified_kv_peer_fetch.cu` 约 2287-2307 行）扩展为同时带层序号。可以把层序号编进 32 位的高位（层数 < 64、块数 < 2^26 时可行），也可以改成 64 位条目。
  - `drain_swapped_block_rings` 和 `take_unified_kv_swapped_blocks` 返回 `(group_id, block_id)` 二元组。
  - 调度器新增 `KVCacheManager.evict_block_keys(pairs)`，只删除 `(hash, group)` 这一个 key；**去掉** `BlockPool.evict_blocks` 对所有 namespace 池的扇出（`block_pool.py` 约 841-862 行）。
  - 溢出时的兜底 `evict_all_cached_blocks` 保留，加告警。
- 方案 B 下这一步是**必需的**：置换后一个块里装的是不同层的不同页，按块整体作废会误伤无关的页。
- 验证：复现脚本中 `keys_lost_on_intact_slots` 从 1846 降为 0。

### PC2：哈希跟着字节走（3–4 天）

- 原理：写回把页 Y 的字节写进了原本存 X 的槽位，字节是确定的，所以把该槽位的 key 改成 Y 的 key，而不是删除。
- 改动：
  - ring 条目再带上被写入页的逻辑页号（victim page）和 `prefill_request_id`。
  - 调度器通过 `prefill_request_id` 找到请求，取 `block_hashes`，计算 Y 的 key 并登记到该槽位；X 的 key 删除。
  - P 侧在请求存活期间保留"prefill id → 请求"的映射（目前在 `_unified_kv_producer_handoffs` 里已有）。
- 效果：P 的 key 始终如实描述它手上的字节；P 侧缺失的只是"当前只在 D 上"的页（单副本的必然结果）。
- 验证：校验模式下，P 侧每个带 key 的槽位的内容哈希与 key 对应的逻辑页一致。

### PC3：D 结束时合并回 P（5–7 天）

- 原理：D 结束时，它持有的那部分副本马上就要释放。把 P 缺失的页先传回 P 再释放 D 的副本，全程只有一份副本，单副本约束始终成立。
- 改动：
  - 在 D 的终止通知之后、P 退役请求之前，P 计算每层缺失页：当前归 D 所有、且 P 上的幽灵副本已被回收的页。方案 B 下释放的尾部块带着 key 进入空闲队列，显存紧张时会很快被回收，所以需要合并。
  - 复用归档（archive）通道把这些页从 D 传回 P 新分配的块；新块按层映射，依赖 WP4。
  - 放宽归档的接受条件：只要求 prompt 边界，不再要求包含生成 token 的 SWA 窗口（原分析文档 §2.6 的拒绝原因 `no recoverable generated-token boundary`）。
  - 登记 key 后 P 再退役请求，块带着完整 key 进入空闲队列。
  - 策略开关：只对预期会复用的请求合并（例如带会话 id 或 `cache_salt` 的多轮请求），避免在显存紧张时用无用的缓存挤占空闲块。
- TTFT/TPOT：合并发生在 D 的响应完成之后，不在关键路径上；代价是 D 的块晚释放几毫秒、P 的退役推迟一次传输的时间。用 §5.4 的方法验证 TTFT/TPOT 不变。
- 验证：复现脚本 B′ 场景实测满命中 11776；端到端：同一 prompt 第二次发送，P 侧 GPU 前缀命中 ≥ 44032（原文档探针）；AgentX 烟测 P 侧命中率从 16.9% 向理论值 88.99% 靠拢。

### PC4：解码期间的并发命中（研究项，5 天以上）

- 现状：conserve + producer APC 下 `require_free_cache_hits` 为真，只能命中 `ref_cnt == 0` 的块（`kv_cache_coordinator.py:133-140`、`block_pool.py:303-309`）。复现中，D 解码期间同前缀的新请求命中为 0。
- 方向：把池级开关改为按块标记"可能被对端写回"。只有存活 conserve 请求的 cold 槽位（写回目标）不可共享，其他块可以共享。
- 前提：写回绝不能落到共享块上。对于位于共享块里的 cold 页，D 只做只读拉取（走现有的"拒绝换页、临时读取"路径），不做交换。
- 验证：并发同前缀请求的 P 侧命中从 0 提升到命中区长度；精度回归同 §5.3。

### PC5：CPU offload 命中为 0（排查项）

- 默认 bundle 布局下，offloader 能看到根池上 184/184 个 C4A 哈希，原分析文档 §2.5 的解释不成立，需要另查（例如 offloader 内部的 coordinator、`MultiConnector` 委托、存储时机）。
- 与 PC1–PC3 独立，可以并行排查。

---

## 9. 关键代码位置

| 位置 | 用途 |
|---|---|
| `vllm/v1/unified_kv/config.py:783-791` | producer bundle / region split 开关 |
| `vllm/v1/unified_kv/bundle_allocator.py` | bundle 分配、`install_hit_blocks`、`release` |
| `vllm/v1/core/kv_cache_coordinator.py:183-226` | bundle 与 namespace 池的选择、fail-closed 检查 |
| `vllm/v1/core/single_type_kv_cache_manager.py:486-573` | `_acquire_blocks`、`_release_blocks`、`release_logical_pages` |
| `vllm/v1/core/block_pool.py:284-313, 841-878` | `get_cached_block`（require_free）、`evict_blocks` 扇出 |
| `vllm/v1/core/sched/scheduler.py:3173-3203` | `_connector_finished`（置换插入点） |
| `vllm/v1/core/sched/scheduler.py:3339-3466` | 写回作废、warm release 应用 |
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py:519-644` | producer handoff 构建、归档尾页规则 |
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py:360-400` | `request_finished` 生成 block id、记录 peer-fetch 行表 |
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:3016-3081` | `build_connector_worker_meta`（worker 侧置换插入点） |
| `vllm/v1/unified_kv/warm_metadata.py:430-470` | warm 候选只在最后一个 prefill chunk 产生 |
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl/archive_scheduler.py:664-676` | 归档的同块校验 |
| `vllm/v1/simple_kv_offload/manager.py:539-640` | CPU offload eager 存储 |
| `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu:2196-2310` | 写回交换与 ring 上报 |
| `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu:4548-4600` | `prefill_install_request`（conserve 下按层行表） |
