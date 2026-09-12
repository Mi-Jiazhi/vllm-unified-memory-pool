# Plan: C4A 通用块布局——消除 unified-KV 的 decode 显存倒亏

- **日期**: 2026-09-04
- **状态**: 待实施
- **前置讨论**: 本文件由 2026-09-03/04 的容量测量与布局分析直接导出，所有关键数字均为实测

---

## 1. 动机（全部实测）

32k prompt / G=4096 / decode util=0.60 下同池对比（`pd_dsv4_run/sweep32k_u060_20260903_203719` 与 `alloc_trace_20260903_230336`、`layout_20260903_*`）:

| | baseline | unified(现状) |
|---|---|---|
| block stride | 1,039,680 B | 1,245,312 B（**+19.8%**，多出 `9792×21` 槽位区） |
| num_blocks | 8,293 | 6,493（−21.7%） |
| 每请求 id 消耗 | 129（root 一张表） | root 129 + 每 namespace w=206（当时 r=0.4） |
| 容量（32.8k 请求） | 64（推算）/ 实测墙 45@util0.64 | **实测墙 29~31** |
| 每请求 decode 显存 | 134 MB | **243 MB（1.8× 倒亏）** |

两个病根（代码证据）：

1. **槽位独占**：21 个 C4A 层各成单层 group + 独立 `BlockPoolNamespace`，编号空间互不通信 → 同一 block id 会被 22 个分配器同时发出 → 每层必须独占槽位（`kv_cache_utils.py:_bucket_layers_by_page_size` 的 partial_slot_count 注释明确此约束）。stride +21×9,792 B。
2. **id 爆炸**：每请求在每层 namespace 占 w=206 个 id（W=513 页 × 当时配置的 resident_page_ratio=0.4，页=64 token——由 bench 脚本 `UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16` 触发的 `csa_main_block_size = 16×4 = 64` 覆写，`config.py:320-332` → `attention.py:621`）。块预算按 namespace 独立给满 6,493，绑定项 = 6,493/w = 31。

另注意：**per-token 字节数两边相同（146 vs 153 B/token/层）**，不是存储格式变贵，纯布局结构问题。

## 2. 目标

decode 侧每请求显存 243 MB → **~75 MB**，容量 31 → **~104**（= baseline 60 的 1.73×）。不改任何 attention/fetch 的数值语义：bs=1/4 P/D 精确回归必须逐 token 一致（此处 bs 指 batch size；本文其余地方的 block_size 指页大小，见 §3.0）。

理论下限 = indexer 100% 常驻 27.9 MB + C4A 21 层 × w 页 × 9,792 B + swa 窗口 ~3 MB + state ~2 MB（r=0.4 时 ≈ 74 MB/请求），由实测页大小算出，本方案基本贴到下限（逐区域拆账见 §3.2 末表）。w 为运行期求值的选择规模（§3.0），不是常量。

## 3. 设计

### 3.0 术语与三条不变量（避免与压测语境混淆）

- 本文所有 **block_size（页大小）** 指"一页装多少 token"（64 或 256），与压测里的 batch size（bs=32/48/64）无关。C4A 页的 64 来自 bench 脚本 `UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16` 触发 `csa_main_block_size = 16×4 = 64`（`config.py:320-332` → `attention.py:621`）；indexer/swa/state 的页大小不受此开关影响。
- **块归属不变量**：一个 block 同一时刻只属于一个请求，请求结束才回收。现状、本方案、baseline 皆同。块大小是启动期定死的物理几何，与归属正交。容量 = 总显存 ÷（每请求块数 × 块大小）。
- **选择规模不写死**：C4A 每请求每层的常驻页数 w 一律由 `UnifiedKVConfig.resident_pages(logical_pages)`（`config.py`）在运行期求值——ratio 模式 w = ⌈逻辑页数 × resident_page_ratio⌉，budget 模式 w = min(warm_page_budget, 逻辑页数)。布局与分配器代码都不得出现 0.4 之类的字面量；w 变化时各区域定容公式（§3.2 末表）随之变化。**本文所有具体数字均以当时实测配置 r=0.4、32.8k prompt（W=513 页、w=206）为例。**

### 3.1 三种 block 布局对照（全部实测）

**① baseline**（block 宽 1,039,680 B，共 8,293 个；一个 id 空间，编号互斥 → 槽位跨 group 复用）：

```
┌─ 37,440 B × 22 槽 ────────────────────┬─ 8,640 B × 21 ─┬─ 1,728 B × 20 ─┐
│ 块归 group1 → 22 个 swa_cache(bs=64)   │                │                │
│ 块归 group2 → 21 个 swa_cache          │  仅 group0:    │  仅 group0:    │
│ 块归 group4 → 20 个 state(bs=8)        │  21 个 indexer │  20 个 indexer │
│ 块归 group0 → 21 个模块(bs=256)        │  .k_cache      │  .k_cache      │
│   ↑ 含 21 个 C4A 主 MLA，白蹭这 22 槽  │                │                │
└────────────────────────────────────────┴────────────────┴───────────────┘
每请求：129 块 × 1,039,680 = 134 MB
```

**② unified 现状**（block 宽 1,245,312 B，共 6,493 个；22 个 id 空间，编号可撞 → C4A 槽位必须独占）：

```
┌─ 37,440 B × 22 槽（同上）─┬─ 8,640×21 ─┬─ 1,728×20 ─┬─ 9,792 B × 21 槽（新增）─┐
│  同 baseline              │  group0    │  group0    │ 槽 k 固定归 layer_k     │
│  （group0 已不含 C4A，    │  indexer   │  indexer   │ 的 C4A 主 MLA           │
│   其块里这 22 槽变死重）   │            │            │ 21 个 namespace 各发各的 │
└───────────────────────────┴────────────┴────────────┴─── id 可撞 → 不可复用 ──┘
每请求：root 129 + 每 namespace w 个 id → 实测 243 MB
```

**③ 目标布局**（通用块 + 整块归属，即indexer/c4a/swa共享同样的空间；无跨 group 槽位预留）：

```
indexer 区: block = 216,000 B = 一个 256-token 页 × 41 模块
            块归请求独占，装满 indexer 内容

C4A 区:     block = 205,632 B = 21 槽 × 9,792 B
            块 k 装 21 层各自的第 k 个 warm 页；槽位 = 层号（静态）
            ┌── slot 0 ── layer2.attn 第 k 页 ─┐
            ├── slot 1 ── layer4.attn 第 k 页 ─┤
            ├─ ...                              ┤
            └── slot 20 ─ layer42.attn 第 k 页 ─┘

swa 区(P4): block = 224,640 B = 6 槽 × 37,440 B（43 模块按 6 个/组打包）
```

### 3.2 通用块 + 整块归属（替代 packed stride）

**块大小的数字巧合（实测页大小推出，是本方案成立的关键）**：

| | 计算 | 字节 |
|---|---|---|
| C4A 一个 64-token 页 × 全部 21 层打包 | 21 × 9,792 | **205,632 B** |
| indexer 一个 256-token 页 × 41 模块 | 21×8,640 + 20×1,728 | **216,000 B** |

两者差 4.8%。因此 block_size=64 时 **21 层一页直接装进一个通用块**（内部填充 4.8%），无需子组拆分。若 block_size=256，C4A 一页打包 = 21 × 37,440 = 786,240 B，塞不进 216,000 B 的块，才需要 7/7/7 子组（子组块 262,080 B）——见 §7.4 备选。

- C4A 区独立张量，块大小 = 205,632 B；indexer 区（P4 后）块大小 = 216,000 B。两个区各自独立定容，块大小不必相同。
- 块被谁分配就装满谁的内容，**没有跨 group 的槽位预留**，stride 税归零。

**每请求块数账（32,832-token prompt，本方案终态）**：

| 区域 | 页大小 | 每请求页数 | 块数 | 字节 |
|---|---|---|---|---|
| indexer 区（41 模块，100% 常驻） | 256 token | 129 | 129 | 27.9 MB |
| C4A 区（21 层，w 页常驻/层） | 64 token | w（= `resident_pages(513)`，r=0.4 时 206） | w（块 k 装 21 层各自的第 k 页） | w × 205,632 B（w=206 时 42.4 MB） |
| swa 区（43 模块，窗口 128 tok） | 64 token | ~2/模块 | ~15 | ~3 MB |
| state 区 | — | 固定 | ~9 | ~2 MB |
| **合计** | | | **~360** | **~75 MB** |

保持 block_size=64（不恢复 256）：C4A 页 9,792 B 保留 4× 细的抓取粒度（fetch 放大更小），且 21 层正好一包装下。


### 3.3 打包纪律（每请求）

每层 warm set 仍**按层独立选择**（score_topk 不变）。第 k 个常驻页实例的配对规则：

```
子组 = 全部 21 层；块 k（k = 0..205）装：每层的第 k 个 warm 页
层 L 的槽位 = L（静态，0..20），块内偏移 = L × 9,792
```

约束：一个块里同一层只有一页（槽位唯一性的充要条件）。各层 warm 页数相等（都等于运行期求值的 w = `resident_pages(logical_pages)`，与具体取值无关）时配对完美无碎片；w 本身可随请求长度和配置变化，块数 = w，不涉及任何写死的页数。

### 3.4 寻址（对 kernel 透明）

```
层 L 的第 p 页:  block = table_L[p]        # 每层一张表，只存 block id
                 地址  = block × 205,632 + L × 9,792
```

- block table 表项仍是单个 block id（与现状一致）；层→槽位偏移静态，不占元数据。
- kernel 侧只认每层 tensor view 的 (base, stride)：view_L = base + L×9,792，stride = 205,632。**证据**：split 路径走 FlashMLA sparse decode 时不传 block table，只传 view + 扁平下标（`flashmla.py:1226-1241` local head / `1407-1409` remote tail）；block id→扁平槽位在 device 侧 triton 算，`BLOCK_SIZE` 是运行时参数（`split_triton_kernels.py:196`）。硬 ABI 仅 fp8 584B/token、head_dim_v=512、页内连续（`flash_mla_interface.py:78-89`）——新布局全部满足。

### 3.5 分配器

C4A 区一个分配器，空闲表为块 id 队列。安装时按 3.3 的配对规则逐块领取；**每层的空闲槽位列表**（块内该层未占用的槽）支持换页原地覆写。块引用计数 = 已填充槽数，归零回空闲表。

### 3.6 安装与 fetch 落点（consumer-local，producer 不动）

- staging→持久的拷贝 `copy_staging_slots_to_persistent`（`staging_provider.py:729-774`）吃的是每层 view + target_block_ids，view 换新几何即可，**函数本身不改**（584B 校验 :749 仍成立）。
- producer 侧协议按"逻辑页 → producer 自己的块行 + 层偏移"寻址（`peer_fetch.py:1340-1375`），几何全在 producer 侧。**本方案只改 decode 布局，producer 协议一行不动。**
- fetch 目标地址在 kernel 内由 `staging_slot_base + page_index` 参数化算出（`unified_kv_peer_fetch.cu:2488-2491`），对最终摆放零假设。

### 3.7 生命周期与换页

- 现状的 per-layer drain/evict 屏障（`replacement.py:456,684`、`writeback_worker.py:10-14`）改为**块级引用计数**：块内 21 个槽全空才回收。换页=同层同槽覆写，不触发块回收。
- residency store 字段不变：`(namespace_id, request_id, page) → block_id`（`residency.py:29-52`），namespace_id 语义改为"C4A 区"，slot 不入 store（由层号静态得出）。

### 3.8 抢占（独立于布局的存量崩溃，本方案顺带收敛）

2026-09-03 实测：unified 请求被抢占 → 重新入队时 `num_computed_pages=0` 撞上残留的 static warm 契约（513≠0）→ EngineCore fatal（`single_type_kv_cache_manager.py:1190`）。且 warm 页在 producer 交接后已释放（`_apply_unified_kv_warm_releases`），不可重建。

本方案分两步：
- **P3 先做"打满即抛异常"守卫（止血）**：unified-KV 请求**不可被抢占**——抢占候选选择直接跳过它们（`scheduler.py:669-699` 的抢占选择循环）；若跳过它们之后仍分配不出块（即显存已满、唯一出路就是抢 unified 请求），**当场抛出专用异常** `UnifiedKVPreemptionRequired`（消息带 request_id、所需块数、池水位），让失败暴露在调度点，而不是走到 `_select_warm_pages` 的 513≠0 守卫才 fatal。**不做任何准入预留**（不按 w + 最大生成长度预留容量）。
- **可恢复抢占显式挂为后续工作**：warm 页在 producer 交接后已释放（单副本、无源重建），抢占恢复需要重新设计交接契约，另开计划。本守卫只是把"静默腐化 → 崩溃"换成"明确报错"，并为后续工作留下统一的抛出点。

## 4. 阶段划分

| 阶段 | 内容 | 退出标准 | 预期容量 |
|---|---|---|---|
| **P0 离线验证** | ① 各层 warm 页数分布实测（score_topk 在各请求长度/配置下是否严格等于 `resident_pages()` 的返回值——不齐则 3.3 的配对出现空洞）；② view 构造原型 + 数值对拍 | ① 各层页数差 <5% 或配对算法覆盖不等长；② 逐位一致 | — |
| **P1 C4A 区 + 分配器** | 新张量与分配器（3.2/3.3/3.5），view 构造，旧 namespace 路径留 env 开关（`UNIFIED_KV_C4A_BUNDLE_LAYOUT=0` 回退） | 单测全绿 + bs=1/4 精确回归 | — |
| **P2 安装/fetch 接线** | 3.6；清理 `staging_registry.py:504-511` 的过时"共享表逐字节校验"（9-02 per-group 表修复 372b17212 后已失实） | e2e capacity 重测 | **~46**（主区未动，134+42 MB） |
| **P3 生命周期 + 抢占守卫** | 3.7/3.8 | 原崩溃配置（32k/bs=32/util 0.60）复跑：显存打满时抛出 `UnifiedKVPreemptionRequired` 明确异常，**无** 513≠0 EngineDead；`UNIFIED_KV_PREEMPT_TRACE=1` 确认无 warm_mismatch | ~46 |
| **P4 swa 解耦（达标关键）** | swa 22 模块按 6 模块子组打包进通用块（224,640 B），窗口 2 页/请求；主区 stride 缩到 indexer-only 216,000 B | e2e capacity 重测 | **~104**（27.9+42+3.4 MB） |

**为什么 P4 才达标**：C4A 走后主区每块白背 swa 槽位区 A（823,680 B，stride 的 79%）。baseline 里它被 C4A 100% 常驻填满所以不算浪费；P2 之后它变死重，必须把 swa 也解耦才能拿到最后一段收益。

## 5. 单元测试

全部放 `tests/v1/unified_kv/`，沿用现有对拍风格（新路径 vs 旧路径逐位一致）：

| 文件 | 覆盖点 |
|---|---|
| `test_c4a_bundle_allocator.py` | 配对规则（每层第 k 页 → 块 k）；id 唯一性；各层页数不等时的空洞处理；引用计数归零回收 |
| `test_c4a_bundle_views.py` | 每层 view 的 (base, stride) 与直接索引逐位一致；`slot = block×BLOCK_SIZE + off`（triton 路径）在新几何下等价 |
| `test_c4a_bundle_install.py` | 同一 warm set 经新旧安装路径落盘内容逐位一致（`index_copy_` 目标集合等价） |
| `test_c4a_bundle_eviction.py` | 换页同槽覆写；块在 21 槽全空前不回收；请求结束整块集合释放 |
| `test_preemption_guard.py` | 构造 KV 打满场景：① unified 请求从不在抢占候选里；② 不打满时正常调度；③ 打满且只能抢 unified 请求时抛 `UnifiedKVPreemptionRequired`，消息含 request_id/所需块数/水位；④ 非 unified 请求的抢占路径不受影响 |
| `test_single_request_memory.py` | 分配器记账对拍：单请求实际占用（块数 × 块大小，逐区域）= §3.2 末表定容公式 ±2%，w 取多组值（r=0.2/0.4/budget 模式）各验一遍 |
| 现有套件 | `tests/v1/unified_kv/` 全套 500 项必须全绿（含 stacked family、residency、lease 等存量用例） |

## 6. e2e 测试

| 测试 | 命令/配置 | 通过标准 |
|---|---|---|
| 精确回归 | `run_unified_kv_longbench_v2_regression.sh --mode pd`，bs=1/4 | 逐 token 一致（精度门） |
| 容量墙重测（P2） | `sweep_ttft_tpot_capacity.sh`：32k/G=4096/util=0.60/bs 16..56 | 墙从 29~31 移到 **~46**；`kv_cache_usage_perc` 到 100% 时才出现抢占 |
| 容量墙重测（P4） | 同上 | 墙移到 **~100**；且同 bs 下 TPOT 不退化（fetch 量未变） |
| 抢占复现配置 | 原崩溃配置：32k/G=8192/bs=32/util=0.60 + `UNIFIED_KV_PREEMPT_TRACE=1` | 无 warm_mismatch；显存打满时抛 `UnifiedKVPreemptionRequired`（消息含 request_id/水位），而非 513≠0 的 EngineDead |
| **单请求显存对照（P4 达标门）** | 同 util/同 max_model_len 分别起 baseline 与 unified 的 decode，各跑一条 32k 请求（固定 max_tokens），steady-state 读 `vllm:kv_cache_usage_perc` ×（num_blocks × stride）得已分配字节 | **unified ≤ baseline × 1.05**；现状为 1.8×（此测试在当前代码上应失败），P2 中间态约 1.3×，P4 后达标 |
| 长上下文回归 | 64k/G=16384 配置（`sweep64k_final` 同款） | TTFT/TPOT 与现状同水平或更好 |
| 性能对照 | `bench_pd_ttft_tpot.sh` bs=16/32/48 A/B vs 现状 | TPOT 不差于现状（本方案不改热路径计算，只改摆放；打包/换页的 host 开销需 < 现状的 namespace 管理开销） |

## 7. 风险与开放问题

1. **warm 页数层间不齐**（score_topk 若按分数截断而非固定页数）→ 3.3 的"第 k 页配对"出现空洞。P0 先测；若不齐，配对算法改为"层内空闲槽位列表 + 块按需填满"，接受少量碎片。
2. **区 A 死重在 P2~P3 期间存在**（中间态容量只有 ~46，仍优于现状 31 但不如 P4）。若 P4 工程量大，可考虑先落"映射回 group 0"（134 MB/58 并发）作为过渡——但它是另一套机制，会与 P1/P2 的工作部分重复，默认不采用。
3. **producer 侧不需要动**的结论建立在"只改 decode 布局"上；若后续想把 producer 的 C4A 存储也按运行期的选择规模 w 收缩（producer 侧省显存是统一池的另一半壁），`PeerFetchPackedLayout.layer_offsets` 需要重排，另开计划。
4. **`csa_storage_page_size=16` 的去留**：本方案保持 block_size=64（页 9,792 B），此时 21 层一页 = 205,632 B ≈ 一页 indexer（216,000 B，差 4.8%），天然免子组（§3.2 的数字巧合）。若后续证明 fetch 放大不敏感，block_size=256 + 7/7/7 子组是等价备选（C4A 一页打包 786,240 B > 通用块，子组块 262,080 B；C4A 区 = 21 层 × w' × 37,440 B，w' 为 256-token 页下的选择规模），两者由同一套打包代码参数化支持（子组大小 = 块大小 ÷ 页大小向下取整，w/w' 由 `resident_pages()` 给出）。

**容量目标的口径**：§4 与 §6 里的 ~46 / ~104 均以 r=0.4、32.8k prompt 为例；w 变化时目标值按"总显存 ÷ 每请求字节"重算，不要把它们当成固定阈值写进测试断言，测试应断言"墙位置 = 定容公式预测值 ±10%"。
5. **fused split single-graph** 在启动期按地址捕获 view（`flashmla.py` 的 `_maybe_capture_fused_split`），view 必须在捕获前建成且地址稳定——P1 的 view 构造必须在 engine 初始化早期完成，不能延迟到首个请求。
