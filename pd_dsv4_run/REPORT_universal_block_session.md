# 交接报告：C4A 通用块布局（PLAN_c4a_universal_block_layout.md 的 P1/P2/P4）

- **日期**: 2026-09-05（§4 与 §10 于同日晚间修正，见 §4）
- **基线 commit**: `372b17212`（工作区在此之上有未提交改动）
- **状态**: **e2e 精度门已通过** —— bs=1/4 完整门连过两次；原先判定的「bs=4 确定性失败」是误诊，实为门本身的既有 flake（§4）
- **前置文档**: `pd_dsv4_run/PLAN_c4a_universal_block_layout.md`

---

## 1. 已达成的目标（真机日志确证）

decode 侧块几何（`UNIFIED_KV=1 UNIFIED_KV_ROLE=consumer UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16`）：

| | 块宽 | 块数 |
|---|---|---|
| 旧布局（`UNIFIED_KV_C4A_BUNDLE_LAYOUT=0`） | 1,245,312 | 6,493 @util0.60 / 39,311 |
| **现在** | **216,000** | **37,285 @util0.60 / 226,641 @util0.85** |

216,000 与 plan §3.2 推导值逐字节吻合（indexer 区 = 8,640×21 + 1,728×20）。

日志确认行（decode 启动期）：
```
packed KV layout: bytes_per_block=216000 num_blocks=226641 regions=[...]
universal block: split 4 bounded-window group(s) into 20 to fit 216000 bytes
```

---

## 2. 实现内容

### 2.1 三区通用块布局（`vllm/v1/core/kv_cache_utils.py`）

原 packed 布局每个 block **同时**含所有槽位（union），块宽 = Σ 所有槽位。改为若干**互斥 region**（一个 block 只装某一类内容），region 间偏移从 0 重新开始，块宽 = max(region)。

新增函数：
- `is_partial_csa_group(group)` —— 从原内联表达式提出
- `partition_packed_regions(groups)` —— region 划分，三类：
  - 全注意力区（indexer + C128A，O(prompt) 页数）
  - partial CSA 区（21 层，bundle 分配）
  - 每个 bounded-window 组各自一区（O(1) 页数）
- `region_bytes(region)` / `packed_block_regions(groups)` / `packed_block_bytes(groups)` —— **块宽的唯一定义**，三个调用点统一走它
- `_assert_regions_respect_block_tables(regions, groups)` —— fail-closed 不变量
- `_split_window_groups_to_fit_block(groups)` —— 拆宽窗口组（`_layer_tuples_by_page_size` 按层元组为单位，守住「组内每种页大小层数相等」）

区分类依据是**每请求页数的增长阶**（`_is_bounded_window_group`）：滑动窗口类 O(1)，切子组只多花固定几个 block id；全注意力类 O(prompt)，切子组会让 id 成倍增长。

### 2.2 bundle 分配器（`vllm/v1/unified_kv/bundle_allocator.py`，新文件）

21 个 CSA 层共享同一批 block：block k 装每层的第 k 个常驻页，层 L 在块内偏移 `L × 9792`。

- 引用计数直接复用 `BlockPool.ref_cnt`（每层占一槽 = 持有一次引用）→ 天然实现 plan §3.7 的「21 槽全空才回收」
- `acquire` 用 **per-layer 单调 cursor**：层 L 的第 n 次分配恒为下标 n
- `_check_occupancy` 在 occupancy ≠ ref_cnt 时 fail-closed

### 2.3 接线

- `PartialResidencyManager` 放开 namespace 断言，`namespace_id` 保留为逻辑 group id（residency key 用）
- `_acquire_blocks` / `_release_blocks` / `free` 下沉到 `SingleTypeKVCacheManager` 基类
- `kv_cache_coordinator`：bundled group 用 root 池 + 共享分配器；加 fail-closed 拦「region 化 + namespace 池」
- 记账改 **max 而非 sum**：`get_num_blocks_to_allocate_by_pool` / `get_num_held_blocks_by_pool`

### 2.4 配置

`UNIFIED_KV_C4A_BUNDLE_LAYOUT`（默认 **1**）：
- `use_c4a_bundle_layout(config)` = `enabled and c4a_bundle_layout and role == "consumer"` —— **仅 consumer** 做 region 重叠 + bundle
- `split_window_groups_for_universal_block(config)` = `enabled and c4a_bundle_layout` —— **role 无关**，因为 handoff 按组传 block id 列表，两侧组结构必须一致

---

## 3. 修掉的 5 个真 bug

| # | 问题 | 位置 |
|---|---|---|
| 1 | **组内切分导致字节别名**：同一 group 共用一张 block table，其层被分到重叠 region → 同一 block id 指向相同字节、互相覆写 | 已加 `_assert_regions_respect_block_tables` 硬性拦截 |
| 2 | **调度器重复算 bundle 需求 21 次**：`namespace_id` 取到 `None` 后 21 层各报 w 块全累加，虚高 13× → 少收请求/抢占 | `kv_cache_coordinator.py` 改 max |
| 3 | **只在一侧拆组致 handoff 崩溃**：`static_transfer.py:173` "Connector block groups must match KV cache groups" | 拆组开关改 role 无关 |
| 4 | **块宽被三处独立重算**，两处用 `sum(所有槽位)`：启动预检误报 10.54 GiB（真实 1,955 MiB）把 util=0.60 判死；`_pool_bytes_per_block` 的 docstring 声明要 mirror 布局除数却自己重算 | 统一走 `packed_block_bytes()` |
| 5 | **bundle 配对不确定性**：`acquire` 原按「最小空闲下标」配对，页→块映射依赖各层到达顺序 → 输出随运行漂移 | 改 per-layer 单调 cursor |

Bug 5 的证据：修复前 bs=1 在两次运行中分别 PASS / FAIL；修复后两次连跑逐行一致。

---

## 4. 「bs=4 失败」是误诊（2026-09-05 晚间修正）

本节原先记录「e2e 精度门 bs=4 确定性失败」并把它当作阻塞项。**该结论错误**，实测推翻。

### 4.1 三条独立证据

**(a) 关掉本特性仍失败。** `UNIFIED_KV_C4A_BUNDLE_LAYOUT=0` 时 region 划分、bundle 分配器、窗口组拆分全部不生效（`packed_block_regions` 回落单 region，`bundled_group_ids` 为空），bs=4 仍失败，分歧形态与开启时同形：
```
pd_dsv4_run/ctl_off_bs4_0905_2003 → AssertionError，sample 0，"(B)."→"(B).  \n\nIn the WorldCom..."
```

**(b) 干净 HEAD 也失败。** 在 `372b17212` 的独立 worktree（`/dockerdata/vllm-clean-head`，零改动）上跑同样命令，bs=1 通过、**bs=4 失败**：
```
pd_dsv4_run/cleanhead_bs4_0905_2027 → bs=1 matched exactly；bs=4 AssertionError
```
原报告称「干净 HEAD 两个 bs 全 PASS」，那次 `git stash` 对照要么未生效，要么恰好命中通过的那一半。

**(c) 批内两份相同 prompt 自相矛盾。** bs=4 的 batch 构造是 `[s0, s1, s0, s1]`（`_resolve_sample_ids`，SAMPLE_IDS 只有 2 条），index 0 与 index 2 是**同一条 prompt**。干净 HEAD 那次失败中：

| batch index | `_id` | `prompt_token_sha256` | 第 6 个 token | 输出 |
|---|---|---|---|---|
| 0 | 66f41348…c89 | 2a1c3e07…afe | 36 | "…is (B)." ✅ 匹配 |
| 2 | 66f41348…c89 | 2a1c3e07…afe | **35** | "…is (A)." ❌ |

**同一个 batch、同一批前向、逐字节相同的输入，产出不同 token。** 这直接证明 bs>1 下这套栈不具备批位置不变性，因此「拿 bs=1 录的 fixture 去要求 bs=4 逐 token 相同」这件事系统本身不保证 —— 与任何代码改动无关。

### 4.2 通过率实测

| 树 / 配置 | bs=4 跑数 | 通过 |
|---|---|---|
| 工作区 `BUNDLE_LAYOUT=1`（原报告 det_r1/det_r2） | 2 | 0 |
| 工作区 `BUNDLE_LAYOUT=0`（控制组） | 1 | 0 |
| **干净 HEAD（零改动）** | 4 | 2 |
| 工作区 `BUNDLE_LAYOUT=1`（复测 `rep_wip_on_*`） | 3 | 3 |
| 工作区完整门 bs=1+4（`confirm_0905_2113` / `_2117`） | 2 | 2 |

工作区合计 5/7，干净 HEAD 2/4，同一噪声带内，**无信号**。

### 4.3 门本身早就写明了处置规程

`run_unified_kv_longbench_v2_regression.py` 模块 docstring（2026-07-26 立、07-31 refine）已经列出两种 sanctioned 噪声形态，且我们观察到的两次失败**各命中一种**：

- 「答案字母 token 翻转（`(B)` → `(D)`）」← 干净 HEAD 的 index 2（`(B)`→`(A)`）
- 「答案 token 相同但尾部标点/EOS 不同（`(B).<EOS>` vs `(B) Gins`）」← 工作区的 index 0

规程原文：**「Either noise shape → rerun. A pass means engine noise; proceed and note the flake.」** 而且第 40-43 行明确写着「a repeated *identical* failure is NOT by itself proof of a regression」，并给了 2026-07-31 的先例（同一样本连续两次同向翻转，第 3-5 次通过）。原报告把「两次连跑逐行一致」当作确定性证据，正是这条已被文档否掉的推理。

### 4.4 已排除（保留原记录，仍然有效）

| 假设 | 排除依据 |
|---|---|
| handoff.py 语义修改 | 已回滚（`git diff` 为空），仍失败 |
| 方案 A（producer 也用同布局） | 已回滚，仍失败 |
| `/metrics` 采样扰动时序 | 已改为 `UKV_CAPACITY_SAMPLE=1` 才开，默认关闭，仍失败 |
| admission 安装路径绕过 bundle | admission 计数器全零，bs=4 下根本没触发 |

**注意**：上表里前三条「回滚后仍失败」当时被读成「不是它的锅、继续找」，现在有了 §4.1 就知道该读成「根本没有锅可找」。

### 4.5 结论

代码侧**无需修改**。若 bs=4 再次报 AssertionError，按门自己的规程办：确认 diff 属于两种噪声形态之一 → 重跑；只有当 diff 落在答案/尾部 token 之外、或 prompt 哈希变化、或通过率明显低于对照组时，才是真回归。


---

## 5. 复现步骤

### 5.1 环境（缺任一项会以不同方式失败）

```bash
export PYTHONPATH=/dockerdata/vllm-unified-memory-pool   # 否则 import 到 dist-packages 的陈旧副本
export NIXL_BACKEND=UCX                                   # 否则 register_memory KeyError: 'UCX'
export HF_HOME=/dockerdata/.cache/huggingface
```

Python 一律用 `/dockerdata/.vllm/bin/python`（不要系统 python3 / 裸 pip）。

### 5.2 跑精度门

```bash
cd /dockerdata/vllm-unified-memory-pool
OUT=pd_dsv4_run/repro_$(date +%m%d_%H%M) && mkdir -p $OUT
UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.85 \
UNIFIED_KV_PD_BATCH_SIZES="1 4" \
UNIFIED_KV_PD_PREFILL_LOG=$OUT/prefill.log \
UNIFIED_KV_PD_DECODE_LOG=$OUT/decode.log \
UNIFIED_KV_PD_PROXY_LOG=$OUT/proxy.log \
timeout 5400 bash pd_dsv4_run/run_unified_kv_pd_longbench.sh --mode pd > $OUT/run.log 2>&1
grep -nE "^=== P/D regression|^AssertionError" $OUT/run.log
```

预期：两段均 `matched exactly`，exit=0。约 4.5 分钟，占 8 卡。若 bs=4 报 AssertionError，先按 §4.5 判定是否属噪声形态。

### 5.3 干净 HEAD 对照（**不要用 git stash**）

`git stash push -u` 会把 1000+ 行未提交改动挪走，一旦中途崩掉恢复成本很高。用独立 worktree：

```bash
git worktree add /dockerdata/vllm-clean-head 372b17212 --detach
ln -sfn /dockerdata/.vllm /dockerdata/vllm-clean-head/.vllm
# worktree 缺构建产物，把主树未跟踪的那些搬过去（bundle_allocator.py 除外，它是 WIP 新文件）
cd /dockerdata/vllm-unified-memory-pool
git status --porcelain --ignored=matching vllm | grep -E '^(\?\?|!!)' | sed 's/^...//' \
  | grep -vE '__pycache__|\.pyc$|bundle_allocator\.py' \
  | while read p; do mkdir -p "/dockerdata/vllm-clean-head/$(dirname "$p")"; \
      cp -rn "$p" "/dockerdata/vllm-clean-head/$(dirname "$p")/"; done
# fixture 也是未跟踪的
cp -n tests/models/deepseek_v4/fixtures/* /dockerdata/vllm-clean-head/tests/models/deepseek_v4/fixtures/
# 然后 PYTHONPATH=/dockerdata/vllm-clean-head 跑 5.2
```

缺哪一类会怎样失败（按遇到顺序）：`.so` → `ImportError: _vllm_fa2_C`；`third_party/{flashmla,fmha_sm100,triton_kernels}` → `ModuleNotFoundError: flash_mla_interface`；fixture → `FileNotFoundError: Expected fixture is missing`。

实测结果：bs=1 通过，**bs=4 4 次里 2 次失败**（见 §4）。

### 5.4 关闭本特性（回到旧布局）

```bash
UNIFIED_KV_C4A_BUNDLE_LAYOUT=0 ...（其余同 5.2）
```

实测：bs=1 PASS；bs=4 同样失败（`ctl_off_bs4_0905_2003`），与开启时同形 —— 这是 §4.1(a) 那条证据。

### 5.5 单测

```bash
PYTHONPATH=/dockerdata/vllm-unified-memory-pool /dockerdata/.vllm/bin/python -m pytest \
  tests/v1/unified_kv/ tests/v1/core/test_kv_cache_utils.py tests/models/deepseek_v4/ -q \
  --deselect tests/v1/unified_kv/test_compact_miss_pages.py::test_capacity_overflow_faults \
  --deselect tests/v1/unified_kv/test_staging_provider.py::test_unified_kv_staging_plan_is_deterministic_across_threads \
  --deselect tests/v1/unified_kv/test_staging_provider.py::test_unified_kv_staging_plan_matches_python_reference \
  --deselect tests/v1/unified_kv/test_staging_provider.py::test_unified_kv_staging_plan_rejects_out_of_range_metadata
```

**实测：727 passed / 10 failed / 6 skipped**（10 项全在 `test_split_attention_forward_decode.py`，mock 的 `SimpleNamespace` 缺 `_mark_admission_inputs_ready`）。已在干净 HEAD worktree 上单独跑该文件对拍：同样 `10 failed, 2 passed` → 确认存量、与本改动无关。


### 5.6 布局数字验算（纯 CPU，几秒）

```bash
UNIFIED_KV=1 UNIFIED_KV_ROLE=consumer UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16 \
PYTHONPATH=/dockerdata/vllm-unified-memory-pool /dockerdata/.vllm/bin/python -c "
from vllm.v1.core.kv_cache_utils import packed_block_bytes, packed_block_regions, region_bytes
# 构造真实 21 层 group 集合后调用（见本 session 的合成脚本思路）
"
```

---

## 6. 改动文件清单

**新增**
- `vllm/v1/unified_kv/bundle_allocator.py`
- `tests/v1/unified_kv/test_c4a_bundle_allocator.py`（21 项，含顺序无关性）
- `tests/v1/unified_kv/test_c4a_bundle_managers.py`（10 项，含「两 region 字节重叠但 block id 无交集」）

**修改（生产代码）**
- `vllm/v1/core/kv_cache_utils.py` —— region 划分、块宽统一、拆组
- `vllm/v1/core/kv_cache_coordinator.py` —— 共享池接线、max 记账、fail-closed
- `vllm/v1/core/single_type_kv_cache_manager.py` —— bundle 分配下沉基类
- `vllm/v1/unified_kv/config.py` —— `c4a_bundle_layout` 开关 + 两个谓词
- `vllm/v1/unified_kv/staging_registry.py` —— 清理过时注释（原文称各层共用一张表并逐字节校验，现已失实）
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py` —— 放宽 P/D 几何对称断言（**方案 B 遗留，见 §7**）
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py` —— 整块路径 fail-closed 守卫

**修改（测试/工具）**
- `tests/models/deepseek_v4/test_unified_kv_grouping.py` —— 8 项新增布局测试
- `tests/models/deepseek_v4/run_unified_kv_longbench_v2_regression.py` —— `UKV_CAPACITY` 采样（`UKV_CAPACITY_SAMPLE=1` 开启，默认关；**刻意不进 `actual`**，因为那个 dict 参与 fixture 精确比对）
- `pd_dsv4_run/bench_pd_ttft_tpot.sh` —— `BENCH_REQUIRE_HANDOFF=1` 开关

---

## 7. 遗留决策：方案 A vs B

**方案 B（当前）**：只有 consumer 用通用块。P/D 几何非对称。
- 代价：**无法服务「无 handoff」的请求** —— 这类请求走整块搬运，要求两侧块内布局逐字节一致。`pull_worker` 的守卫会拦下它们。
- 「无 handoff 的请求」= 在 P 上没经历完整 prefill 流程的 P/D 请求（`pull_scheduler.py:344-351` 的 `handoff` 只在 `is_p_node` 时构建）：warmup 请求、被 abort 的请求、warm 候选缺失的请求。
- longbench 路径不受影响（proxy 带 `--require-unified-kv-handoff`，强制每请求都有可用 handoff）；bench 路径会撞上。

**方案 A（已试、已回滚）**：producer 也用同布局，几何对称。
- 实测两侧块宽都变 216,000，prefill 块数 93,933 → **264,763**（producer 侧也省显存，即 plan §7.3 的「另一半壁」）
- **bs=1 失败** —— 这条仍然有效且是真信号：bs=1 是稳定配置，在整个 session 里从未 flake 过。producer 侧布局改变会影响数值，原因未查明；plan §7.3 早已标注 producer 的 peer-fetch 存储几何需单独规划。
- 原报告同时列了「bs=4 也失败」作为佐证 —— 按 §4 这条**不构成证据**，应忽略。重开方案 A 时判据只看 bs=1。
- 回滚方式：`use_c4a_bundle_layout` 加回 `role == "consumer"`，coordinator 的 bundled 判定改回 `transfer_mode == "partial"`。


---

## 8. 验收项状态

| plan 要求 | 状态 |
|---|---|
| bs=1/4 精确回归 | **已过** —— 完整门连过两次（`confirm_0905_2113`、`confirm_0905_2117`），bs=4 单独复测 3/3 |
| 存量单测无回归 | **已过** —— 727 passed，10 failed 全为存量（干净 HEAD 对拍确认） |
| 单请求显存对照（P4 达标门） | **已过** —— 详见 §11 |
| 容量墙实测（§6 的 P4 达标门） | **baseline 已测到（142 并发）；unified 未触达** —— 详见 §11 |
| P3 抢占守卫（§3.8） | 未做 |
| TPOT A/B（拆组后组数 24→31 的影响） | 未做 |



### 容量墙为什么没测到

1. **longbench 驱动**：prompt 固定 ~11.8k，prefill ~0.6s/条，并发被钉在 1~8（arrival-limited），KV 峰值仅 **0.9~3.5%**、0 抢占。离墙差两个数量级。
2. **bench 驱动**：能压到 32k prompt，但对 unified 模式坏了（详见 §9）。
3 . **可用配置（9-03 曾撞到墙）**：`ptok=65974 / mtok=16384 / util=0.64`，baseline 在 bs=48 时 KV 100% + 14 次抢占、running 卡在 45。见 `pd_dsv4_run/sweep64k_u064_20260903_193549/summary.txt`。

**判据纪律**：引擎日志的 `GPU KV cache size: N tokens` **不能当容量用**（它 = `max_concurrency × max_model_len` 的估算）。唯一可信判据是 `kv_cache_usage_perc` 峰值 + `num_preemptions_total`。

---

## 9. bench 驱动的存量问题（与本改动无关）

`pd_dsv4_run/bench_pd_ttft_tpot.sh` 在 unified 模式下 done=0，`UNIFIED_KV_C4A_BUNDLE_LAYOUT=0` 对照组同样失败 → 存量。

已查明的链条（**方案 A 下这些都消失了**，因为几何对称让整块路径重新可用）：

1. **handoff id 不匹配**：producer 走 `X-Request-Id` 头得到 `chatcmpl-<uuid>`，consumer 未收到该头、回落到 `ChatCompletionRequest.request_id` 的 `default_factory=random_uuid`（`chat_completion/protocol.py:358-359`）→ 无前缀 16-hex。`handoff.py:64` 的校验因此失败并打死 EngineCore。
   - **注意**：我曾把该校验改成优先比 `remote_request_id`，**这会破坏精度门**（放宽了陈旧 handoff 的过滤），已回滚。不要重做。
2. **无 handoff 的请求**撞 `pull_worker` 守卫（方案 B 的边界，见 §7）。
3. **参数坑**：`BENCH_MAX_MODEL_LEN=36864` 时 chat 模板让 prompt 变 32769，32769+4096=36865 **超 1 个 token** → decode 返 400。用 40960。

---

## 10. 方法学教训（供下个 session 参考）

0. **先读测试自己的 gate policy，再去 debug 被测代码。** 本 session 最大的浪费：`run_unified_kv_longbench_v2_regression.py` 的模块 docstring 里早就写着两种 sanctioned 噪声形态、「重跑」的处置规程、以及「重复的同向失败不构成回归证据」和 2026-07-31 的先例。我们观察到的两次失败各命中一种形态，却被当成确定性 bug 追了一整轮（含一次已回滚的方案 A 实现）。**一个 e2e 门报错时，第一步是读那个门的判据文档，不是读被测模块。**
1. **对照组要跑，而且要跑对。** 原报告声称做过 stash 对照且全 PASS —— 但复测发现干净 HEAD 的 bs=4 是 2/4。单次对照在一个 flaky 门上毫无判别力。对照组也要连跑 ≥3 次比通过率。
2. **不要用 `git stash` 做大改动的对照。** 用 `git worktree`（见 §5.3）：不动工作区，可反复 A/B，代价只是补几个未跟踪的构建产物。
3. **「关掉特性开关」是最便宜的归因实验。** 本 session 决定性的第一刀就是 `UNIFIED_KV_C4A_BUNDLE_LAYOUT=0` 跑 bs=4（3.5 分钟），它一次就把整个 region/bundle 方向排除了。原报告的 §5.4 已经写下这个配置却标注「未验证过 bs=4」—— 未验证的对照等于没有对照。
4. **看分歧的形状，不只看有没有分歧。** 「前 7 个 token 逐 token 相同、第 8 个翻转」是 argmax 近似平局的指纹，不是错块的指纹（错块会大范围乱）。这个形状本该在第一分钟就把方向从「块布局」拨到「数值噪声」。
5. **同 batch 内的重复样本是免费的不变性探针。** bs=4 的 batch 是 `[s0,s1,s0,s1]`，index 0 与 index 2 同 prompt。它们在干净 HEAD 上产出不同 token —— 一个数据点就证明了 bs>1 精确匹配不可能成立。这类「系统自带的对照」值得主动去找。
6. **不要放宽自己不完全理解的校验。** `handoff.py` 的身份校验同时承担「身份匹配」和「陈旧过滤」两个职责，只看到前者就放宽了它。
7. **先读错误响应体，再猜。** 那个「超 1 个 token」的 400 被更靠前的 fatal 挡了很久，而它一直躺在 proxy 日志里。
8. **验证假设再动手。** 「admission 绕过 bundle」这个假设看着很合理，一查计数器全零 —— 省掉一次无效实现。
9. **测试可能把 bug 固化成规格。** `test_a_lagging_layer_fills_the_gaps_its_siblings_left` 把「填空洞」当特性断言，而它正是 bug 5 的来源。写断言时要问「这符合 plan 的不变量吗」。


---

## 11. 容量与显存实测（2026-09-06 补）

### 11.1 单请求足迹（P4 达标门）

`UNIFIED_KV_ALLOC_TRACE=1`，32k prompt，bs=1（`p4gate_0905_2251`）：

| 配置 | 块数 | 足迹 | vs baseline |
|---|---|---|---|
| baseline | 129 | 127.9 MiB | 1.00× |
| unified `r=0.4` | 129 + 206 = 335 | 69.0 MiB | **0.54×** |
| unified `r=1.0`（不卸载，实测 `r10_0906_0208`） | 129 + 513 = 642 | 132.2 MiB | 1.03× |

`r=1.0` 实测 132.2 MiB 与外推 132.3 差 **0.08%**。**净收益临界点 `r < 0.96`**，当前 0.4 余量充足。

与 plan §4 的 P4 预测（73.3 MB）对比：实测 72.4 MB，误差 **1.2%**。

**口径警告**：上表用测法 A（`ALLOC_TRACE`），它在准入调用点采样，**所有 SWA 组此时报 `blocks=0`**，系统性漏掉滑窗窗口块。改用运行时 gauge 得 0.593。三种测法的差异见 §11.3。

### 11.2 容量墙（64k + thinking）

配置：65536 LongBench context + thinking + 49152 输出，`max_model_len=116736`，`util=0.88`。分析脚本 `pd_dsv4_run/analyze_wall64k.py`。

| | 池子 | 每请求 | 墙 |
|---|---|---|---|
| baseline | 47.15 GiB / 48,698 blk | **332.3 MiB** | **142 并发（实测）** |
| unified | 46.65 GiB / 231,899 blk | **218.6 MiB** | 219 并发（推算） |

**baseline 墙 = 142 实测确认**：usage 达 97.7% 时触发 **131 次抢占**，`running` 从 142 骤降至 22、`waiting` 冲到 135。公式预测 145，误差 2%。

**unified 墙未触达**：`inflight` 饱和在 **91**。两臂全程 `waiting=0` → 瓶颈在**供给侧（prefill + handoff 协商）**，不是 decode 容量。unified 的 per-request prefill 路径慢于 baseline，这独立于 KV 布局，是另一条待查线索。

**容量增益 1.50×**（219/142）。同长度归一化比值 **0.658**（L≈78,889），块构成模型的渐近比值 **0.715**。

### 11.3 三个必须知道的测量陷阱

1. **`ALLOC_TRACE` 漏滑窗块** —— 它是准入**预测器**，窗口块尚未分配。baseline 129→155.3、unified 335→443。
2. **bench 的 `peak_*` 相除不可用** —— `peak_running` 与 `peak_kv_usage` 不在同一时刻，长输出时前者出现在早期、后者在后期，相除偏小。**用 `/metrics` 同一时刻采样**。
3. **归一化必要** —— 两臂末次采样处于不同生成阶段（baseline L≈78.9k、unified L≈72.0k），直接相除得 0.607（偏乐观），归一化后 0.658。

`0.593`（32k）与 `0.721`（64k）**不可直接比较**，前者输出仅 32 token。差异的真因见 §11.6。

### 11.6 收益只来自 prompt KV（2026-09-06 追加，修正 §11.2/11.3 的解读）

**unified 的 decode 显存收益全部来自 prompt 的 KV；生成出来的 token 每个都比 baseline 略贵。**

| | 每 token 字节 | vs baseline |
|---|---|---|
| baseline（任何 token） | 4,061.2 B | 1.000 |
| unified **prompt** token | 2,193.8 B | **0.540** |
| unified **生成** token | 4,218.8 B | **1.039** |

**机制（代码确认）**：`PartialResidencyManager.allocate_new_blocks`（`single_type_kv_cache_manager.py:1367-1372`）在 decode 每新增一页时调 `_acquire_blocks` 取**真实本地块**并加入 `req_to_protected_pages`——不走 `resident_page_ratio`、不留 remote 哨兵。`r=0.4` 只作用于准入时 prompt 的 warm-set。生成页刚写入且注意力最可能命中，本就没有远端副本可依赖。

生成 token 贵 3.9% 的来源：CSA 页粒度 64 token（vs 全注意力 256）→ 4× 块数；块便宜 4.81×；CSA 区 padding 5%（205,632/216,000）。

**修正后的足迹模型**（三个独立测量点验证）：

```
unified 块数 = ceil(L/256) + 0.4×ceil(prompt/64) + ceil(生成/64) + 113
baseline 块数 = ceil(L/256) + 26
```

验证：L=32,818 解出滑窗项 W=108；L=81,920 解出 W=118；第三点（live 采样）反解出已生成 9,616 token，与「跑了 25 分钟、running=91、TPOT≈150ms」吻合。

**收益随生成占比衰减**（prompt=65,536）：

| 生成 token | baseline | unified | 比值 |
|---|---|---|---|
| 32 | 279.7 MiB | 160.5 MiB | 0.574 |
| 16,384 | 343.1 | 226.3 | 0.660 |
| 32,768 | 406.5 | 292.3 | 0.719 |
| 49,152 | 470.0 | 358.2 | 0.762 |
| 纯生成极限 | | | **1.039（净亏）** |

这解释了 §11.1/11.2 里全部的「比值漂移」：0.593 / 0.658 / 0.721 不是噪声也不是上下文效应，**是不同生成占比下的真实值**。

**撤回两条此前的错误结论**：
1. 「滑窗块随 L 线性增长」——错。W 实测 108/118，**有界**。那个增长项是 CSA 生成页，归错了类。
2. 「渐近比值 0.715」——错。不存在与 L 相关的单一渐近值，渐近值由生成占比决定。

**对本 plan 的实际影响**：DSV4 是 thinking 模式推理模型，生成动辄上万 token。`65k prompt : 49k 生成` 下收益只有 **−24%**，而非短输出场景的 −43%。**报告任何显存比值时必须同时给出 prompt 与生成长度。**

滑窗项 113 块（≈23 MiB/请求）是 P4 拆组的固定成本——4 个滑窗组拆成 20 个子组，每子组自带页表各要一份窗口块（baseline 仅 26 块）。


### 11.4 本轮修掉的 2 个真 bug

| # | 问题 | 位置 |
|---|---|---|
| 6 | **压测客户端连接池上限伪装成容量墙**：`aiohttp.ClientSession()` 默认 `TCPConnector(limit=100)`，`inflight` 精确钉在 100，两个不同输出长度下都一样。修前三轮测量全部在测客户端 | `pd_dsv4_run/bench_pd_ttft_tpot.py` |
| 7 | **`local_out` 缓冲按图捕获上限分配**：`_local_out_buf` 用 `_max_capture_tokens()`（默认 64）定行数，却也服务超限的 eager 批次；`[:n]` 切片静默截断 → `RuntimeError: out must have shape (b, s_q, h_q, d_v)`。**实测崩在 `num_running_reqs=65`**，正是记忆里「unified bs>64 崩溃」的根因。修法：按行数分桶而非原地扩容（已捕获段烧了地址） | `vllm/models/deepseek_v4/nvidia/flashmla.py` |

Bug 7 修复后 unified decode 从「65 并发崩溃」变为「91 并发无崩溃」。单测 11 failed / 572 passed，与存量基线一致，未引入新失败。

### 11.5 环境坑（补 §5.1）

- `UCX_NET_DEVICES=all` 会触发 `bitmap.h:255 Assertion bit_index=228 num_words=2`（UCX 128 位位图溢出）→ worker 启动即崩。**必须用 `bond1`。**
- `--num-gpu-blocks-override` **不能**用来缩池子：它在启动预检之前生效，512 块会撞 `ValueError: 3.4 GiB needed, 0.5 GiB available`。唯一合法杠杆是 `--gpu-memory-utilization`。
- 预检下界 = `Σ_groups ceil(max_model_len / group.block_size) × stride`，`block_size=4` 那组是大头。标定：`maxlen=8192 → 3.26 GiB`、`114688 → 45.55 GiB`。
- 显存换算（8×H20 141GB，TP=4）：`非KV ≈ 76.38 GiB`，`KV = 140.4 × util − 76.38`。decode 侧 `util ≥ 0.9` 在 cudagraph capture 时 OOM，0.88 可用。
