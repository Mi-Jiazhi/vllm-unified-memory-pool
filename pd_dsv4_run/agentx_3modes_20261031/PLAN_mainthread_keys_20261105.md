# 计划：P 主线程上"逐页 × 逐组"的前缀缓存键处理提速（2026-11-05）

本文件自包含，供新会话直接执行。背景计划：`PLAN_p_pipeline_mainthread_20261104.md`（§8 预查、§9 两阶段查询，
均已完成并在丙对跑过 AgentX）。

## 0. 目标与硬约束

**目标。** 模式 3 AgentX p64 正式窗口内，P 的 EngineCore 主线程每个计算步：

| 项 | 现状（p6，见 1.1） | 目标 |
|---|---|---|
| `update_from_output()` | 约 0.97 s | ≤ 0.45 s |
| worker 输出合并（`warm_metadata.aggregate`） | 约 0.35 s | ≈ 0 |
| `schedule()` | 约 0.31 s | ≤ 0.25 s |

这三项都位于"上一步输出到达 → 下一步派活"之间，是第 0 级 GPU 等主线程的直接来源。

**硬约束（不可放宽）。**

1. **结果逐位不变。** 每项优化后，块池中"哪些键挂在哪些块上"、引用计数、空闲队列、导出钉住的块、交接发给 D 的
   块号，必须与改动前完全相同。不接受任何"偶尔加载失败 / 偶尔多驱逐，靠已有恢复路径兜底"的做法。
2. **允许的差异只有两类：** 由 Python `set.pop()` 本来就不确定的"块的主键（primary）与附加键（extras）谁是谁"，以及
   KV cache 事件（`enable_kv_cache_events`，P 上关闭）的发出顺序。等价性测试按"每块的键集合"比较，不比较主键身份。
3. 默认改法不加开关（纯提速）；若某项改动有风险，先加 `UNIFIED_KV_*` 开关（默认关）并做影子比对。

## 1. 背景数据

### 1.1 当前每步开销从哪来（py-spy，`runs3m/q12_prof_1104/p6_m3_p64`）

配置同 L5（树 `headrb1_prefetch2`，预查开、晚查 1、drain 0、读线程 4、前瞻 2 / 4096），不开 `diag_why`。py-spy 对 P 的
EngineCore 主线程 50 Hz 采 1200 s，59412 个样本，无丢样本。

**注意预热与正式窗口的差别（重要）。** 普查记录按 5 分钟分段：预热阶段 P 上并发约 1，`schedule()` 约 40 ms、
`update_from_output()` 约 25 ms；正式窗口（+40 min 起，64 路并发）分别为 260–380 ms 和 0.7–1.15 s。本次采样覆盖
+28 至 +48 min（12 分钟预热 + 8 分钟窗口），但窗口内每步成本高 20–30 倍，所以 `update_from_output` 约 85–90%、
`schedule` 约 60% 的样本来自窗口。下表毫秒数 = 调用树占比 × 正式窗口每步均值（p6 窗口：`schedule()` 308 ms、
`update_from_output()` 972 ms），是近似值。

`update_from_output()`（占主线程 11.8%）：

| 子项 | 占比 | 每步约 |
|---|---|---|
| `_apply_unified_kv_swapped_block_evictions` → `evict_block_group_keys`（其中 `get_group_id` 16%） | 50.5% | 490 ms |
| `_free_request` → `_offer_unified_kv_handoff` → store `_queue_export`（`pin_export_blocks` 12%、`tail_mask` 2.6%、`resolve_export_masks` 2.2%） | 17.1% | 165 ms |
| `_free_request` → `_settle_unified_kv_c4a_permutation` → `permute_unified_kv_pages`（`swap_block_keys` 6.8%） | 11.9% | 116 ms |
| `_free_request` → NIXL `request_finished`（构造交接 5.5%、对端拉取页表 1.7%） | 7.4% | 72 ms |
| `_update_from_kv_xfer_finished` → 释放块 | 6.1% | 59 ms |
| `update_connector_worker_meta` / `_apply_unified_kv_warm_releases` | 3.9% / 2.1% | 38 / 20 ms |

主线程"其它"里的 `warm_metadata.aggregate` 占 4.2%（约 50 s / 20 min）。它和驱逐处理的是同一份槽位、同样只在
窗口负载下才大，按两者样本比（2490 : 约 3540）折合约 0.35 s / 步；若均摊到采样期全部 499 步则约 0.1 s / 步，
实际值以 §3 的 `diag_keys` 实测为准。它在
`step_with_batch_queue → result → _wait_for_response → KVOutputAggregator.aggregate → MultiConnector.aggregate`
下，98% 的样本落在一行：

```text
warm_metadata.py:256-259  swapped_blocks=tuple(sorted(set(self.swapped_blocks) | set(other.swapped_blocks)))
```

8 个 worker 两两合并，每步 7 次"建集合 + 排序"。

`schedule()`（占主线程 5.4%）：

| 子项 | 占比 | 每步约 |
|---|---|---|
| `allocate_slots`：运行中请求新满块登记键 `cache_blocks` | 12.0% | 37 ms |
| `allocate_slots`：取空闲块时清残留键 `get_new_blocks → _maybe_evict_cached_block → _remove_cached_block_hashes` | 10.4% | 32 ms |
| `allocate_slots`：加载请求的共享块 `bundle_allocator.acquire` | 8.3% | 26 ms |
| `allocate_slots`：窗口外块回收 `remove_skipped_blocks`（几乎全是 4 / 8 token 状态组） | 6.5% | 20 ms |
| 提升已加载请求 `_update_waiting_for_remote_kv → cache_blocks → cache_full_blocks`（`get_group_id` 12.4%） | 25.2% | 78 ms |
| APC 恢复事务 `advance_unified_kv_archives`（`restore_block_keys` 10%、恢复 / 导出准备 6%） | 16.5% | 51 ms |
| 提前安装排队 | 6.6% | 20 ms |
| 预查未就绪时等待（请求一到就被扫到） | 6.0% | 19 ms |

### 1.2 放大因子

P 有 48 个 KV 组（每阶段 24 个）：组 0（256 token 块）、15 个单层 C4A 组（64 token 块，**同一页共用一个物理块**，
每个块上挂最多 15 个键，一组一个）、4 个 SWA 组、5 个压缩器状态组（8 / 4 token 块）。约 10 万 token 的请求：
C4A 每组约 1568 页，4 token 状态组每组约 2.5 万页。上述热点都是对"页 × 组"的 Python 循环。

q8 的 torch trace（9 步，Python 插桩会放大调用次数多的函数，只用于看次数）：`evict_block_group_keys` 89.6 万次
（约 10 万次 / 步）、`get_group_id` 687 万次。

### 1.3 其它已知事实

- `diag_why`（`WHY_TRACE=1`）对普查口径的影响不大：L5（开）窗口 `schedule()` 362 ms / `update_from_output()` 1073 ms；
  p5 / p6（关）341 / 1021 ms、308 / 972 ms。`gap_split.py`、`idle_split.py`、`cmp_samestep.py` 需要 `diag_why`。
- 三次同配置 AgentX：L5（开 diag_why）216.5 tok/s、TTFT 40.4 / 65.3 s；p5 218.5、36.3 / 60.3；p6 218.6、35.3 / 65.0。

## 2. 设计（未完成项）

只列尚未实现的设计。已完成的 K1–K5、K2b、K6 第一批的原设计移到 §8，实现结果与偏离见 §7.1；重尾拆分钩子（§3 末条）已完成。

### G1：P 关掉自动全量 GC（第二轮新增，2026-11-05；k2g 已验证，11:30 已定为 3m 默认配置，见 7.1.12、7.2 第 1 条）

- **为什么要做。** k2 窗口内 EngineCore 第 2 代回收 202 次、合计 126.5 s、最长 918 ms，每次回收的对象数都是 0（第 1 代中位数也是 0）；
  它是置换（≥ p90 的 89%）、恢复、`update_from_output()`（≥ p90 的 50%）重尾的主因（7.1.10）。
- **做法。** 用已有开关 `VLLM_GC_DISABLE_FULL_COLLECTIONS=1`：`freeze_gc_heap()` 冻结启动堆后把第 2 代阈值设成 2^31−1，第 0、1 代照常。
  现在只能经 `UKV_EXTRA_ENV` 给 P、D 同时设；若只想作用于 P，`start_3m.sh` 要加只给 P 的入口。
- **风险。** 循环垃圾进入第 2 代后不再回收。k2 中第 2 代回收 0 个对象，量级可忽略；AgentX 中看 EngineCore RSS。
- **验证。** k2g（K6 第一批全开 + 该开关）对照 k2：`update_from_output()` 504 → 386 ms、`schedule()` 241 → 208 ms、吞吐 +8%、ITL −12%，
  三次运行中第 2 代回收从未回收过对象（7.1.12）。已写进 `scripts3m/common.env` + `start_3m.sh`（P、D 都设）。

### K6 第二批（风险高；G1 之后 §0 已达标，暂不做）

派活后队列与 `UNIFIED_KV_POST_DISPATCH` 已在第一批实现（7.1.6）；下面两项可作为新的开关项加进去。

  1. **写回覆盖槽位的驱逐改为惰性检查。** 现在必须在下一次 `schedule()` 读前缀缓存之前完成。若要推迟，命中路径
     （`get_cached_block` / `_get_bundle_block`、`pin_export_blocks`、`restore_block_keys` 的存在检查、`uncache_duplicate_blocks`）
     要先查待驱逐集合，派活后再真正摘键；`restore_block_keys` 登记前须先执行涉及其块的待驱逐项，否则恢复的新键会被随后的
     旧驱逐摘掉。期间 `cached_block_count` 与配额判断会和现在不同。K2b 若把驱逐降到约 100 ms / 步，这项可能不再需要。
  2. **交接整体推迟**（C4A 置换结算 + 导出钉块 + `request_finished` + 该请求带 `kv_transfer_params` 的输出）。三者一起推迟才能保持
     "先钉块、再让 D 看到块号"。代价：交接元数据要到下一次 `schedule()` 的 connector 元数据才发给 worker，D 拿到交接可能晚一个
     调度步（约 2 s），直接加到 TTFT 上；推迟项产生的输出须在执行完后立即入输出队列。需先量 TTFT 代价再决定。

## 3. 计时与诊断

- 以下分析脚本在丙 A 的 `/dockerdata/ukv3m/agentx_repro/{diag_prof,diag_lookup,diag_why}/`，本机
  `/dockerdata/agentx_repro/{diag_prof,diag_lookup}/` 有 `diag_prof` / `diag_lookup` 的副本；在丙 A 上用
  `/dockerdata/ukv3m/venv/bin/python` 运行。
- **普查口径（不需 diag_why）。** `diag_prof/census_win.py NAME=RUN_DIR ...`：正式窗口内每计算步 `schedule()` /
  `update_from_output()` 均值与合计；`diag_prof/census_time.py RUN_DIR`：按 5 分钟分段（用来确认预热 / 窗口）。
- **调用树。** `diag_prof/pyspy_tree.py PYSPY_RAW schedule|update_from_output [DEPTH] [MIN_PCT]`；
  `diag_prof/analyze_pyspy.py PYSPY_RAW 40`（含"其它"里的 `aggregate`）。
- **每步回归。** `diag_prof/step_cost.py RUN_DIR`（需 diag_why）：每步耗时对准入、提升、结束请求等计数做最小二乘。
- **主线程缝切分。** `diag_why/gap_split.py NAME=RUN_DIR ...`、`diag_why/idle_split.py RUN_DIR`、
  `diag_why/bcast_wait.py NAME=RUN_DIR ...`（需 diag_why）。
- **新增诊断钩子（K1 / K2 用，不改 vLLM 代码）。** 仿照 `diag_lookup/sitecustomize.py`（丙 A 的
  `/dockerdata/ukv3m/agentx_repro/diag_lookup/`，本机 `/dockerdata/agentx_repro/diag_lookup/` 有同一份）写
  `diag_keys/sitecustomize.py`：`KEYS_TRACE=1` 时生效，用
  `importlib` 的 MetaPathFinder 在目标模块执行完后打补丁，目标模块选 `vllm.v1.core.kv_cache_coordinator` 与
  `vllm.v1.unified_kv.warm_metadata`。记录：每次 `KVCacheCoordinator.evict_block_keys` 的槽位数、不同
  `(pool, block)` 数、返回值、耗时（参数是可迭代对象，先 `list()` 再交给原函数）；每次
  `UnifiedKVWarmPageWorkerMetadata.aggregate` 两侧的 `len(swapped_blocks)` 与耗时。输出到
  `$UKV_DIAG_OUT/keys_<kind>_<host>_<pid>.jsonl`，包装函数一律不向 vLLM 抛异常。`diag_why` 的 import hook 会抢先处理它
  自己的目标模块（`vllm.v1.core.sched.scheduler`、`vllm.v1.core.kv_cache_manager`、store worker、engine core），新钩子
  不要选这些模块。钩子在 K1 / K2 改动前后都能用：同一次运行里既给出计数，也给出新实现的耗时。
- **重尾拆分钩子（新增，2026-11-05）。** 7.1.5 中四类调用 p90 是 p50 的 3–15 倍、最大 0.8–1.4 s，按工作量归一后仍重尾，
  需要区分 GC、计算、等锁（GIL）、被抢占。原理：一次调用的墙钟 = 本线程在 CPU 上的时间（同步 GC 也算在内）+ 可运行但未被调度
  + 阻塞；记下每次调用的线程 CPU 时间、主动 / 被动上下文切换次数，再记下每次 GC 的起止时刻，就能归类。
  1. `diag_keys` 的每条调用记录（`ev` / `agg` / `pin` / `perm` / `rst`）增加 `cpu`（`time.thread_time()` 差值）、`vcs` / `ics`
     （`resource.getrusage(RUSAGE_THREAD)` 的 `ru_nvcsw` / `ru_nivcsw` 差值）。
  2. `diag_keys` 在 producer 进程注册 `gc.callbacks`：只记第 1、2 代回收或耗时 ≥ 1 ms 的回收，写 `keys_gc_<host>_<pid>.jsonl`
     （`t`、`gen`、`s`、`collected`），按 pid 对上 EngineCore。**不用 `VLLM_GC_DEBUG=1`**：它每次回收开始都调
     `gc.get_objects(generation)`（第 2 代即列出全部受追踪对象），且每次回收都打日志，本身就会造出长停顿。
  3. `diag_why`（丙两机 `diag_why/sitecustomize.py`）的 `why_step`（`schedule()`）与 `why_out`（`update_from_output()`）记录同样加
     `cpu` / `vcs` / `ics`，覆盖四类调用之外的代码。
  4. `diag_keys/analyze_keys.py --tails`：对每类调用（含整次 `schedule()` / `update_from_output()`），全部调用与 p90 以上的调用分别给出
     墙钟 = 与 GC 重叠的时间 + 其余 CPU 时间 + 离 CPU 时间，离 CPU 部分按主动 / 被动切换归为"等锁或阻塞"/"被抢占"；
     另给窗口内各代 GC 的次数、总时长、每 token 步均摊。
  - 丙机 `kernel.sched_schedstats=0`，拿不到运行队列等待时长，用被动切换次数代替；`RUSAGE_THREAD` 已在丙 A 确认可用。
  - 可选交叉验证：窗口内用 py-spy `--gil --idle` 采 10 分钟，对比主线程持有 GIL 的样本比例。
  - 跑 AgentX 时设 `KEYS_TRACE_COUNT=0`（去掉 `ev` 逐块计数对 `update_from_output()` 的污染，单次调用计时保留），普查同时可用于 §0 判据。

## 4. 验证

1. **L0 单测（本机 CPU）。** K1–K5（原设计见 §8）各项的新等价性测试 + 相关既有测试。回归套件与命令见 5.3；失败集合须与
   `regression_baseline_failed_20261104.txt`（52 项既有失败）逐项相同。ruff、mypy 无新增（`coordinator.py` 的 `zip`
   报错、store `scheduler.py` 的 3 个报错为既有）。
2. **离线微基准（本机）。** 按 1.2 的规模构造 BlockPool / 协调器：每步约 10 万槽位（其中同块多组、无键块比例取 3 节
   诊断实测值，没有实测时取 50% / 50%），旧 / 新实现耗时与结果比对；8 份各 2.5 万槽位的元数据合并，旧 / 新耗时。
   参考：§9 的查询提速用同样方法，离线 191 → 14 ms，线上 170 → 51 ms。
3. **L1（丙对，约 17 分钟）。** 新树（5.1）+ L5 配置，探针答案 10/10、与 HBM 命中逐 token 一致、store 命中每轮 64512、
   日志无 load error / `UKV_FAULT` / "C4A permutation ... could not be verified" / "eviction ring overflowed"，
   Traceback 只在关停之后且数量同基线（prefill 8、decode 12）。L1 中写回槽位很少，主要验证正确性。
4. **AgentX（丙对，约 1.5 小时）。** 新树 + L5 配置 + `diag_why` + `diag_keys`（`KEYS_TRACE=1`），与 L5 对比：
   `census_win.py`、`gap_split.py`、`bcast_wait.py`、`idle_split.py`、`quick3.sh`（吞吐 / TTFT / ITL）、store 指标
   （`load_get` 失败键 0）、日志检查同 L1。判据：窗口 `update_from_output()` ≤ 0.45 s / 步，`gap_split` 中
   "等更早一步输出"（含 aggregate）明显下降，正确性信号全部为 0。吞吐与 TTFT 作参考（单次波动：吞吐约 ±2%，
   TTFT 约 ±3 s）。
5. **（可选）py-spy 复测。** 同 `runs3m/q12_prof_1104/queue2.sh`，但把 `pyspy_window.sh` 的延迟设为 2650 s、时长 1500 s，
   让采样完全落在正式窗口内（窗口约在 P 的 EngineCore 启动后 2556 s 开始，持续 1800 s）。
6. **第二轮：K2b + K6 第一批 + 重尾拆分（新树 `headrb1_keys2`）。**
   - L0：K2b 的索引不变式性质测试与 K2 等价性测试、K6 推迟队列单测；回归失败集合与 7.1.2 相同（53 项）；ruff / mypy 无新增。
   - 离线：K2b 在线上形状下与 K2 对比（结果逐项相同）。
   - L1：判据同 3，另开 `UNIFIED_KV_KEY_INDEX_CHECK=1`（日志中索引不一致须为 0）与 `UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees`。
   - AgentX：L5 配置 + `diag_why` + `diag_keys`（`KEYS_TRACE=1 KEYS_TRACE_COUNT=0`，含重尾拆分）+ K6 第一批全开，
     对照 k1（`q13/k1_keys_m3_p64`）与 L5。一次运行同时给出：K2b 的单次驱逐耗时（k1 为 341 ms / 步）、K6 的关键路径效果
     （`gap_split` 背靠背空等，k1 为 213 s）、重尾拆分表、§0 的干净普查。正确性信号全部为 0；吞吐与 TTFT 作参考，
     尤其看 `frees` 推迟后准入与吞吐是否变差。
   - 若要把 K2b 与 K6 的收益分开，可加一次只关 `UNIFIED_KV_POST_DISPATCH` 的 AgentX（约 1.5 小时）；单次调用耗时本身已能单独看 K2b。

## 5. 操作手册

### 5.1 代码基线与树

- **压测用的代码在"树"里，不在工作区。** 本机（甲 B）`/dockerdata/agentx_repro/trees/<name>`，丙两机
  `/dockerdata/ukv3m/agentx_repro/trees/<name>`；树是 `vllm/` 目录的硬链接副本，`<name>_ext` 是指向
  `headrb1_fix_ext` 的软链接（编译扩展），`COMMIT` 记录改动历史。启动时 `PYTHONPATH=$A/diag_why:$T:${T}_ext`。
- **基线树：`headrb1_prefetch2`**（`.py` 汇总哈希 `a99741d7d5df633093729d7997548acc`）。
- **工作区与基线树的差异。** `vllm/v1/core/block_pool.py`（工作区多一处 `free_blocks` 命名空间归属检查的优化）、
  `vllm/v1/core/single_type_kv_cache_manager.py`、`vllm/v1/core/sched/scheduler.py`（工作区有未合入的 stall-evict
  等改动）不同；`kv_cache_coordinator.py`、`kv_cache_manager.py`、`warm_metadata.py`、`nixl/base_{scheduler,worker}.py`、
  store `scheduler.py` / `coordinator.py` / `worker.py`、`archive_scheduler.py` 相同。**做法：** 以基线树的文件为准开发
  （先 `cmp` 确认），改动导出为补丁，同时打到工作区与新树；对上面三个有差异的文件，用 `patch` 分别打到两边并核对。
- **建新树（例：`headrb1_keys`），三台机器都要建，哈希须一致。** 硬链接副本里的文件必须先 `rm` 再写入，否则会改坏
  原树。在本机执行（`CHANGED` 为相对仓库根的改动文件列表，内容取已打好补丁的版本放进 `$STAGE`）：

```bash
set -e
CHANGED="vllm/v1/unified_kv/warm_metadata.py vllm/v1/core/block_pool.py ..."   # 按实际改动填写
STAGE=/tmp/keys_stage; rm -rf $STAGE; mkdir -p $STAGE
for f in $CHANGED; do mkdir -p $STAGE/$(dirname $f); cp <补丁后的文件> $STAGE/$f; done
cp /dockerdata/agentx_repro/trees/headrb1_prefetch2/COMMIT $STAGE/COMMIT
echo "+ <一句话说明>, PLAN_mainthread_keys_20261105, <日期>" >> $STAGE/COMMIT
cat > $STAGE/build.sh <<'EOF'
set -e
cd $1/trees
rm -rf headrb1_keys; cp -al headrb1_prefetch2 headrb1_keys; ln -sfn headrb1_fix_ext headrb1_keys_ext
for f in $CHANGED_LIST COMMIT; do rm -f headrb1_keys/$f; cp $STAGE/$f headrb1_keys/$f; done
echo "base=$(cd headrb1_prefetch2 && find . -name '*.py' | sort | xargs md5sum | md5sum | cut -c1-32)"
echo "new=$(cd headrb1_keys && find . -name '*.py' | sort | xargs md5sum | md5sum | cut -c1-32)"
EOF
CHANGED_LIST="$CHANGED" STAGE=$STAGE bash $STAGE/build.sh /dockerdata/agentx_repro          # 甲 B
ssh -p 36000 root@28.12.25.81 "rm -rf $STAGE && mkdir -p $STAGE"
tar -C $STAGE -cf - . | ssh -p 36000 root@28.12.25.81 "tar -C $STAGE -xf -"
ssh -p 36000 root@28.12.25.81 "CHANGED_LIST='$CHANGED' STAGE=$STAGE bash $STAGE/build.sh /dockerdata/ukv3m/agentx_repro"   # 丙 A
ssh -p 36000 root@28.12.25.81 "ssh -p 36022 root@28.12.131.87 'rm -rf $STAGE && mkdir -p $STAGE' && \
  tar -C $STAGE -cf - . | ssh -p 36022 root@28.12.131.87 'tar -C $STAGE -xf -' && \
  ssh -p 36022 root@28.12.131.87 \"CHANGED_LIST='$CHANGED' STAGE=$STAGE bash $STAGE/build.sh /dockerdata/ukv3m/agentx_repro\""  # 丙 B
```

  三台输出的 `base` 都应为 `a99741d7…`，`new` 三台一致；把 `new` 记进 §7。诊断钩子目录（`diag_keys/`）用同样的
  tar 管道拷到丙 A、丙 B 的 `/dockerdata/ukv3m/agentx_repro/`。

### 5.2 机器与远程执行

- 本机为甲 B。丙 A：`ssh -p 36000 root@28.12.25.81`；丙 B：从丙 A 上 `ssh -p 36022 root@28.12.131.87`。丙 A 上没有
  `rg`，用 `grep`。
- 远端后台任务用 `(setsid nohup bash X.sh > X.out 2>&1 < /dev/null &)`，否则 SSH 会话不退出。
- 跑之前确认两机空闲：两台 `nvidia-smi` 显存为 0，`ps aux | grep -E "vllm|run_case_3m"` 无进程（丙 A 上常驻一个
  `cursor-agent` 进程，可忽略）。

### 5.3 本机测试与检查

```bash
cd /dockerdata/vllm-unified-memory-pool
CUDA_VISIBLE_DEVICES= UNIFIED_KV_CONSERVE_POOL=0 .venv/bin/python -m pytest -q -p no:cacheprovider --tb=no -rf \
  tests/v1/kv_connector/unit/test_invalid_blocks_correctness.py tests/v1/kv_connector/unit/test_kv_load_failure_recovery.py \
  tests/v1/kv_connector/unit/test_mooncake_store_connector.py tests/v1/kv_connector/unit/test_mooncake_store_coordinator.py \
  tests/v1/kv_connector/unit/test_mooncake_store_export.py tests/v1/kv_connector/unit/test_mooncake_store_hma_e2e.py \
  tests/v1/kv_connector/unit/test_mooncake_store_lookup_prefetch.py tests/v1/kv_connector/unit/test_mooncake_store_lookup_exact.py \
  tests/v1/kv_connector/unit/test_mooncake_store_scheduler.py tests/v1/kv_connector/unit/test_mooncake_store_worker.py \
  tests/v1/kv_connector/unit/test_multi_connector.py tests/v1/kv_connector/unit/test_remote_prefill_lifecycle.py \
  tests/v1/kv_connector/unit/test_stalled_load_eviction.py tests/v1/unified_kv/test_config.py \
  tests/v1/unified_kv/test_drain_before_schedule.py tests/v1/unified_kv/test_early_peer_fetch_install.py \
  tests/v1/unified_kv/test_late_recv_poll.py tests/v1/unified_kv/test_load_lookahead.py \
  tests/v1/unified_kv/test_peer_fetch_install_flush.py \
  tests/v1/core/test_block_pool_namespaces.py tests/v1/unified_kv/test_warm_metadata.py \
  tests/v1/unified_kv/test_pipeline_parallel.py tests/v1/unified_kv/test_c4a_permutation.py \
  tests/v1/unified_kv/test_c4a_permutation_manager.py tests/v1/core/test_prefix_caching.py
```

- 最后 5 个文件不在 52 项基线的套件里：**改动前先在基线代码上跑一次**，记录它们的既有失败，再与改动后比较。
- 判断"是否为既有失败"：把改动文件临时换回基线树版本跑失败用例，跑完立刻换回（用 `trap` 保证恢复，并 `cmp` 核对）。
- ruff：`/root/.cache/pre-commit/repogwa58g2e/py_env-python3.12/bin/ruff check|format <files>`。
- mypy：`MYPYBIN=$(dirname $(ls -d ~/.cache/pre-commit/repo2_vkh511/py_env-python3.12/bin/mypy)); PATH=$MYPYBIN:$PATH $MYPYBIN/python tools/pre_commit/mypy.py 3.12 <files>`。
- 测试里用线程 / 闸门模拟时，等待一律带超时，否则失败后进程会挂在退出处直到外层超时。

### 5.4 压测脚本（丙 A，`A=/dockerdata/ukv3m/agentx_repro`）

- L1：仿 `runs3m/q11_prefetch_1104/queue_l1.sh`（用法 `queue_l1.sh NAME TREE [VAR=VALUE ...]`，额外变量对 P、D 都生效），
  新建 `runs3m/q13_keys_1105/` 并改其中的 `R=`；L5 配置的额外变量：
  `UNIFIED_KV_LATE_RECV_POLL=1 UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0 VLLM_MOONCAKE_LOAD_RECV_THREADS=4 UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=4096 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=2 UNIFIED_KV_STORE_LOOKUP_PREFETCH=1`。
  结果：`analyze_probe.txt`（探针、TTFT、`answer_ok`、`store_hits`），`p1/ukv_store_p1/hook0.log`（`same_as_ref`）。
- AgentX：仿 `runs3m/q11_prefetch_1104/queue_l5.sh` 与 `analyze_l5.sh`（分析脚本等 `queue.log` 出现
  `end <name>` 后自动跑）。诊断链 `DIAG_SITE_CHAIN` 追加 `$A/diag_keys/sitecustomize.py`，并加 `KEYS_TRACE=1`。
  `diag_keys/` 要同时拷到丙 B，否则 B 机的链会因找不到文件而让 `diag_why` 失效。
- py-spy：`diag_prof/pyspy_window.sh OUT DELAY DUR`（已修正：按父进程环境变量识别 P 的 EngineCore——setproctitle
  会覆盖进程自身的 environ），模板 `runs3m/q12_prof_1104/queue2.sh`。
- 时间线：P 的 EngineCore 启动后约 2556 s 进入正式窗口，窗口 1800 s，整次 AgentX 约 87 分钟。
- 自 2026-11-05 11:30 起 `common.env` 默认 `UKV_GC_DISABLE_FULL_COLLECTIONS=1`（P、D 都关自动全量 GC，见 7.2 第 1 条）；
  与此前运行对照时用 k2g（`q14/k2g_keys2_gc_m3_p64`）。
- store 指标核对：`python3 $A/diag_prof/store_ops.py <case>/metrics.jsonl [...]`（读最后一条的 `prefill` 里
  `vllm:mooncake_store_operation_*`；`load_get` 的 `failed_keys_total` 须为 0，且不应出现非 `ok` 状态）。
- 日志检查（L1 与 AgentX 都做）：`<case>/{prefill,decode}.log` 中 Traceback 只能出现在第一行
  "shutting down / SIGTERM" 之后；`grep -c -i -E "load error|failed to load|UKV_FAULT|could not be verified|ring overflowed"`
  为 0（注意启动时打印的 "non-default args" 一行含 `kv_load_failure_policy`，会误匹配 "load fail" 类模式）。

## 6. 步骤

| 步骤 | 内容 | 预计 | 状态 |
|---|---|---|---|
| 0 | 在基线代码上跑一次 5.3 的扩展测试集，记录既有失败；写 `diag_keys` 钩子（3 节）并在本机用单测路径验证可用 | 1 小时 | 完成 |
| 1 | K1 + 单测 | 1 小时 | 完成 |
| 2 | K2 + 等价性单测 + 离线微基准 | 半天 | 完成 |
| 3 | K3 + 单测 | 1 小时 | 完成 |
| 4 | K4 + 等价性单测 | 半天 | 完成 |
| 5 | 回归、ruff、mypy；建树 `headrb1_keys`（三机哈希一致） | 1 小时 | 完成 |
| 6 | L1（丙对） | 20 分钟 | 完成（通过） |
| 7 | AgentX（丙对）+ 分析；结果写回本文件 §7 | 2 小时 | 完成 |
| 8 | 视结果决定 K5、K6 | — | K5 已做；K6 改为必做，拆成步骤 11 与 15 |
| 9 | K2b：索引 + 维护点 + `UNIFIED_KV_KEY_INDEX_CHECK` + 不变式性质测试 + 线上形状微基准 | 半天 | 完成（索引存键而非计数，见 7.1.6） |
| 10 | 重尾拆分钩子：`diag_keys` 加 `cpu` / `vcs` / `ics` 与 GC 回调，`diag_why` 加同样字段，`analyze_keys.py --tails`；本机验证 | 2 小时 | 完成（另加 `pdw` 记录与 `gap_split` 的派活后一栏） |
| 11 | K6 第一批（`promote_keys`、`restore_keys`、`frees`）+ 派活后队列 + 单测 | 半天 | 完成（`frees` 只推迟归还块，见 7.1.6） |
| 12 | 回归、ruff、mypy；建树 `headrb1_keys2`（三机哈希一致），钩子同步到丙两机 | 1 小时 | 完成 |
| 13 | L1（`UNIFIED_KV_KEY_INDEX_CHECK=1`，K6 第一批全开） | 20 分钟 | 完成（通过） |
| 14 | AgentX + 分析（§4 第 6 条）；结果写回 §7 | 2 小时 | 完成（7.1.10；AIPerf 客户端故障，指标经 `analyze.py` 补算） |
| 15 | 视 14 的结果决定 K6 第二批（惰性驱逐检查、交接整体推迟）与 GC / GIL 的处理 | — | 完成：重尾是 GC（不是 GIL）；G1 在 k2g 中让 §0 全部达标、吞吐 +8%（7.1.12）；K6 第二批暂不做；k2n 分离 K2b / K6（7.1.11） |

K1–K4 可分开提交、各自单测；建议 K1 + K2 先合并做一次 L1 + AgentX（收益最大、改动集中），再做 K3 / K4。

当前状态（2026-11-05 11:30）：步骤 0–15 已完成（步骤 15：k2n 分离 K2b / K6，k2g 验证 G1）；G1 已定为 3m 默认配置；剩余瓶颈与方向见 7.3；详见 §7。

## 7. 执行状态（更新于 2026-11-05 11:30）

第一轮（步骤 0–7，K1–K5）与第二轮（步骤 9–14，K2b + 重尾拆分钩子 + K6 第一批）已完成，两轮正确性信号全部为 0。
第二轮后 §0 的 `schedule()` 与 aggregate 两项已达，`update_from_output()` 0.957 → 0.504 s；剩余重尾的主因是 gen2 GC（7.1.10）。
再关掉自动全量 GC（G1，k2g）后三项全部达标：`update_from_output()` 0.386 s、`schedule()` 0.208 s，吞吐 241.1 tok/s（L5 216.5）（7.1.12）。
7.1 列已完成的，7.2 列未完成的。

### 7.1 已完成

| 项 | 结果要点 | 详见 |
|---|---|---|
| 步骤 0：基线扩展测试、`diag_keys` 钩子 | 基线 53 项失败（52 + 1 项既有）；钩子三机部署，经 `runpy` 链验证 | 7.1.1、7.1.2 |
| K1 worker 输出合并 | 离线 94 → 3 ms；线上 aggregate 约 0.35 s → 8 ms / 步，"等更早一步输出" 53 → 1 s | 7.1.3、7.1.5 |
| K2 按块批量驱逐 | 离线 218 → 72 ms（最不利形状 469 → 326 ms）；线上仍 341 ms / 步 | 7.1.3、7.1.5 |
| K3 后缀比较 + 步长切片 | 离线 32 → 19 ms | 7.1.3 |
| K4 导出钉块 + store 掩码 | 离线钉块 42 → 29 ms，`tail_mask` / `resolve_export_masks` 21 / 18 → 1.5 / 4.8 ms；线上钉块 90 ms / 步 | 7.1.3、7.1.5 |
| K5 C4A 置换键交换 | 离线 16.6 → 13.0 ms；线上 157 ms / 步（重尾） | 7.1.3、7.1.5 |
| 步骤 5：回归、ruff、mypy、建树 | 失败集合与改动前逐项相同；新增 154 项等价性测试全过；ruff / mypy 无新增；`headrb1_keys` 三机哈希一致 | 7.1.1、7.1.2 |
| 步骤 6：L1 | 通过（探针 10/10、`same_as_ref` 10/10、store 命中 64512、日志干净） | 7.1.4 |
| 步骤 7：AgentX + 分析 | 正确性全 0；P 空等主线程 376 → 213 s；TTFT mean 40.4 → 32.0 s；吞吐 216.5 → 220.1 tok/s | 7.1.5 |
| 步骤 9：K2b 键索引 | 索引存"组后缀 → 键"（不是计数），驱逐不再扫块上的键；线上形状离线 112 → 44 ms，结果逐项相同；登记 / 置换路径各多 15% / 约 8 ms | 7.1.6、7.1.8 |
| 步骤 10：重尾拆分钩子 | `diag_keys` / `diag_why` 记录加 `cpu` / `vcs` / `ics`，GC 回调写 `keys_gc`，新增 `pdw` 记录；`analyze_keys.py --tails`、`gap_split.py` 派活后一栏 | 7.1.6 |
| 步骤 11：K6 第一批 | 派活后队列（`ready` / `due` 两个截止点）+ 三项开关；`frees` 只推迟"归还给块池"，待还引用按"已用完的持有者"处理 | 7.1.6 |
| 步骤 12：回归、ruff、mypy、建树 | 失败集合与改动前逐项相同（主套件 53 项、扩展 52 项均为既有）；新增 39 项测试全过（工作区与树代码）；ruff / mypy 无新增；`headrb1_keys2` 三机哈希一致 | 7.1.7 |
| 步骤 13：L1 | 通过：探针 10/10、`same_as_ref` 10/10、store 命中 64512、日志干净；272 次驱逐全部自检，索引不一致 0 | 7.1.9 |
| 步骤 14：AgentX + 分析 | 正确性全 0；`schedule()` 274 → 241 ms（已达）、`update_from_output()` 957 → 504 ms；驱逐 341 → 139 ms / 步；P 空等主线程 213 → 109 s；TTFT mean 32.0 → 23.5 s；重尾主因是 gen2 GC（126.5 s / 窗口，回收 0 个对象） | 7.1.10 |
| K6 关掉的对照 k2n | K2b 单独：`schedule()` 288 ms、`update_from_output()` 528 ms、空等 128 s；K6 第一批再减约 70 ms / 步关键路径，吞吐、准入不变 | 7.1.11 |
| G1 关自动全量 GC（k2g） | §0 三项全部达标：`update_from_output()` 386 ms、`schedule()` 208 ms；吞吐 241.1 tok/s（+8%）、ITL −12%、空等 83 s；重尾消失；第 2 代回收从未回收过对象 | 7.1.12 |

#### 7.1.1 K1–K5 实现

- **新树 `headrb1_keys`**：三机已建，`base=a99741d7d5df633093729d7997548acc`、`new=2e9b1464bad9a2d1cb6deb9864e4a8cf`
  三机一致。补丁 `keys_20261105.patch`（源码部分相对基线树，可直接 `patch -p1` 到 `headrb1_prefetch2`；另含测试）。
  工作区已打同样改动（`block_pool.py`、`single_type_kv_cache_manager.py` 两个有差异的文件用 `patch` 打到基线树版本，核对过改动行一致）。
- **`diag_keys`**：`/dockerdata/agentx_repro/diag_keys/{sitecustomize,analyze_keys}.py`（丙 A / 丙 B 同路径
  `/dockerdata/ukv3m/agentx_repro/diag_keys/`，`sitecustomize.py` md5 `2f3bc72e…` 三机一致）。只在 producer 进程生效（同 `diag_why`）。
  记录 `ev`（槽位、不同块、无键块、实摘键数、返回值、耗时、每块槽位数直方图）、`agg`、`pin`、`perm`、`rst`；
  `KEYS_TRACE_COUNT=0` 关掉 `ev` 的逐块计数。`analyze_keys.py NAME=RUN_DIR` 按正式窗口汇总。已在本机经 `runpy` 链（同 `diag_why`）
  验证新旧代码都能用。
- **改动文件（8 个）**：`warm_metadata.py`、`nixl/base_worker.py`、`block_pool.py`、`kv_cache_coordinator.py`、`kv_cache_utils.py`、
  store `scheduler.py` / `coordinator.py`、`single_type_kv_cache_manager.py`。

各项与原设计（§8）的差异：

| 项 | 做了什么 | 与计划不同处 |
|---|---|---|
| K1 | 合并改元组拼接；worker 侧去排序 | 无 |
| K2 | 协调器按 `(池, 块)` 分组，新 `BlockPool.evict_block_groups_keys` 每块扫一次键、批量摘除 | 越界槽位：先处理它之前的槽位再抛 `IndexError`，与原逐槽语义相同 |
| K3 | `cache_full_blocks` / `restore_block_keys` 用 4 字节后缀 | 另加：`BlockHashListWithBlockSize` 切片走 C 层步长切片（`kv_cache_utils.py`）；`cache_full_blocks` 只切 `[num_cached:num_full]` |
| K4 | 只遍历选中页（`compress`）、同块大小共用一份哈希列表、每物理块 `stable` 只算一次；store 侧 `resolve_export_masks` 改计数、`tail_mask` 改切片拼接 | 第 1 条（C 层 `Counter`）实测更慢：交接时状态组的行几乎全是 null，对 9 万个 null 调 `id()` 比 Python 过滤贵（24.7 vs 6.4 ms），保留原写法。另加：SWA 的 `reachable_block_mask` 改为按段切片赋值（`tail_mask` 的大头，`cache_blocks` 提升路径也受益） |
| K5 | 同块大小共用哈希列表、推导式建交换表、`swap_block_keys` 直接读 `_block_hash`、`_private_bundle` 用 `map(operator.is_not)` | 交换对是"两块各一个键"，没有可按块合并的重复扫描，未做批量 |

#### 7.1.2 验证（L0）

- 扩展回归（5.3 全集）：53 项失败，与改动前在同一工作区跑的结果逐项相同（52 项基线 + `test_pipeline_parallel.py::test_store_lookup_counts_each_group_namespaces`，
  换回原文件同样失败：测试桩缺 `prefix_group_ids`，§9 留下的）；通过数 712 → 717（新增 K1 合并顺序测试）。
- 另跑受影响文件（`test_swapped_block_ring`、`test_kv_cache_utils`、`test_single_type_kv_cache_manager`、`prefix_cache/`、`test_unified_kv_page_release`、
  `test_archive_scheduler`、`test_archive_integration`、`test_deferred_block_free`、`test_kv_sharing`）：13 项失败，换回原文件后同样 13 项失败。
- 新增等价性测试 154 项（`tests/v1/core/test_prefix_key_equivalence.py` 75、`tests/v1/unified_kv/test_c4a_permutation_equivalence.py` 12、
  `tests/v1/kv_connector/unit/test_mooncake_store_export_masks.py` 62、`test_warm_metadata.py` 5）：原实现拷进测试作参照，在同一份状态的两次构造上
  比较键映射、每块键集合、`cached_block_count`、返回值、`on_block_evicted`、事件多重集、导出块号与钉块顺序、`_export_pins` 与引用计数。
  在工作区和 `headrb1_keys` 树代码上都全过；改坏返回值 / 驻留计数 / 导出钉计数的变异都会被测出。
- ruff 无新增（`block_pool.py`、`kv_cache_utils.py`、`warm_metadata.py` 的 format / E501 为既有）；mypy 无新增，store `coordinator.py` 的 `zip` 报错因加了
  `assert replay_mask is not None` 消失（63 → 62）。

#### 7.1.3 离线微基准（本机，`bench_keys/`，旧 = 原文件 / 原函数体，结果逐项比对一致）

| 项 | 规模 | 旧 | 新 |
|---|---|---|---|
| K1 合并 | 8 份 × 2.5 万槽位 | 94 ms | 3 ms（调度器 `set.update` 另 6 ms） |
| K2 驱逐 | 10 万槽位，一半整束写回 / 一半块无键 | 218 ms | 72 ms |
| K2 驱逐 | 10 万槽位，全整束写回、全有键 | 315 ms | 75 ms |
| K2 驱逐 | 10 万槽位，每块 1–2 槽、全有键（最不利） | 469 ms | 326 ms |
| K3 提升登记 | 10 万 token 请求，25 组 | 32 ms | 19 ms |
| K4 钉块 | 10 万 token 交接导出，25 组 | 42 ms | 29 ms |
| K4 store | 同上，48 组：`tail_mask` / `resolve_export_masks` | 21 / 18 ms | 1.5 / 4.8 ms |
| K5 置换 | 10 万 token、30 个 C4A 组、2.3 万槽位 | 16.6 ms | 13.0 ms |

本机机器负载高（load ~60），单次波动约 ±10%。线上驱逐的真实形状接近表中"最不利"一行（见 7.1.5）。

#### 7.1.4 L1（丙对，`runs3m/q13_keys_1105/k_l1`，2026-11-05 01:31–01:48）

脚本：`q13_keys_1105/{common,queue_l1,check_l1,queue_agx,analyze_agx,driver}.sh`（L5 配置 + `diag_why` + `diag_keys`，`KEYS_TRACE=1`；
`driver.sh` 在 `check_l1.sh` 判 PASS 后才跑 AgentX）。`diag_keys` 已改为只在 producer 进程生效（同 `diag_why`），D 的日志里没有 `[keys]`。

- **通过**：探针 10/10 答对、`same_as_ref` 10/10、store 命中每轮 64512；四份日志 load error / `UKV_FAULT` / "could not be verified" /
  "ring overflowed" 均为 0；Traceback 全在关停之后（prefill 6 / decode 12 / prefill_b 4 / decode_b 0），种类与 `q11/p2_exact` 相同
  （退出时 `cudaDeviceReset` 桩缺符号、worker 管道 `EOFError`，后者条数随关停时序变，p2_exact 为 3、本次 1）。
- 探针中位：A 组 TTFT 2.12 s（p2_exact 2.37 s）、`admit_to_read_done` 0.26 s（0.45 s）；B 组 TTFT 7.43 s（7.68 s）。L1 写回槽位很少，仅作参考。
- `diag_keys` 在真实引擎里工作正常：`ev` 242 条（L1 的写回多为每块 1–2 槽）、`agg` 737、`pin` 60、`perm` 31、`rst` 31。

#### 7.1.5 AgentX（丙对，`runs3m/q13_keys_1105/k1_keys_m3_p64`，01:49–03:15，对照 L5 = `q11/l5_exact_m3_p64`）

同配置（L5 + `diag_why`），另加 `diag_keys`（`KEYS_TRACE=1`，含逐块计数）。分析输出在运行目录下
`quick / census_win / census_mean / gap_split / bcast_wait / idle_split / cmp_samestep / keys / store_ops / logs .txt`。

**正确性：全部为 0。** 四份日志 load error / `UKV_FAULT` / "could not be verified" / "ring overflowed" 为 0，Traceback 全在关停后
（prefill 7 / decode 12 / prefill_b 4 / decode_b 0）；store `load_get` 失败键 0、无非 ok 状态；请求 537、取消 0、错误 0。

| 指标 | L5 | 本次 | 说明 |
|---|---|---|---|
| 吞吐 out_tok/s | 216.5 | 220.1 | 单次波动 ±2% 内 |
| TTFT mean / p90 | 40.4 / 65.3 s | 32.0 / 60.4 s | p5 / p6 为 36.3 / 35.3 s |
| 窗口 token 步数 | 494 | 537 | |
| `schedule()` 每步均值（census_win） | 362 ms | 274 ms | 目标 ≤ 250 ms，未达 |
| `update_from_output()` 每步均值 | 1073 ms | 957 ms | 目标 ≤ 450 ms，未达；含 `diag_keys` 计数开销（见下） |
| P 背靠背空等主线程（gap_split） | 376 s，均 0.88 s | 213 s，均 0.51 s | −43% |
| 其中"等更早一步输出"（含 aggregate） | 53 s | 1 s | K1 |

`diag_keys`（窗口内，单次调用计时，不含钩子自身计数）：

| 调用 | 每 token 步 | 每次均值 | p50 / p90 / max | 规模 |
|---|---|---|---|---|
| `evict_block_keys` | 341 ms | 160 ms | 102 / 605 / 1357 ms | 7.3 万槽 / 1.8 万块；无键块 10%；94% 的槽所在块有 ≥2 槽；**只有 9.5% 的槽摘到活键** |
| `permute_unified_kv_pages` | 157 ms | 158 ms | 43 / 630 / 905 ms | 1.65 万槽 |
| `pin_export_blocks` | 90 ms | 47 ms | 25 / 116 / 911 ms | 1129 钉块 |
| `restore_block_keys`（schedule 内） | 42 ms | 45 ms | 34 / 64 / 843 ms | 1.4 万键 |
| aggregate | 8 ms | 0.66 ms | | 原约 0.35 s / 步 |

**解读。**
1. **钩子计数开销混进了 `update_from_output()`。** `ev` 的逐块计数在计时之外但在 `update_from_output` 之内；本机按生产形状
   （7 万槽、1.8 万块、每块约 30 键）测得每次约 55 ms（驱逐本身约 120 ms）。每 token 步约 2.1 次驱逐，估计本次 957 ms 里有
   100–150 ms 是诊断开销。干净的普查需要 `KEYS_TRACE_COUNT=0` 或不挂 `diag_keys` 再跑一次。
2. **四类调用都有重尾**（p90 是 p50 的 3–15 倍，最大值 0.8–1.4 s，按工作量归一后同样重尾，如置换每槽 p50 3 µs、p90 33 µs）。
   与工作量无关的停顿最可能是 gen2 GC（启动后 `freeze_gc_heap` 只冻结启动堆）或 EngineCore 内其它 Python 线程（读线程 4、
   查询预取）争 GIL。本机微基准没有这些停顿，所以线上比例比离线低。可用 `VLLM_GC_DEBUG=1` 量化 GC 停顿，
   再试 `VLLM_GC_DISABLE_FULL_COLLECTIONS=1`。
3. **驱逐的真实形状是"块上键多、目标组的键少"**：每块约 4 个槽位，但块上挂着其它组的大量键，90% 的槽位根本没有活键。
   按块扫描仍要把块上全部键过一遍（本机最不利形状的基准也是这个情形：469 → 326 ms）。要再降需让"该组在此块上无键"
   的槽位 O(1) 跳过，例如块池内维护按 (块, 组) 的键计数索引；这是改数据结构的结构性改动（每条增删键路径都要同步），
   需另立一项并做同样的等价性测试。

#### 7.1.6 第二轮实现：K2b、K6 第一批、重尾拆分钩子（2026-11-05 04:00–04:45）

- **新树 `headrb1_keys2`**：在 `headrb1_keys` 上建（`cp -al` + 改动文件先 `rm` 再写），三机 `base=2e9b1464bad9a2d1cb6deb9864e4a8cf`、
  `new=600c433169034e05bdfe7d1369aeea6f` 一致。补丁 `keys2_20261105.patch`：源码部分相对 `headrb1_keys`（`patch -p1` 即得
  `headrb1_keys2`，已核对逐字节相同），另含测试。工作区已打同样改动（`block_pool.py`、`scheduler.py` 两个有差异的文件用 `patch`
  打到树版本，核对过两边的改动行集合相同）。
- **改动文件（8 个）**：`block_pool.py`、`kv_cache_coordinator.py`、`kv_cache_manager.py`、`sched/scheduler.py`、`sched/interface.py`、
  `engine/core.py`、`unified_kv/config.py`、`nixl/archive_scheduler.py`。

**K2b 与设计（§8）的差异：**

| 项 | 做了什么 | 与设计不同处 |
|---|---|---|
| 索引内容 | `BlockPool.key_groups_by_block`：块号 → {组后缀: 该组在块上的键}，一组多键（部分 + 满块）时值是集合 | 设计是"本组键数"。实测（7.1.8）只计数时，命中的块仍要扫块上约 27 个键才能找到本组的键（占剩余时间的约 70%）；存键后驱逐直接从索引取键，不扫描。值是对已有键对象的引用，内存与计数相同 |
| 维护点 | 同设计的全部入口；`swap_block_keys` 快速路径无论是否同组都要改写索引里的键（同组且单键时是两次 dict 赋值） | 设计里同组交换不用动索引；存键后要动，K5 置换因此离线 12 → 20 ms |
| 驱逐 | 协调器逐槽查索引，不在索引里的槽位不进分组；进分组的块用 `evict_block_suffix_keys(block, 后缀集合)`，从索引取要摘的键 | 无 |
| 自检 | `UNIFIED_KV_KEY_INDEX_CHECK=1`：每次驱逐前对涉及的块按块上的键重算并比对；不一致时 error 日志、按重算结果修复索引、本次调用改走扫描（`scan=True`） | 另加：首次与每 500 次打一行 info 统计（`calls` / `blocks` / `mismatched_calls`），L1 据此确认自检确实在跑 |

**K6 第一批与设计（§2）的差异：**

| 项 | 做了什么 | 与设计不同处 |
|---|---|---|
| 队列 | `Scheduler._post_dispatch_queue`：每项记 `ready`（第几次 `schedule()` 的批派出后可跑）与 `due`（第几次 `schedule()` 开始前必须跑完）。`EngineCore.step_with_batch_queue` 在派活（`execute_model` / `sample_tokens`）后、`future.result()` 前调 `run_post_dispatch_work()`；未阻塞直接返回的分支同样调用；本轮没有派活时（只等输出）把队列全部跑掉。`schedule()` 入口先跑已到 `due` 的项；`step()`（非流水）同样在派活后调用。按队列顺序执行，不依赖入队顺序单调 | 无 |
| 开关 | `UNIFIED_KV_POST_DISPATCH`（逗号分隔，默认空），`UnifiedKVConfig.post_dispatch` 解析并校验取值，只在 producer 生效，启动时打一行 info | 无 |
| `promote_keys` | `_update_waiting_for_remote_kv` 成功分支把 `(请求, num_computed_tokens)` 放进 `_pending_promotions` 并入队（`ready` = 本次）；`_free_request` 与 `_free_request_blocks`（抢占、stall 驱逐、结束都经过）开头先把该请求的待登记执行掉 | 设计未写"先登记再释放"的规则。若提升后同一步就被调度，`allocate_slots` 的 `cache_blocks` 会一次登记全部满块（窗口组的掩码按位置算，与分两次登记的并集相同；该步 `remove_skipped_blocks` 的边界与准入时相同，不释放块），推迟项随后成为空操作 |
| `restore_keys` | `schedule()` 里调 `advance_unified_kv_archives` 时给 `KVCacheManager.deferred_key_restores` 挂一个列表，`restore_block_keys` 只入列表（返回 0，事务日志里 `restored_keys=0`）；随后取出的定型前缀与之一起作为一项入队：先登记，再逐个 `on_unified_kv_finalized` | 恢复事务的其余部分（ack、prepare、cancel 命令）照常进本步的 connector 元数据，不推迟 |
| `frees` | `_apply_unified_kv_warm_releases()` 与 `_update_from_kv_xfer_finished` 的释放部分（拆出 `_apply_kv_xfer_finished`）在 `BlockPool.capture_frees(list)` 下执行：请求簿记（行、bundle 记账、`self.requests`、导出 / 检查点钉计数）照常立即完成，只有最终的 `block_pool.free_blocks(...)` 调用被记下，`ready` = 下一次 `schedule()`，派活后按原顺序 `release_captured_frees` | 设计是"推迟释放"。整段推迟会让已释放的页仍留在请求的行里（APC 恢复可能选它作目标页），所以只推迟归还。被记下的引用计入共享的 `pending_free_refs`（按块对象），在四处与 reader pin 一样视为"已用完的持有者"：带 `require_free_cache_hits` 的命中、导出钉块的 `stable`、C4A `_private_bundle`、APC 归档 `producer_source_shared`。其余读 `ref_cnt` 的地方把这些块当"未空闲"（它们确实还不在空闲队列里）。副作用：`C4A_PERMUTATION_STATS.released_blocks` 只数到当时已归零的块，`frees` 开时偏少（仅统计） |

**重尾拆分钩子（§3 末条）：**

- `diag_keys/sitecustomize.py`（md5 `3389284c…`）：`ev` / `agg` / `pin` / `perm` / `rst` 加 `cpu`（`time.thread_time()` 差）、`vcs` / `ics`
  （`RUSAGE_THREAD` 的主动 / 被动切换差）。GC 回调只往 deque 追加（回收可能发生在写记录的过程中，回调里不拿锁、不写文件），
  由下一条记录顺带写成 `keys_gc_<host>_<pid>.jsonl`（`t`、`gen`、`s`、`collected`，只记第 1、2 代或 ≥ 1 ms）；回调在该进程写第一条
  记录时才挂上，所以只有 EngineCore 进程记 GC。
- `diag_why/sitecustomize.py`（md5 `2a568121…`）：`step`（`schedule()`）与 `out`（`update_from_output()`）加同样三个字段；新增 `pdw`
  记录（`run_post_dispatch_work()` 真正跑了推迟项时：起止、项数、是否派活后、`cpu` / `vcs` / `ics`）。
- `diag_keys/analyze_keys.py --tails`（md5 `695f0be3…`）：每类调用（含整次 `schedule()` / `update_from_output()` / 派活后工作）全部与
  ≥ p90 两组，墙钟 = 与 EngineCore 进程 GC 重叠 + 其余 CPU + 离 CPU，离 CPU 按只有主动切换 / 只有被动切换 / 两者按次数分到
  `blocked` / `preempted`；另给窗口内各代 GC 次数、总时长、最长、每 token 步均摊；每类调用加 p50 / p90 / max。
- `diag_why/gap_split.py`（md5 `16138344…`）：新增"main thread: post-dispatch work"一栏（与 `pdw` 区间重叠的部分从"等更早一步输出"
  里分出来；没有 `pdw` 记录的旧运行结果不变）。
- 四个文件三机 md5 一致（丙两机原文件留了 `.pre_keys2` 备份）。本机经 `runpy` 链（`PYTHONPATH=diag_why`、`DIAG_SITE_CHAIN=diag_keys`）
  验证：`why_step` / `why_out` / `why_pdw` / `keys_ev` / `keys_gc` 都带新字段；新分析脚本在 k1 旧数据上照常输出（无新字段时 tails 为空）。

#### 7.1.7 第二轮验证（L0）

- 扩展回归（5.3 全集）：53 项失败、717 项通过，失败集合与 52 项基线 + `test_store_lookup_counts_each_group_namespaces` 逐项相同。
- 受影响文件（7.1.2 那组 + `test_prefix_key_equivalence`、`test_c4a_permutation_equivalence`、`test_mooncake_store_export_masks`、
  `test_post_dispatch`、`test_remote_decode_lifecycle`、`test_scheduler`、`test_warm_release`）：52 项失败。其中 13 项与第一轮相同；
  另 39 项在本轮新加入的 `test_scheduler.py`（36）与 `test_remote_decode_lifecycle.py`（3），把 8 个源码文件换回原版后同样 39 项失败（既有）。
- 新增测试 39 项，在工作区与 `headrb1_keys2` 树代码上都全过（树代码用 `python -P -m pytest --import-mode=append` 让 `vllm` 来自树）：
  - `test_prefix_key_equivalence.py` +29：索引不变式性质测试 24 项（根池 + 两个命名空间、6 个组共享块；随机游走覆盖
    `cache_full_blocks`（含同组提升）、`cache_partial_block`、协调器 `evict_block_keys`、`evict_block_groups_keys`、`relocate_block_keys`、
    `swap_block_keys`、`get_new_blocks`（含配额驱逐）、`uncache_if_duplicate`、`evict_blocks`、`evict_all_cached_blocks`、`reset_prefix_cache`；
    每步后索引必须等于按块重算的结果；每次驱逐在深拷贝上跑原逐槽实现比对键映射、每块键集合、`cached_block_count`、返回值、
    `on_block_evicted`；自检开 / 关各一半），交换快速路径 4 项，自检发现漂移后修复并改走扫描 1 项（与逐槽参照结果相同）。
  - `test_post_dispatch.py` 10 项：开关解析与校验；队列 `ready` / `due` 与无派活时全跑；`step_with_batch_queue` 用假 executor 验证
    "调度 → 派活 → 推迟项 → 等输出"顺序（两种队列深度）；`promote_keys` 提升未调度时派活后才登记、中途 abort 先登记再释放，开 / 关终态相同；
    `promote_keys` 生命周期（两个加载请求 + 本地请求 + 跟随请求查前缀）开 / 关逐步终态与调度结果相同；`frees` 下请求簿记立即完成、
    块在下一次派活后才还，下一步的前缀命中（`require_free_cache_hits`）不受影响，开 / 关终态相同；`restore_keys` 调度中不登记、派活后先登记
    再钉块，开 / 关终态相同；块池层面被记下的释放不挡命中、导出 `stable` 认它们、归还后引用计数与空闲队列正确。
  - 变异检查：删掉索引的任一维护点（交换、提升主键、摘附加键、集合收缩、整块删除、`reset` 清空）或驱逐取键不全，性质测试都失败；
    删掉 `pending_free_refs` 在命中或钉块里的计入、或删掉 `schedule()` 入口的 `due` 执行，K6 测试失败。
- 原有测试的改动：K4 钉块等价性测试的假协调器补 `block_pool`；APC 归档测试的 `MockAllocator` 补 `block_pool.pending_free_refs`。
- ruff：无新增（`block_pool.py`、`core.py` 的 format 差异为既有）；mypy：8 个文件 18 个错误，换回原文件后同样 18 个（行号外逐项相同）。

#### 7.1.8 第二轮离线微基准（本机，`bench_keys/bench_k2b.py` 等；旧 = `headrb1_keys`，结果逐项比对一致）

| 项 | 规模 | 旧（K2 / 第一轮） | 新（K2b） |
|---|---|---|---|
| 驱逐，线上形状 | 7.2 万槽、1.8 万块（每块 4 槽）、30 个 C4A 组共池、每块约 27 键、10% 无键块、10.7% 槽摘到活键 | 112 ms | 44 ms（其中逐槽预扫约 15 ms） |
| 驱逐，一半槽有活键 | 同上，无键块 0、55.6% 槽摘到活键 | 143 ms | 110 ms |
| 驱逐，每块 1 槽 | 1.8 万槽、10% 活键 | 87 ms | 14 ms |
| 只存计数的索引（中间版本） | 线上形状 | 108 ms | 67 ms |
| `cache_full_blocks`（K3 基准） | 10 万 token、25 组 | 20.6 ms | 23.6 ms |
| C4A 置换（K5 基准） | 2.26 万槽 | 12 ms | 20 ms |
| 原始登记 / 分配清键 | 4 万块 × 30 键 | 738 ns / 键、7.1 µs / 块 | 976 ns / 键、8.1 µs / 块 |

本机负载 60–120，单次波动约 ±10%。按线上每 token 步约 2.1 次驱逐、1 次置换估计：驱逐省约 140 ms / 步（离线口径），登记、置换、
分配多约 20 ms / 步。

#### 7.1.9 第二轮 L1（丙对，`runs3m/q14_keys2_1105/k2_l1`，04:45–05:02）

脚本：`q14_keys2_1105/{common,queue_l1,check_l1,queue_agx,analyze_agx,driver,driver2,analyze_k2n}.sh`（由 q13 复制；L1 额外变量
`UNIFIED_KV_KEY_INDEX_CHECK=1 UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees`；`check_l1.sh` 另要求 P 日志有自检统计行、
"key index mismatch" 为 0、post-dispatch 三项已开）。

- **通过**：探针 10/10 答对、`same_as_ref` 10/10、store 命中每轮 64512；四份日志 load error / `UKV_FAULT` / "could not be verified" /
  "ring overflowed" 为 0，Traceback 全在关停之后（prefill 8 / decode 12 / prefill_b 4 / decode_b 0，同 q11 / q13）。
- 自检覆盖：`ev` 272 次（每次都先自检；统计行只在第 1 次打印）、索引不一致 0。派活后工作 103 次、跑了 103 项（79 次在派活后，
  24 次在本轮无派活时）、合计 2.0 s、最长 71 ms。
- 探针中位：A 组 TTFT 2.34 s（k_l1 2.12 s）、`admit_to_read_done` 0.26 s（0.26 s）；B 组 TTFT 7.41 s（7.43 s）。
- GC（`keys_gc`，EngineCore）：第 0 代 ≥ 1 ms 93 次、第 1 代 61 次、第 2 代 0 次，最长 10 ms（L1 负载小，仅说明钩子工作）。

#### 7.1.10 第二轮 AgentX（丙对，`runs3m/q14_keys2_1105/k2_keys2_m3_p64`，05:03–06:30；对照 k1、L5）

配置：L5 + `diag_why` + `diag_keys`（`KEYS_TRACE=1 KEYS_TRACE_COUNT=0`，含重尾拆分）+ `UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees`，
树 `headrb1_keys2`。分析输出在运行目录 `quick / census_win / census_mean / gap_split / bcast_wait / idle_split / cmp_samestep / keys /
store_ops / logs .txt`；`summary_forced.json` 见下。

**客户端故障（不影响服务端数据）：** AIPerf 的 8 个 `record_processor` 有 7 个在预热阶段（05:13–05:15）报 "Dataset configuration not
received after 300.0s" 退出，剩下 1 个照常收完全部记录（`profile_export.jsonl` 557 条 profiling 记录，06:27 "All results received"），
发压不受影响，但 AIPerf 以 1 退出、`status.json` 记为 failed，`quick3.sh` 因此跳过。去掉状态检查对同一 case 跑 `analyze.py`
（`summary_forced.json`）得到下表除 AIPerf 自报吞吐外的全部指标；吞吐看 `win_est`（发送窗口估计，k1 / L5 的 AIPerf 吞吐约为它的 0.81 倍）。
丙 A 当时 CPU 88% 空闲（load 100–250 来自 GPU worker 的忙等线程），属 AIPerf 自身的偶发问题。

**正确性：全部为 0。** 四份日志 load error / `UKV_FAULT` / "could not be verified" / "ring overflowed" 为 0，Traceback 全在关停后
（prefill 8 / decode 12 / prefill_b 4 / decode_b 0）；store `load_get` 失败键 0、无非 ok 状态；请求 557、取消 0、错误 0；P 抢占 4（k1 4、L5 8）、stall 驱逐 0。

| 指标 | L5 | k1 | k2（本次） | 说明 |
|---|---|---|---|---|
| `schedule()` 每 token 步（census_win） | 362 ms | 274 ms | **241 ms** | §0 目标 ≤ 250 ms，**已达** |
| `update_from_output()` 每 token 步 | 1073 ms | 957 ms | **504 ms** | §0 目标 ≤ 450 ms，未达（差 54 ms）；k1 含约 0.1–0.15 s 钩子计数开销，本次没有 |
| 窗口 token 步数 | 494 | 537 | 587 | |
| P 背靠背空等主线程（gap_split） | 376 s，均 0.88 s | 213 s，均 0.51 s | **109 s，均 0.25 s** | 其中 `schedule()` 68 s、`update_from_output` 28 s、派活 8 s、派活后工作 1 s |
| 吞吐 `win_est` | 264.5 | 271.8 | 278.0 | +2.3% vs k1（单次波动 ±2%） |
| TTFT mean / p90 | 40.4 / 65.3 s | 32.0 / 60.4 s | **23.5 / 43.5 s** | |
| ITL mean | 100.6 ms | 105.3 ms | 111.2 ms | D 上同时在跑的请求 27.8 → 29.9 |
| P 容量等待 / 推迟等待（请求数均值） | 4.0 / 2.8 | 3.3 / 2.1 | 1.8 / 1.6 | `frees` 推迟后准入没有变差 |
| P 计算 token/s、store 命中率 | 7859、0.73 | 5226、0.80 | 4494、0.82 | |

`diag_keys`（窗口内单次调用计时；`ev` 次数是 k1 的 10 倍、每次槽位是 1/9：主线程变快后空步更多，写回槽位分摊到更多次 `update_from_output`，
所以按每 token 步比较）：

| 调用 | k1 每 token 步 | k2 每 token 步 | k2 每次均值 / p50 / p90 / max | 说明 |
|---|---|---|---|---|
| `evict_block_keys` | 341 ms | **139 ms** | 7.3 / 0 / 1 / 998 ms | 每槽 2199 → 906 ns；墙钟几乎全在 ≥ p90 的 10% 调用里（79.6 / 81.8 s） |
| `permute_unified_kv_pages` | 157 ms | 173 ms | 183 / 66 / 734 / 1043 ms | 1.65 万槽；索引改写约 +8 ms（离线），其余是 GC（见下） |
| `pin_export_blocks` | 90 ms | 86 ms | 47 / 25 / 120 / 481 ms | 定型导出的钉块在派活后跑，交接导出的仍在 `update_from_output` 里 |
| `restore_block_keys` | 42 ms | 59 ms | 66 / 42 / 84 / 1021 ms | 已全部在派活后跑（不在关键路径上）；CPU 部分 44 ms / 次，其余是 GC |
| aggregate | 8 ms | 7.5 ms | 0.13 ms | |
| 派活后工作（`pdw`） | — | 155 ms | 783 次、合计 91 s | 只有 1 s 落在背靠背空等里，其余与 GPU 计算重叠 |

**重尾拆分（`analyze_keys.py --tails`，墙钟 = 与 EngineCore GC 重叠 + 其余 CPU + 离 CPU）：**

| 类 | 全部：GC / CPU / 阻塞 | ≥ p90：GC / CPU / 阻塞 |
|---|---|---|
| `evict_block_keys` | 26% / 74% / 0% | 27% / 73% / 0% |
| `permute_unified_kv_pages` | 69% / 31% / 0% | **89%** / 11% / 0% |
| `restore_block_keys` | 33% / 66% / 0% | 67% / 33% / 0% |
| `pin_export_blocks` | 4% / 95% / 1% | 7% / 92% / 1% |
| `schedule()` | 14% / 75% / 11% | 28% / 64% / 7% |
| `update_from_output()` | 29% / 71% / 0% | 50% / 50% / 0% |
| 派活后工作 | 19% / 80% / 1% | 41% / 59% / 0% |

被抢占（只有被动切换的离 CPU 时间）处处约为 0；阻塞只在 `schedule()` 里有（27 s，每次约 7 次主动切换，可能是等查询预取 / store
客户端的锁）。**重尾的主因是 GC**：窗口内 EngineCore 第 2 代回收 202 次、合计 **126.5 s**、最长 918 ms、每 token 步均摊 216 ms
（第 1 代 15.2 s、≥ 1 ms 的第 0 代 20.5 s），而第 2 代回收**每次回收的对象数都是 0**（第 1 代中位数也是 0）——全是扫描存活对象的开销。
`schedule()` 与 `update_from_output()` 里与 GC 重叠的时间合计 127 s。7.1.5 推测的"gen2 GC 或争 GIL"至此确认是前者。

**其它：** `idle_split` 中"有空步隔开的空闲（无可算工作：等加载 / 请求）"546 s / 161 段（L5 348 s），已大于背靠背空等（109 s）；
`bcast_wait` 中末块步之后的主机 − GPU 跨度 226 s（k1 208 s），即 `PLAN_p_pipeline_mainthread_20261104.md` §3.2 的采样 token 广播等待，
主线程变快后相对占比上升。`census_mean` 的 pinned 0.5% → 2.0%（推迟归还期间仍被引用、不属于任何请求的块），free 比例不变（24.5%）。

#### 7.1.11 K6 关掉的对照 AgentX k2n（`runs3m/q14_keys2_1105/k2n_keys2_noK6_m3_p64`，06:31–07:57）

同 k2，只去掉 `UNIFIED_KV_POST_DISPATCH`（K2b 单独）。AIPerf 本次正常结束。**正确性：全部为 0**（日志同 k2：Traceback 全在关停后
8 / 12 / 4 / 0、错误行 0；`load_get` 失败键 0；请求 557、取消 0、错误 0；P 抢占 1）。

| 指标 | k1 | k2n（K2b） | k2（K2b + K6） | K6 的作用（k2 − k2n） |
|---|---|---|---|---|
| `schedule()` 每 token 步 | 274 ms | 288 ms | 241 ms | −47 ms（`restore_keys`、`promote_keys` 移出） |
| `update_from_output()` 每 token 步 | 957 ms | 528 ms | 504 ms | −24 ms（`frees` 移出） |
| 两者合计（窗口） | 661 s | 474 s | 437 s | −37 s；派活后工作本身 91 s（含 18 s GC），大部分与 GPU 重叠 |
| P 背靠背空等主线程 | 213 s | 128 s | 109 s | −19 s |
| 吞吐 AIPerf / `win_est` | 220.1 / 271.8 | 223.2 / 277.3 | — / 278.0 | 持平 |
| TTFT mean / p90 | 32.0 / 60.4 s | 24.2 / 44.4 s | 23.5 / 43.5 s | 波动内 |
| P 容量等待 / 推迟等待 | 3.3 / 2.1 | 2.1 / 1.6 | 1.8 / 1.6 | `frees` 推迟没有让准入变差 |
| 驱逐每 token 步 | 341 ms | 131 ms | 139 ms | — |
| 置换 / 钉块 / 恢复每 token 步 | 157 / 90 / 42 ms | 173 / 86 / 49 ms | 173 / 86 / 59 ms | k2 的恢复在派活后跑 |
| gen2 GC（窗口） | — | 205 次 124.6 s，最长 1412 ms | 202 次 126.5 s | 与 K6 无关 |

**结论。** 收益大头来自 K2b（加上去掉 k1 的钩子计数开销）：`update_from_output()` 957 → 528 ms、背靠背空等 213 → 128 s、TTFT mean
32.0 → 24.2 s。K6 第一批再从关键路径上拿掉约 70 ms / 步（`schedule()` 正好因此落到目标以内），吞吐、准入不变。k2n 的
`schedule()` 比 k1 高 14 ms：K2b 让登记键与分配清键各贵约 15%（7.1.8），另有 GC（`schedule()` 中 16% 与 GC 重叠）。

#### 7.1.12 G1：关自动全量 GC 的 AgentX k2g（`runs3m/q14_keys2_1105/k2g_keys2_gc_m3_p64`，07:58–09:24）

同 k2（K6 第一批全开）+ `VLLM_GC_DISABLE_FULL_COLLECTIONS=1`。该变量经 `UKV_EXTRA_ENV` 同时作用于 P 与 D 的所有进程。AIPerf 正常结束。
**正确性：全部为 0**（Traceback 全在关停后 8 / 12 / 4 / 0、错误行 0；`load_get` 失败键 0；请求 601、取消 0、错误 0；P 抢占 3）。

| 指标 | k2 | k2g | 变化 |
|---|---|---|---|
| `schedule()` 每 token 步 | 241 ms | **208 ms** | −33 ms |
| `update_from_output()` 每 token 步 | 504 ms | **386 ms** | −118 ms，**§0 目标 ≤ 450 ms 已达** |
| 窗口 token 步数 | 587 | 611 | +4% |
| P 背靠背空等主线程 | 109 s，均 0.25 s | **83 s**，均 0.19 s | −24 s（L5 376 s） |
| 吞吐 AIPerf / `win_est` | —（k2n 223.2）/ 278.0 | **241.1** / 300.0 | +8%（L5 216.5，+11%） |
| TTFT mean / p90 | 23.5 / 43.5 s | 22.6 / 41.7 s | |
| ITL mean | 111.2 ms | **97.9 ms** | −12%：D 的 GC 停顿也没了（D 的 TP 每步要 all-reduce，任一 rank 停顿全体等） |
| 窗口请求数 | 557 | 601 | |
| 置换每 token 步、p90 / max | 173 ms、734 / 1043 ms | **59 ms**、102 / 192 ms | 重尾消失 |
| 恢复 / 钉块 / 驱逐 max | 1021 / 481 / 998 ms | 162 / 216 / 262 ms | |
| 与 GC 重叠：`update_from_output()` / `schedule()` | 29% / 14% | 7% / 3% | |
| EngineCore GC（整次运行） | gen0 21.5 s、gen1 16.1 s、gen2 243 次 131.4 s | gen0 22.6 s、gen1 16.9 s、gen2 0 | |

- **内存风险。** k2 / k2n / k2g 三次整次运行中，记录到的每一次回收（≥ 1 ms 的第 0 代、全部第 1、2 代，共约 3.8 万次）回收的对象数都是 0：
  EngineCore 没有需要第 2 代回收的循环垃圾，关掉全量回收不损失可回收内存。
- **剩余。** `schedule()` 里 10% 的阻塞（23 s，每次约 7 次主动切换）仍在；第 0、1 代合计约 38 s / 整次运行，同样回收 0 个对象。
  末块步之后的采样 token 广播等待升到 268 s（k2 226 s）；有空步隔开的空闲 481 s（等加载 / 请求）。

#### 7.1.13 提交到 `unified_kv_deepseekV4_flash`（2026-11-05 12:55）

按实验树的里程碑顺序把 Prefill 主线整理为 10 个 commit（基线 `c4b4216bd0` 之上），每步的 `vllm/` 内容就是相邻两棵已验证实验树之间的差异：

| commit | 内容 |
|---|---|
| `073769ec16` | fix：无事可跑时释放一个已加载请求的 KV（stall 驱逐，`headrb1_leakfix` 的 scheduler 部分） |
| `0e91e4d60c` | fix：归档占用请求期间重启 demand terminal 截止期（`headrb1_leakfix` 的 worker 部分） |
| `743e1f558b` | feat：提前安装 peer-fetch 行（`headrb1_earlyinstall`） |
| `053ba566fa` | feat：PP 下 C4A 置换按级局部化 + 交接导出（`headrb1_permpp`） |
| `cae1f8212a` | feat：同一步 store 加载报告 + 可选 drain（`headrb1_samestep`） |
| `7e5dd631e9` | feat：加载前瞻准入（`headrb1_lookahead`） |
| `ea5f0e898a` | feat：store 查询到达即预取并保留到准入（`headrb1_prefetch`） |
| `8b1ba5f13d` | perf：rank 0 两阶段精确 store 命中查询（`headrb1_prefetch2`） |
| `bc9fb1fc88` | perf：主线程前缀键批量化 K1–K5（`headrb1_keys`） |
| `080c67e05f` | perf：K2b 键索引 + K6 第一批派活后队列（`headrb1_keys2`） |

（12:55 之后 11 个 commit 的作者与提交者统一为 Mi Jiazhi，哈希重写为上表；内容不变，另有 `af85b05288`）

验证：在最终 commit 的独立 worktree 上跑本组 19 个测试文件，716 项通过、40 项失败，失败全部在既有基线里
（`test_config.py` 30、`test_mooncake_store_scheduler.py` 9、`test_archive_integration.py` 1）；ruff 4 个错误全部在基线已有。
未包含在内、工作区仍未提交的：`pull_worker` 的 warm READ 分片投递 + `host_slack`、`flashmla` 的 zero-remote 快路径、`residency` /
`single_type_kv_cache_manager` 的驻留记账、`block_pool` 的命名空间归属检查、`scheduler` 与已提交版本之间的差异（含 stall 驱逐的
另一版测试 `test_stalled_load_eviction.py`，它与已提交实现的行为预期不一致）、报告与计划文档。

### 7.2 未完成

**§0 目标（正式窗口每 token 步均值，census_win）：**

| 项 | 目标 | k1 | k2（K2b + K6） | k2g（+ G1） | 状态 |
|---|---|---|---|---|---|
| `update_from_output()` | ≤ 0.45 s | 0.957 s | 0.504 s | **0.386 s** | 已达（需 G1） |
| `schedule()` | ≤ 0.25 s | 0.274 s | 0.241 s | **0.208 s** | 已达 |
| worker 输出合并 | ≈ 0 | 8 ms | 7.5 ms | 8.0 ms | 已达 |

**待做事项（按建议顺序；步骤号见 §6）：**

1. **G1 已定为 3m 默认配置（2026-11-05 11:30）。** `scripts3m/common.env` 加 `UKV_GC_DISABLE_FULL_COLLECTIONS=1`（`UKV_*` 会随 `env_b.sh`
   带到 B），`start_3m.sh` 对 P、D 两个角色都导出 `VLLM_GC_DISABLE_FULL_COLLECTIONS=${UKV_GC_DISABLE_FULL_COLLECTIONS:-1}`
   （12:15 起不经 `common.env` 直接启动也是 1，原为 `:-0`）；改了甲 A / 甲 B / 丙 A / 丙 B 四台（原文件留 `.pre_gc` / `.pre_gc1`；
   `common.env` 四台 md5 `b47783ad…`，`start_3m.sh` 甲 `dc80c9a2…`、丙 `7e2f5414…`），
   乙对两台 SSH 拒绝连接、未改。丙上全部 `headrb1*` 树都认这个变量。要临时恢复全量 GC：`UKV_OVERRIDE_ENV=UKV_GC_DISABLE_FULL_COLLECTIONS=0`
   或 `UKV_EXTRA_ENV=VLLM_GC_DISABLE_FULL_COLLECTIONS=0`。注意：此后的运行与 L5 / k1 / k2 / k2n（全量 GC 开）不再同口径，对照要用 k2g。
   本轮未记录 EngineCore RSS；回收对象数为 0 是间接证据，长跑时留意。
2. **可选的 GC 后续：** 第 0、1 代合计约 38 s / 整次运行、回收 0 个对象，可试调大阈值（`gc.set_threshold`）或空闲时手动回收，
   先在 AgentX 上量。
3. **K6 第二批（§2）暂不做。** G1 之后 `update_from_output()` 已在目标内；驱逐 125 ms / 步、墙钟集中在少数大批次，惰性检查收益有限；
   交接整体推迟要付约一个调度步的 TTFT。
4. **`schedule()` 里的阻塞**：k2 / k2n / k2g 都有 17–27 s（每次约 7 次主动切换），待查是哪把锁（查询预取 / store 客户端 / 读线程）。
5. **下一层瓶颈（主线程之外）：** 有空步隔开的空闲约 480–550 s（等加载 / 请求），已远大于背靠背空等（83 s）；末块步后的采样 token
   广播等待 268 s（`PLAN_p_pipeline_mainthread_20261104.md` §3.2 A1 / A2）。
6. **其它可选，未做：** py-spy 复测（§4 第 5 条）；K1 的两个可选项；`frees` 开时 `C4A_PERMUTATION_STATS.released_blocks` 偏少（仅统计）。
7. **代码已提交（2026-11-05 12:55）。** Prefill 主线按实验树里程碑整理为 10 个 commit 提交到 `unified_kv_deepseekV4_flash`（`073769ec16`…`080c67e05f`，另有 `af85b05288` 收编工作区的命名空间归属检查；见 §7.1.13）；最终提交树的 `vllm/` 与 `headrb1_keys2` 逐文件相同。工作区仍有未提交的其它改动（Decode/residency 一类，见 §7.1.13），不要顺手提交。
   丙 A 上 AIPerf 偶发 `record_processor` 启动超时（k2 一次，k2n / k2g 正常），`q14/quick3_forced.sh` 可在记录完整时照常出指标。

### 7.3 剩余瓶颈（以 k2g 为准，2026-11-05 11:30）

**端到端。** 吞吐 ≈ D 并发 ÷ ITL：29.1 ÷ 0.0979 s ≈ 297 tok/s，与 `win_est` 300 吻合。每个请求平均在 P 上 22.6 s（TTFT），在 D 上约
71 s（约 722 个输出 token × 98 ms）。所以**吞吐的主杠杆是 D 的步长与 D 上的并发，TTFT 的主杠杆是 P**；P 的 "队列空" 空闲也有一部分是
请求在 D 上解码、lane 还没回来。

**P 第 0 级（A 机）窗口 1946 s 的去向：**

| 去向 | 时间 | 占比 | 来源 |
|---|---|---|---|
| GPU 计算（token 步忙 1235 s 减去下一行） | 约 967 s | 50% | `idle_split`、`bcast_wait` |
| 末块步之后等末级回传采样 token（主机 − GPU 跨度） | 268 s | 14% | `bcast_wait`：367 步，均 0.73 s |
| 有空步隔开的空闲：有请求在加载 | 248 s | 13% | `cmp_samestep` [3] |
| 有空步隔开的空闲：队列空 / 其它 / 分配失败 | 113 / 73 / 43 s | 12% | 同上 |
| 背靠背空等主线程 | 83 s | 4% | `gap_split`：`schedule()` 55、`update_from_output` 17、派活 10 s |
| 未归类 | 约 147 s | 8% | |

**方向（按收益 / 代价排序）：**

1. **去掉 P 上不需要的采样 token 回传（`PLAN_p_pipeline_mainthread_20261104.md` §3.2 A1 / A2，从未实施；A1 的执行计划见 `PLAN_p_sync_and_load_idle_20261105.md`）。** 上限 268 s（14%），
   直接缩短末块步之后那一步。A1 只改配置：P 加 `--no-async-scheduling`（收发两端都在 `use_async_scheduling` 里，PP=2 时并发批数不变；
   代价是末级每步末尾把采样 token 同步拷回 CPU），需要给 `start_3m.sh` 加只作用于 P 的参数入口。交接、提前安装、晚查、前瞻都只在异步
   调度下测过，先 L1（答案、与 HBM 命中逐 token 一致）再 AgentX 对照 k2g。若 A1 在末级引入新空闲，做 A2（按请求是否还需要下一个 token
   决定是否回传，开关 `UNIFIED_KV_PP_SKIP_UNNEEDED_SAMPLED_BCAST`）。
   **结果（2026-11-05，`runs3m/q15_psync_1105/a1_m3_p64`，详见 `PLAN_p_sync_and_load_idle_20261105.md` §7.5）：** 回传等待 268 → 0 s、
   吞吐 +1.2%、TTFT 22.6 → 19.0 s、B 新增空闲 154 s，性能判据达标；但 3 个请求因 C4A 置换在 1-token 末块上缺 warm 候选而出错。
   修复后（新树 `headrb1_keys2fc`）重跑 `runs3m/q16_psync_fc_1105/a1fc_m3_p64`：正确性全 0、吞吐 245.3 tok/s、TTFT 17.9 s，
   **已采纳**，四台 `common.env` 加 `UKV_P_EXTRA_ARGS=--no-async-scheduling`（同文件 §7.8）。
2. **缩短加载路径（"加载中"空闲 248 s，13%；分析计划见 `PLAN_p_sync_and_load_idle_20261105.md`）。** 准入 → 首算均 6.06 s、准入 → 得知 4.29 s，而 store 读本身只有 0.37 s（窗口 0.91 s）：
   大部分是步边界——加载命令随准入那一步的元数据到 worker、在该步执行时才发起，完成要等该步的输出才被调度器得知（token 步间隔约 2.95 s）。
   先加逐加载的时间线诊断（准入 / worker 发起 / 读完 / 得知 / 提升 / 首算）把 6 s 拆开；再考虑：(a) 准入后立即经 `collective_rpc`
   把加载命令推给 worker（同提前安装 `_flush_pending_peer_fetch_installs` 的做法），不等下一步；(b) 只剩加载时缩短空步的等待
   （`UNIFIED_KV_EMPTY_STEP_LOAD_WAIT_MS`，默认 500）；(c) 前瞻步数 2 → 3。
   **拆解结果（2026-11-05，`diag_why/load_idle.py`，详见 `PLAN_p_sync_and_load_idle_20261105.md` §7.4、§7.6）：** k2g 的 248 s 中派发等待
   25%、回到调度器 24%、等调度 15%、读取 14%、等报告 12%；主线程忙占 54%。加载命令在 worker 的 `get_finished()`（前向之后）才发起，
   token 步准入时第 1 级要晚约 3.4 s；得知与再调度受 `update_from_output()` / `schedule()` 主线程耗时支配。A1 上结构相同。
3. **P 的 KV 容量（分配失败 43 s）。** `census_mean` 中已结束、等 D 取页的 C4A 页占 P 池 45%；看这部分的持有时长能否缩短（warm release
   提前），收益上限小，排后。
4. **主线程剩余（83 s，4%）。** `schedule()` 每次约 7 次主动切换、合计 17–27 s 的锁等待（py-spy `--gil --idle` 或给锁计时找出是哪把）；
   第 0、1 代 GC 约 38 s / 整次运行且回收 0 个对象（试调大阈值）；交接导出钉块 88 ms / 步、C4A 置换 59 ms / 步。K6 第二批的交接整体推迟
   要付 TTFT，不建议。
5. **D 侧（吞吐的主杠杆）。** ITL 98 ms、batch 29；按 `PLAN_m3_decode_opt_20261104.md` §2 的 W10（提高驻留比例，只改配置）、W4、W2
   推进（该计划在另一个工作树里由别的会话执行，改动前先对齐）。

## 8. 已完成项的原设计（K1–K5、K2b、K6 第一批，2026-11-05 完成）

以下是实施前的设计原文，保留作对照；行号指基线树 `trees/headrb1_prefetch2`（见 5.1）。实际实现与这里的差异见 7.1.1 的表
（K4 第 1 条实测更慢未采用；K3 / K4 另加了 `BlockHashListWithBlockSize` 步长切片与窗口组 `reachable_block_mask` 改写；
K5 没有可按块合并的重复扫描，未做批量），离线与线上结果见 7.1.3、7.1.5。

### K1：worker 输出合并不排序、不反复建集合（约 0.35 s / 步）（已完成）

- **改哪里。** `vllm/v1/unified_kv/warm_metadata.py` `UnifiedKVWarmPageWorkerMetadata.aggregate`（180–267）：
  `swapped_blocks` 改为拼接 `self.swapped_blocks + other.swapped_blocks`（元组拼接，O(n)，不去重、不排序）。
  `c4a_permutations`（同样是 set + sorted）条目很少，可不动。
- **worker 侧顺带去掉排序。** `nixl/base_worker.py` `_swapped_slot_groups`（3179–3210）最后的
  `tuple(sorted(mapped))` 改为 `tuple(mapped)`（worker 产出元数据也在它的输出路径上）。
- **为何结果不变。** 唯一消费者是 `nixl/base_scheduler.py` `update_connector_worker_meta`（1127–1134）：
  `self._pending_unified_kv_swapped_blocks.update(worker_meta.swapped_blocks)`，结果是集合，与顺序和重复无关；
  `take_unified_kv_swapped_blocks`（1208–1214）原样交给驱逐。先 `grep -rn swapped_blocks vllm/` 确认没有其它
  依赖顺序或去重的读者。
- **测试。** `tests/v1/unified_kv/test_warm_metadata.py` 里若有断言"合并后已排序 / 已去重"，改为按集合比较；新增：
  随机 8 份元数据，以任意顺序两两合并后，`set(swapped_blocks)` 与旧实现完全相同；`swapped_ring_overflowed`、
  `releases`、`candidates`、`archive_events` 不受影响。
- **可选（先量再做）：** 传输编码改为打包的整数数组（`group << 32 | block`），减少 pickle / unpickle；以及每阶段只让
  一个 TP rank 上报（需先确认同阶段各 rank 的槽位确实相同，语义上"任一 rank 上报即驱逐"必须保留，故默认不做）。

### K2：按块批量驱逐写回覆盖槽位的键（约 0.49 s / 步）（已完成）

- **现状。** `scheduler.py` `_apply_unified_kv_swapped_block_evictions`（3795–3827）→ `kv_cache_manager.py`
  `evict_block_keys`（595）→ `kv_cache_coordinator.py` `evict_block_keys`（1097–1112）逐槽调用
  `block_pool.py` `evict_block_group_keys(block_id, group_id)`（794–822）：每槽把块上全部键（主键 + extras，最多 15 个）
  各 `get_group_id` 一次，再逐个 `contain`、`_detach_block_key`。
- **改法。**
  1. `KVCacheCoordinator.evict_block_keys`：保留逐槽的范围校验（`IndexError` 语义不变），按
     `(id(pool), block_id)` 分组，收集该块要驱逐的组集合；每块调用一次新方法
     `BlockPool.evict_block_groups_keys(block_id, group_ids) -> int`。
  2. 新方法：块上没有任何键（`block.block_hash is None` 且 `block_id not in cached_block_hashes_by_block`）直接返回 0；
     否则把组号编码成 4 字节后缀集合 `{g.to_bytes(4, "big") for g in group_ids}`，一次扫描块上的键，用 `key[-4:]`
     判断是否属于要驱逐的组（与 `get_group_id` 的编码一致：`make_block_hash_with_group_id` 追加 4 字节大端组号），
     再按原逻辑 `contain` 判活、`_detach_block_key`、`metrics_collector.on_block_evicted`、`_emit_block_removed_events`。
  3. 返回值：原实现按槽累加"该槽是否驱逐了活键"；新实现按组统计后求和，保证与原返回值相同（只用于 debug 日志，
     但测试里要比对）。
  4. `evict_block_group_keys` 保留（其它调用方 / 测试在用），可改为调用新方法。
- **为何结果不变。** 被摘除的键集合 = 原实现逐槽摘除的并集（同一块不同组的键互不相交，同一槽重复只摘一次与原来
  "第二次扫描时已不存在"等价）。`_detach_block_key` 在摘主键时用 `extras.pop()` 提升任意一个附加键为主键，原实现
  本来就不确定，故只比较键集合（0 节第 2 条）。`on_block_evicted` 原来只在"本槽摘过键且块已无主键"时调用；摘主键时
  `_detach_block_key` 会把附加键提升为主键，所以"无主键"等价于"块上已无键"，每块至多一次（摘掉最后一个键的那个槽）。
  批量后在"本块摘过键且块已无键"时调用一次，次数相同——测试中要比对。
- **先量再做。** 用诊断钩子（§3 的 `diag_keys`）统计每步：槽位数、不同块数、真正摘掉的活键数、耗时。若大部分槽位落在"无键块"上，
  第 2 步的提前返回就是大头；若同块多组很常见（C4A 共享块的 15 层同步写回），分组扫描是大头。
- **测试。** `tests/v1/core/test_block_pool_namespaces.py`、`tests/v1/unified_kv/test_pipeline_parallel.py` 里已有
  `evict_block_group_keys` / `evict_block_keys` 的用例须全过。新增等价性测试：构造带命名空间与共享块的 BlockPool
  （每块挂 1–15 个不同组的键，部分键另有同哈希的其它块），随机槽位列表（含重复、含无键块、含不存在的组），分别用
  旧逐槽算法（把原函数体拷进测试作为参照）与新算法处理两份深拷贝的状态，比较：`cached_block_hash_to_block`
  的完整映射、每块的键集合、`cached_block_count`、返回值、`on_block_evicted` 调用次数。

### K3：`cache_full_blocks` 与相关路径去掉 `get_group_id`（约 40–50 ms / 步）（已完成）

- **改哪里。** `block_pool.py` `cache_full_blocks`（391–）中：
  `get_group_id(blk.block_hash) != get_group_id(block_hash_with_group_id)`（474–476）改为比较 4 字节后缀
  `blk.block_hash[-4:] != group_suffix`，`group_suffix = kv_cache_group_id.to_bytes(4, "big")` 在循环外算一次；
  `make_block_hash_with_group_id(block_hash, kv_cache_group_id)` 在循环内可改为 `block_hash + group_suffix`
  （与原函数逐字节相同）。
- 同类改动：`kv_cache_coordinator.py` `restore_block_keys`（1114–1157）、`pin_export_blocks`（1159–1258）中逐页的
  `make_block_hash_with_group_id`；`block_pool.py` `swap_block_keys` / `relocate_block_keys`（743–870）中若有
  `get_group_id` 判断同理。
- **测试。** 已有 block pool / prefix caching 测试全过；新增"同组部分块 → 满块提升"与"共享块多组登记"两种情形下，
  新旧实现登记后的键映射逐项相同。

### K4：交接导出钉块提速（约 0.12–0.17 s / 结束请求）（已完成）

- **改哪里。** `kv_cache_coordinator.py` `pin_export_blocks`（1159–1258），以及 store 侧
  `mooncake/store/scheduler.py` `_queue_export`（`tail_mask`、`resolve_export_masks`）。
- **改法（逐项，结果不变）。**
  1. `own = Counter(id(block) for row in rows for block in row if not block.is_null)` 改为 C 层构造：先
     `Counter(map(id, chain.from_iterable(rows)))`，再减去各池 null block 的计数（null block 是每池同一个对象）。
  2. 有掩码的组只遍历选中页：把掩码转成下标列表（`[i for i, m in enumerate(mask) if m]`，或在 `tail_mask` 一侧直接
     产出稀疏下标），不再把约 2.5 万页逐个走一遍再 `continue`。
  3. 同块大小的组共用一次 `BlockHashListWithBlockSize` 取出的哈希列表（15 个 C4A 组共用），组后缀在循环外算好。
  4. `stable(block)` 对同一物理块只算一次（缓存到 dict）。
- **为何结果不变。** 只改变遍历方式与中间结构，返回的 `(block_ids, pins, relocated)` 与 `_export_pins` 增量须完全相同；
  遍历顺序影响 `chosen.setdefault` 的插入顺序，`pins` 列表顺序若被下游依赖（`release_export_blocks` 只做计数，不依赖），
  测试中按集合比较并说明。
- **测试。** 随机构造请求的多组块表（含共享块、被其它请求共享导致不 stable 的块、键挂在别的块上需 relocate 的页、
  `allow_missing` 两种），新旧实现输出逐项相同；`tests/v1/kv_connector/unit/test_mooncake_store_export.py` 全过。

### K5：C4A 置换结算的键交换（约 0.1 s / 结束请求）（已完成）

- `kv_cache_coordinator.py` `permute_unified_kv_pages`（1008–）→ `block_pool.py` `swap_block_keys`（824–）/
  `relocate_block_keys`（743–765）。先读懂再定：多半是逐 (组, 页) 的 Python 循环，按 K3 的后缀比较与按块批量处理。
  测试同 K2 的等价性比较方式；`tests/v1/unified_kv/test_c4a_permutation*.py` 全过。

### 第二轮（K2b、K6 第一批，2026-11-05 完成）

以下是第二轮实施前写在 §2 的设计原文；实现与这里的差异见 7.1.6 的两张表（K2b 的索引存键而不是计数；K6 的 `frees` 只推迟归还块、
被记下的引用按"已用完的持有者"计入四处判断；`promote_keys` 释放前先登记），结果见 7.1.8–7.1.10。

#### K2b：按 (块, 组) 的键索引，让"该组在此块上无键"的槽位 O(1) 跳过（新增，2026-11-05）

- **为什么要做。** K2 上线后驱逐仍 341 ms / token 步（7.1.5）。线上形状：每次约 7.3 万槽位、1.8 万块，每块约 4 个槽位，
  块上挂着约 30 个键（两级共 30 个 C4A 组），但只有 9.5% 的槽位摘到活键。K2 每块仍要把全部键扫一遍才知道目标组有没有键，
  开销正比于"块上的键数"而不是"要摘的键数"。
- **改哪里。** `block_pool.py`：
  1. `BlockPool` 新增 `key_groups_by_block: dict[int, dict[bytes, int]]`：块号 → {4 字节组后缀: 该块上记录的本组键数}，
     "记录的键"指主键 + `cached_block_hashes_by_block` 里的附加键，与驱逐所扫描的集合完全相同。命名空间池各有一份。
  2. 维护点（按 2026-11-05 的审计，块上键集合只在这些地方变化）：`_insert_block_hash`（真正新记录时 +1）、
     `_remove_cached_block_hashes`（整块删除该项）、`_detach_block_key`（−1，到 0 删组，组空删块）、`evict_block_groups_keys`
     （按摘掉的键 −1）、`swap_block_keys` 快速路径（两键同组时不变；不同组时两块各 −1 / +1）、`reset_prefix_cache`（清空）；
     `relocate_block_keys` 经由 detach / insert 自动维护。`simple_kv_offload` 的 CPU 块不走 `BlockPool` 的键记录，不受影响。
  3. `evict_block_groups_keys`：先查索引，目标组都不在该块上直接返回 0，再按 K2 的方式只处理有键的组。
  4. `kv_cache_coordinator.py` `evict_block_keys`：分组前逐槽查一次索引（每组的后缀预先算好），不在索引里的槽位不进分组；
     越界校验与 `IndexError` 语义同 K2。
- **为何结果不变。** 索引是"块上记录的键"按组计数的精确镜像。只有当原实现会发现"该块上本组键为空"（不摘键、
  不触发 `on_block_evicted`、不发事件、返回 False）时才跳过，其余槽位走与 K2 相同的代码。
- **防漂移。** 开关 `UNIFIED_KV_KEY_INDEX_CHECK=1`（默认关）：每次驱逐时对涉及的块（含被跳过的槽位所在块）按块上的键重算索引项并比对；
  不一致时打 error 日志并对该次调用退回不用索引的全扫描，保证结果仍正确。L1 中打开，要求 0 次不一致。
- **测试。**
  1. 索引不变式的性质测试：根池 + 命名空间、多组共享块，随机序列覆盖全部改键入口（`cache_full_blocks` 含同组提升、`cache_partial_block`、
     `evict_block_groups_keys` / `evict_block_keys`、`relocate_block_keys`、`swap_block_keys`、`get_new_blocks` 触发的
     `_maybe_evict_cached_block`、`uncache_if_duplicate`、`evict_blocks`、`evict_all_cached_blocks`、`reset_prefix_cache`），
     每步后索引必须等于按块重算的结果。
  2. K2 的等价性测试（原逐槽实现为参照）照样全过；`test_c4a_permutation_equivalence.py` 全过（覆盖交换 / 迁移）。
  3. 离线微基准按线上形状（7.3 万槽、1.8 万块、每块约 30 键、9.5% 活键）比较 K2 与 K2b，结果逐项相同。
- **预期。** 本机该形状下驱逐约 120 → 35 ms；线上 341 ms / 步降到约 100 ms / 步（不含重尾停顿）。索引项数约等于
  "有键的 (块, 组) 对"，P 上估计不超过 50 万，内存几十 MB；每次登记 / 摘除键多一次 dict 操作。

#### K6 第一批（原 §2 K6，必做，结构性）：派活后再做的非关键工作（2026-11-05 由选做改为必做）

原定"只在 K1–K5 之后主线程仍是瓶颈时做"，现在条件已成立：`update_from_output()` 仍 0.76–0.96 s / 步（7.1.5）。
涉及 `scheduler.py` 与 `core.py`，改动前先读 `PLAN_p_pipeline_mainthread_20261104.md` §3.1 B2。

- **原理与前提。** `step_with_batch_queue` 每轮是 `schedule(N+1)` → 派活 → 阻塞等 step N 输出 → `update_from_output(N)`，
  下一轮再 `schedule(N+2)`。`update_from_output(N)` 与 `schedule(N+2)` 都夹在"N 的输出到达"和"N+2 派活"之间，GPU 在这段空等。
  把不影响 N+2 内容的工作挪到"N+2 派活之后、阻塞等 N+1 输出之前"执行，就和 GPU 计算重叠了。前提是主线程有空闲可填：
  k1 窗口内 `schedule()` + `update_from_output()` 合计 871 s / 1800 s（48%，L5 为 46%），每调度步约 2.2 s，有余量。
  推迟只在**同一线程**内重排，不放到后台 Python 线程（纯 Python 记账在后台线程不会并行，只会和主线程抢 GIL）。
- **机制。** `Scheduler` 增加"派活后队列"：推迟项入队时记下它的截止点；`EngineCore.step_with_batch_queue` 在
  `execute_model(..., non_block=True)`（及 `sample_tokens`）发出之后、`future.result()` 之前调用 `scheduler.run_post_dispatch_work()`；
  `schedule()` 入口先把已过截止点、还没执行的推迟项执行掉，保证任何推迟项都不会晚于它的截止点。开关
  `UNIFIED_KV_POST_DISPATCH`（逗号分隔，默认空 = 全部不推迟），逐项可关。
- **第一批（低风险，只影响将来的前缀命中或空闲块到位的时刻）：**

| 项 | 现在在哪 | 推迟到 | 约束 | 线上量级 |
|---|---|---|---|---|
| `promote_keys`：加载完成的请求提升时登记键 | `schedule()` 里 `_update_waiting_for_remote_kv` → `cache_blocks` | 本轮派活后 | 只推迟登记键，请求照常调度；须在下一次 `schedule()` 前完成；同一步内其它请求暂时命中不到这些键 | 约 50–80 ms / 步 |
| `restore_keys`：APC 恢复登记键及随后的定型导出钉块 | `schedule()` 入口 `advance_unified_kv_archives` → `restore_block_keys`，及 `take_unified_kv_finalized_prefixes` → `on_unified_kv_finalized` | 本轮派活后 | 恢复登记与定型导出钉块必须一起推迟且保持先后；钉块须在处理该请求 D 端终止通知的那次 `update_from_output` 之前完成（终止通知后块会被释放） | 约 42 ms / 步 + 钉块 |
| `frees`：加载 / 交接完成后的块释放、warm release | `update_from_output()` 里 `_update_from_kv_xfer_finished` 的释放部分、`_apply_unified_kv_warm_releases` | 下一轮派活后 | 只推迟释放；"加载完成、可调度"的标记仍立即生效（否则首算晚一步）；`update_connector_worker_meta` 不推迟（驱逐要用它带来的槽位）；空闲块晚一次调度到位，准入可能少，需看吞吐 | 约 60–80 ms / 步 |

- **测试。** 单测：派活后队列的执行顺序与截止点（构造"推迟项未执行就进入 `schedule()`"的情形，必须先执行）；每一项开 / 关两种下，
  经过同样输入序列后块池键集合、空闲块集合、请求状态最终一致（时序不同、终态相同）；`step_with_batch_queue` 的调用点用假 executor
  验证"派活 → 推迟项 → 等输出"的顺序。回归同 5.3；L1 打开全部第一批开关。
