# 计划：PP2 下启用 producer C4A 页置换，并与提前安装兼容（2026-11-03）

动机见 `PLAN_early_peer_fetch_install_20261103.md` 第 10 节：e1 之后 TTFT 仍是模式 2 的
5 倍，P 块池的 48.6% 被 D 正在 decode 的请求的冷页占着。

---

## 0. 一句话

一个 bundle 块装着所有 C4A 层的同一页，要等每一层都释放才回收；各层独立挑 40% 的页
交给 D，所以几乎没有块能回收。已有的"发布前置换"把每层的冷页集中到前段块、warm 页
集中到后段块，让 warm release 整块回收约 40%，但它在流水线并行下自动关闭。本计划让
每一级只置换自己的层、按 (pp, tp) 校验，并让 worker 同步改写提前安装的页表行。

---

## 1. 背景：测量结论

| 项 | 数值 | 来源 |
|---|---|---|
| D 正在 decode 的请求在 P 上的块（窗口平均） | 48.6% 块池，24.8 个请求，每请求约 1577 块 | e1 普查（`diag_why/census_mean.py`） |
| 每请求 C4A 页数 | 约 101K token ÷ 64 ≈ 1586 | e1 `analyze_why.txt` [5] |
| 即 P 保留的 C4A 比例 | ≈ 100%（驻留比例 0.4 本应只留 60%） | 上两行 |
| 空闲带哈希（前缀缓存） | 8.3% ≈ 6700 块，不到一个 98K 前缀（约 1.1 万块） | e1 普查 |
| 单级部署上置换的效果 | 每请求持有 −33~−39%（12K/32K/44K） | `PLAN_producer_c4a_prefill_permutation.md` "容量"表 |
| 关闭 bundle 换按层分池 | 可回收 40%，但 P 总块数 264,763 → 93,933 | 同上 §1.2；不可取 |

置换关闭的原因（`c4a_permutation.producer_c4a_permutation_active`）：worker 用 TP
all-gather 重建调度器按 rank 拼接的 top-k，PP 下覆盖不了另一级的层。

---

## 2. 原理与不变量

一个块号在 PP 下跨所有级（每级各存自己那些层的槽位），所以回收条件仍是"30 层都释放"，
置换必须按全部 30 层规划（`freed_from = h + max_L C_L`）。但每层的对换只取决于该层自己的
warm 集合，因此每一级可以只用本级 TP 组的 top-k 算出本级 15 层的对换，结果与调度器的
全局规划在这些层上逐项相同。

- **P1**：每一级只搬本级层的字节；调度器按全局规划改写块表与前缀缓存 key（现状）。
- **P2**：每个 (pp, tp) worker 报告本级层子集上的 digest；调度器对每个 rank 用该级的层子集
  重算 digest 比对，且各级层子集的并集必须等于全部 partial 层；任何不一致按现状 fail closed。
- **P3**（与提前安装兼容）：提前安装的行在最后分块那一步开始时写入 worker 的页表副本，
  置换在同一步前向之后发生。worker 置换字节的同时按同一组对换改写本级 C4A 组的行；调度器
  验证通过后对提前登记的行施加同一规划，交接比对仍成立。编号此时尚未发出，D 不可能已绑定。

---

## 3. 设计依据的代码事实

| 事实 | 位置 |
|---|---|
| worker 的 `kv_cache_config` 只列本级层，`build_producer_layer_geometry` 得到的 partial 层即本级层；组号与全局一致（按全局组投影） | `kv_cache_utils.get_kv_cache_configs`（`projected_groups_per_worker`、`layer_pp_ranks`） |
| 调度器的 `kv_cache_config` 合并了所有级的层名，并带 `layer_pp_ranks` | `kv_cache_utils.generate_scheduler_kv_cache_config` |
| worker 元数据按全局 rank 顺序聚合，某层的 top-k 按该级 TP rank 顺序拼接，与该级 TP all-gather 顺序一致 | `KVOutputAggregator.aggregate`、`UnifiedKVWarmPageWorkerMetadata.aggregate` |
| 置换在 `build_connector_worker_meta` 中、前向之后执行，并在返回前同步 | `base_worker._apply_unified_kv_c4a_permutations` |
| 调度器侧镜像与级无关：对所有 bundled 组按规划交换行与 key | `KVCacheCoordinator.permute_unified_kv_pages` |
| 报告目前是 `(request, epoch, tp_rank, digest)`，调度器期望 `range(tp_size)`、比对全规划 digest | `base_scheduler.plan_unified_kv_producer_layout` |
| 每级 worker 的引擎内 rank：`pp_rank * tp_size + tp_rank` | `base_worker.unified_kv_worker_rank` |
| 守恒池下页表行只在 D 绑定时装入拷贝引擎；置换要求守恒池 | `peer_fetch_negotiation.apply_page_table_updates`、`config.producer_c4a_permutation_disabled_reason` |
| 检查点尾只钉滑动窗口组，不涉及 C4A，不会与同一步的置换并发读 | `KVCacheCoordinator._checkpoint_group_ids` |
| 交接导出在调度器镜像置换之后才钉块 | `Scheduler._free_request`（`_connector_finished` → `_offer_unified_kv_handoff`） |

---

## 4. 实现步骤

1. **放开 PP 限制**（`vllm/v1/unified_kv/c4a_permutation.py`）：`producer_c4a_permutation_active`
   不再因 PP 关闭（CP、投机解码仍关闭）。`config.early_peer_fetch_install_mode` 不再因置换
   开启而强制为 `0`。
2. **按层子集的 digest**：`C4APermutationPlan.digest(block_ids, layers=None)`；只对给定层
   哈希，`None` 为全部层。本级规划的 digest 与全局规划在本级层上的 digest 相同。
3. **worker**（`nixl/base_worker.py`）：报告引擎内 rank；spec 带有 `prefill_request_id` 时，
   字节交换成功后调用 `PeerFetchNegotiator.permute_page_table_rows`（新）改写本级 C4A 组的
   行，失败则不报 digest。
4. **spec 带编号**（`C4APermuteSpec.prefill_request_id`，默认 0）：调度器先登记提前安装、
   再排置换；`queue_unified_kv_c4a_permute` 在该请求有提前安装记录时填入编号。
5. **调度器校验**（`nixl/base_scheduler.py::plan_unified_kv_producer_layout`）：期望 rank 为
   `range(pp * tp)`，第 r 个 rank 属于第 `r // tp` 级，用 `layer_pp_ranks` 求该级的 partial 层
   子集比对；各级子集并集须等于全部 partial 层。PP=1 时与现状等价。
6. **提前登记的行**：校验通过且 spec 编号与提前安装记录一致时，对记录的行施加规划
   （C4A 组按对换交换位置），交接时的比对逻辑不变。
7. **解除与交接导出的互斥**（实现时发现，`config.py` 原先 fail-closed："The permutation
   moves prompt bytes after the final prefill chunk, under a handoff export's reads"）。
   模式 3 依赖交接导出，必须同时开启。按现在的时序二者不冲突：
   - worker 在最后分块那一步前向之后搬完字节并同步，之后这一步的输出才带出交接；
   - 调度器在 `_connector_finished` 里先镜像置换（`_settle_unified_kv_c4a_permutation`），
     `_offer_unified_kv_handoff` 之后才按镜像后的块表钉页；
   - 守恒池 + producer APC 下 `require_free_cache_hits` 为真，被请求持有的块不能被别的请求
     命中，所以置换窗口内没有其他读者；检查点尾只钉滑动窗口组。
   唯一真正不兼容的是 store 按整帧（一个块的全部层槽位）寻址：置换后一个块里各层是不同的
   页。改为在 Mooncake store worker 注册时检查：置换开启而无法按层切片寻址则启动失败。
   e1 的日志为 `addressing=layer slices`。

---

## 5. 验证

### 5.1 单元测试

- 本级规划与全局规划在本级层上的对换、digest 相同。
- 调度器：PP2 下按 (pp, tp) 收齐 digest 通过；缺一个 rank、某级 digest 不符、层子集不覆盖都
  fail closed；PP=1 行为不变。
- worker：报告引擎内 rank；带编号时页表行按对换改写，行缺失时不报 digest。
- 提前安装：置换后交接比对为 `same`/`trimmed`，不走兜底。
- 门控：PP2 下置换开启；置换开启时提前安装模式不被强制关闭。
- 现有 `test_c4a_permutation*.py`、`test_early_peer_fetch_install.py`、5.1 所列套件通过。

### 5.2 远端

丙对，配置同 e1（开关 `UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1`）加
`UNIFIED_KV_PRODUCER_C4A_PERMUTE=1`：

1. 冒烟（smoke_3m）与乙对贪心正确率（greedy_3m，开 `UNIFIED_KV_PERMUTE_VERIFY=1`）。
2. AgentX p64 1800 s（e2）。通过条件：置换 `mismatches=0`；提前安装 `mismatches=0`、
   `fallback_flushes=0`；`UKV_FAULT`、闸门超时、shutdown 前 Traceback 为 0。
3. 对照 e1 报告：普查中"只剩 C4A"每请求块数（预期约 0.6 × 页数）与块池占比、空闲带哈希、
   P 本地命中、TTFT、吞吐、按批分布重新加权的 ITL。

---

## 6. 风险与回滚

- 开关默认关闭（`UNIFIED_KV_PRODUCER_C4A_PERMUTE=0`），回滚即关闭。
- 置换开启时 bundle 分配器按层安装前缀命中（`external_hits=True`），这条路径此前只在单级
  部署上运行过；e2 的正确性检查覆盖它。
- 预期 P 上冷页占比从约 48.6% 降到约 30%，空闲带哈希的块约增加到 2 万，仍只够约两个前缀；
  这一步是必要条件，不一定足以接近模式 2。P 变快后 D 的批会继续变大（正反馈）。
- 调度器侧置换（含 APC key 迁移）每请求约 5 ms，在引擎主线程上；按 e1 的交接速率可忽略。
- 不开 producer APC 的 producer 上 `require_free_cache_hits` 为假，别的请求可能在置换窗口内
  命中正在置换的块（单级部署同样存在，窗口为一步；PP2 下约两步）。本次部署不涉及，未处理。

---

## 7. 产物

- 补丁在工作区实现（未提交）：`c4a_permutation.py`、`early_install.py`、`config.py`、
  `nixl/base_scheduler.py`、`nixl/base_worker.py`、`nixl/peer_fetch_negotiation.py`、
  `mooncake/store/worker.py`、`core/sched/scheduler.py`；测试 `test_c4a_permutation.py`、
  `test_early_peer_fetch_install.py`、`test_config.py`。
- 六台机器新树 `trees/headrb1_permpp`（基于 `headrb1_earlyinstall`），`.py` 汇总哈希
  `02e8d1c6255bc72ff1204834fd90a595`；`headrb1_earlyinstall`（`0896f0cc…`）与
  `headrb1_leakfix`（`64312588…`）未变。
- 运行目录：丙对 `runs3m/q7_permpp_1103/e2_m3_p64`（`analyze_early.txt`、
  `analyze_engine.txt`、`analyze_why.txt`、`diag_b`），乙对 `runs3m/q7g_greedy_1103/`。

---

## 8. 结果（2026-11-03 下午）

### 8.1 正确性

- 单元测试：新增 PP2 用例（每级只搬本级层、按级 digest、缺 rank / 错级 fail closed、门控、
  worker 与调度器同步改写提前安装的行、行缺失时 fail closed、negotiator 只改未绑定的行）全部
  通过；`tests/v1/unified_kv`、connector、scheduler 三组回归在开关 0/1 下失败集合与上午
  相同，另有 3 项 `test_archive_scheduler.py::test_real_workers_*` 新失败，原因是工作区里
  他人新改的 `pull_worker.py`（`_pending_warm_posts`），与本补丁无关。
- e2（AgentX p64，开关 `EARLY_PEER_FETCH_INSTALL=1`、`PRODUCER_C4A_PERMUTE=1`）：置换
  `requests=512 mismatches=0 discarded=0`，warm release 整块回收 305,995 块（每请求约 600，
  即私有页的 40%）；提前安装 `mismatches=0 fallback_flushes=0`；`UKV_FAULT`、闸门超时、
  shutdown 前 Traceback 均为 0；"live consumer" 仍为每次交接 A 机 8 条、B 机 4 条；冒烟通过。
- 乙对贪心（开 `UNIFIED_KV_PERMUTE_VERIFY=1`，提前安装 1 与 0 各一次）：全部调用正确率 1.0，
  store 命中 42496/42499，无置换校验失败。
- e2 有 1 个请求返回 500：代理向 P 发请求时连接层 `httpx.ReadError`，P 的日志里没有这个
  请求号（正常请求的号在 P 日志里出现 7 次），即 P 没有收到它，与本补丁无关。

### 8.2 效果（e1 → e2，同一对机器、同一配置，只多置换）

| 指标 | e1 | e2 | 模式 2（a2） |
|---|---|---|---|
| decode 中的请求在 P 上每请求块数 | 1577 | 1078（−32%） | — |
| 其占 P 块池 / 请求数 | 48.6% / 24.8 | 38.6% / 28.8 | — |
| 空闲带哈希（前缀缓存） | 8.3% | 13.2% | — |
| P 本地命中 / 查询 | 1.3% | 2.5% | 87% |
| P 两级都在跑 | 48% | 51% | — |
| 排队到被调度循环看到 | 29.6 s | 15.5 s | — |
| TTFT 均值 / p90 | 64.1 / 110.4 s | 49.9 / 85.7 s | 11.6 / 27.3 s |
| 输出吞吐 / 完成请求 | 200.0 tok/s / 462 | 209.4 / 490 | 336.2 / 785 |
| D 平均在跑 / D KV 均值（峰值） | 21.3 / 0.52（0.71） | 24.1 / 0.60（0.88） | 26.9 / 0.49 |
| ITL / 按 b2 批分布重新加权 | 90.1 / 72.0 ms | 96.0 / 72.7 ms | 68.5 / 53.5 ms |
| 交接 → P 响应发出 | 0.35 s | 0.58 s | — |

- 置换按预期把每请求在 P 上的持有降了约三分之一，TTFT 再降 22%。但腾出的显存一部分被
  更多同时 decode 的请求（24.8 → 28.8）重新占用，前缀缓存只到 13.2%，本地命中仍约 2.5%；
  每轮仍要从 store 加载约 10 万 token（准入 → 调度器得知约 9.3 s）。
- ITL 的上升仍全部来自批变大（重新加权后 72.7 ms，与 b2 的 72.3 ms 相同）。

### 8.3 下一步候选

1. 置换开启后，warm 比例越高 P 上整块回收越多（回收量约等于各层 warm 比例的最小值），
   提高 `UNIFIED_KV_RESIDENT_PAGE_RATIO` 才第一次真正把显存从 P 挪到 D。代价是 D 的 KV：e2
   中 D 均值 0.60、峰值 0.88，空间有限，可先试 0.5。
2. store 加载的控制面往返（约 9.3 s，读本身约 0.35 s）。
