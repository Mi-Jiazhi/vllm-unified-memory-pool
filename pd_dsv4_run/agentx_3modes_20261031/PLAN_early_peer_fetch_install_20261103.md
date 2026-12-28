# 计划：交接页表提前安装，去掉引擎主线程上的同步 worker 调用（2026-11-03）

本文档给出实现与验证计划。动机来自 2026-11-02 在丙对上的两次逐请求打点运行
（`runs3m/q5_why_1102/b1_m3_p64`、`b2_m3_p64`），第 1 节汇总其中与本计划相关的测量结论。

---

## 0. 一句话

调度器在排出某请求最后一个 prefill 分块的那一步，就把它的编号和页表行放进这一步的
连接器元数据；worker 在执行这一步之前应用它，而编号要等这一步的结果回到调度器、触发
交接之后才会发给 D。"先装好、再暴露编号"由数据依赖保证，不再需要交接后那次阻塞引擎
主线程 2–3 秒的同步 `collective_rpc`。

---

## 1. 背景：测量结论

### 1.1 稳态下 P 的流水线大部分时间只有一级在跑

b2 正式窗口（1,943 s）：P 两级流水线都在跑 30%，只有一级 61%，空闲 8%。
模式 3 的 TTFT 101.8 s，其中请求在开始计算前平均等约 82 s。

### 1.2 引擎主线程被同步 worker 调用占住

b2 正式窗口内 EngineCore 线程的时间去向：

| 活动 | 合计 | 发生在流水线没满时 | 发生在流水线满时 |
|---|---|---|---|
| 同步调用 `apply_peer_fetch_installs_now`（352 次，中位 2.3 s，p90 3.8 s） | 750 s（39%） | 750 s | 0 |
| `update_from_output()`（673 次，中位 0.64 s） | 431 s（22%） | 431 s | 0 |
| `schedule()` | 345 s（18%） | 82 s | 263 s |
| 等批次结果 | 389 s（20%） | 67 s | 322 s |

流水线没满的时间里，引擎主线程 87% 在做前两项，只有 5% 在等计算结果。

### 1.3 这个调用为什么要 2–3 秒

- 352 次调用中 259 次在开始时，阶段 1 的 worker 正在执行一步。该步当时还剩中位
  2.32 s，调用耗时中位 2.73 s，在那一步结束后中位 0.44 s 返回。
- 调用开始时 worker 空闲的 93 次，中位 0.35 s。
- 即调用要排在 worker 正在执行的那一步后面。

### 1.4 它还推迟了 P 发给 D 的响应

402 次交接每次都触发一次该调用；从交接到调用返回（P 的输出才能离开引擎）平均
2.24 s。这部分包含在测得的"D 侧 7.16 s"（交接 → 首 token）里。

### 1.5 这个调用在做什么

模式 3 下 D 在 decode 期间按"请求编号 + 逻辑页号"远程读取 P 显存里的页，由 P 卡上
常驻的拷贝引擎执行（单独的 MPS 进程，`PeerFetchProducerHost`）。物理块位置只有 P
知道，所以交接时要把该请求的"逻辑页 → 物理块"行装进每个 worker 的页表副本，并在
需要时登记 Mooncake 交接导出的"导出保持"。数据就是 P 自己的块号
（`complete_remote_block_ids`），只是要放到拷贝引擎能用、以请求编号为键、生存期覆盖
整个 decode 的位置。代价不在表本身，而在投递方式：交接后用同步 `collective_rpc`
推送（`EngineCore._flush_pending_peer_fetch_installs`），它要排在 worker 正在执行的
步后面，引擎主线程在此期间不能调度。

---

## 2. 原理与不变量

两件事中，如果第二件（编号发给 D）在因果上依赖第一件所在那一步的执行结果，那么第一
件只要随这一步一起下发，就必然先于第二件完成，不需要额外的同步屏障。

需要保持的不变量：

- **I1**：D 拿到某请求的 `prefill_request_id` 之前，P 每个 worker 的页表副本
  （`_page_table`）里已有该请求的行。
- **I2**：该请求如果会做交接导出，在 D 对它的归属绑定被处理之前，该 worker 已登记
  导出保持；否则 D 的写回可能覆盖导出正在读取的页，导致 store 里存入错误字节。
- **I3**：注销（删除行）只在 D 用完之后发生（现状，保持不变）。

---

## 3. 设计依据的代码事实

| 事实 | 位置 |
|---|---|
| 调度器已有"本步排出了某请求最后一个 prefill 分块"的判定（`start < num_prompt_tokens <= start + num_new`、`do_remote_decode`、`max_tokens == 1`），并在 `_build_kv_connector_meta` 之前调用 | `vllm/v1/core/sched/scheduler.py` 的 `_queue_unified_kv_c4a_permutations`，`schedule()` 内第 1319 行 |
| 本步元数据在 worker 执行前向之前应用：`start_load_kv` → `_step_peer_fetch` → `negotiator.apply_page_table_updates` | `nixl/pull_worker.py` 第 440–575 行 |
| 元数据已有 `unified_kv_peer_fetch_installs`、`unified_kv_peer_fetch_export_holds` 字段，正常每步路径 `build_connector_meta` 会下发 | `nixl/metadata.py` 第 238/242 行，`nixl/base_scheduler.py` 第 891–902 行 |
| `allocate_prefill_request_id` 幂等：同一请求重复调用返回同一编号 | `nixl/base_scheduler.py` 第 520–528 行 |
| 守恒池（模式 3）下安装只写 worker 页表副本，真正装入拷贝引擎是在 D 绑定时；绑定时行不在会推迟到下一步重试 | `peer_fetch_negotiation.py` 的 `apply_page_table_updates`（owner 为空则跳过 host）与绑定路径（`rows is None ... continue`） |
| PP2 下 C4A 页重排不启用（默认关，且要求无流水线并行），最后分块排出时的块号即交接时的块号；交接时 `remove_skipped_blocks` 只影响滑动窗口组 | `vllm/v1/unified_kv/config.py` 第 310 行，`c4a_permutation.producer_c4a_permutation_active` |
| 导出闸门：`hold` 后为 EXPECTED，超时自动放行；放行后才开始的导出被拒绝（`start` 返回 False）；`forget` 可撤销 | `vllm/v1/unified_kv/export_gate.py` |
| 执行器 `collective_rpc` 支持 `non_block=True` | `vllm/v1/executor/multiproc_executor.py` 第 340 行 |
| 现在的同步推送是为修批次队列路径上的一个竞争加上的（`step_with_batch_queue` 原先缺这一调用），有测试覆盖 | `tests/v1/unified_kv/test_peer_fetch_install_flush.py` |

---

## 4. 实现步骤

新开关 `UNIFIED_KV_EARLY_PEER_FETCH_INSTALL`，取值 `0`（默认，现状）/ `shadow` /
`1`。

1. **配置**（`vllm/v1/unified_kv/config.py`）：增加开关。C4A 页重排启用时强制关闭
   本功能并记一条日志（那种情况下最后分块之后块号还会变）。
2. **调度器：在最后分块那一步登记**（`vllm/v1/core/sched/scheduler.py`）：
   - 新增 `_queue_unified_kv_early_installs(num_scheduled_tokens)`，放在
     `_queue_unified_kv_c4a_permutations` 旁、同样在 `_build_kv_connector_meta` 之前
     调用，复用同一最后分块判定。
   - 对命中的请求调用连接器新方法
     `queue_early_peer_fetch_install(req_id, block_ids=kv_cache_manager.get_block_ids(req_id), export_expected=...)`。
   - `export_expected` 与 `MooncakeStoreScheduler.on_unified_kv_handoff` 的判定一致：
     存在导出协调器，且按 lcm 块大小对齐后的 token 数 > 0。
3. **连接器调度侧**（`nixl/base_scheduler.py`，以及 `nixl/connector.py`、
   `multi_connector.py` 透传）：`queue_early_peer_fetch_install` 调用
   `allocate_prefill_request_id`（提前分配编号）和现有的
   `record_peer_fetch_page_table`（进入待安装队列）；预测要导出的同时登记导出保持；
   记下提前登记的行以便交接时比对。这些项由同一步的 `build_connector_meta` 带走。
4. **交接时比对与兜底**（`nixl/pull_scheduler.py` 的 `request_finished`，
   `scheduler.py` 的 `_offer_unified_kv_handoff`）：
   - 交接行与提前登记的一致：不再重复登记安装。
   - 不一致：按现有方式重新登记，并标记该请求走同步推送（兜底，代价同现状），计数。
   - 预测导出但实际未导出：排"撤销保持"，随下一步元数据下发，worker 端
     `gate.forget`，计数。
   - 预测不导出但实际导出：该请求的保持走同步推送兜底，计数。
   - 最后分块之后、交接之前被中止或抢占：复用 `retire_prefill_request_id` 现有的
     "撤销未发送项 / 排删除"逻辑。
5. **元数据与 worker**：`nixl/metadata.py` 增加
   `unified_kv_peer_fetch_export_hold_cancels`；`pull_worker._step_peer_fetch` 与
   `apply_page_table_updates` 处理它。
6. **引擎**（`vllm/v1/engine/core.py` 的 `_flush_pending_peer_fetch_installs`）：
   - 开关为 `1` 时，只在存在兜底项时才同步调用 `apply_peer_fetch_installs_now`。
   - `submit_handoff_exports_now` 改用
     `model_executor.collective_rpc(..., non_block=True)`；导出正确性仍由导出闸门
     保证。
   - 删除项只走每步元数据。
   - 开关为 `shadow` 时，两条路径都保留，仅做比对和计数。
7. **打点**（`diag_why`）：增加计数——提前安装数、交接行不一致数、导出预测错误数、
   兜底同步推送次数；继续记录引擎主线程各活动耗时。

---

## 5. 验证

### 5.1 单元测试

```bash
.venv/bin/python -m pytest \
  tests/v1/unified_kv/test_peer_fetch_install_flush.py \
  tests/v1/unified_kv/test_handoff_export.py \
  tests/v1/unified_kv/test_export_gate.py \
  tests/v1/unified_kv/test_peer_fetch_negotiation.py \
  tests/v1/unified_kv/test_handoff.py \
  tests/v1/kv_connector/unit/test_mooncake_store_export.py -v
pre-commit run
```

现有测试在开关 `0` 与 `1` 下都要通过。新增测试：

1. 最后分块那一步的元数据带有该请求的安装行与导出保持。
2. 行一致时，交接不再登记安装，也不触发同步 RPC。
3. 行不一致时走兜底。
4. 最后分块之后被中止或抢占：撤销保持、排删除。
5. 预测导出但实际未导出：撤销保持。
6. 批次队列路径下导出以非阻塞方式提交。
7. C4A 页重排启用的配置下本功能自动关闭。

### 5.2 影子运行

丙对，开关 `shadow`，配置同 b2（`trees/` 新树 + SM 扣减 + `diag_smcut`/`diag_census`
/`diag_why`），AgentX p64 1800 s。新旧路径同时生效，交接时比对行与导出预测。

- 通过条件：行不一致 0 次；导出预测错误如实计数。

### 5.3 正确性

- `scripts3m/smoke_3m.py` 冒烟通过。
- 贪心解码一致性：一组固定多轮提示（覆盖 Mooncake 命中、交接导出、restore），
  温度 0，开关 `0` 与 `1` 各跑一次，生成 token 逐个相同。
- 开关 `1` 的正式运行日志：`UKV_FAULT`、导出闸门 "expired before the export started"、
  Traceback 均为 0；"UKV retiring request ... live consumer" 警告计数不高于 b2 基线。

### 5.4 性能对照

开关 `1`，配置同 b2，带 `diag_why`：

| 指标 | b2 基线 | 本次 |
|---|---|---|
| 引擎主线程在 `apply_peer_fetch_installs_now` 中的时间 | 750 s | 预期只剩兜底次数 |
| P 流水线两级都在跑的时间占比 | 30% | 报告 |
| 交接 → P 响应发出 | 2.24 s | 报告 |
| D 侧（交接 → 首 token） | 7.16 s | 报告 |
| TTFT / 输出吞吐 / ITL | 101.8 s / 183.6 tok/s / 约 77 ms | 报告 |

AgentX 运行间有波动（b1 与 b2 的 TTFT 相差 1.7 s）；差异在该量级以内时加跑一次。

分析命令（丙对）：

```bash
A=/dockerdata/ukv3m/agentx_repro; R=$A/runs3m/<run>/<case>; C=$R/p64/ukv_store_p64
# B 机 worker 的加载记录先拷到 $R/diag_b
$A/../venv/bin/python $A/diag_why/analyze_why.py $C $R/diag $R/diag_b
$A/../venv/bin/python $A/diag_why/analyze_engine.py $C $R/diag
```

---

## 6. 风险与回滚

- 开关默认 `0`，回滚即改回 `0`。
- 行不一致或导出预测错误的请求退回现有同步推送：正确性不低于现状，只是这些请求
  仍慢。
- C4A 页重排启用时功能自动关闭。
- D 提前来绑定时，现有代码会推迟到下一步重试；新设计在正常路径下不会触发，5.3 会
  确认。
- 不在本计划内：`update_from_output()` 每次约 0.64 s（b2 合计 431 s），是引擎主线程
  上的第二大占用；5.4 会重新测量，另行处理。

---

## 7. 工作量与产物

- 实现 + 单元测试约 1 天；影子运行、对照运行各约 1.5 小时；贪心一致性测试约 30 分钟。
- 补丁在工作区实现，同步到远端新树 `trees/headrb1_earlyinstall`（基于
  `headrb1_leakfix`），按交接文档的做法核对六台机器上的 md5，不改动现有基线树。

---

## 8. 数据与脚本位置

| 内容 | 位置（丙对 A 机 `28.12.25.81`） |
|---|---|
| b1、b2 运行目录 | `/dockerdata/ukv3m/agentx_repro/runs3m/q5_why_1102/{b1_m3_p64,b2_m3_p64}` |
| 分析输出 | 上述目录下 `analyze_why.txt`、`analyze_engine.txt`（b2） |
| 打点 hook | `/dockerdata/ukv3m/agentx_repro/diag_why/sitecustomize.py`（b1 版本另存为 `sitecustomize.py.b1`）；B 机同路径 |
| 分析脚本 | `/dockerdata/ukv3m/agentx_repro/diag_why/analyze_why.py`、`analyze_engine.py` |
| 运行脚本 | `/dockerdata/ukv3m/agentx_repro/runs3m/q5_why_1102/queue.sh`（b1）、`queue_b2.sh`（b2） |

---

## 9. 执行结果（2026-11-03）

### 9.1 结论

开关 `1` 下引擎主线程上的同步 `apply_peer_fetch_installs_now` 从 352 次、750 s 降为
0 次（兜底 0 次）；P 两级都在跑的时间从 30% 升到 48%，TTFT 从 101.8 s 降到 64.1 s，
输出吞吐从 183.6 升到 200.0 tok/s。ITL 从 75.7 升到 90.1 ms，同期 D 上同时 decode
的请求从 15.5 增到 21.1（D 的 KV 占用 0.43 → 0.52），与交接文档 3.3 节"批越大每步
越慢"一致，属于 P 供给变快的结果，不是本改动引入的单步开销。

| 指标 | b2 基线 | s1（shadow） | e1（开关 `1`） |
|---|---|---|---|
| 引擎主线程在 `apply_peer_fetch_installs_now` 中的时间 | 750 s（352 次） | 661 s（339 次） | 0 s（0 次） |
| P 流水线两级都在跑的时间占比 | 30% | 30% | 48% |
| 交接 → P 响应发出（`analyze_early.py`） | 2.28 s | 2.13 s | 0.35 s |
| D 侧（交接 → 首 token） | 7.16 s | 7.70 s | 4.94 s |
| TTFT 均值 / p90 | 101.8 / 163.8 s | 103.2 / 176.5 s | 64.1 / 110.4 s |
| 输出吞吐 / ITL | 183.6 tok/s / 75.7 ms | 176.7 / 80.7 | 200.0 / 90.1 |
| 正式窗口内完成的请求 | 402 | 388 | 462 |

### 9.2 正确性

- 影子运行 s1：448 次交接，行不一致 0 次；导出预测错误 0 次（`export_held_unused=0`、
  `export_unpredicted=0`），丢弃 0 次。e1：512 次交接，同样全为 0，兜底同步推送 0 次。
- 两次运行中分别有 447/448、511/512 次交接的行与提前登记的行"仅在窗口组被置为
  null 块处不同"（计为 `trimmed`）。原因见 9.3 第 1 条；按全组逐项相等比对会让几乎
  全部请求走兜底。
- 冒烟（e1 的 hook，在正式负载前）：`FAILURES: []`，store 命中 21760/21821 token。
- 日志：s1、e1 的 P/D 四份日志 `UKV_FAULT`、闸门 "expired before the export started"
  均为 0，shutdown 之前无 Traceback（b2 同样只有 shutdown 期间的 Traceback）。
  "UKV retiring request ... live consumer" 在三次运行中都是每次交接恰好 A 机 8 条、
  B 机 4 条（b2 3744/1872 对 468 次交接，e1 4256/2128 对 533 次），e1 的绝对数更高
  只因完成的请求更多。
- 贪心一致性（乙对，`runs3m/q6g_greedy_1103`，开关 0 / 1 / 0 三次部署，同一树）：
  逐 token 相同这一条无法作为判据——两次开关 `0` 的部署之间在前 25–60 个字符内
  就已分叉，与 0 对 1 的分叉程度相同，说明温度 0 下本部署本身不确定。改用答案
  正确率：三次部署中 3 个会话 × 3 轮（13K–42K token 上下文中逐条列出 25 条记录、
  单条查询）及 reset 后的 store 命中（42496/42499 token），正确率全部为 1.0。
  D 在 decode 时按这些行从 P 远程读取冷页，行错则答案会错。

### 9.3 与计划的差异

1. **交接比对规则**：交接时 `remove_skipped_blocks` 会把窗口组和状态组在窗口外的
   块换成 null 块（id 0），而最后分块那一步这些块仍在使用。拷贝引擎只解析
   partial-residency 层所在的组（`ProducerLayerGeometry.partial_layers`），这些组在
   交接时不释放任何块。比对因此为：partial 组必须逐项相等；其他组只允许"交接为
   null 块"的差异（`vllm/v1/unified_kv/early_install.py` 的 `compare_early_rows`）；
   其余任何差异走兜底同步推送。不能改为"随后续步元数据补发正确行"：D 绑定之后
   再安装会覆盖写回已改过的行。
2. **撤销保持只走每步元数据**：急推送的返回值保持三元组（现有测试依赖它），
   `unified_kv_peer_fetch_export_hold_cancels` 只在 `build_connector_meta` 中下发。
3. **worker 先 forget 后 hold**：`apply_page_table_updates` 先处理撤销与删除对闸门的
   `forget`，再处理 `hold`。最后分块重跑时，同一请求可能在同一批更新里既退役旧编号
   又以新编号登记保持；闸门同时按引擎请求号索引，原顺序会留下一个永远 EXPECTED 的
   孤儿条目（新增测试 `test_retire_and_hold_again_in_one_update`）。
4. **非阻塞导出提交的错误**：`collective_rpc(non_block=True)` 的 future 无人等待时
   错误会被吞掉，引擎保存这些 future，在下一次 flush 时对已完成的调用 `result()`。
5. **影子运行后的闸门脚本有误**：`queue.sh` 里 `grep -c` 在 0 次命中时返回非零，
   `|| echo missing` 让计数变成 "0 missing"，闸门误判失败；s1 实际 0 次不一致，
   e1 用 `queue_e1.sh` 手动启动，配置相同。
6. 在 `create_scheduler()` 上构建的单元测试需要 `UNIFIED_KV_CONSERVE_POOL=0`
   （守恒池默认开启而 `UNIFIED_KV` 默认关闭，`VllmConfig` 校验失败）；这在改动前
   就如此，与本功能无关。

### 9.4 单元测试

- 新增 `tests/v1/unified_kv/test_early_peer_fetch_install.py`（33 项，覆盖 5.1 的 7 条
  及行比对、闸门 cancel/顺序、调度器钩子、配置），全部通过。
- 回归：`tests/v1/unified_kv`、`tests/v1/kv_connector/unit` 中 mooncake store / multi /
  nixl（不含依赖 ray 的 `test_nixl_connector.py`）、`tests/v1/core/test_scheduler.py`
  与 `test_single_type_kv_cache_manager.py`，以 `UNIFIED_KV_CONSERVE_POOL=0
  CUDA_VISIBLE_DEVICES=` 在三份树上运行：基线（HEAD + 工作区其他未提交改动，不含本
  功能）、本功能开关 `0`、开关 `1`。开关 `0` 与 `1` 的失败集合完全相同，且都是基线
  失败集合的子集（47 / 13 / 44 项，均为既有失败）。
- `pre-commit run --files`：相对基线没有新增的 mypy / ruff / typos 问题（剩余的均为
  既有问题）。

### 9.5 产物

| 内容 | 位置 |
|---|---|
| 代码 | 工作区（未提交）：`vllm/v1/unified_kv/early_install.py`（新）、`nixl/base_scheduler.py`、`nixl/pull_scheduler.py`、`nixl/metadata.py`、`nixl/pull_worker.py`、`nixl/peer_fetch_negotiation.py`、`nixl/connector.py`、`multi_connector.py`、`base.py`、`mooncake/store/{scheduler,connector}.py`、`vllm/v1/core/sched/scheduler.py`、`vllm/v1/engine/core.py`、`vllm/v1/unified_kv/config.py` |
| 树 | 六台机器 `trees/headrb1_earlyinstall`（`headrb1_leakfix` 的硬链接副本，改动文件单独复制），`.py` 汇总哈希 `0896f0ccedacd182db752226a5ab5e88`；s1、e1、q6g 运行时为 `64d3582810a0dc27da86e36a312f8632`，之后只多了 `base_scheduler.py` 两处类型修正（行为相同）。各机 `headrb1_leakfix` 仍为 `6431258860e0588b2c3e7d39d0db8723` |
| 运行 | 丙对 `runs3m/q6_early_1103/{s1_shadow_p64,e1_m3_p64}`（各含 `analyze_early.txt`、`analyze_engine.txt`、`analyze_why.txt`、`diag_b`）；乙对 `runs3m/q6g_greedy_1103/{g0_m0,g1_m1,g2_m0}`、`compare.txt` |
| 脚本 | 丙对 `diag_why/analyze_early.py`（计数、日志健康、交接 → 响应发出）；乙对 `scripts3m/greedy_3m.py`（贪心指纹，`--compare` 比对） |
| 计数日志 | P 引擎日志每 64 次交接一行 `UKV early peer-fetch install: queued=… handoffs=… trimmed=… mismatches=… export_held_unused=… export_unpredicted=… discarded=… fallback_flushes=…`（间隔 `UNIFIED_KV_EARLY_INSTALL_LOG_INTERVAL`）；行不一致时每次一条 WARNING |

---

## 10. e1 之后的遗留问题（2026-11-03 上午分析）

### 10.1 ITL 变差全部来自 D 的批变大

把每个流式 chunk 间隔放到它的到达时刻，按当时 D 的 `num_requests_running`（1 Hz）
分桶（`diag_why/itl_vs_batch.py`，单位 ms，括号内为该桶的 token 占比）：

| 运行 | D 平均在跑 | 13–16 | 17–20 | 21–24 | 25–28 | 按 b2 的批分布重新加权 |
|---|---|---|---|---|---|---|
| b2 | 16.2 | 66.6（35%） | 82.7（22%） | 88.3（12%） | 83.6（7%） | 72.3 |
| e1 | 21.3 | 63.0（8%） | 83.6（15%） | 88.6（34%） | 100.1（26%） | **72.0** |
| a2（模式 2，同一对机器） | 26.9 | 48.6（4%） | 60.9（3%） | 60.6（9%） | 69.6（27%） | 53.5 |

同样批大小下 e1 与 b2 的步长相同，本改动没有增加单步开销。但模式 3 在同样批下
比模式 2 慢约 35%（72 对 53.5 ms），这是交接文档 3.2、3.3 节的既有问题；P 越快、
D 的批越接近模式 2 的约 27，这部分差距越显眼。

### 10.2 TTFT 仍差 5 倍：P 的显存被 D 的冷页占住

e1 的 TTFT 64.1 s 中 D 侧 4.9 s，P 侧 57.1 s：排队到被调度循环看到 29.6 s、store 加载
约 9.5 s（其中读本身 0.35 s，其余是按步节拍的控制面往返）、加载完但分不到块 6.1 s、
实际计算 8.4 s。P 两级都在跑只有 48%，每级忙 66%；流水线没满的时间里块分配失败
占窗口的 19.6%。

P 块池（每 worker 80,463 块，`diag_why/census_mean.py`）的窗口平均构成：

| 持有者 | b2 | e1 |
|---|---|---|
| 已交接、只剩 C4A 页（D 正在 decode） | 40.2%（20.0 个请求） | **48.6%（24.8 个请求）** |
| 正在 prefill | 22.7% | 20.3% |
| 加载中 / 已加载等待 | 13.0% | 11.9% |
| 已交接、等待 warm 读取 | 7.9% | 7.2% |
| 空闲带哈希（前缀缓存） | 11.1% | 8.3% |

- 每个 decode 中的请求在 P 上占约 1577 块，等于它全部 C4A 页（约 101K token ÷ 每页
  64 token）。驻留比例 0.4 本应只留 60%，但 bundle 分配器下一个块要等同级 15 层都
  释放才回收（`PLAN_producer_c4a_prefill_permutation.md` §1.2 实测只回收约 7.6%）；
  解决它的 C4A 页置换在 PP>1 时自动关闭（`producer_c4a_permutation_active`：worker
  用 TP all-gather 重建候选，覆盖不了另一级的层）。
- 前缀缓存只剩约 6700 块，不到一个 98K 前缀（约 1.1 万块），本地命中因此约 1%（模式
  2 为 87%，P 显存占用 10%）。每轮都要从 store 加载约 10 万 token 并新分配约 2000 块，
  这又挤掉别人的前缀并造成分配失败。
- 正反馈：P 变快 → D 同时 decode 的请求变多（16.2 → 21.3）→ P 上冷页占比
  40.2% → 48.6% → P 可用显存变少。

### 10.3 候选方向

1. **PP2 下启用 C4A 页置换**（每级只置换本级 15 层，调度器按级下发 spec、按
   (pp, tp) 比对 digest），并与提前安装兼容（worker 执行置换后同步改写自己的页表副本，
   调度器比对时用置换后的提前行）。按单级实测（每请求持有 −33~−39%）估算，P 上冷页
   从约 48.6% 降到约 30%，可多出约 1.5 万块/worker 给前缀缓存和 prefill。
2. 缩短 store 加载的控制面往返（9.5 s 中读只占 0.35 s），同时减少加载期间占着的块。
3. 交接文档 4.1 的"排队期间锁住命中块"只有在 P 有足够前缀缓存容量后才有意义，
   排在 1 之后。
