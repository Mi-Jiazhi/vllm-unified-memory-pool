# 报告：handoff 时导出 prompt KV + 绑定闸门（结果与交接）

> 写于 2026-10-24，执行 `pd_dsv4_run/PLAN_store_export_at_handoff.md` 之后，交给下一个优化 session。
> 详细记录在 `PLAN_mooncake_store_unified_kv.md` §9.15；本文是自包含的摘要 + 下一步。
> 行号对应写作时的工作区（与冻结树 `/dockerdata/agentx_repro/trees/headho` 逐文件一致）。

---

## 0. 结论

1. **正确性已确证**。负对照（闸门关、写入落在 D 解码期间）在写回落点组产生 23,876 个错误的 store 页；闸门开时同一条件下 0 差异。p128 下闸门从未拖慢 D（2,908 次放行全部 0 s）。
2. **导出覆盖率问题已解决**：66% → 99.9%，0 次严格放弃，因未导出多算 1.6–2.4% → 0.1%，导出不再依赖 restore 提交。
3. **但总复用没有超出噪声**：E1 88.7%，同日开关关的 E0 89.1%，headsr3 87.0%；E0 与 headsr3 代码路径相同却差 2.1 个点，单次运行的噪声 ≥ 2 点。90% 目标未达到。
4. **剩下约 3.3 个点的缺口在 checkpoint 尾页与 P 驻留**，不在导出覆盖：E1 的 store 理论可达 92.0%，实测兑现 88.7%；40% 的导出丢了尾页，丢弃随时间增加。
5. 推荐配置：`UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1` + 尾 2 段（E1）。全部尾（E2）不可用：复用 77.2%。

| 发送窗口内 | headsr3 | **E1** 尾 2 段 | E2 全部尾 | E0 开关关 |
|---|---|---|---|---|
| 本地 / store | 27.1 / 59.9% | 26.4 / 62.3% | 11.3 / 65.9% | 33.4 / 55.7% |
| 总复用 | 87.0% | 88.7% | 77.2% | 89.1% |
| 导出覆盖率 | 66.3% | **99.9%** | 99.7% | 66.7% |
| 吞吐 tok/s / TTFT 均值 / 完成请求 | 217.4 / 207 s / 560 | **234.1 / 184 s / 588** | 223.1 / 228 s / 561 | 223.6 / 209 s / 563 |
| P KV 均值 / 峰值 | 62.5 / 93.0% | 63.2 / 99.3% | 78.1 / 100% | 59.0 / 99.1% |
| 时段复用 0–10 / 10–20 / 20–30 min | 91.9 / 85.4 / 80.2 | 92.0 / 90.7 / 83.2 | 92.9 / 81.2 / 58.9 | 92.1 / 88.6 / 84.8 |

---

## 1. 原理（为什么这样做是对的）

- **内容寻址的快照**：store 的 key 是"前缀内容的链式哈希 + 组 + rank"，与物理块无关。prompt 的 KV 在 prefill 结束时就确定，守恒池的 warm handoff、swap、写回只搬运逻辑页，不改逻辑页内容，所以一份在正确时刻拍下的快照可以永久复用。
- **唯一的风险是物理槽位复用（ABA）**：导出是从物理地址出发的异步读；consumer 的 swap 会把它换出的另一个逻辑页写回同一个 producer 物理块。读到被换过的块，store 就存下"X 的 key + Y 的字节"，且 store 没有作废通道。
- **闸门**：写回只有一个使能条件——consumer 拿到 producer 的所有权确认后才发 fetch、才 swap。所以 producer 每个 rank 在本 rank 的这次拷贝读完之前不确认绑定，就保证快照是 prefill 的原始字节。状态机 `EXPECTED → IN_FLIGHT → RELEASED`：只有"还没开始"有超时保险丝，超时放行后拷贝禁止开始；拷贝一旦开始，超时也绝不放行。
- **其余页的风险只是"被挤掉"**：indexer、窗口尾、压缩器状态、CSA warm 页在 producer 上没有写者，只会被重新分配，而重新分配前会先删索引——导出要么找不到，要么读到正确字节。它们用钉页（引用计数 +1）挡住重新分配。

---

## 2. 已实现（未提交，等人工 review）

冻结树 `trees/headho` = `headsr` + `headho/handoff_export.diff`（17 个文件；`headho_ext → headsr_ext`）。重建：`pd_dsv4_run/mooncake_store_20261019/freeze_headho.sh`。

| 位置 | 作用 |
|---|---|
| `vllm/v1/unified_kv/export_gate.py`（新） | 进程内闸门。negotiator 侧 `hold / may_bind / forget`（按 prefill_request_id），Mooncake 发送线程侧 `start / finish`（按 request_id）；`get_handoff_export_gate()` / `peek_handoff_export_gate()`；`UKV_INJECT_HANDOFF_GATE_OFF=1` |
| `vllm/v1/unified_kv/config.py` | `store_export_at_handoff`（默认 0；仅 producer 角色校验：要求 `STORE_EXPORT`、`PRODUCER_APC`、守恒池、peer fetch，与 `PRODUCER_C4A_PERMUTE` 互斥）、`store_export_tail_segments`（默认 2，≥ −1）、`store_export_gate_expect_timeout_s`（默认 60，(0, 300)） |
| `vllm/v1/unified_kv/finalize.py` | `UnifiedKVHandoffPrefix`（与 finalized prefix 共用 `_pin_export`） |
| `vllm/v1/core/sched/scheduler.py:2933, 3343` | `_free_request` → `_offer_unified_kv_handoff`：`on_unified_kv_handoff` 成功后 `hold_peer_fetch_binding` |
| `vllm/v1/engine/core.py:604` | `_flush_pending_peer_fetch_installs`：先推 `(installs, removals, export_holds)`，再 `submit_handoff_exports_now` |
| `nixl/base_scheduler.py:535–569` | holds 与页表同一次 pop / 同一份 metadata；退役时取消未推送的 hold |
| `nixl/peer_fetch_negotiation.py:794, 1307` | `_handle_owner_bind` 写所有权前检查 `may_bind`；`apply_page_table_updates` 处理 holds / forget |
| `mooncake/store/scheduler.py:65, 263–411` | `resolve_export_masks`（统计所有组缺页）、`on_unified_kv_handoff`、finalize `covered_at_handoff`、`_queue_export`（日志行尾 `phase=handoff/full`，跳过行带 `missing_by_group=`）、写入不完整时删覆盖记录让 finalize 回退 |
| `mooncake/store/worker.py:455, 582, 1577` | `_SendQueue`（handoff 导出排在普通写入之前）、发送线程 `start()` / `finish()`、失败上报、`UKV_INJECT_HANDOFF_PUT_DELAY_MS` |

harness（仓库外 `/dockerdata/agentx_repro/scripts`，改前副本 `*.pre_headho`）：`start_ukv_4p4d.sh`（`headho`；`UKV_STORE_EXPORT_AT_HANDOFF` / `UKV_STORE_EXPORT_TAIL_SEGMENTS` 只给 P）、`run_case.py`、`store_report.py`（按 phase、覆盖率、闸门等待、过期 / 丢弃 / 不完整）、`export_loss.py`。仓库内 `gap_analysis/`：`attrib.py`、`bucket_export.py`（按请求统计）、`tails_model.py`（新增"末尾 N 段尾"档）、新增 `xfer_time.py`、`tail_hits.py`。smoke：`tailfork_driver.py`、`siblings_driver.py`、`wbprobe_driver.py`、`queue_ho.sh`；`hooks/sitecustomize.py` 新增 `UKV_INJECT_PUT_FAIL=handoff|all`、`UKV_GATE_TRACE=1`。

测试：14 项新单测全过；Mooncake 导出 / coordinator 61 过（基线 47）、绑定 50 过（基线 48）；`-k "mooncake or nixl"` 失败集合与基线一致（`gap_analysis/kv_connector_unit_baseline_failures.txt`）；`regress.sh` 1,992 过，失败与 88 个已知完全一致；GPU kernel 5 过。

---

## 3. 验证结果要点

**smoke（全部通过）**：S1 字节核对 0 差异 / TV 在 A/A 内；S2 第二轮覆盖上一轮边界；S3 池压力下 handoff 导出 0 严格放弃（开关关 8 次）；S4 尾部分叉命中 16384；S6 兄弟请求在 A 解码时命中 12288（开关关 0）；S7 abort 无闸门遗留、restore 全失败时 store 仍满命中、handoff 写入失败回退 finalize 且 0 差异。S5 见 §0 第 1 条（必须 15 s 延迟才能让读落在 D 解码期间，原因见 §6 坑 3）。

**p128 细节**：

| | headsr3 | E1 | E2 | E0 |
|---|---|---|---|---|
| handoff / full 导出；严格放弃 | 0 / 459；232 | 727 / 0；0 | 699 / 0；2 | 0 / 461；229 |
| 导出完成（含上报）p50 / p90 / max | 4.5 / 17.2 / 41.7 s | 4.8 / 17.1 / 45.7 s | 2.8 / 15.9 / 38.0 s | 4.7 / 26.5 / 49.4 s |
| 每次导出丢弃尾页（三个时段） | 35 / 67 / 68 | 30 / 78 / 89 | 1290 / 1740 / 1737 | 35 / 59 / 85 |
| restore 提交 / 失败；p99 | 692 / 0；34.6 s | 710 / 10；51.9 s | 691 / 2；40.2 s | 691 / 4；43.2 s |
| D `nixl_xfer_time` p50 / p90 | 161 / 300 ms | 168 / 393 ms | 158 / 303 ms | 158 / 299 ms |

缺口模型（`tails_model.py`，均按实际导出）：

| | 理想 | 只有 replay 边界 | + 末尾 2 段尾 | + 全部尾 | 实测 |
|---|---|---|---|---|---|
| headsr3 | 92.3% | 83.3% | 88.4% | 88.9% | 87.0% |
| E1 | 92.5% | 88.3% | 92.0% | 92.3% | 88.7% |
| E2 | 92.8% | 88.2% | 92.1% | 92.4% | 77.2% |
| E0 | 92.3% | 84.9% | 90.0% | 90.4% | 89.1% |

模型只算 store 能给的。E0 的本地前缀缓存在 store 可达之上又补了约 4 个点；E1 的 store 可达 92.0% 只兑现了 88.7%，本地缓存没有额外补充。在可归因的调度事件里（`tail_hits.py`），尾部那一份收益 E1 兑现约 60%、headsr3 约 72%。

---

## 4. 未解决的问题与证据

| # | 问题 | 证据 | 判断 |
|---|---|---|---|
| A | **checkpoint 尾页在 handoff 前就被挤掉** | E1 40%（293/727）的导出丢尾页，每次丢弃 30 → 78 → 89 页随时间增长；后 10 分钟 P KV 均值 89%；模型可达 92.0% vs 实测 88.7% | 主因。窗口 / state 页在 chunked prefill 中途就 `free_blocks` 回空闲队列（带 hash，排在 MRU 端），但 P 高占用时大 prefill 一个 chunk 就能把它们挤掉；handoff 时钉页已找不到 |
| B | **钉页释放受 P 步长拖累** | smoke 写入 0.2–2 s，p128"导出完成"p90 17 s、max 46 s；P 常有 30–80 s 的统计空窗（headsr3 / E0 同样有） | 钉页要等 scheduler 在步边界收到 4 个 worker 的完成上报才释放；P 长停顿期间钉页全部滞留 |
| C | **P 长停顿（30–80 s）** | 每档约 30 次 ≥ 25 s 的统计空窗；E1 的 10 个 restore 失败全在 12:16 一次约 40 s 停顿内 | 既有问题，根因未查。它同时放大了 B 和 restore 超时 |
| D | **噪声 ≥ 2 点** | E0 vs headsr3：同代码 89.1% vs 87.0%；E0 的 10–20 min 本地命中 15.2%（E1 5.0%、headsr3 5.3%） | 不重复跑就无法判断任何 ±2 点内的优化 |
| E | **D `nixl_xfer_time` p90 只在 E1 偏高** | E1 393 ms，E0 / E2 / headsr3 约 300 ms | 可能是 store RDMA 写与 D 的 NIXL 读共用网卡（store 走 `mlx5_bond_1`，NIXL 走 `UCX_NET_DEVICES=bond1`），也可能是 E1 负载更高；单次无法区分 |
| F | P KV 峰值 > 95%、restore 失败 > 0 | E1 99.3% / 10，E0 99.1% / 4 | 开关关也出现，不是 handoff 导出引入的；验收标准沿用的 headsr3 数值偏乐观 |

---

## 5. 下一步优化（建议顺序）

### 5.1 先降噪（必须先做）

同一负载各再跑一次 E1 / E0（每档约 1.6 h），之后每个优化都至少 2 次运行。把多档放进一个 tmux 脚本顺序跑，避免两档之间 GPU 空闲（本次 E2→E0 之间空了约 1.25 h）。判断指标除了总复用，还看 `tails_model.py` 的"可达 vs 实测"差和每次导出丢弃尾页数——它们比总复用稳定。

### 5.2 末尾 checkpoint 尾页在释放时就钉住（针对 A，最有希望）

- **原理**：窗口 / state 页在 producer 上没有写者，prefill 中途释放时字节就已最终确定；问题只是它们在 handoff 前被重新分配。prefill 时已知 `num_prompt_tokens`，所以哪些 checkpoint 落在末尾 N 段（`k·4096 > prompt − N·4096`）在释放时就能判断。只钉这几个 checkpoint 的尾页（每个请求 ≤ 2 个 checkpoint × 约 20 个窗口 / state 组 × 少量页），代价远小于 E2 的"全部尾"。
- **做法**：在窗口块释放路径（`SlidingWindowManager.remove_skipped_blocks`，`single_type_kv_cache_manager.py:2206` → `_remove_blocks_in_range` `:657–700` → `block_pool.free_blocks`；压缩器 state 组的 spec 也是窗口型，先用 P 日志的 `packed group` 行确认它们走同一个 manager）对"属于末尾 N 段 checkpoint 尾"的块额外 `touch` 一次，登记到请求级的"预钉"表；handoff 导出的 `pin_export_blocks`（`kv_cache_coordinator.py:951`）把这些预钉块当作本请求自己的块解析（类似 `co_owner` 的计数方式），导出 lease 接管引用；请求 abort / 未导出时释放预钉。
- **替代方案**：prefill 中途把这些尾页直接写进 store（不需要闸门，因为没有写者），handoff 时 `save_exists` 去重。代价是多一次小写入、需要处理"只有窗口组 key"的孤儿（查找要求所有组都在，不会误命中）。
- **验收**：E1 的丢尾比例 40% → < 5%，每次导出丢弃页数不再随时间上升；`tails_model` 可达与实测之差 < 2 点；P KV 均值不比 E1 高超过约 2 点。

### 5.3 钉页按写入完成释放（针对 B）

- 现在 lease 在 `MooncakeStoreScheduler.update_connector_worker_meta`（`mooncake/store/scheduler.py:411`）收齐 4 个 worker 的 `finished_exports` 才释放；worker 侧完成在 `_get_and_clear_finished_sending`（`worker.py:1629`）每步检测一次、随步输出上报。
- 方向：worker 发送线程完成时写一个跨进程的无阻塞通知（共享内存环 / `multiprocessing` 队列），EngineCore 主循环每次迭代 drain 一次并释放 lease，不等步边界。注意不能用 `collective_rpc`——它会等 worker 跑完当前步。
- 先量化收益：`pin_cost.py` 的块·秒，以及"导出完成"时间分布 vs 发送线程真实完成时间（可在 `finish()` 处打时间戳日志对比）。

### 5.4 查 P 长停顿（针对 C，也间接改善 B 和 restore 失败）

- EngineCore 自带 CPU profiler：`VLLM_ENGINE_CORE_PROFILE_DIR=<dir> VLLM_ENGINE_CORE_PROFILE_WARMUP=<步数> VLLM_ENGINE_CORE_PROFILE_STEPS=<步数>`（`core.py:115`），只采一段。`start_ukv_4p4d.sh` 只 unset `UNIFIED_KV*` / `UKV_INJECT*`，所以在调用方环境里导出 `VLLM_ENGINE_CORE_PROFILE_*` 会同时进 P 和 D；只想采 P 就把它加进脚本的 `P_ENV`。
- 候选：大 prompt（≤ 256K）的钉页 / 掩码计算（`pin_export_blocks` 对 state 组要遍历约 5 万页 × 10 组）、eager RPC 的 ReqMeta 序列化（block_ids 可达数十万个 int）、lease 过期退役（`retiring request ... live consumer owner binding` 每档约 2,300 次）。前两项是本改动新增的工作量，需要排除。

### 5.5 网卡争用（针对 E，等 5.1 确认可复现再做）

若 D 传输时间恶化可复现：handoff 写入限速，或在 D 初始 READ 完成之后再开始写（D 发出第一次 `OWNER_BIND` 时 READ 已完成，可用作信号，但会把写入时间加到闸门等待里），或让 store 走另一张网卡。

---

## 6. 坑（本 session 踩过的）

1. **`regress.sh` 基线比较**：要 `grep -E "^(FAILED|ERROR) tests/"`；计划里的 `^(FAILED|ERROR) ` 会把日志里的 `ERROR` 行算进去。
2. **`-k "mooncake or nixl"`** 要加 `--continue-on-collection-errors`（缺 `ray`，7 个模块收集失败）；基线失败集合在 `gap_analysis/kv_connector_unit_baseline_failures.txt`。
3. **`PAGE_HASH_ALL` 会推迟 D 约 10 s**：守恒下 P 在 D 的 `OWNER_BIND` 到达时才装行表并哈希所有页，然后才确认，所以 D 在 handoff 后约 11 s 才开始解码。负对照的注入延迟要 ≥ 15 s，3 s / 8 s 都会在 D 解码前就读完（0 差异，什么也说明不了）。
4. **`UNIFIED_KV_WB_TRACE` 在原生写回路径上不写文件**；要看写回量，用 D 的 `/unified_kv_runtime`（`writeback_committed`，批量上报）——`wbprobe_driver.py`。
5. **`run_pd.sh` 把尾部参数同时导出给 P 和 D**；只对 producer 有意义的开关在 consumer 上必须是惰性的。
6. **smoke 驱动按日志行计数等待**会被上一个请求的异步 restore / 导出误触发（`tailfork_driver.py` 已修：每个 B 之后也等它 settle）。
7. **restore 超时注入**：空闲引擎 restore 只要 0.06–0.08 s，0.5 s 不会失败，要用 0.01 s。
8. **不要在 `trees/*` 里以其为 cwd 跑 ruff 等工具**：会在冻结树里生成 `.ruff_cache`（本次已删）。冻结树是硬链接，替换文件先 `rm` 再 `cp`；`diff -rq` 有差异时返回 1，`set -e` 脚本要 `|| true`。
9. **AgentX p128 单次噪声 ≥ 2 点**，见 §4 D。

---

## 7. 复现与分析

```bash
# p128（每档约 1.6 h，独占 8 卡；开跑前 nvidia-smi 应约为 0、无其他 agentx tmux）
cd /dockerdata/agentx_repro
tmux new -d -s agentx_ho1 "env UKV_VARIANT_OVERRIDE=headho UKV_APC_RESTORE_TIMEOUT_S=60 \
  UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2 \
  bash scripts/run_sweep.sh $PWD/runs/sweep_headho_t60_$(date +%Y%m%d_%H%M) ukv-store 128"
# E0：UKV_STORE_EXPORT_AT_HANDOFF=0；新优化另建冻结树（freeze_headho.sh 为模板）

CASE=/dockerdata/agentx_repro/runs/<sweep>/ukv_store_p128/ukv_store_p128
aiperf-venv/bin/python scripts/store_report.py $CASE      # 分阶段导出、覆盖率、闸门等待
aiperf-venv/bin/python scripts/export_loss.py $CASE
grep -c "ring overflowed; cleared" $CASE/prefill.log; grep -c "owner binding timed out" $CASE/decode.log

mkdir -p /tmp/gap && cp /dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019/gap_analysis/*.py /tmp/gap/
export GAP_CASES="new=$CASE"; cd /tmp/gap; PY=/dockerdata/vllm-unified-memory-pool/.venv/bin/python
$PY xfer_time.py headsr3 new && $PY time_slices.py headsr3 new
$PY build_traces.py headsr3 new && $PY attrib.py headsr3 new && $PY sim.py headsr3 new && \
$PY sim2.py headsr3 new && $PY decomp.py headsr3 new && $PY tails_model.py headsr3 new && $PY tail_hits.py headsr3 new
cd /dockerdata/agentx_repro/runs && export GAP_RUNS="new=<sweep 目录名>"
$PY /tmp/gap/bucket_export.py && $PY /tmp/gap/pin_cost.py && $PY /tmp/gap/exposure.py

# smoke（工作区）：bash pd_dsv4_run/mooncake_store_20261019/queue_ho.sh [HO_S1 HO_S5a2 ...]
```

本次的 p128 运行：`runs/sweep_headho_t60_20261024_1102`（E1）、`sweep_headho_all_t60_20261024_1240`（E2）、`sweep_headho_off_t60_20261024_1532`（E0）；参照 `sweep_headsr3_t60_20261021_1730`。smoke 目录：`pd_dsv4_run/mooncake_store_20261019/HO_*`（负对照是 `HO_S5b4`，对应的闸门开是 `HO_S5a2`）。
