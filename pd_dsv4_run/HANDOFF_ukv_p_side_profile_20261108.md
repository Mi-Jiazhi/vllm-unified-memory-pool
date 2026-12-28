# 交接：Unified KV 的 P 端耗时剖析与优化方向（2026-11-08）

供新 session 做优化用。前序：`agentx_64card_mtp_20261107/RESULTS_ukv_4p4d_mtp_burst_p256_p384.md`（64 卡 burst p256 / p384：UKV 2,071 / 1,916 tok/s，原生 E8m 3,018 / 2,587 tok/s）。

## 0. 结论

UKV 吞吐低于原生同布局（PP2×TP4 4P4D，MTP + Humming D）的原因是 **P 处理请求太慢**：P 一直满载（队列很深、几乎每步都排满 token），但每秒只算约 **2.8K** 个 prompt token，原生 P 约 **5.3K**（同一 8192 token 预算、同一模型和布局）。每个请求在 P 上要算的 token 两边差不多（约 5–7K，其余 92–95% 来自 store），所以请求吞吐之比约等于这个速率之比。

慢在 **P 每一步里同步执行的 host 侧工作**，而不是 GPU 算力、store 加载或流水线深度：

1. **P worker 的 warm 页所有权标记**（最大单项）：每个请求交接后，D 发来 WARM_DONE，P 的每个 worker 在前向之后的 connector 收尾里，按层给拷贝引擎进程（MPS worker）发同步命令；后者对每个 warm 页做 5 次同步的 4 字节 `cudaMemcpy`。每请求每 rank 约 4.5 万次，worker 主线程约 32% 的时间阻塞在这里。
2. **P 的 engine 主线程**：每步约 0.6 s host 工作（处理输出 0.33 s：请求在 P 上结束时的导出 pin、connector 收尾、构建交接、结算 C4A 重排，合计每请求约 0.2 s；调度 0.18 s：48 个 KV 组上的 `allocate_slots`）。
3. 结果：P 的两个 PP stage 都有约 1/5 时间在等上游（stage 0 等 scheduler，stage 1 等 stage 0），流水线是 host 受限。

## 1. 原理

流水线式 prefill 引擎的吞吐 = 每步算的 token ÷ 每步耗时。步内同步执行的 host 工作（调度簿记、跨进程同步往返、逐元素的同步设备拷贝）直接拉长步长，并让 PP 各 stage 交替空等。这类开销按“每请求的元数据量”（页数 × 层数）增长，和计算量无关：长上下文、高前缀复用时每请求只算几千 token，却要处理上千页 × 几十层的元数据，开销被放大。

## 2. 已排除 / 已更正的说法

- “P 的 KV 容量是瓶颈”（RESULTS 文档 §1 的写法）**不成立**：指标 `num_requests_waiting_by_reason{reason="capacity"}` 只是“非 deferred 的等待”，不是 KV 满；P 的 KV 只有 3–13% 的时间 ≥ 90%，一半以上时间 < 70%，且 KV 低时排队反而更多。该文档 §1 需要按本文更正（尚未改）。
- “P 持有每个请求的完整 KV / indexer 和 C128A 两边各一份”**不成立**：full 层的 `warm_pages_by_layer` 是全部页，D 读完后的 warm release 已包含它们，P 上随之释放；交接导出的 pin（`pin_export_blocks` 的引用）保证 store 写完前物理块不会被复用（两次运行导出 5,704/5,704、5,701/5,701 全部完成）。P 每个在 decode 的请求只持有 C4A 冷页（约 0.6 × 79% ≈ 47% 字节）。
- “提高 D 常驻比例（0.4 → 0.6）能提吞吐”**不成立**：见 §4 的 `ratio1`，更多 warm 页反而让 P 更慢。

## 3. 测量方法

- **单对实验**：每对 P/D（各 PP2×TP4）单独跑 p64 burst，等于 4 对 p256 时每对的负载；窗口 2,700 s + grace 600 s，统计第 15–45 min。两个对照（我们的 px、组 R 的 r0）0.539 / 0.542 req/s，与 4 对 p256 时每对 0.51–0.62 一致，可外推。
- **诊断分支** `ukv-p-profile`（worktree `/dockerdata/wt-ukv-pprof`，`b4c07cb919` + `c4a4c3a8f8`，基于 `ukv-mtp-c4a-tokbuf` 的 `024f79c2c0`）：`UNIFIED_KV_REQ_TRACE=1` 时 producer 的 scheduler 打三类日志（`vllm/v1/core/sched/ukv_req_trace.py`）：
  - `ukvreq`：每请求到达、放行（`load_admit` / `compute_admit`）、`load_done`、首末次计算、`finished`、`warm_release`、`freed` 的墙钟时间与 token 构成；
  - `ukvsched`：每次 `schedule()` 放行的加载数、lookahead 余量、放行循环的停止原因（`lookahead` / `kv_alloc_load` / `hol_compute` / `kv_alloc` …）；
  - `ukvstep`：每步 token 数、请求数、等待队列按 加载中 / 已加载 / 新请求 拆分。
  - 同时开 `VLLM_ENGINE_STEP_TRACE=1`（engine 忙循环每段的平均耗时）。
- **py-spy**（`/dockerdata/ukv3m/venv/bin/py-spy record --nonblocking`）：对照组 px 的 P EngineCore 60 s；P stage 0 / stage 1 的 TP0 worker 各 30 s（`--idle`）。

## 4. 结果

### 4.1 P 的处理速率

| | P 每秒计算 token | 每请求计算 token | P 请求速率 |
| --- | ---: | ---: | ---: |
| UKV 对照（单对 p64） | 2,829 | 5,196 | 0.54 req/s |
| 原生 E8m p384（每个 P，4 个 P 4,712–5,832） | 约 5,275 | 约 6,800 | 约 0.77 req/s |

原生数据：组 R 的 `runs12n/main_formal/burst45_r2_R/E8m_4p4d_b_p384`，本地 `analyze_12n.py --skip-seconds 900`（`engine_rates`）。

### 4.2 每个请求在 P 上的时间线（对照组均值，s）

| 排队 | store 加载 | 加载完等计算 | 计算（1.5 chunk、5.2K token） | 结束→warm release | 结束→块释放 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 77.6 | 5.1 | 4.7 | 5.5 | 8.2 | 30.8 |

store 加载只占 5 s，排队长是因为 P 的服务速率低。放行循环约一半时候停在 `lookahead`（工作已备足），P 每步约 6.1K token、空步 9%：P 并不缺活。

### 4.3 每一步（对照组，均值）

- P 步间隔 2.17 s；engine 循环 2.2 s = 等 worker 返回 1.57 s + host 0.63 s（处理输出 0.33、调度 running 0.15、调度 waiting 0.04、post-dispatch 0.08）。
- **P EngineCore py-spy**（60 s，主线程活跃约 1/3）：`update_from_output` 42%（其中 `_free_request` 31%：交接导出 `pin_export_blocks` 12%、connector `request_finished` 9%、`_build_unified_kv_producer_handoff` 7%、`_settle_unified_kv_c4a_permutation` 7%）；`schedule` 28%（`allocate_slots` 21%：`cache_full_blocks` 12%、插 hash 7%）；锁等待 `acquire_read` 10%。
- **P worker py-spy**（主线程）：

| | stage 0（26.15） | stage 1（25.88） |
| --- | ---: | ---: |
| 前向后 connector 收尾 `_get_kv_connector_output` | 49% | 47% |
| └ `_handle_warm_done` → `mark_pages_decode` → `_send_and_wait`（select） | 32% | 33% |
| └ `build_connector_worker_meta` → `drain_swapped_block_rings` | 20% | 22% |
| 模型前向（Python 侧发起 kernel） | 12% | 11% |
| 无前向的 connector 步 | 11% | 13% |
| 空等上游 | 23%（等 scheduler） | 21%（等 stage 0） |

注：`drain_swapped_block_ring` 每步对 GPU 上的 ring 做 `.cpu()`，会等到本步 GPU 工作结束，所以这 20% 里有一部分是 GPU 时间；`mark_pages_decode` 则是在 MPS worker 进程里串行做同步拷贝、P worker 阻塞等回复。

### 4.4 消融（7 组并行，单对 p64）

| 配置 | 对 | req/s | 相对对照 | P 步间隔 | 每步 token | P 计算 token/s | 结论 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 对照 | px | 0.539 | — | 2.17 s | 6,127 | 2,829 | |
| 对照 | r0 | 0.542 | — | 2.18 s | 6,064 | 2,788 | 两组机器一致 |
| `UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=8` | py | 0.538 | 0% | 2.21 s | 6,259 | 2,832 | 加载流水线深度不是瓶颈 |
| `VLLM_MOONCAKE_LOAD_RECV_THREADS=16` | pw | 0.549 | +2%（噪声） | 2.15 s | 6,102 | 2,837 | store 加载速度不是瓶颈 |
| P/D `max_num_batched_tokens=16384` | r3 | 0.422 | −22% | 1.84 s | 4,017 | 2,181 | 空步 37%、空闲块 5.8K（对照 11–12K），大预算挤占 KV，请求放不进来 |
| `UNIFIED_KV_RESIDENT_PAGE_RATIO=1.0` | r1 | 0.462 | −15% | 2.97 s | 6,755 | 2,279 | D 持有全部 C4A 页、P 不再替 D 回取，P 却更慢：warm 页 2.5 倍 → 标记工作 2.5 倍（D 交接时读的数据也变多，未单独排除） |
| `SMCUT_RESERVE=0 SMCUT_MARLIN_RESERVE=0` | r2 | 0.433 | −20% | 2.81 s | 6,292 | 2,243 | 拷贝引擎常驻要占 SM，P GEMM 的 SM 预留必须保留 |

未做：关闭 C4A 重排（原计划 pe/pz 两对，见 §7）。

## 5. 根因代码位置（`ukv-mtp-c4a-tokbuf` @ `024f79c2c0`）

warm 页所有权标记（P worker → MPS worker 进程，同步）：

- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/peer_fetch_negotiation.py`
  - `_handle_warm_done`（1075 行）：校验后对每层调 `host.mark_pages_decode(...)`（1283 行的 `for layer_index, pages in marks:`），超时取 `warm_release_timeout_ms`（1273 行）；全部标完才 `record_unified_kv_warm_release` 并回 `UKV_WARM_ACK`。
  - `drain_swapped_block_rings`（1559 行）。
- `vllm/v1/unified_kv/peer_fetch.py`：`mark_pages_decode`（2540 行，docstring 说明按层标、同步 ACK）、`_send_and_wait`（2714 行，管道 send + recv）、`drain_swapped_block_ring`（2578 行，`ring[0:2].cpu()` 等）。
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/unified_kv_mps_worker.py`：`_mark_pages_decode`（519 行）、命令循环 `elif cmd == "mark_pages_decode"`（670 行）。
- `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`：`ukv_prefill_mark_pages_decode`（8084 行）——持 `g_worker_mutex`，1 次 D2H 读 `num_pages`；对每页 1 次 D2H 读当前行（校验 ≥0，即 P 所有）；再对每页 1 次 D2H 读 epoch（须为偶数）+ 3 次 H2D（odd epoch → `UKV_ROW_OWNED_BY_DECODE` → even epoch，seqlock 发布）。全部是 4 字节同步 `cudaMemcpy`。

P engine 主线程的每请求 / 每步开销：

- `vllm/v1/core/sched/scheduler.py`：`update_from_output`（2506 行；2566 行起 `_apply_unified_kv_warm_releases`）、`_free_request`（3157 行）、`_offer_unified_kv_handoff`（3719 行）、`schedule`（574 行）、`_load_lookahead_tokens`（3331 行）。
- `vllm/v1/core/kv_cache_coordinator.py`：`pin_export_blocks`（1263 行，按 48 个组逐页按 hash 解析并 pin）。
- `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/scheduler.py`：`on_unified_kv_handoff`（340 行）、`_queue_export`（504 行）、`update_connector_worker_meta`（606 行，导出完成后释放 lease）。
- 交接 / warm release 的 D 侧：`pull_worker.py` 的 `_queue_initial_handoff_release`（852 行）、`_send_pending_warm_releases`（1553 行，NIXL 读完且拿到 owner binding 才发 WARM_DONE）。

## 6. 优化方向（建议顺序）

1. **warm 页标记批量化**（预期收益最大）：
   - 每个 WARM_DONE 一次命令带全部层（而不是每层一次往返）。
   - 扩展里用一个小 CUDA kernel 在设备上对所有目标行做：校验行 ≥0 与 epoch 为偶 → 写奇 epoch → `__threadfence` → 写 `OWNED_BY_DECODE` → `__threadfence` → 写偶 epoch；错误写到一个设备侧标志，最后一次 D2H 取回计数 / 错误，一次同步。把每请求每 rank 约 4.5 万次同步拷贝压到个位数。
   - 必须保持的语义：所有权先发布、后释放 P 块（`record_unified_kv_warm_release` 和 `UKV_WARM_ACK` 在标完之后）；校验失败时不能有部分发布（或明确回滚 / 拒绝，当前是 TORCH_CHECK 抛错）；超时语义（`warm_release_timeout_ms`）；与拷贝引擎 / 写回并发读写同一行时的 seqlock 协议。
   - 进一步：把 WARM_DONE 处理移出 worker 的步关键路径（后台线程 + 有序队列），但要保证 scheduler 的 warm release quorum 和释放顺序不变。
2. **P engine 结束路径**（每请求约 0.2 s）：`pin_export_blocks`（48 组逐页 hash 查找）、connector `request_finished` 的多组聚合、`_build_unified_kv_producer_handoff`（score_topk 选 warm 页）、C4A 重排结算——向量化或挪到 post-dispatch（`run_post_dispatch_work` 已有延后机制）。
3. **调度**：`allocate_slots` / `cache_full_blocks` / 插 hash 在 48 个组上的开销（每步约 0.18 s）。
4. **ring drain**：`drain_swapped_block_ring` 每步 `.cpu()` 的隐式同步，可改为 pinned 缓冲 + 事件异步读，或移到不阻塞下一步的位置。
5. 不要做：去掉 SM 预留、加大 token 预算、提高常驻比例（在 1 之前）。

验证判据（同单对 p64 设置，一组对照一组改动并行）：P 计算 token/s（对照约 2.8K）、P 步间隔（对照 2.17 s）、worker 主线程里 `_get_kv_connector_output` 占比（对照约 49%）、req/s（对照 0.54），以及 smoke 三项检查、0 错误；目标是逼近原生 P 的约 5.3K token/s。

## 7. 环境与复现

**机器**（都是 8×H20-3e，ukv3m 环境与 `pprof1` 树已就位）：

| 对 | A（store、API、头节点） | B | 备注 |
| --- | --- | --- | --- |
| px | 28.12.26.15（我们这组的头） | 28.12.25.88 | |
| py | 28.12.25.181 | 28.12.131.87 | 131.87 的 8100 被 code-server 占用，只能作 B |
| pw | 28.12.25.175 | 28.12.128.166 | 128.166 上有别人留下的 127.0.0.1 Mooncake store，别动 |
| r0 | 28.12.128.59（组 R 的头） | 28.12.129.54 | 组 R（太极 8b1d89cc），用户已授权 |
| r1 | 28.12.129.189 | 28.12.24.137 | |
| r2 | 28.12.25.24 | 28.12.129.138 | 两台的旧 scripts3m 备份为 `scripts3m.pre_pprof` |
| r3 | 28.12.128.93 | 28.12.130.4 | |

28.12.25.81 和 28.12.128.37 自 11-08 17:02 起被另一个任务占用（`/dockerdata/.vllm_main` 的 spec1p1d），不要动。

**运行**（本地 `/dockerdata/ppbubble_val/ctb/remote/`）：

```bash
# 7 组并行（编辑 RUNS 数组选择对和配置；已启动的 tag 会跳过）
ROUND=pp2 bash pprof_driver.sh > pprof_driver_pp2.log 2>&1
# 单组拉取 + 分析（analyze_burst.py 客户端窗口 + analyze_pprof.py P 端剖析）
bash pull_pprof.sh <TAG> <HEAD> <PAIR> <A_HOST>        # → runs/<TAG>/pprof.json
```

- mode env：`common_pprof.env`（= `common_mtp_burst.env` + trace 开关）与 `common_pprof_<变体>.env`（在 `UKV_EXTRA_ENV` 末尾追加一项，后写者生效）。新变体照此加一个文件并同步到 16 台 `scripts3m/`。
- 树：本地 `WT=<worktree> bash /dockerdata/ppbubble_val/ctb/build_tree_wt.sh <tree_frozen_名> <ext 目录>`，再 `bash /dockerdata/ppbubble_val/atrex_remote/deploy_tree.sh <本地树> <远端名> <主机…>`（核对 .py 哈希）。
- 扩展：peer-fetch 的 `.so`（`ext_ctb2` 与 `ext_atrex` 同一文件）由 `csrc/unified_kv_peer_fetch/setup.py` 构建，源码与本分支一致；照 `/dockerdata/ppbubble_val/ext_atrex_build_unified_kv_peer_fetch.log` 的方式（`TORCH_CUDA_ARCH_LIST=9.0`、venv Python、`build_ext --build-temp … --build-lib <新目录>`）编到**新目录**，不要原地覆盖 `ext_atrex` / `ext_ctb2`。
- 远端规则：杀 vLLM 只用 `/tmp/killvllm.sh`；ssh 里不用 `pkill -f` / `pgrep -f`；后台启动用 `(setsid nohup … > LOG 2>&1 < /dev/null &)`；GPU 被别人占用时不要杀别人的进程；不要编辑正在运行的 bash 脚本。
- 本地 Python 只用 `/dockerdata/vllm-unified-memory-pool/.venv/bin/python`；lint `uvx ruff@0.14.0`；提交带 `Co-authored-by: Claude` 与 `Co-authored-by: Cursor <cursoragent@cursor.com>`。
- 本地单测：在冻结树目录里跑，需 `UNIFIED_KV_CONSERVE_POOL=0 HF_HOME=/dockerdata/.cache/huggingface HF_HUB_OFFLINE=1`；`tests/v1/core/test_scheduler.py` 有 35 个离线环境下的既有失败（缺 Llava 等），以“与基线同一批失败”为准。peer-fetch kernel 测试（`tests/kernels/test_unified_kv_peer_fetch.py`）需要 MPS daemon 和空闲 GPU。

**分支**：`ukv-mtp-c4a-tokbuf`（`/dockerdata/wt-ukv-mtp-c4a-tokbuf`，顶端 `024f79c2c0`，未 push）是生产分支；`ukv-p-profile`（`/dockerdata/wt-ukv-pprof`）只含诊断 trace，可在其上做优化实验后再挑回。

## 8. 数据与脚本

- 7 组运行：`/dockerdata/ppbubble_val/ctb/remote/runs/pp1_{px_ctl,r0_ctl,py_la8,pw_rt16,r3_mbt16k,r1_ratio1,r2_nocut}/`（`summary.json`、`pprof.json`、P/D 日志含 trace）；远端头节点 `runs4p4d/pp1_*`、各 A 机 `runs4p4d/pp1_*/pair_<名>/`。
- py-spy 折叠栈：`runs/pp1_px_ctl/pyspy/`（`engine_core_p.txt`、`worker_pp0_tp0.txt`、`worker_pp1_tp0.txt`）。
- 4 对 burst：`runs/ukvb_p256/`、`runs/ukvb_p384/`；原生对照：`/dockerdata/ppbubble_val/ctb/native_ref/`（`E8m_4p4d_b_p384` 与 `E8m_b_p384_summary.json`）。
- 脚本（`/dockerdata/ppbubble_val/ctb/`）：`analyze_pprof.py`、`analyze_burst.py`、`prefill_split.py`（按引擎日志算 P 的计算 / 复用比例）、`p_little.py`（按 1 Hz 采样做 Little's law 分解）、`trace_smoke.py`（本地验证 trace 钩子）、`build_tree_wt.sh`；`remote/` 下 `pprof_driver.sh`、`pull_pprof.sh`、`burst_driver.sh`、`pull_burst.sh`、`common_pprof*.env`、`pair_*.env`。
