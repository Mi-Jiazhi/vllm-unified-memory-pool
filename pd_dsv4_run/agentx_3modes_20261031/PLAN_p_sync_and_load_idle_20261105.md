# 计划：P 关异步调度（A1）+ "加载中"空闲的拆解（2026-11-05）

本文件自包含，供新会话直接执行。前序：`PLAN_mainthread_keys_20261105.md`（K2b、K6 第一批、G1 已完成，§7.1.10–7.1.12 与 §7.3
是本计划的数据来源）；A1 的原始设计在 `PLAN_p_pipeline_mainthread_20261104.md` §3.2。

两件事：

1. **A1**：P 关异步调度，在丙对上跑 L1 + AgentX，对照 k2g。
2. **加载中空闲的拆解**：把 k2g 中"有请求在加载、P 无事可做"的 248 s 按加载的阶段拆开，找出能缩短的环节。只分析、出结论与下一步设计，
   本轮不改 vLLM 代码；脚本先在 k2g 的已有数据上跑（不需要新压测），A1 跑完后在 A1 的数据上再跑一遍。

两件可以并行：A1 的压测跑着的约 2 小时里写分析脚本。

## 0. 目标与约束

- **A1 的目标**：去掉 P 第 0 级"末块步之后等末级回传采样 token"的等待（k2g 中 268 s / 1946 s 窗口，367 步，均 0.73 s、p50 0.49 s），
  且不引入更大的新空闲；正确性信号全部为 0。
- **A1 的采纳判据**（单次运行波动：吞吐约 ±2%、TTFT 约 ±3 s）：正确性全 0；`bcast_wait` 的"after a final-chunk step"降到 50 s 以下；
  吞吐不低于 k2g 的 98%（AIPerf 241.1 tok/s → ≥ 236）；TTFT mean 不高于 k2g + 3 s（22.6 → ≤ 25.6 s）；末级（丙 B）没有超过省下时间的新空闲。
  满足则把 `UKV_P_EXTRA_ARGS=--no-async-scheduling` 写进 `common.env`（只作用于 P）；不满足则下一轮做 A2（§2.4）。
- **拆解的目标**：给出 248 s 在各阶段的分配（误差 ≤ 10%，与 `cmp_samestep.py` [3] 的 "loading" 总量对得上），并按 §3.4 的判定表给出
  下一步设计。
- **约束**：A1 只改配置与启动脚本，不改 vLLM 代码；树仍用 `headrb1_keys2`（`.py` 汇总哈希 `600c433169034e05bdfe7d1369aeea6f`）；
  G1（关自动全量 GC）现在是 `scripts3m` 的默认值，k2g 也是这样跑的，所以 A1 与 k2g 同口径（L5 / k1 / k2 / k2n 不同口径）。

## 1. 背景数据（k2g，`/dockerdata/ukv3m/agentx_repro/runs3m/q14_keys2_1105/k2g_keys2_gc_m3_p64`）

配置：L5 + `diag_why` + `diag_keys`（`KEYS_TRACE_COUNT=0`）+ `UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees` + G1。

| 指标 | k2g |
|---|---|
| 吞吐 AIPerf / `win_est` | 241.1 / 300.0 tok/s |
| TTFT mean / p90 | 22.6 / 41.7 s |
| ITL mean | 97.9 ms（D batch 约 29） |
| 窗口请求数 | 601 |
| `schedule()` / `update_from_output()` 每 token 步（census_win） | 208 / 386 ms |
| P 背靠背空等主线程（gap_split） | 83 s |

P 第 0 级（A 机）窗口 1946 s 的去向：GPU 计算约 967 s（token 步忙 1235 s 减去下一项）；末块步后等采样 token 回传 268 s；
有空步隔开的空闲 481 s，其中**有请求在加载 248 s**、队列空 113 s、其它 73 s、分配失败 43 s、无记录 6 s；背靠背空等主线程 83 s；未归类约 147 s。

加载相关（`cmp_samestep.py` [1][2]）：每个 worker 的读取 mean 0.37 s（p50 0.33、p90 0.63）、读线程排队 0.02 s、"窗口"（入队到该步结束）
0.91 s；同一步内被晚查捕获 82%（第 0 级）/ 76%（第 1 级）；每个加载请求 准入 → 得知 mean 4.29 s（p50 4.42、p90 7.53）、
准入 → 首算 mean 6.06 s（p50 5.10、p90 11.62），按步数是 0.34 / 2.95 步；空步晚查等待（每步最多 500 ms）：A 机 131 次 19.5 s、B 机 116 次 24.6 s。
token 步间隔约 2.95 s（611 个 token 步 / 1800 s）。

## 2. A1：P 关异步调度

### 2.1 原理（以 `headrb1_keys2` 为准，已核对）

- 采样 token 回传只在异步调度下发生：末级在 `sample_tokens()` 里 `_pp_broadcast_prev_sampled_token_ids()`，非末级在下一次
  `sample_tokens()`（无本地状态时）里 `_pp_receive_prev_sampled_token_ids_to_input_batch()` 阻塞接收（`gpu_model_runner.py`，
  都在 `if self.use_async_scheduling` 内）。全是中间块的步已跳过广播；含某请求最后一块的步不跳过，于是第 0 级下一步要等末级采样完。
  P 上的请求在最后一块后就交接给 D，不需要这个 token。
- `--no-async-scheduling`（`SchedulerConfig.async_scheduling` 是三态，CLI 是 `BooleanOptionalAction`）让收发两端一起关掉。
  PP=2、V1 runner 下 `VllmConfig.max_concurrent_batches` 开关前后都是 `pp_size` = 2，批队列深度不变。
- 关掉后 P 用 `Scheduler` 而不是 `AsyncScheduler`（`SchedulerConfig.get_scheduler_cls()`）：没有 `num_output_placeholders` 记账，
  PP 下调度器把下一步需要的 token 放进 `cached_reqs.new_token_ids` 发给第 0 级（`scheduler.py` `_make_cached_request_data`，
  `if self.use_pp and not self.scheduler_config.async_scheduling`）。K1–K6 的改动都在 `Scheduler` 里，两种类都继承。
- 代价：末级每步采样后同步把 token 拷回 CPU（`_bookkeeping_sync`），不能在 GPU 还在算时就下发下一步；P 的步很长（token 步约 2–3 s），
  这部分主机时间预计是几十 ms 量级，要实测（§2.3）。

### 2.2 启动脚本：给 P 加专用 CLI 参数入口

`start_3m.sh` 现在只有 `UKV_EXTRA_ENV`（P、D 都生效的环境变量），没有只给 P 的 CLI 参数入口。加 `UKV_P_EXTRA_ARGS`（空格分隔的 CLI 词，
只追加到 P 的 `serve` 命令）。**P 的第 1 级在 B 机上 `--headless` 启动、自己构造配置，两半必须一致**，否则末级照常广播、第 0 级不接收，
第一次遇到含最后一块的步就会卡在 NCCL；`UKV_*` 变量会被 `run_case_3m.py` 写进 `env_b.sh` 带到 B（`_start_b` 导出所有 `UKV_` 开头的变量），
所以用 `UKV_` 前缀即可两边一致。

改法（丙 A、丙 B 必改；甲 A、甲 B 同步改以保持一致；每台先 `cp start_3m.sh start_3m.sh.pre_pargs`）：

1. 头注释 "Optional env" 末尾加一行：`#   UKV_P_EXTRA_ARGS (space-separated CLI words appended to P's serve command on both hosts).`
2. 在 `for kv in ${UKV_EXTRA_ENV:-}; do export "$kv"; done` **之后**加 `read -r -a P_EXTRA <<< "${UKV_P_EXTRA_ARGS:-}"`
   （放在它之后，这样也可以经 `UKV_EXTRA_ENV=UKV_P_EXTRA_ARGS=--no-async-scheduling` 传入，q14 的队列脚本无需改）。
3. P 的 `exec` 行在 `--kv-transfer-config "$P_KV_TRANSFER_CONFIG"` 后追加 `"${P_EXTRA[@]}"`。

检查：四台 `bash -n start_3m.sh`；丙 A 上 `UKV_P_EXTRA_ARGS=--no-async-scheduling bash -x` 不实际起服务难做，改为在 L1 中核对（§2.3 第 2 条）；
记录四台 md5（丙两台一致、甲两台一致）。脚本路径：丙 `/dockerdata/ukv3m/agentx_repro/scripts3m/`，甲 `/dockerdata/agentx_repro/scripts3m/`。

### 2.3 运行（丙对，`A=/dockerdata/ukv3m/agentx_repro`，新目录 `runs3m/q15_psync_1105/`）

由 `runs3m/q14_keys2_1105/` 复制 `common.sh`、`queue_l1.sh`、`check_l1.sh`、`queue_agx.sh`、`analyze_agx.sh`、`quick3_forced.sh`、`driver.sh`，然后：

1. `common.sh`：`R=$A/runs3m/q15_psync_1105`；加 `K2GREF=$A/runs3m/q14_keys2_1105/k2g_keys2_gc_m3_p64`、
   `PSYNC="UKV_P_EXTRA_ARGS=--no-async-scheduling"`（`K6CFG` 保留）。
2. `check_l1.sh`：去掉 q14 的"key index check / post-dispatch"块，换成：`prefill.log` 与 `prefill_b.log` 都有
   "Asynchronous scheduling is disabled"，`decode.log` 有 "Asynchronous scheduling is enabled"，`prefill.log` 有
   "Unified KV post-dispatch work: frees,promote_keys,restore_keys"；任一不满足判 FAIL。若 `prefill_b.log` 没有这行（无头节点不打印），
   改为在运行中用 `ssh -p 36022 root@28.12.131.87 'pgrep -af "serve.*no-async-scheduling"'` 核对 B 上 P 的进程参数，并在 §7 注明。
3. `analyze_agx.sh`：参照改成 `k2g=$K2GREF a1=$X`（`census_win`、`gap_split`、`bcast_wait`、`analyze_keys.py --tails`、`store_ops`），
   `quick` 用 `bash $R/quick3_forced.sh`；另加 `(cd /tmp && $PY $A/diag_why/pp_bcast.py k2g=$K2GREF a1=$X) > $X/pp_bcast.txt 2>&1`；
   若 §3 的 `diag_why/load_idle.py` 已就绪，加 `$PY $A/diag_why/load_idle.py k2g=$K2GREF a1=$X > $X/load_idle.txt 2>&1`。
4. `driver.sh`：
   `queue_l1.sh a1_l1 headrb1_keys2 $K6CFG $PSYNC` → `check_l1.sh a1_l1`（不 PASS 就停）→ `sleep 60` →
   `queue_agx.sh a1_m3_p64 headrb1_keys2 $K6CFG $PSYNC` → `analyze_agx.sh a1_m3_p64`。
5. 跑之前确认两机空闲（§5）；`(setsid nohup bash driver.sh > driver.out 2>&1 < /dev/null &)`。L1 约 17 分钟，AgentX 约 87 分钟。

AgentX 跑起来后（P 的 EngineCore 启动后约 2556 s 进入正式窗口）可用 `$PY $A/diag_keys/monitor.py RUN_DIR 10` 看最近 10 分钟的
调用耗时、每 token 步的 `schedule()` / `update_from_output()`、派活后工作与各代 GC（本机副本 `/dockerdata/agentx_repro/diag_keys/monitor.py`）。

**要看的（对照 k2g）：**

| 项 | 来源 | 期望 |
|---|---|---|
| 正确性 | `logs.txt`、`store_ops.txt`、`quick.txt`（取消 / 错误）、L1 检查 | 全 0；Traceback 只在关停后（k2g：8 / 12 / 4 / 0） |
| 第 0 级等回传 | `bcast_wait.txt` "after a final-chunk step" | 268 s → < 50 s |
| 末级新增主机时间 | `diag_b/exec_*.jsonl` 的 `samp_s`（`sample_tokens` 的 CPU 时间）、`cpu_s`、相邻步间隔；`pp_bcast.txt` | 增量远小于省下的回传等待 |
| 主线程 | `census_win.txt`、`gap_split.txt`、`keys.txt` | 不变或更好（`Scheduler` 少了占位符记账） |
| 端到端 | `quick.txt`：AIPerf 吞吐、`win_est`、TTFT、ITL、P 容量 / 推迟等待 | 按 §0 判据 |
| 空闲结构 | `idle_split.txt`、`cmp_samestep.txt` [3]、`load_idle.txt` | "加载中"空闲是否随末块步变短而变化 |
| GC | `keys.txt` 末尾 gc 行；`status.json` 的 `env_overrides` 有 `UKV_GC_DISABLE_FULL_COLLECTIONS=1` | 无第 2 代回收 |

### 2.4 若 A1 不达标：A2（下一轮，代码）

按 `PLAN_p_pipeline_mainthread_20261104.md` §3.2 A2：在 `_prepare_inputs` 构造 `discard_request_mask` 处算"本批是否有请求还需要下一个 token"
（`~discard & (len(output_token_ids) + 1 < max_tokens)`），两端只依赖同一份调度结果；广播与接收的跳过条件从"全是中间块"改成"没有请求需要回传"；
被跳过时 `prev_sampled_token_ids` 标记无效并断言不被读到。开关 `UNIFIED_KV_PP_SKIP_UNNEEDED_SAMPLED_BCAST`（默认关）。保留异步调度。

## 3. "加载中"空闲的拆解

### 3.1 已有数据（k2g 与之后的 A1 运行都有，字段已核对）

- `diag/why_step_*.jsonl`（EngineCore，每次非静默 `schedule()`）：`sid`、`t0` / `t1`、`tok`、`alloc`（每次 `allocate_slots`：`i` 请求序号、
  `res`、`async`（异步加载准入）、`new`、`ext` 等）、`counts` / `states`（`schedule()` 后仍在队列里的请求各处于什么状态：`loading`、
  `load_done_unpromoted`、`new_not_reached`、`new_visited_unscheduled`、`new_alloc_fail`、`loaded_visited_unscheduled`、`loaded_not_reached`、
  `loaded_alloc_fail`）、`quiet`（之前被省略的空步数）、`cpu` / `vcs` / `ics`。
- `diag/why_out_*.jsonl`：`update_from_output()` 的 `sid`、`t` / `t_end`、`learned`（本次得知加载完成的请求序号）。
- `diag/why_req_*.jsonl`（交接时写，每请求一条）：`arrive`、`first_visit`、`admit` [时刻, new, ext, free0, free1, 物理块]、`learned`、`promoted`、
  `first_sched` [时刻, tokens]、`first_compute` [...]、`chunks`、`fin`。`why_rq` 给出 `i` ↔ `rid`。
- `diag{,_b}/why_load_*.jsonl`（每个 worker、每个加载请求一条，8 个 worker：两级 × TP4）：`rid`、`enq`（worker 收到含该加载的步元数据）、
  `start` / `end`（读线程开始 / 读完）、`reported`、`late`（是否被同一步的晚查报告）、`qlen`、`get_s`、`keys`、`pp_rank`、`tp_rank`。
- `diag{,_b}/why_late_*.jsonl`：空步晚查等待（`t0` / `t1`、`wait_s`=0.5、`n`）。
- `diag{,_b}/exec_*.jsonl`（`diag_census` 钩子，每个 worker 每步）：`t`、`tok`、`cpu_s`（`execute_model` 内 CPU 时间）、`gpu_ms`、`samp_s`、`pp_wait_s`。
- 现有分析：`diag_why/cmp_samestep.py`（[3] 的 `classify()` 与空闲切分就是 248 s 的出处）、`diag_why/idle_split.py`、`analyze_probe.py`（`_jsonl`、`_busy_end`）。

### 3.2 新脚本 `diag_why/load_idle.py NAME=RUN_DIR [...]`（丙 A，`$A/diag_why/`；本机 `/dockerdata/agentx_repro/diag_why/` 留副本）

窗口与 `cmp_samestep.py` 相同（AIPerf profiling 请求开始的首末，末端 +150 s）。三部分输出：

**[A] 每个加载请求的阶段时长**（窗口内准入、有首算的异步加载；8 个 worker 取最晚者，因为调度器要等全部 worker 报告才算完成）：

| 阶段 | 定义 |
|---|---|
| 派发等待 | `admit` → 8 个 worker 中最晚的 `enq`（准入那一步要等 worker 做完手头的步才开始执行，加载命令随它的元数据到达） |
| 读线程排队 | `enq` → `start` |
| 读取 | `start` → `end` |
| 等报告 | `end` → `reported`（步末或晚查） |
| 回到调度器 | 最晚 `reported` → `learned`（输出要等该步在末级跑完、主线程在下一次派活后才处理） |
| 等提升 | `learned` → `promoted`（下一次 `schedule()` 的等待循环走到它） |
| 等调度 | `promoted` → `first_sched` |
| 等执行 | `first_sched` → 第 0 级执行首算那一步的开始（`exec` 记录按时刻与 token 数匹配，做法同 `bcast_wait.py`） |

每阶段给 mean / p50 / p90 / 合计，另给 `arrive` → `admit`（查询与排队，不属于"加载中"空闲，作背景）。

**[B] 248 s 的归因。** 先用与 `cmp_samestep.py` [3] 完全相同的方法重算"有空步隔开的空闲"及其 `loading` 部分（必须对上 248 s，
对不上先查口径）。然后对每个被判为 `loading` 的空步时间片（相邻两条空步记录的 `t0` 之间、与第 0 级 exec 空隙相交的部分），以 10 ms
为粒度，找出此刻在途（已准入、首算尚未开始）的加载里**进度最靠前**的那个（最先能结束空闲的那个），把这段时间记到它当时所处的阶段上。
输出各阶段占 248 s 的秒数与比例，并按同一时间片里同时存在的队列状态分组：只有 `loading`；另有 `load_done_unpromoted`；
另有 `new_not_reached` / `new_visited_unscheduled`（有新请求却没算，说明是调度策略而不是加载）；另有 `*_alloc_fail`。
再给：这类空闲段里同时在途的加载数分布、每段的空步数与空步间隔、空步晚查等待合计、空闲段是因加载完成首算而结束还是因新请求到达而结束。

**[C] 上界估计。** 若某阶段为 0，[B] 里记到它的时间就是这段空闲可回收的上界（同一时刻只记一个阶段，各项可加）。

在 k2g 上跑一次写进 §7；A1 跑完在 `k2g=... a1=...` 上再跑。只读数据，不需要 GPU；`$PY=/dockerdata/ukv3m/venv/bin/python`。

### 3.3 先验与要检验的假设

- 读本身只有 0.37 s，而准入 → 首算 6.06 s，大头大概率在步边界：加载命令要等准入那一步在 worker 上开始执行才发出（派发等待），
  完成要等该步的输出回到调度器（回到调度器），再经下一次调度与 PP 两级才首算。
- 空步时 worker 的晚查最多等 500 ms（`UNIFIED_KV_EMPTY_STEP_LOAD_WAIT_MS`），读完即返回（k2g 中 A 机 131 次合计 19.5 s，平均 0.15 s），
  所以"等报告"预计不大。
- `new_not_reached` 在窗口内很常见（全部 `schedule()` 记录中出现 707 次）；若它常与 `loading` 同时出现在空闲时间片里，说明 P 有新请求却没调度，
  要查等待循环在什么条件下提前结束（`prefetch_only`、前瞻、分配失败后的 break）。

### 3.4 判定表：哪段大就往哪个方向设计（写进 §7，下一轮细化成设计）

| 主导阶段 | 下一步方向 |
|---|---|
| 派发等待 | 准入后立即经 `collective_rpc` 把加载命令推给 worker，不等下一步（同提前安装 `_flush_pending_peer_fetch_installs` 的做法） |
| 读线程排队 / 读取 | store 侧：`VLLM_MOONCAKE_LOAD_RECV_THREADS`（现 4）、单次 get 的 key 数与批次 |
| 等报告 | 调 `UNIFIED_KV_EMPTY_STEP_LOAD_WAIT_MS`；或 worker 读完主动通知 |
| 回到调度器 | 加载完成走旁路通知调度器（不随步输出）；或只剩加载时先取输出再调度（`UNIFIED_KV_DRAIN_BEFORE_SCHEDULE`，L5 配置里是 0，可重测） |
| 等提升 / 等调度 / 等执行 | 得知时就提升、同一次调度即算；查为何没被调度（预算、分配失败） |
| 与 `new_not_reached` 同现的部分 | 调度策略：等待循环为何没走到新请求 |

## 4. 验证

- A1：L1 必须 PASS（探针 10/10 答对、`same_as_ref` 10/10、store 命中每轮 64512、日志干净、异步调度开关核对）才跑 AgentX；AgentX 按 §0 判据。
- 拆解：[B] 的 `loading` 总量与 `cmp_samestep.py` [3] 相差 ≤ 10%；[A] 的阶段之和与 `admit` → 首算总时长逐请求一致（差 < 50 ms）。

## 5. 操作手册

- 本机为甲 B（`/dockerdata/vllm-unified-memory-pool`，脚本 `/dockerdata/agentx_repro/scripts3m`）。丙 A：`ssh -p 36000 root@28.12.25.81`；
  丙 B：从丙 A 上 `ssh -p 36022 root@28.12.131.87`；甲 A：`ssh -p 36000 root@28.12.25.181`。乙对两台（28.12.129.209 / .234）SSH 拒绝连接。
- 跑之前确认两机空闲：两台 `nvidia-smi` 显存为 0，`ps aux | grep -E "vllm|run_case_3m"` 无进程（丙 A 常驻一个 `cursor-agent`，忽略）。
- 远端后台任务一律 `(setsid nohup bash X.sh > X.out 2>&1 < /dev/null &)`。丙 A 上没有 `rg`，用 `grep`。
- 同一条 SSH 命令重复执行时偶尔会拿到旧输出；查状态时在命令里带一个随机值（如 `echo t $(date +%s%N)`）。
- 丙 A 上 AIPerf 偶发 `record_processor` 启动超时导致 `status.json` 记为 failed（k2 出现过一次，记录完整）；`q14/quick3_forced.sh` 照常出指标，
  `analyze_agx.sh` 已改用它。
- 日志检查（L1 与 AgentX）：`<case>/{prefill,decode}.log` 中 Traceback 只能出现在第一行 "shutting down / SIGTERM" 之后；
  `grep -c -i -E "load error|failed to load|UKV_FAULT|could not be verified|ring overflowed"` 为 0（"non-default args" 一行会误匹配，已排除）。
- store 指标：`python3 $A/diag_prof/store_ops.py <case>/metrics.jsonl`；`load_get` 的 `failed_keys_total` 须为 0。
- 时间线：P 的 EngineCore 启动后约 2556 s 进入正式窗口，窗口 1800 s，整次 AgentX 约 87 分钟。
- G1 的开关：`common.env` 的 `UKV_GC_DISABLE_FULL_COLLECTIONS=1`，`start_3m.sh` 不设时也默认 1；要恢复全量 GC 设为 0。

## 6. 步骤

| 步骤 | 内容 | 预计 | 状态 |
|---|---|---|---|
| 0 | 确认丙两机空闲；记录四台 `scripts3m/{common.env,start_3m.sh}` 的 md5（`common.env` 应为 `b47783ad…`，`start_3m.sh` 甲 `dc80c9a2…`、丙 `7e2f5414…`） | 5 分钟 | 完成（7.1） |
| 1 | `start_3m.sh` 加 `UKV_P_EXTRA_ARGS`（§2.2），四台，`bash -n` | 15 分钟 | 完成（7.1） |
| 2 | 建 `q15_psync_1105` 脚本（§2.3），启动 driver（L1 → AgentX → 分析） | 15 分钟 + 约 2 小时 | 完成（7.2；AgentX 12:53–14:18） |
| 3 | 写 `diag_why/load_idle.py`（§3.2），在 k2g 上跑通并核对 §4 的两条一致性 | 2 小时（与 2 并行） | 完成（7.3、7.4） |
| 4 | A1 结果分析（§2.3 表），按 §0 判据决定：采纳则把 `UKV_P_EXTRA_ARGS=--no-async-scheduling` 写进四台 `common.env`；否则列 A2 | 30 分钟 | 完成：q15 因 3 个请求出错未采纳（7.5）；修复后 q16 达标，**已采纳**（7.8） |
| 5 | `load_idle.py` 在 `k2g` + `a1` 上跑；按 §3.4 写结论与下一步设计 | 1 小时 | 完成（7.4、7.6） |
| 6 | 结果写回本文件 §7，并在 `PLAN_mainthread_keys_20261105.md` §7.3 第 1、2 条注明结果所在 | 15 分钟 | 完成 |

## 7. 执行状态（更新于 2026-11-05 17:55）

**结论速览：** 第一次 A1（q15）性能判据全部达标，但 3 个请求因 C4A 置换在 1-token 末块上缺 warm 候选而出错，未采纳（7.5）。
修复该潜伏缺陷（调度器不给 producer 交接请求留 1-token 末块，新树 `headrb1_keys2fc`，7.8）后重跑 A1（q16）：正确性全 0，
回传等待 268 → 0 s，吞吐 241.1 → 245.3 tok/s，TTFT 22.6 → 17.9 s，B 新增空闲 116 s < 268 s，**已采纳**：四台 `common.env` 加
`UKV_P_EXTRA_ARGS=--no-async-scheduling`（对原生模式的 P 同样生效，见 7.8）。"加载中"空闲的拆解：主导是派发等待与回到调度器
（各 20–25%），其次等调度（15%），主线程忙占一半以上（7.4、7.6）。

### 7.1 步骤 0–1：P 专用 CLI 参数入口（12:36–12:38）

- 开工前四台 md5 与预期一致：`common.env` 全为 `b47783ad…`；`start_3m.sh` 甲两台 `dc80c9a2…`、丙两台 `7e2f5414…`。丙两机 8 卡显存均为 0、
  无 vLLM / `run_case_3m` 进程。
- 按 §2.2 改四台 `start_3m.sh`（备份 `start_3m.sh.pre_pargs`）。丙的文件比甲少 `UKV_D_ENV` / `UKV_D_PROFILER_DIR` 几行，头注释上下文不同，
  所以甲、丙各用一份 patch。改后 md5：甲两台 `c287e3cf…`，丙两台 `e1021059…`；四台 `bash -n` 通过。本机核对展开：
  `UKV_P_EXTRA_ARGS` 为空时不产生参数（`set -u` 下空数组无报错），经 `UKV_EXTRA_ENV=UKV_P_EXTRA_ARGS=...` 间接传入同样生效。
- 两半一致的核对：`run_case_3m.py` 用 `shlex.quote` 把所有 `UKV_*`（含 `UKV_EXTRA_ENV`）写进 `env_b.sh`；L1 运行中 B 机
  `pgrep -af "serve.*no-async-scheduling"` 命中 P 的 serve 进程；无头节点的 `prefill_b.log` 也打印 "Asynchronous scheduling is ..."，
  所以 `check_l1.sh` 直接用两份 P 日志核对（§2.3 第 2 条的退路不需要）。

### 7.2 步骤 2：q15 脚本与 L1（丙对，`runs3m/q15_psync_1105/`）

- 由 q14 复制 7 个脚本。`common.sh`：`R` 改为 q15，加 `K2GREF`、`PSYNC`。`check_l1.sh`：去掉键索引检查，换成四份日志的异步调度
  开关计数（P 两份须 disabled ≥ 1 且 enabled = 0，`decode.log` 反之）+ `env_b.sh` 含 `--no-async-scheduling` + post-dispatch 一行。
  `analyze_agx.sh`：以 q14 的 `analyze_k2g.sh` 为底（`quick3_forced.sh`），对照改为 `k2g=$K2GREF a1=$X`，加 `pp_bcast.txt`，
  `load_idle.py` 存在时加 `load_idle.txt`；`store_ops.py` 改用 `$PY`。`driver.sh` 按 §2.3 第 4 条。
- 负向测试：把 q14 的 `k2_l1`（异步调度开）链接进来跑新 `check_l1.sh`，探针与日志通过、开关核对判 FAIL，符合预期。
- driver 12:38:21 启动。**L1 `a1_l1` 12:52 PASS**：探针 10/10 答对、`same_as_ref` 10/10、store 命中每轮 64512；Traceback 5 / 12 / 4 / 0
  均在关停之后，错误行 0；`prefill.log` / `prefill_b.log` 异步调度 disabled 3 / 1、enabled 0，`decode.log` enabled 3。
  探针 TTFT：短提示组 A 与 k2_l1 持平（2.1–2.5 s），长提示组 B 6.8 s（k2_l1 7.4 s）。
- AgentX `a1_m3_p64` 12:53:08–14:17:57（`failed=0`），14:18 自动分析完成。热身中 P 的 EngineCore 为 disabled、D 为 enabled，
  含末块的步正常流过两级（没有出现两半不一致导致的 NCCL 卡死）。

### 7.3 步骤 3：`diag_why/load_idle.py`（丙 A `$A/diag_why/`，本机 `/dockerdata/agentx_repro/diag_why/` 副本，md5 `2e34c8c2…`）

按 §3.2 实现，有两处口径与原文不同，均为对上数据所必需：

1. **worker 记录缺 `end`。** 8 个 worker 共 4224 条加载记录中 129 条没有 `end`：诊断钩子的竞争——读线程标记完成后，带等待的晚查立刻
   被唤醒、报告并弹出记录，钩子随后写的 `end` 落进一条永不报告的新记录。此时读完与报告相差几毫秒，脚本以 `reported` 代替 `end`
   （否则 32 个请求凑不齐 8 条记录，"无在途加载"会占 12%）。
2. **[B] 的时间切分。** 按原文"空步时间片 ∩ 第 0 级执行空隙"只得 190 s，比 [3] 少 23%。差额是 [3] 按比例分摊、而交集不覆盖的两段：
   空隙起点到第一条空步记录（约 20 s），以及结束空闲的那次 `schedule()`（37 s，约 0.28 s / 次）与它派发到第 0 级开始执行（10 s）。
   改为把整段执行空隙按"此刻之前最近一次 `schedule()` 的队列状态"归类（前缘用上一个 token 步的状态，后缘并入最后一个空步），
   loading 为 241 s，与 [3] 的 248 s 差 −3%。

§4 的两条一致性：[A] 的 9 个时刻点做单调钳位，阶段之和恒等于"准入 → 第 0 级首算开始"，钳位量 ≥ 50 ms 的只有 1 / 522 个请求
（等执行段）；[B] 与 [3] 差 −3%。都在容差内。另外，[3] 的各类（empty 113、other 73、alloc_fail 43、no_record 6 s）逐项复刻一致。

### 7.4 k2g 的拆解结果（`k2g_keys2_gc_m3_p64/load_idle.txt`）

**[A] 每个加载请求（窗口内准入、生命周期完整的 522 个；秒）：**

| 阶段 | mean | p50 | p90 | 合计 |
|---|---|---|---|---|
| 派发等待（准入 → 8 个 worker 最晚入队） | 2.66 | 2.74 | 4.81 | 1387 |
| 读线程排队 | 0.02 | 0.00 | 0.02 | 10 |
| 读取 | 0.38 | 0.35 | 0.63 | 196 |
| 等报告 | 0.69 | 0.51 | 1.37 | 362 |
| 回到调度器（最晚报告 → 得知） | 0.57 | 0.39 | 1.35 | 296 |
| 等提升 | 0.84 | 0.09 | 0.72 | 437 |
| 等调度（提升 → 首次调度它的那次 `schedule()` 结束） | 1.10 | 0.34 | 3.95 | 575 |
| 等执行（→ 第 0 级开始执行） | 0.26 | 0.05 | 1.08 | 137 |
| 合计（准入 → 第 0 级首算开始） | 6.51 | 5.68 | 12.16 | 3401 |

背景：到达 → 准入 mean 5.42 s、p50 0.33 s。合计比 `cmp_samestep` [2] 的 6.06 s 多约 0.45 s，因为终点取第 0 级执行开始而不是调度起点。

- **加载命令发得很晚。** 加载在 worker 的 `get_finished()` 里（前向发射之后）才交给读线程，而 eager 模式下这一刻接近步末：368 个在
  token 步里准入的加载，第 0 级入队比该步开始执行晚 1.22 s（p50 0.77），第 1 级晚 1.57 s（p50 1.24）；准入 → 该步在第 1 级开始执行
  还要 1.82 s。于是 token 步准入的派发等待均 3.37 s，空步准入的只有 0.95 s；89% 的加载最晚入队的是第 1 级。

**[B] 加载中空闲 241 s 按"进度最靠前的在途加载"所处阶段归因（[C] 的上界即同一列按 [3] 缩放）：**

| 阶段 | 秒 | 占比 | 其中主线程在 `schedule()` / `update_from_output()` / 派活后工作 / 等 worker 输出 |
|---|---|---|---|
| 派发等待 | 59.7 | 25% | 9.8 / 5.2 / 4.0 / 40.7 |
| 回到调度器 | 58.3 | 24% | 8.2 / 33.5 / 3.7 / 12.8 |
| 等调度 | 36.8 | 15% | 34.0 / 0.8 / 0 / 2.0 |
| 读取 | 32.7 | 14% | 2.1 / 5.8 / 1.6 / 23.1 |
| 等报告 | 28.8 | 12% | 2.0 / 5.1 / 1.0 / 20.7 |
| 等执行 | 9.2 | 4% | 0 / 0 / 1.3 / 7.8 |
| 等提升 | 6.3 | 3% | 2.4 / 1.6 / 0.3 / 2.1 |
| 无在途加载 | 8.8 | 4% | 8.8 / 0 / 0 / 0 |
| 合计 | 241 | | 67.4 / 52.0 / 11.9 / 109.3 |

- **一半以上是主线程在忙。** 241 s 里主线程在 `schedule()` / `update_from_output()` / 派活后工作共 131 s，闲着等 worker 输出 109 s。
  "回到调度器"里 33.5 s 是主线程正在处理那份带回完成报告的输出：token 步输出里，KV 传输完成要到 `update_from_output()` 开始后
  均 0.38 s 才处理（它在逐请求处理之后，scheduler.py 约第 2742 行），空步输出只要 0.07 s。"等调度"几乎全在结束空闲的那次
  `schedule()` 里。注意：单把 KV 完成的处理挪到 `update_from_output()` 开头没有用——提升发生在下一次 `schedule()`，它总要等整个
  `update_from_output()` 返回。
- **派发等待的 59.7 s 里：** 第 0 级已入队、B 正在算准入那一步 30.9 s（第 1 级的加载要等 B 上该步前向发射完才发出）；第 0 级未入队、
  B 空闲 14.1 s；第 0 级未入队、B 在算 7.5 s；第 0 级已入队、B 空闲 7.1 s。按主线程状态看，其中 19 s 主线程在忙（准入那一步
  还没派出去或排在其它主线程工作之后）。
- **假设检验（§3.3）：** 读本身小——读取 + 排队只占 14%，属实；"等报告"不算小（12%），带等待的空步晚查几乎全落在加载空闲里
  （A 18.7 / 19.5 s、B 22.1 / 24.6 s），另有一半发生在 B 正在算 token 步时（报告要等该步结束）；"有新请求没算"不成立——
  与 `new_not_reached` / `new_visited_unscheduled` 同现的只有 8.0 s（3%），232.7 s 是只剩加载。
- 其它：加载空闲中同时在途的加载数 0 / 1 / 2 / 3 / 4+ 占 4% / 32% / 30% / 12% / 22%；131 个空闲段里 127 个以已加载请求的首算结束
  （237 s），4 个以新请求结束。分配失败的 45 s 里 39 s 也有加载在途，主要在"等调度"（28 s：已提升但分配失败）。

**判定（§3.4）：** 主导阶段是派发等待（25%）与回到调度器（24%），其次是等调度（15%）；三者合计 64%，而且其中主线程占比高。
A1 上复核结构不变（7.6）。下一步设计方向：

1. **加载提前发起（上界约 60 s）。** 最小改动是把 store 加载从 `get_finished()` 挪到 `start_load_kv()`（步开始、前向之前），每级省掉
   约 0.8–1.6 s 的"前向发射"时间，也覆盖"第 0 级已入队、B 在算"的 31 s；风险是读线程与前向的内核发射争 CPU / GIL（上游把它放到
   前向之后的原因），需微基准。更彻底的是准入后立即带外推给 8 个 worker（同提前安装 `_flush_pending_peer_fetch_installs`），
   还能省掉准入那一步流到 B 的 1.82 s，但 worker 的忙循环串行处理 RPC，要另开监听线程，改动大。
2. **加载完成后尽快再调度（上界约 100 s：回到调度器 + 等调度 + 等提升）。** 主线程是瓶颈：P 空闲且有加载完成时，先处理
   KV 完成并跑 `schedule()`，把该输出里结束请求的重活推到派活之后（K6 派活后工作的延伸）；或继续压 `update_from_output()` /
   `schedule()` 本身。`UNIFIED_KV_DRAIN_BEFORE_SCHEDULE` 解决的是"输出没取"，而这里输出已在处理中，预计帮助有限。
3. **读取 / 等报告（约 60 s）** 排后：store 读本身 0.38 s；报告侧可把空步晚查从"等本步全部加载"改为"有加载完成即返回"。

### 7.5 步骤 4：A1 结果与决定（`runs3m/q15_psync_1105/a1_m3_p64`，对照 k2g）

| 项 | k2g | a1 | 判据 |
|---|---|---|---|
| 正确性：请求错误 / 取消 | 0 / 0 | **3** / 0（`proxy_prefill_failures=3`） | 须为 0：**不达标** |
| 正确性：关停前 Traceback（`prefill` / `prefill_b`）、错误行 | 0 / 0、0 | **24 / 12、3**（全部为下述 C4A 错误） | 须为 0：**不达标** |
| store `load_get` 失败键 | 0 | 0 | 达标 |
| 第 0 级末块步后等回传（`bcast_wait`） | 367 步 268 s | 413 步 0 s | < 50 s：达标 |
| 末块步后的满块步（`pp_bcast`）exec p50 / 距上一末级步结束 p50 | 2.73 / 2.16 s | 1.91 / 1.49 s（与中间块后的 1.88 s 持平） | |
| AIPerf 吞吐 / `win_est` | 241.1 / 300.0 | 243.9 / 303.5 tok/s（+1.2%） | ≥ 236：达标 |
| TTFT mean / p90 | 22.6 / 41.7 s | 19.0 / 39.4 s | ≤ 25.6 s：达标 |
| ITL / D batch / 窗口请求数 | 97.9 ms / 29.1 / 601 | 98.9 ms / 29.7 / 622 | |
| 第 0 级（A）：token 步 / exec / GPU / 空隙 | 612 / 1235 / 967 / 564 s | 661 / 1043 / 1042 / 781 s | |
| 末级（B）：token 步 / exec / 空隙 / `sample_tokens` 合计 | 600 / 1444 / 309 / 0.9 s | 650 / 1334 / 463 / 2.5 s | B 新增空闲 154 s < 省下 268 s：达标 |
| 主线程每 token 步 `schedule()` / `update_from_output()`（`census_win`） | 208 / 386 ms | 197 / 363 ms | 略好 |
| 背靠背空等主线程（`gap_split`） | 83 s | 135 s（`schedule()` 72、`update` 50） | 变差：A 不再被回传挡住，主线程露出来 |
| 有空步隔开的空闲：loading / 队列空 / 其它 / 分配失败 | 248 / 113 / 73 / 43 s | 359 / 160 / 106 / 14 s | |
| GC | 无第 2 代 | 无第 2 代；`env_overrides` 有 `UKV_GC_DISABLE_FULL_COLLECTIONS=1` | 达标 |

- **省下的 268 s 去了哪里：** A 的忙时间减 192 s，空闲增 217 s（有空步隔开 +166、背靠背 +52）。B 是更忙的一级（GPU 1334–1444 s，
  A 只有 967–1042 s），A 不再等回传后，更多地等加载、等 B（批队列背压）和等主线程；端到端只得 +1.2% 吞吐，但 TTFT 降 3.6 s
  （末块后那一步变短，请求更早交接）。末级采样后同步拷回 CPU 的代价很小（`sample_tokens` 合计 +1.6 s）。
- **错误的根因（已确认机制）：** 3 个出错请求（i = 88 / 111 / 321）的末块都恰好是 1 个 token（如 120832 外部加载 + 1879 + **1** =
  122712）。indexer 的元数据构建器以 `reorder_batch_threshold = 1`（本配置无投机 token）切分 decode / prefill 行
  （`v1/attention/backends/mla/indexer.py`），1-token 的末块被归为 decode 行，`build_prefill_chunk_metadata` 只对 prefill 行判"末块"，
  warm 候选收集器因此跳过它；
  而调度器的 `_queue_unified_kv_c4a_permutations`（`_runs_final_producer_chunk` 只看 token 区间）照样随该步下发置换请求，worker 在
  `_apply_unified_kv_c4a_permutations` 中对本级所有层 `finalize_partial_warm_pages` 抛 `KeyError: missing warm candidates`，调度器
  "fail closed" 把请求以 `FINISHED_ERROR` 结束。每次 8 个 worker 各一条 Traceback（A 的日志含两级 = 24，B 的日志 = 12）。
- **与 A1 的关系：** 这是 C4A 置换的潜伏缺陷，任何调度模式下遇到 1-token 末块都会失败；1-token 末块本身由预算拼装偶然产生（例如
  同一请求 i=88 在 k2g 里是 `[1875, 4]`、在 a1 里是 `[1879, 1]`，差别来自同批请求 86 用掉 6317 vs 6313 个 token）。但统计上 A1 明显
  更易触发：L5 / k1 / k2 / k2n / k2g 五次异步运行共约 1020 个多块请求，末块 ≤ 64 的 0–4 个 / 次（与均匀余数一致），**没有一个恰好
  是 1**；A1 末块 ≤ 64 的 3 个全部恰好是 1。调度器中没有找到同步调度 + PP 专有的截块分支，成因未查明（7.7 第 2 条）。
- **决定：** 按 §0 不采纳，`common.env` 不改；`start_3m.sh` 的 `UKV_P_EXTRA_ARGS` 入口保留（默认空，无影响）。下一轮见 7.7。

### 7.6 步骤 5：A1 上的拆解（`a1_m3_p64/load_idle.txt`）

**[A]（530 个）：** 准入 → 第 0 级首算 6.51 → **5.16 s**（p50 5.68 → 4.53）。派发等待 2.66 → 1.90、等调度 1.10 → 0.81、等提升
0.84 → 0.68、等执行 0.26 → 0.15、等报告 0.69 → 0.61 s；读取不变（0.38 s）。token 步准入时，第 0 级入队距该步开始执行 1.22 → 0.66 s、
准入 → 该步在第 1 级开始执行 1.82 → 1.36 s：异步模式下末块后的那一步要先阻塞接收采样 token，这段等待也推迟了该步里的加载发起。
§4 的一致性：钳位量 ≥ 50 ms 的 0 个；worker 记录缺 `end` 237 条（同 7.3 第 1 条）。

**[B]：** loading 空闲 [3] 359 s，整段空隙归类 341 s（−5%）。

| 阶段 | k2g 秒（占比） | a1 秒（占比） |
|---|---|---|
| 派发等待 | 59.7（25%） | 79.2（23%） |
| 回到调度器 | 58.3（24%） | 78.8（23%） |
| 等调度 | 36.8（15%） | 53.3（16%） |
| 读取 | 32.7（14%） | 52.9（15%） |
| 等报告 | 28.8（12%） | 45.5（13%） |
| 等执行 / 等提升 / 无在途 | 9.2 / 6.3 / 8.8 | 10.9 / 5.5 / 15.2 |
| 主线程 `schedule()` / `update_from_output()` / 派活后 / 等输出 | 67.4 / 52.0 / 11.9 / 109.3 | 98.2 / 75.2 / 15.3 / 152.7 |

- 每个加载变快了，但空闲段变多（131 → 188 段），因为 A 的步变短、更常在加载完成前就做完手头的活。各阶段占比几乎不变，主线程忙仍占
  55%（189 / 341 s）；"回到调度器"里 47.3 s 是主线程在处理带回报告的那份输出，"等调度"53.3 s 全在结束空闲的 `schedule()` 里。
- 派发等待中"第 0 级已入队、B 在算准入那一步"38.8 s，"第 0 级未入队、B 空闲"23.3 s。
- 与 `new_*` 同现的为 0（全部是只剩加载）；空步晚查几乎全部落在加载空闲里（A 35.1 / 35.5 s、B 34.1 / 36.4 s）。
- **判定不变：** 派发等待 ≈ 回到调度器 > 等调度 > 读取 ≈ 等报告；7.4 的三个方向依次推进，其中方向 2（加载完成后尽快再调度）与
  主线程优化是同一件事，A1 之后主线程（背靠背 135 s + 加载空闲里 189 s）是 P 侧最大的单项。

### 7.7 未完成 / 下一轮

1. **（已完成，做法 (a)，见 7.8）修 C4A 置换的 1-token 末块缺陷（必做，与 A1 / A2 无关）。** 可选做法：(a) 调度器在 C4A 置换开启时避免给 producer 请求留下恰好
   1 个 token 的末块（本块少排 1 个，末块变 2 个 token、走 prefill 行），改动最小；(b) indexer / 收集器对"本块跨过提示末尾"的 decode 行
   也记录候选；(c) worker 缺候选时不置换而不是让请求失败（需确认 D 侧对未置换布局的处理）。修后加单测：末块 1 token 的 producer
   请求置换成功；L1 增加一个构造出 1-token 末块的探针。
2. **查明同步调度下 1-token 末块为何集中出现**（5 次异步运行 0 次、A1 3 次；末块 ≤ 64 的数量相同但全部落在 1）。
3. **（已完成：重跑达标并采纳，见 7.8）A1 的去留：** 修完第 1 条后重跑 A1（同 q15 配置）；正确性归零、性能与本次相当则采纳。若不想动调度模式，则按 §2.4 做 A2
   （保留异步调度、只跳过不需要的回传），但 A2 同样需要第 1 条兜底。
4. **加载路径（7.4 的方向 1–3）** 细化成设计；方向 2 与 `PLAN_mainthread_keys_20261105.md` §7.3 第 4 条合并考虑。
5. 诊断钩子 `diag_why/sitecustomize.py` 的 `end` 竞争（7.3 第 1 条）可在 `_report` 里补写，非必须。

### 7.8 第 1 条的修复与 A1 重跑（2026-11-05 15:20 起；用户选定"调度器避免 1-token 末块，再重跑 A1"）

**改法（`vllm/v1/core/sched/scheduler.py`，补丁 `final_chunk_20261105.patch`，工作区未提交）：**

- `__init__` 新增 `_avoid_one_token_final_chunk = role == "producer" and uses_partial_warm_policy`。条件不只挂 C4A 置换：
  交接本身（`_build_unified_kv_producer_handoff` → `_finalize_producer_warm_pages`）缺候选也会抛 `RuntimeError`。
- 新增 `_cap_before_one_token_final_chunk(request, num_computed_tokens, num_new_tokens)`：对带 `do_remote_decode` 的请求，若本块
  算完后恰好只剩 1 个提示 token，本块少排 1 个（末块变 2 个 token，走 prefill 行）。
- 两处调用：运行中请求在 `max_model_len` 截断之后（减到 0 时走已有的"跳过该请求"分支）；等待请求在 `min(num_new_tokens,
  token_budget)` 之后（减到 0 即本步预算只剩 1，`break`；此时请求仍在等待队列里，只是 peek 未 pop）。
- 覆盖面：消除"多块请求末块剩 1 个 token"（本次 3 例全属此类）。未覆盖"整个请求只需算最后 1 个 token"（前缀命中恰到提示 − 1，
  要求提示 − 1 恰为块边界且全部命中）：以往 6 次运行一次未见；若要兜底，需让 indexer 为跨过提示末尾的 decode 行记录候选
  （须先在 GPU 上确认 decode 路径写出的 top-k 与 prefill 同格式），本轮不做。

**测试：** 新增 `tests/v1/unified_kv/test_producer_final_chunk.py`（8 项，真实 `UNIFIED_KV=1` / `score_topk` / producer 配置，
异步与同步调度器各测）：运行中请求 `[64, 63, 2]`、新请求凑预算时让出 1 个 token、预算只剩 1 时不排且请求留在队首、非交接请求与
`warm_policy=all` / `UNIFIED_KV=0` 时分块不变。改前 5 项失败、3 项（对照）通过；改后 8 项通过。§5.3 回归套件（加
`tests/v1/core/test_scheduler.py`）改前 817 过 / 88 败，改后 825 过 / 88 败，失败集合逐项相同（均为既有失败）。ruff 通过；mypy
的 3 个错误在 HEAD 已有（K 系列代码，非本次改动）。

**新树 `headrb1_keys2fc`**（= `headrb1_keys2` + 上述 `scheduler.py`）：甲 B、丙 A、丙 B 三台 `base=600c4331…`、`new=6a2676da…`，
`scheduler.py` md5 `5cce9ca7…`（基线树的仍为 `49e66d3d…`，硬链接未被改动）。

**重跑（`runs3m/q16_psync_fc_1105/`）：** 脚本同 q15，树换成 `headrb1_keys2fc`，名字 `a1fc_l1` / `a1fc_m3_p64`；分析对照
k2g 与 q15 的 a1，另加 `stage_busy.txt`（两级忙闲）与 `final_chunks.txt`（末块大小分布，`diag_why/final_chunks.py`）。
driver 16:00:18 启动。**L1 `a1fc_l1` 16:17 PASS**（探针 10/10、`same_as_ref` 10/10、store 命中 64512；Traceback 8 / 12 / 4 / 0 均在
关停后；P 两份日志 disabled、D enabled）。AgentX `a1fc_m3_p64` 16:18–17:43，17:44 分析完成。

| 项 | k2g | a1（q15） | **a1fc（q16）** | 判据 |
|---|---|---|---|---|
| 请求错误 / 取消；关停前 Traceback；错误行 | 0 / 0；0；0 | 3 / 0；24 + 12；3 | **0 / 0；0；0**（`clean=0`） | 达标 |
| 多块请求末块 = 1 / ≤ 64 token | 0 / 1 | 3 / 3 | **0 / 0**（修复逻辑本次未被触发） | |
| store `load_get` 失败键 | 0 | 0 | 0 | 达标 |
| 第 0 级末块步后等回传 | 268 s | 0 s | **0 s** | 达标 |
| 吞吐 AIPerf / `win_est` | 241.1 / 300.0 | 243.9 / 303.5 | **245.3 / 305.8**（+1.7%） | 达标 |
| TTFT mean / p90 | 22.6 / 41.7 s | 19.0 / 39.4 s | **17.9 / 35.0 s** | 达标 |
| ITL / D batch / 窗口请求数 | 97.9 / 29.1 / 601 | 98.9 / 29.7 / 622 | 99.5 / 30.1 / 621 | |
| A：exec / 空隙；B：exec / 空隙 / `sample_tokens` | 1235 / 564；1444 / 309 / 0.9 | 1043 / 781；1334 / 463 / 2.5 | 1049 / 755；1371 / **425** / 3.8 s | B +116 s < 268：达标 |
| 主线程每 token 步 `schedule` / `update`；背靠背空等 | 208 / 386 ms；83 s | 197 / 363；135 s | 204 / 373 ms；142 s | |
| GC | — | — | 无第 2 代；`UKV_GC_DISABLE_FULL_COLLECTIONS=1` | 达标 |

`load_idle`（a1fc）：准入 → 首算 5.01 s（k2g 6.51、a1 5.16）；loading 空闲 [3] 331 s，归因派发等待 25%、回到调度器 20%、读取 16%、
等调度 15%、等报告 13%，与 [3] 差 −4%，钳位 ≥ 50 ms 2 个；结构与 7.4 / 7.6 相同。

**决定：采纳。** 2026-11-05 17:50 四台 `scripts3m/common.env` 加 `export UKV_P_EXTRA_ARGS=--no-async-scheduling`（附注释：需
`headrb1_keys2fc` 及以后的树），md5 `b47783ad…` → `541d930f…`，备份 `common.env.pre_psync`。注意：`start_3m.sh` 不区分模式，
**模式 1 / 2（原生 P/D）的 P 也会关异步调度**；与此前的原生模式结果对照时需在命令行覆盖 `UKV_P_EXTRA_ARGS=`。代码修复在工作区
未提交（`final_chunk_20261105.patch`）。

### 7.9 附：Decode 优化分支的 AgentX（`runs3m/q17_decopt_1105/dec_m3_p64`，2026-11-05 18:01–19:45）

树 `headrb1_dec1`（三台 `dc76d028…`）= 分支 `unified_kv_deepseekV4_flash` HEAD `8d6ee6ee9c` + 未提交的 1-token 末块修复；相对
a1fc 的树多了 `af85b05288`（块池命名空间归属，此前未进过压测树）与 4 个 Decode 提交（`d80d13e494` 残留记账、`ddd75539dc` warm
READ 分片、`393cf080a6` 静态 C4A decode、`8d6ee6ee9c` 跳过多余 restore + consumer 默认值）。配置同 a1fc（P 关异步改由
`common.env` 提供，L1 核对两半 disabled）。L1 `dec_l1` PASS。

| 项 | a1fc | dec |
|---|---|---|
| 吞吐 AIPerf / `win_est` | 245.3 / 305.8 | **298.2 / 359.0**（+21.6% / +17.4%） |
| ITL（AIPerf）/ 按 a1fc 批分布重加权 | 99.5 / 97.9 ms | **72.3 / 75.0 ms**（−27% / −23%） |
| D batch / D GPU / D kv | 30.1 / 70% / 0.68 | 26.0 / 84% / 0.56 |
| 窗口请求数 / 每会话周期 | 621 / 185 s | 722 / 160 s |
| 64 会话：P / D / 服务端外 | 6.2 / 30.0 / 27.8 | 8.2 / 25.8 / 30.0 |
| TTFT mean / p90 | 17.9 / 35.0 s | 20.5 / 38.5 s（P 每秒多收 16% 请求） |
| D 跳过的 restore / restore 归档 | 0 / 1384 | 790 / 6 |
| P 主线程每 token 步 `update_from_output()` | 373 ms | 424 ms |
| 正确性 | 全 0 | 错误 0；取消 2（AIPerf 宽限期到时取消的在途请求，`grace_period_timeout=True`）；关停前 Traceback 0、错误行 0 |

本机单测（分支相关 9 个文件）：443 过 / 41 败；其中 38 个是池保守默认开启导致的既有测试环境失败（`test_config.py` 30 个与
§5.3 基线相同，`test_single_type_kv_cache_manager.py` 8 个同类），3 个是 `test_archive_scheduler.py` 的假 worker
（`SimpleNamespace`）缺 `ddd75539dc` 新增的类属性 `_pending_warm_posts`——生产类有类级默认值，只是测试假对象未同步。**L1 `a1fc_l1` 16:17 PASS**（探针 10/10、`same_as_ref` 10/10、store 命中 64512；Traceback 8 / 12 / 4 / 0 均在
关停后；P 两份日志 disabled、D enabled）。AgentX `a1fc_m3_p64` 16:18 起跑。
