# 报告：mode9_atrex 合入（W1）与 PP 解码主机侧空泡（W2），2026-11-06 夜 – 11-07

计划：`pd_dsv4_run/PLAN_host_prep_overlap_atrex_20261106.md`。过程记录：`/dockerdata/ppbubble_val/STATUS_w1w2_20261106.md`。

---

## 0. 结论

（随结果更新，见文末 §8 时间线）

---

## 1. 机器与配置

| 角色 | 机器 | 用途 |
|---|---|---|
| 模式 3 / 模式 2 | 太极 8b1d89cc 的 8 台，分 4 对：pa 129.54+128.59、pb 25.24+129.138、pc 129.189+24.137、pd 128.93+130.4 | AgentX p64、1800 s 窗口 |
| Flash A/B 环 1 | 本机 128.166（8b1d89f7） | 交替 A/B、nsys、H0 |
| Flash A/B 环 2 | 25.181（8b1d8047），`/dockerdata/abenv` | 交替 A/B、W1 验证、py-spy |

远端脚本：A 机 `/dockerdata/ukv3m/agentx_repro/runs3m/q19_atrex_1106/`（本地副本 `/dockerdata/ppbubble_val/atrex_remote/q19/`）。

| 树 | 内容 | 远端名 |
|---|---|---|
| `tree_frozen13` | ppbubble（未提交改动冻结时），异步元数据默认开（运行时显式关） | `ppb13` |
| `tree_frozen14` | `ukv-ppb-atrex` = ppbubble 分拆提交 + atrex 5 个提交 + 测试替身修复（`9fdf8bce88`），扩展 `ext_atrex` | `ppb14` |
| `tree_frozen15` | `tree_frozen14` + H0 插桩（`1eecf2ccee`）+ H1a 开关（= `69b2fd7a1d` 的代码，测试除外） | `ppb15` |
| `tree_frozen16` | `tree_frozen15` + H1c 事件复用开关（未提交） | — |

模式 3 的公共配置：D cadence（`UKV_D_EXTRA_ENV=VLLM_V1_PP_DECODE_CADENCE=1`）、D 不开 EP（`UKV_D_NO_EP=1`）、`VLLM_PP_ASYNC_METADATA=0`、K6 post-dispatch、L5 配置；atrex 树另加 `UNIFIED_KV_PEER_FETCH_ROW_ENGINE=candidate` 与 `CUT=4`（3+1 常驻 CTA），ppb13 用 `CUT=5`。

---

## 2. W1：mode9_atrex 合入 ppbubble

### 2.1 分支

`ukv-ppb-atrex`（worktree `/dockerdata/wt-ukv-atrex-ppb`）：`ukv-q2opt-ppbubble`（W0 分拆后顶端 `759f03d5aa`）之上重放 atrex 的 5 个提交（`aba09abfeb`…`7c4a98d51a`），加 `9fdf8bce88`（两个测试替身没跟上 ppbubble 的接口：`sync_parked_block_ids`、`steady_decode_refresh_writes_block_table`）。之后是 W2 的 `1eecf2ccee`（H0）、`69b2fd7a1d`（H1a）。备份分支 `backup/mode9_atrex-pre-rebase-20261106`。

扩展重编到 `/dockerdata/ppbubble_val/ext_atrex`（`unified_kv_lru`、`unified_kv_peer_fetch`，`unified_kv_detect` 取自 venv），venv 共享 `.so` 未动。

### 2.2 正确性

| 项 | 结果 |
|---|---|
| 内核单测 `tests/kernels/test_unified_kv_peer_fetch.py`（8 卡） | 114 passed、2 skipped、0 failed（atrex 单独为 112 + 2；多出的 2 个来自 ppbubble） |
| 逐 token 等价（Qwen3-0.6B PP2、batch-invariant、cadence） | 普通组 96/96（0 抢占），抢占组 96/96（4 抢占） |
| UKV 单测（`UNIFIED_KV_CONSERVE_POOL=0`） | lru_cpp 355 passed / 1 failed；placement、stacked block table、per-layer block tables、协商、cadence 共 245 passed / 2 failed |
| 远端 L1 探测 | pa、pd、pb（ppb15）均 PASS（cadence 只在 D、P 关异步调度） |

剩下 3 个单测失败都不是 rebase 引入的，已用两条原分支的源码叠在同一扩展上对照：

- `test_peer_fetch_negotiation.py` 的 2 个：atrex 原分支、ppbubble 原分支同样 2 failed / 14 passed。前一个用例期望 `handle_notification(fault)` 抛 `RuntimeError`，实际被锁存（latch），未消费的故障又被下一个用例取到，属于连锁失败。
- `test_admission_worker_affinity_can_be_disabled`：三棵树单独跑、按 `-k affinity` 跑都通过，整文件跑才失败（前一个钉核用例的 admission 线程还活着，被按线程名读到），是用例间污染。

微基准 `bench_peer_fetch_rows.py`（v42 约 1.15×）未能复现：atrex 当时用的 hot/lru bs32–128 录制不在本批机器上；本地 `L3_rec` 是 bs3–4 且带 padding 行，与 bench 的格式不兼容；`RB_2rec` 只有 bs=1。正确性由内核单测里的逐字节校验覆盖。

### 2.3 R1（模式 3，ppb14）

| 运行 | 机器对 | 树 / 配置 | 吞吐 tok/s | 窗口内估计 | TTFT s | ITL ms | 请求 | err / cancel | 日志 |
|---|---|---|---|---|---|---|---|---|---|
| pb_base | pb | ppb13，CUT 5（= q18 ppbnoep） | 336.6 | 403.7 | 25.3 | 55.6 | 756 | 0 / 0 | clean |
| pa_r1 | pa | ppb14，CUT 4，candidate | 340.8 | 410.1 | 23.0 | 57.3 | 768 | 0 / 0 | clean |
| pd_r1 | pd | 同上 | 332.0 | 400.3 | 23.0 | 59.3 | 754 | 0 / 0 | clean |
| pc2_m2 | pc | 模式 2（headrb1_dec1） | 339.6 | 419.1 | 8.0 | 69.3 | 796 | 0 / 1 | clean |

- 两次 R1 的 TTFT 都是 23.0 s，比 ppb13 基线的 25.3 s 低 9%，与 atrex 改在 P 端（拷贝引擎 4+1 → 3+1 CTA，P 多出一个 SM、行引擎更快）一致。
- 吞吐两次相差 2.6%（340.8 / 332.0），超过计划里同配置复测 0.3–1.4% 的波动；ITL 也不同（57.3 / 59.3 ms），说明这批机器对之间有差异，跨机器对比较吞吐不可靠。第二轮改成同机器对配对比较（§5）。
- 同实例模式 2 是 339.6（比之前沿用的 334.8 / 336.2 高约 1%）。R1 均值 336.4，与模式 2 的差距在 3% 以内，按计划补跑模式 2 与复跑。

---

## 3. W2：主机侧空泡

### 3.1 原理

两级流水线加反馈环：PP0 的 forward(k) → 激活 → PP1 的 forward(k) 与采样 → token 环 → PP0 的 forward(k+2)。GPU 在两次 forward 之间空闲，只有两种来源：等依赖（激活、token、流等待），或等主机把下一次 forward 的第一个 kernel 发出来。后者取决于主机在 forward(k) 下发完后还要串行做多少事（forward 后收尾、采样 RPC、元数据收发、下一步准备），以及下发完那一刻主机领先 GPU 多少。两条杠杆：减少这段串行工作量，或把它挪到 GPU 仍有排队工作的时间里。

### 3.2 H0：无 profiler 的逐步主机时间线

`VLLM_HOST_STEP_TRACE=1`（`vllm/v1/worker/host_step_trace.py`，提交 `1eecf2ccee`）：worker 主循环和 runner 内 20 个打点，每 400 步打印相邻打点的平均间隔；forward 前后两个 CUDA event 给出 GPU 跨度与之前的空闲，按"上一次 forward 已在 GPU 上完成时主机才开始下发"划为主机型，否则为依赖型。`h0_summary.py` 只取每步都有 forward 的平台期窗口。

Flash 本地 C 配置（D 不开 EP）平台期，步周期 13.84 ms：

| 段（ms/步） | PP0 | PP1 |
|---|---|---|
| 等上一级元数据（gloo `recv_object`） | — | 1.34 |
| drain + `_update_states` | 0.66 | 0.68 |
| `_prepare_inputs` | 1.02 | 1.08 |
| 注意力元数据 | 0.96 | 1.01 |
| `_preprocess` → forward 开始 | 0.55 | 0.86 |
| forward 下发 | 6.82 | 7.38 |
| forward 后 → 返回 | 0.35 | 0.56 |
| 发送激活（同步元数据会合） | 2.69 | — |
| 采样 RPC | 0.66 | 0.86 |
| GPU 跨度 / 主机型空闲 / 依赖型空闲 | 12.37 / 1.16 / 0.32 | 11.89 / 1.21 / 0.74 |

计划 §W2 的三个设计问题：

- (a) RPC 入队顺序：开 cadence 时 batch queue 深度是 `pp_size + 1 = 3`（`VllmConfig.max_concurrent_batches`）。PP0 执行第 j 步时，`execute_model(j+1)` 在 `output(j-2)` 返回、引擎重新调度后入队，通常在 PP0 下发 forward(j) 期间就已在队列里；PP1 的下一步 RPC 更早。O2 的"预取下一条 RPC"在两级上都可行。
- (b) forward 内的主线程等待：nsys 归因到 `_forward_decode_split` 的 `pthread_cond_clockwait`（PP1 0.84、PP0 0.44 ms/步）与 `sem_wait`（0.45 / 0.26）。py-spy 行级显示最大的一处是 `retire_staging_partition`（暂存分区复用前等写回规划把上上层的拷贝入队），这是 REPORT_pp_a2_followup §2.4 已知的流控等待。
- (c) PP0 的 `_pp_receive_prev_sampled_token_ids_to_input_batch`：`run_host_slack_tasks` 0.07 ms、token 环 `receive` 0.34 ms（侧流 NCCL 广播，主机不阻塞）。

开销：交替 3+3，A 27.60/27.48/27.76，开 trace 28.51/27.49/28.31（+0.49 ms，+1.8%，约 1.5 个标准误）。之后把每步新建 CUDA event 改为事件池。

### 3.3 forward 前的主机时间有多少在关键路径上

探针 `UKV_INJECT_PREP_SPIN_MS`（forward 前空转，两级都注入），机内交替 3+3：

| 机器 | 注入 | 基线均值 | 注入均值 | ΔTPOT | 斜率（完全关键 = 2） |
|---|---|---|---|---|---|
| 本机 | 2 ms/步 | 27.91 | 29.41 | +1.50 | 0.75 |
| 25.181 | 1 ms/步 | 27.67 | 28.32 | +0.66 | 0.66 |

forward 前的主机时间约三分之一在关键路径上。REPORT_pp_a2_followup §5"削减主机工作不降 TPOT"的结论当时被相位失衡的 28.x/30.x 双档噪声掩盖，相位均衡后不再成立。分级注入（只 PP0 / 只 PP1）见 §3.6。

### 3.4 H1：削减或挪走空泡窗口里的主机工作

热点来源：py-spy 行级（25.181，PS14_C，200 Hz、20 s）与 nsys（A2_nsys_C）。

| 项 | 位置 | 每步 | 处理 |
|---|---|---|---|
| 写回描述符内联构建 | `prepare_unified_kv_writeback_step` → `_build_writeback_step_entries`（native `prepare_writeback_step`） | 约 0.3 ms，forward 前 | **H1a**：推迟到第一个 C4A 层 |
| CUDA event 创建/销毁抢驱动写锁 | PP1 `sample_tokens` 4 建 3 销；两级 NCCL `isend`/`irecv` 各 1；PP0 token 环 `record_event` | PP1 约 0.6 ms、PP0 约 0.4 ms（`pthread_rwlock_wrlock`） | **H1b** `TORCH_NCCL_CUDA_EVENT_CACHE=1`；**H1c** `VLLM_STEP_EVENT_POOL=1` |
| admission 规划 lane 排队 | `retire_staging_partition` | forward 内约 1 ms | `UNIFIED_KV_ADMISSION_WORKERS=2`：**+5.3 ms TPOT**（27.42 → 32.37 / 33.04），否决 |
| steady refresh 逐 builder、`_commit_block_table` 的单元上传、PP1 `sync_and_gather` | 准备阶段 | 0.4 / 0.2 / 0.19 ms | 未做 |

H1a（`UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1`，提交 `69b2fd7a1d`）：forward 前只放本步标记，第一次 `get_prepared_writeback_layer` 构建全部条目并缓存。它发生在第一个 C4A 层提交本步任何 admission 之前，读到的状态与 forward 前相同；捕获期、profile 期、pin 版本校验、步重置时清除都不变。新增单测 `test_step_preparation_can_defer_to_first_layer`。

H1c（`VLLM_STEP_EVENT_POOL=1`，未提交，`tree_frozen16`）：异步输出拷贝的 `torch.Event` 在 `get_output()` 同步后归还空闲列表（输入批次保留它给 logits processor 用时不归还）；token 环接收的 `ready` 事件在 `wait_event` 入队后归还。

本地 A/B（C 配置，机内交替 3+3，TPOT ms）：

| 实验 | 机器 | 基线 | 开关 | 均值差 |
|---|---|---|---|---|
| H1a 延迟构建 | 25.181 | 27.88 / 27.84 / 27.48 | 26.99 / 27.04 / 26.93 | −0.74（−2.7%） |
| H1a 延迟构建 | 本机 | 27.42 / 27.56 / 27.77 | 26.58 / 27.52 / 27.42 | −0.41（−1.5%） |
| H1b NCCL 事件缓存 | 25.181 | 27.71 / 27.78 / 27.94 | 28.04 / 27.58 / 27.66 | −0.05（无差别） |
| H1c 事件复用 | 25.181 | 27.97 / 28.02 / 28.24 | 27.84 / 27.63 / 28.13 | −0.21（−0.7%，三对均为开关组更低） |
| admission 2 lanes | 本机 | 27.42 | 32.37 / 33.04 | +5.3（否决，提前停止） |

改动前后的 H0 时间线（本机，`H0_trace_r0` 对 `H0_trace_after` = tree_frozen16 + H1a + H1c，ms/步）：

| 段 | PP0 前 → 后 | PP1 前 → 后 |
|---|---|---|
| `_preprocess` 之后 → forward 开始 | 0.53 → 0.16 | 0.57 → 0.16 |
| forward 结束 → 返回 | 0.35 → 0.22 | 0.56 → 0.35 |
| 主机型 GPU 空闲 | 1.16 → 0.86 | 1.21 → 0.79 |

两次运行选中的平台期窗口批组成不同（后者 GPU 跨度小约 2 ms），步周期等绝对值不可比，上表只取与批大小关系弱的段。

H1a 的收益超过按 §3.3 斜率的推算（0.3 ms × 0.7 ≈ 0.2 ms）：构建被挪到第一个 C4A 层后，正好落在 forward 内原本要等写回规划的空档里，几乎不占额外主机时间，同时两级 forward 前的窗口各缩短约 0.35 ms。

### 3.5 H2（prep(k+1) 与 forward(k) 重叠）为什么本轮没有完整实现

- 主线程不是 CPU 打满：nsys 下 PP1 主线程约 80% 在忙，其余是 forward 内的流控等待（约 1.3 ms/步）和元数据会合等待（约 1.2 ms/步）。重叠只能利用这些等待。
- 不变量 1 卡住了最大的一块：forward(k) 期间 admission 线程还在给本步的 CPU 块表打补丁，`_update_states(k+1)` 必须在这些补丁 drain 之后才能开始，所以 `_update_states` / `_prepare_inputs` 的主体最早只能在 forward(k) 的 admission 全部 drain 之后执行，进不了 forward(k) 内的等待点。能提前的只有不读块表的部分（元数据主机构建的一部分、写回描述符）。
- 辅助线程（O3）不可行：`UNIFIED_KV_WRITEBACK_ASYNC_PREPARE` 已经实测过，辅助线程的 Python 工作抢 GIL，ITL 反而变差 0.3–1.3 ms。
- 因此本轮做的是 H2 里可以安全落地的子集：把不依赖块表、只需在第一个用到它的层之前完成的工作，从 forward 前挪进 forward（H1a）。下一步若继续，候选是把 NIXL `start_load_kv`（只为新到请求下发异步读，约 0.13 ms，按到达突发）和元数据里与块表无关的主机部分同样推迟。

### 3.6 分级探针：哪一级的 forward 前主机时间更关键

`tree_probe15`（只用于探针，不进分支）给注入加 PP rank 过滤 `UKV_INJECT_PREP_SPIN_PP`，本机 2 ms/步，交替 3×3：

| 注入 | TPOT ms | 均值 | Δ | 斜率 |
|---|---|---|---|---|
| 无 | 27.61 / 27.82 / 28.08 | 27.84 | — | — |
| 只 PP0 | 28.49 / 28.71 / 28.70 | 28.63 | +0.80 | 0.40 |
| 只 PP1 | 29.26 / 28.96 / 29.33 | 29.18 | +1.35 | 0.68 |
| 两级（§3.3，另一组基线） | — | — | +1.50 | 0.75 |

PP1 的敏感度约为 PP0 的 1.7 倍，与 H0 的预算一致：PP1 每步主机实际工作（约 12.5 ms）超过它的 GPU 计算（11.9 ms），是环路的绑定约束。后续削减应优先 PP1（采样路径、`_preprocess` 的激活同步、元数据）。

---

## 4. 远端模式 3：R2 候选

| 运行 | 机器对 | 树 / 配置 | 吞吐 tok/s | 窗口内估计 | TTFT s | ITL ms | 请求 | err / cancel | 日志 |
|---|---|---|---|---|---|---|---|---|---|
| pb_base | pb | ppb13，CUT 5 | 336.6 | 403.7 | 25.3 | 55.6 | 756 | 0 / 0 | clean |
| **pb_h1a** | pb | ppb15 + D `UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1`（atrex + H1a） | **348.5** | 413.4 | 22.5 | 56.2 | 778 | 0 / 0 | clean |

同机器对：+3.5% 吞吐、TTFT −11%、ITL 持平（+1%）。比同实例模式 2（339.6，pc 对）高 2.6%，比之前沿用的模式 2（334.8 / 336.2）高 3.7–4.1%。pb_h1a 同时包含 atrex 与 H1a；pb 上的 R1 被按"不跨机器对重复"取消，无法在 pb 上把两者拆开。ITL 没有变化（55.6 → 56.2 ms），③ 的吞吐收益来自 P 端。

---

## 5. Pro D 的逐步主机时间线（pb_trace，2026-11-07 02:58）

配置同 pb_h1a，D 端另开 `VLLM_HOST_STEP_TRACE=1`，AgentX p64 窗口缩到 900 s（03:40:50–03:55:50），只统计窗口内的时间线（`prof12/h0_window.py`，以 A 机 decode 日志的 INFO 时间戳定位）。本次 ITL 53.7 ms，D 平均运行请求 20.6。Pro 61 层切分 [31, 30]，PP0 有 15 个 C4A + 16 个 C128A 层，PP1 有 15 + 15。

| ms/步 | PP0（A 机，GPU 4–7） | PP1（B 机） |
|---|---|---|
| 步周期 | 25.90 | 25.87 |
| GPU forward 跨度 | 23.68（91%） | 20.71（80%） |
| 主机型空闲 / 依赖型空闲 | 1.51 / 0.70 | 1.85 / 3.31 |
| forward 下发 | 19.62 | 17.59 |
| 等上一级元数据 | — | 3.48 |
| drain + update + prepare + 元数据 + 进入 forward | 0.37 + 0.33 + 0.94 + 1.10 + 0.24 | 0.22 + 0.34 + 0.93 + 1.12 + 0.43 |
| forward 后 | 0.36 | 0.49 |
| 发送激活（gloo 同步元数据，跨机） | 1.02 | — |
| 采样 RPC 内：NIXL warm-read 空闲点任务 | 0.80 | — |
| 等引擎下发下一步 RPC | 0.79 | 0.59 |

- PP0 是瓶颈级（GPU 跨度比 PP1 多 3.0 ms），它的主机型空闲 1.51 ms/步直接在关键路径上；PP1 有 3.3 ms/步在等 PP0，主机空闲被这部分余量盖住。
- PP0 在 forward(k) 下发完到 forward(k+1) 开始之间的串行窗口约 6.2 ms，而下发完时 GPU 还剩约 4.1 ms 的工作，差值约 2.1 ms，与测到的 1.51 + 0.70 一致。
- 窗口里约 2.6 ms 不是计算：跨机 gloo 元数据会合 1.02 ms、放错位置的空闲点任务 0.80 ms（它假设 PP0 会在这里阻塞等 token 广播，而 token 环接收已改为非阻塞）、等引擎下一条 RPC 0.79 ms。准备与元数据约 2.95 ms 是实打实的 CPU 工作。

---

## 6. Pro D 归因（pb_attr2，nsys + py-spy，2026-11-07 05:05–05:08）

D 端在 `nsys launch` 下运行（`start_3m.sh` 新增 `UKV_D_WRAP`，pb 两台已打补丁，备份 `.pre_dwrap`）；平台期 4 s 窗口（148 步），两台各一份报告，按级分别分析（两台时钟不同域）。py-spy 采引擎进程与两级 TP0 worker 各 20 s。坑：SM 扣减垫片（`LD_PRELOAD`）拦截 `cudaDeviceGetAttribute` 后与 nsys 注入冲突，D 启动失败（Marlin repack 读到共享内存上限 0）；垫片在 consumer 上本就不生效，归因运行里给 D 清空 `LD_PRELOAD`。

nsys 下每步（含 profiler 开销约 2 ms）：

| | PP0 | PP1 |
|---|---|---|
| 步周期 / GPU 计算 | 28.18 / 24.73 | 27.25 / 21.62 |
| 主机型 / 依赖型空闲 | 1.36 / 0.72 | 0.61 / 3.72 |
| Marlin（MoE） | 14.56 ms，62 次，均 0.235 ms | 12.07 ms，60 次，均 0.202 ms |
| DeepGEMM fp8 GEMM | 3.64 | 4.01 |
| TP all-reduce（multimem） | 1.09 | 0.60 |
| token 环 NCCL 广播 kernel 驻留 | 23.5 ms（覆盖 81%） | 1.3 ms |

**两级 GPU 计算差 3.1 ms 的来源：PP0 的 MoE 与 token 环接收 kernel 抢 SM。** 同一份 trace 里，PP0 与广播 kernel 重叠的 Marlin 调用均 245.3 µs，不重叠的 192.0 µs（+28%）；PP1 上没有这个驻留 kernel，均 202.3 µs。机制：Marlin 的 grid 是 312 个 CTA（4 × 78 SM，单波次），每个 CTA 128 线程、57,088 B 共享内存、119 寄存器，4 个正好占满一个 SM；广播 kernel 虽只有 1 个 CTA，却占 103,808 B 共享内存和 12,288 个寄存器，它所在的 SM 只放得下 2–3 个 Marlin CTA，单波次被打破。按不重叠时的 192 µs 计，PP0 每步 MoE 多花约 2.6 ms；多一层只解释约 0.4 ms。

其余：

- PP0 主机型空闲 1.36 ms/步里，0.77 ms 归因到 gloo `send_object` 的阻塞（p50 0.34 ms、均值 1.53 ms，长尾来自 PP1 偶尔晚到）。
- PP0 主线程 36% 在 `pthread_cond_clockwait`（forward 内暂存分区流控，等写回规划），主机是被节流，不是 CPU 不够。
- 引擎进程只有约 16% 时间在 CPU 上，`schedule()` 均 3.0 ms（p90 4.2 ms），其中 UKV 交接约 0.9 ms、`allocate_slots` 约 1.2 ms；PP0 取 RPC 中位数 61 µs、均值 187 µs，属于少数步的突发等待，平均每步 0.2–0.4 ms。
- warm-read 空闲点任务在 nsys 下只归因到 0.03 ms/步的 GPU 空闲，不是主因。
