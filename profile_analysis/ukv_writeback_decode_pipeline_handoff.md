# Unified KV 写回链路：交接文档（2026-11-03 01:30）

给新 session 用。完整的历史和数据在 `profile_analysis/ukv_dsv4_mode9_atrex_results.md`（§5、§7），这里只放继续工作需要的结论、代码入口和操作方法。仓库在 `a205b93c4` 上，所有改动都**未提交**，site-packages 里的扩展也**没有重装**。

## 0. 现状一句话

**（2026-11-03 03:00 更正，详见 §6）** 原来"decode 每步 6–9% GPU 空闲、根因是 `arm` 处的 join"这个前提不成立。6–9% 是按整个 trace 跨度算的，里面包含 CUPTI 启动时看不见的在途 kernel；稳态步内 GPU 空闲只有 3.4% / 2.2% / 1.7%（bs16/48/80），没有任何大于 100 µs 的空档。主机比 GPU 超前至少 1.4 ms。端到端结果：同步提交（彻底去掉 join）和每步额外 2 ms 主机忙等，ITL 都不变。所以缩短 join 不会降低 ITL，ITL 受 GPU 计算约束。

## 1. 已完成并验证的工作（按时间）

### 1.1 copy mode 9 行引擎：3 拷贝 SM + 1 写回 SM 下修复版 v42 仍最优

当前评测器（带写回尾 CTA、基线为修复后的 V0），各任务最好内核都改为由 `UKV_FETCH_CTAS` 取拷贝 CTA 数：

| 内核（3+1） | 评测集（两次） | 保留集 |
|---|---|---|
| 修复版 v42 `/dockerdata/aka-ops/winner/a2_v42_fetch_ctas.py` | 1.2485 / 1.2483 | 1.2451 |
| B4 | 1.2249 / 1.2245 | 1.2209 |
| A v45（最小移植，4 CTA 专用路径关闭） | 1.2207 / 1.2198 | 1.2121 |
| B3 | 1.2205 / 1.2203 | 1.2172 |

A v45 的 4 CTA 专用路径值约 1.1%，完整移植到 3 CTA 也只到约 1.233。4+1 下修复版 v42 是 1.275 / 1.283。

### 1.2 写回尾 CTA 的正确性问题（已修）

- 生产开守恒池时 grid = 拷贝 CTA + 1 个写回 CTA。原样 v42、B3、A v45 用 `gridDim.x` 推导 CTA 数并按 `blockIdx` 静态分块，会静默丢行；原样 v42 头文件在生产里还会编译失败（`UKV_MASKED_THREADS` 是 256）。
- 修法：契约新增编译期常量 `UKV_FETCH_CTAS`；`contract.py header --ctas` 写进头文件并用 `push_macro` 限定 `UKV_MASKED_THREADS`；生产启动时检查 `persistent_ctas == UKV_ROWS_CANDIDATE_CTAS`。
- 评测器真实运行冻结驱动里的写回 CTA（描述符放 decode 卡），正确性在有、无写回 CTA 两种 grid 下都跑。`render --source-rev WORKTREE` 可从工作区抽取。
- 回接：`pd_dsv4_run/aka_mode9/integrate_winner.sh /dockerdata/aka-ops/winner/a2_v42_fetch_ctas.py <录制目录...>`（11-05 已执行，按默认的 3 个拷贝 CTA；P 端默认就是 3 + 1，见结果文档 §6）。

### 1.3 生产 V0 / MLA 行引擎的幽灵 warp（已修）

认领宽度原来按 `gridDim.x` 算 warp 数，把写回 CTA 的 warp 也算进去。改为驱动传入 `num_ctas`。生产路径 bs8 快 6–9%、bs16 快 3–7%，bs32 以上不变。

### 1.4 写回 CTA 空闲轮询（已修）

描述符在 decode 显存，原来全部线程逐槽 acquire 轮询，每轮拷贝慢约 2.2 µs。改为 warp 0 一次性 relaxed 读全部槽、只对命中槽 acquire、空闲睡 `kUkvWritebackIdleSleepNs = 8000`：开销降到噪声内（+0.08 ± 0.09 µs）。kernel 测试 112 通过、2 跳过；`bench --conserve --verify` 逐字节一致。

### 1.5 写回活跃路径的 P 端（结论：不值得上 AKA）

- 实测（scratch 在 decode 卡）：每描述符约 14 µs 固定开销 + 每条 1.07 µs（512 条 546 µs，约 8.8 GB/s）。设计文档的"每条约 16 µs"是窗口化之前的数字，已更正。
- 写回进行中并发的拷贝轮不受影响。
- 端到端里每描述符 p50 6 条、p90 24 条，应用耗时 p50 26 µs、p99 62 µs，写回 CTA 忙碌约 1.8%。

## 2. 端到端：decode 在等什么

**原理。** decode 的主线程是 GPU 的唯一喂料者。只要它在某处停住、而 GPU 队列里已经没有排好的工作，GPU 就空闲。判断瓶颈要看主线程本身在哪里停，不能看跨线程汇总的等待计数。

**配置。** DSV4-Pro-L31，hot K=4，copy mode 9，按页，守恒池默认开，bs16/48/80。

| bs | ITL ms | 每步提交条目 | 每步等待次数 | 每步等待 ms（所有线程合计） | GPU 空闲 |
|---|---|---|---|---|---|
| 16 | 22.0 | 293 | 13.2 | 14.6 | 6.7% |
| 48 | 39.9 | 632 | 13.4 | 27.8 | 9.0% |
| 80 | 52.0 | 972 | 13.3 | 37.5 | 8.7% |

（"GPU 空闲"一列按整个 trace 跨度计算，包含 profiler 启动的伪影；稳态步内实际是 3.4% / 2.2% / 1.7%，见 §6。）

- transient / descriptor 回退为 0。等待几乎全是 `inputs_retired`（D 端拷贝作业的输入用完），p50 约 1.0 ms、p99 约 2.3 ms。
- **已否定：执行器轮询退避。** 执行器有等待者时轮询间隔从 30 µs 翻倍到 1 ms。临时开关把上限压到 60 µs 做 A/B（同一构建）：ITL 22.0/39.5/52.2 → 22.0/39.4/51.5 ms，GPU 空档照旧。开关已撤回。
- **已否定："主线程阻塞 70%"。** 账本的 `bounded_wait_time_ns` / `blocked_time_ns` 是所有调用 `wait_native` 的线程之和。
- **GPU 空档的结构**（bs48 profile，约每 5 步 12 个，每个约 1.8–1.9 ms）：写回执行器的流（stream 433）跑完一个作业（`ukv_writeback_copy_pages` → `ukv_writeback_patch_inline_kernel` → HtoD 描述符 → `publish_ready_kernel`）→ GPU 空闲约 1.06 ms → 执行器每 1 ms 一次的 48 B ACK 读头（stream 3998，不是原因）→ 再空闲约 0.8 ms → 下一层的 `ukv_mark_group_pages_kernel`（stream 3999）。空档里主线程没有任何 CUDA 调用。
- **py-spy（bs48 稳态 15 s，decode TP0）：**

  | 主线程 | 占比 |
  |---|---|
  | 写回 `arm` → `_join_pending_submit` → `join_prepared_plan`（其中阻塞在 `threading.Event.wait`） | 12.8%（约 9.5%） |
  | 写回主机侧簿记 `prepare_unified_kv_writeback_step`（主要是 `_scan_writeback_step_cohorts`） | 7.3% |
  | `submit_writeback` | 4.6% |
  | 向 P 发布取数计划（`_submit_peer_fetch` / `_publish_peer_fetch`） | 9.4% |
  | `_prepare_inputs` / `_build_attention_metadata` | 10.5% / 9.1% |

  提交线程 `ukv-wb-submit`：约 90% 空闲（等队列）；忙碌的约 10% 里，4.5% 在原生调用返回后重新拿 GIL（`~gil_scoped_release`），3.1% 在原生条件变量等待，1.4% 在 `submit_prepared_writeback` 本身。**主线程 join 的时间约等于提交线程的全部忙碌时间：异步提交没有重叠。**

## 3. 下一步（新 session 的任务）

> 本节的目标已被 §6 否定，保留作历史记录。

**目标。** 缩短主线程在写回 `arm` 处的 join，以及写回主机侧簿记，使 GPU 空闲下降，并用端到端 ITL 验证。上限约为 GPU 空闲的 6–9%。

**每层的调用链：**

1. `vllm/models/deepseek_v4/nvidia/flashmla.py` `_admit_worker_pages_fast`（约 3100–3171 行）建 admission plan，3171 行 `admission_plan.arm()`。
2. `vllm/v1/unified_kv/worker_placement.py`：
   - 1514 行附近 `writeback_worker.submit_prepared_plan_async(...)`，结果存进 `ticket._pending_submit`；
   - `arm()`（1111 行）先 `_join_pending_submit()`（1099 行），再 `worker.arm(...)`，然后 `_park_writeback`；
   - 层屏障 `retire_staging_partition()`（1274 行）→ `retire()`（1125 行）。
3. `vllm/v1/unified_kv/writeback_worker.py`：
   - `submit_prepared_plan_async`（608 行）把原生调用交给 `_submit_helper_main`（596 行）；
   - `join_prepared_plan`（648 行）`pending.done.wait()`；
   - `_prepared_plan_submit`（557 行）调 `planner.submit_prepared_writeback`，参数里带 `landed=(control_ptr, landed_fetch_seq)` 和 fused grouping。
4. `csrc/unified_kv_lru/unified_kv_lru.cu`：
   - `AdmissionWorker::submit_prepared_writeback`（7522 行）；
   - `wait_native`（5512 行）、`wait_staging_both_readers_done`（5621 行，等 `inputs_retired` + `gpu_retired`）；
   - 执行器 `native_iteration`（6880 行）、`publish_ready_signal_for_staging`（6655 行）、`poll_native_status`（6735 行）；
   - 容量等待 `++s.capacity_waiters`（5765、6137 行，不触发快轮询）。

**待验证的假设：**

1. `submit_prepared_writeback` 内部在等 GPU 进度（fetch landed 自旋、grouping 的 D2H 事件、前序任务的 `inputs_retired`），所以 join 把主线程串到了 GPU 进度上，主线程不能越过 `arm` 继续往前排工作。
2. GIL 交接放大了 join：原生调用返回后，提交线程要等主线程释放 GIL 才能 `pending.done.set()`。
3. 写回簿记（`_scan_writeback_step_cohorts` 等）本身在主线程的关键路径上。

**建议的第一步：**

1. 读 `submit_prepared_writeback` 看它在等什么，确认假设 1。
2. 打开现有 trace 拿逐层时间：`UNIFIED_KV_WRITEBACK_EDGE_TRACE=1`（submit/plan/arm 的主机 ns）、`UNIFIED_KV_ADMISSION_TRACE=1`（执行器迭代、state_holder 持锁、retire 拆分）。都打到 decode.log 的 stderr。
3. 在 `_join_pending_submit` 和提交线程里临时加时间戳（join 开始/结束、原生调用开始/结束、拿回 GIL），对照 GPU 空档。
4. 可能的改法（逐个 A/B）：把 join 推迟到真正需要它的地方（例如同一分区的复用屏障）；完成标志放在 C++ 侧、join 不经过 Python Event/GIL；削减 `prepare_unified_kv_writeback_step` 的每步开销。

**验收。** bs16/48/80 端到端 ITL A/B 至少交替两轮；profile 里 GPU 空闲和约 1–2 ms 空档的数量下降；`tests/kernels/test_unified_kv_peer_fetch.py` 和写回相关的 v1 测试通过。

## 4. 怎么跑（以及踩过的坑）

**环境。** 每个 shell 先 `source /tmp/ukv_env.sh`。它在 `/tmp`，重启会丢，内容是：

```bash
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY http_proxy https_proxy
export PYTHONPATH=/dockerdata/vllm-unified-memory-pool:/dockerdata/.vllm/lib/python3.12/site-packages:/usr/local/lib/python3.12/dist-packages:/usr/local/lib/python3.12/dist-packages/nvidia_cutlass_dsl/python_packages
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/dockerdata/.vllm/lib/python3.12/site-packages/torch/lib
export VLLM_CUDART_SO_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libcudart.so.13
export NIXL_BACKEND=UCX UCX_NET_DEVICES=bond1
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
# 另有 NCCL_IB_* 设置，见原文件
```

**端到端（8 卡全占，bs16/48/80 约 15 分钟）：**

```bash
cd /dockerdata/vllm-unified-memory-pool && source /tmp/ukv_env.sh
OUT=/dockerdata/perf_sweep/dsv4pro/runs/<tag>_$(date +%Y%m%d-%H%M); mkdir -p $OUT
PERF_MODEL=dsv4 PERF_UKV=1 PERF_OUT=$OUT PERF_BATCH_SIZES="16 48 80" \
  PERF_DECODE_ENV="VLLM_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=full UNIFIED_KV_EVICTION_POLICY=hot UNIFIED_KV_BLOCKED_STEP_TRACE=1" \
  UNIFIED_KV_PEER_FETCH_COPY_MODE=9 nohup bash pd_perf_sweep/run_pd_perf.sh >> $OUT/run.log 2>&1 &
```

- `PERF_DECODE_ENV` 必须带 `VLLM_USE_DEEP_GEMM=1`：decode 用 `--linear-backend deep_gemm`，不带会报"only Hopper and Blackwell GPUs are supported"并初始化失败。
- 结果在 `$OUT/run.log`（每个 bs 一行 JSON，含 `itl_ms`、`window_wall`）和 `$OUT/bs*/...trace.json.gz`（每 bs 5 步 profile）。
- 要长窗口采样就加 `PERF_DRIVER_ARGS="--window-secs 90"`。
- A/B 模板：`/dockerdata/aka-ops/wb_active/run_ab.sh`（逐臂清理 GPU 再跑；里面写死了已删除的 `/tmp/ukvlru_build` 和已撤回的退避开关，用前改掉 `LRU` 路径和每臂的 `decode_env`）。

**清理**（失败后引擎和 MPS 会残留）：

```bash
pkill -f "vllm.entrypoints.cli.main serve"; pkill -f toy_proxy_server.py; sleep 10
pkill -9 -f "vllm.entrypoints.cli.main serve"; pkill -9 -f "VLLM::"
echo quit | CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe nvidia-cuda-mps-control; sleep 3
pkill -9 -f nvidia-cuda-mps-server
```

MPS 下 `nvidia-smi` 显示的是宿主机 PID，和容器里的对不上。

**测试新代码。** site-packages 里装的两个扩展是本次 session 之前的构建（没有稀疏轮询、V0 修复等）。要测改动：

1. 在 `/tmp` 下做源码外构建，复制 `csrc/<ext>/{setup.py,*.cu}` 和需要的 `csrc/*.cuh`；
2. 构建：`PATH=/dockerdata/.vllm/bin:$PATH CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=9.0 .venv/bin/python setup.py build_ext --inplace`，约 70 s；
3. 把构建目录放到 `PYTHONPATH` 最前面；
4. 用 decode.log 里的 `ukv-admission conserve plan-only: extension=...` 确认加载的是哪个 .so。

**分析工具**（`/dockerdata/aka-ops/wb_active/`）：

| 脚本 | 用途 |
|---|---|
| `parse_wbtrace.py <run>` | 每个 bs 窗口的每步提交 / 等待 / 回退（读 `UNIFIED_KV_BLOCKED_STEP_TRACE` 输出） |
| `gpu_idle.py <trace.gz>` | GPU 空闲比例和大空档 |
| `gap_detail.py <trace.gz> <lo_us> <hi_us>` | 空档前后的 kernel、流、字节数和期间的 runtime 调用 |
| `measure_wb.py`、`interfere_wb.py` | P 端写回应用耗时、对拷贝轮的干扰（需要临时构建的 peer_fetch 扩展） |
| `spy2_bs48_tp0.txt` | 第 2 节的 py-spy 原始数据 |

**py-spy。**

- 命令：`uvx py-spy record -p $(pgrep -f VLLM::Worker_TP0_EP0 | head -1) --native --idle -r 200 -d 15 -f raw -o out.txt`；`--native` 不能和 `--nonblocking` 同用。
- 主线程按含 `execute_model` 的栈过滤，提交线程按 `_submit_helper_main` 过滤。
- 要在稳态窗口采样：轮询 `curl --noproxy '*' -s localhost:8200/metrics | rg '^vllm:num_requests_running'`，达到 batch 数后再开始。

**其他坑：**

- 有依赖关系的 shell 命令不要放在同一批并行调用里（这次就让"等新 run"和"采样"并行跑了）。
- 后台 `tail -F` 有时会自己退出，改用轮询循环。
- 评测器相关的环境变量（如 `UKV_EVAL_CTAS`）不要 export 在持久 shell 里。

## 5. 仓库状态与产物

**未提交的改动：**

- 本次之前就有的：录制器调试开关（`miss_record.py`、`base_scheduler.py`、`unified_kv_mps_worker.py`），第 4 阶段的候选引擎切换（`unified_kv_peer_fetch.cu`、`setup.py`、`ukv_copy_candidate_rows.cuh`、`peer_fetch.py`、`bench_peer_fetch_rows.py`）。
- 本次 session：
  - `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`：`UKV_ROWS_CANDIDATE_CTAS` 与启动检查、V0/MLA 行引擎的 `fetch_ctas` 参数、`grid_ctas` 改名、写回稀疏轮询、`ukv_relaxed_load_u32` 挪到共享 helper 区。
  - `ukv_copy_candidate_rows.cuh`：用新生成器重新生成的 V0 占位（4 个拷贝 CTA）。
  - `pd_dsv4_run/bench_peer_fetch_rows.py`：`--conserve`。
  - `pd_dsv4_run/aka_mode9/`：契约、评测器（写回尾 CTA 模拟、`--ctas`、`--source-rev WORKTREE`）、`integrate_winner.sh`。
  - `vllm/v1/unified_kv/worker_placement.py`：`UNIFIED_KV_BLOCKED_STEP_TRACE` 额外输出账本计数的每步增量（默认关）。
  - 文档：`profile_analysis/ukv_dsv4_mode9_atrex_results.md`、`docs/design/unified_kv_dsv4_mode9_atrex_plan.md`、`docs/design/unified-kv-conserve-pool-writeback.md`、本文档。
- `csrc/unified_kv_lru/unified_kv_lru.cu` 没有改动（退避上限开关已撤回）。

**产物：**

| 路径 | 内容 |
|---|---|
| `/dockerdata/aka-ops/ukv_peer_copy_rows_dsv4_tail/` | 当前评测器（工作区抽取、带写回 CTA、4 个拷贝 CTA） |
| `/dockerdata/aka-ops/winner/a2_v42_fetch_ctas.py` | 修复版 v42 |
| `/dockerdata/aka-ops/{cta3,cta3_tail,tail_validate,wbpoll_probe}/` | 3+1 排名、写回 CTA 验证、空闲轮询实验 |
| `/dockerdata/aka-ops/wb_active/` | 写回活跃路径与端到端分析脚本、py-spy 数据、A/B 脚本 |
| `/dockerdata/perf_sweep/dsv4pro/runs/wbtrace_hot4_page_20261102-2314` | 端到端写回计数（bs16–80） |
| `/dockerdata/perf_sweep/dsv4pro/runs/wbwait_hot4_page_20261102-2351` | 写回等待分布（`UNIFIED_KV_WRITEBACK_WAIT_TRACE`） |
| `/dockerdata/perf_sweep/dsv4pro/runs/wbcap_{A,B}_20261103-*` | 退避上限 A/B |
| `/dockerdata/perf_sweep/dsv4pro/runs/join_{spin2,sync,base}_20261103-*` | §6 的三臂端到端 |

## 6. arm join 复查（2026-11-03 02:00–03:00）：不在关键路径上

**原理。** 异步流水线里，只有当主机超前量（launch 返回到 kernel 开始执行的时间差）降到零时，主机侧的停顿才会让 GPU 空闲。如果主机始终超前，主机上的任何阻塞都会被 GPU 队列里排好的工作盖住。另外，CUPTI 只记录启用之后才 launch 的 kernel：profiler 启动时 GPU 队列里还在跑的工作在 trace 里看不见，看上去就像空闲。

**join 的机制（py-spy，bs48）。** 提交线程忙碌的约 10% 里，只有 1.4% 在原生代码中，而且全部落在 `register_plan` 的 `cudaEventRecord` → 驱动内部 `pthread_mutex_lock` 上。其余 8.3% 在等 GIL：`queue.get` 唤醒后要拿一次，原生调用返回（`~gil_scoped_release`）后还要再拿一次。主线程持着 GIL 跑 Python，只做很短的释放，提交线程被唤醒时 GIL 往往已经被主线程拿回去了。所以提交线程实际上只有在主线程进入 join、真正阻塞之后才能推进，异步提交退化成"串行 + 多次线程交接"。另外两个 GIL 竞争者：C++ 后台回收线程析构 `AdmissionTask` 时要对 Python 持有的张量做 `decref_pyobject`（约 14% 的时间在等 GIL）；`arm_native` 不释放 GIL，却会阻塞在执行器状态锁上（主线程 1.1%）。

**为什么不在关键路径上。**

- §2 里那些 1–2 ms 的空档全部出现在第一个被 profile 的步之前，那段时间主线程正在处理 profiler 启动。空档里规划流的 `cudaStreamWaitEvent` 让它的 kernel 晚了 1.6 ms 才执行，说明主流当时其实在跑看不见的 kernel。前 1–2 个被 profile 的步也只捕获到约 57% 的 kernel。
- 按 `execute_context` 标注只统计稳态步：步内 GPU 空闲 3.4% / 2.2% / 1.7%（bs16/48/80），没有大于 100 µs 的空档；步与步之间 GPU 只空闲 0.01–0.05 ms。
- 稳态步里主线程每次 launch 的超前量：最小 1.4–2.1 / 3.2–4.3 / 4.0–5.2 ms，中位数 9 / 15 / 20 ms。最小值都出现在同一个位置：步首第一层认领 staging 分区、发布取数计划时，主线程有一段 7 ms（bs16）到 13 ms（bs48）的阻塞，其结束时刻由 GPU 进度决定（加 2 ms 忙等后这段阻塞缩短，但结束时刻不变）。放行时 GPU 队列里还压着本步前序的工作。forward 中间各层的 `arm` join 都发生在这个点之后，那时超前量还在拉大。
- GPU 上没有等 P 端数据的自旋 kernel。按 kernel 时间，Marlin MoE 约占步时的 48%（bs16）和 58%（bs48），其后是 fp8 GEMM、跨卡 all-reduce（2.7–4.7 ms/步）和稀疏 MLA 注意力；主流上的 Unified KV kernel 合计约 0.6–0.9 ms/步。

**端到端（ITL ms，`run_join_ab.sh`，已装扩展，每臂逐 bs 清理）：**

| 臂 | bs16 | bs48 | bs80 |
|---|---|---|---|
| 基线（本轮） | 21.96 | 39.62 | 52.27 |
| `UKV_INJECT_PREP_SPIN_MS=2`（每步主线程多 2 ms） | 21.98 | 39.82 | 51.54 |
| `UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=0`（同步提交，无 join） | 21.93 | 39.34 | 51.50 |
| 此前三次基线 | 21.95–21.99 | 39.43–39.93 | 51.50–52.16 |

三臂都在基线噪声内。trace 确认两个开关都生效：spin2 每步多出一段约 2.35 ms 的主线程空白；sync 下提交线程消失，原来它的 75 次 `cudaEventRecord` 回到了主线程。

**结论与下一步。**

- 不改 `arm` / join 的代码：在 bs16–80 下，缩短甚至去掉它都没有 ITL 收益。
- 主机侧只有步首那一处离关键路径最近（bs16 余量约 1.4 ms）。只有当每步主机工作增长到能吃掉这点余量时（更小的 bs、更多请求级 Python 工作），才值得回来处理；届时优先看步首的认领/发布阻塞，而不是层内 join。
- 继续降 ITL 要从 GPU 侧入手：MoE、all-reduce（每次 42–74 µs，可能含跨卡偏斜等待），以及稳态步内约 2–3% 的小于 100 µs 的小气泡。
- 以后判断 GPU 空闲，一律只统计稳态步窗口，不要用整个 trace 跨度。脚本在 `/dockerdata/aka-ops/wb_active/`：`step_idle.py`（按步统计空闲和大空档）、`runahead.py`（逐 launch 的主机超前量和最紧的 launch）、`main_gaps.py`（主线程每步最长的无事件区间）。
