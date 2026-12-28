# 模式 3（unified KV PP2×TP4）性能问题：现状、根因与后续计划（2026-11-02 交接）

本文档汇总 2026-11-01 至 11-02 的全部实验、结论与待办，供新 session 直接接手。
前置报告：同目录 `conclusions_agentx_3modes.html`（三模式对比）、
`REPORT_P_attribution_20261101.html`（P 单 token 开销归因与显存泄漏修复）。

---

## 0. 一句话现状

修复 P 显存泄漏、并对 P 上的持久化 GEMM 做 SM 扣减之后，模式 3 在 AgentX p64 上为
**186.5 tok/s、TTFT 86.6 s、ITL 82.1 ms**，模式 2（原生 PP2×TP4）为 **327–336 tok/s、
TTFT 11.6–12.9 s、ITL 68.5–69.0 ms**。三个问题的根因已经定位到具体机制（第 3 节），
优化尚未开始实现（第 4 节）。

---

## 1. 环境与机器

### 1.1 三对机器（每台 8×H20-3e，78 SM）

| 对 | A 机（P/D 的引擎主进程所在） | B 机（headless） | AGX_ROOT | VLLM_PYTHON | 访问方式 |
|---|---|---|---|---|---|
| 甲 | 28.12.25.181 | 28.12.128.166（工作区所在机器） | `/dockerdata/agentx_repro` | `/dockerdata/vllm-unified-memory-pool/.venv/bin/python` | `ssh 28.12.25.181`；B 机即本机 |
| 乙 | 28.12.129.209 | 28.12.129.234 | `/dockerdata/ukv3m/agentx_repro` | `/dockerdata/ukv3m/venv/bin/python` | A：`/root/.agent_pw/nssh.sh 28.12.129.209 '<cmd>'`（密码封装，可走 stdin 传 tar）；B：从 A 上 `ssh -p 36022 root@28.12.129.234` |
| 丙 | 28.12.25.81 | 28.12.131.87 | `/dockerdata/ukv3m/agentx_repro` | `/dockerdata/ukv3m/venv/bin/python` | `ssh 28.12.25.81`；`ssh -p 36022 root@28.12.131.87` |

- PP2 布局下，第 k 级流水线跑在第 k 台机器上；P 用 GPU 0–3，D 用 GPU 4–7。
  B 机以 `--headless` 运行，**调度器只在 A 机执行**。
- 丙对的 Mooncake store 端口要用 `UKV_STORE_MASTER_PORT=29851 UKV_STORE_POOL_PORT=29852`
  （50051/50052 曾被外部占用）。甲、乙两对用默认端口。
- 丙对曾被另一组 4 节点 blog 压测（由 28.12.129.209 驱动）占用；启动前务必检查
  `nvidia-smi --query-compute-apps=pid` 和 `ps -eo cmd | grep vllm.entrypoints`。

### 1.2 代码树

- 所有实验都用 **`trees/headrb1_leakfix`**。六台机器上该树全部 `.py` 文件的汇总哈希一致：
  `6431258860e0588b2c3e7d39d0db8723`
  （在树根执行 `find . -name '*.py' -not -path '*/__pycache__/*' | sort | xargs md5sum | md5sum`）。
- 构成：原始修复版 `headrb1_fix`（`scheduler.py` md5 `d3179fff…`）加上 P 显存泄漏修复的
  `pull_worker.py`（md5 `f3b3f100…`），`headrb1_leakfix_ext` 是指向 `headrb1_fix_ext` 的符号链接。
- 注意：甲 B 机、乙两台、丙 A 机的 `headrb1_fix/scheduler.py` 被别人改成了 "valvefix" 版
  （md5 `1f5ff30c…`）。只有 A 机的调度器会被执行，所以不影响已有结果；但不要再用
  `headrb1_fix` 当基线。
- 工作区里泄漏修复的改动（`vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`、
  `tests/v1/unified_kv/test_archive_integration.py`）**仍未提交**。

### 1.3 实验框架与改动

框架脚本位于 `$AGX_ROOT/scripts3m/`：`run_3m.sh PAIR_FILE RUN_DIR DEPLOYMENT CASE... [-- HOOK]`；
CASE 形如 `64:1800`（并发:秒），`N:0` 表示只跑 hook。部署方式：`ukv-store` 为模式 3，
`native-pp2-store` 为模式 2。

诊断开关（默认都不生效）：

| 开关 | 作用 | 位置 |
|---|---|---|
| `UKV_EXTRA_ENV="A=1 B=2 ..."` | 对 P、D 两端都 export（最后应用，可覆盖 `PYTHONPATH`） | `start_3m.sh` |
| `UKV_OVERRIDE_ENV` | 覆盖 `common.env` | `run_3m.sh` |
| `UKV_MPS=0` / `UKV_FORCE_MPS=1` | 关闭或强制 MPS | `start_3m.sh` / `run_case_3m.py` |
| `UKV_STORE_MASTER_PORT` / `UKV_STORE_POOL_PORT` | store 端口 | `store_master_3m.sh` |
| `UKV_D_PROFILER_DIR` / `UKV_D_PROFILER_ITERS` | 给 D 加 torch profiler 配置（`/start_profile` 后采 N 步） | `start_3m.sh`（**甲、乙**有，丙没有） |

- `UKV_*` 开头的环境变量会自动写进 B 机的 `env_b.sh`。
- 备份：甲对 `*.pre_smcut`（原件）和 `start_3m.sh.pre_dprof`；乙对 `*.pre_diag`（原件）；
  丙对 `*.pre_attrib`（原件）。

### 1.4 自建诊断工具

| 目录 | 内容 | 部署在 |
|---|---|---|
| `diag_smcut/` | `sitecustomize.py`：worker 绑定设备后，DeepGEMM `num_sms` 设为 `(78−k)` 向下取偶；cuBLAS 的 handle 用 `cublasSetSmCountTarget(78−2k)`，cublasLt 用 torch carveout `2k`；把 DSA indexer 模块里的 `num_compute_units` 改为返回 DeepGEMM 的 `num_sms`。`UNIFIED_KV_ROLE=consumer` 时不生效。`smcut_shim.c/.so`：`LD_PRELOAD`，只对 `_moe_C` 里的 `cudaDeviceGetAttribute(SM 数)` 减去 `SMCUT_MARLIN_RESERVE`，D 端不生效。另有 `smcut_micro.py`、`spin_probe.py`、`cublas_sweep.py` 三个微基准 | 甲 A/B、丙 A/B |
| `diag_m3/sitecustomize.py` | `DIAG_SITE_CHAIN=路径1:路径2` 依次执行其他 sitecustomize；`PREFIX_HIT_TRACE=1` 时在 P 上包装 `KVCacheManager.get_computed_blocks`，每个（请求，命中）组合写一行 `UKV_DIAG_OUT/prefix_hits_<pid>.jsonl`，内容为最终命中和 5 类注意力组各自单独的命中（调用 `find_longest_cache_hit_per_group`） | 甲 A/B、丙 A/B |
| `diag_census/`（丙对原有） | P 显存块普查（`UKV_DIAG_PREFILL=1 UKV_CENSUS_S=10`）、每步计时、`spinner.py` 模仿 kernel、`spin_bench.sh` | 丙 A/B；甲 A/B 只有 `spinner.py` 和 `spin_bench.sh` |
| `diag_dprof/` | `decode_profile_hook.py`：合成 decode 负载（`DPROF_N` 个 `DPROF_PROMPT` token 的冷 prompt，`ignore_eos`，`max_tokens=32768`），等 D 跑满后测两个 60 秒 ITL 窗口，中间调用 D 的 `/start_profile`。`analyze_decode_trace.py`：按步拆分 D 的 trace（等待传输 / 其他 ukv kernel / nccl / attention / gemm_moe / 其他 / GPU 空闲，加上 graph 发射次数）。`dprof_watch.sh RUN_DIR AT_PCT`：AgentX 正式窗口进度到 AT_PCT% 时触发一次 D profile | 甲、乙、丙 |

组合 hook 时要注意：多个 sitecustomize 都拦截 `vllm.v1.worker.gpu_worker`。普查 hook 的 finder
会通过 `importlib.util.find_spec` 叠加排在它后面的 finder，所以**普查必须排在 SM 扣减前面**；
在 `DIAG_SITE_CHAIN` 里按"SM 扣减, 普查"的顺序写即可（后执行的插到 `meta_path` 最前）。

汇总脚本：同目录的 `quick.sh` 假定运行目录位于 `runs3m/<run>`。对于多一层分组的目录，用：
`sed 's#^R=$1; PY=$2; S=.*#R=$1; PY=$2; S=$3#' quick.sh > quick3.sh`，再执行
`bash quick3.sh RUN_DIR $AGX_ROOT/aiperf-venv/bin/python $AGX_ROOT/scripts3m`。

---

## 2. 已完成的实验与结果

### 2.1 P 单 token 开销：持久化 GEMM 的 SM 扣减（甲对 `runs3m/smcut_1101`，11-01）

**原理。** peer-fetch 引擎在每张 P 卡上常驻 5 个 CTA（4 个 fetch 加 1 个写回，`conserve_pool` 下）。
每个 CTA 都把动态共享内存填到上限，所以这 5 个 SM 上放不下任何 GEMM CTA。按 SM 数（78）
发射的持久化 GEMM 会有 CTA 进不来，要等第一波跑完才能开始，耗时接近 2 倍（尾波）。
把 grid 降到空闲 SM 数后，尾波消失。

64K 冷 prefill 耗时（每项 3 次中位数）：

| 变体 | 16K | 64K | 128K | 64K 相对原生 |
|---|---|---|---|---|
| 原生 | 5.04 | 15.88 | 31.57 | 1.00 |
| unified KV 原样 | 7.40 | 23.33 | 46.51 | 1.47 |
| **unified KV 扣 5（DG 72 / Marlin 73 / cuBLAS 68）** | **5.44** | **17.09** | **34.03** | **1.08** |
| 原生扣 5 | 5.34 | 16.80 | 33.35 | 1.06 |
| 原生 + 模仿 kernel | 7.38 | 23.31 | 46.58 | 1.47 |
| 原生 + 模仿 kernel + 扣 4 | 5.28 | 16.62 | 33.08 | 1.05 |

要点：
- DeepGEMM 断言 `num_sms % 2 == 0`，所以 5 个常驻 CTA 时只能用 72，不能用 73。
- DSA indexer 按设备 SM 数分配 paged MQA logits 的调度元数据，DeepGEMM 要求它等于自己的
  `num_sms + 1`，必须一起改，否则启动时崩溃。
- cuBLAS 的 nvjet kernel 以 2 个 CTA 为一个 cluster，每个被占的 SM 还会让同组的另一个 SM
  用不上，需要扣 2k 个 SM。torch 的 carveout 只作用于 cublasLt，普通 `mm` 必须在 handle 上调用
  `cublasSetSmCountTarget`。
- NCCL 的 1.46 倍是在等落后的 rank：4 个 rank 中最后到达的那个，单次耗时 546 μs 对 544 μs，
  通信本身没有变慢。
- 微基准里，轮询 host 映射内存会额外让 GEMM 慢 6–7 倍。真实的 peer-fetch kernel 只轮询本卡和
  NVLink 对端的显存，不受影响。
- 常驻 CTA 即使用 `__nanosleep` 也不会释放共享内存，所以"空闲时退避休眠"解决不了尾波，
  只有让 CTA 真正退出或者扣减 SM 才行。

### 2.2 正式复测：leakfix + SM 扣减（甲对 `runs3m/m3_leakfix_smcut_1101`，11-01）

这一轮的 SM 扣减**同时作用在 P 和 D 上**（D 上属于误用，2.4 节已修正）。

| 档位 | 输出吞吐 | TTFT 均值 / p90 | ITL | P / D KV 占用 | D 在跑 | P 门外排队 | 终止通知超时 |
|---|---|---|---|---|---|---|---|
| p64 | 186.9（基线 154.9） | 87.9 / 156.0 s（基线 158.5 / 287.4） | 83.5 ms（基线 63.7） | 0.80 / 0.46 | 18.0 | 11.1 | 0 |
| p128 | 205.0（基线 178.3） | 308.4 / 450.3 s（基线 406.8 / 562.1） | 86.4 ms（基线 69.5） | 0.80 / 0.48 | 21.0 | 64.9 | — |

- 报告里的 `computed`（P 新算 tok/s）指标被失败的准入尝试灌了水，**不能用来衡量 P 的计算速度**。

### 2.3 合成 decode 负载下的 D 端 profile（甲对 `runs3m/dprof_1101b`；乙对 `runs3m/q3_dstatic_1102`）

24 个 64K 冷 prompt 同时在 D 上 decode，ITL 均值：模式 3（驻留比例 0.4）45.1 ms，模式 3
（驻留比例 1.0）44.9 ms，原生 40.5 ms。乙对复测得 45.6 / 40.4 ms，结果一致。

- **传输被完全掩盖了。** graph 内等待传输完成的 kernel（`ukv_wait_completion_in_graph_kernel`）
  每步只有 0.034 ms，部分驻留与全驻留之间只差 0.3 ms。
- **PP2 下 decode 的两级是串行的**，每一级大约有一半时间在 `Broadcast` 或 `SendRecv` 上等另一级。
  模式 2 和模式 3 都是这样。
- 扩展实验（乙对，ITL 均值，单位 ms）：

| 批大小、上下文 | 模式 3（全驻留） | 原生 | 差值 |
|---|---|---|---|
| 8 请求、32K | 30.8 | 27.2 | +3.6 |
| 24 请求、64K | 45.6 | 40.4 | +5.2 |
| 48 请求、32K | 61.2 | 54.2 | +7.0 |

  关掉 `UNIFIED_KV_FUSED_SPLIT_GRAPH` 或 `UNIFIED_KV_REMOTE_TAIL_GRAPH` 后都是约 45.1 ms，没有变化。
- **局限：** 随机 token 的 prompt 生成出来的内容退化，MoE 路由集中在少数专家上，Marlin 每步只要
  7.6 ms；而 AgentX 下批大小 20 时要 18.3 ms。所以合成负载会低估 decode 开销，
  **不能用来复现 AgentX 下的 ITL**。

### 2.4 三组并行实验（11-02）

| 组 | 机器、目录 | 内容 | 结果 |
|---|---|---|---|
| Q1 | 丙 `runs3m/q1_prefix_1102` | a0 冒烟、a1 模式 3 p64（前缀命中 trace 加普查）、a2 模式 2 p64（前缀命中 trace） | a1：177.7 tok/s、TTFT 101.3 s、ITL 77.5 ms；a2：336.2 tok/s、11.6 s、68.5 ms |
| Q2 | 甲 `runs3m/q2_itl_1102` | b1 模式 3 p64（只扣 P、D 端计数器、正式窗口 40% 时采 60 步 D profile）、b2 模式 2 p64（D profile） | b1：186.5 tok/s、86.6 s、82.1 ms；b2：327.5 tok/s、12.9 s、69.0 ms |
| Q3 | 乙 `runs3m/q3_dstatic_1102` | c1–c8 合成 decode（见 2.3） | 见 2.3 |

D 的 trace：第 0 级在 A 机的 `<case>/dtrace/dp0_pp0_*`，第 1 级在 B 机同一路径下的 `dp0_pp1_*`。

---

## 3. 根因

### 3.1 问题 1：TTFT（丙对 Q1）

**原理。** 多轮 agent 负载下，命中取决于"下一轮到来时上一轮的前缀是否还在"，也就是前缀缓存
能占多少显存，以及两轮之间有多少新分配会挤掉旧块。

- 最终本地命中：模式 3 为 2.5%，模式 2 为 78.8%。模式 3 的 5 类注意力组各自单独的命中都只有
  2.5–5.7%（模式 2 为 79–80%），97% 的请求本地命中为 0。所以**不是某一组不完整，而是整段前缀都不在了**。
  5 类注意力组：第 0 类 MLA 块大小 256；第 1 类 MLA 块大小 64（30 个 KV 组，即 C4A）；
  第 2 类 SWA 块大小 64；第 3 类 compressor 状态块大小 8；第 4 类 indexer compressor 状态块大小 4。
- P 显存池（每个 worker 80,463 个块）在正式窗口内的平均构成：

| 持有者 | 占比 | 请求数 |
|---|---|---|
| 已完成、只剩 C4A 块（D 正在 decode 的冷页） | 33% | 16.3 |
| 正在 prefill | 23% | 2.1 |
| store 加载相关 | 10% | 4.1 |
| 已完成、等待交接 | 6% | 2.2 |
| 空闲带哈希（前缀缓存） | 23% | — |

  前缀缓存约 1.9 万个块，而一个约 9.8 万 token 的前缀要占约 1.1 万个块，只够约 1.7 个请求。原生约 90%。
- 时序（把 AIPerf 的会话 ID 和轮次与 P 的查询记录、D 日志里的 restore 提交时间对齐）：
  - 78% 的下一轮请求在上一轮 restore **提交之前**到达（中位数提前 16 秒）。
  - 但真正做前缀查询时，84% 已在提交之后，而且大多晚了 15 秒以上（357 次查询中有 291 次）；
    这些查询的命中率只有 3–4%。
  - 提交后 15 秒内就做了查询的样本只有 8 个，太少，不足以完全排除"提交时没有登记"；
    不过代码里提交路径确实调用了 `cache_blocks`。

**结论：** 前缀块在排队期间被后续分配挤掉了。请求要等到排到队首才做前缀匹配，排队期间它需要的
块不受保护；而前缀缓存只有原生的约四分之一。

### 3.2 问题 2：AgentX 下的 ITL（甲对 Q2）

**原理。** 平均 ITL 由步长的长尾决定。主机侧一旦停顿，PP 的另一级和其他 TP rank 都要一起等。

| 指标（第 0 级 60 步） | 模式 3 | 模式 2 |
|---|---|---|
| 批大小 | 19–22 | 31–33 |
| 中位步长 | 68.9 ms | 70.0 ms |
| p90 步长 | 90.5 ms | 73.3 ms |
| 最长一步 | 269 ms | 93 ms |
| 平均步长 | 78.5 ms | 69.4 ms |

- 平均步长相差的 9.1 ms，几乎全部来自长尾。
- 长步的拆解：第 0 级最长的几步，大部分时间在 `Broadcast` 上等第 1 级（142–178 ms），
  或在 all-reduce 上等某个 TP rank（105 ms）。第 1 级最长一步 289 ms，GPU kernel 只占 36 ms，
  主线程上的 CUDA 调用只有约 6 ms，即 worker 在等 CUDA 以外的东西。最可能是 A 机上 D 的
  调度器某一步特别慢（restore、archive、交接、writeback 等控制面工作），**尚未证实**。
  第 1 级另有两步卡在 TP `AllGather` 上 94–104 ms。
- D 上的 SM 扣减只贡献约 1.4 ms（2.2 节 83.5 ms 对本节 82.1 ms）。
- `UNIFIED_KV_BLOCKED_STEP_TRACE` 计数器在合成负载下也有每步约 8 ms，说明它统计的是与计算重叠
  的阻塞时间，**不能直接加到步长上**。
- 模式 3 的中位步长与模式 2 相当，只是因为批小 37%；同样批大小下还要加上 3.3 节的静态开销。

### 3.3 问题 3：模式 3 与 miss 无关的 decode 开销（乙对 Q3，全驻留，第 0 级）

**原理。** graph 外逐个发射 kernel、加上每层一次主机同步，会让主机与 GPU 锁步（模式 3 每步的
CPU 时间约等于步长，原生只有约 7 ms）。于是主机侧任何开销都直接变成 GPU 空闲，还会放大
TP rank 之间的到达偏差。

- 与批大小无关、每步固定的部分：graph 外发射 189 次（原生 56 次），graph 发射 31 次（原生 16 次），
  其他线程的 `cudaEventSynchronize` 14.8 次（原生 0 次）。
- 48 个请求时，第 0 级每步多出的约 7.2 ms 分解如下：

| 来源 | 时间 | 说明 |
|---|---|---|
| GPU 空闲 | +2.15 ms | 8 请求时 +0.75，随请求数增长 |
| `multimem_all_reduce` | +1.46 ms | 调用次数相同，每次更慢，推测是各 rank 锁步发射、到达偏差变大 |
| 检测与发布链 | 约 +1.0 ms | 每个 CSA 层约 12 个 kernel，每级 15 层：`ukv_detect_compact` → `ukv_mark_miss_pages_counted` → `ukv_publish_miss_pages` → `ukv_map_staging_token_indices_row` → `ukv_tokbuf_fill` → `ukv_mark/count/scan/emit_group_pages` → `ukv_count_selected_tokens`，另有 `_merge_sink` 和若干 torch 填充 kernel |
| `get_mla_metadata` | +0.61 ms | 每步 32 次，原生 3 次 |
| sparse attention 和合并 kernel | +0.36 ms | 每步多调用约 15 次；全驻留下远端部分本应为空 |
| 主线程 `aten::copy_` | 1.39 ms（原生 0.44 ms） | 每步 27 次 |

---

## 4. 优化计划（按预期收益排序）

### 4.1 问题 1（调度器和块池层面，改动最小，预计收益最大）

1. **请求到达时立即做前缀匹配并锁住命中的块**（增加引用计数或 touch），排队期间不让它们被驱逐。
   restore 提交时，如果同一会话的后继请求已在排队，就把块直接交给它。
   代码入口：`vllm/v1/core/kv_cache_manager.py` 的 `get_computed_blocks`（只在调度到时调用）、
   调度器的等待队列，以及 `vllm/distributed/kv_transfer/kv_connector/v1/nixl/archive_scheduler.py`
   里 restore 提交时的 `cache_blocks`（约 1100 行和 1444 行）。
2. **提高 restore 提交的块的保留优先级**，不按普通空闲块的 LRU 顺序驱逐（例如设一个保留期，
   或单独开一个队列）。代码在 `vllm/v1/core/block_pool.py`（已有 `prefix_cache_ratio` 软上限的
   相关机制，可以参考）。
3. **降低 D 冷页对 P 显存的占用**（目前 33%）：调整 `UNIFIED_KV_RESIDENT_PAGE_RATIO`，
   或者把冷页放到 P 显存以外。
4. 可以评估打开 `UNIFIED_KV_ARCHIVE_ENABLED`（两端都要开），把 D 生成的 token 也登记进 P 的前缀缓存。
- **验证方式：** 丙对上用 Q1 同样的配置（前缀命中 trace 加普查）跑 AgentX p64，
  看本地命中、P 门外排队和 TTFT。

### 4.2 问题 2（先补实验，再定改法）

1. 在 **D 的调度器**上打开每步计时：丙对 `diag_census/sitecustomize.py` 里的 `_patch_scheduler`
   目前只对 producer 生效，需要扩展到 consumer。同时给 D 加上 restore、交接、writeback 的时间戳，
   和 Q2 那样的 D profile 一起采，确认长步对应的是哪个控制面环节。
2. 根因确认后的可能方向：把重的控制面工作移出 D 的调度关键路径、改为异步，或者把 restore
   控制面与模型步解耦（restore 目前要跨多跳往返，每一跳都要等对端的下一个模型步，中位耗时 18 s）。
3. 4.3 的第 1 项（恢复主机提前排队的余量）也能削弱长尾。

### 4.3 问题 3（D 的 decode 路径，改动较大，需要先读代码）

1. **去掉发布线程每层一次的主机同步，改为在设备侧完成发布**，让主机重新跑在 GPU 前面
   （可消除 GPU 空闲和 all-reduce 等待，约 3.6 ms/步）。
   相关代码：`vllm/v1/unified_kv/staging_provider.py`（publish、`wait_host`）、`peer_fetch.py`。
2. **把检测与发布链融合成 1–2 个 kernel，或收进 graph**（约 1.0 ms GPU、每步约 130 次发射）。
   相关代码：`vllm/models/deepseek_v4/nvidia/flashmla.py`、`vllm/v1/unified_kv/sparse_mla_split.py`、
   `miss_detection.py`、`token_buffer.py`，以及 `csrc/unified_kv_peer_fetch/` 下的 kernel。
3. **`get_mla_metadata` 每步只算一次**（约 0.6 ms）。
4. **没有远端 token 时跳过远端 attention 和合并 kernel**（约 0.36 ms）。可以检查已有的
   `UNIFIED_KV_MLA_SINGLE_PASS`（默认 1）为什么没有让调用次数降下来。
5. 查清每层的 `aten::copy_` 来自哪里，改为常驻设备。
- **验证方式：** 乙对用 `diag_dprof` 的合成负载（全驻留，8、24、48 个请求），
  对比原生的步长、GPU 空闲、graph 外发射次数和同步次数；然后在 AgentX p64 上复测 ITL。

### 4.4 已知的次要事项

- P 的 SM 扣减目前是通过 hook 实现的诊断手段。要做成正式实现，需要一个统一的"有效 SM 数 =
  总 SM 数 − 常驻 CTA 数"，并同时传给 DeepGEMM（取偶数）、Marlin（在 C++ 里加参数）、
  cuBLAS（2k）和 DSA indexer。
- PP2 下 decode 两级串行是布局本身的特性，原生也是如此，不在本次优化范围内。

---

## 5. 复现与分析命令示例

```bash
# 甲对：模式 3 AgentX p64，只对 P 做 SM 扣减（参考 q2_itl_1102/queue.sh）
A=/dockerdata/agentx_repro; T=$A/trees/headrb1_leakfix
UKV_TREE_NAME=headrb1_leakfix UKV_MAX_BATCHED_TOKENS=8192 \
UKV_EXTRA_ENV="PYTHONPATH=$A/diag_smcut:$T:${T}_ext SMCUT_RESERVE=5 SMCUT_MARLIN_RESERVE=5 LD_PRELOAD=$A/diag_smcut/smcut_shim.so" \
  bash $A/scripts3m/run_3m.sh pair_jia.env $A/runs3m/<run> ukv-store 64:1800

# 分析一份 D 的 trace
python3 $AGX_ROOT/diag_dprof/analyze_decode_trace.py --min-generation 1 <case>/dtrace/dp0_pp0_tp0*.gz
```

三组实验各自的 `queue.sh` 都保存在对应运行目录下，可以直接改了复用。

---

## 6. 注意事项

- **不要用 `pkill -f <hook 路径>`。** 编排进程的命令行里也带着 hook 路径，会被一起误杀
  （11-01 发生过一次，队列因此提前启动了下一个变体，好在被启动前的"GPU 必须空闲"检查拦住了）。
  要结束进程请用确切的 PID。
- `run_case_3m.py` 在 `finally` 里会忽略信号、自行清理；中断之后要等两台机器都完全空闲
  （没有引擎、MPS、mooncake 进程），再启动下一轮。
- AgentX p64 每档约 1 小时 30 分到 1 小时 40 分，其中预热约 40 分钟；p128 每档约 2 小时以上。
- 合成负载每个变体约 15–20 分钟，48 个请求时 prefill 约 9 分钟。
