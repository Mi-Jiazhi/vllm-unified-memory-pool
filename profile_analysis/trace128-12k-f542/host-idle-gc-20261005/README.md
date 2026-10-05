# bs=128 decode：显卡空闲从哪来，主机侧还能挖多少（2026-10-03 至 10-05）

## 结论

问题起点：带探针的 torch trace 里，进模型前四个主机函数（`_update_states`、`_prepare_inputs`、`_build_attention_metadata`、`prepare_unified_kv_writeback_step`）每步合计约 17ms，显卡看起来空了约 10ms。问：这四个函数还有没有优化价值？

1. **这四个函数不在关键路径上。** 主线程开始准备下一步时，显卡手上还压着上一步约 13 层的活（14–17ms）。准备只要比这段短，显卡就不会断粮。给准备阶段每步多加 3ms 空转，TPOT 不涨反降 0.17ms，比同一配置两轮之间的漂移（0.2–0.4ms）还小。
2. **trace 里的"空 10ms"大部分不是空闲。** 只录显卡活动的 nsys 显示，满批次时每步约 63ms 里：真正计算约 49ms，跨卡归约 6.5–7ms（多半在等别的卡），一个内核原地等对端取回 KV 页约 3ms，完全空闲只有 3.8–4.2ms，而且 82% 落在步与步交界处。
3. **大块空闲来自 Python 的全量垃圾回收。** 每个 decode worker 约每 9 秒做一次，每次 62–66ms；四张卡每层都要跨卡归约，一张卡停下来，另外三张都得等。调度进程约每 20 秒做一次，中位 250ms、最长 420ms，这段时间四张卡都收不到下一步指令。
4. **关掉 decode 侧的自动全量回收，TPOT 从 52.24ms 降到 49.86ms（−2.38ms，−4.6%）。** 同一配置两轮只差 0.26–0.36ms，所以这不是波动。服务期间两种配置的内存一样（worker 7.29GB），说明这些回收几乎找不到垃圾，花掉的时间全在扫描。
5. **关回收后再录 nsys：完全空闲降到 2.0–2.1ms/步。** 其中 1.4ms 是每步约 1100 个、平均 1.3µs 的内核交接间隙；≥100µs 的只剩约 0.65ms。主机侧基本挖完了，再降 TPOT 要看显卡侧：混合专家内核约占计算时间 40%、原地等取数约 2.9ms/步、内核数量多带来的交接间隙。

还没验证的：关回收后长时间运行的内存（服务期只跑了约 6 分钟）；回收扫的那些对象是谁产生的（预热后 vLLM 已冻结过一次，扫的是冻结之后新长出来的对象）。

## 结论对应的实验

| # | 实验 | 回答的问题 | 结果（原始产物在 /tmp，未入库） |
|---|---|---|---|
| 1 | torch trace 拆分四个函数 | 四个函数各花在哪 | 每步合计 17.3ms、约 13000 个 Python 调用；探针开销最多 7.4ms |
| 2 | 准备阶段注入 3ms 空转，两种配置交替各 2 轮 | 准备阶段是否卡住显卡 | 不加 52.58/52.81，加 3ms 52.33/52.72 |
| 3 | 只录显卡活动的 nsys（默认回收） | 不开 Python 探针时显卡空不空 | TPOT 54.52（录制本身慢约 3%）；完全空闲 3.8–4.2ms/步 |
| 4 | 主线程分阶段计时钩子 | 步交界大空洞里主线程在干什么 | 全量回收 62–75ms；四卡同时在收调度消息处等 340–400ms；TPOT 52.82（钩子没拖慢步长） |
| 5 | 关自动全量回收，两种配置交替各 2 轮 | 回收是不是原因 | 默认 52.42/52.06，关回收 49.99/49.73 |
| 6 | 关回收后的只录显卡 nsys | 剩下多少空闲 | TPOT 51.46；完全空闲 2.0–2.1ms/步 |

## 共同前提

- 8 张 H20-3e：0–3 号卡做预填充，4–7 号卡做 decode；模型 DeepSeek-V4-Flash-FP8；负载 `0:4480:128`，即数据集原始输入（约 1.1–1.2 万词元）、每请求最多生成 4480 词元、128 个并发；开思考模式。
- 每轮固定设置：4 条选页规划线程、写回队列最高优先级、30 微秒轮询起始间隔、32 条显卡工作通道、decode 图捕获批次 1–128。这些都写在 [run_round.sh](run_round.sh) 里，与 2026-10-02 plan4 轮完全相同。
- 统一 KV 原生扩展：原实验用的是 2026-10-02 06:38 编译的 `/tmp/trace128-12k-f542-analysis/prepare-results-20261002/build-lib`。之后源码只改过上面四项的默认值（2026-10-03 00:19 编译后装进了站点包），而 run_round.sh 把这四项都显式写死了，所以用当前源码编译的扩展结果应当相同。要用独立目录编译：

  ```bash
  env PYTHONPATH=/dockerdata/.vllm/lib/python3.12/site-packages TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=1 \
    .venv/bin/python csrc/unified_kv_lru/setup.py build_ext \
    --build-lib /tmp/ukv-ext/build-lib --build-temp /tmp/ukv-ext/build-temp
  ```

  然后给 run_round.sh 传 `EXT_LIB=/tmp/ukv-ext/build-lib`。不传时加载站点包里的那份。注意站点包那份会遮住 `--inplace` 编出来的同名扩展，改完源码必须重新编译并替换。
- 每次开跑前，用私有显卡共享服务隔离其他应用：

  ```bash
  env UKV_EDGE_PRIVATE_MPS_ROOT=/tmp/ukv-host-idle-mps bash profile_analysis/trace128-12k-f542/scripts/start_private_mps.sh
  ```

  任何一轮的进程被强杀后，这个服务可能进入粘滞错误，下一轮会报 "CUDA-capable device(s) is/are busy or unavailable"。这时要确认它已没有客户端，再往 `/tmp/ukv-host-idle-mps/pipe` 发 `quit` 并重新启动。run_round.sh 开跑前会对 8 张卡各做一次小计算，坏卡会在这一步被拦下。
- 下面的命令都在仓库根目录执行，并先设 `E=profile_analysis/trace128-12k-f542/host-idle-gc-20261005`。每轮请用新的输出目录。

## 复现步骤

### 1. torch trace 拆分四个函数

输入是 [bt-append-cells-20261002/run_perf.sh](../bt-append-cells-20261002/run_perf.sh) 带跟踪那一轮产出的 0 号 decode 卡 trace（`*.pt.trace.json.gz`，未入库）。

```bash
.venv/bin/python $E/four_funcs.py <rank0 trace.json.gz> 15   # 每个函数的耗时、调用数、显卡调用、最耗时的子调用
.venv/bin/python $E/step_budget.py <rank0 trace.json.gz>     # 每步显卡忙闲、进模型前的空闲
```

`four_funcs.py` 里的函数位置（如 `gpu_model_runner.py(1402)`）是那份 trace 当时的行号，换了源码要跟着改。

### 2. 准备阶段注入 3ms 空转

空转探针没有随代码提交，先打上补丁，跑完撤掉：

```bash
git apply $E/inject_prep_spin.patch
O=/tmp/repro-inject; i=0
for arm in 0 3 3 0; do i=$((i+1)); bash $E/run_round.sh $O/r$i-spin$arm UKV_INJECT_PREP_SPIN_MS=$arm || break; done
.venv/bin/python $E/tpot_summary.py $O/r*-spin*
git apply -R $E/inject_prep_spin.patch
```

两种配置交替跑（不加、加、加、不加），是为了让机器状态的漂移平均分到两边。原实验没有直接证据证明空转在 worker 里真的执行了，只核对了调用点和环境变量的传递链；第 4 步的钩子事后补证了环境变量能传到 worker。再做这类实验，建议在探针里加一行只打印一次的日志。

### 3. 只录显卡活动的 nsys（默认回收）

```bash
O=/tmp/repro-nsys-default
bash $E/run_round.sh $O UKV_EDGE_NSYS=1 UKV_EDGE_CAPTURE=0 UKV_EDGE_GRAPH_TRACE=node UKV_EDGE_EVENT_TRACE=graph
```

- 录制配置是 cuda,nvtx 加指令图按节点展开，不开 CUDA 事件跟踪、不录 Python 栈。另外两种配置都试过且失败：
  - `UKV_EDGE_CAPTURE=1`：从第一个 admission 范围开始录，但这个范围一直没触发，最后没有报告。
  - `UKV_EDGE_EVENT_TRACE=1`：太侵入，写回线程被拖过 30 秒超时，128 个请求全部失败。
  - 关掉事件跟踪的旧写法会连带关掉指令图展开，图内内核全丢，显卡忙碌只剩 5.7%。现在用 `graph` 模式（[bench_pd_ttft_tpot.sh](../../../pd_dsv4_run/bench_pd_ttft_tpot.sh)）就是为了避开这个问题。
- bench 跑完后，decode 侧 4 个 worker 常在关机阶段空转不退，nsys 就一直写不出报告。用 `ps -eo pid,etime,cmd | grep VLLM::Worker_TP` 找到**本轮**的 4 个进程，按精确 pid 发 SIGKILL。之后 nsys 约 10 分钟写完报告（约 4.6GB）。
- 导出与分析（导出约 10 分钟、约 15GB）：

  ```bash
  /opt/nvidia/nsight-systems-cli/2025.6.1/target-linux-x64/nsys export --type sqlite -o $O/decode.sqlite $O/decode.nsys-rep
  .venv/bin/python $E/idle_breakdown.py $O/decode.sqlite $O/inflight_samples.tsv 110
  .venv/bin/python $E/gap_host_activity.py $O/decode.sqlite 4 300 360
  ```

  `idle_breakdown.py` 只统计服务端同时解码 ≥110 个请求的那一段，并以每步只发一次的槽位映射内核切步。它把每步拆成计算、归约、原地等取数、完全空闲四块，再把空闲分为步交界和前向途中，并按空洞长短统计四卡是否同时空。原轮输出：步长均值 63.26ms，完全空闲 3.80–4.21ms；50–150ms 空洞每千步 11.9 个，没有一个是四卡同时空（各 worker 各自回收）；150ms 以上每千步 2.7 个，94% 是四卡同时空（调度进程回收）。

  `gap_host_activity.py` 回答空洞期间主机在干什么。0.2–0.5ms 的空洞后，下一个内核在下发后约 3.4ms 才开始执行，说明它早已排队、在等别的流；0.5–2ms 的空洞约 1µs，是在等主机下发；≥2ms 的空洞里，模型线程中位只发了 3 次显卡调用，最长沉默占空洞的 88%，说明线程被不碰显卡的东西挡住了。

### 4. 主线程分阶段计时钩子

```bash
O=/tmp/repro-stall
bash $E/run_round.sh $O HOOK=$PWD/$E/stall_diag_hook UKV_STALL_DIAG=1 UKV_INJECT_PREP_SPIN_MS=0
.venv/bin/python $E/parse_stall_diag.py $O/decode.log 53.5
```

钩子（[stall_diag_hook/sitecustomize.py](stall_diag_hook/sitecustomize.py)）只在 decode 侧进程生效，不改仓库代码。它在 worker 主线程上给每步的各阶段计时：两次调度消息之间的空档、收消息、排空上一步写回、四个准备函数、前向、采样，外加垃圾回收停顿；另有一个 1ms 采样线程，记录主线程卡在同一条字节码 ≥2ms 的位置。每 1000 步往 decode.log 打一段汇总，前缀是 `ukv-stall-diag`。`53.5` 表示只看主机步长中位数 ≥53.5ms 的满批窗口。

第一版钩子把引擎弄挂过：采样线程拿着锁时触发了垃圾回收，回收的回调又去拿同一把锁，于是死锁。所以**垃圾回收回调里绝不能拿锁**，现在这版完全不用锁。

### 5. 关自动全量回收，交替对照

```bash
O=/tmp/repro-gc-ab; i=0
for arm in 0 1 1 0; do i=$((i+1)); bash $E/run_round.sh $O/r$i-nofull$arm HOOK=$PWD/$E/gc_ab_hook UKV_GC_AB=1 UKV_GC_NO_FULL=$arm || break; done
.venv/bin/python $E/tpot_summary.py $O/r*-nofull*
.venv/bin/python $E/gc_account.py $O/r*-nofull*
```

两种配置加载同一个钩子（[gc_ab_hook/sitecustomize.py](gc_ab_hook/sitecustomize.py)），只差 `UKV_GC_NO_FULL`：

- 设为 1 时，把最老一代的触发条件改成 10 亿（`gc.set_threshold(700, 10, 1e9)`），自动全量回收永远不会触发；引用计数、前两代扫描和显式 `gc.collect()` 照常。
- 两种配置都每 30 秒打印一行 `ukv-gc-stats`，包含期间每次全量回收的时刻与停顿和进程内存，用来自证回收确实关掉了、内存没涨。启动时打印的 `ukv-gc-ab active ... no_full=True` 证明设置已生效。

### 6. 关回收后的只录显卡 nsys

```bash
O=/tmp/repro-nsys-gcoff
bash $E/run_round.sh $O HOOK=$PWD/$E/gc_ab_hook UKV_GC_AB=1 UKV_GC_NO_FULL=1 \
  UKV_EDGE_NSYS=1 UKV_EDGE_CAPTURE=0 UKV_EDGE_GRAPH_TRACE=node UKV_EDGE_EVENT_TRACE=graph
```

收尾、导出、分析同第 3 步。原轮输出：步长均值 58.08ms（中位 57.11，几乎没变，因为回收只拉长个别步，看中位数会看不出效果）；完全空闲 2.00–2.12ms；50ms 以上空洞每千步 0 个；小于 100µs 的内核交接间隙共 1.39ms/步。

## 文件

| 文件 | 作用 |
|---|---|
| [run_round.sh](run_round.sh) | 一轮完整 P/D 起停与采样，各实验只在后面追加不同的参数 |
| [inject_prep_spin.patch](inject_prep_spin.patch) | 第 2 步的 9 行空转探针 |
| [stall_diag_hook/](stall_diag_hook/sitecustomize.py) / [gc_ab_hook/](gc_ab_hook/sitecustomize.py) | 第 4、5、6 步的启动钩子 |
| [four_funcs.py](four_funcs.py) / [step_budget.py](step_budget.py) | 第 1 步 torch trace 分析 |
| [idle_breakdown.py](idle_breakdown.py) / [gap_host_activity.py](gap_host_activity.py) | 第 3、6 步 nsys 分析 |
| [parse_stall_diag.py](parse_stall_diag.py) | 第 4 步日志汇总 |
| [tpot_summary.py](tpot_summary.py) / [gc_account.py](gc_account.py) | 每轮 TPOT 中位数、回收停顿与内存 |

服务端并发采样器是 [../scripts/poll30_inflight_tpot.py](../scripts/poll30_inflight_tpot.py)。

## 精度门的基础环境

[../scripts/run_accuracy.py](../scripts/run_accuracy.py)（被 bt-append-cells 与 defaults 两组实验调用）从一份旧运行的 `launch.json` 读取基础环境变量。这份文件含本机网络和会话信息，没有入库，路径用 `UKV_ACC_LAUNCH_JSON` 指定。没有这份文件时，要自己写一份只含 `environment` 字典的 JSON，至少包含以下变量（取自原文件）：

```
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7  HF_HOME=/dockerdata/.cache/huggingface  HF_HUB_OFFLINE=1
NIXL_BACKEND=UCX  UCX_NET_DEVICES=bond1  UCX_RCACHE_MAX_UNRELEASED=1024
NCCL_IB_DISABLE=0 NCCL_IB_GID_INDEX=3 NCCL_IB_HCA=mlx5_bond_1,...,mlx5_bond_8 NCCL_IB_SL=3 NCCL_IB_TC=160 NCCL_IB_TIMEOUT=22 NCCL_SOCKET_IFNAME=bond1
VLLM_CUDART_SO_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libcudart.so.13  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
UKV_MODE=unified UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_PLACEMENT_CPP=1
UNIFIED_KV_RESIDENT_PAGE_RATIO=0.4 UNIFIED_KV_WARM_PAGE_BUDGET=0 UNIFIED_KV_WRITEBACK_BG_COPY=1
UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.85 UNIFIED_KV_PD_PREFILL_GPU_MEM_UTIL=0.9
UNIFIED_KV_PD_PYTHON=/dockerdata/vllm-unified-memory-pool/.venv/bin/python
```

那份 `launch.json` 里的 `PYTHONPATH` 指向 2026-09 的旧扩展目录，所以两组调用脚本都在命令行上显式覆盖了 `PYTHONPATH`。自己调用时也必须这样做，否则会悄悄加载旧扩展。
