# 模式 3 D 端 decode 优化计划（2026-11-04 起，新 session 执行）

范围：模式 3（unified KV，PP2×TP4）D 端的 ITL 长尾与静态开销。**不含 P 端前缀命中（问题 1，由用户自己处理）。**
机器：只用甲对（A `28.12.25.181`，B `28.12.128.166`）。
前置材料：同目录 `HANDOFF_m3_unified_kv_20261102.md`（背景与机器说明）、
`REPORT_m3_decode_q2q3_20261103.html`（问题 2 / 3 的完整分析）。

---

## 0. 现状（读这一节就够开工）

> 本节是 11-04 session 开始时的状态。**最新进展**：已完成的优化及收益见第 3 节（最新 T3 为 g4：ITL 58.6 ms、长步
> 摊销 0.55 ms/步），还要做的见第 2 节；最新实验树 `headrb1_q2opt7`（`626169d58c`）。

### 0.1 已完成的优化

- worktree `/dockerdata/wt-ukv-q2opt`，分支 `ukv-q2opt-1103`（在 128.166 上，**不要动主仓库
  `/dockerdata/vllm-unified-memory-pool` 的工作区**，另有 agent 在用）。
  - `ba12e7a79b` baseline：`5500443e07` + scheduler 修复 + pull_worker 泄漏修复，代码与实验树
    `trees/headrb1_leakfix` 完全一致。
  - `6852771c12` perf：D 调度器按请求的簿记（页频率表按请求分桶、admission 结果按请求索引、
    residency store 请求索引 + 批量建记录 + 调度器侧默认关历史、释放时不再逐页做两次空迁移）。
- 对照用 worktree `/dockerdata/wt-ukv-q2opt-base`（detached 在 `ba12e7a79b`，只用来跑基线测试）。
- 实验树：`trees/headrb1_q2opt`（甲 A、B 都有，`.py` 汇总哈希 `2f7243da7c5d856eb64d65437638f044`，
  `_ext` 软链到 `headrb1_fix_ext`）。`headrb1_leakfix` 保持不变作为基线。

### 0.2 当前数字（AgentX p64，甲对，口径：AIPerf 正式窗口，剔除 D profile 触发后 120 s）

| | e3 优化前（headrb1_leakfix） | f1 优化后（headrb1_q2opt） | e2 原生（模式 2） |
|---|---|---|---|
| 输出吞吐 | 186.0 tok/s | 192.7 | 327.7 |
| TTFT 均值 | 89.4 s | 91.9 | 12.4 |
| ITL 均值 / p90 | 83.7 / 96.8 ms | 68.9 / 78.6 | 69.2 / 76.3 |
| D 平均 batch | 16.5 | 15.2 | 26.1 |
| D 步间隔中位 / p99 | 63.7 / 482 ms | 54.9 / 268 | 68.7 / 90 |
| 长步（≥120 ms）摊销 | 14.4 ms/步 | **6.5** | 0.01 |
| 　其中 新请求准入 | 5.38 | 2.14 | — |
| 　其中 请求释放 | 4.70 | 0.56 | — |
| 　其中 等 worker | 4.28 | 3.81 | 0.01 |

注意：ITL 约等于 D 的步长，吞吐约等于 batch ÷ 步长。模式 3 的 ITL 接近原生，是因为 batch 只有原生
的一半（问题 1 导致），**不是 D 已经和原生一样快**。batch 拉上来后，下面两类开销会完整暴露：

- **长步尾部**：6.5 ms/步（上表）。
- **静态开销**（乙对合成负载，48 请求 × 32K，全驻留，两窗口 ITL 均值）：模式 3 60.9 ms，原生 53.4 ms，
  差 7.5 ms。其中 split/admission 链约 3.5 ms（关 split 的 g4 为 57.4），MPS 约 1.3 ms（再关 MPS 的
  g5 为 56.0），剩约 2.6 ms 未定位（g5 的 kernel 总量已与原生相同，差在 `multimem_all_reduce` +1 ms
  与级间等待）。split 路径不能关 MPS（peer fetch 硬性要求，g6 启动即被拒）。

---

## 1. 快速验证方案（核心：每次改动先过快档，攒够了再上慢档）

原理：AgentX p64 一轮约 1.5 小时，其中约 40 分钟是 AIPerf 预热（多轮对话状态建立），正式窗口 30 分钟。
优化效果可以拆成"单次操作的 CPU 成本"、"稳态 decode 每步成本"、"请求进出引起的长步"三类，
每类都可以用更小、更可控的负载在分钟级测出来，只在里程碑处用 AgentX 确认端到端收益。

| 档位 | 用时 | 测什么 | 适用的优化项 |
|---|---|---|---|
| T0 单测 + 微基准 | 秒 – 2 分钟 | 正确性；调度器单次准入 / 释放成本 | W3 及所有调度器侧改动 |
| T1 合成稳态 decode | 约 12–15 分钟 / 变体 | 稳态每步 GPU / 主机成本、ITL（无请求进出） | W2、W4、W5、W6 |
| T2 合成进出负载（churn，需新写 hook） | 约 20 分钟 / 变体 | 请求进出引起的长步：准入、释放、worker 等待 | W1、W3 |
| T3 AgentX p64 | 约 1.5 小时 | 端到端吞吐 / TTFT / ITL | 里程碑确认（建议攒 2–3 项一起测） |

### 1.1 T0：单测与微基准（在 128.166 本机，不占 GPU 机器）

```bash
W=/dockerdata/wt-ukv-q2opt
export PYTHONPATH=$W:/dockerdata/agentx_repro/trees/headrb1_fix_ext
P=/dockerdata/vllm-unified-memory-pool/.venv/bin/python
cd $W
# 单测（约 2 分钟）。已知基线就有的 8 个失败都在 test_single_type_kv_cache_manager.py
# （CSA namespace / partial policy 用例），列表见 /tmp/f0；新增失败才算回归。
UNIFIED_KV_CONSERVE_POOL=0 $P -m pytest -q -p no:cacheprovider -W ignore::DeprecationWarning \
  tests/v1/core/test_single_type_kv_cache_manager.py tests/v1/core/test_block_pool_namespaces.py \
  tests/v1/core/test_prefix_caching.py tests/v1/unified_kv/test_residency.py \
  tests/v1/unified_kv/test_c4a_bundle_managers.py tests/v1/unified_kv/test_replacement.py \
  tests/v1/unified_kv/test_staging_provider.py
# 调度器簿记微基准（秒级）：每组准入 / 释放一个请求的耗时，×30 即生产上一个请求的成本
(cd /tmp && UNIFIED_KV_CONSERVE_POOL=0 $P /dockerdata/agentx_repro/diag_dstep/bench_q2_bookkeeping.py --live 16 --pages 1600)
# 当前：admit 1.78 ms/组、free 0.50 ms/组（优化前 5.43 / 7.21）
```

- 跑大范围对比时，基线在 `/dockerdata/wt-ukv-q2opt-base` 上用同一命令跑（`/tmp/run_q2_tests.sh` 可复用：
  `run_q2_tests.sh WORKTREE OUT`）；**两组不要同时跑**，C++ 扩展测试会互相抢资源出偶发失败。
- lint 用 `uvx ruff@0.14.0 check / format --diff <files>`（主 venv 没装 ruff，不要往共享 venv 装东西）；
  只修自己改动的行，基线文件本身有大量未格式化的行。
- 提交时按文件名 `git add`，worktree 里的 `vllm/third_party/*` 等是软链到实验树的编译产物，不要提交。

### 1.2 部署一个新实验树（每个里程碑一个，不要覆盖已有树）

```bash
W=/dockerdata/wt-ukv-q2opt; NAME=headrb1_q2opt2   # 依次 q2opt2、q2opt3 ...
FILES="$(cd $W && git diff --name-only ba12e7a79b HEAD -- vllm)"   # 相对 baseline 改过的源文件
(cd $W && tar cf /tmp/$NAME.tar $FILES)
for host in local 28.12.25.181; do
  CMD="set -e; cd /dockerdata/agentx_repro/trees && test ! -e $NAME && cp -a headrb1_leakfix $NAME && \
       ln -sfn headrb1_fix_ext ${NAME}_ext && tar -C $NAME -xf /tmp/$NAME.tar && \
       echo \"$(cd $W && git rev-parse --short HEAD) ukv-q2opt-1103\" > $NAME/COMMIT && \
       find $NAME -name __pycache__ -type d -prune -exec rm -rf {} + && \
       cd $NAME && find . -name '*.py' -not -path '*/__pycache__/*' | sort | xargs md5sum | md5sum"
  if [ $host = local ]; then bash -c "$CMD"; else scp -q /tmp/$NAME.tar $host:/tmp/ && ssh $host "$CMD"; fi
done   # 两台的哈希必须一致
```

- 改了 C++（`csrc/unified_kv_*`）时，`_ext` 不能再软链到 `headrb1_fix_ext`，需要重新编译 unified KV
  扩展并放进新的 `${NAME}_ext` 目录（编译方式参考 `trees/README.md` 与 `/dockerdata/agentx_repro/build_ext/`），
  两台机器都要放。
- 启动前确认甲对空闲：两台 `nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l` 为 0，
  A 上没有 `vllm.entrypoints` / `mooncake_master` / `nvidia-cuda-mps` 进程。
- **不要用 `pkill -f <路径>`**（会误杀编排进程），停进程用确切 PID；`run_case_3m.py` 中断后要等两台都完全空闲。

### 1.3 甲对上需要先补的两处脚本改动（乙对已有，甲对没有）

1. `scripts3m/start_3m.sh`（A、B 两台）：把 `\"torch_profiler_with_stack\":false` 改成
   `\"torch_profiler_with_stack\":${UKV_D_PROFILER_WITH_STACK:-false}`（先备份为 `.pre_stack`）。
   乙对的改法见 `/tmp/edit_stack.py`，或直接 diff 乙对 `/dockerdata/ukv3m/agentx_repro/scripts3m/start_3m.sh{,.pre_stack}`。
2. `scripts3m/run_case_3m.py`（A）：`if ukv:` 改成 `if ukv and os.environ.get('AGX_SKIP_PEER_FETCH_WARMUP') != '1':`
   （先备份为 `.pre_skipwarm`）。只在关 split 的变体（`WARM_POLICY=all`）需要。

另外建议先把本机 `/tmp` 下的临时分析脚本存进 `diag_dprof/`（`/tmp` 可能被清）：
`/tmp/kdiff_json.py` → `diag_dprof/kernel_diff.py`（逐 kernel 对比多个 trace），
`/tmp/gapk.py` → `diag_dprof/trace_gaps.py`（步内 kernel 间隙按前后 kernel 归类）。

### 1.4 T1：合成稳态 decode（甲对）

用现成的 `diag_dprof/decode_profile_hook.py`：N 个冷 prompt（随机 token），`ignore_eos`，等 D 跑满后测两个
60 s ITL 窗口，中间采 D profile（默认 30 步，可开 Python 栈）。为了快，用 **24 × 32K**（prefill 约 4–5 分钟，
一轮约 12 分钟）；需要放大静态开销时用 48 × 32K（约 20 分钟）。

队列模板（放在甲 A 的 `runs3m/<run>/queue.sh`，参考乙对 `runs3m/q3g_ablate_1102/queue.sh`，把路径换成甲对的）：

```bash
A=/dockerdata/agentx_repro; R=$A/runs3m/<run>; S=$A/scripts3m
HOOK='"$VLLM_PYTHON" "$AGX_ROOT/diag_dprof/decode_profile_hook.py"'
export UKV_MAX_BATCHED_TOKENS=8192 UKV_D_PROFILER_ITERS=30
run() {  # name tree deployment N prompt [VAR=VAL ...]
  local name=$1 tree=$2 dep=$3 n=$4 prompt=$5; shift 5
  echo "$(date -Is) begin $name $*" >> "$R/queue.log"
  env UKV_TREE_NAME=$tree DPROF_N=$n DPROF_PROMPT=$prompt UKV_D_PROFILER_DIR="$R/$name/dtrace" "$@" \
    bash "$S/run_3m.sh" pair_jia.env "$R/$name" "$dep" $n:0 -- "$HOOK"
  echo "$(date -Is) end $name failed=$(ls "$R/$name"/FAILED_* 2>/dev/null | wc -l)" >> "$R/queue.log"
}
CUT="SMCUT_RESERVE=5 SMCUT_MARLIN_RESERVE=5 LD_PRELOAD=$A/diag_smcut/smcut_shim.so"
# 模式 3 全驻留（静态开销）；PYTHONPATH 里的树名要和 UKV_TREE_NAME 一致
run s_q2opt headrb1_q2opt ukv-store 24 32768 \
  UKV_EXTRA_ENV="PYTHONPATH=$A/diag_smcut:$A/trees/headrb1_q2opt:$A/trees/headrb1_q2opt_ext $CUT UNIFIED_KV_RESIDENT_PAGE_RATIO=1.0"
run s_native headrb1_q2opt native-pp2-store 24 32768
```

读结果：
- ITL：`<case>/p*/*/hook0.log` 末尾 JSON 的 `itl_before` / `itl_after`（取两者 `itl_ms_mean` 的平均）。
- 每步分解：`python diag_dprof/analyze_decode_trace.py --min-generation 1 <dtrace>/dp0_pp0_tp0_*.gz`
  （GPU 时间按类别、graph 发射次数；`gpu_idle` 列含 trace 首尾，**不是步内空闲**，步内空闲用 `trace_gaps.py`）。
- 主机侧：`attribute_stack_trace.py`（同步、发射、拷贝的调用位置与线程）、`trace_selftime.py`（需带栈 trace）。
- 逐 kernel：`kernel_diff.py m3=<trace> native=<trace> [x=<trace>]`。

**第一件事：在甲对上重测 T1 基线**（之前的合成数字都在乙对上，机器不同不能直接比）：
`headrb1_leakfix`（模式 3）、`headrb1_q2opt`（模式 3，应与 leakfix 基本相同，本轮优化不影响稳态）、原生，各 24 × 32K。

### 1.5 T2：合成进出负载（churn，需要新写 `diag_dprof/churn_decode_hook.py`）

目的：在 20 分钟内复现 AgentX 的长步来源——长上下文请求的准入、释放，以及驻留比例 0.4 下的缺页与写回。
建议规格（以 `decode_profile_hook.py` 为基础改）：

- `CHURN_STEADY`（默认 12）个"常驻"请求：冷 prompt `CHURN_STEADY_PROMPT`（32K），`ignore_eos`，
  `max_tokens` 很大，保持 D 上的基础 batch；记录它们的 token 到达时间算 ITL。
- `CHURN_INFLIGHT`（默认 4）个"进出"请求：冷 prompt `CHURN_PROMPT`（64K，随机 token，保证 P 无前缀命中），
  `max_tokens` 在 `[CHURN_MIN_TOK, CHURN_MAX_TOK]`（默认 200–1500）随机；一个结束就立刻补一个，
  使准入 / 释放持续发生。P 上 64K 冷 prefill 约 17 s，稳态大约每分钟 3–4 次准入和释放。
- 等常驻请求都在 D 上跑起来后，测量 `CHURN_WINDOW_S`（默认 600 s），期间不采 profile；结束后写
  `churn.json`（常驻请求 ITL 均值 / p50 / p90 / p99、进出请求数、错误）。
- 配置：模式 3 用 AgentX 同款环境（驻留比例 0.4 是默认值，不要设 `RESIDENT_PAGE_RATIO=1.0`），
  打开 D 逐步计时 hook（`diag_dstep`，见下），这样长步可以按"准入 / 释放 / 等 worker"分类。

```bash
# T2 的 UKV_EXTRA_ENV（模式 3）
DSTEP="PYTHONPATH=$A/diag_dstep:$A/trees/$TREE:$A/trees/${TREE}_ext DIAG_SITE_CHAIN=$A/diag_smcut/sitecustomize.py UKV_DSTEP=1 UKV_DIAG_OUT=$R/$name/dstep"
UKV_EXTRA_ENV="$DSTEP $CUT UKV_NO_FILELOCK_AUDIT=1"
```

读结果：把 A 机 `dstep/` 拷到本地 `a/`、B 机 `dstep/` 拷到 `b/`，用
`python diag_dstep/analyze_dstep.py CASE a b --t0 <窗口起> --t1 <窗口止> --json out.json`，再看长步分类
（`diag_dstep/report_data_q2.py OUT.json NAME=DIR:T0:T1` 会输出按类别的摊销 ms/步、慢准入 / 慢释放的耗时分布与
栈热点、worker 侧阻塞组合）。**T2 基线**：`headrb1_leakfix` 与 `headrb1_q2opt` 各一轮，确认 T2 能复现
e3 → f1 的变化方向（准入、释放两类大幅下降，等 worker 基本不变），之后它就是 W1 / W3 的主要验证手段。

### 1.6 T3：AgentX p64（里程碑确认）

直接复用 `runs3m/q2c_opt_1103/queue.sh`（甲 A），只改 `R`、树名和 run 名。对比对象：e3（优化前）、f1（当前）、
e2（原生），数字见 0.2。用 `report_data_q2.py` 按 AIPerf 正式窗口（`start_time` 起 1800 s）并剔除 D profile
触发后 120 s 统计。**注意：P 端偶发"停滞泄压"崩溃（e1 出现过一次），属于问题 1 范围；若复现，D 侧统计只取崩溃前。**

---

## 2. 待做的优化项（按预期收益与验证成本排序）

只列还需要做的；已完成的优化及收益见第 3 节。编号沿用历史编号（W2、W4、W5、W8 的剩余部分），新增项从 W10 起。
代码位置以函数名为准（行号会漂移）。

**基线**：最新 T3 是 g4（`runs3m/norestore_1104/g4_m3_p64_q2opt6_norestore`：树 headrb1_q2opt6、D 不 restore、W8 开、
D 走 MPS）：ITL 均值 58.6 ms（剔除跨 D profiler 停顿的请求），长步摊销 0.55 ms/步，吞吐 195.3 tok/s，D batch 13.2；
原生 e2 为 ITL 69.2 ms、batch 26.1。D 侧剩下最大的一块是**部分驻留下的静态开销**：T2（驻留 0.4，W8 开、D 不走 MPS）
常驻 ITL 39.62 vs 原生 35.38 ms（差 4.2 ms），而 T1 全驻留只差 0.26 ms。

### W10. 提高 D 的驻留比例（只改配置，最便宜，先做）

**原理**：部分驻留时每层每步都要做缺页检测、远端 fetch、局部 / 远端两遍 attention 与合并、admission，开销随缺页量
增长；g4 中每次 in-graph fetch 平均缺页 457（第 0 级）/ 595（第 1 级）页。驻留比例越高缺页越少，整批全驻留时 W4 快路径
直接走单遍 FlashMLA。W9 之后 D 不再扣住已结束请求的块，g4 中 D 的 KV 池占用均值 0.31、p90 0.46、max 0.59（g3b 为
0.39 / 0.56 / 0.66），而每个请求只驻留 40% 的页，有余量。缺页少了，P 的 copy engine 负载也随之下降（问题 1 受益）。

**做法**：
1. T2 扫 `UNIFIED_KV_RESIDENT_PAGE_RATIO` = 0.4 / 0.6 / 0.8（其余同 T2 现配置），看常驻 ITL 均值 / p99、`wait_ring.py`
   的每次缺页数、快路径触发比例、D 准入是否被 KV 容量卡住或出现抢占、KV 池占用。
2. 取最优值跑一轮 T3（可与 W5 合并），和 g4 比。
3. 长期：按空闲池大小动态调整驻留（空闲多时多驻留、紧张时降级），属设计改动，视 1、2 的结果决定。

**注意**：KV 池占用里包含不受驻留比例影响的组（SWA、indexer 等），不能按 0.31 / 0.4 线性外推；P 端改善后 D batch
变大，余量会缩小。

**验收**：T2 常驻 ITL 向原生靠拢（上限是 4.2 ms 的差距）；T3 ITL 下降，且没有准入阻塞或抢占。

### W4（剩余第 2、3 步）：部分驻留下跳过空转的远端链路

**原理**：第 1 步（已完成）只在整批 decode 行全驻留时走单遍快路径，驻留 0.4 下几乎不触发。某层或某步远端长度为 0 时，
远端 attention、LSE 合并、缺页发布与 admission 分组仍然空转（f1 的 AgentX 分析中第 1 级 ukv kernel 约 1.29 ms/步）。

**代码位置**：`models/deepseek_v4/nvidia/flashmla.py`（`_forward_decode_split`、`_fused_split_segment_factory`、
`_remote_tail`）；admission 分组在 `v1/unified_kv/worker_placement.py:AdmissionPipeline` 与 C++ `AdmissionWorker`。

**做法**：
1. 设备侧条件执行：远端 kernel 读到远端长度为 0 时提前退出（不改 graph 结构），合并 kernel 同理。
2. admission 分组在没有缺页时不做 D2H / 规划 / 拷贝（C++ AdmissionWorker 读到零缺页直接完成任务）。

**验证**：T2（有缺页时不能出错，常驻 ITL 下降）+ logprob 贪心比对；T1 无回归。

**前提要先满足**：g4 正式窗口约 47.8 万个（层 × 步）样本中，缺页为 0 的占 **0.00%**（15 层都是 0%；每层每步缺页
p10 126、中位 466、p90 1274），即驻留 0.4 下这两步一次都不会触发。只有 W10 把驻留提高到出现可观比例的零缺页层步后，
才值得做；做之前先用 `wait_ring.py` 的 `miss_pages` 统计零缺页比例。

### W2（改写）：split 路径的调度元数据跨层复用

**原理**：FlashMLA 的 tile 调度 plan 每层都在 kernel 内重新规划（AgentX 下 `get_mla_metadata` 约 0.57 ms/级）。11-04
分析：按原计划直接复用 `tile_sched_c4a` / `tile_sched_c4a_remote` **不成立**——FlashMLA 只允许在
`topk_length` / `extra_topk_length` 逐行相同的调用间复用 plan，而 split 的局部 / 远端长度是逐层压缩后的个数，层间
不同；DSV4（MODEL1）kernel 直接用 plan 的块区间，长度不一致会漏块或重复。

**做法**：让局部 pass 使用不压缩、远端位置置 −1 的索引与层间不变的 `topk_lens`，与快路径共享每步一次的 plan；或改
FlashMLA 支持跨 segment graph 的持久 plan。

**验证**：T1 / T2（`get_mla_metadata_kernel` 次数与 GPU 时间）、`tests/models/deepseek_v4/test_split_attention_forward_decode.py`、
logprob 比对。预期约 0.5 ms/级；W10 若能把大部分步推到全驻留，这一项收益变小。

### 其他待办（非优化）

1. **报告口径**：AIPerf 的 ITL 均值会被诊断用 D profiler 触发时约 44 s 的停顿污染（g4 中 7 个短输出请求的单请求 ITL
   140–258 ms）。`t3_report.sh` 应同时给出剔除跨 profiler 窗口请求后的 ITL / TTFT，或 T3 不再触发 D profile。
2. **旧树的行为**：W5 / W8 / W9 现在是代码默认值（`c4f846814f`，树 `headrb1_q2opt8` 起），`start_3m.sh` 不再为 D
   注入任何相关变量。用 `headrb1_q2opt7` 及更早的树时，D 会回到旧行为（进 MPS、W8 关、全部 restore），要复现 g4 的配置需
   通过 `UKV_D_ENV` 显式设 `UNIFIED_KV_ASYNC_TABLE_COMMIT=1 UNIFIED_KV_APC_RESTORE=0 UNIFIED_KV_STORE_EXPORT=0` 并让 D 不带
   MPS 变量（旧脚本见 `start_3m.sh.pre_codedefaults`）。

### 低优先级 / 视情况

- **剩余长步**（g4 0.55 ms/步，从 2.27 降下来）：多数两级都没有长 worker 调用，已排除等 P 的 fetch；可能在 engine core
  一侧（调度约 5.2 ms/步；`_free_request` 因请求结束立即释放块，从 0.17 涨到 0.39 ms/步）。前几项做完后再定位。
- **块表瘦身**：模式 3 每步上传 57 MB 块表（T1；原生 10 MB），来源是每个 C4A 层一个 KV 组（stacked family 整族全拷）、
  压缩器状态缓存拆成多个组（builder 原地 clamp，必须全拷）、按 `max_model_len` 全行宽拷。W8 已把第 0 级的拷贝移出关键
  路径，第 1 级本来就与等待重叠，剩下的是拷贝带宽与约 0.45 ms/步的主机 gather；D batch 变大后再评估。
- **W7（P 端 SM 扣减正式化）**：现在是诊断 hook（`diag_smcut`）。正式实现需要统一的"有效 SM 数 = 总 SM 数 − 常驻 CTA
  数"，同时传给 DeepGEMM（取偶数）、Marlin（C++ 加参数）、cuBLAS（2k）和 DSA indexer。属 P 端，是否做由用户决定。
- **P 端前缀命中与吞吐（问题 1，用户负责）**：仍是端到端瓶颈（吞吐 195 vs 原生 328 tok/s，TTFT 96 vs 12 s，
  D batch 13 vs 26）。

---

## 3. 已完成的优化及收益

收益按各自的快档给出（T0 调度器微基准、T1 全驻留稳态 24×32K、T2 驻留 0.4 的进出负载）；T3（AgentX p64）是多项合在
一起的里程碑，见本节下面的表。commit 都在 worktree `/dockerdata/wt-ukv-q2opt` 分支 `ukv-q2opt-1103`，各项的测量细节
见文末进展记录。

**11-05 提交已压成 4 个**（分支 `ukv-q2opt-1103`，基于 `ba12e7a79b`；原 11 个提交保留在备份分支
`ukv-q2opt-1103-pre-squash` = `c4f846814f`，本文和实验树 `COMMIT` 文件里的旧 hash 都还能查到）：

| 新提交 | 合并的旧提交 | 内容 |
|---|---|---|
| `fd3720d521` | `6852771c12`、`778b11dc83` | 调度器准入 / 释放簿记、惰性 residency 记录（W3） |
| `941ddb76cd` | `dd728426c3`、`0863f91230`、`d11a3917f2`、`bc62568f31` | warm READ 分片提交（W1a、W1(a) 续及两个修复） |
| `862f5cef77` | `b2e3e2190c`、`b165557764` | 零远端快路径（W4 第 1 步）、块表提交与 PP 等待重叠（W8） |
| `33aa8d8046` | `626169d58c`、`c4f846814f` | 按请求跳过 restore（W9）及 W5 / W8 / W9 的代码默认值 |

诊断提交 `47159266a9`（慢退役追踪 `UNIFIED_KV_RETIRE_TRACE_MS`）按用户要求未并入：新分支的最终代码与旧 HEAD 只差这一个
提交的改动（已逐行核对）。实验树 `headrb1_q2opt5`–`q2opt8` 里仍带着它。

| 项 | commit / 开关 | 做了什么 | 收益 |
|---|---|---|---|
| 调度器按请求簿记（11-03） | `6852771c12`（树 headrb1_q2opt） | 页频率表按请求分桶、admission 结果按请求索引、residency store 请求索引 + 批量建记录、释放时不再逐页做两次空迁移 | T0 admit 5.43 → 1.78、free 7.21 → 0.50 ms/组；T1 44.56 → 42.86 ms；T2 长步摊销 1.0 → 0.35 ms/步；T3 e3 → f1 准入长步 5.38 → 2.14、释放长步 4.70 → 0.56 ms/步 |
| W3 惰性 residency 记录 | `778b11dc83` | 大批初始 REMOTE 页按段记录，首次单页访问才物化；释放只查在途记录 | T0 admit 1.78 → 0.19、free 0.50 → 0.27 ms/组；T3 g1 准入长步 2.14 → 0.22 ms/步 |
| W1a 分片 warm READ | `dd728426c3`、修复 `0863f91230` | 准入只同步 post 首片 1024 描述符，其余在 PP 等待空档里 post；已完成的分片及时释放 handle | T2 worker 长步 0.22 → 0.01 ms/步；T3 g1 同步 warm 读长步（中位 95 ms、最大约 400 ms）消失 |
| W1(a) 续 每个等待空档多片 | `d11a3917f2`、上限 `bc62568f31` | 每个 PP 等待空档在 10 ms 预算内最多 post 2 片 | warm 读完成所需步数减半（T2 第 1 级 post 轮数 537 → 269，按每步约 55 ms 折算约 1.2 s → 0.6 s） |
| W4 第 1 步 零远端快路径 | `b2e3e2190c`，`UNIFIED_KV_ZERO_REMOTE_FAST_PATH=1`（默认开） | 主机块表镜像证明整批 decode 行全驻留时，C4A 层走单遍 FlashMLA | T1 −2.9 ms（graph 发射 31 → 16、ukv kernel → 0）；AgentX 驻留 0.4 下基本不触发 |
| W8 块表提交与 PP 等待重叠 | `b165557764`；**代码默认**（`c4f846814f`：consumer 默认开，`UNIFIED_KV_ASYNC_TABLE_COMMIT=0` 关） | PP 等待前在计算流记事件，块表 H2D 在侧流上执行，计算流再等侧流 | T1 −1.7 ms（第 0 级计算流上块表 H2D 1.105 → 0.009 ms/步） |
| W5 D 不走 MPS | **代码默认**（`c4f846814f`：consumer 在派生 worker 前去掉 MPS 变量，`UNIFIED_KV_CONSUMER_MPS=1` 保留）；还没进过 T3 | 只有 P 侧派生的 copy engine 子进程需要 MPS（D 之前进 MPS 是脚本对所有进程导出了 MPS 变量的副作用） | T1 −0.9、T2 −1.5 ms |
| W9 关闭 D 侧 restore | 代码 `626169d58c`（按请求：thinking 跳过、chat 保留）+ **代码默认**（`c4f846814f`：P 在条件满足时默认 handoff 导出） | 请求结束时 D 不再把 prompt 页写回 P；prompt 由 P 在 handoff 时导出到 Mooncake | T3 g4 vs g3b：D 每步连接器钩子 1.60/1.62 → 0.27/0.27 ms，长步摊销 2.27 → 0.55 ms/步，ITL 60.7 → 58.6 ms（p99 79.1 → 69.1），TTFT 107.7 → 96.5 s，吞吐 189.8 → 195.3 tok/s；D→P 写回（约 91 GB / 30 分钟）清零；store 命中 92.4 → 93.0%；多轮 logprob 比对无异常 |

**T1 全驻留静态开销**（两窗口 ITL 均值，原生 38.11 ms）：leakfix 44.56 → 簿记 42.86 → +W3、W1a 43.84（+1.0，
疑为波动）→ +W4 第 1 步 40.95 → +W8 39.27 → +D 不走 MPS 38.37，与原生的差距 6.45 → **0.26 ms**。

**T3 里程碑**（AgentX p64，AIPerf 正式窗口，剔除 D profile 触发后 120 s）：

| | e3 优化前 | f1 | g1 | g3b | g4 |
|---|---|---|---|---|---|
| 树 / 配置 | headrb1_leakfix | headrb1_q2opt | q2opt4 + W8 | q2opt6 + W8 | q2opt6 + W8 + 不 restore |
| ITL 均值 / p90（ms） | 83.7 / 96.8 | 68.9 / 78.6 | 61.4 / 70.4 | 60.7 / 69.7 \* | 58.6 / 66.6 \* |
| 长步摊销（ms/步） | 14.4 | 6.5 | 2.28 | 2.27 | 0.55 |
| 输出吞吐（tok/s） | 186.0 | 192.7 | 192.8 | 189.8 | 195.3 |
| TTFT 均值（s） | 89.4 | 91.9 | 100.7 | 107.7 \* | 96.5 \* |

\* 剔除解码期间跨过 D profiler 停顿的请求（只对 g3b、g4 这样统计；e3 / f1 / g1 为 AIPerf 原始值）。原生 e2：ITL 69.2 ms、
吞吐 327.7 tok/s（batch 是模式 3 的两倍）。吞吐和 TTFT 主要受 P 端（问题 1）限制。

**W9 的使用约束**：P 侧必须保持 `UNIFIED_KV_APC_RESTORE` 开（`STORE_EXPORT` 依赖它，`STORE_EXPORT_AT_HANDOFF` 依赖
`STORE_EXPORT`），否则 handoff 导出也没了。不做 restore 时 P 的 finalize 导出（只在 `archive_scheduler._restore_keys`
里触发）不会发生，handoff 导出是 prompt 进 store 的唯一途径；`c4f846814f` 起 P 在 store 导出、producer APC、节省池、
peer fetch 都开且未开 C4A permute 时默认 handoff 导出（显式 `UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=0` 可关）。D 跳过与否
按请求判断：P 标了 `ukv_prompt_exported` 且这次导出不越过 prompt（thinking 模式，或 D 未开 store 导出）时跳过；chat 模式
且 D 开了 store 导出时照常 restore 并导出生成段；没有 store 的部署照常 restore。轻负载下 restore 能让下一轮在 P GPU
上命中，跳过后改为从 store 加载；AgentX 重负载下 P GPU 命中本来只有约 2.5%，不受影响。

**已排除 / 不再需要**：
- W1(b) 的 archive 降开销方案（OFFER 重发退避、plan 批量化、WRITE 分片）：W9 关掉 restore 后没有这部分开销。
- W6（定位关 split、关 MPS 后剩余的约 2.6 ms）：T1 全驻留差距已只剩 0.26 ms。
- W2 的原写法（直接复用 `tile_sched_c4a`）：不成立，第 2 节的 W2 已改写。
- "P copy engine 的 fetch 落地慢导致长步"：g4 正式窗口每 rank 约 47.8 万次 in-graph fetch 等待，p99.9 ≤ 0.017 ms，
  没有一次 ≥ 20 ms。

---

## 4. 建议节奏

1. 排一个队列（约 2.5 小时）：T2 驻留扫描 0.4 / 0.6 / 0.8（W10，每个约 20 分钟），再跑一轮 T3：最优驻留（W5、W8
   已是默认，这一轮也是 W5 的首次 T3 确认），与 g4 比。同时在本机改 `t3_report.sh` 的报告口径。
2. 按驻留扫描结果定 W4 第 2/3 步与 W2：W4 第 2/3 步只有在零缺页层步占比可观时才做（驻留 0.4 下为 0%）；W2 在驻留推不
   上去时更值。
3. 低优先级项视 P 端（问题 1）的进展再看。

## 5. 产出约定

- 每个优化单独一个 commit（`perf(unified-kv): ...`，带 `Co-authored-by: Claude`），提交信息写清原理、改动与测得数字。
- 每个实验目录放 `queue.sh`（说明变量）与结果；数字汇总追加到本文件末尾的"进展记录"。
- 每个里程碑一个新实验树（`headrb1_q2opt2`、`headrb1_q2opt3` ...），在 `COMMIT` 文件里写 commit 号；不覆盖旧树。

## 进展记录

| 日期 | 改动 / 树 | 档位 | 结果 |
|---|---|---|---|
| 11-03 | `6852771c12` / headrb1_q2opt | T0 | admit 5.43 → 1.78 ms/组，free 7.21 → 0.50 ms/组 |
| 11-03 | 同上 | T3（f1） | ITL 83.7 → 68.9 ms；长步摊销 14.4 → 6.5 ms/步；吞吐 186.0 → 192.7 tok/s |
| 11-04 | 1.3 节脚本（甲 A/B） | — | `start_3m.sh`（`.pre_stack`）、`run_case_3m.py`（`.pre_skipwarm`）已改；`kernel_diff.py`、`trace_gaps.py` 已存入 `diag_dprof/`；新增 `diag_dprof/churn_decode_hook.py`（T2）、`diag_dstep/worker_segs.py`、`diag_dstep/t2_collect.sh` |
| 11-04 | 基线 T1 headrb1_leakfix（`runs3m/m3opt_base_1104/t1_leakfix`） | T1 | 24×32K 全驻留，ITL 44.75 / 44.37 ms（均值 44.6）；第 0 级 GPU busy 0.95，nccl 21.3 ms/步 |
| 11-04 | `778b11dc83` W3（store 无历史时大批初始页按段惰性物化；释放路径只查在途记录） | T0 | admit 1.78 → **0.19** ms/组，free 0.50 → 0.27 ms/组；T0 单测 8 个已知失败、无新增，`VERIFY_FULL_SYNC=1` 下同 |
| 11-04 | W2 | 分析 | **按计划写法不成立**：FlashMLA 只允许在 `topk_length`/`extra_topk_length` 逐行相同的调用间复用 plan；split 的局部 / 远端长度是逐层压缩后的个数，层间不同（原生的 `topk_lens` 层间不变才能共享）；DSV4（MODEL1）kernel 直接用 plan 的块区间，长度不一致会漏块或重复。正确做法需改 FlashMLA 或做"层间不变长度 + 跨 segment graph 的持久 plan"，收益约 0.5 ms/步，暂搁置 |
| 11-04 | W1 分析（f1 dstep） | — | 第 0 级 `retire.inputs` 41.9 ms/步是 PP 背压（trace 中第 0 级 GPU 每步 27 ms 在 Broadcast 上等第 1 级），`retire.gpu` 0.1 ms；长步里最大的一类是同步 warm 读：93–97% 时间在 nixl `transfer()`（UCX 逐描述符 post），中位 95 ms、最大约 400 ms |
| 11-04 | headrb1_opt2（11-03 他人实验树）回顾 | — | 已有分片 warm READ（slack 点 post）与 C4A zero-remote 快路径（W4 第 1 步）。其 p1（AgentX p64）warm 读长步消失，但长步总量 6.69 未降，原因是当时 free 路径未修（`_free_request` 每次约 233 ms）；快路径在 48×32K 全驻留下 61.6 → 57.6 ms（原生 53.9） |
| 11-04 | `dd728426c3` W1a（移植 opt2 分片 warm READ + 失败时丢弃未 post 分片） | 单测 | `test_nixl_unified_kv_batching.py` 32 通过（新增 2） |
| 11-04 | 树 headrb1_q2opt2（`dd728426c3` = q2opt + W3 + W1a，哈希 `b93e272b63da2c186d811cfd8eed4949`） | 排队 | `runs3m/m3opt_q2opt2_1104`（贪心分片压力检查、T2、T1）→ `runs3m/m3opt_t3_1104`（T3 g1） |
| 11-04 | 基线 T1 headrb1_q2opt / 原生（`m3opt_base_1104/t1_q2opt`、`t1_native`） | T1 | 24×32K 全驻留，ITL 均值：leakfix 44.6、**q2opt 42.9**、**原生 38.1**（静态差 4.8 ms/步）。第 0 级 trace（rank0，q2opt vs 原生）：attention 3.37 vs 2.58（含 `get_mla_metadata` 33 次 0.59 ms）、ukv kernel 0.70 vs 0、`multimem_all_reduce` 3.83 vs 3.24、Marlin 6.80 vs 7.29，步内间隙 0.45 vs 0.34；非等待 GPU 工作约 +2.0 ms（第 1 级约 +1.75 ms）。第 0 级主机在步内阻塞（step 注解 41.5 vs 7.1 ms，原生主机提前发射、模式 3 与 GPU 锁步），但 GPU 步内几乎不饿。第 1 级每步有一个 11.9 ms 的"末尾 D2H → 下一步 SendRecv"空闲，是 PP 松弛（SendRecv 仍等 9.7 ms），暂不在关键路径；说明第 1 级主机步间工作比原生多约 12 ms，第 0 级变快后可能暴露 |
| 11-04 | `b2e3e2190c` W4 第 1 步（移植 opt2 zero-remote 快路径：主机块表镜像证明整批 decode 行全驻留时走单遍 FlashMLA；检查用 `min()` 代替 `(x<0).any()`，24–64 行 × 512 页 5–8 µs/层） | 单测 | `test_unified_kv_remote_guard.py` 11 通过（新增 2，CPU）；GPU 用例 `test_split_attention_forward_decode.py` 甲对空闲时再跑 |
| 11-04 | 树 headrb1_q2opt3（`b2e3e2190c` = q2opt2 + W4 第 1 步，哈希 `ca251186d0155ee2ccc534792a75e136`） | 排队 | `runs3m/m3opt_q2opt3_1104`（T3 之后）：全驻留贪心 A/B（快路径开 / 关，应逐字一致）、T1、T2 |
| 11-04 | T1 第 1 级 11.9 ms 空闲的来源 | 分析 | 第 1 级主机步间 22 ms 在 `gloo:recv`（等第 0 级的中间张量元数据）；模式 3 第 0 级主机步内与 GPU 锁步，只比自己的 NCCL send 早约 10 ms 发出元数据（原生早约 30 ms），所以第 1 级 recv 发射晚、但 SendRecv 仍等 9.7 ms，不在关键路径 |
| 11-04 | 基线 T2 headrb1_leakfix（`m3opt_base_1104/t2_leakfix`，12×32K 常驻 + 4×64K 进出，驻留 0.4） | T2 | 常驻 ITL 均值 42.91 / p99 59.1 / p99.9 234 / max 468 ms，batch 13.8，准入 2.8 次/分。长步摊销 1.0 ms/步（慢准入 0.39、慢释放 0.39、worker 0.21）。慢准入 p50 154 ms（68% 在 residency 逐页建记录），慢释放 p50 171 ms（75% 在 residency 逐页迁移），worker 长步全是同步 warm 读（`warm.first_post` 约 52 ms）。与 AgentX 同类，但进出频率低一个量级，摊销绝对值小 |
| 11-04 | **新发现 W8：块表 H2D 提交** | 分析 | T1 两级每步都上传 **57 MB** 块表（计算流上 1.19–1.26 ms），原生 10.3 MB（0.20 ms）；AgentX f1（batch 15）35 MB / 0.79 ms，e2（batch 31）13 MB / 0.27 ms。来源：模式 3 每个 C4A 层一个 KV 组（15 成员的 stacked family，hybrid 块不走增量提交，每步整族 [0:num_reqs] 全拷 11.8 MB），压缩器状态缓存被拆成 4 个 block 8 组 + 5 个 block 4 组（builder 原地 clamp，必须全拷），且每次都按 `max_model_len` 全行宽（65536 / 32768 列）拷 num_reqs 行。**只有第 0 级在关键路径上**：第 0 级的 sampled-token broadcast 在计算流（stream 96）上，大拷贝全部排在它之后；第 1 级的中间张量 irecv 在独立 NCCL 流（stream 136）上，大拷贝本来就在等待期间执行。预期收益约 1.0–1.2 ms/步（T1）、约 0.8 ms/步（AgentX）。另：family 提交的主机侧 gather 约 0.45 ms/步，落在 PP 等待窗口内 |
| 11-04 | `b165557764` W8（原 `972e3c63db`，仅改提交说明）（PP 等待前在计算流记事件；`_prepare_inputs` 的提交在侧流上只排在该事件之后，计算流随后等侧流；`UNIFIED_KV_ASYNC_TABLE_COMMIT=1` 开启，仅 PP>1；实际起作用的是第 0 级） | 待测 | 提交前的 retire / drain 仍是主机等待，提交之后的 clamp / padding / 前向内 patch 仍排在拷贝之后，`prepare_inputs_event` 仍覆盖 pinned 源。`start_3m.sh`（A/B，备份 `.pre_denv`）新增 `UKV_D_ENV`（只给 D 的 VAR=VAL） |
| 11-04 | 贪心比对方法修正 | — | q_det_1103（上个 session）已证明：同一 flag、全驻留、batch 1 的两次运行输出在几十个字符内就分叉（0/8 一致），逐字比对无法区分 bug 与噪声。新增 `diag_dprof/greedy_logprob_hook.py`：记录每个生成 token 的 logprob 与 top-5，`--compare` 在公共前缀上比 logprob 差，并看分叉处两边 top1−top2 margin（噪声只在 margin≈0 处分叉；读错页会在高置信处分叉或前缀 logprob 大幅偏移）。q2opt3 队列里"应逐字一致"的预期作废 |
| 11-04 | 树 headrb1_q2opt4（现 `0863f91230` = q2opt3 + W8 + W1a 完成检查修复，哈希 `a665b70ceecdd92609281c601674da3a`）与队列重排 | 排队 | 撤掉尚未开始的 q2opt3 / 旧 T3 / 旧 W5 队列（脚本留作 `.superseded`）。新链：`m3opt_q2opt2_1104`（进行中）→ `m3opt_q2opt4_1104`（`g_chunk16` 复测 → logprob 贪心 6 轮 → T1×2 → T2；`decide.py` 写 `DECISION`）→ `m3opt_t3_1104`（始终 q2opt4；DECISION=async 时开 W8）→ `m3opt_w5_1104`（D 不走 MPS，flag 跟随 DECISION） |
| 11-04 | 基线 T2 headrb1_q2opt（`m3opt_base_1104/t2_q2opt`） | T2 | 常驻 ITL 均值 **41.64**（leakfix 42.91）/ p99 57.6 / p99.9 154（234）/ max 233（468）ms；长步摊销 **0.35**（1.0）ms/步：慢准入 0.13（0.39）、慢释放 0（0.39）、worker 0.22（0.21，仍全是同步 warm 读，`warm.first_post` 约 50 ms）。**T2 复现了 e3 → f1 的方向**（准入、释放大降，worker 不变），可作为 W1 / W3 的主验证手段。AgentX 第 0 级步内 GPU 间隙 f1 0.52 / e2 0.33 ms/步，主机锁步没有造成 GPU 饥饿 |
| 11-04 | 基线 T2 原生（`m3opt_base_1104/t2_native`） | T2 | 常驻 ITL 均值 **35.38** / p99 38.1 / max 89 ms，长步 0，batch 13.9。模式 3（q2opt）相对原生：ITL +6.3 ms、长步摊销 +0.35 ms/步（worker 同步 warm 读） |
| 11-04 | `g_q2opt2_chunk16` 失败 | 发现 | `UNIFIED_KV_WARM_READ_CHUNK=16` 下前 6 个贪心请求输出正常，随后第 1 级 worker 在 `cuEventQuery` / `ucp_worker_arm` 段错误。根因：`_pop_done_transfers` 在仍有未 post 分片时把该请求的**全部**已 post handle 都挡在完成检查之外，小 chunk 会积压数百个已完成的 UCX handle |
| 11-04 | `0863f91230` W1a 修复（已 post 分片照常检查并释放 DONE handle，只把"请求完成"推迟到最后一片 post 完） | 单测 | `test_nixl_unified_kv_batching` 中 warm 相关 2 通过（断言中间 DONE 会被释放）；树 q2opt4 更新为哈希 `a665b70ceecdd92609281c601674da3a`；q2opt4 队列开头加 `g_chunk16` 复测；T3 无论 DECISION 如何都用 q2opt4（async 关则不开 `UKV_D_ENV`） |
| 11-04 | T1 汇总（24×32K 全驻留，两窗口 ITL 均值） | T1 | q2opt 42.86 → q2opt2 43.84（+1.0，原因未定位，T1 稳态无准入，疑为运行间波动）→ **+W4 第 1 步 40.95**（−2.9；graph 发射 31 → 16、ukv kernel 0）→ **+W8 39.27**（−1.7；第 0 级计算流上块表 H2D 1.105 → 0.009 ms/步）→ **+D 不走 MPS 38.37**（−0.9）；原生 38.11，静态差 4.75 → **0.26 ms** |
| 11-04 | T2 汇总（驻留 0.4） | T2 | 常驻 ITL 均值 / p99 / max：q2opt 41.64 / 57.6 / 233；q2opt2 41.81 / 53.5 / 157；q2opt4+W8 41.09 / 51.9 / 141；+D 不走 MPS 39.62 / 49.9 / 144；原生 35.38 / 38.1 / 89。长步摊销 0.35 → **0.01**（W1a 后 worker 同步 warm 读长步消失）。部分驻留下 split 链仍在，静态差约 4.2 ms（W4 第 1 步不触发） |
| 11-04 | `g_chunk16` 复测（q2opt4，含 `0863f91230`） | 贪心 | 8/8 完成、输出连贯，W1a 段错误已修复 |
| 11-04 | logprob 贪心（`m3opt_q2opt4_1104`，DECISION=async） | 正确性 | logprob 为 bf16 量级粒度（margin 以 0.125 为步长），同 flag 噪声 worst 0.36；fast / W8（全驻留）/ W8（驻留 0.4）各对 worst 0.35–0.44、无超出噪声的高置信分叉，与噪声同量级。只能排除大错，不能证明逐位等价 |
| 11-04 | **T3 g1**（`m3opt_t3_1104/g1_m3_p64_q2opt4`，q2opt4 + W8，MPS 仍开） | T3 | 同口径（AIPerf 正式窗口、剔除 profile 后 120 s；该口径复现 e3 14.36、f1 6.51）：吞吐 **192.8**（f1 192.7）tok/s；TTFT 100.7（91.9）s；**ITL 61.4 / p90 70.4**（68.9 / 78.6）ms；D batch 13.4（15.2）；步长中位 53.3、均值 57.1（63.7）、p99 **134**（268）ms；长步摊销 **2.28**（6.51）ms/步：准入 0.22（2.14）、释放 0.24（0.56）、worker 1.83（3.81，现以"等 staging 分区退役"为主，同步 warm 读已消失）。吞吐不变说明系统受 P 端（问题 1）限制，D 侧改进体现为 ITL |
| 11-04 | g1 的 TTFT +8.8 s | 分析 | W1a 每步只 post 一片：g1 第 1 级 410 次准入共 8951 片（约 22 片/请求、约 4.6 ms/片），请求要约 22 步（约 1.2 s）才报"加载完成"，f1 同步 post 约 95 ms。可解释约 1 s；其余大概率是 P 端排队波动（问题 1 范围）。改进：每个 slack 窗口在时间预算内连续 post 多片（W1b） |
| 11-04 | W1(b) 定位（g1 dstep） | 分析 | 第 0 级 200 次 ≥120 ms 的 `execute_model` 中 90% 采样落在 `_forward_decode_split → retire_staging_partition → AdmissionWritebackTicket.retire`（逐分区路径，不是步首的延迟全退役），`retire.inputs` 中位 125 / p90 546 / max 1153 ms，`retire.gpu` 约 0.1 ms。staging 已是 8 分区，即第 i 层要等第 i−8 层的 native writeback 作业完成。`inputs_retired` 由单线程 executor 在作业 `done` 事件落地后发布；作业串行执行，且其 stream 上先有 `fetch_landed_spin`（等 P 卡 copy engine 把本层 fetch 写进 D 的 staging）再做 install 拷贝。与准入弱相关（准入后 50 步内占 53%，全体 35%；长退役时 batch 16.0，平均 13.4）。现有数据无法区分"executor 积压"与"等 P 侧 fetch 落地"；g1 的 60 步 profile 里没有长步 |
| 11-04 | `d11a3917f2` W1(a) 续（slack 点按预算连续 post 多片，`UNIFIED_KV_WARM_SLACK_BUDGET_MS` 默认 10 ms，至少一片） | 单测 | batching 测试 + remote guard 共 44 通过（新增 1；需 `UNIFIED_KV_CONSERVE_POOL=0`，与计划 T0 命令一致）；T0 套件 8 个已知失败、无新增 |
| 11-04 | `47159266a9` 诊断：慢退役时间线（`UNIFIED_KV_RETIRE_TRACE_MS=N`：先以 N ms 超时做 native 等待，超时才每 0.5 ms 轮询 `task_state` 并打印各阶段到达时刻 `ukv-retire slow: ...`） | — | 正常退役零额外开销 |
| 11-04 | 树 headrb1_q2opt5（`47159266a9`，哈希 `3410d6f89d47b158ab1afdee638fdac4`） | 排队 | `runs3m/m3opt_q2opt5_1104`（08:57 起）：`g_chunk16_q5` → `t2_q2opt5`（W8 开 + 退役追踪）→ `g2_m3_p64_q2opt5`（与 g1 同配置 + `UNIFIED_KV_RETIRE_TRACE_MS=50 UNIFIED_KV_WRITEBACK_WAIT_TRACE=1`），约 11:00 结束 |
| 11-04 | `g_chunk16_q5` 失败 | 发现 | q2opt5 上 `CHUNK=16` + 预算 10 ms 时每个等待窗口约 post 100 个小 transfer，第 1 级 worker 再次在 `cuEventQuery` / `ucp_worker_arm` 段错误（0/8）。q2opt4 上同 chunk、每窗口一片时通过，判断为 NIXL UCX 线程（num_threads=4）推进同一 worker 时主线程突发大量小 post 触发的 UCX 层问题。默认 1024 描述符/片时每窗口 2 片，正在跑的 T2/T3 仍代表默认配置，未中止 |
| 11-04 | `bc62568f31` 每个 slack 点最多 post `UNIFIED_KV_WARM_SLACK_MAX_PIECES`（默认 2）片 | 单测 | batching 33 通过；默认 chunk 下行为不变。树 headrb1_q2opt6（哈希 `1ae20829ee845246d86187840c96f11c`），`runs3m/m3opt_q2opt6_1104` 排在 q2opt5 之后复测 `g_chunk16_q6` |
| 11-04 | T2 headrb1_q2opt5（`m3opt_q2opt5_1104/t2_q2opt5`，W8 开 + 退役追踪） | T2 | 常驻 ITL 41.32 / p99 51.8 / max 136 ms，长步 0.01，0 错误（与 q2opt4 的 41.09 同噪声）。**W1(a) 续生效**：同样 43 次准入，第 1 级 piece-post 轮数 537 → 269（每轮 2 片），warm 读完成所需步数减半 |
| 11-04 | 慢退役追踪（T2 的 8 条） | 分析 | 全部形如 `waited≈72–92ms since_arm≈3ms parked=8 at_entry=['armed']`，之后各阶段同时到达：该作业刚 arm 约 3 ms，executor 尚未开始（未 plan_ready / started），模型线程就要复用它的分区。staging 一个事件按 `ceil(缺页数 / 每分区容量)` 占连续多个分区（最多 8 个，放不下时从 0 号回绕），新准入的长请求缺页多时单层事件可占满整块 arena，下一层只能等上一层的准入整体完成（P 侧 fetch 落地 + install），8 层流水退化为串行。g2 的追踪用于确认 AgentX 的 125–1150 ms 是否同一机制 |
| 11-04 | T3 g2（`m3opt_q2opt5_1104/g2_m3_p64_q2opt5`） | T3 | **P 端在正式窗口第 13 分钟崩溃**（`gpu_model_runner._update_states` 里 `self.requests[req_id]` KeyError，与 e1 在未改动的 headrb1_leakfix 上的崩溃同一签名，属问题 1），AIPerf 2140 个错误、只完成 165 个请求，端到端数字不可用。崩溃前 D 侧：步长中位 52.7、均值 54.5、长步摊销 2.09 ms/步 |
| 11-04 | g2 慢退役追踪（926 条，剔除崩溃后 8 条 30 s 挂起） | 分析 | **916/926 在 50 ms 时作业仍只有 `armed`**（admission plan 未就绪，即 GPU 还没跑到该层的 miss detect / grouping D2H）；plan 一就绪，`inputs_retired` 0.6–1.7 ms 内跟上，**executor 与 install 拷贝不是瓶颈**。94% 落在每级第一个 C4A 层（group 1 / 16），`since_arm`≈3 ms，`parked=8`：步首主机 3 ms 内跑出 8 层，然后等 GPU 越过 PP 等待并做完第 1 层。即"等 staging 分区退役"只是主机等 GPU 的位置，根因在 GPU 时间线。g1 跨级对照：第 0 级 107 次长退役期间第 1 级全部也在长调用（55 次在等第 0 级输出、46 次在自己的退役），符合"两级 GPU 被同一外因拖住"，首要怀疑 P 卡 copy engine 在重 prefill 下的 fetch 落地延迟 |
| 11-04 | 诊断：in-graph fetch 等待计时落盘 | — | `diag_dstep/sitecustomize.py`（A/B，备份 `.pre_waitring`）在 `UKV_WAIT_KERNEL_TIMING=1` 时每 2000 次 `execute_model` 把 peer-fetch 扩展的等待计时环（每次 `ukv_wait_completion_in_graph_kernel` 的 globaltimer 起止、层、fetch_seq、缺页数，环容量 2^18）追加到 `dstep/wait_*.bin`，并写 `waitsync` 对时记录 |
| 11-04 | 队列 `m3opt_q2opt6_1104/queue2.sh` | 排队 | `g_chunk16_q6`（11:02 起）之后：`t2_wait_q6`（T2 + 等待计时，验证落盘）→ `g3_m3_p64_q2opt6`（AgentX，与 g1/g2 同配置 + 等待计时 + 退役追踪；顶替 g2 作 W1(a) 续的里程碑），约 13:15 结束 |
| 11-04 | `g_chunk16_q6`（q2opt6，每窗口至多 2 片） | 贪心 | 通过，无段错误（7 条有内容、1 条空输出，基线也出现过空输出） |
| 11-04 | T2 + 等待计时（`m3opt_q2opt6_1104/t2_wait_q6`） | 诊断 | 落盘可用（每 rank 约 30 万条）。**in-graph fetch 等待几乎为 0**：8 个 rank p99.9 ≤ 0.03 ms、max 1.4 ms，T2 里 GPU 从不等 P 的 fetch |
| 11-04 | **W1(b) 根因：请求结束时的 unified KV archive 工作在模型线程上同步执行** | 分析 | T2 的 8 次长调用全部发生在请求离开 D 的那一步（run 15→14、14→13），两级同一步里 `conn.prepare_unified_kv_archives` 10–52 ms + `conn.get_finished` 8–38 ms，第 1 级该步 130–152 ms，第 0 级随之在首层退役里等。g1（30 分钟）：`prepare_unified_kv_archives` 361 次（约每个结束请求一次）p50 19.6 / p99 140 / max 538 ms；`get_finished` ≥20 ms 的 220 次、max 530 ms；每级约 17 s 模型线程时间成块阻塞，与 worker 类长步 1.83 ms/步量级吻合。栈：prepare 中 34–45% 在 `_plan_unified_kv_restore` 逐页建 `ArchivePage`、19–32% 在 `ArchivePlan.validate` 逐页校验、10–20% 在建 / 记 CUDA event；get_finished 中 42–54% 在 `archive_worker._write` 同步 post archive NIXL WRITE（与 W1(a) 的 warm READ 同类），其余为 restore 描述符构建、offer 序列化与校验。该路径是"D 把 KV 交还 P 供下一轮前缀复用"的 restore / export 协议，属问题 1 链路，改动前需与用户确认 |
| 11-04 | **交接** | — | 本轮全部进展、根因分析与下一步清单已写成 `REPORT_m3_decode_opt_20261104.html`（同目录，`agentx_repro/diag_dstep/make_report_m3opt_1104.py` 生成，含图）。新 session 从该报告第 5 节开始：① 分析 g3b（`m3opt_q2opt6_1104/g3b_m3_p64_q2opt6`，12:06 起约 13:40 结束；g3 在 Mooncake store 启动阶段失败，vLLM 未启动）；② W1(b) archive 降开销方案**等用户决定**（两者都做 / 只做 WRITE 分片 / 不动 / 先看 g3）。本轮临时分析脚本已存入 `diag_dstep/`（`t3_report.sh`、`archive_stacks.py`、`retire_*.py`、`cross_stage.py`、`t2_long_ctx.py`、`wait_ring.py`） |
| 11-04 | W5 可行性 | 分析 | copy engine 的常驻 CTA 本来就在 P 侧 worker 派生的独立 MPS 子进程里（`PeerFetchProducerHost`），硬性 MPS 检查只在该子进程；D 成为 MPS 客户端只是因为 `start_3m.sh` 对所有进程导出了 `CUDA_MPS_PIPE_DIRECTORY`。NVIDIA MPS 文档：Volta 起支持 MPS 客户端与非 MPS 进程间的 CUDA IPC；甲对 GPU 为 Default 计算模式。`start_3m.sh`（A/B，备份 `.pre_dnomps`）新增诊断开关 `UKV_D_NO_MPS=1`（D 分支 unset MPS 变量），排队 `runs3m/m3opt_w5_1104`（现排在新 T3 之后）：T1、T2 各一轮 |
| 11-04 | W5 结果（`m3opt_w5_1104`，D 不走 MPS，P 与 copy engine 子进程仍为 MPS 客户端） | T1/T2 | 启动与 peer fetch 正常（MPS / 非 MPS 间 CUDA IPC 可用），T2 0 错误。T1 39.27 → 38.37（−0.9）、T2 41.09 → 39.62（−1.5）。尚未进 T3 |
| 11-04 | AgentX 下的静态开销（f1 第 1 级 vs e2） | 分析 | f1 batch 15 每步 GPU 工作 26.1 ms，e2 batch 31 为 34.0 ms；按 MoE 折算到同 batch，模式 3 D 侧静态开销约 2.5–3 ms/级（约 8%），其中 ukv kernel 1.29、`get_mla_metadata` 0.57、块表 H2D 0.79（W8）。T1 的随机 token 让 MoE 只激活少量专家（batch 24 Marlin 7.8 ms，AgentX batch 15 为 13.1 ms），T1 低估 MoE，但不影响模式 3 / 原生的相对比较 |
| 11-04 | g3b 预热段初看（12:21，65 个会话中 17 个） | 诊断 | fetch 等待环每 rank 只有约 17 次 fetch（预热上下文短、几乎不缺页），全部 < 0.1 ms；无 > 50 ms 慢退役；archive 19 次。结论要等正式窗口 |
| 11-04 | **archive 全量成本（g1 正式窗口，`diag_dstep/archive_cost.py`）** | 分析 | P 侧日志：383 个结束请求全部走 restore，360 个有 D→P WRITE，共 93 GB / 30 分钟（每个 p50 199 MB、p90 500 MB，8 rank 合计）；P 从收到 OFFER 到 prepare p50 7.8 s / p99 15.5 s，D 持有已结束请求的块 p50 20 s / p99 36 s。D 每 rank 每级 offer 的页数 = 15 个 C4A 层 × prompt/64（p50 89k token ≈ 2.1 万页，最大 5.5 万页），WRITE 约占 12%（p50 约 2.5k 描述符）。**D 模型线程上 archive 相关时间合计 1.27（第 0 级）+ 1.30（第 1 级）≈ 2.6 ms/步**，远大于只看 ≥20 ms 调用时的估计：同步 prepare 约 0.3 ms/步/级；首次 offer（validate ×2 + `to_wire` + msgpack，p50 约 21 ms，微基准与实测一致）约 0.25；**OFFER 重发约 0.55**；WRITE post 约 0.18。钩子时间在关键路径上：步间隔中位随钩子时间同步上升（钩子 3.1 ms → 间隔 +5 ms，两级同时做同一请求的 archive），next_idle 中位 0.1 ms |
| 11-04 | **新发现：restore OFFER 每 100 ms 重发、最多 64 次** | 分析 | `archive_worker._send_pending` 对 outbox 里每条通知按 `_RETRY_INTERVAL_S=0.1` 重发直到对方回应，OFFER 只在收到 ACCEPT 时出队；restore 的 OFFER 带全部页（1.5–4 MB/rank），P 平均 8 s 才 ACCEPT，所以几乎每个 archive 都发满 64 次（6.4 s）。证据：冻结后 0–6 s 内钩子 ≥1 ms 的步占 23–49%，7 s 降到 9–11%，8 s 后 2–4%（第 0 级在 `get_finished`、第 1 级在 `start_load_kv`→`archive.start`→`poll` 里发）。D 侧每次发送 1–5 ms，两级合计约 1.1 ms/步；P 侧每份副本在模型线程上做 blake2b 去重（1.5–4 MB，1.6–4.2 ms），每 P rank 约 2.4 万份 / 30 分钟，估计占 P 模型线程 2–3%。另：重复的 ACCEPT 在 `_write` 里先重算 `_restore_writes`（遍历全部 offer 页）再判断已 accepted |
| 11-04 | restore 是否有必要 | 分析 | P 前缀命中（`metrics.jsonl` 计数器，新增 `diag_dstep/prefix_hits.py`）：g1 正式窗口 P 自己的 GPU 前缀命中 1.22M / 51.6M token（**2.4%**），store 命中 36.2M / 39.1M（92.6%）；原生 e2 的 P GPU 命中 78.6%。g3b：2.5% / 92.4%。restore 写回的只是 prompt 页（thinking 模式 `_stores_generated` 为假，restore 的 `tokens` = prompt 长度），且 P 已在 handoff 把 prompt 导出到 Mooncake（g1 493/493 `phase=handoff`，finalize 导出全部 `covered_at_handoff`）。结论：restore 对命中几乎没有贡献 → 决定关闭（W9） |
| 11-04 | **W9 脚本改动**：`scripts3m/start_3m.sh`（A/B，备份 `.pre_norestore`，md5 `42e1dccc…`）新增 `UKV_D_RESTORE`（默认 0） | — | D 追加 `UNIFIED_KV_APC_RESTORE=0 UNIFIED_KV_STORE_EXPORT=0`，P 不变；store 部署要求 `UKV_STORE_EXPORT_AT_HANDOFF=1` 否则退出。配置解析（`_parse_unified_kv_config`）与替身 python 干跑两个分支均符合预期 |
| 11-04 | g3b（`m3opt_q2opt6_1104/g3b_m3_p64_q2opt6`，restore 开，13:33 结束，未崩溃） | T3 | 吞吐 189.8 tok/s，TTFT 107.1 / p90 168.9 s，ITL 61.0 / p90 69.9 ms，416 请求 0 错误；D batch 13.0，步长中位 53.5、均值 56.3、p99 135.6、p99.9 500 ms，长步摊销 2.27 ms/步（worker 1.84）；archive 模型线程 2.41 ms/步，restore 370 个、写回 91.4 GB、D 持有 p50 21.4 s |
| 11-04 | **T3 g4：关 restore**（`runs3m/norestore_1104/g4_m3_p64_q2opt6_norestore`，与 g3b 仅差 `UKV_D_RESTORE=0`） | T3 | 0 失败、0 错误；两级 D 进程环境确认 `APC_RESTORE=0 STORE_EXPORT=0`，D 无 `UKV archive` 日志，P 每个请求都有 handoff 导出（499 次）、无 finalize 导出。**D 每步连接器钩子 1.60/1.62 → 0.27/0.27 ms**，钩子 ≥1 ms 的步 28% → 2.4%，worker 长调用 225/247 → 5/27；步长均值 56.3 → 54.3、p99 135.6 → 107、p99.9 500 → 158、max 1273 → 865 ms；长步摊销 **2.27 → 0.55** ms/步。AIPerf：吞吐 189.8 → **195.3** tok/s，请求 416 → 433；剔除跨 D profiler 触发窗口的请求（g3b 29 个、g4 36 个）后 ITL 均值 **60.7 → 58.6**、p50 61.5 → 59.4、p90 69.7 → 66.6、p99 79.1 → 69.1 ms，TTFT 均值 **107.7 → 96.5** s（g1/g3b 同配置 TTFT 差 6 s，此项接近噪声上限）。P GPU 前缀命中 2.5 → 1.4%，store 命中 92.4 → 93.0%。D KV 池占用均值 0.39 → 0.31（p90 0.56 → 0.46） |
| 11-04 | g4 原始 ITL 均值 61.6 > g3b 61.0 的原因 | 分析 | 两轮在 D profiler 触发时都停顿约 44 s（第 1 级一次 41–44 s，第 0 级两次约 21 s，在步长统计的剔除窗口内），g4 恰有 7 个短输出请求（osl 229–548）跨过停顿，单请求 ITL 被抬到 140–258 ms；g3b 跨停顿的是长输出请求（osl 1300–1500，约 90 ms）。与 restore 无关 |
| 11-04 | AgentX 下 GPU 是否等 P 的 fetch（g4 正式窗口，`wait_ring.py`） | 诊断 | 每 rank 约 47.8 万次 in-graph fetch 等待，平均每次缺页 457（第 0 级）/ 595（第 1 级），p99.9 ≤ 0.017 ms、max 0.8 ms，**无一次 ≥ 20 ms**：P copy engine 不是长步来源。g4 剩余长步多数两级都没有长 worker 调用 |
| 11-04 | **`626169d58c` W9 代码层**（P 在 handoff 导出排队成功时给 `kv_transfer_params` 置 `ukv_prompt_exported`；D 在该标志为真且 store 导出不越过 prompt 时跳过 restore，日志 `status=skipped reason=prompt_exported`） | 单测 | 新增 8 个用例通过；`test_scheduler.py` + `test_config.py` 失败集合与 HEAD 相同（65 个基线失败），`test_real_workers_*` 3 个在 HEAD 同样失败；ruff 0.14.0 check / format 干净。树 `headrb1_q2opt7`（哈希 `6d604c1e9a48c9ef440b3d9a4c874926`，A/B 一致） |
| 11-04 | **多轮正确性**（`runs3m/norestore_1104/mt_q6_restore`、`mt_q7_auto`，`diag_dprof/multiturn_logprob_hook.py`，均 `UKV_D_RESTORE=1`、驻留 0.4、W8 开） | 正确性 | 新树 24 个请求中 21 个跳过、3 个（chat 会话 5，生成段越过 256 对齐边界）restore 并导出生成段，旧树全部 restore。旧树第 2 轮命中来自 P GPU 前缀缓存（46.6% / store 0%），新树来自 Mooncake（store 42.9% / P 12.6%）。第 2 轮命中 vs `cache_salt` 冷对照 worst \|dlogprob\| 旧 0.54 / 新 0.48，跨树 0.43，均无两边 margin > 0.5 的分叉：跳过 restore 后经 store 命中读到的 KV 正确 |
| 11-04 | **W5、W8 设为默认**：`scripts3m/start_3m.sh`（A/B，备份 `.pre_w5w8`，md5 `c00de461…`） | — | `UKV_D_NO_MPS` 默认 1（D 不进 MPS；P 与 copy engine 子进程照旧）；新增 `UKV_D_ASYNC_TABLE_COMMIT`（默认 1，只对模式 3 的 D 追加 `UNIFIED_KV_ASYNC_TABLE_COMMIT=1`，加在 `UKV_D_ENV` 之前，`UKV_D_ENV` 可覆盖）。替身 python 干跑：D 默认无 MPS、开 W8；`UKV_D_NO_MPS=0` 恢复 MPS；两种方式都能关 W8；原生（`UKV_ENABLE=0`）不受影响；P 仍走 MPS。代码层核对：唯一的 MPS 检查 `require_mps_environment()` 只在 P 侧 `PeerFetchProducerHost` 的 `check_prefill_capabilities()` 里，D 侧没有 |
| 11-04 | W4 第 2/3 步的触发率（g4 正式窗口，第 1 级 rank 的 fetch 等待环） | 分析 | 约 47.8 万个（层 × 步）样本中零缺页 **0.00%**（15 层均为 0%），每层每步缺页 p10 126、中位 466、p90 1274：驻留 0.4 下"远端长度为 0 提前退出 / 零缺页直接完成 admission"一次都不会触发。用户要求实现，先报告数据、暂缓，等 W10 提高驻留后按零缺页比例决定 |
| 11-05 | **`c4f846814f` W5 / W8 / W9 改为代码默认**（用户要求不靠环境变量） | 单测 | `UnifiedKVConfig.async_table_commit`（consumer 默认开）；`drop_consumer_mps_environment()` 在 `MultiprocExecutor._init_executor` 派生 worker 前为 consumer 去掉 MPS 变量（`UNIFIED_KV_CONSUMER_MPS=1` 保留）；`store_export_at_handoff` 未设时 producer 在条件满足时默认开。`test_config.py` 新增 / 更新 10 个用例通过，失败集合与 HEAD 相同（30 个基线失败）；ruff 干净。树 `headrb1_q2opt8`（哈希 `1093d600…`）。`start_3m.sh`（A/B，备份 `.pre_codedefaults`，md5 `ef2e938b…`）去掉 `UKV_D_NO_MPS` / `UKV_D_ASYNC_TABLE_COMMIT` / `UKV_D_RESTORE` 及其检查 |
| 11-05 | **代码默认值 GPU 验证**（`runs3m/norestore_1104/mt_q8_defaults`，树 headrb1_q2opt8，不设 `UKV_D_ENV`，`UKV_STORE_EXPORT_AT_HANDOFF` 置空） | 正确性 | 三项都由代码默认生效：D 的 EngineCore 在 A、B 都打出 `workers start outside MPS`，两台 MPS server 各 8 个 client（= P 的 4 个 worker + 4 个 copy engine 子进程，没有 D）；D worker 打出 `Block-table commits overlap the pipeline wait`；P 未显式设置也做了 24 次 handoff 导出，D 21 个请求 `skipped`、3 个 chat 请求 restore 并导出到 23040（与 mt_q7_auto 相同）。第 2 轮命中 vs 冷对照 worst \|dlogprob\| 0.31、无高置信分叉。跨部署比较（vs q6 / q7）各有 1 处两边 margin > 0.5 的分叉，都在 chat 会话 1 第 8 个 token，但 q8 自己的命中与冷对照在该处一致（前 50 个 token 相同），q6 / q7 各自也一致：是部署间数值差异（D 是否在 MPS 下，疑为 MoE 路由在近似平局处翻转），不是前缀复用读错。收尾的 Traceback 都在 shutdown 时刻（native writeback close / cudaDeviceReset 桩 / EOFError），与以前相同 |
| 11-05 | **提交压缩**：`ukv-q2opt-1103` 从 11 个提交压成 4 个（`fd3720d521` / `941ddb76cd` / `862f5cef77` / `33aa8d8046`，对照见第 3 节开头），去掉诊断提交 `47159266a9`；原历史保留在 `ukv-q2opt-1103-pre-squash` | — | `git diff` 新旧 HEAD 只差 `47159266a9` 的改动（逐行一致）；重排无冲突；相关单测（warm READ batching、residency、handoff export、remote guard）74 个通过 |
