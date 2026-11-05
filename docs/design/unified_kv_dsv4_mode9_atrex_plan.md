# 用 AKA 优化 DeepSeek V4 copy mode 9 行拷贝引擎：计划

> 状态：未实施。对象是 P 端常驻拷贝内核里 DeepSeek V4 的 copy mode 9 行引擎；
> 工具是 Atrex Kernel Agent（AKA，`/root/mount_data/atrex-kernel-agent`）。
> 现状数字来自 `profile_analysis/ukv_dsv4_mode9_token_staging_results.md`。

## 0. 问题与思路

**原理层面。** 常驻拷贝内核每处理一个取页事件（一层、一步），就要把几百个缺页里被选中的词元行
从本地 KV 池经 NVLink 写到对端的暂存区。这件事有两个特点：

1. 处在**延迟主导区**。一个事件只有几百页，几十微秒就搬完；每次认领页面时的依赖访存链

   （请求表 → 块行 seqlock → 物理块）、流水线的启动和排空，都在总时间里占大头。
    链路本身远没有饱和。
2. 按行 gather 每字节的成本比整页高得多。整页是连续的大块拷贝，部分页则是不连续的

   576 B 值段加 8 B scale 段，访存粒度小、地址计算多。

AKA 擅长的是"契约固定、评测器所有"的单算子优化：编码代理在隔离的 worktree 里改内核，
监督器负责正确性、计时和晋升。它不能直接跑 P/D 系统。所以计划的核心是**把行引擎从常驻内核里
切成一个可以独立评测的算子**：驱动部分（常驻循环、快照、页面解析原语、完成发布）冻结，
只开放"一轮拷贝"这个函数给 AKA 优化，用录制下来的真实选择作输入，逐字节校验输出。
优化结果再通过已有的"候选引擎嵌入"通道接回生产内核。

这条路 2026-10-08 已经对 mode 6 走过一次：那次的契约和赢家后来成了 copy_mode 8
（`csrc/unified_kv_peer_fetch/ukv_copy_candidate.cuh`），背景资料留在
`atrex-kernel-agent/reference-projects/ukv-peer-fetch/README.md`。但那次的评测器
（`reference.py`、`input.py`）和 `gen_candidate_header.py` 都没有提交，需要重建；
而且它是按 V3.2 的整页契约（9344 B/页、无行掩码）写的，mode 9 要新的契约。

## 1. 优化对象与现状

**代码位置。** `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`：

- `ukv_masked::ukv_copy_round_split_rows<16, 36, 8, kDsv4ChunkRows=8>`：DSV4 的行引擎。
  - 每个 warp 用一次 `atomicAdd(next_page_index, width)` 认领最多 32 页。
  - 32 个 lane 并行解析，结果进寄存器，下一块的解析和当前块的拷贝重叠。
  - 被选中的行串成一条行流，每步 8 行（每行 4 个 lane，每 lane 9 个 16 B 向量）。
  - 三步在飞，描述符分组双缓冲；scale 段由持有该行描述符的 lane 单独搬一个 8 B 字。
- `ukv_peer_fetch_persistent_kernel<..., MaskedLayout=UKV_MASKED_DSV4>`：
  - 外层驱动：leader 等 `request_ready`，预取快照（头部、偏移、id，以及
  `kPrefetchBatch * blockDim` 条页记录），唤醒其他 CTA，完成后发布。
  - 线程数由 `UKV_MASKED_THREADS`（256）决定，V3.2 的 MLA 行引擎也共用这个宏。
- `UKV_PERSISTENT_CTAS = 4`（11-05 起默认 3）；开守恒池写回时再加一个专用的写回 CTA。

**现状（Pro L31，4 CTA，K=4，lru 录制，GPU 0 → 4，发布到完成）：**

| 场景 | 页数 | mode 6 | mode 9 按页 | mode 9 按 token |
|---|---|---|---|---|
| bs48 单事件 | 551 | 0.080 ms | 0.063 ms | 0.067 ms |
| 4 个事件合并 | 2205 | 0.232 | 0.143 | 0.148 |
| bs1 | 1 | 0.023 | 0.026 | 0.029 |
| bs8 | 21 | 0.030 | 0.032 | 0.035 |

- 每字节带宽只有 mode 6 的 0.31–0.42。
- bs ≤ 16 时，mode 9 比 mode 6 慢 1–6 µs，按 token 编址再多约 3 µs。
- bs48 下 mode 9 靠字节少赢了 16–39%，但这是"少搬"赢的，不是"搬得快"。

**目标：中等 batch（bs30–80）。**

1. 主目标：bs32、48、64、80 的单事件延迟比现在的 mode 9 再降 25% 以上。
2. 护栏：bs1、8、16 和 bs128 不比现在的 mode 9 慢超过 2%。
3. 约束：按页、按 token 两种编址都逐字节正确。

**这个区间的特点。** 4 个 CTA × 256 线程共 32 个 warp。bs48 一个事件实测 443 页（hot）
到 551 页（lru），按线性外推 bs80 约 900 页。认领宽度是 `min(32, ceil(页数 / warp 数))`，
所以 bs48 每次认领约 18 页，bs80 约 29 页，每个 warp 基本**只认领一次**。于是有两个效应：

- "解析下一块与拷贝当前块重叠"的设计在这里用不上：每个 warp 的第一次认领就是全部工作，
它背后约 3 µs 的解析链完全暴露在关键路径上。
- 认领是按**页数**均分的，而工作量是**行数**：整页 16 行，部分页往往只有几行。
认领到整页多的 warp 会拖成长尾，其他 warp 早早空等，整轮的延迟由最慢的 warp 决定。

小 batch 时，延迟主要卡在解析链上；大 batch 时，主要卡在每 SM 的吞吐上。
中等 batch 两种因素都在，负载均衡又是额外的一项，这也是它值得单独优化的原因。

## 2. 前置条件（第 0 阶段）

| 项               | 现状                                                                                                                                            | 要做的事                                                                                                         |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Claude（tclaude） | `tclaude` 不是单独的程序，是 `/root/mount_data/node_modules/.bin/claude` 加上 `CLAUDE_CONFIG_DIR=/root/mount_data/tclaude`（写在 `~/.bashrc`，非交互 shell 不继承） | 启动 AKA 前显式导出 `CLAUDE_CONFIG_DIR`，`claude auth status` 确认已认证                                                  |
| Codex           | `/root/mount_data/node_modules/.bin/tcodex` 是独立的套壳；AKA 只按名字调用 `codex`                                                                         | 建一个转接目录，例如 `/dockerdata/aka-bin/codex -> tcodex`，放在 `PATH` 最前；`codex login status` 确认已认证                     |
| `ncu`           | 2025.3.1，在 `/root/mount_data/nsight-compute/opt/nvidia/nsight-compute/2025.3.1/ncu`，已确认能运行；默认 `PATH` 上没有                                      | 启动 AKA 前把这个目录加进 `PATH`                                                                                       |
| 评测器路线           | 用 AKA 的"派生 legacy"路线：算子目录只放 `reference.py` 和 `input.py`，不放 `shapes.json`。10-08 那次的契约写在 `input.py` 开头，应该也是这条路线                                 | 不需要 Atrex-Bench checkout；见 §4                                                                                |
| 双卡沙箱            | AKA 的 SSH 沙箱只暴露一张卡；本算子必须有 P2P 对端                                                                                                              | 用本地网关（`tools/local_gateway.py`）。它按自身进程的环境执行任务，所以每个网关用 `CUDA_VISIBLE_DEVICES` 固定一对卡；先用冒烟脚本确认沙箱里能看到两张卡且 P2P 可用 |
| GPU 排期          | P/D 基准要占满 8 卡                                                                                                                                 | 两个优化任务分别用 GPU 0/1 和 GPU 2/3；优化期间不跑 P/D 基准                                                                    |

## 3. 第 1 阶段：录制真实选择

评测输入必须来自真实解码，否则缺页分布（每请求的缺页数、行掩码的密度、整页与部分页的比例、
物理块的离散程度）会失真，优化会过拟合到合成分布上。

1. 用 `pd_perf_sweep/run_pd_perf.sh`（`PERF_MODEL=dsv4`，`PERF_UKV=1`）跑 Pro L31，

   加上 `UNIFIED_KV_MISS_RECORD_DIR`。
   - 换页策略录两份：`UNIFIED_KV_EVICTION_POLICY=hot`（K=4）和 `lru`。
   - 主力录制：约 1.2 万词元的提示词，bs 取 32、48、64、80，覆盖整个目标区间。
   `run_pd_perf.sh` 默认的 batch 列表不含 80，用 `PERF_BATCH_SIZES` 加上。
   - 补充录制：约 8 万词元的提示词，只到 bs64。按已有数据，8 万词元下每个请求占 D 端
   KV 池 1.467%（按页编址），bs80 需要约 117%，放不下；按 token 编址约 91%，也很紧。
   - 护栏录制：1.2 万词元，bs 1、8、16、128。
   - 每份用 `UNIFIED_KV_MISS_RECORD_MIN_BS` 指定窗口的起始 batch，
   `UNIFIED_KV_MISS_RECORD_WINDOWS` 设大于 1，保证每个 batch size 都有独立窗口。
   - 守恒池现在默认打开，录制时保持默认，和生产配置一致。
2. 用 `pd_dsv4_run/bench_peer_fetch_rows.py` 已有的建计划路径，把录制的

   top-k 和 remote 标志转成每轮的 `FetchRequest` 内容：
    `request_page_offsets`、`logical_page_ids`、`row_masks`（K=4 与 K=0/−1 三种加宽），
    以及按 token 编址时的 `staging_rows`。转好的结果存成 `.npz`。
3. 切分：每个 (batch size, 提示词长度, 策略) 取若干步、若干层作为评测集，

   另留一个窗口作为**保留集**。AKA 看不到保留集，只在第 4 阶段回接前用它防过拟合。

## 4. 第 2 阶段：构建 AKA 算子

算子目录暂定 `/dockerdata/aka-ops/ukv_peer_copy_rows_dsv4/`，只放 `reference.py` 和 `input.py`。
AKA 对这种目录走"派生 legacy"路线：既不需要 Atrex-Bench checkout，也不走 SOL-ExecBench。

- `reference.py`：V0（当前行引擎）和逐字节校验用的 Python 参考。
- `input.py`：开头写明候选契约；后面是完整的评测逻辑——构建冻结驱动、加载录制、
正确性检查、计时和打分。
- 录制数据（`.npz`）不在 AKA 复制进工作区的文件白名单里，放在
`/dockerdata/aka-ops/data/`，由 `input.py` 按绝对路径读取。本地网关以同一账号运行，可以访问。
- 这条路线下，V0 阶段由 AKA 的 setup 会话写出工作区的 `test_kernel.py`，之后冻结不再改。
为了让评测方法掌握在我们手里，完整逻辑都放在 `input.py`，并用 `--notes` 要求
`test_kernel.py` 只是调用它的薄封装。V0 提交后要人工确认一次。

### 4.1 候选契约

候选 `kernel.py` 只提供下面三样，形式沿用 10-08 的契约：

```text
DEVICE_SOURCE = r"""
__device__ void ukv_copy_init(const UkvCopyArgs& args, uint32_t* phase);
__device__ void ukv_copy_round_rows(const UkvCopyArgs& args,
                                    const FetchRequest* __restrict__ snapshot,
                                    uint32_t request_count, uint32_t total_pages,
                                    uint64_t layer_offset, bool token_rows,
                                    uint32_t* phase);
"""
CONFIG = {"threads": ..., "dynamic_smem_bytes": ...}
```

- 预算与生产一致：4 个 CTA；每 CTA 最多 320 线程（sm_90 下 320 线程的寄存器上限是 168，
256 线程是 255）；共享内存上限同 10-08（静态加动态 231,552 B）。
- （11-02 补充）拷贝 CTA 数以编译期常量 `UKV_FETCH_CTAS` 提供给候选。生产开守恒池时 grid 里
还有一个写回 CTA，它不进拷贝轮，所以候选不得用 `gridDim.x` 推导 CTA 数。
- 候选可以调用评测器提供的解析原语：`ukv_lookup_request_slot`、`ukv_load_request_slot`、
`ukv_resolve_row`、`ukv_resolve_page_block`、`ukv_raise_fault`。不能直接碰请求表或块行。
- 不允许改 `FetchRequest` 布局，也不允许新增 D 端输入：请求块布局是 P/D 双方的 ABI
（当前 `UKV_PEER_FETCH_ABI_VERSION` 5），一旦改动就要同时改 D 端发布内核，超出本次范围。

### 4.2 冻结的驱动

- 从生产 `.cu` 里**用脚本抽取**常驻循环、mode 9 的快照预取、解析原语和完成发布，
不要手抄，避免驱动和生产代码漂移。这个脚本同时负责第 4 阶段（§6）的反向生成（候选 → 头文件），
取代丢失的 `gen_candidate_header.py`。
- 生产者在 `cuda:0`，暂存区在 `cuda:1`，用 P2P 映射写对端，与生产路径一致。
- 打包 KV 池按 Pro L31 的真实几何分配：帧跨度、每层偏移、物理块号取自录制。
这样缓存和 TLB 的行为接近真实。
- V0 = 当前 `ukv_copy_round_split_rows<16, 36, 8, 8>` 原样搬入，`CONFIG["threads"] = 256`。

### 4.3 正确性

1. 每轮之前把暂存区填成哨兵值。
2. 每个被选中的行，其值段和 scale 段都要与源页逐字节一致。
3. 没被选中的位置必须仍是哨兵，防止越界或多写。
4. 两种编址都要测：
   - 按页编址：每个缺页从自己槽位的起点开始放。
   - 按 token 编址：同一页的行可能跨两个槽位。整页（`rows == kFull`）必须落在 16 的整数倍上。
5. 同一次 launch 的多轮之间，评测器改动块行（在 seqlock 下）和请求的 `row_offset`，

   模拟写回和安装。缓存这些值的候选会失败，这条沿用 10-08 的做法。
6. 注入几类坏输入（越界逻辑页、`ROW_OWNED_BY_DECODE`、未知请求 id），

   候选报出的故障码必须与 V0 相同。
7. 所有存储必须在 `ukv_copy_round_rows` 返回前发出，由驱动的 CTA 屏障加线程 0 的

   系统级 fence 发布完成。
8. （11-02 补充）有、无守恒写回 CTA 两种 grid 都要逐字节正确；计时带写回 CTA，

   其描述符与生产一样放在 decode 卡上。

### 4.4 计时与得分

- 计时：在常驻内核里，用 globaltimer 记录从发布到完成的每轮延迟。
每次 launch 跑多轮，去掉首轮。
- 每个 shape 的指标：V0 延迟 / 候选延迟。
- 总分只取目标区间（bs32、48、64、80）各 shape 的几何平均。
hot 与 lru、两种编址、两种提示词长度都在这个集合里。
- 护栏 shape（bs1、8、16、128）不计入总分，但每个都不得比 V0 慢超过 2%，
否则候选判为不通过。这条规则由 `input.py` 里的评测逻辑直接执行，契约说明里写明，
并列出 mode 6 的延迟作参考。

## 5. 第 3 阶段：跑 AKA

先更新 `reference-projects/ukv-peer-fetch/README.md`：补上 mode 9 的契约、§1 的现状表，
以及 10-08 已经测出的结论，免得代理重复探索。这些结论是：

- 寄存器路径（LDG.128 → 对端 STG.128）每 SM 41–46 GB/s，比 TMA 批量路径的 36–37 GB/s 快。
- 拷贝受每 SM 吞吐限制，不受深度限制。
- 冻结快照的耗时随线程数下降。

### 5.1 两个代理并行

Claude 和 Codex 各跑一个独立的优化任务，用同一个算子目录，互不共享 worktree：

| | 任务 A | 任务 B |
|---|---|---|
| 主编码代理 | Claude（tclaude 配置） | Codex（tcodex） |
| 评审 | fast / full episode 打开 Codex 评审 | 不开评审（AKA 的评审只支持 Codex 和 Qoder） |
| GPU | 0（生产者）、1（对端） | 2（生产者）、3（对端） |
| 本地网关 | 端口 8000，`CUDA_VISIBLE_DEVICES=0,1` | 端口 8001，`CUDA_VISIBLE_DEVICES=2,3` |
| 工作区 | `/dockerdata/aka-opt/claude` | `/dockerdata/aka-opt/codex` |

```bash
# 两个任务共用的环境
export PATH=/dockerdata/aka-bin:/root/mount_data/node_modules/.bin:$PATH  # codex -> tcodex
export PATH=/root/mount_data/nsight-compute/opt/nvidia/nsight-compute/2025.3.1:$PATH
export CLAUDE_CONFIG_DIR=/root/mount_data/tclaude
cd /root/mount_data/atrex-kernel-agent

# 本地网关，各自固定一对卡
CUDA_VISIBLE_DEVICES=0,1 python tools/local_gateway.py serve --port 8000 \
    --state-dir /dockerdata/aka-opt/gw0 &
CUDA_VISIBLE_DEVICES=2,3 python tools/local_gateway.py serve --port 8001 \
    --state-dir /dockerdata/aka-opt/gw1 &

OP=/dockerdata/aka-ops/ukv_peer_copy_rows_dsv4
COMMON=(--op-dir "$OP" --platform H20 --sandbox-hardware local
        --framework Cuda --optimization-mode production --max-iters 60)

python orchestrator/optimize.py "${COMMON[@]}" --agent-cli claude \
    --sandbox-url http://127.0.0.1:8000 --workspace /dockerdata/aka-opt/claude \
    --fast-episode-ask-codex --full-episode-ask-codex &
python orchestrator/optimize.py "${COMMON[@]}" --agent-cli codex \
    --sandbox-url http://127.0.0.1:8001 --workspace /dockerdata/aka-opt/codex &
```

- 两对卡走的是不同的 NVLink 端口，但都经过同一组 NVSwitch，测量时可能有轻微干扰。
所以两个任务只各自和自己的 V0 比。
- 选最终候选时，把两边的赢家放到**同一对卡**上交替测（ABBA），
再按生产的拓扑（GPU 0 → GPU 4）复测一次。
- 中途如果一边明显领先，可以把它的赢家当作另一边的新起点，再跑一轮。

### 5.2 优先尝试的方向（针对 bs30–80，均来自已有测量）

1. **按行数而不是页数分配工作。** 现在按页数均分认领，整页多的 warp 会拖成长尾。

   改法有几种：
   - 用 plan 里每页的行数做前缀和，按行数切块。
   - 两阶段认领：先认领整页，再认领部分页。
   - 让先做完的 warp 从别的 warp 的剩余行里偷工作。
2. **认领与解析。** 每次认领背后是约 3 µs 的依赖访存链。在这个区间里每个 warp 基本只认领

   一次，这段延迟全部暴露。
   - 在 CTA 层面一次并行解析整个 plan（缓存进共享内存），再分发行流。
   - 或者让第一次认领的解析与快照预取重叠。
3. **整页与部分页分流。** 整页（K 个加宽页）走连续的宽向量拷贝，部分页走行流，

   避免一个 warp 里两种模式互相拖慢。
4. **合并相邻部分页。** 同一请求里相邻的部分页可以合并成一个更长的行流，

   减少行描述符和 shuffle。
5. **行流水线。** 现在每步 8 行、三步在飞。可以试更深的流水线，

   把 scale 段与值段合批（现在每行单独一个 8 B 存储），在 256 和 320 线程之间权衡寄存器。
6. **按 token 编址的额外 3 µs。** 找出这 3 µs 在 P 端的来源：跨槽位的目的地址计算，

   以及 `staging_rows` 的预取。

## 6. 第 4 阶段：回接生产与验证

1. **生成头文件。** 用 §4.2 的脚本把赢家生成为 `ukv_copy_candidate_rows.cuh`，放进

   `namespace ukv_masked_candidate`。在 `ukv_peer_fetch_persistent_kernel` 的 DSV4 分支里，
    用一个新的运行时开关在现引擎和候选之间切换，便于 A/B。
   - 候选的线程数如果不是 256，DSV4 实例要有自己的线程数宏，不能改共用的
   `UKV_MASKED_THREADS`，否则会改变 V3.2 行引擎的寄存器分配。
   - （11-02 补充）头文件只在候选源码范围内把 `UKV_MASKED_THREADS` 改成候选的线程数，并带上
   拷贝 CTA 数（`contract.py header --ctas`）；P 端的 `UNIFIED_KV_PERSISTENT_CTAS` 必须与之相同，
   否则启动时报错。（11-05 补充：选了候选而没设这个变量时，P 端直接用头文件的 CTA 数。）
2. **重编扩展。** 按环境文档第 7 步重编 `unified_kv_peer_fetch` 和 `unified_kv_lru`，

   复制到站点包并核对 md5。P、D 两端一起重启。
3. **正确性回归。**
   - `tests/kernels/test_unified_kv_peer_fetch.py`（不能在 MPS 下跑）。
   - `bench_peer_fetch_rows.py --verify`，在评测集和保留集的录制上
   对 mode6、mode9-page、mode9-token 三种配置逐字节核对（11-02 补充：加 `--conserve`，
   带上守恒写回 CTA）。
4. **微基准。** 用 `bench_peer_fetch_rows.py` 重测 §1 的表格，保留集单独列出。
5. **端到端。** 用 `run_pd_perf.sh` 在 Pro L31 上跑现引擎与候选的 A/B：
   - 配置与 2026-10-31 那轮相同：hot K=4，mode 9，按页编址，守恒池按新默认打开。
   - batch 列表用 `PERF_BATCH_SIZES="16 32 48 64 80"`：目标区间加一个护栏点。
   - 再加一组按 token 编址。
   - 每组交替跑两轮，看 ITL 和 decode 吞吐。
   - 确认 `decode.log` 里 4 个 rank 都是 `peer fetch READY`，且 `caps` 不变。

## 7. 验收标准

| 项 | 标准 |
|---|---|
| 正确性 | 评测集和保留集上，三种配置逐字节一致；kernel 测试全部通过 |
| 目标区间延迟 | bs32、48、64、80 单事件延迟的几何平均比当前 mode 9 低 25% 以上（按页、按 token 都算），保留集上同样成立 |
| 护栏 | bs1、8、16、128 每个都不比当前 mode 9 慢超过 2% |
| 端到端 | Pro L31 的 ITL 在 bs32–80 上低于现引擎，bs16 不变差，交替两轮的结论一致 |
| ABI | `FetchRequest` 和 `UKV_PEER_FETCH_ABI_VERSION` 不变；V3.2 行引擎的寄存器和延迟不变 |

## 8. 风险与待决问题

**风险。**

1. **评测与生产的保真度差距。**
   - 生产中 P 端拷贝内核跑在 MPS 下，和预填充计算抢 SM；
    同时 NVLink 上还有 handoff 大块流量（见 `pd_dsv4_run/REPORT_peer_fetch_link_contention.md`）。
   - 评测器是独立运行的，单独测出来的收益到端到端可能缩水。
   - 第 4 阶段的端到端 A/B 是最终裁判。必要时在评测器里加一个可选的背景流量进程，
   复用 `bench_bulk_background_sender.py`。
2. **过拟合录制。** 已经用保留集和两种提示词长度来缓解。
3. **AKA 沙箱的双卡支持。** 第 0 阶段先做冒烟验证；不行的话 §4 的评测器整体不可用，

   要先解决这一步。
4. **单次评测超时。** AKA 单次沙箱命令最长 600 秒，shape 数和每 shape 的轮数要按这个预算来定。
5. **两个任务互相干扰。** 两对卡共用 NVSwitch，两边的本地网关也会同时编译、同时测量。

   §5.1 已规定各自只和自己的 V0 比、最终在同一对卡上 ABBA，但如果两边的 V0 测量
    波动明显大于单任务时，就改成串行跑。

**已定。**

- 评测器走派生 legacy 路线（`reference.py` + `input.py`），不需要 Atrex-Bench checkout。
- 优化重点是中等 batch（bs30–80），小 batch 和 bs128 作为护栏。
- Claude（tclaude 配置）和 Codex（tcodex）并行各跑一个任务，见 §5.1。

**待决问题。**

1. 按 token 编址是和按页编址同等重要的目标，还是只作护栏（不退化即可）。

   它要求开守恒池，而守恒池现在已是默认。
2. 8 万词元录制只能到 bs64。是否需要在 bs80 上也覆盖长提示词，比如改用 4 万词元。
