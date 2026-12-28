# 计划：独立 prefill 节点 P2 算完后，由 P1 导入 KV 并交接给 D（2026-11-06）

状态：计划，未开工。本文自包含，供新会话直接执行。

- 代码：worktree `/dockerdata/wt-p2import`，分支 `p2-import`，基于 `unified_kv_deepseekV4_flash`（`8d6ee6ee9c`）
  加上工作区里未提交的 one-token final chunk 修复（`scheduler.py` md5 `8a8979be…`，与丙对生产树 `headrb1_dec1` 相同）。
- 背景：`pd_dsv4_run/leash_sim/DESIGN_LEASH.html`（2P1D = 1 个 unified 节点 + 1 个独立 P）。本计划只做“P2 的请求怎么到 D”这一条数据通路，
  **不做** LEASH 的账本与路由。账本、提前回收、指标的草稿在另一个 worktree `/dockerdata/wt-leash`（分支 `leash`，未提交），以后再合并。

## 0. 目标与约束

**目标**：P2 是一台单独的机器，不外借显存。一个请求在 P2 上 prefill 完之后，P1 把这个请求的全部 KV 跨机拉到自己的池子，
然后走 P1 现有的交接流程交给 D，D 侧不改。

**约束**：

1. P1 不对这个请求的前缀做计算。全量导入后，P1 只跑一个单 token 的步来结束请求，这和 D 现在每个请求都在走的路径相同。
2. 导入和 P1 自己的 prefill 并行：拉取由 RDMA 引擎异步完成，控制面只在步边界下发任务、收集完成。不新增前向计算，也不新增工作区。
3. D、peer fetch、守恒写回、restore、store 导出这些下游流程一律不改；导入请求进入 P1 后，与 P1 自己算的请求走同一条交接路径。
4. P2 用单机 PP2×TP4（第 0 段在 GPU 0–3，第 1 段在 GPU 4–7），层切分、分组、块大小与 P1 完全一致。不用 TP8：TP8 的层切分和分组与 P1 不同，块无法一一对应。

**机器**：正确性与性能验证在用户指定的三个太极任务上进行，每个任务一组机器、各跑一套 2P1D（§8）。
每套 2P1D 用三台机器：头节点 A 和 B 放 P1 + D（PP2×TP4，第 k 段在第 k 台，P 用 GPU 0–3，D 用 GPU 4–7），第三台 C 放 P2。

## 1. 原理

**数据搬运与计算重叠**：搬运交给 RDMA 引擎异步完成，计算照常进行；控制面只在步边界做两件事，下发新的搬运任务、收集已完成的任务。
代价有三项：搬运占一部分显存带宽；完成检测按步对齐，大约晚一步；被搬运的数据从搬运开始就占着目标显存。
在 LEASH 的语境里，第三项应记在借出预算上而不是本地预留上。本计划只把这个记账点留出来（§3.6），不实现。

**带状态的迁移**：冷页借给 D 之后，借出方要为请求维护页表、属主绑定、写回目标和释放协议。这些状态都是在“交接方”上
随交接自然建立的。所以最省事的迁移方式是让 P1 成为这个请求唯一的交接方：先把数据全部搬进 P1，再由 P1 发起交接。
这样所有状态都在 P1 上按原流程建立，不需要跨引擎迁移状态，D 也只面对一个 producer。
代价是 warm 页和全量组会先进 P1，在 D 读走之前多占几秒，属于有界的短暂占用。

**最后一个 token 的重算**：全量加载后，引擎会把已算 token 数回退 1，重算最后一个 prompt token 以便采样。
这一行在稀疏 indexer 眼里是 decode 行，不会产出最后一个 token 的 top-k，所以 P1 的 warm 页选择必须改用 P2 算出的结果。
warm 页用的是逻辑页号（按 prompt 长度和页大小划分），与物理块号无关；只要 prompt 相同，P2 的列表在 P1 上同样有效。

## 2. 映射到本仓库：一个导入请求的生命周期

```
代理 ──(1) prefill, do_remote_decode, max_tokens=1──▶ P2
P2  算完；request_finished 生成交接参数（remote_* = P2，含 warm 列表），按租约持有块
代理 ◀── P2 的 kv_transfer_params
代理 ──(2) 同一请求 + 导入参数──▶ P1
P1  等待队列：NIXL 报告整段 prompt 可异步加载 → 分配块 → WAITING_FOR_REMOTE_KVS
P1  worker：按段、按 TP rank 从 P2 READ 全部块（与 P1 自己的 prefill 步并行）；读完通知 P2 → P2 释放（块留在前缀缓存）
P1  步边界收到 finished_recving → num_computed = N-1 → 下一步跑单 token → 请求结束
P1  request_finished：用 P2 的 warm 列表生成交接、装 peer-fetch 页表、delay-free；同一步的其它交接一起返回
代理 ◀── P1 的 kv_transfer_params（remote_* = P1）
代理 ──(3) decode──▶ D   （之后与现有流程完全相同）
```

各步对应的现有代码（行号以 `wt-p2import` 为准）：

| 环节 | 现有实现 | 本计划 |
| --- | --- | --- |
| P2 生成交接、持有块 | `pull_scheduler.request_finished`（267）→ `base_scheduler._build_unified_kv_producer_handoff`（745）；租约 `kv_lease_duration` 默认 30 s（`base_scheduler.py:129`），拉取方心跳续约 | 只改配置 |
| P2 关闭 peer fetch 后装页表 | `record_peer_fetch_page_table`（`base_scheduler.py:550`）在 peer fetch 关闭时只告警返回 | 不改 |
| P1 判定异步加载 | `pull_scheduler._match_external_tokens`（101）：带 `do_remote_prefill` 时返回“整段 prompt 异步加载”；`MultiConnector.get_num_new_matched_tokens` 让第一个报告命中的子 connector 接手，NIXL 排在 Mooncake 前 | 不改 |
| P1 不被当成 D | 等待队列只在参数里有 `unified_kv_handoff` 时调用 `apply_unified_kv_handoff`（`scheduler.py:888`） | 代理去掉这个键 |
| 交接必需检查 | `_requires_unified_kv_handoff`（`scheduler.py:539`）只看 `do_remote_decode`，导入请求会被当成缺交接而终止 | **改**（§3.1） |
| P1 拉取 | `update_state_after_alloc`（179）入接收队列并清掉 `do_remote_prefill`；没有交接参数时走整帧读（`pull_worker._read_blocks_for_req`，918）；packed 注册包含 C4A 各层 | 不改，需实测（§6 R1） |
| 拉完通知 P2 | producer 上 `split_attention_enabled` 为假（`config.py:930`），所以 `notify_completion=True`（`pull_worker.py:1023`），`_filter_finished_recving`（1497）直接放行，不等属主绑定 | 不改 |
| 全量加载后重算最后一个 token | `_update_waiting_for_remote_kv`（`scheduler.py:3760`）把 `num_computed_tokens` 置为 N−1 | 不改 |
| 单 token 步触发早装与 C4A 重整 | `_runs_final_producer_chunk`（3512）对 `do_remote_decode` 且 `max_tokens==1` 的请求返回真，进而触发 `_queue_unified_kv_early_installs`（3522）和 `_queue_unified_kv_c4a_permutations`（3546） | **改**（§3.2） |
| warm 页选择 | `_finalize_producer_warm_pages`（`base_scheduler.py:88`）从 worker 回报的候选中选；没有候选就抛异常 | **改**（§3.3） |
| 交接后的生命周期 | peer-fetch 页表、守恒、WARM_DONE、终止通知、restore、store 导出，都以 P1 的 `engine_id` 为属主 | 不改 |

## 3. 改动清单

### 3.1 导入标记与交接必需检查（`vllm/v1/core/sched/scheduler.py`）

- 导入请求的 `kv_transfer_params` 带一个持久标记 `ukv_import: true`。`do_remote_prefill` 不能当标记用：
  拉取被调度后它会被清掉，加载完的请求回到等待队列时会被误判为缺交接。
- `_requires_unified_kv_handoff`：带 `ukv_import` 的请求不要求 `unified_kv_handoff`。

### 3.2 单 token 结束步不做早装和 C4A 重整（同文件）

- `_runs_final_producer_chunk`：带 `ukv_import` 的请求返回假。这样 `_queue_unified_kv_early_installs` 和
  `_queue_unified_kv_c4a_permutations` 都不会对它排队，交接时页表走普通的晚装路径
  （`record_handoff_peer_fetch_page_table` 在没有早装记录时就是这么做的）。
- 检查 `_settle_unified_kv_c4a_permutation`（3593）：请求没有重整计划时直接放行。

### 3.3 用 P2 的 warm 列表生成交接（`nixl/base_scheduler.py`）

- 导入参数带 `ukv_import_warm_pages: {layer_name: [logical page ids]}`（来自 P2 交接的 `warm_pages_by_layer`），
  `ukv_import_page_counts`（P2 的 `logical_page_count_by_layer`）用于校验。
- `_build_unified_kv_producer_handoff`：带导入列表时，丢弃本地候选，把列表作为 `partial_warm_pages`
  传给 `build_unified_kv_request_handoff`（`handoff.py:82`，已支持这个参数）。
- 失败关闭：层集合、每层页数与 P1 本地 geometry（`logical_page_count_by_layer(num_prompt_tokens)`）不一致时，
  让这个请求以错误结束，不交接。

### 3.4 P2 的启动配置（新脚本，不改代码）

```text
UNIFIED_KV=1 UNIFIED_KV_ROLE=producer UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16
UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0 UNIFIED_KV_RESIDENT_PAGE_RATIO=0.4
UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 UNIFIED_KV_PRODUCER_APC=1
UNIFIED_KV_PRODUCER_C4A_PERMUTE=0 UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=0
# 不设 STORE_EXPORT / STORE_EXPORT_AT_HANDOFF / APC_RESTORE / CHECKPOINT_STEP_WRITE（关闭守恒池时校验器会拒绝）
--pipeline-parallel-size 2 --tensor-parallel-size 4 --enable-expert-parallel --distributed-executor-backend mp
--enable-prefix-caching --enforce-eager --no-async-scheduling（与 P1 一致）
--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_connector_extra_config":{"kv_lease_duration":600}}'
VLLM_NIXL_SIDE_CHANNEL_HOST=28.12.128.166 VLLM_NIXL_SIDE_CHANNEL_PORT=5558 PYTHONHASHSEED=0
```

其余模型参数（max-model-len、max-num-batched-tokens 8192、FP8 O 投影、DeepGEMM、retention interval 等）与 P1 完全相同，
保证层切分指纹、分组、块大小一致。第一版 P2 不挂 Mooncake：P1 交接时会把 prompt 导出到 store，覆盖了导入请求。
P2 自己的前缀缓存靠本地 APC。以后要让 P2 从 store 加载 P1 导出的前缀，再加只读的 store connector，key 是兼容的。

### 3.5 代理（新脚本 `pd_dsv4_run/p2import/p2i_proxy.py`）

在 `scripts3m/ukv_proxy.py` 的基础上加第三条腿：

1. P2：原请求 + `{"do_remote_decode": true, ...}`，`max_tokens=1`，非流式。
2. P1：原请求 + `{"do_remote_prefill": true, "do_remote_decode": true, "ukv_import": true, remote_engine_id / remote_host /
   remote_port / remote_block_ids / remote_request_id / remote_num_tokens / tp_size / pp_size / pp_layer_split / request_generation
   取自 P2 的返回, "ukv_import_warm_pages": ..., "ukv_import_page_counts": ...}`，**不带** `unified_kv_handoff`，`max_tokens=1`。
3. D：P1 返回的 `kv_transfer_params`，流式。

路由先只做静态规则，用于验证：`--import {none,all,followup}`（`followup` = 同一会话的第二轮起走 P2），外加 `X-PD-Route` 头固定路由。
请求日志记录每条腿的起止时间、P2/P1 的 `prompt_tokens`、是否导入。三条腿发送的请求体必须一致，包括 thinking-high 注入，
否则两边的 token 不同，warm 列表就对不上。

### 3.6 留给 LEASH 的接口（本计划不做）

导入请求在 P1 准入时应记入借出预算 L，而不是本地预留 R。`wt-leash` 的账本以后合并时，在等待队列分支里按 `ukv_import`
分流即可，本计划不实现。

### 3.7 可观测性

- P1：导入请求在加载完成、交接时各打一行 `UKV import` 日志（请求号、块数、加载耗时、warm 页数），
  以及一个计数器（导入请求数 / 导入失败数）。
- P2：交接打一行（请求号、持有块数），释放时打一行（收到哪个 P1 的通知、持有时长）。

## 4. 步骤

| 阶段 | 内容 | 通过条件 |
| --- | --- | --- |
| **S1 代码** | §3.1–3.3、§3.7；单测：`_requires_unified_kv_handoff` 对导入豁免；`_runs_final_producer_chunk` 对导入为假；warm 列表注入、校验不一致时失败关闭 | 新单测通过；`tests/v1/core/test_scheduler.py`、`tests/v1/unified_kv/` 中与交接、warm 页、早装、重整相关的现有测试与基线一致（用主工作区编译好的 `.so` 软链进 worktree 跑） |
| **S2 接入与部署** | 按 §8 接入三个太极任务、分发环境；以 `headrb1_dec1` 为底复制出 `trees/p2imp`，覆盖改动的 `.py`，各组每台一份（扩展 `_ext` 软链同 `headrb1_dec1`）；记录 `.py` 汇总哈希 | 所有机器树、venv、`.so`、权重与参照机一致 |
| **S3 脚本** | `pd_dsv4_run/p2import/`：`start_p2.sh`（P2 单机）、`run_case_p2i.py`（由 `run_case_3m.py` 改：在各组头节点 A 上运行，B、C 经 SSH 启停）、`p2i_proxy.py`、`smoke_p2i.py`；P1、D 的启动沿用 `scripts3m/start_3m.sh`，配置与 q17 相同（`common.env` + q17 的 L5/K6/SM 扣减设置） | 三方都能起来、健康检查通过；P1↔D 的 peer fetch READY |
| **S4 功能（TCP）** | P1、P2 的 UCX 都只用 `bond1`（与现在 P1↔D 相同，避开 §6 R2），先保证正确：单请求 9K、64K、128K 各走一次导入；同一请求再直接走 P1 做参照 | 导入请求的 D 输出与直接走 P1 的参照一致（沿用 L1 的 `same_as_ref` 判据，温度 0）；P1 日志有 `UKV import`、无 Traceback / `UKV_FAULT` / `could not be verified`；P2 在 P1 读完后释放（KV 占用回到基线） |
| **S5 RDMA** | P1、P2 改用 `bond1` 加八条 `mlx5_bond_N:1`（`UCX_IB_GID_INDEX=3`、`UCX_IB_ROCE_REACHABILITY_MODE=all`）；D 是否跟着改按 §6 R2 的实测决定 | 导入耗时显著短于 TCP；P1↔D 的 warm 读耗时与 S4 相同（±10%）；`same_as_ref` 仍一致 |
| **S6 并发与健壮性** | 16 并发混合（一半导入、一半直接）180 s；全部导入 180 s；导入中途中止请求；P1 排队时间超过 30 s 的情况（验证心跳续约或 600 s 租约） | 0 错误；P2 无泄漏（结束后 KV 占用回到基线、`_reqs_need_send` 清空）；P1 的终止通知全部到达、块全部释放；无租约到期告警 |
| **S7 时延与带宽刻画** | 逐请求拆分：P2 prefill、P1 排队、拉取、单 token 步、D 首 token；与直接走 P1 对比；每请求读取字节与带宽 | 产出一张拆分表，写回本文 §7 |
| **S8（可选）AgentX 浸泡** | p64、1800 s，`--import followup`，只作功能浸泡与时延观测，**不是** LEASH 评估 | 0 致命、0 交接失败；与 q17 并列给出吞吐和 TTFT 作参照 |

工作量粗估：S1 约 1–2 天；S2–S5 约 2–3 天（主要不确定性在 R1、R2）；S6–S7 约 1–2 天。

## 5. 不在本计划内

- LEASH 账本、按 ρ 路由、D 接纳查借出预算（`wt-leash`）。
- 导入请求的 C4A 重整：不重整时，warm 页释放不能腾出整块，导入请求在 P1 上会多占块直到终止
  （按模拟器参数，冷页约每 10 万 token 1.8% 对 1.17%）。后续可以在导入完成时按 P2 的 warm 列表生成重整计划，
  或在 P2 上做重整后再拉。
- 只寄存冷页、warm 页从 P2 直接给 D（需要 D 支持一个请求两个 producer）。

## 6. 风险与对策

- **R1 整帧读在 bundle 布局下的正确性和效率**：C4A 的 15 层共用一个块号、在块内不同偏移。整帧读按块号复制整帧，
  正确性应当没问题，但可能有两种浪费：同一个 bundle 块被 15 个组各读一次；或者帧比单组页大，按帧读会多读。
  S4 用 `same_as_ref` 判正确，S7 对比实际读取字节和理论字节。如果浪费明显，就去重 bundle 块，或改用已经注册好的按层 packed 描述符。
- **R2 UCX 网卡配置冲突**：现在 pp 布局的 P1、D 进程只用 `bond1`；从 P2 跨机拉取需要 RDMA 网卡，而 `UCX_NET_DEVICES` 是进程级设置，
  会同时影响 P1↔D。S4 先全程用 `bond1` 验证正确性；S5 再加 RDMA 网卡，并用 `ucx_info` 和 warm 读耗时确认 P1↔D 的传输方式和速度没有变化。
  如果有变化，备选方案是：只给 P1 加 RDMA 网卡、D 保持不变；或者 P1 用两个 NIXL agent。
- **R3 P2 持有时长**：P1 排队期间 P2 一直持有块。拉取方的心跳会续约，S6 要实测确认；
  另外把 P2 的租约设为 600 s 兜底，并监控 P2 的 KV 占用。
- **R4 producer 上的单 token decode 行**：D 每个请求都这样跑，P 上很少出现。final-chunk 修复的说明里提到它能执行、只是不产出 top-k。
  S4 覆盖 prompt 长度对 256 取余为 1 的边界情况。
- **R5 两边的 token 必须一致**：warm 列表和块数都依赖 prompt 的 token。代理对三条腿发同一个请求体，P1 在交接前按 §3.3 校验页数。
- **R6 P1 已有部分前缀缓存**：这时 NIXL 只读剩下的块，这条路径在 packed 布局下没测过。S6 加一个“同一会话连续两轮都导入”的用例覆盖它。
- **R7 P2 的 store 前缀**：第一版 P2 不挂 store，跨会话复用只靠 P2 本地 APC。是否加只读 store，看 S8 的命中率再定。

## 7. 执行记录

### 7.1 S1 代码（2026-11-06 06:40–07:20，未提交）

- 新模块 `vllm/v1/unified_kv/import_handoff.py`：`ukv_import` / `ukv_import_handoff` 两个键，`imported_warm_pages()` 按本机 geometry
  逐层校验 P2 的交接（层集合、逻辑页数、存储页大小、页号范围），不一致抛 `ValueError`。
- `scheduler.py`：
  - `_requires_unified_kv_handoff` 对导入请求豁免；
  - 等待队列对首次准入的导入请求先校验，失败时只让这个请求以错误结束（`_reject_invalid_unified_kv_import`），
    不会走到交接时抛异常把引擎打挂；
  - 导入请求不查 P1 本地前缀缓存，一律全量拉取（D 从不开前缀缓存，“部分本地命中 + 拉尾部”这条路径在打包布局下没跑过）；
  - `_runs_final_producer_chunk` 对导入请求返回假，单 token 结束步不排早装页表和 C4A 重整；
  - 加载完成时打 `UKV import loaded`。
- `nixl/base_scheduler.py`：`_build_unified_kv_producer_handoff` 对导入请求改用 P2 的 warm 列表，并打 `UKV import handoff`。
- 核对：P1 是 producer，`split_attention_enabled` 为假，拉取走普通 NIXL 接收：读完即通知 P2（`notify_completion=True`），
  `_filter_finished_recving` 直接放行，不等 peer-fetch 属主绑定。`MultiConnector` 让第一个报告命中的子 connector 接手，
  NIXL 排在 Mooncake 前。`do_remote_prefill` 在拉取被调度时清掉，所以豁免要靠持久的 `ukv_import`。
- 测试：新增 `tests/v1/unified_kv/test_import_handoff.py` 14 项全部通过。与交接、warm 页、早装、重整、PP、NIXL 相关的 12 个现有测试文件
  与基线（主工作区同提交、同 final-chunk 修复）逐项对比：新 45 / 基线 41 失败，差的 4 个是 `test_archive_integration.py` 里
  请求桩缺 `kv_transfer_params`，补上后通过；其余失败两边相同。跑法：把主工作区编译好的 `.so` 软链进 worktree，
  `PYTHONPATH=/dockerdata/wt-p2import UNIFIED_KV_CONSERVE_POOL=0 .venv/bin/python -m pytest ...`。

### 7.2 S3 脚本（2026-11-06 07:20–07:50）

`pd_dsv4_run/p2import/`：

- 复用丙对 `scripts3m` 当天的 `start_3m.sh`（新增只作用于 P 的 `UKV_P_UCX_NET_DEVICES`）、`env_pair.sh`、`store_master_3m.sh`、
  `kv_sampler.py`、`analyze.py`、`smoke_3m.py`、`common.env`；
- 新增 `start_p2.sh`、`run_case_p2i.py`（在 A 上运行，B、C 经 SSH 启停；P1/D 与 P2 各一个 1 Hz 采样器）、`run_p2i.sh`、
  `p2i_proxy.py`、`smoke_p2i.py`（`probe` / `concurrent` 两种模式）。
- 代理用本机三个假服务验证了三条腿：导入请求先 P2，再 P1（参数带 `ukv_import`、`ukv_import_handoff`，不带
  `unified_kv_handoff`、`prefill_request_id`），最后 D；`followup` 下同一会话第一轮直连、第二轮导入。
- 组文件 `group_g.env`（§8 的三台）。

### 7.3 S4 功能（TCP，2026-11-06 07:09–08:57，`25.81:/dockerdata/ukv3m/agentx_repro/runs_p2i/`）

**首轮失败（`s4_probe_tcp` 到 `s4_probe_tcp6`）**：导入请求在 P1 交接后，D 等这个请求的 peer-fetch 属主绑定 300 s 超时
（`Unified KV owner binding timed out`），D 引擎退出。7 token 的预热导入请求能成功（它没有冷页，D 不需要绑定）。

排查过程（新增的诊断开关 `UNIFIED_KV_OWNER_TRACE=1`，默认关闭）：

1. 属主绑定跟踪：P1 两段都装上了页表，D 也发出了绑定，但 P1 不再处理绑定消息；py-spy 显示 P1 引擎主线程空闲在
   `_process_input_queue`，KV 占用为 0，说明导入请求在交接后已被释放。
2. 调度器日志：导入请求在交接的同一秒收到“发送完成”（`UKV import released`）。NIXL 通知跟踪显示 P1 没有收到任何
   针对它的通知；`MultiConnector` 跟踪显示上报者是 **MooncakeStoreConnector**（8 个 worker 都报了）。
3. Mooncake 保存跟踪：导入请求准入时（NIXL 加载期间），P1 的 Mooncake worker 为它做了一次非导出保存，长度 8960
   （= store 命中长度），块表为空。

**根因**：`mooncake/store/scheduler.py` 的 `build_connector_meta` 末尾“有待加载、本步未调度”的分支，对 Mooncake 也命中
store 但被别的 connector 接走的请求（`load_spec.can_load=False`），仍以 `skip_save=None` 生成 `can_save=True` 的
`ReqMeta`。worker 登记一个零任务的存储请求，请求结束时 `_get_and_clear_finished_sending` 把它报成发送完成，
`MultiConnector` 随即释放请求，D 还要读的冷页也被还回块池。冒烟里参照请求先把同一 prompt 导出到了 store，
所以导入请求必定命中；真实负载里会话前缀也常在 store 里。

**修复**：该分支在 `not load_spec.can_load` 时跳过（没有要加载的数据，这些块也不归 Mooncake 保存）。新增回归测试
`test_declined_pending_load_queues_nothing`（修复前失败、修复后通过）；`test_mooncake_store_{scheduler,connector,export,lookup_prefetch}.py`
与基线逐项相同（78 个既有失败两边一致，原因是测试里的空壳调度器缺少本分支后加的属性）。

**`s4_probe_tcp7`（修复后）通过**：4 个探针全部 `ref_ok`、`import_ok`、`same_as_ref`，P1 外部命中都等于整段 prompt，
P2 结束后 KV 占用 0；三个引擎在拆除前 0 个 Traceback。

| prompt | 直接走 P1 | P2 prefill | P1 导入（TCP 拉取 + 单 token 步 + 交接） | D 首 token |
| ---: | ---: | ---: | ---: | ---: |
| 9,216 | 3.7 s | 3.4 s | 3.6 s | 0.1 s |
| 65,536 | 16.0 s | 14.7 s | 27.0 s | 0.2 s |
| 131,072 | 31.9 s | 29.5 s | 52.2 s | 0.4 s |
| 65,537 | 16.2 s | 14.8 s | 27.3 s | 0.2 s |

TCP 下拉取约 0.4 ms/token，是导入路径的主要开销，S5 改用 RDMA。其它观察：导入请求在 P1 交接时的 store 导出被跳过
（`unpinnable_page:group=31`：P1 只从 P2 拿到最后一个窗口，replay 边界处的窗口尾块不在），所以 P1 不会把导入的 prompt
写进 store，见 §6 R7。

### 7.4 S5 RDMA（2026-11-06 08:59–09:08，`runs_p2i/s5_probe_rdma`）

P1 加 `UKV_P_UCX_NET_DEVICES=bond1,mlx5_bond_1:1,…,mlx5_bond_8:1`，P2 加同样的 `UKV_P2_UCX_NET_DEVICES`，D 不变（只有 `bond1`）。
4 个探针全部通过，P2 结束后 KV 占用 0。

| prompt | 直接走 P1 | P2 prefill | P1 导入：TCP → RDMA | D 首 token：直接 / 导入 |
| ---: | ---: | ---: | ---: | ---: |
| 9,216 | 3.7 s | 3.4 s | 3.6 → 0.3 s | 0.14 / 0.07 s |
| 65,536 | 16.0 s | 14.7 s | 27.0 → 0.9 s | 0.23 / 0.24 s |
| 131,072 | 31.9 s | 29.5 s | 52.2 → 1.6 s | 0.46 / 0.45 s |
| 65,537 | 16.1 s | 14.8 s | 27.3 → 0.9 s | 0.24 / 0.26 s |

导入路径的端到端时间约为 P2 prefill 加 1–2 s。D 首 token 时间与直连相同，给 P1 加 RDMA 网卡没有影响同机 P1↔D 的传输
（§6 R2 排除）。此后的用例默认带这两个变量。

### 7.5 S6 并发（2026-11-06 09:20–09:47，`runs_p2i/s6_concurrent`、`runs_p2i/s6b_ab`）

`smoke_p2i.py` 并发模式，16 个客户端各 180 s，prompt 长度在 4K–64K 之间随机，每个都是新 prompt：

| 轮次 | 请求 | 导入 | 正确 / 错答 / 报错 |
| --- | ---: | ---: | --- |
| 混合（导入占一半，种子 1106） | 56 | 27 | 56 / 0 / 0 |
| 全部导入（种子 2106） | 44 | 44 | 43 / 1 / 0 |
| 全部直连（种子 2106，同一批 prompt） | 41 | 0 | 40 / 1 / 0 |

- 唯一的错答（worker 2119 的 15,651 token prompt，应答“蓝色”）在直连路径上答案完全相同（都是“红色”），属于模型在这个 prompt 上的检索失误。
- 两轮种子 2106 按 worker 和轮次配对上的 39 个相同 prompt，直连与导入的输出**全部逐字一致**。
- 72 个导入请求全部完成加载、交接和释放；P2 结束后 KV 占用 0；拆除前三个引擎 0 个 Traceback，没有租约到期释放的告警。
- 注意：并发模式出现错答时返回失败码，编排脚本会在第一个失败的 hook 处中止，所以 `s6b_ab` 的第二个 hook 没有执行；配对对比用的是 `s6_concurrent` 的第二轮。

### 7.6 S8 准备：P2 接 store（2026-11-06 09:50）

AgentX 的后续轮次前缀约 10 万 token，P2 本地 KV 约 150 万 token，放不下 64 个会话的前缀；而导入请求在 P1 交接时的
store 导出会被跳过（§7.3）。不接 store 的话，P2 会反复整段重算前缀，对比对 P2 不公平。所以 `start_p2.sh` 加了
`UKV_P2_STORE=1`：P2 用 `MultiConnector[NIXL, MooncakeStore]`，Mooncake 普通逐块保存（不设 `save_on_finalize`，
P2 不外借、没有写回，逐块保存是安全的），同时从 store 加载前缀；`run_case_p2i.py` 在 C 上写 Mooncake 客户端配置；
`queue_p2i.sh` 把 P1 的 L5 加载设置也传给 P2。两边布局相同，store key 互通。

### 7.7 S8a 首次运行：P2 崩溃与修复（2026-11-06 09:58–10:07）

- 现象：`s8a_agx_followup`（现改名 `.crash_1tok`）探针阶段，P2 EngineCore 在第 4 个探针（65537 token 导入）
  抛 `Missing Unified KV warm candidates`，进程退出；S8b 随后被手动中断（`.aborted`）。
- 根因：参照请求直连 P1 时，已经把同一 prompt 的 65536 token 导出到 store。P2 接 store 后命中 65536 token，
  只剩最后 1 个 token。稀疏 indexer 把单 token 的块当作 decode 行处理，不记录 warm top-k，生产者交接就找不到候选。
  store 只在“整段命中”时留出尾块；当长度 ≡ 1 (mod 256) 时，命中 N−1 并不触发这个保护。
  P1 直连路径也有同样的隐患，只是真实负载里的前缀命中通常比新 prompt 短几千 token，碰不到。
- 第一版修复（10:07，`.lookup_fail`）：查询返回后把命中退回一个 store 块。P2 不再只剩 1 个 token，但 store 里
  滑动窗口/状态类 group 只在导出点附近保存，退回后的边界缺 key（group 31/33，每个 rank 46–48 个 key 取不到，-704）。
  加载失败后，`Scheduler._update_requests_with_invalid_blocks` 按单 KV group 解包 `get_block_ids`，P2 再次崩溃。
- 最终修复：在查询之前加上限。`MooncakeStoreScheduler._lookup_tokens` 对 `do_remote_decode` 请求把查询范围定为
  不超过 N−2 的最大块边界。查询本身会精确检查所有 group，返回的命中一定能加载；预取和正式查询共用这个长度。
  新测试 `test_producer_hit_never_leaves_one_token`（去掉修复会失败，加上通过）；4 个相关 Mooncake 测试文件的失败集合
  与 HEAD 相同；已部署到三台机器的 `trees/p2imp`。
- 未处理（基线分支行为，本计划不改，记为风险）：
  - 本地前缀缓存的命中上限也是 N−1，同样可能只剩 1 个 token（需要本地缓存了精确的 N−1 前缀，例如相同 prompt 重试）。
  - 混合布局下，store 任一 key 加载失败都会让 `_update_requests_with_invalid_blocks` 抛 `ValueError`，引擎直接退出，
    而不是回退为重算。
- 10:27 用最终代码重新启动 `drive_s8.sh`（S8a → S8b）。4 个探针全部通过（含 65537），进入 AgentX。

### 7.8 S8a 第二次运行：D 的 owner 绑定超时（2026-11-06 11:33，`.ttl_evict`）

- 现象：压测窗口第 19 分钟，两个导入请求（11:28:42–43 交接）在 D 上等满 300 s 没拿到 owner 绑定，
  D worker 抛 `Unified KV owner binding timed out` 退出。在此之前，233/324 个导入请求都正常。
- 根因：NIXL worker 按 TTL（默认 3600 s）清理“闲置”的远端引擎，而“活跃”只按本 worker 发起的读来计算。
  P1 上登记了 D 的 agent，用来回复绑定和终止消息，但 P1 从不读 D，所以 D 的条目从握手（10:28:38）起就一直算闲置。
  清理只在新握手检查时触发：基线 P1 从不调用这个检查；导入请求让 P1 每次拉 P2 前都检查一次，于是 11:28:41
  P1 的 8 个 worker 都把 D 清掉了（`Evicted stale remote engine eb3ac501…`）。此后 `_handle_owner_bind`
  找不到 D 的 agent，静默返回，D 一直重试，直到超时。
- 修复：`PeerFetchNegotiator.serves_consumer(engine_id)`；`_evict_stale_engines` 跳过本 worker 正为其托管 copy
  engine 的消费者引擎。新测试 `test_engine_ttl_keeps_peer_fetch_consumer`（去掉修复会失败）；`test_nixl_connector.py`
  的其余失败集合与 HEAD 相同（需要 ray 桩模块才能收集）。已部署三台机器。
- 11:47 重新启动 `drive_s8.sh`（S8a → S8b）。S8a 全程约 80 分钟，会越过一小时的 TTL 点，可以直接验证这个修复。

### 7.9 S8 结果：AgentX p64，1800 s（S8a 11:47–13:11，S8b 13:12–14:39）

两轮都完整跑完，用的是同一份代码（`trees/p2imp`，包含 §7.7、§7.8 的修复）。
S8a = `followup`：后续轮次经 P2 计算，再导入 P1，P2 接 store。S8b = `none`：全部走 P1，P2 空闲。
汇总文件：`runs_p2i/summary_s8.json`（`analyze_p2i.py`）。

- 正确性：S8a 探针 4/4 正确，导入结果与直连参照一致（含 65537）；P1 没有出现任何引擎清理日志；压测期间
  三个节点都没有 traceback（只在关停阶段有，S8b 也一样）。AIPerf 完成 745 个，1 个错误：代理发往 P1 时遇到
  keep-alive 连接竞争（`httpcore.ReadError`，P1 引擎没收到这个请求）。S8b 完成 732 个，0 个错误。

| 指标 | S8a 导入 | S8b 基线 |
|---|---|---|
| 请求吞吐 req/s | 0.309 | 0.304 |
| 输出吞吐 tok/s | 305 | 300 |
| TTFT 均值 / p50 / p90 / p99 s | 14.1 / 11.7 / 25.5 / 60.4 | 18.6 / 15.3 / 34.4 / 53.9 |
| ITL 均值 / p90 ms | 75.4 / 83.6 | 72.8 / 80.1 |
| 端到端均值 / p50 s | 86.9 / 41.7 | 88.8 / 46.6 |
| P1 实际计算 tok/s | 635 | 2283 |
| P2 实际计算 tok/s（GPU 利用率均值） | 1693（42%） | 0 |
| P1 running / 容量等待 / 推迟等待（均值） | 0.5 / 0.45 / 0.97 | 1.5 / 1.69 / 1.65 |
| D running 均值，GPU 利用率 | 27.9，84% | 26.5，84% |

- 吞吐受 D 解码限制（两轮 D 的负载相同），所以把 prefill 卸到 P2 不会提高吞吐；收益体现在 TTFT 上，
  均值、p50、p90 都下降 23–26%。两轮总计算量一致（419 万 vs 411 万 token），说明 P2 承担了约 73% 的 prefill。
- ITL 上升约 3.5%：TTFT 变短后，同时在 D 上解码的请求变多（27.9 vs 26.5）。
- 导入路径的时间构成（688 个）：P2 段均值 5.7 s，P1 段均值 5.9 s，代理看到的首个 chunk 均值 14.4 s。
  P1 段拆开看：到达 P1 → KV 加载完成，均值 4.05 s（p50 2.1，p90 10.7，最慢约 30 s，与 prompt 长度无关，
  是排队）；加载完成 → 发出交接约 0.9 s。S5 单请求测得拉取只需 0.3–1.6 s，所以 P1 段里大部分是准入排队。
- p99 TTFT 变差（60.4 vs 53.9 s），尾部来自 P1 导入排队和 P2 排队的叠加。
- 下一步可做：让导入请求在 P1 上优先准入，或者为它预留容量（它只需要 1-token 计算，但要整段分配 KV）；
  导入路径的 TTFT 还有约 3–4 s 的空间。每组只跑了一次，噪声范围未知。

### 7.10 导入请求在 P1 上被长 prefill 挡住：诊断与修复（2026-11-06 15:40–17:28）

- 诊断：P1 的等待队列并不长（`capacity`/`deferred` 只是两条队列的长度，均值合计约 1.4，与 Little 定律一致）。
  把 687 个导入按“到达 P1 时是否有直连 prefill 在跑”分组：没有（518 个）时 P1 段均值 3.45 s，到达→加载 1.92 s
  （NIXL 单次拉取均值 1.47 s）；有（169 个）时 P1 段均值 13.4 s（p90 30.4 s），到达→加载 10.6 s。
  平均值多出的部分和 TTFT 的长尾几乎都来自这 25%。
- 机制：直连 prefill 每步都用满 8192 token 预算，等待队列进入“只准入异步加载”模式。前瞻额度 =
  2 步预算 − 运行中请求的剩余 token，长 prefill 在跑时额度为负，循环一开始就 `break`。于是导入请求既不能启动拉取，
  已经拉完的也不会被重新激活（“UKV import loaded”日志在激活时才打印），最后 1 个 token 也拿不到预算，
  一直要等到长 prefill 跑完。导入消耗的是链路和显存，计算只有 1 个 token，却被按 prefill 的计算预算限流。
- 修复（`Scheduler.schedule`）：
  1. 运行中请求消耗预算前，先为“KV 已落地、只差 1 个 token”的导入请求预留预算（`_num_imports_ready_to_compute`），
     扫描等待队列前再还回去；FCFS 下跳过队列先处理，这些导入当步就能算完。
  2. 只准入异步加载的模式下，队头是导入请求时不受前瞻额度限制；显存检查（含预留水位线）不变。
  非导入部署里预留量恒为 0，行为不变，所以 S8b 基线仍然有效。
- 测试：`test_import_is_not_held_behind_a_running_prefill`（分别去掉两处改动，都会在各自的断言上失败）；
  scheduler / remote prefill / remote decode / unified_kv 共 2,500 多个用例，失败集合与改动前相同。
- 17:28 启动 `drive_s8c.sh`（`s8c_agx_followup_admit`，配置与 S8a 相同）。

### 7.11 S8c 结果：预算闸门不是主因（2026-11-06 17:28–18:53，`runs_p2i/summary_s8c.json`）

- 正确性：探针 4/4 正确且与直连一致；AIPerf 完成 741 个，0 个错误；压测期间没有 traceback。
- 整体几乎没变：TTFT 均值 14.04 s（S8a 14.09），p50 11.5（11.7），p90 26.9（25.5），p99 51.4（60.4）；
  导入请求 P1 段均值 5.81 s（5.89），p90 12.8（14.6），p99 27.1（31.8）。尾部略好，但只有一次运行，可能是噪声。
- 按是否与直连 prefill 重叠分组：重叠组（179 个）到达→加载均值 8.6 s（S8a 10.6），p50 7.0（7.3），
  加载→返回 p50 2.6 s；不重叠组（505 个）与 S8a 相同（P1 段 3.56 s）。
- 真正的主因是调度步对齐：P1 是单个引擎，首轮请求在 P1 上没有缓存命中，每个 8192 token 的块 p50 约 2.5 s
  （p10 1.9 s）。导入请求要跨过约 3 个步边界：被准入后在下一步才开始拉取；拉取完成要等当时那一步结束才被发现；
  再下一步才被激活并计算 1 个 token；最后等这一步的输出。每个边界都要等一整步，合计 7–10 s。
  预算预留只能保证这 1 个 token 能挤进那一步，缩短不了步本身。
- 可选方向：首轮请求也交给 P2（`--import all`，无需改代码，P2 GPU 利用率只有 42%）；导入在途时限制 P1 的
  prefill 块大小，缩短步长；或者直接调小 P1 的 `max_num_batched_tokens`。三者都有取舍，待定。

## 8. 验证环境：三个太极任务（2026-11-06 用户指定）

**2026-11-06 07:05 更正**：三个任务都是单机（H20 1 机 8 卡、`sleep 365d` 的开发容器），所以三台机器合起来只组成**一套** 2P1D，
下面 G1/G2/G3 的“三组并行”改为在这一套上串行完成：先 G1（正确性），再 G2（性能），最后 G3（同机参照）。

| 太极任务实例 | 任务名 | 主机 | 角色 |
| --- | --- | --- | --- |
| `8b1d8047a0d27a4401a0d28c5f0f003b` | `task_jiazhimi_20260508113146_UwgquWjG` | 28.12.25.181（原甲对 A） | B：P1 / D 第 1 段 |
| `8b1d891ba134b07e01a138e745600a2a` | `..._copy_copy` | 28.12.25.81（原丙对 A） | A：头节点，P1 / D 第 0 段、store、代理、AIPerf |
| `8b1d89cda162a63001a18d70a2327950` | `..._copy_test_h20_CC_copy_copy` | 28.12.25.175 | C：P2 |

链接：`http://taiji.woa.com/react/index.html#/project-list/jizhi/task-inst-detail/<实例>`；容器 IP 取自各实例旧版页面
（`jizhi.oa.com` 的“容器信息 → docker ip”）。三台都已有 36022 sshd，本机和 25.81 都能直接登录，无需再用 `setup.sh` 引导。

准备（07:05–07:10）：
- 三台 GPU 空闲；权重 25.81 与 25.175 一致（91 个文件，864,739,861,513 字节），25.181 多一个旧 `.pyc`。
- 以 25.81 为源，把 `/dockerdata/ukv3m/venv`（12 GB）、`trees/headrb1_fix_ext`、`diag_smcut` 推到 25.181 和 25.175（每台约 30 s）。
  `trees/p2imp` 在 25.81 上由 `headrb1_dec1` 复制，再覆盖 3 个改动文件；`p2imp_ext -> headrb1_fix_ext`。
- 三台 `p2imp` 的 `.py` 汇总哈希都是 `6c918934e2ce…`，venv 都是 68,973 个文件，`scripts_p2i` 一致；B、C 上能导入 `p2imp` 的 vllm。
- 25.81 ↔ 25.181 双机 NCCL（1 GiB）：all_reduce 23.9 GB/s，send/recv 32.3 GB/s，PASS。
- 组文件 `p2import/group_g.env`；单个用例的入口 `p2import/queue_p2i.sh NAME POLICY CASE [VAR=VALUE ...] [-- HOOK]`，
  P1/D 的配置与 q17 一致（SM 扣减、早装页表、C4A 重整、L5、K6），不挂诊断钩子。

**接入**（沿用 `PLAN_agentx_12node_main_baseline.md` §6.10–6.11 的做法，需用户操作一次）：用户在浏览器完成 OA 登录，
经任务容器页的“进入调试”打开 launcher 的 code-server，在终端执行 `curl -s http://28.12.128.166:18765/setup.sh | bash`。
脚本只含公钥：起只认密钥的 36022 sshd、写 `/tmp/killvllm.sh`，再按 `/etc/taiji/hostfile` 用任务密钥引导各 worker，
最后把主机列表回报给 128.166（日志 `/root/.ukv12/x8/boot_http.log`）。不读取页面上的登录账密。
每组内部用本任务的密钥互通，头节点 A 直接 SSH 到 B、C；本机 128.166 的公钥也在列表里，用于分发与收集。

**分发**：权重（约 806 GB）、数据集、tokenizer、venv、uv Python、JIT 缓存、`trees/p2imp` 用 `agentx_12node_20261103/setup/`
的拷贝与扇出脚本（每台约 5 min），以 25.81 / 131.87 为源（丙对的树和环境与 q17 相同），完成后逐台核对文件数、字节数和哈希。

**分工**（三组并行，各自独立的 store、端口与运行目录）：

- **G1 正确性**：S4（TCP 功能与 `same_as_ref`）→ S5（RDMA）→ S6（并发与健壮性）。
- **G2 性能**：S7 时延与带宽拆分；之后 S8 AgentX p64、`--import followup`。
- **G3 同机参照**：同样的三台机器，代理 `--import none`，也就是 P2 空闲、所有请求走 P1，跑和 G2 相同的 AgentX 配置。
  这样性能对比是同型号机器、同代码树，不必拿 q17（丙对）作参照。

如果某个任务的机器少于三台，或者 GPU 被别的作业占用，就先在可用的组上串行完成 G1 → G2 → G3，并把情况记在 §7。
三个任务都不能和 `PLAN_agentx_12node_main_baseline.md` §6.11 的组 X、组 Y 共用机器（那边的 8 台实验预计跑到 11-06 约 13:00）。
