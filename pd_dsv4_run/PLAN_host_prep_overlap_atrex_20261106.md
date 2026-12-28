# 计划：PP 解码主机侧空泡消除 + mode9_atrex 拷贝内核合入，模式 3 冲击超过模式 2（2026-11-06 起，新 session 执行）

本文件自包含。前序材料：
`pd_dsv4_run/REPORT_pp_a2_followup_20261106.md`（A2 第 1–3 项、相位均衡）、
`pd_dsv4_run/agentx_3modes_20261031/conclusions_agentx_3modes.html`（三模式定义与模式 2 基线）、
`pd_dsv4_run/agentx_3modes_20261031/HANDOFF_m3_unified_kv_20261102.md`（scripts3m 框架、诊断开关）。

---

## 0. 目标与判据

| 目标 | 判据 |
|---|---|
| 模式 3（unified KV，PP2×TP4，DSv4 Pro，AgentX p64，1800 s 窗口）吞吐超过模式 2 | AIPerf 输出吞吐 > 模式 2（参照 334.8 / 336.2）；err = 0，cancel ≤ 2，日志干净（`check_logs`）。每个配置只跑一次；同配置重复波动实测 0.3–1.4%（模式 3 154.9/157.1/155.0、186.0/186.5/186.9；headrb1_dec1 换机 298.2/297.4），只有差距落在 3% 以内的比较才补跑 |
| 主机侧优化（H 系列）在 Flash 本地 2K decode 上可测有效 | 交替 A/B 各 3 次，TPOT 均值下降 ≥ 0.5 ms，且 nsys 预算表里 forward 之间主机型空闲下降 |
| mode9_atrex 合入后不回退 | 内核单测与 atrex 分支一致（`tests/kernels/test_unified_kv_peer_fetch.py`：112 passed, 2 skipped）；L1 探测 PASS；模式 3 吞吐不低于合入前 |
| 正确性 | Qwen3-0.6B PP2 batch-invariant 逐 token 等价 96/96（普通 + 抢占两组，见 §5.1）；远端 L1 探测 10/10 same_as_ref |

---

## 1. 现状（读这一节就够开工）

### 1.1 模式 3 已有数据（AgentX p64，q17 同一套配置）

| 运行（机器对） | 树 | 吞吐 tok/s | 窗口内估计 | ITL ms | TTFT s | D batch | D GPU | 请求 | err / cancel |
|---|---|---|---|---|---|---|---|---|---|
| q17 dec_m3_p64（丙 25.81+131.87） | headrb1_dec1（= `unified_kv_deepseekV4_flash` 8d6ee6ee9c） | 298.2 | 359.0 | 72.3 | 20.5 | 26.0 | 84% | 722 | 0 / 2 |
| q18 base_m3_p64（tj24 26.15+25.88） | headrb1_dec1 | 297.4 | 357.0 | 71.7 | 21.1 | 25.7 | 84% | 719 | 0 / 2 |
| q18 ppb_m3_p64（tj24） | ppb13 + D cadence（异步元数据开） | 330.6 | 390.9 | 62.0 | 22.6 | 24.0 | 97% | 747 | 0 / 0 |
| **q18 ppbnoep_m3_p64（tj24）** | **ppb13 + D cadence + D 不开 EP（`UKV_D_NO_EP=1`）+ 异步元数据关** | **335.1** | **409.0** | **57.0** | 23.2 | 22.9 | 96% | 763 | 1 / 0 |
| 模式 2（10-31 / 11-02，丙对，非同机） | 原生 PP2×TP4 | 334.8 / 336.2 | 406.8 | 68.6 | 11.8 | 26.1 | 100% | 781 | — |

结论：
- PP 解码优化（cadence）让模式 3 同机 +11.2%；D 改走 TP-MoE 再把 ITL 从 62.0 降到 57.0 ms（−8%，同配置重复 ITL 只差约 0.8%，是改动本身的效果，与本地 Flash 结果及 EP 下各 rank 计算不均的机制一致）。吞吐只多 1.4%、窗口内估计多 4.6%，因为 **P 是瓶颈**（P GPU 100%，TTFT 未改善，D 变快后 batch 反而降到 22.9，在等 P 送请求）。
- **后续基础配置定为：ppbubble 树 + D cadence（`UKV_D_EXTRA_ENV=VLLM_V1_PP_DECODE_CADENCE=1`）+ D 不开 EP（`UKV_D_NO_EP=1`）+ `VLLM_PP_ASYNC_METADATA=0`**，R1、R2 都用它。
- 模式 3（335.1）与模式 2（334.8 / 336.2）已打平，要超过它得解决 P 端。mode9_atrex 改的正是 P 端（peer-fetch 引擎 4+1 → 3+1 CTA，P 多出一个 SM 给 GEMM，拷贝内核更快），R1 正好打在当前瓶颈上；W2 的主机侧优化目前主要作用于 D，收益会被 P 瓶颈部分吃掉，R2 要同时看 ITL 与吞吐。
- ppbnoep 的 1 个错误：proxy 在接收 D 响应头时连接被断开（`proxy.log` 里 `httpx.ReadError`，客户端 `ClientPayloadError`，21:11:51）；D/P 日志关停前无 Traceback、无故障行，`clean=0`。判断为 proxy→D HTTP 长连接复用的偶发断连，与改动无关；之前的运行没出现过，R1/R2 若再出现再查 `ukv_proxy.py` 的连接池/keep-alive 设置。
- 模式 2 没有在 tj24 上同机测过；换机差异实测只有 0.3%，所以沿用 334.8 / 336.2，只在最终差距 < 3% 时补测（§4.1）。

### 1.2 Flash 本地（单机 PP2×TP2 P/D，`decode:96:1:2000:64`，1024 输出）A/B

| 配置 | 第 1 轮 TPOT（3 次均值） | 第 2 轮 | 说明 |
|---|---|---|---|
| A 基线（tree_trace11） | 27.81 | 27.27 | |
| B 异步元数据发送 | 27.95（含延迟接收，已撤） | 27.17 | 无可测收益 |
| C decode MoE 走 TP（不开 EP） | 26.99 | **26.67** | 稳定 −0.6~0.8 ms |
| D = B + C | 27.56 | 27.25 | 比 C 慢 0.58 ms |

注意：本地是单机 PP，**生产只在跨机做 PP**，本地只用作主机侧优化的快速迭代环；结论必须在模式 3 上复核。

### 1.3 剩余 GPU 空泡（nsys，C 配置，ms/步；采集口径步周期 15.10，profiler 本身约 +1 ms/步）

| | PP0 | PP1 |
|---|---|---|
| 有效计算 | 11.7 | 10.9（+0.3 采样） |
| **forward 之间：主机型空闲** | **1.53** | **1.49** |
| forward 之间：依赖型空闲 | 0.54 | 0.88（激活接收 + AllGather 0.45–0.88） |
| forward 内：all-reduce 等对端 | ≈0.35 | ≈0.3 |
| forward 内：kernel 启动间隙 | 0.42 | 0.45 |

主线程：PP0 实际工作（不含等待）≤ 12.65 ms/步，GPU 计算 12.34 ms/步——**PP0 主机基本跑满**；PP1 ≤ 10.81 / 11.71。
主机时间构成：下发 forward 约 44%（`_forward_decode_split` + `_forward_decode` 逐层 Python 编排、`cudaGraphLaunch`），下一步准备约 19%（`_prepare_inputs` 7.4%、`_refresh_steady_decode_attn_metadata` 6.0%、`prepare_unified_kv_writeback_step` 2.9%、`_update_states` 2.5%）。

**为什么异步元数据没用**：D′（异步发送 + no-EP）里 PP0 主机型空闲 1.53→0.79，但等 token 环 0.03→0.78 ms/步——步周期改由跨级环路（PP0 forward → 激活 → PP1 forward + 采样 → token 回 PP0）决定，而 PP1 自己的主机空泡又拖慢采样。**主机空泡必须两级一起消除，只解放一边只会转移等待。**
激活接收那 0.45–0.88 ms 的构成：AllGather 本征 0.05、AllGather 等 TP 对端 0.20/0.30、其余是级间不均（PP0 22 层 vs PP1 21 层，PP1 每步少约 0.5 ms 计算）。跨机下“分片发送 + AllGather”必须保留（IB 字节降到 1/4），不要动。

---

## 2. 代码、产物、机器

### 2.1 代码

- worktree `/dockerdata/wt-ukv-ppbubble`，分支 `ukv-q2opt-ppbubble`（`9f62ece543` = `8d6ee6ee9c` + 4 个 PP 提交）**加 25 个文件的未提交改动**（相位批次、第 1–3 项、相位均衡、异步元数据 `isend_object`）。
  - `VLLM_PP_ASYNC_METADATA` 在 worktree 里**默认已改为 0**；但冻结树 `tree_frozen13` / 远端 `ppb13` 冻结时默认是 1（跑时要显式给）。
  - 不要动主仓库 `/dockerdata/vllm-unified-memory-pool` 的工作区（`unified_kv_deepseekV4_flash`，另有 agent 在用）。
- 冻结树（`/dockerdata/ppbubble_val/`）：`tree_frozen13`（正式）、`tree_trace13`（+ `VLLM_GPU_SPAN_TRACE` 插桩），扩展 `tree_frozen13_ext -> tree_frozen10_ext`（只含重编的 `unified_kv_lru`，`unified_kv_detect` / `unified_kv_peer_fetch` 来自 venv）。
- 补丁：`ukv-ppbubble-uncommitted-20261106.patch`、`ukv-ppbubble-items1to3-20261106.patch`、`ukv-ppbubble-phase-balance-20261106.patch`、`ukv-ppbubble-async-metadata-20261106.patch`。
- 分支 `unified_kv_deepseekV4_mode9_atrex`（`1e586b5741`，基于 `45aa992b85`，5 个提交）：P 端 peer-fetch 持久拷贝引擎 v42 行引擎（`UNIFIED_KV_PEER_FETCH_ROW_ENGINE=candidate`）、写回 CTA claim 宽度与空闲轮询修复、默认 3 + 1 CTA（原 4 + 1）。详见分支内 `profile_analysis/ukv_dsv4_mode9_atrex_results.md`、`docs/design/unified_kv_dsv4_mode9_atrex_plan.md`。

### 2.2 本地脚本（`/dockerdata/ppbubble_val/prof12/`）

| 文件 | 用途 |
|---|---|
| `run_ab.sh <name> <tree> [VAR=val…]` + `case_ab.sh` + `run_pd_pp_ab.sh` | 单次 Flash A2 运行；`UKV_D_NO_EP=1` 去掉 decode 的 EP，`UKV_D_WRAP` 包 nsys |
| `queue_ab2.sh`、`ab_summary.py <prefix>` | 交替 A/B 队列、汇总（TPOT、平台期 span/gap） |
| `profile_nsys13.sh <name> <cap_s> [VAR=val…]`（`TREE=`、`GRAPH_TRACE=node`） | 64 并发平台期 nsys 采集（必须 `node`，`graph` 粒度导入会报时间戳错误） |
| `analyze_nsys.py`、`budget.py`、`step_chain.py`、`dep_end.py`、`ar_skew.py` | 空闲分类、每步预算、跨级逐步链、依赖归因、all-reduce 偏差 |
| `nsys_funcs.json` | Python 函数 NVTX 清单（新增函数在这里加） |
| `equiv/` + `/dockerdata/ppbubble_val/pp_equiv.py` | 逐 token 等价（§5.1） |

### 2.3 远端（scripts3m 框架，`AGX_ROOT=/dockerdata/ukv3m/agentx_repro`）

- tj24 对（太极实例 `8b1d89fe…`）：A=28.12.26.15、B=28.12.25.88；`runs3m/q18_ppb_1106/`（`common.sh`、`queue_l1.sh`、`queue_agx.sh`、`check_l1.sh`、`driver*.sh`）。
- `scripts3m/start_3m.sh` 已加两个 D 专用开关（备份 `.pre_dextra`、`.pre_dnoep`）：`UKV_D_EXTRA_ENV="VAR=val …"`（只给 D，例如 `VLLM_V1_PP_DECODE_CADENCE=1`）、`UKV_D_NO_EP=1`。`UKV_*` 自动写进 B 机 `env_b.sh`。
- `pair_tj24.env`：B 机 ssh 端口 36000（任务内密钥）。新机器统一改用 skill 的 36022。
- AIPerf 离线 tokenizer：A 机上把 `models--sgl-project--DeepSeek-V4-Flash-FP8/trees` 改名为 `trees.bak_aiperf`（快照缺权重分片，新版 huggingface_hub 见到 trees 清单就报 `IncompleteSnapshotError`）。**每台新 A 机都要做。**

### 2.4 机器（20:50 体检，skill `probe.sh`）

| 主机 | 太极实例 | 状态 | 已有 |
|---|---|---|---|
| 28.12.129.54（launcher）、128.59、25.24、129.138、129.189、24.137、128.93、130.4 | `8b1d89cc…`（8 台） | **空闲**，36022 已引导 | 无（空 `/dockerdata`，无 uv Python） |
| 28.12.128.37 | `8b1d89fe…` worker-1 | **空闲** | Pro 权重 |
| 28.12.27.103 | `8b1d89ae…` worker-0 | **空闲** | Pro 权重 |
| 28.12.26.15 + 25.88 | `8b1d89fe…` | 空闲（q18 已于 21:34 全部跑完） | 全套（R1、R2 用这一对） |
| 27.241、130.9、24.230、25.175、131.87 | — | 别人的实验在跑 | 不碰 |
| 本机 28.12.128.166 | — | 空闲 | Flash 全套（本地 A/B 环） |

---

## 3. 工作项

### W0 提交 ppbubble 的未提交改动（约 30 分钟）

1. 在 `/dockerdata/wt-ukv-ppbubble` 按 `REPORT_pp_a2_followup_20261106.md` §12 拆提交：暂存槽复用流依赖（含 `unified_kv_lru.cu`）、元数据刷新批量化、逐层 `token_to_req` 缓存、相位批次 + 相位均衡、异步 PP 元数据（`isend_object`，默认关）。每个提交带 `Co-authored-by: Claude` trailer（AGENTS.md）。
2. 提交后 `git diff 9f62ece543..HEAD` 应等于 `tree_frozen13` 相对 `tree_frozen11` 再相对 `9f62ece543` 的总改动（envs 默认值除外）；跑 §5.1 等价 + UKV 单测确认。

### W1 rebase mode9_atrex（约 1–2 小时）

试合并已做过（20:55，旧版 `git merge-tree`，对 ppbubble + 未提交改动的快照）：7 个文件两边都改，**3 处冲突**，其余自动合并。

```bash
cd /dockerdata/vllm-unified-memory-pool
git branch backup/mode9_atrex-pre-rebase-20261106 unified_kv_deepseekV4_mode9_atrex
git worktree add /dockerdata/wt-ukv-atrex-ppb -b ukv-ppb-atrex unified_kv_deepseekV4_mode9_atrex
cd /dockerdata/wt-ukv-atrex-ppb
git rebase --onto ukv-q2opt-ppbubble 45aa992b85        # 重放 atrex 的 5 个提交
```

| 冲突 | 内容 | 解法 |
|---|---|---|
| `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` 写回阶段 | 我们：写回拷贝段的 timing 标记 / 结构；atrex：`UKV_WB_VALIDATE` 阶段 + `ukv_writeback_copy_window(...)` + `__threadfence_system()` | 以 atrex 的拷贝窗口实现为准，保留我们这边的 timing 标记与计数；逐行核对 `__syncthreads` 均匀性（atrex 的空闲轮询依赖 CTA 内一致的 barrier） |
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py` | atrex 新增 `import json` | 两边都保留 |
| `vllm/v1/unified_kv/peer_fetch.py` | 我们：`conserve_pool` / `row_metadata_max_bytes`；atrex：`UNIFIED_KV_PEER_FETCH_ROW_ENGINE` 校验 | 两段都保留（都是新增） |

合入后：

1. 重编两个扩展到新目录（不覆盖 venv 共享 `.so`）：
   ```bash
   for e in unified_kv_lru unified_kv_peer_fetch; do (cd csrc/$e && TORCH_CUDA_ARCH_LIST=9.0 \
     /dockerdata/vllm-unified-memory-pool/.venv/bin/python setup.py build_ext \
     --build-lib /dockerdata/ppbubble_val/ext_atrex --build-temp /tmp/ukvbuild_atrex_$e); done
   cp /dockerdata/vllm-unified-memory-pool/.venv/lib/python3.12/site-packages/unified_kv_detect*.so /dockerdata/ppbubble_val/ext_atrex/
   ```
2. 测试：`tests/kernels/test_unified_kv_peer_fetch.py`（期望 112 passed, 2 skipped，与 atrex 一致）、`tests/v1/unified_kv/test_worker_lru_cpp.py`（跳过 `words.wait(` gated 用例，见 REPORT §11）、`test_worker_placement.py`、`test_stacked_block_table.py`；`pd_dsv4_run/bench_peer_fetch_rows.py`（GPU 0→4，3 + 1）复现 v42 约 1.15× 的单轮加速。
3. **P 端 SM 扣减要跟着改**：3 + 1 个常驻 CTA ⇒ `SMCUT_RESERVE=4 SMCUT_MARLIN_RESERVE=4`（DeepGEMM 74，偶数满足；cuBLAS 78−8=70）。q17/q18 的 `CUT` 是 5，用于 atrex 树的运行必须改，否则 P 白白少 2 个 SM。
4. 冻结为 `tree_frozen14`（`tree_frozen14_ext -> ext_atrex`），远端 `ppb14`（§4.2 的部署坑）。

### W2 主机侧空泡消除（H 系列，本 session 的核心开发项）

原理：forward 之间的主机型空闲消失需要两个条件同时成立——(1) 每步主机关键路径工作量明显小于 GPU 每步计算（留出抖动余量）；(2) 第 k+1 步的主机准备能在 GPU 执行第 k 步期间完成。现在两条都不满足：PP0 主机已跑满；主线程串行执行 下发 forward(k)（受暂存槽流控，最多领先 GPU 几毫秒）→ 发送 / 采样 / 取任务 → prep(k+1)。

**H0 低开销逐步计时（先做，0.5 天）**

- 加 `VLLM_HOST_STEP_TRACE=1`：主线程在每步关键点打 `time.perf_counter_ns()`（环形缓冲，每 400 步汇总打印一次）——dequeue 返回、`_drain_unified_kv_admission` 结束、`_update_states` 结束、`_prepare_inputs` 结束、元数据结束、写回准备结束、首个 forward kernel 下发、forward 下发结束、发送结束、`sample_tokens` 结束；配合现有 `VLLM_GPU_SPAN_TRACE` 的 GPU 首末事件，得出无 profiler 口径的“主机领先量”与“prep 关键路径”。开销目标 < 1%（与 A 比 TPOT）。
- 同时回答设计前提：(a) `execute_model(k+1)` 的 RPC 何时进入 `rpc_broadcast_mq`（相对 forward(k) 下发）——看 `MultiprocExecutor.execute_model/sample_tokens` 在 batch queue 下的入队顺序，确认顺序是否为 execute(k) → sample(k) → execute(k+1)；(b) forward 内的流控等待（暂存槽复用 `pthread_cond_clockwait`）是否释放 GIL；(c) `_pp_receive_prev_sampled_token_ids_to_input_batch`（PP0 每步约 0.6 ms）里 `run_host_slack_tasks()`、`ring.receive()`（经 torch.distributed 发 NCCL 广播）、逐请求 Python 循环各占多少。

**H1 削减串行主机工作（0.5–1 天，各项独立 A/B）**

1. 上面 (c) 中可移出关键路径的部分：slack 任务若在关键路径上，改到真正的空闲点（forward 内流控等待）；token 环接收复用预分配缓冲、去掉每步 `torch.empty` + Python 包装。
2. py-spy 行级（200 Hz，平台期 20 s）拆 `_prepare_inputs`（1.25 ms）、`_refresh_steady_decode_attn_metadata`（0.84）、`prepare_unified_kv_writeback_step`（0.34）、`_update_states`（0.34）；目标合计 −30%。
3. 两级都要做（PP1 的主机空泡决定 token 回传时间）。

**H2 prep(k+1) 与 forward(k) 重叠（1.5–3 天，主收益项）**

前提（已核对代码）：A2 相位批次下第 k+1 步用另一相位的持久批次（`_pp_phase_batches`，`_select_pp_phase_batch`），**host 行互不重叠**；但两相位**共享设备侧 block table 与 slot mapping**（CUDA graph 持有地址，见 `_init_pp_phase_batches` docstring、`_claim_device_block_tables`），graph 静态输入缓冲也共享。

设计：把 prep 拆成两段，加开关 `VLLM_PP_EARLY_PREP`（默认 0）：
- **主机段（可提前）**：`_update_states(k+1)`、`_prepare_inputs` 的 CPU 计算、注意力元数据的主机构建，只写相位 B 的 host 行和**按相位分开的 pinned 暂存**。
- **设备段（必须在 forward(k) 最后一次下发之后入队）**：H2D 拷贝、元数据 kernel、`_claim_device_block_tables` 的提交。依赖流序保证不覆盖 forward(k) 正在读的共享缓冲；约 0.3 ms。

提前的方式（按 H0 结论二选一）：
- O2（首选）：worker 主循环预取后续 RPC（dequeue 后暂存，越过 `sample_tokens(k)` 找到 `execute_model(k+1)`），把主机段切成若干片，注册为 host slack 任务，在 forward(k) 的流控等待点执行（复用 `run_host_slack_tasks` 机制）。
- O3（若流控等待释放 GIL）：辅助线程只做主机段，主线程到 `execute_model(k+1)` 时 join。

必须保持的不变量：
1. `_drain_unified_kv_admission` 仍在 `_update_states(k+1)` 之前（admission worker 的延迟补丁与 CPU block table 快照有竞争，见 `execute_model` 开头注释）。
2. `PPTokenRing.advance()` 每个 `execute_model` 调用恰好一次，与调度器步号对齐；提前 prep 不能提前 advance。
3. `synchronize_input_prep()` 的事件语义：相位 B 的 pinned 缓冲在其上一次 H2D 完成前不可复写（按相位一个事件）。
4. 抢占 / 恢复 / park 路径（`_select_pp_phase_batch` 里的 `park_requests`、`_snapshot_unified_kv_block_ids`）在提前执行时语义不变；遇到 prefill chunk、新请求、抢占的步直接回退到原路径。
5. PP1 同样适用（PP1 的 prep 在 `irecv_tensor_dict` 之后——不要把接收推迟到 prep 之后，11-06 已证实会把 NCCL 接收挂起时刻放进跨级关键环路：PP0 等 token 环 +0.8 ms/步；提前的是 k+1 的 prep，不是 k 的接收）。

预期：forward 之间主机型空闲（无 profiler 约 0.6–1.0 ms/步/级）大部分消失，TPOT −1~2 ms（4–7%）；之后瓶颈转到跨级环路与 GPU 计算。

**H3 下发 forward 的主机开销（只做评估）**

约 6.6 ms/步：逐层 Python 编排 + 每层多次 `cudaGraphLaunch`。候选：合并每层 graph 分段、把逐层编排循环下沉 C++。只给出量化与方案，不在本轮实现，除非 H2 提前完成。

### W3 测试（只对应两件事，见 §4）

- 主机侧（W2）：开发与迭代全部在本机 Flash 上做（每个 H 项交替 A/B 各 3 次 + nsys 预算对照；本地单次只有约 70 s，波动约 ±1 ms，所以本地才需要 3 次）。
- rebase（W1）：内核单测 + `bench_peer_fetch_rows.py`，然后远端 R1。
- 主机侧合格后：远端 R2。

---

## 4. 远端运行与机器

### 4.1 只跑两次模式 3（都在 tj24 对：A=28.12.26.15，B=28.12.25.88，环境齐全）

基础配置按 §1.1 定为 D 不开 EP（q18 `ppbnoep_m3_p64`：335.1 tok/s、ITL 57.0 ms）。

| 运行 | 对应的事 | 树与配置 | 对照 | 何时 |
|---|---|---|---|---|
| R1 | rebase（W1） | `ppb14`（ppbubble + atrex）+ `UKV_D_EXTRA_ENV=VLLM_V1_PP_DECODE_CADENCE=1` + `UKV_D_NO_EP=1` + `UNIFIED_KV_PEER_FETCH_ROW_ENGINE=candidate` + `CUT` 改 4 + `VLLM_PP_ASYNC_METADATA=0` | q18 `ppbnoep_m3_p64`（335.1 / 57.0 ms / TTFT 23.2 s） | W1 完成后立刻（L1 + AgentX 约 1 h 50 min） |
| R2 | 主机空泡（W2） | `ppb15`（`ppb14` + H 系列）+ 与 R1 相同的配置 | R1 | H 系列本地 A/B 合格后 |

- 两次之前各跑一次 L1（`queue_l1.sh` + `check_l1.sh`；检查项含 cadence 只在 D、P 关异步调度）。
- 模式 2 沿用 334.8 / 336.2（两对机器同配置换机差 0.3%）。只有 R2 与模式 2 的差距 < 3% 时，才在 tj24 上补跑一次模式 2（`native-pp2-store`）和一次 R2 复跑。
- 不做的事：atrex 的 v42 与 3+1 拆分、跨机异步元数据评估、其他配置的重复——不是这两件事的必要条件。

### 4.2 部署到 tj24

1. 所有远端操作走 skill 的 `ssh -p 36022 root@IP`（tj24 两台已引导）。
2. **冻结树部署坑**：本地冻结树里 `vllm/*.so`、`vllm/vllm_flash_attn/{cute,layers,ops,*.so}`、`vllm/third_party/{deep_gemm,fmha_sm100,triton_kernels}`、`vllm/_version.py`、`flash_mla_interface.py` 是指向 `/dockerdata/agentx_repro/trees/headrb1_leakfix/...` 的符号链接，远端断链。部署后用远端 `trees/headrb1_dec1` 的同路径实体替换（md5 已核对一致），再核对 `.py` 汇总哈希（排除 third_party 三个目录）。atrex 合入后 `unified_kv_peer_fetch` 的 `.so` 改用 `ext_atrex` 的新编译版（不要用 `headrb1_fix_ext` 里的旧版）。
3. A 机 tokenizer 的 `trees` 已改名（§2.3），端口 50051/50052/29610/29710/8100/8200 跑前检查空闲。

### 4.3 机器

- tj24 一对 + 本机 128.166（Flash 迭代）就够，不需要新机器。
- 备用：任务 `8b1d89cc…` 的 8 台空闲机（36022 已引导，但 `/dockerdata` 是空的，要分发 Pro 权重、venv、uv Python、aiperf-venv、scripts3m、数据集、tokenizer），以及 128.37 / 27.103（只有 Pro 权重）。只在 tj24 出故障、或 R1 需要和其他运行并行时才用；分发方法见 `pd_dsv4_run/agentx_12node_20261103/setup/fanout_queue.sh` 与 skill reference「环境分发」，cu130 venv 靠 `/usr/local/cuda/compat` 能在 535 驱动上跑（tj24 已实测）。

---

## 5. 正确性与验收

### 5.1 逐 token 等价（每个改主机路径的提交都跑）

```bash
M=$(ls -d /dockerdata/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/ | head -1)
env -u PYTHONPATH PYTHONPATH=$T:${T}_ext HF_HOME=/dockerdata/.cache/huggingface HF_HUB_OFFLINE=1 \
  UNIFIED_KV_CONSERVE_POOL=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_BATCH_INVARIANT=1 VLLM_V1_PP_DECODE_CADENCE=1 \
  CUDA_VISIBLE_DEVICES=0,1 python /dockerdata/ppbubble_val/pp_equiv.py <tag> 2 out.json $M
# 抢占组再加 PPB_MAXLEN=2048 PPB_BLOCKS=140；对照 /dockerdata/ppbubble_val/bi_pp2_phase.json、pre_pp2_phase.json（均 96/96）
```
必须 `VLLM_BATCH_INVARIANT=1`：不开时同一配置两次运行之间也只有 90–93/96 一致（批组成时序依赖），无法判定。
模型参数传本地快照路径（缓存快照缺元数据文件，按仓库名离线加载会被拒）；`VLLM_USE_V2_MODEL_RUNNER=0`（否则自动选 V2，cadence 不生效且捕获报错）。

### 5.2 单测

UKV 相关（REPORT §10 的命令）、`tests/v1/core/test_v1_pp_decode_cadence.py`（`UNIFIED_KV_CONSERVE_POOL=0`）、`tests/distributed/test_comm_ops.py`（本机无 ray：`PYTHONPATH` 加 `/tmp/raystub`，内含 `ray/__init__.py` 定义 `remote = lambda *a, **k: (lambda f: f)`）、内核单测（W1）。

### 5.3 远端

L1 PASS；AgentX `quick.txt` 与 `logs.txt`（`clean=0`）；D 端 worker 名在 no-EP 时不带 `_EP`。

---

## 6. 坑（今天踩过的）

- 远端 `pkill -f` / `pgrep -f` 会匹配执行它的 ssh shell 自己；杀 vLLM 用 `/tmp/killvllm.sh`，杀框架进程按 PID（先 `ps` 取 PID，模式写成 `[r]un_case_3m`）。中止实验：先停 `driver*.sh` / `run_3m.sh`，再 `kill -TERM` `run_case_3m.py` 让它清理两台机器，最后核对两台 GPU 都为 0 MiB。
- 远端后台启动：`ssh … "(setsid nohup bash X.sh > LOG 2>&1 < /dev/null &)"`；**不要**把 `tar -x` 和 `&` 放在同一条 `&&` 链里（后台任务的 stdin 是 /dev/null，tar 读不到数据）。
- 不要编辑正在运行的 bash 脚本（bash 按偏移读）；要改就停掉再起新文件（如 `driver3b.sh`）。
- nsys：`--cuda-graph-trace=node`（`graph` 粒度导入失败）；profiler 每步约 +1 ms 主机开销，会放大主机型空泡，结论要用无 profiler 的 A/B 复核。
- 单次运行不能下结论：Flash 单次波动约 ±1 ms，模式 3 约 ±2%。
- PP1 的接收不能推迟到 prep 之后（§W2 不变量 5）。
- 异步元数据：`tree_frozen13` / `ppb13` 默认开，worktree 默认关；配置表里每个运行都写明 `VLLM_PP_ASYNC_METADATA`。

---

## 7. 交付物

1. `ukv-q2opt-ppbubble` 的分拆提交（W0）、`ukv-ppb-atrex` 分支（W1）、H 系列提交（默认关的开关）。
2. 报告 `pd_dsv4_run/REPORT_m3_host_prep_atrex_<日期>.md`：配置表（每个运行的树、开关、机器对）、模式 2 同机对照、H 系列的本地 A/B 与 nsys 预算前后对比、模式 3 各配置吞吐 / TTFT / ITL / D batch / GPU 利用率、正确性证据。
3. 是否达到“模式 3 > 模式 2 × 1.03”的结论；未达到时给出下一个瓶颈的量化（预计在 P 端 TTFT）。
