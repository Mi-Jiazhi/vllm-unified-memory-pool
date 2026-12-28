# GLM-5.1-FP8 `P = PP2×(DP4+EP4)` 64 卡 `4P4D`（No-MTP 精简版）：TTFT 压降与两级负载均衡实施计划

- **创建 / 修订日期**：2026-11-21（精简为 **双端 No-MTP** 路线，并依据日志定量反证与 `wt-ukv-hg/ukv-hg16-decode-opt` 核查结果修正根因与改造清单）
- **前置基线与报告**：
  - [`REPORT_glm51_ukv_dp4ep4_sync_bq2_4p4d_20261121.md`](REPORT_glm51_ukv_dp4ep4_sync_bq2_4p4d_20261121.md)（`sync_bq=2` 落地并 0 死锁跑通 64 卡 `P128`/`P192`，但遥测暴露出 `10%–18%` 加载空步、FCFS 队头阻塞以及 Pair 内/间两级负载倾斜）
  - [`REPORT_glm51_fixedbs_7arms_nomtp_20261121.md`](REPORT_glm51_fixedbs_7arms_nomtp_20261121.md)（离线 No-MTP 7 路定批实测：`N4` UKV `DP4+EP4, r=0.20` 在 `bs ≥ 16` 全面反超 `N5` HiSparse No-MTP，`bs=24/28/31` 分别净超 **`+16.1% / +16.0% / +23.8%`**，单 D 满载 **`581.9 tok/s` / ITL `53.28 ms`** vs HiSparse 满载 `528.1 tok/s` / `66.28 ms`，4D 理论解码上限 **`2,328 tok/s`**；裸跑 `P8_p_dp4ep4_nomtp` 冷预填充达 **`9,465 tok/s/P`**）
- **开发工作区与部署树**：
  - Git Worktree：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`，当前 `HEAD: 545ca834ba`；**严禁触碰 `/dockerdata/wt-ukv-glm51` 与 `trees/kc1_glm_p16_p10_hk0118`**）
  - 参考历史优化分支：`/dockerdata/wt-ukv-hg`（`ukv-hg16-decode-opt` 分支，commit `052cc4bb39` / `936ff7d4cb` / `935a700d9d`）
  - 集群部署树：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4{,_ext}`
  - 代理与编排脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/{ukv_pair_proxy_rs.py,run_4p4d_glm51_dp4.py}`
  - Python 环境：`/dockerdata/ukv3m/venv_hk0118/bin/python`（`humming-kernels 0.1.18`）
- **统一运行口径（No-MTP 对称配置）**：
  - P 与 D **双端关闭 MTP**（`--no-mtp`），78 层主干天然均匀切分为 **`--pp-partition 39,39`**；
  - 零模型执行器/投机内核改动（不动 `llm_base_proposer.py` / `gpu_model_runner.py` / `core.py` 主循环），vLLM 侧代码改动收敛为仅 **`scheduler.py` ~30 行**；
  - 多生产者 Peer-Fetch 路径默认关闭热页写回（与 `N4` 一致），直接保留 `N4` 的低截距优势。

---

## 1. 深度日志取证与根因修正

通过对前序 64 卡 `P128`/`P192` 全量日志（`pair_h2/prefill_dp0..3_pp{0,1}.log`、`decode_pp0.log`、`requests.jsonl`、`metrics_timeline.jsonl`、`profile_export.jsonl`）做定量核验，先排除一条伪瓶颈，再锁定真正拖慢吞吐的两大类共 6 项根因：

> **已排除的伪瓶颈（Mooncake Export 报告 `3.08 s` 不构成性能瓶颈）**：
> - `pair_h2` 实测 MooncakeStore RDMA 本身极快（`save_put_avg_ms = 1.3–30 ms`、`load_get_avg_ms = 7.9–10.5 ms`），`PP0/PP1` 全部 `961`（`P128`）/ `940`（`P192`）次 `UKV handoff export gate released` 中 **`waited_s > 0.001` 为 `0.0%`**；
> - 开启 `UNIFIED_KV_STORE_SKIP_LOADED_PREFIX=1` 后，稳态下全部并发在途导出合计占用的 `pinned_blocks` 均值仅 **`201–315` 块 = 仅占该 DP 总 KV 容量的 `0.48%–0.75%`**（p90 仅 `0.74%–1.39%`），由 KV 满引发的非加载态空步仅 `1%–4%`。
> - 因此日志中 `Mooncake export done = 3.08 s` 仅是控制面在下一个步边界回收通知的**采样量化效应**，本计划不再将其作为主瓶颈处理。

### 1.1 问题一（P 端真实空步与 TTFT 偏高）：漏配前瞻加载开关 + 原生 FCFS 队头阻塞

1. **根因 1A（`10%–18%` 真实“全员加载空步”——新脚本漏配 DSv4 Pro 第一代前瞻加载套件）**：
   - `pair_h2` 稳态采样中，**`Running == 0 & Waiting > 0` 且所有等待请求均处于 `Deferred`（`WAITING_FOR_REMOTE_KVS`）态**的占比高达 **`9.3%–18.0%`**（`dp0: 12.8%`, `dp1: 18.0%`, `dp2: 13.9%`, `dp3: 9.3%`）。明明请求在手且 MooncakeStore `load_get` 仅需 `~10 ms`，DP 副本却在请求交接缝隙被迫空跑 State B（0 计算 token，走 `_dummy_run`）。
   - 核查 `/dockerdata/wt-ukv-hg`（`ukv-hg16-decode-opt`）commit `052cc4bb39` 与 `936ff7d4cb` 确认：完整的第一代“调度期前瞻预取 + 带外加载下发 + 晚轮询 + 多线程接收”代码**早已内置在 `wt-ukv-glm51-dp4`**，但新写的 `run_4p4d_glm51_dp4.py` 漏配了旧版 GLM-5.1 / DSv4 Pro 生产脚本（`common_mtp_burst_glm51_dg.env` / `p4route.env`）中的全套 7 个关键环境变量：
     - `UNIFIED_KV_LOAD_LOOKAHEAD_STEPS`（默认 `0` 关，应为 `4`）
     - `UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE`（默认 `False` 关，应为 `1`）
     - `UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS`（默认 `4096` 偏大，应为 `1024`）
     - `UNIFIED_KV_LATE_RECV_POLL`（默认 `False` 关，应为 `1`）
     - `UNIFIED_KV_STORE_LOOKUP_PREFETCH`（默认 `False` 关，应为 `1`）
     - `VLLM_MOONCAKE_LOAD_RECV_THREADS`（默认 `1` 单线程，应为 `4`）
     - `UNIFIED_KV_POST_DISPATCH`（默认空，应为 `promote_keys,restore_keys,frees`）
2. **根因 1B（原生 FCFS 导致 1-chunk 缓存命中续轮被重尾冷请求队头阻塞）**：
   - 原生 vLLM `SchedulingPolicy`（`request_queue.py:13-17`）仅支持 `FCFS` 与静态 `PRIORITY`，且默认 `long_prefill_token_threshold=0`（`scheduler.py:821-828`）允许一条运行中的 `150K` 冷请求连续 38 步独占整步 `token_budget`；
   - 稳态下外部前缀命中率达 `88%`，未命中待算 token 中位数仅 **`1,344` tokens（理论 1 步完工）**，却有 **`24.0%`（`181/755` 条）在 P 侧滞留超过 `25 s`（最长达 `66.5 s`）**，将 `[0K, 20K)` 短请求 TTFT p50 拉高到 `15.52 s` 并直接饿瘦下游 D 端并发。

### 1.2 问题二（两级负载倾斜）：Pair 内 4-DP `37%–46%` + Pair 间 D KV `30%–56%`

- **为何原生 vLLM DP 负载均衡未解决此问题**：
  1. 当前 4 个 DP 副本以 External LB 模式（`--data-parallel-size 4 --data-parallel-size-local 1`，独立端口 `8100..8103`）启动，`DPCoordinator`（`core.py:1288-1295`）仅负责波次起停同步，请求路由权完全在外层代理 `ukv_pair_proxy_rs.py`；
  2. 即便启用原生内部 DP LB（`DPLBAsyncMPClient.get_core_engine_for_request`，`core_client.py:1455-1460`），其打分仅为 `waiting * 4 + running`——在 UKV 架构下，请求交接给 D 后立即从 P 的 `running/waiting` 队列消失，但其 100% prompt KV 仍通过同机 NVLink 锁在原 DP 副本显存中数十秒，原生 LB 完全“显存盲”，且无法跨 4 个独立 Pair 均衡 D 端显存。
- **外层代理 `ukv_pair_proxy_rs.py` 与启动脚本的 4 处具体缺陷**：

| 缺陷编号 | 精确代码位置 | 实测现象 | 根因机制 |
| :---: | :--- | :--- | :--- |
| **LB-1** | `ukv_pair_proxy_rs.py:340-350, 1244-1248` | **Pair 内 4-DP `P_kv` 极差均值 `37.2%–46.0%`**（单 DP 顶到 `96–98%`，同 Pair 旁 DP 仅 `40–55%`） | 交接后清零 `prefill_inflight_tokens[p_idx]`、仅计入 Pair 级 `decode_inflight_tokens[d_i]`，丢失了每个解码中请求的 KV 锁在 `dp0..3` 哪张卡上的归属账本。 |
| **LB-2** | `run_4p4d_glm51_dp4.py:544`<br>`ukv_pair_proxy_rs.py:345-347` | **Pair 间 `D_kv` max-min 极差均值 `29.6%`（p90 `51.1%`）/ `37.8%`（p90 `55.9%`）** | `--decode-token-soft-cap 5000000` 远高于物理显存拐点，全程 0 次触发（死代码）。No-MTP 下 `N4` 实测 `bs=28 × 72K ≈ 2.02M` 即达 `D_kv = 84.4%`、`bs=31` 触顶 `97.2%`。 |
| **LB-3** | `ukv_pair_proxy_rs.py:342-350` | 突发期多条大请求灌进同一 Pair，随后该 Pair 的 D 瞬间顶到 `94%` 而邻 Pair 仅 `40%` | `_cost(i)` 仅加单个 DP 的 `prefill_inflight_tokens[i]`，忽略了同 Pair 其余 3 个 DP 正在预填充、即将同时涌入同一个 `d_i` 的在途承诺流量。 |
| **LB-4** | `ukv_pair_proxy_rs.py` 整体 | 开环估算漂移（字符估 token 误差、输出长度波动、局部排队不可见） | 缺少基于服务端 `/metrics` 实时 `kv_cache_usage_perc` 与 `num_requests_waiting` 的闭环背压。 |

> 结合 `REPORT_glm51_fixedbs_7arms_nomtp_20261121.md`，No-MTP 下 UKV 必须在 **`bs ≥ 16`（甜点 `22–28 条/D`）** 才能充分释放对 HiSparse 的 **`+16% ~ +24%`** NVLink 带宽优势，因此消除上述两级倾斜是 No-MTP 冲刺 `2,000+ tok/s` 的核心杠杆。

---

## 2. 精简改造清单（零 MTP 改动，仅 ~30 行引擎调度代码 + 代理/脚本）

### Workstream 1：代理层两级精确账本 + `/metrics` 闭环背压（`ukv_pair_proxy_rs.py` + `run_4p4d_glm51_dp4.py`）

1. **Per-DP 解码持驻账本 `dp_decode_held_tokens[p_idx]`**：
   - 在 `ukv_pair_proxy_rs.py` 的 `lifespan()` 与 `_ensure_ledger_state()` 中初始化 `app.state.dp_decode_held_tokens = [0] * len(prefill)`；
   - 在 P → D 交接点（line 1244）：`dp_decode_held_tokens[route[0]] += ctx_tokens`（与 `decode_inflight_tokens[route[1]]` 同步增减，并在 `_resumable_stream` 的 `new_ctx` 增长、抢占重提切路由及 `finally` 退出路径上严格配对守恒）；
   - 单 DP 总持驻 KV 承诺量：
     \[
     \text{dp\_kv\_committed}[i] = \text{prefill\_inflight\_tokens}[i] + \text{dp\_decode\_held\_tokens}[i]
     \]
2. **Pair 级承诺解码总量**：
   \[
   \text{pair\_d\_committed}[d] = \text{decode\_inflight\_tokens}[d] + \sum_{j = 4d}^{4d+3} \text{prefill\_inflight\_tokens}[j]
   \]
3. **No-MTP 物理拐点软上限校准**（对齐 `N4` 实测与 `39,39 + u=0.94` 容量）：
   - `--decode-token-soft-cap`：由死值 `5_000_000` 校准为 **`2_050_000`**（对齐 `N4` `bs=28 × 72K ≈ 2.02M` 时 `D_kv = 84.4%`，预留 `~15%` 缓冲）；
   - 新增 `--dp-kv-token-soft-cap`：默认 **`620_000`**（No-MTP `39,39 + u=0.94` 下单 DP 去重容量约 `~800K tokens`，`620K` 对应 `~78%` 防顶墙阈值）；
   - `--handoff-inflight-soft-cap`：默认 **`10`**。
4. **轻量异步 `/metrics` 闭环遥测协程**（`--metrics-poll-interval`, 默认 `0.5 s`；设为 `0` 关闭做纯账本 A/B）：
   - 后台协程每 `0.5 s` 并发 `GET /metrics`（单次超时 `0.4 s`）刷新 `16 P + 4 D` 的 `live_p_kv[i]`、`live_p_wait[i]`、`live_d_kv[d]`、`live_d_wait[d]`（超时保留旧值、超过 `5 s` 过期忽略，绝不阻塞请求路径）；
   - 升级 `_token_aware_pair(app)` 代价函数：
     ```python
     def _cost(i: int) -> tuple[float, float, int]:
         d_i = _decoder_for_prefiller(i)
         k = max(1, global_args.prefillers_per_decoder)
         p_tok = app.state.prefill_inflight_tokens[i]
         dp_held = app.state.dp_decode_held_tokens[i]
         dp_committed = p_tok + dp_held
         pair_p_tok = sum(app.state.prefill_inflight_tokens[d_i * k : (d_i + 1) * k])
         pair_d_committed = (
             app.state.decode_inflight_tokens[d_i] + pair_p_tok
             if global_args.pair_decode
             else 0
         )
         h_req = app.state.handoff_inflight_reqs[d_i] if global_args.pair_decode else 0

         gate = 0.0
         if d_cap > 0 and pair_d_committed > d_cap:
             gate += 10_000_000.0 + 8.0 * (pair_d_committed - d_cap)
         if h_cap > 0 and h_req >= h_cap:
             gate += 10_000_000.0 + 2_000_000.0 * (h_req - h_cap + 1)
         if dp_cap > 0 and dp_committed > dp_cap:
             gate += 15_000_000.0 + 16.0 * (dp_committed - dp_cap)

         live_pen = 0.0
         p_kv = app.state.live_p_kv[i]
         d_kv = app.state.live_d_kv[d_i] if global_args.pair_decode else 0.0
         if p_kv > 0.78:
             live_pen += 20_000_000.0 * ((p_kv - 0.78) / 0.15) ** 2
         if d_kv > 0.80:
             live_pen += 20_000_000.0 * ((d_kv - 0.80) / 0.15) ** 2
         live_pen += 200_000.0 * app.state.live_p_wait[i]

         base = pair_d_committed + 2.0 * dp_held + w_p * p_tok + live_pen + gate
         return (base, dp_committed, (i - start) % n)
     ```
5. **更新 `run_4p4d_glm51_dp4.py`**：
   - 透传 `--decode-token-soft-cap`、`--dp-kv-token-soft-cap`、`--handoff-inflight-soft-cap`、`--metrics-poll-interval` 至代理；
   - 新增 `--producer-sjf`（默认 `1`，导出 `UNIFIED_KV_PRODUCER_SJF=1`），默认采用 No-MTP 对称配置 `--no-mtp --pp-partition 39,39`。

---

### Workstream 2：消除 `10%–18%` 加载空步 + P 端反队头阻塞调度

#### 2A. 零代码改动：补齐 DSv4 Pro 第一代前瞻加载与异步接收套件（`run_4p4d_glm51_dp4.py` & `verify_dp4_sync_bq2_h4.py`）
在 P 端启动命令中显式补齐此前漏配的全套 7 个环境变量（代码已在 `wt-ukv-glm51-dp4` 中完整就绪，来自 `052cc4bb39` 与 `936ff7d4cb`）：
```bash
UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4
UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1
UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=1024
UNIFIED_KV_LATE_RECV_POLL=1
UNIFIED_KV_STORE_LOOKUP_PREFETCH=1
VLLM_MOONCAKE_LOAD_RECV_THREADS=4
UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees
```
- **预期效果**：在当前请求计算期间，调度器提前越过冷请求向后扫描并为后续缓存命中请求经 `CMD_STORE_LOADS` 带外发起 4 线程并发 RDMA 预取，叠加 `UNIFIED_KV_LATE_RECV_POLL=1` 步末捞取刚完成的加载，直接将 `Running=0 & Waiting>0 (all Deferred)` 的空步占比从 **`10%–18%` 压至 `< 2%–3%`**。

#### 2B. 轻量代码改动（~30 行）：P 端带老化“短未命中优先（SRPT / SJF）”防队头阻塞调度
- **锚点**：`/dockerdata/wt-ukv-glm51-dp4/vllm/v1/core/sched/scheduler.py`
- **开关**：`UNIFIED_KV_PRODUCER_SJF=1`（默认 `"0"` 保持上游行为，显式开启做 A/B，仅 `is_kv_producer` 生效）与老化速率 `UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S`（默认 `4096.0`）。
- **逻辑**：
  1. 在 `schedule()` 调度 `self.waiting` 前，对其中已完成外部前缀查找且非 `WAITING_FOR_REMOTE_KVS` 的就绪请求，按动态有效剩余待算量重排：
     \[
     \text{eff\_rem}(r) = \max(0,\; r.\text{num\_prompt\_tokens} - r.\text{num\_computed\_tokens}) - \alpha \cdot (t_{\text{now}} - r.\text{arrival\_time})
     \]
     其中 \(\alpha = 4096\text{ tok/s}\) 确保一条 `120K` 冷请求等待 `~30 s` 后即自动升至最高优先级，杜绝饥饿；
  2. 在 `self.running` 分配本步 chunked prefill `token_budget` 时，同样按 \(\text{eff\_rem}(r)\) 升序优先喂满即将收尾的短剩余请求，避免 1 条 `150K` 运行中冷请求连续霸占 `38` 步预算；
  3. **锁步安全性**：仅改变单 DP 副本本地 `schedule()` 选请求次序，不触碰 `step_with_dp_pp_sync_batch_queue()` 的微批队列协议，零死锁风险。

#### 2C. 条件触发备选（仅当 2A 后加载空步仍 `> 3%` 时启用）：步中 OOB 轮询泛化
- 参考 `/dockerdata/wt-ukv-hg`（`ukv-hg16-decode-opt`）commit `935a700d9d`（`hg18`）中的 `EngineCore._wait_model_future_with_oob_imports()`（`core.py:714-759`），将等待 GPU `future.result()` 期间的 `1 ms` 周期 `input_queue` 吸收与带外加载派发逻辑，从 5P3D `ukv_import` 泛化至普通 `MooncakeStore` 的 `CMD_STORE_LOADS`；
- **执行门禁**：默认**不实施**以保持代码最小化；仅当 Step 2 / Step 3 观测到补齐 2A 的 7 个环境变量后，`Running=0 & Waiting>0 (all Deferred)` 占比仍高于 `3%` 时再作为增量补丁接入。

---

## 3. 四阶段并行验证与验收门禁（128 卡零空转总排程，约 105 分钟全量完工）

```text
时间轴 ──►  [0 ~ 45 min]                                        [45 ~ 57 min]          [57 ~ 105 min]
───────────────────────────────────────────────────────────────────────────────────────────────────────────────
Cluster 1   Phase 0A: HiSparse No-MTP A8p2 P128 (64 卡)         空闲 / 就绪校验        Step 3B: UKV No-MTP P192 (64 卡)
(g1..g4)    (头节点 28.12.27.89, GROUP_S)                                              (proxy :8301, master 27.89)

Cluster 2   Phase 0B: HiSparse No-MTP A8p2 P192 (64 卡)         Step 2: 16卡×3路       Step 3A: UKV No-MTP P128 (64 卡)
(h1..h4)    (头节点 28.12.25.175, GROUP_H2)                     Gate B (h1/h2/h4)      (proxy :8300, master 25.175)

开发机 CPU  Step 1: 改代码 (Workstream 1+2) + 单测 + 同步隔离的 trees/kc1_glm_p16_dp4{,_ext} 至全部 16 节点
(128.166)   (与 HiSparse 使用的 trees/hisparse_pp_pull 完全物理隔离，零干扰)
```

---

### Phase 0（新 Session 首动，与 Step 1 完全重叠）：128 卡并行补齐 HiSparse No-MTP `P128` ∥ `P192` 64 卡基线（约 45 分钟）

> **前置已核实**：全部 16 节点均已预装 `/dockerdata/.vllm_hisparse/bin/python`、`/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull` 与 `/dockerdata/hisparse_run`，头节点 `28.12.27.89`（Cluster 1）与 `28.12.25.175`（Cluster 2）均具备 `aiperf-venv`。

1. **隔离实验目录准备**：
   - 将 Cluster 1 已有参考脚本目录 `28.12.27.89:/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_20261120/` 同步至 Cluster 2 头节点 `28.12.25.175:/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_20261120/`（`common12n.env` 内已内置 `GROUP_S_HOSTS` 与 `GROUP_H2_HOSTS` 两组 8 节点定义）。
2. **派生两份 No-MTP 启动脚本**（严格基于 `run_glm51_hisparse_4p4d_a8p2_humming_p128.sh`，仅修改 3 处对称参数：`MAIN_SPEC_METHOD=none`、删除 `MAIN_SPEC_K=2`、`MAIN_P_EXTRA_ENV="VLLM_PP_LAYER_PARTITION=39,39 VLLM_KV_CACHE_LAYOUT=BLHNC"`；其余保持 `MAIN_D_HISPARSE=1`, `MAIN_D_HISPARSE_GIB=256`, `MAIN_D_GPU_MEM_UTIL=0.93`, `MAIN_P_GPU_MEM_UTIL=0.90`, `MAIN_D_WATERMARK=0.05`, `MAIN_D_STORE_ROLE=none`, `AGX_STORE_POOL=1800GB`, `STORE_LEASE_TTL=60000`, `AGX_BURST_PHASE_STARTS=1`, `RUN_LAYOUT=A8p2`）：
   - **Phase 0A（Cluster 1 `GROUP_S`, 头节点 `28.12.27.89`）**：
     - 脚本：`run_glm51_hisparse_4p4d_a8p2_nomtp_p128.sh`
     - 目录：`RUN_DIR=/dockerdata/ukv3m/agentx_repro/runs12n/glm51_hisparse_4p4d_A8p2_nomtp_humming_u93_wm05_nostore_p128_20261122`
     - 标签：`RUN_LABEL=glm51_4p4d_A8p2_hs_nomtp_hum_u93_wm05_nostore_nixl`
     - 命令：`exec bash "$SC/run_group.sh" S "$RUN_DIR" 128:1800 -- "$SMOKE_HOOK"`
     - 后台拉起：`(setsid nohup bash .../run_glm51_hisparse_4p4d_a8p2_nomtp_p128.sh > "$RUN_DIR/driver.log" 2>&1 < /dev/null &)`
   - **Phase 0B（Cluster 2 `GROUP_H2`, 头节点 `28.12.25.175`）**：
     - 脚本：`run_glm51_hisparse_4p4d_a8p2_nomtp_p192.sh`
     - 目录：`RUN_DIR=/dockerdata/ukv3m/agentx_repro/runs12n/glm51_hisparse_4p4d_A8p2_nomtp_humming_u93_wm05_nostore_p192_20261122`
     - 标签：`RUN_LABEL=glm51_4p4d_A8p2_hs_nomtp_hum_u93_wm05_nostore_nixl`
     - 命令：`exec bash "$SC/run_group.sh" H2 "$RUN_DIR" 192:1800 -- "$SMOKE_HOOK"`
     - 后台拉起：`(setsid nohup bash .../run_glm51_hisparse_4p4d_a8p2_nomtp_p192.sh > "$RUN_DIR/driver.log" 2>&1 < /dev/null &)`
3. **Phase 0 监控与收尾门禁**：
   - 启动后 5 分钟检查两路 `orchestrator.log` 确认 `smoke_3m.py` 通过并进入 AIPerf Warmup / Profiling；
   - 两路完成后，确认全部 16 节点 `nvidia-smi --query-compute-apps=pid` 归零（否则用 `/tmp/killvllm.sh` 清理），并提取 `[900, 1800)s` 稳态输出吞吐、TTFT、ITL、D/P KV 水位、HiSparse 命中率与 8 卡 H2D 带宽，作为 Step 3 UKV No-MTP `P128` ∥ `P192` 的严格同口径对照基线。

### Step 1：UKV 代码改造、纯 Python 单测与 16 节点树同步（与 Phase 0 完全并行，约 15–20 分钟）
在 Phase 0 跑满 128 卡的同时，立刻在开发机 `28.12.128.166` 完成全部编码、单测与部署树分发：
1. 完成 **Workstream 1**（`ukv_pair_proxy_rs.py` 两级精确账本 + `/metrics` 闭环背压、`run_4p4d_glm51_dp4.py` 透传与 No-MTP 默认参数）与 **Workstream 2**（2A 的 7 个前瞻环境变量 + 2B `scheduler.py` 带老化 SJF ~30 行），并在 `/dockerdata/wt-ukv-glm51-dp4` 提交 git commit（过 `ruff` 检查）。
2. 新增 `/dockerdata/wt-ukv-glm51-dp4/tests/v1/engine/test_ukv_pair_proxy_dp4_lb.py`：
   - 覆盖 `dp_decode_held_tokens[p_idx]` 在正常完成、流异常、抢占重提切路由三种路径下严格归零；
   - 覆盖单 DP 高持驻（`> 620K` 或 `live_p_kv = 0.90`）时 100% 避开该 DP 并转投同 Pair 空闲 DP；
   - 覆盖突发 4 条大请求进入 Pair 0 预填充时，`pair_d_committed[0]` 立刻抬升并将后续请求分流至 Pair 1..3；
   - 覆盖 `/metrics` 超时/失败时优雅退化至纯账本路由。
3. 扩展 `/dockerdata/wt-ukv-glm51-dp4/tests/v1/engine/test_dp_pp_sync_batch_queue.py`：
   - 覆盖 `UNIFIED_KV_PRODUCER_SJF=1` 下 `1K` 缓存命中续轮超越 `150K` 冷请求先调度，以及老化因子触发后冷请求必获调度（无饥饿）；
   - 确认 `UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4` + `PAST_COMPUTE=1` 与 `step_with_dp_pp_sync_batch_queue()` 锁步兼容。
4. 运行单测：
   ```bash
   PYTHONPATH=/dockerdata/wt-ukv-glm51-dp4 /dockerdata/ukv3m/venv_hk0118/bin/python -m pytest \
     /dockerdata/wt-ukv-glm51-dp4/tests/v1/engine/test_dp_pp_sync_batch_queue.py \
     /dockerdata/wt-ukv-glm51-dp4/tests/v1/engine/test_ukv_pair_proxy_dp4_lb.py -v
   ```
5. **趁 Phase 0 运行期间提前完成 16 节点 UKV 部署树同步**（因 HiSparse 运行在 `trees/hisparse_pp_pull`，同步 `trees/kc1_glm_p16_dp4{,_ext}` 零冲突）：
   - 同步改动文件至 Cluster 2 8 节点的 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4`；
   - 并行 `rsync` 整套 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4{,_ext}`（及 `diag_smcut`、`scripts3m`）至 Cluster 1 8 节点，并做全 16 节点核心 `.py` / `.so` MD5 一致性校验。

### Step 2：16 卡 3 路并行实机 Gate B 验收与分块消融（待 Phase 0B 完成后在 Cluster 2 执行，约 12 分钟）
将改动同步并 MD5 校验至 Cluster 2 全部 8 节点后，在 `h1 / h2 / h4` 并行运行 3 组 No-MTP (`39,39`, `u=0.94`, `sync_bq=1`, 均带 2A 全套 7 个前瞻环境变量) 16 卡验证（在 `verify_dp4_sync_bq2_h4.py` 增加 `--no-mtp` 与 **Test 6：并发 `4×128K` 冷请求 + `8×2K` 续轮反队头阻塞 + 连续 MooncakeStore 缓存命中加载空步率压测**）：
- **Arm 1 (`h4`)**：`No-MTP + 39,39 + c4k + SJF=0`（FCFS + 2A 前瞻对照组）；
- **Arm 2 (`h1`)**：`No-MTP + 39,39 + c4k + SJF=1`（主线候选）；
- **Arm 3 (`h2`)**：`No-MTP + 39,39 + c8k + SJF=1`（验证 No-MTP 腾出显存后 `c8k` 的容量与冷预填充吞吐表现）。
- **Gate B 量化验收判据**：
  - 0 死锁、0 错误，4 DP 短问答 `4/4` + 并发 `10K` 针召回 `4/4` PASS；
  - 单 P 满载 `16×64K` 冷预填充达到 **`7,500–8,500+ tok/s/P`**（相对 MTP `c4k` 的 `5,879 tok/s/P` 净提速 **`+30% ~ +45%`**）；
  - Test 6 中 `2K` 短续轮在 `128K` 冷请求干扰下的 TTFT p50 相对 FCFS 对照组缩短 **`>= 50%`**，且缓存命中连续加载期间 `Running=0 & Waiting>0 (Deferred)` 空步占比 **`< 3%`**。

### Step 3：128 卡双集群并行 `4P4D` No-MTP AgentX 正式压测（`P128` ∥ `P192`，共约 45 分钟）

利用当前全部 128 张空闲 H20-3e GPU（同构环境，可直接并行对比、无需交叉复测），将 **Run 1 (`P128`)** 与 **Run 2 (`P192`)** 设为**同步并行执行**，将 Step 3 总耗时由 `~90 分钟` 压缩至 `~45 分钟`：

#### 3.0 128 卡前置分发与端口隔离清单
- **集群部署树同步（16 节点全量对齐 + MD5 校验）**：
  - **Cluster 2 (`h1..h4`, 64 卡)**：同步改动文件至 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4`；
  - **Cluster 1 (`g1..g4`, 64 卡)**：已核实 8 节点均空闲且已备齐 `venv_hk0118`，首次并行 `rsync` 整套 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4{,_ext}`（及 `diag_smcut`、`scripts3m`）至全部 8 节点，并校验核心 `.py` / `.so` MD5 与 Cluster 2 完全一致。
- **零冲突隔离配置**（双驱动进程同驻控制机 `28.12.128.166`）：

| 并行任务 | 分配集群（64 卡 / 8 节点） | 4 对 Pair 主机映射（`host_a` = PP0, `host_b` = PP1） | 独立 Mooncake Master | 独立 Front Proxy 端口 | 并发与运行目录 Tag |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Run 1 (`P128`)** | **Cluster 2** (`h1..h4`) | `h1`: `28.12.25.175` + `28.12.25.81`<br>`h2`: `28.12.128.166` + `28.12.131.87`<br>`h3`: `28.12.25.88` + `28.12.130.121`<br>`h4`: `28.12.129.189` + `28.12.24.101` | `28.12.25.175:50061` | **`8300`** | `--parallel 128`<br>`..._nomtp_ttft_lb_p128_20261121` |
| **Run 2 (`P192`)** | **Cluster 1** (`g1..g4`) | `g1`: `28.12.27.89` + `28.12.130.156`<br>`g2`: `28.12.25.24` + `28.12.131.237`<br>`g3`: `28.12.131.123` + `28.12.24.176`<br>`g4`: `28.12.129.138` + `28.12.26.16` | `28.12.27.89:50061` | **`8301`** | `--parallel 192`<br>`..._nomtp_ttft_lb_p192_20261121` |

#### 3.1 统一压测口径与验收目标
选取 Gate B 胜出分块尺寸（`c4k` 或 `c8k`），两路并行任务严格对齐 `BASELINE_NIXL_SPEC_glm51_20261120.md` 口径（`duration=1800s`, `grace=600s`, `seed=42`, `max-context-length=200000`, `--burst-phase-starts`, **`--no-mtp`**, `--pp-partition 39,39`, `r=0.20`, `u=0.94`, `sync_bq=1`, 2A 全套 7 个前瞻开关, `SJF=1`, `--decode-token-soft-cap 2050000`, `--dp-kv-token-soft-cap 620000`, `--metrics-poll-interval 0.5`）：
1. **Run 1（Cluster 2 `h1..h4`，`P128` 正式压测，与 Run 2 同步启动）**：
   - Warmup 144 条耗时压至 **`< 420–480 s`**（在线冷预填充 `~7,000+ tok/s/P`）；
   - `pair_h2` 稳态 `Running=0 & Waiting>0 (Deferred)` 加载空步占比从 `10%–18%` 降至 **`< 3%`**；
   - Pair 内 4-DP `P_kv` 极差 **`< 15%`**，Pair 间 `D_kv` 极差 **`< 15%`**；
   - 稳态 `[900, 1800)s` **TTFT p50 压至 `< 8–10 s`**，4D 并发 **`80–95` 条（`20–24 条/D`）**，服务端 4D 稳态输出冲至 **`1,800–2,000+ tok/s`**，ITL **`~46–49 ms`**，`0` 错误、`0` 抢占。
2. **Run 2（Cluster 1 `g1..g4`，`P192` 冲高验证，与 Run 1 同步启动）**：
   - 通过 `--pairs g1:28.12.27.89:28.12.130.156 g2:28.12.25.24:28.12.131.237 g3:28.12.131.123:28.12.24.176 g4:28.12.129.138:28.12.26.16 --front-port 8301` 独立启动；
   - 在两级闭环负载均衡下将 4 台 D 均匀托举至 `N4` 黄金高批区（**`24–28 条/D`**，总并发 **`96–112` 条**），冲刺稳态 `[900, 1800)s` 服务端 4D 输出 **`2,000–2,200+ tok/s`**（逼近 `N4` 离线满载 `2,328 tok/s` 且 ITL `< 54 ms`，较 `N5` HiSparse No-MTP 同批低 `10–14 ms`），`0` 错误、`0` 抢占。
3. **产出最终 4 路正面对比报告**：`pd_dsv4_run/REPORT_glm51_ukv_dp4ep4_nomtp_vs_hisparse_4p4d_20261122.md`（完整正面对比 **UKV No-MTP `P128` / `P192`** vs **HiSparse No-MTP `P128` / `P192`**，涵盖稳态吞吐、TTFT、ITL、P/D KV 极差与加载空步率）。

---

## 4. 风险预案与安全红线

| 风险点 | 触发判据 | 快速回退 / 处置方案 |
| :--- | :--- | :--- |
| **风险 1**：前瞻预取导致单 DP 在高水位下过度预占显存 | `UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4` 下单 DP 出现 KV 阻塞或抢占 | 将 `UNIFIED_KV_LOAD_LOOKAHEAD_STEPS` 降至 `2`，或将 `UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS` 从 `1024` 回调至 `2048`。 |
| **风险 2**：补齐 2A 后加载空步率仍 `> 3%` | Step 2/3 中稳态 `Running=0 & Waiting>0 (Deferred)` 仍偏高 | 启用备选 **2C**：参考 `ukv-hg16-decode-opt` commit `935a700d9d`，将 `_wait_model_future_with_oob_imports` 步中 `1 ms` 轮询泛化到 `CMD_STORE_LOADS`。 |
| **风险 3**：SJF 导致极端长尾冷请求 TTFT p99 过高 | Gate B Test 6 或 `P128` 中 p99 TTFT 明显恶化 | 调大老化速率 `UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S=8192`，或仅排序 `waiting` 队列、保持 `running` 公平分片（`UNIFIED_KV_PRODUCER_SJF_RUNNING=0`）。 |
| **风险 4**：代理 `/metrics` 轮询引起事件循环抖动 | `front_proxy` CPU 过高或抓取超时频发 | 调大 `--metrics-poll-interval 1.0` 或置 `0` 退化为纯两级精确账本（仍保留 `dp_decode_held_tokens` + `pair_d_committed` + `2.05M / 620K` 软上限）。 |
| **隔离红线** | 任何时候 | 仅改动 `/dockerdata/wt-ukv-glm51-dp4`、`trees/kc1_glm_p16_dp4`、`ukv_pair_proxy_rs.py`、`run_4p4d_glm51_dp4.py`；严禁触碰 `/dockerdata/wt-ukv-glm51` 与 `trees/kc1_glm_p16_p10_hk0118`；清理统一用 `/tmp/killvllm.sh`。 |
