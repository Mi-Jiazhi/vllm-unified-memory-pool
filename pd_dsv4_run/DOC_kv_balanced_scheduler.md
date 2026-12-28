# KV-Balanced Scheduler 技术文档

> **适用场景**：面向非对称 Prefill–Decode（PD）分离式长上下文推理集群（部分 Prefill 实例与 Decode 实例通过高带宽互联共享 HBM 以承载冷 KV，另有独立 Prefill 实例提供无解码占用负担的算力与缓冲）的在线请求路由、准入控制与跨节点导入绑定调度器。

---

## 第一部分：宏观系统原理

### 1.1 问题本质：非对称共享显存拓扑下的双重张力

在长上下文多轮对话（例如 512K 上下文）的 PD 分离式推理架构中，当部分 Prefill 节点与 Decode 节点配对并共享显存池（由配对 Prefill 节点的 HBM 持久化保留 Decode 所需的冷 KV 页）时，集群中的 Prefill 节点天然呈现**异构的非对称内存状态**：

- **共享显存 Prefill 实例（HBM-Sharing Instance）**：与 Decode 实例强绑定，既要处理新请求的 Prefill，又要长期滞留正在解码会话的冷 KV；本地具备零拷贝 HBM 前缀缓存（L1）命中优势，且直跑完成后可直接零导入开销进入配对 Decode，但可用瞬时显存余量随解码并发剧烈波动。
- **独立 Prefill 实例（Standalone Prefill Instance）**：不承载配对解码的冷 KV，HBM 余量充裕；但完成计算后必须将生成的冷 KV 通过网络导出/导入到某个共享显存 Prefill 实例，才能由其配对 Decode 节点继续解码。

当单个长上下文请求即可占用单个 Prefill rank 35%–50% 的 KV 池、且前缀块需在异步加载前原子分配时，传统的两类极端调度策略均会失效：

1. **显存无感知的默认均衡/粘性路由**：仅按在途请求数或会话粘性路由，会持续将长请求派发到已被解码冷 KV 占满的共享显存 rank 上，导致单步块级需求突破 100% 物理显存上限，引发持续的**硬阻塞（Hard Stall）**（零运行请求、队列堆积、前缀缓存分配失败后高频空转重试）与长尾 TTFT 劣化。
2. **无条件激进卸载（Aggressive Offload）**：将绝大多数高复用请求一律推向独立 Prefill 实例，虽然压低了共享显存侧的瞬时峰值，却破坏了共享显存侧的本地 L1 前缀命中、把独立 Prefill 节点打成计算与导出租约瓶颈，并将排队转移至独立侧与代理层；同时，因为独立侧产出的冷 KV 仍需回流落地到共享显存侧，全集群总等待并未净下降，紧凑 SLA 下的有效吞吐反而劣化。

### 1.2 核心设计原则

**KV-Balanced Scheduler** 通过五个相互耦合的控制机制解决上述矛盾，在不牺牲共享显存有效利用率的前提下消除超卖与硬阻塞：

1. **闭环显存余量准入（Closed-Loop Memory-Headroom Admission）**
   将底层执行引擎高频上报的实时显存占用与等待队列遥测，与调度器本地维护的“在途未落账显存阴影计数”相加，构造**有效显存占用率**估计；在派发前校验“有效占用 + 当前请求需求”是否落在物理显存安全包络内，并严格避免在同一共享显存 rank 上堆叠并发直跑请求。
2. **局部性优先的分层溢出（Locality-Preserving Hierarchical Spillover）**
   优先保障无排队、显存余量充足的共享显存 rank 执行直跑（优先会话粘性以保 L1 命中，其次低占用空闲 rank 以免除二次导入开销）；当共享显存 rank 超过本地安全警戒线或处于忙碌状态时，结合多轮上下文的**前缀/增量尾长比（reuse ratio）**，优先将高前缀复用请求平滑溢出到独立 Prefill 实例，形成“低载直跑保局部性、高压溢出防拥塞”的动态平衡。
3. **两阶段延迟落地绑定（Deferred Landing-Strip Probe for Remote Imports）**
   溢出到独立 Prefill 实例的请求，在派发计算阶段**不提前锁死**目标接收 rank；待独立侧 Prefill 完成后，调度器进入有界超时的事件驱动探测，实时监听所有共享显存 rank 的遥测更新与在途释放事件，将 0-token 冷 KV 导入动态绑定到**当前最先具备足够空闲物理块**的共享显存 rank，并预留运行期安全余量与原子阴影配额，避免导入落地本身引发二次阻塞。
4. **独立生产侧有界租约背压（Bounded-Lease Producer Backpressure）**
   在独立 Prefill 实例上，对尚未被接收端确认落地的导出租约实施并发数与总 token 数双重上限控制，并将“计算占用（Compute）”与“导出租约占用（Export Lease）”解耦记账——计算完成后立即释放算力配额，待接收端完成导入后再释放租约配额，防止独立侧因下游积压而发生显存死锁。
5. **会话自适应的尾长校准与透明回退（Turn-Calibrated Tail Estimation & Fail-Safe Redirect）**
   利用同一会话上一轮实际 token 数动态校准字符/token 换算比例，精准区分已缓存前缀与新增未缓存尾长以计算复用比与计算负载；若共享显存 rank 在极端瞬态竞争下于引擎侧触发准入拒绝，调度器透明回收计数并将请求无缝重定向至独立 Prefill 路径重试。

---

## 第二部分：代码实现与仓库映射

### 2.1 核心模块与文件路径

| 层次 | 文件路径 | 职责 |
| :--- | :--- | :--- |
| 代理层调度器（核心） | `/dockerdata/ukv3m/agentx_repro/scripts3m/ukv_pair_proxy_leash.py` | 实现 `--leash-policy kv_bal` 路由决策、闭环遥测轮询、独立侧租约门控、导入落地探测与 3-leg 执行编排 |
| 集群实验启动脚本 | `/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_3p2d_mistral4_leash.py` | 拉起 40-GPU `3P2D` 拓扑（2 组 HBM-sharing PD 对 + 1 组 standalone P）、MooncakeStore 及代理参数注入 |
| 参考验证配置记录 | `/dockerdata/ukv3m/agentx_repro/runs12n/leash_3p2d_mistral4_512k_20261206/ab_p32_leash_kvbal_g48_p8_fastcpv2/status.json` | 已验证的 40-GPU `3P2D` Mistral-Large-4 (`512K`, `P=32`) 完整运行参数与产物索引 |
| 底层执行引擎树 | `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_leash/vllm/` | 提供引擎侧 `/metrics` 遥测、原子外部前缀块分配与 `fastcp_v2` 批量释放优化 |

> **术语对应**：在代码实现中，共享显存 Prefill 实例（HBM-Sharing Instance）对应 `prefill` / `lender` 数组（共 8 个 DP rank，分为两组各 4 rank 对应 2 个 TP4 Decode 实例）；独立 Prefill 实例（Standalone Prefill Instance）对应 `helpers` 数组（4 个 DP rank）。

---

### 2.2 实时遥测闭环与阴影账本状态

#### 1. 后台闭环遥测轮询
在 FastAPI `lifespan()` 启动时创建异步任务 `_poll_metrics_loop(app, poll_interval)`（生产配置 `metrics_poll_interval = 0.2 s`），周期性并发拉取所有 `prefill` 与 `decode` 实例的 `/metrics` 端点（`_poll_metrics_once`，第 285–340 行），更新如下内存状态：

- `app.state.live_p_kv[p]`：rank `p` 当前物理 KV 占用率（来自 `vllm:kv_cache_usage_perc`，范围 `[0, 1]`）。
- `app.state.live_p_wait[p]`、`app.state.live_p_run[p]`：rank `p` 当前等待与运行请求数（`vllm:num_requests_waiting`、`vllm:num_requests_running`）。
- `app.state.live_d_kv[d]`、`app.state.live_d_wait[d]`、`app.state.live_d_run[d]`：对应 Decode 实例遥测。
- 可选的引擎侧 LEASH 指标：`leash_local_cap[p]`、`leash_lend_cap[p]`、`live_leash_r_local[p]`、`live_leash_l_committed[p]`。

每次轮询结束都会调用 `_notify_leash_gate(app)`（第 665–669 行），触发 `app.state.leash_gate_event` 广播唤醒所有处于独立侧准入等待或导入落地探测等待的协程。

#### 2. 代理层阴影计数（Shadow Accounting）
为消除 0.2 s 遥测采样窗口内的并发超发（thundering herd），代理层在协程不 `await` 让出事件循环的临界区内原子维护以下计数：

- **共享显存侧**：`direct_inflight[p]`（在途直跑数）、`prefill_inflight[p]`（直跑+导入总数）、`prefill_inflight_tail[p]`（在途直跑估计尾长和）、`import_inflight[p]`（已绑定未完成导入数）、`import_inflight_frac[p]`（在途导入累计所需显存占比）、`leash_shadow_local[p]` / `leash_shadow_lent[p]`。
- **独立侧**：`helper_inflight[h]`（活跃计算数）、`helper_inflight_tail[h]`（活跃计算尾长和）、`helper_lease_inflight[h]`（持有导出租约数，涵盖计算中 + 等待下游导入完成）、`helper_lease_tokens[h]`（持有租约总 token 数）。
- **会话粘性与校准表**：`_session_p[sid]`（上次直跑共享显存 rank）、`_session_h[sid]`（上次溢出独立 rank）、`_session_ctx[sid]`（上次精确上下文 token 数）、`_session_chars[sid]`（上次提示词字符数），子会话可通过 `X-Dynamo-Parent-Session-ID` 继承父会话粘性。

---

### 2.3 核心数学模型与估计公式

在 `ukv_pair_proxy_leash.py` 中，显存需求、有效占用率与复用比由以下确定性公式计算：

1. **双页表块需求估算（`_leash_est_local_blocks`，第 628–630 行）**
   针对同时包含 16-token 与 64-token 两个 KV 块组的混合架构，上下文长度为 \(n\) 个 token 时所需的总块数为：
   \[
   B_{\text{local}}(n) = \left\lceil \frac{n}{16} \right\rceil + \left\lceil \frac{n}{64} \right\rceil
   \]
   对应占单个共享显存 rank KV 池（`leash_pool_blocks = C`，默认 114,097 块）的比例（`_leash_import_need_frac`，第 684–687 行）：
   \[
   f_{\text{need}}(n) = \frac{B_{\text{local}}(n)}{C}
   \]
   冷 KV 块数估计（`_leash_est_cold_blocks`，第 633–636 行，默认 `leash_cold_frac = 0.88`）：
   \[
   B_{\text{cold}}(n) = \left\lceil 0.88 \cdot \left\lceil \frac{n}{16} \right\rceil \right\rceil
   \]

2. **有效显存占用模型（第 690–704 行）**
   - **用于直跑准入的有效占用（`_leash_eff_local_kv`）**：
     \[
     U_{\text{local}}(p) = \text{live\_p\_kv}[p] + \text{import\_inflight\_frac}[p]
     \]
   - **用于 0-token 导入落地的有效占用（`_leash_eff_import_kv`）**：额外为正在执行直跑的 rank 预留瞬时工作区余量 \(r_{\text{run}}\)（`leash_import_run_reserve = 0.072`）：
     \[
     U_{\text{import}}(p) = \text{live\_p\_kv}[p] + \text{import\_inflight\_frac}[p] + r_{\text{run}} \cdot \mathbb{I}\!\left(\text{live\_p\_run}[p] > 0 \lor \text{direct\_inflight}[p] > 0\right)
     \]

3. **会话自适应的尾长与复用比 \(\rho\) 校准（`_leash_select_route`，第 1153–1173 行）**
   若该会话存在上一轮记录 \((\text{prev\_ctx}, \text{prev\_chars})\) 且本轮字符数 \(\text{cur\_chars} \ge \text{prev\_chars}\)，则先用上一轮精确值校准每 token 字符数 \(\text{cpt} = \mathrm{clip}(\text{prev\_chars}/\text{prev\_ctx},\, 2.5,\, 5.5)\)，再计算：
   \[
   \text{tail} = \max\!\left(512,\; \mathrm{round}\!\left(\frac{\text{cur\_chars} - \text{prev\_chars}}{\text{cpt}}\right)\right), \quad
   \text{prefix} = \text{prev\_ctx}, \quad
   \rho = \frac{\text{prefix}}{\text{tail}}
   \]
   当 \(\rho > \theta\)（`leash_theta = 20.0`）时，请求被识别为高前缀复用轮次（需加载大段外部前缀而新增计算很少，在显存受压时更适合溢出到独立 Prefill 实例）。

---

### 2.4 `kv_bal` 八级路由决策树

`_leash_select_route()` 中 `pol == "kv_bal"`（第 1279–1494 行）在每次请求到达时，基于当前 `need_frac`、安全上限 `fit_cap`（`--leash-spill-kv-cap`，验证值 `0.88`）和本地警戒线 `local_guard`（`--leash-local-kv-guard`，验证值 `0.48`），先计算两个候选集合：

- **可安全直跑的空闲共享显存 rank**：
  \[
  \mathcal{S}_{\text{idle}} = \left\{ p \in \mathcal{P}_{\text{live}} \;\middle|\; \text{direct\_inflight}[p] = 0 \;\land\; \text{live\_p\_wait}[p] \le 0 \;\land\; U_{\text{local}}(p) + f_{\text{need}} \le \text{fit\_cap} \right\}
  \]
- **低显存占用的空闲共享显存 rank**：
  \[
  \mathcal{S}_{\text{low}} = \left\{ p \in \mathcal{S}_{\text{idle}} \;\middle|\; U_{\text{local}}(p) \le \text{local\_guard} \right\}
  \]
- **满足租约配额的独立 Prefill rank**：\(\mathcal{H}_{\text{open}}\) 由 `_helper_options()` 返回，其中每个 rank 满足 `helper_lease_inflight[h] < helper_max_lease_inflight`（验证值 `2`）且持有租约总 token 数加本请求不超过 `helper_max_lease_tokens`（验证值 `1,250,000`）。

随后严格按以下 **8 个优先级分支**顺序做出唯一路由决策：

| 优先级 | 分支 `reason` | 触发条件 | 目标路径与挑选排序键 | 设计意图 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `kvbal_sticky_lender` | 存在粘性共享显存 rank `sticky_p`，其 `direct_inflight == 0`、`live_p_wait <= 0`，且满足 \(U_{\text{local}} + f_{\text{need}} \le \text{fit\_cap} + 0.04\) 或（有前缀且 \(U_{\text{local}} \le \text{local\_guard} + 0.05\)） | **直跑 `sticky_p`** | 最高优先保留 L1 HBM 前缀命中与 0 导入开销，略放宽 `+0.04/+0.05` 容差避免无谓抖动 |
| **2** | `kvbal_sticky_h{h}` | 存在粘性独立 rank `sticky_h` 属于 \(\mathcal{H}_{\text{open}}\) 且 `helper_inflight == 0`，并且满足 \(\rho > \theta\) 或 \(\mathcal{S}_{\text{low}} = \emptyset\) | **溢出 `sticky_h`** | 延续已在独立侧形成的会话粘性，同时在共享显存低载且非高复用时允许回迁直跑 |
| **3** | `kvbal_lowkv_lender` | \(\mathcal{S}_{\text{low}} \neq \emptyset\) | **直跑共享显存 rank**，按 `(round(U_local, 2), decode_inflight[d], prefill_inflight_tail)` 最小选取 | 共享显存充裕时优先就地直跑，免除导出/探测/导入三跳开销，并均衡下游 Decode 负载 |
| **4** | `kvbal_offload_h{h}` | 存在空闲开放独立 rank（`helper_inflight == 0` 且在 \(\mathcal{H}_{\text{open}}\)），且满足 \(\rho > \theta\) 或 \(\mathcal{S}_{\text{idle}} = \emptyset\) | **溢出独立 rank**，按 `(helper_lease_inflight, helper_inflight_tail)` 最小选取 | 当共享显存跨过 `local_guard` 或无空闲安全 rank 时，主动将高复用请求溢出至空闲独立实例 |
| **5** | `kvbal_fit_lender` | \(\mathcal{S}_{\text{idle}} \neq \emptyset\)（介于 `local_guard` 与 `fit_cap` 之间） | **直跑共享显存 rank**，按 `(round(U_local, 2), decode_inflight[d])` 最小选取 | 独立侧无空闲或请求复用度低时，充分利用共享显存中段安全余量 |
| **6** | `kvbal_busy_h{h}` | \(\mathcal{H}_{\text{open}} \neq \emptyset\)（独立侧仍有租约配额，即便正在计算） | **溢出独立 rank**（优先空闲粘性 `sticky_h`，否则按 `(helper_inflight, helper_lease_inflight, helper_inflight_tail)` 最小） | 共享显存侧全满或排队时，切入独立侧以保护共享显存不发生硬阻塞 |
| **7** | `kvbal_spill_lender` | 存在共享显存 rank 满足 `direct_inflight == 1`、`live_p_wait <= 0` 且 \(U_{\text{local}} + f_{\text{need}} \le \text{fit\_cap} - 0.08\) | **直跑共享显存 rank**（更严苛的 `-0.08` 显存裕度） | 仅在两侧都满载且某共享显存 rank 具备极充裕显存时，允许最多 1 个额外并发直跑 |
| **8** | `kvbal_wait_h{h}` / `kvbal_fallback` | 以上均不满足 | 只要存在存活独立 rank，一律**在独立侧排队**（`_pick_free()`）；仅在无可用独立 rank 时回落至最低 \(U_{\text{local}}\) 共享显存 rank | 宁可在独立侧排队，也绝不向已满的共享显存 rank 注入长请求触发级联硬阻塞 |

---

### 2.5 完整请求执行链与三跳导入落地协议

在 `_handle(api, request)`（第 2963–3360 行）中，路由结果进入两条执行路径之一：

#### 路径 A：直跑路径（`helper_idx is None`）
1. 原子累加 `prefill_inflight[p]`、`direct_inflight[p]`、`prefill_inflight_tail[p]`、`leash_shadow_local[p]` 与 `leash_shadow_lent[p]`。
2. 直接调用 `_prefill_ex()` 向选定共享显存 rank `p` 发送 `max_tokens=1` 的非流式 Prefill 请求。
3. 成功后记录 `_session_p[session] = p` 与精确 `_session_ctx[session]`，释放 Prefill 在途计数，并将返回的 `kv_transfer_params`（含 `unified_kv_handoff`）转发给配对 Decode 实例 `d = p // prefillers_per_decoder` 流式解码。
4. **引擎侧准入重定向回退**：若底层引擎返回 `stop_reason == "ukv_leash_redirect"`，`_prefill_ex` 抛出 `LeashRedirectError`（第 3249–3309 行）；代理层立即回滚该 rank 的全部阴影计数，自动切换到**路径 B**（经由独立 Prefill 实例执行并探测导入落地），路由标记记为 `leash_redir_h{h}`。

#### 路径 B：溢出 + 两阶段延迟落地路径（`helper_idx is not None`）
1. **Leg 1 — 独立侧租约准入与计算（`_admit` → `_acquire_helper_slot` → `_run_helper_leg`）**：
   - 若开启 `--helper-prereserve-lender`（`use_helper_gate`），请求在 `_acquire_helper_slot()`（第 840–925 行）中等待直到存在独立 rank 满足 `helper_max_lease_inflight` 与 `helper_max_lease_tokens` 配额，然后原子创建 `_HelperClaim`（同时占用 `helper_inflight` 与 `helper_lease_inflight`）。
   - 向独立 rank 发送 Prefill 请求；计算返回后在 `finally` 中立即调用 `claim.finish_compute(app)` 释放计算槽位，但**继续持有导出租约 `helper_lease_inflight`**，直到 Leg 2 落地确认。
   - 获得精确 token 数 `helper_exact_tokens` 后记录 `_session_h[session] = orig_h`。
2. **Leg 2 — 动态落地探测与 0-Token 导入（`_acquire_import_lender_slot` → `_prefill_ex`）**：
   - 使用精确长度 `known_h` 调用 `_acquire_import_lender_slot(app, known_h)`（第 929–1023 行）。
   - 筛选当前所有满足以下条件的存活共享显存 rank：
     \[
     U_{\text{import}}(p) + f_{\text{need}}(\text{known\_h}) \le \text{leash\_import\_kv\_cap} \quad (\text{验证值 } 0.96)
     \]
   - 在满足条件的集合中，按以下五元组升序挑选最优落地 rank：
     `(import_inflight[p], is_running_or_direct[p], round(U_import(p), 3), decode_inflight[d], rr_tie_break)`
     （优先无并发导入、无活跃直跑计算、有效占用最低、下游 Decode 最轻的 rank）。
   - 若暂无满足条件的 rank，协程挂起等待 `leash_gate_event`（最多每 0.15 s 复检，被 0.2 s 遥测轮询或任意 Decode/Import 完成事件实时唤醒），直至**任一**共享显存 rank 腾出空间或到达有界超时 `leash_import_probe_timeout`（验证值 `8.0 s`，超时后选择当前有效占用最低的 rank 兜底，防止饿死）。
   - 选中后原子预留 `import_inflight[p] += 1`、`import_inflight_frac[p] += need_frac` 与 `leash_shadow_lent[p] += cold_blks`。
   - 将独立侧返回的 `helper_import_params` 传给目标共享显存 rank 执行 0-token OOB RDMA 导入；完成后在 `finally` 释放导入槽位并调用 `claim.release(app, confirmed=True)` 归还独立侧导出租约。
3. **Leg 3 — 配对 Decode 流式解码**：
   - 将 Leg 2 生成的 `unified_kv_handoff` 转发至与最终落地 rank `p_fresh` 配对的 Decode 实例 `d_fresh`；Decode 结束释放该请求持有的冷 KV 阴影账本并触发 `_notify_leash_gate(app)` 唤醒下游探测队列。
   - 若 Decode 期间因极端内存压力发生抢占（`stop_reason == "ukv_preempted"`），代理层支持最多 `--ukv-max-resubmits` 次 token-exact 续写重提交，对客户端保持单条完整 SSE 流。

---

### 2.6 关键超参数与验证效果（40-GPU `3P2D` Mistral-Large-4 `512K`, `P=32`）

#### 生产验证参数（`ab_p32_leash_kvbal_g48_p8_fastcpv2`）

| 参数名 | 验证值 | 作用说明 |
| :--- | :---: | :--- |
| `--leash-policy` | `kv_bal` | 启用 KV-Balanced 八级调度策略 |
| `--leash-local-kv-guard` | `0.48` | 共享显存 rank 低载直跑优先警戒线 |
| `--leash-spill-kv-cap` | `0.88` | 共享显存 rank 直跑安全上限 `fit_cap`（粘性路径 `+0.04`，二次并发 `-0.08`） |
| `--leash-import-kv-cap` | `0.96` | 0-token 冷 KV 导入落地的物理显存上限 |
| `--leash-import-run-reserve` | `0.072` | 落地探测时为正在运行的直跑请求预留的瞬时工作区余量 |
| `--leash-import-probe-timeout` | `8.0 s` | 独立侧完成后的动态落地探测超时上限 |
| `--leash-theta` | `20.0` | 高前缀复用比 \(\rho = \text{prefix}/\text{tail}\) 溢出阈值 |
| `--metrics-poll-interval` | `0.2 s` | 闭环 `/metrics` 遥测轮询周期 |
| `--helper-max-lease-inflight` | `2` | 单个独立 Prefill rank 最大并发导出租约数 |
| `--helper-max-lease-tokens` | `1,250,000` | 单个独立 Prefill rank 最大持有租约总 token 数 |
| `--helper-gate-timeout` | `600.0 s` | 独立侧租约门控等待上限 |

#### 与 `vLLM default` 及 `Aggressive Offload` 的实测对比（相同 `fastcp_v2` 引擎，600 s 采样 + 240 s 排空）

| 指标 | `vLLM default` | `Aggressive Offload` | **`KV-Balanced (Ours)`** | 相对 `vLLM default` |
| :--- | :---: | :---: | :---: | :---: |
| 独立 Prefill 流量占比 | `43.5%` | `86.6%` | `51.4%` | 均衡利用两类节点 |
| 共享显存全 8 rank 平均已分配 KV | `62.3%` | `60.6%` | `62.0%` | 保持高有效显存利用 |
| Rank 0 / 全 8 rank 单步超卖（`>100%`） | `54.2%` / `35.4%` | — | **`8.8%` / `10.7%`** | **`-6.2×` / `-3.3×`** |
| Rank 0 / 全 8 rank 硬阻塞占比 | `45.8%` / `26.3%` | `—` / `10.3%` | **`8.8%` / `10.3%`** | **`-5.2×` / `-61%`** |
| 全 8 rank 前缀缓存空转查询 | `913.2M` | `22.9M` | **`71.7M`** | **`-12.7×`** |
| 共享显存等待队列 / 全集群总等待 | `8.07` / `10.51` | `5.03` / `10.38` | **`2.21` / `6.93`** | **`-3.6×` / `-34.1%`** |
| 直跑 P90 / 0-token 导入 P90 | `66.6 s` / `30.7 s` | `374.7 s` / `11.9 s` | **`21.3 s` / `8.8 s`** | **`-3.1×` / `-3.5×`** |
| TTFT P50 / P90 | `20.95 s` / `96.42 s` | `23.60 s` / `69.27 s` | **`18.90 s` / `51.03 s`** | **`-9.8%` / `-47.1%` (`1.89×`)** |
| 联合 SLO Goodput（`25 ms / 30 s`） | `238.8 tok/s` | `237.4 tok/s` (`-0.6%`) | **`289.7 tok/s`** | **`+21.3%`** |
| 联合 SLO Goodput（`28.6 ms / 30 s`） | `248.9 tok/s` | `243.1 tok/s` (`-2.3%`) | **`314.8 tok/s`** | **`+26.5%`** |
| 联合 SLO Goodput（`28.6 ms / 40 s`） | `278.0 tok/s` | `275.6 tok/s` (`-0.9%`) | **`342.2 tok/s`** | **`+23.1%`** |
| 联合 SLO Goodput（`50 ms / 60 s`） | `335.0 tok/s` | `353.2 tok/s` (`+5.4%`) | **`387.3 tok/s`** | **`+15.6%`** |
| 错误数 / 抢占数 | `0` / `1`（Prefill） | `0` / `0` | **`0` / `0`** | 零错误、零抢占 |
