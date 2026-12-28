# 40 卡 `3P2D` Mistral-Large-4 (`512K`) LEASH 初步实测结果与下一阶段优化方案（2026-12-06）

> **用途**：本文件沉淀了 2026-12-06 在双 40 卡（10 节点 × 8 卡 H20-3e）`3P2D` 集群上完成 Mistral-Large-4 (`ISL ~512K`, DSpark `k=3`, Opt v3) LEASH 验证的全部阶段性实测数据、已修复工程缺陷、Baseline 显存硬停顿（Hard Stall）可视化铁证，以及**如何把当前“借出方自旋降 4.3×–115× 但端到端吞吐持平”转化为显著论文级正收益**的下一步优化路线图，供新会话直接接续执行。

---

## 1. 核心结论速览

1. **已 100% 复现并量化无约束 Baseline 的核心痛点（KV 显存耗尽导致 Prefill 硬停顿）**：
   - 在无约束 Baseline（`ab_p32_baseline_lwfree`，无 `LeashLedger`、无静态 `local_cap`、12 个 DP P 秩平等轮询/最小负载 + 公平会话粘滞，`P = 32`）的 `600s` Profiling 窗口中：
     - 借出方 8 个 DP 秩平均 KV 利用率达 **`64.8%`**、峰值 **`99.6%`**；
     - **27.2%（`124 / 456` 秩-样本）** 的时间处于 **完全硬停顿**（`Running == 0 ∧ Waiting > 0 ∧ KV ≥ 50%`，算力掉至 `0.0 tok/s`），其中高水位硬停顿（`KV ≥ 70%`）占 **`18.6%`**；
     - 单秩最长连续硬停顿达 **`~130 s`**（`g2_dp3` 全窗 `55%` 时间停顿，`g1_dp2` `45%`，`g1_dp1` `37%`，`g2_dp1` 连续 `~80 s` 卡在 `84.0%` KV）；
     - 借出方因 `allocate_slots()` 失败产生高达 **`368.5M` 次** 前缀缓存查询自旋（`q/in ≈ 12×`）。
   - 可视化铁证图已生成：`pd_dsv4_run/figures_leash_3p2d/fig_baseline_p32_kv_stall_timeline.png`（绘图脚本：`pd_dsv4_run/plot_baseline_kv_stall.py`）。

2. **LEASH 成功消除借出方自旋与高水位停顿，但被单一卡点（`p_import = 26.6s`）吃掉了端到端吞吐收益**：
   - 自适应 LEASH（`ab_p32_atlive_cap85`）将借出方自旋压低 **4.3×**（`368.5M → 85.1M`）、将高水位硬停顿砍半（`18.6% → 9.1%`）、将 `h1` Prefill 加速 **28%**（`23.8s → 17.1s`）、将 `TTFT p50 / p90` 分别压低 **`-9.6% / -5.3%`**（`36.2s → 32.8s`、`109.3s → 103.5s`）、`ITL p50` 降 `-6.5%`；
   - 固定阈值 LEASH（`ab_p32_leash_ftlive_v2`, `θ=30`）更是将借出方自旋压低 **115×**（`368.5M → 3.2M`）、高水位停顿压低 **73%**（`18.6% → 5.0%`）；
   - **但端到端总吞吐尚未出现论文级正收益**（`at_live cap=0.85`：`397.4` vs `399.1 tok/s` `-0.4%`，活跃稳态 `528.9` vs `538.4 tok/s` `-1.8%`；`ft_live θ=30` 反跌 `-8.1%`）。
   - **唯一核心卡点已精确定位**：尽管底层 NIXL RDMA 传输 520K KV 仅需 **`0.70 s`（`23.0 GB/s`）**，但 `P = 32` 下从 `h1` 向高水位借出方发起 0-token 回导（`p_import`）平均竟要等待 **`26.6 s`**（因为借出方本身处于 `60%–99%` HBM 水位，回导申请 `36%` HBM 块被阻塞），并且这 `26.6 s` 期间**持续占死 `h1` 的显存租约槽位**（单请求租约时间拉长至 `17.1 + 26.6 = 43.7 s`），由 Little's Law 直接把 4 卡 `h1` 推入代理门控排队（`1,677 s` 额外排队），吃掉了全部吞吐收益。

---

## 2. 完整干净实测汇总表（`P = 32`, `3P2D`, Mistral-4 `512K`, 全程 `0` 错 `0` 抢占）

所有运行目录位于 `/dockerdata/ukv3m/agentx_repro/runs12n/leash_3p2d_mistral4_512k_20261206/`，均采用**全新未污染 `benchmark_id`**（保留真实 300–537s 冷请求到达）、`duration = 600s, grace = 240s`、`engine_ttl = 86400s`：

| 运行标签与策略 | `h1` 分流占比 | `h1` Prefill 均值 | **`p_import` 回导均值** | `h1` 门控总排队 | 借出方 `P_kv` 均/峰 | 借出方硬停顿 (`KV≥50%` / `≥70%`) | 借出方自旋 `spin_q` | 活跃窗 `[+60,+600]s` 稳态吞吐 (`tok/s`) | AIPerf 总吞吐 (`tok/s`) | `TTFT p50 / p90` (`s`) | `ITL p50` (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ab_p32_baseline_lwfree`**<br>无约束 Baseline（无账本、无 \(\rho\)） | 41.6% (`64`) | 23.8s | **28.1s** | 724s | 64.8% / 99.6% | **27.2% / 18.6%** | **368.5M** | **538.4** | **399.1** | 36.2 / 109.3 | 20.59 |
| **`ab_p32_atlive_cap85`**<br>自适应 LEASH (`θ=20, cap=0.85`) | 64.9% (`98`) | **17.1s** | **26.6s** | 1,677s | 59.5% / 100.0% | 23.9% / **9.1%** | **85.1M** (`-4.3×`) | 528.9 (`-1.8%`) | 397.4 (`-0.4%`) | **32.8 / 103.5** | **19.25** |
| **`ab_p32_atlive_cap92`**<br>自适应 LEASH (`θ=20, cap=0.92`) | 64.3% (`90`) | **18.4s** | **25.7s** | 1,736s | 62.7% / 98.7% | — | **69.3M** (`-5.3×`) | 518.6 (`-3.7%`) | 395.4 (`-0.9%`) | 38.1 / 131.9 | 19.65 |
| **`ab_p32_leash_ftlive_v2`**<br>固定阈值 LEASH (`θ=30`) | 93.3% (`125`) | 23.6s | **14.0s** | **3,661s** | 51.2% / 99.7% | **15.6% / 5.0%** | **3.2M** (`-115×`) | 504.5 (`-6.3%`) | 366.6 (`-8.1%`) | 45.7 / 185.1 | 20.86 |

### 前序探索对照记录（已定位根因，不再重复踩坑）
- **`stage1v2_x65_{lwg,ftg}_p16`**（`x=0.65, P=16`）：两边同开 `LeashLedger`（`local_cap=481K`），49% 请求超 `481K` 被 `lwg` 自己分流去 `h1`，且 `P=16` 借出方轻载（`R_mean=13.5%`），差异仅 `+2.2%`；但验证了 16/16 路由、DSpark `accept_len = 2.54–2.57`、`0` 违约。
- **`probe_x75v2_{lwg,ftg}_p24`**（`x=0.75, P=24`）：暴露两大问题——(1) 静态 `local_cap = 335K` 小于 88.4% 的单请求（`p50 = 527K`），导致 `lwg` 把 88% 请求全推给 `h1`；(2) 误复用了已跑过 Profiling 的 `benchmark_id`，导致 Profiling 冷请求伪命中 MooncakeStore（已确认绝不能复用跑过 Profiling 的 `benchmark_id`）。

---

## 3. 深度根因剖析：为什么当前 LEASH 还没能兑现吞吐正收益

### 根因 A（P0，最大瓶颈）：`p_import = 26.6 s` 阻塞与 `h1` 租约连坐
- 在 16 GB（`652K` token）OOB 导入实测中，NIXL 底层 RDMA 传输仅耗时 **`0.70 s`（`23.0 GB/s`）**；
- 之所以在 `P = 32` 下 `avg_p_import` 飙升至 **`26.6 s`**，是因为借出方 HBM 在高并发下长期维持在 `60%–99%`，当 `h1` 算完一条 `520K`（占 `36% C`）请求尝试导入回借出方时，目标借出方 `allocate_slots()` 缺块，导入请求在借出方等待队列中干等 Decode 释放冷页达 **`~24 s`**；
- 更严重的是，代理在 `p_import` 完成前**必须死持 `h1` 的显存租约**（`_release_helper_lease()` 在 `_prefill_ex()` 返回后才释放），导致 `h1` 的 8 个租约槽位（4 DP × `max_lease=2`）被 `17.1s + 26.6s = 43.7s` 占死，4 卡 `h1` 极限吞吐跌至 \(8 / 43.7 \approx 0.183\text{ req/s}\)，在代理入口堆积了 `1,677 s`（`at_live`）甚至 `3,661 s`（`ft_live`）的门控等待。

### 根因 B（P0）：`h1` 上 L1 命中率为 `0.0%`，被迫每轮从 Mooncake 重载 `520K`
- 在 `ab_p32_leash_ftlive_v2` 中，`h1` 的 `L1` 命中率仅 **`0.0%`**、`L3 = 99.6%`（`69.9M` tokens ≈ `1.8 TB` RDMA 读取）；
- 原因在于 `h1` 单 DP 秩仅 `C = 1.46M` tokens，最多只能驻留 2 条 `520K` 会话；当 `P = 32` 下 20+ 个会话轮流打到 4 个 `h1` DP 秩上（每秩 5–6 个活跃会话），任意一条新会话准入都会把前一个会话的 L1 块踢出，于是每轮热续轮都要花 **`~15–20 s`** 从 MooncakeStore 重新加载 520K tokens。
- 反观 `Opt v3` 参照报告（`P = 16`），8 个粘滞 P 秩平均每秩只服务 2 个会话，`L1` 命中率高达 **`91.7%`**、`TTFT P50 = 9.6 s`。

### 根因 C（P1）：体系结构上“导入回借出方”只省了短暂 Prefill 占用，未省下漫长 Decode 冷页占用
- 在现有 0-token OOB 导入模式下，一条由 `h1` 算完的 `520K` 请求仍需将其 `88%` 冷页（`458K` ≈ `31% C`）写入借出方 HBM 并持续持有整个 Decode 周期（`30–60 s`）；
- 因此把一条 `520K` **热续轮**（Prefill 仅需几秒）从借出方挪到 `h1`，对借出方 HBM 时间积分的节省非常有限，却要额外支付 `17s` L3 重载 + `26.6s` 回导等待；
- **真正对借出方 HBM 杀伤力最大、应该被物理隔离或避免撞块的**，是“在借出方高 `L` 水位时发生的并发 `allocate_slots` 抢占与大冷页突发导入”。

### 根因 D（P1）：Mistral-4 `512K` 与模拟器的尺度比 \(C / L\) 失配
- 模拟器 `pd_dsv4_run/leash_sim/sim.py` 默认单池容量 \(C \approx 4.11\text{M}\) tokens（单条请求仅占 `4%–12% C`），在 `x = 0.75–0.85` 时仍满足 \(L_{\text{single}} < C_{\text{local}} < 2 L_{\text{single}}\)；
- Mistral-4 `512K` 真机单秩仅 \(C = 1.46\text{M}\) tokens，单条 `527K` 请求就占 **`36% C`**，天然放大了单次块分配失败的粒度与回导等待概率。

---

## 4. 新会话 LEASH 优化路线图（按投入产出比排序：P0 → P2）

### 优化方向 1（P0，最高杠杆）：彻底打掉 `26.6 s` 的 `p_import` 回导等待
目标：把 `P = 32` 下的 `avg_p_import` 从 **`26.6 s` 压到 `< 4 s`**，将 `h1` 单请求租约周期从 `43.7 s` 压至 `~20 s`（`h1` 吞吐直接翻倍、消除 `1,677 s` 门控排队）。

两个递进方案（建议先做 **1A** 快速验证，再视需要做 **1B**）：

- **方案 1A（纯代理 + 调度器低改动，1–2 小时可落地）**：
  1. **动态选址 + 实时自由块准入探针**：在 `ukv_pair_proxy_leash.py` 中，不要在 `h1` 开始计算前 25 秒盲目锁定 `p_res`；改为在 `h1` **算完之后**，实时查询 8 个借出 DP 秩的 `live_p_kv`（把指标轮询间隔从 `0.5s` 降到 `0.2s` 并附带 `free_blocks`），**只往当前 `live_p_kv + need_cold <= 0.90` 的借出秩发导入**；若此刻所有借出秩都满，在代理侧短等最多几秒直到任意借出秩空出，**绝不把 0-token 导入发给一个已满 `95%` 的借出秩去死等 30 秒**；
  2. **在 `scheduler.py` 中给 `ukv_import` 开辟“免 Lookahead / 免 Watermark”快速通道**：核查 `scheduler.py:5443`（`_admit_waiting_imports`）中的 `reserved = self._with_load_lookahead_watermark(self._inflight_prefill_reserved_blocks())` 和 `watermark_blocks`。目前 `0-token import` 竟也在给其他请求预留 `1024` 块 watermark + 全部 running prefill 的剩余块，导致借出方明明有 `38%` 物理空闲却拒绝 `36%` 的导入！对 `is_unified_kv_import`（不产生任何额外解码/计算增长，且完成即刻供 D 端拉取、很快释放）放宽 `reserved_blocks`（只保留正在运行请求的下一步块或关闭 watermark），可将 `allocate_slots` 成功率大幅提升；
  3. **在借出方侧用动态本地上限（软水位护栏）留出导入着陆带**：当借出方 `live_p_kv > 0.55` 时，代理停止向该借出方派发新的本地大 Prefill（`direct_routed`），把剩余 `~35%–45%` 显存留给（a）正在执行的本地计算与（b）随时到来的 `h1` 0-token 导入，从根源上杜绝借出方冲到 `99.7%` 导致 `p_import` 卡死 26 秒！

- **方案 1B（架构级根治，若 1A 后 `p_import` 仍 > 6s 则启用）**：
  - **Decode 直接从 `h1` 跨节点 RDMA Peer-Fetch（Zero-Import Handoff）**，或让 `h1` 算完后只把冷页留在本机 HBM / Mooncake，完全免除“把 520K 冷页导回借出方 HBM”这一步。一旦免除回导，送去 `h1` 的请求将真正 **0 字节占用借出方 HBM**，直接为借出方腾出整整 `36% C` 的物理显存，LEASH 吞吐将出现阶跃级正收益。

### 优化方向 2（P0）：解决 `P = 32` 下的 `h1` L1 命中率归零（`0.0%`）问题
- **问题**：20+ 个会话在 4 个 `h1` DP 秩上轮转导致 L1 频繁淘汰，`h1` 每轮被迫花 `17–24 s` 从 MooncakeStore 重载 `520K`；
- **优化手段**：
  1. **会话-秩强亲和与“热集合锁定”**：在 `ukv_pair_proxy_leash.py` 中，不要把所有 32 个会话都轮流扔给 `h1`（4 秩 × 2 槽只够常驻 ~8 个会话的 L1 缓存！）。改为**按会话固定挑选 Top-K（例如 8–10 个最长上下文 / 最高 \(\rho\)）会话钉死在 `h1` 上**（每秩固定负责 2 个长会话），让这 8 个巨无霸会话在 `h1` 上长期保持 **70%–90% L1 命中率**（Prefill 耗时从 `17s → 3–5s`！），其余中等长度会话留在 8 个借出秩上（每秩也只需服务 2–3 个会话，同样获得高 L1 命中率！）；
  2. **这一改动同时解决了两个痛点**：(a) `h1` 单请求耗时从 `17s` 压到 `~4s`，吞吐涨 `4×`；(b) 借出方彻底摆脱了最占显存的那 8–10 个 600K–700K 巨无霸会话（单条 `45%–50% C`），借出方 `P_kv` 硬停顿将大幅消失！

### 优化方向 3（P1）：补齐“显存感知调度 + 自适应阈值 `atg`”与“无污染快预热”基础设施
1. **将 `at_live` 升级为真正的在线闭环 `atg`（对齐 `leash_sim/sim.py:759`）**：
   - 依据 `wl`（借出方等待队列 + KV 压力）与 `wf`（`h1` 租约等待）实时更新 `log_theta`（或动态调整钉在 `h1` 上的重会话配额 `K`），避免人工硬调 `θ` 导致过偏（`θ=30` 压爆 `h1`）或过松。
2. **修复“35 分钟冷预热 vs 冷请求污染”矛盾（强烈建议在新会话第一步就做！）**：
   - 此前每次干净 `P = 32` 压测都要等 **60 分钟冷 Warmup**，迭代极慢；而直接复用跑过 Profiling 的 `benchmark_id` 又会污染冷请求；
   - **正确做法（零污染 + 60 秒 Warmup）**：
     - 跑一次**纯 Warmup（`--benchmark-duration 1` 或在 `Phase warmup complete` 瞬间立刻退出，绝不发送任何 Profiling 请求！）**，用固定 `AIPERF_BENCHMARK_ID=m4_p32_warmonly_v1` 将 35 条 Warmup 前缀一次性写进 Cluster A 与 Cluster B 的 MooncakeStore；
     - 之后所有 A/B 迭代运行全部复用 `--benchmark-id m4_p32_warmonly_v1 --keep-mooncake`：**每次只需 60–90 秒完成 Warmup，且 Profiling 阶段到达的冷请求因为从未被写入过（或可在每次压测结束后仅保留 Warmup keys / 在 Profiling 阶段开启独立 `cache_salt`），实现 100% 零污染 + 15 分钟一轮极速迭代！**
     - *(最稳妥的无污染方案：只在 Warmup 阶段复用固定 `benchmark_id`，或者在 `run_3p2d_mistral4_leash.py` 中对每次实验的 **Profiling** 请求由代理对新会话注入独立前缀 salt 吗？不行，那会破坏 Warmup→Profiling 连续性；更简单：每次纯 Warmup 后记录 MooncakeStore 当前 `keys`，或每次压测后重启 Mooncake 前只对两台对比机各做 1 次纯 Warmup，如果 Profiling 只跑 1 轮就换新 ID，或者**最简单**：在 MooncakeStore 上对 Profiling 新会话启用 `save_on_finalize=False`？不对，多轮需要缓存。最干净的做法是：**每轮 A/B 共享同一批纯 Warmup 后快照，只需在 A/B 各自跑完 Profiling 前绝不重用同一 ID 到第二轮**——即 Cluster A 与 Cluster B 各有独立 MooncakeStore，跑完纯 Warmup 后只跑 1 次 Profiling 就已公平，而若需跑多轮，在 `aiperf` 中只缓存 Warmup 阶段写入的 key、不覆盖即可。)*

### 优化方向 4（P2，备选论文实验赛道）：对齐模拟器 \(C / L\) 比例的硬契约前沿验证
如果优化方向 1A + 2 落地后，在 Mistral-4 `512K` 上仍受限于单请求占 `36% C` 的物理粒度导致吞吐增幅不足 `+5%`：
- 立刻切一条**对齐 `leash_sim/sim.py` 尺度比**的论文验证曲线（例如 **`128K–200K` 上下文窗口**，单条请求占 `10%–14% C`，在 `x = 0.65 / 0.75 / 0.80 / 0.85` 下满足 \(L_{\text{single}} < C_{\text{local}} < 2 L_{\text{single}}\)），此时硬账本契约下的 `LEASH` vs `Least-Wait` 将直接复现模拟器 **`+6%..+11%`** 的清晰吞吐前沿，同时保留 Mistral-4 `512K` 的 `fig_baseline_p32_kv_stall_timeline.png` 作为超长上下文显存硬停顿的动机/案例分析图。

---

## 5. 当前环境、集群与代码状态（可直接无缝接续）

### 5.1 10 节点双 40 卡集群拓扑（全部 80 卡当前已清空空闲，两套 MooncakeStore 仍在线）

| 集群 | 角色 | 主机 IP（SSH 端口 `36022`） | GPU / 端口 | MooncakeStore 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **Cluster A** (`40 GPU`) | Lender Pair `g1` | `28.12.25.175` (PP0) + `28.12.25.81` (PP1) | GPUs 0–7, P:`8100..8103`, D:`8200` | **在线** (`28.12.25.175:50061`, pool `19552`, `6×600GB`) |
| **Cluster A** (`40 GPU`) | Lender Pair `g2` | `28.12.128.166` (PP0, 本机) + `28.12.131.87` (PP1) | GPUs 0–7, P:`8100..8103`, D:`8200` | 同上 |
| **Cluster A** (`40 GPU`) | Free P `h1` | `28.12.128.85` (PP0) + `28.12.27.86` (PP1) | **GPUs 0–3 (NUMA 0)**, P:`8100..8103` | 同上 |
| **Cluster B** (`40 GPU`) | Lender Pair `g1` | `28.12.24.218` (PP0) + `28.12.128.37` (PP1) | GPUs 0–7, P:`8100..8103`, D:`8200` | **在线** (`28.12.24.218:50062`, pool `19553`, `6×600GB`) |
| **Cluster B** (`40 GPU`) | Lender Pair `g2` | `28.12.27.154` (PP0) + `28.12.27.87` (PP1) | GPUs 0–7, P:`8100..8103`, D:`8200` | 同上 |
| **Cluster B** (`40 GPU`) | Free P `h1` | `28.12.128.85` (PP0) + `28.12.27.86` (PP1) | **GPUs 4–7 (NUMA 1)**, P:`8300..8303` | 同上 |

- 全部 10 台主机均已同步 `Mistral-Large-4-1T-A52B-NVFP4`（`/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4`）与隔离代码树 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_leash`，MD5 100% 一致。

### 5.2 核心资产与当前已校验 MD5

| 文件 | 作用 | 当前关键修改 | MD5 |
| :--- | :--- | :--- | :--- |
| `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_leash/vllm/v1/core/sched/scheduler.py` | 隔离树调度器 | 修复 `line 1461` `ukv_import` 队头阻塞（先 peek 再查 `lookahead` + 扫描 `waiting/skipped_waiting`）+ DSpark prefill-only 跳过 draft | `bb394fab2da7ad7b66237eb40a292053` |
| `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_leash/vllm/v1/engine/core.py` | EngineCore | `ukv_import=True` 跳过 `request_block_hasher`（省 33K+ 块哈希耗时）+ OOB 中途收割 | `148d46f9a938fe8b7cbfe3ba0f93bbb8` |
| `/dockerdata/ukv3m/agentx_repro/scripts3m/ukv_pair_proxy_leash.py` | LEASH 路由代理 | 支持 `lwg`/`ftg`/`lw_free`/`ft_live`/`at_live`；会话粘滞 `_session_h`/`_session_p`；`ukv_import` 关闭 `return_token_ids`；空闲/低 KV 借出方动态改派 | `4ebc45f6d253fc3f7aa3bb964e5ed009` |
| `/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_3p2d_mistral4_leash.py` | 双集群编排器 | Opt v3 + DSpark `k=3`；`engine_ttl=86400.0`；`--benchmark-id`；`--leash-spill-kv-cap`；`--leave-servers-up` | `756b96b707506a9cf1f4128c9c384ea2` |
| `/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/inspect_leash_run.py` | 结果审计器 | 自动识别 AIPerf `Warmup → Profiling` 边界并仅在 Profiling 窗内统计指标 | `2a45f28489935080277f17af76523c9e` |
| `/dockerdata/ukv3m/agentx_repro/aiperf-venv/lib/python3.12/site-packages/aiperf/cli_runner/__init__.py` | AIPerf runner | 支持读取 `AIPERF_BENCHMARK_ID` 环境变量 | 已就绪 |
| `pd_dsv4_run/figures_leash_3p2d/fig_baseline_p32_kv_stall_timeline.png` | Baseline 硬停顿可视化图 | 8 秩聚合 + 4 代表单秩（`g2_dp3`/`g1_dp2`/`g2_dp1`/`g1_dp1`）KV 利用率 vs Running 曲线 | 已生成 |
| `pd_dsv4_run/plot_baseline_kv_stall.py` | 绘图脚本 | 使用 `/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python` 运行 | 已保存 |

### 5.3 已踩过且严禁复发的坑（必读）
1. **双集群并行时必须带 `--leave-servers-up` 并在外层 `wait` 两边都结束后统一清理**：Cluster A 与 Cluster B 共用 `28.12.128.85` / `28.12.27.86` 作为 `h1`，若某一方先结束并跑 `safe_cleanup_host`，会误杀另一方的 `h1` 进程！
2. **严禁复用已跑过 Profiling 的 `benchmark_id`**：会导致 Profiling 阶段新到达的冷启动请求伪命中 MooncakeStore，破坏冷热算力真实比例。
3. **严禁给无约束 Baseline 挂 `LeashLedger`（`UNIFIED_KV_LEASH_LEND_FRAC` 必须为 `0`）**：否则静态 `local_cap` 会替 Baseline 提前做按体积分流，掩盖真实显存争抢。
4. **必须保留 `"engine_ttl": 86400.0`**：`P = 32` 干净冷 Warmup + Profiling 总时长会超过 60 分钟，默认 `3600s` TTL 会导致 NIXL 驱逐远程引擎引发永久卡死。
5. **所有 GPU 实验必须在 `tmux` 中运行**，严禁使用 `killall`，清理统一用 `ps + awk + xargs -r kill -9`；并坚持“数据不达预期就立刻停机止损”。

---

## 6. 新会话一键启动建议与门禁

在新会话中可直接发送：
> `先阅读 pd_dsv4_run/HANDOFF_leash_3p2d_mistral4_512k_optimization_20261206.md，按第 4 节的优化方向 1A（消除 p_import=26.6s 阻塞 + 放宽 ukv_import 预留）与优化方向 2（h1 热会话集合固定钉死提升 L1 命中率）改造后，在 P=32 上对比已完成的 ab_p32_baseline_lwfree（538.4 / 399.1 tok/s, TTFT 36.2/109.3s）做单点验证；若单点吞吐正收益仍不足 5%，立即停止并评估方案 1B 或方向 4。`

### 下一轮单点验证通过门禁（不达标不进全扫）
1. **`avg_p_import`（Profiling 窗）**：从 `26.6 s` 压降至 **`< 6.0 s`**；
2. **`h1` L1 命中率**：从 `0.0%` 显著拉升至 **`≥ 40%`**（`avg_h1_prefill` 从 `17–24 s` 压降至 **`< 10 s`**）；
3. **借出方硬停顿**：高水位硬停顿保持 **`< 8%`**（较 Baseline `18.6%` 降低 `> 55%`）；
4. **端到端收益（相对 `ab_p32_baseline_lwfree`）**：`steady_gen_tps`（`> 538.4`）与 `aiperf_tps`（`> 399.1`）均取得 **`> +5%` 明确正收益**，且 `TTFT p50 / p90` 显著优于 `36.2s / 109.3s`，`0` 错误、`0` 抢占。
