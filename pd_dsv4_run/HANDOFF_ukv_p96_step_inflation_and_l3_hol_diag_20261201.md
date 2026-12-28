# Handoff 与定向诊断执行方案：`UKV TP4 P96` 在线步长翻倍（`1.25 → 2.54 s/step`）与 L1 失效热请求 `100 s+` 队头阻塞根治

- **文档日期**：2026-12-01
- **目标读者**：下一个执行会话（可直接按本文档第 4 节执行 10 分钟定向诊断与修复闭环）
- **前置报告与图表**：
  - 主扫点报告：[`REPORT_2p2d_32card_dsv32_p32_to_p96_isl135k_sweep_20261129.md`](REPORT_2p2d_32card_dsv32_p32_to_p96_isl135k_sweep_20261129.md)
  - 方法/参数/消融全记录：[`REPORT_2p2d_32card_dsv32_p32_to_p96_attribution_and_ukv_p96_ablation_20261201.md`](REPORT_2p2d_32card_dsv32_p32_to_p96_attribution_and_ukv_p96_ablation_20261201.md)
  - 五点综合图（已更新 `P96 = MinL512+Sticky`）：[`fig_2p2d_32card_dsv32_p32_to_p96_5pt_isl135k_3way_20261130.png`](fig_2p2d_32card_dsv32_p32_to_p96_5pt_isl135k_3way_20261130.png)
  - `UKV P96` P/D KV 池时间线（问题直接显影）：
    - [`figs_ukv_p_kv_timeline/out_dsv32_p96_minl512_sticky/ukv_p96_minl512_sticky_pd_both_timeline.png`](figs_ukv_p_kv_timeline/out_dsv32_p96_minl512_sticky/ukv_p96_minl512_sticky_pd_both_timeline.png)
    - [`figs_ukv_p_kv_timeline/out_dsv32_p96_minl512_sticky/ukv_p96_minl512_sticky_8dp_p_pool_split.png`](figs_ukv_p_kv_timeline/out_dsv32_p96_minl512_sticky/ukv_p96_minl512_sticky_8dp_p_pool_split.png)

---

## 1. 当前状态与核心待解反差

在 32 卡 `2P2D` `DeepSeek-V3.2`（61L + 1L MTP，`160K · MTP=1 · ISL ~135K`）上：
- **`P32 → P80` 四档稳态**：`UKV TP4` 在全部 5 档 SLA 上全面领先 `Base DP8` 与 `HiSparse DP8`（`20ms∧10s` 峰值 `447.1 @ P48`，`25ms∧15s` 峰值 `735.6 @ P64`）。
- **`P96` 稳态 `[900, 1800)s`**：即便已合入当前最佳版本 **`MinL=512 + StickyProtect`**（`p96_r12_popt_c2k_minl512_sticky`），`UKV TP4` 仍大幅落后于 `Base DP8`：

| 指标（同为 `16 × H20-3e` P 端，`P96`） | `Base DP8 P96` (`PP1×DP8, c4k`) | `UKV P96` 最佳版 (`MinL512+Sticky, PP2×DP4, c2k`) | 差距 |
| :--- | :---: | :---: | :---: |
| **纯冷 Warmup（`95` 条 `135K` 冷请求）** | `934.6 s` (`13,723 tok/s`) | `972.4 s` (`13,189 tok/s`) | **仅 `-3.9%`** |
| **在线稳态 `[900, 1600)s` 真实新增 token 消化率** | `10,130 tok/s` (`746` reqs) | `7,931 tok/s` (`563` reqs) | **`-21.7%`** |
| **在线稳态长度加权计算量（\(\sum \Delta\text{tok}\cdot\bar{L}\)）** | **`0.90 G-tok²/s`** | **`0.68 G-tok²/s`** | **`-24.4%`** |
| **稳态 `[900, 1800)s` 总生成吞吐 / `D_run`** | `1,235.2 tok/s` / `26.8` | `972.5 tok/s` / `18.3` | **`-21.3%`** |
| **稳态 `TTFT` 均/`p50`/`p90` / `turn=0` 均 (`s`)** | `31.55 / 14.78 / 108.27` / `108.4` | `40.20 / 12.59 / 80.16` / `373.5` | 均值慢 `+27%` |
| **稳态 `25ms∧15s` / `25ms∧30s` Goodput (`tok/s`)** | `568.2 (50.7%)` / `953.0 (76.5%)` | `455.1 (61.0%)` / `706.3 (80.2%)` | `-19.9%` / `-25.9%` |

---

## 2. 已直接定位的两大实证线索（Smoking Guns）

通过按 `GUIDE_ukv_pd_kv_timeline.md` 绘制 P/D KV 池时间线并逐秒反查 `pair_p1/prefill_dp0..3_pp0.log` 与 `handoff.jsonl`，已锁定两大直接病因：

### 线索 A（主因）：Profiling 开启瞬间 `ms/step` 呈“开关式”翻倍（`1,247 ms → 2,542 ms`，峰值 `3,933 ms`）

直接统计 `p96_r12_popt_c2k_minl512_sticky/pair_p1/prefill_dp0_pp0.log` 中的 `ukv-nixl-main-stats: start_load_calls`（4 个 DP 秩严格同频）：

| 时段（`2026-11-30`） | 阶段说明 | 实测 `ms/step` | 备注 |
| :--- | :--- | :---: | :--- |
| `23:12 – 23:27` | **Warmup（100% 冷请求，`L: 0→135K`）** | **`1,000 → 1,395 ms`**（均 **`1,247 ms`**） | 即使末尾 `L ≈ 135K` 也仅 `1,395 ms` |
| `23:28` | **Profiling 第 1 分钟** | **`3,062 ms`**（瞬间 **`2.46×`**） | 切入在线流瞬间跳变 |
| `23:28 – 23:57` | **全 30 分钟 Profiling 稳态** | **`2,300 → 3,933 ms`**（均 **`2,542 ms`**） | `900 s` 内总共仅执行 **`359` 步** |
| `23:43` | `Pair p1` 上 **`D_run ≈ 0–2`** 的空窗期 | **`3,933 ms`**（全场最慢！） | **直接排除“纯 D→P 争抢”是唯一主因** |
| `23:58 → 23:59` | **Profiling 结束、仅剩冷请求排空** | **`1,789 → 1,233 ms`** | 热请求一停立刻恢复 Warmup 速度 |

跨五档并发的稳态步长同样单调恶化：
- `P32` `577 ms` → `P48` `1,120 ms` → `P64` `2,039 ms` → `P80` `2,116 ms` → `P96` **`2,510 ms`**（`p90 = 3,333 ms`）。
- **硬天花板算术**：在 `c2k = 2,048` 固定上限下，`2,510 ms/step` 使 8 路 P 副本即便每步 `100%` 满载，物理吞吐上限也只剩 \(8 \times 2048 / 2.51 \approx \mathbf{6,527\text{ tok/s}}\)——这就是在线有效算力被腰斩的直接物理机制。

### 线索 B（协同放大器）：L1 失效的 `141K–151K` 热请求在 `12.7%` KV 利用率下被冷请求堵死 `105–138 s`

在 KV 时间线 `t = 800–950 s`（`23:41:24–23:43:54`）处，`Pair p1` 的 `P_kv` 跌至 `12.7%–20%`、`D_run` 跌至 `0–2`，但 `P_wait` 飙升至 **`44`**。逐请求反查 `handoff.jsonl` 与 `dp0_pp0.log`：
- `P0` 在 `t = 803.7, 817.1, 822.4, 834.4, 835.9 s` 收到 `5` 条 `sticky_token_aware` 热请求（`ctx = 141K–151K`，本地 L1 已被驱逐、需 L3 回载），当时 `P0` 正在运行 `104K` 冷请求（`recv = 672.9 s`）且 HBM 仅用 `12.7%`；
- 整整 **`101` 秒（`23:42:03 → 23:43:44`）**，`P0` 一次 `load_get` 都没发，这 5 条热请求在 `Waiting` 里被活活堵了 **`122–138 s`**；
- 直到 `104K` 冷请求在 `t = 941.5 s`（`23:43:44`）完成的**同一秒**，`load_get_count = 52` 瞬间触发，5 条热请求在 `0.1–16 s` 内全部完成（`P1`/`P3` 同期发生完全相同的 `105–132 s` 群体阻塞）。
- **代码位置**：
  - `trees/kc1_glm_p16_dp4/vllm/v1/core/sched/scheduler.py`：`_producer_sjf_rem_and_eff()`（L775）、`_prepare_producer_sjf()`（L817–930）、`_load_lookahead_tokens()`（L4040–4080）。
  - 根因链路：`_load_lookahead_tokens()` 将运行中 `104K` 冷请求计入 `known` 导致 `target (8192) - known = 0`，永久关闭异步 L3 预取；同时若 `LookupKeyClient.kept` 未命中（或 `req_alloc = 150K > 2048` 进 `unpromoted_need` / 撞 `needed_blocks` 检查），SJF 误将 `150K` L3 热请求判为长于 `104K` 冷请求，锁死 L3 回载入口。

---

## 3. 已证伪/已排除的假设（新会话切勿重复踩坑）

1. **已排除“16 卡 P 端裸算力不足”**：纯冷 Warmup `UKV` 达 `13,189 tok/s`（`Base DP8` `13,723`，仅差 `-3.9%`；`P80` 甚至 `1.004×` 反超）。
2. **已排除“Base P 开了 `async_scheduling` 或 `torch.compile` 占便宜”**：核查 `base_dp8_p96/parts/p0_r0.log`，两者 P 端均为 `async_scheduling=False, enforce_eager=True, moe_backend=humming`。
3. **已排除“MooncakeStore L3 RDMA 带宽慢或导致额外重算”**：实测单 DP 秩 `load_get` 平均仅 `8.4–9.3 ms/次`（30 分钟累计仅 `31.9–45.4 s`，`< 2.8%`），按真实 `vllm:prompt_tokens_total` 统计 `L1 + L3 = 94.3%`（与 `Base DP8` `94.2%` 一致）。
4. **已排除“暴力限冷 `MaxCold=1/2` 或 `c4k+Starve120`”**：
   - `r=0.20 + c4k + Starve120` 虽将 `srv_gen` 推至 `1,050 tok/s`，但引发严重护航效应导致 `25ms∧15s` 暴跌 `-73%`；
   - `4-Fix v1 (MaxCold=1)` 的交互高分实为冻死 `47.7` 条通道把 `P96` 隐式限流成 `P48`（且 `LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1` 在 `prefetch_only` 循环中对冷请求反复调用 `get_computed_blocks()`，导致 `q/prompt` 膨胀 `8.5×–29×`、Warmup 变慢 `+11% ~ +19%`——**若在新会话重做 L3 异步预取，必须先在 `get_computed_blocks()` 之前跳过已知冷请求或避免重复计入前缀查询**）。

---

## 4. 新会话分阶段执行计划

### 基础设施与代码位置
- **32 卡集群（已配好全套环境与 `scheduler.py`）**：`28.12.131.79, 28.12.129.205, 28.12.26.57, 28.12.25.175`（SSH 端口 `36022`；先用 `~/.cursor/skills/taiji-gpu-access/scripts/probe.sh` 确认空闲）。
- **UKV 代码树（已 4 机同步）**：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4`（Python: `/dockerdata/ukv3m/venv_hk0118/bin/python`）。
- **代理与启动脚本**：
  - `/dockerdata/ukv3m/agentx_repro/scripts3m/ukv_pair_proxy_rs.py`
  - `/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_dsv32_dp4.py`
  - 当前最佳 `P96` 基线脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/run_dsv32_isl135k_p96_ukv_minl512_sticky.sh`

---

### Stage 1（首步必做，~15 分钟）：开启 `VLLM_HOST_STEP_TRACE=1` + P 端 2 s `torch.profiler` 定位 `1,247 → 2,542 ms/step` 差值去向

复制 `run_dsv32_isl135k_p96_ukv_minl512_sticky.sh` 为短跑诊断脚本（`--duration 600 --grace 120`，`TAG=p96_diag_hosttrace`），仅在 `--extra-p-env` 中追加：
```bash
VLLM_HOST_STEP_TRACE=1
```
（可选加 `--p-profiler-dir /tmp/p96_p_prof` 在 `t ≈ 300 s` 触发 2 s `dp0` `torch.profiler` 抓取）。

**Stage 1 必须回答的 4 个精确问题（跑完立刻写脚本解析日志）**：
1. **逐阶段拆解 `2,542 ms` vs `1,247 ms`**：从 `VLLM_HOST_STEP_TRACE` 的 `s.pre / s.running / sched / postdisp / wait / update / flush` 以及 Worker 侧 `r.pre / r.exec / r.post / w.isend / w.irecv` 精确读出多出来的 **`+1,300 ms/step`** 落在哪一段？
   - **重点怀疑项 ①**：`r.exec`（GPU 核函数本身变慢：如 `L = 140K–155K` 的 `fp8_fp4_mqa_logits` + `topk` + `flash_mla_sparse` 在 4 路 EP4 取 max？还是每步多条短请求混批导致 `num_reqs` 变大引起 Indexer/FlashMLA 退化？还是 D→P MPS/HBM 争抢？）；
   - **重点怀疑项 ②**：`wait` / `w.isend` / `w.irecv`（`PP0` 与 `PP1` 出现跨阶段气泡，或同组 4 个 DP 秩因 `EP4` 算力/请求数不均导致严重木桶等待？）；
   - **重点怀疑项 ③**：`sched` / `postdisp` / `update`（CPU 侧 `save_put` `54.5 ms`、`lookup` `33.8 ms`、`advance_unified_kv_archives`、C4A 块表、或 `Mooncake export` 同步卡住步进循环？）。
2. **每步实际算了多少 token？** 统计在线态 `num_scheduled_tokens` 分布（均值 / `p50` / `p90` / `==2048` 占比），核实是否大量步数远未填满 `2048`（被短请求或 `SJF` 拆碎）。
3. **核实 `23:42–23:43` 类型的 `100 s+` 热请求阻塞原因**：在 `VLLM_HOST_STEP_TRACE` 日志中加/查 `_prepare_producer_sjf` 对 L1 失效热请求的 `rem / eff / ext_hit / reserve` 值，确认究竟是 `LookupKeyClient.kept` 未完成/被驱逐、还是 `needed_blocks` 误拒、还是 `_load_lookahead_tokens` 归零导致 `0` `load_get`。
4. **对比 `Base DP8` 同期步长**：检查 `Base DP8 P96` 单步（`c4k`）实际耗时与有效 `tok/s/step`，建立苹果对苹果的算子/气泡对照表。

---

### Stage 2（按 Stage 1 证据对症下药，严禁盲猜调参）

根据 Stage 1 的实测拆解，分两条线精准修复：

1. **必修项（对应线索 B：消除 L1 失效热请求 `100 s+` 阻塞）**：
   - 修复 `_prepare_producer_sjf()` 与 `_load_lookahead_tokens()` 的协同：
     - 确保等待队列中的 L3 热请求在到达后第一时间通过 `LookupKeyClient.prefetch()` 拿到 `ext_hit` 且不被过早丢弃；
     - `_load_lookahead_tokens()` 在开启 `SJF` 时不因运行中冷请求的 `135K` 残余而归零，但**在 `prefetch_only` 扫描等待队列前先用 `sjf_keys` 直接跳过已知冷请求（`rem > 16384`）且不调用 `get_computed_blocks()`**，杜绝 `4-Fix v1/v2` 中出现的 `8.5×–29×` 重查副作用；
     - 检查 `_prepare_producer_sjf()` 中 `needed_blocks` 与 `unpromoted_need` 逻辑，确保 L3 热请求在 `P_kv < 80%` 时能够可靠触发 `load_kv_async` 预取，不再被 `104K` 冷请求堵死 `100 s+`。
2. **主战场修复项（对应线索 A：压低在线 `2,542 ms/step` 步长）——严格依据 Stage 1 拆解分支决策**：
   - 若多出的 `+1,300 ms` 在 **`sched / postdisp / update`（CPU 控制面）**：异步化对应路径（如 `save_put` / `lookup` / `archive`）；
   - 若在 **`PP0 ↔ PP1` 气泡或 `EP4` 跨 DP 木桶**：评估开启 `VLLM_PP_EXTRA_INFLIGHT_BATCHES=1`（或优化 `dp_pp_sync_batch_queue` 填充）、或在多条热/冷混批时避免把短请求拆成碎片步；
   - 若在 **`r.exec`（GPU 算子因 `c2k` + 高 `L` + 多 `num_reqs` 效率折损）**：测试 `c2k` 对冷请求与热请求解耦（或评估 `c3k / c4k` 配合已修好的 L3 预取，或排查 `fp8_fp4_mqa_logits` / `flash_mla_sparse` 在多请求混批下的核函数退化）。

---

### Stage 3（完整 1800 s + 600 s `P96` 验收标准）

修改后同步 4 机并在同套 32 卡集群跑完完整 `P96`（`duration=1800, grace=600`，`0` 错、`0` 抢占），并与 `p96_r12_popt_c2k_minl512_sticky` 及 `Base DP8 P96` 全面对标：

| 验收指标（`P96` 稳态 `[900, 1800)s`） | 当前最佳 `UKV` (`MinL512+Sticky`) | 目标门控（修通标志） | 参考：`Base DP8 P96` |
| :--- | :---: | :---: | :---: |
| **Warmup (`95` 冷请求)** | `972.4 s` | `≤ 1,000 s`（零退化） | `934.6 s` |
| **`q / prompt` 重查倍率** | `1.09×` | `≤ 1.15×`（零重查膨胀） | `~1.0×` |
| **稳态 P 端步长 (`ms/step`)** | `2,510 ms` | **`≤ 1,600 ms`** | — |
| **稳态 `D_run` / 总生成吞吐 (`tok/s`)** | `18.3` / `972.5` | **`≥ 22` / `≥ 1,100 tok/s`** | `26.8` / `1,235.2` |
| **`25ms ∧ 15s` Goodput (`tok/s`)** | `455.1 (61.0%)` | **`≥ 580 tok/s`** *(反超 `Base P96`)* | `568.2 (50.7%)` |
| **`25ms ∧ 30s` Goodput (`tok/s`)** | `706.3 (80.2%)` | **`≥ 850 tok/s`** *(逼近 `Base P96`)* | `953.0 (76.5%)` |
