# 64 卡 `DeepSeek-V4-Pro` AgentX 统一显存水位 (`0.90`) 四组全景对比报告：`4P4D Baseline` vs `4P4D UKV` vs `5P3D Baseline` vs `5P3D UKV`（2026-11-15）

本报告统一汇总 **64 卡 H20-3e 集群**（8 台 × 8 卡，头节点 `28.12.27.89`）、**`DeepSeek-V4-Pro`（61 层 + MTP $k=2$）+ Humming W4A8 MoE + TP 切分**、且 Decode 显存水位严格对齐 **`gpu_memory_utilization = 0.90`** 下的四组完整矩阵实验数据：

1. **组 1 — `4P4D Baseline`（原生非守恒 vLLM）**：`P256 / P320 / P384` 三档全量压测（`E8m_u90_4p4d_p{256,320,384}`）
2. **组 2 — `4P4D UKV`（对称守恒池 `hg11` 全栈）**：`P256 / P320 / P384` 三档全量压测（`ukvhg11_fs_4p4d_p{256,320,384}`）
3. **组 3 — `5P3D Baseline`（原生非守恒 vLLM `H8m`）**：`P256 / P320 / P384` 三档全量压测（`H8m_u90_5p3d_p{256,320,384}`）
4. **组 4 — `5P3D UKV (P2-Imp v2)`（源端预置换 + `0-token` OOB 直通导入，`hg14`）**：`P320` 最终版 `ukvhg14_p2imp_v2_r3_5p3d_p320`（另附上一代两跳版 `B3` `ukvhg13_c4a_b3_5p3d_p320` 索引）

> 判定准则：单次运行波动参考约 $\pm 2\%$，统一以 **$|\Delta| > 3\%$** 作为显著差异判定阈值。
>
> **最新进展更新（2026-11-16）**：在此报告基础上已进一步落地 **`hg15`（D 侧 `50 GiB/机` 原位 Host Swap + `5P3D P2-Imp v3`：计算/租约配额解耦 + C4A CoW 本地 APC + OOB 置换切穿）**，`5P3D UKV (P320)` 完成请求数进一步升至 **`7,755` 条（全场第一）**、全窗口吞吐升至 **`2,764.40 tok/s`（后半稳态 `3,789.3 tok/s`）**、TTFT p50 压至 **`18.68 s`（全场最快）**、TTFOT 均值压至 **`62.65 s`（全场最快）**，且 **`ukv_preempted` 杀流重提与 `P3/P4` HTTP 500 均彻底归零**。完整演进与总表请见 [`SUMMARY_ukv_5p3d_and_4p4d_full_optimization_20261116.md`](SUMMARY_ukv_5p3d_and_4p4d_full_optimization_20261116.md)。

---

## 1. 全局核心结论

1. **同拓扑 `5P3D` 正面对决（`P320`）：`5P3D UKV (P2-Imp v2)` 对 `5P3D Baseline` 实现压倒性全面碾压**：
   - 在 `5P3D` 拓扑下，原生 `5P3D Baseline` 的 3 台 D 从 `P256` 起便彻底撞死 **`98.9%` 均值 / `100.0%` 峰值**显存墙（每台 D 满载仅能容纳 `~68` 条流，且先预留后拉取机制导致在 `P320` 下有 **`193.8` 条已预留请求卡在 D 门口排队**、触发 **`419` 次抢占**）；
   - **`5P3D UKV (P2-Imp v2)`** 凭借 40% 部分驻留 + 源端 C4A 预置换 + `0-token` OOB RDMA 直通，在同拓扑 `P320` 下对 `5P3D Baseline` 取得悬殊优势：
     - **后半稳态 `[900, 1800)s` 输出吞吐提升 `+43.6%`（`3,682.3` vs `2,547.8 tok/s`，引擎实测 `3,573.5` vs `2,490.4 tok/s` `+43.5%`）**；
     - **稳态 `[300, 1800)s` 吞吐提升 `+44.3%`（`3,569.2` vs `2,473.5 tok/s`）**，**全窗口吞吐提升 `+39.2%`（`2,689.3` vs `1,932.5 tok/s`）**，完成请求数多 **`+36.7%`（`7,433` vs `5,438` 条）**；
     - **客户端 TTFT p50 快 `-60.7%`（`23.40` vs `59.50 s`）**，**TTFOT 均值快 `-45.1%`（`69.24` vs `126.19 s`）**，**ITL 快 `-31.3%`（`57.87` vs `84.25 ms`）**，**请求总时延 p50 快 `-40.6%`（`57.93` vs `97.60 s`）**！
2. **同拓扑 `4P4D` 正面对决：`4P4D UKV` 全面反超 `4P4D Baseline`**：
   - 在 `P320` / `P384` 下，`4P4D UKV` 后半稳态 `[900, 1800)s` 反超 `4P4D Baseline` **`+14.0%`（`4,041.7` vs `3,544.0 tok/s`）** 与 **`+17.4%`（`3,841.9` vs `3,271.2 tok/s`）**，全窗口吞吐反超 **`+11.4%` / `+14.5%`**，ITL 缩短 **`-46.4%` / `-51.6%`**，总时延 p99 缩短 **`-31.4%` / `-36.7%`**。
3. **跨拓扑对比（`5P3D UKV` vs `4P4D Baseline`）**：
   - 原生 vLLM 从 `4P4D` 切为 `5P3D` 时因少 1 台 D 导致吞吐暴跌 **`-23% ~ -28%`**；而 **`5P3D UKV (P2-Imp v2)`** 不仅未崩盘，反而在少 1 路解码器（3D vs 4D）的前提下**全窗口吞吐反超 `4P4D Baseline` `+7.1%`（`2,689.3` vs `2,510.5 tok/s`）**，且在所有 UKV 配置中取得最快的 **`TTFT p50 = 23.40 s`** 与全场最佳 **`TTFOT 均值 = 69.24 s`**。

---

## 2. `P320` 四组横向全景对比（`4P4D` & `5P3D`：Baseline vs UKV）

全部实验均运行标准 `inferencex-agentx-mvp`（`concurrency=320`、`duration=1800s + grace=600s`、`seed=42`、`--burst-phase-starts`、`max-context-length=262144`）。

| 指标维度（64 卡 `P320`，`util=0.90`） | **组 1：`4P4D Baseline`**<br>`E8m_u90_4p4d_p320` | **组 2：`4P4D UKV (hg11)`**<br>`ukvhg11_fs_4p4d_p320` | **组 3：`5P3D Baseline`**<br>`H8m_u90_5p3d_p320` | **组 4：`5P3D UKV (P2-Imp v2)`**<br>`ukvhg14_p2imp_v2_r3_5p3d_p320` | **`5P3D`: UKV vs Base 增益** |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **物理拓扑（P / D 路数）** | `4P + 4D`（`PP2×TP4`） | `4P + 4D`（`PP2×TP4`） | `3 Pair + 2 单机P`（`3D`） | `3 Pair + 2 Import-P`（`3D`） | 同 `5P + 3D` 硬件 |
| **客户端错误 / 引擎致命错误** | `0 / 0` | `0 / 0` | `0 / 0` | **`0 / 0`** | 零错误 |
| **稳态 `[300, 1800)s` Decode 抢占数** | `632` | **`0`** | `419`（全窗 `545`） | **`15`**（透明续跑 `0` 中断） | **`-96.4%`** |
| **全窗口完成请求数（`0–2400s`）** | `7,262` | **`7,500`** | `5,438` | **`7,433`** | **`+36.7%`（`+1,995` 条！）** |
| **全窗口输出吞吐（`tok/s`）** | `2,510.51` | **`2,795.53`** | `1,932.51` | **`2,689.29`** | **`+39.2%`（且超 4D Base `+7.1%`）** |
| **稳态 `[300, 1800)s` 吞吐（`tok/s`）** | `3,446.8` | **`3,763.0`** | `2,473.5`（引擎 `2,441.4`） | **`3,569.2`**（引擎 **`3,489.2`**） | **`+42.9% ~ +44.3%`** |
| **稳态 `[600, 1500)s` 吞吐（`tok/s`）** | `3,441.8` | — | `2,439.9`（引擎 `2,419.2`） | **`3,643.8`**（引擎 **`3,579.6`**） | **`+48.0% ~ +49.3%`** |
| **后半稳态 `[900, 1800)s`（`tok/s`）** | `3,544.0` | **`4,041.7`** | `2,547.8`（引擎 `2,490.4`） | **`3,682.3`**（引擎 **`3,573.5`**） | **`+43.5% ~ +44.5%`** |
| **`25–30m` / 峰值 5m 窗口（`tok/s`）** | `3,727.3` | **`4,216.6`** | `2,705.1`（引擎 `2,579.5`） | **`3,696.9`**（`20–25m` 实测） | **`+36.7% ~ +43.3%`** |
| **客户端 TTFT p50 / 均值（`s`）** | **`19.74 / 29.81`** | `41.40 / 52.68` | `59.50 / 64.50` | **`23.40 / 41.27`** | **`-60.7% / -36.0%`** |
| **客户端 TTFOT 均值 / p90（`s`）** | `91.23 / 201.73` | `72.79 / 117.23` | `126.19 / 231.80` | **`69.24 / 128.04`** | **`-45.1% / -44.8%`** |
| **客户端 ITL 均值 / p50（`ms`）** | `79.04 / 78.36` | **`42.39 / 43.58`** | `84.25 / 82.71` | **`57.87 / 58.30`** | **`-31.3% / -29.5%`** |
| **客户端总时延 p50 / p99（`s`）** | `54.97 / 524.51` | `— / 359.60` | `97.60 / 567.77` | **`57.93 / 435.60`** | **`-40.6% / -23.3%`** |
| **D 池 KV 均值（峰值）** | `98.9%` (`100.0%`) | **`54.3%`** (`90.6%`) | `98.9%` (`100.0%`) | **`75.3%`** (`100.0%`) | **`-23.6 pp`** |
| **D 门口阻塞排队总条数 `D_wait`** | `90.5` 条 | **`~10` 条** | **`193.8` 条**（严重拥塞） | **`~7` 条** | **`-96.4%`** |

---

## 3. 原生 Baseline 全并发梯度对照（`P256 / P320 / P384`：`4P4D` vs `5P3D` vs `4P4D UKV`）

下表完整展示 `5P3D Baseline` 在 `P256 / P320 / P384` 三档并发下的退化轨迹，以及与 `4P4D Baseline`、`4P4D UKV` 的全梯度对比：

| 指标维度（`util=0.90`） | **`5P3D Base`**<br>`P256` | **`5P3D Base`**<br>`P320` | **`5P3D Base`**<br>`P384` | **`4P4D Base`**<br>`P256 / P320 / P384` | **`4P4D UKV`**<br>`P256 / P320 / P384` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **全窗口输出吞吐（`tok/s`）** | `1,955.66` | `1,932.51` | `1,822.82` | `2,852.5 / 2,510.5 / 2,303.4` | `2,789.0` / **`2,795.5`** / **`2,637.6`** |
| **全窗口完成请求数（`reqs`）** | `5,205` | `5,438` | `5,037` | `7,502 / 7,262 / 6,635` | `7,171` / **`7,500`** / **`7,057`** |
| **后半稳态 `[900, 1800)s`（`tok/s`）** | `2,544.3` | `2,547.8` | `2,304.3` | `3,987.6 / 3,544.0 / 3,271.2` | `3,875.7` / **`4,041.7`** / **`3,841.9`** |
| **稳态 `[300, 1800)s`（`tok/s`）** | `2,542.6` | `2,473.5` | `2,269.7` | `3,939.2 / 3,446.8 / 3,101.7` | `3,798.6` / **`3,763.0`** / **`3,538.6`** |
| **引擎实测 `[900, 1800)s`（`tok/s`）** | `2,426.7` | `2,490.4` | `2,245.5` | `— / 3,408.9 / —` | — |
| **客户端 TTFT p50 / 均值（`s`）** | `26.85 / 30.91` | `59.50 / 64.50` | `104.23 / 106.80` | `8.7* / 19.74 / —` | `— / 41.40 / —` |
| **客户端 TTFOT 均值 / p90（`s`）** | `102.25 / 192.69` | `126.19 / 231.80` | `174.25 / 280.92` | `64.7/150.5` · `91.2/201.7` · `122.3/254.1` | **`49.3/83.7`** · **`72.8/117.2`** · **`104.6/175.5`** |
| **客户端 ITL 均值 / p50（`ms`）** | `83.91 / 82.48` | `84.25 / 82.71` | `87.63 / 86.43` | `51.8 / 79.0 / 85.3` | **`41.2 / 42.4 / 41.3`** |
| **客户端总时延 p50 / p99（`s`）** | `63.38 / 594.56` | `97.60 / 567.77` | `144.97 / 687.45` | `409.4 / 524.5 / 589.1` (p99) | **`357.3 / 359.6 / 372.9`** (p99) |
| **D 池 KV 均值（峰值）** | `98.9%` (`100%`) | `98.9%` (`100%`) | `98.8%` (`100%`) | `82.9%` / `98.9%` / `98.9%` | **`50.7% / 54.3% / 51.2%`** |
| **P 池 KV 均值（`[900, 1800)s`）** | `26.7%` | `54.0%` | `82.5%` | `— / 36.7% / —` | `— / 64.5% / —` |
| **D 在跑 `D_run` / 排队 `D_wait`** | `202.0` (`67.3/D`) / `77.5` | `209.1` (`69.7/D`) / **`193.8`** | `200.7` (`66.9/D`) / **`294.2`** | `— / 271.8 (67.9/D) / 90.5` | `— / 156.0 (39.0/D) / ~10` |
| **`[300, 1800)s` Decode 抢占数** | `445` (全窗 `531`) | `419` (全窗 `545`) | `393` (全窗 `482`) | `0 / 632 / 570` | **`0 / 0 / 0`** |

> **机理洞察（为什么原生 `5P3D Baseline` 在高并发下连 TTFT 都崩到 `59.5s -> 104.2s`？）**：
> 原生 vLLM 采用 `mc_proxy.py` 的 **“先向 D 申请预留 KV 槽位、D 有空位后再去拉 P”** 协议。3 台原生 `0.90` D 的物理显存总容量最多只能装下 `3 × 69 ≈ 207` 条会话的全量 KV；因此在 `P256 / P320 / P384` 下，3 台 D 早在 `P256` 就全部撞死 `98.9%–100%` 显存墙，导致多出来的 **`78` 条（`P256`）$\rightarrow$ `194` 条（`P320`）$\rightarrow$ `294` 条（`P384`）** 请求全部被堵死在 `D_wait` 队列里等待前面长会话释放显存，连首字 TTFT 都被反向拖慢至 `59.5 s` 与 `104.2 s`！而 **Unified KV** 将单台 D 的主稀疏层显存需求压缩并把冷页留在 P 池，使 3 台 D 直到 `80+/D`（`240+` 条在跑）依然畅通无阻，彻底消除了这道 `D` 侧容量死锁墙。

---

## 4. 原始数据目录、代码树与启动脚本全地址索引

以下路径均位于太极集群头节点 **`28.12.27.89`**（端口 `36022`）及本地工作区 `/dockerdata/vllm-unified-memory-pool` / `/dockerdata/wt-ukv-hg`：

### 4.1 组 1：`4P4D Baseline`（原生非守恒 vLLM `E8m`，`util=0.90`）
- **原始压测产物目录**（`28.12.27.89`）：
  - `P256`：`/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/humtp_u90_4p4d_Y/E8m_u90_4p4d_p256/`
  - `P320`：`/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/humtp_u90_4p4d_Y/E8m_u90_4p4d_p320/`
  - `P384`：`/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/humtp_u90_4p4d_Y/E8m_u90_4p4d_p384/`
  - 总控日志：`/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/humtp_u90_4p4d_Y/orchestrator.log`
- **代码树与启动脚本**（`28.12.27.89`）：
  - 代码树：`/dockerdata/vllm_main_ab12`（Python：`/dockerdata/.vllm_main/bin/python`）
  - 脚本：`/dockerdata/ukv3m/agentx_repro/setup/launch_main_formal.sh`、`/dockerdata/ukv3m/agentx_repro/scripts12n/{run_group.sh,run_case_12n.py,start_main.sh,common12n.env}`

### 4.2 组 2：`4P4D UKV`（对称守恒池 `hg11` 全栈，`util=0.90`）
- **原始压测产物目录**（`28.12.27.89`）：
  - `P256 / P320 / P384`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/ukvhg11_fs_4p4d_p{256,320,384}/`
- **代码树与启动脚本**（`28.12.27.89`）：
  - 冻结树：`/dockerdata/ukv3m/agentx_repro/trees/hg11`（Python：`/dockerdata/ukv3m/venv/bin/python`）
  - 脚本：`/dockerdata/ukv3m/agentx_repro/runs4p4d/launch_chain_ukvhg11_fullstack_4p4d.sh`、`/dockerdata/ukv3m/agentx_repro/scripts3m/{run_pairs.py,ukv_pair_proxy_rs.py,pair_up.sh,start_3m.sh,common_mtp_burst_oobnp_s256_fullstack.env}`

### 4.3 组 3：`5P3D Baseline`（原生非守恒 vLLM `H8m`，`util=0.90`）
- **原始压测产物目录**（`28.12.27.89`）：
  - `P256`：`/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/humtp_u90_5p3d_Y/H8m_u90_5p3d_p256/`
  - `P320`：`/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/humtp_u90_5p3d_Y/H8m_u90_5p3d_p320/`
  - `P384`：`/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/humtp_u90_5p3d_Y/H8m_u90_5p3d_p384/`
  - 总控日志：`/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/humtp_u90_5p3d_Y/orchestrator.log`
- **代码树与启动脚本**（`28.12.27.89` & 本地）：
  - 代码树：`/dockerdata/vllm_main_ab12`（Python：`/dockerdata/.vllm_main/bin/python`）
  - 集群下发脚本：`/dockerdata/ukv3m/agentx_repro/setup/launch_main_5p3d_u90_sweep.sh`（本地备份：`/dockerdata/wt-ukv-hg/pd_dsv4_run/scripts3m_p2imp/launch_main_5p3d_u90_sweep.sh`）
  - 编排与引擎脚本：`/dockerdata/ukv3m/agentx_repro/scripts12n/{run_group.sh,run_case_12n.py,start_main.sh,mc_proxy.py,store_12n.sh}`

### 4.4 组 4：`5P3D UKV`（源端预置换 + `0-token` OOB 直通导入 `hg14`，`P320`）
- **原始压测产物目录**（`28.12.27.89`）：
  - **最终版 `P2-Imp v2`（`hg14`）**：`/dockerdata/ukv3m/agentx_repro/runs4p4d/ukvhg14_p2imp_v2_r3_5p3d_p320/`
  - M2 `2P1D` 门禁探针产物：`/dockerdata/ukv3m/agentx_repro/runs4p4d/m2_gate_hg14_p2imp_v2/`
  - 上一代两跳 Store 版 `B3`（`hg13`）：`/dockerdata/ukv3m/agentx_repro/runs4p4d/ukvhg13_c4a_b3_5p3d_p320/`
- **代码树与启动脚本**（`28.12.27.89` & 本地）：
  - 集群冻结树：`/dockerdata/ukv3m/agentx_repro/trees/hg14`（源开发树：`/dockerdata/wt-ukv-hg`）
  - 启动脚本与配置：`/dockerdata/ukv3m/agentx_repro/runs4p4d/launch_5p3d_p320_p2imp_v2_r3.sh` + `/dockerdata/ukv3m/agentx_repro/scripts3m/common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp.env`
  - 编排与代理脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/{run_pairs.py,pair_up_2p.sh,start_3m.sh,ukv_pair_proxy_rs.py}`（本地备份：`/dockerdata/wt-ukv-hg/pd_dsv4_run/scripts3m_p2imp/`）

### 4.5 关联专题报告索引（工作区 `pd_dsv4_run/`）
- `4P4D` 超越 Baseline 与 `5P3D` 初探：[`pd_dsv4_run/RESULTS_ukv_surpass_baseline_u90_and_5p3d_20261113.md`](RESULTS_ukv_surpass_baseline_u90_and_5p3d_20261113.md)
- C4A 导出先于置换 + Worker NIXL 屏障报告（`B3`）：[`pd_dsv4_run/RESULTS_ukv_c4a_export_before_swap_20261114.md`](RESULTS_ukv_c4a_export_before_swap_20261114.md)
- `5P3D` 源端预置换 + `0-token` OOB 直通导入计划与报告（`hg14`）：[`pd_dsv4_run/PLAN_ukv_5p3d_zero_token_oob_import_20261115.md`](PLAN_ukv_5p3d_zero_token_oob_import_20261115.md)、[`pd_dsv4_run/RESULTS_ukv_5p3d_zero_token_oob_import_20261115.md`](RESULTS_ukv_5p3d_zero_token_oob_import_20261115.md)
