# DeepSeek-V4-Pro `5P3D` HiSparse 高并发吞吐断崖根因剖析与 vLLM 上游现状报告（2026-11-17）

关联基线规范：[`pd_dsv4_run/BASELINE_NIXL_SPEC_ab12_and_pr53592_20261115.md`](BASELINE_NIXL_SPEC_ab12_and_pr53592_20261115.md)  
前序 `0.93` 水位报告：[`pd_dsv4_run/agentx_12node_20261103/report_agentx_64card_hisparse_humming_detail.html`](agentx_12node_20261103/report_agentx_64card_hisparse_humming_detail.html)  
实测归档目录：`28.12.25.81:/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/nixl_5p3d_hs_20261117/`

---

## 0. 核心结论摘要

在 64 卡 `H20-3e`（`5P3D`、`PP1 × TP8`、`MAIN_EP=0`、`gpu_memory_utilization=0.90`、NIXL 两阶段拉取、`1800s` 发送窗口）统一基线压测中，开启 HiSparse 后出现了显著的**并发工作点分叉**：
- **`P192`（未越界区）**：HiSparse 全程 `0` 抢占，稳态 `[900, 1800)s` 输出吞吐从 Baseline 的 `2,985.2 tok/s` 提升至 **`3,449.7 tok/s`（+15.6%）**，TTFT 从 `28.98 s` 暴降至 **`7.60 s`（−73.8%）**。
- **`P256` / `P384`（越界触发抢占区）**：`P256` HiSparse 在前 19 分钟跑出 **`3,548–3,846 tok/s`（领先 Baseline +16%）**，但在第 20 分钟预填充积压排空、并发集中涌入 D 端触及 `100%` 显存水位并触发仅 **42 次抢占**后，实时吞吐瞬间腰斩至 **`1,428–1,926 tok/s`**，导致 `[900, 1800)s` 稳态均值跌至 **`2,396.1 tok/s`**（低于 Baseline 发生 299 次抢占时的 `3,075.4 tok/s`）。

经逐秒指标追踪与源码审计，确认**实验执行与硬件状态完全健康（0 错误、0 交接失败、热缓冲命中率 95.7%–96.1%）**；造成倒挂的根本原因是 **HiSparse 在 P/D 分离架构下的“D 端抢占恢复断层”**：
1. **触发条件（闭环瓶颈转移 + `0.90` 水位缩池）**：`util=0.90` 将单台 HiSparse D 的共享 GPU 池从 `0.93` 时的 `23.21 GiB`（`73,971` 块，上限 `~72` 条/D）缩减 `-18.1%` 至 **`19.02 GiB`（`60,613` 块，上限 `~58–60` 条/D，3D 合计 `~175` 条）**。前 19 分钟的高吞吐排空 P 队列后，`~240` 条活跃会话集中压向 3 台 D，越过 `175` 条红线触发抢占。
2. **崩盘机制（异构分组键失配 $\rightarrow$ 0 Store 命中 $\rightarrow$ D 端 20 秒级全量 Eager 重算锯齿死循环）**：
   - Baseline D 与 P 的缓存分组一致（均为 5 组 `@group:0..4`），被抢占后直接从 `MooncakeStore` 毫秒级拉回前缀（`load_get:ok = 1,581` 次，`826 GB`），不破坏解码流水线；
   - HiSparse D 将缓存重排拆分为 11+ 个异构组，导致与 P 写入 `MooncakeStore` 的 `@group:{id}` 键空间完全失配（`8,346` 次 `lookup_exists`，**`load_get:ok = 0`**），同时 100% 满载下 GPU 驻留组块被立即复用导致本地前缀命中也为 `0`（即便 256 GiB 主机池仅用 `9%`、C4 块完好无损，也因混合协调器全组交集规则连坐作废）；
   - 被抢占的 `~90K` token 请求被迫在仅配置了 `max_num_batched_tokens=2048` 与 `FULL_DECODE_ONLY` 静态图的 Decode 实例上**从 0 开始本地分块重算（~47 步）**，连续 18–24 秒强制整批解码跌出 CUDA Graph 回退至慢速 Eager 模式（单步从 `43 ms` 飙升至 `~420 ms`，`ITL max = 6,135.5 ms`）并伴随每步脏页写回风暴，把单 D 吞吐从 `1,200 tok/s` 砸至 `~200 tok/s`。
3. **vLLM 最新上游现状**：截至 2026-11-17，该缺陷在 **vLLM 最新上游 `main`（`89e860de00`）** 及 **[PR #53592](https://github.com/vllm-project/vllm/pull/53592) 最新提交（`be8d9705`）** 中**依然 100% 存在、尚未解决**。相关的语义区域键基础改造 [PR #55217](https://github.com/vllm-project/vllm/pull/55217) 与点对点导入 [PR #66502](https://github.com/vllm-project/vllm/pull/66502) 均处于 Open 未合入状态，且尚未覆盖抢占后的跨布局 Store 恢复与角色感知重调度。

---

## 1. 宏观系统机理剖析

在采用“两阶段拉取式路由 + 异构分层键值缓存（GPU 驻留池 + 主机内存池）”的闭环分离式推理系统中，高并发下的吞吐断崖由两重通用机制耦合而成：

### 1.1 闭环排队网络的瓶颈迁移（Bottleneck Migration）
在固定并发度 \(N\) 的闭环会话负载与“预填充返回后才向解码端申请显存”的拉取协议下，系统总在途请求满足守恒关系 \(N = L_{\text{prefill}} + L_{\text{decode}}\)。
- 当解码端未开启分层卸载时，单请求 GPU 显存占用高，解码端自身构成并发限流阀，使大量请求滞留在等待队列或预填充侧；
- 开启分层卸载后，单请求 GPU 显存占用下降逾半，解码端在起步阶段以更高吞吐加速消化请求，从而排空预填充侧的排队缓冲。一旦 \(L_{\text{prefill}} \to 0\)，几乎全部 \(N\) 条并发直接压向解码端；若 GPU 显存预算水位下调使解码端共享池容量上限低于 \(N\)，系统便会在预填充队列排空的临界时刻集中触及 100% 显存墙并触发抢占。

### 1.2 异构缓存布局下的抢占恢复退化（Preemption Recovery Degradation）
解码端触及 100% 显存水位本身并不必然导致吞吐崩盘，决定稳态吞吐是否坍塌的关键在于**抢占发生后的恢复路径复杂度**：
- **同构布局的 \(O(1)\) 计算恢复**：当预填充与解码端的缓存分组结构同构时，被抢占请求可通过全局键值存储按块哈希直接拉回全部历史状态，无需在解码端重跑前向计算，解码器维持纯解码静态图高速执行。
- **异构重排布局的 \(O(L)\) 动态图重算雪崩**：当分层卸载拆解并重排了解码端的缓存分组时，若存储层仍采用“节点本地分组编号”寻址，会导致跨角色存储键失配；叠加混合缓存协调器的“全分组交集命中”约束与专用解码器的“单步小 Token 预算 + 纯解码静态图”配置，单次长序列抢占就会演变为持续数十个步长的图外动态执行（Eager Execution）与主机写回风暴，造成严重的队头阻塞与全批连坐降速。

---

## 2. 64 卡 `5P3D` 压测数据实证核查

### 2.1 实验配置与健康度核验
- **集群与拓扑**：8 台 × 8 卡 `H20-3e`（头节点 `28.12.25.81`），`5P3D`（`B8m`），`PP1 × TP8`，`MAIN_EP=0`，`gpu_memory_utilization=0.90`，`Model Runner V2`，`MTP k=2`，P/D 均为 `Humming W4A8`，`retention=2048`，`1800 GB` Mooncake Store，`1800s` 发送 + `600s` grace。
- **运行健康度核验（全部通过）**：
  - `B8m_5p3d_hs_nixl_p256`、`B8m_5p3d_base_nixl_p256`、`B8m_5p3d_hs_nixl_p192` 全程 `profiling_errors = 0`、`nixl_xfer_failures = 0`、`nixl_p_expired = 0`、`proxy_prefill_failures = 0`、`NVIDIA XID = 0`。
  - `hs_p256` 三台 D（`d0/d1/d2`）的热缓冲命中率分别为 **`96.06% / 95.73% / 95.52%`**（`Miss Rate = 3.94%–4.48%`），与 `hs_p192` 及历史 `0.93` 报告完全一致。

### 2.2 显存池容量账本对比（`0.93` vs `0.90`）

对比 `d0_r0.log` 启动实测日志（`vllm/v1/hisparse/layout.py:442`）：

| 维度（单台 `TP8` Decode 实例） | 旧报告 HiSparse D (`util=0.93`) | 本轮 Baseline D (`util=0.90`) | **本轮 HiSparse D (`util=0.90`)** |
| :--- | ---: | ---: | ---: |
| 可用 GPU KV 池显存 | `23.21 GiB` | `19.55 GiB` | **`19.02 GiB` (−18.1%)** |
| 共享 GPU 池物理块数 (`num_blocks`) | `73,971` 块 | — | **`60,613` 块 (−18.1%)** |
| 主机 `/dev/shm` 固定源池 | `255.8 GiB` (`244,922` 块) | — | **`255.8 GiB` (`244,922` 块)** |
| 90% 切换水位 (`transition_watermark`) | `7,397` 空闲块 | — | **`6,061` 空闲块** |
| 单条在跑请求平均 GPU 池占比 | `~1.30%` | `~3.65%` | **`~1.67%`** |
| **单 D 无抢占最大并发（3D 合计）** | **~72 条/D（~216 条）** | **~27 条/D（~81 条）** | **~58 条/D（~175 条）** |

### 2.3 分阶段与逐分钟演化对比：第 20 分钟精确相变

汇总 `P192`、`P256`、`P384` 各档位在 `1800s` 正式发压期（`0–30m`）的关键指标：

| 档位与统计区间 | `P_wait` 均值 | `D_run` 合计 (`每 D`) | `D_cap` 等待 | **D GPU KV 均值** | **`pending` 回写页** | D 抢占数 | `ITL` 均 / p99 / **max (ms)** | **3D 输出吞吐 (tok/s)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`base_p192` (`15–30m`)** | 40.8 | 79.2 (`26.4`) | 51.5 | **97.1%** | 0.0 | 212 | 27.2 / — / — | 2,985.2 |
| **`hs_p192` (`15–30m`)** | 15.6 | **126.0 (`42.0`)** | **0.0** | **69.6%** | **3.3** | **0** | 37.5 / 47.3 / **64.5** | **3,449.7 (+15.6%)** |
| **`base_p256` (`15–30m`)** | 111.4 | 79.5 (`26.5`) | 59.1 | **96.7%** | 0.0 | **299** | **26.6** / 40.1 / **101.9** | **3,075.4** |
| **`hs_p256` 前段 (`10–19m`)** | 97.5 $\rightarrow$ 13.7 | **127–155 (`~47`)** | **0.0–1.1** | **67.8%–84.7%** | **3.1–4.7** | **0** | ~44 / — / — | **3,464 – 3,846 (+16%)** |
| **`hs_p256` 后段 (`20–30m`)** | **13.7–19.1** | **141–166 (`~53`)** | **47–109** | **89.2%–94.7%** | **18.2–31.5** | **42** | 68.5 / 176.9 / **6,135.5** | **1,428 – 1,926 (−50%)** |
| **`hs_p256` 稳态汇总 (`15–30m`)** | 43.4 | 150.3 (`50.1`) | 60.5 | **87.2%** | 18.5 | 42 | 68.5 / 176.9 / **6,135.5** | **2,396.1 (−22.1%)** |
| **`base_p384` (`15–30m`)** | 335.2 | 76.8 (`25.6`) | 29.8 | 90.3% | 0.0 | 129 | 24.9 / — / — | **3,087.9** |
| **`hs_p384` (`15–30m`)** | 269.0 | 142.5 (`47.5`) | 67.5 | 80.7% | 15.6 | 30 | 53.6 / — / — | **2,434.3 (−21.2%)** |

`B8m_5p3d_hs_nixl_p256` 在第 `13–29m` 的逐分钟轨迹清晰记录了断崖发生的全过程：

```text
min=13.0  gen=3846.2 tok/s  D_run=149.3  D_kv=76.8%  D_cap=  0.0  pend= 4.0  host=7.4%  pre=0
min=14.0  gen=3803.0 tok/s  D_run=150.8  D_kv=78.5%  D_cap=  0.1  pend= 4.0  host=7.6%  pre=0
min=15.0  gen=3723.4 tok/s  D_run=142.7  D_kv=76.2%  D_cap=  0.0  pend= 3.8  host=7.6%  pre=0
min=18.0  gen=3547.8 tok/s  D_run=128.8  D_kv=68.7%  D_cap=  0.0  pend= 3.2  host=6.8%  pre=0
min=19.0  gen=3464.1 tok/s  D_run=155.2  D_kv=84.7%  D_cap=  1.1  pend= 4.7  host=8.5%  pre=0
--- [第 20 分钟：P 端排队从 97.5 排空至 13.7，活跃请求涌入 D 突破 ~175 条上限] ---
min=20.0  gen=1926.1 tok/s  D_run=166.4  D_kv=94.6%  D_cap= 47.3  pend=18.2  host=9.2%  pre=2
min=21.0  gen=1732.2 tok/s  D_run=158.3  D_kv=94.6%  D_cap= 82.2  pend=20.1  host=9.5%  pre=4
min=22.0  gen=1509.3 tok/s  D_run=141.3  D_kv=89.2%  D_cap=108.8  pend=31.5  host=8.6%  pre=5
min=24.0  gen=1456.6 tok/s  D_run=153.2  D_kv=93.4%  D_cap= 89.1  pend=27.5  host=9.1%  pre=3
min=27.0  gen=1428.2 tok/s  D_run=156.5  D_kv=93.8%  D_cap=103.0  pend=26.4  host=9.1%  pre=3
```

---

## 3. 微观代码根因：单次抢占如何演变为 20 秒全实例吞吐坍塌？

对比 `base_p256` 与 `hs_p256` 的 Prometheus 计数器与 `d1` 2 秒级采样轨迹，完整还原故障链如下：

### 3.1 环节一：NIXL 一次性拉取语义消费完毕
请求首次从 P 交接至 D 时，`NixlPullConnectorScheduler`（`vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py:191`）在拉取完成后立即将 `request.kv_transfer_params["do_remote_prefill"] = False` 并通知 P 释放租约。此后若该请求在 D 上被抢占，**无法再次通过 NIXL 从 P 拉取 KV**。

### 3.2 环节二：`MooncakeStoreConnector` 因异构分组编号失配 100% 假未命中
当被抢占请求在 `Scheduler._preempt_request`（`vllm/v1/core/sched/scheduler.py:1934-1954`）中被重置 `num_computed_tokens = 0` 并放回 `self.waiting` 队首重新调度时，D 侧 `MultiConnector` 会依次向子连接器查询 `get_num_new_matched_tokens`：
- **在 `base_p256`（不开 HiSparse）中**：P 与 D 的 KV 分组完全一致（均为 5 个组 `@group:0..4`）。因此 `base_p256` 的 3 台 D 在 `[900, 1800)s` 发生 `299` 次抢占时，通过 `MooncakeStoreConnector` 成功执行了 **`1,581` 次 `load_get:ok`（拉回 `826.1 GB` 前缀，均耗时仅 `168.5 ms`）**，无需本地重算即恢复解码，单轮验证耗时稳如磐石（`63 ms/step`，`ITL max = 101.9 ms`）。
- **在 `hs_p256`（开启 HiSparse）中**：
  1. `mooncake/store/worker.py:1725` 检测到 `hisparse_host_num_blocks is not None` 时强制回退至 `rank_local` 布局；
  2. `mooncake/store/layout.py:92` 构造的 `PoolKey` 硬编码了本地分组下标 `@group:{key_metadata.group_id}`；
  3. `vllm/v1/hisparse/layout.py:249`（`_lay_out_hisparse_groups` 与 `_split_group_to_block`）在 HiSparse D 上把 30 层 C4 拆为 `@group:0`（`HISPARSE_SOURCE`），把 16 层 C128 与 15 层 Indexer 合并为 `@group:1`（`HISPARSE_INDEXER`），并把其余 SWA/MTP 组按 `block_bytes` 切碎为多个独立组，**导致组数、组号及每组包含的层与 P 写入 Store 的 `@group:0..4` 完全错位**；
  4. 实测 `hs_p256` 的 3 台 D 在 `[900, 1800)s` 内共向 Store 发起 **`8,346` 次 `lookup_exists:ok`（查询 3.0 亿个 key），但 `load_get:ok = 0` 次（恢复字节数 `0`）**！

### 3.3 环节三：本地 `HybridKVCacheCoordinator` 全组交集规则导致主机池缓存连坐作废
抢占发生时，D 的 256 GiB 主机池实际占用率仅 **`8.6%–11.1%`**，被抢占请求的 30 层 C4 主机块其实仍完好驻留在主机池中。但由于抢占发生在共享 GPU 池 `100.0%` 满载时刻，GPU 上的未卸载组（`@group:1` Indexer/C128 及 SWA 组）一经释放立即被其他请求覆写；`HybridKVCacheCoordinator` 要求所有 `prefix_cacheable` 组同时命中，于是本地前缀命中 `vllm:prefix_cache_hits_total` 也直接归 **`0`**。

### 3.4 环节四：D 端 `FULL_DECODE_ONLY` 图外 Eager 重算锯齿死循环
外部 Store 与本地缓存双双归 `0` 后，D 被迫在本地从第 0 个 token 开始重算整条 `~90,000` token 请求。`d1` 在 `t = 1221s – 1324s` 的 2 秒级采样精确记录了这一死循环：

```text
t=1221.8s (20.36m) run=61 wait= 7(cap= 7) kv=100.0% pre+=0 pend= 0 gen_s= 773.5  <-- 触顶 100%
t=1233.8s (20.56m) run=49 wait=13(cap=13) kv= 86.6% pre+=0 pend= 8 gen_s=1083.5  <-- 腾出空位，被抢占长请求开始本地重算
t=1235.8s (20.60m) run=49 wait=13(cap=13) kv= 93.9% pre+=0 pend=15 gen_s= 280.5  <-- 跌出 CUDA Graph 进 Eager + 脏页回写飙升
t=1241.8s (20.70m) run=48 wait=22(cap=22) kv= 92.5% pre+=0 pend=15 gen_s= 225.5
t=1247.8s (20.80m) run=46 wait=29(cap=29) kv= 89.5% pre+=0 pend=15 gen_s= 210.5
t=1251.8s (20.86m) run=46 wait=32(cap=32) kv= 89.7% pre+=0 pend=17 gen_s= 168.5  <-- 持续 18 秒低谷（单 D 仅 ~200 tok/s）
t=1253.8s (20.90m) run=51 wait=27(cap=20) kv= 98.6% pre+=1 pend= 9 gen_s= 209.5  <-- 重算完成，积压请求涌入再次打满并触发新抢占
t=1259.8s (21.00m) run=58 wait=20(cap=19) kv=100.0% pre+=0 pend= 1 gen_s= 899.0
t=1271.8s (21.20m) run=46 wait=29(cap=29) kv= 92.2% pre+=0 pend=18 gen_s= 270.5  <-- 第二轮 24 秒 Eager 重算低谷开始
t=1293.8s (21.56m) run=42 wait=35(cap=28) kv= 98.0% pre+=0 pend=14 gen_s=  49.5
```

1. **连续 ~47 步破坏 CUDA Graph**：D 的 `--max-num-batched-tokens 2048` 扣除 46 条解码流的 `46 × 3 = 138` token 后，每步仅能重算 `~1,910` tokens，`90K` 请求需连续执行 **~47 个混合步**。由于 D 配置为 `cudagraph_mode="FULL_DECODE_ONLY"`，这 47 步全部无法重放静态图，整批 46 条解码请求陪跑慢速 Eager 前向（单步耗时从 `~43 ms` 暴涨至 `~420 ms`）。
2. **异步脏页回写打满 `pending_page_transfers`**：在重算期间，`HiSparseCoordinator.plan_prefix_materialization`（`coordinator.py:470`）每步将新生成的 `2048 / 256 = 8` 个 C4 脏页排入 DMA 写回主机队列，使单台 `d1` 的 `pending_page_transfers` 从常态 `1–2` 激增并锁死在 **`15–19`**。

---

## 4. vLLM 社区最新上游版本现状核查（截至 2026-11-17）

对照 `vllm-project/vllm` 最新上游 `main` 分支（commit `89e860de00`）与相关在途 PR，核查结果如下：

| 核心组件 / 问题点 | 当前实验树（PR #53592 `e75ab15c` + 本地补丁） | **vLLM 最新上游 `main`（`89e860de00`）与在途 PR 状态** | 上游是否已解决？ |
| :--- | :--- | :--- | :---: |
| **DSv4 HiSparse 支持** | 基于 [PR #53592](https://github.com/vllm-project/vllm/pull/53592) `e75ab15c` | [PR #53592](https://github.com/vllm-project/vllm/pull/53592) 仍为 **Open**（最新 `be8d9705` 仅合并主干与修注释格式，逻辑未变）；`main` 已支持 DSv3.2/GLM 等稀疏 MLA 的 HiSparse，但在 P/D 下存在完全相同的架构问题 | **否** |
| **断层 1：`MooncakeStore` 跨异构分组键失配** | `mooncake/store/layout.py:92` 硬编码 `@group:{group_id}`；`worker.py:1725` 对 HiSparse 强制 `rank_local` | `main`（已迁至 `mooncake_store/layout.py:108` 与 `worker.py:1807`）**代码完全相同**，仍编码 `@group:{group_id}` 并对 HiSparse 强制 `rank_local`。[PR #55217](https://github.com/vllm-project/vllm/pull/55217)（引入语义 `region_id` 消除不同 HMA `group_id` 假未命中）仍处于 **Open 未合入**状态，且尚未接通 HiSparse 跨布局恢复 | **否** |
| **断层 2：混合协调器全组交集连坐丢弃主机池块** | GPU 组被覆写导致本地命中归 `0`，无法单边复用主机池 C4 块 | `main` 的 `HybridKVCacheCoordinator`（`vllm/v1/core/kv_cache_coordinator.py:607`）仍要求所有 `prefix_cacheable` 组共同命中，无部分组跨层恢复机制 | **否** |
| **断层 3：D 端抢占原地回退 Eager 全量重算** | `nixl/pull_scheduler.py:191` 清 `do_remote_prefill`；`scheduler.py:1954` 置 `0` 塞回 D 队首 | `main` 的 `nixl/pull_scheduler.py:191` 与 `scheduler.py:1843-1863` **完全相同**，无 D→P 抢占重提机制（对比本仓库 UKV 分支已实现的 `ukv_preempted` 代理重提机制） | **否** |
| *(附)* **`MooncakeConnector` P2P 导入 HiSparse** | 不支持（故统一改用 NIXL） | [PR #66502](https://github.com/vllm-project/vllm/pull/66502)（支持非 HiSparse P 向 HiSparse D 的 P2P 初次导入）于 11-15 提交，目前仍为 **Open 未合入**，且同样仅处理首次交接、不解决抢占恢复 | **否** |

---

## 5. 工程应对与后续优化建议

在不等待上游大规模重构 `mooncake_store` 语义区域键（[PR #55217](https://github.com/vllm-project/vllm/pull/55217) 后续系列）的前提下，若要在高并发下稳定发挥 HiSparse 的容量优势并彻底避开该重算悬崖，可采取以下两类轻量级工程手段：

1. **代理侧并发准入护栏（Admission Control，零引擎改码、最稳妥）**：
   - 在 `mc_proxy.py`（`--pd-protocol nixl`）向每台 HiSparse D 派发请求前，增加单 D 在途请求数或估算块数软上限（例如在 `util=0.90` 下限制每台 D 同时活跃请求 `<= 50` 条，3D 合计 `<= 150` 条；超出部分在 P 返回后于代理协程内短暂排队等待某条 D 请求结束）。
   - **预期效果**：将 3 台 D 的 GPU KV 水位严格锁定在 `75%–82%` 的黄金无抢占区（复现 `hs_p256` 前 19 分钟的状态），使 `P256 / P320 / P384` 全程保持 `0` 抢占，稳定输出 **`3,500–3,800 tok/s`**。
2. **释放 HiSparse D 的 GPU 显存水位约束（若对标口径允许）**：
   - HiSparse 的 256 GiB 主机池位于系统 `/dev/shm`，不占用 GPU HBM；将 D 的 `--gpu-memory-utilization` 从 `0.90` 回调至 `0.93`–`0.94` 可直接多拿回 `+22%` 共享 GPU 块，将 3D 无抢占上限从 `~175` 条推高至 `~215–230` 条，直接覆盖 `P256` 稳态需求。
3. **根治级架构演进方向（中长期）**：
   - **路线 A**：借鉴 UKV 的 `ukv_preempted` 机制，在专用 Decode 实例发生抢占时直接中止该请求并由代理解析已生成 token 后重提回 Prefill 集群（利用 P 的 `8192` 批预算与 94% Store 命中率在 `~2 s` 内重预填充，而非在 D 上花 `20 s` 跑 Eager）；
   - **路线 B**：打通 `MooncakeStore` 按层名/语义区域（Semantic Region）寻址的读写路径，使 HiSparse D 被抢占后可直接从全局 Store 拉回各层块。
