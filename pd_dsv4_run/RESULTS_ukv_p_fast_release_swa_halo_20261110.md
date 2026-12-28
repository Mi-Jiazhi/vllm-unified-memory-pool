# P 端块宽减半（C）、快速 warm release（A）与 SWA halo（B）（2026-11-10）

接 `PLAN_ukv_p_fast_release_swa_halo.md`。分支 `ukv-p-kv-capacity`（worktree `/dockerdata/wt-ukv-wr`，基于 `ukv-p-warm-release`
的 `6574cb6f06`）：

| 提交 | 内容 | 开关（默认关） |
| --- | --- | --- |
| `32ecbae41c` | C：PP 下窗口组按 stage 均分 | `UNIFIED_KV_PP_BALANCED_WINDOW_GROUPS=1`（P、D 同设） |
| `a8e0b2aaf9` | A1 + A3：warm release / 导出完成带外上报；后级 stage 在发起前向前也处理通知 | `UNIFIED_KV_CTRL_CHANNEL=1` + `UNIFIED_KV_CTRL_PORT` |
| `04f53da2a7` | B：SWA 只把窗口尾巴留在 KV 池 | `VLLM_DSV4_SWA_HALO=1`（只在 P） |
| `b3b203e005` | 调试：KV 普查按缓存种类拆分 | — |

## 0. 结论

- **C 是这一轮唯一越过判定阈值的改动**。单对 p64（[300, 1800) s）：输出 tok/s 599.1 → **661.5 / 655.1（两次，+10.4% /
  +9.3%）**，req/s +10–12%，P 计算 tok/s +7.8%，TTFT 68.3 → 54–56 s；不满/空步 171 → 25（22% → 3.5%），剩下的都停在
  `drained`（没有已加载的请求可算），**KV 耗尽造成的不满步从 170 个降到 0**。4 对 p256（15–45 min）：2,451.4 → **2,566.8 /
  2,532.9（两次，均值 2,549.9，+4.0%）**，req/s 2.64 → 2.73 / 2.90，TTFT 77.6 → 72.4 / 66.5 s，P / D 抢占 0，达到原生 E8m
  （3,018）的 **84.5%**（原 81%）。
- C 只改分组：块宽 299,520 → 157,248 / 155,520 B（stage 0 / 1），同样显存的块数 70,677 → 136,119（×1.93）；每请求块数、
  页大小、kernel 都不变。e2e 贪心对拍：P 首 token 48/48 一致，查找题 8/8，D 的 MTP 接受率 67.8% / 68.1%，store 命中率
  与导出数一致。host 内存每台 +3.6–4.2 GB。
- **有 C 之后，A、B 都不再换来吞吐**：KV 已不是约束（P 空闲块均值 49% 池）。
  - A（带外上报）机制有效：结束 → warm release 6.42 → 5.80 s，导出 5.89 → 4.23 s，等 warm release 的块 12.1K → 7.6K；
    输出 tok/s 660.9（对 C 均值 658.3，波动内）。
  - B（SWA halo）正确（kernel 逐位一致、e2e 对拍通过），计算中请求的 SWA 块 −81%（按种类普查），但 C 之后 SWA 只占
    池子 ~1.4%。开 B 的三次运行（C + B 651.2 / 631.6，C + A + B 631.4）均值比不开的三次低 3.2%：P 计算 tok/s 相同，
    但每请求要算的 token 多 1.4–6%（前缀命中略短，第 4 节），所以 req/s 低。**B 不建议打开**，命中变短的原因待查。
- 其余试过、不采用：C 上再提高 D 常驻比例 0.6 / 0.8 / 1.0（615–635 tok/s）、加载前瞻 6（636.8）、16K token 预算
  （648.8；B + 16K 641.9）——都不比 C 本身好，16K 又把 KV 吃紧（不满/空步 78 个）。
- **两个与本轮改动无关、但影响规模化运行的已有问题**（第 6 节）：
  1. C4A 置换 fail closed 的根因：多 chunk 请求的最后一个 chunk 只剩 1–3 个 token 时，worker 把它归为 decode，不收集
     warm 候选，调度器却按"最后一个 chunk"下发了置换 → 该请求失败。4 对 p256 的 2 个客户端错误都是它（6,765 个请求中
     2 个，0.03%）。此前把它归因于 side RPC 是错的：关 side RPC 的 `ukvfairhalomu95_p256` 也有 2 个。
  2. D 的 UCX 段错误（`ucp_worker_arm` → `cuEventQuery`）：`c2c`（C + A + B）与此前 `ukvfairhalomu95_p256` 的 s1 都是它，
     后者此前被归因为 host 内存紧张。D 侧代码本轮未改。

## 1. 原理

- **固定块宽的池子，块宽由最宽的一类内容决定**，其余内容每块只装一部分（slab 分配的内部碎片）。流水线并行下块号是逻辑
  编号，每个 stage 在同一块号上各有一段显存，只装该组在本 stage 的层。窗口类缓存（SWA、compressor 状态）每请求只占
  常数个块，把它们的层切成"只在某一 stage"会在该 stage 把块撑宽，在另一 stage 整块闲置；而随 prompt 增长的缓存
  （C4A 主 KV、C128A + indexer）每个 stage 只有一半层，块只装一半。窗口组在两个 stage 间均分后，块宽降到随 prompt 增长
  的那部分在单 stage 的宽度，同样显存的块数近乎翻倍，每请求块数不变。
- **吞吐受限因素会迁移**：KV 容量从约束变成富余后，腾 KV 的手段（缩短持有、去掉瞬时槽位）不再提高吞吐；剩下的是每步
  时间（满步 1.93 → 1.97 s，请求速率 +12% 带来的每请求 host 工作）、P 的请求供给（p64 下后半段偶有 `drained`）与 D。

## 2. C：窗口组按 stage 均分

实现（`kv_cache_utils.py`）：`get_kv_cache_configs` 先算层 → stage 映射，经 `get_kv_cache_groups` 传到
`_split_window_groups_to_fit_block`：目标宽度 = 各 stage 随 prompt 增长区域投影宽度的最大值（157,248 B），每个窗口组的层元组
按 stage 分开、各自切段，第 k 个新组 = 各 stage 第 k 段的并集。分组指纹并进 `KVCacheConfig.pp_layer_split`，所以 P/D 一侧
不开会在 NIXL 握手失败，store 键前缀也随之变化（旧数据不会被读成别的层）。

| 窗口组 | 原（stage 0 / 1 层数） | C |
| --- | --- | --- |
| SWA（8 组） | 8/0、8/0、0/8、0/7、8/0、7/1、0/8、0/7 | 4/4 ×6、4/3、3/4 |
| C128 状态（4 组） | 8/0、8/0、0/8、0/7 | 4/4 ×3、4/3 |
| C4 状态（5 组） | 12/0、12/0、6/6、0/12、0/12 | 6/6 ×5 |

集群启动日志：`universal block: split 4 bounded-window group(s) into 17 to fit 157248 bytes per pipeline stage`，
stage 0 `bytes_per_block=157248`、stage 1 `155520`，块数取 stage 1 的 136,119（对照 70,677；stage 1 可用显存少，两种布局下都是它定块数）。

单对 p64（`c1`，树 `kc1`，都带 halo + 轮询，[300, 1800) s）：

| 运行 | 输出 tok/s | 对对照 | req/s | TTFT | ITL | P tok/s | 满/不满/空步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `c1_r0` 对照 | 599.1 | — | 0.642 | 68.3 | 27.9 | 3,578 | 596 / 126 / 45 |
| `c1_r1` C | **661.5** | **+10.4%** | 0.721 | 53.7 | 31.0 | 3,858 | 696 / 20 / 5 |
| `c1_s2` C + D 常驻 0.6 | 629.3 | +5.0% | 0.687 | 57.5 | 30.8 | 3,870 | 693 / 28 / 6 |
| `c1_s3` C + 常驻 0.8 | 615.3 | +2.7% | 0.677 | 58.1 | 33.3 | 3,741 | 669 / 30 / 5 |
| `c1_s0` C + 常驻 1.0 | 634.9 | +6.0% | 0.691 | 57.4 | 31.9 | 3,756 | 671 / 35 / 6 |
| `c1_s1` C + 前瞻 6 | 636.8 | +6.3% | 0.689 | 57.4 | 31.2 | 3,844 | 692 / 26 / 7 |

P 的 KV 构成（`figs_ukv_p_kv_timeline/timeline.py`，按各自池子与块宽）：

| | 对照 | C |
| --- | --- | --- |
| Prefill 自己 | 27.2K 块（38%，7.6 GiB） | 35.3K 块（26%，5.2 GiB） |
| 借出（等 warm release + 冷页） | 28.7K（41%，8.0 GiB） | 34.0K（25%，5.0 GiB） |
| 空闲 | 14.8K（21%，4.1 GiB） | 66.9K（49%，9.8 GiB） |
| 不满/空步停止原因 | `kv_alloc_load` 170 / 172 | `drained` 25 / 25 |

块数上两项都变多（P 处理的请求更多），字节上都变少（每块字节减半）。满步间隔中位 1.927 → 1.970 s（+2.2%）。

![对照](figs_ukv_p_kv_timeline/c1_r0_hd2poll_timeline.png)
![C](figs_ukv_p_kv_timeline/c1_r1_kc_timeline.png)

4 对 p256（组 S，树 `kc1`，`common_mtp_burst_fairhalokc.env` = 基线 env + C，15–45 min）：

| | 基线 `ukvfairhalo2` | C `ukvkc1` |
| --- | ---: | ---: |
| 输出 tok/s | 2,451.4 | **2,566.8（+4.7%）** |
| req/s | 2.64 | 2.73 |
| TTFT / ITL | 77.6 s / 29.2 ms | 72.4 s / 30.7 ms |
| D 同时解码 / 台 | 16.9 | 18.3 |
| P / D 抢占 | 0 / 0 | 0 / 0 |
| 客户端错误 | 0 | 2（C4A 置换 fail closed，第 6.1 节） |
| 复测 `ukvkc2` | | 2,532.9（+3.3%），req/s 2.90，TTFT 66.5 s，错误 2 |
| P KV 均值 / store 命中 | 0.72 / 0.64 | 0.43 / 0.84–0.86 |
| D KV 均值（峰值） | 0.44（0.91） | 0.24（0.56–0.62） |

5 分钟分段波动大（`ukvkc1` 2,240–2,798，`ukvkc2` 2,196–2,737）；两次都高于基线，均值 +4.0%。p256 下 P 仍是瓶颈（排队
~160），D 的 KV 只用到 1/4。增益比单对的 +10% 小，p256 的步构成未单独拆分（burst 运行没开 `UNIFIED_KV_REQ_TRACE`）。

## 3. A：带外上报

实现：`vllm/v1/unified_kv/ctrl_channel.py`。每个 P worker 一个 ZMQ PUSH 连 EngineCore 的 PULL（`master_addr:UNIFIED_KV_CTRL_PORT`，
stage 1 经 TCP），NIXL worker 记录 warm release 时、store send thread 在导出最后一个任务结束时（在计数锁内决定，不会丢也不会
重复）推送；调度器在 `schedule()` 开头（立刻释放，本次调度就能用）与 `update_from_output()` 排空，喂给原有的 quorum 聚合。
通道满或无人排空时抛错，不静默丢 release。A3：开轮询时后级 stage 在 host slack 点（发起前向前）也处理一次通知。

| 环节（均值 s） | C | C + A | C + A + 导出 side RPC |
| --- | ---: | ---: | ---: |
| 结束 → D 发起 warm 读 | 1.32 | 1.27 | 1.32 |
| D 读 warm 页 | 0.85 | 0.81 | 0.81 |
| 读完 → WARM_DONE（等导出 / binding） | 2.40 | 2.37 | **0.74** |
| 标记 → 调度器释放 | 1.69 | **1.16** | 1.05 |
| 合计 | 6.42 | **5.80** | 4.10 |
| 输出 tok/s | 661.5 / 655.1 | 660.9（对均值 +0.4%） | 646.8（−1.7%） |

- 最后一跳只降到 ~1.2 s：EngineCore 的循环大部分时间阻塞在等最老批次的输出上，通道每步只排空约 2 次。
- 导出 side RPC（只列 `submit_handoff_exports_now`）把"等导出"那一跳去掉 1.6 s；该运行有 1 个 C4A 置换 fail closed，
  但第 6.1 节表明这与 side RPC 无关。仍保持默认关。
- 有 C 之后 KV 富余，A 不再换来吞吐。

## 4. B：SWA halo

实现：`DeepseekV4SWACache` 在开关下设 `carry_window_only` → `CarryWindowManager`（chunk 只给窗口尾巴与 checkpoint 尾巴物化块）。
融合 insert 把整步的行写进一个按 token 排序、各层复用的 scratch，再由 `copy_k_cache_rows` 把落在物化块上的行拷进分页 cache
（`insert_slot_mapping`，null 块为 −1）；prefill gather 用 `dequantize_and_gather_k_cache_two_source`：chunk 之前的位置走块表读
分页 cache，chunk 内的位置读 scratch。不改 C++。FlashInfer 路径拒绝该开关。

- kernel 测试（H20，`tests/kernels/test_dsv4_swa_halo.py`）：两源 gather 与稠密 CuTe gather 逐位一致；物化行字节一致；null 块
  未被写；真实 C++ 融合 insert 经 scratch + 拷贝与直接写分页 cache 字节一致、q 一致。分配器（W=128、块 64、8K chunk）每个 chunk
  只留窗口尾巴的 3 个块。
- e2e（`c2b_r0`，对 `c1_r3` C）：P 首 token 48/48 一致，查找题 8/8（一处只是回答格式不同），MTP 接受率 68.9% / 68.1%，store
  命中率、导出数一致。
- 吞吐：开 B 的三次低于不开的三次（均值 638.1 vs 659.2，−3.2%），而 P 计算 tok/s 一样（3,847–3,883 vs 3,858–3,870）。差在
  每请求要算的 token：

| 运行 | 输出 tok/s | 命中比例 | 每请求计算 token | checkpoint 排队 / 完成 |
| --- | ---: | ---: | ---: | --- |
| `c1_r1` C | 661.5 | 0.947 | 5,352 | 3,578 / 3,578 |
| `c3_r0` C | 655.1 | 0.946 | 5,367 | 3,568 / 3,568 |
| `c2a_r2` C + A | 660.9 | 0.946 | 5,369 | 3,602 / 3,602 |
| `c2b_r1` C + B | 651.2 | 0.946 | 5,426 | 3,533 / 3,533 |
| `c3_r1` C + B | 631.6 | 0.944 | 5,573 | 3,512 / 3,512 |
| `c4_r2` C + A + B | 631.4 | 0.943 | 5,692 | 3,536 / 3,536 |

  导出没有失败，但开 B 后前缀命中平均短 ~200–300 token（约一个 256-token 哈希块出现在部分请求上）。候选原因：EAGLE 组
  （含 MTP 层的那个 SWA 组）命中时丢最后一块的规则与 `CarryWindowManager` 物化的尾巴在命中边界上不对齐，或某些可复用
  边界的 SWA 尾巴没有物化。未查清前 B 保持默认关。

按缓存种类的普查（`c3`，树 `kcab2`，[300, 1800) s 均值，单位块；请求数为普查时刻状态为该值的不同请求数）：

| 状态 | | 请求数 | C4A | C128A + indexer | SWA | C128 状态 | C4 状态 | 每请求 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 计算中 | C `c3_r0` | 6.47 | 9,436 | 2,350 | **1,959** | 1,263 | 250 | 2,357 |
| 计算中 | C + B `c3_r1` | 5.69 | 7,949 | 1,977 | **369** | 1,150 | 226 | 2,050 |
| 加载中 | C | 5.50 | 8,686 | 2,159 | 88 | 352 | 55 | 2,062 |
| 等 warm release | C | 5.11 | 8,094 | 2,016 | 123 | 348 | 77 | 2,085 |
| 冷页 | C | 20.92 | 23,415 | 0 | 7 | 19 | 47 | 1,123 |

B 把计算中请求的 SWA 块降了 81%（每请求 ~300 → ~65），每请求总块数 −13%。但 C 之后 SWA 只占池子的 ~1.4%，腾出的
~1.6K 块对吞吐没有影响。此前 `own_breakdown.py` 推算的"计算中每请求多出 ~1.3K 瞬时块"主要是请求计数的口径差：按请求
时间线数计算中只有 ~3.9 个，普查按调度器状态数是 ~6.5 个（含已排进在飞批次、尚未出结果的请求）。

## 5. 合并与复测

- C + A + B：`c2c_r0` 在 profiling 1,321 s 时 D 段错误（第 6.2 节），作废；重跑 `c4_r2` 631.4 tok/s。e2e `c4_r3`（对 C）：P 首
  token 48/48，查找题事实 8/8，MTP 接受率 67.0%，导出 52、无 fail closed。
- C 单对复测 `c3_r0` 655.1（第一次 661.5）；C p256 复测 `ukvkc2` 2,532.9（第一次 2,566.8）。
- 建议默认配置：C 开（P、D 同设），A 可开（无副作用、缩短持有，但不提高吞吐），B 关，side RPC 关，token 预算 8K。

## 6. 已有问题

### 6.1 C4A 置换 fail closed：最后一个 chunk 只剩 1–3 个 token

- 调度器在算请求最后一个 chunk 的那一步下发置换（`_runs_final_producer_chunk`：`num_computed < prompt ≤ num_computed + new`），
  worker 用同一步收集的 warm 候选完成置换（`build_connector_worker_meta` → `take_all()`）。
- worker 只在请求属于本步的 prefill 部分时把 chunk 标为最后（`build_prefill_chunk_metadata`：`num_decodes ≤ req_idx`）。批次重排把
  `query_len ≤ 1 + num_speculative_tokens`（P 上 = 3）的请求归为 decode。所以多 chunk 请求若最后一个 chunk 只剩 1–3 个 token，
  任何 stage 都不收集候选，置换报 `missing warm candidates for [stage 0 的全部 C4A 层]`，请求失败。
- 概率 ≈ 3 / 8192 ≈ 0.04% 每个多 chunk 请求；4 对 p256 观测 2 / 6,765 = 0.03%。并发 prefill 越多、chunk 切点越杂，越常见，所以
  KV 更大（C、util 0.95）的运行更容易碰到。
- 修法（未做）：调度生产者请求时，若这一步之后剩余 1–3 个 token，把本步 chunk 缩短，使最后一个 chunk ≥ 4 个 token；或让被归为
  decode 的最后 chunk 也走候选收集。

### 6.2 D 的 UCX 段错误

`!!!!!!! Segfault encountered !!!!!!!` → `cuEventQuery` ← `ucp_worker_arm`（D stage 0 worker），随后 stage 1 gloo 连接被重置、D 退出。
出现在 `c2c_r0`（C + A + B，profiling 1,321 s 时）与 `ukvfairhalomu95_p256` 的 s1（D 两个 stage）；约 40 次运行中 2 次，都在 P 吞吐 / KV
更高的配置下。D 侧代码本轮未改。

## 7. 复现与数据

- 树：`kc1`（C）、`kca1`（C + A）、`kcab1`（C + A + B）、`kcab2`（+ 普查拆分），16 台已部署（.py 哈希一致）。
- mode env（`/dockerdata/ppbubble_val/ctb/remote/`，已同步到 16 台 `scripts3m/`）：`common_pprof_kc{,r06,r08,r10,la6,16k}.env`、
  `common_pprof_kca{,side}.env`、`common_pprof_kcb{,16k}.env`、`common_pprof_kcab.env`、`common_mtp_burst_fairhalokc.env`。
- 轮次：`runs_c1.txt`、`runs_c2a.txt`、`runs_c2b.txt`、`runs_c2c.txt`、`runs_c2d.txt`、`runs_c3.txt`、`runs_c4.txt`；4 对：
  `burst_pairs_driver.sh`（`burst_kc1_S.log`、`burst_kc2_S.log`）。
- 单测：`tests/models/deepseek_v4/test_pp_balanced_window_groups.py`（5）、`tests/v1/unified_kv/test_ctrl_channel.py`（6）、
  `tests/kernels/test_dsv4_swa_halo.py`（3，H20）、`tests/v1/core/test_carry_window_manager.py::test_deepseek_v4_swa_geometry`；相关
  既有测试的失败集合与基线相同。
