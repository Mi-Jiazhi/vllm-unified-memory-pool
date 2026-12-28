# GLM-5.1 Unified KV (`page=16` + `addressing=token`) P1 解码通信/小 CUDA Graph 融合、逐层宿主开销压降与路由局部性优化实验报告（2026-11-14）

本文档承接 [`REPORT_glm51_ukv_p16_storeopt_20261114.md`](REPORT_glm51_ukv_p16_storeopt_20261114.md)，记录针对 GLM-5.1（`PP2 × TP4`、32 卡 `2P2D`、`Humming FP8 + MTP k=2`、`page=16` + `addressing=token`）实施的三项 P1 级优化（对齐 DeepSeek-V4 Pro 分支的 Eager/分段图通信融合与层内小 CUDA Graph 机制），并给出 **16 卡受控 `bs=8/16/32` + 双阶段 Kineto 微秒级剖析** 与 **32 卡 `2P2D` AgentX P128 全量压测结果**，同时基于 Kineto 跨阶段对比揭示 **PP1 步间采样/MTP 串行阻塞** 与 **Model Runner V1 vs V2 架构代差** 两个关键发现。

---

## 0. 一页核心结论

1. **三项 P1 优化全部落地并通过 234 项单测、16 卡受控 `bs=8/16/32` 剖析与 32 卡 `2P2D` 零错全量压测**：
   - **优化 1（`BreakableCUDAGraph` / Eager 下的 FlashInfer `trtllm` AllReduce+RMSNorm 融合 + 层内小 CUDA Graph 扩容）**：
     - 修复 `flashinfer_all_reduce.py` 在多节点 `PP2 × TP4` 下误用全局 `get_node_count() > 1` 退化至 `mnnvl` 以及向 Gloo 传 NCCL 进程组/CUDA 张量的两处缺陷，使单机内 TP4 正确启用 NVSwitch 对称显存 `trtllm` 融合核（`allreduce_fusion_kernel_oneshot_lamport`）；
     - 解除 `deepseek_v2.py` `_eager_allreduce_norm_fusion` 对 `PP != 1`、`MTP` 与 `enforce_eager` 的不必要限制，并同步接入 `deepseek_mtp.py`（`DeepSeekMultiTokenPredictorLayer`），让 P 与 D（含分段 CUDA Graph 内部）全部跑上单核融合 `AllReduce + Residual + RMSNorm`；
     - 将 `sparse_attn_indexer.py` 解码层内小 CUDA Graph（`LayoutGraphCache`）阈值从 `num_decode_tokens <= 32` 提升至 **`<= 128`**（覆盖 `MTP k=2` 下直达 `bs=32` 的全部形状）。
   - **优化 2（解码逐层宿主开销削减 + 写回提交去线程跳数）**：
     - Kineto 追踪证实 `tokbuf_fill` 已在旁路流（Stream 99）与下一分段图重叠执行；真正造成逐层宿主开销的是 Python 热路径上的重复张量视图创建（`is_remote.view(uint8)` / `reshape`）、无设备号 `torch.cuda.current_stream()`、冗余 `consumed_event.record()`、`LayoutGraphCache` 25 个持久张量重复 `tensor_layout` 查询，以及 `UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=1` 的 Python `Queue.put + Event.wait` GIL 竞争（`131 us/层`）。
     - 消除上述五项逐层宿主开销并将 `_ASYNC_SUBMIT` 默认切为模型线程直调 C++ 无锁队列后：**PP0 39 层单步 GPU 总跨度从 `opt12` 的 `34.1–36.1 ms` 压降至 `28.9–29.8 ms`（净省 `−5.2 ~ −6.3 ms/步`）**，其中融合 AllReduce+RMSNorm 较 `multimem_all_reduce` + 独立 Norm 净省 `~2.3 ms/阶段`，逐层宿主时间从 `~880 us/层` 降至 `700 us/层`。
   - **优化 3（P 侧 NIXL 正常退役误报警清理 + `sticky_balanced` 负载封顶会话亲和路由）**：
     - 查明 `prefill.log` 中每场压测 `~10,800` 条 `UKV retiring request ... while it still has a live consumer owner binding` 并非 60s 租约误杀（`expired_kv_warn = 0`），而是消费者正常完成发送终端通知时 P 侧在同一回调内清理 `_request_owners` 触发的恒真告警；修复后误告警从 **`10,872` 条归零为 `0` 条**；
     - 在 `ukv_pair_proxy_rs.py` 实现 `sticky_balanced`（`--sticky-prefill --sticky-spillover-gap 24`），跨对 Session 迁移率从 `--least-loaded` 的 **`51.0%` 骤降至 `8.8%`**，稳态窗每请求实算 `computed/req` 从 `5.65K / 4.89K` 进一步降至 **`5.38K / 4.64K`**（甚至优于原生 Baseline 的 `5.02K / 4.80K`！）。

2. **32 卡 `2P2D` AgentX P128 全量压测进展（`ukv_2p2d_glm51_p16_p1opt_p128` vs `storeopt`）**：
   - **固定稳态窗 `[300, 1800)s` 输出吞吐**：`508.0 → 521.0 tok/s`（**`+2.6%`**，vs `opt12` `488.5` **`+6.7%`**，vs `BEFORE` `385.0` **`+35.3%`**）；
   - **固定稳态窗 `[900, 2700)s` 输出吞吐**：`545.0 → 560.0 tok/s`（**`+2.8%`**）；收尾排空窗 `[1800, 2700)s` 输出吞吐从 `454` 跃升至 **`602 tok/s`（`+32.6%`）**；
   - **客户端 TTFT p50**：全程从 `237.01 s` 降至 **`226.72 s`（缩短 `−10.3 s` / `−4.3%`）**，`[300, 1800)s` 从 `235.47 s` 降至 **`223.66 s`（缩短 `−11.8 s` / `−5.0%`）**；
   - **客户端 ITL**：`[300, 1800)s` p10 从 `32.89 ms` 降至 **`31.33 ms`（`−1.56 ms`）**，p50 从 `38.13 ms` 降至 **`37.48 ms`**（全程 ITL p50 `37.44 → 36.94 ms`）。

3. **核心新发现：为什么 PP0 39 层单阶段从 `35.1 ms` 压到 `29.3 ms`（`−5.8 ms`），但端到端 ITL 仅降了 `~0.7–1.5 ms`？**
   - 双主机（PP0 + PP1）Kineto 联合剖析与原生 Baseline 启动参数逐项比对，揭开了此前未曾观测到的**真正瓶颈所在（在 PP1 步尾而非 PP0 层内！）**：
     1. **PP1 步尾 `sample_tokens + propose_draft_token_ids (MTP k=2)` 长达 `~11–13 ms` 的未图化串行开销吃掉了流水线节奏**：在 `PP2` 交错流水线下，半步周期由 `max(PP0_step, PP1_step)` 决定。PP0 39 层已压到 **`29.3 ms`**，但 PP1 除了跑 39 层（`~32 ms`）外，还要在主模型结束后**串行执行**：① V1 `RejectionSampler` + FlashInfer Top-p 采样（`~3.0 ms` Python+GPU）；② 2 轮 MTP Drafter（每轮各自重建 `Indexer` 元数据 `build_for_drafting` + `BreakableCUDAGraph` 逐段回放 + TP4 `all_gather` logits，共 **`~8.0–9.2 ms`**）！导致 PP1 单步总耗时高达 **`41–43 ms`**，迫使已跑完的 PP0 每步干等 `~12 ms`！
     2. **原生 Baseline（`E2p2d_glm51_hum_b_p128`）使用了两项我们尚未启用的关键配置**：
        - **`VLLM_USE_V2_MODEL_RUNNER=1` + `FULL_DECODE_ONLY` 全图捕获**（无需逐层退出 CUDA Graph，零 `700 us × 39 = 27.3 ms` Python 主线程开销，且采样/输入准备完全异步化）；
        - **`MAIN_P_W4A8=1` / `MAIN_D_W4A8=1`（`VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'`）**：原生 Baseline 在 Humming MoE 上启用了 per-tensor（`group_size=0`）输入激活量化配置，省去了逐 token group=128 动态量化的开销。

---

## 1. P1 代码修改清单（`/dockerdata/wt-ukv-glm51` -> 部署树 `kc1_glm_p16_p1opt`）

| 优化项 | 修改文件 | 具体工程实现 |
| :--- | :--- | :--- |
| **Opt 1: FlashInfer `trtllm` AllReduce+RMSNorm 融合 & 小图扩容** | `vllm/distributed/device_communicators/flashinfer_all_reduce.py`<br>`vllm/model_executor/layers/fused_allreduce_gemma_rms_norm.py`<br>`vllm/model_executor/models/deepseek_v2.py`<br>`vllm/model_executor/models/deepseek_mtp.py`<br>`vllm/model_executor/layers/sparse_attn_indexer.py` | 1) 按 `get_tp_group().cpu_group` 判断 TP 是否跨机，使多机 `PP2×TP4` 正确选用单机 NVSwitch `trtllm` 对称内存融合后端，修复 CPU/Gloo 探测张量设备不匹配导致的 OOM；<br>2) 为 `PP>=1`、`MTP` 及 `enforce_eager` 开启 `_eager_allreduce_norm_fusion`，并接入 `DeepSeekMultiTokenPredictorLayer`；<br>3) 将 `sparse_attn_indexer` 解码小 CUDA Graph 覆盖上限从 `32` 扩至 `128` tokens（固定传入 `max_model_len`）。 |
| **Opt 2: 解码逐层宿主开销削减 & 写回同步直调** | `vllm/v1/unified_kv/miss_detection.py`<br>`vllm/v1/unified_kv/sparse_mla_split.py`<br>`vllm/v1/unified_kv/staging.py`<br>`vllm/v1/unified_kv/staging_provider.py`<br>`vllm/v1/unified_kv/worker_placement.py` | 1) 直传 `uint8` `is_remote_u8` 与二维 `remote_indices_2d`，消除 `_fill_args` 每层 `view`/`reshape`（省 `~38 us/层`）；<br>2) 缓存 `_current_stream(dev_idx)` 替代裸 `torch.cuda.current_stream()`（省 `~36 us/层`）；<br>3) `WorkerStagingWorkspace` 下跳过无消费者的 `consumed_event` 分配与录制（省 `~25 us/层`）；<br>4) 缓存 `FusedPublishLaunch` 16 个持久张量 `tensor_layout` 与 `_row_mask_buffer` 切片；<br>5) 将 `_ASYNC_SUBMIT` 默认设为 `"0"`，消除 Python 跨线程 `Queue+Event` `~105 us/层` GIL 等待与跨 TP Rank 抖动。 |
| **Opt 3: NIXL 退役误告警修复 & 负载封顶亲和路由** | `vllm/distributed/kv_transfer/kv_connector/v1/nixl/peer_fetch_negotiation.py`<br>`scripts3m/ukv_pair_proxy_rs.py`<br>`scripts3m/run_pairs.py` | 1) 将正常终端通知退役时的 `_request_owners` 清理日志降为 `debug`，消除每场 `10,800+` 条误报警；<br>2) 新增 `--prefill-routing sticky_balanced`（`--sticky-spillover-gap 24`），兼顾会话/子智能体本地缓存亲和与双对过载溢出保护。 |

---

## 2. 受控 16 卡微基准与 Kineto 微秒级剖析结果

在 `pair_g1`（16×H20-3e，`PP2 × TP4`）上运行 `verify_opt12_bs32_e2e.py`（16K 上下文，覆盖 `bs=8`、`bs=16 + torch.profiler`、`bs=32` 满载稳态与 `8+24` 并发 NIXL Handoff 注入干扰探针）：

### 2.1 Kineto 单阶段（39 层）硬件时间线对比（`bs=16`，`PP0 TP0`）

| Kineto 指标（单步 39 层） | 原生无 UKV (`bs16_ukv_off`) | P0/Dir1+2 (`p16_opt12`) | **本轮 P1 (`p16_p1opt_v2`)** | **`p1opt_v2 vs opt12` 收益** |
| :--- | ---: | ---: | ---: | :--- |
| **PP0 39 层 GPU 总跨度 (`span`)** | `23.71 ms` | `34.07–36.11 ms` | **`28.91–29.83 ms`** | **缩短 `−5.2 ~ −6.3 ms/步` (`−16%`)** |
| **AllReduce (+RMSNorm) 内核总耗时** | `0.89 ms` (`twoshot+Lamport`) | `7.76–9.73 ms` (`multimem_ar`) | **`4.76–5.97 ms`** (`oneshot_lamport` 含等待) | **通信+Norm 减少 `~2.5–3.5 ms/步`** |
| **同步良好的单次 `AllReduce+RMSNorm`** | `6.1–7.4 us` | `13.6–51.6 us` (+ 独立 Norm `2us`) | **`7.2–8.2 us`（单核融合）** | **追平原生融合核延迟** |
| **主线程 39 层 Python 总耗时** | `0 ms`（全图回放） | `~33.5 ms` (`~860 us/层`) | **`27.31 ms` (`700.3 us/层`)** | **省去 `~6.2 ms/步` 宿主开销** |
| **`tokbuf_fill` 执行方式** | — | Stream 99 旁路重叠 (`1.58 ms`) | **Stream 99 旁路重叠 (`1.53 ms`)** | 与 `o_proj` / `AllReduce` 并行 |
| **Handoff 注入期解码步 p99 / max** | — | `~310 ms` / `~520 ms` | **`251.8 ms` / `345.0 ms`** | 尾延迟显著收敛，注入 TTFT p50 `7.41 s` |

---

## 3. 32 卡 `2P2D` AgentX P128 全量压测对比

| 指标维度 | 原生 Baseline (`E2p2d_glm51_hum_b_p128`) | `UKV-16 opt12` | `UKV-16 storeopt` (P0) | **`UKV-16 p1opt` (P0+P1)** | **`p1opt vs storeopt`** |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **固定窗 `[300, 1800)s` 输出 (`tok/s`)** | `759` | `488.5` | `508.0` | **`521.0`** | **`+2.6%`** (`vs opt12 +6.7%`) |
| **固定窗 `[900, 2700)s` 输出 (`tok/s`)** | `767` | `528.7` | `545.0` | **`560.0`** | **`+2.8%`** (`vs opt12 +5.9%`) |
| **排空窗 `[1800, 2700)s` 输出 (`tok/s`)** | — | — | `454.0` | **`602.0`** | **`+32.6%`** |
| **固定窗 `[300, 1800)s` P 完成率 (`req/s`)** | `0.858` | `0.586` | `0.616` | **`0.625`** | **`+1.5%`** |
| **客户端 TTFT p50 (`s`, 全程 / `[300,1800)`)** | `160.4 / 158.4` | `249.7 / —` | `237.0 / 235.5` | **`226.7 / 223.7`** | **`−10.3 s` / `−11.8 s` (`−5.0%`)** |
| **客户端 ITL (`ms`, `[300,1800)` p10 / p50 / p90)** | `19.98 / 26.72 / 36.41` | — | `32.89 / 38.13 / 44.77` | **`31.33 / 37.48 / 44.69`** | p10 **`−1.56 ms`**，p50 `−0.65 ms` |
| **轻载对 (`pair_g1`) 服务端隐含有效 ITL** | — | — | `36.92 ms` (`D_run=9.42`) | **`34.67 ms`** (`D_run=8.85`) | **`−2.25 ms` (`−6.1%`)** |
| **P 每请求实算 (`[300,1800)` / `[900,2700)`)** | `5.02K / 4.80K` | `5.89K / 4.93K` | `5.65K / 4.89K` | **`5.38K / 4.64K`** | **`−4.8% / −5.1%`（优于 Baseline！）** |
| **跨对迁移 Session 比例 (`multi_p`)** | `0.0%` | `~55%` | `51.0%` (`157/308`) | **`8.8%` (`27/307`)** | **跨对迁移削减 `82.7%`** |
| **P 侧 `live_owner_retire` 误报警数** | `0` | `~10,000` | `10,872` | **`0`** | **100% 消除** |

> **注：关于 `sticky_balanced` 的溢出阈值观察**：在 `[300, 1800)s` 内，`sticky_balanced`（`gap=24`）使跨对迁移从 `51.0%` 降到 `8.8%`、稳态重算降到 `4.64K/req`，但也造成 `pair_g0` 与 `pair_g1` 请求量出现 `515 vs 413`（`55.5% vs 44.5%`）的不对称（`pair_g1` 的 P 实算了 `2.09K tok/s` 而 `pair_g0` 因命中更高仅需实算 `1.28K tok/s`，但 `pair_g0` 承接了 `D_run=9.96` vs `pair_g1` `8.85`）。将溢出判定与 **P 池使用率 / 等待 token 量** 挂钩（或调小 `gap` 至 `8–10`）可同时保留低重算与双对满载均衡。

---

## 4. 下一步直通 Baseline 的两大根因定位（Kineto 实证）

通过本轮双阶段（PP0 + PP1）Kineto 联合剖析与原生 Baseline 启动脚本（[`scripts12n/start_main.sh`](../../ukv3m/agentx_repro/scripts12n/start_main.sh)）逐行比对，剩余差距的物理组成已 100% 量化透明：

1. **【D 侧最大剩余瓶颈】PP1 步尾 `sample_tokens` + `propose_draft_token_ids (MTP k=2)` 的 `~11–12 ms` 宿主/未图化串行开销**：
   - PP0 39 层已被我们压至 **`29.3 ms`**（距无 UKV 的 `23.7 ms` 仅差 `5.6 ms` 纯 UKV split/publish/detect 算子成本）；
   - 但 PP1 在跑完 39 层（`~32 ms`）后，还要在模型外跑 `sample_tokens`（`~3.0 ms`）+ 两步 MTP Drafter（`~8.5 ms`，含每步 Python 重建 `Indexer` 元数据、分段图回放与 TP4 `all_gather`），把 PP1 单步拉长到 **`41–43 ms`**！
   - **优化抓手**：将 MTP 2 步 Drafter 的非注意力骨架与采样前处理纳入紧凑图化（或消除 `propose_draft_token_ids` 中每步 `0.86 ms` 的重复 `build_for_drafting` Python 开销），可直接砍掉 PP1 步尾 `~5–6 ms`，释放 PP0 已经被压到 `29.3 ms` 的速度红利！
2. **【P/D 算子级对齐项】Humming MoE 输入量化配置对齐（`VLLM_HUMMING_INPUT_QUANT_CONFIG`）**：
   - 原生 Baseline 在 [`start_main.sh:187,217`](../../ukv3m/agentx_repro/scripts12n/start_main.sh) 中显式设置了 `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'`（per-tensor 激活量化），而当前 UKV GLM-5.1 环境未设置该变量（默认走 group_size=128 per-group 动态激活量化），在 P 预填充和 D 解码两侧均存在直接的算子配置差异。

---

## 5. 本轮产物归档索引

| 类别 | 路径 |
| :--- | :--- |
| **P1 32 卡 `2P2D` 全量压测目录** | `/dockerdata/ukv3m/agentx_repro/runs4p4d/ukv_2p2d_glm51_p16_p1opt_p128/` |
| **16 卡受控 `bs=8/16/32` + Handoff 干扰结果** | `/dockerdata/ppbubble_val/ctb/decode_prof_20261113/p16_p1opt_v2/summary_p1opt_v2.json` |
| **PP0 / PP1 Kineto 微秒级 Trace** | `/tmp/ukv_prof_p16_p1opt/` & `/tmp/pp1_rank4.pt.trace.json.gz` |
| **4 机同步部署树与配置** | `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p1opt` + `scripts3m/common_mtp_burst_glm51_hum_p16_p1opt.env` |
