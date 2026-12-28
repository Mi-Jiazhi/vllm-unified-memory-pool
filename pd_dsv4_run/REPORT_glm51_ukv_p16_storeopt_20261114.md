# GLM-5.1 Unified KV (`page=16` + `addressing=token`) P0 存储复合键聚合与带外控制面优化实验报告及瓶颈归因修正（2026-11-14）

本文档承接 [`REPORT_glm51_ukv_p16_opt12_and_next_gap_20261114.md`](REPORT_glm51_ukv_p16_opt12_and_next_gap_20261114.md)，归档从 DeepSeek-V4 Pro 分支（`/dockerdata/wt-ukv-hg`）完整移植 **P0 存储掩码等价复合键聚合（`UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1` + `UNIFIED_KV_PRODUCER_C4A_PERMUTE=0` + `UKV_STORE_EXPORT_AT_HANDOFF=1`）** 与 **P 侧带外控制/命令通道及异步步报告（`UNIFIED_KV_CTRL_CHANNEL=1` + `UNIFIED_KV_CMD_PORT=29651` + `UNIFIED_KV_ASYNC_STEP_REPORT=1` + `VLLM_ENGINE_SCHEDULE_AHEAD=1`）** 后的受控微探针与 **32 卡 `2P2D` AgentX P128 全量压测结果**，并基于压测遥测数据修正下一阶段的真实瓶颈定位。

---

## 0. 一页核心结论

1. **存储微键扇出爆炸与 Handoff 门控阻塞已被彻底根除（`29×` RPC 压降、`0.000 s` 闸门等待）**：
   - 移植 `CoalescedGroupBundle` 并关闭 `UNIFIED_KV_PRODUCER_C4A_PERMUTE=0` 后，每个 PP 阶段 39 个 `block_size=16` 的 Partial MLA 层在物理内存中首尾相接，100% 合并为单段连续 `409,344 B` RDMA 区间与单条 `cprefix` 复合键。
   - **受控 16 卡验证（`verify_p0_storeopt.py`）**：52.6K 父请求完成后仅隔 `0.5 s` 清空本地前缀缓存，并发涌入 8 个共享前缀子智能体，外部 Store 命中率达 **`99.91%`**（`420,352 / 420,732` tokens），8 路并发 TTFT p50 仅 `19.29 s`。
   - **32 卡 `2P2D` 全量压测 `[300, 1800)s` 存储指标巨变**：
     - 两台 P 的 `load_get` RPC 从 `opt12` 的 **`1,931,180` 次骤降至 `69,390` 次（压缩 `27.8×`）**，总读取键数从 `1,018.72M` 降至 **`34.69M`（压缩 `29.4×`）**；
     - 加载线程阻塞总耗时从 `5,591 s / 5,516 s`（`92%` 饱和）骤降至 **`1,468 s / 1,436 s`（下降 `73.9%`）**，`Deferred`（加载等待请求数）从 `2.89 / 2.52` 压降至 **`1.11 / 1.22`（−57%）**；
     - `lookup_exists` 单次查询耗时从 **`874–1011 ms` 暴跌至 `21.4–21.8 ms`（提速 `43×`）**，`save_put` 耗时从 `82–86 ms` 降至 **`7.0–9.0 ms`（提速 `10×`）**；
     - **`HandoffExportGate` 消费者写回绑定等待（`waited_s`）从 `opt12` 的 `21.6–24.7%` 请求被卡（p90 `1.98 s`、max `7.11 s`）直接归零为 `0.0%`（`max = 0.000 s`）**！
2. **P 侧 GPU 算力利用率大幅回升，端到端吞吐与 TTFT 进一步前进，但被新暴露的池守恒容量天花板与 D 侧解码瓶颈截断**：
   - **DCGM 硬件遥测 `P_SM_utilization`** 从 `opt12` 的 `36.2%` 跃升至 **`44.2%`**（逼近原生 Baseline 的 `47.1%`，P 单卡功耗从 `228 W` 升至 `248 W` vs Baseline `253 W`）；
   - **AIPerf 全程输出吞吐**：`418.89 → 437.12 tok/s`（vs `opt12` **`+4.4%`**，vs `hum3` **`+38.7%`**），完成请求 `1,136 → 1,202`（**`+5.8%`**，0 报错）；
   - **固定稳态窗 `[300, 1800)s` / `[900, 2700)s` 输出吞吐**：`488.5 → 508 tok/s`（`req/s` `0.586 → 0.616`） / `528.7 → 545 tok/s`；
   - **客户端 TTFT p50 / p90 / avg**：`249.67 / 311.40 / 250.5 s` → **`237.01 / 280.41 / 231.3 s`**（p90 缩短 **`−31.0 s` / `−10.0%`**）；
   - **`[300, 1800)s` P 每请求实算（`computed/req`）**：`5.89K → 5.65K`（`[900, 2700)s` 为 **`4.89K` vs Baseline `4.80K`**，重算差距已收敛至 `< 2%`！）。
3. **关键新发现：为何消除微键风暴后，总吞吐（`508` vs `759 tok/s`）仍落后 Baseline `-33%`？**
   - 压测遥测与 Little's Law 揭示了一个此前被微键风暴掩盖的结构性根因：**闭环 128 并发被 D 侧慢速解码（`ITL = 37.4 ms` vs `25.3 ms`）与 P 侧池守恒容量锁死共同卡住**！
   - **第一重锁（D 侧解码慢 `+48%` 触发 P 侧冷页池 `93%` 满载反压）**：在 `storeopt` 中，D 侧并发升至 `D_run = 9.20 / 9.39`（高于 `opt12` 的 `8.67 / 8.02`），导致客户端 ITL p50 从 `35.41 ms` 升至 `37.44 ms`（平均解码时长 `30.9 s` vs Baseline `23.1 s`）。在池守恒下，D 上在跑的 `~9.3` 个请求在 P 侧钉住了 `~60%` 冷页 + Handoff 在途页，把 P 的 KV 池占用推高到 **`92.2% / 93.3%`**，使 P 最多只能并发跑 `1.84–2.01` 个预填充请求，其余 `~70` 个请求被迫排在 P 的 `Waiting` 队列中（贡献了 `~220 s` 排队时间）。
   - **第二重锁（`VLLM_USE_BREAKABLE_CUDAGRAPH=1` 意外关闭了 vLLM 编译融合与 `AllReduce` 融合，且 P/D 留有 SM 预留税）**：核查 `vllm/config/vllm.py:1207-1212` 确认，D 侧自动开启 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 时强制执行了 `self.compilation_config.mode = CompilationMode.NONE`，直接杀死了 `AllReduceFusionPass`（`trtllm_mnnvl_allreduce`，导致 39 层多花 `+3.31 ms/阶段`）及 `RMSNorm+FP8Quant` / `SiLU+Mul+FP8Quant` 融合；同时 P 侧因 `--enforce-eager` 未开编译融合，且额外承受 `SMCUT_RESERVE=4` + `VLLM_HUMMING_MOE_RESERVED_SMS=4`（损失 `5.1%` SM）以及 `--least-loaded` 动态跨对路由损失本地前缀局部性。

---

## 1. P0 代码移植与配置变更清单（分支 `/dockerdata/wt-ukv-glm51` -> 部署树 `kc1_glm_p16_storeopt`）

| 模块 | 修改文件 | 核心改动摘要 |
| :--- | :--- | :--- |
| **Mooncake Store 复合键聚合** | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py`<br>`tests/v1/kv_connector/unit/test_mooncake_store_worker.py` | 移植 `UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1`（`CoalescedGroupBundle`、`_build_coalesced_bundles`、`_prepare_coalesced_value`），覆盖发送、接收、`lookup`、`_lookup_all` 与 `_first_chunks_exist` 全路径；新增 GLM-5.1 `PP=2` 79 组单测验证 `39 × 10,496 B = 409,344 B` 单段连续地址合并。 |
| **P 侧带外控制与命令通道** | `vllm/v1/unified_kv/ctrl_channel.py`<br>`mooncake/store/{connector.py,scheduler.py,worker.py}`<br>`multi_connector.py`<br>`nixl/{base_worker.py,pull_worker.py}`<br>`vllm/v1/core/sched/scheduler.py`<br>`tests/v1/unified_kv/test_ctrl_channel.py` | 移植 `UNIFIED_KV_CTRL_CHANNEL=1`（Worker -> EngineCore ZMQ PUSH/PULL 立即上报 `WARM_RELEASE`、`EXPORT_DONE`、`LOAD_DONE`）与 `UNIFIED_KV_CMD_PORT`（EngineCore -> Worker ZMQ PUB/SUB 零排队下发 `CMD_HANDOFF_EXPORTS` 与 `CMD_STORE_LOADS`），同时修复 Producer 预取边界 `_lookup_tokens` 对齐 `_min_producer_tail_tokens`。 |
| **P 侧异步步报告与提前派发** | `vllm/v1/unified_kv/step_report.py`<br>`vllm/v1/executor/multiproc_executor.py`<br>`vllm/v1/worker/gpu_model_runner.py`<br>`vllm/v1/engine/{core.py,engine_step_trace.py}`<br>`vllm/envs.py` | 移植 `UNIFIED_KV_ASYNC_STEP_REPORT=1`（将 P 侧 `warm_candidates` D2H 与 `swapped_block_rings` 移至后台流/线程）与 `VLLM_ENGINE_SCHEDULE_AHEAD=1`（先派发下一批再执行 `update_from_output`）；附带修复 Handoff 首步缺失本地 `draft_probs` 回退警告。 |
| **GLM-5.1 P0 启动环境** | `/dockerdata/ukv3m/agentx_repro/scripts3m/common_mtp_burst_glm51_hum_p16_storeopt.env` | 设 `UNIFIED_KV_PRODUCER_C4A_PERMUTE=0`、`UKV_STORE_EXPORT_AT_HANDOFF=1`、`UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1`；P 侧启用 `CTRL_CHANNEL=1`（`29650`/`29651`）、`ASYNC_STEP_REPORT=1`、`SCHEDULE_AHEAD=1`、`LOAD_LOOKAHEAD_STEPS=2`、`MIN_FREE_BLOCKS=0`；D 侧显式置 `0`。 |

---

## 2. 实验数据全量对比

### 2.1 32 卡 `2P2D` AgentX 端到端指标对照（`P128`，`1800s + 600s grace`）

| 指标维度 | 原生 Baseline (`E2p2d_glm51_hum_b_p128`) | `UKV-16 BEFORE` (`hum3`) | `UKV-16 opt12` (Dir 1+2) | **`UKV-16 storeopt` (+P0 Store/OOB)** | `storeopt vs opt12` | **`storeopt vs Baseline`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AIPerf 全程输出 (`out_tok/s`)** | `619.77` | `315.18` | `418.89` | **`437.12`** | **`+4.4%`** | **`−29.5%`** |
| **AIPerf 完成请求 / 错误数** | `1,593` / `0` | `859` / `13` | `1,136` / `0` | **`1,202` / `0`** | **`+5.8%`** | `−24.5%` / `0` |
| **固定窗 `[300, 1800)s` 输出 (`tok/s`)** | **`759`** | `385.0` | `488.5` | **`508.0`** | **`+4.0%`** | **`−33.1%`** |
| **固定窗 `[900, 2700)s` 输出 (`tok/s`)** | **`767`** | `421.3` | `528.7` | **`545.0`** | **`+3.1%`** | **`−28.9%`** |
| **固定窗 `[300, 1800)s` 请求率 (`req/s`)** | **`0.858`** | `0.430` | `0.586` | **`0.616`** | **`+5.1%`** | **`−28.2%`** |
| **固定窗 `[900, 2700)s` 请求率 (`req/s`)** | **`0.857`** | `0.476` | `0.617` | **`0.640`** | **`+3.7%`** | **`−25.3%`** |
| **客户端 TTFT p50 / p90 / avg (`s`)** | **`160.4 / 206.2 / 157.5`** | `329.7 / 458.6 / —` | `249.7 / 311.4 / 250.5` | **`237.0 / 280.4 / 231.3`** | **`−5.1% / −10.0% / −7.7%`** | `+47.8% / +36.0% / +46.9%` |
| **客户端 ITL p50 / p90 / p99 (`ms`)** | **`25.28 / 35.41 / 49.64`** | `45.33 / 70.44 / 107.22` | `35.41 / 42.25 / 50.45` | **`37.44 / 44.45 / 54.50`** | `+5.7%`（因 `D_run` 升高） | **`+48.1% / +25.5% / +9.8%`** |
| **DCGM `P_SM_util` / `D_SM_util` (`[300,1800)s`)** | **`47.1%` / `48.4%`** | — | `36.2%` / `32.9%` | **`44.2%` / `33.8%`** | **P `+8.0 pct`** | P 仅差 `−2.9 pct`；D 差 `−14.6 pct` |

### 2.2 Mooncake Store 与内部引擎状态对照（`[300, 1800)s`，`pair_g0 / pair_g1`）

| 内部指标 (`pair_g0 / pair_g1`) | **原生 Baseline** | `UKV-16 opt12` | **`UKV-16 storeopt`** | **`storeopt vs opt12` 变化** |
| :--- | ---: | ---: | ---: | :--- |
| **两台 P `load_get` 总键数 / 总字节** | `9.15M` (`16.59 TiB`) | `1,018.72M` (`11.39 TiB`) | **`34.69M` (`12.26 TiB`)** | **键数压缩 `29.4×`**，加载字节 `+7.6%` |
| **单对 `load_get` RPC 次数** | `4,808 / 4,386` | `966,038 / 965,142` | **`34,306 / 35,084`** | **RPC 压缩 `27.8×`** |
| **单对 `load_get` 4 线程累计耗时** | `2,353 s / 1,572 s` | `5,591.4 s / 5,516.4 s` (`92%` 满载) | **`1,468.1 s / 1,435.5 s`** (`24%` 轻载) | **线程阻塞下降 `73.9%`（解放 `> 4,100 s`）** |
| **单对 `lookup_exists` 平均耗时** | `~2 ms` | `873.5 ms / 1,011.0 ms` | **`21.37 ms / 21.84 ms`** | **提速 `43.6×`** |
| **单对 `save_put` 平均耗时** | `~5 ms` | `86.35 ms / 81.88 ms` | **`8.99 ms / 7.00 ms`** | **提速 `10.5×`** |
| **`export_gate` 阻塞比例 / 最大等待** | — | `24.7% / 21.6%` (`max 7.11 s`) | **`0.0% / 0.0%` (`max 0.000 s`)** | **Handoff 写回闸门停顿 100% 消除** |
| **P `Deferred`（等待远端 KV 加载数）** | `2.10 / 2.11` | `2.89 / 2.52` | **`1.11 / 1.22`** | **`−57.0%`**（甚至低于 Baseline！） |
| **P 实算速率 (`decomp.py`, `tok/s`)** | **`4.31K`** (`2.24 + 2.06`) | `3.45K` (`1.85 + 1.61`) | **`3.48K`** (`1.74 + 1.74`) | 双对完美均衡；`matched2` 达 `3.97K tok/s` |
| **P 每请求实算 (`[300,1800)` / `[900,2700)`)** | **`5.02K` / `4.80K`** | `5.89K` / `4.93K` | **`5.65K` / `4.89K`** | 稳态窗 `[900,2700)s` 与 Base 仅差 **`+1.9%`** |
| **P 平均在跑 `P_run` / KV 池占用率** | `1.55 / 1.32` (`84.8% / 84.1%`) | `2.03 / 1.53` (`89.5% / 88.5%`) | **`1.84 / 2.01` (`92.2% / 93.3%`)** | **P 池逼近 `93%` 满载上限！** |
| **D 平均在跑 `D_run` / `D_wait` (`Dw==0`)** | `9.25 / 10.21` (`Wait=66–71`) | `8.67 / 8.02` (`0.92 / 0.83`, `53%`) | **`9.20 / 9.39` (`0.66 / 0.65`, `64%`)** | `D_run` 提升 **`+11.5%`**，`Dw==0` 升至 `64%` |

---

## 3. 深层瓶颈再诊断：为什么 P0 根除存储瓶颈后吞吐仍差 `-33%`？

通过对比 `Baseline`、`opt12` 与 `storeopt` 的全链路队列分布（Little's Law）与内核级遥测，此前关于“Store I/O 饥饿”与“过度重算”的假设已被证伪或解决——**当前限制 GLM-5.1 Unified KV 吞吐与延迟的真正主矛盾已经完全转移**：

### 3.1 核心耦合机制：D 侧解码慢 `+48%` 锁死了 P 侧守恒池容量！

1. **D 侧每慢 1 ms，不仅拉低单用户速度，还会直接扣押 P 侧 60% 冷页池容量**：
   - 在 `storeopt` 中，单请求平均解码耗时为 **`30.9 s`**（Baseline 仅 **`23.1 s`**，慢 `+33.8%`；ITL p50 `37.44 ms` vs `25.28 ms`，慢 `+48.1%`）。
   - 由于 `UNIFIED_KV_CONSERVE_POOL=1`，每个正在 D 上解码的 65K 上下文请求都会在同对 P 的 GPU KV 池中钉住约 `65K × 0.60 ≈ 39K` 冷页 token；每台 D 同时跑 `9.3` 个请求 + `0.65` 个在途 Handoff，光是为 D 托管冷页就占掉了 P 侧约 **`400K–500K` token 容量**，加上正在预填充与预取加载的请求，导致 P 侧 `GPU KV cache usage` 长期顶在 **`92.2%–93.3%`**！
   - 因此，尽管 P 的 Mooncake 加载等待 `Deferred` 已经降到 `1.1`、GPU 也在满负荷运转，P 受限于剩余自由块无法接纳更多请求，约 `141` 个并发请求积压在两台 P 的 `Waiting` 队列中（`TTFT ≈ 141 / 0.616 ≈ 229 s`）。
   - **推论**：**只要把 D 侧 ITL 从 `37.4 ms` 压回 `~26–28 ms`（提速 `~28%`）**，一方面 D 在同并发下解码吞吐直接涨 `+28%`，另一方面单请求解码驻留时间从 `30.9 s` 缩至 `~22 s`，瞬间在 P 侧释放出 `~150K+` 冷页容量，解除 P 池满载反压！

### 3.2 为什么 D 侧 ITL 慢 `+12 ms`（`37.4 ms` vs `25.3 ms`）？代码级根因已锁定

结合上一轮 `bs=16` `torch.profiler`（每 39 层阶段 `35.86 ms` vs `24.62 ms`，差 `+11.24 ms`）与本轮配置对比，根因有三：

1. **`VLLM_USE_BREAKABLE_CUDAGRAPH=1` 强制设 `-cc.mode=none`，意外关闭了全部 Torch/Pass 编译融合（占 `+4.5 ~ 5.5 ms/阶段`）**：
   - 在 [`vllm/config/vllm.py:1207-1212`](../vllm/config/vllm.py) 中：
     ```python
     if envs.VLLM_USE_BREAKABLE_CUDAGRAPH:
         self.compilation_config.mode = CompilationMode.NONE
     ```
   - 当 `mode = CompilationMode.NONE` 时，虽然日志在初始化早期打印了 `Enabled custom fusions: norm_quant, act_quant, allreduce_rms`，但整个 Inductor / FX Pattern Matcher 管线根本**不会运行**！这直接导致：
     - **39 层 × 2 次 `AllReduce + RMSNorm (+ FP8Quant)` 融合全部失效**，从 `flashinfer::trtllm_mnnvl_allreduce`（39 层仅 `1.03 ms`）退化为未融合的 `multimem_all_reduce_kernel` + 独立 `rms_norm` + 独立 `quant_fp8`（仅通信核就膨胀至 `4.34 ms`，净增 **`+3.31 ms/阶段`**，加上未融合 Norm/Quant 约 **`+4.5 ms/阶段`**）！
   - 反观原生 Baseline D 侧：采用 **V2 Model Runner + 全图捕获（无需逐层退出 CUDA Graph）**，或者在 Eager 下显式走融合算子。在 GLM-5.1 的 `GlmMoeDsaDecoderLayer` 中，只要在 Eager / `BreakableCUDAGraph` 路径下直接接入 FlashInfer `allreduce_fusion`（`kARResidualRMSNorm` / `kARResidualRMSNormFP8Quant`），无需依赖 Inductor 即可直接拿回这 **`~4–5 ms/阶段`（约 `-3.5 ~ 4.5 ms` ITL）**！
2. **分段 CUDA Graph 的 39 层宿主同步与发射气泡（`+3.74 ms/阶段`）**：
   - 每层退出分段图执行 `cudaEventSynchronize`（`36.4` 次/步）、`FUSED_GROUPING` D2H 拷贝与 `FusedPublish` 图节点参数更新（`96` 次 `cudaMemcpyAsync`/步），叠加 TP4 Rank 间微秒级宿主抖动被每层 `AllReduce` 同步放大。
3. **主计算流串行执行的 UKV 辅助核（`+4.42 ms/阶段`）**：
   - `ukv_publish_and_group_token_rows`（`1.84 ms`）+ `tokbuf_fill`（`1.41 ms`）+ `detect_mark`（`0.66 ms`）+ `ukv_map`（`0.51 ms`）全部串行跑在主计算流上。其中 **`tokbuf_fill`（`1.41 ms/阶段`）仅更新下一轮解码才会读取的页外槽位缓存**，完全可以移至旁路流与本层 `FlashMLA` + `MoE` 并行重叠！

### 3.3 为什么两台 P 的实算速率（`3.48K` vs `4.31K tok/s`）仍比 Baseline 慢 `~19%`？

在 `storeopt` 中，两台 P 的外部命中率（`68.9%` vs `71.1%`）与稳态每请求实算（`4.89K` vs `4.80K`）已基本追平 Baseline，但单位时间实算速率为 `3.48K tok/s`（`matched2` 切片为 `3.97K tok/s`），低于 Baseline 的 `4.31K tok/s`（`matched2` `5.02K tok/s`），原因同样清晰：

1. **SM 预留税（`−5.1%` 算力）**：UKV P 侧常驻 `SMCUT_RESERVE=4` + `VLLM_HUMMING_MOE_RESERVED_SMS=4`（74/78 SM），而 Baseline P 使用全部 78 SM。
2. **Model Runner V1 vs V2 + Eager 未融合开销**：Baseline P 运行在 `VLLM_USE_V2_MODEL_RUNNER=1`（异步双缓冲输入准备、零 Python 步间阻塞），且无每步 `PeerFetch` 页表安装 / Handoff 元数据构建开销。
3. **路由策略差异（`--least-loaded` vs `--sticky-prefill`）**：Baseline 代理将同一 Session 的多轮请求 100% 固定在同一台 P 上（`multi_p = 0%`），而我们使用了 `--least-loaded`（`56.5%` 的 Session 在多轮间跨 P 迁移，每次迁移都需通过 RDMA 从共享 Store 重新拉取 60K+ 历史上下文，消耗 `~1,450 s` 加载时间与显存带宽）。
4. **NIXL 60s 静态租约过早触发警告（`retiring request ... while it still has a live consumer owner binding`）**：在 `prefill.log` 中发现约 `1,000+` 次租约在 60s 到期（因为 `_unified_kv_lease_exempt` 未覆盖该路径或默认租约短于长解码时长 `>60s`），需核查并延长/豁免活跃绑定请求的租约，防止长解码请求在 P 侧被过早回收页表。

---

## 4. 下一阶段高收益行动路线（P1 直击 ITL 与 P 吞吐）

1. **【P1-A：最高 ROI，预计 ITL `−6 ~ −8 ms`】修复 D 侧（及 P 侧）在 `BreakableCUDAGraph` / Eager 下的 `FlashInfer AllReduce + RMSNorm (+ FP8Quant)` 融合**：
   - 机制：为 `GlmMoeDsaDecoderLayer`（或通用 `FusedAddRMSNorm` + `RowParallelLinear` Eager 路径）接入 `flashinfer.comm.allreduce_fusion`，绕过 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 强制 `CompilationMode.NONE` 导致的 Pass 失效。
   - 预期收益：单阶段省去 `~3.3 ms` `multimem_all_reduce` 退化 + `~1.0 ms` 独立 Norm/Quant 内核，双阶段每步省 `~8.5 ms`（除以 MTP `2.5` 直接降低客户端 ITL **`~3.5 ms`**），同时加速 P 侧 Eager 预填充！
2. **【P1-B：预计 ITL `−2.5 ~ −4.0 ms`】D 侧旁路化 `tokbuf_fill` + 消除逐层 `cudaEventSynchronize`**：
   - 将 `tokbuf_fill`（`1.41 ms/阶段`）移入独立 CUDA Stream（通过事件与注意力读取同步，与当前层 MoE 完全重叠）；
   - 在 `FUSED_GROUPING=1` 稳态步中移除逐层宿主阻塞 `cudaEventSynchronize`（`36.4` 次/步），压缩 `4.31 ms/阶段` 的 `Host_bubble`。
3. **【P1-C：预计 P 侧有效算力 `+10% ~ +15%`】路由局部性优化与 NIXL 活跃绑定租约修复**：
   - 对比 `--sticky-prefill`（或带负载上限的会话亲和路由）减少 56.5% 跨对 Store 重复拉取；
   - 修复 P 侧 `retiring request ... while it still has a live consumer owner binding` 的 60s 租约过早到期问题。

---

## 5. 本轮新增归档索引

| 项目 | 路径 |
| :--- | :--- |
| **本次 `storeopt` 32 卡全量压测产物** | `/dockerdata/ukv3m/agentx_repro/runs4p4d/ukv_2p2d_glm51_p16_storeopt_p128/` |
| **受控 16 卡 P0 微探针验证产物** | `/tmp/verify_p0_storeopt_g1/p128/ukv_store_p128/verify_p0_storeopt.json` |
| **4 台测试机 P0 部署树** | `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_storeopt` + `kc1_glm_p16_storeopt_ext` |
| **P0 启动配置文件** | `/dockerdata/ukv3m/agentx_repro/scripts3m/common_mtp_burst_glm51_hum_p16_storeopt.env` |
