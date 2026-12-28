# GLM-5.1 Unified KV (`page=16` + `addressing=token`) 全链路性能优化总结报告（2026-11-14）

本文档系统汇总 `zai-org/GLM-5.1-FP8`（`PP2 × TP4`、32 卡 `2P2D`、`Humming FP8 + MTP k=2`、200K 上下文）在 **Unified KV 池守恒架构（`UNIFIED_KV_CONSERVE_POOL=1`、`page=16`、`addressing=token`）** 下，从初始功能跑通版本（`hum3`）历经 **预备轮（Dir 1+2）→ P0（存储复合键与带外控制面）→ P1（融合通信、小图扩容、去宿主抖动与亲和路由）→ P2（双相位多布局稳态刷新、消除隐式同步 D2H 与步尾 Logits/MTP 图化）→ P3（C4A 重排与复合键解耦整块回收、PP 跨阶段容量再平衡与分块自适应裁剪）** 五阶段迭代的架构原理、代码落地清单、Kineto 微秒级硬件剖析、受控基准及 **32 卡 `2P2D` AgentX P128 端到端全量实验结论**。

---

## 1. 宏观架构与演进主线（Executive Summary）

在“预填充（Producer, P）- 解码（Consumer, D）”池守恒解耦推理架构中，D 侧仅常驻 `40%` 活跃 KV 页并通过同机 NVLink/IPC 按需拉取（Peer Fetch）P 侧托管的 `60%` 冷页，同时两对 `PP2 × TP4` 实例共享分布式 RDMA KV 存储（Mooncake Store）以复用多轮智能体（AgentX）历史前缀。该架构在 GLM-5.1（78 层 Partial Sparse MLA，`index_topk=2048`）上的性能瓶颈随优化推进呈现清晰的**五阶主矛盾转移**：

1. **第一阶矛盾：Handoff 描述符碎片风暴与单趟稀疏注意力同步死锁（`BEFORE -> opt12`）**
   - 16-token 细粒度分页使 P→D 静态热页交接句柄碎片化、阻塞主循环，且分段设备图逐层发射大量微核。通过 Universal Block 双区域描述符聚合、单所有者后台拉取线程、Token 级融合发布映射（`FUSED_GROUPING=1` + `GRAPH_FRONT=1`）及修复 SM90 单趟 FlashMLA Warpgroup 屏障竞态，**端到端输出吞吐提升 `+32.9%`（`315.2 → 418.9 tok/s`），ITL p50 下降 `−21.9%`（`45.33 → 35.41 ms`），错误清零**。
2. **第二阶矛盾：分布式存储 `210×` 微键扇出爆炸与 Handoff 写回闸门阻塞（`opt12 -> P0 storeopt`）**
   - 39 层独立生成 `10.5 KB` 微键导致两台 P 在 1500s 内发起 `193` 万次 `load_get` RPC（加载线程 `92%` 阻塞），且延迟至退役期导出卡住消费者写回闸门。关闭 C4A 跨层置换使 39 层物理块连续对齐，移植 `cprefix` 复合键聚合（单段 `409 KB` RDMA）、Handoff 即时快照及 ZMQ 带外控制/命令通道后：**Store RPC 压降 `27.8×`（`193万 → 6.9万`），`lookup_exists` 提速 `43.6×`（`940 ms → 21.6 ms`），`HandoffExportGate` 等待从最高 `7.11 s` 彻底归零（`0.000 s`），P 侧 SM 利用率从 `36.2%` 跃升至 `44.2%`，稳态吞吐升至 `508 / 545 tok/s`**。
3. **第三阶矛盾：分段图编译失效导致的 TP 规约退化、逐层宿主 GIL 抖动与跨对会话漂移（`P0 -> P1 p1opt`）**
   - `BreakableCUDAGraph` 强制关闭 Inductor Pass，使每层 2 次 `AllReduce + RMSNorm` 退化为未融合核，多机 `PP2×TP4` 误判节点数未走单机 NVSwitch `trtllm` 对称内存，稀疏索引器小图上限（`<=32`）在 `MTP k=2` 下溢出，且写回异步包装器引入 `106 us/层` Python GIL 阻塞。打通 Eager/分段图 `trtllm` 融合规约（含 MTP 层）、扩容小图至 `128` tokens、改为模型线程直调 C++ 写回队列并引入负载封顶会话亲和路由（`sticky_balanced`）后：**PP0 39 层单步 GPU 跨度从 `35.1 ms` 压至 `29.3 ms`（`−16%`），跨对会话迁移从 `51.0%` 降至 `8.8%`，每请求重算反超原生 Baseline（`4.64K vs 4.80K`），稳态吞吐达 `521 / 560 tok/s`，TTFT p50 缩短至 `223.7 s`**。
4. **第四阶矛盾：双相位交替导致的稳态刷新 100% 失效、`15.2 ms` 隐式同步 D2H 停顿与 PP1 步尾串行开销（`P1 -> P2 p2opt_v2`）**
   - 双主机联合 Kineto 剖析揭露：PP 双相位轮转使 `FlashMLASparseMetadataBuilder` 每步退回全量重建，并在 `use_async_spec_decode` 下触发 `cm.seq_lens_cpu` 隐式同步拷贝（单步阻塞 PP0 主线程 **`15.21 ms`**！），而 PP1 步尾的拒绝采样与 2 轮 MTP Drafter 串行消耗 `~10 ms`。实现按精确 `query_start_loc` 键控的多布局稳态刷新、切换锁页乐观长度、单核批处理 39 层 `is_valid` 与索引器块表裁剪，并为 Target/Draft `compute_logits` 及 D 侧 MTP 注意力接入预捕获微图后：**PP0 步间元数据耗时从 `20.6 ms` 暴跌 `10.5×` 至 `1.98 ms`，PP1 `sample_tokens` 从 `9.8 ms` 压至 `6.4 ms`；受控 `bs=8` 有效 ITL 降至 `24.69 ms`（追平无 UKV 原生！）；32 卡全量压测客户端 ITL p50 从 `36.94 ms` 骤降至 `32.21 ms`（`−12.8%`），ITL p99 `48.24 ms` 反超原生 Baseline（`49.64 ms`）！**
5. **第五阶矛盾：P 侧无重排引用计数“零整块回收”黑洞、跨 PP 阶段木桶短板与高水位队头饥饿（`P2 -> P3 p3kvopt`）**
   - 在 `PERMUTE=0` 下，跨 39 层捆绑块在全部层同时释放的概率为 $0.4^{39} \approx 2.9 \times 10^{-16}$（`WARM_DONE` 整块回收率 `0%`），每条解码会话在 P 上钉死 **100%** 提示词块；叠加 `PP0`（`36.9 GiB`）与 `PP1`（`25.8 GiB`）相差 `11.1 GiB` 的木桶短板及 `1.11 GiB` 过度预留工作区，把 `P_run` 锁死在 `1.80`（`16.9%` 空步）。通过 **32 MiB 锁页 D2H 流式聚合缓冲** 解耦 `C4A_PERMUTE=1` 与 `STORE_COALESCE_PACKED_BLOCK=1`、引入 `O(1)` 延迟键淘汰（`C4A_PERMUTE_KEYS=evict` + `trust_own_table=True`）、调整 `VLLM_PP_LAYER_PARTITION=41,37` + 工作区减半（`MULT=2`）并启用 `FIT_CHUNKS_TO_KV=1` 与 `prompt_token_ids` 直通后：**单台 P 物理池暴涨 `+25.2%`（`865K → 1.083M` tokens），`WARM_DONE` 当场回收 `52.0%` 物理块（两对累计净回收 `198.8 万` 块），`P_run` 跃升 `+37.5%`、空步砍半至 `8.9%`；32 卡全量压测稳态输出吞吐暴涨 `+20.3%` 至 `617 / 639 tok/s`（全程突破 `501.54 tok/s`，较初始版累计 `+59.1%`），TTFT p50 狂降 `−70.9 s` 至 `172.32 s`（逼近非守恒原生 `158.4 s`）！**

---

## 2. 五阶段代码与配置演进全景表

所有核心代码改动位于 `/dockerdata/wt-ukv-glm51`，4 台测试节点（`28.12.25.81`、`28.12.25.175`、`28.12.128.166`、`28.12.131.87`）同步部署树演进链为：`kc1_glm_p16` → `kc1_glm_p16_opt12` → `kc1_glm_p16_storeopt` → `kc1_glm_p16_p1opt` → `kc1_glm_p16_p2opt` → **`kc1_glm_p16_p3kvopt`**。

| 阶段 | 核心技术点 | 涉及关键文件 | 关键配置 / 环境变量 |
| :--- | :--- | :--- | :--- |
| **Dir 1+2**<br>(`opt12`) | • NIXL Region 0/1 块级描述符聚合 + `_NixlWarmPullThread` 后台拉取<br>• `ukv_publish_and_group_token_rows_kernel` 双图节点融合发布与分组<br>• SM90 FlashMLA 单趟 `warpgroup0_sync` 死锁修复 | `nixl/{metadata.py,base_worker.py,pull_worker.py}`<br>`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`<br>`unified_kv/{fused_publish.py,peer_fetch.py}`<br>`patches/flashmla-sm90-v32-single-pass.patch` | `UNIFIED_KV_NIXL_COALESCE_REGIONS=1`<br>`UNIFIED_KV_NIXL_BG_PULL_THREAD=1`<br>`UNIFIED_KV_TOKEN_FUSED_PUBLISH=1`<br>`UNIFIED_KV_MLA_GRAPH_FRONT=1` |
| **P0**<br>(`storeopt`) | • 39 层掩码等价复合键聚合（`CoalescedGroupBundle`，单键 `409,344 B`）<br>• Handoff 即时导出快照（`UKV_STORE_EXPORT_AT_HANDOFF=1`）<br>• P 侧 ZMQ 带外控制/命令通道（`29650`/`29651`）+ 异步步报告 + 提前一拍调度 | `mooncake/store/{worker.py,scheduler.py,connector.py}`<br>`unified_kv/{ctrl_channel.py,step_report.py}`<br>`v1/core/sched/scheduler.py`<br>`v1/engine/core.py`, `multiproc_executor.py` | `UNIFIED_KV_PRODUCER_C4A_PERMUTE=0`<br>`UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1`<br>`UKV_STORE_EXPORT_AT_HANDOFF=1`<br>`UNIFIED_KV_CTRL_CHANNEL=1` (P only)<br>`VLLM_ENGINE_SCHEDULE_AHEAD=1` (P only) |
| **P1**<br>(`p1opt`) | • 多机 `PP2×TP4` 单机 TP 组识别，启用 FlashInfer `trtllm` 对称内存融合规约<br>• Eager / `BreakableCUDAGraph` 接入主干层与 `DeepSeekMTP` 融合 `AllReduce+RMSNorm`<br>• 索引器解码小图扩容至 `<=128` tokens；去除逐层视图/流查询/`_ASYNC_SUBMIT` GIL 阻塞<br>• 修复 NIXL 正常退役误报警；代理支持 `sticky_balanced` 亲和溢出路由 | `device_communicators/flashinfer_all_reduce.py`<br>`layers/{fused_allreduce_gemma_rms_norm.py,sparse_attn_indexer.py}`<br>`models/{deepseek_v2.py,deepseek_mtp.py}`<br>`unified_kv/{sparse_mla_split.py,staging_provider.py,worker_placement.py}`<br>`nixl/peer_fetch_negotiation.py`, `ukv_pair_proxy_rs.py` | `VLLM_EAGER_FUSED_ALLREDUCE_RMS=1` (默认开)<br>`UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=0` (默认关)<br>`--prefill-routing sticky_balanced` |
| **P2**<br>(`p2opt_v2`) | • `FlashMLASparseMetadataBuilder` 开启多布局稳态刷新（按精确 `query_start_loc` 元组键控共享缓冲）<br>• 读取锁页乐观长度 `seq_lens_cpu_upper_bound`，消除 `15.2 ms` 隐式同步 D2H<br>• Triton 单核批处理 39 层 `is_valid`；索引器跨 39 组共享 MTP 刷新并按活跃列裁剪块表拷贝<br>• Target/Draft `compute_logits` 预捕获桶图 + D 侧 MTP 层 `LayoutGraphCache` 微图<br>• 对齐 Humming `group_size=0` 输入量化与 P 侧 `0.90` 显存安全水位 | `attention/backends/mla/{flashmla_sparse.py,indexer.py}`<br>`unified_kv/sparse_mla_split.py`<br>`spec_decode/llm_base_proposer.py`<br>`v1/worker/gpu_model_runner.py`<br>`common_mtp_burst_glm51_hum_p16_p2opt.env` | `VLLM_HUMMING_INPUT_QUANT_CONFIG={"dtype":"float8e4m3","group_size":0}`<br>`UKV_P_GPU_MEM_UTIL=0.90`<br>`--sticky-spillover-gap 8` |
| **P3**<br>(`p3kvopt`) | • `32 MiB` 锁页 D2H 流式聚合缓冲解耦 `C4A_PERMUTE=1` 与 `STORE_COALESCE=1`（`WARM_DONE` 回收 `52%` 整块 + 单段 RDMA 写入）<br>• `C4A_PERMUTE_KEYS=evict` + `post_dispatch` 消除 `112K` 键交换停顿；`trust_own_table=True` 修复延迟键淘汰下的导出错位<br>• `VLLM_PP_LAYER_PARTITION=41,37` 消除 PP 木桶短板 + FlashMLA 工作区减半（P 池扩容 `+25.2%`）<br>• 启用 `FIT_CHUNKS_TO_KV=1`、`prompt_token_ids` 直通、代理 Token 背压溢出与断连熔断 | `mooncake/store/worker.py`<br>`unified_kv/{finalize.py,config.py}`<br>`v1/core/{kv_cache_coordinator.py,kv_cache_manager.py}`<br>`v1/core/sched/scheduler.py`<br>`attention/backends/mla/flashmla_sparse.py`<br>`entrypoints/openai/chat_completion/{protocol.py,serving.py}`<br>`renderers/online_renderer.py`, `ukv_pair_proxy_rs.py` | `UNIFIED_KV_PRODUCER_C4A_PERMUTE=1`<br>`UNIFIED_KV_C4A_PERMUTE_KEYS=evict`<br>`UNIFIED_KV_FIT_CHUNKS_TO_KV=1`<br>`VLLM_PP_LAYER_PARTITION=41,37`<br>`VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2`<br>`UKV_P_GPU_MEM_UTIL=0.915`<br>`--forward-prompt-token-ids` |

---

## 3. 微秒级 Kineto 硬件剖析、16 卡受控解码与 P3 容量探针演进（`pair_g1`）

### 3.1 16 卡受控解码与 Kineto 内核演进（16K 上下文，`D_running == 8 / 16 / 32`）

| 剖析与受控指标 | 无 UKV 原生 (`bs16_ukv_off`) | `opt12` (Dir 1+2) | `p1opt` (+P1) | **`p2opt` (+P1+P2)** | **全周期改善幅度** |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **PP0 39 层单步 GPU 跨度 (`bs=16`)** | `23.71 ms` | `34.1–36.1 ms` | **`28.9–29.8 ms`** | **`28.9–29.6 ms`** | **层内缩短 `−5.5 ~ −6.5 ms/步`** |
| **PP0 39 层通信 (+RMSNorm) 耗时** | `0.89 ms` | `7.76–9.73 ms` (`multimem`) | **`4.76–5.97 ms`** (`trtllm`) | **`~4.7 ms`** (`trtllm`) | **单次无偏斜核从 `15–51 us` 降至 `7.2 us`** |
| **PP0 步间注意力元数据耗时 (`CPU`)** | `0 ms` (全图) | `~21.0 ms` (含同步 D2H) | `20.56–23.80 ms` | **`1.96–2.05 ms`** | **提速 `10.5×`（消除 `15.2 ms` D2H 停顿）** |
| **PP1 步尾 `sample_tokens` + 2 轮 MTP** | `~2.5 ms` | `~10.5 ms` | `9.13–10.91 ms` | **`6.33–6.60 ms`** | **步尾串行开销削减 `~38%`** |
| **受控 `bs=8` 稳态有效 ITL p50** | `15.27 ms`* | `27.66 ms` (`289 tok/s`) | `28.12 ms` (`286 tok/s`) | **`24.69 ms` (`323.5 tok/s`)** | **`−3.0 ms`（单用户突破 `40.4 tok/s`）** |
| **受控 `bs=16` 稳态有效 ITL p50** | `18.89 ms`* | `31.88 ms` (`500 tok/s`) | `32.55 ms` (`481 tok/s`) | **`30.60 ms` (`522.4 tok/s`)** | **引擎半步周期降至 `37.50 ms`** |
| **受控 `bs=32` 满载有效 ITL p50** | `27.91 ms`* | `42.65 ms` (`745 tok/s`) | `42.89 ms` (`739 tok/s`) | **`39.89 ms` (`800.6 tok/s`)** | **单对解码吞吐突破 `800 tok/s`！** |
| **`8+24` 并发 Handoff 探针基准步长 p50** | — | `73.47 ms` (`+20%→+1.5%`) | `76.27 ms` | **`64.97 ms`** (`p99 68.0 ms`) | **解码步长更快且抗 Handoff 干扰稳定** |

> *注：`bs16_ukv_off` 为关闭 Unified KV 缺页检测与跨卡按需拉取的纯本地上限对照；`p2opt` 与其仅剩的 `~5–6 ms/阶段` 差值完全对应 39 层 `detect_mark + ukv_publish_and_group_token_rows + ukv_map + tokbuf_fill` 的按需拉取固有算子成本。

### 3.2 P3 单对确定性容量与整块释放微探针（`verify_p3_kvopt.py`）

| 探针核验项 | P2 (`kc1_glm_p16_p2opt`) | **P3 (`kc1_glm_p16_p3kvopt`)** | 机制验证结论 |
| :--- | ---: | ---: | :--- |
| **P 侧 `PP0 / PP1` 可用 KV 显存** | `36.90 GiB / 25.81 GiB` (极差 `11.1 GiB`) | **`33.93 GiB / 32.29 GiB`** (极差 `1.6 GiB`) | `41,37` 层切分 + 工作区裁剪消除木桶短板 |
| **单台 P 瓶颈段物理块 / KV 总容量** | `67,585` 块 / `865,087` tokens | **`84,647` 块 / `1,083,481` tokens** | **单台 P 物理容量净增 `+25.2%` (`+218.4K` tok)** |
| **单台 D 瓶颈段物理块 / KV 总容量** | `76,528` 块 / `979,558` tokens | **`87,792` 块 / `1,123,737` tokens** | **单台 D 物理容量净增 `+14.7%` (`+144.2K` tok)** |
| **单请求 `WARM_DONE` 整块释放率 (`ukvkv`)** | **`0.0%`** (`fin_warm == fin_cold`) | **`52.0%` 总块回收** (`763 → 366` 块) | `100%` Indexer 块 + **`40.0%` C4A 整块**即时回池 |
| **52.6K 父请求 + 8 路子智能体亚秒导出** | `99.91%` 命中 (`TTFT p50 19.29 s`) | **`99.91%` 命中 (`TTFT p50 16.46 s`)** | 锁页 D2H 单段 Put + 连续 Get 100% 字节精确等价 |

---

## 4. 32 卡 `2P2D` AgentX P128 全量压测总对比（`1800s + 600s grace`）

全部实验均在同规格 4 机 32×H20-3e 上运行标准 `inferencex-agentx-mvp`（`concurrency=128`、`seed=42`、200K 最大上下文、`--burst-phase-starts`）：

| 核心指标 | 原生 Baseline<br>(非守恒 `E2p2d`) | 初始 `UKV-16`<br>(`hum3`) | 预备轮 `opt12`<br>(Dir 1+2) | P0 `storeopt`<br>(Store+OOB) | P1 `p1opt`<br>(+AR融合/亲和) | P2 `p2opt_v2`<br>(+多布局刷新/步尾图) | **P3 `p3kvopt`<br>(+C4A重排/P池扩容)** | **累计优化成果 (`hum3 -> P3`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **全程输出吞吐 (`out_tok/s`)** | `619.77` | `315.18` | `418.89` | `437.12` | `434.50` | `438.75` | **`501.54`** | **`+59.1%`** |
| **全程完成请求数 (`reqs`)** | `1,593` | `859` | `1,136` | `1,202` | `1,197` | `1,185` | **`1,411`** | **`+64.3%`** |
| **固定窗 `[300, 1800)s` (`tok/s`)** | `759` | `385.0` | `488.5` | `508.0` | `521.0` | `513.0` | **`617.0`** | **`+60.3%`** (`385 → 617`) |
| **固定窗 `[900, 2700)s` (`tok/s`)** | `767` | `421.3` | `528.7` | `545.0` | `560.0` | `543.0` | **`639.0`** | **`+51.7%`** (`421 → 639`) |
| **固定窗 `[300, 1800)s` 请求率 (`req/s`)** | `0.858` | `0.430` | `0.586` | `0.616` | `0.625` | `0.617` | **`0.755`** | **`+75.6%`** |
| **客户端 TTFT p50 (`s`, 全程)** | `158.4` | `329.7` | `249.7` | `237.0` | `226.7` | `243.2` | **`172.32`** | **缩短 `−157.4 s` (`−47.7%`)，逼近原生！** |
| **`[300, 1800)s` TTFT p50 / p90 (`s`)** | `158.4 / 206.2` | — | — | `239.9 / 284.7` | `234.0 / 308.9` | `252.3 / 314.4` | **`175.1 / 246.2`** | **较 P2 狂降 `−77.2 s` (`−30.6%`)** |
| **客户端 ITL p50 (`ms`, 全程)** | `25.28` | `45.33` | `35.41` | `37.44` | `36.94` | **`32.21`** | `40.24`‡ | P2 最低 `−28.9%`；P3 承载 `+51%` D 并发 |
| **客户端 ITL p90 / p99 (`ms`, 全程)** | `35.41 / 49.64` | `70.44 / 107.22` | `42.25 / 50.45` | `44.45 / 54.50` | `44.50 / 58.99` | **`38.89 / 48.24`** | `49.71 / 66.39`‡ | P2 p99 反超原生；P3 p99 缩短 `−38.1%` |
| **P 实算吞吐 (`[300, 1800)s`, `tok/s`)** | `4.31K` | `~2.75K` | `3.45K` | `3.48K` | `3.36K` | `3.20K` | **`3.86K`** | **较 P2 提升 `+20.6%`** |
| **P 平均在跑 `P_run` / 高水位空步率** | `1.44` / — | `1.17` / `33.4%` | `1.79` / `17.4%` | `1.89` / `15.9%` | `1.83` / `19.2%` | `1.80` / `16.9%` | **`2.47` / `8.9%`** | **`P_run +111%`，空步率压缩 `3.8×`** |
| **两台 D 平均在跑并发 `D_run`** | `19.46` | `19.08` | `18.92` | `20.23` | `20.37` | `17.06` | **`25.70`** (峰值 `42`) | **解锁 P 池后在线解码并发涨 `+50.6%`** |
| **C4A 累计整块回收 (`pair_g0+g1`)** | — | `0` | `0` | `0` | `0` | `0` | **`1,988,270` 块** | **净回收近 `200 万` 块，`0` 失配** |
| **两台 P `load_get` RPC (`[300,1800)`)** | `9,194` | `1,493,213` | `1,931,180` | `69,390` | `~62,000` | `~60,000` | **`~65,000`** (`0` 失败) | **在多跑 `+19%` 请求下仍保持 `~30×` 压缩** |
| **P 每请求实算 (`[900, 2700)s`)** | `4.80K` | `~6.4K` | `4.93K` | `4.89K` | `4.64K` | `4.69K` | **`4.84K`** (`92.5%` 复用) | **前缀复用率与原生 Baseline 完全持平** |
| **引擎运行时错误 / Store 失败数** | `0 / 0` | `13 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | **`0 / 0`** | **全链路引擎与存储零报错** |

> ‡ **关于 P2 与 P3 的吞吐-延迟工作点移位说明**：P3 打开 P 侧容量阀门后，从 P 队列解放出的会话大量涌入 D 侧，使两台 D 的稳态在线并发 `D_run` 从 P2 的 `17.06` 条（`8.5/台`）暴涨 **`+50.6%` 至 `25.70` 条（`12.9/台`，峰值 `42` 条）**。更大的解码批大小自然使单步耗时略增（ITL p50 `32.21 → 40.24 ms`），但换来了系统总输出吞吐 **`+20.3%` 的飞跃（`513 → 617 tok/s`）** 与客户端排队 **TTFT p50 缩短 `−70.9 s`（`243.2 → 172.3 s`）**。

---

## 5. 关键工程经验与踩坑纪实（Lessons Learned）

1. **延迟键淘汰（`post_dispatch`）与 Handoff 快照（`pin_export_blocks`）的陈旧哈希表竞态陷阱**：
   - 当开启 `UNIFIED_KV_PRODUCER_C4A_PERMUTE=1` 并将会话私有块的哈希淘汰推迟到 `post_dispatch` 时，`_settle_unified_kv_c4a_permutation` 虽已同步交换了 `req_to_blocks`，但 `cached_block_hash_to_block` 中仍残留重排前的旧 `(key, block_id)` 映射。若紧接着执行的 `UnifiedKVHandoffPrefix.pin` 仍检查 `cache.contain(key, row[page].block_id)`，会因失配回退至 `cache.get_all_blocks(key)` 捞出重排前的错误块写入 Store（表现为首轮输出正常、次轮 Store 命中乱码）。**在 Handoff 时刻请求尚未释放任何页，必须启用 `trust_own_table=True` 直接采信重排后的 `row[page]`**。
2. **双相位持久批次共享缓冲区的“同桶异构布局”陷阱**：
   - 在 `VLLM_V1_PP_DECODE_CADENCE=1` 下，Phase A（例如 5 个活跃请求）与 Phase B（例如 7 个活跃请求）会被双双填充进同一个 CUDA Graph 桶（`num_reqs_padded = 8, num_tokens_padded = 24`）。若多布局稳态刷新仅以 `(num_reqs_padded, max_query_len)` 作为共享 `req_id_per_token_buffer` 的缓存键，切换至 Phase B 时会跳过更新，导致第 5、6 号请求的查询 token 读到填充值 `0`（错误关注请求 0 的 KV 页），使 MTP 接受率从 `2.48` 暴跌至 `1.62`！**必须使用精确的 `tuple(query_start_loc_cpu.tolist())` 作为布局签名**。
3. **异步投机解码下的惰性 `.seq_lens_cpu` 同步陷阱**：
   - `CommonAttentionMetadata.seq_lens_cpu` 属性在 `_seq_lens_cpu is None`（`use_async_spec_decode` 默认行为）时会静默调用 `self.seq_lens.to("cpu")`，在流水线步间制造高达 **`15.2 ms`** 的全流同步停顿。所有宿主侧边界估算与 LRU 时间戳必须读取锁页乐观上界 `seq_lens_cpu_upper_bound`。
4. **轻量 C++ 任务的 Python 辅助线程反优化与 NIXL 线程上下文协同**：
   - 当底层 C++ 提交函数（`submit_prepared_writeback`）仅耗时 `~35 us` 且内部已释放 GIL 时，在 Python 层用 `Queue.put + Event.wait` 包装异步提交反而因 GIL 抢占与线程唤醒在每层引入 `106 us` 阻塞及跨 TP Rank 相位差；此外在启用 `_NixlWarmPullThread` 后台拉取线程时，需保留 NIXL `enable_prog_thread=True` 以避免 `nixlUcxDedicatedThread` 无上下文状态轮询段错误。
5. **多机 `PP × TP` 下通信域拓扑判定与 Gloo / VMM 分配器约束**：
   - 判断对称内存 AllReduce 是否可用时必须检查 `get_tp_group().cpu_group` 所跨物理节点数而非全局 `get_node_count()`；向 Gloo `cpu_group` 传参时必须显式指定 `device="cpu"`；且使用 RDMA 注册 KV 池的 `MultiConnector` 不可直接开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（VMM 重映射会使 IB MR 失效，vLLM 会主动拦截）。

---

## 6. 当前架构物理边界总结

经过 **Dir 1+2 → P0 → P1 → P2 → P3** 五轮系统化攻关，GLM-5.1 Unified KV (`page=16` + `addressing=token`) 已在 **严格池守恒（`UNIFIED_KV_CONSERVE_POOL=1`，D 侧节省 `60%` KV 显存）** 的苛刻约束下：
- 将稳态输出吞吐从初始 `385 / 421 tok/s` 推升至 **`617 / 639 tok/s`（提升 `+60.3% / +51.7%`，达到非守恒 100% 双份显存原生 Baseline `759 / 767 tok/s` 的 `81.3%–83.3%`）**；
- 将客户端 **TTFT p50 从 `329.7 s` 压降至 `172.32 s`（缩短 `−47.7%` / `−157.4 s`，与非守恒 Baseline 的 `158.4 s` 仅差 `8.8%`）**；
- 在更高并发档位（如 `P192 / P256`）下，非守恒 Baseline 的 D 侧将率先撞上 100% 显存抢占墙，而本套 `kc1_glm_p16_p3kvopt` 架构（D 侧稳态 KV 占用仅 `52.0%`，单台 D 等效承载容量超 `2.5M` tokens）具备充足的线性扩展空间以实现对非守恒 Baseline 的总吞吐反超。

---

## 7. 相关阶段性报告与产物索引

- **阶段报告链**：
  1. Dir 1+2 报告：[`REPORT_glm51_ukv_p16_opt12_and_next_gap_20261114.md`](REPORT_glm51_ukv_p16_opt12_and_next_gap_20261114.md)
  2. P0 存储与带外通道报告：[`REPORT_glm51_ukv_p16_storeopt_20261114.md`](REPORT_glm51_ukv_p16_storeopt_20261114.md)
  3. P1 融合规约与去宿主抖动报告：[`REPORT_glm51_ukv_p16_p1opt_20261114.md`](REPORT_glm51_ukv_p16_p1opt_20261114.md)
  4. P2 多布局稳态刷新与步尾图化报告：[`REPORT_glm51_ukv_p16_p2opt_20261114.md`](REPORT_glm51_ukv_p16_p2opt_20261114.md)
  5. P3 预填充节点 KV 容量释放与交接重排报告：[`REPORT_glm51_ukv_p16_p3kvopt_20261114.md`](REPORT_glm51_ukv_p16_p3kvopt_20261114.md)
- **32 卡 `2P2D` 压测原始产物目录**（位于 `/dockerdata/ukv3m/agentx_repro/runs4p4d/`）：
  - `ukv_2p2d_glm51_p16_hum3_p128/`（优化前基线）
  - `ukv_2p2d_glm51_p16_opt12_p128/`（Dir 1+2）
  - `ukv_2p2d_glm51_p16_storeopt_p128/`（P0）
  - `ukv_2p2d_glm51_p16_p1opt_p128/`（P1）
  - `ukv_2p2d_glm51_p16_p2opt_v2_p128/`（P2）
  - `ukv_2p2d_glm51_p16_p3kvopt_p128/`（P3 C4A重排+P池扩容）
  - `ukv_2p2d_glm51_p16_p4route_p128/`（P4 Token 感知背压路由 + 增量导出剪枝，100% 零错双对均衡）
  - `ukv_2p2d_glm51_p16_p5itl20_p128/`（P5 `UKV_D_MAX_NUM_SEQS=20` 闭环限批验证：`621 / 649 tok/s`，100% 零错）
  - `ukv_2p2d_glm51_p16_p6cg3x_p128/`（P6 MTP 3× 整除捕获桶 + `MAX_LAYOUTS=24`：100% 零错，ITL p99 压降至 `67.93 ms` (`−20%`)，双 P 实算达 `4.24K tok/s`）
  - `ukv_2p2d_glm51_p16_p7grpopt_p128/`（P7 79 组控制面向量化折叠 + C++ 零拆箱热页钉扎 + 后台全帧分块流控 [`RATIO=0.40`]：客户端 ITL `36.48 / 45.30 / 61.02 ms`，全程吞吐 `521.65 tok/s`）
  - `ukv_2p2d_glm51_p16_p8r55_p128/`（P8 守恒池常驻比消融 [`RATIO=0.55`]：稳态输出 `651 / 676 tok/s`、TTFT p90 `254.72 s`，ITL p50 `40.55 ms`）
  - `ukv_2p2d_glm51_p16_p9hostopt_p128/`（**P9 Handoff 调度器/Worker 主线程阻塞清零 + 惰性驻留表 + 活跃列裁剪 [`RATIO=0.40` 终极全优版]：100% 零错，客户端 ITL p50/p90/p99 全面压至 `33.00 / 40.84 / 51.17 ms`（p99 `51.17 ms` 已追平非守恒原生 `49.27 ms`！），同时稳态输出暴涨至 `673 / 694 tok/s`（达非守恒双份显存原生的 `88.7%–90.5%`！）、全程吞吐达 `543.91 tok/s`（较初始版 `+72.6%`）、P 完成率达原生的 `97.1%`，且 D 侧稳态 KV 占用仅 `49.3%`！**）
- **最新代码树与启动环境**：
  - 源码工作区：`/dockerdata/wt-ukv-glm51`
  - 4 机同步部署树：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p9hostopt`（含 `_ext`，`.py` 指纹 `645109a16e40`，`_ext` 指纹 `6622014799e2`）
  - 启动配置文件：`/dockerdata/ukv3m/agentx_repro/scripts3m/common_mtp_burst_glm51_hum_p16_p9hostopt.env`（推荐生产全优默认档）
