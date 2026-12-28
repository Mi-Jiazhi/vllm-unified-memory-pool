# GLM-5.1-FP8 `P = PP2×(DP4+EP4) → D = PP2×TP4` 在线解码 ITL 劣化与 P 端驻留池容量瓶颈深度归因及解决方案

- **创建日期**：2026-11-22
- **前置报告与代码基线**：
  - [`REPORT_glm51_ukv_dp4ep4_nomtp_vs_hisparse_4p4d_20261122.md`](REPORT_glm51_ukv_dp4ep4_nomtp_vs_hisparse_4p4d_20261122.md)（64 卡 `4P4D` No-MTP 正面对比实测）
  - [`REPORT_glm51_fixedbs_7arms_nomtp_20261121.md`](REPORT_glm51_fixedbs_7arms_nomtp_20261121.md)（离线 `72K` 定批 No-MTP 7 路 `ITL(bs)` 基准）
  - [`REPORT_glm51_ukv_p16_p3kvopt_20261114.md`](REPORT_glm51_ukv_p16_p3kvopt_20261114.md)（`PP2×TP4` 架构下 P3 `C4A_PERMUTE=1` + 锁页反弹缓冲整块回收实证）
  - Git Worktree：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`，当前 `HEAD: 0b12bbf220`）
  - 集群部署树与脚本：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4{,_ext}`、`/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py`

---

## 1. 问题背景与核心矛盾定量陈述

在完成代理层两级精确账本（`dp_decode_held_tokens` + `pair_d_committed` + `/metrics` 闭环背压）与 P 端带老化 SJF 调度后，64 卡 `4P4D` No-MTP `P192` 压测已成功消除跨 Pair 与跨 DP 的严重倾斜（Pair 间 `D_kv` 极差中位数压至 `8.0%`，4 台 D 均匀运行在 `89.8%` **水位、**`96.9` **条总并发 =** `24.2 条/D`，`0` 抢占），且在 `P192` 下兑现了对 HiSparse No-MTP 的单步延迟优势（ITL `64.08 ms` vs `71.09 ms`，快 `9.9%`）。

然而，对比离线定批 `N4` 曲线与在线 HiSparse `P192` 表现，当前 `DP4+EP4` 架构暴露出阻碍总吞吐突破 `2,000+ tok/s` 的**两大核心瓶颈**：

| 核心问题                       | 实测现象与定量差距                                                                                                                                                                                           | 直接后果                                                                                               |
| :------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------- |
| **问题一：在线解码 ITL 较离线定批显著劣化** | 在相同单 D 并发（`~24 条/D`）下，离线定批 `N4`（`72K`）ITL 为 `48.15 ms`（单 D `498.4 tok/s`，4D 理论 `1,994 tok/s`），而在线 AgentX `P192` 实测 ITL 升至 `64.08 ms`**（**`+15.93 ms` **/** `+33.1%`**）**，单 D 吞吐降至 `378.6 tok/s`。    | 4D 总稳态吞吐损失约 `~480 tok/s`（`1,994 → 1,514.5 tok/s`）。                                                 |
| **问题二：P 端驻留池高水位封顶 4D 总并发** | 在 `P192` 下 UKV P 端平均 KV 水位高达 `83.7%`（`pair_g1` 中 `15%–30%` 采样点因 P 端等待解码释放 KV 而排队），将 4D 稳态并发封顶在 `96.9` **条（**`24.2 条/D`**）**；而“即算即放”的 HiSparse P 端均值仅 `62.1%`，4D 并发推至 `121.2` **条（**`30.3 条/D`**）**。 | 尽管 UKV 单条解码速度比 HiSparse 快 `+9.9%`，但因在途解码条数少 `20.0%`，总吞吐仍落后 `-11.9%`（`1,514.5` vs `1,718.7 tok/s`）。 |

---

## 2. 现状核查：现在 P 节点还有 CSA 置换吗？

在当前代码库中，“CSA 置换”涵盖**预填充末期跨层块内重排（Permutation）**与**解码期热冷页动态写回置换（Swap / Writeback）**两个独立阶段。核查 `/dockerdata/wt-ukv-glm51-dp4` 代码与 `run_4p4d_glm51_dp4.py` 运行配置确认：**这两项机制在当前** `DP4+EP4` **配置下全部处于关闭状态**。

### 2.1 阶段一：P 节点预填充完成时的 CSA/C4A 跨层热冷页重排（`UNIFIED_KV_PRODUCER_C4A_PERMUTE`）——当前【关闭】

1. **配置定位**：`run_4p4d_glm51_dp4.py:259` 显式设置了 `UNIFIED_KV_PRODUCER_C4A_PERMUTE=0`。
2. **物理块结构与引用计数钉死机制**：
   - 在 `GLM-5.1`（每 PP 阶段 39 层）中，KV 池采用双区域重叠通用块（`bytes_per_block = 409,344 B`，见 `pair_g1/prefill_dp0_pp0.log`）：
     - **Group 0（Indexer 区域）**：39 层 `indexer.k_cache` 合用，`block_size = 64` tokens（`329,472 B`），`transfer_mode = "full"`。一段 `64` tokens 占用 **1 个通用块**，占请求总物理块数的 `20%`（`1 / (1 + 4)`）。
     - **Groups 1..39（CSA / Sparse MLA 区域）**：39 个稀疏 MLA 层各自独立为 1 个 Group，`block_size = 16` tokens（每层槽位 `10,496 B`，39 层合计 `409,344 B`），由 `C4ABundleAllocator`（`vllm/v1/unified_kv/bundle_allocator.py:61-130`）按逻辑页序号捆绑分配——即第 `k` 个通用块同时存放全部 39 层的第 `k` 个 `16`-token 页，块的引用计数等于 `len(bundle.holders[k])`（初始为 `39`）。一段 `64` tokens 占用 **4 个通用块**，占请求总物理块数的 `80%`。
   - 当 D 完成初始静态热页拉取（`r = 0.20`）并回传 `WARM_DONE` 时，P 侧 `Scheduler._apply_unified_kv_warm_releases()`（`vllm/v1/core/sched/scheduler.py:4828-4918`）执行释放：
     - **Group 0 物理块**：因 `100%` 移交 D，全部释放回池（回收全部块的 `20%`）；
     - **Groups 1..39（CSA 捆绑块）**：因 `UNIFIED_KV_PRODUCER_C4A_PERMUTE=0`，每层按各自的 `score_topk` 独立释放 `20%` 的逻辑页槽位。任意一个通用物理块在全部 39 层**同时**被选为热页并使 `holders[k]` 归零的概率为 `0.20^39 ≈ 5.5 × 10^-28`！因此 **CSA 捆绑块的物理整块回收率为** `0%`——整段解码期间，P 节点被迫持驻 **100% 的 CSA 物理块**（总驻留比例高达 `80%`，而非理论上的 `0.80 × (1 - 0.20) = 64%`）。
3. **在** `DP4+EP4` **上重新开启的技术可行性（已完全就绪）**：
   - `wt-ukv-glm51-dp4` 已完整包含 P3 的 `32 MiB` 锁页 D2H 流式聚合缓冲 `_pack_bounce_buf`（`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py:1121-1125, 2042`），允许在 `C4A_PERMUTE=1` 打乱跨层槽位后仍以单段 `409 KB` 连续缓冲写入 MooncakeStore；
   - 在 `DP4+EP4` 下每个 P 副本的 `tensor_parallel_size = 1`（`world_size = pp_size * tp_size = 2`），`NixlBaseConnectorWorker._gather_unified_kv_c4a_topk()`（`vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:3354-3360`）直接命中 `if self.world_size == 1: return [local]` 短路分支，无需任何跨卡 `all_gather_object` 通信，且 `unified_kv_worker_rank` 返回 `0, 1` 与 `base_scheduler.py:922-946` 的阶段摘要校验天然吻合。

### 2.2 阶段二：解码期 D → P 热冷页动态写回置换（Swap / Writeback）——在多生产者模式下【关闭】，但残留无效 CPU 扫描

1. **多生产者短路逻辑**：
   - 在 `vllm/v1/unified_kv/sparse_mla_split.py:1314-1323` 与 `vllm/v1/unified_kv/worker_placement.py:632-641` 中，当 `session.is_multi_producer == True` 时，`plan_pipeline` 与 `_writeback_provider_key()` 直接返回 `None`。因此解码过程中 D 端常驻的 `20%` 热页不会与 P 端的 `80%` 冷页发生动态交换，冷页缺失全部由 `1024` 槽位的 `TokenBuffer` 吸收。
2. **残留的宿主侧空转扫描缺陷**：
   - `run_4p4d_glm51_dp4.py:368-372` 仍在 D 端传入了 `UNIFIED_KV_EVICTION_POLICY=hot`、`UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1` 与 `UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42`。
   - 这导致 `GPUModelRunner` 在每一步解码前向中仍调用 `start_unified_kv_writeback_step_prepare()` / `prepare_unified_kv_writeback_step()`（`vllm/v1/worker/gpu_model_runner.py:6103, 6168`），在第 0 层触发 `_scan_writeback_step_cohorts()` 遍历全部 39 层构造 `_WritebackCandidate` 列表，最后才在 `_writeback_provider_key()` 处因 `is_multi_producer` 丢弃（`worker_placement.py:836-850`），白白消耗主线程 CPU 时间。

---

## 3. 问题一深度归因：为何在线 ITL（`64.08 ms`）比离线 `N4`（`48.15 ms`）高 `+15.9 ms`？

通过对 `pair_h2/decode_pp0.log`、`pair_g1/decode_pp0.log` 与 `profile_export.jsonl` 做逐项拆解，锁定导致 `+15.9 ms` 差距的 **4 项定量根因**：

### 3.1 根因 1A（头号元凶）：`TP=1 → TP=4` 复制型 KV 的 **4 倍冗余 NIXL 热页拉取放大** 与大块突发拥塞

- **物理机制**：`GLM-5.1` 的 MLA KV 与 Indexer KV 在消费端 `TP0..TP3` 4 张卡上是完全一致的全复制数据（`_is_region_replicated == True`）。但在当前异构交接实现中，每当 1 条平均 `~73K` tokens 的请求从某个单卡生产者 `DP_r`（例如 GPU `0`）交接给 D（GPUs `4,5,6,7`）时，**D 的全部 4 个 TP Worker 会同时独立向同一张** `DP_r` **卡发起全量热页 NIXL READ**！
- **日志定量证据**（`pair_h2/decode_pp0.log`）：
  - 单次请求在单个阶段、单个 TP Worker 上的传输量约 `160–194 MB`（约 `7,200–7,500` 个 16-token 页描述符）；
  - 4 个 TP Worker 同时拉取同一张 `DP_r` 卡，使该 `DP_r` 卡瞬时承受 `4 × 194 MB ≈ 776 MB`**/阶段（双阶段合计** `~1.55 GB`**/请求）** 的突发读流量（4 倍读放大！）；
  - 更严重的是，`run_4p4d_glm51_dp4.py:378` 将分块与并发句柄调大到了 `UNIFIED_KV_WARM_READ_CHUNK=8192` 与 `UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=6`（而前序单生产者 `P7` 为避免挤占 NVLink 专门节流为 `CHUNK=2048, MAX_INFLIGHT=2`）。日志实测单次 `make_prepped_xfer + transfer` 的 `Avg post time` **高达** `37.5–42.2 ms`**（P90** `47–56 ms`**）**——不仅 `_NixlWarmPullThread` 长时间持锁拼装 7,500 个描述符造成 Python GIL 争用，而且未节流的 4 路并发 UCX/IPC 突发读取直接抢占了 `DP_r` 卡上持久核 `ukv_persistent_peer_fetch_kernel` 服务活跃解码批所需的 HBM 读带宽。

### 3.2 根因 1B：在线活跃解码请求的真实时间加权上下文长度比离线定批长 `+19.5%`

- **定量核验**：虽然 `P192` 稳态窗口新发起请求的算术平均输入长度（ISL）为 `72,962` tokens，但由于长上下文请求在 D 上的驻留时间与预处理/传输时间更长，对 `[900, 1800)s` 内每秒正在 D 上解码的活跃集合做**时间加权统计**，其实测平均上下文长度高达 `86,039` **tokens**（比离线 `N4` 固定 `72,000` tokens 长 `+14,039` **tokens /** `+19.5%`）。更长的序列直接增加了每步 78 层 `DeepseekV32Indexer` FP8 点积扫描的 KV 页数。

### 3.3 根因 1C：在线请求高频进出批次打破 `_steady_decode_attn_plans` 稳态元数据复用 + 残留写回扫描

- 离线定批 `N4` 在 20 秒测量期内 `request_ids` 元组恒定不变，100% 命中 `GPUModelRunner._refresh_steady_decode_attn_metadata()`（`gpu_model_runner.py:3220-3246`）的 ~2 ms 快速刷新路径；
- 在线 AgentX 每台 D 平均每 `~2 s` 就有请求完成退出或新请求完成 NIXL 拉取切入运行批，每次集合变化均触发 39 层注意力元数据的全量慢路径重建，叠加 2.2 节所述的 `EVICTION_POLICY=hot` 逐层无效写回候选扫描，在 No-MTP（每步仅产 1 token）下无法被摊薄。

---

## 4. 问题二深度归因：为何 P 端驻留池在 `P192` 下飙至 `83.7%` 并卡住 4D 并发？

除第 2.1 节已查明的 `UNIFIED_KV_PRODUCER_C4A_PERMUTE=0` **导致 80% 的 CSA 捆绑块在** `WARM_DONE` **后零回收**外，核查 `pair_g1` 启动日志还发现了两处严重的**静态显存浪费**：

1. **No-MTP 下沿用** `--pp-partition 39,39` **导致严重的跨阶段显存木桶短板（每卡白扔** `6.4–7.7 GiB`**！）**：
   - `PP1` 除了承载后半段 Transformer 层外，还独占承载大词表 `lm_head` 权重及采样 logits 缓冲区。`pair_g1` 实测启动日志显示：
     - **P 端（单 DP）**：`PP0` 可用 KV 显存为 `29.03 GiB`**（**`76,138` **块）**，而 `PP1` 仅为 `22.63 GiB`**（**`59,351` **块）**——受限于 PP 锁步一致块数约束，`PP0` 上整整 `6.40 GiB`**（**`16,787` **块 =** `+28.3%`**）显存被直接截断闲置**！
     - **D 端（TP4）**：`PP0` 可用 KV 显存为 `34.71 GiB`**（**`91,046` **块）**，而 `PP1` 仅为 `27.01 GiB`**（**`70,717` **块）**——`PP0` 上同样白白闲置了 `7.70 GiB`**（**`20,329` **块 =** `+28.7%`**）显存**！
2. **漏配** `VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2` **浪费预填充静态工作区**：
   - `vllm/v1/attention/backends/mla/flashmla_sparse.py:261` 默认按 `mult = 5` 预留 BF16 稀疏预填充工作区（`~1.11 GiB`/卡）；前序 `P3` 已证明在分块预填充（`p_chunk = 4096/8192`）下设为 `2`（`~0.44 GiB`/卡）完全充裕，漏配该项在每张 P 卡瓶颈段 `PP1` 上又多扣了 `~0.67 GiB`（约 `1,750` 块 × 4 DP = `~90K` tokens/P）。

---

## 5. 分级系统解决方案与收益测算

按“零改码立竿见影 → 轻量高收益代码优化 → 架构演进”分为三个层级推进：

### Tier 1：零核心改码（纯启动配置与轻量短路，立即可上机验证）

| 措施编号     | 针对问题                      | 具体参数 / 轻量调整                                                                                                                                                                                                                                      | 物理机制与定量预期收益                                                                                                                                                                                                                                                                                                                                               |
| :------: | :-----------------------: | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **S1-1** | **问题二** （P 池与 D 池木桶短板）    | 1. No-MTP 层切分由 `39,39` 改为 `41,37`（MTP `k=2` 下采用 `42,36`）； 2. P 端导出 `VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2`。                                                                                                                                     | 拉平 `PP0`（`~26.0 GiB`）与 `PP1`（`~26.5 GiB`）：单 DP 物理块从 `59,351` 跃升至 `~69,500+` **块（**`+17%~+20%`**）**，单 P 去重总容量从 `3.04M` 扩至 `~3.58M tokens`（4P 净增 `+2.16M tokens`）；同时单 D 容量从 `905K` 扩至 `~1.04M tokens`**（**`+15%`**）**。                                                                                                                                      |
| **S1-2** | **问题二** （CSA 捆绑块 0% 回收）   | P 端开启： • `UNIFIED_KV_PRODUCER_C4A_PERMUTE=1` • `UNIFIED_KV_C4A_PERMUTE_KEYS=evict` • `UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees,swap_block_keys,evict_c4a_keys` • 显式保持 `UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1`                     | 解锁预填充末期 CSA 跨层热冷页原位重排 + `_pack_bounce_buf` 单段 Store 导出：`WARM_DONE` 后单请求物理块回收率从 `20%`（仅 Indexer）提升至 `36%`**（**`100%` **Indexer +** `20%` **CSA 整块）**，P 端解码持驻占比从 `80%` 降至 `64%`。 **S1-1 + S1-2 叠加后，单 P 可支撑的下游解码上下文容量从** `3.80M` **暴涨** `+47%` **至** `5.59M tokens`（同步将代理 `--dp-kv-token-soft-cap` 上调至 `880_000`、`--decode-token-soft-cap` 上调至 `2_350_000`）。 |
| **S1-3** | **问题一** （NIXL 突发争用与无效热扫描） | D 端改为： • `UNIFIED_KV_WARM_FRAME_CHUNK=256` • `UNIFIED_KV_WARM_READ_CHUNK=2048` • `UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=2` • `UNIFIED_KV_EVICTION_POLICY=lru` • `UNIFIED_KV_WRITEBACK_LAZY_PREPARE=0` • `UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=0` | 1. 将单次 NIXL READ 句柄粒度缩小 `4×`、并发句柄限制为 `2`，消除 `40 ms` 级大块 `make_prepped_xfer` 持锁毛刺与 NVLink 突发拥塞； 2. 彻底关闭多生产者下无收益的热页评分与写回描述符分配；并在 `worker_placement.py` 入口对 `is_multi_producer` 直接 `return` 短路。                                                                                                                                                              |

---

### Tier 2：高杠杆定向代码优化（彻底根除 4 倍读放大与步间截距）

#### S2-1：D 端跨 TP 条带化热页拉取 + 本地 NVSwitch `all_gather`（消除 `75%` NIXL 跨卡流量）

- **锚点**：`/dockerdata/wt-ukv-glm51-dp4/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`（`_read_blocks` / `_NixlWarmPullThread`）
- **设计方案**：
  1. 当满足 `producer_tp_size == 1 < consumer_tp_size == 4` 且当前区域为复制型 MLA（`all(self._region_is_mla)`）时，对交接请求的描述符列表 `(local_desc_ids, remote_desc_ids)`（及 `frame_ids`）按消费端 `tp_rank` 做确定性 4 等分切片——即 `tp_rank` 仅通过 NIXL 从单卡 `DP_r` 拉取第 `s_idx` 段分片到自身的 `local_desc_ids[s_idx]`；
  2. 当 4 个 TP Worker 各自的 `1/4` NIXL 分片均到达 `DONE` 后，在模型线程将请求置入 `finished_recving` 的步边界处，利用消费端同机 4 卡 `get_tp_group().device_group`（走 H20 NVSwitch 全互联 `450 GB/s`）对新拉取块执行一次批量 `all_gather` 广播补齐其余 `3/4` 页，再发送 `WARM_DONE`。
- **预期效果**：
  - 单张 `DP_r` 卡承受的 NIXL 静态热页读取字节数从 `~1.55 GB/请求` 骤降至 `~388 MB/请求`**（直降** `-75%`**）**；
  - 每个 D Worker 的 `_NixlWarmPullThread` 描述符数量从 `~7,500` 降至 `~1,875`，`post_time` 从 `~40 ms` 压至 `< 8–10 ms`，彻底解除在线交接对解码 TMA `peer_fetch` 的带宽干扰。

#### S2-2（放弃该优化，我们放弃使用MTP）：切回双端对称 `MTP k=2`（`--enable-mtp --pp-partition 42,36`）摊薄在线步间截距

- **物理依据**：在完成 Tier 1（P 池等效扩容 `+47%`）+ 本次已落地的两级精确账本 + 带老化 SJF 后，此前制约 `MTP k=2` 的 P 端负载偏斜（`46% → 18%`）与队头阻塞已全部扫清。
- 开启 `MTP k=2`（实测平均接受长 `2.50`）后，每步解码一次生成 `2.5` 个 token，将在线新老请求进出批次导致的元数据重建与 78 层 `detect/publish/wait` 固定截距直接摊薄 `2.5×`（此前未加两级 LB、未开 `C4A_PERMUTE=1` 时，`MTP k=2` `P192` 已跑出稳态 `1,779.9 tok/s`**、峰值** `2,135.4 tok/s`**、ITL** `38.37 ms`；叠加 Tier 1 + 两级 LB 后预计稳态直达 `2,100–2,300+ tok/s`）。

#### S2-3（可选增强）：步中 `1 ms` OOB `input_queue` 吸收与 `CMD_STORE_LOADS` 派发

- 若在 `P128` 轻排队下仍需进一步压降 `8%–14%` 的步边界 `Deferred` 空步，可移植 `/dockerdata/wt-ukv-hg`（`935a700d9d`）的 `_wait_model_future_with_oob_imports` 机制至 `EngineCore` 等待 GPU `future.result()` 循环，消除稀疏请求到达时的最后半步盲区。

---

### Tier 3：中远期架构扩展（面向 `P256 / P320` 超高并发）

1. **多生产者按槽位分桶动态写回（Multi-Producer Partitioned Writeback）**：
   - 扩展 `worker_placement.py:_scan_writeback_step_cohorts()` 与 C++ `prepare_writeback_step`，按 `resolve_request_producer_slots()` 将同一解码批内的写回页分桶投递至对应 `multi_sessions[slot]` 的独立写回描述符槽位与 `swapped_block_ring`，在不增加常驻率 `r` 的前提下恢复超长生成阶段的热页自适应能力。
2. **P 侧极冷页主机内存分级卸载（Producer Cold-Page Host Tiering）**：
   - 将 P 端已导出至 MooncakeStore 或低频访问的冷块异步降级至主机 DDR5 锁页内存，使单 P 承载并发彻底脱离 GPU HBM 物理上限。

---

## 6. 建议验证路线与验收门禁（Gates & Execution Plan）

1. **Gate 1（16 卡** `1P1D` **微探针，约 10 分钟）**：
   - 在单对 16 卡节点（如 `h4`）启动 **Tier 1 全套开关**（`41,37` + `WORKSPACE_MULT=2` + `C4A_PERMUTE=1` + `C4A_PERMUTE_KEYS=evict` + D 端 `CHUNK=2048, MAX_INFLIGHT=2, EVICTION_POLICY=lru` + `worker_placement.py` 多生产者写回预扫描短路）；
   - **验收判据**：
     - P 侧单 DP 可用块数由 `59,351` 升至 `>= 68,000` **块**（单 P 去重容量 `>= 3.48M tokens`），D 侧容量由 `905K` 升至 `>= 1.02M tokens`；
     - 日志确认 `C4A_PERMUTATION_STATS.released_blocks > 0`（单条 `64K` 请求在 `WARM_DONE` 后释放 `~36%` 总物理块，`0` 摘要失配），跨 DP Store 命中针检索 `4/4` 100% 准确；
     - 并发连续交接干扰下的单 D `bs=24` 在线 ITL 较 `64.08 ms` 显著回落。
2. **Gate 2（实现 Tier 2 S2-1 跨 TP 条带化 NIXL 拉取 + 单测 &** `1P1D` **对拍，约 20 分钟）**：
   - 验证 `tp_rank` `1/4` 条带拉取 + 本地 `all_gather` 字节级精确等价（`10K` 针检索 `4/4 PASS`），确认 D 端 `KV Transfer metrics` 单 Worker 传输字节数与描述符数精确下降 `75%`，`post_time` 降至 `< 10 ms`。
3. **Step 3（128 卡双集群并行 64 卡** `4P4D` **正式验收，约 45 分钟）**：
   - Cluster 2 跑 **No-MTP** `P192`**（Tier 1 + S2-1）** 正面复测：目标 P 端平均水位从 `83.7%` 压回 `< 60%`，4D 稳态并发解锁至 `110–120` **条**，在线 ITL 从 `64.08 ms` 压向 `50–54 ms`，No-MTP 稳态输出反超 HiSparse No-MTP（`> 1,750–1,900+ tok/s`）；
   - Cluster 1 同步跑 **双端** `MTP k=2` ****`P192`**（**`42,36` **+ 两级 LB + SJF + Tier 1 + S2-1）**：冲刺 64 卡稳态输出 `2,150–2,400+ tok/s`（全面超越 HiSparse MTP `1,986.5 tok/s`）。
