# PLAN：统一 D 侧 `0.90` 显存水位下释放 UKV 容量优势并反超 Baseline（2026-11-12）

## 0. 目标与实验纪律

### 0.1 核心目标

在 **DeepSeek-V4-Pro + Humming W4A8 MoE + TP 切分 + MTP ($k=2$)** 统一后端、64 卡预算，且 **Baseline 与 UKV 的 Decode 显存水位统一对齐为 `gpu_memory_utilization = 0.90`** 的公平前提下：

1. **CUDA Graph 策略保持不动**：完整保留 UKV D 现有的外层 `FULL_AND_PIECEWISE`（主模型 `FULL` + MTP 草稿层 `PIECEWISE`）及内层逐层算子图（`ukv-fused-split`、`compressor._eager_graph`、采样尾图）与 `UKV_DECODE_GPU_MEM_UTIL=0.90`，不做侵入式图池改造；将 Baseline D 从默认 `0.93` 下调对齐至 **`MAIN_D_GPU_MEM_UTIL=0.90`**。
2. **Prefill 侧**：接受 `atrex` 常驻拷贝核预留 4 个 SM（78 → 74 SM）带来的 **~5% 固有算力折损**，消除超出该预算的软件空隙与 Mooncake Store 微键碎片化损耗。
3. **Decode 侧**：在同为 `0.90` 水位下，依托 UKV 现有的 **$1.81\times$ 单 D 有效容量优势**（`~7.60M` vs Baseline `4.19M tokens/D`，按需下探 `resident_page_ratio=0.30` 可达 **$2.38\times$**），通过 Token 感知路由与交接背压门控消除单对满载引发的守恒池跨阶段死锁与 `ukv_preempted` 截断。
4. **端到端总吞吐**：在 P320 / P384 高并发闭环负载（以及可选 `5P3D` 非对称拓扑）下**显著反超 `0.90` 水位的 Baseline**（超过 ±2% 单次波动，满足 **`> +3%`** 判定阈值；目标超越 Baseline 饱和峰值 **+6%～+15%**）。

### 0.2 实验纪律

- 16 台 H20-3e 测试机（Group 1 与 Group 2 各 8 台 64 卡）硬件、驱动、镜像、权重与数据集完全一致，**不安排任何测量或校准机器间差异的档位，不交换机器重跑**。
- 不同配置直接在 Group 1（Baseline）与 Group 2（UKV）上并行运行、横向对比。
- 单次运行随机波动参考为 **±2%**，判定阈值统一采用 **3%**：`|差| > 3%` 下结论，以内记为“在波动内”。
- 每次迭代只引入一组边界清晰、可独立归因的改动；若出现非零服务端错误或 Xid，先修稳定性再推进性能对比。

---

## 1. 现状拆账与 `0.90` 水位对齐后的容量基准

### 1.1 前一轮实测回顾（注意：前一轮 Baseline D 误跑在默认 `0.93`，UKV D 为 `0.90`）

参照基线：`humtp_4p4d_X`（Group 1，Baseline D `util=0.93`）对比 `ukvhg10_oobnp_4p4d`（Group 2，UKV D `util=0.90` + OOB 控制面，关 `POLL_NOTIFS_WHILE_BUSY`）。

| 指标 | Baseline P256 (`0.93`) | UKV P256 (`0.90`) | P256 差异 | Baseline P320 (`0.93`) | UKV P320 (`0.90`) | P320 差异 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全窗口输出吞吐 (tok/s) | 2,909.4 | 2,777.6 | −4.5% | **2,942.0** | 2,634.9 | −10.4% |
| `[300, 1800)s` 稳态输出吞吐 (tok/s) | 3,983.9 | 3,785.9 | −5.0% | 4,106.6 | 3,525.1 | −14.2% |
| `[900, 1800)s` 后半稳态输出吞吐 (tok/s) | 4,023.8 | 3,830.8 | −4.8% | **4,228.0** | 3,605.6 | −14.7% |
| `[300, 1800)s` 预填充输入吞吐 (tok/s) | 387,551 | 358,879 | −7.4% | 404,694 | 333,145 | −17.7% |
| 全窗口有效 Prefill 并发 (reqs) | 55.0 | 93.0 | +69.1% | 81.6 | 174.3 | +113.7% |
| 全窗口有效 Decode 并发 (reqs) | 131.8 | 103.3 | −21.6% | 179.5 | 103.0 | **−42.6%** |
| `[300, 1800)s` 4D 运行请求和 `D_run` | 191.2 | 150.5 | −21.3% | 255.2 | 144.0 | −43.6% |
| `[300, 1800)s` D KV 平均占用率 | 70.5% | 46.9% | −23.6 pp | **94.9%** (max 100%) | 47.1% (`g2`: 98.4%) | 单对偏斜锁死 |
| `[300, 1800)s` 平均 ITL (ms) | 49.3 | **41.4** | **−16.0%** | 63.1 | **47.7** | **−24.4%** |
| MTP 平均接受长度 (tok/step) | 2.200 | **2.314** | **+5.2%** | 2.205 | **2.310** | **+4.8%** |

### 1.2 对齐 `MAIN_D_GPU_MEM_UTIL=0.90` 后的真实 Decode 容量账本

前一轮中，`common12n.env` 虽写了 `UKV_DECODE_GPU_MEM_UTIL=0.90`，但 `scripts12n/start_main.sh:222` 读取的是 `MAIN_D_GPU_MEM_UTIL:-0.93`，导致 Baseline D 多拿了 `4.21 GiB/卡` 显存预算。将 Baseline D 对齐回 `0.90` 后，双方在瓶颈段 PP1 上的容量对比如表所示：

| 维度（单 D 实例，PP1 瓶颈段） | Baseline D (`0.93` 旧) | **Baseline D (`0.90` 对齐后)** | **UKV D (`0.90` 现状，不动 CG)** | UKV D (`0.90` + `ratio=0.30` 备选) |
| --- | ---: | ---: | ---: | ---: |
| `--gpu-memory-utilization` | 0.93 | **0.90** | **0.90** | **0.90** |
| PP1 可用 KV 池物理显存 | 24.53 GiB | **~20.32 GiB** (−17.1%) | **15.49 GiB** (外挂 5.88 GiB CG) | **15.49 GiB** |
| 单位 KV 显存有效密度 | 206K tok/GiB | **206K tok/GiB** | **491K tok/GiB** ($2.38\times$) | **~645K tok/GiB** ($3.13\times$) |
| **单 D 有效承载总 Token 数** | 5.06M | **~4.19M** | **~7.60M (+81%)** | **~10.0M (+139%)** |
| **单 D 可承载 81K 请求数** | ~65 条 | **~52 条** | **~93 条 ($1.81\times$)** | **~123 条 ($2.38\times$)** |
| **4D 集群最大运行解码并发** | ~260 条 | **~208 条** | **~372 条** | **~492 条** |

**关键推论**：
- **不动任何 CUDA Graph 代码**，在 `0.90` 对齐水位下，UKV 4D 的总承载容量（`30.4M tokens` / ~372 条请求）已经比 Baseline 4D（`16.8M tokens` / ~208 条请求）**高出 +81%**！
- Baseline 4D 在 `0.90` 水位下，**在 P256 就会达到 ~85% 平均 KV 占用（峰值触顶 100%），在 P320 则会在 ~208 运行并发处彻底撞上显存墙**，大量请求被迫抢占等待。
- 注意 UKV D 的 `start_3m.sh` 当前保持 `--max-num-batched-tokens 8192` 恰为预算外的 `5.88 GiB` CUDA Graph 留出了安全缓冲垫（实测物理总显存 `131.75 GiB / 140.40 GiB`），因此 **不缩小 D 的 `max_num_batched_tokens`**，确保零 OOM 风险；仅需将调度器序列数上限 `UKV_D_MAX_NUM_SEQS` 从 `128` 对齐到 Baseline 的 `256`（并锁死 `UNIFIED_KV_STAGING_MAX_DECODE_ROWS=128` 防止 staging 缓冲区翻倍）。

### 1.3 阻碍 UKV 兑现这 `+81%` 容量优势的三处剩余症结

1. **症结 ①（P320 崩盘根因）：Token 盲路由 + 无交接背压门控触发单对守恒池跨阶段死锁**
   - `ukv_pair_proxy_rs.py` 的 `--least-loaded` 仅按请求条数（`2.0 * P_inflight + D_inflight`）路由，不看上下文 token 长度，也不看 D 侧 `Deferred` 堆积。
   - 在 P320 `[1500, 1800)s` 中，`pair_g1/g3/g4` 的 D KV 仅 `35.9% / 58.5% / 44.0%`，唯独 `pair_g2` 聚集长会话冲到 `52 Running + 55 Deferred`（超过单 D ~93 条上限，`D KV = 100.0%`），触发 **51 次 `ukv_preempted` 截断**；在 `UNIFIED_KV_CONSERVE_POOL=1` 下，这 90+ 条请求将 `pair_g2` P 的物理块锁死到 **`99.9%`（`P Running = 0`）**，单对吞吐暴跌 ~60%。
2. **症结 ②（闭环饥饿根因）：Prefill 超出 5% 预算的附加损耗把闭环会话困在 P 队列**
   - UKV 单请求解码比 Baseline 快 16%～24%（稳态 ITL `41.4 ms` vs `49.3–63.1 ms`，MTP 接受长度 `2.31` vs `2.20`），而 P 驻留更慢（稳态 TTFT `23–50s` vs `10–15s`）。按闭环 Little 定律 $L_D / N = W_D / (W_P + W_D)$，会话从 D 被抽干（P320 `D_run = 144`，372 容量一半空置）并积压在 P（`178` 条）。
   - 除 4 SM 预留（~4.8%）外，拖慢 UKV P 的附加项是：
     - **Mooncake Store 65.6 倍微键碎片化**：`mooncake/store/worker.py:1626` `_layer_slices` 将每个 `155 KB` 通用块拆成 19 个段，单对每秒读取 **`154,536 keys/s`（`12.1 KB/key`，`306` 次 `load_get`/s）**，而 Baseline 单 P 仅 **`2,357 keys/s`（`755 KB/key`，`5.2` 次 `load_get`/s）**，导致 P 的 `Deferred` 加载等待队列深度是 Baseline 的 2～4 倍；
     - **P 主机侧步间空隙开关未开**：`hg10` 已内建 `UNIFIED_KV_ASYNC_STEP_REPORT=1` 与 `VLLM_ENGINE_SCHEDULE_AHEAD=1`，当前尚未在 4P4D 中启用；
     - **D 首步 `draft_probs` 连坐小缺陷**：`gpu_model_runner.py:6918` `_get_spec_decode_draft_probs` 在某步含新准入请求（首步草稿由 P 产出、无本地缓存概率）时，每步 4 个 PP1 rank 刷屏警告并 `return None` 连坐丢弃同批其余 40+ 条请求的 `draft_probs`。
3. **症结 ③（并发工作点与拓扑配比）**：
   - 在 `0.90` 水位下，P320 / P384 正是 Baseline 4D 撞死 `~208` 并发墙而 UKV 4D 游刃有余的黄金交叉区；此外利用 UKV 单 D $1.81\times$ 容量，64 卡还可排布为 `5P3D` 非对称拓扑直接放大全局 Prefill 供给。

---

## 2. 分阶段优化模块与免压测微探针门禁设计

> **推进策略（省机时直推路线）**：Phase 1、Phase 2 与 Phase 3A/3B 在状态空间上完全正交，且每一项均具备独立的运行时开关与**秒级免压测确定性核验手段**。因此不再分拆过渡树（原 `hg11 → hg12`）去跑 3.5 小时的中间消融压测，而是**一次性合入单棵冻结树（`hg11`），通过一套 < 5 分钟的免压测微探针门禁 100% 验穿全部四项机制后，直接上 128 卡执行单轮全栈并行终极对决**（若个别指标需归因，随时通过环境变量零重编回拨对应开关）。

### Phase 1：对齐 Baseline `0.90` 水位 + 解除 UKV D 序列数软上限（零 CUDA Graph 改动）

#### 2.1.1 具体动作

1. **Baseline 侧（Group 1）对齐 `MAIN_D_GPU_MEM_UTIL=0.90`**：
   - 在 Group 1 运行 `E8m` 4P4D Baseline 时，通过 `UKV_OVERRIDE_ENV` 显式传入 **`MAIN_D_GPU_MEM_UTIL=0.90`**（此时 Baseline P 与 D 均为 `0.90`），测量 **P256 / P320 / P384** 三个并发档位，建立公平基线曲线。
2. **UKV 侧（Group 2）保持 CUDA Graph 与 `0.90` 不动，仅放开 `max_num_seqs` 软上限**：
   - 在 `scripts3m_S/start_3m.sh` 中为 D 支持独立 `--max-num-seqs ${UKV_D_MAX_NUM_SEQS:-256}`（与 Baseline D 的 `256` 对齐，P 仍保持 `128`）；
   - 在模式环境中同步导出 **`UNIFIED_KV_STAGING_MAX_DECODE_ROWS=128`**（PP2 decode cadence 下单步单相位上限为 128 行 = 双相位 256 并发），确保 `staging_registry.py:185` 命中显式配置分支、维持现有的 `128` 行（`1.83 GiB`）而不翻倍，物理显存占用与现网分毫不差。

---

### Phase 2：Token 感知路由 + 守恒池背压门控 + MTP 首步草稿概率修复（消除 P320 单对锁死）

#### 2.2.1 具体改动

1. **`scripts3m_S/ukv_pair_proxy_rs.py` 升级为 Token 权重与背压感知路由（`--token-aware-least-loaded`）**：
   - **上下文长度追踪**：请求进入代理时按消息字符数（`chars // 3.2`）预估初始 token 数；在 `_prefill_ex` 返回精确 `len(prompt_token_ids)` 后原子替换为精确值。
   - **三维负载与守恒池背压代价**：为每对 $i \in \{0..3\}$ 实时维护：
     - `prefill_inflight_tokens[i]`（P 在途/排队输入 token 总和）
     - `decode_inflight_tokens[i]`（D 在途活跃上下文 token 总和）
     - `handoff_inflight_reqs[i]`（P 已完成、D 尚未吐出首 chunk 的 `Deferred` 交接中请求数）
   - 路由评分函数：
     $$\text{cost}(i) = w_p \cdot \text{prefill\_inflight\_tokens}[i] + \text{decode\_inflight\_tokens}[i] + P_{\text{gate}}(i)$$
     当 `decode_inflight_tokens[i] > 6.0M`（单 D `7.6M` 容量的 ~80% 安全线）或 `handoff_inflight_reqs[i] >= 12` 时施加陡峭软惩罚 $P_{\text{gate}}(i)$，将新请求导向其余空闲对，从源头杜绝单对 D 满载反锁同对 P 物理池。
2. **修复 `/dockerdata/wt-ukv-hg/vllm/v1/worker/gpu_model_runner.py:6902` 首步 `draft_probs` 连坐回退**：
   - 在 `_get_spec_decode_draft_probs` 中：若某条刚交接的新请求不在 `self._draft_prob_req_ids` 中，对齐 `rejection_sampler.py:816`（`NO_DRAFT_PROBS` 下等价草稿位置 `draft_prob = 1.0`），仅对该缺失请求构造其 `draft_token_ids` 对应的单行 one-hot 概率张量拼入 `draft_probs_rows`，消除 `WARNING` 刷屏并 100% 保住同批存量请求的真实 `_draft_probs`。

---

### Phase 3：压降 Prefill 额外损耗至 5% 预算内（释放闭环会话供给向 D 流动）

目标：消掉除 4 SM 预留外的软件与存储损耗，使 UKV 4P 供给逼近 Baseline 4P 的 95%，缩短 TTFT 并将闭环并发充分推入 UKV 4D。

#### 2.3.1 具体改动

1. **Step 3A — 启用 P 侧异步步上报与提前调度（纯环境变量开关，零改码）**：
   - 仅对 P 开启已内建的 `UNIFIED_KV_ASYNC_STEP_REPORT=1` 与 `VLLM_ENGINE_SCHEDULE_AHEAD=1`（D 显式置 `0`），隐藏 P 前向间的主机侧步间空隙（从数十毫秒压至 `~1 ms`）。
2. **Step 3B — Mooncake Store 打包块复合对象聚合（与 `draft_probs` 修复同批冻入树 `hg11`）**：
   - 在 `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/` 中新增 `UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1`：在 `not use_producer_c4a_permutation(config)` 前提下，将同一 PP 阶段内共享完整前缀掩码的 `FullAttentionSpec` 与 C4A 层组的 `layer_slices` 合并入单个复合 `ChunkedTokenDatabase` 组，直接复用 `mooncake/store/data.py:270` `prepare_value` 原生的多段 `(addr_list, size_list)` scatter-gather 能力进行 `batch_put` / `batch_get`；同时将使用 `SparsePageMask` 的 SWA 有界窗口组保持独立以避免掩码语义冲突。由此把每块微键数压缩约 **$15\times$**（单键载荷从 `~12 KB` 提升至 `~150 KB`），大幅压低 `P_deferred` 队列深度与 TTFT。
3. **Step 3C（按需备选开关）— 下调 `UNIFIED_KV_RESIDENT_PAGE_RATIO` 进一步放大 D 容量**：
   - 若在 P384 / P448 下希望进一步拉大 D 侧代差，可在不增加 1 字节物理显存的前提下将 `UNIFIED_KV_RESIDENT_PAGE_RATIO` 从 `0.40` 下调至 `0.30`（单 D 容量从 `7.60M` 扩至 **`~10.0M tokens/D`，达 `0.90` Baseline D 的 $2.38\times$**）。

---

### 2.4 免压测确定性微探针门禁（< 5 分钟全检，替代中间消融压测）

在启动正式 128 卡压测前，依次通过以下 5 项免压测探针完成 100% 确定性机制验收：

1. **探针 ①（Phase 1 静态显存账本断言，0 请求）**：
   - Baseline PP1 `d0_r1.log` 核对 `'gpu_memory_utilization': 0.9`、`Available KV cache memory ≈ 20.32 GiB`、`GPU KV cache size ≈ 4.19M tokens`；
   - UKV `decode.log` 核对 `max_num_seqs=256`、`Available KV cache memory = 15.49 GiB`、图显存 `5.88 GiB`、15 层 `Unified KV fused capture` 与原跑完全一致（可选并发打入 150 条 32-token 短请求瞬查 `/metrics` 中 `num_requests_running > 128`）。
2. **探针 ②（Phase 2 路由与背压状态机离线测试，0 GPU 本地 4-Pair Mock，< 5s）**：
   - 本地挂载 4 组 `asyncio` 合成 P/D 桩，确定性验证：(a) 1 条 90K 长请求 vs 2 条短请求的 Token 偏斜避让与 `prompt_token_ids` 精确账本替换；(b) Mock D0 积压 `handoff_inflight_reqs == 12` 时第 13 条请求被 $P_{\text{gate}}$ 100% 导流至空闲对；(c) 正常结束、P 500、流中途断连、`ukv_preempted` 重提四条路径全部走完后，`/healthcheck` 中所有在途 token 与请求计数**严格归零**。
3. **探针 ③（Phase 2 MTP 首步 `draft_probs` 混批隔离验证，< 5s）**：
   - Python 张量单测断言 `req_old + req_new` 混批下 `req_old` 概率行无损保留、`req_new` 为 `draft_token_id` 处 one-hot；在线单对发请求 A（`temperature=0.6, max_tokens=256`）解码 0.5s 后插入请求 B（`temperature=0.6, max_tokens=32`），确认 `decode.log` 零 `Missing cached draft probabilities` 告警且 `spec_decode_num_accepted_tokens_total` 正常递增。
4. **探针 ④（Phase 3A P 侧步间空隙收敛验证，1 条 32K 请求，< 3s）**：
   - 探针启动临时带 `VLLM_ENGINE_STEP_TRACE=1 VLLM_ENGINE_STEP_TRACE_WINDOW=20`（`engine_step_trace.py:76`），发 1～2 条 32K prompt 跑满 20 个 chunked-prefill 步，核验日志打印的 `wait → disp` 步间 `turnaround` 压至 **`~1 ms`** 且 `step_report.active() == True`（正式压测移除 `STEP_TRACE`）。
5. **探针 ⑤（Phase 3B Store 块级键聚合与跨实例贪婪逐位等价验证，2 条 16K 请求，< 5s）**：
   - 第 1 条请求带 `X-PD-Route: 0,0`（`temperature=0, max_tokens=32`）打到 Pair 0 导出至共享 Mooncake Store，核验 `MooncakeStoreConnectorStats` 中 `save_put_total_keys` 下降约 **`15x`**、`save_put_total_bytes` 不变（单键均长 `~12 KB → ~150 KB`）；
   - 第 2 条同前缀请求带 `X-PD-Route: 1,1`（`temperature=0, max_tokens=32`）打到冷 APC 的 Pair 1 强制跨实例 Store 加载，核验 `load_get_failed_keys == 0`、`load_get_total_keys` 同步降约 `15x`，且 **Pair 1 与 Pair 0 输出的 32 个贪婪 token 100% 逐位一致**。

---

### Phase 4：高并发交叉点（P320 / P384 / P448）与 `5P3D` 非对称拓扑决战

1. **战役 A — 同拓扑 4P4D 全栈单轮决战（P256 / P320 / P384，按需探顶 P448）**：
   - Baseline 4D（`0.90`）在 `~208` 运行解码并发处触及 `16.8M tokens` 显存墙，高频抢占压制吞吐上限并拉高 ITL；
   - UKV 4D（`0.90`，Phase 1+2+3A+3B 全开）拥有 `30.4M–40.0M tokens` 总容量（`370–490` 并发请求），配合畅通后的 4P 供给与均衡路由，在 P320 / P384（及 P448）区间全面反超 Baseline 总吞吐与尾延迟，同时达成全程 `ukv_preempted = 0`、四对 `D KV usage` 极差 `< 15 pp`。
2. **战役 B（备选杀手锏）— 固定 64 卡下的 `5P3D` 非对称拓扑**：
   - 若追求在 P256 / P320 常规并发下亦实现两位数幅度反超：前 6 台机器跑 **3 对标准 UKV Pair（3P + 3D）**，后 2 台机器跑 **2 个纯 Prefill 实例（PP2 × TP4，无 `atrex` SM 预留，写入同一共享 Mooncake Store 预热长会话）**。
   - 算力与容量账本：在 `0.90` 水位下，**3 个 UKV D 的总容量（`3 × 7.60M = 22.8M tokens`，或 `ratio=0.30` 下 `30.0M tokens`）依然比 4 个 Baseline D 的总容量（`4 × 4.19M = 16.8M tokens`）大 `+36%` 至 `+79%`**；同时全局 Prefill 净算力从 $4 \times 0.95 = 3.80\text{P}$ 跃升至 **$3 \times 0.95 + 2 \times 1.00 = 4.85\text{P}$（比 4P Baseline 高出 +21.2%）**。

---

## 3. 执行顺序与里程碑清单（精简后总耗时 ~3.5 h，省去中间消融压测）

| 顺序 | 阶段 | Group 1（64 卡）任务 | Group 2（64 卡）任务 | 预计耗时 | Go / No-Go 门槛 |
| :---: | --- | --- | --- | :---: | --- |
| **1** | **Phase 1+2+3A/3B 一体化实现与微探针门禁** | 配置 `MAIN_D_GPU_MEM_UTIL=0.90` 启动链，核验探针 ①（PP1 KV 池 `≈ 20.32 GiB / 4.19M tok`） | 一次合入 Token 路由 + `D_MAX_NUM_SEQS=256` + `draft_probs` 修复 + Store 块级键聚合（树 `hg11`）+ P 侧 `ASYNC_STEP_REPORT` / `SCHEDULE_AHEAD`，跑通探针 ①～⑤ | ~40 min | 5 项微探针 100% 通过：Mock 账本全归零、`turnaround ≈ 1 ms`、Store 键数降 `~15x` 且跨对贪婪 token 逐位一致 |
| **2** | **128 卡并行终极对决（单轮到位）** | **Baseline (`0.90`) 4P4D**：`P256 → P320 → P384`（按需加测 `P448`） | **UKV (`hg11` 全栈优化, `0.90`) 4P4D**：`P256 → P320 → P384`（按需加测 `P448` 或 `ratio=0.30`） | ~3.0 h | UKV `ukv_preempted = 0`，Store 键速率降 `>10x`，P320/P384 总吞吐反超 Baseline `> +5%`（超越 3% 波动阈值） |
| **3** | **Phase 4B（按需加赛）** | 复用里程碑 2 的 `0.90` 对照基准 | 64 卡 `5P3D`（3 UKV Pair + 2 Store-P）跑 `P256 / P320` | ~1.5 h | P256/P320 常规并发下亦稳定超越 4P4D Baseline `> +10%` |
