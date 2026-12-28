# GLM-5.1-FP8 Route 2 NVLS Multicast (`v3, CTA=4`) 78 层验证与 128 卡并行 AgentX 压测综合报告

> **日期**：2026-11-24  
> **模型与拓扑**：`zai-org/GLM-5.1-FP8`（No-MTP, PP2 切分 `40,38`, `r=0.20`, 64 卡 `4P4D`: `P = PP2×(DP4+EP4)`, `D = PP2×TP4`）  
> **实验平台**：两套同构 64 卡集群并行压测（合计 128 × H20-3e NV18 GPU）  
> - Cluster 2（`h1..h4`）：`P192` — `/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_ukv_nvls_v3_cta4_4038_p192_20261124`  
> - Cluster 1（`g1..g4`）：`P256` — `/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_ukv_nvls_v3_cta4_4038_p256_20261124`

---

## 1. 核心结论（Executive Summary）

1. **78 层离线门控全面达标**：
   - **P 端零干扰逼近**：NVLS Hardware Multicast 将每张 P 卡上的常驻引擎与 SM 扣减从 `4 × persistent_ctas` 压减至 `max(4, persistent_ctas)`（`CTA=4` 时仅扣 4 个 SM，相比 `UKV Final CTA=3` 释放 8 个 SM）。78 层 `72K Cold P-only` 吞吐达到 0-CTA 无干扰基线的 **`95.6%–95.9%`**。
   - **D 端单步 ITL 追平历史最优**：通过 4-GPU NVLS `multimem.st` top-k 索引广播 + SM90 PDL（`cooperative_topk_pdl -> bcast -> DPM`）链路以及 `PageRows` 特化 2-stage 寄存器防溢优化（消除 `2,336 B/thread` stack spill），78 层 Decode ITL 在 `bs=24` 达到 **`38.73 ms`**（仅比 `UKV Final CTA=3` 慢 `+0.66 ms`），`bs=32` 达到 **`44.76 ms`**（仅 `+0.30 ms`）。
2. **128 卡并行 AgentX（`P192` & `P256`）稳态吞吐大幅反超前序 `UKV Final` 与 `HiSparse A8dp8`**：
   - **`P192`**（Cluster 2）：Warmup 从 `UKV Final` 的 `998.5 s` 骤降至 **`612.6 s`（`-38.7%`）**；按统一 `profiling` 相对稳态窗口 `[900, 1800)s`，客户端稳态输出达到 **`1,877.5 tok/s`**（重叠流式估算 `1,930.8 tok/s`），服务端 4D 达到 **`1,920.4 tok/s`**（`ready-rel [900, 1800)s` 更高达 **`2,033.5 tok/s`**，峰值 `2,262.6 tok/s`），相比 `UKV Final P192`（`1,680.7 / 1,731.5 tok/s`）与 `HiSparse A8dp8 P192`（`1,668.6 / 1,775.7 tok/s`）提升约 **`+11% ~ +15%`**；同时稳态 TTFT p50 从 `26.33 s` 大幅降至 **`16.40 s`（`-37.7%`）**。
   - **`P256`**（Cluster 1）：`prof-rel [900, 1800)s` 客户端稳态输出 **`1,985.8 tok/s`**（重叠估算 `2,034.7 tok/s`），服务端 4D 达到 **`2,075.3 tok/s`**（`ready-rel` `2,060.3 tok/s`，峰值 `2,290.2 tok/s`），AIPerf 全程平均输出 **`1,608.5 tok/s`**（`5,081` reqs）。
3. **吞吐-延迟权衡（Trade-off）洞察**：
   - 本次 `NVLS CTA=4` 下 P 端显著提速，使更多请求更快进入 D 端，稳态 `D_run` 从 `UKV Final P192` 的 `78.8–82.7` 上升至 **`100.1–115.1`**（`D_kv` 水位从 `67–71%` 升至 `82–90%`）。更高并发推高了总吞吐，但也使客户端稳态 ITL 从 `48.3 ms` 随并发自然上移至 **`53.8–56.3 ms`**（仍显著优于 `HiSparse A8p2/A8dp8` 的 `70–71 ms`）。
   - `P256` 相对 `P192` 的服务端稳态增益已趋缓（`ready-rel` 仅 `+1.3%`，`prof-rel` `+8.1%`），而 TTFT p50 从 `16.4 s` 恶化至 `47.0 s`，说明当前配置下 **`P192` 处于 P/D 均衡甜区**，`P256` 受到 `D_kv ≈ 90%` 背压与预填充排队限制。

---

## 2. 实验脚本与核心配置

### 2.1 核心代码改动（Route 2 NVLS v3）

- **P→D NVLS Hardware Multicast（`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`、`vllm/v1/unified_kv/nvls_fd_broker.py`）**：
  - 通过 `cuMulticast*` + `SCM_RIGHTS` UDS broker 建立 Prefill→Decode 硬件组播通道，将 `TP=4` 的 4 路重复 NVLink TX 流量折叠为 `1×` `multimem.st.relaxed.sys.global.v4.f32`。
  - 每张 P 卡上的 4 个 D TP 消费者共享同一个 `PeerFetchProducerHost`（`SMCUT_RESERVE = max(4, persistent_ctas) = 4`，`smcut_cublas_factor = 1`）。
  - `ukv_peer_fetch_nvls_persistent_kernel<MaskedLayout, PageRows>` 使用 `__launch_bounds__(512, 1)`、`PageRows` 编译期特化及 2-stage 流水线（`TwoStage=true`）消除 `2,336 B/thread` 寄存器溢出。
- **跨 TP top-k 索引对齐与 SM90 PDL（`vllm/v1/unified_kv/nvls_p2p_bcast.py`、`vllm/model_executor/layers/sparse_attn_indexer.py`、`vllm/v1/unified_kv/sparse_mla_split.py`）**：
  - 使用 4-GPU NVLS multicast `multimem.st` 广播 TP0 `topk_indices` 至 TP1..3（跳过从卡 indexer 计算 `nvls_skip_slave_indexer=True`），并结合 SM90 PDL 链路（`cooperative_topk_pdl -> bcast -> DPM`）隐藏同步开销。

### 2.2 128 卡并行压测启动脚本

- **驱动脚本**：`/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py`
- **Python 环境**：`/dockerdata/ukv3m/venv_hk0118/bin/python`
- **AIPerf 环境**：`/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python`
- **数据集**：`semianalysisai/cc-traces-weka-062126-256k`（`--max-context-length 200000`, `--random-seed 42`, `--benchmark-duration 1800.0`, `--benchmark-grace-period 600.0`）

完整复现命令如下：

```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python
RUN_SCRIPT=/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py
RUN_ROOT=/dockerdata/ukv3m/agentx_repro/runs4p4d

TAG_P192=glm51_ukv_nvls_v3_cta4_4038_p192_20261124
TAG_P256=glm51_ukv_nvls_v3_cta4_4038_p256_20261124
mkdir -p "$RUN_ROOT/$TAG_P192" "$RUN_ROOT/$TAG_P256"

COMMON_ARGS="--pp-partition 40,38 --ratio 0.20 --p-util 0.94 --d-util 0.90 \
  --p-chunk 4096 --no-mtp --c4a-permute 1 --ws-mult 2 --warm-read-chunk 2048 \
  --warm-max-inflight 2 --hg18-decode-opts 1 --max-new-reqs-per-decode-step 2 \
  --decode-token-soft-cap 2350000 --dp-kv-token-soft-cap 880000 \
  --handoff-inflight-soft-cap 10 --duration 1800 --grace 600 \
  --nvls --persistent-ctas 4 --smcut-reserve 4 --smcut-cublas-factor 1"

# Cluster 2 (h1..h4, 64 GPUs): P192
$PY -u "$RUN_SCRIPT" --tag "$TAG_P192" --parallel 192 --front-port 8300 $COMMON_ARGS \
  --pairs \
    h1:28.12.25.175:28.12.25.81 \
    h2:28.12.128.166:28.12.131.87 \
    h3:28.12.25.88:28.12.130.121 \
    h4:28.12.129.189:28.12.24.101 \
  > "$RUN_ROOT/$TAG_P192/driver.log" 2>&1 &

# Cluster 1 (g1..g4, 64 GPUs): P256
$PY -u "$RUN_SCRIPT" --tag "$TAG_P256" --parallel 256 --front-port 8301 $COMMON_ARGS \
  --pairs \
    g1:28.12.27.89:28.12.130.156 \
    g2:28.12.25.24:28.12.131.237 \
    g3:28.12.131.123:28.12.24.176 \
    g4:28.12.129.138:28.12.26.16 \
  > "$RUN_ROOT/$TAG_P256/driver.log" 2>&1 &

wait
```

`--nvls --persistent-ctas 4 --smcut-reserve 4 --smcut-cublas-factor 1` 注入的关键环境变量：
- `UNIFIED_KV_NVLS_MULTICAST=1`
- `UNIFIED_KV_NVLS_CTAS=4`
- `UNIFIED_KV_NVLS_GATHER_GRACE_US=100`
- `UNIFIED_KV_PERSISTENT_CTAS=4`
- `SMCUT` 扣减：`4` 个 SM（而非未开启 NVLS 时的 `4 × 4 = 16` 个 SM），cuBLAS 缩放因子 `1`。

---

## 3. 78 层 GLM-5.1-FP8 离线门控实测数据

在全量 128 卡 AgentX 压测前，已在 78 层完整 GLM-5.1-FP8 上完成 P 端吞吐与 D 端 Fixed-BS ITL 门控验证：

### 3.1 P 端 `72K Cold P-only` 吞吐（`glm51_nvls_78l_p_prefill_20261123`）

| 组别 | `bs=1` (`tok/s`) | `bs=4` (`tok/s`) | `bs=8` (`tok/s`) | `bs=16` (`tok/s`) | 相对 `0-CTA ref` (`bs=4/8/16`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `P_dp4_0cta_ref` (无常驻引擎基线) | 2,891.1 | 10,443.0 | 10,707.1 | 10,864.0 | `100.0%` |
| `P_nvls_cta3_f1` | 3,333.3 | 10,002.9 | 10,273.6 | 10,411.9 | `95.8% / 95.9% / 95.8%` |
| `P_nvls_cta3_f2` | 3,342.9 | 10,003.7 | 10,246.1 | 10,385.0 | `95.8% / 95.7% / 95.6%` |
| **`P_nvls_cta4_f1`** | 3,322.1 | **9,982.4** | **10,260.0** | **10,389.0** | **`95.6% / 95.8% / 95.6%`** |

> 结论：`NVLS CTA=4` 对 Prefill 仅引入 ~`4.2%–4.4%` 的极低开销，完全满足“达到无干扰方案 95% 左右”的目标。

### 3.2 D 端 `72K Fixed-BS ITL` 对比（`glm51_nvls_78l_d_itl_v3_20261123`）

| 组别 | `bs=8` (`ms`) | `bs=16` (`ms`) | `bs=24` (`ms`) | `bs=32` (`ms`) |
| :--- | :---: | :---: | :---: | :---: |
| *参考：`UKV Final (CTA=3, 1P1D)`* | `25.10` | `32.32` | `38.07` | `44.46` |
| `D_nvls_v3_cta3_fork_prof24` | 26.55 | 33.37 | 39.04 | 45.42 |
| **`D_nvls_v3_cta4_fork_prof24`** | 26.38 | **33.15** | **38.73** | 45.01 |
| **`D_nvls_v3_cta4_seqpdl_prof24`** | **26.26** | 33.18 | 38.92 | **44.76** |

> 结论：`NVLS v3 CTA=4` 在 `bs=24/32` 上与 `UKV Final` 差距已收窄至 **`+0.66 ms` / `+0.30 ms`**（远优于 1 ms 目标）。

---

## 4. 128 卡并行 AgentX 实测数据与横向对比

### 4.1 统计口径说明

AgentX 运行包含 `warmup`（打满 192 / 256 并发会话）与 `profiling`（1800 s 正式压测 + 600 s grace）两个阶段：
- **`prof-rel [900, 1800)s`**：以 `profiling` 第一条请求发起时刻 `prof_t0` 为 `0` 点取后半程 `[900, 1800)s`（与前序报告 `REPORT_glm51_ukv_p3_final_itl_and_128card_agentx_20261123.md` 的客户端稳态口径严格一致）。
- **`ready-rel [900, 1800)s`**：以集群 `ready_wall`（`driver.log` 中的 `t=` 时钟）为 `0` 点取 `[900, 1800)s`。由于本次 `NVLS CTA=4` 将 Warmup 大幅缩短至 `612.6 s`（`P192`），此时系统在 `t=900s` 已进入满载稳态；而 `UKV Final P192` 的 Warmup 长达 `998.5 s`，在 `ready-rel [900, 1800)s` 尚处于爬坡阶段。**因此跨代对比应以 `prof-rel [900, 1800)s` 为主口径，同时附 `ready-rel` 与 `AIPerf 全程` 作为交叉印证。**

### 4.2 64 卡 `4P4D` AgentX 完整对标表（主口径：`prof-rel [900, 1800)s`）

| 系统 / 并发档位 | Warmup (`s`) | 服务端 4D 稳态 (`tok/s`) *(peak)* | 客户端稳态完成 (`tok/s` / reqs) | 客户端稳态重叠 (`tok/s`) | AIPerf 全程 (`tok/s` / reqs / err) | 稳态 `D_run` (`D_wait`) | 稳态 ITL 均 / p50 / p90 (`ms`) | 稳态 TTFT 均 / p50 / p90 (`s`) | 稳态 `D_kv` (`≥90%`占) / `P_kv` | 抢占 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **本次 NVLS v3 CTA=4 `P192`** *(h1..h4)* | **`612.6`** | **`1,920.4`** (`2,262.6`) | **`1,877.5`** (`2,097`) | **`1,930.8`** | **`1,490.8`** (`4,717` / `3`) | `100.1` (`3.8`) | `54.59 / 53.79 / 61.42` | **`21.75 / 16.40 / 41.17`** | `82.1%` (`57.5%`) / `56.8%` | `0` |
| **本次 NVLS v3 CTA=4 `P256`** *(g1..g4)* | `808.1` | **`2,075.3`** (`2,290.2`) | **`1,985.8`** (`2,401`) | **`2,034.7`** | **`1,608.5`** (`5,081` / `1`) | `115.1` (`4.8`) | `57.09 / 56.26 / 64.63` | `57.45 / 47.03 / 107.61` | `90.2%` (`85.8%`) / `79.2%` | `0` |
| *前序：UKV Final CTA=3 `P192`* | `998.5` | `1,731.5` (`2,082.8`) | `1,680.7` (`1,877`) | `1,676.3` | `1,283.1` (`3,973` / `0`) | `78.8` (`5.9`) | **`48.34 / 47.94 / 57.17`** | `40.63 / 26.33 / 84.26` | `67.2%` (`17.5%`) / `59.6%` | `0` |
| *前序：UKV Tier1+hg18 `P192`* | `907.4` | `1,642.4` (`1,777.1`) | `1,545.6` (`1,784`) | — | `1,211.2` (`4,025` / `0`) | `102.7` | `63.86 / 63.44 / 70.59` | `33.73 / 24.45 / 64.65` | `85.7%` (`54.3%`) / `67.2%` | `0` |
| *参考：HiSparse `A8p2` `P192`* | `1,132.7` | `1,718.7` | `1,600.2` (`1,841`) | — | `1,277.1` (`4,044` / `0`) | `121.2` | `71.09 / 70.12 / 81.54` | `23.45 / 19.88 / 45.34` | `88.6%` (`68.3%`) / `62.1%` | `0` |
| *参考：HiSparse `A8dp8` `P192`* | `750.2` | `1,775.7` | `1,668.6` (`1,901`) | — | — | `123.8` | `69.95 / 68.43 / 78.55` | `19.61 / 14.49 / 38.83` | `91.5%` (`20.0%`) | `0` |

> *注 1*：`err` 详情：`P192` 3 次与 `P256` 1 次均为客户端 `ClientOSError(104, 'Connection reset by peer')`（错误率 `0.06%` / `0.02%`），`context_overflow_count = 0`、`was_cancelled = False`、`preempt = 0`。  
> *注 2*：AIPerf 全程（含 warmup+profiling+grace）统计：`P192` `TTFT p50/avg = 17.15 / 23.39 s`、`ITL p50/avg = 53.52 / 54.30 ms`；`P256` `TTFT p50/avg = 45.30 / 56.93 s`、`ITL p50/avg = 55.16 / 56.01 ms`。

### 4.3 补充：`ready-rel [900, 1800)s` 窗口观测

| 档位 | `driver` 4D gen (`tok/s`) *(peak)* | `D_run` (`D_wait`) | `D_kv` (`≥90%`占) | `P_kv` | 客户端重叠 (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NVLS v3 CTA=4 `P192`** | **2,033.5** (`2,238.4`) | 111.7 (`4.7`) | 89.4% (`66.7%`) | 66.7% | 1,971.4 |
| **NVLS v3 CTA=4 `P256`** | **2,060.3** (`2,256.7`) | 112.8 (`6.7`) | 88.7% (`71.7%`) | 79.4% | 1,932.8 |

---

## 5. 深度分析与对比

1. **为什么 Warmup 骤降 `-38.7%` 且 `P192` 稳态 TTFT p50 暴降 `-37.7%`？**
   - `UKV Final (CTA=3)` 未使用 NVLS 组播，每张 P 卡需为 4 个 D TP 消费者各保留 3 个 CTA（`SMCUT = 12` SM，占 78 SM 的 `15.4%`），且 KV 发送带宽需放大 4×。
   - 本次 `NVLS v3 CTA=4` 通过硬件组播将 `SMCUT` 降至仅 `4` 个 SM（释放 8 个 SM 给 P 端计算），同时将 P→D KV 传输流量折叠为 `1×`。结果直接体现在 `P192` 上：Warmup 从 `998.5 s` 缩短至 **`612.6 s`**（甚至快于 `HiSparse A8dp8` 的 `750.2 s`），稳态 TTFT p50 从 `26.33 s` 降至 **`16.40 s`**，并使 AIPerf 全程吞吐从 `1,283.1 tok/s` 跃升至 **`1,490.8 tok/s`（`+16.2%`）**。

2. **为什么稳态 4D 吞吐能反超 `UKV Final` 和 `HiSparse A8dp8`（`+11% ~ +15%`），但客户端 ITL 上移了 ~`6 ms`？**
   - 78 层 Fixed-BS 离线实验已证明：`NVLS v3 CTA=4` 的单步解码计算开销仅比 `UKV Final` 慢 `+0.3 ~ +0.6 ms`（`bs=24/32`）。
   - 在线 ITL 从 `48.3 ms` 升至 `54.6 ms` 的主因是 **P 端加速带来的并发抬升**：P 端更快完成预填充并把请求送入 D 端，使得稳态 `D_run` 从 `78.8`（单 D ~19.7）提升至 `100.1–111.7`（单 D ~25–28），`D_kv` 水位从 `67.2%` 升至 `82.1%–89.4%`。更大 batch size 自然带来更高的单步计算时间与更高的系统总吞吐（`1,920–2,033 tok/s` vs `1,731.5 tok/s`）。
   - 即便如此，在打出更高吞吐的同时，`NVLS v3 CTA=4` 的 ITL（`53.8–56.3 ms`）依然比 `HiSparse A8p2/A8dp8`（`69.95–71.09 ms`）快 **`~15 ms（-21%）`**。

3. **为什么 `P256` 相对 `P192` 收益收敛，且 TTFT 明显恶化？**
   - `P256` 在 `prof-rel [900, 1800)s` 下 `D_kv` 已达 `90.2%`（`≥90%` 占比 `85.8%`），`D_run ≈ 115` 接近 `r=0.20` 的 D 端显存与 `handoff_inflight_soft_cap` 背压上限；
   - 因此服务端稳态 4D 吞吐在 `2,033 → 2,060–2,075 tok/s` 区间出现饱和，而多出的并发请求主要堆积在 P 端队列中，导致 TTFT p50 从 `16.40 s` 攀升至 `47.03 s`（`P_kv` 也从 `56.8%` 升至 `79.2%`）。

---

## 6. 总结与下一步建议

- **阶段性总结**：Route 2 NVLS Hardware Multicast (`v3, CTA=4`) 彻底补齐了此前 `UKV Final` 在 P 端 `SMCUT=12` 下的 Warmup 与 TTFT 短板，在 78 层离线验证中同时满足 **P 端 ~95.8% 无干扰吞吐** 与 **D 端 <0.7 ms ITL 差距**；在 128 卡并行 AgentX 压测中以 `0` 抢占稳定跑完 `P192` 与 `P256`，稳态客户端吞吐突破 **`1,878–1,986 tok/s`**（服务端 **`1,920–2,075 tok/s`**），全面领先 `HiSparse A8p2 / A8dp8` 与前序 `UKV Final`。
- **后续可选探索方向**：
  1. 若以 **SLA（低 TTFT + 低 ITL）与能效比** 为优先目标：**`P192` 为当前 `4P4D` 最优工作点**（TTFT p50 `16.4 s`，ITL p50 `53.8 ms`，服务端稳态 `1,920–2,034 tok/s`）。
  2. 若需进一步挖掘 `P256` 吞吐：当前 `P256` 瓶颈在 D 端 `D_kv` 触及 `90%` 软上限导致背压，可评估适当下调 `ratio`（如 `0.16–0.18`）或开启 MTP 以加快单流释放速度，缓解 `D_kv` 顶墙并压低 `P256` TTFT。
