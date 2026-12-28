# Unified KV `ukv_detect_publish_map_p16_kernel`（DPM）核级深度优化与 SM90 Cluster-4 实验报告

- **日期**：2026-12-03 / 2026-12-04
- **目标**：将 Unified KV 解码端关键路径头号瓶颈 `ukv_detect_publish_map_p16_kernel`（DPM）在 `Mistral-Large-4 (DSpark k=3, kNextN=4)` 下的单核延迟从 **`50–58 µs/层`**（72 层暴露 UKV 税 **`4.24–4.64 ms/step`**）压降至 **`~18–25 µs/层`**，且在 16 卡 `1P1D`（`128K` & `512K`）及 32 卡 `2P2D`（`512K`）上通过 0-bit Bitwise 正确性、Full-Step CUDA Graph (`FSG = 100.0%`)、零 MoE 争抢退化及端到端延迟验收。
- **核心代码与最终产物**：
  - CUDA 源码：`/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k/csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`（干净基线备份：`unified_kv_peer_fetch.cu.bak_20261203`）
  - 最终编译产物（零警告编译，SM90）：`/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_ext/unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so`
  - **最终产物 MD5**：`076866e3c41c7f899c67d6cfa8adf08f`（已全量同步并校验一致：本地 + `28.12.131.87` + `28.12.24.14` + `28.12.128.37` + `28.12.27.154` + `28.12.27.149`，6/6 MD5 一致）
  - 微基准与 46-case 0-bit Bitwise 校验器：`/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k/tests/v1/unified_kv/bench_dpm_kernel_micro.py`
  - 32 卡 `2P2D` Opt v3 驱动脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_mistral4_2p2d_ukv_tp4_dspark3_opt_v3_point.sh`

---

## 1. 核心硬件根因定位（超越初始预期的四大微架构发现）

通过 Stage 0–2 的 `cuobjdump -res-usage`、L2-hot vs L2-cold GPU 实测、`ukv_globaltimer()` 纳秒级逐 Phase 剖析与 16 卡 `torch.profiler` 端到端抓包，定位出 4 个决定性的底层微架构瓶颈：

1. **发现 #1：208 B/thread 寄存器溢栈（`208 KB/CTA`）引发 L1/L2 颠簸**
   - 基线 `<tb=1, lrfu=0, kThreads=1024, kNextN=4>` 受 `__launch_bounds__(1024, 1)` 64 寄存器硬限约束，跨 Phase 1→3 存活的 `t_vals[4][2]` + `local_slots[4][2]` + `keep_local_mask[4]` + `keep_remote_mask[4]` + `local_cnt[4]` + `row_valid[4]` 迫使编译器溢出 **`208 B/thread`（`208 KB/CTA`）** 到 local memory，在 156–199 KB SMEM 占用下击穿 L1。
   - **解法**：利用本地 `slot` 与远端 `t` 严格互斥合并为 `tok_or_slot`，将所有有效/掩码位图压缩为 3 个 `uint32_t` 位图、即时 `__popc` 算计数，跨阶段活跃态压至 11 regs，最终在 Cluster-4 核上达到 **`STACK: 0 B`（`kSingleReq=true`） / `8 B`（`kSingleReq=false`）**。

2. **发现 #2：Hopper SM90 `196 KB` SMEM/L1 Carveout 悬崖（L2-cold 下 `+8.5 µs` 阶跃）**
   - Hopper 256 KB 统一 L1/SMEM SRAM 在总 SMEM 超过 `196 KB` 后硬件切入 `228 KB SMEM / 28 KB L1` 档位。Wave A 初版在 `active_pages = 49,152` 时总 SMEM 为 `205.3 KB`，导致真实 L2-cold 场景下 `block_table`（192 KB）与栈访问剧烈 thrashing（`38.78 → 47.29 µs`，阶跃 `+8.51 µs`）。
   - **解法（Wave A.3 SMEM 联合复用）**：将 Phase 0–1 结束后完全死亡的 `s_hash_packed`（16 KB）与 Phase 2–3 才使用的 `s_pages + s_rows_local + s_masks16` 重叠复用，并将 `s_pages` 从 `int32_t` 压缩为 `uint16_t`（`active_pages ≤ 49,152 < 65,535`），立省 **`32 KB` 动态 SMEM**，使全 `786K` 上下文总 SMEM 稳定低于 `196 KB`（保留 `60 KB` L1），配合 `UNIFIED_KV_DPM_ACTIVE_PAGES_BUCKET=16384` 让 `128K/256K` 落入 `124 KB` L1 档位。

3. **发现 #3：SM90 Cluster-4 DSMEM 跨 SM 原子与随机读争抢（`+20 µs` 与 `+10.2 µs`）**
   - Wave B v1 直接在 Phase 1 用 4,096 线程跨 SM `atomicOr` 写 rank-0 DSMEM，在共享热点页上造成严重单 SM bank 争抢（`+20 µs`）；Wave B v2 改为“Phase 1 各自标记本地 SMEM + Phase 2 rank-0 非原子 DSMEM OR 合并”后仍余 `Ph3b = 11.17 µs`（`globaltimer` 精确定位出 `crank=1..3` 在 Phase 3 发起 ~18,000 次跨 SM 随机 DSMEM 读导致 `crank=0` 在 `cluster.sync()` 空等 `10.2 µs`）。
   - **解法（Wave B v3 Zero-Atomic + Wire Shadow Overlap）**：
     - 全核 **0 次 DSMEM 原子操作**；
     - 在 Phase 2b `s_rows_local` 计算完毕后、**`FetchRequest` NVLink 写与 `__threadfence_system()`（~6–7 µs）之前**提前发 `cluster.sync()`；
     - 在 rank-0 写线与系统栅栏的 6–7 µs 阴影窗口内，`crank=1..3` 仅以 **1–2 次连续合并 DSMEM 读** 将 `s_pages / s_masks16 / s_rows_local` 拷入各自本地 SMEM、散写本地 `s_row_masks_u16`，并**完全在本地 SMEM 中完成整套 Phase 3（打包前缀和 + SMEM 缓冲 `int4` 合并刷回 HBM）**；同时将 `s_out_loc/s_out_rem` 置于 `s_masks16` 之后（与 `s_pages/s_rows_local/s_masks16` 零重叠，总 SMEM 在 786K 下仍仅 `185.5 KB < 196 KB`）。
     - 效果：`Ph3b` 从 **`11.58 µs` 骤降至 `0.90 µs`（`12.9×`）**，`Ph3a + Ph3b` 总计仅 **`1.70 µs`**！

4. **发现 #4：`tokbuf` 单字 3-bit Bloom 预过滤 + `tb_tags` 预取 + 4× 紧凑哈希 + `num_requests=1` 非协作快速路径**
   - 静态 SMEM 增加 `2 KB`（`512 × uint32_t`）单字 3-bit Bloom 过滤器，Phase 0 仅 1 次 `atomicOr`、Phase 1 仅 1 次 SMEM 读，假阳率 `~1.1%`（跳过 ~99% 无效线性探测）；
   - 将 `tb_tags` HBM 读与 `tb_blocks` L1 预取提前到 SMEM 清零之前，HBM 延迟 100% 隐藏；
   - `slots ≤ 1024` 哈希表扩容至 4×（装载因子 `0.50 → 0.25`），大幅消除 Phase 0 `atomicCAS` 争抢；
   - `num_requests == 1` 特化 `kSingleReq = true` 非协作快速路径，去掉 `cudaLaunchAttributeCooperative`、`grid.sync()` 与 `stage_scratch` 全局原子往返；
   - 所有 39 个核函数模板实例均完整注册进 `ukv_is_dpm_function()`，确保单体 Full-Step CUDA Graph 与 `UkvDpmBatchUpdater` 热更新 `100.0%` 命中。

---

## 2. 独立微基准与 L2-Cold 实测演进（`28.12.131.87`, H20-3e）

### 2.1 正确性与 Full-Step CUDA Graph 门禁
- **46-case 0-bit Bitwise 校验**（覆盖 `nr∈{1,2,4,8}`、`nn∈{1,2,3,4}`、`ap∈{8K,16K,32K,49K}`、`r∈{0.12,0.40,1.0}`、4-producer、follower-only、LRFU、`flags=0`、空 miss、容量溢出、`partial_valid`、`width=1024/1536`）：**46/46 PASS（0 bit 误差）**。
- **Full-Step CUDA Graph + `UkvDpmBatchUpdater` 5,000× 连续热更新重放**：6 组配置（`nr∈{1,2,4}, nn∈{1,2,4}`）全部 **PASS**（8 层 `nr=1, nn=4` 仅 `164.5 µs/step`）。

### 2.2 核心延迟演进矩阵（L2-Hot CUDA Graph & L2-Cold `torch.profiler` 纯 GPU 耗时，`µs/kernel`）

| Case | Baseline (`Hot` / **`L2-Cold`**) | Wave A.3 (`Hot` / **`L2-Cold`**) | **Wave B v3 (`Hot` / `L2-Cold`)** | **L2-Cold 加速比** | **72L 节省 (`ms/step`)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nr1_nn4_ap16k` (`128K bs=2`) | 52.47 / **55.83** | 25.37 / 30.03 | **17.65 / 19.21** | **`2.91×` (`-36.62 µs`)** | **`-2.637 ms`** |
| `nr2_nn4_ap16k` (`128K bs=4`) | 49.81 / **52.81** | 29.25 / 35.91 | **20.54 / 22.00** | **`2.40×` (`-30.81 µs`)** | **`-2.218 ms`** |
| `nr1_nn4_ap49k_mp4` (`512K bs=2`) | 49.82 / **56.29** | 25.76 / 32.30 | **20.41 / 21.84** | **`2.58×` (`-34.45 µs`)** | **`-2.480 ms`** |
| `nr2_nn4_ap49k` (`512K bs=4`) | 50.97 / **55.69** | 29.38 / 37.28 | **22.63 / 24.52** | **`2.27×` (`-31.17 µs`)** | **`-2.244 ms`** |
| `nr4_nn4_ap49k_mp4` (`512K bs=8`) | 52.82 / **58.23** | 30.52 / 38.21 | **23.70 / 25.25** | **`2.31×` (`-32.98 µs`)** | **`-2.375 ms`** |
| `nr4_nn4_ap49k_hit80` (高命中) | 51.36 / **56.67** | 31.20 / 39.08 | **23.13 / 24.69** | **`2.30×` (`-31.98 µs`)** | **`-2.303 ms`** |
| `nr1_nn2_ap32k` (`MTP=1 bs=2`) | 26.83 (hot) | 17.02 (hot) | **17.11** (hot) | **`1.57×` (`-9.72 µs`)** | `-0.59 ms` (61L) / `-0.76 ms` (78L) |
| `nr2_nn2_ap32k` (`MTP=1 bs=4`) | 28.65 (hot) | 19.78 (hot) | **19.68** (hot) | **`1.46×` (`-8.97 µs`)** | `-0.55 ms` (61L) / `-0.70 ms` (78L) |
| `nr1_nn1_ap32k` (`no-spec`) | 19.95 (hot) | 13.76 (hot) | **13.81** (hot) | **`1.44×` (`-6.14 µs`)** | — |

### 2.3 Wave B v3 `ukv_globaltimer()` 逐 Phase 精确剖检（L2-Cold，`µs`）

| Case | `Ph0` (清零+Bloom/Hash) | `Ph1` (4×并行探测+本地标记) | `Ph2a` (非原子合并+压缩+`grid.sync`) | `Ph2b` (`rows`+Wire+`fence`) | `Ph3a` (本地映射+前缀和) | `Ph3b` (`int4`刷回+尾同步) | **合计 (`TOT`)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nr1_ap16k_r12` | 2.46 | 3.94 | 4.77 | 5.98 | 0.80 | 0.90 | **18.82 µs** |
| `nr2_ap16k_r12` | 2.40 | 3.78 | 5.89 | 7.46 | 0.80 | 0.96 | **21.28 µs** |
| `nr4_ap49k_mp4` | 2.59 | 4.64 | 7.30 | 8.14 | 0.80 | 0.86 | **24.35 µs** |

---

## 3. 16 卡 1P1D 端到端与 `torch.profiler` A/B 验收（`Mistral-Large-4`, DSpark k=3）

所有实验均保持默认安全配置 `UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe`（严格禁用 `post_ar1`）+ `UNIFIED_KV_EARLY_DPM_SHARED_IDX=1` + `UNIFIED_KV_EARLY_DPM_NATIVE_IDX=1` + `UNIFIED_KV_DPM_ACTIVE_PAGES_BUCKET=16384`；全部 8/8 算术握手 PASS、`FSG = 100.0%`、0 CUDA error。

### 3.1 `128K` 端到端步长（`bs = 2, 4, 8`，对标纯 HBM `vLLM PP2×TP4`）

| `128K` 并发 | `vLLM PP2×TP4` (`nonUKV`) | `Opt A2` (旧核基线) | `Wave A.3` | **`Wave B v3` (Cluster-4)** | **相对 `Opt A2`** | **相对 `vLLM PP2×TP4`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`bs = 2`** (`r=0.12`) | 26.88 ms | 29.27 ms | 28.54 ms | **28.06 ms** (`eff_ITL=11.12 ms`) | **`-1.21 ms`** | `+1.18 ms` |
| **`bs = 4`** (`r=0.12`) | 35.76 ms | 36.41 ms | 36.10 ms | **35.34 ms** (`eff_ITL=13.41 ms`) | **`-1.07 ms`** | **`-0.42 ms` 反超** |
| **`bs = 8`** (`r=0.12`) | 47.54 ms | 47.32 ms | 46.51 ms | **45.73 ms** (`eff_ITL=17.06 ms`) | **`-1.59 ms`** | **`-1.81 ms` 反超** |

### 3.2 `128K · bs = 4` `torch.profiler` 精确拆解（72 层 `pp0+pp1`）

| 指标 | `Opt A2` (旧核) | `Wave A.3` | **`Wave B v3` (Cluster-4)** | **变化 (`Wave B v3` vs `Opt A2`)** |
| --- | ---: | ---: | ---: | ---: |
| `DPM` 核总延迟 `pp0 / pp1` (`raw_med`) | 49.71 / 48.70 µs | 42.75 / 40.86 µs | **23.30 / 21.73 µs** | **`-26.41 / -26.97 µs` (`2.16×`)** |
| `DPM` 原生层 PDL 暴露 (`nat_exp`, 44L) | 45.07 / 42.38 µs | 37.49 / 34.53 µs | **18.30 / 16.93 µs** | **`-26.77 / -25.45 µs` (`2.48×`)** |
| `DPM` 共享层暴露 (`sh_raw`, 28L) | 47.47 / 47.84 µs | 40.30 / 40.06 µs | **20.99 / 20.98 µs** | **`-26.48 / -26.86 µs` (`2.27×`)** |
| 全 72 层暴露 `DPM` 估算 | ~3.30 ms | ~2.71 ms | **~1.36 ms** | **`-1.94 ms/step`** |
| `ukv_dpm` RAW 累计 | 3.589 ms | 3.046 ms | **1.664 ms** | **`-1.925 ms/step`** |
| **`UKV DataPlane` CP 暴露总计** | **4.240 ms** | **3.622 ms** | **2.255 ms** | **`-1.985 ms/step` (`-46.8%`)** |
| `FlashMLA` CP（含 `single_wait`） | 3.720 ms | 3.865 ms | 4.346 ms | `+0.626 ms`（DPM 提前 15 µs 结束，触及 NVLink TMA 传输下界） |
| **Trace 72L 总步长 (`pp0+pp1`)** | **37.800 ms** | **37.296 ms** | **35.266 ms** | **`-2.534 ms/step`** |

### 3.3 `512K · bs = 8` `torch.profiler` 精确拆解（72 层 `pp0+pp1`, 524,558 tok/req）

| 指标 | `Opt v1` 基线 | `Wave A` (`smem=205KB`) | `Wave A.3` (`smem=173KB`) | **`Wave B v3` (`smem=189KB`)** | **变化 (`Wave B v3` vs `Opt v1`)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DPM` 核总延迟 `pp0 / pp1` (`raw_med`) | 50.88 / 48.38 µs | 46.66 / 42.37 µs | 42.94 / 39.62 µs | **26.10 / 23.17 µs** | **`-24.78 / -25.21 µs` (`2.02×`)** |
| `DPM` 原生层 PDL 暴露 (`nat_exp`) | 53.06 µs | 38.53 / 34.22 µs | 35.07 / 31.20 µs | **18.51 / 15.98 µs** | **`-34.55 µs` (`2.9×`)** |
| `DPM` 共享层暴露 (`sh_raw`) | 50.96 / 48.51 µs | 40.69 / 40.91 µs | 38.32 / 37.95 µs | **21.60 / 21.36 µs** | **`-29.36 / -27.15 µs` (`2.3×`)** |
| `ukv_dpm` RAW 累计 | 3.670 ms | 3.282 ms | 3.030 ms | **1.819 ms** | **`-1.851 ms/step`** |
| **`UKV DataPlane` CP 暴露总计** | **4.637 ms** | **3.803 ms** | **3.514 ms** | **2.316 ms** | **`-2.321 ms/step` (`-50.1%`, 减半！)** |
| `FlashMLA` median (`pp0 / pp1`) | 68.51 / 67.07 µs | 67.30 / 67.10 µs | 67.27 / 66.85 µs | **69.12 / 67.33 µs** | `+0.6 / +0.3 µs`（大上下文下 TMA 等待几乎 0 暴露！） |
| `tokbuf_fill` 与 `Humming MoE` 重叠 | 0.000 ms | 0.000 ms | 0.000 ms | **0.000 ms** | **零 MoE 争抢退化** |
| 同冷启动 524K Clean 步长（`D_kv=89.5%`） | — (`Opt A2+ar1`: 51.68 ms) | 51.75 ms | 51.22 ms | **50.13 ms** (`eff_ITL=16.23 ms`) | **`-1.62 ms` vs Wave A / `-1.55 ms` vs Opt A2** |

---

## 4. Stage 4：32 卡 `2P2D` `Mistral-Large-4 (512K)` Opt v3 实测与结论

1. **全集群同步**：最终零警告产物（MD5 `076866e3c41c7f899c67d6cfa8adf08f`）已同步至全部 5 台可用集群节点（`28.12.131.87`, `28.12.24.14`, `28.12.128.37`, `28.12.27.154`, `28.12.27.149`），6/6 MD5 一致。
2. **32 卡 `2P2D` `Mistral-Large-4 (512K, DSpark k=3)` Opt v3 复测结果（Steady-900，0 报错、0 抢占）**：
   脚本：`run_mistral4_2p2d_ukv_tp4_dspark3_opt_v3_point.sh`；结果目录：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/ukv_tp4/p*_opt_v3`。

| 并发 | 系统 | 完成数 `n` | ITL `mean / p50 / p90` (ms) | TTFT `mean` (s) | 总吞吐 (`tok/s`) | Strict `20ms/10s` (`联合/ITL/Goodput`) | Standard `25ms/15s` (`联合/ITL/Goodput`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **P4** | `vLLM PP2×TP4` (`nonUKV`) | 28 | 11.54 / 11.71 / 12.76 | 15.56 | 66.8 | 32.1% / 100.0% / 9.9 t/s | 67.9% / 100.0% / 35.1 t/s |
| **P4** | `UKV Opt v1` | 46 | 12.67 / 12.62 / 13.64 | 11.11 | 112.2 | 37.0% / 97.8% / 35.9 t/s | 89.1% / 100.0% / 102.4 t/s |
| **P4** | `UKV Opt v2_opta` | 47 | 12.45 / 12.18 / 13.90 | 11.02 | 109.7 | 40.4% / 97.9% / 32.5 t/s | 85.1% / 97.9% / 91.0 t/s |
| **P4** | **`UKV Opt v3` (Cluster-4)** | **47** | **11.46 / 11.47 / 12.90** | **11.47** | 85.6 | **44.7% / 100.0% / 38.6 t/s** | **91.5% / 100.0% / 107.3 t/s** |
| **P8** | `vLLM PP2×TP4` (`nonUKV`) | 103 | 12.75 / 12.48 / 15.45 | 10.58 | 167.0 | 61.2% / 96.1% / 103.8 t/s | 89.3% / 97.1% / 184.8 t/s |
| **P8** | `UKV Opt v1` | 123 | 14.71 / 14.32 / 16.99 | 10.86 | 203.6 | 56.9% / 97.6% / 99.8 t/s | 89.4% / 98.4% / 192.6 t/s |
| **P8** | `UKV Opt v2_opta` | 126 | 13.83 / 13.37 / 16.08 | 10.70 | 265.6 | 60.3% / 97.6% / 109.5 t/s | 91.3% / 100.0% / 204.6 t/s |
| **P8** | **`UKV Opt v3` (Cluster-4)** | **131** | **13.57 / 13.25 / 15.77** | **10.53** | 206.4 | **64.9% / 98.5% / 142.4 t/s** | **92.4% / 100.0% / 228.3 t/s** |
| **P16** | `vLLM PP2×TP4` (`nonUKV`) | 99 | 12.57 / 12.30 / 15.41 | 13.14 | 176.4 | 64.7% / 99.0% / 95.8 t/s | 91.9% / 99.0% / 138.9 t/s |
| **P16** | `UKV Opt v1` | 172 | 16.70 / 16.37 / 19.82 | 11.63 | 304.8 | 45.9% / 91.3% / 133.1 t/s | 83.1% / 95.9% / 263.1 t/s |
| **P16** | `UKV Opt v2_opta` | 174 | 16.64 / 16.34 / 20.62 | 11.12 | 308.0 | 44.2% / 87.9% / 142.8 t/s | 86.2% / 97.1% / 268.9 t/s |
| **P16** | **`UKV Opt v3` (Cluster-4)** | **178** | **15.47 / 14.97 / 18.61** | **11.36** | **311.4** | **51.1% / 94.9% / 166.5 t/s** | **87.1% / 97.8% / 266.9 t/s** |
| **P32** | `vLLM PP2×TP4` (`nonUKV`) | — | 不可用（OOM / 队列打满） | — | — | — | — |
| **P32** | `UKV Opt v1` | 217 | 23.45 / 21.83 / 29.60 | 34.63 | 308.4 | 5.1% / 29.0% / 16.7 t/s | 35.0% / 75.1% / 114.2 t/s |
| **P32** | `UKV Opt v2_opta` | 262 | 19.42 / 18.31 / 25.57 | 26.62 | 352.5 | 12.6% / 67.9% / 33.2 t/s | 55.3% / 88.9% / 182.5 t/s |
| **P32** | **`UKV Opt v3` (Cluster-4)** | 245 | **19.41 / 18.10 / 24.17** | 27.19 | **359.8** | **12.2% / 69.8% / 38.9 t/s** | **53.5% / 91.4% / 188.3 t/s** |

   - **关键突破**：
     - **`P4` 首次正面反超纯 HBM `vLLM PP2×TP4`**：ITL 均值从 `12.67 ms` 降至 **`11.46 ms`**（`-9.6%`，低于 `vLLM` 的 `11.54 ms`；`p50 11.47 < 11.71 ms`），同时完成请求数高 `+68%`、Standard Goodput 达 `vLLM` 的 `3.1×`、Strict Goodput 达 `3.9×`；
     - **`P8 / P16` ITL 与严苛 SLA Goodput 全面跃升**：`P8` ITL 降至 `13.57 ms`（`-1.14 ms`）、Strict `20ms/10s` Goodput 飙升至 **`142.4 t/s`（`+42.7%` vs `Opt v1`、`+37.2%` vs `vLLM`）**；`P16` ITL 降至 `15.47 ms`（`-1.23 ms`）、Strict Goodput 达 **`166.5 t/s`（`+25.1%` vs `Opt v1`、`+73.8%` vs `vLLM`）**；
     - **`P32` 尾延迟与高并发吞吐创新高**：ITL `p90` 压至 **`24.17 ms`**（`-5.43 ms` vs `Opt v1`，`-1.40 ms` vs `Opt v2`），Standard `25ms/15s` ITL 达标率达 **`91.4%`**（Goodput **`188.3 t/s`，`+64.9%` vs `Opt v1`**），总吞吐 **`359.8 tok/s`**。
3. **关于 `DS-V3.2 / GLM-5.1`（`next_n = 2`, MTP=1）回迁判定**：微基准证实 Wave A.3 在 `next_n = 2` 上单核延迟由 `26.83–28.65 µs` 压至 `17.02–19.78 µs`（`-8.9 ~ -9.8 µs/层`，对应 61L DS-V3.2 `-0.55 ms/step`、78L GLM-5.1 `-0.70 ~ -0.76 ms/step`），略低于原定 `≥ 1.0 ms/step` 的强制回迁门禁，故暂不改动生产稳定树 `kc1_glm_p16_dp4`（如需进一步优化可按相同 Wave A.3 + Cluster-2 模式按需回迁）。
