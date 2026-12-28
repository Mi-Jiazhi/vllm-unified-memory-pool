# `Mistral-Large-4-1T-A52B` 1P1D（16P+16D）Fixed-BS `Base3` vs `HiSparse` 实测报告（强 GO 结论）

> **日期**：2026-11-25  
> **参考 Spec**：`pd_dsv4_run/SPEC_glm51_base3_hisparse_ukv_params_and_launch_20261125.md`  
> **模型权重**：`mistralai/Mistral-Large-4-1T-A52B`（FP8 blockwise `[128,128]`，`987.71 GiB`，72 层全稀疏 MLA+DSA：63 独立 KV 层 + 9 共享 KV 层，44 独立 Indexer + 28 共享 Indexer，`kv_lora_rank=512`，`index_topk=2048`，No-MTP，`--language-model-only`）  
> **硬件与并行**：太极 8 节点 64×H20-3e（141 GiB HBM / 2.2 TiB RAM / 8×400G RoCEv2），两组 32 卡 `1P1D` 并行运行，传输层统一为 `MooncakeConnector`（8-NIC RDMA）  
> **测试脚本与数据**：`pd_dsv4_run/bench_fixed_bs_mistral4_1p1d.py`，结果归档于 `pd_dsv4_run/mistral4_runs/`

---

## 1. 核心结论与门控裁决：**强 GO（差距远大于 Qwen3.8，复现 GLM-5.1 级代差）**

在统一 `72,000` token 冷 Prompt、`P = DEP16 (2 机 16 卡 DP16+EP16)`、`D = 2 机 16 卡` 口径下，实测三条 Decode 线（`Base3 PP2×TP8 (35,37)`、`Base3 PP1×TP16`、`HiSparse PP1×TP16`），结果表明 **`Mistral-Large-4-1T-A52B` 对 HiSparse 暴露出双重结构性硬伤**，UKV 迁移价值极高：

1. **端到端 ITL 与吞吐大幅落后 `Base3 PP2×TP8`（全 `bs` 区间劣化 +15% ~ +51%）**：
   - 在 `bs = 32` 下，**`Base3 PP2×TP8`** 达到 **`959.0 tok/s` / `33.37 ms` ITL**（`d_kv = 86.6%`），而 **`HiSparse PP1×TP16`** 仅为 **`633.6 tok/s` / `50.50 ms` ITL**（ITL 劣化 **`+51.3%`**，吞吐低 **`-33.9%`**）；
   - 即使 `HiSparse PP1×TP16` 继续扩并发至 `bs = 40`（`hs_kv = 93.8%`），峰值吞吐也仅为 **`701.7 tok/s` / `57.00 ms` ITL**，仍远低于 `Base3 PP2×TP8` 在 `bs = 32` 时的 `959.0 tok/s`。
2. **双因素拆解（`Base3 PP1×TP16` 严格同构对照 + `1.2s torch.profiler`）**：
   - **硬伤 ①（HiSparse 不支持 `PP > 1` 导致的跨机 `TP16` 通信与 2× 显存惩罚）**：上游 `vllm/config/vllm.py:2009` 硬性禁止 `HiSparse` 使用流水线并行（`PP > 1`），迫使 16 卡 Decode 只能走跨机 `PP1 × TP16`。实测跨机 16 卡 RDMA `AllReduce` 每步固定吃掉 **`8.75 → 12.78 ms/step`（占 Wall 22.5%–27.7%）**；同时 63 层 KV 在 16 张卡上全量复制，使 HBM 有效容量从 `PP2 × TP8` 的 **`2,770,176` tokens** 腰斩至 **`1,464,640` tokens**（`Base3 PP1×TP16` 在 `bs = 16` 已占 `81.0%`，`bs = 20` 撞 HBM 墙）。
   - **硬伤 ②（63 层 MLA 导致的 PCIe H2D 回填随 `bs` 线性爆炸，达到 20.1% 核占比）**：在 `HiSparse PP1×TP16` 下，随着 `bs` 越过保护区（`bs ≈ 14`）进入深度溢出，`hisparse_gather_compact_kernel`（72 次/步）耗时呈严格线性飙升：
     - `bs = 16`：**`0.99 ms/step`**（`13.7 µs/次`，3.1% wall）
     - `bs = 24`：**`3.08 ms/step`**（`42.8 µs/次`，7.4% wall）
     - `bs = 32`：**`6.59 ms/step`**（`91.5 µs/次`，13.0% wall；含 `resolve` 共 **`7.44 ms = 14.7%`**）
     - `bs = 40`：**`10.55 ms/step`**（`146.5 µs/次`，**`18.56% wall`**；含 `resolve` 共 **`11.40 ms = 20.05% wall`**，直接触及 **≥ 18%–20% 强 GO 红线**，单步纯回填耗时是 Qwen3.8-Flash-Next 的 **5.5×**！）。

---

## 2. 工程落地与关键修复记录

本次在 `/dockerdata/vllm_qwen38_hisparse`（`upstream-vllm/main + PR #68281`）上打通 `Mistral-Large-4` 32 卡 `MooncakeConnector`（含 `P=DEP16 → D=PP2×TP8` 与 `P=DEP16 → D=PP1×TP16+HiSparse`）时，定位并修复了 4 处上游问题：

1. **H20 驱动下 `MooncakeConnector` 的 `nvidia-peermem` 兼容性**：上游默认开启 extensible KV cache，导致 `mooncake_connector.py` 强制设置 `WITH_NVIDIA_PEERMEM=0` 走 DMA-BUF（535 驱动不支持）。显式传入 `--no-enable-extensible-kv-cache` 后 8-NIC RDMA 顺利初始化。
2. **多机 `PP2` Worker 并发 spawn 的 NUMA wrapper 竞态修复**（`vllm/utils/numa_utils.py`）：`MultiprocExecutor` 多线程并发 `spawn` 时无锁修改全局 `os.environ[_VLLM_INTERNAL_NUMACTL_ARGS]` 与 `multiprocessing.spawn.set_executable`，导致 `node-rank 1` 出现 `numa_wrapper.sh` 递归自调用死循环；加模块级 `_NUMA_SPAWN_LOCK` 后彻底消除。
3. **`MooncakeConnector` 异构 PP 区域合并与 HiSparse 非对称分组修复**（`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py`）：
   - `_coalesce_contiguous_transfer_regions` 合并相邻层切片时未检查双端偏移步长相等，导致 P（107 层 packed row）向 D（PP2 Stage 0 60 层 / Stage 1 47 层，MLA 与 Indexer 交错间隔不同）发送时触发 `Destination transfer region exceeds remote KV block size`；补上 `(local.base_addr - prev_local.base_addr) == (remote.base_addr - prev_remote.base_addr)` 校验后即精确切分。
   - 放宽 `_align_transfer_regions` 与 `_build_transfer_params` 中对 `group_index` 全等的硬约束，按 `(local_group_index, remote_group_index)` 成对构建 block runs，首次打通 **`MooncakeConnector + HiSparseConnector`** 异构分组传输（P 1 组 107 层 → D 2 组：Host 63 层 MLA + GPU 44 层 Indexer）。
4. **`DEP16` Prefill MoE 后端**：默认 `flashinfer_cutlass` 在 H20-3e 上缺 SM90 grouped GEMM cubin；P 端显式指定 `--moe-backend triton` 后 16 卡 DEP16 稳定就绪（单卡权重 `83.66 GiB`，可用 KV `36.39 GiB`）。

---

## 3. 72K 冷 Prompt 1P1D Fixed-BS 完整对比数据（`ignore_eos=True`, `u_P=0.93`, `u_D=0.93`）

| Target `bs` | **`Base3 PP2×TP8 (35,37)`**<br>`tok/s` / `ITL mean` (p50) / `d_kv` | **`Base3 PP1×TP16`** *(同构非卸载)*<br>`tok/s` / `ITL mean` (p50) / `d_kv` | **`HiSparse PP1×TP16`** (`120G/rank`)<br>`tok/s` / `ITL mean` (p50) / `d_kv` / `hs_kv` | HiSparse vs Base3 (`PP2×TP8`) ITL Δ | HiSparse vs Base3 (`PP1×TP16`) ITL Δ |
| ---: | :---: | :---: | :---: | ---: | ---: |
| **4** | `281.2` / **14.23 ms** (14.23) / `10.7%` | `203.8` / 19.62 ms (19.57) / `20.1%` | `200.2` / 19.98 ms (19.85) / `3.9%` / `9.3%` | **+40.4%** | +1.8% *(保护区)* |
| **8** | `391.2` / **20.45 ms** (20.45) / `21.2%` | `342.6` / 23.35 ms (23.31) / `40.6%` | `339.4` / 23.57 ms (23.41) / `7.7%` / `18.5%` | **+15.3%** | +0.9% *(保护区)* |
| **12** | `576.6` / **20.81 ms** (20.82) / `31.8%` | `440.4` / 27.25 ms (27.08) / `60.6%` | `437.3` / 27.44 ms (27.18) / `11.5%` / `27.8%` | **+31.9%** | +0.7% *(保护区)* |
| **16** | `724.6` / **22.08 ms** (22.12) / `42.3%` | `528.8` / 30.26 ms (30.17) / `81.0%` | `508.9` / 31.44 ms (31.12) / `15.4%` / `37.5%` | **+42.4%** | +3.9% *(刚起溢, 命中 85%)* |
| **20** | — | **撞 HBM 墙** (`d_kv=98.7%`, CAP) | — | — | *PP1×TP16 基线撞墙* |
| **24** | `799.3` / **30.03 ms** (30.05) / `65.5%` | *(满)* | `583.8` / 41.11 ms (40.91) / `23.4%` / `56.9%` | **+36.9%** | *深度溢出* |
| **32** | **`959.0`** / **33.37 ms** (33.37) / `86.6%` | *(满)* | `633.6` / 50.50 ms (50.08) / `31.0%` / `75.5%` | **+51.3%** | *深度溢出* |
| **40** | *(约 `bs≈36` 满)* | *(满)* | `701.7` / **57.00 ms** (56.96) / `38.5%` / `93.5%` | — | *满载溢出 (全周期命中 87.1%)* |

> 注：`HiSparse PP1×TP16` 全周期累计 H2D 搬运量 **`7.99 TB`**（累计命中 `55.99B` / 未命中 `8.29B`，综合热缓存命中率 **`87.1%`**）。

---

## 4. `1.2s torch.profiler` 逐模块拆解（Rank 0，单步 `ms/step` & 占 Wall%）

| 实验档位 | 单步 Wall | MoE | Dense GEMM | TP/PP Comm | DSA Index+TopK | MLA Attn | **HiSparse Gather (H2D)** | **HiSparse Resolve+Inv** | **HiSparse 原始核总和 / 暴露 Wall%** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base3 `PP2×TP8` `bs=16`** *(PP0)* | **22.07 ms** | 7.80 (35.4%) | 7.70 (34.9%) | *(PP 等待)* | 2.80 (12.7%) | 3.68 (16.7%) | — | — | **0.00%** |
| **Base3 `PP1×TP16` `bs=16`** | **30.58 ms** | 6.82 (22.3%) | 6.66 (21.8%) | **8.88 (29.0%)** | 3.28 (10.7%) | 5.30 (17.3%) | — | — | **0.00%** |
| **HiSparse `PP1×TP16` `bs=16`** | **31.60 ms** | 6.74 (21.3%) | 6.61 (20.9%) | **8.86 (28.1%)** | 3.26 (10.3%) | 4.62 (14.6%) | **0.985 ms** (3.12%) | 0.73 ms (2.31%) | `1.72 ms` (5.43%) / **3.54%** |
| **HiSparse `PP1×TP16` `bs=24`** | **41.81 ms** | 9.30 (22.2%) | 7.20 (17.2%) | **11.53 (27.6%)** | 4.39 (10.5%) | 6.22 (14.9%) | **3.080 ms** (7.37%) | 0.77 ms (1.83%) | `3.85 ms` (9.20%) / **6.16%** |
| **HiSparse `PP1×TP16` `bs=32`** | **50.58 ms** | 10.77 (21.3%) | 6.74 (13.3%) | **12.41 (24.5%)** | 5.81 (11.5%) | 7.98 (15.8%) | **6.588 ms** (13.02%) | 0.85 ms (1.67%) | `7.44 ms` (14.69%) / **9.93%** |
| **HiSparse `PP1×TP16` `bs=40`** | **56.85 ms** | 11.74 (20.7%) | 5.80 (10.2%) | **12.78 (22.5%)** | 6.45 (11.3%) | 9.84 (17.3%) | **10.550 ms** (18.56%) | 0.85 ms (1.49%) | **`11.40 ms` (20.05%)** / **13.18%** |

---

## 5. 与 Qwen3.8-Flash-Next 的对照及 UKV 收益预期

1. **为什么 Mistral-Large-4 上 UKV vs HiSparse 远比 Qwen3.8 显著？**
   - **纯 PCIe 回填开销扩大 5.5×**：Qwen3.8（12 层 QSA）在 `bs=96` 满载溢出时 `hisparse_gather_compact` 仅 `1.91 ms/step`（7.8%）；而 Mistral-Large-4（63 层独立 MLA，72 次 gather/step）仅在 `bs=40` 时 `hisparse_gather_compact` 就已高达 **`10.55 ms/step`**（含 resolve 共 **`11.40 ms = 20.05%`**），且线性外推到 `bs=64` 将超过 `18 ms/step`！
   - **叠加 PP2 架构红利（UKV 原生支持 `PP2×TP8`，HiSparse 被迫 `PP1×TP16`）**：在 32 卡（16P+16D）部署下，UKV 与 Base3 一样走跨机 **`PP2×TP8`（`35,37`）**，既彻底消除 `PP1×TP16` 每步 **`8.8–12.8 ms` 的跨机 AllReduce 惩罚**，又通过同机 NVLink / NVLS 硬件组播把 8 卡冗余 PCIe 读折叠为 `1×` 高速显存拉取。
   - 综合推算：在 `bs = 32..64` 区间，**UKV (`PP2×TP8`) 相对 HiSparse (`PP1×TP16`) 预计可降低 ITL `35%–45%`，提升单 D 吞吐 `+50% ~ +80%`**（与 GLM-5.1 上 UKV 击败 HiSparse 的幅度一致甚至更大）。
2. **集群资源状态**：全部 8 节点 64 张 H20-3e 已清理完毕（`busy=0`），模型权重（`987.7 GiB`）与含 `MooncakeConnector` 修复的 `.vllm_qwen38_hs` 环境仍保留在 8 节点 `/dockerdata/` 下，可随时复测或开展后续 UKV 接入。
