# `Mistral-Large-4-1T-A52B-NVFP4` 单机 8 卡（`1P1D = 8P+8D`）Fixed-BS `Base3 TP8` vs `HiSparse TP8` 实测报告

> **日期**：2026-11-25  
> **模型权重**：`mistralai/Mistral-Large-4-1T-A52B-NVFP4`（`568.21 GiB`，32 分片，ModelOpt NVFP4 128 路由专家 + FP8 Attention/Shared Expert，`--language-model-only`，No-MTP；Hopper `sm_90a` 上由 `humming 0.1.20` 执行 `W4A16 indexed GEMM`，`fp8_ds_mla` KV）  
> **硬件与集群**：太极任务 `8b1d89fea1f34a5d01a20a5732d12947` 3 节点 24×H20-3e（141 GiB HBM / 2.2 TiB RAM / 8×400G RoCEv2），单节点 8 卡 NVLink 域内运行，零跨机 TP 通信：
> - `P`（`28.12.131.79`）：单机 8 卡 `DEP8 (DP8+EP8, TP1)`，`MooncakeConnector` RDMA Producer
> - `Base3 D`（`28.12.26.57`）：单机 8 卡 `PP1 × TP8`（无卸载原生基线）
> - `HiSparse D`（`28.12.129.205`）：单机 8 卡 `PP1 × TP8` + `HiSparseConnector`（`256 GiB` 单机共享 Host 池，已合入上游 [PR #68820](https://github.com/vllm-project/vllm/pull/68820) 修复前缀驱逐 Bug + [PR #67240](https://github.com/vllm-project/vllm/pull/67240) `libc memfd_create`）  
> **测试脚本与产物**：`pd_dsv4_run/bench_fixed_bs_mistral4_nvfp4_1p1d.py`，结果与 Rank0 Trace 归档于 `pd_dsv4_run/mistral4_nvfp4_runs/`

---

## 1. 核心结论

在彻底消除跨机 `TP16` 通信与跨机私有 Host 池干扰的**严格单机 8 卡同构口径（`Base3 PP1×TP8` vs `HiSparse PP1×TP8`）**下，基于 `72,000` token 冷 Prompt（`ignore_eos=True`, `u_D=0.93`, `watermark=0.05`）完成全并发档位实测与 `1.2s torch.profiler` 剖析：

1. **单机 8 卡显存账本与保护区完全符合预期**：
   - **Base3 `PP1×TP8`**：单卡加载权重 `71.96 GiB`，可用 KV `55.38 GiB`（`1,261,504` tokens），`bs = 16` 已占 `95.83%` HBM（**`543.0 tok/s` / `29.47 ms` ITL**），`bs = 20` 撞 HBM 显存墙（`d_kv = 97.4%`，CAP）。
   - **HiSparse `PP1×TP8`（`256 GiB` 单机共享 Host 池）**：单卡权重 `73.95 GiB`，共享 GPU 池 `54.75 GiB`（`155,575` 块），共享 Host 池 `255.9 GiB`（`103,883` 块 = `6,648,512` tokens，**8 卡仅 pin 一份 `256 GiB`**）。保护区上限 `bs ≈ 12`，在 `bs = 4, 8, 12` 保护区内 ITL 与 Base3 仅差 `+2.7% ~ +4.5%`（主要源于官方要求规避 MNNVL ULF Bug #64327 的 `VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm` 带来的约 `+0.2–0.6 ms` AllReduce 差）。
2. **进入深度溢出区（`bs = 16 → 64`）后，HiSparse 的 PCIe 回填开销线性飙升，但同时出现两项关键结构性发现**：
   - **发现 ①（纯 PCIe 回填绝对值惊人，但 28 层共享 Indexer 掩盖了 34% 重叠）**：
     - `bs = 16`：原始 HiSparse 核 `1.59 ms`（5.0%），**暴露 `1.01 ms`（3.2% wall）**，ITL `31.56 ms`（vs Base3 `29.47 ms`，`+7.1%`）；
     - `bs = 32`：原始 HiSparse 核 **`7.24 ms`（13.8%）**，**暴露 `4.85 ms`（9.3% wall）**，ITL `51.93 ms` / `616.2 tok/s`；
     - `bs = 48`：原始 HiSparse 核 **`12.79 ms`（18.8%）**，**暴露 `8.64 ms`（12.7% wall）**，ITL `67.48 ms` / `711.4 tok/s`；
     - `bs = 64`：原始 HiSparse 核 **`20.71 ms`（23.9%）**（仅 `gather_compact` 即 `19.49 ms`），**暴露 `13.66 ms`（15.8% wall）**，ITL `86.75 ms` / `737.7 tok/s`（吞吐已进入饱和平台：`bs 48 → 64` 仅 `+3.7%` 吞吐，ITL 暴涨 `+28.6%`）。
   - **发现 ②（`Humming W4A16` 在 H20-3e 上 MoE 计算较重，推高了 `Wall` 分母）**：
     - 在 `sm_90a` 上 NVFP4 路由专家走 `Humming W4A16`（BF16 Tensor Core），MoE 耗时从 `bs=16` 的 `15.0 ms` 涨至 `bs=64` 的 `31.1 ms`（占 36%–51% wall），加上 `bs=64` 下 `trtllm` AllReduce 退化回 `multimem_all_reduce_kernel`（`7.77 ms`），使 `bs = 64` 总 Wall 达到 `86.7 ms`；
     - 因此在严格同构 `TP8` 口径下，消除 HiSparse 暴露开销对应的 **0 开销吞吐上限增益** 在 `bs = 32 / 48 / 64` 分别为 **`+10.2%` / `+14.6%` / `+18.7%`**；若 **UKV 进一步结合 `PP2 × TP4 (35,37)` 共置 4-GPU NVLS**（相比 `TP8` 减少一半全模型 AllReduce 同步与翻倍单 D 有效热显存容量），预计在 `bs = 32..64` 上总增益将落在 **`+20% ~ +35%`**。

---

## 2. 72K 冷 Prompt 单机 8 卡 Fixed-BS 完整实测数据（`ignore_eos=True`, `u_D=0.93`）

| Target `bs` | **`Base3 PP1×TP8`**（无卸载）<br>`tok/s` / `ITL mean` (p50) / `d_kv` | **`HiSparse PP1×TP8`**（`256G` 共享 Host）<br>`tok/s` / `ITL mean` (p50) / `d_kv` / `hs_kv` | HiSparse vs Base3 ITL Δ | 备注 |
| ---: | :---: | :---: | ---: | :--- |
| **4** | `257.1` / **15.56 ms** (15.58) / `23.4%` | `247.5` / 16.16 ms (16.16) / `4.5%` / `4.3%` | +3.9% | 保护区（含 `trtllm` AR 差） |
| **8** | `384.9` / **20.78 ms** (20.79) / `46.5%` | `368.4` / 21.71 ms (21.67) / `9.1%` / `8.9%` | +4.5% | 保护区 |
| **12** | `478.6` / **25.08 ms** (25.09) / `72.2%` | `465.9` / 25.76 ms (25.71) / `13.7%` / `13.5%` | +2.7% | 保护区边界 |
| **16** | **`543.0`** / **29.47 ms** (29.50) / `95.8%` | `506.9` / 31.56 ms (31.41) / `18.2%` / `17.9%` | **+7.1%** | Base3 触顶；HiSparse 刚起溢 |
| **20** | **撞 HBM 墙** (`d_kv=97.4%`, `run=1/wait=19`) | — | — | Base3 `PP1×TP8` 上限为 `bs=16` |
| **24** | *(满)* | `580.8` / 41.32 ms (41.23) / `27.3%` / `26.9%` | — | 深度溢出 |
| **32** | *(满)* | `616.2` / 51.93 ms (51.95) / `36.4%` / `36.0%` | — | 深度溢出 |
| **48** | *(满)* | `711.4` / 67.48 ms (67.39) / `55.1%` / `54.8%` | — | 高负载溢出（命中率 ~89%） |
| **64** | *(满)* | **`737.7`** / **86.75 ms** (86.72) / `73.0%` / `72.4%` | — | 吞吐逼近平台，全周期累计 H2D `22.9 TB` |

> 注：全周期累计热缓存命中 `188.4B` / 未命中 `26.5B`（综合命中率 **`87.7%`**），累计单机 8 卡 Host→GPU 搬运量 **`22.9 TB`**，零抢占、零客户端错误。

---

## 3. `1.2s torch.profiler` 逐模块拆解（Rank 0，单步 `ms/step` & 占 Wall%）

| 实验档位 | 单步 Wall | MoE (`Humming W4A16`) | Dense GEMM | TP Comm | DSA Index+TopK | MLA Attn | **HiSparse Gather (H2D)** | **HiSparse Resolve+Inv** | **HiSparse 原始核总和 / 暴露 Wall%** | **同构 `TP8` 0-开销吞吐上限** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base3 `TP8` `bs=12`** | **25.15 ms** | 12.73 (50.6%) | 10.81 (43.0%) | 0.81 (3.2%) | 1.87 (7.4%) | 4.96 (19.7%) | — | — | **0.00%** | — |
| **Base3 `TP8` `bs=16`** | **29.61 ms** | 14.96 (50.5%) | 11.61 (39.2%) | 0.97 (3.3%) | 2.32 (7.8%) | 6.28 (21.2%) | — | — | **0.00%** | — |
| **HiSparse `TP8` `bs=16`** | **31.97 ms** | 15.52 (48.5%) | 11.84 (37.0%) | 2.17 (6.8%) | 2.34 (7.3%) | 4.62 (14.5%) | **0.85 ms** (2.7%) | 0.74 ms (2.3%) | `1.59 ms` (5.0%) / **3.16%** | `+3.3%` |
| **HiSparse `TP8` `bs=32`** | **52.35 ms** | 22.38 (42.8%) | 13.73 (26.2%) | 5.13 (9.8%) | 4.24 (8.1%) | 7.90 (15.1%) | **6.40 ms** (12.2%) | 0.84 ms (1.6%) | `7.24 ms` (13.8%) / **9.27%** | `+10.2%` |
| **HiSparse `TP8` `bs=48`** | **68.03 ms** | 27.36 (40.2%) | 13.61 (20.0%) | 5.18 (7.6%) | 6.23 (9.2%) | 11.16 (16.4%) | **11.68 ms** (17.2%) | 1.11 ms (1.6%) | `12.79 ms` (18.8%) / **12.70%** | `+14.6%` |
| **HiSparse `TP8` `bs=64`** | **86.71 ms** | 31.05 (35.8%) | 10.43 (12.0%) | 7.77 (9.0%) | 8.19 (9.5%) | 15.14 (17.5%) | **19.49 ms** (22.5%) | 1.22 ms (1.4%) | **`20.71 ms` (23.9%) / 15.75%** | **`+18.7%`** |

> 注：各模块原始核总和大于 Wall 是因为 `Indexer` 与 `QKV` / `HiSparse copy_stream` 与 `MLA Attn` 存在多流并行重叠；`TP Comm` 一列在 HiSparse 侧偏高是因为规避上游 #64327 ULF Crash 设置了 `VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm`（`bs=16` 为 `allreduce_fusion_kernel` `2.14 ms`，`bs=64` 退化为 `multimem_all_reduce_kernel` `7.67 ms`，而 Base3 使用默认 MNNVL `twoshot + rmsNormLamport`）。

---

## 4. 工程落地与节点状态

1. **已合入与同步的补丁**：
   - 在 `/dockerdata/vllm_qwen38_hisparse` 及 3 台节点（`28.12.131.79`、`28.12.129.205`、`28.12.26.57`）上同步了 `MooncakeConnector` 异构分组修复、[PR #68820](https://github.com/vllm-project/vllm/pull/68820)（修复 AgentX 长请求前缀缓存 0% 命中驱逐 Bug）、[PR #67240](https://github.com/vllm-project/vllm/pull/67240)（`libc memfd_create` 兼容 uv standalone Python 的单机共享 Host mmap），并补齐了 `mooncake_transfer_engine_cuda13`。
2. **权重与资源状态**：
   - `mistralai/Mistral-Large-4-1T-A52B-NVFP4`（`568.21 GiB`，32/32 分片 + 元数据）已完整部署在 3 台节点的 `/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4`。
   - 全部 3 台节点 24 张 H20-3e 已清理完毕（`busy=0, vllm=0`），可随时复测或直接开展 UKV `PP2×TP4` 接入与 AgentX 压测。
