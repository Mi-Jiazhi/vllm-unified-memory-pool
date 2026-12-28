# GLM-5.1-FP8 UKV `humming 0.1.18` 算子迁移与 `RESIDENT_PAGE_RATIO`（`0.4` vs `0.6`）64 卡 `4P4D P128` 压测报告

生成日期：2026-11-21  
实验集群：Cluster 2（64 卡 `NVIDIA H20-3e` 141 GB，`h1..h4` 4 对共置节点）  
关联文档：[`PLAN_glm51_ukv_port_humming_0118_20261120.md`](PLAN_glm51_ukv_port_humming_0118_20261120.md) · [`REPORT_glm51_4p4d_p128_hisparse_base2_ukv_20261120.md`](REPORT_glm51_4p4d_p128_hisparse_base2_ukv_20261120.md) · [`BASELINE_NIXL_SPEC_glm51_20261120.md`](BASELINE_NIXL_SPEC_glm51_20261120.md)

---

## 0. 执行摘要

本次工作完成了 GLM-5.1 UKV 主线从 `humming 0.1.6` 向 `humming 0.1.18` 的算子接入层迁移（与 HiSparse / Baseline 2 实现严格同核对齐），逐级通过导入 ABI、单层真实权重数值精度与 `1P1D` 端到端冒烟三道门禁，并在 64 卡 `4P4D · GLM-5.1-FP8 · P128`（`1800s + 600s`）下完成 `UNIFIED_KV_RESIDENT_PAGE_RATIO = 0.4` 与 `0.6` 两轮全量压测：

1. **`humming 0.1.18` 迁移零退化，ITL 大幅压降 `−15.6%`**：
   - 在 `r = 0.4` 同配置下，对比迁移前 UKV `p9hostopt`（`humming 0.1.6`），`[900, 1800)s` 稳态 ITL 均值由 `33.13 ms` 降至 **`27.95 ms`（`−15.6%`）**、p50 由 `32.62 ms` 降至 **`27.32 ms`（`−16.2%`）**，比同核 HiSparse（`36.64 ms`）快 **`23.7%`**；全程 2,908 条请求 **`0` 错误**，彻底消除此前直接切 `venv_hk0118` 引发的长上下文 16K 复读退化。
   - `[900, 1800)s` 输出吞吐由 `1,398.4 tok/s` 小幅升至 **`1,426.8 tok/s`**（`+2.0%`，在单次运行 ±3% 波动内），较同核 Baseline 2（`1,141.2 tok/s`）领先 **`+25.0%`**，较同核 HiSparse（`1,986.5 tok/s`）仍落后 `−28.2%`。
2. **提高 `UNIFIED_KV_RESIDENT_PAGE_RATIO`（`0.4 → 0.6`）未能突破吞吐天花板，且 ITL 抬升 `+5.5%`**：
   - `[900, 1800)s` 输出吞吐：`1,426.8 → 1,410.1 tok/s`（`−1.2%`，波动内）；AIPerf 全窗 `0–2400s`：`1,046.8 → 1,052.6 tok/s`（`+0.6%`，波动内）。
   - `[900, 1800)s` 稳态 ITL 均值由 `27.95 ms` 升至 **`29.49 ms`（`+5.5%`）**，p90 由 `33.59 ms` 升至 `35.87 ms`（`+6.8%`）；TTFT 均值基本持平（`48.55 → 47.71 s`），p99 尾延迟下降 `−25.5%`（`102.58 → 76.41 s`）。
   - **根因坐实**：在纯 GPU 守恒池总量固定（\(C_{\text{total}} = C_P + C_D\)）且 GLM-5.1 单 token KV 高达 `~62 KB` 的物理约束下，将 \(r\) 提到 `0.6` 使全部 4 台 D 端峰值均触及 `94.4%–95.2%`（紧贴 `--watermark 0.05` 的 `95%` 红线，`D_wait` 升 `+46.6%`），而 P 端仍被活跃 Prefill 与剩余 40% 冷页钉扎在 `92.3%`（峰 `100%`），由“单 P 饱和”转变为“P/D 双端同时触顶”。因此 **`r = 0.4` 仍是当前纯 GPU 守恒池最优工作点**。

---

## 1. 算子迁移后的版本位置与部署资产索引

### 1.1 源码 Git Worktree（权威源）
- **路径**：`/dockerdata/wt-ukv-glm51`（所在机器：`28.12.128.166`）
- **分支 / 基线提交**：`ukv-glm51-adapt`，`HEAD: 42ad134263`（工作区保留 P7/P9/P10 未提交改动 + 本次 `humming 0.1.18` 迁移改动，**尚未 `git commit`**）
- **本次迁移涉及的精确文件清单（12 个修改文件 + 1 个新增文件 + 1 个新增目录）**：
  - 新增目录：`vllm/model_executor/layers/quantization/utils/humming/{__init__.py, activation.py, linear.py, moe.py, priority.py, schema.py}`
  - 新增文件：`vllm/model_executor/layers/fused_moe/fused_globalize_align_block_size.py`
  - 修改文件：
    - `vllm/utils/humming.py`
    - `vllm/model_executor/utils.py`
    - `vllm/model_executor/kernels/linear/mixed_precision/humming.py`
    - `vllm/model_executor/layers/quantization/humming.py`
    - `vllm/model_executor/layers/quantization/fp8.py`
    - `vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py`（保留 `VLLM_HUMMING_MOE_RESERVED_SMS`）
    - `vllm/model_executor/layers/fused_moe/activation.py`
    - `vllm/model_executor/layers/fused_moe/moe_permute_unpermute.py`
    - `vllm/model_executor/layers/fused_moe/moe_fused_mul_sum.py`（实测补齐新版 `num_valid_tokens` 签名 + `--device-ids` 修复）
    - `vllm/model_executor/layers/fused_moe/oracle/fp8.py`
    - `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py`

### 1.2 集群部署树与运行环境（Cluster 2 全部 8 节点已同步）
为保护原有 `humming 0.1.6` 基线部署树（`kc1_glm_p16_p10bubbleopt`），本次迁移独立打包为隔离部署树，已同步至 Cluster 2 全部 8 台节点（`28.12.25.175`, `28.12.25.81`, `28.12.128.166`, `28.12.131.87`, `28.12.25.88`, `28.12.130.121`, `28.12.129.189`, `28.12.24.101`）：

- **代码部署树**：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10_hk0118`（与 `/dockerdata/wt-ukv-glm51/vllm` 逐字节一致）
- **C++/CUDA 扩展目录**：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10_hk0118_ext`（软链指向 `kc1_glm_p16_p10bubbleopt_ext`，`torch 2.11.0+cu130` ABI 完全兼容，零重编）
- **Python 环境**：`/dockerdata/ukv3m/venv_hk0118/bin/python`（`torch 2.11.0+cu130`、`humming 0.1.18`）
- **环境与启动脚本**（位于 `/dockerdata/ukv3m/agentx_repro/scripts3m/`，8 节点同步）：
  - Pair 配置：`pair_h{1,2,3,4}_hk0118.env`
  - 基础配置：`common_mtp_burst_glm51_hum_p16_p10_hk0118.env`
  - `r = 0.4` 4P4D 配置 & 启动脚本：`common_mtp_burst_glm51_hum_p16_p10_hk0118_4p4d_nixlspec_8nic_wm05.env`、`launch_4p4d_glm51_p10_hk0118_p128.sh`
  - `r = 0.6` 4P4D 配置 & 启动脚本：`common_mtp_burst_glm51_hum_p16_p10_hk0118_r60_4p4d_nixlspec_8nic_wm05.env`、`launch_4p4d_glm51_p10_hk0118_r60_p128.sh`

### 1.3 实验日志与结果归档目录
- **门禁三 `1P1D` 冒烟归档**：`28.12.128.166:/dockerdata/ukv3m/agentx_repro/runs4p4d/gate3_glm51_ukv_p10_hk0118_smoke_20261120/`
- **门禁四 `4P4D P128`（`r = 0.4`）归档**：`28.12.25.175:/dockerdata/ukv3m/agentx_repro/runs4p4d/ukv_4p4d_glm51_p16_p10_hk0118_wm05_8nic_p128_20261120/`
- **门禁四 `4P4D P128`（`r = 0.6`）归档**：`28.12.25.175:/dockerdata/ukv3m/agentx_repro/runs4p4d/ukv_4p4d_glm51_p16_p10_hk0118_r60_wm05_8nic_p128_20261121/`

---

## 2. 迁移验收门禁（门禁一至门禁三）结果

1. **门禁一（导入与扩展 ABI 检查）**：在 `venv_hk0118` 下成功导入 `humming == 0.1.18`、`unified_kv_peer_fetch`、`unified_kv_lru`、`unified_kv_detect` 与全部新版 `Fp8MoeBackend.HUMMING` / `HummingIndexedExperts` 符号（`PASS`）。
2. **门禁二（GLM-5.1 Layer 3 真实 FP8 权重数值对拍）**：加载 `GLM-5.1-FP8` 第 3 层全部 256 个专家真实 safetensors 分片（TP4 分片维度 `H=6144, I_shard=512, topk=8`），对比 `HummingIndexedExperts`（`0.1.18`）与 FP32/BF16 反量化参考实现（`PASS`）：

| Batch `M` | 余弦相似度 (`cos`) | 相对 L2 误差 (`rel_l2`) | 最大绝对误差 (`max_abs`) | `NaN / Inf` |
| :---: | :---: | :---: | :---: | :---: |
| `1` | `0.999087` | `0.04276` | `0.00830` | `False` |
| `8` | `0.999050` | `0.04358` | `0.01953` | `False` |
| `32` | `0.999152` | `0.04117` | `0.01669` | `False` |
| `256` | `0.999166` | `0.04083` | `0.02362` | `False` |
| `1024` | `0.999158` | `0.04104` | `0.02930` | `False` |

3. **门禁三（`1P1D PP2×TP4` 端到端 `smoke_3m.py`，`h2` 双机）**：
   - P 侧打印 `Using indexed gemm for humming moe` 与 `Humming MoE grids use 74 of 78 SMs (VLLM_HUMMING_MOE_RESERVED_SMS=4)`；
   - D 侧打印 `Using indexed gemm for humming moe` 与 `Humming MoE grids use 77 of 78 SMs (VLLM_HUMMING_MOE_RESERVED_SMS=1)`；
   - `smoke.json` 全项精确命中：`short_fact="巴黎"`、`long_recall`（`9,749 tok`）两次均为 `"棕色"`、`store_hit`（`23,389 tok` 重置后命中 `23,360`）两次均为 `"灰色"`，**`failures: []`**（`PASS`）。

---

## 3. `4P4D · GLM-5.1 · P128` 全线端到端压测总表

所有实验均遵循 [`BASELINE_NIXL_SPEC_glm51_20261120.md`](BASELINE_NIXL_SPEC_glm51_20261120.md) 公共口径：`GLM-5.1-FP8`（`202,752 / 200,000`）、`MTP k=2`、`--moe-backend humming`（Indexed, `EP=0`）、D 端 `--watermark 0.05`、`8-NIC × 4 池 × 450 GB = 1800 GB`（`STORE_LEASE_TTL=60000`）、AgentX `P128`（`1800s + 600s` + `--burst-phase-starts`）。

| 指标维度 | 统计窗口 | **Baseline 2** `A8m · u93 · hk0.1.18` | **UKV `p9hostopt`** `r=0.4 · u90/92 · hk0.1.6` | **UKV `p10 + hk0.1.18`** `r=0.4 · u90/90`（本次） | **UKV `p10 + hk0.1.18`** `r=0.6 · u90/90`（本次） | **HiSparse `A8p2`** `u93 · host256G · hk0.1.18` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **后半稳态输出吞吐 — 窗口重叠（`tok/s`）** | `[900, 1800)s` | `1,141.2` | `1,398.4` | **`1,426.8`** | `1,410.1` | **`1,986.5`** |
| **4D 引擎生成吞吐积分（`tok/s`）** | `[900, 1800)s` | `1,140.7` | `1,383.1` | **`1,421.9`** | `1,410.3` | `1,909.1` |
| **稳态发压输出吞吐（`tok/s`）** | `[300, 1800)s` | `1,204.8` | `1,364.6` | **`1,398.7`** | `1,390.4` | `2,016.3` |
| **全发压窗输出吞吐（`tok/s`）** | `[0, 1800)s` | `1,158.8` | `1,297.2` | `1,318.9` | **`1,325.7`** | `1,934.9` |
| **AIPerf 全窗输出吞吐（含 grace）** | `0–2400s` | `904.3` | `1,037.8` | `1,046.8` | **`1,052.6`** | `1,530.1` |
| **后半稳态完成请求 / QPS（`req/s`）** | `[900, 1800)s` | `1,090` / `1.21` | `1,395` / `1.55` | `1,426` / `1.58` | `1,423` / `1.58` | `1,871` / `2.08` |
| **全窗完成 / 错误** | `0–2400s` | `2,412 / 0` | `2,886 / 1` | **`2,908 / 0`** | **`2,918 / 0`** | `4,246 / 0` |
| **TTFT 均 / p50 / p90 / p99（`s`）** | `[900, 1800)s` | `98.47 / 83.11 / 188.93 / 294.56` | `45.88 / 44.80 / 57.71 / 72.01` | `48.55 / 47.13 / 59.74 / 102.58` | `47.71 / 46.64 / 60.66 / 76.41` | `8.59 / 6.06 / 18.92 / 35.43` |
| **ITL 均 / p50 / p90 / p99（`ms`）** | `[900, 1800)s` | `12.42 / 12.59 / 15.19 / 17.56` | `33.13 / 32.62 / 39.40 / 48.72` | **`27.95 / 27.32 / 33.59 / 42.89`** | `29.49 / 28.87 / 35.87 / 45.48` | `36.64 / 36.70 / 42.77 / 47.56` |
| **稳态 4D 活跃并发 `D_run`（合计 / 单 D）** | `[900, 1800)s` | `13.7` (`3.4/D`) | `42.3` (`10.6/D`) | `37.1` (`9.3/D`) | `38.8` (`9.7/D`) | `65.9` (`16.5/D`) |
| **稳态 4D 排队 `D_wait`（合计均值）** | `[900, 1800)s` | `12.4` | `4.5` | `4.14` | `6.07` | `1.0` |
| **稳态 D GPU KV 水位（均 / 峰）** | `[900, 1800)s` | `53.1% / 100.0%` | `47.7% / 77.9%` | `48.4% / 95.0%` | **`64.9% / 95.2%`** | `71.7% / 94.7%` (+Host `25.6%`) |
| **稳态 P GPU KV 水位（均 / 峰）** | `[900, 1800)s` | `77.9% / 100.0%` | `94.1% / 100.0%` | `93.1% / 100.0%` | `92.3% / 100.0%` | `28.0% / 99.4%` |
| **稳态 4P 排队 `P_wait`（合计均值）** | `[900, 1800)s` | `96.0` | `53.3` | `57.0` | `50.6` | `7.6` |
| **D / P 端抢占数** | `[900, 1800)s` | `1 / 0` | `0 / 0` | `0 / 2` | `0 / 3` | `0 / 0` |

> 注：两轮本次压测均确认 `LEASE_EXPIRED = 0`、`nixl_xfer_failures = 0`、`p_expired = 0`，全部 4 对 `smoke_3m.py` 均 `failures = []`，MTP 接受长度稳定在 `2.46–2.56`。

---

## 4. `[900, 1800)s` 逐对遥测明细

### 4.1 UKV `p10 + hk0.1.18`（`UNIFIED_KV_RESIDENT_PAGE_RATIO = 0.4`）

| Pair | D 生成吞吐 | D `Run` / `Wait` | D GPU KV 均 / 峰 | P 实算吞吐 | P `Run` / `Wait` | P GPU KV 均 / 峰 | P 外部复用率 | MTP 接受长 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `h1` (`25.175+25.81`) | `334.3 tok/s` | `8.29 / 1.00` | `47.5% / 82.8%` | `1,645.9 tok/s` | `2.61 / 14.01` | `93.5% / 100.0%` | `94.5%` | `2.501` |
| `h2` (`128.166+131.87`) | `454.6 tok/s` | `12.68 / 0.89` | `62.4% / 95.0%` | `1,546.0 tok/s` | `2.26 / 13.28` | `93.9% / 100.0%` | `94.5%` | `2.555` |
| `h3` (`25.88+130.121`) | `272.3 tok/s` | `6.86 / 1.07` | `35.8% / 70.7%` | `2,244.2 tok/s` | `2.97 / 15.42` | `91.5% / 100.0%` | `93.4%` | `2.460` |
| `h4` (`129.189+24.101`) | `360.7 tok/s` | `9.29 / 1.18` | `48.0% / 84.9%` | `1,526.4 tok/s` | `2.72 / 14.25` | `93.5% / 100.0%` | `94.7%` | `2.550` |

### 4.2 UKV `p10 + hk0.1.18`（`UNIFIED_KV_RESIDENT_PAGE_RATIO = 0.6`）

| Pair | D 生成吞吐 | D `Run` / `Wait` | D GPU KV 均 / 峰 | P 实算吞吐 | P `Run` / `Wait` | P GPU KV 均 / 峰 | P 外部复用率 | MTP 接受长 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `h1` (`25.175+25.81`) | `329.2 tok/s` | `8.49 / 1.19` | `58.1% / 94.4%` | `1,800.7 tok/s` | `3.02 / 12.41` | `90.6% / 100.0%` | `94.5%` | `2.496` |
| `h2` (`128.166+131.87`) | `365.2 tok/s` | `9.85 / 2.04` | `72.9% / 95.2%` | `1,830.9 tok/s` | `2.52 / 12.18` | `92.1% / 100.0%` | `94.0%` | `2.516` |
| `h3` (`25.88+130.121`) | `317.3 tok/s` | `8.78 / 1.26` | `57.7% / 94.9%` | `1,456.2 tok/s` | `3.20 / 13.00` | `93.4% / 99.8%` | `94.9%` | `2.485` |
| `h4` (`129.189+24.101`) | `398.6 tok/s` | `11.66 / 1.58` | `71.0% / 95.0%` | `1,742.5 tok/s` | `3.08 / 13.02` | `93.1% / 100.0%` | `93.8%` | `2.476` |

---

## 5. 机理剖析与工程结论

1. **算子迁移与 P10 解码优化的真实收益体现为 ITL `−15.6%`**：
   - 升级 `humming 0.1.18`（含新版 `moe_fused_mul_sum`）并叠加 P10 解码气泡优化后，UKV 单步解码延迟显著下探至 `27.95 ms`（较 `0.1.6` 下降 `−15.6%`，较 HiSparse 低 `−23.7%`），证明算子与解码路径本身高度健康。
2. **为何 `r = 0.4 → 0.6` 无法换取更高吞吐**：
   - 在纯 HBM 守恒池中，每条活跃请求的总 KV 体积固定，提高 \(r\) 只是将 `20%` 的页从 P 端搬到 D 端，并不增加系统总物理 KV 槽位。
   - 实测在 `r = 0.6` 下，全部 4 台 D 端的 KV 峰值均撞上 `95%` watermark（`94.4%–95.2%`），`4D D_wait` 扩大 `+46.6%`（`4.14 → 6.07`），D 端准入反压回传并叠加 P 端活跃 Prefill 缓冲，导致 P 端均值仍停留在 `92.3%`（峰 `100%`）。同时每条请求交接热页体积增大 `1.5×` 与并发微增叠加，使 ITL 从 `27.95 ms` 抬升至 `29.49 ms`（`+5.5%`）。
3. **后续方向**：
   - 在纯 GPU 守恒池配置下，推荐维持 **`UNIFIED_KV_RESIDENT_PAGE_RATIO = 0.4`**（吞吐持平且 ITL 最优，且 `kc1_glm_p16_p10_hk0118` + `venv_hk0118` 作为后续默认 UKV 基线）。
   - 若要将 GLM-5.1 的 UKV 吞吐从 `~1,420 tok/s` 推向并超越 HiSparse（`1,986.5 tok/s`），必须打破纯 HBM 守恒上限，将未压缩 MLA 的冷页（或 P 端钉扎页）下沉至 Host DRAM，从根本上解除 P/D 显存容量耦合。
