# DeepSeek-V3.2 16 卡门控验证与 128 卡并行 4P4D AgentX 压测报告：UKV (`NVLS v3 CTA=4`) vs HiSparse (`A8dp8`)

> **日期**：2026-11-24  
> **模型权重**：`/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6`（`DeepseekV32ForCausalLM`, 61L, FP8 `[128,128]` block-scale, `max_position_embeddings=163840`, No-MTP, Humming MoE）  
> **压测集群**：128 × H20-3e NV18 GPU（两套同构 64 卡 `4P4D` 集群并行执行）：  
> - **Cluster 2（`h1..h4`, 64 卡）— UKV NVLS v3 `CTA=4`**（`P = PP2×(DP4+EP4)`, `D = PP2×TP4`, `PP 31,30`, `r=0.20`）  
>   - `P192`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/dsv32_ukv_nvls_v3_cta4_3130_p192_20261124`  
>   - `P256`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/dsv32_ukv_nvls_v3_cta4_3130_p256_20261124`  
> - **Cluster 1（`g1..g4`, 64 卡）— HiSparse `A8dp8`**（`P = 4×(PP1×DP8+EP8)`, `D = 4×(PP1×TP8 + 256 GiB Host Pool)`, `nostore D`, `NIXL`）  
>   - `P192` & `P256`：`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs12n/dsv32_hisparse_4p4d_A8dp8_nomtp_p192_p256_20261124`

---

## 1. 核心结论（Executive Summary）

1. **零内核代码改动无缝迁移至 DeepSeek-V3.2**：
   - DeepSeek-V3.2 与 GLM-5.1 共享相同的 `fp8_ds_mla`（656 B/token）主 KV 布局、`index_head_dim=128 / index_topk=2048` 稀疏索引器与 `[128,128]` 块 FP8 MoE。仅调整脚本中的层切分（`31,30`）、上下文上限（`163840 / 160000`）、`--tokenizer-mode deepseek_v32` 与 `--reasoning-parser deepseek_v3`，现有 **UKV Route 2 NVLS v3 (`CTA=4`)** 与 **HiSparse `A8dp8`** 双栈均一次通过 16 卡 1P1D 门控验证。
2. **128 卡 `4P4D` AgentX 正式压测：UKV (`NVLS v3 CTA=4`) 在 `P192` 和 `P256` 上全面碾压 HiSparse (`A8dp8`)**：
   - **`P192`**（同口径 `prof-rel [900, 1800)s`）：
     - **服务端 4D 稳态输出**：UKV **`2,299.8 tok/s`**（峰值 `2,556.8`） vs HiSparse `2,114.9 tok/s`（**`+8.7%`**；全程 `[0,1800)s` 为 `2,284.3` vs `2,052.0`，**`+11.3%`**）；
     - **客户端稳态完成输出**：UKV **`2,280.4 tok/s`**（`2,667` reqs，重叠估算 **`2,405.6 tok/s`**） vs HiSparse `1,948.1 tok/s`（`2,462` reqs，重叠 `2,085.4`）→ **`+17.1%`**（AIPerf 全程 **`1,800.8` vs `1,588.0 tok/s`，`+13.4%`**）；
     - **稳态客户端 ITL**：UKV **`46.83 ms` avg / `46.65 ms` p50** vs HiSparse `68.37 ms` avg / `70.35 ms` p50 → **狂降 `-21.54 ms`（`-31.5%`）**；
     - **Warmup 耗时**：UKV **`596.9 s`** vs HiSparse `694.2 s`（**`-14.0%`**）。
   - **`P256`**（同口径 `prof-rel [900, 1800)s`）：
     - **服务端 4D 稳态输出**：UKV **`2,580.6 tok/s`**（峰值 **`2,887.2`**） vs HiSparse `2,240.3 tok/s`（**`+15.2%`**；全程 `[0,1800)s` 为 `2,522.0` vs `2,144.5`，**`+17.6%`**）；
     - **客户端稳态完成输出**：UKV **`2,401.0 tok/s`**（`2,992` reqs，重叠估算 **`2,500.5 tok/s`**） vs HiSparse `2,057.7 tok/s`（`2,698` reqs，重叠 `2,196.8`）→ **`+16.7%`**（AIPerf 全程 **`1,923.2` vs `1,693.5 tok/s`，`+13.6%`**）；
     - **稳态客户端 ITL**：UKV **`55.57 ms` avg / `55.78 ms` p50** vs HiSparse `80.01 ms` avg / `80.05 ms` p50 → **狂降 `-24.44 ms`（`-30.5%`）**；
     - **Warmup 耗时**：UKV **`803.5 s`** vs HiSparse `953.2 s`（**`-15.7%`**）。
3. **显存裕度与扩展性**：
   - 在 `P256` 下，UKV 的稳态 `D_kv` 均值仅 **`65.3%`**（`≥90%` 仅占 `1.7%`）、`P_kv` 仅 `45.2%`、**`0` 抢占**，相比 GLM-5.1（78L, `P256` 时 `D_kv = 90.2%` 顶墙）仍有大量 KV 显存裕度，完全有空间继续冲击 **`P320 / P384`** 更高并发档位。

---

## 2. 集群准备与 16 卡 1P1D 门控验证

### 2.1 16 节点权重树状分发
- 初始权重（643 GiB, 163 `.safetensors`）位于 `28.12.128.166` 与 `28.12.25.81`。
- 使用 `/dockerdata/ukv3m/agentx_repro/scripts3m/sync_dsv32_weights.sh`（8 流并发 `tar`-over-`ssh` `aes128-gcm`）：
  - Cluster 2：`2 → 4 → 8` 树状两波分发完成（每波 ~`226 s`，合计 `7.7 min`）；
  - Cluster 1：待前序 GLM-5.1 任务自然退出后，由 Cluster 2 8 节点 → Cluster 1 8 节点 `8 → 8` 单跳并行同步完成（`346–377 s`），全部 16/16 节点校验 `163/163` safetensors 完整就绪。

### 2.2 16 卡 1P1D 门控实测

#### (A) UKV NVLS v3 (`CTA=4`, `PP 31,30`, `r=0.20`, `72K Fixed-BS`)
- **节点**：`28.12.128.166 + 28.12.25.81`；脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_dsv32_1p1d.py`
- **产物**：`/dockerdata/ukv3m/agentx_repro/runs4p4d/dsv32_1p1d_gate_20261124/dsv32_ukv_nvls_v3_cta4_gate/summary.json`
- **容量与精度**：4-DP 握手 QA（`19 * 27 = 513`）`4/4` 全部通过；单卡可用 KV：`P = 32.4–35.4 GiB`（`~1.41M tok`），`D = 37.1–43.5 GiB`（`1.62M tok`）。

| `bs` (`72K` prompt) | 服务端输出 (`tok/s`) | ITL 均值 (`ms`) | ITL p50 / p90 / p99 (`ms`) | `D_kv` | `P_kv` 均值 | 抢占 / 错误 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bs=8`** | `357.9` | **`22.35`** | `22.34 / 22.70 / 23.54` | `13.8%` | `8.1%` | `0 / 0` |
| **`bs=16`** | `549.9` | **`29.10`** | `29.12 / 29.57 / 30.32` | `27.3%` | `16.3%` | `0 / 0` |
| **`bs=24`** | `692.8` | **`34.64`** | `34.70 / 35.27 / 36.23` | `40.7%` | `24.4%` | `0 / 0` |
| **`bs=32`** | `781.4` | **`40.95`** | `40.96 / 41.90 / 42.92` | `54.2%` | `32.5%` | `0 / 0` |

> 相比 GLM-5.1（78L `NVLS v3 CTA=4`: `bs=8/16/24/32` 为 `26.38 / 33.15 / 38.73 / 45.01 ms`），DeepSeek-V3.2（61L）单步解码整体快 **`~4.0 ms`**。

#### (B) HiSparse `A2dp8`（16 卡 `PP1×DP8+EP8 → PP1×TP8 + 256 GiB Host Pool`）
- **节点**：`28.12.25.88 + 28.12.130.121`；D 端 `Available KV = 44.98 GiB`（`88,490` GPU blocks + `107,202` host blocks）。
- `smoke_3m.py` 三项全通过（`failures: []`）：`short_fact`（`巴黎`, `0.23 s`）、`long_recall` 9K（`棕色`, `4.66 s → 0.27 s`, 本地 prefix 命中 `8,960` tok）、`store_hit` 21.8K（`灰色`, `11.47 s → 0.62 s`, Mooncake Store 外部命中 `21,760` tok）。

---

## 3. 128 卡 `4P4D` AgentX 实验脚本与核心配置

- **统一压测负载**：AIPerf `inferencex-agentx-mvp`，数据集 `semianalysisai/cc-traces-weka-062126-256k`，`--max-context-length 160000`，`--benchmark-duration 1800.0`，`--benchmark-grace-period 600.0`，`--random-seed 42`，`--tokenizer deepseek-ai/DeepSeek-V3.2`（`HF_HUB_OFFLINE=1`），`--no-mtp`，`--moe-backend humming`，`--kv-cache-dtype fp8_ds_mla`，`--max-model-len 163840`，`--tokenizer-mode deepseek_v32`，`--reasoning-parser deepseek_v3`。
- **UKV NVLS v3 `CTA=4` 启动命令**（Cluster 2 `h1..h4`）：
  - 脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_dsv32_dp4.py`
  ```bash
  COMMON_ARGS="--pp-partition 31,30 --ratio 0.20 --p-util 0.94 --d-util 0.90 --p-chunk 4096 \
    --no-mtp --c4a-permute 1 --ws-mult 2 --warm-read-chunk 2048 --warm-max-inflight 2 \
    --hg18-decode-opts 1 --max-new-reqs-per-decode-step 2 \
    --decode-token-soft-cap 3200000 --dp-kv-token-soft-cap 1150000 --handoff-inflight-soft-cap 10 \
    --duration 1800 --grace 600 --nvls --persistent-ctas 4 --smcut-reserve 4 --smcut-cublas-factor 1"
  ```
- **HiSparse `A8dp8` 启动命令**（Cluster 1 `g1..g4`, head `28.12.27.89`）：
  - 脚本：`/dockerdata/ukv3m/agentx_repro/experiments/dsv32_hisparse_4p4d_dp8ep8_20261124/run_dsv32_hisparse_4p4d_a8dp8_nomtp.sh`
  - 关键配置：`MAIN_P_GPU_MEM_UTIL=0.95`, `MAIN_D_GPU_MEM_UTIL=0.93`, `MAIN_D_HISPARSE=1`, `MAIN_D_HISPARSE_GIB=256`, `MAIN_D_WATERMARK=0.05`, `MAIN_D_STORE_ROLE=none`, `MAIN_MAX_BATCHED_TOKENS=4096`, `MAIN_D_MAX_BATCHED_TOKENS=2048`, `AGX_STORE_SHARD_POOL="450 GB"`（4 个 P 节点各 450 GB 池，与 UKV 4×450 GB 严格同口径）。

---

## 4. DeepSeek-V3.2 64 卡 `4P4D` AgentX 完整对比表

### 4.1 稳态窗口 `prof-rel [900, 1800)s` 与全程指标对标

| 系统 / 档位 | Warmup (`s`) | 服务端 4D 稳态 `[900,1800)s` (`tok/s`) *(peak)* | 服务端 4D `[0,1800)s` (`tok/s`) | 客户端稳态完成 (`tok/s` / reqs) | 客户端稳态重叠 (`tok/s`) | AIPerf 全程 (`tok/s` / reqs / err) | 稳态 `D_run` (`D_wait`) | 稳态 ITL 均 / p50 / p90 (`ms`) | 稳态 TTFT 均 / p50 / p90 (`s`) | 稳态 `D_kv` (`≥90%`占) / `P_kv` | 抢占 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UKV NVLS v3 CTA=4 `P192`** | **`596.9`** | **`2,299.8`** (`2,556.8`) | **`2,284.3`** | **`2,280.4`** (`2,667`) | **`2,405.6`** | **`1,800.8`** (`5,588` / `1`) | **`101.2`** (`4.2`) | **`46.83 / 46.65 / 52.83`** | `14.06 / 11.57 / 24.42` | **`47.8%`** (`0.0%`) / `31.4%` | `0` |
| HiSparse `A8dp8` `P192` | `694.2` | `2,114.9` | `2,052.0` | `1,948.1` (`2,462`) | `2,085.4` | `1,588.0` (`5,299` / `1`) | `144.8` (`0.9`) | `68.37 / 70.35 / 74.45` | **`11.04 / 6.96 / 23.33`** | `61.0%` / `4.7%` | `0` |
| **UKV vs HiSparse (`P192`)** | **`-14.0%`** | **`+8.7%`** | **`+11.3%`** | **`+17.1%`** | **`+15.4%`** | **`+13.4%`** | **`-30.1%`** | **`-21.54 ms (-31.5%)`** | `+3.02 s` avg | **`-13.2 pp`** | `0` |
| **UKV NVLS v3 CTA=4 `P256`** | **`803.5`** | **`2,580.6`** (`2,887.2`) | **`2,522.0`** | **`2,401.0`** (`2,992`) | **`2,500.5`** | **`1,923.2`** (`6,321` / `5`) | **`137.3`** (`7.0`) | **`55.57 / 55.78 / 63.89`** | `22.64 / 14.85 / 50.65` | **`65.3%`** (`1.7%`) / `45.2%` | `0` |
| HiSparse `A8dp8` `P256` | `953.2` | `2,240.3` | `2,144.5` | `2,057.7` (`2,698`) | `2,196.8` | `1,693.5` (`5,770` / `2`) | `179.4` (`1.2`) | `80.01 / 80.05 / 84.61` | **`17.17 / 8.95 / 40.60`** | `77.7%` / `8.0%` | `0` |
| **UKV vs HiSparse (`P256`)** | **`-15.7%`** | **`+15.2%`** | **`+17.6%`** | **`+16.7%`** | **`+13.8%`** | **`+13.6%`** | **`-23.5%`** | **`-24.44 ms (-30.5%)`** | `+5.47 s` avg | **`-12.4 pp`** | `0` |

> *注 1*：AIPerf 全程（含 warmup+profiling+grace）延迟参考：  
> - UKV `P192`: `TTFT p50/avg = 13.12 / 19.26 s`, `ITL p50/avg = 44.90 / 44.64 ms`  
> - HiSparse `P192`: `TTFT p50/avg = 7.94 / 14.31 s`, `ITL p50/avg = 62.87 / 62.68 ms`  
> - UKV `P256`: `TTFT p50/avg = 16.79 / 26.47 s`, `ITL p50/avg = 53.97 / 53.23 ms`  
> - HiSparse `P256`: `TTFT p50/avg = 10.08 / 19.78 s`, `ITL p50/avg = 78.32 / 75.84 ms`  
> *注 2*：错误明细（均在 `<0.08%` 量级）：HiSparse `P192/P256` 分别有 `1/2` 条 `InvalidInferenceResultError`（空内容响应）；UKV `P192` 有 `1` 条 `InvalidInferenceResultError`，`P256` 有 `1` 条 `InvalidInferenceResultError` + `3` 条 `ConnectionResetError(104)` + `1` 条 HTTP `500`。两系统全程均 `0` 抢占。

---

## 5. 关键机制分析与 GLM-5.1 横向印证

1. **为什么 UKV NVLS v3 在 DeepSeek-V3.2 上比 GLM-5.1 展现出更大的领先优势？**
   - 在 GLM-5.1（78L, 200K）上，UKV `P192/P256` 的稳态 `D_kv` 已接近 `82–90%` 软上限；而在 DeepSeek-V3.2（61L, 160K）上，层数少 `22%` 且单卡 KV 可达 `1.62M tok`，`P192/P256` 下 UKV 的 `D_kv` 仅 **`47.8% / 65.3%`**，彻底摆脱显存背压，将 NVLS 组播 + 单图全层解码的速度优势 100% 释放为系统吞吐。
   - 相比 HiSparse `A8dp8`（解码期按需通过 PCIe 从 Host DRAM 拉取冷页，随着 `D_run` 升至 `145–179`，ITL 被拖累至 `68.4–80.0 ms`），UKV 直接利用机内 NVLink 4.0 + Hopper NVLS 硬件组播（`~450 GB/s` TX，4 路 TP 折叠为 `1×`），将稳态 ITL 压低 **`~31%`**（`46.8 / 55.6 ms`）。
   - 根据 Little's Law，单流解码快 `44–46%` 使请求更快释放，UKV 仅用 **`101.2 / 137.3` 条活跃解码并发**（比 HiSparse 少 `24–30%`）就打出了 **`+8.7% ~ +17.6%`** 更高的总输出吞吐。
2. **TTFT 细微差异的原因**：
   - HiSparse `A8dp8` 在 P 端采用 `PP1×DP8+EP8`（无跨机 PP 切分），且 `P` 端无需保留冷 KV 池（`P_kv` 仅 `4.7%–8.0%`），因此在 `P192/P256` 上稳态 TTFT p50 较 UKV 略低 `~4.6–5.9 s`（`6.96 / 8.95 s` vs `11.57 / 14.85 s`）。
   - 但由于 UKV 的 NVLS 组播已将 P 端 `SMCUT` 压缩到仅 4 个 SM，UKV 的 Warmup 反而比 HiSparse 快 **`14%–16%`**（`597 / 804 s` vs `694 / 953 s`），说明全链路中更快的 D 端释放速率显著加快了多轮 Agent 任务的轮次周转，最终在整机请求吞吐与输出吞吐上全面领先。
3. **下一步建议**：
   - 当前 DeepSeek-V3.2 UKV 在 `P256` 下 `D_kv` 仅 `65.3%`、`P_kv` 仅 `45.2%`、稳态 ITL 仅 `55.6 ms`（仍远低于 HiSparse `P192` 的 `68.4 ms`），如果希望继续探明 64 卡 `4P4D` 的极限吞吐，下一步可直接加测 **`P320 / P384`**（预期 UKV 服务端稳态吞吐有望突破 **`2,750–2,900+ tok/s`**）。
