# GLM-5.1-FP8 统一 NIXL 实验配置与启动规范（Baseline 1/2/3 · HiSparse · UKV `p10bubbleopt`）

生成日期：2026-11-20（更新：2026-11-20 晚，将 **Baseline 3 / UKV 默认代码树与源码索引统一切换至 Git Worktree `/dockerdata/wt-ukv-glm51` 分支 `ukv-glm51-adapt`**（`HEAD: 42ad134263` + 工作区 P7/P9/P10 改动，对应集群部署树 `trees/kc1_glm_p16_p10bubbleopt` + `_ext`）；补充同日 64 卡 `4P4D P128` 三线实测归档与 `A8p2` `BLHNC` / `humming 0.1.6 vs 0.1.18` 实测约束；关联 `humming 0.1.18` 移植方案）  
验证实验归档：

- **4P4D `P128` 三线正面实测（2026-11-20）**：见 [`REPORT_glm51_4p4d_p128_hisparse_base2_ukv_20261120.md`](REPORT_glm51_4p4d_p128_hisparse_base2_ukv_20261120.md)
  - HiSparse `A8p2`（`Humming 0.1.18`, `u93`, `wm05`, `nostore`）：`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs12n/glm51_hisparse_4p4d_A8p2_humming_u93_wm05_nostore_p128_r2_20261120/`
  - Baseline 2 `A8m`（`Humming 0.1.18`, `u93`, `wm05`, `nostore`）：`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs12n/glm51_baseline2_4p4d_A8m_humming_u93_wm05_nostore_p128_20261120/`
  - UKV `p9hostopt`（`PP2×TP4`, `Humming 0.1.6`, `u90/92`, `wm05`, `8-NIC`）：`28.12.25.175:/dockerdata/ukv3m/agentx_repro/runs4p4d/ukv_4p4d_glm51_p16_p9hostopt_wm05_8nic_p128_r5_20261120/`
- HiSparse 1P1D（`TP8`, `DeepGEMM`, `MTP k=2`, `p32` 开/关）：`agentx_12node_20261103/data/main_formal/{summary,bn,steptime,smoke}_A2_glm_*_b_p32*.json`
- Baseline（`2P2D E`, `PP2×TP4`, `Humming FP8`, `MTP k=2`, `P128/P192`）：`28.12.25.81:/dockerdata/ukv3m/agentx_repro/runs12n/glm51_main_hum_2p2d_20261112/E2p2d_glm51_hum_b_p{128,192}`
- UKV `kc1_glm_p16_p9hostopt`（`2P2D`, `PP2×TP4`, `Humming FP8`, `MTP k=2`, `P128`）：`28.12.128.166:/dockerdata/ukv3m/agentx_repro/runs4p4d/ukv_2p2d_glm51_p16_p9hostopt_p128/`
- 关联分析与复现文档：[`REPORT_glm51_4p4d_p128_hisparse_base2_ukv_20261120.md`](REPORT_glm51_4p4d_p128_hisparse_base2_ukv_20261120.md) · [`PLAN_glm51_ukv_port_humming_0118_20261120.md`](PLAN_glm51_ukv_port_humming_0118_20261120.md) · [`REPORT_hisparse_glm51_adaptation.md`](REPORT_hisparse_glm51_adaptation.md) · [`PLAN_hisparse_dsv4_flash_1p1d.md`](PLAN_hisparse_dsv4_flash_1p1d.md) §11 · [`REPORT_glm51_ukv_kc1_adaptation_and_2p2d_20261112.md`](REPORT_glm51_ukv_kc1_adaptation_and_2p2d_20261112.md) · [`SUMMARY_glm51_ukv_p16_full_optimization_20261114.md`](SUMMARY_glm51_ukv_p16_full_optimization_20261114.md) · [`REPORT_glm51_ukv_p16_p3kvopt_20261114.md`](REPORT_glm51_ukv_p16_p3kvopt_20261114.md) §8–§10

---

## 0. 目的、实验线定义与已有验证基线

`GLM-5.1-FP8`（`GlmMoeDsaForCausalLM`，78 层全同构无压缩稀疏 MLA + 1 层 MTP，`index_topk=2048`，单 token 总 KV 约 `62 KB`，是 DeepSeek-V4-Pro 的一个数量级以上）是检验 **Host DRAM 卸载（HiSparse）** 与 **跨卡 NVLink 统一显存池（UKV）** 容量/带宽权衡的关键模型。为消除不同实验线间 MoE 后端（`Humming FP8` vs `DeepGEMM`，单差 2.6×）、`humming-kernels` 版本（`0.1.6` vs `0.1.18`）、交接协议（Mooncake P2P vs NIXL Pull）、D 端防抢占水位、Store 租约及并发统计窗口不一致带来的基线偏差，后续所有 GLM-5.1-FP8 实验统一遵循本规范（**统一使用 `NixlConnector` 拉取交接 + `MooncakeStoreConnector` 共享全局前缀池 + `STORE_LEASE_TTL=60000` + D 端 `--watermark 0.05`**）：

| 命名 | 简称 | 代码树 | 并行布局 | Runner | 核心定位 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Baseline 1** | `ab12_glm + NIXL` | `/dockerdata/vllm_main_ab12_glm` | `A` / `A8m`（`PP1 × TP8` 分机） | V2 | 原生 `main` 对照基线（含 FP8 Humming MoE 与 MTP `embed_tokens` 修复；不支持 `PP>1` NIXL） |
| **Baseline 2** | `PR #53592 + NIXL` | `/dockerdata/.vllm_hisparse/...` | `A` / `A8m`（`PP1 × TP8` 分机） | V2 | HiSparse 关档基线（开启 HiSparse 见 §1.3；内置 `humming 0.1.18` FP8 与 `deep_gemm`） |
| **Baseline 3** | `Non-UKV PP2×TP4 + NIXL` | `trees/kc1_glm_p16_p10bubbleopt` + `_ext`（源：`/dockerdata/wt-ukv-glm51` 分支 `ukv-glm51-adapt`，`UNIFIED_KV=0`） | `E` / `E8m`（`PP2 × TP4` 共置） | V1 | 原生非守恒 `PP2 × TP4` 消融基线（剥离并行布局与 UKV 守恒池贡献；与 UKV 共享同一代码树与 `41,37` 切分，D 端 `--watermark 0.05`） |
| **HiSparse** | `hisparse_pp_pull + NIXL` | `trees/hisparse_pp_pull`（基于 PR #53592） | `A2` / `A` / `A8p2` / `B8p2`（P `TP8` 或单机 `PP2×TP4`，D 单机 `TP8`） | V2 | 主机锁页池卸载对比线（`host_pool_gib=256`、`u=0.93`（备选 `0.95`）、`--watermark 0.05`、`nostore`，详见 §1.3） |
| **UKV (`p10bubbleopt`)** | `Unified KV GLM + NIXL` | `trees/kc1_glm_p16_p10bubbleopt` + `_ext`（源：Git Worktree `/dockerdata/wt-ukv-glm51`，分支 `ukv-glm51-adapt`，`HEAD: 42ad134263` + P7/P9/P10 工作区改动，`UNIFIED_KV=1`） | `2P2D` / `4P4D` / `5P3D`（`PP2 × TP4` 共置） | V1 | 统一内存池默认主线（`page=16` + `addressing=token`、`40%` 热页驻留 + 同机 Peer Fetch + `C4A_PERMUTE=1` + `41,37` 切分 + P9 宿主清零 + P10 BF16 分离预填充/双缓冲页表环/12 分区暂存 + `--watermark 0.05`，详见 §1.4） |

> **关键架构与版本提示**：
> 1. **为何 Baseline 3（`PP2 × TP4 + NIXL`）基于 `trees/kc1_glm_p16_p10bubbleopt`（`UNIFIED_KV=0`）而非 `vllm_main_ab12_glm`**：`/dockerdata/vllm_main_ab12_glm` 的 `NixlConnector` 不支持 `PP > 1`（历史 `E2p2d_glm51_hum_b` 走的是 `MooncakeConnector` P2P）；而 `/dockerdata/wt-ukv-glm51`（部署树 `kc1_glm_p16_p10bubbleopt`）具备完整的 PP-aware NIXL Pull（`pp_rank / pp_size / pp_layer_split`）与 PP-aware MooncakeStore，关闭 UKV 后即可作为严格同构的 `PP2 × TP4 + NIXL` 消融基线。
> 2. **MoE 后端与 `humming-kernels` 版本约束（2026-11-20 实测更新）**：
>    - `Humming FP8`（`W8A8 FP8 Indexed GEMM`，`EP=0`）相对 `DeepGEMM`（`EP=1`）在 GLM-5.1 上整机吞吐快 **`2.60×`**（`759 vs 292 tok/s`），**严禁跨 MoE 后端横向对比吞吐或 ITL**；
>    - **Baseline 2 & HiSparse（`.vllm_hisparse`）**：已于 2026-11-20 在 64 卡 `4P4D P128` 实测验证 `--moe-backend humming`（`humming 0.1.18`）100% 通过 `smoke_3m.py` 精度门禁与全量零错误压测；
>    - **UKV & Baseline 3（`/dockerdata/wt-ukv-glm51` / `trees/kc1_glm_p16_p10bubbleopt`）**：当前工作区仍使用旧版 `humming 0.1.6` 接入层，**在完成 [`PLAN_glm51_ukv_port_humming_0118_20261120.md`](PLAN_glm51_ukv_port_humming_0118_20261120.md) 移植前，必须使用 `/dockerdata/ukv3m/venv/bin/python`（`0.1.6`），严禁直接切换 `venv_hk0118`（`0.1.18`）**，否则长上下文精度会退化为 16K 复读循环。完成移植后全线统一收口至 `humming 0.1.18`。

### 0.1 已有实测基线汇总（供新实验验收对标）

#### 表 A：`1P1D TP8`（16 卡，`DeepGEMM`，`MTP k=2`，`u=0.93`，`p32`，`STORE_LEASE_TTL=60000`）

| 指标（统计窗 15–45 min） | **Baseline 2（HiSparse 关）** | **HiSparse 开（`host_pool_gib=256`）** | 开 vs 关差异 |
| :--- | ---: | ---: | ---: |
| 每卡权重 / GPU KV 显存 | `92.5 GiB` / `36.39 GiB` | `95.35 GiB` / `33.47 GiB`（+`255.9 GiB` Host） | 单请求 D 显存占比 `14.2% → 4.0%` |
| 单 D 容量（`202,752` 上限倍率） | `559K tok`（`2.76×`） | **`2,305K tok`（`11.37×`，+4.1×）** | 消除 D 端抢占（`3–4 → 0`） |
| 窗口输出吞吐（`tok/s`） | `229` | **`251 – 265`** | **`+9.6% ~ +15.7%`** |
| TTFT 均 / p90（`s`） | `75.9–77.4 / 118–119.5` | **`49.5–54.1 / 78.6–94.4`** | **`−30% ~ −35%`** |
| ITL 均值（`ms`） / D 在跑 | `21.1–21.4 ms` / `4.6` | **`31.5–34.2 ms` / `7.3–8.3`** | **`+47% ~ +62%`**（热缓冲命中 `94.0%–94.2%`，8 卡 H2D `10.1–10.6 GB/s`） |

#### 表 B：`2P2D PP2×TP4`（32 卡，`Humming FP8 0.1.6`，`MTP k=2`，`P128`，`1800s + 600s`）

| 指标 | 历史参考：`E2p2d_glm51_hum_b`<br>（`ab12_glm`, Mooncake P2P, 非守恒） | **UKV `p7grpopt`**<br>（`RATIO=0.40`, NIXL） | **UKV `p8r55`**<br>（`RATIO=0.55`, NIXL） | **UKV `p9hostopt`（主线）**<br>（`RATIO=0.40`, NIXL） |
| :--- | ---: | ---: | ---: | ---: |
| **固定窗 `[300, 1800)s` 输出（`tok/s`）** | `759` | `617.0` | `651.0` | **`673.0`**（原生 `88.7%`） |
| **固定窗 `[900, 2700)s` 输出（`tok/s`）** | `767` | `643.0` | `676.0` | **`694.0`**（原生 `90.5%`） |
| **全程输出吞吐（`tok/s`） / 完成数** | `619.77` / `1,593` | `521.65` / `1,433` | `526.07` / `1,427` | **`543.91` / `1,479`** |
| **TTFT p50（`s`）** | `158.4` | `170.53` | `172.23` | **`~170`**（E2E p90 `301.2 s`） |
| **ITL p50 / p90 / p99（`ms`）** | `25.28 / 35.41 / 49.27` | `36.48 / 45.30 / 61.02` | `40.55 / 51.19 / 121.10` | **`33.00 / 40.84 / 51.17`** |
| **D 侧稳态 KV 均值 / p90 / 错误数** | `83.8%` / — / `5` | `48.8% / 71.6%` / `0` | `71.4% / 95.8%` / `0` | **`49.3% / 69.8%` / `0`** |

> **集群文件同步现状提醒（2026-11-20 晚核验）**：
> - **GLM-5.1-FP8 权重（`704.23 GiB`）**：Cluster 1（`28.12.27.89` 组 8 节点）与 Cluster 2（`28.12.25.175` 组 8 节点）**全部 16 台节点均已同步就绪**；
> - **`trees/hisparse_pp_pull` & `.vllm_hisparse`**：全部 16 台节点已同步；
> - **`trees/kc1_glm_p16_p10bubbleopt`（对应 `/dockerdata/wt-ukv-glm51` 最新工作区）**：已同步至 `28.12.25.175` / `28.12.25.81` / `28.12.128.166` / `28.12.131.87`，Cluster 2 其余 4 台（`28.12.25.88` / `28.12.130.121` / `28.12.129.189` / `28.12.24.101`）与 Cluster 1 8 台运行前需从本机同步 `trees/kc1_glm_p16_p10bubbleopt{,_ext}`（其中 Cluster 2 全部 8 台已具备 `/dockerdata/ukv3m/venv`）。

---

## 1. 公共对齐参数与各实验线差异对照表

### 1.1 必须严格锁死的一致项（公共配置）

| 维度 | 参数 / 环境变量 | 统一取值 | 说明与防踩坑要点 |
| :--- | :--- | :--- | :--- |
| **模型权重与名称** | `MODEL_PATH` / `MAIN_SERVED_MODEL` / `MAIN_MODEL_KIND` | `/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db` / `glm-5.1` / `glm51` | 142 分片共 `704.23 GiB`，**必须使用 141 GB H20-3e**（96 GB H20 无法放下 TP8 KV 池）；务必显式导出 `MAIN_SERVED_MODEL=glm-5.1`，避免 `start_main.sh` 回退默认 `dsv4-flash` |
| **上下文上限** | 服务端 `--max-model-len` / AIPerf `--max-context-length` | 服务端 `202752` / 客户端 **`200000`** | `config.json` 硬上限 `202752`；客户端留 `~2.7K` 给 chat template 与重分词漂移。**走 `run_case_12n.py` 时不要导出 `MAIN_MAX_MODEL_LEN`**（否则会覆写客户端的 `200000` 为 `202752`） |
| **禁止滑窗保留** | `MAIN_RETENTION` / `MAIN_RETENTION_CLI` / `UKV_P_RETENTION_INTERVAL` | **`none` / `0` / `none`** | GLM-5.1 全为普通 MLA、无 SWA/Mamba 组，任何非零 `retention` 均会被 PR #53592 调度器拒绝启动；**务必确保 `MAIN_RETENTION_CLI=0`** |
| **MoE 后端与并行** | `MAIN_P_MOE` / `MAIN_D_MOE` / `MAIN_EP` | **主线对齐档：`humming` + `MAIN_EP=0`**（`VLLM_HUMMING_MOE_GEMM_TYPE=indexed`，`VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'`）<br>*备选对照档：`deep_gemm` + `MAIN_EP=1`* | 双边必须一致；同轮实验严禁混用 `humming 0.1.6` 与 `0.1.18`（推荐统一 `0.1.18`）；保留 `VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0` 避免 FlashInfer 缺失 cubin |
| **显存水位** | `MAIN_P_GPU_MEM_UTIL` / `MAIN_D_GPU_MEM_UTIL` | **Baseline 1/2/3 与 UKV 严格对齐：`0.90` / `0.90`**<br>HiSparse D：**`0.93`**（备选 `0.95`；P 保持 `0.90`） | 注：GLM-5.1 UKV 历史 `p9hostopt` 归档使用了 `P=0.915 / D=0.92`，严格公平对标时显式覆写为 `0.90 / 0.90`（见 §1.4） |
| **D 端防抢占水位** | `MAIN_D_WATERMARK` / `UKV_D_EXTRA_ARGS`（`--watermark`） | **`0.05`**（P 保持 `0.0`） | Baseline 1/2/3、HiSparse 与 UKV 统一对齐 `0.05`（准入上限 `95%`），防止 D 端触顶触发原生抢占或 HiSparse Eager 重算断崖 |
| **投机采样** | `MAIN_SPEC_METHOD` / `MAIN_SPEC_K` | `mtp`, **`k=2`**, `probabilistic`（备选低缓冲档 `k=1`） | 自动导出 `VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1`；历史全部 GLM-5.1 实验均用 `k=2`（接受长 `2.44–2.53`），仅当需压缩 HiSparse 热缓冲（`507 → 381 MiB/req`）时双边同步切 `k=1` |
| **注意力与 KV 类型** | `--kv-cache-dtype` / D `--attention-config` | `fp8_ds_mla` / **不指定 backend**（自动 `FLASHMLA_SPARSE`） | 严禁传入 DSv4 专用的 `FLASHMLA_SPARSE_DSV4`；块大小保持默认 `64`（UKV C4A/CSA 存储页设 `16`） |
| **解析器与代理** | `--reasoning-parser` / 代理思考注入 | `glm45`（需工具解析加 `--tool-call-parser glm47`）；**代理去掉 `--inject-thinking-high`** | GLM-5.1 `chat_template.jinja` 默认在 `<\|assistant\|>` 后开启 `<think>` |
| **批处理与序列数** | `P` / `D` `max_batched_tokens` & `max_num_seqs` | P: `8192` & `128`（`--enforce-eager`）<br>D: `2048` & `256`（UKV `128` 或 `256`） | D 端 CUDA Graph 模式与捕获桶见 §1.2 |
| **P→D 交接与前缀池** | `MAIN_PD_TRANSPORT` / `MAIN_D_STORE_ROLE` | `nixl`；P: `Multi[MooncakeStore(kv_both), Nixl(kv_producer)]`；D 推荐统一 `MAIN_D_STORE_ROLE=none`（见注） | 与 HiSparse、UKV 职责完全对称，消除水位门控下 Baseline D 端每步同步 `lookup_exists` RPC 风暴（如需测试原生抢占恢复可改回 `kv_consumer`） |
| **全局共享 Store 与租约** | `STORE_LEASE_TTL` / `AGX_STORE_POOL` / `AGX_STORE_DEVICES` | **`STORE_LEASE_TTL=60000`**（必设！）<br>32 卡：`8 NIC × 800 GB`（或 `700 GB`）<br>64 卡：`8 NIC × 4 池 × 450 GB`（`1800 GB`） | GLM-5.1 未压缩 KV 达 `62 KB/tok`，170K+ 前缀回读（`~11 GB/rank`）会击穿默认 `10 s` 租约报 `-707 LEASE_EXPIRED`，**必须设 `60000 ms`**；`STORE_DROP_CACHES=1` |
| **网络与哈希确定性** | RDMA / UCX / Hash | `8 × mlx5_bond_{1..8}`, `GID=3`, `PYTHONHASHSEED=0` | `UCX_IB_ROCE_REACHABILITY_MODE=all` |
| **压测数据集与统计口径** | AIPerf `inferencex-agentx-mvp` | `cc-traces-weka-062126-256k`（SHA256 `e39cd2ff...`，AIPerf 自动按 `200000` 过滤），`--tokenizer zai-org/GLM-5.1-FP8`，`1800s` 发压 + `600s` grace + `--burst-phase-starts` | 统一报 `[900, 1800)s`（主对标窗）、`[300, 1800)s`、全窗口 `0–2400s`（注：历史 GLM-5.1 UKV 报告另附 `[900, 2700)s` 参考窗） |

### 1.2 三套 Baseline 的环境与配置差异对照表

> **严禁混用警告**：
> - Baseline 1 必须使用 `/dockerdata/vllm_main_ab12_glm`（切勿用 DSv4 的 `vllm_main_ab12`，缺少 GLM FP8 Humming 补丁与 MTP `embed_tokens` 修复），且仅支持 `PP1 × TP8` NIXL；若与 `0.1.18` 组对标，须确保所选 Python 环境的 `humming-kernels` 版本一致。
> - Baseline 3 必须显式导出 `MAIN_EXTRA_ENV` 关闭全部 UKV 特性，否则会落回 UKV 守恒池模式；同时对齐 `VLLM_PP_LAYER_PARTITION=41,37` 消除 PP0/PP1 木桶短板。

| 适配项 | **Baseline 1：`ab12_glm + NIXL`**（`PP1×TP8`） | **Baseline 2：`PR #53592 + NIXL`**（`PP1×TP8`） | **Baseline 3：`Non-UKV PP2×TP4 + NIXL`**（`PP2×TP4`） |
| :--- | :--- | :--- | :--- |
| **布局与并行切分** | `RUN_LAYOUT=A`（`2P2D`）或 `A8m`（`4P4D`） | `RUN_LAYOUT=A` / `A8m` / `A2` | **`RUN_LAYOUT=E`（`2P2D`）或 `E8m`（`4P4D`）**（跨双机 `PP2×TP4` 共置：GPU `0-3` P、GPU `4-7` D） |
| `MAIN_TREE` | `/dockerdata/vllm_main_ab12_glm` | `/dockerdata/.vllm_hisparse/lib/python3.12/site-packages` | `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10bubbleopt`（对应 `/dockerdata/wt-ukv-glm51` 分支 `ukv-glm51-adapt`） |
| `MAIN_TREE_EXT` | *(不设)* | *(不设)* | `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10bubbleopt_ext` |
| `MAIN_PYTHON` / `MAIN_VLLM_PYTHON` | `/dockerdata/.vllm_main/bin/python`（注意 `humming 0.1.6`） | `/dockerdata/.vllm_hisparse/bin/python`（`humming 0.1.18`, cu130） | **`/dockerdata/ukv3m/venv/bin/python`**（`humming 0.1.6`；完成 `PLAN_glm51_ukv_port_humming_0118_20261120.md` 移植后再切 `/dockerdata/ukv3m/venv_hk0118/bin/python`） |
| `MAIN_HS_RUNTIME` | *(不设)* | `/dockerdata/hisparse_run`（`libstdc++`、`gcc-13` shim、`dg_cache`） | *(不设)* |
| `MAIN_RUNNER_V2` | `1`（V2 Model Runner） | `1`（V2 Model Runner） | **`0`（V1 Model Runner）** |
| `MAIN_HUMMING_GEMM_TYPE` | `indexed` | `indexed` | `indexed` |
| `MAIN_RETENTION` / `MAIN_RETENTION_CLI` | `none` / `0` | **`none` / `0`**（严禁设 `1`） | `none` / `0` |
| **D 端 CUDA Graph** | `FULL_DECODE_ONLY`，`[3,12,24,48,96,192,288,384,480,576,672,768]` | `FULL_DECODE_ONLY`，`[3,12,24,48,96,192,288,384,480,576,672,768]` | `FULL_AND_PIECEWISE`，`[3,6,9,12,15,18,21,24,30,36,42,48,60,72,84,96]`（高并发可扩展至 `192/288`），`MAIN_ESTIMATE_CUDAGRAPHS=1` |
| **专属开关 / 附加项** | `MAIN_D_WATERMARK=0.05` `MAIN_D_STORE_ROLE=none` | `MAIN_D_WATERMARK=0.05` `MAIN_D_STORE_ROLE=none`（开启 HiSparse 见 §1.3） | `MAIN_D_WATERMARK=0.05` `MAIN_D_STORE_ROLE=none` `MAIN_EXTRA_ENV="UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 VLLM_PP_LAYER_PARTITION=41,37 VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2"` `MAIN_D_EXTRA_ENV="VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1"` |

### 1.3 `HiSparse (wm=0.05 + nostore + u=0.93 + hisparse_pp_pull)` 标准实验参数规范

在 **Baseline 2（`PR #53592 + NIXL`）** 基础上开启 HiSparse 进行 GLM-5.1 横向对标时，统一使用全集群已同步的 `trees/hisparse_pp_pull` 覆盖树（包含 `BLHNC` 逐层 NIXL 注册补丁与 `PP2×TP4 P → TP8 D` 异构拉取支持）：

| 类别 | 参数 / 环境变量 | 标准取值 | 说明与实测核算依据（`REPORT_hisparse_glm51_adaptation.md` & `PLAN` §11） |
| :--- | :--- | :--- | :--- |
| **代码覆盖树** | `MAIN_TREE` | `/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull` | 仅覆盖 `nixl/{base_worker,pull_worker}.py` 与 `base.py`（模型无关），原生支持 GLM-5.1 的 `hisparse_per_layer` 158-region 对齐（79 Host MLA `41,984 B` + 79 GPU Indexer `8,448 B`） |
| **P / D 并行拓扑** | 32 卡 `2P2D` / 64 卡 `4P4D` / `5P3D` | P: `TP8`（`A`/`A8m`）或单机 `PP2×TP4`（`A8p2`/`B8p2`，缓解单 P `470K tok` 装箱短板）<br>D: 必须单机 `PP1 × TP8`（HiSparse 禁止 D 端 `PP>1`） | GLM-5.1 单台 `TP8` P 仅容 `470K` tokens（约 6 条 75K 请求）；64 卡推荐使用 `A8p2` / `B8p2` 让 P 跑单机 `PP2×TP4`（与 UKV P 容量对齐），同时 P 端**必须设置 `VLLM_PP_LAYER_PARTITION=41,37` 与 `VLLM_KV_CACHE_LAYOUT=BLHNC`**（因 GLM-5.1 无滑窗组，`PP=2` P 默认选 `LBNHC` 会导致 `_has_packed_cache=False` 引发与 HiSparse `BLHNC` D 的 NIXL `compat_hash` 失配） |
| **D 端显存水位** | `MAIN_D_GPU_MEM_UTIL` | **`0.93`**（备选 `0.95`；严格对齐对比时可设 `0.90`） | GLM-5.1 TP8 D 实测权重 `95.35 GiB`；`u=0.93` 下 GPU 共享池 `33.47 GiB`（`53,497` 块，每块 `672 KB`），叠加主机池后单 D 总容量 `2,304,977 tokens`（`11.37×` 202K）；P 保持 `0.90` |
| **启用开关与主机池** | `MAIN_D_HISPARSE` / `MAIN_D_HISPARSE_GIB` | `1` / **`256`** | `/dev/shm` 共享 mmap 锁页池实测 `255.9 GiB`（`82,850` 块，`5.30M` tokens）；启动前自动执行 `echo 1 > /proc/sys/vm/compact_memory` 防驱动 order-10 锁页失败 |
| **防抢占与去 Store** | `MAIN_D_WATERMARK` / `MAIN_D_STORE_ROLE` | **`0.05`** / **`none`** | 消除 HiSparse D 与 P 的 `@group` 异构失配导致的同步 `lookup_exists` RPC 风暴及抢占 Eager 重算断崖 |
| **热缓冲尺寸** | `device_buffer_size`（自动推导） | `None`（`MTP k=2` → `8,192` 行 / `507 MiB/req`；`MTP k=1` → `6,144` 行 / `381 MiB/req`） | `index_topk=2048` 驱动热缓冲为 DSv4 的 `2×`；H20-3e Shared Memory（`67.0 KiB` / `46.3 KiB`）均远低于 `227 KiB` 上限 |
| **Store 租约** | `STORE_LEASE_TTL` | **`60000`** | 防止 P 端大前缀回读超过 10 s 默认租约触发 `LEASE_EXPIRED` |

### 1.4 `UKV (wt-ukv-glm51 / kc1_glm_p16_p10bubbleopt + wm=0.05 + Humming FP8 + 8-NIC Store)` 标准实验参数规范

`UKV` 后续默认主线统一指向 **Git Worktree `/dockerdata/wt-ukv-glm51`（分支 `ukv-glm51-adapt`，`HEAD: 42ad134263` + P7/P9/P10 工作区改动）**，其源码与集群部署树 `trees/kc1_glm_p16_p10bubbleopt` + `_ext` 100% 字节一致（较 `p9hostopt` 额外包含 Hopper BF16 分离预填充、`_StackedFamily.commit_rows` 双缓冲锁页环、`LayoutGraphCache._last_hit` 与 12 分区异步暂存），通过 `scripts3m/common_mtp_burst_glm51_hum_p16_p10bubbleopt.env` 管理全部参数：

| 类别 | 参数 / 环境变量 | 标准取值 | 说明与对齐口径 |
| :--- | :--- | :--- | :--- |
| **源码 Worktree 与部署树** | Git Worktree / `UKV_TREE_NAME` / `VLLM_PYTHON` | `/dockerdata/wt-ukv-glm51`（`ukv-glm51-adapt`，`42ad134263`）→ `kc1_glm_p16_p10bubbleopt`（+ `_ext`） / **`/dockerdata/ukv3m/venv/bin/python`**（`humming 0.1.6`） | 含 256 层 TMA Peer-Fetch 扩展；**在完成 [`PLAN_glm51_ukv_port_humming_0118_20261120.md`](PLAN_glm51_ukv_port_humming_0118_20261120.md) 移植前严禁混用 `venv_hk0118`（`humming 0.1.18`）**，否则 `smoke_3m.py` 长上下文陷入 16K 复读循环 |
| **标准配置 Env** | `UKV_MODE_ENV` | `common_mtp_burst_glm51_hum_p16_p10bubbleopt.env`（4P4D 8-NIC 叠加 `AGX_STORE_POOL="450 GB"` + `UKV_P_GPU_MEM_UTIL=0.90` + `--watermark 0.05`） | 继承链：`dg → hum → p16 → storeopt → p1opt → p2opt → p3kvopt → p4route → p6cg3x → p7grpopt → p9hostopt → p10bubbleopt` |
| **并行拓扑与层切分** | `PP2 × TP4` 共置 + `VLLM_PP_LAYER_PARTITION` | **`41,37`**（`VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2`） | 消除 `PP0=36.9 GiB / PP1=25.8 GiB` 木桶短板（极差 `11.1 → 1.6 GiB`），单台 P 容量由 `865K → 1.083M` tokens（`+25.2%`）；支持 `2P2D`（32 卡）、`4P4D` / `5P3D`（64 卡） |
| **显存与防抢占水位** | `UKV_P_GPU_MEM_UTIL` / `UKV_DECODE_GPU_MEM_UTIL` / `UKV_D_EXTRA_ARGS` | **严格对齐：`0.90` / `0.90` + `--watermark 0.05`**<br>*（`p9hostopt.env` 默认 `0.915 / 0.92`，无 `--watermark`）* | 与 Baseline / HiSparse 公平横评时，在启动脚本中显式覆写 `UKV_P_GPU_MEM_UTIL=0.90 UKV_DECODE_GPU_MEM_UTIL=0.90` 并向 `UKV_D_EXTRA_ARGS` 追加 `--watermark 0.05` |
| **守恒池与页/寻址模式** | `UNIFIED_KV_CSA_STORAGE_PAGE_SIZE` / `UNIFIED_KV_STAGING_ADDRESSING` / `UNIFIED_KV_RESIDENT_PAGE_RATIO` | `16` / `token` / **`0.4`**（高吞吐备选 `0.55`） | 78 层全稀疏 MLA 按 16-tok 存储页 + Token 级 Staging（`256` 槽 Token Buffer，`eviction=hot`）；`RATIO=0.4` 为低 ITL 帕累托最优，D 端占 `~49%` KV |
| **P 侧重排与 Store 聚合** | `UNIFIED_KV_PRODUCER_C4A_PERMUTE` / `C4A_PERMUTE_KEYS` / `STORE_COALESCE_PACKED_BLOCK` / `UKV_STORE_EXPORT_AT_HANDOFF` | `1` / `evict` / `1` / `1` | `32 MiB` 锁页 D2H 流式缓冲解耦重排与 39 层复合键（`409 KB` 单段 RDMA），`WARM_DONE` 即时整块回收 `52.0%` 物理块，Store RPC 压降 `30×` |
| **P 侧调度与控制面** | `UNIFIED_KV_CTRL_CHANNEL` / `VLLM_ENGINE_SCHEDULE_AHEAD` / `UNIFIED_KV_FIT_CHUNKS_TO_KV` / `UNIFIED_KV_STORE_SKIP_LOADED_PREFIX` | `1` / `1` / `1` / `1` | ZMQ OOB 控制面（`:29650/:29651`）+ 提前一拍调度 + 分块自适应裁剪 + 跳过已加载前缀 |
| **D 侧图与宿主清零 (`P9/P10`)** | `UNIFIED_KV_MLA_GRAPH_FRONT` / `TOKEN_FUSED_PUBLISH` / `NIXL_BG_PULL_THREAD` / `WARM_WHOLE_FRAME_GROUPS` / `STAGING_MAX_DECODE_ROWS` / `STAGING_PARTITIONS` / `WRITEBACK_ASYNC_SUBMIT` | `1` / `1` / `1` / `0` / **`32`** / **`12`** / **`1`** | Region 0 精确捆绑描述符（`WARM_READ_CHUNK=8192`, `MAX_INFLIGHT_HANDLES=6`）+ 后台 NIXL 拉取 + P9 EngineCore `WAITING_FOR_REMOTE_KVS` 快速跳过 + P10 Hopper BF16 分离预填充 / 双缓冲锁页环 `commit_rows` / `LayoutGraphCache._last_hit` / 12 分区异步暂存；CUDA Graph 捕获 `[3,6,9,12,15,18,21,24,30,36,42,48,60,72,84,96]` |
| **SM 预留（Humming FP8）** | `SMCUT_RESERVE` / `VLLM_HUMMING_MOE_RESERVED_SMS` | P: `4`（74/78 SM，留 4 SM 给 Peer-Fetch 持久核）<br>D: `1` | 保护同机 NVLink Peer-Fetch 持久核不被满载 Prefill 饿死 |
| **全局共享 Store 与路由** | `STORE_LEASE_TTL` / `AGX_STORE_POOL` / `--front-proxy` | `60000` / `800 GB`（32 卡）或 `4×450 GB`（64 卡） / `ukv_pair_proxy_rs.py` | 路由 `--prefill-routing token_aware --forward-prompt-token-ids`（或 `sticky_balanced --sticky-spillover-gap 8`） |

---

## 2. 一键编排启动脚本（推荐生产压测用法）

脚本目录位于 `/dockerdata/ukv3m/agentx_repro/scripts12n/`（Baseline / HiSparse）与 `/dockerdata/ukv3m/agentx_repro/scripts3m/`（UKV）。

### 2.1 前置检查：主机组与权重同步校验

在头节点确认目标组主机列表（`scripts12n/common12n.env`），并验证全部节点均已同步 `GLM-5.1-FP8` 权重与对应代码树：

- **16 卡 `1P1D` 冒烟 / 对比（2 台机器，布局 `RUN_LAYOUT=A2`）**：如 `GROUP_T_HOSTS` / `GROUP_K_HOSTS`，`AGX_STORE_POOL="800GB"`，`PAIR_POOLS=0`，推荐 `CASES="32:1800 64:1800"`。
- **32 卡 `2P2D`（4 台机器）**：
  - Baseline 1/2：`RUN_LAYOUT=A`（前 2 台 P，后 2 台 D）；
  - Baseline 3：`RUN_LAYOUT=E`（2 对跨双机 `PP2×TP4` 共置）；
  - HiSparse：`RUN_LAYOUT=A`（如需 P 单机 `PP2×TP4`，可在 `run_case_12n.py` 沿用 `A8p2` 写法新增 `A4p2` 或直接跑 64 卡 `A8p2`）；
  - `AGX_STORE_POOL="800GB"`，`PAIR_POOLS=0`，推荐 `CASES="128:1800"`（高压对比加 `192:1800`）。
- **64 卡 `4P4D` / `5P3D`（8 台机器）**：
  - Baseline 1/2：`RUN_LAYOUT=A8m`（`4P4D TP8`）或 `B8m`（`5P3D TP8`）；
  - HiSparse：`RUN_LAYOUT=A8p2`（`4P4D`，P 单机 `PP2×TP4` / D 单机 `TP8`）或 `B8p2`（`5P3D`）；
  - Baseline 3：`RUN_LAYOUT=E8m`（`4P4D` 跨双机 `PP2×TP4` 共置）；
  - `AGX_STORE_POOL="1800GB"`，`AGX_STORE_PAIR_POOLS=1`，`AGX_STORE_SHARD_POOL="450 GB"`，推荐 `CASES="256:1800"`（或 `192:1800 256:1800`）。

### 2.2 一键启动脚本模板（在头节点执行）

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /dockerdata/ukv3m/agentx_repro

# 1. 选择机器组、拓扑与 MoE 后端（humming 为主线对齐档；deep_gemm 为备选对照档）
GROUP=${GROUP:-M}
LAYOUT=${LAYOUT:-A}                     # 32卡: A / E ; 64卡: A8m / A8p2 / B8p2 / E8m
MOE_BACKEND=${MOE_BACKEND:-humming}     # humming (EP=0) | deep_gemm (EP=1)
STORE_POOL=${STORE_POOL:-800GB}         # 32卡: 800GB (PAIR_POOLS=0) ; 64卡: 1800GB (PAIR_POOLS=1)
CASES=${CASES:-"128:1800"}              # 32卡推荐 128:1800 ; 64卡推荐 256:1800
RUN_DIR=${RUN_DIR:-/dockerdata/ukv3m/agentx_repro/runs12n/glm51_nixl_$(date +%Y%m%d_%H%M)}
mkdir -p "$RUN_DIR"

export MODEL_PATH=/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db
export DATASET_DIR=/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
export AGX_STORE_PAIR_POOLS=${AGX_STORE_PAIR_POOLS:-0}
export AGX_STORE_SHARD_POOL=${AGX_STORE_SHARD_POOL:-"450 GB"}

if [[ "$MOE_BACKEND" == "humming" ]]; then
  MOE_ENV="MAIN_EP=0 MAIN_P_MOE=humming MAIN_D_MOE=humming MAIN_P_W4A8=1 MAIN_D_W4A8=1 MAIN_HUMMING_GEMM_TYPE=indexed MAIN_P_HUMMING_GEMM_TYPE=indexed"
else
  MOE_ENV="MAIN_EP=1 MAIN_P_MOE=deep_gemm MAIN_D_MOE=deep_gemm"
fi

# 2. 全部 Baseline 与 HiSparse 严格共享的 GLM-5.1 公共环境变量
#    关键约束：MAIN_RETENTION=none + MAIN_RETENTION_CLI=0 + STORE_LEASE_TTL=60000
#              切勿导出 MAIN_MAX_MODEL_LEN（否则会覆写 AIPerf 的 200000 上限）
COMMON_ENV="UKV_STACK=main \
MODEL_PATH=$MODEL_PATH \
MAIN_MODEL_KIND=glm51 \
MAIN_SERVED_MODEL=glm-5.1 \
MAIN_PD_TRANSPORT=nixl \
$MOE_ENV \
MAIN_KV_DTYPE=fp8_ds_mla \
MAIN_P_GPU_MEM_UTIL=0.90 \
MAIN_D_GPU_MEM_UTIL=0.90 \
MAIN_D_WATERMARK=0.05 \
MAIN_D_STORE_ROLE=none \
MAIN_SPEC_METHOD=mtp \
MAIN_SPEC_K=2 \
MAIN_MAX_BATCHED_TOKENS=8192 \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_RETENTION=none \
MAIN_RETENTION_CLI=0 \
AGX_STORE_POOL=$STORE_POOL \
STORE_LEASE_TTL=60000 \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1"

SMOKE_HOOK='mkdir -p "$CASE_DIR/p0" && CASE_DIR="$CASE_DIR/p0" SMOKE_ROUTE=0,0 MAIN_SERVED_MODEL=glm-5.1 "$VLLM_PYTHON" /dockerdata/ukv3m/agentx_repro/scripts12n/smoke_3m.py'

# ------------------------------------------------------------------------------
# Baseline 1：ab12_glm + NIXL（PP1 × TP8，V2 Runner；注意 .vllm_main 含 humming 0.1.6）
# ------------------------------------------------------------------------------
BASELINE1_ENV="$COMMON_ENV \
MAIN_RUNNER_V2=1 \
MAIN_TREE=/dockerdata/vllm_main_ab12_glm \
MAIN_PYTHON=/dockerdata/.vllm_main/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/.vllm_main/bin/python"

UKV_OVERRIDE_ENV="$BASELINE1_ENV" \
RUN_LAYOUT="$LAYOUT" \
RUN_LABEL="glm51_baseline1_ab12_nixl" \
bash scripts12n/run_group.sh "$GROUP" "$RUN_DIR" $CASES -- "$SMOKE_HOOK"

# ------------------------------------------------------------------------------
# Baseline 2：PR #53592 + NIXL（PP1 × TP8，V2 Runner，HiSparse 关档，humming 0.1.18）
# ------------------------------------------------------------------------------
BASELINE2_ENV="$COMMON_ENV \
MAIN_RUNNER_V2=1 \
MAIN_TREE=/dockerdata/.vllm_hisparse/lib/python3.12/site-packages \
MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_HS_RUNTIME=/dockerdata/hisparse_run"

UKV_OVERRIDE_ENV="$BASELINE2_ENV" \
RUN_LAYOUT="$LAYOUT" \
RUN_LABEL="glm51_baseline2_pr53592_nixl" \
bash scripts12n/run_group.sh "$GROUP" "$RUN_DIR" $CASES -- "$SMOKE_HOOK"

# ------------------------------------------------------------------------------
# HiSparse：hisparse_pp_pull + NIXL（D TP8 + u=0.93 + wm=0.05 + nostore + host=256G）
# 64 卡推荐 RUN_LAYOUT=A8p2 或 B8p2（P 单机 PP2×TP4 + D 单机 TP8），并在 P 侧附带 41,37 切分
# ------------------------------------------------------------------------------
HISPARSE_NIXL_ENV="$BASELINE2_ENV \
MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull \
MAIN_D_GPU_MEM_UTIL=0.93 \
MAIN_D_HISPARSE=1 \
MAIN_D_HISPARSE_GIB=256 \
MAIN_D_WATERMARK=0.05 \
MAIN_D_STORE_ROLE=none"

MAIN_P_EXTRA_ENV="VLLM_PP_LAYER_PARTITION=41,37 VLLM_KV_CACHE_LAYOUT=BLHNC" \
UKV_OVERRIDE_ENV="$HISPARSE_NIXL_ENV" \
RUN_LAYOUT="${HS_LAYOUT:-$LAYOUT}" \
RUN_LABEL="glm51_hisparse_u93_wm05_nostore_nixl" \
bash scripts12n/run_group.sh "$GROUP" "$RUN_DIR" $CASES -- "$SMOKE_HOOK"

# ------------------------------------------------------------------------------
# Baseline 3：Non-UKV PP2×TP4 + NIXL（共置 E / E8m，V1 Runner，关闭 UKV）
# 源码 Worktree：/dockerdata/wt-ukv-glm51 (ukv-glm51-adapt) → trees/kc1_glm_p16_p10bubbleopt
# 注意：移植 humming 0.1.18 前必须用 /dockerdata/ukv3m/venv/bin/python (0.1.6)
# ------------------------------------------------------------------------------
BASELINE3_ENV="$COMMON_ENV \
MAIN_RUNNER_V2=0 \
MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10bubbleopt \
MAIN_TREE_EXT=/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10bubbleopt_ext \
MAIN_PYTHON=/dockerdata/ukv3m/venv/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/ukv3m/venv/bin/python \
MAIN_D_CG_MODE=FULL_AND_PIECEWISE \
MAIN_D_CG_SIZES=[3,6,9,12,15,18,21,24,30,36,42,48,60,72,84,96] \
MAIN_ESTIMATE_CUDAGRAPHS=1"

MAIN_EXTRA_ENV="UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 VLLM_PP_LAYER_PARTITION=41,37 VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2" \
MAIN_D_EXTRA_ENV="VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1" \
UKV_OVERRIDE_ENV="$BASELINE3_ENV" \
RUN_LAYOUT="${B3_LAYOUT:-E}" \
RUN_LABEL="glm51_baseline3_nonukv_pp2_nixl" \
bash scripts12n/run_group.sh "$GROUP" "$RUN_DIR" $CASES -- "$SMOKE_HOOK"

# ------------------------------------------------------------------------------
# UKV p10bubbleopt（默认主线）：/dockerdata/wt-ukv-glm51 (ukv-glm51-adapt)
# 说明：与 trees/kc1_glm_p16_p10bubbleopt 100% 一致；移植 humming 0.1.18 前使用
#       /dockerdata/ukv3m/venv/bin/python (0.1.6)，显式传 --model-kind glm51 --store-lease-ttl 60000。
# ------------------------------------------------------------------------------
VLLM_PYTHON=/dockerdata/ukv3m/venv/bin/python \
/dockerdata/ukv3m/venv/bin/python /dockerdata/ukv3m/agentx_repro/scripts3m/run_pairs.py \
  --tag "ukv_4p4d_glm51_p16_p10bubbleopt_wm05_8nic_p128_$(date +%Y%m%d)" \
  --parallel 128 \
  --duration 1800 \
  --grace 600 \
  --tree kc1_glm_p16_p10bubbleopt \
  --mode-env common_mtp_burst_glm51_hum_p16_p10bubbleopt.env \
  --model-kind glm51 \
  --store-lease-ttl 60000 \
  --pairs "h1:28.12.25.175:28.12.25.81" "h2:28.12.128.166:28.12.131.87" "h3:28.12.25.88:28.12.130.121" "h4:28.12.129.189:28.12.24.101" \
  --front-proxy ukv_pair_proxy_rs.py \
  --shared-store-host 28.12.25.175 \
  --prefill-routing token_aware \
  --forward-prompt-token-ids \
  --burst
```

后台常驻运行方式（防止 SSH 断连）：

```bash
(setsid nohup bash run_glm51_nixl.sh > "$RUN_DIR/chain.log" 2>&1 < /dev/null &)
```

---

## 3. 展开后的底层各组件独立启动命令明细（供单步排障与核对）

### 3.1 全局共享 Mooncake Store（必须显式设 `--default_kv_lease_ttl 60000`）

由 `scripts12n/store_12n.sh <LOG_DIR> <POOL_SIZE>` 启动，并在所有节点生成 `/tmp/mooncake_12n.json`：

```bash
# Master（头节点 HOSTS[0]；60 s 租约防止 GLM-5.1 170K+ 前缀回读超时）
mooncake_master --rpc_address <HEAD_IP> --rpc_port 50051 --default_kv_lease_ttl 60000

# Pool Owner（32 卡单池 800 GB；64 卡 4 × 450 GB 分布于 HOSTS[0,2,4,6]）
MC_MAX_MR_SIZE=1073741824 mooncake_client --host <POOL_HOST_IP> --port 50052 \
  --master_server_address <HEAD_IP>:50051 \
  --metadata_server P2PHANDSHAKE \
  --protocol rdma \
  --device_names mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8 \
  --global_segment_size "800 GB"   # 64 卡 4 池改 "450 GB"
```

### 3.2 Prefill 实例展开命令（Baseline 1/2：单机 8 卡 `PP1 × TP8`）

```bash
export PYTHONPATH="$MAIN_TREE"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1
export PYTHONHASHSEED=0 VLLM_HOST_IP="<THIS_HOST_IP>"
export NCCL_SOCKET_IFNAME=bond1 NCCL_IB_GID_INDEX=3
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0
export MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1
unset VLLM_PREFIX_CACHE_RETENTION_INTERVAL

# Humming FP8 主线档（备选 DeepGEMM 档去掉这两行并加 --enable-expert-parallel、改 --moe-backend deep_gemm）
export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
export VLLM_HUMMING_MOE_GEMM_TYPE=indexed
# Baseline 2 / HiSparse 额外导出：
# export LD_LIBRARY_PATH="/dockerdata/hisparse_run/lib:${LD_LIBRARY_PATH:-}"
# export PATH="/dockerdata/hisparse_run/gccshim:$PATH"
# export DG_JIT_CACHE_DIR=/dockerdata/hisparse_run/dg_cache DG_CACHE_DIR=/dockerdata/hisparse_run/dg_cache

export NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all
export UCX_NET_DEVICES=mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1
export VLLM_NIXL_SIDE_CHANNEL_HOST="<THIS_HOST_IP>"
export VLLM_NIXL_SIDE_CHANNEL_PORT=5559   # p0=5559, p1=5569, ...

VLLM_PORT=20000 "$MAIN_PYTHON" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-5.1 --trust-remote-code \
  --reasoning-parser glm45 --kv-cache-dtype fp8_ds_mla \
  --max-model-len 202752 --enable-chunked-prefill \
  --tensor-parallel-size 8 --seed 42 --no-enable-log-requests --host 0.0.0.0 \
  --port 8100 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}' \
  --max-num-batched-tokens 8192 --enable-prefix-caching \
  --gpu-memory-utilization 0.90 --max-num-seqs 128 --enforce-eager \
  --moe-backend humming \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
```

### 3.3 Decode 实例展开命令（Baseline 1/2：单机 8 卡 `PP1 × TP8`）

```bash
# 继承与 P 相同的公共环境变量，Side Channel 端口 d0=5659, d1=5669, ...
export VLLM_NIXL_SIDE_CHANNEL_HOST="<THIS_HOST_IP>"
export VLLM_NIXL_SIDE_CHANNEL_PORT=5659

VLLM_PORT=30000 "$MAIN_PYTHON" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-5.1 --trust-remote-code \
  --reasoning-parser glm45 --kv-cache-dtype fp8_ds_mla \
  --max-model-len 202752 --enable-chunked-prefill \
  --tensor-parallel-size 8 --seed 42 --no-enable-log-requests --host 0.0.0.0 \
  --port 8200 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}' \
  --enable-prefix-caching \
  --max-num-batched-tokens 2048 \
  --moe-backend humming \
  --gpu-memory-utilization 0.90 --max-num-seqs 256 --watermark 0.05 \
  --distributed-executor-backend mp \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[3,12,24,48,96,192,288,384,480,576,672,768]}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}]}}'
```

#### 3.3.1 `HiSparse (hisparse_pp_pull: P PP2×TP4 / D TP8 + u=0.93 + wm=0.05 + nostore)` 差异展开命令

```bash
export MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull
export PYTHONPATH="$MAIN_TREE"

# 1) Prefill（若走 64 卡 A8p2/B8p2 单机 8 卡 PP2 × TP4；32 卡 A 布局保持 §3.2 的 TP8）
export GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
export VLLM_PP_LAYER_PARTITION=41,37 VLLM_KV_CACHE_LAYOUT=BLHNC
unset VLLM_PORT
# 相对 §3.2 将 --tensor-parallel-size 8 替换为：
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --distributed-executor-backend mp \
  --gpu-memory-utilization 0.90

# 2) Decode（单机 8 卡 PP1 × TP8 + HiSparse u=0.93；启动前紧缩页表防 order-10 失败）
echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true
# 在 §3.3 命令基础上调整 --gpu-memory-utilization、保留 --watermark 0.05 并替换 --kv-transfer-config：
  --gpu-memory-utilization 0.93 \
  --watermark 0.05 \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"},{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":256}}]}}'
```

#### 3.3.2 Baseline 3（`Non-UKV PP2×TP4 + NIXL`，跨双机共置 `E` / `E8m`）差异展开命令

```bash
# 公共环境变量差异（P 与 D 共享；源码 Worktree: /dockerdata/wt-ukv-glm51 分支 ukv-glm51-adapt）
export PYTHONPATH="/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10bubbleopt:/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10bubbleopt_ext"
export GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
export VLLM_HUMMING_MOE_GEMM_TYPE=indexed
export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
export VLLM_PP_LAYER_PARTITION=41,37 VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0
unset VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_PREFIX_CACHE_RETENTION_INTERVAL

# 1) Prefill（A 机 --port 8100 / B 机 --headless；GPU 0,1,2,3；移植 0.1.18 前使用 /dockerdata/ukv3m/venv/bin/python）
/dockerdata/ukv3m/venv/bin/python -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-5.1 --trust-remote-code --reasoning-parser glm45 \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 --enable-chunked-prefill \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 0,1,2,3 \
  --distributed-executor-backend mp \
  --nnodes 2 --node-rank <0|1> --master-addr <PAIR_A_IP> --master-port <P_MASTER_PORT> \
  [--port 8100 | --headless] \
  --max-num-batched-tokens 8192 --max-num-seqs 128 --gpu-memory-utilization 0.90 --enforce-eager \
  --enable-prefix-caching --moe-backend humming \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}' \
  --kv-transfer-config '<与 §3.2 相同>'

# 2) Decode（A 机 --port 8200 / B 机 --headless；GPU 4,5,6,7）
export VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1
/dockerdata/ukv3m/venv/bin/python -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-5.1 --trust-remote-code --reasoning-parser glm45 \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 --enable-chunked-prefill \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 4,5,6,7 \
  --distributed-executor-backend mp \
  --nnodes 2 --node-rank <0|1> --master-addr <PAIR_A_IP> --master-port <D_MASTER_PORT> \
  [--port 8200 | --headless] \
  --max-num-batched-tokens 2048 --max-num-seqs 256 --gpu-memory-utilization 0.90 --watermark 0.05 \
  --enable-prefix-caching --moe-backend humming \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}' \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[3,6,9,12,15,18,21,24,30,36,42,48,60,72,84,96]}' \
  --kv-transfer-config '<与 §3.3 相同>'
```

#### 3.3.3 UKV `kc1_glm_p16_p10bubbleopt`（`/dockerdata/wt-ukv-glm51` 分支 `ukv-glm51-adapt`，跨双机 `PP2 × TP4` 共置）展开命令明细

由 `scripts3m/run_pairs.py` → `pair_up.sh` → `start_3m.sh` 结合 `common_mtp_burst_glm51_hum_p16_p10bubbleopt.env` 展开：

```bash
# 公共环境变量（P 与 D 共享）
export PYTHONPATH="/dockerdata/ukv3m/agentx_repro/diag_smcut:/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10bubbleopt:/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10bubbleopt_ext"
export GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1
export VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax
export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
export VLLM_HUMMING_MOE_GEMM_TYPE=indexed VLLM_HUMMING_MOE_RESERVED_SMS=4 SMCUT_RESERVE=4
export VLLM_PP_LAYER_PARTITION=41,37 VLLM_PP_EXTRA_INFLIGHT_BATCHES=1 VLLM_PP_ASYNC_METADATA=1
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
unset VLLM_PREFIX_CACHE_RETENTION_INTERVAL

export UNIFIED_KV=1 UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16 UNIFIED_KV_RESIDENT_PAGE_RATIO=0.4
export UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0 UNIFIED_KV_REQUIRE_HANDOFF=1
export UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_PEER_FETCH_ROW_ENGINE=auto
export UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1 UNIFIED_KV_PRODUCER_C4A_PERMUTE=1 UNIFIED_KV_C4A_PERMUTE_KEYS=evict
export UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 UNIFIED_KV_STORE_SKIP_LOADED_PREFIX=1
export UNIFIED_KV_LATE_RECV_POLL=1 UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0 VLLM_MOONCAKE_LOAD_RECV_THREADS=4
export UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=2 UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=1024
export UNIFIED_KV_STORE_LOOKUP_PREFETCH=1 UNIFIED_KV_FIT_CHUNKS_TO_KV=1
export UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees,swap_block_keys,evict_c4a_keys
export NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all

# 1) 共置 Prefill P（A 机 --port 8100 / B 机 --headless；GPU 0,1,2,3；启用 MPS 供 Peer-Fetch 拷贝子进程使用）
export UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1
export UNIFIED_KV_CTRL_CHANNEL=1 UNIFIED_KV_CTRL_PORT=29650 UNIFIED_KV_CMD_PORT=29651
export UNIFIED_KV_ASYNC_STEP_REPORT=1 VLLM_ENGINE_SCHEDULE_AHEAD=1
export VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 SPARSE_ATTN_INDEXER_DECODE_GRAPH=0
export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps/log
/dockerdata/ukv3m/venv/bin/python -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-5.1 --trust-remote-code --reasoning-parser glm45 \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 --max-num-batched-tokens 8192 --enable-chunked-prefill \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 0,1,2,3 --distributed-executor-backend mp \
  --nnodes 2 --node-rank <0|1> --master-addr <PAIR_A_IP> --master-port 29610 [--port 8100 | --headless] \
  --gpu-memory-utilization 0.90 --max-num-seqs 128 --enforce-eager --enable-prefix-caching \
  --no-async-scheduling --moe-backend humming \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_producer"},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"save_on_finalize":true,"lookup_rpc_port":11}}]}}'

# 2) 共置 Decode D（A 机 --port 8200 / B 机 --headless；GPU 4,5,6,7；启动时自动移出 MPS）
export UNIFIED_KV_ROLE=consumer UNIFIED_KV_PAGE_PLACEMENT=worker
export UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_PREFIX_CACHE_RATIO=0
export UNIFIED_KV_CTRL_CHANNEL=0 UNIFIED_KV_CTRL_PORT=0 UNIFIED_KV_CMD_PORT=0
export UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY=0 UNIFIED_KV_ASYNC_STEP_REPORT=0 VLLM_ENGINE_SCHEDULE_AHEAD=0
export VLLM_V1_PP_DECODE_CADENCE=1 VLLM_HUMMING_MOE_RESERVED_SMS=1 VLLM_LAYOUT_GRAPH_MAX_LAYOUTS=24
export UNIFIED_KV_STAGING_ADDRESSING=token UNIFIED_KV_EVICTION_POLICY=hot UNIFIED_KV_TOKEN_BUFFER_SLOTS=256
export UNIFIED_KV_STAGING_MAX_DECODE_ROWS=32 UNIFIED_KV_STAGING_PARTITIONS=12
export UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=1
export UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42
export UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=192 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=7680
export UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1 UNIFIED_KV_MLA_GRAPH_FRONT=1 UNIFIED_KV_TOKEN_FUSED_PUBLISH=1
export UNIFIED_KV_NIXL_COALESCE_REGIONS=1 UNIFIED_KV_NIXL_BG_PULL_THREAD=1
export UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0 UNIFIED_KV_WARM_FRAME_CHUNK=256
export UNIFIED_KV_WARM_READ_CHUNK=8192 UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=6 UNIFIED_KV_WARM_SLACK_MAX_PIECES=2
/dockerdata/ukv3m/venv/bin/python -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-5.1 --trust-remote-code --reasoning-parser glm45 \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 --max-num-batched-tokens 2048 --enable-chunked-prefill \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 4,5,6,7 --distributed-executor-backend mp \
  --nnodes 2 --node-rank <0|1> --master-addr <PAIR_A_IP> --master-port 29710 [--port 8200 | --headless] \
  --gpu-memory-utilization 0.90 --max-num-seqs 128 --watermark 0.05 --no-enable-prefix-caching \
  --moe-backend humming \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[3,6,9,12,15,18,21,24,30,36,42,48,60,72,84,96],"max_cudagraph_capture_size":96}' \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
```

### 3.4 NIXL 两阶段路由代理与 AIPerf 压测命令（头节点运行）

```bash
# 1. NIXL 两阶段拉取代理（注意：GLM-5.1 去掉 --inject-thinking-high！）
"$MAIN_VLLM_PYTHON" scripts12n/mc_proxy.py --port 8192 \
  --prefiller-hosts <P0_IP> <P1_IP> ... --prefiller-ports 8100 8101 ... \
  --decoder-hosts <D0_IP> <D1_IP> ...   --decoder-ports 8200 8201 ... \
  --prefiller-bootstrap-ports 8998 8999 ... \
  --prefill-routing session --decode-routing least_loaded \
  --pd-protocol nixl \
  --request-log "$CASE_DIR/requests.jsonl" \
  --handoff-log "$CASE_DIR/handoff.jsonl"

# 2. AIPerf 压测客户端（1800s 发压 + 600s grace + burst 同步起跑；上限 200000 留模板余量）
/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python -m aiperf profile \
  --scenario inferencex-agentx-mvp \
  --url http://127.0.0.1:8192 --endpoint-type chat --model glm-5.1 \
  --concurrency <PARALLEL> --benchmark-duration 1800.0 --benchmark-grace-period 600.0 \
  --random-seed 42 --use-server-token-count --ui simple \
  --tokenizer zai-org/GLM-5.1-FP8 \
  --request-timeout-seconds 10800 --max-context-length 200000 \
  --num-dataset-entries <PARALLEL> \
  --hf-weka-dataset "$DATASET_DIR" \
  --unsafe-override --burst-phase-starts \
  --artifact-dir "$CASE_DIR/perf_out/aiperf"
```

---

## 4. 统一统计、冒烟门禁与验收脚本（三窗口口径）

1. **发压前必跑冒烟门禁**：通过 `scripts12n/smoke_3m.py` 验证短问答、多轮 P 前缀命中及 `/reset_prefix_cache` 后的 Mooncake Store 命中（尤其首次在 Baseline 2 / HiSparse 上切换 `Humming FP8` 时必须确认答案正确与 `Store` 命中非零）。
2. **发压后三窗口统一汇总**：确认 `profiling_errors == 0`、`nixl_xfer_failures == 0`、`LEASE_EXPIRED == 0`、`D_preemptions == 0`，并用 `analyze_12n.py` 提取统一三窗口指标：

```bash
PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
AN=/dockerdata/ukv3m/agentx_repro/scripts12n/analyze_12n.py

# 1. 后半稳态窗口 [900, 1800)s（主对标窗口）
$PY $AN --skip-seconds 900 --output "$RUN_DIR/summary_skip900.json" "$RUN_DIR"/glm51_*

# 2. 稳态发压窗口 [300, 1800)s
$PY $AN --skip-seconds 300 --output "$RUN_DIR/summary_skip300.json" "$RUN_DIR"/glm51_*

# 3. 全发送窗口 [0, 1800)s（同时输出 AIPerf 0–2400s 全窗口吞吐）
$PY $AN --skip-seconds 0   --output "$RUN_DIR/summary_skip0.json"   "$RUN_DIR"/glm51_*
```
