# PLAN：4P4D `PR #53592 Baseline`（`PP2 × TP4` + `8-NIC Store` + `1M` 上下文）完整 AgentX 数据集 `P256 / P320` 压测执行计划（2026-11-18）

## 0. 目标与基线配置

在 **64 卡 H20-3e 集群（`GROUP_S`：8 机 × 8 卡，头节点 `28.12.27.89`）** 上，运行 **`4P4D PR #53592 Baseline`** 的 `PP2 × TP4` 共置拓扑（`E8m`：每对 2 台机器 `GPU 0–3` 跑 `P`、`GPU 4–7` 跑 `D`，`8-NIC` 分布式 Mooncake Store `4 × 450 GB = 1800 GB`），将模型上下文上限放开至 **`1M`（`1,048,576` tokens）**，使用完整版 [`semianalysisai/cc-traces-weka-062126`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126) 数据集执行 **`P256`** 与 **`P320`**（`1800s` 发压 + `600s` 排空）压测，并与 `UKV (hg16)` 做同口径对照。

### 公共锁定参数
- **模型**：`DeepSeek-V4-Pro`（`config.json` 原生 `max_position_embeddings = 1048576`，YaRN `factor=16`），`--max-model-len 1048576`
- **并行与算子**：`E8m`（`4P4D`，每实例 `PP2 × TP4`，`MAIN_EP=0`），`Humming W4A8 Indexed GEMM`，`VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0`，`fp8_ds_mla` + `FLASHMLA_SPARSE_DSV4`
- **执行器与投机采样**：`MAIN_RUNNER_V2=1`（V2 Model Runner），`MTP k=2`（`probabilistic`），`MAIN_RETENTION=2048`
- **Store 与交接**：`NixlConnector` + 4 对节点 `8-NIC` 分布式 `MooncakeStore`（`4 × 450 GB = 1800 GB`）
- **数据集**：`semianalysisai/cc-traces-weka-062126`（`393` 条 traces，`98,827` 请求，`21.6B` 输入 tokens，单请求上限 `990,016` tokens）

---

## 1. 前置技术卡点核查（开工必解的 3 项硬约束）

通过核查 `.vllm_hisparse`（`PR #53592` 树）源码与昨日 `E8m` 启动日志，确认直接启动会遇到以下 **3 个硬性卡点**，必须在 Phase 1–2 解决：

### 卡点 A：`PR #53592` 原生 `NixlConnector` 阻断 `PP > 1 + HMA`
- `PR #53592` 的 `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:956` 硬拒绝 `NixlPullConnector` 在 `PP > 1` + HMA 下启动：
  `NotImplementedError: NixlConnector (pull) does not support pipeline_parallel_size > 1 with hybrid KV cache layouts (HMA); use NixlPushConnector for PP + HMA.`
- 同时 `base_worker.py:969` 又拒绝 `NixlPushConnector` 在 Decode 端（`kv_consumer`）使用 `PP > 1`。
- **解决方案**：在独立覆盖目录 `/dockerdata/.vllm_hisparse_pp_e8m`（不污染原 `.vllm_hisparse`）中完成两项轻量补丁：
  1. 已验证补丁：`mooncake/store/connector.py` 增加 `set_xfer_handshake_metadata_pp_aware` 空实现（已部署在 8 台机器 `/dockerdata/.vllm_hisparse_pp_e8m`）；
  2. 从 `hg15` 移植 `NixlPullConnector` 的 PP-aware HMA 支持（`base_worker.py` / `pull_worker.py` 按 `pp_rank` 配对 `(pp_rank, tp_rank)` 握手与局部层组块映射），通过 1 对节点 `1P1D E2m` 冒烟验证。
  *(备选对照：若仅测单机内交接或评估 `MooncakeConnector` `MAIN_PD_TRANSPORT=mooncake`，可同步检查其 PP+HMA 兼容性，但优先保持 `NIXL` 口径一致。)*

### 卡点 B：`1M` 上下文下 `PR #53592` P 端（`u90`）显存容量不足 `1,048,576` tokens
- 昨日实测日志（`pr53592_nixl_4p4d_e8m_8nic_p320/parts/p0_r0.log`）显示：`PR #53592` 在 `PP2 × TP4`、`u90` 下，P 端可用 KV 显存为 `20.23 GiB`（`25,952` 块），由于未做 Compressor/SWA 窗口裁剪且 `extensible_kv_cache` 保留 `2.26 GiB + 2.43 GiB` 开销，引擎核算出的 **`GPU KV cache size = 584,918 tokens`**（远小于 `1,048,576`！）。
- 若直接设 `--max-model-len 1048576`，P 端会在 `kv_cache_utils.py` 校验时因 `584,918 < 1,048,576` 直接报错退出（D 端 `2,022,855 tokens` 充足）。
- **解决方案（二选一，推荐先验证方案 1）**：
  1. **首选（最小改动，不改语义）**：尝试关闭 P 端 `--no-enable-extensible-kv-cache`（释放 `extensible_kv_cache` 预留）并将 `MAIN_P_GPU_MEM_UTIL` 适当上调（例如 `0.94–0.95`，因 P 端无 CUDA Graph，仅需 `~2.5 GiB` 激活）核验是否突破 `1,048,576 tokens`；
  2. **若 `u90` 下仍不足 `1M`**：确认 `PR #53592` 是否有 `SWA/Compressor` 裁剪开关或 `kv_cache_utils` 容量核算补丁，否则在 P 端按 `hg15` 同等方式启用 `VLLM_DSV4_COMPRESSOR_HALO` / `SWA_HALO`（或记录为 `PR #53592` 在 `PP2×TP4 u90` 下无法承载 `1M` 单请求并发的架构限制，并同时跑通 `UKV hg16` 对照）。

### 卡点 C：完整版 `semianalysisai/cc-traces-weka-062126` 数据集尚未缓存 & 脚本 `256K` 硬编码
- 集群 `/dockerdata/.cache/huggingface/hub/` 当前仅缓存了 `cc-traces-weka-062126-256k`。
- `scripts12n/run_case_12n.py` 硬编码了 `262144` 上限及旧 `traces.jsonl` 的 `DATASET_SHA256` 校验，`scripts12n/start_main.sh` 硬编码了 `MAX_LEN=262144`。
- **解决方案**：
  1. 在本地下载 `semianalysisai/cc-traces-weka-062126`（`traces.jsonl` 等），计算新 SHA256 并同步到 8 台节点 `/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126/`；
  2. 在 `scripts12n/run_case_12n.py` 与 `scripts12n/start_main.sh` 增加 `MAIN_MAX_MODEL_LEN`（支持 `1048576`）与 `AGX_DATASET_SHA256`（或 `AGX_SKIP_DATASET_SHA256=1`）环境变量透传，同步给 AIPerf `--max-context-length 1048576`。

---

## 2. 分阶段执行计划

### Phase 1：数据集准备与脚本 `1M` 参数化（预计 ~15 分钟）
1. **下载与分发完整版数据集**：
   - 本地执行 `hf download semianalysisai/cc-traces-weka-062126 --repo-type dataset`（或拉取 `traces.jsonl`、`README.md`、`stats.txt`）；
   - 记录实际 `traces.jsonl` 的 `sha256sum` 与最大/分位输入长度分布；
   - `scp` 分发至头节点 `28.12.27.89:/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126/snapshots/main/`。
2. **脚本 `1M` 支持改造（`scripts12n/`）**：
   - `start_main.sh`：`MAX_LEN=${MAIN_MAX_MODEL_LEN:-262144}`；
   - `run_case_12n.py`：`max_context = int(os.environ.get('MAIN_MAX_MODEL_LEN', '262144'))`，支持 `AGX_DATASET_DIR` 与 `AGX_DATASET_SHA256` 覆盖。

### Phase 2：`PR #53592` `PP2×TP4` NIXL 补丁与 `1M` 容量门禁（1 对节点 `g1`，预计 ~20 分钟）
1. **移植 PP-aware `NixlPullConnector` 至 `/dockerdata/.vllm_hisparse_pp_e8m`**：
   - 对齐 `base_worker.py` / `pull_worker.py` 中 `pp_size > 1` 的 `(pp_rank, tp_rank)` 握手、区域匹配与 KV 传输逻辑；
   - 同步 `/dockerdata/.vllm_hisparse_pp_e8m` 至全部 8 台 `GROUP_S` 节点。
2. **1 对节点（`28.12.27.89 + 28.12.130.156`）`1M` 启动与长请求冒烟**：
   - 验证 `P` 与 `D` 均以 `--max-model-len 1048576` 成功拉起，记录双方实测 `GPU KV cache size`（确认 `>= 1,048,576 tokens`）；
   - 通过 `mc_proxy.py` 发送 1 条 `~500K`–`800K` 上下文请求，验证 `P -> D` NIXL 传输、MTP `k=2` 生成及 `MooncakeStore` 读写正常，无报错。

### Phase 3：64 卡 `GROUP_S` `P256` 与 `P320` 全量压测（预计 ~3 小时）
1. **集群预清理与核验**：
   - 执行 `probe.sh` 确认 8 台节点 `busy=0, vllm=0`，清理残留 `mooncake` 进程并 `drop_caches`。
2. **串联运行 `P256` 与 `P320`（`1800s` + `600s` grace）**：
   - `RUN_LAYOUT=E8m`，`AGX_STORE_DEVICES=mlx5_bond_1..8`，`AGX_STORE_PAIR_POOLS=1`，`AGX_STORE_SHARD_POOL="450 GB"`；
   - `MAIN_MAX_MODEL_LEN=1048576`，`DATASET_DIR` 指向完整 `cc-traces-weka-062126`；
   - 先跑 **`256:1800`**，完成后自动清缓存并跑 **`320:1800`**。
   - *(监控重点：观察 `P` 端在 500K–990K 长请求下的排队与 `D` 端是否发生高水位抢占/OOM 崩溃。)*

### Phase 4：三窗口分析与汇总报告（预计 ~15 分钟）
1. 使用 `analyze_12n.py`（`--skip-seconds 900 / 300 / 0`）与 `analyze_gate2_matrix.py` 解析全指标（含 `>256K` 长尾请求的 TTFT / TTFOT / ITL / E2E、D 端抢占次数、Store 命中率与失败率）。
2. 输出对比分析报告至 `pd_dsv4_run/`（对比 `256K` 下的 `E8m` 与 `1M` 完整数据集下的 `E8m` 表现及稳定性边界）。
