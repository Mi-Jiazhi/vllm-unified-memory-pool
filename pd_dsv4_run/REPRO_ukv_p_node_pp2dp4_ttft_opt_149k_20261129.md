# 实验复现手册：32 卡 `2P2D` GLM-5.1-FP8（`149K · P32 · MTP=1`）UKV P 端 `PP2×DP4` 优化与三线对标

- **文档日期**：2026-11-29
- **对应实验报告**：[`REPORT_ukv_p_node_pp2dp4_ttft_opt_149k_20261129.md`](REPORT_ukv_p_node_pp2dp4_ttft_opt_149k_20261129.md)
- **关联扫描报告**：[`REPORT_2p2d_32card_glm51_p32_isl_sweep_82k_120k_149k_20261128.md`](REPORT_2p2d_32card_glm51_p32_isl_sweep_82k_120k_149k_20261128.md)
- **覆盖实验范围**：32 卡（4 节点 × 8×H20-3e）`2P2D` 场景下共 **7 组正式实验**的端到端复现：
  - **基线 2 组**：`Base DP8`、`HiSparse DP8 (64 GiB/rank)`
  - **UKV TP4 递进消融 5 组**：`UKV Opt Base (c4k)`、`+ WP-P1/P2 (c4k+SJF)`、`+ WP-P3 (c2k+SJF)`、`+ WP-P4 (c2k+SJF+MinL)`（推荐生产默认）、边界验证 `c1k+SJF+MinL`

---

## 1. 硬件拓扑、代码树与前置校验

### 1.1 集群与存储拓扑

实验运行在 4 节点同构 `H20-3e`（每机 8 卡 GPU + 8 张 RoCE 网卡 `mlx5_bond_1..8`）集群上，支持在两组完全同构的 32 卡集群上并行复现：

| 集群组 | 节点列表（SSH 端口 `36022`） | `Base / HiSparse DP8` (`A4dp8d`) 角色映射 | `UKV TP4` (`2P2D`) 角色映射 |
| :--- | :--- | :--- | :--- |
| **Group 1 (`H2D4`)** | `28.12.128.166`, `28.12.25.81`, `28.12.25.175`, `28.12.131.87` | `d0=128.166`, `d1=25.81`, `p0=25.175`, `p1=131.87`（每机独立 `PP1×DP8+EP8`） | `pair_h1 = (25.175, 25.81)`，`pair_h2 = (128.166, 131.87)`（每对内 GPU `0–3` 为 4×DP `PP2×TP1+EP4` Prefill，GPU `4–7` 为 `PP2×TP4` Decode） |
| **Group 2 (`G2D4`)** | `28.12.131.79`, `28.12.129.205`, `28.12.26.57`, `28.12.25.214` | 同构可互换（`run_2p2d_dp8_mtp1.sh` 中切为 `G2D4`） | `pair_g1 = (131.79, 129.205)`，`pair_g2 = (26.57, 25.214)` |

> **全局 MooncakeStore 共享前缀池**：三系统完全对齐为 **4 机全开池主 × `600 GB` = `2,400 GB`（`2.4 TB`）**，全挂 8 张 RoCE 网卡（`mlx5_bond_1..8`），`lease_ttl = 60,000 ms`，全程 `0` 淘汰。

### 1.2 模型、语料与代码/环境路径

| 组件 | 绝对路径 / 标识 | 说明与校验值 |
| :--- | :--- | :--- |
| **模型权重** | `/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db` | `GLM-5.1-FP8`，`served_model_name=glm-5.1`，`max_model_len=202752` |
| **评测语料 (`Scheme B ~149K`)** | `/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k/traces.jsonl` | SHA256 `69b71b16ea82268d8789c4da4ac5c925078636185f8d24d28538a834e0bb094a`；裁去 `in+out > 196K` 尾轮，保留 `≥8` 轮且 `main_mean ≥ 140K` + `≥100K` 子代理（共 `34` 条轨迹，前 32 条均长 `149.2K`，两两碰撞率 `80.4%`） |
| **UKV 开发源树** | `/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`，基线提交 `4e286b5221` + WP-P1~P4 改动） | 改动文件见下表 |
| **UKV 集群部署树（8 节点同步）** | `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4`（+ `kc1_glm_p16_dp4_ext` + `diag_smcut`） | 启动时通过 `PYTHONPATH` 加载 |
| **UKV 引擎 Python** | `/dockerdata/ukv3m/venv_hk0118/bin/python` | Humming 0.1.18 + UKV 扩展 |
| **Base/HiSparse 代码树与 Python** | 树 `/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull`，Python `/dockerdata/.vllm_hisparse/bin/python`，运行时 `/dockerdata/hisparse_run` | `MAIN_D_HISPARSE ∈ {0, 1}` 1-bit 切换 |
| **压测与分析 Python** | `/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python` | AIPerf (`inferencex-agentx-mvp`) + `analyze_12n.py` |
| **UKV 编排脚本** | `/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py` + `ukv_pair_proxy_rs.py` | 支持 `--pairs` 任意指定 2 对（32 卡）或 4 对（64 卡） |
| **Base/HiSparse 编排脚本** | `/dockerdata/ukv3m/agentx_repro/scripts3m/run_2p2d_dp8_mtp1.sh` → `/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n/{run_group.sh,run_case_12n.py,start_main.sh,store_12n.sh,mc_proxy.py}` | 固定布局 `RUN_LAYOUT=A4dp8d` |
| **分析脚本** | `/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n/analyze_12n.py` | 统一输出全窗与稳态 `[900, 1800)s` 指标及联合 SLA Goodput |

### 1.3 复现前一致性校验命令

在开始前确认语料 SHA256 与 WP-P1 / WP-P4 核心文件在所有节点上与开发树 MD5 一致：

```bash
# 1. 校验 149K 语料 SHA256（预期 69b71b16ea82268d8789c4da4ac5c925078636185f8d24d28538a834e0bb094a）
sha256sum /dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k/traces.jsonl

# 2. 校验 WP-P1 & WP-P4 关键文件 MD5（开发树 vs 部署树）
# 预期：
#   0084662b37d297db01f859d76b7562f2  .../vllm/v1/core/sched/scheduler.py
#   5765473831f71b7f01094e5096326906  .../vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/scheduler.py
md5sum \
  /dockerdata/wt-ukv-glm51-dp4/vllm/v1/core/sched/scheduler.py \
  /dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4/vllm/v1/core/sched/scheduler.py \
  /dockerdata/wt-ukv-glm51-dp4/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/scheduler.py \
  /dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/scheduler.py
```

---

## 2. 实验配置参数总表

### 2.1 三系统架构与引擎级核心参数对比

| 维度 | `Base DP8` | `HiSparse DP8` | `UKV TP4 (P-Opt)` |
| :--- | :--- | :--- | :--- |
| **Prefill 拓扑（16 卡）** | 2 实例 × `PP1×DP8+EP8`（单机 8 卡） | 同 `Base DP8` | 2 对 × 4 DP 副本，每副本 `PP2×TP1+EP4`（跨对内两机 GPU `0–3`，独立 MPS `ukv-mps-dp0..3`，PP 切分 `40,38`） |
| **Decode 拓扑（16 卡）** | 2 实例 × `PP1×DP8+EP8`（单机 8 卡） | 同 `Base DP8` | 2 对 × 1 实例 `PP2×TP4`（跨对内两机 GPU `4–7`，PP 切分 `40,38`） |
| **Runner / 精度** | `VLLM_USE_V2_MODEL_RUNNER=1`，`fp8_ds_mla`，`VLLM_KV_CACHE_LAYOUT=BLHNC` | 同 `Base DP8` | V1 Runner + UKV 守恒池，`fp8_ds_mla`，`UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16`，`ratio=0.12` |
| **MoE 后端** | P: `humming` (`auto` W4A8)；D: `humming` (`indexed` W4A8) | 同 `Base DP8` | P: `humming` (`auto`, `reserved_sms=4`)；D: `humming` (`indexed`, `reserved_sms=0` 吃满 78 SM) |
| **投机解码 (`MTP`)** | `method=mtp`, `num_speculative_tokens=1`, `draft_sample_method=probabilistic` | 同 `Base DP8` | 同 `Base DP8`（P 端与 D 端均保留第 78 层 MTP） |
| **显存利用率与水位** | P: `0.95`；D: `0.93`, `--watermark 0.05` | 同 `Base DP8`（+ `HiSparseConnector host_pool_gib=64`） | P: `0.94`；D: `0.93`, `--watermark 0.02` |
| **分块与并发上限** | P: `max_num_batched_tokens=4096`, `max_num_seqs=128`, `--enforce-eager`；D: `max_num_batched_tokens=2048`, `max_num_seqs=256` | 同 `Base DP8` | P: `max_num_batched_tokens ∈ {4096, 2048, 1024}`, `max_num_seqs=128`, `--enforce-eager`；D: `max_num_batched_tokens=2048`, `max_num_seqs=128` |
| **D 端 CUDA Graph** | `FULL_DECODE_ONLY`，`[2,4,6,8,10,12,16,20,24,28,32,40,48,64,96,128]` | 同 `Base DP8` | `FULL_AND_PIECEWISE` + `UNIFIED_KV_FULL_STEP_GRAPH=1`（monolithic full-step graph），`[1..44,48,52,56,60,64,72,80,88,96,112,128]` |
| **KV 传输与外置 Store** | P: `MooncakeStoreConnector` + `NixlConnector`；D: `NixlConnector`（4×600 GB 8-NIC RDMA） | P 同左；D: `NixlConnector` + `HiSparseConnector(64G/rank)` | P: `NixlConnector` + `MooncakeStoreConnector(save_on_finalize=True)`；D: `NixlConnector` + UKV NVLS 组播 Peer-Fetch + IPC Warm-Pull |
| **前端路由代理** | `mc_proxy.py`（会话亲和路由 `--prefill-routing session`，监听 `:8192`） | 同 `Base DP8` | `ukv_pair_proxy_rs.py`（`--prefillers-per-decoder 4 --pair-decode --sticky-prefill --token-aware-least-loaded --live-soft-caps-only --session-balance-weight 2.0`） |

### 2.2 UKV P 端 5 组递进消融参数矩阵

5 组 UKV 消融实验共用完全相同的 D 端、Proxy、Store 与压测配置，仅按以下 5 个 P 端开关递进变化：

| 消融实验代号 (`--tag`) | 对应优化项 | `--p-chunk` | `--pp-async-metadata` | `--producer-sjf-aging-tok-s` | `UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S` | `UNIFIED_KV_STORE_MIN_LOAD_TOKENS` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `p32_r12_opt` | `UKV Opt Base (c4k)`（优化前基线） | `4096` | `0` | `4096.0` | `4096.0` | `0` |
| `p32_r12_popt_c4k` | `+ WP-P1/P2 (c4k+SJF)` | `4096` | `1` | `512.0` | `0.0` | `0` |
| `p32_r12_popt_c2k` | `+ WP-P3 (c2k+SJF)` | `2048` | `1` | `512.0` | `0.0` | `0` |
| **`p32_r12_popt_c2k_minl`** | **`+ WP-P4 (c2k+SJF+MinL)`（推荐默认）** | **`2048`** | **`1`** | **`512.0`** | **`0.0`** | **`512`** |
| `p32_r12_popt_c1k_minl` | *边界验证：`c1k+SJF+MinL`* | `1024` | `1` | `512.0` | `0.0` | `512` |

### 2.3 UKV 引擎关键环境变量明细（`run_4p4d_glm51_dp4.py` 自动注入）

- **公共环境（P & D）**：
  - 通信与并行：`NCCL_SOCKET_IFNAME=bond1`, `GLOO_SOCKET_IFNAME=bond1`, `NCCL_IB_HCA=mlx5_bond`, `NCCL_IB_GID_INDEX=3`, `NCCL_CUMEM_ENABLE=0`, `NIXL_BACKEND=UCX`, `UCX_NET_DEVICES=bond1`, `VLLM_PP_LAYER_PARTITION=40,38`
  - 算子与量化：`VLLM_USE_DEEP_GEMM=1`, `VLLM_MOE_USE_DEEP_GEMM=1`, `VLLM_DEEP_GEMM_WARMUP=relax`, `VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0`, `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'`
  - UKV 守恒池与 NVLS：`UNIFIED_KV=1`, `UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16`, `UNIFIED_KV_RESIDENT_PAGE_RATIO=0.12`, `UNIFIED_KV_WARM_POLICY=score_topk`, `UNIFIED_KV_WARM_PAGE_BUDGET=0`, `UNIFIED_KV_REQUIRE_HANDOFF=1`, `UNIFIED_KV_CONSERVE_POOL=1`, `UNIFIED_KV_PEER_FETCH=1`, `UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1`, `UNIFIED_KV_PERSISTENT_CTAS=4`, `UNIFIED_KV_NVLS_MULTICAST=1`, `UNIFIED_KV_NVLS_CTAS=4`, `UNIFIED_KV_NVLS_GATHER_GRACE_US=100`, `UNIFIED_KV_NVLS_LEADER_ONLY=1`, `UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1`, `UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1`, `UNIFIED_KV_STORE_SKIP_LOADED_PREFIX=1`, `UNIFIED_KV_FIT_CHUNKS_TO_KV=1`
- **P 端专用环境**：
  - `UNIFIED_KV_ROLE=producer`, `UNIFIED_KV_PRODUCER_APC=1`, `UNIFIED_KV_STORE_EXPORT=1`, `UNIFIED_KV_PRODUCER_C4A_PERMUTE=1`, `UNIFIED_KV_C4A_PERMUTE_KEYS=swap`, `UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees,swap_block_keys,evict_c4a_keys`, `VLLM_HUMMING_MOE_GEMM_TYPE=auto`, `VLLM_HUMMING_MOE_RESERVED_SMS=4`, `SMCUT_RESERVE=4`, `SMCUT_CUBLAS_FACTOR=1`, `VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2`, `UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4`, `UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1`, `UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=1024`, `UNIFIED_KV_STORE_LOOKUP_PREFETCH=1`, `VLLM_MOONCAKE_LOAD_RECV_THREADS=4`, `VLLM_DP_PP_SYNC_BATCH_QUEUE=1`, `VLLM_PP_MAX_PENDING_SENDS=2`, `UNIFIED_KV_PRODUCER_SJF=1`, `VLLM_PP_EXTRA_INFLIGHT_BATCHES=0`, `SPARSE_ATTN_INDEXER_DECODE_GRAPH=0`，配合表 2.2 的 WP-P1~P4 变量
- **D 端专用环境**：
  - `UNIFIED_KV_ROLE=consumer`, `UNIFIED_KV_PAGE_PLACEMENT=worker`, `VLLM_HUMMING_MOE_GEMM_TYPE=indexed`, `VLLM_HUMMING_MOE_RESERVED_SMS=0`, `SMCUT_RESERVE=0`, `VLLM_V1_PP_DECODE_CADENCE=1`, `UNIFIED_KV_TOKEN_BUFFER_SLOTS=1024`, `UNIFIED_KV_STAGING_MAX_DECODE_ROWS=64`, `UNIFIED_KV_STAGING_PARTITIONS=12`, `UNIFIED_KV_WARM_READ_CHUNK=2048`, `UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=2`, `UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP=4`, `UNIFIED_KV_FULL_STEP_GRAPH=1`, `UNIFIED_KV_INDEXER_BATCH_SPLIT=1`, `UNIFIED_KV_MLA_SINGLE_PASS=1`, `UNIFIED_KV_MLA_OVERLAP_Q_ABSORB=1`, `UNIFIED_KV_TOPK_DPM_PDL=1`, `UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe`, `UNIFIED_KV_DPM_DEAD_STORE_PRUNE=1`, `UNIFIED_KV_IPC_WARM_PULL=1`, `UNIFIED_KV_IPC_WARM_CTAS=8`, `UNIFIED_KV_PACK_IPC_ARRAYS=1`
- **Front Proxy 软上限参数**：
  - `--decode-token-soft-cap 2050000`, `--dp-kv-token-soft-cap 620000`, `--handoff-inflight-soft-cap 10`, `--metrics-poll-interval 0.5`, `--live-soft-caps-only`, `--session-balance-weight 2.0`, `--numa-pin`（P 绑 NUMA 0，D 绑 NUMA 1）

### 2.4 AIPerf 压测客户端统一参数（全部 7 组严格一致）

```bash
/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python -m aiperf profile \
  --scenario inferencex-agentx-mvp \
  --url http://127.0.0.1:<PROXY_PORT> \
  --endpoint-type chat \
  --model glm-5.1 \
  --concurrency 32 \
  --benchmark-duration 1800.0 \
  --random-seed 42 \
  --use-server-token-count \
  --artifact-dir <RUN_DIR>/perf_out/aiperf \
  --ui simple \
  --tokenizer zai-org/GLM-5.1-FP8 \
  --request-timeout-seconds 10800 \
  --benchmark-grace-period 600.0 \
  --max-context-length 196000 \
  --num-dataset-entries 32 \
  --hf-weka-dataset /dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k \
  --unsafe-override \
  --burst-phase-starts
```

---

## 3. 实验脚本与一键复现步骤

### 3.1 复现基线：`Base DP8` 与 `HiSparse DP8`

对应集群脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/run_isl149k_p32_group1.sh`（调用 `run_2p2d_dp8_mtp1.sh` → `run_group.sh H2D4`）。在 Group 1 头节点（`28.12.128.166`）执行：

```bash
#!/usr/bin/env bash
set -euo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51

export DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k
export AGX_DATASET_SHA256=69b71b16ea82268d8789c4da4ac5c925078636185f8d24d28538a834e0bb094a
export AGX_STORE_POOL_PORT=50054

drop_caches_g1() {
  for h in 28.12.25.175 28.12.25.81 28.12.128.166 28.12.131.87; do
    ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p 36022 root@$h \
      'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait; sleep 5
}

analyze_run() {
  local dir=$1
  $PY "$SC/analyze_12n.py" --output "$dir/summary_full.json" "$dir"
  $PY "$SC/analyze_12n.py" --skip-seconds 900 --output "$dir/summary_steady900.json" "$dir"
}

# 1) Base DP8 (MAIN_D_HISPARSE=0)
drop_caches_g1
rm -rf "$BASE/base_dp8/p32"
bash "$S3/run_2p2d_dp8_mtp1.sh" glm51 base_dp8 "$BASE/base_dp8/p32" base_dp8 32:1800 600 0
analyze_run "$BASE/base_dp8/p32/base_dp8_p32"

# 2) HiSparse DP8 (MAIN_D_HISPARSE=1 MAIN_D_HISPARSE_GIB=64)
drop_caches_g1
rm -rf "$BASE/hisparse_dp8/p32"
bash "$S3/run_2p2d_dp8_mtp1.sh" glm51 hisparse_dp8 "$BASE/hisparse_dp8/p32" hisparse_dp8 32:1800 600 0
analyze_run "$BASE/hisparse_dp8/p32/hisparse_dp8_p32"
```

### 3.2 复现 UKV TP4 最优配置（`+ WP-P4 (c2k+SJF+MinL)`）

单条命令直接复现推荐生产配置 `p32_r12_popt_c2k_minl`（`--pairs` 可按实际可用节点替换为 Group 1 或 Group 2）：

```bash
PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
RUN_ROOT=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51/ukv_tp4
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k

$PY -u "$S3/run_4p4d_glm51_dp4.py" \
  --run-root "$RUN_ROOT" \
  --tag p32_r12_popt_c2k_minl \
  --dataset-dir "$DATASET_DIR" \
  --front-port 8332 \
  --pairs h1:28.12.25.175:28.12.25.81 h2:28.12.128.166:28.12.131.87 \
  --parallel 32 --duration 1800 --grace 600 \
  --max-context-length 196000 \
  --enable-mtp --mtp-k 1 \
  --sticky-prefill --c4a-permute-keys swap \
  --nvls --nvls-leader-only --persistent-ctas 4 \
  --ratio 0.12 --p-util 0.94 --d-util 0.93 --d-watermark 0.02 \
  --p-chunk 2048 --pp-async-metadata 1 \
  --producer-sjf 1 --producer-sjf-aging-tok-s 512.0 \
  --pp-partition 40,38 \
  --pool-all-hosts --pool-gb 600 \
  --max-new-reqs-per-decode-step 4 \
  --numa-pin --live-soft-caps-only --session-balance-weight 2.0 \
  --extra-p-env "UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=0.0 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512" \
  --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1"

$PY "$SC/analyze_12n.py" --output "$RUN_ROOT/p32_r12_popt_c2k_minl/summary_full.json" "$RUN_ROOT/p32_r12_popt_c2k_minl"
$PY "$SC/analyze_12n.py" --skip-seconds 900 --output "$RUN_ROOT/p32_r12_popt_c2k_minl/summary_steady900.json" "$RUN_ROOT/p32_r12_popt_c2k_minl"
```

### 3.3 一键串行复现全套 5 组 UKV 递进消融

如需完整重现报告中的 5 组 UKV 消融曲线（每组约 45 分钟，合计 ~3.8 小时；若双 32 卡集群并行可缩短至 ~2 小时）：

```bash
#!/usr/bin/env bash
set -euo pipefail

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
RUN_ROOT=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51/ukv_tp4
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k
PAIRS=(h1:28.12.25.175:28.12.25.81 h2:28.12.128.166:28.12.131.87)
HOSTS=(28.12.25.175 28.12.25.81 28.12.128.166 28.12.131.87)

run_ukv_arm() {
  local tag=$1 p_chunk=$2 pp_async=$3 sjf_aging=$4 run_aging=$5 min_load=$6 port=$7
  for h in "${HOSTS[@]}"; do
    ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p 36022 root@"$h" \
      'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait; sleep 5
  rm -rf "$RUN_ROOT/$tag"
  $PY -u "$S3/run_4p4d_glm51_dp4.py" \
    --run-root "$RUN_ROOT" --tag "$tag" \
    --dataset-dir "$DATASET_DIR" --front-port "$port" \
    --pairs "${PAIRS[@]}" \
    --parallel 32 --duration 1800 --grace 600 --max-context-length 196000 \
    --enable-mtp --mtp-k 1 --sticky-prefill --c4a-permute-keys swap \
    --nvls --nvls-leader-only --persistent-ctas 4 \
    --ratio 0.12 --p-util 0.94 --d-util 0.93 --d-watermark 0.02 \
    --p-chunk "$p_chunk" --pp-async-metadata "$pp_async" \
    --producer-sjf 1 --producer-sjf-aging-tok-s "$sjf_aging" \
    --pp-partition 40,38 --pool-all-hosts --pool-gb 600 \
    --max-new-reqs-per-decode-step 4 \
    --numa-pin --live-soft-caps-only --session-balance-weight 2.0 \
    --extra-p-env "UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=${run_aging} UNIFIED_KV_STORE_MIN_LOAD_TOKENS=${min_load}" \
    --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1"
  $PY "$SC/analyze_12n.py" --output "$RUN_ROOT/$tag/summary_full.json" "$RUN_ROOT/$tag"
  $PY "$SC/analyze_12n.py" --skip-seconds 900 --output "$RUN_ROOT/$tag/summary_steady900.json" "$RUN_ROOT/$tag"
}

#             tag                      chunk async aging  run_ag minl port
run_ukv_arm   p32_r12_opt              4096  0     4096.0 4096.0 0    8310
run_ukv_arm   p32_r12_popt_c4k         4096  1     512.0  0.0    0    8330
run_ukv_arm   p32_r12_popt_c2k         2048  1     512.0  0.0    0    8340
run_ukv_arm   p32_r12_popt_c2k_minl    2048  1     512.0  0.0    512  8332
run_ukv_arm   p32_r12_popt_c1k_minl    1024  1     512.0  0.0    512  8342
```

### 3.4 可选：在线 `VLLM_HOST_STEP_TRACE=1` 诊断复现（定位 WP-P2 元数据阻塞）

若需复现报告第 1.1 节的 `PP0` 每步 `r.post > w.isend` 350–552 ms 阻塞追踪，可在单对（16 卡 `1P1D`）短窗运行中追加：
`--pairs h1:28.12.25.175:28.12.25.81 --parallel 16 --duration 300 --grace 120 --p-chunk 4096 --pp-async-metadata 0 --extra-p-env "VLLM_HOST_STEP_TRACE=1"`。

---

## 4. 分析脚本与多档 SLA（含 `15 s` 与 `30 s`）复算

### 4.1 标准三档联合 SLA 口径

`analyze_12n.py`（第 33–37 行）默认计算三档联合 SLA：
- 严苛交互档：`strict_20ms_10s`（`ITL ≤ 20.0 ms ∧ TTFT ≤ 10.0 s`）
- 标准交互档：`standard_25ms_15s`（`ITL ≤ 25.0 ms ∧ TTFT ≤ 15.0 s`）
- InferenceX 档：`inferencex_28p6ms_15s`（`ITL ≤ 28.6 ms ∧ TTFT ≤ 15.0 s`）

### 4.2 一键汇总 7 组结果并扩展计算 `TTFT ≤ 30 s` 档位

以下命令直接读取 7 组原始产物目录，同时输出 `15 s` 与 `30 s` 两套 TTFT 门槛下的全窗与稳态 Goodput：

```bash
/dockerdata/vllm-unified-memory-pool/.venv/bin/python - <<'EOF'
import sys
from pathlib import Path

sys.path.insert(
    0,
    "/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n",
)
import analyze_12n as a12

a12.JOINT_SLA_TIERS = (
    ("20ms_10s", 20.0, 10.0),
    ("25ms_15s", 25.0, 15.0),
    ("25ms_30s", 25.0, 30.0),
    ("28.6ms_15s", 28.6, 15.0),
    ("28.6ms_30s", 28.6, 30.0),
    ("20ms_30s", 20.0, 30.0),
)

base = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51")
cases = [
    ("Base DP8", base / "base_dp8/p32/base_dp8_p32"),
    ("HiSparse DP8", base / "hisparse_dp8/p32/hisparse_dp8_p32"),
    ("UKV Opt Base (c4k)", base / "ukv_tp4/p32_r12_opt"),
    ("+ WP-P1/P2 (c4k+SJF)", base / "ukv_tp4/p32_r12_popt_c4k"),
    ("+ WP-P3 (c2k+SJF)", base / "ukv_tp4/p32_r12_popt_c2k"),
    ("+ WP-P4 (c2k+SJF+MinL)", base / "ukv_tp4/p32_r12_popt_c2k_minl"),
    ("c1k+SJF+MinL", base / "ukv_tp4/p32_r12_popt_c1k_minl"),
]

for skip_s, title in [(900.0, "STEADY [900, 1800)s"), (0.0, "FULL [0, 1800)s")]:
    print(f"=== {title} ===")
    for name, cdir in cases:
        res = a12.analyze_case(str(cdir), skip_s=skip_s)
        sla = res["joint_sla"]
        print(
            f"{name:24s} | "
            f"20ms&10s: {sla['20ms_10s']['joint_goodput_tok_s']:6.1f} ({sla['20ms_10s']['joint_attainment_pct']:5.1f}%) | "
            f"25ms&15s: {sla['25ms_15s']['joint_goodput_tok_s']:6.1f} ({sla['25ms_15s']['joint_attainment_pct']:5.1f}%) | "
            f"25ms&30s: {sla['25ms_30s']['joint_goodput_tok_s']:6.1f} ({sla['25ms_30s']['joint_attainment_pct']:5.1f}%) | "
            f"28.6ms&30s: {sla['28.6ms_30s']['joint_goodput_tok_s']:6.1f} ({sla['28.6ms_30s']['joint_attainment_pct']:5.1f}%)"
        )
EOF
```

---

## 5. 验收门控与预期基线对照

### 5.1 必检门控（Go/No-Go）

1. **全路由正确性**：开跑前自动验证全路由 `Compute 19 * 27` 返回 `513`（`Base/HiSparse` 4 条路由、`UKV` 8 条 P→D 路由 100% PASS）。
2. **零错零抢占**：`error_records == 0`、`agg_preemptions == 0`、`status.json` 中 `status == "completed"` 且 `client_returncode == 0`。
3. **MTP 接受长度对齐**：各组在线 `accept_len` 位于 `1.86–1.88`（验证 P 端第 78 层 MTP 正常喂给 D 端）。
4. **UKV 优化生效日志核验**：
   - `decode_pp0.log`：无 `Humming MoE grids use 77`，存在 `Captured monolithic full-step UKV CUDA graph ... next_n=2` 与 `nvls_multimem=True`；
   - `prefill_dp0_pp0.log`：`max_num_batched_tokens` 与目标 `p_chunk` 一致；
   - `store/master.log`：MooncakeStore 4×600 GB 零淘汰。

### 5.2 预期参考数值（单次运行正常波动约 `±2%–3%`）

**稳态窗口 `[900, 1800)s`**：

| 配置 | 完成请求 | `TTFT` 均/`p50`/`p90`/`p95` (`s`) | `ITL` (`ms`) | 服务端生成 (`tok/s`) | `20ms∧10s` Goodput *(达标)* | `25ms∧15s` Goodput *(达标)* | `25ms∧30s` Goodput *(达标)* | `28.6ms∧30s` Goodput *(达标)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base DP8` | `431` | `15.12 / 6.70 / 33.35 / 64.34` | `18.83` | `574.7` | `351.6 (62.6%)` | `456.9 (79.6%)` | `506.4 (88.4%)` | `506.4 (88.6%)` |
| `HiSparse DP8` | `438` | `11.11 / 6.25 / 19.95 / 43.99` | `21.80` | `574.2` | `29.6 (4.1%)` | `448.6 (82.0%)` | `520.0 (90.0%)` | `524.9 (92.9%)` |
| `UKV Opt Base (c4k)` | `437` | `16.18 / 11.87 / 26.44 / 47.91` | `17.38` | `574.3` | `128.7 (28.6%)` | `384.3 (74.6%)` | `491.2 (90.2%)` | `491.6 (90.4%)` |
| `+ WP-P1/P2 (c4k+SJF)` | `436` | `14.43 / 11.84 / 18.35 / 25.92` | `17.40` | `581.0` | `136.0 (28.4%)` | `417.6 (76.4%)` | `542.6 (95.4%)` | `543.0 (95.9%)` |
| `+ WP-P3 (c2k+SJF)` | `447` | `12.59 / 9.02 / 15.43 / 29.79` | `17.56` | `598.2` | `292.5 (56.1%)` | `469.8 (88.4%)` | `556.0 (94.6%)` | `556.2 (95.1%)` |
| **`+ WP-P4 (c2k+SJF+MinL)`** | **`445`** | **`12.08 / 8.56 / 15.85 / 25.31`** | **`17.44`** | **`595.0`** | **`300.3 (62.2%)`** | **`466.9 (88.8%)`** | **`551.5 (94.4%)`** | **`552.2 (94.8%)`** |
| `c1k+SJF+MinL` | `420` | `20.16 / 8.98 / 43.48 / 89.78` | `17.08` | `546.4` | `229.3 (53.1%)` | `348.3 (74.3%)` | `452.8 (85.2%)` | `453.0 (85.5%)` |

**全窗口 `[0, 1800)s`**：

| 配置 | 完成请求 | `TTFT` 均/`p50`/`p90`/`p95` (`s`) | `ITL` (`ms`) | 服务端生成 (`tok/s`) | `20ms∧10s` Goodput *(达标)* | `25ms∧15s` Goodput *(达标)* | `25ms∧30s` Goodput *(达标)* | `28.6ms∧30s` Goodput *(达标)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base DP8` | `927` | `15.90 / 7.31 / 35.60 / 64.67` | `18.96` | `598.3` | `329.5 (55.3%)` | `443.1 (74.7%)` | `516.7 (87.1%)` | `516.7 (87.2%)` |
| `HiSparse DP8` | `946` | `11.71 / 6.62 / 21.23 / 40.21` | `22.14` | `592.8` | `17.5 (3.5%)` | `466.4 (79.9%)` | `542.3 (89.2%)` | `548.2 (92.5%)` |
| `UKV Opt Base (c4k)` | `953` | `15.95 / 11.72 / 25.75 / 44.77` | `17.89` | `604.1` | `153.3 (28.0%)` | `427.0 (72.9%)` | `540.8 (88.9%)` | `544.4 (90.2%)` |
| `+ WP-P1/P2 (c4k+SJF)` | `959` | `15.13 / 12.10 / 21.43 / 28.27` | `17.81` | `610.5` | `137.0 (24.0%)` | `427.4 (73.4%)` | `580.0 (93.8%)` | `582.1 (95.1%)` |
| `+ WP-P3 (c2k+SJF)` | `994` | `12.75 / 9.09 / 18.53 / 31.76` | `18.20` | `632.2` | `304.8 (51.7%)` | `512.2 (85.2%)` | `595.2 (92.7%)` | `597.1 (93.6%)` |
| **`+ WP-P4 (c2k+SJF+MinL)`** | **`992`** | **`12.47 / 8.71 / 17.14 / 33.73`** | **`18.08`** | **`631.4`** | **`321.2 (55.4%)`** | **`498.8 (85.0%)`** | **`590.3 (92.3%)`** | **`595.6 (93.5%)`** |
| `c1k+SJF+MinL` | `898` | `22.19 / 9.15 / 57.15 / 95.57` | `17.39` | `562.6` | `247.6 (50.5%)` | `370.0 (71.7%)` | `465.6 (82.2%)` | `465.8 (82.4%)` |
