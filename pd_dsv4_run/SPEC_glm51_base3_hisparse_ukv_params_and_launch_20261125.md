# GLM-5.1-FP8（78 层, No-MTP）Base3 / HiSparse / UKV 参数配置与启动脚本规范（Spec）

- **文档版本**：2026-11-25（收口 `humming 0.1.18`、No-MTP、Route 2 NVLS Multicast v3 + P0+P1 全 6 档实测主线）
- **适用模型**：`zai-org/GLM-5.1-FP8`（`GlmMoeDsaForCausalLM`，78 层全同构无压缩稀疏 MLA，`index_topk=2048`，最大上下文 `202,752`）
- **适用范围**：16 卡 `1P1D` 离线定批（Fixed-BS Decode ITL / Cold Prefill）与 64 卡 `4P4D` / 128 卡双集群并行在线 AgentX 压测
- **前序历史 Spec（MTP `k=2` + `humming 0.1.6` 时期）**：[`BASELINE_NIXL_SPEC_glm51_20261120.md`](BASELINE_NIXL_SPEC_glm51_20261120.md)

---

## 1. 硬件环境与三条实验线总览

### 1.1 同构集群资源拓扑

两套独立同构 64 卡集群（合计 128 × NVIDIA H20-3e 141 GB GPU，单机 NV18 全互联，每机 8 × 400 GbE RoCEv2 `mlx5_bond_{1..8}`，每机 `~2.2 TB` 主机内存，SSH 端口 `36022`）：

| 集群 | 组别代号 | Pair / 节点分配（8 台 × 8 卡 = 64 卡） |
| :--- | :---: | :--- |
| **Cluster 1** | `S` | `g1`: `28.12.27.89` + `28.12.130.156` · `g2`: `28.12.25.24` + `28.12.131.237`<br>`g3`: `28.12.131.123` + `28.12.24.176` · `g4`: `28.12.129.138` + `28.12.26.16` |
| **Cluster 2** | `H2` | `h1`: `28.12.25.175` + `28.12.25.81` · `h2`: `28.12.128.166` + `28.12.131.87`<br>`h3`: `28.12.25.88` + `28.12.130.121` · `h4`: `28.12.129.189` + `28.12.24.101` |

> **布局映射差异**：
> - **HiSparse（分机 P/D）**：前 4 台主机运行 4 个独立 Prefill 引擎，后 4 台主机运行 4 个独立 Decode 引擎；
> - **Base3 / UKV（跨双机共置 P/D）**：每对双机 `(host_a, host_b)` 构成一个 `1P1D` 单元，每机 GPU `0..3` 运行 Prefill、GPU `4..7` 运行 Decode（`PP0` 在 `host_a`，`PP1` 在 `host_b`），使同机 P→D 通过 NVLink / NVSwitch NVLS 直接零主机内存中转拉取 KV。

### 1.2 三条实验线代码树、Python 环境与核心定位

| 实验线 | 典型布局 | 代码树与 Git 基线 | Python 环境 | Runner / MoE | 核心定位 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Base3** | `PP2×TP4`（`40,38`）共置<br>（`1P1D` / `E8m`） | `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` + `_ext`<br>（源：`/dockerdata/wt-ukv-glm51-dp4`，`UNIFIED_KV=0`） | `/dockerdata/ukv3m/venv_hk0118/bin/python`<br>（`humming 0.1.18`） | V1 / `humming` | 无卸载原生基线（剥离并行布局与 UKV 守恒池贡献，D 端全量 KV 常驻 HBM，约 `bs=14` 满） |
| **HiSparse `A8p2`** | P: 单机 `PP2×TP4` (`39,39`)<br>D: 单机 `TP8` | `/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull`<br>（基于 PR #53592 + `BLHNC` 逐层 NIXL 拉取） | `/dockerdata/.vllm_hisparse/bin/python`<br>（`humming 0.1.18` + `/dockerdata/hisparse_run`） | V2 / `humming` | 主机锁页池（`256 GiB /dev/shm`）卸载对照线（P 端传统 `PP2×TP4`） |
| **HiSparse `A8dp8`** | P: 单机 `DP8+EP8` (`PP1×TP1`)<br>D: 单机 `TP8` | 同上（编排位于 `experiments/glm51_hisparse_4p4d_dp8ep8_20261122/scripts12n`） | 同上 | V2 / `humming` | HiSparse 满血对照线（P 端切换 `DP8+EP8` 解除高并发预填充瓶颈，高并发配 `8 TB` Store） |
| **UKV (`NVLS v3 P0+P1`)** | P: 跨双机 `PP2×(DP4+EP4)` (`40,38`)<br>D: 跨双机 `PP2×TP4` (`40,38`) | `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` + `_ext` + `diag_smcut`<br>（源：`/dockerdata/wt-ukv-glm51-dp4`，分支 `ukv-glm51-dp4ep4`，commit `f9e283e3aa`） | `/dockerdata/ukv3m/venv_hk0118/bin/python`<br>（`humming 0.1.18`） | V1 / `humming` | 统一显存池终版主线（Route 2 NVLS 硬件组播 `CTA=4` + 跨 TP topk 组播 + SM90 PDL + 全层单图防抖动 P0 + 扩容 P1 `r=0.12, d_util=0.93, wm=0.02`） |

---

## 2. 公共对齐参数（三线严格锁死）

| 类别 | 参数 / 环境变量 | 统一取值 | 说明 |
| :--- | :--- | :--- | :--- |
| **模型权重** | `MODEL_PATH` | `/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db` | 142 分片 `704.23 GiB`，served name 统一 `glm-5.1` |
| **模型元数据** | `--max-model-len` / `--reasoning-parser` / `--kv-cache-dtype` | `202752` / `glm45` / `fp8_ds_mla` | 禁用任何 `retention`（GLM-5.1 无 SWA/Mamba 组） |
| **投机解码** | No-MTP | **关闭**（无 `--speculative-config`） | 保留 `VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1` |
| **MoE 与 GEMM** | `--moe-backend` / `VLLM_HUMMING_INPUT_QUANT_CONFIG` / `VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER` | `humming` (`0.1.18`) / `{"dtype":"float8e4m3","group_size":0}` / `0` | 禁用 FlashInfer FP8（缺 cubin）；D 端统一 `indexed` GEMM |
| **网络与 RDMA** | `NCCL_SOCKET_IFNAME` / `NCCL_IB_GID_INDEX` / `DEVS_8NIC` / `NIXL_BACKEND` | `bond1` / `3` / `mlx5_bond_{1..8}` / `UCX` | `PYTHONHASHSEED=0` 保证跨 P 块哈希一致 |
| **全局前缀池** | `MooncakeStore` 租约 & 分片大小 | `--default_kv_lease_ttl 60000`, `MC_MAX_MR_SIZE=1073741824` | `60 s` 租约防大前缀回读 `-707 LEASE_EXPIRED`；`P64–P256`: `1.8–2.4 TB`，`P320/P384`: `3.6–8.0 TB` |
| **在线压测客户端** | AIPerf `inferencex-agentx-mvp` | 数据集 `semianalysisai/cc-traces-weka-062126-256k`（SHA256 `e39cd2ff...`）<br>`--max-context-length 200000`, `--random-seed 42`, `--benchmark-duration 1800.0`, `--benchmark-grace-period 600.0`, `--use-server-token-count`, `--burst-phase-starts` | 客户端环境 `/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python`；主稳态统计窗统一取 `prof-rel [900, 1800)s` |
| **离线定批口径** | `72K` 唯一冷 Prompt | `prompt_len=72000`, `ignore_eos=True`, `temperature=0.6`, 稳态测窗 `20.0 s` | 先冷预热进 P 端 MooncakeStore 再固定 `bs` 注入 D |

---

## 3. Base3 / HiSparse / UKV 核心参数全景对照表

| 参数维度 | **Base3 (`Non-UKV`)** | **HiSparse `A8p2`** | **HiSparse `A8dp8`** | **UKV (`NVLS v3 P0+P1`)** |
| :--- | :--- | :--- | :--- | :--- |
| **P 并行拓扑** | 跨双机 `PP2×TP4` (`40,38`) | 单机 `PP2×TP4` (`39,39`) | 单机 `DP8+EP8` (`PP1×TP1`) | 跨双机 `PP2×(DP4+EP4)` (`40,38`) |
| **D 并行拓扑** | 跨双机 `PP2×TP4` (`40,38`) | 单机 `PP1×TP8` | 单机 `PP1×TP8` | 跨双机 `PP2×TP4` (`40,38`) |
| **P `gpu_mem_util` / `chunk` / `max_seqs`** | `0.90` / `8192` / `128` | `0.90` / `8192` / `128` | `0.95` / `4096` / `128` | `0.94` / `4096` / `128` |
| **D `gpu_mem_util` / `chunk` / `max_seqs`** | `0.90` / `2048` / `256` | `0.93` / `2048` / `256` | `0.93` / `2048` / `256` | **`0.93`** *(旧 `0.90`)* / `2048` / `128` |
| **D `--watermark`** | `0.05` | `0.05` | `0.05` | **`0.02`** *(旧 `0.05`)* |
| **P / D Prefix Caching** | P: `on` / D: `on` | P: `on` / D: `on` | P: `on` / D: `on` | P: `on` / D: `off` (`--no-enable-prefix-caching`) |
| **P / D Humming GEMM Type** | P: `indexed` / D: `indexed` | P: `indexed` / D: `indexed` | P: `auto` (`EP=1`) / D: `indexed` (`EP=0`) | P: `auto` (`EP=1`) / D: `indexed` (`EP=0`) |
| **P Workspace Factor** | `VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2` | 默认 | `--attention-config '{"sparse_mla_prefill_workspace_factor":2}'` | `VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2` |
| **P KV Layout** | 默认 | `VLLM_KV_CACHE_LAYOUT=BLHNC` | `VLLM_KV_CACHE_LAYOUT=BLHNC` | Packed C4A + `page_size=16` + `C4A_PERMUTE=1` |
| **卸载介质与容量策略** | 无卸载（全量 HBM，~14 条/D 满） | `/dev/shm` `256 GiB` 主机锁页池 + GPU 热缓存 `4096` tok/req | 同左（`31–33.5` 条/D 满） | 同机 P 显存池 + **NVLS 硬件组播**，`ratio=0.12` *(旧 `0.20`)*，Token Buffer `1024` 槽（`~40–48` 条/D） |
| **D 端 KV Connector** | `NixlConnector (consumer)` | `Multi[Nixl(consumer), HiSparse(both, 256G)]` | 同左（`nostore`） | `NixlConnector (consumer, num_threads=0, prog_thread=false)` |
| **P 端 KV Connector** | `Multi[MooncakeStore(both), Nixl(producer)]` | 同左 | 同左 | `Multi[Nixl(producer), MooncakeStore(both, save_on_finalize=true, lookup_rpc_port=11+r)]` |
| **D 端 CUDA Graph** | `FULL_AND_PIECEWISE`<br>`[1..16,18,20,24,28,32,48,64]` | `FULL_DECODE_ONLY`<br>`[1,4,8,16,32,64,96,128,160,192,224,256]` *(定批用密桶)* | `FULL_DECODE_ONLY`<br>`[1,4,8,16,32,64,96,128,160,192,224,256]` | `FULL_AND_PIECEWISE` + **Full-Step Monolithic Graph**（128 槽单桶），`[1..32,36,40,44,48,56,64]` |
| **SM 预留（P / D）** | `0 / 0` | `0 / 0` | `0 / 0` | P: `SMCUT_RESERVE=4` (`cublas_factor=1`, `CTA=4`, MPS 4 隔离实例) / D: `1` |
| **前端路由代理** | `scripts12n/mc_proxy.py` | `scripts12n/mc_proxy.py` (`--prefill-routing session --decode-routing least_loaded`) | `mc_proxy.py` + `--prefiller-dp-size 8` | `scripts3m/ukv_pair_proxy_rs.py` (`--prefillers-per-decoder 4 --pair-decode --token-aware-least-loaded`) |

---

## 4. 三条实验线详细配置与启动脚本

### 4.1 Base3（`Non-UKV PP2×TP4 + NIXL`）

Base3 与 UKV 共享 `kc1_glm_p16_dp4` 代码树和 `venv_hk0118` 环境，通过显式关闭 `UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0` 作为严格同构的非卸载对照基线。

#### 4.1.1 一键离线定批脚本（Decode Fixed-BS & Prefill Fixed-BS）

```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python

# 1) 1P1D Decode 固定 bs（72K 上下文, bs=2..16, bs=8 抓 torch.profiler）
$PY -u /dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_tier1_hg18_vs_base_c2.py \
  --mode base3_pp2 \
  --host-a 28.12.25.88 --host-b 28.12.130.121 \
  --proxy-port 18404 \
  --tag A4_base3_pp2_4038_nomtp_prof8 \
  --pp-partition 40,38 \
  --levels 2,4,6,8,12,16 \
  --profile-bs 8

# 2) 1P1D Prefill 固定 bs 对照（72K 冷 Prefill, P-only + E2E）
$PY -u /dockerdata/ukv3m/agentx_repro/scripts3m/bench_prefill_bs_ukv_vs_base3_c2.py \
  --mode base3_pp2 \
  --host-a 28.12.25.88 --host-b 28.12.130.121 \
  --proxy-port 18420 \
  --tag Base3_pp2_4038_prefill \
  --pp-partition 40,38
```

#### 4.1.2 底层展开启动命令（每对双机 `host_a = PP0 (rank 0)`, `host_b = PP1 (rank 1)`）

```bash
# 公共环境（host_a 与 host_b 均需导出）
export PYTHONPATH="/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4:/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600
export NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1
export VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax
export VLLM_PP_LAYER_PARTITION=40,38 VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2
export VLLM_HUMMING_MOE_GEMM_TYPE=indexed
export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824
export UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0
export NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all
export UCX_NET_DEVICES=mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1
unset VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT VLLM_PREFIX_CACHE_RETENTION_INTERVAL

MODEL_PATH=/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db
VLLM_PY=/dockerdata/ukv3m/venv_hk0118/bin/python

# 1) Prefill（GPU 0,1,2,3；host_a 加 --port 8100，host_b 加 --headless）
export VLLM_HOST_IP="<THIS_HOST_IP>" VLLM_NIXL_SIDE_CHANNEL_HOST="<HOST_A_IP>" VLLM_NIXL_SIDE_CHANNEL_PORT=5559
$VLLM_PY -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-5.1 --trust-remote-code --reasoning-parser glm45 \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 --enable-chunked-prefill \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 0,1,2,3 \
  --distributed-executor-backend mp --nnodes 2 --node-rank <0|1> \
  --master-addr "<HOST_A_IP>" --master-port 29500 [--port 8100 | --headless] \
  --seed 42 --no-enable-log-requests --host 0.0.0.0 \
  --max-num-batched-tokens 8192 --enable-prefix-caching --gpu-memory-utilization 0.90 \
  --max-num-seqs 128 --enforce-eager --moe-backend humming \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'

# 2) Decode（GPU 4,5,6,7；host_a 加 --port 8200，host_b 加 --headless）
export VLLM_HOST_IP="<THIS_HOST_IP>" VLLM_NIXL_SIDE_CHANNEL_HOST="<HOST_A_IP>" VLLM_NIXL_SIDE_CHANNEL_PORT=5659
export VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1
$VLLM_PY -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-5.1 --trust-remote-code --reasoning-parser glm45 \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 --enable-chunked-prefill \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 4,5,6,7 \
  --distributed-executor-backend mp --nnodes 2 --node-rank <0|1> \
  --master-addr "<HOST_A_IP>" --master-port 29600 [--port 8200 | --headless] \
  --seed 42 --no-enable-log-requests --host 0.0.0.0 \
  --enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 256 \
  --gpu-memory-utilization 0.90 --watermark 0.05 --moe-backend humming \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,24,28,32,48,64],"max_cudagraph_capture_size":64}' \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
```

---

### 4.2 HiSparse（`A8p2` 与 `A8dp8` · `hisparse_pp_pull` + `host_pool_gib=256`）

HiSparse 运行在 `/dockerdata/.vllm_hisparse/bin/python`（V2 Runner）上，挂载 `/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull` 与 `/dockerdata/hisparse_run` 运行时（新版 `libstdc++`、`gcc-13` shim 与 DeepGEMM 缓存）。

#### 4.2.1 离线 1P1D 定批脚本（`N5_hs_nomtp`）

```bash
/dockerdata/ukv3m/venv_hk0118/bin/python -u /dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_glm51_1p1d.py \
  --mode hisparse_nomtp \
  --host-a 28.12.27.89 --host-b 28.12.130.156 \
  --proxy-port 18205 \
  --tag N5_hs_nomtp \
  --run-root /dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_gates_20261121 \
  --levels 4,8,12,16,20,24,28,32,36 \
  --no-profile
```

#### 4.2.2 64 卡 `4P4D` 一键编排脚本：布局 `A8p2`（`P: PP2×TP4`, `D: TP8`）

现成脚本位于 `/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_20261120/run_glm51_hisparse_4p4d_a8p2_nomtp_p192.sh`：

```bash
#!/usr/bin/env bash
set -euo pipefail

EXP=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_20261120
SC="$EXP/scripts12n"
RUN_DIR=/dockerdata/ukv3m/agentx_repro/runs12n/glm51_hisparse_4p4d_A8p2_nomtp_humming_u93_wm05_nostore_p192_20261122
mkdir -p "$RUN_DIR" /dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache

export MODEL_PATH=/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db
export DATASET_DIR=/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740
export AIPERF_DATASET_MMAP_BASE_PATH=/dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
export AGX_STORE_PAIR_POOLS=1
export AGX_STORE_SHARD_POOL="450 GB"
export MAIN_P_EXTRA_ENV="VLLM_PP_LAYER_PARTITION=39,39 VLLM_KV_CACHE_LAYOUT=BLHNC"

export UKV_OVERRIDE_ENV="UKV_STACK=main \
MODEL_PATH=$MODEL_PATH \
MAIN_MODEL_KIND=glm51 \
MAIN_SERVED_MODEL=glm-5.1 \
MAIN_PD_TRANSPORT=nixl \
MAIN_RUNNER_V2=1 \
MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull \
MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_HS_RUNTIME=/dockerdata/hisparse_run \
MAIN_EP=0 \
MAIN_P_MOE=humming \
MAIN_D_MOE=humming \
MAIN_P_W4A8=1 \
MAIN_D_W4A8=1 \
MAIN_HUMMING_GEMM_TYPE=indexed \
MAIN_P_HUMMING_GEMM_TYPE=indexed \
MAIN_KV_DTYPE=fp8_ds_mla \
MAIN_P_GPU_MEM_UTIL=0.90 \
MAIN_D_GPU_MEM_UTIL=0.93 \
MAIN_D_HISPARSE=1 \
MAIN_D_HISPARSE_GIB=256 \
MAIN_D_WATERMARK=0.05 \
MAIN_D_STORE_ROLE=none \
MAIN_SPEC_METHOD=none \
MAIN_MAX_BATCHED_TOKENS=8192 \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_RETENTION=none \
MAIN_RETENTION_CLI=0 \
AGX_STORE_POOL=1800GB \
STORE_LEASE_TTL=60000 \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1"

export RUN_LAYOUT=A8p2
export RUN_LABEL=glm51_4p4d_A8p2_hs_nomtp_hum_u93_wm05_nostore_nixl
SMOKE_HOOK="mkdir -p \"\$CASE_DIR/p0\" && CASE_DIR=\"\$CASE_DIR/p0\" SMOKE_ROUTE=0,0 MAIN_SERVED_MODEL=glm-5.1 \"\$VLLM_PYTHON\" $SC/smoke_3m.py"

exec bash "$SC/run_group.sh" H2 "$RUN_DIR" 192:1800 -- "$SMOKE_HOOK"
```

#### 4.2.3 64 卡 `4P4D` 一键编排脚本：满血布局 `A8dp8`（`P: DP8+EP8`, `D: TP8`）

现成脚本位于 Cluster 1 (`28.12.27.89`) `/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_dp8ep8_20261122/`：
- 全 6 档（`1.8 TB` Store）：`run_glm51_hisparse_4p4d_a8dp8_nomtp_sweep_p64_128_192_256_320_384.sh`
- 高并发无淘汰版（`8 TB` Store = `8 × 1000 GB`）：`run_glm51_hisparse_4p4d_a8dp8_nomtp_store8tb_p320_384.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

EXP=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_dp8ep8_20261122
SC="$EXP/scripts12n"
RUN_DIR=/dockerdata/ukv3m/agentx_repro/runs12n/glm51_hisparse_4p4d_A8dp8_nomtp_humming_p95_d93_wm05_nostore_store8tb_p320_384_20261123
mkdir -p "$RUN_DIR" /dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache

export MODEL_PATH=/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db
export DATASET_DIR=/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740
export AIPERF_DATASET_MMAP_BASE_PATH=/dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"

# P64..P256 可用 AGX_STORE_PAIR_POOLS=1 / "450 GB" / 1800GB；P320/P384 必须扩池防淘汰：
export AGX_STORE_PAIR_POOLS=all
export AGX_STORE_SHARD_POOL="1000 GB"

# PP=1 无层切分；显式 BLHNC 匹配 HiSparse D 布局，workspace_factor=2 回收每 DP 激活显存
export MAIN_P_EXTRA_ENV="VLLM_KV_CACHE_LAYOUT=BLHNC"
export MAIN_P_ATTN_CFG='{"sparse_mla_prefill_workspace_factor":2}'

export UKV_OVERRIDE_ENV="UKV_STACK=main \
MODEL_PATH=$MODEL_PATH \
MAIN_MODEL_KIND=glm51 \
MAIN_SERVED_MODEL=glm-5.1 \
MAIN_PD_TRANSPORT=nixl \
MAIN_RUNNER_V2=1 \
MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull \
MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_HS_RUNTIME=/dockerdata/hisparse_run \
MAIN_P_EP=1 \
MAIN_D_EP=0 \
MAIN_P_MOE=humming \
MAIN_D_MOE=humming \
MAIN_P_W4A8=1 \
MAIN_D_W4A8=1 \
MAIN_P_HUMMING_GEMM_TYPE=auto \
MAIN_HUMMING_GEMM_TYPE=indexed \
MAIN_P_API_SERVERS=1 \
MAIN_KV_DTYPE=fp8_ds_mla \
MAIN_P_GPU_MEM_UTIL=0.95 \
MAIN_D_GPU_MEM_UTIL=0.93 \
MAIN_D_HISPARSE=1 \
MAIN_D_HISPARSE_GIB=256 \
MAIN_D_WATERMARK=0.05 \
MAIN_D_STORE_ROLE=none \
MAIN_SPEC_METHOD=none \
MAIN_MAX_BATCHED_TOKENS=4096 \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_RETENTION=none \
MAIN_RETENTION_CLI=0 \
AGX_STORE_POOL=8000GB \
STORE_LEASE_TTL=60000 \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1"

export RUN_LAYOUT=A8dp8
export RUN_LABEL=glm51_4p4d_A8dp8_hs_nomtp_hum_p95_d93_wm05_nostore_store8tb_nixl
SMOKE_HOOK="mkdir -p \"\$CASE_DIR/p0\" && CASE_DIR=\"\$CASE_DIR/p0\" SMOKE_ROUTE=0:0,0 MAIN_SERVED_MODEL=glm-5.1 \"\$VLLM_PYTHON\" $SC/smoke_3m.py"

exec bash "$SC/run_group.sh" S "$RUN_DIR" 320:1800 384:1800 -- "$SMOKE_HOOK"
```

#### 4.2.4 HiSparse `A8dp8` 底层展开命令明细

```bash
# 公共环境变量
export PYTHONPATH=/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull
export LD_LIBRARY_PATH="/dockerdata/hisparse_run/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="/dockerdata/hisparse_run/gccshim:$PATH"
export DG_JIT_CACHE_DIR=/dockerdata/hisparse_run/dg_cache DG_CACHE_DIR=/dockerdata/hisparse_run/dg_cache
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1
export PYTHONHASHSEED=0 VLLM_HOST_IP="<THIS_HOST_IP>" VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
export NCCL_SOCKET_IFNAME=bond1 NCCL_IB_GID_INDEX=3
export MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824
export NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all
export UCX_NET_DEVICES=mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1
unset VLLM_PREFIX_CACHE_RETENTION_INTERVAL

HS_PY=/dockerdata/.vllm_hisparse/bin/python
MODEL_PATH=/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db

# 1) Prefill（单机 8 卡 DP8+EP8；端口 p0..p3 = 8100..8103，side_port = 5559,5569,5579,5589）
export VLLM_KV_CACHE_LAYOUT=BLHNC VLLM_HUMMING_MOE_GEMM_TYPE=auto
export VLLM_NIXL_SIDE_CHANNEL_HOST="<P_HOST_IP>" VLLM_NIXL_SIDE_CHANNEL_PORT=5559
unset VLLM_PORT
$HS_PY -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-5.1 --trust-remote-code --reasoning-parser glm45 \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 --enable-chunked-prefill \
  --tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 8 \
  --api-server-count 1 --enable-expert-parallel --no-async-scheduling \
  --seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8100 \
  --max-num-batched-tokens 4096 --enable-prefix-caching --gpu-memory-utilization 0.95 \
  --max-num-seqs 128 --enforce-eager --moe-backend humming \
  --attention-config '{"sparse_mla_prefill_workspace_factor":2}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'

# 2) Decode（单机 8 卡 TP8 + HiSparse 256 GiB；端口 d0..d3 = 8200..8203，side_port = 5659,5669,5679,5689）
echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true
export VLLM_HUMMING_MOE_GEMM_TYPE=indexed
export VLLM_NIXL_SIDE_CHANNEL_HOST="<D_HOST_IP>" VLLM_NIXL_SIDE_CHANNEL_PORT=5659
VLLM_PORT=30000 $HS_PY -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-5.1 --trust-remote-code --reasoning-parser glm45 \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 --enable-chunked-prefill \
  --tensor-parallel-size 8 --seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8200 \
  --enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 256 \
  --gpu-memory-utilization 0.93 --watermark 0.05 --moe-backend humming \
  --distributed-executor-backend mp \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,4,8,16,32,64,96,128,160,192,224,256]}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"},{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":256}}]}}'
```

---

### 4.3 UKV（`DP4+EP4 → PP2×TP4` · Route 2 NVLS Multicast v3 + P0+P1 终版主线）

#### 4.3.1 源码、扩展与特性基线

- **Git Worktree / 分支 / 提交**：`/dockerdata/wt-ukv-glm51-dp4`（`ukv-glm51-dp4ep4`，最新提交 `f9e283e3aa`）
- **集群部署树（全 16 节点 MD5 同步一致）**：
  - `PYTHONPATH="/dockerdata/ukv3m/agentx_repro/diag_smcut:/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4:/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext"`
- **核心架构特性清单**：
  1. **Route 2 NVLS Hardware Multicast (`v3, CTA=4`)**：每张 P 卡仅驻留 1 个共享 `PeerFetchProducerHost`（4 CTA），通过 `cuMulticast*` + UDS `SCM_RIGHTS` broker + `multimem.st.relaxed.sys.global.v4.f32` 将 4 路 TP 扇出折叠为 `1×` NVLink TX 流量，同时将 P 端 `SMCUT_RESERVE` 从 `16` 压至 `4` SM（`SMCUT_CUBLAS_FACTOR=1`）；
  2. **跨 TP top-k 对齐 + SM90 PDL**：D 端 4-GPU NVLS 组播 TP0 `topk_indices` 至 TP1..3（跳过从卡 indexer 计算），并与 `cooperative_topk_pdl → bcast → DPM` 形成 SM90 PDL 流水；
  3. **Decode P0–P9b + 全图防抖动（P0）**：全层单图（`UNIFIED_KV_FULL_STEP_GRAPH=1`）+ 抓手 1（`tokbuf_fill` 延后至 `post_moe` 低 SM 窗）+ 抓手 2（DPM 死写裁剪 & `kLrfu` 特化）+ 抓手 3（Q-absorb 与 DPM 并发）+ `_MAX_FULL_STEP_GRAPHS=128` & 单桶 `dpm_active_pages=page_stride` 消除在线图重捕获抖动；
  4. **双端容量释放（P1）**：`ratio=0.12` + `d_util=0.93` + `d_watermark=0.02` + `p_util=0.94` + 代理 `decode_token_soft_cap=3,200,000` / `dp_kv_token_soft_cap=900,000`，配合 `--pool-all-hosts` 支持 8 机均匀挂载 `3.6 TB / 4.4 TB` RDMA Store 池。

#### 4.3.2 离线 1P1D 定批脚本（Decode Fixed-BS up to `bs=48`）

```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python

# UKV NVLS v3 P0+P1 (r=0.12, d_util=0.93, p_util=0.94, wm=0.02, bs=16..48)
$PY -u /dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_tier1_hg18_vs_base_c2.py \
  --mode ukv_tier1_hg18 \
  --host-a 28.12.129.189 --host-b 28.12.24.101 \
  --proxy-port 8423 \
  --tag P0P1_nvls_cta4_r12_d93_p94_wm02 \
  --run-root /dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_nvls_p0p1_gate_v2_20261124 \
  --pp-partition 40,38 \
  --levels 16,24,32,40,48 \
  --p0p1 --nvls --persistent-ctas 4 --smcut-reserve 4 --smcut-cublas-factor 1 \
  --ratio 0.12 --p-util 0.94 --d-util 0.93 --d-watermark 0.02 \
  --accuracy-check --no-profile
```

> *若复现前序 `UKV Final (CTA=3, r=0.20, d_util=0.90)`*：去掉 `--nvls --smcut-reserve 4 --smcut-cublas-factor 1`，改为 `--persistent-ctas 3 --ratio 0.20 --d-util 0.90 --d-watermark 0.05`。

#### 4.3.3 64 卡 `4P4D` / 128 卡双集群全 6 档一键启动脚本（`run_4p4d_glm51_dp4.py`）

驱动脚本 `/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py` 自动完成：① 全节点清理；② 启动每机 4 个隔离 MPS 守护进程（`/tmp/ukv-mps-dp{0..3}`）；③ 拉起共享 `mooncake_master`（`:50061`, `lease_ttl=60000ms`）与 4 机或 8 机（`--pool-all-hosts`）RDMA 池（端口 `19552..19559`）；④ 并行拉起 16 个 P + 4 个 D 引擎；⑤ 拉起 `ukv_pair_proxy_rs.py` 并完成 16 路 `19*27=513` 精度与 Peer-Fetch 预热注册；⑥ 启动 AIPerf 压测与 30 s 周期服务端指标采集。

```bash
#!/usr/bin/env bash
set -euo pipefail

PY=/dockerdata/ukv3m/venv_hk0118/bin/python
RUN_SCRIPT=/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py
RUN_ROOT=/dockerdata/ukv3m/agentx_repro/runs4p4d

COMMON_ARGS="\
  --pp-partition 40,38 \
  --ratio 0.12 \
  --p-util 0.94 \
  --d-util 0.93 \
  --d-watermark 0.02 \
  --p-chunk 4096 \
  --no-mtp \
  --c4a-permute 1 \
  --ws-mult 2 \
  --warm-read-chunk 2048 \
  --warm-max-inflight 2 \
  --hg18-decode-opts 1 \
  --max-new-reqs-per-decode-step 2 \
  --decode-token-soft-cap 3200000 \
  --dp-kv-token-soft-cap 900000 \
  --handoff-inflight-soft-cap 10 \
  --duration 1800 --grace 600 \
  --nvls --persistent-ctas 4 --smcut-reserve 4 --smcut-cublas-factor 1"

C1_PAIRS="g1:28.12.27.89:28.12.130.156 g2:28.12.25.24:28.12.131.237 g3:28.12.131.123:28.12.24.176 g4:28.12.129.138:28.12.26.16"
C2_PAIRS="h1:28.12.25.175:28.12.25.81 h2:28.12.128.166:28.12.131.87 h3:28.12.25.88:28.12.130.121 h4:28.12.129.189:28.12.24.101"

# 按档位配置 RDMA Store 池容量（防高并发 Store 淘汰）：
# - P64 / P128 / P192 : --pool-gb 450                   (4 x 450GB = 1.8 TB)
# - P256              : --pool-gb 600                   (4 x 600GB = 2.4 TB)
# - P320              : --pool-gb 450 --pool-all-hosts  (8 x 450GB = 3.6 TB)
# - P384              : --pool-gb 550 --pool-all-hosts  (8 x 550GB = 4.4 TB)

# 示例 1：P256（甜点档，Cluster 1）
$PY -u "$RUN_SCRIPT" --tag glm51_ukv_nvls_v3_p0p1_r12_d93_p256 --parallel 256 --front-port 8300 \
  --pool-gb 600 $COMMON_ARGS --pairs $C1_PAIRS

# 示例 2：P320（最高全程吞吐档，Cluster 1，8 机 3.6 TB 池）
$PY -u "$RUN_SCRIPT" --tag glm51_ukv_nvls_v3_p0p1_r12_d93_p320_8x450g --parallel 320 --front-port 8300 \
  --pool-gb 450 --pool-all-hosts $COMMON_ARGS --pairs $C1_PAIRS

# 示例 3：P384（极限并发无淘汰档，Cluster 1，8 机 4.4 TB 池）
$PY -u "$RUN_SCRIPT" --tag glm51_ukv_nvls_v3_p0p1_r12_d93_p384_8x550g --parallel 384 --front-port 8300 \
  --pool-gb 550 --pool-all-hosts $COMMON_ARGS --pairs $C1_PAIRS

# 示例 4：P192 / P128 / P64（Cluster 2，端口 8301 可与 Cluster 1 并行）
$PY -u "$RUN_SCRIPT" --tag glm51_ukv_nvls_v3_p0p1_r12_d93_p192 --parallel 192 --front-port 8301 \
  --pool-gb 450 $COMMON_ARGS --pairs $C2_PAIRS
```

#### 4.3.4 UKV 底层展开命令明细（单个 Pair：`host_a = PP0`, `host_b = PP1`）

```bash
# Step 0: 每机启动 4 个按 DP 隔离的 CUDA MPS 守护进程（防跨 DP 上下文干扰）
for r in 0 1 2 3; do
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp$r/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp$r/log
  rm -rf /tmp/ukv-mps-dp$r && mkdir -p /tmp/ukv-mps-dp$r/{pipe,log}
  setsid nvidia-cuda-mps-control -d < /dev/null > /dev/null 2>&1 &
done

# Step 1: P/D 共享环境变量
export PYTHONPATH="/dockerdata/ukv3m/agentx_repro/diag_smcut:/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4:/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
export NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1
export VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax
export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
export VLLM_PP_LAYER_PARTITION=40,38 VLLM_PP_EXTRA_INFLIGHT_BATCHES=1 VLLM_PP_ASYNC_METADATA=1
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export NIXL_BACKEND=UCX UCX_NET_DEVICES=bond1
export UNIFIED_KV=1 UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16 UNIFIED_KV_RESIDENT_PAGE_RATIO=0.12
export UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0 UNIFIED_KV_REQUIRE_HANDOFF=1
export UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_PEER_FETCH_ROW_ENGINE=auto
export UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1
export UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1
export UNIFIED_KV_STORE_SKIP_LOADED_PREFIX=1 UNIFIED_KV_FIT_CHUNKS_TO_KV=1
export UNIFIED_KV_PERSISTENT_CTAS=4 UNIFIED_KV_ROW_METADATA_MAX_BYTES=125829120
export UNIFIED_KV_NVLS_MULTICAST=1 UNIFIED_KV_NVLS_CTAS=4 UNIFIED_KV_NVLS_GATHER_GRACE_US=100
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
unset VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT VLLM_PREFIX_CACHE_RETENTION_INTERVAL

VLLM_PY=/dockerdata/ukv3m/venv_hk0118/bin/python
MODEL_PATH=/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db

# Step 2: 4 路 DP Prefill（r = 0,1,2,3；node_rank = 0 在 host_a，1 在 host_b；global_node_rank = r*2 + node_rank）
export VLLM_HOST_IP="<THIS_HOST_IP>" VLLM_NIXL_SIDE_CHANNEL_HOST="<HOST_A_IP>" VLLM_NIXL_SIDE_CHANNEL_PORT=$((5559 + r))
export MOONCAKE_CONFIG_PATH=/tmp/mooncake_dp4.json MC_MAX_MR_SIZE=1073741824
export VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS=4 SMCUT_RESERVE=4 SMCUT_CUBLAS_FACTOR=1
export VLLM_DP_MASTER_IP="<HOST_A_IP>" VLLM_DP_MASTER_PORT=29560 VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2
export UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 UNIFIED_KV_STORE_EXPORT=1
export UNIFIED_KV_PRODUCER_C4A_PERMUTE=1 UNIFIED_KV_C4A_PERMUTE_KEYS=evict
export UNIFIED_KV_CTRL_CHANNEL=1 UNIFIED_KV_CTRL_PORT=$((29650 + r*4)) UNIFIED_KV_CMD_PORT=$((29651 + r*4))
export UNIFIED_KV_ASYNC_STEP_REPORT=1 VLLM_ENGINE_SCHEDULE_AHEAD=0 VLLM_PP_EXTRA_INFLIGHT_BATCHES=0
export UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4
export UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1 UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=1024
export UNIFIED_KV_LATE_RECV_POLL=1 UNIFIED_KV_STORE_LOOKUP_PREFETCH=1 VLLM_MOONCAKE_LOAD_RECV_THREADS=4
export UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees,swap_block_keys,evict_c4a_keys
export UNIFIED_KV_PRODUCER_SJF=1 UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S=4096.0
export VLLM_DP_PP_SYNC_BATCH_QUEUE=1 VLLM_PP_MAX_PENDING_SENDS=2 SPARSE_ATTN_INDEXER_DECODE_GRAPH=0
export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp$r/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp$r/log

$VLLM_PY -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-5.1 --trust-remote-code --reasoning-parser glm45 \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 \
  --max-num-batched-tokens 4096 --enable-chunked-prefill \
  --enable-prefix-caching --gpu-memory-utilization 0.94 --max-num-seqs 128 \
  --enforce-eager --no-async-scheduling --seed 42 --no-enable-log-requests \
  --host 0.0.0.0 [--port $((8100 + r)) | --headless] \
  --pipeline-parallel-size 2 --tensor-parallel-size 1 \
  --data-parallel-size 4 --data-parallel-size-local 1 --data-parallel-rank $r \
  --data-parallel-address "<HOST_A_IP>" --data-parallel-rpc-port 29550 \
  --enable-expert-parallel --moe-backend humming --distributed-executor-backend mp \
  --nnodes 8 --node-rank $((r*2 + node_rank)) --master-addr "<HOST_A_IP>" --master-port 29510 \
  --device-ids $r \
  --kv-transfer-config "{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_producer\"},{\"kv_connector\":\"MooncakeStoreConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"save_on_finalize\":true,\"lookup_rpc_port\":$((11 + r))}}]}}"

# Step 3: 1 路 Decode（GPU 4,5,6,7；host_a --port 8200 / host_b --headless；必须 unset MPS）
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
export VLLM_HOST_IP="<THIS_HOST_IP>" VLLM_NIXL_SIDE_CHANNEL_HOST="<HOST_A_IP>" VLLM_NIXL_SIDE_CHANNEL_PORT=5659
export VLLM_HUMMING_MOE_GEMM_TYPE=indexed VLLM_HUMMING_MOE_RESERVED_SMS=1 SMCUT_RESERVE=0
export UNIFIED_KV_ROLE=consumer UNIFIED_KV_PAGE_PLACEMENT=worker
export UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_PREFIX_CACHE_RATIO=0
export UNIFIED_KV_CTRL_CHANNEL=0 UNIFIED_KV_CTRL_PORT=0 UNIFIED_KV_CMD_PORT=0
export UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY=0 UNIFIED_KV_ASYNC_STEP_REPORT=0 VLLM_ENGINE_SCHEDULE_AHEAD=0
export VLLM_V1_PP_DECODE_CADENCE=1 VLLM_LAYOUT_GRAPH_MAX_LAYOUTS=24
export UNIFIED_KV_STAGING_ADDRESSING=token UNIFIED_KV_EVICTION_POLICY=hot UNIFIED_KV_TOKEN_BUFFER_SLOTS=1024
export UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=0
export UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42 UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=192 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=7680
export UNIFIED_KV_STAGING_MAX_DECODE_ROWS=48 UNIFIED_KV_STAGING_PARTITIONS=12
export UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1 UNIFIED_KV_MLA_GRAPH_FRONT=1
export UNIFIED_KV_TOKEN_FUSED_PUBLISH=1 UNIFIED_KV_NIXL_COALESCE_REGIONS=1
export VLLM_NIXL_ENABLE_PROG_THREAD=0 UNIFIED_KV_NIXL_BG_PULL_THREAD=1
export UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0 UNIFIED_KV_WARM_FRAME_CHUNK=256
export UNIFIED_KV_WARM_READ_CHUNK=2048 UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=2
export UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1 UNIFIED_KV_NIXL_BG_BUILD_DESCS=1
export UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP=2 UNIFIED_KV_NIXL_NONBLOCK_NOTIF_POLL=1
export UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1 UNIFIED_KV_PP_STACKED_BLOCK_TABLE_SHADOW=1
export UNIFIED_KV_TOKEN_ROWS_MULTI_CTA=1 VLLM_BREAKABLE_CUDAGRAPH_COMPILE=1
export UNIFIED_KV_DETECT_PUBLISH_MAP=1 UNIFIED_KV_MLA_SINGLE_PASS=1 UNIFIED_KV_MLA_OVERLAP_Q_ABSORB=1
export UNIFIED_KV_FULL_STEP_GRAPH=1 UNIFIED_KV_DEFER_KV_CACHE_UPDATE=1 UNIFIED_KV_HOIST_TOKBUF_JOIN=1
export UNIFIED_KV_TOPK_DPM_PDL=1 UNIFIED_KV_TOKBUF_FILL_PRIORITY=0 UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe
export UNIFIED_KV_DPM_DEAD_STORE_PRUNE=1
# P0 默认值已在 full_step_graph.py 内置（UNIFIED_KV_MAX_FULL_STEP_GRAPHS=128，page_stride<=16384 单桶锁定）

$VLLM_PY -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-5.1 --trust-remote-code --reasoning-parser glm45 \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 \
  --max-num-batched-tokens 2048 --enable-chunked-prefill \
  --no-enable-prefix-caching --gpu-memory-utilization 0.93 \
  --max-num-seqs 128 --watermark 0.02 --seed 42 --no-enable-log-requests \
  --host 0.0.0.0 [--port 8200 | --headless] \
  --pipeline-parallel-size 2 --tensor-parallel-size 4 --distributed-executor-backend mp \
  --nnodes 2 --node-rank <0|1> --master-addr "<HOST_A_IP>" --master-port 29710 \
  --device-ids 4,5,6,7 --moe-backend humming \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,36,40,44,48,56,64],"max_cudagraph_capture_size":64}' \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"num_threads":0,"enable_prog_thread":false}}'
```

---

## 5. 前端代理、MooncakeStore 与 AIPerf 命令明细

### 5.1 前端路由代理对比

```bash
# 1) HiSparse A8dp8 / A8p2 / Base3：mc_proxy.py（A8dp8 必须加 --prefiller-dp-size 8）
/dockerdata/.vllm_hisparse/bin/python /dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_dp8ep8_20261122/scripts12n/mc_proxy.py \
  --port 8192 \
  --prefiller-hosts <P0> <P1> <P2> <P3> --prefiller-ports 8100 8101 8102 8103 \
  --decoder-hosts <D0> <D1> <D2> <D3>   --decoder-ports 8200 8201 8202 8203 \
  --prefiller-bootstrap-ports 8998 8999 9000 9001 \
  --prefiller-dp-size 8 \
  --prefill-routing session --decode-routing least_loaded --pd-protocol nixl

# 2) UKV 4P4D（16 DP Prefillers -> 4 Paired Decoders）：ukv_pair_proxy_rs.py
/dockerdata/ukv3m/venv_hk0118/bin/python /dockerdata/ukv3m/agentx_repro/scripts3m/ukv_pair_proxy_rs.py \
  --host 0.0.0.0 --port 8300 \
  --prefiller-hosts <A0> <A0> <A0> <A0> <A1> <A1> <A1> <A1> <A2> <A2> <A2> <A2> <A3> <A3> <A3> <A3> \
  --prefiller-ports 8100 8101 8102 8103 8100 8101 8102 8103 8100 8101 8102 8103 8100 8101 8102 8103 \
  --decoder-hosts <A0> <A1> <A2> <A3> --decoder-ports 8200 8200 8200 8200 \
  --prefillers-per-decoder 4 --pair-decode --token-aware-least-loaded \
  --decode-token-soft-cap 3200000 --dp-kv-token-soft-cap 900000 \
  --handoff-inflight-soft-cap 10 --metrics-poll-interval 0.5 \
  --forward-prompt-token-ids --request-log <RUN_DIR>/requests.jsonl
```

### 5.2 MooncakeStore 共享池部署要点

```bash
# Master（位于 Pair 0 host_a）
mooncake_master --rpc_address <MASTER_IP> --rpc_port 50061 --metrics_port 19003 --default_kv_lease_ttl 60000

# Pool Owner（每个挂载节点；端口选 19552..19559 避开 Linux 临时端口段 32768..60999）
MC_MAX_MR_SIZE=1073741824 mooncake_client \
  --host <HOST_IP> --port 19552 \
  --master_server_address <MASTER_IP>:50061 --metadata_server P2PHANDSHAKE \
  --protocol rdma --device_names mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8 \
  --global_segment_size "450 GB"   # P384 8 机用 "550 GB" (4.4 TB)；HiSparse P320/P384 8 机用 "1000 GB" (8 TB)
```

### 5.3 AIPerf AgentX 压测客户端命令（三线完全一致）

```bash
AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true \
AIPERF_DATASET_MMAP_BASE_PATH=/dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache \
/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python -m aiperf profile \
  --scenario inferencex-agentx-mvp \
  --url http://127.0.0.1:<FRONT_PORT> \
  --endpoint-type chat --model glm-5.1 \
  --concurrency <64|128|192|256|320|384> \
  --benchmark-duration 1800.0 --benchmark-grace-period 600.0 \
  --random-seed 42 --use-server-token-count --ui simple \
  --tokenizer zai-org/GLM-5.1-FP8 \
  --request-timeout-seconds 10800 --max-context-length 200000 \
  --num-dataset-entries <64|128|192|256|320|384> \
  --hf-weka-dataset /dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740 \
  --unsafe-override --burst-phase-starts \
  --artifact-dir <RUN_DIR>/perf_out/aiperf
```

---

## 6. 关键约束与防踩坑检查清单

1. **禁止设置 `retention`**：GLM-5.1 无滑窗层，必须保证 `MAIN_RETENTION=none`、`MAIN_RETENTION_CLI=0` 并 `unset VLLM_PREFIX_CACHE_RETENTION_INTERVAL`。
2. **HiSparse P 端布局与 DP 路由**：P 端必须导出 `VLLM_KV_CACHE_LAYOUT=BLHNC`（与 HiSparse D 的 NIXL `compat_hash` 匹配）；`A8dp8` 必须向 `mc_proxy.py` 传递 `--prefiller-dp-size 8`，且 D 端启动前执行 `echo 1 > /proc/sys/vm/compact_memory`。
3. **UKV 显存安全边界**：
   - `p_util` 上限 **`0.94`**（设 `0.96` 会导致 `PP1` 同机 `unified_kv_mps_worker` 在 `cudaDeviceEnablePeerAccess` 触发 OOM）；
   - `d_util` 上限 **`0.93`**（与 `r=0.12, wm=0.02` 搭配通过 `bs=48` 与全 6 档零 OOM 验收）；
   - `UNIFIED_KV_ROW_METADATA_MAX_BYTES=125829120`（`120 MiB` = 31 满长槽/DP，`4×120 < 512 MiB` Host Arena 上限）；
   - `UNIFIED_KV_EVICTION_POLICY=hot` 为 `STAGING_ADDRESSING=token` 配置校验前置项，多生产者模式已在内核路径自动跳过 writeback。
4. **Store 池容量与端口**：
   - 租约必须设 `60000 ms`；
   - `mooncake_client` 端口务必避开 Linux 临时端口段 `32768..60999`（已收口至 `19552..19559`）；
   - `P320` 活跃工作集约 `3.1 TiB`、`P384` 约 `3.7 TiB`，需用 8 机均匀挂载（`--pool-all-hosts` 或 `AGX_STORE_PAIR_POOLS=all`）防止 1.8 TB 池满容淘汰引发 `KV load failure` 与重算雪崩。
5. **UKV 代码同步与防图抖动**：集群 16 节点必须保持 `trees/kc1_glm_p16_dp4`（含 `full_step_graph.py` 128 槽单桶 P0 修复与 `0d824e1132` 空闲 DP 秩 OOM 修复）及 `_ext` 编译产物 MD5 严格一致。

---

## 7. 验收基线参考数据（78 层 GLM-5.1-FP8, No-MTP, `humming 0.1.18`）

### 7.1 16 卡 `1P1D` 离线定批（`72K` 上下文, 单 D `tok/s` / `ITL ms`）

| `bs` | `Base3` (`u=0.90`) | `HiSparse` (`u=0.93`) | `UKV Final` (`CTA=3, r=0.20`) | `UKV NVLS v3 P0+P1` (`CTA=4, r=0.12, d=0.93`) |
| :---: | :---: | :---: | :---: | :---: |
| **8** | `340.7 / 23.48` | `281.8 / 28.39` | `318.7 / 25.10` | — |
| **14** | `447.8 / 31.26` *(满)* | — | — | — |
| **16** | *(满)* | `377.3 / 42.41` | `495.1 / 32.32` | `471.9 / 33.91` |
| **24** | *(满)* | `429.2 / 55.91` | `630.4 / 38.07` | `607.0 / 39.54` |
| **32** | *(满)* | `470.0 / 68.08` | `719.8 / 44.46` | `692.6 / 46.20` |
| **35** | *(满)* | `458.4 / 76.40` *(满)* | — | — |
| **40** | *(满)* | *(满)* | *(满)* | `728.7 / 54.89` |
| **48** | *(满)* | *(满)* | *(满)* | **`808.6 / 59.37`** (`D_kv=91.6%`) |

### 7.2 64 卡 `4P4D` 在线 AgentX 全 6 档稳态对标（`prof-rel [900, 1800)s`）

| 档位 | `HiSparse A8dp8` 4D 稳态 (`tok/s`) / ITL (`ms`) / TTFT p50 (`s`) | **`UKV NVLS v3 P0+P1`** 4D 稳态 (`tok/s`) / ITL (`ms`) / TTFT p50 (`s`) | UKV vs HiSparse 吞吐增益 |
| :---: | :---: | :---: | :---: |
| **`P64`** | `1,087.5` / `31.44` / `3.04` | `1,087.1` / **`28.94`** / `5.85` | `0.0%` |
| **`P128`** | `1,545.8` / `54.04` / `4.60` | **`1,742.8`** / **`40.55`** / `8.75` | **`+12.7%`** |
| **`P192`** | `1,775.7` / `69.95` / `14.49` | **`2,155.7`** / **`53.56`** / **`11.56`** | **`+21.4%`** |
| **`P256`** | `1,784.7` / `75.93` / `48.96` | **`2,414.9`** / **`63.38`** / **`25.96`** | **`+35.3%`** |
| **`P320`** | `1,799.3` *(8TB)* / `72.02` / `102.87` | **`2,469.4`** *(3.6TB)* / **`64.35`** / **`52.88`** | **`+37.2%`** |
| **`P384`** | `1,780.9` *(8TB)* / `72.24` / `141.19` | **`2,466.0`** *(4.4TB)* / **`64.26`** / **`79.25`** | **`+38.5%`** |
