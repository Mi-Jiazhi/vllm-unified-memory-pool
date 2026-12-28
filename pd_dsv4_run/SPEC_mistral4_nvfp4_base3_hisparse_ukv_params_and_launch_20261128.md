# Mistral-Large-4-1T-A52B-NVFP4（72 层, No-MTP）Base3 / HiSparse / UKV 参数配置与启动脚本规范（Spec）

- **文档版本**：2026-11-29（收口 M1/M2 全闭环 + `wt-ukv-glm51-dp4` 全栈优化迁移：NVLS v4 Leader-Only + Decode TP Batch-Split Indexer + WP-O2b CUDA IPC 暖页直拷 + Zero-SM Deferred PP Token Ring + 满 78 SM + P 端 WP-P1~P4 `c2k+SJF+MinL`）
- **适用模型**：`mistralai/Mistral-Large-4-1T-A52B-NVFP4`（`PixtralForConditionalGeneration` / `MistralLarge4ForCausalLM`，`--language-model-only`，72 层 = 63 自有 MLA KV + 9 跨层 KV 共享 `[39,43,...,71] -> L35`；44 自有索引器 + 28 跨层共享索引器；`index_topk=2048`，最大上下文 `202,752`，`568.21 GiB` / 32 分片；ModelOpt `MIXED_PRECISION`：128 路由专家 NVFP4 + Attention/Shared Expert `FP8_PB_WO`）
- **适用范围**：16 卡 `1P1D` 离线定批（72K Fixed-BS Decode ITL / 探顶 / `torch.profiler`）与 32/64 卡 `2P2D` / `4P4D` 在线 AgentX 长上下文压测
- **参考前序文档**：
  - 同构参数模板（GLM-5.1）：[`SPEC_glm51_base3_hisparse_ukv_params_and_launch_20261125.md`](SPEC_glm51_base3_hisparse_ukv_params_and_launch_20261125.md)
  - Mistral-4 UKV M1/M2 与全套优化正式报告：[`REPORT_mistral4_nvfp4_ukv_m1_m2_nvls_v4_20261126.md`](REPORT_mistral4_nvfp4_ukv_m1_m2_nvls_v4_20261126.md)
  - Mistral-4 单机 8 卡 Base3 vs HiSparse 报告：[`REPORT_mistral4_nvfp4_72k_base3_vs_hisparse_20261125.md`](REPORT_mistral4_nvfp4_72k_base3_vs_hisparse_20261125.md)

---

## 1. 与 GLM-5.1 Spec 的核心差异速查（复用必读）

大部分集群、网络、RDMA、MooncakeStore、UKV 守恒池与代理参数均与 GLM-5.1 完全一致；针对 Mistral-Large-4 NVFP4，以下 **6 项专属差异必须严格对齐**：

| 维度 | GLM-5.1-FP8（参考 Spec） | **Mistral-Large-4-1T-A52B-NVFP4（本 Spec 必须项）** |
| :--- | :--- | :--- |
| **模型 CLI 标志** | `--trust-remote-code --reasoning-parser glm45` | **`--tokenizer-mode mistral --config-format mistral --load-format mistral --language-model-only`**（不传 `--reasoning-parser glm45`） |
| **量化与 MoE 环境变量** | `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'` | **必须 `unset VLLM_HUMMING_INPUT_QUANT_CONFIG`**（NVFP4 路由专家在 SM90 上自动走 `Humming W4A16 indexed/auto`，设 FP8 输入量化配置会破坏 NVFP4 路径） |
| **PP2 合法切分** | `VLLM_PP_LAYER_PARTITION=40,38` | **必须 `VLLM_PP_LAYER_PARTITION=35,37`**（唯一帕累托最优合法切分：`L35` 为全部 9 个 KV 共享层锚点强制 `cut <= 35`；`L33/L34` 共享 `L32` 索引器导致 `33,39`/`34,38` 触发 `_check_pp_stage` 非法报错；`32,40` 算力反向过冲且容量缩水 `~20%`） |
| **UKV 代码树与扩展** | `trees/kc1_glm_p16_dp4{,_ext}` | **`trees/kc1_mistral4_p16_dp4{,_ext}`**（源树 `/dockerdata/wt-ukv-mistral4`，分支 `ukv-mistral4-nvfp4`，含跨层 KV/索引器共享全套修复 + `UkvDpmBatchUpdater` 重复 `layer_index` 分桶修复 + 全部 `wt-ukv-glm51-dp4` 最新优化） |
| **D 端 CUDA Graph 桶** | `1..32, 36, 40, ...` | **`list(range(1, 41)) + [48, 64]`**（致密覆盖单波 `bs = 1..40`，确保 `bs = 4..70` 全线命中单体全步图，零 padding 回退台阶） |
| **2026-11-28/29 全栈优化** | 旧 Spec 停留在 NVLS v3 | **默认/推荐全开**：NVLS v4 Leader-Only（`UNIFIED_KV_NVLS_LEADER_ONLY=1`）+ Decode TP Batch-Split Indexer（`UNIFIED_KV_INDEXER_BATCH_SPLIT=1`）+ 同机 CUDA IPC 暖页直拷（`UNIFIED_KV_IPC_WARM_PULL=1`）+ 零 SM PP 令牌环（`VLLM_PP_TOKEN_RING_MODE=deferred`，使 D 端 `VLLM_HUMMING_MOE_RESERVED_SMS=0` 恢复满 78 SM）+ **P 端 `WP-P1~P4`**（`--max-num-batched-tokens 2048`、`SJF_AGING=512.0`、`RUNNING_AGING=0.0`、`MIN_LOAD_TOKENS=512`） |

---

## 2. 六条实验线代码树、环境与产物 MD5 核验

### 2.1 六条实验线总览（含 TP8 / DP8 / PP2×TP4 全拓扑）

| 实验线 | 硬件与拓扑 | 代码树与 Git 源 | Python 环境 | Runner / MoE | 定位与容量上限（72K 冷 Prompt） |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Base3 `PP1×TP8`** | 2 机 16 卡（分机 P/D）<br>P: 单机 `DEP8` · D: 单机 `PP1×TP8` | `/dockerdata/vllm_qwen38_hisparse`<br>（`upstream-vllm/main` + Mistral4/PR #68820/#67240） | `/dockerdata/.vllm_qwen38_hs/bin/python`<br>（`humming 0.1.20`） | V2 / `humming` | 单机 8 卡 TP 无卸载原生基线（D 可用 KV `55.38 GiB` / `1,261K` tok，**`bs=16` 触顶 `543.0 tok/s`**） |
| **HiSparse `PP1×TP8`** | 2 机 16 卡（分机 P/D）<br>P: 单机 `DEP8` · D: 单机 `PP1×TP8` + `256 GiB` 共享 Host 池 | 同上（`MooncakeConnector` + `HiSparseConnector`） | 同上 | V2 / `humming` | 单机 8 卡 TP 主机锁页池卸载基线（GPU `54.75 GiB` + Host `255.9 GiB`，**`bs=64` 平台 `737.7 tok/s / 86.75 ms`**） |
| **Base3 `DP8`** | 2/4 机 16/32 卡（分机 P/D）<br>P: 单机 `DEP8` · D: 单机 `PP1×(DP8+EP8)` | 同上（`MooncakeConnector`，`BLHNC`，`HiSparse=off`） | 同上 | V2 / `humming` | 单机 8 卡 DP Attention 纯 HBM 强基线（与 HiSparse DP8 严格 1-bit 对照，单卡权重 `~100 GiB`、每 DP 秩独立显存池，极长上下文下高并发易触发单秩显存墙） |
| **HiSparse `DP8`** | 2/4 机 16/32 卡（分机 P/D）<br>P: 单机 `DEP8` · D: 单机 `PP1×(DP8+EP8)` + `64 GiB/rank` (`512 GiB/机`) Host 池 | 同上（`MultiConnector[MooncakeConnector, HiSparseConnector]`） | 同上 | V2 / `humming` | 单机 8 卡 DP Attention 最强卸载对照线（每 DP 秩 `64 GiB` 主机锁页池合计 `512 GiB/机`，无 TP 8× 冗余搬运，但单请求截距 ITL 高于 TP4/TP8） |
| **Base3 `PP2×TP4`** | 2 机 16 卡（双机共置 P/D）<br>P/D 均跨双机 `PP2×TP4 (35,37)` | `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4{,_ext}`<br>（源 `/dockerdata/wt-ukv-mistral4`，`UNIFIED_KV=0`） | `/dockerdata/ukv3m/venv_hk0118/bin/python`<br>（`humming 0.1.18`, `mistral_common>=1.13`） | V1 / `humming` | 同构 `PP2×TP4` 无卸载基线（D 可用 KV `2,194K` tok，**`bs=28` 触顶 `656.4 tok/s / 42.66 ms`**） |
| **UKV `NVLS v4 + BSI + IPCW + Deferred`** | 2 机 16 卡（双机共置 `4P+4D/机`）<br>P: `PP2×(DP4+EP4)` · D: `PP2×TP4 (35,37)` | `/dockerdata/ukv3m/agentx_repro/diag_smcut` +<br>`trees/kc1_mistral4_p16_dp4{,_ext}` | `/dockerdata/ukv3m/venv_hk0118/bin/python`<br>（`humming 0.1.18`） | V1 / `humming` | **终版主线**（`ratio=0.20`，D 可用 KV `2,002K` tok，**`bs=70` 无排队峰值 `1,084.6 tok/s / 64.54 ms`**，`bs=72` 撞顶） |

### 2.2 UKV / Base3 `PP2×TP4` 必需二进制产物 MD5 清单（全集群必须逐字节一致）

| 文件路径 | MD5 | 编译/来源说明 |
| :--- | :--- | :--- |
| `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_ext/unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so` | `3c30c4fccb68274a7b04fc50b812af93` | CUDA 13.0 / `sm_90` / `-DUKV_ENABLE_TMA`；含 `UkvDpmBatchUpdater` 共享层分桶 + `ukv_p2p_allgather_kernel` (BSI) + `ukv_ipc_warm_pull_uniform` (WP-O2b) + MTP DPM |
| `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_ext/unified_kv_detect.cpython-312-x86_64-linux-gnu.so` | `1e66c6eba0f5cfb7a0a45caf063cad66` | 含 `ukv_cooperative_topk_pdl` 1D/2D `lengths` 校验 |
| `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_ext/unified_kv_lru.cpython-312-x86_64-linux-gnu.so` | `6622014799e24d8e77871f33fd82d39e` | C++ `WritebackLedger`（28 层双射不变量） |
| `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4/vllm/v1/worker/libpp_token_ring_native.so` | `b96ac407eb016948066b6e3f2efab7f7` | `pp_token_ring_native.cpp` 原生 TCP 侧通道（供 `VLLM_PP_TOKEN_RING_MODE=cpu_gloo_async` 使用） |

- **同步脚本**：`/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/push.sh`（默认同步 `/dockerdata/wt-ukv-mistral4/vllm` + `libpp_token_ring_native.so` 至 `HOSTS`，可通过 `HOSTS="ip1 ip2" bash push.sh` 指定新节点）。
- **新节点快速环境校验**：确保目标节点具备 `/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4`（32 个 `consolidated-*.safetensors` + `params.json` + `tekken.json`）、`/dockerdata/ukv3m/venv_hk0118`、`/root/.local/share/uv/python`、`/dockerdata/ukv3m/agentx_repro/{diag_smcut,trees/kc1_mistral4_p16_dp4,trees/kc1_mistral4_p16_dp4_ext}` 与 `/tmp/killvllm.sh`。

---

## 3. 公共对齐参数与四线全景对照表

### 3.1 公共对齐参数（四线严格锁死）

| 类别 | 参数 / 环境变量 | 统一取值 | 说明 |
| :--- | :--- | :--- | :--- |
| **模型权重** | `MODEL_PATH` | `/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4` | 32 分片 `568.21 GiB`，served name 统一 `mistral-large-4` |
| **Mistral 必选标志** | `MISTRAL_FLAGS` | `--tokenizer-mode mistral --config-format mistral --load-format mistral --language-model-only` | 仅加载文本主干（跳过视觉塔），走 Mistral 原生 `params.json` + `tekken` |
| **KV 与上下文** | `--kv-cache-dtype` / `--max-model-len` | `fp8_ds_mla` / `202752` | 主 KV `656 B/tok`（NoPE 层 128B 置零），索引器 KV `132 B/tok` |
| **投机解码** | No-MTP | **关闭**（无 `--speculative-config`） | 保留 `VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1` |
| **MoE 与 GEMM** | `--moe-backend` / `VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER` | `humming` / `0` | **必须 `unset VLLM_HUMMING_INPUT_QUANT_CONFIG`**；禁用 FlashInfer FP8 |
| **网络与 RDMA** | `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` / `NCCL_IB_HCA` / `NCCL_IB_GID_INDEX` / `NCCL_CUMEM_ENABLE` | `bond1` / `bond1` / `mlx5_bond` / `3` / `0` | `PYTHONHASHSEED=0` 保证跨 P 块哈希一致；8 RDMA 网口 `mlx5_bond_{1..8}` |
| **离线定批口径** | 72K 唯一冷 Prompt | `prompt_len=72000`, `ignore_eos=True`, `temperature=0.6`, 5s 稳态 + 20s 净窗采样 | 每条请求前 ~128 token 唯一防 D 端前缀坍缩 |

### 3.2 六线核心参数对照表

| 参数维度 | **Base3 `PP1×TP8`** | **HiSparse `PP1×TP8`** | **Base3 `DP8`** | **HiSparse `DP8`** | **Base3 `PP2×TP4`** | **UKV 终版主线** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **P 并行拓扑** | 单机 `DEP8` | 单机 `DEP8` | 单机 `DEP8` | 单机 `DEP8` | 跨双机 `PP2×TP4 (35,37)` | 跨双机 `PP2×(DP4+EP4) (35,37)` |
| **D 并行拓扑** | 单机 `PP1×TP8` | 单机 `PP1×TP8` | 单机 `PP1×(DP8+EP8)` | 单机 `PP1×(DP8+EP8)` | 跨双机 `PP2×TP4 (35,37)` | 跨双机 `PP2×TP4 (35,37)` |
| **P `util` / `chunk` / `max_seqs`** | `0.93` / `4096` / `128` | `0.93` / `4096` / `128` | `0.93` / `4096` / `128` | `0.93` / `4096` / `128` | `0.90` / `8192` / `128` | `0.94` / `2048` / `128` |
| **D `util` / `chunk` / `max_seqs` / `wm`** | `0.93` / `2048` / `256` / `0.05` | `0.93` / `2048` / `256` / `0.05` | `0.93` / `2048` / `256` / `0.05` | `0.93` / `2048` / `256` / `0.05` | `0.90` / `2048` / `256` / `0.05` | `0.90` / `2048` / `128` / `0.05` |
| **P / D Prefix Caching** | P: `on` / D: `off` | P: `on` / D: `off` | P: `on` / D: `off` | P: `on` / D: `off` | P: `on` / D: `on` | P: `on` / D: `off` |
| **P / D KV Layout** | `BLHNC` / `BLHNC` | `BLHNC` / `BLHNC` | `BLHNC` / `BLHNC` | `BLHNC` / `BLHNC` | 默认 | Packed C4A (`page=16`) |
| **KV 卸载与热缓存策略** | 无卸载（`bs=16` 满） | `256 GiB` 单机共享 Host 池 | 无卸载（每 DP 秩独立 HBM） | **`64 GiB/rank` (`512 GiB/机`)** Host 池 | 无卸载（`bs=28` 满） | NVLS v4 + CUDA IPC 暖页，`ratio=0.20`（`bs=70` 满） |
| **D 端 CUDA Graph** | `FULL_DECODE_ONLY` | `FULL_DECODE_ONLY` | `FULL_DECODE_ONLY` (`[1..64]` 每 DP 秩) | `FULL_DECODE_ONLY` (`[1..64]` 每 DP 秩) | `FULL_AND_PIECEWISE` | **Monolithic Full-Step Graph** (`1..40,48,64`) |
| **前端路由代理** | `mc_proxy.py` (`--prefiller-dp-size 8 --pd-protocol mooncake`) | 同左 | 同左 | 同左 | `mc_proxy.py` (`--pd-protocol nixl`) | `ukv_pair_proxy_rs.py` (`--prefillers-per-decoder 4`) |

---

## 4. 一键复用脚本与底层展开启动命令

### 4.1 UKV 终版主线（`NVLS v4 + BSI + IPC Warm + Deferred PP Ring`）

#### 4.1.1 一键离线定批 + 精度门禁 + Trace 脚本（推荐直接复用）

```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python
BENCH=/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/bench_fixed_bs_mistral4_ukv_1p1d.py

# 16 卡 1P1D（任意两台空闲 8xH20-3e 节点：HOST_A=PP0, HOST_B=PP1）
$PY -u "$BENCH" \
  --mode ukv_tier1_hg18 \
  --host-a <HOST_A_IP> --host-b <HOST_B_IP> \
  --proxy-port 18525 --tag M2_ukv_nvls_v4_bsi_ipcw_deferred \
  --pp-partition 35,37 --levels 4,32,64,68,70 \
  --prompt-len 72000 --measure-s 20 --ratio 0.20 \
  --p-util 0.94 --d-util 0.90 --d-watermark 0.05 \
  --p0p1 --nvls --persistent-ctas 4 \
  --bsi --ipc-warm --pp-ring-mode deferred \
  --extra-p-env 'UNIFIED_KV_NVLS_LEADER_ONLY=1 ' \
  --extra-d-env 'UNIFIED_KV_NVLS_LEADER_ONLY=1 ' \
  --accuracy-check --profile-bs 64 --profile-s 1.5
```

> **提示**：
> - 若只需测纯曲线不抓 Trace，把 `--profile-bs 64 --profile-s 1.5` 替换为 `--no-profile`；
> - 切勿在同一次服务器生命周期内重复触发 `/start_profile`（PyTorch Kineto 二次启动会在退出析构阶段触发段错误）；
> - 抓完 Trace 后可直接用 `/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/analyze_mistral4_nvls_trace.py --prof-dir <RUN_DIR>/torch_profile/bs64 --host-a <HOST_A_IP> --host-b <HOST_B_IP> --out-json trace_analysis_bs64.json` 一键产出 72 层五类结构桶拆解报告。

#### 4.1.2 底层展开启动命令（供集成至 32/64 卡在线编排或手动拉起）

```bash
# Step 0: 在 HOST_A 与 HOST_B 两机上各自启动 4 个按 DP 隔离的 CUDA MPS 守护进程
for r in 0 1 2 3; do
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp$r/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp$r/log
  rm -rf /tmp/ukv-mps-dp$r && mkdir -p /tmp/ukv-mps-dp$r/{pipe,log}
  setsid nvidia-cuda-mps-control -d < /dev/null > /dev/null 2>&1 &
done

# Step 1: 在 HOST_A 启动共享 MooncakeStore Master (:50061) 与 Pool Owner (192GB 起，高并发在线压测按 450–600GB/机扩池)
# 配置文件 /tmp/mooncake_dp4.json 写至两机（protocol="rdma", device_name=mlx5_bond_1..8, master_server_address="<HOST_A_IP>:50061"）
mooncake_master --rpc_address "<HOST_A_IP>" --rpc_port 50061 --default_kv_lease_ttl 60000 &
MC_MAX_MR_SIZE=1073741824 mooncake_client \
  --host "<HOST_A_IP>" --port 19552 --master_server_address "<HOST_A_IP>:50061" \
  --metadata_server P2PHANDSHAKE --protocol rdma \
  --device_names mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8 \
  --global_segment_size "192 GB" &

# Step 2: P/D 共享环境变量（两机均导出）
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY \
      VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT \
      VLLM_PREFIX_CACHE_RETENTION_INTERVAL VLLM_HUMMING_INPUT_QUANT_CONFIG
export no_proxy="127.0.0.1,localhost,<HOST_A_IP>,<HOST_B_IP>" NO_PROXY="$no_proxy"
export PYTHONPATH="/dockerdata/ukv3m/agentx_repro/diag_smcut:/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4:/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_ext"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
export NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1
export VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax
export VLLM_PP_LAYER_PARTITION=35,37 VLLM_PP_EXTRA_INFLIGHT_BATCHES=1 VLLM_PP_ASYNC_METADATA=1
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export NIXL_BACKEND=UCX UCX_NET_DEVICES=bond1
export UNIFIED_KV=1 UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16 UNIFIED_KV_RESIDENT_PAGE_RATIO=0.20
export UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0 UNIFIED_KV_REQUIRE_HANDOFF=1
export UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_PEER_FETCH_ROW_ENGINE=auto
export UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1
export UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1
export UNIFIED_KV_STORE_SKIP_LOADED_PREFIX=1 UNIFIED_KV_FIT_CHUNKS_TO_KV=1
export UNIFIED_KV_PERSISTENT_CTAS=4 UNIFIED_KV_ROW_METADATA_MAX_BYTES=125829120
export UNIFIED_KV_NVLS_MULTICAST=1 UNIFIED_KV_NVLS_CTAS=4 UNIFIED_KV_NVLS_GATHER_GRACE_US=100
export UNIFIED_KV_NVLS_LEADER_ONLY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False

VLLM_PY=/dockerdata/ukv3m/venv_hk0118/bin/python
MODEL_PATH=/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4
MISTRAL_FLAGS="--tokenizer-mode mistral --config-format mistral --load-format mistral --language-model-only"

# Step 3: 启动 4 路 DP Prefill（GPU r=0..3；node_rank=0 在 HOST_A、1 在 HOST_B；global_node_rank=r*2+node_rank）
export VLLM_HOST_IP="<THIS_HOST_IP>" VLLM_NIXL_SIDE_CHANNEL_HOST="<HOST_A_IP>" VLLM_NIXL_SIDE_CHANNEL_PORT=$((5559 + r))
export MOONCAKE_CONFIG_PATH=/tmp/mooncake_dp4.json MC_MAX_MR_SIZE=1073741824
export VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS=4 SMCUT_RESERVE=4 SMCUT_CUBLAS_FACTOR=2
export VLLM_DP_MASTER_IP="<HOST_A_IP>" VLLM_DP_MASTER_PORT=29560 VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2
export UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 UNIFIED_KV_STORE_EXPORT=1
export UNIFIED_KV_PRODUCER_C4A_PERMUTE=1 UNIFIED_KV_C4A_PERMUTE_KEYS=evict
export UNIFIED_KV_CTRL_CHANNEL=1 UNIFIED_KV_CTRL_PORT=$((29650 + r*4)) UNIFIED_KV_CMD_PORT=$((29651 + r*4))
export UNIFIED_KV_ASYNC_STEP_REPORT=1 VLLM_ENGINE_SCHEDULE_AHEAD=0 VLLM_PP_EXTRA_INFLIGHT_BATCHES=0
export UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4
export UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1 UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=1024
export UNIFIED_KV_LATE_RECV_POLL=1 UNIFIED_KV_STORE_LOOKUP_PREFETCH=1 VLLM_MOONCAKE_LOAD_RECV_THREADS=4
export UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees,swap_block_keys,evict_c4a_keys
export UNIFIED_KV_PRODUCER_SJF=1 UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S=512.0
export VLLM_DP_PP_SYNC_BATCH_QUEUE=1 VLLM_PP_MAX_PENDING_SENDS=2 SPARSE_ATTN_INDEXER_DECODE_GRAPH=0
# 以下默认已开启：UNIFIED_KV_PRODUCER_BG_NOTIF_POLL=1 (2ms 后台通知轮询)、UNIFIED_KV_STORE_SKIP_L1_EXISTS=1、UNIFIED_KV_STORE_SKIP_EMPTY_EXPORT=1、UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=0.0、UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512
export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp$r/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp$r/log

$VLLM_PY -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name mistral-large-4 $MISTRAL_FLAGS \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 \
  --max-num-batched-tokens 2048 --enable-chunked-prefill \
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

# Step 4: 启动 1 路 Decode（GPU 4..7；HOST_A 加 --port 8200，HOST_B 加 --headless；必须 unset MPS）
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
export VLLM_HOST_IP="<THIS_HOST_IP>" VLLM_NIXL_SIDE_CHANNEL_HOST="<HOST_A_IP>" VLLM_NIXL_SIDE_CHANNEL_PORT=5659
export VLLM_PP_TOKEN_RING_MODE=deferred
export VLLM_HUMMING_MOE_GEMM_TYPE=indexed VLLM_HUMMING_MOE_RESERVED_SMS=0 SMCUT_RESERVE=0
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
export UNIFIED_KV_TOKEN_ROWS_MULTI_CTA=1
export UNIFIED_KV_INDEXER_BATCH_SPLIT=1
export UNIFIED_KV_IPC_WARM_PULL=1
# 以下默认已开启：UNIFIED_KV_PACK_IPC_ARRAYS=1、VLLM_DEEP_GEMM_RESERVED_SMS=-1 (deferred 下自动满 78 SM)

$VLLM_PY -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name mistral-large-4 $MISTRAL_FLAGS \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 \
  --max-num-batched-tokens 2048 --enable-chunked-prefill \
  --no-enable-prefix-caching --gpu-memory-utilization 0.90 \
  --max-num-seqs 128 --watermark 0.05 --seed 42 --no-enable-log-requests \
  --host 0.0.0.0 [--port 8200 | --headless] \
  --pipeline-parallel-size 2 --tensor-parallel-size 4 --distributed-executor-backend mp \
  --nnodes 2 --node-rank <0|1> --master-addr "<HOST_A_IP>" --master-port 29710 \
  --device-ids 4,5,6,7 --moe-backend humming \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,48,64],"max_cudagraph_capture_size":64}' \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"num_threads":0,"enable_prog_thread":false}}'

# Step 5: 前端路由代理（1P1D 示例；4P4D 扩展为 16 Prefillers -> 4 Decoders，加 --live-soft-caps-only --session-balance-weight 2.0）
$VLLM_PY /dockerdata/ukv3m/agentx_repro/scripts3m/ukv_pair_proxy_rs.py \
  --host 0.0.0.0 --port 18525 \
  --prefiller-hosts "<HOST_A_IP>" "<HOST_A_IP>" "<HOST_A_IP>" "<HOST_A_IP>" \
  --prefiller-ports 8100 8101 8102 8103 \
  --decoder-hosts "<HOST_A_IP>" --decoder-ports 8200 \
  --prefillers-per-decoder 4 --pair-decode --token-aware-least-loaded \
  --decode-token-soft-cap 15000000 --dp-kv-token-soft-cap 5000000 \
  --forward-prompt-token-ids
```

---

### 4.2 Base3 `PP2×TP4 (35,37)`（同构无卸载对照线）

```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python
BENCH=/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/bench_fixed_bs_mistral4_ukv_1p1d.py

$PY -u "$BENCH" \
  --mode base3_pp2 \
  --host-a <HOST_A_IP> --host-b <HOST_B_IP> \
  --proxy-port 18519 --tag M1_base3_pp2_curve \
  --pp-partition 35,37 --levels 4,8,12,16,20,24,28,32 \
  --prompt-len 72000 --measure-s 20 --no-profile
```

> 若需在 `Base3 PP2×TP4` 上公平启用 `BSI=1` 对照，仅需在 Decode 侧追加 `VLLM_INDEXER_TP_DECODE_BATCH_SPLIT=1`（`UNIFIED_KV=0` 下已原生支持 NVLS 对称 AllGather）。

---

### 4.3 Base3 `PP1×TP8` 与 HiSparse `PP1×TP8`（单机 8 卡对照线）

```bash
PY=/dockerdata/.vllm_qwen38_hs/bin/python
BENCH=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/bench_fixed_bs_mistral4_nvfp4_1p1d.py

# 1) Base3 PP1xTP8（P=单机 DEP8, D=单机 TP8 无卸载）
$PY -u "$BENCH" \
  --mode base3_pp1_tp8 \
  --p-host <P_HOST_IP> --d-host <D_HOST_IP> \
  --proxy-port 18510 --tag M4_nvfp4_72k_base3_pp1_tp8 \
  --levels 4,8,12,16,20 --prompt-len 72000 --measure-s 20

# 2) HiSparse PP1xTP8（P=单机 DEP8, D=单机 TP8 + 256 GiB 单机共享 Host 池）
$PY -u "$BENCH" \
  --mode hisparse_pp1_tp8 \
  --p-host <P_HOST_IP> --d-host <D_HOST_IP> \
  --proxy-port 18511 --tag M4_nvfp4_72k_hisparse_pp1_tp8 \
  --host-pool-gib 256 --levels 4,8,12,16,24,32,48,64 --prompt-len 72000 --measure-s 20
```

> **HiSparse 单机 8 卡关键要点**：
> - P/D 通信采用 `MooncakeConnector`（`mooncake_protocol="rdma"`, 8 NIC `mlx5_bond_1..8`）+ `VLLM_KV_CACHE_LAYOUT=BLHNC` + `--no-enable-extensible-kv-cache`；
> - D 端启用 `--attention-config '{"hisparse_config":{}}'` 与 `MultiConnector[MooncakeConnector(consumer), HiSparseConnector(both, host_pool_gib=256)]`；
> - 如在 H20 上遇 MNNVL AllReduce ULF Bug #64327，显式设置 `VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm`。

---

### 4.4 Base3 `DP8` 与 HiSparse `DP8`（`PP1 × (DP8+EP8)` 严格 1-bit 对照线）

对齐 `REPORT_ukv_online_decode_tax_and_ttft_opt_20261128.md` 的 `Base DP8` / `HiSparse DP8` 架构（`P = PP1×(DP8+EP8)`, `D = PP1×(DP8+EP8)`），支持 **16 卡 1P1D 定批曲线**与 **32/64 卡 2P2D/4P4D 在线集群**两种启动方式：

#### 4.4.1 一键 16 卡 1P1D 离线定批脚本（`bench_fixed_bs_mistral4_nvfp4_1p1d.py`）

```bash
PY=/dockerdata/.vllm_qwen38_hs/bin/python
BENCH=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/bench_fixed_bs_mistral4_nvfp4_1p1d.py

# 1) Base3 DP8（P=单机 DEP8, D=单机 DEP8 纯 HBM，无卸载）
$PY -u "$BENCH" \
  --mode base3_dp8 \
  --p-host <P_HOST_IP> --d-host <D_HOST_IP> \
  --proxy-port 18512 --tag M4_nvfp4_72k_base3_dp8 \
  --levels 1,4,8,12,16,24,32 --prompt-len 72000 --measure-s 20 --no-profile

# 2) HiSparse DP8（P=单机 DEP8, D=单机 DEP8 + 64 GiB/rank = 512 GiB Host 池）
$PY -u "$BENCH" \
  --mode hisparse_dp8 \
  --p-host <P_HOST_IP> --d-host <D_HOST_IP> \
  --proxy-port 18513 --tag M4_nvfp4_72k_hisparse_dp8 \
  --host-pool-gib-per-dp 64 \
  --levels 1,4,8,16,24,32,48,64 --prompt-len 72000 --measure-s 20 --no-profile
```

#### 4.4.2 一键 1P1D / 2P2D / 4P4D 在线集群拉起脚本（`run_mistral4_dp8_1p1d_or_2p2d.sh`）

脚本位置：`/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_mistral4_dp8_1p1d_or_2p2d.sh`（自动清理、按需拉起共享 `MooncakeStore` L3、拉起全部 P/D DEP8 实例、`mc_proxy.py --prefiller-dp-size 8 --pd-protocol mooncake` 及全路由 `19*27=513` QA 校验）：

```bash
SCRIPT=/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_mistral4_dp8_1p1d_or_2p2d.sh

# 示例 1：32 卡 2P2D Base DP8（在线 AgentX 启用共享 4x600GB = 2.4TB MooncakeStore L3）
P_HOSTS="<P0_IP>,<P1_IP>" D_HOSTS="<D0_IP>,<D1_IP>" \
USE_STORE=1 STORE_SHARD_GB=600 \
  bash "$SCRIPT" base_dp8 /tmp/m4_2p2d_base_dp8 8192

# 示例 2：32 卡 2P2D HiSparse DP8（严格 1-bit 对照，每 DP 秩 64 GiB = 512 GiB/D Host 池）
P_HOSTS="<P0_IP>,<P1_IP>" D_HOSTS="<D0_IP>,<D1_IP>" \
USE_STORE=1 STORE_SHARD_GB=600 HOST_POOL_GIB_PER_DP=64 \
  bash "$SCRIPT" hisparse_dp8 /tmp/m4_2p2d_hisparse_dp8 8192
```

#### 4.4.3 `Base DP8` / `HiSparse DP8` 底层展开 Decode 命令明细（`D_HOST_IP`）

```bash
# HiSparse DP8 启动前须整理主机内存页防 8 秩并发 cudaHostRegister 失败：
timeout 30 sh -c "echo 1 > /proc/sys/vm/compact_memory" 2>/dev/null || true

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY \
      VLLM_PORT VLLM_PP_LAYER_PARTITION VLLM_PREFIX_CACHE_RETENTION_INTERVAL \
      VLLM_HUMMING_INPUT_QUANT_CONFIG MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP
ulimit -l unlimited 2>/dev/null || true
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_KV_CACHE_LAYOUT=BLHNC VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_DEEP_GEMM_WARMUP=relax
export NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0
export VLLM_HOST_IP="<D_HOST_IP>" VLLM_MOONCAKE_BOOTSTRAP_PORT=8998

PY_BIN=/dockerdata/.vllm_qwen38_hs/bin/python
MODEL_PATH=/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4
MISTRAL_FLAGS="--served-model-name mistral-large-4 --language-model-only --tokenizer-mode mistral --config-format mistral --load-format mistral"
D_COMP='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,6,8,10,12,16,20,24,28,32,40,48,64]}'

# Base DP8（仅 MooncakeConnector consumer）：
$PY_BIN -m vllm.entrypoints.cli.main serve "$MODEL_PATH" $MISTRAL_FLAGS \
  --tensor-parallel-size 1 --pipeline-parallel-size 1 \
  --data-parallel-size 8 --data-parallel-size-local 8 \
  --data-parallel-address "<D_HOST_IP>" --data-parallel-rpc-port 29650 \
  --enable-expert-parallel --api-server-count 1 --port 8200 \
  --kv-cache-dtype fp8_ds_mla --max-model-len 202752 \
  --max-num-batched-tokens 2048 --max-num-seqs 256 \
  --enable-chunked-prefill --no-enable-prefix-caching --no-enable-extensible-kv-cache \
  --gpu-memory-utilization 0.93 --watermark 0.05 --seed 42 --no-enable-log-requests --host 0.0.0.0 \
  --compilation-config "$D_COMP" \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"mooncake_protocol":"rdma","device_name":"mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"}}'

# HiSparse DP8（在上述命令基础上仅追加以下 2 项，实现严格 1-bit 对照）：
#   1) --attention-config '{"hisparse_config":{}}'
#   2) --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_buffer_device":"cuda","kv_load_failure_policy":"fail","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"mooncake_protocol":"rdma","device_name":"mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"}},{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":64}}]}}'
```

---

## 5. 关键约束与防踩坑检查清单

1. **禁止导出 `VLLM_HUMMING_INPUT_QUANT_CONFIG`**：GLM-5.1 FP8 使用该变量强制 FP8 输入量化；Mistral-Large-4 NVFP4 路由专家走 `Humming W4A16`，**必须 `unset VLLM_HUMMING_INPUT_QUANT_CONFIG`**。
2. **`VLLM_PP_LAYER_PARTITION` 锁定 `35,37`**：
   - `L35` 为全部 9 个跨层 KV 共享层（`L39, 43, ..., 71`）的物理锚点，要求切点 `<= 35`；
   - `L33 / L34` 复用 `L32` 索引器，切点 `33,39` / `34,38` 会直接触发 `model.py:_check_pp_stage` 断言失败；
   - `32,40` 虽合法但 PP1 算力反向过冲且可用显存缩减约 `20%`（峰值并发由 `70` 跌至 `~56`）。
3. **Breakable CUDA Graph 架构白名单**：`vllm/config/vllm.py` 中 `_unified_kv_split_decode()` 必须包含 `MistralLarge4ForCausalLM` 与 `PixtralForConditionalGeneration`，否则 Decode 误入静态 `FULL` 图会在首步报 `CUDA illegal memory access`。
4. **共享层 C++ `UkvDpmBatchUpdater` 必须使用重编版 `.so`**：旧版 `.so` 断言 `layer_index` 唯一，会在 PP1 触发 `duplicate detect_publish_map node for layer_index=0` 并回退分段图；务必核验 MD5 为 `3c30c4fccb68274a7b04fc50b812af93`。
5. **PP0 1-SM 保护联动**：
   - 推荐默认 `VLLM_PP_TOKEN_RING_MODE=deferred`（或 `cpu_gloo_async`），此时 PP0 无常驻 1-SM NCCL Broadcast，Decode 侧可设 `VLLM_HUMMING_MOE_RESERVED_SMS=0` 且 `apply_deep_gemm_sm_reservation()` 自动保留满 **78 SM**；
   - 若手动切回 `VLLM_PP_TOKEN_RING_MODE=nccl`，`apply_deep_gemm_sm_reservation()` 会自动将 PP0 DeepGEMM / 索引器降至偶 SM `76` 避免 `sm90_fp8_paged_mqa_logits` 2 波溢出，同时 Decode 需配合 `VLLM_HUMMING_MOE_RESERVED_SMS=1`。
6. **单次运行单次 `torch.profiler`**：每个 vLLM 引擎生命周期最多调用一次 `/start_profile` → `/stop_profile`；多 `bs` 抓包需分批启动或改用独立运行。
7. **DP8 专属防踩坑点（`Base DP8` & `HiSparse DP8`）**：
   - **`host_pool_gib` 口径差异**：`HiSparse TP8` 下 8 卡共享 1 份 `256 GiB` Host 池（`host_pool_gib=256`）；`HiSparse DP8` 下 8 个 DP 秩各自持有独立 Host 池，必须设为 **`host_pool_gib=64`（每机合计 `512 GiB`）**，否则设 `256` 会触发 `8×256 = 2 TB` 锁页 OOM，且启动前必须执行 `echo 1 > /proc/sys/vm/compact_memory`；
   - **Prometheus 指标聚合口径**：DP8 引擎对 `vllm:kv_cache_usage_perc` / `vllm:hisparse_host_cache_usage_perc` 会返回 8 条时间序列（`engine="0".."7"`），严禁直接求和（应取均值与最忙秩最大值，已内置于新版 `bench_fixed_bs_mistral4_nvfp4_1p1d.py`）；
   - **代理 DP 路由**：前端 `mc_proxy.py` 必须加 `--prefiller-dp-size 8 --pd-protocol mooncake`，否则会话亲和路由无法感知 8 路 DP Prefill。
8. **在跑多节点集群的通用守则**：其余安全边界（`p_util <= 0.94`、`UNIFIED_KV_ROW_METADATA_MAX_BYTES=125829120`、`mooncake_master --default_kv_lease_ttl 60000`、`mooncake_client` 端口避开 `32768..60999`、高并发在线压测按需扩池防 Store 淘汰）完全沿用 GLM-5.1 Spec §6。

---

## 6. 验收基线参考数据（72K 冷 Prompt, `ignore_eos=True`, 16×H20-3e）

| Target `bs` | **Base3 `PP1×TP8`**<br>`tok/s` / ITL (`ms`) | **Base3 `PP2×TP4`**<br>`tok/s` / ITL (`ms`) | **HiSparse `PP1×TP8`**<br>`tok/s` / ITL (`ms`) | **UKV M2 原版 (`NVLS v4`)**<br>`tok/s` / ITL (`ms`) | **UKV 终版 (`NVLS v4 + BSI + IPCW + Deferred`)**<br>`tok/s` / ITL (`ms`) / `d_kv` |
| ---: | :---: | :---: | :---: | :---: | :---: |
| **4** | `257.1` / `15.56` | `206.3` / `19.39` | `247.5` / `16.16` | `192.6` / `20.76` | **`192.4` / `20.78`** / `5.6%` |
| **8** | `384.9` / `20.78` | `341.1` / `23.45` | `368.4` / `21.71` | `318.3` / `25.13` | — |
| **16** | **`543.0` / `29.47`** *(满)* | `500.3` / `31.98` | `506.9` / `31.56` | `483.5` / `33.09` | — |
| **24** | *(满)* | `619.6` / `38.73` | `580.8` / `41.32` | `601.6` / `39.89` | — |
| **28** | *(满)* | **`656.4` / `42.66`** *(满)* | — | `643.1` / `43.54` | — |
| **32** | *(满)* | *(满, `run=28`)* | `616.2` / `51.93` | `667.8` / `47.92` | **`723.8` / `44.21`** / `44.2%` |
| **48** | *(满)* | *(满)* | `711.4` / `67.48` | `797.8` / `60.17` | — |
| **64** | *(满)* | *(满)* | **`737.7` / `86.75`** | `938.9` / `68.16` | **`1,034.9` / `61.84`** / `87.2%` |
| **68** | *(满)* | *(满)* | — | `950.0` / `71.58` | **`1,036.7` / `65.59`** / `92.3%` |
| **70** *(峰值)* | *(满)* | *(满)* | — | `969.2` / `72.23` | **`1,084.6` / `64.54`** / `95.1%` |
| **72** *(撞顶)* | *(满)* | *(满)* | — | **CAP** (`run=71, wait=1`, `960.0 / 73.96`) | — |

- **精度验收门禁**：4-DP 短算术握手 QA（`19*27=513`）`4/4 PASS` + 4-DP 10K 大海捞针 `4/4 PASS`；
- **系统健康验收门禁**：稳态 `ukv-fsg-stats` 命中率 `100.0%`、`ukv-nvls-stats` `mc_hit = 100.00%`（`mismatch = 0, partial = 0`）、`0` 抢占、`0` 客户端错误；`bs = 64` 时 PP0/PP1 计算忙时均衡在 `62.13 / 60.69 ms`（阶段差 `2.3%`）；
- **1P1D 在线 AgentX 基线（`ISL ~149K`, `P16`, `ratio=0.12`, `c2k+SJF+MinL`, 稳态 `[450, 900)s`）**：`117` 请求 `0` 错 `0` 抢占，`P_leg` 均/`p50`/`p90` = `8.84 / 6.24 / 13.05 s`，`TTFT` 均/`p50`/`p90` = `8.96 / 6.43 / 13.50 s`（`≤10s` `83.8%`、`≤15s` `91.5%`），`ITL` 均/`p50` = `27.68 / 27.56 ms`，`28.6ms∧15s` Goodput `287.8 tok/s`（`80.3%`），产物目录 `/dockerdata/ukv3m/agentx_repro/runs12n/agentx_1p1d_mistral4_nvfp4_20261129/p16_r12_popt_c2k_minl`（脚本 `scripts3m_mistral4/run_4p4d_mistral4_dp4.py`）。
