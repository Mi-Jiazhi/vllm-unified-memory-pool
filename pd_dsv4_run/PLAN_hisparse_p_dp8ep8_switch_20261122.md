# GLM-5.1-FP8 HiSparse Prefill 节点切换至 `4×(DP8+EP8)`（`PP=1, TP=1, DP=8, EP=8`）实施指南

- **创建日期**：2026-11-22
- **适用范围**：64 卡 `4P4D`（及 `1P1D` 门禁 / `3P5D` 扩展）GLM-5.1-FP8 HiSparse 分离式部署，将 4 台 Prefill 节点由单机 `PP2×TP4`（布局 `A8p2`）切换为单机 **`DP8+EP8`（`PP=1, TP=1, DP=8, EP=8`）**，Decode 节点保持单机 `TP8` + `256 GiB` 锁页主机池不变。
- **代码与环境基线**：
  - Python 环境：`/dockerdata/.vllm_hisparse/bin/python`（上游 PR #53592）
  - 覆盖代码树：`/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull`
  - 编排与脚本目录：`/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_20261120/`（`scripts12n/{start_main.sh,run_case_12n.py,mc_proxy.py,analyze_12n.py}`）

---

## 1. 宏观架构原理与切换动机

在采用多头潜在注意力（MLA）与混合专家（MoE）的大模型分离式推理中，Prefill 节点的核心设计目标是在单机 8 卡硬件上最大化**有效（去重）KV 容量**与**预填充计算吞吐**，同时维持控制面调度状态机的简洁与健壮：

1. **消除复制型 KV 冗余与注意力通信**：MLA 的潜在 KV 状态无法按头切分，在 \(\text{TP}=4\) 拓扑下同一流水线阶段的 4 张 GPU 会保存 4 份完全相同的 KV 副本，且每层注意力子层都需要多次 `AllReduce`。改为 \(\text{DP}=8, \text{TP}=1, \text{EP}=8\) 后，每张卡独立服务不同请求的注意力与 KV Cache（去重容量显著放大），仅在 MoE 阶段通过全对全（All-to-All）专家并行通信分摊专家权重与算力。
2. **消除多级流水线与跨 DP 锁步的状态机冲突**：\(\text{PP}>1\) 叠加 \(\text{DP}+\text{EP}>1\) 时，流水线异步微批队列（深度 \(Q \ge \text{PP}\)）与跨 DP 同步空跑（Dummy Batch）之间存在复杂的队列深度漂移与波次排空难题；而在 \(\text{PP}=1\) 且关闭异步提前调度后，批队列深度严格退化为 \(Q=1\)（1 进 1 出），每个 DP 副本在每一步精确执行 1 次真实前向或 1 次同步空跑，**无需修改推理引擎核心调度代码**。
3. **与主机池卸载型 Decode 节点的天然解耦**：与长期托管冷页的共享显存池架构不同，采用主机内存卸载的 Decode 节点在交接完成瞬间即全量接管 KV 生命周期，Prefill 节点算完即释放显存，因此对单 DP 副本 KV 容量的绝对上限要求更宽松；同时 Decode 端共享锁页主机池可由单一主副本（`tp_rank=0`）负责跨机拉取占主导体积的主体 MLA KV，避免 \(\text{TP}=1 \rightarrow \text{TP}=8\) 异构并行度下的 \(8\times\) 读放大。

---

## 2. 显存与容量精确核算（单台 8×H20-3e 141 GiB）

对本地 `GLM-5.1-FP8` 权重（78 层主干 + 1 层 MTP，FP8 E4M3 `[128, 128]` 块量化）按模块做字节级核算：

- **78 层主干路由专家**（256 专家 × 75 MoE 层）：`675.16 GiB` → `EP=8` 下每卡 **`84.40 GiB`**（与 `PP2×EP4` 完全相同）；
- **78 层主干非路由权重**（Attn `12.69 GiB` + Shared Experts `2.64 GiB` + 3 层 Dense MLP `0.85 GiB` + Embed `1.77 GiB` + LM Head `1.77 GiB`）：总计 **`19.72 GiB`** → `PP=1, TP=1` 下每卡全量复制；
- **MTP 第 78 层**（若开启）：路由专家 `9.00 / 8 = 1.13 GiB` + 非路由 `0.34 GiB` = **`1.47 GiB/卡`**。

| 维度（单台 8×H20-3e 141 GiB） | 原 `PP2×TP4` (`A8p2`) | 对比 `PP2×(DP4+EP4)` | **目标 `DP8+EP8`（`PP=1, TP=1`）** |
| :--- | :---: | :---: | :---: |
| **每卡模型权重（No-MTP / MTP）** | `~90.0 / ~91.2 GiB` | `~94.3 / ~95.0 GiB` | **`104.12 / 105.59 GiB`** |
| **单卡预留 KV 显存**（`u=0.90` / `u=0.93`，扣 `~4–5 GiB` 工作区） | `~26–30 GiB` | `~26–32 GiB` | **`~17–19 GiB` (`u=0.90`)**<br>**`~21–23 GiB` (`u=0.93`)** |
| **单 DP 副本 KV 容量**（No-MTP, `61.5 KB/tok`） | `~1.08M`（整机） | `~880K–920K` | **`~300K–328K` (`u=0.90`)**<br>**`~365K–402K` (`u=0.93`)** |
| **整机 8 卡去重总 KV 容量**（No-MTP / MTP） | `~1.08M` / `~1.0M` | `~3.5–3.7M` | **`~2.4–2.6M` (`u=0.90`)**<br>**`~2.9–3.2M` (`u=0.93`)** |
| **vLLM 引擎核心代码改动** | 无（已打 `hisparse_pp_pull`） | 需移植 DP+PP 同步批队列 | **零改动**（仅配置 `--no-async-scheduling`） |

> **关键容量调优项**：
> 1. 建议将 P 端 `MAIN_P_GPU_MEM_UTIL` 从 `0.90` 提高到 **`0.93`**，单 DP 副本容量从 `~300K` 增至 **`~380K tokens`**（可并发容纳 ~5 条 `73K` 或 1.8 条 `200K` 满长请求，避免长请求装箱阻塞）；
> 2. 在 `.vllm_hisparse` 中，BF16 稀疏预填充工作区由 `--attention-config '{"sparse_mla_prefill_workspace_factor": 2}'` 控制（默认当 `max_model_len <= 256K` 时取 `5`，占 `~1.11 GiB`/卡，见 `vllm/config/vllm.py:1923` 与 `flashmla_sparse.py:342`）。调为 `2` 可在每张 P 卡额外释放 **`~0.67 GiB`** 显存（约 `+11K tokens/DP`、`+88K tokens/P`）。

---

## 3. 仓库现状核查：哪些原生可用，哪些需要适配？

### 3.1 `.vllm_hisparse` 引擎内核（零代码改动）
以下路径经核查均已在 `/dockerdata/.vllm_hisparse` 中原生支持 `P: DP8+EP8 (PP=1, TP=1) → D: TP8 (PP=1, HiSparse)`：
1. **单机 8 卡 DP 进程与 GPU 映射**：`vllm/v1/engine/utils.py:439-480`（`get_physical_gpu_ids_for_local_dp_rank`）原生将 `data_parallel_size=8, data_parallel_size_local=8, tp=1, pp=1` 的 8 个本地 DP 引擎依次绑定到物理 GPU `0..7`。
2. **NIXL 跨异构 TP 交接与 HiSparse 主机池去重**：
   - 每个 DP 副本自动生成唯一 `engine_id = f"{engine_id}_dp{dp_rank}"`（`vllm/v1/engine/core.py:1615`）并按 `VLLM_NIXL_SIDE_CHANNEL_PORT + data_parallel_index` 监听独立端口（`nixl/base_scheduler.py:77-79`）；
   - D 端 `TP=8` 从 P 端 `TP=1` 拉取时，`tp_mapping.py:119` 与 `dcp_consumer_count()`（`kv_connector/utils.py:634-651`）自动计算 `remote_rank = 0`、`local_consumers = 8`；
   - D 端 HiSparse 的 `_leaves_dram_xfer_to_rank0()`（`nixl/base_worker.py:3216`）与 `_skip_dram_xfer`（`nixl/pull_worker.py:687`）确保仅 `tp_rank == 0` 拉取占总 KV 83.2% 的 MLA 主机池，`tp_rank 1..7` 仅拉取占 16.8% 的 Indexer 显存块，**无 8× MLA 读放大**。
3. **MooncakeStore 前缀缓存**：`mooncake/store/worker.py:2831-2840` 按 `dp_rank` 隔离 `LookupKeyServer` IPC 通道；`TP=1` 下 8 个 DP 副本共享同一 `tp_rank=0` 键空间，支持跨 DP 缓存命中。
4. **Humming MoE + EP8**：`fused_humming_moe.py:120, 420` 原生支持 `use_ep=True`，`VLLM_HUMMING_MOE_GEMM_TYPE=auto` 自动选用 `grouped_contiguous`。
5. **严格同步防死锁前提**：P 端**必须显式传入 `--no-async-scheduling`**。因为 `.vllm_hisparse` 在 V2 Runner 下默认开启 `async_scheduling=True`（`vllm/config/vllm.py:1757`），会将 `max_concurrent_batches` 设为 `2`（`vllm/config/vllm.py:609-614`）并进入 `step_with_batch_queue()`；加上 `--no-async-scheduling` 后 `batch_queue_size=1`，退化为同步 `step()` + `execute_dummy_batch()`，即使个别 DP 在等待 MooncakeStore RDMA 加载（`total_num_scheduled_tokens == 0`），也能 100% 与其他 DP 锁步完成 EP8 同步。

### 3.2 必须改动的外围脚本（共 3 个文件 + 1 个可选统计修复）

| 文件 | 改动性质 | 原因与具体修改点 |
| :--- | :---: | :--- |
| `scripts12n/mc_proxy.py` | **必改** | 1. 第 76–78 行在 `pd_protocol == "nixl"` 时将 `dp_size` 写死为 `1`，导致全部请求被打上 `X-data-parallel-rank: 0`；需新增 `--prefiller-dp-size` 参数展开 `0..(dp-1)`。<br>2. 第 483–485 行 `X-PD-Route` 仅支持 `"p,d"` 且固定 `dp_rank=0`；需兼容 `"p:dp,d"` 以支持全 DP 预热握手。 |
| `scripts12n/start_main.sh` | **必改** | 1. 拆分 `MAIN_P_EP` 与 `MAIN_D_EP`（默认回退 `MAIN_EP`），使 P 开 `--enable-expert-parallel` 而 D 保持原 `EP=0`；<br>2. P 端透传 `INST_DP`（`--data-parallel-size`、`--data-parallel-size-local`、`--api-server-count 1`、`--no-async-scheduling`），并在 `INST_DP > 1` 时 `unset VLLM_PORT` 避免多引擎端口扫描竞争；<br>3. P 端透传 `MAIN_P_ATTN_CFG` 以支持 `--attention-config '{"sparse_mla_prefill_workspace_factor":2}'`。 |
| `scripts12n/run_case_12n.py` | **必改** | 1. `Instance` 新增 `dp: int = 1` 字段，新增布局 `A2dp8`（`1P1D` 门禁）、`A8dp8`（`4P4D`）、可选 `C8dp8`（`3P5D`）；<br>2. 启动 `mc_proxy.py` 时透传 `--prefiller-dp-size`；<br>3. NIXL 握手预热循环覆盖所有 `(p_i, dp_r) → d_j`。 |
| `scripts12n/analyze_12n.py` | **建议改** | 第 110、167 行将 `vllm:kv_cache_usage_perc` 按实例全部 series 求和；当单实例包含 8 个 DP 引擎（`engine="0".."7"`）时，需除以 `dp` 才能还原 `0%–100%` 的真实平均水位（不影响服务运行，仅影响报告统计口径）。 |

---

## 4. 逐文件精确改造说明

> 建议先将 `/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_20261120/scripts12n/` 复制到新实验目录（如 `glm51_hisparse_4p4d_dp8ep8_20261122/scripts12n/`），保持原有 `A8p2` 基线脚本完全不动。

### 4.1 修改 `scripts12n/mc_proxy.py`

1. **在 `parse_args()`（约第 185 行附近）新增参数**：
   ```python
   parser.add_argument(
       "--prefiller-dp-size",
       type=int,
       default=1,
       help="Number of DP ranks per prefiller instance when --pd-protocol nixl.",
   )
   ```
2. **修复 `get_prefiller_info()`（第 76–78 行）的 NIXL 硬编码**：
   ```python
   if global_args.pd_protocol == "nixl":
       data = {
           str(r): {"engine_id": None}
           for r in range(global_args.prefiller_dp_size)
       }
       break
   ```
3. **扩展 `_handle_completions()`（第 482–486 行）的 `X-PD-Route` 解析**，支持 `"p,d"`（兼容旧用法，默认 `dp=0`）与 `"p:dp,d"`（用于预热每个 DP 副本）：
   ```python
   if pinned_route:
       p_spec, d_spec = pinned_route.split(",")
       if ":" in p_spec:
           p_idx_s, dp_s = p_spec.split(":", 1)
           p_index, prefill_dp_rank = int(p_idx_s), int(dp_s)
       else:
           p_index, prefill_dp_rank = int(p_spec), 0
       d_index = int(d_spec)
       prefill_client_info, reason = app.state.prefill_clients[p_index], "pinned"
       decode_client_info = app.state.decode_clients[d_index]
   ```

> **原理验证**：`.vllm_hisparse/lib/python3.12/site-packages/vllm/entrypoints/generate/base/serving.py:221` 已原生读取 HTTP 头 `X-data-parallel-rank` 并将请求精确路由至对应 `dp_rank`；`mc_proxy.py:379` 原本就会在每次请求中自动携带 `"X-data-parallel-rank": str(dp_rank)`，配合 `pick_prefiller()`（第 295–323 行）的 `(client_id, dp_rank)` 粒度 session-sticky + least-inflight 负载均衡即可实现 32 路（`4 × DP8`）均匀分发。

### 4.2 修改 `scripts12n/start_main.sh`

1. **拆分 P/D 的 EP 开关（替换第 154 行）**：
   ```bash
   if [[ "$ROLE" == prefill ]]; then
     ROLE_EP=${MAIN_P_EP:-${MAIN_EP:-1}}
   else
     ROLE_EP=${MAIN_D_EP:-${MAIN_EP:-1}}
   fi
   [[ "$ROLE_EP" == 1 ]] && COMMON+=(--enable-expert-parallel)
   ```
2. **P 端新增 DP、同步调度与 API Server 数量参数（在 `if [[ "$ROLE" == prefill ]]; then` 分支内，第 186–205 行）**：
   ```bash
   P_DP=()
   if [[ "${INST_DP:-1}" -gt 1 ]]; then
     P_PORT_ENV=()
     unset VLLM_PORT
     P_DP=(
       --data-parallel-size "$INST_DP"
       --data-parallel-size-local "$INST_DP"
       --api-server-count "${MAIN_P_API_SERVERS:-1}"
       --no-async-scheduling
     )
   fi
   P_ATTN=()
   [[ -n "${MAIN_P_ATTN_CFG:-}" ]] && P_ATTN=(--attention-config "$MAIN_P_ATTN_CFG")
   ```
   并在第 202 行 `exec env "${P_PORT_ENV[@]}" "$PY" -m vllm.entrypoints.cli.main serve ...` 中追加 `"${P_DP[@]}" "${P_ATTN[@]}"`。
3. **注意事项**：
   - `INST_SIDE_PORT` 在 `run_case_12n.py:113` 为 `5559 + 10 * i`（单机 8 个 DP 占用 `5559..5566`，且每个 P 位于不同宿主机），无端口冲突；
   - 不要在 P 端再设置 `VLLM_PP_LAYER_PARTITION`（`PP=1` 无效且易混淆）；
   - P 端**必须继续保留 `VLLM_KV_CACHE_LAYOUT=BLHNC`**，以匹配 HiSparse D 端的打包布局与 `compat_hash`。

### 4.3 修改 `scripts12n/run_case_12n.py`

1. **`Instance` 与 `topology()`（第 93–168 行）**：
   - 给 `Instance` 增加字段 `dp: int = 1`；
   - 给内部工厂函数 `p(...)` 增加参数 `dp: int = 1` 并传入 `Instance`；
   - 新增 3 组布局定义：
     ```python
     if group == 'A2dp8':   # 16 卡 1P1D 门禁：P=DP8+EP8, D=TP8(HiSparse)
         return [p(0, 1, hosts[:1], all_gpus, pp=1, dp=8),
                 d(0, 8, hosts[1:2], all_gpus)]
     if group == 'A8dp8':   # 64 卡 4P4D：4×(DP8+EP8) P + 4×TP8(HiSparse) D
         return [p(i, 1, hosts[i:i + 1], all_gpus, pp=1, dp=8) for i in range(4)] + \
                [d(j, 8, hosts[4 + j:5 + j], all_gpus) for j in range(4)]
     if group == 'C8dp8':   # 64 卡 3P5D（可选）：释放 P 算力红利给第 5 台 D
         return [p(i, 1, hosts[i:i + 1], all_gpus, pp=1, dp=8) for i in range(3)] + \
                [d(j, 8, hosts[3 + j:4 + j], all_gpus) for j in range(5)]
     ```
   - 将 `'A8dp8', 'C8dp8'` 加入 `EIGHT_HOST_LAYOUTS`，将 `'A2dp8': 2` 加入 `HOSTS_NEEDED` 及第 341 行白名单。
2. **`_start_part()`（第 199 行）透传 `INST_DP`**：
   ```python
   exports.update(
       INST_TP=str(inst.tp),
       INST_PP=str(inst.pp or len(inst.hosts)),
       INST_DP=str(inst.dp),
       ...
   )
   ```
3. **启动 `mc_proxy.py` 与全 DP 预热握手（第 422–450 行）**：
   - `proxy_command` 追加 `'--prefiller-dp-size', str(prefill[0].dp)`；
   - 预热握手循环改为遍历所有 DP rank，提前打通全部 `4 × 8 × 4 = 128` 对 NIXL 握手通道（同时即刻暴露任何端口/布局配置错误）：
     ```python
     for i, p_inst in enumerate(prefill):
         for dp_r in range(p_inst.dp):
             for j in range(len(decode)):
                 ok = _post(
                     f'http://127.0.0.1:{PROXY_PORT}/v1/completions',
                     {'model': SERVED_MODEL, 'prompt': 'NIXL handshake warmup.',
                      'max_tokens': 16, 'temperature': 0},
                     {'X-PD-Route': f'{i}:{dp_r},{j}'},
                 )
                 if not ok:
                     raise RuntimeError(f'handshake warmup p{i}:dp{dp_r} -> d{j} failed')
     ```

### 4.4 （建议同步）修正 `scripts12n/analyze_12n.py` 的多 DP 水位口径

在 `_instance_window()`（第 110 行）与 `_role_window()`（第 167 行）中，除以每个实例的 `inst.get('dp', 1)`：
```python
# _instance_window:
dp = max(1, int(inst.get('dp', 1)))
'kv_usage': _stats([_series(m, 'vllm:kv_cache_usage_perc') / dp for m in rows]),

# _server_window 调用 _role_window 时：
total_engines = sum(max(1, int(i.get('dp', 1))) for i in instances if i['role'] == role)
```
否则 `metrics.jsonl` 中 8 个 DP 引擎的 `vllm:kv_cache_usage_perc{engine="0".."7"}` 直接相加会导致汇总报告中 P 端 KV 水位显示放大 8 倍。

---

## 5. 完整启动脚本模板

### 5.1 64 卡 `4P4D` No-MTP `P192`（与 `A8p2` 严格同口径 A/B 对照）

```bash
#!/usr/bin/env bash
set -euo pipefail

EXP=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_dp8ep8_20261122
SC="$EXP/scripts12n"
RUN_DIR=/dockerdata/ukv3m/agentx_repro/runs12n/glm51_hisparse_4p4d_A8dp8_nomtp_humming_p93_d93_wm05_nostore_p192_20261122
mkdir -p "$RUN_DIR" /dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache

export MODEL_PATH=/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db
export DATASET_DIR=/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740
export AIPERF_DATASET_MMAP_BASE_PATH=/dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
export AGX_STORE_PAIR_POOLS=1
export AGX_STORE_SHARD_POOL="450 GB"

# PP=1：不再传 VLLM_PP_LAYER_PARTITION，必须保留 BLHNC 与 D 端对齐
export MAIN_P_EXTRA_ENV="VLLM_KV_CACHE_LAYOUT=BLHNC"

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
MAIN_P_ATTN_CFG='{\"sparse_mla_prefill_workspace_factor\":2}' \
MAIN_P_API_SERVERS=1 \
MAIN_KV_DTYPE=fp8_ds_mla \
MAIN_P_GPU_MEM_UTIL=0.93 \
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

export RUN_LAYOUT=A8dp8
export RUN_LABEL=glm51_4p4d_A8dp8_hs_nomtp_hum_p93_d93_wm05_nostore_nixl

SMOKE_HOOK="mkdir -p \"\$CASE_DIR/p0\" && CASE_DIR=\"\$CASE_DIR/p0\" SMOKE_ROUTE=0:0,0 MAIN_SERVED_MODEL=glm-5.1 \"\$VLLM_PYTHON\" $SC/smoke_3m.py"

exec bash "$SC/run_group.sh" H2 "$RUN_DIR" 192:1800 -- "$SMOKE_HOOK"
```

> **若要开启 MTP `k=2`**：仅需将 `MAIN_SPEC_METHOD=none` 改为 `MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2`（注意单 DP 显存预算会再少 `~1.5 GiB`，`u=0.93` 下单 DP 约 `~340K–365K tokens`，仍可稳定容纳单条 `200K` 满长请求）。

---

## 6. 分级验证门禁与排查清单

### Gate 1：16 卡 `1P1D` 冒烟与容量核验（布局 `A2dp8`，约 10 分钟）
运行 `RUN_LAYOUT=A2dp8`、持续时长设为 `0`（仅起服 + 8×1 全 DP 预热握手 + `smoke_3m.py`）或短跑 `64:300`：
1. **起服与权重日志检查（`parts/p0_r0.log`）**：
   - 确认 8 个 `EngineCore_DP0..7` 全部起服且无 NCCL/port 冲突；
   - 确认 MoE 后端打印 `Using grouped_contiguous gemm for humming moe`（每卡 `32` 个本地路由专家）；
   - 记录单卡 `Available KV cache memory`（预期 **`>= 20 GiB`**）与 `GPU KV cache size`（预期 **`>= 340,000 tokens/DP`**，整机 **`>= 2.72M tokens`**）。
2. **跨异构 TP 交接与精度检查（`smoke.json`）**：
   - 确认 8 个 DP 副本（`0:0,0` 至 `0:7,0`）全部通过 NIXL 预热握手，无 `compat_hash mismatch` 或 `KV cache sizes must match`；
   - 确认 `smoke_3m.py` 三项（`short_fact`、`long_recall`、`store_hit`）**0 failures**，且可额外对 `SMOKE_ROUTE=0:3,0` 再测一次验证跨 DP 共享 MooncakeStore 命中。
3. **零死锁压力检查**：
   - 并发发压 `16×64K` 混合冷/热请求，确认当部分 DP 处于 `WAITING_FOR_REMOTE_KVS`（MooncakeStore RDMA 加载）而其余 DP 在算前向时，无 EP8 集合通信挂死或超时。

### Gate 2：64 卡 `4P4D` 正式对比压测（布局 `A8dp8`，约 45 分钟）
在同口径 `P192` 下直接对比 `A8p2`（`4×(PP2×TP4)`）与 `A8dp8`（`4×(DP8+EP8)`）：
- **重点观察指标**：
  - Warmup 耗时与在线冷预填充吞吐（预期较 `A8p2` 的 `4,131.6 tok/s/P` 显著跃升，接近 `~5,500–6,500+ tok/s/P`）；
  - P 端平均/峰值 KV 水位及 `capacity_wait`（验证单 DP `~380K` 容量在 `mc_proxy` 均衡路由下是否出现单 DP 顶墙抢占，目标 `preemptions = 0`）；
  - 稳态 TTFT p50 / p90（预期显著下降）；
  - 若 `A8dp8` 下 P 端平均 KV 水位明显低于 `45%` 且排队归零，可进一步测试 **`C8dp8`（`3P5D`）**，把富余的 1 台 P 转为第 5 台 HiSparse D 以直接拉升 64 卡总输出吞吐。

### 常见故障速查
| 现象 | 根因 | 处理方式 |
| :--- | :--- | :--- |
| P 端在 MooncakeStore 加载或 Warmup 尾部卡死（NCCL timeout） | 漏传 `--no-async-scheduling`，V2 Runner 默认开了 `async_scheduling=True` 导致 `batch_queue_size=2` | 检查 `p0_r0.log` 启动参数确认显式包含 `--no-async-scheduling` |
| D 端握手报 `NIXL compatibility hash mismatch` 或 `local=... remote=...` | 漏设 `VLLM_KV_CACHE_LAYOUT=BLHNC` | 确认 `MAIN_P_EXTRA_ENV="VLLM_KV_CACHE_LAYOUT=BLHNC"` 已生效 |
| 只有 GPU 0 有算力占用，GPU 1–7 几乎空闲 | `mc_proxy.py` 未传 `--prefiller-dp-size 8`，所有请求带 `X-data-parallel-rank: 0` | 检查 `proxy.log` 启动行应打印 `dp_engine_id={0: None, ..., 7: None}` |
| 单 DP 出现 `KV cache` 满载或 OOM | `u=0.90` + 默认 workspace factor `5` 导致单 DP 仅剩 `~17 GiB` | 提至 `MAIN_P_GPU_MEM_UTIL=0.93` 并设 `sparse_mla_prefill_workspace_factor=2`；必要时把 `MAIN_MAX_BATCHED_TOKENS` 从 `8192` 降至 `4096` 进一步回收激活显存 |
