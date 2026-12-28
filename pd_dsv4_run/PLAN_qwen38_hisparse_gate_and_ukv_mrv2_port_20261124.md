# `Qwen/Qwen3.8-Flash-Next` HiSparse 开销前置门控验证与通用 UKV MRV2 迁移计划

> **日期**：2026-11-24  
> **参考基准报告**：`pd_dsv4_run/REPORT_glm51_fixedbs_base3_hisparse_corrected_ukv_final_20261124.md`  
> **参考脚本**：`/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_glm51_1p1d.py`  
> **通用 UKV 源分支**：`/dockerdata/wt-ukv-glm51-dp4`（branch: `ukv-glm51-dp4ep4`）  
> **上游底座**：`upstream-vllm/main`（`14e9c30d86`，已含 PR `#53896` 与 `#59209`）+ PR `#68281`（`refs/pull/68281/head`, `818a4af2a5`，零冲突）  
> **本地模型权重**：`/dockerdata/.cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next`（BF16, 336 GiB, 131 safetensors）

---

## 0. 执行原则（New Session Read First）

1. **门控先行，拒绝盲目迁移**：先用 **1–2 天** 完成 **Phase 0**（零 UKV 代码改动，直接用 `upstream-vllm/main + #68281` 跑通 `Qwen/Qwen3.8-Flash-Next` 1P1D Fixed-BS HiSparse vs Non-HiSparse ITL 对比与 `torch.profiler` 拆解）。只有当 HiSparse 在 QSA 上表现出明显的 PCIe/ITL 开销或吞吐瓶颈（满足 Go 条件）时，才启动 Phase 1–4。
2. **先剪枝、后平移，严禁对 `ukv-glm51-dp4ep4` 直接 Rebase**：`wt-ukv-glm51-dp4` 与 `upstream-vllm/main` 相差超过 10,700 commits，且已被 `upstream-vllm/main` 删除 Model Runner V1。若进入迁移，直接在 `upstream-vllm/main` 上建干净分支，只搬运“独立 CUDA 扩展 + 瘦身后的通用 `vllm/v1/unified_kv/`”，并在 MRV2 的 4 个核心边界重新接线。
3. **测试机器同构原则**：所有 8×H20-3e 机器硬件、驱动与镜像同构，**不安排交换机器/测机器差异的档位**；A/B 判定阈值为 `|Δ| > 3%`（±2% 视为单次波动）。

---

## 1. Phase 0：前置 Go/No-Go 验证（`Qwen/Qwen3.8-Flash-Next` 1P1D HiSparse 开销实测）

### 1.1 独立环境拉取与构建（不动现有 UKV 工作区）

1. 在目标目录（例如 `/dockerdata/vllm_qwen38_hisparse`）基于 `upstream-vllm/main` 检出独立代码树，并合入 PR `#68281`（混合 Host/Device NIXL P/D）：
   ```bash
   git -C /dockerdata/vllm-unified-memory-pool worktree add --detach /dockerdata/vllm_qwen38_hisparse upstream-vllm/main
   cd /dockerdata/vllm_qwen38_hisparse
   git fetch upstream-vllm refs/pull/68281/head
   git cherry-pick FETCH_HEAD   # 已验证与 upstream-vllm/main 零冲突
   ```
2. 创建隔离 `uv` 虚拟环境并源码编译安装（包含 `csrc/hisparse_kernels.cu` 与 `csrc/qwen4_exp/hc_up_gate_mix.cu`；注意 `transformers >= 5.16.1, < 5.24.0` 与 `nixl` 依赖）：
   ```bash
   uv venv /dockerdata/.vllm_qwen38_hs --python 3.12
   VIRTUAL_ENV=/dockerdata/.vllm_qwen38_hs uv pip install -e . --torch-backend=auto
   # 按需安装 nixl / 压测依赖
   ```
3. 确认配对的两台 8×H20-3e 节点（`host_a` 跑 Prefill，`host_b` 跑 Decode）均已有 `/dockerdata/.cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next`（336 GiB）。

### 1.2 相对 GLM-5.1 HiSparse 脚本的关键参数校准

对照 `bench_fixed_bs_glm51_1p1d.py` 中的 `launch_hisparse_or_base2()`，移植为 `bench_fixed_bs_qwen38_1p1d.py` 时需做以下校准：

| 配置项 | GLM-5.1 (`hisparse_nomtp`) | Qwen3.8-Flash-Next 校准值 | 原因 |
| :--- | :--- | :--- | :--- |
| **并行拓扑** | P: `PP2×TP4`, D: `PP1×TP8` | **P & D 均为 `PP1 × TEP8`**（`--tensor-parallel-size 8 --enable-expert-parallel`） | PR `#68281` 硬约束 `PP=1` 且 P/D 同 TP；`TEP8` 为 8 卡 H20/H200 官方推荐 |
| **KV Cache Layout** | `VLLM_KV_CACHE_LAYOUT=BLHNC` | **`VLLM_KV_CACHE_LAYOUT=BLNHC`**（P/D 双端一致） | PR `#59209` + `#68281` 要求 `BLNHC` |
| **KV 与 Indexer 精度** | `--kv-cache-dtype fp8_ds_mla` | **主测 `--kv-cache-dtype bfloat16`（100K）**，副测 `fp8`（200K）与 `bfloat16`（200K）；`indexer_kv_dtype=bf16` | QSA 为 GQA，支持 `bfloat16`（1024 B/tok/rank）与 `fp8`（512 B/tok/rank） |
| **`host_pool_gib` 核算** | `256`（MLA 共享，整机 256 GiB） | **`128`（整机 pin 512 GiB）或 `320`（整机 pin 1280 GiB，可容纳 128×100K / 64×200K BF16 KV）** | QSA `shared_host_pool=False`，`TP=8` 下 `num_kv_heads=2` 每卡私有 1 头，物理 pin = `4 × host_pool_gib`（2.2 TiB RAM 节点可用 ~2.1 TiB） |
| **P 端 Connector** | `MooncakeStore + Nixl(producer)` | **纯 `NixlConnector (kv_producer)`** + `--enable-prefix-caching` | 与 `#68281` 验证配置对齐，隔离 Mooncake + `CircularBufferManager` 变量 |
| **MoE / MTP** | `--moe-backend humming`, No-MTP | **上游默认 MoE**，**No-MTP** | 本地权重为 BF16；先关 MTP 隔离纯解码开销 |
| **51B PLE 卸载** | 无 | **默认 `EngramConfig.cpu_offload=True`** | 权重 ~31.3 GiB/卡，可用 KV ~85 GiB/卡；同时暴露 HiSparse 与 PLE 的 PCIe 争用 |

### 1.3 参考启动命令模板（1P1D, `TEP8`, `host_a` -> `host_b`）

**Prefill 端（`host_a`, 8×H20-3e）**：
```bash
export VLLM_KV_CACHE_LAYOUT=BLNHC VLLM_SSM_CONV_STATE_LAYOUT=DS VLLM_SERVER_DEV_MODE=1 HF_HUB_OFFLINE=1
export VLLM_HOST_IP="$HOST_A" VLLM_NIXL_SIDE_CHANNEL_HOST="$HOST_A" VLLM_NIXL_SIDE_CHANNEL_PORT=5559
/dockerdata/.vllm_qwen38_hs/bin/python -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name qwen3.8-flash-next \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --dtype bfloat16 --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"bf16"}' \
  --max-model-len 262144 --max-num-batched-tokens 8192 --max-num-seqs 128 \
  --enable-chunked-prefill --enable-prefix-caching --enforce-eager \
  --gpu-memory-utilization 0.90 --distributed-executor-backend mp \
  --seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8100 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
```

**Decode 端（`host_b`, 8×H20-3e，HiSparse D-ON；Non-HiSparse 基线去掉 `hisparse_config` 和 `HiSparseConnector` 即可）**：
```bash
export VLLM_KV_CACHE_LAYOUT=BLNHC VLLM_SSM_CONV_STATE_LAYOUT=DS VLLM_SERVER_DEV_MODE=1 HF_HUB_OFFLINE=1
export VLLM_HOST_IP="$HOST_B" VLLM_NIXL_SIDE_CHANNEL_HOST="$HOST_B" VLLM_NIXL_SIDE_CHANNEL_PORT=5659
/dockerdata/.vllm_qwen38_hs/bin/python -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name qwen3.8-flash-next \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --dtype bfloat16 --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"bf16","hisparse_config":{}}' \
  --max-model-len 262144 --max-num-batched-tokens 2048 --max-num-seqs 256 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --gpu-memory-utilization 0.93 --watermark 0.05 \
  --distributed-executor-backend mp \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,12,16,24,32,48,64,96,128]}' \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"'"$PROF_DIR"'","torch_profiler_with_stack":true,"torch_profiler_use_gzip":true}' \
  --seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8200 \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_buffer_device":"cuda","kv_load_failure_policy":"fail","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"},{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":128}}]}}'
```

**Proxy 与指标修正**：
- 沿用 `/dockerdata/ukv3m/agentx_repro/scripts12n/mc_proxy.py`（`--pd-protocol nixl`）；
- `compute_stats()` 中把估算 H2D 带宽的每行字节数从 GLM-5.1 的 `656.0` 改为 `512.0`（FP8）或 `1024.0`（BF16），并继续采集 `vllm:hisparse_cache_hits_total`、`vllm:hisparse_cache_misses_total`、`vllm:hisparse_host_to_device_bytes_total`、`vllm:hisparse_host_cache_usage_perc`。

### 1.4 实验矩阵（Fixed-BS ITL A/B 对比）

> **Prompt 长度与精度选择说明**：在 `TEP8` + `PLE CPU offload` + `u=0.93` 下单卡可用 KV ~85–90 GiB。QSA 主 KV + Indexer + GDN 在 `100K` BF16 下单请求占 **~1.26 GiB/GPU**（`bs=64` 附近自然撞显存墙），在 `200K` FP8 下单请求占 **~1.32 GiB/GPU**，在 `200K` BF16 下单请求占 **~2.52 GiB/GPU**。

1. **Sanity Check**：1 条短 prompt + 1 条 16K prompt，确认 NIXL 零 `failed_transfers`、logprobs/输出与单机一致、D 端 HiSparse 指标正常记录。
2. **主实验 A（100K BF16 KV, `ignore_eos=True`）**：
   - `A0 (Non-HiSparse)`：`bs = 8, 16, 24, 32, 48, 56, 64, 80`（测到撞显存墙）；
   - `A1 (HiSparse, host_pool_gib=320)`：`bs = 8, 16, 24, 32, 48, 64, 96, 128`；
   - 在代表档位（如 `bs = 32` 和 `bs = 64` / 高并发档位）抓取 **1.2s `torch.profiler` trace**，拆解 `hisparse_resolve_residency_kernel` / `hisparse_gather_*`、QSA split-K、GDN、PLE、MoE 耗时占比。
3. **副实验 B1（200K FP8 KV）**：
   - `B1_0 (Non-HiSparse)` vs `B1_1 (HiSparse)`：`bs = 8, 16, 24, 32, 48, 64`（HiSparse 续测至 `96, 128`），在代表档位抓取 1.2s `torch.profiler` trace。
4. **副实验 B2（200K BF16 KV，放大长上下文 + 2× H2D 带宽压力）**：
   - `B2_0 (Non-HiSparse)` vs `B2_1 (HiSparse)`：`bs = 8, 16, 24, 32, 48, 64`，在代表档位抓取 1.2s `torch.profiler` trace。
5. **诊断实验 C（可选，仅在 A1/B1/B2 明显劣化时加测，隔离 PLE PCIe 争用）**：
   - 在主实验 `A1` 代表档位（如 `bs = 64`）加 `--engram-config '{"cpu_offload":false}'`，定量分离“纯 HiSparse PCIe 回填”与“HiSparse + PLE 争抢 PCIe”的各自贡献。

### 1.5 Go / No-Go 门控判定标准

| 判定 | 触发条件（满足其一） | 决策 |
| :--- | :--- | :--- |
| **强 GO** | ① 同 `bs`（已发生 host spill）下，HiSparse ITL 相对 Non-HiSparse 劣化 **≥ +20%**；**或**<br>② 高 `bs` `torch.profiler` 中 HiSparse 解析 + H2D 搬运（含 PLE 争用外溢）占单步总耗时 **≥ 18%–20%**；**或**<br>③ 同一 ITL SLA 下 HiSparse 并发扩展受限于 PCIe 带宽平台。 | **进入 Phase 1–4**，执行通用 UKV MRV2 迁移与 QSA 接入。 |
| **条件 GO** | 200K FP8 下 ITL 劣化在 **+10% ~ +20%**，或仅 BF16 明显劣化。 | 补测 **MTP3**（热缓存和验证行 union 放大 3–4×）或 **512K–1M** 后再拍板。 |
| **NO-GO** | 200K FP8 + PLE CPU offload + 高 `bs` 下，HiSparse ITL 开销 **< +10%** 且 profile 占比 **< 8%**、吞吐平滑扩展。 | **终止 Qwen3.8 UKV 迁移**，QSA 直接沿用上游 HiSparse。 |

---

## 2. Phase 1：独立数据面平移与通用 UKV 瘦身（M0，2–3 人日）

> **前提**：Phase 0 判定为 **GO**。在 `upstream-vllm/main`（+ `#68281`）上创建新分支 `ukv-mrv2-core`。

### 2.1 显式剪枝清单（不迁移的代码）
- **历史遗留（~13.9K 行）**：`lserve.py`、`lserve_tma_fetch.py`、`csrc/lserve_tma_fetch/`、`lserve_unified_kv.py`。
- **Scheduler-Placement 旧路径 + NIXL 逐层 fallback**：`admission.py`、`decode_cache.py`、`residency.py`、`replacement.py`、`staging_fetch.py`、`nixl/staging_fetch.py`、`nixl/base_worker.py` 中 16 个旧 admission 回调、`scheduler.py` 中 `_consume_admission_worker_meta` / `queue_unified_kv_admission_*`。
- **非通用模型路径 & 死文件**：`models/deepseek_v4/`、`c4a_permutation.py`、`ukv_copy_candidate*.cuh`、`sparse_gqa_split.py`、`p2p_nccl_connector` 中的 UKV 钩子、`ctrl_channel.py`、`overlapped_fetch.py`、`step_report.py`、`wait_timing.py`、`miss_record.py`、`ukv_req_trace.py`。
- **首轮剥离的 GLM-5.1/DSv3.2 特化（后续按模型按需叠加）**：`flashmla-sm90-v32-single-pass.patch`、`sparse_mla_split.py`、`remote_attn_triton.py`、`full_step_graph.py`、`nvls_p2p_bcast.py`、`cooperative_topk.cuh`、`mla_attention` Q-absorb overlap、`PP>1` 锁步/phase-batch、Producer APC + Archive Restore + Mooncake Store Export（`archive_*`、`finalize.py`、`export_gate.py`、`block_pool.swap_block_keys`）。

### 2.2 平移清单（几乎零 vLLM 耦合）
1. **3 个独立 C++/CUDA 扩展**：
   - `csrc/unified_kv_peer_fetch/` + `csrc/unified_kv_mark.cuh` + `csrc/unified_kv_writeback.cuh`（移除或宏隔离 DSV4 candidate 引擎）；
   - `csrc/unified_kv_lru/`；
   - `csrc/unified_kv_detect/`（移除对 `cooperative_topk.cuh` 的单行依赖或宏隔离）。
   - *门控*：3 个扩展在 MRV2 `uv` 环境中编通并通过 C++/CUDA 单元测试。
2. **通用 `vllm/v1/unified_kv/` 核心层**：
   - 策略与元数据：`config.py`（固化 `worker` 置换 + `conserve_pool=1` + `peer_fetch_strict=1`，大幅瘦身）、`policy.py`、`warm_pages.py`、`warm_metadata.py`、`warm_pins.py`、`handoff.py`、`bundle_allocator.py`、`static_transfer.py`、`early_install.py`；
   - 运行时与搬运：`staging.py`、`staging_registry.py`、`staging_provider.py`（删掉 scheduler-placement 分支）、`peer_fetch.py`、`nvls_fd_broker.py`、`worker_lru.py`、`worker_placement.py`、`writeback_worker.py`、`patch_worker.py`、`token_buffer.py`、`fused_publish.py`。

---

## 3. Phase 2：重写 4 处 MRV2 & Core 宿主边界（M1–M4，16–24 人日）

*M1 与 M2 可并行推进，M3 与 M4 随后接通。*

### 3.1 M1：MRV2 `GPUModelRunner` + `BlockTables` 对接（4–6 人日）
- **`vllm/v1/worker/gpu/block_table.py`**：
  - 在 `BlockTables`（原生 `StagedWriteTensor` + `FusedStagedWriter`）上新增 `patch_block_table_entries` / `apply_native_remap_patches`，将 `worker_placement` 的写回翻页同步更新到 `block_tables[g].gpu` 与 CPU 镜像；
  - 严格对齐 `apply_remap_patches` 与 `apply_staged_writes` / `gather_block_tables` 的 CUDA Stream 读写顺序，消除后台写回竞态。
- **`vllm/v1/worker/gpu/model_runner.py` / `attn_utils.py` / `gpu_worker.py`**：
  - `gpu_worker.determine_available_memory`：扣除 staging arena 与 writeback scratch 显存；
  - `initialize_kv_cache`：注册 staging providers、初始化 `WorkerKVLru` 与 `TokenBuffer`；
  - `execute_model` 步首：接入 `_drain_unified_kv_admission` 与 `_retire_writebacks_before_commit`；
  - `prepare_attn` / `build_attn_metadata`：向 partial 稀疏层注入通用 `UnifiedKVStepMetadata`；
  - 复用 MRV2 `cudagraph_utils.py` 原生 `init_breakable_cg_runner`；
  - `shutdown`：清理后台工作线程与 peer-fetch 资源。

### 3.2 M2：RFC `#42449` 缓存规划与分配器适配（4–6 人日）
- **`vllm/v1/core/kv_cache_config_builder.py` & `kv_cache_planning.py`**：
  - 实现 `UnifiedKVCacheConfigBuilder(DefaultKVCacheConfigBuilder)`，在 `get_kv_cache_groups` 中将 partial 层拆为 per-layer group，在 `get_kv_cache_config_from_groups` 中接入 `partition_packed_regions` 重叠字节区规划。
- **`vllm/v1/core/kv_cache_coordinator.py` & `kv_cache_manager.py`**：
  - 挂载 `C4ABundleAllocator`、`apply_unified_kv_handoff`、`release_unified_kv_pages` 与 `get_unified_kv_tokbuf_block_ids`。
- **`vllm/v1/core/single_type_kv_cache_manager.py` & `block_pool.py`**：
  - 移植 partial 层的 `_select_warm_pages`（仅分配 `r` 比例热页，冷页填 `-1`）与 `release_logical_pages`；在 `block_pool` 接入 `bundle_group_ids` 计数。

### 3.3 M3：Scheduler 通用编排（3–5 人日）
- **`vllm/v1/core/sched/scheduler.py`**：
  - 构建并下发 `UnifiedKVPolicyMap`；
  - Producer 侧：在 prefill 完成时生成 handoff 元数据（每层 warm/remote 页表）并注册 peer-fetch 物理页表；步末消费 `warm_releases` 归还远端热页；
  - Consumer 侧：校验 handoff、调用 `apply_unified_kv_handoff` 建表；请求完成/抢占时回收 producer 冷页租约。

### 3.4 M4：新版 NIXL Connector 桥接（5–7 人日，高风险项）
- 复用 `nixl/peer_fetch_negotiation.py` 与 `nixl/unified_kv_mps_worker.py`；
- **`nixl/base_worker.py`**：在 `register_kv_caches` 拉起 MPS copy engine 并注册生产端物理池；在 `_nixl_handshake` 交换 peer-fetch / NVLS FD broker 句柄；
- **`nixl/pull_worker.py`**：non-partial 组（Indexer、GDN、PLE、CircularBuffer）**100% 透传上游原生（含 `#68281`）NIXL 读路径**；仅对 partial 组拦截为 `static_transfer` warm-only 读取，完成后发送 `warm_release` ACK 并绑定 `PeerFetchConsumer`；请求结束执行 writeback drain + `_retire_request_binding`；
- **`nixl/base_scheduler.py` / `pull_scheduler.py` / `metadata.py`**：透传 handoff、`warm_release`、`early_install` 页表元数据。

---

## 4. Phase 3：通用底座 1P1D 闭环回归（M5，3–5 人日）

1. **精度一致性**：`r = 1.0` → `r = 0.2 (conserve_pool=0)` → `r = 0.2 (conserve_pool=1)` 与单机基线逐项比对。
2. **内存守恒与并发压测**：连续 200+ 长请求覆盖“写回翻页、显存打满抢占、客户端中途取消”，结束后 P/D 两端 `block_pool` 空闲块 100% 归零回收；开启 `UNIFIED_KV_DEBUG_VERIFY_PAGES=1` 校验无静默读旧块。
3. **计算图门控**：开启 MRV2 `FULL_DECODE_ONLY` / Breakable CUDA Graph，验证无捕获报错与显存泄漏。

---

## 5. Phase 4：`Qwen/Qwen3.8-Flash-Next` QSA 接入与对标（1–2 人周）

1. **QSA 策略识别（1–2 天）**：`policy.py:is_sparse_main_spec()` 识别 `AttentionSpec(cache_role=SparseCacheRole.SPARSE)`；`UnifiedKVCacheConfigBuilder` 将 12 层 QSA 主 KV 放入共享 bundle partial 区域，保留 Indexer / CircularBuffer / GDN / PLE 在原生 full 区域。
2. **`copy_mode 9` 行引擎 QSA 模板（3–4 天）**：在 `unified_kv_peer_fetch.cu` 与 `peer_fetch.py` 中新增 QSA 单段行模板（`FP8 = 512 B/row`、`BF16 = 1024 B/row`，进阶按 4-token 微块合并为 `2048 B / 4096 B`）。
3. **QSA 双源 / 单遍解码 Triton 核（3–5 天）**：修改 `vllm/models/qwen4_exp/nvidia/ops/qsa.py` 的 `_qsa_sparse_paged_gqa_splitk_kernel`，先实现双源读取（本地 `k_cache/v_cache` + 远端 `staging_k_cache/staging_v_cache`）跑通 `conserve_pool=1` + `worker_placement` + `token_buffer`，再升级为内核内等待 peer-fetch 的单遍融合（保留 `sigmoid(output_gate)` 在最终合并阶段）。
4. **NVLS 子组组播（可选，3–5 天）**：针对 `num_kv_heads = 2`，在 `TEP8` 下按 `{rank 0..3}` 与 `{rank 4..7}` 两个 4 路 KV 头副本子组建立 NVLS multicast，消除 4× 重复 NVLink TX。
5. **正式对标 Phase 0**：在同口径 `200K FP8/BF16 Fixed-BS 1P1D` 下对标 Phase 0 的 QSA HiSparse 曲线与 `torch.profiler`。

---

## 6. Phase 5（可选增量）：规模化 AgentX 扩展（1.5–2.5 人周）

仅在 Phase 4 显著击败 HiSparse 且准备上多节点 AgentX 压测时再叠加：
1. Producer APC + Archive Restore + Mooncake Store Export（+1–1.5 人周）；
2. MTP3 投机解码适配（复用 QSA `skip_topk` 与 UKV `token_buffer` 单次填充，+3–5 人日）；
3. 全步静态图 / 深度流水优化（按 Profile 瓶颈决定是否引入）。
