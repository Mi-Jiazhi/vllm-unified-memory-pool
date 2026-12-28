# GLM-5.1-FP8 UKV Decode ITL 下一阶段优化方案（P2-B+ / P2-A / P2-C 交接与执行文档）

- **日期**：2026-11-22
- **工作树与分支**：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`）
- **最新基线提交**：
  - `3533efea75`（P0+P1 基线与 PP HBM shadow 修复）
  - `ed6c3521f9`（P2-B 协作融合 `ukv_token_rows_fused_publish_kernel` + SM90 PDL 重叠 + `active_words` 裁剪 + 跳过未用 `detect` 页表 + 原地 `_merge_sink_kernel`）
  - `9eafce885d`（根据 78 层 `torch.profiler` 消融关闭双流 `Q_absorb` 分叉，设 `UNIFIED_KV_MLA_OVERLAP_Q_ABSORB=0`）
- **Cluster 2 部署目录**：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` 与 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext`（4 节点 `28.12.25.88`, `28.12.130.121`, `28.12.129.189`, `28.12.24.101` 当前与 `9eafce885d` MD5 一致）
- **关联报告与原始归档**：
  - 前置 10 层 / 78 层剖析：[`REPORT_glm51_10layer_highbs_base_vs_ukv_profile_20261122.md`](REPORT_glm51_10layer_highbs_base_vs_ukv_profile_20261122.md)、[`REPORT_glm51_tier1_hg18_vs_base_torch_profile_and_p0p1_20261122.md`](REPORT_glm51_tier1_hg18_vs_base_torch_profile_and_p0p1_20261122.md)
  - Cluster 2 P4 实测与 Trace：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_tier1_hg18_vs_base_c2_20261122/P4*`
  - 压测驱动：`/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_tier1_hg18_vs_base_c2.py`

---

## 1. 当前基线与剩余差距账本

实验口径：`GLM-5.1-FP8`（78 层全无压缩稀疏 MLA）、`PP2×TP4 (40,38)`、No-MTP、`humming 0.1.18`、`72K` 唯一首块、`ignore_eos=True`、D 端 `--watermark 0.05` + `nostore`。

### 1.1 端到端纯净无 Profiler ITL（`ms / tok`）与 `Base3 (UKV=0)` 对比

| `bs`   | `Base3 PP2×TP4` (`UKV=0`)     | 优化前 UKV (`A2/A3`) | P0+P1 (`P3`, `CTA=2`) | **当前 UKV (**`P4_final`**,** `CTA=2`**)** | **当前 UKV (**`P4d`**,** `CTA=3`**)** | **当前 vs** `Base3` **剩余差距** |
| :----: | :---------------------------: | :---------------: | :-------------------: | :--------------------------------------: | :---------------------------------: | :------------------------: |
| **8**  | `23.48 ms` (`340.7`)          | `32.93 ms`        | `31.55 ms`            | `30.64 ms` **(**`261.1`**)**             | —                                   | `+7.16 ms`                 |
| **16** | `31.26 ms` *(d=14 满容, 447.8)* | `40.79–41.38 ms`  | `39.04 ms`            | `38.07 ms` **(**`420.3`**)**             | —                                   | `~+6.6 ms`                 |
| **24** | *(超容，10L 折合* `~36.4 ms`*)*    | `48.15–48.79 ms`  | `45.11 ms`            | `44.17 ms` **(**`543.4`**)**             | `43.97 ms` **(**`545.8`**)**        | `~+7.6 ~ +7.8 ms`          |
| **32** | *(超容，10L 折合* `~41.4 ms`*)*    | `55.65–57.00 ms`  | `51.56 ms`            | `50.79 ms` **(**`630.1`**)**             | `50.59 ms` **(**`632.5`**)**        | `~+9.2 ~ +9.4 ms`          |

### 1.2 `bs=24` 剩余 `~7.6–7.8 ms` 差距构成（`P4b / P4d` `torch.profiler` 实测）

1. `UKV_Custom` **元数据链（**`~3.1 ms/tok`**，占剩余差距 ~40%）**：
   - `ukv_detect_mark_bitmask_kernel`：`16.9–17.2 µs/L`（`~1.34 ms`）
   - `ukv_token_rows_fused_publish_kernel`：`21.4 µs/L`（`~1.67 ms`，内含 `PDL(publish → map) = -9.22 µs`，使 `ukv_map_staging_token_indices_row_kernel` 仅在之后多暴露 `~0.4 µs`）
   - `_merge_sink_kernel`：`1.98 µs/L`（`~0.15 ms`，已消除 `memcpy32_post`）
   - 图边界 `pre_det_gap` + `post_vup_gap`：`5.7 + 5.2 = 10.9 µs/L`
2. `VLLM_USE_BREAKABLE_CUDAGRAPH=1` **强关 Inductor（**`P2-A`**，**`~1.9–2.3 ms/tok`**，占 ~27%）**：
   - `vllm/config/vllm.py:1178–1212` 在 `GlmMoeDsaForCausalLM` + `_unified_kv_split_decode()` 下自动置 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`，强制 `self.compilation_config.mode = CompilationMode.NONE`（`P4_final` `decode_pp0.log` 已确认 `Inductor compilation was disabled`），导致 `q_a_proj → paged_mqa_logits` 间 4 个融合 Triton 核退化为 11 个碎片核，并产生层间图边界空泡。
3. `FlashMLA_Sparse` **双次拆算税（**`P2-C`**，**`~1.6–2.1 ms/tok`**，占 ~24%）**：
   - `local_head` + `remote_tail` 两次 `flash_fwd` + `combine`。
4. **其余（**`~1.1–1.5 ms/tok`**）**：
   - `ukv_wait_completion`（`CTA=2` 因前置缩短压窄 TMA 窗升至 `9.76 µs/L`；`CTA=3` 压回 `4.55 µs/L`）+ `o_proj DeepGEMM` 受旁路流 `ukv_tokbuf_fill`（`~32–34 µs/L`）SM/L2 争用（`~0.55 ms`）。

---

## 2. H20-3e 微基准探针实测结论（指导下一轮改动）

在规划下一轮代码前，已在 H20-3e 上通过 `cuobjdump -res-usage` 与 GPU `%globaltimer` 对当前核体完成逐阶段拆解：

1. `FetchRequest` **/** `FetchControl` **均分配在 Decode 本地 GPU**（`vllm/v1/unified_kv/peer_fetch.py:576–580`），由 Producer 通过 IPC 读取，不存在跨 NVLink 远端写。
2. `ukv_token_rows_fused_publish_kernel`**（本地空载** `16.6 µs`**，4-Producer 实测** `21.4 µs`**）内部构成**：
   - `cuobjdump` 资源：`REG:64, STACK:24, SHARED:34176`——把罕见的 `any_unstaged > 2048` 慢路径、`grouping`、`widening` 全编进同一核体，触发了 **24 字节局部内存栈溢出**。
   - 核尾 `4× st.release.sys` 串行循环（`unified_kv_peer_fetch.cu:4317`）在单线程 `threadIdx.x == 0` 上耗时 `2.41 µs`（`0.60 µs/次`）。
   - 两次 `__threadfence_system()` + `f.sync` 原子汇总（`4296, 4316` 行）耗时 `2.23 µs`。
   - 协作核进出固定税（`cudaEvent` `9.66 µs` vs `gtimer` `5.79 µs`）约 `3.8 µs`。
   - `row_mask_acc` 全局回读清零 + 本地 `page_ids/masks/rows` 写出 + `__threadfence()` 耗时 `3.51 µs`。
3. `ukv_detect_mark_bitmask_kernel`**（**`17.1 µs`**）内部构成**：
   - `page_block` 为运行时变量，导致 `t / page_block`、`t % page_block`、`hit / page_block`、`hit % page_block` 生成软件整除序列；在 H20-3e 探针中特化 `kPageBlock=16`（移位/掩码）直接把主循环从 `3.51 µs` 降至 `2.65 µs`（`-0.86 µs/L`）。
   - `unified_kv_detect.cu:466–469` 使用 512 线程直接对同一共享内存地址 `s_remote_seen / s_hits` 做 `atomicAdd` 造成 16-warp 串行化。
   - 每次 miss 向全局 `[num_reqs, 12672] × 8B = 1.6 MB` `row_mask_acc` 做随机 64-bit `atomicOr`（而 `page_block=16` 下每页掩码仅需 **16-bit**，72K 活跃页全行仅 `9 KB`，完全可留片上 SMEM）。

---

## 3. 下一阶段优化路线（按推荐执行顺序）

### 路线 A：单核协作大融合 `detect + publish + O(1) map` + 底层特化（预计净省 `~1.5–1.9 ms/tok`）

**目标**：把当前 3 核串联（`detect_mark` `17.1 µs` + `fused_publish` `21.4 µs` + `map` `~0.4 µs` 暴露 ≈ `39 µs/L`）压入**单个** `<<<num_requests, 512>>>` **协作核**（`~18–22 µs/L`），同时把 Producer TMA 启动时刻提前 `~15–20 µs`（消除 `CTA=2` 下 `wait` 暴露）。

#### A-1. 架构前提与回退边界

- 适用条件（运行期自动判定，不满足则透明走当前 `detect_mark → fused_publish → map` 路径）：
  - `num_requests <= max_coop_ctas`（H20-3e 上 `512` 线程/CTA 可全驻留 `>= 78` CTAs，覆盖 `bs <= 156` @ PP2）；
  - `page_block <= 16`（或 `32`），`active_pages <= 8192`（`uint16_t s_row_masks[8192]` 仅 `16 KB`，`uint32_t s_bits[256]` 仅 `1 KB`）；
  - 仅用于 `bitmask_only` + `token_rows` + `!grouping`（即当前 GLM-5.1-FP8 线上默认稳态配置）；MTP（每请求 `1+k` 行）可在同一 CTA 内按行循环，依然由单 CTA 独占该请求的目录与掩码。

#### A-2. 单核内执行流水线（`ukv_detect_publish_map_kernel`）

1. **Phase 0（开局与异步重叠）**：
   - `threadIdx.x == 0` 提前发射 `slot_probe = ukv_acquire_load_u32(...)`（不阻塞，与本地建表并行）；
   - 初始化片上 SMEM：`s_hash_keys[2048]`、`s_bits[active_words]`、`s_row_masks[active_pages]`（`uint16_t`，总 SMEM 约 `~26–32 KB`，每 SM 可驻留多 CTA 满足协作上限）。
2. **Phase 1（单请求 Detect + 片上 Mark）**：
   - 编译期模板特化 `kPageBlock = 16`（消灭所有 `idiv/irem`）；
   - 遍历该请求的 `topk` 行（1 行或 MTP `1+k` 行），查表 + `tokbuf` 命中更新；
   - 命中的 remote token 直接在 SMEM 内做 `atomicOr(&s_bits[page >> 5], ...)` 与 `atomicOr(&s_row_masks[page], 1u << (t & 15))`——**零全局** `bitmap` **/** `row_mask_acc` **写回与清零**；
   - `s_remote_seen / s_hits` 改用 warp shuffle 归约，消除 512-way SMEM `atomicAdd`。
3. **Phase 2（紧凑计划 +** `grid.sync()` **+ 优先释放 Wire）**：
   - 在 SMEM 内扫描 `s_bits` 得到本请求的 `row_pages`、`s_pages[]`、`s_masks[]`、`req_whole`、`req_part`；
   - 写出小摘要到 `stage_scratch` 后执行一次 `cg::this_grid().sync()`；
   - **优先计算** `rows_out` **与写入** `FetchRequest`**（**`logical_page_ids / row_masks / staging_rows`**）**；
   - **精简系统级释放**：利用 `FetchRequest/FetchControl` 全在本地 GPU 的事实，改为仅一次 `grid.sync()`（保证所有 CTA 本地写出已入 GPU L2）+ 由 `blockIdx.x == 0` 写入各 Producer 头字段后执行 **1 次** `__threadfence_system()` + 由 `threadIdx.x < num_producers` **并行发射** `st.release.sys`**（**`request_ready = 1`**）**（把 4 次串行 `2.41 µs` 压至 `0.60 µs`，且不再需要每 CTA 一次 `__threadfence_system()`）。
   - **此时 Producer TMA 已立刻启动**（比当前提前 `~15–20 µs`！）。
4. **Phase 3（TMA 阴影内的** `O(1)` **Map +** `global_out` **压缩）**：
   - 在写完 `s_pages[i]` / `s_rows_local[i]` 后，顺手写入片上（或每请求 `active_pages` 大小）直查表 `s_page_row_base[page] = staging_slot_base * 16 + s_rows_local[i]`（未命中页写 `-1`）；
   - `map` **阶段彻底免除** `ukv_map_staging_row` **的核启动、免除二分查找**：每个 remote token 直接 `O(1)` 查 `s_page_row_base[page] + __popc(s_row_masks[page] & ((1u << off) - 1))`；
   - 与 `global_out` 左压缩写回一起执行——全段在 Producer TMA 飞行阴影内完成。

#### A-3. 低风险前置微调（可作为路线 A 的第一步独立验证，预计先拿 `~0.45–0.60 ms/tok`）

如果希望先小步快跑验证编译器与栅栏收益：

1. `unified_kv_peer_fetch.cu`：`ukv_token_rows_fused_publish_kernel` 拆出 `kGrouping=false, kWiden=false, kStagedOnly=true` 轻量特化模板（消掉 `STACK:24` 栈溢出）；`4317` 行改为 `if (threadIdx.x < f.num_producers)` 并行发射 `st.release.sys`（`-1.8 µs/L`）；去掉多余的每 CTA `__threadfence_system()`，改用第二轮轻量栅栏或按 Producer 独立计数。
2. `unified_kv_detect.cu`：为 `page_block == 16` 加编译期模板特化（`-0.86 µs/L`）；`466–469` 行改 warp shuffle 归约；评估生产路径开关跳过 `tb.stats` 每层全局原子累加。

---

### 路线 B（`P2-A`）：打通 `VLLM_COMPILE`（Inductor 融合）与单点 Breakable 图共存（预计净省 `~1.9–2.3 ms/tok`）

**现状**：`vllm/config/vllm.py:1178–1212` 只要检测到 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 就强行把 `self.compilation_config.mode = CompilationMode.NONE`。而若简单设 `VLLM_USE_BREAKABLE_CUDAGRAPH=0`，则：

- 若保持 `UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1`，外层 `CUDAGraphWrapper(FULL)`（`vllm/v1/worker/gpu_model_runner.py:7612`）会在 UKV 主机编排处捕获失败；
- 若同时设 `UNIFIED_KV_FULL_CUDAGRAPH_DECODE=0`，走原生 `PIECEWISE` 会在 `sparse_attn_indexer` 和 `unified_mla_kv_cache_update` 处额外切图，可能新增边界空泡。

**具体实施步骤**：

1. **先用现有环境开关跑一组对比基线（零改代码）**：
   - 在 Cluster 2 上测 `VLLM_USE_BREAKABLE_CUDAGRAPH=0 UNIFIED_KV_FULL_CUDAGRAPH_DECODE=0`，确认 `DeepseekV2Model` 在 UKV 下走 `VLLM_COMPILE` + `PIECEWISE` 的正确性、Inductor 融合恢复效果（`q_a_proj → paged_mqa_logits` 是否从 11 核缩回 4 核）以及实际切图边界耗时。
2. **解耦** `VLLM_COMPILE` **与** `BreakableCUDAGraphWrapper`**（推荐彻底方案）**：
   - 检查 `vllm/config/vllm.py:1207–1212`、`vllm/config/compilation.py:1097–1184` 与 `vllm/v1/cudagraph_dispatcher.py:49–61`：允许在 `VLLM_COMPILE` + `backend="inductor"` + `splitting_ops=["vllm::unified_mla_attention_with_output"]`（或空 `splitting_ops`）下，外层仍使用 `BreakableCUDAGraphWrapper` 在 `unified_mla_attention_with_output` 处单点打断（`sparse_attn_indexer` 在 `decode_step_graph` 关闭时或入图后可一并融合）。
   - 注意排查 `vllm/model_executor/models/deepseek_v2.py:1187` 的 `_should_use_eager_fused_allreduce_norm`：当 `VLLM_COMPILE` 开启后，AllReduce+RMSNorm 应交还 Inductor `AllReduceFusionPass`（与 `Base3` 一致），避免与 eager fused allreduce 重复或冲突。
   - **路线 B+（跨阶段 PDL）**：一旦 `sparse_attn_indexer`（`cooperative_topk_cs4`）与 `detect_mark` 同处图内或同流相连，可让 `detect_mark` 的 `tokbuf` 共享内存建表（`~1.5–3 µs`，不依赖 `topk`）与 `cooperative_topk_cs4`（`bs=24` 仅占 `48 / 78` SMs）通过 PDL 边重叠。

---

### 路线 C（`P2-C`）：单趟统一表稀疏 FlashMLA 核（预计净省 `~1.6–2.1 ms/tok`）

- 当前 `Base3` 单层仅 1 次 `flash_fwd` + 1 次 `combine`（`59.4 µs @ bs=24`），而 UKV 因 `local_head + remote_tail` 拆算需 2 次 `flash_fwd` + 2 次 `combine`（`79.8 µs @ bs=24`）。
- 参考 `vllm/v1/unified_kv/sparse_mla_split.py:98, 1829–1875` 已预留的 `_SINGLE_PASS`（`extra_kv_wait`）接口与 `cmake/external_projects/patches/flashmla-sm90-v32-single-pass.patch`，在当前部署的 FlashMLA 核中补齐/启用单趟融合实现，一次合并 `local + remote + wait + merge_sink`，彻底消掉第 2 趟 `flash_fwd`、`combine` 与 `_merge_sink_kernel`。

---

## 4. 新 Session 启动速查命令

### 4.1 本地构建与单测门禁

```bash
# 编译两个扩展（sm_90）
cd /dockerdata/wt-ukv-glm51-dp4/csrc/unified_kv_detect && TORCH_CUDA_ARCH_LIST="9.0" /dockerdata/ukv3m/venv_hk0118/bin/python setup.py build_ext --inplace
cd /dockerdata/wt-ukv-glm51-dp4/csrc/unified_kv_peer_fetch && TORCH_CUDA_ARCH_LIST="9.0" /dockerdata/ukv3m/venv_hk0118/bin/python setup.py build_ext --inplace

# 运行 298 项 GPU 比特精确与图重放单测（注意将本地 csrc 目录放在 PYTHONPATH 最前）
cd /dockerdata/wt-ukv-glm51-dp4 && \
PYTHONPATH=/dockerdata/wt-ukv-glm51-dp4/csrc/unified_kv_detect:/dockerdata/wt-ukv-glm51-dp4/csrc/unified_kv_peer_fetch:/dockerdata/wt-ukv-glm51-dp4/csrc/unified_kv_lru:/dockerdata/wt-ukv-glm51-dp4 \
/dockerdata/ukv3m/venv_hk0118/bin/python -m pytest \
  tests/kernels/test_unified_kv_fused_publish.py \
  tests/v1/unified_kv/test_detect_kernel.py \
  tests/v1/unified_kv/test_multi_producer_peer_fetch.py \
  tests/v1/unified_kv/test_split_triton_kernels.py \
  tests/v1/unified_kv/test_dsv32_split_attention.py \
  tests/v1/unified_kv/test_token_buffer_kernels.py -q
```

### 4.2 Cluster 2 同步与 78 层压测验收（`Pair A: 28.12.129.189 + 28.12.24.101`, `Pair B: 28.12.25.88 + 28.12.130.121`）

```bash
# 同步修改后的文件到 /dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4{,_ext} 并分发 4 节点后，启动压测：
/dockerdata/ukv3m/venv_hk0118/bin/python -u /dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_tier1_hg18_vs_base_c2.py \
  --mode ukv_tier1_hg18 \
  --host-a 28.12.129.189 --host-b 28.12.24.101 --proxy-port 18324 \
  --tag P5_next_opt_prof24 \
  --p0p1 --persistent-ctas 2 --accuracy-check \
  --levels 8,16,24,32 --profile-bs 24
```
