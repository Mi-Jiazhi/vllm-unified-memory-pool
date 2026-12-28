# GLM-5.1-FP8 UKV Decode ITL 下一阶段优化实测报告（路线 A / B / C）

- **日期**：2026-11-23
- **工作树与分支**：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`）
- **核心提交**：
  - `19e5a9a089`：路线 A（单核协作 `detect + publish + O(1) map` + 回退核特化）+ 路线 B（`VLLM_COMPILE` Inductor 融合与 `BreakableCUDAGraphWrapper` 共存）
  - `2d027e7658`：路线 C（交错式局部优先单工作项 SM90 FlashMLA + 多 Producer 核内等待表 `MultiExtraKVWaitTable`）
- **部署同步**：Cluster 2 全 4 节点（`28.12.25.88`、`28.12.130.121`、`28.12.129.189`、`28.12.24.101`）已同步 Python、`sm_90` CUDA 扩展与重编的 `vllm/_flashmla_C.abi3.so`，MD5 全一致。
- **前置计划与原始归档**：
  - 执行计划：[`PLAN_glm51_ukv_p2_decode_itl_next_steps_20261122.md`](PLAN_glm51_ukv_p2_decode_itl_next_steps_20261122.md)
  - 前置报告：[`REPORT_glm51_tier1_hg18_vs_base_torch_profile_and_p0p1_20261122.md`](REPORT_glm51_tier1_hg18_vs_base_torch_profile_and_p0p1_20261122.md)
  - 压测与 Trace 归档：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_tier1_hg18_vs_base_c2_20261122/`
- **实验口径**：`GLM-5.1-FP8`（78 层全无压缩稀疏 MLA）、**No-MTP**、`PP2×TP4 (40,38)`（P 端 `4×DP` + `EP4`）、`humming 0.1.18`、D 端 `--watermark 0.05` + `nostore`、`UNIFIED_KV_PERSISTENT_CTAS=2`（除标明 `CTA=3` 外）、唯一首块 `72,000` tokens、`ignore_eos=True`、`temperature=0.6`、`20 s` 纯净无 Profiler 测量窗 + `bs=24` 单次 `torch.profiler(with_stack=False)` 抓图。

---

## 1. 端到端纯净无 Profiler `ITL(bs)` 与吞吐对照表

> 每格格式：`平均 ITL (ms) / 单 D 吞吐 (tok/s) / P50 (ms) / D_KV%`

| 配置与阶段 | `bs=8` | `bs=16` | `bs=24` | `bs=32` |
| :--- | :---: | :---: | :---: | :---: |
| `Base2 TP8` (`N6`, `u=0.93`) | `21.94 / 364.7 / 21.92 / 94.5%` *(满容)* | *(超容)* | *(超容)* | *(超容)* |
| `Base3 PP2×TP4` (`40,38`, `UKV=0`) | `23.48 / 340.7 / 23.44 / 53.3%` | `31.26 / 447.8 / 31.21 / 93.7%` *(d=14满)* | *(超容, 10L折合 ~36.4 ms)* | *(超容, 10L折合 ~41.4 ms)* |
| 优化前 UKV (`A3`, `CTA=1`) | `32.93 / 242.9 / 32.91 / 21.8%` | `41.38 / 386.7 / 41.36 / 43.3%` | `48.79 / 491.9 / 48.89 / 64.7%` | `55.65 / 575.0 / 55.71 / 86.1%` |
| P0+P1 (`P3`, `CTA=2`) | `31.55 / 253.5 / 31.55 / 22.0%` | `39.04 / 409.8 / 39.06 / 43.8%` | `45.11 / 532.0 / 45.11 / 65.4%` | `51.56 / 620.6 / 51.65 / 87.1%` |
| **本轮起点 `P4_final` (`9eafce885d`)** | `30.64 / 261.1 / 30.64 / 22.0%` | `38.07 / 420.3 / 38.11 / 43.8%` | `44.17 / 543.4 / 44.26 / 65.5%` | `50.79 / 630.1 / 50.87 / 87.1%` |
| **路线 A 单独消融 (`P5a`)** | `30.02 / 266.5 / 30.00 / 22.0%` | `37.26 / 429.4 / 37.30 / 43.8%` | `43.44 / 552.4 / 43.53 / 65.5%` | `49.89 / 641.4 / 49.99 / 87.2%` |
| **路线 A + B (`P5`, `19e5a9a089`)** | `29.02 / 275.7 / 28.98 / 22.0%` | `36.37 / 439.9 / 36.44 / 43.7%` | `42.43 / 565.6 / 42.48 / 65.3%` | `49.34 / 648.6 / 49.38 / 87.0%` |
| *(反例)* 路线 A+B+C 串联版 (`P6`, `CTA=2`) | `29.25 / 273.5 / 29.23 / 22.0%` | `37.19 / 430.3 / 37.22 / 43.8%` | `42.61 / 563.2 / 42.68 / 65.5%` | `50.21 / 637.4 / 50.27 / 87.1%` |
| *(反例)* 路线 A+B+C 串联版 (`P6b`, `CTA=3`) | `28.72 / 278.5 / 28.68 / 22.0%` | `36.57 / 437.5 / 36.57 / 43.8%` | `42.16 / 569.2 / 42.28 / 65.5%` | `49.40 / 647.8 / 49.43 / 87.0%` |
| **路线 A + B + C 交错单趟 (`P7`, `2d027e7658`)** | **`28.16 / 284.1 / 28.11 / 22.2%`** | **`35.69 / 448.3 / 35.68 / 44.1%`** | **`41.51 / 578.2 / 41.52 / 65.9%`** | **`48.03 / 666.2 / 48.05 / 87.6%`** |

### 阶段性收益汇总（均无抢占 `preemptions=0`，无客户端错误 `client_errors=0`）

| 对比维度 | `bs=8` | `bs=16` | `bs=24` | `bs=32` |
| :--- | :---: | :---: | :---: | :---: |
| **路线 A 单独 (`P5a` vs `P4_final`)** | `-0.62 ms (+2.1%)` | `-0.81 ms (+2.2%)` | `-0.73 ms (+1.7%)` | `-0.90 ms (+1.8%)` |
| **路线 B 叠加 (`P5` vs `P5a`)** | `-1.00 ms (+3.5%)` | `-0.89 ms (+2.4%)` | `-1.01 ms (+2.4%)` | `-0.55 ms (+1.1%)` |
| **路线 C 交错单趟 (`P7` vs `P5`)** | `-0.86 ms (+3.0%)` | `-0.68 ms (+1.9%)` | `-0.92 ms (+2.2%)` | `-1.31 ms (+2.7%)` |
| **本轮总计 (`P7` vs `P4_final`)** | **`-2.48 ms (+8.8%)`** | **`-2.38 ms (+6.7%)`** | **`-2.66 ms (+6.4%)`** | **`-2.76 ms (+5.7%)`** |
| **全流程累计 (`P7` vs 优化前 `A3`)** | **`-4.77 ms (+17.0%)`** | **`-5.69 ms (+15.9%)`** | **`-7.28 ms (+17.5%)`** | **`-7.62 ms (+15.9%)`** |

---

## 2. `bs=24` `torch.profiler` 逐层账本闭环（`PP0 TP0`, `µs / 层`）

> 统计口径：从每层 `concat_and_cache_ds_mla_kernel` 起至下一层 `concat_and_cache_ds_mla_kernel` 止（不含首尾非标准层），折合 78 层 `ms/tok` 仅作主计算流贡献参考。

| 逐层主计算流分类（`bs=24`） | `P4b` 基线 (`µs/L`) | `P5a` 路线 A (`µs/L`) | `P5` 路线 A+B (`µs/L`) | **`P7` 路线 A+B+C (`µs/L`)** | `P7` vs `P4b` 净变化（折合 78L） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`UKV_Custom` 元数据链（含 `_merge_sink`）** | `48.45` (`3.78 ms`) | `28.41` (`2.22 ms`) | `28.79` (`2.25 ms`) | **`27.05` (`2.11 ms`)** | **`-21.40 µs/L (-1.67 ms)`** |
| **`ukv_wait_completion`（独立核）** | `7.77` (`0.61 ms`) | `6.28` (`0.49 ms`) | `5.30` (`0.41 ms`) | **`0.00` (`0.00 ms`)** | **`-7.77 µs/L (-0.61 ms)`** |
| **`FlashMLA_Sparse`（含 `combine` + 核内 wait）** | `76.92` (`6.00 ms`) | `76.76` (`5.99 ms`) | `77.07` (`6.01 ms`) | **`67.79` (`5.29 ms`)** | **`-9.13 µs/L (-0.71 ms)`** |
| **`Norm / RoPE / Elem`（Inductor 融合）** | `39.19` (`3.06 ms`) | `39.03` (`3.04 ms`) | `29.78` (`2.32 ms`) | **`29.19` (`2.28 ms`)** | **`-10.00 µs/L (-0.78 ms)`** |
| `Indexer`（`paged_mqa_logits` + `topk`） | `79.83` (`6.23 ms`) | `79.43` (`6.20 ms`) | `79.61` (`6.21 ms`) | `79.95` (`6.24 ms`) | `+0.12 µs/L (+0.01 ms)` |
| `GEMM`（`q_a/b`, `kv_a`, `o_proj`, `W_UK/V`） | `78.29` (`6.11 ms`) | `77.92` (`6.08 ms`) | `77.85` (`6.07 ms`) | `77.65` (`6.06 ms`) | `-0.64 µs/L (-0.05 ms)` |
| `MoE`（`humming` + `router` + `topk`） | `190.83` (`14.88 ms`) | `190.84` (`14.89 ms`) | `190.26` (`14.84 ms`) | `190.59` (`14.87 ms`) | `-0.24 µs/L (-0.02 ms)` |
| `AllReduce`（`trtllm_allreduce_fusion`） | `21.52` (`1.68 ms`) | `22.37` (`1.74 ms`) | `22.09` (`1.72 ms`) | `22.31` (`1.74 ms`) | `+0.79 µs/L (+0.06 ms)` |
| 图边界与核间正空泡（`pos_gaps`） | `28.83` (`2.25 ms`) | `30.98` (`2.42 ms`) | `29.65` (`2.31 ms`) | `28.41` (`2.22 ms`) | `-0.42 µs/L (-0.03 ms)` |
| **逐层平均总跨度 (`span`)** | **`555.05` (`43.29 ms`)** | **`545.29` (`42.53 ms`)** | **`533.69` (`41.63 ms`)** | **`519.80` (`40.54 ms`)** | **`-35.25 µs/L (-2.75 ms)`** |

---

## 3. 各路线关键落地细节与核心发现

### 3.1 路线 A：单核协作大融合 `ukv_detect_publish_map_p16_kernel`
- **实现文件**：`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`、`csrc/unified_kv_detect/unified_kv_detect.cu`、`vllm/v1/unified_kv/{fused_publish,peer_fetch,sparse_mla_split,staging_provider}.py`。
- **关键优化**：
  1. 以单个协作网格核 `<<<num_requests, 512>>>` 取代 `detect_mark_bitmask → fused_publish → map_staging_row` 三核串联；
  2. 将 16-bit 页行掩码打包存放于片上动态 SMEM（`uint16_t[active_pages]`），彻底消除全局 `bitmap` 与 `row_mask_acc` 写回/清零流量；
  3. 单次 `grid.sync()` 后由 `blockIdx.x == 0` 执行 1 次 `__threadfence_system()` 并以 `threadIdx.x < num_producers` 并行发射 `st.release.sys` 尽早拉起 Producer TMA；
  4. 在 TMA 飞行阴影内复用 SMEM 页数组作为 \(O(1)\) 直查表完成 `staging_token_indices` 映射（免除二分查找）与 `global_out` 压缩，`active_pages` 按 1024 页分桶保持 CUDA Graph 缓存键稳定；
  5. 回退路径同步特化：`ukv_token_rows_fused_publish_kernel<true>` 寄存器从 `62` 降至 `34`（零 `STACK:24` 溢出），`ukv_detect_mark_bitmask_kernel` 特化 `kPageBlock=16` 与 warp shuffle 归约。
- **实测效果**：`UKV_Custom` 元数据链由 `48.45 µs/L` 降至 `28.41 µs/L`（`-20.04 µs/L`），同时 `ukv_wait_completion` 因 TMA 提前启动由 `7.77 µs/L` 降至 `6.28 µs/L`。

### 3.2 路线 B：`VLLM_COMPILE`（Inductor 融合）与 `BreakableCUDAGraphWrapper` 共存
- **实现文件**：`vllm/envs.py`、`vllm/config/vllm.py`、`vllm/compilation/{backends,decorators}.py`、`vllm/model_executor/models/deepseek_v2.py`。
- **关键改动**：
  1. 新增 `VLLM_BREAKABLE_CUDAGRAPH_COMPILE=1`（默认开启），允许 `@support_torch_compile` 架构（`GlmMoeDsaForCausalLM` / `DeepseekV32ForCausalLM`）保留 `CompilationMode.VLLM_COMPILE`；
  2. 在 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 时跳过内层 `PIECEWISE` `CUDAGraphWrapper` 与 Inductor partition wrapper，由外层 `BreakableCUDAGraphWrapper` 在 `unified_mla_attention_with_output` 处单点打断捕获，避免嵌套图捕获冲突；
  3. `_eager_allreduce_norm_fusion` 在 `VLLM_COMPILE` 激活时让渡给 Inductor `AllReduceFusionPass`。
- **实测效果**：`Norm / RoPE / Elem` 从 `39.03 µs/L` 降至 `29.78 µs/L`（`-9.25 µs/L`），`q_a_proj → paged_mqa_logits` 间 11 个零碎 ATen 核重新融合为 4 个 Triton 核（`triton_per_fused_*`、`triton_poi_fused_*`、`triton_red_fused_*`），端到端 `bs=8/16/24` 再降 `~0.9–1.0 ms/tok`。

### 3.3 路线 C：从“分段串联退化”到“交错式局部优先单趟 FlashMLA”
- **实现文件**：`cmake/external_projects/patches/flashmla-sm90-v32-single-pass.patch`（重编 `vllm/_flashmla_C.abi3.so`）、`vllm/v1/unified_kv/{peer_fetch,sparse_mla_split}.py`。
- **关键工程发现（`P6` vs `P7`）**：
  1. **旧补丁串联调度退化原因（`P6`）**：初版单趟补丁把 `[0..orig)` 本地块与 `[orig..total)` 远端块串联成一条时间线后再切分到各 SM，导致靠后的 split（如 6 个 split 中的最后 2 个）在 `t=0` 时没有任何本地块可算，直接触发 `wait_for_extra_kv()` 空等 TMA 完整飞行时间，且打破各 SM 负载均衡。实测 `P6` (`CTA=2`) 相比 `P5` 在 `bs=16/32` 反而变慢 `+0.82 / +0.87 ms`。
  2. **交错式局部优先单工作项调度（`P7`）**：在 `splitkv_mla.cuh` 中将每个请求的本地块与远端块**各自按比例均分到该请求的所有 split**，且在同一个 `WorkItem` 与同一个寄存器累加器 `(rO, rL, rM)` 中先循环本地块 `[start_block_idx, end_block_idx)`（让全部活跃 SM 同步用本地计算掩盖 TMA 延迟），仅在首个远端块前执行一次核内等待 `wait_for_extra_kv()`，随后继续累加远端块 `[extra_start_block_idx, extra_end_block_idx)` 并单次写回 `o_accum`。combine 保持单表 `MAX_SPLITS=96`，彻底免除第 2 趟 `flash_fwd`、`combine`、独立 `ukv_wait_completion` 核与 `_merge_sink_kernel`。
  3. **多 Producer 核内等待（DP4 支持）**：新增 64 字节设备端 `MultiExtraKVWaitTable`（由 `wait_target=0, wait_fault=0` 触发），使 `UNIFIED_KV_MLA_SINGLE_PASS=1` 原生支持 4-Producer 扇出。
- **实测效果**：`P7` 相比 `P5`（路线 A+B）在 `bs=8/16/24/32` 上稳定再降 **`-0.86 / -0.68 / -0.92 / -1.31 ms/tok`**，`bs=24` 单趟 FlashMLA+Combine 仅 `67.79 µs/L`（`P5` 为两趟 `77.07 + 5.30 wait + 1.99 merge = 84.36 µs/L`，净省 **`-16.57 µs/L`**）。

---

## 4. 正确性与单测门禁验证

1. **本地 H20-3e 核级单测**：
   - `tests/kernels/test_unified_kv_fused_publish.py` + `tests/v1/unified_kv/` 共 **314/314 PASS**（含 16 组单核 DPM 图重放比特精确测试）；
   - 交错式单趟 FlashMLA 覆盖 `b=1..64`、全零行、单 token、`>32` 块（`1337+711`）、真实异步 4-Producer 侧流延迟释放（阻塞 `5.39 ms` 后比特精确一致）及超时 fault 注入全通；`test_dsv32_split_attention.py` + `test_multi_producer_peer_fetch.py` **10/10 PASS**。
2. **Cluster 2 端到端正确性**：
   - `P5a`、`P5`、`P6`、`P6b`、`P7` 全部通过 **4-DP 短问答（`19 * 27 = 513`）** 与 **4-DP `10K` 唯一针检索（`UKV-P0P1-{0..3}-*`）100% PASS**。

---

## 5. 剩余差距分析（`P7` vs `Base3`）

当前 `P7` 在 `bs=24` 下 `ITL = 41.51 ms`（单 D 吞吐 `578.2 tok/s`），`bs=16` 下单 D 吞吐 `448.3 tok/s` 已追平 `Base3` 满容吞吐（`447.8 tok/s @ d=14`）。距理论无限显存 `Base3`（`bs=24` 10L 折合 `~36.4 ms`）剩余约 `~5.1 ms`，主要由以下三项构成：
1. `ukv_detect_publish_map_p16_kernel` 单核耗时 `26.6 µs/L`（`~2.07 ms`）；
2. 单层 2 次图打断边界空泡（`pre_det_gap ~4.1 µs` + `post_vup_gap ~2.6–5.3 µs`）及旁路 `ukv_tokbuf_fill` 对 `o_proj` 的 SM 争用（`~1.3–1.6 ms`）；
3. `CTA=2` 下单趟 FlashMLA 核内等待长尾（均值 `61.2 µs` vs 中位 `55.4 µs` vs `Base3` `49.7 µs`，`~0.9–1.2 ms`，可进一步评估 `CTA=3` 在 `P7` 下的收益）。
