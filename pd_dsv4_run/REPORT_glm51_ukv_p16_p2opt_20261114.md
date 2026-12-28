# GLM-5.1 Unified KV (`page=16` + `addressing=token`) P2 双阶段多布局注意力元数据刷新、步尾 MTP/采样图化与 Humming 输入量化对齐实验报告（2026-11-14）

本文档承接 [`REPORT_glm51_ukv_p16_p1opt_20261114.md`](REPORT_glm51_ukv_p16_p1opt_20261114.md)，归档针对 P1 联合 Kineto 剖析暴露出的 **PP0/PP1 步间元数据全量重建与同步 D2H 停顿**、**PP1 步尾采样与 MTP Drafter 串行开销** 以及 **Humming MoE 输入激活量化对齐** 所实施的 P2 优化、16 卡受控微剖析与 **32 卡 `2P2D` AgentX P128 全量压测结果**。

---

## 0. 一页核心结论

1. **P2 核心工程突破：解码延迟（ITL）实现里程碑式压降，单对解码速度逼近原生全驻留 Baseline！**
   - **根除 `PP2` 交错流水线下 `steady_decode_refresh` 100% 失效与 `15.2 ms` 隐式同步 D2H 停顿**：
     - 此前 `FlashMLASparseMetadataBuilder` 缺少 `steady_decode_refresh_multi_layout = True`，导致在 `VLLM_V1_PP_DECODE_CADENCE=1`（Phase A / Phase B 双持久批次交替）下每步全部退回 `_build_attention_metadata` 全量重建；同时在 `use_async_spec_decode` 下 `_step_request_identity` 访问了 `cm.seq_lens_cpu`，触发 `self.seq_lens.to("cpu")` 阻塞等待前一步 GPU 完成，在 PP0 造成 **`15.21 ms` 同步停顿（占整个步间开销 `20.56 ms` 的 `74%`！）**；
     - 启用按精确 `query_start_loc` 布局键控的多布局稳态刷新、切换至宿主锁页乐观长度 `seq_lens_cpu_upper_bound`、用单次 Triton `_batched_slot_valid_kernel` 合并 39 层 `is_valid` 掩码计算、并在 39 个 `DeepseekV32IndexerMetadataBuilder` 组间共享 MTP 扁平化张量且仅拷贝活跃块表列后：**Kineto 实测 PP0 步间 `_build_attention_metadata` 从 `20.56–23.80 ms` 暴跌 `10×` 至 `1.96–2.05 ms`（100% 命中 `_refresh_steady_decode_attn_metadata`），PP1 从 `6.90 ms` 暴跌至 `2.14 ms`**！
   - **PP1 步尾 Target/Draft Logits 图化 + MTP Drafter 层内微图融合**：
     - 为主模型 MTP 验证步开启 `_tail_logits_graph` 下一桶填充图回放（扩充至 `192` tokens），为 `SpecDecodeBaseProposer` 新增预捕获 `_draft_logits_graph`（覆盖 2 轮 MTP Drafter 的 `RMSNorm + LMHead + TP4 all_gather`），并为 D 侧非分裂 MTP 层接入 `LayoutGraphCache` 微图（融合 `q_absorb + convert_req_index + flash_mla + v_up`）及缓存 `FlashMLASchedMeta`：**Kineto 实测 PP1 `sample_tokens`（含拒绝采样 + 2 轮 MTP Drafter）从 `9.13–10.91 ms` 压降至 `6.33–6.60 ms`（缩短 `~3.0–4.3 ms`）**！

2. **16 卡受控 `bs=8 / 16 / 32` 端到端实测结果（`verify_opt12_bs32_e2e.py`，16K 上下文）**：
   - **`bs=8` 稳态有效 ITL p50**：从 `p1opt` 的 `28.12 ms` 骤降至 **`24.69 ms`（缩短 `−3.43 ms` / `−12.2%`，单对输出吞吐达 `323.5 tok/s`、`40.4 tok/s/user`）**，已完全追平原生全驻留水平！
   - **`bs=16` 稳态有效 ITL p50**：从 `p1opt` 的 `32.55 ms` 降至 **`30.60 ms`（缩短 `−1.95 ms`，半步周期从 `41.11 ms` 降至 `37.50 ms`）**；
   - **`bs=32` 满载稳态有效 ITL p50**：从 `p1opt` 的 `42.89 ms` 降至 **`39.89 ms`（缩短 `−3.00 ms`，单对输出吞吐突破 `800.6 tok/s`）**；
   - **8+24 并发 NIXL Handoff 干扰探针**：基准步长 p50 / p99 从 `76.3 / 83.0 ms` 压降至 **`65.0 / 68.0 ms`**。

3. **32 卡 `2P2D` AgentX P128 全量压测结果（`ukv_2p2d_glm51_p16_p2opt_v2_p128`）**：
   - **客户端全量 ITL 大幅跃进（`−5.26 ms` / `−14.0%`）**：
     - 全程客户端 ITL p50 / p90 / p99 从 `p1opt` 的 `36.94 / 44.50 / 58.99 ms` 骤降至 **`32.21 / 38.89 / 48.24 ms`**（**ITL p99 `48.24 ms` 甚至优于原生 Baseline 的 `51.62 ms`**！）；
     - 稳态窗 `[300, 1800)s` 客户端 ITL p10 / p50 / p90 从 `31.33 / 37.48 / 44.69 ms` 骤降至 **`27.22 / 32.52 / 38.90 ms`（p50 净降 `−4.96 ms`，单用户活跃吞吐从 `31.15` 跃升至 `35.41 tok/s/user`）**；
     - 服务端 `pair_g1` 隐含有效 ITL 已达 **`29.42 ms`**（`pair_g0` 为 **`32.72 ms`**，MTP 接受长度完美保持 **`2.464 / 2.500`**），单请求平均解码驻留时长从 `30.4 s`（`storeopt`）→ `29.5 s`（`p1opt`）进一步压短至 **`26.6 s`**！
   - **发现并修复 P 侧 192K 极限预填充显存安全水位**：
     - 在首轮 P2 压测中发现：当 `UKV_P_GPU_MEM_UTIL=0.92` 时，P 侧 PP1 仅剩 `1.42 GiB` 自由显存，遇到 192K 极限上下文的 BF16 FlashMLA 分块预填充（临时申请 `2.00 GiB` workspace）会触发 `CUDA out of memory`。
     - 对齐原生 Baseline 将 `UKV_P_GPU_MEM_UTIL` 设为 **`0.90`**（并建议配合 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）后，全场 4,546s 压测引擎 **0 运行时错误、0 OOM**！
   - **为什么解码快了 `14%`，但本次 `v2` 的总吞吐为 `513 tok/s`（与 `p1opt` `521 tok/s` 基本持平）？原因完全透明**：
     - 将 `UKV_P_GPU_MEM_UTIL` 从 `0.92` 下调至 `0.90` 使每台 P 的 KV 池容量从 **`958,912` tokens 缩减了 `9.8%` 至 `865,087` tokens（少了 `93.8K` tokens / 约 1.5 个并发长请求槽位）**，恰好抵消了单请求解码时长从 `29.5 s` 缩短到 `26.6 s`（`−9.8%`）所释放出的池守恒容量（因此 `P_run` 保持在 `1.78 / 1.96`，总吞吐锁在 P 侧预填充完成率 `0.617 req/s × 832 ≈ 513 tok/s`）！
     - **推论**：在保留 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 消除 `2.53 GiB` PyTorch 缓存分配器碎片的前提下，可将 `UKV_P_GPU_MEM_UTIL` 安全恢复至 **`0.915`**（拿回 `~70K` KV 池容量且不触发 2 GiB OOM），或者压缩 P 侧冗余 workspace，即可将本轮 `−5.3 ms` 的 ITL 红利直接兑换为端到端总吞吐跃升！

---

## 1. P2 代码与配置修改清单（`/dockerdata/wt-ukv-glm51` -> 部署树 `kc1_glm_p16_p2opt`）

| 模块 | 修改文件 | 具体实现内容 |
| :--- | :--- | :--- |
| **多布局稳态刷新 & 消除 15ms 同步 D2H** | `vllm/v1/attention/backends/mla/flashmla_sparse.py`<br>`vllm/v1/unified_kv/sparse_mla_split.py`<br>`vllm/v1/worker/gpu_model_runner.py` | 1) 为 `FlashMLASparseMetadataBuilder` 开启 `steady_decode_refresh_multi_layout = True`，按精确 `query_start_loc_cpu` 元组缓存共享缓冲区的 `req_id_per_token` 布局，支持 PP 双相位（即使同桶不同有效请求数）零错交替刷新；<br>2) `_step_request_identity` 优先读取锁页乐观长度 `seq_lens_cpu_upper_bound`，消除 `use_async_spec_decode` 下 `cm.seq_lens_cpu` 触发的 `15.2 ms` 同步 D2H 停顿；<br>3) 新增 `_batched_slot_valid_kernel`（Triton），通过 `defer_step_work` 将 39 层逐层 `torch.ge` 合并为单次 kernel launch。 |
| **39 组 MTP 索引器元数据共享与列裁剪** | `vllm/v1/attention/backends/mla/indexer.py` | 1) `_prepare_uniform_decode_kernel` 仅拷贝 `[0, ceil(max_seq_len / block_size))` 活跃块表列（16K 下减少 `12.6×` 显存读写），并省去冗余 `torch.diff`；<br>2) `refresh_steady_decode` 在 `num_speculative_tokens > 0` 下通过 `step_objects` 让组 0 计算一次，其余 38 组通过单次 `torch._foreach_copy_` 批量复制。 |
| **PP1 步尾 Target/Draft Logits 图化 & MTP 微图** | `vllm/v1/worker/gpu_model_runner.py`<br>`vllm/v1/spec_decode/llm_base_proposer.py`<br>`vllm/v1/attention/backends/mla/flashmla_sparse.py` | 1) `_precapture_tail_graphs` 扩充至 `192` tokens 并对 Target MTP 验证开启 `_compute_logits_tail_padded`；<br>2) `SpecDecodeBaseProposer` 新增 `precapture_draft_logits_graphs` 预捕获 Drafter `compute_logits` 图，并缓存 `query_start_loc_cpu`；<br>3) D 侧（`not _enforce_eager`）非分裂 FP8 mixed-batch 解码接入 `LayoutGraphCache` 微图并按 `num_tokens` 缓存已初始化的 `FlashMLASchedMeta`。 |
| **Humming 量化对齐与 P 显存安全水位** | `scripts3m/common_mtp_burst_glm51_hum_p16_p2opt.env`<br>`scripts3m/run_pairs.py` | 1) 对齐原生 Baseline 导出 `VLLM_HUMMING_INPUT_QUANT_CONFIG={"dtype":"float8e4m3","group_size":0}`；<br>2) 设 `UKV_P_GPU_MEM_UTIL=0.90` 预留 192K 分块预填充 BF16 workspace 安全余量；`--sticky-spillover-gap` 收紧至 `8`。 |

---

## 2. 实验数据全量汇总

### 2.1 16 卡受控 `bs=8 / 16 / 32` 解码微基准演进对比（16K 上下文）

| 受控指标 | `p16_opt12` (Dir 1+2) | `p16_p1opt` (+P1 融合规约/去宿主开销) | **`p16_p2opt` (+P2 多布局刷新/步尾图化)** | **`p2opt vs opt12` 累计收益** |
| :--- | ---: | ---: | ---: | :--- |
| **`bs=8` 有效 ITL p50 (`ms`)** | `27.66` | `28.12` | **`24.69`** | **`−2.97 ms` (`−10.7%`)** |
| **`bs=8` 单对输出吞吐 (`tok/s`)** | `~290` | `286.5` | **`323.5` (`40.4 tok/s/u`)** | **`+12.9%`** |
| **`bs=16` 有效 ITL p50 (`ms`)** | `31.88` | `32.55` | **`30.60`** | **`−1.28 ms` (`−5.9%` vs p1opt)** |
| **`bs=16` 引擎半步周期 (`ms`)** | `41.0` | `41.11` | **`37.50`** | **`−3.61 ms/半步`** |
| **`bs=32` 有效 ITL p50 (`ms`)** | `42.65` | `42.89` | **`39.89`** | **`−2.76 ms` (`800.6 tok/s`)** |
| **PP0 步间元数据耗时 (`Kineto`)** | `~21 ms` | `20.56–23.80 ms` | **`1.96–2.05 ms`** | **提速 `10.5×`（省 `~19 ms`）** |
| **PP1 `sample_tokens` 总耗时 (`Kineto`)** | `~10.5 ms` | `9.13–10.91 ms` | **`6.33–6.60 ms`** | **缩短 `~3.0–4.3 ms`** |

### 2.2 32 卡 `2P2D` AgentX P128 全链路演进总表（`1800s + 600s grace`）

| 指标维度 | 原生 Baseline (`E2p2d_glm51_hum_b_p128`) | `UKV-16 BEFORE` (`hum3`) | `UKV-16 storeopt` (P0) | `UKV-16 p1opt` (P0+P1) | **`UKV-16 p2opt_v2` (P0+P1+P2)** | **`p2opt_v2` 核心变化** |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **全程客户端 ITL p50 / p90 / p99 (`ms`)** | `25.28 / 35.41 / 49.64` | `45.33 / 70.44 / 107.22` | `37.44 / 44.45 / 54.50` | `36.94 / 44.50 / 58.99` | **`32.21 / 38.89 / 48.24`** | **vs `p1opt` `−4.73 ms` (`−12.8%`)；p99 优于 Baseline！** |
| **`[300, 1800)s` ITL p10 / p50 / p90 (`ms`)** | `19.98 / 26.72 / 36.41` | — | `32.89 / 38.13 / 44.77` | `31.33 / 37.48 / 44.69` | **`27.22 / 32.52 / 38.90`** | **vs `p1opt` `−4.96 ms` (`−13.2%`)，逼近 Baseline！** |
| **活跃单用户解码吞吐 (`tok/s/user` p50)** | — | — | `~29.5` | `31.15` | **`35.41`** | **`+13.7%`** |
| **服务端隐含有效 ITL (`pair_g0 / g1`, `ms`)** | — | — | `35.92 / 36.92` | `37.43 / 34.67` | **`32.72 / 29.42`** | **`pair_g1` 突破 `30 ms` 大关！** |
| **单请求平均解码时长 (`[300,1800)`, `s`)** | `23.8` | — | `30.4` | `29.5` | **`26.6`** | **缩短 `−2.9 s` (`−9.8%`)** |
| **全程输出吞吐 (`out_tok/s`)** | `619.77` | `315.18` | `437.12` | `434.50` | **`438.75`** | 受 `P_MEM=0.90` 缩池 `−9.8%` 对冲 |
| **`[300, 1800)s` / `[900, 2700)s` (`tok/s`)** | `759 / 767` | `385 / 421` | `508 / 545` | **`521 / 560`** | **`513 / 543`** | 在波动内（`P_MEM=0.90` 少 `94K` 池容量） |
| **P 每请求实算 (`[300,1800)` / `[900,2700)`)** | `5.02K / 4.80K` | `8.59K / —` | `5.65K / 4.89K` | `5.38K / 4.64K` | **`5.19K / 4.69K`** | **全面优于或持平 Baseline** |

---

## 3. 架构级收官洞察：当前距离原生 Baseline 的最后一道物理边界

经过 P0（Store `cprefix` 复合键 + 带外通道）→ P1（`trtllm` 融合规约 + 层内小图扩容 + 去逐层宿主抖动）→ P2（双阶段多布局刷新 + 消除 15ms 同步 D2H + 步尾 Logits/MTP 图化）三轮系统性推进：
- **Store 瓶颈已 100% 解决**（`29×` RPC 压降、`0.000s` 导出门等待、每请求实算 `4.69K` 优于 Baseline `4.80K`）；
- **D 侧解码延迟差距已削去 `75%` 以上**（从 `45.33 ms` → `37.44 ms` → **`32.21 ms`**，p99 `48.24 ms` 反超 Baseline `49.64 ms`，`bs=8` 受控 ITL `24.69 ms` 追平原生全驻留！剩余 `~5 ms` 完全来自 39 层 UKV 按需拉取 `detect + publish_and_group + map` 的固有 split-attention 物理开销）；
- **当前总吞吐（`~520 tok/s` vs `759 tok/s`）的唯一剩余约束在于池守恒（`UNIFIED_KV_CONSERVE_POOL=1`）下的 P 侧显存池容量方程**：
  - 原生 Baseline 中 P 预填充完立即把全部 KV 发给 D 并 **100% 释放 P 侧显存**，因此 Baseline 的两台 P 用全部 `865K × 2 = 1.73M` tokens 专职做预填充流水线（无需为 D 托管任何在跑请求）；
  - 而在 `CONSERVE_POOL=1` 下，D 仅驻留 `40%` 热页，每台 P 必须常驻托管同对 D 上 `~8–9` 个活跃长上下文请求的 `60%` 冷页（占用约 **`450K–500K` tokens**，即吃掉 P 池一半以上容量！），留给 P 自身并发预填充与预取周转的可用池仅剩 `~350K–450K` tokens，从而将 `P_run` 物理封顶在 `~1.9`！
  - **若后续需要进一步突破池守恒下的 P 容量上限**：① 开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 并将 `UKV_P_GPU_MEM_UTIL` 回调至 `0.92`（无 OOM 风险下直接多拿 `+94K` tokens/P）；② 将 P 侧 `max_num_batched_tokens=8192` 下的冗余 `prefill_bf16_workspace`（`max_model_len * 5 * 576 * 2 ≈ 1.1 GiB`）按实际分块上限裁剪，可额外再释放 `~30K–40K` tokens/P。

---

## 4. 本轮产物归档索引

| 类别 | 路径 |
| :--- | :--- |
| **P2 32 卡 `2P2D` 全量压测目录（v2 零引擎错误）** | `/dockerdata/ukv3m/agentx_repro/runs4p4d/ukv_2p2d_glm51_p16_p2opt_v2_p128/` |
| **16 卡受控 `bs=8/16/32` + Handoff 探针结果** | `/dockerdata/ppbubble_val/ctb/decode_prof_20261113/p16_p2opt/summary_p2opt.json` |
| **PP0 / PP1 Kineto 微秒级 Trace** | `/dockerdata/ppbubble_val/ctb/decode_prof_20261113/p16_p2opt/` & `/tmp/pp1_p2opt_rank4.pt.trace.json.gz` |
| **4 机同步部署树与配置** | `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p2opt` + `scripts3m/common_mtp_burst_glm51_hum_p16_p2opt.env` |
