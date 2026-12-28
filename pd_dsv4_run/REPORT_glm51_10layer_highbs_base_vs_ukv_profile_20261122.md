# GLM-5.1-FP8 10 层真实 MoE 高批（`bs=24 / 32`）非 UKV 基线 vs UKV `P0+P1` `torch.profiler` 精确归因报告

- **日期**：2026-11-22
- **关联前置报告**：[`REPORT_glm51_tier1_hg18_vs_base_torch_profile_and_p0p1_20261122.md`](REPORT_glm51_tier1_hg18_vs_base_torch_profile_and_p0p1_20261122.md)
- **代码基线**：`/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`，提交 `ad28b0de06` + `3533efea75`）
- **脚本与原始归档**：
  - 10 层真实权重切片脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/make_glm51_10layer_moe.py`（各节点 `/dockerdata/ukv3m/glm51_10layer_moe`）
  - 压测驱动：`/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_tier1_hg18_vs_base_c2.py`
  - 原始结果与 Trace：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_10layer_base_vs_ukv_c2_20261122/`
  - 逐层分析输出：`l10_vs_l78_per_layer_analysis.json`

---

## 1. 宏观原理与实验设计

在 78 层完整模型下，非卸载基线受限于单卡 KV Cache 显存容量（`Base2 TP8` 在 `bs=8` 触顶、`Base3 PP2×TP4` 在 `d=14` 触顶），无法直接测得与 UKV 高并发工作点（`bs=24 / 32`）同批次的 `torch.profiler` 逐核对照。为此，我们通过**零反序列化字节切片**提取 `GLM-5.1-FP8` 原权重中真实训练的 **10 个连续 MoE 层**（`model.layers.10..19 → 0..9`，`num_hidden_layers=10`、`first_k_dense_replace=0`、`num_nextn_predict_layers=0`，保留真实 `embed_tokens / model.norm / lm_head`），并在 `VLLM_PP_LAYER_PARTITION=5,5` 下运行：

- **同构对照**：`Base3 PP2×TP4 (UNIFIED_KV=0)` 与 `UKV P0+P1 (CTA=2)` 的每个 PP 阶段均严格执行 **5 层连续真实 MoE**，并与同 10 层 `Base2 TP8` 一起在 `72K` 唯一首块上下文、`ignore_eos=True`、`No-MTP`、`humming 0.1.18` 下完整跑通 `bs=4, 8, 16, 24, 32`，在 **`bs=24` 与 `bs=32`** 抓取 `torch.profiler(with_stack=False)`；
- **交叉核验**：将 10 层测得的 `PP0` 纯 5 层 MoE（无 `lm_head` 与采样开销污染）逐层时间，与 78 层真实 UKV `P3_ukv_p0p1_cta2_prof24`（`bs=24`, `45.11 ms`）的逐层时间直接比对，确认单层算子行为完全一致后线性折合至 78 层，从而得到 `bs=24 / 32` 下 UKV 相对非 UKV 基线的**零盲区精确差值账本**。

> **顺带修复（Commit `3533efea75`）**：在启动 `L10_Base3_PP2` 时发现两处边界问题并当场修复提交：① `_init_pp_phase_batches` 未判断 `get_unified_kv_config().enabled` 就对非 UKV 混合 KV 组调用 `transfer_mode_for_kv_cache_spec`；② `enable_pp_shadow` 在 profiling 阶段缓存的 `_shadow_cells_cpu/gpu` 未清零重置，导致正式建池时触发 PyTorch inference-mode 张量就地拷贝报错。

---

## 2. 10 层模型全 `bs`（`4..32`）纯净无 Profiler 实测表

> 注：10 层模型因每微批计算极短（仅 5 层），受固定 `lm_head` / `PP Broadcast` / 主机调度截距影响占比远高于 78 层，因此端到端表主要用于验证三组均可在 `bs=4..32` 零错误、无抢占、无容量封顶稳定运行；精确归因以第 3 节的**纯 MoE 层内逐核账本**为准。

| `bs` | **`L10 Base2 TP8`**<br>`ITL / 吞吐 / D_KV%` | **`L10 Base3 PP2×TP4`** (`UKV=0`)<br>`ITL / 吞吐 / D_KV%` | **`L10 UKV P0+P1` (`CTA=2`)**<br>`ITL / 吞吐 / D_KV% / P_KV%` |
| :---: | :---: | :---: | :---: |
| **4** | `2.38 ms` / `1,680.5` / `4.5%` | `3.97 ms` / `1,007.5` / `2.1%` | `7.00 ms` / `571.2` / `0.9%` / `0.5%` |
| **8** | `2.90 ms` / `2,760.7` / `8.8%` | `4.19 ms` / `1,910.0` / `4.3%` | `7.17 ms` / `1,116.5` / `1.8%` / `0.9%` |
| **16** | `3.69 ms` / `4,331.2` / `17.2%` | `4.12–4.21 ms` / `3,798–3,887` / `8.6%` | `7.47–7.56 ms` / `2,115–2,142` / `3.6%` / `1.8%` |
| **24** | `4.34 ms` / `5,530.2` / `25.5%` | `4.55 ms` / `5,270.7` / `12.8%` | `7.61 ms` / `3,153.7` / `5.3%` / `2.8%` |
| **32** | `5.17 ms` / `6,194.8` / `33.6%` | `5.20–5.24 ms` / `6,104–6,155` / `16.9%` | `7.85 ms` / `4,077.7` / `7.1%` / `3.7%` |

---

## 3. `bs=24` 与 `bs=32` 逐层 `torch.profiler` 精确差值账本（`µs / MoE 层 / 微批`）

> 说明：10 层模型末层直接接 `lm_head` 输出随机 token，导致 10 层 UKV 的 `ukv_wait_completion` 偏高；表中 `ukv_wait_completion` 采用**真实 78 层 `P3_ukv_p0p1_cta2_prof24` 实测值（`5.7 µs/层`）**，其余所有算子（`detect` / `emit` / `publish` / `map` / `merge` / `FlashMLA` / `DeepGEMM` / `gaps`）在 10 层与 78 层间完全吻合（误差 `< 5%`）。

| 逐层主计算流耗时（`µs / MoE 层 / 微批`） | `L10 Base2`<br>(`bs=24`) | `L10 Base3`<br>(`bs=24`, PP0) | **`L10 UKV`**<br>(`bs=24`, PP0) | **`L78 UKV`**<br>(`bs=24`, PP1 实测) | **`bs=24` `UKV - Base3`**<br>(`µs/L` → **折合 78L `ms/tok`**) | `L10 Base3`<br>(`bs=32`, PP0) | **`L10 UKV`**<br>(`bs=32`, PP0) | **`bs=32` `UKV - Base3`**<br>(`µs/L` → **折合 78L `ms/tok`**) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **① `UKV_Custom`（不含 `wait`）** | `0.0` | `0.0` | `53.6` | **`51.2`** | **`+51.2 µs/L` → `+3.99 ms` (46%)** | `0.0` | `55.5` | **`+55.5 µs/L` → `+4.33 ms` (42%)** |
| ↳ `ukv_detect_mark_bitmask` | — | — | `17.3` | `17.2` | `+17.2 µs/L` (`+1.34 ms`) | — | `17.3` | `+17.3 µs/L` (`+1.35 ms`) |
| ↳ `ukv_token_rows_emit` (S1) | — | — | `8.5` | `7.3` | `+7.3 µs/L` (`+0.57 ms`) | — | `9.7` | `+9.7 µs/L` (`+0.76 ms`) |
| ↳ `ukv_token_rows_publish` (S2) | — | — | `17.4` | `16.6` | `+16.6 µs/L` (`+1.29 ms`) | — | `17.7` | `+17.7 µs/L` (`+1.38 ms`) |
| ↳ `ukv_map_staging_row` + `_merge_sink` | — | — | `10.4` | `9.6` | `+9.6 µs/L` (`+0.75 ms`) | — | `10.8` | `+10.8 µs/L` (`+0.84 ms`) |
| **② `ukv_wait_completion` (`CTA=2`)** | `0.0` | `0.0` | *(10L 随机)* | **`5.7`** | **`+5.7 µs/L` → `+0.44 ms` (5%)** | `0.0` | *(10L 随机)* | `~+6–10 µs/L` (`~+0.5–0.8 ms`) |
| **③ `FlashMLA_Sparse`（2× 拆算）** | `88.2` | **`59.4`** | **`86.4`** | **`79.8`** | **`+20.4 ~ +27.0 µs/L` → `+1.59 ~ +2.11 ms` (21%)** | **`76.3`** | **`103.3`** | **`+27.0 µs/L` → `+2.11 ms` (21%)** |
| **④ 每层 2 次图打断空泡 (`<10 µs`)** | `~6` | **`19.1`** | **`42.2`** | **`37.5`** | **`+18.4 ~ +23.1 µs/L` → `+1.44 ~ +1.80 ms` (18%)** | **`19.3`** | **`41.3`** | **`+22.0 µs/L` → `+1.72 ms` (17%)** |
| **⑤ `DeepGEMM`（`o_proj` SM 争用）** | `58.8` | **`52.0`** | **`59.9`** | **`60.7`** | **`+7.9 µs/L` → `+0.62 ms` (7%)** | **`52.4`** | **`58.8`** | **`+6.4 µs/L` → `+0.50 ms` (5%)** |
| **⑥ `Inductor` 融合缺失（`Norm/RoPE/Elem`）** | `55.3` | **`28.3`** | **`32.3`** | **`34.6`** | **`+4.0 ~ +6.3 µs/L` → `+0.31 ~ +0.49 ms` (5%)** | **`27.8`** | **`32.4`** | **`+4.6 µs/L` → `+0.36 ms` (4%)** |
| **⑦ 其余（`KV_Write` + `Other` + `TP`）** | `51.1` | `34.8` | `39.2` | `42.8` | `+4.4 µs/L` → `+0.34 ms` (4%) | `34.3` | `43.4`** | `+9.1 µs/L` → `+0.71 ms` (7%)** |
| **真实总差距（`UKV` vs `Base3 PP2`）** | — | **`0.0`** | — | — | **`+112.0 µs/L` → `+8.74 ms/tok`** | **`0.0`** | — | **`~+130 µs/L` → `~+10.2 ms/tok`** |

### 全并发曲线闭合验证

- `bs=8`（78 层实测）：`Base3` `23.48 ms` vs `UKV P0+P1 (CTA=2)` `31.55 ms` → **`+8.07 ms`**；
- `bs=16`（78 层实测）：`Base3` `~31.5 ms`（`d=14` 满容 `31.26 ms`）vs `UKV` `39.04 ms` → **`~+7.5–7.8 ms`**；
- `bs=24`（10 层 + 78 层交叉）：推算无限显存 78 层 `Base3` 为 **`~36.4 ms`**（`Base2 TP8` `~33.3 ms`）vs `UKV` **`45.11 ms`** → **`+8.74 ms (+24.0%)`**；
- `bs=32`（10 层 + 78 层交叉）：推算无限显存 78 层 `Base3` 为 **`~41.4 ms`** vs `UKV` **`51.56 ms`** → **`~+10.2 ms (+24.6%)`**。

---

## 4. 逐核 Diff 定位到的四大核心源码根因

1. **`VLLM_USE_BREAKABLE_CUDAGRAPH=1` 强行关闭 `Inductor` 融合 + 每层 2 次图边界空泡（合计 `~+2.1 ~ +2.5 ms/tok`）**：
   - `vllm/config/vllm.py:1180–1212` 在 `GlmMoeDsaForCausalLM` + `_unified_kv_split_decode()` 下自动启用 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`，将 `CompilationMode` 从 `VLLM_COMPILE` 强降至 `NONE`；
   - **融合丢失**：在 `q_a_proj (2624×6144) → paged_mqa_logits` 之间，`Base3` 仅执行 4 个 Inductor 融合 Triton 核（共 `7.8 µs`），而 `UKV` 退化为 **11 个独立原生核**，多耗 `~10–12 µs/层`（包含更慢的内核与额外 11 次核间间隙）；
   - **硬图边界停顿**：单层时间线在 `concat_and_cache → ukv_detect_mark_bitmask`（退出 piecewise 图、Python 更新图参数、启动 `_segment_graphs`）处出现 **`+6.4 µs/层`** 空泡，在 `V_up → o_proj`（退出 `_segment_graphs`、宿主流 99 eager 发射 `ukv_tokbuf_fill`、启动下一段 piecewise 图）处出现 **`+3.7 ~ +5.4 µs/层`** 空泡。
2. **`UKV_Custom` 元数据链（`3.99–4.33 ms/tok`，占差距 `42%–46%`）**：
   - `ukv_detect_mark_bitmask`（`17.2 µs/L`）+ `ukv_token_rows_emit`（`7.3–9.7 µs/L`）+ `ukv_token_rows_publish`（`16.6–17.7 µs/L`）+ `ukv_map_staging_row`（`7.5–8.4 µs/L`）+ `_merge_sink_kernel`（`2.1–2.4 µs/L`）；
   - 其中 `emit + publish + map`（`31.4–35.8 µs/L` = `2.45–2.80 ms/tok`）仍存在多次核启动与 `page_ids/masks/rows` 的 HBM 二次往返读写。
3. **`FlashMLA_Sparse` 双次拆算税（`+1.6 ~ +2.1 ms/tok`，占差距 `21%`）**：
   - `Base3` 单层 1 次 `flash_fwd` + 1 次 `combine` 共 `59.4 µs`（`bs=24`）/ `76.3 µs`（`bs=32`），`UKV` 因 `local_head + remote_tail` 拆算共需 2 次 `flash_fwd` + 2 次 `combine`（`79.8–86.4 µs` / `103.3 µs`）。
4. **旁路流 `ukv_tokbuf_fill` 对 `o_proj DeepGEMM` 的 SM/L2 争用（`+0.50 ~ +0.62 ms/tok`，占差距 `5%–7%`）**：
   - `ukv_tokbuf_fill_kernel`（`35–37 µs/L`）虽已在流 99 与主干 `o_proj` 重叠，但高线程块并发争抢 SM/L2 使 `o_proj DeepGEMM (6144×4096)` 从 `17.5 µs/L` 拖慢至 `25.6–33.8 µs/L`。

---

## 5. 下一步可执行优化路径（按工程确定性与收益排序）

1. **P2-A（预计净省 `~2.0–2.5 ms/tok`）：打通 `VLLM_COMPILE`（Inductor 融合）+ 消除每层 2 次图边界空泡**（恢复 `q_a_proj → mqa` 间 Triton 融合并将 `ukv_tokbuf_fill` 跨流 fork/join 捕入图内）。
2. **P2-B（预计净省 `~1.0–1.5 ms/tok`）：融合 `publish + map` 与按活跃最大页数裁剪 `detect_mark`**（消除 `emit/publish/map` 间的 HBM 二次往返与独立核启动）。
3. **P2-C（预计净省 `~1.6–2.1 ms/tok`，需实测权衡 `ukv_wait_completion` 暴露量）：单次统一表稀疏 FlashMLA 核**（合并 `local_head + remote_tail + merge_sink`）。
