# DeepSeek-V3.2（61 层, No-MTP）64 卡 `4P4D` AgentX 全矩阵与 16 卡固定 `bs` 综合报告：UKV (`NVLS v3 CTA=4`) vs HiSparse (`A8dp8`) vs Base3 (`PP2×TP4`)

> **日期**：2026-11-26  
> **模型权重**：`deepseek-ai/DeepSeek-V3.2`（61 层, block FP8 `[128,128]`, `max_position_embeddings=163840`, No-MTP, `humming 0.1.18`, `fp8_ds_mla`）  
> **统一在线压测口径**：AIPerf `inferencex-agentx-mvp`, 数据集 `cc-traces-weka-062126-256k`, `--max-context-length 160000`, `duration=1800s`, `grace=600s`, `seed=42`, `--burst-phase-starts`, 主稳态窗口 `prof-rel [900, 1800)s`  
> **对比图表**：  
> - 64 卡 `4P4D` AgentX 三系统曲线：`pd_dsv4_run/dsv32_4p4d_agentx_ukv_hisparse_base3_20261126.png`  
> - 16 卡 `1P1D` 固定 `bs` 曲线：`pd_dsv4_run/dsv32_fixedbs_ukv_base3_hisparse_curve_20261124.png`

![DeepSeek-V3.2 64-GPU 4P4D AgentX UKV vs HiSparse vs Base3](/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/dsv32_4p4d_agentx_ukv_hisparse_base3_20261126.png)

---

## 1. 核心结论（Executive Summary）

1. **三系统 64 卡 `4P4D` 极限吞吐与延迟全景（全部零抢占完赛）**：
   - **UKV (`NVLS v3 CTA=4, r=0.20, u=0.90, wm=0.05`)**：稳态 4D 吞吐从 `P192` 的 `2,299.8 tok/s` 一路攀升至 **`P384` 的 `2,914.4 tok/s`**（30 s 峰值 **`3,165.0 tok/s`**，客户端稳态 **`2,716.1 tok/s`**，AIPerf 全程 **`2,167.3 tok/s`**）：
     - 相比 **Base3 (`PP2×TP4`)** 极限（`2,356.0 tok/s @ P192`，`P256` 因显存顶墙反降至 `2,305.8 tok/s`）：极限吞吐领先 **`+23.7%`**（客户端 `+23.1%`，AIPerf 全程 `+23.2%`），同 `P256` 下 TTFT p50 快 **`3.2×`**（`14.85 s` vs `47.38 s`）；
     - 相比 **HiSparse (`A8dp8`)** 极限（`2,462.8 tok/s @ P384`）：极限吞吐领先 **`+18.3%`**（客户端 `+17.4%`，AIPerf 全程 `+11.9%`），稳态 ITL 快 **`-20.36 ms (-23.0%)`**（`68.18` vs `88.54 ms`），且在 `P320/P384` 高并发下 TTFT p50 反超 HiSparse（`21.69 / 37.40 s` vs `23.34 / 45.23 s`）。
   - **Base3 (`PP2×TP4`, 无卸载基线)**：`P192` 下 `D_kv` 已高达 `91.7%`（`D_run = 86.9`，单 D `21.7` 正好吻合离线 `bs=22` 显存天花板），虽凭借全量常驻 HBM 保持最低 ITL（`36.5–37.0 ms`），但并发升至 `P256` 后触发剧烈准入背压：`P_conc` 堆积到 `145.7`、`TTFT p50` 恶化至 `47.38 s`、吞吐反降至 `2,305.8 tok/s`。
   - **HiSparse (`A8dp8`, 256 GiB Host Pool)**：`P320` 时 `D_kv` 即顶死在 `93.9%`（`D_run = 217.2`），`P384` 吞吐停滞（`2,438 → 2,463 tok/s`）且 `D_wait` 暴增至 `100.5`、`TTFT p50` 翻倍至 `45.23 s`，ITL 恶化至 `88.5–89.1 ms`。
2. **闭环深度归因：为何当前 DeepSeek-V3.2 UKV `P320/P384` 吞吐增益为 `+17%–18%`（而非 GLM-5.1 终版的 `+37%`）？**
   - 经闭环 Little's Law 精确拆解（`P384`: `188.6/208.0 × 88.54/68.18 = 0.907 × 1.299 = 1.177`），**UKV `+30%` 的单流 ITL 速率优势已 100% 兑现**，但因为本次 DeepSeek-V3.2 UKV 沿用了较保守的旧容量配置（`r=0.20, d_util=0.90, wm=0.05`），导致 UKV 稳态并发 `D_run = 187–192` 反而比 HiSparse（`u=0.93`, 固定 4K 热窗，`D_run = 217`）低了 **`-10% ~ -14%`**，直接乘性抵消了一半速度优势；
   - 而在 GLM-5.1 `SPEC` 终版采用 `r=0.12, d_util=0.93, wm=0.02` 后，UKV `D_run` 反超 HiSparse `+16%`，形成双重正叠加打出 `+37%` 增益。
3. **代码 Bug 定位与修复（`C4A_PERMUTATION_STATS.released_blocks` 计数器）与 `r=0.12` P 端容量核算**：
   - 修复了 `vllm/v1/core/sched/scheduler.py` 中 `_apply_unified_kv_warm_releases()` 在 `_deferring_block_returns()` 上下文内误判 `block.ref_cnt == 0` 导致漏统 ~90% 已释放暖页块数的观测 Bug（改为 `block.ref_cnt - pending_free_refs.get(id(block), 0) == 0`，已通过 75 项单测并同步全集群 16 节点）；
   - 通过 AgentX 排空期数据证实：**在真实在线负载下 `C4A_PERMUTE` 暖页回收正常生效（P 端实际仅持驻 `1 - r`）**；若后续将 DeepSeek-V3.2 UKV 切至 `r=0.12, d_util=0.93, wm=0.02`，D 端满载 `95%` 时 P 端纯代管占比约 `71.2%`（加在途 Prefill 稳态 `P_kv ≈ 82%–84%`），比 GLM-5.1 已跑通的 `86.8%` 还宽裕 ~`4 pp`，完全安全且预期可将 UKV `P320/P384` 稳态吞吐进一步推高至 **`3,200–3,350+ tok/s`**（相对 HiSparse `+30%–36%`）。

---

## 2. 64 卡 `4P4D` AgentX 完整实测矩阵（`prof-rel [900, 1800)s`）

| 并发档位 | 系统配置（Store 池） | Warmup (`s`) | 服务端 4D 稳态 `[900,1800)s` (`tok/s`) *(peak)* | 服务端 4D `[0,1800)s` (`tok/s`) | 客户端稳态完成 / 重叠 (`tok/s`) | AIPerf 全程 (`tok/s` / reqs / err) | 稳态 `D_run` (`每D` / `D_wait`) | 闭环 `P_conc / D_conc` | 稳态 ITL 均 / p50 (`ms`) | 稳态 TTFT 均 / p50 (`s`) | 稳态 `D_kv` (`≥90%`占) / `P_kv` | 抢占 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P192`** | **Base3 `PP2×TP4`** (`4×450G`) | `1,131.5` | `2,356.0` (`2,514.8`) | `2,160.0` | `2,206.5 / 2,407.0` | `1,759.6` (`5,258` / `0`) | `86.9` (`21.7` / `1.0`) | `79.8 / 87.1` | **`36.95 / 36.89`** | `27.05 / 25.30` | `91.7%` (`85.0%`) / `63.8%` | `0` |
| **`P192`** | **HiSparse `A8dp8`** (`4×450G`) | `694.2` | `2,114.9` | `2,052.0` | `1,948.1 / 2,085.4` | `1,588.0` (`5,299` / `1`) | `144.8` (`36.2` / `0.9`) | `28.2 / 138.3` | `68.37 / 70.35` | **`11.04 / 6.96`** | `61.0%` / `4.7%` | `0` |
| **`P192`** | **UKV `NVLS v3 CTA=4`** (`4×450G`) | **`596.9`** | `2,299.8` (`2,556.8`) | **`2,284.3`** | **`2,280.4 / 2,405.6`** | **`1,800.8`** (`5,588` / `1`) | `101.2` (`25.3` / `4.2`) | `41.3 / 108.7` | `46.83 / 46.65` | `14.06 / 11.57` | **`47.8%`** (`0.0%`) / `31.4%` | `0` |
| **`P256`** | **Base3 `PP2×TP4`** (`4×600G`) | `1,408.1` | `2,305.8` (`2,461.6`) | `2,061.9` | `2,121.3 / 2,243.2` | `1,665.2` (`5,036` / `1`) | `83.8` (`21.0` / `0.8`) | `145.7 / 80.3` | **`36.48 / 36.23`** | `51.05 / 47.38` | `90.9%` (`80.0%`) / `80.7%` | `0` |
| **`P256`** | **HiSparse `A8dp8`** (`4×450G`) | `953.2` | `2,240.3` | `2,144.5` | `2,057.7 / 2,196.8` | `1,693.5` (`5,770` / `2`) | `179.4` (`44.9` / `1.2`) | `50.3 / 170.3` | `80.01 / 80.05` | **`17.17 / 8.95`** | `77.7%` / `8.0%` | `0` |
| **`P256`** | **UKV `NVLS v3 CTA=4`** (`4×450G`) | **`803.5`** | **`2,580.6`** (`2,887.2`) | **`2,522.0`** | **`2,401.0 / 2,500.5`** | **`1,923.2`** (`6,321` / `5`) | `137.3` (`34.3` / `7.0`) | `75.9 / 134.7` | `55.57 / 55.78` | `22.64 / 14.85` | **`65.3%`** (`1.7%`) / `45.2%` | `0` |
| **`P320`** | **HiSparse `A8dp8`** (`8×1000G = 8TB`) | `1,131.0` | `2,438.0` | — | `2,304.6` | `1,902.2` | `217.2` (`54.3` / `41.2`) | `87.6 / 209.8` | `89.08 / 89.08` | `27.03 / 23.34` | `93.9%` / `23.3%` | `0` |
| **`P320`** | **UKV `NVLS v3 CTA=4`** (`8×450G = 3.6TB`) | **`602.0`** | **`2,850.9`** (`3,077.2`) | — | **`2,649.2`** | **`2,091.3`** (`err=3`) | `187.0` (`46.8` / `7.4`) | `102.7 / 185.4` | **`67.80 / 67.91`** | **`26.85 / 21.69`** | `86.9%` (`69.8%`) / `61.5%` | `0` |
| **`P384`** | **HiSparse `A8dp8`** (`8×1000G = 8TB`) | `1,304.0` | `2,462.8` | — | `2,312.8` | `1,937.2` | `217.7` (`54.4` / `100.5`) | `165.1 / 208.0` | `88.54 / 88.73` | `49.99 / 45.23` | `94.0%` / `46.2%` | `0` |
| **`P384`** | **UKV `NVLS v3 CTA=4`** (`8×550G = 4.4TB`) | `1,293.0` | **`2,914.4`** (`3,165.0`) | — | **`2,716.1`** | **`2,167.3`** (`7,171` / `3`) | `191.7` (`47.9`) | `165.8 / 188.6` | **`68.18 / 68.21`** | **`44.12 / 37.40`** | `88.2%` / `73.4%` | `0` |

### 关键横向收益汇总（UKV `r=0.20, u=0.90`）

| 对比维度 | `P192` | `P256` | `P320` | `P384`（极限对极限） |
| :--- | :---: | :---: | :---: | :---: |
| **UKV vs Base3（服务端 4D / 客户端 / TTFT p50）** | `-2.4%` / `+3.4%` / **`-54.3%`** | **`+11.9%`** / **`+13.2%`** / **`-68.7%`** | *(Base3 已于 P192 顶墙)* | **`+23.7%`** / **`+23.1%`** *(vs Base3 P192 极限)* |
| **UKV vs HiSparse（服务端 4D / 客户端 / ITL）** | **`+8.7%`** / **`+17.1%`** / **`-31.5%`** | **`+15.2%`** / **`+16.7%`** / **`-30.5%`** | **`+16.9%`** / **`+14.9%`** / **`-23.9%`** | **`+18.3%`** / **`+17.4%`** / **`-23.0%`** |

---

## 3. 16 卡 `1P1D` 离线 `72K` 固定 `bs` 曲线汇总（单 D 8 卡）

> 详细图表与分析见 `pd_dsv4_run/REPORT_dsv32_fixedbs_ukv_base3_hisparse_curve_20261124.md`。每格：`吞吐 (tok/s) / ITL (ms) / D_kv%`。

| `bs` | `Base3` (`PP2×TP4, u=0.90`) | `HiSparse` (`TP8, u=0.93, 256G`) | `UKV NVLS v3` (`CTA=4, r=0.20`) | UKV vs HiSparse |
| :---: | :---: | :---: | :---: | :---: |
| **8** | `391.9 / 20.41 / 34.0%` | `362.5 / 22.07 / 13.8%` | `359.3 / 22.27 / 13.9%` | `-0.9% / +0.20 ms` |
| **16** | `568.6 / 28.14 / 67.7%` | `510.8 / 31.32 / 27.5%` | **`550.2 / 29.08 / 27.6%`** | **`+7.7% / -2.24 ms`** |
| **20 / 22** | `633.3 / 31.58` (`bs=20`)<br>**`652.1 / 33.74 / 94.1%`** (`bs=22` 上限) | `558.6 / 35.80 / 34.4%` (`bs=20`) | **`628.8 / 31.81 / 34.5%`** (`bs=20`) | **`+12.6% / -3.99 ms`** |
| **32** | *(显存顶墙)* | `665.1 / 48.11 / 54.9%` | **`779.0 / 41.08 / 54.8%`** | **`+17.1% / -7.03 ms`** |
| **48** | — | `748.3 / 64.15 / 82.2%` | **`896.1 / 53.57 / 81.8%`** | **`+19.8% / -10.58 ms`** |
| **55 / 56** | — | `791.4 / 69.50 / 94.5%` (`bs=55` 上限) | **`947.5 / 59.10 / 95.3%`** (`bs=56`) | **`+19.7% / -10.40 ms`** |

---

## 4. 关键机制分析

### 4.1 闭环吞吐拆解：为何 UKV ITL 快 `30%` 但当前 `r=0.20` 吞吐增益为 `+17%–18%`？

按闭环 Little's Law 对 `P320 / P384` 拆解：
- `P384`：\(\frac{X_{\text{UKV}}}{X_{\text{HS}}} = \frac{D_{\text{conc,UKV}}}{D_{\text{conc,HS}}} \times \frac{\text{ITL}_{\text{HS}}}{\text{ITL}_{\text{UKV}}} = \frac{188.6}{208.0} \times \frac{88.54}{68.18} = 0.907 \times 1.299 = \mathbf{1.177}\;(+17.7\%)\)。
- 根因有二：
  1. **容量配置偏保守导致 `D_run` 反低 `-10% ~ -14%`**：本次 DeepSeek-V3.2 UKV 沿用 `r=0.20, d_util=0.90, wm=0.05`，而 HiSparse 使用 `d_util=0.93` + 固定 4K 热窗，单 D 塞进 `54.4` 条（4D `217.7`）；UKV 被限制在 `47.9/D`（4D `191.7`）。
  2. **在线步长长尾拉高均值 ITL**：UKV `P320/P384` 的中位步长 `ICL p50 = 53.0 / 54.0 ms` 已完全贴合离线 `bs=48` 曲线（`53.57 ms`），但在线 `ICL p90/p95/p99 = 101.8 / 130.5 / 235.9 ms` 把均值 ITL 拉高至 `68.2 ms`（比中位数高 `+14 ms` 尾损），而 HiSparse 仅有 `ICL p50=86.1 / p95=110.4 ms`。

### 4.2 P 端吞吐与会话亲和性验证
- 实测表明 **UKV 的 P 节点吞吐高于 HiSparse**：在 `P192/P256` 稳态下 UKV 4P 总输入吞吐分别为 `199.4K / 223.4K tok/s`，高于 HiSparse 的 `179.9K / 198.7K tok/s`（`+10.8% / +12.4%`）；在相同 `~199K tok/s` 负载点（UKV `P192` vs HiSparse `P256`），UKV 平均 TTFT（`14.06 s`）反而低于 HiSparse（`17.17 s`）。
- UKV 在低并发下 `TTFT p50` 略高于 HiSparse 的工程次因在于路由差异：HiSparse 的 `mc_proxy.py` 开启了 `--prefill-routing session` 强会话亲和（`84.3%` 同 P 粘滞，本地 GPU 前缀命中率 `74–85%`，外部回载仅 `1.2–3.3 TB`）；UKV 的 `ukv_pair_proxy_rs.py` 启用 `--token-aware-least-loaded` 时跳过粘滞分支（同 P 率仅 `10.2%`，本地命中 `0%`，外部回载达 `~17 TB`）。

---

## 5. `C4A_PERMUTATION_STATS.released_blocks` 计数器 Bug 修复与 `r=0.12` P 端显存容量核算

### 5.1 问题现象与根因定位（GLM-5.1 与 DeepSeek-V3.2 共存）

在核查 `r=0.20 → 0.12` 对 P 端显存的影响时，发现两项反直觉现象：
1. **日志计数器异常**：真实在线 AgentX 的 `prefill_dp0_pp0.log` 中，`C4A_PERMUTATION_STATS` 显示 `released_blocks` 仅占 `freeable_blocks` 的 `4.5%–9.7%`（GLM-5.1 `r=0.20`: `16,737 / 277,178`；GLM-5.1 `r=0.12`: `18,891 / 195,034`；DSV-3.2 `r=0.20`: `15,796 / 350,846`）。
2. **离线定批 `P_kv` 不随 `r` 变化**：离线 `72K` 固定 `bs=32` 压测中，GLM-5.1 在 `r=0.20` 与 `r=0.12` 下 `P_kv` 均为精确的 `51.8%`（`1.62%/req = 100%` 主 MLA 块）。

经逐行追踪代码与排空期（Drain Phase）遥测，确认两者根因如下：
- **计数器 Bug（仅影响统计，不泄漏显存）**：在 `vllm/v1/core/sched/scheduler.py` 第 3119–3120、3132–3133 行，`_apply_unified_kv_warm_releases()` 运行在 `with self._deferring_block_returns():` 延迟释放作用域内。当 `UNIFIED_KV_POST_DISPATCH` 包含 `frees` 时，`BlockPool.free_blocks()` 将待释放块加入 `free_sink` 并递增 `pending_free_refs[id(block)]`，**暂不递减 `block.ref_cnt`**（留待下步 `_run_due_post_dispatch_work()` 调用 `release_captured_frees()` 归还空闲池）。而原代码第 5030 行直接判断 `if block.ref_cnt == 0`，导致约 `90%` 进入延迟队列的已释放暖页块被漏统，仅少数落在 `schedule()` 入口（非延迟作用域）的释放被计入。
- **离线 Fixed-BS vs. 在线 AgentX 的物理行为区分**：
  - 离线 `bench_fixed_bs_*` 预热后的 `72K` 样本留在 P 端本地 GPU APC 中（`Prefix cache hit rate = 45%–74%, External = 0%`），`C4A_PERMUTE` 为保护本地 APC 跳过只读共享前缀，因此离线定批里 P 端确实持驻 `100%` 主 MLA 块；
  - 真实在线 AgentX 几乎全部走外部 MooncakeStore 回载到新分配的私有块（`private_pages` 覆盖 `96%–98%` 的 Prompt），排空期无新 Prefill 时的实测 `P_kv / D_kv` 比值证实**暖页回收真实生效**：
    - GLM-5.1 `r=0.20`：离线 `0.613` → AgentX 排空期 **`0.430–0.462`**（对应释放 `20%`）；
    - DSV-3.2 `r=0.20`：离线 `0.593` → AgentX 排空期 **`0.336–0.443`**（对应释放 `20%`）；
    - GLM-5.1 `r=0.12`：离线 `0.844` → AgentX 排空期 **`0.584–0.669`**（对应释放 `12%`）。

### 5.2 代码修复与验证

已修改 `vllm/v1/core/sched/scheduler.py`（同步更新主仓库 `/dockerdata/vllm-unified-memory-pool`、worktree `/dockerdata/wt-ukv-glm51-dp4` 及全部 16 个集群节点的 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4`）：

```python
if self._c4a_permute_enabled:
    managers = self.kv_cache_manager.coordinator.single_type_managers
    pending = self.kv_cache_manager.block_pool.pending_free_refs
    C4A_PERMUTATION_STATS.released_blocks += len(
        {
            block.block_id
            for group_id, blocks in released_pages.items()
            if managers[group_id].bundle_allocator is not None
            for block in blocks
            if not block.is_null
            and block.ref_cnt - pending.get(id(block), 0) == 0
        }
    )
```

- **验证结果**：`py_compile` 通过；`tests/v1/unified_kv/test_c4a_permutation.py` 与 `test_c4a_permutation_manager.py` **75/75 全部通过**；`BlockPool.capture_frees()` 专项验证确认在延迟释放作用域内，`ref_cnt - pending_free_refs == 0` 对全层释放块返回 `True`、对仍含导出 pin 的块返回 `False`。

### 5.3 DeepSeek-V3.2 切换 `r=0.12, d_util=0.93, wm=0.02` 的 P 端显存安全评估

计入真实的 \((1 - r)\) 暖页回收与 `d_util=0.93 / wm=0.02` 扩容（D 端容量 `1.436×`）：
- 单条活跃请求在 P 端实际持驻量由 `80%` 升至 `88%`（`+10%`）；
- 当 D 端打满 `95%` 时，P 端纯解码代管占比 = \(56.4\% \times 0.80 \times 1.436 \times (0.88/0.80) = \mathbf{71.2\%}\)，叠加在线 `~11%–13%` 在途 Prefill 后稳态 `P_kv ≈ 82%–84%`；
- 对比已在 GLM-5.1 `P320/P384` 上稳定零抢占跑通的 `r=0.12`（理论代管 `75.2%`，实测 `P_kv = 86.8% / 87.6%`），**DeepSeek-V3.2 的 P 端显存完全足够且还宽裕约 `4 pp`**。配套将代理 `--decode-token-soft-cap` 放宽至 `~4.8M–5.2M`、`--dp-kv-token-soft-cap` 设为 `~1.45M`，即可在 `P320/P384` 将 DeepSeek-V3.2 UKV 吞吐进一步推高至 **`3,200–3,350+ tok/s`**（相对 HiSparse `+30%–36%`）。

---

## 6. 原始实验产物路径索引

- **Base3 `PP2×TP4`**（Cluster 1）：
  - `P192`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/dsv32_base3_pp2_3130_u90_wm05_p192_20261125`
  - `P256`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/dsv32_base3_pp2_3130_u90_wm05_p256_20261125`
- **HiSparse `A8dp8`**（Cluster 1 head `28.12.27.89`）：
  - `P192 / P256`：`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs12n/dsv32_hisparse_4p4d_A8dp8_nomtp_p192_p256_20261124`
  - `P320 / P384`（8 TB）：`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs12n/dsv32_hisparse_4p4d_A8dp8_nomtp_store8tb_p320_p384_20261125`
- **UKV `NVLS v3 CTA=4`**（`r=0.20, u=0.90`）：
  - `P192 / P256`（Cluster 2）：`/dockerdata/ukv3m/agentx_repro/runs4p4d/dsv32_ukv_nvls_v3_cta4_3130_p{192,256}_20261124`
  - `P320 / P384`（Cluster 1, 3.6/4.4 TB）：`/dockerdata/ukv3m/agentx_repro/runs4p4d/dsv32_ukv_nvls_v3_cta4_3130_p{320_8x450g,384_8x550g}_20261125`
- **16 卡固定 `bs` 三版本曲线**：`/dockerdata/ukv3m/agentx_repro/runs4p4d/dsv32_fixedbs_curve_20261124`
