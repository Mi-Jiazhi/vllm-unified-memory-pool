# `Mistral-Large-4-1T-A52B-NVFP4` Unified KV 移植与优化正式报告（M1 闭环 + M2 NVLS v4 全步图定批曲线）

> **日期**：2026-11-26  
> **模型权重**：`mistralai/Mistral-Large-4-1T-A52B-NVFP4`（72 层，63 自有 MLA + 9 跨层共享 KV `[39,43,...,71] -> 35`，44 独立索引器 + 28 共享索引器，`--language-model-only`，No-MTP；Hopper `sm_90a` 上由 `humming 0.1.18` 执行 `W4A16 indexed GEMM`，`fp8_ds_mla` KV，PP 切分 `35,37`）  
> **工作树与运行时树**：`/dockerdata/wt-ukv-mistral4`（分支 `ukv-mistral4-nvfp4`，基线 `4e286b5221`）→ 运行时树 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4` + `_ext`  
> **硬件与测试节点**：16×H20-3e（`28.12.26.57` + `28.12.131.79`，另含同步备用节点 `28.12.129.205`；单卡 141 GiB HBM，单机 8×H20 NVLink + 8×400G RoCEv2）  
> **前序交接文档**：`pd_dsv4_run/HANDOFF_mistral4_nvfp4_ukv_backport_M0_20261125.md`（M0 门禁通过；本文承接并完成全部 M1 闭环与 M2 NVLS v4 定批曲线）

---

## 1. 一页核心结论

在完成跨层 KV 共享 + 跨层索引器共享的 5 项根因修复并重编对齐全集群 `unified_kv_peer_fetch` SM90 CUDA 扩展后，`Mistral-Large-4-1T-A52B-NVFP4` 在 **16 卡 1P1D（`P = 4×DP1×PP2 (EP4)`，`D = 1×PP2×TP4 (35,37)`）** 上全面打通 **M1 功能闭环** 与 **M2 Route 2 NVLS v4 Leader-Only（4 CTA）+ 双端全步 CUDA Graph（PP0 35L + PP1 37L，单波 `bs = 1..32` 全覆盖）**：

1. **正确性与稳定性门禁全部通过**：
   - `4-DP` 短算术握手 QA：**4/4 PASS**；
   - `4-DP` 10K 大海捞针精度回归：**4/4 PASS**；
   - 全流程 `bs = 4..64`（12 档 72K 冷 Prompt 稳态解码）：**零 `ERROR`、零 full-step fallback `WARNING`、零抢占、零 `client_errors`**。
2. **HBM 保护区（`bs = 20..28`）开销收敛至 `-1.3% ~ -2.9%`**：
   - 仅在 Decode 侧常驻 `20%` KV（`--ratio 0.20`），M2 NVLS v4 在 `bs = 20 / 24 / 28` 的吞吐/ITL 为 `545.8 / 36.64 ms`、`601.6 / 39.89 ms`、`643.1 / 43.54 ms`，与全显存无卸载同构基线 `Base3 PP2×TP4`（`552.8 / 36.18 ms`、`619.6 / 38.73 ms`、`656.4 / 42.66 ms`）差距已压至 **`0.46 ~ 1.16 ms`**（`-1.3% ~ -2.9%`，落入 3% 波动阈值内）。
3. **高并发全面反超 Base3 与 HiSparse，峰值达 `938.9 tok/s`（且尚未撞顶）**：
   - `Base3 PP2×TP4` 在 `bs = 28` 触及 HBM 容量上限（`656.4 tok/s`, `d_kv = 92.7%`），`bs = 32` 撞墙排队（`run=28, wait=4`）；
   - **M2 UKV NVLS v4** 自 `bs = 24` 起即反超同集群单机 8 卡 `HiSparse TP8`（`+3.6%`），在 `bs = 64` 达到 **`938.9 tok/s` / `68.16 ms` ITL**（`d_kv = 86.7%`, `p_kv = 50.0%`，尚未撞顶）：
     - 相比同构 **Base3 `PP2×TP4`** 峰值（`656.4 tok/s`）：**`+43.0%`** 吞吐、并发容量 **`2.3×+`**；
     - 相比 **HiSparse `PP1×TP8`** 峰值（`737.7 tok/s` / `86.75 ms`）：**`+27.3%`** 吞吐、**`-21.4%`** ITL；
     - 相比 **M1 UKV 单播基线**（`804.6 tok/s` / `79.55 ms`）：**`+16.7%`** 吞吐、**`-14.3%`** ITL。

---

## 2. M1 / M2 全部根因定位与修复汇总

Mistral Large 4 引入了两项 DeepSeek V3.2 / GLM-5.1 所不具备的稀疏几何特征：**9 层跨层 KV 共享**（`L39, 43, ..., 71` 共享锚点 `L35` 的物理 KV，全落于 PP1）与 **28 层跨层索引器共享**（44 个索引器覆盖 63 个自有 KV 缓存）。围绕这两项特征与全步图/NVLS v4 路径，本轮依次定位并根治了 5 类关键问题：

### 2.1 修复 ①：跨层索引器共享的暖页扇出与 KV 源重定向（M1）

- **问题现象**：生产端在 P/D 交接时要求每个自有 KV 层均具备暖页候选；Mistral 的 28 个无索引器跟随层直接复用前驱层 `topk`，导致交接期报 `KeyError: missing warm candidates for ['...layers.17.self_attn.attn', ...]`。
- **根因与修法**：
  - 新增 `vllm/models/mistral/common/index_sharing.py`，维护“索引器前缀 → 目标主缓存层元组”注册表；
  - 在 `vllm/models/mistral/mistral_large4/nvidia/model.py` 中新增 `_register_index_groups()`，按层序建立一对多扇出（如 Leader 36 覆盖 `36/37/38`）与 KV 源重定向（如自带索引器的共享层 `39` 重定向归并至锚点 `35`）；
  - 修改 `vllm/model_executor/layers/sparse_attn_indexer.py`，遍历注册表中的所有目标主层记录暖页（未注册模型保持原 1:1 逻辑）。

### 2.2 修复 ②：M1 16 卡联调“三方互等伪死锁”与共享层跨流读写竞争（M1）

- **真实根因（推翻原先“步末写回/退役环路”假说）**：
  1. `r12`/`r13` 的 `decode_pp1.log` 显示 PP1 协商层数始终为 **`layers=28`**（而非 37），并在首步解码走到 Layer 39 时抛出 `RuntimeError: unknown negotiated layer`，随后在 `_abandon()` / 下一步 `_drain_unified_kv_admission()` 抛出 `RuntimeError: native admission registration failed before retirement`。
  2. 原补丁试图在 `PeerFetchSession.mark_ready()` 中通过 `_with_kv_sharing_aliases()` 往协商表注入多对一别名，存在双重结构缺陷：① `mark_ready()` 由 NIXL 协商回调触发，不在 `vllm_config` 上下文中，`get_current_vllm_config_or_none()` 返回 `None` 导致函数静默空操作；② C++ `WritebackLedger::activate()`（`csrc/unified_kv_lru/unified_kv_lru.cu:3573`）通过 `ordinals.insert(index).second` 强制“层名 ↔ 远端层号”双射，多对一别名本身就会被账本拒绝。
  3. 异常演变为伪死锁的机制：`multiproc_executor.py:1093` 捕获 PP1 异常并写入 `response_mqs[4..7]` 后未终止 worker，PP1 继续消费后续 RPC 阻塞于 `irecv_tensor_dict`；PP0 首步正常完成后在 `sample_tokens` 阻塞等待 PP1 广播采样结果；主控 `EngineCore` 按 `0..7` 顺序读响应队列先卡在 `response_mqs[0]`，永远读不到 PP1 的报错；而 Prefill 实际处于正常空闲轮询状态。
  4. **次生隐患（跨流读写竞争）**：锚点 `L35` 注意力结束后 `arm()` 会立即在后台流上异步覆写 `L35` 的 `persistent_cache` 与 `table_gpu`，若同一步下游 `L39..L71` 不等待 `L35` 写回完成就直接读共享缓存与页表，会形成跨流数据竞争。
- **根治修法**：
  - `vllm/v1/unified_kv/peer_fetch.py`：移除 `_with_kv_sharing_aliases()`，恢复协商表与 C++ `WritebackLedger` 的 28 层双射不变量；
  - `vllm/v1/unified_kv/staging_provider.py`：暴露 `remote_layer_name` 与 `is_kv_sharing` 属性（fetch 路径沿用 `self._remote_layer_name` 查锚点层号）；
  - `vllm/v1/unified_kv/sparse_mla_split.py`：① 对 `is_kv_sharing` 层设置 `can_admit = False`，禁止其提交任何写回/准入与整页拉取，但保留 `plan_pipeline` 以正常退役前序层占用的 staging 分区；② `drain_pending_remaps(wait=True, layer_name=kv_owner_layer)` 改为按锚点层名排空，保证 `L39..L71` 读取前 `L35` 的后台写回已落盘并同步；
  - `vllm/v1/unified_kv/full_step_graph.py`：`prepare_replay()` 同样按 `remote_layer_name` 排空 pending remaps。

### 2.3 修复 ③：恢复 CUDA Graph 后 PP0 触发 `illegal memory access`（M1）

- **问题现象**：关闭 `--d-enforce-eager` 后（`r11`、`r16`），PP0 在首步解码抛出 `ncclUnhandledCudaError: Failed to CUDA calloc async 1216 bytes` 与 `CUDA error: an illegal memory access was encountered`。
- **根因与修法**：
  - `vllm/config/vllm.py:1180-1205` 在 `_unified_kv_split_decode()` 下自动启用 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 的架构白名单只列了 `DeepseekV32ForCausalLM` 与 `GlmMoeDsaForCausalLM`，缺少 Mistral 架构；导致 Decode 走了普通 `CUDAGraphWrapper(FULL)` 而把 UKV split decode 的 host/dynamic 逻辑静默录进了静态 FULL 图。
  - 在白名单中补入 `MistralLarge4ForCausalLM` 与 `PixtralForConditionalGeneration`，使 Decode 自动进入 `BreakableCUDAGraphWrapper`（`r17` 立即全闭环通过，72K `bs=4` ITL 从 eager `178.61 ms` 降至 `25.28 ms`）。

### 2.4 修复 ④：PP1 单体全步图因 `duplicate layer_index=0` 回退分段图（M1 → M2 桥梁）

- **问题现象**：`r17` 中 PP0 成功捕获 35 层 monolithic full-step UKV CUDA graph，而 PP1 报 `RuntimeError: duplicate detect_publish_map node for layer_index=0` 并回退分段图。
- **根因与修法**：
  - `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` 中 `UkvDpmBatchUpdater` 用 `std::unordered_map<int64_t, Entry> by_layer` 按 `e.args.layer_index` 建唯一索引；但 PP1 的锚点 `L35` 与 9 个共享层 `L39..L71` 共用 `layer_index = 0`，触碰重复键断言。
  - 改为 `std::unordered_map<int64_t, std::vector<Entry>> by_layer` 按 `layer_index` 分桶，每个桶内按捕获时严格单调递增的 `e.args.fetch_seq` 升序排序（并校验无重复 `fetch_seq`），再按 `expected_layer_indices` 顺序通过每桶独立游标还原精确前向执行序列；同步更新 `ukv_find_all_dpm_nodes` 按 `(layer_index, fetch_seq)` 排序。
  - 使用 CUDA 13.0 重编 SM90（`-DUKV_ENABLE_TMA`）扩展并同步全集群 4 机；`r18` 验证 PP0（35L）与 PP1（37L）全部捕获全步图，72K `bs=4` 吞吐由 `158.3` 升至 **`185.4 tok/s`（`+17.1%`）**，ITL 由 `25.28` 降至 **`21.57 ms`（`-14.7%`）**。

### 2.5 修复 ⑤：高并发 `bs >= 40` 退化回分段图台阶与 NVLS v4 启用（M2）

- **问题现象**：M1 曲线（`M1_ukv_pp2_curve`）在 `bs = 4..32`（单波 `1..16`）全程命中单体全步图，但 `bs >= 40` 起不再捕获全步图，`bs = 32 → 40` ITL 出现 `+12.53 ms` 跃升台阶。
- **根因与修法**：
  - 实测 `ext.can_detect_publish_map(n, 12672, True, 1024)` 对 `n = 1..64` 全部为 `True`；真正原因是脚本 `--p0p1` 的 `cg_sizes` 仅在 `1..16` 为连续整数，从 `17` 起存在空洞（`18, 20, 24, 28, 32`）。在 PP2 两波交替下，`bs >= 40` 产生的非对齐单波触发 padding，导致 `num_actual_tokens != ukv.num_decode_tokens`，被 `full_step_graph.py:469` 拒绝。
  - 在 `/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/bench_fixed_bs_mistral4_ukv_1p1d.py` 中将 `--p0p1` 的 `cg_sizes` 致密化为 `list(range(1, 37)) + [40, 48, 64]`，并开启 `--nvls --persistent-ctas 4` + P/D 两端 `UNIFIED_KV_NVLS_LEADER_ONLY=1`。
  - M2 实测确认 PP0（35L）与 PP1（37L）在单波 `bs = 1..32`（覆盖总 `bs = 4..64`）全线命中 monolithic full-step CUDA graph，高并发台阶完全消失，`bs = 40 / 56 / 64` 较 M1 分别提速 **`+17.6%` / `+17.4%` / `+16.7%`**。

---

## 3. 演进验证链（72K 冷 Prompt，`bs = 4` 里程碑收敛）

| 轮次 / Tag | 关键变更 | PP0 / PP1 全步图 | 4-DP QA & 10K Needle | `bs=4` 吞吐 (`tok/s`) | `bs=4` ITL mean / p50 / p99 (`ms`) |
| :--- | :--- | :---: | :---: | ---: | ---: |
| `M1_ukv_r15_sharing_fix_eager` | 根治 PP1 伪死锁 + 锚点排空，Decode Eager | Eager / Eager | 4/4 & 4/4 PASS | `22.4` | `178.61 / 181.95 / 198.40` |
| `M1_ukv_r17_breakable_cg` | 补齐 `vllm.py` Breakable CG 白名单 | ✅ 35L / ❌ 分段 | 4/4 & 4/4 PASS | `158.3` | `25.28 / 25.28 / 26.94` |
| `M1_ukv_r18_pp1_fullstep_cg` | 修复 `UkvDpmBatchUpdater` 重编 `.so` | ✅ 35L / ✅ 37L | 4/4 & 4/4 PASS | `185.4` | `21.57 / 21.51 / 23.31` |
| **`M2_ukv_nvls_v4_cta4_curve`** | **开启 NVLS v4 Leader-Only + 4 CTA + 致密 `cg_sizes`** | **✅ 35L / ✅ 37L** | **4/4 & 4/4 PASS** | **`192.6`** | **`20.76 / 20.77 / 21.64`** |
| 参考：`M1_base3_pp2_curve` | 同构 `PP2×TP4 (35,37)` 无卸载基线（`UNIFIED_KV=0`） | — | — | `206.3` | `19.39 / 19.41 / 19.98` |

---

## 4. 72K 冷 Prompt 完整定批曲线四方对比（16 卡，`ignore_eos=True`）

### 4.1 实验口径与容量基线

| 方案臂 | Tag | 并行与 KV 拓扑 | D 端可用 KV 容量（引擎实测） | P 端可用 KV 容量 | 关键特性 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Base3 `PP2×TP4`** | `M1_base3_pp2_curve` | `1×PP2×TP4 P` + `1×PP2×TP4 D (35,37)`, `u=0.90` | `2,194,432` tokens（PP0 53.67 / PP1 47.43 GiB） | `2,235,776` tokens | `UNIFIED_KV=0`，全量 KV 常驻 D 端 HBM |
| **M1 UKV `PP2×TP4`** | `M1_ukv_pp2_curve` | `4×DP1×PP2 P (EP4)` + `1×PP2×TP4 D (35,37)`, `u_p=0.94, u_d=0.90` | `2,012,902` tokens（PP0 53.80 / PP1 47.28 GiB） | 每 DP 约 `1,841K` tokens | `ratio=0.20`, `--p0p1`, 单播 1-CTA, `bs=4..32` 全步图 |
| **M2 UKV NVLS v4** | `M2_ukv_nvls_v4_cta4_curve` | 同 M1，启用 NVLS VMM 多播 staging | `2,004,505` tokens（PP0 53.58 / PP1 46.98 GiB） | 每 DP 约 `1,841K` tokens | `ratio=0.20`, `--p0p1`, **NVLS v4 Leader-Only + 4 CTA**, `bs=4..64` 全步图 |
| **HiSparse `TP8`** *(参考)* | 2026-11-25 单机 8 卡报告 | `DEP8 P` + `PP1×TP8 D`, `u_D=0.93` + `256 GiB` 共享 Host 池 | `54.75 GiB` GPU 池 + `255.9 GiB` Host 池 | — | PCIe H2D 冷页回填（来自 `REPORT_mistral4_nvfp4_72k_base3_vs_hisparse_20261125.md`） |

> 注：全部测点均使用 72,000-token 唯一冷 Prompt、`ignore_eos=True`、`temperature=0.6`、`--d-watermark 0.05`，每档稳态 `5 s` + 净窗采样 `20 s`，全档位 `0` 抢占、`0` 客户端错误。

### 4.2 全档位吞吐、ITL 与显存占用汇总表

| Target `bs` | **Base3 `PP2×TP4`**<br>`tok/s` / `ITL mean` (p50) / `d_kv` | **M1 UKV `PP2×TP4`**<br>`tok/s` / `ITL mean` (p50) / `d_kv` | **M2 UKV NVLS v4 (4 CTA)**<br>`tok/s` / `ITL mean` (p50 / p99) / `d_kv` / `p_kv` | M2 vs M1 | M2 vs Base3 | 参考：HiSparse `TP8`<br>`tok/s` / `ITL mean` | **M2 vs HiSparse** |
| ---: | :---: | :---: | :---: | ---: | ---: | :---: | ---: |
| **4** | `206.3` / 19.39 ms (19.41) / `13.4%` | `183.5` / 21.79 ms (21.81) / `5.6%` | `192.6` / **20.76 ms** (20.77 / 21.64) / `5.6%` / `3.1%` | `+5.0%` | `-6.6%` | `247.5` / 16.16 ms | `-22.2%` |
| **8** | `341.1` / 23.45 ms (23.49) / `26.7%` | `292.9` / 27.31 ms (27.32) / `11.0%` | `318.3` / **25.13 ms** (25.13 / 27.55) / `11.1%` / `6.3%` | `+8.7%` | `-6.7%` | `368.4` / 21.71 ms | `-13.6%` |
| **12** | `432.5` / 27.75 ms (27.73) / `40.0%` | `388.4` / 30.90 ms (30.92) / `16.5%` | `412.4` / **29.10 ms** (29.10 / 32.77) / `16.6%` / `9.4%` | `+6.2%` | `-4.6%` | `465.9` / 25.76 ms | `-11.5%` |
| **16** | `500.3` / 31.98 ms (32.00) / `53.1%` | `441.1` / 36.27 ms (36.28) / `21.9%` | `483.5` / **33.09 ms** (33.12 / 35.35) / `22.0%` / `12.5%` | `+9.6%` | `-3.4%` | `506.9` / 31.56 ms | `-4.6%` |
| **20** | `552.8` / 36.18 ms (36.19) / `66.5%` | `480.4` / 41.63 ms (41.69) / `27.2%` | `545.8` / **36.64 ms** (36.64 / 39.08) / `27.4%` / `15.6%` | `+13.6%` | **`-1.3%`** | — | — |
| **24** | `619.6` / 38.73 ms (38.73) / `79.6%` | `527.9` / 45.47 ms (45.50) / `32.6%` | `601.6` / **39.89 ms** (39.92 / 42.52) / `32.8%` / `18.8%` | `+14.0%` | **`-2.9%`** | `580.8` / 41.32 ms | **`+3.6%`** |
| **28** | **`656.4`** / 42.66 ms (42.67) / `92.7%` | `595.5` / 47.02 ms (47.04) / `38.1%` | `643.1` / **43.54 ms** (43.59 / 46.39) / `38.2%` / `21.9%` | `+8.0%` | **`-2.0%`** | — | — |
| **32** | **CAP** (`run=28, wait=4`, `638.9`, `93.7%`) | `630.2` / 50.78 ms (50.77) / `43.4%` | `667.8` / **47.92 ms** (47.90 / 51.17) / `43.6%` / `25.0%` | `+6.0%` | *(超峰值)* | `616.2` / 51.93 ms | **`+8.4%`** |
| **40** | *(满)* | `631.8` / 63.31 ms (63.36) / `54.0%` | `742.7` / **53.86 ms** (53.86 / 58.43) / `54.4%` / `31.3%` | **`+17.6%`** | — | — | — |
| **48** | *(满)* | `712.6` / 67.36 ms (67.31) / `64.9%` | `797.8` / **60.17 ms** (58.53 / 117.36) / `65.2%` / `37.5%` | **`+12.0%`** | — | `711.4` / 67.48 ms | **`+12.1%`** |
| **56** | *(满)* | `718.0` / 78.00 ms (75.28) / `75.7%` | `842.6` / **66.46 ms** (64.57 / 68.06) / `76.0%` / `43.8%` | **`+17.4%`** | — | — | — |
| **64** | *(满)* | `804.6` / 79.55 ms (79.56) / `86.4%` | `938.9` / **68.16 ms** (68.28 / 72.16) / `86.7%` / `50.0%` *(复测 `935.7 / 68.40 ms`)* | **`+16.7%`** | *(峰值 **`+43.0%`**)* | `737.7` / 86.75 ms | **`+27.3%`** |
| **68** | *(满)* | — | `950.0` / **71.58 ms** (71.48 / 75.56) / `92.2%` / `53.2%` | — | *(峰值 **`+44.7%`**)* | — | *(超峰值 **`+28.8%`**)* |
| **70** *(峰值)* | *(满)* | — | **`969.2`** / **72.23 ms** (72.35 / 76.72) / `95.0%` / `54.7%` | — | *(峰值 **`+47.7%`**)* | — | *(超峰值 **`+31.4%`**)* |
| **72** *(撞顶)* | *(满)* | — | **CAP** (`run=71, wait=1`, `960.0` / 73.96 ms, `d_kv=97.8%`, `p_kv=56.5%`) | — | — | — | — |

### 4.3 关键曲线观察

- **中低并发（`bs = 4..16`）**：`PP2×TP4` 因单卡权重/计算分摊相对 `TP8` 少一半并行度，在低批宽上单步基线高于 `TP8`（Base3 `PP2×TP4` vs Base3 `TP8`：`bs=4` 为 `19.39` vs `15.56 ms`），这是并行布局本身的固有差异；在同构 `PP2×TP4` 对比中，M2 NVLS v4 相比 Base3 的额外 ITL 开销始终控制在 **`+1.1 ~ +1.7 ms`**（`bs = 4..16`）与 **`+0.46 ~ +1.16 ms`**（`bs = 20..28`）。
- **高并发探顶（`bs = 24..72`）**：`HiSparse TP8` 进入 PCIe 深度溢出区后，单步回填开销随 `bs` 线性恶化并在 `bs = 48 → 64` 触及吞吐平台（`711.4 → 737.7 tok/s`，仅 `+3.7%`）；而 **M2 UKV NVLS v4** 在将 `--p0p1` `cg_sizes` 补齐至 `1..40 + [48, 64]` 后，PP0（35L）与 PP1（37L）全线覆盖单波 `bs = 1..36` 单体全步图（零回退、零抢占），并在 **`bs = 70` 达到真实无排队峰值 `969.2 tok/s` / `72.23 ms` ITL**（`d_kv = 94.97%` 紧贴 `0.05` watermark，`p_kv = 54.7%`）：相比 Base3 `PP2×TP4` 峰值（`656.4 tok/s`, `bs=28`）实现 **`+47.7%`** 吞吐与 **`2.50×`** 并发容量，相比 HiSparse `TP8` 峰值（`737.7 tok/s`, `86.75 ms`）实现 **`+31.4%`** 吞吐与 **`-16.7%`** ITL；`bs = 72` 精确撞顶（`run = 71, wait = 1`, `d_kv = 97.77%`）。

### 4.4 `bs = 32 / 64` `torch.profiler` Trace 深度拆解（72 层 NVLS v4 暴露取数开销 + 隐藏瓶颈）

在同口径下分别采集 `bs = 32`（`M2_ukv_nvls_v4_cta4_cap_prof32_64`，锚点 `675.8 tok/s / 47.35 ms`，61 稳态微批）与 `bs = 64`（`M2_ukv_nvls_v4_cta4_cap_prof64`，锚点 `935.7 tok/s / 68.40 ms`，41 稳态微批）全 8 卡 `torch.profiler` Trace，并按 Mistral Large 4 的 72 层拓扑（PP0 35L = 25 自有索引器 + 10 共享索引器；PP1 37L = 1 锚点 `L35` + 9 索引器组长 + 18 共享索引器 + 9 跨层 KV 共享 `L39,43,...,71 -> L35`）与 P 端窗口差分 `[ukv-nvls-stats]` 联合剖析（脚本：`scripts3m_mistral4/analyze_mistral4_nvls_trace.py`）：

#### （1）P 端 NVLS v4 硬件组播窗口差分统计（`mc_hit = 100.00%`, `mismatch = 0`, `partial = 0`）

| `bs` | PP0 组播页数/次 | PP0 `snap / copy / tot` (`µs`) | PP1 组播页数/次 | PP1 `snap / copy / tot` (`µs`) |
| ---: | ---: | :---: | ---: | :---: |
| **32** | `1,330.1` | `6.43 / 30.01 / 36.42` | `1,235.1` | `6.28 / 31.23 / 37.45` |
| **64** | `2,666.3` | `7.98 / 47.07 / 55.10` | `2,593.7` | `7.70 / 50.29 / 57.92` |
| **68** | `2,843.5` | `8.21 / 48.53 / 56.64` | `2,741.5` | `7.88 / 52.26 / 60.05` |
| **70** | `2,930.6` | `8.28 / 49.95 / 58.09` | `2,821.4` | `7.78 / 53.39 / 61.17` |

#### （2）D 端关键路径暴露 UKV NVLS v4 开销（`ms / token`，2 微批）

| 指标（`ms / token`） | `bs=32` PP0_TP0 *(瓶颈级)* | `bs=32` PP1_TP0 *(空转 2.98ms)* | `bs=64` PP0_TP0 *(瓶颈级)* | `bs=64` PP1_TP0 *(空转 6.45ms)* | 物理归因 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 单 token 步周期 / 计算忙占比 | `47.56 ms` / `98.9%` | `47.54 ms` / `92.7%` | `70.17 ms` / `99.3%` | `70.18 ms` / `90.2%` | PP0 为流水线瓶颈，PP1 `SendRecv` 等待 `2.98 / 6.45 ms` |
| **暴露 `DPM`**（超 `ConcatMLAQ` 净值） | `0.867` | `0.993` | `0.871` | `1.021` | 并行 `concat_and_cache + ConcatMLAQ` 遮盖 ~`11–12 µs/L` |
| **暴露取数等待**（`FlashMLA` 超计算底线） | `1.288` | `1.436` | `1.012` | `1.187` | `bs=64` 时 MLA 底线升至 `110 µs`、遮盖率反升 |
| **暴露 `ukv_tokbuf_fill`**（超并发 AR+QK） | `0.091` | `0.100` | `0.095` | `0.099` | 原始 `1.77–1.94 ms`，约 **`95%`** 被 MoE AR + 下层 Q/K 遮盖 |
| **暴露 `ukv_p2p_bcast_send`**（TP0 侧流） | `0.000` | `0.000` | `0.000` | `0.000` | 侧流 `7.9–8.5 µs/L` 完全隐藏于 `DPM` 内 |
| **UKV NVLS v4 暴露总开销（占比）** | **`2.246 ms` (`4.72%`)** | `2.529 ms` *(被 PP0 遮盖)* | **`1.978 ms` (`2.82%`)** | `2.307 ms` *(被 PP0 遮盖)* | `bs` 翻倍后暴露取数绝对值不增反降（`-0.27 ms`） |

#### （3）Mistral 72 层五类结构桶拆解（TP0 Leader，单层均值 `µs`）

| 结构桶（层数 `N`） | `bs=32` `DPM (exp)` | `bs=32` `MLA (exc)` | `bs=32` `TBF (exp)` | `bs=64` `DPM (exp)` | `bs=64` `MLA (exc)` | `bs=64` `TBF (exp)` | 关键机理 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| PP0 自有索引器 + 自有 KV（`25L`） | `24.7 (12.5)` | `85.8 (+22.6)` | `25.7 (0.7)` | `25.1 (12.5)` | `128.8 (+18.7)` | `26.5 (0.8)` | 含 `L04/13/19` 等高冷页 miss 热点层 |
| PP0 共享索引器 + 自有 KV（`10L`） | `23.0 (12.0)` | `70.9 (+7.7)` | `23.9 (2.7)` | `24.0 (12.2)` | `113.8 (+3.8)` | `25.1 (2.9)` | 免除索引器与 `p2p_bcast`；同组跟随层 MLA 与组长一致（`±1 µs`） |
| PP1 锚点 `L35`（`1L`） | `25.0 (12.5)` | `71.9 (+6.5)` | `29.3 (0.8)` | `26.1 (13.9)` | `113.7 (+1.6)` | `28.9 (0.8)` | 10 层共享物理池与 1024-slot `token_buffer` 的锚点 |
| PP1 索引器组长 + 自有 KV（`9L`） | `24.4 (12.8)` | `86.2 (+20.8)` | `28.8 (0.6)` | `25.4 (14.0)` | `128.2 (+16.1)` | `29.7 (0.5)` | 深层组（`L56/60/64`）与对应跟随层同高 miss |
| PP1 共享索引器 + 自有 KV（`18L`） | `24.1 (13.1)` | `85.8 (+20.4)` | `29.1 (2.1)` | `25.4 (13.5)` | `128.5 (+16.4)` | `29.8 (2.1)` | 跳过下层索引器 Q/K GEMM 使 `TBF` 尾端多露 `~2 µs` |
| **PP1 跨层 KV 共享 `L39..71`（`9L`）** | `24.5 (14.8)` | `82.8 (+17.4)` | `14.9 (0.6)` | `25.1 (14.2)` | `129.0 (+16.9)` | `15.2 (0.6)` | ① 跳过 `concat_and_cache` 使 `DPM_exp` 增 `~1.5 µs`；② 与 `L35` 共享单 `token_buffer` + `can_admit=False` 导致深度梯度：`L39/43` 几乎零额外等待（`+0 µs`），而 `L59/63/67/71` 爬升至 **`+16.3 / +27.6 / +44.2 / +53.1 µs`**（`bs=64`） |

#### （4）Trace 定位的 PP0 非 UKV 瓶颈与实装验证（`SM76` 预留：`bs = 70` 突破 **`1,012.9 tok/s`**！）

- **根因证据**：`vllm/v1/worker/pp_token_ring.py:105` 在 PP0 上常驻异步 `ncclDevKernel_Broadcast_RING_LL`（`pp_sampled_tokens`, `grid=[1,1,1]`, `103 KB SMEM`），每微批持续占满 **1 个 SM**（`22.4 ms` @ `bs=32`、`31.9 ms` @ `bs=64`）。虽然 `Humming_MoE` 已预留 1 SM（`VLLM_HUMMING_MOE_RESERVED_SMS=1`, `grid=[231,1,1]=3×77`），但 `vllm/v1/attention/backends/mla/indexer.py` 与 DeepGEMM 仍按满 78 SM 下发（`131 KB SMEM`, `1 block/SM`），导致 PP0 全部 25 个 `sm90_fp8_paged_mqa_logits` 的第 78 个 CTA 溢出至第 2 波（`bs=32` 损 `+1.60 ms/tok`、`bs=64` 损 `+3.39 ms/tok`）。
- **工程实现要点**（4 文件 `+62/-1` 行，已全集群同步）：
  - DeepGEMM `fp8_gemm_nt`（`config.hpp:44`）强制 `num_sms % 2 == 0` 且 `attention.hpp:346` 校验 `schedule_meta.size(0) == get_num_sms() + 1`；同时运行时树 `diag_smcut/sitecustomize.py` 会在 `init_device` 之后对 consumer 将 DeepGEMM 重置为 `78`。
  - 新增 `VLLM_DEEP_GEMM_RESERVED_SMS`（默认 `-1` 自动模式：仅在 `VLLM_V1_PP_DECODE_CADENCE=1` 的非末级 PP 阶段自动预留 1 SM，按偶数向下取整 `(78 - 1) & ~1 = 76`；绝不抬高已压低的 Prefill `smcut=74`；PP1 保持满 `78` SM），在 `vllm/utils/deep_gemm.py` 新增 `apply_deep_gemm_sm_reservation()` 并在 `vllm/v1/attention/backends/mla/indexer.py` 与 `vllm/model_executor/warmup/kernel_warmup.py` 中调用，确保位于 `diag_smcut` 之后、`deep_gemm_warmup` 与 `scheduler_metadata_buffer` 分配之前。
- **PP 切分合法性与最优性结论（为何保持 `35,37`）**：
  - `33,39` 与 `34,38` **结构非法**：`L32` 是 `[L32, L33, L34]` 的索引器组长，`L33/L34` 无自有索引器，`_check_pp_stage()`（`model.py:309`）禁止阶段从无索引器层起切；同时锚点 `L35` 约束切点 `<= 35`。
  - 紧邻合法切点 `32,40` **算力与容量双劣**：① `SM76` 生效后 PP0 与 PP1 仅差 `3.50 ms/tok`（`66.35` vs `62.85 ms`），把 `L32..L34`（实测 `4.82 ms/tok`）迁至 PP1 会反向过冲至 `67.67 ms/tok`（更慢 `+1.32 ms`）；② PP1 本已是显存瓶颈（`46.93` vs `53.54 GiB`），多承接 3 个 MoE + 3 个自有 KV 层会使最大并发从 `bs = 70` 骤降至 `bs ≈ 56`。因此 **`35,37` 是 Mistral-Large-4 的唯一帕累托最优合法 PP2 切分**。
- **实测效果闭环（`M2_ukv_nvls_v4_cta4_sm76_pp3537`，4-DP QA & 10K Needle 4/4 PASS，0 抢占 / 0 错误）**：
  - **`bs = 64` Trace 核验**：PP0 `sm90_fp8_paged_mqa_logits` 从 `153.44 µs` 直降至 **`86.14 µs`**（`mqa_sm_contention = 0.000 ms/tok`，与 `mb=0` `86.37 µs` 完全持平），连带 PP0 `DeepGEMM_Dense` 降 `-0.79 ms`、`Humming_MoE` 降 `-0.46 ms`，PP0 计算总忙由 `69.66` 降至 **`66.35 ms/tok`（`-3.31 ms`）**，PP1 `SendRecv` 空转由 `6.45` 砍半至 **`3.58 ms/tok`**（忙占比 `90.2% → 94.0%`）；关键路径暴露 UKV 开销保持 **`1.926 ms/tok`（`2.88%`）**。
  - **端到端吞吐 / ITL 对比（均 `0` 排队、`0` 抢占）**：

| Target `bs` | 优化前（`SM78`, `35,37`） | **优化后（PP0 `SM76`, `35,37`）** | 相对优化前 | 相对 Base3 峰值 (`656.4`) | 相对 HiSparse 峰值 (`737.7 / 86.75ms`) |
| ---: | :---: | :---: | :---: | ---: | :---: |
| **32** | `675.8` / `47.35 ms` *(原 `667.8 / 47.92`)* | **`694.9` / `46.05 ms`** (`p50 45.99`) | **`+2.8%~+4.1%` / `-1.30~-1.87 ms`** | `+5.9%` | `+12.8%` *(同 `bs=32`)* |
| **64** | `935.7` / `68.40 ms` *(原 `938.9 / 68.16`)* | **`974.0` / `65.71 ms`** (`p50 65.63`) | **`+4.1%` / `-2.69 ms`** | `+48.4%` | `+32.0%` / `-24.3%` ITL |
| **68** | `950.0` / `71.58 ms` | `992.5` / `68.51 ms` (`p50 68.46`) | `+4.5%` / `-3.07 ms` | `+51.2%` | `+34.5%` / `-21.0%` ITL |
| **70** *(峰值)* | `969.2` / `72.23 ms` | `1,012.9` / `69.11 ms` (`p50 69.17`) | `+4.5%` / `-3.12 ms` | `+54.3%` (`2.50×` 并发) | `+37.3%` / `-20.3%` ITL |

#### （5）合入 `wt-ukv-glm51-dp4` 最新全栈优化实测验证（`BSI + IPC Warm + Zero-SM PP Ring`：`bs = 70` 跃升至 **`1,084.6 tok/s`**！）

将 `/dockerdata/wt-ukv-glm51-dp4` 后续新增的 5 项通用优化完整无损合入 `/dockerdata/wt-ukv-mistral4` 并重编 SM90 CUDA 扩展（`unified_kv_peer_fetch.so` MD5 `3c30c4fccb68274a7b04fc50b812af93`、`unified_kv_detect.so` MD5 `1e66c6eba0f5cfb7a0a45caf063cad66`、`libpp_token_ring_native.so` MD5 `b96ac407eb016948066b6e3f2efab7f7`），同步联动 `apply_deep_gemm_sm_reservation()` 在 `VLLM_PP_TOKEN_RING_MODE != nccl` 时恢复 PP0 满 `78` SM，在独立 16×H20-3e 节点（`28.12.128.230` + `28.12.25.24`）跑通全套精度与性能闭环（`M2_ukv_nvls_v4_bsi_ipcw_deferred`）：

- **门禁与系统指标**：4-DP 算术 QA **4/4 PASS**、4-DP 10K Needle **4/4 PASS**；全档位 `0` 抢占 / `0` 错误；`ukv-fsg-stats` 稳态命中率 **`100.0%`**（`hits=315, misses=0, entries=38`）；`ukv-nvls-stats` 硬件组播 **`mc_hit = 100.00%`**（`mismatch = 0, partial = 0`）；`ukv-ipc-warm-stats` 成功接管全部同机暖页直拷（每请求 `424.5 MB` 仅 `~1.5 ms` CPU 税，70 并发接入时间从 `36–38 s` 缩短至 `26 s`）。
- **`bs = 64` Trace 物理闭环**（`trace_analysis_bs64.json`，`46` 稳态微批）：
  - **Decode TP Batch-Split Indexer (`BSI=1`)**：PP0 `sm90_fp8_paged_mqa_logits` 由 `153.44 µs`（M2 基线）/ `86.14 µs`（`SM76`）骤降至 **`25.06 µs`**（TP0–TP3 严格均衡 `24.8–25.1 µs`，较 M2 基线 **`6.12×`**、较 `SM76` **`3.44×`**），`cooperative_topk_cs4` 由 `48.5 → 22.0 µs`；PP0 `Indexer_MQA_TopK` 总计由 `10.355 → 2.981 ms/tok`（**`-71.2%`**），新增对称 NVLS `ukv_p2p_allgather_kernel` 仅 `0.934 ms/tok`（PP0）/ `0.698 ms/tok`（PP1）。
  - **Zero-SM `PPTokenRing` (`deferred`)**：PP0 `NCCL_PP_Broadcast` 由 `63.891 ms/tok` 降至 **`0.204 ms/tok`**（`0.006 ms` 中位，**`-99.7%`**），`mqa_sm_contention = 0.000 ms`，PP0 `Humming_MoE` 与 `DeepGEMM` 全线恢复满 78 SM（`Humming_MoE` `41.74 → 40.07 ms`）。
  - **PP0 / PP1 接近完美均衡**：PP0 计算忙时 `69.66 → 66.35 → 62.13 ms`（`99.0%`），PP1 计算忙时 `60.69 ms`（`96.6%`），PP1 `SendRecv` 空转等待由 `6.45 → 3.58 → 1.70 ms/tok`（阶段差收窄至 `2.3%`）。

| Target `bs` | M2 原版（`NVLS v4`） | + PP0 `SM76` 预留 | **+ `BSI` + `IPC Warm` + `Deferred Ring`（满 78 SM）** | 较 M2 原版总增益 | 较 Base3 峰值 (`656.4`) | 较 HiSparse 峰值 (`737.7 / 86.75ms`) |
| ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| **4** | `192.6` / `20.76 ms` | — | **`192.4` / `20.78 ms`** *(零倒退)* | `-0.1%` | — | — |
| **32** | `667.8` / `47.92 ms` | `694.9` / `46.05 ms` | **`723.8` / `44.21 ms`** (`p50 44.27`) | **`+8.4%` / `-3.71 ms`** | `+10.3%` | **`+17.5%` / `-7.72 ms`** *(同 `bs=32`)* |
| **64** | `938.9` / `68.16 ms` | `974.0` / `65.71 ms` | **`1,034.9` / `61.84 ms`** (`p50 61.77`) | **`+10.2%` / `-6.32 ms`** | `+57.7%` | **`+40.3%` / `-28.7%` ITL** |
| **68** | `950.0` / `71.58 ms` | `992.5` / `68.51 ms` | **`1,036.7` / `65.59 ms`** (`p50 63.69`) | **`+9.1%` / `-5.99 ms`** | `+57.9%` | `+40.5%` / `-24.4%` ITL |
| **70** *(峰值)* | `969.2` / `72.23 ms` | `1,012.9` / `69.11 ms` | **`1,084.6` / `64.54 ms`** (`p50 64.35`, `p99 69.56`) | **`+11.9%` / `-7.69 ms`** | **`+65.2%` (`2.50×` 并发)** | **`+47.0%` / `-25.6%` ITL** |

---

## 5. 全集群代码与二进制产物状态（MD5 核验）

### 5.1 全集群 `_ext` 编译产物 MD5 对齐状态

工作目录 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_ext/` 下 3 个核心 C++/CUDA 扩展已在本机及全部 3 个集群节点完成校验，**4 机逐字节一致**：

| 扩展文件（`kc1_mistral4_p16_dp4_ext/`） | MD5 | 本机 | `28.12.26.57` | `28.12.131.79` | `28.12.129.205` | 说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so` | `46215370b2c6b7d69366a4c362265651` | ✅ | ✅ | ✅ | ✅ | CUDA 13.0 / `sm_90` / `-DUKV_ENABLE_TMA` 重编，含 `UkvDpmBatchUpdater` 共享层分桶修复 |
| `unified_kv_detect.cpython-312-x86_64-linux-gnu.so` | `a80e03a3490f717d001ab0b3a00d6b23` | ✅ | ✅ | ✅ | ✅ | 与基线树一致 |
| `unified_kv_lru.cpython-312-x86_64-linux-gnu.so` | `6622014799e24d8e77871f33fd82d39e` | ✅ | ✅ | ✅ | ✅ | 与基线树一致 |

### 5.2 工作树改动全量清单（`/dockerdata/wt-ukv-mistral4`，基线 `4e286b5221`）

总计 **25 个修改文件（`+489 / -87` 行）+ 1 个新增模型目录 `vllm/models/mistral/`**，均已通过 `scripts3m_mistral4/push.sh` 同步至运行时树与全部 3 节点：

- **M1 / M2 本轮核心改动（8 个源码文件 + 1 个基准脚本）**：
  - `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`（`+45/-16`）：`UkvDpmBatchUpdater` 与 `ukv_find_all_dpm_nodes` 支持重复 `layer_index` 分桶并按 `fetch_seq` 排序
  - `vllm/config/vllm.py`（`+7/-1`）：`_unified_kv_split_decode()` 自动启用 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 架构白名单加入 `MistralLarge4ForCausalLM`、`PixtralForConditionalGeneration`
  - `vllm/v1/unified_kv/peer_fetch.py`（`+9/-9`）：移除协商表共享层别名；放宽 `UNIFIED_KV_PF_WATCHDOG=1` 使其在 C++ ledger 模式下可用
  - `vllm/v1/unified_kv/staging_provider.py`（`+18/-3`）：新增 `remote_layer_name` / `is_kv_sharing` 属性并在 peer-fetch 层号查询中使用锚点层名
  - `vllm/v1/unified_kv/sparse_mla_split.py`（`+25/-11`）：共享层禁用写回/准入与整页拉取（`can_admit = not is_kv_sharing`），并按 `kv_owner_layer` 排空锚点写回
  - `vllm/v1/unified_kv/full_step_graph.py`（`+6/-1`）：`prepare_replay()` 按 `remote_layer_name` 排空 pending remaps
  - `vllm/v1/unified_kv/staging_registry.py`、`token_buffer.py`、`worker_placement.py`、`sparse_attn_indexer.py`、`vllm/models/mistral/common/index_sharing.py`、`vllm/models/mistral/mistral_large4/nvidia/model.py`、`vllm/v1/worker/gpu/attn_utils.py`、`vllm/v1/worker/gpu_model_runner.py`：跨层 KV 共享与索引器共享暖页扇出/重定向/目录别名
  - `/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/bench_fixed_bs_mistral4_ukv_1p1d.py`：`--p0p1` 的 `cg_sizes` 致密化为 `1..36 + [40, 48, 64]`
- **M0 移植底座（其余 14 个文件 + `vllm/models/mistral/`）**：详见 `HANDOFF_mistral4_nvfp4_ukv_backport_M0_20261125.md` §3。

---

## 6. 原始产物归档与复现命令

### 6.1 原始结果路径（`/dockerdata/ukv3m/agentx_repro/runs4p4d/mistral4_nvfp4_ukv_1p1d_20261125/`）

- Base3 `PP2×TP4` 曲线：`M1_base3_pp2_curve/summary.json`（含全节点日志 `logs/`）
- M1 UKV `PP2×TP4` 曲线：`M1_ukv_pp2_curve/summary.json`（含全节点日志 `logs/`）
- M2 UKV NVLS v4 `PP2×TP4` 曲线：`M2_ukv_nvls_v4_cta4_curve/summary.json`（含全节点日志 `logs/`）
- M2 高并发探顶与 `bs = 32 / 64` Trace：
  - `bs = 32` 全 8 卡 Trace + 剖析 JSON：`M2_ukv_nvls_v4_cta4_cap_prof32_64/torch_profile/bs32/`、`trace_analysis_bs32.json`
  - `bs = 64..72` 探顶曲线 + `bs = 64` 全 8 卡 Trace + 剖析 JSON：`M2_ukv_nvls_v4_cta4_cap_prof64/summary.json`、`torch_profile/bs64/`、`trace_analysis_bs64.json`
  - PP0 DeepGEMM `SM76` 预留优化验证 + `bs = 64` Trace + 精度门禁：`M2_ukv_nvls_v4_cta4_sm76_pp3537/summary.json`、`torch_profile/bs64/`、`trace_analysis_bs64.json`
  - 全套 `wt-ukv-glm51-dp4` 迁移优化验证（`BSI + IPC Warm + Deferred PP Ring`）+ `bs = 64` Trace + 精度门禁：`M2_ukv_nvls_v4_bsi_ipcw_deferred/summary.json`、`torch_profile/bs64/`、`trace_analysis_bs64.json`
  - 72 层 NVLS v4 Trace 拆解脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/analyze_mistral4_nvls_trace.py`
- M1 排障里程碑：`M1_ukv_r15_sharing_fix_eager/`、`M1_ukv_r17_breakable_cg/`、`M1_ukv_r18_pp1_fullstep_cg/`
- 完整实验留痕：`/dockerdata/vllm-unified-memory-pool/history_command` 末尾记录

### 6.2 一键复现命令

```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python
BENCH=/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/bench_fixed_bs_mistral4_ukv_1p1d.py

# 1) Base3 PP2xTP4 (35,37) 基线曲线
$PY -u "$BENCH" \
  --mode base3_pp2 \
  --host-a 28.12.26.57 --host-b 28.12.131.79 \
  --proxy-port 18519 --tag M1_base3_pp2_curve \
  --pp-partition 35,37 --levels 4,8,12,16,20,24,28,32 \
  --prompt-len 72000 --measure-s 20 --no-profile

# 2) M2 UKV NVLS v4 Leader-Only (4 CTA) + 双端全步图完整曲线 + 精度校验
$PY -u "$BENCH" \
  --mode ukv_tier1_hg18 \
  --host-a 28.12.26.57 --host-b 28.12.131.79 \
  --proxy-port 18521 --tag M2_ukv_nvls_v4_cta4_curve \
  --pp-partition 35,37 --levels 4,8,12,16,20,24,28,32,40,48,56,64 \
  --prompt-len 72000 --measure-s 20 --ratio 0.20 \
  --p-util 0.94 --d-util 0.90 --d-watermark 0.05 \
  --p0p1 --nvls --persistent-ctas 4 \
  --extra-p-env 'UNIFIED_KV_NVLS_LEADER_ONLY=1 ' \
  --extra-d-env 'UNIFIED_KV_NVLS_LEADER_ONLY=1 ' \
  --accuracy-check --no-profile
```

---

## 7. 下一步建议

1. **代码提交整理**：将 `/dockerdata/wt-ukv-mistral4` 工作树中的 M0/M1/M2 及 PP0 DeepGEMM SM 预留改动按职责拆分提交（模型移植 / 跨层共享 UKV 支持 / `UkvDpmBatchUpdater` C++ 扩展修复 / PP0 `VLLM_DEEP_GEMM_RESERVED_SMS` 优化），保持分支干净可溯源。
2. **进入真实长上下文工作负载压测（M3）**：在 2 节点 16 卡或扩展至多节点上开展 AgentX 混合请求 / 多轮对话压测，与 Base3 和 HiSparse 做同口径 SLO（TTFT / ITL）对比。
