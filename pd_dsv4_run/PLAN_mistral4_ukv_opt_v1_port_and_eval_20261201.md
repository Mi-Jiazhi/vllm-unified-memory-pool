# 执行计划：`UKV TP4 Opt v1`（13 文件 P 端根因修复）向 `Mistral-Large-4-1T-A52B-NVFP4`（`ISL ~512K · DSpark k=3`）移植与验证

- **创建日期**：2026-12-01
- **适用场景**：新开 Session 直接按本计划执行代码移植、全集群同步、冒烟验收、4×32 卡并行压测与报告更新
- **参考源实现与基线报告**：
  - `Opt v1` 根因定位与 13 文件修复详解（`DS-V3.2` 全五点验收）：`pd_dsv4_run/REPORT_ukv_p96_step_inflation_and_l3_hol_rootcause_fix_20261201.md`
  - `GLM-5.1`（78 层 `ISL ~149K`）跨模型复现验收：`pd_dsv4_run/REPORT_2p2d_32card_glm51_p32_to_p64_isl149k_sweep_20261129.md`
  - `Mistral-Large-4` 当前基线报告（`P=4..32`，未合入 `Opt v1`）：`pd_dsv4_run/REPORT_mistral4_nvfp4_dspark3_3sys_p4_to_p32_isl512k_20261201.md`
  - `Mistral-Large-4` 跨层 KV 共享与移植交接：`pd_dsv4_run/HANDOFF_mistral4_nvfp4_ukv_backport_M0_20261125.md`

---

## 1. 背景与实证动机（为什么必须移植）

在 `DS-V3.2`（61L, `135K`）与 `GLM-5.1`（78L, `149K`）上，`Opt v1` 通过根治 **Worker 后台 GIL 风暴（A2）**、**EngineCore 逐层 `block_size=16` 元数据爆炸（A1）**、**SJF 标量阈值污染与 L3 预取归零（B1+B2）** 以及 **`StickyProtect + MinL512`**，实现了全并发档位与五大 SLA 的全面反超。

核查 `Mistral-Large-4` 当前 `P=4..32` 实测日志（`p*_r12_popt_c2k_minl_csa16_safenvls_dspark3_sjffix`）证实，**Mistral-4 不仅完全未合入上述 13 文件改动，且因上下文长达 `512K–700K`，单请求控制面规模放大 `3.5×–4.8×`**：

- **KV 组几何**：`prefill_dp0_pp0.log` 实测 Producer 即使在 `--c4a-permute 0` 下，仍拆为 `1` 组 Indexer（`block_size=64`）+ **`63` 组逐层 MLA（`block_size=16`）**。单条 `695K` 请求对应 `43,437 × 63 ≈ 274 万` 个块键（`DS-V3.2` 为 `57.2 万`、`GLM-5.1` 为 `72.6 万`），单次 `UKV_WARM_DONE` 暖页数达 `25–30 万`（`DS-V3.2` 为 `6.8 万`）。
- **低并发已出现数秒主机税**：`P=4` 零排队、`L1 = 99.5%`、`P_kv = 17.8%` 时，单条 `695K` 粘滞命中请求的 `P_leg p50` 仍高达 **`12.2 s`**；`P=8` 稳态 `TTFT p50 = 13.0 s`，慢于 `Base DP8`（`9.6 s`）与 `HiSparse DP8`（`11.5 s`）。
- **中高并发（`P=24..32`）爆发 `q/in` 膨胀与千秒尾延迟**：

| 基线并发（稳态 `[900, 1800)s`） | `P_kv` 均/`p95` | `sticky_overflow` | `q / in` 重查倍率 | `L1 / L3` 命中 | `P_leg` `p50 / p90 / max` (`s`) | 稳态 `Raw Gen`（vs `HiSparse`） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P=4` | `17.8% / 20.9%` | `0 (0.0%)` | `0.98×` | `99.5% / 0.0%` | `12.2 / 15.3 / 40.6` | `100.5` (`+71.8%`) |
| `P=8` | `30.0% / 34.6%` | `0 (0.0%)` | `0.98×` | `99.5% / 0.0%` | `11.4 / 17.5 / 46.1` | `216.3` (`+3.0%`) |
| `P=16` | `35.1% / 45.3%` | `3 (1.0%)` | `1.00×` | `96.6% / 2.9%` | `11.9 / 19.2 / 69.5` | `281.0` (**`-16.3%`**) |
| `P=24` | `43.9% / 52.6%` | `16 (4.3%)` | **`2.89×`** | `27.8% / 6.6%` | `13.6 / 33.3 / 190.2` | `313.7` (**`-9.1%`**) |
| `P=28` | `49.7% / 60.1%` | **`33 (8.3%)`** | **`2.96×`** | `17.8% / 15.6%` | `19.6 / 49.3 / 557.5` | `376.8` (`+0.3%`) |
| `P=32` | `50.8% / 60.3%` | **`37 (8.4%)`** | **`6.68×`** | `8.1% / 6.8%` | `20.0 / 53.1 / 1,264.6` | `339.4` (**`-18.9%`**) |

---

## 2. 权威代码树、避坑提醒与集群现状

> **⚠️ 关键避坑（务必核对，切勿改错树）**：
> `run_4p4d_mistral4_dp4.py` 在 `MISTRAL_MAX_MODEL_LEN=786432 > 262144` 时，默认运行的是 **`kc1_mistral4_p16_dp4_786k`**（而非 `kc1_mistral4_p16_dp4` 也非 `wt-ukv-mistral4`）。目前 `kc1_mistral4_p16_dp4_786k` 与 `kc1_mistral4_p16_dp4` 在 `kv_cache_coordinator.py`（28 行）和 `scheduler.py`（110 行）已有分叉！

### 2.1 路径清单

| 角色 | 绝对路径 | 说明 |
| :--- | :--- | :--- |
| **源参考树（已含 `Opt v1`）** | `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4` | 13 文件联合 MD5 = `42daad02385c` |
| **目标运行时树（`ISL~512K` 实际执行）** | `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k` (+ `_ext`) | **本次移植目标树**，当前 `scheduler.py` MD5 = `eb8ceeef` |
| **Mistral 开发工作树（仅供参考/回写）** | `/dockerdata/wt-ukv-mistral4`（分支 `ukv-mistral4-nvfp4`） | 同步后可酌情回写，避免再漂移 |
| **前端代理脚本** | `/dockerdata/ukv3m/agentx_repro/scripts3m/ukv_pair_proxy_rs.py` | `run_4p4d_mistral4_dp4.py` 直接 `import run_4p4d_glm51_dp4`，**已内置** `UKV_PROXY_STICKY_P_KV_CAP` 与 `UKV_PROXY_STICKY_IGNORE_P_WAIT` |
| **Mooncake Store 调度器** | `kc1_mistral4_p16_dp4_786k/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/scheduler.py` | 第 321 行**已默认** `UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512` |
| **基准启动脚本** | `/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_mistral4_2p2d_ukv_tp4_dspark3_sjffix_c1.sh` | 建议复制为 `run_mistral4_2p2d_ukv_tp4_dspark3_opt_v1_point.sh`（参数化并发/端口/4 机 IP） |
| **数据集与权重** | 数据集：`/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-750k-win-isl512k`<br>权重：`/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4` | **16/16 台机器均已有权重** |
| **结果目录** | `/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/ukv_tp4/` | 新 tag 建议：`p${PAR}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v1` |

### 2.2 4 组 32 卡集群现状（截至 2026-12-01 17:00）

| 集群 | 4 台主机（`t1` / `t2`） | `m4_model` | 当前 `786k` 树状态 | 同步动作 |
| :---: | :--- | :---: | :--- | :--- |
| **Cluster 1** | `28.12.24.7, 28.12.27.109` / `28.12.131.138, 28.12.129.234` | `4/4 Y` | `4/4 Y` (`sched=eb8ceeef`) | 推送新 13 文件 + 清 `modelinfos` |
| **Cluster 2** | `28.12.130.156, 28.12.26.167` / `28.12.25.181, 28.12.129.138` | `4/4 Y` | `4/4 Y`（**旧版** `sched=f2c4ebb2`！） | **全量同步 `786k/vllm`**（含 `SJF-Fix + Opt v1`）+ 清 `modelinfos` |
| **Cluster 3** | `28.12.131.79, 28.12.129.205` / `28.12.26.57, 28.12.25.81` | `4/4 Y` | 前 3 台 `Y` (`eb8ceeef`)，**`28.12.25.81` 缺 `786k` 与 `_ext`** | 先把完整 `786k` + `786k_ext` 拷贝到 `28.12.25.81`，再全推 4 台 |
| **Cluster 4** | `28.12.25.214, 28.12.128.230` / `28.12.128.166, 28.12.25.24` | `4/4 Y` | `128.166` 为本机 (`eb8ceeef`)，另 3 台为**旧版** (`f2c4ebb2`) | **全量同步 `786k/vllm`** + 清 `modelinfos` |

---

## 3. 13 文件逐项移植清单与冲突保护规则

对比 `kc1_glm_p16_dp4`（`G`）与 `kc1_mistral4_p16_dp4_786k`（`M`）的全部 13 个目标文件，**严禁直接整文件覆盖**（必须逐 hunk 审阅合并，保护 Mistral-4 独有逻辑）：

### 3.1 必须保留的 Mistral-4 独有逻辑（移植红线）
1. **跨层 KV 共享别名（9 个共享 MLA 层 `39,43,...,71 → anchor 35`）**：
   - `peer_fetch.py` 中的 `_with_kv_sharing_aliases` 及协商表别名逻辑；
   - `peer_fetch_negotiation.py` 中任何共享层 / Safe NVLS / CSA=16 / DSpark 相关处理。
2. **动态 Prefill 分块与 SJF 活锁修复**：
   - `scheduler.py` 中 `UNIFIED_KV_DYNAMIC_PREFILL_CHUNK=1` / `UNIFIED_KV_DYNAMIC_CHUNK_MAX=8192` 相关逻辑；
   - `scheduler.py` 与 `kv_cache_coordinator.py` 中已有的 `SJF-Fix` 逻辑（`eb8ceeef` 版本）。
3. **DSpark (`k=3`) 投机解码路径**：
   - 不要破坏 `scheduler.py` / `core.py` 中与 `num_spec_tokens=3` 兼容的分支。

### 3.2 逐文件移植矩阵（按模块分批移植）

| 组别 | 目标文件（相对 `vllm/`） | Diff 规模 | 核心移植内容 | 合并风险与注意点 |
| :---: | :--- | :---: | :--- | :--- |
| **A2 (Worker GIL)** | `distributed/kv_transfer/kv_connector/v1/nixl/peer_fetch_negotiation.py` | ~355 行 | `_handle_warm_done()` 共享 NVLS 先更新 `seen_ranks`，前 `K-1` 秩早返回 ACK，终秩 C 级 `tuple(sorted(set(pages)))` 复用 `decode_owned` | **中-高**：先 `diff -u` 确认 `M` 中 Safe NVLS / CSA=16 差异，只合入 `_handle_warm_done` 相关优化 |
| **A2 (Worker GIL)** | `distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py` | ~38 行 | `record_unified_kv_warm_release()` 调用 `from_validated` 跳过重复排序校验 | **低**：近乎无冲突 |
| **A2 (Worker GIL)** | `v1/unified_kv/ctrl_channel.py` | ~56 行 | `send_warm_release()` / `decode_warm_release()` 扁平 dict 替代 `dataclasses.asdict()` | **低**：近乎无冲突 |
| **A2 (Worker GIL)** | `v1/unified_kv/warm_metadata.py` | ~57 行 | 新增 `UnifiedKVWarmRelease.from_validated()` | **低**：近乎无冲突 |
| **A2 (Worker GIL)** | `v1/unified_kv/peer_fetch.py` | ~47 行 | `mark_layers_decode()` 改用 `pages.extend(layer_pages)` 消除生成器 `int()` 循环 | **中**：**务必保留** `M` 中的 `_with_kv_sharing_aliases` 及看门狗改动 |
| **A1 (EngineCore)** | `v1/core/block_pool.py` | ~473 行 | `_prefix_counts` 实时维护、`cache_full_blocks_bundle()` 单遍批量注册、内联 `_remove_cached_block_hashes()` 非事件驱逐、`_bundle_complete` | **中**：重点核对 `M` 对 `block_pool.py` 的既有改动（如 `786k` 容量/共享层改动） |
| **A1 (EngineCore)** | `v1/core/kv_cache_coordinator.py` | ~272 行 | `set_tracked_group_ids()`、无列表拷贝 `find_longest_cache_hit_length()`、批量 `cache_blocks()`、物理块去重 `pin_export_blocks()` | **中**：注意 `M` 跑 `--c4a-permute 0`（`external_hits=False`），确保 `external_hits=False` 路径同样命中 `find_longest_cache_hit_length()`、`cache_full_blocks_bundle()` 与 `pin_export_blocks()` 去重！ |
| **A1 (EngineCore)** | `v1/core/single_type_kv_cache_manager.py` | ~107 行 | `FullAttentionManager.find_longest_cache_hit()` / `find_longest_cache_hit_length()` 优化 | **低-中**：检查共享层/group 索引边界 |
| **A1 (EngineCore)** | `v1/core/kv_cache_manager.py` | ~34 行 | `KVCacheBlocks.get_block_ids()` 连续相同物理块组复用 | **低** |
| **A1 (EngineCore)** | `v1/unified_kv/bundle_allocator.py` | ~26 行 | `C4ABundleAllocator.acquire()` Fast Path 2 合并循环 + `block.ref_cnt += 1` | **低**（`--c4a-permute 0` 时可能不走，但顺手对齐） |
| **A1 (EngineCore)** | `v1/unified_kv/early_install.py` | ~13 行 | `as_rows()` 移除逐元素 `int()` 生成器 | **低**（Mistral 512K 涉及 ~270 万元素，收益极大！） |
| **B1+B2 (调度预取)** | `v1/core/sched/scheduler.py` | ~399 行 | 1) `_prepare_producer_sjf()` + `_compute_sjf_reserve(r_eff, ...)` 替代标量 `max_wait_eff`；<br>2) L1 全命中归入 `promoted_need` + 逐请求 `needed_blocks` 准入；<br>3) `prefetch_only` 在 `get_computed_blocks()` 前 `O(1)` 跳过冷/L1 请求 + `UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1`；<br>4) `UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2` | **高**：**必须保留** `UNIFIED_KV_DYNAMIC_PREFILL_CHUNK=1`、`DSpark k=3` 及 `SJF-Fix` 活锁兜底逻辑，仔细核对 `token_budget` 与 `eff` 交互！ |
| **可观测性** | `v1/engine/core.py` | ~60 行 | `step_with_dp_pp_sync_batch_queue()` 新增默认关闭的 `VLLM_EC_PHASE_TRACE=1` | **低** |

---

## 4. 分阶段执行步骤

### Stage 0：备份与基线差异盘点（~5 分钟）
1. 在本机（`28.12.128.166`）备份 `kc1_mistral4_p16_dp4_786k` 的上述 13 个文件到 `/tmp/backup_m4_786k_pre_optv1/`。
2. 逐个文件对 `kc1_mistral4_p16_dp4_786k` vs `kc1_glm_p16_dp4` 生成 `diff -u` 检查，确认每个文件的 Mistral 独有改动范围（特别关注 `peer_fetch_negotiation.py`、`peer_fetch.py`、`block_pool.py`、`kv_cache_coordinator.py`、`scheduler.py`）。

### Stage 1：逐文件移植 + 本地微观单测验证（~20 分钟）
1. 按 **A2 → A1 → B1+B2 → Observability** 顺序将 `Opt v1` 改动合入 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k/vllm/`。
2. 本地验证（使用 `/dockerdata/ukv3m/venv_hk0118/bin/python`，设置 `PYTHONPATH` 指向 `kc1_mistral4_p16_dp4_786k`）：
   - `py_compile` 检查全部 13 个文件零语法错误；
   - 运行已有单元测试 `tests/v1/unified_kv/`（确认无新增失败）及针对 `find_longest_cache_hit_length`、`cache_full_blocks_bundle`、`UnifiedKVWarmRelease.from_validated`、`_compute_sjf_reserve` 的快速冒烟单测；
   - **关键微观核验**：构造 `63` 层 × `32,000` 块（模拟 Mistral `512K`、`external_hits=False`）压测 `find_longest_cache_hit_length`、`cache_full_blocks_bundle`、`pin_export_blocks`、`as_rows` 与 `send_warm_release`（`25 万` 页），记录修复前后单请求 CPU 耗时对比。

### Stage 2：全集群严格同步与 MD5 校验（~5 分钟）
1. 若使用 Cluster 3，先将本机完整的 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k` 与 `kc1_mistral4_p16_dp4_786k_ext` 拷贝到 `28.12.25.81`。
2. 打包本机 `kc1_mistral4_p16_dp4_786k/vllm`（排除 `.so` / `__pycache__` / `third_party` / `vllm-rs`），并行推送到全部参与测试的 16 台节点（**一并把 Cluster 2 和 Cluster 4 上的旧版 `f2c4ebb2` 升级齐平**），并清理所有节点的 `~/.cache/vllm/modelinfos`。
3. 在全部 16 台节点上并行校验 13 文件联合 MD5（必须 16/16 与本机完全一致）及 `nvidia-smi` 空闲检查（`busy=0, vllm=0`）。

### Stage 3：快速功能冒烟（~12 分钟，可选但强烈建议）
在单组 32 卡上跑一次短窗口（`--parallel 32 --duration 300 --grace 180`）或先观察 `P=32` 正式跑前 10 分钟日志，确认：
- 引擎正常启动，`PP2 (35,37)` 与 9 个共享层无 `KeyError` / `unknown negotiated layer`；
- `DSpark k=3` 的在线 `accept_len` 保持在 `2.45–2.65`（无精度/投机退化）；
- `VLLM_HOST_STEP_TRACE=1` 确认 P 端步长无异常卡顿；
- `metrics_timeline.jsonl` / `front_proxy.log` 显示 `sticky_overflow ≈ 0` 且 `q/in ≈ 1.0×`（不再出现 `6.68×` 重查风暴）。

### Stage 4：4×32 卡并行全量验收（`1800s + 600s`，全在 `tmux` 会话中运行）

新建参数化脚本 `/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_mistral4_2p2d_ukv_tp4_dspark3_opt_v1_point.sh`，在 `run_mistral4_2p2d_ukv_tp4_dspark3_sjffix_c1.sh` 基础上增加以下 `Opt v1` 环境变量：
```bash
export UKV_PROXY_STICKY_P_KV_CAP=0.92
export UKV_PROXY_STICKY_IGNORE_P_WAIT=1
```
并在 `--extra-p-env` 中追加：
```text
UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512
UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1
UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2
VLLM_HOST_STEP_TRACE=1
VLLM_HOST_STEP_TRACE_WINDOW=100
```
> **关于 `UNIFIED_KV_LOAD_LOOKAHEAD_STEPS` 的注意点**：原脚本设为 `8`；第一波先保持 `8`（单变量验证 `Opt v1` 效果），若 `P=32` 的 `P_kv` 压力偏高或 `q/in > 1.2×`，可额外做一次 `LOOKAHEAD_STEPS=4` 消融。

**建议分两波并行（每波 4×32 卡，单波约 55–65 分钟，全程使用独立命名 `tmux` 会话 + `tee` 日志）**：

- **第一波（4 个最高信息量关键点，一轮即可下定论）**：
  - Cluster 1 (`port 8371`, `tmux: exp_m4_p8_optv1`): **`P=8`**（验证低并发 `TTFT p50` 能否从 `13.0 s` 压到 `< 10 s`、反超 `Base DP8 9.6 s`）
  - Cluster 2 (`port 8372`, `tmux: exp_m4_p16_optv1`): **`P=16`**（标准交互甜点，验证稳态 `Raw Gen` 从 `281.0` 反超 `HiSparse 335.7` / `Base 342.6`，`25ms∧15s` 刷新新高）
  - Cluster 3 (`port 8373`, `tmux: exp_m4_p28_optv1`): **`P=28`**（高负载拐点，验证 `q/in` 从 `2.96× → ~1.0×`、`P_leg max` 从 `557.5 s` 崩塌消除）
  - Cluster 4 (`port 8374`, `tmux: exp_m4_p32_optv1`): **`P=32`**（满载极限，验证 `q/in` 从 `6.68× → ~1.0×`、`P_leg max` 从 `1,264.6 s` 崩塌消除、稳态 `Raw Gen` 从 `339.4` 反超 `HiSparse 418.4`）
- **第二波（第一波验证大获全胜后补齐完整 8 点曲线）**：
  - 4 集群并行补跑 **`P=4 / P=12 / P=20 / P=24`**（与第一波合并为严格同口径 `P=4..32` 八点全扫曲线）。

### Stage 5：汇总绘图与报告更新
1. 统一用 `analyze_12n.py`（全窗 + `--skip-seconds 900`）汇总新旧 `V1-UKV TP4` 与 `V2 Base DP8 / V2 HiSparse DP8`。
2. 更新 `pd_dsv4_run/generate_mistral4_dspark3_sweep_p4_to_p32_report.py` 重绘 `fig7` / `fig8` / `fig9`（保留旧版 `SJF-Fix` 虚线对照 + 新版 `Opt v1` 实线），并更新 `pd_dsv4_run/REPORT_mistral4_nvfp4_dspark3_3sys_p4_to_p32_isl512k_20261201.md`（及 HTML）。

---

## 5. 验收门控与回滚方案

### 5.1 关键验收门控（第一波 4 点）
- **正确性与稳定性**：4/4 组 `0` 错误、`0` 抢占，`accept_len` 相对基线变化在 `±0.05` 以内。
- **低并发主机税消除（`P=8`）**：稳态 `TTFT p50` 由 `13.0 s` 明显回落（目标 `≤ 10.5 s`），`25ms∧15s` Goodput 显著高于旧版 `135.1`（稳态）/ `161.6`（全窗）。
- **甜点稳态反超（`P=16`）**：稳态 `Raw Gen` 由 `281.0` 跃升至 `≥ 340 tok/s`（反超 `HiSparse 335.7`），稳态 `25ms∧15s` 突破 `200+ tok/s`。
- **高并发重查风暴与队头阻塞根治（`P=28 / P=32`）**：
  - `q / in` 由 `2.96× / 6.68×` 降至 **`≤ 1.3×`**；
  - `sticky_overflow` 由 `8.3%–8.4%` 降至 **`≤ 2%`**；
  - `P=32` 稳态 `P_leg max` 由 `1,264.6 s` 骤降，稳态 `Raw Gen` 从 `339.4` 大幅回升（目标逼近或反超 `HiSparse 418.4 tok/s`）。

### 5.2 快速回滚方案
若任一环节出现不可预期回归：
1. 本机将 `/tmp/backup_m4_786k_pre_optv1/` 覆盖回 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k/vllm/` 并重推至各节点；
2. 环境变量全部具备开关门控，可单独关闭 `UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=0`、`UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=0`、`UKV_PROXY_STICKY_IGNORE_P_WAIT=0` 做二分定位。
