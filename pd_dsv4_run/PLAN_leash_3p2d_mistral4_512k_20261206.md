# PLAN：40 卡 `3P2D` Mistral-Large-4（`512K`）LEASH 流量整形真机验证与论文出图（2026-12-06）

> **定位与续跑说明**：本计划用于在新会话中无缝接续 LEASH 非对称集群真机验证工作，彻底解决前序 GLM-5.1 `3P2D` 实验中暴露的 **独立 P 反压停摆（10× 减速）** 与 **模型冷热足迹分化不足** 两大问题，改在 **`Mistral-Large-4-1T-A52B-NVFP4`（`ISL ~512K`）`3P2D`** 上完成干净、高说服力的论文实验验证图。

---

## 1. 前序结论与为何切换至 `Mistral-Large-4 (512K) · 3P2D`

### 1.1 已证实的物理与模拟边界
1. **拓扑锁定 `3P2D`（绝不换 `4P2D`）**：
   - `pd_dsv4_run/leash_sim/results/boot_4p2d_smcut_v2_dv2.txt` 已验证：`4P2D`（独立 P 占 50%）下 2 个独立 P 几乎能独自喂饱 2 个 D，LEASH 在 `x = 70%–90%` 的相对吞吐收益仅 `-0.3% ~ +2.1%`（在波动噪声内）；
   - `pd_dsv4_run/leash_sim/results/boot_3p2d_smcut_v2_dv2.txt` 已验证：**`3P2D`**（2 借出 P + 1 独立 P → 2 D，独立 P 占 33.3%）是当前 6 台机器理论收益最高的拓扑，在 `x = 75% / 80% / 85%` 模拟器预测收益分别为 **`+6.0% / +9.8% / +11.1%`**，95% 峰值同吞吐可保证借出比例提升 **`+4.3 pp`（`74.7% → 79.0%`）**。
2. **为何 `Mistral-Large-4 (512K)` 远优于 `GLM-5.1 (149K)`**：
   - 核查实测语料 `/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-750k-win-isl512k/traces.jsonl` 与单 P-rank KV 容量 **`C = 1,467,633` tokens**（`REPORT_mistral4_nvfp4_dspark3_3sys_p4_to_p32_isl512k_20261201.md`）：
     - **冷启动（`prefix = 0`，低 \(\rho\)）**：`p50 = 133K`（**`9.1% C`**），`p90 = 278K`（**`18.9% C`**）；
     - **热续轮（`prefix > 0`，高 \(\rho\)）**：`p50 = 520K`（**`35.4% C`**），`p90 = 699K`（**`47.6% C`**），`max = 750K`（**`51.1% C`**）；
     - **\(\rho\) 分布**：`ρ > 200` 占 **`71.4%`** 请求数、仅占 **`25.0%`** 计算量；`ρ > 300` 占 **`48.4%`** 请求数、仅占 **`13.0%`** 计算量。
   - **核心物理优势**：单条高 \(\rho\) 续轮占满单秩 HBM 的 **`35%–51%`**（约为冷启动的 **4 倍**），因此在 `x = 55%–75%` 借出配额下，`Least-Wait` 基线把高 \(\rho\) 巨无霸塞进借出 P 会剧烈撞爆 `local_cap`，而 `LEASH` 把高 \(\rho\) 剥离到独立 P 后，借出方仅凭 `23%–43% C` 的本地预算即可高忙碌率地承接低 \(\rho\) 算力重活。
3. **前序 GLM-5.1 `3P2D` 已沉淀并验证的核心资产**：
   - 硬账本实现（含 `_pending_local_cold` 原子联合预留，9 组真机运行全部 **`0` 账本越界、`0` 请求错误**）：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_leash/vllm/v1/unified_kv/leash_ledger.py`；
   - 0-token OOB RDMA 导入实现：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_leash/vllm/v1/unified_kv/import_handoff.py` 及 `base_worker.py`（已加 `_pop_done_lock`）；
   - 会话自适应 `chars/tok` 校准 \(\rho\) 路由代理：`/dockerdata/ukv3m/agentx_repro/scripts3m/ukv_pair_proxy_leash.py`；
   - 已定位的前序 GLM-5.1 关键坑（本计划中必须一次性根治，严禁复发）：
     1. **独立 P (`h1`) 反压停摆 Bug（最关键）**：代理在派发给 `h1` 之前未预占目标借出 P 的 `lend_cap`，导致 `h1` 算完后等待借出 P 拉取耗时高达 **`11.7–34.8 s`**，已完成未拉走的块把 `h1` 显存憋至 **`93.6%`**、掉到 **`Running: 0, 0 tok/s`**（拖慢 10×）；
     2. **严禁使用 `--reuse-servers`**：两轮累计运行超过 60 分钟会触发 NIXL `_evict_stale_engines` 1 小时 TTL 驱逐导致 `L_committed` 永久滞留；必须**每轮全新启动 2.5 分钟实例 + `--keep-mooncake`**；
     3. **严禁使用 `killall`**：容器内无 `killall`，清理统一用 `ps + awk + xargs -r kill -9`（只杀 `serve / VLLM:: / mps / mooncake`，绝不误杀 `28.12.128.166` 上的其他压测驱动进程）；
     4. **严禁将贴刀刃的 `25ms∧15s` Goodput 作为跨 `x` 对比主指标**：高吞吐会推高 `D_run` 使 ITL 微越 25 ms 造成“低借出区吞吐跌反而 Goodput 涨”的隐式限流假象；论文对比图统一展示 **稳态吞吐 + `TTFT p90` + 解码供给 `D_run` + 准入改投次数 + 流量分布与零违约审计**，且图例禁用 `lwg` 黑话（统一写 `Least-Wait (Ledger)` vs `LEASH`）。

---

## 2. 集群清单与当前环境状态（6 节点 × 8 卡 = 48 × H20-3e）

所有 6 台机器均已通过 `36022` SSH 引导并完成 `trust_merge.sh` 互信，当前所有 vLLM / MPS / Mooncake 进程已清空：

| 逻辑角色 | 主机 IP | 活跃 GPU | `Mistral-Large-4-NVFP4` (`569 GB`) 状态 | 备注 |
| :--- | :--- | :---: | :---: | :--- |
| **Unified Lender Pair `g1`** | `28.12.25.175` (PP0) + `28.12.25.81` (PP1) | 16 卡（4×DP P + 1×TP4 D） | **已有** (`/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4`) | 可直接作为同步源 |
| **Unified Lender Pair `g2`** | `28.12.128.166` (PP0) + `28.12.131.87` (PP1) | 16 卡（4×DP P + 1×TP4 D） | **已有** | `128.166` 为本机驱动机，清理严禁误杀无关 `aiperf`/代理 |
| **Standalone Free P `h1`** | `28.12.128.85` (PP0) + `28.12.27.86` (PP1) | 8 卡（GPUs 0–3, 4×DP Free P） | **缺失**（需从 `25.81` 与 `131.87` 并行 8 路同步，约 3–4 分钟） | 其余 8 卡闲置不用（坚持 `3P2D`） |

- 权重路径：`/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4`
- 语料路径：`/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-750k-win-isl512k`
- 参照生产基线脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_mistral4_2p2d_ukv_tp4_dspark3_opt_v3_point.sh`、`run_4p4d_mistral4_dp4.py`
- 基准生产树：`/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k`（与 `kc1_glm_p16_dp4` 核心文件仅差 `0–82` 行！）

---

## 3. 工程工作包（WP1 – WP4）

### WP1（P0，最核心）：彻底根治独立 P (`h1`) 反压停摆与 `avg_p_import` 延迟
- **修改文件**：
  1. `/dockerdata/ukv3m/agentx_repro/scripts3m/ukv_pair_proxy_leash.py`
  2. `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_leash/vllm/distributed/kv_transfer/kv_connector/v1/nixl/{base_worker.py, pull_worker.py}`
- **具体改动**：
  1. **代理侧 `lend_cap` 预占 + `h1` 在途租约上限（消除 `h1` 憋死在 93.6%）**：
     - 在 `_handle()` 派发请求到独立 P (`h1`) **之前**，引入异步信号量/等待门控：
       - **门控 A（`h1` 自身容量保护）**：限制每个 `h1` DP 秩的 `helper_lease_inflight[h] <= max_lease`（Mistral-4 `512K` 下单秩 `C=1.47M`，建议 `max_lease = 2`，确保 `h1` 永远保留至少 1 个空槽位不会憋满 `93%`）；
       - **门控 B（借出方 `lend_cap` 前置检查/预占）**：当所有借出方都已满 `lend_cap` 时，将发往 `h1` 的请求在代理侧排队（占内存 `0` 字节）而非让 `h1` 提前算完再钉死 512K 块干等 35 秒；只有存在至少一个借出方满足 `shadow_lent + cold <= lend_cap`（或正在快速排空）时才放行给 `h1`，放行同时预先扣减目标借出方的 `leash_shadow_lent`（若导入改选其他借出方则原子转移预占）。
  2. **修复 `pull_worker.py` 后台 OOB 轮询竞态并加速 `ukv_import`（把 `avg_p_import` 从 `17–35 s` 压到 `< 3 s`）**：
     - 此前因 `base_worker.py:2478`（`_recving_metadata` 断言）在 `UNIFIED_KV_OOB_BG_POLL=1` 下存在线程竞态，临时关成 `UNIFIED_KV_OOB_BG_POLL=0` 导致导入延迟升高；
     - 在 `pull_worker.py` 与 `base_worker.py` 中用同一把 `self._pop_done_lock` 保护 `_pop_done_transfers()` + `_recving_metadata` 的原子删除（并将 `base_worker.py:2478` 改为安全跳过已被 OOB 线程收割的 `is_import` 请求），重新开启 **`UNIFIED_KV_OOB_BG_POLL=1`**，实现 `< 2–3 s` 的真带外零计算 RDMA 拉取。
  3. **核查 `VLLM_MOONCAKE_STORE_IGNORE_EAGLE` 与 DSpark `accept_len` 对齐**：
     - 在 Gate 阶段实测 `0-token import` 下的 DSpark `accept_len`，确保 `direct` 与 `import` 的生成质量与接受率（目标 `~2.4–2.6`）无异常退化。

### WP2（P0）：构建隔离树 `kc1_mistral4_p16_dp4_786k_leash`
- 从 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k` 复制新建隔离树 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_leash`（严禁修改原生产树）；
- 将 `kc1_glm_p16_dp4_leash` 相对于 `kc1_glm_p16_dp4` 的全部 LEASH + 0-token OOB RDMA 导入补丁（`import_handoff.py`、`leash_ledger.py`、`config.py`、`ctrl_channel.py`、`scheduler.py`、`core.py`、`multiproc_executor.py`、`multi_connector.py`、`mooncake/store/*`、`nixl/*`）移植合入，并合入 WP1 的线程安全修复；
- 同步 `kc1_mistral4_p16_dp4_786k_leash` 与 `kc1_mistral4_p16_dp4_786k_ext` 至全部 6 台主机并做 MD5 一致性校验。

### WP3（P0）：编写 Mistral-4 `3P2D` 压测编排脚本 `run_3p2d_mistral4_leash.py`
- 路径：`/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_3p2d_mistral4_leash.py`
- 复用 `run_3p2d_glm51_leash.py` 的安全清理（无 `killall`、保护 `128.166` 驱动）、MooncakeStore 自动检测与 `--keep-mooncake`、LEASH 指标采集与 pre-warm 框架；
- 严格对齐 `run_mistral4_2p2d_ukv_tp4_dspark3_opt_v3_point.sh` 的 Mistral-4 Opt v3 生产参数：
  - `MODEL_PATH = '/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4'`，`SERVED_MODEL = 'mistral-large-4'`，`MISTRAL_FLAGS = '--tokenizer-mode mistral --config-format mistral --load-format mistral --language-model-only'`；
  - `unset VLLM_HUMMING_INPUT_QUANT_CONFIG`；
  - `max-model-len 786432`，`pp-partition 35,37`，`ratio 0.12`，`p_util 0.88`，`d_util 0.90`，`d_watermark 0.05`，`mtp-k 3`（DSpark），`c4a_permute 0`，`staging-max-decode-rows 96`，`UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe`，`UNIFIED_KV_EARLY_DPM_SHARED_IDX=1`，`UNIFIED_KV_EARLY_DPM_NATIVE_IDX=1`，`UNIFIED_KV_DPM_ACTIVE_PAGES_BUCKET=16384`；
  - **独立 P (`h1`)**：`UNIFIED_KV_CONSERVE_POOL=0`，`save_on_finalize: False`（保持写 MooncakeStore），`UNIFIED_KV_OOB_BG_POLL=1`；
  - **严格禁开 `--reuse-servers`**（每轮压测全新启动 2.5 分钟实例，彻底杜绝 60 分钟 NIXL TTL 驱逐）。

### WP4（P1）：全新自洽的论文验证出图脚本
- 路径：`/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/plot_paper_leash_3p2d_mistral4.py`
- 统一采用 SOSP/OSDI 学术图例（`Least-Wait (Ledger)` vs `LEASH`，禁止出现 `lwg` / `ftg` 内部缩写）；
- 四联图结构（100% 因果自洽，无 `25 ms` ITL 刀刃倒挂）：
  - **(a) `3P2D` 模拟器前沿**（`50%–90%`，16 种子 95% CI，标出 `+6.0% / +9.8% / +11.1%` 与 `+4.3 pp`）；
  - **(b) 40 卡 Mistral-4 (`512K`) 真机稳态吞吐与 `TTFT p90`**（覆盖 `x = 50%, 60%, 70%, 75%`）；
  - **(c) 解码有效供给 `D_run`（左轴）与准入守卫改投次数（右轴）**（彻底消除刀刃伪收益，与图 b 结论 100% 一致）；
  - **(d) 流量整形路由占比与硬契约零违约审计**（`0` 账本越界、`0` 请求错误、`0` 抢占）。

---

## 4. 分阶段执行与硬门禁（Stage 0 – Stage 3，所有 GPU 任务必须托管在 `tmux`）

| 阶段 | 预计耗时 | 执行内容 | 强制通过门禁（不达标不进下一阶段） |
| :--- | :---: | :--- | :--- |
| **Stage 0：环境与代码分发** | `~10 min` | 1) 在 `tmux` 中并行 8 路同步 `Mistral-Large-4-NVFP4`（`25.81 → 128.85`、`131.87 → 27.86`）；<br>2) 完成 WP1 + WP2 并同步 `kc1_mistral4_p16_dp4_786k_leash` 到 6 台主机校验 MD5 | 6 台主机模型分片数与代码树 MD5 100% 一致，`py_compile` 全过 |
| **Stage 1：Gate 正确性与反压验证** | `~15 min` | 跑 `x = 0.65` 短窗 Gate（`--gate-only` + 180 s `P16` 压测），检查 8 路直连 + 8 路 0-token OOB RDMA 导入逐字对齐与 `h1` 反压指标 | 1) 16/16 路由 `ok=True` 且 20K 冷请求输出逐字一致；<br>2) **`avg_p_import < 3.0 s`**（彻底消除此前 17–35 s 阻塞）；<br>3) `h1` KV 利用率健康无 `Running=0 ∧ KV>85%` 停摆；<br>4) **`violations == 0`, `errs == 0`** |
| **Stage 2：正式 4 档 A/B 扫点** | `~2.5 h` | 在 `tmux` 会话 `leash_m4_3p2d` 中运行 `Mistral-4 3P2D P24`（`duration=600s, grace=240s`，每轮全新实例 + `--keep-mooncake`）：<br>• `x = 0.50`（宽松边界对照：`Least-Wait` vs `LEASH θ=250`）<br>• `x = 0.60`（拐点区：`Least-Wait` vs `LEASH θ=250`）<br>• `x = 0.70`（紧约束核心区：`Least-Wait` vs `LEASH θ=250`）<br>• `x = 0.75`（极紧区：`Least-Wait` vs `LEASH θ=250`）<br>*(若 `P24` 负载偏轻则自动切 `P32`)* | 1) 8/8 组实验均 **`0` 错、`0` 账本越界、`0` 抢占**；<br>2) `x = 60% / 70% / 75%` 稳态吞吐、`D_run` 与 `TTFT p90` 均展现清晰单调正收益（显著超过 3% 波动阈值）；<br>3) `x = 50%` 呈现边界重合/无明显退化 |
| **Stage 3：出图、复查与清理** | `~5 min` | 运行 WP4 生成 `fig_paper_leash_3p2d_mistral4_validation.{png,pdf}`，用视觉工具核查无标签遮挡与指标矛盾；清理 6 节点 vLLM / MPS / Mooncake | 图表四面板逻辑 100% 自洽，6 节点 GPU 归零空闲 |

---

## 5. 新会话一键启动指令参考

在新会话中直接发一句：
> `按 pd_dsv4_run/PLAN_leash_3p2d_mistral4_512k_20261206.md 自主执行 Stage 0 ~ Stage 3，严格过门禁并产出最终论文验证图。`

新会话首动作为：
1. `bash ~/.cursor/skills/taiji-gpu-access/scripts/probe.sh 28.12.25.175 28.12.25.81 28.12.128.166 28.12.131.87 28.12.128.85 28.12.27.86` 确认 6 台机器均在线且空闲；
2. 立即并行启动 `Mistral-Large-4-NVFP4` 权重向 `128.85` / `27.86` 的 `tmux` 同步，同时实施 WP1–WP3 代码改造。
