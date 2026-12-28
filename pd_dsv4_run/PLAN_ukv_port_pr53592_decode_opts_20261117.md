# PLAN：将 `PR #53592` 核心解码算子与分片采样优化迁移至 Unified KV（`hg15` $\rightarrow$ `hg16`）执行计划（2026-11-17）

关联基线规范：[`pd_dsv4_run/BASELINE_NIXL_SPEC_ab12_and_pr53592_20261115.md`](BASELINE_NIXL_SPEC_ab12_and_pr53592_20261115.md)  
前序 UKV 基线报告：[`pd_dsv4_run/SUMMARY_ukv_5p3d_and_4p4d_full_optimization_20261116.md`](SUMMARY_ukv_5p3d_and_4p4d_full_optimization_20261116.md)  
前序 `torch.profiler` 门禁参考：[`pd_dsv4_run/RESULTS_m2_gate_hg15_d_host_swap_cow_prof_20261115.md`](RESULTS_m2_gate_hg15_d_host_swap_cow_prof_20261115.md)

---

## 0. 背景、目标与红线纪律（新 Session 必读）

### 0.1 问题背景与核心洞察
在 32 卡 `2P2D P128` 跨树对齐实验（`28.12.25.175:/dockerdata/ukv3m/agentx_repro/runs12n/align_2p2d_20261115/`）中发现：在相同 `PP1×TP8`、`EP=0`、`u90`、`MTP k=2`、`Humming W4A8` 与 `NIXL` 配置下，`PR #53592` 树（`/dockerdata/.vllm_hisparse`）的单台 D 在**同运行批大小（`running 10–30`）**下的每 token 耗时比旧 `ab12` 树快 **`33%–40%`**（`15.9–19.6 ms/tok` vs `23.9–32.3 ms/tok`）。

排查源码与虚拟环境后确认，造成这一差距的 4 项来源在当前最新 UKV（`hg15`）上的状态截然不同：
1. **MTP 交接首步概率保护（接受长度 `~2.35`）**：**UKV 已在 `hg11` 独立解决**（`vllm/v1/worker/gpu_model_runner.py:7012` `_get_spec_decode_draft_probs`，实测接受长度 `2.33–2.34`），**无需重复迁移**。
2. **第三方内核代差（`humming-kernels 0.1.6` $\rightarrow$ `0.1.18` 等）**：UKV 现用 `/dockerdata/ukv3m/venv` **底层已是 `cu130`（`torch 2.11.0+cu130`）**，且 `humming-kernels 0.1.18` 为纯 Python + JIT 内核包（`Requires-Dist: torch>=2.7`，已现成存在于每台机器的 `/dockerdata/.vllm_hisparse` 中），**零 C++ `.so` ABI 冲突即可克隆升级**。
3. **大词表（`V = 129,280`）草稿与拒绝采样的全卡冗余 vs 跨 TP 分片**：UKV 当前基于 V1 Runner（`vllm/v1/spec_decode/llm_base_proposer.py` + `vllm/v1/sample/rejection_sampler.py`），在 `PP1`（`TP=4`）的 4 张卡上每步全量重复物化 FP32 `_last_draft_probs`（`torch.stack`）并对 `[3B, 129280]` 重复执行词表缩放与拒绝采样；**可在不切 V2 Runner 的前提下，将 `DraftLogits` 在线归约与 `TP=4` 按请求行分片采样独立移植到 V1**。
4. **Model Runner V2 与草稿层 `FULL` 图融合**：UKV 全套 `peer_fetch`、C4A staging、`ukv-fused-split` 与 `50 GiB/机` `ConsumerHostSwapPool` 深度绑定在 V1 `gpu_model_runner.py` 上，**严禁整套迁移至 V2 Runner**；仅当 Phase 1 Profiler 显示 V1 `EagleProposer` 的 `PIECEWISE` 宿主间隙 `> 1.0 ms/步` 时，在 V1 内部做轻量级草稿图融合。

### 0.2 核心目标
在 **DeepSeek-V4-Pro（`PP2 × TP4`，`u90`，`MTP k=2`，`CG=288` 3× 捕获桶，`hg15` 全套守恒池 + Host Swap）** 不退化任何稳定性与准确性的前提下：
1. 用 **10 分钟单对 `torch.profiler` + 阶梯批大小微探针** 精确量化 UKV D 在 `PP0` 与 `PP1` 上的单步耗时拆解；
2. 落地 **`humming-kernels 0.1.18` 升级（WP1）** 与 **V1 `TP=4` 分片采样 + 免物化 `DraftLogits` 拒绝采样（WP2）**，冻入新树 **`hg16`**；
3. 在相同单 D 高并发（`D_run = 32 / 64 / 84`）下将 UKV 单步解码耗时（ITL）压降 **`10%–18%`**，并在端到端压测中转化为更低的 ITL 与更高的 `5P3D / 4P4D` 饱和吞吐。

### 0.3 工作区保护与实验红线（强制执行）
1. **保护 `hg15` 未提交改动与冻结树**：
   - 本地 `/dockerdata/wt-ukv-hg` 当前工作区含有 `hg15`（D Host Swap + P2-Import v3）的修改与新增文件，集群 `/dockerdata/ukv3m/agentx_repro/trees/hg15`（及 `hg15_ext`）为已验收冻结树，**严禁覆盖或污染 `hg15`**。
   - 开工第一步：在 `/dockerdata/wt-ukv-hg` 先将当前 `hg15` 状态提交或创建新分支（如 `git checkout -b ukv-hg16-decode-opt`），集群侧一律同步至新目录 **`/dockerdata/ukv3m/agentx_repro/trees/hg16`**（复用软链 `hg16_ext -> hg10_ext`）与新克隆虚拟环境 **`/dockerdata/ukv3m/venv_hk0118`**。
2. **机器同构与波动判定纪律**：
   - 所有 H20-3e 测试节点软硬件完全一致，**严禁安排测量机器间差异或交换机器重跑的档位**。
   - 单次端到端运行波动参考 **±2%**，显著性判定阈值取 **3%**（`|Δ| > 3%` 下结论，以内记为“在波动内”）；确定性固定并发微探针（固定上下文、温度 0/固定种子、剔除 warmup 后取 100+ 步中位数）以 `>= 0.5 ms/step`（约 `>= 2%` 单步变化）作为单模块留用门禁。
3. **开发环境纪律**：
   - 本地单测统一使用 `/dockerdata/vllm-unified-memory-pool/.venv/bin/python -m pytest` 或目标克隆 venv；远程杀进程只用 `/tmp/killvllm.sh` 或会话 PGID，禁止在 `ssh` 命令中裸跑 `pkill -f`。

---

## 1. Phase 1：10 分钟单对 `torch.profiler` 微秒级拆解与阶梯基线探针

> **目的**：在改任何一行代码前，花 ~10 分钟在 1 对空闲 H20-3e（16 卡，1 个 `PP2×TP4` P + 1 个 `PP2×TP4` D）上摸清 `hg15` 当前在真实高并发解码步中的 `PP0` vs `PP1` 精确耗时构成，用数据锁定 WP1 / WP2 / WP3 的天花板。

### 1.1 候选机器与空闲检查
- 优先选用已就绪的 1 对节点（如 `28.12.25.175 + 28.12.25.81` 或 `28.12.128.166 + 28.12.131.87`），执行 `~/.cursor/skills/taiji-gpu-access/scripts/probe.sh` 确认 `busy=0, vllm=0`（若占用则换空闲对或告知用户）。

### 1.2 探针工况设计（复用 `hg15` + `scripts3m_u90`）
1. **启动配置**：
   - 树：`UKV_TREE_NAME=hg15`，Python：`/dockerdata/ukv3m/venv/bin/python`；
   - 环境：继承 `common_mtp_burst_oobnp_s256_fullstack_wf4k_cg288.env`（`PP2×TP4`，`UKV_P_NO_EP=1 UKV_D_NO_EP=1`，Humming W4A8 Indexed GEMM，`MTP k=2 probabilistic`，`u90`，14 档 `3×` 捕获桶 `[3..288]`）；
   - 开启 Profiler：对 D 注入 `VLLM_TORCH_PROFILER_DIR=$OUT_DIR/trace_hg15`（同时捕获 `PP0 rank0` 与 **`PP1 rank4`**——注意采样器、拒绝采样器与 MTP `compute_logits` 均位于末级 `PP1`！）。
2. **两档受控稳态并发阶梯（`32K` 上下文，`max_tokens=512`，`temperature=0.6`，`ignore_eos=True`）**：
   - **档位 S1（中载，`D_run = 24` 条 = `12 条/相位`，验证步 `36 tokens`）**：对标低/中并发工作点；
   - **档位 S2（高载，`D_run = 64` 条 = `32 条/相位`，验证步 `96 tokens`）**：精确对标 `5P3D P320` 稳态工作点（`~64.5/D`）；
   - *(可选补充点 `D_run = 84` = `42 条/相位`，测单步耗时斜率)*。
   - 待全部请求进入纯 Decode 稳态 5 秒后，调用 D 端 `POST /start_profile` $\rightarrow$ 睡眠 `1.0 s`（约捕获 20–25 个双相位解码步）$\rightarrow$ `POST /stop_profile`，同时记录 `/metrics` 中 15 秒稳态步周期、生成吞吐与 MTP 接受长度。

### 1.3 必须产出的五维归因账本与门禁判据
解析 `PP0`（`dp0_pp0_tp0`）与 `PP1`（`dp0_pp1_tp0`）的 `.pt.trace.json.gz`，输出每步平均耗时（`ms/step`）：

| 耗时分桶（单微批步，分别统计 `PP0` 与 `PP1`） | 关键算子 / 符号特征 | 对应后续工作包 | 启动迁移门禁 |
| :--- | :--- | :---: | :--- |
| **① MoE 专家计算** | `humming` indexed W4A8 GEMM + router / prepare-finalize | **WP1** | 必做（占 GPU 计算大头） |
| **② 词表 Logits + 草稿采样 + 拒绝采样（仅 `PP1`）** | `compute_logits`、`compute_probs_and_sample_next_token`、`torch.stack`、`rejection_sampler` Triton 核 | **WP2** | `PP1` 占比 `>= 0.8 ms/step` 或导致 `PP1 > PP0` |
| **③ MTP 草稿步间 Host / 分段图间隙** | `EagleProposer.propose` 内两步 `PIECEWISE` 图间 CPU 空隙与拷贝 | **WP3 (条件)** | 空隙 `>= 1.0 ms/step` 才做 |
| **④ 稀疏注意力 + 稠密 FP8 GEMM + AllReduce** | `flash_mla`、`deep_gemm`、`all_reduce` / `ncclDevKernel_Broadcast` | **WP3 (条件)** | 对比 `PR #53592` 单核差 `>= 0.5 ms` 才合入 |
| **⑤ UKV 特有开销** | `ukv_publish`、`peer_fetch`、staging 等待 | 监控不退化 | 保持与 `hg15` 持平 |

---

## 2. Phase 2（WP1）：克隆虚拟环境升级 `humming-kernels 0.1.18` 与算子对齐

### 2.1 环境克隆与零编译替换（单对 2 台机器，< 3 分钟）
已核实 `/dockerdata/ukv3m/venv` 为 `Python 3.12 + torch 2.11.0+cu130`，而 `/dockerdata/.vllm_hisparse` 中已装好 `humming-kernels 0.1.18`（纯 Python + GPU JIT 内核，要求 `torch>=2.7`，不依赖 `torch 2.14` C++ 符号）：
1. 在测试对两台机器上用硬链接快速克隆原环境（保护原 `venv` 不动，且 100% 兼容 `hg15_ext/*.so`）：
   ```bash
   cp -al /dockerdata/ukv3m/venv /dockerdata/ukv3m/venv_hk0118
   rm -rf /dockerdata/ukv3m/venv_hk0118/lib/python3.12/site-packages/humming*
   cp -a /dockerdata/.vllm_hisparse/lib/python3.12/site-packages/humming* \
         /dockerdata/ukv3m/venv_hk0118/lib/python3.12/site-packages/
   ```
2. 验证导入与 JIT 编译：
   ```bash
   /dockerdata/ukv3m/venv_hk0118/bin/python -c "import torch, humming; print(torch.__version__, humming.__version__)"
   ```
   *(注：若个别 JIT 模块需要 `cuda-bindings` 或 `triton>=3.8`，一并从 `/dockerdata/.vllm_hisparse/lib/python3.12/site-packages/` 拷入 `venv_hk0118` 并验证 `unified_kv_peer_fetch` 正常 import。)*

### 2.2 `wt-ukv-hg` 侧 Humming 适配层同步（树 `hg16`）
对比 `/dockerdata/wt-ukv-hg` 与 `/dockerdata/.vllm_hisparse/lib/python3.12/site-packages` 中的以下文件：
- `vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py`
- `vllm/model_executor/layers/quantization/humming.py`
- `vllm/model_executor/layers/quantization/utils/humming_utils.py`（PR 树拆分为 `utils/humming/` 包）
- `vllm/utils/humming.py`

**关键约束**：
- **必须保留 UKV 专属的 SM 预留旋钮 `VLLM_HUMMING_MOE_RESERVED_SMS`**（用于给同机 P 端 `atrex` 常驻拷贝核让出 4 个 SM：78 $\rightarrow$ 74 SM），确保 `0.1.18` 的 `ops.humming_moe` / Indexed GEMM 调度配置正确传入或遵循该 SM 上限，绝不能破坏 MPS 下的拷贝引擎并发！
- 同时兼容环境变量 `VLLM_HUMMING_MOE_GEMM_TYPE=1` 与 `indexed`。

### 2.3 WP1 独立微探针门禁（< 5 分钟）
1. **单算子微基准（1 卡，< 30s）**：对 DSv4-Pro TP4 MoE 形状（`hidden=7168, inter=3072/4, E=384, topk=6`，W4A8 FP4 权重 + FP8 动态输入量化，74 SM 限制），扫描 `M = 16, 32, 48, 64, 96, 128`（对应解码草稿步 `1×B` 与验证步 `3×B`），对比 `0.1.6` vs `0.1.18` 的 kernel 耗时（`µs`）与数值误差（`max_rel_err`）。
2. **单对端到端确定性校验与阶梯复测**：
   - `temp=0` 发送 2 条 `32K` 请求，确认无 NaN/乱码、无 MPS 故障；
   - 复跑 Phase 1 的 `D_run = 24` 与 `D_run = 64` 探针，记录单步耗时下降幅度（`Δ ms/step`）。

---

## 3. Phase 3（WP2）：向 V1 Runner 移植“免物化 `DraftLogits` + `TP=4` 按请求分片采样”

### 3.1 当前 V1 Runner（`hg15`）的性能痛点定位
在 `PP2 × TP4` 下，末级 `PP1` 的 4 个 TP rank 当前每一步解码存在两重冗余：
1. **草稿步全词表 FP32 概率物化与拼接**：
   - `vllm/v1/spec_decode/llm_base_proposer.py:448` 调用 `compute_probs_and_sample_next_token` 将 `[B, 129280]` logits 转为全量 FP32 `draft_probs`，并在 `:720` 执行 `torch.stack(draft_probs_list, dim=1).contiguous()`；
   - `vllm/v1/worker/gpu_model_runner.py:7012` `_get_spec_decode_draft_probs` 再按请求顺序索引重组 `[num_draft_tokens, 129280]` FP32 张量。在 `B=42` 时仅单步读写带宽就超过 `130 MB × 4 卡`。
2. **目标验证步 4 卡重复采样**：
   - 主模型 `compute_logits` 将隐藏状态 `all_gather` 到 4 张 TP 卡后，4 张卡在 `vllm/v1/sample/rejection_sampler.py` 中对完全相同的 `[3B, 129280]` logits 重复执行温度缩放、在线/分块 softmax 与拒绝采样。

### 3.2 V1 最小侵入式移植方案（开关 `UNIFIED_KV_SHARDED_SPEC_SAMPLE=1`，默认可一键回退）
不触碰 `vllm/v1/unified_kv/` 与 V1 主循环骨架，仅在 `vllm/v1/spec_decode/` 与 `vllm/v1/sample/` 内分两小步推进：

#### Step 3A — 免物化 FP32 `draft_probs`：移植 `DraftLogits` 在线 LogSumExp 拒绝采样核
- 参考 `PR #53592` 的 `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` 与 `draft_logits.py`：
  1. 在 `EagleProposer`（`llm_base_proposer.py`）中维护预分配缓冲 `_draft_logits_buf`（`[max_reqs_per_shard, k, V]`，BF16，无需每步 `torch.stack` 动态分配）；草稿采样直接对 `logits / temperature` 执行 Gumbel-Max 采样并将原始/温度缩放后 logits 写入固定槽位；
  2. 在 `vllm/v1/sample/rejection_sampler.py` 新增基于 Triton 分块在线 `(local_max, local_sumexp)` 的拒绝采样路径（直接读 `target_logits` 与 `draft_logits` 计算接受率 $\min(1, p_{\text{target}} / p_{\text{draft}})$ 与残差重采样分布，全程不落盘 `[3B, V]` FP32 概率矩阵）；
  3. **严格兼容 `hg11` 首步交接保护**：对于刚从 P 交接过来、尚无本地缓存草稿行的新请求（`draft_row_idx == -1`），Triton 核内直接走 `HAS_DRAFT_ROW=False` 分支（等价 `draft_prob = 1.0` 闭式残差），零 Python 逐请求张量拼接、零警告刷屏。

#### Step 3B — `PP1` 内部 `TP=4` 按请求行分片采样（Batch-Sharded Sampling）
- 参考 `PR #53592` 的 `vllm/v1/worker/gpu/sample/batch_shard.py`：
  1. 在 `PP1`（`get_pp_group().is_last_rank`）且 `tp_size == 4`、无跨请求状态型自定义 LogitsProcessor、无请求级 `logprobs` 输出的常规 AgentX 请求批上启用：按批次位置 `owner = req_idx % 4` 将 `B` 条请求确定性均分给 4 个 TP rank（每卡仅负责 $\lceil B/4 \rceil \approx 8\text{–}11$ 条请求）；
  2. **Target 验证步与草稿步对齐分片**：`compute_logits` 仅对本卡负责的请求行（约 `1/4` 行数）计算/汇聚词表 logits（或利用 `ParallelLMHead` 分片列通过单次 `reduce_scatter` / 按 owner 切片规避全批 `all_gather`），在本卡独立完成 `ceil(B/4)` 条请求的拒绝采样；
  3. **微字节级结果汇总**：每卡将采样出的 `[max_reqs_per_rank, k + 2]`（`sampled_token_ids` + `num_accepted`）int32/int64 小张量（仅 **`~512 Bytes`**！）执行一次 `tensor_model_parallel_all_gather` 还原回原始批次顺序，确保 4 个 TP rank 返回给 `EngineCore` / Token Ring 的结果 **100% 严格一致**。

### 3.3 WP2 单元测试与单对微探针门禁（< 10 分钟）
1. **专项单测 `tests/v1/sample/test_v1_sharded_rejection_sampler.py`（必过门禁）**：
   - 贪婪退化（`temperature=0`）：开启/关闭 `UNIFIED_KV_SHARDED_SPEC_SAMPLE=1` 输出 token ID 100% 完全相同；
   - 随机采样统计分布校验（固定随机种子大样本卡方/KL 检验）：接受率与输出分布与原 FP32 `RejectionSampler` 一致；
   - 混批边界校验：`req_old`（有缓存草稿 logits）+ `req_new`（刚交接首步 `row=-1`）+ 不同 `temperature` + `TP=4` 不能整除的批次大小（如 `B = 1, 3, 17, 42`）下，4 个 TP rank 产出的 `sampled_token_ids` 逐元素完全一致。
2. **单对阶梯与 `torch.profiler` 复测**：
   - 在 `hg16` 上开关 `UNIFIED_KV_SHARDED_SPEC_SAMPLE=0/1` 对比 `D_run = 24` 与 `D_run = 64`；
   - 核验 `PP1` Trace 中 `compute_logits + sample + rejection_sampler + draft_sample` 总耗时下降 `>= 60%`，且 MTP 平均接受长度保持 **`2.33+`** 不掉点。

---

## 4. Phase 4（条件工作包 WP3，由 Phase 1 Trace 决定是否执行）

仅当 Phase 1 的 `torch.profiler` 账本触发对应阈值时才执行，避免无效工程：

1. **分支 4A — 若 `EagleProposer` 的 `PIECEWISE` 步间空隙 `>= 1.0 ms/step`**：
   - 在 `vllm/v1/spec_decode/llm_base_proposer.py:401` 中，MTP 草稿层不含需要跨进程 `peer_fetch` 分段打断的 C4A 层（DSv4-Pro 第 61 层 MTP 的 `compress_ratio = 0`，仅使用本地滑窗注意力！）；
   - 因此可为纯解码微批（`uniform_decode`）的 `EagleProposer` 启用 `CUDAGraphMode.FULL`（将两步草稿前向与免同步 Gumbel 采样录进同一张静态图），彻底消除草稿步间的 Python 发射间隙。
2. **分支 4B — 若 `deepseek_v4/nvidia/` 单个算子比 `PR #53592` 慢 `>= 0.5 ms/step`**：
   - 对比 `/dockerdata/wt-ukv-hg/vllm/models/deepseek_v4/` 与 `/dockerdata/.vllm_hisparse/.../vllm/models/deepseek_v4/` 中不涉及 `hisparse` 的纯算子文件（如 `common/ops/fused_mtp_input_rmsnorm.py`、`nvidia/ops/fused_indexer_q_cutedsl.py`、`nvidia/ops/o_proj.py`），按单算子粒度择优 cherry-pick 并过贪婪逐位对齐测试。

---

## 5. Phase 5：端到端闭环验收与 64 卡全量对标（必跑双端矩阵）

### 5.1 门禁一：单对 16 卡（`1P1D`）AgentX `P64` 闭环压测（`600s` 快速门禁 / `1800s` 正式验证）
- 在同一对机器上对比 `hg15 + venv(0.1.6)` vs `hg16 + venv_hk0118(0.1.18 + WP2 [+ WP3])`；
- **通过标准**：`0` 引擎错误、`0` HTTP 500、`0` Xid、Host Swap 触发与恢复正常、MTP 接受长度 `>= 2.33`，稳态 ITL 显著下降 **`> 3%`**（目标 **`−10% ~ −18%`**）。

### 5.2 门禁二：指定 64 卡集群（`8b1d89cea1b06b2e01a1ce66945b35c8`）`UKV` vs `4P4D PR #53592 Baseline` 全量正面对标（`P320 / P384`）

- **指定 64 卡物理集群**（太极实例 [`8b1d89cea1b06b2e01a1ce66945b35c8`](http://taiji.woa.com/react/index.html#/project-list/jizhi/task-inst-detail/8b1d89cea1b06b2e01a1ce66945b35c8)，对应 `common12n.env` 中的 **`GROUP_S_HOSTS`**）：
  - **头节点（Launcher）**：`28.12.27.89`
  - **全部 8 台 H20-3e 节点（64 卡）**：`28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16`
  - **环境体检状态（2026-11-17 05:38 已核验）**：8 台全部 `36022` 免密互信就绪、`busy=0, vllm=0, rdma=8`，且 8 台均已备齐 `/dockerdata/ukv3m/venv`、`trees/hg15`、`/dockerdata/.vllm_hisparse`、`/dockerdata/hisparse_run`、`scripts12n` 与 `scripts3m`（开跑前再次跑 `probe.sh` 确认空闲）。
- **必须同时跑齐的双端对比矩阵（统一 `1800s + 600s grace`、`u90`、`EP=0`、`MTP k=2`、`Humming W4A8`、`retention=2048`、`1800 GB` 共享 Store、每档前清缓存）**：
  1. **对照组 — `4P4D PR #53592 + NIXL` 统一公共 Baseline（`P320 / P384`）**：
     - *(注：`28.12.27.89` 上已有同配置 `P320` 归档 `runs12n/pr53592_nixl_4p4d_p320_20261115/pr53592_nixl_4p4d_base_p320` 可供交叉核对；正式门禁二按需补齐 `P384` 或连跑 `320:1800 384:1800`)*：
     ```bash
     # 在头节点 28.12.27.89 执行：4P4D PR #53592 + NIXL Baseline (P320 & P384)
     cd /dockerdata/ukv3m/agentx_repro
     RUN_DIR="/dockerdata/ukv3m/agentx_repro/runs12n/pr53592_nixl_4p4d_gate2_20261117"
     UKV_OVERRIDE_ENV="UKV_STACK=main MAIN_PD_TRANSPORT=nixl MAIN_EP=0 MAIN_P_GPU_MEM_UTIL=0.90 MAIN_D_GPU_MEM_UTIL=0.90 MAIN_RUNNER_V2=1 MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2 MAIN_P_MOE=humming MAIN_D_MOE=humming MAIN_P_W4A8=1 MAIN_D_W4A8=1 MAIN_D_MAX_BATCHED_TOKENS=2048 MAIN_RETENTION=2048 MAIN_RETENTION_CLI=1 MAIN_HUMMING_GEMM_TYPE=indexed MAIN_TREE=/dockerdata/.vllm_hisparse/lib/python3.12/site-packages MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python MAIN_VLLM_PYTHON=/dockerdata/.vllm_hisparse/bin/python MAIN_HS_RUNTIME=/dockerdata/hisparse_run AGX_STORE_POOL=1800GB AGX_BURST_PHASE_STARTS=1 STORE_DROP_CACHES=1" \
       RUN_LAYOUT=A8m RUN_LABEL=pr53592_nixl_4p4d_base \
       bash scripts12n/run_group.sh S "$RUN_DIR" 320:1800 384:1800
     ```
  2. **实验组 — `UKV (hg16 + venv_hk0118)` 全栈优化版（`5P3D` 及 `4P4D`，`P320 / P384`）**：
     - 先将通过门禁一的 `trees/hg16`（及 `hg16_ext`）与 `venv_hk0118` 同步至上述 8 台节点；
     - **`5P3D UKV`（`P320 / P384`）**：基于 `scripts3m/launch_5p3d_p384_p2imp_v3_nixlspec_8nic.sh`（将 `PY` 切为 `/dockerdata/ukv3m/venv_hk0118/bin/python`、`--tree hg16`，配对 `g1:27.89:130.156 g2:25.24:131.237 g3:131.123:24.176` + `--helper-pairs g4:129.138:26.16`），串联执行 `PARALLEL=320` 与 `PARALLEL=384`；
     - **`4P4D UKV`（`P320 / P384`）**：4 对标准共置对 `g1..g4`（去掉 `--helper-pairs`，使用 `common_mtp_burst_oobnp_s256_fullstack_wf4k_cg288.env` + 8-NIC Store + `u90/retention=2048` 对齐配置），串联执行 `PARALLEL=320` 与 `PARALLEL=384`。
- **最终交付产物**：以 `4P4D PR #53592 + NIXL` 为唯一公共 Baseline，输出 **`4P4D PR #53592 Baseline` vs `hg15 UKV` vs `hg16 UKV`（`5P3D` & `4P4D`）** 在 `P320 / P384` 三统计窗口（后半稳态 `[900, 1800)s`、稳态 `[300, 1800)s`、AIPerf 全窗口 `0–2400s`）的完整收益对比报告（覆盖输出吞吐、完成请求数、TTFT、TTFOT、ITL、E2E p99、KV 水位与 Host Swap 次数）。

---

## 6. 关键路径与资产速查索引（供新 Session 直接取用）

| 资产项 | 路径 / 位置 | 说明 |
| :--- | :--- | :--- |
| **UKV 开发工作树** | `/dockerdata/wt-ukv-hg` | 当前含 `hg15` 改动，**先提交/切新分支再改 `hg16`** |
| **集群 UKV 冻结树目录** | `<host>:/dockerdata/ukv3m/agentx_repro/trees/hg15` | 新树放 `trees/hg16`，C++ 扩展软链 `hg16_ext -> hg10_ext` |
| **UKV 现有 Python 环境** | `<host>:/dockerdata/ukv3m/venv` | `torch 2.11.0+cu130`、`humming 0.1.6`、`flashinfer 0.6.12` |
| **`PR #53592` 参考环境与源码** | `<host>:/dockerdata/.vllm_hisparse/lib/python3.12/site-packages` | 内含现成的 `humming-kernels 0.1.18` 及 `vllm/v1/worker/gpu/sample/batch_shard.py`、`spec_decode/draft_logits.py` |
| **UKV 64 卡启动脚本目录** | `28.12.27.89:/dockerdata/ukv3m/agentx_repro/scripts3m/` | 含 `launch_5p3d_p384_p2imp_v3_nixlspec_8nic.sh` 等现成编排脚本 |
| **门禁二指定 64 卡集群（`GROUP_S`）** | 头节点 `28.12.27.89` + `130.156, 25.24, 131.237, 131.123, 24.176, 129.138, 26.16` | 实例 `8b1d89cea1b06b2e01a1ce66945b35c8`（8×8 卡 H20-3e，已引导互信且环境齐全） |
| **单对微探针可用节点（备选）** | `28.12.25.175, 28.12.25.81, 28.12.128.166, 28.12.131.87`（或直接用 `GROUP_S` 的 `g1` 对） | 36022 端口已配好免密互信，开跑前先 `probe.sh` 核验空闲 |
| **已有 `PR #53592` 4P4D P320 归档** | `28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs12n/pr53592_nixl_4p4d_p320_20261115/` | 同集群已跑通的 `pr53592_nixl_4p4d_base_p320` 参照归档 |
