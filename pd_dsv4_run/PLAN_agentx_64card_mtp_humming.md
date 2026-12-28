# 64 卡复测：D 换成 MTP k=2 + Humming W4A8（indexed）（计划）

状态：已完成（2026-11-07 03:40–16:13，见 §11）：正式矩阵 8 档、Humming-only 对照 2 档、专项一 / 二；
另一会话于 12:58 起在组 U 加测 p384（`mtp_p384_U`，见 §11.4），不在本节结论内。前序：`PLAN_agentx_12node_main_baseline.md` §6.11（64 卡 Marlin 基线）、
`stair_dspark_humming_20261106/`（Humming / DSpark 阶梯测试）、`agentx_spec_1p1d_20261106/RESULTS.md`
（1P1D 下 MTP / DSpark + Humming，修正 ⑦–⑪）。

## 0. 要回答的问题

1. D 换成 MTP k=2 + Humming W4A8（indexed）后，64 卡 p128 / p256 的瓶颈是否转到 P；TP8 与 PP2×TP4 两种模式下，
   5P3D 能否反超 4P4D（上一轮 Marlin D：TP8 5P3D 比 4P4D 低 9% / 21%，混合 5P3D 比 PP2×TP4 4P4D 低 13% / 8%）。
2. 每台 D 在跑 30–46 个请求时，MTP 每轮验证的耗时与每 token 成本——MTP 相对只开 Humming 的优势是否缩小
   （1P1D 只测到在跑 13–20：每 token 18.6 vs 29.5 ms，1.59×）。
3. 开 MTP 后 P 的 GPU 前缀命中从 12–17% 掉到 2% 的原因（只分析，不修复）。

## 1. 原理（为什么预期瓶颈会转到 P）

闭环两级流水线里，系统吞吐受较慢的一级限制。AgentX 每个请求一次 prefill、约 900 个输出 token，上一轮 64 卡 p256 时
请求在 D 上解码约 56 s、在 P 侧约 10 s，P 阶段只压着约 12–16% 的在途请求，所以把 D 换成 P 不划算。
MTP + Humming 让 D 每 token 成本约降到 Marlin 的一半：请求在 D 上停留变短，在途请求更多地落在 P 阶段，
P 的排队成为限制，最优 P : D 配比往多 P 方向移。投机解码还要求 P 跑同一草稿层（草稿层带 KV），P 的 KV 少 12%、
GPU 前缀命中下降，P 自身变慢——同样把瓶颈推向 P。上一轮估算：每台 D 提速 ≥ 约 1.33× 时 TP8 5P3D 可反超 4P4D。

## 2. 资源与分组

18 台空闲（144 卡）：两组各 8 台跑正式矩阵，剩 2 台做专项（§6、§7）。

已知线索（新 session 先核实：可达性、是否空闲、是否有 `/dockerdata/.vllm_main`、`/dockerdata/vllm_main_ab`、权重 / 数据集 / tokenizer）：

| 太极实例 | 规模 | 线索 |
| --- | --- | --- |
| `8b1d89cca1b06b6401a1b0be29df0064`（任务 `..._20de3481`，11-06 20:03 重启） | 8 机 | hostfile：129.54、128.59、25.24、129.138、129.189、24.137、128.93、130.4；**25.24、129.138 上有别人的 vLLM（02:59 起，即“16 卡被占用”），不要动**；这批机器有权重，但没有 `.vllm_main` 与两棵树 |
| `8b1d89aea1a5a7cf01a1ab6ffe7e0c6f` | 4 机 | 27.241、27.103、130.9、24.230（组 X / N，环境齐全） |
| `8b1d89fea1a1a11b01a1a1d91bec0066` | 3 机 | 26.15、25.88、128.37（1P1D 投机实验用过，已打 ⑦–⑪） |
| `8b1d81eba162a06c01a18e8fcf2a7d08` | 1 机 | 131.87（已打 ⑦–⑪） |
| `8b1d89cda162a63001a18d70a2327950` | 1 机 | 25.175（已打 ⑦–⑪，有 AIPerf 环境与完整 tokenizer） |
| `8b1d891ba134b07e01a138e745600a2a`（`..._4fdadc0f`）、`8b1d89f7a0d297d901a10199829a46bf`（`..._23080d7d`）、`8b1d8047a0d27a4401a0d28c5f0f003b` | 各 1 机 | IP 待查（25.81 很可能是其中之一：单机 hostfile，1P1D 投机实验用过） |

分组原则：每组 8 台尽量来自同一批网络位置；环境齐全的机器（任务 2–5 与 25.81）优先给头节点和 Dspark/MTP 已验证的角色；
新机器从环境齐全的机器扇出（`setup/copy_main4.sh` / `fanout_queue.sh`，避开另一组的 bond1 流量）；
所有机器跑 `agentx_spec_1p1d_20261106/apply_tree_fixes.py`（⑦–⑪）并用 `setup/verify_main.sh`（REF=26.15，TREE=`vllm_main_ab`）校验。

## 3. 实验矩阵（两组并行，各 4 档）

| 组 | 布局 | 放置 | 档 |
| --- | --- | --- | --- |
| A（模式 A，全 TP8） | A8m TP8 4P4D | P₀–P₃ 主机 0–3，D₀–D₃ 主机 4–7 | p128 → p256 |
| A | B8m TP8 5P3D | P₀–P₄ 主机 0–4，D₀–D₂ 主机 5–7 | p128 → p256 |
| B（模式 B，PP2×TP4） | E8m PP2×TP4 4P4D | 四对主机，每对 P（GPU 0–3）+ D（GPU 4–7），同上一轮 E8 | p128 → p256 |
| B | H8m 5P3D 全 PP2×TP4 P | 主机 0–5 三对 PP2×TP4 P/D（同 E8）；主机 6、7 各一个**单机 PP2×TP4 P**（GPU 0–3 为第 0 段、4–7 为第 1 段） | p128 → p256 |

顺序沿用上一轮：每组 p128 两布局 → p256 两布局，`R1_SPEC` 串接（`;` 分隔，前一档失败也继续）。
负载、窗口不变：AIPerf `inferencex-agentx-mvp`、thinking=high、seed 42、窗口 1800 s + grace 600 s、store 1,400 GB。

### 相对上一轮 64 卡的配置变化

| 项 | 上一轮 | 本轮 |
| --- | --- | --- |
| D 投机 | 无 | MTP k=2，`draft_sample_method=probabilistic`（vLLM recipe 取值） |
| D MoE | Marlin | Humming W4A8 + `VLLM_HUMMING_MOE_GEMM_TYPE=1`（indexed） |
| P | Marlin、无投机 | Marlin + 同样的 MTP k=2（草稿层带 KV，P/D 布局须一致） |
| runner | TP8 为 V1，PP2×TP4 为 V2 | 全部 V2（树 `vllm_main_ab` + ⑦–⑪） |
| D `--max-num-batched-tokens` | 8192 | 2048（D 的 KV 约 2.5×，见 `stair_dspark_humming_20261106/RESULTS.md`） |
| P retention | 16384 | 2048 |
| store | — | P、D 的 store 子连接器设 `VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1`（⑨，否则开投机时 store 不命中）；模式 B 全部 PP2×TP4，`MAIN_STORE_NS_BY_LAYOUT=0`（统一命名空间） |
| D cudagraph | 捕获到 256 | 捕获到 768（batch × 3 个 token / 步） |
| 混合 5P3D 的两台额外 P | TP8 | 单机 PP2×TP4 |

其余（D 前缀缓存、D 的 store kv_consumer、max-num-seqs、显存比例、EP、`fp8_ds_mla`）保持上一轮正式配置。
**归因提醒**：本轮同时改了 MTP、Humming、D token 预算、runner 四项；与上一轮的差距不能全记在 MTP + Humming 上。
若时间允许，正式矩阵后补一轮对照：A8m / E8m p256，D 只开 Humming（无 MTP）、其余同本轮（每组约 2.5 h）。

## 4. 代码与脚本改动（`agentx_12node_20261103/scripts12n/`）

1. `start_main.sh`：新增 `MAIN_SPEC_METHOD` / `MAIN_SPEC_K`（P、D 共用，生成 `--speculative-config`）、
   `MAIN_D_MOE`（humming 时导出 indexed 与 W4A8 的环境变量）、`MAIN_D_MAX_BATCHED_TOKENS`、`MAIN_D_CG_SIZES`；
   开投机且有 store 时导出 `VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1`；参照 `agentx_spec_1p1d_20261106/start_spec.sh`。
2. `start_main.sh` 加**单机 PP**分支：`INST_PP=2` 且 `INST_HOSTS` 只有一台时，用 `--tensor-parallel-size 4 --pipeline-parallel-size 2`、
   8 张卡，不加 `--nnodes` / `--headless` / `--master-addr`。
3. `run_case_12n.py`：布局 `A8m B8m E8m H8m`（H8m 的 P₃、P₄ 为单机 PP2×TP4）、两个新组（主机列表待定）；
   `kv_sampler_12n.py` 加采 `vllm:spec_decode_num_drafts_total`、`..._num_draft_tokens_total`、`..._num_accepted_tokens_total`（含分位置）。
4. 分析：`analyze_12n.py` 汇总每 D 的接受长度；新增按“每台 D 在跑数”分档的单轮耗时（沿用 `agentx_spec_1p1d_20261106/step_time.py`
   的算法，逐 D 实例、分档 20–30 / 30–40 / 40–50 / 50+）；`build_main_detail.py` 加四个新系列（与对应 Marlin 系列同色系）与一节对比。

## 5. 冒烟与早期闸门（每组，约 40 min）

1. **闸门 1（先做，决定模式 B 能否跑）**：PP2×TP4 + V2 + MTP 是否可用——上游给 V2 流水线并行加草稿广播 / DSpark 的提交
   （如 #56956）晚于 cc1d020。在专项机器或组 B 的一对上，起 PP2×TP4 P + D（MTP k=2），跑 `smoke_3m.py` 和几十个请求，
   看能否启动、输出是否正常、接受长度是否约 2.2。不可用时的备选：模式 B 的 D 只开 Humming（无 MTP），或移植上游 PP 草稿提交（另立计划）。
2. 单机 PP2×TP4 P 能否启动、与跨机 PP2×TP4 D 交接是否正常（同层切分，应无需 ⑥）。
3. 常规冒烟（`setup/smoke8.sh`）：每个 P 的三项检查、store 命中（`agentx_spec_1p1d_20261106/store_hit_test.py`，开 MTP 应约 37,888 / 38,001）、
   AgentX 16 并发 180 s；判据：0 引擎错误、交接 0 失败、D 接受长度约 2.2、KV 与预期一致（D 约 2.5M token 量级）。

## 6. 专项一：每台 D 在跑 30–46 时 MTP 的单轮耗时

两条数据互相印证：

1. **正式矩阵内**：每档按 D 实例、10 s 窗口统计在跑数与验证轮数，单轮耗时 = 在跑 × 时长 ÷ 轮数，每 token 成本 = 单轮 ÷ 接受长度；
   p256 的 5P3D 每台 D 在跑预计 35–50，正好覆盖 30–46。
2. **干净阶梯（专项 2 台：1P1D）**：D = MTP k=2 + Humming indexed，`stair_dspark_humming_20261106/` 的阶梯驱动，batch 4 → 64，
   上下文 82–90K、V2、token 预算 2048——与已有的 Humming-only 阶梯（`data/humming_w4a8_indexed.jsonl`）同口径。
   阶梯负载的接受率偏高，比较时用单轮耗时，再按 AgentX 接受长度（约 2.2）折算每 token 成本。
   注意：停驱动须连同其 multiprocessing 工作进程一起结束（按工作目录或进程组），否则遗留进程会继续发请求。

判据：在跑 30–46 时，Humming 单步 ÷（MTP 单轮 ÷ AgentX 接受长度）仍 ≥ 约 1.4 则视为优势基本保持；跌到 1.2 以下则视为明显缩小。

## 7. 专项二：开 MTP 后 P 的 GPU 前缀命中为何掉到 2%（只分析）

假设：与 ⑨ 修过的 store 问题同一机制。MTP 草稿层被并入一个滑窗 KV 组并标为 EAGLE 组；GPU 前缀缓存的混合协调器对 EAGLE 组
在命中末尾弹掉一块（让草稿重新计算最后位置的隐藏状态），候选长度因此离开 retention 检查点，而其它滑窗组只在检查点保留了窗口，
最长命中搜索收敛到更早的检查点甚至 0。另一个可能的因素：P 的 KV 少 12%，前缀被挤出得更多。

做法（专项 2 台中的 P，或任一空闲 P）：
1. 读 cc1d020 的 `vllm/v1/core/kv_cache_coordinator.py`（混合协调器的 `find_longest_cache_hit`）、`single_type_kv_cache_manager.py`
   （滑窗与 `use_eagle` 的处理）、retention 相关代码，以及 ⑨ 在 store 协调器里的改法，确认 GPU 侧是否同一路径。
2. 微测：同一 38K prompt 发两次（第二次前不重置 GPU 前缀缓存），P 分别为 无投机 / MTP，retention 分别为 512 / 2048 / 16384；
   记录 `vllm:prefix_cache_queries/hits` 与各 KV 组的命中长度（必要时在树的副本里加一行调试日志）。
3. 区分两种因素：固定 `--gpu-memory-utilization` 下比较无投机与 MTP 的可用 KV；再用更小的 prompt 集合排除淘汰的影响。
4. 输出：机制说明、命中损失的量化（每轮丢掉多少 token、相当于多少 prefill 算力）、可行修法清单（不实施），例如
   查找时对草稿组按检查点对齐弹块、或像 ⑨ 一样查找时忽略 EAGLE 组并只重算末块的草稿 KV。

## 8. 判据与产出

- 每布局新旧对比：窗口吞吐、TTFT、ITL、完成数；D：每台在跑、KV、抢占、接受长度、单轮耗时；P：排队、GPU、前缀命中（GPU / store）；瓶颈占比。
- 假设成立的迹象：P 主导占比与 P 排队上升、D 每台在跑下降或 KV 余量增大；5P3D 与 4P4D 的排序翻转。
- 报告：`report_agentx_12node_main_detail.html` 新增四个系列与一节“MTP + Humming D”；专项一、二各写一节（或独立 RESULTS.md）。

## 9. 时间估算

| 阶段 | 耗时 |
| --- | --- |
| 核实节点、分发环境、打修正、校验 | 1.5–2 h |
| 脚本改动 + 闸门 1/2 + 冒烟 | 1.5 h |
| 正式矩阵（两组并行，每组 4 档：p128 约 1 h 40 min、p256 约 2 h 20 min） | 约 8–9 h |
| 专项一阶梯 + 专项二分析（在专项机器上与正式矩阵并行） | 约 3 h |
| 汇总与报告 | 1–1.5 h |

## 10. 风险

1. PP2×TP4 + V2 + MTP 在 cc1d020 上可能不可用（闸门 1）。
2. 开 MTP 后 P 变慢（KV −12%、GPU 前缀命中下降）：若 P 过早封顶，4P4D 与 5P3D 都可能低于预期——这本身也是要验证的现象。
3. 25.24、129.138 正被别人使用；任务 1 的其余机器是新容器，环境需完整分发（约 15 GB / 台软件 + 864 GB 权重已在）。
4. 已知 vLLM 缺陷：中断等 KV 的请求会让 D 退出（⑦ 已修）；MTP + MooncakeStore 需 ⑨；Humming 必须指定 indexed GEMM。
5. 每档只跑一次，单次波动约 ±2% 吞吐、±3 s TTFT。

## 11. 执行记录

### 11.1 节点与分组（03:40–03:50）

体检（`taiji-gpu-access/probe.sh`）：20 台中 25.24、129.138 有别人的 vLLM（GPU 占满），未动；其余空闲。
8b1d891b… = 25.81，8b1d89f7… = 128.166（本机，工作区所在机器），8b1d8047… = 25.181。

| 组 | 主机（第一台为头） | 用途 |
| --- | --- | --- |
| U（模式 A） | 27.241、27.103、130.9、24.230、26.15、25.88、128.37、131.87（与上一轮组 X 相同） | A8m / B8m |
| V（模式 B） | 25.175、25.81、129.54、128.59、129.189、24.137、128.93、130.4 | E8m / H8m（对：25.175+25.81、129.54+128.59、129.189+24.137、128.93+130.4；H8m 的单机 PP P 在 128.93、130.4） |
| 专项 | 25.181（P）、128.166（D、代理、驱动） | §6 阶梯、§7 |

- 任务 1 的 6 台已有权重（91 文件，缺 40 B `refs/main`）、数据集、tokenizer、uv Python；从 26.15 / 25.88 / 128.37 扇出 cu129 venv、
  `vllm_main_ab`、JIT 缓存（`copy_main4.sh` + `PATHS`，每台 13–19 s），`/dockerdata/.vllm_main -> /dockerdata/.vllm`。
- 组 N 四台（27.241 等）补打 ⑦–⑪（`apply_tree_fixes.py`）；16 台 `vllm_main_ab` 的 ⑦–⑪ 六个文件 md5 与 26.15 一致；
  `verify_main.sh`（REF 26.15，TREE `vllm_main_ab`）树 / venv / `.so` 全一致，差异只在 JIT 缓存条目——从 26.15、128.37、131.87、25.175
  取并集（625 MB）以 `--skip-old-files` 推到 16 台（25.81 的 `/root/.cache` 有他人 166 GB 内容，不作源）。
- 专项：25.181 与本机各放一份 `/dockerdata/.vllm_main`（25.175 的 cu129 venv 副本，不动两台原有的 `/dockerdata/.vllm`）与 `vllm_main_ab`（⑦–⑪）。

### 11.2 脚本改动（`agentx_12node_20261103/scripts12n/`，16 台同步）

- `start_main.sh`：`MAIN_SPEC_METHOD / MAIN_SPEC_K / MAIN_SPEC_DRAFT_SAMPLE`（P、D 共用 `--speculative-config`，开投机时导出
  `VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1`）、`MAIN_D_MOE`（humming → indexed + W4A8）、`MAIN_D_MAX_BATCHED_TOKENS`、`MAIN_D_CG_SIZES`
  （默认 batch 1–256 的列表 × (k+1)，即 3…768）；`INST_PP > 1` 且只有一台主机时走单机 PP×TP（无 `--nnodes` 等）。
  不开这些开关时参数与上一轮逐项相同（只是 `--max-num-batched-tokens` 移到角色分支里）。
- `run_case_12n.py`：`Instance.pp`（0 = 每台一段）；布局 `A8m / B8m / E8m`（同 A8 / B8 / E8）、`H8m`（P₃、P₄ 单机 PP2×TP4）、
  3 机闸门布局 `G3`（一对跨机 PP2×TP4 P₀ / D₀ + 单机 PP2×TP4 P₁）；组 `U V G W`。
- `kv_sampler_12n.py` 加采 `vllm:spec_decode*`；`analyze_12n.py` 每实例加 `spec_decode`（轮数、接受长度、各位置接受率）；
  新增 `step_time_12n.py`（逐 D、10 s 窗口、按在跑数分档 1–10 / 10–20 / 20–30 / 30–40 / 40–50 / 50+ 的单轮耗时与每 token 成本）。
- `setup/{launch_main_formal,status12n,collect_main}.sh` 认 U / V / G / W。

### 11.3 闸门 1：PP2×TP4 + V2 + MTP 在 cc1d020 上不可用；移植上游修正 ⑫ 后可用

- 原树（`vllm_main_ab`，①–⑪）：P、D 启动即失败——`NotImplementedError: Pipeline parallelism is not supported for this model`。
  草稿模型（DSv4 MTP）的并行配置照搬了目标的 PP=2，而 MTP 类没有实现 `SupportsPP`。
- 读代码还发现另两处缺口：① V2 runner 的 PP 广播只发采样结果，草稿 token 只在最后一段生成，第一段的草稿缓冲恒为 0，
  草稿位置的 KV / 隐藏状态按 token 0 计算（接受后即写坏 KV）；且无草稿的步只发 1 列、接收端按 k+1 列收，NCCL 尺寸不一致。
  ② 检查点里 MTP 块没有自己的 embedding（共享主模型 `embed.weight`）；TP-only 时运行时共享，PP 下这棵树跳过共享、
  加载时又不读顶层 `embed.weight`，草稿 embedding 未初始化（上游最新版 DSv4 MTP 仍如此，#46994 只修了 V3.2 MTP）。
- **⑫**（`agentx_12node_20261103/main_baseline_fix12_pp_draft_broadcast.patch`，4 个文件 13 个 hunk，可干净打在 cc1d020 原文件上）：
  上游 #50514 的草稿广播（`broadcast_drafts`、`receive` 收草稿、消费时写回 `req_states.draft_tokens`、采样结果补齐到 k+1 列）
  + #55745（`idx_mapping.record_stream`）+ #50514 的 `create_draft_parallel_config(pipeline_parallel_size=1)`
  + 本地新增：DSv4 MTP 在 PP>1 时加载顶层 `embed.weight`（TP-only 路径不变）。部署为独立树 `/dockerdata/vllm_main_ab12`
  （组 V 八台，md5 与文件清单一致，`vllm_main_ab` 不动；组 U 仍用 `vllm_main_ab`——⑫ 只在 PP>1 时生效）。
  验证：PP 下 MTP 加载 40 个参数（TP8 为 39，多出的即 embedding）。
- 闸门（布局 `G3`：25.175 + 129.54 一对跨机 PP2×TP4 P₀ / D₀，128.93 单机 PP2×TP4 P₁；`runs12n/mtp64_smoke/gate12_G`，03:57–04:20）：
  原树那次（`gate_G`）的报错保存在 `data/mtp64_smoke/gate_G_unpatched_failure.txt`。打 ⑫ 后：P₀、P₁ 的 `smoke_3m.py` 全部通过
  （闸门 2：单机 PP2×TP4 P → 跨机 PP2×TP4 D 交接正常），store 命中 21,760 / 21,821；AgentX 16 并发 180 s 完成 23 / 取消 0 / 错误 0，
  交接 392 次 0 失败，五个分片 0 错误；PP2×TP4 D 接受长度 2.30（各位置 0.83 / 0.47，与 TP8 D 一致，说明第一段拿到了正确的草稿 token）。
  KV：PP2×TP4 D 5.06M token（上一轮 Marlin、chunk 8192 为 2.20M），PP2×TP4 P 1.58M（上一轮 1.81M，−12.6%），单机与跨机 PP P 相同。

### 11.4 冒烟与正式启动

| 冒烟 | 组 | 结果 |
| --- | --- | --- |
| A8m（`mtp64_smoke/a8m_U`，03:52–04:13） | U | 四个 P 的三项检查全过；KV P 768,446 / D 2,508,301（与 1P1D 的 MTP P / MTP+Humming D 一致）；AgentX 16 并发 180 s：完成 23 / 取消 0 / 错误 0，窗口 133.6 tok/s（上一轮 Marlin 冒烟 82.1）、TTFT 2.90 s、ITL 7.1 ms（14.1）；交接 584 次 211 GB 0 失败；D 抢占 0；D 接受长度 2.15–2.27（各位置约 0.80 / 0.43） |
| E8m 只做检查（`SMOKE_CASE=16:0`，`mtp64_smoke/e8m_V`，04:21–04:28） | V | 四条 P→D 路径的三项检查全过、每个 P store 命中 21,760 / 21,821，16 个分片 0 错误；闸门没覆盖到的 5 台在此验证。启动前把闸门三台新编译的 JIT 缓存（PP2×TP4 + chunk 2048 的 DeepGEMM 形状）以 `--skip-old-files` 推到组 V 八台 |

`smoke8.sh` 加 `SMOKE_CASE`（默认 `16:180`）。数据：`agentx_12node_20261103/data/mtp64_smoke/`。

正式（窗口 1800 s + grace 600 s、store 1,400 GB，`R1_SPEC` 四段 `;` 串接）：
- **组 U 04:14:09 起**：`runs12n/main_formal/mtp_modeA_U/`，A8m_4p4d p128 → B8m_5p3d p128 → A8m_4p4d p256 → B8m_5p3d p256，
  `MAIN_TREE=/dockerdata/vllm_main_ab MAIN_RUNNER_V2=1 MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2 MAIN_D_MOE=humming MAIN_D_MAX_BATCHED_TOKENS=2048 MAIN_RETENTION=2048 AGX_STORE_POOL=1400GB`。
- **组 V 04:28:26 起**：`runs12n/main_formal/mtp_modeB_V/`，E8m_4p4d p128 → H8m_5p3d p128 → E8m_4p4d p256 → H8m_5p3d p256，同上但 `MAIN_TREE=/dockerdata/vllm_main_ab12`（H8m 全 PP2×TP4，store 统一命名空间）。

正式结果（窗口内输出 tok/s，上一轮 Marlin D → 本轮；数据 `agentx_12node_20261103/data/main_formal/*_{A8m_4p4d,B8m_5p3d,E8m_4p4d,H8m_5p3d}_p*.json`）：

| 档 | 完成于 | 窗口 tok/s | TTFT 均值 s | ITL ms | 完成 / 取消 / 错误 | D 接受长度 | 瓶颈 P/D/同/节奏 % | 每台 D 在跑 | P 排队 | P 的 prompt 来源 GPU/store/新算 % |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- |
| A8m 4P4D p128 | 05:54 | 1,563.9 → **2,064.6**（×1.32） | 7.9 → 11.6 | 36.0 → 18.2 | 4,112 / 0 / 0 | 2.20 | 72/0/0/28 → 94/0/0/6 | 14.0 → 9.3 | 4.9 → 12.6 | 77/17/6 → 59/35/6 |
| B8m 5P3D p128（重跑） | 12:39 | 1,427.9 → **2,019.9**（×1.41） | 6.0 → 6.6 | 43.4 → 24.9 | 4,023 / 0 / 0 | 2.21 | 54/0/0/46 → 76/0/0/24 | 20.4 → 16.3 | 2.9 → 5.1 | 83/11/7 → 75/19/6 |
| A8m 4P4D p256 | 08:36 | 1,682.7 → **1,970.4**（×1.17） | 28.8 → 54.7 | 63.2 → 21.2 | 3,805 / 0 / 0 | 2.21 | 44/4/51/1 → 89/0/11/0 | 26.1 → 10.2 | 35.7 → 95.1 | 23/70/7 → 2/91/7 |
| E8m 4P4D p128 | 06:01 | 1,331.4 → **1,879.7**（×1.41） | 5.9 → 7.3 | 50.1 → 27.5 | 3,762 / 0 / 0 | 2.21 | 30/0/0/70 → 69/0/0/31 | 16.2 → 12.7 | 1.9 → 4.3 | 91/2/7 → 87/7/6 |
| B8m 5P3D p256 | 10:59 | 1,334.2 → **2,356.2**（×1.77） | 42.8 → 23.1 | 76.7 → 36.2 | 4,672 / 2 / 0 | 2.22 | 7/20/72/0 → 33/1/66/0 | 34.6 → 27.8 | 8.8 → 32.8 | 27/65/8 → 16/77/7 |
| E8m 4P4D p256 | 09:41 | 1,813.2 → **2,488.0**（×1.37） | 12.1 → 18.6 | 70.9 → 36.0 | 4,999 / 1 / 0 | 2.20 | 85/0/0/15 → 99/0/0/1 | 32.7 → 22.1 | 10.6 → 26.6 | 80/13/7 → 67/27/7 |
| H8m 5P3D p128 | 07:33 | 1,161.9 → **1,724.1**（×1.48） | 5.3 → 5.4 | 58.2 → 34.7 | 3,458 / 0 / 0 | 2.19 | 35/0/0/65 → 46/0/0/54 | 22.9 → 19.7 | 1.6 → 2.2 | 88/5/7 → 89/5/6 |
| H8m 5P3D p256 | 11:46 | 1,668.4 → **2,448.6**（×1.47） | 10.2 → 10.4 | 81.8 → 45.5 | 5,003 / 2 / 0 | 2.20 | 79/0/0/21 → 92/0/0/8 | 46.5 → 36.7 | 8.8 → 10.8 | 69/24/7 → 77/17/6 |

交接全部 0 失败、0 引擎错误；D 抢占只有 A8m p256 的 61 次（上一轮 356）。P 的 prompt 来源取 `prompt_tokens_by_source`（每请求首次 prefill 计一次）；
`prefix_cache_queries − 命中` 在 P 排队时会重复计数（A8m p256 的 queries 4.11 亿 vs prompt 3.20 亿），不能当“新计算”。
A8m p256 的 D 每台只有 10 条在跑、KV 却 87%：D 先预留、P 再推送，P 排队 95 条时 D 的显存大半被“已预留、等 P”的请求占着。

对照轮（§3 末“若时间允许”）已排上：`setup/launch_formal_after.sh` 在本机后台等两组最后一档拆除完毕后自动启动
`hum_ctrl_U`（A8m 布局，标签 `A8h_4p4d`）/ `hum_ctrl_V`（E8m 布局，`E8h_4p4d`），p256，D 只开 Humming（无 MTP，P 也无 MTP），
其余同本轮（V2、D chunk 2048、retention 2048、store 1,400 GB；组 V 仍用 `vllm_main_ab12`）。日志 `/root/.ukv12/launch_after_hum_ctrl_{U,V}.log`。

- **B8m p128 首跑作废（06:10）**：warmup 阶段 AIPerf 记录处理器 300 s 未收到数据集配置而退出（`Dataset configuration not received after 300.0s`，
  上一轮计划 §5 风险 2 的同一问题），看门狗中止该档，链条接着跑 A8m p256。现场改名 `mtp_modeA_U/B8m_5p3d_aiperf_failed/`。
  组 U 的后续改为 `mtp_modeA_r2_U`：矩阵最后一档（B8m p256）拆除后先重跑 B8m p128，再跑 A8h 对照（日志 `/root/.ukv12/launch_after_mtp_modeA_r2_U.log`）。
- **12:58 用户决定**：PP2×TP4 下 5P3D 与 4P4D 在 p256 打平（两者端到端时延都约 51.6 s：5P3D 的 P 侧省 8.2 s、D 侧多 6.9 s），
  改测 p384 看 5P3D 能否拉开；组 U 的 A8h 对照中止（`mtp_modeA_r2_U/A8h_4p4d_cancelled/`），组 V 的 E8h 对照保留。
  组 U 八台补装 `vllm_main_ab12`（md5 / 文件清单一致）与组 V 的 PP2×TP4 JIT 缓存，E8m 只做检查的冒烟通过（`mtp64_smoke/e8m_U`，13:00–13:14，
  含跨任务的 128.37 + 131.87 一对）。13:14 起 `runs12n/main_formal/mtp_p384_U/`：E8m_4p4d p384 → H8m_5p3d p384，
  store 池 1,400 → **1,800 GB**（p256 峰值已 1.23 TB；头节点 2.2 TB 内存，开跑后可用约 350 GB），其余同 p256。
  注意：p384 在组 U 上跑，p128 / p256 的 E8m / H8m 在组 V，同型号硬件但不是同一批机器；4P4D 与 5P3D 的 p384 对比在同一组内。
  结果：E8m 4P4D p384 **2,602** tok/s（15:48，2.98 req/s，TTFT 39.7 s、ITL 41.9 ms，P 排队 86、P GPU 99%，D 0 抢占）；
  H8m 5P3D p384 **2,734** tok/s（18:18，3.20 req/s，TTFT 17.4 s、ITL 62.0 ms，每台 D 54.7 条在跑、KV 89%、抢占 185，瓶颈 P 71% / 同受限 27%）。
  5P3D **+5.1%**（超出 ±2% 波动），但三台 D 已贴着 KV 上限；两档 0 引擎错误、交接 0 失败，store 峰值 1.58 TB（扩池必要）。
  稳态复查：30 min 窗口并非稳态（在途请求前 ~15 min 从 133 爬到 ~250，D KV 占用 ≈ 0.62 × 在途上下文，与布局无关）；
  只取第 15–30 min：H8m 2,856 tok/s、TTFT 15.7 s、ITL 74.5 ms；E8m 2,778 tok/s、TTFT 42.4 s、ITL 45.2 ms。
- **H8m 5P3D p384 · 1 h 窗口、只统计后 30 min**（11-07 22:36 起，`runs12n/main_formal/mtp_p384_1h_r3_U/`，标签 `H8m_5p3d_1h`，
  同上 + `AGX_BURST_PHASE_STARTS=1`、`384:3600`；`WINDOW_SKIP=1800 setup/collect_main.sh`，analyzers 新增 `--skip-seconds`）。
  前两次中止：`mtp_p384_1h_U/H8m_5p3d_1h_fdlimit_failed`（burst 363 条同时到达，代理 fd 软限 1024 → `Too many open files`；
  `run_case_12n.py` 起始把 RLIMIT_NOFILE 软限提到硬限，并在 AIPerf “aborting run early” 时判失败）、
  `mtp_p384_1h_r2_U/H8m_5p3d_1h_keepalive_failed`（P₄ 最后一次握手 4.88 s 后 burst 复用该 keep-alive 连接，正撞 vLLM 5 s 空闲超时 →
  prefill `ReadError('')`，D 端永远等 KV；`mc_proxy.py` 的 `keepalive_expiry=2.0`）。
  r3：warmup 2,099 s（spread 约 5,800–6,100 s）；第 30–60 min **2,664 tok/s**、2.98 req/s、TTFT 75.4 s、ITL 91.5 ms、
  在途 464、D 在跑 241 / capacity 221 / KV 99%、D 抢占 539、瓶颈同受限 98%、P 本地 prefix 命中 1%（store 92%），5 min 窗口 2,537–2,760。
  **注意**：`--burst-phase-starts` 同时把 PROFILING 起点也压成 burst（spread 模式的首请求铺开长达 427,102 s）：前 10 s 内 384 个根会话全部发出
  （spread 只有 62 个），整小时在途约 460–500、在途上下文约 43M token（spread 平台约 250 / 24M），不是 spread 回放的同一负载点，不能与上面的 E8m spread 直接比较。
- E8h 对照（组 V，13:52）：PP2×TP4 4P4D p256、只开 Humming 2,153 tok/s（TTFT 13.7 s、ITL 53.0 ms）；同组同布局 MTP + Humming 2,488（×1.16）。
  同在跑数下 D 的每 token 成本：纯 Humming 38.3 / 50.4 / 57.9 ms vs MTP 30.4 / 37.2 / 44.4 ms（在跑 10–20 / 20–30 / 30–40，优势 1.26–1.35×）。
- A8h 在组 U 上按上条决定中止（12:59，warmup 中，无数据）；执行矩阵的会话此后没有再碰组 U。组 V 的 E8h 对照照常运行（13:52 完成）。
- E8h 对照（PP2×TP4 4P4D p256，`hum_ctrl_V`）：窗口 **2,153.4 tok/s**（Marlin 1,813.2 → Humming-only 2,153.4 → MTP + Humming 2,488.0），
  TTFT 13.7 s、ITL 53.0 ms、完成 4,446 / 取消 2 / 错误 0，P 主导 94%；KV：D 5,475,864、P 1,812,847 token（无 MTP）。
- A8h 改到 E8h 结束后空闲的组 V 补跑（13:53 起，`hum_ctrl_tp8_V`，A8m 布局：P₀–P₃ 25.175 / 25.81 / 129.54 / 128.59，D₀–D₃ 129.189 / 24.137 / 128.93 / 130.4；
  树 `vllm_main_ab`）。与 A8m（组 U）同型号硬件、同一份软件，但不是同一批机器。16:13 完成：窗口 **1,998.0 tok/s**
  （Marlin 1,682.7 → Humming-only 1,998.0 → MTP + Humming 1,970.4），TTFT 41.0 s、ITL 33.2 ms、完成 3,953 / 取消 0 / 错误 1
  （代理到 D 的流式连接 `httpx.ReadError`，引擎 0 错误、交接 0 失败，与上一轮 TP8 p256 的那 1 条相同），P 主导 95%；KV：D 2,723,700、P 870,403 token。

### 11.5 三个问题的回答

**1. 瓶颈是否转到 P、5P3D 能否反超 4P4D：转到 P；p256 下模式 A 反超、模式 B 打平。**

| 窗口 tok/s（上一轮 → 本轮） | p128 4P4D | p128 5P3D（相对 4P4D） | p256 4P4D | p256 5P3D（相对 4P4D） |
| --- | ---: | ---: | ---: | ---: |
| 模式 A（全 TP8） | 1,563.9 → 2,064.6 | 1,427.9 → 2,019.9（−9% → **−2%**） | 1,682.7 → 1,970.4 | 1,334.2 → 2,356.2（−21% → **+20%**） |
| 模式 B（全 PP2×TP4） | 1,331.4 → 1,879.7 | 1,161.9 → 1,724.1（−13% → −8%） | 1,813.2 → 2,488.0 | 1,668.4 → 2,448.6（−8% → **−2%**） |

八档的“P 主导”占比全部上升，P 排队增加到 1.2–3.7 倍，每台 D 在跑的请求数全部下降。TP8 4P4D p256 比自己的 p128 还低：四台 P 排队合计 95、GPU 99%，
GPU 前缀命中 23% → 2%，D 的显存被 111 条“已预留、等 P”的请求占着。5P3D 把每台 P 的会话从 64 降到约 51，P 的 GPU 命中回到 16%，吞吐 +20%。
模式 B 的 PP2×TP4 P 有 1.58M token KV，P 没那么紧，5P3D 与 4P4D 打平（−1.6%，在 ±2% 的单次波动内），TTFT 低 44%（10.4 vs 18.6 s）。

**2. 每台 D 在跑 30–46 时 MTP 的单轮耗时：TP8 的 D 优势明显缩小（约 1.1–1.2），PP2×TP4 的 D 部分缩小（约 1.3）。**

- 正式矩阵（AgentX，接受长度 2.20）：TP8 D 在跑 30–40 / 40–50 单轮 88 / 95 ms，每 token 39.8 / 43.1 ms（B8m p256）；
  PP2×TP4 D 在跑 30–40 单轮 98–101 ms、每 token 44.4–45.8 ms（E8m、H8m p256），40–50 为 105 ms / 48.0 ms（H8m p256）。
- 同条件 Humming-only 单步与比值（Humming ÷ MTP 每 token）：
  - PP2×TP4（E8h，与 E8m 同一批机器）：在跑 20–30 / 30–40 / 40–50 为 50.4 / 57.9 / 64.9 ms → 1.35 / **1.30** / 1.35（40–50 对 H8m）；在跑 1–10 为 1.40。
  - TP8（A8h，组 V 的机器）：在跑 10–20 / 20–30 / 30–40 为 31.9 / 37.2 / 44.8 ms → 1.20–1.40 / 1.11–1.16 / **1.13**（对 A8m、B8m；
    30–40 档 A8h 只有 7 个 10 s 窗口，20–30 档两边各 150–270 个，以 20–30 的 1.11 为准）。
- 干净阶梯（TP8 D，专项一）：在跑 30–46 为 **1.18–1.23**，在跑 4–20 为 1.47–1.66。
- 每轮验证 3 个 token/请求，batch 一大 MoE 算力被占满，“用算力换延迟”的余地变小；PP2×TP4 的 D 每段只有一半层，同样在跑数下每段的 batch 算力余量更大，比值高于 TP8。

**归因（p256 对照）**：TP8 4P4D：Marlin 1,682.7 → 只开 Humming 1,998.0（×1.19）→ MTP + Humming 1,970.4（×0.99）——P 已饱和，MTP 不再加吞吐，
只把 ITL 从 33.2 降到 21.2 ms、TTFT 从 41.0 升到 54.7 s。PP2×TP4 4P4D：1,813.2 → 2,153.4（×1.19）→ 2,488.0（×1.16）。
“只开 Humming”一档同时包含 Humming W4A8、D chunk 2048（D 的 KV 约 2.5×）、V2 与 retention 的差异，本轮没有再拆。

**3. 开 MTP 后 P 的 GPU 前缀命中为何下降：主因是有效前缀容量少约 20% 叠加 LRU 的悬崖效应；EAGLE 前瞻只造成小额损失。**
详见 `agentx_64card_mtp_20261107/RESULTS.md` 专项二。正式矩阵的印证：同布局同机器 E8h → E8m（只差 MTP）P 的 GPU 命中 75% → 67%；
TP8 P（0.77M token）在 p256 每台 64 个会话时 23% → 2%，降到约 51 个会话时（5P3D）仍有 16%。

### 11.6 专项（25.181 + 本机，结果见 `agentx_64card_mtp_20261107/RESULTS.md`）

- 专项一（04:00–04:22）：干净阶梯 bs 4–48。在跑 30–46 时 Humming 单步 ÷（MTP 单轮 ÷ 2.21）= 1.18–1.23（在跑 4–20 为 1.47–1.66），
  落在判据“明显缩小”的边界。bs=48 起 D 的 KV 写满，提前停止驱动（按进程组）。
- 专项二（04:24 起）：GPU 侧对 EAGLE 组已有前瞻处理；MTP 只在“上一轮 prompt 末尾落在 256 对齐边界后 1–64 token 内”时退回上一个
  retention 检查点（损失 ≤ 一个 retention 间隔），解释不了 12–17% → 2%；KV −11.7%（870,403 → 768,446 token）。容量侧见 RESULTS.md。
