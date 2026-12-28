# 四机 DeepSeek V4 Pro：LMSYS H20 博客推荐的两种 P/D 布局，AgentX p256 / p512（计划）

状态：本轮（S1）已完成（2026-11-01 12:25–18:11），报告 `pd_dsv4_run/agentx_blog_4node_20261101/report_agentx_blog_4node.html`；
原始数据在 129.209 的 `/dockerdata/ukv3m/agentx_repro/runs4n/blog_1101/`。执行记录与偏差见 §8。参考：[LMSYS 2026-08-19 博客](https://www.lmsys.org/blog/2026-08-19-deepseek-v4-pro-engine-optimization-h20)。
不开 Humming（MXFP4AFP8 专家）、不开 DSpark / MTP（与之前三种模式一致，无投机解码）。

**用户 2026-11-01 已定：**

1. 走 vLLM，**本轮只跑 S1**：P PP2-TP8（无 CP）+ D① PP2-TP8。S2（D② DP16-EP16）与它需要的 NIXL 异构 PP 开发暂缓，
   §2.2、S2a/S2b、S2 档位保留作后续参考，不在本轮执行。
2. store：p256 用 600 GB，**p512 用 1.2 TB**（两台 P 机器各一个 600 GB pool owner）。
3. 发送窗口 1200 s，grace 保持 600 s；warmup 按条数结束，不设时间。
4. chunked prefill 分块大小 **4096**（`UKV_MAX_BATCHED_TOKENS=4096`，P、D 相同，两档统一）。

## 0. 结论先行

| 用户要求的布局 | 博客原意（SGLang） | 本仓库 vLLM（`headrb1_fix` 树）现状 |
| --- | --- | --- |
| P：PP2-CP8-TP8（Attention-CP8 → MoE-TP8） | 每段 8 卡，注意力按 token 切成 8 份（CP 复用 TP 的 8 个 rank），MoE 张量并行 | **跑不了**：DSv4 没有 prefill CP，见 §2.1 |
| D①：PP2-TP8 | 博客写的是 **Attention-TP8** → MoE-TP8（不是 CP8；decode 不做 CP） | 可以直接跑 |
| D②：DP16-EP16 | Attention-DP16 → MoE-EP16 | 显存放得下，但 P（PP2）→ D（无 PP）的 KV 交接 NIXL 目前拒绝，需开发，见 §2.2 |

两条路都不能“原样”跑完两种策略：

- **vLLM（推荐）**：P 退化为 **PP2-TP8 无 CP**（Attention-TP8 → MoE-TP8），D① 原样，D② 需补一个 NIXL 功能（约半天）。
  与之前 M1/M2 同一套代码、权重、代理、600 GB store，可直接对照。
- **SGLang（忠于博客）**：P 的 PP2-CP8-TP8 可跑（sglang#24947 已合入，但要 FP8 转换权重），**D② 在不开 Humming 时放不下**
  （FP8 专家每卡约 119 GiB 权重，见 §1.4；博客的 DP16-EP16 数据也只有 Humming 版本）。另需装 SGLang、四台各下约 1.5 TB 的
  FP8 权重、重写框架的代理/采样/分析，结果与之前的 vLLM 数据不可比。

另外两件开跑前要知道的事：

1. **丙对（25.81 + 131.87）现在不空闲**：上面正在跑 `leakfix_m3_p64_1101`（M3 p64，09:31 开始，单档），预计 11:15–11:30 结束。
   计划按它结束后再占用；不会去停它。
2. **AgentX 的 warmup 不是时间参数**，无法“改成对应的分钟数”，它的长度由并发数和 P 的 prefill 速度决定（§3.3）。
   p256 / p512 的 warmup 预计约 1–1.3 h / 2–2.7 h，远长于 20 min 的发送窗口，是每档耗时的大头。

## 1. 通用原理

### 1.1 Prefill：上下文并行（CP）与 MoE-TP

- **上下文并行**：把一条长 prompt 的 token 切成 N 份，N 张卡各算自己那份 query 的注意力（及稀疏注意力的 indexer / compressor），
  需要的 KV 通过 all-gather 补齐。和张量并行相比，它不切注意力头，因此不会在每张卡上重复做与头数无关的工作（indexer、压缩器、
  latent 投影），单条长请求的 prefill 能真正被 N 张卡分摊，TTFT 近似按 N 缩短。
- **MoE-TP 而非 MoE-EP**：prefill 的路由存在明显的专家倾斜，EP 下持有热门专家的 rank 成为拖尾，所有 rank 在 combine 处等它；
  TP 下每个 rank 对同一批 token 做各专家的一个切片，计算天然均衡，通信是 NVLink 上可预测的 all-gather / reduce-scatter。
  博客的结论是 H20 上 prefill 用 MoE-TP 更快。
- **PP2**：两段各放一半层，跨机只传激活；对单条请求不缩短时延，但把权重摊到 16 张卡，腾出 KV 空间。

### 1.2 Decode：PP2-TP8（低时延档）

注意力和 MoE 都是 TP8，两段流水。MLA 的 latent KV 在 TP 各 rank 上复制，PP 让每卡只存一半层，所以每卡 KV 容量 ≈ 单机 TP8 的
2 倍（权重也减半，余量更多）。每步要串行经过两段，ITL 比单机 TP8 多一段跨机激活传输。

### 1.3 Decode：DP16-EP16（高吞吐档）

注意力按请求做数据并行：每个 rank 独立持有自己请求的全部层 KV，KV 不再复制；MoE 按专家切到 16 个 rank，每步用 all-to-all
（或 all-gather / reduce-scatter）交换 token。代价是每个 rank 都要存一份完整的非专家权重，以及每步跨机的 MoE 通信；
收益是 KV 总容量大得多，批越大越划算。单条请求的 KV 必须放进一个 rank。

### 1.4 显存估算（本机实测 checkpoint：路由专家 778.1 GiB，其余 26.7 GiB，MXFP4 专家）

每卡可用约 131 GiB × 0.90 ≈ 118 GiB；全层每 token KV 约 22.8 KB（M1 的 D：18.03 GiB ↔ 约 85 万 token）。

| 角色 | 每卡权重 | 每卡 KV（估） | 实例 KV token 容量（估） |
| --- | ---: | ---: | ---: |
| P / D① PP2-TP8 | 806 / 16 ≈ 50 GiB | ≈ 60 GiB（半层，11.4 KB/token） | ≈ 5.5M（KV 在 TP 间复制，不随卡数叠加） |
| D② DP16-EP16（MXFP4） | 778 / 16 + 26.7 ≈ 75 GiB | ≈ 35 GiB（全层） | 每 rank ≈ 1.6M，16 个 rank 合计 ≈ 25M |
| D② DP16-EP16（FP8 专家，SGLang 无 Humming） | ≈ 92 + 27 ≈ 119 GiB | ≈ 0 | 放不下 |

参照：M2 p128 的输入均值 84K token；p512 若全部在 D 上驻留需约 43M token。D① 约能驻留 65 条这样的请求，D② 约 300 条，
所以 p512 下两种 D 都会受容量约束，D② 的余量约是 D① 的 4.5 倍。这是两种策略最主要的预期差别。

## 2. 映射到本仓库

### 2.1 为什么 vLLM 跑不了 Attention-CP8

- vLLM 的 PCP（`--prefill-context-parallel-size`）是额外的并行维度（world = PP × TP × PCP），MoE 会把 TP 展平到 PCP × TP
  （`FusedMoEParallelConfig.flatten_tp_across_dp_and_pcp`），所以 `-pp 2 -tp 1 -pcp 8` 在结构上正好是 “Attention-CP8 → MoE-TP8”。
- 但本树里 DSv4 用不了：`vllm/models/deepseek_v4/` 没有任何 CP 代码；没有一个注意力后端设置 `supports_pcp = True`
  （`cp_utils.py` 会断言）；DSv4 是多 block size 的混合 KV（SWA / C4A / C128A / indexer），`kv_cache_utils.py` 直接拒绝
  “Hybrid KV cache groups with multiple block sizes do not support context parallelism”；`MooncakeStoreConnector` 也拒绝
  “PCP/DCP > 1 with hybrid attention”。
- 上游对应的是 [vllm#43809](https://github.com/vllm-project/vllm/pull/43809)（DSv4 PCP，+1415 行，8 月仍 open，
  MoE 部分走 MegaMoE）。移植它还要再补 NIXL 与 store 的 PCP 支持，工作量以周计，不建议为本次压测做。

### 2.2 D② 需要的开发：P 有 PP、D 没有 PP 的 KV 交接

- 异构 TP 已支持：MLA 下 D 的 TP1 rank 只从 P 的一个 TP rank 读（`nixl/tp_mapping.py`）；D 端 DP 各 rank 有独立 engine id。
- 缺的是异构 PP：D 拉取时检查 `(pp_size, pp_layer_split)` 必须与 P 相同，否则记 `pipeline_layout_mismatch` 并失败
  （`nixl/pull_worker.py` 约 492 行）。要改成：PP1 的 D rank 按层号把 0–30 层从 P stage 0、31–60 层从 P stage 1 拉，
  即一次交接对两个远端 agent 发读请求，两段都完成才算完成；握手阶段要拿到两段各自的 agent 元数据。
- 估计：改动集中在 `nixl/pull_worker.py`、`pull_scheduler.py`、`metadata.py`，加单测，约 4–8 小时；放在 D① 正式压测期间做。
- 备选（若开发不顺）：S2 的 P 改为两个单机 TP8 实例（PP1，交接已支持），代价是 S1 / S2 的 P 不再相同，D 的对比不再干净。

### 2.3 机器与部署

四台都是 8×H20-3e（141 GB）。P 放乙对，D 放丙对，两个实例都在各自对内跨机（对内 NCCL 已验证）；P→D 的 KV 交接跨对走 RDMA，
**跨对 RDMA 尚未验证**（冒烟 S0）。

| 角色 | 机器 | S1 | S2 |
| --- | --- | --- | --- |
| P | 乙：129.209（stage 0，API 8100，store master + pool owner）+ 129.234（stage 1，headless） | PP2-TP8，**不开 EP**（MoE-TP8），eager，prefix caching | 同 S1，完全相同 |
| D | 丙：25.81（stage 0 / DP rank 0–7，API 8200）+ 131.87（stage 1 / DP rank 8–15，headless） | PP2-TP8，不开 EP，`FULL_AND_PIECEWISE` | `--data-parallel-size 16 --data-parallel-size-local 8 -tp 1 --enable-expert-parallel` |
| 代理 / AIPerf / 采样器 | 129.209 | `ukv_proxy.py` 原生模式 | 同 S1 |

共同参数沿用 M1/M2（§2.1 of `PLAN_agentx_pro_3modes_2node.md`）：`headrb1_fix` 树、Pro b5968e91（MXFP4 专家走 Marlin）、
`--kv-cache-dtype fp8`、`--max-model-len 262144`、FP8 O 投影、DeepGEMM dense linear、
P 连接器 `MultiConnector[Nixl producer, MooncakeStore kv_both]`、D 不用 prefix caching、`AGX_REQUEST_TIMEOUT=10800`、
`PYTHONHASHSEED=0`、每档全部重启。

与 M1/M2 不同的项：

| 项 | 值 | 理由 |
| --- | --- | --- |
| `--max-num-batched-tokens` | **4096**（M1/M2 为 8192） | 用户指定，不做 8192 对比 |
| P、D① 的 MoE | 去掉 `--enable-expert-parallel`（MoE-TP8） | 博客 §3.1；冒烟时若 Marlin TP8 有问题，退回 EP8 并记录 |
| P `--max-num-seqs` | 128 | P 的 running 很小，等待队列不受此限制 |
| D① `--max-num-seqs` / capture | 256 / 256 | KV 约只能驻留 65 条长请求，再大没有意义 |
| D② 每 rank `--max-num-seqs` / capture | 64 / 64 | p512 平均每 rank 32 条，留一倍余量应对不均衡 |
| D② all2all | `allgather_reducescatter`（默认，NCCL） | 本机没有 DeepEP；`nixl_ep` 已装，作为可选 A/B（§6 风险 4） |
| store | p256：600 GB；**p512：1.2 TB**（已定；两台 P 机器各 600 GB pool） | M2 峰值 p64 142 GB、p128 235 GB，约按并发线性增长，p512 估计 0.8–0.9 TB |

### 2.4 框架改动（`/dockerdata/ukv3m/agentx_repro/scripts3m`，同步到四台；不改产品代码，D② 的 NIXL 除外）

1. 新机器组文件 `quad_yibing.env`：P_A / P_B / D_A / D_B 四个地址与 SSH 端口。
2. `start_3m.sh` 新增 `UKV_LAYOUT=quad`：P 在 P_A/P_B 起 PP2-TP8（两机各 `--device-ids 0..7`），D 在 D_A/D_B 起；
   D 形态由 `UKV_D_SHAPE=pp2tp8|dp16ep16` 决定。`VLLM_NIXL_SIDE_CHANNEL_HOST` 取各自本机 IP，`UCX_NET_DEVICES=mlx5_bond_1..8:1`。
3. `run_case_3m.py`：新部署 `blog-s1` / `blog-s2`；启动、健康检查、停止、日志回传扩展到四台；D 的 `/metrics` 在 D_A。
4. `kv_sampler.py`：远端 GPU 采样从一台扩成三台；D② 的 KV / running 指标按 DP rank 汇总（vLLM 的 `/metrics` 带 `engine` 标签）。
5. `analyze.py`：GPU 分组按 quad 布局（P = P_A + P_B 全部 16 卡，D = D_A + D_B 全部 16 卡）；D② 增加每 rank 的 KV 占用与 running 分布。
6. AIPerf：`--benchmark-duration 1200`，grace 见 §3.3。

## 3. 压测口径

### 3.1 档位与顺序

本轮两档：S1 p256 → S1 p512（S2 两档暂缓）。

### 3.2 发送窗口

1800 s → **1200 s**。p128 下请求时延 p90 / p99 为 311 / 740 s，p512 会更长，20 分钟窗口内每条 lane 只能完成个位数请求，
完成请求数会明显少于之前；报告中会给出完成数与按窗口估计的吞吐两种口径。

### 3.3 warmup 与 grace

- **warmup**（AIPerf `inferencex-agentx-mvp` 的 snapshot warmup）：每条并发 lane 在采样时刻 t* 之前的最后一个请求重放一次
  （带完整前缀，`max_tokens=1`），全部返回后才进入计时窗口。它是**按条数**而非按时间结束的，用来把 P 的前缀缓存 / store
  预热到 t* 时的状态；AIPerf 不提供把它截成固定时长的开关（`--agentic-warmup-grace-period` 会把没返回的预热请求记为失败，
  进而中止整个 profiling）。因此 warmup 时长不随窗口缩短，只能估：M2（P 为 8 卡 PP2×TP4）实测 p64 2,209 s、p128 3,905 s，
  约每条 lane 30 s；本次 P 是 16 卡，按 1.6–1.8 倍 prefill 速度估，p256 约 60–80 分钟，p512 约 2–2.7 小时。
- **grace**（窗口结束后等在途请求完成的时间）：保持 600 s（已定），只占每档约 10 分钟；缩到 400 s 会让 p512 下更多长请求被取消。

### 3.4 产出

与上一份报告同构的 HTML（先原理、后仓库映射）：每档吞吐（含 grace / 窗口估计）、每卡吞吐、TTFT 均值/p90、ITL 均值/p90、
完成/取消/错误数；P/D 启动 KV 容量、窗口内占用、抢占；前缀命中拆分与 store 占用；D② 每 rank 负载分布；
与 M2（PP2×TP4 1P1D）每卡吞吐的参照对比，并单列与博客口径的差异（无 CP、MXFP4 Marlin、H20-141GB 做 P、无投机解码）。

## 4. 冒烟

| # | 内容 | 判据 |
| --- | --- | --- |
| S0 | 丙对空闲后：四台 GPU 空闲、无他人进程；跨对 RDMA（`ib_write_bw` 209↔81、234↔87）与跨对 NCCL send/recv | 带宽与对内同量级（对内 21–23 GB/s）；否则停下汇报 |
| S1a | P PP2-TP8（MoE-TP8，分块 4096）单独起，`bench_prefill_chunk.py` 冷 16K/64K/128K | 能起；记录每卡权重、KV、单请求 TTFT |
| S1b | S1 全链路：短问答 + 8K 两轮重复 + store reset 后命中，3 分钟 AgentX `16:180` | 回答正确，NIXL 跨对交接 0 失败，store 命中 > 0 |
| S2a | D② 单独起（DP16-EP16） | 16 个 rank 都起来；记录每 rank 权重 / KV，与 §1.4 估计对照 |
| S2b | NIXL 异构 PP 单测 + S2 全链路同 S1b | 0 `pipeline_layout_mismatch`，D 输出与 S1 同一 prompt 的贪心结果一致（前 64 token） |

## 5. 时间估计

| 阶段 | 时长 | 占用 GPU |
| --- | --- | --- |
| 框架改动（可在丙对等待期间做） | 2–3 h | 否 |
| S0 + S1a + S1b | 约 1.2 h | 四台 |
| S1 p256 / p512 | 约 2 h / 3–3.5 h（启动 15 min + warmup + 20 min 窗口 + 10 min grace + 拆除 7 min） | 四台 |
| 报告 | 0.5 h | 否 |

本轮（只跑 S1）合计墙钟约 7–8 小时：框架改动与丙对的 M3 并行，约 11:30 丙对空闲后起算约 6.5–7.5 小时，GPU 占用约 6–7 小时。
每档都要四台机器，无法像上次那样多组并行。S2 若后续要跑，另加 NIXL 开发 4–8 h 与约 6.5 h GPU 时间。

## 6. 风险

1. **P 可能先饱和**：M2 的 8 卡 P 在 p128 已到 95% GPU；本次 16 卡 P 在 p256 大致相当于那时的负载，p512 会明显过载。
   两种策略共用同一个 P，P 饱和时吞吐差别会被压平，两种 D 的差别主要体现在 ITL、D 的排队/抢占和 KV 占用上。报告会按
   P/D 瓶颈判读分开说明。
2. **跨对 RDMA**：乙丙两对之间从没测过，S0 不通过则停下汇报。
3. **D② 的 DP + DSv4**：DSv4 的稀疏注意力、C4A staging 在 DP 下本树未跑过，S2a 可能暴露问题；修不动时汇报，不自行换布局。
4. **D② 的 MoE 通信**：默认 all-gather / reduce-scatter 每步要把全部 token 的 hidden state 跨机广播，比博客用的 DeepEP 低时延
   all-to-all 慢；若 S2b 的 ITL 明显偏大，用 `nixl_ep` 做一次 A/B，取较快者并在报告中注明。
5. **p512 store 容量**：600 GB 很可能写满并开始驱逐，命中率下降会被误读成布局差异；所以建议 p512 用 1.2 TB（需确认）。
6. **p512 warmup 超时**：最后一批预热请求可能在 P 排队超过 1 小时；超时仍为 10800 s，任何一条预热失败都会中止该档，需整档重跑。
7. **与博客的口径差异**：无 CP（最核心的 prefill 优化缺失）、专家权重 MXFP4 + Marlin（博客基线为 FP8）、P 用 141 GB 卡、
   AgentX 而非随机定长输入。结论只适用于“本仓库 vLLM 下这两种布局”，不能直接与博客数字比较。

## 7. 开跑前需确认

三项已定（见文首）。剩下的只是执行条件：丙对的 `leakfix_m3_p64_1101` 跑完且 GPU 释放后才开始 S0；
在此之前只做 §2.4 中 S1 需要的框架改动（第 1–6 项中与 D② 相关的部分不做）。

## 8. 执行记录（2026-11-01）

### 8.1 框架（`/dockerdata/ukv3m/agentx_repro/scripts4n/`，四台同一份）

与 §2.4 的差别：改动放在新目录 `scripts4n`（`scripts3m` 当时正被丙对的 M3 使用，bash 边执行边读脚本，原地改有风险）；
基线取丙对版本（比乙对多 `UKV_OVERRIDE_ENV` / `UKV_MPS` / store 端口参数）加乙对独有的 `trace_chain.py`。

- `quad_yibing.env`；`env_pair.sh` / `start_3m.sh` 新增 `UKV_LAYOUT=quad`、`UKV_P_EP` / `UKV_D_EP`、`UKV_D_MAX_NUM_SEQS`。
- `run_case_3m.py`：单个“B 主机”泛化为远端主机列表（quad：P_B、D_A、D_B），部署 `blog-s1`；启动 / 存活 / 日志跟随 / 拆除 /
  GPU 检查 / 日志回传覆盖四台；`kv_sampler.py` 的 `--remote-gpu-ssh` 可重复（`gpus_b/c/d`）；`analyze.py` 加 quad 分组。
  旧布局行为不变：`analyze.py` 在 M1 两档数据上回放，输出与改前逐字节相同。
- `store_master_3m.sh`：`UKV_STORE_POOL_B` 在 B 上起第二个 pool owner（p512 用）；启动后 20 s 复查各 pool owner 存活，失败整体重试（最多 3 次）。
- 驱动：`blog_s0.sh`、`blog_smoke.sh`（S1a 与 S1b 合并为一次启动）、`blog_formal.sh`、`rail_check.sh`；`blog_env.sh` 固定
  `headrb1_fix`、分块 4096、D `max-num-seqs` / capture 256。

### 8.2 环境修正

- 乙丙两对的 `headrb1_fix/vllm/v1/core/sched/scheduler.py` 不一致：乙对是 10-31 22:37 纠正过的 stall valve（M1 p128 重跑所用），
  丙对仍是旧版且与 `headrb1_leakfix` 硬链接。已用“临时文件 + mv”把乙对版本同步到丙对（新 inode，leakfix 树不变）。
- 25.81 的 `/root/.ssh` 是只读挂载，209 的公钥不在其中：仿照另外三台，在 25.81 起 36022 端口 sshd，
  `AuthorizedKeysFile=/etc/ssh/agent_keys/authorized_keys`（内容同 131.87）。
- NIXL 握手地址：PP 下各 stage 的握手元数据由引擎头节点的 EngineCore 统一发布，`remote_host` 取 P 头节点地址，
  所以 P 两台都用 129.209、D 两台都用 25.81（§2.4 第 2 项写的“各自本机 IP”在 PP 下不对）。

### 8.3 S0 与冒烟

- 四台都没有 `ib_write_bw`，跨对 RDMA 改用 NCCL（1 GiB，GPU k ↔ GPU k，`NCCL_IB_HCA==mlx5_bond_k` 逐 rail 强制）：
  209↔81、234↔87 的 8 条 rail 及一组跨 rail（2→5）全部 PASS，send/recv 21–34 GB/s，all_reduce 15–24 GB/s（乙对对内 35.7 / 23.1 GB/s）。
- 第一次冒烟：D 握手 `NIXL_ERR_BACKEND`，0 次交接成功。原因：每台机器的 bond2–8 各在独立 /25 子网，
  主机路由表里 `28.0.0.0/8` 走 bond1，UCX 的 RoCE 可达性检查（默认 `route`）因此拒绝 bond2–8；乙对两台的 bond2–8 恰好同子网，
  所以 M1 没遇到。quad 下设 `UCX_IB_ROCE_REACHABILITY_MODE=all` 后正常（内核按源端口的默认网关解析，与 NCCL 相同）。
- 第二次冒烟：A 上的 pool owner 在服务启动 1 s 后自行停止，store 命中 0；无 OOM / 段错误记录，前后两次同一脚本只出现一次，
  按偶发处理（即 §8.1 的复查重试）。
- 第三次冒烟（`smoke3`）全部通过：短问答 / 9K 两轮 / store reset 后命中 21,760 / 21,821；NIXL 0 失败，单 worker 交接约 19 GB/s；
  16 并发 AgentX 180 s 完成 22 条、0 取消 0 错误。

| 项 | S1（P、D 均 PP2-TP8，MoE-TP8，分块 4096） | 参照 |
| --- | --- | --- |
| MoE 后端 | MXFP4 Marlin，`MoEPrepareAndFinalizeNoDPEPModular`（无 EP） | — |
| 每卡权重 | 50.7 / 52.1 GiB（stage 0 / 1） | 估计 ≈ 50 GiB |
| P 每卡 KV / 实例 token | 74.3–74.5 GiB / 10.79–10.91M | 估计 ≈ 60 GiB / 5.5M |
| D 每卡 KV / 实例 token | 71.4–71.6 GiB / 10.37–10.49M | M1 D 18.03 GiB / ≈ 0.85M |
| P 冷 prefill 16K / 64K / 128K | 2.66 / 9.76 / 20.54 s | M1 TP8 4.83 / 20.55 / 44.16 s；M2 PP2×TP4 5.04 / 15.87 / 31.59 s |
| 热前缀 64K + 6K | 1.67 s | M1 2.22 s；M2 2.94 s |

### 8.4 warmup 时长修正（影响 §3.3 / §5 的估计）

AIPerf 的 agentic warmup 是**严格串行**的：每条 warmup 请求在上一条返回约 10 s 后才发出（冒烟中 P 的 running 最大为 1、waiting 恒为 0）。
所以 warmup ≈ lane 数 × (单条冷 prefill + 10 s)，与 P 的并发吞吐无关；冒烟实测约 27–31 s/lane。
据此 p256 的 warmup 约 2.0–2.2 h、p512 约 4.0–4.4 h（原估计 1–1.3 h / 2–2.7 h），两档合计约 8 h。
另一方面，单条 warmup 请求不会排队，§6 风险 6（warmup 超时）实际不存在。
AIPerf 的 `--burst-phase-starts` 可把 warmup 改为同时发出，但会改变与 M1 / M2 一致的 warmup 方式，本轮未用。
实测 p256 5,492 s（22 s/lane）、p512 10,383 s（21 s/lane）。

### 8.5 正式结果（S1，1200 s 窗口 + 600 s grace）

| 档位 | 输出 tok/s 含 grace / 窗口内 | 每卡（32 卡）窗口内 | TTFT 均值 / p90 | ITL 均值 | 完成 / 取消 / 错误 | P 新计算 tok/s | P GPU / store 命中 | store 峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| p256 | 621.2 / 734.4 | 22.95 | 164 / 219 s | 48.8 ms | 1,017 / 5 / 0 | 4,746 | 81% / 12% | 393 / 600 GB |
| p512 | 583.4 / 607.4 | 18.98 | 435 / 672 s | 42.4 ms | 1,088 / 184 / 1 | 4,875 | 22% / 70% | 721 / 1,170 GB |

- P 是唯一瓶颈（GPU 96%，running ≈ 1.8，门外排队 120 / 345，KV 占用 ≤ 6%）；D 只有 38 / 26 条在跑、KV 占用 18% / 12%。
- 参照 M2 p128（16 卡）窗口内 456.3 tok/s、每卡 28.52：S1 p256 吞吐 1.61 倍、每卡低 20%；16 卡 P 的新计算速率是 8 卡 P 的 1.42 倍。
- p512 在 20 分钟窗口内没有稳态：开头 5 分钟 505 条新请求，TTFT 按 5 分钟递增 256 → 719 s，grace 末取消 184 条。
- p512 的 1 条错误：grace 期内代理从 D 流式读取时连接被对端重置（`httpx.ReadError`），D 端无对应报错；`analyze.py` 已修正以跳过无指标的错误记录。
- 分析与建议见报告第 3–6 节。
