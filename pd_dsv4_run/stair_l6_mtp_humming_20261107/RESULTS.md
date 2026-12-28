# DSv4 Pro 6 层 decode staircase（batch 4–256）：Marlin / Humming W4A8 / MTP k=2 + Humming（2026-11-07）

复跑 2026-10-29 的 6 层 staircase（`agentx_pd_1p1d_stair_dsv4pro_L6gcfreeze16_20261029_1113`，原始脚本与数据在
28.12.25.181:`/dockerdata/evalscope/`，拷贝在 `orig/`），加上 Humming W4A8 与 MTP k=2。图表见
`summary_l6_mtp_humming.html`（`build_summary.py` 生成；单文件，图例可点击开关各条曲线）。

## 设置

- 1P1D，P、D 各一台 8×H20 TP8/EP8，Mooncake RDMA。三组同时跑：MTP+Humming 25.81 → 128.37，Humming 26.15 → 25.88，
  Marlin 131.87 → 25.175。
- 模型：b5968e91 第 3–8 层（`DeepSeek-V4-Pro-L6-from3`），`hf_overrides` 与 10-29 相同
  （`num_hidden_layers 6, num_hash_layers 0, compress_ratios [128,4,128,4,128,4,0]`）；MTP 组用 `make_l6_mtp_ckpt.py`
  再挂上 b5968e91 的 MTP 模块（shard 64），MTP 层落在第 6 层、compress_ratio 0（滑窗，与满层第 61 层一致）。
- 驱动与参数同 10-29：`bench_decode_staircase.py`（只多抓 spec-decode 计数器），81920 共享前缀 + 128 后缀、随机 token、
  ignore_eos、每档 +4、跳过 16 / 测 128 个 token；D 无前缀缓存、KV 固定 24 GiB、`--max-num-batched-tokens 8192`、
  FULL_DECODE_ONLY（MTP 组捕获 12…768 token，即 batch 4…256）；P 显存 0.35、retention 16384；每 16 步 `gc.freeze()`。
  `max_tokens` 改为 65536（MTP 下请求生成更快，32768 在 batch ~240 时就会先结束）。
- vLLM `cc1d020` + 修正 ①–⑪，Model Runner V2（10-29 为同一上游版本、V1 runner）。本轮新增：
  ⑩ Marlin MoE 的 `block_size_m` 按全局专家数选、⑪ `VLLM_ENGINE_GC_FREEZE_INTERVAL`——两项都是 10-29 那棵树上的同款补丁，
  `vllm_main_ab` 原先没有。没有它们时 Marlin 在 batch ≥ 128 吞吐掉 25–30%、batch ≥ 224 ITL p99 到 280–300 ms
  （作废数据在 `data/l6_marlin.nofix/`）。
- MTP 接受率是设定值：6 层模型的隐藏状态不是 MTP 训练时见过的、prompt 又是随机 token，自然接受率没有意义；
  用 `rejection_sample_method=synthetic`，各位置接受率设为满层模型 AgentX 实测的 0.80 / 0.41（接受长度 2.21，
  D 日志实测 2.21、0.80 / 0.41）。草稿两次前向与 3 token 验证照常执行，代价是真实的。
- ITL 的算法同 10-29：每个 chunk 的间隔除以该 chunk 的 token 数，所以 MTP 的 ITL p50 是每 token 时间，p90/p99 接近一轮验证时间。

## 结果

吞吐（D generation tok/s）与 ITL p50（ms/token），选点：

| batch | 10-29 Marlin | Marlin | Humming | MTP+Humming | 10-29 ITL | Marlin ITL | Humming ITL | MTP+Hum ITL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1587 | 1643 | 1772 | 2233 | 2.5 | 2.4 | 2.2 | 1.9 |
| 16 | 4937 | 5018 | 5701 | 6205 | 3.2 | 3.2 | 2.8 | 2.8 |
| 32 | 7280 | 7970 | 9448 | 8454 | 4.4 | 4.0 | 3.4 | 4.1 |
| 64 | 10322 | 11966 | 14722 | 11224 | 6.2 | 5.3 | 4.3 | 6.2 |
| 128 | 13028 | 15413 | 18081 | 14655 | 9.8 | 8.3 | 7.1 | 9.3 |
| 192 | 14072 | 17620 | 24135 | 15451 | 13.4 | 11.0 | 7.8 | 13.3 |
| 256 | 14749 | 13508 | —（252：14149） | 16033 | 16.9 | 16.6 | —（252：18.0） | 17.3 |

分段均值（tok/s）与倍数（单档窗口只有 1–3 s，相邻档抖动 ±10%，以分段为准）：

| batch 段 | 10-29 Marlin | Marlin | Humming | MTP+Humming | Humming / Marlin | MTP+Hum / Marlin | MTP+Hum / Humming |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4–16 | 3429 | 3459 | 3906 | 4413 | 1.13× | 1.28× | 1.13× |
| 20–64 | 8267 | 9133 | 11068 | 9409 | 1.21× | 1.03× | 0.85× |
| 68–128 | 11772 | 13696 | 15983 | 12397 | 1.17× | 0.91× | 0.78× |
| 132–192 | 13443 | 15773 | 19490 | 14742 | 1.24× | 0.93× | 0.76× |
| 196–232 | 14300 | 18007 | 18936 | 15434 | 1.05× | 0.86× | 0.82× |
| 236–256 | 14477 | 15786 | 15871 | 15902 | 1.01× | 1.01× | 1.00× |

Humming 三次重复在 batch ≤ 192 的分段均值相差 ≤ 6%（20–64：10831–11068；68–128：15909–15983；132–192：19490–20654）。
全部档位 P / D 抢占 0。

## 结论

1. 同为 Marlin，本轮（V2 runner + 修正）比 10-29（V1）在 batch ≥ 20 快 10–26%；6 层模型每步只有 2.5–17 ms，
   调度等 CPU 开销占比大，V2 的收益在这里被放大。
2. Humming W4A8 相对 Marlin：batch 4–192 快 13–24%；196 以上被下面第 5 点的卡顿干扰，看不清。
3. MTP k=2 + Humming（接受长度 2.21）只在 batch ≤ 16 有收益（相对 Humming 1.13×、相对 Marlin 1.28×）；
   batch 20 以上反而比单开 Humming 慢（0.76–0.85×），batch 68–192 甚至不如 Marlin（0.91–0.93×）。
   一轮验证（每 token 时间 × 2.21）在 batch 4 时约是 Humming 一步的 1.6 倍，batch 128 时约 2.7 倍：每个请求要算 3 个 token，
   大 batch 下 MoE 进入算力受限，收益趋近 接受长度 ÷ (k+1) = 2.21 / 3 ≈ 0.74×——实测 0.76–0.78× 正好落在这条线上。
4. 6 层结果低估了 MTP 在满层模型上的小 batch 收益：MTP 层与草稿/采样等固定开销在 6 层里占比约 1/6，满层里约 1/61。
   满层 AgentX（D 在跑 4–9 个）实测 MTP k=2 + Humming 的单用户解码速度是单开 Humming 的 1.85×，6 层同区间只有约 1.1×。
   大 batch 的上限（≈0.74×）只取决于接受长度与 k，对满层同样成立；满层从获益转为亏损的 batch 位置需要 14/30 层再测一次外推。
5. 不开投机的两组在 batch 232–256 出现新请求拿不到首 token 的卡顿（驱动 60–135 s 后重发）：Humming 三次都卡（止于
   236 / 232 / 252），Marlin 卡一次（252，71 s 后恢复），MTP 没卡。请求已到 D（代理收到 200），D 显示 Waiting 0，
   疑似 V2 + MooncakeConnector 在每秒步数很高时新请求的 KV 加载完成迟迟不被处理；未深查。

## batch 68（以及 132、196）的吞吐下降

所有曲线（含 10-29 的 V1、无修正⑩⑪、三次 Humming）在 batch 每跨过 64 的整数倍时，每步时间都跳一级：64 → 68 增加
0.35–0.62 ms（平时每 +4 只增加 0.05–0.2 ms），128 → 132 增加约 0.6 ms，192 → 196 也有；跳完之后斜率恢复，所以吞吐先掉再慢慢追回。

D 的 torch trace（batch 56/60/64/68/72，每档 30 步，`data/traces/`，`analyze_traces.py --families`）定位到 GPU 侧：
每步空闲时间不变（约 150 µs），增量全在稠密 GEMM，MoE、稀疏 MLA、indexer 都是平滑增长。

| 每步 kernel 时间（µs，Marlin） | 56 | 60 | 64 | 68 | 72 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepGEMM FP8 稠密 GEMM | 494 | 494 | 497 | 722 | 742 |
| cuBLASLt GEMM（nvjet） | 375 | 376 | 373 | 522 | 506 |
| mHC pre-norm TF32 GEMM | 70 | 69 | 68 | 100 | 101 |
| 稀疏 MLA decode | 627 | 636 | 668 | 694 | 716 |

decode 时这些 GEMM 的 M = 本步 token 数 = batch（每请求 1 个 token），Hopper 的 GEMM tile 高度是 64 行。M ≤ 64 时一个 64 行的 tile
就装下全部 token；M = 68 时 DeepGEMM 和 cuBLASLt 都换了配置，例如 q 上投影 `8192×1536` 从 BLOCK_M×N = 64×112 换成 128×112
（124 → 191 µs/步），`2048×7168` 从 64×32 换成 64×64、分成两个 M tile（135 → 170 µs），`7168×2048` 64×96 → 128×96，
mHC 的 TF32 GEMM 参数 78 → 39，cuBLASLt 从一个 224×64 kernel 换成几个 split-K kernel。这些 GEMM 在 decode 时受权重读取带宽限制，
换成更高的 tile 或两个 M tile 后要么流水级数减少、要么同一块权重被两个 CTA 各读一次，有效带宽下降 30–45%；68 行只用到 128 行 tile 的
53%。之后 M 涨到 128 都在同一配置里，代价被摊薄；跨过 128 再跳一次。Humming 在 64 → 68 还多出约 0.26 ms 的 all-reduce 时间，
这部分是 multimem all-reduce 在等最慢的 rank，随各 rank 的 GEMM 时间一起涨。

MTP 也在 68 跳：它的两次草稿前向每请求 1 个 token（M = batch），验证每请求 3 个 token（M = 3 × batch，68 时 204，刚跨过 192）。
满层模型的每层都有同样的 GEMM，这一跳按层数放大（6 层约 +0.4 ms，满层约 +4 ms），所以 decode batch 刚过 64、128 时效率最低；
FP8 部分的处理见下一节（修正 ⑫）。

## 修正 ⑫：M > 64 的 FP8 稠密 GEMM 换成 swap-AB（2026-11-08）

**原因与选型。** Hopper WGMMA 的 M 方向粒度固定 64 行，DeepGEMM（a6b593d）在 SM90 上把 token 放在 M 侧、没有 swap-AB，
M 从 64 变成 68 就要用 128 行 tile 或两个 64 行 tile，算力利用率掉到 53%。现成替代都不比它快（`gemm_tune/bench_gemm_m.py`：
vLLM 的 CUTLASS blockwise 慢 1.3–5×，Triton w8a8 扫 12 组配置在 65–128 仍慢 5–25%）。FlashInfer 0.6.13 自带 TensorRT-LLM 的 DeepGEMM 分支，
里面有 swap-AB kernel（权重行放 M 侧、128 行一块，token 放 N 侧、16–128 按 8 递增），上游只在 M < 32 时用（grouped GEMM 在 H20 上放宽到 64）。
`gemm_tune/fp8_swapab.py` 复制这份源码、把分派改成恒走 swap-AB，编成单独的 JIT 模块；同样的 FP8 输入和 fp32 scale 下与 DeepGEMM
**逐位相同**（`check_swapab_op.py` 经 vLLM 的 `fp8_gemm_nt_op` 跑 5 个 shape × 75 个 M，0 处不同；vLLM 注释里 FlashInfer DeepGEMM 在 M ≥ 32
掉精度的问题不适用：那条路径用的是 BF16 输入内部量化）。

单卡微基准（`bench_swapab.py --cold`，权重轮换使其不在 L2，与真实 decode 一致；µs/次）：

| shape（N×K，TP8 每卡） | DeepGEMM M≤64 | DeepGEMM M=68–96 | swap-AB 68 | swap-AB 80 | swap-AB 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fused_wqa_wkv 2048×7168 | 14.2 | 21.0 | 15.7 | 15.8 | 15.8 |
| wq_b 8192×1536（含 indexer，每步 9 次） | 10.5 | 16.4 | 12.2 | 13.1 | 14.9 |
| wo_b 7168×2048 | 11.1 | 17.9 | 14.7 | 15.9 | 18.3 |
| shared_w13 768×7168 | 10.4 | 14.0 | 11.8 | 11.8 | 11.8 |
| shared_w2 7168×384 | 4.5 | 6.0 | 5.8 | 6.1 | 6.6 |

DeepGEMM 在 65–128 是平台，swap-AB 随 M 每 8 个 token 涨一级，所以每个 shape 的交叉点不同；按每步调用次数加权，6 层每步省
102 µs（M=68）/ 86（80）/ 58（96）。L2 热与冷的结论一致（逐 M 节省相差 ≤ 3 µs）。

**接入。** `make_swapab_table.py` 从冷/热两次扫描生成按 (N, K) 的 M 区间表（冷测 swap-AB < 0.97× DeepGEMM 且热测不慢；M 向上取 4 的倍数查表）。
最终用 `gemm_tune/swapab_table_h20_tp8_gt64.json`，只覆盖 M > 64：fused_wqa_wkv 65–160、193–224；wq_b 65–104、129–192；
wo_b 65–88、129–160；shared_w13 65–256；shared_w2 65–72。`install_swapab.py` 把 `fp8_swapab.py` 装进
`vllm/model_executor/kernels/linear/scaled_mm/`，并让 `fp8_gemm_nt_op` 先查表（`VLLM_FP8_SWAPAB_TABLE`，未设置时行为不变）；
`start_spec.sh` 的 `D_SWAPAB_TABLE` 只给 D 设置。6 台机器都已安装，D 主机上 JIT 模块与 TensorRT-LLM 的 kernel 缓存已预热。

**模型内 kernel 时间**（Humming，D rank 0 每步，`data/traces/prof_hum_{base,swab}`；这两次用的是含 M ≤ 64 的全表）：

| batch | 16 | 64 | 68 | 96 |
| --- | ---: | ---: | ---: | ---: |
| FP8 稠密 GEMM，DeepGEMM（µs） | 637 | 499 | 695 | 737 |
| FP8 稠密 GEMM，DeepGEMM + swap-AB（µs） | 443 | 485 | 578 | 653 |
| GPU 步周期（µs） | 3605 → 3745 | 4471 → 4426 | 5059 → 5020 | 6303 → 6026 |

8 个 rank 的 FP8 GEMM 都同样下降（batch 68：695–702 → 578–582 µs）。但 64 → 68 的跳只被削掉一半多一点（+196 → +93 µs），而且只有约四成落到关键路径：
共享专家的两个 GEMM 在旁路 stream 上与路由 MoE 并行，省下的时间被 MoE 盖住；indexer 的 wq_b 也和主路径并行。

**端到端 staircase**（同一对 25.81 → 128.37；`l6_hum_swab_gt64` 与紧接着跑的同场基线 `l6_hum_base_v3`，每 token step，ms）：

| batch | 64 | 68 | 76 | 84 | 96 | 104 | 120 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Humming 同场基线 | 4.39 | 4.94 | 5.21 | 5.57 | 6.05 | 6.37 | 6.96 | 7.16 |
| Humming r3（前一天，同一对） | 4.35 | 4.97 | 5.19 | 5.58 | 6.01 | 6.35 | 6.94 | 7.08 |
| Humming + swap-AB（M > 64） | 4.42 | 4.91 | 4.89 | 5.31 | 5.78 | 6.01 | 6.67 | 6.86 |

分段：65–96 每步 −4.1%（吞吐 +4.3%），100–128 −4.8%（+5.0%）；对 r3 分别 −3.9%、−4.2%。三次 Humming 基线在 20–128 彼此相差 1–3%，
所以 4–5% 是实在的。132–192 也偏快（对 r3 −1.6%），但这一段每次都被加请求卡顿干扰，只作参考。全表版本（`l6_hum_swab_v2`）在 65–128 与之相同。
**归因更正（见下一节修正 ⑬）**：这 4–5% 大部分不是 GEMM 变快，而是 swap-AB 让共享专家那条 stream 提前跑完、不再撞上路由专家的 w13；
68–72 恰好还在撞，所以几乎没收益。单开修正 ⑬ 就能拿到 76–128 的同样收益，swap-AB 叠加在修正 ⑬ 之上只再快 68–72 约 2%、76–96 约 1%、100–128 约 0。
MTP k=2 + Humming 用全表（`l6_mtp2_hum_swab_r1`，对比 `l6_mtp2_hum`）：验证 M = 3 × batch 落进 65–120 的 batch 24–40 快 3–6%，
batch ≥ 68 时验证 M ≥ 204、基本不在表里，持平。

**M ≤ 64 不用 swap-AB。** 单看 kernel，swap-AB 在 M = 4–24 也快（6 层每步约 −90 µs，batch 16 模型内 637 → 443 µs），但 6 层 D 在 batch ≤ 16
受最慢 rank 的主机侧准备（pin_memory 等）限制：各 rank 实际计算约 2.2 ms，步周期约 3.6 ms，省下的 GPU 时间只变成 all-reduce 里的等待。
另外三次 swap-AB 运行在 batch 4–16 都比三次基线慢 3–4%（2.61–2.68 vs 2.48–2.57 ms），其中 `gt64` 在 M ≤ 64 的 kernel 与基线完全相同、
加载模块也不新增线程或 CPU 占用，所以这不是 swap-AB kernel 造成的，更可能是运行间漂移；要定论需要交替重复几次。

**还剩的跳。** batch 64 → 68 剩下的增量里，cuBLASLt BF16 GEMM 约 +136 µs/步（它已经把 token 放在 N 侧，跳来自启发式在 68 时换成 split-K 与
24/72 宽的 tile，属另一类调优）、mHC TF32 GEMM +31 µs（DeepGEMM `tf32_hc_prenorm`，64 行一块）、wo_a 的批量 `fp8_einsum` +23 µs（不走这个 op，未覆盖）。
满层每层都有这 5 个 FP8 GEMM，kernel 层面的节省按层数放大（6 层 −117 µs/步 → 满层约 −1.2 ms/步），满层的固定开销占比更小，预期比例不低于 6 层的 4–5%（未实测）。

本节运行期间（07:43 起）131.87、26.15、25.88 被另一个任务（`run_pairs.py --tag ctb_r1_px`）占用，所有对比都在 25.81 → 128.37 上做，Marlin 没有重跑。
文件：`gemm_tune/`（`bench_gemm_m.py`、`bench_swapab.py`、`fi_swapab.py`、`fp8_swapab.py`、`install_swapab.py`、`make_swapab_table.py`、
`check_swapab_op.py`、两份表与 `swab_*.json`）、`stair_after.sh`、`chains/run_chains.sh`；数据 `data/l6_hum_swab_gt64`、`data/l6_hum_base_v3`、
`data/l6_hum_swab_v2`、`data/l6_mtp2_hum_swab_r1`、`data/l6_hum_prof_{base,swab}`、`data/traces/{prof_hum_base,prof_hum_swab,allranks_base,allranks_swab}`。

## 修正 ⑬：共享专家在路由专家之前汇合（2026-11-08）

**现象。** 只开 swap-AB 时 batch 68–72 几乎没收益（−1.5%），76 起却有 −5%，与 kernel 层面的节省（68 最大、随 M 递减）正好相反。
按 rank、按 kernel 拆 trace（`data/traces/allranks_{base,swab,swab13}`，8 个 rank × batch 64/68/96）后，差别在路由专家的 w13
（Humming 6144×7168）：batch 68 基线 146 µs/次、swap-AB 154、batch 96 基线 189、swap-AB 165。

**原因。** 共享专家跑在 aux stream 上：runner 先把 gate → top-k → align → quant → 路由 w13 → act → 路由 w2 放进主 stream，再把共享专家
（quant → w13 → act → w2）放进 aux stream，两条 stream 只在开头和结尾同步，CUDA graph 里它们完全并行，谁先谁后取决于两条链的长度差几微秒。
batch 64 时共享 w2 比路由 w13 早约 7 µs 启动、在它开始前跑完，1440 次里 0 次重叠，路由 w13 124.8 µs；batch 68 时共享 w13 的 DeepGEMM
换 tile 变慢，共享 w2 推迟到路由 w13 启动前约 1 µs，91% 的调用重叠，路由 w13 变成 146 µs。重叠只有 4–7 µs（共享 w2 本身很短），
但路由 w13 在部分层慢 25–35 µs（batch 96 swap-AB 同一层内比较：第 0、1、5 层 +33–35 µs，第 2–4 层不变）。
swap-AB 在 76 以后让共享 w13 变快、共享 w2 回到 DeepGEMM，aux 链提前跑完、碰撞消失——这才是之前 76–128 那 5% 的主要来源；
68–72 时共享 w2 也走 swap-AB，仍然撞。

**修正。** `apply_shared_order_fix.py`：`VLLM_SHARED_EXPERTS_BEFORE_ROUTED=1` 时，runner 在 top-k 之后、路由专家之前启动共享专家并让主 stream
等它跑完，共享专家只与 gate、top-k 并行（`start_spec.sh` 的 `D_SHARED_BEFORE_ROUTED=1`，只给 D）。只改 stream 顺序，结果不变。
装在 25.81、128.37、25.175（另三台被占用）。加上后 batch 64/68/96 都是 0/1440 次重叠，共享 w2 比路由 w13 早 13–15 µs；
路由 w13 在 68 为 131 µs（64 为 133 µs，不再随 64 → 68 上跳）。

| 每步（8 rank 平均，µs） | 64 | 68 | 96 |
| --- | ---: | ---: | ---: |
| 基线 | 4468 | 5063 | 6304 |
| swap-AB | 4425 | 5020 | 6027 |
| swap-AB + 修正 ⑬ | 4486 | 4774 | 5871 |

**staircase**（同一对 25.81 → 128.37，每 token step 相对同场基线 `l6_hum_base_v3`）：

| batch 段 | swap-AB（M > 64） | 修正 ⑬ | swap-AB + 修正 ⑬ |
| --- | ---: | ---: | ---: |
| 4–16 | +4.2% | −3.4% | +0.1% |
| 20–64 | +1.3% | +0.8% | +0.6% |
| 68–72 | −1.5% | −4.1% | **−5.8%** |
| 76–96 | −4.9% | −4.0% | −4.9% |
| 100–128 | −4.8% | −4.7% | −4.8% |

64 → 68 的跳：基线 +0.55 ms（r3 +0.62），swap-AB +0.49，修正 ⑬ +0.34，两者都开 +0.27 ms。剩下的约 0.27 ms 主要是 cuBLASLt BF16 GEMM（+113 µs）、
FP8 GEMM 余量（+94）、mHC（+31）和 all-reduce 等待，见上一节“还剩的跳”。132 以上每次都有加请求卡顿，不作结论。

**小 batch。** 带 swap-AB 模块的 4 次运行在 batch 4/8 都是 2.43–2.60 / 2.46–2.54 ms，不带的 4 次（r3、`prof_base`、`base_v3`、`fix13`）
是 2.25–2.37 / 2.29–2.43 ms，两组完全分开；其中 `gt64` 与 `swab13` 在 M ≤ 64 走的 kernel 与基线相同，加载模块也不新增线程、空闲时不占 CPU，
原因未查明。在弄清之前，建议默认只开修正 ⑬，swap-AB（只多 1–2%，且只在 68–96）作为可选项。
数据：`data/l6_hum_swab13`、`data/l6_hum_fix13`、`data/traces/allranks_swab13`（`l6_hum_swab13_prof`）。

```bash
# 每台机器：python gemm_tune/install_swapab.py /dockerdata/vllm_main_ab
# D 主机预热 + 校验：VLLM_FP8_SWAPAB_TABLE=gemm_tune/swapab_table_h20_tp8_gt64.json python gemm_tune/check_swapab_op.py
bash launch_stair.sh l6_hum_swab_gt64 28.12.25.81 28.12.128.37 l6 D_MOE_BACKEND=humming \
  D_SWAPAB_TABLE=/dockerdata/ukv3m/agentx_repro/spec1p1d/gemm_tune/swapab_table_h20_tp8_gt64.json
# 修正 ⑬：python apply_shared_order_fix.py /dockerdata/vllm_main_ab
bash launch_stair.sh l6_hum_fix13 28.12.25.81 28.12.128.37 l6 D_MOE_BACKEND=humming D_SHARED_BEFORE_ROUTED=1
```

## 文件

`orig/`（10-29 的脚本、曲线与 dashboard）、`bench_decode_staircase.py` / `analyze_decode_staircase.py`（驱动与分析）、
`run_stair_case.py`（一对 1P1D 的一次 staircase，跑在 P 主机）、`launch_stair.sh`（远程启动，6 层默认参数）、
`make_l6_mtp_ckpt.py`、`build_summary.py`、`pull_stair.sh`、`status.sh`；P/D 启动脚本与 vLLM 修正在
`../agentx_spec_1p1d_20261106/`（`start_spec.sh`、`apply_tree_fixes.py`）。
数据：`data/l6_marlin`、`data/l6_hum_r3`（另两次 `l6_hum.stuck240`、`l6_hum_r2`）、`data/l6_mtp2_hum`；
未加修正 ⑩⑪ 的作废数据 `data/l6_marlin.nofix`。

```bash
CG12=$(python3 -c 'print("[" + ",".join(str(3*b) for b in range(4, 257, 4)) + "]")')
export MAX_TOKENS=65536
bash launch_stair.sh l6_mtp2_hum 28.12.25.81 28.12.128.37 l6mtp SPEC_METHOD=mtp SPEC_K=2 \
  'SPEC_EXTRA=,"rejection_sample_method":"synthetic","synthetic_acceptance_rates":[0.8,0.41]' \
  D_MOE_BACKEND=humming "D_CG_SIZES=$CG12"
bash launch_stair.sh l6_hum_r3 28.12.25.81 28.12.128.37 l6 D_MOE_BACKEND=humming
P_PORT=8101 bash launch_stair.sh l6_marlin 28.12.131.87 28.12.25.175 l6 D_MOE_BACKEND=marlin
python3 build_summary.py
```
