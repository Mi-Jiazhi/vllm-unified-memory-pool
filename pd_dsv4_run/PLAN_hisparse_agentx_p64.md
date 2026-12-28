# HiSparse 性能：AgentX 单对 p64 burst，HiSparse 开 / 关（计划）

状态：计划（2026-11-09）。代码与环境都在 28.12.128.166（§4.1）。**开跑前置条件：§4.2 的 store 修正通过验收后，才开始 §5 冒烟与 §6 正式档。**

前序：`PLAN_hisparse_dsv4_flash_1p1d.md`（可用性，1P1D 修通；资料在 `hisparse_flash_1p1d_113.85/`）、
`RESULTS_ukv_p_side_opt_20261109.md` / `HANDOFF_ukv_p_side_profile_20261108.md`（unified KV 单对 p64 burst 的口径）、
`report_agentx_12node_main_detail.html`（原生 MTP + Humming D 的 64 卡与 burst 轮）。

## 1. 要回答的问题

1. 在 unified KV 当前的压测口径下（AgentX 单对 p64 burst，P、D 都开 MTP k=2，D 用 Humming W4A8 indexed + CUDA graph），
   D 开 HiSparse 相对不开，输出吞吐、req/s、TTFT、ITL 差多少。
2. 差距来自哪里：D 的并发容量（KV 上限、capacity 等待、抢占）、单 token 成本（热缓冲未命中的主机读），还是 P。

只在同一棵树（HiSparse PR 树 + 本地补丁）里做开 / 关对比；unified KV 与原生的数据只作参照，不直接相减。

## 2. 配置：与 unified KV 单对 p64 压测对齐

| 项 | unified KV 单对 p64（`common_mtp_burst.env`） | 本计划（开 / 关两档相同，HiSparse 除外） |
| --- | --- | --- |
| 模型 | DeepSeek-V4-Pro `b5968e91` | 同 |
| 负载 | AIPerf `inferencex-agentx-mvp`，p64，`--burst-phase-starts`，seed 42，thinking=high | 同 |
| 窗口 | 2,700 s + grace 600 s，统计第 15–45 min（P 端优化轮另报 15–30 min） | 同，两段都报 |
| 请求超时 | 10,800 s | 同 |
| 投机 | P、D 都 MTP k=2，`draft_sample_method=probabilistic` | 同 |
| D MoE | Humming W4A8，`VLLM_HUMMING_MOE_GEMM_TYPE` indexed，`VLLM_HUMMING_INPUT_QUANT_CONFIG={"dtype":"float8e4m3","group_size":0}` | 同（本树该变量取 `indexed`，原生树写的是 `1`，冒烟时核对日志） |
| D CUDA graph | 开 | 开：先用原生的 `FULL_DECODE_ONLY`、捕获到 768（1–256 × 3）；HiSparse 不接受时两档都改 `FULL_AND_PIECEWISE` |
| D 其它 | chunk 2048、max-num-seqs 256、显存 0.93、prefix caching | 同 |
| P | chunk 8192、eager、retention 2048、max-num-seqs 128、显存 0.90、prefix caching | 同 |
| 共同 | KV `fp8_ds_mla`、max-model-len 262144、EP 开、`PYTHONHASHSEED=0` | 同 |
| store | 每对一个 Mooncake store（600 GB），P `kv_both`、D `kv_consumer` | 同（放在 P 所在主机） |

**必须偏离的三项**（都是 HiSparse 或这棵树的硬约束，开 / 关两档都按偏离后的配置跑）：

| 项 | unified KV | 本计划 | 原因 |
| --- | --- | --- | --- |
| 布局 | PP2×TP4 P + PP2×TP4 D，跨两台（每台 GPU 0–3 给 P、4–7 给 D） | TP8 P（A 机）+ TP8 D（B 机），同样两台 16 卡 | HiSparse 拒绝 PP（`vllm/config/vllm.py`：`HiSparse does not support pipeline parallelism`）；NIXL pull 遇到 PP > 1 + 混合 KV 直接 `NotImplementedError`，push 支持 PP 却拒绝 HiSparse D 的显存 + 主机混合 KV，所以 P 也只能 TP8 |
| P→D 交接 | unified KV peer fetch（CUDA IPC） | NIXL pull（代理先发 P、P 返回后再发 D） | 本树的 MooncakeConnector 不处理 HiSparse 的主机常驻组（按 GPU 块数注册），只有 NIXL 有（加上本地补丁） |
| 代码 | `ukv-mtp-c4a-tokbuf` | HiSparse PR `e75ab15c`（上游 main `d3a3230931`）+ `hisparse_nixl_pd_fix.patch`（含 §4.2 的 store 修正） | 被测特性只在这棵树里 |

因此最接近的原生参照是 **TP8 4P4D MTP burst p256**（每对的负载正好是 p64）：组 Q 第 15–45 min 2,067.4 tok/s ÷ 4 ≈ **517 tok/s / 对**，
TTFT 104.0 s、ITL 32.0 ms、D KV 98%、D capacity / deferred 合计 120.5 / 107.8、抢占 609、瓶颈 P 25% / 同受限 74%。
unified KV 单对 p64 对照为 509–511 tok/s（15–30 min）、0.54–0.55 req/s、TTFT 91 s、ITL 25.3 ms；P 端优化后 569 tok/s。

HiSparse 档的 D：在 MultiConnector 末尾加 `HiSparseConnector`（`host_pool_gib=256`），`device_buffer_size` 用默认值。
256 GiB 在 Flash 上约合 349,525 个 256-token 主机块，远超 p64 的在途上下文（约 64 × 65K token）；池放在 `/dev/shm`（这些主机 494 GB），留足余量。

## 3. 机器

两对、四台 8 × H20-3e（141 GB，驱动 535.247.01 + CUDA 13 compat，Pro 权重已在）。A 机跑 store、代理、AIPerf 和 TP8 P，B 机跑 TP8 D。
候选为 `HANDOFF_ukv_p_side_profile_20261108.md` §7 的各对（px 26.15 / 25.88、组 R 的 r0–r3 等），这些机器正被 unified KV 的 P 端优化轮使用，
开跑前确认空闲（GPU、Mooncake store 进程、`MemAvailable` ≥ 900 GiB，同 `popt_driver.sh` 的 `wait_ready`）。注意事项同该文档：
131.87 只能作 B、128.166 上别人的 store 不要动、25.81 / 128.37 被占。

28.12.128.166（8 × H20-3e）上有代码、环境、Pro 权重、数据集与 AIPerf（§4.1），§4.2 的验收在这台做。它在 HANDOFF 里属于 pw 对（与 25.175），
正式档要用它时先确认 unified KV 那边不在用。28.232.113.85（8 × H20 96 GB，放不下 Pro）不再使用，资料已拷回，可以释放。

## 4. 准备（store 修正另计；其余约 2 h，环境已就绪）

### 4.1 代码与环境现状（全部在 28.12.128.166）

| 项 | 位置 | 说明 |
| --- | --- | --- |
| 代码树 | `/tmp/vllm_hisparse` | 分支 `feat/hisparse-deepseek-v4`，HEAD `e75ab15`（PR #53592），本地改动未提交（8 个文件） |
| 主补丁 | `pd_dsv4_run/hisparse_nixl_pd_fix.patch` | 树上的 `git diff`：NIXL 三处修正与 `wo_a` dtype 识别（都带单测），以及 store worker 的滑窗判断（§4.2，未完成，还没有单测）。`/tmp` 重启会丢，以补丁为准 |
| `o_proj` 补丁 | `pd_dsv4_run/hisparse_o_proj_fp8_flat_wo_a.patch` | 二维 FP8 `wo_a`（sgl Flash-FP8 权重）的分组视图与 `weight_scale_inv`；只在权重为二维时生效，单独存放 |
| wheel | `/tmp/vllm_hisparse/dist/vllm-0.1.dev1+ge75ab15c5-cp312-cp312-linux_x86_64.whl` | torch 2.14.0、cu130、SM90 |
| 运行环境 | `/dockerdata/.vllm_hisparse` | 从 113.85 拷来，已同步为树 + 两个补丁（无调试代码，逐文件 md5 已核对）；torch 2.14.0+cu130、nixl 1.5.2、mooncake 0.3.14（cu13）、flashinfer 0.7.2.post1、内置 DeepGEMM；8 × H20-3e 上导入与 CUDA 检查通过 |
| 其它依赖 | 本机已有 | gcc-13（DeepGEMM JIT）、`/usr/bin/python3.12`（3.12.13，venv 的基础解释器）、Pro 权重与 AgentX 数据集（`/dockerdata/.cache/huggingface`）、AIPerf（`/dockerdata/agentx_repro/aiperf-venv`） |
| Flash 1P1D 资料 | `pd_dsv4_run/hisparse_flash_1p1d_113.85/` | 113.85 的脚本、配置、日志、冒烟输出、`lib/`、`gccshim/`；该机安装目录里改过的 4 个原文件在 `site-packages_patched/`（含调试代码） |

### 4.2 store 修正（开跑前必须完成）

问题：DSv4 的滑窗组用独立的循环池，块数小于全局块数（Flash TP4：14,165 vs 15,186）。Mooncake store worker 按全局块数切每层 KV，
P 带 store 启动时 `group_kernel_blocks` 断言失败。两档的 P 都带 store，必须修。

113.85 上的临时修正（注册时跳过滑窗组）不能用：

1. 原判断是 `hasattr(spec, "sliding_window")`，而全注意力与 MLA 的 spec 自带 `sliding_window=None`，所有组都被跳过：
   P 端 store 一个 buffer 都没注册，Flash 各轮的 store 实际没起作用（needle 命中来自 GPU 本地前缀缓存）；store worker 单测 13 项失败。
2. 树里已改成 `sliding_window is not None`：store worker 249 项、layout 30 项全过。但滑窗组仍被跳过，`test_mooncake_store_hma_e2e.py` 的 `full_swa` 往返 7 项失败；
   store 命中时只恢复压缩 / 全注意力 KV，窗口内的 KV 缺失，输出正确性没有保证。

要做的：滑窗组按它自己的块数注册进 store（不再假设全局块数），保存 / 加载同样按该组的块号进行，不跳过任何组。

验收（都在 128.166 上做；起 store 换用别的端口，不碰别人留在 `127.0.0.1` 的 store）：

| 项 | 判据 |
| --- | --- |
| 基线 | 先用 HEAD 版 `worker.py` 跑 store 四个单测文件（worker / layout / connector / hma_e2e），记下原有失败；connector 在 113.85 上 380 s 超时，确认是不是原有问题 |
| 单测 | 修正后四个文件相对基线无新增失败，`full_swa` 往返通过；补一条“滑窗组块数小于全局块数”的注册单测（修正前失败、修正后通过） |
| 启动 | Pro TP8 P（MTP k=2）带 MooncakeStore 起来，无断言；日志里每个组（含滑窗组）都注册了 buffer |
| 端到端 | 9K 与 57K 前缀各一条：首轮 → `reset_prefix_cache` → 同前缀重发，P 的 store 命中 token > 0，且与首轮输出一致（温度 0）；同时覆盖 §4.3 第 2 条（MTP 下的 store 命中） |

通过后把修正与单测并入树，重新导出 `hisparse_nixl_pd_fix.patch`，再做 §4.4 的部署。

### 4.3 其它代码项

1. 已有：NIXL 三处修正（HiSparse decoder 按层注册、主机块页长对齐、按配对读）、`wo_a` dtype 识别（Pro 的 `wo_a` 是 FP8，识别后照常量化）。
2. MTP + MooncakeStore：本树没有原生的修正⑨（`VLLM_MOONCAKE_STORE_IGNORE_EAGLE`），上游有 EAGLE 前瞻块哈希。§4.2 端到端验收里查 P 的 store 命中；为 0 再移植⑨。
3. 调度：上游 main 已含 #49675（雪崩）；原生的修正④（队首阻塞 + 停摆兜底）是否在上游未知。先不移植，正式档监控停摆（P / D 运行 0、有加载完成的请求、持续 ≥10 s），出现即停档、移植④重跑。

### 4.4 部署

1. 其余三台：§4.2 完成后，从 128.166 拷 `/dockerdata/.vllm_hisparse` 到同一路径（12 GB，113.85 → 128.166 实测 238 s），不用重建。
   目标机须有 `/usr/bin/python3.12`（3.12.13）与 gcc-13；没有 gcc-13 就用 `hisparse_flash_1p1d_113.85/` 里的 `lib/`、`gccshim/`（`LD_LIBRARY_PATH`、`PATH`）。
   拷完核对四台关键文件 md5，DeepGEMM JIT 缓存放 `/dockerdata`。
2. 启动脚本 `start_hisparse.sh`：以 `scripts12n/start_main.sh` 为模板（同样的参数与环境变量），交接改为 NIXL（P `kv_producer`、D `kv_consumer`，
   `VLLM_NIXL_SIDE_CHANNEL_PORT`、`UCX_NET_DEVICES` 走 RoCE bond），`HISPARSE=0|1` 控制 D 是否加 `HiSparseConnector`；不设 `VLLM_KV_CACHE_LAYOUT`。
3. 代理：`mc_proxy.py` 改成 NIXL 两阶段（P 带 `do_remote_decode` 只生成 1 token，返回 `kv_transfer_params` 后再发 D），
   保留逐请求日志（P 返回、D 首块）、`keepalive_expiry=2.0`、启动时把 fd 软限提到硬限。
4. 压测与分析沿用原生 harness：`run_case_12n.py`（`AGX_BURST_PHASE_STARTS=1`、`--parallel 64`、2700 / 600）、`store_12n.sh`（起池前等 `MemAvailable`、`STORE_DROP_CACHES=1`）、
   `kv_sampler_12n.py`（1 Hz /metrics + GPU）、`analyze_12n.py` / `extract_bn_12n.py --skip-seconds 900`、`step_time_12n.py`。
   客户端窗口另用 `ctb/analyze_burst.py --until-seconds 1800` 出 15–30 min，与 unified KV 的表同口径。

## 5. 冒烟（一对，约 1.5 h；开 / 关各起一次）

| 检查 | 判据 |
| --- | --- |
| 启动日志 | 两档都起来；记下 P / D 的 KV token 数、D 在 262,144 下的 `Maximum concurrency`，开档另记 `HiSparse HMA` 与 `HiSparse steady-state maximum concurrency` |
| 配置生效 | D 选到 Humming（indexed、W4A8）、CUDA graph 捕获成功（模式写进记录）、MTP 两档都开 |
| 正确性 | 原生冒烟三项（短问答、9K 两轮本地命中、reset 后 store 命中）+ 57K needle，开 / 关回答一致或同样正确 |
| store | §4.2 已验收；这里在 P + D 整条链路上复查：开 MTP 后第二次同前缀，P 有 store 命中且输出一致 |
| AgentX 16 并发 180 s | 两档 0 错误、NIXL 交接 0 失败；开档 `vllm:hisparse_host_to_device_bytes_total` > 0（180 s 足够越过 2,000 步的采样间隔） |

**先看容量**：Flash 上开 HiSparse 反而少了约 13%（64K：1.99× → 1.73×）到 26%（256K：1.70× → 1.25×）的并发，因为只卸载 C4，
滑窗、indexer、压缩器和每请求的热缓冲都还在 GPU；开 MTP 后热缓冲要覆盖 3 个 token 的 top-k 并集，可能更大。
若 Pro TP8 D 上开档的并发上限仍不高于关档，正式档照跑（这正是要量的差距），但在结果里先写明预期。

## 6. 正式档（约 1.7 h）

| 对 X | 对 Y |
| --- | --- |
| 关 | 开 |

两档各跑一次，两对并行，不交换、不重测。每档：p64 burst，2,700 s + 600 s grace，统计第 15–45 min（另报 15–30 min），全栈重启、store 清空。
每档约 1.7 h（启动 15 min + burst warmup 约 35 min + 窗口 45 min + grace ≤10 min + 拆除 5 min）。

判据：机器环境相同，两档的差即开 / 关的差。单次运行波动按已有数据约 ±2%（unified KV 两次同配置 0.539 / 0.542 req/s；原生 ±2%）。
|差| > 3% 下结论；明显在波动内写“在波动内”；只在差值贴近 3%、结论不确定时补跑一次。

可选（只在两档 D 的 KV 都没贴上限、HiSparse 的容量作用显不出来时）：同配置加一档 p96，看 HiSparse 能否让 D 接纳更多并发。

## 7. 采集与报告

每档记录（全部按统计段）：

- 客户端：窗口输出 tok/s（主指标）、req/s、TTFT / ITL 均值与 p90、完成 / 取消 / 错误、5 分钟窗口的最小–最大值。
- D：在跑、KV 占用、capacity / deferred、抢占、MTP 接受长度、按在跑数分档的每 token 耗时（`step_time_12n.py`）。
- P：在跑 / 排队、GPU、prompt 来源（GPU 命中 / store / 新计算）、新计算 tok/s。
- HiSparse（开档）：热缓冲命中率 = hits ÷ (hits + misses)、主机→显存 GB/s、主机池使用率、`pending_page_transfers`。
- 交接：NIXL 请求数、字节、失败；代理日志里 P 返回 → D 首块的时延。
- 瓶颈：沿用报告的 10 s 判定（P / D / 同受限 / 节奏）。

报告表格：开 / 关两档各一行，并列原生 TP8 4P4D MTP burst p256 的每对数值与 unified KV 单对 p64，注明代码、布局、交接方式不同。

## 8. 风险

1. HiSparse 的容量可能低于不开（见 §5），这时 burst 下 D 先满，开档吞吐会更低。
2. NIXL 补丁只在 Flash、TP4、无 MTP、eager 下验证过；MTP 草稿层、TP8、Pro、CUDA graph 都是第一次一起跑，冒烟不过先修。
3. 布局被迫改成 TP8 1P1D：TP8 P 只有约 0.77M token KV，原生同布局里 P 已饱和（P 排队合计 208、GPU 99%），D 侧的改善可能被 P 封顶；结论只适用于这个布局。
4. 交接方式不同：NIXL 下 D 在 P 返回后才接纳，原生 MooncakeConnector 是到达即预留。D 的 capacity 队列含义不同，不与原生直接比。
5. 修正④缺失可能在 D 抢占 + store 重载时停摆（§4.3 第 3 条）。
6. 主机池在 `/dev/shm`（494 GB）；按页预填较慢（256 GiB 约 80 s），D 启动多约 2 分钟。
7. 机器与 unified KV 实验共用，需要排期。
8. §4.2 的修正要改滑窗循环池的保存 / 加载，工作量未知；做不完就不开跑。改成两档都不带 store（偏离 unified KV 口径）只能由用户决定。

## 9. 执行记录

2026-11-09

- 代码与环境集中到 28.12.128.166：树 `/tmp/vllm_hisparse`；venv 从 113.85 拷到 `/dockerdata/.vllm_hisparse`（238 s），同步为树 + 补丁，导入与 CUDA 检查通过。
  113.85 的脚本、日志和改过的安装文件拷回 `hisparse_flash_1p1d_113.85/`，113.85 可以释放。
- store worker 的滑窗跳过并入树时发现两层问题（§4.2）：原判断让所有组都被跳过，Flash 各轮的 store 没起作用；改判断后单测仍有 `full_swa` 往返 7 项失败。
  需要正式修正，压测等 §4.2 验收通过再开始。
- `o_proj.py` 的二维 FP8 `wo_a` 改动去掉调试代码后单独存为 `hisparse_o_proj_fp8_flat_wo_a.patch`（HEAD 上 `git apply --check` 通过）。
