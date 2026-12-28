# DSv4 HiSparse：DeepSeek-V4-Pro 64 卡（8 机 TP8）4P4D / 5P3D，AgentX burst p128 / p256，D 开 / 关（计划）

状态：计划（2026-11-09）。代码：上游 PR [#53592](https://github.com/vllm-project/vllm/pull/53592) head `e75ab15c`
（未合入，基线为上游 main `d3a3230931`）+ 本地补丁 `pd_dsv4_run/hisparse_nixl_pd_fix.patch`（NIXL 配对、`wo_a` 识别，§9 修通）。
P→D 统一走 NIXL，开 / 关只在本计划内（同树、同传输）比较；`vllm_main_ab` + Mooncake 的 A8m / B8m 结果
（`PLAN_agentx_64card_burst_p256_p384.md` §10.5、§11.1）只作量级参考。前序：Flash 1P1D 单机验证见 §9。

## 0. 要回答的问题

1. TP8 下 D 开 HiSparse（C4A 卸到主机）能否缓解 D 的 KV 上限：现有 burst p256 的 A8m / B8m D KV 98%、抢占 609 / 555 次。
2. 开 / 关在 p128（D 未贴上限：A8m 57%、B8m 77%）与 p256（贴上限）下的吞吐、TTFT、ITL，D 在跑 / KV / capacity / 抢占；
   4P4D 与 5P3D 的排序是否因 HiSparse 改变。
3. 跨机 NIXL + HiSparse 能否稳定跑完 burst（0 交接失败、0 引擎错误）。

## 1. 原理与预期

- HiSparse 只卸 C4A（随上下文增长的 KV 里的大头），GPU 上留 indexer、SWA、压缩器状态与每请求的热缓冲；
  decode 的 top-k 行依次查常驻页、热缓冲，未命中从主机 pinned 内存经 PCIe 拷回。
- 收益只在 D 被 KV 卡住时出现。p256 的 D 需求约 15.3–17.7M token，对现有 D 池（每台约 2.51M）为 1.5–1.8×（4P4D）/ 2.0–2.4×（5P3D）；
  p128 D 未贴上限，预计开 / 关接近，开可能因主机读与额外 GPU 池略降。
- 冒烟时先量的两项：
  1. D 的实际容量。启动日志的并发上限按块数算，HiSparse 重新分组会让窗口类组（SWA、压缩器状态）的块需求变多
     （Flash 1P1D 静态上限 1.99× → 1.72×，实测并发未受限，§9）；以冒烟与 p256 时 D 的 KV 使用率、在跑数为准。
  2. 热缓冲命中率与主机→显存流量（Flash 1P1D 长 decode：约 89.5%，2,200 token 4.17 GB）。
- P→D 改为 NIXL：代理先发 P（`max_tokens=1`，取回 `kv_transfer_params`）再发 D，D 收完 KV 才 decode；
  Mooncake P2P 是 P、D 同时发、D 先预留 KV。TTFT 口径与现有基线不同。

## 2. 机器与布局

11-09 05:15 只读体检：8 台 H20-3e 141 GB、空闲（busy=0、vllm=0）、rdma=8，Pro 权重与数据集齐全，`scripts12n`、AIPerf、`.vllm_main` 已在
（128.166 无 `scripts12n`）；`/dockerdata/.vllm_hisparse` 只有 128.166 有。

| 链接 | 实例 | 主机 |
| --- | --- | --- |
| 1 | `8b1d89fea1a1a11b01a1a1d91bec0066` | 26.15（launcher）、25.88、128.37 |
| 2 | `8b1d81eba162a06c01a18e8fcf2a7d08` | 131.87 |
| 3 | `8b1d89cda162a63001a18d70a2327950` | 25.175 |
| 4 | `8b1d891ba134b07e01a138e745600a2a` | 25.81 |
| 5 | `8b1d89f7a0d297d901a10199829a46bf` | 128.166 |
| 6 | `8b1d8047a0d27a4401a0d28c5f0f003b` | 25.181 |

组 `S`：`GROUP_S_HOSTS` = 26.15、25.88、128.37、131.87、25.175、25.81、128.166、25.181（前 4 / 前 5 台为 P，沿用 A8m / B8m 的角色划分）。

| 布局 | P | D |
| --- | --- | --- |
| 4P4D（A8m） | 26.15（头：P₀ + 代理 + store + AIPerf）、25.88、128.37、131.87 | 25.175、25.81、128.166、25.181 |
| 5P3D（B8m） | 同上 + 25.175 | 25.81、128.166、25.181 |

- 头 26.15 可用内存 2,172 GB，store 池 1,800 GB 需约 2.1 TB（`store_12n.sh` 内存守卫 + `STORE_DROP_CACHES=1`）。
- D 上没有 store；HiSparse 主机池 256 GiB 放 `/dev/shm`（494 GB），每台只有一个 HiSparse 实例，没有两端同时 pin 的竞争。
- 6 个太极任务，先对 8 台 `trust_merge.sh`，头要能 ssh 到每台。

## 3. 代码与环境

- 源码 `/tmp/vllm_hisparse`（PR head + 补丁）。只改在已安装包里的两处先移入源码：`mooncake/store/worker.py` 跳过滑窗组
  （DSv4 HMA 下 store 注册必需）、`deepseek_v4/nvidia/ops/o_proj.py` 二维 FP8 `wo_a` 的 view；调试钩子不带。
  Pro 是官方格式（FP4 专家、FP8 `wo_a`），不需要 `expert_dtype` override。
- 分发到 8 台：venv `/dockerdata/.vllm_hisparse`（从 28.232.113.85 拷，再用源码覆盖改过的 `.py`）、新版 libstdc++
  （`/dockerdata/hisparse_run/lib`，系统版缺 `GLIBCXX_3.4.31`）、gcc-13 deb + gccshim（DeepGEMM 运行时 JIT；8 台都没有 gcc-13）、JIT 缓存目录。
- 兼容检查（PR 树上逐项确认存在 / 生效，不过则停下问用户）：
  `--attention-config {"backend":"FLASHMLA_SPARSE_DSV4"}`、`--moe-backend humming` 与 `VLLM_HUMMING_*`、MTP + HiSparse（文档写支持，未在 P/D 测过）、
  V2 runner、`--kv-cache-dtype fp8_ds_mla`、prefix retention（PR 树有 `--prefix-cache-retention-interval`，环境变量可能不认）、
  `VLLM_MOONCAKE_STORE_IGNORE_EAGLE`（main 补丁 ⑨；PR 树没有则 MTP 下 store 不命中，需移植）。

## 4. 脚本改动（`agentx_12node_20261103/`）

1. `scripts12n/start_main.sh`
   - `MAIN_PD_TRANSPORT=nixl`：P = `MultiConnector[MooncakeStore(kv_both), NixlConnector(kv_producer)]`，
     D = `MultiConnector[NixlConnector(kv_consumer), MooncakeStore(kv_consumer)]`；`MAIN_D_HISPARSE=1` 时 D 再加
     `HiSparseConnector({"host_pool_gib": ${MAIN_D_HISPARSE_GIB:-256}})`。
   - NIXL 环境：`UCX_NET_DEVICES`（8 个 `mlx5_bond_*`）、`VLLM_NIXL_SIDE_CHANNEL_HOST=$MY_IP`、固定 side channel 端口。
   - PR 树：`MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python`、`MAIN_TREE=/dockerdata/.vllm_hisparse/lib/python3.12/site-packages`、
     `LD_LIBRARY_PATH`、gccshim 进 `PATH`、`DG_JIT_CACHE_DIR`。
2. `scripts12n/mc_proxy.py`：`--pd-protocol nixl`（P 先行取 `kv_transfer_params`，再发 D）；保留 session 粘性路由、`least_loaded` decode 路由、
   `X-PD-Route` 与请求日志字段（`analyze_12n.py` 依赖）。
3. `run_case_12n.py`：组 `S`；把 transport / HiSparse 开关传给 `start_main.sh`；冒烟“三项检查”里依赖 Mooncake bootstrap 的部分换成 NIXL 等价项。
4. `common12n.env` 加 `GROUP_S_HOSTS`；`launch_main_formal.sh`、`collect_main.sh`、`status12n.sh` 的 `HEADS` 加 `[S]=28.12.26.15`。
5. 采集：D 的 `/metrics` 加 `vllm:hisparse_*`（热缓冲命中 / 未命中、主机→显存字节、主机池使用率）；交接统计从 Mooncake 日志改为 NIXL 指标。
6. 同步到 8 台，核对 `start_main.sh`、`mc_proxy.py`、`run_case_12n.py`、`store_12n.sh`、`kv_sampler_12n.py`、`common12n.env` 的 md5。

## 5. 实验矩阵与命令

8 档，同并发相邻、开 / 关相邻：p128 的 A8m 关 → A8m 开 → B8m 关 → B8m 开，再同顺序 p256。每档 `<p>:2700`、统计第 15–45 min。
共同配置沿用 A8m / B8m（MTP k=2、Humming D、D 批 2048、retention 2048、store 1,800 GB、burst 同步起跑），另加 `MAIN_PD_TRANSPORT=nixl`；
开档加 `MAIN_D_HISPARSE=1`。标签 `A8m_4p4d_nx_b` / `A8m_4p4d_hs_b` / `B8m_5p3d_nx_b` / `B8m_5p3d_hs_b`，运行目录 `runs12n/main_formal/burst45_hs_S`。

```bash
C=MAIN_TREE=/dockerdata/.vllm_hisparse/lib/python3.12/site-packages,MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python,MAIN_PD_TRANSPORT=nixl,MAIN_RUNNER_V2=1,MAIN_SPEC_METHOD=mtp,MAIN_SPEC_K=2,MAIN_D_MOE=humming,MAIN_D_MAX_BATCHED_TOKENS=2048,MAIN_RETENTION=2048,AGX_STORE_POOL=1800GB,AGX_BURST_PHASE_STARTS=1,STORE_DROP_CACHES=1
H=$C,MAIN_D_HISPARSE=1
S=""; for p in 128 256; do S="$S;A8m A8m_4p4d_nx_b $C $p:2700;A8m A8m_4p4d_hs_b $H $p:2700;B8m B8m_5p3d_nx_b $C $p:2700;B8m B8m_5p3d_hs_b $H $p:2700"; done
RUN_NAME=burst45_hs_S R1_SPEC="${S#;}" bash setup/launch_main_formal.sh S
```

## 6. 准备与冒烟（约 3–4 h）

1. `trust_merge.sh` 8 台；开跑前再体检一次（`busy>0` 或 `vllm>0` 先停下告诉用户）。
2. §3 源码整理 → 分发 venv、库、gcc-13 → 每台 import 校验（`vllm`、`nixl`、`mooncake`、DeepGEMM `_C`）。
3. §3 兼容检查；§4 脚本改动并同步。
4. 冒烟：4P4D 开（`SMOKE_CASE=16:180` + burst，4 条跨机 P→D 覆盖 8 台），再 4P4D 关（`16:0` 只检查）。判据：
   每条 P→D 三项检查过、每个 P 的 store 命中、0 交接 / 传输失败、D 接受长度约 2.2；记下 D 的 KV token 容量与两条并发上限行（开 / 关）；
   开档 `vllm:hisparse_host_to_device_bytes_total` > 0；同一贪心 prompt 开 / 关输出一致。
5. 每档整组重启（只重启 D 会让 P 残留旧 UCX 端点，§9）。

## 7. 运行、监控、判据与产出

- 监控：`setup/monitor_burst.sh`（60 s）：case 状态、AIPerf 阶段行、代理里的 P / D 失败、D 在跑 / capacity / deferred / KV / 抢占、P 排队 / KV；
  开档加热缓冲命中率与主机→显存流量。
- 收集：`WINDOW_SKIP=900 bash setup/collect_main.sh main_formal burst45_hs_S`。每档指标同 64 卡计划 §7，另加 HiSparse 指标。
- 判据：同档开 / 关的吞吐差超出约 ±2% 的单次波动才算差异；p256 开档 D 的抢占与 capacity 等待是否明显下降；平稳性看 6 个 5 min 窗口是否在均值 ±5% 内。
- 产出：本文件执行记录（§10）+ HTML 报告（开 / 关 × 布局 × 并发）。

## 8. 时间估算与风险

| 阶段 | 耗时 |
| --- | --- |
| 准备与冒烟 | 3–4 h |
| 正式：p128 每档约 1.45 h（warmup 约 20 min），p256 每档约 1.8 h（warmup 34–41 min，按 Mooncake 实测） | 约 13 h |
| 汇总 | 约 1 h |

1. 跨机 NIXL + HiSparse 未测过（§9 只在单机内跑通）；主机导入经 D 侧 GPU 暂存池再写主机，跨机 RDMA 下的带宽与稳定性未知。
2. MTP、Humming、V2 runner、store 与 HiSparse 在 PR 树上的组合未经 P/D 验证。兼容检查不过则停下问用户（备选：开 / 关同时去掉 MTP 或 Humming）。
3. NIXL 串行 P→D：P 的 KV 要等 D 拉完才释放，p256 下 P 侧 KV 压力与 Mooncake 不同，可能出现 P 停摆。
4. HiSparse 的常驻 / 热缓冲池占 D 的 GPU 显存；若开档实际容量不升反降，照常跑完并记录。
5. 6 个太极任务：任一实例重启则登录信息失效、需重新引导；不替用户启动或重启任务。
6. 每档只跑一次（吞吐单次波动约 ±2%）。

## 9. 前序：Flash 1P1D 单机验证（2026-11-08，28.232.113.85）

### 9.0 原计划：DSv4-Flash 8 卡 1P1D（TP4 + TP4）+ Mooncake store

#### 1. 要点

- HiSparse 只把 DSv4 的 C4 压缩 KV 放进主机池，GPU 上留每个请求的热缓冲；只在 D 上开（P 开了 prefill 会变慢）。
- P→D 用 NIXL：PR 里 NIXL 和 Mooncake store 都处理了 HiSparse 的主机常驻缓存组；Mooncake P2P（`MooncakeConnector`）
  注册 KV 时按 GPU 块数算区间，没有处理，本计划不用它。

#### 2. 机器与环境（约 2–3 h，编译与拷权重并行）

- 28.232.113.85（实例 `8b1d89cea1b06b2e01a1b836fd210aa3`，已引导 36022）：单机 8×H20 96 GB，驱动 535.247.01 + 580.95.05（CUDA 13.0），
  内存 2.2 TB；离线，只通腾讯 PyPI 镜像（`mirrors.tencent.com/pypi/simple`）。
- 在工作区机器上编 vLLM wheel（PR 源码 `/tmp/vllm_hisparse`，torch 2.14.0，`TORCH_CUDA_ARCH_LIST=9.0`；编译要从 GitHub 拉第三方源码，新机器拉不到），
  拷到新机器的 `/dockerdata/vllm_hisparse`。
- 新机器建 `/dockerdata/.vllm_hisparse`（uv，Python 3.12），从镜像装 torch 2.14.0、nixl 1.5.2、`mooncake-transfer-engine-cuda13`，再装 wheel。
- 从 25.181 拷 Flash 权重（274 GB）、tokenizer、AgentX 数据集、AIPerf venv（先 `trust_merge.sh`；跨网段往返约 37 ms，用多路并行流）。

#### 3. 配置

P = GPU 0–3、D = GPU 4–7，均 TP4，`--kv-cache-dtype fp8 --block-size 256`；store 为本机 `mooncake_master` + pool owner（400 GB），
不设 `store_tp_size`；代理用上游 `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`。

| 实例 | `MultiConnector` 的子连接器 |
| --- | --- |
| P | `MooncakeStoreConnector`（kv_both）、`NixlConnector`（kv_producer） |
| D（关） | `NixlConnector`（kv_consumer）、`MooncakeStoreConnector`（kv_consumer） |
| D（开） | 同上 + `HiSparseConnector`（`{"host_pool_gib": 256}`） |

96 GB 卡上 TP4 每卡约 68.5 GB 权重，KV 余量小；启动后按两边的 KV token 数定 `--max-model-len` 与 P 的 token 预算。

#### 4. 能否跑起来、输出是否正常（D 开 / 关各一次，约 30 min）

起 P、D、store、代理后，发几条贪心请求：

1. 短问答 2–3 条；
2. 一条约 64K 的长 prompt，问其中的具体内容（D 开时确认 HiSparse 日志里有主机读）；
3. 同一前缀再发一次，看 P 的 store 命中。

判据：启动与请求 0 报错；D 开 / 关的回答一致或同样正确。没问题直接进性能；有问题先看 D 去掉 HiSparse 能否正常，再定位。

#### 5. 性能（D 开 / 关同参数各一次，约 3 h；未执行，由本计划 §0–§8 取代）

1. 容量：经代理跑 `vllm bench serve` random 32k/1k，并发 256，看 D 最大在跑、吞吐、TPOT。
2. AgentX：`inferencex-agentx-mvp`，burst 模式 45 min、统计第 15–45 min，并发按第 1 项里 D 开始受显存限制的点定（预计 32 或 64）。
3. 记录：D 在跑 / KV / capacity 等待 / 抢占、HiSparse 热缓冲命中率与主机→GPU 流量、ITL、TTFT、吞吐。

#### 6. 风险

1. PR 未合入，上游没有 P/D + HiSparse 的端到端测试。
2. 非 HiSparse 的 P 写入 store 的数据，HiSparse D 读回是否一致：只有 D 抢占后重载时才会用到，性能测试里出现抢占时顺带看输出。
3. 96 GB 卡显存紧，P 可能要收紧上下文长度或 token 预算。
4. 新机器离线：运行时要在线下载的东西都要提前在本地准备好。

### 9.1 执行记录（文中 §1–§7 指 9.0 的原计划小节与本节）

#### 2026-11-08：环境（§2 完成）

- wheel：本机编译 `vllm-0.1.dev1+ge75ab15c5`，需要 GCC ≥ 13（DeepGEMM/DeepSelect 用 C++20 `<format>`；PPA 装 gcc-13）和 `libdw-dev`。
- 新机器：`/dockerdata/.vllm_hisparse`（torch 2.14.0+cu130、nixl 1.5.2、mooncake-transfer-engine-cuda13 0.3.14 + wheel）。
  系统 libstdc++ 缺 `GLIBCXX_3.4.31`，DeepGEMM `.so` 加载失败：新版放 `/dockerdata/hisparse_run/lib` 走 `LD_LIBRARY_PATH`；
  DeepGEMM 运行时 JIT 也要 gcc-13，离线装 deb，`/dockerdata/hisparse_run/gccshim` 放进 `PATH`。
- 权重 274 GB 经 16 路并行 tar 从 25.181 拷到 `/dockerdata/.cache/huggingface/hub`（约 850 MB/s，逐个 blob 校验大小）；
  AgentX 数据集、aiperf-venv（`/dockerdata/aiperf-venv`）同时拷好。
- 脚本：`/dockerdata/hisparse_run/{store.sh,launch_pd.sh,smoke.py,hf_overrides.json}`。owner 挂 400 GB 段约 97 s，`store.sh` 等待已调到 180 s。

#### 与 §3 不同的启动参数

| 参数 | 原因 |
| --- | --- |
| 去掉 `--dynamic-sparse-token-budget` | 本树没有 |
| `--hf-overrides '{"expert_dtype":"fp8"}'` | sgl-project Flash-FP8 的专家是 FP8 块量化，config 里没有 `expert_dtype`（默认按 fp4 解析会形状不符）；工作区旧脚本同样带此参数 |
| `wo_a` 不量化：移植工作区分支的 `_checkpoint_wo_a_dtype` / `wo_a_is_fp8` 到 `deepseek_v41/quant_config.py`（读 safetensors 头，BF16 则 `UnquantizedLinearMethod`） | 这份权重的 `wo_a.weight` 是 BF16，索引里列了 44 个分片中不存在的 `wo_a.scale`。最初用 `ignored_layers` 临时绕过 |
| `--moe-backend deep_gemm` | triton / humming / marlin / flashinfer_cutlass 均失败 |
| 不设 `VLLM_KV_CACHE_LAYOUT` | `HND` 被拒，backend 自选 `BLHNC` |

`wo_a` 按 FP8 建层时 scale 停在初始化值 `-FLT_MAX`，第 0 层 `wo_b` 出 NaN，输出为空——这是早期“能跑但输出为空”的根因。
这两项都是主线 DSv4 加载器与这份第三方权重的兼容问题，与 HiSparse 无关（都在 HiSparse 关的基线上先出现）。

移植注意：CUDA / ROCm 上注册为 `deepseek_v4_fp8` 的是 `deepseek_v41/quant_config.py` 里的类（与 `deepseek_v4/` 的同名类是两份独立定义），改在后者不生效。
移植时把“读不到 checkpoint”从原补丁的“不量化”改为沿用 FP8 默认，避免官方权重以 HF 仓库名加载时被误判。
单测 `tests/quantization/test_fp8.py::test_deepseek_v4_keeps_a_bf16_wo_a_unquantized`（BF16 / F8_E4M3 / 无 checkpoint）。
实测：P、D 日志 `wo_a checkpoint dtype BF16: unquantized`，smoke 输出与用 `ignored_layers` 时一致。

#### 对已安装包的本地改动（未改 PR 源码）

1. `mooncake/store/worker.py::register_kv_caches`：跳过含 sliding window 的组。SWA 环形池单独定容（14165 块），
   按全局块数（15186）展开时 `group_kernel_blocks` 断言失败；这部分 KV 由 NIXL 传。
2. `deepseek_v4/nvidia/ops/o_proj.py`：FP8 `wo_a` 为二维时 view 成分组三维（单测相对误差 3.7%）。改用 BF16 `wo_a` 后不再走这条分支。
3. 调试打印 / NaN 钩子，只在 `VLLM_DEBUG_NAN=1` / `VLLM_DEBUG_GKB=1` 时生效。

#### §4 D 关：通过

| 项 | 结果 |
| --- | --- |
| 短问答 3 条（chat 接口） | 全对（Paris / Jupiter / 5），先 `<think>` 后答 |
| 57,445 token needle | 命中 `CRIMSON-4471`，33.1 s |
| 同 prompt 再发 | 命中，26.4 s；P 前缀缓存命中率 49.9%；回答与第一次前缀一致但不逐字相同（142 / 143 token） |
| D KV 容量 | 130,580 token，64K 下 1.99x |

#### §4 D 开：失败（NIXL 握手）

- 启动正常：主机池 255.5 GiB（349,525 块），GPU indexer/resident/hot 共享池 13.6 GiB；
  通用并发 1.72x、HiSparse 稳态并发 1.73x（64K），均低于 D 关的 1.99x。
- 第一条请求 D 返回 500：`KV cache sizes must match between P and D when replicated (region 0: local=224640, remote=37440, bsr=1)`。
  D 的 region 0 是 6 个层页打包的一整行，P 的是单个层页。`_expand_remote_packed_rows` 只处理“对端打包行、本端逐层注册（LB*）”，
  而 DSv4 backend 只接受 `BLHNC`/`BLNHC`，HiSparse D 因此也注册成打包行。强制 `BLHNC` 与不设布局结果相同。
- 结论：D 去掉 HiSparse 正常，故障在 HiSparse decoder 与非 HiSparse P 之间的 NIXL region 配对，属 PR 在本配置下的不兼容。§5 未开始。

#### 绕过尝试（均不可行）

| 尝试 | 结果 |
| --- | --- |
| 只给 D 设 `VLLM_KV_CACHE_LAYOUT=LBHNC`（走 NIXL 为“HiSparse decoder on LB*”写的配对路径） | D 启动即拒：`valid layouts: ['BLHNC', 'BLNHC']`，DSv4 + HiSparse 选不到 LB* |
| P 也开 HiSparse（两端打包布局一致） | 握手不再报尺寸不符，但 D 报 `NIXL pull does not yet support a mixed-memory producer`；push 模式同样 `does not support mixed-memory KV caches` |

P 也开 HiSparse 时顺带遇到的两个部署问题：

- 每个实例把主机池放在 `/dev/shm` 的 mmap（约池大小的 1.07 倍），本机 `/dev/shm` 只有 494 GB，两个 256 GiB 池放不下，第二个实例预填页面时被杀；P 改 128 GiB 解决。
- 两端同时 `cudaHostRegister` 大池时 D 偶发失败（未知错误码）；单独复现 256 GiB pin 成功（填页 79 s、注册 7.7 s），错开启动后正常。
  内核 5.4 不支持 `MADV_POPULATE_WRITE`，主机池按页预填，启动多约 1 分钟。

结论：PR `e75ab15c` 原样不可用——D 单开时 region 布局对不上，P 也开时 NIXL 不支持混合内存生产者。D 单开的路径已在下文“修 NIXL”中修通。
要跑通需改 NIXL 握手，让本端打包行（BL*）的 HiSparse decoder 也能与对端行配对，或支持混合内存生产者。

#### 单实例（不做 P/D、不接 store）HiSparse 开 / 关对比

脚本 `launch_single.sh`、`smoke_pressure.py`；GPU 0–3 关（:8310）、GPU 4–7 开（:8300，`host_pool_gib=256`），同时运行。

| 测试 | 关 | 开 |
| --- | --- | --- |
| 64K：短问答 3 条 | 全对 | 全对，与关逐字一致 |
| 64K：57K needle + 重发 | 命中 / 命中 | 命中 / 命中 |
| 64K：4 条不同 54K needle 并发 + 重发 #0 | 3/4（#2 在 256 token 截断未作答）、重发命中 | 同左（同一条截断） |
| 256K：190K needle + 重发 | 命中 / 命中，62.3 s / 28.0 s | 命中 / 命中，61.3 s / 28.6 s |
| 容量（64K） | 130,561 token，1.99x | 113,038 token，稳态 1.73x |
| 容量（256K） | 444,787 token，1.70x | 326,337 token，稳态 1.25x |

- 全程 0 报错、0 NaN、0 抢占；HiSparse 开的输出正确性与关一致。
- 但 `vllm:hisparse_host_to_device_bytes_total`、`hisparse_cache_{hits,misses}_total`、`hisparse_host_cache_usage_perc` 全部为 0：主机层一次都没用到。
  190K token 的 C4 只有几百 MB，远小于 13.6 GiB 的 GPU 常驻池；并发上限由未卸载的 SWA / indexer / 热缓冲组决定，HiSparse 开反而少约 15–25%。
- 要验证主机读，需人为压小 GPU 常驻池（如 `--num-gpu-blocks-override`，PR 的 e2e 测试即如此），或用 C4 占主导的更长上下文 / 更大并发。
  （补记：HiSparse 每 2000 个 worker step 才采样一次热缓冲统计，上面几组测试步数不够，0 不能证明没有主机读。）

#### 修 NIXL：1P1D（D 开 HiSparse、P 不开）跑通

补丁：`pd_dsv4_run/hisparse_nixl_pd_fix.patch`（对 PR 树 `e75ab15c`；NIXL 3 个源文件 + `wo_a` 识别 1 个源文件 + 3 个测试文件）。

根因（D 端 debug 打印确认）：

| | P（不开） | D（开） |
| --- | --- | --- |
| 注册 | 1 个 region：整行 1,002,240 B，打包 167 层，公布逐层偏移 | GPU 1 个整行 224,640 B（另一组 146 层，未公布偏移）+ 21 个主机 C4 层 |
| 传输组 | 5 组 | 19 组（SWA、压缩器被拆开，C4 移到主机） |

1. D 不公布逐层偏移 → 本端把 P 的行展开成逐层，但 GPU 层仍整行注册 → `region 0: local=224640, remote=37440`。
   改：HiSparse decoder 的打包 GPU 层按层注册（spec 对齐槽位、行跨度）。
2. C4 主机块按真实数据紧凑存放（37,376 B），P 的槽位按 576 B 对齐（37,440 B，数据在前）。
   改：pull 端把配到主机 region 的对端页长截到本端块长。
3. 167 层两端组号全不同，原“按 region 读”的回退要求两端 region 逐位置相同 → `Different NIXL cache-group layouts need the same KV regions`。
   改：配对记录每层的对端组号，新增“按配对读”（各取该层所在组的块，逐对尾部对齐裁剪）。
   初版沿用 `cdiv(num_tokens, 256)` 算块数会少读 SWA（块 64）末块并清零 → 短问答开头错乱；改为与组号一致时的正常路径同样的尾部裁剪后正常。
4. 只重启 D 时 P 残留旧 UCX 端点 → `NIXL_ERR_REMOTE_DISCONNECT` / `Remote I/O error`；P、D 一起重启即无。

最终验证（P、D 同时用最终代码重启）：

| 测试 | 结果 |
| --- | --- |
| 短问答 3 条 | 与 D 关的 P/D 基线逐字一致 |
| 57K needle + 重发 | 命中 / 命中 |
| 4 条不同 54K needle 并发 + 重发 #0 | 4/4 命中，重发命中 |
| 54.6K needle + 强制 decode 2200 token | 命中；热缓冲命中 6068 万 / 未命中 714 万（约 89.5%），主机→显存 4.17 GB |
| 错误 | D 0、P UCX 0 |

单测（目标机，离线补了 opt-125m / opt-350m / Qwen3-0.6B 配置）：NIXL / push / MultiConnector / HiSparse connector / HMA / desc geometry 共 731 个，
721 过；10 个失败与原版 PR 代码相同（9 个 + 拿不到 gated 的 gemma-3-1b-it 配置 1 个）。新增 5 个用例在原版全失败、修复后全过。
中途一个回归（push 测试桩缺 `_mixed_mem_types`）已通过把截断逻辑移到 pull worker（基类留空钩子）解决。

已安装包里仍有的本地改动：`o_proj.py`（FP8 `wo_a` view，BF16 下不触发；`VLLM_DEBUG_NAN` 打印）、
`mooncake/store/worker.py`（跳过滑窗组；`VLLM_DEBUG_GKB` 打印）、`gpu/model_runner.py`（`VLLM_DEBUG_NAN` 钩子），调试项均默认关闭。

## 10. 执行记录（本计划）

### 2026-11-09 05:30–05:42：§6.1–§6.3 准备

- 体检：8 台 busy=0、vllm=0、RDMA 8 口，`/dev/shm` 494 GB，可用内存 2.1–2.2 TB（25.175 为 1.48 TB，页缓存回收不掉，够 HiSparse 池用）。
  128.166（即工作区机器）上有别人的本机 Mooncake store（127.0.0.1:50051/50052，67 GB）和两个 scheduler 单测 pytest（每个约 0.75 GiB 显存），均未动；
  pytest 显存低于 `run_case_12n.py` 的 2 GiB 空闲阈值。8 台 `trust_merge` 完成，头 26.15 可 ssh 每台。
- 28.232.113.85 已不可达（36022 / 36000 均拒绝连接，实例已不在）。所需物件都已在本地：store 滑窗组修正已在 `/tmp/vllm_hisparse`，
  libstdc++ / gccshim / 已改的安装文件存于 `pd_dsv4_run/hisparse_flash_1p1d_113.85/`。
- §3 源码：`o_proj.py` 只移入“`wo_a` 为二维时 view 成分组三维”（DeepGEMM 线性 kernel 处理 `is_bmm` 时不触发；28.232 上改 scale 取法与调试打印不带）。
  补丁 `hisparse_nixl_pd_fix.patch` 更新为 9 个文件（NIXL 3、store worker、`wo_a` 识别、`o_proj`、3 个测试）。
- 分发：venv 从工作区（已覆盖补丁）拷到另 7 台（每台约 30 s）；系统 Python 同为 3.12.13。gcc-13 deb 照 28.232 的一套 `dpkg -i`，
  另补 libcc1-0 / libitm1 / libatomic1 / libasan8 / libtsan2 / libhwasan0 / liblsan0 / libubsan1 / libquadmath0 / gcc-16-base，
  `dpkg --configure -a` 后 8 台 `dpkg --audit` 为空（不留半装包）；系统 libstdc++ 随之升到新版。8 台 import（torch 2.14.0+cu130、vLLM、nixl、mooncake、DeepGEMM `_C`）全过。
- §3 兼容检查（静态）：`FLASHMLA_SPARSE_DSV4`、`--moe-backend humming`、`VLLM_HUMMING_INPUT_QUANT_CONFIG`、`fp8_ds_mla`、`VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER` 都在。差异：
  `VLLM_HUMMING_MOE_GEMM_TYPE` 只认 `indexed|grouped|auto`（原 `1` 改 `indexed`）；retention 无环境变量，只有 `--prefix-cache-retention-interval`；
  HiSparse 只支持 V2 runner（V1 列为不支持），两档都 `VLLM_USE_V2_MODEL_RUNNER=1`；配置只拒 `cudagraph_mode=FULL`，`FULL_DECODE_ONLY` 能过；
  没有修正 ⑨，store 走上游的 EAGLE lookahead 哈希，命中待冒烟确认。NIXL 的 P 端 KV 用租约（`kv_lease_duration` 30 s），D 从收到请求起续约，D 排队期间不会过期。
- §4 脚本（`agentx_12node_20261103/`）：
  - `start_main.sh`：`MAIN_PD_TRANSPORT=nixl`（UCX 8 口 RoCE、GID 3、side channel = `INST_SIDE_PORT`）、`MAIN_D_HISPARSE` / `MAIN_D_HISPARSE_GIB`、
    `MAIN_HS_RUNTIME`（libstdc++、gccshim、DeepGEMM JIT 缓存）、`MAIN_RETENTION_CLI`、`MAIN_HUMMING_GEMM_TYPE`；默认值保持原行为。
  - `mc_proxy.py --pd-protocol nixl`：P 先行（`max_tokens=1`）取回 `kv_transfer_params` 再发 D；P、D 仍在到达时路由（D 的在途字节含 prefill 中的请求，避免同批请求挤到一台 D）；
    P 失败返回 502 并记 `Prefill request … failed`。`run_case_12n.py` 按 `MAIN_PD_TRANSPORT` 传协议、加组 `S`。
  - 采集：`kv_sampler_12n.py` 加 `vllm:hisparse_*` 四项；`analyze_12n.py` 每实例加 `hisparse`（命中率、主机→显存 GB/s、主机池使用率）与 `nixl`（传输、GB、失败、过期），
    交接计数加 NIXL 失败 / 过期；`monitor_burst.sh` 加命中率与主机→显存累计；`common12n.env` 加 `GROUP_S_HOSTS`，各 setup 脚本 `HEADS` 加 `[S]=28.12.26.15`。
  - store、代理、冒烟钩子也跑在 PR venv（覆盖 `MAIN_VLLM_PYTHON`）：头上 `.vllm_main` 的 mooncake 是 0.3.13.post1，PR venv 是 0.3.14，避免服务端与客户端版本不一。
  - `scripts12n/` 同步到 8 台、`setup/` 同步到头，md5 一致。

### 2026-11-09 05:42：§6.4 冒烟（4P4D 开）

`runs12n/hs_smoke/on_S`，`SMOKE_CASE=16:180`，环境：
`MAIN_TREE=/dockerdata/.vllm_hisparse/lib/python3.12/site-packages MAIN_PYTHON=MAIN_VLLM_PYTHON=/dockerdata/.vllm_hisparse/bin/python MAIN_HS_RUNTIME=/dockerdata/hisparse_run
MAIN_PD_TRANSPORT=nixl MAIN_RUNNER_V2=1 MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2 MAIN_D_MOE=humming MAIN_HUMMING_GEMM_TYPE=indexed MAIN_D_MAX_BATCHED_TOKENS=2048
MAIN_RETENTION=2048 MAIN_RETENTION_CLI=1 AGX_STORE_POOL=1800GB AGX_BURST_PHASE_STARTS=1 STORE_DROP_CACHES=1 MAIN_D_HISPARSE=1`。

启动日志确认：两端 V2 runner；D 的 MoE 为 `HummingIndexedExperts`（indexed GEMM）；FP8 线性层为 `DeepGemmFp8BlockScaledMMKernel`（处理 `wo_a` 的 `is_bmm`，`o_proj` 的 view 不触发）；
D 热缓冲 `top_k=1024, device_buffer_size=4096`（Pro 的 top-k 1024，MTP 3 个 query 的并集 + LRU 余量），主机池 255.8 GiB（244,922 块）+ GPU 共享 indexer / 常驻 / 热缓冲池 23.2 GiB；
D 每卡权重 105.12 GiB、KV 23.21 GiB（原生 D 23.61 GiB）。P 未指定 MoE 后端时本树默认 `HummingGroupedExperts`（W4A16），开 / 关两档相同。

**第一次失败（06:00）**，两个独立问题：

1. P1–P3 启动断言 `group_kernel_blocks: cache.shape[0] % num_blocks == 0`（store worker 注册 KV）。本树默认开可扩展 KV cache：profiling 后扩到 11,737 块并重建 connector，
   connector 拿到的 `kv_cache_config.num_blocks` 是扩展后的值，store worker 却用 `cache_config.num_gpu_blocks`（仍是扩展前的值）。
   改：store worker 用 `self._kv_cache_config.num_blocks`（补丁更新）。另：28.232 上安装目录那版“有 `sliding_window` 属性就跳过”会把所有 MLA 组都跳过
   （`FullAttentionSpec.sliding_window` 默认 `None`），即 store 实际什么都没注册；源码里 `is not None` 的写法是对的，store worker 的组本就只取 `prefix_cacheable_groups`（环形缓冲组已排除）。
2. d3（25.181）的一个 TP rank `cudaHostRegister failed`：内核 `page allocation failure: order:10`，栈在 NVIDIA 驱动 `os_lock_user_pages`。
   每个 TP rank 都注册整个 275 GB 共享池，驱动按 4 MiB 连续块分配页指针数组；25.181 页缓存 1.5 TB、Normal 区 order-10 空闲块 0 / 8 个（25.175 为 3.2 万 / 12 万）。
   `echo 1 > /proc/sys/vm/compact_memory` 用 287 s，之后 order-10 空闲块 5.4 万 / 4.4 万。改：`start_main.sh` 在 HiSparse D 启动前做一次内存规整。
   28.232 上“两端同时 pin 偶发失败（未知错误码）”应是同一原因。

**第二次（`on_S2`，06:03–06:28）**：8 个实例全部起来（D 内存规整 25–200 s；d3 首次 DeepGEMM 预热 658 个 kernel 约 11 min，之后用缓存），4 条 P→D handshake 通过。
- 容量：P 每台 399,271 token（262K 并发 1.52x；每卡 KV 15.70 GiB，原生 16.30 GiB，token 数为本树口径）；D（开）通用并发 7.63x、HiSparse 稳态 7.67x（262K）。
- P0 三项检查：短问答“巴黎”、9K 回忆两次“棕色”、21.9K 回忆“灰色”，答案全对（NIXL 交接 + HiSparse D + MTP 正确）；**store 命中 0 / 21,900** → 钩子失败、AgentX 未跑。
  P 日志 `batch_put failed … codes={-600}`（`INVALID_PARAMS`），每批约 3/4 的 key 失败。
- 根因：store worker 注册时跳过了滑窗组，但它们仍在 store 的组表里（`prefix_cacheable_groups`），保存时照样生成 key、地址未注册即被拒；
  DSv4 前缀命中要所有组都命中（含 SWA），于是 0 命中。本树显存上所有 KV 组共用一个全局块池（`KVCacheConfig.num_blocks_of`：非主机组都是 `num_blocks`），
  并没有单独定容的 SWA 池，28.232 上“SWA 环形池 14165 块 vs 全局 15186 块”应是同一个扩展前块数未更新的问题被误判。
  改：撤掉跳过滑窗组的三处改动，store worker 只保留 `num_blocks` 改用 `self._kv_cache_config.num_blocks`（补丁更新、8 台已部署）。

**第三次（`on3_S`，06:29–06:58）：4P4D 开通过。**
- 启动：P1–P3 注册 SWA 组不再报断言（证实没有单独的 SWA 池），`batch_put` 失败 0。
- 三项检查（4 条 P→D 各一遍）：全部通过，答案“巴黎 / 棕色 / 棕色 / 灰色”；store 命中 21,760 / 21,900（原生 21,760 / 21,821）——无修正 ⑨ 时 MTP 下 store 照常命中。
- AgentX 16 并发 180 s（burst 起步）：138 条完成、0 错误、0 取消；窗口输出 453 tok/s，TTFT 均值 8.93 s，ITL 7.9 ms；
  NIXL 交接与过期计数全 0（每台 D 270–351 次、35–44 GB）；D 接受长度 2.29–2.41；
  HiSparse 热缓冲命中率 93.7–95.5%、主机→显存 0.6–1.0 GB/s，主机池使用率 ≤0.7%；16 并发下 D 平均在跑约 1、KV ≤5%，P 的 KV 峰值 74–96%。
- 已知：P 每卡 KV 16.59 GiB；D（开）23.21 GiB，并发 7.63x（262K）。

**4P4D 关（`off_S`，`16:0`，06:59–07:27）：通过。** 4 个钩子 `FAILURES: []`。D（关）每台 1,512,012 token、KV 23.74 GiB、262K 并发 5.77x。

| D 容量（262K 并发上限） | 关 | 开 |
| --- | --- | --- |
| 每卡 KV 显存 | 23.74 GiB | 23.21 GiB（另有主机池 255.8 GiB） |
| 通用并发上限 | 5.77x | 7.63x（HiSparse 稳态 7.67x） |

与 Flash TP4（开后 1.99x → 1.73x）相反，Pro TP8 开 HiSparse 后 D 静态并发上限 +32%（C4 在 Pro 的 GPU KV 中占比更大，卸到主机腾出的显存多于热缓冲开销）。

### 2026-11-09 07:28：§5 正式 8 档开始

`RUN_NAME=burst45_hs_S`（`runs12n/main_formal/burst45_hs_S`），环境 = §5 的 `C` 加 `MAIN_VLLM_PYTHON`、`MAIN_HS_RUNTIME=/dockerdata/hisparse_run`、
`MAIN_HUMMING_GEMM_TYPE=indexed`、`MAIN_RETENTION_CLI=1`；开档再加 `MAIN_D_HISPARSE=1`。顺序：p128 A8m 关 → A8m 开 → B8m 关 → B8m 开，再 p256 同序。
监控：`setup/monitor_burst.sh main_formal burst45_hs_S 8` → `/root/.ukv12/monitor_burst45_hs_S.log`。

**第一档（A8m 关 p128）作废：P 端调度死锁。** 07:52 进入窗口后 P 严重排队（每个 P 在跑 1、排队 24–33、多数等容量，KV 57–99%；D 在跑 2–7、KV 5–20%）。
交接本身很快：D 首块在 P 返回后 0.39 s（中位，p90 0.72 s），NIXL 单次 0.03 s、约 600 MB、约 19 GB/s；请求在 P 上停留均值 196 s（中位 77 s、p90 631 s）。
P3 自 07:56:41、P0 自 08:07:24 起不再前进：在跑 0、排队 25–29，其中 17–25 个 store 加载已完成（`KV fetch: … completed waiting`），KV 72–93%。
这些请求各持有已加载前缀的块、又要按完整输入（`scheduler_reserve_full_isl`，本树与原生树默认都开）预留其余部分，互相等块——正是原生修正 ④ 处理的停摆。
本树已含修正 ③（#49675），并已有“持 KV 的等待请求优先”（`kv_holding_waiting`）与异步加载入场预留，但仍会停摆。
- 改：移植修正 ④ 的停摆兜底（`_maybe_free_stalled_kv_holder`）：本步无 token 且无在跑请求时，持续 `VLLM_SCHED_STALL_EVICT_S`（默认 10 s）后
  释放持块最多的等待请求（含加载完成的 `WAITING_FOR_REMOTE_KVS`），清 `kv_fetch` 阶段、移出 `kv_holding_waiting` / `deferred_waiting`，作为新请求放回 `waiting` 重新查前缀。
  修正 ④ 的“队首阻塞”部分不移植（本树的 `kv_holding_waiting` 已覆盖）。单测 `test_stall_frees_largest_waiting_kv_holder`；`test_scheduler.py` + `test_async_scheduler.py` 306 个全过。补丁 11 个文件，8 台已部署。
- 另记：本树 P / D 的 token 容量约为原生的一半到六成（D 关 1.51M token / 23.74 GiB，原生 2.51M / 23.61 GiB；P 399K / 16.6 GiB，原生 0.77M / 16.3 GiB），
  P 更早受限；入场策略（按完整输入预留）与原生相同。
- 第一次运行目录 `burst45_hs_S` 只留第一档作记录；08:51 以 `burst45_hs2_S` 从第一档重跑 8 档（监控 `/root/.ukv12/monitor_burst45_hs2_S.log`）。

**`burst45_hs2_S` 进度**
- A8m 关 p128（08:51–10:15）：停摆兜底在 09:22:52 触发 1 次（释放 237,312 token、23 个候选），之后 P 正常；窗口内 1 条客户端 `ServerDisconnectedError`（代理无对应报错）。
- A8m 开 p128（10:15–11:46）：完成；d0 / p3 各 1 个 Traceback 是拆除时的 `EngineDeadError`（关停顺序噪声）。
- B8m 关 p128（11:46–12:05）：**失败**，AIPerf 记录处理进程挂掉（`record processor failed`，客户端偶发问题，服务端无错）。
  头上已排队 `runs12n/main_formal/rerun_c3.sh`：主链 8 段都 `all done` 后，在同一目录以标签 `B8m_5p3d_nx_b_r2` 补跑。
- B8m 开 p128（12:05–13:35）：完成。13:35 起 p256。

p128 A8m 开 / 关（第 15–45 min）：

| 指标 | 关 | 开 |
| --- | --- | --- |
| 窗口输出 tok/s | 3,022 | 2,847（−5.8%） |
| 请求数（窗口内发出） / 错误 | 5,937 / 0 | 5,506 / 0 |
| TTFT / ITL 均值 | 5.8 s / 14.9 ms | 5.5 s / 19.4 ms（+30%） |
| D 在跑（每台均值）/ KV 均值 / KV 峰值 / 抢占 | 11.0 / 33% / 64% / 0 | 13.4 / 18% / 34% / 0 |
| P 排队（合计均值）/ P KV 均值 | 9.7 / 41% | 7.8 / 37% |
| D 接受长度 | 2.34 | 2.35 |
| HiSparse 命中率 / 主机→显存（4 台合计） | — | 95.2% / 19.9 GB/s |

p128 下 D 未贴 KV 上限，HiSparse 的容量用不上，主机读与热缓冲未命中使 ITL +30%、吞吐 −5.8%（与 §1 预期一致）。

- A8m 关 p256（13:35–15:11）、A8m 开 p256（15:11–16:56，窗口内 2 条客户端 `ServerDisconnectedError`）、B8m 关 p256（16:56–18:28）、
  B8m 开 p256（18:28–20:06，1 条同类错误）均完成；补跑 B8m 关 p128（`B8m_5p3d_nx_b_r2`，20:07–21:27）完成。
  停摆兜底在全部档位共触发 25 次（之前 P 会卡死），代理 0 次 prefill 失败、NIXL 交接 / 过期计数全 0。

### 2026-11-09 21:30：结果（`burst45_hs2_S`，第 15–45 min，`WINDOW_SKIP=900`）

数据：`agentx_12node_20261103/data/main_formal/{summary,bn,steptime}_*.json`，表由 `agentx_12node_20261103/hs_table.py` 生成。

| 并发 | 布局 | HiSparse | 窗口 tok/s | req/s | TTFT 均值 / p90 s | ITL ms | D 每台在跑 | D KV 均值 / 峰值 | D capacity | D 抢占 | P 排队 | P KV | 接受长度 | 命中率 | 主机→显存 GB/s | 瓶颈 P/D/同/节奏 % | 5 min 窗口（最大偏离） | 错误 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p128 | 4P4D | 关 | 3,022 | 3.30 | 5.8 / 14.7 | 14.9 | 11.0 | 33% / 64% | 0.0 | 0 | 9.7 | 41% | 2.34 | — | — | 32/9/51/8 | 2,880–3,282（8.6%） | 0 |
| p128 | 4P4D | 开 | 2,847 | 3.06 | 5.5 / 13.1 | 19.4 | 13.4 | 18% / 34% | 0.0 | 0 | 7.8 | 37% | 2.35 | 95.2% | 19.9 | 19/18/58/6 | 2,780–3,090（8.5%） | 0 |
| p128 | 5P3D | 关 | 2,873 | 3.13 | 3.9 / 9.4 | 19.1 | 18.0 | 55% / 90% | 0.0 | 0 | 4.5 | 26% | 2.34 | — | — | 19/21/49/12 | 2,661–3,151（9.7%） | 0 |
| p128 | 5P3D | 开 | 2,675 | 2.87 | 4.0 / 8.8 | 25.3 | 22.0 | 29% / 43% | 0.0 | 0 | 3.9 | 24% | 2.34 | 95.3% | 17.9 | 14/29/51/6 | 2,513–2,769（6.0%） | 0 |
| p256 | 4P4D | 关 | 3,108 | 3.36 | 61.4 / 92.0 | 15.7 | 11.9 | 34% / 86% | 0.0 | 0 | 193.2 | 77% | 2.35 | — | — | 37/0/63/0 | 2,781–3,587（15.4%） | 0 |
| p256 | 4P4D | 开 | 3,087 | 3.38 | 55.2 / 86.4 | 22.3 | 16.5 | 21% / 48% | 0.0 | 0 | 173.4 | 77% | 2.35 | 95.4% | 20.4 | 17/1/83/0 | 2,871–3,567（15.6%） | 2 |
| p256 | 5P3D | 关 | 3,388 | 3.67 | 37.3 / 57.2 | 30.6 | 33.5 | 96% / 100% | 48.3 | 322 | 75.7 | 81% | 2.34 | — | — | 0/1/99/0 | 3,304–3,486（2.9%） | 0 |
| p256 | 5P3D | 开 | 3,788 | 4.21 | 14.6 / 33.3 | 45.6 | 55.2 | 71% / 100% | 0.0 | 0 | 45.5 | 60% | 2.34 | 95.5% | 25.8 | 3/0/97/0 | 3,517–4,059（7.2%） | 1 |

开相对关（单次运行，波动约 ±2%，|差| > 3% 才算差异）：

| 并发 / 布局 | 窗口 tok/s | req/s | TTFT 均值 | ITL | D 每台在跑 | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| p128 / 4P4D | −5.8% | −7.3% | −5% | +30% | +22% | D 未受 KV 限制，开只付出主机读成本 |
| p128 / 5P3D | −6.9% | −8.3% | +3% | +32% | +22% | 同上 |
| p256 / 4P4D | −0.7% | +0.6% | −10% | +42% | +39% | 在波动内；P 受限（P 排队 173–193），D 不受 KV 限制 |
| p256 / 5P3D | **+11.8%** | **+14.7%** | **−61%** | +49% | +65% | D 受 KV 限制（关：KV 96%、capacity 48、抢占 322）；开后 capacity 0、抢占 0 |

结论（回答 §0）：

1. **HiSparse 能缓解 D 的 KV 上限**：Pro TP8 D 静态并发上限 5.77x → 7.63x（+32%）。在 D 受限的 p256 5P3D 上，D 每台在跑 33.5 → 55.2，capacity 等待与抢占清零，
   吞吐 +11.8%、TTFT −61%；代价是 ITL +49%（每台在跑更多 + 热缓冲未命中的主机读，主机→显存约 8.6 GB/s / 台，命中率 95.5%）。
2. **D 不受 KV 限制时开会略亏**：p128 两种布局吞吐 −6~7%、ITL +30%；p256 4P4D 被 P 卡住（瓶颈“同受限”中 P 侧排队 173–193），开 / 关在波动内。
3. **布局排序不变**：p128 4P4D 领先 5P3D（关 +5.2%、开 +6.4%）；p256 5P3D 领先 4P4D（关 +9.0%、开 +22.7%），HiSparse 扩大了 5P3D 在高并发的优势。
4. **跨机 NIXL + HiSparse 稳定**：8 档 NIXL 交接 0 失败、0 过期，代理 0 次 prefill 失败，D 接受长度 2.34–2.35（开 / 关一致）；
   客户端共 3 次 `ServerDisconnectedError`（约 5 万请求中，代理无对应错误）。

口径提醒：本树 P 的 token 容量约为原生一半（399K），P 更早受限；与 `vllm_main_ab` + Mooncake 的 A8m / B8m 不可直接相减（本轮关档 A8m p256 3,108 tok/s，原生 2,067）。

#### 与 64 卡 burst 报告（`report_agentx_64card_burst_detail.html`，组 Q）关档的差别

同为 TP8 p256 burst、HiSparse 关：4P4D 3,108 vs 2,067 tok/s，5P3D 3,388 vs 2,412。负载一致（同数据集 / seed / burst / 第 15–45 min；输入均值 85–88K、输出均值 877–914 token）。
为拆开“交接协议”与“代码基线”，11-10 00:48–02:37 加跑一档 PR 树 + Mooncake P2P（4P4D p256 关，`A8m_4p4d_mc_b`）。
PR 树的 MooncakeConnector 在开可扩展 KV cache 时强制 `WITH_NVIDIA_PEERMEM=0`（VMM 显存只能走 DMA-BUF 注册），而这些主机 5.4 内核不支持 DMA-BUF，
8 块网卡全部被禁用（`DMA BUF supported required for GPU RDMA without nvidia-peermem`）；该档加 `MAIN_EXTENSIBLE_KV=0`（`--no-enable-extensible-kv-cache`）。
容量与 NIXL 关档接近：D 1,523,796 vs 1,512,012 token，P 422,029 vs 399,271。冒烟三项检查与 store 命中通过。

| 4P4D p256 关 | 原生树 + Mooncake（组 Q） | PR 树 + Mooncake | PR 树 + NIXL |
| --- | --- | --- | --- |
| 窗口 tok/s / req/s | 2,067 / 2.18 | 3,140 / 3.45 | 3,108 / 3.36 |
| TTFT / ITL | 104.0 s / 32.0 ms | 50.9 s / 25.9 ms | 61.4 s / 15.7 ms |
| D：每台在跑 / KV / deferred（和）/ capacity（和）/ 抢占 | 16.1 / 98% / 108 / 121 / 609 | 19.5 / 98% / 72 / 105 / 262 | 11.9 / 34% / 0.5 / 0 / 0 |
| D 排队时间 | 105.6 s | 51.9 s | 0.2 s |
| D 每轮耗时（在跑 1–10 / 10–20 / 20–30 / 30–40） | 59 / 66 / 76 / 89 ms | 49 / 55 / 62 / 64 ms | 29 / 38 / 48 / — ms |
| D 接受长度 | 2.20 | 2.34 | 2.35 |
| P：单请求 prefill 时间 / 每台请求率 / 新算 tok/s（每台）/ GPU | 5.50 s / 0.54 / 4,035 / 99% | 2.90 s / 0.86 / 4,760 / 96% | 2.99 s / 0.84 / 4,630 / 94% |
| P：KV / capacity（和） | 60% / 181 | 77% / 134 | 77% / 170 |
| store 加载：单次耗时 / 同时在途（P worker 和） | 188 ms / 2.8 | 203 ms / 5.0 | 197 ms / 4.8 |
| 瓶颈 P / D / 同受限 / 节奏 % | 25 / 1 / 74 / 0 | 41 / 0 / 59 / 1 | 37 / 0 / 63 / 0 |

1. **吞吐差距来自代码基线**：同为 Mooncake P2P，PR 树 3,140 vs 原生 2,067（+52%）。三档都由 P 定吞吐（P 侧或同受限），PR 树单请求在 P 上的时间 5.50 → 2.90 s、每台 P 请求率 +59%：
   新算量与 store 命中相同、store 单次加载耗时相同，但同时在途的加载 2.8 → 5.0；原生 P 的 KV 只用 60% 却有 181 个请求等容量，入场被预留规则挡住而非 KV 真满。
   另：每 GPU 时间新算 token 约 +18%；D 每轮快约 17–28%、接受长度 2.20 → 2.34。
2. **交接协议不改变吞吐**：同一 PR 树上 Mooncake 3,140 vs NIXL 3,108（−1%，在波动内）。Mooncake 下 D 仍被预留占满（KV 98%、262 次抢占、D 排队 52 s），
   但 P 是瓶颈，D 的空占不影响出货；协议改变的是延迟构成：NIXL 的 D 排队 0.2 s、ITL 15.7 ms（Mooncake 25.9 ms，D 每轮多背 deferred / capacity 队列与抢占），TTFT 反而高 10 s（排队全在 P）。
3. 5P3D 未做同样拆分（D 受 KV 限制时协议的影响可能更大）。

**P 为什么快：P 的 MXFP4 MoE 后端不同（Marlin vs Humming）**（11-10 04:30–04:45 定位）

- P 满载（1 Hz 采样：三档 P 忙碌 97–100%，无“有排队却空转”）时，每台 P 请求率 = 忙碌时每秒新算 token ÷ 每请求新算 token：
  原生 3,153 ÷ 5,744 = 0.55、PR 树 4,500 ÷ 5,110 = 0.88，与实测 0.54 / 0.86 一致。前者 +43% 占差距约四分之三，后者 −11% 约四分之一。
- 计数口径：引擎日志的 prompt 吞吐与 `prompt_tokens_by_source{local_compute}` 是同一计数器，但日志在空闲区间降为 debug、每 10 s 仍清零，
  按“速率 × 距上一行间隔”积分会高估（P0 窗口内：原生日志积分 21.6M vs 计数器 5.54M，日志空档 >15 s 33 次；PR 树 9.3–10.3M vs 6.8–7.1M）。
  `analyze_12n.py` 的 `engine_rates` 用的正是这种积分，跨树比较“每请求新算”须用计数器。
- 每请求新算 −11% 主要是窗口构成：原生推进慢，第 15–45 min 发出的请求首轮占 16.1%、轮次中位 7；PR 树 13.9–14.1%、中位 10（首轮前缀命中少）。
- 每秒新算 +43% 来自 MoE 后端：原生 P 为 `MARLIN`（`MarlinExperts`），PR 树 P 为 `HUMMING`（`HummingGroupedExperts`，grouped_contiguous），线性层 / indexer 相同。
  原因：`start_main.sh` 没给 P 指定 `--moe-backend`；原生树 MXFP4 自动选择列表里没有 Humming，SM90 落到 Marlin；PR 树
  `fused_moe/oracle/mxfp4.py` 经 `prioritize_humming`（`quantization/utils/humming/priority.py`）把 Humming 移到 Marlin 之前。
- A/B（PR 树、正式档 P 参数、无 KV 传输、`bench_prefill_chunk.py`，25.88 Humming / 128.37 Marlin，3 次中位，波动 <2%）：

| P prefill 耗时 | Humming | Marlin | 原生树 + Marlin（`main_smoke/chunk_bench_A2p2d_base`） |
| --- | --- | --- | --- |
| 冷 16K | 2.86 s | 4.77 s | 4.84 s |
| 冷 64K | 12.77 s | 20.46 s | 20.56 s |
| 冷 128K | 28.61 s | 43.93 s | 44.16 s |
| 64K 前缀命中 + 6,000 新 token | 1.47 s（4,090 tok/s） | 2.22 s（2,708 tok/s） | 2.22 s |

  Humming 快 1.51–1.67 倍；PR 树 + Marlin 与原生树 + Marlin 相差 <2%，P 侧速度差几乎全部来自 MoE 后端。
  即原生 64 卡 burst 报告的 P 一直用的是 Marlin（D 显式为 Humming W4A8 indexed）。

两份报告各自内部的比较有效，跨报告不可直接相减。

报告：`agentx_12node_20261103/report_hisparse_burst45.html`。8 台已空闲（GPU 无占用、无残留编排进程）；store 已停。


### 2026-11-10 04:55：P 用 Marlin 重跑 8 档（`burst45_hs3_S`）

目的：P 的 MoE 后端与 64 卡 burst 报告（原生树，P 默认 Marlin）一致，再看 HiSparse 开 / 关。唯一改动：`MAIN_P_MOE=marlin`（`start_main.sh` 新开关，P 加 `--moe-backend marlin`）；
D 仍为 Humming W4A8 indexed，P→D 仍走 NIXL，其余同 `burst45_hs2_S`。标签 `*_nx_pm`（关）/ `*_hs_pm`（开），顺序 p128 A8m 关 → 开 → B8m 关 → 开，再 p256 同序。
监控 `/root/.ukv12/monitor_burst45_hs3_S.log`。

8 档 18:07 全部完成，无失败档（停摆兜底共触发 57 次；窗口内客户端错误共 2 条）。P 确认 `MARLIN`（`MarlinExperts`），D 为 `HummingIndexedExperts`。

#### 结果（`burst45_hs3_S`，P 为 Marlin，第 15–45 min）

| 并发 | 布局 | HiSparse | 窗口 tok/s | req/s | TTFT 均值 / p90 s | ITL ms | D 每台在跑 | D KV 均值 / 峰值 | D capacity | D 抢占 | P 排队 | P KV | 接受长度 | 命中率 | 主机→显存 GB/s | 瓶颈 P/D/同/节奏 % | 5 min 窗口（最大偏离） | 错误 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p128 | 4P4D | 关 | 2,577 | 2.81 | 18.5 / 41.0 | 13.4 | 8.4 | 26% / 54% | 0.0 | 0 | 38.5 | 68% | 2.34 | — | — | 51/1/48/0 | 2,297–3,010（16.8%） | 0 |
| p128 | 4P4D | 开 | 2,481 | 2.72 | 16.7 / 35.6 | 17.4 | 10.5 | 14% / 29% | 0.0 | 0 | 31.9 | 65% | 2.35 | 95.2% | 17.4 | 36/2/62/0 | 2,286–2,698（8.7%） | 0 |
| p128 | 5P3D | 关 | 2,823 | 3.07 | 8.1 / 19.6 | 18.8 | 17.1 | 51% / 89% | 0.0 | 0 | 12.9 | 44% | 2.35 | — | — | 39/5/53/3 | 2,601–3,036（7.9%） | 1 |
| p128 | 5P3D | 开 | 2,583 | 2.86 | 7.4 / 18.0 | 24.7 | 20.7 | 27% / 44% | 0.0 | 0 | 9.8 | 40% | 2.35 | 95.2% | 18.3 | 13/9/76/2 | 2,430–2,765（7.0%） | 1 |
| p256 | 4P4D | 关 | 2,103 | 2.21 | 121.3 / 163.6 | 11.7 | 6.1 | 18% / 59% | 0.0 | 0 | 253.8 | 76% | 2.35 | — | — | 75/0/25/1 | 1,874–2,487（18.3%） | 0 |
| p256 | 4P4D | 开 | 2,021 | 2.18 | 118.6 / 169.9 | 15.1 | 7.4 | 10% / 28% | 0.0 | 0 | 251.3 | 76% | 2.34 | 95.5% | 12.8 | 58/1/42/0 | 1,832–2,184（9.4%） | 0 |
| p256 | 5P3D | 关 | 2,664 | 2.92 | 77.1 / 117.3 | 17.7 | 15.3 | 44% / 99% | 0.0 | 0 | 209.2 | 77% | 2.35 | — | — | 38/0/62/0 | 2,456–3,054（14.7%） | 0 |
| p256 | 5P3D | 开 | 2,675 | 2.95 | 68.1 / 106.9 | 26.8 | 23.0 | 30% / 66% | 0.0 | 0 | 186.3 | 77% | 2.34 | 95.5% | 17.0 | 20/1/80/0 | 2,380–3,009（12.5%） | 0 |

开相对关：

| 并发 / 布局 | 窗口 tok/s | req/s | TTFT 均值 | ITL | D 每台在跑 | 关档 vs P 用 Humming 的关档 |
| --- | --- | --- | --- | --- | --- | --- |
| p128 / 4P4D | −3.7% | −3.3% | −10% | +30% | +25% | −14.7% |
| p128 / 5P3D | −8.5% | −6.9% | −9% | +31% | +21% | −1.7% |
| p256 / 4P4D | −3.9% | −1.5% | −2% | +30% | +20% | −32.3% |
| p256 / 5P3D | +0.4% | +1.1% | −12% | +52% | +50% | −21.4% |

1. **P 用 Marlin 时 HiSparse 无收益**：P 变慢后 D 始终不受 KV 限制（p256 5P3D 关档 D KV 均值 44%、capacity 0、抢占 0），HiSparse 只剩主机读成本：
   吞吐 −4% ~ −8.5%（p256 5P3D 在波动内），ITL +30% ~ +52%，TTFT 略降（−2% ~ −12%）。对比 P 用 Humming 时 p256 5P3D 的 +11.8%，差别在于那一档 D 被 KV 卡住（KV 96%、抢占 322）。
2. **与 64 卡 burst 报告对齐**：A8m p256 关档 2,103 vs 报告 2,067（+1.7%，同为 P Marlin），确认两份报告的吞吐差距主要来自 P 的 MoE 后端。
   B8m p256 关档 2,664 vs 报告 2,412（+10%）：报告里 Mooncake 下 D 被预留占满（KV 98%、抢占 555），本轮 NIXL 下 D KV 44%，5P3D（3 台 D）上交接协议的影响显现。
3. **布局排序**：P 用 Marlin 时 5P3D 在两档都领先（p128：关 +9.5%、开 +4.1%；p256：关 +26.7%、开 +32.4%）；P 用 Humming 时 p128 是 4P4D 领先。P 越慢，多给 P 越划算。

#### 复核：P 用 Marlin 时 D 显存为何不是瓶颈（11-11）

D 的 KV = 正在 decode 的请求（Little：每台 D 到达率 × decode 时长）+ 推送式下“已预留、等 P 推送”的请求。p256、HiSparse 关：

| 配置 | 布局 | 每台 D 到达 req/s | decode 时长 s | Little 预测 / 实测在跑 | D KV | KV% / 在跑 | 预留等推送 / 等容量（每台） | 抢占 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 原生树 + Mooncake（P Marlin） | 4P4D | 0.55 | 29.5 | 16.2 / 16.1 | 98% | 6.11% | 27.0 / 30.1 | 609 |
| 原生树 + Mooncake（P Marlin） | 5P3D | 0.89 | 34.0 | 30.3 / 30.4 | 98% | 3.23% | 9.5 / 54.0 | 555 |
| PR + Mooncake（P Humming） | 4P4D | 0.87 | 22.2 | 19.3 / 19.5 | 98% | 5.03% | 17.9 / 26.2 | 262 |
| PR + NIXL（P Humming） | 4P4D | 0.85 | 13.8 | 11.7 / 11.9 | 34% | 2.87% | 0.1 / 0 | 0 |
| PR + NIXL（P Humming） | 5P3D | 1.23 | 26.9 | 33.2 / 33.5 | 96% | 2.88% | 0.4 / 16.1 | 322 |
| PR + NIXL（P Marlin） | 4P4D | 0.55 | 11.2 | 6.2 / 6.1 | 18% | 2.91% | 0.1 / 0 | 0 |
| PR + NIXL（P Marlin） | 5P3D | 0.98 | 15.7 | 15.3 / 15.3 | 44% | 2.87% | 0.2 / 0 | 0 |

- 指标自洽：NIXL 四档负载不同，“KV% / 在跑”都在 2.87–2.91%；受限那档 KV 到 96–100% 并有抢占。每台 D 约可同时 decode 34 个请求。
- P 用 Marlin 时 D 的到达率不够：5P3D 需 15 个并发（44%），4P4D 需 6 个（18%）；要打满 D，P 需快约 2.2 倍（5P3D）/ 5.6 倍（4P4D）。5P3D 关档 D KV 峰值 99% 为瞬时值，窗口内无等容量与抢占。
- 原生那轮 D 满 = 推送式预留空占（4P4D 每请求 KV% 6.11%，约一半 KV 被每台约 27 个等推送的预留占住）+ 原生 D decode 慢（同为每台 0.55 req/s，decode 29.5 s vs 11.2 s：每步更慢且 609 次抢占拉长 decode）。

#### 11-11：写入 64 卡 burst 报告

`report_agentx_64card_burst_detail.html` 新增「HiSparse 对照」一节（目录与核心结论各加一条）：P Humming / P Marlin 两组开关表、4P4D p256 的代码 / 交接 / P MoE 拆分、
P MoE A/B 测速（`data/pbench/`）、D 的 Little 复核与结论。生成：`build_burst_detail.py`（新增 `_hs_rows` / `hs_split_rows` / `hs_pbench_rows` / `hs_little_rows`，经 `hs_table.py` 取数），
模板 `report_burst_detail/body.html`，共享样式 `report_main_detail/extra.css` 加 `tr.hl`。重新生成时一并带入了模板里已有的 p128–p384 二十档内容（磁盘上旧 HTML 为 11-09 23:56 的 p256 / p384 八档版）。

### 2026-11-11 01:17–02:58：TP8 5P3D p320，P Humming，只跑 HiSparse 开（`burst45_hs4_S`）

配置同 `burst45_hs2_S` 的开档（P 未指定 MoE 后端 = Humming），`B8m_5p3d_hs_b p320:2700`。完成、0 错误，停摆兜底 35 次。

| TP8 5P3D | p256 关 | p256 开 | p320 开 |
| --- | --- | --- | --- |
| 窗口 tok/s / req/s | 3,388 / 3.67 | 3,788 / 4.21 | 3,477 / 4.11 |
| TTFT / ITL | 37.3 s / 30.6 ms | 14.6 s / 45.6 ms | 45.5 s / 50.0 ms |
| 每台 D 在跑 / KV 均值 / 峰值 | 33.5 / 96% / 100% | 55.2 / 71% / 100% | 52.1 / 67% / 100% |
| KV% ÷ 在跑 | 2.88% | 1.29% | 1.28% |
| D capacity（3 台和）/ 抢占 | 48.3 / 322 | 0 / 0 | 11.2 / 14 |
| P 排队（和） | 75.7 | 45.5 | 158.6 |
| 6 个 5 分钟窗口 | 3,486–3,304，平稳（2.9%） | 3,517–4,059 | 3,502 / 3,278 / 3,842 / 3,905 / 3,554 / 2,782（20.0%） |

- 开 HiSparse 后每个在跑请求占 D 显存 1.29%（关 2.87–2.91%），每台 D 约可同时 decode 78 个（关约 35 个），2.2 倍；实际上下文远短于 262K，比静态 +32% 大。
- p320 开档 45 分钟内未平稳：前 10 分钟 P 消化 burst 积压（排队 218–234），中间 3,554–3,905（≈ p256 开档），最后 5 分钟 P 积压消完、D KV 均值 91%、出现 capacity 与抢占，吞吐 2,782。
  窗口均值比 p256 开档 −8.2%、比 p256 关档 +2.6%；未跑 p320 关档，HiSparse 在 p320 的增益未量化。原生树（Mooncake、P Marlin）TP8 5P3D p320 为 2,319 tok/s（不同树 / 交接 / P 后端）。
- 已写入 64 卡 burst 报告「HiSparse 对照」的补充小节，`report_hisparse_burst45.html` 同步重新生成。

### 2026-11-11 04:15–05:49：TP8 5P3D p320 关（`burst45_hs5_S`），补齐 p320 对照

| TP8 5P3D、P Humming | p320 关 | p320 开 | 开相对关 |
| --- | --- | --- | --- |
| 窗口 tok/s / req/s | 3,483 / 4.02 | 3,477 / 4.11 | −0.2%（在波动内）/ +2.4% |
| TTFT / ITL | 62.7 s / 29.0 ms | 45.5 s / 50.0 ms | −27% / +72% |
| 每台 D 在跑 / KV 均值 / KV% ÷ 在跑 | 32.4 / 90% / 2.77% | 52.1 / 67% / 1.28% | 在跑 +61% |
| D capacity（3 台和）/ 抢占 | 27.5 / 259 | 11.2 / 14 | |
| 6 个 5 分钟窗口 | 3,524 / 3,400 / 3,562 / 3,488 / 3,428 / 3,495（2.4%） | 3,502 / 3,278 / 3,842 / 3,905 / 3,554 / 2,782（20.0%） | 第 25–40 分钟三窗 +7.9% |

完成、窗口内客户端错误 2 条，停摆兜底 20 次。开 HiSparse 后 D 从显存受限转为算力受限：每台 D 产出 = 在跑 ÷ ITL，关 32.4 ÷ 29 ms ≈ 1,117 tok/s，开 52.1 ÷ 50 ms ≈ 1,042 tok/s；
p256 时开档仍多约 10%（1,095 → 1,211），故 +11.8%。p320 下 HiSparse 的收益主要是 TTFT −27%，代价 ITL +72%。报告补充小节已改为 p320 开 / 关。

### 2026-11-11 10:58–14:28：TP8 5P3D p384 开 / 关（`burst45_hs6_S`，另一会话启动）

配置与 `burst45_hs4_S` / `burst45_hs5_S` 相同（P Humming、NIXL、窗口 2,700 s + grace 600 s、store 1.8 TB），两档完成，窗口内客户端错误各 1 条，停摆兜底共 50 次。

| TP8 5P3D、P Humming | p384 关 | p384 开 | 开相对关 |
| --- | --- | --- | --- |
| 窗口 tok/s / req/s | 3,446 / 3.96 | 3,583 / 4.14 | +4.0% / +4.6% |
| TTFT / ITL | 91.2 s / 27.2 ms | 73.7 s / 41.6 ms | −19% / +53% |
| 每台 D 在跑 / KV 均值 / KV% ÷ 在跑 | 29.8 / 84% / 2.82% | 47.5 / 61% / 1.27% | 在跑 +60% |
| D capacity（3 台和）/ 抢占 | 17.4 / 140 | 0 / 0 | |
| P 排队（和） | 329.9 | 289.0 | |
| 6 个 5 分钟窗口 | 3,341–3,665（6.4%） | 3,237 / 3,499 / 3,428 / 3,725 / 3,666 / 3,942（10.0%，仍在爬升） | |

5P3D 三档汇总（开相对关）：吞吐 +11.8% / −0.2% / +4.0%，TTFT −61% / −27% / −19%，ITL +49% / +72% / +53%（p256 / p320 / p384）。
关档 P 排队 76 → 210 → 330：并发越高 P 越先成为瓶颈，D 侧的 HiSparse 增益随之收窄；p320 的 −0.2% 受开档最后一窗 D 用满拖累。已写入 64 卡 burst 报告补充小节。

### 2026-11-11：并入 64 卡 burst 报告

`report_agentx_64card_burst_detail.html` 撤掉单独的 HiSparse 小节，PR 树的九个系列（21 档，名称以 “PR·” 开头，组 S）与原生四布局并列在同一组表与图里：
核心结论表、实验与结果表（新增 HiSparse 命中 / 主机→显存列）、5P3D 相对 4P4D 表、趋势图、窗口合计与分解、瓶颈分析、逐实例明细、汇总表；
HiSparse 开为浅绿底，括号内为相对同配置关档的差。另在实验与结果加开 / 关对照表与代码 / 交接 / P MoE 拆分表，问题的回答加七（HiSparse 与 Little 复核）、八（P MoE 后端测速）。
生成：`build_burst_detail.py`（`LAYOUTS` / `EXTRA` / `HS_PAIRS`），模板 `report_burst_detail/body.html`、`charts.js`。

### 2026-11-11：p320 开档 −0.2% 的原因

不是单次波动：开档前 25 分钟（5 分钟窗口均值）3,616 tok/s，比关档 3,480 高 3.9%；最后 5 分钟 2,782，比关档 3,495 低 20%。
统计段第 26 分钟 P 积压消完、流量涌向 D，D 的 KV 越过 HiSparse 的转换水位（`transition_watermark = max(hot_cost, num_blocks // 10)`，KV > 90%），
还没有热区的请求被强制转为从主机读、已解除钉住的驻留副本被复用。第 20–26 → 26–30 分钟（3 台 D）：每台在跑 52 → 68、KV 68% → 93%、
待写回页 4.1 → 24.5、每 token 主机→显存 6.4 → 12.0 MB、单 token 时延 43 → 102 ms、每台 D 产出 1,205 → 672 tok/s、抢占 0 → 14；
命中率 95.7% → 95.5%、主机→显存 23.3 → 24.2 GB/s 不变。关档同时段 KV 98%、每台 D 1,148 tok/s；p256 / p384 开档 D KV 均值 71% / 61%，未越过水位。
脚本 `scripts12n/hs_timeline_12n.py`（头节点原始 `metrics.jsonl`），数据 `data/main_formal/hstl_B8m_5p3d_*_p*.json`；已写入报告「问题的回答」七。

## 11. GLM-5.1-FP8 1P1D TP8（16 卡）p32 开 / 关（2026-11-11）

目的：验证 GLM-5.1-FP8（`zai-org/GLM-5.1-FP8`，快照 `f396cf8`；适配分析见 `REPORT_hisparse_glm51_adaptation.md`）在本计划的 P/D + HiSparse 配置下能否完整跑通。

### 配置

- 新布局 A2：1P1D，P、D 各一台 TP8。开 / 关两档在两对机器上并行：组 T = 26.15（头、P）+ 128.166（D），HiSparse 开；组 K = 25.88（头、P）+ 128.37（D），关。
- 与 DSv4 开 / 关档相同：PR 树 + 补丁、NIXL、MTP k=2（两模型都只有 1 层 MTP）、V2 runner、D 批 2048、D `FULL_DECODE_ONLY`、store 1,800 GB、burst 同步起跑、`32:2700`、统计第 15–45 min。
- 因模型不同而改的项：

| 项 | DSv4-Pro | GLM-5.1 | 原因 |
| --- | --- | --- | --- |
| `--max-model-len` / AIPerf `--max-context-length` | 262144 / 262144 | 202752 / 200000 | 模型上限；AIPerf 按轨迹峰值（输入 + 输出）整条过滤，留约 2.7K 给模板与重新分词误差 |
| reasoning parser / 代理思考注入 | `deepseek_v4` / `--inject-thinking-high` | `glm45` / 不注入 | GLM 模板默认开 thinking |
| D 注意力后端 | `FLASHMLA_SPARSE_DSV4` | 不指定（自动 `FLASHMLA_SPARSE`） | |
| MoE 后端（P / D） | Humming W4A16 / Humming W4A8 indexed | `deep_gemm` / `deep_gemm` | 专家为 FP8 块量化；不指定时 SM90 + EP 选 FlashInfer CUTLASS（这些机器未验证）。`deep_gemm` 即 `TritonOrDeepGemmExperts`：大 M 走 DeepGEMM，小 M 走 Triton |
| prefix retention | 2048 | 不设 | 见第一次失败 |
| AIPerf tokenizer | `sgl-project/DeepSeek-V4-Flash-FP8` | `zai-org/GLM-5.1-FP8` | |

- 脚本：`start_main.sh` 加 `MAIN_MODEL_KIND`（`dsv4` | `glm51`）与 `MAIN_SERVED_MODEL`；`run_case_12n.py` 加布局 A2、组 T / K，按 `MAIN_MODEL_KIND` 选 tokenizer、served name、上下文上限与思考注入；
  `smoke_3m.py` 读 `MAIN_SERVED_MODEL`；新增 `setup/glm51_1p1d.sh`（固定上述配置，冒烟三项检查作为 hook：代理就绪后、AIPerf 前执行，失败即中止本档，省一次整组重启）；`hs_table.py --glm`。
  默认值保持 DSv4 行为。权重从 128.166 拷到 26.15 / 25.88 / 128.37（16 路 tar，约 4 GB/s，逐 blob 校验大小）。

### 第一次（`glm51_1p1d_{T,K}`，20:14–20:36）：失败

P 与关档 D 在调度器初始化时报 `prefix_cache_retention_interval is set but this model has no sliding-window or Mamba KV cache group`。
retention 只作用于滑窗 / Mamba 组，GLM 全是普通 MLA 层，PR 树拒绝非零值（DSv4 有 SWA 组故不报）；HiSparse D 未走这条检查，已正常初始化。改：GLM 档不传 retention。

### 第二次（`glm51_1p1d_r2_{T,K}`，20:36–22:12）：两档完成

| 启动 | P（两档相同） | D 关 | D 开 |
| --- | --- | --- | --- |
| 每卡权重 | 93.25 GiB | 92.5 GiB | 95.35 GiB |
| 每卡 KV 显存 | 30.52 GiB | 36.39 GiB | 33.47 GiB（另主机池 255.9 GiB） |
| KV token / 202,752 下并发上限 | 469,888 / 2.32x | 559,424 / 2.76x | 2,304,977（GPU + 主机）/ 11.37x |

- D 开：GPU 共享 indexer / 常驻 / 热缓冲池 53,497 块，主机池 82,850 块，块大小 64；热缓冲 `top_k=2048, device_buffer_size=8192`（MTP 3 个 query 的并集 + LRU 余量）。
- 冒烟（经代理 P0 → D0）两档全过、答案相同：短问答“巴黎”、9.7K 回忆两次“棕色”（第二次 P 前缀命中 9,728）、23.4K 重置 P 前缀缓存后 store 命中 23,360 / 23,389、答“灰色”。
- 首次启动 DeepGEMM 预热 1,283 个 kernel（约 5 min），之后走各机 JIT 缓存。

| 并发 | 布局 | HiSparse | 窗口 tok/s | req/s | TTFT 均值 / p90 s | ITL ms | D 在跑 | D KV 均值 / 峰值 | D capacity | D 抢占 | P 排队 | P KV | 接受长度 | 命中率 | 主机→显存 GB/s | 瓶颈 P/D/同/节奏 % | 5 min 窗口（最大偏离） | 错误 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p32 | 1P1D | 关 | 229 | 0.28 | 75.9 / 118.0 | 21.1 | 4.6 | 65% / 100% | 1.0 | 4 | 19.2 | 78% | 2.50 | — | — | 0/39/61/0 | 180–271（21.4%） | 0 |
| p32 | 1P1D | 开 | 265 | 0.33 | 49.5 / 78.6 | 34.2 | 8.3 | 34% / 82% | 0.0 | 0 | 15.2 | 77% | 2.49 | 94.0% | 10.6 | 0/29/71/0 | 222–302（16.1%） | 0 |

开相对关：吞吐 +15.7%、req/s +18%、TTFT −35%、ITL +62%、D 在跑 +82%（单次运行，|差| > 3%）。输入均值 75K（p99 155–170K），输出均值 809–825。

1. **能完整跑通**：两档 45 分钟 burst 完成，NIXL 交接失败 / 过期 0、引擎 Traceback 0；HiSparse D 热缓冲命中率 94.0%、主机→显存 10.6 GB/s；MTP 接受长度两档一致（2.49 / 2.50）。
2. **p32 已有收益**：GLM 每 token KV 约 62 KB（79 层 × 788 B，无压缩），关档 D 只容 559K token，平均输入 75K 时约 7 个请求即满：KV 均值 65%、峰值 100%、抢占 4。
   开档每个在跑请求占 D 显存 14.3% → 4.1%，D 在跑 4.6 → 8.3，抢占与等容量清零。NIXL 拉取模式下 D 等容量时不拉 KV，P 的块一直被占（租约续期），D 受限会反压 P：
   P 排队 19.2 / 15.2 中 16.8 / 12.2 是等容量，P GPU 忙碌只有 66% / 73%；开档 D 及时拉走，P 的块更快释放，TTFT −35%。代价 ITL +62%（在跑更多 + 主机读）；
   D 产出 = 在跑 ÷ ITL：关 4.56 ÷ 21.1 ms ≈ 216 tok/s，开 8.28 ÷ 34.2 ms ≈ 242 tok/s。
3. 吞吐绝对值低、窗口不平稳：1 台 P 只容 470K token（约 6 个 75K 请求），P、D 同时受限；每 5 分钟仅约 85–100 个请求，窗口偏离 16–21%。
4. **错误：P 上共 3 个请求失败**（关 2、开 1，均在统计窗口之前发出，窗口错误数为 0）。P 从 store 读回 17.2–17.8 万 token 的前缀（2,781 块，每 TP rank 约 11 GB，8 个 rank 同时从头节点读约 89 GB）时
   `BatchGet ... LEASE_EXPIRED`（-707），`kv_load_failure_policy=fail` 使请求返回 500。master 默认租约 `default_kv_lease_ttl` 为 10 s，常规读（1,000–1,400 块）均值 2–2.8 s，最大的读在并发下超过 10 s。
   DSv4 的 C4 压缩使同长度前缀的 KV 小一个数量级，故此前未出现；P 不开 HiSparse、两档都有，与 HiSparse 无关。修正见第三次。

数据（第二次）：`agentx_12node_20261103/data/main_formal/{summary,bn,steptime,smoke}_A2_glm_*_r2_p32*.json`。

### 第三次（`glm51_1p1d_r3_{T,K}`，11-12 00:33–02:05）：store 租约 60 s，两档 0 失败

唯一改动：`store_12n.sh` 新增 `STORE_LEASE_TTL`（传给 `mooncake_master --default_kv_lease_ttl`，不设则用 master 默认值），`setup/glm51_1p1d.sh` 设 60000 ms；两个 master 日志确认 `default_kv_lease_ttl=60000`。

| 并发 | 布局 | HiSparse | 窗口 tok/s | req/s | TTFT 均值 / p90 s | ITL ms | D 在跑 | D KV 均值 / 峰值 | D capacity | D 抢占 | P 排队 | P KV | 接受长度 | 命中率 | 主机→显存 GB/s | 瓶颈 P/D/同/节奏 % | 5 min 窗口（最大偏离） | 错误 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p32 | 1P1D 租约 10 s | 关 | 229 | 0.28 | 75.9 / 118.0 | 21.1 | 4.6 | 65% / 100% | 1.0 | 4 | 19.2 | 78% | 2.50 | — | — | 0/39/61/0 | 180–271（21.4%） | 0 |
| p32 | 1P1D 租约 10 s | 开 | 265 | 0.33 | 49.5 / 78.6 | 34.2 | 8.3 | 34% / 82% | 0.0 | 0 | 15.2 | 77% | 2.49 | 94.0% | 10.6 | 0/29/71/0 | 222–302（16.1%） | 0 |
| p32 | 1P1D 租约 60 s | 关 | 229 | 0.28 | 77.4 / 119.5 | 21.4 | 4.6 | 66% / 100% | 1.0 | 3 | 19.4 | 78% | 2.48 | — | — | 44/20/14/22 | 204–270（17.8%） | 0 |
| p32 | 1P1D 租约 60 s | 开 | 251 | 0.31 | 54.1 / 94.4 | 31.5 | 7.3 | 29% / 69% | 0.0 | 0 | 16.9 | 79% | 2.48 | 94.2% | 10.1 | 68/0/0/32 | 205–329（31.4%） | 0 |

1. **0 失败**：两档 `LEASE_EXPIRED` 0、KV 加载失败 0、代理 prefill 失败 0、AIPerf 错误 0（全程，不只统计窗口）；NIXL 交接失败 / 过期 0，引擎 Traceback 0，冒烟两档全过。
   P 的 store 读取在 10 s 采样内的 p90 最高 9.4 s（关）/ 12.1 s（开），10 s 租约确实会被超过。
2. **开相对关**：吞吐 +9.6%（第二次 +15.7%）、TTFT −30%（−35%）、ITL +47%（+62%）、D 在跑 +59%（+82%）；每个在跑请求占 D 显存 14.2% → 4.0%。
3. **复现性**：关档两次都是 229 tok/s；开档 265 / 251（差 5.3%）。p32 1P1D 每个统计窗口只有 500–600 个请求、长度长尾，5 分钟窗口偏离 16–31%，单次抽样波动大于 64 卡那轮的 ±2%。
   两次开档都比关档高 3% 以上，方向确定；幅度按两次取约 +10% ~ +16%。瓶颈分类在这个负载下两次差异很大（关档 0/39/61/0 vs 44/20/14/22），不作结论。

数据（第三次）：`agentx_12node_20261103/data/main_formal/{summary,bn,steptime,smoke}_A2_glm_*_b_p32*.json`；`hs_table.py --glm` 输出上表。4 台已空闲（GPU 无占用、store 已停）。
