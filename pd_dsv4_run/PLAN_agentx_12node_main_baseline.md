# 12 节点 · 以本地 main 分支（原生 vLLM）为 baseline 的 P/D 压测（计划）

状态：执行中（4 台组 M）。12 台于 2026-11-03 21:46 失联后改用 4 台（§6.6）；首轮 2P2D p128 在 D 侧雪崩式抢占后卡死（§6.7），
根因是 cc1d020 缺上游修复 #49675——参考实验实际跑的是更新的 bbc4ddeca，本计划“main = 参考实验代码”的前提不成立；
已移植 #49675 作为第三处修正，2026-11-04 04:26 起重跑 2P2D p128 → p256。
上一轮（Unified KV 分支 + NIXL）的结果与问题见 `PLAN_agentx_12node_layouts.md`、
`agentx_12node_20261103/report_agentx_12node_detail.html`。

## 0. 为什么换 baseline

- 上一轮三组布局用的是 `headrb1_fix`（Unified KV 改造过的 vLLM）+ NIXL 交接。在 p128/p256 下 2P2D 的吞吐反而低于
  参考报告（25.181，`report_agentx_pd_store_pro_layouts_xnode`）里的 1P1D，原因在 D 侧：D 的 KV 写满后抢占正在解码的请求，
  NIXL 交接每个请求只拉一次，被抢占的请求只能在 D 本地重算整段 prompt，形成"抢占 → 重算 → 再抢占"的活锁。
- 参考实验的 D 用的是 MooncakeConnector 交接 + D 侧挂 MooncakeStore：被抢占的请求可以从 store 重新加载 prompt KV，
  所以它的 D 在 KV 96% 时也只抢占 9 次、从未本地重算。
- `headrb1_fix` 的 DSv4 KV 是 Unified KV 的"打包布局"（一块共享显存、每个物理块装着所有层所有组的切片），
  MooncakeConnector 没有为它改造，无法使用（注册内存时报 overlapped memory region；即使强行注册也会按层整块搬运，
  多搬约 243 倍并覆盖其他请求的 KV）。MooncakeStoreConnector 在该分支里已为打包布局改造过，所以 store 能用。
- 本地 `main` 分支 = 上游 vLLM `cc1d020d01`，也就是参考实验那份代码（25.181 `/dockerdata/vllm`）去掉其本地补丁；
  Unified KV 就是在它上面改的。用它做 baseline：交接方式与参考实验一致，且是原生 vLLM。

## 1. 原理（本轮要验证的机制）

1. **D 的抢占代价决定高并发下会不会塌陷。** 连续批处理调度器在 KV 写满时抢占请求、释放其 KV、之后从头恢复。
   恢复路径有三种：本地重算整段 prompt（最贵）、命中本地前缀缓存、从外部 KV 存储重新加载（便宜）。
   P/D 分离下 D 的 prompt KV 来自 P，若交接只发生一次又没有外部存储兜底，只能本地重算。
2. **D 先预留、P 再推送。** 代理同时把请求发给 P 和 D：D 先为整段 prompt 预留 KV 块，P 算完后把 KV 写进这些块。
   D 的准入因此在 P 计算之前就生效，D 显存不足的请求停在 D 门外，而不是先在 P 上算完再滞留在 P 上。
3. **固定卡数下的布局选择**仍取决于 D 的 KV 容量与解码算力（上一轮结论），本轮在"恢复代价低"的前提下重新比较。

## 2. 映射到本仓库与各台机器

### 2.1 代码与环境（每台节点）

| 项 | 路径 | 来源 |
| --- | --- | --- |
| vLLM 源码 | `/dockerdata/vllm` | `git archive main`（本地仓库，`cc1d020d01`）覆盖全部受版本控制的文件 |
| 编译产物 | `/dockerdata/vllm/vllm/*.so`、`vllm/_version.py`、`vllm/third_party/{deep_gemm,flashmla,triton_kernels,...}` | 25.181 `/dockerdata/vllm`（同一 commit 的预编译产物；拷贝时排除 `.git`、`__pycache__`、`build`、缓存目录） |
| Python 环境 | `/dockerdata/.vllm`（torch 2.11.0+cu129，editable 指向 `/dockerdata/vllm`） | 25.181 原样拷贝（13 GB）；uv Python 3.12.13 两边路径相同 |
| FlashInfer JIT 缓存 | `/root/.cache/flashinfer` | 25.181 原样拷贝（46 MB） |
| 必要修正（2 处） | 见 `agentx_12node_20261103/main_baseline_fixes.patch`（32 行） | 见 §2.2 |

拷贝后删除 25.181 树里多出的未跟踪文件：`history_command`、`tests/models/test_deepseek_v4_tp_padding.py`、
`vllm/config/deepseek_v4.py`、`vllm/models/deepseek_v4/{decode_request_shard,prefill_token_shard,tp_padding}.py`、
`vllm/third_party/tml_fa4`。校验：`gpu_model_runner.py`（修正前）、`marlin_moe.py`、`deepseek_v4/nvidia/model.py`、
`v1/engine/core.py` 的 md5 与 `git show main:<file>` 一致（已在 130.71 / 129.243 验证）。

已就绪：28.12.130.71、28.12.129.243（含两处修正）。其余 10 台需按上表分发（可用 `agentx_12node_20261103/setup/` 的
多路 tar-over-ssh 方式，约 15 GB / 台）。

### 2.2 对 main 的两处必要修正（不改行为，只修 bug）

1. `vllm/v1/worker/gpu_model_runner.py`：DSv4 的 KV spec 没有设 `kv_quant_mode`，`fp8_ds_mla` 的层被按 `auto` 形状分配，
   D 的 FlashMLA 稀疏解码在启动时报 `kv must have shape (num_blocks, page_block_size, h_kv, bytes_per_token)`。
   与 25.181 的本地补丁相同（加一个 `and cache_dtype != "fp8_ds_mla"` 条件）。不修则 D 无法启动（`fp8` 与 `fp8_ds_mla` 都试过）。
2. `vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py`：`MultiKVConnectorPromMetrics.observe` 对没有
   Prometheus 指标的子连接器断言失败；P 的 MooncakeConnector 一有成功传输就上报统计，P 在第一次交接后的统计周期崩溃
   （`MooncakeConnector is not contained in the list of registered connectors with Prometheus metrics support`）。
   改为跳过未注册的子连接器（文本日志里的 `KV Transfer metrics` 不受影响）。参考实验为何没触发此断言未查明。

### 2.3 启动与连接器（`agentx_12node_20261103/scripts12n/`，已同步到 12 台的 `/dockerdata/ukv3m/agentx_repro/scripts12n/`）

- `start_main.sh prefill|decode`：单机 TP8 实例。参数与环境沿用参考启动脚本
  （25.181 `/dockerdata/evalscope/history_script/start_pd_agentx_1p1d_xnode.sh`），可调项：
  `MAIN_EP`（默认 1 = `--enable-expert-parallel`）、`MAIN_KV_DTYPE`（**须设 `fp8_ds_mla`**，默认值 `fp8` 在 main 上 D 起不来）、
  `MAIN_D_PREFIX_CACHE`（1）、`MAIN_D_CG_MODE`（`FULL_DECODE_ONLY`）、`MAIN_D_STORE_ROLE`（`kv_consumer`）、
  `MAIN_D_MAX_NUM_SEQS`（256）、`MAIN_D_GPU_MEM_UTIL`（0.93）、`MAIN_P_GPU_MEM_UTIL`（0.90）、`MAIN_MAX_BATCHED_TOKENS`（8192）。
  需要 `INST_PORT`、P 的 `INST_BOOTSTRAP_PORT`、`GROUP_HOSTS`、`MODEL_PATH`。
- P：`MultiConnector[MooncakeStoreConnector kv_both, MooncakeConnector kv_producer]`（store 在前：挂载段时持有 GIL，
  P 的 bootstrap 必须在它之后启动）；`--enforce-eager`、prefix caching、`max-num-seqs 128`。
- D：`MultiConnector[MooncakeConnector kv_consumer, MooncakeStoreConnector kv_consumer]`；`--attention-config FLASHMLA_SPARSE_DSV4`、
  `--moe-backend marlin`、`FULL_DECODE_ONLY` capture 到 256。
- 环境要点：`VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0`（否则稠密 FP8 线性层走 FlashInfer 0.6.13 的 DeepGEMM，缺 cubin，
  报 `Assertion failed: !cubin.empty() || isPathValid(path_)`；设 0 后与参考一样选 `DeepGemmFp8BlockScaledMMKernel`）、
  `PYTHONHASHSEED=0`（多个 P 的 store key 一致）、`VLLM_HOST_IP`、`VLLM_SERVER_DEV_MODE=1`（冒烟需要 `/reset_prefix_cache`）；
  cc1d020 没有 `--prefix-cache-retention-interval`，只读 `VLLM_PREFIX_CACHE_RETENTION_INTERVAL`。
- 代理 `mc_proxy.py`：25.181 `/dockerdata/pd_swe_perf_run2/proxy/pd_proxy.py` 原样 + `X-PD-Route` 固定路由 + 日志字段；
  `--prefill-routing session`（按 `X-Correlation-ID` 粘性）、`--decode-routing least_loaded`（按在途请求字节）。
  用 `/dockerdata/.vllm/bin/python` 运行。
- store：`store_12n.sh`（standalone master + pool owner，700 GB），`VLLM_PYTHON=/dockerdata/.vllm/bin/python`（用该环境的 mooncake 二进制）。

### 2.4 关于"D 写 decode KV"

main 的 MooncakeStoreConnector **不能写 decode KV**：`kv_consumer` 角色从不保存；`kv_both` 也只保存 prefill 段
（请求跟踪止于 `prefill_end_tokens`，没有 `save_decode_cache` 之类开关）。试验中 D 用 `kv_both` 生成 2 × 1,500 token，
store 写入为 0。参考实验传给 D 的 `save_decode_cache` / `enable_lookup` 在该 commit 不存在、被忽略
（其 D 的 8.7 GB `save_put` 来源未查明）。

D 侧 store 仍然有用：`kv_consumer` 角色会对每个请求做 lookup（试验中 `lookup_exists` 有计数），被抢占的请求重新调度时
MooncakeConnector 已不再匹配，MultiConnector 会改由 store 加载其 prompt KV，而不是本地重算——这正是 §1 第 1 点要的恢复路径。
正式实验保持 `MAIN_D_STORE_ROLE=kv_consumer`。

## 3. 试验结果（1P1D，P = 130.71，D = 129.243，100 GB store）

| 项 | 结果 |
| --- | --- |
| P（TP8 + EP8，eager，prefix cache） | `DeepGemmFp8BlockScaledMMKernel`；KV 18.45 GiB / GPU，**870,338 token** |
| D（TP8 + EP8，`FULL_DECODE_ONLY`，prefix cache） | KV 21.74 GiB / GPU，**1,025,657 token**（参考报告的 TP8 D 为 566,640；上一轮 Unified KV 分支的 TP8 D 为 848,455） |
| 启动时间（JIT 缓存热） | 约 2 分钟 |
| 短问答 | 正确（巴黎），0.78 s |
| 9K 两轮 | 两次都正确；第二次 P 本地前缀命中 8,960 token，5.77 → 2.87 s |
| store reset 后命中 | 21,760 / 21,821 token 从 store 加载，与上一轮一致 |
| P→D MooncakeConnector | 每 10 s 统计窗口 8 次成功传输，约 147 MB / 次，约 10 GB/s / worker，0 失败 |
| P / D 错误 | 0（修正后） |

试验现场：130.71 / 129.243 的 `/dockerdata/ukv3m/agentx_repro/runs12n/main_trial/`。

## 4. 新 session 的执行步骤

### 4.1 环境分发（约 30 min）

1. 以 130.71 为源，把 `/dockerdata/vllm`（含两处修正与编译产物）、`/dockerdata/.vllm`、`/root/.cache/flashinfer`
   分发到其余 10 台；校验修正后两个文件的 md5 与 130.71 一致；`/dockerdata/.vllm/bin/python -c "import vllm, mooncake"`。
2. 每台都已有 `/tmp/killvllm.sh`（按命令字段匹配 `VLLM::*` 与 `vllm ... serve`，先 TERM 后 KILL；**不要用 `pkill -f`**，
   它会匹配并杀掉执行它的 ssh 会话自身）。

### 4.2 编排改造（约 1 h）

`run_case_12n.py` 现在每个实例分片都启动 `start_inst.sh`。加 `UKV_STACK=main`：

- 分片改为 `start_main.sh <role>`，传 `INST_PORT`、`INST_BOOTSTRAP_PORT`（Pᵢ = 8998 + i，已在拓扑里）、`GROUP_HOSTS`、
  `MODEL_PATH` 与全部 `MAIN_*`（`PART_ENV_KEYS` 需加前缀 `MAIN_`）。
- 代理走 `mc_proxy.py` 分支（已有，`UKV_PD_CONNECTOR=mooncake`），python 用 `/dockerdata/.vllm/bin/python`；
  store 脚本的 `VLLM_PYTHON` 同样指向该环境。
- 只支持单机 TP8 实例的布局（A：2P2D、B：3P1D）。C（PP4×TP2）需要给 `start_main.sh` 加 PP 参数、并为同机多实例错开
  `VLLM_PORT`（现固定 20000 / 30000）与 bootstrap 端口，暂不做。
- 分析：`analyze_12n.py` / `extract_bn_12n.py` 的 NIXL 字节计数在 main 上为 0；P→D 传输量改从 P 日志的
  `KV Transfer metrics: MooncakeConnector={... 'Num successful transfers', 'Avg MB per transfer' ...}` 累加。
  `run_case_12n.py` 已有 AIPerf record processor 看门狗（`entered FAILED state` 即中止该档），保留。

### 4.3 冒烟（三组并行，约 30 min）

每组 4 台起 A 布局（2P2D），`smoke12n.sh` 的 16 并发 180 s + 正确性 / store 命中；`UKV_OVERRIDE_ENV` 里放 `AGX_GRACE=120`。
判据：三项检查通过、0 交接失败、0 引擎错误。

### 4.4 正式实验（建议矩阵，每轮三组并行）

所有组：`MAIN_KV_DTYPE=fp8_ds_mla`，分块 8192，store 700 GB，窗口 1800 s + grace 600 s，D `max-num-seqs` 256
（参考实验口径；上一轮为 128，若要与上一轮直接对照则另设）。

| 轮 | A 组 4 台 | B 组 4 台 | C 组 4 台 | 每轮耗时 |
| --- | --- | --- | --- | --- |
| 1 | 2P2D baseline（参考 D 配置：prefix 开、EP8、`FULL_DECODE_ONLY`）p128 → p256 | 2P2D，D prefix 关（`MAIN_D_PREFIX_CACHE=0`） | 2P2D，MoE-TP（`MAIN_EP=0`，P、D 都关 EP） | 约 5 h |
| 2 | 2P2D，`MAIN_D_CG_MODE=FULL_AND_PIECEWISE` p128 → p256 | 3P1D baseline p128 → p256 | 2P2D baseline p32 → p64 | 约 5 h（p32/p64 约 2.5 h） |

- 回答的问题：轮 1 的 A 组直接对照参考报告的 1P1D / 2P1D / 1P2D（同一份代码与交接方式），检验"2P2D 不应低于 1P1D"；
  B、C 组和轮 2 的 A 组分别给出前缀缓存、MoE EP/TP、cudagraph 模式三项单独的影响（相对轮 1 的 A 组）。
- 每档关注：窗口内吞吐、TTFT/ITL、D 抢占次数、D 本地重算（D 日志 prompt throughput 是否非 0）、D 的 store lookup/load
  次数、P→D 传输量与失败数、"P 已完成 prefill、在等 D"的下界（见上一轮报告的定义）。

## 5. 风险与已知问题

1. **store pool owner 偶发启动后自停**：`store_12n.sh` 会重试，但首次失败要等 10 分钟超时（上一轮 A p128、C p64 各遇到一次）。
2. **AIPerf record processor 偶发错过 dataset 通知**（上一轮 B/C p64 首跑）：看门狗会中止该档，需要重跑。
3. **进程组初始化偶发卡死**（上一轮 C p32 首跑，PP4 的 `new_group`）：本轮只用单机 TP8，风险低。
4. **D 的 `max-num-seqs` 256 在 TP8 D 上远超 KV 能装下的长请求数**：若仍出现大量抢占，看 store 是否接住了恢复
   （D 的 store `load` 计数）；若 store 也接不住，再考虑限流。
5. **参考实验的若干现象未复现**：D 写 decode KV（main 不支持）、MultiConnector Prometheus 断言在参考 P 上未触发。
   结论里需注明本轮 D 不写 decode KV。
6. warmup 串行，p256 的 warmup 约 1.5–1.8 h，是每档耗时的大头。

## 6. 执行记录

### 6.1 环境分发（20:37–20:43）

- `setup/copy_main.sh SRC DST`：只传 §2.1 的软件（`/dockerdata/vllm`、`/dockerdata/.vllm`、FlashInfer 与其他 JIT 缓存
  `/root/.cache/vllm`、`/root/.triton`、`/root/.nv`、`/tmp/torchinductor_root`），大文件 8 路 + 其余 1 路 tar-over-ssh；
  `setup/fanout_queue.sh` 加 `COPY=` 选择拷贝脚本。130.71 / 129.243 为源，10 台约 35 s 完成（每台约 10 s）。
- 偏差：两台源并不完全一致——差别只在 `__pycache__`（无害），但 JIT 缓存各自只有本机角色的条目
  （130.71 跑过 P、129.243 跑过 D），两条分发链各继承一半。补做：两台的缓存目录都向其余 11 台合并一次（缓存按内容寻址，合并安全）。
- `setup/verify_main.sh`：12 台的树与 venv 文件数 / 字节数（排除 `__pycache__`）、两处修正与 `_version.py` 的 md5、
  树内全部 `.so` 的 md5、两台源的缓存文件全部在位、`import vllm, mooncake` 指向 `/dockerdata/vllm` 与该 venv——全部 OK。

### 6.2 编排改造

- `run_case_12n.py`：`UKV_STACK=main` 时分片改起 `start_main.sh <role>`，导出 `MAIN_*`；非单机 TP8 的布局直接拒绝；
  代理走 `mc_proxy.py` 并加 `--handoff-log`（`handoff.jsonl`：P 返回时刻、D 首块时刻）；`status.json` 记 `stack` 与 `MAIN_*`。
- `run_group.sh`：`UKV_STACK=main` 时 `VLLM_PYTHON` 改为 `MAIN_VLLM_PYTHON`（代理、store 二进制、冒烟 hook 同用 main 的 venv）。
- `common12n.env`：`MAIN_VLLM_PYTHON=/dockerdata/.vllm/bin/python`、`MAIN_KV_DTYPE=fp8_ds_mla`；`start_main.sh` 的
  `MAIN_KV_DTYPE` 默认值也改为 `fp8_ds_mla`。
- `kv_sampler_12n.py`：加采 `vllm:prompt_tokens_by_source`（`source="local_compute"` 在 D 上即本地重算）与 `vllm:generation_tokens`。
- `analyze_12n.py`：解析 P / D 日志的 `KV Transfer metrics`（MooncakeConnector 的传输次数——每个 TP worker 计一次——、
  GB = Σ 次数 × 平均 MB、失败 / 过期；store 子连接器各操作计数），整段与发送窗口各一份；`handoff_wait`
  （P 返回距收到、D 首块距 P 返回）；每实例 prompt token 来源拆分与 store 操作（D 也算）；交接失败另加 Mooncake 的
  `Sending to … failed`、`expired before sending`、`Timeout waiting for P side ready` 等。
- `extract_bn_12n.py`：NIXL 字节计数为 0 时，P→D GB 序列改用 P 日志的 MooncakeConnector 行（`xfer_source`）；加 D 本地重算序列 `d_recompute`。
- 上一轮 A p32 用新分析脚本重跑，结果与原报告一致（窗口 488 tok/s）。
- `setup/status12n.sh`（三组进度一屏）、`setup/launch_main_formal.sh`（每组在自己的四台上串起轮 1、轮 2）。

### 6.3 冒烟（20:44–21:14，三组并行，各台 `runs12n/main_smoke/{A,B,C}/`）

与计划的差异：三组都起 2P2D，但各用自己轮 1 的配置（A baseline、B `MAIN_D_PREFIX_CACHE=0`、C `MAIN_EP=0`），
顺带验证轮 1 的三套参数（各台 `non-default args` 已核对生效）。另：首次下发命令被执行了两次、本地 ssh 被后台子 shell
占住，A、B 由两次各起一组，C 手动补起（20:49）；后续下发改为 `( … & )`，ssh 立即返回。

| 项 | A baseline | B D prefix 关 | C MoE-TP（EP 关） |
| --- | ---: | ---: | ---: |
| 三项检查 | 通过 | 通过 | 通过 |
| P / D KV token | 870,338 / 1,025,657 | 同 A | 870,403 / 1,025,657 |
| P0 冷 prefill 16K / 64K / 128K | 4.84 / 20.56 / 44.16 s | 4.84 / 20.63 / 44.30 s | 3.74 / 16.21 / 35.46 s |
| 热前缀 64K + 6K | 2.22 s | 2.22 s | 1.82 s |
| warmup（14 条） | 627 s | 619 s | 573 s |
| 窗口 tok/s、TTFT、ITL | 75.5、4.87 s、14.3 ms | 75.6、4.86 s、14.3 ms | 81.7、4.59 s、12.4 ms |
| P→D 传输 / 失败 | 360 次 195 GB / 0 | 360 / 0 | 360 / 0 |
| D 抢占 / 本地重算 token | 0 / 0 | 0 / 0 | 0 / 0 |
| 引擎错误 | 0 | 0 | 0 |

- 判据（三项检查、0 交接失败、0 引擎错误）三组全部满足。D 的 prompt token 全部来自 `external_kv_transfer`。
- MoE-TP 的 P prefill 比 EP8 快约 20–25%（与上一轮 Unified KV 分支 MoE-TP 的 3.71 / 16.06 / 35.13 s 接近），D ITL 也低约 13%。
- p16 无抢占，A、B 的差别（D 前缀缓存）不起作用，两组数字几乎相同（工作负载确定、seed 42）。

### 6.4 正式（21:15 起，`runs12n/main_formal/r{1,2}_{A,B,C}/`）

`setup/launch_main_formal.sh`：每组轮 1 完成后在同一组机器上直接接轮 2（A：`A_base` → `A_fap`；B：`B_dpc0` → `B_3p1d`；
C：`C_ep0` → `C_base` p32/p64）。窗口 1800 s + grace 600 s，store 700 GB，D `max-num-seqs` 256。

- 21:15:14 三组同时起 p128；三个 store 首次即起成功，四个实例 KV 与冒烟一致，21:25 时 warmup 8–10 / 131、0 错误。
- **中断（21:25–21:50 之间）**：12 台全部失联——容器内 sshd（36000、36022）、vLLM 端口、store 端口全部关闭，ping 通、
  22 端口（宿主机）拒绝本机密钥与密码。21:55 复查仍如此。同一时段 25.181 的容器也被重建（36000 可登录，`/dockerdata` 为空）；
  25.81、131.87 仍在线但 GPU 被其他任务占满。判断为太极任务 `task_jiazhimi_20261102232353_2dc81a43`（2026-11-02 23:23 起）
  被结束或抢占。轮 1 的 p128 停在 warmup，**正式实验没有产出数据**；冒烟数据已在本机 `agentx_12node_20261103/data/main_smoke/`。
- 已备好的报告生成：`setup/collect_main.sh`（在头节点跑分析并拉回 JSON）、`build_main_report.py`
  （→ `report_agentx_12node_main.html`，冒烟数据已试渲染）。

### 6.5 恢复步骤（12 台重新可用后）

1. 起 36022 sshd：本机 `/root/.ukv12/pssh.sh IP …`（36000 密码登录）在每台写 `/etc/ssh/agent_keys/authorized_keys`
   （本机公钥 + `/root/.ukv12/oldkeys.pub`）并起 `sshd -p 36022 -o AuthorizedKeysFile=/etc/ssh/agent_keys/authorized_keys`；
   重建 `/tmp/killvllm.sh`（内容见 §4.1，按命令字段匹配，不用 `pkill -f`）。
2. 看 `/dockerdata` 是否保留：
   - 保留：只缺 `/root`、`/tmp` 下的东西——uv Python（venv 的解释器）、JIT 缓存、`/tmp/torchinductor_root`。
     uv Python 从 25.81 / 131.87 拷；缓存可不拷（首启慢几分钟）。然后 `setup/verify_main.sh` 全部 OK 即可直接 `launch_main_formal.sh`。
   - 清空：权重（806 GB）、数据集、tokenizer 可从本机（128.166）或 25.81 / 131.87 分发（`copy_node.sh`）；
     `aiperf-venv`、uv Python 从 25.81 / 131.87；**main 的 cu129 venv 已无来源**（25.181 被清空；本机 `/dockerdata/.vllm`
     是 torch 2.11.0+cu130，12 台驱动 535 不能跑 CUDA 13），需要按 cu129 重建 venv 并重新取得 cc1d020 的编译产物，再重做冒烟。
3. 重跑 `setup/launch_main_formal.sh`（先删或改名各头节点上残留的 `runs12n/main_formal/r1_*`，否则脚本拒绝覆盖）。

更正：§6.4 说 25.181 的 `/dockerdata` 被清空，是误判——该卷 `df` 只显示 4 KB，但目录内容完整（cu129 venv、cc1d020 树、
权重、数据集、参考报告都在），所以 main 的 venv 并未丢失。

### 6.6 改用 4 台（32 卡）续跑（2026-11-03 22:38 起）

用户重启了任务中的 3 台（新实例 `8b1d89fea1a1a11b01a1a1d91bec0066`，旧实例 21:46:34 结束），加上空闲的 25.181，组成一组
`GROUP_M_HOSTS`：**P₀ 25.181（头：store / 代理 / AIPerf）、P₁ 26.15、D₀ 25.88、D₁ 128.37**，均为 8×H20-3e、驱动 535.247.01、
8 个 RDMA bond 口、2.2 TB 内存。用户选定只跑 **2P2D baseline（A_base）p128 → p256**。

- 登录：3 台新容器的 36000 口令已变（页面标注“请勿传播”，未读取）。改为在 launcher 的 code-server 终端里执行一行
  `curl …/setup.sh | bash`（本机临时 HTTP 服务，只含公钥），在 36022 起只认密钥的 sshd、写 `/tmp/killvllm.sh`；
  再从 launcher 用任务公钥经 36000 引导两台 worker；25.181 的 `authorized_keys` 补任务公钥。四台互通。
- 基线树：25.181 的 `/dockerdata/vllm` 是参考实验的树（带本地补丁），**不改动**；按 §2.1 另建 `/dockerdata/vllm_main`
  （该树的编译产物 + `git archive main` + 删 7 项本地补丁文件 + `main_baseline_fixes.patch`），修正后两文件 md5 与 12 台一致，
  `marlin_moe.py` / `deepseek_v4/nvidia/model.py` / `v1/engine/core.py` 与 `git show main` 一致。`start_main.sh` 以
  `PYTHONPATH=$MAIN_TREE`（默认 `/dockerdata/vllm_main`）优先于 venv 的 editable 路径导入；不设时 25.181 仍导入原树。
- 分发：`setup/copy_main4.sh`（权重、数据集全量；AIPerf tokenizer 仓库只拷 < 64 MiB 的文件；venv、uv Python、JIT 缓存），
  25.181 为源扇出，每台约 280–300 s；AIPerf venv（0.12.0，与 131.87 逐字节一致）从 25.81 拷到头节点。
  四台 `verify_main.sh`（参照改为 25.181、树改为 `vllm_main`、`PYTHONPATH` 导入）全部 OK；权重 864,739,856,896 字节四台一致。
  顺带修正：`verify_main.sh` 字节合计原用 `printf "%d"`，mawk 在 2^31 处截断，大目录的字节比较实际失效（文件数与 .so md5 仍有效），改为 `%.0f`。
- 脚本：`run_case_12n.py` 加 `--group M`，ssh 加 `UserKnownHostsFile=/dev/null`（重建的容器主机密钥会变；`store_12n.sh` 同）；
  `status12n.sh` / `collect_main.sh` / `launch_main_formal.sh` 认 M（`launch_main_formal.sh M` 只跑 `A_base` 一轮）。
- 参考报告已取回本机 `agentx_12node_20261103/mooncake_ref/report_agentx_pd_store_pro_layouts_xnode.{md,html}`：
  AIPerf 含 grace 的输出吞吐 1P1D p128 / p256 = 397.2 / 421.0，2P1D 446.3 / 479.5，1P2D 491.0 / 513.1 tok/s。
- **23:21 用户要求以 28.12.25.175 代替 25.181。** 以 25.181 为头的冒烟在 23:16:48 已被 SIGTERM（非本会话发出）正常拆除。
  25.175 是另一个太极任务（`task_jiazhimi_20261030233157_89eadf7b`，单容器）的 launcher，同样经 code-server 终端引导 36022 sshd。
  其 `/dockerdata/.vllm` 是用户自己的另一套环境（torch 2.11.0+cu130、vLLM `gcca7c8a04`、FlashInfer 0.6.12、无 mooncake），**不改动**；
  权重与本组逐字节一致（同 snapshot）不再拷。从 26.15 旁路安装：venv → `/dockerdata/.vllm_main`（另起路径的副本，
  `sys.prefix` 解析正确、torch cu129），`vllm_main`、uv Python（25.175 原本没有）、数据集、tokenizer 小文件；
  JIT 缓存只拷 FlashInfer `0.6.13` 子目录与按内容寻址的 triton / nv / deep_gemm，全部 `tar --skip-old-files`（不覆盖任何已有文件，
  ComputeCache 的 `index` 保留用户版本）；AIPerf venv 从 25.81。另三台 `/dockerdata/.vllm_main` 为指向 `/dockerdata/.vllm` 的链接，
  `start_main.sh` / `MAIN_VLLM_PYTHON` 统一用 `/dockerdata/.vllm_main/bin/python`。
- 组 M 改为 **P₀ 25.175（头）、P₁ 26.15、D₀ 25.88、D₁ 128.37**；四台 `verify_main.sh`（参照 26.15）OK，36022 四台互通，25.181 不再使用。
- 冒烟首跑（23:33，`runs12n/main4_smoke/M/M2p2d_base_p16`）：四实例 KV 与 12 台一致（P 870,338、D 1,025,657 token），
  三项检查与 P0 冷热 prefill 通过；AgentX 阶段 AIPerf 启动即失败（`IncompleteSnapshotError`）——`copy_main4.sh` 为省空间
  只拷了 tokenizer 仓库 < 64 MiB 的文件，而离线 AIPerf 0.12 要求缓存 snapshot 完整（缺 46 个 safetensors 即拒绝）。
  从 25.181（只读）把完整仓库（116 个文件、294 GB）拷到头节点 25.175，离线加载通过；`copy_main4.sh` 改为
  `WITH_TOKENIZER=1` 时整仓拷贝、否则不拷。00:08 只重跑 AgentX 阶段（`M2p2d_base_r2_p16`，无 hook）。
- 冒烟复跑结果（00:08–00:28）：AgentX 16 并发 180 s 完成 21 / 取消 1 / 错误 0，窗口 72.3 tok/s、TTFT 4.44 s、ITL 14.7 ms
  （12 台冒烟 A 组 75.5 / 4.87 / 14.3）；P→D 320 次 191.8 GB、0 失败；D 抢占 0、本地重算 0；四实例启动 0 错误、KV 与 12 台一致。
  连同首跑的三项检查，冒烟判据满足。（同时 25.181 上有与本实验无关的 vLLM 任务在跑，00:41 起，用的是仓库 `.venv`，未触碰。）
- **00:49:34 正式开跑**：`setup/launch_main_formal.sh M` → `runs12n/main_formal/r1_M/`（头 25.175），`A_base` p128:1800 → p256:1800，
  窗口 1800 s + grace 600 s，store 700 GB，D `max-num-seqs` 256。预计 p128 约 02:55、p256 约 05:30 结束。
- p128 在窗口第 ~20 分钟（D₀ 02:10:26、D₁ 02:12:04）整体停住，直到 grace 结束；p256 按用户要求于 03:54 中止（warmup 103/247，拆除正常）。
  现场数据拷到本机 `agentx_12node_20261103/data/main4_p128_stall/`。

### 6.7 p128 停住的分析（2026-11-04 03:55 起）

结论：不是 P↔D MooncakeConnector 的双向等待，而是 **D 调度器自身**先“雪崩式抢占”、再“队头阻塞”卡死；P 持有 KV 只是 D 不再接纳新请求的结果。

| 证据 | D₀ | D₁ |
| --- | --- | --- |
| 停住前一刻的抢占计数跳变（10 s 内） | 13 → 46（+33，Running 34 → 1） | 191 → 264（+73，KV 99.9% → 6.3%） |
| 随后被重新接纳为 store 异步加载的请求（deferred） | 31 | 43 |
| 紧接着完成的 store `load_get` 次数 | 149 + 99 = 248 = 8 rank × 31 | 179 + 165 = 344 = 8 rank × 43 |
| 此后 20 分钟：抢占 / load / lookup / P→D 交接 token | 全部冻结 | 全部冻结 |
| 此后 Running | 1（幸存请求继续解码 ~67 tok/s 至 ~02:20） | 1 → 0 |

1. **触发：雪崩式抢占**。main 在“KV consumer + 多个在途 batch（异步调度或 PP）”时开启 `defer_block_free`（D 日志：Asynchronous scheduling is enabled）：
   被抢占请求的块要等在途 step 完成才还给块池。调度 RUNNING 请求时 `allocate_slots` 失败就抢占末尾请求并立即重试，
   但刚抢占的块还没回池，重试仍失败，于是一路抢占到只剩队首——D₀ 一步抢掉 33/34、D₁ 抢掉 73（块回池后 KV 掉到 6%）。
   第 10–20 分钟“抢占集中”正是这些雪崩。
2. **被抢占的请求立刻以 store 命中重新接纳**为异步加载（`WAITING_FOR_REMOTE_KVS`，预留整段 prompt 的块，KV 回到 85–90%），
   加载全部完成且 0 失败（`load_get` 次数恰为 8 × deferred 数）。所以 deferred 的 74 条等的不是 P，而是**已经加载完的 store KV**。
3. **卡死：队头阻塞**。D 停住后 store lookup 计数归零——而每次调度器看到 capacity 队列里的新请求都会发一次 lookup RPC
   （停住前约每 step 一次）。调度器先遍历 `skipped_waiting`（deferred 所在），未完成的会被跳过，只有“已完成加载、被提升
   后在 `allocate_slots` 失败而 `break`”才会让它永远到不了 capacity 队列。因此：队首某个已提升的请求分配失败，它后面那些
   已加载完、尚未被提升的请求占着块，调度器既不提升它们也不抢占它们，D 永远不再前进。
   **尚未证实**的一环：该队首请求为何分配失败——按其已生成 token（≤ ~13K）估算应能放进 D₀ 剩余的 ~9.6%；watermark 为 0。需运行时状态确认。
4. **P 侧**：所有 P 响应都是 200；P 的 KV（48% / 76%）是已 prefill、但 D 再也没去接纳的请求（D 的 capacity 队列从未被访问，
   没有发起拉取）。`VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=10800`（上游默认 480）只决定 P 何时放弃这些块，不是卡死原因。
   另记一个潜在风险（本次数据未牵涉）：P 每个 worker 只有 20 个发送协程，每个协程等整批请求就绪、最长等到该超时；
   在“D 先预留”下若批中有永远不会就绪的 transfer_id，会队头阻塞后续拉取。
5. `prompt_tokens_by_source` 只记录首次 prefill，抢占后的重算不计入，所以 D 的 `local_compute` 恒为 0 不能说明没有重算。

**为什么参考实验的 1P1D 没有遇到（04:10 补查）——本计划 §0 / §2.1 的前提是错的**：参考实验（25.181，10-22 至 10-26）
跑的不是 cc1d020。其 D 日志为 `vLLM v0.30.1rc1.dev63+gbbc4ddeca`（分支 `tp6-ep6-step2`，上游 2026-09-24 的提交）；25.181 的树
到 **10-27 15:42** 才切到 cc1d020（git reflog），即参考实验之后。cc1d020（2026-07-05）是 bbc4ddeca 的祖先，**旧 3,463 个提交**。
bbc4ddeca 已包含上游修复 **#49675「[Bugfix][Core] Stop zero-progress preemption cascades for deferred KV frees」（2026-09-11）**：
抢占循环里若受害者的块只能延迟释放就 `break`、不再抢占（另有 `has_pending_block_frees()` 时 `break`），正是本次的触发点。
参考实验各档 D 抢占 0–12 次 / 窗口、没有雪崩，与此一致。参考实验还用的是 Model Runner V2（D 日志 `model_runner.py`），
而 cc1d020 上我们用的是 V1（`gpu_model_runner.py`）。所以“main baseline 与参考实验同一份代码、只差交接方式”并不成立。
#49675 的 scheduler 改动对 cc1d020 不能直接打上（hunk 1 冲突），手工移植约 10 行。

**第三处修正（04:20，用户选定）**：`agentx_12node_20261103/main_baseline_fix3_pr49675.patch`——手工移植 #49675：抢占循环先选受害者，
`_request_blocks_can_be_freed()` 为假（块只能延迟释放）就 `break`、不抢占；`_free_request_blocks` 共用同一判定。
- 验证（本机 cc1d020 干净树副本 + `/dockerdata/.vllm`，CPU）：移植 #49675 新增的 `test_allocation_retry_waits_for_fence_then_succeeds`
  （fcfs / priority 两例；`tests/v1/core/utils.py` 的 `scheduling_policy` 参数手工补上）——未打补丁时 2 例失败、打补丁后通过；
  `test_deferred_block_free.py` 13 例全过。`test_async_scheduler.py` + `test_scheduler.py` + `test_deferred_block_free.py` 合计：
  打补丁前 38 失败 / 107 通过，打补丁后 36 / 109，**补丁没有引入任何新失败**；共同的 36 例是本机环境问题（transformers 版本导致
  多模态 / encoder-cache 用例 import 失败），与补丁无关。
- 部署：组 M 四台 `/dockerdata/vllm_main/vllm/v1/core/sched/scheduler.py` 由 main 原文件（`9afb77e7…`）打成 `ab26b682…`，
  与本机测过的文件逐字节一致；`verify_main.sh` 的 md5 清单加入 `scheduler.py`，四台树 / venv / .so / 三处修正一致
  （差异只在 JIT 缓存条目）。
- 04:26:22 重跑：`launch_main_formal.sh M`，标签 `A_base_pr49675`，p128:1800 → p256:1800；停住的那一轮改名保留为
  `runs12n/main_formal/r1_M_cc1d020_stall/`。判据：窗口第 10–20 分钟 D 不再出现一步几十次的抢占，D 的 deferred 能被消化。

**TP8 2P2D + #49675 结果（04:26–08:52，现 `runs12n/main_formal/tp8_fix3_M/`）**：

| 档 | 窗口 tok/s | 含 grace | TTFT 均值 | 完成 / 取消 / 错误 | D 抢占 |
| --- | ---: | ---: | ---: | ---: | ---: |
| p128 | **886.7** | 727.0 | 29.9 s | 1,806 / 3 / 0 | 88 + 88，无雪崩 |
| p256 | 241.9（5 分钟窗：568 → 548 → 220 → 95 → 20 → 0） | 180.7 | 119.9 s | 390 / 230 / 0 | 25 + 30 |

- p128 全程稳定，是参考 1P1D（397）的 2.2 倍、1P2D（491）的 1.8 倍。
- p256 后半段归零：不是雪崩，而是第二个调度死锁——异步加载完成的请求占着显存、队首分配失败即 `break`、它们又不可抢占。
  这次 P 也中招（P 运行 0、等待 ~200、KV 82–88%、两台 P 都有未放行的 store 加载），D 运行 34 → 2、deferred 71。
  该缺陷此前已在 headrb1_fix 上诊断并修复（`agentx_3modes_20261031/EXPLAIN_sched_async_load_deadlock_fix.html`，commit `ba12e7a79b`），
  其中写明 main 逐环相同。上游 cc1d020 → bbc4ddeca 之间没有针对它的修复（最接近的 #57104 只处理 MTP）。

### 6.8 PP2×TP4 2P2D（2026-11-04 12:10 起，用户要求）

- 布局（用户选定“一套服务、一个代理”）：两对主机，每对放一个 P、一个 D，都是 PP2×TP4，stage k 在该对的第 k 台：
  P₀ / D₀ 在 25.175 + 26.15，P₁ / D₁ 在 25.88 + 128.37；P 用每台 GPU 0–3，D 用 4–7（同 3-modes 模式 2/3 的放置）。
  代理与 TP8 那轮相同（P 按会话粘性、D 按在途字节），P、D 可跨组配对。
- **第四处修正（用户选定）**：`main_baseline_fix4_stall_evict.patch`——移植 headrb1 的死锁修复：① 等待队列里分配失败的请求
  若已持有已加载前缀的显存，就跳过它继续往后看，而不是 `break`；② 连续 `VLLM_SCHED_STALL_EVICT_S`（默认 10 s）无运行、
  无调度且有加载完成的等待请求时，释放其中持有最多的一个。与 ba12e7a79b 的差别：去掉 Unified KV 专用调用；被释放的请求若
  **从未运行过**（`num_preemptions == 0`）按新请求放回 `WAITING`，否则 `PREEMPTED`，都不计抢占数——按工作区里更新版单测
  `test_stalled_load_eviction.py` 的约定（V1 runner 下把从未运行的请求标成 PREEMPTED 会被当作“恢复”请求，worker 上没有其状态）。
  验证：该单测 4 例修复前失败、修复后通过；async-scheduler / scheduler / deferred-free / kv_connector 生命周期等套件合计
  修复前 41 失败 / 142 通过、修复后 37 / 146，没有新失败（共同失败均为本机 transformers 版本导致的多模态 import 问题，另有
  `test_multi_example_connector_consistency` 修复前后同样失败）。四台 `scheduler.py` 由 `ab26b682…` 打成 `36687a77…`。
- cc1d020 对该布局的支持（已查代码）：MooncakeConnector 按 (tp_rank, pp_rank) 注册，D 的 stage k 只向 P 的同号 stage 拉取；
  多机 TP/PP 时所有 rank 向 `master_addr`（即 stage 0 主机）上的 bootstrap 注册；MooncakeStore 的 key 带 tp / pp rank 命名空间，
  lookup 要求各 PP stage 的 key 都在才算命中——P、D 同为 PP2×TP4、层切分相同，P 存的 stage k 正是 D 的 stage k 要读的。
  V1 runner 下 PP2 的在途 batch 数 = 2，D（以及 kv_both 的 P）仍开 `defer_block_free`，由第三、四处修正覆盖。
- 脚本：`start_main.sh` 读 `INST_TP / INST_PP / INST_HOSTS / INST_NODE_RANK / INST_GPUS / INST_MASTER_PORT`，PP>1 时加
  `--pipeline-parallel-size --device-ids --nnodes --node-rank --master-addr --master-port`（非 0 rank `--headless`）及
  `GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0`（同 3-modes）；TP8 路径参数不变（已核对）。
  `run_case_12n.py` 加布局 E；`launch_main_formal.sh M` 现跑 `E_pp2tp4` p128 → p256。之前组 M 的两轮改名为
  `runs12n/main_formal/tp8_stall_M/`、`tp8_fix3_M/`。
- 12:23:41 冒烟首跑（`runs12n/main4_smoke/pp_M/`）启动即失败：stage 1 的四个 worker 都报
  `ZMQError: Address already in use (tcp://<stage-1 主机>:20000)`。多机实例的非头节点 worker 用 `get_open_port()` 开 TCP 消息队列，
  `start_main.sh` 沿用参考脚本固定了 `VLLM_PORT=20000/30000`，同机 worker 抢同一端口；单机 TP8 没有跨机消息队列所以无碍。
  改为 PP>1 时不设（并 unset）`VLLM_PORT`，TP8 路径不变。
- 12:27:40 冒烟复跑（`pp2_M/`）：store 首次被**上一轮冒烟拆除时的 `store_12n.sh --stop` 误杀**（按二进制路径 pkill，不区分属于哪一轮；
  我在上一轮 orchestrator 尚未退出时就重启了），等 10 分钟超时后第二次起成功。以后重启前先确认上一轮 `run_case_12n.py` 已退出。

| 冒烟（16 并发 180 s） | PP2×TP4 2P2D | TP8 2P2D（同组机器） |
| --- | ---: | ---: |
| P / D 每实例 KV token | 1,812,782 / 2,134,563（PP 两段取小：1,788,766 / 2,106,284） | 870,338 / 1,025,657 |
| P / D 每卡 KV 显存 | 19.59 / 23.07 GiB | 18.45 / 21.74 GiB |
| 三项检查 | 通过（本地前缀命中 8,960；store reset 后 21,760 / 21,821） | 通过 |
| P0 冷 prefill 16K / 64K / 128K、热前缀 64K+6K | 5.06 / 15.93 / 31.75 s、2.95 s | 4.84 / 20.56 / 44.16 s、2.22 s |
| 窗口 tok/s、TTFT、ITL | 68.2、4.10 s、17.5 ms | 72.3、4.44 s、14.7 ms |
| P→D 传输 / GB / 失败；D 首块距 P 返回 | 360 / 97.8 / 0；0.26 s | 320 / 191.8 / 0 |
| 引擎错误；停摆释放触发 | 0；0 | 0；— |

  - 每实例 KV 约为 TP8 的 2.08 倍（PP 每卡只存一半层，MLA latent KV 在 TP 各卡复制）；P→D 字节约减半（每次传输 TP4 份而非 TP8 份）。
  - PP2 的 D 上 `FULL_DECODE_ONLY` cudagraph 可用（cc1d020 V1 runner）。
- 13:06:29 正式开跑：`launch_main_formal.sh M` → `runs12n/main_formal/r1_M/`，`E_pp2tp4` p128:1800 → p256:1800。

### 6.8 打补丁后的结果（p128 完成，p256 收尾中）

**p128 不再停住**：D 全程无雪崩（05:40 前抢占为 0；KV 满后逐步抢占 38–88 次，deferred 峰值 26、随后消化到 0–3），
交接 0 失败，1806 完成 / 3 取消 / 0 错误，数据目录本机 `agentx_12node_20261103/data/main4_p128_fixed/`。

| 项 | 值 |
| --- | --- |
| 窗口输出吞吐 | **886.7 tok/s**（AIPerf 含 grace 727.0） |
| TTFT 均值 / P90 | 29.9 s / 67.0 s |
| ITL 均值 / P50 / P90 | 61.7 / 61.0 / 84.3 ms |
| D 运行均值（各 D） | 27.2 / 27.1（KV 均值 93%） |
| D 抢占（窗口累计） | 88 / 88（逐步，无单步雪崩；deferred 消化正常） |
| P 新计算 / D 生成 | 8,077 tok/s / 894 tok/s |
| P→D 交接 | 14,360 次（÷TP8 ≈ 1,795 请求）7,372 GB，0 失败 |
| 会话粘性 | 按 P 893 / 916 |
| warmup | 3,607 s（60 min） |

对照参考报告（1P1D / 2P1D / 1P2D，含 grace）：p128 输出 397.2 / 446.3 / 491.0 tok/s，TTFT 145.1 / 106.5 / 148.0 s，
ITL 47.2 / 54.0 / 30.2 ms。本轮 2P2D 含 grace 727.0 tok/s，约为 1P1D 的 **1.83 倍**、1P2D 的 1.48 倍（TTFT 29.9 s vs 145.1 s）；
两台 D 的 KV 均值 93%，容量仍是主要约束，但 store 加载让抢占后的请求恢复，不再塌陷。

p256（06:10 起）warmup 246/247，预计 09:40 前后完成窗口。

### 6.9 TP8 2P2D p256 带第四处修正重跑（2026-11-04 20:14–22:52，用户要求）

- 代码：不需要再部署。四台 `/dockerdata/vllm_main/vllm/v1/core/sched/scheduler.py` 仍是 §6.8 的 `36687a77…`，本机由
  `git show main:…`（`9afb77e7…`）依次打 `main_baseline_fix3_pr49675.patch`（→ `ab26b682…`）、`main_baseline_fix4_stall_evict.patch`
  复现出同一 md5；TP8 路径（`INST_PP=1`）与 PP2×TP4 共用该树（`start_main.sh` 的 `PYTHONPATH=$MAIN_TREE`）。头节点
  `scripts12n/` 与本机逐字节一致；启动参数、`env_overrides` 与第一次 TP8 p256（`tp8_fix3_M/A_base_pr49675_p256`）相同。
- `setup/launch_main_formal.sh` 加 `RUN_NAME`（运行目录，默认 `r1_<组>`）与 `R1_SPEC`（替换该组轮 1、跳过轮 2）：
  `RUN_NAME=tp8_fix4_M R1_SPEC="A A_base_fix4 - 256:1800" launch_main_formal.sh M` → `runs12n/main_formal/tp8_fix4_M/A_base_fix4_p256/`。
- 启动与 warmup 与第一次一致（P / D 870,338 / 1,025,657 token；warmup 6,712 s vs 6,685 s，逐 10 分钟进度相同）；窗口 22:10:57–22:40:57。

| 项 | 第一次（①–③） | 重跑（①–④） | PP2×TP4 p256（①–④） |
| --- | ---: | ---: | ---: |
| 窗口 tok/s（5 分钟窗） | 241.9（568 → 548 → 220 → 95 → 20 → 0） | **759.4**（566 → 785 → 801 → 810 → 837 → 758） | 801.0 |
| 含 grace / TTFT 均值 / ITL | 180.7 / 119.9 s / 58.7 ms | 653.1 / 145.0 s / 75.0 ms | 694.8 / 101.7 s / 100.5 ms |
| 完成 / 取消 / 错误 | 390 / 230 / 0 | 1,565 / 3 / 1 | 1,740 / 5 / 0 |
| D 抢占（窗口）/ D KV 均值 / D capacity 均值 | 55 / 97% / 117 | 211（每秒至多 3）/ 98% / 107 | 208 / 96% / 24 |
| P 等 store 空转（P-秒占比） | 73.2% | 9.4% | 0% |
| 停摆兜底触发 | — | P₀ 7、P₁ 6、D 0 | 0 |
| P→D 交接 / 失败；D 首块距 P 返回 | 599 请求 / 0；17.5 s | 1,521 请求 7,426 GB / 0；23.2 s（中位 8.4 s） | 1,897 / 0；3.9 s |

- **死锁消失**。P 上的停摆兜底在 22:20–22:42 触发 13 次（D 0 次），每次释放一个已加载 30K–246K token 的请求（候选 2–13 个）；
  以前两次为例，P 在“运行 0、排队 22–33、KV 76–80%”停了 10 s，释放后随即恢复 prefill。13 次只涉及 8 个请求，4 个被释放后从 store 重新加载、又再次被释放（最多 3 次），未成活锁。
  只有“跳过队首”不够：cc1d020 默认 `scheduler_reserve_full_isl=True`，接纳要求整段剩余 prompt 放得下，TP8 的 P 只有 0.87M token，
  长前缀加载完后可能每个候选都放不下尾部。PP2×TP4（P 1.79M token）两档没有走到这一步。
- **TP8 p256 是 D 容量受限**：D KV 98%、capacity 队列 107 条、D 合计约 58 条在跑（PP2×TP4 83），比 TP8 自己的 p128（886.7）低 14%，
  比 PP2×TP4 p256 低 5%；“P 已完成 prefill、在等 D”下界只在这一档明显为正（均值 14.8、峰值 53）。
- 1 个客户端错误：22:29:10 代理→D 的流式请求 `httpx.ReadError`（响应头之前、连接层），D 引擎无报错；交接、store 0 失败。
- 数据：本机 `agentx_12node_20261103/data/main_formal/{summary,bn,analyze,status}_A_base_fix4_p256.*`；报告
  `report_agentx_12node_main_detail.html` 新增橙色系列“TP8 2P2D 两项修复”（`build_main_detail.py` 的 `T8X`），正文相应更新。
- 2026-11-05 01:2x（用户要求）：报告只保留最终修复的两个配置——`build_main_detail.py` 的 `LAYOUTS` 删去 `T8F`（①–③，p256 卡死）与
  `T8S`（原始 cc1d020），TP8 p128 经 `FALLBACK` 复用 `A_base_pr49675_p128` 的数据（该档无死锁、停摆兜底 0 触发，与带 ④ 等价，
  报告口径提示中注明）；正文、图表说明、瓶颈与口径各节同步去掉修复前档位的描述。数据 JSON 全部保留在 `data/main_formal/`。

### 6.10 两组 3P1D 补测（2026-11-05 19:17 起，用户要求，只跑 p128）

| 配置 | 布局（组 M：25.175、26.15、25.88、128.37） | 代码 / runner | 运行目录 |
| --- | --- | --- | --- |
| TP8 3P1D（`B_3p1d`） | 布局 B：P₀ 25.175、P₁ 26.15、P₂ 25.88、D₀ 128.37，均为单机 TP8 | `vllm_main`（与 TP8 2P2D 相同，①–④），V1 | `runs12n/main_formal/tp8_3p1d_M/` |
| 混合 3P1D（`H_3p1d`） | 布局 H（组 N，见下）：27.241 + 27.103 上 P₀（GPU 0–3）与 D₀（GPU 4–7）均为 PP2×TP4（同布局 E 的一对）；P₁ 130.9、P₂ 24.230 为 TP8 | `vllm_main_ab`（①–⑤）+ ⑥，V2 | `runs12n/main_formal/hyb_3p1d_N/`（冒烟 `runs12n/main4_smoke/hyb_N/`） |

混合布局即用户给的 `placement_2p1d.pdf`（b）扩成 3P1D：两台组成一个 PP2×TP4 的 1P1D，另两台各一个 TP8 P，三个 P 共用一个 D。

**cc1d020 对“TP8 P → PP2×TP4 D”的支持（已查代码）**

- P2P 交接（MooncakeConnector）按层寻址、双方在线握手：D 发来各层名 / 地址，P 按 `(layer_name, 出现次数)` 对齐。
  cc1d020 只支持“P 的 PP 段数 ≥ D”：P 侧 `_align_transfer_regions` 对 D 段缺少的层直接报错；`resolve_need_send`
  只按 D 的 TP rank 数计数，D 第二段来拉取时 P 已释放块、新建的 `SendBlockMeta` 永不就绪，等满
  `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`（10800 s）。TP 方向：TP8 → TP4 时 D rank j 拉 P rank 2j、2j+1，MLA 副本只由偶数 rank 发送。
- **第六处修正**（第五处是 V2 的 `fp8_ds_mla` KV 形状，已在 `vllm_main_ab` 里）：`main_baseline_fix6_pr56033.patch`，上游 **#56033「Fix heterogeneous PP transfer completion」** 的连接器部分原样
  （7 个 hunk 只有行偏移、无冲突）：`MooncakeXferMetadata.remote_pp_size`；D 的 PP 段数 > 1 且与 P 不同时
  `allow_partial_layers`（P 只发 D 该段有的层）、`need_send *= remote_pp_size`。
  验证（本机 cc1d020 干净树 + `/dockerdata/.vllm`、GPU 0、`pytest-asyncio` 装在 `/tmp/pyasync` 不动环境）：
  `test_mooncake_connector.py` 修复前 26 过 / 1 败（新增用例），修复后 27 过。新增用例最后一条断言按 cc1d020 的区间语义改为两段
  （测试用 OPT 非 MLA，cc1d020 把每块拆成 K、V 两个区间；上游写用例时的版本只拷一段；DSv4 为 MLA 不拆分），前面关于
  “D 两段都拉完才释放、无共享层的一段为空拉取”的断言未改且通过。
  部署：四台 `/dockerdata/vllm_main_ab/.../mooncake_connector.py` 由 `d17e09b4…` 换成 `a49f044f…`（原文件留 `.orig_d17e`）；
  `vllm_main` 不动（TP8 3P1D 与 TP8 2P2D 同一份代码）。
- **store 不支持跨 PP 共享**：DSv4 在 main 上用打包布局（`_get_kv_cache_config_packed`：一块显存，每个物理块按页大小分桶、
  桶内按槽位放各 group 第 i 层），store 只注册 1 个 segment（日志 `num_groups=5, num_segments=1`），一个 key 的值是整个物理块
  （`prepare_value`），key 只带 `pp_rank`。TP8（61 层）与 PP2 一段（约半数层）的块字节排布不同，`pp_rank:0` 同名不同内容，
  混用会读错或写坏显存。上游最新版同样不支持（文档：共享端点须相同 PP size，命名空间含 PP size）。
  处理：`start_main.sh` 加 `MAIN_STORE_NS_BY_LAYOUT=1` → 两个 store 子连接器带 `cache_prefix=tp<TP>pp<PP>`（不设时配置逐字不变）。
  **代价**：D 只能从 store 重载 PP2×TP4 P 处理过的请求；TP8 P 处理过的请求在 D 上被抢占后只能本地重算。报告须注明。
- 脚本：`run_case_12n.py` 加布局 H；`setup/hyb_smoke.sh`（等上一轮 `all done` 后起冒烟；三台 P 各跑一遍 `smoke_3m.py`
  ——P₁、P₂ 经异构交接到 D₀，长上下文回答正确即验证层映射——再测 P₀ 冷热 prefill、16 并发 180 s）；
  `collect_main.sh` 拉回各 P 的冒烟；`build_main_detail.py` 加 `T31`、`H31`，P / D 均值按实例数、`numP` 取自数据。
- 19:17:56 TP8 3P1D p128 开跑（`RUN_NAME=tp8_3p1d_M R1_SPEC="B B_3p1d - 128:1800" launch_main_formal.sh M`），
  P 的 KV 与之前一致（870,338 token），warmup 131 条（比 2P2D 慢，约 6 条 / 5 分钟）。

**组 N（19:28 用户提供，混合 3P1D 改在这里跑，与组 M 并行）**：太极任务 `task_jiazhimi_20261105191932_57073acd`，
launcher 28.12.27.241（头）+ worker 28.12.27.103、28.12.130.9、28.12.24.230，8×H20-3e、驱动 535.247.01、8 个 RDMA bond、2.2 TB 内存，
`/dockerdata` 为空的 9 TB 卷。布局 H 下 27.241 + 27.103 为 P₀ / D₀（PP2×TP4），130.9 为 P₁、24.230 为 P₂（TP8）。
- 接入：用户在浏览器完成 OA 登录后，经任务容器页的“进入调试”打开 launcher 的 code-server，在终端执行
  `curl -s http://28.12.128.166:18765/setup.sh | bash`（本机临时 HTTP 服务 `/tmp/hyb_boot/`，只含公钥）：起只认密钥的 36022 sshd、
  写 `/tmp/killvllm.sh`，再按 `/etc/taiji/hostfile` 用任务密钥经 36000 引导三台 worker。未读取页面上的登录账密。
- 分发（19:37–19:50）：26.15 → 27.241 用 `copy_main4.sh`（权重、数据集、venv、uv Python、JIT 缓存，318 s）+ 两棵树与脚本；
  25.175 → 27.241 完整 tokenizer 仓库（116 文件 294 GB）与 AIPerf venv（133 s）；两路都在 TP8 3P1D 的 warmup 期间、窗口之前完成。
  再由 27.241 扇出到三台 worker（各约 465 s，不再碰组 M）。`copy_main4.sh` 加 `PATHS`（只拷指定路径）。
  四台 `/dockerdata/.vllm_main -> /dockerdata/.vllm`；`REF=28.12.26.15 TREE=/dockerdata/vllm_main_ab verify_main.sh` 四台 OK，
  权重 92 文件 864,739,856,896 字节五台一致，头节点 AIPerf 0.12.0、数据集 sha256 一致。
- 脚本：`common12n.env` 加 `GROUP_N_HOSTS`，`run_case_12n.py --group N`，`launch_main_formal.sh` / `collect_main.sh` 认 N，
  `hyb_smoke.sh` 加 `GROUP`。组 M 上排队的混合冒烟已取消（未启动任何进程）。
- 冒烟（19:51 起，`runs12n/main4_smoke/hyb_N/H_smoke_p16`）：六个分片 0 ERROR；KV：D₀ 2,171,563、P₀ 1,788,830、P₁ / P₂ 870,403 token；
  三对 P→D 握手预热通过；三台 P 的 `smoke_3m.py` 全部通过——P₁、P₂ 经 TP8 → PP2×TP4 交接后 9K 回忆题与 20K store 命中题均答对
  （层映射正确），store 命中 21,760 / 21,821；P₁ 首次 9K 题外部命中 0（P₀ 写的是 `tp4pp2`，隔离生效），P₂ 首次即外部命中 8,960
  （P₁ 刚写入 `tp8pp1`，同布局共享生效）。TP8 P 每请求 8 次成功传输（4 个偶数 rank × D 的 2 段），0 失败 / 过期。
  P₀ 冷 prefill 16K 5.04 s（布局 E 冒烟 5.06 s）。AgentX 16 并发 180 s：完成 21 / 取消 1 / 错误 0，窗口 65.8 tok/s、TTFT 3.45 s、
  ITL 20.7 ms；路由 13 / 11 / 12；432 次传输 101 GB、各类交接失败 0；D 抢占 / 重算 0。20:17 结束，判据满足。
  数据本机 `data/main4_smoke/*H_smoke_p16*`。
- 20:23:24 混合 3P1D p128 开跑：`RUN_NAME=hyb_3p1d_N R1_SPEC="H H_3p1d MAIN_TREE=/dockerdata/vllm_main_ab,MAIN_RUNNER_V2=1,MAIN_STORE_NS_BY_LAYOUT=1 128:1800" launch_main_formal.sh N`。

**结果（TP8 3P1D 20:55 完成，混合 3P1D 22:00 完成，均 `completed`）**

| p128 | TP8 3P1D | 混合 3P1D V2 | 对照：TP8 2P2D / PP2×TP4 2P2D V2 |
| --- | ---: | ---: | ---: |
| 窗口 tok/s（含 grace） | 442.6（383.6） | 537.1（449.0） | 886.7 / 882.2 |
| TTFT 均值 / P90、ITL | 122.9 / 175.4 s、76.6 ms | 30.1 / 61.5 s、133.6 ms | 29.9 s、61.7 ms / 12.3 s、76.8 ms |
| 完成 / 取消 / 错误 | 906 / 3 / 0 | 1,158 / 4 / 0 | 1,806 / 3 / 0 · — |
| D：在跑 / capacity / KV / GPU / 抢占 | 36.2 / 56.4 / 98% / 93% / 96 | 75.4 / 16.1 / 93% / 96% / 21 | — |
| D 排队 / D 生成 tok/s | 113.8 s / 469 | 28.2 s / 543 | — |
| 三台 P 的 GPU | 34 / 43 / 41% | 37 / 52 / 44% | 87–95% |
| 瓶颈 P / D / 同受限 / 节奏 | 3 / 70 / 27 / 1% | 13 / 46 / 20 / 22% | — |
| P→D 交接 | 6,424 次 3,578 GB，0 失败 | 8,444 次 2,240 GB，0 失败 | — |
| 停摆兜底 | P₁ 6 次（2 个请求） | 0 | — |

- 3P1D 两组都只有 2P2D 的 50–61%：唯一的 D 打满（窗口吞吐 ≈ D 生成速率），三台 P 闲置。2P2D 的 P 主导只说明 P 先排队，D 同样接近算满。
- 混合比 TP8 高 21%、TTFT 低四分之三：D 是 PP2×TP4（2.17M vs 1.03M token），同时跑 75 vs 36 条；代价是 ITL。两组 runner 不同（混合 V2），3P1D 下 P 不紧，差距主要来自 D 容量。
- store 隔离的代价本轮为 0：D 引擎日志的 prompt throughput 两组全程为 0（421 / 420 条），外部命中率 100%；混合 D 的 21 次抢占中约 11 条从 `tp4pp2` store 重载
  （`load_get` 88 = 8 rank × 11），其余由 D 本地前缀缓存接回（`local_cache_hit` 0.79M token）。
- 报告：`report_agentx_12node_main_detail.html` 加 `T31`（青）、`H31`（紫），正文新增原理七（异构交接 vs store 跨 PP）、问题四（3P1D）、建议两条、口径一条；
  修正编号：V2 的 `fp8_ds_mla` 形状为 ⑤，#56033 为 ⑥（补丁改名 `main_baseline_fix6_pr56033.patch`）。数据 `data/main_formal/*_{B_3p1d,H_3p1d}_p128.*`。

### 6.11 扩到 8 台（64 卡）× 两组（2026-11-06 03:55 起，用户要求）

用户要求：太极任务 1–3 组成的 64 卡跑模式 A（全 TP8），任务 4 的 64 卡跑模式 B（PP2×TP4 / 混合，V2），布局由 2P2D / 3P1D 扩为
**4P4D 与 5P3D**，并发 p128 / p256。

| 组 | 太极任务（实例） | 主机（第一台为头：store / 代理 / AIPerf） |
| --- | --- | --- |
| X（模式 A） | 1 `task_jiazhimi_20261105191932_57073acd`（`8b1d89ae…`，即组 N）、2 `..._2dc81a43`（`8b1d89fe…`，组 M 的三台 worker）、3 `task_jiazhimi_20261031044542_a09ae498`（`8b1d81eb…`，单机 131.87） | 27.241、27.103、130.9、24.230、26.15、25.88、128.37、131.87 |
| Y（模式 B） | 4 `task_jiazhimi_20261106035319_20de3481`（`8b1d8048a1aba2c3…`，launcher + 7 worker，04:02 起运行） | 25.24、130.4、24.218、131.19、24.101、128.59、129.184、24.252 |

25.175（`..._89eadf7b`）不在这四个任务里，本轮只作为分发源，不跑实验。

| 布局 | 组 | 实例放置（`run_case_12n.py` 拓扑） | 代码 / 环境（与 4 台同名配置相同） |
| --- | --- | --- | --- |
| `A8` TP8 4P4D | X | P₀–P₃ 主机 0–3，D₀–D₃ 主机 4–7，均单机 TP8 | `vllm_main`（①–④），V1 |
| `B8` TP8 5P3D | X | P₀–P₄ 主机 0–4，D₀–D₂ 主机 5–7 | 同上 |
| `E8` PP2×TP4 4P4D V2 | Y | 四对主机（2i, 2i+1）各放一个 P（GPU 0–3）和一个 D（GPU 4–7），即布局 E ×2 | `vllm_main_ab`（①–⑥），`MAIN_RUNNER_V2=1` |
| `H8` 混合 5P3D V2 | Y | 主机 0–5 三对各一个 PP2×TP4 P / D（同 E）；P₃、P₄ 为 TP8，在主机 6、7 | 同上 + `MAIN_STORE_NS_BY_LAYOUT=1` |

5P3D 的混合布局即 4 台“混合 3P1D（PP2×TP4 1P1D + 2 × TP8 P）”的扩展：三对 PP2×TP4 1P1D + 2 × TP8 P。

- **store 池 700 GB → 1400 GB**（`AGX_STORE_POOL=1400GB`，两组同）：4 台各档 store 峰值 232–380 GB，从未写满；8 台吞吐约翻倍，
  按比例放大以保持“store 不淘汰”的前提。代价：pool owner 注册 1.4 TB 需约 4.6 min（自动拆成 2 个 ≤ 1 TiB 的 MR；700 GB 为 64 s），
  每档多约 3.5 min。store 仍是头节点上单个 pool owner、单网卡 `mlx5_bond_1`：4 台 TP8 2P2D p128 窗口内 store 读出均值约 3 GB/s，翻倍后仍远低于单口带宽。
- 脚本：`run_case_12n.py` 加布局 `A8 B8 E8 H8`、组 `X Y`，主机数按布局检查（4 或 8）；端口沿用 Pᵢ 8100+i / bootstrap 8998+i、Dⱼ 8200+j，
  5 个 P / 4 个 D 不冲突（已逐布局检查每台 GPU 0–7 恰被占一次）。`common12n.env` 加 `GROUP_X_HOSTS` / `GROUP_Y_HOSTS`；
  `launch_main_formal.sh` 的 `R1_SPEC` 支持用 `;` 串多段（同一运行目录依次跑）；`launch / collect / status` 认 X、Y（`status12n.sh` 补 N）；
  `setup/smoke8.sh`（每个 Pᵢ 经 D₍ᵢ mod #D₎ 跑一遍 `smoke_3m.py`，P 列表取自 `run_case_12n.topology`，再 AgentX 16 并发 180 s）；
  `copy_main4.sh` 的分桶 python 在源机没有 `/dockerdata/.vllm` 时用 `/dockerdata/.vllm_main`。分析脚本按 `status.json` 的实例表工作，无需改动。
- 组 X 准备：三个任务的密钥互不信任，头 27.241 连不上组 M 的机器与 131.87——把三把任务公钥并入八台的 `/etc/ssh/agent_keys/authorized_keys`。
  131.87 已有权重（缺 40 B 的 `refs/main`，不影响 snapshot 路径）、数据集、tokenizer、uv Python；从 26.15 补 cu129 venv、两棵树、JIT 缓存（13 s），
  `/dockerdata/.vllm_main -> /dockerdata/.vllm`、`/tmp/killvllm.sh`。八台 `verify_main.sh`（REF 26.15，`vllm_main` 与 `vllm_main_ab`）树 / venv / .so 全一致，
  差异只在 JIT 缓存条目（再从 26.15 以 `--skip-old-files` 合并一次）。
- 组 Y 准备：任务 4 的容器 code-server 首次打不开（404），点该行“重启进程”（只重启 VSCode 进程）后可用；在其终端执行
  `curl -s http://28.12.128.166:18765/setup.sh | bash`（本机 HTTP 服务重新起在 18765，`setup.sh` 的公钥表补上组 N 的任务公钥），launcher 与 7 台 worker 的 36022 sshd 全部起来。
  未读取页面上的登录账密。分发不走组 X 的机器（避免与组 X 的 RDMA 流量争用 bond1）：25.175 → 25.24（全部 + tokenizer + AIPerf venv，372 s），
  25.181 → 130.4（权重、数据集，279 s；删去 25.181 多出的一个 `.pyc`），随后 `fanout_queue.sh` 以 25.175 / 25.24 为源扇出其余 6 台（04:31–04:41）。
  八台权重 92 文件 864,739,856,896 字节、数据集 sha256、两棵树 / venv / .so 均与 26.15 一致；头节点 AIPerf 0.12.0、tokenizer 仓库与 25.175 逐文件一致。
- 冒烟 X（`runs12n/main8_smoke/a8_X`，A8，04:08–04:36）：八实例 KV 与 4 台一致（P 870,338、D 1,025,657 token，含 131.87 的 D₃）；16 对 P→D 握手通过；
  四个 P 的 `smoke_3m.py` 全部通过；AgentX 16 并发 180 s 完成 21 / 取消 1 / 错误 0，窗口 82.1 tok/s、TTFT 2.82 s、ITL 14.1 ms，
  576 次传输 207 GB、0 失败，D 抢占 0。分析脚本对 8 实例正常。数据本机 `data/main8_smoke/`。
- **04:36:42 组 X 正式开跑**：`runs12n/main_formal/x8_modeA_X/`，顺序 A8 p128 → B8 p128 → A8 p256 → B8 p256（窗口 1800 s + grace 600 s，D `max-num-seqs` 256）。
- 04:43:57 组 Y 冒烟（`runs12n/main8_smoke/h8_Y`，H8）；通过后自动起正式 `runs12n/main_formal/y8_modeB_Y/`，顺序 E8 p128 → H8 p128 → E8 p256 → H8 p256。
- 冒烟 Y 结果（04:43–05:07）：八实例 0 ERROR；KV：D 2,200,719、PP2×TP4 P 1,812,847、TP8 P 870,403 token；五个 P 的 `smoke_3m.py` 全部通过；
  AgentX 16 并发 180 s 完成 21 / 取消 1 / 错误 0，窗口 70.7 tok/s、TTFT 3.64 s、ITL 16.5 ms；608 次传输 105.4 GB，各类交接失败 0，D 抢占 / 重算 0。
  数据本机 `data/main8_smoke/*H8_smoke_p16*`。05:08:17 正式开跑。
- 两条链都是头节点上一个 `bash -c "…; …; …; …"`（X：pid 169141 @27.241；Y：pid 61643 @25.24），四档以 `;` 串接，前一档失败也会接着跑。

**06:00 进度检查**（两组均 0 引擎错误、0 交接失败、无停摆兜底触发）

| 档 | 起 | warmup | 窗口 | 状态 / 预计结束 |
| --- | --- | --- | --- | --- |
| X A8 p128 | 04:36:42（AIPerf 04:48:38） | 49:47 | 约 05:38–06:08 | 窗口 71%，D KV 47–53%，四台 D 生成合计约 1.6K tok/s；约 06:20 结束 |
| Y E8 p128 | 05:08:17（AIPerf 05:17:11） | 41:00 | 约 05:58–06:28 | 窗口 3%；约 06:40 结束 |
| X B8 p128 | ≈ 06:20 | — | — | 预计 ≈ 08:00 |
| Y H8 p128 | ≈ 06:40 | — | — | 预计 ≈ 08:15 |
| X A8 p256 | ≈ 08:00 | 估 ≈ 90 min（4 台 6,712 s × 8 台 / 4 台 p128 warmup 比 0.83） | — | 预计 ≈ 10:30 |
| Y E8 p256 | ≈ 08:15 | 估 ≈ 80 min | — | 预计 ≈ 10:30 |
| X B8 p256 / Y H8 p256 | ≈ 10:30 | — | — | 预计 ≈ 12:40–13:00 |

每档 = 启动约 9–12 min（1.4 TB store 注册约 4.6 min）+ warmup + 窗口 30 min + grace 10 min + 拆除约 2 min。
人工步骤：每档 `status.json` 出现 `teardown_end_wall` 后 `setup/collect_main.sh main_formal x8_modeA_X y8_modeB_Y`；
`build_main_detail.py` 目前只有 4 台系列，需加 A8 / B8 / E8 / H8（建议在两组 p128 都完成、约 08:15 后做 p128 对比，p256 完成后补齐）。

**11:16 进度（side chat）**：6 / 8 档 `completed`（0 引擎错误、0 交接失败），数据已 collect 到 `data/main_formal/`。
正在跑：X `B8_5p3d_p256`（warmup 51/247）、Y `H8_5p3d_v2_p256`（warmup 62/247），预计 14:00 前后两档窗口结束。
窗口吞吐 / TTFT 均值 / ITL 均值 / 完成 / D 抢占（AIPerf 口径，含错误均 0）：

| 档 | tok/s | TTFT | ITL | 完成 / 取消 | D 抢占 | 瓶颈 P/D/both/pace |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| A8 4P4D p128 | 1,563.9 | 7.9 s | 36.0 ms | 3,106 / 0 | 0 | 72 / 0 / 0 / 28 |
| B8 5P3D p128 | 1,427.9 | 6.0 s | 43.4 ms | 2,876 / 0 | 0 | 54 / 0 / 0 / 46 |
| E8 4P4D p128 | 1,331.4 | 5.9 s | 50.1 ms | 2,586 / 0 | 0 | 30 / 0 / 0 / 70 |
| H8 5P3D p128 | 1,161.9 | 5.3 s | 58.2 ms | 2,340 / 2 | 0 | 35 / 0 / 0 / 65 |
| A8 4P4D p256 | 1,682.7 | 28.8 s | 63.2 ms | 3,572 / 3 | 239（逐步） | 44 / 4 / 51 / 1 |
| E8 4P4D p256 | 1,813.2 | 12.1 s | 70.9 ms | 3,960 / 4 | 0 | 85 / 0 / 0 / 15 |

**13:35 全部 8 档完成（side chat 补记）**：B8 p256 12:46、H8 p256 12:36 `completed`，0 引擎错误、0 交接失败；数据已 collect。最终表（同上口径）：

| 档 | tok/s | TTFT | ITL | 完成 / 取消 | D 抢占 | 瓶颈 P/D/both/pace |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| A8 4P4D p128 | 1,563.9 | 7.9 s | 36.0 ms | 3,106 / 0 | 0 | 72 / 0 / 0 / 28 |
| B8 5P3D p128 | 1,427.9 | 6.0 s | 43.4 ms | 2,876 / 0 | 0 | 54 / 0 / 0 / 46 |
| E8 4P4D p128 | 1,331.4 | 5.9 s | 50.1 ms | 2,586 / 0 | 0 | 30 / 0 / 0 / 70 |
| H8 5P3D p128 | 1,161.9 | 5.3 s | 58.2 ms | 2,340 / 2 | 0 | 35 / 0 / 0 / 65 |
| A8 4P4D p256 | 1,682.7 | 28.8 s | 63.2 ms | 3,572 / 3 | 239 | 44 / 4 / 51 / 1 |
| E8 4P4D p256 | 1,813.2 | 12.1 s | 70.9 ms | 3,960 / 4 | 0 | 85 / 0 / 0 / 15 |
| B8 5P3D p256 | 1,334.2 | 42.8 s | 76.7 ms | 2,878 / 4 | 238 | 7 / 20 / 72 / 0 |
| H8 5P3D p256 | 1,668.4 | 10.2 s | 81.8 ms | 3,734 / 6 | 0 | 79 / 0 / 0 / 21 |

要点：p256 下 E8 最高（1,813），H8 次之（1,668）且 TTFT 最低；TP8 组 p256 受 P 限（B8 p256 瓶颈 72% both、TTFT 42.8 s）。下一步：更新 build_main_detail.py 加 A8/B8/E8/H8 系列并重出报告。
- 13:3x 报告已更新（side chat）：`build_main_detail.py` 的 `LAYOUTS` 加 `A8 / B8 / E8 / H8`（深蓝 / 深青 / 深橙 / 深紫，与对应 4 台系列同色系），
  每个布局带卡数（每卡吞吐、瓶颈表按 32 / 64 卡）；冒烟表加 `data/main8_smoke/` 两行；路由下标支持 P₄。`report_main_detail/`：
  `bn.js` 面板标题的“两个 P / D”改为“各 P / D”，`charts.js` 汇总表配置名带卡数，`body.html` 新增「扩到 8 节点 64 卡」一节与问题五、建议一条、口径一条。
  更新前的报告留在 `report_agentx_12node_main_detail.4node_20261105.html`。
  更正：上文 11:16 / 13:35 两表的“D 抢占”取自 `bn_*.txt` 的 `preempts`（= 抢占计数器增长的秒数），窗口内抢占次数为 A8 p256 356、B8 p256 322（报告口径）。
