# 双机完整 DeepSeek V4 Pro：三种 P/D 布局的 AgentX p64 / p128 对比（计划）

状态：已完成（2026-10-31 05:05 – 11-01 00:47），报告 `pd_dsv4_run/agentx_3modes_20261031/report_agentx_3modes.html`。
模式 1 p128 在原树上两次 P 端死锁（调度器循环等待，根因见报告 3.3）；修复树 `headrb1_fix` 上模式 1/2 全部重跑，
模式 1 p128 不再死锁但没有稳定工作点，作为“TP8 1P1D 在 p128 下不稳定”的结论记录；模式 3 用原树数据，另有重跑在进行。2026-10-31 起草；05:00 起改为三对机器并行，见 §0.1。

## 0. 目标与已定口径

在两台 8×H20-3e 组成的一对机器上，用完整 DSv4 Pro
（`deepseek-ai/DeepSeek-V4-Pro` b5968e91）比较三种部署在 AgentX 256K p64 / p128 下的性能：

### 0.1 三对机器并行（用户 05:04 决定：每对机器固定跑一种模式）

六台机器均为 8×H20-3e、驱动 535.247.01、`mlx5_bond_1..8` 全部 ACTIVE、加载 `nvidia_peermem`：

| 机器对 | A（头节点，编排） | B | 模式 | 软件路径 |
| --- | --- | --- | --- | --- |
| 甲 | 28.12.25.181 | 28.12.128.166 | M3 `ukv-store` | `/dockerdata/agentx_repro`、`/dockerdata/vllm-unified-memory-pool/.venv` |
| 乙 | 28.12.129.209 | 28.12.129.234 | M1 `native-tp8-store` | `/dockerdata/ukv3m/agentx_repro`、`/dockerdata/ukv3m/venv` |
| 丙 | 28.12.25.81 | 28.12.131.87 | M2 `native-pp2-store` | 同乙 |

- 新机器的软件栈从 166 用 tar 拷贝（venv、`headrb1` 与 `headrb1_ext`、AIPerf venv、uv Python 3.12.13、数据集、
  Flash 的 tokenizer 小文件），放在 `/dockerdata/ukv3m/` 下，不动 25.81 上他人已有的 `/dockerdata/.vllm` 等目录；
  181 的 venv（`.vllm_ukvpp`）与 166 的 venv 除 editable vllm 元数据外 dist-info 相同，torch / nixl / mooncake 二进制 md5 相同。
- 模型：新机器按用户要求 `hf download deepseek-ai/DeepSeek-V4-Pro --revision b5968e91…`（`main` 即此 revision）到
  `/dockerdata/.cache/huggingface`，经 star-proxy；25.81 原有完整副本，校验通过（864.7 GB）。
- SSH：131.87 / 129.209 / 129.234 的 `/root/.ssh` 是只读挂载，另起只认指定公钥的 sshd（36022）；25.81、181、166 为 36000。
- 对内 NCCL 自检（1 GiB，单卡）：乙 all_reduce 30.1 GB/s、send/recv 22.8 GB/s；丙 22.2 / 21.3 GB/s。
- 机器差异会混入模式对比；用启动 KV 容量与 T0 单请求 prefill 时延作为同型校验（同布局的 M2 与 M3 的 P 可直接比）。
- 框架：`/dockerdata/agentx_repro/scripts3m/`（与 R6 的 `scripts/` 分开），各机器同一份；入口 `run_3m.sh PAIR_FILE RUN DEPLOYMENT CASES -- HOOKS`，
  共同参数在 `common.env`，机器对在 `pair_{jia,yi,bing}.env`。

| 代号 | 部署 | unified KV | P | D |
| --- | --- | --- | --- | --- |
| M1 `native_tp8_store` | 1P1D 分机 | 关 | TP8+EP8，整台 A | TP8+EP8，整台 B |
| M2 `native_pp2tp4_store` | 对称分段 | 关 | PP2×TP4：A GPU0–3（stage 0）+ B GPU0–3（stage 1） | PP2×TP4：A GPU4–7 + B GPU4–7 |
| M3 `ukv_store` | 对称分段 | 开 | 同 M2 | 同 M2 |

与用户确认的三项：

1. 三种模式统一用冻结树 `headrb1` + `/dockerdata/agentx_repro` 的 AgentX 框架（同一代理、同一启动参数），
   M1/M2 只把 `UNIFIED_KV` 置 0。
2. M2 与 M3 摆法相同（每台机器放 P、D 的同一个阶段），两者只差 unified KV 开关。
3. Mooncake store 为 **全局 600 GB**：A 上单个 standalone pool owner，所有 P/D 共享，三种模式相同，每档新起、档间清空。

## 1. 通用原理：三种布局各自检验什么

- **张量并行 vs 流水线并行的 KV 容量**。MLA 类注意力的 latent KV 在 TP 各 rank 上是复制的，TP 不会降低每张卡上
  每 token 的 KV 字节数；PP 按层切分，每张卡只存一半层的 KV。两者每卡权重相同（都是 1/8 模型），所以同样的
  显存余量下，PP2×TP4 每个实例能容纳的 token 数约是 TP8 的 2 倍。代价是 PP 的流水线气泡与跨机激活传输：
  单请求的 prefill/decode 延迟要串行经过两个阶段。
- **P→D 交接的路径**。分机布局（M1）把整段 prompt KV 经 RDMA 跨机传给 D；对称分段（M2/M3）中，同一阶段的
  P 与 D 在同一台机器上，交接走机内 NVLink，跨机只有每步的 PP 激活和控制面。
- **部分驻留 + 按需远端取数（unified KV）**。D 只常驻一部分 KV 页，其余页留在 P 的显存中，每个解码步按稀疏
  注意力的 top-k 选择从 P 拉取缺页（机内 IPC）；P 与 D 的页总数守恒。这样 D 的有效上下文容量变大，代价是
  解码步上多一段远端取数，以及 P 显存被 D 的冷页长期占用。M2 → M3 的差值就是这一机制的净效果。
- **分层前缀缓存**。P 的 GPU 前缀缓存之外，用分布式内存池（Mooncake store）作为跨请求、跨实例的二级缓存。
  AgentX 的多轮会话复用率约 90%，所以吞吐主要由 P 实际需要计算的那约 8% 新 token 和 store 读取速度决定；
  store 容量设为 600 GB，目的是让它不成为容量瓶颈（10-26 报告中 1P1D 的 P 新计算约 3.1–3.3k tok/s，
  p64 起即 P 受限）。

预期（待验证）：M1 的 D KV 最紧，高并发下 D 侧排队/抢占先出现；M2 的 P、D 容量约翻倍，但每步多一段跨机
激活；M3 的 D 容量最大，但 R6 已观察到 P 的 KV 被压缩到约 22 GiB/卡、p64 有 20 次抢占，p128 下 P 侧压力会更大。

## 2. 映射到本仓库与框架

### 2.1 共同配置（三种模式完全一致）

| 项 | 值 | 来源 |
| --- | --- | --- |
| 代码 | `/dockerdata/agentx_repro/trees/headrb1` + `headrb1_ext`（A/B 指纹已一致） | `SUMMARY_rebase_transfer_opt.html` §2.3 |
| 解释器 | `/dockerdata/vllm-unified-memory-pool/.venv/bin/python`（`UKV_PY`） | `env.sh` |
| 模型 | Pro b5968e91，`UKV_MODEL_KIND=pro`（MXFP4 专家走 Marlin） | R6 |
| 服务参数 | `--kv-cache-dtype fp8`、`--max-model-len 262144`、`--max-num-batched-tokens` **8192 或 4096（由 §4.5 的 T0 决定，三种模式、两档统一）**、`--max-num-seqs 128`、`--seed 42`、`--enable-expert-parallel` | `start_ukv_4p4d_2node.sh` 的 `COMMON` |
| P | `--enforce-eager --enable-prefix-caching`，`VLLM_PREFIX_CACHE_RETENTION_INTERVAL=4096`，显存 0.92 | R6 |
| D | `--no-enable-prefix-caching`，`FULL_AND_PIECEWISE`，capture 上限 128，显存 0.90 | R6（capture 由 64 改为 128） |
| 线性层 | FP8 O 投影（`UKV_DSV4_O_PROJ_FP8=1`），P/D 都用 DeepGEMM dense linear | R0'/R6 |
| P 连接器 | `MultiConnector[NixlConnector kv_producer, MooncakeStoreConnector kv_both]` | R6 |
| store | 600 GB，`store_master_2node.sh` 在 A 起 master + pool owner，RDMA `mlx5_bond_1` | 用户指定 |
| 客户端 | AIPerf 0.12.0 `inferencex-agentx-mvp`，seed 42，1800 s 发送窗口 + 600 s grace，thinking-high 由代理注入，`--max-context-length 262144` | `run_case_2node.py` |
| 请求超时 | **10800 s**（原 3600 s） | 见 §6 风险 3 |
| 其他 | `PYTHONHASHSEED=0`；每档 P、D、代理、store 全部重启 | — |

### 2.2 模式差异

| 项 | M1 | M2 | M3 |
| --- | --- | --- | --- |
| `UNIFIED_KV` | 0 | 0 | 1（R6 的 env：conserve pool、peer fetch、token buffer 256 槽、`UKV_APC_RESTORE_TIMEOUT_S=60`、handoff 导出、tail segments 2） |
| 并行 | P、D 各 `--tensor-parallel-size 8` | P、D 各 `--pipeline-parallel-size 2 --tensor-parallel-size 4 --nnodes 2` | 同 M2 |
| API server | P 在 A:8100，**D 在 B:8200** | P、D 都在 A（B 为 headless） | 同 M2 |
| 交接 | NIXL 跨机（UCX over RDMA，GPUDirect；两机已加载 `nvidia_peermem`） | NIXL 机内 | NIXL 机内 + peer fetch |
| store 连接器 | 默认（P 每算完一块就写，不带 `save_on_finalize`） | 同 M1 | `save_on_finalize: true` + `UNIFIED_KV_STORE_EXPORT=1` |
| MPS | 关 | 关 | 开（两机） |
| 代理 | `ukv_proxy.py`，不要求 `unified_kv_handoff` 字段 | 同 M1 | 要求 handoff |

D 端都不把 decode 生成的 KV 写回 store：M3 的 unified KV 会把生成页随 restore 导出，M1/M2 不会。AgentX 的
weka 轨迹后续轮次带的是录好的 assistant 内容而非模型实际输出（runbook §8.6），所以这部分差别对命中的影响应当很小，
报告中按 store 命中拆分单独列出。

## 3. 框架改动（只改 `/dockerdata/agentx_repro/scripts`，不改产品代码）

改前把原件复制为 `*.pre_3mode`（沿用 `*.pre_rb1` 的惯例）。

1. **`start_ukv_4p4d_2node.sh`**
   - 新增 `UKV_ENABLE`（默认 1，旧调用不变）。为 0 时：`UNIFIED_KV=0`，不设任何 `UNIFIED_KV_*`、MPS 变量，
     P/D 不带 `UNIFIED_KV_ROLE` 等；store 时 P 的连接器去掉 `save_on_finalize`，不设 `UNIFIED_KV_STORE_EXPORT`。
   - 新增 `UKV_LAYOUT=pp|split`（默认 `pp`）。`split`：A 只起 P（`--device-ids 0..7`，TP8，无 `--nnodes`），
     B 只起 D（`--device-ids 0..7`，TP8，`--port 8200`，非 headless）；`VLLM_NIXL_SIDE_CHANNEL_HOST` 取本机 IP
     （`env_2node.sh` 里写死的 A_IP 在 B 上无法 bind）；`UCX_NET_DEVICES` 显式设为 `mlx5_bond_1..8:1`
     （单机脚本的 `bond1` 是 TCP 接口，跨机会退化成 TCP）；不做 numactl 绑核（8 卡跨两个 NUMA 节点）。
2. **`run_case_2node.py`**
   - 新部署 `native-tp8-store` / `native-pp2-store`（标签 `native_tp8_store` / `native_pp2tp4_store`），由部署名
     设定 `UKV_ENABLE=0`、`UKV_LAYOUT`、`UKV_PP`/`UKV_TP`，env_overrides 中记录。
   - `two_node` 扩展到这两个部署；非 unified KV 时跳过 MPS 与 peer-fetch warmup，改为发一条短请求预热 NIXL 握手。
   - `split`：A 只起 prefill，B 只起 decode；`_start_b` / `_b_alive` / `_follow_b` / `_stop_b` / 日志回传按实际角色处理；
     D 健康检查与代理的 `--decoder-hosts` 用 `B_IP`。
   - AIPerf `--request-timeout-seconds` 改为读环境变量 `AGX_REQUEST_TIMEOUT`（默认 3600，本次设 10800）。
3. **`ukv_proxy.py`**：新增 `--no-require-unified-kv-handoff`，原生模式只检查 NIXL 的五个字段。
4. **`kv_sampler.py`**：新增 `--decode-host`（split 时 D 的 `/metrics` 在 B）与 `--remote-gpu-host`
   （经一条常驻 SSH 每秒采 B 的 `nvidia-smi`），记录中加 `gpus_b`。
5. **`analyze.py`**：GPU 分组按布局取（split：P = A 的 0–7，D = B 的 0–7；pp：P = 两机 0–3，D = 两机 4–7）；
   原来只看 A 的 GPU。`store_report.py` 对原生模式无需改动（导出类计数自然为 0）。
6. **`run_sweep_2node.sh`**：`label()` 增加两个新部署；新增驱动 `queue_3modes.sh`，固定 §2 的共同 env，
   按档位轮换三个部署，最后跑 `analyze.py` 与 `store_report.py`。
7. **分块大小**：启动脚本的 `--max-num-batched-tokens` 改为读 `UKV_MAX_BATCHED_TOKENS`（默认 8192，旧调用不变），
   `run_case_2node.py` 把它记入 `env_overrides`。
8. **`bench_prefill_chunk.py`**（新）：§4.5 的串行请求序列，直接发给 P 的 token-id `/v1/completions`、`max_tokens=1`，
   记录每条请求耗时与 P 前缀命中计数，输出 `chunk_bench.json`。

改完对 1–5 跑 `ruff` 与一次 `bash -n`，并用 R6 的 run 目录回放 `analyze.py`，确认 M3 路径的输出与改前逐字段相同。

## 4. 冒烟（正式压测前必须全部通过）

每个冒烟都是完整的启动 → 正确性检查 → 3 分钟 AgentX（`4:180`）→ 拆除，目录 `runs/smoke3m_<模式>_<时间>`。

| # | 内容 | 判据 |
| --- | --- | --- |
| S0 | 两机预检：GPU/端口空闲、无他人 vLLM、`headrb1` 指纹一致、A 可用内存 ≥ 700 GB | 全部满足；有他人进程时先确认归属，不停 |
| S1 | M1 起服务，单条短问答 + 约 8K token 两轮重复 | 回答正确；D 日志有 NIXL 跨机读完成、0 失败；记录启动 KV 容量与单次交接带宽 |
| S1b | M1 store：同一长 prompt → `POST /reset_prefix_cache`（P，dev mode 已开）→ 再发一次 | 第二次 P 的 `external_prefix_cache_hits` ≈ prompt 长度（按块取整），回答一致 |
| S2 | M2 同 S1 + S1b | 同上；额外确认 store 在 PP2 下按阶段寻址后命中非 0（PP 的 store 查找是本地补丁改过的路径，原生 + PP 未单独验证过） |
| S3 | M3（R6 配置 + 600 GB + max_num_seqs 128 + T0 选定的分块；在 T0 之后跑） | 8 个 D worker peer fetch READY；store 命中非 0；0 fatal |

S1 若跨机 NIXL 起不来或带宽明显不足（交接中位时间远高于 10-26 报告中 MooncakeConnector 的 1.7–2.4 s），
先停下汇报，不自行换连接器（换 MooncakeConnector 会让 M1 与 M2/M3 的交接实现不同，需用户决定）。

## 4.5 T0：chunked prefill 分块大小 8192 → 4096 的门控

**原理。** 分块 prefill 每步最多处理 N 个新 token。N 决定两件事：

- 启动时显存剖析用 N 个 token 做一次假前向，激活峰值大致随 N 线性增长，剩下的才分给 KV 池。所以 N 减半，KV 池会变大。
  P 每卡在 8192 下只剩约 4.5–5.9 GiB 给激活与非张量开销，KV 池约 22–24 GiB，省下的部分会直接变成 P 的 KV 容量。
- 每步的固定开销（eager 模式下的 kernel 发射、调度、注意力元数据构建、TP all-reduce 的延迟项、PP 段间交接）要摊到
  更少的 token 上；MoE 每个专家分到的 token 也减半，分组 GEMM 的效率会下降。稀疏注意力 / indexer 的开销按“新 token × 上下文”
  计，与 N 基本无关，所以上下文越长，N 的影响越小。

因此 4096 是用 prefill 计算效率换 P 的 KV 容量，需要实测这笔交换。

**为什么单请求就够。** prefill 受算力限制时，一条冷的长 prompt 会把每一步都填满 N 个 token，TTFT ≈ 步数 × 单步时间，
测的就是饱和吞吐；并发只是把多条请求拼进同一步，不改变单步效率。所以不需要闭环压测窗口。

**做法。** 用原生部署（P 的计算路径与 unified KV 相同，且不受守恒池占用干扰），请求直接发给 P
（不带 `kv_transfer_params`，`max_tokens=1`，请求耗时 ≈ prefill 时间），token-id 的 `/v1/completions`，每条都是新随机 token。

- **8192**：复用冒烟 S1（TP8）、S2（PP2×TP4）的那次启动，冒烟检查完成后、拆除前顺带测，不额外启动。
- **4096**：两种布局各多启动一次（`UKV_MAX_BATCHED_TOKENS=4096`），只测 T0，不跑冒烟的 AgentX 段。

每次的请求序列（`bench_prefill_chunk.py`，串行，共约 3–5 分钟）：

1. 预热：16K、64K、128K 各一条，不计入。新分块形状会触发 TileLang JIT 编译（PP 下两段串行叠加约 17 s，R6 记录），
   不预热会把编译时间算进 TTFT。
2. 冷 prefill：16K / 64K / 128K 各 3 条，取中位数。
3. 热前缀（模拟 AgentX“前缀命中 + 增量计算”）：先发一条 64K 前缀，再发 3 条“同一前缀 + 6,000 个新 token”，取中位数。
   8192 下增量一步算完，4096 下要两步，这一项最能体现分块大小的代价。

另外从启动日志记录 P、D 的 `Available KV cache memory` 与 `GPU KV cache size`。D 的显存剖析也用同一个 N，D 的 KV 也会变化。

**判据（“影响很小”）。** 两种布局下，冷 prefill 与热前缀各长度的 TTFT 中位数上升都不超过 5%（3 次重复的极差大于 5% 时，
以不超过极差为准），就把后续冒烟 S3 与 §5 全部正式压测改为 4096；否则保持 8192，并在报告中给出两组数据。
无论结论如何，T0 都单独成表，列出“KV 容量增益 vs prefill 损失”。阈值是我定的默认值，开跑前可调整。

**代价。** 测量本身每次约 5 分钟；额外的是 4096 的两次启动与拆除（各约 12 + 6 分钟），合计约 45 分钟。

**结果（2026-10-31 06:40）：保持 8192。** PP2×TP4 在甲对（同布局的丙对 8192 结果与甲对相差 < 0.5%），TP8 在乙对；
每项 3 次重复的极差 ≤ 1%（4096 热前缀为 3.6% / 7.0%）。

| 布局 | 项 | 8192 | 4096 | 变化 |
| --- | --- | ---: | ---: | ---: |
| PP2×TP4 | 冷 16K / 64K / 128K | 5.04 / 15.87 / 31.59 s | 4.69 / 16.61 / 33.79 s | −7.0% / +4.7% / **+7.0%** |
| PP2×TP4 | 热前缀 64K + 6K | 2.94 s | 2.74 s | −6.8% |
| PP2×TP4 | P / D 每卡 KV | 22.38–23.88 / 19.51–21.01 GiB | 24.14–26.08 / 21.27–23.21 GiB | +8–9% / +9–10% |
| TP8 | 冷 16K / 64K / 128K | 4.83 / 20.55 / 44.16 s | 5.26 / 22.27 / 47.53 s | **+8.9% / +8.4% / +7.6%** |
| TP8 | 热前缀 64K + 6K | 2.22 s | 2.46 s | **+10.8%** |
| TP8 | P / D 每卡 KV | 20.98 / 18.03 GiB | 22.83 / 19.88 GiB | +8.8% / +10.3% |

PP2 的 128K 与 TP8 的全部四项都超过 5%，按判据不切换。PP2 下 4096 的短 prompt 与热前缀反而更快，KV 多约 9%，
这一权衡在报告中单列；如需补 4096 的正式组再定。

**结果（2026-10-31 06:40）：保持 8192。** PP2×TP4 在甲对（同布局的丙对 8192 结果与甲对相差 < 0.5%），TP8 在乙对；
每项 3 次重复的极差 ≤ 1%（4096 热前缀为 3.6% / 7.0%）。

| 布局 | 项 | 8192 | 4096 | 变化 |
| --- | --- | ---: | ---: | ---: |
| PP2×TP4 | 冷 16K / 64K / 128K | 5.04 / 15.87 / 31.59 s | 4.69 / 16.61 / 33.79 s | −7.0% / +4.7% / **+7.0%** |
| PP2×TP4 | 热前缀 64K + 6K | 2.94 s | 2.74 s | −6.8% |
| PP2×TP4 | P / D 每卡 KV | 22.38–23.88 / 19.51–21.01 GiB | 24.14–26.08 / 21.27–23.21 GiB | +8–9% / +9–10% |
| TP8 | 冷 16K / 64K / 128K | 4.83 / 20.55 / 44.16 s | 5.26 / 22.27 / 47.53 s | **+8.9% / +8.4% / +7.6%** |
| TP8 | 热前缀 64K + 6K | 2.22 s | 2.46 s | **+10.8%** |
| TP8 | P / D 每卡 KV | 20.98 / 18.03 GiB | 22.83 / 19.88 GiB | +8.8% / +10.3% |

PP2 的 128K 与 TP8 的全部四项都超过 5%，按判据不切换。PP2 下 4096 的短 prompt 与热前缀反而更快，KV 多约 9%，
这一权衡在报告中单列；如需补 4096 的正式组再定。

## 5. 正式压测

- 驱动：每对机器的 A 上 `setsid nohup bash scripts3m/run_3m.sh pair_<名>.env RUN <部署> 64:1800 128:1800 &`，
  三对同时开跑；`touch RUN/PAUSE` 可在档间暂停。
- 顺序：每对内 p64 → p128；三对并行，墙钟约 4.5 小时（p64 约 1.7 小时 + p128 约 2.4 小时）。
- 单次运行，不重复：R6 的两次 p64 吞吐相差约 1.3%（157.1 / 155.0 tok/s），先看结果再决定是否补重复。
- 时间估计（启动 10–15 分钟 + 客户端 + 拆除约 7 分钟）：p64 每档约 1.7–1.9 小时（R6 客户端 94 分钟，evalscope 1P1D 85 分钟），
  p128 每档约 2.3–2.6 小时（evalscope 1P1D 客户端 122 分钟，warmup 约 4,900 s）。六档约 12–13.5 小时。
- 总计（从确认开始）：改框架 1.5–2 小时 → 冒烟约 2 小时 → T0 额外约 45 分钟 → 正式六档 12–13.5 小时 → 报告约 0.5 小时，
  合计约 17–19 小时，其中占用 GPU 约 15–16.5 小时。

## 6. 风险与处理

1. **M1 跨机 NIXL**：本框架从没跑过跨机 NIXL。S1 失败时现场保留并汇报，可能的调节项是 `UCX_TLS` / `UCX_NET_DEVICES`。
2. **原生 + PP + store**：S2 的 reset 后命中检查专门覆盖；命中为 0 则 M2 无法与 M3 公平对比，停下汇报。
3. **p128 warmup 超时**：单 P 的 Pro 在 p128 warmup 时，最后一条 warmup 请求可能在 P 排队超过 1 小时，任何一条超时
   都会让 AIPerf 中止 profiling，所以三种模式统一把客户端超时放大到 10800 s。NIXL 这版是 D 心跳续租，P 不会提前释放 KV。
4. **M3 的 P 容量**：R6 p64 已有 20 次 P 抢占，p128 可能更多。这是被测性质，照常记录（抢占数、P KV 占用）。
5. **与 R6 的偏差**：M3 相对 R6 改了 max_num_seqs（64→128）、store（256→600 GB）、超时，T0 通过时还有分块
   8192→4096。p64 的 M3 结果可与 R6 对照，相差超过约 5% 时在报告中分析原因；改了分块时，这一对照只作参考。
6. **T0 的代表性**：用随机 token，MoE 路由与真实文本不同；串行单请求测的是单步效率，不含多请求拼批时的调度差异。
   AgentX 的增量常常小于 8192，这类请求在 4096 下多一步，热前缀一项专门覆盖它。
7. **偶发故障**（Xid 31、引擎冻结）：保留现场（目录改名 `*_fault<N>`），整档重跑。
8. **共享机器**：每档开始前框架检查两机 GPU 空闲；发现他人进程时暂停队列并汇报，不按命令行模式 kill。

## 7. 产出

- `runs/<RUN>/summary.json`（`analyze.py`）、`store_report.json`、每档原始日志与 `metrics.jsonl`。
- 一份 HTML 报告（先通用原理、后仓库映射）：
  - 主表：每档的输出吞吐（含 grace、发送窗口内估计）、每卡吞吐、TTFT 均值/p90、ITL 均值、完成/取消/错误数；
  - 容量：P/D 启动 KV 容量（token）、窗口内 KV 占用均值/峰值、抢占数；
  - 前缀复用：P 的 GPU 命中 / store 命中 / 新计算比例，新计算速率，store 读写量与峰值占用；
  - 瓶颈判读：P 排队、D 排队（capacity / deferred）、两侧 GPU 利用率，按 10-26 报告的规则；
  - 与 10-26 报告 1P1D、R6 的参照对比（注明代码与口径差异，只做参照）。

## 8. 执行前还需确认

- 计划中把三种模式的 `max-num-seqs` 统一为 128（覆盖 p128，R6 用 64）；token buffer 维持 R6 的 256 槽（512 槽命中更高，
  但 R6 没测出时延收益）。如需改动请在开跑前说明。
- T0 的判据阈值（各项 TTFT 中位数上升不超过 5%）。
