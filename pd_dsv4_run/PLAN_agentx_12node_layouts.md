# 12 节点、三组 32 卡布局并行压测：原生 2P2D / 3P1D / 3P1D 同机 PP4×TP2（计划）

状态：执行中（2026-11-03 起）。脚本 `pd_dsv4_run/agentx_12node_20261103/scripts12n/`（各节点
`/dockerdata/ukv3m/agentx_repro/scripts12n/`），环境搭建 `agentx_12node_20261103/setup/`。
上一轮参照：`PLAN_agentx_pro_blog_layouts_4node.md`（S1：P、D 各 PP2-TP8，16+16 卡）。

## 0. 用户已定

1. 三组都是 vLLM 原生 P/D 分离（NIXL 交接），不开 Unified KV；每组 4 台、32 卡，12 台同时跑三组。
2. chunked prefill 分块 **8192**（S1 为 4096）；档位 **p128、p256**；每组一个 **700 GB** Mooncake store。
3. 多 P 之间按**会话粘性**路由；发送窗口 **1800 s**（grace 600 s，warmup 仍为 AIPerf 串行 warmup）；
   D 的 `--max-num-seqs` / cudagraph capture **128 / 128**。

| 组 | 四台机器怎么放 | 回答的问题 |
| --- | --- | --- |
| A · 原生 2P2D | 四个 TP8 实例各占一台：P₀ P₁ D₀ D₁ | 目标负载下是否主要排在 P？ |
| B · 原生 3P1D | 四个 TP8 实例各占一台：P₀ P₁ P₂ D | 固定 32 卡，一台 D 改为 P，能否缓解 P 排队、是否暴露 D 接纳瓶颈？ |
| C · 原生 3P1D 同机放置 | 四个实例都是 PP4×TP2；每台放 P₀ P₁ P₂ D 各两卡 | 只改并行与放置，性能与 KV 容量变了多少？ |

## 1. 原理

- **会话粘性路由**：AgentX 是多轮会话，每轮输入是上一轮的前缀加增量。把同一会话固定在一个 P 上，
  后续轮次可以命中该 P 的 GPU 前缀缓存；轮询会把相邻轮次打散到不同 P，只能靠共享的外部 KV 存储命中，
  命中路径更慢（RDMA 拉回）。粘性的代价是负载均衡退化为“按会话数”均衡，长会话可能让某个 P 偏热。
- **KV 容量与并行方式**：DSv4 的 MLA latent KV 在张量并行的各 rank 上是复制的，KV 每 token 字节数与 TP 无关；
  流水并行则让每个 rank 只存自己那段层。所以同样 8 卡，TP8 单实例的 KV token 容量约为 PP4×TP2 的 1/4
  （每卡权重都约为总权重的 1/8，可用于 KV 的显存相近，但 PP4 每 token 只存 1/4 的层）。
- **同机放置（C）**：每个实例横跨四台，每段两卡，段间激活跨机走 RDMA；P→D 交接按段对段进行，同一台机器上的
  P 段与 D 段之间走本机 RDMA 回环。C 用更多的跨机通信换更大的 KV 容量，并让 P、D 共享每台机器的网卡与 CPU。

## 2. 映射到本仓库

| 项 | 值 |
| --- | --- |
| 代码 / 权重 | `headrb1_fix` 树、DeepSeek-V4-Pro b5968e91（MXFP4 专家走 Marlin），与 S1 相同 |
| MoE | 不开 EP（MoE-TP），与 S1 一致 |
| P | `--enforce-eager`、prefix caching、`--max-num-seqs 128`、`MultiConnector[Nixl producer, MooncakeStore kv_both]` |
| D | `FULL_AND_PIECEWISE`，capture 128，`--max-num-seqs 128`，不用 prefix caching |
| 共同 | `--kv-cache-dtype fp8`、`--max-model-len 262144`、FP8 O 投影、DeepGEMM dense linear、`PYTHONHASHSEED=0`、每档全部重启 |
| store | 每组头节点一个 master + 700 GB pool owner（`mlx5_bond_1`） |

端口：Pᵢ API `8100+i`、NCCL master `29610+10i`、NIXL 握手 `5559+10i`；Dⱼ 为 `8200+j`、`29710+10j`、`5659+10j`。
C 的四个实例的头进程都在组内第一台，所以端口必须按实例区分。

分组（头节点 = 编排、代理、store、AIPerf 所在）：

| 组 | 主机（第一台为头） |
| --- | --- |
| A | 28.12.130.71、28.12.129.243、28.12.130.177、28.12.130.253 |
| B | 28.12.131.123、28.12.131.101、28.12.128.250、28.12.24.137 |
| C | 28.12.26.15、28.12.26.110、28.12.25.205、28.12.27.103 |

`scripts12n` 相对 `scripts4n` 的改动：

1. `run_case_12n.py`：按组生成实例拓扑（实例 → 角色、TP、主机列表、GPU、端口），每个“实例 × 主机”一个 SSH 会话启动
   `start_inst.sh`；存活检查、日志镜像（`CASE/parts/`）、拆除、GPU 检查覆盖四台；对每一对 P/D 发一次握手预热。
2. `start_inst.sh`：`start_3m.sh` 的原生分支，参数全部显式传入（TP、PP、主机、`--device-ids`、端口）。
3. `ukv_proxy.py`：`--sticky-prefill`。AIPerf 开 `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID`，
   每个请求带 `X-Dynamo-Session-ID`（warmup 与计时请求同一会话同一 ID），子代理还带
   `X-Dynamo-Parent-Session-ID`。新根会话分给最近 900 s 活跃会话数最少的 P，子代理跟随父会话；D 仍轮询。
   请求日志记录每条请求的 P / D 下标与路由原因。`X-PD-Route` 用于握手预热与冒烟，不计入分配。
4. `store_12n.sh`、`kv_sampler_12n.py`（每实例 `/metrics` + 四台 GPU）、`smoke12n.sh`、`common12n.env`、`run_group.sh`。

## 3. 步骤

1. 环境：12 台为全新容器。端口 36022 起 sshd（`/etc/ssh/agent_keys/authorized_keys`），从旧四台分发权重（806 GB）、
   数据集、两个 venv、uv Python、`headrb1_fix` 树与 JIT 缓存；软件部分统一以 129.209 为准再同步一次。
2. 预检：组 C 跨机 NCCL（PP 段间）。
3. 冒烟（三组并行）：短问答 / 9K 两轮 / store reset 后命中、P0 冷热 prefill、16 并发 AgentX 180 s。
4. 正式（三组并行）：p128:1800 → p256:1800。
5. 报告：与 S1 同构，三组并列，并以 S1 p256 为参照。

## 4. 执行记录

### 4.1 环境（2026-11-03 00:00–00:27）

- 12 台是太极任务 `task_jiazhimi_20261102232353_2dc81a43` 的容器（1 launcher + 11 worker，8×H20-3e，驱动 535，
  Ubuntu 22.04），`/dockerdata` 为空的 9 TB 卷，`/root/.ssh` 只读。各台起 36022 端口 sshd，`authorized_keys` 放
  任务公钥 + 开发机 + 旧四台的公钥。
- 分发：`setup/copy_node.sh`（8 路 tar-over-ssh 传权重 + 1 路传其余），`setup/fanout_queue.sh`（已完成的机器即成为源）。
  每台约 280–300 s（约 2.9 GB/s）。
- 偏差与修正：
  1. 旧四台的软件并不一致：129.234 / 131.87 的 `aiperf-venv`、`headrb1_fix` 树、venv 与 129.209 不同（文件数、字节数都不同），
     25.81 的 hub 还多缓存了 DeepSeek-V3.2、MiniMax-M3 等模型。改为权重可取自任一台，软件统一从 129.209 再同步，
     hub 只拷 V4-Pro、数据集、tokenizer 三个仓库。
  2. 9 路并行解包往同一新目录写时偶发父目录竞争（2 次，各丢 1 个 blob），补拷后改为先建目录再并行。
  3. `ssh host cmd args` 会把远端 argv 拼成一个字符串，空参数和带空格的参数会错位；仓库列表改为逗号分隔。
- `setup/verify_copy.sh`：12 台全部路径的文件数与字节数与 129.209 一致；`scheduler.py` md5 一致。
- 组 C 段间 NCCL（1 GiB，默认 HCA）：26.15↔26.110、26.110↔25.205、25.205↔27.103 all_reduce 22.7–23.5 GB/s、
  send/recv 21.1–23.1 GB/s，PASS。

### 4.2 冒烟（00:27–01:01，三组并行，`runs12n/smoke1/`）

三组全部通过：短问答、9K 两轮（第二次本地前缀命中 8,960 token）、store reset 后命中 21,760 / 21,821；
四对（A）/ 三对（B、C）P→D 握手预热全部成功，交接 0 失败；16 并发 AgentX 180 s 0 取消 0 错误。
粘性路由：A 的 15 个会话无一跨 P，新会话 7 / 7，子代理 8 次跟随父会话；C 的 P 前缀本地命中 94%。

| 项 | A / B（TP8） | C（PP4×TP2） |
| --- | --- | --- |
| 每卡权重 | 102.78 GiB | 97.7–104.2 GiB（四段不均） |
| P 每卡 KV / 实例 token | 20.98 GiB / 0.99M | 20.1–26.7 GiB / 3.58M（取最小段） |
| D 每卡 KV / 实例 token | 18.03 GiB / 0.85M | 17.3–23.8 GiB / 3.08M |
| P0 冷 prefill 16K / 64K / 128K | 3.71 / 16.06 / 35.13 s | 6.02 / 14.00 / 25.31 s |
| 热前缀 64K + 6K | 1.81 s | 4.10 s |
| 16 并发 ITL 均值 | 13.2–13.9 ms | 25.5 ms |
| warmup（14 条） | 566–587 s | 456 s |

warmup 每条约 33–42 s（S1 为 22 s/lane），据此 p128 / p256 的 warmup 约 65–80 min / 2.2–2.6 h。

### 4.3 正式（01:04–05:40，三组并行，`runs12n/formal/{A,B,C}/`）

六档全部 `completed`、0 错误；报告 `agentx_12node_20261103/report_agentx_12node.html`，数据 `agentx_12node_20261103/data/formal/`。
A 的 p128 晚约 11 min（pool owner 启动 1 s 后自停，重试后正常）。

| 档 | 窗口内 tok/s | TTFT 均值 s | ITL ms | 完成 / 取消 | D 抢占 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A p128 / p256 | 381 / 241 | 180 / 303 | 113 / 160 | 614 / 43、406 / 175 | 0+61 / 58+17 |
| B p128 / p256 | 93 / 20 | 367 / 827 | 186 / 631 | 192 / 113、100 / 188 | 77 / 74 |
| C p128 / p256 | 430 / 23 | 9.6 / 32.5 | 197 / 178 | 1,058 / 12、137 / 226 | 0 / 103 |

- 三组的瓶颈都是 D 的 KV 容量：D 写满后原生 vLLM 抢占并在 D 上本地重算整个 prompt，NIXL 拉取停滞、生成降到个位数 tok/s；P 的排队主要是 D 反压
  （P 持有已 prefill、待 D 拉取的 KV，等待原因几乎全是 capacity）。
- A 的两个 D 按请求轮询，长上下文分布不均：p128 D₀ KV 0.23、D₁ 0.77 且抢占 61 次。
- C p256 约第 5 分钟 D 写满，一次抢占 103 条，此后 NIXL 成功传输计数停在 3,904。
- 分析修正：P 被 KV 堵住时调度器每步重查前缀缓存，`prefix_cache_queries_total` 被放大几十到上百倍；P 新计算量改用引擎日志的 prompt throughput。

### 4.4 补测 p32 / p64（2026-11-03 13:01 起，三组并行，同一 `runs12n/formal/{A,B,C}/`）

配置与 p128 / p256 完全相同（窗口 1800 s + grace 600 s，D `max-num-seqs` / capture 128），顺序 p32 → p64。
17:20 全部完成，六档 0 错误；报告 `report_agentx_12node_detail.html`（四档）已重建。

| 档 | 窗口内 tok/s | TTFT 均值 s | ITL ms | 完成 / 取消 | D KV 峰值 / 抢占 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A p32 / p64 | 488 / 782 | 4.0 / 6.7 | 21 / 30 | 1,021 / 0、1,589 / 0 | 46% / 0、82% / 0 |
| B p32 / p64 | 419 / 121 | 3.1 / 155 | 32 / 156 | 892 / 0、271 / 10 | 84% / 0、100% / 59 |
| C p32 / p64 | 190 / 300 | 4.7 / 5.6 | 77 / 117 | 395 / 2、623 / 0 | 23% / 0、43% / 0 |

- 悬崖位置与 D 总 KV 成正比：B（0.85M）p32→p64、A（1.70M）p64→p128、C（3.08M）p128→p256。悬崖之前 D GPU 97–100%、吞吐由 D 解码算力决定；
  A p64 782 tok/s 为本轮最高（高于 S1 p256 734）。C 的 PP4×TP2 D 小批解码慢，吞吐随并发上升（190 → 300 → 430）。
- 重跑三档：
  1. C p32 首跑 P₀ 的 8 个 rank 卡在 `torch.distributed.new_group`（7 分钟无进展，其余三个实例正常），中止后重跑；栈 `C_p32_hang1/hang_dumps/`。
  2. B p64、C p64 首跑 AIPerf record processor 在 warmup 期间报 “Dataset configuration not received after 300.0s” 后全部退出（dataset manager 0.41 s 即配置完成，
     PUB/SUB 晚订阅丢消息），`profile_export.jsonl` 为空、client 永不结束；`run_case_12n.py` 加看门狗（AIPerf 日志出现 `entered FAILED state` 即中止），两档重跑。
  首跑现场：`runs12n/formal/C/C_p32_hang1/`、`{B,C}_p64_aiperf_fail1/`。

### 4.5 后续

p128 / p256 下 2P2D 低于参考报告的 1P1D，根因是 D 侧抢占后只能本地重算（NIXL 只交接一次、D 无前缀缓存与 store 兜底）。
本分支的打包 KV 布局不支持 MooncakeConnector，后续改用本地 main 分支（原生 vLLM，cc1d020）作 baseline，
见 `PLAN_agentx_12node_main_baseline.md`（1P1D 可行性已验证）。
