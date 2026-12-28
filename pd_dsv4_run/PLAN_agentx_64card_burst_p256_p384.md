# 64 卡 × 2 组：MTP + Humming D 四布局，burst 模式 p256 / p384（计划）

状态：已完成（2026-11-08 05:20–14:28，八档全部完成，结果见 §10.5）。前序：`PLAN_agentx_64card_mtp_humming.md` §11.4（spread p128 / p256 / p384、
`mtp_p384_1h_r3_U` 的 1 h burst 复查）。本计划的结果只在 burst 模式内部比较，**不与 spread 结果直接比较**。

## 0. 要回答的问题

1. burst 模式（全部 lane 同时激活）下，四个布局在 p256 / p384 的稳态吞吐、TTFT、ITL 如何排序；
   5P3D 与 4P4D 的相对关系与 spread 下的结论是否一致。
2. 哪些布局 / 档位触到 D 的 KV 上限（capacity 等待、抢占），与 §1 的估算是否一致。
3. 复现性：组 R 的 PP2×TP4 5P3D p384（不同机器）与 `mtp_p384_1h_r3_U` 第 15–45 min 是否一致。

## 1. 原理与预期

**burst 与 spread 的差别。** spread 下每条 lane 要等完自己快照点之后的剩余空闲才发首请求，场景禁止截断单条 trace 的空闲，
全局 10 s 空闲快进在高并发下从不触发。按 AIPerf 的种子规则逐 lane 重算（与日志的 first-request spread 完全一致），
第 15–30 min 平均只有 62–64% 的 lane 活跃（P128 82.2、P256 155.5、P384 238.0），1 h 内仍有约 28% 的 lane 一次都不发。
burst 把每条 lane 的首请求放到 t=0：全部 lane 同时活跃且同步起跑，约等于 spread 下名义并发 N ÷ 0.62 的负载。

**统计窗口。** `mtp_p384_1h_r3_U` 的 5 min 分窗：前 15 min 是同步起跑造成的积压消化（P 排队 364 → 52、
输出 956 → 2,677 tok/s、TTFT 210 → 68 s，在途从第 0 min 起就在约 460），15 min 后每 5 min 吞吐在 2,537–2,760 之间。
统计第 15–45 min 与第 30–60 min 相比：吞吐差 0.3%、ITL 1.4%、TTFT 4%、req/s 10%。所以每档窗口 2,700 s，统计第 15–45 min。

**D 的 KV 需求估算（待验证）。** D 的 KV 占用 ≈ 0.62 × 在途上下文，绝对量由客户端决定、与布局无关；
标定得到每个活跃 lane 约 56–69K token（spread P128 / P256 / P384 与 burst P384，越拥塞越高）。
burst p256 需求 ≈ 256 × 60–69K = 15.3–17.7M；burst p384 ≈ 26.4M（由 1 h burst 的在途上下文估算，其他布局的在途数会不同，只作量级参考）。

| 布局 | D 池（token） | burst p256 需求 / 池 | burst p384 需求 / 池 |
| --- | --- | --- | --- |
| TP8 4P4D（A8m） | 4 × 2.51M = 10.0M | 1.5–1.8× | 约 2.6× |
| TP8 5P3D（B8m） | 3 × 2.51M = 7.5M | 2.0–2.4× | 约 3.5× |
| PP2×TP4 4P4D（E8m） | 4 × 5.06M = 20.3M | 0.76–0.87× | 约 1.3× |
| PP2×TP4 5P3D（H8m） | 3 × 5.06M = 15.2M | 1.0–1.2× | 约 1.7×（实测：KV 99%、capacity 220.5） |

预期：除 PP2×TP4 4P4D p256 外都会贴着 D 的 KV 上限；5P3D 少一台 D、超订更重，burst 下 4P4D 大概率不低于 5P3D，
最接近的一档是 PP2×TP4 p256。

## 2. 资源与分组

三个太极实例（用户给的链接，128 卡）。11-08 05:15 只读体检（36022 可达、GPU 是否空闲、软件是否齐全）：

| 链接 | 实例 / 任务 | 主机 | 现状 |
| --- | --- | --- | --- |
| 1 | `8b1d89f7a1b06b7a01a1b7c726620b1f` | 待查（按 128 卡推算 4 台） | 本地无记录；太极接口返回 401，需在浏览器重新登录 OA 后按 `taiji-gpu-access` 第 1–4 步引导与体检 |
| 2 | `8b1d89cca1b06b6401a1b0be29df0064`（`task_jiazhimi_20261106035319_20de3481`） | 129.54（launcher）、128.59、25.24、129.138、129.189、24.137、128.93、130.4 | 8 台可达、GPU 空闲；6 台齐全（`vllm_main_ab`、`vllm_main_ab12`、`/dockerdata/.vllm_main`、权重、数据集、`scripts12n`）；25.24、129.138 只有权重与数据集（11-07 时被他人占用，现已空闲，开跑前再确认） |
| 3 | `8b1d89aea1a5a7cf01a1ab6ffe7e0c6f`（`task_jiazhimi_20261105191932_57073acd`） | 27.241（launcher）、27.103、130.9、24.230 | 4 台可达、空闲、齐全（组 U 前四台，修正后的脚本已部署在 27.241） |

| 组 | 主机（第一台为头） | 布局 |
| --- | --- | --- |
| Q（TP8） | 27.241、27.103、130.9、24.230、L1₀、L1₁、L1₂、L1₃（链接 1 的 4 台） | A8m：P₀–P₃ 在链接 3，D₀–D₃ 在链接 1；B8m：P₀–P₄ 在链接 3 + L1₀，D₀–D₂ 在 L1₁–L1₃ |
| R（PP2×TP4） | 128.59、129.54、129.189、24.137、25.24、129.138、128.93、130.4 | E8m 四对：128.59+129.54、129.189+24.137、25.24+129.138、128.93+130.4；H8m 前三对 + 128.93、130.4 各一个单机 PP2×TP4 P |

- PP2×TP4 的跨机流水线放在同一个太极任务内（链接 2 的四对），降低跨任务网络风险；TP8 只有跨机 P→D 与 store 流量，组 U 已跨三个任务跑过。
- 组 R 的头用 128.59 而不是 launcher 129.54：129.54 现在 `free` 只报 1,433 GB 可用（849 GB 页缓存未计为可回收），
  1,800 GB 的 store 池需要约 2.1 TB；128.59 可用 2,184 GB、有 AIPerf 环境。开跑前在两台上再看一次 `free -g`。
- 链接 1 若不是 4 台、无法引导，或实例不在运行：停下问用户（备选是组 U 原来的 26.15、25.88、128.37、131.87，但不在本次授权列表里）。

## 3. 实验矩阵（两组并行，各 4 档）

| 组 | 顺序 | 树 |
| --- | --- | --- |
| Q | A8m p256 → B8m p256 → A8m p384 → B8m p384 | `MAIN_TREE=/dockerdata/vllm_main_ab` |
| R | E8m p256 → H8m p256 → E8m p384 → H8m p384 | `MAIN_TREE=/dockerdata/vllm_main_ab12`（H8m 全 PP2×TP4，store 统一命名空间） |

同档两布局相邻，减少机器状态漂移对 4P4D / 5P3D 比较的影响。共同配置（其余同 MTP + Humming 轮）：

```
MAIN_RUNNER_V2=1 MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2 MAIN_D_MOE=humming MAIN_D_MAX_BATCHED_TOKENS=2048
MAIN_RETENTION=2048 AGX_STORE_POOL=1800GB AGX_BURST_PHASE_STARTS=1   # 档：256:2700 / 384:2700，AGX_GRACE=600，seed 42
```

store 池四档都用 1,800 GB（burst p384 峰值 1,580 GB，已到 90% 淘汰水位）。标签加 `_b`（如 `A8m_4p4d_b`），
case 目录 `<标签>_p256 / _p384`，运行目录 `runs12n/main_formal/burst45_Q`、`burst45_R`。启动（每组一条，`R1_SPEC` 四段用 `;` 串接）：

```bash
E=MAIN_TREE=/dockerdata/vllm_main_ab,MAIN_RUNNER_V2=1,MAIN_SPEC_METHOD=mtp,MAIN_SPEC_K=2,MAIN_D_MOE=humming,MAIN_D_MAX_BATCHED_TOKENS=2048,MAIN_RETENTION=2048,AGX_STORE_POOL=1800GB,AGX_BURST_PHASE_STARTS=1
RUN_NAME=burst45_Q R1_SPEC="A8m A8m_4p4d_b $E 256:2700;B8m B8m_5p3d_b $E 256:2700;A8m A8m_4p4d_b $E 384:2700;B8m B8m_5p3d_b $E 384:2700" \
  bash setup/launch_main_formal.sh Q
# 组 R 同上：E 里换成 vllm_main_ab12，布局 E8m / H8m，标签 E8m_4p4d_b / H8m_5p3d_b，RUN_NAME=burst45_R，最后一个参数 R
```

## 4. 脚本改动（`agentx_12node_20261103/`）

1. `scripts12n/run_case_12n.py`：`--group` 的 choices 加 `Q`、`R`。
2. `scripts12n/common12n.env`：`GROUP_Q_HOSTS`、`GROUP_R_HOSTS`（链接 1 的主机定下后填）。
3. 头节点映射 `HEADS`：`setup/launch_main_formal.sh`、`collect_main.sh`、`status12n.sh` 加 `[Q]=28.12.27.241 [R]=28.12.128.59`。
4. 同步 `scripts12n/` 到 16 台（头节点跑 `run_case_12n.py`、代理与分析，每台跑 `start_main.sh`）。组 R 八台现在是修正前的版本
   （`run_case_12n.py` md5 `ac34e9ad`、`mc_proxy.py` `5eafd19d`，本地为 `84c53eb3` / `a95a76b5`），
   必须带上 11-07 夜里的三处修正：RLIMIT_NOFILE 软限提到硬限、AIPerf “aborting run early” 判失败、代理 `keepalive_expiry=2.0`；
   以及 `AGX_BURST_PHASE_STARTS` 与分析的 `--skip-seconds` / `WINDOW_SKIP`。同步后核对 16 台 `start_main.sh`、`store_12n.sh`、
   `kv_sampler_12n.py`、`mc_proxy.py`、`run_case_12n.py` 的 md5。

## 5. 准备（约 1.5–2.5 h，视链接 1 而定）

1. 链接 1：浏览器登录 OA → `taiji-gpu-access` 第 1–4 步（保存登录信息、口令引导 36022、`probe.sh` 体检）；
   组 Q 八台跨两个任务，跑 `trust_merge.sh` 让头节点能 ssh 到每台。`busy>0` 或 `vllm>0` 先停下告诉用户。
2. 环境分发（`setup/copy_main4.sh` / `fanout_queue.sh`，从齐全的机器扇出，避开另一组的 bond1 流量）：
   - 链接 1 的 4 台：`/dockerdata/.vllm_main`、`vllm_main_ab`、TP8 的 JIT 缓存、`scripts12n`；缺权重时用 `copy_node.sh`（约 864 GB，另加约 1 h）。
   - 25.24、129.138：`/dockerdata/.vllm_main`、`vllm_main_ab`、`vllm_main_ab12`、PP2×TP4 + chunk 2048 的 DeepGEMM JIT 缓存、`scripts12n`。
   - 校验：`setup/verify_main.sh`（组 Q：REF 27.241、TREE `vllm_main_ab`；组 R：REF 128.59、TREE `vllm_main_ab12`）。
3. 冒烟（两组并行，只做检查，`SMOKE_CASE=16:0`；新机器所在的组再跑一次默认的 `16:180`）：
   组 Q 用 A8m（四条 P→D 覆盖全部 8 台），组 R 用 E8m（四对覆盖全部 8 台）。
   判据：每条 P→D 路径三项检查全过、每个 P 的 store 命中约 21,760 / 21,821、0 分片错误、D 接受长度约 2.2、KV 与预期一致
   （TP8 D 约 2.51M、PP2×TP4 D 约 5.06M token）。

## 6. 运行与监控

- 每组一个监控（每 60 s）：case 状态、AIPerf 阶段行、代理日志里的 `Prefill request … failed` 与 `Too many open files`、
  D 的在跑 / capacity / deferred / KV / 抢占计数、P 的排队与 KV。
- 任一 warmup 请求失败会让 AIPerf 中止整档（场景设计如此）；`run_case_12n.py` 会把它判为失败，链条继续下一档。
  失败的 case 目录改名为 `<case>_<原因>_failed`，在本组最后补跑。
- burst warmup 时 D 的 KV 会被预留占满（D 先预留、P 再推送），这是正常现象；要盯的是 P 的 KV 是否因 D 迟迟不收而涨满（P 停摆）。

## 7. 判据与产出

- 收集：`WINDOW_SKIP=900 bash setup/collect_main.sh main_formal burst45_Q burst45_R`（统计第 15–45 min）。
- 每档：窗口吞吐、req/s、TTFT、ITL、在途；D 每台在跑、KV、capacity 等待、抢占（计数器增量）、接受长度、单轮耗时；
  P 排队、GPU、prompt 来源（GPU / store / 新算）；瓶颈占比。
- 平稳性：第 15–45 min 的 6 个 5 min 窗口吞吐都在均值 ±5% 内，否则标注。
- 复现：组 R 的 H8m p384 对照 `mtp_p384_1h_r3_U` 第 15–45 min（2,673 tok/s、TTFT 72.1 s、ITL 92.8 ms、在途 480、capacity 231），
  吞吐差在 ±3% 内视为可复现。
- 对照 §1 的预期：哪几档 D 的 KV 到 99% 并出现持续 capacity 等待；4P4D 与 5P3D 的排序。
- 报告：`report_agentx_12node_main_detail.html` 加 burst 一节（或单独的 HTML），执行记录写在本文件 §10。

## 8. 时间估算

| 阶段 | 耗时 |
| --- | --- |
| 链接 1 引导、环境分发、校验 | 1–2 h（需拷权重再加约 1 h） |
| 冒烟（两组并行） | 约 30 min |
| 正式：p256 每档约 1.5 h（启动 10 + burst warmup 约 25 + 窗口 45 + grace ≤10 + 拆除 2 min），p384 每档约 1.7 h（warmup 约 35 min） | 每组约 6.4 h，两组并行 |
| 汇总 | 约 1 h |

p256 的 burst warmup 按 p384 实测 2,099 s × 247 / 363 条估算；TP8 P 的冷 prefill 速度未测，可能偏差。

## 9. 风险

1. 链接 1 的主机数、状态与环境未知，需要 OA 登录；实例不在运行就停下，不替用户启动。
2. 25.24、129.138 在 11-07 被他人占用，现 GPU 空闲；开跑前再确认无人使用。
3. TP8 两个布局的 D 预计超订 1.5–3.5×：capacity 等待与抢占会很多，被抢占的请求从 store 重载 KV；
   要盯 D 引擎错误、P 停摆，以及 TTFT 是否大到接近 10,800 s 的请求超时。
4. 单个 warmup 请求失败即整档作废；fd 上限与 keep-alive 竞争已修，其他瞬时错误仍可能出现，只能补跑。
5. 每档只跑一次：吞吐单次波动约 ±2%；burst 状态本身在缓慢松弛（P384 一小时内在途降约 8%），第 15–45 min 窗口内也有小幅漂移。
6. 两组 TP8 / PP2×TP4 在不同机器上：同组内 4P4D 与 5P3D 的比较可靠，跨组比较要注明机器不同。

## 10. 执行记录

### 10.1 准备（11-08 05:20–05:47）

- 太极接口对三个实例都返回 401（OA 会话过期），浏览器已跳到 OA 登录页，等用户登录；链接 1 尚未引导，组 Q 暂缓。
- 体检（`probe.sh`）：链接 2 的 8 台、链接 3 的 4 台全部空闲（busy=0、vllm=0）。`trust_merge.sh` 对这 12 台合并密钥（链接 3 → 链接 2 可 ssh）。
- 组 R 头节点 128.59：`free` 可用 2,185 GB；AIPerf 与 27.241 相同（md5 一致，支持 `--burst-phase-starts`）；
  AIPerf tokenizer 仓库原本缺 46 个权重 blob（离线 AIPerf 会报 `IncompleteSnapshotError`），从 27.241 补拷 274 GB（102 s）。
- 25.24、129.138：从 128.59 拷 `/dockerdata/.vllm`（+ `.vllm_main` 链接）、`vllm_main_ab`、`vllm_main_ab12`、JIT 缓存（17–19 s / 台）；
  组 R 八台 JIT 缓存取并集（`--skip-old-files`）。`verify_main.sh`（REF 128.59、TREE `vllm_main_ab12`）：树 / venv / `.so` 全一致；
  25.24、129.138 OK，其余 5 台只差同路径不同大小的缓存条目（JIT 日志、`ComputeCache/index`、各机独立编译的同 key kernel），按路径比 0 缺失。
  组 Q 已知 4 台（REF 27.241、TREE `vllm_main_ab`）同样只差缓存条目大小。
- 脚本：`run_case_12n.py` 加组 `Q`、`R`；`common12n.env` 加 `GROUP_R_HOSTS`、`GROUP_Q_HOSTS`（暂只有链接 3 的 4 台，待补链接 1）；
  `launch_main_formal.sh` / `collect_main.sh` / `status12n.sh` 加 `[Q]=28.12.27.241 [R]=28.12.128.59`；新增 `setup/monitor_burst.sh`（§6 的每 60 s 监控，
  日志 `/root/.ukv12/monitor_<run>.log`）。`scripts12n/`、`setup/` 同步到 12 台，`start_main.sh`、`store_12n.sh`、`kv_sampler_12n.py`、
  `mc_proxy.py`（`a95a76b5`）、`run_case_12n.py`、`common12n.env` md5 与本地一致。

### 10.2 冒烟

| 冒烟 | 组 | 结果 |
| --- | --- | --- |
| E8m `16:180` + burst（`runs12n/burst45_smoke/e8m_R`，05:29–05:45） | R | 四个 P 三项检查全过、store 命中 21,760 / 21,821；KV D 5,099,439 / P 1,601,557 token（与 11-07 的 E8m 逐位相同）；AgentX 16 并发：完成 146 / 取消 0 / 错误 0，交接 1,568 次 317 GB 0 失败，store 0 错误，D 抢占 0，D 接受长度 2.19–2.51 |

### 10.3 正式

- **组 R 首次（05:47:08，`runs12n/main_formal/burst45_R/`）作废**，两档都没进 warmup：
  - E8m p256（`E8m_4p4d_b_p256_pinmem_failed`）：store 05:52:01 起好（1.8 TB 注册 4 m 45 s），05:53:01 头节点 D₀ 第 0 段四个 worker 在
    V2 runner 的 `UvaBuffer`（`torch.zeros(pin_memory=True)`，每 worker 256 MiB）同时报 `cudaErrorInvalidValue`。当时头节点 free 32 GB、
    page cache 348 GB（开跑前 page cache 1,557 GB：冒烟读权重 + tokenizer 拷贝）。单独复现（store 1.8 TB 起好后，NUMA 1 只剩 4.9 GB、
    再把 page cache 灌满到 free 10 GB）GPU 0 / 4 各 pin 256 MiB 与 8 GiB 都成功——判断为 8 个 worker 同时初始化时的瞬时内存压力，未能单独复现。
  - H8m p256（`H8m_5p3d_b_p256_oom_stopped_failed`）：前一档 `store --stop` 只等端口关闭，1.8 TB 的释放还要约 80–90 s（约 20 GB/s），
    下一档 2 s 后又开始分配 1.8 TB → **物理机全局 OOM**，05:57 内核 OOM killer 杀了宿主机进程（NetworkManager、systemd-journal、
    tagent、os_monitor、prometheus 抓取等，共 35 次）。05:57:39 手动中止该档（`PAUSE` + SIGTERM），之后整条链条停掉。
  - 同一竞争在 11-07 已经发生过：27.241 的内核日志在 15:49（`mtp_p384_U` 的 E8m p384 → H8m p384 交界）与 22:37（1 h burst r2 → r3）
    各有一串全局 OOM（杀了 P2PAgent、underlay-device 等），当时没被注意到。
  - 修正（`store_12n.sh`）：起 store 前等到 `MemAvailable` ≥ 池 + `STORE_RESERVE_GIB`（默认 300 GiB），最多 15 min，否则该档失败；
    `STORE_DROP_CACHES=1` 时 store 起好后 `sync; echo 1 > /proc/sys/vm/drop_caches`（只丢干净的 page cache），让头节点的引擎在真空闲内存上启动。
- **组 R 06:10:37 重启**：`runs12n/main_formal/burst45_r2_R/`，E8m_4p4d_b p256 → H8m_5p3d_b p256 → E8m_4p4d_b p384 → H8m_5p3d_b p384
  （§3 的命令，`E` 加 `STORE_DROP_CACHES=1`）。store 06:15 起好、丢 cache 后头节点 free 311 GB；八个实例全部起来（D₀ 第 0 段正常），
  06:20 进 burst warmup（06:26 为 63 / 247），0 prefill 失败、0 fd 报错、无新 OOM。监控：`/root/.ukv12/monitor_burst45_r2_R.log`。
- 组 Q：链接 1 于 06:30 登录后引导，见 §10.4。

### 10.5 结果（八档全部完成，p256 于 11-08 10:55、p384 于 16:25 汇总）

统计第 15–45 min（`WINDOW_SKIP=900 setup/collect_main.sh main_formal burst45_r2_R burst45_Q`，数据 `agentx_12node_20261103/data/main_formal/*_b_p256*`）。
四档交接 0 失败、引擎 0 错误；每档的 store 内存守卫都在档间等了约 1.5 min（“waiting for 2100 GiB available (≈500 GiB now)”），两台头节点无新 OOM。

| 档 | 窗口 tok/s | req/s | TTFT 均值 s | ITL ms | 在途 | 错误 / 取消 | D 每台在跑 | D KV | D capacity / deferred | D 抢占 | P 排队 | P 来源 GPU/store/新算 % | 瓶颈 P/D/同/节奏 % | 5 min 窗口（最大偏离） |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- | --- | --- |
| A8m TP8 4P4D | 2,067 | 2.18 | 104.0 | 32.0 | 293 | 0 / 0 | 16.1 | 98% | 120.5 / 107.8 | 609 | 208.2 | 0/93/7 | 25/1/74/0 | 1,929–2,184（6.7%） |
| B8m TP8 5P3D | **2,412**（+16.7%） | 2.66 | 70.8 | 38.7 | 283 | 0 / 2 | 30.4 | 98% | 162.1 / 28.4 | 555 | 132.8 | 0/94/6 | 6/0/94/0 | 2,354–2,525（4.7%） |
| E8m PP2×TP4 4P4D | **3,018** | 3.36 | 37.6 | 44.2 | 258 | 1 / 1 | 32.8 | 75% | 0 / 126.7 | 0 | 92.8 | 17/77/6 | 99/0/0/1 | 2,782–3,252（7.8%，上升） |
| H8m PP2×TP4 5P3D | 2,643（−12.4%） | 2.99 | 13.8 | 85.0 | 260 | 0 / 4 | 73.3 | 99% | 18.1 / 22.2 | 430 | 15.8 | 60/34/6 | 20/4/76/1 | 2,551–2,842（7.5%） |

- 与 §1 预期对照：PP2×TP4 4P4D p256 是唯一没贴 D 上限的一档（KV 75%、capacity 0、抢占 0，估算 0.76–0.87×），其余三档 D KV 98–99% 且持续抢占——一致。
  排序只对了一半：PP2×TP4 下 4P4D 比 5P3D 高 14%；TP8 下反而 5P3D 高 17%——TP8 P 只有 0.77M token KV，4P4D 每台 P 排队 52、GPU 前缀命中 0%，
  P 是主瓶颈，5P3D 多一台 P 的收益大于少一台 D 的损失。
- 平稳性：只有 B8m 在 ±5% 内；E8m 第 15–45 min 仍在爬升（2,855 → 3,252 → 3,113），A8m 最后一窗跌到 1,929，H8m 最后一窗跳到 2,842，均需标注。
- E8m 的 1 个错误：客户端到代理的 `ServerDisconnectedError`（代理日志无错误，引擎 0 错误），与 11-07 TP8 p256 的那 1 条同类。
- warmup 实测：A8m 2,430 s、B8m 2,026 s、E8m 1,746 s、H8m 1,352 s（§8 按 25 min 估，TP8 偏长）。

**p384**（组 R 12:44:53、组 Q 14:28:25 全部完成；同样统计第 15–45 min，数据 `*_b_p384*`）。四档交接 0 失败、传输 0 失败、引擎 0 错误、请求 0 错误，两台头节点无新 OOM。

| 档 | 窗口 tok/s | req/s | TTFT 均值 s | ITL ms | 在途 | 取消 | D 每台在跑 | D KV | D capacity / deferred | D 抢占 | P 排队 | 瓶颈 P/D/同/节奏 % | 5 min 窗口（最大偏离） | warmup s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | --- | ---: |
| A8m TP8 4P4D | 1,899 | 2.09 | 215.8 | 31.6 | 525 | 0 | 14.5 | 98% | 346.3 / 120.2 | 471 | 444.5 | 34/0/66/0 | 1,614–2,227（17.3%） | 3,465 |
| B8m TP8 5P3D | **2,242**（+18.1%） | 2.54 | 170.7 | 36.3 | 512 | 0 | 26.8 | 98% | 386.2 / 44.7 | 520 | 379.1 | 17/0/83/0 | 2,058–2,408（8.2%） | 2,779 |
| E8m PP2×TP4 4P4D | 2,587 | 3.09 | 91.6 | 79.6 | 489 | 2 | 50.2 | 99% | 134.3 / 152.8 | 666 | 251.9 | 19/0/81/0 | 2,473–2,755（6.5%） | 2,562 |
| H8m PP2×TP4 5P3D | **2,653**（+2.6%） | 3.25 | 73.2 | 92.8 | 481 | 5 | 81.8 | 99% | 234.0 / 2.3 | 504 | 45.9 | 0/1/99/0 | 2,548–2,849（7.4%） | 2,043 |

- **复现（§0 问题 3）**：组 R 的 H8m p384（不同机器）2,653 tok/s、TTFT 73.2 s、ITL 92.8 ms、在途 481、D capacity 234.0，
  对照 `mtp_p384_1h_r3_U` 第 15–45 min 2,673 / 72.1 / 92.8 / 480 / 231——吞吐差 −0.7%，在 ±3% 内，**可复现**。
- **D 的 KV 上限（§0 问题 2）**：p384 四档 D KV 全部 98–99%、持续 capacity 等待与 471–666 次抢占，与 §1 的 1.3–3.5× 超订一致；
  p256 只有 PP2×TP4 4P4D 没贴上限。
- **排序（§0 问题 1）**：TP8 下 5P3D 两档都赢（p256 +16.7%、p384 +18.1%，spread p256 为 +20%）；PP2×TP4 下 p256 4P4D 赢 14%
  （spread p256 为打平 −2%），p384 5P3D 小胜 2.6%（spread p384 为 +5.1%，只略超 ±2% 的单次波动）。§1 预期“burst 下 4P4D 大概率不低于 5P3D”
  只在 PP2×TP4 p256 成立。
- 过了饱和点再加并发只增加排队与抢占：p256 → p384 的吞吐 A8m −8%、B8m −7%、E8m −14%、H8m +0.4%，TTFT 全部约翻倍。
- 平稳性：p384 四档都超出 ±5%（A8m 最差，第 15–20 min 只有 1,614，最后一窗 2,227），burst 的积压在 45 min 内尚未完全松弛，比较时需注明。

### 10.4 链接 1 与组 Q（06:30–）

- 链接 1 = 实例 `8b1d89f7a1b06b7a01a1b7c726620b1f`（任务 `task_jiazhimi_20261108045010_d9724144`，11-08 04:50 起，`TRAINING_RUNNING`），
  4 台：26.210（launcher）、131.123、27.202、26.17；`pw_boot.sh` 全部引导成功，`probe.sh` 全部空闲、`/dockerdata` 为空。
  `trust_merge.sh` 对 16 台合并（各 10 把密钥）。
- 分发（06:32–06:38，链接 3 → 链接 1 一对一并行，不经组 R 的机器）：`copy_main4.sh`（权重 92 文件 864,739,856,896 字节、数据集、
  `/dockerdata/.vllm`、uv Python、JIT 缓存）+ `vllm_main_ab`，`.vllm_main -> .vllm`；JIT 缓存在组 Q 八台取并集。
  `verify_main.sh`（REF 27.241、TREE `vllm_main_ab`）：树 / venv / `.so` 一致，按路径比 0 缺失。
- `GROUP_Q_HOSTS` = 27.241、27.103、130.9、24.230、26.210、131.123、27.202、26.17（A8m：P₀–P₃ 链接 3，D₀–D₃ 链接 1；
  B8m：P₄ = 26.210，D₀–D₂ = 131.123、27.202、26.17）；`scripts12n/`、`setup/` 同步到 16 台，md5 一致。
- 冒烟 A8m `16:180` + burst（`runs12n/burst45_smoke/a8m_Q`，06:40–06:54）：四个 P 三项检查全过、store 命中 21,760 / 21,821；
  KV D 2,508,301 / P 768,446 token（与 11-07 的 A8m 相同）；AgentX 16 并发：完成 166 / 取消 0 / 错误 0，交接 1,720 次 710 GB 0 失败，
  D 抢占 0，D 接受长度 2.14–2.21。
- **组 Q 06:55:57 起**：`runs12n/main_formal/burst45_Q/`，A8m_4p4d_b p256 → B8m_5p3d_b p256 → A8m_4p4d_b p384 → B8m_5p3d_b p384
  （§3 的命令，`E` 加 `STORE_DROP_CACHES=1`）。监控：`/root/.ukv12/monitor_burst45_Q.log`。

## 11. 追加：四布局 burst p128（11-08 21:30 起，用户要求）

- 机器：只用链接 1、链接 3（即组 Q 的八台），四个布局在同一组上串行：A8m p128 → B8m p128 → E8m p128 → H8m p128，
  `128:2700`、统计第 15–45 min，其余同 §3（`AGX_STORE_POOL=1800GB`、`AGX_BURST_PHASE_STARTS=1`、`STORE_DROP_CACHES=1`）；
  A8m / B8m 用 `vllm_main_ab`，E8m / H8m 用 `vllm_main_ab12`（统一 store 命名空间）。
- E8m / H8m 在组 Q 上的放置：PP 对 27.241+27.103、130.9+24.230（链接 3）、26.210+131.123、27.202+26.17（链接 1），每对在同一太极任务内；
  H8m 的两个单机 PP2×TP4 P 在 27.202、26.17。注意 p256 / p384 的 E8m / H8m 在组 R（链接 2）上跑，与本节不是同一批机器。
- 准备（21:20–21:35）：八台空闲；链接 1 补拷 `vllm_main_ab12`（链接 3 一对一），`verify_main.sh`（REF 27.241、TREE `vllm_main_ab12`）
  树 / venv / `.so` 一致；JIT 缓存八台再取一次并集，按路径比 0 缺失。
- 冒烟：E8m 只做检查（`SMOKE_CASE=16:0`，`runs12n/burst45_smoke/e8m_Q`，21:35–21:43），覆盖链接 1 内的两个 PP 对：
  四条 P→D 路径三项检查全过、每个 P store 命中 21,760 / 21,821，八个实例 0 错误行；KV D 5,099,439 / P 1,601,557 token（与组 R 相同）。
- **21:45:08 起**：`runs12n/main_formal/burst45_p128_Q/`，监控 `/root/.ukv12/monitor_burst45_p128_Q.log`。命令：

```bash
C=MAIN_RUNNER_V2=1,MAIN_SPEC_METHOD=mtp,MAIN_SPEC_K=2,MAIN_D_MOE=humming,MAIN_D_MAX_BATCHED_TOKENS=2048,MAIN_RETENTION=2048,AGX_STORE_POOL=1800GB,AGX_BURST_PHASE_STARTS=1,STORE_DROP_CACHES=1
EA=MAIN_TREE=/dockerdata/vllm_main_ab,$C; EB=MAIN_TREE=/dockerdata/vllm_main_ab12,$C
RUN_NAME=burst45_p128_Q R1_SPEC="A8m A8m_4p4d_b $EA 128:2700;B8m B8m_5p3d_b $EA 128:2700;E8m E8m_4p4d_b $EB 128:2700;H8m H8m_5p3d_b $EB 128:2700" \
  bash setup/launch_main_formal.sh Q
```

### 11.1 结果（11-09 03:23 全部完成；第 15–45 min，`WINDOW_SKIP=900 setup/collect_main.sh main_formal burst45_p128_Q`）

四档交接 0 失败、传输 0 失败、引擎 0 错误、请求 0 错误 / 0 取消；档间内存守卫每次等约 1.5 min，头节点无新 OOM。
B8m 的 store 第 1 次启动时 pool owner 在 20 s 复查内退出（`store_12n.sh` 注释里记过的偶发现象），第 2 次成功，只多花约 5 min。

| 档 | 窗口 tok/s | req/s | TTFT 均值 s | ITL ms | 在途 | D 每台在跑 | D KV | D 抢占 | P 排队 | P 来源 GPU/store/新算 % | 瓶颈 P/D/同/节奏 % | 5 min 窗口（最大偏离） | warmup s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| A8m TP8 4P4D | **2,436** | 2.64 | 15.7 | 20.7 | 91 | 12.4 | 57% | 0 | 24.0 | 33/62/5 | 98/0/0/2 | 2,252–2,625（7.7%） | 1,239 |
| B8m TP8 5P3D | 2,374（−2.5%） | 2.62 | 7.4 | 29.6 | 89 | 23.2 | 77% | 0 | 8.0 | 63/32/5 | 87/0/0/13 | 2,271–2,489（4.8%） | 1,054 |
| E8m PP2×TP4 4P4D | **2,280** | 2.46 | 7.3 | 33.0 | 92 | 18.7 | 29% | 0 | 5.1 | 84/11/5 | 78/0/0/22 | 2,161–2,416（5.9%） | 867 |
| H8m PP2×TP4 5P3D | 2,066（−9.4%） | 2.18 | 5.4 | 43.0 | 99 | 29.2 | 43% | 0 | 2.6 | 87/8/5 | 47/0/0/53 | 1,916–2,174（7.3%） | 751 |

- p128 下四档 D 都没贴 KV 上限（29–77%、capacity 0、抢占 0），在途只有约 90（< 128，lane 在轮间空闲），系统没饱和：
  “节奏”（客户端节拍）占比 2–53%。4P4D 在两种模式下都赢（TP8 +2.6%、PP2×TP4 +10.4%），与 spread p128（−2% / −8%）方向、幅度一致。
- 本节四档在同一批机器上，可以跨模式比：p128 下 TP8 4P4D（2,436）比 PP2×TP4 4P4D（2,280）高 6.8%——不饱和时 TP8 的单请求更快（ITL 20.7 vs 33.0 ms）。
- 与 p256 / p384 连起来（TP8 同在组 Q 的机器上；PP2×TP4 的 p256 / p384 在组 R，跨机器）：

| 布局 | p128 | p256 | p384 |
| --- | ---: | ---: | ---: |
| A8m TP8 4P4D | **2,436** | 2,067 | 1,899 |
| B8m TP8 5P3D | 2,374 | **2,412** | 2,242 |
| E8m PP2×TP4 4P4D | 2,280 | **3,018**（组 R） | 2,587（组 R） |
| H8m PP2×TP4 5P3D | 2,066 | 2,643（组 R） | **2,653**（组 R） |

  TP8 4P4D 在 p128 就到顶，之后 P 排队（24 → 208 → 445）与前缀命中归零把吞吐往下拉；TP8 5P3D 顶点在 p256；PP2×TP4 4P4D 顶点在 p256，
  5P3D 在 p256–p384 持平。最优布局随并发移动：p128 两种模式都是 4P4D，p256 起 TP8 换成 5P3D，PP2×TP4 到 p384 才轮到 5P3D（+2.6%）。

## 12. 追加：同一 64 卡上四布局 burst p192 / p320（11-09 04:02 起，用户要求）

- 机器与配置同 §11（链接 1 + 链接 3、组 Q），补齐 p128–p384 之间的两个点，并让 PP2×TP4 有一组同机器的高并发数据。
  顺序（同档相邻）：A8m → B8m → E8m → H8m 的 p192，再同样顺序的 p320，`<p>:2700`、统计第 15–45 min。不再冒烟（同一批机器 03:23 刚跑完 p128）。
- 预计：p192 每档约 1.6 h、p320 每档约 1.9 h，共约 14 h（11-09 18:00 前后结束）。
- 完成：八档 17:15 全部完成，0 作废；结果（与 p128 / p256 / p384 合并的二十档）见 `agentx_12node_20261103/report_agentx_64card_burst_detail.html`（`build_burst_detail.py`）。
- **04:02:06 起**：`runs12n/main_formal/burst45_p192_p320_Q/`，监控 `/root/.ukv12/monitor_burst45_p192_p320_Q.log`。命令：

```bash
C=MAIN_RUNNER_V2=1,MAIN_SPEC_METHOD=mtp,MAIN_SPEC_K=2,MAIN_D_MOE=humming,MAIN_D_MAX_BATCHED_TOKENS=2048,MAIN_RETENTION=2048,AGX_STORE_POOL=1800GB,AGX_BURST_PHASE_STARTS=1,STORE_DROP_CACHES=1
EA=MAIN_TREE=/dockerdata/vllm_main_ab,$C; EB=MAIN_TREE=/dockerdata/vllm_main_ab12,$C
S=""; for p in 192 320; do S="$S;A8m A8m_4p4d_b $EA $p:2700;B8m B8m_5p3d_b $EA $p:2700;E8m E8m_4p4d_b $EB $p:2700;H8m H8m_5p3d_b $EB $p:2700"; done
RUN_NAME=burst45_p192_p320_Q R1_SPEC="${S#;}" bash setup/launch_main_formal.sh Q
```
