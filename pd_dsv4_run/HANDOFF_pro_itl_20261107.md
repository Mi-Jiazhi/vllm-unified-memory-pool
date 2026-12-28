# 交接：Pro 模式 3 的 ITL 优化（2026-11-07 11:50 起，新 session 执行）

本文件自包含。前序：`pd_dsv4_run/PLAN_host_prep_overlap_atrex_20261106.md`（W0–W3 计划）、
`pd_dsv4_run/REPORT_m3_host_prep_atrex_20261107.md`（本轮完整报告，§5、§6 是 Pro 的逐步时间线与归因）、
`/dockerdata/ppbubble_val/STATUS_w1w2_20261106.md`（过程记录）。

---

## 0. 用户约束（必须遵守）

- **只考虑 DeepSeek V4 Pro**（模式 3：PP2×TP4，unified KV，AgentX p64）。Flash 只是本地快速测试用，不是最终模型，Flash 上的结论不能直接当结论。
- **不做跨机器对的重复**（11-07 01:19 另一会话按用户指示取消过 4 个这类运行）。新配置可以跑，比较只在同一机器对内做；同配置不重复跑。
- 远端运行一次约 1 小时（预热约 38 min + 窗口），用户对"没有用的运行"敏感：每次运行前想清楚它回答什么问题。
- 不要动主仓库 `/dockerdata/vllm-unified-memory-pool` 的工作区（另有 agent 在用）；代码改动在 worktree `/dockerdata/wt-ukv-atrex-ppb`。
- 提交带 `Co-authored-by: Claude`；跑 Python 用 `/dockerdata/vllm-unified-memory-pool/.venv/bin/python`；lint 用 `uvx ruff@0.14.0 check/format`。

## 1. 现状一句话

③ = atrex（P 端拷贝引擎 3+1 CTA + v42 行引擎）+ 写回描述符延迟构建，在 pb 对上 **348.5 tok/s**（同对 ppb13 基线 336.6，+3.5%；同实例模式 2 为 339.6），收益来自 P 端（TTFT 25.3 → 22.5 s），**ITL 没变（55.6 → 56.2 ms）**。
Pro D 的归因找到了 ITL 的最大单项：**PP0 上 MoE（Marlin）被 token 环的常驻 NCCL 接收 kernel 拖慢 28%，PP0 每步多 2.6 ms**，两级因此失衡，PP1 每步空等 3.7 ms。下一步就是验证并修掉它。

---

## 2. 关键数据（Pro，③ 配置）

### 2.1 远端模式 3（AgentX p64，1800 s 窗口）

| 运行 | 机器对 | 树 / 配置 | tok/s | TTFT s | ITL ms | 请求 | err/cancel |
|---|---|---|---|---|---|---|---|
| pb_base | pb | ppb13，CUT 5 | 336.6 | 25.3 | 55.6 | 756 | 0/0 |
| pa_r1 | pa | ppb14（atrex），CUT 4，candidate | 340.8 | 23.0 | 57.3 | 768 | 0/0 |
| pd_r1 | pd | 同上 | 332.0 | 23.0 | 59.3 | 754 | 0/0 |
| pc2_m2 | pc | 模式 2（headrb1_dec1） | 339.6 | 8.0 | 69.3 | 796 | 0/1 |
| **pb_h1a（③）** | pb | ppb15 + D `UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1` | **348.5** | 22.5 | 56.2 | 778 | 0/0 |

机器对之间差异约 2.6%（pa_r1 vs pd_r1），跨对比较吞吐不可靠。日志全部 clean。

### 2.2 Pro D 逐步时间线（pb_trace：③ + D `VLLM_HOST_STEP_TRACE=1`，900 s 窗口，ITL 53.7 ms）

| ms/步 | PP0 | PP1 |
|---|---|---|
| 步周期 | 25.90 | 25.87 |
| GPU forward 跨度 | 23.68 | 20.71 |
| 主机型 / 依赖型 GPU 空闲 | 1.51 / 0.70 | 1.85 / 3.31 |
| 等上一级元数据 | — | 3.48 |
| drain+update+prepare+元数据+进入 forward | 2.98 | 3.04 |
| 跨机 gloo 元数据发送 | 1.02 | — |
| 等引擎下一条 RPC | 0.79 | 0.59 |

ITL ≈ 2 × 步周期 + 约 2 ms。PP0 是瓶颈级。

### 2.3 Pro D 归因（pb_attr2：D 在 nsys 下，4 s 窗口 148 步；py-spy 20 s）

| 每步（nsys 下，含约 2 ms profiler 开销） | PP0 | PP1 |
|---|---|---|
| GPU 计算 | 24.73 | 21.62 |
| Marlin（MoE，mxfp4） | 14.56 ms，均 0.235 ms/次 | 12.07 ms，均 0.202 ms/次 |
| DeepGEMM fp8 GEMM | 3.64 | 4.01 |
| TP all-reduce（multimem） | 1.09 | 0.60 |
| token 环 `ncclDevKernel_Broadcast_RING_LL` 驻留 | 23.5 ms（覆盖 81%） | 1.3 ms |
| 主机型 / 依赖型空闲 | 1.36 / 0.72 | 0.61 / 3.72 |

- **核心发现**：PP0 上与广播 kernel 重叠的 Marlin 调用均 245.3 µs，不重叠 192.0 µs（+28%）；PP1 没有驻留 kernel，202.3 µs。
  机制：Marlin grid = 312 CTA（4 × 78 SM，单波次），每 CTA 128 线程 / 57,088 B smem / 119 regs，4 个正好占满一个 SM；
  广播 kernel 1 个 CTA，但 103,808 B smem + 12,288 regs，它所在 SM 只放得下 2–3 个 Marlin CTA，单波次被打破。
  按 192 µs 计 PP0 每步 MoE 多 2.6 ms；多一层（31 vs 30）只解释约 0.4 ms。
  这个接收在 `sample_tokens(k)` 里就发出，消费在 k+2 步，所以几乎全程驻留。
- PP0 主机型空闲里 0.77 ms/步来自 gloo `send_object` 阻塞（p50 0.34 ms、均 1.53 ms，长尾）。
- PP0 主线程 36% 在 `pthread_cond_clockwait`（forward 内暂存分区流控，等写回规划）：主机被节流，不是 CPU 不够。
  所以现在把准备工作改 C++ 对 ITL 几乎无效；要等两级平衡后才有用。
- 引擎进程只有约 16% 时间在 CPU 上；`schedule()` 均 3.0 ms（p90 4.2，UKV 交接约 0.9、`allocate_slots` 约 1.2）；
  PP0 取 RPC 中位数 61 µs、均值 187 µs（少数步突发），平均 0.2–0.4 ms/步，不是主因。
- MoE 占 PP0 GPU 计算 59%，是最大的计算块（换更快的 MoE kernel 是独立的长期方向）。

### 2.4 Flash 本地（只作参考）

H1a 延迟构建：两台 A/B 分别 −0.74 / −0.41 ms TPOT；H1c 事件复用 −0.21 ms；`TORCH_NCCL_CUDA_EVENT_CACHE=1` 无效；
`UNIFIED_KV_ADMISSION_WORKERS=2` +5.3 ms（否决）。forward 前主机时间对 TPOT 的斜率约 0.7（PP1 敏感度约 PP0 的 1.7 倍）。

---

## 3. 下一步（按优先级）

### N1　Marlin 在 D 上少用 1 个 SM 开 grid（验证并修掉 2.6 ms），1 次 Pro 运行

原理：让 Marlin grid = 4 × 77 = 308 CTA，给驻留的 NCCL CTA 让出一个 SM，恢复单波次。代价是不重叠时 Marlin 慢约 1/78。

做法（最快路径，用已有的 SM 扣减垫片）：

1. 垫片源码 `/dockerdata/ukv3m/agentx_repro/diag_smcut/smcut_shim.c`（pb 两台各一份）。它拦截 `cudaDeviceGetAttribute(MultiProcessorCount)`，
   只对调用方路径含 `_moe_C` 的生效（Marlin MoE 启动器在 `csrc/libtorch_stable/moe/marlin_moe_wna16/ops.cu:687` 用这个值定 grid），
   但 `UNIFIED_KV_ROLE=consumer` 时直接放行（第 34–35 行）。
   注意 `common.sh` 的 `$CUT` 会给 **P 和 D 都**设 `SMCUT_MARLIN_RESERVE=4`，所以不能简单去掉 consumer 判断。
   改成：consumer 时读 `SMCUT_MARLIN_RESERVE_CONSUMER`（默认 0 = 保持现状），P 不变。
   编译：`gcc -shared -fPIC -O2 -o smcut_shim.so smcut_shim.c -ldl`（先备份旧 `.so`；确认远端有 gcc，没有就本地编好拷过去）。
2. 在 pb 上跑一次 ③ + 逐步时间线 + 这个开关：复制 `driver_trace.sh` 为新文件（不要改正在用的脚本），
   `UKV_D_EXTRA_MORE="UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 VLLM_HOST_STEP_TRACE=1 SMCUT_MARLIN_RESERVE_CONSUMER=1"`，`AGX_DUR=900`。
3. 判据：D 日志出现 `[smcut] ... sees 77 of 78 SMs`；`h0_window.py` 的 PP0 GPU 跨度从 23.68 降到约 21.1–21.5、步周期从 25.90 下降；
   ITL 对比 pb_trace 的 53.7 ms（同窗口长度）。预估两级基本平衡，ITL −6~10%。
4. 想直接看 Marlin 单次耗时就得开 nsys，但**垫片与 nsys 注入冲突**（见 §6）。可改用不经垫片的方式（例如在 vLLM 里加一个读环境变量减少 Marlin `sms` 的开关，需要重编 `_moe_C`，代价大），或接受只看 H0。

N1 成功后的根治方案（几天）：token 环改成不占 SM 的传输，PP0 不再有驻留 kernel。思路：PP1 把采样 token 写到对端的主机映射 pinned 内存（或经 CPU 侧通道），
PP0 计算流用 `cuStreamWaitValue32` 等标志再拷贝（GPU 前端执行，不占 SM）。现实现见 `vllm/v1/worker/pp_token_ring.py`（`receive()` 在侧流上发 NCCL broadcast，
`_install_pp_ring_entry` 在消费步 `wait_event`）。

### N2　D 端开异步元数据发送（零代码），可与 N1 叠在同一次运行之后单独测

`VLLM_PP_ASYNC_METADATA=1` 只给 D：放进 `UKV_D_EXTRA_MORE`（D 的环境在 `start_3m.sh` 里排在公共环境之后，会覆盖 `$CFG` 里的 `=0`）。
预估 PP0 −0.5~0.8 ms/步（gloo 会合的阻塞）。远端从没测过"D 不开 EP + 异步元数据"这个组合。

### N3　两级平衡后再评估

- 主机准备工作下沉 C++/设备端（`_prepare_inputs` + 稳态元数据刷新改成少量 kernel，主机只下发增量）：平衡后两级的准备工作（各约 3 ms）都会回到关键路径，预估约 −1 ms/步。1–2 周，风险在与 admission 线程打的 CPU 块表补丁保持一致。
- 引擎 `schedule()` 的突发（UKV 交接、长 prompt 的 `allocate_slots`）。
- 最终组合跑一次 1800 s 窗口，与 ③（348.5 / ITL 56.2）和模式 2（339.6）比较。

---

## 4. 代码与产物

| 项 | 位置 |
|---|---|
| 分支 | `ukv-ppb-atrex`（worktree `/dockerdata/wt-ukv-atrex-ppb`），无未提交改动。顶端：`5e7416d9da` 事件复用（`VLLM_STEP_EVENT_POOL`）、`69b2fd7a1d` 延迟构建（`UNIFIED_KV_WRITEBACK_LAZY_PREPARE`，含单测）、`1eecf2ccee` H0 逐步时间线（`VLLM_HOST_STEP_TRACE`）、`9fdf8bce88` 测试替身修复；其下是 atrex 5 个提交与 `ukv-q2opt-ppbubble`（`759f03d5aa`）。三个开关默认关 |
| 扩展 | `/dockerdata/ppbubble_val/ext_atrex`（`unified_kv_lru`、`unified_kv_peer_fetch`、`unified_kv_detect`） |
| 冻结树（本地 `/dockerdata/ppbubble_val/`） | `tree_frozen14`（= atrex 合入），`tree_frozen15`（+H0 +H1a），`tree_frozen16`（+H1c，= 分支顶端），`tree_probe15`（探针用，不进分支）；`<树>_ext -> ext_atrex` |
| 远端树（`/dockerdata/ukv3m/agentx_repro/trees/`） | 8 台都有 `ppb13/14/15`；`ppb16` 只在 pd 两台（128.93、130.4）。部署：`/dockerdata/ppbubble_val/atrex_remote/deploy_tree.sh <本地树> <名字> <主机...>`（会替换断链的二进制符号链接并核对 `.py` 哈希） |
| 报告 | `pd_dsv4_run/REPORT_m3_host_prep_atrex_20261107.md` |
| Pro 时间线数据 | `/dockerdata/ppbubble_val/pb_trace/`（decode_a/b.log） |
| Pro 归因数据 | `/dockerdata/ppbubble_val/pb_attr2/`（`decode_a/b.nsys-rep|sqlite`、`analysis_a/b.txt`、py-spy `EngineCore.txt`、`Worker_PP0/1_TP0.txt`） |

分析工具（`/dockerdata/ppbubble_val/prof12/`，均用 venv Python）：

- `h0_window.py LOG HH:MM:SS HH:MM:SS`：只统计时间窗内的逐步时间线（host-step 行无时间戳，继承前一条 INFO 时间戳）。窗口时间取 `client.log` 里的 `Phase profiling (profiling) started/complete`，用 A 机 decode 日志（两级都有）。
- `analyze_nsys.py <sqlite> <decode.log>`：空闲分类、主机型空闲归因、每步 kernel 预算、主线程时间分布、NVTX 区间统计（含引擎进程）。
- `kernel_overlap.py <sqlite> <decode.log> ROLE [RESIDENT] [KERNELS]`：kernel 在与驻留 kernel 重叠/不重叠时的耗时与启动几何（N1 验证用）。
- `blocking_in.py`：NVTX 区间内的阻塞调用；`/dockerdata/ppbubble_val/pyspy_lines.py`、`pyspy_breakdown.py`：py-spy 行级与锚点拆分。
- 导出：`nsys export --type sqlite --force-overwrite true -o X.sqlite X.nsys-rep`（本地与远端 nsys 都是 2025.6.1）。

## 5. 远端运行方法

机器：太极任务 8b1d89cc 的 8 台分 4 对（`ssh -p 36022 root@IP`，密钥已引导）：
pa 129.54+128.59、**pb 25.24+129.138（③ 与 Pro 时间线/归因都在这对，N1/N2 继续用它）**、pc 129.189+24.137、pd 128.93+130.4。
Flash A/B 机：本机 128.166、25.181（`/dockerdata/abenv`）。11:49 时全部空闲。

脚本目录：A 机 `/dockerdata/ukv3m/agentx_repro/runs3m/q19_atrex_1106/`（本地副本 `/dockerdata/ppbubble_val/atrex_remote/q19/`），`queue.log` 记录所有开始/结束/取消。

| 脚本 | 用途 | 已部署 |
|---|---|---|
| `common.sh` | 公共配置；`UKV_D_EXTRA_MORE` 追加 D 专用环境变量 | pa、pb、pd 的 A 机（pc 的 A 机是旧版，没有这个变量） |
| `driver_trace.sh TAG` | ③ + D 逐步时间线，`AGX_DUR`（默认 900）秒窗口，无 L1 | pb |
| `driver_attrib.sh TAG` + `attrib_ctl.sh` | ③ + D 在 `nsys launch` 下；正式窗口开始后 +180 s py-spy、+300 s 采 4 s nsys（两台同时） | pb |
| `driver_r2x.sh TAG`（`TREE=`、`UKV_D_EXTRA_MORE=`） | R1 配置 + D 额外环境；先 L1，PASS 才跑 AgentX（1800 s） | pa、pb、pd |
| `queue_agx_dur.sh` | AgentX，窗口时长由 `AGX_DUR` 决定 | pb |
| `scripts3m/start_3m.sh` | 新增 `UKV_D_WRAP`（D 的 serve 命令前缀，空值不变；备份 `.pre_dwrap`） | 只 pb 两台 |

启动示例：`cd $R && (PAIR_FILE=pair_pb.env setsid nohup bash driver_trace.sh TAG > TAG.driver.log 2>&1 < /dev/null &)`。
结束后 `quick.txt`（吞吐/TTFT/ITL/请求数）与 `logs.txt`（`clean=0` 为干净）在 `$R/<TAG>_m3_p64/`。

## 6. 坑

- **SM 扣减垫片（`LD_PRELOAD=.../smcut_shim.so`，经 `$CUT` 给 P、D 都加）与 nsys 注入冲突**：D 在 nsys 下启动失败（Marlin repack 读到共享内存上限 0）。
  归因运行里给 D 加 `LD_PRELOAD=` 清空（垫片当时在 consumer 上本就不生效）。N1 让垫片在 D 上生效后，就不能再用 nsys 看 D。
- 远端杀进程：先停 `driver*.sh`/`run_3m.sh`，再 `kill -TERM` `run_case_3m.py`，最后 `/tmp/killvllm.sh`；核对两台 GPU 归零。不要在 ssh 里 `pkill -f`/`pgrep -f`。
- 本地等待循环里 `pgrep -f "<模式>"` 会匹配循环自己的命令行，永远等下去。
- 另一会话可能取消运行：开始前后都看 `queue.log`。它在 01:19 清进程时连带清掉了本会话挂着的等待循环。
- `nsys start` 两台同时发起要约 30 s 才返回；4 s 窗口的报告约 65 MB/台，导出 sqlite 约 200 MB/台。
- py-spy `--nonblocking` 200 Hz 会丢样本，活跃占比不能当绝对值，只看相对分布；阻塞时间要用 nsys 的 OS runtime 追踪。
- 预热期（约 38 min）并发很低、步周期约 261 ms，统计逐步时间线必须只取正式窗口。
- AgentX 的 A 机要把 `models--sgl-project--DeepSeek-V4-Flash-FP8/trees` 改名为 `trees.bak_aiperf`（4 台 A 机都已改）。
