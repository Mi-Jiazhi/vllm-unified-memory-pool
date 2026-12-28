# 复现：`Non-UKV E8m + 8-NIC`（`hg15_nonukv_4p4d_E8m_8nic_p320`）

## 1. 实验定义

| 维度 | 取值 |
| :--- | :--- |
| 集群 | 8 × H20-3e（`GROUP_S`），头节点 `28.12.27.89` |
| 引擎栈 | 原生 vLLM（`UKV_STACK=main`），树 `/dockerdata/ukv3m/agentx_repro/trees/hg15` + `hg15_ext`，`UNIFIED_KV=0`（无守恒池、无 peer fetch） |
| 并行布局 | `E8m`：4 个主机对，每对 **GPU 0–3 = P、GPU 4–7 = D**，P 与 D 均为 `PP2 × TP4`（stage 0 在 A 机、stage 1 在 B 机） |
| P→D 交接 | `NIXL` Pull（`MAIN_PD_TRANSPORT=nixl`）+ `MooncakeStoreConnector` 全局前缀共享 |
| Store | master `28.12.27.89:50051`；**4 个池主**（每个主机对的 A 机各一个）各 `450 GB`，合计 `1800 GB`；每池挂 **8 张 RoCE 网卡**（`mlx5_bond_1..8`） |
| Runner / 投机 | `MAIN_RUNNER_V2=0`（V1 Runner）、`MTP k=2` probabilistic |
| MoE | P/D 均 `humming` W4A8 Indexed GEMM（`MAIN_HUMMING_GEMM_TYPE=indexed`） |
| 显存与批 | P `0.90` / D `0.90`；P `max_num_batched_tokens=8192`、`max_num_seqs=128`、`--enforce-eager`；D `max_num_batched_tokens=2048`、`max_num_seqs=256` |
| 捕获桶 | D `FULL_AND_PIECEWISE`，`[3,6,12,24,36,48,72,96,120,144,168,192,240,288]`，`MAIN_ESTIMATE_CUDAGRAPHS=0` |
| 前缀保留 | `retention=2048` |
| 压测 | AIPerf `inferencex-agentx-mvp`，`concurrency=320`，`1800s + 600s grace`，`seed=42`，`--burst-phase-starts` |

实例与端口（`status.json` 原文）：

| 实例 | 角色 | hosts | GPUs | port | bootstrap |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `p0` | prefill | `27.89` + `130.156` | `0,1,2,3` | 8100 | 8998 |
| `p1` | prefill | `25.24` + `131.237` | `0,1,2,3` | 8101 | 8999 |
| `p2` | prefill | `131.123` + `24.176` | `0,1,2,3` | 8102 | 9000 |
| `p3` | prefill | `129.138` + `26.16` | `0,1,2,3` | 8103 | 9001 |
| `d0` | decode | `27.89` + `130.156` | `4,5,6,7` | 8200 | — |
| `d1` | decode | `25.24` + `131.237` | `4,5,6,7` | 8201 | — |
| `d2` | decode | `131.123` + `24.176` | `4,5,6,7` | 8202 | — |
| `d3` | decode | `129.138` + `26.16` | `4,5,6,7` | 8203 | — |

---

## 2. 复现步骤

### 2.1 前置条件

8 台机器上需已存在（已核验全部 `ok`）：

```text
/dockerdata/ukv3m/agentx_repro/trees/hg15/vllm/__init__.py
/dockerdata/ukv3m/agentx_repro/trees/hg15_ext
/dockerdata/ukv3m/venv/bin/python
/dockerdata/ukv3m/agentx_repro/scripts12n/{run_group.sh,run_case_12n.py,start_main.sh,store_12n.sh,mc_proxy.py,kv_sampler_12n.py}
/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
```

### 2.2 两处脚本改造（关键，否则实验跑不起来）

**(a) `scripts12n/store_12n.sh`：从“单池单网卡”改为“4 池 × 8 网卡”**

原脚本把整组 `1800 GB` 挂在头节点单张 `mlx5_bond_1` 上。需要改成：

| 新增/改动点 | 作用 |
| :--- | :--- |
| `DEVICE=${AGX_STORE_DEVICES:-mlx5_bond_1}` | 池主 RDMA 网卡列表可由环境变量给出 |
| `PAIR_POOLS=${AGX_STORE_PAIR_POOLS:-0}` | 开启“按主机对分片”的池主模式 |
| `POOL_HOSTS=("${HOSTS[0]}" "${HOSTS[2]}" "${HOSTS[4]}" "${HOSTS[6]}")`（当 `PAIR_POOLS=1`） | 池主落在 4 个主机对的 A 机 |
| `SHARD_POOL="${AGX_STORE_SHARD_POOL:-450 GB}"` | 每池 `450 GB`，4 池合计 `1800 GB` |
| `MC_DIR=${AGX_STORE_MC_DIR:-…}` | 允许指定 store 二进制来源（与 `VLLM_PYTHON` 解耦） |
| `port_open_host()` / `wait_port_host()` | 逐个校验每台池主的 `:50052`，超时放宽到 `1200 s`（注册 450 GB RDMA 段需数分钟） |
| 池主启动改为 `"${SSH[@]}" -n -f root@$ph "…"` | 避免远程会话持有管道导致主控阻塞 |
| `mooncake_master` 放进子 shell `( … &)` | 否则 `wait` 会一直挂在 master 上，脚本永不返回 |
| `stop_store()` 遍历所有 `HOSTS` 远端 `pkill` | 4 池模式下需清理多台池主 |

> 若不做 (a)，实验会以 `mooncake_client did not come up` 或主控挂死在 `store_12n.sh` 收尾。

**(b) `scripts12n/start_main.sh`：增加消融用环境注入点**

```bash
export PYTHONPATH="$TREE${MAIN_TREE_EXT:+:$MAIN_TREE_EXT}"     # 加载 hg15_ext 的 C++ 扩展

[[ -n "${MAIN_ESTIMATE_CUDAGRAPHS:-}" ]] && \
  export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="$MAIN_ESTIMATE_CUDAGRAPHS"

# 消融注入（按角色区分）
for kv in ${MAIN_EXTRA_ENV:-};   do export "$kv"; done
if [[ "$ROLE" == prefill ]]; then
  for kv in ${MAIN_P_EXTRA_ENV:-}; do export "$kv"; done
else
  for kv in ${MAIN_D_EXTRA_ENV:-}; do export "$kv"; done
fi
```

> `MAIN_EXTRA_ENV` 用于关掉 UKV（`UNIFIED_KV=0`），`MAIN_D_EXTRA_ENV` 用于给 D 打开 PP 解码节拍；没有这两个注入点则无法表达本实验。

### 2.3 一条命令复现

脚本：`/dockerdata/ukv3m/agentx_repro/scripts12n/run_ablation_4p4d_e8m_rerun_p320.sh`

```bash
ssh -p 36022 root@28.12.27.89 \
  "setsid nohup bash /dockerdata/ukv3m/agentx_repro/scripts12n/run_ablation_4p4d_e8m_rerun_p320.sh \
     > /dockerdata/ukv3m/agentx_repro/runs12n/ablation_4p4d_e8m_rerun_p320.chain.log 2>&1 < /dev/null"
```

脚本内部实质动作（可直接抄用）：

```bash
AGX=/dockerdata/ukv3m/agentx_repro
RUN_DIR=$AGX/runs12n/ablation_4p4d_layout_store_p320_20261117
LABEL=hg15_nonukv_4p4d_E8m_8nic
HOSTS="28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 \
       28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"

# 1) 清场：杀引擎 / store / 代理，并丢弃页缓存
for h in $HOSTS; do
  ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" "
    /tmp/killvllm.sh >/dev/null 2>&1 || true
    pkill -f \"mooncake_client|mooncake_master|mc_proxy|ukv_pair_proxy\" 2>/dev/null || true
    sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true" &
done
wait; sleep 5
rm -rf "$RUN_DIR/${LABEL}_p320"

# 2) 引擎参数
BASE_ENV="UKV_STACK=main \
MAIN_TREE=$AGX/trees/hg15 \
MAIN_TREE_EXT=$AGX/trees/hg15_ext \
MAIN_PYTHON=/dockerdata/ukv3m/venv/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/ukv3m/venv/bin/python \
MAIN_PD_TRANSPORT=nixl \
MAIN_EP=0 \
MAIN_P_GPU_MEM_UTIL=0.90 \
MAIN_D_GPU_MEM_UTIL=0.90 \
MAIN_RUNNER_V2=0 \
MAIN_SPEC_METHOD=mtp \
MAIN_SPEC_K=2 \
MAIN_P_MOE=humming \
MAIN_D_MOE=humming \
MAIN_P_W4A8=1 \
MAIN_D_W4A8=1 \
MAIN_HUMMING_GEMM_TYPE=indexed \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_D_CG_MODE=FULL_AND_PIECEWISE \
MAIN_D_CG_SIZES=[3,6,12,24,36,48,72,96,120,144,168,192,240,288] \
MAIN_ESTIMATE_CUDAGRAPHS=0 \
MAIN_RETENTION=2048 \
AGX_STORE_POOL=1800GB \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1"

# 3) 本实验的两个关键开关
export MAIN_EXTRA_ENV="UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0"
export MAIN_D_EXTRA_ENV="VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1"

# 4) 8 网卡 + 4 池分片
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
export AGX_STORE_PAIR_POOLS=1
export AGX_STORE_SHARD_POOL="450 GB"

# 5) 起 4P4D（E8m 布局）+ 320 并发 1800 s
cd "$AGX"
UKV_OVERRIDE_ENV="$BASE_ENV" RUN_LAYOUT=E8m RUN_LABEL="$LABEL" \
  bash scripts12n/run_group.sh S "$RUN_DIR" 320:1800
```

`run_group.sh` 会：起 store → 逐实例起 16 个 part（8 实例 × 2 个 PP host）→ 起 `mc_proxy.py` → 逐对 P/D 做 NIXL 握手 warmup → 起 1 Hz `kv_sampler_12n.py` → 起 AIPerf → 拆机并等 GPU 归零。

### 2.4 校验点

```bash
CASE=/dockerdata/ukv3m/agentx_repro/runs12n/ablation_4p4d_layout_store_p320_20261117/hg15_nonukv_4p4d_E8m_8nic_p320

# 4 池 × 8 网卡均已就位
grep -m1 "pool owners" $CASE/../orchestrator.log
grep -m2 "Using specified RDMA devices" $CASE/parts/p0_r0.log
cat /tmp/mooncake_12n.json          # device_name 应为 mlx5_bond_1..8

# 无 UKV
grep -c "UKV D host swap" $CASE/parts/d*_r0.log   # 应全为 0
```

---

## 3. 实验数据

### 3.1 运行时间线（`status.json`）

| 事件 | 本地时间 | 相对 `case_start` |
| :--- | :--- | ---: |
| case start（清场后起 store + 引擎） | `11-18 00:18:35` | `0 s` |
| 8 实例全部 healthy | `00:27:12` | `517 s` |
| AIPerf 启动（先跑 warmup） | `00:27:39` | `544 s` |
| warmup 完成、profiling 开始（`t0`） | `00:47:58` | — |
| `d1` 崩溃 | `01:10:00` | `t0 + 1321 s` |
| AIPerf 结束 | `01:28:39` | `4204 s` |
| 拆机完成 | `01:31:03` | `4348 s` |

- `warmup_seconds = 1215.0`，profiling 阶段 `sent = 8308`、`completed = 8308`、`cancelled = 95`、`errors = 677`。
- AIPerf `client_returncode = 0`、`status = completed`（崩溃发生在其后段，未中断压测）。

### 3.2 AIPerf 全窗口汇总（`profile_export_aiperf.json`）

| 指标 | 值 |
| :--- | ---: |
| 请求数 `request_count` | `7,628` |
| **`error_request_count`** | **`680`**（全部由 `d1` 崩溃后连接中断产生） |
| 输出吞吐 `output_token_throughput` | **`2,704.1 tok/s`** |
| 请求吞吐 `request_throughput` | `3.165 req/s` |
| 输入长度 `input_sequence_length` | mean `82,080.5` / p50 `71,148` / p99 `246,325` |
| 输出长度 `output_sequence_length` | mean `861.6` / p50 `391` / p90 `1,820.7` / p99 `7,106.8` |
| TTFT (ms) | mean `42,622` / p50 `32,749` / p90 `77,930` / p99 `202,135` |
| TTFOT (ms) | mean `50.3` / p50 `52.0` / p90 `85.0` / p99 `117.2` |
| ITL (ms) | mean `35.01` / p50 `36.42` / p90 `43.65` / p99 `57.91` |
| E2E 时延 (ms) | mean `71,729` / p50 `53,027` / p90 `143,396` / p99 `290,105` |

### 3.3 每 5 分钟输出吞吐轨迹（`profile_export.jsonl` 重算）

| 窗口（相对 `t0`） | 输出吞吐 (`tok/s`) | 完成请求 | QPS | 备注 |
| :--- | ---: | ---: | ---: | :--- |
| `[0, 300)` | `2,136.0` | `634` | `2.11` | warmup 尾巴 + 队列填充 |
| `[300, 600)` | `3,921.1` | `1,294` | `4.31` | 4D 全部在位 |
| **`[600, 900)`** | **`4,345.2`** | `1,595` | `5.32` | **4D 满载稳态** |
| **`[900, 1200)`** | **`4,345.0`** | `1,662` | `5.54` | **4D 满载稳态（峰值平台）** |
| `[1200, 1500)` | `3,498.1` | `1,619` | `5.40` | `d1` 已崩，仅剩 3D |
| `[1500, 1800)` | `2,592.1` | `1,273` | `4.24` | 3D + 客户端退避 |

三统计窗口：

| 窗口 | 输出吞吐 (`tok/s`) | 完成请求 | QPS |
| :--- | ---: | ---: | ---: |
| `[900, 1800)` 后半稳态 | `3,478.4` | `4,554` | `5.06` |
| `[300, 1800)` 稳态 | `3,740.3` | `7,443` | `4.96` |
| `[600, 1200)` 4D 满血（额外口径） | **`4,345.1`** | `3,257` | **`5.43`** |

### 3.4 服务端遥测（1 Hz `/metrics` 采样重算）

| 窗口 | `P_run`（总） | `P_wait`（capacity 队列） | `D_run`（总 / 单 D） | `D_kv`（单 D 均值） |
| :--- | ---: | ---: | :---: | ---: |
| `[600, 1200)`（4D 满血） | `10.3` | `96.9` 条 | **`168.0`（`42.0`/D）** | `61.5%` |
| `[900, 1200)` | `10.6` | `94.2` 条 | `174.3`（`43.6`/D） | `63.7%` |
| `[1200, 1500)`（`d1` 崩后 3D） | `10.7` | `41.2` 条 | `199.6`（`49.9`/D） | `80.5%` |

### 3.5 容量与缓存命中

| 项 | P（`PP2×TP4`） | D（`PP2×TP4`） |
| :--- | ---: | ---: |
| 单卡可用 KV 显存 | `20.1 GiB` | `22.06 GiB` |
| 单实例逻辑 KV 容量 | **`1,606,957 tokens`** | **`4,153,613 tokens`** |

`[900, 1800)` 窗口 P 侧前缀构成：

| 命中来源 | 比例 |
| :--- | ---: |
| 本地 HBM（`local_hits`） | `9.0%` |
| **Store（`store_hits`）** | **`81.5%`** |
| 实算（`computed`） | `9.6%` |

| Store 操作（P 侧） | 次数 | 平均延迟 | 累计字节 |
| :--- | ---: | ---: | ---: |
| `load_get:ok` | `33,872` | **`30.3 ms`** | `6,993 GB` |
| `save_put:ok` | `53,078` | `1.53 ms` | `450 GB` |
| `save_exists:ok` | `56,044` | `1.17 ms` | — |

### 3.6 单请求阶段分解（`[900, 1800)` 均值）

| 实例 | 门口排队 `request_queue_time` | 预填充 `request_prefill_time` | 完成数 |
| :--- | ---: | ---: | ---: |
| `p0` | `26.66 s` | `2.93 s` | `1,334` |
| `p1` | `21.83 s` | `2.97 s` | `602`（下游为 `d1`，随其崩溃停摆） |
| `p2` | `26.08 s` | `2.97 s` | `1,347` |
| `p3` | `30.92 s` | `2.96 s` | `1,192` |

> 代理把会话按对粘住（`p0↔d0`、`p1↔d1`、`p2↔d2`、`p3↔d3`），故 `d1` 崩溃后 `p1` 的完成数明显低于其余三台 P。

| 实例 | 解码 `request_decode_time` | 完成数 |
| :--- | ---: | ---: |
| `d0` | `31.22 s` | `1,076` |
| `d1` | `27.57 s` | `558`（崩溃前） |
| `d2` | `32.51 s` | `1,043` |
| `d3` | `26.13 s` | `1,175` |

### 3.7 故障事件（唯一一处，全窗口仅此一次）

| 项 | 内容 |
| :--- | :--- |
| 时间 | `11-18 01:10:00`（`t0 + 1321 s`） |
| 实例 | `d1`（`25.24` + `131.237` 的 GPU 4–7） |
| 触发前状态 | `GPU KV cache usage: 99.9%`、`Running: 9 / Waiting: 57 / Deferred: 55` |
| 触发前抢占 | `176` 次（`d_preempt` 计数），无 Host Swap（本实验未启用 UKV） |
| 崩溃异常 | `RuntimeError: Worker failed with error 'Offset increment outside graph capture encountered unexpectedly.'`（采样器 `q.exponential_()`）；同一时刻 `layout_graph.py` 报 `it->second->use_count > 0 INTERNAL ASSERT FAILED`（`CUDACachingAllocator.cpp:2799`） |
| 影响 | AIPerf 记录 `error_request_count = 680`、`profiling_cancelled = 95`、`profiling_errors = 677`；`d1` 退出后压测继续，后 10 分钟由 3 台 D 承接 |
| 其余实例 | `d0` / `d2` / `d3` 全程无致命错误；`p0..p3` 全程无致命错误；代理侧 `requests.jsonl` 共 `8,698` 条、`0` 条非 200 |

---

## 4. 归档资产

```text
28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs12n/ablation_4p4d_layout_store_p320_20261117/
├── hg15_nonukv_4p4d_E8m_8nic_p320/          # 本实验全部产物
│   ├── status.json                          # 拓扑、环境变量、时间线
│   ├── client.log                           # AIPerf 控制台日志
│   ├── metrics.jsonl                        # 1 Hz 全实例 /metrics + GPU 采样
│   ├── requests.jsonl / handoff.jsonl        # 代理请求与交接记录
│   ├── proxy.log
│   ├── perf_out/aiperf/                     # AIPerf 导出（含 profile_export.jsonl）
│   ├── store/{master.log, client_28.12.27.89.log}
│   │                                        # 头节点池日志；其余 3 个池主
│   │                                        # 的 client_<ip>.log 落在各自 A 机的同一路径
│   └── parts/{p0..p3,d0..d3}_r{0,1}.log      # 16 个 part 原始日志
├── matrix_E8m.json                          # 三窗口指标（analyze_gate2_matrix.py）
├── matrix_A8m.json                          # 对照臂 A8m（同脚本产出）
└── orchestrator.log
```
