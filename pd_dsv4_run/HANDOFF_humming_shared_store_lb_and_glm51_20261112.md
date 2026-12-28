# Humming W4A8 基线对齐 + 共享 Store / 动态均衡路由：复现手册与 GLM-5.1 切换计划（2026-11-12）

本文件自包含，供新会话直接执行。分三部分：

* **§1–§5**：2026-11-12 这一轮的**实测结果**与**逐条复现命令**（DeepSeek-V4-Pro，P/D 均 TP 切分 + Humming W4A8）。
* **§6**：切换到 **GLM-5.1-FP8** 的执行计划（已核实的前提 + 必须改的点 + 判据）。
* **§7–§8**：已证伪的结论、仍然未知的项。

> 凡是没有标「实测」的数字都不要引用。本轮所有结论都附了来源文件与命令。

---

## 0. 一页结论

**背景**：此前 Marlin + EP 基线下，UKV 4P4D p256 比原生低 10.3%~16.1%。本轮把两边都换成
**TP 切分 MoE + Humming W4A8（indexed GEMM）**，并补上 UKV 侧的「共享 Store + 动态均衡路由」。

| 口径 `[300,1800) s` | 原生 Base | UKV 每对独立 Store + 会话粘性 | **UKV 共享 Store + 动态均衡** |
| --- | ---: | ---: | ---: |
| 客户端输出 tok/s | **2,026.4** | 1,940.3（−4.2%） | **1,977.2（−2.4%）** |
| req/s | 2.133 | 2.024 | 2.068 |
| 两台 D 合计产出 tok/s | 1,979.8 | 1,903.9 | 1,938.7 |
| **D 间不均衡度** | **0.4%** | **22.3%** | **0.6%** |
| ITL | 47.6 ms | 41.6 ms | 42.5 ms |
| TTFT | 7.8 s | 20.3 s | 16.7 s |
| 总复用（GPU+Store） | 94.28% | 93.88% | 94.19% |
| 客户端错误 | 0 | 1 | **0** |
| C4A fail closed | — | 16（s3） | **0** |

1. **换 Humming W4A8 后差距从 ~15% 收敛到 ~4%**；纯 Prefill 的算力差距干净地收敛到 **4.9%~5.3%**，正好等于 4/78 的预留 SM 比例（§3.1）。
2. **共享 Store + 动态均衡再拿回 1.8 个百分点**（−4.2% → −2.4%），机制已确证：D 间不均衡 22.3% → 0.6%（§3.3）。
3. **Baseline 不需要也不应该开这两项**：它本来就是共享 Store + P/D 解耦路由，实测 D 不均衡只有 0.4%（§2.3）。
4. 剩余 ~2.4% 已不在路由，而在 **P 侧取数**：UKV 的 P 本地 GPU 命中 ≈0%，每台 P 要从 Store 拉 2.8–3.0 TB（原生 1.2 TB，2.4 倍），Little 分解显示 UKV 有 34.6 个请求常驻 P（原生 16.7），少给 D 约 14 个并发（§3.4）。

---

## 1. 原理：为什么这两项改动只加给 UKV

### 1.1 排队网络的瓶颈迁移

闭环固定并发下，端到端吞吐服从
`输出 tok/s = P 总算力 ÷ 每请求实算 token × 每请求输出 token`。
当 P 的算子后端换成 Humming W4A8 后，单台 P 算力接近翻倍，系统**从预填充受限迁移到解码受限**：
原生 P 实测只排队 3.3 个请求、12.4% 的时间完全空转（GPU util ~80%），而两台 D 各跑 46.9 个并发（util 99.3%）。
在这个区间里，P 侧的固定损耗（如 SM 预留）会被预填充余量吸收，**真正决定吞吐的是 D 侧的有效并发**。

### 1.2 单副本守恒池为什么必须「会话粘性 + 每对独立 Store」，以及它的代价

UKV 的 peer fetch 走 **CUDA IPC**，D 只能读同一主机对内 P 的页，所以
`--pair-decode`（第 i 个 D 只接第 i 个 P 预填充的请求）是**硬约束，改不掉**。
在这个约束下，如果每对各有一个独立 Store，跨对就没有任何复用，于是路由被迫用「会话树粘性」
把父会话与其全部子智能体钉死在一对上。而 AgentX 负载是**重尾分叉**（单个根会话可派生数十个子智能体），
静态钉死 ⇒ 各对到达流量随机倾斜 ⇒ 因为 `--pair-decode`，P 侧的倾斜**直接变成 D 侧的倾斜**。

本轮的两项改动正是解开这个耦合：

* **共享 Store**：一个 `mooncake_master` + 每对各自的 pool owner，键不含「哪一对」
  （`PoolKey` 只含 `cache_prefix / model / tp / pcp / dcp / pp / group / chunk_hash`，
  见 `mooncake/store/data.py:149-205`），所以跨对复用天然成立 ⇒ 会话不再必须钉死。
* **动态均衡路由**：按 `2×prefill_inflight + decode_inflight` 选对，**用均衡 P 的分配来间接均衡 D**。

### 1.3 为什么 Baseline 不需要（回答「公平性」问题）

原生栈**本来就没有这两个缺陷**，给它加反而会引入它原本不存在的开销：

| | 原生 Base | UKV（改前） | UKV（改后） |
| --- | --- | --- | --- |
| Store 拓扑 | **本来就共享**：`store_12n.sh` 在 `GROUP_HOSTS[0]` 起 1 个 master + 1 个 pool owner，四个实例共用 | 每对一个独立 master | **共享 master + 每对 pool owner** |
| P 路由 | `--prefill-routing session`（新会话按在途 prefill 最少分配） | `--sticky-prefill`（按最近 900s 会话数） | `--least-loaded`（按实时在途） |
| D 路由 | **`--decode-routing least_loaded`，与 P 完全解耦** | 被 `--pair-decode` 绑死 | 仍被 `--pair-decode` 绑死（硬约束） |
| 实测 (P,D) 矩阵 | `{(0,0):810, (0,1):877, (1,0):659, (1,1):846}` 全互联 | `{(0,0):1586, (1,1):1427}` | `{(0,0):1460, (1,1):1602}` |
| 实测 D 不均衡 | **0.4%** | 22.3% | **0.6%** |

**结论：改完之后两边的存储拓扑与路由自由度才是对齐的，对比只会更公平。**
原生那条 `--decode-routing least_loaded` 在 `run_case_12n.py:406` 里本来就传了，不需要任何改动。

---

## 2. 环境记录

### 2.1 机器（全部 8×H20-3e，78 SM/卡，141 GB）

| 组 | 主机 | 角色 |
| --- | --- | --- |
| **UKV 两对** | `28.12.27.241`(s2-A) + `28.12.27.103`(s2-B)；`28.12.130.9`(s3-A) + `28.12.24.230`(s3-B) | 每对 P=GPU0-3、D=GPU4-7，PP2×TP4，stage k 在 host k |
| **Baseline 两对** | `28.12.25.175` + `28.12.25.81`（Pair0）；`28.12.25.88` + `28.12.128.37`（Pair1） | 同上布局（layout `E`），头节点 `25.175` |

两组**同时并行跑**（机器环境相同，不测机器间差异）。头节点分别是 `27.241`（UKV）与 `25.175`（Baseline）。

### 2.2 代码树（无 git 元数据，用内容指纹标定）

```bash
cd <tree> && find vllm -name '*.py' -type f | sort | xargs md5sum | md5sum | cut -c1-12
```

| 树 | 位置 | 指纹 | 用途 |
| --- | --- | --- | --- |
| `kc1`（UKV） | `<A机>:/dockerdata/ukv3m/agentx_repro/trees/kc1` | `790e7592a2c4` | 本轮全部 UKV 运行 |
| `vllm_main_ab12`（原生，带 MTP） | `<主机>:/dockerdata/vllm_main_ab12` | `437db97511d6` | 本轮全部 Baseline 运行 |

### 2.3 脚本指纹（8 台必须一致）

| 文件 | md5 前 8 位 | 部署位置 |
| --- | --- | --- |
| `ukv_pair_proxy_rs.py` | `769c55aa` | 4 台 UKV `scripts3m/` |
| `run_pairs.py` | `053722d2` | 4 台 UKV `scripts3m/` |
| `store_master_3m.sh` | `52eef4ea` | 4 台 UKV `scripts3m/` |
| `common_mtp_burst_fairhalokchum.env` | `740cc4ee` | 4 台 UKV `scripts3m/` |
| `start_main.sh` | `b947eb37` | 4 台 Baseline `scripts12n/` |
| `probe_prefill_humming.py` | `e8b4a3ab` | 两边 `agentx_repro/probes/` |
| `probe_pd_sessions.py` | `d0b1620b` | 两边 `agentx_repro/probes/` |

工作区权威副本：
`/dockerdata/ppbubble_val/ctb/scripts3m_S/`（UKV）、
`/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/agentx_12node_20261103/scripts12n/`（Baseline）、
`/dockerdata/ppbubble_val/ctb/probe_*.py`（探针）。

### 2.4 数据位置（已全部镜像到本机）

| 运行 | 本机路径 |
| --- | --- |
| Baseline 2P2D p128（含两个探针结果） | `/dockerdata/ppbubble_val/ctb/native_ref/E2p2d_hum_b_p128/` |
| UKV 2P2D p128（每对独立 Store + 粘性） | `/dockerdata/ppbubble_val/ctb/remote/runs/ukvkchum_2p2d_p128/` |
| **UKV 2P2D p128（共享 Store + 动态均衡）** | `/dockerdata/ppbubble_val/ctb/remote/runs/ukvkchum_shdlb_2p2d_p128/` |
| 旧 Marlin 4P4D p256 对照 | `native_ref/E8m_4p4d_b_p256/`、`remote/runs/ukvkc{1,2}_p256/` |

每个目录里最权威的配置证据是**捕获的启动环境**：Baseline 为 `parts/env_p*_r*.sh`，
UKV 为 `pair_*/p128/ukv_store_p128/env_b.sh`。不要信脚本默认值。

---

## 3. 实测数字

### 3.1 纯 Prefill 微探针（`probe_prefill_humming.py`，直连 P，`max_tokens=1`）

两边**完全对齐**：同为 PP2×TP4、无 EP、`--moe-backend humming` + indexed GEMM + W4A8、MTP k=2、8192 chunk、enforce_eager。

| 测试项 | Baseline | UKV | UKV 相对 |
| --- | ---: | ---: | ---: |
| 16K 冷（3 次中位） | **2.556 s**（±0.17%） | **2.735 s**（±0.06%） | **+7.00%** |
| 64K 冷 | **8.466 s**（±0.67%） | **8.920 s**（±0.07%） | **+5.36%** |
| 128K 冷 | **17.678 s**（±0.27%） | **18.545 s**（±0.01%） | **+4.90%** |
| 64K 前缀 + 6K 新 | 1.724 s | 1.874 s | +8.70% |
| 并发 4×（8×32K 全新）吞吐 | **8,868 tok/s** | **8,402 tok/s** | **−5.25%** |

> 对照：换 Humming 前（Marlin）同样形状是 16K 5.04/5.40 s、128K 31.7/33.9 s。
> **换后两边都快了 1.82–1.98 倍**，且 UKV 的纯算力差距收敛到 4.9%~5.3%，等于 4/78 的预留 SM 比例。

### 3.2 最小复现场景（1 分钟内复现 UKV 的缓存排他瓶颈）

同一脚本还包含两个用几条请求就能复现差距的场景：

| 场景 | Baseline | UKV | 倍数 |
| --- | ---: | ---: | ---: |
| 单会话第 1 轮续轮（32K 旧前缀 + 8K 新） | **1.99 s** | **6.66 s** | **3.35×** |
| 并发 4×、8 条「64K 共享前缀 + 8K 独立后缀」总墙钟 | **11.79 s** | **44.17 s** | **3.75×** |
| 16 会话 × 3 轮（经 proxy，`concurrency=8`）续轮 TTFT 中位 | **2.74 s** | **4.85 s** | +77% |

机制：守恒池下 `require_free_cache_hits=True`（`block_pool.py`），引用计数非零的块禁止本地复用；
并发同前缀请求在首个请求完成 handoff 导出（3.2–5.4 s）之前，Store 里也还没有完整前缀。

### 3.3 2P2D P128 AgentX 端到端（30 分钟窗口 + burst 起跑 + 600 s grace）

见 §0 的表。补充的分项实测：

| 分项（`[300,1800) s`） | Base | UKV 粘性 | UKV 共享+均衡 |
| --- | --- | --- | --- |
| 每对 P 新算 tok/s | 5333 / 5236 | 5174 / 5544 | 5433 / 5003 |
| 每台 D 产出 tok/s | **991.7 / 988.1** | **1047.5 / 856.4** | **972.2 / 966.6** |
| 每台 D 在跑 | 46.8 / 47.0 | 45.7 / 31.5 | 38.8 / 41.5 |
| P 排队（run+wait） | 2.1+3.4 / 2.2+3.1 | 3.5+11.4 / 3.7+10.3 | 3.6+8.8 / 3.7+6.8 |
| 根会话分布 | 108 / 99 | 74 / 93 | **104 / 104** |
| P GPU 命中 / Store 命中 | 59.5% / 34.8% | ~0% / 90% | ~0% / 88–92% |
| 每台 P 的 Store 读取量 | 1.27 / 1.17 TB | 3.01 / 2.70 TB | 2.83 / 3.00 TB |
| P GPU util | 76–84% | 100% | 100% |
| D GPU util | 98.8–99.4% | 93.9–97.8% | 93.1–97.8% |
| 5 分钟分段（第 2–6 段）变异系数 | 6.0% | 4.0% | **3.7%** |

路由生效性核验：`requests.jsonl` 的 `route` 字段 —— 粘性那轮是
`{'sticky':2632,'new':127,'parent':254}`，均衡那轮是 **`{'least_loaded':3062}`（100%）**。

健康度（共享+均衡那轮）：客户端错误 **0**、C4A fail closed **0**、D 抢占 **0**、
proxy resubmit **0**、`owner binding timed out` **0**、Store 淘汰 **0/0**、smoke 三项全过、
两对 `pair_end_states` 均为 `done`、结束后 GPU 全部释放。
（`prefill.log` 里各有 8 处 Traceback，是关停时 worker 的既有噪声，粘性那轮同样有 8 处。）

### 3.4 剩余 2.4% 的归属（已定位，未修）

系统已迁移到 **D 侧受限**，`D 吞吐 = 在跑数 ÷ ITL`：

* UKV 每 token 更快：ITL **42.5 vs 47.6 ms**（快 10.7%）；
* 但在跑数更少：**80.4 vs 93.8**（少 14.3%）；
* 净值 −2.1%，与客户端实测的 −2.4% 吻合。

在跑数少的原因是请求被压在 P：**Little 分解 `Little_P = req/s × TTFT`**，
UKV **34.6** vs 原生 **16.7** —— 多出约 18 条请求（128 lane 的 14%）驻留在 P 没进 D。
P 积压的两个已量化来源：① P 本地 GPU 命中 ≈0%，Store 读取量是原生的 2.4 倍（2.8–3.0 TB，1.9–2.0 GB/s，单次 5.0 ms）；② 4 个预留 SM（§3.1 实测 4.9%~5.3%）。

---

## 4. 本轮的代码 / 脚本改动（4 个文件，均已同步到对应主机）

### 4.1 `scripts12n/start_main.sh`（Baseline）：给 P 补齐 Humming 配置

**为什么**：原脚本只在 `ROLE == decode` 分支设 `VLLM_HUMMING_MOE_GEMM_TYPE` 与
`VLLM_HUMMING_INPUT_QUANT_CONFIG`。若只传 `MAIN_P_MOE=humming`，P 会落到
`HummingGroupedExperts`（W4A16 grouped GEMM）—— 已知 grouped 多吃 39% KV 且比 indexed 慢，
对比就不成立。

```bash
  P_MOE=()
  if [[ -n "${MAIN_P_MOE:-}" ]]; then
    P_MOE=(--moe-backend "$MAIN_P_MOE")
    if [[ "$MAIN_P_MOE" == humming ]]; then
      export VLLM_HUMMING_MOE_GEMM_TYPE=${MAIN_P_HUMMING_GEMM_TYPE:-${MAIN_HUMMING_GEMM_TYPE:-1}}
      [[ "${MAIN_P_W4A8:-1}" == 1 ]] && export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
    fi
  fi
```

核验：P 日志必须同时出现 `Using indexed gemm for humming moe` 与 `Using 'HUMMING' Mxfp4 MoE backend.`。

### 4.2 `scripts3m/common_mtp_burst_fairhalokchum.env`（UKV，新增）

```bash
# common_mtp_burst_fairhalokc.env + TP-sharded Humming W4A8 MoE on P (with 4 SMs reserved).
source "$SCRIPTS/common_mtp_burst_fairhalokc.env"
export UKV_P_NO_EP=1
export UKV_P_EXTRA_ARGS="$UKV_P_EXTRA_ARGS --moe-backend humming"
export UKV_EXTRA_ENV="$UKV_EXTRA_ENV VLLM_HUMMING_INPUT_QUANT_CONFIG=$H/w4a8_input.json VLLM_HUMMING_MOE_RESERVED_SMS=4"
```

核验：P 日志出现 `Humming MoE grids use 74 of 78 SMs (VLLM_HUMMING_MOE_RESERVED_SMS=4)`。

### 4.3 `scripts3m/ukv_pair_proxy_rs.py`（UKV）：新增动态最少负载路由

* 新参数 `--least-loaded` 与 `--prefill-weight`（默认 2.0）。
* 新状态 `app.state.prefill_inflight[]` / `decode_inflight[]`，在 `_handle` 的 prefill 前后、
  decode 流的 `finally`、以及抢占续传路径里成对增减（续传时先把该请求从 decode 记到 prefill，返回后换回）。
* 选对函数：

```python
def _least_loaded_pair(app):
    n = len(app.state.prefill)
    start = app.state.rr_counter % n
    app.state.rr_counter += 1
    w_p = global_args.prefill_weight
    return min(range(n), key=lambda i: (
        w_p * app.state.prefill_inflight[i]
        + (app.state.decode_inflight[i] if global_args.pair_decode else 0),
        app.state.prefill_inflight[i],
        (i - start) % n,          # 同分时轮转，避免恒偏向 0 号
    ))
```

* `/healthcheck` 现在同时回 `prefill_inflight` / `decode_inflight`，可在线观察均衡情况。

**单测**（已过，用 `httpx.MockTransport` 不占 GPU）：堵住 D0 后新请求改投 Pair 1；
全部请求结束后 `prefill_inflight == decode_inflight == [0,0]` 且 `in_flight == 0`（计数无泄漏）。
复跑方式见 §5.4。

### 4.4 `scripts3m/run_pairs.py` 与 `store_master_3m.sh`（UKV）

* `run_pairs.py`：`--prefill-routing` 增加 `least_loaded` 选项（与 `round_robin` 一样强制要求
  `--shared-store-host`，否则每对独立 Store 会让跨对全部 miss）；按选项分发
  `--sticky-prefill` / `--least-loaded`。
* `store_master_3m.sh`：开头增加 `unset http_proxy https_proxy ...`。
  不加这一行时，pool owner 向共享 master 的连通性探测会被环境里的 HTTP 代理劫持而误判不可达。

---

## 5. 复现命令

### 5.0 开跑前检查

```bash
S="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
   -o LogLevel=ERROR -o ConnectTimeout=5 -p 36022"
for h in 28.12.27.241 28.12.27.103 28.12.130.9 28.12.24.230 \
         28.12.25.175 28.12.25.81 28.12.25.88 28.12.128.37; do
  echo "$h: $($S root@$h 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr "\n" " "')"
done
```

八台的显存都应接近 0（主机 agent 会留 ~68 MiB，>2 GiB 即有残留进程）。

### 5.1 同步脚本（每次改完必做，8 台哈希必须一致）

```bash
S="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
   -o LogLevel=ERROR -o ConnectTimeout=5 -p 36022"
# UKV 四台
for h in 28.12.27.241 28.12.27.103 28.12.130.9 28.12.24.230; do
  tar -C /dockerdata/ppbubble_val/ctb/scripts3m_S -cf - \
      store_master_3m.sh ukv_pair_proxy_rs.py run_pairs.py common_mtp_burst_fairhalokchum.env \
    | $S root@$h "tar -C /dockerdata/ukv3m/agentx_repro/scripts3m -xf -"
done
# Baseline 四台
for h in 28.12.25.175 28.12.25.81 28.12.25.88 28.12.128.37; do
  tar -C /dockerdata/vllm-unified-memory-pool/pd_dsv4_run/agentx_12node_20261103/scripts12n \
      -cf - start_main.sh \
    | $S root@$h "tar -C /dockerdata/ukv3m/agentx_repro/scripts12n -xf -"
done
# 探针（只需两个头节点）
for h in 28.12.27.241 28.12.25.175; do
  tar -C /dockerdata/ppbubble_val/ctb -cf - probe_prefill_humming.py probe_pd_sessions.py \
    | $S root@$h "mkdir -p /dockerdata/ukv3m/agentx_repro/probes && tar -C /dockerdata/ukv3m/agentx_repro/probes -xf -"
done
```

### 5.2 Baseline（在 `28.12.25.175` 执行；含两个探针作为 hook）

```bash
RUN=/dockerdata/ukv3m/agentx_repro/runs12n/humming_ab_20261112
mkdir -p $RUN && cd /dockerdata/ukv3m/agentx_repro/scripts12n && source common12n.env
export GROUP_HOSTS="28.12.25.175 28.12.25.81 28.12.25.88 28.12.128.37"
export UKV_STACK=main MAIN_TREE=/dockerdata/vllm_main_ab12 MAIN_RUNNER_V2=1
export MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2
export MAIN_EP=0 MAIN_P_MOE=humming MAIN_D_MOE=humming     # ← 两边都 TP 切分 + Humming
export MAIN_D_MAX_BATCHED_TOKENS=2048 MAIN_RETENTION=2048
export AGX_STORE_POOL="900 GB" AGX_BURST_PHASE_STARTS=1 AGX_GRACE=600 STORE_DROP_CACHES=1
setsid nohup "$CLIENT_PY" "$PWD/run_case_12n.py" \
  --run-root "$RUN" --group M --layout E --label E2p2d_hum_b --cases 128:1800 \
  --scripts-dir "$PWD" --model-path "$MODEL_PATH" --dataset-dir "$DATASET_DIR" \
  --hf-home "$HF_HOME" --vllm-python "$MAIN_VLLM_PYTHON" --client-python "$CLIENT_PY" \
  --hook "\"$MAIN_VLLM_PYTHON\" /dockerdata/ukv3m/agentx_repro/scripts12n/smoke_3m.py" \
  --hook "\"$MAIN_VLLM_PYTHON\" /dockerdata/ukv3m/agentx_repro/probes/probe_prefill_humming.py" \
  --hook "\"$MAIN_VLLM_PYTHON\" /dockerdata/ukv3m/agentx_repro/probes/probe_pd_sessions.py" \
  > "$RUN/orchestrator.log" 2>&1 < /dev/null &
```

注：`--group M --layout E` 只是借用 M 组的四机槽位跑 layout E（2P2D，PP2×TP4）；
`GROUP_HOSTS` 覆盖了实际主机。探针结果落在 `$RUN/E2p2d_hum_b_p128/probe_*.json`。

### 5.3 UKV：共享 Store + 动态均衡（在 `28.12.27.241` 执行，约 65 分钟）

```bash
TAG=ukvkchum_shdlb_2p2d_p128
cd /dockerdata/ukv3m/agentx_repro/scripts3m
setsid nohup /dockerdata/ukv3m/venv/bin/python run_pairs.py \
  --tag "$TAG" --parallel 128 --duration 1800 --grace 600 \
  --tree kc1 --mode-env common_mtp_burst_fairhalokchum.env \
  --front-proxy ukv_pair_proxy_rs.py \
  --shared-store-host 28.12.27.241 \
  --prefill-routing least_loaded \
  --burst \
  --pairs s2:28.12.27.241:28.12.27.103 s3:28.12.130.9:28.12.24.230 \
  > /dockerdata/ukv3m/agentx_repro/runs4p4d/${TAG}.driver.log 2>&1 < /dev/null &
```

**对照臂**（每对独立 Store + 会话粘性）：去掉 `--shared-store-host` 与 `--prefill-routing`
两行即可（默认就是 sticky），`TAG` 换成 `ukvkchum_2p2d_p128`。

运行中可随时看均衡是否生效：

```bash
curl -s http://127.0.0.1:8300/healthcheck   # prefill_inflight / decode_inflight 两项应接近
tail -n 3 <RUN>/store_master.log            # 共享 master 的 Keys / Clients / Get 速率
```

### 5.4 单测（不占 GPU，改完 proxy 必跑）

```bash
/dockerdata/vllm-unified-memory-pool/.venv/bin/python - <<'EOF'
# 见 §4.3：MockTransport 起两对假 P/D，堵住 D0 验证改投 Pair 1，
# 结束后断言 prefill_inflight == decode_inflight == [0,0] 且 in_flight == 0
EOF
```

完整脚本见本轮会话记录；核心断言是**计数无泄漏**与**负载倾斜时改投**。

### 5.5 拉取与分析

```bash
S="ssh ... -p 36022"; TAG=ukvkchum_shdlb_2p2d_p128
L=/dockerdata/ppbubble_val/ctb/remote/runs/$TAG; mkdir -p $L
$S root@28.12.27.241 "tar -C /dockerdata/ukv3m/agentx_repro/runs4p4d/$TAG \
  --exclude='pair_s3' --exclude='store' -cf - ." | tar -C $L -xf -
mkdir -p $L/pair_s3
$S root@28.12.130.9 "tar -C /dockerdata/ukv3m/agentx_repro/runs4p4d/$TAG/pair_s3 -cf - ." \
  | tar -C $L/pair_s3 -xf -
```

分析脚本（都用 `/dockerdata/vllm-unified-memory-pool/.venv/bin/python`）：

| 要看什么 | 怎么看 |
| --- | --- |
| 同窗口拆账（out tok/s、req/s、每请求实算、复用率） | `ctb/gapcmp/decomp.py <run>...` |
| 按完成顺序对齐进度后比较（**跨系统比较必须用这个**） | `SLICE="500 4500" ctb/gapcmp/matched2.py <run>...` |
| 工作负载内生必算量 vs 实算 | `WIN="300 1800" ctb/gapcmp/intrinsic.py <run>...` |
| 每台 P 的排队 / 算力 5 分钟分段 | `ctb/gapcmp/englog.py {native\|ukv} <run>` |
| 每对的排队、饥饿比例、出货占比 | `ctb/gapcmp/pairs.py <run>...` |
| D 间不均衡 | 从各 `decode.log` 的 `Avg generation throughput` 取窗口均值相除 |
| 路由是否生效 | `requests.jsonl` 的 `route` 与 `(prefill_index, decode_index)` 计数 |

**口径警告**：固定时间窗跨系统比较会被**会话进度错位**污染（跑得快的系统在同一时钟窗口里
已推进到计算量更小的后段轮次）。本轮 Marlin 对照里这一项就值 2~3 个百分点。
要下结论请同时给出 `matched2.py` 的同进度口径。

---

## 6. 切换到 GLM-5.1-FP8 的执行计划

### 6.1 已核实的前提（2026-11-12 只读核查，全部为实测）

| 项 | 结论 |
| --- | --- |
| **模型能否加载** | **能**。`GlmMoeDsaForCausalLM` 在 **kc1（UKV）与 vllm_main_ab12（Baseline）两棵树里都已注册**，实现在 `vllm/model_executor/models/deepseek_v2.py`（继承 `DeepseekV2ForCausalLM`）。此前 GLM-5.1 跑在 HiSparse PR 树只是因为要 HiSparse，不是因为 GLM 需要那棵树。 |
| **UKV 是否支持这类模型** | **设计上支持**。`vllm/v1/unified_kv/policy.py` 的 `is_sparse_main_spec` / `is_token_sparse_mla_spec` 注释与分支**显式点名 GLM-5**：`model_version is None` + `compress_ratio == 1` + `cache_dtype_str == "fp8_ds_mla"` 即被识别为 token-sparse MLA 主缓存，由 `sparse_mla_split.py` 服务。**但从未实跑过**（HiSparse venv 里没有 `unified_kv` 目录）。 |
| **staging 寻址** | GLM 会走 **page-addressed**（`staging_registry.py:226-230`：主缓存 `model_version != "deepseek_v4"` 直接 `return "page"`）。token 寻址是 DSV4 专属，不要试图打开。 |
| **权重位置** | **只在 `28.12.26.15` / `28.12.25.88` / `28.12.128.37` / `28.12.128.166`**（705 GB，快照 `f396cf805182f4ca10fa675e1a99815b3ca384db`）。**当前 4 台 UKV 机器（.241/.103/.130.9/.24.230）没有**。 |
| **GLM 机器的环境** | `26.15` / `25.88` / `128.37` 三台**空闲且齐全**：`ukv3m/venv`、`agentx_repro/{scripts3m,scripts12n,diag_smcut,humming,aiperf-venv}`、`.vllm_main`、`vllm_main_ab12`、GLM tokenizer 缓存、9 TB 可用盘。**唯独缺 UKV 树 `kc1`**。`128.166` 是工作区机器且缺 `vllm_main_ab12`。 |
| **模型结构差异** | GLM-5.1：78 层、MLA（`kv_lora_rank=512`、`qk_rope=64`、`v_head_dim=256`）、indexer `index_topk=2048`、256 专家、MTP 1 层、`max_position_embeddings=202752`。**`config.json` 里没有 `compress_ratios`** —— 即**没有 C4/C128 压缩器状态组，也没有 SWA 组**。 |

### 6.2 由结构差异推出的必然后果（动手前必须接受）

1. **DSV4 专属旋钮全部失效或有害**，必须从 env 里摘掉：
   `UNIFIED_KV_PRODUCER_C4A_PERMUTE`、`UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16`、
   `UKV_TOKEN_BUFFER_SLOTS`（需 `UNIFIED_KV_C4A_BUNDLE_LAYOUT=1`，见 `config.py:823`）、
   `VLLM_DSV4_COMPRESSOR_HALO`、`SMCUT_MARLIN_RESERVE`（已不用 Marlin）。
2. **本轮的「C」优化（`UNIFIED_KV_PP_BALANCED_WINDOW_GROUPS`）对 GLM 预计是 no-op**：
   它的收益来自把 SWA / 压缩器窗口组按 stage 均分从而让块宽减半，而 GLM 根本没有这两类组。
   启动日志里应**看不到** `universal block: split N bounded-window group(s)`；看到了反而要查。
3. **KV 经济学完全变了**：GLM 每 token 的 KV 未经压缩（`fp8_ds_mla` 每层 656 B × 78 层 ≈ 51 KB/token，
   而 DSV4-Pro 的 C4A 小一个数量级）。直接后果：
   * P / D 的 token 容量大幅下降，`--max-num-seqs`、并发档位、`AGX_STORE_POOL` 都要重定；
   * **Mooncake 默认 10 s 租约会被超过** —— GLM §11 第二次运行就因此出现
     `BatchGet ... LEASE_EXPIRED (-707)` 导致请求 500。**必须设 `STORE_LEASE_TTL=60000`**。
     注意 `store_master_3m.sh` 目前**没有**这个开关（`store_12n.sh` 才有），UKV 侧要补。
4. **`prefix_cache_retention_interval` 很可能被拒**：GLM 全是普通 MLA 层，没有滑窗 / Mamba 组。
   PR 树上报的是 `prefix_cache_retention_interval is set but this model has no sliding-window or
   Mamba KV cache group`。`start_3m.sh` 对 P 恒设 `VLLM_PREFIX_CACHE_RETENTION_INTERVAL=${UKV_P_RETENTION_INTERVAL:-4096}`，
   **需要先在 kc1 上验证能否设 0 或直接不设**。
5. **MoE 后端**：GLM-5.1-FP8 的专家是 **FP8 块量化**，不是 MXFP4，**Humming W4A8 这条路不适用**。
   前序 GLM 运行用的是 `--moe-backend deep_gemm`（`TritonOrDeepGemmExperts`：大 M 走 DeepGEMM、小 M 走 Triton）。
   这意味着**本轮「两边都换 Humming」的前提在 GLM 上不成立**，GLM 轮次的 A/B 变成
   「两边都用 deep_gemm」。

### 6.3 `start_3m.sh`（UKV）必须改的硬编码项

当前（`scripts3m/start_3m.sh:153-163`）对 DSV4 写死：

```bash
"$MODEL" --served-model-name dsv4-flash ...
--max-model-len 262144 ...
--reasoning-parser deepseek_v4
--tokenizer-mode deepseek_v4 --linear-backend triton
... --dynamic-sparse-token-budget 0
if [[ "${UKV_MODEL_KIND:-pro}" != pro ]]; then
  COMMON+=(--moe-backend triton --hf-overrides '{"expert_dtype":"fp8"}')
fi
```

**建议改法**：仿照 Baseline 侧 `start_main.sh` 已有的 `MAIN_MODEL_KIND` 分支，
给 `start_3m.sh` 加一个 `UKV_MODEL_KIND=glm51` 分支，逐项覆盖：

| 项 | DSV4-Pro（现状） | GLM-5.1 |
| --- | --- | --- |
| `--served-model-name` | `dsv4-flash` | `glm-5.1` |
| `--max-model-len` | 262144 | **202752** |
| `--reasoning-parser` | `deepseek_v4` | **`glm45`** |
| `--tokenizer-mode` | `deepseek_v4` | **默认（删掉该参数）** |
| `--moe-backend` | humming（P）/ humming（D） | **`deep_gemm` 两侧** |
| `--dynamic-sparse-token-budget 0` | 有 | **先验证 GLM 是否接受，不接受就去掉** |
| P retention | `4096` | **0 或不设**（见 §6.2-4） |
| `--kv-cache-dtype` | `fp8`（DSV4 下即 `fp8_ds_mla`） | **必须确认解析成 `fp8_ds_mla`**，否则 `is_sparse_main_spec` 不成立、UKV 整条路径不生效 |

同时 `run_pairs.py` 的 `TOKENIZER='sgl-project/DeepSeek-V4-Flash-FP8'`、
`SERVED_MODEL='dsv4-flash'`、`--max-context-length 262144` 三处，以及 `smoke_3m.py:24`
的 `MODEL = 'dsv4-flash'`，都要参数化（Baseline 侧 `run_case_12n.py` 的 `MODEL_KINDS` 字典是现成模板，
GLM 用 `('zai-org/GLM-5.1-FP8', 'glm-5.1', 200000, False)` —— 最后一项 False 表示**不注入 thinking**，
因为 GLM 模板默认开）。

### 6.4 机器方案（二选一）

| 方案 | 做法 | 代价 | 建议 |
| --- | --- | --- | --- |
| **A：把 `kc1` 树部署到 GLM 机器**（推荐） | 用 `ctb/deploy_wt_tree.sh` 把 `kc1` + `kc1_ext` 装到 `26.15` / `25.88` / `128.37`，UKV 用 `25.88+128.37` 一对、Baseline 用另一对或错峰 | 树是纯 .py，分钟级 | **先做这个**。注意只有 3 台空闲，2P2D 需要 4 台 ⇒ 要么只跑 1P1D，要么把 `128.166` 清出来，要么先只跑 UKV 单对 + 错峰跑 Baseline |
| **B：把 GLM 权重拷到当前 4 台 UKV 机器** | 16 路并行 tar，705 GB/台 | 前序实测 0.85–4 GB/s ⇒ 每台 3–14 分钟，四台可并行 | 若要保持「两组 8 台同时并行跑」的现有节奏，就走这个 |

两种方案都要先在目标机 `trust_merge` / 确认头节点能 ssh 到每一台。

### 6.5 分步执行（建议顺序，每步都有判据，不过就停下来）

**步骤 0｜只读体检**：八台 GPU 空闲、`/dev/shm` 与内存余量够（GLM Store 对象更大）、权重与 tokenizer 齐全。

**步骤 1｜先跑 Baseline GLM 单档，确认模型本身在 `vllm_main_ab12` 上能跑通**
（`scripts12n` 已有完整 GLM 支持：`MAIN_MODEL_KIND=glm51` + `setup/glm51_1p1d.sh` 是现成参考）。
判据：smoke 三项通过（短问答 / 9K 回忆两次 / 重置后 store 命中）、0 错误、记下 P/D 的
`Available KV cache memory` 与 `GPU KV cache size: N tokens`。

**步骤 2｜改 `start_3m.sh` 等 UKV 脚本的 GLM 分支**（§6.3），同步 md5。

**步骤 3｜UKV 单对 GLM 冒烟（`case 128:0`，只跑 hook 不发负载）**。
这一步是**整个计划的成败点**，要逐条核对启动日志：

```bash
grep -E "Using .* MoE|Using .* gemm|Available KV cache memory|GPU KV cache size|\
universal block|unified_kv|staging_addressing|sparse_main|peer fetch READY" prefill.log
```

判据：
* P/D 都起来、peer fetch 在**每个 decode rank** 都 READY；
* staging 落到 **page**（不是 token）且没有报错；
* **看不到** `universal block: split ... bounded-window group(s)`（GLM 无窗口组，符合预期）；
* smoke 三项通过。
任一不过 ⇒ **停下来记录现象，不要硬调参**。最可能的失败点依次是：
`--kv-cache-dtype` 没解析成 `fp8_ds_mla`、retention 被拒、`--dynamic-sparse-token-budget` 不认、
C4A 相关代码路径在无压缩器时抛错。

**步骤 4｜重定并发档位**。GLM 每 token KV 大一个数量级，p128 很可能让 D 直接打满。
先用 `probe_prefill_humming.py`（直连 P）测纯 Prefill，再用 `probe_pd_sessions.py`
（经 proxy、16 会话 × 3 轮）估 TTFT / ITL，据此选并发（前序 GLM 1P1D 用的是 **p32**）。

**步骤 5｜正式 A/B**，与本轮完全同构的三臂：

| 臂 | 配置 |
| --- | --- |
| Baseline GLM | `scripts12n`，`MAIN_MODEL_KIND=glm51`，P/D 均 `deep_gemm`，MTP k=2，共享 Store（本来就是） |
| UKV GLM 对照 | 每对独立 Store + `--sticky-prefill` |
| UKV GLM 处理 | `--shared-store-host` + `--prefill-routing least_loaded` + `STORE_LEASE_TTL=60000` |

判据（沿用本轮）：同窗口 + 同进度（`matched2.py`）两个口径都给；|差| > 3% 才下结论
（单次运行波动约 ±2%；**注意 GLM 1P1D p32 前序实测 5 分钟窗口偏离高达 16–31%**，
小并发下必须跑两次）。重点看 D 间不均衡度是否同样从两位数降到 1% 以内。

### 6.6 风险清单

1. **UKV × GLM 从未实跑**。代码有显式分支不等于跑得通；步骤 3 的冒烟就是为此设的闸门。
2. **GLM 无压缩器 ⇒ UKV 的容量收益大打折扣**。UKV 的核心卖点（C4A 冷页借给 D、守恒池）
   建立在「主 KV 被压缩、冷页可下放」之上；GLM 的主 KV 不可压缩，**单副本守恒的收益与代价都要重新评估**，
   不能默认沿用 DSV4 的结论。
3. **Store 租约与容量**：必须设 60 s 租约；Store 池大小按 GLM 的 KV 体积重算。
4. **小并发噪声大**：p32 量级下 5 分钟窗口偏离 16–31%，每档至少跑两次。
5. **三台空闲 GLM 机器凑不满 2P2D**：机器方案要先定（§6.4）。

---

## 7. 已证伪 / 不要重做

| 说法 | 实测结果 |
| --- | --- |
| 「给 Baseline 也加共享 Store + 均衡路由才公平」 | Baseline 的 `store_12n.sh` 本来就是单一共享 master，`mc_proxy.py` 本来就是 `--decode-routing least_loaded`；实测 D 不均衡 0.4%、(P,D) 全互联。**不需要改** |
| 「只给 P 传 `--moe-backend humming` 就等于对齐」 | 会落到 `HummingGroupedExperts`（W4A16 grouped），多吃 39% KV 且更慢。必须同时设 `VLLM_HUMMING_MOE_GEMM_TYPE` 与 `VLLM_HUMMING_INPUT_QUANT_CONFIG`（§4.1） |
| 「固定时间窗 `[900,2700)` 的 −15.5% 就是真实差距」 | 其中 2~3 个点是会话进度错位；同进度口径（`matched2.py`）是 −12.5%~−14.5% |
| 「UKV 的 SM 预留可以关掉省钱」 | 关掉**慢 39~40%**：常驻 CTA 永久占着 SM，不告诉 GEMM 就多一个 wave。预留是补偿不是成本 |
| 「`--sticky-prefill` 能带来本地前缀复用」 | UKV 的 P 本地 GPU 命中实测 **0%~1.4%**，复用 99% 来自 Store。粘性只带来倾斜，没有收益 |
| GLM 必须用 HiSparse PR 树 | `kc1` 与 `vllm_main_ab12` 都已注册 `GlmMoeDsaForCausalLM`（§6.1） |

---

## 8. 仍然未知

1. **UKV × GLM-5.1 能否跑通**（§6.5 步骤 3 的闸门）。代码有 GLM-5 分支，但零实跑记录。
2. **剩余 2.4% 能否靠放宽本地命中拿回**。方向是 `require_free_cache_hits` 的排他约束
   （`PLAN_producer_prefix_cache_fix.md` §3.6 的 PC4 冻结协议最小版）：让并发同前缀请求能共享
   「只读冻结」的活跃块，直接抬 GPU 命中率、砍掉 2.4 倍的 Store 流量。**未实现、未评估。**
3. **P 的 Store 加载 2 GB/s 是不是 RDMA 单口上限**。现在两对共用一个 1.17 TB 池、单次 load 5.0 ms。
   是带宽饱和还是排队延迟，没有单独测过（一个便宜的判别实验：把 pool owner 拆到两台、
   或只跑单对看单口带宽是否仍是 2 GB/s）。
4. **`--prefill-weight` 的取值**。本轮固定 2.0（prefill 一个请求比 decode 一个请求「更重」），
   没有扫过；1.0 / 4.0 是否更好未知。
5. **W4A8 的输出质量**。本轮只过了 smoke 三项，长上下文召回 / 推理题的质量评测**尚未做**
   （P 的数值从 W4A16 变成了 W4A8）。
