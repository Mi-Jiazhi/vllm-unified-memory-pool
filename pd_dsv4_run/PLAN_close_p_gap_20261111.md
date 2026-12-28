# PLAN：消掉 P 側與原生的剩餘差距（2026-11-11，供新会话执行）

目标：4 对 p256、[300, 1800) s 客户端窗口下，Unified KV 从 **2,402–2,419 tok/s** 提到 **≥ 2,870**（原生的 95%，
原生 E8m 3,018）。已接受常驻 kernel（atrex 拷贝引擎）带来的约 5%，不再作为优化目标。

判定：与对照同窗口、同并发、同客户端配置比较，阈值 3%（单次波动约 ±2%）。每次只改一个变量，或明确列出组合里的
各项；4 对运行不可靠时先修稳定性，不叠加新变量。

---

## 0. 起点（已核实，勿重复做）

### 0.1 差距拆账（[300, 1800) s，与 `ukvkc1`/`ukvkc2` 同口径）

| 项 | 估计 | 现状 |
| --- | ---: | --- |
| P 的 GPU 前向比原生慢（SM 预留 + 服务 D 回取） | ~5% | 已接受，不再追 |
| 步间空隙（stage 0 每步等 GPU 结束） | 5–7% | **代码已有，4 对未验证出收益**（§0.3） |
| 不满步 / 空步 | ~2% | C 之后单对 696/20/5；4 对未拆 |
| 4 对规模下多丢的（负载不均） | 3–4% | **已定位**：会话固定在某一对（§0.2） |

同窗口径下 kc1 2,419 / kc2 2,403，单对 658 × 4 = 2,632，差约 8%。之前说的 3–4% 是窗口不同造成的低估。

### 0.2 规模损失 = 会话固定造成的负载不均（已定位，未修）

`ukv_pair_proxy_rs.py` 的 `--sticky-prefill` 把会话钉在一对上，新会话按"最近 900 s 见过的会话数"分配，
子会话跟随父会话；每对各自一个 Mooncake store。原生 4 对共用一个 store，代理按请求轮转（`mc_proxy.py`
`--prefill-routing round_robin`）。

证据（[300, 1800) s，P 的 waiting 均值 / 排队 < 5 的比例）：

| 运行 | s0 | s1 | s2 | s3 |
| --- | --- | --- | --- | --- |
| `ukvkc1_p256` | 45.5 / 0% | 65.0 / 0% | 37.9 / 0% | 17.4 / 12% |
| `ukvkc2_p256` | 16.0 / 11% | 20.1 / 11% | 54.3 / 0% | 65.5 / 0% |
| `ukvhg7_p256` | 77.8 / 6% | 19.1 / **29%** | 35.6 / 9% | 41.2 / 8% |
| 单对 `c5_s2`（对照） | 30.5 / 2% | | | |

请求数分配：`ukvhg7_p256` 为 563 / 1262 / 1402 / 1227（`requests_by_pair`）。

### 0.3 步间空隙的代码已有，但 4 对没换来收益

分支 `ukv-p-host-gap`（worktree `/dockerdata/wt-ukv-hg`，HEAD `f863c6adbc`，树 `hg7`）：

| 提交 | 内容 | 开关（默认关） |
| --- | --- | --- |
| `dcbc5a39be` | 生产者末块保持为 prefill 行（MTP 下末块 > 1+num_spec） | 常开（producer + 部分 warm） |
| `e8fad55f81` | 步上报移到后台线程（候选回读、C4A 置换、换出环旁路流、`prepare_inputs_event`） | `UNIFIED_KV_ASYNC_STEP_REPORT=1`（只 P） |
| `246a94888b` | 引擎先派发下一批、再处理最老输出 | `VLLM_ENGINE_SCHEDULE_AHEAD=1` |
| `f863c6adbc` | 每次前向的 host-step trace（`host-fwd`，含 gap） | `VLLM_HOST_STEP_TRACE_FORWARDS=1` |

单测：`tests/v1/unified_kv/test_producer_final_chunk.py`、`test_step_report.py`、
`tests/v1/engine/test_schedule_ahead.py` 共 **15 passed**（2026-11-11 10:5x 本机跑过）。

单对 p64（k 轮，窗口 900 s，`pprof.json`）：

| 运行 | 组合 | 输出 tok/s | TTFT | 排队均值 |
| --- | --- | ---: | ---: | ---: |
| `k0_s2_kcprobe` | 对照（kcab2） | 470 | 36.5 | 13.3 |
| `k5_s1_kcprobe` | 对照（kcab2，另一对） | 458 | 77.4 | 50.9 |
| `k1_s3_kcprobeasr` | + 异步步上报 | 461 | 37.1 | 14.4 |
| `k2b_s1` / `k2b_s0` | + 先派发 | 448 / 454 | 40.1 / 39.0 | 13.7 |
| `k4c_s2` | + 前两项（hg4） | 451 | 38.4 | 12.2 |
| `k7_s1`（hg6）、`k10_s0`、`k11_*`、`k12_s2` | 各项/组合 | 429–458 | 41–84 | 15–52 |

**单对在波动内**：前向之间的 GPU 空隙已经从 k0 的 809 ms/窗口降到 63 ms（k10）、35 ms（k12，每前向 gap 均值
77 → 35 ms、p50 12 → 1 ms）。空隙确实被消掉了，但**吞吐没涨**——说明单对 p64 下瓶颈不在空隙，而在供给
（请求排队、加载）。4 对才是不满步/负载不均起作用的规模。

4 对 p256（`ukvhg7_p256`，树 hg7，`common_mtp_burst_fairhalokchg.env`）：

| | `ukvkc1` | `ukvkc2` | `ukvhg7` |
| --- | ---: | ---: | ---: |
| [300,1800) 输出 tok/s | 2,419 | 2,403 | **2,114（−12%）** |
| req/s | 2.49 | 2.54 | 2.40 |
| TTFT | 81.3 | 83.7 | 61.2 |
| 客户端错误 | 3 | 0 | **64** + 135 取消 |
| 最差 5 min 段 | 2,240 | 2,196 | **1,854** |

s0 的 D 在 07:29 前 `Worker_PP1_TP1` 报 gloo `Connection reset`（`irecv_tensor_dict` → `recv_object`），
之后该对 `decode` 指标消失、D 侧 running 掉到 0 而客户端仍在发，导致 s0 只处理了 563 个请求；
s1 的 P 有 29% 的时间排队 < 5（饿死）。这两个都是"会话固定"在老问题上的放大，不是 hg 的代码问题
（同一环境 `ukvkc1`/`ukvkc2` 没有 64 个错误）。

**结论：4 对的 −12% 不能归给 hg 的三项改动**——负载不均和 s0 的 D 掉线同时发生，无法分离。这正是下一轮
要先把这两件事拆干净的理由。

---

## 1. 任务 A：规模损失 —— 共享 store + 按请求分配 P（先做，约 1 轮）

代码已写好在本地快照 `/dockerdata/ppbubble_val/ctb/scripts3m_S`（git 已初始化，`8da6177` 是远端原始快照）：

| 文件 | 改动 |
| --- | --- |
| `store_master_3m.sh` | `AGX_SHARED_STORE=HOST:PORT`：该对只起自己的 pool owner 并注册到共享 master；`stop` 不杀共享 master；配置写共享地址 |
| `run_pairs.py` | `--shared-store-host IP`：在头节点 :50061 起一个 `mooncake_master`，各对通过 `AGX_SHARED_STORE` 接入，结束时关掉；`--prefill-routing round_robin`：前端代理不加 `--sticky-prefill`（D 仍 `--pair-decode` 跟随同一对）；两者不匹配时报错 |

已核对的前提：

- 共享 store 键不含"哪一对"（`store/worker.py` `KeyMetadata` = model/tp/pcp/dcp/pp/`cache_prefix`；
  `PYTHONHASHSEED=0` 在所有机上是 `start_3m.sh` 全局导出），两对写同一键时导出会标失败并在重试里被
  `batch_is_exist` 跳过，不致命。
- `smoke_3m.py` 的 store_hit 检查只要求"第二次发送能命中"，共享 store 不影响判定。

### 1.1 步骤

1. 同步脚本到 8 台（S 组：A 机 26.210 / 27.202 / 27.241 / 130.9，B 机 131.123 / 26.17 / 27.103 / 24.230）：

   ```bash
   S="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
      -o LogLevel=ERROR -p 36022"
   for h in 28.12.27.241 28.12.27.103 28.12.26.210 28.12.131.123 \
            28.12.130.9 28.12.24.230 28.12.27.202 28.12.26.17; do
     tar -C /dockerdata/ppbubble_val/ctb/scripts3m_S -cf - run_pairs.py store_master_3m.sh \
       | $S root@$h "tar -C /dockerdata/ukv3m/agentx_repro/scripts3m -xf -"
     echo "$h $($S root@$h 'cd /dockerdata/ukv3m/agentx_repro/scripts3m && md5sum run_pairs.py store_master_3m.sh' | md5sum)"
   done
   ```

   8 台哈希必须相同。注意 `run_pairs.py` 只在头节点执行（27.241），`store_master_3m.sh` 在每个 A 机执行。

2. 对照运行（先跑，作为同轮基线）：树 `hg7` 或 `hg8`，`common_mtp_burst_fairhalokchg.env`，
   `--pairs` 用 S 组四对，**不加** `--shared-store-host`、**不加** `--prefill-routing`。

3. 处理运行：同树、同 env，加 `--shared-store-host 28.12.27.241 --prefill-routing round_robin`。

4. 判据：
   - 各对的 `requests_by_pair` 在 600–700 之间（256 并发、约 2,600 个窗口请求，均匀即每对约 650）；
   - P 的 waiting 均值四对都 ≥ 20，排队 < 5 的时段 < 3%；
   - 输出 tok/s 比步骤 2 高 ≥ 3%。

5. 若步骤 4 达标，则后续所有 4 对运行都用这套（共享 store + 轮转），并把它写进
   `common_mtp_burst_fairhalokc*.env` 的注释与 `burst_pairs_driver.sh` 的默认参数。

### 1.2 已知风险

- 共享 master 是单点：挂掉则四对同时丢 store。运行前确认 :50061 空着；结束后确认进程已退出。
- 轮转会让同一个 AgentX 会话的两轮落在不同 P 上，**失去本地前缀复用**，只靠 store 命中（现状
  `gpu_hit=0.00`、`store_hit=0.84–0.90`，所以理论上不亏，但要在步骤 4 里核对 `store_hit` 不下降）。
- 若轮转后 store 命中下降导致吞吐不升，改做"最小排队"分配（代理读各 P 的 `num_requests_waiting`
  再决定），而不是回退到 sticky。

---

## 2. 任务 B：稳定性 —— s0 的 D 掉线（与 A 并行，必须先修再谈 4 对数字）

现象：`ukvhg7_p256` 里 s0 的 D `Worker_PP1_TP1` 在 `irecv_tensor_dict` → `recv_object` 收到 gloo
`Connection reset`（对端 26.210 = s0 的 A 机，即 stage 0 的 D），随后该对 decode 指标消失、客户端错误
从 0 涨到 64。此前 `RESULTS_ukv_p_side_opt_20261109.md` 6.2 记录的 D 侧 UCX 段错误
（`ucp_worker_arm` → `cuEventQuery`）也是 D stage 0。

### 2.1 步骤

1. 先从 s0 的四个日志里取时间线：`decode.log`（stage 0/1 都在 A 机）、`prefill.log`（P，同机）、
   `decode_b.log`，以及 `dmesg`/`nvidia-smi -q` 是否有 Xid：

   ```bash
   for f in decode.log decode_b.log prefill.log; do
     echo "== $f"; grep -nE "ERROR|Traceback|Segmentation|Xid|illegal memory|NCCL|Connection reset" \
       <RUN>/pair_s0/p128/ukv_store_p128/$f | tail -20 | cut -c1-180
   done
   ```
2. 判定是"某个进程死掉 → 对端 connection reset"还是"网络/RDMA 抖动"。判据：先死的那个进程的日志里
   必有 Traceback/段错误；若只有对端的 reset，则查 `nvidia-smi -q -d XID` 与 `dmesg -T | grep -i xid`。
3. 已知线索（不要重复排除）：
   - 11-09 `ukvfairhalomu95_p256` 与 `ukvkc1` 的 2 个客户端错误是 C4A fail closed，与本现象不同；
   - `hg7` 的 `UNIFIED_KV_ASYNC_STEP_REPORT=1` 在 stage 1 走"模型线程内联"分支（`defer_inline`），
     若 D 侧也开了该开关需确认（`fairhalokchg.env` 里 `UKV_D_EXTRA_ENV` 只是把它设成 0，**要核对生效**）。
   - 若定位到 `irecv` 的 gloo 通路，检查 `VLLM_PP_MAX_PENDING_SENDS` 与 stage 0/1 的进度差，
     hg7 用的是默认 1。
4. 修法优先级：先证明是哪个进程先死；若是 D 的 UCX 路径，按 11-09 的计划（`ucp_worker_arm`）单独处理，
   不在本轮 P 侧改动里夹带。
5. 判据：连续两次 4 对 p256 运行（各 2,700 s + 600 s grace）里，客户端错误 ≤ 2（与 `ukvkc1` 同级），
   四对的 D 全程有指标、`pair_end_states` 全 done。

---

## 3. 任务 C：4 对下的不满步（A、B 修完后做）

现状只有单对的步构成（`c5_s2_kc`：满/不满/空 = 696/20/5），4 对的步骤从没拆过——因为 burst 运行
没开 `UNIFIED_KV_REQ_TRACE`。这一轮要把 4 对拆开。

1. 用 `hg8`（= hg7 + 任何 B 的修复），env 用：
   ```
   source common_mtp_burst_fairhalokchg.env      # 已含 REQ/ENGINE/HOST step trace
   ```
   确认 `UKV_EXTRA_ENV` 里有 `UNIFIED_KV_REQ_TRACE=1`、`VLLM_ENGINE_STEP_TRACE=1`、
   `VLLM_HOST_STEP_TRACE_FORWARDS=1`、`VLLM_HOST_STEP_TRACE_WINDOW=50`。
2. 拉取与分析（`pull_burst_h.sh` 现在会因 `analyze_burst.py` 的 `KeyError: 'mean'` 整条失败——
   hg7 的 `metrics.jsonl` 里 `decode` 在某对中途变 None，`_all_pairs` 未容错。先用容错版本：
   ```bash
   HEAD=28.12.27.241 PAIR_HOSTS="s0:28.12.26.210 s1:28.12.27.202 s2:28.12.27.241 s3:28.12.130.9" \
     SKIP=300 bash remote/pull_burst_h.sh <TAG>
   /dockerdata/vllm-unified-memory-pool/.venv/bin/python ctb/analyze_burst_tol.py runs/<TAG> --skip-seconds 300
   ```
   并把 `pull_burst_h.sh` 的调用改成 `analyze_burst_tol.py`（一行，改完同步到本机即可，该脚本只在本地跑）。
3. 拆项：按 P 读 `ukvstep` 的 `tokens/step` 与 `empty`、`ukvsched` 的 `stop` 计数（`lookahead` /
   `kv_alloc_load` / `drained`），对照 `ukvkc1` 的单对结论。要回答：
   - 4 对下不满步的停止原因是什么（`kv_alloc_load` 还是 `drained`）；
   - 若仍是 KV：现在的空闲块均值（`hg7` P 的 `kv=0.56`，比 `kc1` 的 0.43 高）为何还断供——是
     `fin_cold`（D 解码中的冷页）成批涨落，还是 `UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=4096`
     的水位（halo 之后一个 chunk 只要 ~1.4K 块，4K 水位会挡住备料；见
     `RESULTS_ukv_p_gap_native_20261110.md` 5.3）。
4. 只有确认是后者，才动水位/前瞻步数；若是前者，回到冷页存放（那是结构性改动，单独立项）。

---

## 4. 任务 D：剩下的步间空隙（依赖 C 的结论）

单对已经证明空隙能消到 35–77 ms/前向（`host-fwd` 的 `gap`），但吞吐不涨，所以**不要**再单独立项做
worker 侧的小优化。只在 C 证明"4 对下 stage 0 仍在等 GPU"时，继续做：

1. `UNIFIED_KV_ASYNC_STEP_REPORT=1` 目前只在 stage 0 生效（stage 1 走内联）。检查 4 对下 stage 1 的
   `host-fwd gap` 是否仍然大（`hg7` 的 `w.sendwait>w.irecv` 与 `s.bcast>s.bookkeep` 是它的来源：
   等 stage 0 激活、MTP 草稿的 GPU 时间）。
2. 若 stage 1 的 gap 来自"等 stage 0"，则是级间耦合，不是 host 问题，转去看
   `VLLM_PP_MAX_PENDING_SENDS=2`（k11 测过：458 vs 对照 470，波动内）。
3. 引擎侧：`VLLM_ENGINE_SCHEDULE_AHEAD=1` 单测已过，但 4 对未单独 A/B。若 C 显示 "大量请求同时结束"
   的尾部迭代仍是步长上限，再单独测它（对照组必须同树同 env，只差这一个开关）。

**不要做**（已排除）：关 C4A 置换（省引擎时间但 KV 收益会丢，且 1–3 token 末块 bug 之前会让它崩）、
在飞批次 > 3、P 显存利用率 0.95、side RPC（22 次运行 10 次 C4A fail closed）、`VLLM_DSV4_SWA_HALO`。

---

## 5. 任务 E：目标复核（最后一步）

1. 在 A + B + C 都落地后，跑两次 4 对 p256（2,700 s + 600 s grace，`--burst-phase-starts`），
   客户端窗口取 [300, 1800) s 与 [900, 2700) s 两个口径，与 `ukvkc1`/`ukvkc2` 对比。
2. 目标：≥ 2,870 tok/s（原生 95%）；两次都在 3% 内才算达标。
3. 若不达标，按下面的顺序看剩下的量：
   - P 的 GPU 前向（已接受 ~5%，不再追）；
   - 4 对下的 store 加载（`hg7` 的 `store_load` 均值 8–11 s，单对 k0 是 5.6 s）——若 4 对显著更长，
     那是共享 store 的带宽/排队问题，回到 A 的 store 池大小与 RDMA 设备；
   - 每请求计算 token 数（`computed` 在 4 对约 8.9K vs 单对 7.2K）——这是负载组成，不是缺陷。

---

## 6. 复现与数据（路径都在本机）

| 类别 | 位置 |
| --- | --- |
| 代码 | `/dockerdata/wt-ukv-hg`（分支 `ukv-p-host-gap`，HEAD `f863c6adbc`）；树 `hg1..hg7`，部署脚本 `ctb/deploy_wt_tree.sh` |
| 实验脚本（远端快照 + 本轮改动） | `/dockerdata/ppbubble_val/ctb/scripts3m_S`（git，`8da6177` 为原始快照） |
| 远端脚本 | `/dockerdata/ukv3m/agentx_repro/scripts3m`（8 台，哈希 `4b44c700a627`） |
| 单对驱动 | `ctb/remote/q_driver.sh` + `runs_k*.txt`；分析 `ctb/analyze_pprof.py` |
| 4 对驱动 | `ctb/remote/burst_pairs_driver.sh`（S 组：`PAIRS="s0:28.12.26.210:28.12.131.123 s1:28.12.27.202:28.12.26.17 s2:28.12.27.241:28.12.27.103 s3:28.12.130.9:28.12.24.230" HEAD=28.12.27.241`） |
| 拉取 | `ctb/remote/pull_burst_h.sh`（需 `chmod +x` 同目录 `pull_pprof.sh`，否则单对拉取会 Permission denied） |
| 分析 | `ctb/analyze_burst_tol.py`（容错版）、`ctb/analyze_pprof.py`、`/tmp/fwd_gap.py` 的等价物：按 `host-fwd ... gap=` 统计每前向间隙 |
| 已产出的树 | `tree_frozen_hg{1..7}`（本地），远端 `trees/hg{1..7}` |

### 6.1 部署新树（改完代码）

```bash
WT=/dockerdata/wt-ukv-hg BASE_REV=b3b203e005 \
  /dockerdata/ppbubble_val/ctb/deploy_wt_tree.sh hg8 hg7 \
  28.12.27.241 28.12.27.103 28.12.26.210 28.12.131.123 \
  28.12.130.9 28.12.24.230 28.12.27.202 28.12.26.17
```

（`BASE_REV` 是 `hg7` 从 `b3b203e005` 起的改动来源；若在 `ukv-p-host-gap` 上继续提交，用
`git diff --name-only b3b203e005` 的文件集，脚本已按此逻辑。）

### 6.2 单测

```bash
cd /dockerdata/wt-ukv-hg && /dockerdata/vllm-unified-memory-pool/.venv/bin/python -m pytest \
  tests/v1/unified_kv/test_producer_final_chunk.py \
  tests/v1/unified_kv/test_step_report.py \
  tests/v1/engine/test_schedule_ahead.py -q
# 2026-11-11 已跑：15 passed
```

---

## 7. 本轮已排除的方向（避免重复）

| 方向 | 为什么不 |
| --- | --- |
| 关 C4A 置换省引擎时间 | `_settle_unified_kv_c4a_permutation` 占引擎 7.8%，但换来的是 P 的 KV（warm 页整块回收约 40% 私有 C4A 块）；4 对下 P 的 KV 均值已 0.56，不能拿它换 |
| 单对 p64 的小优化（1–2%） | 单对瓶颈是供给，不是空隙；k0–k12 全部在波动内 |
| 在飞批次 4 / 待发送 2 | `k12` 4,058 tok/s vs 对照 4,118，波动内；加深会钉住更多瞬时 KV |
| P 显存利用率 0.95 | 4 对复核时两对 D 超时失效（2,451 → 1,644） |
| side RPC（`VLLM_WORKER_SIDE_RPCS`） | 22 次运行 10 次 C4A fail closed，机制有收益但吞吐为零 |
| `VLLM_DSV4_SWA_HALO` | 前缀命中变短，−3.2% |
| 异步调度（改 `max_concurrent_batches`） | 4 对未测；V1 runner + PP 下深度会掉到 2，且 P 自 11-05 起是同步调度，之后的修复（C、A1、halo、store 边界）只在同步下验证过。仅在任务 D 的 3 项都做完后作为单独一项再评估 |
