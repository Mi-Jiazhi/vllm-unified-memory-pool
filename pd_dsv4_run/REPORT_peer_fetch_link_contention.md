# P/D Handoff 与 Peer-Fetch 的 NVLink 带宽争用实验报告

日期:2026-08-22 · 环境:8×H20(NV18 全互联,单向理论 450 GB/s,纯写聚合实测上限 373 GB/s)· 实验链路:GPU0 → GPU1

---

## 1. 实验目的

Unified KV 的 P/D 分离部署中,同一条 NVLink 上并存两类流量:

- **Handoff(大块)**:prefill 完成后向 decode 全量搬运 KV(~150MB/请求/TP-rank),走
  copy-engine 的 PtoP 路径(trace 中表现为 cudaMemcpyPeer 拷贝);
- **Peer fetch(小块)**:decode 每步对 miss 页(9344B/页)的按需拉取,由 prefill 侧
  persistent copy engine(`copy_mode=5`)发出。

本实验回答:二者并发时是否争用?小块侧的延迟/带宽退化多少?大块侧付出什么代价?

## 2. 实验方法

两个独立进程共享 GPU0→GPU1 链路:

- **进程 A(handoff 替身)** `pd_dsv4_run/bench_bulk_background_sender.py`
  - `--mode ce`:`cudaMemcpyPeer` 流(64MB 块,单流),即 NIXL handoff 的实际路径;
  - `--mode sm`:STG.128 洪泛写内核(16 CTAs × 2MB,全部 launch 预先排入同一 stream,
    无宿主间隙,连续饱和链路)——SM 产生链路流量的上限情形。
- **进程 B(fetch 引擎)** `pd_dsv4_run/bench_peer_fetch_bandwidth.py`
  - 真实 persistent kernel(mode 5,4 CTAs,生产配置)+ 完整 fetch 协议,逐字节校验;
  - 指标:**single fetch 延迟**(113 页/请求,t5 稳态 miss 页集,对应每层每次 decode
    fetch 的真实粒度)与 **batch 带宽**(24 请求 2761 页/轮)。

SM-vs-SM 的组合必须把两个进程挂在同一 MPS daemon 下才是真并发(见 §6 方法论陷阱)。

## 3. 实验数据

| 场景 | 背景流量速率 | single fetch 延迟 | batch 带宽 | saturated 带宽 |
|---|---|---|---|---|
| 基线(无背景流量) | — | 0.045 ms(23.8 GB/s) | 110.1 GB/s | 119.1 GB/s |
| **CE 大块流(真实 handoff 路径)** | 362 GB/s(争用期 334–351) | **0.262 ms(5.8×)** | **58.3 GB/s(−47%)** | 80.8 GB/s(−32%) |
| SM 洪泛(双进程挂 MPS,真并发) | 372.7 GB/s 持续 | 0.071 ms(+58%) | 94.0 GB/s(−15%) | 73.8 GB/s |
| SM 洪泛(无 MPS)※ | 370.3 GB/s | 0.045 ms ※ | 46.6 GB/s ※(bimodal) | 52.1 GB/s ※ |

※ 无 MPS 行为**时间片伪影,不可作为争用结论**(见 §6)。大块侧自身损失:CE 模式下
362 → 334–351 GB/s(−3~8%)。

辅助事实:
- peer access 使能后,**单条 cudaMemcpyPeer 流(64MB 块)= 362 GB/s**,一条 handoff
  流即接近打满单向链路(373);未使能 peer access 时走主机中转,仅 ~13 GB/s;
- SM 写洪泛 16 CTAs × 2MB 即饱和(370 GB/s),每 CTA ~23 GB/s。

## 4. 实验结论

1. **争用真实存在,且显著不对称**:同样的链路占用下,小块(fetch)受害远大于大块
   (handoff)——CE 争用下 fetch 单次延迟 **5.8×**(0.045→0.262ms),而 handoff 自身
   仅损失 3–8%。
2. **干扰强度取决于大块走哪条路径**:CE 与 SM 同为 ~370 GB/s 占用,CE 对小请求的
   伤害是 SM 的 ~6 倍(0.262 vs 0.071ms)。CE 的多 MB 连续 DMA 突发造成队头阻塞;
   SM 的交错 128B 扇区写对小传输友好。
3. **对 decode 的实际含义**:TPOT 中 fetch 的贡献由每次 fetch 的**延迟**决定(单请求、
   每层一次),所以生产中感受到的是 5.8× 那一档——handoff 突发窗口内,decode step 的
   fetch 延迟从 ~0.046ms/层膨胀到 ~0.26ms/层(21 个 CSA 层全 miss 时累计可达 ~5ms)。
   "带宽减半"只在大量层/请求并发抓取时才成为主导因素。
4. NVLink 无 QoS/优先级机制,无法在链路层给 fetch 让路;现实的缓解是**相位差**
   (handoff 集中在请求交接、fetch 分散于每步 decode)与 handoff 限速/改 SM 路径
   (代价是 handoff 自身变慢)。

## 5. 解释:为什么延迟 6× 而带宽只降 47%

两个指标测的不是同一个量:

- **基线的 single fetch 本来就是延迟主导**:1.06MB 数据按引擎自己的 110 GB/s 只需
  9.6µs,实测 45µs——~80% 是协议固定开销(唤醒/publish/每页 resolve 依赖链/完成自旋)。
- **batch 带宽是稳态吞吐**:2761 页深流水,页间排队等待互相重叠,速率只由分到的链路
  份额决定。CE 占 ~85% 份额,引擎分 ~15% → 0.15×373 ≈ 55 ✓ 实测 58 GB/s。
- **single 延迟是浅流水短任务**:每 worker 仅 6 槽、28 页/worker,流水填不满;CE 突发
  下每个 bulk op 排队 ~2–4µs(干净时 ~0.5µs),排队时间近乎全额串行进入端到端时间:
  28 页 × ~9µs ≈ 250µs ✓ 与实测 262µs 吻合。

这是共享链路的典型排队论特征:负载升高时**尾延迟先崩、聚合吞吐平滑退化**。

## 6. 方法论陷阱(重要)

- **跨进程 SM-vs-SM 实验必须挂同一 MPS daemon**:无 MPS 时两个进程的 SM context 被
  硬件时间片串行化,flood 在引擎的时间片里被整体换出,产出 bimodal 假数据(§3 中
  ※ 行:single 完全不受影响的"假阴性"与 batch p50 减半的"假阳性"并存)。这正是
  生产系统为 prefill 计算+copy engine 并发而使用 MPS 的同一原因。
- CE 是独立硬件队列,不受对方 SM context 调度影响,争用全程均匀(每轮都退化,
  min≈p50),无需 MPS 即可得到干净结果。
- `pkill -f <脚本名>` 会匹配到自身命令行导致自杀,用 `pgrep -f "patter[n]"` 括号技巧。
- 背景流量必须无间隙(预排队 launch 或 CE 流水),否则宿主间隙会造成漏测窗口。

## 7. 复现命令

```bash
cd /dockerdata/vllm-unified-memory-pool
BENCH="PYTHONPATH=. .vllm/bin/python pd_dsv4_run/bench_peer_fetch_bandwidth.py --layer 16 --rounds 30 --copy-mode 5 --prefill-device 0 --decode-device 1"
SEND="PYTHONPATH=. .vllm/bin/python pd_dsv4_run/bench_bulk_background_sender.py"

# 1) 基线
$BENCH

# 2) CE 争用(真实 handoff 场景)
$SEND --mode ce --streams 1 --chunk-mb 64 --duration 240 &   # 进程 A
sleep 8 && $BENCH                                             # 进程 B
kill %1

# 3) SM 争用(需先确保 MPS daemon 存活: /tmp/ukv-mps/pipe/control)
export MPS="CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps/log"
env $MPS $SEND --mode sm --ctas 16 --chunk-mb 2 --duration 150 &
sleep 12 && env $MPS $BENCH
kill %1
```

脚本:
- `pd_dsv4_run/bench_bulk_background_sender.py`(handoff 替身,ce/sm 两模式)
- `pd_dsv4_run/bench_peer_fetch_bandwidth.py`(fetch 引擎基准,`--copy-mode/--ctas` 可调)
- 通路隔离补充:`pd_dsv4_run/bench_bulk_store_microbench.py`(单 SM/纯写上限测量)

## 8. 关联文档

- `README_UNIFIED_KV.md` §3:copy_mode 引擎与带宽数字
- 记忆库:`peer-fetch-link-contention`、`peer-fetch-bandwidth-benchmark`
  (跨会话持久,含全部实测细节)
