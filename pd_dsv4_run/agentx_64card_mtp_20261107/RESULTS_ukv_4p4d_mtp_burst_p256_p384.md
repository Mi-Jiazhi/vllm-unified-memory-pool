# Unified KV + MTP，PP2×TP4 4P4D，64 卡 AgentX burst p256 / p384（2026-11-08）

复测 `RESULTS_ukv_4p4d_nomtp_p128.md` 的 Unified KV 实验，改用分支 `ukv-mtp-c4a-tokbuf`（`024f79c2c0`）：MTP k=2 打开，之前因 MTP 被迫关掉的优化（P 的 C4A 重排、D 的 token 级 miss 缓冲、D 的 steady-decode 快路径、sparse-SWA decode 组、稳态注意力元数据复用）全部打开。负载按 `PLAN_agentx_64card_burst_p256_p384.md`：AIPerf `--burst-phase-starts`，窗口 2,700 s、grace 600 s、seed 42，统计第 15–45 min。

## 1. 结论

两档都跑完、数据有效（四对 smoke 全过，引擎 0 错误）。对照原生 E8m（同布局 PP2×TP4 4P4D，MTP + Humming D，同一 burst 设定，另一组机器）：

| 档 | UKV 窗口 tok/s | 原生 E8m | 比值 | UKV ITL | 原生 ITL | UKV TTFT | 原生 TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| p256 | **2,071** | 3,018 | 0.69× | **24.2 ms** | 44.2 ms | 113 s | 37.6 s |
| p384 | **1,916** | 2,587 | 0.74× | **23.2 ms** | 79.6 ms | 220 s | 91.6 s |

- p256：2.17 req/s，在途 296，1 个错误（已知的 C4A 重排 fail-closed，§4）、0 取消。p384：2.13 req/s，在途 522，0 错误、0 取消。
- ITL 只有原生的 55% / 29%（接受长度 2.34），但这很大一部分是因为 UKV 的每台 D 只跑 10–12 个请求，而原生跑 33–50 个，不是同负载下的单步速度比较。整体吞吐低 26–31%，TTFT 高 2.4–3.0 倍；p256 → p384 原生掉 14%（D 的 KV 打满、抢占 666 次），UKV 只掉 7.5%，差距从 0.69× 收窄到 0.74×。
- **瓶颈在 P 的 KV 容量，不在 D。** 原理：分离式部署里，如果 prefill 端保存每个请求的完整 KV、decode 端只缓存其中的热子集（按需从 prefill 端回取冷页），那么 prefill 端的显存就成了“所有正在 decode 的请求”的共享池；在上下文很长时，单对能同时 decode 的请求数 ≈ P 的 KV 容量 ÷ 平均上下文，与 D 有多少空闲显存无关。
  - 本仓库里：每个 P stage 的 KV 约 1.32M token，D 是 partial residency（C4A 组只留热页）约 1.04M token。p256 窗口内输入均值 85.7K token，每对 D 在跑 9–17 个请求，就已经占满 P（四个 P 的 KV 峰值 98–100%），新请求在 P 端排“capacity”等待（四个 P 合计排队 224.5，其中 capacity 207.1），P 还有 27 次抢占；同时 D 的 KV 只用了 31%（峰值 79%），没有一次抢占。p384 同样：P 排队翻倍到 457.6（capacity 440.3），每台 D 在跑反而降到 10.4，D KV 26%。
  - 原生 E8m 的 P 只在交接前持有 KV，D 各 5.06M token，所以同负载下每台 D 在跑 32.8（p256）/ 50.2（p384）。
  - 所以加并发只会让请求在 P 前排更久（TTFT 113 → 220 s），吞吐上不去；要提高 UKV 的吞吐，得扩大“正在 decode 的请求”可用的 P 端容量，或让 D 的空闲显存承担更多冷页。
- 正确性与优化开关：两档、四对每次启动的 smoke 三项检查全过（store 命中 21,760 / 21,821）；每对 8/8 个 D worker 打出 `token buffer: 256 slots`，3 行 `producer C4A permutation is enabled`，D 带 MTP、capture 128；D 接受长度 2.34。
- 平稳性：两档的 5 min 窗口都超出 ±5%（p256 最大偏离 11%，p384 16.5%）；P 端排队很深，每 5 min 完成的长请求数量起伏大。原生同档 7.8% / 6.5%。

## 2. 主表（第 15–45 min）

| 指标 | UKV p256 | UKV p384 | 原生 E8m p256 | 原生 E8m p384 |
| --- | ---: | ---: | ---: | ---: |
| 窗口输出 tok/s | **2,071** | **1,916** | 3,018 | 2,587 |
| req/s | 2.17 | 2.13 | 3.36 | 3.09 |
| TTFT 均值 / p50 / p90 (s) | 113.3 / 117.2 / 175.8 | 219.8 / 213.3 / 294.1 | 37.6 | 91.6 / 87.7 / 134.7 |
| ITL 均值 / p50 / p90 (ms) | 24.2 / 24.0 / 30.4 | 23.2 / 22.9 / 28.5 | 44.2 | 79.6 / 77.4 / 99.1 |
| 客户端在途 | 296 | 522 | 258 | 489 |
| 错误 / 取消 | 1 / 0 | 0 / 0 | 1 / 1 | 0 / 2 |
| 每台 D 在跑 | 12.1 | 10.4 | 32.8 | 50.2 |
| D KV 均值（峰值） | 31%（79%） | 26%（70%） | 75% | 99%（99.9%） |
| D capacity / deferred（合计） | 0 / 6.1 | 0 / 5.8 | 0 / 126.7 | D 排队合计 287 |
| D 抢占 | 0 | 0 | 0 | 666 |
| P 排队合计（capacity / deferred） | 224.5（207.1 / 17.4） | 457.6（440.3 / 17.3） | 92.8 | 251.9 |
| P KV 均值（峰值） | 68%（98–100%） | 65%（96–99%） | — | — |
| P 抢占 | 27 | 22 | — | — |
| P prompt 复用（GPU + store） / 新算 | 93.1% / 6.9% | 92.2% / 7.8% | 94% / 6% | 91.5% / 8.5% |
| D 接受长度 / 每轮 | 2.34 / 54 ms | 2.34 / 51 ms | — | — |
| warmup | 247 条，1,914 s | 363 条，2,708 s | 1,746 s | 2,562 s |
| 5 min 窗口（最大偏离） | 1,903–2,301（11%） | 1,708–2,233（16.5%） | 2,782–3,252（7.8%） | 2,473–2,755（6.5%） |

- 原生 E8m 都是组 R（`burst45_r2_R`，128.59 等 8 台）的运行；p256 取自 `PLAN_agentx_64card_burst_p256_p384.md` §10.5，p384 当时还没进 §10.5，是我在本地用同一分析器算的（见各对表下方）。机器不同，比较时要注意。
- P 的 prompt 复用按原生分析的口径：P 引擎每 10 s 日志行里的计算 prompt tok/s（四个 P 合计 12,855）对比窗口内首 token 落在窗口里的请求输入（186,766 tok/s）。prefix-cache 查询计数器在 capacity 等待时每次重试都会重计，直接用会得到“store 70%”这种偏低的值。
- 吞吐 ≈ 4 × 12.1 ÷ 24.2 ms ≈ 2,000 tok/s（原生 4 × 32.8 ÷ 44.2 ms ≈ 2,970）：差距在“每对能同时 decode 多少个请求”，D 端的单步时间并不是限制。

各对（p256，窗口内）：

| 对 | 主机 A + B | 请求 | 会话 | P 排队（capacity） | P KV 均值 / 峰值 | D 在跑 | D KV 均值 / 峰值 | P 抢占 | 接受长度 |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| px | 26.15 + 25.88 | 910 | 218 | 71.3（67.3） | 63% / 98% | 9.8 | 26% / 59% | 7 | 2.32 |
| py | 25.181 + 131.87 | 926 | 214 | 75.0（70.8） | 66% / 98% | 12.8 | 32% / 69% | 8 | 2.35 |
| pe | 25.175 + 25.81 | 953 | 247 | 48.2（43.6） | 65% / 98% | 9.0 | 23% / 54% | 5 | 2.31 |
| pz | 128.37 + 128.166 | 1,118 | 283 | 30.0（25.4） | 78% / 100% | 16.9 | 44% / 79% | 7 | 2.35 |

路由 100% pair-locked（sticky 3,257 / new 274 / parent 376）。

各对（p384，窗口内）：

| 对 | 请求 | 会话 | P 排队（capacity） | P KV 均值 / 峰值 | D 在跑 | D KV 均值 / 峰值 | P 抢占 | 接受长度 |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| px | 901 | 291 | 129.4（124.9） | 63% / 98% | 8.7 | 21% / 62% | 2 | 2.34 |
| py | 899 | 292 | 124.9（120.9） | 63% / 99% | 10.4 | 27% / 58% | 8 | 2.33 |
| pe | 958 | 304 | 103.5（99.2） | 67% / 98% | 10.9 | 29% / 69% | 7 | 2.33 |
| pz | 1,084 | 306 | 99.7（95.2） | 67% / 96% | 11.6 | 29% / 70% | 5 | 2.36 |

路由 100% pair-locked（sticky 3,127 / new 484 / parent 231）。

原生 E8m p384 的数据当时还没进 plan 的 §10.5：从组 R 头节点 128.59 拷了 `runs12n/main_formal/burst45_r2_R/E8m_4p4d_b_p384`（本地 `/dockerdata/ppbubble_val/ctb/native_ref/`），在本地用 `analyze_12n.py --skip-seconds 900` 算的，5 min 窗口吞吐用同一个摊销函数补算。

## 3. 配置

| 项 | 内容 |
| --- | --- |
| 树 | `ctb_new2` = `ukv-mtp-c4a-tokbuf` 顶端 `024f79c2c0`（.py 聚合哈希 `3125c8af…`，8 台一致），ext `ext_ctb2` |
| mode env | `common_mtp_burst.env` = `common_mtp.env` + `UKV_TOKEN_BUFFER_SLOTS=256`（C4A 重排本来就在 `UKV_EXTRA_ENV`），`UKV_D_CAPTURE=128` |
| 布局 | 4 对，每对 P、D 各 PP2×TP4，stage k 在主机 k；前端代理 `ukv_pair_proxy.py --sticky-prefill --pair-decode` 把会话钉在一对上 |
| 对 | px 26.15 + 25.88、py 25.181 + 131.87、pe 25.175 + 25.81、pz 128.37 + 128.166；头节点 26.15（AIPerf + 前端代理） |
| Mooncake store | 每对一个，600 GB 池在 A 上，共 2.4 TB |
| AIPerf | `inferencex-agentx-mvp`，`--concurrency 256/384 --num-dataset-entries 256/384 --benchmark-duration 2700 --benchmark-grace-period 600 --random-seed 42 --burst-phase-starts`，与原生 `run_case_12n.py` 逐项相同 |
| 分析 | `/dockerdata/ppbubble_val/ctb/analyze_burst.py --skip-seconds 900`（窗口 = profiling 起点 + 900 s 到发送结束；吞吐把每个请求的输出摊到首 token..结束；TTFT / ITL / req/s 只算窗口内发出的请求；与 `analyze_12n.py` 同口径），`prefill_split.py` |

与 plan 的差别：

- **store 大小**：plan 的 1,800 GB 是原生单一 store（burst p384 峰值 1,580 GB）。Unified KV 每对独立一个 store，路由 pair-locked，每对只承担约 1/4 的会话；按 1,800 ÷ 4 = 450 GB 会让会话偏多的对（pz 比平均多约 17% 请求）先撞到 90% 淘汰水位，所以保持每对 600 GB（合计 2.4 TB ≥ 1,800 GB）。
- **D capture**：先试了 192（MTP plan 的本意；`common.env` 先导出 128，`common_mtp.env` 里的 `${UKV_D_CAPTURE:-192}` 实际不生效），D stage 1 在启动时显存不够（尾部采样图捕获与 peer fetch worker 初始化 OOM，三对失败），所以改回所有 MTP UKV 运行用过的 128。PP cadence 下每步只跑一个 phase batch，128 覆盖每步约 42 个请求，本次每台 D 在跑最多二十几个，没有超出。
- 新增到 harness：`run_pairs.py --burst`、把 RLIMIT_NOFILE 软限提到硬限（前端代理每个在途请求占 3 个 socket，p384 会超过 ssh 会话的 1024）、AIPerf “aborting run early” 判失败；`ukv_pair_proxy.py` 加 `keepalive_expiry=2.0`（8 台，旧版 `.pre_keepalive`）。这三项都来自原生 burst plan §4 的修正。

## 4. 异常

- **P 的 C4A 重排失败 1 次（p256，pe，13:35:40）**：请求 `chatcmpl-e58c626e…` 在 `finalize_partial_warm_pages` 抛 `KeyError: missing warm candidates`（全部 C4A 层），调度器 fail closed、请求返回 500，引擎继续服务——就是 p128 报告 §4 里那一次的同一问题（那次没开 MTP），与本次改动无关，但还没修。前端代理的 7 行错误、`pull` 日志检查里 pe 的 `prefill.log=8/1` 都是这一次。
- p384：0 错误、0 取消，四对的 P / D 日志在关停前都没有 Traceback（`pull_burst.sh` 全部 0/0）。
- **第一次 p256 启动作废**（`ukvb_p256_cap192_failed`）：即上面的 capture 192 OOM，未进 warmup。
- 128.166 上有别人留下的一个 Mooncake store（127.0.0.1:50051/50052，约 64 GB 内存）和一个空闲的 MPS 守护进程（同样用 `/tmp/ukv-mps/pipe`），无 vLLM、GPU 空闲。该机只作 B，store 端口不冲突、未动；MPS 守护进程按 harness 的正常流程在 B 上被重启。

## 5. 复现

```bash
# 本地：树与脚本已在 8 台；p256 → p384，每档前等 GPU 空闲、A 上无本栈 store、MemAvailable ≥ 900 GiB
cd /dockerdata/ppbubble_val/ctb/remote && CASES="256 384" bash burst_driver.sh
bash pull_burst.sh ukvb_p256 && bash pull_burst.sh ukvb_p384          # → runs/<TAG>/summary.json
/dockerdata/vllm-unified-memory-pool/.venv/bin/python ../prefill_split.py runs/ukvb_p256
```

数据：头节点 26.15 `runs4p4d/ukvb_p256|384/`、各对 A 机 `runs4p4d/<TAG>/pair_<名>/`；本地 `/dockerdata/ppbubble_val/ctb/remote/runs/ukvb_p256|384/`。
