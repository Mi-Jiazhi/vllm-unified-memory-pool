# DeepSeek-V4-Pro Non-UKV E8m：1M 完整 AgentX、图池修复与水位保护压测总结

更新日期：2026-11-19。全部时间为北京时间（UTC+8）。

## 1. 核心结论

长上下文服务的稳定性同时取决于容量准入和动态图资源生命周期：限制过度准入可减少 KV 耗尽后的抢占、重算及执行路径变化；CUDA Graph 的显存池则必须在图淘汰后正确退役和重建。两者分别解决负载控制与代码正确性问题，不能互相替代。

本实验在原 Non-UKV E8m 4P4D 配置上启用模型原生 1M 上下文和完整 AgentX 数据集，先跑无修复 P320，再加入 **graph pool 生命周期修复 + D `--watermark 0.08`**，依次完成 P128、P256、P320：

- **三轮双修复实验均完成，客户端、编排与分析退出码均为 0；错误和取消请求均为 0。**
- **四台 D 的全采样周期累计抢占均为 0**；P256/P320 的 D KV 峰值约 92.1%，P128 峰值最高 82.64%。
- 未发现双修复实验中的 layout graph 捕获失败、allocator/RNG 崩溃或引擎致命异常；保留主 CUDA Graph、layout graph、V1 Runner、MTP k=2，不以禁图换稳定性。
- **P256 是当前测试点中更好的吞吐—延迟折中**：后半窗口吞吐 3,864.49 tok/s。提升至 P320 后吞吐基本持平，但 TTFT 平均由 42.48 s 增至 72.97 s，P 侧累计抢占由 9 次增至 57 次。
- P256/P320 的成功请求包含约 951K 输入，验证了实际超过 256K 的长上下文执行；没有证明精确 1,048,576-token 极限请求的完整生成能力。

本报告基于实际实验树 `hg15` 的独立修复副本及远端归档，不是当前工作区其他分支的整模型实测。

## 2. 实验配置与数据集

### 2.1 锁定的公共配置

| 项目 | 配置 |
| :--- | :--- |
| 模型 | DeepSeek-V4-Pro，原生 `max_position_embeddings=1048576`，YaRN factor=16 |
| 服务端 / 客户端上下文 | `--max-model-len 1048576` / `--max-context-length 1048576` |
| 集群 | GROUP_S，8 台 H20-3e，每台 8 卡，共 64 卡；头节点 `28.12.27.89` |
| 拓扑 | E8m，4P4D；每实例 PP2×TP4，每对主机 GPU 0–3 为 P，GPU 4–7 为 D |
| 引擎 | `hg15` + `hg15_ext`，`UNIFIED_KV=0`，conserve pool / peer fetch 关闭 |
| P→D | NIXL Pull；P/D 保留原 MooncakeStoreConnector 配置 |
| Store | 4 个池主各 450 GB，共 1800 GB；每池 8 张 RoCE 网卡 |
| Runner / 投机 | V1 Runner，MTP k=2，probabilistic |
| MoE | P/D Humming W4A8 Indexed GEMM，EP=0 |
| 显存比例 | P/D 均 `gpu_memory_utilization=0.90` |
| P 调度 | `max_num_batched_tokens=8192`，`max_num_seqs=128`，`--enforce-eager` |
| D 调度 | `max_num_batched_tokens=2048`，`max_num_seqs=256` |
| D 主图 | `FULL_AND_PIECEWISE`；桶 `[3,6,12,24,36,48,72,96,120,144,168,192,240,288]` |
| 前缀保留 | retention=2048 |
| 客户端 | AIPerf `inferencex-agentx-mvp`，seed=42，`--burst-phase-starts` |
| 时长 | warmup 不计入正式窗口；正式发压 1800 s，grace 配置 600 s |

双修复三轮只改变客户端并发 P128/P256/P320，保持数据源、种子、服务配置和图池补丁不变。完整语料相同，但时间受限重放的实际请求集合及长度分布并不完全相同。

### 2.2 完整数据集校验

来源：<https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126>。

| 项目 | 校验结果 |
| :--- | :--- |
| 固定 revision | `23f152f6f0f9399a85901b89a6458def0ef16729` |
| `traces.jsonl` 大小 | 1,847,151,435 bytes |
| `traces.jsonl` SHA256 | `29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276` |
| traces | 393 |
| 主代理 / 子代理内部请求 | 56,798 / 42,029 |
| 总模型请求 | 98,827 |
| 输入 / 输出 tokens | 21,635,381,376 / 106,474,498 |
| 实际最大 recorded input | 989,824 tokens |
| 实际最大 recorded input + output | 996,579 tokens |
| recorded input >256K 的请求 | 29,665 |
| recorded peak >256K 的 traces | 173 |
| recorded peak >1M 的 traces | 0 |

已下载并核验仓库全部官方文件的大小和哈希。客户端显式使用 `--num-dataset-entries 393`，与并发解耦，不再只加载并发数对应的语料前缀；已观察到 393/393 eligible traces 加载。

**完整加载不等于完整重放 98,827 个请求。**每轮受 1800 s 发压窗口和会话推进速度限制。数据集 `in` 为 KV-cache 块计数口径，不等于服务端实际 tokenizer 计数，不能将 recorded 长度直接替代成功请求的服务端输入长度。

## 3. 原始 1M P320 故障与修复

### 3.1 原始 1M P320：容量启动通过，但运行中崩溃

原 `hg15` 在 PP2×TP4、u90、1M 下已有 P 日志逻辑容量最小约 3,519,946 tokens，D 约 5,806,306 tokens，成功通过启动容量校验。本次没有复现 PR #53592 中 P 仅 584,918 tokens 而拒绝 1M 启动的问题。日志逻辑容量为该缓存布局与最大长度下的派生值，不是固定不变的物理 token 槽数。

原始 1M P320 正式压测于 14:55:39 开始，`d3` 于 15:09:13（约 t0+814 s）崩溃：

1. PP1 indexer decode 的 `LayoutGraphCache.capture_begin` 报 allocator `use_count > 0 INTERNAL ASSERT FAILED`。
2. 原异常分支禁用缓存并 eager 重跑。
3. 同一 worker 随后在 MTP bonus-token 的 `random_sample → q.exponential_()` 报 `Offset increment outside graph capture encountered unexpectedly.`。

崩溃上下文的调度记录包含 9×3 tokens 加 1×2021 tokens，共 2048 tokens。它既不是均匀 MTP decode 批次，也超过最大捕获桶 288；按 dispatcher 规则会选择主模型 eager。小 decode 子批次仍满足 indexer 的 layout graph 条件。

日志没有直接记录故障执行步的 runtime graph mode；在存在异步流水执行的情况下，上述调度 dump 也不应被当成对首个失败 kernel 的完整逐步追踪。故障前高 KV 水位和累计抢占提供了重算来源机制，但没有该 2021-token 请求的完整历史来证明其唯一来源。

### 3.2 修复 A：保留图加速，修正共享池生命周期

Pool token 本身不持有 allocator pool。最后一张图被 LRU 淘汰后继续复用旧 token，会在重新捕获时失败。

修复 `vllm/compilation/layout_graph.py`：

- 按设备维护共享 pool 和存活图的弱引用集合。
- 仍有图持有 pool 时继续共享，不改成每图独立池。
- 最后存活图释放后，下次捕获更新 pool handle。
- 捕获失败传播首个异常，不再吞错后继续可能已损坏的 RNG 路径；清理失败不覆盖原始 body 异常。
- 保留 LRU、共享 capture stream、图 replay、`keep_graphs` / `before_replay`。

部署文件 SHA256：`0d4dec892f415c8575e146fb1d2d758e3cb4f8669071fc467d55ad83b6f5fc3d`。

验证证据：原版在单卡淘汰/清缓存/重捕获测试中复现 allocator 断言及后续 RNG 异常；修复后 20 项测试通过，并在八台实验机器的原解释器环境中通过真实 CUDA 部署校验。Ruff、格式和 diff 检查通过。

稳定小图微基准原版 5.658 μs、修复版 5.833 μs；它不是完整模型吞吐或动态图抖动的性能评估。修复之前保存的 `graph_pool_fix/validation.json` 是当时“尚未部署”的历史快照，后续部署以各轮 `launch.json` 和八机 `verify2_*.log` 为准。

### 3.3 修复 B：D 侧 `--watermark 0.08`

在等待/抢占后恢复请求的准入阶段，要求本次所需 blocks、其他 reservation 和 watermark 余量不超过可分配 blocks。`0.08` 按配置总 KV block 数计算，P 保持默认 `0.0`；完整输入长度准入 `--scheduler-reserve-full-isl` 保持开启。

这不是持续保留 8% 物理显存，也不是禁止抢占：RUNNING 请求继续增长可以消费余量。第一批进展及在途加载的语义也不能简化成全局硬水位。P256/P320 实测 D 峰值约 92.1%，属于这两次运行的观察值，不是任意负载下的硬保证。

### 3.4 Non-UKV 与图执行边界

- Non-UKV 均匀 FULL decode 捕获时，indexer 在主图内；正常主图 replay 不重新执行局部 layout 捕获。
- PIECEWISE/eager、混合或重算路径中的 indexer decode 可以使用 layout graph；其启用条件没有 UKV-only 限制。
- MTP drafter 本身也不能一概当作 FULL 主 decode 图。

因此本次没有增加 UKV-only gating，没有关闭 layout graph，也没有强迫不匹配的混合批次走 FULL。**正常回退不是 bug，失效 pool 被复用才是修复对象。**

## 4. 运行时间线

| 实验 | warmup 开始 | 正式发压窗口 | 排空阶段结束 | 拆机完成 |
| :--- | :--- | :--- | :--- | :--- |
| 原始 1M P320 | 11-18 14:09:33 | 14:55:39–15:25:39 | 15:35:49 | 15:38:27 |
| 双修复 P128 | 11-18 16:52:13 | 17:12:48–17:42:48 | 17:52:48 | 17:53:30 |
| 双修复 P256 | 11-18 18:56:14 | 19:33:00–20:03:00 | 20:13:00 | 20:14:03 |
| 双修复 P320 | 11-18 22:27:57 | 23:24:28–23:54:28 | 11-19 00:04:28 | 00:05:16 |

原始 1M P320 的实际统计窗口约 2410 s；双修复三轮约 2400 s。AIPerf 的 grace timeout 标记不等价于取消：双修复三轮最后取消数均为 0。

原始实验因隔离目录漏部署 `kv_sampler.py`，部分 warmup 遥测缺失；14:30 恢复，正式窗口已覆盖。后续三轮已补齐依赖。下文抢占和 KV 峰值使用所有已采集样本，包含 warmup、发压与排空，不单独冒充纯 profiling 计数。

## 5. 结果对比

### 5.1 请求与输出吞吐

| 指标 | 原始 1M P320 | 双修复 P128 | 双修复 P256 | 双修复 P320 |
| :--- | ---: | ---: | ---: | ---: |
| 正式阶段发送请求 | 3,986 | 5,598 | 6,083 | 5,939 |
| 成功请求 | 2,625 | 5,598 | 6,083 | 5,939 |
| 错误记录 | 1,147 | 0 | 0 | 0 |
| 取消请求 | 214 | 0 | 0 | 0 |
| 全窗口输出吞吐，含排空（tok/s） | 1,145.82 | 2,310.96 | 2,598.97 | 2,611.57 |
| `[300,1800)` 输出吞吐（tok/s） | 1,431.47 | 3,125.50 | 3,636.09 | 3,548.43 |
| `[900,1800)` 输出吞吐（tok/s） | 894.83 | 3,067.29 | 3,864.49 | 3,850.15 |

原始实验的 `final_request_errors=1103` 是客户端阶段内部计数，成功/错误导出记录为 2625/1147；本表使用 `success_records/error_records` 和最终 export 的口径，不将两种 errors 混用。原始实验的 completed=3772 包含错误记录，不能称为 3772 个成功请求。

### 5.2 成功请求延迟

| 指标 | 原始 1M P320 | 双修复 P128 | 双修复 P256 | 双修复 P320 |
| :--- | ---: | ---: | ---: | ---: |
| TTFT 平均（s） | 109.58 | 8.47 | 42.48 | 72.97 |
| TTFT p50（s） | 69.80 | 3.58 | 23.65 | 51.00 |
| TTFT p99（s） | 556.07 | 117.08 | 368.94 | 481.31 |
| ITL 平均（ms） | 23.76 | 27.49 | 35.72 | 35.06 |
| ITL p99（ms） | 50.08 | 43.89 | 60.70 | 51.76 |
| E2E 平均（s） | 134.86 | 34.53 | 76.43 | 107.56 |
| E2E p50（s） | 89.10 | 18.27 | 46.30 | 73.93 |
| E2E p99（s） | 648.37 | 244.11 | 505.53 | 610.03 |

错误请求未进入成功请求延迟分布。原始故障窗口的 ITL 均值较小不能解读为更好：失败、不同完成请求集合及较低有效 decode 负载会改变统计人群。

### 5.3 成功请求长度

| 指标（tokens） | 原始 1M P320 | 双修复 P128 | 双修复 P256 | 双修复 P320 |
| :--- | ---: | ---: | ---: | ---: |
| 输入均值 | 141,324.34 | 106,110.46 | 121,592.84 | 125,703.92 |
| 输入 p99 | 703,672.56 | 666,837.02 | 683,210.48 | 669,421.26 |
| 输入最大值 | 950,813 | 807,478 | 950,814 | 950,811 |
| 输出均值 | 1,083.34 | 990.77 | 1,025.41 | 1,055.36 |

### 5.4 抢占与 D KV 峰值

以下值为所有采样期间的计数器最大值与占用峰值，不使用结束后实例消失时的零值替代。

| 指标 | 原始 1M P320 | 双修复 P128 | 双修复 P256 | 双修复 P320 |
| :--- | :--- | :--- | :--- | :--- |
| P 抢占：p0/p1/p2/p3 | 12 / 1 / 13 / 2 | 1 / 0 / 0 / 0 | 2 / 1 / 1 / 5 | 16 / 18 / 13 / 10 |
| P 抢占合计 | 28 | 1 | 9 | 57 |
| D 抢占：d0/d1/d2/d3 | 0 / 102 / 0 / 70 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| D KV 峰值：d0/d1/d2/d3 | 99.81% / 99.99% / 99.66% / 100.00% | 73.14% / 75.27% / 70.30% / 82.64% | 92.07% / 92.12% / 92.12% / 92.10% | 92.11% / 92.06% / 92.09% / 92.08% |
| Graph/allocator/RNG 相关致命故障 | d1、d3 先后崩溃 | 未发现 | 未发现 | 未发现 |

**零 D 抢占不等于整个系统零抢占。**P 未启用 watermark；P320 中 P 抢占明显增加，是后续应关注的容量和排队现象。完整原始日志确认 d1、d3 均发生 RNG offset 致命异常，不能仅依据早期 allocator 警告判断 d1 仍存活。

## 6. 指标口径与结论边界

1. 全窗口输出吞吐使用 `profile_export_aiperf.json` 的 `output_token_throughput.avg`，分母包含正式阶段和排空，不含 warmup。
2. 固定窗口由 `analyze_gate2_matrix.py` 重算：按每个记录的 TTFT 推导生成区间，将输出 tokens 按生成区间与窗口的重叠时长摊分。它不是逐 token 时间戳直接计数，应称为窗口估算吞吐。
3. 原始 1M P320 先后损失 d1、d3 两台 D，不能代表稳定 4D 的无修复性能；双修复 P320 相比它全窗口吞吐约 2.28 倍，但没有独立 watermark-only / graphfix-only 消融，不能分别归因增益。
4. 双修复 P128→P256 后半窗口吞吐约增加 26.0%；P256→P320 后半窗口约下降 0.4%，全窗口仅增加约 0.5%，而 TTFT 平均约增加 71.8%。这是单次运行比较，没有重复试验或置信区间。
5. 三轮完整语料、种子和时长相同，但并发决定会话进度，成功请求长度分布有差异；比较不是完全相同逐请求序列的配对试验。
6. P256/P320 的水位附近占用且零 D 抢占与准入保护预期一致，但不能保证任意时长、任意输出分布下零抢占。P128 KV 峰值未达到水位边界，单靠该轮不能验证水位在满载下的效果。
7. 没有从本轮日志统计主模型 FULL/PIECEWISE/NONE 的逐步占比，也没有量化 layout graph 在整模型中的独立贡献；不能把所有性能变化归因于图命中率。
8. 早期出现的 NIXL expired/unrecognized KV 日志属于另一个诊断项；零客户端错误并不自动证明这类日志全部消失。本报告不宣称它已被图池修复解决，也不评估生成内容的语义正确性。
9. 原 256K 实验使用筛选数据集且发生 d1 崩溃；不作为隔离“仅上下文长度变化”的对照。其细节见原复现文档。

## 7. 建议

- **默认性能测试点优先 P256**：当前三个测试点中，P320 没有带来明显吞吐增益，却增加 TTFT、E2E 和 P 抢占。
- 延迟优先可选 P128：在本次语料下 TTFT 明显更低，代价是后半窗口吞吐较低。
- 保留图池生命周期修复及 D watermark=0.08，不需要为本次稳定性禁用主图、局部图或 MTP。
- 后续优化先拆分 P/D 排队、P 容量与抢占、D 水位 waiting、Store lookup 阻塞等指标，再决定是否尝试 P 水位或改变布局；本次没有执行这些额外变更。
- 若需量化两个修复各自贡献，增加独立消融和重复试验，并采集 runtime graph mode；本报告不替代这些验证。

## 8. 归档与复现入口

### 8.1 原实验与本地补丁

- 原 256K 复现：[REPRO_nonukv_e8m_8nic_p320_20261118.md](REPRO_nonukv_e8m_8nic_p320_20261118.md)。
- 完整数据校验：`nonukv_e8m_1m_full_p320_20261118/dataset/validation.json`。
- 图池补丁：`nonukv_e8m_1m_full_p320_20261118/graph_pool_fix/hg15_layout_graph.patch`。
- 当前工作区修复：`vllm/compilation/layout_graph.py`；回归：`tests/compile/test_layout_graph.py`。
- 三轮本地启动记录：`pd_dsv4_run/nonukv_e8m_1m_full_wm08_graphfix_p{128,256,320}_20261118/launch.json`。

### 8.2 远端资产

头节点 `28.12.27.89`，SSH 端口 36022。

运行根：`/dockerdata/ukv3m/agentx_repro/runs12n/`。

| 实验 | 运行目录 | case 目录 |
| :--- | :--- | :--- |
| 原始 1M P320 | `nonukv_e8m_1m_full_p320_20261118` | `hg15_nonukv_4p4d_E8m_8nic_1m_full_p320` |
| 双修复 P128 | `nonukv_e8m_1m_full_wm08_graphfix_p128_20261118` | `hg15_graphfix_nonukv_4p4d_E8m_8nic_1m_full_wm08_p128` |
| 双修复 P256 | `nonukv_e8m_1m_full_wm08_graphfix_p256_20261118` | `hg15_graphfix_nonukv_4p4d_E8m_8nic_1m_full_wm08_p256` |
| 双修复 P320 | `nonukv_e8m_1m_full_wm08_graphfix_p320_20261118` | `hg15_graphfix_nonukv_4p4d_E8m_8nic_1m_full_wm08_p320` |

每个 case 保留 `status.json`、`client.log`、`perf_out/aiperf/profile_export_aiperf.json`、`profile_export.jsonl`、`metrics.jsonl`、`parts/*_r{0,1}.log`、代理和交接日志。

P320 运行目录中的 `matrix_E8m_1m_graphfix_wm08_p320_vs_p256_and_original_p320.json` 汇总 P320/P256/原始 P320；P256 目录中的 `matrix_E8m_1m_graphfix_wm08_p256_vs_p128.json` 汇总 P256/P128。

执行根：`/dockerdata/ukv3m/agentx_repro/experiments/nonukv_e8m_1m_full_wm08_graphfix_p{128,256,320}_20261118/`。

入口分别为同目录 `scripts12n/run_nonukv_e8m_1m_full_wm08_graphfix_p{128,256,320}.sh`。**已存在运行目录时脚本会拒绝重跑**；重新实验应使用新的执行/结果目录，不能删除历史目录来绕过保护。

P128 在八机保存独立修复树；P256/P320 的 `tree` 和解释器链接复用 P128 资源。归档搬迁应保留链接目标，不能认为每轮执行目录都是完全自包含副本。原 `hg15` 快照未修改。三轮任务均已结束，自动监控已暂停。
