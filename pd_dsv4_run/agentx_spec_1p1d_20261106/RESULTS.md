# AgentX 1P1D：DSpark k=7 / DSpark k=3 / MTP k=2（均 + Humming W4A8）的收益（2026-11-06/07）

DeepSeek-V4-Pro b5968e91（DSpark 组用拼上 DSpark 草稿模块的同一检查点），vLLM cc1d020 + 修正 ①–⑨
（`/dockerdata/vllm_main_ab`，⑦–⑨ 见下），全部实例 Model Runner V2。每组 1P1D：单机 TP8 P（Marlin、eager、
前缀缓存 + MooncakeStore 二级缓存、retention 2048）→ MooncakeConnector → 单机 TP8 D（无前缀缓存、
`--max-num-batched-tokens 2048`、FULL_DECODE_ONLY）。投机解码 `draft_sample_method=probabilistic`，
P 与 D 用同一投机配置（草稿层带 KV）。D 的 Humming 为 W4A8 + indexed GEMM。

负载：AIPerf `inferencex-agentx-mvp`，thinking=high（代理注入），32 并发，发送窗口 900 s + grace 600 s，
`--burst-phase-starts`（warmup 与 profiling 的首批请求同时发出），seed 42。三组实验同时跑在三对机器上，
随后同三对机器跑基线（两对 Humming-only 互为重复，一对 Marlin-only）。每个配置只跑一次。

| 组 | P → D | 投机 | D MoE |
| --- | --- | --- | --- |
| g1_dspark7_hum | 26.15 → 25.88 | DSpark k=7 | Humming W4A8 |
| g2_dspark3_hum | 131.87 → 25.175 | DSpark k=3 | Humming W4A8 |
| g3_mtp2_hum | 25.81 → 128.37 | MTP k=2（vLLM recipe 对 V4-Pro 的取值） | Humming W4A8 |
| b1_hum / b2_hum | 25.81 → 128.37 / 26.15 → 25.88 | 无 | Humming W4A8 |
| b3_marlin | 131.87 → 25.175 | 无 | Marlin |

## 结果（AIPerf 窗口 = 发送窗口 + grace）

| 组 | 输出 tok/s | 完成请求 | TTFT 均值 s | ITL（按 token 加权）ms | 单用户解码 tok/s | D 在跑均值 | 接受长度 | 各位置接受率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| b1 Humming | 271.3 | 389 | 47.4 | 26.4 | 39.7 | 7.2 | — | — |
| b2 Humming（重复） | 274.6 | 407 | 45.3 | 26.2 | 38.3 | 7.2 | — | — |
| b3 Marlin | 254.0 | 399 | 41.5 | 33.9 | 29.4 | 8.6 | — | — |
| DSpark k=7 + Humming | 246.4 | 344 | 60.2 | 24.4 | 42.6 | 6.0 | 2.69 | 0.63 0.41 0.26 0.17 0.11 0.07 0.04 |
| DSpark k=3 + Humming | 265.9 | 380 | 58.2 | 15.1 | 70.0 | 4.0 | 2.40 | 0.65 0.44 0.31 |
| MTP k=2 + Humming | 275.7 | 386 | 57.6 | 14.2 | 67.7 | 3.9 | 2.21 | 0.80 0.41 |

相对 Humming-only（b1、b2 均值）：

| 组 | 系统输出吞吐 | 单用户解码速度（ITL） | TTFT | 请求端到端时延 |
| --- | ---: | ---: | ---: | ---: |
| DSpark k=7 | 0.90× | 1.08× | +30% | +18% |
| DSpark k=3 | 0.97× | 1.74× | +26% | +1% |
| MTP k=2 | 1.01× | 1.85× | +24% | −1% |
| （Marlin 相对 Humming） | 0.93× | 0.78× | −10% | +1% |

两个 Humming 基线在不同机器对上：吞吐差 1.2%，ITL 差 0.8%，请求数差 4.6%。

D 的单步（一轮验证）时间与在跑请求数（10 s 窗口，按在跑数分档）：

| 组 | 1–2 | 2–4 | 4–6 | 6–9 | 9–13 | 13–20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Humming（b1） | 14 ms | 17 ms | 21 ms | 23 ms | 28 ms | 29 ms |
| DSpark k=7 | 31 ms | 64 ms | 47 ms | 58 ms | 68 ms | 82 ms |
| DSpark k=3 | 20 ms | 27 ms | 33 ms | 39 ms | 42 ms | 51 ms |
| MTP k=2 | 18 ms | 24 ms | 29 ms | 33 ms | 38 ms | 41 ms |

折成每 token 成本（单步 ÷ 接受长度），在跑 6–9 时 Humming 23 ms、MTP 14.9、DSpark k=3 16.3、DSpark k=7 21.6；
在跑 13–20 时 Humming 29.5、MTP 18.6、DSpark k=3 21.3、DSpark k=7 30.5（已不如不开）。

KV 容量（日志值）：P 无投机 870,403 / MTP 768,317 / DSpark 571,950 token；D Humming 2,723,700 /
MTP 2,508,301 / DSpark 2,082,726 token。P 的 GPU 前缀命中：无投机 12–17%，MTP 2%，DSpark 1%
（store 命中三者都约 90%）。

## 结论

1. 这个 1P1D AgentX 场景被 P 限制：TTFT 41–60 s，P 平均排队 8–12 个、峰值约 30，D 平均只跑 4–9 个请求、
   KV 均值 45–56%。投机解码只作用于 D，所以系统吞吐三组都没有提高（0.90–1.01×）。
2. 收益体现在单用户解码速度：MTP k=2 1.85×、DSpark k=3 1.74×、DSpark k=7 只有 1.08×。
3. DSpark k=7 在 AgentX 上不划算：接受长度 2.69（草稿接受率 24%），每轮要验证 8 个 token，D 单步随 batch
   涨得很快，在跑 13 个以上时每 token 成本已高于不开投机；草稿模块还让 D 的 KV 少 24%（本组 D 有 4 次抢占）。
   系统吞吐 0.90×，请求端到端时延 +18%。
4. DSpark k=3 与 MTP k=2 接近，MTP 略好：MTP 首位接受率 0.80（DSpark 0.65），草稿只有一层、单步更便宜，
   D KV 只少 8%（DSpark 少 24%）。k=3 前三位的接受率（0.65/0.44/0.31）不低于 k=7 的前三位（0.63/0.41/0.26），
   本次未见块长低于检查点 `dspark_block_size=5` 带来的接受率损失。
5. 投机解码让 P 变慢：P 必须跑同一草稿模型（草稿层带 KV），P 的 KV 少 12%（MTP）/34%（DSpark），
   GPU 前缀命中从 12–17% 掉到 1–2%，更多回合要从 store 读或重算，TTFT 增加 11–14 s（+24–30%）。
   在 P 受限的配比下，这部分代价抵消了 D 侧的收益。
6. Humming W4A8（indexed）相对 Marlin：单用户解码 1.29×、系统吞吐 1.07×，与阶梯测试一致。

## 本轮对 vLLM 树的修正（`apply_tree_fixes.py`，六台机器均已应用）

- ⑦ `Scheduler._update_from_kv_xfer_finished`：KV 传输完成时请求已不在调度器中，记日志跳过，
  不再 `assert` 打挂 EngineCore（上一轮 AgentX 首个请求就触发过）。
- ⑧ `DSparkDeepseekV4ForCausalLM.draft_id_to_target_id = None`（上游同款）：否则
  `draft_sample_method=probabilistic` 启动即 `AttributeError`。
- ⑨ `VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1`（`start_spec.sh` 在 P 有投机且开 store 时自动设置）：
  MooncakeStore 协调器不把任何 KV 组当 EAGLE 组。原因：MTP/DSpark 的草稿层并入一个滑窗组并被标为 EAGLE 组，
  store 的命中搜索对它先弹掉末块，候选长度离开 retention 检查点，而其它滑窗组只在检查点存了窗口，
  搜索收敛到 0——开投机时 store 一次也不命中（38,001 token 的 prompt 重置 GPU 前缀缓存后命中 0；
  不开投机命中 37,888）。修正后 MTP / DSpark k=3 / k=7 均命中 37,888。代价：命中边界上草稿层 KV 可能有一个位置是旧的，
  只影响接受率。第一次三组实验就因此全部 P 受限（store 命中 0%、D 几乎空转）而作废，现场保留在各 P 主机
  `runs/*.nostorehit/`。

## 口径与局限

- 每个配置一次；三组与三个基线分两批跑，两个 Humming 基线互为重复（差异见上）。
- 32 并发下 P 是瓶颈，D 侧的吞吐收益被掩盖；要看 D 受限时的系统收益，需要更多 P（如 2P1D）或更低并发。
- `--burst-phase-starts` 让 profiling 开头所有车道同时到 P，开头几分钟排队更重；稳态窗口
  （P 排队清空后）只在 Humming b2 与 DSpark k=7 出现过，其余组整个窗口 P 都在排队。
- probabilistic 草稿采样（vLLM recipe 推荐）与上一轮测接受率时的 greedy 不同；k=7 本次接受长度 2.69，
  上一轮 greedy、16 并发为 2.99。
- MTP 只测了 k=2；DSpark 没有自适应验证（cc1d020 无此功能）。

## 复现

文件：`start_spec.sh`（P/D 启动，SPEC_METHOD / SPEC_K / D_MOE_BACKEND / P_STORE / RETENTION / RUNNER_V2）、
`run_spec_case.py`（一对 1P1D 的一个 case，跑在 P 主机）、`launch_case.sh`（从工作区远程启动）、
`store_spec.sh`（每对一个 Mooncake store，端口可配）、`kv_sampler_spec.py`（1 Hz 采样，含投机计数器）、
`apply_tree_fixes.py`（⑦–⑨）、`store_hit_test.py`（store 命中自检）、`analyze_spec.py` / `step_time.py`（汇总）、
`pull_case.sh`（拉回 `data/`）。

```bash
bash launch_case.sh g1_dspark7_hum_p32 28.12.26.15 28.12.25.88 dspark 32 SPEC_METHOD=dspark SPEC_K=7
P_PORT=8101 bash launch_case.sh g2_dspark3_hum_p32 28.12.131.87 28.12.25.175 dspark 32 SPEC_METHOD=dspark SPEC_K=3
bash launch_case.sh g3_mtp2_hum_p32 28.12.25.81 28.12.128.37 base 32 SPEC_METHOD=mtp SPEC_K=2 STORE_MASTER_PORT=50151 STORE_POOL_PORT=50152
bash launch_case.sh b2_hum_p32 28.12.26.15 28.12.25.88 base 32 SPEC_METHOD=none
P_PORT=8101 bash launch_case.sh b3_marlin_p32 28.12.131.87 28.12.25.175 base 32 SPEC_METHOD=none D_MOE_BACKEND=marlin
python3 analyze_spec.py data && python3 step_time.py data b1_hum_p32 g1_dspark7_hum_p32 g2_dspark3_hum_p32 g3_mtp2_hum_p32
```

131.87 的 8100 被容器自带的 code-server 占用（P 用 8101）；25.81 的 50051 被一个出站连接占用（store 用 50151/50152）。
数据：`data/<case>/`（AIPerf 导出、1 Hz 采样、P/D 日志 gz）、`data/summary.json`。
