# Unified KV 无 MTP，PP2×TP4 4P4D，64 卡 AgentX p128 正式压测（2026-11-07）

替代 `PLAN_ukv_mtp_4p4d_p128_20261107.md` 的 MTP 档：同一树（`ppbmtp2`）、同一 4 对机器、同一 D（Humming W4A8 indexed + N1 + N2），只去掉 P、D 的 `--speculative-config`，以便单独看 MTP 关掉的那些 Unified KV 优化。运行 `nomtp4p4d_p128_11072239`。

## 1. 结论

窗口内输出 **1,488.3 tok/s**，TTFT 均值 15.5 s，ITL 均值 35.3 ms，完成 2,952，取消 0，错误 2（见 §4）。

- 对原生 E8（同布局，无 MTP，Marlin D）：吞吐 ×1.12，ITL −30%，TTFT ×2.6。
- 对原生 E8m（MTP k=2 + Humming D）：吞吐 0.79，ITL ×1.28，TTFT ×2.1。
- 每台 D 在跑 12.8 与 E8m 的 12.7 相同，差距几乎全在 ITL（35.3 vs 27.5 ms）。吞吐 ≈ 4 × 12.8 ÷ 35.3 ms ≈ 1,450 tok/s。
- TTFT 偏高来自 P：4 个 P 合计排队 11.6（E8m 4.3）。P 的 prompt 来源 GPU 2% / store 90%（原生 E8m 为 GPU 87% / store 7%），守恒池下 P 的前缀缓存很小，命中基本走 store。

## 2. 主表

| 指标 | 本次（UKV 无 MTP） | 原生 E8（无 MTP，Marlin D） | 原生 E8m（MTP + Humming D） |
| --- | ---: | ---: | ---: |
| 窗口内输出 tok/s | **1,488.3** | 1,331.4 | 1,879.7 |
| AIPerf 输出 tok/s | 1,169.9 | — | — |
| TTFT 均值 / p50 / p90 | 15.5 / 12.0 / 30.6 s | 5.9 s | 7.3 s |
| ITL 均值 / p50 / p90 | 35.3 / 34.9 / 42.7 ms | 50.1 ms | 27.5 ms |
| 完成 / 取消 / 错误 | 2,952 / 0 / 2 | 2,586 | 3,762 |
| 每台 D 在跑 / D KV 均值（最大） / D 抢占 / D GPU | 12.8 / 24%（56%） / 0 / 96% | — | 12.7 / 19% / 0 / 99% |
| P 在跑合计 / P 排队合计 / P KV 均值 | 5.6 / 11.6 / 39% | — | — / 4.3 / — |
| P 的 prompt 来源 GPU / store | 2.2% / 89.6% | — | 87% / 7% |
| warmup | 131 条，2,659 s | — | — |

输入 token 均值 79,968（p50 67,791，p90 166,259），输出 token 均值 952（p50 352）。

各对（窗口内，请求数为前端代理按 `prefill_index` 计）：

| 对 | 请求 | 会话 | D 在跑 | D KV | P 排队 | P GPU / store 命中 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| pa | 766 | 186 | 10.3 | 16% | 1.7 | 2.3% / 89.7% |
| pc | 632 | 107 | 14.3 | 27% | 1.3 | 1.4% / 92.0% |
| pd | 783 | 106 | 12.9 | 25% | 3.1 | 2.3% / 89.5% |
| pe | 771 | 116 | 13.7 | 28% | 5.4 | 2.5% / 87.5% |

路由 100% pair-locked（sticky 2,533 / new 141 / parent 278）。

## 3. 关掉 MTP 后各项 Unified KV 优化的状态

启动前核对代码门控与渲染出的 P/D 参数，READY 后在 4 对的日志里逐项核验：

| 优化 | 无 MTP 时 | 证据 |
| --- | --- | --- |
| D 的 token 级 miss 缓冲 | 开（256 槽） | `common_nomtp.env` 不再置空 `UKV_TOKEN_BUFFER_SLOTS`，沿用 `common.env` 的 256；每对 8/8 个 D worker 打出 `Unified KV token buffer: 256 slots` |
| P 的 C4A 重排 | 开 | 每对 3 行 `producer C4A permutation is enabled`，0 行 `has no effect`；窗口内每个 P 重排约 700–770 个请求、交换 900 万–1,200 万槽位 |
| D 的稳态 decode 路径（rows-stable 的 writeback 延后、稳态元数据刷新、C4A 组堆叠） | 开 | 门控只有 `speculative_config is None` 加逐步条件，环境变量默认开（`VLLM_STEADY_DECODE_REFRESH`、`UNIFIED_KV_DRAIN_AT_STEP_START`）；无日志标识 |
| D 的 sparse-SWA decode 组 | 开 | 门控为 consumer + CUDA + 无投机 + 无 ubatch + DCP=1，全部满足；无日志标识 |
| D 的增量块表提交 | 开 | `incremental block-table commit on 23 of 33` / `19–20 of 48`，与无 MTP 基线（q19、pb_hum2）相同；开 MTP 时这一行不出现 |
| archive（生成 token 归档） | 关 | `UNIFIED_KV_ARCHIVE_ENABLED` 默认 0 且未设置；PP 下还会以 `pipeline_parallel_archive` 拒绝 |
| APC restore 的生成段回灌 | 机制开，实际不发生 | 生成段只对非 thinking 的 prompt 或代理标记 `ukv_store_generated` 的请求保留；两个代理都不标记，AgentX 全是 thinking。窗口内 D 的 restore 记录 3,096 次 `skipped`（`prompt_exported`），13 次 commit 全是 smoke / 前端检查请求和 1 条 143 token 的短请求，写回 0 字节 |

MTP 对 restore 的影响只在“生成段扩展”（`_generated_boundary` 经 `_unsupported` 返回 `speculative_decode`）；prompt 页 restore 开 MTP 时同样会做（gate 日志可见），AgentX 流量下两种情况都是全部跳过。

## 4. 异常

- **P 的 C4A 重排失败 1 次（pd，23:54:05）**：请求 `chatcmpl-f3d2ea1b…` 在 `finalize_partial_warm_pages` 抛 `KeyError: missing warm candidates`，缺的是全部 30 个 C4A 层；调度器 fail closed，请求返回 500，引擎继续服务。AIPerf 2 个错误之一。这条路径开 MTP 时被关掉，之前的无 MTP 短跑（q19）里没有出现过。
- **前端代理流截断 1 次（pa，23:50:07）**：`ukv_pair_proxy.py` 向 D 发流式请求时 `httpx.ReadError`，客户端 `ClientPayloadError`；pa 的 P/D 在该时刻无异常日志，疑为代理复用了上游已关闭的 keep-alive 连接。
- 两次启动失败（未进入压测，未计入结果）：
  1. `nomtp4p4d_p128_11072204`：pe 的 D 8 个 rank 实际在 22:11:09 全部 peer fetch READY，但 B 机日志经 `ssh tail -F | awk` 转发到 A 机时，最后几行被 mawk 的管道输入缓冲扣住约 10 分钟，`run_case_3m.py` 读日志判定超时。已把 `_follow_b` 改为 `awk -W interactive`（8 台 `scripts3m/run_case_3m.py`，备份 `.pre_mawk`）。
  2. `nomtp4p4d_p128_11072225`：重启时 pc 上一轮的 `mooncake_client` 还在注销 600 GB RDMA 内存（内核 soft lockup 22 s），新 store 的池所有者挂载失败。plan 步骤 1 的空闲检查不含 `mooncake_client`，以后重启前应一并等它退出。

关停前日志检查（`pull_4p4d.sh`）：只有 pd 的 `prefill.log` 8/1、`prefill_b.log` 4/0，全部是上面那次 C4A 失败；其余均为 0/0。

## 5. 顺带发现：MTP 配置的 D capture 实际是 128

`common_mtp.env` 的 `UKV_D_CAPTURE=${UKV_D_CAPTURE:-192}` 不生效，因为 `common.env` 先导出了 128。gate `gate_mtp_1107c` 的 4 个 D 都是 `max_cudagraph_capture_size: 128`（约 42 个请求 × 3 token），不是 plan §2 写的 192。跑 MTP 档前需改成无条件赋值。

## 6. 配置与复现

- 改动（本地 `/dockerdata/ppbubble_val/mtp4p4d/`，已同步 8 台 `scripts3m/`，旧版备份 `.pre_modeenv`）：新增 `common_nomtp.env`；`run_3m_mtp.sh` 改为 source `${UKV_MODE_ENV:-common_mtp.env}`；`run_4p4d.py` 新增 `--mode-env`（默认 `common_mtp.env`，MTP 档行为不变）。
- `common_nomtp.env` 与 `common_mtp.env` 的差别：P、D 去掉 `--speculative-config`；不置空 `UKV_TOKEN_BUFFER_SLOTS`（256）；不设 `UKV_D_CAPTURE`（128）；去掉 `VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1`（无投机时无作用）。
- `ppbmtp2` 的 MTP 改动在无投机时与原树等价（全部以 `num_spec_tokens` / `has_drafter` 为条件；PP 环活行的计算提前到 `_update_states` 之前，并把 finished 补进排除集，结果相同）。

```bash
ssh -p 36022 root@28.12.129.54 "cd /dockerdata/ukv3m/agentx_repro/scripts3m && \
  (setsid nohup /dockerdata/ukv3m/venv/bin/python run_4p4d.py --tag <TAG> --parallel 128 \
   --duration 1800 --tree ppbmtp2 --mode-env common_nomtp.env > ../runs4p4d/<TAG>.log 2>&1 < /dev/null &)"
cd /dockerdata/ppbubble_val/mtp4p4d && bash pull_4p4d.sh <TAG>
```

数据：远端 `runs4p4d/nomtp4p4d_p128_11072239/`（头节点）与各对 A 机 `runs4p4d/nomtp4p4d_p128_11072239/pair_<名>/`；本地 `/dockerdata/ppbubble_val/mtp4p4d/runs/nomtp4p4d_p128_11072239/`（`summary.json`）。
