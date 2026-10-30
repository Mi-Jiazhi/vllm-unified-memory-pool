# DeepSeek V4 copy mode 9 与按 token 编址 staging：实施结果

对应计划：`docs/design/unified_kv_dsv4_mode9_token_staging_plan.md`。测试平台 8×H20（P 端 GPU 0–3，D 端 GPU 4–7），DeepSeek V4 Pro 取前 31 层（`DeepSeek-V4-Pro-L31`），80K prompt，bs 1–48；Flash 用 `DeepSeek-V4-Flash-FP8`。

## 结论

- DeepSeek V4 的 C4A 页（16 词元 × (576 B 值 + 8 B scale)）现在走 copy mode 9：P 端只拷贝被选中的行，每个请求被选词元最多的 K 个缺页扩成整页。在 Pro 的实测选择上，搬运字节是 mode 6 的 25.8%（lru 下录制）/ 27.3%（hot K=4 下录制）。
- 按 token 编址的 staging（`UNIFIED_KV_STAGING_ADDRESSING=token`）把 8 分区 arena 从 4.25 GB 降到 0.34 GB，D 端 KV 池从 12.71 GiB 回到 16.36 GiB。bs48 时每请求占 KV 池的比例从 1.467% 降到 1.140%，折算 D 端并发约为 baseline 的 1.47 倍（按页编址时是 1.14 倍）。
- 在同一构建、D 端不挂 MPS 的条件下，ITL：mode 9 按页比 mode 6 + hot 高 0.4–0.7%；按 token 与按页之差在 −0.2% 到 +0.4% 之间。
- 正确性：kernel 测试逐字节通过；在 60,396 个 Pro 实测远端选择上（lru、hot 两份录制），三种配置的 staging 都与源页逐字节一致；V3.2 回归只剩已知平局。Flash 端到端无法逐 token 比较：同配置重跑两次，16 条里也只有 0–1 条一致（见 §2.3）。

## 验收对照

| 阶段 | 条款 | 结果 |
|---|---|---|
| 0 | hot + K=4 的 ITL 不比 lru 差超过 3% | 通过：hot（当前构建）对 lru（10-27 构建，同为 mode 6）bs1–48 差在 ±0.4% 以内（37.48 vs 37.53 ms @ bs48）。改动前构建上那次 hot 在 bs48 为 +4.2%（39.12 ms），没有复现 |
| 1 | V3.2 kernel 测试逐字节不变 | 通过（108 passed, 6 skipped） |
| 2 | DSv4 用例与参考逐字节一致 | 通过：kernel 测试 + 实测选择逐字节核对 |
| 2 | 有效字节带宽 ≥ mode 6 的 90%（4 CTA） | **未达成**：每字节带宽只有 mode 6 的 0.31–0.42（§3）。由于字节少，bs48 下每个事件的总时延仍比 mode 6 短 16–38% |
| 3 | mode 9 K=−1 与 mode 6 的 Flash 输出逐 token 一致 | **无法判定**：P/D 端到端本身是非确定的（§2.3）。改用逐字节核对代替 |
| 3 | 拷贝字节 ≤ mode 6 的 30% | 通过：25.8% / 27.3% |
| 3 | ITL 不比 mode 6 差超过 3% | 通过：+0.4–0.7% |
| 4 | token 与 page 编址输出逐 token 一致 | 同 §2.3，无法端到端判定；逐字节核对一致 |
| 4 | 8 分区预留 ≤ 0.35 GiB，KV 池 ≥ 16.3 GiB | 通过：0.316 GiB，16.36 GiB |
| 4 | sweep 全程无资格检查失败、无越界 fault | 通过。Pro sweep 默认不检查 P 端 fault（`UNIFIED_KV_DEBUG_CHECK_FAULT=0`），所以另跑了两组打开检查的 Flash（按页、按 token，各 16 条）：全部完成，无 fault；逐字节核对中也无 fault |
| 4 | ITL 与第 3 阶段相差 ±2% 以内 | 通过：−0.2% 到 +0.4% |
| 5 | V3.2 回归输出不变 | 通过：门控不一致只有已知平局 `66f41348@6`，`fill_mismatch=0` |

## 1. 实现

原理层面，这次做了两件彼此独立的事：一是让拷贝的粒度从“页”变成“行”（mode 9），二是让 staging 的寻址从“每缺页一个槽”变成“按选中行紧凑排列”（token 编址）。前者减少搬运字节，后者减少预留显存，因为预留量由最坏情况的行数而不是页数决定。

- 页布局描述符 `UkvRowLayout {page_rows, value_bytes, scale_bytes}` 取代写死的 64/656/41。V3.2 是 `{64, 656, 0}`，DSv4 是 `{16, 576, 8}`。P 端从层的 KV spec 推出布局，并通过 READY 的 `caps.row_layout` 回报给 D 端。
- P 端引擎 `ukv_masked::ukv_copy_round_split_rows`：两段式页，每 4 个 lane 负责一行，值段 36 × 16 B、scale 段 8 B 分别写到目的 token 在两段中的位置，每步 8 行。
- token 编址：D 端发布 kernel 用前缀和算出每页的起始行（`staging_rows`），随请求块下发（ABI 5）；整页按计划顺序各占一个槽，部分页的行紧凑排在后面，可以跨槽。准入按“整页序号”找槽位（C++ `admit_plan_with_deferred`）。arena 的几何、预留估算和资格检查都按行计算。
- 协商是 fail closed 的：D 端要求按 token 编址时，P 端引擎必须回报 `copy_mode=9`、DSv4 `row_layout`、`staging_addressing=token`，否则拒绝配对；也不走主机中转回退。

## 2. 正确性

### 2.1 单元与 kernel 测试

- `tests/kernels/test_unified_kv_peer_fetch.py`：108 passed，6 skipped（最终构建，MPS 下）。
- `tests/v1/unified_kv`：与改动前基线的同一批 12 个文件相比，失败集合完全相同（130 个，均为既有失败），新增 40 个用例全部通过；其余 46 个文件里的 77 个失败，在 HEAD 的 worktree 上逐个复跑也都失败（配置校验类的既有问题）。
- 新增 `test_row_mask_widening_matches_reference`：随机选择、大量同分，K ∈ {1, 2, 4, 8}（单趟路径）和 {9, 12}（回退路径），`row_masks`/`whole_pages` 与 Python 参考逐页比较。

### 2.2 实测选择上的逐字节核对

`pd_dsv4_run/bench_peer_fetch_rows.py --verify`：把 Pro 解码时录制的 top-k 选择（每份 12 步 × 3 层 × 48 请求）重放给真实的 P 端引擎。对每个远端选择，按 D 端映射 kernel 给出的 staging 下标读回值段和 scale 段，与源页比较。每轮之前先把 staging 填成哨兵值，防止上一轮残留的正确数据掩盖漏写。

| 录制 | K | 配置 | 逐字节一致的选择数 |
|---|---|---|---|
| lru（`ukv_miss`） | 4、0 | mode 6 / mode 9 按页 / mode 9 按 token | 各 36,078 |
| lru | −1 | mode 6 / mode 9 按页 | 各 36,078 |
| lru，前 1/8/16 个请求 | 4 | 三种 | 50 / 946 / 1,777 |
| hot K=4（`ukv_hot4_miss`） | 4 | 三种 | 各 24,318 |

计划要求打开的“影子校验”（`UNIFIED_KV_FUSED_PUBLISH_CHECK`）只覆盖 V3.2 的融合发布路径，DSv4 走的是非融合的 `build_and_publish_plan` 加映射，不会执行到它。上面的逐字节核对和随机化规划器测试覆盖了它原本要检查的内容。

### 2.3 Flash 端到端

LongBench v2 的 8 个样本，bs1 和 bs8，每组 64 个 token，贪心解码。

| 对比 | 类型 | 逐 token 一致 | 首个分歧位置中位数 | 第 0 个 token 的 logprob 漂移中位数 |
|---|---|---|---|---|
| mode6-lru vs 重跑 | 对照 | 1/16 | 8.5 | 1.3e-4 |
| mode9-hot-page vs 重跑 | 对照 | 0/16 | 8.0 | 5.2e-5 |
| mode6-lru vs mode9-lru（K=−1） | A/B | 0/16 | 8.5 | 4.8e-5 |
| mode9-hot-page vs mode9-hot-token | A/B | 0/16 | 11.0 | 2.8e-5 |

第 0 个 token 完全由 P 端 prefill 决定，D 端还没有参与，它在对照组里就已经漂移 1e-4 量级，所以噪声来自 P 端。logits 是 bf16，量化步长约 0.125，这样的上游扰动足以让低置信度的位置翻转（几乎所有回答的第 5 个 token 都是选项字母，漂移正是从那里跳起）。A/B 的分布与对照组没有区别。

选项字母（共 8 组：上表 6 组，加上打开 fault 检查的按页、按 token 各一组）：16 个样本中 9 个在所有组里一致；其余 7 个在选项字母处的 top-2 差距都只有 0–0.75，同配置重跑之间这个差距本身就会摆动最多约 0.75（bs8 样本 5：mode6-lru 是 B 领先 0.25，重跑变成 D 领先 0.5）。与 mode6-lru 的一致率：mode 6 重跑 14/16，各 mode 9 组 11–14/16。

## 3. P 端拷贝引擎

`bench_peer_fetch_rows.py`，4 CTA，K=4，lru 录制，GPU 0 → GPU 4，时间为从发布到完成：

| 场景 | 页数 | mode 6 | mode 9 按页 | mode 9 按 token | 字节比 |
|---|---|---|---|---|---|
| bs48 单事件 | 551 | 0.080 ms | 0.063 ms | 0.067 ms | 0.258 |
| bs48 单事件，K=0 | 551 | 0.080 | 0.048 | 0.050 | 0.114 |
| bs48 单事件，K=−1 | 551 | 0.080 | 0.077 | — | 1.000 |
| 4 个事件合并 | 2205 | 0.232 | 0.143 | 0.148 | 0.258 |
| bs48 单事件，hot 录制 | 443 | 0.072 | 0.058 | 0.061 | 0.273 |
| bs1（约 1 页，全部扩成整页） | 1 | 0.023 | 0.026 | 0.029 | 0.866 |
| bs8 | 21 | 0.030 | 0.032 | 0.035 | 0.527 |

每字节带宽只有 mode 6 的 0.31–0.42：一个事件只有几百页，引擎处在延迟主导区，部分行的 gather 比整页 TMA 每字节贵得多。90% 的带宽目标没有达到，但端到端看的是总时延：bs48 时 mode 9 短 16–39%，bs ≤ 16 时持平或长 1–6 µs（按 token 编址再多约 3 µs）。

## 4. D 端发布开销

mode 9 的发布比 mode 6 多三步：带计数的 mark（为 K 路加宽统计每页被选中数）、行掩码发射、token 编址时的行前缀和。这轮做了两处优化，均不改变输出：

- 加宽改为单趟：每个 lane 在第一遍遍历里用寄存器维护本地 top-K，键为 13 位计数 + 19 位“反向位置”打包成的 32 位数，然后做 K 轮 `__reduce_max_sync`。原来是 K 趟全局扫描。
- 带计数的 mark 去掉了单独求最大页号的那趟遍历：直接清零全部 8192 个共享计数器，最大页号在选择那趟里顺便求出。

`--publish-only`，每层事件的 GPU 时间（µs）：

| bs | mode 6 | mode 9 按页（优化前 → 后） | mode 9 按 token（优化前 → 后） |
|---|---|---|---|
| 1 | 3.5 | 6.5 → 5.6 | 9.0 → 8.2 |
| 8 | 5.0 | 9.4 → 7.9 | 12.1 → 10.7 |
| 48 | 16.0 | 25.6 → 22.8 | 28.4 → 25.7 |

按 token 编址那段前缀和仍要约 2.6 µs/事件：所有 warp 发射完掩码后要一次全块同步，再从全局内存读回整页标记做块级扫描。改成“每个 warp 先在共享内存登记本请求的合计，一次同步后各自做 warp 级扫描”可以省掉大半，留作后续。

## 5. Pro 端到端

D 端 ITL（ms）。三组 v5 用同一构建，D 端都不挂 MPS；baseline 是不开 Unified KV 的 NIXL P/D：

| bs | baseline | mode 6 + lru | mode 6 + hot | mode 9 按页 | mode 9 按 token |
|---|---|---|---|---|---|
| 1 | 8.77 | 10.00 | 10.04 | 10.11 | 10.15 |
| 8 | 14.89 | 16.41 | 16.41 | 16.49 | 16.51 |
| 16 | 20.20 | 22.09 | 22.04 | 22.16 | 22.22 |
| 32 | 27.95 | 30.43 | 30.37 | 30.48 | 30.51 |
| 48 | 34.66 | 37.53 | 37.48 | 37.72 | 37.63 |

| | baseline | mode 6 / mode 9 按页 | mode 9 按 token |
|---|---|---|---|
| D 端 KV 池 | 16.67 GiB | 12.71 GiB | 16.36 GiB |
| 可容纳词元 | 870,650 | 631,198 | 812,069 |
| staging arena（8 分区） | — | 4,251,451,392 B | 339,743,232 B |
| bs48 每请求占 KV 池 | 1.678% | 1.467% | 1.140% |

运行目录：`/dockerdata/perf_sweep/dsv4pro/runs/{base_r1, ukv_r1, ukv6_hot4_v5, ukv9_hot4_page_v5, ukv9_hot4_token_v5}`。同一时段还有一组 `ukv9_hot4_page`/`ukv9_hot4_token`，它们的 D 端误挂在 P 端的 MPS server 下（启动 shell 导出了 `CUDA_MPS_PIPE_DIRECTORY`），ITL 普遍高约 2%（bs1 10.30 vs 10.11 ms），已被 v5 取代。也就是说，D 端挂 MPS 本身就要付出约 2% 的 ITL。

## 6. 第 0 阶段：hot 的缺页收敛

`analyze_misses.py`，mode 6，bs48，每请求每层的缺页数：

| 请求年龄（步） | lru p50 / p90 / p99 | hot K=4 p50 / p90 / p99 |
|---|---|---|
| 2–10 | 164 / 262 / 314 | 162 / 259 / 311 |
| 11–100 | 161 / 254 / 304 | 155 / 247 / 300 |
| 101–1000 | 34 / 131 / 231 | 35 / 94 / 160 |
| > 1000 | 3 / 24 / 73 | 3 / 26 / 73 |

计划担心 hot 每步最多换入 K 页、接管后缺页消退会更慢；实测暖机期两者相同，101–1000 步的尾部 hot 明显更好。bs48 时每个层事件的总缺页 p90 为 737 页，lru 为 1044 页。

## 7. 未完成与后续

- P 端每字节带宽：部分行的 gather 处在延迟主导区。可以考虑按请求合并相邻的部分页，或者让行流水线更深。
- D 端按 token 编址的行前缀和（约 2.6 µs/事件），见 §4。
- Flash 精确性：要做端到端逐 token 比较，需要先让 P 端 prefill 可重复（同一请求两次 prefill 的 logits 就已经有 1e-4 的差异）。
- 测试环境：从导出了 `CUDA_MPS_PIPE_DIRECTORY` 的 shell 启动 sweep，会让 D 端也挂到 MPS 上；V3.2 下这会触发 MPS 的每设备连接数上限（“Reached maximum number of device connections”），导致启动失败。队列脚本应显式 `unset` 这两个变量。
