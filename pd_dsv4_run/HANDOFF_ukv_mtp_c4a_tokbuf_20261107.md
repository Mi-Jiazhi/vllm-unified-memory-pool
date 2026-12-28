# 交接：在 unified KV 开 MTP 时恢复 P 的 C4A 重排与 D 的 token buffer（2026-11-07 21:40 起，新 session 执行）

本文件自包含。前序：本日会话在 unified KV 分支上实现了 PP2 + MTP（见 §1），并在 64 卡（4 对 PP2×TP4 1P1D）上通过 gate；
开 MTP 后有两项 unified KV 优化被关掉，本文是恢复它们的分析与执行计划。

---

## 0. 约束（必须遵守）

- 代码只改 worktree `/dockerdata/wt-ukv-mtp`（分支 `ukv-ppb-mtp`）。不要动主仓库 `/dockerdata/vllm-unified-memory-pool` 的工作区代码，也不要动 `/dockerdata/wt-ukv-atrex-ppb`（另一会话在用）。
- **不要原地重编 `/dockerdata/ppbubble_val/ext_atrex`**：`tree_frozen17_ext`、`tree_frozen_mtp1_ext` 等都软链到它，另一会话的 ppb17 运行也在用。新扩展放新目录（§5.4）。
- 远端 8 台（§1.3）上可能正跑着父会话的 64 卡 p128 正式运行：用前先看 129.54 上 `/dockerdata/ukv3m/agentx_repro/runs4p4d/` 最新运行与各机 GPU 是否空闲，不要打断。pb 对（25.24、129.138）不是我们的，不碰。
- 本地 128.166 的 8 张卡用于 Flash 测试，先 `nvidia-smi` 确认空闲。
- Python 一律 `/dockerdata/vllm-unified-memory-pool/.venv/bin/python`；lint `uvx ruff@0.14.0 check/format`；提交带 `Co-authored-by: Claude`。
- 远端杀进程只用 `/tmp/killvllm.sh`；ssh 里不用 `pkill -f` / `pgrep -f`。

## 1. 现状

### 1.1 代码

| 项 | 位置 |
|---|---|
| 分支 | `ukv-ppb-mtp`（基于 `ukv-ppb-atrex` 的 `35e2626b74`），未 push |
| 提交 | `babc633f45` store 查找可忽略 EAGLE 组（`VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1`，原生树的 ⑨）；`c766366726` V1 PP decode cadence 下的 MTP（草稿 PP=1、DSv4 MTP 在 PP 下自带 embedding、token 环打包 `[末 token, 接受数, 草稿]`、每个环条目保留 spec 状态、占位草稿 `-1` 钳为 0 等） |
| 本地冻结树 | `/dockerdata/ppbubble_val/tree_frozen_mtp1`（= 分支顶端，.py 聚合哈希 `bc1c0ce2a3e4fcc5c391b1f5edd2f108`），`_ext -> ext_atrex` |
| 远端树 | 8 台 `/dockerdata/ukv3m/agentx_repro/trees/ppbmtp1`（同哈希） |

冻结树的构建方法：`cp -a tree_frozen17 <新树>`，再把 worktree 里 `git diff --name-only f830f269c5` 加未跟踪文件（排除 `vllm/third_party`）逐个覆盖进去；用 `pyhash`（见 `atrex_remote/deploy_tree.sh`）核对与 worktree 一致。

### 1.2 开 MTP 后被关掉的两项（本文目标）

| 项 | 现在怎么被关的 | 位置 |
|---|---|---|
| P 的 C4A 重排 | 开投机时 `producer_c4a_permutation_active` 返回 False，只打 warning（`UNIFIED_KV_PRODUCER_C4A_PERMUTE=1 has no effect: speculative decoding is enabled`） | `vllm/v1/unified_kv/c4a_permutation.py` 第 76–79 行 |
| D 的 token 粒度 miss buffer | 开投机时 `_get_unified_kv_token_buffer` 直接 `raise ValueError(...does not support speculative decoding.)`，D 启动即失败；所以远端配置里 `UKV_TOKEN_BUFFER_SLOTS=` 置空 | `vllm/v1/worker/gpu_model_runner.py` 第 1354–1358 行；`/dockerdata/ppbubble_val/mtp4p4d/common_mtp.env` |

（另有三项开 MTP 后也失效：D 的 steady-decode 快路径 `_unified_kv_rows_stable`、D 的 sparse-SWA decode 组 `_swa_decode_groups`、APC restore（`nixl/archive_scheduler.py` 的 `_unsupported` 返回 `"speculative_decode"`）。不在本文范围。）

### 1.3 机器与已部署环境

- 4 对（stage 0 主机 A 在前）：pa 129.54+128.59、pc 129.189+24.137、pd 128.93+130.4、pe 25.175+25.81；头节点 129.54。ssh `-p 36022`，8 台互信已打通。
- 8 台都装了：树 `ppbmtp1`；`scripts3m/start_3m.sh` = `fd0ea35b`（支持 `UKV_D_EXTRA_ARGS`，旧版备份 `.pre_dargs_mtp`）；`humming/w4a8_input.json`。
- `scripts3m/` 新增（本地源 `/dockerdata/ppbubble_val/mtp4p4d/`）：`run_4p4d.py`（头节点编排）、`pair_up.sh` / `pair_hold.sh`（每对）、`run_3m_mtp.sh` + `common_mtp.env`（MTP 配置）、`ukv_pair_proxy.py`（`--sticky-prefill --pair-decode`）、`kv_sampler_mtp.py`、`pair_pe.env`。分析脚本 `mtp4p4d/analyze_4p4d.py`（本地跑）。
- `common_mtp.env` 的 `UKV_EXTRA_ENV` 里已经有 `UNIFIED_KV_PRODUCER_C4A_PERMUTE=1`：C4A 的判断放开后，远端配置会自动生效。token buffer 需把 `UKV_TOKEN_BUFFER_SLOTS=` 改成 `256`（或 512，§8）。

### 1.4 已验证的结果

- 本地 Flash（PP2×TP2，unified KV，MTP k=2，D cadence）：64 并发 decode 负载 96 请求 0 错误，1,538.8 tok/s，TPOT 25.6 ms，接受长度 2.4–2.7；MTP 与非 MTP 的贪心输出差异与基线自身两次之间的差异相当（数值噪声）。
- Pro 64 卡 gate（`runs4p4d/gate_mtp_1107c`，p16，180 s）：4 对 330 s READY，冒烟全过（store 命中 21,760/21,821），完成 22、取消 0、错误 0，接受长度 2.0–2.7。

## 2. 目标

1. 开 MTP 时 P 的 C4A 重排生效，且正确（布局一致、输出不变）。
2. 开 MTP 时 D 的 token buffer 生效，且正确（无静默写坏 KV）。
3. 各自量化收益：本地 Flash 开 / 关对照，然后在同一组远端机器上重跑 64 卡 p128，与“两项都关”的基线（父会话的正式运行）比较。

建议顺序：**先 C4A（小），再 token buffer（中）。**

## 3. 原理：两类“每请求一行”的假设

- **时序约束。** 某操作会改变数据的显存布局，它必须发生在所有“按旧布局访问这批数据”的读写之后。若能证明后续访问碰不到被改动的数据，约束自然满足，不需要改算法。C4A 重排属于这一类。
- **共享状态上的并发。** kernel 按“行”分配线程块；投机解码下多行属于同一请求，共同读改写该请求的一份状态，就出现了原来（一行 = 一请求）不存在的数据竞争。必须改 kernel 的并行划分或合并逻辑。token buffer 属于这一类。

## 4. 任务 A：C4A 重排（估计：代码 1–2 小时，验证约半天）

### 4.1 为什么判断过于保守

判断的理由是“最后一个 prefill chunk 之后草稿层还要 forward，会用重排前的块表写 KV”。对 DSv4 不成立：

1. **草稿层没有 C4A 页。** Pro 与 Flash 的 `config.json` 里 `compress_ratios` 长度 = `num_hidden_layers + 1`，最后一项（MTP 层）为 `0`，即纯滑窗注意力；草稿层 KV 在滑窗组，不在 C4A 组。
2. **字节交换只动 C4A 层的区域。** `c4a_permutation.build_slot_swap_offsets` 只遍历 `plan.swap_a` 里的 C4A 层名，偏移为 `block * frame_stride_bytes + layer_offset_bytes`（每层自己的 `PackedSlotRegion`），不碰同一物理块里滑窗组的字节。
3. **时序。** worker 在 `KVConnectorModelRunnerMixin._get_kv_connector_output` 的 `finally` 里调用 `build_connector_worker_meta()` 执行交换（目标 forward 刚结束），草稿 forward 在之后的 `sample_tokens` 里；由第 1 点，草稿 forward 不读写被交换的数据。scheduler 侧（`Scheduler._queue_unified_kv_c4a_permutations`）只在请求“最后一次 forward”的那一步排队，P 的请求 `max_tokens=1`，开 MTP 后同样只有这一步。

### 4.2 改动

- `producer_c4a_permutation_active`：把“开投机就禁用”改成“任一草稿层属于参与重排的 C4A 层才禁用”。判断依据可取草稿模型配置的 `compress_ratios[num_hidden_layers:]`（全为 0 则安全），或在 KV cache 配置里检查草稿层所在组是否为 C4A 组（更通用，推荐）。注意这个函数在 scheduler 和 worker 两侧都被调用，两侧必须给出相同答案。
- 补单测（`tests/v1/unified_kv/test_c4a_permutation.py` 一类）：草稿层为滑窗时启用、为 C4A 时禁用。
- 跑现有 C4A 测试：`tests/v1/unified_kv/test_c4a_permutation*.py`、`test_c4a_bundle_managers.py`（用冻结树：`PYTHONPATH=<树>:<树>_ext`，`-p no:cacheprovider`）。

### 4.3 验证

- 本地：`/dockerdata/ppbubble_val/mtp_local/queue_mtp.sh` 的 `L1` 用例（PP2×TP2、MTP、D cadence）加 `UNIFIED_KV_PRODUCER_C4A_PERMUTE=1`（`case_mtp.sh` 第 31 行默认置 0，但命令行赋值在其后 export，会覆盖）。可能还需要 store（case 第 5 个参数 = 1）以覆盖导出路径；具体前置条件看 `config.producer_c4a_permutation_disabled_reason`。
- 判据：
  - P 日志出现 `Unified KV producer C4A permutation is enabled.`，不再出现 `has no effect`；
  - 没有 `C4APermutationMismatch`（worker 与 scheduler 的布局 digest 不一致时会直接抛出，这是现成的安全网）；
  - 重排统计（`C4APermutationStats`，每 `UNIFIED_KV_PERMUTE_LOG_INTERVAL` 次打一行）显示确有重排；可用 `UNIFIED_KV_PERMUTE_VERIFY=1` 做一次逐槽校验（只用于测试，会克隆每个被交换的槽）；
  - 准确率驱动的输出、接受长度与关闭重排时同一水平，第二次请求的 P 命中不下降；
  - P 侧显存回收（warm release 后空出的整块）比关闭时多。
- 然后远端一对 gate（`run_4p4d.py --tag ... --parallel 16 --duration 180`），通过后再考虑 64 卡 p128。

## 5. 任务 B：token buffer（估计：方案 A 约 1 天，方案 B 约 1.5–2 天，均含验证）

### 5.1 真正的问题不在 detect，而在 fill 的并发

- 参考实现 `token_buffer.reference_detect` / `reference_fill` 与 CUDA kernel 都已经按行查请求：`req = token_to_req[row]` → `buffer_id = row_ids[req]` → `now = seq_lens[req]`。多行属于同一请求时，**detect 不会算错**（命中时并发更新 last/score 只影响 LRFU 排序精度，无害）。
- `csrc/unified_kv_detect/unified_kv_detect.cu` 里 detect 与 fill 都是一行一个线程块（`<<<num_tokens, ...>>>`，`fill_row(blockIdx.x, ...)`，第 503–509 行起）。fill 块把该请求的整份目录读进共享内存，挑可淘汰槽位，写 KV 字节，最后把目录写回（第 820 行附近）。
- 开 MTP 后每请求每步 3 行，即 3 个块同时读改写同一份目录：
  1. **正确性风险（关键）**：两个块可能选中同一个槽位，目录里的 tag 来自一个块、KV 字节来自另一个块，之后的“命中”读到别的 token 的 KV。这是静默错误，只会表现为精度或接受率下降。
  2. **浪费**：3 行 top-k 大量重叠，同一个缺失 token 被插入多次。
- 融合 kernel `ukv_tokbuf_detect_fill_kernel`（下一层 detect 与上一层 deferred fill 共用一次 launch）里的 `fill_row` 也是按行，需要同样处理。DSv4 默认 fill 为 inline，但两个入口都要改。

### 5.2 两种改法

| 方案 | 做法 | 改动量 | 效果 |
|---|---|---|---|
| A：每请求只让代表行做 fill | `fill_row` 开头判断本行是否是该请求的代表行（同一请求的行连续，可取最后一个有效行：`row + 1 == rows` 或 `token_to_req[row + 1] != req` 或下一行无效），否则直接返回；`reference_fill` 同步 | `.cu` 几行 + 参考实现几行 | 消除竞争；丢掉另两行独有的缺失 token，因重叠大，损失应不大 |
| B：每请求一个块，合并多行 | fill 按请求划分线程块（需要请求 → 行区间，例如 `query_start_loc` 或由 `token_to_req` 推出），块内遍历该请求所有行，候选取并集去重后统一插入；`remote_indices` 按行取对应 staging 槽 | 中等：重写 fill 的划分与候选收集，融合 kernel 同改，launch 参数与 Python 侧调用随之调整 | 命中率最好 |

建议先做 A 拿到正确性与收益数据，有余力再做 B。

### 5.3 其余改动

- 去掉 `gpu_model_runner.py` 第 1354–1358 行的判断（或改成只在 kernel 不支持多行时拒绝）。
- Python 侧需要复查：`sparse_mla_split._token_buffer_args`、`TokenBuffer.sync_rows` / `active(num_decodes)`、`_fill_candidates`（形状按 rows）、`miss_record` 统计。`row_ids` 是“批次行 → buffer id”，kernel 用 `row_ids[req]`，其中 `req` 是请求下标，开投机时含义不变。
- 测试：`tests/v1/unified_kv/test_token_buffer.py`、`test_token_buffer_kernels.py`（CUDA 与参考实现逐元素比对）。新增“每请求 3 行、候选高度重叠”的用例；再加一条一致性检查：对每个有效槽位，KV 字节必须等于 tag 那个 token 在 staging 里的字节（能直接抓到 §5.1 的竞争；改之前这条应当失败）。

### 5.4 扩展的编译与隔离

- 源码 `csrc/unified_kv_detect/unified_kv_detect.cu`，构建脚本 `csrc/unified_kv_detect/setup.py`（`CUDAExtension` 名 `unified_kv_detect`）。参照 `/dockerdata/ppbubble_val/ext_atrex_build_unified_kv_peer_fetch.log` 的方式构建：`TORCH_CUDA_ARCH_LIST=9.0`，`setup.py build_ext --build-temp /tmp/ukvbuild_mtp_detect --build-lib <新 ext 目录>`，用 venv Python。
- 新建 ext 目录：`cp -a /dockerdata/ppbubble_val/ext_atrex /dockerdata/ppbubble_val/ext_mtp2`，只替换其中的 `unified_kv_detect.*.so`；新冻结树的 `_ext` 软链指向 `ext_mtp2`。**不要覆盖 `ext_atrex`。**
- 远端部署：`bash /dockerdata/ppbubble_val/atrex_remote/deploy_tree.sh <新树> <新名字> <8 台>`，它会把 `<树>_ext` 的实体 .so 拷到远端 `trees/<名字>_ext`，并输出每台的 .py 哈希与 ext 列表。

### 5.5 验证

- 本地 `L1` 用例加 `UNIFIED_KV_TOKEN_BUFFER_SLOTS=256`；命中统计只在 miss record 窗口转储时打日志（`UKV token buffer window: hit_rate=... totals=...`），需加 `UNIFIED_KV_MISS_RECORD_DIR=<目录> UNIFIED_KV_MISS_RECORD_STEPS=64 UNIFIED_KV_MISS_RECORD_MIN_BS=8 UNIFIED_KV_MISS_RECORD_WINDOWS=7`（以前的 `RB_2rec` 用的是这一套）。
- 判据：
  - D 正常启动（不再抛 `does not support speculative decoding`）；
  - `fill_mismatch` 全为 0，`hits > 0`；
  - 输出与关闭 buffer 时同一水平，**接受长度不下降**（KV 被写坏首先体现在这里）；
  - 64 并发 decode 负载 0 错误；
  - 开 / 关对照：TPOT、吞吐、以及 P 侧拷贝负担（P GPU 利用率、peer fetch 量）。
- 远端：`common_mtp.env` 里 `UKV_TOKEN_BUFFER_SLOTS=256`（同步到 8 台），一对 gate，然后同一组机器上做一次开 / 关 A/B。

### 5.6 收益预期（要打折）

此前 Pro 上的实测（`pd_dsv4_run/PLAN_mooncake_store_unified_kv.md` §9.19，约第 1420–1454 行）：256 槽时远端 token 命中 51%，512 槽 71%（256 槽丢弃 190 万条 vs 512 槽 4 万条）；但单步时延上没有看到收益——batch 1 时开 buffer 的 TPOT 反而 +2%（21.2 vs 20.8 ms），压测下 256 / 512 槽 TPOT 相同。它主要减少的是 P 侧拷贝引擎的负担和同机 GPU 间带宽；MTP 下每步远端 token 数会因 3 行 top-k 取并集而增加，收益可能比以前大，但需要实测。

## 6. 测试与运行工具速查

| 用途 | 位置 / 命令 |
|---|---|
| 本地 Flash P/D（PP2×TP2，unified KV） | `cd /dockerdata/ppbubble_val/mtp_local && UKV_TREE=<树> bash queue_mtp.sh L1_xxx`（用例定义在 `queue_mtp.sh`；`case_mtp.sh` / `run_pd_pp_mtp.sh` 是 `unified_kv_pp_20261027` 的副本，加了 `UKV_P_ENV` / `UKV_D_ENV` 两个只给单角色的环境钩子）。产出在 `runs/<名字>/`：`run.log`（`UKV_ACC` / `UKV_PERF` 行）、`decode.log`、`prefill.log`、`outputs.jsonl` |
| 远端 64 卡 | 在 129.54：`cd /dockerdata/ukv3m/agentx_repro/scripts3m && (setsid nohup /dockerdata/ukv3m/venv/bin/python run_4p4d.py --tag <TAG> --tree <树名> --parallel <P> --duration <秒> > ../runs4p4d/<TAG>.log 2>&1 < /dev/null &)`；每对数据在各 A 机 `runs4p4d/<TAG>/pair_<名>/p128/ukv_store_p128/` |
| 分析 | 把头节点 `runs4p4d/<TAG>/` 与各对 case 目录拉回本地同一结构，`python /dockerdata/ppbubble_val/mtp4p4d/analyze_4p4d.py <本地 RUN 目录>` |
| 原生参照 | `pd_dsv4_run/agentx_12node_20261103/report_agentx_12node_main_detail.html`：PP2×TP4 4P4D MTP p128 窗口 1,879.7 tok/s、TTFT 7.3 s、ITL 27.5 ms、P 的 prompt 来源 GPU / store / 新算 = 87 / 7 / 6 % |

## 7. 坑（本日踩过的）

- 本地队列的 `wait_free` 最多等 3 分钟就继续；前一个用例拆除卡住时（P 的 worker 变僵尸、显存挂在 MPS 上）不要紧，`case_mtp.sh` 开头会重启 MPS。
- 开 MTP 后的 DSv4 hash 路由 MoE：新请求被补齐的 `-1` 草稿曾导致非法内存访问（单请求不出现、并发才出现），已在 `_prepare_inputs` 里钳到 0。若改动后再看到 `moe_align_block_size` 里的非法访问，先查这里。
- 远端启动脚本必须是 `fd0ea35b`，否则 D 收不到 `UKV_D_EXTRA_ARGS`（MTP / Humming 都不生效，D 的 `non-default args` 里没有 `speculative_config`）。
- token buffer 的判断在 D 的 CUDA graph 显存 profiling 阶段才触发，表现为 D 启动约 4 分钟后全部 worker 报错退出。
- 远端某对卡在“等服务”时 `run_case_3m.py` 可能不响应第一次 SIGTERM；再发一次 `kill -TERM <pid>` 后会正常拆除。拆除后核对 8 台 GPU 归零。
- SIGTERM 之后出现的 Traceback（peer fetch 拆除、NCCL 心跳）是关停噪声，`check_logs` 也只统计关停之前的。
- 判断“输出是否正确”时注意：同一 prompt 的两次贪心输出本身就会在十几个 token 后分叉（前缀命中路径不同、FP8 数值），要与“基线自身两次之间”的分叉程度比较。

## 8. 交付

- 分支 `ukv-ppb-mtp` 上两个独立提交（C4A、token buffer），各带单测；新冻结树与新 ext 目录；远端新树名。
- 一份简短结果（追加到本文末或新建 `RESULTS`）：本地开 / 关对照（输出、接受长度、TPOT、吞吐、C4A 回收、token buffer 命中率），远端 gate，若做了 64 卡 p128 则与“两项都关”的基线和原生 1,879.7 tok/s 对比。
