# 执行手册：压缩并 rebase 到 transfer_opt，再做双机 DeepSeek-V4-Pro 端到端验证

> 2026-10-30 由前一个会话写成，交给一个新会话执行。所有决策都已和用户确认（§2），执行者不需要再重新讨论。
> 本文把前一个会话停下时的状态（§1）、每一步的命令和判据都写全了。遇到本文没覆盖的情况，按 §6 的停止条件停下来问用户。
>
> **2026-10-30 13:45 更新**：第二个会话执行完阶段 0、A、B、C 的必须项、D，以及阶段 E 的 R0、R0'、R1、R1p 后停下，剩余部分由用户另开会话执行。**§1 已改写为最新状态**（结果摘要、注意事项和下一步，见 §1.4）；§3 保留原来的执行步骤供参考，已完成的步骤不要重做。
>
> **2026-10-31 02:55 更新**：第三个会话跑完阶段 E 的 R2–R6（含可选的 R5c）、C 的非必须项 #4、#6（#7 因缺 V3.2 检查点没跑），以及阶段 F 的记录、回传与收尾；结果见 §1.2 和 `PLAN_mooncake_store_unified_kv.md` §9.19。剩下的只有需要用户决定的事（§1.4）。

## 0. 给执行者

### 0.1 先读这些

1. 本文全文，尤其是 §1（执行进度）和 §3.E（剩余用例）。
2. `pd_dsv4_run/PLAN_staging_dsv4_token_default.md`：staging 行数这处冲突的设计，§3.A.2 要按它实现。
3. `pd_dsv4_run/PLAN_unified_kv_pp_2node.md` 的 §0、§2、§4.3–§4.4、§5、§7、§10、§11：双机部署方式、同步方法、停止条件，以及已知的坑。
4. `pd_dsv4_run/PLAN_mooncake_store_unified_kv.md` 的 §9.18：M5b（完整 Pro、双机）的历史结果，这是 §6 各用例的对照基线。

### 0.2 规则

- **遵守仓库根目录的** `AGENTS.md`**。** Python 一律用 `/dockerdata/vllm-unified-memory-pool/.venv/bin/python`，不用系统 python 和裸 `pip`。ruff 用 `uvx ruff`，不往 `.venv` 里装任何 lint 工具。
- **向用户解释时，先讲通用原理，再讲仓库里的具体实现。**
- **提交身份**统一用下面这组环境变量；本仓库没有配置 `user.name`：
  ```bash
  export GIT_AUTHOR_NAME="Mi Jiazhi" GIT_AUTHOR_EMAIL="jmiad@connect.ust.hk" \
         GIT_COMMITTER_NAME="Mi Jiazhi" GIT_COMMITTER_EMAIL="jmiad@connect.ust.hk"
  ```

  提交说明末尾加 `Co-authored-by: Claude` 和 `Co-authored-by: Cursor <cursoragent@cursor.com>`。
- **不 push**，也不改写 `origin`。只有用户明确同意后，才能改 `unified_kv_deepseekV4_flash` 的指向（§7）。
- **不碰 A 原有的** `/dockerdata/.vllm`（那是另一套环境）。任一台机器上出现别人的 GPU 进程时，停下来问用户，不要杀。
- **不要编辑正在运行的 bash 脚本**（bash 是边读边执行的）。等待进程要按 PID 等（`while kill -0 <pid>`），不要用会匹配到自己的 `pgrep -f`。
- **每个阶段（§3 的 A–F）结束时都向用户简要汇报，再继续下一阶段。**

### 0.3 机器

| 名称 | 地址 | 角色 |
|---|---|---|
| B | 28.12.128.166 | **执行者所在的机器**，也就是开发机：git 仓库、冻结树都在这里，双机时承载第 1 段（headless） |
| A | 28.12.25.181 | 双机的头节点，承载第 0 段；代理、Mooncake master 和 pool owner、各类驱动都在 A 上 |

从 B 上可以免密 SSH 到 A：`ssh -o BatchMode=yes root@28.12.25.181`，sshd 用 36000 端口，已在 `ssh_config` 里设为默认。两台机器都没有 rsync，传文件一律用 tar 经 SSH 管道。

2026-10-30 05:50 实测两台机器 8 卡都空闲。A 上的仓库是 10-29 用 tar 同步过去的，**不是 git 仓库**；A 上仓库的 `.venv` 指向 `/dockerdata/.vllm_ukvpp`（B 上环境的拷贝），冻结树原来只有 `headpp4`、`headfix_ext`、`headpp4_ext`，10-30 加了 `headrb1`、`headrb1_ext`（§1.1）。

## 1. 当前状态（2026-10-31 02:55，第三个会话）

阶段 0、A–F 全部完成（C #7 因缺 V3.2 检查点没跑）。R2 原定的 fault 检查在 PP 下死锁，经用户决定在 PP 用例里去掉（§1.3 第 8 条）；R6 两次各有 20 次 P 抢占，不满足 "0 抢占"（容量问题，§1.2）。剩下需要用户决定的事见 §1.4。

### 1.1 Git 与产物

| 对象                                                                        | 状态                                                                                                                                                                                                                                                                                                                                                                                                  |
| ------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ukv/rebased`                                                             | `transfer_opt`（`45aa992b85`）之上 5 个提交：M1 `4c801ad8c2`、M2 `ea7d051f8d`、M3 `53d930c959`、M4 `a0132acd6b`、M5 `5500443e07`，作者和提交者都是 Mi Jiazhi。**主工作区就在这个分支上**                                                                                                                                                                                                                                             |
| `tmp/merge-oracle`                                                        | `a610f19dfe`（父提交 `90be87d590`、`45aa992b85`），树与 `ukv/rebased` 相同（`git diff tmp/merge-oracle ukv/rebased` 为空）。最初提交为 `1b042c2db6`；L1 修了 M5 的一个测试夹具后，按同样的改动重建（§1.2 阶段 C）                                                                                                                                                                                                                                |
| `unified_kv_deepseekV4_flash`、`backup/ukv-dsv4-flash-pre-rebase-20261030` | 都还指向 `1c8f3cbb55`，没动（§7 由用户决定）                                                                                                                                                                                                                                                                                                                                                                      |
| `ukv/squashed`                                                            | `90be87d590`，不变                                                                                                                                                                                                                                                                                                                                                                                     |
| 主工作区的未提交内容                                                                | 已跟踪文件只改了 `pd_dsv4_run/unified_kv_pp_2node/run_pd_2node.sh`（D.2 的两个开关）；未跟踪：本文、`pd_dsv4_run/unified_kv_pp_2node/queue_rb.sh`、`pd_dsv4_run/rebase_transfer_opt_20261030/`（`check_fp8_o_proj.py`、`lb_driver.py`、`queue_l3.sh`、`queue_l3b.sh`、`l3_report.sh` 和 `logs/`）                                                                                                                                  |
| worktree                                                                  | `/dockerdata/wt-ukv-old`（`1c8f3cbb55`）；`/dockerdata/wt-ukv-up`（`45aa992b85`，`csrc/unified_kv_*/` 里有按上游源码 in-place 编译的三个扩展）                                                                                                                                                                                                                                                                          |
| B 上的原生扩展                                                                  | 三个 Unified KV 扩展 10-30 07:33–07:35 按新树重编，已拷进 `.venv` site-packages（`request_bytes()` 从 1,051,776 变为 4,197,504，`prefill_request_rows` 存在）；CMake 扩展 07:52–08:01 重编（FlashMLA 的两个补丁已打上，`vllm/third_party/flashmla/flash_mla_interface.py` 已更新）；`uv pip freeze` 前后只有 vllm 自身的版本号变化。旧产物备份在 `/tmp/ukv_so_backup_20261030/`                                                                                 |
| 冻结树                                                                       | `/dockerdata/agentx_repro/trees/headrb1`（完整拷贝，0 个软链）和 `headrb1_ext`；`COMMIT` 为 `5500443e07 ukv/rebased ...`。A、B 两边指纹相同：`headrb1` `a25da86ef97c51ba`，`headrb1_ext` `74e7cdbcc5aded77`。两边的 `trees/README.md` 都加了 `headrb1` 一行                                                                                                                                                                         |
| 测试框架（D.2，A、B 一致）                                                          | `run_pd_2node.sh`：`UKV_DSV4_O_PROJ_FP8`、`UKV_P_DEEP_GEMM`。AgentX `start_ukv_4p4d_2node.sh`：`headrb1` 变体、`UKV_DSV4_O_PROJ_FP8`、`UKV_P_DEEP_GEMM`，另加 `UKV_D_DEEP_GEMM`（AgentX 的 D 原来走 Triton，FP8 O 投影要求 D 也用 DeepGEMM）和 `UKV_TOKEN_BUFFER_SLOTS`（启动脚本会 unset 所有 `UNIFIED_KV*`，token buffer 的槽位数只能经 `UKV_*` 传）；`run_case_2node.py` 把这四个变量记进 `env_overrides`。原件的备份 `*.pre_rb1` **只在 B 上**（A 上原来的文件与它相同） |
| 两台机器                                                                      | 13:45 都空闲；A 留着一个空闲的 MPS daemon（每卡 80 MiB，下一个用例会重启它）；A 上 `.venv` 仍指向 `/dockerdata/.vllm_ukvpp`                                                                                                                                                                                                                                                                                                       |
| 运行结果                                                                      | 单机在 B：`pd_dsv4_run/unified_kv_pp_20261027/runs/L3_*`、`pd_dsv4_run/apc_restore_20261017/L3_3`、`pd_dsv4_run/mooncake_store_20261019/L3_5`。双机在 **A**：`pd_dsv4_run/unified_kv_pp_2node/runs/RB_{0bf,0,1,1page}` 和 `queue_rb_{1,2}.log`，还没拷回 B                                                                                                                                                           |

### 1.2 已完成阶段的结果

**阶段 0（单测基线）**。`run_suite.sh` 没设 `UNIFIED_KV_CONSERVE_POOL=0`，而本仓库跑单测的惯例是设上（见 `history_command`）。不设时 `get_unified_kv_config()` 解析默认环境就报 "pool conservation requires UNIFIED_KV=1"，两份基线各有约 300 个这类失败，会掩盖真实问题。所以按惯例重跑了一遍（变量从外部传入，脚本没改）：`old0` 2871 通过、105 失败；`up0` 2928 通过、148 失败，其中 46 个是上游 worktree 软链了旧 CMake 产物，FlashMLA 报 `extra_kv_wait` 参数不存在或断言失败（计划已预料）。不带该变量的 `old`、`up` 结果也留在 `logs/`。

**阶段 A（参照合并）**。按 §3.A 完成。实现时的取舍（都已在提交里）：

- `auto` 在 `gpu_worker.determine_available_memory` 的**开头**解析，也就是在 `profile_run` 之前，而不只是在显存预留估算之前：profile run 的假 decode 会创建 worker LRU，而 LRU 读淘汰策略。注册时（`_register_csa_staging_providers`）会再调一次，已经解析过就什么也不做，这样也覆盖了 elastic EP 不经过 `determine_available_memory` 的路径。
- `auto` 解析为 token 的前提，在设计文档列出的之外又加了两条：C4A 存储页是 16 行（P 端只认 `ROW_LAYOUT_DSV4` = 16 × (576 + 8)），以及 TMA 没被关掉（P 端要求 TMA）。否则会先解析成 token，再在配对时被 P 拒绝。淘汰策略只在解析为 token 时才从"未设置"改为 hot，回退到 page 时保持原值。是否显式设置过淘汰策略，记在新字段 `UnifiedKVConfig.eviction_policy_explicit`。
- DSV4 的按页路径只传 `step_page_bound`，**不传** `staging_units`：注册时对非 V3.2 模型拒绝 units > partitions，DSV4 的 workspace 每个事件就是一个分区，解码路径也假定一个分区装得下一个事件。
- `resolve_staging_decode_rows` 为 `max(1, min(max_num_seqs, max_num_batched_tokens // (1 + spec)))`。
- `UKV_PEER_FETCH_ABI_VERSION = 6` 只是 Python 侧的握手常量（P 的 host 与 MPS 子进程之间），扩展里没有对应的常量。
- ruff：仓库两侧本来就有大量既有问题；本次改动的文件没有新增 lint 问题，格式化只动了自己写的行。

**阶段 B（rebase）**。rebase 完成后 `diff(oracle, rebased)` 为空。rerere 在 M1 和 M4 自动复用了参照合并的冲突解法。M1 的 `base_scheduler.py` 采用本地结构；上游的尾页规则（非 DSV4 或开 archive 时强制 warm）以 `ProducerLayerGeometry.tail_always_warm` 的形式临时放进 M1、M2，M3 把规则改为无条件后删掉。提交说明的改动：M1 补了 ABI 6；M4 改写了 staging 那一条（不再说补齐到捕获档位，加上 `auto`）；M5 按 §3.B 加了 `wo_a` 一句。

**阶段 C（单机验证）**。

- L0：只有一侧改过的文件逐个比 blob，全部一致，唯一例外是 `vllm/models/deepseek_v4/nvidia/model.py`（D5）。range-diff 里只有冲突带来的差异和 A.3 的补入。
- L2：见 §1.1。
- L1（`new0`，同样带惯例变量）：3259 通过、115 失败。超出两份基线并集的有 5 个：
  - `test_pipeline_parallel.py` 4 个。M5 的测试夹具用 `SimpleNamespace(storage_block_size=16)` 当 layer spec，而上游的 `packed_layout()` 只保留 sparse main spec，夹具的层被过滤掉了。夹具改成真实的 DSV4 C4A `MLAAttentionSpec` 后 42 个全过。这个改动以 fixup 压进了 M5（新 M5 为 `5500443e07`），参照合并也按同样的改动重建为 `a610f19dfe`。冻结树只含 `vllm/`，不受影响，只更新了 `COMMIT` 里的哈希并重新同步。
  - `test_worker_lru_cpp.py::test_s3_capacity_one_reuses_inputs_beyond_legacy_event_ring[True]`。这是上游独有的测试；在上游 worktree 里单独跑，同样是 `[False]` 失败、`[True]` 挂住，属于上游测试的顺序或状态依赖，与合并无关。
- FP8 O 投影的算子级对照（`check_fp8_o_proj.py`，结果在 `logs/check_fp8_o_proj.log`）：取 Pro 第 0/1/30/31/60 层，TP4 切片经 DeepGEMM 整理为 (4, 1024, 4096)。FP8 对 bf16 的相对误差 2.67%，与"只把激活做 FP8 块量化"的参照（2.67%）相同，FP8 对该参照为 0.57%；FP8 模块上没有生成 bf16 缓存；不做 DeepGEMM 后处理的二维 `wo_a` 第一次调用就报错。
- `bench_peer_fetch_rows.py --verify`：计划里给的记录目录在上游的机器上，这里用 `L3_rec` 现录了一份（`UNIFIED_KV_MISS_RECORD_DIR`）。该脚本按第一轮的行数分配全部缓冲区，录到的各步行数不一（4、3、3…）时会报 "token_to_request must have one entry per token row"，所以在 `/tmp/l3_rec_rows3` 去掉第 0 步后再跑。结果：mode 6、mode 9 按页、mode 9 按 token 各 15,991 个远端选中**逐字节一致**；mode 9 的搬运字节是 mode 6 的 22%。
- L3（Flash，单机，P/D 各 TP4，`--max-num-seqs 128`；除 L3_3、L3_5 外都用 `unified_kv_pp_20261027/case.sh` 跑工作区代码。队列脚本 `queue_l3.sh`、`queue_l3b.sh`，判读脚本 `l3_report.sh`）：

| # | 用例 | 结果 |
|---|---|---|
| 1 | `L3_1`（`M2_pp1` 的配置，不设寻址方式和淘汰策略） | 4 个 D worker 都解析为 token + hot；arena 128 行 × 572 行，每事件 42.7 MiB，共 341.9 MiB（`M2_pp1` 是 4,896 MiB）；D 的 KV 468,989 token（`M2_pp1` 411,030，+14%）；第二次请求命中与 `M2_pp1` 相同（12,032 / 31,232 / 44,032）；TTFT 2.06 s、TPOT 10.4 ms、32×16K 墙钟 62.3 s（`M2_pp1` 2.07 s / 10.5 ms / 62.8 s）；跨启动 TV 第二次请求 0.041，第一次 0.195（12K 样本的首 token 近似平局，`M2_pp1` 启动内 tv@0 也是 0.427）。**通过** |
| 2 | `L3_2tok2` / `L3_2page2` | 计划里的 LongBench 回归要逐字比对 `tests/models/deepseek_v4/fixtures/unified_kv_longbench_v2_baseline.json`，**本仓库没有这个文件**，所以 `L3_2tok` / `L3_2page` 没有解码就退出了。改为：精度驱动 bs1（12K/32K/44K，64 token）加性能驱动 bs8（16 个 16K，8 并发，64 token），并设 `UNIFIED_KV_DEBUG_CHECK_FAULT=1`。两次都 0 fault；按页时 arena 128 行 × 512 页、每事件 612 MiB，D 的 KV 410,977 token（按 token 时 468,963）；两者命中和吞吐相同，按 token 对按页的 TV 为 0.029 / 0.050。**以 TV 衡量通过** |
| 3 | `L3_3`（`apc_restore_20261017/run_restore.sh L3_3 0 1` 加全页哈希，即 R2 的配置） | 第二次请求 P 命中 12,032 / 32,000 / 43,264（与 R2 相同）；restore 7/7 committed，0 拒绝；命中区间内的 C4A 页 15,792 / 42,000 / 56,784 页，0 差异。这个脚本不设 `--max-num-seqs`（vLLM 默认 1024），按 token 寻址时 arena 每卡 2.7 GB。**通过** |
| 5 | `L3_5`（即 `TAILW`） | 204 个（请求, 层, rank）的最后一页不满；这些尾页从未 miss，陈旧读取 0 次（`TAILW` 也是 0）。**通过** |
| 8 | `L3_8`（PP2×TP2，即 `M2_pp2`） | 4 个 READY（C4A 层数 10/10/11/11）；43 次 warm release 全部是 `ranks=[0, 1, 2, 3] expected=4`；token + hot；D 的 KV 895,850 / 757,856（`M2_pp2` 784,538 / 663,690）；性能相同。**通过** |
| 4 | `M3_S1rb` / `M3_MFrb`（单机 PP2×TP2，`headrb1`，`unified_kv_pp_20261027/runs`）与 `CKR_S1` / `CKR_S8_1`（单机 TP4，工作区，`mooncake_store_20261019/`；`queue_ck.sh` 加了 `CKR_` 前缀），由 `$S/queue_c_extra.sh store` 在阶段 E 后跑 | 都是 "auto -> token, eviction policy hot"。`M3_S1rb` 与 10-27 按页的 `M3_S1` 逐项相同：restore 10/10，66,740 / 173,240 / 244,240 页 0 差异，31,570 个 key、59,264 次 get 全部一致，store vs 本地 TV 0.062 / 0.041 / 0.045；`M3_MFrb` 16,384 / 20,480 = 期望，`pass`，检查点 10/10，TV 0.042 / 0.067；4 READY、quorum 全齐。`CKR_S1` 与 `CK_S1` / `CK2_S1` 逐项相同：119,756 / 310,856 / 438,256 页 0 差异，31,097 个 key、117,092 次 get 全部一致；`CKR_S8_1` 16,384 / 20,480，`pass`，检查点 10/10。**通过** |
| 6 | AgentX p128 单机（`$S/queue_c_extra.sh agentx`，`/dockerdata/agentx_repro/runs/sweep_headrb1_p128_{token,page}`；单机 `start_ukv_4p4d.sh` 加了 `headrb1` 与 `UKV_D_STAGING_ADDRESSING`） | 默认：auto → token，128 行 × 572 行、共 341.9 MiB；0 致命、0 抢占、0 handoff 失败；restore 1,124/1,124、导出 1,123/1,123、按步写 5,065/5,065；总复用 92.3%；992 个请求、511.9 tok/s、TTFT 127.0 s、ITL 45.1 ms。显式按页：128 行 × 512 页、**每分区 612.0 MiB**；30 min 发送窗口全程 0 次 fault 1002；0 致命、0 抢占；restore 1,001/1,001、导出 999/999、按步写 4,892/4,892；总复用 91.9%；869 个请求、470.2 tok/s、TTFT 154.9 s、ITL 39.8 ms。参照 `headck4`：92.1%、316 tok/s、33.7 s、206 ms。**通过** |
| 7 | V3.2 REAP 回归 | **没跑**：A、B 上都没有 V3.2 / REAP 检查点，也没有 `/dockerdata/perf_sweep/regress/fixtures_reap`（V3.2 的工作在别的机器上） |

**阶段 D（双机准备）**。按 §3.D 完成。A 上的脚本与 B 的已跟踪版本完全一致（只是缺一个 HTML 报告），不需要备份。§4.4 的 8 项指纹两边一致。两台机器都没有重启过，上次跨机运行在 10-29 23:40，所以没有重跑 NCCL 自检。

**阶段 E（已完成的部分，结果在 A 的** `runs/`**）**。精度同时看 `score_longbench.py` 的严格和宽松（`--lenient`）口径；严格口径会漏掉 `**(C)`** 这种写法。

| 层   | 用例                                                                                                                                     | 结果                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| --- | -------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R0  | `RB_0bf`                                                                                                                               | 每卡权重 102.24 / 99.41 GiB，KV token 数与 M5b 原生逐个相同；TTFT 5.14 s、TPOT 17.2 ms、32×16K 墙钟 165.3 s（M5b 5.13 / 17.2 / 165.3）；严格 21/21、宽松 24/23（`M5b_1L` 严格 20/18、宽松 22/20）；启动内 TV 0.060（M5b A/A 0.060）。**通过**                                                                                                                                                                                                                                                                                                                                                                                                                        |
| R0' | `RB_0`                                                                                                                                 | 启动日志（两段）有 "wo_a checkpoint dtype F8_E4M3: fp8 block quant"，P 选了 `DeepGemmFp8BlockScaledMMKernel`；`O_PROJ=1` 下没有任何报错（D7 检查在 profiling 时就会触发，说明 `wo_a` 是三维 FP8）；可用 KV 每卡多约 0.9 GiB（P 22.39 对 21.48，D 19.51 对 18.58），即没有 bf16 缓存。TTFT 4.66 s（比 bf16 快）、TPOT 17.4 ms、墙钟 149.9 s。宽松 23/24（`RB_0bf` 24/23）；**严格只有 16/17，可解析 22/32**，原因是 FP8 路径更常写成 `**(C)`**。与 `RB_0bf` 的 TV 为 0.27 / 0.28（数值路径不同，计划预期高于 A/A）。**按宽松口径通过**                                                                                                                                                                                                        |
| R1  | `RB_1`                                                                                                                                 | 8 个 READY，两段各 15 个 C4A 层；101 次 warm release 全部 `ranks=[0..7] expected=8`；8 个 worker 都是 "auto -> token, eviction policy hot"，copy mode 9；arena 64 行 × 1084 行，每分区 40.5 MiB，每卡 324 MiB（M5b 为 3,672 MiB）；D 可用 KV 19.2 GiB（M5b Unified KV 为 15.0），KV 307,439 / 303,821 token；第二次请求 32/32 命中到 prompt 边界（256 对齐）；0 fault、0 次非法访问、0 孤儿、当天 0 条 Xid；TTFT 7.42 s、TPOT 20.8 ms、墙钟 283.8 s（M5b Unified KV 为 7.17 / 21.3 / 289.4）。宽松 25/**18**（`RB_0` 23/24），第二次请求差 6，超出 ≤ 2/32 的判据；但与 `RB_0` 的 TV 为 0.068 / 0.057，在 A/A 水平，旁证见下一行                                                                                                       |
| R1p | `RB_1page`                                                                                                                             | 按页（行数 64 = max_num_seqs，不补齐），64 行 × 768 页，每卡 3,672 MiB，D 可用 KV 15.93 GiB；8 个 READY，101 次 quorum 全齐，32/32 命中到边界，0 fault；性能与 `RB_1` 相同；宽松 24/24；与 `RB_1` 的 TV 为 0.050 / 0.054。`RB_1` 和它只差寻址方式，所以 `RB_1` 第二次请求的 18 判为样本噪声。**通过**                                                                                                                                                                                                                                                                                                                                                                                              |
| R2  | `RB_2`（第三个会话；原定的 fault 检查在 PP 下死锁，见 §1.3 第 8 条，去掉后重跑）                                                                                  | 8 个 D worker 都是 "256 slots x 15 CSA layers x 64 ids"，fill 自动为 inline；8 个 READY，两段各 15 层；101 次 quorum 全部 `ranks=[0..7]`；第二次请求命中与 `RB_1` 逐条相同；关停前 0 条错误，0 孤儿，运行期两机 0 条 Xid；D 的可用 KV、token 容量与 `RB_1` 相同（token buffer 从 KV 池按请求分配 16 块，不改池大小）。宽松 24/22、严格 14/14（可解析 22/23）；TV 对 `RB_1` 0.070 / 0.053，对 `RB_1page` 0.067 / 0.061（`RB_1` 对 `RB_1page` 0.050 / 0.054）。单流 TTFT 基线都是约 6.8 s（`RB_2` 4 个里有 2 个约 9 s 的离群，`RB_1` 有 1 个），TPOT 21.2 ms（`RB_1` 20.8、`RB_1page` 20.6，bs1 下约 +2%），32×16K 墙钟 284.4 s。**通过**                                                                                                                  |
| R2  | `RB_2rec`（观测；`RB_2rec_bs8` 是门槛设为 8 的第一次，D 的批始终只有 1–2 个请求，窗口没打开）                                                                        | 7 个窗口 × 8 个 rank 共 56 行 `UKV token buffer window`：全部 `hits > 0`，各窗口命中率 44–57%，合计 12,078,146 个远端 token 中 6,160,739 个命中（51.0%），`fill_mismatch` **全为 0**，`detect_rows` 每窗口 960（64 步 × 15 层 × 1 行）；其余判据同 `RB_2`。**通过**                                                                                                                                                                                                                                                                                                                                                                                                         |
| R3  | `RB_3S1`                                                                                                                               | store 命中 = 本地 12,032 / 31,232 / 44,032；125,960 / 326,960 / 460,960 页 0 差异；43,670 个 key 写入、167,536 次 get 全部等于 put，0 put/get 失败；restore 10/10（与 M5b 完全相同）；store vs 本地 TV 0.175 / 0.049 / 0.042（12K 前 3 个 token 相同、页逐字节一致，单样本近似平局；M5b 0.035 / 0.034 / 0.059）。**通过**                                                                                                                                                                                                                                                                                                                                                           |
| R3  | `RB_3S5b`                                                                                                                              | 34,088 页不同，恰在第 1–30 组；428 次 get ≠ put；0 put/get 失败（M5b 45,776 页、4,912 次：token buffer 让约一半远端 token 不再换页，15 s 延迟窗口内的回写变少）。**反例成立**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| R3  | `RB_3MF`                                                                                                                               | B 的 store 命中 16,384 / 20,480 = 期望，`pass: true`；A 的检查点 10/10、0 放弃；B vs 从头算 TV 0.032 / 0.095。第二篇 B 段 34.6 s（M5b 3.2 s）：P 两段对新 token 数做 TileLang JIT（`mhc_pre_big_fuse_with_norm_tilelang`，第 0 段 16:39:03–11、第 1 段 16:39:19–28，PP 下串行叠加），与 Unified KV 无关。**通过**                                                                                                                                                                                                                                                                                                                                                               |
| R3  | `RB_mt`                                                                                                                                | chat 第二轮 store 命中 12,288 / 31,744 / 44,544、tools 12,800 / 32,000 / 44,800（= 回答边界），thinking 12,032 / 31,232 / 44,032（= prompt 边界），与 M5b 逐个相同；重算对照 0/0；90,786 个 key 写入、509,440 次 get 全部一致；第二轮 store vs 重算 TV 7/9 在 0.010–0.066，thinking 12K / 32K 0.170 / 0.220（首 token 相同，近似平局）。R3 四个用例都 8 READY、quorum 全齐、0 错误、0 孤儿，R2–R3 期间两机 0 条 Xid。**通过**                                                                                                                                                                                                                                                                              |
| R4  | `RB_acc`（全栈：FP8 + token 寻址 + TB256 + store）                                                                                            | 8 READY，101 次 quorum 全齐，命中与 `RB_1` 逐条相同；store 导出 170 / 170 完成（72 次 `covered_at_handoff` 跳过）；宽松 25/25、严格 17/18（`RB_0` 23/24、16/17；`M5b_2L` 23/21、19/16）；两次请求选项一致 25/32（M5b 原生 24/32）；TV 对 `RB_0` 0.060 / 0.069、对 `RB_2` 0.059 / 0.068；性能 6.87 s / 21.2 ms / 285.0 s。restore 101 次 prepared、73 次 committed、28 次 `remote_cancelled`（32×16K 段 prepare 约 8.5 s 时 D 端取消），`RB_1`、`RB_2` 和旧树 `M5b_2` 都是同样的 28 次，属既有行为。**通过**                                                                                                                                                                                                       |
| R5  | `RB_stress`（30 min，32 并发，store + TB256 + FP8，`UKV_SYNC_TRACE=producer PHASES=none` + `UKV_PP_BCAST_TRACE`）                             | 1,405 个请求 **0 错误**，196.9 tok/s，TTFT p50 7.8 s，TPOT p50 71.4 ms（`M5b_2s` 没开 store：283 个，35.8 tok/s，222.8 s，22.2 ms；开 store 后 P 不再饱和，瓶颈转到 D 的 32 路并发解码，与 `M4_stress` 同形态）；1,406 次 warm release 全部 `ranks=[0..7]`；广播逐条配对 D 每个 TP 35,935 次、P 每个 TP 567 次，**0 不一致**；store 导出 2,564 / 2,564，0 次 TRANSFER_FAIL；restore 1,306 次 prepared、1,160 次 committed、211 次 `remote_cancelled`、35 次 timeout（回退重算，请求仍成功）；运行期 0 次非法访问，MPS 无 fatal，R4–R5 期间两机 0 条 Xid，0 孤儿。**通过**                                                                                                                                                                |
| R5b | `RB_stress_tb512`                                                                                                                      | 1,605 个请求 0 错误，226.6 tok/s，TTFT p50 6.94 s，TPOT p50 71.5 ms；1,606 次 quorum 全齐；广播配对 D 每 TP 36,364、P 688，0 不一致；导出 3,117 / 3,117；restore 1,513 / 1,606 committed（91 次 `remote_cancelled`、2 次 timeout）；0 非法访问，0 孤儿，无新 Xid。对 `RB_stress`：TPOT 不变，请求数 / 吞吐 +14%、TTFT −11%，但差异来自 P 端（restore 提交率 94% 对 89%），D 的单步时间不受槽数影响，单次运行不足以归因。显存：512 槽每请求从 KV 池占 32 块（256 槽 16 块），目录表约 6 MB，D 的 KV 池大小不变。命中率见下一行。**通过**                                                                                                                                                                                                                     |
| R5b | `RB_2rec512`（观测，`RB_2rec` 换成 512 槽）                                                                                                    | 56 行窗口：12,284,508 个远端 token 命中 8,682,406 个（**70.7%**，256 槽 51.0%），因无可淘汰槽位丢弃的从 1,902,724 降到 41,811，`fill_mismatch` 0；bs1 下 TPOT 21.2 ms 不变（远端取数不是这个批大小下的瓶颈）；8 READY、43 次 quorum 全齐、0 错误、0 孤儿                                                                                                                                                                                                                                                                                                                                                                                                                                |
| R5c | `RB_stress_bf`（可选，去掉 FP8）                                                                                                              | 1,616 个请求，**4 个错误**，227.2 tok/s，TTFT p50 5.75 s，TPOT p50 74.1 ms；其余同 R5（1,613 次 quorum 全齐、广播配对 D 35,820 / P 745 次 0 不一致、导出 3,135 / 3,135、0 非法访问、0 孤儿；19:27 的 4 条 Xid 是 19:25:13 关停之后的 ATOMIC 型）。4 个错误都是客户端 `ClientPayloadError`：代理（`toy_proxy_server.py`）在复用的 keep-alive 连接上向 D 发请求时，在 `_receive_response_headers` 读到 `httpcore.ReadError`，即 D 的 uvicorn 恰在空闲 5 s（`VLLM_HTTP_TIMEOUT_KEEP_ALIVE`）后关掉了这条连接；请求没进到 D（D 日志无记录），代理已回 200，所以客户端看到分块传输不完整。属测试代理的连接池竞争，与引擎无关。FP8 的贡献：D 的 TPOT 71.4 ms 对 bf16 74.1 ms（−3.7%）；每卡 KV 多约 0.9 GiB（P 22.38 对 21.48、D 19.2 对 18.26 GiB，D 307,439 对 292,423 token）。吞吐、TTFT 受 P 端排队主导，不用于归因 |
| R6  | AgentX r1（`/dockerdata/agentx_repro/runs/sweep_headrb1_2node_pro_pp2tp4_r1`，`queue_rb_agentx.sh`，P / D 0.92 / 0.90、`UKV_D_CAPTURE=64`） | `status: completed`，**0 致命**，0 profiling 错误，handoff 各项失败 0；restore 401/401；导出 400/400（handoff 覆盖 99.8%）；闸门 3,200 次全部 0 s、0 过期；按步写 2,522/2,522；发送窗口总复用 **73.5%**（本地 1.7% + store 71.8%；Flash 双机 92.0% 仅作参考）；335 个请求，157.1 tok/s，TTFT 均值 / p50 150.6 / 163.2 s，ITL 均值 / p90 65.3 / 83.1 ms；P / D KV 均值 42.0% / 11.5%（发送窗口内 P 84%、p99 99.5%）；store 峰值 116 GB / 5.25 M key；预热 65 个请求用了 54 min。**P 抢占 20 次**（D 0 次），不满足 "0 抢占"：输入均值 99K、p90 181K、最大 249K token，Pro 每卡只剩约 22 GiB 做 KV，P 的 KV 在发送窗口内基本占满，属容量问题而非正确性问题                                                                                                             |
| R6  | AgentX r2（`..._r2`）                                                                                                                    | `completed`，0 致命，0 profiling 错误，handoff 失败 0；restore 388/388；导出 386/386（覆盖 99.5%），另有 1 个请求（56,064 token）在 handoff 和完整导出两次因 `unpinnable_page` 跳过（P 已回收它的部分页，导出 fail-closed）；闸门 3,088 次全部 0 s；按步写 2,524/2,524；总复用 **76.2%**（本地 1.8% + store 74.4%）；322 个请求，155.0 tok/s，TTFT 均值 / p50 156.2 / 161.8 s，ITL 均值 / p90 64.3 / 81.9 ms；P / D KV 均值 41.9% / 11.4%；**P 抢占 20 次**、D 0 次（同 r1）。两次结果在同一水平，作为 Pro 的 AgentX 基线                                                                                                                                                                                                            |

### 1.3 新会话需要注意的事

1. **从 B 启动 A 上的队列**：要用 `setsid`，并把整条命令的输入输出都重定向，ssh 加 `-n`，否则 SSH 会话一直不返回（命令见 §3.E）。
2. **等待 A 上的队列**：不要用 `ssh A 'pgrep -f "bash queue_rb.sh"'`。远端 `bash -c` 的命令行本身就含这个字符串，会匹配到自己（第二个会话因此空等了一个多小时）。看 `runs/queue_rb_N.log` 里的 `queue done`，或者先取 PID 再 `kill -0`。
3. 跑单测要带 `UNIFIED_KV_CONSERVE_POOL=0`（仓库惯例），比较用 `logs/{old0,up0,new0}.fail`。
4. 精度一律同时报严格和宽松两种口径。FP8 路径在严格口径下会因为格式偏低。
5. V3.2 / MiniMax M3 的按页 arena 现在按 `max_num_seqs` 定行数。`pd_dsv32_run/run_dsv32_pd.sh` 没设 `--max-num-seqs`，H20 上 vLLM 默认 1024，arena 约为 1024 × 256 页 × 41,984 B ≈ 11 GB/分区（8 个分区约 88 GB），会起不来。跑 L3 #7 时要显式设 `UNIFIED_KV_STAGING_MAX_DECODE_ROWS`（或 `--max-num-seqs`），并记录 arena 显存的变化。D1 已经接受了"会变化"，但这个量级要在汇报里点出来。
6. `bench_peer_fetch_rows.py --verify` 需要各步行数相同的记录（见 §1.2 阶段 C）。
7. `history_command` 还没有追加本次的任何命令，阶段 F 统一补。
8. **PP > 1 时不能设** `UNIFIED_KV_DEBUG_CHECK_FAULT=1`（2026-10-30 第三个会话，用户决定在 PP 用例里去掉）。M5 在 PP 下把 fault 共识放在 world group 上做 gloo all-reduce（`gpu_model_runner.py` 约第 5596 行），位置在非最后一段返回 `IntermediateTensors`、由 `gpu_worker` 发出激活之前，所以第 0 段卡在 all-reduce、第 1 段卡在接收，第一个真实解码步必然死锁（profile / dummy run 不走这段，启动正常）。rebase 前的 `1c8f3cbb55` 里代码相同，以前的 PP 用例都没开过这个开关。现场在 A 的 `runs/RB_2_checkfault_deadlock`（`sample_tokens` RPC 300 s 超时；框架报 7/8 READY 是因为 B 上一个卡死的 worker 的 READY 行到关停时才并入日志，8 个其实都 READY 了）。不开这个开关时 D 端不读 fault 状态，R1 的 "0 fault" 指的是没有连接器 fault 和运行期错误。这是 M5 的已知缺陷，阶段 F 汇报
9. token buffer 的命中/填充计数只在 miss record 窗口转储时打到日志（`UKV token buffer window: hit_rate=... totals=...`），运行时没有其他出口；为此在 `queue_rb.sh` 加了观测用例 `RB_2rec`（`RB_2` 的配置 + 短精度/性能负载 + miss record，批大小 ≥ 8 时录 64 步）

### 1.4 下一步

2026-10-31 用户已决定：
- 记录与测试框架改动作为第 6 个提交 `exp(unified-kv): validate the rebase onto transfer_opt on DeepSeek V4 Pro` 加在 `ukv/rebased` 上（本文所在的提交）：`run_pd_2node.sh`、`queue_rb.sh`、`queue_rb_agentx.sh`、`mooncake_store_20261019/queue_ck.sh`、`$S/` 下的脚本（不含 `logs/`）、本文、`PLAN_mooncake_store_unified_kv.md` §9.19。`history_command` 不进仓库；`unified_kv_pp_20261027/report_unified_kv_pp.html` 在 10-30 17:05 被会话外修改过，不属于本次改动，没有提交。`ukv/rebased` 比 `origin/unified_kv_deepseekV4_flash`（= `transfer_opt` `45aa992b85`）多 6 个提交、少 0 个。
- 临时分支、worktree、A 上的 `trees/headrb1*` 与 `RB_2rec*/miss_record`（各 33 GB）全部保留。
- `unified_kv_deepseekV4_flash` 改指向 `ukv/rebased`（§7）：在 `ukv/rebased` 上执行 `git branch -f unified_kv_deepseekV4_flash ukv/rebased && git switch unified_kv_deepseekV4_flash`（不用 `reset --hard`，以免丢掉工作区里会话外的 HTML 改动）；主工作区现在在这个分支上，比 `origin` 多 6 个提交、少 0 个，未 push；rebase 前的历史在 `backup/ukv-dsv4-flash-pre-rebase-20261030`（`1c8f3cbb55`）。

仍待用户决定：
- 是否 push（快进）。
- PP 下 fault 共识死锁要不要在产品代码里修（§1.3 第 8 条给了两种方向）。

以下是第二个会话写给第三个会话的步骤，已全部执行，保留作记录：

1. 先核对状态：`git branch --show-current` 应为 `ukv/rebased`；`git diff --quiet tmp/merge-oracle ukv/rebased && echo same`；两台机器 8 卡空闲；§4.4 的 `headrb1` 指纹两边仍为 `a25da86ef97c51ba`。
2. 阶段 E 从 R2 继续：`RB_2` → R3（`RB_3S1 RB_3S5b RB_3MF RB_mt`）→ R4 `RB_acc` → R5 `RB_stress` → R5b `RB_stress_tb512` →（可选）R5c `RB_stress_bf` → R6（AgentX，变量名见 §3.E 的 R6 一行，与最初的写法不同）。每层跑完先分析、向用户汇报，再继续。`queue_rb.sh` 里已经有 R0–R5 的全部用例。
3. R1 的精度：本会话判为噪声。如果用户要更确定的结论，可以补跑 `RB_0a`（原生 + P 前缀缓存，`queue_rb.sh` 已定义）或再跑一次 `RB_1`。
4. 阶段 E 之后，等 B 空出来再补 C 的非必须项：#4 store 导出（在按 token 寻址下重跑 export_driver + analyze_export，以及 handoff 导出和按步写入的配置）、#6 AgentX p128（单机，默认按 token 跑 30 分钟以上，再显式按页跑一次）、#7 V3.2 REAP 回归（注意 §1.3 第 5 条）。
5. 阶段 F（§4）。

### 1.5 已完成的压缩（rebase 前）

| 里程碑 | 提交 | 树等于原提交 | 原提交数 | 内容 |
|---|---|---|---|---|
| M1 前缀缓存 | `d851be127f` | `f503fd47f4` | 3 | 守恒池下的 producer 前缀缓存：C4A 发布前置换、按 (group, block) 失效、守恒恢复 |
| M2 store 导出 | `b045554126` | `147a172010` | 8 | Mooncake store 导出（M1/M2 阶段） |
| M3 尾页修复 | `56cd6830a1` | `c7664ddd04` | 6 | 稀疏 window tail；最后一个不完整的 prompt 页始终 warm；miss trace 修复 |
| M4 p128 规模化 | `559f9979d2` | `47a35d0014` | 8 | handoff 时导出、checkpoint 按步写入、环形队列/行元数据容量、staging 按 `max_num_seqs` 定尺寸 |
| M5 PP | `90be87d590` | `1c8f3cbb55` | 2 | 流水线并行（WIP），以及 `wo_a` 按 checkpoint 的 dtype 选择量化方法 |

这些是 `ukv/squashed` 上的提交；rebase 后对应 §1.1 的五个提交。

## 2. 已定决策

### 2.1 原理（为什么这样做）

1. **只合并相邻提交的压缩不会冲突。** 每个新提交的树等于原来这一组最后一个提交的树，可以用树哈希相等来证明没有丢内容。这一步已经做完。
2. **rebase 的冲突次数取决于重放了多少个补丁。** `unified_kv/config.py` 被 10 个本地提交改过；先压缩成 5 个里程碑，冲突最多只需要解决 5 次。
3. **用一次合并的结果做参照答案。** 最终的文件树应该等于“公共祖先、上游末端、本地末端”的三方合并，与走 rebase 还是 merge 无关。先做一次合并得到参照树 T，所有语义决策都在 T 里一次做完。rebase 时，在本地最后一次修改某文件的那个里程碑上直接取 T 的版本。rebase 结束后 `diff(T*, HEAD)` 为空，就证明结果正确。
4. **用失败集合做对比，而不是要求全绿。** 两边都有既有失败，判据是：新的失败集合 ⊆ 上游失败集合 ∪ 本地失败集合。
5. **原生扩展要一起重建，进程要一起重启。** 只检查扩展里有没有某些符号，发现不了“旧二进制配新 Python 代码”这种组合。
6. **多个机制叠加时，一次只加一个变量。** 端到端每层只多打开一个变量，并以上一层的结果作对照。DSV4 的稀疏 top-k 选择会放大很小的数值差异，所以精度只比“水平”，不比逐 token。

### 2.2 决策清单

| # | 问题 | 决策 |
|---|---|---|
| D1 | staging decode 行数（上游按字节预算反推 vs 本地补齐到 CUDA graph 档位） | 按 `PLAN_staging_dsv4_token_default.md` 处理：DSV4 consumer 的 `UNIFIED_KV_STAGING_ADDRESSING` 默认取 `auto`，满足前置条件时解析为 token + hot；按页路径的行数取 `max_num_seqs`，不再补齐；DSV4 的按页路径补上每步页数上界 `step_page_bound`；字节预算只作上限；`num_speculative_tokens` 透传。该文档 §6 的 5 个待确认项按文档自己的提议处理：`auto` 时把淘汰策略默认改为 hot；前置条件不满足时回退到按页并输出 warning；接受 V3.2/M3 arena 显存的变化；透传 spec；部分行拷贝带宽偏低的问题留作后续优化 |
| D2 | 最后一个不完整的 prompt 页 | 采用本地规则：在 `finalize_warm_pages` 里对所有模型无条件强制 warm，删掉上游 `5a7cd31c02` 的 `pin_tail` 块（包括其中对 DSV4 的豁免） |
| D3 | CUDA 写回环形队列 | 冲突块采用上游的按窗口发布结构，把本地的 `(layer << 26) \| block` 编码移进 `ukv_writeback_note_swapped_block(args, layer, block)`；`ukv_writeback_publish_window` 增加 `layer` 参数，调用点传入 `current_layer`（**已完成**） |
| D4 | ABI | `UKV_PEER_FETCH_ABI_VERSION` 从 5 升到 6，归入 M1 |
| D5 | DeepSeek-V4-Pro 的 FP8 `wo_a` 权重 | **保留本地方案**：M5 的 `quant_config.py` 按 checkpoint 的 dtype 把 Pro 的 `wo_a` 建成带 `weight_scale_inv` 的 FP8 块量化参数。**删掉**上游 `510b30de17` 在 `vllm/models/deepseek_v4/nvidia/model.py` 里的加载时反量化（`pending_wo_a`、`_dequant_fp8_wo_a`），归入 M5。两者并存时，上游会把 bf16 写进 FP8 参数，Pro 输出就是错的 |
| D6 | Pro 的 `wo_a` 计算路径 | **直接用 FP8 计算，不再转 bf16**：P 和 D 都设 `VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=1`、`VLLM_USE_DEEP_GEMM=1`，走 DeepGEMM 的 `fp8_einsum`。P 端整体把 dense FP8 linear 切到 DeepGEMM（`--linear-backend deep_gemm`，预热用 `relax`），不改产品代码；如果 P 的 TTFT 明显变差，先汇报，再讨论“只给 `wo_a` 单独做 DeepGEMM 布局” |
| D7 | O 投影的 fail-closed 检查 | **加**，放在 M5：`O_PROJ=1` 时，如果 `wo_a` 不是 FP8、没有 `weight_scale_inv`，或者不是三维 DeepGEMM 布局，第一次调用（启动时的显存 profiling 就会触发）就报错并说明原因 |
| D8 | token buffer | 槽位数用 256 跑完整的阶梯；另外加跑一次 512 做对比（§6 的 `RB_stress_tb512`） |
| D9 | CMake 构建的扩展 | 双机验证前完整重编一次（上游改了 FlashMLA 的打包补丁和 MiniMax M3 的融合 kernel）。上游没有改 `requirements/`、`setup.py`、`pyproject.toml` |

**D5–D7 的背景**：DSV4 的 `wo_a` 用在分组矩阵乘（einsum）里。`VLLM_DSV4_USE_DEEP_GEMM_O_PROJ` 选择计算路径：

- `=1`**（环境变量默认值）**：走 DeepGEMM `fp8_einsum`，权重、激活都是 FP8。
- `=0`：走 bf16 einsum。FP8 的 `wo_a` 会在第一次使用时转成 bf16 并缓存（`ops/o_proj.py::_get_cached_wo_a_bf16_for_dsv4_cuda`）。

仓库所有启动脚本都设成 0，因为 Flash 的 `wo_a` 在 checkpoint 里是 bf16，用不了 FP8 kernel；Pro 沿用这些脚本，所以以前也走 bf16。要让 `fp8_einsum` 能直接用 `wo_a`，FP8 linear 必须走 DeepGEMM 后端：它的 `process_weights_after_loading` 会调用 `deepgemm_post_process_fp8_weight_block(is_bmm=True)`，把权重整理成 `(g, r, d)` 三维布局，并把缩放因子转成 DeepGEMM 格式。D 端早已是 `VLLM_USE_DEEP_GEMM=1` 加 `--linear-backend deep_gemm`；P 端原来是 Triton。这个组合在仓库里从没跑过。**Flash 绝不能打开** `O_PROJ=1`**。**

## 3. 执行阶段

| 阶段 | 内容 | 机器 | 预计时间 |
|---|---|---|---|
| 0 | 旧本地分支和上游的单测基线（可以和 A 并行） | B | 1–2 h |
| A | 完成参照合并 | B | 3–5 h |
| B | rebase | B | 1–2 h |
| C | 单机验证 L0–L3 | B | 4–8 h |
| D | 双机准备：冻结新树、同步、改测试框架 | B → A | 1–2 h |
| E | 双机逐层用例 | A + B | 9–12 h |
| F | 记录、回传、收尾 | A + B | 1 h |

### 3.0 阶段 0：单测基线（与阶段 A 并行）

两个基线都在独立的 worktree 里运行，不碰主工作区。**旧本地分支的基线必须在阶段 C 把新** `.so` **装进 site-packages 之前跑完**，因为它依赖现在装着的 10-19 版扩展。

```bash
S=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/rebase_transfer_opt_20261030
mkdir -p $S/logs
# 旧本地分支：worktree 已存在，用 site-packages 里 10-19 版的扩展；GPU 0-1
cd /dockerdata/wt-ukv-old && CUDA_VISIBLE_DEVICES=0,1 nohup bash $S/run_suite.sh /dockerdata/wt-ukv-old old > $S/logs/old.nohup 2>&1 &
# 上游：新建 worktree，在里面 in-place 编译三个扩展，用 PYTHONPATH 让它们优先于 site-packages；GPU 2-3
bash $S/mkwt.sh /dockerdata/wt-ukv-up transfer_opt
cd /dockerdata/wt-ukv-up
for d in unified_kv_peer_fetch unified_kv_lru unified_kv_detect; do
  (cd csrc/$d && TORCH_CUDA_ARCH_LIST=9.0 /dockerdata/vllm-unified-memory-pool/.venv/bin/python setup.py build_ext --inplace) || echo "BUILD FAILED $d"
done
export PYTHONPATH=/dockerdata/wt-ukv-up/csrc/unified_kv_peer_fetch:/dockerdata/wt-ukv-up/csrc/unified_kv_lru:/dockerdata/wt-ukv-up/csrc/unified_kv_detect
/dockerdata/vllm-unified-memory-pool/.venv/bin/python -c "import vllm, unified_kv_peer_fetch as m; print(vllm.__file__, m.__file__)"   # 两个路径都应在 wt-ukv-up 下
CUDA_VISIBLE_DEVICES=2,3 nohup bash $S/run_suite.sh /dockerdata/wt-ukv-up up > $S/logs/up.nohup 2>&1 &
```

说明：

- 如果 `unified_kv_lru` 或 `unified_kv_detect` 目录里没有 `setup.py`，按该目录 README 或 `unified_kv_peer_fetch/setup.py` 的方式编译。
- 上游 worktree 里软链的 CMake 产物（`vllm/*.so`）是旧版本，依赖新 FlashMLA 补丁的 V3.2 测试会在上游基线里失败。这类失败会被算进基线，可能掩盖新树在同一批测试里的问题，比较时要单独看这些用例。
- 参考值：本地上次是 2231 个通过、44 个既有失败；上游在它改动的 12 个文件里有 130 个既有失败，`test_unified_kv_peer_fetch.py` 108 个通过、6 个跳过。

### 3.A 阶段 A：完成参照合并

#### A.1 已解决的 4 个文件：核对后 `git add`

| 文件 | 已做的解决 |
|---|---|
| `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` | 冲突块取上游；`ukv_writeback_note_swapped_block(args, layer, block)` 先做可编码判断（`layer < UKV_SWAPPED_RING_MAX_LAYERS`，且 block < 2^26），不可编码的计入丢弃计数 `ring + 1`，可编码的写入 `(layer << UKV_SWAPPED_RING_BLOCK_BITS) \| block`；`ukv_writeback_publish_window` 增加 `uint32_t layer` 参数，调用点传入 `current_layer`。本地在 `prefill_start_worker` 里的 `TORCH_CHECK`（层数 ≤ 32、块数 ≤ 2^26）已自动合并 |
| `vllm/distributed/.../nixl/base_scheduler.py` | 保留本地版本，删掉上游的 `pin_tail` 块（D2） |
| `vllm/v1/unified_kv/peer_fetch.py` | 两段都保留：上游的 `copy_mode = _resolve_copy_mode(...)` 和 token 寻址校验，加上本地的 `conserve_pool` / `row_metadata_arena_bytes(...)`；注册载荷里这 4 个量都有用到 |
| `vllm/v1/unified_kv/config.py` | 3 个冲突块都取并集：上游的 `_TOKEN_BUFFER_FILLS`（含 `auto`）、`_STAGING_ADDRESSINGS`、`_DEFAULT_PEER_FETCH_COPY_MODE = 9`、`token_buffer_fill = "auto"`、`_validate_staging_addressing()`，加本地的 `_STORE_GENERATED`、`STORE_EXPORT_TAIL_INTERVAL`、全部 store 导出字段与校验、`archive_transport_enabled`。D1 的改动还没做（见 A.2） |

用 `git diff transfer_opt -- <file>` 和 `git diff ukv/squashed -- <file>` 各看一遍，确认两边的意图都在，然后 `git add` 这 4 个文件。

#### A.2 staging 相关的 8 个冲突文件（按 D1 实现）

设计以 `PLAN_staging_dsv4_token_default.md` 的 §3–§5 为准，下面只列每个文件的冲突点和要做的改动。

| 文件 | 冲突点 | 改动 |
|---|---|---|
| `vllm/v1/unified_kv/config.py`（冲突已解决，继续改） | — | `UnifiedKVStagingAddressing` 和 `_STAGING_ADDRESSINGS` 加入 `auto`，并改为默认值（`_parse_unified_kv_config` 里 `UNIFIED_KV_STAGING_ADDRESSING` 的默认也改成 `auto`）；`_validate_staging_addressing` 只对显式的 `token` 做 fail-closed，`auto` 不报错；`token_staging` 在解析前对 `auto` 返回 False；新增进程内配置覆盖接口，用 `dataclasses.replace` 生成新配置、替换 `_CACHED_CONFIG`，与 `reset_unified_kv_config_cache` 配套 |
| `vllm/v1/unified_kv/staging.py` | 3 块：文档字符串、`max_decode_rows < 0` 的校验、`per_request_cap` / 按预算反推行数 | 删除按页路径“`max_decode_rows == 0` 时按预算反推”的分支，要求 `max_decode_rows > 0`；`staging_max_bytes: int \| None`，为 None 时 `cap_pages = required_pages`，两条路径一致；按 token 路径 `decode_rows = max_decode_rows`；删除本地 `max_decode_rows_per_step` 的捕获档位补齐（函数要么删掉，要么改成不补齐，调用方一并修改）；`num_speculative_tokens` 在两种寻址下各只计一次 |
| `vllm/v1/unified_kv/staging_registry.py` | 3 块：import（`max_decode_rows_per_step` 和 `worker_workspace_layout`）、`staging_addressing_kwargs` 和 `resolve_staging_decode_rows`、注册日志 | 两个函数都保留：`resolve_staging_decode_rows(vllm_config)` 改为 `STAGING_MAX_DECODE_ROWS > 0` 时用它，否则取 `min(max_num_seqs, max_num_batched_tokens // (1 + num_speculative_tokens))`，不补齐；`staging_addressing_kwargs` 去掉 `max_num_seqs` 参数，行数一律显式传入；新增 `auto` 解析函数，依据 KV spec（所有部分驻留 C4A 主 cache 都是 `model_version="deepseek_v4"`）和前置条件得出 `(staging_addressing, eviction_policy)`；注册日志保留本地格式（行数 × 页数、每事件和总 MiB），再加上寻址方式 |
| `vllm/v1/worker/gpu_worker.py` | import | 两边的 import 都保留；在显存预留估算**之前**完成 `auto` 解析（它是最早的读取者）；估算时传入 `max_decode_rows=resolve_staging_decode_rows(...)`、`num_speculative_tokens`、`addressing`、`units` |
| `vllm/v1/worker/gpu_model_runner.py` | import | 两边的 import 都保留；注册时传入与预留完全相同的参数 |
| `tests/v1/unified_kv/test_staging.py` | import | 两边的用例都保留；按 staging 文档 §5 补：两种寻址的几何计算、`staging_max_bytes=None` 时精确定容、显式上限不够时报 `StagingOverflowError`、spec 只计一次 |
| `tests/v1/unified_kv/test_staging_registry.py` | 本地的 `test_staging_decode_rows_follow_max_num_seqs_unless_set` 和上游的 token fixture | 都保留；本地用例的期望值从 `(0, 120)` 改为 `(0, 115)`；上游依赖“按预算反推行数”的用例（例如 `estimate(partitions=8, units=16)`）按新语义改写；补：两种寻址下预留估算都等于注册后的 arena 字节数，`max_num_batched_tokens` 收紧行数的情况 |
| `README_UNIFIED_KV.md`、`docs/design/unified-kv-conserve-pool-writeback.md` | 环境变量表、配置校验段落 | 取并集后按新语义改写 `STAGING_ADDRESSING`（默认 `auto`）、`STAGING_MAX_DECODE_ROWS`（0 表示取 `max_num_seqs`）、`STAGING_MAX_BYTES`（未设表示精确定容）；README 再加一行：`VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=1` 只适用于 FP8 `wo_a` 的 checkpoint（Pro），需要配合 `VLLM_USE_DEEP_GEMM=1` 和 DeepGEMM linear 后端 |

#### A.3 没有文本冲突、但也要改的文件

| 文件 | 改动 | 归属 |
|---|---|---|
| `vllm/models/deepseek_v4/nvidia/flashmla.py` | 按页路径（不是按 token 寻址时）构造 `submit_kwargs` 的地方传入 `step_page_bound = step_miss_page_bound(压缩后的长度, num_decode_tokens // num_decodes, topk, block_size)`；压缩后的长度用 `-(-n // compress_ratio)` 计算，按 step 缓存；arena 有分区 span 时同时传 `staging_units = arena.units_for_pages(bound)`，写法照 V3.2 的 `sparse_mla_split._staging_claim` | M4 |
| `vllm/models/deepseek_v4/nvidia/model.py` | 删掉上游的 FP8 `wo_a` 加载时反量化（D5）。这个文件本地没改过，上游的改动全部是这一块，所以可以直接 `git checkout ed7dd9cfa0 -- vllm/models/deepseek_v4/nvidia/model.py`，然后用 `git diff transfer_opt -- <file>` 确认差异只有 `pending_wo_a` 和 `_dequant_fp8_wo_a` 相关的部分 | M5 |
| `vllm/models/deepseek_v4/quant_config.py` | 保留本地版本（自动合并后应与 `ukv/squashed` 一致），确认还在 | M5 |
| `vllm/models/deepseek_v4/nvidia/ops/o_proj.py` | D7：在 `deep_gemm_fp8_o_proj` 中 `envs.VLLM_DSV4_USE_DEEP_GEMM_O_PROJ` 为真的分支里，对每个 `wo_a` 模块检查一次（检查过就在模块上打个标记）：`wo_a.weight.dtype == torch.float8_e4m3fn`、存在 `weight_scale_inv`、`wo_a.weight.dim() == 3`。任一不满足就抛 `RuntimeError`，说明是 bf16 checkpoint（应设 `VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0`）还是没走 DeepGEMM 后端（应设 `VLLM_USE_DEEP_GEMM=1` 加 `--linear-backend deep_gemm`）。检查只读 Python 属性，不触发 CUDA 同步。配一个 CPU 单测，用假模块覆盖三种情况 | M5 |
| `vllm/distributed/.../nixl/unified_kv_mps_worker.py` | `UKV_PEER_FETCH_ABI_VERSION = 6`（D4） | M1 |
| `tests/v1/unified_kv/test_config.py` | `auto` 的解析矩阵（staging 文档 §5）：DSV4 全默认 → token + hot；DSV4 显式 lru → page 加 warning；DSV4 用 scheduler 页放置 → page 加 warning；V3.2/M3 → page；显式 token 但缺前置条件 → 启动失败；producer 不受影响 | M4 |
| `pd_dsv4_run/PLAN_staging_dsv4_token_default.md` | 随 M4 一起提交 | M4 |

#### A.4 检查并提交参照合并

```bash
git grep -nE '^(<<<<<<<|=======|>>>>>>>)( |$)' -- . ':!*.md' | head     # 应无输出（.md 里的分隔线单独检查）
.venv/bin/python -m pytest -q -p no:cacheprovider tests/v1/unified_kv/test_config.py \
  tests/v1/unified_kv/test_staging.py tests/v1/unified_kv/test_staging_registry.py \
  tests/v1/unified_kv/test_archive*.py tests/v1/unified_kv/test_warm_release.py \
  tests/v1/unified_kv/test_checkpoint_step_write.py tests/v1/unified_kv/test_swapped_block_ring.py
uvx ruff check $(git diff --name-only transfer_opt -- '*.py') && uvx ruff format --check $(git diff --name-only transfer_opt -- '*.py')
git add -A -- $(git diff --name-only) pd_dsv4_run/PLAN_staging_dsv4_token_default.md   # 不要把运行目录加进来
git add <A.3 里新建的测试文件>                                                          # 新文件不在 git diff 里，要单独 add
git status --short | grep -v '^??' | head
git commit -m "tmp: merge-oracle (rebase reference, not for history)"
```

pytest 的失败只要不超出阶段 0 的两个基线即可；但 `test_config`、`test_staging*` 应该全部通过，因为它们是这次新改的。ruff 版本要和仓库 `.pre-commit-config.yaml` 里的一致（`uvx ruff@<版本>`）。

### 3.B 阶段 B：rebase

```bash
git switch -c ukv/rebased ukv/squashed
GIT_SEQUENCE_EDITOR="sed -i 's/^pick /edit /'" git rebase -i transfer_opt   # 每个里程碑后都停下
```

每次停下时（有冲突，或者是 `edit` 停点），按“本地最后修改者取参照”的规则处理：如果当前里程碑是本地最后一次修改这个文件的里程碑，执行 `git checkout tmp/merge-oracle -- <file>`；否则手工取并集，只要求中间状态自洽。然后补上该里程碑该有的、没有文本冲突的改动，`git add`，再 `git commit --amend --no-edit`（`edit` 停点）或 `git rebase --continue`（冲突停点）。

| 停点 | 冲突（预测） | 取参照 | 补入的改动 | 额外说明 |
|---|---|---|---|---|
| M1 | 4 块：`config.py` 2、`base_scheduler.py` 1、`.cu` 1（精确算过） | `.cu`、`unified_kv_mps_worker.py`（ABI 6） | — | `config.py` 手工取并集，这时还没有 store 导出字段；`base_scheduler.py` 采用本地结构，并把上游的尾页规则（非 DSV4 或 archive 时强制）移植进本地 finalize 的判断条件，保证这个中间提交的行为不倒退 |
| M2 | 1–3 块：`config.py`、`base_scheduler.py` | — | — | 手工取并集 |
| M3 | 1–3 块：`config.py`、`base_scheduler.py` | — | — | 尾页规则在这里变成无条件；`flashmla.py` 只做 miss trace 的改名，`step_page_bound` 留到 M4 |
| M4 | 十余块 | `config.py`、`staging.py`、`staging_registry.py`、`gpu_worker.py`、两个 staging 测试、`test_config.py`、`README_UNIFIED_KV.md`、`docs/design/unified-kv-conserve-pool-writeback.md`、`PLAN_staging_dsv4_token_default.md` | `flashmla.py` 的 `step_page_bound`（手工从参照里取出这一处）；`gpu_model_runner.py` 先 `git checkout tmp/merge-oracle -- vllm/v1/worker/gpu_model_runner.py`，再用 `git diff 559f9979d2 90be87d590 -- vllm/v1/worker/gpu_model_runner.py \| git apply -R` 去掉 M5 的 PP 改动；apply 失败就手工补齐 | README 里 `O_PROJ` 那一行如果放在 M4 不自然，可以挪到 M5 |
| M5 | 0–3 块 | `base_scheduler.py`、`peer_fetch.py`、`gpu_model_runner.py`、`quant_config.py`、`nvidia/model.py`、`o_proj.py` 及其单测、README | — | 修改提交说明：在 `DeepSeek V4: wo_a takes FP8 block quant ...` 那一条后面加上 “The load-time bf16 dequantization of wo_a from upstream is dropped; with VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=1 and the DeepGEMM linear backend, Pro computes wo_a in FP8 through fp8_einsum, and a wo_a that is not in DeepGEMM FP8 layout fails at its first use.” |

每次 `--continue` 之前，至少确认下面这条导入能成功：

```bash
.venv/bin/python -c "import vllm.v1.unified_kv.staging_registry, vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector, vllm.models.deepseek_v4.nvidia.ops.o_proj"
```

rebase 完成后：

```bash
git diff --stat tmp/merge-oracle ukv/rebased      # 必须为空
git log --format='%h %an | %s' transfer_opt..ukv/rebased   # 5 个提交，作者 Mi Jiazhi
```

如果 diff 不为空，就把差异按 A.3 的“归属”列放回对应里程碑：用 `git commit --fixup=<提交>`，再执行 `git rebase -i --autosquash transfer_opt`，直到 diff 为空。

### 3.C 阶段 C：单机验证（B）

#### L0 结构检查

- `git diff tmp/merge-oracle ukv/rebased` 为空。
- `git grep` 查不到冲突标记。
- 对没有冲突的文件逐个比较 blob：只有本地改过的文件必须和备份分支的版本一致，只有上游改过的必须和 `transfer_opt` 的版本一致。A.3 列出的文件除外。比较方式是 `git rev-parse <ref>:<path>` 是否相等。
- `git range-diff ed7dd9cfa0..ukv/squashed transfer_opt..ukv/rebased`：只审阅冲突带来的差异。
- 对相对 `transfer_opt` 改动过的 `.py` 文件跑 `uvx ruff`。

#### L2 重建（先于 L1 的新树部分）

1. **确认阶段 0 的** `old` **基线已经跑完。**
2. **备份**：
   ```bash
    B=/tmp/ukv_so_backup_20261030; mkdir -p $B/{repo_csrc,site,vllm_pkg}
    readlink -f .venv          # 在 B 上它应该指向 /dockerdata/.vllm，也就是说 .venv 和 .vllm 是同一套环境
    SITE=$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')
    cp -a csrc/unified_kv_*/unified_kv_*.so $B/repo_csrc/; cp -a $SITE/unified_kv_*.so $B/site/
    cp -a --parents vllm/*.so vllm/vllm_flash_attn/*.so vllm/third_party/deep_gemm/*.so $B/vllm_pkg/
    uv pip freeze --python .venv/bin/python > $B/freeze_before.txt
   ```
3. **三个 Unified KV 扩展**：
   ```bash
    for d in unified_kv_peer_fetch unified_kv_lru unified_kv_detect; do
      (cd csrc/$d && TORCH_CUDA_ARCH_LIST=9.0 ../../.venv/bin/python setup.py build_ext --inplace) && cp -a csrc/$d/$d*.so $SITE/
    done
   ```
4. **CMake 扩展**（D9）：
   ```bash
    TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=64 uv pip install --python .venv/bin/python -e . --no-deps --no-build-isolation
   ```

    装完后再 freeze 一次，和 `freeze_before.txt` 对比，除了 vllm 自己的版本号之外不应有任何变化。如果编译失败，不要临场改构建方式，停下来汇报：DSV4 的端到端不依赖这两处 CMake 改动，可以由用户决定先用旧的 CMake 产物继续。
5. 重启 MPS daemon，以及之后启动的所有 P/D 进程。
6. **确认加载的是新二进制**：打印 `unified_kv_mps_worker.load_extension()` 的模块路径和修改时间；`request_bytes()` 应比备份的旧 `.so` 大（`FetchRequest` 多了 `staging_rows`）；扩展上有 `prefill_request_rows` 属性。

#### L1 单测，比较失败集合

```bash
cd /dockerdata/vllm-unified-memory-pool && CUDA_VISIBLE_DEVICES=4,5 bash $S/run_suite.sh $PWD new
comm -23 $S/logs/new.fail <(sort -u $S/logs/up.fail $S/logs/old.fail)    # 必须为空，否则逐条解释
```

重点关注：

- 环形队列条目的层号编码，这次走的是上游的按窗口发布路径；
- `test_staging*`；
- `test_config`（包括 `auto` 矩阵）；
- `test_pipeline_parallel`；
- `o_proj` 检查的单测；
- `pd_dsv4_run/bench_peer_fetch_rows.py --verify`：mode 6、mode 9 按页、按 token 三种都要逐字节一致。

**FP8 O 投影的算子级对照。** 在 B 上用单卡：

1. 从 Pro checkpoint 读取若干层的 `attn.wo_a.weight`（FP8）和 `weight_scale_inv`（E8M0）。Pro 的 snapshot 路径见 §5.3。
2. 按 TP4 切出本卡的那一份，用 `deepgemm_post_process_fp8_weight_block(..., is_bmm=True, bmm_batch_size=n_local_groups)` 整理成 DeepGEMM 布局，挂到一个假的 `wo_a` 模块上。
3. 用随机输入分别调用 `deep_gemm_fp8_o_proj`（`O_PROJ=1`）和 `bf16_o_proj`，比较输出。

判据：

- 相对误差在“激活做 FP8 块量化”带来的量级内；
- FP8 路径的模块上没有生成 `_dsv4_wo_a_bf16_cuda`；
- 故意不做 DeepGEMM 后处理时，D7 的检查会报错。

脚本放在 `$S/check_fp8_o_proj.py`。

#### L3 单机端到端（8×H20，P/D 各 TP4+EP，DSV4 Flash）

用 `run_unified_kv_pd_longbench.sh`、`bench_pd_ttft_tpot.sh`、`apc_restore_20261018/` 和 `mooncake_store_20261019/` 的驱动。命令格式参照 `history_command` 里的 10-18 到 10-27 段。Flash 保持 `VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0`。

| # | 用例 | 判据 | 是否必须在阶段 D 之前通过 |
|---|---|---|---|
| 1 | 默认配置冒烟：不设置 `STAGING_ADDRESSING` 和 `EVICTION_POLICY` | 日志显示解析为 token + hot；`max_num_seqs=128` 时每分区约 42.7 MiB；D 的 KV 池比按页时大 | 是 |
| 2 | LongBench bs1/bs8，64 token，`UNIFIED_KV_DEBUG_CHECK_FAULT=1`，按 token 和按页各一次 | 0 fault；准确性用分数或 top-5 TV 衡量 | 是 |
| 3 | M1 前缀缓存恢复（`apc_restore_20261018` 的 accuracy/perf driver） | 12K/32K/44K 第二次请求时 P 侧分别命中 12032 / 32000 / 43264 token；42 个 group 的命中区间逐字节一致 | 是 |
| 4 | M2/M4 store 导出（export_driver + analyze_export，再加 handoff 导出和按步写入的配置） | 和 10-27 的记录对齐；这些功能以前只在按页寻址下验证过 | 否 |
| 5 | M3 尾页（consumer miss trace） | 没有陈旧读取 | 是 |
| 6 | AgentX p128：默认按 token 跑 30 分钟以上，再显式用按页跑一次 | 0 致命；按页时每分区 612 MiB，越过第 20～24 分钟后不再出现 fault 1002 | 否 |
| 7 | V3.2 REAP 回归（`tests/models/deepseek_v32/run_unified_kv_pd_regression.py`） | 只允许已知的 tie `66f41348@6`，且 `fill_mismatch=0`；记录 arena 显存的变化 | 否 |
| 8 | 单机 PP2×TP2 冒烟（`unified_kv_pp_20261027/queue_pp.sh` 的 `M2` 配置，换成新树） | 跑通，warm release 收齐 quorum | 是 |

非必须项可以放到阶段 E 之后，或者在阶段 E 的空闲时间里跑。

### 3.D 阶段 D：双机准备

#### D.1 冻结新树（在 B 上）

新树要带上新编译的 `.so`。`freeze_tree.sh` 会用硬链接复用旧树，比较差异时还排除了 `*.so`，不适用这次的情况，所以要**单独完整拷贝一份**：

```bash
T=/dockerdata/agentx_repro/trees
mkdir $T/headrb1 && (cd /dockerdata/vllm-unified-memory-pool && tar --exclude=__pycache__ -cf - vllm) | tar -C $T/headrb1 -xpf -
find $T/headrb1/vllm -type l | head          # 应无输出；如果有软链，要换成实体文件
mkdir $T/headrb1_ext && cp -a /dockerdata/vllm-unified-memory-pool/csrc/unified_kv_{peer_fetch,lru,detect}/unified_kv_*.so $T/headrb1_ext/
echo "$(git -C /dockerdata/vllm-unified-memory-pool rev-parse --short ukv/rebased) ukv/rebased (5 milestones on transfer_opt 45aa992b85) + CMake and Unified KV extensions rebuilt 2026-10-30" > $T/headrb1/COMMIT
```

在 `trees/README.md` 加一行 `headrb1` 的说明。验证：`PYTHONPATH=$T/headrb1:$T/headrb1_ext` 下 `import vllm` 落在树里，`load_extension()` 的路径在 `headrb1_ext` 里。

#### D.2 改测试框架（在 B 的仓库里改，属于本次未提交的实验改动）

1. `pd_dsv4_run/unified_kv_pp_2node/run_pd_2node.sh`：
   - 第 95 行 `export VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0` 改为 `export VLLM_DSV4_USE_DEEP_GEMM_O_PROJ="${UKV_DSV4_O_PROJ_FP8:-0}"`。
   - 新增开关 `UKV_P_DEEP_GEMM`（默认 0）。为 1 时，`P_ENV` 加 `VLLM_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax`，P 的参数在 `COMMON_ARGS` 之后追加 `--linear-backend deep_gemm`（后出现的参数覆盖前面的 `triton`，D 端已经是这种写法）。
   - 默认值不变，所以 Flash 用例的行为不变。
   - `UKV_*` 和 `VLLM_*` 都会经 `env_export.sh` 传给 B。
2. **AgentX 双机框架**（`/dockerdata/agentx_repro/scripts/start_ukv_4p4d_2node.sh`、`run_case_2node.py`，在 A 和 B 上都有）：
   - 用 `grep -n 'VLLM_USE_DEEP_GEMM\|VLLM_DSV4_USE_DEEP_GEMM_O_PROJ\|linear-backend\|TOKEN_BUFFER\|MODEL_KIND'` 找到对应位置，加上同样的开关，并透传 `UNIFIED_KV_TOKEN_BUFFER_SLOTS`。
   - 确认它支持 `UKV_MODEL_KIND=pro`。不支持的话，先按 `run_pd_2node.sh` 里的 pro 分支补上；补不了就跳过 R6 并汇报。
   - 改之前先备份成 `*.pre_rb1`。
3. **新建** `pd_dsv4_run/unified_kv_pp_2node/queue_rb.sh`：从 `queue_2node.sh` 拷贝，修改如下：
   ```bash
    COMMON=(UKV_TREE=/dockerdata/agentx_repro/trees/headrb1 UKV_P_PP=2 UKV_P_TP=4 UKV_D_PP=2 UKV_D_TP=4)
    PRO=(...与 queue_2node.sh 相同，只是基于新的 COMMON...)
    FP8=(UKV_DSV4_O_PROJ_FP8=1 UKV_P_DEEP_GEMM=1)
    TB256=(UNIFIED_KV_TOKEN_BUFFER_SLOTS=256); TB512=(UNIFIED_KV_TOKEN_BUFFER_SLOTS=512)
    PRO_COMBO_LONG=("${COMBO[@]}" "UKV_ACC_LENGTHS=${PRO_LENGTHS% }" UKV_ACC_MAX_TOKENS=2048 RUN_TIMEOUT=10800)
   ```

    用例按 §3.E 的表格定义，`STORE`、`SHA`、`GATE_LOAD`、`MIDFORK`、`MULTITURN`、`STRESS` 沿用原数组。

#### D.3 同步到 A

```bash
source /dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_2node/env_2node.sh
SSH_A="ssh -o BatchMode=yes -o ServerAliveInterval=30 root@$A_IP"
# 1) 先比较 A 上现有的脚本和 B 的已跟踪版本；A 上有 B 没有的改动时，打包备份到 A 的 /dockerdata/ukv_A_scripts_20261030.tar 并汇报差异
# 2) 冻结树
tar -C /dockerdata/agentx_repro/trees -cf - headrb1 headrb1_ext | $SSH_A "tar -C /dockerdata/agentx_repro/trees -xpf -"
# 3) 仓库里的脚本和驱动：只传已跟踪的文件，再加上 queue_rb.sh；不要传 .venv、runs/ 和 GB 级的运行目录
cd /dockerdata/vllm-unified-memory-pool
{ git ls-files -z pd_dsv4_run/unified_kv_pp_2node pd_dsv4_run/unified_kv_pp_20261027 \
    pd_dsv4_run/mooncake_store_20261019 pd_dsv4_run/apc_restore_20261018 pd_dsv4_run/numa_bind.sh
  printf '%s\0' pd_dsv4_run/unified_kv_pp_2node/queue_rb.sh; } | tar --null -T - -cf - | $SSH_A "tar -C /dockerdata/vllm-unified-memory-pool -xpf -"
# 4) AgentX 脚本（D.2 第 2 步改过的文件）
tar -C /dockerdata/agentx_repro -cf - scripts/start_ukv_4p4d_2node.sh scripts/run_case_2node.py | $SSH_A "tar -C /dockerdata/agentx_repro -xpf -"
$SSH_A 'readlink -f /dockerdata/vllm-unified-memory-pool/.venv'   # 必须仍是 /dockerdata/.vllm_ukvpp
```

**一致性校验**：用双机计划 §4.4 的 `manifest` 函数，对比两台机器上 `headrb1`、`headrb1_ext`、`pd_dsv4_run/unified_kv_pp_2node`、`mooncake_store_20261019` 第一层、`apc_restore_20261018` 第一层的指纹，必须一致。`queue_rb.sh` 开头会执行 `push_b.sh`（把 A 的脚本推到 B），同步之后它推过来的内容和 B 的完全相同，B 的工作区不会出现新的差异；跑完一个用例后，用 `git status` 复核一下。

如果距上次跨机验证已经超过一天，或者中间重启过机器，再跑一次 `nccl_2node_check.py` 自检（双机计划 §4.5）。

### 3.E 阶段 E：双机逐层用例

在 A 上用队列脚本运行（从 B 经 `$SSH_A` 启动并跟踪）：

```bash
SSH_A="ssh -o BatchMode=yes -o ServerAliveInterval=30 -n root@28.12.25.181"
$SSH_A 'cd /dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_2node && \
  setsid nohup bash queue_rb.sh RB_2 > runs/queue_rb_3.log 2>&1 < /dev/null &'
```

`queue_rb_1.log`（R0）、`queue_rb_2.log`（R1、R1p）、`queue_rb_3.log`（带 fault 检查的 `RB_2`，死锁）、`queue_rb_4.log`（`RB_2`、`RB_2rec`）已经用掉。不加 `setsid` 和完整的重定向时 SSH 会话不返回；等待时看日志里的 `queue done`，不要用 `pgrep -f`（§1.3）。

**进度**：R0、R0'、R1、R1p、R2（`queue_rb_4/5.log`）、R3（`queue_rb_6.log`）已完成，结果见 §1.2；R4 `RB_acc` 在 `queue_rb_7.log`。

每层跑完先分析、向用户汇报，再启动下一层。case 参数的顺序是 `ukv conserve apc restore store`。

| 层 | 用例 | 定义（queue_rb.sh） | 通过标准 |
|---|---|---|---|
| R0 | `RB_0bf` | `0 0 0 0 0 PRO PRO_COMBO_LONG UKV_PERF_OUT=…`（bf16 O 投影，即 M5b 的配置换成新树） | 与 `M5b_1L` 同一水平：正确率（`score_longbench.py` 的严格/宽松口径）与 20/22、18/20 相差 ≤ 3/32，TV 与 A/A 值 0.060 同量级。这一层证明合并没有改坏 Pro 的原生路径 |
| R0' | `RB_0` | `RB_0bf` + `FP8` | 启动日志（A 和 B 都看）里：`wo_a` 是 fp8 block quant、P 的 dense 后端是 DeepGEMM、O 投影走 `fp8_einsum`、没有 bf16 缓存；0 错误；正确率与 `RB_0bf` 相差 ≤ 3/32；记录两者的 TV（数值路径不同，预期会高于 A/A）；性能与 `RB_0bf` 和 M5b 原生（TTFT 5.13 s / TPOT 17.2 ms / 32×16K 墙钟 165.3 s）对比，**P 的 TTFT 明显变差就停下来汇报**（D6） |
| R1 | `RB_1` | `1 1 1 1 0 PRO FP8 TRACE PRO_COMBO_LONG` | 8 个 peer fetch READY，两段各 15 个 C4A 层；日志显示 `staging_addressing=token`（由 `auto` 解析）、eviction 为 hot、copy mode 9；D 的 staging 每分区约 42.5 MB（64 行、topk 1024、K=4），8 个分区合计每卡约 340 MB，远小于 M5b 按页时的每卡 3,672 MiB，D 的 KV 池相应变大（记录增量）；warm release 全部是 `ranks=[0..7] expected=8`；第二次请求 restore 命中到 prompt 边界（12,032 / 23,552 / 31,232 / 44,032）；正确率与 `RB_0` 相差 ≤ 2/32；第二次请求和“原生 + 前缀缓存”的 TV 在 A/A 水平（用 M5b 的归因方法；需要的话补跑 `RB_0a` = `0 0 1 0 0 PRO FP8 …`，即 `M5b_1La` 的对应用例）；运行期 0 fault |
| R1p | `RB_1page` | `RB_1` + `UNIFIED_KV_STAGING_ADDRESSING=page` | 按页路径（行数取 `max_num_seqs`，加每步页数上界）在 Pro + PP 下也能跑通，0 fault，精度与 `RB_1` 同一水平 |
| R2 | `RB_2`、`RB_2rec` | `RB_2` = `RB_1` + `TB256`（原定的 `UNIFIED_KV_DEBUG_CHECK_FAULT=1` 在 PP 下死锁，已去掉，见 §1.3 第 8 条）；`RB_2rec` = `RB_2` 的配置 + 短负载 + miss record | R1 的全部判据；token buffer 的命中/填充计数 > 0（`RB_2rec` 的 `UKV token buffer window` 日志行）；0 次运行期错误；精度与 `RB_1` 同一水平 |
| R3 | `RB_3S1`、`RB_3S5b`、`RB_3MF`、`RB_mt` | 与 `M5b_3S1` / `M5b_3S5b` / `M5b_3MF` / `M5b_mt` 的定义相同，再加 `FP8 TB256` | `3S1`：store 命中等于本地命中，页 0 差异，get 全部等于 put，0 次 put/get 失败；`3S5b`：必须出现差异，且只在第 1–30 组；`3MF`：B 的 store 命中 16,384 / 20,480，`pass: true`；`mt`：chat 和 tools 的第二轮 store 命中到第一轮回答的边界，thinking 只到 prompt 边界，store 往返一致 |
| R4 | `RB_acc` | `1 1 1 1 1 PRO FP8 TB256 TRACE STORE PRO_COMBO_LONG UKV_PERF_OUT=…` | 全栈精度与 `M5b_2L`（19/23、16/21）和 `RB_0` 同一水平；两次请求的选项一致率与 A/A 相当（M5b 原生是 24/32） |
| R5 | `RB_stress` | `1 1 1 1 1 PRO FP8 TB256 TRACE STORE STRESS "UKV_PP_BCAST_TRACE=…/ppb"`，然后跑 `pp_bcast_pairs.py` | 0 错误；运行期 0 次非法访问；warm release 全部收齐 `ranks=[0..7]`；广播配对 0 不一致；记录吞吐、TTFT、TPOT。对照 `M5b_2s`（283 个请求，35.8 tok/s，TTFT p50 222.8 s，TPOT p50 22.2 ms），但要注意 `M5b_2s` 没开 store |
| R5b | `RB_stress_tb512` | `RB_stress`，把 `TB256` 换成 `TB512`（D8） | R5 的全部判据；和 `RB_stress` 比较吞吐、TPOT，以及 token buffer 的命中率和显存占用 |
| R5c | `RB_stress_bf`（可选） | `RB_stress` 去掉 `FP8` | 单独量化 FP8 O 投影对吞吐和 TPOT 的贡献 |
| R6 | AgentX p64 ukv-store，跑两次 | `run_sweep_2node.sh`，`UKV_VARIANT_OVERRIDE=headrb1 UKV_MODEL_KIND=pro UKV_MAX_NUM_SEQS=64 UKV_PP=2 UKV_TP=4 UKV_NNODES=2 UKV_APC_RESTORE_TIMEOUT_S=60 UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2`，加上 `UKV_DSV4_O_PROJ_FP8=1 UKV_P_DEEP_GEMM=1 UKV_D_DEEP_GEMM=1 UKV_TOKEN_BUFFER_SLOTS=256`（AgentX 的启动脚本会 unset 所有 `UNIFIED_KV*`，token buffer 只能经 `UKV_TOKEN_BUFFER_SLOTS` 传；AgentX 的 D 默认走 Triton，FP8 O 投影需要 `UKV_D_DEEP_GEMM=1`），store 256 GB | 两次都 0 致命、0 抢占、0 次 handoff 失败；restore、导出、按步写全部成功；用 `store_report.py` 和 `analyze.py` 记录总复用、请求数、输出 tok/s、TTFT、ITL。Pro 以前没有 AgentX 结果，这两次就作为基线；复用和 Flash 双机的 92.0% / 91.9% 只作参考 |

每个用例都要检查：`orphans.txt` 为 0；两台机器的 `dmesg -T | grep Xid` 只有关停时刻的 ATOMIC 型记录；MPS 日志里没有 "fatal GPU error"。

## 4. 阶段 F：记录、回传、收尾

- 结果写进 B 上的 `pd_dsv4_run/PLAN_mooncake_store_unified_kv.md` 新增的 **§9.19 “rebase 后的双机 Pro 验证（FP8 O 投影 + token 寻址 staging + token buffer）”**，格式参照 §9.18：先写改动与框架，再按用例给表格，最后写遗留问题。所有数字都要能在 `runs/` 里找到出处。
- 把 A 上的 `pd_dsv4_run/unified_kv_pp_2node/runs/RB_*`、`queue_rb_*.log` 和 AgentX 的 `runs/sweep_headrb1_*` 用 tar 拷回 B 的相同路径。不要把 A 的 `.venv` 链接带回来。
- 两台机器都停掉 MPS 和 Mooncake，并确认 GPU 空闲。
- 执行过的命令追加到 B 上的 `history_command`。
- 这些记录和测试框架的改动先不提交，汇报时询问用户：是作为第 6 个提交（`exp(unified-kv): ...`）加在 `ukv/rebased` 上，还是另做处理。候选内容：`run_pd_2node.sh` 的改动、`queue_rb.sh`、`pd_dsv4_run/rebase_transfer_opt_20261030/` 下的脚本（`logs/` 里的大日志可以不进）、本文、§9.19。AgentX 脚本不在仓库里。
- `history_command` 目前没有本次任何命令的记录（第二个会话没写），按现有格式补齐：阶段 0 基线（含带 `UNIFIED_KV_CONSERVE_POOL=0` 的重跑）、参照合并与 rebase（含 M5 的 fixup 和参照合并的重建）、L2 重编、L1、算子级对照、`bench_peer_fetch_rows.py`、L3 各用例、冻结与同步、阶段 E 的各个队列。
- 拷回 A 的结果之前，先确认 B 上的 `history_command` 和 `PLAN_mooncake_store_unified_kv.md` 没被别人改过。

## 5. 参考数据与路径

### 5.1 M5b（完整 Pro、双机、`headpp4`、bf16 O 投影）

| 项目 | 数值 |
|---|---|
| 切分 | 第 0 段层 0–30，第 1 段层 31–60；两段各 15 个 C4A 层 |
| 每卡权重 | 第 0 段 102.2 GiB，第 1 段 99.4 GiB |
| 原生 / Unified KV 的可用 KV（第 0 段） | P 21.5 / 21.5 GiB，D 18.6 / 15.0 GiB；D 的 C4A staging 每卡 3,672 MiB（按页，64 行 × 768 页） |
| 性能（单流 16K TTFT / TPOT，32×16K 墙钟） | 原生 5.13 s / 17.2 ms / 165.3 s；Unified KV 7.17 s / 21.3 ms / 289.4 s |
| 精度（32 样本×2，2,048 token，严格/宽松） | `M5b_1L` 原生 20/22、18/20；`M5b_2L` Unified KV 19/23、16/21；`M5b_1La` 原生 + 前缀缓存 20/25、17/23 |
| TV | 原生 A/A 0.060；原生 vs Unified KV，第一次请求 0.070；Unified KV restore 命中 vs 原生前缀命中，第二次请求 0.049 |
| store | `3S1` 页 0 差异，43,670 个 key，167,536 次 get 全部等于 put；`3S5b` 45,776 页不同，都在第 1–30 组；`3MF` 16,384 / 20,480；`mt` chat 12,288 / 31,744 / 44,544，tools 12,800 / 32,000 / 44,800 |
| 压测 `M5b_2s`（30 min，32 并发，没开 store） | 283 个请求，0 错误，35.8 tok/s，TTFT p50 222.8 s，TPOT p50 22.2 ms |

### 5.2 已知会出现的现象

| 现象 | 处理 |
|---|---|
| 关停时，每个 D worker 报 "session retained its IPC regions on shutdown" | 既有行为，不算故障 |
| 关停时 `dmesg` 里出现 ATOMIC / READ 型 Xid | 既有现象；只有运行期出现 WRITE 型才是问题 |
| Pro 首次启动时 TileLang 报 `cuda/atomic: No such file` | 两个角色、两台机器都要设 `CUDA_HOME=/usr/local/cuda`，脚本已经设了 |
| Pro 带 `--moe-backend triton` 启动失败 | 不要传这个参数 |
| `mooncake_master` 没起来，日志里也没有报错 | 50051 端口被占，见双机计划 §5.2 |

### 5.3 路径

- Pro snapshot：`/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1`
- Flash snapshot：`/dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17`
- 驱动脚本：`pd_dsv4_run/apc_restore_20261018/`（accuracy、perf、compare_accuracy）、`pd_dsv4_run/mooncake_store_20261019/`（combo、export、midfork、multiturn、analyze_*、`hooks/`）、`pd_dsv4_run/unified_kv_pp_20261027/`（`stress_driver.py`、`pp_bcast_pairs.py`）、`pd_dsv4_run/unified_kv_pp_2node/`（`score_longbench.py`、`summarize_case.py`）
- 双机框架：`pd_dsv4_run/unified_kv_pp_2node/{env_2node.sh, run_pd_2node.sh, case_2node.sh, mooncake_2node.sh, push_b.sh}`，以及 `/dockerdata/agentx_repro/scripts/{run_sweep_2node.sh, run_case_2node.py, start_ukv_4p4d_2node.sh, store_master_2node.sh}`

## 6. 停止条件（停下来向用户汇报）

- 阶段 A/B：参照合并或 rebase 时出现本文没有预料到的语义冲突；`diff(oracle, rebased)` 用 fixup 修不干净。
- 阶段 C：L1 出现新增失败，且无法解释为基线中已有的问题；CMake 重编失败；FP8 O 投影的算子级对照误差异常。
- 阶段 D：A 上的脚本有 B 没有的改动；同步后 A 的 `.venv` 不再指向 `/dockerdata/.vllm_ukvpp`；两台机器的指纹不一致；任一台机器上有别人的 GPU 进程。
- 阶段 E：
  - `RB_0bf` 和 `M5b_1L` 不在同一水平（说明合并改坏了 Pro 的原生路径，应回到阶段 C 排查）；
  - FP8 O 投影在加载或第一步就报错；
  - P 的 TTFT 明显变差（D6）；
  - READY 少于 8 个，或者按 token 寻址的配对被拒；
  - quorum 少于 8 个 rank；
  - 页差异 > 0，或者 get ≠ put（S1）；
  - 关闸门反例没有出现差异，或者差异出现在非 C4A 组；
  - 开启 token buffer 后出现 fault；
  - 运行期出现非法显存访问：先按双机计划 §8 取证，再汇报；
  - 需要改 `vllm/` 下的代码才能继续：本阶段只改测试框架。

## 7. 收尾与回滚

全部通过、并经用户同意后：

```bash
git switch unified_kv_deepseekV4_flash && git reset --hard ukv/rebased
git status      # 应显示 ahead 5（或 6），push 为 fast-forward；是否 push 由用户决定
```

主工作区有未提交的 `run_pd_2node.sh` 改动，`git switch` 会把它带过去；`reset --hard` 之前先按阶段 F 的决定提交或 stash。

临时分支 `tmp/merge-oracle`、`ukv/squashed`、`ukv/rebased`，worktree `/dockerdata/wt-ukv-old`、`/dockerdata/wt-ukv-up`，以及 A 上的 `trees/headrb1*`，都在用户确认后再清理。

回滚方式：

- 分支：`git switch unified_kv_deepseekV4_flash && git reset --hard backup/ukv-dsv4-flash-pre-rebase-20261030`；如果想恢复成“PP 工作是未提交改动”的样子，再执行 `git reset --mixed HEAD~1`。
- 原生扩展：从 `/tmp/ukv_so_backup_20261030/` 的 `repo_csrc/`、`site/`、`vllm_pkg/` 分别拷回 `csrc/`、site-packages 和 `vllm/`。备份在 `/tmp` 下，机器重启会丢；CMake 产物也可以在旧分支上重新 `uv pip install -e .` 生成。
- AgentX 脚本：从 `*.pre_rb1` 还原。
- A 上：`trees/headrb1*` 是新增目录，删掉即可；A 原有的 `/dockerdata/.vllm` 和 `.vllm_ukvpp` 全程不动。
