# 关回收配置下连续 100 个 decode 步的 miss 与驱逐记录（2026-10-05 至 10-06）

## 结论

在 [host-idle-gc-20261005](../host-idle-gc-20261005/README.md) 实验 5 的关自动全量回收配置下，从服务端第一次同时解码 120 个请求开始，连续记录了 100 个 decode 步（每步 119–122 个请求）、21 个 CSA 层。四张 decode 卡各一份。

1. **每层选完 top-k 后，约 20% 的 KV 条目不在本卡。** 按词元算（选中的 512 个压缩词元里，所在页不驻留的占比），100 步 × 21 层的均值 19.7%，单层单步在 10.8%–25.4% 之间；每步的层间均值在 18.7%–20.7% 之间，100 步内基本平稳。按页算（每请求选中的不同页里不驻留的占比）均值 35.2%，因为 miss 的词元更分散：每请求每层的 512 个选中条目里平均 101 个 miss，它们分布在 105 个选中页中的 37 个不驻留页上。层间差别稳定：第 42 层最低（词元 11.2%），第 2、34、40 层最高（约 23.8%）。逐步逐层的数值见 [results/miss_rate_rank0.tsv](results/miss_rate_rank0.tsv)，步 × 层矩阵见 [results/token_miss_rate_matrix_rank0.tsv](results/token_miss_rate_matrix_rank0.tsv) 和 [results/page_miss_rate_matrix_rank0.tsv](results/page_miss_rate_matrix_rank0.tsv)。
2. **拉取量是写回量的约 140 倍。** 每步 21 层合计拉取约 9.4 万页（按每页 16×584 字节约 880MB），步长中位数 57.2ms 时约合每卡 15.4GB/s；每步实际写回只有 672 页（6.3MB）。
3. **LRU 选出的驱逐页绝大多数没有执行。** 每层每步 LRU 规划约 2053 个（驱逐页, 换入页）对，但写回账本每层每步只预留了 32 个，其余约 2021 个全部因为"单个写回描述符最多 32 条"被拒，退回成只从暂存区读一次、下一步继续 miss。暂存页（768 页，在途最多 64 页）和描述符槽（每层一个）都没有成为限制。账本按请求在批内的顺序依次放行，所以这 32 个换页平均只落在 5.8 个请求上、批内序号平均最高到第 8 个；100 步里 124 个请求只有 48 个拿到过换页。
4. **四张卡的 top-k 选择完全相同，驻留状态几乎相同。** 四卡的 top-k 集合逐行一致（共 1.29 亿个条目，0 个不同），只是同一行内的输出顺序不同。页级看，2 号卡与 0 号卡完全一致，3 号卡只有 14 个层步的换页不同；1 号卡在窗口开始前已经分叉，0.38% 的请求-层 miss 列表不同（对称差 1442 页，约占全部 miss 页的 0.015%），由此 LRU 规划有 28% 的请求-层不同。分叉原因没有查。
5. **记录器没有改变运行状态。** 本轮 TPOT 中位数 49.95ms，实验 5 关回收臂两轮为 49.99/49.73ms；128/128 请求完成，服务期全量回收 0 次。
6. **两份记录对得上。** 由词元级 top-k 和 remote 标记推出的每请求选中页、miss 页，与原生规划器实际拿到的列表逐行相同（四卡共 101 万个请求-层，0 处不符）。

还没做的：窗口落在并发爬升段（120–122），不是峰值 125；1 号卡驻留分叉的原因。基于这份数据的离线重放见[离线重放拉取与写回](#离线重放拉取与写回2026-10-06)。

## 记录了什么

每个 CSA 层在 miss 检测之后，记录器做两件事：

- **词元级**：把选择器输出的 top-k（`int32 [请求, 512]`，压缩词元下标，-1 是填充）和 miss 检测的 remote 标记（`uint8`，1 表示该条目所在页不驻留）存下来。选择器缓冲区会被下一层覆盖，所以模型流上先做一次设备内拷贝到暂存区，再由侧流异步拷回锁页内存，模型流每层只多几微秒。
- **原生侧**（[unified_kv_lru.cu](../../../csrc/unified_kv_lru/unified_kv_lru.cu) 的 `MissRecorder`）：驱逐决策只在扩展里做，不回到 Python。模型线程每步开头打一个步号，提交写回任务时把步号带进任务；规划线程在 `admit_plan` 之后写一条 PLAN 记录（每请求的选中页、miss 页、LRU 规划的驱逐对、退回暂存的页、首次出现时的块表行），写回账本在 `reserve()` 里写一条 RSVE 记录（每个规划驱逐对是否拿到描述符条目与暂存页，以及暂存源槽位、scratch 槽位、写回序号、所需拉取序号）。步号为 -1 时两处都不记录。

PLAN 记录里的 miss 页列表就是发给预填充侧拷贝引擎的拉取计划：同一层内按请求顺序拼接，第 i 页落在暂存槽位 `staging_slot_base + i`。

## 数据在哪

原始记录和导出文件放在 `/dockerdata/ukv-miss-record-20261005/`（5.6GB，未入库）：

| 路径 | 内容 |
|---|---|
| `miss-record/rank{0..3}/` | 每卡原始记录：`meta.json`、`topk.npy`、`remote.npy`、`token_to_req.npy`、`native.bin` |
| `report/replay_rank{0..3}.npz` | 从原始记录导出的回放用扁平数组，格式见下 |
| `report/*.tsv`、`report.txt` | 与本目录 `results/` 相同 |
| `ext/unified_kv_lru…so` | 本轮加载的扩展（md5 `f04562f2…`），用当前源码编译 |
| `bench.json`、`inflight_samples.tsv`、`decode.log.gz` 等 | 本轮的请求结果、服务端并发采样、日志 |

`/tmp/miss-record-20261005/run1/` 是同一份数据的原始位置。

## 复现

下面的命令在仓库根目录执行，先设 `E=profile_analysis/trace128-12k-f542/host-idle-gc-20261005`、`X=profile_analysis/trace128-12k-f542/miss-record-20261005`。

1. 用独立目录编译带记录器的扩展（约 2 分钟），不要覆盖站点包里的那份：

   ```bash
   env PYTHONPATH=/dockerdata/.vllm/lib/python3.12/site-packages TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=4 \
     .venv/bin/python csrc/unified_kv_lru/setup.py build_ext \
     --build-lib /tmp/ukv-ext-missrec/build-lib --build-temp /tmp/ukv-ext-missrec/build-temp
   ```

2. 启动私有显卡共享服务，跑一轮实验 5 的关回收臂，只多两个参数：

   ```bash
   env UKV_EDGE_PRIVATE_MPS_ROOT=/tmp/ukv-host-idle-mps bash profile_analysis/trace128-12k-f542/scripts/start_private_mps.sh
   O=/tmp/miss-record-20261005/run1
   bash $E/run_round.sh $O HOOK=$PWD/$E/gc_ab_hook UKV_GC_AB=1 UKV_GC_NO_FULL=1 \
     EXT_LIB=/tmp/ukv-ext-missrec/build-lib UNIFIED_KV_MISS_RECORD_DIR=$O/miss-record
   ```

   记录器的开关都是环境变量：`UNIFIED_KV_MISS_RECORD_DIR`（打开并指定输出目录）、`UNIFIED_KV_MISS_RECORD_STEPS`（窗口步数，默认 100）、`UNIFIED_KV_MISS_RECORD_MIN_BS`（批大小达到多少开始，默认 120；实验 5 两轮的峰值都只有 125，想落在峰值附近可设 124）、`UNIFIED_KV_MISS_RECORD_MAX_ROWS`（每步最多保留的请求行，默认 128）。decode 日志里每卡会先打一行 `UKV miss record armed`，窗口结束约 3 秒后打 `UKV miss record: rank r wrote ...`。不加载新扩展时只记录词元级数据，并打一行警告。

3. 生成报告与回放文件（约 1 分钟）：

   ```bash
   PYTHONPATH=/dockerdata/.vllm/lib/python3.12/site-packages \
     .venv/bin/python $X/miss_report.py $O/miss-record $O/report > $O/report.txt
   ```

   `report.txt` 打印每卡汇总、逐层均值、拉取/写回量、换页落在哪些请求上、两份记录的一致性检查和卡间比较；TSV 与回放文件写进 `$O/report/`。

原生记录格式的单元验证：用 pytest 插件在 `tests/v1/unified_kv/test_worker_lru_cpp.py` 的 `s4_lifecycle` 用例前后打开记录器，12 项通过，导出的 PLAN/RSVE 记录与夹具里的换页、槽位一致；唯一失败项 `test_s4_lifecycle_archive_drain_includes_unreplayed_tail[True]` 是测试环境缺少生产者/消费者角色的配置校验，10-03 已记录过。完整命令见 [history_command](../../../history_command) 2026-10-06 04:59 的条目。

## 回放文件格式

`replay_rank{r}.npz`，S=100 步、L=21 层、R=128 行：

| 数组 | 形状 | 含义 |
|---|---|---|
| `layers`、`request_ids` | [L]、[请求数] | 层名；窗口内出现过的请求 id |
| `step_rows`、`step_t_ns` | [S] | 每步实际请求行数；每步开始的单调时钟 |
| `row_request`、`row_seq_len` | [S, R] | 每行对应的请求下标（-1 为空）；该请求当步的序列长度 |
| `fetch_offsets`、`fetch_pages` | [S, L, R+1]、扁平 | 拉取计划：第 s 步第 l 层第 r 行的 miss 页为 `fetch_pages[off[s,l,r]:off[s,l,r+1]]`，已排序去重 |
| `sel_offsets`、`sel_pages` | 同上 | 选中页（驻留与否都在内） |
| `miss_token_offsets`、`miss_tokens` | 同上 | miss 的压缩词元下标，按 top-k 输出顺序 |
| `swaps` | [N, 9] | 每个 LRU 规划驱逐对：步、层、行、驱逐页、换入页、目标块（驱逐页原来的本地块）、暂存源槽位、scratch 槽位、状态（0 已预留、1 描述符槽忙、2 描述符满、3 暂存页不足） |
| `writeback` | [S, L, 5] | 该层该步的描述符槽、写回序号、所需拉取序号、暂存槽位基址、协商层号 |
| `init_row_index`、`init_rows` | [K, 4]、扁平 | 每个（请求, 层）首次出现时的本地块表行：`(请求下标, 层, 起点, 长度)`，-1 表示该页在预填充侧 |
| `storage_block_size` | 标量 | 每页 16 个压缩词元 |

复现写回时，状态 0 的那些行就是实际执行的换页：本卡先把目标块里的驱逐页拷到 scratch 槽位，再把暂存源槽位里的换入页拷进目标块，然后发布写回描述符；预填充侧把 scratch 页写回换入页原来的块并交换行表。预填充侧的物理块号不在 decode 侧，记录里没有；回放时需要自己给每个（请求, 层, 页）分配一个预填充侧块。需要原生记录的全部字段（例如预填充侧请求 id、每次预留时的在途数）时，用 [miss_record_io.py](miss_record_io.py) 的 `load_rank` 直接读原始目录。

## 离线重放拉取与写回（2026-10-06）

做法的图解在 [replay.html](replay.html)。程序 [replay_fetch_writeback.py](replay_fetch_writeback.py) 不跑模型，按记录逐步逐层重放这 100 步的数据读写，用于在不跑完整 128 请求的情况下比较内核改动前后的耗时。

### 结论

1. **重放跑的是生产内核，驻留状态与真实运行一致。**
   - 预填充卡上：拷贝引擎由子进程托管（与生产上的 MPS 子进程相同），以守恒模式运行，带写回尾 CTA。
   - decode 卡上：计划发布内核、完成自旋、写回拷贝内核、描述符发布，用的都是生产代码。
   - 预填充侧对每个写回都会校验行表所有权。四卡 × 100 步共 8400 个写回描述符（每卡每层每步一个，各 32 页）没有一次故障。抽样检查第 0 步的暂存页（0 号卡 183 页、1 号卡 184 页），与源帧逐字节一致。
2. **按记录节奏重放，时间轴与记录窗口对齐。** 100 步耗时 5819ms，记录窗口为 5818ms，每层发射零延迟。在这样单独运行的条件下：
   - 每层拉取平均 0.383ms（约 109GB/s），每步合计 8.05ms；
   - D 侧写回拷贝内核 8.4µs；
   - 描述符发布后约 0.49ms 收到预填充侧确认。
3. **结果可重复，做 A/B 时 1% 以上的变化可以当真。**
   - 同一配置跑两次，拉取、写回拷贝、确认三项的变化都在 ±0.3% 以内；
   - 四卡同时重放，每层拉取只比单卡慢 0.8%；
   - 预填充侧帧步长放大 4 倍，拉取只慢 0.6%。
   数字见 [results/replay/summary.txt](results/replay/summary.txt)。
4. **背靠背重放（不按节奏）暴露了写回 CTA 的吞吐上限。**
   - 只有一个写回 CTA，按槽位串行处理描述符，每个（32 页）约 0.5–0.6ms：校验约 180µs、拷贝 170–200µs、元数据 130–180µs（`--wb-timing` 测得）。
   - 21 层排队约 12ms，所以背靠背时每步 12.2ms，而拉取只占 8ms；确认延迟从 0.49ms 涨到约 11.5ms。
   - 拷贝阶段 32 × 9344 字节用约 170µs，只有约 1.8GB/s。
   - 真实运行步长 57ms、层间约 2.7ms，写回来得及，不在关键路径上；步长压到约 12ms 以下才会成为瓶颈。
5. **时间上与真实运行的差别：**
   - 重放里没有 decode 侧的模型计算与张量并行归约，也没有预填充侧的预填充计算与新请求的 KV 交接流量；真实窗口里这些都在抢流式多处理器和链路。
   - 真实运行的拉取起止时间没有记录，所以这里的单独耗时还没有可对照的真实值。
   - 发射时刻取规划线程完成时刻，与 GPU 上真实的发射时刻差一个约 1ms 量级、近似恒定的偏移。
   - 写回确认是主机轮询描述符环看到的，分辨率约 20µs。
   - 预填充侧物理帧是合成的；scratch 槽位和写回序号由重放自己分配。

### 怎么用

前提：要用的 GPU 空闲；不需要 MPS（脚本会去掉 MPS 环境变量）。连接数默认设为生产值 `CUDA_DEVICE_MAX_CONNECTIONS=32`。`unified_kv_lru` 要用当前源码编译：除了记录器，源码里还加了两个只供重放用的绑定，分别是生产上的写回拷贝内核，和从锁页缓冲发布描述符。编译与第一节相同，只换输出目录：

```bash
env PYTHONPATH=/dockerdata/.vllm/lib/python3.12/site-packages TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=4 \
  .venv/bin/python csrc/unified_kv_lru/setup.py build_ext \
  --build-lib /tmp/ukv-ext-replay/build-lib --build-temp /tmp/ukv-ext-replay/build-temp
R=/dockerdata/ukv-miss-record-20261005/miss-record
```

单卡（0 号卡的记录，预填充卡 0 → decode 卡 4，约 20 秒）：

```bash
env -u CUDA_MPS_PIPE_DIRECTORY -u CUDA_MPS_LOG_DIRECTORY \
  PYTHONPATH=/tmp/ukv-ext-replay/build-lib:/dockerdata/.vllm/lib/python3.12/site-packages \
  .venv/bin/python $X/replay_fetch_writeback.py $R/rank0 /tmp/replay/rank0.tsv
```

四卡同时（预填充卡 r → decode 卡 r+4，四个进程约 45 秒后在同一时刻开始）：

```bash
bash $X/run_replay.sh $R /tmp/replay/4rank
```

常用选项：
- `--pace none`：背靠背发射，测吞吐；默认 `recorded` 按记录节奏。
- `--steps N`：只重放前 N 步。
- `--copy-mode`、`--ctas`：拷贝引擎档位与 CTA 数，默认是生产值 6 和 4。
- `--frame-stride`：预填充侧帧步长，默认 21×9792 字节。
- `--no-writeback`：只拉取，不写回。
- `--verify`：逐字节检查第 0 步的抽样页，会插入同步。
- `--wb-timing`：记录写回 CTA 的分阶段耗时。打开后引擎会换成带计时的模板实例，被测内核就不再是生产版本，只用来看阶段占比。

**内核 A/B 的做法。**
1. 把改过的扩展编到独立目录，例如拷贝引擎：

   ```bash
   env PYTHONPATH=/dockerdata/.vllm/lib/python3.12/site-packages TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=4 \
     .venv/bin/python csrc/unified_kv_peer_fetch/setup.py build_ext \
     --build-lib /tmp/pf-try/build-lib --build-temp /tmp/pf-try/build-temp
   ```

2. 把这个目录放在 `PYTHONPATH` 最前面跑一次。四卡脚本里：拷贝引擎用 `PF_LIB=/tmp/pf-try/build-lib`，写回拷贝内核用 `EXT_LIB=...`。
3. 用 `compare_replay.py 基线.tsv 改后.tsv` 比较逐层和总体的拉取、写回拷贝、确认耗时。

基线是 [results/replay/rank0-paced.tsv](results/replay/rank0-paced.tsv)，所有重放产物另存在 `/dockerdata/ukv-miss-record-20261005/replay-20261006/`，本次重放用的扩展是 `ext-replay/`（md5 `e680b4b6…`）。

输出 TSV 每行是一个（步, 层），主要列如下（时间都以重放开始为零点）：

| 列 | 含义 |
|---|---|
| `pages` | 该层该步拉取的页数 |
| `swaps` | 执行的换页数 |
| `sched_ms`、`issue_ms`、`late_ms` | 计划发射时刻、实际发射时刻、二者之差 |
| `barrier_ms` | 等该层上一次写回确认的时间 |
| `fetch_start_ms`、`fetch_ms`、`fetch_gbps` | GPU 上从发布计划到拷贝完成的起点、耗时与带宽 |
| `wb_copy_ms` | D 侧写回拷贝内核耗时 |
| `wb_publish_ms` | 描述符发布完成时刻 |
| `wb_ack_ms` | 发布到主机看到确认的时间 |

另有一个 `*_prefill_writeback.json`，打开 `--wb-timing` 时内含写回 CTA 每个描述符的分阶段计时。

## 文件

| 文件 | 作用 |
|---|---|
| [miss_record_io.py](miss_record_io.py) | 读一卡的原始记录，解析 `native.bin` 的 PLAN/RSVE 记录 |
| [miss_report.py](miss_report.py) | 逐步逐层 miss 率、汇总、一致性与卡间检查、导出回放文件 |
| [replay_fetch_writeback.py](replay_fetch_writeback.py) | 不跑模型重放一卡的拉取与写回 |
| [run_replay.sh](run_replay.sh) | 四卡同时重放 |
| [compare_replay.py](compare_replay.py) | 比较两次重放（内核改动前后） |
| [results/](results/) | 本轮四卡的 TSV 与 `report.txt`；`replay/` 是重放基线与噪声、敏感度对照 |

记录器代码在 [vllm/v1/unified_kv/miss_record.py](../../../vllm/v1/unified_kv/miss_record.py)（词元级、窗口控制、落盘），挂在 [flashmla.py](../../../vllm/models/deepseek_v4/nvidia/flashmla.py) 的 CSA decode 路径上 miss 检测之后。
