# 1P1D 固定 Batch Size（`bs=8/16/32/48/64`）离线 ITL 横向对标与 `torch.profiler` Timeline 剖析报告（2026-11-19）

> **实验口径（严格控制变量，5 组 1P1D = 80 卡全并行执行）**：
> - 模型：`DeepSeek-V4-Pro`（`Humming W4A8 Indexed`，`MTP k=2 probabilistic`，`fp8_ds_mla`，`retention=2048`，`max-model-len=262144`）
> - 负载：`96,000` tokens 独立唯一首块上下文（每条请求前 `128` tokens 唯一，杜绝 D 端前缀缓存折叠，保证所有方案在 D 端均真实占用 `bs × 96K` KV 空间），`ignore_eos=True`，`max_tokens=32768`，`temperature=0.6`
> - 测量口径：每档先经 P 端 Mooncake Store 预热使全部 `bs` 条请求在数秒内同步入批，进入纯稳态解码后稳定 `5 s`，再做 `20 s` **无 Profiler 污染的纯净窗口测量**；随后仅在 `bs=32` 单次触发 `POST /start_profile` → `1.2 s` → `POST /stop_profile` 抓取 `torch.profiler` Timeline（避开 PyTorch/CUPTI 同进程二次启停崩溃）。
> - 脚本与归档路径：
>   - 压测脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_itl_1p1d.py`
>   - 本地汇聚 `bs=32` Timeline 归档：`/dockerdata/ukv3m/agentx_repro/runs4p4d/fixedbs_traces_bs32_20261119/`

---

## 1. 宏观结论速览

1. **为什么 64 卡在线压测中 `UKV hg18` 的 ITL（`49.9–52.2 ms`）看似比 `HiSparse`（`32.6–33.6 ms`）高，但在离线同 `bs` 对标下显著收窄并在高并发反超？**
   - 在线 `5P3D` 压测中，`UKV hg18` 单 D 承载了 `73.0–78.2` 条并发长流（是 `HiSparse` 单 D `36.9–39.0` 条的 **`2.0×`**），更高的在线 ITL 主因是**工作点批大小翻倍**，而非 UKV 单步效率落后。
   - **修复 `Baseline 3` Humming 核版本（由旧 `venv` `humming-kernels 0.1.6` 升级对齐至 `venv_hk0118` `0.1.18`）后**，在相同离线固定 `bs`（96K 独立上下文、`ignore_eos=True`）下：
     - **低并发 (`bs=8/16`)**：`PP1×TP8` + V2 Runner（`HiSparse` / `Base 2`）凭借全图（`FULL_DECODE_ONLY`，每步 `3` 次图启动）与更窄单卡权重保持优势；`UKV hg18` 单验证步耗时比 `Base 3 (hk0118)` 慢 `+2.36 ~ +3.45 ms`（`+5.9% ~ +11.5%`），比 `HiSparse` 慢 `+14.2% ~ +24.7%`。
     - **中并发 (`bs=32`)**：`UKV hg18` Verify Step p50 **`58.54 ms`**（ITL `24.39 ms`），与升级新核后的 `Base 3 (hk0118)`（`56.85 ms`，ITL `22.08 ms`）**仅差 `+1.69 ms (+3.0%)`**，与 `HiSparse u90`（`54.68 ms`，ITL `22.75 ms`）差 **`+3.86 ms (+7.1%)`**；原生 `Base 2` 在 `bs=30` 即撞上显存墙（`98.9%`）。
     - **高并发 (`bs=48/64`)**：`UKV hg18` 在 `u90` 下以极低 KV 水位（`50.6% / 66.8%`）与零长尾抖动追平并反超全部对照：
       - `bs=48`：`UKV hg18` Step p50 `73.92 ms` / ITL **`29.22 ms`**（`1,642.8 tok/s`），与 `Base 3 (hk0118)`（`73.41 ms` / `29.28 ms` / `1,639.5 tok/s`）**完全持平**，优于 `HiSparse u90/u93`（ITL `30.83 / 31.14 ms`，`p99 = 169.44 / 81.24 ms`）。
       - `bs=64`：`HiSparse u90` 在 `bs=59` 触发 `wm=0.08` 准入封顶；`HiSparse u93` 跑满 `bs=64`（Step p50 `84.39 ms` / `p99 = 128.06 ms` / ITL `35.96 ms` / `1,780.0 tok/s`）；`Base 3 (hk0118)` 跑满 `bs=64`（Step p50 `88.75 ms` / ITL `36.83 ms` / `KV 91.4%`）；而 `UKV hg18` 在 `u90` 下跑满 `bs=64` 仅占 `66.8%` KV，**Step p50 `87.40 ms` / `p99 = 89.23 ms` / ITL `34.05 ms` / `1,879.7 tok/s`**，综合延迟与吞吐**同时反超 `Base 3 (hk0118)` 与 `HiSparse u93`**！
2. **`torch.profiler`（`bs=32`）深度复核纠正了误判并定位出 `UKV hg18` 真实 `+1.69 ms/step` 差距来源**：
   - **MPS 核实**：Decode 进程**并未运行在 MPS 下**（`config.py:1380` `drop_consumer_mps_environment()` 在消费者启动时已自动清除 `CUDA_MPS_PIPE_DIRECTORY`）；`nvidia-smi` 所见 ~80 MiB 为宿主机级 `nvidia-cuda-mps-control -d` 守护进程的空上下文。
   - **DeepGEMM `7168×768` 并非瓶颈**：该核为并行 CUDA 流上的 Shared Expert `down_proj`，与 `humming 0.1.18`（Routed Experts）并发执行；`ukv_hg18` 中 `humming 0.1.18` 抢占全部 78 SM 后本身更快（`253.9 µs` vs `Base 3 hk0118` `266.2 µs`），`DeepGEMM` 虽然跨度拉长至 `222.3 µs`，但 **99.7% 完全隐藏在 `humming` 阴影内（关键路径暴露仅 `0.02 ms/step`）**。
   - **真实差距根因（合计约 `~2.5 ms/verify-step`）**：
     1. `get_mla_metadata_kernel` 每微批被重复调用 **`35–36` 次**（`flashmla.py:1475,1644` 在每层 local/remote 分段图内各自新建空 `FlashMLASchedMeta()`，对比 `Base 3` 仅 `4` 次/微批），纯 GPU 多耗 **`+1.26 ms/verify-step`**；
     2. `commit_block_table` HtoD 每微批拷贝 **`31.6 MB`**（`Base 3` 仅 `6.56 MB`），因 `PP2` 相位切换触发 `_claim_device_block_tables()` 全量标脏，且 UKV 拆分后的 18 个非堆叠表未做 `active_cols` 裁剪，多耗 **`+1.10 ms/verify-step`**；
     3. `48` 组 KV 的 Python 循环（`_update_states` + `append_row`）与 `31–35` 次分段图启动（每稀疏层跳出主图执行 5 个 UKV Eager 核）；注：Trace 中看到的 `21.6%` 空洞（`4.17 ms/mb`）被 `torch.profiler(with_stack=True)` 放大了约 `9.8 ms/mb`（无 Profiler 真实仅差 `0.84 ms/mb`）。

---

## 2. 固定 BS（`8 / 16 / 32 / 48 / 64`）全量离线 ITL 对标数据

> 标记 `*` 表示受限于 GPU KV 容量或水位触发准入封顶（`d_waiting > 0`），`Run` 为实际稳定并发数。

| 方案（1P1D 配置） | 目标 BS | 实际并发 `Run` | D KV 水位 | **均值 ITL (`ms/tok`)** | **Verify Step p50 (`ms`)** | **Verify Step p90 (`ms`)** | **Verify Step p99 (`ms`)** | MTP 接受长 | 单 D 吞吐 (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base 2` (`PP1×TP8` V2 `u90`) | `8` | `8` | `26.5%` | `10.08` | `24.85` | `25.44` | `26.71` | `2.463` | `793.9` |
| `HiSparse u90` (`PP1×TP8` V2 `u90`) | `8` | `8` | `12.6%` | `11.22` | `26.76` | `27.43` | `28.23` | `2.388` | `713.2` |
| `HiSparse u93` (`PP1×TP8` V2 `u93`) | `8` | `8` | `9.9%` | `11.14` | `27.03` | `27.77` | `28.64` | `2.427` | `718.1` |
| `Baseline 3 (hk016旧核)` (`PP2×TP4` V1 `u90`) | `8` | `8` | `11.6%` | `11.31` | `32.72` | `33.26` | `35.94` | `2.900` | `707.5` |
| **`Baseline 3 (hk0118新核)`** (`PP2×TP4` V1 `u90`) | `8` | `8` | `11.6%` | `10.80` | `29.93` | `30.27` | `30.61` | `2.769` | `740.7` |
| **`UKV hg18`** (`PP2×TP4` V1 `u90`) | `8` | `8` | `7.9%` | `14.45` | `33.38` | `36.46` | `39.21` | `2.314` | `553.6` |
| — | — | — | — | — | — | — | — | — | — |
| `Base 2` (`PP1×TP8` V2 `u90`) | `16` | `16` | `52.6%` | `13.72` | `33.35` | `34.00` | `35.22` | `2.431` | `1,166.3` |
| `HiSparse u90` (`PP1×TP8` V2 `u90`) | `16` | `16` | `25.1%` | `15.18` | `37.03` | `38.19` | `38.94` | `2.446` | `1,054.4` |
| `HiSparse u93` (`PP1×TP8` V2 `u93`) | `16` | `16` | `19.7%` | `15.52` | `36.85` | `37.85` | `38.89` | `2.374` | `1,031.1` |
| `Baseline 3 (hk016旧核)` (`PP2×TP4` V1 `u90`) | `16` | `16` | `23.0%` | `15.93` | `44.29` | `45.40` | `47.48` | `2.791` | `1,004.4` |
| **`Baseline 3 (hk0118新核)`** (`PP2×TP4` V1 `u90`) | `16` | `16` | `23.1%` | `14.75` | `39.92` | `40.59` | `41.36` | `2.711` | `1,085.0` |
| **`UKV hg18`** (`PP2×TP4` V1 `u90`) | `16` | `16` | `15.6%` | `18.57` | `42.28` | `43.14` | `45.75` | `2.280` | `861.4` |
| — | — | — | — | — | — | — | — | — | — |
| `Base 2` (`PP1×TP8` V2 `u90`) | `32` | `30*` | `98.9%` | `19.76` | `48.63` | `49.31` | `49.73` | `2.458` | `1,518.6` |
| `HiSparse u90` (`PP1×TP8` V2 `u90`) | `32` | `32` | `50.1%` | `22.75` | `54.68` | `55.86` | `57.59` | `2.410` | `1,406.8` |
| `HiSparse u93` (`PP1×TP8` V2 `u93`) | `32` | `32` | `39.2%` | `23.07` | `54.16` | `55.07` | `55.56` | `2.350` | `1,387.0` |
| `Baseline 3 (hk016旧核)` (`PP2×TP4` V1 `u90`) | `32` | `32` | `45.8%` | `25.76` | `65.48` | `66.64` | `70.11` | `2.546` | `1,242.1` |
| **`Baseline 3 (hk0118新核)`** (`PP2×TP4` V1 `u90`) | `32` | `32` | `45.9%` | `22.08` | `56.85` | `58.22` | `60.59` | `2.582` | `1,449.6` |
| **`UKV hg18`** (`PP2×TP4` V1 `u90`) | `32` | `32` | `31.6%` | `24.39` | `58.54` | `59.41` | `60.77` | `2.399` | `1,312.2` |
| — | — | — | — | — | — | — | — | — | — |
| `HiSparse u90` (`PP1×TP8` V2 `u90`) | `48` | `48` | `75.0%` | `30.83` | `74.12` | `75.36` | `169.44` | `2.422` | `1,557.0` |
| `HiSparse u93` (`PP1×TP8` V2 `u93`) | `48` | `48` | `58.8%` | `31.14` | `73.17` | `74.29` | `81.24` | `2.353` | `1,541.2` |
| `Baseline 3 (hk016旧核)` (`PP2×TP4` V1 `u90`) | `48` | `48` | `68.6%` | `34.57` | `82.68` | `87.80` | `89.82` | `2.411` | `1,388.4` |
| **`Baseline 3 (hk0118新核)`** (`PP2×TP4` V1 `u90`) | `48` | `48` | `68.7%` | `29.28` | `73.41` | `75.33` | `77.06` | `2.512` | `1,639.5` |
| **`UKV hg18`** (`PP2×TP4` V1 `u90`) | `48` | `48` | `50.6%` | **`29.22`** | `73.92` | `74.62` | **`75.66`** | `2.527` | **`1,642.8`** |
| — | — | — | — | — | — | — | — | — | — |
| `HiSparse u90` (`PP1×TP8` V2 `u90`) | `64` | `59*` | `92.5%` | `34.53` | `83.12` | `84.45` | `199.77` | `2.438` | `1,708.5` |
| `HiSparse u93` (`PP1×TP8` V2 `u93`) | `64` | `64` | `78.4%` | `35.96` | `84.39` | `85.40` | `128.06` | `2.378` | `1,780.0` |
| `Baseline 3 (hk016旧核)` (`PP2×TP4` V1 `u90`) | `64` | `64` | `91.3%` | `44.68` | `99.03` | `102.14` | `103.58` | `2.228` | `1,432.4` |
| **`Baseline 3 (hk0118新核)`** (`PP2×TP4` V1 `u90`) | `64` | `64` | `91.4%` | `36.83` | `88.75` | `92.20` | `93.85` | `2.419` | `1,737.6` |
| **`UKV hg18`** (`PP2×TP4` V1 `u90`) | `64` | `64` | `66.8%` | **`34.05`** | **`87.40`** | `88.31` | **`89.23`** | `2.566` | **`1,879.7`** |

---

## 3. `bs=32` `torch.profiler` Timeline 深度拆解（单 Verify Step 归一化）

所有 5 组均在 `bs=32`（`Base 2` 为 `bs=30`）采集了完整 GPU/CPU Timeline（`1.2 s`，约 `19–23` 个连续验证步），归一化到单验证步后的关键耗时如下：

| 指标 / 算子族（`ms / verify step`） | `HiSparse u90` (`PP1×TP8`) | `Baseline 3` (`PP0 / PP1`) | **`UKV hg18`** (`PP0 / PP1`) | 差异归因 |
| :--- | :---: | :---: | :---: | :--- |
| **端到端 Verify Step p50** | `54.68 ms` | `65.48 ms` | **`58.54 ms`** | `UKV` 较 `HiSparse` `+3.86 ms (+7.1%)`，较 `Base 3` `−6.94 ms (−10.6%)` |
| **GPU Busy / Idle (气泡占比)** | `97.8% / 2.2%` | `99.4% / 0.6%` (`PP0`), `92.9% / 7.1%` (`PP1`) | `99.4% / 0.6%` (`PP0`), **`78.4% / 21.6%` (`PP1`)** | `UKV PP1` 存在 `~12.6 ms/step` 显著 GPU 空转气泡 |
| **CUDA Graph 启动次数 / 步** | **`~3.0` 次/步** (`FULL_DECODE_ONLY`) | `~31–40` 次/步 (`FULL_AND_PIECEWISE`) | **`~46–52` 次/步** (`FULL_AND_PIECEWISE`) | `UKV` 分段捕图导致大量主机发射与同步碎片 |
| **`MoE_Humming` GEMM** | `18.60 ms` | `33.97 / 34.64 ms` (`128×128` 旧 tile) | **`18.23 / 19.61 ms`** (`512×128` 新 tile) | `venv_hk0118` 新 Humming 核使 `UKV` 与 `HiSparse` 持平，大幅快于 `Base 3` |
| **`DeepGEMM 7168×(768\|384)`** | `1.39 ms` (`p50=18.7 µs`) | `1.41 / 1.75 ms` (`p50=26.2 µs`) | **`4.80 / 8.35 ms`** (**`p50=222.3 µs`**) | **`UKV` 异常劣化 `8.5×`，单步白白损失 `+6.60 ms`** |
| **其余 `Dense_GEMM`** | `13.53 ms` | `9.32 / 10.66 ms` | `7.24 / 8.44 ms` | 正常（`PP2` 单阶段层数减半） |
| **`FlashMLA_Sparse_Decode`** | `7.99 ms` | `4.68 / 4.70 ms` | `4.34 / 4.36 ms` | 正常（`PP2` 每阶段半数层） |
| **`Indexer_MQA_Logits`** | `4.34 ms` | `3.96 / 2.23 ms` | `3.10 / 1.74 ms` | 正常 |
| **卸载 / 页表 / 元数据开销** | `2.93 ms` (`hisparse_gather_compact`) | `0.30 / 0.32 ms` (`HtoD`) | **`2.07 / 2.39 ms`** (`HtoD` `1.06` + `get_mla_metadata` `1.06` + `DtoH` `0.27`) | `UKV` 显式内核拷贝开销实际低于 `HiSparse` 的 `gather_compact` |
| **All-Stream 真实 GPU 空洞 (`>300 µs`)** | **`0.20 ms/step`** (`7` 次) | `1.49 ms/step` (`77` 次，最大 `0.66 ms`) | **`6.42 ms/step`** (`199` 次，单次高达 **`3.3–4.8 ms`**) | `UKV PP1` 每次 `ncclSendRecv` 后等待 `Memcpy HtoD` 出现 `3.3–4.8 ms` 串行停顿 |

---

## 4. P0 优化落地与 `UKV hg19 (P0)` 离线 `bs=8/16/32/48/64` 验收结果

在 `/dockerdata/wt-ukv-hg` 落地两项 P0 优化（部署至 `trees/hg19`），并通过 `29/29` 项 GPU/CPU 单测门禁：

1. **P0-1：`_remote_tail` 单缓存直通（`vllm/models/deepseek_v4/nvidia/flashmla.py`，`UNIFIED_KV_REMOTE_TAIL_SINGLE_CACHE=1`）**
   - 经 H20-3e 硬件实测核验：DeepSeek-V4（`584B MODEL1`）不支持跨层复用的 `V3.2` 全宽 `is_full_width_plan` 缩放（强制复用会因动态 `local_lens/remote_lens` 越界触发 IMA，而取消 `topk_length` 做全宽 1024 掩码反而慢 `+12.3 µs/层`）。
   - 将 `_remote_tail` 由原先“哑零长 `swa_cache` + `extra_k_cache=staging_cache`”双缓存调用改为直接单缓存 `k_cache=staging_cache.unsqueeze(-2), indices=remote_indices, topk_length=remote_lens`，消除了每个查询词元上被强制补齐的 64-token 哑 SWA 块（`orig_topk_padded = max(ceil(0, 64), 64) = 64`），数值误差 `< 5e-4`（0 长度行差为 `0.0`），在 `bs=32` 实测降低稀疏 FlashMLA 耗时 `~83 µs/微批`（`~0.17 ms/verify-step`）。
2. **P0-2：PP 解码步调独立非偏置页表 HBM Shadow + 单发射 Triton D2D（`vllm/v1/worker/block_table.py`、`vllm/v1/worker/gpu_model_runner.py`，`UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1`）**
   - 为 PP2 两个相位各自的 18 个非 `partial` standalone `BlockTable` 分配 `shadow_rows = 128` 行的 HBM 影子页表（同时释放 `_register_pp_writeback_patch_sinks()` 中原本为这 18 个表分配的 ~504 MB 无效 sink，**净 HBM 增量 ≈ 0 MB、零 KV 块损失**）。
   - 相位切换 `_claim_device_block_tables()` 仅调用 `mark_dirty(shadow=False)`，保留影子页表的增量脏行与增量追加状态；每步通过单发射 `_scatter_multi_table_cells_kernel`（`1.2 µs`）同步极少量新增块 ID，再通过单发射列宽裁剪 Triton 核 `_copy_2d_tables_kernel`（`13.0–14.4 µs`）以 4,800 GB/s HBM 带宽刷入 CUDA Graph 绑定的共享页表。
   - `bs=32` `torch.profiler` 实测：`HtoD` 拷贝量由 **`33.07 MB/微批` 骤降 `−95.1%` 至 `1.61 MB/微批`**，GPU `HtoD` 耗时由 `710.4 µs/微批` 压至 `126.7 µs` + `15.6 µs` D2D/Scatter = **`142.3 µs/微批`（单步立省 `1.14 ms/verify-step`，`bs=64` 立省 `~2.2+ ms/verify-step`）**。

### `UKV hg19 (P0)` vs `UKV hg18` / `Baseline 3 (hk0118)` / `HiSparse` 全并发对比（96K 独立上下文、`ignore_eos=True`）

| 目标 BS | `HiSparse u90 / u93` (`Step p50 / ITL / Tok/s`) | `Baseline 3 (hk0118)` (`Step p50 / ITL / Tok/s`) | `UKV hg18` (`Step p50 / ITL / Tok/s`) | **`UKV hg19 (P0)`** (`Step p50 / p99 / ITL / Tok/s / KV%`) | `hg19` vs `hg18` (`Step / ITL`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`8`** | `26.76 / 11.22 / 713` · `27.03 / 11.14 / 718` | `29.93 / 10.80 / 740.7` | `33.38 / 14.45 / 553.6` | `32.97 / 39.83 / 14.39 / 555.9` (`7.9%`) | `−0.41 ms / −0.4%` |
| **`16`** | `37.03 / 15.18 / 1,054` · `36.85 / 15.52 / 1,031` | `39.92 / 14.75 / 1,085.0` | `42.28 / 18.57 / 861.4` | `41.54 / 44.25 / 17.96 / 890.9` (`15.6%`) | `−0.74 ms / −3.3%` |
| **`32`** | `54.68 / 22.75 / 1,407` · `54.16 / 23.07 / 1,387` | `56.85 / 22.08 / 1,449.6` | `58.54 / 24.39 / 1,312.2` | **`57.67 / 59.60 / 22.96 / 1,393.7`** (`32.6%`) | **`−0.87 ms / −5.9%`** |
| **`48`** | `74.12 / 30.83 / 1,557` · `73.17 / 31.14 / 1,541` | `73.41 / 29.28 / 1,639.5` | `73.92 / 29.22 / 1,642.8` | **`70.93 / 73.15 / 27.79 / 1,726.9`** (`50.7%`) | **`−2.99 ms (−4.0%) / −4.9%`** |
| **`64`** | `59*` 封顶 (`34.53`) · `84.39 / 35.96 / 1,780` | `88.75 / 36.83 / 1,737.6` | `87.40 / 34.05 / 1,879.7` | **`83.86 / 85.84 / 32.53 / 1,967.1`** (`66.9%`) | **`−3.54 ms (−4.1%) / −4.5%`** |

---

## 5. `ukv_hg19_pp0` 8–10 ms 空泡根因剖析与 P1 优化（`UKV hg20`）验收结果

### 5.1 为什么 `ukv_hg19_pp0` Trace 中相邻 `execute_context` 之间有 8–12 ms GPU 空泡？

通过对 `ukv_hg19_pp0` 与 `ukv_hg19_pp1`（以及 `base3_hk0118_pp0 / pp1`）做跨流与跨阶段因果对齐，该 8–12 ms 空泡的精确机制如下：
1. **PP2 流水线阶段级反压（Pipeline Stage Imbalance Backpressure）**：`PP0` 仅执行前半部分模型层，而 `PP1` 除了执行后半部分模型层外，还必须完成 `lm_head + sample_tokens + propose_draft_token_ids (MTP k=2)`，并在最后通过 `pp_token_ring.py:150` 的 `ncclDevKernel_Broadcast_RING_LL` 将采样/草稿 token 回传给 `PP0` 后，`PP0` 才能启动下一轮同相位微批的 `counts_to_cpu` 与前向计算。
2. **Trace 精确时间对齐证明**：在 `ukv_hg19_pp0` 中，所有 `32` 个 `> 2 ms` 的非广播 GPU 空洞（均值 `10.58 ms/mb`），其结束边界均**精准紧贴**（误差 `2.5 µs`）于 `ncclDevKernel_Broadcast_RING_LL` 完成的瞬间；随后 `tid=100` 立刻发起 `pp_token_ring.py:171 (counts_to_cpu)` 进入下一微批。
3. **为何在 `torch.profiler(with_stack=True)` Trace 中被放大到 ~10 ms（而真实无 Profiler 运行中空泡远小得多）**：
   - `ukv_hg19_pp0` 纯 GPU 忙时仅 `27.46 ms/mb`（与 `Base 3 hk0118_pp0` `27.00 ms/mb` 几乎一致）；
   - `ukv_hg19_pp1` 在无 Profiler 时整微批仅 `28.83 ms`（`57.67 / 2`），因此真实运行中 `PP0` 等待 `PP1` 的空泡仅 **`~1.4 ms/mb`**；
   - 但在 `with_stack=True` 下，`PP1` 因叠加 `15` 层 UKV 拆分与 `sample_tokens + propose_draft`（`9.08 ms/mb` Python 调用栈开销），导致 `PP1` 周期被拉长到 `38.57 ms/mb`，进而迫使 `PP0` 在 `Broadcast_RING_LL` 处多等 **`~10–12 ms/mb`**（对比 `Base 3` `PP1` 仅 `29.48 ms/mb`，故 `Base 3 PP0` 无此放大空洞）。

### 5.2 P1 优化落地（`UKV hg20`，`trees/hg20` + `trees/hg20_ext`）

1. **P1-1：DSv4 Token-Addressed Graph-Front 全链单图融合（`unified_kv_peer_fetch.cu`、`peer_fetch.py`、`staging_provider.py`、`flashmla.py`，`UNIFIED_KV_DSV4_GRAPH_FRONT=1`）**
   - 在 C++ 扩展中新增无分配接口 `build_and_publish_plan_into` 及驱动层节点原地更新接口 `token_publish_graph_nodes / update_token_publish_graph`（`cuGraphExecKernelNodeSetParams`，主机更新耗时仅 **`2.14 µs`**），并通过 5,494 个真实 miss 页的 bit-exact 单测校验。
   - 在 `flashmla.py` 中实现 `_try_forward_decode_graph_front`（按热命中门控 `seen >= 2` + 64 槽 LRU 缓存），将每层稀疏 MLA 的 `detect_compact_global_tokbuf -> mark_counted -> publish -> map_row -> local_head -> wait_completion -> remote_tail -> merge_sink -> snapshot_control` 全部捕获进 **1 次 `cudaGraphLaunch`**；`bs=32` Trace 实锤每微批前置 Eager UKV 核发射由 **`60.0` 次骤降至 `0.0` 次（100% 进图）**。
2. **P1-2：DSv4 高优先级旁路流 `tokbuf_fill` 重叠 + 宿主微开销裁剪（`gpu_model_runner.py`、`peer_fetch.py`、`flashmla.py`）**
   - 开启 DSv4 (`576+8` 布局) 的 `fill_mode="stream"`，将 `ukv_tokbuf_fill_kernel`（`0.38–0.40 ms/mb`）从主计算流迁至高优先级旁路流与 `o_proj + MoE` 并行重叠；同时跳过 `in_stream_completion` 模式下无人等待的 `record_published` 事件，并对 `_decode_rows_resident` 增加前 16 列短路探测。
   - `bs=32` `torch.profiler` 实测：`PP1` 纯 GPU 忙时从 `hg19` 的 **`32.91 ms/mb` 降至 `30.41 ms/mb`（`−2.50 ms/mb`）**，`PP0` 降至 **`27.03 ms/mb`**（已与 `Baseline 3 hk0118` `27.00 ms/mb` 持平），`ncclAllGather` TP 偏斜等待从 `3.58 ms/mb` 减半至 `1.72 ms/mb`。

### 5.3 `UKV hg20 (P1)` 全并发离线验收（`bs=8/16/32/48/64`，96K 独立上下文、`ignore_eos=True`）

| 目标 BS | `Base 3 (hk0118)` (`Step p50 / ITL / Tok/s`) | `UKV hg18` (`Step p50 / ITL / Tok/s`) | `UKV hg19 (P0)` (`Step p50 / ITL / Tok/s`) | **`UKV hg20 (P1)`** (`Step p50 / p90 / ITL / Tok/s / KV%`) | `hg20` vs `hg18` (`Step p50 / Tok/s`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`8`** | `29.93 / 10.80 / 740.7` | `33.38 / 14.45 / 553.6` | `32.97 / 14.39 / 555.9` | **`32.58 / 34.65 / 13.58 / 589.1`** (`7.8%`) | **`−0.80 ms / +6.4%`** |
| **`16`** | `39.92 / 14.75 / 1,085.0` | `42.28 / 18.57 / 861.4` | `41.54 / 17.96 / 890.9` | **`40.92 / 41.98 / 17.98 / 890.0`** (`15.6%`) | **`−1.36 ms / +3.3%`** |
| **`32`** | `56.85 / 22.08 / 1,449.6` | `58.54 / 24.39 / 1,312.2` | `57.67 / 22.96 / 1,393.7` | **`57.45 / 58.19 / 23.49 / 1,362.2`** (`32.6%`) | **`−1.09 ms / +3.8%`** |
| **`48`** | `73.41 / 29.28 / 1,639.5` | `73.92 / 29.22 / 1,642.8` | `70.93 / 27.79 / 1,726.9` | **`70.55 / 71.48 / 27.48 / 1,746.9`** (`50.2%`) | **`−3.37 ms (−4.6%) / +6.3%`** |
| **`64`** | `88.75 / 36.83 / 1,737.6` | `87.40 / 34.05 / 1,879.7` | `83.86 / 32.53 / 1,967.1` | **`83.34 / 84.32 / 32.44 / 1,972.6`** (`67.3%`) | **`−4.06 ms (−4.6%) / +4.9%`** |

> **工程备注（在线部署前必做收口）**：`hg20` 当前对首次热命中的 `(bucket, num_decodes)` 采用运行时懒捕获（`seen == 2`），因此在 `bs=48` / `bs=64` 的 20s 窗口内记录到了 1 次一次性捕图尖峰（`Step p99 = 813 / 826 ms`，而 `p90` 稳定在 `71.48 / 84.32 ms`）。在投入 64 卡在线生产压测前，需将 `graph-front` 捕获前移至启动 warmup 阶段（与 `_maybe_capture_fused_split` 一致），彻底消除在线首遇新批大小的捕获停顿。
