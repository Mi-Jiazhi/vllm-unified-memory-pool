# DeepSeek-V4-Pro 64 卡 Unified KV（`5P3D` & `4P4D`）全链路架构优化与实验总结报告（2026-11-16）

本文档系统汇总 **64 卡 H20-3e 集群**（8 台 × 8 卡，单机 `2.2 TiB` DRAM + `8 × RoCE RDMA`，头节点 `28.12.27.89`）上，**`DeepSeek-V4-Pro`（61 层 + `MTP k=2`，`PP2 × TP4`，`Humming W4A8 MoE`，`256K` 上下文，Decode `gpu_memory_utilization = 0.90`）** 在 **Unified KV 池守恒架构（`UNIFIED_KV_CONSERVE_POOL=1`）** 下的完整架构演进、核心机制设计、`torch.profiler` 微秒级剖析、深水区缺陷根治记录以及 `4P4D` / `5P3D` 全矩阵端到端压测结论。

> **实验判定准则**：所有测试节点软硬件环境完全同构，单次运行随机波动参考约 $\pm 2\%$，全文统一采用 **$|\Delta| > 3\%$** 作为显著性判定阈值。

---

## 1. 宏观架构演进主线与全局核心结论（Executive Summary）

在长上下文多轮智能体（`inferencex-agentx-mvp`，平均输入 `~81K` tokens、峰值 `255K` tokens，长思考链输出）负载下，64 卡集群存在两种典型预填充—解码（P/D）物理配比：**对称 `4P4D`**（4 对共置 `P+D`）与 **非对称 `5P3D`**（3 对共置 `P+D` + 1 台双实例独立纯预填充 `P3, P4`）。围绕“如何在 `0.90` 生产显存水位下同时打满解码吞吐并压低首字延迟（TTFT / TTFOT）”，Unified KV 经历了清晰的**三代架构跃迁**：

1. **第一代（`hg11` 对称 `4P4D UKV` & `hg13 B3` 两跳 Store 版 `5P3D`）—— 突破原生 Decode 显存死锁墙**：
   - 原生非守恒 vLLM 在 `5P3D` 下因 3 台 D 物理容量上限仅能容纳 `~207` 条会话，在 `P320` 下撞死 `98.9%` 显存墙（`193.8` 条请求堵死在 `D_wait` 队列、触发 `545` 次全量重算抢占），吞吐跌至 `1,932.5 tok/s`、TTFT p50 恶化至 `59.50 s`。
   - Unified KV 通过 **D 侧 `40%` 热页部分驻留 + P 侧 `60%` 冷页托管与同机 NVLink/IPC 按需拉取（Peer Fetch）+ C4A 导出先于置换（`hg13 B3`）**，彻底拆除了 D 侧容量墙；但 `hg13 B3` 中独立节点 `P3/P4` 产出的 KV 需经“写 Mooncake Store $\rightarrow$ 共置 `P0..P2` 重拉并重算尾块”两跳中转，`P3/P4` GPU 利用率仅 `43.6% / 55.8%`，TTFT p50 仍停留在 `44.33 s`。
2. **第二代（`hg14`：`P2-Import v2` 源端预置换 + `0-token` OOB 直通导入）—— 打通独立 P 到共置 P 的单跳 RDMA 快车道**：
   - 提出并实现 **源端 C4A 预置换 + 去重整帧单次 RDMA 直拉 + 共置 `P0..P2` 零计算同态交接（`0-token`）+ OOB 步中跨步切穿**，使 `P3/P4` 承接 `43.7%` 流量，**TTFT p50 腰斩 `-47.2%` 至 `23.40 s`**，全窗口吞吐升至 **`2,689.29 tok/s`（首次以 3D 反超 4D 原生 Baseline `+7.1%`）**。
   - **暴露的三大残余瓶颈**：① D 侧重尾波峰偶发触顶时依赖权宜方案 `ukv_preempted` 杀流退回代理重提（`15` 次），连带销毁 P 侧冷页并强制 100% 硬算已生成思考段；② 代理单一 `helper_inflight <= 14` 将“第一跳计算”与“第二跳排队拉取”耦合锁死，导致直连轨与导入轨出现 `44.68 s vs 15.32 s` 的双轨 TTFT 撕裂；③ `P3/P4` 关闭 `PRODUCER_C4A_APC` 后本地 HBM 前缀命中率跌至 `1.4%`，且并发同前缀仍残留 `15` 次 `HTTP 500` 白算回退。
3. **第三代（`hg15`：D 侧 `50 GiB/机` 原位 Host Swap + `5P3D P2-Import v3`）—— 零重算峰值吸收与双轨延迟全面弥合**：
   - **D 侧 `50 GiB/机` 锁页交换池与弹跳聚合单次 DMA**：利用单机 `2.2 TiB` 充裕内存，在每张 D 卡建立 `12.5 GiB`（单机 4 卡 `50 GiB`、单 D 实例 `100 GiB`）预缺页锁页交换池，配合 `256 MiB` HBM Staging 单次连续 `cudaMemcpyAsync`，以 **`0.409 ms` Host CPU 开销（`torch.profiler` 验证 `cudaGraphLaunch` 零恶化）** 与 **`< 4 ms` 异步 PCIe Gen5 DMA** 原位吸收 **`216 次`** 峰值换出并 **100% 成对换回**，**`ukv_preempted` 杀流重提彻底归零（`15 -> 0`）**。
   - **代理计算/租约配额解耦 + `P3/P4` C4A 写时复制（CoW）本地 APC + OOB 置换切穿**：`P3/P4` **`HTTP 500` 从 `15` 次彻底归零**，本地零拷贝 HBM APC 命中率跃升至 **`21.1% / 19.4%`**（同前缀风暴门禁达 `81.25%`），`g4` GPU 利用率升至 **`84.6% / 85.3%`**，`P0..P2` 门口排队再砍 **`-38.8%`**，直连轨 TTFT p50 暴降 **`-39.6%`（`44.68 -> 26.97 s`）**。
   - **最终端到端战果（64 卡 `P320`）**：
     - **同拓扑对比 `5P3D Baseline`**：全窗口完成请求数 **`+42.6%`（`7,755` vs `5,438` 条）**，全窗口输出吞吐 **`+43.0%`（`2,764.40` vs `1,932.51 tok/s`）**，稳态 `[300, 1800)s` 吞吐 **`+48.7%`（`3,679.1` vs `2,473.5 tok/s`）**，客户端 TTFT p50 快 **`-68.6%`（`18.68` vs `59.50 s`）**，TTFOT 均值快 **`-50.4%`（`62.65` vs `126.19 s`）**！
     - **跨拓扑对比 `4P4D Baseline` & `4P4D UKV`**：在少 1 路解码器（`3D` vs `4D`）的前提下，全窗口吞吐反超 `4P4D Baseline` **`+10.1%`**，完成请求数超越 `4P4D Baseline` **`+6.8%`** 并超越 `4P4D UKV` **`+3.4%`（`7,755` vs `7,500` 条）**；同时取得**全场 64 卡所有拓扑中最快的客户端 TTFT p50（`18.68 s`，快于 `4P4D Baseline` 的 `19.74 s`）与全场最快的 TTFOT（均值 `62.65 s` / p50 `46.21 s`）**！

---

## 2. 核心架构设计与技术机制详解

### 2.1 D 侧 50 GiB/机原位锁页 Host Swap 与零 Host 瓶颈异步 DMA（`hg15` WP1–WP2）

1. **为什么原位 Host Swap 远优于杀流重提（`ukv_preempted`）**：
   - 在池守恒架构中，一条 97K 上下文请求在 D 单卡仅占 `~1,182` 个物理块（`~181.6 MiB/GPU`），而其 `60%` 冷页底座与 `peer_fetch` 页表完好驻留在同机 P 池中。杀流重提会连带销毁 P 侧数千个冷页块并迫使重算全部已生成 `<think>` 序列（耗时 `3–17 s`）；原位挂起则保持 NIXL 租约心跳与 P 侧冷页 **100% 冻结不动**，仅将 D 侧私有块异步暂存至主机锁页内存。
2. **双层零 Host 停顿传输快径（规避 Driver 535 无 `cuMemcpyBatchAsync` 下的千次驱动锁争用）**：
   - **启动期预缺页（Eager Pre-Fault）**：`ConsumerHostSwapPool` 启动时一次性分配并清零锁定 `torch.zeros((85504, bytes_per_block), dtype=torch.uint8, pin_memory=True)`（`PP0` 单卡 `12.52 GiB` / 单机 4 卡 **`50.08 GiB`**，`PP1` 单卡 `12.38 GiB` / 单机 4 卡 **`49.52 GiB`**，仅占 `2.2 TiB` 主机内存 `2.2%`，在容器 `ulimit -l=64` 下通过 CUDA 驱动层 `cudaHostAlloc` 零报错加载），彻底消除运行期首次 `D2H` 的内核缺页中断。
   - **连续游程合并 + `256 MiB` HBM Staging 单次连续 DMA**：
     - 当连续物理块游程数 `<= 32` 时，直接通过 `ops.swap_blocks_batch` 提交；
     - 当高并发下物理块高度碎片化（`> 32` 段）时，在专用低优先级流 `_swap_stream` 上先通过 **16 槽事件栅栏锁页索引环（`_NUM_PINNED_IDX_SLOTS = 16`）** 将块号拷入 GPU，再用 `torch.index_select` 在 `256 MiB` `_staging_hbm` 内以 `~4 TB/s` 聚合成连续区段（`~40 µs`），最后仅发起 **1 次连续大块 `cudaMemcpyAsync(..., D2H)`** 落入 `host_slab`（驱动提交仅 **`9 µs`**，PCIe Gen5 DMA 全程占用 **`0` GPU SM**，与后续解码步 100% 异步重叠）。
3. **跨层双射重映射（Bijective Frame Remap $\pi: B_{\text{old}} \leftrightarrow B_{\text{new}}$）与流水线/投机一致性**：
   - **双端同构换块**：换出时 `detach_blocks_for_ukv_swap` 提取去重物理块列表 $B_{\text{old}}$ 并挂载至 `_pending_swap_out_frees`（待 `D2H` Event 排空后归还 `block_pool`），冻结逻辑块表槽位；换入时（满足 `num_output_placeholders == 0` 且空闲块 $\ge M + 512$ 滞回水线）`reattach_blocks_for_ukv_swap` 分配新物理块 $B_{\text{new}}$，按双射 $\pi(b_k)=b'_k$ 同步更新 Scheduler `req_to_blocks`、`C4ABundleAllocator`、`PartialResidencyManager.residency_store` 以及 Worker `req_state.block_ids`（C 级 `map(lut.__getitem__, row)` 加速，48 组重映射 `< 0.6 ms`）；C++ `WorkerLru.sync_row` 自动保留逻辑页热度与频次并切换至新物理块号。
   - **`PP=2 + AsyncScheduler + MTP(k=2)` 三项跨层不变量保障**：
     1. 非当值相位批（`_pp_phase_batches`）跨批摘除换出请求后立即执行 `condense() + refresh_metadata()`，消除跨步 `_req_ids` 空洞；
     2. `AsyncScheduler` 为每条请求分配独立的草稿占位列表副本，换出/换入时重绑定 `[]` 而不原地 `.clear()` 共享模板；
     3. 处于 PP 轮休驻留态（`parked_block_rows`）的请求在换出前强制执行 `sync_parked_block_ids` 将 C++ 写回置换后的最新块表同步回 Python 列表，杜绝远端页所有权失配。

### 2.2 `5P3D` 预填充双轨提效与 C4A 写时复制（CoW）私有化（`hg14` $\rightarrow$ `hg15` WP3–WP4）

1. **源端预置换 + 去重整帧 RDMA 直拉 + `0-token` OOB 中转（`hg14` 底座）**：
   - `P3/P4` 预填充结束时完成 C4A 热冷页聚簇重排并导出 `c4a_bundle_frames`；共置 `P0..P2` 通过 ZMQ OOB 命令通道在 GPU 忙步期间并发发起单次去重整帧 NIXL RDMA READ（传输体积削减 `-88.3%`），到齐后 `0` 前向计算直接同态复刻 C4A 页表交接给同机 `D0..D2`。
2. **代理跨跳计算配额与 RDMA 租约配额解耦 + D 侧软门控匀峰（`hg15` WP3）**：
   - 在 `ukv_pair_proxy_rs.py` 中将原单一 `helper_inflight` 拆分为 **`helper_compute_inflight`（上限 `10`，`P3/P4` HTTP 200 返回即刻释放）** 与 **`helper_lease_inflight`（上限 `36`，下游 `P0..P2` 完成 `0-token` RDMA 拉取后释放，将 `g4` 峰值显存封顶在 `< 45%`）**，彻底消除下游排队对 `P3/P4` 算力准入的反锁；同时将 `--decode-token-soft-cap` 收紧至 `5,000,000` 提前平滑跨对负载。
3. **独立源端 `P3/P4` C4A 本地 HBM APC 恢复 + 按需 CoW 克隆 + OOB 置换切穿（`hg15` WP4）**：
   - 重新开启 `P3/P4` 的 `UNIFIED_KV_PRODUCER_C4A_APC=1`（保持 `external_hits=False` 本地同构命中）与 `defer_swap=True`；
   - 新增 `KVCacheCoordinator.privatize_c4a_bundle_if_shared`：当并发请求或本地前缀缓存共享 C4A 物理块（`eff_ref > len(managers)`）时，从空闲池分配新私有块，在 Worker C4A 流上用 `index_select + index_copy_` 执行微秒级设备内 HBM-to-HBM 克隆后再执行 `swap_packed_slots`，既 **100% 根除 `is not private` `HTTP 500` 报错**，又保护缓存原块不被污染；
   - 通过 OOB ZMQ `CMD_HANDOFF_AND_C4A_SWAPS` $\rightarrow$ `C4A_SWAP_DONE` 同步闭环绕开 `VLLM_ENGINE_SCHEDULE_AHEAD` 已入队预填步的头阻塞，将 `P3/P4` 单请求平均处理时间稳定在 `~8.3 s`。

---

## 3. M1 单测矩阵与 M2 32 卡门禁 + `torch.profiler` 微观验证

### 3.1 M1 专项单元测试（全部 PASS）

在 `/dockerdata/wt-ukv-hg` 下构建并运行全部专项单测（共 **59 项用例 100% PASS**）：
- `tests/v1/unified_kv/test_d_host_swap.py`（10 项）：覆盖 `50 GiB/机` 配置换算、连续段分配器合并、`ConsumerHostSwapPool` 碎片/连续双路径字节级往返一致性、`PartialResidencyManager + C4ABundleAllocator + WorkerLru` 写回后双射换块、Scheduler 挂起/滞回恢复/超时逃生阀、PP 双相位跨批 `condense()` 回归、`AsyncScheduler` 共享草稿占位符隔离回归、`parked_block_rows` 写回同步回归及代理双配额解耦。
- `tests/v1/unified_kv/test_c4a_cow_privatize.py`（2 项）：覆盖顺序本地 HBM APC 命中 CoW 克隆与并发同前缀风暴零污染。
- 既有联调回归：`test_zero_token_p2_import.py`、`test_c4a_export_before_swap.py`、`test_preempt_resubmit.py`、`test_c4a_permutation_manager.py`、`test_gpu_model_runner.py` 全部 PASS。

### 3.2 M2 32 卡 `2P1D` 三大门禁与 `torch.profiler` Host 零瓶颈剖析

在 4 台指定 H20-3e 节点（`g1 = 28.12.128.166 + 28.12.131.87`，`pe = 28.12.25.175 + 28.12.25.81`）上完成实测验收（归档于 `m2_gate_hg15_swap_cow_prof/`）：

| 门禁项 | 测试工况 | 实测关键指标 | 结论 |
| :--- | :--- | :--- | :---: |
| **门禁 A：50 GiB/机交换池 + 强制高频 Swap 一致性** | `64K` 与 `96K` 长上下文每 6 步强制触发 `Swap-Out -> Swap-In`（累计 `44` 次），`temp=0` | • 8 张 D 卡在 `ulimit -l=64` 下 `7.2–8.5 s` 完成 `50 GiB/机` 锁页预缺页<br>• 输出与无 Swap 基准 **100% 逐字符完全一致**，`ukv_resubmits = 0`，排水后 `D0` KV = `0.00%` | **PASS** |
| **门禁 B：`P3` 16 路并发同前缀风暴 CoW 验证** | `16` 条并发 `64K`（`56K` 共享前缀 + `8K` 独立尾段）打入 `P3` | • **`16 / 16` 全部精确命中**，**`HTTP 500 = 0`**<br>• `P3` 本地零拷贝 HBM APC 命中率从 `1.4%` 跃升至 **`81.25%`** | **PASS** |
| **门禁 C：`torch.profiler` Decode Host 零瓶颈验证** | 12 路 `32K` 稳态并发解码（`CG=288`），对比纯解码 `baseline` 与每 4 步强制 Swap 的 `active_swap` Trace | • **`cudaGraphLaunch` Host CPU 中位数：`0.028 ms` vs 基线 `0.037 ms`（零锁争用、零恶化）**<br>• **`submit_swap_out` Host CPU 中位数仅 `0.409 ms`**（单次连续 `cudaMemcpyAsync` 驱动提交仅 `9 µs`）<br>• `_swap_stream`（stream 144）异步 `D2H = 1.435 ms`、`H2D = 1.208 ms`（`~49 GB/s`，`0` GPU SM）<br>• C 级映射优化后 `submit_swap_in` 全流程 Host CPU `< 1.0 ms`，完全隐藏在 PP 跨阶段同步窗口内 | **PASS** |

---

## 4. M3 64 卡全量压测全景对比（`inferencex-agentx-mvp`，`P320`，`1800s + 600s`）

### 4.1 同拓扑 `5P3D` 四代演进纵览（`Baseline` $\rightarrow$ `B3` $\rightarrow$ `hg14` $\rightarrow$ `hg15`）

| 指标维度（64 卡 `5P3D P320`，`util=0.90`） | **`5P3D Baseline`**<br>`H8m_u90_5p3d_p320` | **`5P3D UKV (B3)`**<br>`ukvhg13_c4a_b3` | **`5P3D P2-Imp v2`**<br>`ukvhg14_p2imp_v2_r3` | **`5P3D Swap+P2-Imp v3`**<br>`ukvhg15_swap_p2imp_v3_r5` | **`hg15` vs `hg14`** | **`hg15` vs `5P3D Base`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **客户端错误 / `P3,P4` 500 / 崩溃** | `0 / — / 0` | `0 / 0 / 0` | `0 / 15 / 0` | **`0 / 0 / 0`** | **根除 15 次 500** | 零错误 |
| **D 侧破坏性抢占 / 杀流重提** | `545`（全量重算） | `~12`（杀流重提） | `15`（杀流重提） | **`0`（`216` 次原位 Swap 吸收）** | **`-100%`（零重算）** | **`-100%`** |
| **全窗口完成请求数（`reqs`）** | `5,438` | `6,633` | `7,433` | **`7,755`** | **`+4.3%` (`+322` 条)** | **`+42.6%` (`+2,317` 条!)** |
| **全窗口输出吞吐（`tok/s`）** | `1,932.51` | `2,413.16` | `2,689.29` | **`2,764.40`** | `+2.8%` (在波动内偏优) | **`+43.0%`** |
| **稳态 `[300, 1800)s` 吞吐（`tok/s`）** | `2,473.5` (`2,441.4`*) | `3,232.5`* | `3,569.2` (`3,479.0`*) | **`3,679.1` (`3,573.1`*)** | `+3.1%` (`+2.7%`*) | **`+48.7%` (`+46.4%`*)** |
| **后半稳态 `[900, 1800)s`（`tok/s`）** | `2,547.8` (`2,490.4`*) | `3,381.8`* | `3,682.3` (`3,570.5`*) | **`3,789.3` (`3,663.5`*)** | `+2.9%` (`+2.6%`*) | **`+48.7%` (`+47.1%`*)** |
| **峰值 5m 窗口 `[1200, 1500)s`（`tok/s`）** | `2,705.1` (`2,579.5`*) | — | `3,802.0` (`3,690.5`*) | **`3,827.8` (`3,711.2`*)** | 在波动内持平 | **`+41.5%` (`+43.9%`*)** |
| **客户端 TTFT p50（`s`）** | `59.50` | `44.33` | `23.40` | **`18.68`** | **`-20.2%` (`-4.72 s`)** | **`-68.6%` (`-40.8 s`!)** |
| **客户端 TTFT 均值 / p90（`s`）** | `64.50 / —` | `58.67 / 111.84` | `41.27 / 87.95` | **`34.20 / 73.23`** | **`-17.1% / -16.7%`** | **`-47.0%`** |
| **导入轨 vs 直连轨 TTFT p50（`s`）** | — | — | `15.32` vs `44.68` | **`15.44` vs `26.97`** | **直连轨快 `-39.6%`!** | 双轨鸿沟弥合 |
| **客户端 TTFOT 均值 / p50 / p90（`s`）** | `126.19 / — / 231.80` | `84.58 / — / 150.61` | `69.24 / 52.97 / 128.04` | **`62.65 / 46.21 / 123.30`** | **`-9.5% / -12.8% / -3.7%`** | **`-50.4% / — / -46.8%`** |
| **客户端 ITL 均值 / p50（`ms`）** | `84.25 / 82.71` | `55.38 / 55.69` | `57.87 / 58.30` | **`62.09 / 63.47`** | `+7.3%` (随 `D_run +11%`) | **`-26.3% / -23.3%`** |
| **客户端总时延均值 / p50（`s`）** | `— / 97.60` | `104.20 / 81.30` | `88.17 / 57.93` | **`83.88 / 50.78`** | **`-4.9% / -12.3%`** | **`— / -48.0%`** |
| **`g4` (`P3 / P4`) GPU 利用率** | — | `43.6% / 55.8%` | `73.3% / 75.3%` | **`84.6% / 85.3%`** | **`+11.3 / +10.0 pp`** | — |
| **`g4` (`P3 / P4`) 本地 HBM APC 命中率** | — | — | `1.4% / 1.4%` | **`21.1% / 19.4%`** | **`+19.7 / +18.0 pp`** | — |
| **`P0..P2` 门口排队总条数 (`[900,1800)s`)** | — | `117.8` | `86.9` | **`53.2`** | **`-38.8%`** | — |
| **活跃解码并发 `D_run` (`[900,1800)s`)** | `69.7/D` (`209.1`) | `62.2/D` (`186.7`) | `72.8/D` (`218.3`) | **`80.8/D` (`242.3`)** | **`+11.0%`** | **`+15.9%`（零 `D_wait` 拥塞）** |

> *注：带 `*` 号数值为 vLLM 服务端日志直接统计的 `Avg generation throughput` 引擎实测值；不带 `*` 号的固定窗口吞吐为按 AIPerf 请求级 `[t_ttft, t_end]` 均匀展开口径（与历史全景表口径严格一致）。

### 4.2 64 卡跨拓扑四组终极横向对比（`4P4D` vs `5P3D`：Baseline vs UKV）

| 指标维度（64 卡 `P320`，`util=0.90`） | **`4P4D Baseline`**<br>`E8m_u90_4p4d_p320` | **`4P4D UKV (hg11)`**<br>`ukvhg11_fs_4p4d_p320` | **`5P3D Baseline`**<br>`H8m_u90_5p3d_p320` | **`5P3D UKV (hg15)`**<br>`ukvhg15_swap_p2imp_v3_r5` | **拓扑选型与核心优势解读** |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **全窗口完成请求数（`0–2400s`）** | `7,262` | `7,500` | `5,438` | **`7,755`** | **`5P3D UKV` 全场第一（超 4D UKV `+3.4%`，超 4D Base `+6.8%`）** |
| **全窗口输出吞吐（`tok/s`）** | `2,510.51` | **`2,795.53`** | `1,932.51` | **`2,764.40`** | **`5P3D UKV` 以 3D 追平 4D UKV（差 `-1.1%` 在波动内），超 4D Base `+10.1%`！** |
| **后半稳态 `[900, 1800)s`（`tok/s`）** | `3,544.0` | **`4,041.7`** | `2,547.8` | **`3,789.3`** | `4P4D UKV` 极值吞吐最高（多 1 台 D）；`5P3D UKV` 超 4D Base **`+6.9%`** |
| **客户端 TTFT p50 / 均值（`s`）** | `19.74 / 29.81` | `41.40 / 52.68` | `59.50 / 64.50` | **`18.68 / 34.20`** | **`5P3D UKV` TTFT p50 全场第一（比 `4P4D UKV` 快 `-54.9%`，比 `4P4D Base` 快 `-5.4%`）** |
| **客户端 TTFOT 均值 / p50 / p90（`s`）** | `91.23 / — / 201.73` | `72.79 / — / 117.23` | `126.19 / — / 231.80` | **`62.65 / 46.21 / 123.30`** | **`5P3D UKV` 首输出 Token 均值全场第一（比 `4P4D UKV` 快 `-13.9%`，比 `4P4D Base` 快 `-31.3%`）** |
| **客户端 ITL 均值 / p50（`ms`）** | `79.04 / 78.36` | **`42.39 / 43.58`** | `84.25 / 82.71` | `62.09 / 63.47` | `4P4D UKV` 单流 `39/D` 最轻；`5P3D UKV` 承载 `80.8/D` 仍比 4D Base 快 **`-21.4%`** |
| **客户端总时延 p50 / p99（`s`）** | `54.97 / 524.51` | `— / 359.60` | `97.60 / 567.77` | **`50.78 / 453.02`** | **`5P3D UKV` 请求总时延 p50 全场最快（`50.78 s`）** |
| **Decode 破坏性抢占 / 杀流次数** | `632` | **`0`** | `545` | **`0`（`216` 次无感原位 Swap）** | **两套 UKV 架构均实现 100% 零重算、零流中断** |

> **工程选型指南**：
> - 若业务追求 **极致单流解码速度（ITL `< 45 ms`）与最高稳态峰值生成率（`4,042 tok/s`）**，选 **`4P4D UKV`**；
> - 若业务追求 **最快的首字响应（TTFT p50 `18.68 s`）、最快的思考后首输出响应（TTFOT 均值 `62.65 s`）与最高的单位时间任务完结数（`7,755` 条）**，**`5P3D UKV (hg15)`** 是全面占优的最佳拓扑！

### 4.3 D 侧 `50 GiB/机` Host Swap 运行态账本与 KV 时间线图

| 解码节点 | 原位换出 (`out`) | 原位换入 (`in`) | 累计搬运块数 (`blocks`) | 单流块数均值 / 极值 | 挂起驻留 `held` (`p50 / p90 / max`) | `50 GiB/机` Slab 峰值占用 | `ukv_preempted` 重提 | 排水后 `D_KV / P_KV` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`g1` (`D0`)** | **`56`** | **`56`** | `57,329` | `1,024 / 2,650` | **`0.53 s`** / `1.24 s` / `3.24 s` | `7,024` 块 (**`8.2%`**, `~4.1 GiB`) | **`0`** | `0.00% / 0.29%` |
| **`g2` (`D1`)** | **`65`** | **`65`** | `51,918` | `799 / 2,640` | **`0.44 s`** / `1.42 s` / `3.21 s` | `5,172` 块 (**`6.0%`**, `~3.0 GiB`) | **`0`** | `0.00% / 1.04%` |
| **`g3` (`D2`)** | **`95`** | **`95`** | `88,364` | `930 / 2,711` | **`0.61 s`** / `1.50 s` / `1.79 s` | `9,436` 块 (**`11.0%`**, `~5.5 GiB`) | **`0`** | `0.00% / 0.25%` |
| **合计 / 极值** | **`216`** | **`216`** | **`197,611`** (`~248 GiB` 双工) | `915 / 2,711` (`~220K` tok) | **`~0.53 s`** | 剩余锁页余量 **`> 88.9%`** | **`0`** | **100% 零泄漏** |

![P 池时间线](/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/figs_ukv_p_kv_timeline/out_ukvhg15_swap_p2imp_v3_r5_5p3d_p320/ukvhg15_swap_p2imp_v3_r5_5p3d_p320_p_pool_split_timeline.png)

![D 池时间线](/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/figs_ukv_p_kv_timeline/out_ukvhg15_swap_p2imp_v3_r5_5p3d_p320/ukvhg15_swap_p2imp_v3_r5_5p3d_p320_d_pool_split_timeline.png)

![pair_g1 P+D 三联时间线](/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/figs_ukv_p_kv_timeline/out_ukvhg15_swap_p2imp_v3_r5_5p3d_p320/ukvhg15_swap_p2imp_v3_r5_5p3d_p320_pair_g1_pd_both_timeline.png)

---

## 5. 高并发联调捕获并根治的 9 项深水区缺陷清单（`hg14` – `hg15`）

以下缺陷仅在 `32–64 卡 PP2×TP4 + AsyncScheduler + MTP(k=2) + C++ Native Writeback + 100% D_KV 满池冲顶` 真实生产工况下暴露，现已全部修复并固化回归单测：

1. **空步 `poll_late_recv` 误吞 `done_sending` 释放通知（`hg14` 修复）**：`NixlPullConnectorWorker.poll_late_recv` 空步轮询改为仅弹 `_recving_transfers`，避免丢弃下游终止通知导致 P 池冷页泄漏。
2. **等待态停滞驱逐误标 `PREEMPTED` 引发 `KeyError`（`hg14` 修复）**：`_maybe_evict_stalled_loaded_request` 对从未进入 `running`（`num_preemptions == 0`）的请求保持 `RequestStatus.WAITING`。
3. **Consumer HBM 预留未扣减 `256 MiB` Swap Staging 导致 Producer MPS Row-Engine 对等映射 OOM（`hg15 M2` 修复）**：在 `gpu_worker.py` `determine_available_memory` 中新增 `estimate_d_host_swap_reserved_bytes`（预留 `320 MiB` 对齐余量并在预热后清空缓存分配器）。
4. **挂起请求在途异步微批恰巧命中 EOS 停止条件引发 `KeyError`（`hg15 M2` 修复）**：在 `scheduler.py` `update_from_output` 停止路径同步清理 `ukv_swapped_waiting` 与延迟槽位释放表，并在换入前强制 `num_output_placeholders == 0` 栅栏。
5. **`PP=2` Token Ring 在挂起窗口后残留旧步采样槽位（`hg15 M2` 修复）**：在 `_live_pp_ring_rows` 中排除刚换出/换入请求，强制走 `all_token_ids` 精确恢复 `output_token_ids`。
6. **独立源端 `P3/P4` `collective_rpc` 受阻于 `SCHEDULE_AHEAD` 头阻塞（`hg15 r2` 修复）**：改为 OOB ZMQ `CMD_HANDOFF_AND_C4A_SWAPS` + `C4A_SWAP_DONE` 切穿，并在 `base_worker.py` 增加等待异步 `step_report` 登记 `_pending_c4a_swaps` 的微秒级同步门。
7. **超长序列（`>105K` tokens）多 chunk 异步换出时单槽 `_idx_pinned` 主机覆写竞态（`hg15 r3` 修复）**：将 `ConsumerHostSwapPool._idx_pinned` 升级为 16 槽 CUDA Event 栅栏环形缓冲区。
8. **`PP=2` 双相位批（`_pp_phase_batches`）跨批摘除换出请求未执行 `condense()` 导致广播越界（`hg15 r4` 修复）**：在 `_select_pp_phase_batch` 与 `_update_states` 中对非当值批立即补齐 `condense() + refresh_metadata()`。
9. **`AsyncScheduler` 共享 `_spec_token_placeholders` 原地 `.clear()` 污染同拍兄弟请求 + `parked_block_rows` 写回块表漏同步（`hg15 r5` 修复）**：每请求独立拷贝草稿占位列表，且换出/换入前无条件先调用 `sync_parked_block_ids` 再做双射块号替换，彻底消除 `ScatterGatherKernel` 越界与 `UKV_FAULT_WRITEBACK_VALIDATION (15)`。

---

## 6. 核心修改文件、关键配置与原始产物全路径索引

### 6.1 代码修改清单（源树 `/dockerdata/wt-ukv-hg`，集群同步树 `/dockerdata/ukv3m/agentx_repro/trees/hg15`）

| 模块层级 | 文件路径 | 核心实现内容 |
| :--- | :--- | :--- |
| **UKV 配置与交换池** | `vllm/v1/unified_kv/config.py`<br>`vllm/v1/unified_kv/d_host_swap.py` *(新增)*<br>`vllm/v1/unified_kv/import_handoff.py` *(新增)* | • `d_host_swap_*` 配置（默认 `85,504` 块/卡 $\approx 50\text{ GiB/机}$）与 `defer_c4a_swap_until_handoff`<br>• `HostSwapExtentAllocator` + `ConsumerHostSwapPool`（预缺页锁页 Slab、`256 MiB` HBM Staging、16 槽索引环、C 级 `remap_block_id_rows`）<br>• `0-token` 导入校验与 `c4a_bundle_frames` 传递 |
| **Worker 运行器** | `vllm/v1/worker/gpu_worker.py`<br>`vllm/v1/worker/gpu_model_runner.py` | • HBM 容量探针扣减 `320 MiB` Swap 预留；多次 `/start_profile` 重建 `TorchProfilerWrapper`<br>• `ukv_swap_out_cmds` / `ukv_swap_in_cmds` 生命周期、`sync_parked_block_ids` 同步、`_pp_phase_batches` 跨批 `condense()` 与 `_pp_token_ring` 过滤 |
| **KV 协调器与调度器** | `vllm/v1/core/kv_cache_coordinator.py`<br>`vllm/v1/core/kv_cache_manager.py`<br>`vllm/v1/unified_kv/{bundle_allocator.py,residency.py,c4a_permutation.py}`<br>`vllm/v1/core/sched/{output.py,scheduler.py,async_scheduler.py}` | • Consumer：`detach_blocks_for_ukv_swap` / `reattach_blocks_for_ukv_swap` 双射换块、`ukv_swapped_waiting` 滞回恢复与逃生阀、`AsyncScheduler` 草稿占位隔离<br>• Producer：`privatize_c4a_bundle_if_shared` 按需 CoW 克隆、`move_packed_slots` 零临时分配拷贝、`0-token` OOB 导入完结 |
| **引擎与传输连接器** | `vllm/v1/engine/core.py`<br>`vllm/v1/unified_kv/ctrl_channel.py`<br>`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py`<br>`vllm/distributed/kv_transfer/kv_connector/v1/nixl/{base_scheduler.py,base_worker.py,pull_scheduler.py,pull_worker.py}`<br>`vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py` | • OOB `CMD_NIXL_IMPORT_READS`、`CMD_PEER_FETCH_INSTALLS` 与 `CMD_HANDOFF_AND_C4A_SWAPS` $\rightarrow$ `C4A_SWAP_DONE` 跨步切穿闭环<br>• 去重整帧 RDMA READ、MTP lookahead 裁剪与 `_c4a_swap_shm` 屏障 |
| **代理与压测编排** | `pd_dsv4_run/scripts3m_p2imp/{ukv_pair_proxy_rs.py,start_3m.sh,run_pairs.py}`<br>`pd_dsv4_run/scripts3m_p2imp/common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3.env` | • `helper_compute_inflight (10)` 与 `helper_lease_inflight (36)` 解耦、`decode_token_soft_cap=5M`、跨对高优逃生重提<br>• `P3/P4` 开启 `UNIFIED_KV_PRODUCER_C4A_APC=1` + `EXPORT_BEFORE_SWAP=1`；`D0..D2` 开启 `50 GiB/机` Host Swap |

### 6.2 原始数据、剖析 Trace 与关联专题文档索引

1. **集群实验原始归档目录**（头节点 `28.12.27.89` / M2 节点 `28.12.128.166`，SSH 端口 `36022`）：
   - **`5P3D Swap + P2-Imp v3 (hg15)` 正式压测**：`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs4p4d/ukvhg15_swap_p2imp_v3_r5_5p3d_p320/`（启动脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m/launch_5p3d_p320_p2imp_v3_r5.sh`）
   - **M2 32 卡门禁与 `torch.profiler` Trace**：`28.12.128.166:/dockerdata/ukv3m/agentx_repro/runs4p4d/m2_gate_hg15_swap_cow_prof/`
   - **`5P3D P2-Imp v2 (hg14)` 对照基线**：`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs4p4d/ukvhg14_p2imp_v2_r3_5p3d_p320/`
   - **`4P4D UKV (hg11)` 全梯度**：`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs4p4d/ukvhg11_fs_4p4d_p{256,320,384}/`
   - **`4P4D` / `5P3D` 原生 Baseline 全梯度**：`28.12.27.89:/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/humtp_u90_{4p4d,5p3d}_Y/`
2. **本地工作区专题文档链**（`/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/`）：
   - 设计方案：[`PLAN_ukv_d_host_swap_and_5p3d_prefill_opt_20261115.md`](PLAN_ukv_d_host_swap_and_5p3d_prefill_opt_20261115.md)
   - M2 门禁与 `torch.profiler` 报告：[`RESULTS_m2_gate_hg15_d_host_swap_cow_prof_20261115.md`](RESULTS_m2_gate_hg15_d_host_swap_cow_prof_20261115.md)
   - M3 `hg15` 实验详报：[`RESULTS_ukv_d_host_swap_and_5p3d_prefill_opt_20261116.md`](RESULTS_ukv_d_host_swap_and_5p3d_prefill_opt_20261116.md)
   - 前序 `hg14` 与四组基线对照：[`RESULTS_ukv_5p3d_zero_token_oob_import_20261115.md`](RESULTS_ukv_5p3d_zero_token_oob_import_20261115.md)、[`SUMMARY_4p4d_baseline_vs_ukv_and_5p3d_20261115.md`](SUMMARY_4p4d_baseline_vs_ukv_and_5p3d_20261115.md)
   - KV 时间线图表与提取脚本：[`figs_ukv_p_kv_timeline/out_ukvhg15_swap_p2imp_v3_r5_5p3d_p320/`](figs_ukv_p_kv_timeline/out_ukvhg15_swap_p2imp_v3_r5_5p3d_p320/)
