# Unified KV for DeepSeek V4(vLLM fork)

**论文实验与分支导航**：见 [UnifiedKV / UnifiedSparse 复现手册](UNIFIED_KV_REPRODUCTION.md)。
手册列出各分支用途、部署源码恢复、AgentX / TraceLab / LEASH 启动方法，以及从原始记录到论文图件的核验步骤。

本仓库是 [vLLM](https://github.com/vllm-project/vllm) 的一个功能分支(基线分支 `lserve`,开发分支 `unified_kv_deepseekV4_flash`),在其上实现了 **Unified KV(统一内存池 / KV 部分驻留)** 系统,目标场景是 **DeepSeek V4 Flash FP8** 在 8×Hopper GPU 上的 **P/D 分离**(Prefill/Decode 解耦)长上下文推理。

核心理念:decode 侧不持有全量 KV cache,而是只驻留一部分"热页"(warm pages);每步 decode 时,稀疏注意力选中但未驻留的页(miss pages)通过 **NVLink peer fetch**(producer 侧常驻拷贝引擎)按需从 prefill 侧拉取,并通过 **split attention**(本地 pass + 远端 pass + LSE 合并)在不阻塞传输的情况下完成注意力计算。

---

## 目录

- [核心功能](#核心功能)
- [系统架构](#系统架构)
- [代码结构](#代码结构)
- [构建与安装](#构建与安装)
- [运行指南](#运行指南)
- [环境变量](#环境变量)
- [测试](#测试)
- [性能优化记录](#性能优化记录)
- [已知问题](#已知问题)
- [设计文档索引](#设计文档索引)

---

## 核心功能

### 1. Unified KV 部分驻留(partial residency)

- 以 **page(16 个压缩 token / 页,`UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16`)** 为粒度管理 KV 驻留;block table 中未驻留页标记为哨兵 `REMOTE_PAGE_BLOCK_ID = -1`。
- warm page 选择策略(`UNIFIED_KV_WARM_POLICY`,如 `score_topk`)决定每个请求保留哪些页;默认按 prompt 页数比例预热(`UNIFIED_KV_RESIDENT_PAGE_RATIO=0.4`),也可用固定预算(`-1` + `UNIFIED_KV_WARM_PAGE_BUDGET`)。
- Worker 侧 LRU(`worker_lru.py` + C++ 扩展)负责页的替换/驱逐;支持 **per-layer paging** 和 **per-layer worker placement**。

### 2. Miss detection(未命中检测)

- 在索引→地址翻译**之前**对稀疏 top-k 选择做页级归约和驻留判定(`miss_detection.py`),把选中页分成 local/remote 两个不相交集合。
- Triton 内核化(`split_triton_kernels.py::_detect_split_kernel`),一次 launch 完成 页归约 + block table gather + local/remote 划分。

### 3. Peer fetch(NVLink 按需拉取)

- **Producer(prefill 侧)常驻拷贝引擎**:4 个持久 CTA 组成的 persistent kernel(CTA 数可配),运行在独立的 **MPS client 进程**中(与 prefill 计算 kernel 真正并发共享 SM)。
- **协议**:consumer 把 compact 的 miss-page 计划(CSR-dense:每请求排序去重后的 miss 页列表)发布到 producer 可见的共享内存;producer 按页拷贝读取→写入 consumer 的 staging arena,通过 release/acquire 标志位同步;consumer 的完成等待是 side stream 上的微小自旋 kernel(`ukv_wait_completion_kernel`),不阻塞主机。
- **拷贝引擎 copy_mode(2026-08-21 起,2026-08-23 默认切 6,2026-10-20 默认切 9)**:`prefill_start_worker` 的 `copy_mode` 参数(生产经 env `UNIFIED_KV_PEER_FETCH_COPY_MODE` 透传,**默认 9**,没有行引擎的页几何自动退回 6;设 `=6` 回到整页拷贝,`=0` 回退 legacy 同步逐页 TMA,非 sm90 自动回退):
    - `mode 9`(默认):**按行掩码拷贝**——请求块为每个缺页带一个行掩码,P 端只拷贝掩码选中的行并紧凑排列,D 端按行在掩码中的秩寻址;每请求被选词元最多的 `UNIFIED_KV_HOT_MAX_SWAPS` 个缺页(hot 策略)扩成整页,只有整页暂存的页参与换入(`lru`/不限换页数,以及 DeepSeek V4 上 conserve 原生规划器以外的准入路径,全部整页)。行引擎按页布局编译,P 端从层的 KV spec 得出布局(`row_layout`,READY 的 `caps` 回报):
        - DeepSeek V3.2 / GLM-5,64 词元 × 656 B 连续行:整页时与 mode 6 持平(每轮 4096 页、P 端 kernel 内计时,mode 9 342 vs mode 6 339 GB/s),32K·bs=128 每步 P 端拉取 52.8 → 7.6 ms(`profile_analysis/dsv32_hybrid_peer_fetch.html`)。
        - DeepSeek V4,16 词元 × (576 B 值 + 8 B scale) 两段式:每行的值段和 scale 段分别写到目的 token 在两段里的位置;每步 8 行、每 4 个 lane 负责一行。按 DSv4 Pro bs=48 实测选择(`pd_dsv4_run/bench_peer_fetch_rows.py`,4 CTA、K=4;`--verify` 对 36,078 个远端选择逐字节核对 staging):搬运字节为 mode 6 的 25.8%,单个层事件(约 550 页)从发布到完成 0.063 vs 0.080 ms,四个事件合并的大轮次(约 2200 页)0.143 vs 0.232 ms;全部整页时 0.077 vs 0.080 ms。小事件受延迟主导:bs=1(每层约 1 个缺页,K=4 全部扩成整页)0.026 vs 0.023 ms。
        - D 端发布(`build_and_publish_plan`)比 mode 6 多带计数的 mark 和行掩码发射:bs=48 每事件 22.8 vs 16.0 µs,bs=1 5.6 vs 3.5 µs(token 编址再加约 2.6 µs 的行前缀和)。K 个整页的选取是一趟遍历内的寄存器 top-K(K ≤ 8,更大时退回逐轮扫描)。
    - **staging 编址**(`UNIFIED_KV_STAGING_ADDRESSING`,默认 `auto`:DeepSeek V4 consumer 在前提满足时解析为 `token`,未设 `UNIFIED_KV_EVICTION_POLICY` 时一并取 `hot`;其他模型或前提不满足时为 `page`,DeepSeek V4 另打一条 warning 说明缺哪一项):`page` 时每个缺页一个整页槽位;`token`(仅 DeepSeek V4 + mode 9)时整页按计划顺序各占一个槽位,其余缺页的选中行紧凑排在其后、可以跨槽位,每页的起始行(`staging_rows`)由 D 端发布内核用前缀和算出并随请求块下发。arena 的确定性上界从每请求 `min(topk, 页数)` 页降为 `min(topk + 15K, 页数 × 16)` 行(Pro 128K、K=4:1024 页 → 1084 行,每分区约 40.5 MiB @ 64 并发);准入按整页序号找槽位(只有 conserve 下的原生规划器支持)。DSv4 Pro(31 层,8 分区,64 并发)实测:arena 4.25 GB → 0.34 GB,D 端 KV 池 12.71 → 16.36 GiB(可容纳 631K → 812K 词元),bs=48 每请求占 KV 池 1.467% → 1.140%;ITL 与按页编址相差 −0.2% ~ +0.4%,mode 9 按页比 mode 6 + hot 高 0.4–0.7%(`profile_analysis/ukv_dsv4_mode9_token_staging_results.md`)。
    - 请求块新增 `staging_rows`(+1 MiB),`UKV_PEER_FETCH_ABI_VERSION`=5(producer APC 环形队列条目改为 `(层 << 26) | 块` 后为 6):P/D 必须加载同一份 `unified_kv_peer_fetch`,并与 `unified_kv_lru` 一起重编、一起重启。
    - **大页**:mode 6 的槽环在启动时按页大小缩到放得下的槽数(上限 24,至少每个消费者 warp 一个),DeepSeek V3.2 41,984 B 页为 5 槽、MiniMax M3 64 KiB 页为 3 槽;mode 1/3/5/7 仍是固定 24 槽,放不下时退 mode 0。
    - `mode 6`(mode 9 之前的默认,非 V3.2 页几何的实际档位):**producer/consumer 分离**——warp 0 全部 32 lane 专职并行 resolve(双缓冲,批 n+1 的元数据与批 n 的拷贝完全重叠),warps 1..N-1 为拷贝消费者(各认领私有槽环,永不停拍);4 CTAs 118/127 GB/s、single fetch 0.035ms。`mode 5`(warp-specialized 对称版)在 ≥16 CTAs 时更优(251 GB/s)。
    - 实测(8×H20,GPU0→GPU4,t5 miss 页集,逐字节校验):4 CTAs 下 13.1 → **127 GB/s(9.7×)**,single fetch 0.101 → 0.035ms;`persistent_ctas=8/16` + mode 5 可达 221/251 GB/s(NV18 单向理论 450,纯写聚合实测上限 373 GB/s@≥16 CTAs)。mode 1-4/7 为实验档位(详见 `pd_dsv4_run/REPORT_peer_fetch_engine_optimization.md` §3 八档详解)。
    - **单 SM 顶棚与剩余空间**(2026-08-26 复测):copy-loop 微基准(load+store 成对,与引擎同形)单 CTA 42 GB/s 且**在途深度 4 之后即饱和**;mode 6 的 32 GB/s/CTA 已达其 76%,剩余 24% 归因于 **round 协议**(leader 11KB 快照、`done_count` 栅栏、`next_page_index` 原子争用)。目的地地址模式(连续分区 vs 共享环交织)同配置 A/B 差异仅 2%,**不是瓶颈**——引擎的 staging 偏移 `(slot_base + page_index) × 9792` 本来就连续,多 CTA 只是把它按 work-stealing 切成交错子序列,9792B 步长远大于缓存行故无伪共享。
    - `mode 7`(split load/store 发射,**已否决**):warp 1 只发 load、warps 2.. 只发 store + 跨 warp credit 握手,实测 4 CTAs 109/116 GB/s < mode 6。原因是深度早已饱和(见上),而该结构把发射簿记从 7 条 warp 流收窄到 1 条——异步代理下稀缺资源是**发射指令吞吐**,分片必须按页而非按 op 类型。
    - 基准脚本:`pd_dsv4_run/bench_peer_fetch_bandwidth.py --copy-mode N --ctas M`;通路隔离微基准 `pd_dsv4_run/bench_bulk_store_microbench.py`。
    - **与 handoff 的链路争用**(2026-08-22,`pd_dsv4_run/REPORT_peer_fetch_link_contention.md`):CE 大块流(真实 handoff 路径)并发时 fetch 单次延迟 5.8×(0.045→0.262ms)、batch 带宽 −47%,handoff 自身仅损 3-8%;SM 并发(双进程挂 MPS)干扰温和(+58%/−15%)。handoff 突发窗口内的 fetch 延迟膨胀是 decode TPOT 的主要风险项。
    - 正确性:bs=1/bs=4 P/D 精确回归通过(mode 0/5/6),bs=16 仅已知 argmax 平局噪声;全部档位基准逐字节校验通过。
- 关键事实:**MPS 是硬需求**。只设 `CUDA_MPS_PIPE_DIRECTORY` 而不启动 daemon 时 CUDA 会**静默回退**为普通 context,persistent kernel 与 prefill kernel 被硬件时间片切分(fetch 延迟从 ~100µs 恶化到 ~2.1ms)。启动脚本会自动拉起 daemon 并硬检查。

### 4. Split attention(分裂注意力)

- 本地页走正常 FlashMLA sparse decode;远端页从 staging arena 读;两个 pass 的结果按 **log-sum-exp 精确合并**(`merge_attn_states` 语义),attention sink 只在合并后应用一次。
- 融合 Triton kernel:`mask_compact_global`(远端掩码+稳定压缩+block table 全局解析)与 `merge_sink`(LSE 合并+sink 缩放,位级对齐 eager 参考实现)。

### 5. Admission(页准入)

- 取回的页要写入持久 KV cache 并更新 block table/LRU。该路径全程 C++ 化:`WorkerLru`(合并哈希表)、`admit_plan`/`commit_batch`(批量规划+提交),并由 **C++ 后台线程 `AdmissionWorker`**(`ukv-admission`)异步执行,主机只在下一层 fetch 前 drain 一次。
- 紧凑布局契约:CSR 第 i 项 == arena 第 i 槽位,准入时无需建哈希表,纯算术解析。

### 6. CUDA Graph 兼容(FULL decode graph)

- `breakable_cudagraph.py`:**可断点的 CUDA graph**——`forward_mqa` 用 `@eager_break_during_capture(always=True)` 标记,在 FULL 模式下也以 eager 段运行,使含动态 fetch 的 decode 路径恢复 FULL graph 捕获。
- `eager_graph.py`(EagerSegmentGraph):对纯 eager 片段(如 compressor、`wq_b_and_q_quant`)按 bucket 惰性录制子图,仅在 startup capture 窗口录制(硬约束:decode forward 中禁止 device-wide sync、live step 禁止新分配)。

### 7. 守恒池与 writeback(`UNIFIED_KV_CONSERVE_POOL`,可选)

- 把 P/D 当作**一个分布式 prompt-KV 池**:每个 prompt 逻辑页恰好有一个属主(`P-owned + D-owned == prompt pages`,逐层成立)。producer 行表三态(`>=0` P 所有 / `-1` 无效 / `-2` D 所有)是所有权的权威令牌。
- **Warm handoff**:D 读完 warm 页后,P 先把行标记为 D 所有、再 scatter-release 物理块——P 侧可准入块数精确增加 warm 数量(约 19%,e2e 长度下 P 侧容量 ~60 → ~75-77 个完整 prompt)。
- **Decode swap / writeback**:D 取 P 页 X、驱逐 D 页 Y 时,P 把 Y 写回 X 的旧块再原子发布行交换(per-request/layer seqlock + 六点校验,fault detail 带校验点标签)。reserve-before-overwrite:无 scratch/描述符容量的 remap 转 transient 回退,绝不产生过期映射。
- 详细设计、协议步骤、故障语义、验证数据与参数见 **[docs/design/unified-kv-conserve-pool-writeback.md](docs/design/unified-kv-conserve-pool-writeback.md)**。
- **P 侧前缀缓存(producer APC)与 restore**:writeback 改写的是单个 `(层, 块)` 槽位,P 只作废该层在该块上的前缀 key(ring 条目带层号)。D 结束时(STOPPED / LENGTH_CAPPED),被挤走的整页 prompt 页搬回各自的 home 块(P 本地的直接拷贝,D 持有的经 NIXL 写回),P 读回引擎行表逐页核对后补登记 key,再释放请求;任何不一致都 fail-closed(不登记 key)。同一 prompt 的第二次请求因此能命中全部整页。P 端用 `UNIFIED_KV_PD_PREFILL_PREFIX_CACHING=1` 打开(启动脚本据此加 `--enable-prefix-caching` 和 `UNIFIED_KV_PRODUCER_APC=1`);restore 在守恒池下默认随 producer APC 开启,D 端只对声明支持的 P 发起。计划与验证数据见 `pd_dsv4_run/PLAN_producer_prefix_cache_fix.md`。

---

## 系统架构

```text
┌──────────────────────────────┐        ┌──────────────────────────────┐
│  Prefill 角色 (GPU 0-3)       │        │  Decode 角色 (GPU 4-7)        │
│  UNIFIED_KV_ROLE=producer    │        │  UNIFIED_KV_ROLE=consumer    │
│                              │        │                              │
│  vLLM serve (TP=4, EP)       │        │  vLLM serve (TP=4, EP)       │
│  ├─ DSV4 prefill 计算         │        │  ├─ FULL CUDA graph decode   │
│  ├─ NIXL (KV handoff)        │───────▶│  │   └─ forward_mqa eager 断点│
│  └─ MPS client:              │ NVLink │  ├─ miss detect (triton)     │
│     persistent copy engine   │◀───────│  ├─ peer fetch 发布/自旋等待  │
│     (4 持久 CTA, TMA)        │  fetch │  ├─ split attention 合并     │
│                              │        │  └─ C++ AdmissionWorker 线程 │
└──────────────────────────────┘        └──────────────────────────────┘
              ▲                                        │
              └──── toy_proxy_server (8192) ───────────┘
              prefill:8100 / decode:8200
```

**每层 decode 的数据流**(eager 断点内):

1. indexer 产生 top-k(token 粒度)→ `detect_remote_pages` 归约到页粒度并划分 local/remote;
2. remote 集合 → `staging_provider.submit` → `peer_fetch.publish` 发布 CSR 计划,producer 引擎开始拷贝;
3. 本地 pass 先行(attention 不等待传输);`ukv_wait_completion` 自旋后跑远端 pass;
4. `fused_merge_and_sink` 合并两路结果并应用 attention sink;
5. `AdmissionWorker` 后台线程把取回的页写入持久 cache 并更新 LRU,下一层 fetch 前 `drain`。

---

## 代码结构

### `vllm/v1/unified_kv/` —— Unified KV 核心

| 模块 | 职责 |
| --- | --- |
| `config.py` | 全局配置(`UnifiedKVConfig`),进程级缓存(`get_unified_kv_config`),全部 `UNIFIED_KV_*` 环境变量解析 |
| `residency.py` | 后端无关的页驻留元数据;`REMOTE_PAGE_BLOCK_ID = -1` 哨兵 |
| `miss_detection.py` | 页级 miss 检测(eager 参考 + triton 派发),产生不相交的 local/remote 集合 |
| `split_attention.py` | split attention 的控制路径:掩码/压缩、 disjoint-cover 断言、`fused_merge_and_sink` |
| `split_triton_kernels.py` | 全部融合 triton kernel:`detect_split`、`mask_compact`、`mask_compact_global`、`merge_sink`(均带 eager 永久回退) |
| `staging.py` / `staging_provider.py` / `staging_registry.py` / `staging_fetch.py` | staging arena 的所有权、分配、fetch 提交/等待/释放;per-layer provider 注册表 |
| `peer_fetch.py` | peer fetch 协议的 consumer/producer 双侧驱动(`check_eligible`、`publish`、`enqueue_completion_wait`;slot 等待由 publish kernel 内部 spin 承载) |
| `worker_placement.py` | 准入控制面:`admit_worker_pages`、`AdmissionPipeline`(异步提交/drain) |
| `worker_lru.py` | worker 侧 LRU;`make_worker_kv_lru` 工厂,优先加载 C++ 扩展 |
| `warm_pages.py` / `warm_metadata.py` / `warm_pins.py` | warm 页选择策略、prefill 元数据、静态 warm pin 管理 |
| `policy.py` / `pool_accounting.py` / `replacement.py` | per-layer 策略元数据、守恒池记账、victim 替换事务 |
| `admission.py` / `handoff.py` / `decode_cache.py` | 准入元数据、P/D 交接元数据、decode 侧页缓存结构 |
| `overlapped_fetch.py` / `static_transfer.py` | side-stream 重叠 fetch;静态 warm 页传输规划 |

### `vllm/models/deepseek_v4/` —— 模型侧

| 位置 | 职责 |
| --- | --- |
| `nvidia/flashmla.py` | FlashMLA 后端。`forward_mqa`(eager 断点)、`_forward_decode`、`_forward_decode_split`(split 主流程)、`_detect_and_split_remote_pages`、`_admit_worker_pages_fast`、`_pad_request_sequences`(padded replay 一致性) |
| `common/eager_graph.py` | `EagerSegmentGraph`:eager 段按 bucket 惰性子图捕获 |
| `common/ops/cache_utils.py` | `compute_global_topk_indices_and_lens` 等索引工具 kernel |
| `compressor.py` / `attention.py` | compressor 与 `wq_b_and_q_quant` 的 eager graph 包装 |

### C++ 扩展(`csrc/`)

| 扩展 | 构建 | 内容 |
| --- | --- | --- |
| `csrc/unified_kv_lru/` | `cd csrc/unified_kv_lru && ../../.vllm/bin/python setup.py install` | `group_pages_by_request`(一次 pinned D2H + host 去重排序)、`WorkerLru`、`admit_plan`/`commit_batch`、`AdmissionWorker` 后台线程(event 排序: `inputs_ready`/`consumed`) |
| `csrc/unified_kv_peer_fetch/` | 同上目录替换 | persistent producer 引擎(`persistent_ctas` CTA、`persistent_threads` 线程、`copy_mode` 0-7 拷贝路径:legacy TMA / warp-specialized / producer-consumer 1D bulk 流水等)、`build_and_publish_plan`、`wait_request_slot(_ordered)`、`wait_completion`、debug 计时 buffer |

### 编译系统

| 文件 | 职责 |
| --- | --- |
| `vllm/compilation/breakable_cudagraph.py` | 可断点 CUDA graph;`eager_break_during_capture(always=...)` 装饰器;capture/replay 驱动 |
| `vllm/config/vllm.py` | `_maybe_override_unified_kv_cudagraph_mode`(unified KV 开启时 FULL_AND_PIECEWISE→PIECEWISE 的降级逻辑,受 `UNIFIED_KV_FULL_CUDAGRAPH_DECODE` 控制) |

### NIXL connector 侧(`vllm/distributed/kv_transfer/kv_connector/v1/nixl/`)

| 文件 | 职责 |
| --- | --- |
| `unified_kv_mps_worker.py` | MPS client 子进程程序;`require_mps_environment()`(硬检查 control socket) |
| `peer_fetch_negotiation.py` | §9 协商:能力交换、句柄注册、READY 状态机;`resolve_request_ids`(pinned ring buffer + 缓存) |

---

## 构建与安装

> 完整指引见 `docs/getting_started/lserve_unified_kv_build.md`。以下是最小路径。
>
> DeepSeek-V4-Flash(CUDA 13 / H20-3e)的从零环境配置见 `docs/getting_started/unified_kv_dsv4_env_setup.md`,依赖锁定清单为 `requirements/unified_kv_dsv4_cu130.lock.txt`。

```bash
# 1. Python 环境(不要用系统 python3/pip)
uv venv --python 3.12 && source .venv/bin/activate

# 2. 安装 vLLM(仅 Python 改动可用预编译)
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto

# 3. 构建两个 Unified KV C++ 扩展(改了 csrc 必须重装)
cd csrc/unified_kv_lru && ../../.vllm/bin/python setup.py install && cd -
cd csrc/unified_kv_peer_fetch && ../../.vllm/bin/python setup.py install && cd -
```

**MPS 设置**(peer fetch 必需;启动脚本已自动化,手工运行时参考):

```bash
export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe
export CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps/log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d          # 启动 daemon
echo get_server_list | nvidia-cuda-mps-control   # 验证
```

> 注意:只看 `nvidia-smi`/`nvitop` 里进程是否标 "C" **不能**判断 MPS 是否生效(client 进程在 MPS 下也显示 C);判据是存在 `nvidia-cuda-mps-server` 进程与 `get_server_list` 有输出。

---

## 运行指南

### P/D 分离 e2e 回归(带 decode torch profiler)

```bash
cd /dockerdata/vllm-unified-memory-pool
TS=$(date +%Y%m%d_%H%M%S)
PROFILE_DIR=$PWD/pd_dsv4_run/torchprof_decode_$TS && mkdir -p "$PROFILE_DIR"

UNIFIED_KV_PD_DECODE_PROFILE_DIR="$PROFILE_DIR" \
UNIFIED_KV_PD_BATCH_SIZES="4" \
UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_PEER_FETCH_USE_TMA=1 \
UNIFIED_KV_PD_DECODE_COMPILATION_CONFIG='{"cudagraph_capture_sizes":[1,2,4,8]}' \
bash pd_dsv4_run/run_unified_kv_pd_profile_decode.sh --mode pd
```

结果判定:`grep -m1 "matched exactly\|Mismatch" /tmp/ukv_torchprof_run_<TS>.log`。
**若 mismatch 样本是 `66f41348` 且分歧在 position 5-7,属已知 flake(见[已知问题](#已知问题)),不算回归。**

### 脚本清单(`pd_dsv4_run/`)

| 脚本 | 用途 |
| --- | --- |
| `run_unified_kv_pd_longbench.sh` | P/D LongBench v2 精确回归(不带 profiler) |
| `run_unified_kv_pd_profile_decode.sh` | 同上,但 decode 侧开 torch profiler(`with_stack=true`) |
| `run_unified_kv_nsys_prefill.sh` | prefill 侧包 nsys(含 `--gpu-metrics-devices=cuda-visible`;自带 cudart LD_PRELOAD 与引擎超时放大) |
| `run_unified_kv_nsys_profile.sh` / `run_unified_kv_torch_profile.sh` | 单机/nsys 变体 |
| `run_nixl_pd.sh` / `run_nixl_pd_cudagraph.sh` / `run_pd_dsv4.sh` | 纯 NIXL 对照组与单机 DSV4 |

脚本骨架:prefill(GPU0-3,`kv_producer`)+ decode(GPU4-7,`kv_consumer`)+ `toy_proxy_server`(8192)→ `tests/models/deepseek_v4/run_unified_kv_longbench_v2_regression.py` 驱动回归。peer fetch warmup 阶段会持续发请求直到 4 个 rank READY。

### 异常退出后的清理

```bash
ps aux | grep -E "toy_proxy|vllm serve|EngineCore|VllmWorker" | grep -v grep \
  | awk '{print $2}' | xargs -r kill -9
```

---

## 环境变量

### 核心功能开关

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `UNIFIED_KV` | — | 总开关(脚本内置为 1) |
| `UNIFIED_KV_ROLE` | — | `producer`(prefill)/ `consumer`(decode) |
| `UNIFIED_KV_CSA_STORAGE_PAGE_SIZE` | 16(脚本) | CSA 存储页大小(压缩 token/页) |
| `UNIFIED_KV_WARM_POLICY` | `score_topk`(脚本) | warm 页选择策略 |
| `UNIFIED_KV_RESIDENT_PAGE_RATIO` | 0.4(脚本同) | warm 页按 prompt 页数比例:`ceil(页数×比例)`;设置后忽略固定预算。`-1` 回退到固定预算模式 |
| `UNIFIED_KV_WARM_PAGE_BUDGET` | 0(脚本) | 每请求固定 warm 页预算,仅在 `UNIFIED_KV_RESIDENT_PAGE_RATIO=-1` 时生效(0=全选) |
| `UNIFIED_KV_REQUIRE_HANDOFF` | 1(脚本) | 要求显式 P/D handoff |
| `UNIFIED_KV_PAGE_PLACEMENT` | — | `worker` 启用 worker 侧页放置 |
| `UNIFIED_KV_RETAINED_PAGE_BUDGET` / `UNIFIED_KV_RETAINED_TTL_EVENTS` | — | 跨请求保留页的预算/TTL |
| `UNIFIED_KV_REPLACEMENT_ENABLED` / `UNIFIED_KV_REPLACEMENT_SCRATCH_PAGES` | — | victim 替换与 scratch 页数 |
| `UNIFIED_KV_CONSERVE_POOL` | — | 守恒池模式(P/D 单一 prompt-KV 池 + writeback;详见[守恒池文档](docs/design/unified-kv-conserve-pool-writeback.md)) |
| `UNIFIED_KV_PRODUCER_APC` | 0 | P 侧前缀缓存(还需 `--enable-prefix-caching`;启动脚本的 `UNIFIED_KV_PD_PREFILL_PREFIX_CACHING=1` 两者都设) |
| `UNIFIED_KV_PRODUCER_C4A_PERMUTE` | 0 | P 在发布块号前按层重排 C4A 页,使 warm release 释放整块 |
| `UNIFIED_KV_APC_RESTORE` | 见说明 | D 结束时把被挤走的 prompt 页搬回 P 的 home 并补登记 key。未设置时:守恒池 consumer 开启,守恒池 producer 在 producer APC 开启时开启;显式设 1 要求守恒池 |
| `UNIFIED_KV_APC_RESTORE_MAX_INFLIGHT` / `UNIFIED_KV_APC_RESTORE_TIMEOUT_S` | 64 / 10 | 同时进行的 restore 上限;单个 restore 的超时(秒,超时只丢 key,不影响结果) |
| `UNIFIED_KV_DRY_RUN` | — | 干跑(不真正迁移页,用于验证控制面) |
| `UNIFIED_KV_ALLOW_REMOTE_BLOCKS` | — | 允许 block table 出现远端哨兵 |
| `UNIFIED_KV_PEER_FETCH` / `UNIFIED_KV_PEER_FETCH_USE_TMA` | — | peer fetch 快路径 / TMA 拷贝 |
| `UNIFIED_KV_PEER_FETCH_COPY_MODE` | 9 | persistent 引擎拷贝路径(在 P 端选择,D 端按 READY 的 `caps` 适配):9=按行掩码拷贝(DeepSeek V3.2/GLM-5 的 64×656 B 页与 DeepSeek V4 的 16×(576+8) B 页,其他页几何自动退回 6;与 `unified_kv_peer_fetch` ABI 6 绑定,P/D 须同一份扩展),6=producer/consumer 分离(127 GB/s@4CTAs,legacy 的 9.7×;≥16 CTAs 极限场景可设 5),0=legacy 同步逐页(回退开关);1-4/7 为实验档;非 sm90 无 TMA 时自动回退 0 |
| `UNIFIED_KV_STAGING_ADDRESSING` | `auto` | `token`:mode 9 的 staging 按 token 行编址(见上文"staging 编址"),仅 DeepSeek V4;`page`:每个缺页一个整页槽位;`auto`:每个 D worker 启动时按 KV cache spec 解析一次,DeepSeek V4 且前提满足时取 `token`(`UNIFIED_KV_EVICTION_POLICY` 未设时取 `hot`),否则取 `page` 并对 DeepSeek V4 打 warning。`token` 的前提:`UNIFIED_KV_PEER_FETCH=1`、copy mode 9、`UNIFIED_KV_EVICTION_POLICY=hot` 且 `UNIFIED_KV_HOT_MAX_SWAPS>0`、`UNIFIED_KV_CONSERVE_POOL=1` + worker 页放置(`auto` 另要求 16 行存储页和 TMA);显式 `token` 而前提不满足时启动即报错。fail closed:P 端引擎不是 DeepSeek V4 的 mode 9 token 编址时 D 端拒绝配对并报错,也不走主机中转回退;fused publish 不可用 |
| `UNIFIED_KV_FULL_CUDAGRAPH_DECODE` | 1 | 0 则退回 PIECEWISE 降级 |
| `UNIFIED_KV_STAGING_MAX_BYTES` | 未设 | 每份 staging 分区的字节上限,只作上限检查:未设时按 decode 行数精确定容,设了但不够则启动即报错(两种编址相同) |
| `UNIFIED_KV_ROW_METADATA_MAX_BYTES` | 按请求表 | 行元数据容量 |
| `UNIFIED_KV_STAGING_PARTITIONS` | 8 | worker staging 能容纳的最坏情况事件数;显存按它线性增长 |
| `UNIFIED_KV_STAGING_UNITS` | 0(自动) | 把 worker staging 均分成的份数,显存不变。DeepSeek V3.2 稀疏 MLA decode 按本步缺页上界(各请求 `min(行数×top-k, 页数)` 之和)只占用所需的份数,所以小步能有更多层同时在途;自动档对 V3.2 取分区数的 2 倍,其他模型取分区数;V3.2 以外的模型设得比分区数大会在启动时报错 |
| `VLLM_GC_DISABLE_FULL_COLLECTIONS` | 0 | 冻结启动堆后不再自动做最老一代(全量)回收。全量回收一次会让该进程停几十到几百毫秒,TP decode 的其他卡在下一次 all-reduce 上空等;代价是进入最老一代的循环垃圾不再回收,长时间运行需观察内存 |
| `UNIFIED_KV_STRIDE` | — | 布局 stride |
| `UNIFIED_KV_WARM_RELEASE_TIMEOUT_MS` | — | warm pin 释放超时 |
| `UNIFIED_KV_WRITEBACK_*`(4 个) | 24/7200/300/2000ms | 守恒 writeback:descriptor 槽数、scratch 页、每描述符条目、drain 超时;每描述符条目上限为编译期 `UKV_WRITEBACK_MAX_ENTRIES`=512(`csrc/unified_kv_writeback.cuh`,改动后两个扩展须一起重编;未显式设置时,旧的 32 上限构建自动回落到 32/768,显式设置超过构建上限则报错);复现旧 32 档用 `UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=32 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=768` |
| `UNIFIED_KV_STAGING_MAX_DECODE_ROWS` | 0 | staging arena 单层事件覆盖的 decode 请求数;0 = `min(--max-num-seqs, --max-num-batched-tokens // (1 + 投机 token 数))`,两种编址相同。不按 CUDA graph 档位补齐:每步的资格检查按真实请求各自的页数(或行数)求和,补齐出来的空请求贡献 0;投机 token 在每请求的 top-k 上计一次 |
| `UNIFIED_KV_EVICTION_POLICY` | `lru`(见说明) | 未设时 DeepSeek V4 consumer 的 `STAGING_ADDRESSING=auto` 解析为 `token` 会同时取 `hot`。worker 侧换页策略:`lru`;`hot`=热度分换页(每页分数 = 衰减 × 旧分数 + 本步落在该页的 top-k token 数,把最热的本步 miss 页与最冷的驻留页配对交换) |
| `UNIFIED_KV_HOT_DECAY` | 0.7 | `hot` 的衰减系数,(0, 1),按每步(每个新 access step)衰减一次 |
| `UNIFIED_KV_HOT_MAX_SWAPS` | 4 | `hot` 每请求每层每步最多换页数,0=不限;全局仍受每层每步 `UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC` 限制 |
| `UNIFIED_KV_HOT_THRESHOLD_MODE` / `UNIFIED_KV_HOT_THRESHOLD` | `relative` / 1.5 | 换入条件(总要求换入分数 > 换出分数):`none` 无额外条件;`relative` 换入 ≥ 阈值 × 换出(阈值 ≥ 1);`absolute` 换入 ≥ 阈值 |
| `UNIFIED_KV_HOT_EVICT_SELECTED` | 1 | `hot` 是否允许换出本步被读的页;开启时这类换页的覆写会等待本层 attention 完成后才执行 |
| `UNIFIED_KV_HANDOFF_PARAM` | — | handoff 参数覆盖 |
| `VLLM_DSV4_USE_DEEP_GEMM_O_PROJ` | 1 | DeepSeek V4 的 `wo_a` 分组矩阵乘走 DeepGEMM `fp8_einsum`(1)还是 bf16 einsum(0)。1 只适用于 `wo_a` 为 FP8 的 checkpoint(Pro),且要配合 `VLLM_USE_DEEP_GEMM=1` 与 `--linear-backend deep_gemm`(`wo_a` 由它整理成三维 DeepGEMM 布局);不满足时第一次调用就报错。Flash 的 `wo_a` 是 bf16,必须设 0(仓库脚本均设 0) |

### 性能/调试开关(本 fork 优化历程引入)

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `UNIFIED_KV_PLACEMENT_CPP` | 1 | 0 强制 Python 版 LRU/group(对照用) |
| `UNIFIED_KV_ADMISSION_ASYNC` | 1 | 0 强制同步准入(无 C++ 后台线程) |
| `UNIFIED_KV_WORKER_PLACEMENT_FAST_PATH` | 1 | worker placement 快路径 |
| `UNIFIED_KV_TRITON_DETECT` / `UNIFIED_KV_TRITON_COMPACT` / `UNIFIED_KV_TRITON_MERGE` / `UNIFIED_KV_TRITON_MASK_GLOBAL` / `UNIFIED_KV_TRITON_DETECT_GLOBAL` | 1 | 各 triton kernel 独立开关,0 回退 eager |
| `UNIFIED_KV_ASSERT_DISJOINT_COVER` | 0 | 1 打开 local/remote 不相交覆盖的设备端断言(debug 用;生产关闭省 ~170µs/层) |
| `UNIFIED_KV_ASSERT_PAGE_RANGE` | 0 | 页范围断言 |
| `UNIFIED_KV_REMOTE_TAIL_GRAPH` | — | remote-tail 段的 eager graph 开关 |
| `UNIFIED_KV_FETCH_TRACE` / `UNIFIED_KV_PATCH_TRACE` / `UNIFIED_KV_WB_TRACE` | — | 设为非空路径时,把 fetch/patch/writeback 事件记为 JSONL 供离线分析 |
| `UNIFIED_KV_WB_WATCHDOG` / `UNIFIED_KV_BT_PATCH_TRACE` / `UNIFIED_KV_DETECT_TRACE` | — | writeback 描述符停滞看门狗 / 块表 patch 追踪 / miss detect 追踪(守恒调试,见[守恒池文档](docs/design/unified-kv-conserve-pool-writeback.md) §6.2) |
| `UNIFIED_KV_RECORD_RUNTIME_METRICS` | — | 记录 runtime summary(regression 末尾打印) |

### 脚本变量(`UNIFIED_KV_PD_*`)

| 变量 | 说明 |
| --- | --- |
| `UNIFIED_KV_PD_MODEL` | 模型路径(默认本地 HF 快照) |
| `UNIFIED_KV_PD_PREFILL_GPUS` / `UNIFIED_KV_PD_DECODE_GPUS` | 角色→GPU 映射(默认 0,1,2,3 / 4,5,6,7) |
| `UNIFIED_KV_PD_PREFILL_PORT` / `UNIFIED_KV_PD_DECODE_PORT` / `UNIFIED_KV_PD_PROXY_PORT` | 端口(8100/8200/8192) |
| `UNIFIED_KV_PD_PREFILL_GPU_MEM_UTIL` / `UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL` | 显存利用率(默认 0.9) |
| `UNIFIED_KV_PD_DECODE_COMPILATION_CONFIG` | decode 编译配置 JSON;FULL graph 全 51 档需 16.8GiB 放不下,用 `{"cudagraph_capture_sizes":[1,2,4,8]}` |
| `UNIFIED_KV_PD_BATCH_SIZES` | 回归 batch size 列表(空格分隔) |
| `UNIFIED_KV_PD_DECODE_PROFILE_DIR` | torch profiler 输出目录(profile 脚本必填) |
| `UNIFIED_KV_PD_PEER_FETCH_WARMUP_READY` / `UNIFIED_KV_PD_PEER_FETCH_WARMUP_TIMEOUT` | warmup READY rank 数(4)/ 超时(300s) |
| `UNIFIED_KV_PD_MPS_PIPE_DIRECTORY` / `UNIFIED_KV_PD_MPS_LOG_DIRECTORY` | MPS 目录(默认 /tmp/ukv-mps/{pipe,log}) |
| `UNIFIED_KV_PD_ENGINE_READY_TIMEOUT_S` | 引擎就绪超时(nsys 下需 ~1800) |
| `UNIFIED_KV_PD_PREFILL_NSYS_OUT` | nsys 输出前缀(nsys 脚本必填) |
| `UNIFIED_KV_PD_CUDART` | 真实 libcudart 路径(nsys 下 LD_PRELOAD 修复 tilelang stub) |
| `UNIFIED_KV_PD_{PREFILL,DECODE,PROXY}_LOG` / `UNIFIED_KV_PD_{PREFILL,DECODE}_EXTRA_ARGS` / `UNIFIED_KV_PD_STARTUP_TIMEOUT` / `UNIFIED_KV_PD_PROFILE_EXPORT_TIMEOUT` / `UNIFIED_KV_PD_MAX_MODEL_LEN` / `UNIFIED_KV_PD_*_URL` | 日志路径 / 追加参数 / 各类超时与 URL 覆盖 |

---

## 测试

### 单元测试(`.vllm/bin/python -m pytest tests/v1/unified_kv/ -q`)

| 文件 | 覆盖 |
| --- | --- |
| `test_miss_detection.py` | miss 检测的集合划分、设备端断言 |
| `test_split_attention.py` | split/compact/merge/sink 语义(含 disjoint-cover 断言的负例) |
| `test_split_triton_kernels.py` | 4 个 triton kernel 与 eager 参考的**位级** parity(随机 fuzz + 边界 + 非连续 stride) |
| `test_worker_lru.py` / `test_worker_lru_cpp.py` | Python/C++ LRU 差分 fuzz、`admit_plan`/`commit_batch` 等价性、pipeline drain/discard |
| `test_worker_placement.py` | 准入驱动(含紧凑槽位拷贝路径) |
| `test_peer_fetch_negotiation.py` | §9 协商:能力门、注册/拒绝协议 |
| `test_peer_fetch_install_flush.py` | producer 侧安装/冲刷 |
| `test_staging*.py` / `test_staging_provider.py` | arena 分配/释放、provider 提交/等待契约 |
| `test_residency.py` / `test_policy.py` / `test_pool_accounting.py` / `test_replacement.py` / `test_decode_cache.py` / `test_admission.py` / `test_handoff.py` | 驻留元数据、策略、池记账、替换事务等控制面 |
| `test_warm_*.py` | warm 页选择/pin/释放 |
| `test_static_transfer.py` / `test_overlapped_fetch.py` / `test_shadow_writeback.py` / `test_compact_miss_pages.py` ⚠️ | 静态传输、重叠 fetch、shadow 回写;⚠️ `test_capacity_overflow_faults` 与现行 .cu 语义脱节(既有失败) |
| `test_lserve_tma_fetch_abi.py` / `test_conserved_row_table.py` | ABI/行表契约 |

### Kernel 级(`tests/kernels/test_unified_kv_peer_fetch.py`)

字节级拷贝正确性 + 协议活性(需要 MPS daemon)。

### 模型级回归

- `tests/models/deepseek_v4/run_unified_kv_longbench_v2_regression.py`:录制/校验 LongBench v2 精确输出 fixture;脚本经 `--mode pd` 调用。
- `test_unified_kv_grouping.py` / `test_unified_kv_remote_guard.py` / `test_unified_kv_regression_harness.py`:分组语义、远端哨兵守卫、回归框架单测。

### 诊断/复现脚本(`.sisyphus/test/`)

| 脚本 | 用途 |
| --- | --- |
| `repro_fetch_engine_latency.py` | 单进程驱动 persistent 引擎测拷贝延迟;支持 `--trace` 回放、host poll 分相、producer 分阶段计时 |
| `check_ukv_mps_worker.py` | MPS worker 子进程端到端(init/ready/health/install/shutdown + 字节级校验) |
| `check_ukv_peer_fetch_copy.py` / `check_ukv_peer_fetch_kernels.py` | 拷贝/kernel 级验证 |
| `nccl_smoke_4gpu.py` | 4 卡 NCCL allreduce 冒烟(用于 MPS/LD_PRELOAD 环境隔离实验) |
| `busy_gpu0.py` | GPU0 打满 matmul,模拟 prefill 争用(MPS A/B 实验用) |
| `sample_thread_placement.py` / `sample_admission_placement.py` | 采样进程线程的 CPU 核放置与上下文切换 |
| `diagnose_ukv_restart_hang.py` / `repro_ukv_tail_restart.py` | 重启 hang / 尾部重启复现 |

---

## 性能优化记录

在 bs=4 decode 路径上的主要已落地优化(均有 profile/单测佐证):

| 优化 | 效果 |
| --- | --- |
| MPS daemon 修复(曾静默回退普通 context) | fetch 自旋 p50 2.1ms → ~100µs,生产 max 200µs |
| 准入主机路径:哈希表→紧凑槽位算术→C++ 扩展→C++ 后台线程 | ~2.9ms → ~0.25ms/层 |
| FULL decode graph 恢复(forward_mqa always-break) | 消除全部逐算子 launch 开销帧 |
| `get_unified_kv_config` 进程缓存 | 80µs → 0.1µs/次 |
| triton:detect / mask+compact | 2.7x / 3.5x(微基准) |
| triton:`merge_sink` 融合 | 195µs → ~17µs/层 |
| triton:`mask_compact_global` 融合 | 30.4µs → 17.4µs(两次 launch 合一) |
| `resolve_request_ids` 缓存 + pinned ring | 699µs → 4.7µs/次 |
| `check_eligible` 去掉冗余设备校验(`.item()` 同步) | 首次 fetch 1.34s stall 消除 |
| `wait_request_slot` 编排 C++ 化(单次扩展调用) | 80µs → 22µs/层(生产) |
| `seq_lens` 主机侧透传(免 `.tolist()` D2H) | 消除每层每步的 D2H 同步 |
| `assert_disjoint_cover` 生产关闭 | 省 ~170µs/层 |
| peer fetch 引擎 copy_mode 6(producer/consumer 分离 + 批量并行 resolve + 跨批流水) | 拷贝带宽 13.1 → 127 GB/s@4 CTAs(9.7×);single fetch 0.101 → 0.035ms |

**allreduce 长尾的机制结论**:`cross_device_reduce_1stage` 的时长 = rank 间到达时间差;本系统中它放大的不是算力不均,而是**主机程序顺序差距**(eager 段主机路径长 → host-bound → 集合通信只同步 GPU 流不同步主机 → 差距被逐层保持)。持续压缩 eager 主机路径(回到 GPU-bound)是根治方向。

---

## 已知问题

1. **bs=4 回归 flake**:样本 `66f41348`(11.8k token Legal QA)在 position 5-7 存在近并列 token,run 间非确定翻转(历史发生率 ~50%,与代码版本无关,NIXL 对照组同样出现)。判定规则:分歧位置逐次漂移 → flake;固定在同一位置 → 真回归。根治(固定 warmup 请求数 / 重试门禁)未做。
2. **`test_capacity_overflow_faults` 失败**(既有):测试与现行 .cu 的 trap→skip-wire 语义脱节。
3. **nsys 环境**:① 引擎启动超过默认 600s 超时(脚本已放大到 1800s);② `CudaRTLibrary` 的 maps 扫描会选中 tilelang 的 `libcudart_stub.so`(已用 `VLLM_CUDART_SO_PATH` 优先 + LD_PRELOAD 修复);③ nsys+LD_PRELOAD+MPS 组合下 NCCL `ncclCommInitRank` 失败(未隔离;普通路径 + MPS 正常)。
4. **padded CUDA-graph replay 不变量**:replay 时 `num_actual_tokens`/`num_reqs` 被 pad 到 capture 档,而 `token_to_req_indices` 与 per-request python 元组只有实际条目——任何消费这些元数据的 unified KV 代码必须走 `_pad_request_sequences` / detect 内的补齐逻辑,不能直接用 padded 计数索引。
5. **MPS 运维**:异常 kill 的 run 会在 MPS server 里遗留 client 显存;`/tmp/ukv-mps` 被删后协商会拒绝注册——需重建 pipe/log 目录并重启 `nvidia-cuda-mps-*` 进程。

---

## 设计文档索引

| 文档 | 内容 |
| --- | --- |
| `docs/design/lserve_unified_kv_plan.md` | Unified KV 总体规划(§9 协商、§12-15 fetch 协议编号出处) |
| `docs/design/unified-kv-conserve-pool-writeback.md` | **守恒池 / writeback**:动机、所有权协议、实现细节、故障语义、验证数据与参数 |
| `docs/design/generic-unified-kv.md` | 后端无关化设计 |
| `docs/design/unified-kv-full-cudagraph-decode.md` | FULL decode graph 恢复:动机、测量、4 条 capture 约束、forward_mqa 断点方案 |
| `docs/design/unified-kv-staging-workspace.md` | staging arena 工作区契约 |
| `docs/design/unified-kv-per-layer-block-namespace.md` | per-layer 块命名空间 |
| `docs/design/deepseek-v4-csa-page16-kernel-audit.md` | DSV4 CSA page16 kernel 审计(§9 为 split attention 契约) |
| `docs/design/lserve_unified_kv_accuracy_progress.md` | 精度验证进展 |
| `docs/getting_started/lserve_unified_kv_build.md` | 完整构建指引(含 OmniServe/Duo-Attention 内核) |
| `pd_dsv4_run/REPORT_peer_fetch_engine_optimization.md` | persistent 引擎带宽调优全程(13→119 GB/s,方案对比/误判记录/方法论) |
| `pd_dsv4_run/REPORT_peer_fetch_link_contention.md` | handoff 与 fetch 的 NVLink 争用实验(CE 争用下 fetch 延迟 5.8×) |

---

*本文档随 `unified_kv_deepseekV4_flash` 分支维护;上游 vLLM 通用文档见根目录 `README.md` 与 `docs/`。*
