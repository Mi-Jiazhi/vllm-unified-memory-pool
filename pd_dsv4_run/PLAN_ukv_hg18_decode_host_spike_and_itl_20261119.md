# Plan：UKV `hg18` Decode 侧优化 —— 消除 `96K` 交接期 Host 尖刺（`p90 +26 ms / p99 +62 ms`）与离线快验方案（2026-11-19）

> **目标与定位**：在 `hg17` 已把 `96K` 持续交接（`1.50 req/s`）下的稳态步长惩罚从 `hg16` 的 `+16.1%` 压降至 `+6.86%`（其中 `p50` 仅 `+2.85%`，但 `p90 +26 ms / p99 +62 ms`）的基础上，**通过离线诊断定位并消除这最后的 Host 端长尾尖刺**，将 `conc=56` 满载交接态步长额外开销进一步压至 **`<= 3.5%`**（逼近纯物理底噪），并把单 D 交接态稳态吞吐由 `1,483 tok/s` 推向 **`1,540+ tok/s`**（3 台 D 合计 **`4,600+ tok/s`**，以承接 Prefill 侧释放出的上游供给）。
>
> **姊妹计划（Prefill 侧独立并行轨道）**：[`pd_dsv4_run/PLAN_ukv_hg18_prefill_5p3d_oob_drain_and_routing_20261119.md`](PLAN_ukv_hg18_prefill_5p3d_oob_drain_and_routing_20261119.md)  
> **代码基线**：`/dockerdata/wt-ukv-hg` 分支 `ukv-hg16-decode-opt` commit `e40a524f4a`（`hg17`）

---

## 1. 宏观问题本质与定位思路

### 1.1 通用系统原理
在分离式推理的同步锁步批处理（Lock-step Batching）架构中，当高速互连（NVLink）的传输突发已被后台线程与小分片整形压平后，残余的“低中位数（`p50 +2.8%`）+ 高尾延迟（`p90 +26 ms / p99 +62 ms`）”呈现典型的**非稳态控制面尖刺（Control-Plane Admission/Exit Spike）**特征：
1. **历史词元 \(O(L_{\text{prompt}})\) 重复搬运**：解码端本不需要完整历史词元即可自回归推进，却仍在跨进程序列化、请求入批复制、请求退出后的稠密数组压缩（Compaction）路径上反复搬移数十万长度的提示词数组；
2. **主线程同步元数据构建与突发多请求叠加**：每当多条长上下文请求在同一步完成远程缓存接收，调度器将其一次性塞入同一个解码批，令序列化、描述符组装、分页表脏行重传与新流首步冷启动缺页在单步内线性叠加，直接拉长该步内全部稳态流的响应间隔。

### 1.2 先测账本、再精准开刀（零盲猜）
本仓库已内置两套零侵入微秒级追踪器，无需额外插桩即可在一次 `7` 分钟离线探针内把 `+26 ms / +62 ms` 尖刺拆成精确账本：
- **`VLLM_ENGINE_STEP_TRACE=1`（`VLLM_ENGINE_STEP_TRACE_WINDOW=100`）**：自动统计 `EngineCore` 主循环各段（`input`、`s.pre`、`s.running`、`s.waiting`、`sched`、`disp`、`wait`、`update`、`out`）的均值及**最慢 10% 迭代步的分项均值与计数**；
- **`VLLM_HOST_STEP_TRACE=1`（`VLLM_HOST_STEP_TRACE_FORWARDS=1`，`VLLM_HOST_STEP_TRACE_WINDOW=100`）**：自动统计 Worker 模型线程各段（`r.drain`、`r.update`、`r.prep`、`r.meta`、`r.preproc`、`forward`、`r.post`、`s.sample`、`s.bookkeep`）的耗时，并利用双 CUDA Event 直接区分每个 GPU 空泡是 **`host_gap`（GPU 等 CPU）** 还是 **`dep_gap`（GPU 等通信/依赖）**。

---

## 2. 工程改造工作包（WP）

### Phase 0（必做前置诊断，`~7 min`，1 对 16 卡）：离线尖刺精确归因
- **执行方式**：直接用现有 [`probe_handoff_itl_96k.py`](/dockerdata/ukv3m/agentx_repro/scripts3m/probe_handoff_itl_96k.py) 在 1 对节点（如 `g1` 或 `m3`）上跑 `hg17_bg32`（`conc=32, 56`），仅在 `UKV_D_EXTRA_ENV` 追加：
  `VLLM_ENGINE_STEP_TRACE=1 VLLM_ENGINE_STEP_TRACE_WINDOW=100 VLLM_HOST_STEP_TRACE=1 VLLM_HOST_STEP_TRACE_WINDOW=100 VLLM_HOST_STEP_TRACE_FORWARDS=1`
- **决策依据**：读取 `HANDOFF` 窗口中“最慢 10% 迭代步”与逐 forward `host_gap` 日志，量化下面三个候选工作包各自对应的毫秒份额，按实测占比排优先级并排除伪假设。

### WP-D1（预计最大头）：解码端裁剪 `prompt_token_ids` 的 \(O(L)\) 序列化与 `add_request / condense` 整行拷贝
- **代码落点**：
  1. `vllm/v1/core/sched/output.py`（`NewRequestData.from_request`，第 50–69 行）与 `vllm/v1/core/sched/scheduler.py:2040`：
     - 当前 `NewRequestData` 无条件携带完整 `96,256` 长度的 `prompt_token_ids` 列表，经 ZMQ 广播给 2 机 8 个 Decode Worker（单条 `~3–4 MB` 序列化/反序列化）；
  2. `vllm/v1/worker/gpu_input_batch.py`（`add_request` 第 391–415 行、`condense` 第 903–920 行）：
     - `add_request` 将 96K Python list 转为 `int32` array 并写入 `token_ids_cpu[i, :96256]` 和 `is_token_ids[i, :96256]`；
     - `condense` 每次有短流退出就把批尾的另一条 96K 稳态流整体前移，**再拷一遍 96K `token_ids_cpu` + `96K` `is_token_ids`**，并调用 `block_table.move_row` 标记整行 dirty 重传 GPU 页表。
- **具体改法（带安全开关与严密守卫）**：
  - 新增 `NewRequestData.num_prompt_tokens_override: int | None = None`（受 `UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1` 控制）；
  - 仅在同时满足以下 **全部安全前提** 时触发裁剪：
    1. 本引擎是纯解码消费端（`kv_role == "kv_consumer"`）且该请求已完成远程 KV 加载（`request.num_computed_tokens >= request.num_prompt_tokens - 1`）；
    2. 不使用 `prompt_logprobs`、`repetition_penalty != 1.0`、`frequency_penalty != 0.0`、`presence_penalty != 0.0`、`ngram_gpu`、`M-RoPE / XD-RoPE`、`prompt_embeds`、`pooling_params`；
  - 满足条件时：`NewRequestData` 仅传输 `prompt_token_ids = [last_prompt_token_id]`（仅保留末尾 1 个未计算词元）与 `num_prompt_tokens_override = len(prompt_token_ids)`；
  - Worker 侧在 `CachedRequestState` / `add_request()` 中仅向 `token_ids_cpu[req_index, num_prompt_tokens - 1]` 写入该尾词元并设置 `is_token_ids[req_index, num_prompt_tokens - 1] = True`；
  - 在 `condense()` 中若源行标记为 `trimmed_prompt`，只搬移 `[num_prompt_tokens - 1 : num_tokens]`（几十到几百字节），把 96K 拷贝降为 **`O(1)`**！

### WP-D2：把 `_read_static_warm_blocks` 的描述符构建彻底下沉进 `_NixlWarmPullThread`
- **代码落点**：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`（`_read_static_warm_blocks` 第 1375–1695 行）
- **具体改法**：
  - 目前 `start_load_kv` 在模型主线程上仍同步执行 15 个 C4A 层的边界检查、约 `1.8万–2.5万` 个描述符 ID 的数组计算、`tolist()` 拼接、deque 分片和 `register_warm_pins`；
  - 当 `_NIXL_BG_PULL_THREAD=True` 且非 `_PAGE_HASH`、非 `_oob_import_inflight` 时，将不可变的 `(req_id, meta, engine_id, remote_rank, local_handle, remote_handle, remote_regions, frame_handles)` 打包入队给 `_NixlWarmPullThread`，由后台线程完成描述符向量构建、分片与 `c4a_must_wait` 检查（`register_warm_pins` 在后台线程准备完即刻注册，先于 `self._done.put(req_id)`，严格保证请求入批可被驱逐前引脚已就位）；
  - 模型主线程 `start_load_kv` 退化为纯 **`< 20 µs`** 的入队操作。

### WP-D3：解码端入批平滑节流（`max_new_reqs_per_decode_step = 1`）与 `condense` 页表搬移优化
- **代码落点**：`vllm/v1/core/sched/scheduler.py`（Waiting 循环准入段）与 `vllm/v1/worker/gpu_input_batch.py`
- **具体改法**：
  1. **入批平滑**：在消费端增加可配置上限 `UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP`（离线探针对比 `1` vs `2` vs 无限制）：每步最多将 `1` 条已完成远程 KV 加载的新请求并入 `running` 批（其余留待 `~40 ms` 后的下一微批），避免多条 `96K` 请求同一步集中入批把主线程准备时间与首步冷启动缺页放大 `3–4×`；
  2. **评估 `condense` 页表重传**：根据 Phase 0 的 `r.update` / `r.prep` 实测，如果 `block_table.move_row` 引起的整行 H2D 上传占比显著（`> 2 ms`），优化 `StackedBlockTable` 为按实际 `num_blocks_per_row` 增量上传或延迟整理。

---

## 3. 离线优先快速验证方案（128 卡并行矩阵，`~7 min/轮`）

利用现有 [`probe_handoff_itl_96k.py`](/dockerdata/ukv3m/agentx_repro/scripts3m/probe_handoff_itl_96k.py)（单次跑完 `conc=32, 56` 仅需 **`~7 分钟`**），无需等 40 分钟 64 卡压测即可直接观察所有关键指标：
- `conc=56` 下 `steady_stream_itl_ms` 增量（`QUIET -> HANDOFF`）
- `verify_step_p50 / p90 / p99_ms`（直接检验 `+26 ms / +62 ms` 尖刺是否被砍平）
- `handoff_rate_req_s`（保证维持 `>= 1.45–1.50 req/s` 不掉速）
- `server_gen_tok_s`（目标从 `1,482.6 tok/s` 进一步拉升至 **`>= 1,530–1,550 tok/s`**）

### 128 卡（8 对）并行离线资源排布建议
当前 6 个 Taiji 任务共 16 节点 = **8 个独立 16 卡对**：
- **GROUP_M（4 对）**：`m1 (28.12.128.166+28.12.131.87)`、`m2 (28.12.25.175+28.12.25.81)`、`m3 (28.12.25.88+28.12.130.121)`、`m4 (28.12.129.189+28.12.24.101)`
- **GROUP_S（4 对）**：`g1 (28.12.27.89+28.12.130.156)`、`g2 (28.12.25.24+28.12.131.237)`、`g3 (28.12.131.123+28.12.24.176)`、`g4 (28.12.129.138+28.12.26.16)`

**两条计划可 100% 无冲突并行跑在 128 卡上**：
- **GROUP_M（4 对 = 64 卡）专跑 Prefill 计划的 2 组 `3P1D` 离线探针**（`m1+m4` 基线 vs `m2+m3` WP-P1，一轮仅 `8 min`）；
- **GROUP_S（4 对 = 64 卡）同时专跑 Decode 计划的 4 路 `1P1D` 离线探针**：
  - **Round 1（`~7 min`）**：`g1` 跑 Phase 0 诊断（开 `ENGINE/HOST_STEP_TRACE`）；同时 `g2 / g3 / g4` 可预跑单项消融（如 `g2` 跑 `WP-D3 pacing=1`、`g3` 跑 `WP-D1 prompt trim`、`g4` 跑 `WP-D1+D2+D3` 合体）；
  - **Round 2（`~7 min`）**：根据 Phase 0 精确账本收敛最终组合并复测稳定性与逐位正确性。

---

## 4. 单测门禁与最终 128 卡合流验收

### 4.1 单测门禁（本地 2 分钟）
- 新增单测覆盖 WP-D1（验证 trimmed `NewRequestData` 在开启/关闭惩罚项、`prompt_logprobs`、`condense()` 后 `input_ids` / `positions` / `token_ids_cpu` 逐元素等价）、WP-D2（后台线程描述符生成 + `c4a_must_wait` + `register_warm_pins` 时序）及 WP-D3（`max_new_reqs_per_decode_step=1` 准入节流）；
- 全量回归：`test_d_host_swap.py`、`test_c4a_cow_privatize.py`、`test_c4a_export_before_swap.py`、`test_zero_token_p2_import.py`、`test_v1_sharded_rejection_sampler.py`、`test_nixl_unified_kv_batching.py` 100% PASS。

### 4.2 离线达标门禁（进入 64 卡大压测前的硬门槛）
- `probe_handoff_itl_96k.py`（`conc=56`，`handoff_rate >= 1.45 req/s`）：
  - `steady_stream_itl_ms` 交接惩罚从 `+5.58 ms (+6.86%)` 压降至 **`<= +3.2 ms (<= 4.0%)`**；
  - `verify_step_p90_ms` 尖刺从 `108.25 ms (+26 ms)` 压降至 **`<= 92 ms`**，`verify_step_p99_ms` 从 `145.97 ms (+62 ms)` 压降至 **`<= 105 ms`**；
  - 单 D 交接态吞吐达到 **`>= 1,530 tok/s`**（相对 `hg16` `+12%+`）。

### 4.3 最终 128 卡合流验收（仅跑 1 轮，~75 分钟出齐 `P320` + `P384`）
当 Prefill 计划（`P0` 消除 2.1s 排空、算力恢复 `>= 6,200 tok/s`）与 Decode 计划（`conc=56` 尖刺砍半、单 D 达 `>= 1,530 tok/s`）均在离线探针上达标后，合并提交为 **`hg18`** 冻结树并同步全部 16 台节点：
- **GROUP_M（64 卡）**：跑 `5P3D UKV hg18 P320`（叠加标定后的 `r55/h14`）；
- **GROUP_S（64 卡）**：同步并行跑 `5P3D UKV hg18 P384`（叠加标定后的 `r55/h14`）；
- **预期终局目标**：在双瓶颈同时抬高后，64 卡 `5P3D` `[900, 1800)s` 稳态输出吞吐从当前 `~4,030–4,077 tok/s` 突破至 **`4,400–4,600+ tok/s`**（相对 `PR #53592 Baseline` 领先 **`+50%+`**，相对 `5P3D HiSparse` 领先 **`+20%–28%`**），且 ITL p50 进一步压进 **`<= 42 ms`**。
