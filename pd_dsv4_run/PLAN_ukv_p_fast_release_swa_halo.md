# 计划：P 端快速 warm release + SWA halo + 块宽减半（2026-11-10）

接 `RESULTS_ukv_p_gap_native_20261110.md` §8（P 的 KV 构成时间线）。三项都在腾 P 的 KV：A 缩短已结束请求"等 D 确认"
的持有，B 去掉 SWA 在 chunk 内的逐 token 槽位，C 把每块的字节减半（窗口组在两个 PP stage 间均分，D 同样受益）。
基线分支 `ukv-p-warm-release`（`/dockerdata/wt-ukv-wr`，= halo `dcf52b5204` + side RPC `6574cb6f06`，默认关）。

## 0. 目标与预期

| 项 | 现状 | 目标 | 预计平均腾出 | 不满步时刻腾出 |
| --- | --- | --- | ---: | ---: |
| 结束 → warm release | 均值 5.5 s（轮询）/ 7.9 s（halo 默认），按步量化在 ~2.7 步 | p50 ≤ 1.5 s | 3.4–5.3K 块（4.7–7.4%） | 4.9–6.8K（7–9.6%） |
| SWA 每个计算 token 的瞬时块 | 0.125（占 0.18 块/token 的 70%） | ≤ 0.005（只留窗口尾巴） | ~3K 块（~4%） | ~3K |
| 块宽（每 GPU，P 与 D） | 299,520 B；C4A 块只装 49%、C128A + indexer 块 52.5%，窗口块在另一 stage 整块闲置 | 157,248 B | 每请求块数不变、每块字节减半：同样显存的块数 +90%（P 70.7K → ~134.6K）；现有持有 57K 块从占池 81% 降到 ~42% | 同左 |

A + B 合计平均约 6–8K 块（按现块宽，池子 70,677 块的 9–11%）。参照：P 的 KV +21%（+14.5K 块，`h8_s2`）让不满/空步
减半、P tok/s +4.5%，但那是靠挤显存余量换来的，4 对规模上导致 D 超时；A、B 不占额外显存，预计 P 侧 +2–4%、客户端 +2–3%。
C 是最大的一项：不占额外显存，等效于池子多出 ~90% 的块，P 侧上限是"全部满步"的 +8.8%（结果文档 §2）；D 也是 PP2×TP4、
块宽同为 299,520 B，容量同样翻倍。C 只改分组、不碰 kernel 语义，排在最前。判定仍按 3%：有 C 之后 A、B 的单项可能落在
波动内，以 C + A + B 对 C 为主要判据。

## 1. 原理

- **释放已交接请求的 KV 需要三件事都成立**：D 已拿到它要常驻的部分；外部导出（写 store）已读完这些页；地址映射已改为指向
  D 的副本，否则 D 之后的回取会读到被复用的块。下限 = D 拿到数据的时间 + 一次确认往返，不是 ms 级——D 要先经
  API server → proxy → D 调度才知道这个请求，再去拉。UKV 只把 warm 部分交给 D，冷页在 D 解码期间仍留在 P，所以
  warm release 只能释放请求 KV 的 warm 那一半左右。
- **控制消息若只在步边界被处理、只随步输出上报，每一跳都被量化成整步**。PP2 + 3 个在飞批次下步长 ~1.9 s，当前链路上
  有 2–3 个这样的跳。把这些跳改成"到达即处理、带外上报"，延迟就由数据通路决定。
- **滑动窗口注意力是窗口 stencil**：位置 t 只看 [t−W+1, t]。chunked prefill 里，块内 token 需要的 K/V 就在本次前向的激活
  里，跨块只需要宽 W−1 的 halo（上一块的窗口尾巴）。前缀复用同理：命中落在边界 p 时续算只需要 [p−W, p) 的 SWA KV，
  所以只有"未来可能命中的边界"处的窗口尾巴有复用价值；其余位置的 SWA KV 生命周期不超过一层的前向。
- **固定块宽的池子，块宽由最宽的一类内容决定**，较窄的内容每块只填一部分。流水线并行下块号是逻辑编号，每个 stage 在同一
  块号上各有一段显存，只装该组在本 stage 的层；所以块宽要按"每个 stage 实际装多少"算，而只在单个 stage 有层的组，其块
  在另一 stage 上整块闲置。把窗口组（每请求常数个块）的层在两个 stage 间均分，块宽减半，组数与每请求块数都不变。

## 2. 现状（数据）

### 2.1 warm release 链路（`UNIFIED_KV_WARM_TIMING`，`h6_r0` 轮询 / `h6_r1` 轮询 + side RPC）

| 环节 | 轮询 | + side RPC | 原因 |
| --- | ---: | ---: | --- |
| P 结束 → D 发起 warm 读 | 0.58 s | 0.60 s | D 经 proxy 得知请求后调度；D 拉，P 不推 |
| D 读 warm 页 | 0.10 s | 0.10 s | NIXL READ |
| 读完 → D 发 WARM_DONE | 3.12 s | 1.55 s | D 要先拿到 owner binding；P 在该请求的 store 导出读完前不应答（`export_gate`） |
| WARM_DONE → P 收到 | 0.005 s | 0.004 s | 轮询已解决 |
| P 标记所有权 | 0.03 s | 0.03 s | `mark_layers_decode`（批量） |
| 标记 → 调度器释放 | 1.15 s | 2.09 s | release 随该 rank 当步输出上报，引擎要等两级同一步的输出都到 |
| 合计（p50） | 5.24 s | 5.13 s | side RPC 省下的被最后一跳的量化吃掉 |

导出：调度器看到的"排队 → 完成"4.9–5.5 s（warmup 空闲时 0.02–0.04 s）——worker 开始得晚（RPC 排在 2–3 个在飞
`execute_model` 后面）+ 完成情况也随步输出回到调度器、要 8 个 rank 齐。导出 lease 的 pin 在完成前不放物理块，所以
**物理回收时间 = max(warm release, 导出完成上报)**，两者都要缩短。

持有成本（拟合普查，R² = 1.000）：等 warm release 的请求 19.53 块 / 1K prompt token + 109；之后冷页 9.36 块 / 1K + 5。
所以每少等 1 s，每个请求省 ~10.2 块 / 1K token ≈ 1.0K 块（prompt ~99K）。

### 2.2 SWA 的瞬时占用

- DeepSeek V4 每层一份 SWA cache（`DeepseekV4SWACache`，`SlidingWindowMLASpec`，窗口 128、块 64 token）；
  调度器失败记录里每个计算 token 要 0.176–0.181 块，其中 SWA 0.125（推断为 8 个 SWA 组 × 1/64），其余是 compressor 尾巴。
- 运行中请求比其稳态 KV 多出 ~4.6K 块（6.5%，p90 ~11K）；3 个在飞 8K 步 × 0.18 块/token ≈ 4.4K 本身就要——懒回收
  （`remove_skipped_blocks` 在下次 `allocate_slots` / 结束时）多占的平均不到 1K，主要成本是 SWA 逐 token 槽位本身。
- 复用只要尾巴，代码里已成立：`SlidingWindowManager.reachable_block_mask` 只给 retention 段末尾（4096 token）与 replay
  边界（prompt 结尾）的窗口尾巴登记 hash；store 导出 `coordinator.store_mask` / `tail_mask` 复用这个掩码；store 加载
  `load_mask` 对 SWA tail-only；交给 D 的是 `_connector_finished` → `remove_skipped_blocks` 之后的窗口块。

### 2.3 块布局：PP2 下持久 KV 的块只装一半

- Prefill 自己（`h5_r0` 普查均值 25.3K 块，`figs_ukv_p_kv_timeline/own_breakdown.py`）：加载中 8.9K + 已加载待算 2.8K +
  计算中 10.5K（整段 prompt 的持久部分 ~5.5K、SWA / compressor 瞬时 ~4.9K，推算）+ 无主 pin 3.1K。持久上下文 KV 占 68%，
  每请求 = 整段 prompt × 19.5 块 / 1K（C4A 每 64 token 一块 + C128A / indexer 每 256 token 一块），与要算的 token 数无关
  （平均命中 93.8K、只算 5.4K）；加载准入时整段就分配好（拟合：命中与未命中 token 都是 ~19.5 块 / 1K）。
- 一块只属于一个区域，块宽 = 最宽的区域（`_get_kv_cache_config_packed`："a block dedicated to this region uses the low
  bytes of its stride and leaves the rest unused"）。P stage 0：C128A + indexer 区 16 × 1,728 + 15 × 8,640 = 157,248 B
  （52.5%）、C4A 区 15 × 9,792 = 146,880 B（49%）；SWA 组与 C128 状态组 8 层 × 37,440 = 299,520 B 定了块宽。持久 KV
  每 1K token 按块占 5.85 MB（每 GPU），数据本身 2.91 MB。
- 原因：窗口组拆分（`_split_window_groups_to_fit_block`）在 PP 切分之前按整模型算目标宽度——日志
  `universal block: split 4 bounded-window group(s) into 17 to fit 312768 bytes`（= 31 层 C128A × 1,728 + 30 层 indexer ×
  8,640）——又按连续层切，窗口组基本落在单个 stage（如 8 / 0、0 / 7 层）：在本 stage 撑到 299,520 B，在另一 stage 整块
  闲置。随 prompt 增长的区域在每个 stage 只有一半层，只有 ~157K。`get_kv_cache_configs` 的注释写明第 4 步按全局分组
  投影到各 worker "is reasonable because the layer ratio of different PP stages are similar"，连续切分的窗口组恰好不满足。
- D 同样（PP2×TP4，`bytes_per_block=299520`、55–65K 块）。worker 侧 profiling 用的最小 KV（`_init_minimal_kv_cache_for_profiling`，
  单 stage 的 spec）算出的是 `fit 157248 bytes`，与真实布局不一致。

## 3. 方案 A：快速 warm release

分三步，前两步不改 P/D 协议语义（binding 仍等导出），第三步视结果再做。

### A1. P worker → 调度器的带外上报（去掉"随步输出"的量化）

- 新增 producer 控制通道：每个 P worker 一个 ZMQ PUSH，连到 EngineCore 的 PULL（地址：`master_addr` + 新 env
  `UNIFIED_KV_CTRL_PORT`，stage 1 在 B 机经 TCP）。消息两类：`warm_release`（现 `UnifiedKVWarmRelease` 原样序列化）、
  `export_done`（export_id、成功/失败）。
- worker 侧：`record_unified_kv_warm_release`（`base_worker.py`）与 store worker 记录导出完成处（`worker.py`
  `_finished_exports` / `_failed_exports`）在开关打开时改发到通道，不再进 `build_connector_worker_meta`；只走一条路，避免重复计数。
- 调度器侧：`schedule()` 开头、`update_from_output` 里各排空一次通道，喂给现有的聚合入口——warm release 进
  `take_unified_kv_warm_releases` 的同一个 quorum 聚合，导出完成进 store scheduler 的 `update_connector_worker_meta`
  （按 export_id 累计 `finished_workers`）。块的归还仍走 `_deferring_block_returns`（下一次派发后回池），不改释放语义。
- 开关 `UNIFIED_KV_CTRL_CHANNEL=1`（默认关）。关停、worker 异常、通道断开时退回原路径并报错。

### A2. 导出尽早开始

- 先查清 side RPC 与 C4A 置换 fail closed 的相关性（开 22 次运行 10 次 / 关 10 次 0 次；失败请求都是多 chunk、缺 stage 0
  全部 C4A 层的 top-k 候选；`submit_handoff_exports_now` 只进 store worker，不碰 NIXL / 候选收集器）。做法：两对 side 开 /
  两对 side 关，加候选收集器的计数日志（每步收到的 C4A 置换 spec、收集到候选的请求与层数），定位缺候选的那一步。
- 若是 lookahead 本身的问题且能修 → 用 side RPC（只开 `submit_handoff_exports_now`，安装 RPC 本来就很少走）。
- 否则改为 A1 通道的反向：EngineCore PUB → worker SUB，worker 后台线程把导出塞进 store send thread 的优先队列
  （`add_priority_request`；`_export_ids` 加锁），完全不碰主命令队列。
- 目标：导出闸门等待 ≤ 0.2 s（现 2.1 s，side RPC 0.85 s）。

### A3. 通知轮询覆盖到每个等待点

保留 `UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY=1`（OWNER_BIND / WARM_DONE 到达即处理）。现在只在 `build_connector_worker_meta`
等 GPU 时轮询，前向发起的 ~0.6 s（stage 1 还有等 stage 0 激活的 ~0.2 s）是盲区；把同一个 poll 挂到 stage 1 的 PP 接收等待
（`gpu_worker.execute_model` 的 `irecv` 后、`run_host_slack_tasks` 处）。

### A4（视 A1–A3 结果）：binding 与导出解耦

若 A2 后导出闸门仍是主要等待：把 owner binding 拆成两级——P 有页表行即应答"可读 + 可 warm release"，导出读完后再发
"可 writeback"。D 侧在拿到第二级前不对该请求发 writeback（`ensure_request_ready` 与 writeback 发起处要区分两级）。
需要单独评审，不在本轮必做范围。

### A5（不在本轮）：P 在结束时主动推 warm 页

去掉 D 经 proxy 得知请求的 0.58 s，需要 D 先为该请求分配块；改动大，列为后续。

### 预期

结束 → warm release ≈ 0.7 s（D 侧）+ 导出 ≤ 0.2 s + binding / WARM_DONE ~0.1 s + 带外上报 ~0.05 s ≈ 1.0–1.5 s，
物理回收再加 ≤ 1 次调度间隔（`_deferring_block_returns`）。

## 4. 方案 B：SWA halo

与 compressor halo（`VLLM_DSV4_COMPRESSOR_HALO`）同一套结构，开关 `VLLM_DSV4_SWA_HALO`（默认关，只在 P 上开，D 不开）。

### B1. 分配器

- `DeepseekV4SWACache.get_kv_cache_spec()` 在开关下设 `carry_window_only=True`（`SlidingWindowMLASpec` 已有该字段，
  不进 P/D 兼容性哈希），`get_manager_for_kv_cache_spec` 已把它映射到 `CarryWindowManager`。
- 物化的块：每个 chunk 末尾的窗口尾巴（W−1 = 127 token，≤ 3 块/组）、`reachable_block_mask`（retention 尾巴 + replay 尾巴）、
  store checkpoint 尾巴；其余填 null。核对 `CarryWindowManager` 对 W=128 / 块 64 的尾巴与掩码计算、准入上限
  `configure_carry`、释放（存活下标队列）都按 SWA 的窗口正确。

### B2. 写入：null 块上的 token 不写

`fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`（`csrc/libtorch_stable/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu`）
对 `slot_id < 0` 已跳过 KV 写入，**不用改 C++**。在 SWA 元数据 builder（`sparse_swa.py` `DeepseekSparseSWAMetadataBuilder.build`）
里一次性生成"块号为 null 的 token 置 −1"的 SWA slot mapping，各层共用。确认 SWA 的 `slot_mapping` 没有别的读者
（compressor 用自己的元数据）。

### B3. 读取：chunk 内的 SWA K 取自激活

现在（`flashmla.py` `_forward_prefill`）：本层先把 chunk 的 SWA K 量化写进分页 cache，再用
`dequantize_and_gather_k_cache`（`common/ops/cache_utils.py` 的 Triton `_dequantize_and_gather_k_kernel`）把
"窗口回看 + 整个 chunk"读回 bf16 工作区，`combine_topk_swa_indices` + `flash_mla_sparse_fwd`。改为：

1. 同一次 insert op 再写一份到**按 token 连续的临时分页缓冲**（块数 = ⌈chunk token / 64⌉，同样的 UE8M0 布局，
   slot = token 序号；每层复用，8K token ≈ 5 MB）。优先方案：一次调用写临时缓冲，再用一个按行拷贝的小 kernel
   把物化块上的 token 拷进真实 cache（数据 576 B + scale 分区按块布局拷），避免 Q 侧重复计算；简化方案：调两次 op
   （真实 cache 用 −1 掩码 slot、临时缓冲用全量 slot）。
2. gather 改成两源：位置 < prefix_len（= seq_len − query_len）从真实分页 cache 读，≥ prefix_len 从临时缓冲读。两源都走同一个
   反量化，**与现路径逐位一致**（chunk 内的 K 经过同样的 fp8 量化 / 反量化）。
3. FlashInfer 的 paged-direct prefill（`flashinfer_sparse.py`，`prefill_swa_indices` 直接是分页坐标）在开关下拒绝启用或退回
   gather 路径；先确认 H20 上 P 实际走哪条（预期 FlashMLA）。
4. MTP 层用同一个注意力模块，随之生效；核对其 SWA 元数据走同一 builder。

### B4. 不需要改的部分

D 端、交接（窗口尾巴物化）、store 导出 / 加载（只要尾巴）、前缀缓存登记（`reachable_block_mask`）。

### 预期

每个计算 token 的瞬时需求 0.18 → ~0.05 块；在飞工作区 ~4.4K → ~1.3K 块；准入时整序列 / chunk 预留同步变小。
有 C 之后每块字节减半，B 按字节省下的量也随之减半。

## 5. 方案 C：跨 stage 均衡的窗口组（块宽减半）

开关 `UNIFIED_KV_PP_BALANCED_WINDOW_GROUPS=1`（默认关；**P 与 D 必须同设**——交接按组传块号，分组必须一致）。

### C1. 分组：每个窗口组在每个 stage 上各放一半层

`_split_window_groups_to_fit_block`（`kv_cache_utils.py`）在拿到层 → stage 映射时改为：

1. 目标宽度 = 各 stage 上随 prompt 增长的区域（full + C4A）投影宽度的最大值：stage 0 157,248 B、stage 1 155,520 B
   → 157,248 B（现在用整模型的 312,768 B）。
2. 每个窗口组的层元组按 stage 分开（保持原顺序），每个 stage 各自按 `目标 // 元组字节` 切段；第 k 个新组 = 各 stage 第 k
   段的并集。新组数 = 各 stage 段数的最大值。
3. 没有 PP（映射为空）时走现有的连续切分，行为不变。

| 窗口组 | 现在（stage 0 / 1 层数） | 改后 | 改后每 stage 字节 |
| --- | --- | --- | ---: |
| SWA（37,440 B / 层，31 + 31 层含 MTP） | 8 组，基本单 stage（8 / 0、0 / 7、7 / 1） | 8 组，4 / 4（末组 3 / 3） | 149,760 |
| C128 compressor 状态（37,440 B / 层，16 + 15） | 4 组，8 / 0、0 / 8、0 / 7 | 4 组，4 / 4（末组 4 / 3） | 149,760 |
| C4 compressor 状态（indexer + 主 = 46,080 B / 对，15 + 15 对） | 5 组，6 / 0、3 / 3、0 / 6 对 | 5 组，3 / 3 对 | 138,240 |

窗口组仍是 17 个、总组数仍是 48，每请求块数不变；每个 worker 按自己的投影算块宽（stage 0 157,248 B、stage 1 155,520 B），
`get_kv_cache_configs` 最后一步照旧把块数取各 worker 的最小值、tensor 大小 = 块宽 × 块数。

### C2. 接线

- `get_kv_cache_configs`：把 `_layer_pp_ranks(vllm_config, kv_cache_specs)` 提到 `get_kv_cache_groups` 之前，作为可选参数
  经 `_get_kv_cache_groups_uniform_groups` 传到 `_split_window_groups_to_fit_block`。worker 侧 `_init_minimal_kv_cache_for_profiling`
  （单 stage 的 spec）不传，保持现状——它本来就按单 stage 算出 157,248 B，改后与真实布局一致。
- `kv_cache_group_pp_ranks` 随之变为窗口组 (0, 1)；store 查找键（`mooncake/store/worker.py` `_lookup_key_prefixes`）对窗口组
  查两个 stage 的键。
- P/D 不一致要 fail closed：`compute_nixl_compatibility_hash`（`nixl/metadata.py`）现在不含分组，把开关值加进因子，
  并确认握手时 `enforce_compat_hash` 生效。
- 启动日志核对：P、D 都是 `universal block: split … to fit 157248 bytes`、stage 0 `packed KV layout: bytes_per_block=157248`
  （stage 1 为 155,520）、每组各 stage 层数与上表一致。

### C3. 不需要改的部分

页大小与 block_size、每请求块数、C4A bundle / 置换、kernel（按 worker 的 `block_stride` 取每层视图）、交接与回取粒度。跨 stage
的窗口组现在就有（组 36：SWA 7 / 1 层；组 45：C4 状态 3 / 3 对），分配、交接、kernel、store 路径都已在用。

### 预期

- 块宽 299,520 → 157,248 B；同样显存的块数 P 70,677 → ~134.6K、D 55–65K → ~105–124K。
- 持久 KV 每 1K token（每 GPU）5.85 → 3.07 MB（数据本身 2.91 MB）；SWA 每个在飞 token 37.4 → 19.7 KB。
- 现有持有（prefill 自己 25.3K + 借出 31.8K = 57K 块，占池 81%）在新池子里占 ~42%；P tok/s 上限 +8.8%（全部满步）。
- D 容量翻倍后可以重新试提高常驻比例（0.8 / 1.0 之前让 D 的 KV 顶到 1.00），把冷 C4A 页挪出 P——作为后续一轮。

## 6. 测试与判据

正确性（先本地、后集群）：

- B 的 kernel 逐位一致（H20，仿照 `tests/kernels/test_dsv4_compressor_halo.py`）：稠密块表 vs "chunk 内部块为 null 且 null 块
  填 NaN"，比较注意力输出、物化块的 SWA cache 字节、null 块未被写；chunk 起点不对齐、短于窗口、从 0 开始、单 token、多请求。
- B 的分配器单测（仿照 `tests/v1/core/test_carry_window_manager.py`）：W=128 / 块 64 的尾巴、retention / replay / checkpoint
  尾巴物化与释放、准入上限、连接器加载计数。
- A 的单测：通道消息与步输出路径得到同样的 quorum 结果；重复 / 乱序 / 迟到（请求已退役）消息被忽略；通道断开退回原路径。
- C 的分组单测（CPU，`tests/models/deepseek_v4/test_unified_kv_grouping.py`）：DSV4 61 层 + MTP、PP2 的层 → stage 映射下，
  窗口组 17 个、每组每 stage ≤ 157,248 B；两个 stage 的投影块宽 157,248 / 155,520 B；每层恰好属于一个组；不给映射时与
  现分组逐项相同；producer / consumer 得到相同分组；`get_kv_cache_configs` 两个 worker 的块数取最小值、tensor 大小 =
  块宽 × 块数。
- e2e 贪心对拍（同 halo 的 `h2` 做法）：P 首 token 48/48 一致、查找题 8/8、D 的 MTP 接受率、store 命中率、checkpoint 导出数。
- 集群上每轮核对：smoke 三项、客户端错误、C4A 置换 fail closed 次数（不得高于关闭组）、D 侧 owner binding / writeback 超时
  （必须为 0）、导出完成数与排队数一致。C 另核对启动日志的块宽与块数，以及 P、D 的 host 内存（RSS + pinned）与现树对比。

性能（单对 p64，DUR 1800 / GRACE 300，窗口 [300, 1800) s；8 对并行，不同配置放不同机器）：

| 轮 | 配置 |
| --- | --- |
| r1 | 对照（halo + 轮询，树 = 本轮树、开关全关）；C；A（A1 + A2 + A3）；B；C + A + B；C + A；C + B；余下一对给子项消融（如只 A1） |
| r2 | 只在差值接近 3% 时重测相关配置；C 成立后加 C + D 常驻比例 0.6 / 0.8 |
| 4 对 | r1 最好的组合，p256，对照为组 S 的 `ukvfairhalo2_p256`（2,451 tok/s） |

每个运行出：`h_report.py`（客户端 / P tok/s / 步构成 / 每请求时间线 / 导出时长）、`warm_timing.py`（各跳）、
`figs_ukv_p_kv_timeline/timeline.py`（KV 构成时间线、借出 vs prefill 自己、不满步时刻的构成）、`own_breakdown.py`
（prefill 自己按状态拆分）。`timeline.py` 的 `TOTAL` / `BLOCK_BYTES` 与 `own_breakdown.py` 的区域字节要按 C 的新布局改。
机制判据：结束 → warm release p50 ≤ 1.5 s；`fin_warm` 均值占池 ≤ 4%；失败准入每 token 块 ≤ 0.06；C 下 P 池子 ~134.6K 块
（启动日志）、每请求块数与对照相同；满步时空闲块上升；不满/空步减少。吞吐判据：|差| > 3%。

## 7. 风险

- **A1 的顺序与幂等**：release 必然晚于交接（D 先要读），导出完成必然晚于 lease 建立；仍按 identity / export_id 去重，
  只允许一条路径计数。跨机通道断开时必须 fail loud，不能静默丢 release（否则块永远不回池）。
- **A2 的 C4A 相关性**未查清前不默认打开 side RPC。
- **A4** 改协议语义，D 在拿到 writeback 许可前要能只读解码；单独评审。
- **B 的数值**：chunk 内 K 必须经过与写 cache 相同的量化再反量化，否则不逐位一致；临时缓冲的块布局要与真实 cache 一致。
- **B 的 null 块写入**：漏掉 −1 掩码会写坏共享的 null 块（所有请求的 null 槽位指向它），单测里 null 块填 NaN 检查。
- **P 变快后冷页占用会随之上涨**（§8 的自限回路），实际收益小于静态估计；冷页是下一阶段的主题。
- **C 改的是 P/D 共用的分组**：两边必须同树、同开关；不一致时必须在握手失败，不能在交接时把块号对错组。
- **C 之后 store 里的旧数据不可用**（窗口组里的层变了）：部署时清空 store，或把开关值放进 store 键前缀。
- **C 让块数 ×1.9**：NIXL 描述符、peer fetch 行表、`BlockPool` 对象随块数涨，先量 host 内存——util 0.95 那次的失败
  就出在 host / 驱动内存。
- **有 C 之后 A、B 的边际收益可能落进波动**：以 C + A + B 对 C 判定，单项不显著不等于无效。

## 8. 顺序

1. C1 + C2 + 分组单测（CPU）；本地起一遍 P / D 核对布局日志。
2. B1–B4 + kernel / 分配器单测（本地 H20），A1 + 单测（CPU）。
3. A2 的 C4A 相关性排查（集群两对开 / 两对关，带候选计数日志），据结果选 side RPC 或反向通道。
4. 建树、部署 16 台、清空 store、e2e 对拍（C 开 / 关各一遍）。
5. 单对 r1 → 判定 → 必要时 r2 → 4 对 p256。
6. 结果文档 `RESULTS_ukv_p_fast_release_swa_halo_*.md`。
