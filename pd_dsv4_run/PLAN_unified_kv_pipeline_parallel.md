# 计划：让 Unified KV（守恒池 + Mooncake store）支持流水线并行（PP）

> 交给新 session 实现与验证。写于 2026-10-26。目标部署是 DeepSeek V4 Pro 的
> PP2 × TP4 P/D 分离。本文行号对应写作时的工作区（含冻结树 `headck4` 的未提交
> 改动，以及 2026-10-26 的"按步写默认开启"和"staging 按 `--max-num-seqs` 定容"两项改动）。
> 上游参照是 `/dockerdata/agentx_repro/vllm-upstream`（2026-09-24，`bbc4ddeca9`）。

---

## 0. 交接摘要

**一句话**：P 与 D 用相同的 PP × TP 和相同的层切分，第 k 段的 P、D 部署在同一台机器上。
跨机只传 PP 激活和 NIXL/RDMA 数据，peer fetch 与写回仍在机内。代码里所有以
`tp_rank` 识别 worker、按 `tensor_parallel_size` 收齐的地方，都改成以 `(pp_rank, tp_rank)`
识别、按 PP × TP 收齐；数据面只在同段同 rank 之间配对。

**为什么**：Pro 权重约 820–870 GB，一个引擎占 4 张 H20-3e（每张 141 GB）放不下，
必须用 8 卡。守恒池又要求 P、D 同机（CUDA IPC 句柄只在同一内核实例内有效，
`peer_fetch.py:1840-1844` 比对 boot id）。PP2 × TP4 把每个引擎拆成两段，
每段 4 卡：

```text
           主机 A（第 0 段，层 0–30）          主机 B（第 1 段，层 31–60 + MTP）
P 实例     GPU 0–3：P(pp=0, tp=0..3)           GPU 0–3：P(pp=1, tp=0..3)
D 实例     GPU 4–7：D(pp=0, tp=0..3)           GPU 4–7：D(pp=1, tp=0..3)
配对       D(0,i) ↔ P(0,i)，机内 CUDA IPC       D(1,i) ↔ P(1,i)，机内 CUDA IPC
```

Pro 每段各有 15 个 C4A 层（`compress_ratios` 偶数位 2..60）。按 worker 计的扩展上限
（换环 32 层 `unified_kv_peer_fetch.cu:124`、写回描述符 24 槽）都有余量。

**现状**：P 或 D 只要开 PP>1，启动时就会失败。worker 按 `(pp_rank, tp_rank)` 上报握手元数据
（`gpu_worker.py:727-729`），而 `NixlConnector` 没有重写
`set_xfer_handshake_metadata_pp_aware`，基类遇到 `pp_rank>0` 直接抛异常
（`base.py:902-917`）。即便绕过这里，后面的 Unified KV 协议也全部只认 `tp_rank`，
archive/restore 还会显式拒绝 PP（`archive_scheduler.py:236-245`）。

**上游能借多少**：上游 `7802c20c4e`（#45880）只支持 **P 侧 PP、push 模式、写入
PP=1 的 D**。pull 模式 + PP + hybrid KV 被拒，D 侧 PP 明确不支持
（上游 `nixl/base_worker.py:755-776`）。可以移植的是握手寻址：
元数据和监听按 `(pp, tp)` 键控，`kv_transfer_params` 带 `pp_size`。
它的 PP→PP1 region 偏移逻辑（上游 `base_worker.py:2194-2222`）**不要搬**，
对称分段用不上。

**你要交付**：代码 + 单测（不提交）；单机 PP2 × TP2 的 M1–M3 结果；
单机 8 卡上只加载 Pro 前一半权重（前 31 层，§4.10）的 M5a 结果，这一项不依赖 PP 代码，
可以和 Phase 0–4 并行；第二台机器到位后，再做双机 PP2 × TP4 的 M4（Flash）
和 M5b（完整 Pro）。
另外在 `PLAN_mooncake_store_unified_kv.md` 新增一节记录结果。

**硬约束**：
1. **对称分段**：P、D 的 PP、TP、层切分必须一致，启动时校验，不一致就 fail closed。
   配对只发生在 `D(k,i) ↔ P(k,i)`。不做异构 PP（例如 P PP2 → D PP1）。
2. **提交 quorum 是 PP × TP**：调度器只有一个块池，一个 block id 覆盖所有段的所有层。
   块的释放、驱逐、warm release、导出放钉、restore 提交都必须收齐全部 PP × TP 个 worker，
   且按 `(pp_rank, tp_rank)` 去重。按 `tp_rank` 去重的集合在 PP2 下会把两段折叠成同一个号，
   一段做完就放行，另一段的 D 可能还在拷贝。这是**正确性 bug**，不是性能问题（例子见 §4.4）。
3. **跨机不做 peer fetch**：CUDA IPC 的同机设计不变，跨机只走 PP 激活和 NIXL RDMA。
4. **只支持 mp 执行器（多机 mp）**：Ray 的 compiled DAG 只收末段输出，第 0 段的
   connector 元数据会丢（见 §4.7）。PP>1 + Ray + Unified KV 要在启动时拒绝。
5. **逐阶段 fail closed**：某个阶段没完成前，对应功能遇到 PP>1 必须在启动时报清楚的错，
   不能带着错误记账运行。PP=1 的代码路径行为必须逐字节不变（§6 的回归基线保证）。

---

## 1. 背景

### 1.1 PP 在本树里已有的部分

- **模型**：`DeepseekV4ForCausalLM` 实现了 `SupportsPP`（`nvidia/model.py:1348`），
  用 `make_layers` 切层（`:993`）。段间传递的 `hidden_states` 形状是
  `(tokens, hc_mult, hidden)`（`:1046-1105`）。MTP 只在末段。
- **执行器**：多机 mp 已支持（`--nnodes/--node-rank/--master-addr/--master-port`，
  `arg_utils.py:984-987`）。PP 时 `max_concurrent_batches = pp_size`，
  `EngineCore` 启用批队列（`core.py:226-236`）。
- **KV 输出聚合**：配置了 connector 时，所有 worker 都回包，`KVOutputAggregator`
  按 `world_size`（= TP × PP）收齐 `finished_sending/recving`，并合并
  `kv_connector_worker_meta`（`kv_connector/utils.py:54-63`）。非末段 worker 的
  connector 输出走 `with_kv_conn_output_only`，所以第 0 段的元数据也会进聚合（mp 路径）。
- **KV cache 配置**：全局分组按 worker 投影，每个 worker 只保留本段的层名
  （`kv_cache_utils.py:2374-2413`）；组的数量和类型各段一致，某组在某段可能为空。
- **Mooncake store**：key 带 `@pp_rank:`（`store/data.py:192-202`），
  导出放钉按 `world_size` 收齐（`store/scheduler.py:177,560-575`），
  查找服务器在全局 rank 0，并遍历所有 pp 命名空间（`store/worker.py:1268-1305`）。

### 1.2 PP 不支持的部分（详见 §4）

| 层 | 问题 | 位置 |
|---|---|---|
| NIXL 握手 | 元数据只按 `tp_rank` 存取，基类拒绝 `pp_rank>0` | `base.py:902-917`；`nixl/base_scheduler.py:350-425`；`nixl/base_worker.py:611-700` |
| 调度器层视图 | 调度器 KV 配置复制自 worker 0，只含第 0 段层名 | `kv_cache_utils.py:2157-2176`；`unified_kv/policy.py:315-335` |
| peer fetch / 属主 | 身份校验只比 `tp_rank` / TP 大小 | `peer_fetch_negotiation.py:738-748` |
| warm release | quorum = D 的 TP 大小，rank 集合只含 `tp_rank` | `nixl/base_scheduler.py:927-956` |
| archive/restore | 显式拒绝 PP；计划/事件按 `range(tp_size)` | `archive_scheduler.py:132,236-245,1096,1112` |
| store 查找 | 每个 (组, 哈希) 要求所有 pp 命名空间都存在；只在一段的组永远命中不了 | `store/worker.py:1729-1737` |
| 性能 | PP 下关闭 fused split 后台发布 | `flashmla.py:1892-1893` |

---

## 2. 原理

**PP 把 KV 按层切开，但块的身份没有切开。** 调度器仍然只有一个，块池和 block id
跨段共享：block 17 在第 0 段装的是层 0–30 的页，在第 1 段装的是层 31–60 的页。
所以对块的任何生命周期判定，本质上是一次 PP × TP 个参与者的分布式提交。
这些判定包括：能否释放、被 D 改写后要不要退哈希、导出能否放钉、restore 能否重新登记 key。
少一个参与者都可能在别人还在读写时把块交出去。

**数据面按段配对，段内就是 PP=1。** 两侧的层切分相同，所以 `D(k,i)` 与 `P(k,i)`
注册的层集合完全一致，region、层序号、描述符都天然对齐
（peer fetch 的层序号本来就按 worker 自己注册的 region 编号，见 `peer_fetch_negotiation.py:1288-1289`）。
每段内部的行为，就是现在 PP=1 的行为限制在一个层子集上。
这正是不需要上游 PP→PP1 偏移逻辑的原因。

**控制面需要全局层视图。** 调度器按层名生成并下发给 worker 的东西，worker 端都要按本段过滤，
包括安装行、restore 计划、warm 页、导出掩码。前提是调度器自己能看到所有段的层名，
而目前它只看到第 0 段。

**存储面的"必需命名空间"要按组算。** key 已带 `pp_rank`。但一个组的 key 写在哪些段，
取决于这个组的层落在哪些段：Unified 布局下每个 C4A 层自成一组，多数组只属于一段。
查找时"所有 pp 都要有"的规则必须改成"拥有该组层的那些 pp 都要有"。
同理，值的布局（本 worker 在该组里的层切片）依赖层切分，
所以 key 必须带上层切分指纹，否则不同切分的部署会把同名 key 读成不同字节，
而 store 没有作废通道。

**同机约束靠拓扑满足。** 每段的 P、D 在同一台主机上，各主机跑一个 MPS daemon。
peer fetch、写回、boot id 校验都不用改，只要配对是按段进行的。

---

## 3. 时序（一个请求，PP2）

```text
P 调度器（主机 A）  schedule → 批次 N 进第 0 段 → PP 激活跨机 → 第 1 段 → 采样
                    （批队列深度 2：批次 N+1 可能已在第 0 段执行）
handoff             request_finished 产出 kv_transfer_params：
                      remote_host/port（A 上的监听）、tp_size、★pp_size、★层切分指纹
D worker(k,i)       向 A 上的监听请求 (GET_META, pp=k, tp=i) → 拿到 P(k,i) 的 agent 元数据
                    NIXL READ 本段的层（RDMA，跨机也可以；配对的 P 同机时走 NVLink）
                    UKV_GPU_REGISTER 发给 P(k,i)；P(k,i) 校验 boot id（同机）+ (pp,tp) 身份
                    owner binding：每对 (k,i) 各自绑定；闸门由 P(k,i) 按本 rank 的导出控制
P 调度器            warm release：收齐 ★8 个 (pp,tp)★ 才释放 warm 块
D 解码              每步跨机一次（第 0 段 → 第 1 段），两段各自 peer fetch / 写回本段层
D 结束 → restore    每个 D(k,i) 只为本段层出计划；P 调度器收齐 ★8 份计划 / 8 个 done★ 才提交
store 导出          每个 P(k,i) 写本段层（key 带 pp_rank + 切分指纹），收齐 world_size=8 才放钉
store 查找          rank 0 按组检查"拥有该组层的 pp"是否都有 key
```

---

## 4. 设计

### 4.1 启动校验与开发辅助

- **新增校验**（建议放在 NIXL 握手完成后，即双方元数据都在手时）：
  P、D 的 `pp_size`、`tp_size` 必须相等，每段的层名集合（或 `start_layer/end_layer`）也必须相等。
  不相等就拒绝配对并报错。本地要求 `distributed_executor_backend == "mp"`；
  PP>1 且 Unified KV 开启时，Ray 一律拒绝。
- **逐阶段守卫**：Phase 0 先加一个总闸：PP>1 + `UNIFIED_KV=1` 时报
  "Unified KV PP 尚未支持到阶段 X"。之后每完成一个阶段放开对应范围。
  archive 自带的 `_unsupported`（`archive_scheduler.py:236-245`）留到 Phase 4 再去掉。
- **单机模拟跨机**：新增调试变量 `UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1`，
  让 `local_host_identity()`（`peer_fetch.py:198`）在末尾拼上 `#pp{pp_rank}`。
  这样单机 PP2 × TP2 上，跨段误配对会被 boot id 校验拒掉，可以证明配对确实是按段进行的。
  只用于测试，不要进默认路径。

### 4.2 调度器的全局层视图（Phase 1，后续一切的前提）

`generate_scheduler_kv_cache_config`（`kv_cache_utils.py:2157-2176`）直接 deepcopy
worker 0 的配置，注释写着"除层名外各 worker 相同"。PP 下这句不成立：第 1 段的层名丢了，
`UnifiedKVPolicyMap.from_kv_cache_config`（`policy.py:315-335`）、warm 候选、
restore 规格里的 `restore_layers`、安装行的生成，都只覆盖第 0 段。

- 改法：调度器配置的每个组取**所有 worker 层名的并集**（按全局层序排列）。
  调度器不碰张量，层名只用于策略和规格。
  先审计调度器侧所有读 `group.layer_names` 的地方（NIXL scheduler、store scheduler 与
  coordinator、archive scheduler、policy），确认没有人拿它去找本地张量。
  如果有，改为新增 `global_layer_names` 字段，保留原字段不变。
- 同时提供 `layer → pp_rank` 映射（由各 worker 的投影结果汇总），
  供 §4.5 的计划分片和 §4.6 的必需命名空间使用。
- worker 侧所有按组遍历的代码都要容忍"本段该组为空"，例如 `store/worker.py:1444-1491`
  的 `_layer_slices`，以及安装、restore、warm 页的按组循环。

### 4.3 NIXL 握手与 prompt KV 传输（Phase 2）

从上游移植寻址部分（行号均指上游树）：

| 内容 | 上游位置 | 本树位置 |
|---|---|---|
| `set_xfer_handshake_metadata_pp_aware` 重写 | `nixl/connector.py:214-225` | `nixl/connector.py:292-302` 附近新增 |
| 监听按 `(pp, tp)` 存取，消息为 `(GET_META, pp, tp)` | `nixl/base_scheduler.py:299-383` | `nixl/base_scheduler.py:350-425` |
| worker 握手循环、agent 表按 `(pp, tp)` 键控 | `nixl/base_worker.py:972-1130` | `nixl/base_worker.py:611-700,836-865,389` |
| `kv_transfer_params` / `ReqMeta` / 心跳带 `pp_size` | `pull_scheduler.py:288`，`metadata.py:213-296`，`base_scheduler.py:216-232` | `pull_scheduler.py:380-393`，`metadata.py:166-186,245-302` |

本树需要自己写的部分：

- **按段配对**：D 只向 `remote_pp_rank == 本地 pp_rank` 发起握手，并把这个值写进
  `EngineTransferInfo.remote_pp_rank`。`TransferTopology` 已按 `(engine_id, remote_pp_rank)`
  键控（`kv_connector/utils.py:368-482`），但 NIXL 注册远端引擎时从没设置过这个字段。
  所有 `_remote_agents[engine][tp_rank]`、`dst_xfer_side_handles[engine][tp_rank]`、
  `remote_packed_layer_*[engine][tp_rank]` 都改成以 `(pp, tp)` 为键，
  或在按段配对的前提下只存本段并断言 `pp` 一致。
- **层切分指纹**：P 在 `kv_transfer_params` 里带上切分指纹（每段层名范围的哈希），
  D 对比本地切分，不一致就拒绝。
- **完成计数**：D 的通知里带的是 D 的 TP 大小（`pull_worker.py:934`），
  P(k,i) 只会收到 D(k,i) 的通知，所以每个 P worker 的计数在按段配对下是对的。
  聚合器按 `world_size` 收齐 8 个 P worker 的 `finished_sending`
  （NIXL 没有 `get_finished_count`，回落到 `world_size`），也是对的。
  需要用单测钉住"某段 block 列表为空时也会上报"。
- **监听地址**：handoff 里的 `remote_host/port` 是 P 调度器所在主机（A）的监听地址，
  不需要每段一个：元数据里有每个 agent 的 UCX 地址，D(1,i) 拿到元数据后直接连主机 B 上的 P(1,i)。
  `VLLM_NIXL_SIDE_CHANNEL_HOST` 必须设成 A 的可达 IP。

**里程碑 M1**：Unified KV 关闭，Flash 原生 PD，两侧都是 PP2 × TP2（单机）。
能启动；输出与 PP1 原生 PD 的前 5 候选总变差处于 A/A 噪声内（参考值 0.04–0.08）；
`finished_sending` 只在 8 个 P worker 都上报后才释放块。

### 4.4 peer fetch、写回与所有权（Phase 3）

全部改成以 `(pp_rank, tp_rank)` 识别：

- **注册与属主**：`UKV_GPU_REGISTER`、`UKV_GPU_OWNER_BIND` 及 READY / REJECT 的载荷，
  加上 `consumer_pp_rank` / `pp_size`。P 端校验时 pp 和 tp 都要相等
  （`peer_fetch_negotiation.py:738-748` 目前只比 `tp_rank` 与 `world_size`）。
  agent 查找（`peer_fetch_negotiation.py:335-338,451-458,1515-1518`）改用复合键。
  属主元组 `(engine, consumer_rank, gen)` 改成 `(engine, pp, tp, gen)`。
- **warm release quorum（硬约束 2 的典型例子）**：现在的逻辑见
  `nixl/base_scheduler.py:927-956`，rank 集合只有 `tp_rank`，阈值是 `expected_tp_size`
  （D 的 TP=4）。PP2 下第 0 段 4 个和第 1 段 4 个会折叠成 `{0,1,2,3}`，
  **任意 4 份上报就会放行**，可能在第 1 段还在拷贝时把块交出去。
  改为：worker 上报 `(pp, tp)`（`nixl/base_worker.py:3237-3284` 的 `worker_ranks`），
  阈值 = PP × TP（载荷新增 `expected_world_size`，旧字段留作兼容），
  调度器按复合 rank 去重。
- **安装行 / 导出 hold**：`collective_rpc("apply_peer_fetch_installs_now")`
  已经发给所有 worker（`core.py:604-630`）。每个 worker 在
  `apply_page_table_updates`（`peer_fetch_negotiation.py:1307-1371`）里只保留本段层序号对应的行；
  调度器侧按全局层视图生成（依赖 §4.2）。
- **换页环**：每个 P worker 一条环，调度器做并集（`nixl/base_scheduler.py:919-926`），
  语义上已经正确：任一段任一层被改写，块就要退哈希。只需在单测里覆盖两段同时上报的情况。
- **故障**：默认是故障 rank 单独退出。PP 下要确认另一段不会挂在 PP send/recv 上
  （执行器应能检测到 worker 死亡并关停引擎），必要时加超时。
  调试用的故障共识（`gpu_model_runner.py` 中基于 `get_tp_group().cpu_group` 的 all-reduce）
  扩展到 world group。
- **MPS**：每台主机一个 MPS daemon，P、D 两侧在该主机上的进程都能看到全部 8 张卡
  （`CUDA_VISIBLE_DEVICES=0..7` 加 `--device-ids`）。需要确认多机时 `--device-ids` 按主机本地生效。

**里程碑 M2**：Unified KV + 守恒池（不开 store），PP2 × TP2 单机。
`UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1` 下能正常启动，而故意交叉配对会被拒
（反例测试）；30 分钟 p32 压测 0 致命、0 故障、0 绑定超时；
warm release 日志显示每次收齐 4 个复合 rank；输出总变差与 PP1 Unified KV 相比在噪声内。

### 4.5 archive / restore（Phase 4a）

- **事务形状**：每个 archive/restore 事务按 `(pp, tp)` 各一份计划和事件，
  全部 PP × TP 份到齐才进入 prepare / commit。涉及：
  `_tp_size`（`archive_scheduler.py:132`）、计划数检查（`:1096`）、
  `_all_ranks`（`:1112`）、rank 范围检查（`:639-662`），以及
  `_restore_keys` / `_commit_export`（`:1405-1452`）。
  `ArchivePlan` 的线格式（`unified_kv/archive.py:75-86`）加 `pp_rank`。
- **计划分片**：D 侧只为本段层出 restore 页（`pull_worker.py:270-310` 现在遍历全部
  `restore_layers`）。P 调度器的 `_prepare_restore`（`archive_scheduler.py:1150-1207`）
  用全局层视图生成 homes/held，按 `layer → pp_rank` 分片后发给各段。
- **点对点**：archive 通知的 agent 查找（`archive_worker.py:241-270,339-341`）改用复合键。
  2026-10-25 加的重复 offer 去重（按内容摘要）按 `(pp, tp)` 分别进行。
- **生成内容导出 / 合成请求**（`archive_scheduler.py:480-618,1212-1337`）：同样分片。
- 最后去掉 `_unsupported` 里的 `pipeline_parallel_size`（`:236-245`）。

### 4.6 Mooncake store（Phase 4b）

- **按组计算必需命名空间**：`_init_lookup_key_prefixes`（`store/worker.py:1268-1305`）
  现在给每个组生成所有 `pp_rank` 的前缀，`lookup` 要求全部存在（`:1729-1737`），
  首块探测也一样（`_first_chunks_exist`，`:1745-1770`）。
  改为每个组只包含拥有该组层的 pp（来自 §4.2 的 `layer → pp_rank`）。
  这是硬阻塞：不改的话，PP 下 store 命中率为 0。
- **空组不写不读**：某个 worker 在某组没有层时，导出跳过该组的 put，加载跳过该组的 get；
  完成计数仍按 `world_size` 上报（每个 worker 都要上报"本次导出完成"，即使只写了部分组）。
- **层切分指纹进 key**：PP>1 时自动把切分指纹并入 `cache_prefix`（`store/data.py:150-205`）。
  否则 PP1 部署的 `pp_rank:0` 和 PP2 部署的 `pp_rank:0` 是同名 key 而字节不同，
  切分不同的 PP2 部署之间同理。PP=1 时 key 保持逐字节不变。
- **已经正确、不用改**：导出放钉按 `world_size` 收齐；`tp_rank:0` 归一（KV 头数为 1）；
  查找服务器在 rank 0；按步写的放钉同样按 `world_size`。
- **部署**：每台主机一份 Mooncake RDMA 配置（`local_hostname`、网卡列表）。

**里程碑 M3**：Unified KV + store，PP2 × TP2 单机。三个 smoke 全部通过：
- S1 字节核对：0 差异。
- 关闸门反例：错误页只出现在 C4A 层。
- 中间分叉：命中数等于期望值。

此外，两个 pp 命名空间下都要能查到 key；单机 AgentX p64 的总复用不比同规模 PP1 低 2 个点以上。

### 4.7 PP 批队列交互（贯穿 Phase 2–4）

PP=2 时调度器最多有两个批次同时在执行。需要逐项确认的位置：

- `_flush_pending_peer_fetch_installs`（`core.py:604-630,727-730`）在
  `update_from_output` 之后用 `collective_rpc` 推送。worker 会在当前步结束后才处理 RPC，
  要确认"安装行先于 D 第一次取页到达"在两个批次在途时仍然成立
  （安装行跟 handoff 同步、D 首个 decode 步等待闸门的现有机制）。
- `_offer_unified_kv_checkpoint_tails`（`scheduler.py:3395-3405`）在 `schedule()` 中、
  对应前向之前就发出。每个 worker 读之前等待本步计算完成的 CUDA 事件，
  每段按步序执行，理论上成立，需要单测加 smoke 覆盖。
- `defer_block_free`（`scheduler.py:163-185`）在 consumer 且
  `max_concurrent_batches>1` 时开启，要确认它和守恒池写回、restore 的块生命周期没有冲突。
- **Ray**：DAG 只收末段输出，第 0 段的 connector 元数据会丢，见硬约束 4。

### 4.8 性能相关（非阻塞）

- `flashmla.py:1892-1893` 在 PP>1 时关闭 fused split 后台发布，D 解码会走未融合路径。
  先保证正确性，M4 之后再评估是否放开。
- D 每个解码步都要跨机一次（第 0 段激活发往第 1 段），单请求 TPOT 必然上升，
  吞吐靠两个批次流水回收。M4 要报告 TPOT 与吞吐，与 PP1 对比。
- Pro 显存：每卡约 102 GiB 权重，0.9 利用率下只剩约 24 GiB。D 的 staging 区按 worker 计，
  不随层数减半；top-k 1024、128 行时约 9.6 GiB/卡。建议 `--max-num-seqs 64`
  或 `UNIFIED_KV_STAGING_PARTITIONS=4`，约 4.8 GiB。

### 4.9 Pro 的 MoE 内核：H20（SM90）上只能用 Marlin W4A16

**原理**：Pro 的专家权重是 MXFP4（E2M1，每 32 个元素共用一个 ue8m0 缩放），其余权重是 FP8。
H20 是 SM90（Hopper），没有原生 FP4 Tensor Core。能直接用 FP4 算的 DeepGEMM MXFP4
路径和 FlashInfer TRTLLM（MXFP8 激活）都要求 SM100。所以 H20 只能用 Marlin 内核。
它是 weight-only 量化（W4A16）：FP4 权重在寄存器里反量化成 BF16 再做 MMA，激活仍是 BF16。

**代码里的选择过程**：
- DeepSeek V4 的 MXFP4 后端选择（`fused_moe/oracle/mxfp4.py:563-629`）在 CUDA 上的
  自动优先级是 TRTLLM MXFP8 → DeepGEMM MXFP4 → Marlin → Batched Marlin
  （`:327-346`）。前两个在 SM90 上被设备能力检查过滤掉，自动结果是 Marlin
  （EP 的 batched 激活格式下是 Batched Marlin，`experts/marlin_moe.py:555,701,923`）。
- **显式的 `--moe-backend` 优先于自动选择**（`oracle/mxfp4.py:576-599`）。
  Flash 的 harness 带着 `--moe-backend triton`（`start_ukv_4p4d.sh:143`），
  它在 MXFP4 下映射到 OAI Triton 后端（`:281`）。该后端在 SM90 上设备检查能过，
  `triton_kernels` 也已随 `vllm/third_party` 打包，但它的两个实现都不接受 DeepSeek V4：
  - 模块化实现只支持 `SWIGLUOAI` 激活（`experts/gpt_oss_triton_kernels_moe.py:976-982`）。
    DeepSeek V4 用的是默认的 `SILU`，再按 `swiglu_limit` 截断（`nvidia/model.py:129-130,686`）。
  - 单体实现只支持 `Renormalize` 路由（`:1353-1361`）。
  所以 Pro 沿用 `--moe-backend triton` 会在启动时报"不支持"。
- `triton_unfused` 接受 `SILU`（`:1070-1077`），但因为 MTP 的 bug 被移出了自动列表
  （`oracle/mxfp4.py:340-342`），对 `swiglu_limit` 截断的支持也没有验证过，不作为备选。

**对部署的要求**：
- Pro 的启动参数去掉 `--moe-backend triton`（走自动选择），或者写明 `--moe-backend marlin`。
  `--linear-backend triton` 只影响非专家的 FP8 线性层，与 Flash 相同，可以保留。
- 去掉 Flash 用的 `--hf-overrides '{"expert_dtype":"fp8"}'`（`start_ukv_4p4d.sh:146`）。
  它会让加载器按 FP8 专家读权重，而 Pro 的 checkpoint 是 FP4，不会做转换。
- 启动日志里确认 MoE 后端是 `MARLIN` 或 `BATCHED_MARLIN`，并在 M5a 记录下来。

**对性能的预期（需要在 M5a 实测）**：
- P 的 prefill 受计算限制。MoE 改走 BF16 MMA，而 H20 的 BF16 稠密算力只有 FP8 的一半
  （约 148 对 296 TFLOPS），还要加上反量化开销。相比 Flash 用 FP8 专家的配置，
  P 的 MoE 吞吐上限会明显下降，TTFT 预算要重新估。
- D 的解码受显存带宽限制。FP4 权重（加缩放）的字节数约为 FP8 的一半，这对解码有利。
- 这两点都不影响 Unified KV 和 store 的正确性，但会改变 P、D 的负载比例，
  进而影响守恒池里 P 替 D 保管冷页时的显存压力，以及 p128 下能撑住的并发。

### 4.10 单机 8 卡跑半个 Pro（第二台机器到位前的做法）

**原理**：目标部署里每台机器只承载 Pro 的一半（PP 的一段）。单机 8 卡放不下整个 Pro
（checkpoint 806 GiB），但放得下"一段"。所以现在只加载前一半权重，即前 31 层，
正好等于目标部署的第 0 段。截断后的模型输出没有语义，但下面这些都和目标部署的一段相同：
每卡权重量、层形状（hidden 7168、128 个注意力头、q_lora 1536）、KV 组结构
（层 0、1 是 C128A；15 个 C4A 层、16 个 C128A 层）、`index_topk=1024`、FP4 专家走 Marlin。
因此它能在 PP=1 下验证"Pro 形状"带来的所有问题，不需要等 PP 代码完成。

**怎么做（2026-10-27 核实）**：
- checkpoint 正好一层一个 shard：shard 1 是 embedding；shard 2–62 是层 0–60；
  shard 63 是 `norm`、`head`、`hc_head_*`；shard 64 是 MTP。
- 建一个派生模型目录，**不复制、不改写权重**：
  - 软链 shard 1–32（embedding + 层 0–30）和 shard 63。
  - `config.json` 把 `num_hidden_layers` 改成 31，`compress_ratios` 截成前 31 项再加上原来最后
    一项（MTP 的 0），保持"层数 + MTP"的结构。
  - `model.safetensors.index.json` 只保留这 33 个 shard 里的条目。加载器只读 index 里出现的 shard
    （`weight_utils.py:582-600`）。
  - 其余非权重文件（tokenizer、`encoding/`、`generation_config.json`）软链过去。
  - 结果约 403 GiB，每个引擎 TP4 时每卡约 101 GiB，与 §4.8 估算的目标部署一致。
- **不要只用 `--hf-overrides '{"num_hidden_layers":31}'`**：加载器对不存在的层不跳过，
  非 PP 缺失的参数会直接 `params_dict[name]`（`nvidia/model.py:1167-1223`），
  读到层 31 的第一个张量就会 `KeyError`。
- 部署：P 用 GPU 0–3、D 用 GPU 4–7，各 TP4 + EP，PP=1。其余参数沿用 Flash 的 4P4D harness，
  但按 §4.9 改 MoE 后端（Marlin）、去掉 `expert_dtype: fp8` 覆盖，按 §4.8 设置 staging 参数。

**能验证什么**：
- Pro 形状下 Unified KV + store 的功能和正确性。S1 字节核对、关闸门反例、中间分叉命中
  都只比较 KV 字节和命中位置，与模型输出有没有语义无关。
- 配置之间的相对精度：同一个半模型下，Unified KV 与原生 PD 比、store 命中与重算比，
  看前 5 候选的总变差。
- 每卡显存余量、staging 定容、P 的 KV 容量与能撑住的并发，这些都和目标部署的一段相当。
- 单段的 prefill / decode 耗时，以及 Marlin MoE 的实际性能。完整模型约为两段之和加跨机传输。

**不能验证什么**：模型输出质量（绝对精度）；PP 本身（这里 PP=1）；跨机行为。

**要注意**：
- 输出是乱码，EOS 出现的时机不可控。压测要用固定输出长度（`ignore_eos` + `max_tokens`），
  否则负载形状和真实情况不同。
- 推理 / 工具解析器（`--reasoning-parser deepseek_v4`）面对乱码可能行为异常，
  影响"聊天 / 工具模式把回答写进 store"这条路径。回答导出相关的验证留到完整模型（M5b）。
- 多轮负载要确认下一轮的历史来自数据集，而不是模型上一轮的输出，否则复用模式会变。
- 可选：同一个半模型也能当作 PP 的 Pro 形状测试模型。每个引擎 PP2 × TP2（4 卡），
  每卡权重仍约 101 GiB。在 Flash 跑通 M1–M3 之后，可以用它把 M3 复测一遍。

### 4.11 不做的事

异构 PP（P、D 的 PP 不同）；Ray 执行器；跨机 peer fetch / 写回；
PP + C4A 置换（`c4a_permutation.py:72-73` 已强制关闭，保持）；
PP + DCP/PCP；投机解码 / MTP 推理。

---

## 5. 实现任务

| 阶段 | 任务 | 主要文件 | 规模 |
|---|---|---|---|
| 0 | 总闸守卫；对称性 / 执行器校验；`UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP`；单机 PP2 × TP2 启动脚本（P 用 `--pipeline-parallel-size 2 --tensor-parallel-size 2 --device-ids 0,1,2,3`，D 用 4–7） | `unified_kv/config.py`，`peer_fetch.py`，`pd_dsv4_run/` 下新脚本 | S |
| 1 | 调度器全局层视图 + `layer → pp_rank`；worker 侧空组容忍；审计调度器层名使用点 | `kv_cache_utils.py`，`unified_kv/policy.py`，`v1/engine/core.py` | M |
| 2 | NIXL PP 握手移植 + 按段配对 + 切分指纹 + `pp_size` 进 params | `nixl/connector.py`，`base_scheduler.py`，`base_worker.py`，`pull_scheduler.py`，`metadata.py`，`kv_connector/utils.py` | L |
| 2 | **M1** 验收 | — | — |
| 3 | peer fetch / 属主 / warm release / 安装行 / 故障按 `(pp, tp)` | `peer_fetch_negotiation.py`，`nixl/base_scheduler.py`，`nixl/base_worker.py`，`pull_worker.py`，`warm_metadata.py`，`gpu_model_runner.py` | L |
| 3 | **M2** 验收 | — | — |
| 4a | archive/restore 按 `(pp, tp)` 分片与收齐；去掉 PP 拒绝 | `archive_scheduler.py`，`archive_worker.py`，`unified_kv/archive.py`，`pull_worker.py` | L |
| 4b | store 按组必需命名空间；空组跳过；切分指纹进 key | `store/worker.py`，`store/data.py` | M |
| 4 | **M3** 验收 | — | — |
| P（与 0–4 并行） | 半模型 Pro 派生目录（§4.10）；单机 4P4D（各 TP4，PP=1）启动脚本；**M5a** | `pd_dsv4_run/` 下新脚本 | S |
| 5 | 双机：Flash PP2 × TP4（**M4**），随后完整 Pro PP2 × TP4（**M5b**） | 部署脚本 | M |

建议每个阶段单独成一个提交，阶段内先写单测再改代码。

---

## 6. 测试

### 6.1 新增单测（CPU 为主，用伪造的 `(pp, tp)` rank）

1. 握手：监听按 `(pp, tp)` 返回正确 payload；D(k,i) 只请求 `pp=k`；元数据缺段时报错。
2. 对称性校验：PP 不同、TP 不同、切分不同、Ray 执行器，各自 fail closed。
3. 调度器全局层视图：两段投影后，调度器配置每组的层名等于并集；`layer → pp_rank` 正确；
   policy map 覆盖全部层。
4. warm release：8 个复合 rank 中只到 4 个时（同段或跨段混合）不放行，到齐 8 个才放行；
   **用 PP1 时的旧折叠行为写一个反例**，证明新逻辑能拦住。
5. 属主绑定：pp 不匹配被拒。
6. 安装行按段过滤：worker 只装本段层序号的行。
7. archive：计划和事件按 `(pp, tp)` 收齐；只到一段时不提交；restore 页只含本段层。
8. store：必需命名空间按组计算；只属于一段的组不要求另一段的 key；空组不 put；
   切分指纹改变后 key 改变，PP=1 时 key 与改动前逐字节相同。
9. 聚合：某段 block 列表为空时，`finished_sending` 仍按 `world_size` 收齐。
10. 调试 host identity：开启后跨段配对被 boot id 校验拒绝。

### 6.2 回归基线

2026-10-26 在以下集合上跑出 2231 passed / 44 failed：
`tests/v1/unified_kv`、`tests/v1/kv_connector/unit/test_mooncake_store_export.py`、
`tests/v1/kv_connector/unit/test_nixl_unified_kv_batching.py`、
`tests/v1/core/test_prefix_caching.py`、`tests/v1/core/test_kv_cache_utils.py`。
失败集合保存在 `pd_dsv4_run/pp_regression_baseline_20261026.txt`。
每个阶段结束后跑同一集合，失败集合必须与基线完全一致（新增单测除外）：

```bash
UNIFIED_KV_CONSERVE_POOL=0 .venv/bin/python -m pytest \
  tests/v1/unified_kv tests/v1/kv_connector/unit/test_mooncake_store_export.py \
  tests/v1/kv_connector/unit/test_nixl_unified_kv_batching.py \
  tests/v1/core/test_prefix_caching.py tests/v1/core/test_kv_cache_utils.py \
  -q -p no:cacheprovider -m "not slow_test" 2>&1 | tee /tmp/pp_reg.log
grep -E "^(FAILED|ERROR) tests/" /tmp/pp_reg.log | sed 's/ - .*//' | sort -u \
  | diff - pd_dsv4_run/pp_regression_baseline_20261026.txt
```

---

## 7. 端到端验证

### 7.1 单机（M1–M3，Flash，P 与 D 各 PP2 × TP2）

- 以 `/dockerdata/agentx_repro/scripts/start_ukv_4p4d.sh` 为模板新增 PP 版本：
  P 用 `--pipeline-parallel-size 2 --tensor-parallel-size 2 --device-ids 0,1,2,3`，
  D 用 `--device-ids 4,5,6,7`，其余参数不变。
  Flash FP8 每卡权重约 72 GB，放得下。
- 每个里程碑都同时跑 `UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1`，并加一次故意交叉配对的反例。
- smoke 沿用 `pd_dsv4_run/mooncake_store_20261019/queue_ck.sh`
  （中间分叉驱动 `midfork_driver.py`）与 S1 字节核对。
- 精度：与 PP1 同部署比较前 5 候选的总变差。

### 7.2 单机半模型 Pro（M5a，现在就做，不依赖 PP）

按 §4.10 建派生目录，P 用 GPU 0–3、D 用 GPU 4–7，各 TP4 + EP，PP=1。分三步，
每一步通过后再进下一步：
1. 不开 Unified KV 的原生 PD。按 §4.9 改启动参数，确认启动日志里 MoE 后端是 Marlin；
   记录每卡显存余量、TTFT、prefill 吞吐、TPOT（都是"一段"的数字）。
2. 打开 Unified KV 守恒池（不开 store）。按 §4.8 设置 staging 参数，
   跑 M2 的稳定性检查（30 分钟压测 0 致命 / 0 故障 / 0 绑定超时）。
   相对精度：与第 1 步比较前 5 候选的总变差。
3. 打开 store，跑 S1 字节核对、关闸门反例、中间分叉三个 smoke。
   再跑一次固定输出长度的 AgentX 压测，记录复用、吞吐与 P 的 KV 占用。

### 7.3 双机（M4 Flash，M5b 完整 Pro，P 与 D 各 PP2 × TP4）

- 启动：每个引擎在两台主机上按多机 mp 方式启动（`--nnodes 2 --node-rank k
  --master-addr <A>`，P 与 D 用不同的 `--master-port`，非 0 节点按 vLLM 多机 mp 规则启动）。
  P 用 `--device-ids 0,1,2,3`，D 用 `4,5,6,7`。
  两台主机都设 `CUDA_VISIBLE_DEVICES=0..7`、都起 MPS daemon、
  `PYTHONHASHSEED` 一致、各有一份 Mooncake RDMA 配置；
  `VLLM_NIXL_SIDE_CHANNEL_HOST` 设为 A 的 IP。
- M4：重复 M3 的 smoke 加 AgentX p128（30 分钟窗口，两次）。报告总复用、TTFT、TPOT、吞吐，
  与单机 4P4D PP1 对比。
- M5b（完整 Pro）：按 M5a 的三步重做一遍，换成完整 checkpoint 和 PP2 × TP4。
  只有完整模型输出有语义，所以这一步要补上 M5a 做不了的两项：绝对精度检查，
  以及聊天 / 工具模式下把回答写进 store 的路径。

### 7.4 验收标准

| 里程碑 | 必须满足 |
|---|---|
| M1 | 启动成功；总变差在噪声内；块只在 8 个 worker 上报后释放 |
| M2 | 0 致命 / 0 故障 / 0 绑定超时（30 分钟 p32）；交叉配对反例被拒；warm release 每次收齐 4 个复合 rank |
| M3 | S1 0 差异；关闸门反例的错误只出现在 C4A 层；中间分叉命中等于期望；p64 复用不比 PP1 低 2 个点以上 |
| M4 | M3 各项在双机下通过；AgentX p128 0 致命；复用与单机 PP1 差距在 2 个点内（噪声 ≥ 2 个点，需跑两次） |
| M5a | 单机半模型 Pro 三步依次通过：Marlin 原生 PD 能启动；Unified KV 守恒池 30 分钟 0 致命 / 0 故障，与原生 PD 的总变差在 A/A 噪声内；store 的三个 smoke 通过。每卡显存余量、staging 参数、TTFT、prefill 吞吐与 TPOT 写入记录 |
| M5b | 双机完整 Pro 重复 M5a 的三步并通过；另外绝对精度正常，回答写入 store 的路径工作正常 |

---

## 8. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 本树 NIXL 与上游分叉很大，cherry-pick 冲突多 | 只手工移植寻址逻辑；PP=1 路径逐字节不变，由 §6.2 回归保证 |
| 某处 quorum 仍按 `tp_rank` 折叠，静默放行（store 无作废通道，错误不可逆） | 硬约束 2；全仓搜 `tp_rank`、`world_size`、`tensor_parallel_size`、`expected_tp_size`、`range(self._tp_size)` 逐个过；§6.1 第 4、7 条反例单测 |
| 两个批次在途时，安装行或按步写的时序出问题 | §4.7 逐项单测；M2/M3 压测时打开 `UNIFIED_KV_DRAIN_DEBUG` 抽查 |
| 一段故障时另一段挂在 PP 通信上 | M2 做一次故障注入（`UKV_INJECT_*`），确认引擎在有限时间内退出 |
| 不同切分的部署共用一个 store | 切分指纹进 key（§4.6） |
| Pro 显存余量小 | §4.8 的参数；P 的 KV 池小会让本地前缀缓存变小，store 的作用更大 |
| D 跨机解码导致 TPOT 上升 | M4 如实报告；必要时评估 fused split 在 PP 下放开（§4.8） |
| H20 没有 FP4 Tensor Core，Pro 的 MoE 只能走 Marlin W4A16，prefill 以 BF16 算力执行 | §4.9；M5a 第一步单独测 TTFT 与 prefill 吞吐；Pro 不能照搬 Flash 的 `--moe-backend triton` |
| 没有第二台机器 | M1–M3 用 Flash 在单机完成；Pro 形状的问题在单机半模型上验证（M5a，§4.10）；M4 前确认双机与 RDMA 网络就绪 |
| 半模型输出无语义，结论被误读 | 只看与语义无关的指标（字节核对、命中位置、配置之间的相对总变差、显存、耗时）；压测固定输出长度；绝对精度和回答导出留给 M5b |

---

## 9. 回滚

全部改动只在 PP>1 时生效。PP=1 时握手键控退化为 `(0, tp)`；
store 的 key 不加指纹；quorum 的 PP × TP 等于 TP。
任何阶段出问题，都可以只回退该阶段的提交，并让 Phase 0 的总闸重新拒绝 PP。

---

## 10. 交付物与记录

- 每个阶段一个提交（按 AGENTS.md 要求人工逐行 review，提交信息带 AI 协助说明）。
- 单机、双机启动脚本，以及 smoke / AgentX 结果目录。
- 在 `PLAN_mooncake_store_unified_kv.md` 新增一节，记录各里程碑数据与遇到的问题。
- 执行过的命令按惯例记进仓库根目录 `history_command`。

---

## 附录 A：关键代码位置（写作时的工作区）

| 主题 | 位置 |
|---|---|
| 基类拒绝 PP 握手 | `vllm/distributed/kv_transfer/kv_connector/v1/base.py:902-917` |
| worker 上报 `(pp, tp)` 元数据 | `vllm/v1/worker/gpu_worker.py:718-729` |
| 引擎合并元数据 / 批队列 | `vllm/v1/engine/core.py:205-236` |
| 安装行即时推送 | `vllm/v1/engine/core.py:604-630,727-730` |
| 输出 rank / 聚合器 | `vllm/v1/executor/multiproc_executor.py:495-509`；`kv_connector/utils.py:54-63` |
| 调度器 KV 配置取自 worker 0 | `vllm/v1/core/kv_cache_utils.py:2157-2176` |
| 按 worker 投影 | `vllm/v1/core/kv_cache_utils.py:2374-2413` |
| Unified KV 策略表 | `vllm/v1/unified_kv/policy.py:315-335` |
| NIXL 监听 / 握手 | `nixl/base_scheduler.py:108-112,350-425`；`nixl/base_worker.py:389-405,611-700` |
| handoff 参数 | `nixl/pull_scheduler.py:380-393` |
| D 通知计数 | `nixl/pull_worker.py:930-934` |
| warm release quorum | `nixl/base_scheduler.py:927-956` |
| C4A 置换摘要（PP 下禁用） | `nixl/base_scheduler.py:734-737`；`unified_kv/c4a_permutation.py:72-73` |
| 属主绑定身份校验 | `nixl/peer_fetch_negotiation.py:734-748` |
| 层序号（按 worker） | `nixl/peer_fetch_negotiation.py:1288-1289` |
| 同机校验 | `vllm/v1/unified_kv/peer_fetch.py:198-206,1840-1852` |
| archive PP 拒绝 / TP 计数 | `nixl/archive_scheduler.py:132,236-245,1096,1112` |
| store key 前缀 | `mooncake/store/data.py:186-205` |
| store 放钉 quorum | `mooncake/store/scheduler.py:177,560-575` |
| store 查找命名空间 / 存在判定 | `mooncake/store/worker.py:1268-1305,1729-1737` |
| store 按组层切片 | `mooncake/store/worker.py:1444-1491` |
| fused split 在 PP 下关闭 | `vllm/models/deepseek_v4/nvidia/flashmla.py:1892-1893` |
| 扩展上限 | `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu:76,91,124` |

## 附录 B：上游参照（`/dockerdata/agentx_repro/vllm-upstream`）

- 提交 `7802c20c4e`：[KVConnector][NIXL] Support pipeline-parallel prefill in push mode (#45880)。
- 可移植：`nixl/connector.py:214-225`，`nixl/base_scheduler.py:299-383`，
  `nixl/base_worker.py:972-1130`（握手循环与 `(pp, tp)` agent 表），
  `nixl/metadata.py:213-296`，`nixl/pull_scheduler.py:288`。
- 不移植：`nixl/base_worker.py:755-776`（PP 拒绝条件，针对 push / PP→PP1），
  `nixl/base_worker.py:2194-2222`（PP→PP1 region 偏移）。
