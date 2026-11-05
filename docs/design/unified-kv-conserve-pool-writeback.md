# Unified KV 守恒池与 Writeback(conserve pool / writeback)

> 本文档描述 `UNIFIED_KV_CONSERVE_POOL=1` 开启的 **P/D 守恒池** 模式:动机、整体框架、实现细节、验证数据与全部相关参数。设计原始出处为 `.sisyphus/plans/unfied-kv-pd-handoff-warm-page-decode-d-pure-bonbon.md`(§编号在本文中直接引用)。

---

## 1. 动机

### 1.1 问题:Unified KV 省的是 D 侧显存,不是总显存

Unified KV 的部分驻留让 decode 侧只持有 warm 页,但 **prefill 侧在整个 decode 期间仍然持有该请求的全量 prompt KV**。原因是 P/D Pull 在 demand fetch 开启时抑制了普通的完成通知(`pull_worker._read_blocks_for_req` 不发 `finished_sending`),producer 的租约(lease)在整个 decode 期间保持,物理块不释放:

```text
聚合 prompt 驻留 = P 侧 N 页 + D 侧 W 个 warm 页
```

于是 D 侧驻留比例不是免费的放置旋钮:**每多驻留一页,系统总占用就多一页**。在 8 卡(4P+4D)部署中,P 侧池容量直接决定可同时服务的请求数——P 不释放,P 侧就成为容量墙。

### 1.2 目标:把 P 和 D 当成一个分布式 prompt-KV 池

守恒池不变量(per conserved layer,不是全局求和):

```text
owner(page) ∈ {P, D}            # 每个 prompt 逻辑页恰好有一个属主
P-owned prompt pages + D-owned prompt pages == prompt pages
```

两个所有权转移操作:

1. **Warm handoff**:D 读完 warm 页后,P 把这些行标记为 D 所有,然后**释放物理块**——P 侧可准入块数精确增加 warm 数量。
2. **Decode 替换(swap)**:D 要取 P 页 X 并驱逐 D 页 Y 时,P 把 Y **写回(writeback)到 X 原来的 P 块**,再原子发布行交换。这是一次交换而非拷贝,稳态所有权不变。

```text
交换前: P owns X @ B_P ; D owns Y @ B_D
交换后: P owns Y @ B_P ; D owns X @ B_D
```

### 1.3 收益的准确口径

vLLM 预分配 KV slab,所以 **`nvidia-smi` 的分配量不会下降**;可测收益是 **P 侧更多的空闲/可准入块** 与 **D 侧在超订下的鲁棒性**:

- P 侧容量(结构估算,e2e 请求长度 ~10.7–11.8k token):不开守恒约 60 个完整 prompt;开启后约 75–77(handoff 时释放 ~19% warm 页)。
- D 侧:超订时不开守恒会 LRU 抖动崩溃(见 §5.4),开启后平滑排队、零故障。

### 1.4 范围(非目标)

- 仅同机 CUDA IPC;**没有 NIXL writeback 回退**。
- P/D TP 数必须相等;producer 前缀缓存与守恒不兼容(启动 fail-closed)。
- 一个 `prefill_request_id` 生命周期内只属一个 consumer 引擎;不支持多 consumer、不支持 READY 后 host 死亡的行表重建/迁移。
- 守恒不变量只覆盖 **prompt 页**;decode 增长页只在 D 侧产生,不回写(见 §3.6 的边界保护)。

---

## 2. 整体实现框架

### 2.1 行字母表:producer 行表是所有权的权威令牌

producer peer-fetch 引擎为每个已安装请求维护 **逐层行表**,取值三态:

```text
row[layer_index, logical_page] >= 0   P 在该 P 物理块上拥有此页
row[layer_index, logical_page] == -1  未安装/无效
row[layer_index, logical_page] == -2  UKV_ROW_OWNED_BY_DECODE(D 所有)
```

对 -2 行发起 fetch 是**协议错误**(fault 13),不是普通的远端 miss。D 侧 block table 沿用现有表示:`>=0` 本地块,`-1` 远端/未驻留。

为什么必须逐层:非默认 CSA 页大小使每个 C4A 层一个命名空间;warm 集合逐层不同、LRU 替换逐层不同,第一次 swap 后同一逻辑页在不同层的 P 物理块就开始分叉。因此所有 fetch / warm release / 校验 / swap 都以四元组键控:

```text
(prefill_request_id, request_generation, layer_index, logical_page)
```

其中 `prefill_request_id` 是 producer 调度器单调分配、永不复用的 64 位 id(主判别依据);`request_generation` 是佐证性断言(它被抢占重启复用,不能单独做身份判别)。

### 2.2 所有权状态机

```text
P_OWNED(layer, X, B_P)          D_OWNED(layer, Y, B_D)
        │  D 计划 swap:fetch X、驱逐 Y
        ▼
PENDING_SWAP_PREPARED  (X 仍 P 所有;Y 经 scratch 页仍 D 所有,尽管 B_D 已被覆盖)
        │  P 完成写回并发布行交换
        ▼
PENDING_SWAP_P_COMMITTED (P owns Y@B_P,D owns X@B_D,但 D 尚未提交控制面)
        │  D 在层复用边界前提交 LRU + patch block table
        ▼
P_OWNED(layer, Y, B_P)          D_OWNED(layer, X, B_D)
```

staging 与 scratch 是**有界传输存储**,单独记账:

```text
owned_prompt_pages == N
transport_pages <= staging_capacity + writeback_scratch_capacity
```

### 2.3 部件总览

```text
┌─ Producer (P, prefill 角色) ─────────────────────────────┐
│ 持久内核(1 个 grid = 4 fetch CTA + 1 保留 writeback 尾 CTA)│
│  ・fetch CTA:按计划把 P 页 TMA 拷到 D staging              │
│  ・writeback CTA:消费描述符环,校验→拷贝→行交换→完成发布    │
│ 行元数据 arena(按 num_layers × max_pages 分块,64MiB 帽)   │
│ Host:安装/绑定/warm 标记/拆除(request 粒度,走 MPS pipe)   │
└───────────────────────────────────────────────────────────┘
        ▲ fetch 计划(CSR)          ▲ writeback 描述符环(8 槽 × 32 条目)
        │ staging 页数据            │ scratch 页数据(victim 载荷)
┌─ Consumer (D, decode 角色) ───────────────────────────────┐
│ flashmla._forward_decode(每层每步):                        │
│  miss detect → submit fetch → local pass → wait → remote  │
│  pass → merge → drain_pending_remaps(层复用边界)          │
│ WorkerKVLRU:sync/touch/plan/commit(选 victim)            │
│ PendingRemapCoordinator:scratch/描述符预留→victim 捕获→    │
│  发布→完成退休→commit+patch(守恒下在 decode 主线程执行)   │
└───────────────────────────────────────────────────────────┘
```

### 2.4 平台约束决定的内核组织

本机 H20(驱动 535.161.08,CUDA 12.3)上,**两个不同入口函数的常驻内核会同住驱动**(之后提交的任何操作永不完成;已用独立 .cu 复现)。因此 writeback worker 不是计划的"第二个常驻内核",而是**同一个持久 fetch 内核的保留尾 CTA**:gridDim = fetch CTA 数 + 1(默认 3 + 1,`UNIFIED_KV_PERSISTENT_CTAS` 可改 fetch CTA 数),尾 CTA 永不参加 fetch 轮次,grid barrier 只数 fetch CTA(`num_ctas = gridDim.x - 1`)。

---

## 3. 实现细节

### 3.1 Warm handoff:ownership 先发布,物理块后释放

每个请求、每个 producer rank:

```text
1. P 把请求绑定到配对 consumer,把全部参与层行安装进属主 peer-fetch host;
2. D 完成静态 warm 集合的全部 NIXL READ;
3. D 发 UKV_WARM_DONE(prefill_request_id、generation/epoch、consumer 身份、
   期望 TP consumer 数);
4. P 校验属主绑定并等齐全部 D rank(count-to-num_workers);
5. P host 把每个 (layer, warm page) 行标记 UKV_ROW_OWNED_BY_DECODE 并同步 ACK;
6. 仅此后 P worker 上报聚合释放元数据(kv_connector_worker_meta 通道);
7. P 调度器 scatter-release 对应 KVCacheBlock
   (KVCacheManager.release_unified_kv_pages)。
```

承加载序:**行所有权发布必须先于物理块回到分配器**——否则迟到的 fetch 会沿旧行读进已被其他请求复用的块。warm 完成通知幂等(重复/乱序不得二次释放);producer 在 release ACK 前一直持有 handoff 的逐层 warm 集合(不从短时候选元数据重建)。warm 标记命令有独立短超时(`UNIFIED_KV_WARM_RELEASE_TIMEOUT_MS`,默认 5000ms),不继承 MPS pipe 300s 轮询。

### 3.2 稳态 swap 协议(每个 remap)

前置:**reserve-before-overwrite**——没有预留到 scratch 页 + 描述符容量的 remap 直接转 transient 回退(本轮 X 从 staging 服务,B_D 仍是 Y,LRU/块表不动,不产生 writeback)。环饱和只损失一次准入机会,绝不产生过期映射。

```text
1. D 发布 fetch(X),fetch 序号 F;
2. P 把 X 从 B_P 拷到 D staging,发布 fetch_completion_seq >= F;
3. attention 消费完 staging 后,D 在工作流上先拷 B_D(Y) -> scratch S;
4. 同一流再拷 staging(X) -> B_D;                  (victim 捕获先于覆盖)
5. D 发布 writeback 描述符:
     writeback_seq W, required_fetch_seq F, prefill_request_id,
     request_generation, layer_index, victim Y, incoming X, scratch S;
6. P writeback CTA 等待 fetch_completion_seq >= F;  (fetch 先于覆盖)
7. P 校验(见 §3.3 六个校验点);
8. P 把 scratch(S/Y) 拷进 packed[B_P];            (载荷先于行发布)
9. __threadfence_system();
10. per-request/layer seqlock 下发布两行转移:
    row_epoch 奇 → row[layer,Y]=B_P、row[layer,X]=-2 → fence → row_epoch 偶;
11. P 发布 writeback 完成 W;
12. 同层下次使用前,D 观测到 W → commit LRU、patch D 块表、释放 S。
    (writeback 完成先于 D 提交)
```

两个关键设计点:

- **描述符不携带 B_P**:P 从 `row[layer, X]` 的校验后旧值推导目的块,D 无法编造或重放一个过期物理地址。
- **fetch 读行只在 epoch 稳定且为偶时接受**(acquire 读前后各一次),使两行交换对并发 fetch 不可撕裂;fetch 侧对奇 epoch 的有界自旋(`UKV_ROW_SWAP_WAIT_NS`≈100ms)独立于未知 id 重试预算,超时报 fault 17(可与"请求不存在"区分)。

### 3.3 Producer 校验点与故障标签

writeback CTA 在写字节之前完成全部校验;失败即 fault 15(`UKV_FAULT_WRITEBACK_VALIDATION`),`fault_detail` 高 4 位打包校验点 id(`(case << 28) | (value & 0x0FFFFFFF)`):

| case | 校验 |
| --- | --- |
| 1 | 请求槽位未知/已退役 |
| 2 | request_generation 不匹配 |
| 3 | 层/页/目的地边界(victim ≥ prompt 页数等) |
| 4 | 所有权:`row[layer,X] >= 0` 且 `row[layer,Y] == -2` |
| 5 | 目的块越出打包区 |
| 6 | 行 epoch 不稳定/重试耗尽 |

### 3.4 写回传输容量模型

描述符容量与 scratch 容量分离,启动校验 `entries_per_desc <= scratch_pages`:

```text
UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS   = 24    # 环记录数(每 CSA 层一槽)
UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC   = 300   # 每条目一个 remap(≤ 512)
UNIFIED_KV_WRITEBACK_SCRATCH_PAGES      = 7200  # victim 载荷槽(槽数 × 条目)
```

每描述符条目的编译期上限是 `UKV_WRITEBACK_MAX_ENTRIES = 512`(`csrc/unified_kv_writeback.cuh`),描述符 16512 B;两个扩展都内嵌该布局,改动后必须一起重编(`bind_ledger` 以描述符区精确字节数校验)。P 侧单个 writeback CTA 按 32 条一个窗口处理条目(warp 0 并行校验、全 CTA 拷贝、warp 0 并行发布);实测每个描述符约 14 µs 固定开销,加每条约 1.1 µs(拷贝跨链路读 scratch,约 9 GB/s,占约 3/4),条目数直接计入 decode 的层间等待。写回进行中并发的 fetch 轮不受影响。

一个描述符可装同一层/同一 fetch 序号下的多个 remap;一个大层批可用多个描述符。worker 每轮最多准入"当前可预留"的 remap 数,其余转 transient。内存占用 = `scratch_pages × destination_slot_bytes + 描述符/控制字节`,按**在途 remap 数**而不是层数配置。槽位存活在 host 侧记账(`_writeback_inflight`),只有观察到完成后才回环——预留无需设备读回。

描述符发布以 system-scope release 写 `ready`,P 侧 acquire 读;完成发布与 D 轮询同理(peer 映射内存上 device-scope 序不够)。P 侧空闲轮询由 warp 0 一次性 relaxed 读全部槽的 `ready`,只对命中的槽做 acquire 读,两次空闲轮询之间睡 8 µs:描述符在 D 侧显存,每个在飞的跨链路轮询都会拖慢与之重叠的 fetch 轮(原先全部线程逐槽 acquire 轮询时每轮约多 2 µs)。

### 3.5 行元数据 arena(容量墙教训)

朴素 `request_slots × max_pages × num_layers` 静态分配不可行;实现为**子进程持有的设备行 arena/空闲链**:每个已安装请求按 `[num_peer_fetch_layers, request_logical_pages]` 分块,安装时分配、quiesce 后释放,字节帽 `UNIFIED_KV_ROW_METADATA_MAX_BYTES`(默认按请求表槽数整份分配,256K 上下文约 168MiB;原先固定 64MiB 在 256K 下只能装 97 个请求;0=不封顶的 legacy),超限在所有权转移**之前** fail-closed。发布顺序:行内容/指针/层数/页数写完并 fence 后,槽位 id 才以 release 发布(内核不得对已可见 id 解引用未发布指针)。

`max_pages_per_request` 由注册载荷按模型推导(`cdiv(max_model_len, block_size)`)而非内核常量 8192——后者曾把 64MiB arena 限制在 48 个并发请求(第 49 个 handoff 即崩),修正后约 1560 个块。

### 3.6 D 侧控制面:LRU、协调器与层复用边界

- **WorkerKVLRU**(C++ 扩展,Python 参考实现等价):`plan()` 产出 (victim Y, incoming X, 复用块 B_D);victim 候选排除 selected/protected/pinned/在途事务页,且**排除 ≥ prompt_logical_pages 的 decode 增长页**——P 的行表只覆盖 prompt 页,驱逐 decode 页永远无法写回(fault 15 的根因修复;prompt_lens 传入前必须换算成压缩 token 单位)。
- **PendingRemapCoordinator**(`replacement.py`):拥有"载荷搬移"与"逻辑发布"之间的排序边界。`reserve_and_overwrite` 在覆盖前捕获 victim;描述符 (slot, writeback_seq) 注册到共享协调器(任何层的 drain 可退休任何层的完成);`complete()` 在 P 提交后执行 commit 回调(patch 块表 + LRU commit)。
- **层复用边界**:同层再次规划/执行前,先非阻塞 poll;仍有 pending 则做**一次有界等待**(`UNIFIED_KV_WRITEBACK_DRAIN_TIMEOUT_MS`,默认 2000ms),超时是终止性故障(fault 1001)而非继续用旧映射。稳态下等待时长应为零,`bounded_wait_count/time_ns` 有独立指标。
- **已离场请求的 patch 丢弃**:请求在 writeback 在飞时结束是合法状态;完成退休时若请求已离开输入批次,持久块表 patch 必须丢弃(该 batch 行可能已属于另一个请求),仅更新死请求的 Python 镜像(`patch_block_table_entries` no-op)。
- **API 拒绝请求的清理通知**:`abort_immediately` 的合成请求携带的是服务层 body id 而非引擎 id,on_new_request 的 ownership 校验对其跳过(它永不运行;远端释放只依赖 params 内的远端 id)。

### 3.7 故障语义

以"D 是否已覆盖 victim"分界:

| 阶段 | 故障处理 |
| --- | --- |
| 覆盖前(fetch 失败/预留失败/staging 缺数) | B_D/Y 完好;remap 丢弃或转 transient,继续服务 |
| 覆盖后 | Y 只存在于 scratch;任何 writeback 故障是**终止性**的,走协调的 TP 一致性故障通道整组中止,绝不带旧映射继续;scratch 保留到协调 abort 完成 |

故障码(只增不改序):13 `ROW_OWNED_BY_DECODE`、14 `WRITEBACK_DESCRIPTOR`、15 `WRITEBACK_VALIDATION`(带 case 标签)、16 `WRITEBACK_LOCK`、17 `ROW_SWAP_TIMEOUT`、1001 `HOST_WRITEBACK_DRAIN_TIMEOUT`(host 侧有界等待超时)。decode 侧 fault 经 forward-context 键延迟到全 TP 组统一步点一起抛出,避免 NCCL 死锁。

### 3.8 Host 参与规则(验收 #9)

允许(request 粒度、带外):区域导出/配对、属主绑定、行表安装/移除、warm 行发布、故障/指标读出、拆除。禁止:每个 writeback 条目一次 MPS pipe 命令、每层一次同步父子请求、decode 主线程发布描述符时的 RPC。**当前偏差(D10)**:守恒下 admission pipeline 被禁用,描述符发布/drain 在 decode 主线程执行——这是每步固定开销的一部分,列为后续优化项。

### 3.9 当前实现与计划的偏差(有意)

- writeback 拷贝是 byte-per-thread,未用 TMA/向量化(纯性能项);
- Phase 2(shadow writeback 验证缓冲)跳过,直接以 Phase 3 活交换 + 内核测试验证;
- scratch 页不作为第三种 attention 可见位置(因此层复用边界必须等待);
- 守恒下无异步 admission worker(D10)。

### 3.10 handoff 导出与绑定闸门(`UNIFIED_KV_STORE_EXPORT_AT_HANDOFF`)

外部 store(Mooncake)按前缀内容哈希建 key,与物理块无关,所以 prompt KV 在 prefill 结束时就可以导出;唯一的风险是导出从物理块异步读取,而 §3.2 的 swap 会把另一个逻辑页写回同一个 P 块(冷 CSA 页是唯一的写回落点)。store 没有作废通道,读到被换过的块就是永久的错误命中。

D 在拿到 P 的 `OWNER_BOUND` 之前不会发布 fetch,没有 fetch 就没有 swap,也就没有写回。闸门利用这一点:

```text
P _free_request(handoff 构造完、页表入队):钉住完整 prompt,导出排队,
  同一次 eager 推送把 hold(prefill_request_id → request_id)和页表一起发到每个 P rank
P 每个 rank:闸门 EXPECTED → Mooncake 发送线程开始读 → IN_FLIGHT → 读完(成功或失败) → RELEASED
D 每步重发 OWNER_BIND;P 在 _handle_owner_bind 中对未放行的请求不写 _request_owners、不装行、不确认
```

**不变量:闸门在本 rank 的这次写入读完之前绝不放行。** 只有 `EXPECTED`(写入尚未开始)有超时保险丝(`UNIFIED_KV_STORE_EXPORT_GATE_EXPECT_TIMEOUT_S`,默认 60 s,必须小于 D 的 300 s 绑定期限);超时放行之后,这次写入拒绝启动(`start()` 返回 False),导出记为失败,finalize 时回退到完整导出。`IN_FLIGHT` 超过 30 s 只打 error 日志,不放行。每个 rank 只写自己的分片、只与同号 D rank 绑定,闸门按 rank 各自放行。

被钉的块在 WARM_DONE 释放后仍由导出持有(ref_cnt),写完后才回空闲队列;finalize 对已在 handoff 覆盖的原始请求跳过 prompt 导出(`reason=covered_at_handoff`)。与 `UNIFIED_KV_PRODUCER_C4A_PERMUTE` 互斥(置换会在导出读取期间移动 prompt 字节),配置校验 fail-closed。测试专用:`UKV_INJECT_HANDOFF_PUT_DELAY_MS`(每次 handoff 写入在读之前停顿)、`UKV_INJECT_HANDOFF_GATE_OFF=1`(闸门恒放行,负对照)。

### 3.11 checkpoint 尾按步捕获(`UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE`)

分块 prefill 中,滑窗 / 压缩器 state 组每 4096 token 一个 checkpoint 尾(窗口在段边界的最后几页,前缀命中到这个边界需要它们)。窗口滑过之后 `remove_skipped_blocks` 就把这些块 `free_blocks` 回空闲队列:字节不再变(P 上没有写者,写回只落 C4A 冷页),但任何后续分配都能拿走块并删掉哈希。handoff 导出只能事后按哈希找,P 池越满找到的越少。

```text
step N  allocate_slots:cache_blocks 之后,对本步前向要写的 token 范围
          (num_computed, num_cached] 里每个段边界 c,钉住各滑窗 / state 组
          [c − need, c) 的块(touch + 计入 export pins),登记待交接
        schedule() 末尾、build_connector_meta 之前:待交接的钉页交给连接器
          (MooncakeStoreScheduler 生成 phase=step 的导出,进入本步元数据)
        worker get_finished:在本步前向之后记录 CUDA event,发送线程先等它再读
        收齐所有 worker 的完成上报 → 释放钉页
```

**不变量:**(1)段尾在被窗口释放之前钉住,只钉本步前向写的范围(连接器加载、前缀命中的范围不钉——前者的中间尾块未必有字节);(2)钉页只在 put 成功后释放,失败保留钉页重试,最多 3 次;300 s 未完成视为泄漏,强制释放并打 error;(3)请求在交接前被释放(同一步内抢占)时丢弃它的待交接钉页——这些 token 不会被计算。全注意力类组不按步写,仍由 handoff 导出供给;store 查找要求所有组在同一边界齐全,两份在 store 里拼齐即命中。worker 写前按键查存在,与 handoff 导出的同一页不会重复传字节。每个 step 导出只携带被钉的几十页(稀疏页掩码 / 块号 / 哈希),不随前缀长度增长。

**钉页不能挡住本地命中。** P(producer APC + 守恒池)只命中没有任何持有者的缓存块(`require_free_cache_hits`:有持有者就可能有写者,D 的写回会改它的字节)。checkpoint 钉页本身就是持有者,若照此判定,钉着的段尾在 put 完成前一律不能本地命中:同一会话的下一轮若在此期间到达,只能退回更早的边界,其余从 store 加载进新分配的块。(AgentX p128 上按步写开启后本地命中确实大幅下降,但探针证明挡住命中的几乎全是仍被请求持有的块、不是钉页,根因在 P 处理 restore 变慢,见 `PLAN_mooncake_store_unified_kv.md` §9.16;这条规则由单测 `test_checkpoint_pinned_tails_still_serve_local_hits` 保证。)滑窗 / state 块在 P、D 两侧都没有写者,所以块池把 checkpoint 钉页单独记账(`_checkpoint_pins`,开关开时挂为 `BlockPool.reader_pins`),判定改为"持有者只有 checkpoint 钉页"即可命中。其他导出钉页(handoff / finalize)仍算持有者:它们钉的 C4A 页若被别的请求命中,那个请求的 consumer 就可能在导出读取期间写回它。

---

## 4. 开启方式与前置条件

```bash
# P/D 双角色都需要(脚本内默认 0)
export UNIFIED_KV_CONSERVE_POOL=1
bash pd_dsv4_run/run_unified_kv_pd_longbench.sh      # e2e 回归
```

配置校验(fail-closed,启动即报错):必须 `UNIFIED_KV=1` + 显式 producer/consumer 角色;必须 `UNIFIED_KV_PEER_FETCH=1`;每个部分驻留层必须独占一个 KV cache group(建 KV cache 配置时校验:DeepSeek V4 需 `UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16/32`,默认 64 下 C4A 层共用一个 group 会被拒绝;DeepSeek V3.2 原生 64-token 页本就逐层分组);consumer 必须 `UNIFIED_KV_PAGE_PLACEMENT=worker` 且 fast path 开启;producer 前缀缓存必须关闭;P/D TP 相等。staging arena 的 decode 请求数取 `UNIFIED_KV_STAGING_MAX_DECODE_ROWS`,未设时取 `min(--max-num-seqs, --max-num-batched-tokens // (1 + 投机 token 数))`,不按 CUDA graph 档位补齐;`UNIFIED_KV_STAGING_MAX_BYTES` 未设时按需求精确定容,显式设得不够时启动即报错。`UNIFIED_KV_STAGING_ADDRESSING` 默认 `auto`:DeepSeek V4 consumer 在前提满足时解析为 `token`(未设淘汰策略时一并取 `hot`),否则为 `page`;显式 `token` 而前提不满足时启动即报错。

---

## 5. 验证与精度数据

### 5.1 单元/控制面测试(全绿)

```bash
.vllm/bin/python -m pytest tests/v1/unified_kv/ -q        # 442 passed, 6 skipped
.vllm/bin/python -m pytest tests/v1/kv_connector/unit/test_nixl_heartbeat.py -q  # 9 passed
.vllm/bin/python -m pytest tests/v1/worker/test_gpu_input_batch.py -q
```

与本功能直接相关的用例:`test_pool_accounting.py`(守恒记账)、`test_replacement.py`(协调器:reserve-before-overwrite、退休、pinned 键)、`test_warm_release.py`(warm 释放 13 例)、`test_worker_lru.py::test_plan_never_victimizes_decode_growth_pages`(fault 15 回归)、`test_worker_placement.py::test_admit_worker_pages_host_path_routes_remaps_to_pending_handler`(fault 13 回归)、`test_nixl_heartbeat.py::test_on_new_request_skips_handoff_id_check_for_abort_immediately`、`test_gpu_input_batch.py::test_patch_block_table_entries_noops_for_departed_request`。

### 5.2 内核级测试

`tests/kernels/test_unified_kv_peer_fetch.py` 18/18(需 MPS daemon、空闲 GPU),其中 8 个守恒用例覆盖:swap 字节精确、fetch 序号门控、过期/重复描述符、错误 generation、层隔离、padding 不写、arena fail-closed、逐层标记。

### 5.3 e2e 精度(LongBench v2 精确匹配)

- bs=1:与基线**逐 token 精确一致**;
- bs=16:3 处不符全部是既有 argmax-tie 噪声样本 `66f41348`(基线自身在 bs=16 也有 9/16 不符),属引擎数值噪声而非本功能回归;
- 压测 stress:bs=64 + thinking(2048 输出),**持续 63 并发、289,533 次 writeback、25+ 分钟 0 故障**。

### 5.4 吞吐对比(thinking 模式,prompt 10.2–13.0k token,max_tokens=2048,8 卡 4P+4D)

steady = 全准入窗口平均;peak = 最优 10 秒滑窗(更贴近"最高吞吐";steady 受请求完成散布影响):

| 并发 | OFF steady / peak | ON steady / peak | 说明 |
| --- | --- | --- | --- |
| 16 | 151.3 / **246.5** | 103.6 / 143.3 | 池装得下:OFF 无控制面税,更快 |
| 32 | 37.1 / 216.7 | 50.6 / 131.8 | OFF 峰值仍在池内 |
| 64 | 18.8 / 49.0(**17/64 失败**) | 41.8 / 137.9(64/64) | OFF 越过容量墙后 LRU 抖动崩溃 |
| 128 | 未测(64 已见墙) | 30.2 / 47.7(**0 故障**) | ON:decode 稳定 ~62 常驻,其余排队 |

读法:

- **池内 regime OFF 快 ~1.5x**:守恒的每步固定开销(drain poll、所有权簿记、主线程发布,见 §3.8/D10)在没有容量压力时是纯成本。
- **超订 regime ON 救命**:OFF 过墙后吞吐跌到 1/4 且请求失败;ON 把吞吐维持在 peak ~138(64 并发)且零故障;128 offered 时受 ~62 常驻的结构容量限制排队,速率被 fetch 带宽封顶在 ~48 peak。
- 结论:writeback 的价值是**超订下的持续吞吐与可靠性**,不是池内峰值。

> 测量注意:每轮服务重启后的**首轮**运行会把一次性 Triton JIT 编译摊进服务窗口(磁盘缓存冷),首轮数据需丢弃;逐秒采样数据见 `pd_dsv4_run/throughput_trace_{off,on}.json`。

---

## 6. 环境变量与参数

### 6.1 功能与容量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `UNIFIED_KV_CONSERVE_POOL` | 0(关) | 守恒池总开关;P/D 双侧都要设 |
| `UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS` | 24 | writeback 描述符环槽数 |
| `UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC` | 300 | 每描述符 remap 条目数(≤ scratch 页数,≤ 编译期上限 512) |
| `UNIFIED_KV_WRITEBACK_SCRATCH_PAGES` | 7200 | victim 载荷 scratch 页数(默认 = 槽数 × 条目) |
| `UNIFIED_KV_WRITEBACK_DRAIN_TIMEOUT_MS` | 2000 | 层复用边界有界等待;超时 → fault 1001 |
| `UNIFIED_KV_ROW_METADATA_MAX_BYTES` | 按请求表 | 行元数据 arena 字节帽;未设时每个请求表槽位一块(256 × max_pages × 层数 × 8 B),0=不封顶 legacy |
| `UNIFIED_KV_SWAPPED_RING_CAPACITY` | 2^23 | producer APC 驱逐环条目数(每 rank,int32);溢出会清空 P 的整个前缀缓存 |
| `UNIFIED_KV_STORE_EXPORT_AT_HANDOFF` | 0 | P 在 handoff 时把完整 prompt 导出到 store,并持有 D 的属主绑定直到本 rank 写完(§3.10);要求 `STORE_EXPORT`、`PRODUCER_APC`、守恒池与 peer fetch,与 `PRODUCER_C4A_PERMUTE` 互斥 |
| `UNIFIED_KV_STORE_EXPORT_TAIL_SEGMENTS` | 2 | 导出在 replay 边界之外尽力钉住的末尾 checkpoint 尾段数;-1 = 全部 |
| `UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE` | 未设=条件满足即开 | P 在计算每个 checkpoint 尾的那一步钉住滑窗 / state 组的段尾并立即写入 store,写完才释放(§3.11);未设时 producer 在 `STORE_EXPORT`、`PRODUCER_APC`、守恒池与 peer fetch 齐备时自动开启,否则关;显式 1 缺条件即报错,显式 0 关闭 |
| `UNIFIED_KV_STORE_EXPORT_GATE_EXPECT_TIMEOUT_S` | 60 | 闸门 EXPECTED(写入未开始)的保险丝,须 < 300 s;IN_FLIGHT 永不因超时放行 |
| `UNIFIED_KV_WARM_RELEASE_TIMEOUT_MS` | 5000 | warm 标记命令的同步 ACK 超时 |
| `UNIFIED_KV_STAGING_MAX_DECODE_ROWS` | 0 | staging arena 单层事件须覆盖的 decode 行数;0 = 按 `--max-num-seqs`(× (1 + 投机 token 数),补齐到 CUDA graph 档位)自动推算 |
| `UNIFIED_KV_STAGING_MAX_BYTES` | 未设 | 每份 staging 分区的字节上限;未设时恰好按上述行数分配(行数 × min(index_topk, 页数) × 页字节),设了但不够则启动即报错 |

配套(非本功能新增但必须满足):`UNIFIED_KV_PEER_FETCH=1`、`UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16`、`UNIFIED_KV_PAGE_PLACEMENT=worker`(consumer)、producer 关前缀缓存。

### 6.2 调试开关

| 变量 | 说明 |
| --- | --- |
| `UNIFIED_KV_WB_WATCHDOG=1` | 后台线程,描述符 ready 超过 10s 未退休即打印 required_fetch_seq 与 control completion_seq,区分"门未满足"与"内核停摆" |
| `UNIFIED_KV_WB_TRACE=<path>` | writeback commit/发布事件写 JSONL(带 pid) |
| `UNIFIED_KV_BT_PATCH_TRACE=1` | 块表 patch 调用点追踪(gpu_input_batch) |
| `UNIFIED_KV_DETECT_TRACE=1` | miss detect 逐层追踪(layer 2 每步) |
| `UNIFIED_KV_FETCH_TRACE=<path>` / `UNIFIED_KV_PATCH_TRACE=1` | fetch / 准入 patch 事件 JSONL |

### 6.3 故障码速查

| code | 含义 |
| --- | --- |
| 13 | fetch 打到 D 所有行(`ROW_OWNED_BY_DECODE`,协议错误) |
| 14 | writeback 描述符格式非法 |
| 15 | writeback 校验失败;detail 高 4 位是校验点 case(§3.3) |
| 16 | 行写锁获取失败 |
| 17 | fetch 等待行交换(epoch 奇)超过 ~100ms |
| 1001 | host 侧 writeback 有界等待超时(drain timeout) |

---

## 7. 后续工作

- **D10**:writeback 发布/drain 移出 decode 主线程(恢复守恒下的异步 admission),消除池内 regime 的每步固定税;
- `tests/v1/unified_kv/test_pool_conservation.py`(计划中的守恒不变量端到端断言)尚未补齐;
- Phase 5 调优:描述符/scratch 容量按实测队列深度调整;writeback 拷贝 TMA/向量化;与验收 #8(同 warm 预算下 p50/p95 步延迟)的正式对比;
- 128+ 并发的进一步提速受 fetch 带宽封顶,方向是减少每步 fetch 量(warm 策略/预算调优)而非协议改动。
