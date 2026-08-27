# Peer-Fetch 拷贝引擎带宽调优与实验报告

日期:2026-08-20 至 2026-08-26 · 环境:8×H20(NV18 全互联,单向理论 450 GB/s)· 基线:Unified KV P/D 分离(DeepSeek V4 Flash FP8)

> 本文档汇总 persistent copy engine 从 13 GB/s 到 127 GB/s 的完整调优过程、
> 伴随的诊断实验与方法论教训。链路争用实验的详细版见
> [`REPORT_peer_fetch_link_contention.md`](REPORT_peer_fetch_link_contention.md)。

---

## 1. 背景与目标

Unified KV 的 P/D 分离部署中,decode 侧对 miss 页(9344B/页)的按需拉取由 prefill 侧
**persistent copy engine** 完成:producer GPU 上驻留 4 个 CTA 的常驻 kernel(MPS 子
进程中),consumer 发布 CSR 格式的 miss 页计划,引擎逐页 TMA load(本地 packed KV→
smem)→ store(smem→远端 staging arena)。

初始实测:4 CTAs 下 legacy 同步拷贝路径仅 **13.1 GB/s**,远低于 NVLink 单向能力。
目标:在不改变协议与部署形态(默认参数下行为兼容)的前提下压榨带宽,并弄清真实瓶颈。

## 2. 最终成绩

| 配置 | 带宽(batch,saturated) | single fetch 延迟 | 相对 legacy |
|---|---|---|---|
| legacy 同步 TMA(mode 0,基线) | 13.1 GB/s | 0.101 ms | 1× |
| warp-specialized + 跨批流水(mode 5) | 110 / 119 GB/s | 0.046 ms | 9.1× |
| **producer/consumer(mode 6,生产默认)** | **118 / 127 GB/s** | **0.035 ms** | **9.7×** |
| mode 6 + 8 CTAs | 199 / 221 GB/s | — | 17× |
| mode 5 + 16 CTAs(该规模下 mode 5 更优) | 217 / 251 GB/s | — | 19× |
| split load/store 发射(mode 7,实验档,已否决) | 109 / 116 GB/s | 0.038 ms | 8.9× |

正确性:基准逐字节校验全部通过;bs=1/bs=4 P/D 精确回归通过(mode 0/5/6),
bs=16 仅已知 argmax 平局噪声。**mode 6 已设为生产默认**(2026-08-23,mode 5
于 2026-08-22 曾设为默认)。
 
## 3. 拷贝引擎八档详解(核心内容)

八档共享同一份**协议骨架**:`FetchControl`/`FetchRequest` 单槽信箱(在 decode GPU 上,
经 IPC 映射)、leader CTA 快照 11KB 请求体到 prefill 私有 snapshot、`next_page_index`
全局 work-stealing 计数器、round 末尾 `done_count` 栅栏 + `completion_seq` 回写。
档位之间**只替换每页的拷贝组织方式**(resolve 与 packed→staging 的实际搬运),协议与
错误语义完全不变,因此可以逐字节校验互相替换。

### 3.0 两个贯穿所有档位的概念

**resolve(页表遍历)**:fetch 计划里只有"请求 r 的第 p 个逻辑页",引擎要的是物理
字节地址。七步依赖链:CSR 二分(归属请求)→ `prefill_request_ids[r]`(64 位 producer
id)→ `ukv_lookup_request_slot` 哈希探测(handoff 时安装,带 12.8s 未知 id 重试窗)→
`slots[slot].num_pages` 越界检查 → `row_offset` → `block_rows[row]` 物理块号 →
帧内字节偏移 `block×205632 + layer_offset` 与 staging 槽位偏移 `page_index×9792`。
6-8 个**依赖**的全局/L2 读,纯延迟链 ~1.6µs/页(B 线 writeback 实验在 mode 0 内联
版本里追加了 row-epoch 奇偶等待以与 shadow writeback 的页交换互斥;流水档的
`ukv_resolve_page` 尚无此检查,合入前需对齐)。

**几何与 tensor map 锁**:每页 payload=9344B、staging 槽距 9792B、帧距 205632B
(21 层 × 9792)。TMA 2D tensor map 要求行列对齐三者 gcd = **64B**,于是一页被编码为
64B×146 行的 box(行数上限 256 内)——这是 mode 3/5 改用 1D `cp.async.bulk` 的动机
之一(线性 DMA 无此切分,实测快 ~19%)。

### 3.1 mode 0 — legacy 同步逐页(基线,13.1 GB/s)

**结构**:work-stealing 大循环里 thread 0 抢一页 → `__syncthreads` 广播 → thread 0
单线程**内联 resolve**(1.6µs)→ TMA load(tensor 2D 单 box)发 mbarrier、自旋
`try_wait` **满量等待** → TMA store + `commit_group` + **`wait_group 0` 满量等待** →
`__syncthreads` → 抢下一页。其余 127 个线程全程陪跑两次 barrier。
非 TMA 回退路径(`use_tma=0`)无 smem 中转:128 线程 `uint4` LDG→STG 直写远端。

**为什么慢**:每页 2.84µs = resolve 1.6µs(串行)+ load 等 0.34µs + store 等 0.19µs
+ 两次 barrier 与指令簿记。同一时刻每 CTA 只有一页在途,任何等待都无法隐藏。

```
页n:  [resolve 1.6µs][load等][store等][barrier]   ← 全部串行
页n+1:                                    [resolve 1.6µs]...
```

### 3.2 mode 1 — 纯 TMA 流水,tensor map 版(50.5 GB/s)

两个结构性改动:

1. **批量并行 resolve**:每轮 `UKV_RESOLVE_BATCH=24` 个线程(tid<24)各自抢一页、并行
   跑各自的 resolve 链(链间独立、延迟互叠),结果写入 shared 三元组
   `s_res_src/dst/valid`(0=页池枯竭,1=抢到了但 fault 跳过,2=成功)。resolve 从
   ~1.6µs/页摊薄到 ~0.09µs/页,从关键路径消失。
2. **24 槽 smem 环 + 单线程 issue 流水**:thread 0 独占发射循环。每页一个槽位,槽位
   配一个 mbarrier(phase 位跨 round 持久,kernel 入口一次性 init)。发射侧:最多
   `UKV_PIPELINE_LOADS=23` 个 load 在途(`arrive_expect_tx` + tensor load);消费侧:
   按序 `try_wait` mbarrier → tensor store → `commit_group`(每页一个 bulk-group)。
   槽位复用前 `wait_group<WAR>` 退役足够旧的 store 组——不变量 `issued ≤ stored +
   LOADS` 保证 WAR=SLOTS−LOADS−1 个未完成组时,被覆盖槽位的上一个 store 已退役。
   当前常量 SLOTS=24/LOADS=23 → WAR=0,即复用槽位前全量排空 store(保守但安全;
   调参显示深度不是瓶颈,见 §4)。

**结论**:50.5 GB/s(3.9×)。剩余瓶颈不再是任何等待,而是 thread 0 单线程执行
issue 循环簿记(读 shared 条目、发射守卫、循环控制,~0.4µs/页)的**warp 指令发射率**。

### 3.3 mode 2/4 — hybrid:LDG 到 smem + TMA 写远端(25.7 / 26.9 GB/s)

**动机**(最初假设):128 个线程本来就闲着,让它们用向量 LDG 读 packed(9344B = 每
线程 5 次 `uint4`),TMA 部件专职远端 store;寄存器双缓冲让第 n+1 页的 LDG 与第 n
页的 store 重叠。

**结构**:批量 resolve(同 mode 1)→ 全线程 `prefetch(e0)` + `prefetch(e1)` 预取两页
到 `uint4 pref[2][8]` 寄存器 → 每页循环:① 全线程把 `pref[cur]` STS 进槽位 →
`fence.proxy.async.shared::cta`(generic proxy 写 smem 后必须栅栏才能被 async proxy
的 TMA 读);② 预取 e2 到刚腾出的寄存器组;③ `__syncthreads`;④ thread 0 发
tensor store(mode 2)或 1D bulk store(mode 4)+ commit + WAR pacing。

**为什么反而慢**:每页一次全 CTA `__syncthreads` + 全线程 STS 写 + proxy 栅栏的
集体开销(~µs 级)远超 TMA load 引擎自己搬数据(单线程发射即可)的成本。教训:
**异步代理存在的意义就是让线程不干搬运的活**,把 LDG 拉回线程反而引入了更贵的
同步。mode 2/4 留作实验对照,不建议启用。

### 3.4 mode 3 — 1D bulk 流水(64.8 GB/s)

与 mode 1 **逐行同构**,唯一区别:load/store 都换成 1D `cp.async.bulk`
(`shared::cluster.global` / `global.shared::cta.bulk_group`)——线性 DMA,不用
tensor map,一页不再被切成 146 个 64B 行事务。mode 3 还内嵌了 `UKV_DEBUG_TIMING`
分相计数器(resolve 相位 / issue 循环 / mbar 等待 / store 发射 / pacing,槽位 25-31),
是 §4 归因测量的数据来源。

调参史(都逐字节校验):SLOTS/LOADS 10/5 → 24/16 → 24/23,仅 60.2 → 60.9 →
64.8 GB/s——**深度饱和后再加深度无收益**,因为瓶颈已转移到单线程 issue 循环本身
(§4.2)。1D bulk 比 tensor 快 ~19% 这一点在 mode 3 vs mode 1 的对比中直接可见。

### 3.5 mode 5 — warp-specialized + 跨批流水(96.7 → **110.2 / 119.0 GB/s**;≥16 CTAs 最优)

**warp-specialized**:mode 3 的 0.4µs/页簿记本质是**单个 warp 的指令发射率上限**,
而 CTA 里有 4 个 warp。mode 5 让 4 个 worker(每个 warp 的 lane 0,tid%32==0)各自
认领 24 槽中的 6 个(槽位 `worker + i×4` 分布,mbarrier/phase 环天然 worker 私有),
resolve 批里的条目按 `e % 4` 轮转分片,每个 worker 独立跑自己的
"发射 load → 等 mbarrier → bulk store → pacing"小循环。发射簿记摊到 4 条并行
warp 指令流上,每页 ~870 cycles → ~220。

**跨批流水**(第二处改动,96.7→110/119 的来源):
- 旧版 mode 5 每 24 页一批结束时要求"条目发完 **且** store 排空",高并发下充填一次
  流水 ≈ 一个 load 延迟(~2.5µs),每批拷贝才 ~6µs,相当于 40% 排空税;
- 现版 worker **发完批内条目即退出**,outstanding store 跨越批边界保持在途(槽位
  连续, pacing 不变量不变);
- resolve 窗口(worker 0-23 在跑 resolve 的 ~2.1µs)内,worker 1-3(tid≥24 的
  lane-0)**继续排空自己的 store**,NVLink 在 resolve 期间不断流;worker 0 牺牲一轮
  由下一批开头补上;
- 完整排空只发生在 round 末尾(completion 栅栏前的 `wait_group<0>`),协议语义不变。

```
        resolve批n        resolve批n+1
resolvers(tid<24): [解析24页]   [解析24页]
worker 0 (lane0 w0): [发load/store]···
worker 1-3:          [边解析边排空store][发load/store]···
                   ↑ 批间无排空,NVLink 全程有 op 在飞
```

CTA 扩展(生产可用 `persistent_ctas` 调):4→119、8→198、16→226 GB/s;single
fetch(113 页真实粒度)延迟 0.101 → **0.046 ms**。正确性:基准逐字节校验 +
bs=1/bs=4 P/D 精确回归通过。

**warp 扩展(2026-08-23,`persistent_threads` 运行时参数)**:worker 数 =
threads/32,24 槽均分。实测:4 CTAs 下 128t(4 worker × 6 槽)111/119 →
192t(6×4)116/124 → 256t(8×3)116/123,**仅 +5%**——每 CTA ~30 GB/s 已贴近
单 SM 实践上限(微基准 copy-loop 42),共享同一个 TMA 引擎的 warp 再多也
喂不饱它;但 CTA 数越高收益越大:8 CTAs 176/200 → 190/214(+8%),16 CTAs
202/231 → **217/251(+9%,新纪录,已达纯写上限 373 的 67%)**——高并发下每条
warp 指令流的排队 stall 更多,worker 翻倍刚好补齐。结论:**CTA 加的是整个
SM(TMA 引擎+指令流+L2 通路),warp 加的只是指令流**,两者不可互换。
slot 环随之变浅(6→3)是次要代价,已被收益覆盖。

### 3.6 mode 6 — producer/consumer 分离(FlashAttention 式,生产默认)

mode 5 的遗留不对称:resolve 窗口里 worker 0(=tid 0)被征用去 resolve,其 copy
流水每批停一拍(128 线程下约 1/4 worker × 2.1µs/批);更根本的问题是 resolve 与
copy 在同一批同步点上**串行交替**。mode 6 彻底分离两个角色并加**双缓冲**:

- **warp 0 = 元数据生产者**:全部 32 个 lane 并行 resolve(`kBatch=32`,比
  mode 5 的 24 路更宽),把批 n+1 的 {src,dst} 条目写进 `s_res_*[parity^1]`;
- **warps 1..N-1 = 拷贝消费者**(128t→3 个、256t→7 个):lane 0 各自认领
  `worker + i×kWorkers` 分布的私有槽环(24 槽均分,环深 3-8),消费批 n 的条目
  `e % kWorkers`,独立跑 issue-load→mbar→bulk-store→pacing 小循环;
- **关键性质:resolve(批 n+1)与拷贝(批 n 的 load 和 store)在同一迭代内完全
  重叠**,没有任何 worker 为 metadata 停拍;批边界只有一个 `__syncthreads` 做
  缓冲交换,store 跨批保持在途(同 mode 5 的跨批流水);
- 环深不整除时(如 256t 的 7 消费者)按 worker 取 ceil,pacing 用
  `ukv_pace_store_groups` 按环深 dispatch(PTX 立即数约束)。

实测(逐字节校验 + bs=1 精确回归通过):

| 配置 | mode 5 | **mode 6** | 差 |
|---|---|---|---|
| 4 CTAs × 256t batch / saturated | 116.4 / 122.8 | **118.3 / 126.7** | +2-3% |
| 4 CTAs × 256t **single fetch 延迟** | 0.046 ms | **0.035 ms** | **−24%** |
| 8 CTAs × 256t batch / saturated | 190.3 / 213.9 | **199.2 / 221.5** | +4% |
| 16 CTAs × 256t batch / saturated | 216.9 / 251.1 | 160.8 / 216.8 | mode 5 胜 |

高 CTA 数下 mode 6 反而输的原因:每 CTA 页数变少(173 页/CTA@16)后,每批一次
全 CTA barrier 的护航效应(最慢消费者的 store 排空门控生产者)占比例升高,而
mode 5 的 worker 自解析无此耦合。**生产配置(4 CTAs)以 single 延迟为王,mode 6
全面占优,已设为默认**;≥16 CTAs 的极限带宽场景可用 `UNIFIED_KV_PEER_FETCH_
COPY_MODE=5` 切回。

### 3.7 mode 7 — split load/store 发射(实验档,**已否决**)

**动机(事后证明前提错误)**:mode 5/6 的消费者 lane 在"发 load → 自旋 mbarrier →
发 store"之间交替,自旋期间自己的 store 队列在放空;且每 lane 的 store 在途深度被
私有环限住(256 线程下 7 个消费者分 24 槽,环深仅 3-4)。当时手上的纯 store 微基准
显示深度 1=25、深度 ≥8=50 GB/s,于是推断深度是最强杠杆,应把两种发射职责彻底分开。

**结构(三角色 warp 特化)**:

- **warp 0 = resolve 生产者**(沿用 mode 6 的 32 lane 双缓冲);
- **warp 1 lane 0 = 唯一 load 发射者**:只做簿记 + `arrive_expect_tx` + bulk load,
  **永不自旋 mbarrier**;
- **warps 2..N-1 lane 0 = 专职 store 消费者**:只做 `try_wait` → bulk store →
  `commit_group` → `wait_group` pacing。

槽位分区仍按消费者私有(`c + i×kStorers`),因为 `commit_group`/`wait_group` 按
**发射线程**计账,两个 warp 碰同一槽会直接破坏 WAR 语义。由于一个槽的 load 与 store
现在由**不同 warp** 发射,原来的 lane 内 `issued - stored < ring` 守卫失效,改为跨 warp
credit 握手:`s_filled[c]`(发射者 release 发布)/ `s_freed[c]`(消费者在 `wait_group`
退役后发布),不变量 `filled - freed < ring` 恰好等价于"即将复用的槽,其上一个 store 已退役"。

**实现期两个真实缺陷**(对既有档位也有意义,已修):

1. `ukv_mbarrier_arrive_expect_tx` / `ukv_mbarrier_try_wait` 的内联 asm **缺
   `memory` clobber**。mode 5/6 里同一 lane 发 load 和 store,编译器不会跨越重排;
   mode 7 拆到不同 warp 后必须有,否则 `s_dst_offs` 的发布可能被重排到 arrive 之后。
2. **活性洞(会真死锁)**:消费者若在发射者仍在填槽时就去 `__syncthreads`,发射者会
   永久等一个永不发布的 credit。用单调的 `s_batch_epoch` 修复——消费者只在"追平
   `s_filled` **且** epoch 已前进"后才离开排空循环。

另外新增 `ukv_shared_acquire_load_u32` / `ukv_shared_release_store_u32`(CTA 作用域
shared 内存;原有 `.sys.global` 变体寻址不了 shared),`__launch_bounds__` 256 → 320
以便扫 8 消费者配置。

**实测(4 CTAs,全部逐字节校验)**:

| 配置 | batch / saturated | single 延迟 |
|---|---|---|
| mode 7 × 96t(1 storer) | 89.8 / 94.6 | 0.040 ms |
| mode 7 × 160t(3 storer) | 98.5 / 104.2 | 0.038 ms |
| mode 7 × 224t(5 storer) | 108.1 / 115.9 | 0.038 ms |
| mode 7 × 320t(8 storer) | 108.8 / 116.2 | 0.038 ms |
| **mode 6 × 256t(默认)** | **118.4 / 126.4** | 0.036 ms |

16 CTAs 下 mode 7 追平(221/254 vs mode 6 218/252),但那已在 373 顶棚附近,不是干净信号。

**为什么输 —— 前提被自己的数据推翻**:

1. **深度不是杠杆**。同期复测的 copy-loop(load+store 成对,才是引擎的真实形状)是
   深度 4=37.7 → 8=42.2 GB/s,**4 之后饱和**;原先引用的深度曲线取自**纯 store**,
   没有 load op 争用同一部件。mode 6 的环深 3-4 已经在膝点上——mode 7 付出跨 warp
   握手的代价,去买一个已经买到手的东西。
2. **mode 7 自己的扫描曲线坐实了这点**:带宽随 storer 单调升到 5 个后完全平掉
   (108.1 → 108.8)。若 store 侧真是瓶颈,8 个 storer 应继续涨。
3. **真正的瓶颈是发射簿记的指令吞吐,而 mode 7 把它收窄了**。mode 6 有 7 条 warp
   流各自完成"发 load + 发 store"的全部簿记(并行度 7);mode 7 的 load 侧只有 1 条
   流,还要额外承担 credit 轮询——等于退回 mode 3 单线程发射的结构性缺陷
   (mode 3 = 64.8 GB/s,mode 5 四路并行 = 110)。

**一般性教训**:异步拷贝代理下,`cp.async.bulk` 是**描述符发射指令**,op 都进同一个
队列,所以"哪个 warp 发哪种 op"是无关的;稀缺资源是**发射簿记的指令吞吐**。正确的
分片维度是**按页分片、让每条指令流做完整工作**(mode 5/6),而不是**按 op 类型分片**
(mode 7)——后者必然让某一类 op 的发射流成为串行瓶颈。

### 3.8 档位速查

| 档 | 搬运指令 | resolve | 发射组织 | 同步点 | 4 CTAs batch |
|---|---|---|---|---|---|
| 0 legacy | tensor TMA(回退 scalar STG) | 单线程内联 1.6µs | thread 0 逐页 | 每页 load/store 满量等 + 2×barrier | 13.1 |
| 1 | tensor TMA 双向 | 24 线程批量 | thread 0 流水 23 在途 | mbarrier 相位 + WAR pacing | 50.5 |
| 2/4 | LDG→STS + tensor/1D store | 同上 | 全线程搬运 + thread 0 store | 每页 syncthreads+proxy fence | 25.7/26.9 |
| 3 | 1D `cp.async.bulk` 双向 | 同上 | thread 0 流水 23 在途 | 同 mode 1 | 64.8 |
| 5 | 1D `cp.async.bulk` 双向 | 同上 + resolve 窗口排 store | 4 worker × 6 槽私有环 | worker 私有 mbarrier 环,批间不排空 | 110.2 / 119.0 |
| 6 | 1D `cp.async.bulk` 双向 | warp 0 专职,双缓冲与拷贝全重叠 | 生产者 warp + N-1 消费者私有环 | 批边界单 barrier 换 buf,worker 永不停拍 | **118.3 / 126.7** |
| 7 | 1D `cp.async.bulk` 双向 | 同 mode 6 | warp 1 只发 load,warp 2..N 只发 store,跨 warp credit | 批边界 barrier + epoch 活性握手 | 108.8 / 116.2(否决) |

## 4. 瓶颈归因过程(关键测量)

### 4.1 微基准(通路隔离)

`pd_dsv4_run/bench_bulk_store_microbench.py` 三模式:纯 store / STG 基线 / copy-loop
(load+store 对):

- **单 SM 远端 bulk store 能力 ~50 GB/s**(单线程发 TMA:深度 1=25 GB/s/0.37µs,
  深度 ≥8=50 GB/s/0.19µs);本地写 63 GB/s——78 SM × 50 ≈ 3.9 TB/s ≈ HBM,数字自洽;
- 纯写聚合天花板 **373 GB/s**(≥16 CTAs,理论 450 的 83%);
- **目的地地址模式几乎不影响带宽**(2026-08-26 A/B 复测,9344B × 深度 8,单线程发射):

  | CTAs | 每 CTA 独立大区 | 共享环交织(`--interleave`) | 差 |
  |---|---|---|---|
  | 4 | 197.8 | 197.8 | 0 |
  | 8 | 319.1 | 312.2 | −2% |
  | 16 | **372.5** | **365.7** | **−2%** |

  这符合硬件原理:每页 9792B 步长远大于 128B 缓存行(无伪共享),1D bulk 的事务
  形状与页号连续性无关,NVLink 又是包交换、不像 DRAM 行缓冲那样吃地址局部性。
  16 CTAs 时 `us/op` 从 0.19 涨到 0.40 是**链路饱和反压**(372 已是理论 450 的
  83%),与地址模式无关。**引擎的目的地本来就是连续的**:偏移
  `(staging_slot_base + page_index) × 9792`,多 CTA 只是把一段连续槽位序列按
  work-stealing 切成交错子序列,并集无空洞无重叠;
- copy-loop(同 op 对、无协议)42 GB/s/CTA、4 CTAs 168——引擎 16 GB/s/CTA 的差距
  全在循环簿记(这正是 warp-specialized 的动机)。

### 4.2 引擎内部分解(`UKV_DEBUG_TIMING`)

legacy 每页 2.84µs:**resolve 依赖读链 1.6µs** + TMA load 等待 0.34µs + store 等待
0.19µs + 其余簿记。mode 3 调参后传输等待全部隐藏(~0.15µs/页),剩余 0.4µs/页是
单线程 issue 循环自身的指令/共享读延迟。

### 4.3 resolve 是什么

见 §3.0 的七步页表遍历。要点:6-8 个**依赖**的全局/L2 读构成纯延迟链(每页
~1.6µs),它不是带宽问题而是延迟问题,所以 mode 1+ 的批量并行 resolve(24 线程
链间互叠)才能把它摊薄到 ~0.09µs/页、从关键路径消失。

## 5. 四次重大误判(诚实记录)

1. **"流水化无效、瓶颈是每 SM 远端写 12.5 GB/s"** — 实际是两个 bug 叠加:
   ① host 侧把 pipeline 分支插在 `else if (use_tma)` descriptor 初始化**之前**,mode
   1-4 静默回退到 scalar(五个模式"精确同值"正是症状);② 微基准里 128 线程**重复发射**
   同一条 bulk store 把引擎队列打爆。**教训:kernel 侧 dispatch 静默回退时必须核对
   in-kernel 计数器;bulk 指令必须单线程发射守卫。**
2. **"191 GB/s 即 NVLink 饱和"** — 用了错误的 225 假设。实测纯写聚合 373 GB/s;
   16 CTAs 的 225 = 链路饱和反压 + round 协议 + resolve 开销的叠加。
3. **"目的地交织有 −35% 惩罚"** — 完全是取数错误:370 与 242 来自**不同的
   splits/rotations 配置**,当成了同一对 A/B。同配置复测后差异只有 2%(见 §4.1),
   由此推导出的"staging 窗口分 CTA 分区"优化项是伪优化,已删除。**教训:A/B 两
   条数据必须来自同一次扫描的同一行参数,跨配置取数是最容易自欺的一种。**
4. **"store 在途深度是最强杠杆,应拆分 load/store 发射 warp"(mode 7)** — 深度
   曲线取自**纯 store** 微基准(深度 1=25、≥8=50 GB/s),但引擎的真实形状是
   copy-loop:深度 4=37.7 → 8=42.2 GB/s,**4 之后就饱和**,而 mode 6 的环深已
   是 3-4。mode 7 因此把发射簿记从 7 条 warp 流收回到 1 条(退回 mode 3 的结构性
   缺陷),实测 108.8 vs mode 6 的 118.4。**教训:异步代理下"哪个 warp 发哪种
   op"无关紧要(op 进同一队列),稀缺的是发射簿记的指令吞吐——分片维度必须是
   "按页让每条流做完整工作",不是"按 op 类型"。**

其它实现期事故:mode 5 曾因 host 侧 shared_bytes 忘加 mbarrier 192B 越界 IMA
(新增 copy_mode 时 validation / shared_bytes / kernel entry init 三处必须同步改)。

## 6. 链路争用实验(handoff vs fetch)

详见 [`REPORT_peer_fetch_link_contention.md`](REPORT_peer_fetch_link_contention.md)。
要点:CE 大块流(真实 handoff 路径,单流 362 GB/s)并发时 fetch 单次延迟 **5.8×**
(0.045→0.262ms)、batch 带宽 −47%,handoff 自身仅损 3-8%;SM 并发(双进程挂 MPS)
干扰温和(+58%/−15%)。解释:基线 single fetch 本来就延迟主导(80% 协议开销),
CE 的连续 DMA 突发造成队头阻塞,浅流水短任务无法摊平排队时间。

## 7. 生产化与验证

- 接线:`peer_fetch.py` payload 加 `copy_mode`(env `UNIFIED_KV_PEER_FETCH_COPY_MODE`,
  **默认 "6"**,设 0 回退);`unified_kv_mps_worker.py` 透传 + 非 TMA 配对自动回退 0;
  `persistent_ctas` / `persistent_threads` 为 `prefill_start_worker` 运行时参数
  (默认 4 / 128,上限 1024 / 320)。
- 回归矩阵:bs=1(mode 0/5/6 各一轮)+ bs=4(mode 5)精确通过;bs=16 仅已知 argmax
  平局噪声;bs=4/bs=16 decode torch trace 已录制(`/tmp/ukv_prof_bs4`、
  `/tmp/ukv_prof_bs16`)。mode 7 仅基准 + 逐字节校验,未接生产默认。
- 文档:README_UNIFIED_KV.md §3、环境变量表、性能优化记录已同步。

## 8. 复现命令

```bash
cd /dockerdata/vllm-unified-memory-pool
# 引擎端到端基准(copy_mode 0-7 可调,含 single/batch/saturated 与逐字节校验)
PYTHONPATH=. .vllm/bin/python pd_dsv4_run/bench_peer_fetch_bandwidth.py \
    --layer 16 --copy-mode 6 [--ctas 4] [--threads 256] [--skip-single]
# 目的地地址模式 A/B(§4.1:同配置对比,差异仅 2%)
for f in "" "--interleave"; do PYTHONPATH=. .vllm/bin/python \
    pd_dsv4_run/bench_bulk_store_microbench.py --ctas-list 1,4,8,16 \
    --configs 9344:8 --issue-threads 1 $f; done
# 通路隔离微基准(纯 store / STG / copy-loop / 交织)
PYTHONPATH=. .vllm/bin/python pd_dsv4_run/bench_bulk_store_microbench.py \
    --ctas-list 1,4,16 --configs 9344:1,9344:8,9344:24 --issue-threads 1 \
    [--copy-loop] [--interleave]
# 链路争用(详见 REPORT_peer_fetch_link_contention.md §7)
PYTHONPATH=. .vllm/bin/python pd_dsv4_run/bench_bulk_background_sender.py \
    --mode ce --streams 1 --chunk-mb 64 --duration 240 &
PYTHONPATH=. .vllm/bin/python pd_dsv4_run/bench_peer_fetch_bandwidth.py \
    --copy-mode 5 --prefill-device 0 --decode-device 1
```

## 9. 后续方向(按收益排序)

1. **round 间流水化**:跨批已做,round 快照/栅栏仍串行。这是 4 CTAs 下
   32 GB/s/CTA 与 copy-loop 顶棚 42 GB/s/CTA 之间那 24% 差距的**唯一剩余归因**
   (地址模式已排除,见 §4.1),也是 16+ CTAs 的主要残余损耗:leader 的 11KB 快照、
   `done_count` 栅栏、`next_page_index` 原子争用都在 round 边界串行;
2. **handoff 相位/限速**:争用实验表明 CE 突发对 fetch 延迟的 6× 伤害,部署侧可用
   相位差(handoff 集中交接、fetch 分散逐步)规避,或 handoff 改 SM 路径/限速。

~~staging 窗口分 CTA 分区~~:已否决 —— 基于错误的交织惩罚数据,同配置复测只值 2%,
且 compact staging 是协议要求(decode 侧按 page_index 直接索引,不能打洞)。

## 10. 关联

- `README_UNIFIED_KV.md` §3(copy_mode 与争用结论)
- 记忆库:`peer-fetch-bandwidth-benchmark`、`peer-fetch-link-contention`
- 设计文档:`docs/design/lserve_unified_kv_plan.md`(§12-15 fetch 协议)
