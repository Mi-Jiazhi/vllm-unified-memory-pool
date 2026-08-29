
  ---
  Unified KV:publish 下沉 C++ 后台线程 —— 修订版 Plan

  0. 目标与三时域模型

  一般原理。 host-ahead 流水线的收益来自:GPU 消费一条足够深的队列,期间 host 去做无法被 GPU 掩盖的串行工作(step 后处理、下一 step
  预处理)。要保住这个结构,任何新增的执行器都必须按其与 GPU 的时序关系分类,不能混装:

  ┌─────────────────────────────────────┬─────────────────────────────────┬─────────────┬─────────────────────────────────┐
  │                 域                  │              角色               │ 与 GPU 关系 │           允许的阻塞            │
  ├─────────────────────────────────────┼─────────────────────────────────┼─────────────┼─────────────────────────────────┤
  │ M 主线程 / main stream              │ enqueue + 轻簿记                │ 领先 ~15ms  │ 无                              │
  ├─────────────────────────────────────┼─────────────────────────────────┼─────────────┼─────────────────────────────────┤
  │ P publish 线程 / publish stream     │ 纯异步 launch                   │ 领先(必须)  │ 零 GIL / D2H / stream sync / cv │
  ├─────────────────────────────────────┼─────────────────────────────────┼─────────────┼─────────────────────────────────┤
  │ A admission 线程 / admission stream │ 回收(copy/patch/commit/release) │ 落后 一层   │ 本质阻塞,允许                   │
  └─────────────────────────────────────┴─────────────────────────────────┴─────────────┴─────────────────────────────────┘

  P 必须领先,不能只"与 GPU 齐平":GPU 在 graph 里 spin 等 P 投递,slack=0 意味着每次抖动都是 GPU 气泡。

  为什么不能复用 AdmissionWorker。 它是单线程串行 run()(unified_kv_lru.cu:1014),process(i) 内含 group_pages_by_request 的
  getCurrentCUDAStream().synchronize()(:148,该 stream 已 wait inputs_ready(i)=detect(i))和 gil_replay 抢 GIL(:1306)。串行队列使阻塞点后移一格 →
  publish(i+1) 的投递 ≥ GPU 完成 detect(i) + 一次 GIL,GPU 跑一层 C++ 追一层。GIL 那一环最毒:它恰好和"你想让 GPU 掩盖的主线程 step
  前后处理"争同一把锁,净收益可能为负。A 域落后 GPU 是设计正确的,所以两者不可合并。

  ---
  1. 排序不变式

  flag 语义:"本层 publish + map 两个 kernel 的全部输出已对 graph 可见"(注意不止 request block)。staging 字节就绪仍由现有
  ukv_wait_completion_in_graph_kernel(unified_kv_peer_fetch.cu:689)读 request->fetch_seq 保证,producer 协议零改动。

  ┌───────────────────────────────────────┬──────────────────────────────────────────────────────────────────────────────┬─────────────────────────────┐
  │                 风险                  │                                    排序边                                    │            依据             │
  ├───────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┼─────────────────────────────┤
  │ spin(i) 读到旧 seq / 旧               │ flag spin 等 flag[i]==1;flag 由 map kernel 末尾 release-store                │ P 域内 publish→map 同流有序 │
  │ remote_indices                        │                                                                              │                             │
  ├───────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┼─────────────────────────────┤
  │ spin(i) 读到新 seq(publish 抢先覆写单 │ P 对每个任务 cudaStreamWaitEvent(consumed_event(前一个任务))                 │ consumed(i) 在 M 上 record  │
  │  slot request block)                  │                                                                              │ 于 graph(i) 之后            │
  ├───────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┼─────────────────────────────┤
  │ flag 复位与下一 step 置位跨流 race    │ reset(i,N)→publish(i,N+1):publish(i,N+1) ← consumed(i-1,N+1) ←               │ FIFO + prev-consumed 链传递 │
  │                                       │ graph(i-1,N+1) ←(M 程序序)← graph(i,N) 的 reset                              │                             │
  ├───────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┼─────────────────────────────┤
  │ 首层跨 step                           │ publish(i₀,N+1) 等 consumed(i_last,N);reset(i₀,N) 在 graph(i₀,N) ⊂ 早于      │ 同上                        │
  │                                       │ graph(i_last,N)                                                              │                             │
  ├───────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┼─────────────────────────────┤
  │ arena 分区被覆写时仍有读者            │ A 等 consumed(i) + 自身 copies 完成才 release                                │ 现状不变                    │
  ├───────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┼─────────────────────────────┤
  │ P 投递不及时                          │ flag spin 有界 → 独立 fault → abort(不静默)                                  │ 见 §4                       │
  └───────────────────────────────────────┴──────────────────────────────────────────────────────────────────────────────┴─────────────────────────────┘

  因为 flag 只需等 0→1 跳变、且 reset 边由上表最后两行保证,不需要 expected-seq / pinned 数组 / H2D。原 plan 这一判断成立。

  ---
  2. 必须先修的正确性问题

  P0-1 flag 必须挂在 map kernel,不是 publish kernel

  原理: flag 作 release 交接时,置位点必须是消费者所读全部数据的最后写者。

  依据: graph 消费两组数据——request block(publish 写)和 remote_indices/remote_lens(map 写)。后者的 out 缓冲来自
  persistent_remote_index_buffers()(staging_provider.py:737-763),key 是 (device, dtype, topk_shape) → 一个 step 内 21 个 C4A 层拿到同一对 buffer,且被 fused
  graph 捕获时烤死地址(flashmla.py:1449 注释)。flag 放 publish kernel 只覆盖 request block,map(i) 与 remote attention(i) 之间无排序边 →
  读到上一层残留索引。索引合法、不越界、不 fault、输出静默错误。

  修: release-store 移到 ukv_map_staging_token_indices_kernel(unified_kv_peer_fetch.cu:558)末尾。零额外成本,顺带覆盖 request block。

  P0-2 跨线程 caching-allocator 危险(新)

  原理: PyTorch caching allocator 把块与分配时的 stream 绑定。块被释放后可在该 stream 上立即复用;若另一 stream 仍在读它 → use-after-free 式静默数据损坏。

  依据: 任务要携带 topk_i32 = topk_indices.to(dtype=torch.int32)(staging_provider.py:1619,每层新分配)、prefill_request_ids、token_to_request 等。它们在 M
  上分配、在 P 的 stream 上被 kernel 读、最后一个引用可能在 P 线程析构 → 归还到 M stream 的池 → M 上复用时 P 还在读。

  修: 这些输入改走持久 per-shape buffer(照 persistent_remote_index_buffers 的既有模式,in-place copy_),并对仍是临时分配的张量补
  record_stream(pub_stream)。两者都做。

  P0-3 build_and_publish_plan 的静态 ring 非线程安全(新)

  依据: unified_kv_peer_fetch.cu:2748 附近
  static std::map<int64_t, std::pair<int, std::array<PublishBuffers,4>>> rings;
  auto& ring = rings[num_requests];          // 可能插入 → 重平衡
  ring.first = (ring.first + 1) % 4;         // 非原子 RMW
  一旦回退层从 M 调用、同时 P 也在调用 → std::map 结构性修改的数据竞争 + 计数器丢更新(两层拿到同一 buffer 组)。修: ring 状态改为 per-thread
  或加锁;更干净的做法是把 ring 显式移入 publish 线程私有上下文,并禁止 M 与 P 并发进入该函数(§5 的 fused 门禁天然保证:一层要么全走 P、要么全走
  M,但跨层仍可能并发,所以锁不能省)。

  P0-4 flag 的陈旧状态必须显式清

  fused graph 里的 reset 节点是唯一的复位者。若某 step 在 graph(i) 之前 fault/abort,或该层回退到 eager 路径(无 reset 节点),flag[i] 会残留 1 → 下一 step 的
  spin(i) 立即通过 → P0-1 描述的脏读复现。

  修: fault 路径与任一层回退后,host 侧 memset 整个 flag buffer;该 memset 必须排在 M 上、且在下一 step 首个 publish 投递之前。

  ---
  3. Phase A(独立可上线,零排序改动)

  只做 Python 侧重排,流序不变、不需要 flag。

  - 提为 step 级缓存:_TokenIdentity 解析、peer_fetch_request_ids/resolve_request_ids、check_eligible(其输入 num_requests、miss_page_bound =
  topk.shape[0]*topk.shape[1]、prefill_request_ids 均 step 内不变,staging_provider.py:1584-1600)、torch.cuda.current_stream() 等杂务(~13µs/层)。
  - session.layer_index 例外:入参是 self._layer_name(peer_fetch.py:379),是 per-layer 数据 → 只能缓存成 step 级 {layer_name: index} 字典,不是单值。
  - arena.begin_event 留在每层(要轮转 partition,staging.py:275)。
  - kill switch UNIFIED_KV_PUBLISH_BATCH_STEP=0。

  预期 provider.submit 132µs → ~40µs,≈2ms/step。改动:staging_provider.py、flashmla.py 调用点。

  ---
  4. flag 协议规范

  - publish_flags[num_layers] int32 device 持久 buffer,初始 0。
  - 生命周期:0 →(map kernel 末尾 __threadfence() + release-store)1 → graph 内 flag spin 读到 1 → completion spin → local/remote attention → graph 内 reset
  节点写 0。
  - fused graph 节点序:local head → flag spin → completion spin → remote tail → reset(flag[i]=0) → snapshot memcpy。reset 必须在 remote tail 之后(release
  语义:读完 staging 才允许下一 step 覆写)。
  - 4B 对齐 store 天然原子;release/acquire 用 __threadfence(),与现有 request_ready release-store 同款(unified_kv_peer_fetch.cu:534)。

  fault 通道必须独立。 现有 ukv_raise_fault(:326)写的 control->fault_code 是经 IPC 传给 producer 的终态。现有两个超时等的都是 producer,判终态合理;flag spin
  等的是本机 host 线程,GIL/调度抖动不该杀掉 producer 会话。且有一个硬约束:

  ▎ flag spin 的 bound 必须 > publish kernel 内 slot-wait 的 bound(_SLOT_WAIT_ITERS = 20_000_000,peer_fetch.py:90)。

  否则一个合法但慢的 producer 会先触发 flag 超时而非 slot 超时,误报成本地故障。用不进 IPC 的独立 fault 字 + 独立 bound。

  相关副作用(需 bench 观测): 今天 publish kernel 的 slot-wait spin 在 main stream 上,慢 producer 会自然反压主线程。挪到 P 后反压消失,新的反压点变成 flag
  spin。这是预期行为,但意味着 P 会在 producer 慢时把队列拉得更深;同时稳态下可能有 2-3 个 spin kernel(slot-wait / flag / completion,各 1 block)并发占
  SM,需实测确认可忽略。

  ---
  5. Phase B-0 前置重构(不改线程模型,可独立验证)

  1. fused 判定上提到 publish 之前。 flag spin 只存在于 fused graph,非 fused 走 wait_stream(staging_provider.py:2227)无 flag → race 1 复现。但 fused
  的计算在 flashmla.py:2060,已在 publish 之后,而 publish
  一旦发生不可回退(staging_provider.py:1643)。其全部分量(miss_trace、_REMOTE_TAIL_GRAPH_MODE、_FUSED_SPLIT_GRAPH_ENABLED、num_decode_tokens <=
  _max_capture_tokens()、_fused_split_graph is not None、session 同一性、supports_in_graph_wait)都可提前求值。后端 publish 以 fused
  为硬前置,否则该层整层走现状路径 + §2 P0-4 的 flag memset。
  (注:与 consumed-event 无关。已核实 admission_pipeline/persistent_kv_cache/compact_slots 在会 publish 的 C4A 层上恒真,"publish ⟺ signal_consumed" 成立。)
  2. 新增无条件 per-layer consumed-event ring,与 admission 解耦。 现在的 consumed 走 admission 通道(worker_placement.py:184),依赖
  _last_submit_partition。Phase B 后 consumed 边从性能属性升级为内存安全属性,不能寄生在另一子系统的状态机上。同时补 assert async_admission(publish
  成功后),把那个涌现等价关系钉成显式契约。
  3. event 改 ring 复用。 现状每层 make_event() + cudaEventDestroy(unified_kv_lru.cu:914/:1289)。ring 深度按"M 领先 GPU 的 step 数"取(≈15ms/step_time,取
  4-8),不是 2 —— event 不是队列,wait 未被 GPU 消费前重新 record 会把 wait 绑到新记录点,静默丢排序。
  4. P0-2 的持久输入 buffer、P0-3 的 ring 加锁。

  ---
  6. Phase B-1 publish 线程

  任务消息(纯 POD + at::Tensor,禁止 py::object——否则析构要 GIL):
  struct PublishTask {
    int layer_slot;          // flag 下标
    int layer_index;         // producer 协商的层序号(M 侧查表)
    int num_requests, storage_block_size;
    uint32_t fetch_seq;      // M 分配(见下)
    int64_t slot_base;       // M 的 begin_event 算好
    cudaEvent_t detect_done; // ring,M record
    cudaEvent_t prev_consumed;
    at::Tensor topk_i32, is_remote, is_valid, token_to_request,
               prefill_request_ids, out_indices, out_counts;  // 均持久 buffer
  };

  fetch_seq 仍由 M 分配(修正原 plan 的"C++ 侧自增"):host 侧 _PeerFetchStagingTicket(staging_provider.py:1721)和 writeback 的
  required_fetch_seq(peer_fetch.py:816)都要它;M 是唯一分配者 + FIFO 队列 ⇒ 分配序 = 发布序,不变式免费保住。让 C++ 分配就得让 M 等回值 = 把异步改回同步。

  循环体(全异步,无一处触碰 GPU 进度):
  void run() {
    pthread_setname_np(pthread_self(), "ukv-publish");
    // 本线程私有 stream:build_and_publish_plan 内部取
    // at::cuda::getCurrentCUDAStream(),故用 StreamGuard 即可,无需改签名
    c10::cuda::CUDAStreamGuard guard(pub_stream_);
    while (true) {
      PublishTask t;
      { std::unique_lock lk(m_);
        cv_.wait(lk, [&]{ return stop_ || !q_.empty(); });   // 仅等新任务
        if (stop_) return;
        t = std::move(q_.front()); q_.pop_front(); }

      // 两条 device 排序边,host 立即返回
      cudaStreamWaitEvent(pub_stream_, t.detect_done, 0);
      if (t.prev_consumed) cudaStreamWaitEvent(pub_stream_, t.prev_consumed, 0);

      // 3 个 launch:mark / count / publish(内含 producer slot-wait spin)
      ukv_build_and_publish_plan_launch(t, pub_stream_);
      // 1 个 launch:map,末尾 release-store flag[t.layer_slot] = 1   ← P0-1
      ukv_map_staging_token_indices_launch(t, pub_stream_);
      // 无 sync、无 GIL、无 D2H、无 cv 等待 → 与 M 一同领先 GPU
    }
  }
  at::Tensor 析构只动 ATen 引用计数(thread-safe,无 GIL);持久 buffer 永不归还池,顺带消除 P0-2。

  M 每层(目标 ≤50µs): begin_event → 分配 fetch_seq → launch detect → record detect_done → 入队 → 构造 PreparedStagingFetch → fused replay → record consumed
  → submit admission → wait_host(非 debug 下不阻塞设备,staging_provider.py:2247)。

  ---
  7. Phase B-2 drain 下沉(把 M 最后一个等 GPU 的点摘掉)

  drain 本质落后 GPU,留在 A 域,不进 P。M 侧现存唯一的 host-GPU 同步是 wait_result_discard →
  cudaEventSynchronize(done.copies_done)(unified_kv_lru.cu:964)。稳态下等的是 i-2 分区(UNIFIED_KV_STAGING_PARTITIONS 默认
  2,staging_registry.py:410),通常已完成,故 47-61µs 中大头是簿记。

  修: 让 A 在 process() 末尾自行完成分区释放(那时它已知 copies 完成),M 侧 drain 退化为读一个原子标志 + release_event 的纯 host
  簿记(staging.py:320)。begin_event 必须留在 M:它轮转 _next_partition、分配 epoch,产出的 slot_base 是 publish kernel 入参、fetch_epoch 是 M 后续 residency
  转换要用的字段。

  ---
  8. 开关与回退

  - UNIFIED_KV_BACKEND_PUBLISH=0 默认关,灰度后翻 1;整 step 粒度回退。
  - 回退触发:非 fused(§5.1 前置判定)、eligibility 失败、扩展缺失、miss_trace 开启、conserve_pool、PP>1 / async scheduling。
  - 每次回退后必须执行 P0-4 的 flag memset。
  - C++ 线程故障 → 独立 fault 字 → 共识 abort。

  ---
  9. 验证

  1. Phase A: tests/v1/unified_kv 全绿 + feature bs=1 精确回归 + P/D bs=1 精确回归 + 8-step trace 确认 provider.submit 下降。
  2. Phase B-0: 同上 + 确认 fused 判定上提后走 fused 的层集合与改前逐层一致。
  3. Phase B-1/2: 对拍(新旧路径同 workload 逐 token 一致,复用 bs=3 on/off 法)+ trace 确认 M 每层 <80µs、flag spin 命中即退(不是真 spin)、无脏读
  fault;UNIFIED_KV_ADMISSION_DRAIN_TIMING=1;bs=16/32 bench;py-spy 确认 publish 线程无 GIL 等待;nsys 确认 P 的 launch 时间戳始终领先 GPU 执行点。
  4. 故障注入(三例):
    - 延迟 publish kernel → flag spin 超时 → abort 而非脏读;
    - 延迟 map kernel(而非 publish)→ 必须不脏读 ← P0-1 的回归测试,原 plan 缺此例;
    - 慢 producer(拉长 slot-wait)→ 必须触发 slot 超时而非 flag 超时(§4 的 bound 约束)。

  ---
  10. 需实测确认的开放项

  - 并发 spin kernel(slot-wait / flag / completion)对 SM 的实际占用;
  - PublishBuffers ring 深度 4 是否够:host 侧 page_slot_resolver(staging_provider.py:1725)读 request_page_offsets/logical_page_ids,其消费时刻由 admission
  drain 决定,P 领先多 step 后需复核(device 侧消费者同流有序,无虞);
  - _ordered_events / record_published 路径(peer_fetch.py:674)在 P 域下的语义——它现在 record 在 torch.cuda.current_stream(),下沉后需改为 record 在
  pub_stream;
  - fused graph 捕获期 vs 运行期 flag buffer 地址稳定性(持久 buffer,需 assert)。

  ---
  **与原 plan 的实质差异:**flag 挪到 map kernel(P0-1,静默脏读)、新开专用线程而非扩展 AdmissionWorker(时序角色对立)、drain 不进 P 而是在 A
  域自行释放、fetch_seq 保留 M 分配、event ring 深度按领先 step 数、flag fault 独立且 bound > slot-wait、外加两个挪线程引入的新 P0(caching-allocator
  跨流、静态 ring 竞争)和 flag 陈旧态清理。

---
## 实施状态(2026-08-29,branch unified_kv_deepseekV4_flash)

已落地(均为本分支 commit):

- **Phase A**(6466d443f):step 级 memo(`_PeerFetchStepMemo` 类属性,key 挂 identity 对象)+ `topk.to(int32)` dtype 守卫 + publish 单次
  current_stream + flashmla `request_generations=None` 默认。`UNIFIED_KV_PUBLISH_BATCH_STEP=0` 回退。tests/v1/unified_kv 506 绿 + feature/P-D bs=1 精确回归通过。
- **Phase B-0**(39471a82f):`_fused_split_prefused` 上提(数学等价:旧 fused ⟺ 新 fused);consumed-event ring(深度 8,provider 类属性)+
  `signal_consumed(prepared)` 显式化 + `publish ⟺ async_admission` assert;C++ `signal_consumed(tag, event)` 不再 make/destroy;P0-2 持久输入
  buffer(`_peer_fetch_stage_publish_inputs`,每层快照 topk/is_remote,step memo is_valid/prefill_ids);P0-3 ring 锁。
- **Phase B-1**(46cabfd0d + 6f20d01e4 + 115fb44d7):`UkvPublishWorker`(FIFO 队列,单 wait event 覆盖 detect_done+prev_consumed 两边——submit
  时 record 点在 main stream 程序序上已蕴含两者);flag 协议:release 用独立单线程 kernel 排在 map 后(stream 序代替 kernel 内跨 block join);
  flag slot = provider 注册序号(消费方本地、capture 前固定、与协商层序无关);`_backend_publish_ok()` 单一谓词同时闸 capture 与 submit
  (PP>1/async/conserve_pool 回退);P0-4 clear 挂在 raise_on_fault。默认 `UNIFIED_KV_BACKEND_PUBLISH=0`。bs=1 P/D 回归 BP=1 通过。
- **Phase B-2**(aa60a4556):copies_done 的 cudaEventSynchronize 挪入 worker process() 末尾(A 域),M 的 drain 纯 cv 簿记。

实施期新发现并解决的坑(不在原 plan):

1. **环境**:系统 dist-packages 被装入上游 vllm 0.24.1(8-27),遮蔽 editable 源码树(脚本式运行全挂);venv 符号链接修复。nixl 定制 wheel
   把 nixl_agent_config 默认 backends 改成 ["Mooncake"],base_worker 的 UCX 分支不传 backends → 引擎起不来(KeyError 'UCX');已显式传(95f0fed5f)。
2. **cudaMalloc 隐式 device 同步死锁**:publish ring 原按 num_requests 分 key,新 bs 首现在 P 线程上触发 cudaMalloc → 与运行中的 flag spin
   互斥(malloc 等 spin 退出,spin 等 flag)。ring 改固定 max 尺寸单组(4 sets,~2MiB)+ PublishWorker 启动 warmup(dummy task 预热全部
   kernel + ring 分配,`wait_ready()` 屏障)+ worker 创建挪到 capture 窗口。
3. **跨流调度冷启动(H20/GSP 实测)**:进程内第一个"长驻 spin kernel 在跑 + 另一 stream launch"组合会把后者堵到 spin 退出;其后一切正常。
   `ensure_publish_flags` 在 capture 前用一组 bounded spin + side-stream release 消化掉,否则首个 live step 会白吃一次 flag 超时。
   `tests/v1/unified_kv/test_backend_publish.py` 的 fixture 同样消化。
4. **flag fault 观察沿用 wait_host 的 debug gate**(`UNIFIED_KV_DEBUG_CHECK_FAULT`):与 producer fault 的 bench 哲学一致,bench 默认不
   fail-fast;故障注入测试需开 debug gate。
5. fault word 在 **device** 内存而非 pinned:device 原子写 host pinned 在 PCIe 平台不保证;wait_host 读回。

验证状态(2026-08-29 终态，其后有增补):
- tests/v1/unified_kv **512 绿**(含新增 test_backend_publish.py 6 项;test_capacity_overflow_faults 为存量失败,与本计划无关)。
- feature bs=1 精确回归 PASS;P/D bs=1 精确回归 BP=0/1 均 PASS。
- **bs=3 on/off 对拍 PASS**(`UNIFIED_KV_PD_BATCH_SIZES=3`,两侧均与 bs=1 fixture 逐 token 精确匹配;P 域激活经启动日志确认:
  `backend_publish_ok=True` ×21 层、`backend publish worker ready` ×4 rank)。注意:本 fork 默认 async scheduling 开(上游 None→True
  语义),而 §8 将其列为回退触发 → 对拍/bench 在 decode 侧 `--no-async-scheduling` 下进行;async 下的 P 域激活是后续工作。
- bench bs=16/32(64 tok,no-async,unified 模式):bs=32 TPOT **39.8 → 33.7ms(-15%)**;bs=16 持平(37.2 → 37.9ms,噪声内)。
- 故障注入(plan §9.4)以 kernel 级单测覆盖:延迟 publish → flag 超时写本地 fault 字(test_flag_spin_timeout_*);
  延迟 map → P0-1 序(test_publish_worker_releases_flag_after_map,flag=1 蕴含 map 写完);慢 producer → bound 关系断言
  (flag bound = 2× slot-wait)。端到端注入未做。
- py-spy 未做:P 线程无 GIL 是构造保证(纯 C++ std::thread,任务只含 POD + at::Tensor,无任何 Python 调用);
  行为证据是 bs=32 TPOT 改善而非退化。

---
## 增补:drain 层间部分下沉到 A 线程(2026-08-29 晚,§7 完整版)

B-2 只把 copies 的 device 等待挪进 A;分区释放簿记(release_event)仍在 M 的 drain。实测 8-step trace:drain 每层 p50 34.5µs、p90 214µs,
~95% 是 cv 等 A 完成 i-2。该等待是分区资源背压,不可消除只可转移;可挪的是簿记与"已完成情形的 cv 往返"。

落地方案:A 的 process() 成功后、done_ 发布前,经 GIL 调 on_complete 回调(release_after_host_sync + pending pop);M 的 drain 退化为
pending 标志检查,pending 不在即返回。非 mirror 模式不挂回调(remaps 的消费者在 M)。step 边界 drain(gpu_model_runner._update_states
前的 patch 可见性 rendezvous)明确保留在 M。arena 状态机不加锁:A 的 release 与 M 的 begin 之间有 pending-pop 作 happens-before
(GIL 内存屏障),begin 仍是单写者。
