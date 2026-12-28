# 计划：D 抢占 unified KV 请求时，结束它并由 proxy 把剩余部分重新交给 P

> 写于 2026-11-09。接续 `RESULTS_ukv_p_side_opt_20261109.md` §0.4 / §5。
> 行号对应 `ukv-p-profile`（`/dockerdata/wt-ukv-pprof`）@ `000e118b90`；proxy 行号对应各机
> `/dockerdata/ukv3m/agentx_repro/scripts3m/ukv_pair_proxy.py`（304 行）。

---

## 0. 交接摘要

**一句话**：D 需要抢占一个持有 unified KV 交接的请求时，不再把它放回 D 的等待队列（之后会崩），而是**以可识别的标记结束它**；proxy 收到这个标记后，把"原 prompt + 已生成的 token"当成一个新请求重新发给 P，P 从 Mooncake store 加载原 prompt、只算已生成的部分，再走一遍正常交接给 D，proxy 把两段输出拼成客户端看到的一条流。

**为什么这样做**：
- 正常结束会有序撤销两端的跨节点状态（D 发 terminal → P 释放冷页、拷贝引擎行表、owner binding；D 等写回退役、删静态 warm 契约），这些逻辑已存在且经过验证。
- 正常新请求走的是最成熟的路径（store 查找 → 补算 → 交接）。P 有 store connector、本职就是 prefill；原 prompt 在交接时已导出到 store（po1 的 D 日志里 1,483 条 archive 记录有 1,473 条是 `prompt_exported`）。
- 因此 vLLM 核心只需改 D 的抢占点；`PartialResidencyManager`、D 侧 store connector、抢占时的跨节点状态清理都不用动。

**现状（bug）**：D 抢占后 `_preempt_request`（`scheduler.py:1761`）只释放 D 的块、把 `num_computed_tokens` 清零、放回等待队列；静态 warm 契约（`req_to_static_warm_pages`）和 P 侧状态都还在，`kv_transfer_params` 里的交接也还在。重新放行时等待循环再次 `apply_unified_kv_handoff`（`scheduler.py:914-915`），`_select_warm_pages`（`single_type_kv_cache_manager.py:1415`）发现契约页数 ≠ 0，抛 `ValueError: Static warm handoff logical page count mismatch`，EngineCore 退出。即便绕过检查也不对：一次性的 `do_remote_prefill` 已清（`pull_scheduler.py:256`），P 收到 WARM_ACK 后已释放 warm 页，旧 READ 无法重做。常驻比例 0.6 / 1.0 下 3/3 复现（`po1_r1_ratio1`、`po4_py_hstbq3r06`、`po4_pw_hstbq3r06pcla4`）；默认 0.4 下 4 对 p256 的 D KV 峰值已到 0.77–0.80，负载更高时同样可能触发。

**目标**：
1. D 不再因抢占崩溃；被抢占的请求对客户端表现为一条连续的流（只多一段延迟），输出内容与不抢占时一致（贪心解码下逐 token 一致，见 §5.3）。
2. 被抢占请求在 P 上的冷页、行表、binding 都被释放（不泄漏到租约超时）。
3. 非 unified KV 请求、以及 D 以外的抢占行为不变。

**硬约束**：
1. **D 侧必须走"结束"语义**：请求进入 `finished_req_ids`，由现有 terminal 路径（`pull_worker.py:1559-1562`，`finished_req_ids ∩ _demand_fetch_requests`）通知 P；不得在写回/peer fetch 未退役时复用该请求的块（结束路径已保证）。
2. **接续必须 token 精确**：接续 prompt = 首段的 `prompt_token_ids` + 已生成的 `token_ids`，不得用文本重新分词。
3. **不改 P 的交接、store 导出与 owner-bind 闸门**（`peer_fetch_negotiation.py:857` 的 `export_gate.may_bind` 保持原样）。

---

## 1. 方案

### 1.1 流程

```
client ──chat──▶ proxy ──(1) P chat, max_tokens=1──▶ P   (store 命中原 prompt)
                    ◀── kv_transfer_params(handoff) ──
                 proxy ──(2) D chat, stream, return_token_ids──▶ D
                    ◀── SSE: reasoning/content deltas + token_ids ...
                    ◀── final: finish_reason=abort, stop_reason="ukv_preempted"   ← D 抢占
                 proxy 记下 prompt_token_ids、已生成 token_ids、推理状态、usage
                 proxy ──(3) P completions(prompt=ids+gen_ids, max_tokens=1, priority)──▶ P
                    ◀── kv_transfer_params(new handoff) ──      (store 命中原 prompt，只算 gen 部分)
                 proxy ──(4) D completions(prompt=ids+gen_ids, max_tokens=剩余, stream)──▶ D
                    ◀── text/token_ids deltas ──▶ proxy 转成 chat delta 续写给 client
                 （再次被抢占则重复 3–4，上限 N 次）
```

### 1.2 D 引擎：抢占改为带标记结束（vLLM 核心，唯一的核心改动）

1. **识别对象**：请求带 unified KV 交接（`get_unified_kv_request_handoff(request.kv_transfer_params)` 非空，或在 D 的 `_demand_fetch_requests` / partial 集合里）。其余请求照旧 `_preempt_request`。
2. **两个抢占点都要改**：
   - 运行中请求分配失败时的抢占循环（`scheduler.py:780-812`）。选中 victim 后，若 victim 是 unified KV 请求：从 `running` 摘除并回退本步已分配的预算（现有代码已做），然后不调用 `_preempt_request`，改调新函数 `_finish_preempted_unified_kv_request(victim)`；它**不**进入 `preempted_reqs` 列表，也**不**放回等待队列。若 victim 就是当前要调度的请求本身，同样结束它并 `break`。
   - 空转时驱逐"已加载但卡住"的请求（`_maybe_evict_stalled_loaded_request`，`scheduler.py:1707`）：victim 若是 unified KV 请求，同样改为结束。
3. **结束与输出**：照抄交接缺失时的调度期报错路径（`_finish_missing_unified_kv_handoff`，`scheduler.py:570-584`）：设 `request.stop_reason = "ukv_preempted"`，放入 `_pending_request_errors` / `request_error_ids`，`finish_requests(request_id, RequestStatus.FINISHED_ABORTED)`。`update_from_output` 对 `request_error_ids` 产出的 `EngineCoreOutput`（`scheduler.py:2598`）目前不带 `stop_reason`，补上 `stop_reason=error_request.stop_reason`。
4. **结果**：API 层最后一个 chunk 为 `finish_reason="abort"`、`stop_reason="ukv_preempted"`（vLLM 的 chat choice 有 `stop_reason` 字段，`chat_completion/protocol.py:101/143`）。D 侧状态由结束路径清理，P 侧由 terminal 释放。
5. 开关：`UNIFIED_KV_PREEMPT_RESUBMIT=1`（consumer 生效，默认开；0 时保持旧行为，便于对照）。

### 1.3 proxy：接续与拼流（`ukv_pair_proxy.py`，不在 vLLM 核心）

现状：P 腿非流式、`max_tokens=1`（`_prefill_payload`:160、`_prefill`:210），D 腿流式，`generate_stream`（`_handle`:237-277）把 D 的 SSE 字节原样透传，不解析。改为：

1. **D 腿解析 SSE**：请求里加 `return_token_ids=true`（首个 chunk 带 `prompt_token_ids`，之后每个 chunk 带增量 `token_ids`，`chat_completion/protocol.py:375`）。逐 chunk 记录：`prompt_token_ids`、累计 `token_ids`、是否已出现过 `content`（推理是否已结束）、usage。转发给客户端前删掉客户端没要的 `prompt_token_ids` / `token_ids` 字段。
2. **识别标记**：最后一个 chunk 若是 `finish_reason=="abort"` 且 `stop_reason=="ukv_preempted"`，不转发该 chunk 和随后的 `[DONE]`，进入接续。
3. **接续请求**（内部两腿用 `/v1/completions` + token id prompt，保证 token 精确）：
   - prompt = `prompt_token_ids + generated_token_ids`；
   - P 腿：`max_tokens=1`、非流式、`kv_transfer_params={do_remote_decode: true}`（同 `_prefill_payload`），可带 `priority`（§1.4）；
   - D 腿：用 P 返回的 `kv_transfer_params`，`stream=true`、`return_token_ids=true`，`max_tokens = 原 max_tokens − 已生成数`，其余采样参数（temperature、top_p、top_k、seed、stop、stop_token_ids、ignore_eos、min_tokens 扣减）照抄；
   - 同一 pair（proxy 本来就 pair-locked）。
4. **把 completions chunk 转成 chat chunk**：保持原 `id` / `created` / `model`。推理状态：首段若还没出现 `content`，接续的文本先作为 `reasoning_content`，直到遇到 DeepSeek V4 的思考结束 token（按 token id 判断，id 从 tokenizer 取），之后作为 `content`；首段若已出现 `content`，全部作为 `content`。
5. **usage**：最终 usage = 原 prompt tokens + 各段生成数之和（客户端视角与未抢占一致）。
6. **重复抢占**：循环，最多 3 次；超限则向客户端返回 abort。
7. **日志**：每次接续写一行（请求 id、第几次、已生成数、P 腿耗时、D 腿首 token 延迟），供 §5 统计。

### 1.4 P：原则上不改；可选优先级

- 原 prompt 已在 store；接续请求在 P 上只算已生成的几百到几千个 token。store 未命中（被驱逐或当初没导出）时 P 整段 prefill，结果仍正确。
- 实测 P 排队 55–78 s。接续请求排到队尾会给用户造成同等时长的停顿。第二阶段给 P 开 `--scheduling-policy priority`、接续请求带更高优先级；需先确认 P 的 unified KV 调度（等待队列、lookahead 放行、`skipped_waiting`）在 PRIORITY 策略下行为正确，第一阶段不启用。

---

## 2. 改动清单

| 位置 | 改动 | 规模 |
| --- | --- | --- |
| `vllm/v1/core/sched/scheduler.py` | `_finish_preempted_unified_kv_request`；两个抢占点按请求类型分流；error 输出补 `stop_reason` | ~60 行 |
| `vllm/v1/unified_kv/config.py` | `UNIFIED_KV_PREEMPT_RESUBMIT`（consumer） | ~10 行 |
| `scripts3m/ukv_pair_proxy.py` | D 腿 SSE 解析、接续两腿、chunk 转换、usage 合并、重复上限、日志 | ~200 行 |
| 调试 | `UNIFIED_KV_DEBUG_PREEMPT_EVERY=N`：D 每 N 步强制抢占一个 unified KV 运行请求（只用于测试） | ~20 行 |
| 测试 | §5.1 / §5.2 | — |

---

## 3. 风险与待确认

1. **结束发生在 `schedule()` 内部**：抢占循环里已从 `running` 摘除 victim 并回退预算；改为结束后，确认 `scheduled_running_reqs`、`req_to_new_blocks`、`num_scheduled_tokens`、`scheduled_spec_decode_tokens` 都不再引用它，且本步构造的 `SchedulerOutput` 里它出现在 `finished_req_ids`、不出现在 `preempted_req_ids`。
2. **PP + 异步调度**：D 是 PP2 + 异步调度 + decode cadence，结束时该请求可能还有在飞的步。`update_from_output` 已对"已结束请求的在飞输出"跳过（`request is None or request.is_finished()`）；需确认在飞步里它的采样 token 不会被转发成额外输出，且 cadence 的 token ring 不残留。
3. **推理状态切换**：首段恰好停在思考结束 token 前后、或多 token（MTP）一次跨过结束 token 时，proxy 的判定要以 token id 为准；用 §5.3 的逐 token 对比覆盖。
4. **`return_token_ids` 在流式 chat 下的行为**：需确认 MTP 下每个 chunk 的 `token_ids` 与文本增量对齐（一个 chunk 可能有多个 token）。
5. **store 导出未完成即抢占**：交接后很快被抢占时，导出可能尚未写完，P 查不到完整前缀会整段 prefill，结果正确，只是慢；统计其比例。
6. **客户端可见语义**：流中间出现一段停顿；`id` 不变；不会出现重复文本。AIPerf 按 ITL 统计，会看到一次大间隔，属预期。

---

## 4. 实施顺序

1. **D 侧带标记结束 + 调试开关**（先单独上线也有价值：抢占不再崩溃，被抢占的请求以 abort 返回）。
2. **proxy 接续**（不开优先级）。
3. 验证（§5）。
4. 可选：P 优先级。

---

## 5. 验证

### 5.1 调度器单测（CPU）

- unified KV 请求在两个抢占点被选中 → 状态 `FINISHED_ABORTED`、`stop_reason=="ukv_preempted"`、出现在 `request_error_ids` 与 `finished_req_ids`、不在等待队列、`update_from_output` 产出带 `stop_reason` 的输出、块被释放。
- 非 unified KV 请求 → 行为与现在完全一致（原有抢占单测全部通过）。
- 开关关闭 → 旧行为。

### 5.2 proxy 单测（假 P / 假 D 的 HTTP 服务）

- 接续 prompt 恰为 `prompt_token_ids + 已生成 token_ids`；`max_tokens` 正确扣减；采样参数照抄。
- 推理状态：首段停在思考中 / 思考后 / 正好在结束 token 上三种情况，输出的 `reasoning_content` / `content` 划分正确。
- usage 合并；连续两次抢占；超限返回 abort；`[DONE]` 只发一次。

### 5.3 端到端正确性（单对，调试开关强制抢占）

- `UNIFIED_KV_DEBUG_PREEMPT_EVERY` 让部分请求在生成中途被抢占，temperature=0：同一批请求与"不抢占"的运行逐 token 对比，记录完全一致的比例与首个分歧位置（PP/批次的数值不确定性可能造成少量分歧，需与"两次不抢占运行之间的分歧率"对照）。
- smoke 三项（`short_fact` / `long_recall` / `store_hit`）在强制抢占下通过。
- P 侧：被抢占请求的冷页随 terminal 释放（P 日志 / P KV 曲线不出现泄漏，`finished_to_freed` 不出现租约超时）。

### 5.4 端到端稳定性与成本

- 常驻比例 0.6（此前 2/2 崩溃）单对 p64 burst 跑完整窗口：0 次 D 崩溃；统计抢占/接续次数、每次接续的 P 腿耗时与首 token 延迟、store 命中情况；吞吐与常驻比例 0.4 对照。
- 默认配置 4 对 p256：确认无回退。

---

## 6. 为什么不在 D 上恢复

1. **核心改动多**：要在抢占时撤销跨节点状态、删交接防止重新装入契约、给恢复后的请求加"全部常驻"（否则 `PartialResidencyManager` 只给 warm 子集分真块、其余标成指向 P 的远端页，而 P 已释放），并把它排除在写回/替换/demand fetch 之外；要从 store 恢复还得给 D 加 store connector。
2. **算的是重复工作**：P 已经算过、store 里也有。D 本地重算约 100K token 不产生任何新输出，"处理的 token 数"变多，但有效吞吐（输出 tok/s）下降。
3. **挤占 decode**：D 的 GPU 忙碌约 95%，decode 对延迟敏感。按约 0.25 ms/token/stage 估算，100K token 的 prefill 要占一个 stage 约 25 s GPU；混进 decode 步（chunked prefill）时，同一 D 上约 12 个正在解码的请求在这段时间里 ITL 会从约 25 ms 涨到数百 ms。把 prefill 从 D 上拿走本来就是 PD 分离的目的。
4. 回到 P 时，P 只算已生成部分（store 命中原 prompt），且不影响 D 上其他请求。
