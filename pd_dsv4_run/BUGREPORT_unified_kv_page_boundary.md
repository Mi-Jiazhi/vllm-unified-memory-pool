# Bug Report: Unified KV decode 原生页被错误淘汰并抓取，导致 peer-fetch 越界崩溃

- **日期**:2026-08-20
- **状态**:根因已定位，修复方案待评审
- **影响范围**:Unified KV P/D 模式，一切"生成长度越过 prompt 最后一页"的长生成工作负载
- **严重级别**:高 —— 触发即整个 TP 组 abort，且伴随 decode 侧 KV 数据丢失

---

## 1. 症状

在 P/D + Unified KV 模式下运行长生成工作负载(bs=16、`ignore_eos`、max_tokens=2048)时,decode 引擎在生成约 10–24 个 token 后必然崩溃:

```
RuntimeError: Unified KV peer fetch faulted on at least one TP rank this step
(local fault: (5, 185)); aborting the whole TP group together instead of
leaving siblings deadlocked on a collective.
```

- fault 码 5 = `UKV_FAULT_BAD_LOGICAL_PAGE`,detail 185 = 越界的逻辑页号;
- 同一位置、同一 fault 码,在以下两种实现下完全复现:
  - 当前路径(detect CUDA kernel + staging 双缓冲 arena);
  - legacy 路径(`UNIFIED_KV_DETECT_CPP=0` + `UNIFIED_KV_STAGING_PARTITIONS=1`)。
- 回归测试(max_tokens=32)从不触发 —— 短生成到不了边界。

## 2. 背景机制

- KV cache 分页:**1 页 = 16 压缩 token = 64 原始 token**。prompt 11817 原始 token ≈ 2955 压缩 token ≈ **185 页**(页 0–184)。
- P/D 部分驻留:producer(prefill 侧)持有 prompt 全部 185 页;decode 侧只保留小 warm 集(预算 32 页),其余页用时再从 producer 抓取(peer-fetch)。
- **row(block table 行)**:decode 侧每请求一行数组,元素 i 表示逻辑页 i 的本地物理块。值 ≥ 0 为本地驻留,值 = -1 为 remote(需抓取)。`len(row)` = 请求横跨页数,handoff 时 185,**随生成增长**(2048 token 后 ≈ 217)。
- **worker LRU**(`vllm/v1/unified_kv/worker_lru.py` + C++ 镜像 `csrc/unified_kv_lru/unified_kv_lru.cu`):每层每步决定哪些 miss 页从 producer 安装(install),以及装新页时把哪个旧驻留页淘汰(evict/victim)。
- 安全线 `prompt_logical_pages`(= producer 实际拥有的页数,应为 185):
  - `plan()` 中仅 `page_id < prompt_logical_pages` 的 miss 允许抓取;
  - 淘汰候选参照。

## 3. 根因

### 3.1 错误公式

`worker_lru.py:174-176` 与 `unified_kv_lru.cu:248-251` 中:

```python
prompt_logical_pages = min(len(row), ceil(prompt_len / tokens_per_page))
```

代入:`prompt_len = 11817`(**原始** token),`tokens_per_page = 16`(**压缩** token 页):

```
ceil(11817 / 16) = 739   ← 单位不匹配:原始 token ÷ 压缩页大小,正确值应为 185
```

### 3.2 故障展开(四步)

1. **初始恰好正确**:handoff 时 `len(row) = 185`,`min(185, 739) = 185`,安全线恰好等于正确值。这就是短生成(回归 32 token)从不触发的原因。
2. **安全线漂移**:decode 持续生成,`len(row)` 增长(186…217),`prompt_logical_pages = min(186+, 739)` 从 185 漂到 217。`page_id >= prompt_logical_pages` 保护失效:页 185(decode 原生页)从"禁止抓取"变为"允许抓取"。
3. **淘汰丢数据**:页 185 不在保护集 `{0..9, 184}` 中,是合法 victim。admission 压力下 LRU 将其逐出(row[185] → -1)。该页的 KV 是 decode 自己生成的内容,**全世界只此一份**,淘汰即永久丢失。
4. **抓取越界崩溃**:后续 top-k 选中页 185 → detect 见 -1 → 判 remote → 向 producer 请求页 185 → producer 页表仅有 185 页(0–184)→ `185 >= 185` → `UKV_FAULT_BAD_LOGICAL_PAGE(5, 185)` → TP 组共识 abort。

### 3.3 为什么 fault detail 恒为 185

页 185 是**第一个 decode 原生页**(原始 token 11840 起)。`prompt_len` 取自 `input_batch.num_prompt_tokens`(原始 token),而页的 `tokens_per_page` 是压缩单位(16)——`prompt_logical_pages` 本应等于"producer 可服务页数"(压缩 prompt token 2955 ÷ 16 = 185),公式的单位错误使该值等于 `min(len(row), 739)`,随 row 增长失真。

## 4. 证据链

| 证据 | 内容 |
|---|---|
| 复现 A(当前路径) | bench bs=16 × 2048 token,17 处 `local fault: (5, 185)`,引擎崩溃,7/16 请求完成、9 失败 |
| 复现 B(legacy 路径) | 关闭 detect kernel + 单缓冲 arena,同一位置同一 fault,排除新代码嫌疑 |
| 页号核算 | 11817 原始 token ÷ 64(每页原始 token)= 184.6 → 185 页;页 185 起于原始 token 11840,确为首个 decode 原生页 |
| 短生成豁免 | 回归 max_tokens=32 通过:初始 `min(185, 739) = 185` 恰好正确,且低 admission 压力下页 185 未被逐出 |

## 5. 修复方案

### 修复 1:让 `prompt_logical_pages` 恒等于 185(不随 row 漂移)

`prompt_lens` 全链路仅流入 `sync_row` 的这一个公式(已核实 Python/C++ 无其他消费者)。在 flashmla 的两个 admission 调用点(`_forward_decode_split` 的 pipeline submit 与 `_admit_worker_pages_fast`),把 prompt_lens 换成**压缩单位**:

```python
prompt_len_compressed = (prompt_len + compress_ratio - 1) // compress_ratio
# 11817 → 2955
```

公式变为 `min(len(row), ceil(2955/16)) = min(≥185, 185) = 185`,恒成立。生成开始前与现状完全等价(原 min(185,739)=185),**不影响现有回归 fixture**。

### 修复 2:decode 原生页永不淘汰

`plan()` 的 victim 候选过滤(Python `worker_lru.py` candidates 生成式、C++ `unified_kv_lru.cu:399-403`)增加:

```python
victim_page < state.prompt_logical_pages
```

页 ≥ prompt_logical_pages 的 KV 只存在于 decode,淘汰它既丢数据又必然引发后续越界抓取,本就不该进入 LRU 淘汰域(它在 warm budget 语义之外,随请求结束自然释放)。

## 6. 验证计划

1. **单元测试**:构造 prompt=11817、row 增长到 200+ 的场景,断言 ①`prompt_logical_pages == 185`;②页 ≥185 不出现在 victim 列表;③页 ≥185 的 miss 走 fallback(transient),不产生 install remap;
2. **bs=1 精确回归**:fixture 逐 token 匹配不变;
3. **2048-token 长生成 bench 复跑**(此前必崩场景):16/16 完成,无 peer-fetch fault;
4. 顺带完成 baseline vs unified 的 TTFT/TPOT 全量对比。

## 7. 备注

- 本 bug 与近期的 detect CUDA kernel 化、staging 双缓冲、TMA 默认化均无关(legacy 路径同样复现)。
- 附带观察:被淘汰的 decode 原生页在崩溃前已经造成了**静默的 KV 数据丢失**;即使不崩溃,若该页以 stale 正值被读到,可能产生更难察觉的输出错误。修复 2 同时堵住这一面。
