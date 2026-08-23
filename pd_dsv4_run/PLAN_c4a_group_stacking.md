# Plan: C4A 组堆叠——把每步 ~23 次 `_build_attn_group_metadata` 降到 ~3 次

- **日期**:2026-08-20
- **状态**:P1+P2 已实施(单测对拍 + unified_kv 回归通过;bs=1 精确回归与 A/B trace 待跑)
- **前置**:opt-1(共享 `req_id_per_token`,已落地);staging 双缓冲;detect 单 kernel

---

## 0. 实施记录(2026-08-20)

- **P1**(plan 3.1/3.2):
  - `vllm/v1/worker/block_table.py`:`MultiGroupBlockTable` 新增 `stacked_group_families` 参数,连续同构的 per-layer C4A 组共享 `[G, max_reqs, max_pages]` block table 与 `[G, max_tokens]` slot mapping 大 buffer(`_StackedBufferView` 提供逐组视图,per-group `BlockTable` 调度语义不变);新 kernel `_compute_slot_mapping_grouped_kernel`(2D grid)一次发射算完整家族;`commit_block_table` 家族级一次整块 H2D。
  - `vllm/v1/worker/gpu_model_runner.py`:`may_reinitialize_input_batch` 按"单层 partial(C4A)+ 几何一致"推导家族;`_build_attention_metadata` 通过 `CommonAttentionMetadata.unified_kv_stacked_*` 三字段把家族视图传给 builder。
  - `vllm/models/deepseek_v4/sparse_mla.py` + `compressor_utils.py`:`get_compressed_slot_mapping_grouped` 批量 kernel(kernel 内 clamp -1 哨兵,等价原 host 侧 `clamp(min=0)`);builder 类级共享 buffer + 对象身份缓存(同 opt-1 模式),每步首个 build 发射一次,其余组切片。21 次 kernel + 21 次 fill → 1 + 1。
- **P2**(plan 3.3/3.4):builder 新增 `build_stacked_view`(dataclasses.replace 生成同类型轻量视图);runner 组循环识别家族,代表组一次 build 后 fan-out 视图,成员组的 cm 拷贝/encoder_seq_lens/NULL fill 全部跳过(padded 行的 NULL fill 家族级合并)。gate:无 spec decode、无 ubatch、无 cascade、单 attn group、builder 声明 `supports_stacked_family_build`。
- **验证**:`tests/v1/unified_kv/test_stacked_block_table.py` 6 项对拍(kernel 逐位一致、堆叠 vs 独立 BlockTable 等价、builder 缓存单次发射、视图字段覆盖);`tests/v1/unified_kv/` 全套 450 passed(staging_provider×3 与 capacity_overflow×1 为存量失败,与本次无关);`test_gpu_input_batch`/`test_per_layer_block_tables`/`test_csa_page16_kernels` 通过。
- **e2e 验证(2026-08-20)**:bs=1 `--mode pd` 精确回归两轮——第一轮单样本尾部 EOS 翻转(gate policy 记载的已知噪声形态二:前 6 token 逐位一致、`(B).<EOS>` vs 续写),第二轮 PASS → engine noise,P1/P2 无回归。bench A/B(bs=16):128-token 下 unified TPOT ~500ms 且每请求触发 `IndexError: Unified KV logical page`(存量页边界 fault,stash 后 HEAD 同样 16 次);32-token 重跑避开 fault 后 baseline TPOT 14.4ms,unified HEAD 435ms vs P1/P2 树 368ms(当时均无 peer-fetch)。输出精度粗检:32-token 下 16/16 答案句规范,13/16 字母一致(3 翻转 = 已知噪声形态一)。
- **peer-fetch 修复 + 终局验证(2026-08-20)**:三个 P/D 脚本的 decode 侧环境缺 `UNIFIED_KV_PEER_FETCH`,consumer 侧从不创建 negotiator → 静默 host 路径(TPOT 368ms 的真因;8-18 之所以验证过,应是当时外层 shell 全局 export 过)。修复 + 回归脚本补 warmup 等待环后:bench unified TPOT **368ms → 39.1ms**(9.4×,bs=16/32tok,16/16 无 fault);bs=1 逐 token 精确回归在 4 rank READY(tma=True)后运行,**PASS 零失配**——P1/P2 堆叠 + TMA 快路径组合的精度门通过。


## 1. 动机

Unified KV 的 Milestone 2 设计（`kv_cache_utils.py:_get_kv_cache_groups_uniform_groups`）把 21 个 C4A 层各拆成独立 KV cache group，以支持 per-layer 驻留管理。HMA 的约束是"一组一张 block table"，因此 **21 层 ⇒ 21 组**，每步 `_build_attn_group_metadata` 调用 ~23 次（21 C4A + full + SWA),baseline 只有 ~3 次。

bs=16 trace 实测，与组数成正比的 host 开销：

| 项 | 每步次数(unified) | 每次成本 | 每步合计 |
|---|---|---|---|
| `_compute_slot_mapping_kernel` 发射 | ~26 | ~30–60µs host | ~1.0–1.5ms |
| `get_compressed_slot_mapping` 发射 | ~21 | ~30–50µs host | ~0.6–1.0ms |
| `builder.build()` 本体 ×21 | 21 | ~50–150µs | ~1–3ms |
| `commit_block_table` D2H ×21 | 21 | ~10–20µs | ~0.2–0.4ms |

合计约 **2–5ms/步** 的纯 host 开销，占 unified 步长(32ms)的 6–16%,是 unified vs baseline 步长差(15ms）中除 unified-KV 机制本身外最大的一块。

**关键洞察**:21 个 C4A 组的 build 输入里，只有 `block_table_tensor` / `slot_mapping` / `group_idx` 真正 per-layer，其余全部同构。调用次数降不下去的唯一原因是"每层一张独立 block table"。

## 2. 目标

每步 `_build_attn_group_metadata` 调用从 ~23 次降到 ~3 次（full 组 / C4A 堆叠组 / SWA 组）,C4A 部分一次 build + 一次批量 slot_mapping kernel + 21 个轻量 metadata 视图。**不改变任何 attention/调度语义**,bs=1 回归必须逐 token 精确匹配。

## 3. 设计

### 3.1 堆叠 block table（核心前提）

将 21 个 C4A 组的 block table 从 21 块独立分配改为一张大 tensor 的视图：

```
stacked_block_table: [21, num_reqs, max_pages] (np + gpu 各一份)
group g 的 BlockTable.np/.gpu = stacked[g]
```

- 每个 per-layer group 的 `BlockTable` 对象保留（调度器/HMA 的 per-group 语义不变：独立分配、`num_blocks_per_row`、append/set_entries)，只是底层存储连续化；
- 地址稳定（一次性分配）,CUDA graph 捕获语义不变。

### 3.2 批量 slot_mapping kernel

`_compute_slot_mapping_kernel` / `get_compressed_slot_mapping` 增加组维（grid 加一维或 kernel 内加 group 偏移），一次发射算完全部 21 层。**同时顺带合并 `commit_block_table` 的 21 次 D2H 为一次整块拷贝**（堆叠后免费获得）。

### 3.3 build-once + per-layer 视图

DSV4 builder 新增 `build_stacked()` 路径：

1. 共享部分只做一次：`req_id_per_token`(opt-1 已共享）、哨兵检查、公共字段装配；
2. 批量 slot_mapping kernel 一次产出 `[21, num_tokens]`;
3. 返回模板 metadata；调用侧为每层生成轻量视图对象（同一份共享字段引用，仅替换 `block_table=stacked[i]`、`slot_mapping=batched[i]`、`unified_kv_group_idx=i`)。

下游（flashmla `attn_metadata.block_table[:num_decodes]`、detect、admission `worker_row/patch`）全部无感——它们拿到的仍是"每层一个独立 metadata 对象"。

### 3.4 调用侧改造

`_build_attention_metadata` 的 group 循环中，识别"C4A 堆叠组"（同 backend、同 compress_ratio、仅层名不同的连续 per-layer 组），合并为一次 `build_stacked` 调用，再把视图按层名写入 `attn_metadata` 字典。full 组 / SWA 组 / C128A 组维持原路径不变。

## 4. 实施步骤

1. `BlockTable`/`gpu_input_batch`：支持堆叠分配模式（C4A 组共享底层 tensor，组状态独立）;
2. slot_mapping kernel 组维化 + 单测（与逐组发射逐位对拍）;
3. `commit_block_table` 合并拷贝；
4. builder `build_stacked()` + runner 组循环合并分发；
5. 验证（见第 6 节）。

建议分解为两个独立可验证的 PR 级改动：
- **P1(低风险探针）**：只做 3.2+3.3 的 kernel 合并——保持 21 组结构，但把 21 次 slot_mapping kernel 合成一次批量发射。先拿 ~1ms/步；
- **P2(完整堆叠）**:3.1+3.4,拿到全部收益。

## 5. 风险与缓解

| 风险 | 说明 | 缓解 |
|---|---|---|
| BlockTable 结构改动影响面 | vllm 核心结构，调度/HMA 对其假设多 | 只堆叠 C4A 组；其余组不动；P1 先行验证收益 |
| 堆叠后单行写放大 | `set_entries`/`append_row` 写视图切片，与独立分配等价 | 视图写与独立 tensor 写成本相同 |
| CUDA graph 地址稳定 | 堆叠大表一次分配，地址恒定 | 与现状等价 |
| 多 compression ratio | C4A ratio=4;C128A/full 不堆叠 | 仅合并同 ratio 同 backend 的连续组 |
| 调度器 per-group 分配语义 | 每组的 block 分配/释放仍独立 | 保留 per-group BlockTable 对象与状态，仅共享存储 |

## 6. 验证计划

1. **单元测试**:slot_mapping 批量 kernel vs 逐次发射逐位对拍；堆叠 BlockTable 的 append/set_entries/move_row/swap_row 与独立分配等价性；
2. **bs=1 精确回归**(`--mode pd`)：逐 token 匹配，行为零变化;
3. **bs=4 A/B trace**(bench_pd_ttft_tpot.sh + BENCH_PROFILE_DIR):对比 `_build_attention_metadata` 段时长与暖态步长；
4. **bs=16 trace**：暖态步长目标 32ms → ≤30ms,GPU 占用率 p50 提升。

## 7. 预期收益汇总

| 项 | 每步节省(host) |
|---|---|
| slot_mapping 发射合并(21→1) | ~0.8–1.2ms |
| build 本体合并(21→1，视图分发) | ~1–3ms |
| commit_block_table 合并 | ~0.2–0.4ms |
| **合计** | **~2–4.5ms/步(步长 -6%~-14%)** |

注：绝对收益随 batch token 数增长，bs=16 比 bs=4 更明显。
