# 结果：unified KV 开 MTP 时恢复 P 的 C4A 重排与 D 的 token buffer（2026-11-07）

对应交接文档 `HANDOFF_ukv_mtp_c4a_tokbuf_20261107.md`。两项都已在新分支上修复并在本地 Flash 上验证；之后又恢复了 MTP 下 D 的三条快路径（§5、§6），并在 5 台新 Taiji 节点上做 Pro 的远端验证（§4），途中修了基线分支 PP cadence + MTP 的一个 D 崩溃（提交 6）。

## 1. 代码与产物

| 项 | 内容 |
|---|---|
| worktree / 分支 | `/dockerdata/wt-ukv-mtp-c4a-tokbuf`，分支 `ukv-mtp-c4a-tokbuf`（基于 `ukv-ppb-mtp` 的 `f505df65b3`），未 push |
| 提交 1 | `a04b2ac091` fix(unified-kv): keep the producer C4A permutation on under MTP |
| 提交 2 | `dbc66f2d7e` fix(unified-kv): fill the token buffer once per request under MTP |
| （他人） | `913e0d3066`、`7473c3dff5`：另一会话于 11-08 03:04 / 03:38 提交到本分支（A2 v42 row engine 默认开启、缺失时拒绝启动） |
| 提交 3 | `56b1938ac7` perf(unified-kv): keep the decode-step admission overlap under MTP（§5） |
| 提交 4 | `8e16f84249` perf(deepseek-v4): build the sparse-SWA decode windows grouped under MTP（§5） |
| 提交 5 | `118a3954e8` perf(v1): refresh steady decode attention metadata under MTP（§6） |
| 提交 6 | `024f79c2c0` fix(pp): read the drafts the cadence step verifies on the host（§4.3） |
| 冻结树 | `/dockerdata/ppbubble_val/tree_frozen_ctb3`（提交 2）、`tree_frozen_ctb4_pre`（`7473c3dff5`）、`tree_frozen_ctb7`（提交 5）、`tree_frozen_ctb8`（= 分支顶端 `024f79c2c0`，.py 聚合哈希 `3125c8afc3b4e7d5660572b5b1c883ab`）、`tree_frozen_ctb8_base`（`7473c3dff5` + 提交 6）；`_ext` 都指向 `ext_ctb2` |
| 新 ext | `/dockerdata/ppbubble_val/ext_ctb2`（只换了 `unified_kv_detect.*.so`，带 `tokbuf_fill_per_request` 标志）；`ext_atrex` 未动 |
| 脚本 | `/dockerdata/ppbubble_val/ctb/`：`build_tree.sh`（从 worktree 刷新冻结树）、`queue_ctb.sh` / `queue_ctb2.sh`（本地用例）、`cmp_outputs.py`、`fetch_volume.py`、`race_probe.py` |

### 1.1 C4A 重排（提交 1）

`producer_c4a_permutation_active(vllm_config, kv_cache_config)`：开投机时不再一律禁用，只在“草稿层落在被重排的 C4A 组里”时禁用。草稿层按 MTP 的命名规则识别（层号 ≥ 目标模型 `num_hidden_layers`）；非 MTP 的投机方法仍禁用。scheduler 用全局 KV 组、worker 用本 stage 的投影，worker 看到的层是 scheduler 的子集，所以只会出现“scheduler 关、worker 开”（无害），不会出现反过来导致 digest 缺失。DSv4 的 MTP 层只有 `model.layers.<N>.attn.swa_cache`，在滑窗组，重排生效。

### 1.2 token buffer（提交 2，交接文档的方案 B）

- fill：同一请求的多行（MTP 下 1+k 行，连续）由“首行”的线程块统一处理，其余行的块直接返回。各行的缺失 token 按“行序、列序”合并、去重（共享内存里的开放寻址集合，借用排序数组），最多取 `min(slots, width)` 个，然后一次选淘汰槽、一次拷贝。结果与“逐行顺序填充”完全等价，但同一 token 只插一次。一请求一行时行为不变。
- detect：LRFU 下多行命中同一条目时，用 `atomicExch(last)` 保证本步只刷新一次 score（LRU 本来就是幂等写）。
- `reference_detect` / `reference_fill` 同步为新语义；去掉 `gpu_model_runner` 的启动拒绝，改为：开投机但扩展没有 `tokbuf_fill_per_request` 标志时拒绝启动，防止新树配旧 .so 时静默写坏。

## 2. 测试

- `tests/v1/unified_kv/test_c4a_permutation.py`：50 passed（新增：草稿层为滑窗时开、为 C4A 时关；每个 stage 的 worker 不会拒绝 scheduler 接受的情况；非 MTP / 无 KV 配置时关）。
- `test_token_buffer_kernels.py` + `test_token_buffer.py`：141 passed（原 125 个不变；新增 16 个：每请求 3 行、top-k 高度重叠，CUDA 与参考实现逐字节一致，含 LRU/LRFU、DSv4/DSv3.2、映射补零的填充行、merged detect+fill）。
- 竞争的直接证据（`ctb/race_probe.py`，检查“每个本步填入的槽位，其 KV 字节 = 该 tag 的 staging 字节，且无重复 tag”）：旧 `ext_atrex` 160/160 个用例违反（字节不对应），新 `ext_ctb2` 0/160。
- `tests/v1/unified_kv/` 中另有 7 个失败（`test_config.py` 4 个、`test_split_attention.py` 2 个、`test_staging_registry.py` 1 个），在未改动的 `tree_frozen_mtp1` 上同样失败，与本次改动无关。

## 3. 本地 Flash 结果（P/D 各 PP2×TP2，MTP k=2，D cadence；准确率 3 条×2 次 + 64 并发 decode 负载 96 请求）

| 用例 | C4A | tokbuf | tok/s | TPOT 均值 / p90 (ms) | 错误 | 接受长度均值 | 说明 |
|---|---|---|---|---|---|---|---|
| CTB_A0 | 关 | 关 | 1593.8 | 25.21 / 29.71 | 0 | 2.58 | 基线 |
| CTB_A1v | 开（逐槽校验） | 关 | 1597.7 | 25.48 / 30.36 | 0 | 2.62 | 96 请求重排，48,410 槽交换，释放 1,810 块，mismatch 0 |
| CTB_A1 | 开 | 关 | 1602.9 | 24.89 / 29.26 | 0 | 2.55 | 释放 1,875 块 |
| CTB_B0 | 关 | 关 | 1581.9 | 25.81 / 30.82 | 0 | 2.56 | 带 miss record 的基线 |
| CTB_B256 | 关 | 256 | 1595.0 | 25.11 / 29.75 | 0 | 2.56 | 命中率 92–96%，fill_mismatch 0 |
| CTB_C256 | 开 | 256 | 1553.8 | 25.35 / 29.94 | 0 | 2.58 | 两项同开 |
| CTB_B256f | 关 | 256 | 1627.4 | 24.76 / 29.54 | 0 | 2.58 | 最终树（ext_ctb2 + 启动检查）复验 |
| CTB_R0 | 关 | 关 | 1754.2 | 24.95 / 29.80 | 0 | 2.61 | store + early install（接近远端配置） |
| CTB_R256 | 开 | 256 | 1719.4 | 24.95 / 30.03 | 0 | 2.60 | 同上 + 两项同开；C4A mismatch 0，tokbuf 命中 95.8% |

- 正确性：两项开启后贪心输出与基线的分叉程度和两次基线之间相当（12K 样本的首 token 本身就在两种取值间翻转，首 token 来自 P，与 D 的 buffer 无关）；接受长度不变。
- token buffer 的收益在 P 侧拷贝负担：D 每请求每步仍需远端取的页（各层、各 rank 合计）从 203.6 降到 98.7（−52%），远端 token 从 7,259 降到 541（−93%）；store + early install 配置下 202.2 → 82.9（−59%）。本地单步 TPOT 差异在噪声内，与 §5.6 的预期一致。
- C4A 的收益是 P 侧 warm release 后整块回收（每 96 请求约 1,800 块），本地负载下 P 不缺显存，吞吐无差异；收益要在 P 显存紧张的远端 p128 上体现。

## 4. 远端 Pro（5 台新 Taiji 节点，11-08）

原 8 台仍归另一会话，未动。新节点全是 8×H20-3e，ukv3m venv 一致：

| 主机 | 角色 |
|---|---|
| 28.12.26.15 + 28.12.25.88 | 对 px（A + B） |
| 28.12.25.181 + 28.12.131.87 | 对 py（A + B；131.87 的 8100 被 code-server 占用，故作 B） |
| 28.12.128.37 | 空闲（无 venv / aiperf / 树） |

每对是一套 P/D（各 PP2×TP4，stage k 在主机 k，MTP k=2，D cadence，Mooncake store + early install），即 `run_3m_mtp.sh` 的 mode 3。脚本在本地 `/dockerdata/ppbubble_val/ctb/remote/`：`run_pairs.py`（`run_4p4d.py` + `--pairs`）、`ab_driver2.sh`、`pull_ab.sh`、`smoke_only.sh`、`smoke_rep.py` / `smoke_rep_only.sh`，mode env `common_mtp_base.env`（两项都关）、`common_mtp_ctb.env`（两项都开）、`common_mtp_tb.env`（只开 tokbuf）。

### 4.1 正确性

第一轮里 py（新树、两项都开）的 smoke 挂了 `store_hit_answer`：reset 后从 store 取回 21,760 / 21,821 token 的那次回答成了第 1000 条（棕色）而非第 1001 条（灰色）；同一请求首次（冷 prefill）答对。排查：

| 运行 | 树 | C4A | tokbuf | 结果 |
|---|---|---|---|---|
| 两对 gate、px 第一轮 | 基线 | 关 | 关 | 3 次通过 |
| iso A | 基线 | 开 | 关 | 通过 |
| iso B | 新 | 关 | 关 | 通过 |
| iso C | 基线 | 关 | 开 | 通过 |
| `smoke_rep`（10 组不同记录表与题号，各冷 + store 命中） | 新 | 开 | 开 | 20/20 正确，每次 store 命中 21,760 |

失败只出现过一次，同配置 20 次全对，判断为近似平票的翻转（同一表里第 1000 条也是常见颜色，首次回答的推理长度已比别的题长），不是系统性的错位读取。之后每轮 A/B 的 smoke 仍会再测这道原题。

### 4.2 第一轮 A/B 作废

px 的基线一侧（基线树、两项都关）在 profiling 开始 15 s 后 D 崩溃：`_get_draft_token_ids_cpu` 里 `assert isinstance(self._draft_token_ids, torch.Tensor)`。aiperf 的 warmup 请求只要 1 个输出 token，D 直到 profiling 才真正跑投机步；崩溃前 D 刚 JIT 了随机采样的 rejection kernel（模型 generation config 默认 temperature 1.0）。gate 用同一树同一配置没崩，说明是时机相关的。

### 4.3 PP cadence + MTP 的草稿 host 拷贝（提交 6）

原因在基线分支的 `c766366726`（PP cadence 下的 MTP）：cadence 下第 S 步验证的是 S − pp_size 步的草稿，装载 ring entry 时换上了它的 device 草稿、并把它的行映射设为 `prev_req_id_to_index`；但 host 草稿拷贝的请求 id（`_draft_token_req_ids`）仍是本 stage 上一步——另一个 phase batch——留下的。只要 batch 需要 output token ids（penalty、bad words、thinking budget、logits processor），`_sample` 就会把另一个 batch 的草稿按行套用；entry 没有活行时则直接断言失败、D 挂掉。

修复：最后一个 stage 在本步本来就把草稿拷到 host 时，另拷一份到每个 entry 自己的 pinned 缓冲（pp_size + 1 个槽轮转），连同本步的请求 id 存进 `PPSpecState`；装载 entry 时一并装上这些请求 id，`_get_draft_token_ids_cpu` 在它们仍是当前值时读 entry 的拷贝。结构化输出的 deferred 路径（`take_draft_token_ids` 在下一步 `execute_model` 之后调用）因此也拿到下一步真正要验证的草稿。新增单测在旧代码上复现“拿到另一 batch 的草稿”。A/B 两侧都带此修复：基线 `tree_frozen_ctb8_base`（`7473c3dff5` + 提交 6，远端 `ctb_base2`，哈希 `61759011…`），新 `tree_frozen_ctb8`（= `024f79c2c0`，远端 `ctb_new2`，哈希 `3125c8af…`）。

### 4.4 A/B

`ab_driver2.sh`：agentx p32、900 s（warmup 约 1,200 s），两对同时跑一侧，第二轮互换；基线 = `ctb_base2` + 两项都关，新 = `ctb_new2` + 两项都开（含提交 3–5 的快路径）。结果在本地 `ctb/remote/runs/ctb2_r{1,2}_p{x,y}/`。

| 侧 | 对 | 窗口输出 tok/s | aiperf 输出 tok/s | TTFT (s) | ITL (ms) | 完成请求 | D 每轮 (ms) | 接受长度 | P KV 占用 |
|---|---|---|---|---|---|---|---|---|---|
| 基线 | px（第 1 轮） | 354.5 | 234.1 | 13.8 | 24.2 | 259 | 55 | 2.35 | 0.45 |
| 基线 | py（第 2 轮） | 351.7 | 235.8 | 13.2 | 24.4 | 261 | 56 | 2.33 | 0.46 |
| 新 | py（第 1 轮） | 392.5 | 248.6 | 15.5 | 18.7 | 289 | 42 | 2.35 | 0.40 |
| 新 | px（第 2 轮） | 395.8 | 249.4 | 15.0 | 18.5 | 291 | 42 | 2.38 | 0.41 |

- 互换后两侧数字几乎不动，差异来自代码而非机器。四次都 0 错误、0 取消，decode / prefill 日志无 Traceback，四次 smoke（含原失败题）全过。
- D：ITL 24.3 → 18.6 ms（−23%），每轮 55.5 → 42 ms；接受长度不变。窗口吞吐 353 → 394 tok/s（+12%），完成请求 +12%。
- TTFT 13.5 → 15.3 s（+13%）：P 一直满载（GPU 100%，有排队），闭环 32 并发下 D 更快、会话下一轮来得更早，P 的排队随之变长；P 的 KV 占用反而降了（0.45 → 0.40，C4A 重排后 warm 页整块回收）。要压 TTFT 得在 P 侧加算力或调 P/D 配比，与本次改动无关。

## 5. D 的 steady-decode 快路径与 sparse-SWA decode 组（提交 3、4，11-08）

### 5.1 改动

- **快路径（提交 3）**：开 MTP 时 D 在草稿前向之前做一次完整的 admission drain（等尾部各层的 admission 与 writeback 全部结束），理由是“草稿会读还在被 patch 的块表”。但 admission / writeback 只 patch partial（C4A）组的块表，草稿只读它自己 KV 组的块表；DSv4 的 MTP 层只有滑窗缓存。这次 drain 让每步在前向刚结束就等待尾部 admission（不开 MTP 时这部分与采样、草稿、引擎往返重叠），并且把 writeback 全部 retire，下一步开头的“行不变则推迟 retire”永远无事可推。现在 consumer 只在草稿所在组是 partial（或不确定）时才 drain，producer 保持原样；`_unified_kv_rows_stable` 接受“每请求 1 个新 token + 其草稿”的纯 decode 步。
- **sparse-SWA decode 组（提交 4）**：分组 kernel 一次 launch 填好所有同 spec 滑窗 builder 的缓冲、免去每个 builder 的 host 侧 token 映射，但原来只支持“每请求 1 个 token”，开投机时 runner 不建组。现在支持统一的 query 长度 q：token t 属于请求 t // q，位置 seq_len − q + t % q；host 侧检查“定步长前缀 + 末尾空请求”，草稿数不齐时回落到逐 builder 路径。草稿模型用的是自己的 builder，不会进组。

### 5.2 结果（本地 Flash，P/D 各 PP2×TP2，MTP k=2，C4A + 256 槽 token buffer，64 并发 decode 负载）

基线为分支在 `7473c3dff5`（另一会话的两个提交之后、提交 3/4 之前）的精确树 `tree_frozen_ctb4_pre`（.py 哈希与 `git archive` 一致）。

| 配置 | tok/s | TPOT 均值 / p90 (ms) | 接受长度 |
|---|---|---|---|
| 基线 ×2 | 1609.1 / 1558.5 | 25.14 / 29.9–30.3 | 2.57–2.60 |
| 只开 SWA 组 | 1636.5 | 24.56 / 29.26 | 2.59 |
| 只开快路径 | 1757.7 | 22.21 / 26.59 | 2.52 |
| 两项都开 ×2 | 1804.7 / 1831.4 | 21.64–21.78 / 26.1–26.4 | 2.58–2.63 |

- 两项合计 TPOT −14%（25.1 → 21.7 ms），吞吐约 +15%；绝大部分来自快路径。全部 0 错误，接受长度不变，贪心输出分叉与基线自身相当。
- 不开 MTP 的回归（`L0_ctb4`）：1468.9 tok/s、TPOT 28.0 ms，与父会话同用例（1462.6、28.2 ms）一致。
- 单测：`test_flashmla_sparse.py`、`test_worker_placement.py` 全过（新增 MTP 布局的分组与逐 builder 逐元素一致、草稿数不齐时拒绝、快路径判定、草稿 drain 判定）；`test_per_layer_block_tables.py` 的 29 个 steady-decode 用例在改动前的树上就失败（fixture 缺 `has_drafter`），提交 5 修好了 fixture。

## 6. steady-decode 注意力元数据复用（提交 5，11-08）

- 原条件要求“每请求 1 个 token 且无草稿模型”。现在接受统一的 query 长度（1 + k），布局键加上 query 长度；草稿模型须为 `EagleProposer`，并且 refresh 也返回给草稿用的 `CommonAttentionMetadata` 视图（草稿会改写它，复用的 plan 里存一份、每步给拷贝）。
- indexer 的 decode 段抽成 `_build_decode_metadata`，MTP 下 refresh 直接重建 decode 段并替换 `slot_mapping`、prefill chunk 等少数字段，flattened 与 native 两条路径都与完整 build 逐元素一致。
- 本地 Flash（同 §5.2 配置）：refresh 生效 782 步、完整 build 18 次；`VLLM_STEADY_DECODE_REFRESH=0` / 默认 各两次，TPOT 22.18 / 21.99 vs 21.26 / 21.30 ms（约 −4%）。不开 MTP 的 `L0_ctb7` TPOT 28.2 ms 不变；store + early install 的 `CTB_R256_ctb7` 1803.5 tok/s、TPOT 23.41 ms。
