# DSV4 staging：默认按 token 寻址，按页路径改用每步页数上界

适用范围：把本地 `unified_kv_deepseekV4_flash` rebase 到上游 `origin/unified_kv_deepseekV4_flash`（本地分支 `transfer_opt`，`45aa992b85`）时，“staging decode 行数”这一处语义冲突的最终解法。

rebase 计划会先把本地分支和上游做一次合并，作为参照结果，本文的改动就实现在这次合并里。之后逐个重放压缩后的里程碑；重放到 M4（10-27 那组提交压缩而成，包含 `47a35d0014`）时，直接取参照合并里的版本。

## 0. 决策

1. **DeepSeek V4 的 consumer 默认按 token 寻址。** `UNIFIED_KV_STAGING_ADDRESSING` 未设置时解析为 `auto`：DSV4 且前置条件满足时用 token，其余情况用 page。显式设置 `token` 时，仍沿用上游的校验：前置条件不满足就启动失败。
2. **按页路径的行数取 `max_num_seqs`，不再按 CUDA graph 捕获档位补齐。** 这条规则同时适用于 V3.2、MiniMax M3，以及显式选择按页的 DSV4。DSV4 的按页路径学 V3.2，每步向资格检查传入页数上界，这样补齐出来的空请求就不再占用容量。
3. **字节预算只作上限，不再用来反推行数。** 采用本地 `47a35d0014` 的语义：`UNIFIED_KV_STAGING_MAX_BYTES` 未设置时按需求精确定容；设置了但不够用时，启动即报错。
4. 本地 `47a35d0014` 里“补齐到捕获档位”的那部分（`max_decode_rows_per_step`）被第 2 条取代，不进入合并结果。

## 1. 原理

staging arena 的容量可以拆成两个因子相乘：

- **批维度**：一次 decode step 最多要同时服务多少个请求；
- **单请求占用**：每个请求在一个层事件里最坏需要多少字节。

**按粒度区分的两种方案。**
- 按页寻址时，单请求占用的上界是“被选中的页数 × 整页大小”。
- 按 token 寻址时，只为被选中的 token 行分配空间，外加 K 个整页。保留这 K 个整页的原因是，只有整页才能被准入 decode 端的常驻页池，后续的 step 才能在本地命中；零散的行只对当前这一步有效。

所以按 token 寻址缩小的是“单请求占用”这个因子，与批维度无关。

**运行时资格检查。** 每一步都要比较“本步需求的上界”和 arena 的容量。这个上界有两种求法：
- 按每个真实请求自身的页数（或行数）求和：CUDA graph 补齐出来的空请求序列长度为 0，贡献也是 0。arena 只要覆盖 `max_num_seqs` 个最坏请求即可。
- 按“补齐后的查询行数 × 单请求最坏值”计算：补齐会凭空放大需求，arena 必须按补齐后的档位定容，否则会被拒绝。在 strict 模式下这表现为 fault。

**字节预算反推行数的问题。** 先定字节、再反推能服务多少行，得到的行数与实际并发无关。真实并发一旦超过反推出来的行数，就会被拒绝，而且这和补齐与否无关。所以行数必须来自调度器的并发上限。

## 2. 现状

| 路径 | arena 行数来源 | 资格检查的上界 | 是否受补齐影响 |
|---|---|---|---|
| 上游 DSV4 按页 | `STAGING_MAX_DECODE_ROWS=0` 时按 512 MiB 预算反推，Flash 上是 107 行 | 补齐后查询行数 × 512 页（`flashmla.py` 没有传 `step_page_bound`） | 是。p128 下 105 个请求补齐到 112 行，触发 fault 1002 |
| 上游 DSV4 按 token | `STAGING_MAX_DECODE_ROWS` 或 `max_num_seqs` | `min(补齐行数 × R, step_row_bound)`，后者来自 `_step_staging_rows_bound` | 否 |
| 上游 V3.2 按页 | 按预算反推 | `step_miss_page_bound`（`sparse_mla_split._staging_claim`） | 否。但真实并发超过反推行数时仍会被拒绝 |
| 本地 `47a35d0014` | `min(max_num_seqs × (1+spec), max_num_batched_tokens)` 补齐到捕获档位 | 同上游 DSV4 按页 | 靠多分配来规避 |

**补齐项为什么贡献 0。** 上游 `flashmla.py` 的 `_pad_request_sequences` 会把补齐部分的 `seq_lens_cpu` 填成 0。`step_staging_rows_bound` 和 `step_miss_page_bound` 都按 `min(单请求最坏值, ceil(长度 / page_block))` 逐个请求求和，所以长度为 0 的请求贡献 0。

**单请求占用。**
- 按页：`min(index_topk × (1+spec), max_logical_pages)` 页。
- 按 token：`R = min(topk × (1+spec) + 15K, 页数 × 16)` 行，即上游 `staging_rows_bound`；事件行容量为 `行数 × R + 15`，槽位数为 `ceil(事件行容量 / 16)`。

DSV4 Flash 的参数是 `index_topk=512`，hot K 默认为 4，所以 R = 572 行；按页时最坏是 512 页 × 16 = 8192 行。槽位大小为 9792 B（16 个 576 B 的值行加 16 个 8 B 的 scale 行，补齐到 9792 B）。用上游 Pro 的实测参数（topk 1024、K=4、`max_num_seqs=64`）代入这个公式，得到每分区 42,467,904 B，与上游结果文档里“8 分区 339,743,232 B”逐字节一致。

**DSV4 Flash 每分区的大小**（推算值）。开启 worker 页放置时，实际预留量还要乘以 `UNIFIED_KV_STAGING_PARTITIONS`，默认是 8：

| max_num_seqs | 上游按页（预算反推） | 新按页（行数取 max_num_seqs） | 按 token（K=4） |
|---|---|---|---|
| 16 | 511.6 MiB | 76.5 MiB | 5.4 MiB |
| 64 | 511.6 MiB | 306.0 MiB | 21.4 MiB |
| 115 | 511.6 MiB（少 8 个真实请求） | 549.8 MiB | 38.4 MiB |
| 128 | 511.6 MiB（少 21 个真实请求） | 612.0 MiB | 42.7 MiB |

**上游按 token 的实测收益**，见 `profile_analysis/ukv_dsv4_mode9_token_staging_results.md`，平台为 DSV4-Pro-L31：
- 8 分区 arena 从 4.25 GB 降到 0.34 GB；
- D 端 KV 池从 12.71 GiB 回到 16.36 GiB；
- 按 token 与按页的 ITL 相差 −0.2%～+0.4%；
- mode 9 的拷贝字节是 mode 6 的 25.8%～27.3%；
- hot K=4 与 lru 的 ITL 相差在 ±0.4% 以内；bs48 时每层事件缺页的 p90，hot 为 737 页，lru 为 1044 页。

## 3. 设计

### 3.1 DSV4 默认按 token

- **取值。** `UNIFIED_KV_STAGING_ADDRESSING` 的取值扩展为 `auto | page | token`，默认 `auto`。
- **`auto` 的解析规则**：在每个 D worker 进程里解析一次。
  - 判断模型：所有部分驻留 C4A 主 cache 的 KV spec 都是 `model_version="deepseek_v4"` 时视为 DSV4，否则一律解析为 page。V3.2 和 MiniMax M3 的行布局不是 V4，所以不受影响。
  - 前置条件：沿用上游的 `_validate_staging_addressing`。
    - copy mode 9：默认已经是 9。
    - 守恒池：默认开启。
    - worker 页放置：本地的 DSV4 Unified KV 启动脚本（如 `run_unified_kv_pd_longbench.sh`、`bench_pd_ttft_tpot.sh`）已经显式设置了 `UNIFIED_KV_PAGE_PLACEMENT=worker`。
    - hot 淘汰策略且 K > 0：这是唯一需要改默认值的条件，默认是 lru。
  - 提议：在 DSV4 consumer 上，如果 `UNIFIED_KV_EVICTION_POLICY` 未设置，就把它一并解析为 `hot`（K 默认 4）。
  - 如果显式设成了 `lru`，或者其他前置条件不满足，就解析为 page，并输出一次 warning 说明原因，不让启动失败。
- **解析时机。** 必须在 D worker 进程里所有读取者之前完成。读取者包括：
  - `gpu_worker` 里的显存预留估算；
  - `peer_fetch_negotiation` 创建 `PeerFetchSession` 时，`token_staging` 决定了注册请求里的 `staging_addressing`；
  - `WorkerLru(token_staging=...)`；
  - `worker_placement`；
  - `staging_registry` 的注册；
  - `flashmla.py` 运行时的判断。
- **实现方式。** 解析完成后，用 `dataclasses.replace` 生成新的配置，替换掉进程内缓存的那份 `_CACHED_CONFIG`。这需要新增一个覆盖接口，配合现有的 `reset_unified_kv_config_cache` 使用。在解析之前，`token_staging` 对 `auto` 返回 False，也就是按页处理，这是安全的默认值。
- **P 端不需要任何配置。** P 端按 D 注册请求里的 `staging_addressing` 选择引擎：`peer_fetch.py` 里有 `registration.get("staging_addressing")`，`unified_kv_mps_worker` 再把结果回报到 caps 里。D 端的 `mark_ready` 会校验 copy mode 9、V4 行布局和 `staging_addressing=token`，不匹配就拒绝配对。这一点不变。

### 3.2 按页路径：行数取 max_num_seqs，DSV4 补上每步页数上界

- **行数来源**统一由 `resolve_staging_decode_rows(vllm_config)` 决定：`STAGING_MAX_DECODE_ROWS` 大于 0 时用它，否则取 `min(max_num_seqs, max_num_batched_tokens // (1 + num_speculative_tokens))`。
  - 两种寻址方式共用这一个函数。
  - 显存预留（`gpu_worker`）和 arena 注册（`gpu_model_runner`）必须调用同一个函数。
  - 这个函数返回的是请求数，不再乘以 (1+spec)，也不再补齐到捕获档位。
- **投机解码。** 改为把 `num_speculative_tokens` 透传给 `compute_staging_geometry`，预留和注册两处都要传。按页时它乘到每个请求的选中页数上，按 token 时乘到 topk 上。现在两边都没有传：上游按 token 定容时不计入 spec，而运行时检查按 `num_decode_tokens // num_decodes` 计入了，所以开启 MTP 时 arena 会偏小。
- **`compute_staging_geometry` 的改动：**
  - 删除按页路径里“`max_decode_rows == 0` 时按预算反推”的分支，改为要求 `max_decode_rows > 0`；
  - `staging_max_bytes: int | None`：为 None 时 `cap_pages = required_pages`，否则按字节上限检查。两条路径一致；
  - 按 token 路径里 `decode_rows = max_decode_rows`，回退到 `max_num_seqs` 的逻辑交给 resolver 负责。
- **DSV4 的按页路径**（上游 `flashmla.py` 构造 `submit_kwargs` 的地方）：在不是按 token 寻址时，传入 `step_page_bound = step_miss_page_bound(压缩后的长度, num_decode_tokens // num_decodes, topk, block_size)`。
  - 压缩后的长度用 `-(-n // compress_ratio)` 计算，写法和按 token 路径的 `_step_staging_rows_bound` 一样，并且按 step 做 memo。
  - 如果 arena 有分区 span（`next_span` 存在），同时传入 `staging_units = arena.units_for_pages(bound)`，与 V3.2 的 `_staging_claim` 保持一致。执行时要核对 DSV4 的 arena 是否启用了 units。
  - 改完以后，资格检查变成 `min(补齐行数 × 512, step_page_bound)`，补齐项贡献 0，arena 覆盖 `max_num_seqs` 个最坏请求就够了。

### 3.3 与 rebase 两侧的关系

- **从上游保留：**
  - page 和 token 两套几何公式；
  - `staging_addressing_kwargs`。由于行数改为显式传入，它的 `max_num_seqs` 参数可以去掉；
  - `resolve_staging_index_topk`；
  - 预留估算的 `units` 和 `addressing` 参数；
  - 按 token 路径的 `step_row_bound`。
- **从上游删除：** 按页路径的预算反推。
- **从本地 `47a35d0014` 保留：**
  - `staging_max_bytes` 作为可选上限、不够时启动报错的语义；
  - `resolve_staging_decode_rows` 作为预留和注册共用的唯一行数来源；
  - 注册时日志打印行数和每事件的 MiB。
- **从本地 `47a35d0014` 替换：** `max_decode_rows_per_step` 里的捕获档位补齐。
- **测试和文档：**
  - `test_staging_decode_rows_follow_max_num_seqs_unless_set` 的期望值从 120 改为 115；
  - README 的表格和 `docs/design/unified-kv-conserve-pool-writeback.md` 的配置校验段落同步更新：`STAGING_ADDRESSING` 默认 `auto`；`STAGING_MAX_DECODE_ROWS=0` 表示取 `max_num_seqs`；`STAGING_MAX_BYTES` 未设置表示精确定容。

## 4. 改动清单

| 文件 | 改动 |
|---|---|
| `vllm/v1/unified_kv/config.py` | `_STAGING_ADDRESSINGS` 加入 `auto`，并改为默认值；`staging_max_bytes: int \| None`；`_validate_staging_addressing` 只对显式 `token` 做 fail-closed 校验；新增进程内配置覆盖接口 |
| `vllm/v1/unified_kv/staging_registry.py` | 新增 `auto` 解析函数，依据 KV spec 和前置条件得出 `(staging_addressing, eviction_policy)`；`resolve_staging_decode_rows` 去掉补齐 |
| `vllm/v1/unified_kv/staging.py` | `compute_staging_geometry` 按 3.2 修改；删除 `max_decode_rows_per_step` 的补齐逻辑 |
| `vllm/v1/worker/gpu_worker.py` | 显存预留估算之前先完成 `auto` 解析；估算时传入 `max_decode_rows`、`num_speculative_tokens` 和 `addressing` |
| `vllm/v1/worker/gpu_model_runner.py` | 注册时传入与预留相同的三项参数 |
| `vllm/models/deepseek_v4/nvidia/flashmla.py` | 按页路径传入 `step_page_bound`，需要时也传 `staging_units` |
| `README_UNIFIED_KV.md`、`docs/design/unified-kv-conserve-pool-writeback.md` | 更新相关环境变量的说明 |

## 5. 测试

### 单元测试

- **`test_config.py`：`auto` 的解析矩阵。**

  | 场景 | 期望结果 |
  |---|---|
  | DSV4，全部默认 | token + hot |
  | DSV4，显式 lru | page，输出 warning |
  | DSV4，scheduler 页放置 | page，输出 warning |
  | V3.2 / MiniMax M3 | page |
  | 显式 token，但缺前置条件 | 启动失败 |
  | producer | 不受影响 |

- **`test_staging.py`：**
  - 两种寻址的几何计算；
  - `staging_max_bytes=None` 时精确定容；
  - 显式上限不够时报 `StagingOverflowError`；
  - 投机 token 数在两种寻址下各计一次，不重复计入。
- **`test_staging_registry.py`：**
  - 两种寻址下，预留估算都等于注册后的 arena 字节数；
  - `max_num_seqs=115` 时行数为 115；
  - `max_num_batched_tokens` 收紧行数的情况。
- **DSV4 按页资格检查的回归测试**：arena 设为 105 行，构造一个补齐到 112 行、其中 105 个真实请求的批次（补齐项 `seq_len=0`），断言它通过资格检查。这对应 p128 的 fault 1002。
- **kernel 测试**保持不变：`tests/kernels/test_unified_kv_peer_fetch.py`（按 token staging 逐字节一致）和 `pd_dsv4_run/bench_peer_fetch_rows.py --verify`。

### 端到端测试（8×H20，DSV4 Flash）

1. **默认配置启动**：不设置 `STAGING_ADDRESSING` 和 `EVICTION_POLICY`。从日志确认解析为 token + hot；`max_num_seqs=128` 时每分区约 42.7 MiB；D 端 KV 池比按页时更大。
2. **AgentX p128**：默认按 token 跑满 30 分钟以上。再用显式 `page` 跑一次，验证每步上界的修复：`max_num_seqs=128` 时每分区 612 MiB，越过第 20～24 分钟的窗口后不再出现 fault 1002。
3. **LongBench**：bs1 和 bs8，开启 `UNIFIED_KV_DEBUG_CHECK_FAULT=1`，按 token 和按页各跑一次，确认没有 fault。准确性用分数或 top-5 TV 衡量，不做逐 token 对比。
4. **叠加本地功能**：store 导出、守恒恢复、checkpoint 按步写入此前都只在按页寻址下验证过，需要在按 token 下重跑一遍。
5. **hot 与 lru 的 A/B**：对比缺页、命中和 ITL。上游的参考结果是 ITL 相差 ±0.4%，hot 的缺页尾部更好。
6. **V3.2 REAP 回归**：确认 `auto` 解析为 page、行数改为 `max_num_seqs` 后没有回归，并记录 arena 显存的变化。

## 6. 待确认

1. `auto` 是否同时把 DSV4 consumer 的淘汰策略默认值改成 hot。本文提议是改；不改的话，现有部署在 `auto` 下都会解析为 page。
2. `auto` 下前置条件不满足时的行为：本文提议回退到按页并输出 warning，另一种选择是启动失败。
3. V3.2 和 MiniMax M3 的按页行数改为 `max_num_seqs` 后，arena 的显存会变化，变大还是变小取决于 `max_num_seqs` 与预算反推值的大小关系。是否接受这一变化？
4. MTP 或投机解码是否在 DSV4 Unified KV 的支持范围内。如果在，`num_speculative_tokens` 的透传是必需项。
5. 上游记录的未达标项：部分行拷贝的带宽只有 mode 6 的 0.31～0.42，目标是 0.9。由于 ITL 已经持平，这一点不阻塞默认切换，列为后续优化。
