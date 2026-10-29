# Unified KV: DeepSeek V4 copy mode 9（紧凑打包）与按 token 编址的 staging 实施计划

> 目标：
> 1. 让 DeepSeek V4 的部分驻留层使用 copy mode 9：每个请求每层每步只把最多 K 个换入候选页整页拷贝，其余缺页只拷贝被选中的 token 行，紧凑打包。
> 2. 把 D 端 staging 从"每个缺页一个整页槽位"改为"按 token 行编址"，使 staging 的确定性上界从按页计算降为按 token 计算。
>
> 状态：未实施。本文所有数字来自 2026-10-27/28 在 DeepSeek-V4-Pro 前 31 层、4×H20 P + 4×H20 D、80K 上下文上的实测，实验目录为 `/dockerdata/perf_sweep/dsv4pro/`。

---

## 1. 原理

### 1.1 三层分级与两种粒度

部分驻留把一个请求的 KV 分成三层，按访问密度决定数据放在哪一层、用什么粒度搬运：

- **驻留页**：在 D 端 KV 池里，页粒度。被反复、密集访问的页通过热度换页常驻在 D 上。换入驻留池只能以整页为单位。
- **token buffer**：在 D 端，按 token 粒度缓存最近缺失过的零星 token，后续步再次选中时直接命中。
- **远端拉取**：从 P 端经 NVLink 拉取。换入候选页整页拷贝，其余缺页只拷贝被选中的行。

copy mode 9 实现的就是第三层的"整页 / 按行"划分。每个请求、每层、每步，取被选中 token 数最多的前 K 个缺页整页拷贝（K = `UNIFIED_KV_HOT_MAX_SWAPS`），它们正是热度换页可能换入的候选页。其余缺页只拷贝选中的行。

### 1.2 拷贝字节数与 staging 预留是两个量

- **拷贝字节数**：取决于实际搬了多少数据。mode 9 让它随"被选中的 token 数"变化。
- **staging 预留**：取决于缓冲区按什么粒度编址。只要还是"一个缺页占一个整页槽位"，预留就只能按"最多缺多少页"计算。mode 9 把选中的行紧凑写在该页自己槽位的开头，省的是带宽，不省预留。

staging 的预留必须在 GPU 跑完缺页检测之前、由主机按**确定性上界**完成。原因是用实际缺页数分配需要每层一次 D2H 同步，会破坏主机领先 GPU 的流水。所以真正能缩小预留的是改变上界本身：

| 编址方式 | 每请求每层的确定性上界 | DSv4（top-k=1024，16 行/页，K=4） |
|---|---|---|
| 按页 | `min(topk, 页数)` 个整页 | 1024 页 ≈ 9.6 MiB |
| 按 token（本计划） | `min(topk + 15·K, 页数 × 16)` 行 | 1084 行 ≈ 0.63 MiB |

按 token 编址的上界：最多 K 个整页，每页 16 行，且每个整页里至少有 1 个被选中的 token；其余被选中的 token 最多 `topk − K` 个，每个 1 行。合计不超过 `16K + topk − K = topk + 15K`。这个上界不依赖任何缺页率假设，所以不需要"超过阈值就抛异常"。

### 1.3 虚拟页：上界变了，下游读法不变

staging 张量保持现有形状 `[槽位数, 槽位字节]`，每个槽位仍然是一个合法的 DSv4 页：先放 16 个 576 B 的值行，再放 16 个 8 B 的 scale 行，补齐到 9792 B。区别只在于槽位不再与缺页一一对应，而是作为承载 token 流的**虚拟页**：

- 每个事件的 token 流连续写入虚拟页：第 t 个 token 落在虚拟页 `t / 16` 的第 `t % 16` 行，值和 scale 各自写入对应的区域。
- 整页候选放在事件区开头，每个整页正好占一个虚拟页（页对齐），准入可以把它当作一个完整的页拷入驻留池。
- 远端注意力（FlashMLA 的 `extra_k_cache` + token 级下标）和 token buffer 填充都是按"虚拟页 × 16 + 行"读取的，读法不需要改，只是下标来源变了。

### 1.4 目的位置由 D 端 GPU 确定，经请求块传给 P

每个缺页在事件 token 流中的起始行号，由 D 端构建发布计划时在 GPU 上用前缀和算出（整页数的前缀和、行页的行数前缀和），写入请求块的新字段 `staging_rows`。P 端拷贝引擎和 D 端下标映射都直接读这个字段，不各自重算，避免两边实现不一致。主机侧只按 1.2 的确定性上界预留事件容量，不需要知道实际位置。

---

## 2. 现状对照

| 组成部分 | 位置 | 现状 | 需要的工作 |
|---|---|---|---|
| copy mode 选择 | `peer_fetch.py::_resolve_copy_mode` | 只认 64×656 B 的页（V3.2/GLM-5），DSv4 自动退回 mode 6 | 按页布局描述符识别 DSv4 |
| P 端启动检查 | `unified_kv_peer_fetch.cu` `prefill_start_worker` | `payload == 64 × 656` | 改为按布局描述符校验 |
| 页几何常量 | `UKV_MASKED_PAGE_ROWS=64`、`UKV_MASKED_ROW_VECTORS=41` | 编译期写死 | 抽成布局描述符（第 1 阶段） |
| P 端按行拷贝引擎 | `ukv_masked::ukv_copy_round_rows` | 单段 656 B 行；目的地址 = 槽位 + 秩 × 行字节 | 两段式行；目的位置由 `staging_rows` 决定（第 2、4 阶段） |
| 发布计划（行掩码、前 K 页整页） | `build_and_publish_plan`、后台发布路径、fused publish kernel | 检查 `storage_block_size == 64` | 放开到 16；第 4 阶段输出 `staging_rows` |
| 请求块 | `struct FetchRequest` | `logical_page_ids` + 64 位 `row_masks` | 第 4 阶段新增 `uint32 staging_rows[UKV_MAX_MISS_PAGES]`（+1 MiB），ABI 4 → 5 |
| ABI 版本 | `unified_kv_mps_worker.py::UKV_PEER_FETCH_ABI_VERSION` | 4 | 第 4 阶段升到 5 |
| D 端 staging 下标映射 | `ukv_map_row` | `(槽位基址 + 缺页序号) × 每页行数 + 秩`，已按 `storage_block_size` 参数化 | 第 4 阶段改为读 `staging_rows` |
| DSv4 解码路径传参 | `flashmla.py` 的 `submit` | 不传 `full_pages_per_request`，默认 −1，即全部整页 | 按 V3.2（`sparse_mla_split.py`）的规则补上 |
| 远端注意力 | `flashmla.py`（`extra_k_cache` + `extra_indices_in_kvcache`） | 把 staging 当作页格式 KV 读 | 不改，需验证虚拟页 |
| token buffer 填充 | `ukv_tokbuf_fill_kernel` | 已支持 DSv4 两段式布局，按映射后的位置读取 | 不改，需验证 |
| 准入只换入整页暂存的页 | `worker_placement.py` + `unified_kv_lru` 的 `whole_pages` | 通用实现 | 不改 |
| 准入的槽位契约 | `unified_kv_lru.cu::admit_plan`（`compact_slot = slot_base + 位置`），`worker_placement.py` 的 Python 回退路径 | "第 i 个缺页 ↔ 第 i 个槽位" | 第 4 阶段：整页 ↔ 虚拟页 `基址 + 整页序号` |
| staging 容量 | `staging.py::compute_staging_geometry` | 按页上界；"auto" 行数按字节预算推导（Pro 上约 53 行） | 新增按 token 编址的容量计算 |
| 显存预留估算 | `staging_registry.py::estimate_csa_staging_reserved_bytes` | 与注册时的几何共用一个函数 | 同步支持按 token 编址，必须与注册时一致 |
| 运行时资格检查 | `staging_provider.py::step_miss_page_bound` | 按页 | 新增按行的上界 |
| 热度换页 / token buffer | `worker_lru` / `token_buffer.py` | 已有实现，最早在 DSv4 Flash 上开发 | 在 Pro 上验证（第 0 阶段） |

---

## 3. 详细设计

### 3.1 页布局描述符

所有与页几何相关的代码改为读取同一个描述符：

```text
UkvRowLayout {
  page_rows      // 每页 token 数
  value_bytes    // 每 token 值段字节
  scale_bytes    // 每 token scale 段字节（0 表示值和 scale 连续）
  scale_offset   // scale 区在页内的起点 = page_rows × value_bytes
  slot_bytes     // staging 槽位 / 虚拟页字节
}
V3.2 / GLM-5 : {64, 656, 0, —,    41984}
DeepSeek V4  : {16, 576, 8, 9216, 9792}
```

- Python 侧复用 `token_buffer.row_layout_for_spec`，它已经能为两种模型返回 `(value_bytes, scale_bytes)`。
- 描述符经 MPS worker 的启动参数传给 P 端常驻引擎，并在 READY 的 `caps` 中回报。
- "整页"在掩码里的表示，从 `~0ull` 改为 `full_mask(page_rows)`。`nth_set_bit`、行计数和发布计划里的整页判定都按 `page_rows` 截断。

### 3.2 P 端拷贝引擎（紧凑打包，两段式行）

对计划中的每个缺页 p，记它的目的起始行为 `d = row_base + staging_rows[p]`：第 2、3 阶段在 P 端用 `p × page_rows` 计算，第 4 阶段从请求块读取。

- **整页**：源页的 9344 B 有效数据按页连续拷贝到虚拟页 `d / page_rows`。由于整页页对齐，`d % page_rows == 0`。
- **行页**：第 rank 个被选中的行 `row = nth_set_bit(mask, rank)` 写到 token 位置 `t = d + rank`：
  - 值段：`src_page + row × 576` → `(t / 16) × 9792 + (t % 16) × 576`
  - scale 段：`src_page + 9216 + row × 8` → `(t / 16) × 9792 + 9216 + (t % 16) × 8`
  - 在按 token 编址下，同一个缺页的行可能跨越两个虚拟页，所以每一行都要独立计算地址。
- **向量化**：值段是 36 个 16 B 向量。scale 段只有 8 B，用 64 位访存；同一 warp 内目的地址相邻的两行可以合并成一次 16 B 写入。
- **流水参数**：每步 7 行、每组 28 行、`kRowChunkVectors=9` 是按 41 个向量推导的，需要按 `value_bytes / 16` 模板化后重新推导和调优。V3.2 实例化出的参数必须与现在完全相同。

### 3.3 发布计划与 `staging_rows`（第 4 阶段）

在 D 端三处发布计划构建（`build_and_publish_plan`、后台发布、fused publish kernel）中追加一个设备端前缀和：

- 每页行数 `rows[p] = whole[p] ? page_rows : popc(mask[p])`
- 事件内布局：先放所有整页，按计划（CSR）顺序，每个整页 `staging_rows[p] = 整页序号 × page_rows`；再放所有行页，从整页区之后的第一个页边界开始，按计划顺序紧凑打包：`staging_rows[p] = 整页区行数 + 行页前缀和`。
- 越界检查：实际总行数超过事件容量（行）时在设备端报 fault。主机按确定性上界分配，正常情况下不会触发；触发说明上界推导有误，应该直接失败。

### 3.4 D 端下标映射与下游

- `ukv_map_row`：按 token 编址时，staging 下标 = `row_base + staging_rows[page] + rank`（整页时 rank 等于行号）。按页编址时公式保持不变。
- 远端注意力、token buffer 填充不改动，它们读到的下标本来就是"虚拟页 × 16 + 行"。
- `staging_cache_view()` 的形状不变，槽位数变少。

### 3.5 准入与保留

- 只有整页暂存的页能被换入或保留。这一点已由 `whole_pages` 和 `_check_whole_pages` 保证。
- 槽位契约在按 token 编址下改为：第 j 个整页（按计划顺序）占虚拟页 `slot_base + j`。准入规划器已经拿到整页标记（`plan.whole_pages`，用于"只换入整页"的判定），所以 C++ 的 `admit_plan` 和 Python 回退路径都可以用"整页标记前缀计数"做纯算术解析。实施前需确认这些标记在主机侧的可用时机，预计不需要新增 D2H。
- 写回（守恒池）的 scratch 与 staging 无关，不改。

### 3.6 容量、预留与资格检查

- `compute_staging_geometry(addressing="token")`：
  - 每请求行数上界 `R = min(topk + 15K, max_logical_pages × page_rows)`
  - 事件行容量 = `max_decode_rows × R + (page_rows − 1)`，后者是整页区与行页区之间的对齐余量
  - 槽位数 = `ceil(事件行容量 / page_rows)`
- **行数来源改变**：按 token 编址时，`max_decode_rows` 取 `max_num_seqs`（或显式设置的 `UNIFIED_KV_STAGING_MAX_DECODE_ROWS`），不再按字节预算自动推导，否则会把 512 MiB 预算再占满。`UNIFIED_KV_STAGING_MAX_BYTES` 只作为上限检查。
- `estimate_csa_staging_reserved_bytes` 必须调用同一个函数。过去这里出过低估 (N−1) 个分区的 bug。
- 运行时资格检查新增 `step_staging_rows_bound`（各请求 `min(R, 页数 × page_rows)` 之和），替代按页的 `step_miss_page_bound`。分区单元（units）的申领按行换算。

预期预留量（DSv4 Pro，`max_num_seqs=64`，K=4，每虚拟页 9792 B）：

| | 每分区 | 8 分区 | 3 分区 |
|---|---|---|---|
| 现状（按页，每分区 512 MiB） | 512 MiB | 4.0 GiB | 1.5 GiB |
| 按 token 编址 | ≈ 40.5 MiB | ≈ 0.32 GiB | ≈ 0.12 GiB |

对应的 D 端 KV 池从 12.71 GiB 回到约 16.35 GiB（8 分区）。按实测的每请求成本（80K prompt 0.139 GiB，每个生成 token 2.85 KiB）外推，"80K prompt + 8K 输出"的 D 端并发约为 baseline 的 1.6 倍（现在是 1.25 倍）。届时 P 端的保留上限（约 74 个请求）会成为新的瓶颈。

### 3.7 配置与协商

- 新增 `UNIFIED_KV_STAGING_ADDRESSING=page|token`，默认 `page`。默认行为（包括 V3.2）完全不变。
- `token` 的启动前提，不满足时启动报错：
  - `UNIFIED_KV_PEER_FETCH=1`，且请求的 copy mode 是 9；
  - `UNIFIED_KV_EVICTION_POLICY=hot` 且 `UNIFIED_KV_HOT_MAX_SWAPS=K>0`。`lru` 或不限换页数时所有缺页都要整页拷贝，按 token 编址没有收益，上界会退化回按页。
- READY 握手：`caps` 增加 `staging_addressing` 和 `row_layout`。如果 P 端实际采用的 copy mode 不是 9（例如非 sm90 时退回 0），或两端编址方式不一致，D 端拒绝配对并报错（fail closed）。原因是 arena 已按 token 上界缩小，按页拷贝和主机中转路径都放不下。
- 按 token 编址时，不允许走主机中转路径做取页回退；在 READY 之前遇到需要远端取页的 decode 步，直接报错。现有基准脚本已经会先等 READY 再发负载。
- DSv4 `submit` 的 `full_pages_per_request` 沿用 V3.2 的规则：不做准入时为 0；`hot` 且 K>0 时为 K；其余为 −1。

---

## 4. 分阶段计划

### 第 0 阶段：热度换页在 Pro 上的可行性（约 0.5 天 + 2 小时 GPU，不改代码）

- **要量什么**：不改代码，用 mode 6 分别跑 `hot` + K=4 和 `lru`，比较 ITL（bs 1–48），以及接管后缺页的收敛曲线（`UNIFIED_KV_FETCH_TRACE` + `analyze_misses.py`）。
- **为什么先做**：mode 9 和按 token 编址的收益都以 `hot` 策略为前提。`hot` 每步最多换入 K 页，接管后的暖机缺页消退会比 `lru` 慢。
- **继续的门槛**：`hot` + K=4 的 ITL 不比 `lru` 差超过 3%。否则先调 K（例如 8），或者先设计"按请求年龄自适应的 K"，再继续。
- **产出**：用 `hot` 下的缺页集合重新模拟拷贝字节数和每事件的行需求，更新 3.6 的预估。

### 第 1 阶段：页布局描述符（约 1 天，P/D 两端扩展一起重编）

- 引入 `UkvRowLayout`，替换引擎、发布计划、启动检查、`_resolve_copy_mode` 中写死的 64/656/41。
- DSv4 仍然走 mode 6，行为不变。
- **验收**：V3.2 的 kernel 测试逐字节不变；V3.2 一轮 sweep（24K·bs16）的 ITL 在噪声范围内；`ukv_masked` 的 V3.2 实例化参数与现在完全相同。

### 第 2 阶段：P 端两段式紧凑打包引擎（约 3–4 天，按页编址）

- 实现 3.2，目的位置先用 `p × page_rows`，即仍然按页编址。
- 补 Python 参考实现（逐字节）。
- **验收**：
  - `tests/kernels/test_unified_kv_peer_fetch.py` 新增 DSv4 页几何用例：各种密度的随机掩码（1–16 行）、整页、混合、多请求、`staging_slot_base` 偏移、地址越界 fault，全部与参考实现逐字节一致；
  - `bench_peer_fetch_bandwidth.py` 测得的有效字节带宽不低于 mode 6 的 90%（4 CTA）。

### 第 3 阶段：DSv4 解码路径启用 mode 9（约 1–2 天，按页编址）

- 放开发布计划里的 `storage_block_size == 64` 检查；`_resolve_copy_mode` 对 DSv4 页几何返回 9；`flashmla.py` 补 `full_pages_per_request`。
- **验收**：
  - 正确性：mode 9 + K=−1（全部整页）与 mode 6 在同一换页策略下，DSv4 Flash 的 LongBench 精确回归输出逐 token 一致。打开 staging provider 已有的影子校验（shadow compare），比较 `row_masks`/`whole_pages` 与参考结果，零差异。
  - 性能（Pro，`run_sweep.sh`，K=4）：实际拷贝字节 ≤ mode 6 的 30%（基于 LRU 数据的模拟值是 26.8%）；ITL 不比第 0 阶段选定的 mode 6 基准差超过 3%。

### 第 4 阶段：按 token 编址的 staging（约 4–6 天）

- 请求块新增 `staging_rows`，ABI 升到 5；三处发布计划输出 `staging_rows`（3.3）；P 端引擎从请求块读目的位置。
- `ukv_map_row` 改为读 `staging_rows`（3.4）；准入的槽位契约改为整页序号（3.5，C++ `admit_plan` + Python 回退 + 延迟镜像回放）。
- `compute_staging_geometry` / 预留估算 / 资格检查 / 分区单元按行计算（3.6）；配置项与协商检查（3.7）。
- 新增的 `staging_rows` 等缓冲都放在持久化地址上，满足 CUDA graph 捕获约束：不在 live step 中分配，不做设备级同步。
- **验收**：
  - 同一负载下，`token` 与 `page` 编址的输出逐 token 一致（两者读到的 KV 数值完全相同，只是存放位置不同）；
  - Pro 上 8 分区时 staging 预留 ≤ 0.35 GiB，D 端 KV 池 ≥ 16.3 GiB；
  - sweep 全程（bs 1–48）没有资格检查失败，没有设备端越界 fault；
  - ITL 与第 3 阶段相比在 ±2% 以内。

### 第 5 阶段：系统验证与文档（约 2–3 天 + 约 6 小时 GPU）

- Pro 上的完整 sweep：baseline、mode 6 + `lru`（现状）、mode 9 + `hot`（按页）、mode 9 + `hot`（按 token），对比 ITL、TTFT、拷贝字节、D 端 KV 池和容量（沿用 `summarize.py` 的拟合方法）。
- V3.2 回归：默认按页编址，输出和 ITL 不变。
- 更新 `README_UNIFIED_KV.md`：copy mode 表格、新环境变量、P/D 扩展必须一起重编的说明（ABI 5）。

### 第 6 阶段（可选，另行评估）

- 整页候选按热度分（衰减累计），而不是按单步选中数选取。在 LRU 数据上，"前 4 名"整页只承载了 25% 的缺页 token，说明单步计数选出的多半是稀疏页。
- V3.2 启用按 token 编址：64 行/页，上界缩小约 60 倍。
- 按请求年龄自适应 K：暖机期放大 K，稳态缩小 K。

---

## 5. 测试矩阵

| 层级 | 文件 | 新增内容 |
|---|---|---|
| kernel | `tests/kernels/test_unified_kv_peer_fetch.py` | DSv4 页几何的 mode 9 逐字节测试（按页、按 token 编址；跨虚拟页的行；整页对齐）；协议存活性；ABI 5 |
| kernel | `tests/kernels/test_unified_kv_fused_publish.py` | `staging_rows` 前缀和与参考实现一致；事件容量越界 fault |
| 单元 | `tests/v1/unified_kv/test_peer_fetch_copy_mode.py` | DSv4 页几何解析到 mode 9；其他几何仍退回 6 |
| 单元 | `tests/v1/unified_kv/test_staging.py`、`test_staging_registry.py` | 按 token 编址的几何；预留估算与注册几何完全相等 |
| 单元 | `tests/v1/unified_kv/test_worker_lru_cpp.py`、`test_worker_placement.py` | 整页序号的槽位解析（C++ 与 Python 等价） |
| 单元 | `tests/v1/unified_kv/test_peer_fetch_negotiation.py` | 编址方式不一致或 copy mode 不是 9 时拒绝配对 |
| 单元 | `tests/v1/unified_kv/test_config.py` | `token` 编址的启动前提校验 |
| 单元 | `tests/v1/unified_kv/test_token_buffer_kernels.py` | 从打包后的虚拟页填充 |
| 端到端 | `tests/models/deepseek_v4/run_unified_kv_longbench_v2_regression.py --mode pd` | 第 3、4 阶段的精确一致性检查 |
| 性能 | `/dockerdata/perf_sweep/dsv4pro/run_sweep.sh`、`analyze_misses.py` | 第 0、3、4、5 阶段 |

两类测试要分开跑：`tests/v1/unified_kv/` 下的单元测试不能在 MPS 下运行（会死锁）；peer fetch 的 kernel 测试需要 MPS daemon（见 `README_UNIFIED_KV.md`）。跑完测试、再起 P/D 之前，先重启一次 MPS。

---

## 6. 风险与待确认

1. **`hot` 策略的暖机收敛**：每步最多换入 K 页，接管后的缺页消退比 `lru` 慢。在 LRU 下，接管后第 2–100 步的缺页中位数约为 160 页/层。由第 0 阶段先量化，必要时调大 K 或做自适应。
2. **P 端引擎性能**：两段式行、8 B 的 scale 写、跨虚拟页的行，都会增加小粒度的 NVLink 写入。缓解：合并相邻行的 scale 写；用 `bench_peer_fetch_bandwidth.py` 和 mode 6 对比。
3. **请求块增大**：`staging_rows` 让请求块增加 1 MiB，P 端每页多读一个 4 B 字段。按页编址时可以不发送这个字段（P 端用 `p × page_rows` 计算）。
4. **准入契约改动面大**：涉及 C++ `admit_plan`、Python 回退、延迟镜像回放、保留页。由第 5 节的等价性单测覆盖。
5. **预留估算与注册几何不一致**：会导致 KV 池超分。两者强制共用同一个函数，并加单测断言相等。
6. **fail closed 的运维影响**：按 token 编址后，P 端扩展版本不一致或握手失败都会直接报错，不再退化成主机中转路径。按现有流程，P/D 两端的 `unified_kv_peer_fetch` 和 `unified_kv_lru` 要一起重编、一起重启。
7. **不在本计划范围内**：P 端常驻拷贝引擎拖慢预填充 35–55%（实测，与 CTA 数和可见 SM 数无关）是另一个独立问题，本计划不解决。

---

## 7. 工作量与改动范围

| 阶段 | 人日 | GPU 时间 | 主要文件 |
|---|---|---|---|
| 0 | 0.5 | ~2 h | 无代码改动 |
| 1 | 1 | ~1 h | `unified_kv_peer_fetch.cu`、`peer_fetch.py`、`unified_kv_mps_worker.py` |
| 2 | 3–4 | ~1 h | `unified_kv_peer_fetch.cu`（`ukv_masked`）、kernel 测试 |
| 3 | 1–2 | ~3 h | `flashmla.py`、`peer_fetch.py`、发布计划检查 |
| 4 | 4–6 | ~3 h | `unified_kv_peer_fetch.cu`（请求块、计划、映射）、`unified_kv_lru.cu`、`staging.py`、`staging_registry.py`、`staging_provider.py`、`worker_placement.py`、`config.py`、`gpu_worker.py`、`peer_fetch_negotiation.py` |
| 5 | 2–3 | ~6 h | `README_UNIFIED_KV.md`、sweep 与报告 |
| 合计 | 约 12–17 人日 | 约 16 h | |

人日估计不含第 0 阶段若未过门槛时的 K 自适应设计。

---

## 8. 依据数据

数据来自 DeepSeek-V4-Pro 前 31 层，P/D 各 4×H20，80K 上下文，`lru` 策略，mode 6：

- staging 预留：8 分区 × 512 MiB，D 端 KV 池从 16.67 GiB 降到 12.71 GiB；D 端容量只有 baseline 的 1.25 倍。每请求的 prompt KV 降了 43%，但大部分收益被这块预留抵消。
- bs=48 时每层事件的实际缺页数：最多 1,445 页，约为按页上界（49,152 页）的 2.9%；其中被选中的 token 最多 3,085 个。
- 每个缺页里被选中的 token：平均 1.61 个，71% 只有 1 个，整页 16 个都被选中的只占 0.01%。
- 按 mode 9 规则模拟（K=4）：拷贝字节降到 mode 6 的 26.8%；若按混合粒度编址，每事件最多 4,603 行（约 2.6 MiB）。
- 每请求每层缺页数的分布随接管后步数变化：第 1 步中位数 25；第 2–100 步中位数约 161、最大 369；1000 步以后中位数 3。

原始数据与脚本：`/dockerdata/perf_sweep/dsv4pro/runs/ukv_miss/`、`analyze_misses.py`。
