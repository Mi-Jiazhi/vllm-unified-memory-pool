# Unified KV：DeepSeek V3.2 + MiniMax M3 一体化实现文档

状态：根据 2026 年 10 月的两次移植会话重建（V3.2 会话 + M3 会话，两次的改动都随主机重启丢失）。
基线：分支 `unified_kv_deepseekV4_flash`，commit `7df816aa6`（只有 DSV4；V3.2、M3 的代码都不在）。

本文是**可执行的实现顺序**：先完成 V3.2 并通过精度验收，再在其上接入 M3，最后两个模型一起回归。
它合并了两份材料，遇到冲突时以本文为准：

| 材料 | 位置 | 作用 |
| --- | --- | --- |
| V3.2 移植指南 | `docs/design/unified_kv_deepseek_v32_port.md` | V3.2 各步骤的改动点（本文 §4 引用其 Step A–J） |
| M3 恢复包 | `/root/minimax_m3_rebuild/`（备份：个人 agent store 下的 `minimax_m3_rebuild/`） | M3 的 6 个新文件最终版、74 个 hunk、脚本、详细排障记录 `REBUILD_CHECKLIST.md` |

> 恢复包在仓库外。开工前先把它拷到不会被清空的位置；整个项目完成后**立即提交并推送**——两次丢失都是因为改动没有提交。

---

## 1. 总原理

### 1.1 共同问题

两个模型都是"索引器选页 + 稀疏主 KV"的结构：索引器每步对全部历史打分，必须全量常驻；主 KV 只有被选中的
页参与 attention，因此可以**部分驻留**：handoff 时只传暖页，其余页留在 prefill 侧，decode 当步按需通过
NVLink peer-fetch 拉进 staging 区，再由准入（admission）worker 异步搬进常驻池。

要做的事可以归成四层，两个模型都一样：

1. **分类**：区分可部分驻留的稀疏主 KV 与必须全量传输的 cache，给每个稀疏层单独一个 KV cache group（每层选页不同，块表按层）。
2. **生产侧暖页**：prefill 最后一个 chunk 的 top-k 交给暖页收集器，决定 handoff 传哪些页。
3. **消费侧拆分 decode**：同一步的选中页一部分在常驻池、一部分在 staging，attention 要能同时读两处。
4. **跨流同步**：peer-fetch（copy/TMA）、准入拷贝（worker 流）、attention（主流）三方并发；任何"完成"信号都必须等价于"数据已可见"。
   **两次会话的精度问题几乎都出在这一层**，而且它们修在共享代码上，对 DSV4 / V3.2 / M3 都生效。

### 1.2 两个模型的差异（决定了哪些硬编码会出错）

| | DeepSeek V4（C4A，已有） | DeepSeek V3.2 | MiniMax M3 |
| --- | --- | --- | --- |
| 注意力 | 压缩 sparse MLA | sparse MLA（DSA），按 token 选 | block-sparse GQA，按页（128 token）选 |
| 部分驻留层 | C4A（`compress_ratio==4`） | 全部 61 个主 MLA 层 | 57 个稀疏层；稠密层与 index cache 全量 |
| 区分方式 | `model_version=="deepseek_v4"` | `model_version is None`、ratio 1、`fp8_ds_mla` | 新类型 `BlockSparseAttentionSpec` |
| 页大小 / 每页字节 | 64 / 37,376 | 64 / **41,984**（656 B/token） | **128** / 每层每 rank **64 KiB**（bf16，TP4 每 rank 1 个 KV head） |
| 每行 top-k 宽度 | — | **2048** | `sparse_topk_blocks × 本 rank index head 数` |
| 拆分 attention | FlashMLA 两次 + LSE 合并 | 同左（`fused_merge_and_sink(..., None)`） | **单个 kernel、两种页来源**（逐位一致） |
| KV dtype | fp8 | fp8（`fp8_ds_mla`） | **bf16**（主 KV 与 index 都不量化） |
| decode cudagraph | — | PIECEWISE（`UNIFIED_KV_FULL_CUDAGRAPH_DECODE=0`） | FULL_AND_PIECEWISE + attention 无条件 eager break |
| baseline 与 batch 无关？ | — | **否**（bs=2 会翻答案字母） | **是**（bs1/bs2 token 与 margin 完全相同） |
| EOS id | — | 1 | 200020 |

两种拆分方式的取舍：V3.2 的"分两次算再按 LSE 合并"数学上等价，但浮点求和顺序变了，只能做到"到 EOS 为止
token 一致"；M3 的做法是 kernel 保持原有条目顺序和 split-K 分块，只在**取页地址**上二选一，页字节相同则结果
逐位相同，所以 M3 可以做严格的 margin 比对。

### 1.3 验收标准（两阶段通用）

- **门禁**：贪心解码到第一个 EOS 为止与 plain-NIXL baseline fixture 逐 token 一致，且 `remote_page_count_peak > 0`。
- **严格**：每个位置的 logprob margin（top1 − top2）与 fixture 逐位相同。M3 必须过严格；V3.2 因为 LSE 合并只要求门禁，但要用 margin 解释每一次翻转。
- **单测**：失败**集合**与改动前相同（环境里有大量既有失败，只看通过数没有意义）。

---

## 2. 路线总览

```text
Phase 0  环境 + 单测失败基线 + 两个模型的权重
Phase 1  DeepSeek V3.2
  1A 结构（谓词 / 分组 / 索引器名）      ← V3.2 Step A–C
  1B 几何（656 B / copy mode / detect 宽度 / worker 形状）  ← Step D–G
  1C 拆分 decode + 共享 miss 检测         ← Step H（按 §4.3 的接口契约写）
  1D handoff 尾页 pin + 启动/回归工具      ← Step I–J
  1E 共享正确性修复 S1–S8（含 M3 会话发现的 4 个）
  1F 编译、单测、baseline、e2e 精度验收   → 【Gate 1】
Phase 2  MiniMax M3（打在 Phase 1 之上）
  2A M3 baseline（plain NIXL）与 fixture
  2B 拷入新文件 + 打 hunk
  2C 编译、单测、e2e 精度验收             → 【Gate 2】
Phase 3  两个模型联合回归（Phase 2 改了共享代码）+ 提交
```

每完成一个子阶段都跑一次 §3.3 的单测失败对比，不要攒到最后。

---

## 3. Phase 0：环境

### 3.1 原理

两个模型在 4×H20-3e（每卡 141 GiB）的单个 role 上都放不下权重，要把 routed experts 卸载到主机内存走 UVA；
这会引出 pinned 内存、NUMA、页缓存一系列运维问题。这些不改代码，但上两次会话都被它们卡过。

### 3.2 Checklist

- [ ] 用 `.venv`（Python 3.12），不用系统 python / 裸 pip。NIXL：
      `HTTPS_PROXY=http://star-proxy.oa.com:3128 uv pip install --python .venv/bin/python "nixl==1.3.0"`
- [ ] 权重（当前 hub 里只有 DSV4-Flash 和 LongBench-v2 数据集，两个都要下）：
    - V3.2：`models--deepseek-ai--DeepSeek-V3.2`（fp8）
    - M3：`models--MiniMaxAI--MiniMax-M3`，上次用的 snapshot `f0e1c1e04d40177e4673a22097036854f536e9c0`（bf16，约 795 GiB）
- [ ] UVA 卸载：`--cpu-offload-params experts --offload-backend uva`；V3.2 用 `--cpu-offload-gb 160`，M3 用 `100`。
      **不要用 `--offload-backend prefetch`**（读的是另一组参数，group size 为 0 时除零）。
- [ ] pinned 内存：PyTorch 的 caching pinned allocator 把每次分配向上取整到 2 的幂，pinned 内存不可回收，叠加单 NUMA
      绑定和页缓存，内核拿不到 order-10 页，启动间歇报 `CUDA error: invalid argument`（`dmesg`：`page allocation failure: order:10`）。
    - 两个模型都设 `PYTORCH_CUDA_ALLOC_CONF=pinned_use_cuda_host_register:True,pinned_num_register_threads:8`，可写时 `echo 1 > /proc/sys/vm/compact_memory`。
    - M3 另加 `VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1`：offloader 不再 `pin_memory()`，UVA 视图按精确大小 `cudaHostAlloc`
    （实测每 role 从约 712 GiB 降到 400 GiB）。V3.2 若也出现 order-10 失败，同样可以加这个开关。
    - 每次启动前 drop caches（上次启动会留下数百 GiB 的 checkpoint 页缓存）；M3 脚本用 `M3_PD_DROP_CACHES=1`。
- [ ] MoE：`--moe-backend triton`（这台机器上 FlashInfer CUTLASS 路径缺 cubin）。
- [ ] MPS：peer-fetch 需要 MPS daemon（`/tmp/ukv-mps/pipe`）。prefill 是 MPS client，**decode 不是**，decode 环境里必须 unset
      `CUDA_MPS_PIPE_DIRECTORY`。进程被杀后 MPS server 会残留约 80 MiB/卡，要 `echo quit | nvidia-cuda-mps-control`、
      `pkill -9 nvidia-cuda-mps-server` 后重启 daemon。
- [ ] `UNIFIED_KV_CONSERVE_POOL=0`：两个模型第一版都不开守恒池（V3.2 的 page 64 会被守恒默认值拒绝；M3 的 D3 也是关闭）。
- [ ] 代理：回归驱动所在 shell `unset http_proxy https_proxy`（否则 proxy 返回 503）；pre-commit 与 CMake FetchContent 则需要代理或离线模式。
- [ ] 拓扑：prefill TP4 在 GPU 0–3（`--enforce-eager`），decode TP4 在 GPU 4–7（util ≈ 0.85），proxy 8192 / prefill 8100 / decode 8200。

### 3.3 单测失败基线（改代码之前跑）

```bash
mkdir -p /tmp/ukv_ut
UNIFIED_KV_CONSERVE_POOL=0 CUDA_VISIBLE_DEVICES="" timeout 3000 .venv/bin/python -m pytest \
  tests/v1/unified_kv tests/models/deepseek_v4/test_unified_kv_grouping.py -q -p no:cacheprovider -rf \
  > /tmp/ukv_ut/before.log 2>&1
grep -E "^FAILED|^ERROR" /tmp/ukv_ut/before.log | sed 's/ - .*//' | sort > /tmp/ukv_ut/before_failed.txt
# 之后每次：同样生成 after_failed.txt，再
comm -13 /tmp/ukv_ut/before_failed.txt /tmp/ukv_ut/after_failed.txt   # 新增失败，必须为空
```

已知的既有失败（不是回归）：`test_producer_fault_after_ready_is_terminal`（故障改成 latch 后测试没更新）；
`test_worker_lru_cpp.py::test_admission_worker_affinity_can_be_disabled`（整文件跑失败、单独跑通过，顺序相关）；
`test_fused_minimax_m3_qknorm_rope_kv_insert.py` 中 8 个 `test_sparse_full[fp8-*]`。

---

## 4. Phase 1：DeepSeek V3.2

按 V3.2 指南 §4 的 Step A–J 顺序实现，**以下几处按本文执行**：§4.3 的接口契约（让 Phase 2 的 hunk 能原样打上）、
§4.5 的共享修复（V3.2 指南没有其中 4 个），以及 §4.6 的验证方法。

### 4.1 1A 结构：Step A–C

**原理**：partial / full 的判定只能依赖 spec，这样 producer 和 consumer 不用通信就能得到同一份分组与 packed 布局；
所有"是不是部分驻留层"的判断必须走同一个谓词，否则各模块的层集合会不一致。

- [ ] **Step A**（`vllm/v1/unified_kv/policy.py`）：新增 `is_sparse_main_mla_spec`，`transfer_mode_for_kv_cache_spec` 改用它。
      所有选择"partial staging / peer-fetch 层"的 `compress_ratio == 4` 门控改用该谓词：
      `staging_registry._is_staged_spec`、`peer_fetch_negotiation.packed_layout()` 过滤（`worker_placement` 的 writeback 发现第一版不动）。
      还要改 `vllm/v1/attention/backends/mla/flashmla_sparse.py` 中的调用点（Step H 会用到）。
- [ ] **Step B**（`vllm/v1/core/kv_cache_utils.py`）：新增 `_split_unified_kv_sparse_mla_groups(spec)`，在 Unified KV 开启时、
      uniform-type 分支的 `_get_kv_cache_groups_uniform_type` 之前调用：所有 indexer cache 一个 full group，每个主 MLA 层一个 partial group（61 组）。
      DSV4 的按层拆分门控在 `csa_storage_page_size != 64`（约 L1853），V3.2 page 64 不会进那条路径。
- [ ] **Step C**（`vllm/model_executor/layers/sparse_attn_indexer.py`）：`_csa_layer_name_from_indexer` 对 V3.2 要映射
      `...self_attn.indexer.* → ...self_attn.attn`；缓存解析结果，用 `is_forward_context_available()` 保护无 forward context 的单测。
- [ ] 确认 V3.2 走的是 `FLASHMLA_SPARSE` 后端：registry 把 `DeepseekV32ForCausalLM` 映射到 `deepseek_v2.DeepseekV3ForCausalLM`，
      `MLAAttention(use_sparse=True)` 在 SM90 + fp8 KV 下选 `FLASHMLA_SPARSE`（`vllm/platforms/cuda.py`）。

### 4.2 1B 几何：Step D–G

**原理**：DSV4 的实现里有大量以 584 B/token、page 64、top-k ≤ 1024 为前提的硬编码，V3.2 的 656 B / 41,984 B 页 / top-k 2048 会逐一碰到。

- [ ] **Step D**：`staging_provider.py` 中所有 `584`（HEAD 上 L632–775 的形状检查、L1433/2142/2444/2577 的 payload 计算）改成
      `token_bytes = payload_bytes // storage_block_size`，形状检查只要求 `ndim == 3`；`staging_registry.py` L174 的 scratch 预留同理。
- [ ] **Step E**（`peer_fetch.py`）：新增 `_resolve_copy_mode(...)`：copy mode 6 需要 `24 × round_up(payload, 128)` 字节共享内存，
      V3.2 约 1,007,808 B，远超 H20 的约 232 KB，退回 mode 0（逐页 TMA）；解析结果写进 producer start payload 的 `"copy_mode"`（HEAD L1844）。
- [ ] **Step F**（`csrc/unified_kv_detect/unified_kv_detect.cu`）：`kMaxColsPerThread` 8 → **16**（宽度上限 128×16 = 2048），host 侧 `TORCH_CHECK` 改用该常量。
- [ ] **Step G**（`csrc/unified_kv_lru/unified_kv_lru.cu` L6375）：去掉 `size(-1) == 584`。**写法必须如下**（Phase 2 的 hunk 以它为锚点）：

  ```cpp
      TORCH_CHECK(
          persistent_cache.dim() == 3,
          "persistent cache must have shape [blocks, storage, token_bytes]");
  ```

- [ ] 新增 `_MAX_PAGES_PER_REQUEST = 8192` 检查（见 S7），V3.2 page 64 下即 `max_model_len ≤ 512K`。

### 4.3 1C 拆分 decode：Step H 与接口契约

**原理**：V3.2 把一步的 top-k 分成本地/远端两部分，FlashMLA 在常驻池和 staging 上各算一次，再按 LSE 合并。
远端页必须在 attention 读之前落地；块表会被准入 worker 并发修改，所以 miss 检测的结果要在当步固化。

按 V3.2 指南 Step H 新建 `vllm/v1/unified_kv/sparse_mla_split.py` 并修改 `flashmla_sparse.py`
（`supports_unified_kv_remote_blocks = True`、metadata 的 `unified_kv` 字段、`build_for_cudagraph_capture` 强制 `unified_kv = None`、
`forward_mqa` 在 `unified_kv is not None and use_fp8_cache` 时分派给 decoder；原版 FlashMLA 的 V3.2 sparse FP8 decode **不支持 `topk_length`**，只能依赖 -1 padding（打上 `cmake/external_projects/patches/flashmla-sm90-v32-topk-length.patch` 后，两遍按各自有效长度跳过尾部，见 V3.2 port 文档）；
传给准入的是原始 cache 张量，不能是 InferenceMode 下建的 `.view(uint8)`；混合 prefill/decode batch 先 `NotImplementedError`）。

**接口契约**（M3 的 `sparse_gqa_split.py` 直接 import 这些，Phase 2 的 hunk 也以下面的原文为锚点；照写可以省去 Phase 2 的手工合并）：

1. **miss 检测写成模块级函数** `detect_split_misses(workspaces, topk_indices, block_table, token_to_req, is_valid, page_block) -> (MissDetectionResult, glo, lens)`，
   `SparseMLAUnifiedKVDecoder._detect` 只是转调它。完整代码：`/root/minimax_m3_rebuild/existing_file_hunks/existing_file_hunks.md` 中 `sparse_mla_split.py` 的 `[195]` NEW 段。
2. **`SparseMLAUnifiedKVMetadata` 字段**（M3 会访问）：`num_decodes`、`token_to_req`、`is_valid`、`request_ids`、`request_generations`、
   `token_request_ids`、`token_request_generations`、`prompt_lens`、`seq_lens_cpu`、`worker_lru`、`group_idx`、`row_index_map`、`mirror_requests`、
   `block_table_cpu`、`block_table_gpu`、`block_table_row_lens`。来源与 DSV4 相同，取自 `CommonAttentionMetadata.unified_kv_*`
   （参照 `vllm/models/deepseek_v4/sparse_mla.py` L141–152、L313–324）。
3. **构造函数签名**：`build_sparse_mla_unified_kv_metadata(common_attn_metadata, *, num_decodes, num_decode_tokens, req_id_per_token, is_valid_buffer)`。
4. **原文锚点**（docstring 一字不差）：
   - `policy.py`：

     ```python
         return "partial" if is_sparse_main_mla_spec(kv_cache_spec) else "full"


     def is_sparse_main_mla_spec(kv_cache_spec: KVCacheSpec) -> bool:
         """Whether the spec is a top-k-selected main MLA cache.

         DeepSeek V4 C4A is compressed sparse attention: its main compressed KV
         cache can use partial residency, while the C4 indexer cache (model_version
         unset) and C128A/HCA stay full-transfer. DeepSeek V3.2 (and GLM-5) select
         raw tokens from an uncompressed main cache stored in the 656-byte
         ``fp8_ds_mla`` layout; their indexer K caches carry no cache dtype string
         and stay full-transfer.
         """
         from vllm.v1.kv_cache_interface import MLAAttentionSpec

         if not isinstance(kv_cache_spec, MLAAttentionSpec):
     ```

   - `staging_registry.py`：`def _is_staged_spec(spec) -> bool:` 的 docstring 为
     `"""DeepSeek V4 stages every C4 layer; V3.2-style models their main cache."""`
   - `kv_cache_utils.py`：`_split_unified_kv_sparse_mla_groups` 的 docstring 为

     ```python
         """Give every partial-residency sparse MLA layer its own KV cache group.

         Each layer selects its own top-k pages, so residency (and therefore the
         block table) is per layer. The full-transfer layers (e.g. the DeepSeek
         V3.2 indexer K caches) keep one shared group. Grouping depends only on the
         layer specs, so producer and consumer agree on it.
         """
     ```

   - `peer_fetch_negotiation.py` 的 `packed_layout()` 过滤：

     ```python
             target_page = get_unified_kv_config().csa_storage_page_size
             # Mirror the consumer-side geometry filter: only the partial-residency
             # layers (the configured CSA storage page) join the fast path, so the
             # engine's layer-offset table and ordinal map describe those layers only.
             # Full-attention caches at the default page stay on the host path.
             from vllm.v1.unified_kv.policy import is_sparse_main_mla_spec

             ordered = sorted(regions.values(), key=lambda region: region.region_ordinal)
             ordered = [
                 region
                 for region in ordered
                 if is_sparse_main_mla_spec(self._layer_spec(region.layer_name))
                 and self._storage_block_size(region.layer_name) == target_page
             ]
     ```

### 4.4 1D handoff 尾页 pin 与工具：Step I–J

- [ ] **Step I**（`base_scheduler.py::_build_unified_kv_producer_handoff`，HEAD L609）：decode 会往 prompt 的最后一个不满页里追加写入，
      该页若是远端，写入会丢。尾页 pin 原来只在 `config.archive_enabled` 时执行，改为
      `pin_tail = config.archive_enabled or spec.model_version != "deepseek_v4"`（只针对 `partial_layers` 且 `num_prompt_tokens % block_size != 0`，
      用尾页替换得分最低的暖页，与 archive 路径同一算法）。DSV4 行为不变。
- [ ] **Step J** 启动脚本与回归驱动：**以 M3 恢复包里的版本为模板反推**（M3 版本当初就是从 V3.2 版本复制修改的）：
    - `pd_dsv32_run/run_dsv32_pd.sh` ← `recovered_new_files/pd_minimax_m3_run/run_minimax_m3_pd.sh`：环境变量前缀 `M3_PD_` → `DSV32_PD_`；模型路径；
    加回 `--tokenizer-mode deepseek_v32`；`--kv-cache-dtype fp8`；`--cpu-offload-gb 160`；去掉 `--block-size 128`、`--language-model-only`、
    `--attention-config indexer_kv_dtype`；decode compilation config 改为 `{"cudagraph_capture_sizes":[1,2,4,8],"cudagraph_mode":"PIECEWISE"}`
    并设 `UNIFIED_KV_FULL_CUDAGRAPH_DECODE=0`（UKV=1 时）。保留 `*_BATCH_SIZES=`（空）+ `*_HOLD_SECONDS` 只起服务的模式。
    - `tests/models/deepseek_v32/run_unified_kv_pd_regression.py` ← M3 驱动：`EOS_TOKEN_ID = 1`、fixture 目录、`M3_REGRESSION_*` → `DSV32_REGRESSION_*`；
    去掉 `thinking_mode`（先确认 V3.2 模板默认不进 thinking，即 EOS 能在预算内出现）。**保留 margin 记录**（`DSV32_REGRESSION_LOG_MARGINS=1`），后面的精度判定离不开它。
    - `pd_dsv32_run/check_peer_fetch_v32_geometry.py` ← `recovered_new_files/pd_minimax_m3_run/check_peer_fetch_m3_geometry.py`：61 层、41,984 B 页、mid-run install、late-waiter 检查。
    - 单测 `tests/v1/unified_kv/test_dsv32_grouping.py`、`test_dsv32_split_attention.py`（见 §4.6）。

### 4.5 1E 共享正确性修复（V3.2 与 M3 都依赖，在 Phase 1 就全部做完）

**原理**：这些都是"完成信号与数据可见性脱节"或"唯一副本被回收"一类的并发缺陷，与模型无关。V3.2 会话结束时留下一个
没复现出来的 bs=2 翻转（token 4，margin 4.5–7.25，不是平局），当时怀疑是 decode 侧竞态；M3 会话后来在同一套 provider/worker 上
定位到的 S5–S7 正好属于这一类。**推测**它们就是那次翻转的原因，需要在 §4.6 的验证中确认。

| # | 修复 | 文件 | 来源 | 不修的症状 |
| --- | --- | --- | --- | --- |
| S1 | 完成等待用 wrap-safe 的"已到达"：`static_cast<int32_t>(completed - fetch_seq) >= 0`，替换 `== fetch_seq`（HEAD L763、L792） | `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` | V3.2 §6.1 | 准入晚到时计数越过目标值 → 永久等待 / fault 10 / 间歇性数据损坏 |
| S2 | `AdmissionWorker::run` 中未消费的 `mirror_requests` 与错误路径 `on_complete` 的 DECREF 包在 `py::gil_scoped_acquire` 里（HEAD L7832–7868） | `csrc/unified_kv_lru/unified_kv_lru.cu` | V3.2 §6.2 | `PyObject_GC_Del` 段错误 |
| S3 | 传给准入的是原始 cache 张量，view 只给 attention 用 | `flashmla_sparse.py` | V3.2 §6.3 | "Inplace update to inference tensor" |
| S4 | 尾页 pin（§4.4 Step I） | `base_scheduler.py` | V3.2 §6.4 | decode 写入丢失 |
| S5 | **暖页 pin 必须传给 AUTOMATIC 准入**：C++ `AdmissionWorker.submit` 增加可选参数 `pinned_by_req` 并传给规划器；Python 侧按 `warm_pin_groups(group_idx)` 以 `(request_id, generation)` 组装 | `unified_kv_lru.cu`、`vllm/v1/unified_kv/worker_placement.py` | M3 `[488]`、`[490]`、`[491]` | 守恒关闭时 producer 已释放暖页的块，decode 端是唯一副本却被选为 victim；再取时读到被别的请求 prefill 复用的块，bs≥2 才出现 |
| S6 | **`wait_stream` 只在 `prepared.staged` 时跳过**，`released` 不再跳过 | `vllm/v1/unified_kv/staging_provider.py` | M3 `[560]` | worker 线程在无拷贝时先 release，主流跳过设备端等待，attention 在数据落地前开读 |
| S7 | **无拷贝的层也要等落地**：`AdmissionWorker::process` 中 `if (slots.empty() && task.control_ptr != 0)` 时在 worker 流上调用 `fetch_landed_fn_(...)` 后再记录完成 | `unified_kv_lru.cu` | M3 `[606]` | 完成回调提前释放 staging 分区；被任何同步掩盖，只在严格 margin 下可见 |
| S8 | 调试工具：`page_sha256` 先 `.view(torch.uint8)` 再转 numpy；`pull_worker` 抽样哈希下标取 `{0,1,n-2,n-1} ∩ range(n)`；新增 `UNIFIED_KV_DEBUG_POISON_KV`（KV 池、packed backing、staging 初始化为 bf16 30.0）；`_MAX_PAGES_PER_REQUEST = 8192` 检查 | `nixl/base_worker.py`、`nixl/pull_worker.py`、`staging.py`、`gpu_model_runner.py`、`staging_registry.py` | M3 `[535]`、`[540]`、`[392]`、`[208]` | 诊断开关本身崩溃（bf16 无法转 numpy、页数 < 4 时 IndexError）；超过 8192 页时 LRU 静默忽略 |

S5–S8 的原文都在 `existing_file_hunks.md`，对应编号即可直接抄；其中 `[488]` 的第一个 hunk 依赖 §4.2 Step G 的写法。

对应单测（随 hunk 一起加）：`test_worker_lru_cpp.py::test_admission_pipeline_never_evicts_warm_pinned_pages`（S5，旧 `.so` 失败）、
`test_staging_provider.py::test_wait_stream_orders_consumer_after_early_worker_release`（S6，`git stash` 掉修复后失败）。

### 4.6 1F 编译与验证 → Gate 1

**编译**（任何 `.cu` 改动之后都要做；`.so` 用原子 `mv` 替换，替换后重启服务才生效）：

```bash
export PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST="9.0"
SP=.venv/lib/python3.12/site-packages
for ext in unified_kv_detect unified_kv_lru unified_kv_peer_fetch; do
  (cd csrc/$ext && MAX_JOBS=16 ../../.venv/bin/python setup.py build_ext --inplace)
done
# 逐个备份 site-packages 中的旧 .so，再 cp 到临时名 + mv -f 覆盖
```

**单测**：

```bash
CUDA_VISIBLE_DEVICES=7 UNIFIED_KV_CONSERVE_POOL=0 .venv/bin/python -m pytest \
  tests/v1/unified_kv/test_dsv32_split_attention.py tests/v1/unified_kv/test_dsv32_grouping.py \
  tests/v1/unified_kv/test_detect_kernel.py tests/v1/unified_kv/test_worker_lru_cpp.py \
  tests/v1/unified_kv/test_staging_provider.py -q
```

- split 与单遍在 656 B 布局上一致：remote_fraction 0 / 0.3 / 1.0（**1.0 必须过**），以及空行合并；
- 分组谓词：只有主 MLA 层是 partial；detect 宽度 2048；
- §3.3 失败集合不变。

**几何冒烟**：`check_peer_fetch_v32_geometry.py`。

**baseline 与 fixture**（plain NIXL，`DSV32_PD_UNIFIED_KV=0`）：

- [ ] 录 4 个 fixture：32 token / ignore_eos 64 × bs1 / bs2，带 margin。
- [ ] **先量化 baseline 自身的不确定性**（M3 会话的经验：后面能不能下结论，取决于这一步）：同一次启动内 bs1 重复 3 次、bs2 重复 ≥5 次，
      再重启复验一次。记下 bs2 在哪些位置、以什么 margin 翻转。V3.2 已知：baseline 在 bs=2 会在 (A)/(D) 之间翻答案字母；
      bs=1 在 `66f41348` 第 5–7 位附近有 margin≈0 的平局。

**Unified KV e2e**（`DSV32_PD_UNIFIED_KV=1`，ratio 0.4，peer-fetch、handoff 必需）：

- [ ] 门禁矩阵：bs1/bs2 × 32 token / ignore_eos 64，各 ≥5 轮；**生产配置**（不开 §7 中任何会同步的调试开关）。
- [ ] 通路：peer-fetch 4 rank READY，`remote_page_count_peak` 远大于 0（上次约 6771，约 60% 远端），split stats 约 1200/2048 来自 staging。

**Gate 1 通过标准**：

1. bs=1：到 EOS 为止 token 全部一致；不一致只允许出现在 baseline 自身 margin≈0 的位置。
2. bs=2：在 baseline 自身稳定的位置上到 EOS 为止全部一致；每次翻转都要有 margin 证据，并且能在 baseline 的重复运行里找到同类翻转。
3. 上次那种"margin 4.5–7.25 处翻转"**不应再出现**；若仍出现，按 §7.2 的二分流程查（先 `UNIFIED_KV_WORKER_PLACEMENT_FAST_PATH=0` 关准入）。
4. §3.3 失败集合不变。

---

## 5. Phase 2：MiniMax M3

### 5.1 原理

M3 在 Phase 1 的基础上要多做三件事：

1. **新的 spec 类型**：稀疏主 KV 与稠密层形状完全相同，只能用类型标记区分；V3.2 的谓词推广为 `is_sparse_main_spec`。
2. **新的拆分 decode**：GQA 的 Triton decode kernel 增加 `TWO_SOURCE` 模式，每个 top-k 条目按当步解析好的 `(物理页, staging 槽)` 二选一取页，
   不读块表、不改条目顺序，因此逐位一致。
3. **新的 packed 布局问题**：page 128、bf16、HND 物理布局，暴露出两个 V3.2 碰不到的布局 bug（packed reshape 与 index K 写入地址）。

### 5.2 2A baseline（先于任何 M3 代码改动）

- [ ] 拷入启动脚本与回归驱动：`cp -r /root/minimax_m3_rebuild/recovered_new_files/{pd_minimax_m3_run,tests/models} ...`（其余新文件在 2B 拷）。
- [ ] 启动参数（脚本里已有）：`--block-size 128`（**必须**：vLLM 按第一个注意力层选 block size，M3 第一层是稠密 FlashAttention，偏好 16，
      稀疏层只接受 128，否则报 `No common block size for 16`）、`--language-model-only`、`--moe-backend triton`、
      `--attention-config '{"indexer_kv_dtype": "bf16"}'`、`--kv-cache-dtype auto`、TP4 + EP、`--max-model-len 16384`。
- [ ] 回归请求带 `chat_template_kwargs: {"thinking_mode": "disabled"}`：模板默认 adaptive thinking，会先输出 `<mm:think>`，64 token 内到不了 EOS，
      "只比到 EOS" 就悄悄变成了"全部比较"。
- [ ] 起服务并录 fixture：

  ```bash
  M3_PD_DROP_CACHES=1 M3_PD_UNIFIED_KV=0 M3_PD_BATCH_SIZES= M3_PD_HOLD_SECONDS=86400 \
    pd_minimax_m3_run/run_minimax_m3_pd.sh > /tmp/m3_pd_launch.log 2>&1 &
  # 出现 "holding servers" 后
  bash /root/minimax_m3_rebuild/source/tmp_scripts/m3_p0_baseline_matrix.sh
  ```

- [ ] 重启复验（`m3_p0_restart_verify.sh`）。上次的参照值：两条样本 11,730 / 10,636 token（92 / 84 页），都输出 `The correct answer is (A)`，EOS 在第 7 位；
      同启动、重启、bs1 vs bs2 的 token 与 margin **全部逐位相同**；到 EOS 最小 margin 1.25 / 1.75。**与 batch 无关是 M3 的关键性质**：后面 bs≥2 的任何偏差都不能归因于 baseline。
      冷启动约 9–11 分钟；bs1 一轮 32 token 约 72 s。

### 5.3 2B 打补丁

```bash
cd /dockerdata/vllm-unified-memory-pool
cp -r /root/minimax_m3_rebuild/recovered_new_files/{pd_minimax_m3_run,tests,vllm} .
H=/root/minimax_m3_rebuild/existing_file_hunks/existing_file_hunks.json
python /root/minimax_m3_rebuild/tools/apply_hunks.py $H . --dry-run   # 先确认
python /root/minimax_m3_rebuild/tools/apply_hunks.py $H .
```

- 脚本先做两组重命名：`is_sparse_main_mla_spec → is_sparse_main_spec`、`_split_unified_kv_sparse_mla_groups → _split_unified_kv_partial_groups`，再按顺序打 hunk。
- 在干净的 HEAD 上 dry-run 时，74 个 hunk 中只有 7 个不匹配，全部落在 §4.3 契约与 §4.2 Step G 规定的代码上；Phase 1 按契约写完后应当全部命中。
  S5–S8 若已在 Phase 1 打过，会显示 `PRESENT`。
- 自动跳过：`[545]`（试验性 TMA fence，已回滚）、`[176]` 的 `gpu_model_runner.py`（被 `[215]` 取代）。
- 仍有 `NOMATCH` 的，对照 `existing_file_hunks.md` 手工合并。

M3 的改动按原理归类（详细说明见 `REBUILD_CHECKLIST.md` §5）：

| 层次 | 改动 |
| --- | --- |
| 分类 | `kv_cache_interface.py` 新增 `BlockSparseAttentionSpec(FullAttentionSpec)`；M3 稀疏层 `get_kv_cache_spec` 返回它；谓词对它返回 True；negotiation 过滤在没有层使用 CSA storage page 时退回 partial 层自身的 page，partial 层 page 不一致时 `PeerFetchRejected`；`resolve_staging_index_topk(hf_text_config, tp)`（MLA 用 `index_topk`，block-sparse 用 `sparse_topk_blocks × max(1, sparse_num_index_heads // tp)`），`gpu_worker` / `gpu_model_runner` 改用它 |
| 生产侧暖页 | M3 indexer metadata 新增 `unified_kv_prefill_chunk`；`observe_warm_pages` 把 `[H, tokens, topk]` 块号转成 `[tokens, H*topk]` 行（乘 `block_size`）交给收集器，prefill top-k 后调用 |
| 拆分 decode | `common/ops/sparse_attn.py` 的 `_gqa_sparse_decode_kernel` 增加 `TWO_SOURCE`；新文件 `sparse_gqa_split.py`（`resolve_split_sources` + `SparseGQAUnifiedKVDecoder`）；`common/sparse_attention.py` 的 builder / Triton impl 接入，`build_for_cudagraph_capture` 强制 `unified_kv = None`，混合 batch 与 `decode_query_len != 1` 报错 |
| CUDA graph | nvidia、amd 的 `model.py`：`_run_attention` 改为 `@eager_break_during_capture(always=True)`（问题 M1） |
| packed 布局 | `vllm/v1/worker/gpu/attn_utils.py` packed 分支先 view 物理 HND 再 permute 成逻辑 NHD（问题 M2）；`fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu` 按 index cache 的真实 stride 写 index K（问题 M3） |

### 5.4 2C 编译与验证 → Gate 2

- [ ] 重编 `_C_stable_libtorch`（含 M3 融合 insert kernel 的修复）：在仓库外的 CMake 树里只编这一个 target，
      必须加 `-DFETCHCONTENT_FULLY_DISCONNECTED=ON`（否则卡在 FetchContent 联网拉 triton）。完整命令见 `REBUILD_CHECKLIST.md` §5.1。
      若 Phase 2 才打 S5/S7，还要重编 `unified_kv_lru`。验证：`python -c "import unified_kv_lru as m; print(m.AdmissionWorker.submit.__doc__)"` 能看到 `pinned_by_req`。
- [ ] 单测（全部要过）：

  ```bash
  CUDA_VISIBLE_DEVICES=0 UNIFIED_KV_CONSERVE_POOL=0 .venv/bin/python -m pytest \
    tests/v1/unified_kv/test_minimax_m3_grouping.py tests/v1/unified_kv/test_minimax_m3_split_attention.py \
    tests/v1/worker/test_attn_utils.py::test_reshape_packed_hnd_exposes_logical_nhd \
    "tests/kernels/test_fused_minimax_m3_qknorm_rope_kv_insert.py::test_sparse_insert_packed_layout" \
    tests/v1/unified_kv/test_dsv32_grouping.py tests/v1/unified_kv/test_dsv32_split_attention.py -q
  ```

  关键用例：`test_two_source_decode_is_bitwise_identical`（双源与单源逐位相同）、`test_sparse_attention_eager_break_is_unconditional`。
- [ ] `python pd_minimax_m3_run/check_peer_fetch_m3_geometry.py`（双卡，57 层），加 `--copy-mode 6` 校验默认拷贝模式：64 KiB 页下 mode 6 的槽环缩到 3 个（每个消费者 warp 一个）。
- [ ] e2e 矩阵（生产配置，不开调试开关）：

  ```bash
  M3_PD_DROP_CACHES=1 M3_PD_UNIFIED_KV=1 M3_PD_BATCH_SIZES= M3_PD_HOLD_SECONDS=86400 \
    pd_minimax_m3_run/run_minimax_m3_pd.sh > /tmp/m3_pd_launch.log 2>&1 &
  bash /root/minimax_m3_rebuild/source/tmp_scripts/m3_p6_full.sh > /tmp/m3_p6_prod.log 2>&1
  .venv/bin/python /root/minimax_m3_rebuild/source/tmp_scripts/m3_p6_analyze.py /tmp/m3_p6_prod.log
  ```

**Gate 2 通过标准**（上次的最终结果）：bs1/bs2 × 32 / ignore_eos 64 各 5 轮，门禁 20/20、**严格 margin 20/20**，EOS 之后也无翻转；
peer-fetch 4 rank READY，`remote_page_count_peak` 上千（上次 3135）；§3.3 失败集合不变。只过门禁不算通过——上次有一个阶段门禁全过，
但 `66f6bcf3` 的 margin 稳定偏成 9.375（fixture 9.5），那正是 S7。

---

## 6. Phase 3：联合回归与提交

**原理**：Phase 2 改了 Phase 1 用到的共享代码（谓词与分组函数改名、negotiation 过滤、staging top-k 解析、packed reshape、
S5–S8 若在 Phase 2 才落地），所以 V3.2 的 Gate 1 结果不能直接沿用。

- [ ] 重跑 V3.2 的 Gate 1 矩阵与单测，对比 Phase 1 的结果。packed reshape 修复（M2）对 V3.2 的三维 MLA cache 预期是 no-op，靠这次重跑确认。
- [ ] DSV4 回归：`tests/models/deepseek_v4/test_unified_kv_grouping.py` 及 DSV4 e2e 驱动（S1/S2/S5–S7 修在 DSV4 也走的路径上）。
- [ ] §3.3 失败集合不变。
- [ ] 按下面的顺序切提交并推到远端：
  1. 谓词 / staging 与 negotiation 过滤 / 分组 / 索引器名（V3.2 A–C）
  2. 几何：656 B / copy mode / detect 宽度 / worker 形状（D–G）
  3. V3.2 拆分 decode + 一致性单测（H）
  4. 尾页 pin + V3.2 启动与回归工具（I–J）
  5. 共享正确性修复 S1–S8 + 单测
  6. M3：spec 与分组、暖页、双源 kernel 与 decoder、eager break、packed reshape、insert kernel 修复、工具与单测

  不要开零碎的 PR；每一行都要人工 review（AGENTS.md）。

---

## 7. 问题清单与排障方法

### 7.1 已知问题

| # | 模型 | 现象 | 根因 | 修复 |
| --- | --- | --- | --- | --- |
| V1 | V3.2 | 永久等待 / fault 10 / 间歇损坏 | 完成等待用 `==`，计数越过目标 | S1 |
| V2 | V3.2 | 准入里 `PyObject_GC_Del` 段错误 | 无 GIL 时 DECREF | S2 |
| V3 | V3.2 | "Inplace update to inference tensor" | 把 InferenceMode 下的 view 传给准入 | S3 |
| V4 | V3.2 | decode 写入丢失 | 尾页不在暖页集 | S4 |
| V5 | V3.2 | `"V3.2 does not support dynamic topk length"` | 给未打补丁的 sparse FP8 decode 传了 `topk_length` | 启动探测失败时只用 -1 padding |
| V6 | V3.2 | copy mode 6 启动失败 / 共享内存不足 | 41,984 B 页 × 24 槽 | mode 6 在启动时按页大小缩环（V3.2 5 槽）；其余流水模式仍退 mode 0 |
| M1 | M3 | 短 warmup 通过，第一条长请求 decode 非法访存 | FULL graph capture 时 `unified_kv=None`，单源 kernel 被录进图；回放把块表里远端页的 `-1` 当物理页号 | `@eager_break_during_capture(always=True)` |
| M2 | M3 | decode CUDA graph profiling 报 Q/KV head 数不整除 | packed 路径先 view 逻辑形状再 permute，HND 页仍是 HND，FlashAttention 把 page 轴当 `num_heads_k` | 先 view 物理布局再 permute |
| M3 | M3 | bs=1 argmax 对但 margin 偏（5.75 vs 2.75），另一条在 token 0 翻转，越跑越坏 | 融合 kernel 写 index K 按连续 `sm*128` 寻址；packed 下块 stride 是整帧（1,867,776 个 bf16 元素），index K 全部写错位置并踩坏其他层 | 按 `(sm / ibs) * s_block + (sm % ibs) * s_token` 寻址，重编 `_C_stable_libtorch` |
| M4 | M3 | bs=2 在 EOS 前翻转（baseline margin 7.875 处也翻） | 暖页被 AUTOMATIC 准入换出 | S5 |
| M5 | M3 | 加了 pin 之后反而更差 | 无拷贝时 worker 先 release，`wait_stream` 跳过等待 | S6 |
| M6 | M3 | 门禁全过，严格 margin 稳定偏一点（9.375 vs 9.5） | 无拷贝层不等落地就记录完成 | S7 |

运维类问题（block size、thinking、pinned 内存、MPS 残留、代理 503、`.so` 替换、后台等待脚本误判）见 §3.2 与 `REBUILD_CHECKLIST.md` §7。

### 7.2 精度排障方法（两次会话的教训）

精度问题的共同形态是：**argmax 往往还对，margin 先偏**；加任何同步、日志或额外 GPU 工作都可能让问题消失。所以：

1. **判定用 margin 而不是 token**。先确认 baseline 自身在该位置是否稳定（§4.6、§5.2）。
2. **每个诊断开关先问"它改不改时序"**。M3 会话里最大的弯路是：所有实验都开着 `UNIFIED_KV_DEBUG_CHECK_FAULT=1`，它让 `wait_host` 每层同步一次 host，
   把 S7 掩盖了，导致"关掉准入就精确"被误读成"问题在准入"。判别实验必须同时关掉这类开关。
3. **二分顺序**（每步只动一个因素）：
   1. `UNIFIED_KV_WORKER_PLACEMENT_FAST_PATH=0`（关准入，miss 每步重取）→ 精确则问题在准入；
   2. `UNIFIED_KV_ADMISSION_PLAN_THREADS=1` → 排除并行规划竞争；
   3. `UNIFIED_KV_DEBUG_POISON_KV=1`（只在 decode 开）→ 输出变乱码说明读到了从未写入的页；仍连贯则怀疑"写入地址错"（M3 就是这样定位的）；
   4. `UNIFIED_KV_DEBUG_VERIFY_PAGES=1`（M3 decoder 内置；每层每步对选中页做整数校验和，同一 (request, page) 字节不得变化）→ 定位页内容被改写；
   5. `UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1` → producer 页在安装期间被改写时打印 `ukvhash-mutated`。
4. **结论在生产配置下复核**：调试开关全部关掉，跑完整矩阵。

### 7.3 调试开关速查

| 开关 | 作用 | 改变时序？ |
| --- | --- | --- |
| `UNIFIED_KV_DEBUG_CHECK_FAULT=1` | producer 故障与 source bounds 检查（默认关时故障表现为垃圾数据而非报错） | **会**（每层 host 同步） |
| `UNIFIED_KV_DEBUG_VERIFY_PAGES=1` | 页校验和；打印首次 remap 与 pin 数 | **会**（每层同步） |
| `UNIFIED_KV_SPLIT_STATS_EVERY=N` | 每 N 次 decode 打印本地/远端条目数 | 会 |
| `UNIFIED_KV_MLA_TOPK_LENGTH=0` | V3.2 split decode 两遍不传 `topk_length`，回到 -1 掩码（切分归约顺序随之改变） | 会（远端一遍变慢） |
| `UNIFIED_KV_PAGE_HASH(_ALL)=1` | producer 页哈希 | 会 |
| `UNIFIED_KV_DEBUG_POISON_KV=1` | KV 池与 staging 初始化为 bf16 30.0 | 否 |
| `UNIFIED_KV_WORKER_PLACEMENT_FAST_PATH=0` | 关准入快路径 | 行为变化 |
| `UNIFIED_KV_ADMISSION_PLAN_THREADS=1` | 单线程规划 | 行为变化 |
| `*_REGRESSION_SAMPLE_IDS` / `*_REGRESSION_LOG_MARGINS=1` | 只跑指定样本 / 记录 margin | — |

---

## 8. 第一版不做

| 项 | 说明 |
| --- | --- |
| 守恒池 / writeback | V3.2 已支持（拆分解码走原生 writeback 准入，scratch 按 656 B/token，需 `UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS>=61`）；M3 的拆分解码仍不写回，开守恒在首个部分驻留 decode 时报错 |
| indexer / index cache 容量 | V3.2 单一 61 层 bundle，indexer 区按同一 stride 补齐，约 80% 浪费（后续可参考 HiSparse 的分 family 思路，不直接复用其类）；M3 的 packed full region 同样有浪费 |
| peer-fetch 大页流水 copy mode | mode 6 的槽环在启动时按页大小缩小（V3.2 5 槽、M3 3 槽，在途字节与 DSV4 的 24 槽相当），V3.2 / M3 默认走 mode 6；mode 1/3/5/7 仍是固定 24 槽，大页退 mode 0 |
| copy mode 5/6/7 的发布顺序 | 已修复：流水拷贝返回后 CTA 先同步，再由 thread 0 计完成并发布 `completion_seq`（与 mode 8 相同），各发 store 的 warp 此前已等完自己的 bulk group |
| 混合 prefill/decode 进入拆分路径 | `NotImplementedError` |
| V3.2 FULL cudagraph decode | 只做 PIECEWISE |
| M3 TP8 | 4 个 KV head 会复制，可能重复取页或准入，第一版固定 TP4 |
| `max_model_len` 超过 8192 页 | V3.2 512K、M3 1M |
| GLM-5.1、MSA（SM100） | 未尝试 |

---

## 9. 文件地图

| 区域 | V3.2（Phase 1） | M3（Phase 2） |
| --- | --- | --- |
| 谓词 / spec | `vllm/v1/unified_kv/policy.py` | + `vllm/v1/kv_cache_interface.py` |
| 分组 | `vllm/v1/core/kv_cache_utils.py` | 同左（改名） |
| 暖页 | `vllm/model_executor/layers/sparse_attn_indexer.py` | `vllm/models/minimax_m3/common/indexer.py` |
| staging | `staging_registry.py`、`staging_provider.py`、`staging.py` | + `resolve_staging_index_topk` |
| negotiation / handoff | `nixl/peer_fetch_negotiation.py`、`nixl/base_scheduler.py` | negotiation 过滤推广 |
| peer-fetch | `vllm/v1/unified_kv/peer_fetch.py`、`csrc/unified_kv_peer_fetch/` | — |
| 拆分 decode | **新** `sparse_mla_split.py`、`flashmla_sparse.py` | **新** `sparse_gqa_split.py`、`common/ops/sparse_attn.py`、`common/sparse_attention.py` |
| 准入 / LRU | `csrc/unified_kv_lru/`、`worker_placement.py` | — |
| detect | `csrc/unified_kv_detect/` | — |
| 布局 / kernel | — | `vllm/v1/worker/gpu/attn_utils.py`、`csrc/libtorch_stable/fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu`、`minimax_m3/{nvidia,amd}/model.py` |
| 工具 | **新** `pd_dsv32_run/`、`tests/models/deepseek_v32/`、`tests/v1/unified_kv/test_dsv32_*.py` | **新** `pd_minimax_m3_run/`、`tests/models/minimax_m3/`、`tests/v1/unified_kv/test_minimax_m3_*.py` |

---

## 10. 2026-10-15 执行结果与环境备注

### 10.1 结果

| 项 | 结果 |
| --- | --- |
| 单测失败集合 | HEAD 49 = 改动后 49（另新增 V3.2/M3 单测全部通过） |
| V3.2 Gate 1 | 40 轮 Unified KV（Phase 1 与最终代码各 20 轮）答案集合与 30 轮 baseline 一致；pos 5 margin 均值无方向性偏移；`remote_page_count_peak` 6771 / 12871 |
| M3 Gate 2 | 与同一启动模式的 fixture 比：门禁 20/20、严格 margin 20/20；`remote_page_count_peak` 3135 / 5985 |
| DSV4 回归 | P/D `--mode pd`：`66f41348` 全部一致；`66f6bcf3` 尾部 token 噪声（答案 `(A)` 不变），最终代码 1/7、HEAD 0/7，非回归 |

### 10.2 baseline 本身的不确定性

- V3.2：同一启动内 bs=1 也不确定，pos 5（`A`/`D`）与 pos 6（`).`/`)`）翻转，margin < 1.75；只能按分布比较。
- M3：同一启动内逐位确定，但**启动之间是双峰的**（`66f6bcf3` 首 token margin 2.75 或 3.0，7 次 UKV=0 启动 4:3）。
  KV dump 显示同一模式下 UKV=0/1 的 KV 逐字节相同。严格 margin 必须对照同模式的 fixture；
  已排除 FlashInfer autotune、index top-k autotune、编译缓存与跨进程残留显存。

### 10.3 环境备注

- `nvidia-cutlass-dsl-libs-base` 会覆盖 `libs-cu13` 的 `cutlass/cute/experimental/__init__.py`（变成抛 `NotImplementedError` 的桩），
  所有 CuTe DSL 编译失败。安装后执行
  `uv pip install --python .venv/bin/python --reinstall-package nvidia-cutlass-dsl-libs-cu13 "nvidia-cutlass-dsl-libs-cu13==4.5.2"`。
- DSV4 离线 baseline 录制需 `UNIFIED_KV_CONSERVE_POOL=0`；DSV4 P/D 回归需 `--mode pd`，本机 decode 用
  `UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.80`（0.85 在 CUDA graph capture 时 OOM）。
