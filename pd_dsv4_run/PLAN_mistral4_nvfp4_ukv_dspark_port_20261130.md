# 计划：在 UKV 树中移植 `Mistral-Large-4-1T-A52B-NVFP4` 的 `DSpark (k=3)` 投机解码栈并完成 32 卡 `ISL~512K` 压测

- **日期**：2026-11-30
- **状态**：待新 Session 执行
- **前置参考文档**：
  - [`HANDOFF_mistral4_nvfp4_ukv_backport_M0_20261125.md`](HANDOFF_mistral4_nvfp4_ukv_backport_M0_20261125.md)（M0 基线移植与跨层共享修复）
  - [`SPEC_mistral4_nvfp4_base3_hisparse_ukv_params_and_launch_20261128.md`](SPEC_mistral4_nvfp4_base3_hisparse_ukv_params_and_launch_20261128.md)（Mistral-4 六线参数与 `PP2 (35,37)` 规范）
  - [`REPRO_mistral4_nvfp4_2p2d_isl512k_multi_sla_20261129.md`](REPRO_mistral4_nvfp4_2p2d_isl512k_multi_sla_20261129.md)（`786K / 49,152` 页 `CSA=16` 解锁与 No-MTP 三线基线）
  - [`REPORT_ukv_mtp_full_step_graph_and_dpm_20261127.md`](REPORT_ukv_mtp_full_step_graph_and_dpm_20261127.md)（UKV 多 Token `DPM` + 单体 `FullStepUKVGraphManager` 参考实现）

---

## 0. 目标与边界

### 0.1 核心目标
在 UKV（vLLM V1 Runner）代码树上完整支持 `Mistral-Large-4-1T-A52B-NVFP4` 的原生 `DSpark` 半自回归块投机解码，对齐 CLI 契约：

```bash
--speculative-config '{"method":"dspark","num_speculative_tokens":3}'
```

并依次通过 `PP1×TP8` 精度门禁、`PP2×TP4 (35,37)` 跨阶段隐状态门禁、**UKV 分支（V1 Runner）`Base DP8 + DSpark k=3` 与上游 V2 Runner 同构性能对齐门禁（Parity Gate）**、`1P1D` UKV 交接与 `next_n=4` 全步图门禁，最终在 **集群 1（32 卡：`28.12.24.7, 28.12.27.109, 28.12.131.138, 28.12.129.234`）** 上完成 `ISL ~ 512K`（`--max-model-len 786432`、`--max-context-length 750000`、`CSA page_size=16`、`49,152` 页）AgentX 正式压测，与集群 2（`HiSparse DP8 + DSpark k=3`）及集群 3（`Base DP8 + DSpark k=3`，上游 V2 Runner）形成严格对齐的三线对比。

### 0.2 关键代码树与运行环境

| 角色 | 路径 | 说明 |
| :--- | :--- | :--- |
| **上游参考树（V2 Runner，已原生支持 DSpark）** | `/dockerdata/vllm_qwen38_hisparse` | 所有 Mistral-4 `DSpark` 模型、配置、采样与 `TritonMLA` 滑窗算子的权威参考源 |
| **UKV 源工作树（V1 Runner）** | `/dockerdata/wt-ukv-mistral4`（分支 `ukv-mistral4-nvfp4`） | 本计划的所有 Python 与 C++/CUDA 源码修改落盘于此 |
| **786K 隔离部署树（含 `49,152` 页扩展）** | `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k` 及 `_ext` | 承接构建产物与多机分发；**严禁污染原 `kc1_mistral4_p16_dp4`（202K 基线树）** |
| **UKV Python 环境** | `/dockerdata/ukv3m/venv_hk0118/bin/python` | `torch 2.11.0+cu130`、`humming 0.1.18`、`mistral_common 1.13.1` |
| **模型权重** | `/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4` | 32 分片；内置 38 个 `mtp_dspark.*` BF16 权重张量与 `params.json["mtp"]` |
| **512K 过滤数据集** | `/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-750k-win-isl512k` | SHA256 `62f136a8baa2f258d9114ce25676824d378a29fe57ea34f25a478e0362886104`，35 条会话，raw `ISL` 均值 `512.4K` |
| **专属执行集群（集群 1，全部 Gate 0–4 均在此执行）** | `28.12.24.7`、`28.12.27.109`、`28.12.131.138`、`28.12.129.234`（port `36022`） | 全部实验严格限定在集群 1（4 × 8×H20-3e = 32 卡）执行；已完成 `trust_merge.sh`、568 GB 模型与双环境分发；**严禁触碰集群 2（`130.156, 26.167, 25.181, 129.138`，端口 `8198`/`50058`）与集群 3（`25.214, 128.230, 25.24, 131.87`，端口 `8199`/`50059`）** |

### 0.3 Checkpoint 内置 DSpark 规格（实测自 `params.json` 与 `consolidated.safetensors.index.json`）

```json
"mtp": {
  "n_layers": 3,
  "depth": 3,
  "ragged_attention": "2048,2048,2048",
  "target_activation_layers": "1,18,36,54,71",
  "norm_strategy": "eagle",
  "dspark": {
    "markov_rank": 512,
    "head_type": "rnn",
    "draft_input": "position_specific"
  }
}
```

- **草稿骨干**：3 层稠密非因果（`non_causal=True`）滑窗 MLA（`sliding_window = 2048 + 3 = 2051`，无稀疏索引器、无 MoE，沿用目标模型 YaRN 而无 LeRoPE），权重全为 BF16（`mtp_dspark.backbone.layers.{0..2}.*`）。
- **多深度隐状态汇聚**：采集目标模型 5 个层的残差流激活 `target_layer_ids = [1, 18, 36, 54, 71]`（vLLM `aux_hidden_state_layers` 语义为 `i + 1`，即 `[2, 19, 37, 55, 72]`），拼接 `5 × 6144 = 30720` 后经 `target_projection` + `target_norm` 投影回 `6144`。
- **锚点首位预测 + RNN 马尔可夫头**：`sample_from_anchor = True`；每请求查询块仅含 **`K = 3`** 个位置 `[anchor, mask_1, mask_2]`（使用 2 行 `position_specific` `mask_embedding`）；全部 3 个位置均参与预测，并在 `softmax_tanh_gating = 30.0` 软截断后的基底 Logits 上串行叠加 3 步门控循环马尔可夫偏置（偏置本身**不**做 soft-cap）。
- **PP2 (35,37) 分布**：
  - `PP0` 托管目标层 `[0, 35)`：需捕获 `aux` 层 `{2, 19}`（对应 `target_layer_ids` 的 `1, 18`），经 `IntermediateTensors` 传给 `PP1`。
  - `PP1` 托管目标层 `[35, 72)` + 全部 3 层 DSpark 草稿模型：接收 `PP0` 的 2 个 `aux` 张量，追加本地 `{37, 55, 72}`，并在 `PP1` 上完成草稿提议与拒绝采样。

---

## 1. 架构缺口总览（5 大模块）

| 编号 | 模块 | 当前 UKV 树现状 | 必改项 |
| :---: | :--- | :--- | :--- |
| **W1** | 配置与模型注册 | 无 `method="dspark"`，无 `get_mistral_large_4_dspark_config` | 移植 Mistral DSpark 配置解析、扩展 `SpeculativeConfig` 与模型注册表 |
| **W2** | 草稿模型与 `TritonMLA` 滑窗非因果算子 | 无 `dspark.py`；`triton_mla.py` 禁用 `sliding_window` 且不支持非因果多查询行展开；`triton_decode_attention.py` 无 `sliding_window` | 移植 `MistralLarge4DSparkForCausalLM` + `DSparkMarkovHead`；补齐 `MLAAttention` / `TritonMLA` / `triton_decode_attention` 的 `sliding_window` 与 `non_causal` 多行支持 |
| **W3** | 跨 `PP2` 辅助隐状态透传与 V1 `DSparkProposer` | `gpu_model_runner.py` 仅在 `is_last_rank` 开启 `use_aux_hidden_state_outputs`（导致 PP0 漏采）；无 `DSparkProposer`；PP1 缺 `embed_tokens` | 解耦全 PP rank `aux_hs` 采集与末级 `drafter`；实现 `MistralLarge4Model` 跨 PP 打包/解包；新增 `vllm/v1/spec_decode/dspark.py` 并在 `PP>1` 下于 PP1 独立加载 `tok_embeddings.weight` |
| **W4** | `UnifiedKV` + `NIXL` 滑窗交接与 `next_n=4` 全步图 | `nixl/base_scheduler.py` 漏判 `SlidingWindowMLASpec`；`ukv_detect_publish_map_p16_kernel` 与 `full_step_graph.py` 上限停在 `next_n <= 3` | `base_scheduler.py` 补 `SlidingWindowMLASpec` 走 `"window"` 交接（`~4 MB/req`）；重编 `unified_kv_peer_fetch.so` 实例化 `kNextN = 4` 并放开 `full_step_graph.py` / `sparse_mla_split.py` |
| **W5** | 编排脚本与门禁验证 | `run_4p4d_mistral4_dp4.py` 写死 `--no-mtp` / 桶尺寸 `1..40,48,64` | 透传 `--spec-method dspark --spec-k 3`、对齐 `4` 倍数 CG 桶与 `staging_max_decode_rows=128`、顺序过 Gate 0–3 |

---

## 2. 分阶段详细实施清单

### 阶段 M3-0：配置与注册层（W1）

1. **`vllm/transformers_utils/configs/mistral.py`**
   - 对照 `/dockerdata/vllm_qwen38_hisparse/vllm/transformers_utils/configs/mistral.py:446–545`：
     - 在 `adapt_config_dict()` 中保留 `if (mtp := config.pop("mtp", None)) is not None: config["mtp_config"] = mtp`。
     - 完整移植 `_parse_dspark_target_layers()`、`_parse_dspark_window()` 与 `get_mistral_large_4_dspark_config(text_config)`。
2. **`vllm/config/speculative.py`**
   - 扩展 `SpeculativeMethod` / `DSparkModelTypes` 加入 `"dspark"`，新增 `def use_dspark(self) -> bool: return self.method == "dspark"`。
   - 保持 `draft_sample_method` 默认值为 `"greedy"`（兼容 `--speculative-config '{"method":"dspark","num_speculative_tokens":3}'` 不显式传采样方式），并允许 `"probabilistic"`。
   - 在 `use_eagle()` 返回值中加入 `"dspark"`（与 `"dflash"` 对齐），确保 `is_parallel_drafting`（或 `use_dflash() or use_dspark()`）正确生效。
   - 在 draft config 解析分支中：当 `self.method == "dspark"` 且 `target_model_config.hf_text_config.model_type == "mistral_large_4"` 时，若未指定独立 `draft_model`，则令 `draft_model = target.model` 并调用 `get_mistral_large_4_dspark_config(target.hf_text_config)` 构造 `draft_model_config.hf_config`（同时清除草稿侧 `quantization_config = None`）。
   - **注意 `num_speculative_tokens` 校验**：若 `dspark_draft_input == "position_specific"`，校验 `num_speculative_tokens == dspark_block_size`（即 `3`）。
3. **`vllm/config/vllm.py`、`vllm/model_executor/models/config.py`、`vllm/v1/core/sched/scheduler.py`**
   - 将所有针对 `"dflash"` 的方法白名单判断同步扩展为 `("dflash", "dspark")`（例如 `vllm/config/vllm.py:532, 2180, 2190`、`vllm/v1/core/sched/scheduler.py:351`）。
4. **`vllm/model_executor/models/registry.py`**
   - 注册：
     ```python
     "MistralLarge4DSparkModel": (
         "vllm.models.mistral.mistral_large4",
         "MistralLarge4DSparkForCausalLM",
     ),
     ```
   - **提醒（沿用 M0 经验）**：同步后务必清理各节点 `~/.cache/vllm/modelinfos` 防止架构信息缓存陈旧。

---

### 阶段 M3-1：草稿模型本体与 `TritonMLA` 滑窗非因果算子（W2）

1. **新增 `vllm/models/mistral/mistral_large4/nvidia/dspark.py` 并导出**
   - 从 `/dockerdata/vllm_qwen38_hisparse/vllm/models/mistral/mistral_large4/nvidia/dspark.py` 移植 `MistralLarge4DSparkModel`、`MistralLarge4DSparkForCausalLM`、`draft_attention_windows()` 与 `_DSPARK_NAME_MAP`。
   - 从 `/dockerdata/vllm_qwen38_hisparse/vllm/model_executor/models/qwen3_dspark.py:49–95` 移植 `DSparkMarkovHead`（仅需 `markov_w1 = nn.Embedding(vocab_size, markov_rank)`、`markov_w2 = ParallelLMHead(..., disable_tp=True)`、`embed()` 与 `bias()`；移除 V2 专属的 `nvfp4_gathered_bias` 导入）。
   - 适配 UKV V1 树签名差异：
     - `MistralLarge4DecoderLayer` 构造去掉 V2 专属的 `index_group_builder=None`（若本树未接收该参）；
     - 保留 `has_own_embed_tokens = False`、`has_own_lm_head = False`、`has_recurrent_markov_head = True`；
     - **保留双 `LogitsProcessor` 契约**：`self.logits_processor` 带 `soft_cap=30.0`，`self.markov_logits_processor` **无** `soft_cap`（`soft_cap=None`）。
   - 在 `vllm/models/mistral/mistral_large4/__init__.py` 中导出 `MistralLarge4DSparkForCausalLM`。
2. **扩展 `MistralMLAAttention` / `MistralLarge4DecoderLayer`**
   - 修改 `vllm/models/mistral/nvidia/attention.py` 与 `vllm/models/mistral/mistral_large4/nvidia/model.py`：新增可选参数 `non_causal: bool = False`、`sliding_window: int | None = None`，直接透传给 `MLAAttention(...)`。
3. **打通 `MLAAttention` 的滑窗 KV 规格与后端路由**
   - 修改 `vllm/model_executor/layers/attention/mla_attention.py`：
     - `__init__` 新增 `non_causal_multi_token_decode: bool = False` 与 `sliding_window: int | None = None`，保存为实例属性并在选择后端时传 `has_sliding_window=(sliding_window is not None)`（与上游 `mla_attention.py:550–635` 对齐）。
     - `get_kv_cache_spec()`（约 L995–1018）：当 `self.sliding_window is not None` 时返回 `SlidingWindowMLASpec(block_size=block_size, num_kv_heads=1, head_size=self.head_size, dtype=kv_cache_dtype, sliding_window=self.sliding_window, cache_dtype_str=vllm_config.cache_config.cache_dtype, is_draft_layer=is_draft)`。
4. **移植 `TritonMLA` 与 `triton_decode_attention` 的滑窗 + 非因果多查询行支持**
   - `vllm/v1/attention/backends/mla/triton_mla.py`（对照上游 `triton_mla.py`）：
     - 新增 `TritonMLABackend.supports_sliding_window() -> True`、`supports_non_causal() -> True`；`TritonMLAMetadataBuilder.supports_non_causal_multi_token_decode = True`；
     - `TritonMLAImpl.__init__` 接受并保存 `self.decode_sliding_window = sliding_window`（从 `unsupported_features` 中移除 `sliding_window`）；
     - `TritonMLAImpl.forward_mqa`：当 `max_kv_len` 计算 `num_kv_splits` 时用 `min(max_kv_len, self.decode_sliding_window)` 钳位；当 `query_len = B // num_decodes > 1` 时对 `block_table` 做 `repeat_interleave(query_len, dim=0)`，非因果（`not attn_metadata.causal`）时对 `seq_lens` 做 `repeat_interleave(query_len)`（因果分支做偏移递减），并将 `sliding_window=self.decode_sliding_window` 传入 `decode_attention_fwd(...)`。
   - `vllm/v1/attention/ops/triton_decode_attention.py`（对照上游同文件）：
     - 为 `_decode_grouped_att_m_fwd`、`_decode_softmax_reducev_fwd`、`decode_attention_fwd` 移植 `sliding_window: int | None = None` 参数与窗口起点裁剪（`kv_start = tl.maximum(0, cur_batch_seq_len - SLIDING_WINDOW)`）。

---

### 阶段 M3-2：跨 `PP2` 辅助隐状态透传与 V1 `DSparkProposer`（W3）

1. **修复 V1 `gpu_model_runner.py` 跨 `PP > 1` 辅助隐状态生命周期**
   - 文件：`vllm/v1/worker/gpu_model_runner.py`
   - **关键缺陷修复 1（PP0 漏采）**：
     - 在 L635 附近将 `self.use_aux_hidden_state_outputs` 的判定拆离 `self.has_drafter`：当 `self.speculative_config` 启用 `"dspark"` / `"dflash"`（或配置含 `target_layer_ids` / `eagle_aux_hidden_state_layer_ids`）时，**所有 PP rank** 均设 `self.use_aux_hidden_state_outputs = True`，确保 PP0 同样执行 `_setup_eagle3_aux_hidden_state_outputs()` → `self.model.set_aux_hidden_state_layers((2, 19, 37, 55, 72))`。
   - **关键缺陷修复 2（PP0 误解包）**：
     - 修改 L6362：`if self.use_aux_hidden_state_outputs and get_pp_group().is_last_rank:` 才将 `model_output` 解包为 `(hidden_states, aux_hidden_states)`；PP0 保持 `hidden_states = model_output`（`IntermediateTensors`）与 `aux_hidden_states = None`。
   - **注册 `DSparkProposer`**：
     - 在 `if self.has_drafter:`（L690 附近）增加 `elif self.speculative_config.use_dspark(): self.drafter = DSparkProposer(self.vllm_config, self.device, self)`；
     - 在 L3415、L3927、L6451、L6568、L6627、L7306、L7311、L8293、L9344、L9402 等所有列举 `DFlashProposer` / `use_dflash()` 的检查点同步纳入 `DSparkProposer` / `use_dspark()`。
     - **特别核查 L6451**：`1 if self.speculative_config.use_dflash() else 0`（确认 `DSpark` 因 `sample_from_anchor=True` 不需要额外的 bonus query slot，按实际语义区分 `use_dflash()` 与 `use_dspark()`！）。
2. **`MistralLarge4Model` 跨 PP 打包/解包 `aux_hidden_states`**
   - 文件：`vllm/models/mistral/mistral_large4/nvidia/model.py`
   - 对照上游 `vllm/models/mistral/mistral_large4/nvidia/model.py:210–272` 与 `vllm/model_executor/models/interfaces.py`：
     - `MistralLarge4Model` 根据 `self.aux_hidden_state_layers` 与 `[self.start_layer, self.end_layer)` 计算：
       - 本阶段之前（`< start_layer`）需从 `intermediate_tensors` 解包的远程 `aux` 数量（`PP1` 上为 2：`aux_hidden_states_0`, `aux_hidden_states_1`）；
       - 本阶段需要向后打包的本地 `aux`（`PP0` 上捕获层 `2` 与 `19`，放入 `IntermediateTensors`）；
       - 动态更新 `self.make_empty_intermediate_tensors`（当 `set_aux_hidden_state_layers()` 被调用后，在 `PP1` 上为 `["hidden_states", "aux_hidden_states_0", "aux_hidden_states_1"]` 分配空张量，保证 `get_pp_group().recv_tensor_dict()` 键集合严格匹配）。
3. **新增 V1 `DSparkProposer`（`vllm/v1/spec_decode/dspark.py`）**
   - 继承 `DFlashProposer`（`vllm/v1/spec_decode/dflash.py`），覆写以下 4 个最小差异点：
     1. **查询块尺寸与输入核**：
        - `self.max_query_tokens = self.max_batch_size * self.num_speculative_tokens`（每请求 `3` 行而非 `1 + 3`）；
        - 在 `vllm/v1/spec_decode/utils.py` 中为 `copy_and_expand_dflash_inputs_kernel` 增加 `SAMPLE_FROM_ANCHOR: tl.constexpr = False`：当为 `True` 时，`num_query_per_req = num_speculative_tokens`（`3`），`is_sample = is_query`（全部 `0, 1, 2` 位置），`sample_out_idx = req_idx * num_speculative_tokens + query_off`。
        - 确认 `query_pos = last_pos + 1 + query_off`，`context_slot_mapping` 写已接受目标上下文位置，`query_slot_mapping` 写查询块位置。
     2. **`PP > 1` 下的 `embed_tokens` 处理（关键！）**：
        - 在 `load_model()` 中：
          - `lm_head` 始终与 PP1 上目标模型共享（`draft_model.lm_head = target_lm_head`）；
          - 若 `get_pp_group().is_first_rank`（即 `PP=1`），`draft_model.model.embed_tokens = target_inner.embed_tokens`；
          - **若 `not get_pp_group().is_first_rank`（即 `PP2` 的 PP1）**：目标模型 `embed_tokens` 为 `PPMissingLayer`，必须为草稿模型创建 `VocabParallelEmbedding(vocab_size, hidden_size)` 并从 checkpoint 加载 `tok_embeddings.weight`（约 `600 MiB/GPU` at `TP4`）。
     3. **`propose()` 中的 3 步 RNN 马尔可夫串行采样**：
        - 复用 `DFlashProposer` 的 `combine_hidden_states` → `set_inputs_first_pass` → `precompute_and_store_context_kv` → 并行 3 层 `self.model(**model_kwargs)` 前向；
        - 取出 `sample_hidden_states = last_hidden_states[token_indices_to_sample]`（`[B * 3, H]`）；
        - 计算基底 Logits：`base_logits = self.model.compute_logits(sample_hidden_states).view(B, 3, V)`（含 `soft_cap = 30.0`）；
        - 串行循环 `for i in range(3):`（初始 `prev = next_token_ids`, `state = None`）：
          - `markov_embed, state = self.model.markov_step(prev, hidden_by_step[:, i], state)`
          - `bias = self.model.markov_bias(markov_embed)`（无 `soft_cap`）
          - `logits_i = base_logits[:, i] + bias`
          - 按 `draft_sample_method` 执行 greedy `logits_i.argmax(dim=-1)`（默认）或概率采样并记录 `draft_probs[:, i]`；
          - `draft_token_ids[:, i] = draft_sampled_i`，`prev = draft_sampled_i`。
        - 返回 `[B, 3]` 的 `draft_token_ids`（以及在 `probabilistic` 模式下写入 `self._last_draft_probs`）。
     4. **`llm_base_proposer.py:555` 类型白名单**：
        - 将 `isinstance(model, (...))` 扩展纳入 `MistralLarge4DSparkForCausalLM`（或改为 `hasattr(model, "combine_hidden_states")`），避免断言失败。
        - 同步检查 `dummy_run()` 中的 `num_query_tokens = batch_size * self.num_speculative_tokens` 与 `self.model.precompute_and_store_context_kv(...)` 路径，确保内存剖析和 CUDA Graph 预捕获零报错。

---

### 阶段 M3-3：`UnifiedKV` + `NIXL` + `next_n=4` 单体全步 CUDA Graph（W4）

1. **`NIXL` 滑窗交接补全（避免每次交接搬 1 GB 草稿 KV）**
   - 文件：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py`
   - 在 L247 与 L816 将 `isinstance(spec, SlidingWindowSpec)` 扩展为 `isinstance(spec, (SlidingWindowSpec, SlidingWindowMLASpec))`（`SlidingWindowMLASpec` 需从 `vllm.v1.kv_cache_interface` 导入）。
   - 验证效果：P→D 交接时 3 个 DSpark 草稿层 `transfer_mode_by_layer[layer] == "window"`，仅拷贝末尾 `ceil(2051 / 64) + 1 = 34` 块（`~4 MB/req`），且 `policy.py:61` 通过 `is_draft_layer=True` 保证其不进入 CSA 部分驻留与 `token_buffer`。
2. **`P` 端首轮交接的草稿上下文 KV 一致性**
   - 验证 Producer（P 端）在启用 `--speculative-config '{"method":"dspark","num_speculative_tokens":3}'` 且开启 `--enable-prefix-caching` 时：
     - 必设 `VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1` 与 `VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048`；
     - 确认 P 端在每个请求最后一个 prefill chunk 结束时调用 `propose_draft_token_ids` → `precompute_and_store_context_kv`，把最后 `2,048` 个 token 的草稿上下文 KV 写入草稿层缓存后再触发 NIXL handoff。
   - 检查 `vllm/v1/unified_kv/c4a_permutation.py:108`：将 `"mtp"` 白名单扩展为 `("mtp", "dspark")`（实跑仍保持 `--c4a-permute 0` 与现网一致）。
3. **扩展 C++/CUDA `ukv_detect_publish_map_p16_kernel` 至 `next_n = 4` 并重编 `.so`**
   - **源码修改**（同时落在 `/dockerdata/wt-ukv-mistral4` 与隔离树 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k`）：
     - `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`：
       - `ukv_dpm_kernel_symbol`（~L12685）：新增 `if (next_n == 4)` 分支返回 `ukv_detect_publish_map_p16_kernel<..., 1024, 4>`；
       - `ukv_can_detect_publish_map`（~L12803）与 `ukv_detect_publish_map`（~L12870 & L13050）：将 `next_n > 3` 改为 `next_n > 4`，并在发射分发处新增 `else if (next_n == 4)` 分支；
       - 保留已验证的 `49,152` 页上限（`kDpmMaxSmemPages = 49152`、`kWordsPerThread` 连续位图字块扫描）。
     - **SMEM 物理容量校核**：`active_pages = 49,152` + `tokbuf = 1024` + `next_n = 4` → 动态 SMEM `192,512 B (188.0 KiB)` + 静态 `~6.5 KiB` + `4 KiB` 余量 = `~198.5 KiB < 227 KiB`（Hopper SM90 上限），单 SM 驻留 `1` CTA，H20-3e 78 SM 最高支持 `bs = 78` 单体全步图。
   - **Python 侧放开 `next_n = 4`**：
     - `vllm/v1/unified_kv/full_step_graph.py:521`：`if rows_per_req not in (1, 2, 3, 4):`
     - `vllm/v1/unified_kv/sparse_mla_split.py:1545`：`and dpm_rows_per_req in (1, 2, 3, 4)`
     - 核查 `full_step_graph.py:828` 的 `weak_ref_tensors(output)` 对 `IntermediateTensors`（3 键）与 `(Tensor, list[Tensor])` 元组的兼容性，确保全步图捕获与回放零悬空引用。
   - **编译与单测命令**（在隔离树 `kc1_mistral4_p16_dp4_786k` 执行）：
     ```bash
     PY=/dockerdata/ukv3m/venv_hk0118/bin/python
     TREE=/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k
     EXT=/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_ext
     export TORCH_CUDA_ARCH_LIST="9.0" MAX_JOBS=32
     (cd "$TREE/csrc/unified_kv_peer_fetch" && rm -rf build *.so && "$PY" setup.py build_ext --inplace)
     cp -v "$TREE/csrc/unified_kv_peer_fetch"/*.so "$EXT/"
     # GPU 单元测试：验证 can_detect_publish_map(bs, 49152, True, 1024, 4) == True 且页号 [0..49151] 逐比特精确
     ```

---

### 阶段 M3-4：编排脚本更新与五级门禁执行（W5，全程限定在集群 1 执行）

1. **隔离端口分配（避免在开发机侧与集群 2/3 冲突）**
   - 集群 1 `UKV-V1 Base DP8 + DSpark k=3` 对照验证：`--proxy-port 8197`、`--store-master-port 50057`（P: `28.12.24.7, 28.12.27.109`，D: `28.12.131.138, 28.12.129.234`）；
   - 集群 1 `UKV TP4 + DSpark k=3` 正式压测：`--front-port 8377`、`SHARED_MASTER_PORT=50063`（pairs: `t1:28.12.24.7:28.12.27.109`、`t2:28.12.131.138:28.12.129.234`）。
2. **新增 UKV 分支（V1 Runner）`Base DP8 + DSpark k=3` 启动支持（用于 Gate 2 跨树 V1 vs V2 性能对齐验证）**
   - 动机：集群 3 正在运行的上游 `Base DP8 + DSpark k=3` 基于 **vLLM V2 Runner（`/dockerdata/vllm_qwen38_hisparse`）**；在 UKV 分支（**V1 Runner + `UNIFIED_KV=0`**）上以完全同构的 `2P2D`（`PP1×DP8+EP8` + `MooncakeConnector` RDMA + `MooncakeStore` L3 + `dspark k=3`）跑一次 `Base DP8`，若其 `accept_len`、单步 `ITL`、`TTFT` 与有效吞吐和集群 3 上游 V2 Runner 在 `±3%`（或可归因的固定 V1/V2 常数差）内对齐，即可铁证本分支的 `DSpark` 移植没有引入隐藏性能回退或接受率损失。
   - **UKV V1 分支跑 `Base DP8 + DSpark k=3` 的参数差异注意项**（可在 `run_2p2d_mistral4_dp8_agentx.py` 增加 `--runner-branch ukv_v1` 分支实现）：
     - Python 与代码树切换为 `/dockerdata/ukv3m/venv_hk0118/bin/python` 与 `PYTHONPATH=/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k:/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_ext`；
     - 环境变量设 `UNIFIED_KV=0`、`unset VLLM_USE_V2_MODEL_RUNNER VLLM_KV_CACHE_LAYOUT VLLM_HUMMING_INPUT_QUANT_CONFIG`、`VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2`、`VLLM_HUMMING_MOE_GEMM_TYPE=indexed`、`VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1`、`VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048`；
     - V1 CLI 去掉上游 V2 专属标志 `--no-enable-extensible-kv-cache` 与 `--attention-config '{"sparse_mla_prefill_workspace_factor":2}'`；
     - D 端 `--compilation-config` 使用 V1 语法：`{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,12,16,20,24,28,32,40,48,64,80,96,128],"max_cudagraph_capture_size":128}`（等价于 V2 `decode_cudagraph_capture_request_sizes=[1..32]` × `4` tokens/req）；
     - 其余拓扑、数据集、`max_model_len=786432`、`max_context_length=750000`、`p_chunk=2048`、`d_chunk=2048`、`p_util=0.97`、`d_util=0.97`、`d_watermark=0.05`、`parallel=32`、`duration=1800`、`grace=600`、`--speculative-config '{"method":"dspark","num_speculative_tokens":3}'` 与集群 3 **100% 一致**。
3. **更新 `/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_4p4d_mistral4_dp4.py`（用于 Gate 3 & Gate 4）**
   - 新增 `--spec-method`（`none | dspark`）透传至 P 与 D：
     - `--speculative-config '{"method":"dspark","num_speculative_tokens":3}'`；
     - P 端加 `VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048`；
     - D 端在 `spec_method == "dspark"` 时设置：
       - `d_comp_sizes = [4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 80, 96, 128]`（覆盖 `bs = 1..32` 的 `4×` 验证步，且兼容 `bs` 为非 4 倍数时的低开销 padding）；
       - `staging_max_decode_rows = 128`（确保 `bs=32 × 4 = 128` 行不触发 `staging_units > 1` 退化）；
       - 保留安全多播 `--nvls`（`UNIFIED_KV_NVLS_MULTICAST=1, UNIFIED_KV_NVLS_LEADER_ONLY=0`），避免长尾单页微偏死锁。
4. **五级 Fail-Closed 门禁顺序执行（全部在集群 1 执行，不可跳步）**

| 门禁 | 集群 1 节点分配 | 启动配置 | 验收标准（全部通过才进下一门禁） |
| :--- | :--- | :--- | :--- |
| **Gate 0：单机 `PP1×TP8` 精度与接受率对齐** | `28.12.24.7`（单机 8 卡） | `UNIFIED_KV=0`, `TP8`, `--enforce-eager`, `dspark k=3` | ① 38 个 `mtp_dspark.*` 权重 100% 加载无缺失/冗余报错；② `scripts3m_mistral4/compare_servers.py` 对照上游 `vllm_qwen38_hisparse` 贪婪输出逐 token 对齐；③ 同一 20 条推理/代码 prompt 下 `accept_len` 与上游偏差 `< 3%` |
| **Gate 1：双机 `PP2×TP4 (35,37)` 跨阶段 `aux_hs` 门禁** | `28.12.24.7` + `28.12.27.109`（16 卡） | `UNIFIED_KV=0`, `PP2×TP4 (35,37)`, `dspark k=3` | ① PP0→PP1 `aux_hidden_states_0/1` 正常传输无 OOM/shape 错；② PP1 独立 `embed_tokens` 加载正常；③ `accept_len` 与 Gate 0（`PP1`）偏差 `< 1%`（**严防 5 层 `aux_hs` 拼接错序**） |
| **Gate 2：UKV 分支 `Base DP8 + DSpark k=3` 跨树性能对齐门禁（V1 vs 集群 3 上游 V2）** | 集群 1 全部 4 机（`P: 24.7, 27.109` · `D: 131.138, 129.234`，端口 `8197`/`50057`） | UKV 树 + `UNIFIED_KV=0`, `Base DP8 (PP1×DP8+EP8)`, `max_len=786432`, `P=32`, `1800s + 600s`, `dspark k=3` | ① 全程 `0` 错误，4/4 `P→D` QA PASS；② 直接对标集群 3 上游 V2 Runner 的 `base_dp8_dspark3_p32` 产物：`accept_len` 偏差 `≤ ±3%`，稳态 `[900, 1800)s` `ITL P50/P90`、`TTFT` 与原始/各档 SLA 有效吞吐与上游 V2 Runner 基本一致（若 `ITL` 或 `accept_len` 劣于 V2 超过 `5%`，**必须停下抓 Trace 排查草稿图捕获或内核瓶颈，不得跳过直接跑 UKV**） |
| **Gate 3：`1P1D` UKV 交接 + `786K` + `next_n=4` 全步图门禁** | `28.12.24.7` + `28.12.27.109`（16 卡） | `UNIFIED_KV=1`, `CSA=16`, `max_len=786432`, `dspark k=3`, `--nvls` (`leader_only=0`) | ① 4/4 `P→D` 路由 QA PASS (`19*27=513`)；② `512K` 深度 0.1/0.5/0.9 大海捞针 3/3 PASS；③ NIXL 确认 3 个草稿层走 `"window"` 模式（单次交接 `~4 MB`）；④ `decode_pp0/pp1.log` 中 `ukv-fsg-stats` 命中率 `> 95%`（`next_n=4` 生效）；⑤ 跑 300s `P16` 短压测确认 `0` 错误、`accept_len` 与 Gate 2 一致且抓取一次 `torch.profiler` 核查 PP1 气泡 |
| **Gate 4：32 卡 `2P2D` UKV TP4 + `DSpark k=3` AgentX `ISL~512K` 正式压测** | 集群 1 全部 4 机（`t1: 24.7+27.109`, `t2: 131.138+129.234`，端口 `8377`/`50063`） | `UNIFIED_KV=1`, `P=32`, `1800s + 600s`, `max_len=786432`, `max_ctx=750000`, `dspark k=3`, `--nvls` (`leader_only=0`) | ① 全程 `0` 错误、`0` 抢占；② `accept_len` 与 Gate 2（UKV-V1 Base DP8）及集群 2/3（V2 HiSparse/Base DP8）误差在 `±3%` 内；③ 跑 `/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/analyze_and_plot_mistral4_isl512k.py` 产出 **4 线（V2 Base DP8 / V1-UKV Base DP8 / V2 HiSparse DP8 / V1-UKV TP4）** 14 档 SLA 稳态/全窗口对比图与报告 |

---

## 3. 已知高风险点与应急退路

1. **草稿侧 CUDA Graph 捕获复杂度（优先隔离风险）**：
   - Gate 0 / Gate 1 先让 `DSparkProposer` 走 Eager 验证数值与 `accept_len`；在 Gate 2（UKV-V1 `Base DP8`）即通过与集群 3 上游 V2 Runner 的实测对比检验草稿步开销——若 Eager 草稿耗时导致 V1 `ITL` 显著劣于 V2（`> 5%`），必须在进入 Gate 3 前补齐草稿侧 CUDA Graph 捕获；随后在 Gate 3 开启目标侧单体 `FullStepUKVGraphManager`（`next_n=4`）。
2. **PP2 (35,37) 下 PP1 气泡放大**：
   - 因 `L35` 跨层 KV 共享锁死切分不能左移，PP1 需承担 `37` 主层 + `3` 草稿层 + RNN 采样 + 拒绝采样。在 Gate 3 务必通过 `torch.profiler` 量化 `ncclDevKernel_SendRecv` 占比，并确认 `VLLM_PP_EXTRA_INFLIGHT_BATCHES=1` 与 `VLLM_PP_TOKEN_RING_MODE=deferred` 保持开启以用双微批掩盖气泡。
3. **禁止破坏 202K 基线树**：
   - 所有验证与多机分发均基于隔离树 `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k{,_ext}`，同步至集群 1 4 台机器后务必核对 `unified_kv_peer_fetch*.so` 的 MD5 全集群一致并清空 `~/.cache/vllm/modelinfos`。
4. **32 卡产出归档路径（与集群 2/3 两路 V2 DP8 + DSpark k=3 对齐）**：
   - Gate 2 跨树 V1-vs-V2 对齐目录（UKV 分支 `UNIFIED_KV=0` Base DP8）：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/base_dp8_ukv_v1/p32/base_dp8_ukv_v1_dspark3_p32`
   - Gate 4 正式 UKV TP4 压测目录：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/ukv_tp4/p32_r12_popt_c2k_minl_csa16_safenvls_dspark3`
   - 对照目录（父 Session 在集群 2/3 运行的上游 V2 Runner 产物）：
     - 集群 2（`HiSparse DP8 + DSpark k=3`，V2 Runner）：`.../hisparse_dp8/p32/hisparse_dp8_dspark3_p32`
     - 集群 3（`Base DP8 + DSpark k=3`，V2 Runner）：`.../base_dp8/p32/base_dp8_dspark3_p32`
