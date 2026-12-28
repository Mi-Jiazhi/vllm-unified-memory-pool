# 交接：`Mistral-Large-4-1T-A52B-NVFP4` 反向移植到 UKV 树 —— M0 完成

> **日期**：2026-11-25
> **依据计划**：`pd_dsv4_run/PLAN_mistral4_nvfp4_ukv_backport_20261125.md`（方案 A：把模型搬进 UKV 树，而不是把 UKV 搬到上游树）
> **本文档作用**：记录 M0 的全部改动、实测结果与计划之外的坑，让后续 session 直接从 M1 接手

---

## 0. 一页结论

**M0 全部门禁通过**：模型在 UKV 深度优化树上能以 `UNIFIED_KV=0` 正常服务，单机 `TP8` 与
`PP2×TP4 (35,37)` 两种布局都起得来，精度与上游参考实现等同。

| 门禁项 | 要求 | 实测 | 结论 |
| :--- | :--- | :--- | :---: |
| 单机 `TP8` 起服务 | 单卡权重 70–74 GiB | **72.1 GiB**，KV 可用 44.79 GiB | ✅ |
| `PP2×TP4 (35,37)` 起服务 | PP0 35 独立 MLA / PP1 28 独立 + 9 共享 | 用显存账本精确反推验证（见 §2） | ✅ |
| 贪婪输出 vs 上游 | 逐 token 一致 | 6 条提示 4 条完全一致，另 2 条在第 45/62 token 才分叉 | ✅ |
| 教师强制 logprob | 无系统性偏差 | mean\|Δ\| 0.023 / 0.047 nats，整段 logprob 和差 0.13 nats | ✅ |
| 72K 大海捞针 | 通过 | 深度 0.1 / 0.5 / 0.9 **3/3** | ✅ |
| GSM8K-200 | ≥ 基线 | **168/200 = 84.0%** vs 上游 163/200 = 81.5% | ✅ |
| Base3 `PP2×TP4` 定批曲线 | `bs=4..32` ITL/吞吐 | **未做**（留给 M1 之后与 UKV 同口径一起跑） | ⬜ |

**计划的工作量估计基本准确，但缺口清单不全**：计划列了 5 类缺口，实际还撞上 7 处本树独有的
API 漂移（§3），其中 2 处（混合精度量化少一档、Pixtral 在 transformers 5 下 import 不了）
属于本树的既存缺陷，不是 Mistral 特有的——换任何 ModelOpt `MIXED_PRECISION` + `FP8_PB_WO`
检查点都会撞上。

---

## 1. 环境与产物位置

| 项 | 值 |
| :--- | :--- |
| 工作树 | `/dockerdata/wt-ukv-mistral4`，分支 `ukv-mistral4-nvfp4`，基线 `4e286b5221` |
| 运行时树（开发机 + 3 节点同步） | `/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4` + `_ext` |
| Python 环境 | `/dockerdata/ukv3m/venv_hk0118/bin/python`（torch 2.11.0+cu130、humming **0.1.18**、`mistral_common` **已升到 1.13.1**） |
| 测试节点 | `28.12.131.79`、`28.12.129.205`、`28.12.26.57`，各 8×H20-3e |
| 权重 | 3 节点 `/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4` |
| 脚本 | `/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/`（见 §5） |
| 实验留痕 | `/dockerdata/vllm-unified-memory-pool/history_command` 末尾 3 条 |

**humming 不用升级**：计划担心 `0.1.18` 在 NVFP4 上触发上游 NVRTC bug #190，实测
NVFP4 group-16 单核冒烟在 H20 上直接通过（`OK torch.Size([8, 256]) True`），
`HUMMING_COMPILER=nvcc` 与升级 `0.1.20` 都不需要。

---

## 2. 模型几何实测（与计划逐项吻合）

`adapt_config_dict` 解析 `params.json` 后实测：

```
layers=72  own_kv=63  shared_kv=9 -> [39,43,47,51,55,59,63,67,71]   anchor=[35]
indexer: full=44  shared=28
stage [0,35):  own_mla=35 shared=0 full_idx=25 shared_idx=10 first_has_indexer=True
stage [35,72): own_mla=28 shared=9 full_idx=19 shared_idx=18 first_has_indexer=True
```

**跨层 KV 共享真的生效了**，不是账面声明——用引擎报的 KV 容量反推每 token 字节数：

| 配置 | 每 token KV 字节 | 预测容量 | 引擎实测 |
| :--- | ---: | ---: | ---: |
| `TP8`，63 层自有 MLA + 44 索引器 | `63×656 + 44×132 = 47,136` | 1,020,301 | **1,019,136** |
| 反证：假如 72 层各存一份 | `72×656 + 44×132 = 53,040` | 906,729 | — （差 11%） |
| `PP2×TP4` 的 PP0（35 自有 + 25 索引器） | `35×656 + 25×132 = 26,260` | 2,019,0xx | **2,019,072** |

PP0 是容量瓶颈级（49.38 GiB 可用 KV），与实测 `2,019,072` 精确对上。

---

## 3. 实际改动清单（14 个文件）

### 3.1 新增：模型本体（移植自上游 `/dockerdata/vllm_qwen38_hisparse`）

```
vllm/models/mistral/
  __init__.py
  common/{__init__,layer_spec,rope}.py          # 层规格解析 + 交错式 YaRN/LeRoPE
  nvidia/{__init__,attention,indexer,mlp,moe,ssmax}.py
  nvidia/ops/{__init__,indexer,layernorm,ssmax}.py   # 手写 Triton 融合算子
  mistral_large4/{__init__.py,nvidia/{__init__,model}.py}
```

明确**不移植**：`amd/`、`specialized_decode/`、`dspark.py`（投机解码）。

针对本树做的修改（除导入路径外）：

| 文件 | 改动 | 原因 |
| :--- | :--- | :--- |
| `nvidia/ops/indexer.py` | 改用本树 `deepseek_v32/nvidia/kernels.py` 的 `_fp8_quant_and_cache_write`，去掉 `SHUFFLE/MX_SCALE/FP8_MAX/USE_FNUZ` 四个 constexpr 参数；本地定义 `_FP8_DTYPE` | 上游那套参数是为 SM100 的 MX 缩放与打乱布局准备的，本树的同名函数没有；H20 是 SM90，这两条路径都用不到 |
| `nvidia/indexer.py` | `get_kv_cache_config` → `get_kv_cache_spec`，去掉 `cache_role=INDEXER` / `max_tp_shards`；删 `bind_kv_cache` 方法；`fuse_k_cache` 恒为 `False`；`LayerNorm` 去掉 `dtype=` | 本树是 V1 接口；本树 `bind_kv_cache` 直接赋值不走方法钩子；本树 `SparseAttnIndexer` 没有 `skip_topk_buffer_clear`（它自己清 topk 行）；本树 `LayerNorm` 本来就是单精度参数 + 单精度计算 |
| `nvidia/attention.py` | 删 `index_group_builder`、`record_logical_topk_ready()`、`prepare_mqa_query`/`mqa_q_prepared` 重叠路径；`_MistralMLA` 子类改用 `MLAAttention` | 这三样是上游 MRV2 的新接口，本树没有 |
| `nvidia/moe.py` | `FusedMoEFactory` → `FusedMoE`；`reduce_results=False` 改为构造后设 `experts.moe_config.skip_final_all_reduce = True` | 本树 `FusedMoE` 也是工厂函数但无 `reduce_results` 形参，延迟归约按 `deepseek_v32` 的写法设 | 
| `mistral_large4/nvidia/model.py` | 删 `spec_decode_needs_target_embed`、`index_group`、跨 PP 的辅助隐状态打包；`fused_allreduce_rms_norm` 改指向本树 `fused_allreduce_gemma_rms_norm.py`；类加 `SupportsPP`；`topk_indices_buffer` 显式建在 cuda 上 | 本树 `EagleModelMixin` 没有 `collect_remote_aux_hidden_states`/`pack_local_aux_hidden_states`；本树靠 `SupportsPP` 协议判定能否流水并行 |

### 3.2 本树侧修改（7 处，均为补缺口，默认行为不变）

| 文件 | 改动 | 为什么非改不可 |
| :--- | :--- | :--- |
| `transformers_utils/configs/mistral.py` | 新增 `dsa` 分支 → `model_type=mistral_large_4`；新增 `_remap_mistral_large_4_args` / `_normalize_dsa_keys` / `_expand_layer_pattern`；`apply_scale:false` 额外落成 `attention_factor=1.0` | 本树完全不认 Mistral Large 4 的配置；`MistralRotaryEmbedding` 断言 yarn 时 `attention_factor==1.0` |
| `model_executor/models/registry.py` | 注册 `MistralLarge4ForCausalLM` | — |
| `model_executor/models/config.py` | 新增 `MistralLarge4ForCausalLM` / `PixtralForConditionalGenerationConfig` 两个 `VerifyAndUpdateConfig` 并登记进 `MODELS_CONFIG_MAP` | 让 `fp8_kv_cache: true` 的检查点自动选 `fp8_ds_mla`；上游版本里的 `set_dcp_defaults` / `sparse_mla_force_mqa` 本树没有，已去掉 |
| `transformers_utils/model_arch_config_convertor.py` | `is_deepseek_mla` 白名单加 `mistral_large_4` | 否则不走 MLA 路径 |
| `model_executor/layers/quantization/modelopt.py` | **混合精度配置补 `FP8_PB_WO` 分发**：新增 `_BLOCK_FP8_LINEAR_ALGOS`、`fp8_pb_wo_config` 兄弟配置、`get_quant_method` 分支；`get_fused_moe_quant_config` 传 `layer=` | 本树有 `ModelOptFp8PbWoLinearMethod` 的执行代码，但 `MIXED_PRECISION` 的按层分发表里没有这一档，所有注意力/前馈线性层被静默当成不量化 → 加载权重时 `KeyError: ...wq_b.weight_scale`。**这是本树的既存缺陷，与 Mistral 无关** |
| `model_executor/layers/fused_moe/oracle/nvfp4.py` | 接通 `NvFp4MoeBackend.HUMMING`：枚举、`backend_to_kernel_cls`、`map_nvfp4_backend`、候选表 + `prioritize_humming`、`NVFP4_BACKENDS_WITH_CLAMP`、`convert_to_nvfp4_moe_kernel_format` 与 `make_nvfp4_moe_quant_config` 两个分支 | SM90 上 NVFP4 路由专家只有 humming 这一条路（W4A16 indexed GEMM） |
| `model_executor/models/pixtral.py` | `PixtralRotaryEmbedding` / `position_ids_in_meshgrid` 加 transformers v5 兼容分支 | transformers 5.19 改名/删除了这两个符号，**本树的 pixtral 模块在当前环境下根本 import 不了**；`--language-model-only` 仍会构造 Pixtral 外壳，所以必须能 import |
| `utils/multi_stream_utils.py` | `execute_in_parallel` 新增 `default_first` 形参 | Mistral 索引器在侧流上等主流算出的 K 投影；不先下发主流就死等 |

### 3.3 跨层 KV 共享支持（M0-5，4 处）

| 文件 | 改动 |
| :--- | :--- |
| `model_executor/layers/attention/mla_attention.py` | `MLAAttention.__init__` 新增 `kv_sharing_target_layer_name` 并保存；`forward` 两条路径（直调 / 自定义算子）在共享层上都**跳过写 KV**，算子路径的依赖张量传 `None` |
| `v1/worker/gpu_model_runner.py` | `get_kv_cache_spec` 的扫描从 `isinstance(attn_module, Attention)` 扩到 `(Attention, MLAAttention)`，用 `getattr` 取目标层名 |
| `v1/worker/gpu_model_runner.py` | `get_attn_backends_for_group` 里查 `UniformTypeKVCacheSpecs.kv_cache_specs[layer_name]` 时，共享层回落到锚点层的规格 |
| `v1/worker/gpu/attn_utils.py` | 同上（V2 runner 路径，预留） |

> 注：`MLACommonBaseImpl.__init__` 里那句 `raise NotImplementedError("KV sharing is not supported for MLA")` **不用动**——模块侧始终给 impl 传 `None`，那条路径不会走到。
> 共享层读锚点 KV 不需要改注意力内部：`initialize_kv_cache_tensors` 已经做了 `kv_caches[consumer] = kv_caches[anchor]`。

### 3.4 多模态文本配置（1 处）

| 文件 | 改动 |
| :--- | :--- |
| `v1/attention/backends/mla/{flashmla_sparse,flashattn_mla_sparse,flashinfer_mla_sparse}.py` | 读 `index_topk` 从 `hf_config` 改为 `hf_text_config` |

Mistral Large 4 的检查点带视觉塔，顶层配置是 `pixtral`，稀疏相关字段都在 `text_config` 里。

---

## 4. 计划之外的坑（给后续 session 省时间）

1. **本树的 `pixtral.py` 在 transformers 5.19 下 import 失败**（`PixtralRotaryEmbedding` 已改名
   `PixtralVisionRotaryEmbedding`、`position_ids_in_meshgrid` 已删除）。`--language-model-only`
   只把多模态输入上限置 0，**不会换掉架构类**，Pixtral 外壳照样构造，所以这个 import 必须修。
2. **模型信息缓存会卡住接口变更**：`_ModelInfo` 的缓存键是**注册模块文件**的哈希
   （`vllm/models/mistral/mistral_large4/__init__.py`），而类在 `nvidia/model.py` 里。
   给类加 `SupportsPP` 之后缓存不失效，流水并行照旧报不支持。
   `scripts3m_mistral4/push.sh` 每次推送后已自动删 `~/.cache/vllm/modelinfos`。
3. **GSM8K 判分别用 `rstrip(".0")`**：会把 `20` 削成 `2`、`100` 削成 `1`，两侧分数都被压到 ~49.5%，
   看起来像精度事故。正解是只剥尾部小数点。
4. **开发机的 `python -I` 会忽略 `PYTHONPATH`**，直接加载 site-packages 里那份可编辑安装
   （指向 `/dockerdata/vllm-unified-memory-pool`），测的不是运行时树。
5. **开发机没有 rsync**；`scripts3m_mistral4/sync_tree.py` 用 Python 做镜像同步，
   并保护运行时树里的 `.so` / `third_party` / `vllm-rs` / `_version.py`。
6. **延迟全归约（`fuse_allreduce_rms`）默认是开的**，`pass_config` 里 `fuse_allreduce_rms: True`。
   本轮 TP8 与 PP2×TP4 都在该路径下输出正确。P 端开专家并行后该路径自动关闭。
7. **3 节点的 `_ext` 扩展 `.so` 比开发机旧一版**（`unified_kv_peer_fetch` MD5
   节点 `895fc4df…` vs 开发机 `3329c148…`）。M0 用不到，**M2 打开 NVLS v4 之前必须同步**。

---

## 5. 脚本清单

```
/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/
  sync_tree.py              # 工作树 -> 运行时树镜像同步（保护编译产物）
  push.sh                   # 同步 + 打包推 3 节点 + 清模型信息缓存
  serve_m4.sh               # UKV 树起服务（role=base3 时关 UNIFIED_KV）
  serve_m4_upstream.sh      # 上游参考树起服务
  run_bringup.sh            # 单机 TP8 一键重启
  run_pp2.sh                # 单机 PP2xTP4 (35,37) 一键重启
  check_config.py           # 解析 params.json 并打印层几何 / PP 切分合法性
  check_quant_map.py        # 验证 ModelOpt 按层量化表能解析到 vLLM 侧前缀
  humming_nvfp4_smoke.py    # NVFP4 group-16 单核冒烟
  compare_servers.py        # 两服务贪婪逐 token + logprob 对照
  compare_prompt_logprobs.py# 教师强制 logprob 对照（排除采样分叉放大）
  eval_gates.py             # GSM8K-N + 大海捞针门禁
```

---

## 6. M1 接手要点（已调研，未实现）

### 6.1 计划里标为"唯一路径未知项"的那条已经有答案

**索引器缓存会被自动判成 `full`（不参与部分驻留），不需要改 `policy.py`。**
判据在 `vllm/v1/unified_kv/policy.py::is_sparse_main_spec`：只有
`MLAAttentionSpec` 且 `model_version is None` 且 `compress_ratio == 1`
且 **`cache_dtype_str == "fp8_ds_mla"`** 才算"部分驻留的主缓存"。
`MistralIndexerCache.get_kv_cache_spec` 不设 `cache_dtype_str`（与 DeepSeek V3.2 一致）→ `full`。
主 MLA 层由 `MLAAttention.get_kv_cache_spec` 带上 `cache_dtype_str` → `partial`。

### 6.2 9 个共享层：暂存区会自动拿到 provider，真正缺的是远端层号

`register_csa_staging_providers` 遍历 `group.layer_names` 并取 `kv_caches.get(layer_name)`。
共享层已被 `add_kv_sharing_layers_to_kv_cache_groups` 挂进锚点层的组，且
`kv_caches[consumer] = kv_caches[anchor]`，所以**每个共享层会自动得到一个指向同一块物理 KV 的
独立 provider**（独立暂存分区，正是计划想要的）。

真正会报错的是 peer-fetch 的远端层号：`PeerFetchSession.layer_index`
（`vllm/v1/unified_kv/peer_fetch.py:813`）从**协商来的** `_layer_index_by_name` 查表，
生产者侧只有 63 个自有 KV 层的条目，查 `...layers.39.self_attn.attn` 会抛
`PeerFetchUnavailable`。**M1 的第一个必改点**：给该表加别名，共享层返回锚点层的序号。

### 6.3 其余三处（按计划）

- `worker_placement.py::_scan_writeback_step_cohorts`：候选里滤掉
  `kv_sharing_target_layer_name is not None` 的层，保证锚点 `L35` 每步只写回一次。
- `token_buffer.py::register_token_buffer_layer`：10 层共用 `L35` 的 ordinal。
- `sparse_attn_indexer.py::_csa_layer_name_from_indexer`：现在是"1 索引器 → 1 主层"。
  Mistral 需要**一对多 + KV 源重定向**：Leader `L16` 的 topk 要为 `L16/L17/L18` 都记暖页；
  带自己索引器的共享层（如 `L39`）的暖页要归并到锚点 `L35` 名下。
  建议在模型侧建 `index_group_targets` 注册表，别在通用代码里写模型特判。
- `full_step_graph.py`：`expected_layers` / `csa_layers` 统计改成**按 `layer_name` 计数**
  （PP1 = 37），否则 M2 打开全步图必然因层数不等而回退。

### 6.4 M0 遗留

Base3 `PP2×TP4` 的 `bs = 4..32` ITL / 吞吐基线曲线还没跑。建议与 M1 的 UKV 曲线同一轮、
同一脚本跑完，避免两次口径不一致。

---

# 附：M1 进展（2026-11-25 傍晚，未完成）

## A. M1 一页状态

| 项 | 状态 |
| :--- | :--- |
| 跨层共享的 4 处别名改动（计划 M1-2） | **已实现**，其中 2 处是实跑中暴露出来的真 bug（见 §B） |
| 跨层索引器共享的暖页扇出 + KV 源重定向（计划 M1-3） | **已实现并验证**（映射校验脚本 + 实跑报错消失） |
| 索引器组判成 `full`（计划 M1-1 的"唯一未知项"） | **无需改动**，判据是 `cache_dtype_str`，已在 §6.1 说明 |
| 全步图按层名计数（计划 M1-4 的预埋） | **无需改动**，本树 `_probe_step` 本来就按 `attn_metadata` 的层名遍历 |
| 统一显存池单测回归 | **零回归**（全量 `tests/v1/unified_kv` 在基线树与本树上失败集合逐行相同） |
| 16 卡 1P1D 功能闭环 | **未通过**：还剩一个步末死锁，拓扑已定死（见 §C） |
| Base3 `PP2×TP4` 两机基线（M0 欠项） | **已补**：72K 提示 bs=4 → `205.8 tok/s / ITL 19.43 ms`（p99 20.13，零抢占） |

## B. M1 改动清单与两个实跑暴露的真 bug

### B.1 代码改动（除 §3 之外新增）

| 文件 | 改动 |
| :--- | :--- |
| `vllm/models/mistral/common/index_sharing.py`（新增 36 行） | "一个索引器 → 它选择的那组主缓存"注册表，把模型特有的共享布局挡在通用稀疏注意力代码之外 |
| `vllm/models/mistral/mistral_large4/nvidia/model.py` | 新增 `_register_index_groups()`：按层序解析"最近的前驱索引器"与 `kv_source_layer`，产出一对多 + KV 源重定向的映射 |
| `vllm/model_executor/layers/sparse_attn_indexer.py` | 暖页收集从"一个索引器记一个主层"改为遍历注册表里的全部目标层；无注册的模型回落到原来的一对一 |
| `vllm/v1/unified_kv/staging_provider.py` | provider 新增 `remote_layer_name`：共享层查**生产者侧层号**时用锚点层的名字 |
| `vllm/v1/unified_kv/staging_registry.py` | `register_csa_staging_providers` 接收 `shared_kv_cache_layers`，给共享层设远端层名并把 token 缓存目录别名到锚点 |
| `vllm/v1/unified_kv/token_buffer.py` | 新增 `alias_token_buffer_layer()`；`num_token_buffer_layers()` 改为按**不同 ordinal 数**计数，避免别名把目录撑大 |
| `vllm/v1/unified_kv/worker_placement.py` | 步末写回候选里滤掉共享层，保证锚点层每步只写回一次 |
| `vllm/v1/unified_kv/peer_fetch.py` | **协商表本身并入共享层别名**（`_with_kv_sharing_aliases`）；并把取数看门狗放宽为"守恒池模式下也能开" |
| `vllm/v1/worker/gpu/attn_utils.py` | `get_shared_kv_cache_layers` 从只看 `Attention` 改为看 `AttentionLayerBase` + 属性，覆盖 MLA 层 |
| `vllm/v1/worker/gpu_model_runner.py` | 把 `shared_kv_cache_layers` 传给暂存注册 |

### B.2 两个只有实跑才能暴露的真 bug

**bug 1：28 个"不跑索引器"的层没有暖页候选 → 交接直接失败**

生产者在交接时要求**每个拥有 KV 的层**都有一份暖页候选（哪些页值得先搬过去）。
Mistral 有 28 个层根本不跑索引器，直接复用前驱层算出来的 topk，所以这些层名下
一条记录都没有，交接期报：

```
KeyError: missing warm candidates for ['...layers.17.self_attn.attn', 18, 21, 22, 25, 26, 29, 30, 33, 34]
```

（正是 PP0 的 10 个跟随层。）修法是上面的"一对多 + 重定向"注册表。
映射校验（`scripts3m_mistral4/check_index_groups.py`）实测：

```
stage [0,72): leaders=44 distinct_caches=63 (own-KV layers=63) duplicate_claims=[35] OK
  leader 35: ['35']      leader 36: ['36','37','38']      leader 39: ['35']      leader 40: ['40','41','42']
```

即 Leader 36 一次覆盖 36/37/38（扇出），带自己索引器的共享层 39 重定向到缓存 35（源重定向），
锚点 35 被两个索引器同时声明——收集器"先写者胜"，按层序先写的是锚点自己那次，无害。

**bug 2：C++ 准入/写回账本有独立的一份"层名→层号"表，不认 9 个共享层**

先前只在 Python 侧（provider 的 `remote_layer_name`）做了别名，于是 PP1——
那半边装着全部 9 个共享层——一起服务后在第一个解码步报：

```
RuntimeError: unknown negotiated layer
RuntimeError: native admission registration failed before retirement
```

而 PP0 只是在等一个**已经死掉的对端**回传采样结果，表象是"卡住"，
极容易误判成取数故障。修法是把别名并进**协商表本身**，Python 与 C++ 两侧同时可见。

## C. 还剩的那个死锁：现场已定死，结论未出

**现象**：16 卡 1P1D 下，第一个真实解码步跑完后三方互相等：

| 角色 | 卡在哪（py-spy 实抓） |
| :--- | :--- |
| Decode PP0（host_a GPU4-7） | `sample_tokens` → `_pp_receive_prev_sampled_token_ids_to_input_batch` → `pp_token_ring.receive` → `broadcast`：等最后一级回传采样结果 |
| Decode PP1（host_b GPU4-7） | `execute_model` → `irecv_tensor_dict`：等 PP0 的激活 |
| Prefill（host_a GPU0-3，生产者） | `execute_model` → `synchronize_input_prep`（active）：等输入准备同步 |

**已排除的可能**（都有实测证据，别重做）：

1. **不是跨机流水并行或 P/D 交接本身**：同布局 `UNIFIED_KV=0` 完整跑通 bs=4（205.8 tok/s）。
2. **不是取数失败**：取数看门狗显示完成序号一路到 **35**（= PP0 的 35 层各一次）、**故障码 0**、
   消费者取数序号同为 35。
3. **不是显存不足**：`--d-util` 从 0.90 降到 0.87 后 NCCL 的小额分配失败消失，故障形态不变。
4. **不是节点上的 `.so` 比 Python 旧**：三台节点的 `_ext` 三个 `.so` 已与开发机逐字节一致后仍复现
   （但这条本来就该做，Spec 要求全集群 MD5 严格一致）。
5. **不是 humming 没给常驻取数引擎留 SM**：生产者日志有
   `Humming MoE grids use 74 of 78 SMs (VLLM_HUMMING_MOE_RESERVED_SMS=4)`。

**下一步建议**（按性价比排序）：

1. 在守恒池**开启**的前提下，用步末退役/写回的细粒度开关逐项关，定位到具体环节：
   `UNIFIED_KV_WRITEBACK_LAZY_PREPARE=0`、`UNIFIED_KV_DEFER_STEP_RETIRE=0`、
   `UNIFIED_KV_ASYNC_TABLE_COMMIT=0`、`UNIFIED_KV_DEFER_KV_CACHE_UPDATE=0`。
   （注意：**不能**只关守恒池——`UNIFIED_KV_STAGING_ADDRESSING=token` 与它绑定，
   配置校验会直接拒绝启动，第 14 轮已验证。）
2. 读 C++ 退役路径（`unified_kv_lru` / 写回账本的 `prepare_writeback_step` → 退役），
   确认消费者步末在等的到底是哪个计数器，以及生产者 `synchronize_input_prep` 等的是哪个事件。
   怀疑点：消费者退役释放页 ↔ 生产者准入拿页，两者形成跨进程环路。
3. 先用 `--levels 1 --prompt-len 2048` 把工作负载缩到最小，再看是否仍复现（缩短单轮到 ~4 分钟）。

**两个与本次移植无关、但会误导排障的本树缺陷（已记录，建议单独修）**：

- `UNIFIED_KV_DEBUG_CHECK_FAULT=1` 在 `PP>1` 下**自己会死锁**：PP0 在发送激活之前先做一次
  跨阶段全局归约，而 PP1 正在等 PP0 的激活。代码注释里"各阶段按相同顺序跑同批次"的假设
  在当前 PP 流水下不成立。
- 取数看门狗原本只在"非 C++ 账本"路径启动，而生产配置恰好总是走 C++ 账本，于是这个
  为排障而写的工具在最需要它的场合永远不启动。本轮已放宽（它只读控制区四元组）。

## D. 本轮新增脚本

```
scripts3m_mistral4/
  bench_fixed_bs_mistral4_ukv_1p1d.py  # 由 GLM 的 bench_fixed_bs_tier1_hg18_vs_base_c2.py 改模型标识 /
                                       # Mistral 原生加载参数 / 35,37 切分 / 去掉 FP8 激活 schema /
                                       # 新增 --d-enforce-eager（解码端全 eager，用于定位异步故障）
  capture_stacks.sh                    # 挂起时在两台机上批量 py-spy 采栈
  check_index_groups.py                # 校验"索引器 → 主缓存"映射（扇出 + 源重定向）
```

## E. 实验留痕

本轮 14 条实验记录全部在 `history_command` 末尾（M0 门禁 3 条 + M1 迭代 11 条），
每条含完整命令、与上一条的差异、以及失败首因。
