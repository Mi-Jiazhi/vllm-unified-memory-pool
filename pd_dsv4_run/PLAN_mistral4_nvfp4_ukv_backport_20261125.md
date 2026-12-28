# 执行计划：把 `Mistral-Large-4-1T-A52B-NVFP4` 反向移植到 UKV 深度优化树（方案 A）

> **文档日期**：2026-11-25
> **面向对象**：接手执行的新 session（无需任何前置对话上下文，本文档自带全部事实）
> **决策依据**：`pd_dsv4_run/PLAN_mistral4_nvfp4_ukv_perf.md`（可行性分析）与本轮双向迁移成本评估
> **结论**：**反向移植模型（2,160 行叶节点 + ~400 行胶水）** ≪ **正向移植 UKV（93,167 行 + 7,724 commit 的 MRV2 换代重写）**。本计划只做前者。

---

## 0. 一页速览（执行者必读）

| 项 | 值 |
| :--- | :--- |
| **UKV 底座树（只读参考，勿改）** | `/dockerdata/wt-ukv-glm51-dp4`，分支 `ukv-glm51-dp4ep4`，HEAD `4e286b5221`，基线 commit `cc1d020d01`（2026-07-05，**V1 Runner**） |
| **Mistral 参考树（只读参考，勿改）** | `/dockerdata/vllm_qwen38_hisparse`，HEAD `8a148f1cb8`（2026-11-24，**MRV2**，含 PR `#64534`/`#68103`/`#68586`） |
| **新建工作树** | `/dockerdata/wt-ukv-mistral4`（分支 `ukv-mistral4-nvfp4`，从 `4e286b5221` 检出） |
| **Python 环境** | `/dockerdata/ukv3m/venv_hk0118/bin/python`（torch `2.11.0+cu130`、humming `0.1.18`、`mistral_common == 1.12.0` ← **需升级**） |
| **运行时树分发方式** | Python 侧改 `trees/kc1_glm_p16_dp4`，编译产物在 `trees/kc1_glm_p16_dp4_ext`（**本次不新增/不修改任何 C++/CUDA，`.so` 直接复用**） |
| **测试集群** | 太极实例 `8b1d89fea1f34a5d01a20a5732d12947`：`28.12.131.79`、`28.12.129.205`、`28.12.26.57`，各 8×H20-3e（141 GiB），SSH `-p 36022`，root 免密 |
| **权重（已就位）** | 3 台节点均已有 `/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4`（`568.21 GiB`，32 shard + `params.json`/`tekken.json`/`consolidated.safetensors.index.json`） |
| **模型加载参数（必须）** | `--tokenizer-mode mistral --config-format mistral --load-format mistral --language-model-only` |
| **目标拓扑** | 16 卡（2 机）`1P1D`：`P = PP2×(DP4+EP4)` → `D = PP2×TP4`，`VLLM_PP_LAYER_PARTITION=35,37`；64 卡 `4P4D` 由 4 组该单元组成 |
| **总工作量** | **4–7 人日**（M0 两天、M1 两天、M2 两天、M3/M4 各一天，可并行则更短） |
| **强制门禁** | 每个 Milestone 必须过 **logprob 严格对齐 + 72K NIAH + GSM8K**，且 `UNIFIED_KV_DEBUG_CHECK_FAULT=0`、`UNIFIED_KV_DEBUG_VERIFY_PAGES=0`（生产配置） |

---

## 1. 目标与非目标

### 1.1 目标
1. `Mistral-Large-4-1T-A52B-NVFP4` 能在 `/dockerdata/wt-ukv-mistral4` 上以 **`UNIFIED_KV=0`（Base3）** 正常服务（单机 `TP8`、双机 `PP2×TP4 (35,37)`）。
2. 开启 **`UNIFIED_KV=1` 全部 GLM-5.1 终版加速**（守恒池 + `copy_mode 9` + Token Buffer + Route A 单核 DPM + Route C 单遍 FlashMLA + **Route 2 NVLS v3/v4 `CTA=4`** + `nvls_p2p_bcast` + Monolithic 全步静态图 + `post_moe` tokbuf + `SMCUT=4`）后，精度与 Base3 严格一致。
3. 产出与 `pd_dsv4_run/REPORT_mistral4_nvfp4_72k_base3_vs_hisparse_20261125.md` 可直接对比的 `bs = 4..64` Fixed-BS 曲线，以及与 GLM-5.1 / DeepSeek-V3.2 同口径的 64 卡 `4P4D` AgentX 报告。

### 1.2 非目标（本计划明确不做）
- **不移植 MTP / DSpark 投机解码**（锁定 `decode_query_len == 1`，不处理 draft 层分组、多行去重、`accepts_quantized_input`/`x_scale` 路径）。
- **不修改任何 `csrc/unified_kv_*` C++/CUDA 代码**（本次零编译改动，是方案 A 的核心红利）。
- **不把 UKV 迁移到 MRV2**（那是 3–6 周的独立项目）。
- **不移植 AMD / ROCm / XPU 分支**（`vllm/models/mistral/amd/`、`mistral_large4/amd/`、`specialized_decode/` 全部跳过）。
- **不移植视觉塔相关新代码**（`--language-model-only` 下只需 `PixtralForConditionalGeneration` 外壳能构造文本模型；视觉权重映射 regex 可一并带入但不必验证）。

---

## 2. 已确认的关键事实（免去执行者重复调研）

### 2.1 为什么这次几乎零架构风险：AST 依赖审计结果

对 `/dockerdata/vllm_qwen38_hisparse/vllm/models/mistral/**`（15 个文件、`2,160` 行）的每一个 `from vllm.*` 导入做静态审计，结果：

| 状态 | 模块 |
| :--- | :--- |
| **✅ 直接可用（28 个模块）** | `vllm.config`、`vllm.forward_context`、`vllm.platforms`、`vllm.sequence`、`vllm.triton_utils`、`vllm.utils.{math_utils,multi_stream_utils,torch_utils}`、`vllm.compilation.breakable_cudagraph`、`vllm.model_executor.layers.{activation,attention,attention_layer_base,layernorm,linear,logits_processor,vocab_parallel_embedding}`、`vllm.model_executor.layers.quantization{,.utils.fp8_utils,.utils.quant_utils}`、`vllm.model_executor.layers.rotary_embedding.{common,deepseek_scaling_rope}`、`vllm.model_executor.layers.sparse_attn_indexer`、`vllm.model_executor.model_loader.weight_utils`、`vllm.model_executor.models.interfaces`、`vllm.v1.attention.backend`、`vllm.v1.attention.backends.mla.indexer`、`vllm.v1.core.single_type_kv_cache_manager` |
| **⚠️ 需改导入路径（2 处）** | ① `vllm.models.deepseek_v32.common.kernels` → **`vllm.models.deepseek_v32.nvidia.kernels`**（`_fp8_quant_and_cache_write` 等符号在 wt 树该文件中已存在，`kernels.py:60`）<br>② `vllm.models.common.ops.fused_allreduce_rms_norm` → wt 树无 `vllm/models/common/`，改指向 **`vllm/model_executor/layers/fused_allreduce_gemma_rms_norm.py`**（已存在，7,263 B），或直接把该 104 行文件拷到新路径 |
| **⚠️ 需补符号（1 处）** | `vllm.model_executor.models.utils.spec_decode_needs_target_embed`（仅 MTP 用）→ **直接删除该 import 与其使用分支**（No-MTP） |
| **❌ 缺失但可不移植（1 处）** | `vllm.v1.attention.backends.mla.index_group`（`SparseMLAIndexGroupBuilder` / `get_sparse_mla_index_group_max_rows`）→ **不移植**。wt 树的 `MLAAttention` 对 `SparseMLAAttentionImpl` 已强制 `num_mha_tokens = 0`（`mla_attention.py:723`：*"Sparse MLA impls only support forward_mqa"*），所有 token 都走 `forward_mqa`；且 UKV 侧 `SparseAttnIndexer` 使用模型级单一 `topk_indices_buffer`。因此 Mistral 的“14 个 index group”在顺序前向下可**降级为共享同一 topk buffer**：Leader 层（16/20/24/.../68）写，Follower 层不调用 indexer 直接读（详见 M1-4） |

### 2.2 wt 树与上游的 API 差异（必须适配的 6 处，其余一律不动）

| # | 上游（MRV2） | wt 树（V1） | 适配动作 |
| :--- | :--- | :--- | :--- |
| 1 | `AttentionLayerBase.get_kv_cache_config()` 返回 `KVCacheLayerConfig` | `AttentionLayerBase.get_kv_cache_spec()` 返回 `KVCacheSpec \| None`（`attention_layer_base.py:29`） | `MistralIndexerCache.get_kv_cache_config` → 改名 `get_kv_cache_spec`，**直接 return `spec`**（不要包 `FullAttentionManager.layer_config(...)`） |
| 2 | `MLAAttentionSpec(..., cache_role=SparseCacheRole.INDEXER)` | wt 的 `MLAAttentionSpec` **无 `cache_role`**，`kv_cache_interface.py` 无 `SparseCacheRole` | 去掉 `cache_role=` 参数。**M1 必须核验**：wt 的 UKV 如何识别 indexer cache 组——参考 `vllm/models/deepseek_v32/nvidia/attention.py` 里 indexer cache 的注册方式与 `vllm/v1/unified_kv/policy.py` 的 `transfer_mode_for_kv_cache_spec`，把 indexer 组标记为 `full`（不参与 partial 驻留），只需与 DeepSeek V3.2 保持同样写法 |
| 3 | `vllm.model_executor.layers.fused_moe.FusedMoEFactory` | wt 无 `FusedMoEFactory`，用 `FusedMoE`（`vllm/model_executor/layers/fused_moe/layer.py`） | `moe.py`：`FusedMoEFactory(...)` → `FusedMoE(...)`，参数名以 wt 签名逐一对齐（`num_experts/top_k/hidden_size/intermediate_size/renormalize/quant_config/prefix/scoring_func/routed_scaling_factor/enable_eplb/num_redundant_experts/reduce_results`） |
| 4 | `attention_config.sparse_mla_force_mqa` / `sparse_mla_prefill_workspace_factor` | wt 无这两个字段 | **均不需要**：① wt 的 sparse impl 已强制 MQA（见 2.1）；② prefill workspace 由环境变量 **`VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2`** 控制（GLM-5.1 启动脚本即如此），无需改 config |
| 5 | `verify_and_update_config` 里有 `set_dcp_defaults(comm_backend="a2a")`、`fp8_kv_cache` 自动选 `fp8_ds_mla` | wt 无 `set_dcp_defaults` | 只保留 **`cache_dtype` 自动设为 `fp8_ds_mla`** 的逻辑；删掉 DCP 分支（本计划固定 `DCP=1`/`PCP=1`） |
| 6 | `MLAAttention.__init__` 遇 `kv_sharing_target_layer_name` 直接 `raise NotImplementedError("KV sharing is not supported for MLA")`（上游旧版亦同） | wt 同样在 `mla_attention.py` 有该限制 | 见 **M0-5**：解除限制 + 补 3 处逻辑（跳过 KV 写、共享层读锚点 KV、`shared_kv_cache_layers` 扫描扩展到 `MLAAttention`） |

### 2.3 模型几何（写代码时的唯一事实来源）

`config.json` / `params.json` 实测（`--language-model-only`，No-MTP）：

```
hidden_size = 6144, num_hidden_layers = 72, vocab = 204800
head_dim=128, qk_nope_head_dim=64, qk_rope_head_dim=64, v_head_dim=128, kv_lora_rank=512
n_heads=64 (+ tp_sharded), ssmax_scaling=true, lerope=true, softmax_tanh_gating=30.0
dsa: topk=2048, n_heads=32, head_dim=128, rope_head_dim=64, sharing=<14 groups>
nope: "rope,rope,rope,nope"  → 每 4 层一个 NoPE 层
moe: 128 routed (top-4) + 1 shared, expert_hidden_dim=6144, first_k_dense_replace=1
kv_source_layers: L39/43/47/51/55/59/63/67/71 == 35   （9 个消费者层共享 L35）
indexer_types:    每 4 层一组 [full, shared, shared]
quantization_config: modelopt / MIXED_PRECISION / group_size=16
  路由专家  → NVFP4 (nested quant_algo per-layer)
  其余线性  → FP8_PB_WO
```

**PP 切分唯一合法值**：`VLLM_PP_LAYER_PARTITION=35,37`（`L35..L71` 因跨层 KV 共享不可再切；每个 stage 首层必须是 full indexer）。
由此得到（**M0 必须用日志核对**）：

| Stage | 层 | 独立 MLA KV | 共享 KV | full Indexer | shared Indexer |
| :--- | :--- | ---: | ---: | ---: | ---: |
| PP0 | `0..34` | 35 | 0 | 25 | 10 |
| PP1 | `35..71` | 28 | 9 | 19 | 18 |

---

## 3. Milestone 0：模型落地 + `UNIFIED_KV=0` Base3 跑通（约 2 人日）

### M0-0 建工作树与运行时树

```bash
# 1) 工作树
cd /dockerdata && git -C /dockerdata/wt-ukv-glm51-dp4 worktree add \
  /dockerdata/wt-ukv-mistral4 -b ukv-mistral4-nvfp4 4e286b5221

# 2) 运行时树（沿用 GLM-5.1 的 tree/_ext 双目录约定）
T=/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4
X=/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_ext
mkdir -p "$T" "$X"
cp -a /dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4/. "$T"/
cp -a /dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext/.so "$X"/
```

> 后续所有 Python 改动都改 `$T`（等价于 `wt-ukv-mistral4/vllm/`），并用 rsync 保持两者同步：
> `rsync -a --delete /dockerdata/wt-ukv-mistral4/vllm/ "$T"/`（**不要** rsync `_ext`，`.so` 不重建）

### M0-1 升级 `mistral_common`（3 台节点 + 开发机）

Mistral Large 4 需要 `mistral_common >= 1.13.0`；当前 `venv_hk0118` 是 `1.12.0`。

```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python
$PY -m pip install -U "mistral_common[image]>=1.13.0"
$PY -c 'import mistral_common, humming; print(mistral_common.__version__, humming.__version__)'
```

- 若 `humming 0.1.18` 在 NVFP4 JIT 上触发上游 NVRTC bug（`SharedStorage has no member reduce`，见 [vllm-project/humming#190](https://github.com/vllm-project/humming/issues/190)）：**先设 `HUMMING_COMPILER=nvcc`**；仍失败再升级到已在 H20-3e 实测通过的 `humming 0.1.20`（`/dockerdata/.vllm_qwen38_hs` 里即是该版本），升级后必须重新验证 `VLLM_HUMMING_MOE_RESERVED_SMS` 仍生效（见 M2-3）。
- 3 台节点做同样操作，并校验 `python -c "import mistral_common; print(mistral_common.__version__)"` ≥ `1.13.0`。

### M0-2 拷贝模型代码（15 个文件）并做 3 处导入修正

```bash
U=/dockerdata/vllm_qwen38_hisparse/vllm/models/mistral
W=/dockerdata/wt-ukv-mistral4/vllm/models
mkdir -p $W/mistral
cp -a $U/common  $W/mistral/common            # layer_spec.py / rope.py / __init__.py
cp -a $U/nvidia  $W/mistral/nvidia            # attention/indexer/mlp/moe/ssmax/ops/*
mkdir -p $W/mistral/mistral_large4/nvidia
cp -a $U/mistral_large4/__init__.py        $W/mistral/mistral_large4/
cp -a $U/mistral_large4/nvidia/model.py    $W/mistral/mistral_large4/nvidia/
cp -a $U/mistral_large4/nvidia/__init__.py $W/mistral/mistral_large4/nvidia/
# 明确不要：amd/、specialized_decode/、dspark.py
```

随后按 §2.2 逐条修正（**逐文件检查清单**）：

| 文件 | 动作 |
| :--- | :--- |
| `mistral/nvidia/ops/indexer.py` | `from vllm.models.deepseek_v32.common.kernels import (...)` → `from vllm.models.deepseek_v32.nvidia.kernels import (...)`（符号 `_FP8_DTYPE/_FP8_MAX/_USE_FNUZ/_fp8_quant_and_cache_write` 在 wt 的 `nvidia/kernels.py` 均存在） |
| `mistral/nvidia/indexer.py` | `MistralIndexerCache.get_kv_cache_config` → `get_kv_cache_spec`，删 `cache_role=SparseCacheRole.INDEXER`，`return FullAttentionManager.layer_config(spec)` → `return spec`；删 `KVCacheLayerConfig`/`SparseCacheRole` 导入 |
| `mistral/nvidia/moe.py` | `FusedMoEFactory` → `FusedMoE` |
| `mistral/mistral_large4/nvidia/model.py` | 删 `spec_decode_needs_target_embed` 与其 MTP 分支；`fused_allreduce_rms_norm` 改为 `from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import fused_allreduce_gemma_rms_norm`（若签名不匹配则改用 `torch` 等价实现，并在 M0 记录）；删 `SparseMLAIndexGroupBuilder`/`get_sparse_mla_index_group_max_rows` 与 `index_group_builder=` 传参（`MistralMLAAttention` 侧同删），`topk_indices_buffer` 仍全部层共享同一块 |
| `mistral/nvidia/attention.py` | 删 `index_group_builder` 形参与用途（`record_logical_topk_ready` 调用一并删） |

### M0-3 配置解析与注册

| 文件 | 动作 |
| :--- | :--- |
| `vllm/transformers_utils/configs/mistral.py` | 参照上游 diff 增加：`dsa` 检测 → `model_type="mistral_large_4"`、`architectures=["MistralLarge4ForCausalLM"]`、`_remap_moe_args` + `_remap_mistral_large_4_args`；`apply_scale: false` → `rope_parameters["attention_factor"]=1.0`。**注意 wt 用 `PretrainedConfig`（非 `PreTrainedConfig`）**，保持 wt 写法 |
| `vllm/model_executor/models/registry.py` | `_TEXT_GENERATION_MODELS["MistralLarge4ForCausalLM"] = ("vllm.models.mistral.mistral_large4", "MistralLarge4ForCausalLM")`；**不加** `MistralLarge4DSparkModel` |
| `vllm/model_executor/models/config.py` | 新增 `MistralLarge4ForCausalLM(VerifyAndUpdateConfig)`：仅保留“`cache_dtype=="auto"` 且 `text_config.fp8_kv_cache` → `fp8_ds_mla`”这一段（删 `set_dcp_defaults` 与 `sparse_mla_force_mqa`）；新增 `PixtralForConditionalGenerationConfig` 转发到前者；两处都注册进 `MODELS_CONFIG_MAP` |
| `vllm/transformers_utils/model_arch_config_convertor.py` | 架构名白名单加入 `"mistral_large_4"` |
| `vllm/model_executor/models/pixtral.py` | 带上 `hf_to_vllm_mapper` 的视觉 `orig_to_new_regex`（纯文本不用，但可避免后续踩坑）；**删** `get_model_state_cls` 转发（MRV2 专属） |

### M0-4 NVFP4 MoE：在 wt 上接通 `Humming` 后端

wt 缺少的部分（上游已有）：

```python
# vllm/model_executor/layers/fused_moe/oracle/nvfp4.py
# 1) 枚举加成员：  HUMMING = "humming"
# 2) AVAILABLE_BACKENDS / _PRIORITY 里加入 HUMMING（SM90 优先）
# 3) backend_to_kernel_cls(): HUMMING -> fused_humming_moe.FusedHummingExperts
# 4) map_nvfp4_backend(): "humming" -> NvFp4MoeBackend.HUMMING
# 5) convert_to_nvfp4_moe_kernel_format(): 增加 HUMMING 分支，
#    调 vllm.model_executor.layers.quantization.utils.humming.convert_to_humming_moe_kernel_format
#    （wt 已有该函数，631 行 utils/humming/moe.py）
# 6) select_nvfp4_moe_backend(): 结果过一遍 prioritize_humming(AVAILABLE_BACKENDS)
#    （wt 已有 utils/humming/priority.py，_HUMMING_PREFERRED_CAPABILITIES={90}）
```

直接以上游 `oracle/nvfp4.py` 为参照做局部 cherry-pick 即可（**不要整文件覆盖**，wt 的其他后端列表与上游不一致）。

**验证**（本机 H20-3e，必须通过后再继续）：

```bash
cd /tmp && /dockerdata/ukv3m/venv_hk0118/bin/python - <<'EOF'
import torch
from vllm.utils.humming import (HummingWeightSchema, HummingInputSchema,
    WeightScaleType, WeightScale2Type, dtypes as hd,
    prepare_and_transform_humming_tensors, humming_forward)
E,N,K = 4,256,256
hw = HummingWeightSchema(b_dtype=hd.float4e2m1, bs_dtype=hd.float8e4m3,
    weight_scale_group_size=16, weight_scale_type=WeightScaleType.GROUP,
    weight_scale_2_type=WeightScale2Type.TENSOR)
cfg, t = prepare_and_transform_humming_tensors(
    tensors={"weight": torch.randint(0,256,(E,N,K//2),dtype=torch.uint8,device="cuda").view(torch.int32),
             "weight_scale": torch.ones((E,N,K//16),dtype=torch.float8_e4m3fn,device="cuda"),
             "weight_scale_2": torch.ones((E,),dtype=torch.float32,device="cuda")},
    shape_n=N, shape_k=K, weight_schema=hw, input_schema=HummingInputSchema(),
    num_experts=E, torch_dtype=torch.bfloat16, device="cuda")
out = humming_forward(inputs=torch.randn((8,K),dtype=torch.bfloat16,device="cuda"), config=cfg,
    sorted_ids=torch.arange(8,dtype=torch.int32,device="cuda"),
    expert_ids=torch.zeros((1,),dtype=torch.int32,device="cuda"),
    num_tokens_padded=torch.tensor([8],dtype=torch.int32,device="cuda"),
    top_k=1, compute_config={"gemm_type":"indexed"}, **t)
torch.cuda.synchronize(); print("OK", out.shape, torch.isfinite(out).all().item())
EOF
```
（该脚本在 `/dockerdata/.vllm_qwen38_hs` + humming 0.1.20 上已实测通过，输出 `OK torch.Size([8, 256]) True`。）

### M0-5 `MLAAttention` 跨层 KV 共享（最小实现）

`vllm/model_executor/layers/attention/mla_attention.py`：

1. **删掉** `raise NotImplementedError("KV sharing is not supported for MLA")`，改为保存 `self.kv_sharing_target_layer_name = kv_sharing_target_layer_name`。
2. **跳过 KV 写入**：所有写 KV 的位置（`_run_or_defer_kv_cache_update` 调用点、`unified_mla_kv_cache_update` 分支、`prepare_mqa_query` 内的写路径）在 `self.kv_sharing_target_layer_name is not None` 时 **不写**，但**仍需生成并传入 `kv_c_normed`/`k_pe` 的零张量**（Mistral 模型侧已提供 `zero_kv_inputs`，见 `model.py:186-191`）。
3. **共享层读锚点 KV**：`kv_cache` 的解析改走目标层——wt 里 `bind_kv_cache` 已把 `kv_caches[layer_name] = kv_caches[target]`（`gpu_model_runner.py:9866`），所以**只要 `shared_kv_cache_layers` 里含该层即可自动生效**；无需额外改注意力内部。
4. **让扫描覆盖 MLA**：`gpu_model_runner.py:10243` 的条件
   ```python
   if isinstance(attn_module, Attention) and (kv_tgt_layer := attn_module.kv_sharing_target_layer_name):
   ```
   改为
   ```python
   if isinstance(attn_module, (Attention, MLAAttention)) and (
       kv_tgt_layer := getattr(attn_module, "kv_sharing_target_layer_name", None)
   ):
   ```
   （`MLAAttention` 已在同文件顶部导入。）
5. **Prefill 路由**：wt 的 sparse impl 已强制 `forward_mqa`（`mla_attention.py:723-727`），无需额外改动。**但必须验证**共享层在 Prefill 阶段读到的是锚点层当步刚写入的 KV（靠同 step 内的层序保证）。

### M0-6 启动并跑通 Base3

**P（单机 DEP8）**：
```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python
T=/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4
X=/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_ext
M=/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4
export PYTHONPATH="$T:$X"
# 其余环境见 §6；关键：--tokenizer-mode mistral --config-format mistral --load-format mistral
```
**D（双机 PP2×TP4）**：
```bash
export VLLM_PP_LAYER_PARTITION=35,37 VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2
# --tensor-parallel-size 4 --pipeline-parallel-size 2 --nnodes 2 --node-rank {0,1}
```

### M0 验收门禁（全过才进 M1）
- [ ] 单机 `TP8` 起服务，日志出现 `humming`/`indexed gemm`，单卡权重 ≈ `70–74 GiB`（NVFP4 W4A16）。
- [ ] 双机 `PP2×TP4 (35,37)` 起服务；日志核对 PP0 独立 MLA = **35**、PP1 独立 MLA = **28**（`GPU KV cache size` 与 `kv cache group sizes`）。
- [ ] `UNIFIED_KV=0` 下 72K prompt 的贪婪输出与 `/dockerdata/vllm_qwen38_hisparse` 同配置**逐 token 一致**（或 logprob `max|Δ| < 1e-3`）。
- [ ] 72K NIAH 通过、GSM8K-200 ≥ 基线。
- [ ] 产出 `Base3 PP2×TP4` `bs = 4, 8, 12, 16, 20, 24, 32` 的 ITL/吞吐基线（存 `pd_dsv4_run/mistral4_ukv_runs/M0_base3_pp2tp4/summary.json`）。

---

## 4. Milestone 1：UKV 功能闭环（`PP2×(DP4+EP4) → PP2×TP4`，暂不开 NVLS / 全步图）（约 2 人日）

**本阶段开关**：`UNIFIED_KV=1 UNIFIED_KV_SPLIT_ATTENTION=1 UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_RESIDENT_PAGE_RATIO=0.20 UNIFIED_KV_STAGING_ADDRESSING=token UNIFIED_KV_NVLS_MULTICAST=0 UNIFIED_KV_FULL_STEP_GRAPH=0`。

### M1-1 KV / Indexer 分组确认（不改代码，只核验）
- 用 `--enforce-eager` 启动一次，打印 `kv_cache_config.kv_cache_groups` 与每个 `KVCacheSpec` 的 `block_size/storage_block_size/page_size_bytes`，确认：
  - 主 MLA 组：`fp8_ds_mla`，`storage_block_size=16`（CSA 缩页）；
  - Indexer 组：`132 B/tok × 64 = 8448 B`/页，落到 **full**（不参与 partial 驻留）；
  - 9 个 `kv_source_layers != self` 的层**不出现在任何 spec 里**（`shared_kv_cache_layers` 生效）。
- 若 indexer 组被误判成 partial，参照 `vllm/models/deepseek_v32/nvidia/attention.py` 中 `DeepseekV32Indexer` 的写法修正（**这是 M1 唯一的路径未知项，优先在此解决**）。

### M1-2 跨层 KV 共享在 UKV 控制面的 4 处别名（核心工作）

9 个消费者层（`L39..L71`）在 UKV 里**没有独立物理槽位**，但每层仍需独立的 staging 分区与 DPM 指令。改动：

1. **`vllm/v1/unified_kv/staging_registry.py`（`register_staging_providers` 尾部）**
   ```python
   # 9 个 KV-sharing 层复用锚点层的 provider（同一份物理 KV 字节）
   from vllm.v1.worker.gpu_model_runner import ...  # 或从 config 取 shared_kv_cache_layers
   for consumer, anchor in shared_kv_cache_layers.items():
       anchor_provider = get_staging_provider(anchor)
       register_staging_provider(consumer, _AliasProvider(anchor_provider, layer_name=consumer))
   ```
   `_AliasProvider` 需满足：`arena`/`peer_fetch_session`/`pending_remap_coordinator` **透传锚点**；`geometry` 透传；`layer_name` 用消费者名（供 `full_step_graph` 与 DPM 按层寻址）。
2. **`peer_fetch` 远端层号**：`session.layer_index(consumer_name)` 必须返回**锚点层的 layer_index**（否则 producer 侧装错行）。实现：`staging_registry` 注册别名时显式 `session.alias_layer(consumer_name, anchor_name)`（新增 1 个 dict 映射，producer 侧 `_install_rows` 只按 layer_index 取行，无需改 C++）。
3. **`vllm/v1/unified_kv/worker_placement.py:820` `_scan_writeback_step_cohorts`**：候选里过滤 `kv_sharing_target_layer_name is not None` 的层，保证锚点 `L35` 每步只写回一次。
4. **`vllm/v1/unified_kv/token_buffer.py`**：`register_token_buffer_layer(consumer)` 返回 `L35` 的 ordinal（同一目录），使 10 层共享同一份热 token 缓存（**先做共享，M3 再做独立目录的 A/B**）。

### M1-3 28 个共享 Indexer 层：零广播 + 暖页扇出

1. **模型侧**（`mistral/nvidia/indexer.py`）：`has_indexer=False` 的层**不构造 `SparseAttnIndexer`**、不跑 `wk_weights_proj`/`wq_b`/`ssmax`/`rope`，直接沿用前驱 Leader 已写入 `topk_indices_buffer` 的内容。**注意**：`topk_indices_buffer` 是所有层共享的同一块，`MistralMLAAttention` 每次读的都是当前内容，因此顺序前向语义正确。
2. **暖页扇出**（`vllm/model_executor/layers/sparse_attn_indexer.py:69-105`）：把 `_csa_layer_name_from_indexer()` 的“1 indexer → 1 main layer”扩展为：
   ```python
   # leader indexer L16 的 topk 需要为 L16/L17/L18 三层都记暖页；
   # KV 共享层（如 L39）的 topk 记到锚点 L35 名下（因为它读的是 L35 的 KV 字节）
   ```
   建议在 `MistralLarge4Model.__init__` 里构造 `index_group_targets: dict[str, list[str]]` 并通过一个轻量注册表（如 `vllm/models/mistral/common/index_sharing.py`，新增 ~40 行）暴露给 `sparse_attn_indexer`，避免在通用代码里写模型特判。

### M1-4 全步图 / DPM 对这两类层的可见性
- 本阶段先关全步图（`UNIFIED_KV_FULL_STEP_GRAPH=0`），走 GLM-5.1 的 **分段 BreakableCUDAGraph** 路径，只验证功能与精度。
- 但需先在 `full_step_graph.py:440-455` 的 `expected_layers`/`csa_layers` 统计里**预埋**逻辑：按 `staging_provider` 的**执行层**计数（PP1 = 37），而不是按唯一 provider 计数（PP1 = 28），否则 M2 打开全步图必然因 `len(ctx.layers) != len(csa_layers)` 回退。此处建议直接改为“按 `layer_name` 计数”。

### M1 验收门禁
- [ ] 16 卡 `P=PP2×(DP4+EP4) → D=PP2×TP4` 起服务，`UNIFIED_KV=1` 与 `=0` 的贪婪输出 + logprob 严格一致（`max|Δ| < 1e-3`）。
- [ ] 72K NIAH 通过；`remote_miss_tokens > 0`（证明真的发生了远端拉取）；`0` fault / `0` NaN / `0` 抢占。
- [ ] `torch.profiler` 里能看到 37 层（PP1）全部出现 `ukv_detect_publish_map_p16`，其中 9 个共享层用的是 `L35` 的 `layer_index`。
- [ ] `bs=16` 的 ITL 与 `UNIFIED_KV=0` 的 `PP2×TP4` 基线相比劣化 < `+10%`（功能闭环即可，性能留给 M2）。

---

## 5. Milestone 2：点亮 GLM-5.1 全部终版加速（约 2 人日）

**本阶段开关（生产配置，见 §6）**：
`UNIFIED_KV_NVLS_MULTICAST=1 UNIFIED_KV_NVLS_CTAS=4 UNIFIED_KV_NVLS_SYNC_TOPK=1 UNIFIED_KV_NVLS_P2P_TOPK=1 UNIFIED_KV_NVLS_SKIP_SLAVE_INDEXER=1 UNIFIED_KV_FULL_STEP_GRAPH=1 UNIFIED_KV_TOPK_DPM_PDL=1 UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe UNIFIED_KV_MLA_SINGLE_PASS=1 VLLM_HUMMING_MOE_RESERVED_SMS=4`

### M2-1 全步静态图适配 9+28 两类层
- `full_step_graph.py`：`FullStepLayerRecord` 按**执行层序号**轮转 `arena.partition_slot_base(part)`，保证 37 层各有独立 staging 分区（9 个共享层不能与 `L35` 撞槽）。
- `sparse_mla_split.py`：在**非 Leader 索引层**（28 个）进入 DPM 前显式调用 `hoist_tokbuf_join`（等价 `sparse_attn_indexer.py:585` 的做法），因为这类层不经过 `SparseAttnIndexer`，否则上一层的侧流 `tokbuf_fill` 在图中没有 join 点。
- 这两层都不依赖 `cooperative_topk_pdl` 前驱，需确认 `DPM` 的 PDL 前提检查（`is_topk_dpm_pdl_enabled()` 分支）不会把它们误判为“缺前驱”而回退。

### M2-2 从卡跳过全套 `MistralIndexer` Q 路径
在 `nvls_skip_slave=True` 且本步为纯 Decode 时，TP1..3 上：
- **保留**：`wk_weights_proj` + `k_norm` + RoPE + 写 `k_cache`（保持 KV 状态一致，避免状态切换时缺数据；若实测可安全跳过 K 写入，M3 再做消融）。
- **跳过**：`q_input_norm` + `wq_b` + `fused_indexer_q_ssmax_rope_quant` + `fp8_paged_mqa_logits` + `topk`，直接等 TP0 的 4-GPU `multimem.st` 广播。
- 预期收益：44 个 Leader 层每层省 `wq_b`（`6144×4096` ReplicatedLinear）与 Q 融合核，约 **`1.0–1.5 ms/step`**。

### M2-3 `SMCUT=4` 与 4-CTA 持久化引擎
- 校验 `fused_humming_moe.py:133` 读取的 `envs.VLLM_HUMMING_MOE_RESERVED_SMS` 在 humming 0.1.18/0.1.20 下均生效；P 端日志应出现 `Humming MoE grids use N of M SMs`。
- P 端 `--kernel-config '{"moe_backend":"humming"}'` + `SMCUT_RESERVE=4`、`smcut_cublas_factor=1`。

### M2 验收门禁
- [ ] `torch.profiler` 确认每个 PP stage 每步 **1 次 `cudaGraphLaunch`**、`0` graph break、`0` 块表 H2D 抖动。
- [ ] 44 个 Leader 层出现 `cooperative_topk_pdl → multimem broadcast → ukv_detect_publish_map_p16` 链路；28 个 Follower 层零 indexer/零广播。
- [ ] 精度门禁全过（logprob / NIAH / GSM8K-200）。
- [ ] 跑完 `bs = 4, 8, 12, 16, 24, 32, 48, 64` Fixed-BS 曲线，与 `REPORT_mistral4_nvfp4_72k_base3_vs_hisparse_20261125.md` 的 `HiSparse PP1×TP8` 同口径对比。
- [ ] 与 GLM-5.1 / DSV3.2 的 `UKV NVLS v3 CTA=4` 曲线并列，确认量级与趋势自洽（预期 `bs≥32` 时 UKV 对 HiSparse 吞吐 `+20%~35%`、ITL `-25%~35%`）。

---

## 6. Milestone 3（可选，1 天）：容量与架构专属红利

1. **Universal Block Pool `K=2` Partial 子绑定**（`vllm/v1/core/kv_cache_utils.py` 的 `partition_packed_regions`）
   - 现状：`Indexer(p64) : MLA(p16)` = PP0 `206.2 : 358.8 KiB`（`1:1.74`）、PP1 `156.8 : 287.0 KiB`（`1:1.83`）；Decode `r=0.20` 下跨区碎片 ≈ `24%–25%`。
   - 方案：`K=2` 拆分（PP0 `18+17`、PP1 `14+14`），`block_stride` 从 `358.8/287.0` 降到 `184.5/143.5 KiB`，碎片压到 `< 6%`，**Decode 有效 KV 容量 +25%**。
   - 约束：`CONSERVE_POOL=1` 下才允许（与 MiniMax-M3 计划 §3.2 的结论一致）；数据面零改动（`_install_rows` 已按层独立安装）。
2. **TokenBuffer 共享 vs 独立目录 A/B**（当前共享 `L35` 的 ordinal，预期命中率更高）。
3. **28 个 Follower 层跨层提前预取**（仅当 trace 显示仍有可观 `wait_completion` 暴露时）：Leader `L` 的 topk 确定后，把 `L+1` 的 DPM + NVLS 拉取提前到 `L` 的 MoE 之前发射。
4. **P 端 72K 冷 Prefill 无干扰门控**：`CTA=4 + SMCUT=4` 下 P 端吞吐 ≥ 0-CTA 基线的 `95%`。

---

## 7. Milestone 4（1–2 天）：64 卡 `4P4D` AgentX 主实验

**严格同构、零混淆口径**（与 GLM-5.1 / DeepSeek-V3.2 完全一致）：

| 臂 | 布局（每单元 2 机 16 卡） |
| :--- | :--- |
| **HiSparse（强基线）** | `P`：单机 `DEP8` + MooncakeStore `450 GB`；`D`：单机 `PP1×TP8` + `256 GiB` 共享 Host 池。**必须**带 [PR #68820](https://github.com/vllm-project/vllm/pull/68820)（前缀驱逐修复）与 [PR #67240](https://github.com/vllm-project/vllm/pull/67240)（`libc memfd_create`），否则 AgentX 前缀命中率归零、基线被人为削弱 |
| **UKV（终版）** | `P = PP2×(DP4+EP4)` (`35,37`) + MooncakeStore `450 GB`；`D = PP2×TP4` (`35,37`) + NVLS v3/v4 `CTA=4` + 全步图 + 可选 `K=2` |

- 负载：AIPerf `inferencex-agentx-mvp`，`semianalysisai/cc-traces-weka-062126-256k`，`--max-context-length 200000`，`--benchmark-duration 1800`，`--grace 600`，`--random-seed 42`；档位 `P192` / `P256`（`D_kv` 有裕度可延伸 `P320`）。
- 稳态统计窗：`prof-rel [900, 1800)s`。
- 产出：服务端 4D 吞吐、客户端完成/重叠吞吐、ITL mean/p50/p90、TTFT、Warmup、`D_kv`、抢占数。
- 报告路径：`pd_dsv4_run/REPORT_mistral4_nvfp4_ukv_vs_hisparse_4p4d_agentx_2026MMDD.md`。

---

## 8. 生产环境变量清单（D 端 UKV 终版）

```bash
# ---- 模型与并行 ----
--tokenizer-mode mistral --config-format mistral --load-format mistral --language-model-only
--kv-cache-dtype fp8_ds_mla --max-model-len 202752
--max-num-batched-tokens 2048 --max-num-seqs 256 --enable-chunked-prefill
--gpu-memory-utilization 0.93 --watermark 0.02
--tensor-parallel-size 4 --pipeline-parallel-size 2   # × 2 机: --nnodes 2 --node-rank {0,1}
export VLLM_PP_LAYER_PARTITION=35,37
export VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2
export VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1 VLLM_PP_MAX_PENDING_SENDS=...  # 沿用 GLM-5.1

# ---- UKV 核心 ----
export UNIFIED_KV=1 UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_PEER_FETCH=1
export UNIFIED_KV_SPLIT_ATTENTION=1
export UNIFIED_KV_RESIDENT_PAGE_RATIO=0.12       # 有 K=2 时可用 0.12；无则 0.20
export UNIFIED_KV_STAGING_ADDRESSING=token
export UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16
# ---- Route 2 NVLS ----
export UNIFIED_KV_NVLS_MULTICAST=1 UNIFIED_KV_NVLS_CTAS=4
export UNIFIED_KV_NVLS_SYNC_TOPK=1 UNIFIED_KV_NVLS_P2P_TOPK=1 UNIFIED_KV_NVLS_SKIP_SLAVE_INDEXER=1
# ---- 图与重叠 ----
export UNIFIED_KV_FULL_STEP_GRAPH=1 UNIFIED_KV_TOPK_DPM_PDL=1
export UNIFIED_KV_MLA_SINGLE_PASS=1 UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe
export UNIFIED_KV_MLA_OVERLAP_Q_ABSORB=0
# ---- 主机热路径与调度 ----
export UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1 UNIFIED_KV_NIXL_BG_BUILD_DESCS=1 \
       UNIFIED_KV_NIXL_NONBLOCK_NOTIF_POLL=1 UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP=2 \
       UNIFIED_KV_DRAIN_AT_STEP_START=1 UNIFIED_KV_WARM_FRAME_CHUNK=256 \
       UNIFIED_KV_PREEMPT_RESUBMIT=1 UNIFIED_KV_FIT_CHUNKS_TO_KV=1 \
       UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1 UNIFIED_KV_POST_DISPATCH=1 \
       UNIFIED_KV_PRODUCER_SJF=1 UNIFIED_KV_ASYNC_TABLE_COMMIT=1 \
       UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1
# ---- MoE ----
export VLLM_HUMMING_MOE_RESERVED_SMS=4 VLLM_HUMMING_MOE_GEMM_TYPE=indexed
export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'   # 若 W4A16 不接受则置空
# ---- 调试开关（仅排障时开，生产必须为 0）----
export UNIFIED_KV_DEBUG_CHECK_FAULT=0 UNIFIED_KV_DEBUG_VERIFY_PAGES=0 UNIFIED_KV_SPLIT_STATS_EVERY=0
```

> `VLLM_HUMMING_INPUT_QUANT_CONFIG` 在 `sm_90` NVFP4 上会**回落到 W4A16**（本机实测：FP8 activation schema 与 NVFP4 group-16 权重不兼容，`compat=False`）。因此 **P/D 端都应留空或不设置**，让 `check_and_fallback_input_schema` 自动选 BF16 激活；若强制设 FP8 会启动失败。

---

## 9. 风险与兜底

| 风险 | 概率 | 影响 | 兜底 |
| :--- | :---: | :---: | :--- |
| `mistral_common` 升级破坏 GLM-5.1/DSV3.2 的 tokenizer 行为 | 中 | 影响其他实验 | 升级前后各跑一次 GLM-5.1 冒烟；必要时为 Mistral 单独建 `venv_mistral4`（`uv venv --python 3.12` + 同一套 wheel，只换 `mistral_common`） |
| humming 0.1.18 在 NVFP4 上 JIT 失败 | 中 | 阻塞 M0 | `HUMMING_COMPILER=nvcc` → 仍失败则升 `0.1.20`（已在 H20-3e 验证） |
| `NvFp4MoeBackend.HUMMING` cherry-pick 后 wt 其他后端枚举不一致 | 中 | 起服务报错 | 只加 HUMMING 分支，**不要**整文件覆盖；改完用 `python -c "import vllm"` + 单机 `TP8` 冒烟 |
| wt 的 UKV 如何把 indexer 组标成 `full`（无 `SparseCacheRole`） | 中 | M1 阻塞 | 以 `vllm/models/deepseek_v32/nvidia/attention.py` 的 indexer cache 写法为准；必要时在 `policy.py::transfer_mode_for_kv_cache_spec` 增加“`MLAAttentionSpec` 且 `num_kv_heads==1 && head_size==132` → full”判定 |
| 9 个共享层与 `L35` 抢 staging 分区 | 中 | 精度错乱 / 图捕获失败 | 全步图按 `layer_name` 计数并逐层轮转分区；首轮开 `UNIFIED_KV_DEBUG_VERIFY_PAGES=1` 校验 |
| 28 个 Follower 层绕开 `SparseAttnIndexer` 导致 `tokbuf_fill` 漏 join | 中 | 图内竞态 / 数据错 | 显式插 `hoist_tokbuf_join`；用 `UNIFIED_KV_TOKBUF_FILL_HOOK=inline_pre` 做对照（更保守） |
| `K=2` 子绑定与 9 个共享层的 `block_id→layer offset` 冲突 | 低 | M3 失败 | M3 是可选；失败即回退 `K=1`，不影响 M0–M2/M4 |

---

## 10. 交付物清单

```
/dockerdata/wt-ukv-mistral4/                          # 新分支 ukv-mistral4-nvfp4
  vllm/models/mistral/{common,nvidia,mistral_large4}/ # 15 文件（含 3 处导入修正）
  vllm/transformers_utils/configs/mistral.py          # + mistral_large_4 解析
  vllm/model_executor/models/{registry.py,config.py,pixtral.py}
  vllm/model_executor/layers/fused_moe/oracle/nvfp4.py# + HUMMING 后端
  vllm/model_executor/layers/attention/mla_attention.py # 跨层 KV 共享
  vllm/v1/worker/gpu_model_runner.py                  # shared_kv_cache_layers 覆盖 MLA
  vllm/v1/unified_kv/{staging_registry,worker_placement,token_buffer,full_step_graph,sparse_mla_split}.py
  vllm/model_executor/layers/sparse_attn_indexer.py   # 暖页扇出
  tests/v1/unified_kv/test_mistral4_kv_sharing.py     # 新增：9 层别名 + 28 层扇出单测
pd_dsv4_run/
  bench_fixed_bs_mistral4_nvfp4_1p1d.py               # 已有（复用，改路径即可）
  REPORT_mistral4_nvfp4_ukv_vs_base3_1p1d_2026MMDD.md
  REPORT_mistral4_nvfp4_ukv_vs_hisparse_4p4d_agentx_2026MMDD.md
```

---

## 11. 执行顺序 checklist（新 session 可直接照抄）

- [ ] **M0-0** 建 worktree + 运行时树（`kc1_mistral4_p16_dp4` / `_ext`）
- [ ] **M0-1** 升级 `mistral_common>=1.13.0`（4 台机器），验证 humming NVFP4 单核冒烟
- [ ] **M0-2** 拷 15 个模型文件 + 3 处导入修正（`deepseek_v32.nvidia.kernels`、`fused_allreduce_gemma_rms_norm`、删 `index_group`）
- [ ] **M0-3** 配置解析 + registry + `models/config.py` + arch convertor + pixtral
- [ ] **M0-4** `oracle/nvfp4.py` 接 `NvFp4MoeBackend.HUMMING` → **单核冒烟通过**
- [ ] **M0-5** `MLAAttention` 跨层 KV 共享（4 处）+ `gpu_model_runner` 扫描扩展
- [ ] **M0-6** Base3：单机 `TP8` + 双机 `PP2×TP4(35,37)` 起服务 → **logprob/NIAH/GSM8K 门禁**
- [ ] **M1-1** 核验 KV/Indexer 分组（indexer 必须落 full）
- [ ] **M1-2** 9 层 provider / peer-fetch layer_index / writeback / TokenBuffer 别名
- [ ] **M1-3** 28 层零广播 + 暖页扇出
- [ ] **M1-4** 全步图按 `layer_name` 计数（预埋）
- [ ] **M1 门禁** `UNIFIED_KV=1` vs `=0` 严格一致，`remote_miss_tokens>0`
- [ ] **M2-1/2/3** 打开 NVLS v4 + 全步图 + 从卡跳 Q 投影 + SMCUT
- [ ] **M2 门禁** 1 次 `cudaGraphLaunch`/步，跑完 `bs=4..64` 曲线
- [ ] **M3（可选）** `K=2` 子绑定 / TokenBuffer A/B / 提前预取 / P 端 95% 门控
- [ ] **M4** 64 卡 `4P4D` AgentX（P192/P256）× {HiSparse(#68820+#67240), UKV 终版}

---

## 附录 A：新 session 开局可直接执行的定位命令

```bash
W=/dockerdata/wt-ukv-glm51-dp4; U=/dockerdata/vllm_qwen38_hisparse

# 1) 上游 Mistral 模型文件清单
ls -R $U/vllm/models/mistral/

# 2) wt 树里 indexer cache 的注册写法（M1-1 的关键未知项）
grep -rn "IndexerCache\|indexer.*kv_cache_spec\|get_kv_cache_spec" \
  $W/vllm/models/deepseek_v32/nvidia/*.py | head -40
grep -rn "class DeepseekV32Indexer" -A 60 $W/vllm/models/deepseek_v32/nvidia/attention.py

# 3) wt 的 UKV 如何判定 full/partial
grep -rn "def transfer_mode_for_kv_cache_spec" -A 40 $W/vllm/v1/unified_kv/policy.py

# 4) wt 的 sparse prefill workspace 尺寸来源
grep -rn "PREFILL_WORKSPACE_MULT\|prefill_workspace_size" \
  $W/vllm/v1/attention/backends/mla/flashmla_sparse.py | head -20

# 5) wt 的 MLA 共享禁用点与 KV 写入点
grep -n "KV sharing is not supported\|do_kv_cache_update\|unified_mla_kv_cache_update" \
  $W/vllm/model_executor/layers/attention/mla_attention.py

# 6) 集群现状
bash ~/.cursor/skills/taiji-gpu-access/scripts/probe.sh 28.12.131.79 28.12.129.205 28.12.26.57
```

## 附录 B：与既有报告的关系

| 文档 | 用途 |
| :--- | :--- |
| `pd_dsv4_run/REPORT_mistral4_72k_base3_vs_hisparse_20261125.md` | **FP8 16 卡**（`PP1×TP16`）旧基线；仅作“为何必须 PP2”的历史证据，本计划不再沿用其数字 |
| `pd_dsv4_run/REPORT_mistral4_nvfp4_72k_base3_vs_hisparse_20261125.md` | **NVFP4 单机 8 卡**（`PP1×TP8`）新基线：`Base3 bs=16 → 543 tok/s / 29.47 ms`；`HiSparse bs=64 → 737.7 tok/s / 86.75 ms`（暴露回填 `13.66 ms = 15.75% wall`）。本计划 M2/M4 的直接对照对象 |
| `pd_dsv4_run/SPEC_glm51_base3_hisparse_ukv_params_and_launch_20261125.md` | 16 卡/64 卡启动协议与公共环境（`MC_*`、`NCCL_*`、MooncakeStore、AIPerf 参数），M0/M2/M4 直接复用 |
| `pd_dsv4_run/PLAN_mistral4_nvfp4_ukv_perf.md` | 可行性分析与优化项分级矩阵（本计划的依据） |
