# GLM-5.1 UKV 分支（`wt-ukv-glm51`）移植 `humming 0.1.18` 接入方案

生成日期：2026-11-20  
目标工作区：`/dockerdata/wt-ukv-glm51`（分支 `ukv-glm51-adapt`，`HEAD: 42ad134263` + 工作区 P7/P9/P10 未提交改动；对应部署树 `trees/kc1_glm_p16_p10bubbleopt`）  
目标 Python 环境：`/dockerdata/ukv3m/venv_hk0118/bin/python`（`torch 2.11.0+cu130`、`humming 0.1.18`）  
参考源树：
1. `/dockerdata/wt-ukv-hg`（即 `trees/hg20`）提交 `2444498aa1` 与 `f919e98490`（`humming 0.1.18` 核心接入层 + `VLLM_HUMMING_MOE_RESERVED_SMS`）
2. `/dockerdata/.vllm_hisparse/lib/python3.12/site-packages/vllm`（`0.1.18` 下的 FP8 块量化 MoE 接线，已在 GLM-5.1 `4P4D` 压测中验证 100% 精准通过）

---

## 1. 背景与根因：为什么不能只切换 `venv_hk0118`

在 2026-11-20 的 `4P4D GLM-5.1 P128` 压测中，直接将 `trees/kc1_glm_p16_p9hostopt` 切换至 `/dockerdata/ukv3m/venv_hk0118/bin/python`（`humming 0.1.18`）时，虽然进程能正常启动且 `smoke_3m.py` 的短问答（“巴黎”）通过，但 `9.7K` 长回忆（`long_recall`）与 `23.4K` Store 命中回忆（`store_hit`）全部退化为 16K 复读/乱码（切回原配 `/dockerdata/ukv3m/venv` `0.1.6` 后 100% 精准通过）。

**底层技术根因**：
- `humming 0.1.6 → 0.1.18` 重构了权重布局转换管线、前向调用协议、锁缓冲区尺寸与激活量化描述符：
  - 旧版（`0.1.6`）通过 `humming.layer.HummingMethod` 单体类管理权重转换与前向调用，锁缓冲区硬编码为 `1024` 个 `int32`；
  - 新版（`0.1.18`）将核心逻辑拆分为 `humming.transform.prepare_and_transform_humming_tensors`、`humming.forward.humming_forward`、`humming.tune.get_heuristics_config` 以及 `vllm.utils.humming.create_humming_locks`（按 `num_compute_units * 8` 分配），同时 `HummingLayerMeta` 的 `weight_scale` / `weight_scale_2` 与 `LayerConfig` 序列化协议发生变化。
- `wt-ukv-glm51` 当前仍停留在旧版 `humming_utils.py` + `fused_humming_moe.py`（`0.1.6` 接口）；在 `0.1.18` 下运行时，`HummingMethod` 兼容层虽未抛异常，但权重/缩放参数映射与前向调用语义失配，导致长上下文数值精度崩坏。

---

## 2. 移植总览：两半现成拼图精准拼合

仓库中已经具备全部经实测验证的 `0.1.18` 代码，**几乎无需手写新算子逻辑**：
- **拼图 A（`humming 0.1.18` 通用接入层 + SM 预留）**：直接取自 `/dockerdata/wt-ukv-hg` 的 `2444498aa1` 与 `f919e98490`（已原生保留 `VLLM_HUMMING_MOE_RESERVED_SMS`，供 UKV P 端给 Peer-Fetch 持久核预留 4 SM）。
- **拼图 B（FP8 块量化 MoE 对接 GLM-5.1）**：直接取自 `.vllm_hisparse` 的 `oracle/fp8.py` 与 `quantization/fp8.py`（已将 `Fp8MoeBackend.HUMMING` 完整接到新版 `vllm.model_executor.layers.quantization.utils.humming`）。
- **C++/CUDA 扩展零重编**：已实测验证 `kc1_glm_p16_p10bubbleopt_ext` 下的 `unified_kv_peer_fetch` / `unified_kv_lru` / `unified_kv_detect` 三个 `.so` 与 `venv_hk0118`（同为 `torch 2.11.0+cu130`）ABI 完全兼容，可直接 `import`，**无需重编**。

---

## 3. 分步实施清单（针对 `/dockerdata/wt-ukv-glm51`）

> **安全建议**：由于 `/dockerdata/wt-ukv-glm51` 当前包含 57 个未提交的 P7/P9/P10 改动，动手前建议先提交当前工作区（或另建派生部署树 `trees/kc1_glm_p16_p10_hk0118` 进行隔离验证）。

### 步骤 1：从 `/dockerdata/wt-ukv-hg`（`trees/hg20`）移植 `humming 0.1.18` 核心接入层

仅移植 Humming 相关文件（**不要**带入 `2444498aa1` 中 DSv4 专属的 `models/deepseek_v4/*`、`gpu_model_runner.py`、`llm_base_proposer.py` 等文件，避免破坏 GLM-5.1 的 P7/P9/P10 改动）：

| 操作 | 目标路径（相对 `/dockerdata/wt-ukv-glm51`） | 来源 | 关键职责 |
| :---: | :--- | :--- | :--- |
| **新增目录** | `vllm/model_executor/layers/quantization/utils/humming/{__init__.py, activation.py, linear.py, moe.py, priority.py, schema.py}` | `trees/hg20`（与 `.vllm_hisparse` 逐字节一致） | 新版 `convert_to_humming_moe_kernel_format`、`get_humming_moe_quant_config`、`resolve_humming_layer_config` 等 |
| **新增文件** | `vllm/model_executor/layers/fused_moe/fused_globalize_align_block_size.py` | `trees/hg20` (`f919e98490`) | 新版 `fused_humming_moe.py` 依赖的块对齐辅助核 |
| **覆盖更新** | `vllm/utils/humming.py` | `trees/hg20` (`2444498aa1`) | 导出 `humming_forward`、`prepare_and_transform_humming_tensors`、`get_heuristics_config`、`create_humming_locks` 等 |
| **覆盖更新** | `vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py` | `trees/hg20` (`2444498aa1`) | 新版 `HummingIndexedExperts` / `HummingGroupedExperts`，已包含 `VLLM_HUMMING_MOE_RESERVED_SMS`（第 133–147 行） |
| **覆盖更新** | `vllm/model_executor/layers/quantization/humming.py` | `trees/hg20` (`2444498aa1`) | 新版 Humming 量化方法注册 |
| **覆盖更新** | `vllm/model_executor/kernels/linear/mixed_precision/humming.py` | `trees/hg20` (`2444498aa1`) | 新版混合精度线性层核包装 |
| **合并更新** | `vllm/model_executor/layers/fused_moe/activation.py` | `trees/hg20` (`f919e98490`) | `apply_moe_activation_supported` 等激活支撑 |
| **合并更新** | `vllm/model_executor/layers/fused_moe/moe_permute_unpermute.py` | `trees/hg20` (`f919e98490`) | `get_moe_permute_scratch` / `moe_prepare_scatter` 支撑 |
| **合并更新** | `vllm/model_executor/utils.py` | `trees/hg20` (`f919e98490`) | `replace_parameter`、`move_parameter`、`set_kernel_parameter` 工具函数 |

### 步骤 2：更新 GLM-5.1 FP8 MoE 接线（`oracle/fp8.py` 与 `quantization/fp8.py`）

对照 `.vllm_hisparse/lib/python3.12/site-packages/vllm/model_executor/layers/fused_moe/oracle/fp8.py`（第 558–660、780–800 行）更新以下两处：

1. **`vllm/model_executor/layers/fused_moe/oracle/fp8.py`**：
   - 新增 `_humming_fp8_weight_schema(layer, weight, weight_scale)` 辅助函数（检测 `w13_weight_scale_inv` 并返回 `{"quant_method": "fp8", "weight_block_size": layer.weight_block_size}`）；
   - 在 `convert_to_fp8_moe_kernel_format()` 的 `elif fp8_backend == Fp8MoeBackend.HUMMING:` 分支中，将原先的 `pass` 替换为：
     - 用 `replace_parameter` 挂载 `w13/w2` 权重与 `weight_scale_inv`；
     - 调用新版 `convert_to_humming_moe_kernel_format(layer, quant_config=_humming_fp8_weight_schema(layer, w13, w13_scale))`；
     - 当 `scale_name == "weight_scale_inv"` 时，将 `w13/w2_weight_scale_inv` 经 `move_parameter` + `set_kernel_parameter` 同步回 `w13/w2_weight_scale`，并返回转换后的 `(w13, w2, w13_scale, w2_scale)`；
   - 在 `make_fp8_moe_quant_config()` 的 `if fp8_backend == Fp8MoeBackend.HUMMING:` 分支中，将 import 路径从旧版 `vllm.model_executor.layers.quantization.utils.humming_utils` 改为新版 `vllm.model_executor.layers.quantization.utils.humming`；
   - **保留** `wt-ukv-glm51` 既有的 `Fp8MoeBackend.HUMMING` 枚举、`"humming": Fp8MoeBackend.HUMMING` 映射以及 `make_fp8_moe_kernel(..., layer=layer)` 透传。
2. **`vllm/model_executor/layers/quantization/fp8.py`**：
   - 在 `Fp8MoEMethod._setup_kernel()`（约第 683–693 行）中，**删除**旧版 `if self.fp8_backend == Fp8MoeBackend.HUMMING: prepare_humming_moe_layer(...)` 特判，统一走 `convert_to_fp8_moe_kernel_format(...)`。
   - 核查 `vllm/envs.py` 中 `VLLM_HUMMING_MOE_RESERVED_SMS`、`VLLM_HUMMING_MOE_GEMM_TYPE`、`VLLM_HUMMING_INPUT_QUANT_CONFIG` 是否均已定义（`wt-ukv-glm51` 已有，无需改动）。

### 步骤 3：运行时与启动脚本配置切换

- 将部署脚本与 `pair_*.env` 中的 `VLLM_PYTHON` 切换为 `/dockerdata/ukv3m/venv_hk0118/bin/python`；
- 保持既有 GLM-5.1 环境变量不变：
  - `VLLM_HUMMING_MOE_GEMM_TYPE=indexed`
  - `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'`
  - `VLLM_HUMMING_MOE_RESERVED_SMS=4`（P 端）/ `1`（D 端）
  - `VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0`

---

## 4. 验收门禁（必须逐级通过后再跑 64 卡全量压测）

1. **门禁一：导入与扩展 ABI 检查**
   ```bash
   PYTHONPATH=/dockerdata/wt-ukv-glm51:/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10bubbleopt_ext \
   /dockerdata/ukv3m/venv_hk0118/bin/python -c "
   import humming, unified_kv_peer_fetch, unified_kv_lru
   from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend, _humming_fp8_weight_schema
   from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingIndexedExperts
   print('OK humming=', humming.__version__)
   "
   ```
2. **门禁二：单层 FP8 MoE 数值精度对拍**
   - 在 `venv_hk0118` 下加载 GLM-5.1 第 3 层（首个 MoE 层）真实 safetensors 分片，分别运行 `HummingIndexedExperts`（`0.1.18`）与 `DeepGEMM` / BF16 参考实现，校验输出余弦相似度 `> 0.998`、最大相对误差可控。
3. **门禁三：单对 `1P1D`（`PP2 × TP4` 共置）端到端 `smoke_3m.py`**
   - 确认日志打印 `Using indexed gemm for humming moe`、`Humming MoE grids use 74 of 78 SMs (VLLM_HUMMING_MOE_RESERVED_SMS=4)`（P）与 `77 of 78 SMs`（D）；
   - `smoke.json` 必须满足 `short_fact="巴黎"`、`long_recall` 两次均为 `"棕色"`、`store_hit` 重置后命中 `23360/23389` 且回答 `"灰色"`、**`failures: []`**（彻底排除 `0.1.18` 复读退化）。
4. **门禁四：4P4D `P128` 复测与同核对齐对标**
   - 同步新部署树至 8 台节点，按 [`BASELINE_NIXL_SPEC_glm51_20261120.md`](BASELINE_NIXL_SPEC_glm51_20261120.md) 复跑 `4P4D P128`，与同为 `humming 0.1.18` 的 HiSparse（`1,986.5 tok/s`）与 Baseline 2（`1,141.2 tok/s`）完成严格同核版本对比。
