# LServe Integration into vLLM

## TL;DR

> **Quick Summary**: Integrate LServe's QServe quantization (W4A8KV4), sparse attention (streaming/retrieval head classification + dynamic KV page selection), and hierarchical KV cache into vLLM's V1 architecture as a separate kernel package + new vLLM modules. No multimodal support.
> 
> **Deliverables**:
> - `lserve-kernels` standalone pip package (13 CUDA extension modules)
> - `vllm/model_executor/layers/quantization/qserve.py` — QServe W4A8 quantization method
> - `vllm/v1/attention/backends/lserve.py` — LServe sparse attention backend
> - `vllm/v1/core/lserve_kv_cache.py` — LServe KV cache spec (INT4/INT8 + dual block tables)
> - `vllm/model_executor/models/llama_lserve.py` — LLaMA model variant with QServe + sparse attention
> - `vllm/model_executor/models/mixtral_lserve.py` — Mixtral model variant with QServe + sparse attention
> - LServe engine configuration extensions (EngineArgs, SpAttnConfig)
> - Test suite in `.sisyphus/test/`
> 
> **Estimated Effort**: XL (27-39 person-days)
> **Parallel Execution**: YES - 4 waves
> **Critical Path**: Torch Compat Check → Kernel Package → Attention Backend → Model Definition → Engine Integration → Tests

---

## Context

### Original Request
Integrate LServe/OmniServe (from `/home/jmiad/vllm/Lserve/omniserve/`) into vLLM, excluding multimodal functionality. The integration covers QServe quantization, LServe sparse attention, and hierarchical KV cache management.

### Interview Summary
**Key Discussions**:
- **Kernel Integration**: User chose separate pip package (`lserve-kernels`) over merging into vLLM csrc/
- **Dual Block Tables**: User chose independent LServeBlockManager (wrapping/extending existing)
- **Sparse Prefill**: User chose YES — include sparse prefill with `block_sparse_attn` optional dependency
- **Test Strategy**: Tests after implementation + agent-executed QA scenarios

**Research Findings**:
- OmniServe has 13 CUDA extension modules (~8,695 lines CUDA, ~2,417 lines C++ bindings, 40+ headers)
- OmniServe pins `torch==2.2.0` — vLLM uses a newer version → torch compatibility check is a blocker
- vLLM has migrated to V1 architecture (`vllm/v1/`) — plan MUST target V1, not legacy
- vLLM V1 already supports multi-group KV cache via `KVCacheCoordinator` + `KVCacheGroupSpec` — can leverage for dual block tables
- vLLM already has `CompressedTensorsW4A8Int` but QServe uses a different dual-scale scheme (per-channel + per-group)
- OmniServe block tables use absolute GPU memory pointers; vLLM uses block IDs → need translation layer
- `FlashMLASparse` in vLLM V1 is the closest reference pattern for sparse attention backend
- OmniServe fuses RoPE into KV update kernels → LServe model variants must skip separate RoPE application

### Metis Review
**Identified Gaps** (addressed):
- **V1 vs Legacy**: Plan rewritten to target V1 exclusively (`vllm/v1/` paths)
- **Torch version incompatibility**: Added as first validation task before any kernel work
- **Pointer vs Block ID mismatch**: Add pointer-translation in metadata builder
- **Multi-group KV cache**: Use existing `KVCacheCoordinator` infrastructure instead of building from scratch
- **Fused RoPE conflict**: LServe model variants skip RoPE; attention backend handles it
- **Missing acceptance criteria**: Added kernel import tests, numerical accuracy tests, memory accounting tests, SLURM job scripts for GPU tests

---

## Work Objectives

### Core Objective
Port LServe's efficient serving optimizations (QServe quantization, sparse attention with streaming/retrieval head classification, and hierarchical KV cache) into vLLM's V1 architecture as modular, non-invasive extensions.

### Concrete Deliverables
1. `lserve-kernels/` — Standalone pip package with 13 CUDA extension modules
2. `vllm/model_executor/layers/quantization/qserve.py` — QServe W4A8 quantization config + linear method
3. `vllm/v1/attention/backends/lserve.py` — Sparse attention backend (6 decode variants + sparse prefill)
4. `vllm/v1/core/lserve_kv_cache.py` — INT4/INT8 KV cache spec + dual block table management via multi-group KV cache
5. `vllm/model_executor/models/llama_lserve.py` — LLaMA-LServe model definition
6. `vllm/model_executor/models/mixtral_lserve.py` — Mixtral-LServe model definition
7. LServe engine args and SpAttnConfig integration
8. Test suite + SLURM job scripts for GPU validation

### Definition of Done
- [ ] `pip install ./lserve-kernels` succeeds and `import lserve_kernels` works (Tier 2: requires GPU for CUDA kernel compilation)
- [ ] `--quantization qserve` accepted by vLLM engine args
- [ ] LServe attention backend selectable via `--attention-backend lserve`
- [ ] `llama_lserve` and `mixtral_lserve` registered in model registry
- [ ] All unit tests pass (`/project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -m pytest .sisyphus/test/ -v`)
- [ ] End-to-end generation test produces coherent text (Tier 2: requires GPU, user submits SLURM job)

### Must Have
- QServe W4A8 quantization with dual-scale scheme (per-channel + per-group)
- Sparse decode attention with 6 variants (fine_grained/per_tensor × dense/sparse/pure_dense)
- Sparse prefill attention (dense + token_sparse + block_sparse via `block_sparse_attn`)
- Dual block table management (retrieval vs streaming heads) using V1 multi-group KV cache
- INT4/INT8 KV cache with per-block min/max statistics for dynamic page selection
- Dynamic KV page selection via top-k for retrieval heads
- Fused RoPE+KV update in attention backend
- Head classification from `full_attention_heads.tsv` file
- Support for LLaMA and Mixtral architectures
- **Model resolution strategy**: Standard HF checkpoints have `"architectures": ["LlamaForCausalLM"]` in `config.json`, but LServe needs `LlamaLServeForCausalLM` (which has fused RoPE, different attention calls). Two-pronged approach:
  1. **Auto-inject** (preferred): In Task 19, when `--attention-backend lserve` is specified, `EngineArgs.create_model_config()` will auto-inject `hf_overrides={"architectures": ["LlamaLServeForCausalLM"]}` (or Mixtral variant) by detecting the base model's architecture from its HF config. This is transparent to users.
  2. **Manual override** (fallback): Users can explicitly pass `--hf-overrides '{"architectures": ["LlamaLServeForCausalLM"]}'`. This uses vLLM's existing mechanism (used by GLM4V, QwenVL, etc.).
- **V1 metadata integration strategy**: LServe needs dual block tables (`retrieval_block_tables`, `streaming_block_tables`) and per-layer head classification to flow from scheduler → worker → attention backend. Strategy:
  1. Add optional LServe-specific fields to `CommonAttentionMetadata` in `vllm/v1/attention/backend.py` (all default to `None`, zero impact on non-LServe paths).
  2. Populate these fields in `gpu_model_runner.py` when LServe backend is active, using block tables from the multi-group KV cache coordinator.
  3. `LServeAttentionMetadataBuilder.build()` reads these fields to construct per-layer metadata with appropriate block tables per head type.

### Must NOT Have (Guardrails)
- **No multimodal support** (per user constraint)
- **No modifications to existing vLLM V1 core files** (`kv_cache_manager.py`, `block_pool.py`, `scheduler.py`) — all LServe code in NEW files or via extension points
- **Allowed existing-file modifications** (append-only or minimal, targeted changes):
  - `vllm/model_executor/models/registry.py` — append LServe model registrations (Task 18)
  - `vllm/engine/arg_utils.py` — append LServe-specific CLI args to `EngineArgs` dataclass and `add_cli_args()`, plus auto-inject `hf_overrides` for architecture override when `--attention-backend lserve` (Task 19)
  - `vllm/v1/attention/backends/registry.py` — add `"LSERVE"` to `_Backend` enum and backend selection logic (Task 15)
  - `vllm/v1/worker/gpu_model_runner.py` — extend `CommonAttentionMetadata` construction to include LServe dual block tables when LServe backend is active (Task 11). Minimal change: populate `block_table_tensor` per KV cache group via existing multi-group path, or add LServe-specific fields.
  - `vllm/v1/worker/gpu/attn_utils.py` — if needed, extend `CommonAttentionMetadata` building for LServe metadata (Task 11). Alternative: handle entirely in `LServeAttentionMetadataBuilder.build()`.
  - `vllm/v1/attention/backend.py` — if needed, add optional LServe-specific fields to `CommonAttentionMetadata` (e.g., `lserve_retrieval_block_tables: Optional[torch.Tensor] = None`, `lserve_streaming_block_tables: Optional[torch.Tensor] = None`). These are Optional[None] by default, so zero impact on non-LServe backends.
- **No modifications to existing attention backends** (flash_attn.py, flashmla_sparse.py, etc.)
- **No modifications to existing quantization methods** (AWQ, GPTQ, compressed-tensors, etc.)
- **No modifications to existing model definitions** (llama.py, mixtral.py, etc.)
- **No changes to vLLM's default block_size** (16) — LServe's block_size=64 is per-backend config
- **No OmniServe ActivationBuffer pattern** — doesn't fit vLLM architecture
- **No porting of OmniServe's custom scheduler** — use vLLM's existing scheduler with extended metadata
- **No kernel optimization/refactoring** — copy OmniServe kernels AS-IS with only namespace rename
- **No prefix caching support** for LServe — explicitly disable when LServe backend active
- **No dynamic sparsity tuning** — use pre-computed TSV files only
- **No additional model architectures** beyond LLaMA and Mixtral
- **No auto-detection of QServe format** — explicit `--quantization qserve` flag only
- **No elaborate benchmark framework** — one throughput test script only

---

## Verification Strategy (MANDATORY)

> **TWO-TIER VERIFICATION MODEL**:
> - **Tier 1 (Agent-Executed)**: All CPU-side verification — imports, interface compliance, type checking, lint, metadata construction, unit tests with mock data. These are fully automated with zero human intervention.
> - **Tier 2 (User-Submitted)**: All GPU-side verification — kernel compilation, numerical correctness, end-to-end generation, throughput benchmarks. These require SLURM job submission by the user. The agent creates scripts and validates syntax, but the user submits and reviews results.
>
> This split is necessary because the development environment is a jump server with NO GPU access.

### Test Decision
- **Infrastructure exists**: YES (vLLM uses pytest)
- **Automated tests**: Tests after implementation
- **Framework**: pytest (via `/project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -m pytest`)
- **GPU tests**: SLURM job scripts in `.sisyphus/test/` for cluster submission

### QA Policy
Every task MUST include agent-executed QA scenarios.
Evidence saved to `.sisyphus/evidence/task-{N}-{scenario-slug}.{ext}`.

- **Kernel compilation**: Tier 2 (GPU required) — `pip install ./lserve-kernels && /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "import lserve_kernels"`. Agent verifies package metadata and Python wrapper syntax only (Tier 1).
- **Python modules**: Bash — `/project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.model_executor.layers.quantization.qserve import QServeConfig"`
- **Numerical correctness**: SLURM job scripts — compare outputs with reference values
- **Integration**: SLURM job scripts — end-to-end generation tests
- **Code quality**: `pre-commit run --all-files` on changed files

### Note on GPU Testing (Tier 2 — User-Submitted)
This is an HPC jump server with NO GPU. Tests requiring GPU execution are Tier 2:
1. Agent creates the test script (Python)
2. Agent creates the SLURM job script (Bash)
3. Agent verifies script syntax (no runtime execution)
4. **User submits** the SLURM job to the cluster
5. **User reviews** the output and reports pass/fail back to the agent
6. Agent records the result in `.sisyphus/evidence/`

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 1 (Start Immediately — foundation + scaffolding):
├── Task 1: Torch version compatibility check [quick]
├── Task 2: lserve-kernels package scaffolding (setup.py, __init__.py, pyproject.toml) [quick]
├── Task 3: SpAttnConfig module (head classification from TSV) [quick]
├── Task 4: QServe quantization config registration [quick]
└── Task 5: Explore QServe checkpoint format [quick]

Wave 2 (After Wave 1 — kernel copy + core modules, MAX PARALLEL):
├── Task 6: Copy CUDA kernel sources + namespace rename (depends: 1, 2) [unspecified-high]
├── Task 7: Python wrapper modules for lserve-kernels (depends: 2) [unspecified-high]
├── Task 8: QServe W4A8 LinearMethod (create_weights, apply, process_weights) (depends: 4, 5) [deep]
├── Task 9: LServe KVCacheSpec (INT4/INT8 layout + page_size_bytes) (depends: 3) [deep]
├── Task 10: LServe dual block table via multi-group KV cache (depends: 9) [deep]
└── Task 11: LServe attention metadata builder (depends: 3) [deep]

Wave 3 (After Wave 2 — attention backend + models):
├── Task 12: LServe decode attention dispatch (6 variants) (depends: 6, 7, 11) [deep]
├── Task 13: LServe prefill attention (dense + sparse) (depends: 6, 7, 11) [deep]
├── Task 14: Fused RoPE + KV update wrapper (depends: 6, 7) [unspecified-high]
├── Task 15: LServe attention backend assembly (depends: 12, 13, 14) [deep]
├── Task 16: LLaMA-LServe model definition (depends: 8, 15) [deep]
├── Task 17: Mixtral-LServe model definition (depends: 8, 15) [deep]
└── Task 18: Model registration in registry (depends: 16, 17) [quick]

Wave 4 (After Wave 3 — engine integration + testing):
├── Task 19: LServe engine args extension (depends: 3, 18) [unspecified-high]
├── Task 20: Kernel unit tests (depends: 6, 7) [unspecified-high]
├── Task 21: Quantization unit tests (depends: 8) [unspecified-high]
├── Task 22: Attention backend unit tests (depends: 15) [unspecified-high]
├── Task 23: KV cache unit tests (depends: 9, 10) [unspecified-high]
├── Task 24: Model integration tests (depends: 16, 17, 19) [deep]
├── Task 25: End-to-end SLURM test scripts (depends: 19) [unspecified-high]
└── Task 26: Pre-commit / lint compliance (depends: all) [quick]

Wave FINAL (After ALL tasks — 4 parallel reviews, then user okay):
├── Task F1: Plan compliance audit (oracle)
├── Task F2: Code quality review (unspecified-high)
├── Task F3: Real manual QA (unspecified-high)
└── Task F4: Scope fidelity check (deep)
-> Present results -> Get explicit user okay

Critical Path: Task 1 → Task 6 → Task 12 → Task 15 → Task 16 → Task 19 → Task 24 → F1-F4 → user okay
Parallel Speedup: ~65% faster than sequential
Max Concurrent: 6 (Wave 2)
```

### Dependency Matrix

| Task | Blocked By | Blocks |
|------|-----------|--------|
| 1 | — | 6 |
| 2 | — | 6, 7 |
| 3 | — | 9, 11, 19 |
| 4 | — | 8 |
| 5 | — | 8 |
| 6 | 1, 2 | 12, 13, 14, 20 |
| 7 | 2 | 12, 13, 14, 20 |
| 8 | 4, 5 | 16, 17, 21 |
| 9 | 3 | 10, 23 |
| 10 | 9 | 23 |
| 11 | 3 | 12, 13 |
| 12 | 6, 7, 11 | 15 |
| 13 | 6, 7, 11 | 15 |
| 14 | 6, 7 | 15 |
| 15 | 12, 13, 14 | 16, 17, 22 |
| 16 | 8, 15 | 18, 24 |
| 17 | 8, 15 | 18, 24 |
| 18 | 16, 17 | 19 |
| 19 | 3, 18 | 24, 25 |
| 20 | 6, 7 | — |
| 21 | 8 | — |
| 22 | 15 | — |
| 23 | 9, 10 | — |
| 24 | 16, 17, 19 | — |
| 25 | 19 | — |
| 26 | all | — |

### Agent Dispatch Summary

- **Wave 1**: **5 tasks** — T1 → `quick`, T2 → `quick`, T3 → `quick`, T4 → `quick`, T5 → `quick`
- **Wave 2**: **6 tasks** — T6 → `unspecified-high`, T7 → `unspecified-high`, T8 → `deep`, T9 → `deep`, T10 → `deep`, T11 → `deep`
- **Wave 3**: **7 tasks** — T12 → `deep`, T13 → `deep`, T14 → `unspecified-high`, T15 → `deep`, T16 → `deep`, T17 → `deep`, T18 → `quick`
- **Wave 4**: **8 tasks** — T19 → `unspecified-high`, T20 → `unspecified-high`, T21 → `unspecified-high`, T22 → `unspecified-high`, T23 → `unspecified-high`, T24 → `deep`, T25 → `unspecified-high`, T26 → `quick`
- **FINAL**: **4 tasks** — F1 → `oracle`, F2 → `unspecified-high`, F3 → `unspecified-high`, F4 → `deep`

---

## TODOs

- [ ] 1. Torch Version Compatibility Check

  **What to do**:
  - Check vLLM's pinned torch version in `pyproject.toml` or `requirements/`
  - Check OmniServe's pinned torch version (`torch==2.2.0` in `Lserve/omniserve/kernels/setup.py`)
  - Identify C++ ABI differences between torch versions that would affect kernel compilation
  - Document which kernel source files use torch C++ API features that changed between versions
  - Create a compatibility report: which kernels compile clean, which need patches, what patches are needed
  - If incompatible: document exact changes needed (e.g., API renames, removed functions, changed signatures)

  **Must NOT do**:
  - Do NOT actually modify any kernel source files (that's Task 6)
  - Do NOT attempt to compile kernels on the jump server (no GPU)

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: This is a research/analysis task — reading files, comparing versions, documenting findings
  - **Skills**: []
  - **Skills Evaluated but Omitted**:
    - `slurm-submit`: Not needed — no compilation on cluster yet

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 2, 3, 4, 5)
  - **Blocks**: Task 6 (kernel copy needs compat info)
  - **Blocked By**: None (can start immediately)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/kernels/setup.py` — OmniServe's kernel build configuration, lists all extensions and their CUDA sources, shows compile flags and CUDA architecture targets
  - `Lserve/omniserve/pyproject.toml` — OmniServe's torch version pin (`torch==2.2.0` at line 17) — the authoritative source for the required torch version
  - `Lserve/omniserve/kernels/csrc/` — All CUDA source files that use torch C++ API (`torch/extension.h`, `torch::Tensor`, `pybind11`)

  **API/Type References**:
  - `pyproject.toml` or `requirements/*.txt` — vLLM's torch version pin
  - PyTorch C++ API changelog between 2.2.0 and vLLM's version — key breaking changes

  **External References**:
  - PyTorch release notes: https://github.com/pytorch/pytorch/releases — C++ API changes between versions

  **WHY Each Reference Matters**:
  - `setup.py` tells you exactly which extensions are compiled and their source files — the scope of what needs compatibility
  - `csrc/` contains the actual C++ code using torch APIs — you need to grep for potentially-breaking API calls
  - vLLM's torch pin tells you the target version to compile against

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: Compatibility report generated
    Tool: Bash
    Preconditions: Both codebases accessible at /home/jmiad/vllm/ and /home/jmiad/vllm/Lserve/
    Steps:
      1. Read vLLM torch version from pyproject.toml/requirements
      2. Read OmniServe torch version from kernels/setup.py
      3. Search all .h/.cpp/.cu files in kernels/csrc/ for torch C++ API calls
      4. Cross-reference with PyTorch C++ API changelog
      5. Write compatibility report to .sisyphus/evidence/task-1-torch-compat.md
    Expected Result: Report exists at .sisyphus/evidence/task-1-torch-compat.md with: (a) version delta, (b) list of affected API calls, (c) required patches per file
    Failure Indicators: Report is empty or missing version comparison
    Evidence: .sisyphus/evidence/task-1-torch-compat.md
  ```

  **Commit**: NO (research output only, saved as evidence)

- [ ] 2. lserve-kernels Package Scaffolding

  **What to do**:
  - Create `lserve-kernels/` directory at repository root level
  - Create `lserve-kernels/pyproject.toml` with build system config (setuptools + torch.utils.cpp_extension)
  - Create `lserve-kernels/setup.py` based on OmniServe's `kernels/setup.py` but with namespace `lserve_kernels` instead of `omniserve_backend`
  - Create `lserve-kernels/lserve_kernels/__init__.py` with lazy imports for all 13 CUDA extension modules
  - List all 13 extensions (matching OmniServe's `kernels/setup.py` exactly):
    - `qgemm_w4a8_per_chn`, `qgemm_w4a8_per_group`, `qgemm_w8a8` (3 GEMM extensions)
    - `fused_attention_fine_grained_dense`, `fused_attention_fine_grained_sparse` (2 fine-grained attention)
    - `fused_attention_per_tensor_dense`, `fused_attention_per_tensor_sparse` (2 per-tensor attention)
    - `fused_attention_pure_dense` (1 dense-only attention)
    - `fused_attention_ctx_pool` (context pooling), `fused_attention_selector` (KV page selector)
    - `fused_kernels` (fused misc ops), `layernorm_ops` (separate extension), `activation_ops` (separate extension)
  - Set CUDA architectures: sm_80, sm_86, sm_87, sm_89, sm_90 (minimum sm_80, same as OmniServe)
  - Apply any torch version compatibility patches identified in Task 1

  **Must NOT do**:
  - Do NOT copy kernel source files yet (that's Task 6)
  - Do NOT modify OmniServe's original setup.py
  - Do NOT add vLLM as a dependency of lserve-kernels

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Creating standard Python package scaffolding files — well-defined, small scope
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 3, 4, 5)
  - **Blocks**: Tasks 6, 7 (need package structure before copying sources/writing wrappers)
  - **Blocked By**: None (can start immediately, but Task 1 results may require setup.py adjustments)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/kernels/setup.py` — OmniServe's kernel build configuration. Copy the extension list, CUDA flags, and architecture settings. Rename `omniserve_backend` → `lserve_kernels` in all module names.
  - `Lserve/omniserve/kernels/setup.py` — Shows the compiled extension module names under `omniserve_backend` namespace. The `__init__.py` should lazily import each compiled extension (e.g., `from lserve_kernels import qgemm_w4a8_per_chn`) with try/except for graceful fallback when not compiled.

  **API/Type References**:
  - `torch.utils.cpp_extension.CUDAExtension` — PyTorch's CUDA extension build API
  - `setuptools.setup()` — Package configuration

  **WHY Each Reference Matters**:
  - OmniServe's setup.py has the exact list of extensions, source files, and compile flags — you're creating a 1:1 translation
  - The `__init__.py` shows the import pattern for compiled extensions

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: Package structure is valid Python package
    Tool: Bash
    Preconditions: lserve-kernels/ directory created
    Steps:
      1. Verify lserve-kernels/pyproject.toml exists and is valid TOML
      2. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "import tomllib; tomllib.load(open('lserve-kernels/pyproject.toml', 'rb'))"
      3. Verify lserve-kernels/setup.py exists and contains all 13 extension names
      4. grep -c "CUDAExtension" lserve-kernels/setup.py — expect 13
      5. Verify lserve-kernels/lserve_kernels/__init__.py exists
    Expected Result: All 3 files exist, TOML parses cleanly, setup.py defines 13 CUDAExtension entries under lserve_kernels namespace
    Failure Indicators: Missing files, TOML parse error, wrong namespace (omniserve_backend instead of lserve_kernels)
    Evidence: .sisyphus/evidence/task-2-package-structure.txt

  Scenario: No references to omniserve_backend in package
    Tool: Bash
    Preconditions: lserve-kernels/ directory created
    Steps:
      1. grep -r "omniserve_backend" lserve-kernels/ — expect 0 matches
      2. grep -r "lserve_kernels" lserve-kernels/setup.py — expect multiple matches
    Expected Result: Zero occurrences of "omniserve_backend", multiple of "lserve_kernels"
    Failure Indicators: Any remaining "omniserve_backend" reference
    Evidence: .sisyphus/evidence/task-2-namespace-check.txt
  ```

  **Commit**: YES (groups with Task 6, 7)
  - Message: `[lserve] phase1: scaffold lserve-kernels package`
  - Files: `lserve-kernels/pyproject.toml`, `lserve-kernels/setup.py`, `lserve-kernels/lserve_kernels/__init__.py`
  - Pre-commit: `pre-commit run --files lserve-kernels/**`

- [ ] 3. SpAttnConfig Module (Head Classification from TSV)

  **What to do**:
  - Create `vllm/lserve/` package directory with `__init__.py`
  - Create `vllm/lserve/attn_config.py` containing:
    - `SpAttnConfig` dataclass: loads `full_attention_heads.tsv` → `full_attention_heads` tensor [num_layers, num_kv_heads] (1=retrieval, 0=streaming)
    - `CtxAttnConfig`: prefill attention config (sparse_context_mode: dense/token_sparse/block_sparse)
    - `DecAttnConfig`: decode attention config (sparse_decode_mode: dense/sparse/pure_dense, kv_quant_granularity: fine_grained/per_tensor)
    - Helper methods: `get_retrieval_head_count(layer_idx)`, `get_streaming_head_count(layer_idx)`, `is_retrieval_head(layer_idx, head_idx)`
  - Port from `Lserve/omniserve/omniserve/attn_config.py` — adapt to standalone module (no OmniServe engine dependencies)
  - TSV format: tab-separated, one row per layer, each row has num_kv_heads values (0 or 1)

  **Must NOT do**:
  - Do NOT add engine/scheduler dependencies — this is a standalone config module
  - Do NOT implement dynamic sparsity tuning — static TSV only

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Single file creation, well-defined data structure, clear reference implementation
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 2, 4, 5)
  - **Blocks**: Tasks 9, 11, 19 (KV cache spec, attention metadata, engine args all need head classification)
  - **Blocked By**: None (can start immediately)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/omniserve/attn_config.py` — Source implementation. Port `SpAttnConfig`, `CtxAttnConfig`, `DecAttnConfig` classes. Key: `full_attention_heads` tensor construction from TSV, `get_streaming_kv_heads_nums()`, `get_retrieval_kv_heads_nums()`

  **API/Type References**:
  - `Lserve/omniserve/omniserve/config.py:ModelConfig` — Shows how `full_attention_heads_file` path is passed and resolved
  - `Lserve/omniserve/omniserve/engine/arg_utils.py` — Shows CLI arg names: `--sparse-context-mode`, `--sparse-decode-mode`, `--full-attention-heads-file`, `--static-sparsity`, `--dynamic-sparse-token-budget`

  **WHY Each Reference Matters**:
  - `attn_config.py` is the exact file being ported — adapt its logic but remove OmniServe engine dependencies
  - `config.py` and `arg_utils.py` show how the config is constructed and what parameters exist — needed to preserve API compatibility

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: SpAttnConfig loads TSV and classifies heads correctly
    Tool: Bash
    Preconditions: vllm/lserve/attn_config.py exists
    Steps:
      1. Create a test TSV file with known values (e.g., 2 layers, 4 heads: "1\t0\t1\t0\n0\t1\t0\t1")
      2. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.lserve.attn_config import SpAttnConfig; cfg = SpAttnConfig.from_tsv('/tmp/test_heads.tsv', num_layers=2, num_kv_heads=4); print(cfg.full_attention_heads); assert cfg.get_retrieval_head_count(0) == 2; assert cfg.get_streaming_head_count(0) == 2; print('OK')"
    Expected Result: Prints tensor and "OK" — 2 retrieval + 2 streaming heads per layer
    Failure Indicators: ImportError, assertion failure, wrong head counts
    Evidence: .sisyphus/evidence/task-3-spattn-config.txt

  Scenario: Missing TSV file raises clear error
    Tool: Bash
    Preconditions: vllm/lserve/attn_config.py exists
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.lserve.attn_config import SpAttnConfig; SpAttnConfig.from_tsv('/nonexistent/path.tsv', 2, 4)"
    Expected Result: Raises FileNotFoundError with descriptive message mentioning the TSV path
    Failure Indicators: Generic error, silent failure, or wrong exception type
    Evidence: .sisyphus/evidence/task-3-spattn-missing-tsv.txt
  ```

  **Commit**: YES
  - Message: `[lserve] phase2: add SpAttnConfig and head classification`
  - Files: `vllm/lserve/__init__.py`, `vllm/lserve/attn_config.py`
  - Pre-commit: `pre-commit run --files vllm/lserve/__init__.py vllm/lserve/attn_config.py`

- [ ] 4. QServe Quantization Config Registration

  **What to do**:
  - Create `vllm/model_executor/layers/quantization/qserve.py` with:
    - `QServeConfig(QuantizationConfig)` class with `@register_quantization_config("qserve")` decorator
    - Class attributes: `quant_type` (w4a8), `group_size` (128 for per-group, None for per-channel), `kv_cache_dtype` (int4/int8)
    - `get_name()` → `"qserve"`
    - `get_supported_act_dtypes()` → `[torch.float16, torch.bfloat16]`
    - `get_min_capability()` → `80` (sm_80 minimum, matching OmniServe)
    - `get_quant_method(layer, prefix)` → returns `QServeLinearMethod` for linear layers
    - `@classmethod from_config(cls, config)` — reads quantization config from model's `config.json`
    - `get_config_filenames()` → list of config files to check
  - Skeleton for `QServeLinearMethod(LinearMethodBase)` — `create_weights`, `apply`, `process_weights_after_loading` (implementation in Task 8)

  **Must NOT do**:
  - Do NOT implement the full LinearMethod logic yet (Task 8 handles that)
  - Do NOT modify existing quantization files or `__init__.py` (use `@register_quantization_config` decorator which auto-registers)
  - Do NOT modify any existing quantization methods

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Single file creation following established pattern, mostly boilerplate registration
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 2, 3, 5)
  - **Blocks**: Task 8 (full LinearMethod implementation needs the config skeleton)
  - **Blocked By**: None (can start immediately)

  **References**:

  **Pattern References**:
  - `vllm/model_executor/layers/quantization/awq.py` — Follow this EXACTLY for registration pattern. Key: `@register_quantization_config("awq")`, class structure, `from_config()`, `get_quant_method()`. AWQ also uses packed INT4 weights, making it the closest analog.
  - `vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe.py` — Shows how W4A8 is handled in existing code (`CompressedTensorsW4A8Int`) — understand what already exists to avoid duplication

  **API/Type References**:
  - `vllm/model_executor/layers/quantization/base_config.py` — `QuantizationConfig` ABC and `QuantizeMethodBase` ABC — the interfaces to implement
  - `vllm/model_executor/layers/quantization/__init__.py` — `QuantizationMethods` Literal type and `register_quantization_config` decorator — how registration works

  **WHY Each Reference Matters**:
  - AWQ is the template — follow its structure for QServe. Both use packed INT4, making AWQ the closest existing pattern
  - `base_config.py` defines the ABC contract — all required methods listed there
  - `__init__.py` shows the registration mechanism — `@register_quantization_config("qserve")` is all you need

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: QServe registered in quantization methods
    Tool: Bash
    Preconditions: vllm/model_executor/layers/quantization/qserve.py exists
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.model_executor.layers.quantization.qserve import QServeConfig; print(QServeConfig.get_name())"
      2. Verify output is "qserve"
    Expected Result: Prints "qserve"
    Failure Indicators: ImportError, wrong name
    Evidence: .sisyphus/evidence/task-4-qserve-registration.txt

  Scenario: QServe config has correct capabilities
    Tool: Bash
    Preconditions: QServe config file exists
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.model_executor.layers.quantization.qserve import QServeConfig; c = QServeConfig(group_size=128); print(c.get_min_capability()); print(c.get_supported_act_dtypes())"
    Expected Result: Prints 80 and list containing torch.float16 and torch.bfloat16
    Failure Indicators: Wrong capability number, missing dtypes
    Evidence: .sisyphus/evidence/task-4-qserve-capabilities.txt
  ```

  **Commit**: YES
  - Message: `[lserve] phase2: add QServe quantization config skeleton`
  - Files: `vllm/model_executor/layers/quantization/qserve.py`
  - Pre-commit: `pre-commit run --files vllm/model_executor/layers/quantization/qserve.py`

- [ ] 5. Explore QServe Checkpoint Format

  **What to do**:
  - Inspect OmniServe's weight loading code to document the exact QServe checkpoint format:
    - Weight key names: `qweight`, `s1_scales`, `s1_szeros` (per-channel), `s2_scales`, `s2_zeros` (per-group g128)
    - Tensor shapes and dtypes for each weight component
    - How INT4 weights are packed into INT8 tensors (2 INT4 values per INT8 byte)
    - Whether `quantize_config.json` or `config.json` indicates QServe format
  - Document the weight layout for both per-channel and per-group variants
  - Document how tensor parallelism affects weight sharding (packed INT4 must shard correctly)
  - Check for any real QServe checkpoint files in the Lserve directory or references to HuggingFace model hubs
  - Create a checkpoint format specification document

  **Must NOT do**:
  - Do NOT create actual checkpoint files
  - Do NOT modify any existing code

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Pure research/documentation task — reading code, documenting findings
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 2, 3, 4)
  - **Blocks**: Task 8 (weight loading needs format knowledge)
  - **Blocked By**: None (can start immediately)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/omniserve/modeling/layers/quantized_linear/w4a8_linear.py` — `W4A8OF16LinearDynamicInputScale` class. Shows exact weight parameter names (`qweight`, `s1_scales`, `s1_szeros`, `s2_scales`, `s2_zeros`), their dtypes, shapes, and how they're used in forward pass
  - `Lserve/omniserve/omniserve/modeling/models/llama_w4a8_unpad.py` — Shows how quantized model loads weights and initializes layers

  **API/Type References**:
  - `Lserve/omniserve/omniserve/modeling/layers/quantized_linear/` — All linear layer variants (w4a8, w8a8) to understand the weight format family

  **WHY Each Reference Matters**:
  - `w4a8_linear.py` is THE source of truth for QServe weight format — exact parameter names, shapes, dtypes, packing scheme
  - The model file shows the end-to-end weight loading flow and any transformations applied during loading

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: Checkpoint format documented
    Tool: Bash
    Preconditions: Research completed
    Steps:
      1. Verify .sisyphus/evidence/task-5-checkpoint-format.md exists
      2. Check it contains: weight key names, tensor shapes, dtypes, packing scheme, TP sharding rules
    Expected Result: Document exists with all 5 sections populated
    Failure Indicators: Missing sections, placeholder content
    Evidence: .sisyphus/evidence/task-5-checkpoint-format.md
  ```

  **Commit**: NO (research output only, saved as evidence)

- [ ] 6. Copy CUDA Kernel Sources + Namespace Rename

  **What to do**:
  - Copy ALL kernel source files from `Lserve/omniserve/kernels/csrc/` → `lserve-kernels/csrc/`
  - Directory structure to copy (must match actual OmniServe layout exactly):
    - `csrc/qgemm/w4a8_per_chn/` — W4A8 per-channel GEMM kernel
    - `csrc/qgemm/w4a8_per_group/` — W4A8 per-group GEMM kernel
    - `csrc/qgemm/w8a8/` — W8A8 GEMM kernel
    - `csrc/fused_attention/common/` — Shared input_metadata_helper (used by all attention extensions)
    - `csrc/fused_attention/fused_attention_fine_grained/dense_attention/` — Fine-grained KV quant dense decode attention
    - `csrc/fused_attention/fused_attention_fine_grained/sparse_attention/` — Fine-grained KV quant sparse decode attention
    - `csrc/fused_attention/fused_attention_fine_grained/fine_grained_common/` — Shared update_kv_cache for fine-grained
    - `csrc/fused_attention/fused_attention_per_tensor/dense_attention/` — Per-tensor KV quant dense decode attention
    - `csrc/fused_attention/fused_attention_per_tensor/sparse_attention/` — Per-tensor KV quant sparse decode attention
    - `csrc/fused_attention/fused_attention_per_tensor/per_tensor_common/` — Shared update_kv_cache for per-tensor
    - `csrc/fused_attention/fused_attention_pure_dense/` — Dense decode attention (no sparsity, no quantized KV)
    - `csrc/fused_attention/sparse_utils/ContextPool/` — Context attention pooling kernel
    - `csrc/fused_attention/sparse_utils/KVPageSelector/` — Dynamic KV page selection kernel
    - `csrc/fused.cpp`, `csrc/fused_kernels.cu` — Fused misc kernels (top-level files, not in subdirectory)
    - `csrc/layernorm.cpp`, `csrc/layernorm_kernels.cu` — LayerNorm kernels (separate extension, NOT part of fused_kernels)
    - `csrc/activation.cpp`, `csrc/activation_kernels.cu` — Activation kernels (separate extension, NOT part of fused_kernels)
    - `csrc/dispatch_utils.h`, `csrc/reduction_utils.cuh`, `csrc/utils.cuh` — Shared headers
  - Rename all `omniserve_backend` references → `lserve_kernels` in binding .cpp files (4 pybind.cpp in qgemm/ and ContextPool/, 5 fused_attention.cpp, fused_kv_page_selector.cpp, fused.cpp, layernorm.cpp, activation.cpp)
  - Apply any torch version compatibility patches identified in Task 1
  - Update `lserve-kernels/setup.py` source paths to point to new locations
  - Do NOT modify kernel logic — only namespace and compatibility fixes

  **Must NOT do**:
  - Do NOT optimize or refactor kernel code
  - Do NOT remove any kernel functionality
  - Do NOT change CUDA launch parameters or algorithm logic
  - Do NOT modify the original files in Lserve/omniserve/

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Large file copy operation with careful namespace rename across 40+ files, needs attention to detail
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 7, 8, 9, 10, 11)
  - **Blocks**: Tasks 12, 13, 14, 20 (attention + kernel tests need compiled kernels)
  - **Blocked By**: Tasks 1 (torch compat check), 2 (package scaffolding)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/kernels/csrc/` — Complete source tree to copy. Each subdirectory has: CUDA kernels (.cu), headers (.h/.cuh), pybind bindings (pybind.cpp)
  - `Lserve/omniserve/kernels/setup.py` — Shows exact source file lists per extension and compile flags

  **API/Type References**:
  - `.sisyphus/evidence/task-1-torch-compat.md` — Torch compatibility report from Task 1, lists required patches

  **WHY Each Reference Matters**:
  - `csrc/` is the source tree being copied — need to understand structure to preserve it correctly
  - Task 1's compat report tells you which files need API patches during the copy

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: All kernel sources copied with correct namespace
    Tool: Bash
    Preconditions: lserve-kernels/csrc/ populated
    Steps:
      1. Verify key directories exist: lserve-kernels/csrc/qgemm/ (3 subdirs), lserve-kernels/csrc/fused_attention/ (5 subdirs including common/), and top-level files (fused.cpp, layernorm.cpp, activation.cpp)
      2. Count CUDAExtension definitions in lserve-kernels/setup.py — expect 13
      3. grep -r "omniserve_backend" lserve-kernels/ — expect 0 matches
      4. grep -r "lserve_kernels" lserve-kernels/csrc/qgemm/*/pybind.cpp lserve-kernels/csrc/fused_attention/sparse_utils/ContextPool/pybind.cpp — expect matches in all 4 pybind.cpp files
      5. grep -r "lserve_kernels" lserve-kernels/csrc/fused_attention/*/fused_attention.cpp lserve-kernels/csrc/fused_attention/fused_attention_*/*/fused_attention.cpp lserve-kernels/csrc/fused_attention/sparse_utils/KVPageSelector/fused_kv_page_selector.cpp lserve-kernels/csrc/fused.cpp lserve-kernels/csrc/layernorm.cpp lserve-kernels/csrc/activation.cpp — expect matches in binding .cpp files
    Expected Result: 13 extensions defined, zero omniserve_backend references, lserve_kernels in all binding .cpp files (4 pybind.cpp + 5 fused_attention.cpp + fused_kv_page_selector.cpp + fused.cpp + layernorm.cpp + activation.cpp)
    Failure Indicators: Missing directories, remaining old namespace, wrong pybind module names
    Evidence: .sisyphus/evidence/task-6-kernel-copy.txt

  Scenario: Source files are unmodified (except namespace)
    Tool: Bash
    Preconditions: Kernel sources copied
    Steps:
      1. For each .cu and .h file, diff against original (excluding pybind.cpp and files with compat patches)
      2. Verify diff output shows ONLY namespace changes or Task 1 compat patches
    Expected Result: Only expected changes (namespace rename, torch compat patches)
    Failure Indicators: Unexpected logic changes, missing files
    Evidence: .sisyphus/evidence/task-6-kernel-diff.txt
  ```

  **Commit**: YES (groups with Tasks 2, 7)
  - Message: `[lserve] phase1: copy kernel sources with namespace rename`
  - Files: `lserve-kernels/csrc/**`
  - Pre-commit: N/A (C++ files, pre-commit may not check these)

- [ ] 7. Python Wrapper Modules for lserve-kernels

  **What to do**:
  - Create Python wrapper modules in `lserve-kernels/lserve_kernels/` that provide clean Python APIs for each kernel:
    - `qgemm.py` — Wrappers for w4a8_per_chn, w4a8_per_group, w8a8 GEMM operations
    - `attention.py` — Wrappers for all 5+1 fused attention variants (fine_grained, per_tensor, pure_dense, sparse_fine_grained, sparse_per_tensor, kv_page_selector)
    - `context.py` — Wrappers for context_pool operations
    - `fused_ops.py` — Wrappers for activation, layernorm, and other fused kernels
  - Each wrapper should: import the compiled extension, define typed Python functions with docstrings, handle import errors gracefully (ImportError with helpful message about compilation)
  - Port wrapper logic from OmniServe's Python layer files that call into `omniserve_backend.*`
  - Update `__init__.py` to re-export all wrapper functions

  **Must NOT do**:
  - Do NOT add vLLM-specific imports — keep lserve-kernels independent
  - Do NOT add computation logic in Python — these are thin wrappers around CUDA

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Multiple wrapper files to create, need to trace through OmniServe's Python call sites to understand function signatures
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 6, 8, 9, 10, 11)
  - **Blocks**: Tasks 12, 13, 14, 20 (attention backend + tests need Python wrappers)
  - **Blocked By**: Task 2 (package scaffolding)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/omniserve/modeling/layers/decoding_attention.py` — Shows how OmniServe calls `omniserve_backend.fused_attention_*` — extract function signatures and argument patterns for each of the 6 decode attention variants
  - `Lserve/omniserve/omniserve/modeling/layers/ctx_attn/ctx_attn_func.py` — Shows context attention kernel calls — extract function signatures
  - `Lserve/omniserve/omniserve/modeling/layers/ctx_update_kv.py` — Shows fused RoPE+KV update calls and KV page selector calls
  - `Lserve/omniserve/omniserve/modeling/layers/quantized_linear/w4a8_linear.py` — Shows GEMM kernel calls with exact argument order

  **API/Type References**:
  - `Lserve/omniserve/kernels/csrc/qgemm/*/pybind.cpp` and `csrc/fused_attention/sparse_utils/ContextPool/pybind.cpp` — These 4 pybind.cpp files define exact C++ function signatures for qgemm and ContextPool extensions. Other extensions use `fused_attention.cpp` or similar as their binding files. Together these are the authoritative API definitions.

  **WHY Each Reference Matters**:
  - The modeling layer files show HOW kernels are called in practice — argument order, dtype expectations, shape conventions
  - pybind.cpp files (4 total: 3 qgemm + 1 ContextPool) and fused_attention.cpp files (5 attention variants) define the EXACT function signatures — the authoritative source for wrapper function parameters

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: All wrapper modules importable (without compiled kernels)
    Tool: Bash
    Preconditions: Python wrapper files created in lserve-kernels/lserve_kernels/
    Steps:
      1. PYTHONPATH=lserve-kernels:$PYTHONPATH /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from lserve_kernels import qgemm, attention, context, fused_ops; print('imports OK')"
      2. Should fail with ImportError about missing compiled extensions, NOT syntax/import errors for the .py modules themselves
    Expected Result: ImportError mentioning compiled extensions (not ImportError about missing .py files or ModuleNotFoundError for lserve_kernels)
    Failure Indicators: ModuleNotFoundError for .py files, SyntaxError, AttributeError
    Evidence: .sisyphus/evidence/task-7-wrapper-imports.txt

  Scenario: Wrapper functions have docstrings and type hints
    Tool: Bash
    Preconditions: Python wrapper files created
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "import ast; tree = ast.parse(open('lserve-kernels/lserve_kernels/qgemm.py').read()); funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]; assert all(ast.get_docstring(f) for f in funcs), 'Missing docstrings'; print(f'{len(funcs)} functions, all with docstrings')"
    Expected Result: All functions have docstrings
    Failure Indicators: AssertionError about missing docstrings
    Evidence: .sisyphus/evidence/task-7-wrapper-quality.txt
  ```

  **Commit**: YES (groups with Tasks 2, 6)
  - Message: `[lserve] phase1: add Python wrapper modules for kernels`
  - Files: `lserve-kernels/lserve_kernels/*.py`
  - Pre-commit: `pre-commit run --files lserve-kernels/lserve_kernels/*.py`

- [ ] 8. QServe W4A8 LinearMethod Implementation

  **What to do**:
  - Complete `QServeLinearMethod(LinearMethodBase)` in `vllm/model_executor/layers/quantization/qserve.py`:
    - `create_weights(layer, input_size_per_partition, output_partition_sizes, ...)`:
      - Create `qweight` as `PackedvLLMParameter` (INT4 packed into INT8, pack_factor=2)
      - Create `s1_scales` (FP16, per-channel: shape [output_size, 1])
      - Create `s1_szeros` (FP16, per-channel: shape [output_size, 1])
      - For per-group: create `s2_scales`, `s2_zeros` as `GroupQuantScaleParameter` (shape [output_size, input_size // group_size])
      - Set `weight_loader` on each parameter for checkpoint loading
    - `apply(layer, x, bias)`:
      - Call `lserve_kernels.qgemm.w4a8_per_chn_gemm()` or `w4a8_per_group_gemm()` based on config
      - Handle INT8 activation quantization (dynamic per-token scale)
    - `process_weights_after_loading(layer)`:
      - Repack weights if needed for kernel-expected layout
      - Validate tensor shapes and dtypes
  - Support `QKVParallelLinear` (shard_id="q"/"k"/"v") and `MergedColumnParallelLinear` weight loading
  - Use checkpoint format documented in Task 5

  **Must NOT do**:
  - Do NOT import directly from `omniserve_backend` — use `lserve_kernels` wrappers
  - Do NOT modify existing quantization methods
  - Do NOT add W8A8 support (focus on W4A8 only for now)

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Complex quantization math, packed weight handling, tensor parallelism interaction — requires careful attention to correctness
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 6, 7, 9, 10, 11)
  - **Blocks**: Tasks 16, 17, 21 (model definitions + quant tests need this)
  - **Blocked By**: Tasks 4 (config skeleton), 5 (checkpoint format)

  **References**:

  **Pattern References**:
  - `vllm/model_executor/layers/quantization/awq.py:AWQLinearMethod` — Follow this for `create_weights()` structure. Key patterns: `PackedvLLMParameter` for packed INT4, `ChannelQuantScaleParameter`/`GroupQuantScaleParameter` for scales, `weight_loader` setup for QKV/merged columns
  - `Lserve/omniserve/omniserve/modeling/layers/quantized_linear/w4a8_linear.py` — Source implementation. `W4A8OF16LinearDynamicInputScale.__init__()` shows exact weight parameter construction. `forward()` shows kernel call pattern.

  **API/Type References**:
  - `vllm/model_executor/parameter.py` — `PackedvLLMParameter`, `GroupQuantScaleParameter`, `ChannelQuantScaleParameter` — the vLLM parameter types to use
  - `vllm/model_executor/layers/quantization/base_config.py:QuantizeMethodBase` — ABC interface contract
  - `.sisyphus/evidence/task-5-checkpoint-format.md` — Checkpoint format specification from Task 5

  **External References**:
  - QServe paper: W4A8KV4 quantization scheme details — dual-scale (per-channel + per-group) for zero-point handling

  **WHY Each Reference Matters**:
  - AWQ's LinearMethod is the implementation template — follow its weight creation and loading patterns
  - OmniServe's w4a8_linear.py has the EXACT weight shapes, dtypes, and kernel call arguments — this is the source of truth for numerical correctness
  - vLLM parameter utils provide the standard packed/quantized parameter types — MUST use these, not raw tensors

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: QServe LinearMethod creates correct weight parameters
    Tool: Bash
    Preconditions: qserve.py fully implemented
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.model_executor.layers.quantization.qserve import QServeConfig, QServeLinearMethod
         cfg = QServeConfig(group_size=128)
         # Directly instantiate QServeLinearMethod (like AWQ pattern — get_quant_method needs a real LinearBase layer)
         method = QServeLinearMethod(cfg)
         assert hasattr(method, 'create_weights'), 'Missing create_weights method'
         assert hasattr(method, 'apply'), 'Missing apply method'
         print(f'QServeLinearMethod instantiated, group_size={cfg.group_size}')
         print('LinearMethod creation OK')
         "
    Expected Result: Prints "LinearMethod creation OK"
    Failure Indicators: ImportError, TypeError, AssertionError
    Evidence: .sisyphus/evidence/task-8-linear-method.txt

  Scenario: Weight parameter names match checkpoint format
    Tool: Bash
    Preconditions: qserve.py implemented
    Steps:
      1. Verify create_weights produces parameters named: qweight, s1_scales, s1_szeros (and s2_scales, s2_zeros for per-group)
      2. Check parameter types are PackedvLLMParameter / GroupQuantScaleParameter
    Expected Result: All parameter names and types match specification
    Failure Indicators: Wrong parameter names, wrong types
    Evidence: .sisyphus/evidence/task-8-weight-params.txt
  ```

  **Commit**: YES
  - Message: `[lserve] phase2: implement QServe W4A8 LinearMethod`
  - Files: `vllm/model_executor/layers/quantization/qserve.py`
  - Pre-commit: `pre-commit run --files vllm/model_executor/layers/quantization/qserve.py`

- [ ] 9. LServe KVCacheSpec (INT4/INT8 Layout)

  **What to do**:
  - Create `vllm/v1/core/lserve_kv_cache.py` with:
    - `LServeKVCacheSpec(KVCacheSpec)` subclass:
      - Support INT4 and INT8 KV cache dtypes
      - Override `page_size_bytes` calculation:
        - Base: `block_size * num_heads * head_dim * dtype_size` (×2 for K+V)
        - For INT4: `elements // 2` (pack 2 values per byte)
        - Per-block statistics: `+ block_size * num_heads * 4` (scales/zeros per block)
        - Min/max statistics: `+ minmax_stats_bytes` (for dynamic page selection)
      - Store `kv_quant_granularity` (fine_grained or per_tensor)
      - Block size default 64 (configurable, matching OmniServe)
    - Helper: `compute_kv_block_bytes(block_size, num_heads, head_dim, kv_dtype, kv_quant_granularity)` — exact byte calculation matching OmniServe's `BaseCacheEngine._get_kv_element_bytes()`
  - Port calculation logic from `Lserve/omniserve/omniserve/worker/cache_engine.py:BaseCacheEngine`

  **Must NOT do**:
  - Do NOT modify vLLM's existing `KVCacheSpec` or `FullAttentionSpec`
  - Do NOT generalize INT4/INT8 for non-LServe backends
  - Do NOT touch block allocation logic (that's Task 10)

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Memory layout math must be exact — wrong byte calculation = wrong num_gpu_blocks = OOM or underutilization
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 6, 7, 8, 10, 11)
  - **Blocks**: Tasks 10, 23 (dual block table + KV cache tests)
  - **Blocked By**: Task 3 (SpAttnConfig for head counts)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/omniserve/worker/cache_engine.py:BaseCacheEngine` — Source implementation. Key methods: `_get_kv_element_bytes()`, `_get_block_size()`, `_allocate_kv_cache()`. Shows exact per-block byte calculation including INT4 packing and min/max stats overhead.
  - `vllm/v1/kv_cache_interface.py:KVCacheSpec` — vLLM's extensible KV cache spec interface. Subclass this. Key properties: `page_size_bytes`, `max_memory_usage_bytes`, `dtype`

  **API/Type References**:
  - `vllm/v1/kv_cache_interface.py:FullAttentionSpec` — Reference implementation of `KVCacheSpec` for standard FP16/BF16 attention — follow this structure
  - `Lserve/omniserve/omniserve/config.py:CacheConfig` — OmniServe's cache config showing INT4/INT8 dtype handling, block_size, num_gpu_blocks calculation

  **WHY Each Reference Matters**:
  - OmniServe's cache_engine.py has the EXACT byte calculation — must match precisely for correct memory profiling
  - vLLM's KVCacheSpec is the ABC to subclass — understand required properties and methods
  - FullAttentionSpec shows how a concrete spec is implemented in vLLM — follow its pattern

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: INT4 KV cache byte calculation matches OmniServe
    Tool: Bash
    Preconditions: lserve_kv_cache.py exists
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.v1.core.lserve_kv_cache import LServeKVCacheSpec
         # block_size=64, num_heads=32, head_dim=128, INT4
         spec = LServeKVCacheSpec(block_size=64, num_kv_heads=32, head_dim=128, kv_dtype='int4', kv_quant_granularity='fine_grained')
         bytes_per_block = spec.page_size_bytes
         print(f'Bytes per block: {bytes_per_block}')
         # Verify against manual calculation
         "
    Expected Result: Byte count matches OmniServe's calculation for same parameters
    Failure Indicators: Wrong byte count, import error
    Evidence: .sisyphus/evidence/task-9-kv-bytes.txt

  Scenario: INT8 KV cache byte calculation
    Tool: Bash
    Preconditions: lserve_kv_cache.py exists
    Steps:
      1. Same as above but with kv_dtype='int8'
      2. Verify INT8 bytes > INT4 bytes (less packing)
    Expected Result: INT8 correctly calculated, larger than INT4
    Failure Indicators: INT8 same as or smaller than INT4
    Evidence: .sisyphus/evidence/task-9-kv-bytes-int8.txt
  ```

  **Commit**: YES
  - Message: `[lserve] phase3: add LServe KVCacheSpec for INT4/INT8`
  - Files: `vllm/v1/core/lserve_kv_cache.py`
  - Pre-commit: `pre-commit run --files vllm/v1/core/lserve_kv_cache.py`

- [ ] 10. LServe Dual Block Table via Multi-Group KV Cache

  **What to do**:
  - Extend `vllm/v1/core/lserve_kv_cache.py` with dual block table management:
    - Leverage vLLM V1's `KVCacheCoordinator` + `KVCacheGroupSpec` to create TWO KV cache groups:
      - Group 0: **Retrieval heads** — standard block allocation, keeps all blocks, stores K-cache statistics for page selection
      - Group 1: **Streaming heads** — cyclic block reuse beyond sink+local window
    - `LServeKVCacheGroupSpec` — defines the two groups based on `SpAttnConfig` head classification
    - Streaming block cyclic reuse logic:
      - Sink blocks (first N blocks) are pinned — never freed
      - Local window blocks (last M blocks) are active
      - Blocks between sink and local window are reused cyclically
    - Per-layer block table construction:
      - `retrieval_block_tables[layer_idx]` — block IDs for retrieval heads at each layer
      - `streaming_block_tables[layer_idx]` — block IDs for streaming heads at each layer
    - Pointer translation helper: convert block IDs → absolute GPU memory pointers (for OmniServe kernels)

  **Must NOT do**:
  - Do NOT modify `vllm/v1/core/kv_cache_manager.py` — extend/wrap, don't modify
  - Do NOT modify `vllm/v1/core/block_pool.py` — use its API as-is
  - Do NOT break existing single-group KV cache behavior

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Most complex component — cyclic block reuse, per-layer tables, pointer translation, multi-group coordination
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (but depends on Task 9)
  - **Parallel Group**: Wave 2 (starts after Task 9 within the wave)
  - **Blocks**: Task 23 (KV cache tests)
  - **Blocked By**: Task 9 (KVCacheSpec must exist first)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/omniserve/core/block_manager.py` — Source implementation. Two `BaseBlockSpaceManager` instances (retrieval + streaming). Key: `_allocate_streaming_blocks()` implements cyclic reuse with sink/local window. `get_block_table_tensors()` constructs per-layer tables.
  - `vllm/v1/core/kv_cache_manager.py:KVCacheManager` — vLLM V1's cache manager. Key: `KVCacheCoordinator` manages multiple groups. `SingleTypeKVCacheManager` is the per-group manager.
  - `vllm/v1/core/block_pool.py:BlockPool` — Block allocation primitive. `alloc_block()`, `free_block()`, `get_physical_block_id()`.

  **API/Type References**:
  - `vllm/v1/kv_cache_interface.py:KVCacheGroupSpec` — Defines a KV cache group. Use this to define retrieval and streaming groups.
  - `Lserve/omniserve/omniserve/core/scheduler.py` — Shows how scheduler passes `retrieval_block_table_ids` and `streaming_block_table_ids` to model runner

  **WHY Each Reference Matters**:
  - OmniServe's block_manager.py has the cyclic reuse algorithm — critical for streaming heads correctness
  - vLLM's KVCacheCoordinator shows how multi-group is already supported — leverage this, don't reinvent
  - BlockPool shows the allocation API — use these primitives for both groups

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: Dual block groups created from SpAttnConfig
    Tool: Bash
    Preconditions: lserve_kv_cache.py with dual block support
    Steps:
      1. Create a SpAttnConfig with known head classification (e.g., layer 0: 2 retrieval + 2 streaming)
      2. Instantiate LServeKVCacheGroupSpec with the config
      3. Verify two groups are created with correct head counts
    Expected Result: Two groups, group 0 has retrieval head count, group 1 has streaming head count
    Failure Indicators: Single group, wrong head assignments
    Evidence: .sisyphus/evidence/task-10-dual-groups.txt

  Scenario: Streaming blocks reuse cyclically
    Tool: Bash
    Preconditions: Dual block table logic implemented
    Steps:
      1. Simulate allocation of blocks beyond sink+local window
      2. Verify that old blocks (between sink and local) are reused, not new blocks allocated
    Expected Result: Block IDs cycle after exceeding sink+local window capacity
    Failure Indicators: Unlimited block allocation, OOM behavior
    Evidence: .sisyphus/evidence/task-10-cyclic-reuse.txt
  ```

  **Commit**: YES (groups with Task 9)
  - Message: `[lserve] phase3: add dual block table via multi-group KV cache`
  - Files: `vllm/v1/core/lserve_kv_cache.py`
  - Pre-commit: `pre-commit run --files vllm/v1/core/lserve_kv_cache.py`

- [ ] 11. LServe Attention Metadata Builder

  **What to do**:
  - Create attention metadata classes in `vllm/v1/attention/backends/lserve.py`:
    - `LServeAttentionMetadata` dataclass containing:
      - Standard fields: `seq_lens`, `max_seq_len`, `query_start_loc`, `is_prompt`
      - LServe-specific: `retrieval_block_tables` (per-layer), `streaming_block_tables` (per-layer), `retrieval_context_lens`, `streaming_context_lens`
      - Sparse decode: `head_mask_type` tensor per layer (retrieval=1, streaming=0)
      - Dynamic page selection: `kv_page_indices` (top-k selected pages per retrieval head)
      - Prefill: `cu_seqlens`, `padding_offsets` (for variable-length batched prefill)
    - `LServeAttentionMetadataBuilder(AttentionMetadataBuilder)`:
      - `build()` method constructs `LServeAttentionMetadata` from `CommonAttentionMetadata` + `SpAttnConfig`
      - **V1 metadata flow**: `build()` receives `CommonAttentionMetadata` which includes `block_table_tensor`. For LServe, dual block tables (retrieval vs streaming) are needed. Two approaches (implementer should evaluate and pick the cleanest):
        - **Option A (preferred)**: Add optional fields to `CommonAttentionMetadata` in `vllm/v1/attention/backend.py`: `lserve_retrieval_block_tables: Optional[torch.Tensor] = None` and `lserve_streaming_block_tables: Optional[torch.Tensor] = None`. Populate in `gpu_model_runner.py` when LServe backend detected. All defaults are `None` — zero impact on other backends.
        - **Option B**: Use vLLM's multi-group KV cache coordinator (`KVCacheCoordinator`) which already calls `update_block_table()` per KV cache group. Register two KV cache groups (retrieval, streaming) and let the existing mechanism provide separate block tables.
      - Computes retrieval/streaming context lengths per sequence per layer
    - Follow the `FlashMLASparse` metadata builder pattern

  **Must NOT do**:
  - Do NOT implement the actual attention forward pass (Tasks 12-14)
  - Do NOT modify existing `AttentionMetadataBuilder` classes (only extend via subclass)
  - Do NOT add fields that require GPU computation (metadata is CPU-side)
  - If using Option A: keep new `CommonAttentionMetadata` fields Optional[None] with zero impact on non-LServe backends

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Complex metadata construction — per-layer block tables, dual context lengths, scheduler output translation
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 6, 7, 8, 9, 10)
  - **Blocks**: Tasks 12, 13 (decode/prefill attention need metadata)
  - **Blocked By**: Task 3 (SpAttnConfig for head classification)

  **References**:

  **Pattern References**:
  - `vllm/v1/attention/backends/mla/flashmla_sparse.py` — vLLM V1 sparse attention backend. Follow its `AttentionMetadata` and `AttentionMetadataBuilder` pattern exactly. Key: how it builds metadata from `CommonAttentionMetadata`, how sparse-specific fields are added.
  - `vllm/v1/attention/backends/flash_attn.py` — Standard attention metadata builder. Shows the base fields and `build()` flow.
  - `Lserve/omniserve/omniserve/worker/model_runner.py` — OmniServe's `_prepare_inputs()` method. Shows how `InputMetadata` is constructed with dual block tables, context lengths, cu_seqlens.

  **API/Type References**:
  - `vllm/v1/attention/backend.py:AttentionMetadataBuilder` — ABC for metadata builders. Required `build()` interface.
  - `vllm/v1/attention/backend.py:CommonAttentionMetadata` — Base metadata passed to all backends. If Option A is chosen, add optional LServe fields here.
  - `vllm/v1/worker/gpu_model_runner.py` — Where `CommonAttentionMetadata` is constructed (line ~2184). If Option A, this is where LServe dual block tables would be populated.
  - `vllm/v1/worker/gpu/attn_utils.py` — Alternative/auxiliary location for `CommonAttentionMetadata` construction (line ~209).
  - `vllm/v1/core/kv_cache_manager.py:KVCacheCoordinator` — If Option B, this manages multi-group KV cache and provides per-group block tables.

  **WHY Each Reference Matters**:
  - FlashMLASparse is the CLOSEST existing pattern — a sparse attention backend with custom metadata in V1
  - OmniServe's model_runner.py shows the EXACT metadata fields needed — this is the source of truth for what the LServe attention kernels expect
  - The vLLM backend ABC defines the interface contract — all required methods

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: Metadata builder constructs valid metadata
    Tool: Bash
    Preconditions: lserve.py with metadata classes
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.v1.attention.backends.lserve import LServeAttentionMetadata, LServeAttentionMetadataBuilder
         # Verify classes exist and have expected dataclass fields
         fields = LServeAttentionMetadata.__dataclass_fields__
         assert 'retrieval_block_tables' in fields, f'Missing retrieval_block_tables, got: {list(fields.keys())}'
         assert 'streaming_block_tables' in fields, f'Missing streaming_block_tables, got: {list(fields.keys())}'
         print('Metadata classes OK')
         "
    Expected Result: Prints "Metadata classes OK"
    Failure Indicators: ImportError, missing attributes
    Evidence: .sisyphus/evidence/task-11-metadata.txt
  ```

  **Commit**: YES
  - Message: `[lserve] phase4: add LServe attention metadata builder`
  - Files: `vllm/v1/attention/backends/lserve.py`, optionally `vllm/v1/attention/backend.py` (if Option A), optionally `vllm/v1/worker/gpu_model_runner.py` (if Option A)
  - Pre-commit: `pre-commit run --files vllm/v1/attention/backends/lserve.py vllm/v1/attention/backend.py`

- [ ] 12. LServe Decode Attention Dispatch (6 Variants)

  **What to do**:
  - Add decode attention logic to `vllm/v1/attention/backends/lserve.py`:
    - `LServeDecodeAttention` class that dispatches to 6 kernel variants based on config:
      - `(kv_quant_granularity=fine_grained, sparse_mode=dense)` → `lserve_kernels.attention.fused_attention_fine_grained`
      - `(kv_quant_granularity=fine_grained, sparse_mode=sparse)` → `lserve_kernels.attention.fused_attention_sparse_fine_grained`
      - `(kv_quant_granularity=per_tensor, sparse_mode=dense)` → `lserve_kernels.attention.fused_attention_per_tensor`
      - `(kv_quant_granularity=per_tensor, sparse_mode=sparse)` → `lserve_kernels.attention.fused_attention_sparse_per_tensor`
      - `(any, sparse_mode=pure_dense)` → `lserve_kernels.attention.fused_attention_pure_dense`
    - For sparse variants:
      - Dynamic KV page selection: call `lserve_kernels.attention.kv_page_selector` to select top-k pages per retrieval head based on K-cache statistics
      - Retrieval heads use selected pages only; streaming heads use local window
    - Pass per-layer `retrieval_block_tables` and `streaming_block_tables` from metadata
    - Handle batched decode: multiple sequences with different lengths in same batch

  **Must NOT do**:
  - Do NOT implement prefill attention (Task 13)
  - Do NOT implement fused RoPE+KV update (Task 14)
  - Do NOT modify kernel logic — just call the wrappers correctly

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: 6 variant dispatch, per-layer block tables, dynamic page selection — complex control flow
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 13, 14)
  - **Blocks**: Task 15 (attention backend assembly)
  - **Blocked By**: Tasks 6, 7 (kernels), 11 (metadata)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/omniserve/modeling/layers/decoding_attention.py:DecodingAttentionWrapper` — Source implementation. Shows the 6-variant dispatch table, argument preparation for each variant, dynamic page selection via top-k. Key: `forward()` method with dispatch based on `(kv_quant_granularity, sparse_decode_mode)`.
  - `Lserve/omniserve/omniserve/modeling/layers/decoding_attention.py:68-200` — The 6 forward method variants: `forward_fine_grained_dense`, `forward_fine_grained_sparse`, `forward_per_tensor_dense`, `forward_per_tensor_sparse`, `forward_pure_dense`, and the dispatch table.

  **API/Type References**:
  - `lserve-kernels/lserve_kernels/attention.py` — Python wrappers for kernel calls (from Task 7)
  - `vllm/v1/attention/backends/lserve.py:LServeAttentionMetadata` — Metadata structure (from Task 11)

  **WHY Each Reference Matters**:
  - DecodingAttentionWrapper is the EXACT source — 6 variants with specific argument patterns per variant
  - Kernel wrappers define the call interface — must match exactly
  - Metadata provides the block tables and config needed by each variant

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: All 6 decode variants are callable
    Tool: Bash
    Preconditions: Decode attention implemented
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.v1.attention.backends.lserve import LServeDecodeAttention
         decode = LServeDecodeAttention.__new__(LServeDecodeAttention)
         # Verify all 6 dispatch paths exist
         import inspect
         src = inspect.getsource(LServeDecodeAttention)
         for variant in ['fine_grained', 'per_tensor', 'pure_dense', 'sparse_fine_grained', 'sparse_per_tensor']:
             assert variant in src, f'Missing variant: {variant}'
         print('All 6 variants present')
         "
    Expected Result: "All 6 variants present"
    Failure Indicators: Missing variant, import error
    Evidence: .sisyphus/evidence/task-12-decode-variants.txt

  Scenario: Dispatch logic selects correct variant and sparse variants reference page selector
    Tool: Bash
    Preconditions: Decode attention implemented
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         import ast, inspect
         from vllm.v1.attention.backends.lserve import LServeDecodeAttention
         src = inspect.getsource(LServeDecodeAttention)
         tree = ast.parse(src)
         # Verify dispatch table/method: find dict or if/elif mapping 5+ config combos
         assert 'fine_grained' in src and 'per_tensor' in src and 'pure_dense' in src, 'Missing dispatch configs'
         # Verify sparse variants reference page selection
         assert 'kv_page_selector' in src or 'page_select' in src, 'Sparse variants missing page selector call'
         # Verify both dense and sparse paths exist for fine_grained and per_tensor
         for granularity in ['fine_grained', 'per_tensor']:
             assert src.count(granularity) >= 2, f'{granularity} should appear in both dense and sparse paths'
         print('Dispatch logic verified: 5+ variants with correct config mapping and page selector in sparse paths')
         "
    Expected Result: Prints "Dispatch logic verified: 5+ variants with correct config mapping and page selector in sparse paths"
    Failure Indicators: Missing dispatch configs, missing page selector reference, fewer than 5 variant paths
    Evidence: .sisyphus/evidence/task-12-dispatch.txt
  ```

  **Commit**: YES (groups with Tasks 13, 14, 15)
  - Message: `[lserve] phase4: add decode attention dispatch (6 variants)`
  - Files: `vllm/v1/attention/backends/lserve.py`
  - Pre-commit: `pre-commit run --files vllm/v1/attention/backends/lserve.py`

- [ ] 13. LServe Prefill Attention (Dense + Sparse)

  **What to do**:
  - Add prefill (context) attention logic to `vllm/v1/attention/backends/lserve.py`:
    - `LServePrefillAttention` class with three modes:
      - **Dense**: Use FlashAttention-2 (`flash_attn_varlen_func`) for all heads — fastest for short sequences
      - **Token-sparse**: Sparse prefill via token-level masking — skip tokens below attention score threshold
      - **Block-sparse**: Use `block_sparse_attn` library for block-level sparse attention patterns
    - Mode selection based on `SpAttnConfig.ctx_attn_config.sparse_context_mode`
    - Handle variable-length batched prefill via `cu_seqlens` and `max_seqlen`
    - For sparse modes: construct sparse masks based on retrieval/streaming head classification
    - Initialize sparse KV cache: populate `retrieval_head_flags`, `head_rank_table`, `pooling_heads_idx` buffers
  - `block_sparse_attn` import with graceful fallback:
    - If not installed: warn and fall back to dense prefill
    - Guard: `try: import block_sparse_attn; HAS_BLOCK_SPARSE = True except: HAS_BLOCK_SPARSE = False`

  **Must NOT do**:
  - Do NOT modify existing FlashAttention backend
  - Do NOT implement decode attention here (Task 12)
  - Do NOT make `block_sparse_attn` a hard dependency — graceful fallback

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Three attention modes, sparse mask construction, external library integration with fallback
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 12, 14)
  - **Blocks**: Task 15 (attention backend assembly)
  - **Blocked By**: Tasks 6, 7 (kernels), 11 (metadata)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/omniserve/modeling/layers/ctx_attn/ctx_attn_func.py` — Source implementation. `attention_wrapper()` dispatches to dense/token_sparse/block_sparse based on mode. Shows FlashAttention call for dense, and sparse attention setup.
  - `Lserve/omniserve/omniserve/modeling/layers/ctx_attn/ctx_attn_init.py` — `init_ctx_sparse_attn()` and `init_sparse_kv_cache()`. Shows initialization of sparse buffers: `head_mask_type`, `streaming_info`, `retrieval_head_flags`, `head_rank_table`, `pooling_heads_idx`.

  **API/Type References**:
  - `flash_attn.flash_attn_interface:flash_attn_varlen_func` — FlashAttention-2 API for variable-length batched prefill
  - `block_sparse_attn` — External library API (MIT HAN Lab) for block-sparse attention

  **WHY Each Reference Matters**:
  - ctx_attn_func.py has the 3-way dispatch and each path's implementation — the source of truth
  - ctx_attn_init.py shows buffer initialization needed before sparse attention can run — must be called during model init
  - FlashAttention API is used for the dense fallback path — must match vLLM's existing flash_attn usage

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: Prefill attention supports all 3 modes
    Tool: Bash
    Preconditions: Prefill attention implemented
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.v1.attention.backends.lserve import LServePrefillAttention
         import inspect
         src = inspect.getsource(LServePrefillAttention)
         for mode in ['dense', 'token_sparse', 'block_sparse']:
             assert mode in src, f'Missing mode: {mode}'
         print('All 3 prefill modes present')
         "
    Expected Result: "All 3 prefill modes present"
    Failure Indicators: Missing mode
    Evidence: .sisyphus/evidence/task-13-prefill-modes.txt

  Scenario: Graceful fallback when block_sparse_attn missing
    Tool: Bash
    Preconditions: Prefill attention implemented, block_sparse_attn NOT installed
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         # block_sparse_attn is likely not installed on this server
         from vllm.v1.attention.backends.lserve import HAS_BLOCK_SPARSE
         print(f'HAS_BLOCK_SPARSE: {HAS_BLOCK_SPARSE}')
         # Should not crash, just log warning
         "
    Expected Result: Prints "HAS_BLOCK_SPARSE: False" without crash
    Failure Indicators: ImportError crash, missing HAS_BLOCK_SPARSE flag
    Evidence: .sisyphus/evidence/task-13-fallback.txt
  ```

  **Commit**: YES (groups with Tasks 12, 14, 15)
  - Message: `[lserve] phase4: add prefill attention (dense + sparse)`
  - Files: `vllm/v1/attention/backends/lserve.py`
  - Pre-commit: `pre-commit run --files vllm/v1/attention/backends/lserve.py`

- [ ] 14. Fused RoPE + KV Update Wrapper

  **What to do**:
  - Add fused RoPE + KV cache update to `vllm/v1/attention/backends/lserve.py`:
    - `LServeRoPEKVUpdate` class wrapping `lserve_kernels.fused_ops`:
      - `apply_bias_rope_update_kv_cache()` — fused operation that:
        1. Applies bias to Q/K (if present)
        2. Applies rotary position embedding (RoPE) to Q and K
        3. Writes K and V to KV cache at correct slots
        4. Quantizes K/V to INT4/INT8 during write (if KV cache is quantized)
      - Handles both retrieval and streaming KV cache writes (different block tables)
    - `LServePagedMinMaxPool` wrapping the minmax pool kernel:
      - After KV write, compute per-block min/max statistics for K-cache
      - These statistics are used by dynamic page selection in decode (Task 12)
    - Both operations fused into the attention layer's forward pass (NOT applied in the model's RoPE layer)

  **Must NOT do**:
  - Do NOT apply RoPE separately in model layers when using LServe backend — this handles it
  - Do NOT modify existing RoPE implementations in vLLM
  - Do NOT implement full attention forward — just the RoPE+KV update step

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Wrapping kernel calls with correct argument passing — well-defined but needs care with KV cache write addresses
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 12, 13)
  - **Blocks**: Task 15 (attention backend assembly)
  - **Blocked By**: Tasks 6, 7 (kernels)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/omniserve/modeling/layers/ctx_update_kv.py` — Source implementation. `ApplyBiasRopeUpdateKVCacheWrapper.forward()` shows exact kernel call sequence: bias + RoPE + KV write + quantize. `PagedMinMaxPoolWrapper.forward()` shows min/max stats computation.
  - `Lserve/omniserve/omniserve/modeling/models/llama_w4a8_unpad.py:LlamaAttention` — Shows how fused RoPE+KV update is called within the attention layer (NOT in a separate RoPE module)

  **API/Type References**:
  - `lserve-kernels/lserve_kernels/fused_ops.py` — Python wrappers for the fused kernels (from Task 7)
  - `vllm/model_executor/layers/rotary_embedding.py` — vLLM's existing RoPE implementation. LServe model variants will NOT use this; they use the fused version instead.

  **WHY Each Reference Matters**:
  - ctx_update_kv.py has the EXACT fused operation sequence — must preserve the order (bias → RoPE → KV write → quantize → minmax)
  - The Llama model shows WHERE in the forward pass this is called — between QKV projection and attention computation
  - vLLM's RoPE is the thing we're REPLACING with the fused version — understand it to know what we skip

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: Fused RoPE+KV update class exists with correct interface
    Tool: Bash
    Preconditions: Fused operations implemented
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.v1.attention.backends.lserve import LServeRoPEKVUpdate, LServePagedMinMaxPool
         import inspect
         # Verify apply_bias_rope_update_kv_cache method exists
         assert hasattr(LServeRoPEKVUpdate, 'forward') or hasattr(LServeRoPEKVUpdate, '__call__')
         assert hasattr(LServePagedMinMaxPool, 'forward') or hasattr(LServePagedMinMaxPool, '__call__')
         print('Fused ops classes OK')
         "
    Expected Result: "Fused ops classes OK"
    Failure Indicators: ImportError, missing methods
    Evidence: .sisyphus/evidence/task-14-fused-ops.txt
  ```

  **Commit**: YES (groups with Tasks 12, 13, 15)
  - Message: `[lserve] phase4: add fused RoPE + KV update`
  - Files: `vllm/v1/attention/backends/lserve.py`
  - Pre-commit: `pre-commit run --files vllm/v1/attention/backends/lserve.py`

- [ ] 15. LServe Attention Backend Assembly

  **What to do**:
  - Assemble the complete `LServeAttentionBackend` in `vllm/v1/attention/backends/lserve.py`:
    - `LServeAttentionBackend(AttentionBackend)` class:
      - `get_name()` → `"LSERVE"`
      - `get_metadata_cls()` → `LServeAttentionMetadata`
      - `get_builder_cls()` → `LServeAttentionMetadataBuilder`
      - `get_impl_cls()` → `LServeAttentionImpl`
    - `LServeAttentionImpl(AttentionImpl)`:
      - `__init__()`: Initialize decode attention, prefill attention, fused RoPE+KV update based on config
      - `forward(query, key, value, kv_cache, attn_metadata)`:
        - If prefill (`is_prompt=True`): Apply fused RoPE+KV update → call prefill attention
        - If decode (`is_prompt=False`): Call decode attention (KV already in cache)
        - Handle mixed batches if needed
    - Backend selection integration:
      - Add `"LSERVE"` to `_Backend` enum and backend selection logic in `vllm/v1/attention/backends/registry.py`
      - LServe backend selected when `--attention-backend lserve` is explicitly specified (no auto-detection)
      - This is an allowed existing-file modification (append-only, adding one new case)

  **Must NOT do**:
  - Do NOT re-implement decode/prefill/fused ops — compose from Tasks 12, 13, 14
  - Do NOT modify existing backend selection for non-LServe models

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Assembly of multiple components into coherent backend — control flow decisions, interface compliance
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO — depends on Tasks 12, 13, 14 completing
  - **Parallel Group**: Wave 3 (sequential after Tasks 12-14)
  - **Blocks**: Tasks 16, 17, 22 (models + attention tests)
  - **Blocked By**: Tasks 12, 13, 14

  **References**:

  **Pattern References**:
  - `vllm/v1/attention/backends/flash_attn.py` — Standard backend implementation. Follow EXACTLY for `AttentionBackend` class structure, `AttentionImpl.__init__()` and `forward()` pattern.
  - `vllm/v1/attention/backends/mla/flashmla_sparse.py` — Sparse backend reference. Shows how sparse-specific config flows through backend.
  - `vllm/v1/attention/backends/registry.py` — Backend enum and selection logic. Add `LSERVE` to the `_Backend` enum and extend the backend selection function to return the LServe backend when `--attention-backend lserve` is specified.

  **API/Type References**:
  - `vllm/v1/attention/backend.py:AttentionBackend` — ABC to implement
  - `vllm/v1/attention/backend.py:AttentionImpl` — ABC for attention implementation

  **WHY Each Reference Matters**:
  - flash_attn.py is the canonical backend implementation — follow its structure for clean integration
  - flashmla_sparse.py shows sparse-specific patterns within the V1 framework
  - registry.py is the exact file to modify for backend registration — add LSERVE enum member and selection case

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: LServe backend implements full interface
    Tool: Bash
    Preconditions: Backend assembled
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.v1.attention.backends.lserve import LServeAttentionBackend, LServeAttentionImpl
         # Verify interface compliance
         assert hasattr(LServeAttentionBackend, 'get_name')
         assert hasattr(LServeAttentionBackend, 'get_impl_cls')
         assert hasattr(LServeAttentionImpl, 'forward')
         print(f'Backend name: {LServeAttentionBackend.get_name()}')
         assert LServeAttentionBackend.get_name() == 'LSERVE'
         print('Backend interface complete')
         "
    Expected Result: "Backend interface complete"
    Failure Indicators: Missing methods, wrong name
    Evidence: .sisyphus/evidence/task-15-backend.txt

  Scenario: Backend has both prefill and decode paths
    Tool: Bash
    Preconditions: Backend assembled
    Steps:
      1. Inspect forward() source for both is_prompt branches
    Expected Result: Both prefill (is_prompt=True) and decode (is_prompt=False) paths present
    Failure Indicators: Missing path
    Evidence: .sisyphus/evidence/task-15-forward-paths.txt
  ```

  **Commit**: YES (groups with Tasks 12, 13, 14)
  - Message: `[lserve] phase4: assemble LServe attention backend`
  - Files: `vllm/v1/attention/backends/lserve.py`
  - Pre-commit: `pre-commit run --files vllm/v1/attention/backends/lserve.py`

- [ ] 16. LLaMA-LServe Model Definition

  **What to do**:
  - Create `vllm/model_executor/models/llama_lserve.py`:
    - `LlamaLServeForCausalLM` — full model class based on vLLM's `llama.py` but with:
      - QServe W4A8 quantized linear layers (via `QServeConfig` from Task 4/8)
      - LServe attention backend (via `LServeAttentionImpl` from Task 15)
      - **NO separate RoPE application** — fused RoPE+KV update in attention backend handles it
      - SpAttnConfig integration: pass head classification to attention layers
    - `LlamaLServeMLP`: Same as `LlamaMLP` but using QServe quantized linear layers
    - `LlamaLServeAttention`: Modified attention layer that:
      - Projects Q/K/V using QServe W4A8 GEMM
      - Calls LServe attention (which fuses RoPE+KV update+attention in one step)
      - Does NOT call `rotary_emb()` separately
    - `LlamaLServeDecoderLayer`: Combines MLP and Attention
    - `LlamaLServeModel`: Stack of decoder layers
    - Weight loading: `load_weights()` method that loads QServe checkpoint format (qweight, s1_scales, etc.)

  **Must NOT do**:
  - Do NOT modify existing `llama.py`
  - Do NOT add multimodal support (LLaVA etc.)
  - Do NOT add RoPE application in model — attention backend handles it

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Full model definition with quantized layers, custom attention flow, weight loading — complex integration
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Task 17)
  - **Blocks**: Tasks 18, 24 (model registration + integration tests)
  - **Blocked By**: Tasks 8 (QServe LinearMethod), 15 (attention backend)

  **References**:

  **Pattern References**:
  - `vllm/model_executor/models/llama.py` — vLLM's standard LLaMA implementation. Base template. Key: `LlamaForCausalLM`, `LlamaMLP`, `LlamaAttention`, `LlamaDecoderLayer`, `load_weights()`. Copy structure but replace linear layers and attention.
  - `Lserve/omniserve/omniserve/modeling/models/llama_w4a8_unpad.py` — OmniServe's QServe LLaMA. Shows: how W4A8 linear layers replace standard linear, how attention uses fused RoPE+KV, how sparse attention config is threaded through layers.

  **API/Type References**:
  - `vllm/model_executor/layers/quantization/qserve.py:QServeConfig` — Quantization config (from Task 4/8)
  - `vllm/v1/attention/backends/lserve.py:LServeAttentionImpl` — Attention implementation (from Task 15)
  - `vllm/lserve/attn_config.py:SpAttnConfig` — Head classification config (from Task 3)

  **WHY Each Reference Matters**:
  - vLLM's llama.py is the template — maintain same structure for consistency and weight loading compatibility
  - OmniServe's llama_w4a8 shows the EXACT modifications needed for QServe quantization + sparse attention
  - The config classes define how quantization and attention are configured — must be wired correctly

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: LLaMA-LServe model class exists with correct structure
    Tool: Bash
    Preconditions: llama_lserve.py exists
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.model_executor.models.llama_lserve import LlamaLServeForCausalLM
         import inspect
         # Verify key methods
         assert hasattr(LlamaLServeForCausalLM, 'forward')
         assert hasattr(LlamaLServeForCausalLM, 'load_weights')
         print('LLaMA-LServe model OK')
         "
    Expected Result: "LLaMA-LServe model OK"
    Failure Indicators: ImportError, missing methods
    Evidence: .sisyphus/evidence/task-16-llama-lserve.txt

  Scenario: Model does NOT apply RoPE separately
    Tool: Bash
    Preconditions: llama_lserve.py exists
    Steps:
      1. grep -c "rotary_emb" vllm/model_executor/models/llama_lserve.py
      2. Verify no calls to self.rotary_emb() in attention forward
    Expected Result: No rotary_emb application in attention forward (fused in backend)
    Failure Indicators: rotary_emb() called in forward pass
    Evidence: .sisyphus/evidence/task-16-no-rope.txt
  ```

  **Commit**: YES
  - Message: `[lserve] phase5: add LLaMA-LServe model definition`
  - Files: `vllm/model_executor/models/llama_lserve.py`
  - Pre-commit: `pre-commit run --files vllm/model_executor/models/llama_lserve.py`

- [ ] 17. Mixtral-LServe Model Definition

  **What to do**:
  - Create `vllm/model_executor/models/mixtral_lserve.py`:
    - `MixtralLServeForCausalLM` — full Mixtral model with QServe + LServe attention
    - Key differences from LLaMA-LServe:
      - **MoE (Mixture of Experts)** layers instead of dense MLP
      - Expert routing: top-k gating with load balancing
      - QServe quantized expert linear layers
    - `MixtralLServeSparseMoeBlock`: QServe-quantized experts
    - `MixtralLServeAttention`: Same sparse attention as LLaMA-LServe
    - Weight loading: handle MoE weight format (per-expert weights)

  **Must NOT do**:
  - Do NOT modify existing `mixtral.py`
  - Do NOT add non-MoE Mixtral variant
  - Do NOT add multimodal support

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: MoE + QServe quantization is complex — expert routing with quantized weights
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Task 16)
  - **Blocks**: Tasks 18, 24 (model registration + integration tests)
  - **Blocked By**: Tasks 8 (QServe LinearMethod), 15 (attention backend)

  **References**:

  **Pattern References**:
  - `vllm/model_executor/models/mixtral.py` — vLLM's standard Mixtral implementation. Base template with MoE layers.
  - `Lserve/omniserve/omniserve/modeling/models/` — Check for OmniServe's Mixtral variant (if exists). If not, adapt LLaMA-LServe pattern to Mixtral's MoE structure.

  **API/Type References**:
  - `vllm/model_executor/layers/fused_moe/` — vLLM's fused MoE layer implementations
  - Same QServe and LServe configs as Task 16

  **WHY Each Reference Matters**:
  - vLLM's mixtral.py has the MoE structure — maintain compatibility
  - Fused MoE layers show how vLLM handles expert routing — integrate QServe quantization into this

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: Mixtral-LServe model class exists
    Tool: Bash
    Preconditions: mixtral_lserve.py exists
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.model_executor.models.mixtral_lserve import MixtralLServeForCausalLM
         assert hasattr(MixtralLServeForCausalLM, 'forward')
         assert hasattr(MixtralLServeForCausalLM, 'load_weights')
         print('Mixtral-LServe model OK')
         "
    Expected Result: "Mixtral-LServe model OK"
    Failure Indicators: ImportError, missing methods
    Evidence: .sisyphus/evidence/task-17-mixtral-lserve.txt
  ```

  **Commit**: YES
  - Message: `[lserve] phase5: add Mixtral-LServe model definition`
  - Files: `vllm/model_executor/models/mixtral_lserve.py`
  - Pre-commit: `pre-commit run --files vllm/model_executor/models/mixtral_lserve.py`

- [ ] 18. Model Registration in Registry

  **What to do**:
  - Register LServe model variants in vLLM's model registry:
    - Add `LlamaLServeForCausalLM` to model registry mapping
    - Add `MixtralLServeForCausalLM` to model registry mapping
    - Architecture names: `"LlamaLServeForCausalLM"` → `vllm.model_executor.models.llama_lserve`
    - Architecture names: `"MixtralLServeForCausalLM"` → `vllm.model_executor.models.mixtral_lserve`
  - This task modifies an existing vLLM file (registry only, append-only change). Note: Tasks 15 and 19 also modify existing vLLM files (attention backend registry and engine args respectively) — all three are within the plan's allowed-edit scope.

  **Must NOT do**:
  - Do NOT modify existing model registrations
  - Do NOT remove or change any existing model mappings
  - ONLY append new entries

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Simple registry entry addition — 2 lines of code
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 3 (after Tasks 16, 17)
  - **Blocks**: Task 19 (engine args)
  - **Blocked By**: Tasks 16, 17

  **References**:

  **Pattern References**:
  - `vllm/model_executor/models/registry.py` — Model registry. Look for `_TEXT_GENERATION_MODELS` dict at module level — add entries there in the format `"ArchName": ("module_name", "ClassName")`. The global `ModelRegistry` is constructed from `_VLLM_MODELS` which merges all model dicts. Use `ModelRegistry.models` (a dict keyed by arch name) to verify registration.

  **WHY Each Reference Matters**:
  - This is the exact file to modify — understand the registration pattern before adding entries

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: LServe models are registered
    Tool: Bash
    Preconditions: Registry updated with LServe entries in _TEXT_GENERATION_MODELS
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.model_executor.models.registry import ModelRegistry
         # Use public API: ModelRegistry.models is a dict keyed by arch name
         supported = ModelRegistry.get_supported_archs()
         assert 'LlamaLServeForCausalLM' in supported, f'LlamaLServe not found in: {list(supported)[:10]}...'
         assert 'MixtralLServeForCausalLM' in supported, f'MixtralLServe not found in: {list(supported)[:10]}...'
         print('LLaMA-LServe: registered')
         print('Mixtral-LServe: registered')
         print('Registry check done')
         "
    Expected Result: Both models found in registry
    Failure Indicators: Models not found in supported archs
    Evidence: .sisyphus/evidence/task-18-registry.txt
  ```

  **Commit**: YES
  - Message: `[lserve] phase5: register LServe models in registry`
  - Files: `vllm/model_executor/models/registry.py`
  - Pre-commit: `pre-commit run --files vllm/model_executor/models/registry.py`

- [ ] 19. LServe Engine Args Extension

  **What to do**:
  - Add LServe-specific CLI arguments by appending to vLLM's existing `EngineArgs` in `vllm/engine/arg_utils.py`:
    - Append new fields to the `EngineArgs` dataclass:
      - `full_attention_heads_file: Optional[str] = None` — Path to TSV file for head classification
      - `sparse_context_mode: str = "dense"` — "dense" | "token_sparse" | "block_sparse"
      - `sparse_decode_mode: str = "sparse"` — "dense" | "sparse" | "pure_dense"
      - `kv_quant_granularity: str = "fine_grained"` — "fine_grained" | "per_tensor"
      - `lserve_kv_cache_dtype: str = "int4"` — "int4" | "int8"
      - `static_sparsity: float = 0.0` — Static sparsity ratio
      - `dynamic_sparse_token_budget: int = 0` — Token budget for dynamic sparse attention
      - `lserve_block_size: int = 64` — Block size for LServe KV cache
    - Append corresponding `parser.add_argument()` calls to `EngineArgs.add_cli_args()` method
    - Add validation method: `_validate_lserve_args()` called from existing validation flow
  - Create `vllm/lserve/engine_args.py` with helper utilities:
    - `create_spattn_config_from_engine_args(args: EngineArgs) -> SpAttnConfig` — factory function
    - Validation: Ensure `--full-attention-heads-file` exists when LServe features are used
    - Graceful degradation: If `lserve_kernels` not installed, raise clear error when LServe features requested
  - **Model resolution via `hf_overrides` auto-injection** (CRITICAL for end-to-end flow):
    - In `EngineArgs.create_model_config()` (in `vllm/engine/arg_utils.py`), add logic:
      - When `self.attention_backend == "lserve"`:
        - Load the base HF config to detect the original architecture (e.g., `LlamaForCausalLM`)
        - Map to LServe variant: `{"LlamaForCausalLM": "LlamaLServeForCausalLM", "MixtralForCausalLM": "MixtralLServeForCausalLM"}`
        - Merge into `self.hf_overrides`: set `{"architectures": ["LlamaLServeForCausalLM"]}` 
        - This allows standard checkpoints to work with `--attention-backend lserve` without manual `--hf-overrides`
    - Pattern: See `vllm/model_executor/models/chatglm.py:482` where `hf_overrides = {"architectures": ["GLM4VForCausalLM"]}` is used similarly
    - If user already specified `--hf-overrides` with an architecture, do NOT override (user intent takes priority)

  **Must NOT do**:
  - Do NOT create a separate CLI parser or arg group — append to existing `EngineArgs`
  - Do NOT auto-detect LServe — require explicit configuration
  - Do NOT add redundant args that overlap with existing vLLM args

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: CLI arg definition + validation + config creation — moderate complexity
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 4 (with Tasks 20-26)
  - **Blocks**: Tasks 24, 25 (integration tests, SLURM scripts)
  - **Blocked By**: Tasks 3 (SpAttnConfig), 18 (model registration)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/omniserve/engine/arg_utils.py` — OmniServe's EngineArgs. Shows ALL LServe-specific CLI args with defaults and help text. Port these args.
  - `vllm/engine/arg_utils.py` — vLLM's EngineArgs. Understand existing arg structure to avoid conflicts. Key: `create_model_config()` at line ~1400 where `hf_overrides` is passed to `ModelConfig`.
  - `vllm/model_executor/models/chatglm.py:482` — Pattern for auto-injecting `hf_overrides = {"architectures": [...]}`. Shows how vLLM handles architecture overrides.
  - `vllm/model_executor/models/qwen.py:357` — Another example of architecture auto-override via `hf_overrides`.

  **API/Type References**:
  - `vllm/lserve/attn_config.py:SpAttnConfig` — Config to create from engine args (from Task 3)

  **WHY Each Reference Matters**:
  - OmniServe's arg_utils.py has the complete list of LServe CLI args — port these
  - vLLM's arg_utils.py shows existing args — avoid naming conflicts

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: LServe args accepted by EngineArgs
    Tool: Bash
    Preconditions: vllm/engine/arg_utils.py updated with LServe fields
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.engine.arg_utils import EngineArgs
         args = EngineArgs(model='test')
         # Verify LServe fields exist with defaults
         assert hasattr(args, 'full_attention_heads_file'), 'Missing full_attention_heads_file'
         assert hasattr(args, 'sparse_decode_mode'), 'Missing sparse_decode_mode'
         assert args.sparse_decode_mode == 'sparse', f'Wrong default: {args.sparse_decode_mode}'
         assert args.lserve_kv_cache_dtype == 'int4', f'Wrong default: {args.lserve_kv_cache_dtype}'
         print('LServe engine args OK')
         "
    Expected Result: Prints "LServe engine args OK"
    Failure Indicators: AttributeError (missing fields), wrong defaults
    Evidence: .sisyphus/evidence/task-19-engine-args.txt

  Scenario: SpAttnConfig created from engine args
    Tool: Bash
    Preconditions: vllm/lserve/engine_args.py exists
    Steps:
      1. Create test TSV, then:
      2. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.engine.arg_utils import EngineArgs
         from vllm.lserve.engine_args import create_spattn_config_from_engine_args
         args = EngineArgs(model='test', full_attention_heads_file='/tmp/test_heads.tsv')
         # This should work when TSV exists
         "
    Expected Result: Factory function exists and is callable
    Failure Indicators: ImportError, missing function
    Evidence: .sisyphus/evidence/task-19-spattn-factory.txt

  Scenario: Missing lserve_kernels gives clear error on backend initialization
    Tool: Bash
    Preconditions: lserve_kernels NOT compiled/installed (which is the default on this jump server)
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         # Test that importing the LServe attention backend (which needs kernel wrappers) fails gracefully
         try:
             from vllm.v1.attention.backends.lserve import LServeDecodeAttention
             # If import succeeded, try to verify kernel availability check exists
             import inspect
             src = inspect.getsource(LServeDecodeAttention)
             assert 'lserve_kernels' in src or 'import' in src, 'No kernel dependency visible'
             print('LServe backend importable (kernel check deferred to runtime)')
         except ImportError as e:
             msg = str(e)
             assert 'lserve' in msg.lower() or 'kernel' in msg.lower(), f'Error not helpful: {msg}'
             print(f'Clear error on import: {msg}')
         "
    Expected Result: Either backend imports with deferred kernel check, or clear ImportError mentioning lserve-kernels
    Failure Indicators: Generic error without lserve mention, or crash with unhelpful traceback
    Evidence: .sisyphus/evidence/task-19-missing-kernels.txt

  Scenario: Architecture auto-injection via hf_overrides when --attention-backend lserve
    Tool: Bash
    Preconditions: vllm/engine/arg_utils.py updated with LServe architecture auto-injection logic
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.engine.arg_utils import EngineArgs
         import inspect
         src = inspect.getsource(EngineArgs.create_model_config)
         # Verify auto-injection logic exists
         assert 'lserve' in src.lower(), 'create_model_config missing LServe logic'
         assert 'hf_overrides' in src, 'create_model_config missing hf_overrides injection'
         assert 'LlamaLServeForCausalLM' in src or 'lserve' in src.lower(), 'Missing architecture mapping'
         print('Architecture auto-injection logic present in create_model_config')
         "
    Expected Result: Prints "Architecture auto-injection logic present in create_model_config"
    Failure Indicators: Missing LServe logic in create_model_config, missing hf_overrides injection
    Evidence: .sisyphus/evidence/task-19-arch-injection.txt
  ```

  **Commit**: YES
  - Message: `[lserve] phase6: add LServe engine args and config`
  - Files: `vllm/engine/arg_utils.py`, `vllm/lserve/engine_args.py`
  - Pre-commit: `pre-commit run --files vllm/engine/arg_utils.py vllm/lserve/engine_args.py`

- [ ] 20. Kernel Unit Tests

  **What to do**:
  - Create `.sisyphus/test/test_lserve_kernels.py`:
    - Test kernel package structure: verify `lserve-kernels/lserve_kernels/` has expected files (`__init__.py`, `qgemm.py`, `attention.py`, `context.py`, `fused_ops.py`)
    - Test Python file syntax: `py_compile` each wrapper module
    - Test function signatures via AST inspection: parse each wrapper module with `ast.parse()`, verify each wrapper function has type annotations and docstrings (without importing compiled extensions)
    - Test `setup.py` / `pyproject.toml` validity: verify package metadata, version, dependencies
  - Create `.sisyphus/test/slurm/test_kernels_gpu.py` (SLURM job for GPU testing — Tier 2):
    - Test `import lserve_kernels` succeeds (requires compiled extensions)
    - Test qgemm kernels with random INT4 weights + FP16 activations
    - Test each attention variant with random Q/K/V tensors
    - Numerical comparison: verify kernel output matches reference PyTorch implementation within tolerance
  - Create `.sisyphus/test/slurm/run_kernel_tests.sh` — SLURM job script

  **Must NOT do**:
  - Do NOT run GPU tests on jump server
  - Do NOT test against actual model weights (unit tests only)

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Multiple test files, need to understand kernel APIs for correct test setup
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 4 (with Tasks 21-26)
  - **Blocks**: None
  - **Blocked By**: Tasks 6, 7 (kernels must exist)

  **References**:

  **Pattern References**:
  - `lserve-kernels/lserve_kernels/*.py` — Wrapper modules to test (from Task 7)
  - `tests/kernels/` — vLLM's kernel test patterns. Follow naming and assertion style.

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: CPU-side kernel structure tests pass
    Tool: Bash
    Preconditions: Test file and kernel wrapper .py files exist
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -m pytest .sisyphus/test/test_lserve_kernels.py -v --timeout=30
    Expected Result: All file existence, syntax, AST-based signature, and metadata tests pass (no compiled extension import needed)
    Failure Indicators: Missing wrapper files, syntax errors, missing type annotations or docstrings
    Evidence: .sisyphus/evidence/task-20-kernel-tests.txt

  Scenario: SLURM test script is syntactically valid
    Tool: Bash
    Preconditions: SLURM script exists
    Steps:
      1. bash -n .sisyphus/test/slurm/run_kernel_tests.sh (syntax check only)
      2. Verify #SBATCH directives are present
    Expected Result: No syntax errors, SBATCH directives present
    Failure Indicators: Syntax errors
    Evidence: .sisyphus/evidence/task-20-slurm-syntax.txt

  Scenario: GPU kernel test script is syntactically valid (Tier 2 — user submits)
    Tool: Bash
    Preconditions: GPU test .py file exists
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -m py_compile .sisyphus/test/slurm/test_kernels_gpu.py
    Expected Result: No syntax errors
    Failure Indicators: SyntaxError
    Evidence: .sisyphus/evidence/task-20-gpu-test-syntax.txt
  ```

  **Commit**: YES (groups all test tasks)
  - Message: `[lserve] phase7: add kernel unit tests`
  - Files: `.sisyphus/test/test_lserve_kernels.py`, `.sisyphus/test/slurm/test_kernels_gpu.py`, `.sisyphus/test/slurm/run_kernel_tests.sh`

- [ ] 21. Quantization Unit Tests

  **What to do**:
  - Create `.sisyphus/test/test_qserve_quant.py`:
    - Test `QServeConfig` registration: verify `"qserve"` in QUANTIZATION_METHODS
    - Test `QServeConfig.from_config()`: verify config parsing from mock config dict
    - Test `QServeLinearMethod.create_weights()`: verify correct parameter creation (names, types, shapes)
    - Test weight loading: create mock checkpoint tensors, verify they load into the method correctly
    - Test `process_weights_after_loading()`: verify weight repacking (if any)
  - Create `.sisyphus/test/slurm/test_qserve_gpu.py` (SLURM job):
    - Test `QServeLinearMethod.apply()`: verify forward pass produces correct output shape
    - Numerical comparison with OmniServe's W4A8 linear output (using same mock weights)

  **Must NOT do**:
  - Do NOT run GPU tests on jump server
  - Do NOT use actual model checkpoints (mock data only)

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Testing quantization with mock data requires understanding packed weight format
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 4 (with Tasks 20, 22-26)
  - **Blocks**: None
  - **Blocked By**: Task 8 (QServe implementation)

  **References**:

  **Pattern References**:
  - `tests/quantization/` — vLLM's quantization test patterns
  - `vllm/model_executor/layers/quantization/qserve.py` — Module under test (from Tasks 4, 8)
  - `.sisyphus/evidence/task-5-checkpoint-format.md` — Checkpoint format for mock data creation

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: Quantization CPU tests pass
    Tool: Bash
    Preconditions: Test file exists
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -m pytest .sisyphus/test/test_qserve_quant.py -v --timeout=30
    Expected Result: All tests pass (registration, config, weight creation)
    Failure Indicators: Test failures
    Evidence: .sisyphus/evidence/task-21-quant-tests.txt
  ```

  **Commit**: YES (groups with test tasks)
  - Message: `[lserve] phase7: add quantization unit tests`
  - Files: `.sisyphus/test/test_qserve_quant.py`, `.sisyphus/test/slurm/test_qserve_gpu.py`

- [ ] 22. Attention Backend Unit Tests

  **What to do**:
  - Create `.sisyphus/test/test_lserve_attention.py`:
    - Test `LServeAttentionBackend` interface compliance (get_name, get_impl_cls, etc.)
    - Test `LServeAttentionMetadata` construction with mock data
    - Test `LServeAttentionMetadataBuilder.build()` produces valid metadata
    - Test decode variant dispatch: verify correct kernel called for each (quant_granularity, sparse_mode) combo
    - Test prefill mode selection: verify correct path for dense/token_sparse/block_sparse
    - Test `HAS_BLOCK_SPARSE` fallback behavior
  - Create `.sisyphus/test/slurm/test_lserve_attention_gpu.py` (SLURM job):
    - Dense-equivalence test: LServe with all-retrieval heads should match FlashAttention output (abs diff < 1e-3)
    - Variable-length batch test: mixed sequence lengths in same decode batch
    - Long-sequence test: sequences > 4096 tokens

  **Must NOT do**:
  - Do NOT run GPU tests on jump server

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Testing 6 variants + 3 prefill modes — comprehensive test coverage
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 4 (with Tasks 20, 21, 23-26)
  - **Blocks**: None
  - **Blocked By**: Task 15 (attention backend)

  **References**:

  **Pattern References**:
  - `tests/v1/attention/` or `tests/attention/` — vLLM's attention test patterns
  - `vllm/v1/attention/backends/lserve.py` — Module under test (from Tasks 11-15)

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: Attention CPU tests pass
    Tool: Bash
    Preconditions: Test file exists
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -m pytest .sisyphus/test/test_lserve_attention.py -v --timeout=30
    Expected Result: All interface and dispatch tests pass
    Failure Indicators: Test failures
    Evidence: .sisyphus/evidence/task-22-attention-tests.txt
  ```

  **Commit**: YES (groups with test tasks)
  - Message: `[lserve] phase7: add attention backend unit tests`
  - Files: `.sisyphus/test/test_lserve_attention.py`, `.sisyphus/test/slurm/test_lserve_attention_gpu.py`

- [ ] 23. KV Cache Unit Tests

  **What to do**:
  - Create `.sisyphus/test/test_lserve_kv_cache.py`:
    - Test `LServeKVCacheSpec` byte calculation for INT4 and INT8
    - Test byte calculation matches OmniServe's `BaseCacheEngine._get_kv_element_bytes()` for known parameters
    - Test dual block group creation from SpAttnConfig
    - Test streaming block cyclic reuse: allocate beyond capacity, verify reuse pattern
    - Test retrieval block allocation: standard append-only behavior
    - Test per-layer block table construction
    - Test pointer translation helper (block ID → GPU address mapping)

  **Must NOT do**:
  - Do NOT use actual GPU memory (mock allocation for tests)

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Testing memory math and cyclic allocation — correctness-critical
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 4 (with Tasks 20-22, 24-26)
  - **Blocks**: None
  - **Blocked By**: Tasks 9, 10 (KV cache spec + dual block table)

  **References**:

  **Pattern References**:
  - `vllm/v1/core/lserve_kv_cache.py` — Module under test (from Tasks 9, 10)
  - `Lserve/omniserve/omniserve/worker/cache_engine.py` — Reference implementation for byte calculation verification

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: KV cache tests pass
    Tool: Bash
    Preconditions: Test file exists
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -m pytest .sisyphus/test/test_lserve_kv_cache.py -v --timeout=30
    Expected Result: All byte calculation and allocation tests pass
    Failure Indicators: Test failures, wrong byte counts
    Evidence: .sisyphus/evidence/task-23-kv-cache-tests.txt
  ```

  **Commit**: YES (groups with test tasks)
  - Message: `[lserve] phase7: add KV cache unit tests`
  - Files: `.sisyphus/test/test_lserve_kv_cache.py`

- [ ] 24. Model Integration Tests

  **What to do**:
  - Create `.sisyphus/test/test_lserve_integration.py`:
    - Test model class instantiation (without GPU): verify constructor doesn't crash
    - Test model registered correctly: `ModelRegistry` can resolve both LServe models
    - Test weight loading logic: mock checkpoint with correct key names
    - Test SpAttnConfig creation from engine args
    - Test attention backend selection: LServe backend selected when configured
  - Create `.sisyphus/test/slurm/test_lserve_e2e.py` (SLURM job):
    - Full end-to-end: load QServe checkpoint → generate text → verify output is coherent
    - Throughput benchmark: measure tokens/second with LServe vs baseline
    - Memory usage: verify GPU memory consumption matches expected (num_gpu_blocks × bytes_per_block)

  **Must NOT do**:
  - Do NOT run GPU tests on jump server
  - Do NOT test with actual large models on jump server

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Integration testing requires understanding full pipeline — model + attention + quantization + KV cache
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 4 (with Tasks 20-23, 25, 26)
  - **Blocks**: None
  - **Blocked By**: Tasks 16, 17, 19 (models + engine args)

  **References**:

  **Pattern References**:
  - All modules under test: llama_lserve.py, mixtral_lserve.py, qserve.py, lserve.py, lserve_kv_cache.py, engine_args.py, attn_config.py

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: Integration CPU tests pass
    Tool: Bash
    Preconditions: All modules implemented
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -m pytest .sisyphus/test/test_lserve_integration.py -v --timeout=30
    Expected Result: All integration tests pass
    Failure Indicators: Test failures
    Evidence: .sisyphus/evidence/task-24-integration-tests.txt

  Scenario: E2E SLURM script is valid
    Tool: Bash
    Preconditions: SLURM script exists
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -m py_compile .sisyphus/test/slurm/test_lserve_e2e.py (Python syntax check)
    Expected Result: No syntax errors
    Failure Indicators: Syntax errors
    Evidence: .sisyphus/evidence/task-24-e2e-syntax.txt
  ```

  **Commit**: YES (groups with test tasks)
  - Message: `[lserve] phase7: add model integration tests`
  - Files: `.sisyphus/test/test_lserve_integration.py`, `.sisyphus/test/slurm/test_lserve_e2e.py`

- [ ] 25. End-to-End SLURM Test Scripts

  **What to do**:
  - Create `.sisyphus/test/slurm/run_all_gpu_tests.sh`:
    - Master SLURM job script that runs ALL GPU tests in sequence
    - Requests appropriate GPU resources (1 GPU, sm_80+)
    - Sources vllm venv, installs lserve-kernels, runs test suite
    - Captures all output to `.sisyphus/evidence/gpu-test-results.txt`
  - Create `.sisyphus/test/slurm/run_benchmark.sh`:
    - SLURM job for throughput benchmarking
    - Compares LServe serving speed vs standard vLLM
    - Saves results to `.sisyphus/evidence/benchmark-results.txt`
  - Create `.sisyphus/test/slurm/run_quality_test.sh`:
    - SLURM job for generation quality testing
    - Generates text samples and checks perplexity
    - Compares output quality with/without sparse attention

  **Must NOT do**:
  - Do NOT submit SLURM jobs — create scripts only (user will submit)
  - Do NOT hardcode GPU/partition names — use environment variables or defaults

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Creating well-structured SLURM scripts with correct resource requests
  - **Skills**: [`slurm-submit`]
    - `slurm-submit`: Needed for correct SLURM script format, #SBATCH directives, GPU resource requests

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 4 (with Tasks 20-24, 26)
  - **Blocks**: None
  - **Blocked By**: Task 19 (engine args — scripts need to reference correct CLI args)

  **References**:

  **Pattern References**:
  - `Lserve/omniserve/omniserve/engine/arg_utils.py` — CLI arg names to use in SLURM scripts
  - `.sisyphus/test/slurm/` — All GPU test scripts (from Tasks 20-24) to orchestrate

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: All SLURM scripts are syntactically valid
    Tool: Bash
    Preconditions: SLURM scripts created
    Steps:
      1. for f in .sisyphus/test/slurm/run_*.sh; do bash -n "$f"; done
      2. Verify each has #SBATCH directives
    Expected Result: All scripts pass syntax check, all have SBATCH headers
    Failure Indicators: Syntax errors, missing SBATCH
    Evidence: .sisyphus/evidence/task-25-slurm-scripts.txt
  ```

  **Commit**: YES (groups with test tasks)
  - Message: `[lserve] phase7: add SLURM test scripts`
  - Files: `.sisyphus/test/slurm/run_all_gpu_tests.sh`, `.sisyphus/test/slurm/run_benchmark.sh`, `.sisyphus/test/slurm/run_quality_test.sh`

- [ ] 26. Pre-commit / Lint Compliance

  **What to do**:
  - Run `pre-commit run --all-files` on ALL new files created during this project
  - Fix any ruff, mypy, isort, black formatting issues
  - Verify all Python files pass type checking (mypy)
  - Verify no unused imports, no `print()` in production code
  - Verify all functions have docstrings (per HPC AGENTS.md requirement)
  - Fix any issues found and re-run until clean

  **Must NOT do**:
  - Do NOT modify existing vLLM files to fix pre-existing lint issues
  - Do NOT disable lint rules — fix the code instead

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Standard lint/format fix — well-defined, automated
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO — should run after all other tasks
  - **Parallel Group**: Wave 4 (final task)
  - **Blocks**: None
  - **Blocked By**: All previous tasks

  **References**:

  **Pattern References**:
  - `.pre-commit-config.yaml` — Pre-commit hook configuration
  - `pyproject.toml` — Ruff/mypy configuration

  **Acceptance Criteria**:

  **QA Scenarios (MANDATORY):**

  ```
  Scenario: All new files pass pre-commit
    Tool: Bash
    Preconditions: All tasks complete
    Steps:
      1. pre-commit run --files vllm/lserve/*.py vllm/model_executor/layers/quantization/qserve.py vllm/v1/attention/backends/lserve.py vllm/v1/core/lserve_kv_cache.py vllm/model_executor/models/llama_lserve.py vllm/model_executor/models/mixtral_lserve.py
    Expected Result: All hooks pass
    Failure Indicators: Any hook failure
    Evidence: .sisyphus/evidence/task-26-lint.txt
  ```

  **Commit**: YES
  - Message: `[lserve] fix: lint and format compliance`
  - Files: All modified files
  - Pre-commit: `pre-commit run --all-files`

---

## Final Verification Wave (MANDATORY — after ALL implementation tasks)

> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.

- [ ] F1. **Plan Compliance Audit** — `oracle`
  Read the plan end-to-end. For each "Must Have": verify implementation exists (read file, check imports, verify registration). For each "Must NOT Have": search codebase for forbidden patterns (modifications to existing vLLM files beyond allowed list, multimodal code, etc.) — reject with file:line if found. Check evidence files exist in `.sisyphus/evidence/`. Compare deliverables against plan.

  **QA Scenarios:**
  ```
  Scenario: Must Have compliance check
    Tool: Bash
    Steps:
      1. Verify lserve-kernels/ directory exists with setup.py and __init__.py
      2. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.model_executor.layers.quantization.qserve import QServeConfig"
      3. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.v1.attention.backends.lserve import LServeAttentionBackend"
      4. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.v1.core.lserve_kv_cache import LServeKVCacheSpec"
      5. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.model_executor.models.llama_lserve import LlamaLServeForCausalLM"
      6. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.model_executor.models.mixtral_lserve import MixtralLServeForCausalLM"
      7. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.lserve.engine_args import create_spattn_config_from_engine_args"
      8. ls .sisyphus/test/test_*.py — verify test files exist
    Expected Result: All imports succeed, all files exist
    Evidence: .sisyphus/evidence/f1-must-have.txt

  Scenario: Must NOT Have compliance check
    Tool: Bash
    Steps:
      1. git diff HEAD -- vllm/v1/core/kv_cache_manager.py vllm/v1/core/block_pool.py | wc -l — expect 0 (no changes to core KV cache files)
      2. git diff HEAD -- vllm/v1/attention/backends/flash_attn.py | wc -l — expect 0 (no changes to existing attention backends)
      3. grep -r "multimodal\|vision\|image" vllm/lserve/ vllm/model_executor/models/llama_lserve.py vllm/model_executor/models/mixtral_lserve.py — expect 0 matches
      4. grep -r "prefix_cach" vllm/v1/core/lserve_kv_cache.py — expect 0 matches
      5. git diff HEAD -- vllm/v1/core/scheduler.py | wc -l — expect 0 (no changes to scheduler)
    Expected Result: No forbidden modifications, no multimodal code, no prefix caching
    Evidence: .sisyphus/evidence/f1-must-not-have.txt
  ```
  Output: `Must Have [N/N] | Must NOT Have [N/N] | Tasks [N/N] | VERDICT: APPROVE/REJECT`

- [ ] F2. **Code Quality Review** — `unspecified-high`
  Run `pre-commit run --all-files` on all new files. Review all changed files for: `# type: ignore` without reason, empty except blocks, `print()` in prod code, commented-out code, unused imports. Check AI slop: excessive comments, over-abstraction, generic names (data/result/item/temp). Verify all Python files have function-level docstrings.

  **QA Scenarios:**
  ```
  Scenario: Lint and type check pass
    Tool: Bash
    Steps:
      1. LSERVE_FILES="vllm/lserve/__init__.py vllm/lserve/attn_config.py vllm/lserve/engine_args.py vllm/model_executor/layers/quantization/qserve.py vllm/v1/attention/backends/lserve.py vllm/v1/core/lserve_kv_cache.py vllm/model_executor/models/llama_lserve.py vllm/model_executor/models/mixtral_lserve.py"
      2. pre-commit run ruff-check --files $LSERVE_FILES
      3. pre-commit run ruff-format --files $LSERVE_FILES
      4. grep -rn "# type: ignore$" $LSERVE_FILES — expect 0 (bare type: ignore without reason)
      5. grep -rn "except:$\|except Exception:$" $LSERVE_FILES — expect 0 (bare except)
      6. grep -rn "^[^#]*print(" $LSERVE_FILES — expect 0 (no print in prod)
    Expected Result: All lint checks pass, no bare type:ignore, no bare except, no print
    Evidence: .sisyphus/evidence/f2-code-quality.txt

  Scenario: CPU unit tests pass
    Tool: Bash
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -m pytest .sisyphus/test/test_lserve_kernels.py .sisyphus/test/test_qserve_quant.py .sisyphus/test/test_lserve_attention.py .sisyphus/test/test_lserve_kv_cache.py .sisyphus/test/test_lserve_integration.py -v --timeout=30
    Expected Result: All tests pass
    Evidence: .sisyphus/evidence/f2-test-results.txt
  ```
  Output: `Lint [PASS/FAIL] | Tests [N pass/N fail] | Files [N clean/N issues] | VERDICT`

- [ ] F3. **Real Manual QA** — `unspecified-high`
  Start from clean state. Execute EVERY Tier 1 (CPU-side) QA scenario from EVERY task — follow exact steps, capture evidence. Test cross-task integration (quantization + attention + model working together). Test edge cases: missing TSV file, missing `block_sparse_attn`, invalid checkpoint. Save to `.sisyphus/evidence/final-qa/`.

  **QA Scenarios:**
  ```
  Scenario: Full Tier 1 QA sweep
    Tool: Bash
    Steps:
      1. Execute QA scenarios from Tasks 2-5 (package scaffolding, config, registration, checkpoint)
      2. Execute QA scenarios from Tasks 8-11 (quantization, KV cache, metadata)
      3. Execute QA scenarios from Tasks 12-15 (attention variants, prefill, fused ops, backend)
      4. Execute QA scenarios from Tasks 16-19 (models, registry, engine args)
      5. Record pass/fail for each scenario
    Expected Result: All Tier 1 QA scenarios pass
    Evidence: .sisyphus/evidence/final-qa/tier1-sweep.txt

  Scenario: Edge case — missing TSV file
    Tool: Bash
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.lserve.attn_config import SpAttnConfig; SpAttnConfig.from_tsv('/nonexistent.tsv', 2, 4)"
    Expected Result: FileNotFoundError with descriptive message
    Evidence: .sisyphus/evidence/final-qa/edge-missing-tsv.txt

  Scenario: Edge case — missing block_sparse_attn
    Tool: Bash
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.v1.attention.backends.lserve import HAS_BLOCK_SPARSE; print(f'HAS_BLOCK_SPARSE: {HAS_BLOCK_SPARSE}')"
    Expected Result: False, no crash
    Evidence: .sisyphus/evidence/final-qa/edge-missing-blocksparse.txt

  Scenario: Cross-task integration — QServe + LServe attention
    Tool: Bash
    Steps:
      1. /project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "
         from vllm.model_executor.layers.quantization.qserve import QServeConfig
         from vllm.v1.attention.backends.lserve import LServeAttentionBackend
         from vllm.lserve.attn_config import SpAttnConfig
         print('Cross-module imports OK')
         "
    Expected Result: All cross-module imports succeed
    Evidence: .sisyphus/evidence/final-qa/cross-task-integration.txt
  ```
  Output: `Scenarios [N/N pass] | Integration [N/N] | Edge Cases [N tested] | VERDICT`

- [ ] F4. **Scope Fidelity Check** — `deep`
  For each task: read "What to do", read actual files created. Verify 1:1 — everything in spec was built (no missing), nothing beyond spec was built (no creep). Check "Must NOT do" compliance: verify modifications ONLY to allowed existing files (registry.py, arg_utils.py, selector). Detect cross-task contamination: Task N touching Task M's files. Flag unaccounted changes.

  **QA Scenarios:**
  ```
  Scenario: Only allowed existing files modified
    Tool: Bash
    Steps:
      1. ALLOWED_MODIFIED="vllm/model_executor/models/registry.py vllm/engine/arg_utils.py vllm/v1/attention/backends/registry.py vllm/v1/worker/gpu_model_runner.py vllm/v1/worker/gpu/attn_utils.py vllm/v1/attention/backend.py"
      2. git diff HEAD --name-only --diff-filter=M — list all modified tracked files
      3. For each modified file NOT in $ALLOWED_MODIFIED and NOT matching new LServe paths (vllm/lserve/*, *_lserve.py, qserve.py, lserve_kv_cache.py, lserve-kernels/*, .sisyphus/*): flag as unexpected
    Expected Result: Only allowed existing files modified (max 6 files from the allowed list), nothing else
    Failure Indicators: Unexpected file modifications outside allowed scope
    Evidence: .sisyphus/evidence/f4-scope-fidelity.txt

  Scenario: No unaccounted new files
    Tool: Bash
    Steps:
      1. EXPECTED_NEW_DIRS="lserve-kernels/ vllm/lserve/ vllm/v1/attention/backends/lserve.py vllm/v1/core/lserve_kv_cache.py vllm/model_executor/layers/quantization/qserve.py vllm/model_executor/models/llama_lserve.py vllm/model_executor/models/mixtral_lserve.py .sisyphus/test/ .sisyphus/test/slurm/"
      2. git diff HEAD --name-only --diff-filter=A — list all new (untracked-now-added) files
      3. For each new file: verify it matches one of the expected new paths/directories
      4. Cross-reference with plan's file lists in commit strategy
    Expected Result: Every new file is accounted for in the plan
    Evidence: .sisyphus/evidence/f4-new-files.txt
  ```
  Output: `Tasks [N/N compliant] | Contamination [CLEAN/N issues] | Unaccounted [CLEAN/N files] | VERDICT`

---

## Commit Strategy

| Phase | Commit Message | Files | Pre-commit |
|-------|---------------|-------|------------|
| 1a | `[lserve] phase1: scaffold lserve-kernels package` | `lserve-kernels/setup.py`, `lserve-kernels/pyproject.toml`, `lserve-kernels/lserve_kernels/__init__.py` | `pre-commit run` |
| 1b | `[lserve] phase1: copy kernel sources with namespace rename` | `lserve-kernels/csrc/**` | `pre-commit run` |
| 1c | `[lserve] phase1: add Python wrapper modules for kernels` | `lserve-kernels/lserve_kernels/*.py` | `pre-commit run` |
| 2a | `[lserve] phase2: add SpAttnConfig and head classification` | `vllm/lserve/attn_config.py` | `pre-commit run` |
| 2b | `[lserve] phase2: add QServe quantization config and registration` | `vllm/model_executor/layers/quantization/qserve.py` | `pre-commit run` |
| 3a | `[lserve] phase3: add LServe KVCacheSpec for INT4/INT8` | `vllm/v1/core/lserve_kv_cache.py` | `pre-commit run` |
| 3b | `[lserve] phase3: add dual block table via multi-group KV cache` | `vllm/v1/core/lserve_kv_cache.py` | `pre-commit run` |
| 4a | `[lserve] phase4: add LServe attention metadata builder` | `vllm/v1/attention/backends/lserve.py` | `pre-commit run` |
| 4b | `[lserve] phase4: add decode attention dispatch (6 variants)` | `vllm/v1/attention/backends/lserve.py` | `pre-commit run` |
| 4c | `[lserve] phase4: add prefill attention (dense + sparse)` | `vllm/v1/attention/backends/lserve.py` | `pre-commit run` |
| 4d | `[lserve] phase4: add fused RoPE + KV update` | `vllm/v1/attention/backends/lserve.py` | `pre-commit run` |
| 5a | `[lserve] phase5: add LLaMA-LServe model definition` | `vllm/model_executor/models/llama_lserve.py` | `pre-commit run` |
| 5b | `[lserve] phase5: add Mixtral-LServe model definition` | `vllm/model_executor/models/mixtral_lserve.py` | `pre-commit run` |
| 5c | `[lserve] phase5: register LServe models in registry` | `vllm/model_executor/models/registry.py` (append only) | `pre-commit run` |
| 6 | `[lserve] phase6: add LServe engine args and config` | `vllm/engine/arg_utils.py`, `vllm/lserve/engine_args.py` | `pre-commit run` |
| 7 | `[lserve] phase7: add test suite` | `.sisyphus/test/test_*.py`, `.sisyphus/test/slurm/` | `pre-commit run` |

---

## Success Criteria

### Verification Commands
```bash
# === Tier 1 (Agent-Executed on Jump Server) ===

# QServe registration
/project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS; assert 'qserve' in QUANTIZATION_METHODS"

# Model registration
/project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "from vllm.model_executor.models.registry import ModelRegistry; assert 'LlamaLServeForCausalLM' in ModelRegistry.get_supported_archs()"

# All unit tests pass
/project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -m pytest .sisyphus/test/ -v  # Expected: all pass

# Lint compliance
pre-commit run --all-files  # Expected: all pass

# === Tier 2 (User-Submitted via SLURM — requires GPU) ===

# Kernel package installs (requires CUDA compilation)
pip install ./lserve-kernels  # Expected: Successfully installed lserve-kernels-0.1.0

# Kernel imports work (requires compiled extensions)
/project/peilab/mijiazhi/.conda/envs/Vllm_env/bin/python -c "import lserve_kernels; print(dir(lserve_kernels))"  # Expected: list of modules
```

### Final Checklist
- [ ] All "Must Have" present (verified by F1)
- [ ] All "Must NOT Have" absent (verified by F1 + F4)
- [ ] All Tier 1 (CPU) tests pass (verified by F2)
- [ ] All Tier 1 QA scenarios pass (verified by F3)
- [ ] No scope creep (verified by F4)
- [ ] Tier 2 (GPU) SLURM scripts created and syntax-verified (user submits separately)
