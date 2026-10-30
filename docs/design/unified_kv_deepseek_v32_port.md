# Unified KV: DeepSeek V3.2 Port Guide

Status: reconstruction from the Oct 2026 migration session.
Base commit at time of writing: `7df816aa6` (pre-V3.2; all port changes were lost after a host reboot).

This document is a **re-implementation checklist**. Follow it in order to bring
Unified KV partial residency to DeepSeek V3.2 (DSA / sparse MLA) on an 8-GPU
P/D setup with expert CPU offload.

---

## 1. Principle (read first)

DSA has two KV tiers per Transformer layer:

1. **Indexer K cache** — scores every historical token each decode step. Must
   stay fully resident on the decode GPU (full transfer).
2. **Main sparse MLA latent KV** — only the indexer's top-k tokens (2048) are
   attended. Access is sparse, so pages can be **partially resident**: warm
   pages move at P/D handoff; cold pages stay on the prefill pool and are
   demand-fetched over NVLink into a staging arena.

Correctness comes from **LSE-exact split attention**: partition the top-k set
into local vs remote, run FlashMLA twice, merge with
`fused_merge_and_sink(..., sink=None)`. V3.2 has no SWA and no attention sink,
so the merge is simpler than DeepSeek V4.

V3.2 vs V4 geometry (the reason most hard-codes break):

| | DeepSeek V4 (C4A) | DeepSeek V3.2 |
| --- | --- | --- |
| Partial layers | C4A only (`compress_ratio==4`) | All 61 main MLA layers |
| Indexer | separate, full-transfer | separate, full-transfer |
| Bytes / token (main) | 584 | **656** (`fp8_ds_mla`) |
| Page bytes (block=64) | 37,376 | **41,984** |
| `model_version` | `"deepseek_v4"` | `None` |
| `compress_ratio` | 4 | **1** |
| Attention sink / SWA | yes | **no** |
| Main layer name | `...self_attn` | `...self_attn.attn` |

---

## 2. What "done" looks like

- Prefill TP4 on GPUs 0–3 + decode TP4 on GPUs 4–7, expert offload to CPU.
- Unified KV with `resident_page_ratio≈0.4`, peer-fetch on, handoff required.
- Decode sees a large remote-page peak (session measured ~6771 ≈ 60% remote).
- Greedy decode matches a plain-NIXL baseline fixture **through EOS**.
- Unit tests: split vs single-pass parity on 656 B layout; grouping predicate;
  detect kernel width ≥ 2048.

---

## 3. Environment (must fix before any e2e)

These are not code changes but blocked every run in the session.

```bash
# Always use uv / .venv (never system python3 / bare pip).
source .venv/bin/activate

# NIXL (via corp proxy if needed)
HTTPS_PROXY=http://star-proxy.oa.com:3128 \
  uv pip install --python .venv/bin/python "nixl==1.3.0"

# MoE: FlashInfer CUTLASS path asserts missing cubin on this host → use triton
# --moe-backend triton

# Expert offload: use UVA, not prefetch.
# --cpu-offload-gb 160 --cpu-offload-params experts --offload-backend uva
# (prefetch + experts hits group_size=0 → ZeroDivisionError)

# Host pin_memory order-10 kmalloc failures under fragmentation:
echo 1 > /proc/sys/vm/compact_memory   # if writable
export PYTORCH_CUDA_ALLOC_CONF=pinned_use_cuda_host_register:True,pinned_num_register_threads:8

# After killed runs: restart MPS, and do NOT make decode an MPS client
echo quit | nvidia-cuda-mps-control; sleep 2; nvidia-cuda-mps-control -d
# Prefill may set CUDA_MPS_PIPE_DIRECTORY; decode must unset it.

# Pool conservation is optional; with it on, give each of the 61 layers a slot:
export UNIFIED_KV_CONSERVE_POOL=0
# export UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=64
```

Model path used in the session (adjust if needed):

```text
/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/<rev>
```

Common CLI flags:

```text
--trust-remote-code --tokenizer-mode deepseek_v32 --moe-backend triton
--kv-cache-dtype fp8 --tensor-parallel-size 4 --enable-expert-parallel
--no-enable-prefix-caching --max-model-len 16384
--cpu-offload-gb 160 --cpu-offload-params experts --offload-backend uva
```

Unified KV decode: `PIECEWISE` cudagraph
(`{"cudagraph_capture_sizes":[1,2,4,8],"cudagraph_mode":"PIECEWISE"}`,
`UNIFIED_KV_FULL_CUDAGRAPH_DECODE=0`). Baseline may use FULL_AND_PIECEWISE.

---

## 4. Implementation order

Do these in sequence. Each step unblocks the next. Keep DSV4 behavior identical
unless a bug fix is known to apply to both (see §6).

### Step A — Partial-layer predicate

**File:** `vllm/v1/unified_kv/policy.py`

Today (HEAD):

```python
if (
    isinstance(kv_cache_spec, MLAAttentionSpec)
    and kv_cache_spec.model_version == "deepseek_v4"
    and kv_cache_spec.compress_ratio == 4
):
    return "partial"
```

Replace with a shared helper used everywhere:

```python
def is_sparse_main_mla_spec(kv_cache_spec: KVCacheSpec) -> bool:
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    if not isinstance(kv_cache_spec, MLAAttentionSpec):
        return False
    if kv_cache_spec.model_version == "deepseek_v4":
        return kv_cache_spec.compress_ratio == 4
    # V3.2 main MLA: model_version unset, ratio 1, fp8_ds_mla.
    # Indexer specs are not fp8_ds_mla and stay full-transfer.
    return (
        kv_cache_spec.model_version is None
        and kv_cache_spec.compress_ratio == 1
        and kv_cache_spec.cache_dtype_str == "fp8_ds_mla"
    )

def transfer_mode_for_kv_cache_spec(...):
    ...
    if is_sparse_main_mla_spec(kv_cache_spec):
        return "partial"
    return "full"
```

**Also switch every `compress_ratio == 4` gate that selects "partial staging /
peer-fetch / writeback layers"** to this predicate (or a thin wrapper). Known
call sites in the session:

| File | What to change |
| --- | --- |
| `vllm/v1/unified_kv/staging_registry.py` | `_is_staged_spec`: keep DSV4 via `ratio==4` **or** `is_sparse_main_mla_spec` (duck-typed unit tests still pass) |
| `vllm/distributed/.../nixl/peer_fetch_negotiation.py` | `packed_layout()` filter: use predicate + `storage_block_size == target_page` |
| `vllm/v1/unified_kv/worker_placement.py` | writeback layer discovery (optional for first e2e; see §8 — leave conserve off) |

### Step B — Per-layer grouping for V3.2

**File:** `vllm/v1/core/kv_cache_utils.py`

DSV4 per-layer split is gated on `csa_storage_page_size != 64` (~L1852). V3.2
uses page 64 and never enters that path.

Add `_split_unified_kv_sparse_mla_groups(spec)` and call it from
`get_kv_cache_groups` on the uniform-type branch **before**
`_get_kv_cache_groups_uniform_type`, when Unified KV is enabled:

- One **full** group: all indexer caches.
- One **partial** group per main MLA layer (61 groups).

Packed layout / `partition_packed_regions` / `C4ABundleAllocator` then apply
automatically once `transfer_mode == "partial"`.

> Capacity note: with a single 61-layer bundle region, the universal block is
> ~2.56 MB (61×41984). The indexer region is only ~515 KB but is padded to the
> same stride → ~80% waste. First port: accept this and prove correctness.
> Later: HiSparse-style family packing (see §8).

### Step C — Indexer → main layer name

**File:** `vllm/model_executor/layers/sparse_attn_indexer.py`

Warm-metadata collection strips `.indexer.` → parent. For V3.2 the main layer
is `parent + ".attn"`. Map:

```text
...self_attn.indexer.*  →  ...self_attn.attn
```

Cache the resolution. Guard with `is_forward_context_available()` so unit tests
without a forward context do not break.

### Step D — Staging payload width (584 → per-spec)

**Files:**

- `vllm/v1/unified_kv/staging_provider.py` — replace hardcoded `584` with
  `token_bytes = payload_bytes // storage_block_size` (584 DSV4 / 656 V3.2).
  Shape checks: require `ndim == 3` only (drop `shape[-1] != 584`).
- `vllm/v1/unified_kv/staging_registry.py` — scratch / reservation use
  per-spec token bytes; stage when `_is_staged_spec` (Step A).

### Step E — Peer-fetch copy mode for 41,984 B pages

**File:** `vllm/v1/unified_kv/peer_fetch.py`

Default copy_mode 6 needs `24 * round_up(payload,128)` shared memory.
V3.2: ~1,007,808 B ≫ H100/H20 opt-in smem (~232 KB). Add
`_resolve_copy_mode(...)` that falls back to **mode 0** (per-page TMA) when
pipeline smem does not fit. Put the resolved mode into the producer start
payload `"copy_mode"`.

Rebuild / install the CUDA extensions after any `.cu` change:

```text
csrc/unified_kv_peer_fetch/
csrc/unified_kv_detect/
csrc/unified_kv_lru/
```

(Session rebuilt in-tree and copied into `.venv/lib/python3.12/site-packages`.)

### Step F — Detect kernel width ≥ 2048

**File:** `csrc/unified_kv_detect/unified_kv_detect.cu`

`kMaxColsPerThread` was 8 → width ≤ 128×8 = 1024. V3.2 top-k is 2048.
Raise to **16** (width ≤ 2048). Update the host `TORCH_CHECK` to use the
constant.

### Step G — AdmissionWorker accepts non-584 last dim

**File:** `csrc/unified_kv_lru/unified_kv_lru.cu`

Submit check: require `persistent_cache.dim() == 3` only (remove `== 584`).

Also apply the GIL fix in §6 while you are here.

### Step H — Split-attention decode path (new)

**New file:** `vllm/v1/unified_kv/sparse_mla_split.py`

- `SparseMLAUnifiedKVMetadata` — decodes, token→req maps, validity from
  `slot_mapping >= 0`, block tables, worker LRU / group indices.
- `build_sparse_mla_unified_kv_metadata(...)`.
- `SparseMLAUnifiedKVDecoder.forward`:
  1. Skip if fault ctx set; `flush_patches()`.
  2. Detect (C++ `detect_compact_global`, fallback Triton).
  3. Pad Q to 64 heads for FP8 decode.
  4. Drain admission pipeline for next staging partition; `provider.submit(...)`.
  5. Local FlashMLA on persistent cache.
  6. `provider.wait_stream`; remote FlashMLA on staging cache / remote indices.
  7. `fused_merge_and_sink(..., None)`.
  8. `signal_consumed` / wait host / release (unless async admission).
  9. On `PeerFetchFault`: discard + abort + record; other errors: discard + raise.
  10. Return `merged.squeeze(1)[:, :num_heads]`.

**Critical FlashMLA detail:** both index sets are left-compacted with **-1
padding** (detect/map kernels already produce this). Stock FlashMLA rejects
`topk_length` for the V3.2 sparse FP8 decode ("V3.2 does not support dynamic
topk length"); `cmake/external_projects/patches/flashmla-sm90-v32-topk-length.patch`
lets the SM90 kernel take it. The decoder then passes each pass's valid
counts (`local_lens`, `prepared.remote_lens`) against the one shared plan per
shape, which is made without lengths: the kernel spreads each row's
`ceil(len / 64)` blocks over that full-width plan instead of masking all
`topk / 64` blocks. A startup probe falls back to -1 masking on builds that
reject it; `UNIFIED_KV_MLA_TOPK_LENGTH=0` forces the fallback.

**File:** `vllm/v1/attention/backends/mla/flashmla_sparse.py`

- `FlashMLASparseBackend.supports_unified_kv_remote_blocks = True`
- Metadata field `unified_kv: SparseMLAUnifiedKVMetadata | None`
- Builder: enable split when `get_unified_kv_config().split_attention_enabled`
  and `is_sparse_main_mla_spec(kv_cache_spec)`
- `build_for_cudagraph_capture`: force `metadata.unified_kv = None`
- `forward_mqa`: if `attn_metadata.unified_kv is not None and use_fp8_cache`,
  dispatch to decoder
- Pass the **original** cache tensor into admission (not a `.view(uint8)`
  created under InferenceMode — that triggers "Inplace update to inference
  tensor"). Use a view only for attention kernels.

Mixed prefill+decode batches: raise `NotImplementedError` on the split path
for the first port (pure decode only).

### Step I — Tail-page pin on producer handoff

**File:** `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py`
(`_build_unified_kv_producer_handoff`, ~L609)

Today the tail-pin loop runs only when `config.archive_enabled`. For V3.2,
decode appends into the last partial prompt page; if that page is remote,
writes are dropped.

Change the condition so pinning also runs for non-DSV4 partial layers, e.g.:

```python
pin_tail = config.archive_enabled or spec.model_version != "deepseek_v4"
```

(Only for layers in `partial_layers` with `num_prompt_tokens % block_size != 0`;
force `tail` into the warm set by replacing the lowest-scored page — same
algorithm as the archive path.)

Leave DSV4 behavior unchanged unless you intentionally expand the fix.

### Step J — Launch + regression harness (new)

Recreate roughly:

```text
pd_dsv32_run/run_dsv32_pd.sh          # P/D launcher (UKV=0|1)
pd_dsv32_run/check_peer_fetch_v32_geometry.py
tests/models/deepseek_v32/run_unified_kv_pd_regression.py
tests/models/deepseek_v32/fixtures/   # baseline JSON from --record
tests/v1/unified_kv/test_dsv32_grouping.py
tests/v1/unified_kv/test_dsv32_split_attention.py
```

Launcher essentials:

- `DSV32_PD_UNIFIED_KV=1` → `UNIFIED_KV=1`, score_topk, ratio 0.4,
  `REQUIRE_HANDOFF=1`, `PEER_FETCH=1`, `CONSERVE_POOL=0`
- `DSV32_PD_UNIFIED_KV=0` → plain NIXL baseline, `PEER_FETCH=0`, `CONSERVE_POOL=0`
- Prefill: GPUs 0–3, `--enforce-eager`, MPS client OK
- Decode: GPUs 4–7, util ~0.85, **not** MPS client
- Toy proxy with `--require-unified-kv-handoff` in UKV mode
- Wait peer-fetch READY on 4 ranks before issuing traffic
- Loop `DSV32_PD_BATCH_SIZES`

Regression driver:

- Reuse LongBench sample IDs from DSV4 driver if available; session used
  `66f41348821e116aacb30c89` and `66f6bcf3bb02136c067c2703`, `EOS_TOKEN_ID=1`
- Record only with UKV=0 (`--record`)
- Verify: prompt sha match; report first divergence; gate on "through EOS"
  (baseline itself is nondeterministic post-EOS / sometimes answer letter at bs=2)
- Poll `/unified_kv_runtime` for `remote_page_count_peak > 0` in UKV mode
- Optional: `DSV32_REGRESSION_IGNORE_EOS`, `DSV32_REGRESSION_LOG_MARGINS`

---

## 5. Suggested commit / PR slice order

1. Predicate + staging/negotiation filters + grouping + indexer name (A–C)
2. Geometry: 656 / copy_mode / detect width / AdmissionWorker shape (D–G)
3. Split attention backend (H) + unit parity tests
4. Tail pin (I) + e2e launcher/fixtures (J)
5. Bug fixes from §6 (can land with G/H if already discovered)

Do not open tiny busywork PRs. Bundle mechanical cleanups with substantive work.
Human must review every line (AGENTS.md).

---

## 6. Bugs that must be fixed (session findings)

Apply these even if "porting" seems done — without them e2e flakes or segfaults.

### 6.1 Completion wait uses equality (affects DSV4 too)

**File:** `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`

Wait kernels used `completion_seq == fetch_seq`. Admission can land late so
the counter advances past the target → permanent wait /
`DECODE_COMPLETION_TIMEOUT` (fault 10) / intermittent corruption.

Fix (wrap-safe "reached"):

```cpp
__device__ __forceinline__ bool ukv_completion_reached(
    uint32_t completed, uint32_t fetch_seq) {
  return static_cast<int32_t>(completed - fetch_seq) >= 0;
}
```

Use in `ukv_wait_completion_kernel` and `ukv_wait_completion_in_graph_kernel`.

### 6.2 Py_DECREF without GIL in AdmissionWorker (affects DSV4 too)

**File:** `csrc/unified_kv_lru/unified_kv_lru.cu`

In `AdmissionWorker::run`, wrap unconsumed `mirror_requests` DECREF and
error-path `on_complete` DECREF with `py::gil_scoped_acquire`. Symptom:
segfault in `PyObject_GC_Del`.

### 6.3 InferenceMode view into admission

Pass original cache tensor to admission; view only for attention (§ Step H).

### 6.4 Tail page not warm (§ Step I)

### 6.5 copy_mode smem (§ Step E)

---

## 7. Verification checklist

### Unit

```bash
CUDA_VISIBLE_DEVICES=7 UNIFIED_KV_CONSERVE_POOL=0 \
  .venv/bin/python -m pytest \
  tests/v1/unified_kv/test_dsv32_split_attention.py \
  tests/v1/unified_kv/test_dsv32_grouping.py \
  tests/v1/unified_kv/test_detect_kernel.py \
  -q
```

Split parity: remote_fraction 0 / 0.3 / 1.0 on 656 B layout; empty-row merge.

CPU subset (`test_policy`, `test_staging_registry`, `test_warm_metadata`, …):
expect many pre-existing failures when conserve defaults disagree with the
test env. Diff against a **pre-change** failure list; do not chase the
pre-existing set. One known stale test:
`test_producer_fault_after_ready_is_terminal` still expects a raise after
faults were changed to latch (`latch_connector_fault`) — not introduced by V3.2.

### Geometry smoke

`pd_dsv32_run/check_peer_fetch_v32_geometry.py` with 61 layers, 41984 B pages,
mid-run installs, late-waiter check.

### E2E

```bash
# Baseline fixtures (once)
DSV32_PD_UNIFIED_KV=0 DSV32_REGRESSION_IGNORE_EOS=1 \
DSV32_REGRESSION_MAX_TOKENS=64 DSV32_PD_BATCH_SIZES="1 2" \
  bash pd_dsv32_run/run_dsv32_pd.sh --record

# Unified KV
UNIFIED_KV_DEBUG_CHECK_FAULT=1 DSV32_PD_UNIFIED_KV=1 \
DSV32_REGRESSION_IGNORE_EOS=1 DSV32_REGRESSION_MAX_TOKENS=64 \
DSV32_PD_BATCH_SIZES="2 2 2 1 1" \
  bash pd_dsv32_run/run_dsv32_pd.sh
```

Gate: exact match **through EOS**; `remote_page_count_peak > 0`.

Session results after §6 fixes (for calibration, not a guarantee):

- Split stats ~1200/2048 tokens from staging per step
- bs=2: 6/7 runs exact through EOS; 1 unreproduced flip at token 4
  (margin normally 4.5–7.25 — not a tie). Page-hash showed no producer
  mutation of real request pages. Suspect decode-side race; try
  `UNIFIED_KV_ADMISSION_ASYNC=0` / ratio 1.0 / more repeats.
- bs=1: exact or divergence only where top1−top2 margin ≈ 0 (documented
  DSV4-class flake around sample `66f41348` positions 5–7)
- Plain NIXL baseline at bs=2 can flip answer letter (A)/(D) — do not gate
  on post-EOS filler or absolute answer letter alone

---

## 8. Intentionally out of scope for the first port

| Item | Why |
| --- | --- |
| **Pool conservation / writeback** | Supported since the split decoder joined the native writeback admission (scratch rows sized from the page payload, 656 B). Set `UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS>=61` (one slot per layer); the default 24 makes layers share slots and lose admissions. |
| **Indexer packing / capacity** | Current 61-layer bundle wastes ~80% of indexer stride. HiSparse (upstream `vllm/v1/hisparse/layout.py`) packs sparse-MLA layers into families whose page sum ≤ indexer group width (~13 layers/family @ 545792 B after page-align). Reuse the **idea**, not the HiSparse classes (`HiSparseHotSpec` / host source group). Suggested follow-up: per-family regions + one `C4ABundleAllocator` per family. Expected consumer bytes/token at r=0.4: ~25.6 KB vs baseline ~48 KB (~0.53×). |
| **GLM 5.1** | IndexCache skip patterns need candidates for all partial layers; not attempted. |
| **Mixed prefill in split path** | NotImplemented for first port. |
| **Full cudagraph decode** | PIECEWISE only. |
| **copy_mode pipeline for 41k pages** | Done for mode 6: its slot ring is fitted to the page at launch (5 slots of 41,984 B). Modes 1/3/5/7 keep 24 slots and fall back to mode 0. |

---

## 9. Quick file map

| Area | Paths |
| --- | --- |
| Predicate | `vllm/v1/unified_kv/policy.py` |
| Grouping | `vllm/v1/core/kv_cache_utils.py` |
| Indexer name | `vllm/model_executor/layers/sparse_attn_indexer.py` |
| Staging | `staging_registry.py`, `staging_provider.py` |
| Negotiation | `.../nixl/peer_fetch_negotiation.py` |
| Handoff / tail pin | `.../nixl/base_scheduler.py` |
| Peer-fetch host | `vllm/v1/unified_kv/peer_fetch.py` |
| Split decode | **new** `sparse_mla_split.py` + `flashmla_sparse.py` |
| CUDA | `csrc/unified_kv_{detect,lru,peer_fetch}/` |
| Bundle alloc | `vllm/v1/unified_kv/bundle_allocator.py` (reuse; later per-family) |
| Launch / tests | **new** `pd_dsv32_run/`, `tests/models/deepseek_v32/`, `tests/v1/unified_kv/test_dsv32_*.py` |

---

## 10. One-page "day one" sequence

1. Install nixl; set `PYTORCH_CUDA_ALLOC_CONF`; restart MPS.
2. Implement A→C; unit-test grouping + warm name mapping.
3. Implement D→G; rebuild CUDA; geometry smoke + detect tests.
4. Implement H; split parity unit test (must pass remote_fraction 1.0).
5. Implement I; record baseline fixture (UKV=0); run UKV e2e.
6. If fault 10 / timeout → verify §6.1. If segfault in admission → §6.2.
7. Only after e2e green: consider HiSparse-style family packing (§8).

---

## 11. Session provenance

- Migrated and e2e-verified on an 8× GPU host in Oct 2026 against LongBench v2
  prompts (~11.8k / ~10.7k tokens).
- Host reboot wiped the uncommitted tree; this document reconstructs the
  design and concrete edit sites from that session so the port can be redone
  without rediscovering hard-codes and race bugs.
- Upstream HiSparse reference clone (optional reading):
  `/dockerdata/vllm-upstream` at `3766a67` — see `docs/design/hisparse.md` and
  `vllm/v1/hisparse/layout.py` for family packing, **not** for drop-in reuse.
