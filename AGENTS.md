# Agent Instructions for vLLM LServe / Unified KV

> These instructions apply to AI-assisted work in this checkout, especially the
> local LServe and Unified KV Pool integration.

## 1. Contribution Policy

Before proposing a PR, check that the work is not duplicated by an existing
issue or PR:

```bash
gh issue view <issue_number> --repo vllm-project/vllm --comments
gh pr list --repo vllm-project/vllm --state open --search "<issue_number> in:body"
gh pr list --repo vllm-project/vllm --state open --search "<short area keywords>"
```

Do not open low-value busywork PRs. Pure code-agent PRs are not allowed: a human
submitter must understand, review, test, and be able to defend every changed
line. PR descriptions for AI-assisted work must state that AI assistance was
used and include the tests that were run.

## 2. Required Reading Before LServe Changes

Before touching `vllm/lserve`, `vllm/v1/lserve_*`,
`vllm/v1/attention/backends/lserve.py`, LServe fields in
`vllm/v1/worker/gpu_model_runner.py`, or LServe P/D paths in
`vllm/distributed/kv_transfer`, read:

- `docs/design/lserve_unified_kv_plan.md` — current LServe Unified KV Pool
  design, status, feature flags, validation assets, and future phases.

Before modifying this file or any guide it links to, read:

- `docs/contributing/editing-agent-instructions.md`

## 3. Big-Picture Architecture

vLLM's active runtime is the V1 architecture. API/server code accepts requests,
engine-core code handles scheduling and KV-cache management, and worker/model
runner code performs model execution. `vllm/engine/llm_engine.py` and
`vllm/engine/async_llm_engine.py` are compatibility aliases to V1
implementations. Most runtime engine behavior lives under `vllm/v1/engine`,
while CLI/config construction still lives in `vllm/engine/arg_utils.py`.

`vllm/v1/core` owns request scheduling and KV cache orchestration.
`vllm/v1/worker/gpu_model_runner.py` prepares model execution metadata,
attention metadata, KV cache pointers, and backend-specific runtime state.
`vllm/v1/attention` contains common attention metadata and backend
implementations.

`vllm/distributed` owns process groups, model/data/expert parallel state, device
communicators, and KV/weight transfer. The disaggregated prefill/decode KV
transfer path lives under `vllm/distributed/kv_transfer`. The P2P NCCL connector
contains LServe-specific logic for retrieval/streaming KV groups, partial
Unified KV transfer, compact selector stats sidecars, and host-orchestrated
remote page fetch.

`vllm/lserve` is the LServe configuration layer. It defines sparse attention
configuration, loads full-attention head maps, separates retrieval and streaming
heads, validates sparse modes, and checks that required `lserve_kernels` modules
are importable when LServe backends are enabled.

`vllm/v1/lserve_kv_cache.py` defines LServe KV page sizing, dual retrieval and
streaming cache specs, and pointer/block-table helpers.
`vllm/v1/lserve_unified_kv.py` defines Unified KV page state, remote sentinel
behavior, and warm-page policies. LServe model integrations live in
model-executor files such as `llama_lserve.py`, `mixtral_lserve.py`, and QServe
quantization support.

## 4. Unified KV Pool Design Model

LServe splits each layer's KV cache into two logical regions:

- **Streaming KV**: used by streaming heads. Decode keeps the sink window and
  local window; older tokens use cyclic/windowed mapping.
- **Retrieval KV**: used by retrieval heads. Prefill owns the full retrieval KV;
  decode should keep only selected hot pages and fetch misses from prefill on
  demand.

The Unified KV Pool target is:

1. Prefill keeps authoritative full retrieval KV pages.
2. Decode keeps a bounded local subset of retrieval pages.
3. Initial P/D handoff transfers streaming sink/local pages, selected warm
   retrieval pages, and compact retrieval page stats.
4. Decode-side sparse attention selects retrieval pages from local residency plus
   compact sidecar stats.
5. Missing retrieval pages are requested from prefill, staged or installed on
   decode, and consumed by attention.
6. Future optimized phases should overlap resident-page attention with remote
   fetch and merge resident/miss partial softmax states.

Current implementation status from the design doc:

- Phase 1/2: explicit retrieval residency metadata, warm-page selection, and
  partial initial retrieval transfer exist.
- Phase 3: host-orchestrated blocking remote fetch exists.
- Phase 3.5: compact selector stats sidecar exists; selector-side stats fetch is
  removed.
- Phase 4+: deferred miss attention, online softmax merge, GPU-side queues,
  persistent service kernels, cache installation, eviction, and prefetching are
  future optimization phases.

## 5. LServe / Unified KV Invariants

Keep these invariants when changing LServe code:

- Streaming KV semantics must stay sink/local-window based; Unified KV changes
  retrieval KV only.
- Remote retrieval pages use `LSERVE_REMOTE_BLOCK_ID == -1`; never use block id
  `0` as a remote-page sentinel.
- `LSERVE_UNIFIED_KV_WARM_POLICY=all` preserves full-transfer behavior.
- Partial warm policies should be paired with
  `LSERVE_UNIFIED_KV_DECODE_RESIDENCY=1`.
- Prefill remains authoritative for full retrieval KV and logical-to-physical
  remote mapping.
- Decode-side selector stats should come from the compact sidecar or valid local
  KV-page embedded stats; missing sidecar coverage for remote pages is an error.
- Current remote fetch is host-orchestrated and blocking; do not assume online
  softmax merge or GPU-side queues are implemented.
- Redirect `LSERVE_UNIFIED_KV_*_FILE` metrics to scratch paths during
  experiments; do not commit generated JSONL logs.

## 6. LServe Kernels Caveat

Runtime LServe and QServe paths import `lserve_kernels.*`. In this checkout,
`lserve-kernels/` contains wrapper modules but no obvious package build
metadata. Do not assume `pip install ./lserve-kernels` works unless packaging
files are added or the environment already provides `lserve_kernels`.
