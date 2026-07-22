# LServe P/D Unified KV Implementation Plan

This document describes an incremental plan for implementing real Unified KV
remote retrieval for LServe sparse attention in P/D-disaggregated serving.

## Background

The current LServe integration splits each layer's KV cache into two physical
regions:

- **Streaming KV**: KV for streaming heads. Decode only needs the sink window
  and local window. The current vLLM integration models this with
  `streaming_window_blocks`, and the streaming block table uses cyclic mapping
  for tokens outside the retained sink/local window.
- **Retrieval KV**: KV for retrieval heads. Decode currently receives the full
  prefill-computed retrieval KV pages through the P/D connector. This preserves
  correctness but consumes significant decode-side GPU memory for long prompts.

`LSERVE_SIM_UNIFIED_KV` currently only simulates reduced local retrieval KV
residency. It changes block allocation and block-table accounting, but it does
not implement real remote reads from the prefill GPU.

The target feature is real Unified KV:

1. Prefill keeps the full retrieval KV.
2. Decode keeps only a hot subset of retrieval pages locally.
3. Decode requests missing retrieval pages from prefill on demand.
4. Sparse attention remains correct by computing resident-page attention first,
   then computing miss-page attention after remote pages arrive, and finally
   merging both partial softmax states.

## Goals

- Reduce decode-side GPU memory used by retrieval KV in P/D mode.
- Preserve sparse attention correctness for selected retrieval pages.
- Avoid host-side per-page request overhead in the steady-state path.
- Reuse existing LServe page layout, block size, quantized KV format, and P/D
  raw-page gather/scatter infrastructure where possible.
- Support iterative development: start with a correct but simple path, then
  optimize request transport, prefetching, caching, and GPU-side service.

## Non-Goals

- Do not change streaming-head semantics. Streaming KV should continue using
  the sink/local window design.
- Do not implement token-granularity remote KV fetch. The feature should operate
  at LServe page/block granularity.
- Do not rely on `block_id == 0` as a remote-page sentinel, because block 0 is a
  valid physical block.
- Do not require persistent-kernel or TMA optimizations for the first correct
  implementation.

## Architecture Overview

The target architecture keeps full retrieval KV ownership on the prefill GPU
and makes decode-side retrieval KV a demand-filled cache. The initial handoff
transfers selected warm retrieval pages, all compact retrieval page stats, and
the normal streaming sink/local pages. Later decode steps fetch remote
retrieval pages on demand. The current implementation uses blocking fetch and a
temporary pointer table; the online softmax merge path remains a future
optimization.

```mermaid
flowchart LR
  subgraph Prefill["Prefill GPU"]
    P0["Prompt prefill"]
    P1["Full retrieval KV cache"]
    P2["Streaming KV sink/local window"]
    P3["Warm-page selector"]
    P4["Remote KV service\nPhase 3: host path\nPhase 5/6: GPU queue + service kernel"]
    P0 --> P1
    P0 --> P2
    P1 --> P3
  end

  subgraph Handoff["Initial P/D Handoff"]
    H0["Connector metadata\nselected logical page ids"]
    H1["Gather selected retrieval pages"]
    H2["Gather streaming pages"]
    H3["Gather all retrieval page stats\ncompact sidecar"]
    H4["P2P/NCCL transfer"]
    H0 --> H1
    H0 --> H2
    H0 --> H3
    H1 --> H4
    H2 --> H4
    H3 --> H4
  end

  subgraph Decode["Decode GPU"]
    D0["Retrieval residency table\nLOCAL_READY / REMOTE / FETCHING"]
    D1["Local retrieval KV cache\nonly resident pages allocate blocks"]
    D2["Streaming KV cache\nsink/local pages"]
    D3["Compact stats sidecar\nall prefill retrieval pages"]
    D4["Sparse page selector\nsidecar pointer table"]
    D5["Miss collector"]
    D6["Blocking remote KV fetch\ncurrent Phase 3 path"]
    D7["Sparse attention over selected pages\nresident + staged remote"]
    D8["Layer output"]
    D0 --> D4
    D1 --> D4
    D2 --> D4
    D3 --> D4
    D4 --> D5
    D4 --> D7
    D7 --> D8
  end

  P3 --> H0
  P1 --> H1
  P1 --> H3
  P2 --> H2
  H4 --> D0
  H4 --> D1
  H4 --> D2
  H4 --> D3
  D5 -->|"batched miss request\nrequest/layer/logical pages"| P4
  P4 -->|"requested KV pages"| D6
  D6 --> D7
```

Implementation status by path:

- Phase 0 observes request/page/byte plans through debug logs and an offline
  analyzer.
- Phase 1 adds decode-side retrieval residency metadata and physical allocation
  only for local-ready retrieval pages.
- Phase 2 adds warm-page selection and partial initial retrieval transfer.
- Phase 3 adds a host-orchestrated remote KV fetch service and wires miss
  collection into the decode attention path. Remote selected pages are fetched
  into staged tensors and exposed through a temporary pointer table before the
  sparse attention kernel runs.
- Phase 3.5 adds decode-resident compact retrieval stats sidecar. Selector-side
  stats fetch is removed; missing sidecar stats for remote pages is now a hard
  error.
- Phase 4 and later will add deferred resident/miss attention and online
  softmax merge. The current implementation still uses blocking fetch.

## Core Design

### Page Residency Metadata

Decode needs explicit metadata for retrieval logical pages:

```text
logical_page_id -> {
  state: REMOTE | FETCHING | LOCAL_READY | EVICTING
  local_block_id: optional[int]
  remote_owner_rank: int
  remote_block_id: int
  score: optional[float]
  last_access_step: int
}
```

Use an explicit state table or residency bitmap instead of encoding remote pages
as physical block id 0. The block table should only be used to reference valid
local physical pages. Remote logical pages should be represented by separate
metadata, or by a safe invalid sentinel such as `-1` only in code paths that
already know how to interpret it.

### Initial Warm Retrieval Set

During prefill, select an initial subset of important retrieval pages to send to
decode. A first policy can be page-level top-k selection based on prefill-time
signals:

- last prompt token attention score aggregated to pages;
- page selector scores if already available from the LServe sparse path;
- simple static fallback, such as sink pages plus recent pages, for debugging.

The selection must be per request and should ideally be per layer. Per-head
selection may improve quality but increases metadata and scheduling complexity,
so it should be introduced later.

### Decode Miss Handling

The current implementation uses a blocking miss path:

```text
1. Select retrieval pages for the current query.
2. Split selected pages into resident pages and remote pages.
3. Request missing remote pages through the host-orchestrated fetch service.
4. Stage fetched pages in decode GPU memory.
5. Build a temporary pointer table for selected local and staged remote pages.
6. Run sparse attention over the selected pages.
```

The optimized target should decompose sparse attention into:

```text
1. Select retrieval pages for the current query.
2. Split selected pages into resident pages and remote pages.
3. Run resident-page attention and save partial softmax state:
   - row max
   - exp sum
   - weighted value sum
4. Request missing remote pages.
5. After remote pages arrive, run miss-page attention.
6. Merge resident and miss partial states using online softmax merge.
7. Emit the final attention output for the layer.
```

The merge is mathematically valid because softmax attention can be computed in
blocks. For two partial results `(m1, l1, o1)` and `(m2, l2, o2)`:

```text
m = max(m1, m2)
l = exp(m1 - m) * l1 + exp(m2 - m) * l2
o = exp(m1 - m) * o1 + exp(m2 - m) * o2
```

The final output is `o / l`.

### Selector Stats Sidecar

Selector-side page stats are stored separately from decode-side KV residency:

```text
(request_id, layer_name, retrieval_group_id)
  -> stats tensor [num_prefill_logical_pages, stats_bytes]
```

The prefill worker sends all retrieval page stats during the initial P/D
handoff. Decode registers this tensor as a compact sidecar. The selector kernel
accepts an optional `[batch, max_logical_pages]` int64 pointer table:

```text
stats_ptr != 0:
  read max/min stats from compact sidecar row
stats_ptr == 0:
  fall back to reading stats from the local KV page layout
```

The current pointer table only fills sidecar pointers for remote pages covered
by the sidecar. Local pages use the existing KV-page stats path. This is a
temporary compatibility choice because decode-generated tokens may share the
last prefill page or create later decode-local pages whose stats are updated in
the local KV page rather than in the sidecar.

Selector page ranges use historical KV length, equivalent to
`retrieval_context_len - 1`, matching the selector kernel's
`length_per_sample[bi] - 1` convention. This prevents the current query slot
from requiring a sidecar entry.

### Remote Request Path

The optimized target path is GPU-side request submission:

```text
decode GPU attention/selector
  -> writes batched miss-page requests to prefill-visible queue
prefill GPU service kernel
  -> polls queue
  -> gathers requested pages into contiguous buffers
  -> writes or sends pages to decode-side fill buffers
decode GPU continuation
  -> waits for completion
  -> computes miss-page attention
  -> merges partial softmax state
```

The first implementation does not need to start here. A host-orchestrated path
is useful for validating metadata, correctness, and cache lifecycle before
moving the request queue and service loop fully onto GPUs.

## Implementation Phases

### Phase 0: Baseline and Invariants

Purpose: make the current behavior explicit and define observability baselines.

Initial implementation status:

- Runtime request-plan logging is available from the P2P connector with
  `LSERVE_UNIFIED_KV_DEBUG=1` or `LSERVE_PD_DEBUG=1`.
- Each LServe request-plan log reports retrieval logical pages, decode-local
  retrieval pages, remote retrieval pages, retrieval transfer pages/bytes,
  streaming physical pages, and streaming transfer bytes.
- `.sisyphus/test/analyze_lserve_unified_kv_phase0.py` parses those logs and
  estimates retrieval transfer savings for `all`, `stride`, `recent`, and
  `score_topk` warm policies.
- Correctness baseline runs are intentionally deferred for now.

Tasks:

- Document current streaming/retrieval split and P/D transfer behavior.
- Add debug logging that reports per request:
  - retrieval logical pages;
  - retrieval physical pages allocated on decode;
  - streaming physical pages allocated on decode;
  - bytes transferred for retrieval and streaming KV.
- Add an offline analyzer for existing LongBench logs to estimate potential
  decode-memory savings under top-k retrieval residency policies.

Exit criteria:

- We can quantify retrieval KV memory and transfer volume per request.
- We can estimate transfer savings for candidate warm-page policies from logs.

### Phase 1: Explicit Retrieval Residency Metadata

Purpose: replace mock block reuse with real logical residency tracking.

Initial implementation status:

- Added `vllm/v1/lserve_unified_kv.py` with retrieval page state, explicit
  `REMOTE`/`LOCAL_READY` metadata, and shared warm-page selection helpers.
- Decode-side retrieval allocation can be enabled with
  `LSERVE_UNIFIED_KV=1` and `LSERVE_UNIFIED_KV_DECODE_RESIDENCY=1`.
- Remote retrieval pages are represented by the dedicated invalid block id
  `-1` in decode-side logical block tables. This is only metadata for later
  miss handling; current attention kernels must not dereference those entries
  until Phase 3/4 adds remote fetch or remote-page filtering.
- The prefill side should not enable `LSERVE_UNIFIED_KV_DECODE_RESIDENCY`,
  because prefill remains the authoritative owner of full retrieval KV.

Tasks:

- Add decode-side retrieval page metadata for each request/layer.
- Represent non-local retrieval pages explicitly as `REMOTE`.
- Ensure block allocation only consumes physical pages for `LOCAL_READY` pages.
- Update LServe metadata construction so kernels can receive:
  - local block ids for resident pages;
  - remote-page state or a selected-page mask;
  - logical-to-remote mapping for miss requests.
- Keep the existing full-transfer path available behind a feature flag.

Implementation notes:

- Do not use physical block id 0 for remote pages.
- If an invalid block id is needed in tables, use a dedicated sentinel such as
  `-1` and guard every consumer before it reaches pointer resolution.
- Start with retrieval pages only. Streaming pages should remain unchanged.

Exit criteria:

- Decode can allocate only a selected subset of retrieval pages.
- Metadata accurately distinguishes local and remote retrieval pages.
- Existing P/D full-transfer behavior still works when Unified KV is disabled.

### Phase 2: Initial Warm-Page Selection and Partial Transfer

Purpose: make prefill transfer only selected retrieval pages to decode.

Initial implementation status:

- Added deterministic warm-page policies shared by producer and consumer:
  `all`, `stride`, `recent`, and `score_topk`.
- `score_topk` currently accepts scores through the helper API, but the
  prefill attention-score extraction is not wired yet. Without scores it falls
  back to the recent-page policy.
- The P2P connector metadata now carries selected retrieval logical page ids
  per retrieval KV group.
- LServe retrieval raw-page gather/scatter now uses selected retrieval pages
  when `LSERVE_UNIFIED_KV=1`; streaming transfer remains unchanged.
- In the LServe P/D path, the effective retrieval KV handoff covers the full
  prompt. Any scheduler-side synthetic final-token prompt-extend bookkeeping
  must not be used to shrink the Unified KV warm-page range.
- The default policy is `all`, so full-transfer P/D behavior is preserved
  unless a partial warm policy is explicitly configured.
- Partial policies such as `stride`, `recent`, or `score_topk` should be used
  together with decode-side residency (`LSERVE_UNIFIED_KV_DECODE_RESIDENCY=1`)
  so pages omitted from transfer are also represented as remote on decode.

Tasks:

- Add a warm-page selection policy interface.
- Implement simple policies first:
  - `all`: current behavior;
  - `stride`: deterministic subset for debugging;
  - `score_topk`: top-k pages by prefill score when scores are available.
- Extend P/D connector metadata to include:
  - selected retrieval logical page ids;
  - corresponding prefill physical block ids;
  - remote mapping for untransferred pages.
- Update producer gather and consumer scatter so retrieval transfer uses
  selected page ids instead of all block ids.
- Keep streaming transfer unchanged.

Exit criteria:

- Decode receives only the selected retrieval pages.
- Decode metadata can identify every non-transferred retrieval page as REMOTE
  and can form a remote request key for it. The prefill side remains the
  authoritative owner of the logical-to-physical block mapping.
- With `all`, results match current full-transfer P/D behavior.
- With deterministic partial policies, allocation and transfer volume decrease.

### Phase 3: Correct Host-Orchestrated Remote Fetch

Purpose: validate end-to-end remote miss handling before GPU-side queues.

Initial implementation status:

- The P2P connector now exposes a host-orchestrated fetch primitive:
  `request_lserve_remote_pages(...)` for staged pages and
  `fetch_lserve_remote_pages(...)` for caller-owned scatter.
- Decode sends a small request tensor to prefill with:
  - fetch sequence id;
  - fetch kind. Only full KV page fetch (`kind=0`) is supported now;
    selector stats fetch (`kind=1`) has been removed;
  - layer ordinal;
  - retrieval KV group id;
  - missing logical page ids.
- Prefill runs a host service loop when
  `LSERVE_UNIFIED_KV=1` and `LSERVE_UNIFIED_KV_FETCH_MODE=host`. The service
  loop polls active request ids, decodes fetch requests, maps logical page ids
  through the prefill-side block table, gathers raw retrieval pages, and sends a
  response tensor back to decode.
- Decode attention now collects selected remote retrieval pages after sparse
  page selection, requests them synchronously, stages the returned raw pages in
  decode GPU memory, and builds a temporary K/V pointer table that references
  both local KV pages and staged remote pages.
- The fetched pages are currently temporary staged tensors, not installed into
  long-lived decode KV cache blocks. That keeps Phase 3 simple but means there
  is no reuse, LRU, or duplicate suppression yet.
- P2P outgoing PUT operations are serialized per remote peer because the
  initial KV/stats transfer and remote page responses can otherwise share the
  same ZMQ socket/NCCL communicator concurrently.

Tasks:

- Keep the decode-side miss collector after sparse page selection.
- For selected remote pages, issue a batched remote fetch request through the
  host-orchestrated path.
- Reuse existing P2P connector page gather utilities where possible.
- Stage fetched pages in decode memory and pass them to attention through a
  temporary pointer table.
- Later, allocate decode physical pages for fetched retrieval pages and mark
  them `LOCAL_READY` so later steps can reuse them.
- Block before attention and run sparse attention over the selected local and
  staged remote pages.

This phase is intentionally not the final performance design. Its role is to
validate:

- logical page mapping;
- remote owner/block mapping;
- request lifecycle;
- temporary staged remote-page pointer tables;
- correctness against full-transfer P/D.

Exit criteria:

- A decode step can fetch missing retrieval pages from prefill.
- Fetched pages can be consumed by the current sparse attention step.
- Installing fetched pages into normal local blocks is deferred to the cache
  management phase.
- Correctness matches full-transfer P/D for the same selected sparse pages.

### Phase 3.5: Compact Selector Stats Sidecar

Purpose: remove selector-side remote stats fetch and decouple selector metadata
from retrieval KV page residency.

Current implementation status:

- Prefill sends all retrieval page stats during the initial P/D handoff using a
  compact sidecar tensor per `(request_id, layer_name, retrieval_group_id)`.
- Decode registers the stats sidecar and exposes
  `get_lserve_decode_all_page_stats(...)` to the attention backend.
- The selector extension now accepts an optional compact stats pointer table.
  A non-zero pointer reads stats from the sidecar; a zero pointer falls back to
  the local KV page's embedded stats.
- The attention backend fills sidecar pointers only for remote pages covered by
  the sidecar. Local pages use the existing KV-page stats path.
- Selector-side stats fetch has been deleted. If a remote page needs stats and
  the sidecar does not cover it, the decode path raises an error instead of
  issuing a late fetch.
- Selector page range accounting uses `retrieval_context_len - 1`, matching
  the selector kernel's historical-KV convention and avoiding current-query
  slot overreach.

Remaining work:

- Decide whether the final design should keep local pages on KV-page embedded
  stats or move decode-generated stats into a dynamically updated sidecar.
- If dynamic sidecar is chosen, add decode-side stats update kernels and
  sidecar capacity management.
- Add explicit logging/metrics for sidecar size, pointer table fallback count,
  and remote pages missing sidecar coverage.

### Phase 4: Deferred Miss Attention and Online Merge

Purpose: overlap resident-page computation with remote fetch while preserving
attention correctness.

Tasks:

- Modify or add LServe decode kernels to produce partial softmax state for
  resident pages:
  - row max;
  - exp sum;
  - weighted value sum.
- Add a miss-page attention kernel that computes the same partial state over
  fetched remote pages.
- Add an online softmax merge kernel.
- Define temporary buffers for partial state, sized by:
  - batch;
  - selected tokens;
  - retrieval heads;
  - head dimension;
  - layer.
- Ensure the layer does not advance to downstream computation until the merged
  attention output is ready.

Exit criteria:

- Resident attention can run before remote pages arrive.
- Miss-page attention can run after fetch.
- Merged output matches a single full selected-page attention within expected
  numeric tolerance.

### Phase 5: GPU-Side Request Queue

Purpose: remove steady-state host overhead from miss requests.

Tasks:

- Allocate GPU-visible request queues:
  - decode-to-prefill request queue;
  - prefill-to-decode completion queue or status table.
- Use CUDA IPC/UVA/P2P-accessible buffers for queues.
- Define queue record format:

```text
request_id_hash
layer_id
num_pages
logical_page_ids[]
decode_destination_slots[]
sequence_number
```

- Add memory ordering protocol:
  - producer writes payload;
  - producer publishes tail/valid flag with release semantics;
  - consumer reads valid flag with acquire semantics;
  - consumer writes completion after data is visible.
- Batch duplicate page requests within a decode step.
- Add overflow/backpressure behavior:
  - fallback to host path;
  - stall decode;
  - or reduce page budget.

Exit criteria:

- Decode can submit miss-page requests from GPU-visible memory.
- Prefill can observe requests without per-page host intervention.
- The host path remains available as a debug fallback.

### Phase 6: Prefill-Side KV Service

Purpose: serve remote retrieval pages efficiently from prefill GPU.

Tasks:

- Implement a prefill-side service loop.
- Start with a service thread launching gather/send kernels.
- Then evaluate a persistent kernel that polls the GPU-side request queue.
- Gather requested pages into contiguous staging buffers.
- Transfer pages to decode:
  - first using existing P2P/NCCL utilities;
  - then optionally using direct P2P remote writes if reliable and faster.
- Write completion records only after data is visible to decode.
- Track request lifecycle so prefill does not release remote KV before decode is
  done with the request.

Exit criteria:

- Prefill can serve multiple decode miss batches for an active request.
- Completion signaling is correct under concurrent requests.
- Remote KV lifetime is tied to decode completion.

### Phase 7: Decode Retrieval Cache Management

Purpose: make decode-side local retrieval capacity bounded and useful.

Tasks:

- Add a decode-side retrieval page cache capacity.
- Implement eviction policies:
  - LRU;
  - score-aware LRU;
  - pin initial warm pages;
  - pin recently fetched pages for N steps.
- Prevent eviction of pages currently used by an in-flight attention/merge.
- Add duplicate suppression:
  - if page is `FETCHING`, attach waiters instead of issuing another request;
  - if page is `LOCAL_READY`, reuse the local block.
- Add metrics:
  - hit rate;
  - miss rate;
  - pages fetched per token;
  - bytes fetched per token;
  - eviction count;
  - stall time waiting for remote pages.

Exit criteria:

- Decode memory remains bounded under long requests.
- Repeated page access benefits from local caching.
- Metrics identify whether Unified KV is helping or hurting latency.

### Phase 8: Prefetch and Scheduling Optimization

Purpose: reduce miss stalls and improve end-to-end throughput.

Tasks:

- Add prefetch policies:
  - adjacent pages around selected remote pages;
  - next-step prediction from recent page selector history;
  - high-score pages from prefill warm ranking;
  - layer-ahead prefetch when earlier layers reveal future needs.
- Batch requests across:
  - pages;
  - layers;
  - requests in the same decode step.
- Add request prioritization:
  - current-layer blocking pages first;
  - future prefetch pages second.
- Tune local cache budget and remote fetch budget independently.

Exit criteria:

- Remote miss stall time decreases versus Phase 7.
- Extra prefetch traffic does not erase decode memory savings.

### Phase 9: Persistent Kernel and Data-Plane Optimization

Purpose: reduce service latency and CPU involvement.

Tasks:

- Evaluate persistent kernel with a small SM reservation.
- Measure impact on prefill throughput under mixed prefill/decode load.
- Compare data movement options:
  - P2P remote global stores;
  - CUDA memcpy P2P launched from service thread;
  - NCCL send/recv;
  - NVSHMEM-like put/get if available;
  - architecture-specific async copy/TMA paths only when supported and proven.
- Add feature flags for each data plane.
- Keep a conservative fallback path for debugging and unsupported hardware.

Exit criteria:

- Persistent service improves miss latency or CPU overhead without materially
  degrading prefill throughput.
- The selected data plane is faster than the host-orchestrated baseline.

### Phase 10: Correctness, Robustness, and Benchmarking

Purpose: make the feature maintainable.

Tasks:

- Add unit tests for:
  - residency metadata state transitions;
  - remote mapping construction;
  - duplicate suppression;
  - eviction safety;
  - online softmax merge.
- Add integration tests for:
  - full-transfer compatibility;
  - partial warm transfer;
  - host remote fetch;
  - deferred miss attention merge.
- Add debug modes:
  - force all pages remote;
  - force deterministic miss set;
  - compare merged output to full selected-page attention;
  - checksum fetched pages.
- Benchmark:
  - decode memory reduction;
  - initial transfer reduction;
  - remote hit/miss rate;
  - per-token latency;
  - throughput under multi-request load;
  - LongBench quality.

Exit criteria:

- The feature can be disabled cleanly.
- Correctness can be compared against current full-transfer P/D.
- Performance regressions are visible through metrics.

Current validation assets:

- `.sisyphus/test/submit_lserve_unified_kv_remote_stats.sbatch` runs baseline
  and Unified KV LongBench validation for one task, currently defaulting to
  `2wikimqa`.
- `.sisyphus/test/verify_lserve_unified_kv_remote_stats.py` compares baseline
  and Unified KV outputs or JSONL predictions.
- `.sisyphus/test/longbench/setup_kv_page_selector_only.py` builds only
  `omniserve_backend.fused_attention_selector` for selector-side iteration.
- Useful log checks:
  - `kind=0` fetch requests/responses should appear for remote KV pages.
  - `kind=1` stats fetch should not appear; selector stats must come from the
    decode sidecar.

## Suggested Feature Flags

```text
LSERVE_UNIFIED_KV=0/1
LSERVE_UNIFIED_KV_DECODE_RESIDENCY=0/1
LSERVE_UNIFIED_KV_WARM_POLICY=all|recent|stride|score_topk
LSERVE_UNIFIED_KV_WARM_PAGE_BUDGET=<int>
LSERVE_UNIFIED_KV_WARM_TOPK_TOKENS=<int>
LSERVE_UNIFIED_KV_SCORE_TOPK_FILE=<path>
LSERVE_UNIFIED_KV_STRIDE=<int>
LSERVE_UNIFIED_KV_LOCAL_PAGE_BUDGET=<int>
LSERVE_UNIFIED_KV_FETCH_MODE=host|gpu_queue
LSERVE_UNIFIED_KV_SERVICE_MODE=thread|persistent_kernel
LSERVE_UNIFIED_KV_ATTENTION_MODE=blocking_fetch|deferred_merge
LSERVE_UNIFIED_KV_STATS_MODE=sidecar|dynamic_sidecar
LSERVE_UNIFIED_KV_PREFETCH_POLICY=none|adjacent|score|history
LSERVE_UNIFIED_KV_RECORD_METRICS=0/1
LSERVE_UNIFIED_KV_MISS_RATE_FILE=<path>
LSERVE_UNIFIED_KV_FETCH_LATENCY_FILE=<path>
LSERVE_UNIFIED_KV_DEBUG=0/1
LSERVE_UNIFIED_KV_CHECKSUM=0/1
```

## Iterative Optimization Strategy

Start with correctness, then remove bottlenecks one by one:

1. **Correct metadata**: explicit local/remote state, no fake block reuse.
2. **Partial transfer**: only selected warm pages move during initial P/D handoff.
3. **Blocking remote fetch**: validate true remote retrieval with simple control.
4. **Compact selector stats**: keep selector metadata resident on decode and
   remove selector-side stats fetch.
5. **Decode cache install**: install fetched pages into a bounded local page
   pool instead of staging them only for one attention call.
6. **Deferred merge**: overlap resident attention with remote fetch.
7. **GPU queue**: remove host from steady-state miss submission.
8. **Persistent service**: reduce prefill-side response latency.
9. **Cache and prefetch**: reduce miss frequency.
10. **Data-plane tuning**: choose the fastest reliable transfer mechanism.

Each optimization should be guarded by a feature flag and compared to the prior
phase. Avoid implementing persistent kernel, direct remote writes, eviction, and
deferred merge all at once; debugging will be much harder if correctness,
transport, and cache policy change together.

## Main Risks

- **Attention correctness**: deferred merge requires preserving partial softmax
  state until miss-page attention finishes.
- **Memory overhead**: partial `m/l/o` buffers can be large. Their footprint must
  be included in decode memory accounting.
- **Synchronization**: GPU-side queues need correct memory ordering and
  completion signaling.
- **Request granularity**: one request per page is too expensive. Requests must
  be batched.
- **Stats consistency**: the current sidecar is initialized from prefill stats.
  Decode-local/generated pages currently fall back to embedded KV-page stats.
  A future all-sidecar design needs explicit decode-side stats updates.
- **Prefill interference**: a persistent service kernel may reduce prefill
  throughput if it consumes too many SMs or memory bandwidth.
- **Hardware dependence**: UVA/P2P behavior, remote atomics, and copy engines
  vary by platform. Always keep a portable fallback path.

## Recommended First Milestone

The first milestone is now:

```text
Phase 1 + Phase 2 + Phase 3 + Phase 3.5 with blocking remote fetch
```

This milestone proves the most important system invariant: decode can allocate
only a subset of retrieval KV, keep selector stats resident on decode, fetch
missing pages from prefill, and reproduce the full-transfer P/D result for the
same sparse page selection. After that, local cache installation/LRU, deferred
merge, and GPU-side request queues can be added as performance optimizations
rather than correctness prerequisites.
