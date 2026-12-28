# Implementation Plan: Zero-Wave-Quantization Hot-Page Writeback for UKV NVLS (Shared 4-CTA P-Side + Sharded 8–16 CTA D-Side Push in `[wait_completion_L]`)

- **Date**: 2026-12-05
- **Target Model / Topology**: GLM-5.1-FP8 (`78L`, `PP2 × TP4`, `PageRows=16`, `656 B/row`, `10,496 B/page`, `conserve_pool=True`, `FullStepGraph`, `4P → 4D` `cuMulticast` NVLS)
- **Base Worktree / Branch**: `/dockerdata/wt-ukv-nvls-opt` (branch `ukv-nvls-opt`, already contains verified Step 1+2: zero-spill `256t` 3-stage `ukv_peer_fetch_nvls_fast_p16_kernel<true, 256>`, `0xFFFF` whole-page fast path, and P-local `UkvPushRing`)
- **Recommended Dev Branch**: Commit current verified Step 1+2 changes on `ukv-nvls-opt`, then branch `ukv-nvls-hot-wb` (or work directly in a new worktree `/dockerdata/wt-ukv-nvls-hot-wb`).

---

## 0. Motivation & Quantitative Goals

From `pd_dsv4_run/fig_glm51_149k_cache_ablation_20261204.pdf` (`r=12%`, `TokBuf=1024`, GLM-5.1 149K):
- Current static warm-page policy (`Static + TokBuf 1024`, no writeback): **E2E miss rate `12.7%`** (online `13.19%`), Fetch **`12.7 MB/req-step`** (online `22.21 MB` incl. MTP), Async WB `0 MB`.
- Target dynamic hot-page policy (`Hot Page K=4, rel=1.5 + TokBuf 1024`):
  - **E2E miss rate**: drops **`12.7% → 6.0%`** (`-53%`, beating HiSparse DP8's `6.83%–6.99%`).
  - **Fetch payload**: drops **`12.7 → 8.2 MB/req-step`** (`-35.4%`).
  - **Async writeback volume**: only **`2.9 MB/req-step`** (`~37 KiB/req/layer ≈ 3.6 pages/req/layer`; after 4-way TP sharding, only **`~5–6` pages / `~60 KiB` per D rank per layer** at `P=40`, and `~40–60` pages at `bs=64`).

### Hard Architectural Constraints (Non-Negotiable)
1. **Zero extra P-side SMs**: P-side Fetch and Writeback **share the exact same 4 CTAs** (`persistent_ctas = 4`, `0` stack spill). No 5th writeback CTA.
2. **Zero Decode Wave Quantization**: Writeback kernel on D GPUs **MUST NOT** overlap with any 78-SM Decode compute kernel (`FlashMLA`, `QKV/O proj`, `MoE GEMM`) OR with cooperative `ukv_detect_publish_map_p16_kernel` (`gridDim = bs`, `cudaLaunchAttributeCooperative = 1`).
3. **100% `FullStepGraph` Compatible**: Zero per-layer D2H readbacks, zero per-layer CPU admission scheduling, zero CUDA Graph recapture.
4. **4-Way Sharded Symmetric Writeback (`D_c → P_c`)**: Eliminate TP0 bottleneck and 4× duplicate writebacks by mapping each Prefill GPU `p` to a unique Decode TP rank `owner_tp = p % tp_size` (`D4→P0, D5→P1, D6→P2, D7→P3`).

---

## 1. End-to-End Architecture

### 1.1 Decode Timeline & Zero-Wave-Quantization Scheduling Window (`L - 1` Delayed Swap inside `[wait_completion_L]`)

Inside each CSA layer `L` of `FullStepGraph`:

```text
Main Stream:  [p2p_bcast_L] -> [DPM_L (coop, bs CTAs)] --(ev_dpm_L)--> [wait_completion_L (1 CTA, ~7-35 us)] --(ev_join_L)--> [FlashMLA_L (78 SMs)] -> [O_proj / MoE (78 SMs)]
                                                              \                                                    ^
WB Side Stream:                                                `-> [ukv_hot_swap_and_push_wb(L-1) (8-16 CTAs, ~1.5-3.5 us)] -'
```

**Why `L - 1` delayed swap anchored strictly inside `[wait_completion_L]` satisfies EVERY correctness & performance invariant simultaneously:**
1. **Safe to overwrite victim**: `FlashMLA_{L-1}` has already completed, so `kv_cache[L-1, victim_phys_block]` is no longer being read.
2. **Promoted whole page still intact in staging**: The Decode staging arena is already double-buffered by layer parity (`staging[0]` for even layers, `staging[1]` for odd layers). While `Fetch_L` writes into `staging[L & 1]`, `staging[(L-1) & 1]` still holds layer `L-1`'s fetched `0xFFFF` whole pages untouched until `DPM_{L+1}` begins!
3. **Mathematically zero wave quantization**:
   - Forked **after** `DPM_L` (so zero conflict with cooperative `DPM_L` even at `bs = 64`).
   - Runs concurrently ONLY with `ukv_wait_completion_in_graph_kernel` (`1` non-cooperative CTA → **77 SMs idle**!).
   - Uses **`wb_ctas = min(16, max(4, max_wb_pages_per_rank))`** (`8–16` CTAs on H20-3e → `~235–373 GB/s` TX, completing `60 KiB` in `~1.5 µs` and `600 KiB` in `~3.2 µs`).
   - **Joined strictly BEFORE `FlashMLA_L`** → 100% exited before any 78-SM compute kernel launches; never extends the critical path because `1.5–3.5 µs ≪ wait_completion_L (7–35 µs)`.
4. **Full-duplex NVLink utilization**: During `wait_completion_L`, Fetch flows `P → D` (D's RX), while Writeback flows `D_c → P_c` (D's TX, completely idle opposite direction of NV18 full-duplex!).
5. **Natural 78-layer cross-rank visibility slack**: Layer `L-1` will not be fetched again until `Step t+1` (`78` layers / `~30+ ms` later). During those `30+ ms`, `P_c`'s shared 4-CTA kernel commits the `~1.5 µs` local writeback thousands of microseconds before `TP0` can ever re-fetch that victim page!
6. **Last layer (`L = num_layers - 1`)**: Flush layer `77`'s swap+push once in the graph epilogue right after `FlashMLA_77` / during the final AllReduce / before step-end sync (non-78-SM window).

---

### 1.2 P-Side Data Structure & Shared 4-CTA Preemptible Micro-Window Kernel

#### A. New P-Local Ring (`csrc/unified_kv_mark.cuh` & `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`)
- In `FetchControl` (128 B struct, currently has 104 B unused padding):
  - Add `uint32_t wb_push_seq;` and `uint32_t wb_consumed_seq;` (keeps `sizeof(FetchControl) == 128`).
- Define `UkvWritebackPushRing` allocated in **P-local HBM** (`UKV_WB_PUSH_RING_SLOTS = 4` slots, IPC-exported ONLY to `owner_tp = producer_idx % tp_size`):
  ```cpp
  constexpr int UKV_WB_PUSH_RING_SLOTS = 4;
  constexpr int UKV_WB_PUSH_MAX_ENTRIES = 128;  // covers bs=128/4 * K=4 = 128 pages/slot

  struct alignas(16) UkvWbPushEntry {
    uint64_t prefill_request_id;
    uint32_t request_generation;
    uint32_t victim_logical_page_id;
    uint32_t incoming_logical_page_id;
    uint32_t pad0;
  };  // 24 B (or pad to 32 B)

  struct alignas(128) UkvWbPushSlot {
    uint32_t publish_seq;          // monotonic 1-based doorbell (st.release.sys)
    uint32_t layer_index;
    uint32_t entry_count;
    uint32_t required_fetch_seq;   // Fetch seq of layer L-1 that fetched incoming pages
    uint32_t pad0[28];
    UkvWbPushEntry entries[UKV_WB_PUSH_MAX_ENTRIES];
    // Contiguous victim page payloads pushed directly by D_c into P-local HBM:
    // 128 * 10,496 B = ~1.28 MiB/slot -> 4 slots = ~5.2 MiB total per P GPU!
    uint8_t payloads[UKV_WB_PUSH_MAX_ENTRIES * 10496];
  };
  ```
  - Total memory footprint per P GPU: only **`~5.2 MiB`**!

#### B. Shared 4-CTA Scheduler inside `ukv_peer_fetch_nvls_fast_p16_kernel<true, 256>`
Maintain per-kernel state: `fetch_round = 1`, `wb_round = 1`, `wb_cursor = 0` (micro-window progress within current `wb_slot`), `last_completed_fetch_seq = 0`:

1. **Fetch ALWAYS checked first** (`slot->publish_seq >= fetch_round`):
   - If ready → execute full Fetch round as today, update `last_completed_fetch_seq = fseq`, immediately loop back to check next Fetch.
2. **Writeback micro-window checked ONLY when Fetch is idle**:
   - Check `wb_slot->publish_seq >= wb_round`.
   - **Deadlock-free ordering guard**: If `ukv_completion_reached(last_completed_fetch_seq, wb_slot->required_fetch_seq)` is FALSE → **DO NOT SPIN**; immediately return to Fetch check!
   - When ready, all 4 CTAs cooperate to process **one micro-window of `kWbMicroWindow = 4` entries** (`[wb_cursor, min(wb_cursor + 4, entry_count))`):
     - Each CTA `b ∈ {0, 1, 2, 3}` handles entry `e = wb_cursor + b`:
       1. Look up request slot (`ukv_lookup_request_slot_cg`) and validate generation & layer bounds.
       2. Read `incoming_phys_block = block_rows[incoming_row]` (must be `>= 0`) and verify `block_rows[victim_row] == UKV_ROW_OWNED_BY_DECODE`.
       3. **Pure P-local HBM→HBM copy**: all 256 threads of CTA `b` copy `10,496 B` (`656 uint4`) from `wb_slot->payloads[e]` to `packed_base + incoming_phys_block * frame_stride + layer_offset` (`~0.8 µs`!).
       4. Thread 0 of CTA `b` runs `__threadfence()` and swaps metadata:
          - `block_rows[victim_row] = incoming_phys_block;`
          - `block_rows[incoming_row] = UKV_ROW_OWNED_BY_DECODE;`
          - Increment `row_epochs[victim_row]` and `row_epochs[incoming_row]` (even → odd → even, keeping host readback APIs 100% compatible).
          - If `swapped_block_ring != nullptr` (producer APC enabled), append `(layer_index, incoming_phys_block)` to eviction ring (reuse existing helper).
     - **Micro-window barrier**: 4 CTAs synchronize via `slot_wb_done_count` (`~0.2 µs` local GPU atomic), advance `wb_cursor += 4`.
     - If `wb_cursor >= entry_count`: last CTA releases `consumer_controls[owner_tp]->wb_consumed_seq = wb_round` via `st.release.sys`, resets `wb_cursor = 0`, increments `wb_round`.
     - **Immediately jump back to top of loop to check Fetch doorbell!**
   - **Worst-case Fetch HoL bound**: `<= 1.5–2.0 µs` (only 1 single 4-page local HBM micro-window!).
   - **Zero device-side metadata race**: Fetch and Writeback are strictly mutually exclusive on the same 4 CTAs!

---

### 1.3 D-Side GPU-Resident `Hot K=4, rel=1.5` Policy & `ukv_hot_swap_and_push_wb_kernel`

#### A. Per-Request / Per-Layer Device Heat & Swap Tables (Graph-Static Buffers)
Allocated once per Decode worker in `PeerFetchSession` / `WorkerStagingWorkspace` (fixed max shape `[num_layers, max_batch_requests, max_pages_per_request]` or indexed by `req_slot`):
- `page_heat_fp16[num_layers, max_reqs, max_pages]` (`uint16` / `half`, e.g., `78 × 64 × 4096 × 2 B ≈ 40 MiB` — tiny on 141 GiB H20!).
- `page_last_step[num_layers, max_reqs, max_pages]` (`uint32` lazy-decay step stamp — exact same lazy exponential decay `0.7^Δt` as `HotPolicy.decay_table()` in `worker_lru.py:87-118`, **O(touched pages) instead of O(all pages)**!).
- `protected_sink_pages` (`int`, e.g., first 2 pages never evicted, matching `WorkerLRU`).
- `layer_swap_buf[2]` (double-buffered by `L & 1`, fixed shape `[max_reqs, K=4]`): holds for each accepted swap:
  - `incoming_logical_page`, `victim_logical_page`, `victim_phys_block`, `staging_whole_slot`, `prefill_request_id`, `request_generation`, `producer_slot`.
- `layer_swap_count[2]` (`int32`, atomic counter per layer parity).

#### B. Widening & Swap Selection inside `ukv_detect_publish_map_p16_kernel` (`unified_kv_peer_fetch.cu`)
1. Lift `TORCH_CHECK(full_pages_per_request <= 0)` when `hot_wb_enabled` (`K = 4`).
2. Inside each request CTA (which ALREADY has all touched local + remote pages and per-page token hit counts in SMEM!):
   - Lazily decay & increment `page_heat` for every touched page (local and remote): `h = h * decay_lut[min(step - last_step, 63)] + hit_cnt`.
   - Select top-`K` (`K = 4`) remote miss pages by `(heat, -logical_page_id)` (deterministic tie-break across all 4 TP ranks!).
   - Scan resident local pages (`block_table[r, p] >= 0`, `p >= protected_sink_pages`) in parallel across the CTA's 512 threads to find the `K` coldest resident victims (with lazy decay applied to `page_heat`).
   - Pair `i = 0..K-1`: accept swap iff `remote_heat[i] > rel_threshold * victim_heat[i]` (`rel_threshold = 1.5`).
   - For each accepted swap:
     - Widen `s_masks16[miss_idx] = 0xFFFF` (`kFullMask16`)! *(Existing DPM Phase 2 already reserves a whole-page-aligned `staging_whole_slot` when `m16 == kFullMask16`, and our Step 1+2 P-side kernel ALREADY has the `0xFFFF` `10.5 KiB` contiguous burst path!)*
     - Append the swap tuple into `layer_swap_buf[L & 1]`!
   - **Zero cross-TP sync needed**: Because `topk_indices` is already broadcast bit-identically across TP0..3 via `ukv_p2p_bcast_i32` and `page_heat` starts identically initialized after handoff, all 4 TP ranks make **100% deterministic identical swap decisions**!

#### C. `ukv_hot_swap_and_push_wb_kernel<<<wb_ctas, 256>>>` (Anchored inside `[wait_completion_L]`)
Launched on a dedicated `wb_stream` with CUDA Graph edges:
- `wb_stream.wait_event(ev_dpm_L)` (starts AFTER cooperative `DPM_L` finishes)
- `main_stream.wait_event(ev_wb_L)` (joined BEFORE `FlashMLA_L` starts, right after `wait_completion_L`)

What `ukv_hot_swap_and_push_wb_kernel` executes for layer `L - 1` (`prev_parity = (L - 1) & 1`, `N = layer_swap_count[prev_parity]`):
1. **Early exit** if `N == 0` (`< 0.3 µs`).
2. **Wait for P-side ring slot space (only on `owner_tp` shard)**:
   - Count `my_cnt` = entries where `producer_slot % tp_size == tp_rank`.
   - If `my_cnt > 0`: thread 0 of CTA 0 checks `(wb_push_seq + 1 - ld.acquire.sys(wb_consumed_seq)) <= 4` (guaranteed non-blocking because `P_c` had 78 layers / ~30 ms to retire the previous lap!).
3. **Phase 1 — Victim Push (`D_c → P_c`, parallel across `wb_ctas = 8..16`, `1` CTA per victim page)**:
   - Each CTA claims an entry `i` with `producer_slot % tp_size == tp_rank`:
     - Copies `10,496 B` (`656 uint4`) from `kv_cache[L-1, victim_phys_block]` directly into `P_c`'s `wb_slot->payloads[my_idx]` via coalesced posted NVLink `st.global.v4` (`8–16` CTAs → `~250–350 GB/s`, `60 KiB` takes `~0.5 µs`!).
     - Writes `wb_slot->entries[my_idx]`.
   - Last CTA completing `my_cnt` writes `wb_slot` header (`layer_index = L-1`, `entry_count = my_cnt`, `required_fetch_seq = prev_layer_fetch_seq[tp_rank]`), executes `fence.acq_rel.sys`, and rings `st.release.sys(&wb_slot->publish_seq, next_wb_seq)`.
4. **Phase 2 — Local Hot-Page Promotion (ALL 4 TP ranks, parallel across `wb_ctas = 8..16`)**:
   - Note: On `owner_tp`, CTA `b` finishes reading `kv_cache[L-1, victim_phys_block]` in Phase 1 before overwriting it in Phase 2 (`__syncthreads()` inside the SAME CTA — no grid sync needed if the same CTA handles both push and promote for entry `i`!!).
   - **CRITICAL SIMPLIFICATION**: Assign entry `i` (`0..N-1`) to CTA `i % wb_ctas`:
     - Step 2a (if `entry.producer_slot % tp_size == tp_rank`): CTA copies `kv_cache[L-1, victim_phys_block] → wb_slot->payloads[my_idx]`; `__syncthreads()`.
     - Step 2b (ALL TP ranks): same CTA copies `staging[prev_parity, staging_whole_slot] → kv_cache[L-1, victim_phys_block]` (`10,496 B`, pure local HBM→HBM, `~0.4 µs`!).
     - Step 2c (ALL TP ranks, thread 0): updates GPU `block_table[L-1, req, victim_logical_page] = -1` and `block_table[L-1, req, incoming_logical_page] = victim_phys_block`, and marks `page_heat` residency!
   - **ZERO `grid.sync()` required!** Every entry's victim-read → victim-overwrite dependency is resolved purely inside a single CTA via `__syncthreads()`!

---

## 2. Subtle Correctness & Lifecycle Edge Cases to Guard

1. **Request Installation / Removal / Preemption**:
   - On new request handoff: initialize `page_heat` for that request's `req_slot` on GPU (zeroed or seeded from `score_topk` warm scores).
   - Before `prefill_remove_request` / request eviction on Decode: drain all 4 `wb_consumed_seq == wb_push_seq` across TP0..3 (guarantees no in-flight writeback references a removed request).
   - Keep CPU `block_table_cpu` consistent on request preemption/archive: either read back the mutated `block_table` slice on request finish/preempt (cold path, once per request lifetime!) OR mirror swaps lazily in a host ring. Since steady-state `FullStepGraph` reads GPU `block_table` directly, zero per-step D2H is needed!
2. **Staging Arena Capacity**:
   - With `K = 4` whole pages/req/layer, update `_step_row_bound` in `full_step_graph.py:810` from `full_pages_per_request = 0` to `full_pages_per_request = config.hot_max_swaps` (`4`), adding at most `4 × 15 = 60` rows/req (`~38 KiB/req`) to staging reservation.
3. **Register Budget / Zero Spill Check**:
   - After adding the micro-window writeback path to `ukv_peer_fetch_nvls_fast_p16_kernel<true, 256>`, MUST run `cuobjdump --dump-resource-usage` and verify **`STACK: 0`** (keep the writeback helper `__noinline__` if needed so it does not inflate register pressure of the Fetch hot loop!).
4. **Feature Gate & Safe Rollback**:
   - Gate everything behind `UNIFIED_KV_NVLS_HOT_WB=1` (default `0` until validated), `UNIFIED_KV_NVLS_HOT_WB_CTAS` (default auto `min(16, max(4, ...))`), `UNIFIED_KV_HOT_MAX_SWAPS=4`, `UNIFIED_KV_HOT_THRESHOLD=1.5`, `UNIFIED_KV_HOT_DECAY=0.7`.

---

## 3. Phased Implementation & Verification Roadmap

### Phase 1: P-Side Shared 4-CTA Interleaved Fetch + Push-Writeback Kernel (1–2 days)
- **Files**:
  - `csrc/unified_kv_mark.cuh` (`wb_push_seq`, `wb_consumed_seq`)
  - `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` (`UkvWritebackPushRing`, `__noinline__` 4-CTA micro-window writeback helper inside `ukv_peer_fetch_nvls_fast_p16_kernel<true, 256>`, IPC export `prefill_nvls_wb_push_ring_ptr`)
  - `vllm/distributed/kv_transfer/kv_connector/v1/nixl/unified_kv_mps_worker.py` (export `wb_push_ring` IPC handle only to `owner_tp = p_idx % tp_size`)
- **Verification (Local 8×H20 in `tmux`)**:
  1. `cuobjdump --dump-resource-usage` confirms `ukv_peer_fetch_nvls_fast_p16_kernel<true, 256>` maintains `STACK: 0` (zero spill!).
  2. Standalone 8-GPU test: blast continuous 4P→4D Fetch (`463 KiB/P`) concurrently with continuous 4-way sharded `D_c → P_c` Push Writebacks (4–32 pages/round):
     - Verify **100% bit-exactness** of both fetched rows AND written-back pages (re-fetch previously written-back victim pages in next step and verify exact match!).
     - Verify **Fetch P99 inflation `< 2.0 µs`** (micro-window preemption working, zero HoL blocking, zero deadlocks even when `required_fetch_seq` is deliberately delayed!).

### Phase 2: D-Side GPU Hot-Page Policy (`DPM` Widening) + `ukv_hot_swap_and_push_wb_kernel` (2 days)
- **Files**:
  - `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`:
    - Lift `full_pages_per_request <= 0` in `ukv_detect_publish_map_p16_kernel` when hot-WB is active; add GPU lazy-decay heat update + top-`K` (`K=4, rel=1.5`) deterministic swap selection + `0xFFFF` widening.
    - Add `ukv_hot_swap_and_push_wb_kernel<<<wb_ctas, 256>>>` (`wb_ctas ∈ [8, 16]`, single-CTA victim-push → `__syncthreads()` → local promote → `block_table` update, zero `grid.sync()`).
- **Verification (Local 8×H20 in `tmux`)**:
  1. Multi-step (100 steps × 78 layers) 8-GPU conservation replay test: start with `r = 12%` resident pages, shift attention hot spots every 10 steps, verify:
     - All 4 TP ranks (`D4..D7`) keep **100% identical `block_table` and `kv_cache` contents**;
     - Every logical page across `P0..P3` and `D4..D7` remains **100% bit-exact** against golden KV with **strict pool conservation** (`B_P + B_D == L`, zero leaked or duplicated blocks);
     - **Wave-Quantization Audit**: run 78-CTA BF16 GEMM / FlashMLA immediately after the `[wait_completion_L]` Join barrier and confirm **0.00% slowdown (zero wave quantization)** vs. no-writeback baseline!
     - Confirm `ukv_hot_swap_and_push_wb_kernel` (`8–16` CTA) executes in **`~1.5–3.5 µs`**, completely hidden inside `wait_completion_L` (`D-e2e` delta `<= 0.5 µs` at same payload, and net **faster** once miss rate drops!).

### Phase 3: vLLM `FullStepGraph` & Lifecycle Wiring (1–2 days)
- **Files**:
  - `vllm/v1/unified_kv/peer_fetch.py` (open `wb_push_ring` IPC handle for `owner_tp`, allocate device `page_heat` / `layer_swap_buf`, add `drain_writebacks()` on request retire/preempt)
  - `vllm/v1/unified_kv/full_step_graph.py` (allow `conserve_pool` + `NVLS_HOT_WB` inside `FullStepGraph`, update `_step_row_bound(..., full_pages_per_request=K)`, wire `ev_dpm_L → wb_stream(L-1) → ev_join_L` before `FlashMLA_L`, plus epilogue flush for layer `77`)
  - `vllm/v1/unified_kv/sparse_mla_split.py` (wire eager fallback path & `ev_dpm_L`/`ev_join_L` hooks)
  - `vllm/v1/unified_kv/config.py` (add `UNIFIED_KV_NVLS_HOT_WB` & `UNIFIED_KV_NVLS_HOT_WB_CTAS` config flags)
- **Verification**:
  - Run `UNIFIED_KV_CONSERVE_POOL=0` & `conserve_pool=True` unit tests (`tests/v1/unified_kv/`).
  - Single-node `FullStepGraph` capture + 200-step decode test (confirm `0` graph recaptures, `0` faults, bit-exact logprobs vs. static baseline).

### Phase 4: 32-GPU `2P2D` GLM-5.1 `P=40` Online Validation
- Run 1 steady-state `P=40` run (`10–15 min`) with `UNIFIED_KV_NVLS_HOT_WB=1 UNIFIED_KV_LOG_MISS_STATS=1 UNIFIED_KV_NVLS_TRACE_DIR=...` (reuse existing HiSparse DP8 baseline; no need to re-run HiSparse).
- **Success Criteria**:
  1. E2E Miss Rate: `13.19%` → **`~6.0%–7.0%`** (matching/beating HiSparse DP8 `6.83%–6.99%`).
  2. P-side 78L pure transfer time: `1.724 ms` (original) / `1.052 ms` (Step 1+2) → **`~0.80–0.90 ms/step`** (beating HiSparse DP8 mean `1.073 ms` by `~20%` and straggler `1.377 ms` by `~38%`).
  3. Prefill TTFT: **`< 1%` delta** vs. no-WB baseline (zero extra P-side SM tax).
  4. Decode ITL: measurable reduction with **zero** FlashMLA/MoE wave quantization in Kineto trace.

---

## 4. Key Files & Starting Context for the Next Session

- **Already built & verified base**:
  - Worktree: `/dockerdata/wt-ukv-nvls-opt` (branch `ukv-nvls-opt`)
  - Extension: `/dockerdata/wt-ukv-nvls-opt/csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so`
  - Existing 8-GPU replay harness (easy to extend for Phase 1 & 2 verification): `/tmp/bench_paper_nvls_ablation.py`
  - Reference data:
    - Step 1+2 results: `/tmp/paper_nvls_ablation_20261204.json`
    - Cache policy ablation: `pd_dsv4_run/fig_glm51_149k_cache_ablation_20261204.pdf`
    - Online GLM-5.1 vs HiSparse baseline: `pd_dsv4_run/REPORT_ukv_vs_hisparse_miss_rate_and_fetch_kernel_breakdown_20261204.md`
- **Build & Execution Rules**:
  - Always use `/dockerdata/vllm-unified-memory-pool/.venv/bin/python` (never bare `python3`).
  - Always run GPU benchmarks/tests inside named `tmux` sessions with logs tee'd to `/tmp/*.log`.
  - Rebuild extension via: `cd /dockerdata/wt-ukv-nvls-opt/csrc/unified_kv_peer_fetch && CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST="9.0" /dockerdata/vllm-unified-memory-pool/.venv/bin/python setup.py build_ext --inplace`.
