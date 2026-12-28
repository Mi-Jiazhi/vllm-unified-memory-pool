/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * unified_kv_peer_fetch.cu — compact miss-page transfer from a Prefill engine
 * into a Decode engine's staging buffer on the same host, over CUDA IPC,
 * driven by an MPS-resident persistent kernel.
 *
 * The wire contract is one rule:
 *
 *     logical_page_ids[i] <=> staging[i]
 *
 * The Decode side submits a compact per-request list of missing logical pages.
 * The compact array position *is* the destination staging block, so no
 * page-to-staging map and no destination slot travel over the wire, and no
 * per-page request id is needed: the CSR offsets recover the owning request.
 * The Prefill side alone owns ``prefill_request_id -> logical page ->
 * physical block``.
 */

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include "../unified_kv_mark.cuh"
#include "../unified_kv_writeback.cuh"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

namespace py = pybind11;
namespace cg = cooperative_groups;

namespace {

__device__ __forceinline__ void ukv_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void ukv_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ int32_t ukv_ldg_cg_s32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ukv_ldg_cg_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ unsigned long long ukv_ldg_cg_u64(
    const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

bool ukv_pdl_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("UNIFIED_KV_PDL");
    return !(v != nullptr && std::strcmp(v, "0") == 0);
  }();
  return enabled;
}

bool ukv_token_rows_coop_fuse_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("UNIFIED_KV_TOKEN_ROWS_COOP_FUSE");
    return !(v != nullptr && std::strcmp(v, "0") == 0);
  }();
  return enabled;
}

bool ukv_device_supports_pdl(int dev) {
  static std::mutex mu;
  static std::unordered_map<int, bool> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(dev);
  if (it != cache.end()) {
    return it->second;
  }
  int major = 0;
  bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                    dev) == cudaSuccess) &&
            (major >= 9);
  cache[dev] = ok;
  return ok;
}

}  // namespace

#define CHECK_CUDA(call)                                                      \
  do {                                                                        \
    cudaError_t _e = (call);                                                  \
    TORCH_CHECK(_e == cudaSuccess, "CUDA error at ", __FILE__, ":", __LINE__, \
                ": ", cudaGetErrorString(_e));                                \
  } while (0)

#define CHECK_CU(call)                                                     \
  do {                                                                     \
    CUresult _e = (call);                                                  \
    if (_e != CUDA_SUCCESS) {                                              \
      const char* _msg = "unknown";                                        \
      cuGetErrorString(_e, &_msg);                                         \
      TORCH_CHECK(false, "CUDA driver error at ", __FILE__, ":", __LINE__, \
                  ": ", _msg);                                             \
    }                                                                      \
  } while (0)

// ---------------------------------------------------------------------------
// Static capacities. Every bound is checked; overflow faults, never truncates.
// ---------------------------------------------------------------------------

// Static per-event miss-page bound. The pre-submit eligibility check charges
// num_tokens * topk_width distinct pages (the worst case where every top-k
// selection of every row is a distinct remote page), so this constant caps
// the batch size the peer-fetch fast path serves: with a decode top-k width
// of 512 it must cover bs * 512 or the submit falls back to the host-mediated
// path (~30x TPOT). The compact plan dedups to roughly a quarter of the
// bound in practice; 32768 covers bs=64 at width 512 and costs 128 KiB in
// the FetchRequest block.
// 65536 covers the static miss-page bound (num_tokens x topk_width) through
// bs=128; at bs>64 the 32768 bound silently pushed the fetch to the
// host-mediated NIXL path.
// 262144 covers the bound through bs=482 at width 544 (the 2026-09 capacity
// sweep drives 280+ concurrent decode rows); each page-id slot costs 4 bytes
// in the FetchRequest block, so this costs 1 MiB.
constexpr int UKV_MAX_MISS_PAGES = 262144;
constexpr int UKV_MAX_PRODUCERS = 4;
constexpr int UKV_MAX_CONSUMERS = 4;
constexpr int UKV_REQUEST_TABLE_SLOTS = 2048;
using ukv_writeback::UKV_WRITEBACK_MAX_ENTRIES;
using ukv_writeback::WritebackDescriptor;
using ukv_writeback::WritebackEntry;
constexpr uint64_t UKV_EMPTY_REQUEST_ID = 0ull;
// A removed id inside another id's linear-probe run. Lookups step over it
// (it is neither their target nor EMPTY) and installs reuse the slot; an
// EMPTY there would end the run and orphan every id placed past it.
constexpr uint64_t UKV_TOMBSTONE_REQUEST_ID = ~0ull;
constexpr int UKV_PERSISTENT_CTAS = 3;
constexpr int UKV_PERSISTENT_THREADS = 128;
constexpr uint32_t UKV_TMA_MAX_BOX_ROWS = 256;
constexpr int32_t UKV_UNSELECTED_SLOT = -1;
// Pipelined copy modes (copy_mode 1/2): one page buffer per slot, up to
// UKV_PIPELINE_LOADS loads in flight, and a WAR distance of
// UKV_PIPELINE_SLOTS - UKV_PIPELINE_LOADS pages between a slot's store and
// its reuse. wait_group's PTX operand is an immediate, so the pacing bound
// UKV_PIPELINE_SLOTS - UKV_PIPELINE_LOADS - 1 is fixed at compile time.
constexpr int UKV_PIPELINE_SLOTS = 24;
constexpr int UKV_PIPELINE_LOADS = 23;
constexpr int UKV_PIPELINE_WAR = UKV_PIPELINE_SLOTS - UKV_PIPELINE_LOADS - 1;
// Pages resolved per batch by UKV_RESOLVE_BATCH parallel resolver threads.
// The per-page resolve is a chain of dependent global loads (~2us); running
// R resolvers concurrently overlaps their chains and amortizes the latency
// to ~1/R per page.
constexpr int UKV_RESOLVE_BATCH = 24;
constexpr int32_t UKV_ROW_OWNED_BY_DECODE = -2;
// A producer-APC ring entry packs the overwritten slot's conserved layer
// ordinal above its block id, keeping bit 31 clear for the -1 hole sentinel.
constexpr uint32_t UKV_SWAPPED_RING_BLOCK_BITS = 23;
constexpr uint32_t UKV_SWAPPED_RING_MAX_LAYERS = 256;
// How long the copy engine waits for an in-flight install before declaring
// UKV_FAULT_UNKNOWN_REQUEST_ID. The eager install flush lands when the
// producer's current step ends, so the bound must cover one long prefill
// step; the consumer's completion-wait bound (~12.8s) stays far above it.
constexpr uint64_t UKV_UNKNOWN_ID_RETRY_NS =
    12800000000ull;  // ~12.8s, covers one long prefill step
// How long a fetch waits for an in-progress row swap (odd/unstable epoch)
// before declaring UKV_FAULT_ROW_SWAP_TIMEOUT. The metadata transition is a
// handful of fenced stores and the host warm-mark path is three small copies,
// so 100ms is a generous bound; it stays far below the unknown-id budget so a
// dead writer is distinguishable from a missing request.
constexpr uint64_t UKV_ROW_SWAP_WAIT_NS = 100000000ull;  // ~100ms

// ---------------------------------------------------------------------------
// Shared structures (§3, §4)
// ---------------------------------------------------------------------------

struct alignas(128) FetchRequest {
  uint32_t fetch_seq;
  uint32_t layer_index;
  uint32_t request_count;
  // First staging slot this request's pages land in. The decode side
  // double-buffers the staging arena by layer parity, so the producer adds
  // this base to every compact page position when computing the destination
  // address. Zero means the first (legacy) half.
  uint32_t staging_slot_base;

  uint64_t prefill_request_ids[UKV_MAX_BATCH_REQUESTS];
  uint32_t request_page_offsets[UKV_MAX_BATCH_REQUESTS + 1];
  uint32_t logical_page_ids[UKV_MAX_MISS_PAGES];
  // copy_mode 9: bit r copies token row r of compact page i; the page's full
  // mask (ukv_full_row_mask) is the whole page.
  uint64_t row_masks[UKV_MAX_MISS_PAGES];
  // copy_mode 9 with token-addressed staging: compact page i's staged rows
  // are the event's tokens [staging_rows[i], staging_rows[i] + rows), token t
  // being row t % page_rows of staging slot staging_slot_base + t / page_rows.
  // Unused (and not read) with page-addressed staging.
  uint32_t staging_rows[UKV_MAX_MISS_PAGES];
};

constexpr uint32_t UKV_MASKED_PAGE_ROWS = 64;
// copy_mode 9 block size. sm_90 allocates registers per 4 warps, so 320
// threads cap a thread at 168 registers and 256 at 255.
#ifndef UKV_MASKED_THREADS
  #define UKV_MASKED_THREADS 256
#endif
// 656-byte fp8_ds_mla token rows (DeepSeek V3.2) in 16-byte vectors.
constexpr uint32_t UKV_MASKED_ROW_VECTORS = 41;

// Per-token page geometry of the copy_mode 9 engine. ``scale_bytes == 0`` is
// one contiguous row per token (DeepSeek V3.2 / GLM-5); otherwise a page
// holds the value rows of every token, then their scale rows (DeepSeek V4).
struct UkvRowLayout {
  uint32_t page_rows;
  uint32_t value_bytes;
  uint32_t scale_bytes;

  uint32_t payload_bytes() const {
    return page_rows * (value_bytes + scale_bytes);
  }
};
constexpr UkvRowLayout UKV_ROW_LAYOUT_MLA = {UKV_MASKED_PAGE_ROWS,
                                             UKV_MASKED_ROW_VECTORS * 16u, 0u};
constexpr UkvRowLayout UKV_ROW_LAYOUT_MLA_32 = {
    32u, UKV_MASKED_ROW_VECTORS * 16u, 0u};
constexpr UkvRowLayout UKV_ROW_LAYOUT_MLA_16 = {
    16u, UKV_MASKED_ROW_VECTORS * 16u, 0u};
constexpr UkvRowLayout UKV_ROW_LAYOUT_DSV4 = {16u, 576u, 8u};
// copy_mode 9 engine instantiations (the persistent kernel's template
// argument): 0 is not the row engine.
enum UkvMaskedLayout : int {
  UKV_MASKED_NONE = 0,
  UKV_MASKED_MLA = 1,
  UKV_MASKED_DSV4 = 2,
  // DeepSeek V4 pages through ukv_copy_candidate_rows.cuh
  // (UNIFIED_KV_PEER_FETCH_ROW_ENGINE=candidate), an instantiation of its own
  // so the production engine's code is unchanged.
  UKV_MASKED_DSV4_CANDIDATE = 3,
};

__host__ __device__ __forceinline__ uint64_t ukv_full_row_mask(int page_rows) {
  return page_rows >= 64 ? ~0ull : (1ull << page_rows) - 1ull;
}

// Prefill-private logical->physical rows for one request, installed over the
// low-frequency MPS pipe rather than over the per-step wire.
struct UkvRequestSlot {
  uint64_t prefill_request_id;
  int32_t num_pages;
  int32_t row_offset;
  uint32_t request_generation;
};

enum UkvWritebackStage {
  UKV_WB_VALIDATE,
  UKV_WB_COPY,
  UKV_WB_METADATA,
  UKV_WB_ACK,
  UKV_WB_STAGE_COUNT,
};

struct UkvWritebackTimingRecord {
  uint64_t writeback_seq;
  uint64_t required_fetch_seq;
  uint64_t first_seen_ns;
  uint64_t fetch_wait_begin_ns;
  uint64_t work_begin_ns;
  uint64_t done_ns;
  uint64_t dispatch_ns;
  uint64_t stage_ns[UKV_WB_STAGE_COUNT];
  uint64_t fetch_wait_checks;
  uint32_t descriptor_slot;
  uint32_t layer_index;
  uint32_t entry_count;
  uint32_t copied_entries;
  uint32_t committed_entries;
  uint32_t first_pending_fetch_seq;
  int32_t fault_code;
  int32_t fault_detail;
};

struct UkvWritebackTimingSlot {
  uint64_t sequence;
  uint64_t record_index;
};

struct UkvWritebackTimingCounts {
  uint64_t observed;
  uint64_t dropped;
};

// copy_mode 8's view of the engine (the ukv-peer-copy contract); embedded in
// UkvPersistentArgs so the engine reads it from the kernel's parameter space,
// as it does under the evaluator.
struct UkvCopyArgs {
  uint8_t* packed_base;
  uint8_t* staging_base;
  uint64_t packed_bytes;
  uint64_t staging_bytes;
  uint64_t frame_stride_bytes;
  uint32_t payload_bytes;
  uint32_t destination_slot_bytes;
  uint32_t* next_page_index;
  FetchControl* control;
};

struct UkvPersistentArgs {
  FetchRequest* request;        // shared with decode
  FetchRequest* snapshot;       // prefill-private
  FetchControl* control;        // shared with decode
  const UkvRequestSlot* slots;  // prefill-private request table
  int32_t* block_rows;          // prefill-private block-row slab
  uint32_t* row_epochs;         // one seqlock per block row, producer-side
  int64_t block_row_capacity;
  int32_t max_pages_per_request;
  int conserve_pool;
  uint32_t* layer_locks;  // [slots * num_layers], single writer
  uint8_t* packed_base;
  uint64_t packed_bytes;
  WritebackDescriptor* writeback_descriptors;
  uint64_t writeback_descriptor_bytes;
  uint32_t writeback_descriptor_slots;
  uint32_t writeback_entries_per_descriptor;
  uint8_t* writeback_scratch;
  uint64_t writeback_scratch_bytes;
  uint8_t* staging_base;  // decode staging, peer mapped
  uint64_t staging_bytes;
  const uint64_t* layer_offsets;
  int num_layers;
  uint64_t frame_stride_bytes;
  uint32_t payload_bytes;
  uint32_t destination_slot_bytes;
  int32_t* stop_flag;
  uint32_t* next_page_index;
  uint32_t* snapshot_seq;
  uint32_t* done_count;
  int use_tma;
  int copy_mode;
  // copy_mode 9: the engine's UkvMaskedLayout, and whether staged rows land
  // at FetchRequest::staging_rows (token-addressed staging) instead of at the
  // start of their compact page's slot.
  int masked_layout;
  int token_rows;
  uint32_t row_page_rows;
  // Page slots in the pipelined engines' shared-memory ring. Mode 6 fits it
  // to the page size; the other pipelined modes use UKV_PIPELINE_SLOTS.
  uint32_t pipeline_slots;
  UkvCopyArgs copy;
  uint32_t tma_tile_columns;
  // Optional per-stage cycle counters (UKV_DEBUG_TIMING); nullptr in
  // production. Slots: 0 leader wake, 1 snapshot, 2 steal+sync, 3 lookup,
  // 4 copy, 5 completion tail, 6 rounds, 7 pages.
  uint64_t* debug_times;
  UkvWritebackTimingRecord* writeback_timing_records;
  UkvWritebackTimingSlot* writeback_timing_slots;
  UkvWritebackTimingCounts* writeback_timing_counts;
  uint32_t* writeback_timing_ready;
  uint32_t writeback_timing_capacity;
  // Producer APC eviction ring (host-drained; nullptr when producer APC is
  // off). Layout in int32 elements: [0]=append cursor, [1]=dropped count,
  // [2]=host-published read cursor, [3..3+capacity)=block ids whose bytes a
  // completed writeback replaced. Writers wrap modulo capacity and drop with
  // a counter when the host falls a full lap behind; a -1 entry is a slot
  // the writer has reserved but not filled yet.
  int32_t* swapped_block_ring;
  uint32_t swapped_block_ring_capacity;
#if defined(UKV_ENABLE_TMA)
  const CUtensorMap* source_descriptors;  // [num_layers]
  const CUtensorMap* staging_descriptor;
#endif
};

// Per-round NVLS persistent fetch timing & payload record (64B, lock-free).
// Written by CTA 0 thread 0 AFTER completion_seq is released to all Decode GPUs
// so tracing adds zero latency to the decode critical path.
struct UkvNvlsTraceRecord {
  uint64_t copy_start_ns;  // %globaltimer before releasing snapshot_seq
  uint64_t copy_end_ns;    // %globaltimer after all CTAs complete
  uint64_t stamp;          // monotonic 1-based seq written last for torn check
  uint32_t snap_ns;        // snapshot_from_consumer duration (ns)
  uint32_t gather_ns;      // gather wait duration (ns; 0 in leader_only)
  uint32_t cmp_ns;         // compare duration (ns; 0 in leader_only)
  uint32_t total_pages;    // touched miss pages in FetchRequest
  uint32_t total_rows;     // exact miss token rows = sum popcount(row_masks)
  uint32_t fetch_seq;      // FetchRequest::fetch_seq
  uint32_t layer_index;    // layer ordinal
  uint16_t request_count;  // active requests in FetchRequest
  uint16_t dispatch_mode;  // 0 = NVLS multicast, 1+c = unicast consumer c
  uint32_t row_bytes;      // bytes per token row (e.g. 656 for Mistral-4)
  uint32_t pad0;           // reserved
};
static_assert(sizeof(UkvNvlsTraceRecord) == 64);

// Push-based P-local compact ring buffer for NVLS leader-only fast path
// (Step 2): Decode TP0 pushes compact 8 B/page entries directly into Prefill
// HBM via posted NVLink writes and rings slot->publish_seq, eliminating the
// 5+ us remote snapshot pull and CTA 0 -> CTA 1..3 serial wakeup.
constexpr int UKV_PUSH_RING_SLOTS = 4;
constexpr uint32_t UKV_PUSH_RING_MASK =
    static_cast<uint32_t>(UKV_PUSH_RING_SLOTS - 1);

struct alignas(128) UkvPushSlot {
  uint32_t publish_seq;        // monotonic 1-based doorbell (st.release.sys)
  uint32_t fetch_seq;          // FetchRequest::fetch_seq
  uint32_t layer_index;        // layer ordinal
  uint32_t request_count;      // active requests <= UKV_MAX_BATCH_REQUESTS
  uint32_t staging_slot_base;  // Decode staging double-buffer slot offset
  uint32_t total_pages;        // exact miss page count <= UKV_MAX_MISS_PAGES
  uint32_t pad0[26];
  uint64_t prefill_request_ids[UKV_MAX_BATCH_REQUESTS];
  uint32_t request_page_offsets[UKV_MAX_BATCH_REQUESTS + 1];
  uint32_t pad1;
  // Compact 8 B/page entry for PageRows == 16:
  //   bits [63:40]: logical_page_id (24 bits, max 16.7M pages)
  //   bits [39:16]: staging_row     (24 bits, max 16.7M staged tokens)
  //   bits [15: 0]: row_mask16      (16 bits)
  uint64_t packed_pages[UKV_MAX_MISS_PAGES];
};

struct alignas(128) UkvPushRing {
  UkvPushSlot slots[UKV_PUSH_RING_SLOTS];
};

__device__ __host__ __forceinline__ uint64_t
ukv_pack_push_page(uint32_t logical_page_id, uint32_t staging_row,
                   uint16_t mask16) {
  return (static_cast<uint64_t>(logical_page_id & 0xFFFFFFu) << 40) |
         (static_cast<uint64_t>(staging_row & 0xFFFFFFu) << 16) |
         static_cast<uint64_t>(mask16);
}

__device__ __host__ __forceinline__ void ukv_unpack_push_page(
    uint64_t packed, uint32_t* logical_page_id, uint32_t* staging_row,
    uint64_t* row_mask) {
  *logical_page_id = static_cast<uint32_t>(packed >> 40);
  *staging_row = static_cast<uint32_t>((packed >> 16) & 0xFFFFFFu);
  *row_mask = static_cast<uint64_t>(packed & 0xFFFFu);
}

// Phase 1: P-local push-based writeback ring for shared 4-CTA NVLS worker.
// Allocated in Prefill HBM (~5.2 MiB) and IPC-exported only to the single
// owning Decode TP rank (owner_tp = producer_idx % tp_size).
constexpr int UKV_WB_PUSH_RING_SLOTS = 4;
constexpr uint32_t UKV_WB_PUSH_RING_MASK =
    static_cast<uint32_t>(UKV_WB_PUSH_RING_SLOTS - 1);
constexpr int UKV_WB_PUSH_MAX_ENTRIES = 128;
constexpr uint32_t UKV_WB_PUSH_PAGE_BYTES = 16u * 656u;  // 10,496 B (656 uint4)

struct alignas(16) UkvWbPushEntry {
  uint64_t prefill_request_id;
  uint32_t request_generation;
  uint32_t victim_logical_page_id;
  uint32_t incoming_logical_page_id;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(UkvWbPushEntry) == 32);

struct alignas(128) UkvWbPushSlot {
  uint32_t publish_seq;         // monotonic 1-based doorbell (st.release.sys)
  uint32_t layer_index;         // layer ordinal
  uint32_t entry_count;         // <= UKV_WB_PUSH_MAX_ENTRIES
  uint32_t required_fetch_seq;  // Fetch seq that fetched incoming pages (0=none)
  uint32_t pad0[28];
  UkvWbPushEntry entries[UKV_WB_PUSH_MAX_ENTRIES];
  alignas(16) uint8_t payloads[UKV_WB_PUSH_MAX_ENTRIES * UKV_WB_PUSH_PAGE_BYTES];
};

struct alignas(128) UkvWritebackPushRing {
  UkvWbPushSlot slots[UKV_WB_PUSH_RING_SLOTS];
};

// Multi-consumer NVLS hardware multicast persistent engine arguments.
// One resident kernel (gridDim = persistent_ctas, no writeback CTA) serves up
// to UKV_MAX_CONSUMERS co-located Decode TP ranks simultaneously via
// multimem.st into mc_staging_base, with automatic per-round unicast fallback
// to consumer_unicast_staging[c] if consumers ever diverge or arrive partially.
struct UkvNvlsPersistentArgs {
  int num_consumers;
  FetchControl* consumer_controls[UKV_MAX_CONSUMERS];
  FetchRequest* consumer_requests[UKV_MAX_CONSUMERS];
  uint8_t* consumer_unicast_staging[UKV_MAX_CONSUMERS];
  uint8_t* mc_staging_base;
  uint64_t staging_bytes;
  FetchRequest* snapshot;  // prefill-private
  uint8_t* packed_base;
  uint64_t packed_bytes;
  const uint64_t* layer_offsets;
  int num_layers;
  uint64_t frame_stride_bytes;
  uint32_t payload_bytes;
  uint32_t destination_slot_bytes;
  int32_t* stop_flag;
  uint32_t* next_page_index;
  uint32_t* snapshot_seq;
  uint32_t* done_count;
  uint32_t*
      round_dispatch_mode;     // 0 = NVLS multicast, 1+c = unicast consumer c
  uint32_t* round_fetch_seqs;  // [UKV_MAX_CONSUMERS]
  uint64_t* nvls_stats;        // [19]: mc,mm,partial,total,+10 diag,+5 timers
  uint64_t gather_grace_ns;
  int token_rows;
  uint32_t row_page_rows;
  int fast_cmp;     // 1 = compare header+offsets only (when Decode syncs topk)
  int leader_only;  // 1 = only TP0 publishes FetchRequest; P broadcasts to all
                    // K
  UkvNvlsTraceRecord* nvls_trace_ring;  // nullptr when tracing disabled
  uint64_t* nvls_trace_cursor;          // monotonic count of written records
  uint64_t nvls_trace_mask;             // capacity - 1 (power of two)
  uint32_t row_value_bytes;             // bytes per token row
  uint32_t* nvls_clock_req;             // host->kernel 1-shot clock anchor req
  uint64_t* nvls_clock_val;             // kernel->host %globaltimer reply
  // Step 2 push-based P-local compact ring + per-slot counters.
  UkvPushRing* push_ring;
  uint32_t* slot_next_page;     // [UKV_PUSH_RING_SLOTS]
  uint32_t* slot_done_count;    // [UKV_PUSH_RING_SLOTS]
  uint32_t* slot_total_rows;    // [UKV_PUSH_RING_SLOTS]
  uint64_t* slot_copy_start;    // [UKV_PUSH_RING_SLOTS]
  int use_push_ring;            // 1 = poll push_ring directly across all CTAs
  uint32_t poll_ns;             // idle __nanosleep duration (ns)
  // Phase 1 shared 4-CTA push-based writeback ring + coordination words.
  UkvWritebackPushRing* wb_push_ring;
  uint64_t* wb_dispatch_word;       // P-local leader->follower consensus word
  uint32_t* wb_window_done_count;   // P-local 4-CTA micro-window barrier
  uint32_t* completed_fetch_seq;    // P-local last fully-completed fetch_seq
  uint64_t* wb_stats;               // [4]: rounds, entries, windows, total_ns
  int wb_owner_consumer;            // consumer index c in [0, K-1] owning WB
  int32_t* block_rows;              // mutable block_rows for P-side WB swap
  uint32_t* row_epochs;             // mutable row_epochs for P-side WB swap
  int32_t* swapped_block_ring;      // optional producer APC eviction ring
  uint32_t swapped_block_ring_capacity;
};

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ukv_fence_acq_rel_sys() {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ uint32_t ukv_acq_rel_sys_add_u32(uint32_t* address,
                                                            uint32_t value) {
  uint32_t prev;
  asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], %2;"
               : "=r"(prev)
               : "l"(address), "r"(value)
               : "memory");
  return prev;
}

__device__ __forceinline__ uint32_t
ukv_acquire_load_u32(const uint32_t* address) {
  uint32_t value;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(value)
               : "l"(address)
               : "memory");
  return value;
}

__device__ __forceinline__ uint32_t
ukv_relaxed_load_u32(const uint32_t* address) {
  uint32_t value;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
               : "=r"(value)
               : "l"(address)
               : "memory");
  return value;
}

__device__ __forceinline__ void ukv_release_store_u32(uint32_t* address,
                                                      uint32_t value) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(address), "r"(value)
               : "memory");
}

__device__ __forceinline__ uint32_t
ukv_acquire_gpu_load_u32(const uint32_t* address) {
  uint32_t value;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
               : "=r"(value)
               : "l"(address)
               : "memory");
  return value;
}

__device__ __forceinline__ uint64_t
ukv_acquire_gpu_load_u64(const uint64_t* address) {
  uint64_t value;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
               : "=l"(value)
               : "l"(address)
               : "memory");
  return value;
}

__device__ __forceinline__ void ukv_release_gpu_store_u32(uint32_t* address,
                                                          uint32_t value) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(address), "r"(value)
               : "memory");
}

__device__ __forceinline__ void ukv_release_gpu_store_u64(uint64_t* address,
                                                          uint64_t value) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(address), "l"(value)
               : "memory");
}

__device__ __forceinline__ uint32_t
ukv_acq_rel_gpu_add_u32(uint32_t* address, uint32_t value) {
  uint32_t prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev)
               : "l"(address), "r"(value)
               : "memory");
  return prev;
}

// CTA-scope acquire/release on shared memory, for the cross-warp credit
// handshake in copy_mode 7 (the .sys/global variants above cannot address
// shared memory).
__device__ __forceinline__ uint32_t
ukv_shared_acquire_load_u32(const uint32_t* address) {
  const uint32_t smem =
      static_cast<uint32_t>(__cvta_generic_to_shared(address));
  uint32_t value;
  asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];"
               : "=r"(value)
               : "r"(smem)
               : "memory");
  return value;
}

__device__ __forceinline__ void ukv_shared_release_store_u32(uint32_t* address,
                                                             uint32_t value) {
  const uint32_t smem =
      static_cast<uint32_t>(__cvta_generic_to_shared(address));
  asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" ::"r"(smem),
               "r"(value)
               : "memory");
}

__device__ __forceinline__ void ukv_debug_add(uint64_t* address,
                                              uint64_t value) {
  atomicAdd(reinterpret_cast<unsigned long long*>(address),
            static_cast<unsigned long long>(value));
}

__device__ __forceinline__ uint64_t ukv_globaltimer() {
  uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
  return value;
}

// Write a cross-GPU timestamp when debug timing is armed. Slots 9..13 of the
// debug buffer hold the per-round globaltimer stamps (ns): publish flag
// write, leader grab, completion flag write, spin start, spin observed.
__device__ __forceinline__ void ukv_debug_stamp(uint64_t* base, int slot) {
  if (base != nullptr) {
    base[slot] = ukv_globaltimer();
  }
}

// The request table is host-mutated (cudaMemcpy) while this persistent kernel
// keeps running, so nothing here is a fresh device-side write the compiler can
// see. Without acquire semantics it is free to treat a slot's fields as
// loop-invariant and cache them for the kernel's entire lifetime, which reads
// as a permanently-stale table instead of the plain hazard the host-side
// ordering comments already account for.
__device__ __forceinline__ uint64_t
ukv_acquire_load_u64(const uint64_t* address) {
  uint64_t value;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
               : "=l"(value)
               : "l"(address)
               : "memory");
  return value;
}

// splitmix64 finalizer: cheap and well mixed for near-sequential request ids.
__device__ __host__ __forceinline__ uint64_t
ukv_hash_request_id(uint64_t request_id) {
  uint64_t x = request_id;
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  x ^= x >> 31;
  return x;
}

__device__ __forceinline__ int ukv_lookup_request_slot(
    const UkvRequestSlot* __restrict__ slots, uint64_t prefill_request_id) {
  uint64_t index = ukv_hash_request_id(prefill_request_id) %
                   static_cast<uint64_t>(UKV_REQUEST_TABLE_SLOTS);
  for (int probe = 0; probe < UKV_REQUEST_TABLE_SLOTS; ++probe) {
    const uint64_t occupant =
        ukv_acquire_load_u64(&slots[index].prefill_request_id);
    if (occupant == prefill_request_id) {
      return static_cast<int>(index);
    }
    if (occupant == UKV_EMPTY_REQUEST_ID) {
      return -1;
    }
    index = (index + 1) % static_cast<uint64_t>(UKV_REQUEST_TABLE_SLOTS);
  }
  return -1;
}

// ---------------------------------------------------------------------------
// §6.1 Decode: build the compact miss-page list (see unified_kv_mark.cuh)
// ---------------------------------------------------------------------------

__global__ void ukv_mark_miss_pages_kernel(
    const int32_t* __restrict__ topk_indices,      // [num_tokens, topk]
    const bool* __restrict__ is_remote,            // [num_tokens, topk]
    const bool* __restrict__ is_valid,             // [num_tokens] or null
    const int32_t* __restrict__ token_to_request,  // [num_tokens]
    int num_tokens, int topk, int num_requests, int storage_block_size,
    uint32_t* __restrict__ page_bitmap,  // [num_requests, words]
    FetchControl* __restrict__ control,
    // copy_mode 9, [requests, UKV_MAX_PAGES_PER_REQUEST], or null.
    unsigned long long* __restrict__ row_masks) {
  const int64_t total = static_cast<int64_t>(num_tokens) * topk;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t flat = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (; flat < total; flat += stride) {
    const int row = static_cast<int>(flat / topk);
    if (is_valid != nullptr && !is_valid[row]) {
      continue;
    }
    if (!is_remote[flat]) {
      continue;
    }
    const int32_t token_index = topk_indices[flat];
    if (token_index < 0) {
      continue;
    }
    const int32_t request_index = token_to_request[row];
    const int32_t logical_page = token_index / storage_block_size;
    const int64_t cell =
        ukv_remote_cell(request_index, logical_page, num_requests, control);
    if (cell < 0) {
      continue;
    }
    uint32_t* word =
        page_bitmap +
        static_cast<int64_t>(request_index) * UKV_BITMAP_WORDS_PER_REQUEST +
        (logical_page >> 5);
    atomicOr(word, 1u << (logical_page & 31));
    if (row_masks != nullptr) {
      atomicOr(row_masks + cell, 1ull << (token_index % storage_block_size));
    }
  }
}

// copy_mode 9 with widening (full_pages > 0): additionally keeps, per
// (request, page), the number of selected tokens, which the emit ranks miss
// pages by (see ukv_mark_select / ukv_mark_flush).
constexpr int kMarkCountThreads = 512;
constexpr size_t kMarkCountSmemBytes =
    static_cast<size_t>(UKV_MAX_PAGES_PER_REQUEST + 4) * sizeof(uint32_t);

__global__ void __launch_bounds__(kMarkCountThreads)
    ukv_mark_miss_pages_counted_kernel(
        const int32_t* __restrict__ topk_indices,      // [num_tokens, topk]
        const bool* __restrict__ is_remote,            // [num_tokens, topk]
        const bool* __restrict__ is_valid,             // [num_tokens] or null
        const int32_t* __restrict__ token_to_request,  // [num_tokens]
        int topk, int num_requests, int storage_block_size,
        uint32_t* __restrict__ page_bitmap, FetchControl* __restrict__ control,
        unsigned long long* __restrict__ row_masks,
        uint32_t* __restrict__ selected_counts, uint32_t count_tag,
        bool flush_all) {
  extern __shared__ __align__(16) uint32_t s_mark_smem[];
  uint32_t* s_counts = s_mark_smem;
  int& s_pages =
      *reinterpret_cast<int*>(s_mark_smem + UKV_MAX_PAGES_PER_REQUEST);
  const int row = blockIdx.x;
  if (is_valid != nullptr && !is_valid[row]) {
    return;
  }
  const int64_t base = static_cast<int64_t>(row) * topk;
  const int32_t request_index = token_to_request[row];
  // Clearing every counter is cheaper than a pass over the row to bound
  // them; the select pass finds the row's page bound for the flush.
  static_assert(UKV_MAX_PAGES_PER_REQUEST % (4 * kMarkCountThreads) == 0);
  for (int p = 4 * static_cast<int>(threadIdx.x); p < UKV_MAX_PAGES_PER_REQUEST;
       p += 4 * kMarkCountThreads) {
    *reinterpret_cast<uint4*>(s_counts + p) = make_uint4(0u, 0u, 0u, 0u);
  }
  if (threadIdx.x == 0) {
    s_pages = 0;
  }
  __syncthreads();

  const bool request_ok = request_index >= 0 && request_index < num_requests;
  int top = 0;
  for (int c = threadIdx.x; c < topk; c += blockDim.x) {
    const int32_t token_index = topk_indices[base + c];
    if (token_index >= 0) {
      top = max(top, token_index / storage_block_size + 1);
      ukv_mark_select(s_counts, token_index, is_remote[base + c], request_index,
                      request_ok, num_requests, storage_block_size,
                      UKV_MAX_PAGES_PER_REQUEST, row_masks, control);
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    top = max(top, __shfl_xor_sync(0xffffffffu, top, offset));
  }
  if ((threadIdx.x & 31) == 0 && top > 0) {
    atomicMax(&s_pages, top);
  }
  __syncthreads();
  const int pages = min(s_pages, UKV_MAX_PAGES_PER_REQUEST);
  if (!request_ok) {
    return;
  }
  ukv_mark_flush<true>(s_counts, pages,
                       page_bitmap + static_cast<int64_t>(request_index) *
                                         UKV_BITMAP_WORDS_PER_REQUEST,
                       selected_counts + static_cast<int64_t>(request_index) *
                                             UKV_MAX_PAGES_PER_REQUEST,
                       count_tag, flush_all);
}

// Count, prefix-sum, wait for the shared slot, emit the payload, publish.
// A single block keeps the CSR scan and the release store trivially ordered.
// One warp per request counts and later emits that request's pages: each lane
// owns a contiguous run of bitmap words, so a warp scan of the lanes'
// popcounts places every lane's pages in ascending order.
// With ``emit.masks_out`` (copy_mode 9) each request's warp also finishes the
// request's row masks right after its page ids (see ukv_emit_row_masks), so
// the release below covers them.
struct UkvMaskEmit {
  unsigned long long* row_masks;    // [requests, max pages] accumulator
  const uint32_t* selected_counts;  // tagged per-page selected tokens
  uint32_t count_tag;
  int full_pages;                 // see ukv_emit_row_masks
  unsigned long long* masks_out;  // [capacity], decode-local row masks
  uint8_t* whole_out;             // [capacity], 1 where masks_out is full
  int64_t capacity;
  unsigned long long full;  // ukv_full_row_mask of the pages
  // Token-addressed staging (or null): each page's first staged row, see
  // ukv_emit_staging_rows; ``row_capacity`` is the event's staged rows.
  int32_t* rows_out;  // [capacity], decode-local
  int page_rows;
  int64_t row_capacity;
};

// Widening K up to this many runs in one pass over the request's pages.
constexpr int kUkvWidenLocal = 8;

// A widening candidate as one key ordered like the ranking (most selected
// tokens first, lower compact position on ties); 0 is no candidate. Counts
// saturate at 2^13 - 1, far above a decode step's selections of one page.
constexpr uint32_t kUkvWidenPositionBits = 19;
constexpr uint32_t kUkvWidenPositionMask = (1u << kUkvWidenPositionBits) - 1u;
static_assert(UKV_MAX_MISS_PAGES < (1 << kUkvWidenPositionBits),
              "a candidate's key must not be 0 at any compact position");

__device__ __forceinline__ uint32_t ukv_widen_key(uint32_t count,
                                                  int32_t position) {
  return (min(count, (1u << (32 - kUkvWidenPositionBits)) - 1u)
          << kUkvWidenPositionBits) |
         (kUkvWidenPositionMask - static_cast<uint32_t>(position));
}

__device__ __forceinline__ int32_t ukv_widen_position(uint32_t key) {
  return static_cast<int32_t>(kUkvWidenPositionMask -
                              (key & kUkvWidenPositionMask));
}

// copy_mode 9: one warp moves a request's pages' row masks from the
// accumulator to the decode-local copy and the wire, clearing the
// accumulator. With ``full_pages`` > 0 it first widens that many of the
// request's pages to whole pages, most selected tokens first (lower compact
// position on ties), skipping pages that are already whole; with
// ``full_pages`` < 0 every page is whole. Only a whole page may be admitted
// from staging into the persistent cache, so ``whole_out`` flags them for the
// admission planner (no device-to-host copy of the masks themselves).
__device__ __forceinline__ void ukv_emit_row_masks(
    const UkvMaskEmit& emit, int lane, int32_t begin, int32_t end,
    const int32_t* __restrict__ page_ids, int request, bool wire,
    FetchRequest* wire_request, FetchControl* control) {
  const int64_t row = static_cast<int64_t>(request) * UKV_MAX_PAGES_PER_REQUEST;
  if (end > emit.capacity && lane == 0) {
    ukv_raise_fault(control, UKV_FAULT_CAPACITY_OVERFLOW, end);
  }
  const int32_t stop =
      static_cast<int32_t>(min(static_cast<int64_t>(end), emit.capacity));
  const bool widen = emit.full_pages > 0 && emit.selected_counts != nullptr;
  const bool widen_local = widen && emit.full_pages <= kUkvWidenLocal;
  // The lane's best K candidates, highest key first, kept in registers.
  uint32_t candidates[kUkvWidenLocal];
#pragma unroll
  for (int i = 0; i < kUkvWidenLocal; ++i) {
    candidates[i] = 0u;
  }
  for (int32_t p = begin + lane; p < end; p += 32) {
    const int32_t page = page_ids[p];
    unsigned long long* cell = emit.row_masks + row + page;
    const unsigned long long rows = *cell;
    *cell = 0ull;
    if (p < stop) {
      const unsigned long long mask = emit.full_pages < 0 ? emit.full : rows;
      emit.masks_out[p] = mask;
      if (widen_local && mask != emit.full) {
        const uint32_t word = emit.selected_counts[row + page];
        uint32_t key = ukv_widen_key(
            (word >> 16) == emit.count_tag ? (word & 0xFFFFu) : 0u, p);
#pragma unroll
        for (int i = 0; i < kUkvWidenLocal; ++i) {
          if (i < emit.full_pages && key > candidates[i]) {
            const uint32_t displaced = candidates[i];
            candidates[i] = key;
            key = displaced;
          }
        }
      }
    }
  }
  __syncwarp();
  for (int k = 0; widen_local && k < emit.full_pages; ++k) {
    const uint32_t top = __reduce_max_sync(0xffffffffu, candidates[0]);
    if (top == 0u) {
      break;
    }
    if (candidates[0] == top) {
      // Keys are unique (one per page), so exactly one lane pops its head.
#pragma unroll
      for (int i = 0; i + 1 < kUkvWidenLocal; ++i) {
        candidates[i] = candidates[i + 1];
      }
      candidates[kUkvWidenLocal - 1] = 0u;
    }
    if (lane == 0) {
      emit.masks_out[ukv_widen_position(top)] = emit.full;
    }
  }
  __syncwarp();
  for (int k = 0; widen && !widen_local && k < emit.full_pages; ++k) {
    int32_t best = -1;
    uint32_t best_count = 0;
    for (int32_t p = begin + lane; p < stop; p += 32) {
      if (emit.masks_out[p] == emit.full) {
        continue;
      }
      const uint32_t word = emit.selected_counts[row + page_ids[p]];
      const uint32_t count =
          (word >> 16) == emit.count_tag ? (word & 0xFFFFu) : 0u;
      if (best < 0 || count > best_count) {
        best = p;
        best_count = count;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const int32_t other = __shfl_xor_sync(0xffffffffu, best, offset);
      const uint32_t other_count =
          __shfl_xor_sync(0xffffffffu, best_count, offset);
      if (other >= 0 && (best < 0 || other_count > best_count ||
                         (other_count == best_count && other < best))) {
        best = other;
        best_count = other_count;
      }
    }
    if (best < 0) {
      break;
    }
    if (lane == 0) {
      emit.masks_out[best] = emit.full;
    }
    __syncwarp();
  }
  for (int32_t p = begin + lane; p < stop; p += 32) {
    const unsigned long long mask = emit.masks_out[p];
    emit.whole_out[p] = mask == emit.full ? 1 : 0;
    if (wire) {
      wire_request->row_masks[p] = mask;
    }
  }
}

// Token-addressed staging: the event's staged rows form one token stream.
// The whole pages come first, one staging slot each in plan order, so the
// admission copies them as pages; the partial pages' rows follow packed, from
// the first slot after them, in plan order. ``rows_out[p]`` (and the wire's
// staging_rows) is page p's first token in that stream. Every thread of the
// block calls this after the masks of all ``pages`` pages were emitted;
// returns the stream's length on thread 0.
__device__ __forceinline__ int64_t
ukv_emit_staging_rows(const UkvMaskEmit& emit, int32_t pages, bool wire,
                      FetchRequest* wire_request) {
  __shared__ int32_t s_whole[32];
  __shared__ int32_t s_rows[32];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int num_warps = static_cast<int>(blockDim.x) >> 5;
  // One contiguous run of pages per thread keeps plan order under the scan.
  const int32_t per = (pages + static_cast<int32_t>(blockDim.x) - 1) /
                      static_cast<int32_t>(blockDim.x);
  const int32_t lo = min(pages, static_cast<int32_t>(threadIdx.x) * per);
  const int32_t hi = min(pages, lo + per);
  int32_t whole = 0;
  int32_t rows = 0;
  for (int32_t p = lo; p < hi; ++p) {
    if (emit.whole_out[p] != 0) {
      ++whole;
    } else {
      rows += __popcll(emit.masks_out[p]);
    }
  }
  int32_t whole_incl = whole;
  int32_t rows_incl = rows;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int32_t w = __shfl_up_sync(0xffffffffu, whole_incl, offset);
    const int32_t r = __shfl_up_sync(0xffffffffu, rows_incl, offset);
    if (lane >= offset) {
      whole_incl += w;
      rows_incl += r;
    }
  }
  if (lane == 31) {
    s_whole[warp] = whole_incl;
    s_rows[warp] = rows_incl;
  }
  __syncthreads();
  int32_t whole_before = whole_incl - whole;
  int32_t rows_before = rows_incl - rows;
  int32_t whole_total = 0;
  int32_t rows_total = 0;
  for (int w = 0; w < num_warps; ++w) {
    whole_before += w < warp ? s_whole[w] : 0;
    rows_before += w < warp ? s_rows[w] : 0;
    whole_total += s_whole[w];
    rows_total += s_rows[w];
  }
  const int32_t row_area = whole_total * emit.page_rows;
  for (int32_t p = lo; p < hi; ++p) {
    int32_t first;
    if (emit.whole_out[p] != 0) {
      first = whole_before * emit.page_rows;
      ++whole_before;
    } else {
      first = row_area + rows_before;
      rows_before += __popcll(emit.masks_out[p]);
    }
    emit.rows_out[p] = first;
    if (wire) {
      wire_request->staging_rows[p] = static_cast<uint32_t>(first);
    }
  }
  __syncthreads();
  return static_cast<int64_t>(row_area) + rows_total;
}

// One warp per request up to bs=32: the count, emit and widening passes are
// per-request warp loops, so fewer warps serialize requests.
constexpr int kPublishThreads = 1024;

__global__ void __launch_bounds__(kPublishThreads)
    ukv_publish_miss_pages_kernel(
        uint32_t* __restrict__ page_bitmap,
        const uint64_t* __restrict__ prefill_request_ids, int num_requests,
        uint32_t fetch_seq, uint32_t layer_index, uint32_t staging_slot_base,
        FetchRequest* __restrict__ request, FetchControl* __restrict__ control,
        int32_t* __restrict__ offsets_out,   // [num_requests + 1], decode-local
        int32_t* __restrict__ page_ids_out,  // [max_miss_pages], decode-local
        int32_t* __restrict__ total_out, int max_miss_pages,
        int slot_wait_iters, int publish, uint64_t* debug_ts,
        UkvMaskEmit emit) {
  constexpr int kWordsPerLane = UKV_BITMAP_WORDS_PER_REQUEST / 32;
  static_assert(UKV_BITMAP_WORDS_PER_REQUEST % 32 == 0,
                "bitmap rows must split evenly across a warp");
  __shared__ int32_t s_offsets[UKV_MAX_BATCH_REQUESTS + 1];
  // A fault here means "this round produces nothing usable" rather than a
  // trap: trapping would tear down the whole CUDA context for a condition
  // that is local to one decode step's miss-page batch.
  __shared__ int s_skip_wire;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int num_warps = static_cast<int>(blockDim.x) >> 5;

  for (int r = warp; r < num_requests; r += num_warps) {
    const uint32_t* words =
        page_bitmap + static_cast<int64_t>(r) * UKV_BITMAP_WORDS_PER_REQUEST +
        lane * kWordsPerLane;
    int32_t count = 0;
#pragma unroll
    for (int k = 0; k < kWordsPerLane; ++k) {
      count += __popc(words[k]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      count += __shfl_down_sync(0xffffffffu, count, offset);
    }
    if (lane == 0) {
      s_offsets[r] = count;
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    int32_t running = 0;
    for (int r = 0; r < num_requests; ++r) {
      const int32_t count = s_offsets[r];
      s_offsets[r] = running;
      running += count;
    }
    s_offsets[num_requests] = running;
    const bool overflow = running > max_miss_pages;
    s_skip_wire = overflow ? 1 : 0;
    if (overflow) {
      ukv_raise_fault(control, UKV_FAULT_CAPACITY_OVERFLOW, running);
      running = 0;
      for (int r = 0; r <= num_requests; ++r) {
        s_offsets[r] = 0;
      }
    }
    if (total_out != nullptr) {
      *total_out = running;
    }
    if (publish == 1 && !overflow) {
      int iters = 0;
      while (ukv_acquire_load_u32(&control->request_ready) != 0u) {
        if (slot_wait_iters > 0 && ++iters > slot_wait_iters) {
          ukv_raise_fault(control, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
          s_skip_wire = 1;
          break;
        }
        __nanosleep(64);
      }
    }
  }
  __syncthreads();
  const bool publish_wire = (publish == 1) && (s_skip_wire == 0);

  for (int r = threadIdx.x; r <= num_requests; r += blockDim.x) {
    offsets_out[r] = s_offsets[r];
    if (publish_wire) {
      request->request_page_offsets[r] = static_cast<uint32_t>(s_offsets[r]);
    }
  }
  if (publish_wire) {
    for (int r = threadIdx.x; r < num_requests; r += blockDim.x) {
      request->prefill_request_ids[r] = prefill_request_ids[r];
    }
  }

  // Emit, then clear each lane's own words for the ring slot's next reuse.
  // On overflow every s_offsets[r] was zeroed above, so nothing is emitted.
  for (int r = warp; r < num_requests; r += num_warps) {
    uint32_t* words = page_bitmap +
                      static_cast<int64_t>(r) * UKV_BITMAP_WORDS_PER_REQUEST +
                      lane * kWordsPerLane;
    uint32_t bits[kWordsPerLane];
    int32_t count = 0;
#pragma unroll
    for (int k = 0; k < kWordsPerLane; ++k) {
      bits[k] = words[k];
      count += __popc(bits[k]);
    }
    int32_t inclusive = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, inclusive, offset);
      if (lane >= offset) {
        inclusive += up;
      }
    }
    int32_t cursor = s_offsets[r] + inclusive - count;
    const int32_t end = s_offsets[r + 1];
#pragma unroll
    for (int k = 0; k < kWordsPerLane; ++k) {
      uint32_t word = bits[k];
      while (word != 0u && cursor < end) {
        const int bit = __ffs(static_cast<int>(word)) - 1;
        word &= word - 1u;
        const int32_t page_id = (lane * kWordsPerLane + k) * 32 + bit;
        page_ids_out[cursor] = page_id;
        if (publish_wire) {
          request->logical_page_ids[cursor] = static_cast<uint32_t>(page_id);
        }
        ++cursor;
      }
      words[k] = 0u;
    }
    if (emit.masks_out != nullptr) {
      __syncwarp();
      ukv_emit_row_masks(emit, lane, s_offsets[r], end, page_ids_out, r,
                         publish_wire, request, control);
    }
  }
  __syncthreads();

  if (emit.rows_out != nullptr) {
    const int32_t pages = static_cast<int32_t>(
        min(static_cast<int64_t>(s_offsets[num_requests]), emit.capacity));
    const int64_t rows =
        ukv_emit_staging_rows(emit, pages, publish_wire, request);
    // Past the event's staged rows the producer would write into another
    // event's slots: fault instead (the host sized the event from a bound
    // that should make this unreachable).
    if (threadIdx.x == 0 && rows > emit.row_capacity) {
      ukv_raise_fault(control, UKV_FAULT_CAPACITY_OVERFLOW,
                      static_cast<int32_t>(min(rows, int64_t{INT32_MAX})));
      s_skip_wire = 1;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0 && publish == 2 && s_skip_wire == 0 &&
      request != nullptr) {
    if (s_offsets[num_requests] > 0) {
      request->fetch_seq = fetch_seq;
    }
  } else if (threadIdx.x == 0 && publish_wire && s_skip_wire == 0) {
    request->request_count = static_cast<uint32_t>(num_requests);
    request->layer_index = layer_index;
    request->fetch_seq = fetch_seq;
    request->staging_slot_base = staging_slot_base;
    // Publish only once the whole payload is visible system-wide.
    __threadfence_system();
    ukv_release_store_u32(&control->request_ready, 1u);
    ukv_debug_stamp(debug_ts, 9);
  }
}

// ---------------------------------------------------------------------------
// §6.2 Decode: logical token index -> staging token index
//
// This is the address translation local attention already performs, against a
// different physical page table: local attention resolves through the block
// table, staging attention resolves through the compact page list, where
// position i denotes staging block i.
// ---------------------------------------------------------------------------

// Row of a token inside its staging page: the token's own row, or, for a
// copy_mode 9 page (``row_masks`` indexed by compact position), the row's
// rank among the rows the mask staged. False when the mask lacks the row.
template <bool kCoherent = false>
__device__ __forceinline__ bool ukv_staged_row(
    const unsigned long long* __restrict__ row_masks, int32_t position,
    int32_t offset_in_page, int32_t* row) {
  if (row_masks == nullptr) {
    *row = offset_in_page;
    return true;
  }
  const unsigned long long mask =
      kCoherent ? ukv_ldg_cg_u64(row_masks + position) : row_masks[position];
  if (((mask >> offset_in_page) & 1ull) == 0ull) {
    return false;
  }
  *row = __popcll(mask & ((1ull << offset_in_page) - 1ull));
  return true;
}

// Staging token index of row ``staged_row`` of the page at compact position
// ``position``: in its own slot, or with ``staging_rows`` (token-addressed
// staging, indexed like the page list) at the page's place in the event's
// token stream.
template <bool kCoherent = false>
__device__ __forceinline__ int32_t ukv_staging_token_index(
    const int32_t* __restrict__ staging_rows, int32_t staging_slot_base,
    int32_t position, int storage_block_size, int32_t staged_row) {
  if (staging_rows != nullptr) {
    const int32_t row_base = kCoherent ? ukv_ldg_cg_s32(staging_rows + position)
                                       : staging_rows[position];
    return staging_slot_base * storage_block_size + row_base + staged_row;
  }
  return (staging_slot_base + position) * storage_block_size + staged_row;
}

__global__ void ukv_map_staging_token_indices_kernel(
    const int32_t* __restrict__ topk_indices,
    const bool* __restrict__ is_remote, const bool* __restrict__ is_valid,
    const int32_t* __restrict__ token_to_request,
    const int32_t* __restrict__ request_page_offsets,
    const int32_t* __restrict__ logical_page_ids, int num_tokens, int topk,
    int storage_block_size, int32_t staging_slot_base,
    int32_t* __restrict__ staging_token_indices,
    int32_t* __restrict__ staging_token_counts,
    FetchControl* __restrict__ control,
    const unsigned long long* __restrict__ row_masks,
    const int32_t* __restrict__ staging_rows) {
  const int warps_per_block = blockDim.x / 32;
  const int warp_in_block = static_cast<int>(threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int row = blockIdx.x * warps_per_block + warp_in_block;
  if (row >= num_tokens) {
    return;
  }

  const int32_t request_index = token_to_request[row];
  const int32_t begin = request_page_offsets[request_index];
  const int32_t end = request_page_offsets[request_index + 1];
  const bool row_valid = (is_valid == nullptr) || is_valid[row];
  const int64_t row_base = static_cast<int64_t>(row) * topk;

  // Stable left-compaction: rank each surviving entry by how many surviving
  // entries precede it, so the prefix FlashMLA reads keeps selection order.
  int32_t written = 0;
  for (int base_col = 0; base_col < topk; base_col += 32) {
    const int col = base_col + lane;
    int32_t staging_token_index = UKV_UNSELECTED_SLOT;
    bool keep = false;
    if (col < topk && row_valid && is_remote[row_base + col]) {
      const int32_t token_index = topk_indices[row_base + col];
      if (token_index >= 0) {
        const int32_t logical_page = token_index / storage_block_size;
        const int32_t offset_in_page = token_index % storage_block_size;
        // Pages inside one request ascend, so a binary search is well defined.
        int32_t lo = begin;
        int32_t hi = end;
        while (lo < hi) {
          const int32_t mid = (lo + hi) >> 1;
          if (logical_page_ids[mid] < logical_page) {
            lo = mid + 1;
          } else {
            hi = mid;
          }
        }
        int32_t staged_row = 0;
        if (lo >= end || logical_page_ids[lo] != logical_page ||
            !ukv_staged_row(row_masks, lo, offset_in_page, &staged_row)) {
          ukv_raise_fault(control, UKV_FAULT_PAGE_NOT_IN_PLAN, logical_page);
        } else {
          staging_token_index =
              ukv_staging_token_index(staging_rows, staging_slot_base, lo,
                                      storage_block_size, staged_row);
          keep = true;
        }
      }
    }
    const uint32_t active = __ballot_sync(0xffffffffu, keep);
    const int32_t rank = __popc(active & ((1u << lane) - 1u));
    if (keep) {
      staging_token_indices[row_base + written + rank] = staging_token_index;
    }
    written += __popc(active);
  }

  for (int col = written + lane; col < topk; col += 32) {
    staging_token_indices[row_base + col] = UKV_UNSELECTED_SLOT;
  }
  if (lane == 0) {
    staging_token_counts[row] = written;
  }
}

// Same mapping, one block per token row. The warp-per-row kernel walks a
// 2048-wide row in 64 dependent steps on one warp, and a decode batch of a
// few rows leaves almost every SM idle. Here warp w owns a contiguous run of
// 32-column chunks, so the stable compaction is a ballot rank inside each
// chunk plus a block scan over the per-warp totals, and the request's page
// list is staged in shared memory for the binary searches.
constexpr int kMapRowWarps = 16;
constexpr int kMapRowMaxChunks = 8;  // per warp: top-k up to 16 * 8 * 32
constexpr int kMapRowSmemPages = 2048;

// A row's selection for the map, one column per 32-column chunk the calling
// warp owns; the two loads are independent so they overlap.
struct UkvMapRowInputs {
  int32_t tokens[kMapRowMaxChunks];
  uint32_t remote[kMapRowMaxChunks];
};

// Read-only loads the compiler keeps where they are written, so a caller
// can issue them well ahead of their use.
__device__ __forceinline__ int32_t ukv_early_load_s32(const int32_t* address) {
  int32_t value;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(value) : "l"(address));
  return value;
}

__device__ __forceinline__ uint32_t ukv_early_load_u8(const bool* address) {
  uint32_t value;
  asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(value) : "l"(address));
  return value;
}

__device__ __forceinline__ void ukv_map_row_load(
    int row, bool mapped, const int32_t* __restrict__ topk_indices,
    const bool* __restrict__ is_remote, int topk, UkvMapRowInputs& in) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t row_base = static_cast<int64_t>(row) * topk;
  const int chunks = (topk + 31) / 32;
  const int chunks_per_warp = (chunks + kMapRowWarps - 1) / kMapRowWarps;
#pragma unroll
  for (int k = 0; k < kMapRowMaxChunks; ++k) {
    in.tokens[k] = -1;
    in.remote[k] = 0u;
    const int col = (warp * chunks_per_warp + k) * 32 + lane;
    if (mapped && k < chunks_per_warp && col < topk) {
      in.tokens[k] = ukv_early_load_s32(topk_indices + row_base + col);
      in.remote[k] = ukv_early_load_u8(is_remote + row_base + col);
    }
  }
}

// One row's map on a kMapRowWarps-warp block, against the row's request
// page list ``pages`` (``num_pages`` ascending pages at compact position
// ``begin``) and its row masks ``request_masks`` (indexed like ``pages``, or
// null). ``staging_rows`` (token-addressed staging, or null) is indexed by
// compact position. ``in`` comes from ukv_map_row_load; an unmapped row
// writes an empty result.
template <bool kCoherent = false>
__device__ __forceinline__ void ukv_map_row(
    int row, const UkvMapRowInputs& in, const int32_t* pages, int32_t begin,
    int32_t num_pages, int topk, int storage_block_size,
    int32_t staging_slot_base, int32_t* __restrict__ staging_token_indices,
    int32_t* __restrict__ staging_token_counts, FetchControl* control,
    const unsigned long long* request_masks, int32_t* s_warp_totals,
    const int32_t* staging_rows = nullptr, bool pages_in_smem = false) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t row_base = static_cast<int64_t>(row) * topk;
  const int chunks = (topk + 31) / 32;
  const int chunks_per_warp = (chunks + kMapRowWarps - 1) / kMapRowWarps;
  int32_t values[kMapRowMaxChunks];
  uint32_t kept[kMapRowMaxChunks];
  int32_t warp_total = 0;
  auto load_page = [&](int32_t idx) -> int32_t {
    if constexpr (kCoherent) {
      return pages_in_smem ? pages[idx] : ukv_ldg_cg_s32(pages + idx);
    }
    return pages[idx];
  };
#pragma unroll
  for (int k = 0; k < kMapRowMaxChunks; ++k) {
    values[k] = UKV_UNSELECTED_SLOT;
    kept[k] = 0u;
    // Warp-uniform: every lane reaches the ballot below or none does.
    if (k >= chunks_per_warp || warp * chunks_per_warp + k >= chunks) {
      continue;
    }
    bool keep = false;
    const int32_t token_index = in.tokens[k];
    if (in.remote[k] != 0u && token_index >= 0) {
      const int32_t logical_page = token_index / storage_block_size;
      int32_t lo = 0;
      int32_t hi = num_pages;
      while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (load_page(mid) < logical_page) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      int32_t staged_row = 0;
      if (lo >= num_pages || load_page(lo) != logical_page ||
          !ukv_staged_row<kCoherent>(request_masks, lo,
                                     token_index % storage_block_size,
                                     &staged_row)) {
        ukv_raise_fault(control, UKV_FAULT_PAGE_NOT_IN_PLAN, logical_page);
      } else {
        values[k] = ukv_staging_token_index<kCoherent>(
            staging_rows, staging_slot_base, begin + lo, storage_block_size,
            staged_row);
        keep = true;
      }
    }
    kept[k] = __ballot_sync(0xffffffffu, keep);
    warp_total += __popc(kept[k]);
  }
  if (lane == 0) {
    s_warp_totals[warp] = warp_total;
  }
  __syncthreads();
  int32_t base = 0;
  int32_t total = 0;
#pragma unroll
  for (int w = 0; w < kMapRowWarps; ++w) {
    const int32_t value = s_warp_totals[w];
    base += w < warp ? value : 0;
    total += value;
  }
  const uint32_t below = (1u << lane) - 1u;
#pragma unroll
  for (int k = 0; k < kMapRowMaxChunks; ++k) {
    if ((kept[k] >> lane) & 1u) {
      staging_token_indices[row_base + base + __popc(kept[k] & below)] =
          values[k];
    }
    base += __popc(kept[k]);
  }
  for (int col = total + threadIdx.x; col < topk; col += blockDim.x) {
    staging_token_indices[row_base + col] = UKV_UNSELECTED_SLOT;
  }
  if (threadIdx.x == 0) {
    staging_token_counts[row] = total;
  }
}

__global__ void __launch_bounds__(kMapRowWarps * 32)
    ukv_map_staging_token_indices_row_kernel(
        const int32_t* __restrict__ topk_indices,
        const bool* __restrict__ is_remote, const bool* __restrict__ is_valid,
        const int32_t* __restrict__ token_to_request,
        const int32_t* __restrict__ request_page_offsets,
        const int32_t* __restrict__ logical_page_ids, int topk,
        int storage_block_size, int32_t staging_slot_base,
        int32_t* __restrict__ staging_token_indices,
        int32_t* __restrict__ staging_token_counts,
        FetchControl* __restrict__ control,
        const unsigned long long* __restrict__ row_masks,
        const int32_t* __restrict__ staging_rows) {
  __shared__ int32_t s_pages[kMapRowSmemPages];
  __shared__ unsigned long long s_masks_row[kMapRowSmemPages];
  __shared__ int32_t s_rows_row[kMapRowSmemPages];
  __shared__ int32_t s_warp_totals[kMapRowWarps];
  const int row = blockIdx.x;
  const bool row_valid = (is_valid == nullptr) || is_valid[row];
  int32_t begin = 0;
  int32_t num_pages = 0;
  if (row_valid) {
    const int32_t request_index = token_to_request[row];
    begin = ukv_ldg_cg_s32(request_page_offsets + request_index);
    num_pages =
        ukv_ldg_cg_s32(request_page_offsets + request_index + 1) - begin;
  }
  const bool staged = num_pages <= kMapRowSmemPages;
  if (staged) {
    for (int i = threadIdx.x; i < num_pages; i += blockDim.x) {
      s_pages[i] = ukv_ldg_cg_s32(logical_page_ids + begin + i);
      if (row_masks != nullptr) {
        s_masks_row[i] = ukv_ldg_cg_u64(row_masks + begin + i);
      }
      if (staging_rows != nullptr) {
        s_rows_row[i] = ukv_ldg_cg_s32(staging_rows + begin + i);
      }
    }
  }
  UkvMapRowInputs in;
  ukv_map_row_load(row, row_valid, topk_indices, is_remote, topk, in);
  __syncthreads();
  if (staged) {
    // When staging_rows is non-null, s_rows_row is 0-indexed for this request;
    // when null (page-slot addressing), pass the global `begin` offset.
    ukv_map_row<false>(row, in, s_pages, staging_rows != nullptr ? 0 : begin,
                       num_pages, topk, storage_block_size, staging_slot_base,
                       staging_token_indices, staging_token_counts, control,
                       row_masks == nullptr ? nullptr : s_masks_row,
                       s_warp_totals,
                       staging_rows == nullptr ? nullptr : s_rows_row, true);
  } else {
    ukv_map_row<true>(row, in, logical_page_ids + begin, begin, num_pages, topk,
                      storage_block_size, staging_slot_base,
                      staging_token_indices, staging_token_counts, control,
                      row_masks == nullptr ? nullptr : row_masks + begin,
                      s_warp_totals, staging_rows, false);
  }
  // Wait for predecessor publish (NVLink wire release + accumulator cleanup)
  // before exiting so downstream attention/detect kernels stay strictly
  // ordered.
  if (threadIdx.x == 0) {
    ukv_pdl_wait();
  }
}

void ukv_launch_map_staging_token_indices(
    const int32_t* topk_indices, const bool* is_remote, const bool* is_valid,
    const int32_t* token_to_request, const int32_t* request_page_offsets,
    const int32_t* logical_page_ids, int num_tokens, int topk,
    int storage_block_size, int32_t staging_slot_base,
    int32_t* staging_token_indices, int32_t* staging_token_counts,
    FetchControl* control, cudaStream_t stream,
    const unsigned long long* row_masks, const int32_t* staging_rows = nullptr,
    bool enable_pdl = false) {
  if (topk <= kMapRowWarps * kMapRowMaxChunks * 32) {
    int dev = 0;
    const bool use_pdl = enable_pdl && ukv_pdl_enabled() &&
                         (cudaGetDevice(&dev) == cudaSuccess) &&
                         ukv_device_supports_pdl(dev);
    if (use_pdl) {
      cudaLaunchConfig_t config{};
      config.gridDim = dim3(num_tokens);
      config.blockDim = dim3(kMapRowWarps * 32);
      config.dynamicSmemBytes = 0;
      config.stream = stream;
      cudaLaunchAttribute attrs[1];
      attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[0].val.programmaticStreamSerializationAllowed = 1;
      config.attrs = attrs;
      config.numAttrs = 1;
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_map_staging_token_indices_row_kernel, topk_indices,
          is_remote, is_valid, token_to_request, request_page_offsets,
          logical_page_ids, topk, storage_block_size, staging_slot_base,
          staging_token_indices, staging_token_counts, control, row_masks,
          staging_rows));
      return;
    }
    ukv_map_staging_token_indices_row_kernel<<<num_tokens, kMapRowWarps * 32, 0,
                                               stream>>>(
        topk_indices, is_remote, is_valid, token_to_request,
        request_page_offsets, logical_page_ids, topk, storage_block_size,
        staging_slot_base, staging_token_indices, staging_token_counts, control,
        row_masks, staging_rows);
    return;
  }
  constexpr int kThreads = 128;
  const int warps_per_block = kThreads / 32;
  const int blocks = (num_tokens + warps_per_block - 1) / warps_per_block;
  ukv_map_staging_token_indices_kernel<<<blocks, kThreads, 0, stream>>>(
      topk_indices, is_remote, is_valid, token_to_request, request_page_offsets,
      logical_page_ids, num_tokens, topk, storage_block_size, staging_slot_base,
      staging_token_indices, staging_token_counts, control, row_masks,
      staging_rows);
}

// ---------------------------------------------------------------------------
// Fused publish + map (publish_and_map), one CTA per request
//
// unified_kv_detect's detect_mark already marked the round's pages (bitmap,
// row-mask accumulator, selected counts, all ``page_stride`` pages per
// request). Every CTA counts the bitmap rows before its own, which fixes its
// output range, so each CTA emits its request's pages, row masks and wire
// payload on its own; the last CTA to finish publishes.
// Every CTA checks the slot itself: once one sees it free it stays free
// until this round's release, and a CTA that times out vetoes the release, so
// a partial payload is never published. Each CTA then maps its own rows
// against the page list it holds in shared memory, after the release.
// The outputs match ukv_publish_miss_pages_kernel followed by the map, and
// the accumulators are left clean for the next round. With ``packed`` each
// CTA also writes its request's share of the admission grouping in the
// layout of ukv_group_pages_packed_on_device_c (selected CSR from the
// ``selected`` bitmap and the selected counts, miss CSR from the plan), so
// the admission worker copies it back instead of regrouping.
// ---------------------------------------------------------------------------

constexpr int kFusedPublishThreads = kMapRowWarps * 32;
constexpr int kFusedSmemPages = 2048;
// Marks a row the CTA writes empty in its row list.
constexpr int32_t kFusedEmptyRow = 1 << 30;

struct UkvFusedPublishArgs {
  // detect_mark's round
  uint32_t* bitmap;                  // [requests, page_stride / 32]
  unsigned long long* row_mask_acc;  // [requests, page_stride] or null
  uint32_t* selected_counts;         // [requests, page_stride] or null
  uint32_t* selected;                // [requests, page_stride / 32] or null
  uint32_t* sync;                    // done ticket (+ veto bits)
  int page_stride;
  int full_pages;  // see ukv_emit_row_masks
  // decode-local outputs
  int32_t* offsets_out;           // [requests + 1]
  int32_t* page_ids_out;          // [max_miss_pages]
  int32_t* total_out;             // [1]
  unsigned long long* masks_out;  // [mask_capacity] or null
  uint8_t* whole_out;             // [mask_capacity]
  int64_t mask_capacity;
  int32_t* rows_out;  // [mask_capacity] or null (token_rows)
  int64_t max_staging_rows;
  // the wire
  const uint64_t* prefill_request_ids;  // [requests]
  FetchRequest* request;
  FetchControl* control;
  uint64_t* debug_ts;
  int num_requests;
  uint32_t fetch_seq;
  uint32_t layer_index;
  uint32_t staging_slot_base;
  int max_miss_pages;
  int slot_wait_iters;
  // the map
  const int32_t* topk;
  const bool* is_remote;
  const bool* is_valid;  // or null
  const int32_t* token_to_request;
  int num_tokens;
  int topk_width;
  int storage_block_size;
  int32_t* staging_token_indices;  // [tokens, topk_width]
  int32_t* staging_token_counts;   // [tokens]
  // the admission grouping
  int32_t* packed;  // or null
  int packed_pages_cap;
  int packed_flag_len;
  bool packed_counts;
  unsigned long long full_mask;  // ukv_full_row_mask(storage_block_size)
  // multi-producer fan-out (num_producers <= 1: legacy single-producer path)
  int num_producers;
  const int32_t*
      req_producer_slots;  // [num_requests], values in [0, num_producers)
  FetchRequest* multi_requests[UKV_MAX_PRODUCERS];
  FetchControl* multi_controls[UKV_MAX_PRODUCERS];
  uint32_t multi_fetch_seqs[UKV_MAX_PRODUCERS];
  // Two-stage / cooperative multi-CTA token-rows scratchpad:
  //   [0..255]:       req_whole[r]
  //   [256..511]:     req_part_rows[r]
  //   [512..767]:     sel_begin[r] (2-stage) or sel_row_pages[r] (coop)
  //   [768..1023]:    row_pages[r] (coop)
  //   [1024..1279]:   unstaged[r] (coop)
  //   [1280]:         page_overflow (0/1)
  //   [1281]:         sel_total (when grouping)
  int32_t* stage_scratch;
  // Optional active bitmap word bound per request (0 -> page_stride / 32).
  int active_words;
  // 1 = NVLS leader-only follower (TP1..K-1): stamp local fetch_seq only,
  // skip slot_wait / FetchRequest payload / request_ready release.
  int follower_only;
};

constexpr int kStageWholeOff = 0;
constexpr int kStagePartOff = UKV_MAX_BATCH_REQUESTS;
constexpr int kStageSelBeginOff = 2 * UKV_MAX_BATCH_REQUESTS;
constexpr int kStagePagesOff = 3 * UKV_MAX_BATCH_REQUESTS;
constexpr int kStageUnstagedOff = 4 * UKV_MAX_BATCH_REQUESTS;
constexpr int kStageOverflowIdx = 5 * UKV_MAX_BATCH_REQUESTS;
constexpr int kStageSelTotalIdx = 5 * UKV_MAX_BATCH_REQUESTS + 1;
constexpr int kStageProdDoneOff = 5 * UKV_MAX_BATCH_REQUESTS + 8;
constexpr int kStageScratchSize =
    5 * UKV_MAX_BATCH_REQUESTS + 8 + UKV_MAX_PRODUCERS + 8;

// Compacts the CTA's rows of [first, first + kFusedPublishThreads) into
// s_rows (in row order) and their count into s_num_rows; ``owner`` is this
// thread's row's ukv_fused_row_owner. Ends with a barrier.
__device__ __forceinline__ void ukv_fused_collect_rows(int first, int32_t owner,
                                                       int32_t* s_rows,
                                                       int* s_num_rows,
                                                       int32_t* s_warp_totals) {
  constexpr int kWarps = kFusedPublishThreads / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const uint32_t mine = __ballot_sync(0xffffffffu, owner >= 0);
  if (lane == 0) {
    s_warp_totals[warp] = __popc(mine);
  }
  __syncthreads();
  int32_t base = 0;
  int32_t total = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    base += w < warp ? s_warp_totals[w] : 0;
    total += s_warp_totals[w];
  }
  if (owner >= 0) {
    s_rows[base + __popc(mine & ((1u << lane) - 1u))] =
        (first + static_cast<int>(threadIdx.x)) |
        (owner == 1 ? 0 : kFusedEmptyRow);
  }
  if (threadIdx.x == 0) {
    *s_num_rows = total;
  }
  __syncthreads();
}

// A CTA that skipped its wire writes adds this to the done ticket, which
// vetoes the release (requests stay below it).
constexpr uint32_t kFusedVeto = 1u << 16;

__device__ __forceinline__ uint32_t ukv_acq_rel_add_u32(uint32_t* address,
                                                        uint32_t value) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(address), "r"(value)
               : "memory");
  return old;
}

// 1: map this row for the CTA's request, 0: write it empty (CTA 0 owns the
// rows no request does), -1: another CTA's row.
__device__ __forceinline__ int32_t
ukv_fused_row_owner(const UkvFusedPublishArgs& f, int row, int request) {
  if (row >= f.num_tokens) {
    return -1;
  }
  const bool row_valid = f.is_valid == nullptr || f.is_valid[row];
  const int32_t owning = f.token_to_request[row];
  const bool owned = row_valid && owning >= 0 && owning < f.num_requests;
  if (owned ? owning != request : request != 0) {
    return -1;
  }
  return owned ? 1 : 0;
}

__global__ void __launch_bounds__(kFusedPublishThreads)
    ukv_publish_and_map_kernel(UkvFusedPublishArgs f) {
  constexpr int kWarps = kFusedPublishThreads / 32;
  __shared__ int32_t s_pages[kFusedSmemPages];
  __shared__ unsigned long long s_masks[kFusedSmemPages];
  // Widening rank keys, (count << 16) | (0xFFFF - position) for a partial
  // page and 0 for a whole one: a larger key outranks.
  __shared__ __align__(16) uint32_t s_keys[kFusedSmemPages];
  __shared__ int32_t s_warp_totals[kWarps];
  __shared__ int32_t s_warp_before[kWarps];
  __shared__ int32_t s_warp_all[kWarps];
  __shared__ int32_t s_sel_totals[kWarps];
  __shared__ int32_t s_sel_before[kWarps];
  __shared__ int32_t s_sel_all[kWarps];
  // This CTA's rows of the current 512-row chunk, with kFusedEmptyRow set on
  // the rows it only writes empty.
  __shared__ int32_t s_rows[kFusedPublishThreads];
  __shared__ int s_num_rows;
  __shared__ int s_skip_wire;
  __shared__ bool s_last;
  const int request = blockIdx.x;
  const int num_requests = f.num_requests;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const bool publish = f.request != nullptr && f.control != nullptr;

  // Independent loads go out together: the slot probe, the round's bitmap
  // (the rows before this one give its offset, all of them the total) and
  // the first rows' owners for the map.
  uint32_t slot_probe = 0u;
  if (publish && threadIdx.x == 0) {
    slot_probe = ukv_relaxed_load_u32(&f.control->request_ready);
  }
  const int words = f.page_stride / 32;
  uint32_t* row_bits = f.bitmap + static_cast<int64_t>(request) * words;
  const uint32_t word =
      static_cast<int>(threadIdx.x) < words ? row_bits[threadIdx.x] : 0u;
  const bool grouping = f.packed != nullptr && f.selected != nullptr;
  uint32_t* sel_bits =
      grouping ? f.selected + static_cast<int64_t>(request) * words : nullptr;
  const uint32_t sel_word = grouping && static_cast<int>(threadIdx.x) < words
                                ? sel_bits[threadIdx.x]
                                : 0u;
  int32_t before = 0;
  int32_t all = 0;
  int32_t sel_before = 0;
  int32_t sel_all = 0;
  for (int w = threadIdx.x; w < num_requests * words; w += blockDim.x) {
    const int32_t bits = __popc(f.bitmap[w]);
    before += w < request * words ? bits : 0;
    all += bits;
    if (grouping) {
      const int32_t sel = __popc(f.selected[w]);
      sel_before += w < request * words ? sel : 0;
      sel_all += sel;
    }
  }
  const int32_t row_owner =
      ukv_fused_row_owner(f, static_cast<int>(threadIdx.x), request);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    before += __shfl_xor_sync(0xffffffffu, before, offset);
    all += __shfl_xor_sync(0xffffffffu, all, offset);
    sel_before += __shfl_xor_sync(0xffffffffu, sel_before, offset);
    sel_all += __shfl_xor_sync(0xffffffffu, sel_all, offset);
  }
  if (lane == 0) {
    s_warp_before[warp] = before;
    s_warp_all[warp] = all;
    s_sel_before[warp] = sel_before;
    s_sel_all[warp] = sel_all;
  }
  ukv_fused_collect_rows(0, row_owner, s_rows, &s_num_rows, s_warp_totals);
  int32_t total = 0;
  int32_t scan_begin = 0;
  int32_t sel_total = 0;
  int32_t sel_begin = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    scan_begin += s_warp_before[w];
    total += s_warp_all[w];
    sel_begin += s_sel_before[w];
    sel_total += s_sel_all[w];
  }
  // The admission's packed block (ukv_group_pages_packed_on_device_c layout).
  const int32_t cap = f.packed_pages_cap;
  int32_t* const pk_sel_off = grouping ? f.packed + 2 : nullptr;
  int32_t* const pk_mis_off =
      grouping ? pk_sel_off + num_requests + 1 : nullptr;
  int32_t* const pk_sel_pages =
      grouping ? pk_mis_off + num_requests + 1 : nullptr;
  int32_t* const pk_mis_pages = grouping ? pk_sel_pages + cap : nullptr;
  int32_t* const pk_counts =
      grouping && f.packed_counts ? pk_mis_pages + cap : nullptr;
  uint8_t* const pk_flags =
      grouping ? reinterpret_cast<uint8_t*>(pk_mis_pages + cap +
                                            (f.packed_counts ? cap : 0))
               : nullptr;

  // A round past the event's slots produces nothing (offsets all zero), as
  // the single-CTA publish does.
  const bool overflow = total > f.max_miss_pages;

  // One bitmap word per thread: a block scan of the popcounts places every
  // thread's pages, so the page ids come out ascending.
  const int32_t count = __popc(word);
  int32_t inclusive = count;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) {
      inclusive += up;
    }
  }
  if (lane == 31) {
    s_warp_totals[warp] = inclusive;
  }
  __syncthreads();
  int32_t cursor = inclusive - count;
  int32_t row_pages = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    cursor += w < warp ? s_warp_totals[w] : 0;
    row_pages += s_warp_totals[w];
  }
  const int32_t begin = overflow ? 0 : scan_begin;
  const int32_t end = overflow ? 0 : scan_begin + row_pages;
  cursor += begin;
  const int32_t num_pages = end - begin;
  const bool staged = num_pages <= kFusedSmemPages;
  if (threadIdx.x == 0) {
    if (overflow && request == 0) {
      ukv_raise_fault(f.control, UKV_FAULT_CAPACITY_OVERFLOW, total);
    }
    f.offsets_out[request] = begin;
    if (request == num_requests - 1) {
      f.offsets_out[num_requests] = end;
    }
    if (request == 0) {
      *f.total_out = overflow ? 0 : total;
    }
  }
  if (word != 0u) {
    if (overflow && f.row_mask_acc != nullptr) {
      // Nothing is emitted, but the accumulator must still be left clean.
      for (uint32_t rest = word; rest != 0u; rest &= rest - 1u) {
        f.row_mask_acc[static_cast<int64_t>(request) * f.page_stride +
                       threadIdx.x * 32 + __ffs(static_cast<int>(rest)) - 1] =
            0ull;
      }
    }
    for (uint32_t bits = word; bits != 0u && cursor < end; ++cursor) {
      const int32_t page_id = static_cast<int32_t>(threadIdx.x) * 32 +
                              __ffs(static_cast<int>(bits)) - 1;
      bits &= bits - 1u;
      f.page_ids_out[cursor] = page_id;
      if (staged) {
        s_pages[cursor - begin] = page_id;
      }
      if (grouping && cursor < cap) {
        pk_mis_pages[cursor] = page_id;
      }
    }
  }
  __syncthreads();
  const int32_t* pages = staged ? s_pages : f.page_ids_out + begin;
  // The first row this CTA maps: its columns load while the publish runs.
  const int32_t first_entry = s_num_rows > 0 ? s_rows[0] : kFusedEmptyRow;
  UkvMapRowInputs first_inputs;
  ukv_map_row_load(first_entry & ~kFusedEmptyRow,
                   (first_entry & kFusedEmptyRow) == 0, f.topk, f.is_remote,
                   f.topk_width, first_inputs);

  // copy_mode 9: ukv_emit_row_masks for this request. The masks and their
  // pages' selected counts stay in shared memory for the widening when they
  // fit (and the event's slots hold every page).
  int32_t stop = end;
  bool masks_in_smem = false;
  const unsigned long long full = f.full_mask;
  if (f.masks_out != nullptr) {
    const int64_t acc_row = static_cast<int64_t>(request) * f.page_stride;
    if (end > f.mask_capacity && threadIdx.x == 0) {
      ukv_raise_fault(f.control, UKV_FAULT_CAPACITY_OVERFLOW, end);
    }
    stop =
        static_cast<int32_t>(min(static_cast<int64_t>(end), f.mask_capacity));
    masks_in_smem = staged && stop == end;
    for (int32_t i = threadIdx.x; i < num_pages; i += blockDim.x) {
      const int32_t page = pages[i];
      unsigned long long* cell = f.row_mask_acc + acc_row + page;
      const unsigned long long mask = f.full_pages < 0 ? full : *cell;
      *cell = 0ull;
      if (masks_in_smem) {
        s_masks[i] = mask;
        if (f.selected_counts != nullptr) {
          s_keys[i] =
              mask == full
                  ? 0u
                  : (min(f.selected_counts[acc_row + page], 0xFFFFu) << 16) |
                        (0xFFFFu - static_cast<uint32_t>(i));
        }
      } else if (begin + i < stop) {
        f.masks_out[begin + i] = mask;
      }
    }
    __syncthreads();
    // Widen the full_pages most-selected partial pages, lower compact
    // position first on ties: a partial page is widened when fewer than
    // full_pages partial pages outrank it.
    if (f.selected_counts != nullptr && f.full_pages > 0 && masks_in_smem) {
      const int32_t padded = (num_pages + 3) & ~3;
      for (int32_t i = num_pages + threadIdx.x; i < padded; i += blockDim.x) {
        s_keys[i] = 0u;
      }
      __syncthreads();
      bool widen[kFusedSmemPages / kFusedPublishThreads] = {};
#pragma unroll
      for (int r = 0; r < kFusedSmemPages / kFusedPublishThreads; ++r) {
        const int32_t i = threadIdx.x + r * kFusedPublishThreads;
        const uint32_t mine = i < num_pages ? s_keys[i] : 0u;
        if (mine == 0u) {
          continue;
        }
        int rank = 0;
        for (int32_t j = 0; j < padded && rank < f.full_pages; j += 4) {
          const uint4 other = *reinterpret_cast<const uint4*>(s_keys + j);
          rank += (other.x > mine) + (other.y > mine) + (other.z > mine) +
                  (other.w > mine);
        }
        widen[r] = rank < f.full_pages;
      }
      __syncthreads();
#pragma unroll
      for (int r = 0; r < kFusedSmemPages / kFusedPublishThreads; ++r) {
        if (widen[r]) {
          s_masks[threadIdx.x + r * kFusedPublishThreads] = full;
        }
      }
    } else if (warp == 0 && f.selected_counts != nullptr && f.full_pages > 0) {
      for (int k = 0; k < f.full_pages; ++k) {
        int32_t best = -1;
        uint32_t best_count = 0;
        for (int32_t i = lane; i < stop - begin; i += 32) {
          const unsigned long long mask =
              masks_in_smem ? s_masks[i] : f.masks_out[begin + i];
          if (mask == full) {
            continue;
          }
          const uint32_t selected = f.selected_counts[acc_row + pages[i]];
          if (best < 0 || selected > best_count) {
            best = i;
            best_count = selected;
          }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          const int32_t other = __shfl_xor_sync(0xffffffffu, best, offset);
          const uint32_t other_count =
              __shfl_xor_sync(0xffffffffu, best_count, offset);
          if (other >= 0 && (best < 0 || other_count > best_count ||
                             (other_count == best_count && other < best))) {
            best = other;
            best_count = other_count;
          }
        }
        if (best < 0) {
          break;
        }
        if (lane == 0) {
          if (masks_in_smem) {
            s_masks[best] = full;
          } else {
            f.masks_out[begin + best] = full;
          }
        }
        __syncwarp();
      }
    }
  }
  // The slot. Only this round's release can occupy a free slot again, and
  // the wire writes issue after the probe returned, so a free probe needs no
  // further wait; an occupied one is waited out (bounded) as the single-CTA
  // publish does.
  if (threadIdx.x == 0) {
    int skip = overflow ? 1 : 0;
    if (publish && !overflow) {
      if (slot_probe != 0u) {
        int iters = 0;
        while (ukv_acquire_load_u32(&f.control->request_ready) != 0u) {
          if (f.slot_wait_iters > 0 && ++iters > f.slot_wait_iters) {
            ukv_raise_fault(f.control, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
            skip = 1;
            break;
          }
          __nanosleep(64);
        }
      }
    }
    s_skip_wire = skip;
  }
  __syncthreads();
  const bool wire = publish && s_skip_wire == 0;
  if (f.masks_out != nullptr) {
    for (int32_t i = threadIdx.x; i < stop - begin; i += blockDim.x) {
      const unsigned long long mask =
          masks_in_smem ? s_masks[i] : f.masks_out[begin + i];
      if (masks_in_smem) {
        f.masks_out[begin + i] = mask;
      }
      f.whole_out[begin + i] = mask == full ? 1 : 0;
      if (grouping && begin + i < f.packed_flag_len) {
        pk_flags[begin + i] = mask == full ? 1 : 0;
      }
      if (wire) {
        f.request->row_masks[begin + i] = mask;
      }
    }
  }
  if (wire) {
    for (int32_t i = threadIdx.x; i < num_pages; i += blockDim.x) {
      f.request->logical_page_ids[begin + i] = static_cast<uint32_t>(pages[i]);
    }
    if (threadIdx.x == 0) {
      f.request->request_page_offsets[request] = static_cast<uint32_t>(begin);
      if (request == num_requests - 1) {
        f.request->request_page_offsets[num_requests] =
            static_cast<uint32_t>(end);
      }
      f.request->prefill_request_ids[request] = f.prefill_request_ids[request];
      if (request == 0) {
        f.request->request_count = static_cast<uint32_t>(num_requests);
        f.request->layer_index = f.layer_index;
        f.request->fetch_seq = f.fetch_seq;
        f.request->staging_slot_base = f.staging_slot_base;
      }
    }
  }

  // Publish once every request's payload is written. The block barrier
  // hands this CTA's writes to thread 0, whose acq_rel ticket passes them to
  // the last CTA; its system-scope release store carries them all. Every CTA
  // has read the whole bitmap before its ticket, so the last one clears it
  // for the next round.
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t mine =
        1u + (s_skip_wire != 0 && !overflow ? kFusedVeto : 0u);
    const uint32_t prior = ukv_acq_rel_add_u32(f.sync, mine);
    const bool last =
        (prior & (kFusedVeto - 1u)) == static_cast<uint32_t>(num_requests - 1);
    if (last) {
      if (publish && !overflow && prior + mine < kFusedVeto) {
        ukv_release_store_u32(&f.control->request_ready, 1u);
        ukv_debug_stamp(f.debug_ts, 9);
      }
      f.sync[0] = 0u;
    }
    s_last = last;
  }
  __syncthreads();
  if (s_last) {
    for (int w = threadIdx.x; w < num_requests * words; w += blockDim.x) {
      f.bitmap[w] = 0u;
      if (grouping) {
        f.selected[w] = 0u;
      }
    }
  }

  // The admission grouping's selected CSR, after the release so the fetch
  // never waits for it. One page per thread: its slot is its word's offset
  // plus the selected pages below it in the word. The widening keys are dead
  // by now, so their shared memory holds the words and their offsets.
  const int64_t counts_row = static_cast<int64_t>(request) * f.page_stride;
  if (grouping) {
    const int32_t sel_count = __popc(sel_word);
    int32_t sel_incl = sel_count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, sel_incl, offset);
      if (lane >= offset) {
        sel_incl += up;
      }
    }
    if (lane == 31) {
      s_sel_totals[warp] = sel_incl;
    }
    __syncthreads();
    int32_t sel_cursor = sel_begin + sel_incl - sel_count;
    int32_t sel_row_pages = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sel_cursor += w < warp ? s_sel_totals[w] : 0;
      sel_row_pages += s_sel_totals[w];
    }
    uint32_t* const s_sel_base = s_keys;
    uint32_t* const s_sel_bits = s_keys + UKV_BITMAP_WORDS_PER_REQUEST;
    if (static_cast<int>(threadIdx.x) < words) {
      s_sel_base[threadIdx.x] = static_cast<uint32_t>(sel_cursor);
      s_sel_bits[threadIdx.x] = sel_word;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < f.page_stride; p += blockDim.x) {
      const uint32_t bits = s_sel_bits[p >> 5];
      const uint32_t bit = 1u << (p & 31);
      if ((bits & bit) == 0u) {
        continue;
      }
      const int32_t slot =
          static_cast<int32_t>(s_sel_base[p >> 5]) + __popc(bits & (bit - 1u));
      if (slot < cap) {
        pk_sel_pages[slot] = p;
        if (pk_counts != nullptr) {
          pk_counts[slot] =
              static_cast<int32_t>(f.selected_counts[counts_row + p]);
        }
      }
    }
    if (threadIdx.x == 0) {
      const bool sel_overflow = sel_total > cap;
      pk_sel_off[request] = sel_overflow ? 0 : sel_begin;
      pk_mis_off[request] = begin;
      if (request == num_requests - 1) {
        pk_sel_off[num_requests] = sel_overflow ? 0 : sel_begin + sel_row_pages;
        pk_mis_off[num_requests] = end;
      }
      if (request == 0) {
        // Non-zero sends the admission worker to its host grouping.
        f.packed[0] = sel_overflow ? 1 : 0;
        f.packed[1] = overflow || total > cap ? 1 : 0;
      }
    }
  }
  // The next round's detect_mark accumulates into a clean counts row.
  if (f.selected_counts != nullptr) {
    __syncthreads();
    for (int p = threadIdx.x; p < f.page_stride; p += blockDim.x) {
      f.selected_counts[counts_row + p] = 0u;
    }
  }

  // The map: this request's rows, and with CTA 0 the rows no request owns.
  const unsigned long long* request_masks =
      masks_in_smem ? s_masks
                    : (f.masks_out == nullptr ? nullptr : f.masks_out + begin);
  for (int first = 0; first < f.num_tokens; first += kFusedPublishThreads) {
    if (first > 0) {
      ukv_fused_collect_rows(
          first,
          ukv_fused_row_owner(f, first + static_cast<int>(threadIdx.x),
                              request),
          s_rows, &s_num_rows, s_warp_totals);
    }
    const int rows = s_num_rows;
    for (int i = 0; i < rows; ++i) {
      const int32_t entry = s_rows[i];
      const int row = entry & ~kFusedEmptyRow;
      UkvMapRowInputs in;
      if (first == 0 && i == 0) {
        in = first_inputs;
      } else {
        ukv_map_row_load(row, (entry & kFusedEmptyRow) == 0, f.topk,
                         f.is_remote, f.topk_width, in);
      }
      ukv_map_row(
          row, in, pages, begin, num_pages, f.topk_width, f.storage_block_size,
          static_cast<int32_t>(f.staging_slot_base), f.staging_token_indices,
          f.staging_token_counts, f.control, request_masks, s_warp_totals);
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// Token-addressed fused publish + admission grouping
// (ukv_publish_and_group_token_rows_kernel), single 1024-thread CTA.
//
// Token-addressed staging assigns each page's first staged row from a global
// prefix scan over every request's whole_out and partial-page popcounts
// (ukv_emit_staging_rows), so per-request CTAs cannot map independently
// without a grid barrier. Instead, one 32-warp CTA emits the compact plan,
// widens the full_pages most-selected pages per request, scans staging_rows,
// publishes the FetchRequest immediately so the producer copy engine starts,
// and then writes the packed admission grouping (selected CSR + miss CSR +
// whole flags) while cleaning all detect_mark accumulators for the next layer.
// The subsequent ukv_map_staging_token_indices_row_kernel maps the token rows
// using the emitted staging_rows. Both kernels capture cleanly into
// LayoutGraph.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ukv_emit_row_masks_untagged(
    const UkvFusedPublishArgs& f, int lane, int32_t begin, int32_t end,
    const int32_t* __restrict__ page_ids, int request, bool wire) {
  const int64_t row = static_cast<int64_t>(request) * f.page_stride;
  if (end > f.mask_capacity && lane == 0) {
    ukv_raise_fault(f.control, UKV_FAULT_CAPACITY_OVERFLOW, end);
  }
  const int32_t stop =
      static_cast<int32_t>(min(static_cast<int64_t>(end), f.mask_capacity));
  const unsigned long long full = f.full_mask;
  const bool widen = f.full_pages > 0 && f.selected_counts != nullptr;
  const bool widen_local = widen && f.full_pages <= kUkvWidenLocal;
  uint32_t candidates[kUkvWidenLocal];
#pragma unroll
  for (int i = 0; i < kUkvWidenLocal; ++i) {
    candidates[i] = 0u;
  }
  for (int32_t p = begin + lane; p < end; p += 32) {
    const int32_t page = page_ids[p];
    unsigned long long* cell = f.row_mask_acc + row + page;
    const unsigned long long rows = *cell;
    *cell = 0ull;
    if (p < stop) {
      const unsigned long long mask = f.full_pages < 0 ? full : rows;
      f.masks_out[p] = mask;
      if (widen_local && mask != full) {
        uint32_t key = ukv_widen_key(f.selected_counts[row + page], p);
#pragma unroll
        for (int i = 0; i < kUkvWidenLocal; ++i) {
          if (i < f.full_pages && key > candidates[i]) {
            const uint32_t displaced = candidates[i];
            candidates[i] = key;
            key = displaced;
          }
        }
      }
    }
  }
  __syncwarp();
  for (int k = 0; widen_local && k < f.full_pages; ++k) {
    const uint32_t top = __reduce_max_sync(0xffffffffu, candidates[0]);
    if (top == 0u) {
      break;
    }
    if (candidates[0] == top) {
#pragma unroll
      for (int i = 0; i + 1 < kUkvWidenLocal; ++i) {
        candidates[i] = candidates[i + 1];
      }
      candidates[kUkvWidenLocal - 1] = 0u;
    }
    if (lane == 0) {
      f.masks_out[ukv_widen_position(top)] = full;
    }
  }
  __syncwarp();
  for (int k = 0; widen && !widen_local && k < f.full_pages; ++k) {
    int32_t best = -1;
    uint32_t best_count = 0;
    for (int32_t p = begin + lane; p < stop; p += 32) {
      if (f.masks_out[p] == full) {
        continue;
      }
      const uint32_t count = f.selected_counts[row + page_ids[p]];
      if (best < 0 || count > best_count) {
        best = p;
        best_count = count;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const int32_t other = __shfl_xor_sync(0xffffffffu, best, offset);
      const uint32_t other_count =
          __shfl_xor_sync(0xffffffffu, best_count, offset);
      if (other >= 0 && (best < 0 || other_count > best_count ||
                         (other_count == best_count && other < best))) {
        best = other;
        best_count = other_count;
      }
    }
    if (best < 0) {
      break;
    }
    if (lane == 0) {
      f.masks_out[best] = full;
    }
    __syncwarp();
  }
  const bool grouping = f.packed != nullptr && f.selected != nullptr;
  const int32_t cap = f.packed_pages_cap;
  uint8_t* const pk_flags =
      grouping
          ? reinterpret_cast<uint8_t*>(f.packed + 2 + 2 * (f.num_requests + 1) +
                                       (f.packed_counts ? 3 : 2) * cap)
          : nullptr;
  for (int32_t p = begin + lane; p < stop; p += 32) {
    const unsigned long long mask = f.masks_out[p];
    const uint8_t is_whole = mask == full ? 1 : 0;
    f.whole_out[p] = is_whole;
    if (grouping && p < f.packed_flag_len) {
      pk_flags[p] = is_whole;
    }
    if (wire) {
      f.request->row_masks[p] = mask;
    }
  }
}

__device__ __forceinline__ void ukv_emit_row_masks_untagged_multiwarp(
    const UkvFusedPublishArgs& f, int warp, int lane, bool active, int request,
    int sub, int W, int32_t begin, int32_t end,
    const int32_t* __restrict__ page_ids, bool wire) {
  __shared__ uint32_t s_widen[2][32];
  __shared__ int32_t s_widen_best[2][32];
  __shared__ uint32_t s_widen_cnt[2][32];
  const int64_t row = static_cast<int64_t>(request) * f.page_stride;
  if (active && sub == 0 && lane == 0 && end > f.mask_capacity) {
    ukv_raise_fault(f.control, UKV_FAULT_CAPACITY_OVERFLOW, end);
  }
  const int32_t stop =
      static_cast<int32_t>(min(static_cast<int64_t>(end), f.mask_capacity));
  const unsigned long long full = f.full_mask;
  const bool widen = f.full_pages > 0 && f.selected_counts != nullptr;
  const bool widen_local = widen && f.full_pages <= kUkvWidenLocal;
  const int tid_req = sub * 32 + lane;
  const int threads_req = W * 32;

  uint32_t candidates[kUkvWidenLocal];
#pragma unroll
  for (int i = 0; i < kUkvWidenLocal; ++i) {
    candidates[i] = 0u;
  }
  if (active) {
    for (int32_t p = begin + tid_req; p < end; p += threads_req) {
      const int32_t page = page_ids[p];
      unsigned long long* cell = f.row_mask_acc + row + page;
      const unsigned long long rows = *cell;
      *cell = 0ull;
      if (p < stop) {
        const unsigned long long mask = f.full_pages < 0 ? full : rows;
        f.masks_out[p] = mask;
        if (widen_local && mask != full) {
          uint32_t key = ukv_widen_key(f.selected_counts[row + page], p);
#pragma unroll
          for (int i = 0; i < kUkvWidenLocal; ++i) {
            if (i < f.full_pages && key > candidates[i]) {
              const uint32_t displaced = candidates[i];
              candidates[i] = key;
              key = displaced;
            }
          }
        }
      }
    }
  }
  for (int k = 0; widen_local && k < f.full_pages; ++k) {
    const uint32_t warp_top =
        active ? __reduce_max_sync(0xffffffffu, candidates[0]) : 0u;
    if (lane == 0) {
      s_widen[k & 1][warp] = warp_top;
    }
    __syncthreads();
    if (active) {
      uint32_t top = 0u;
      const int base_w = request * W;
      for (int j = 0; j < W; ++j) {
        top = max(top, s_widen[k & 1][base_w + j]);
      }
      if (top != 0u) {
        if (candidates[0] == top) {
#pragma unroll
          for (int i = 0; i + 1 < kUkvWidenLocal; ++i) {
            candidates[i] = candidates[i + 1];
          }
          candidates[kUkvWidenLocal - 1] = 0u;
        }
        if (sub == 0 && lane == 0) {
          f.masks_out[ukv_widen_position(top)] = full;
        }
      }
    }
  }
  for (int k = 0; widen && !widen_local && k < f.full_pages; ++k) {
    if (k > 0) {
      __syncthreads();
    }
    int32_t best = -1;
    uint32_t best_count = 0;
    if (active) {
      for (int32_t p = begin + tid_req; p < stop; p += threads_req) {
        if (f.masks_out[p] == full) {
          continue;
        }
        const uint32_t count = f.selected_counts[row + page_ids[p]];
        if (best < 0 || count > best_count) {
          best = p;
          best_count = count;
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const int32_t other = __shfl_xor_sync(0xffffffffu, best, offset);
        const uint32_t other_count =
            __shfl_xor_sync(0xffffffffu, best_count, offset);
        if (other >= 0 && (best < 0 || other_count > best_count ||
                           (other_count == best_count && other < best))) {
          best = other;
          best_count = other_count;
        }
      }
    }
    if (lane == 0) {
      s_widen_best[k & 1][warp] = best;
      s_widen_cnt[k & 1][warp] = best_count;
    }
    __syncthreads();
    if (active && sub == 0 && lane == 0) {
      int32_t g_best = -1;
      uint32_t g_cnt = 0;
      const int base_w = request * W;
      for (int j = 0; j < W; ++j) {
        const int32_t b = s_widen_best[k & 1][base_w + j];
        const uint32_t c = s_widen_cnt[k & 1][base_w + j];
        if (b >= 0 && (g_best < 0 || c > g_cnt || (c == g_cnt && b < g_best))) {
          g_best = b;
          g_cnt = c;
        }
      }
      if (g_best >= 0) {
        f.masks_out[g_best] = full;
      }
    }
  }
  if (widen) {
    __syncthreads();
  }
  if (active) {
    const bool grouping = f.packed != nullptr && f.selected != nullptr;
    const int32_t cap = f.packed_pages_cap;
    uint8_t* const pk_flags =
        grouping ? reinterpret_cast<uint8_t*>(f.packed + 2 +
                                              2 * (f.num_requests + 1) +
                                              (f.packed_counts ? 3 : 2) * cap)
                 : nullptr;
    for (int32_t p = begin + tid_req; p < stop; p += threads_req) {
      const unsigned long long mask = f.masks_out[p];
      const uint8_t is_whole = mask == full ? 1 : 0;
      f.whole_out[p] = is_whole;
      if (grouping && p < f.packed_flag_len) {
        pk_flags[p] = is_whole;
      }
      if (wire) {
        f.request->row_masks[p] = mask;
      }
    }
  }
}

__global__ void __launch_bounds__(kPublishThreads)
    ukv_publish_and_group_token_rows_kernel(UkvFusedPublishArgs f) {
  __shared__ int32_t s_offsets[UKV_MAX_BATCH_REQUESTS + 1];
  __shared__ int32_t s_sel_offsets[UKV_MAX_BATCH_REQUESTS + 1];
  __shared__ int32_t s_warp_miss[32];
  __shared__ int32_t s_warp_sel[32];
  __shared__ int s_skip_wire;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int num_warps = static_cast<int>(blockDim.x) >> 5;
  const int num_requests = f.num_requests;
  const int words = f.page_stride / 32;
  const int words_per_lane = (words + 31) / 32;
  const bool multi_prod =
      (f.num_producers > 1 && f.req_producer_slots != nullptr);
  const bool follower_only = (f.follower_only != 0);
  const bool publish =
      !follower_only &&
      (multi_prod
           ? (f.multi_requests[0] != nullptr && f.multi_controls[0] != nullptr)
           : (f.request != nullptr && f.control != nullptr));
  const bool follower_stamp_seq =
      follower_only &&
      (multi_prod ? (f.multi_requests[0] != nullptr) : (f.request != nullptr));
  const bool grouping = f.packed != nullptr && f.selected != nullptr;

  const int W =
      (num_requests > 0 && num_requests <= 16) ? (num_warps / num_requests) : 1;
  const int active_warps = num_requests * W;
  const bool multi_active = (W > 1) && (warp < active_warps);
  const int mw_r = multi_active ? (warp / W) : 0;
  const int mw_sub = multi_active ? (warp % W) : 0;
  const int mw_tid = mw_sub * 32 + lane;
  const int mw_per = (words + W * 32 - 1) / (W * 32);
  const int mw_lo = min(words, mw_tid * mw_per);
  const int mw_hi = min(words, mw_lo + mw_per);

  if (W > 1) {
    if (multi_active) {
      const uint32_t* req_words = f.bitmap + static_cast<int64_t>(mw_r) * words;
      int32_t count = 0;
      for (int w = mw_lo; w < mw_hi; ++w) {
        count += __popc(req_words[w]);
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        count += __shfl_down_sync(0xffffffffu, count, offset);
      }
      if (lane == 0) {
        s_warp_miss[warp] = count;
      }
      if (grouping) {
        const uint32_t* sel_words =
            f.selected + static_cast<int64_t>(mw_r) * words;
        int32_t sel_count = 0;
        for (int w = mw_lo; w < mw_hi; ++w) {
          sel_count += __popc(sel_words[w]);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          sel_count += __shfl_down_sync(0xffffffffu, sel_count, offset);
        }
        if (lane == 0) {
          s_warp_sel[warp] = sel_count;
        }
      }
    }
  } else {
    for (int r = warp; r < num_requests; r += num_warps) {
      const uint32_t* req_words = f.bitmap + static_cast<int64_t>(r) * words;
      const int w_lo = min(words, lane * words_per_lane);
      const int w_hi = min(words, w_lo + words_per_lane);
      int32_t count = 0;
      for (int w = w_lo; w < w_hi; ++w) {
        count += __popc(req_words[w]);
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        count += __shfl_down_sync(0xffffffffu, count, offset);
      }
      if (lane == 0) {
        s_offsets[r] = count;
      }
      if (grouping) {
        const uint32_t* sel_words =
            f.selected + static_cast<int64_t>(r) * words;
        int32_t sel_count = 0;
        for (int w = w_lo; w < w_hi; ++w) {
          sel_count += __popc(sel_words[w]);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          sel_count += __shfl_down_sync(0xffffffffu, sel_count, offset);
        }
        if (lane == 0) {
          s_sel_offsets[r] = sel_count;
        }
      }
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    if (W > 1) {
      int32_t running = 0;
      for (int r = 0; r < num_requests; ++r) {
        s_offsets[r] = running;
        for (int j = 0; j < W; ++j) {
          const int32_t c = s_warp_miss[r * W + j];
          s_warp_miss[r * W + j] = running;
          running += c;
        }
      }
      s_offsets[num_requests] = running;
    } else {
      int32_t running = 0;
      for (int r = 0; r < num_requests; ++r) {
        const int32_t count = s_offsets[r];
        s_offsets[r] = running;
        running += count;
      }
      s_offsets[num_requests] = running;
    }
    int32_t running = s_offsets[num_requests];
    const bool overflow = running > f.max_miss_pages;
    s_skip_wire = overflow ? 1 : 0;
    if (overflow) {
      ukv_raise_fault(f.control, UKV_FAULT_CAPACITY_OVERFLOW, running);
      running = 0;
      for (int r = 0; r <= num_requests; ++r) {
        s_offsets[r] = 0;
      }
      if (W > 1) {
        for (int w = 0; w < active_warps; ++w) {
          s_warp_miss[w] = 0;
        }
      }
    }
    if (f.total_out != nullptr) {
      *f.total_out = running;
    }
    if (grouping) {
      int32_t sel_running = 0;
      if (W > 1) {
        for (int r = 0; r < num_requests; ++r) {
          s_sel_offsets[r] = sel_running;
          for (int j = 0; j < W; ++j) {
            const int32_t c = s_warp_sel[r * W + j];
            s_warp_sel[r * W + j] = sel_running;
            sel_running += c;
          }
        }
      } else {
        for (int r = 0; r < num_requests; ++r) {
          const int32_t sel_c = s_sel_offsets[r];
          s_sel_offsets[r] = sel_running;
          sel_running += sel_c;
        }
      }
      s_sel_offsets[num_requests] = sel_running;
      const bool sel_overflow = sel_running > f.packed_pages_cap;
      f.packed[0] = sel_overflow ? 1 : 0;
      f.packed[1] = (overflow || running > f.packed_pages_cap) ? 1 : 0;
      if (sel_overflow) {
        for (int r = 0; r <= num_requests; ++r) {
          s_sel_offsets[r] = 0;
        }
        if (W > 1) {
          for (int w = 0; w < active_warps; ++w) {
            s_warp_sel[w] = 0;
          }
        }
      }
    }
    if (publish && !overflow) {
      if (multi_prod) {
        for (int p = 0; p < f.num_producers; ++p) {
          FetchControl* ctl = f.multi_controls[p];
          if (ctl == nullptr) continue;
          int iters = 0;
          while (ukv_acquire_load_u32(&ctl->request_ready) != 0u) {
            if (f.slot_wait_iters > 0 && ++iters > f.slot_wait_iters) {
              ukv_raise_fault(ctl, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
              s_skip_wire = 1;
              break;
            }
            __nanosleep(64);
          }
          if (s_skip_wire != 0) break;
        }
      } else {
        int iters = 0;
        while (ukv_acquire_load_u32(&f.control->request_ready) != 0u) {
          if (f.slot_wait_iters > 0 && ++iters > f.slot_wait_iters) {
            ukv_raise_fault(f.control, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
            s_skip_wire = 1;
            break;
          }
          __nanosleep(64);
        }
      }
    }
  }
  __syncthreads();
  const bool publish_wire = publish && (s_skip_wire == 0);
  const bool single_publish_wire = publish_wire && !multi_prod;

  const int32_t cap = f.packed_pages_cap;
  int32_t* const pk_sel_off = grouping ? f.packed + 2 : nullptr;
  int32_t* const pk_mis_off =
      grouping ? pk_sel_off + num_requests + 1 : nullptr;
  int32_t* const pk_sel_pages =
      grouping ? pk_mis_off + num_requests + 1 : nullptr;
  int32_t* const pk_mis_pages = grouping ? pk_sel_pages + cap : nullptr;
  int32_t* const pk_counts =
      grouping && f.packed_counts ? pk_mis_pages + cap : nullptr;

  for (int r = threadIdx.x; r <= num_requests; r += blockDim.x) {
    f.offsets_out[r] = s_offsets[r];
    if (grouping) {
      pk_sel_off[r] = s_sel_offsets[r];
      pk_mis_off[r] = s_offsets[r];
    }
    if (single_publish_wire) {
      f.request->request_page_offsets[r] = static_cast<uint32_t>(s_offsets[r]);
    }
  }
  if (single_publish_wire) {
    for (int r = threadIdx.x; r < num_requests; r += blockDim.x) {
      f.request->prefill_request_ids[r] = f.prefill_request_ids[r];
    }
  }

  // Emit miss pages in ascending order per request, clean bitmap (and clean
  // row_mask_acc on overflow where ukv_emit_row_masks_untagged emits 0 pages).
  if (W > 1) {
    if (multi_active) {
      uint32_t* req_words = f.bitmap + static_cast<int64_t>(mw_r) * words;
      int32_t count = 0;
      for (int w = mw_lo; w < mw_hi; ++w) {
        count += __popc(req_words[w]);
      }
      int32_t inclusive = count;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) {
          inclusive += up;
        }
      }
      const int32_t begin = s_offsets[mw_r];
      const int32_t end = s_offsets[mw_r + 1];
      int32_t cursor = s_warp_miss[warp] + inclusive - count;
      const int64_t acc_row = static_cast<int64_t>(mw_r) * f.page_stride;
      for (int w = mw_lo; w < mw_hi; ++w) {
        uint32_t word = req_words[w];
        req_words[w] = 0u;
        if (end == begin && word != 0u && f.row_mask_acc != nullptr) {
          while (word != 0u) {
            const int bit = __ffs(static_cast<int>(word)) - 1;
            word &= word - 1u;
            f.row_mask_acc[acc_row + w * 32 + bit] = 0ull;
          }
          continue;
        }
        while (word != 0u && cursor < end) {
          const int bit = __ffs(static_cast<int>(word)) - 1;
          word &= word - 1u;
          const int32_t page_id = w * 32 + bit;
          f.page_ids_out[cursor] = page_id;
          if (grouping && cursor < cap) {
            pk_mis_pages[cursor] = page_id;
          }
          if (single_publish_wire) {
            f.request->logical_page_ids[cursor] =
                static_cast<uint32_t>(page_id);
          }
          ++cursor;
        }
      }
    }
    if (f.masks_out != nullptr) {
      __syncthreads();
      const int32_t begin = multi_active ? s_offsets[mw_r] : 0;
      const int32_t end = multi_active ? s_offsets[mw_r + 1] : 0;
      ukv_emit_row_masks_untagged_multiwarp(
          f, warp, lane, multi_active, mw_r, mw_sub, W, begin, end,
          f.page_ids_out, single_publish_wire);
    }
  } else {
    for (int r = warp; r < num_requests; r += num_warps) {
      uint32_t* req_words = f.bitmap + static_cast<int64_t>(r) * words;
      const int w_lo = min(words, lane * words_per_lane);
      const int w_hi = min(words, w_lo + words_per_lane);
      int32_t count = 0;
      for (int w = w_lo; w < w_hi; ++w) {
        count += __popc(req_words[w]);
      }
      int32_t inclusive = count;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) {
          inclusive += up;
        }
      }
      const int32_t begin = s_offsets[r];
      const int32_t end = s_offsets[r + 1];
      int32_t cursor = begin + inclusive - count;
      const int64_t acc_row = static_cast<int64_t>(r) * f.page_stride;
      for (int w = w_lo; w < w_hi; ++w) {
        uint32_t word = req_words[w];
        req_words[w] = 0u;
        if (end == begin && word != 0u && f.row_mask_acc != nullptr) {
          while (word != 0u) {
            const int bit = __ffs(static_cast<int>(word)) - 1;
            word &= word - 1u;
            f.row_mask_acc[acc_row + w * 32 + bit] = 0ull;
          }
          continue;
        }
        while (word != 0u && cursor < end) {
          const int bit = __ffs(static_cast<int>(word)) - 1;
          word &= word - 1u;
          const int32_t page_id = w * 32 + bit;
          f.page_ids_out[cursor] = page_id;
          if (grouping && cursor < cap) {
            pk_mis_pages[cursor] = page_id;
          }
          if (single_publish_wire) {
            f.request->logical_page_ids[cursor] =
                static_cast<uint32_t>(page_id);
          }
          ++cursor;
        }
      }
      if (f.masks_out != nullptr) {
        __syncwarp();
        ukv_emit_row_masks_untagged(f, lane, begin, end, f.page_ids_out, r,
                                    single_publish_wire);
      }
    }
  }
  __syncthreads();

  if (f.rows_out != nullptr) {
    UkvMaskEmit emit{};
    emit.masks_out = f.masks_out;
    emit.whole_out = f.whole_out;
    emit.capacity = f.mask_capacity;
    emit.rows_out = f.rows_out;
    emit.page_rows = f.storage_block_size;
    emit.row_capacity = f.max_staging_rows;
    const int32_t pages = static_cast<int32_t>(
        min(static_cast<int64_t>(s_offsets[num_requests]), f.mask_capacity));
    const int64_t rows =
        ukv_emit_staging_rows(emit, pages, single_publish_wire, f.request);
    if (threadIdx.x == 0 && rows > f.max_staging_rows) {
      FetchControl* fault_ctl = multi_prod ? f.multi_controls[0] : f.control;
      ukv_raise_fault(fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW,
                      static_cast<int32_t>(min(rows, int64_t{INT32_MAX})));
      s_skip_wire = 1;
    }
    __syncthreads();
  }

  // Publish immediately so the producer copy engine(s) start while this CTA
  // finishes admission grouping and accumulator cleanup below!
  if (multi_prod && publish_wire && s_skip_wire == 0) {
    // Scatter each request's compacted miss pages, row_masks, and staging_rows
    // into its owning producer's FetchRequest. Because staging_rows were
    // assigned globally across all requests, different producers write strictly
    // disjoint row slices of the shared D staging buffer with zero conflict.
    __shared__ int32_t s_p_req_cnt[UKV_MAX_PRODUCERS];
    __shared__ int32_t s_p_page_off[UKV_MAX_PRODUCERS];
    __shared__ int32_t s_req_p_slot[UKV_MAX_BATCH_REQUESTS];
    __shared__ int32_t s_req_p_page_base[UKV_MAX_BATCH_REQUESTS];
    if (threadIdx.x == 0) {
      for (int p = 0; p < f.num_producers; ++p) {
        s_p_req_cnt[p] = 0;
        s_p_page_off[p] = 0;
        if (f.multi_requests[p] != nullptr) {
          f.multi_requests[p]->request_page_offsets[0] = 0u;
        }
      }
      for (int r = 0; r < num_requests; ++r) {
        int p = f.req_producer_slots[r];
        if (p < 0 || p >= f.num_producers || f.multi_requests[p] == nullptr) {
          s_req_p_slot[r] = -1;
          s_req_p_page_base[r] = 0;
          continue;
        }
        const int32_t cnt = s_offsets[r + 1] - s_offsets[r];
        const int32_t pr = s_p_req_cnt[p];
        const int32_t base = s_p_page_off[p];
        s_req_p_slot[r] = p;
        s_req_p_page_base[r] = base;
        FetchRequest* req_p = f.multi_requests[p];
        req_p->prefill_request_ids[pr] = f.prefill_request_ids[r];
        req_p->request_page_offsets[pr + 1] = static_cast<uint32_t>(base + cnt);
        s_p_req_cnt[p] = pr + 1;
        s_p_page_off[p] = base + cnt;
      }
    }
    __syncthreads();
    // Parallel copy of per-page arrays across all threads of the CTA.
    for (int r = warp; r < num_requests; r += num_warps) {
      const int p = s_req_p_slot[r];
      if (p < 0) continue;
      FetchRequest* req_p = f.multi_requests[p];
      const int32_t g_begin = s_offsets[r];
      const int32_t g_end = s_offsets[r + 1];
      const int32_t cnt = g_end - g_begin;
      const int32_t p_base = s_req_p_page_base[r];
      for (int i = lane; i < cnt; i += 32) {
        const int32_t g_idx = g_begin + i;
        const int32_t p_idx = p_base + i;
        req_p->logical_page_ids[p_idx] =
            static_cast<uint32_t>(f.page_ids_out[g_idx]);
        if (f.masks_out != nullptr && g_idx < f.mask_capacity) {
          req_p->row_masks[p_idx] = f.masks_out[g_idx];
        }
        if (f.rows_out != nullptr && g_idx < f.mask_capacity) {
          req_p->staging_rows[p_idx] = static_cast<uint32_t>(f.rows_out[g_idx]);
        }
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      // Only wake producers with >= 1 miss page; idle producers keep their old
      // fetch_seq so ukv_wait_completion_multi_in_graph_kernel passes
      // instantly.
      for (int p = 0; p < f.num_producers; ++p) {
        if (s_p_page_off[p] > 0 && f.multi_requests[p] != nullptr &&
            f.multi_controls[p] != nullptr) {
          FetchRequest* req_p = f.multi_requests[p];
          req_p->request_count = static_cast<uint32_t>(s_p_req_cnt[p]);
          req_p->layer_index = f.layer_index;
          req_p->fetch_seq = f.multi_fetch_seqs[p];
          req_p->staging_slot_base = f.staging_slot_base;
        }
      }
      __threadfence_system();
      for (int p = 0; p < f.num_producers; ++p) {
        if (s_p_page_off[p] > 0 && f.multi_controls[p] != nullptr) {
          ukv_release_store_u32(&f.multi_controls[p]->request_ready, 1u);
        }
      }
      ukv_debug_stamp(f.debug_ts, 9);
    }
  } else if (threadIdx.x == 0 && single_publish_wire && s_skip_wire == 0) {
    f.request->request_count = static_cast<uint32_t>(num_requests);
    f.request->layer_index = f.layer_index;
    f.request->fetch_seq = f.fetch_seq;
    f.request->staging_slot_base = f.staging_slot_base;
    __threadfence_system();
    ukv_release_store_u32(&f.control->request_ready, 1u);
    ukv_debug_stamp(f.debug_ts, 9);
  } else if (threadIdx.x == 0 && follower_stamp_seq && s_skip_wire == 0) {
    if (multi_prod) {
      int32_t p_pages[UKV_MAX_PRODUCERS] = {0};
      for (int r = 0; r < num_requests; ++r) {
        const int p = f.req_producer_slots[r];
        if (p >= 0 && p < f.num_producers) {
          p_pages[p] += s_offsets[r + 1] - s_offsets[r];
        }
      }
      for (int p = 0; p < f.num_producers; ++p) {
        if (p_pages[p] > 0 && f.multi_requests[p] != nullptr) {
          f.multi_requests[p]->fetch_seq = f.multi_fetch_seqs[p];
        }
      }
    } else if (s_offsets[num_requests] > 0) {
      f.request->fetch_seq = f.fetch_seq;
    }
  }

  // Selected CSR emission for FUSED_GROUPING + clean selected &
  // selected_counts.
  if (grouping) {
    if (W > 1) {
      if (multi_active) {
        uint32_t* sel_words = f.selected + static_cast<int64_t>(mw_r) * words;
        int32_t sel_count = 0;
        for (int w = mw_lo; w < mw_hi; ++w) {
          sel_count += __popc(sel_words[w]);
        }
        int32_t sel_incl = sel_count;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
          const int32_t up = __shfl_up_sync(0xffffffffu, sel_incl, offset);
          if (lane >= offset) {
            sel_incl += up;
          }
        }
        const int32_t sel_end = s_sel_offsets[mw_r + 1];
        int32_t sel_cursor = s_warp_sel[warp] + sel_incl - sel_count;
        const int64_t counts_row = static_cast<int64_t>(mw_r) * f.page_stride;
        for (int w = mw_lo; w < mw_hi; ++w) {
          uint32_t word = sel_words[w];
          sel_words[w] = 0u;
          while (word != 0u) {
            const int bit = __ffs(static_cast<int>(word)) - 1;
            word &= word - 1u;
            const int32_t page_id = w * 32 + bit;
            if (sel_cursor < sel_end && sel_cursor < cap) {
              pk_sel_pages[sel_cursor] = page_id;
              if (pk_counts != nullptr) {
                pk_counts[sel_cursor] = static_cast<int32_t>(
                    f.selected_counts[counts_row + page_id]);
              }
            }
            if (f.selected_counts != nullptr) {
              f.selected_counts[counts_row + page_id] = 0u;
            }
            ++sel_cursor;
          }
        }
      }
    } else {
      for (int r = warp; r < num_requests; r += num_warps) {
        uint32_t* sel_words = f.selected + static_cast<int64_t>(r) * words;
        const int w_lo = min(words, lane * words_per_lane);
        const int w_hi = min(words, w_lo + words_per_lane);
        int32_t sel_count = 0;
        for (int w = w_lo; w < w_hi; ++w) {
          sel_count += __popc(sel_words[w]);
        }
        int32_t sel_incl = sel_count;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
          const int32_t up = __shfl_up_sync(0xffffffffu, sel_incl, offset);
          if (lane >= offset) {
            sel_incl += up;
          }
        }
        const int32_t sel_begin = s_sel_offsets[r];
        const int32_t sel_end = s_sel_offsets[r + 1];
        int32_t sel_cursor = sel_begin + sel_incl - sel_count;
        const int64_t counts_row = static_cast<int64_t>(r) * f.page_stride;
        for (int w = w_lo; w < w_hi; ++w) {
          uint32_t word = sel_words[w];
          sel_words[w] = 0u;
          while (word != 0u) {
            const int bit = __ffs(static_cast<int>(word)) - 1;
            word &= word - 1u;
            const int32_t page_id = w * 32 + bit;
            if (sel_cursor < sel_end && sel_cursor < cap) {
              pk_sel_pages[sel_cursor] = page_id;
              if (pk_counts != nullptr) {
                pk_counts[sel_cursor] = static_cast<int32_t>(
                    f.selected_counts[counts_row + page_id]);
              }
            }
            if (f.selected_counts != nullptr) {
              f.selected_counts[counts_row + page_id] = 0u;
            }
            ++sel_cursor;
          }
        }
      }
    }
  } else if (f.selected_counts != nullptr) {
    __syncthreads();
    const int64_t total_counts =
        static_cast<int64_t>(num_requests) * f.page_stride;
    for (int64_t i = threadIdx.x; i < total_counts; i += blockDim.x) {
      f.selected_counts[i] = 0u;
    }
  }
}

// ---------------------------------------------------------------------------
// Two-stage multi-CTA token-addressed fused publish + admission grouping:
//   Stage 1 (ukv_token_rows_emit_kernel<<<num_requests, 512>>>):
//     Coalesced bitmap scan across requests, 1-thread-per-word page emit,
//     SM-parallel row_mask_acc read/zero + widening + whole_out + per-request
//     (whole_count, partial_rows) summary into f.stage_scratch.
//   Stage 2 (ukv_token_rows_publish_kernel<<<num_requests, 512>>>):
//     Reads the tiny num_requests summary, emits bit-exact global staging_rows
//     in parallel across SMs, scatters wire payloads to single/multi producers
//     with all 512 threads per request CTA, releases request_ready on the last
//     CTA via f.sync, then clears bitmap/selected/selected_counts and writes
//     optional admission grouping after the release.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kFusedPublishThreads)
    ukv_token_rows_emit_kernel(UkvFusedPublishArgs f) {
  constexpr int kWarps = kFusedPublishThreads / 32;
  __shared__ int32_t s_pages[kFusedSmemPages];
  __shared__ unsigned long long s_masks[kFusedSmemPages];
  __shared__ __align__(16) uint32_t s_keys[kFusedSmemPages];
  __shared__ int32_t s_warp_totals[kWarps];
  __shared__ int32_t s_warp_before[kWarps];
  __shared__ int32_t s_warp_all[kWarps];
  __shared__ int32_t s_sel_before[kWarps];
  __shared__ int32_t s_sel_all[kWarps];
  __shared__ int32_t s_whole_totals[kWarps];
  __shared__ int32_t s_part_totals[kWarps];

  const int request = blockIdx.x;
  const int num_requests = f.num_requests;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int words = f.page_stride / 32;
  const int scan_words =
      (f.active_words > 0 && f.active_words < words) ? f.active_words : words;
  const bool multi_prod =
      (f.num_producers > 1 && f.req_producer_slots != nullptr);
  FetchControl* const fault_ctl = multi_prod ? f.multi_controls[0] : f.control;
  const bool grouping = f.packed != nullptr && f.selected != nullptr;

  uint32_t* const row_bits = f.bitmap + static_cast<int64_t>(request) * words;
  const uint32_t word =
      static_cast<int>(threadIdx.x) < scan_words ? row_bits[threadIdx.x] : 0u;

  int32_t before = 0;
  int32_t all = 0;
  int32_t sel_before = 0;
  int32_t sel_all = 0;
  const int req_word_base = request * words;
  const int total_scan = num_requests * scan_words;
  for (int idx = threadIdx.x; idx < total_scan; idx += blockDim.x) {
    const int w = (scan_words == words)
                      ? idx
                      : (idx / scan_words) * words + (idx % scan_words);
    const int32_t bits = __popc(f.bitmap[w]);
    before += w < req_word_base ? bits : 0;
    all += bits;
    if (grouping) {
      const int32_t sel = __popc(f.selected[w]);
      sel_before += w < req_word_base ? sel : 0;
      sel_all += sel;
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    before += __shfl_xor_sync(0xffffffffu, before, offset);
    all += __shfl_xor_sync(0xffffffffu, all, offset);
    if (grouping) {
      sel_before += __shfl_xor_sync(0xffffffffu, sel_before, offset);
      sel_all += __shfl_xor_sync(0xffffffffu, sel_all, offset);
    }
  }
  if (lane == 0) {
    s_warp_before[warp] = before;
    s_warp_all[warp] = all;
    if (grouping) {
      s_sel_before[warp] = sel_before;
      s_sel_all[warp] = sel_all;
    }
  }

  // Block scan of this request's own bitmap word popcounts (1 word / thread).
  const int32_t count = __popc(word);
  int32_t inclusive = count;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) {
      inclusive += up;
    }
  }
  if (lane == 31) {
    s_warp_totals[warp] = inclusive;
  }
  __syncthreads();

  int32_t scan_begin = 0;
  int32_t total = 0;
  int32_t sel_begin = 0;
  int32_t sel_total = 0;
  int32_t cursor = inclusive - count;
  int32_t row_pages = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    scan_begin += s_warp_before[w];
    total += s_warp_all[w];
    if (grouping) {
      sel_begin += s_sel_before[w];
      sel_total += s_sel_all[w];
    }
    cursor += w < warp ? s_warp_totals[w] : 0;
    row_pages += s_warp_totals[w];
  }

  const bool overflow = total > f.max_miss_pages;
  const int32_t begin = overflow ? 0 : scan_begin;
  const int32_t end = overflow ? 0 : scan_begin + row_pages;
  cursor += begin;
  const int32_t num_pages = end - begin;
  const bool staged = num_pages <= kFusedSmemPages;

  const int32_t cap = f.packed_pages_cap;
  int32_t* const pk_sel_off = grouping ? f.packed + 2 : nullptr;
  int32_t* const pk_mis_off =
      grouping ? pk_sel_off + num_requests + 1 : nullptr;
  int32_t* const pk_sel_pages =
      grouping ? pk_mis_off + num_requests + 1 : nullptr;
  int32_t* const pk_mis_pages = grouping ? pk_sel_pages + cap : nullptr;
  uint8_t* const pk_flags =
      grouping ? reinterpret_cast<uint8_t*>(pk_mis_pages + cap +
                                            (f.packed_counts ? cap : 0))
               : nullptr;

  if (threadIdx.x == 0) {
    if (overflow && request == 0) {
      ukv_raise_fault(fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW, total);
    }
    f.offsets_out[request] = begin;
    if (request == num_requests - 1) {
      f.offsets_out[num_requests] = end;
    }
    if (request == 0) {
      if (f.total_out != nullptr) {
        *f.total_out = overflow ? 0 : total;
      }
      f.stage_scratch[kStageOverflowIdx] = overflow ? 1 : 0;
      if (grouping) {
        f.stage_scratch[kStageSelTotalIdx] = sel_total;
        f.packed[0] = sel_total > cap ? 1 : 0;
        f.packed[1] = (overflow || total > cap) ? 1 : 0;
      }
    }
    if (grouping) {
      f.stage_scratch[kStageSelBeginOff + request] = sel_begin;
      pk_mis_off[request] = begin;
      if (request == num_requests - 1) {
        pk_mis_off[num_requests] = end;
      }
    }
  }

  if (word != 0u) {
    if (overflow && f.row_mask_acc != nullptr) {
      const int64_t acc_row = static_cast<int64_t>(request) * f.page_stride;
      for (uint32_t rest = word; rest != 0u; rest &= rest - 1u) {
        f.row_mask_acc[acc_row + threadIdx.x * 32 +
                       __ffs(static_cast<int>(rest)) - 1] = 0ull;
      }
    }
    for (uint32_t bits = word; bits != 0u && cursor < end; ++cursor) {
      const int32_t page_id = static_cast<int32_t>(threadIdx.x) * 32 +
                              __ffs(static_cast<int>(bits)) - 1;
      bits &= bits - 1u;
      f.page_ids_out[cursor] = page_id;
      if (staged) {
        s_pages[cursor - begin] = page_id;
      }
      if (grouping && cursor < cap) {
        pk_mis_pages[cursor] = page_id;
      }
    }
  }
  __syncthreads();

  if (overflow || num_pages == 0) {
    if (threadIdx.x == 0) {
      f.stage_scratch[kStageWholeOff + request] = 0;
      f.stage_scratch[kStagePartOff + request] = 0;
    }
    return;
  }

  const int32_t* const pages = staged ? s_pages : f.page_ids_out + begin;
  const int64_t acc_row = static_cast<int64_t>(request) * f.page_stride;
  if (end > f.mask_capacity && threadIdx.x == 0) {
    ukv_raise_fault(fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW, end);
  }
  const int32_t stop =
      static_cast<int32_t>(min(static_cast<int64_t>(end), f.mask_capacity));
  const int32_t active_pages = max(0, stop - begin);
  const bool masks_in_smem = staged && stop == end;
  const unsigned long long full = f.full_mask;

  for (int32_t i = threadIdx.x; i < num_pages; i += blockDim.x) {
    const int32_t page = pages[i];
    unsigned long long* const cell = f.row_mask_acc + acc_row + page;
    const unsigned long long mask = f.full_pages < 0 ? full : *cell;
    *cell = 0ull;
    if (masks_in_smem) {
      s_masks[i] = mask;
      if (f.selected_counts != nullptr && f.full_pages > 0) {
        s_keys[i] =
            mask == full
                ? 0u
                : (min(f.selected_counts[acc_row + page], 0xFFFFu) << 16) |
                      (0xFFFFu - static_cast<uint32_t>(i));
      }
    } else if (begin + i < stop) {
      f.masks_out[begin + i] = mask;
    }
  }
  __syncthreads();

  if (f.selected_counts != nullptr && f.full_pages > 0) {
    if (masks_in_smem) {
      const int32_t padded = (num_pages + 3) & ~3;
      for (int32_t i = num_pages + threadIdx.x; i < padded; i += blockDim.x) {
        s_keys[i] = 0u;
      }
      __syncthreads();
      bool widen[kFusedSmemPages / kFusedPublishThreads] = {};
#pragma unroll
      for (int r = 0; r < kFusedSmemPages / kFusedPublishThreads; ++r) {
        const int32_t i = threadIdx.x + r * kFusedPublishThreads;
        const uint32_t mine = i < num_pages ? s_keys[i] : 0u;
        if (mine == 0u) {
          continue;
        }
        int rank = 0;
        for (int32_t j = 0; j < padded && rank < f.full_pages; j += 4) {
          const uint4 other = *reinterpret_cast<const uint4*>(s_keys + j);
          rank += (other.x > mine) + (other.y > mine) + (other.z > mine) +
                  (other.w > mine);
        }
        widen[r] = rank < f.full_pages;
      }
      __syncthreads();
#pragma unroll
      for (int r = 0; r < kFusedSmemPages / kFusedPublishThreads; ++r) {
        if (widen[r]) {
          s_masks[threadIdx.x + r * kFusedPublishThreads] = full;
        }
      }
    } else if (warp == 0) {
      for (int k = 0; k < f.full_pages; ++k) {
        int32_t best = -1;
        uint32_t best_count = 0;
        for (int32_t i = lane; i < active_pages; i += 32) {
          const unsigned long long mask = f.masks_out[begin + i];
          if (mask == full) {
            continue;
          }
          const uint32_t selected = f.selected_counts[acc_row + pages[i]];
          if (best < 0 || selected > best_count) {
            best = i;
            best_count = selected;
          }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          const int32_t other = __shfl_xor_sync(0xffffffffu, best, offset);
          const uint32_t other_count =
              __shfl_xor_sync(0xffffffffu, best_count, offset);
          if (other >= 0 && (best < 0 || other_count > best_count ||
                             (other_count == best_count && other < best))) {
            best = other;
            best_count = other_count;
          }
        }
        if (best < 0) {
          break;
        }
        if (lane == 0) {
          f.masks_out[begin + best] = full;
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }

  int32_t my_whole = 0;
  int32_t my_part = 0;
  for (int32_t i = threadIdx.x; i < active_pages; i += blockDim.x) {
    const unsigned long long mask =
        masks_in_smem ? s_masks[i] : f.masks_out[begin + i];
    if (masks_in_smem) {
      f.masks_out[begin + i] = mask;
    }
    const uint8_t is_whole = mask == full ? 1 : 0;
    f.whole_out[begin + i] = is_whole;
    if (grouping && begin + i < f.packed_flag_len) {
      pk_flags[begin + i] = is_whole;
    }
    if (is_whole) {
      ++my_whole;
    } else {
      my_part += __popcll(mask);
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    my_whole += __shfl_xor_sync(0xffffffffu, my_whole, offset);
    my_part += __shfl_xor_sync(0xffffffffu, my_part, offset);
  }
  if (lane == 0) {
    s_whole_totals[warp] = my_whole;
    s_part_totals[warp] = my_part;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int32_t req_whole = 0;
    int32_t req_part = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      req_whole += s_whole_totals[w];
      req_part += s_part_totals[w];
    }
    f.stage_scratch[kStageWholeOff + request] = req_whole;
    f.stage_scratch[kStagePartOff + request] = req_part;
  }
}

__global__ void __launch_bounds__(kFusedPublishThreads)
    ukv_token_rows_publish_kernel(UkvFusedPublishArgs f) {
  constexpr int kWarps = kFusedPublishThreads / 32;
  __shared__ int32_t s_whole_totals[kWarps];
  __shared__ int32_t s_part_totals[kWarps];
  __shared__ int32_t s_sel_totals[kWarps];
  __shared__ uint32_t s_sel_base[UKV_BITMAP_WORDS_PER_REQUEST];
  __shared__ uint32_t s_sel_bits[UKV_BITMAP_WORDS_PER_REQUEST];
  __shared__ int32_t s_p_req_cnt[UKV_MAX_PRODUCERS];
  __shared__ int32_t s_p_page_off[UKV_MAX_PRODUCERS];
  __shared__ int32_t s_meta[12];  // whole_before, whole_total, part_before,
                                  // part_total, page_ovf, rows_ovf, begin,
                                  // end, my_prod, my_pr, my_p_base, skip_wire

  const int request = blockIdx.x;
  const int num_requests = f.num_requests;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int words = f.page_stride / 32;
  const bool multi_prod =
      (f.num_producers > 1 && f.req_producer_slots != nullptr);
  const bool follower_only = (f.follower_only != 0);
  const bool publish =
      !follower_only &&
      (multi_prod
           ? (f.multi_requests[0] != nullptr && f.multi_controls[0] != nullptr)
           : (f.request != nullptr && f.control != nullptr));
  const bool follower_stamp_seq =
      follower_only &&
      (multi_prod ? (f.multi_requests[0] != nullptr) : (f.request != nullptr));
  FetchControl* const fault_ctl = multi_prod ? f.multi_controls[0] : f.control;
  const bool grouping = f.packed != nullptr && f.selected != nullptr;

  if (threadIdx.x == 0) {
    int32_t whole_before = 0;
    int32_t whole_total = 0;
    int32_t part_before = 0;
    int32_t part_total = 0;
    for (int r = 0; r < num_requests; ++r) {
      const int32_t w = f.stage_scratch[kStageWholeOff + r];
      const int32_t p = f.stage_scratch[kStagePartOff + r];
      if (r < request) {
        whole_before += w;
        part_before += p;
      }
      whole_total += w;
      part_total += p;
    }
    const int32_t page_ovf = f.stage_scratch[kStageOverflowIdx];
    const int64_t total_rows =
        static_cast<int64_t>(whole_total) * f.storage_block_size + part_total;
    const int32_t rows_ovf =
        (!page_ovf && total_rows > f.max_staging_rows) ? 1 : 0;
    if (rows_ovf && request == 0) {
      ukv_raise_fault(
          fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW,
          static_cast<int32_t>(min(total_rows, int64_t{INT32_MAX})));
    }
    const int32_t begin = f.offsets_out[request];
    const int32_t end = f.offsets_out[request + 1];
    int32_t my_prod = -1;
    int32_t my_pr = 0;
    int32_t my_p_base = 0;
    if (multi_prod) {
      for (int p = 0; p < f.num_producers; ++p) {
        s_p_req_cnt[p] = 0;
        s_p_page_off[p] = 0;
      }
      for (int r = 0; r < num_requests; ++r) {
        const int p = f.req_producer_slots[r];
        if (p < 0 || p >= f.num_producers || f.multi_requests[p] == nullptr) {
          continue;
        }
        const int32_t r_cnt = f.offsets_out[r + 1] - f.offsets_out[r];
        if (r == request) {
          my_prod = p;
          my_pr = s_p_req_cnt[p];
          my_p_base = s_p_page_off[p];
        }
        s_p_req_cnt[p] += 1;
        s_p_page_off[p] += r_cnt;
      }
    }
    s_meta[0] = whole_before;
    s_meta[1] = whole_total;
    s_meta[2] = part_before;
    s_meta[3] = part_total;
    s_meta[4] = page_ovf;
    s_meta[5] = rows_ovf;
    s_meta[6] = begin;
    s_meta[7] = end;
    s_meta[8] = my_prod;
    s_meta[9] = my_pr;
    s_meta[10] = my_p_base;
    s_meta[11] = (page_ovf || rows_ovf) ? 1 : 0;
  }
  __syncthreads();

  const int32_t whole_before = s_meta[0];
  const int32_t whole_total = s_meta[1];
  const int32_t part_before = s_meta[2];
  const int32_t page_ovf = s_meta[4];
  const int32_t rows_ovf = s_meta[5];
  const int32_t begin = s_meta[6];
  const int32_t end = s_meta[7];
  const int32_t my_prod = s_meta[8];
  const int32_t my_pr = s_meta[9];
  const int32_t my_p_base = s_meta[10];
  const int32_t raw_cnt = end - begin;
  const int32_t stop =
      static_cast<int32_t>(min(static_cast<int64_t>(end), f.mask_capacity));
  const int32_t active_cnt = max(0, stop - begin);

  // Compute bit-exact token-addressed staging_rows for this request's pages.
  if (!page_ovf && active_cnt > 0) {
    const int32_t per = (active_cnt + static_cast<int32_t>(blockDim.x) - 1) /
                        static_cast<int32_t>(blockDim.x);
    const int32_t lo = min(active_cnt, static_cast<int32_t>(threadIdx.x) * per);
    const int32_t hi = min(active_cnt, lo + per);
    int32_t w_cnt = 0;
    int32_t p_cnt = 0;
    for (int32_t i = lo; i < hi; ++i) {
      if (f.whole_out[begin + i] != 0) {
        ++w_cnt;
      } else {
        p_cnt += __popcll(f.masks_out[begin + i]);
      }
    }
    int32_t w_incl = w_cnt;
    int32_t p_incl = p_cnt;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int32_t wu = __shfl_up_sync(0xffffffffu, w_incl, offset);
      const int32_t pu = __shfl_up_sync(0xffffffffu, p_incl, offset);
      if (lane >= offset) {
        w_incl += wu;
        p_incl += pu;
      }
    }
    if (lane == 31) {
      s_whole_totals[warp] = w_incl;
      s_part_totals[warp] = p_incl;
    }
    __syncthreads();
    int32_t w_off = whole_before + (w_incl - w_cnt);
    int32_t p_off = part_before + (p_incl - p_cnt);
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (w < warp) {
        w_off += s_whole_totals[w];
        p_off += s_part_totals[w];
      }
    }
    const int32_t row_area = whole_total * f.storage_block_size;
    for (int32_t i = lo; i < hi; ++i) {
      int32_t first;
      if (f.whole_out[begin + i] != 0) {
        first = w_off * f.storage_block_size;
        ++w_off;
      } else {
        first = row_area + p_off;
        p_off += __popcll(f.masks_out[begin + i]);
      }
      f.rows_out[begin + i] = first;
    }
  }
  // Fence f.rows_out to GPU L2 and trigger PDL so map overlaps NVLink wire
  // writes, system fences, and post-release cleanup.
  __threadfence();
  __syncthreads();
  ukv_pdl_trigger();

  // Wait for this CTA's target producer slot to be free (parallel across CTAs).
  bool wrote_wire = false;
  if (threadIdx.x == 0 && publish && s_meta[11] == 0) {
    if (multi_prod) {
      if (my_prod >= 0 && s_p_page_off[my_prod] > 0 &&
          f.multi_controls[my_prod] != nullptr) {
        FetchControl* const ctl = f.multi_controls[my_prod];
        int iters = 0;
        while (ukv_acquire_load_u32(&ctl->request_ready) != 0u) {
          if (f.slot_wait_iters > 0 && ++iters > f.slot_wait_iters) {
            ukv_raise_fault(ctl, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
            s_meta[11] = 1;
            break;
          }
          __nanosleep(64);
        }
      }
    } else {
      int iters = 0;
      while (ukv_acquire_load_u32(&f.control->request_ready) != 0u) {
        if (f.slot_wait_iters > 0 && ++iters > f.slot_wait_iters) {
          ukv_raise_fault(f.control, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
          s_meta[11] = 1;
          break;
        }
        __nanosleep(64);
      }
    }
  }
  __syncthreads();

  const bool do_wire = publish && (s_meta[11] == 0);
  if (do_wire) {
    if (multi_prod) {
      if (my_prod >= 0 && s_p_page_off[my_prod] > 0) {
        FetchRequest* const req_p = f.multi_requests[my_prod];
        if (threadIdx.x == 0) {
          if (my_pr == 0) {
            req_p->request_page_offsets[0] = 0u;
          }
          req_p->prefill_request_ids[my_pr] = f.prefill_request_ids[request];
          req_p->request_page_offsets[my_pr + 1] =
              static_cast<uint32_t>(my_p_base + raw_cnt);
        }
        for (int32_t i = threadIdx.x; i < raw_cnt; i += blockDim.x) {
          const int32_t g_idx = begin + i;
          const int32_t p_idx = my_p_base + i;
          req_p->logical_page_ids[p_idx] =
              static_cast<uint32_t>(f.page_ids_out[g_idx]);
          if (g_idx < f.mask_capacity) {
            req_p->row_masks[p_idx] = f.masks_out[g_idx];
            req_p->staging_rows[p_idx] =
                static_cast<uint32_t>(f.rows_out[g_idx]);
          }
        }
        wrote_wire = true;
      }
    } else {
      if (threadIdx.x == 0) {
        f.request->request_page_offsets[request] = static_cast<uint32_t>(begin);
        if (request == num_requests - 1) {
          f.request->request_page_offsets[num_requests] =
              static_cast<uint32_t>(end);
        }
        f.request->prefill_request_ids[request] =
            f.prefill_request_ids[request];
      }
      for (int32_t i = threadIdx.x; i < raw_cnt; i += blockDim.x) {
        const int32_t g_idx = begin + i;
        f.request->logical_page_ids[g_idx] =
            static_cast<uint32_t>(f.page_ids_out[g_idx]);
        if (g_idx < f.mask_capacity) {
          f.request->row_masks[g_idx] = f.masks_out[g_idx];
          f.request->staging_rows[g_idx] =
              static_cast<uint32_t>(f.rows_out[g_idx]);
        }
      }
      wrote_wire = true;
    }
  }

  // Ensure every CTA's NVLink/peer stores are system-visible before handing
  // off via f.sync; the last CTA writes headers and release-stores
  // request_ready = 1 so producer TMA starts immediately.
  __syncthreads();
  if (threadIdx.x == 0) {
    if (wrote_wire) {
      __threadfence_system();
    }
    const bool vetoed = (s_meta[11] != 0) && !page_ovf && !rows_ovf;
    const uint32_t mine = 1u + (vetoed ? kFusedVeto : 0u);
    const uint32_t prior = ukv_acq_rel_add_u32(f.sync, mine);
    const bool last =
        (prior & (kFusedVeto - 1u)) == static_cast<uint32_t>(num_requests - 1);
    if (last) {
      if (publish && !page_ovf && !rows_ovf && (prior + mine) < kFusedVeto) {
        if (multi_prod) {
          for (int p = 0; p < f.num_producers; ++p) {
            if (s_p_page_off[p] > 0 && f.multi_requests[p] != nullptr &&
                f.multi_controls[p] != nullptr) {
              FetchRequest* const req_p = f.multi_requests[p];
              req_p->request_count = static_cast<uint32_t>(s_p_req_cnt[p]);
              req_p->layer_index = f.layer_index;
              req_p->fetch_seq = f.multi_fetch_seqs[p];
              req_p->staging_slot_base = f.staging_slot_base;
            }
          }
          __threadfence_system();
          for (int p = 0; p < f.num_producers; ++p) {
            if (s_p_page_off[p] > 0 && f.multi_controls[p] != nullptr) {
              ukv_release_store_u32(&f.multi_controls[p]->request_ready, 1u);
            }
          }
          ukv_debug_stamp(f.debug_ts, 9);
        } else {
          f.request->request_count = static_cast<uint32_t>(num_requests);
          f.request->layer_index = f.layer_index;
          f.request->fetch_seq = f.fetch_seq;
          f.request->staging_slot_base = f.staging_slot_base;
          __threadfence_system();
          ukv_release_store_u32(&f.control->request_ready, 1u);
          ukv_debug_stamp(f.debug_ts, 9);
        }
      } else if (follower_stamp_seq && !page_ovf && !rows_ovf) {
        if (multi_prod) {
          for (int p = 0; p < f.num_producers; ++p) {
            if (s_p_page_off[p] > 0 && f.multi_requests[p] != nullptr) {
              f.multi_requests[p]->fetch_seq = f.multi_fetch_seqs[p];
            }
          }
        } else if (f.offsets_out[num_requests] > 0) {
          f.request->fetch_seq = f.fetch_seq;
        }
      }
      f.sync[0] = 0u;
    }
  }

  // Post-release cleanup & optional admission grouping (overlapped with TMA!).
  const int scan_words =
      (f.active_words > 0 && f.active_words < words) ? f.active_words : words;
  const int scan_pages = scan_words << 5;
  if (static_cast<int>(threadIdx.x) < scan_words) {
    f.bitmap[static_cast<int64_t>(request) * words + threadIdx.x] = 0u;
  }

  const int64_t counts_row = static_cast<int64_t>(request) * f.page_stride;
  if (grouping) {
    const int32_t cap = f.packed_pages_cap;
    int32_t* const pk_sel_off = f.packed + 2;
    int32_t* const pk_mis_off = pk_sel_off + num_requests + 1;
    int32_t* const pk_sel_pages = pk_mis_off + num_requests + 1;
    int32_t* const pk_mis_pages = pk_sel_pages + cap;
    int32_t* const pk_counts = f.packed_counts ? pk_mis_pages + cap : nullptr;

    uint32_t* const sel_row =
        f.selected + static_cast<int64_t>(request) * words;
    const uint32_t sel_word =
        static_cast<int>(threadIdx.x) < scan_words ? sel_row[threadIdx.x] : 0u;
    if (static_cast<int>(threadIdx.x) < scan_words) {
      sel_row[threadIdx.x] = 0u;
    }
    const int32_t sel_begin = f.stage_scratch[kStageSelBeginOff + request];
    const int32_t sel_total = f.stage_scratch[kStageSelTotalIdx];
    const int32_t sel_count = __popc(sel_word);
    int32_t sel_incl = sel_count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, sel_incl, offset);
      if (lane >= offset) {
        sel_incl += up;
      }
    }
    if (lane == 31) {
      s_sel_totals[warp] = sel_incl;
    }
    __syncthreads();
    int32_t sel_cursor = sel_begin + sel_incl - sel_count;
    int32_t sel_row_pages = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sel_cursor += w < warp ? s_sel_totals[w] : 0;
      sel_row_pages += s_sel_totals[w];
    }
    if (static_cast<int>(threadIdx.x) < scan_words) {
      s_sel_base[threadIdx.x] = static_cast<uint32_t>(sel_cursor);
      s_sel_bits[threadIdx.x] = sel_word;
    }
    __syncthreads();
    const bool sel_overflow = sel_total > cap;
    if (!sel_overflow) {
      for (int p = threadIdx.x; p < scan_pages; p += blockDim.x) {
        const uint32_t bits = s_sel_bits[p >> 5];
        const uint32_t bit = 1u << (p & 31);
        if ((bits & bit) == 0u) {
          continue;
        }
        const int32_t slot = static_cast<int32_t>(s_sel_base[p >> 5]) +
                             __popc(bits & (bit - 1u));
        if (slot < cap) {
          pk_sel_pages[slot] = p;
          if (pk_counts != nullptr) {
            pk_counts[slot] =
                static_cast<int32_t>(f.selected_counts[counts_row + p]);
          }
        }
      }
    }
    if (threadIdx.x == 0) {
      pk_sel_off[request] = sel_overflow ? 0 : sel_begin;
      if (request == num_requests - 1) {
        pk_sel_off[num_requests] = sel_overflow ? 0 : sel_begin + sel_row_pages;
      }
    }
  }
  if (f.selected_counts != nullptr) {
    __syncthreads();
    for (int p = threadIdx.x; p < scan_pages; p += blockDim.x) {
      f.selected_counts[counts_row + p] = 0u;
    }
  }
}

// ---------------------------------------------------------------------------
// Single-kernel cooperative multi-CTA token-addressed fused publish:
//   Collapses ukv_token_rows_emit_kernel + ukv_token_rows_publish_kernel into
//   one cooperative grid (<<<num_requests, 512>>>):
//     - Eliminates the O(num_requests^2 * words) cross-request bitmap scan
//       (each CTA scans only its own active bitmap words [0, scan_words));
//     - Keeps s_pages, s_masks, and s_rows_local resident in shared memory
//       across the grid barrier so local/wire outputs incur zero HBM readback;
//     - Issues an early acquire slot probe overlapped with Phase 1 local work;
//     - Fences local plan outputs to GPU L2 and fires PDL launch_dependents
//       before NVLink wire writes + system fences + cleanup so the downstream
//       map kernel executes 100% overlapped on idle SMs.
// ---------------------------------------------------------------------------
// Cooperative single-kernel emit + publish for token-rows mode.
// Template-specialized on (kFastSimple): when kFastSimple==true (no grouping,
// no widening full_pages<=0, max_miss_pages<=mask_capacity), drops slow-path
// code and saves registers (eliminating local-memory stack spills).
template <bool kFastSimple = false>
__global__ void __launch_bounds__(kFusedPublishThreads)
    ukv_token_rows_fused_publish_kernel(UkvFusedPublishArgs f) {
  constexpr int kWarps = kFusedPublishThreads / 32;
  __shared__ int32_t s_pages[kFusedSmemPages];
  __shared__ unsigned long long s_masks[kFusedSmemPages];
  // Reused across phases:
  //   Phase 1: widening rank keys (when !kFastSimple)
  //   Phase 2 (wire): int32_t s_rows_local[kFusedSmemPages]
  //   Phase 2 (post-release grouping): s_sel_base[512] + s_sel_bits[512]
  __shared__ __align__(16) uint32_t s_keys[kFusedSmemPages];
  __shared__ int32_t s_warp_totals[kWarps];
  __shared__ int32_t s_whole_totals[kWarps];
  __shared__ int32_t s_part_totals[kWarps];
  __shared__ int32_t s_sel_totals[kWarps];
  __shared__ int32_t s_p_req_cnt[UKV_MAX_PRODUCERS];
  __shared__ int32_t s_p_page_off[UKV_MAX_PRODUCERS];
  // [0]:whole_before [1]:whole_total [2]:part_before [3]:part_total
  // [4]:page_ovf [5]:rows_ovf [6]:begin [7]:end
  // [8]:my_prod [9]:my_pr [10]:my_p_base [11]:skip_wire
  // [12]:total [13]:any_unstaged [14]:sel_begin [15]:sel_total
  __shared__ int32_t s_meta[16];

  const int request = blockIdx.x;
  const int num_requests = f.num_requests;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int words = f.page_stride / 32;
  const int scan_words =
      (f.active_words > 0 && f.active_words < words) ? f.active_words : words;
  const int scan_pages = scan_words << 5;
  const bool multi_prod =
      (f.num_producers > 1 && f.req_producer_slots != nullptr);
  const bool follower_only = (f.follower_only != 0);
  const bool publish =
      !follower_only &&
      (multi_prod
           ? (f.multi_requests[0] != nullptr && f.multi_controls[0] != nullptr)
           : (f.request != nullptr && f.control != nullptr));
  const bool follower_stamp_seq =
      follower_only &&
      (multi_prod ? (f.multi_requests[0] != nullptr) : (f.request != nullptr));
  FetchControl* const fault_ctl = multi_prod ? f.multi_controls[0] : f.control;
  const bool grouping =
      (!kFastSimple) && (f.packed != nullptr && f.selected != nullptr);
  const unsigned long long full = f.full_mask;
  const int64_t acc_row = static_cast<int64_t>(request) * f.page_stride;

  // Early non-blocking acquire slot probe overlapped with Phase 1 local work.
  uint32_t slot_probe = 1u;
  if (publish && threadIdx.x == 0) {
    if (multi_prod) {
      const int32_t p_early = f.req_producer_slots[request];
      if (p_early >= 0 && p_early < f.num_producers &&
          f.multi_controls[p_early] != nullptr) {
        slot_probe =
            ukv_acquire_load_u32(&f.multi_controls[p_early]->request_ready);
      } else {
        slot_probe = 0u;
      }
    } else {
      slot_probe = ukv_acquire_load_u32(&f.control->request_ready);
    }
  }

  // Phase 1: each CTA scans ONLY its own bitmap row (1 word / thread).
  // Coherent L2 loads (ld.global.cg) allow safe PDL overlap with detect_mark.
  uint32_t* const row_bits = f.bitmap + static_cast<int64_t>(request) * words;
  const uint32_t word = static_cast<int>(threadIdx.x) < scan_words
                            ? ukv_ldg_cg_u32(row_bits + threadIdx.x)
                            : 0u;
  uint32_t* const sel_row =
      grouping ? f.selected + static_cast<int64_t>(request) * words : nullptr;
  const uint32_t sel_word =
      (grouping && static_cast<int>(threadIdx.x) < scan_words)
          ? ukv_ldg_cg_u32(sel_row + threadIdx.x)
          : 0u;

  const int32_t count = __popc(word);
  int32_t inclusive = count;
  const int32_t sel_count = grouping ? __popc(sel_word) : 0;
  int32_t sel_incl = sel_count;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) {
      inclusive += up;
    }
    if constexpr (!kFastSimple) {
      if (grouping) {
        const int32_t sup = __shfl_up_sync(0xffffffffu, sel_incl, offset);
        if (lane >= offset) {
          sel_incl += sup;
        }
      }
    }
  }
  if (lane == 31) {
    s_warp_totals[warp] = inclusive;
    if constexpr (!kFastSimple) {
      if (grouping) {
        s_sel_totals[warp] = sel_incl;
      }
    }
  }
  __syncthreads();

  int32_t local_cursor = inclusive - count;
  int32_t row_pages = 0;
  int32_t sel_local_cursor = sel_incl - sel_count;
  int32_t sel_row_pages = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    local_cursor += w < warp ? s_warp_totals[w] : 0;
    row_pages += s_warp_totals[w];
    if constexpr (!kFastSimple) {
      if (grouping) {
        sel_local_cursor += w < warp ? s_sel_totals[w] : 0;
        sel_row_pages += s_sel_totals[w];
      }
    }
  }

  const bool staged = row_pages <= kFusedSmemPages;
  int32_t req_whole = 0;
  int32_t req_part = 0;

  if (staged && row_pages > 0) {
    if (word != 0u) {
      int32_t cur = local_cursor;
      for (uint32_t bits = word; bits != 0u; ++cur) {
        const int32_t page_id = static_cast<int32_t>(threadIdx.x) * 32 +
                                __ffs(static_cast<int>(bits)) - 1;
        bits &= bits - 1u;
        s_pages[cur] = page_id;
      }
    }
    __syncthreads();

    int32_t my_whole = 0;
    int32_t my_part = 0;
    for (int32_t i = threadIdx.x; i < row_pages; i += blockDim.x) {
      const int32_t page = s_pages[i];
      unsigned long long* const cell = f.row_mask_acc + acc_row + page;
      const unsigned long long mask =
          f.full_pages < 0 ? full : ukv_ldg_cg_u64(cell);
      *cell = 0ull;
      s_masks[i] = mask;
      if constexpr (kFastSimple) {
        if (mask == full) {
          ++my_whole;
        } else {
          my_part += __popcll(mask);
        }
      } else {
        if (f.selected_counts != nullptr && f.full_pages > 0) {
          s_keys[i] =
              mask == full
                  ? 0u
                  : (min(ukv_ldg_cg_u32(f.selected_counts + acc_row + page),
                         0xFFFFu)
                     << 16) |
                        (0xFFFFu - static_cast<uint32_t>(i));
        }
      }
    }
    if constexpr (!kFastSimple) {
      __syncthreads();

      if (f.selected_counts != nullptr && f.full_pages > 0) {
        const int32_t padded = (row_pages + 3) & ~3;
        for (int32_t i = row_pages + threadIdx.x; i < padded; i += blockDim.x) {
          s_keys[i] = 0u;
        }
        __syncthreads();
        bool widen[kFusedSmemPages / kFusedPublishThreads] = {};
#pragma unroll
        for (int r = 0; r < kFusedSmemPages / kFusedPublishThreads; ++r) {
          const int32_t i = threadIdx.x + r * kFusedPublishThreads;
          const uint32_t mine = i < row_pages ? s_keys[i] : 0u;
          if (mine == 0u) {
            continue;
          }
          int rank = 0;
          for (int32_t j = 0; j < padded && rank < f.full_pages; j += 4) {
            const uint4 other = *reinterpret_cast<const uint4*>(s_keys + j);
            rank += (other.x > mine) + (other.y > mine) + (other.z > mine) +
                    (other.w > mine);
          }
          widen[r] = rank < f.full_pages;
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < kFusedSmemPages / kFusedPublishThreads; ++r) {
          if (widen[r]) {
            s_masks[threadIdx.x + r * kFusedPublishThreads] = full;
          }
        }
        __syncthreads();
      }

      for (int32_t i = threadIdx.x; i < row_pages; i += blockDim.x) {
        const unsigned long long mask = s_masks[i];
        if (mask == full) {
          ++my_whole;
        } else {
          my_part += __popcll(mask);
        }
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      my_whole += __shfl_xor_sync(0xffffffffu, my_whole, offset);
      my_part += __shfl_xor_sync(0xffffffffu, my_part, offset);
    }
    if (lane == 0) {
      s_whole_totals[warp] = my_whole;
      s_part_totals[warp] = my_part;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        req_whole += s_whole_totals[w];
        req_part += s_part_totals[w];
      }
    }
  }

  if (threadIdx.x == 0) {
    f.stage_scratch[kStagePagesOff + request] = row_pages;
    f.stage_scratch[kStageUnstagedOff + request] = staged ? 0 : 1;
    f.stage_scratch[kStageWholeOff + request] = staged ? req_whole : 0;
    f.stage_scratch[kStagePartOff + request] = staged ? req_part : 0;
    if (grouping) {
      f.stage_scratch[kStageSelBeginOff + request] = sel_row_pages;
    }
  }

  cg::grid_group grid = cg::this_grid();
  grid.sync();

  // Phase 2: reduce tiny per-request summaries across num_requests.
  const int32_t cap = f.packed_pages_cap;
  int32_t* const pk_sel_off = grouping ? f.packed + 2 : nullptr;
  int32_t* const pk_mis_off =
      grouping ? pk_sel_off + num_requests + 1 : nullptr;
  int32_t* const pk_sel_pages =
      grouping ? pk_mis_off + num_requests + 1 : nullptr;
  int32_t* const pk_mis_pages = grouping ? pk_sel_pages + cap : nullptr;
  int32_t* const pk_counts =
      (grouping && f.packed_counts) ? pk_mis_pages + cap : nullptr;
  uint8_t* const pk_flags =
      grouping ? reinterpret_cast<uint8_t*>(pk_mis_pages + cap +
                                            (f.packed_counts ? cap : 0))
               : nullptr;

  if (threadIdx.x == 0) {
    int32_t scan_begin = 0;
    int32_t total = 0;
    int32_t whole_before = 0;
    int32_t whole_total = 0;
    int32_t part_before = 0;
    int32_t part_total = 0;
    int32_t sel_begin = 0;
    int32_t sel_total = 0;
    int32_t any_unstaged = 0;
    int32_t my_prod = -1;
    int32_t my_pr = 0;
    int32_t my_p_base = 0;
    if (multi_prod) {
      for (int p = 0; p < f.num_producers; ++p) {
        s_p_req_cnt[p] = 0;
        s_p_page_off[p] = 0;
      }
    }
    for (int r = 0; r < num_requests; ++r) {
      const int32_t rp = f.stage_scratch[kStagePagesOff + r];
      const int32_t rw = f.stage_scratch[kStageWholeOff + r];
      const int32_t rpt = f.stage_scratch[kStagePartOff + r];
      any_unstaged |= f.stage_scratch[kStageUnstagedOff + r];
      if (r < request) {
        scan_begin += rp;
        whole_before += rw;
        part_before += rpt;
      }
      total += rp;
      whole_total += rw;
      part_total += rpt;
      if (grouping) {
        const int32_t rs = f.stage_scratch[kStageSelBeginOff + r];
        if (r < request) {
          sel_begin += rs;
        }
        sel_total += rs;
      }
      if (multi_prod) {
        const int p = f.req_producer_slots[r];
        if (p >= 0 && p < f.num_producers && f.multi_requests[p] != nullptr) {
          if (r == request) {
            my_prod = p;
            my_pr = s_p_req_cnt[p];
            my_p_base = s_p_page_off[p];
          }
          s_p_req_cnt[p] += 1;
          s_p_page_off[p] += rp;
        }
      }
    }
    const int32_t page_ovf = total > f.max_miss_pages ? 1 : 0;
    const int32_t begin = page_ovf ? 0 : scan_begin;
    const int32_t end = page_ovf ? 0 : scan_begin + row_pages;
    if (page_ovf && request == 0) {
      ukv_raise_fault(fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW, total);
    }
    if (!page_ovf && end > f.mask_capacity) {
      ukv_raise_fault(fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW, end);
    }
    f.offsets_out[request] = begin;
    if (request == num_requests - 1) {
      f.offsets_out[num_requests] = end;
    }
    if (request == 0) {
      if (f.total_out != nullptr) {
        *f.total_out = page_ovf ? 0 : total;
      }
      if (grouping) {
        f.packed[0] = sel_total > cap ? 1 : 0;
        f.packed[1] = (page_ovf || total > cap) ? 1 : 0;
      }
    }
    if (grouping) {
      pk_mis_off[request] = begin;
      if (request == num_requests - 1) {
        pk_mis_off[num_requests] = end;
      }
    }
    const int64_t total_rows =
        static_cast<int64_t>(whole_total) * f.storage_block_size + part_total;
    const int32_t rows_ovf =
        (!page_ovf && !any_unstaged && total_rows > f.max_staging_rows) ? 1 : 0;
    if (rows_ovf && request == 0) {
      ukv_raise_fault(
          fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW,
          static_cast<int32_t>(min(total_rows, int64_t{INT32_MAX})));
    }
    s_meta[0] = whole_before;
    s_meta[1] = whole_total;
    s_meta[2] = part_before;
    s_meta[3] = part_total;
    s_meta[4] = page_ovf;
    s_meta[5] = rows_ovf;
    s_meta[6] = begin;
    s_meta[7] = end;
    s_meta[8] = my_prod;
    s_meta[9] = my_pr;
    s_meta[10] = my_p_base;
    s_meta[11] = (page_ovf || rows_ovf) ? 1 : 0;
    s_meta[12] = total;
    s_meta[13] = any_unstaged;
    s_meta[14] = sel_begin;
    s_meta[15] = sel_total;
  }
  __syncthreads();

  const int32_t page_ovf = s_meta[4];
  const int32_t begin = s_meta[6];
  const int32_t end = s_meta[7];
  const int32_t raw_cnt = end - begin;
  const int32_t stop =
      static_cast<int32_t>(min(static_cast<int64_t>(end), f.mask_capacity));
  const int32_t active_cnt = max(0, stop - begin);
  const int32_t any_unstaged = s_meta[13];

  // Rare slow path when any request exceeds kFusedSmemPages (2048 miss pages).
  if constexpr (!kFastSimple) {
    if (any_unstaged != 0) {
      if (!staged) {
        if (page_ovf) {
          if (word != 0u && f.row_mask_acc != nullptr) {
            for (uint32_t rest = word; rest != 0u; rest &= rest - 1u) {
              f.row_mask_acc[acc_row + threadIdx.x * 32 +
                             __ffs(static_cast<int>(rest)) - 1] = 0ull;
            }
          }
        } else if (raw_cnt > 0) {
          if (word != 0u) {
            int32_t cur = begin + local_cursor;
            for (uint32_t bits = word; bits != 0u && cur < end; ++cur) {
              const int32_t page_id = static_cast<int32_t>(threadIdx.x) * 32 +
                                      __ffs(static_cast<int>(bits)) - 1;
              bits &= bits - 1u;
              f.page_ids_out[cur] = page_id;
              if (grouping && cur < cap) {
                pk_mis_pages[cur] = page_id;
              }
            }
          }
          __syncthreads();
          for (int32_t i = threadIdx.x; i < raw_cnt; i += blockDim.x) {
            const int32_t page = f.page_ids_out[begin + i];
            unsigned long long* const cell = f.row_mask_acc + acc_row + page;
            const unsigned long long mask =
                f.full_pages < 0 ? full : ukv_ldg_cg_u64(cell);
            *cell = 0ull;
            if (begin + i < stop) {
              f.masks_out[begin + i] = mask;
            }
          }
          __syncthreads();
          if (f.selected_counts != nullptr && f.full_pages > 0 && warp == 0) {
            for (int k = 0; k < f.full_pages; ++k) {
              int32_t best = -1;
              uint32_t best_count = 0;
              for (int32_t i = lane; i < active_cnt; i += 32) {
                const unsigned long long mask = f.masks_out[begin + i];
                if (mask == full) {
                  continue;
                }
                const uint32_t selected = ukv_ldg_cg_u32(
                    f.selected_counts + acc_row + f.page_ids_out[begin + i]);
                if (best < 0 || selected > best_count) {
                  best = i;
                  best_count = selected;
                }
              }
#pragma unroll
              for (int offset = 16; offset > 0; offset >>= 1) {
                const int32_t other =
                    __shfl_xor_sync(0xffffffffu, best, offset);
                const uint32_t other_count =
                    __shfl_xor_sync(0xffffffffu, best_count, offset);
                if (other >= 0 &&
                    (best < 0 || other_count > best_count ||
                     (other_count == best_count && other < best))) {
                  best = other;
                  best_count = other_count;
                }
              }
              if (best < 0) {
                break;
              }
              if (lane == 0) {
                f.masks_out[begin + best] = full;
              }
              __syncwarp();
            }
          }
          __syncthreads();
          int32_t my_whole = 0;
          int32_t my_part = 0;
          for (int32_t i = threadIdx.x; i < active_cnt; i += blockDim.x) {
            const unsigned long long mask = f.masks_out[begin + i];
            const uint8_t is_whole = mask == full ? 1 : 0;
            f.whole_out[begin + i] = is_whole;
            if (grouping && begin + i < f.packed_flag_len) {
              pk_flags[begin + i] = is_whole;
            }
            if (is_whole) {
              ++my_whole;
            } else {
              my_part += __popcll(mask);
            }
          }
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            my_whole += __shfl_xor_sync(0xffffffffu, my_whole, offset);
            my_part += __shfl_xor_sync(0xffffffffu, my_part, offset);
          }
          if (lane == 0) {
            s_whole_totals[warp] = my_whole;
            s_part_totals[warp] = my_part;
          }
          __syncthreads();
          if (threadIdx.x == 0) {
            int32_t rw = 0;
            int32_t rpt = 0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
              rw += s_whole_totals[w];
              rpt += s_part_totals[w];
            }
            f.stage_scratch[kStageWholeOff + request] = rw;
            f.stage_scratch[kStagePartOff + request] = rpt;
          }
        }
      }
      grid.sync();
      if (threadIdx.x == 0) {
        int32_t wb = 0, wt = 0, pb = 0, pt = 0;
        for (int r = 0; r < num_requests; ++r) {
          const int32_t rw = f.stage_scratch[kStageWholeOff + r];
          const int32_t rpt = f.stage_scratch[kStagePartOff + r];
          if (r < request) {
            wb += rw;
            pb += rpt;
          }
          wt += rw;
          pt += rpt;
        }
        const int64_t total_rows =
            static_cast<int64_t>(wt) * f.storage_block_size + pt;
        const int32_t rovf =
            (!page_ovf && total_rows > f.max_staging_rows) ? 1 : 0;
        if (rovf && request == 0) {
          ukv_raise_fault(
              fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW,
              static_cast<int32_t>(min(total_rows, int64_t{INT32_MAX})));
        }
        s_meta[0] = wb;
        s_meta[1] = wt;
        s_meta[2] = pb;
        s_meta[3] = pt;
        s_meta[5] = rovf;
        s_meta[11] = (page_ovf || rovf) ? 1 : 0;
      }
      __syncthreads();
    }
  }  // if constexpr (!kFastSimple)

  const int32_t whole_before = s_meta[0];
  const int32_t whole_total = s_meta[1];
  const int32_t part_before = s_meta[2];
  const int32_t rows_ovf = s_meta[5];
  const int32_t my_prod = s_meta[8];
  const int32_t my_pr = s_meta[9];
  const int32_t my_p_base = s_meta[10];
  const int32_t sel_begin = s_meta[14];
  const int32_t sel_total = s_meta[15];

  // Reuse s_keys as int32_t s_rows_local[kFusedSmemPages] for wire scatter.
  int32_t* const s_rows_local = reinterpret_cast<int32_t*>(s_keys);

  // Emit local plan arrays + compute token-addressed staging_rows straight from
  // shared memory (zero HBM readback of page_ids/masks/whole!).
  if (!page_ovf && raw_cnt > 0 && staged) {
    for (int32_t i = threadIdx.x; i < raw_cnt; i += blockDim.x) {
      const int32_t g_idx = begin + i;
      const int32_t page = s_pages[i];
      f.page_ids_out[g_idx] = page;
      if (grouping && g_idx < cap) {
        pk_mis_pages[g_idx] = page;
      }
      if (g_idx < stop) {
        const unsigned long long mask = s_masks[i];
        f.masks_out[g_idx] = mask;
        const uint8_t is_whole = mask == full ? 1 : 0;
        f.whole_out[g_idx] = is_whole;
        if (grouping && g_idx < f.packed_flag_len) {
          pk_flags[g_idx] = is_whole;
        }
      }
    }
  }

  if (!page_ovf && active_cnt > 0) {
    const int32_t per = (active_cnt + static_cast<int32_t>(blockDim.x) - 1) /
                        static_cast<int32_t>(blockDim.x);
    const int32_t lo = min(active_cnt, static_cast<int32_t>(threadIdx.x) * per);
    const int32_t hi = min(active_cnt, lo + per);
    int32_t w_cnt = 0;
    int32_t p_cnt = 0;
    for (int32_t i = lo; i < hi; ++i) {
      const unsigned long long mask =
          staged ? s_masks[i] : f.masks_out[begin + i];
      if (mask == full) {
        ++w_cnt;
      } else {
        p_cnt += __popcll(mask);
      }
    }
    int32_t w_incl = w_cnt;
    int32_t p_incl = p_cnt;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int32_t wu = __shfl_up_sync(0xffffffffu, w_incl, offset);
      const int32_t pu = __shfl_up_sync(0xffffffffu, p_incl, offset);
      if (lane >= offset) {
        w_incl += wu;
        p_incl += pu;
      }
    }
    if (lane == 31) {
      s_whole_totals[warp] = w_incl;
      s_part_totals[warp] = p_incl;
    }
    __syncthreads();
    int32_t w_off = whole_before + (w_incl - w_cnt);
    int32_t p_off = part_before + (p_incl - p_cnt);
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (w < warp) {
        w_off += s_whole_totals[w];
        p_off += s_part_totals[w];
      }
    }
    const int32_t row_area = whole_total * f.storage_block_size;
    for (int32_t i = lo; i < hi; ++i) {
      int32_t first;
      const unsigned long long mask =
          staged ? s_masks[i] : f.masks_out[begin + i];
      if (mask == full) {
        first = w_off * f.storage_block_size;
        ++w_off;
      } else {
        first = row_area + p_off;
        p_off += __popcll(mask);
      }
      f.rows_out[begin + i] = first;
      if (staged) {
        s_rows_local[i] = first;
      }
    }
  }

  // Ensure predecessor detect_mark finished (mask_out/global_out), flush our
  // local plan outputs to GPU L2, and trigger PDL so ukv_map_staging_row runs
  // completely overlapped with NVLink wire writes, system fences, and cleanup!
  ukv_pdl_wait();
  __threadfence();
  __syncthreads();
  ukv_pdl_trigger();

  // Wait for this CTA's target producer slot (free probe skips NVLink RTT!).
  bool wrote_wire = false;
  if (threadIdx.x == 0 && publish && s_meta[11] == 0) {
    if (multi_prod) {
      if (my_prod >= 0 && s_p_page_off[my_prod] > 0 &&
          f.multi_controls[my_prod] != nullptr && slot_probe != 0u) {
        FetchControl* const ctl = f.multi_controls[my_prod];
        int iters = 0;
        while (ukv_acquire_load_u32(&ctl->request_ready) != 0u) {
          if (f.slot_wait_iters > 0 && ++iters > f.slot_wait_iters) {
            ukv_raise_fault(ctl, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
            s_meta[11] = 1;
            break;
          }
          __nanosleep(64);
        }
      }
    } else if (slot_probe != 0u) {
      int iters = 0;
      while (ukv_acquire_load_u32(&f.control->request_ready) != 0u) {
        if (f.slot_wait_iters > 0 && ++iters > f.slot_wait_iters) {
          ukv_raise_fault(f.control, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
          s_meta[11] = 1;
          break;
        }
        __nanosleep(64);
      }
    }
  }
  __syncthreads();

  const bool do_wire = publish && (s_meta[11] == 0);
  if (do_wire) {
    if (multi_prod) {
      if (my_prod >= 0 && s_p_page_off[my_prod] > 0) {
        FetchRequest* const req_p = f.multi_requests[my_prod];
        if (threadIdx.x == 0) {
          if (my_pr == 0) {
            req_p->request_page_offsets[0] = 0u;
          }
          req_p->prefill_request_ids[my_pr] = f.prefill_request_ids[request];
          req_p->request_page_offsets[my_pr + 1] =
              static_cast<uint32_t>(my_p_base + raw_cnt);
        }
        for (int32_t i = threadIdx.x; i < raw_cnt; i += blockDim.x) {
          const int32_t g_idx = begin + i;
          const int32_t p_idx = my_p_base + i;
          req_p->logical_page_ids[p_idx] = static_cast<uint32_t>(
              staged ? s_pages[i] : f.page_ids_out[g_idx]);
          if (g_idx < f.mask_capacity) {
            req_p->row_masks[p_idx] = staged ? s_masks[i] : f.masks_out[g_idx];
            req_p->staging_rows[p_idx] = static_cast<uint32_t>(
                staged ? s_rows_local[i] : f.rows_out[g_idx]);
          }
        }
        wrote_wire = true;
      }
    } else {
      if (threadIdx.x == 0) {
        f.request->request_page_offsets[request] = static_cast<uint32_t>(begin);
        if (request == num_requests - 1) {
          f.request->request_page_offsets[num_requests] =
              static_cast<uint32_t>(end);
        }
        f.request->prefill_request_ids[request] =
            f.prefill_request_ids[request];
      }
      for (int32_t i = threadIdx.x; i < raw_cnt; i += blockDim.x) {
        const int32_t g_idx = begin + i;
        f.request->logical_page_ids[g_idx] =
            static_cast<uint32_t>(staged ? s_pages[i] : f.page_ids_out[g_idx]);
        if (g_idx < f.mask_capacity) {
          f.request->row_masks[g_idx] =
              staged ? s_masks[i] : f.masks_out[g_idx];
          f.request->staging_rows[g_idx] = static_cast<uint32_t>(
              staged ? s_rows_local[i] : f.rows_out[g_idx]);
        }
      }
      wrote_wire = true;
    }
  }

  // System-scope wire release: since all FetchRequest/FetchControl blocks live
  // on the decode GPU, a single grid.sync() guarantees every CTA's wire stores
  // are visible in local L2, replacing N per-CTA __threadfence_system() +
  // atomic barrier with one grid.sync() + one __threadfence_system() + parallel
  // st.release.sys across producers on block 0.
  __syncthreads();
  if (threadIdx.x == 0) {
    const bool vetoed = (s_meta[11] != 0) && !page_ovf && !rows_ovf;
    f.stage_scratch[kStageUnstagedOff + request] = vetoed ? 1 : 0;
  }
  grid.sync();

  if (request == 0 && publish && !page_ovf && !rows_ovf) {
    if (threadIdx.x == 0) {
      int32_t any_veto = 0;
      for (int r = 0; r < num_requests; ++r) {
        any_veto |= f.stage_scratch[kStageUnstagedOff + r];
      }
      s_meta[11] = any_veto;
      if (any_veto == 0) {
        if (multi_prod) {
          for (int p = 0; p < f.num_producers; ++p) {
            if (s_p_page_off[p] > 0 && f.multi_requests[p] != nullptr &&
                f.multi_controls[p] != nullptr) {
              FetchRequest* const req_p = f.multi_requests[p];
              req_p->request_count = static_cast<uint32_t>(s_p_req_cnt[p]);
              req_p->layer_index = f.layer_index;
              req_p->fetch_seq = f.multi_fetch_seqs[p];
              req_p->staging_slot_base = f.staging_slot_base;
            }
          }
        } else {
          f.request->request_count = static_cast<uint32_t>(num_requests);
          f.request->layer_index = f.layer_index;
          f.request->fetch_seq = f.fetch_seq;
          f.request->staging_slot_base = f.staging_slot_base;
        }
        __threadfence_system();
      }
    }
    __syncthreads();
    if (s_meta[11] == 0) {
      if (multi_prod) {
        if (static_cast<int>(threadIdx.x) < f.num_producers) {
          const int p = static_cast<int>(threadIdx.x);
          if (s_p_page_off[p] > 0 && f.multi_controls[p] != nullptr) {
            ukv_release_store_u32(&f.multi_controls[p]->request_ready, 1u);
          }
        }
      } else if (threadIdx.x == 0) {
        ukv_release_store_u32(&f.control->request_ready, 1u);
      }
      if (threadIdx.x == 0) {
        ukv_debug_stamp(f.debug_ts, 9);
      }
    }
  } else if (request == 0 && follower_stamp_seq && !page_ovf && !rows_ovf) {
    if (multi_prod) {
      if (static_cast<int>(threadIdx.x) < f.num_producers) {
        const int p = static_cast<int>(threadIdx.x);
        if (s_p_page_off[p] > 0 && f.multi_requests[p] != nullptr) {
          f.multi_requests[p]->fetch_seq = f.multi_fetch_seqs[p];
        }
      }
    } else if (threadIdx.x == 0 && s_meta[12] > 0) {
      f.request->fetch_seq = f.fetch_seq;
    }
  }

  // Post-release cleanup & optional admission grouping (overlapped with TMA &
  // map).
  if (static_cast<int>(threadIdx.x) < scan_words) {
    row_bits[threadIdx.x] = 0u;
  }

  if constexpr (!kFastSimple) {
    if (grouping) {
      if (static_cast<int>(threadIdx.x) < scan_words) {
        sel_row[threadIdx.x] = 0u;
      }
      // s_keys is now free (after the __syncthreads() following wire scatter).
      uint32_t* const s_sel_base = s_keys;
      uint32_t* const s_sel_bits = s_keys + UKV_BITMAP_WORDS_PER_REQUEST;
      if (static_cast<int>(threadIdx.x) < scan_words) {
        s_sel_base[threadIdx.x] =
            static_cast<uint32_t>(sel_begin + sel_local_cursor);
        s_sel_bits[threadIdx.x] = sel_word;
      }
      __syncthreads();
      const bool sel_overflow = sel_total > cap;
      if (!sel_overflow) {
        for (int p = threadIdx.x; p < scan_pages; p += blockDim.x) {
          const uint32_t bits = s_sel_bits[p >> 5];
          const uint32_t bit = 1u << (p & 31);
          if ((bits & bit) == 0u) {
            continue;
          }
          const int32_t slot = static_cast<int32_t>(s_sel_base[p >> 5]) +
                               __popc(bits & (bit - 1u));
          if (slot < cap) {
            pk_sel_pages[slot] = p;
            if (pk_counts != nullptr) {
              pk_counts[slot] = static_cast<int32_t>(
                  ukv_ldg_cg_u32(f.selected_counts + acc_row + p));
            }
          }
        }
      }
      if (threadIdx.x == 0) {
        pk_sel_off[request] = sel_overflow ? 0 : sel_begin;
        if (request == num_requests - 1) {
          pk_sel_off[num_requests] =
              sel_overflow ? 0 : sel_begin + sel_row_pages;
        }
      }
    }
    if (f.selected_counts != nullptr) {
      __syncthreads();
      for (int p = threadIdx.x; p < scan_pages; p += blockDim.x) {
        f.selected_counts[acc_row + p] = 0u;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Route A: Single-kernel cooperative detect + publish + O(1) map for
// token-rows decode (page_block == 16, bitmask_only, !grouping, full_pages<=0).
//
// Replaces the 3-kernel chain (ukv_detect_mark_bitmask +
// ukv_token_rows_fused_publish + ukv_map_staging_token_indices_row) with ONE
// cooperative <<<num_requests, 512>>> launch:
//   - Zero global bitmap / row_mask_acc traffic (16-bit per-page masks stay
//     in on-chip dynamic SMEM: active_pages * 2B + active_words * 4B).
//   - 1-row-per-request (or contiguous MTP rows_per_req) handled per CTA.
//   - Wire scatter + single grid.sync() + 1x __threadfence_system() + parallel
//     st.release.sys across producers fires Producer TMA ~15-20 us earlier.
//   - O(1) staging map via on-chip s_page_row_base[] + global_out compaction
//     run completely inside Producer TMA flight shadow (no binary search!).
// ---------------------------------------------------------------------------

constexpr int kDpmThreads = 512;
constexpr int kDpmMaxSmemPages = 16384;
constexpr int kDpmMaxCompactPages = 2048;

constexpr uint32_t kDpmFlagSkipPlanOut = 1u << 0;
constexpr uint32_t kDpmFlagSkipTailFill = 1u << 1;
constexpr uint32_t kDpmFlagSkipTbStats = 1u << 2;
constexpr uint32_t kDpmFlagFollowerOnly = 1u << 3;

constexpr int kDpmStatRemoteTokens = 0;
constexpr int kDpmStatHits = 1;
constexpr int kDpmStatDetectRows = 6;
constexpr int kDpmNumStats = 8;

// Phase 2: Per-swap record emitted by ukv_detect_publish_map_p16_kernel into
// double-buffered layer_swap_buf[L & 1] and consumed by
// ukv_hot_swap_and_push_wb_kernel(L - 1) inside [wait_completion_L].
constexpr int UKV_HOT_WB_MAX_SWAPS_PER_REQ = 8;

struct alignas(16) UkvHotSwapRecord {
  uint64_t prefill_request_id;
  uint32_t request_generation;
  int32_t req_bt_row;           // block_table row index (= token_to_req[row0])
  int32_t req_slot_id;          // persistent heat-table slot id
  int32_t producer_slot;        // producer index p in [0, UKV_MAX_PRODUCERS)
  int32_t victim_logical_page;
  int32_t incoming_logical_page;
  int32_t victim_phys_block;    // block_table[req_bt_row, victim_logical_page]
  int32_t staging_row_offset;   // staging_slot_base*16 + s_rows_local[pos]
  int32_t pad0;
  int32_t pad1;
};
static_assert(sizeof(UkvHotSwapRecord) == 48);

struct UkvHotSwapLocal {
  int32_t in_pos;
  int32_t in_page;
  int32_t vic_page;
  int32_t vic_blk;
};

struct UkvDetectPublishMapArgs {
  // Detect + optional tokbuf inputs/outputs
  const int32_t* topk;
  const int32_t* block_table;
  const int32_t* token_to_req;
  const uint8_t* is_valid;
  uint8_t* mask_out;    // [tokens, width] uint8 (same buffer as bool is_remote)
  int32_t* global_out;  // [tokens, width] int32
  int32_t* len_out;     // [tokens] int32
  int32_t* cand_out;    // [tokens, width] int32 or null
  int width;
  int max_pages;
  int64_t block_table_stride;
  int64_t topk_stride;
  int64_t mask_stride;
  int64_t global_stride;
  int64_t cand_stride;
  int64_t map_stride;
  int next_n;
  // Tokbuf (when kTokbuf == true)
  int32_t* tb_tags;
  int32_t* tb_last;
  float* tb_score;
  const int32_t* tb_blocks;
  const int32_t* tb_row_ids;
  const int32_t* tb_seq_lens;
  unsigned long long* tb_stats;
  int tb_layer;
  int tb_num_layers;
  int tb_slots;
  int tb_blocks_per_id;
  int tb_hash_bits;
  int tb_policy;
  float tb_log2_decay;
  // Publish & map
  int num_requests;
  int num_tokens;
  int page_stride;
  int active_pages;  // <= kDpmMaxSmemPages, multiple of 32
  int full_pages;    // <= 0 normally; > 0 when hot_wb is active
  uint32_t flags;    // kDpmFlag* dead-store pruning bitmask
  int32_t* offsets_out;
  int32_t* page_ids_out;
  int32_t* total_out;
  unsigned long long* masks_out;
  uint8_t* whole_out;
  int64_t mask_capacity;
  int32_t* rows_out;
  int64_t max_staging_rows;
  const uint64_t* prefill_request_ids;
  FetchRequest* request;
  FetchControl* control;
  uint64_t* debug_ts;
  uint32_t fetch_seq;
  uint32_t layer_index;
  uint32_t staging_slot_base;
  int max_miss_pages;
  int slot_wait_iters;
  int32_t* staging_token_indices;
  int32_t* staging_token_counts;
  int num_producers;
  const int32_t* req_producer_slots;
  FetchRequest* multi_requests[UKV_MAX_PRODUCERS];
  FetchControl* multi_controls[UKV_MAX_PRODUCERS];
  uint32_t multi_fetch_seqs[UKV_MAX_PRODUCERS];
  UkvPushRing* push_ring;
  UkvPushRing* multi_push_rings[UKV_MAX_PRODUCERS];
  int32_t* stage_scratch;
  // Phase 2: GPU-resident Hot-Page Policy & Swap Output (disabled if
  // hot_max_swaps <= 0 or hot_swap_buf == nullptr).
  int hot_max_swaps;
  int hot_protected_sink_pages;
  float hot_rel_threshold;
  float hot_decay;
  uint32_t hot_step;
  const uint32_t* hot_step_ptr;     // optional device scalar step (FullStepGraph)
  uint16_t* hot_page_heat_fp16;     // [num_layers, max_req_slots, heat_stride]
  uint32_t* hot_page_last_step;     // [num_layers, max_req_slots, heat_stride]
  int64_t hot_heat_layer_stride;
  int64_t hot_heat_req_stride;
  int hot_max_req_slots;
  const int32_t* hot_req_slot_ids;  // [num_requests] persistent slot id (null->r)
  const uint32_t* hot_req_gens;     // [num_requests] request_generation (null->0)
  const int32_t* hot_req_num_pages; // [num_requests] prompt_logical_pages (null->active_pages)
  UkvHotSwapRecord* hot_swap_buf;   // [hot_swap_capacity]
  int32_t* hot_swap_count;          // [1] atomic counter for this layer parity
  uint32_t* hot_layer_fetch_seqs;   // [UKV_MAX_PRODUCERS] fetch_seq recorded per parity
  int hot_swap_capacity;
};

// Phase 2: __noinline__ GPU Hot-Page (K=4, rel=1.5, decay=0.7) lazy-decay heat
// updater + deterministic top-K remote vs bottom-K resident victim pairing.
// Out-of-line so it adds zero register pressure to the DPM hot path.
__device__ __noinline__ int32_t ukv_dpm_hot_select_and_widen(
    const uint16_t* __restrict__ s_row_masks_u16,
    const int32_t* __restrict__ s_pages, uint16_t* __restrict__ s_masks16,
    int32_t row_pages, const int32_t* __restrict__ bt_row_ptr,
    uint16_t* __restrict__ heat_row, uint32_t* __restrict__ last_row,
    int32_t prompt_pages, int32_t protected_sink, int32_t max_swaps,
    float rel_threshold, float decay, uint32_t raw_step,
    const uint32_t* __restrict__ step_ptr, UkvHotSwapLocal* out_swaps) {
  __shared__ float s_decay[64];
  __shared__ float s_red_h[32];
  __shared__ uint32_t s_red_ls[32];
  __shared__ int32_t s_red_p[32];
  __shared__ int32_t s_red_aux[32];
  __shared__ uint32_t s_cur_step;
  __shared__ int32_t s_swap_cnt;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int num_warps = static_cast<int>(blockDim.x) >> 5;
  const int K = min(max_swaps, UKV_HOT_WB_MAX_SWAPS_PER_REQ);

  if (threadIdx.x == 0) {
    float d = 1.0f;
    for (int i = 0; i < 64; ++i) {
      s_decay[i] = d;
      d *= decay;
    }
    const uint32_t st = (step_ptr != nullptr) ? ukv_ldg_cg_u32(step_ptr) : raw_step;
    s_cur_step = st + 1u;  // 1-based so 0 always means never-touched
    s_swap_cnt = 0;
  }
  __syncthreads();

  const uint32_t cur_step = s_cur_step;

  // Step 1: Lazy-decay & increment heat for EVERY touched page (local + remote).
  for (int32_t p = static_cast<int32_t>(threadIdx.x); p < prompt_pages;
       p += static_cast<int32_t>(blockDim.x)) {
    const uint16_t m16 = s_row_masks_u16[p];
    if (m16 != 0u) {
      const uint32_t last_st = last_row[p];
      float h_dec = 0.0f;
      if (last_st > 0u && cur_step >= last_st) {
        const uint32_t age = cur_step - last_st;
        if (age < 64u) {
          h_dec = __half2float(__ushort_as_half(heat_row[p])) * s_decay[age];
        }
      }
      const float h_new =
          h_dec + static_cast<float>(__popc(static_cast<uint32_t>(m16)));
      heat_row[p] = __half_as_ushort(__float2half_rn(h_new));
      last_row[p] = cur_step;
    }
  }
  __syncthreads();

  if (row_pages <= 0 || prompt_pages <= protected_sink || K <= 0) {
    return 0;
  }

  // Step 2: K-round deterministic Top-1 remote vs Bottom-1 local victim pairing.
  for (int k = 0; k < K; ++k) {
    // 2a. Hottest eligible remote miss page in s_pages[0..row_pages-1]
    float in_h = -1.0f;
    int32_t in_p = -1;
    int32_t in_pos = -1;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < row_pages;
         i += static_cast<int32_t>(blockDim.x)) {
      const int32_t p = s_pages[i];
      if (p < protected_sink || p >= prompt_pages) continue;
      bool used = false;
      for (int prev = 0; prev < k; ++prev) {
        if (out_swaps[prev].in_page == p) {
          used = true;
          break;
        }
      }
      if (used) continue;
      const float h = __half2float(__ushort_as_half(heat_row[p]));
      if (in_p < 0 || h > in_h || (h == in_h && p < in_p)) {
        in_h = h;
        in_p = p;
        in_pos = i;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float oh = __shfl_xor_sync(0xffffffffu, in_h, offset);
      const int32_t op = __shfl_xor_sync(0xffffffffu, in_p, offset);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, in_pos, offset);
      if (op >= 0 && (in_p < 0 || oh > in_h || (oh == in_h && op < in_p))) {
        in_h = oh;
        in_p = op;
        in_pos = oi;
      }
    }
    if (lane == 0) {
      s_red_h[warp] = in_h;
      s_red_p[warp] = in_p;
      s_red_aux[warp] = in_pos;
    }
    __syncthreads();
    if (warp == 0) {
      float wh = (lane < num_warps) ? s_red_h[lane] : -1.0f;
      int32_t wp = (lane < num_warps) ? s_red_p[lane] : -1;
      int32_t wi = (lane < num_warps) ? s_red_aux[lane] : -1;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const float oh = __shfl_xor_sync(0xffffffffu, wh, offset);
        const int32_t op = __shfl_xor_sync(0xffffffffu, wp, offset);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, offset);
        if (op >= 0 && (wp < 0 || oh > wh || (oh == wh && op < wp))) {
          wh = oh;
          wp = op;
          wi = oi;
        }
      }
      if (lane == 0) {
        s_red_h[0] = wh;
        s_red_p[0] = wp;
        s_red_aux[0] = wi;
      }
    }
    __syncthreads();
    const float best_in_h = s_red_h[0];
    const int32_t best_in_p = s_red_p[0];
    const int32_t best_in_pos = s_red_aux[0];
    __syncthreads();
    if (best_in_p < 0) {
      break;
    }

    // 2b. Coldest eligible resident local victim in [protected_sink, prompt_pages)
    float vic_h = 1e30f;
    uint32_t vic_ls = 0xFFFFFFFFu;
    int32_t vic_p = -1;
    int32_t vic_blk = -1;
    for (int32_t p = protected_sink + static_cast<int32_t>(threadIdx.x);
         p < prompt_pages; p += static_cast<int32_t>(blockDim.x)) {
      const int32_t blk = bt_row_ptr[p];
      if (blk < 0) continue;
      bool used = false;
      for (int prev = 0; prev < k; ++prev) {
        if (out_swaps[prev].vic_page == p) {
          used = true;
          break;
        }
      }
      if (used) continue;
      const uint32_t ls = last_row[p];
      float h = 0.0f;
      if (ls > 0u && cur_step >= ls) {
        const uint32_t age = cur_step - ls;
        if (age < 64u) {
          h = __half2float(__ushort_as_half(heat_row[p])) * s_decay[age];
        }
      }
      const bool colder =
          (vic_p < 0) || (h < vic_h) ||
          (h == vic_h && (ls < vic_ls || (ls == vic_ls && p < vic_p)));
      if (colder) {
        vic_h = h;
        vic_ls = ls;
        vic_p = p;
        vic_blk = blk;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float oh = __shfl_xor_sync(0xffffffffu, vic_h, offset);
      const uint32_t ols = __shfl_xor_sync(0xffffffffu, vic_ls, offset);
      const int32_t op = __shfl_xor_sync(0xffffffffu, vic_p, offset);
      const int32_t ob = __shfl_xor_sync(0xffffffffu, vic_blk, offset);
      const bool colder =
          (op >= 0) &&
          (vic_p < 0 || oh < vic_h ||
           (oh == vic_h && (ols < vic_ls || (ols == vic_ls && op < vic_p))));
      if (colder) {
        vic_h = oh;
        vic_ls = ols;
        vic_p = op;
        vic_blk = ob;
      }
    }
    if (lane == 0) {
      s_red_h[warp] = vic_h;
      s_red_ls[warp] = vic_ls;
      s_red_p[warp] = vic_p;
      s_red_aux[warp] = vic_blk;
    }
    __syncthreads();
    if (warp == 0) {
      float wh = (lane < num_warps) ? s_red_h[lane] : 1e30f;
      uint32_t wls = (lane < num_warps) ? s_red_ls[lane] : 0xFFFFFFFFu;
      int32_t wp = (lane < num_warps) ? s_red_p[lane] : -1;
      int32_t wb = (lane < num_warps) ? s_red_aux[lane] : -1;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const float oh = __shfl_xor_sync(0xffffffffu, wh, offset);
        const uint32_t ols = __shfl_xor_sync(0xffffffffu, wls, offset);
        const int32_t op = __shfl_xor_sync(0xffffffffu, wp, offset);
        const int32_t ob = __shfl_xor_sync(0xffffffffu, wb, offset);
        const bool colder =
            (op >= 0) &&
            (wp < 0 || oh < wh ||
             (oh == wh && (ols < wls || (ols == wls && op < wp))));
        if (colder) {
          wh = oh;
          wls = ols;
          wp = op;
          wb = ob;
        }
      }
      if (lane == 0) {
        if (wp >= 0 && best_in_h > wh && best_in_h >= rel_threshold * wh) {
          out_swaps[k].in_pos = best_in_pos;
          out_swaps[k].in_page = best_in_p;
          out_swaps[k].vic_page = wp;
          out_swaps[k].vic_blk = wb;
          s_masks16[best_in_pos] = 0xFFFFu;
          s_swap_cnt = k + 1;
          s_red_p[0] = wp;
        } else {
          s_red_p[0] = -1;
        }
      }
    }
    __syncthreads();
    if (s_red_p[0] < 0) {
      break;
    }
  }
  return s_swap_cnt;
}

__device__ __forceinline__ uint32_t ukv_dpm_tokbuf_hash(int32_t token,
                                                        int bits) {
  return (static_cast<uint32_t>(token) * 2654435761u) >> (32 - bits);
}

__device__ __forceinline__ float ukv_dpm_tokbuf_decayed(float score,
                                                        int32_t last,
                                                        int32_t now,
                                                        float log2_decay) {
  const int32_t age = max(now - last, 0);
  return score * exp2f(log2_decay * static_cast<float>(age));
}

template <bool kTokbuf, bool kLrfu, int kThreads, int kNextN = 1>
__global__ void __launch_bounds__(kThreads, 1)
    ukv_detect_publish_map_p16_kernel(UkvDetectPublishMapArgs a) {
  constexpr int kPageBlock = 16;
  constexpr uint32_t kFullMask16 = 0xFFFFu;
  constexpr int32_t kUnselected = -1;
  constexpr int kWarps = kThreads / 32;
  constexpr int kMaxPerThread = 2048 / kThreads;  // 4 for 512, 2 for 1024
  constexpr int kMaxCompactPages = kDpmMaxCompactPages * kNextN;

  extern __shared__ __align__(16) unsigned char s_dyn[];

  // Static SMEM: compact page list + masks + rows (for kNextN == 1; moved to
  // dynamic SMEM for kNextN > 1 to stay below CUDA's 48 KB static SMEM cap).
  constexpr int kStaticCompact = (kNextN == 1) ? kDpmMaxCompactPages : 1;
  __shared__ int32_t s_pages_static[kStaticCompact];
  __shared__ uint16_t s_masks16_static[kStaticCompact];
  __shared__ int32_t s_rows_local_static[kStaticCompact];
  __shared__ uint32_t s_bits[UKV_BITMAP_WORDS_PER_REQUEST];
  __shared__ int32_t s_warp_counts[kWarps];
  __shared__ int32_t s_whole_totals[kWarps];
  __shared__ int32_t s_part_totals[kWarps];
  __shared__ int32_t s_p_req_cnt[UKV_MAX_PRODUCERS];
  __shared__ int32_t s_p_page_off[UKV_MAX_PRODUCERS];
  // [0]:whole_before [1]:whole_total [2]:part_before [3]:part_total
  // [4]:page_ovf [5]:rows_ovf [6]:begin [7]:end
  // [8]:my_prod [9]:my_pr [10]:my_p_base [11]:skip_wire [12]:total
  __shared__ int32_t s_meta[16];
  __shared__ UkvHotSwapLocal s_hot_swaps[UKV_HOT_WB_MAX_SWAPS_PER_REQ];

  const int request = blockIdx.x;
  const int num_requests = a.num_requests;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int active_pages = a.active_pages;
  const int active_words = active_pages >> 5;
  const bool hot_wb_active =
      (a.hot_max_swaps > 0 && a.hot_page_heat_fp16 != nullptr &&
       a.hot_page_last_step != nullptr && a.hot_swap_buf != nullptr &&
       a.hot_swap_count != nullptr);
  const bool multi_prod =
      (a.num_producers > 1 && a.req_producer_slots != nullptr);
  const bool follower_only = (a.flags & kDpmFlagFollowerOnly) != 0u;
  const bool publish =
      !follower_only &&
      (multi_prod
           ? (a.multi_requests[0] != nullptr && a.multi_controls[0] != nullptr)
           : (a.request != nullptr && a.control != nullptr));
  const bool follower_stamp_seq =
      follower_only &&
      (multi_prod ? (a.multi_requests[0] != nullptr) : (a.request != nullptr));
  FetchControl* const fault_ctl = multi_prod ? a.multi_controls[0] : a.control;

  // Dynamic SMEM layout:
  //   Phase 1 (Detect):
  //     [0 .. active_pages * 2):            uint16_t
  //     s_row_masks16[active_pages]
  //       (stored as uint32_t pairs, atomicOr on half-word via shift
  //       (page&1)<<4!
  //        Cuts SMEM by 2x -> 9 KB for 72K context, 25 KB for 202K context!)
  //     (when kTokbuf) aligned after that:
  //       Compact 32-bit packed table (when tb_slots <= 4096 and
  //       max_pages * 16 < (1 << 20)): uint32_t s_hash_packed[hash_size]
  //       packing (token << 12) | slot (empty = 0xFFFFFFFFu) — 1/3 less SMEM,
  //       single atomicCAS writes key+val, single load on probe!
  //       Fallback (larger slots/tokens): int32_t s_hash_keys[hash_size] +
  //       int16_t s_hash_vals[hash_size].
  //   Phase 3 (O(1) Map):
  //     s_row_masks16[active_pages] is overwritten with uint16_t compact pos
  //     `i` in [0, row_pages <= 2048). Since row_pages <= 2048 < 65535, each
  //     page's compact position fits in uint16_t!
  //     Note: s_row_masks16[page] writes are disjoint per page in Phase 2
  //     (each s_pages[i] is unique) AND since multiple threads might write
  //     even/odd halves of the same uint32 word, Phase 2 reads masks first,
  //     syncs, then writes uint16_t s_page_pos[page] = i directly (16-bit
  //     aligned store in SMEM is safe with no read-modify-write hazard!).
  uint32_t* const s_row_masks_u32 = reinterpret_cast<uint32_t*>(s_dyn);
  uint16_t* const s_row_masks_u16 = reinterpret_cast<uint16_t*>(s_dyn);
  const int row_mask_u32_words = (active_pages + 1) >> 1;
  const int hash_size = kTokbuf ? (1 << a.tb_hash_bits) : 0;
  constexpr uint32_t kPackedEmpty = 0xFFFFFFFFu;
  constexpr uint32_t kPackedSlotMask = 0xFFFu;
  const bool compact_hash = kTokbuf && (a.tb_slots <= 4096) &&
                            (a.max_pages <= 65535) && (hash_size >= 4);
  uint32_t* const s_hash_packed =
      kTokbuf
          ? reinterpret_cast<uint32_t*>(s_row_masks_u32 + row_mask_u32_words)
          : nullptr;
  int32_t* const s_hash_keys =
      kTokbuf ? reinterpret_cast<int32_t*>(s_row_masks_u32 + row_mask_u32_words)
              : nullptr;
  int16_t* const s_hash_vals =
      kTokbuf ? reinterpret_cast<int16_t*>(s_hash_keys + hash_size) : nullptr;
  int32_t* s_pages = s_pages_static;
  int32_t* s_rows_local = s_rows_local_static;
  uint16_t* s_masks16 = s_masks16_static;
  if constexpr (kNextN > 1) {
    size_t off = static_cast<size_t>(active_pages) * sizeof(uint16_t);
    if constexpr (kTokbuf) {
      off += static_cast<size_t>(hash_size) *
             (sizeof(int32_t) + sizeof(int16_t));
    }
    off = (off + 15u) & ~size_t{15u};
    s_pages = reinterpret_cast<int32_t*>(s_dyn + off);
    s_rows_local = s_pages + kMaxCompactPages;
    s_masks16 = reinterpret_cast<uint16_t*>(s_rows_local + kMaxCompactPages);
  }

  // Phase 0: early non-blocking acquire slot probe overlapped with SMEM init.
  uint32_t slot_probe = 1u;
  const int32_t my_prod_early = multi_prod ? a.req_producer_slots[request] : -1;
  if (publish && threadIdx.x == 0) {
    if (multi_prod) {
      if (my_prod_early >= 0 && my_prod_early < a.num_producers &&
          a.multi_controls[my_prod_early] != nullptr) {
        FetchControl* const ctl = a.multi_controls[my_prod_early];
        if (a.multi_push_rings[my_prod_early] != nullptr) {
          const uint32_t next_pseq = ctl->push_seq + 1u;
          const uint32_t consumed =
              ukv_acquire_load_u32(&ctl->push_consumed_seq);
          slot_probe =
              ((next_pseq - consumed) > static_cast<uint32_t>(UKV_PUSH_RING_SLOTS))
                  ? 1u
                  : 0u;
        } else {
          slot_probe = ukv_acquire_load_u32(&ctl->request_ready);
        }
      } else {
        slot_probe = 0u;
      }
    } else if (a.push_ring != nullptr) {
      const uint32_t next_pseq = a.control->push_seq + 1u;
      const uint32_t consumed =
          ukv_acquire_load_u32(&a.control->push_consumed_seq);
      slot_probe =
          ((next_pseq - consumed) > static_cast<uint32_t>(UKV_PUSH_RING_SLOTS))
              ? 1u
              : 0u;
    } else {
      slot_probe = ukv_acquire_load_u32(&a.control->request_ready);
    }
  }

  // Zero s_bits[active_words] and packed uint16 s_row_masks (4x fewer bytes
  // than int64 global row_mask_acc, 2x smaller than uint32 SMEM).
  if (static_cast<int>(threadIdx.x) < active_words) {
    s_bits[threadIdx.x] = 0u;
  }
  {
    const int vec4_cnt = row_mask_u32_words >> 2;
    uint4* const rm4 = reinterpret_cast<uint4*>(s_row_masks_u32);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = threadIdx.x; i < vec4_cnt; i += kThreads) {
      rm4[i] = zero4;
    }
  }

  // Uniform rows per request: request r owns rows [r * kNextN, (r + 1) * kNextN).
  const int row0 = request * kNextN;
  bool row_valid[kNextN];
  int32_t req = 0;
  bool any_valid = false;
  int valid_rows_cnt = 0;
#pragma unroll
  for (int j = 0; j < kNextN; ++j) {
    const int r = row0 + j;
    const bool v = (r < a.num_tokens) && (a.is_valid[r] != 0);
    row_valid[j] = v;
    if (v) {
      if (!any_valid) {
        req = a.token_to_req[r];
        any_valid = true;
      }
      ++valid_rows_cnt;
    }
  }

  int buffer_id = -1;
  int32_t now = 0;
  int64_t entry_base = 0;
  if constexpr (kTokbuf) {
    if (any_valid) {
      buffer_id = a.tb_row_ids[req];
    }
    if (buffer_id >= 0) {
      now = a.tb_seq_lens[req];
      entry_base =
          (static_cast<int64_t>(buffer_id) * a.tb_num_layers + a.tb_layer) *
          a.tb_slots;
      if (compact_hash) {
        const int vec4_h = hash_size >> 2;
        uint4* const hp4 = reinterpret_cast<uint4*>(s_hash_packed);
        const uint4 empty4 =
            make_uint4(kPackedEmpty, kPackedEmpty, kPackedEmpty, kPackedEmpty);
        for (int i = threadIdx.x; i < vec4_h; i += kThreads) {
          hp4[i] = empty4;
        }
      } else {
        for (int i = threadIdx.x; i < hash_size; i += kThreads) {
          s_hash_keys[i] = -1;
        }
      }
    }
  }
  __syncthreads();

  if constexpr (kTokbuf) {
    if (buffer_id >= 0) {
      if (compact_hash) {
        for (int slot = threadIdx.x; slot < a.tb_slots; slot += kThreads) {
          const int32_t token = a.tb_tags[entry_base + slot];
          if (token < 0) {
            continue;
          }
          const uint32_t entry = (static_cast<uint32_t>(token) << 12) |
                                 static_cast<uint32_t>(slot);
          uint32_t h = ukv_dpm_tokbuf_hash(token, a.tb_hash_bits);
          while (true) {
            const uint32_t prev =
                atomicCAS(&s_hash_packed[h], kPackedEmpty, entry);
            if (prev == kPackedEmpty ||
                static_cast<int32_t>(prev >> 12) == token) {
              break;
            }
            h = (h + 1) & (hash_size - 1);
          }
        }
      } else {
        for (int slot = threadIdx.x; slot < a.tb_slots; slot += kThreads) {
          const int32_t token = a.tb_tags[entry_base + slot];
          if (token < 0) {
            continue;
          }
          uint32_t h = ukv_dpm_tokbuf_hash(token, a.tb_hash_bits);
          while (true) {
            const int32_t prev = atomicCAS(&s_hash_keys[h], -1, token);
            if (prev == -1) {
              s_hash_vals[h] = static_cast<int16_t>(slot);
              break;
            }
            if (prev == token) {
              break;
            }
            h = (h + 1) & (hash_size - 1);
          }
        }
      }
      __syncthreads();
    }
  }

  // SM90 PDL: Phase 0 above (slot_probe + SMEM zero + tokbuf hash build) does
  // not touch `a.topk`, so when launched with ProgrammaticStreamSerialization
  // right after cooperative_topk_cs4 in the same CUDA graph, Phase 0 overlaps
  // the tail of cooperative_topk_cs4! Synchronize here before reading a.topk.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif

  // Phase 1: Detect + on-chip Mark (zero global bitmap / row_mask_acc I/O!)
  // When kNextN > 1, all kNextN draft token rows of this request share
  // block_table[req], s_hash_packed, s_bits, and s_row_masks_u32 (automatic
  // page/row union dedupe in SMEM).
  const int width = a.width;
  const int cols_per_thread = (width + kThreads - 1) / kThreads;
  const int col_begin = static_cast<int>(threadIdx.x) * cols_per_thread;
  const int col_end = min(col_begin + cols_per_thread, width);
  const int64_t bt_row = static_cast<int64_t>(req) * a.block_table_stride;

  int32_t t_vals[kNextN][kMaxPerThread];
  int32_t local_slots[kNextN][kMaxPerThread];
  uint32_t keep_local_mask[kNextN];
  uint32_t keep_remote_mask[kNextN];
  int32_t local_cnt[kNextN];
  int32_t remote_seen = 0;
  int32_t hits = 0;
  int32_t pending_rm_word = -1;
  uint32_t pending_rm_bits = 0u;
  int32_t pending_bm_word = -1;
  uint32_t pending_bm_bits = 0u;

  const bool vec_load =
      (kMaxPerThread == 4)
          ? ((cols_per_thread == 4) && (col_begin + 4 <= width) &&
             ((a.topk_stride & 3) == 0) &&
             ((reinterpret_cast<uintptr_t>(a.topk) & 15) == 0))
          : ((cols_per_thread == 2) && (col_begin + 2 <= width) &&
             ((a.topk_stride & 1) == 0) &&
             ((reinterpret_cast<uintptr_t>(a.topk) & 7) == 0));
  const bool vec_mask =
      (kMaxPerThread == 4)
          ? (vec_load && ((a.mask_stride & 3) == 0) &&
             ((reinterpret_cast<uintptr_t>(a.mask_out) & 3) == 0))
          : (vec_load && ((a.mask_stride & 1) == 0) &&
             ((reinterpret_cast<uintptr_t>(a.mask_out) & 1) == 0));

#pragma unroll
  for (int j = 0; j < kNextN; ++j) {
    const int row = row0 + j;
    const bool r_valid = row_valid[j];
    const int64_t row_base = static_cast<int64_t>(row) * a.topk_stride;
    const int64_t mask_row_base = static_cast<int64_t>(row) * a.mask_stride;
    const int64_t cand_row_base = static_cast<int64_t>(row) * a.cand_stride;

    if (row < a.num_tokens) {
      if constexpr (kMaxPerThread == 4) {
        if (vec_load) {
          const int4 loaded =
              *reinterpret_cast<const int4*>(a.topk + row_base + col_begin);
          t_vals[j][0] = loaded.x;
          t_vals[j][1] = loaded.y;
          t_vals[j][2] = loaded.z;
          t_vals[j][3] = loaded.w;
        } else {
#pragma unroll
          for (int i = 0; i < kMaxPerThread; ++i) {
            const int c = col_begin + i;
            t_vals[j][i] = (i < cols_per_thread && c < col_end)
                               ? a.topk[row_base + c]
                               : -1;
          }
        }
      } else {
        if (vec_load) {
          const int2 loaded =
              *reinterpret_cast<const int2*>(a.topk + row_base + col_begin);
          t_vals[j][0] = loaded.x;
          t_vals[j][1] = loaded.y;
        } else {
#pragma unroll
          for (int i = 0; i < kMaxPerThread; ++i) {
            const int c = col_begin + i;
            t_vals[j][i] = (i < cols_per_thread && c < col_end)
                               ? a.topk[row_base + c]
                               : -1;
          }
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < kMaxPerThread; ++i) {
        t_vals[j][i] = -1;
      }
    }

    uint32_t mask_pack = 0u;
    keep_local_mask[j] = 0u;
    keep_remote_mask[j] = 0u;
    local_cnt[j] = 0;

#pragma unroll
    for (int i = 0; i < kMaxPerThread; ++i) {
      local_slots[j][i] = kUnselected;
      const int c = col_begin + i;
      if (i >= cols_per_thread || c >= col_end) {
        continue;
      }
      const int32_t t = t_vals[j][i];
      const bool valid = r_valid && (t >= 0);
      const int32_t page = valid ? (t >> 4) : kUnselected;
      const int32_t t_off = valid ? (t & 15) : 0;
      const int32_t clamped = min(max(page, 0), a.max_pages - 1);
      const int32_t block = valid ? a.block_table[bt_row + clamped] : 0;
      bool remote = valid && (block < 0);
      int32_t slot = (block << 4) + t_off;

      if constexpr (kTokbuf) {
        if (remote && buffer_id >= 0) {
          ++remote_seen;
          uint32_t h = ukv_dpm_tokbuf_hash(t, a.tb_hash_bits);
          int hit = -1;
          if (compact_hash) {
            for (int n = 0; n < hash_size; ++n) {
              const uint32_t packed = s_hash_packed[h];
              if (packed == kPackedEmpty) {
                break;
              }
              if (static_cast<int32_t>(packed >> 12) == t) {
                hit = static_cast<int>(packed & kPackedSlotMask);
                break;
              }
              h = (h + 1) & (hash_size - 1);
            }
          } else {
            for (int n = 0; n < hash_size; ++n) {
              const int32_t key = s_hash_keys[h];
              if (key == t) {
                hit = s_hash_vals[h];
                break;
              }
              if (key == -1) {
                break;
              }
              h = (h + 1) & (hash_size - 1);
            }
          }
          if (hit >= 0) {
            ++hits;
            remote = false;
            const int32_t tb_blk =
                a.tb_blocks[static_cast<int64_t>(buffer_id) *
                                a.tb_blocks_per_id +
                            (hit >> 4)];
            slot = (tb_blk << 4) + (hit & 15);
            const int64_t entry = entry_base + hit;
            if constexpr (kLrfu) {
              const int32_t prev = atomicExch(&a.tb_last[entry], now);
              if (prev != now) {
                a.tb_score[entry] =
                    ukv_dpm_tokbuf_decayed(a.tb_score[entry], prev, now,
                                           a.tb_log2_decay) +
                    1.0f;
              }
            } else {
              a.tb_last[entry] = now;
            }
          }
        }
        if (remote && a.cand_out != nullptr) {
          a.cand_out[cand_row_base + c] = t;
        }
      }

      if (valid && remote) {
        if (page >= a.page_stride || page >= active_pages) {
          ukv_raise_fault(fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW, page);
        } else {
          keep_remote_mask[j] |= (1u << i);
          const int32_t w = page >> 1;
          const uint32_t b = 1u << (t_off + ((page & 1) << 4));
          if (w == pending_rm_word) {
            pending_rm_bits |= b;
          } else {
            if (pending_rm_word >= 0) {
              atomicOr(&s_row_masks_u32[pending_rm_word], pending_rm_bits);
            }
            pending_rm_word = w;
            pending_rm_bits = b;
          }
          const int32_t bw = page >> 5;
          const uint32_t bb = 1u << (page & 31);
          if (bw == pending_bm_word) {
            pending_bm_bits |= bb;
          } else {
            if (pending_bm_word >= 0) {
              atomicOr(&s_bits[pending_bm_word], pending_bm_bits);
            }
            pending_bm_word = bw;
            pending_bm_bits = bb;
          }
        }
      }

      if (vec_mask) {
        mask_pack |= (remote ? 1u : 0u) << (i * 8);
      } else if (row < a.num_tokens) {
        a.mask_out[mask_row_base + c] = remote ? 1 : 0;
      }

      if (valid && !remote) {
        if (hot_wb_active && page >= 0 && page < active_pages) {
          const int32_t w = page >> 1;
          const uint32_t b = 1u << (t_off + ((page & 1) << 4));
          if (w == pending_rm_word) {
            pending_rm_bits |= b;
          } else {
            if (pending_rm_word >= 0) {
              atomicOr(&s_row_masks_u32[pending_rm_word], pending_rm_bits);
            }
            pending_rm_word = w;
            pending_rm_bits = b;
          }
        }
        keep_local_mask[j] |= (1u << i);
        local_slots[j][i] = slot;
        ++local_cnt[j];
      }
    }
    if (vec_mask && row < a.num_tokens) {
      if constexpr (kMaxPerThread == 4) {
        *reinterpret_cast<uint32_t*>(a.mask_out + mask_row_base + col_begin) =
            mask_pack;
      } else {
        *reinterpret_cast<uint16_t*>(a.mask_out + mask_row_base + col_begin) =
            static_cast<uint16_t>(mask_pack);
      }
    }
  }
  if (pending_rm_word >= 0) {
    atomicOr(&s_row_masks_u32[pending_rm_word], pending_rm_bits);
  }
  if (pending_bm_word >= 0) {
    atomicOr(&s_bits[pending_bm_word], pending_bm_bits);
  }

  __syncthreads();

  // Phase 2: Compact miss pages from on-chip s_bits[] & s_row_masks32[]
  const uint32_t word =
      static_cast<int>(threadIdx.x) < active_words ? s_bits[threadIdx.x] : 0u;
  const int32_t w_bit_cnt = __popc(word);
  int32_t inclusive = w_bit_cnt;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) {
      inclusive += up;
    }
  }
  if (lane == 31) {
    s_warp_counts[warp] = inclusive;
  }
  __syncthreads();

  int32_t local_cursor = inclusive - w_bit_cnt;
  int32_t row_pages = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    local_cursor += w < warp ? s_warp_counts[w] : 0;
    row_pages += s_warp_counts[w];
  }

  int32_t req_whole = 0;
  int32_t req_part = 0;
  int32_t my_hot_swaps = 0;
  int32_t my_req_slot = -1;
  if (row_pages > 0) {
    if (word != 0u) {
      int32_t cur = local_cursor;
      for (uint32_t bits = word; bits != 0u; ++cur) {
        const int32_t page_id = static_cast<int32_t>(threadIdx.x) * 32 +
                                __ffs(static_cast<int>(bits)) - 1;
        bits &= bits - 1u;
        if (cur < kMaxCompactPages) {
          s_pages[cur] = page_id;
        }
      }
    }
    __syncthreads();

    for (int32_t i = threadIdx.x; i < row_pages; i += kThreads) {
      const int32_t page = s_pages[i];
      const uint32_t m16 = (a.full_pages < 0)
                               ? kFullMask16
                               : static_cast<uint32_t>(s_row_masks_u16[page]);
      s_masks16[i] = static_cast<uint16_t>(m16);
    }
    __syncthreads();
  }

  // Phase 2b (Hot-WB): update lazy-decay heat for ALL touched pages (local +
  // remote) and deterministically select up to K swaps, widening s_masks16[] to
  // 0xFFFF BEFORE grid.sync() computes whole-page staging slots!
  if (hot_wb_active) {
    if (request == 0 && threadIdx.x == 0) {
      *a.hot_swap_count = 0;
      if (a.hot_layer_fetch_seqs != nullptr) {
        if (multi_prod) {
          for (int p = 0; p < a.num_producers; ++p) {
            a.hot_layer_fetch_seqs[p] = a.multi_fetch_seqs[p];
          }
        } else {
          a.hot_layer_fetch_seqs[0] = a.fetch_seq;
        }
      }
    }
    if (any_valid) {
      my_req_slot = (a.hot_req_slot_ids != nullptr)
                        ? a.hot_req_slot_ids[request]
                        : request;
      if (my_req_slot >= 0 && my_req_slot < a.hot_max_req_slots) {
        int32_t prompt_pages = active_pages;
        if (a.hot_req_num_pages != nullptr) {
          prompt_pages = min(prompt_pages, a.hot_req_num_pages[request]);
        }
        prompt_pages = min(prompt_pages,
                           static_cast<int32_t>(a.hot_heat_req_stride));
        prompt_pages = min(prompt_pages, a.max_pages);
        if (prompt_pages > 0) {
          const int64_t heat_base =
              static_cast<int64_t>(a.layer_index) * a.hot_heat_layer_stride +
              static_cast<int64_t>(my_req_slot) * a.hot_heat_req_stride;
          const int32_t clamped_row_pages = min(row_pages, kMaxCompactPages);
          my_hot_swaps = ukv_dpm_hot_select_and_widen(
              s_row_masks_u16, s_pages, s_masks16, clamped_row_pages,
              a.block_table + bt_row, a.hot_page_heat_fp16 + heat_base,
              a.hot_page_last_step + heat_base, prompt_pages,
              a.hot_protected_sink_pages, a.hot_max_swaps, a.hot_rel_threshold,
              a.hot_decay, a.hot_step, a.hot_step_ptr, s_hot_swaps);
        }
      }
    }
  }

  if (row_pages > 0) {
    int32_t my_whole = 0;
    int32_t my_part = 0;
    for (int32_t i = threadIdx.x; i < row_pages; i += kThreads) {
      const uint32_t m16 = static_cast<uint32_t>(s_masks16[i]);
      if (m16 == kFullMask16) {
        ++my_whole;
      } else {
        my_part += __popc(m16);
      }
    }
    __syncthreads();
    // Overwrite s_row_masks_u16[page] with compact position `i` for O(1) map!
    // Separate pass after __syncthreads() avoids any read/write race on
    // adjacent uint16 halves.
    for (int32_t i = threadIdx.x; i < row_pages; i += kThreads) {
      s_row_masks_u16[s_pages[i]] = static_cast<uint16_t>(i);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      my_whole += __shfl_xor_sync(0xffffffffu, my_whole, offset);
      my_part += __shfl_xor_sync(0xffffffffu, my_part, offset);
    }
    if (lane == 0) {
      s_whole_totals[warp] = my_whole;
      s_part_totals[warp] = my_part;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        req_whole += s_whole_totals[w];
        req_part += s_part_totals[w];
      }
    }
  }

  if (threadIdx.x == 0) {
    a.stage_scratch[kStagePagesOff + request] = row_pages;
    a.stage_scratch[kStageWholeOff + request] = req_whole;
    a.stage_scratch[kStagePartOff + request] = req_part;
  }

  // Wait for slot availability AFTER grid.sync() only when slot_probe was
  // non-zero (overlapped with Phase 1+2 via Phase 0 early probe!).
  // Wait: checking before grid.sync() could stall if request r has row_pages==0
  // while another request r2 on the same producer has row_pages>0 (we only
  // know s_p_page_off[p] > 0 after grid.sync()). So only spin before
  // grid.sync() for the producer when row_pages > 0; AND after grid.sync(),
  // if this CTA's row_pages == 0 but s_p_page_off[my_prod] > 0, spin on
  // my_prod before writing prefill_request_ids/request_page_offsets!
  int32_t local_slot_veto = 0;
  if (threadIdx.x == 0 && publish && slot_probe != 0u) {
    if (multi_prod) {
      if (row_pages > 0 && my_prod_early >= 0 &&
          my_prod_early < a.num_producers &&
          a.multi_controls[my_prod_early] != nullptr) {
        FetchControl* const ctl = a.multi_controls[my_prod_early];
        int iters = 0;
        if (a.multi_push_rings[my_prod_early] != nullptr) {
          const uint32_t next_pseq = ctl->push_seq + 1u;
          while ((next_pseq - ukv_acquire_load_u32(&ctl->push_consumed_seq)) >
                 static_cast<uint32_t>(UKV_PUSH_RING_SLOTS)) {
            if (a.slot_wait_iters > 0 && ++iters > a.slot_wait_iters) {
              ukv_raise_fault(ctl, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
              local_slot_veto = 1;
              break;
            }
            __nanosleep(64);
          }
        } else {
          while (ukv_acquire_load_u32(&ctl->request_ready) != 0u) {
            if (a.slot_wait_iters > 0 && ++iters > a.slot_wait_iters) {
              ukv_raise_fault(ctl, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
              local_slot_veto = 1;
              break;
            }
            __nanosleep(64);
          }
        }
        slot_probe = 0u;
      }
    } else {
      int iters = 0;
      if (a.push_ring != nullptr) {
        const uint32_t next_pseq = a.control->push_seq + 1u;
        while ((next_pseq -
                ukv_acquire_load_u32(&a.control->push_consumed_seq)) >
               static_cast<uint32_t>(UKV_PUSH_RING_SLOTS)) {
          if (a.slot_wait_iters > 0 && ++iters > a.slot_wait_iters) {
            ukv_raise_fault(a.control, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
            local_slot_veto = 1;
            break;
          }
          __nanosleep(64);
        }
      } else {
        while (ukv_acquire_load_u32(&a.control->request_ready) != 0u) {
          if (a.slot_wait_iters > 0 && ++iters > a.slot_wait_iters) {
            ukv_raise_fault(a.control, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
            local_slot_veto = 1;
            break;
          }
          __nanosleep(64);
        }
      }
      slot_probe = 0u;
    }
  }
  if (threadIdx.x == 0) {
    a.stage_scratch[kStageUnstagedOff + request] = local_slot_veto;
    if (request == 0) {
      for (int p = 0; p < UKV_MAX_PRODUCERS + 1; ++p) {
        a.stage_scratch[kStageProdDoneOff + p] = 0;
      }
    }
  }

  cg::grid_group grid = cg::this_grid();
  grid.sync();

  const bool skip_plan_out = (a.flags & kDpmFlagSkipPlanOut) != 0u;
  if (num_requests <= 32) {
    if (warp == 0) {
      const bool active_r = (lane < num_requests);
      const int32_t rp = active_r ? a.stage_scratch[kStagePagesOff + lane] : 0;
      const int32_t rw = active_r ? a.stage_scratch[kStageWholeOff + lane] : 0;
      const int32_t rpt = active_r ? a.stage_scratch[kStagePartOff + lane] : 0;
      const int32_t veto =
          active_r ? a.stage_scratch[kStageUnstagedOff + lane] : 0;
      const int32_t prod =
          (active_r && multi_prod) ? a.req_producer_slots[lane] : -1;

      int32_t rp_incl = rp;
      int32_t rw_incl = rw;
      int32_t rpt_incl = rpt;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const int32_t up_rp = __shfl_up_sync(0xffffffffu, rp_incl, offset);
        const int32_t up_rw = __shfl_up_sync(0xffffffffu, rw_incl, offset);
        const int32_t up_rpt = __shfl_up_sync(0xffffffffu, rpt_incl, offset);
        if (lane >= offset) {
          rp_incl += up_rp;
          rw_incl += up_rw;
          rpt_incl += up_rpt;
        }
      }
      const int32_t total = __shfl_sync(0xffffffffu, rp_incl, num_requests - 1);
      const int32_t whole_total =
          __shfl_sync(0xffffffffu, rw_incl, num_requests - 1);
      const int32_t part_total =
          __shfl_sync(0xffffffffu, rpt_incl, num_requests - 1);
      const int32_t scan_begin =
          __shfl_sync(0xffffffffu, rp_incl - rp, request);
      const int32_t whole_before =
          __shfl_sync(0xffffffffu, rw_incl - rw, request);
      const int32_t part_before =
          __shfl_sync(0xffffffffu, rpt_incl - rpt, request);
      const int32_t any_veto = __any_sync(0xffffffffu, veto != 0) ? 1 : 0;

      int32_t my_prod = -1;
      int32_t my_pr = 0;
      int32_t my_p_base = 0;
      if (multi_prod) {
        const int32_t my_p_raw = __shfl_sync(0xffffffffu, prod, request);
        if (my_p_raw >= 0 && my_p_raw < a.num_producers &&
            a.multi_requests[my_p_raw] != nullptr) {
          my_prod = my_p_raw;
        }
        const uint32_t below_mask =
            (request == 0) ? 0u : ((1u << request) - 1u);
        for (int p = 0; p < a.num_producers; ++p) {
          const bool valid_p = (a.multi_requests[p] != nullptr);
          const bool match = active_r && valid_p && (prod == p);
          const uint32_t m_mask = __ballot_sync(0xffffffffu, match);
          const int32_t p_cnt = __popc(m_mask);
          int32_t p_pages = match ? rp : 0;
          int32_t p_pages_before = (match && lane < request) ? rp : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          p_pages = __reduce_add_sync(0xffffffffu, p_pages);
          p_pages_before = __reduce_add_sync(0xffffffffu, p_pages_before);
#else
  #pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            p_pages += __shfl_xor_sync(0xffffffffu, p_pages, offset);
            p_pages_before +=
                __shfl_xor_sync(0xffffffffu, p_pages_before, offset);
          }
#endif
          if (lane == 0) {
            s_p_req_cnt[p] = p_cnt;
            s_p_page_off[p] = p_pages;
          }
          if (p == my_prod) {
            my_pr = __popc(m_mask & below_mask);
            my_p_base = p_pages_before;
          }
        }
      }
      if (lane == 0) {
        const int32_t page_ovf = total > a.max_miss_pages ? 1 : 0;
        const int32_t begin = page_ovf ? 0 : scan_begin;
        const int32_t end = page_ovf ? 0 : scan_begin + row_pages;
        if (page_ovf && request == 0) {
          ukv_raise_fault(fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW, total);
        }
        if (!page_ovf && end > a.mask_capacity) {
          ukv_raise_fault(fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW, end);
        }
        if (!skip_plan_out) {
          a.offsets_out[request] = begin;
          if (request == num_requests - 1) {
            a.offsets_out[num_requests] = end;
          }
          if (request == 0 && a.total_out != nullptr) {
            *a.total_out = page_ovf ? 0 : total;
          }
        }
        const int64_t total_rows =
            static_cast<int64_t>(whole_total) * kPageBlock + part_total;
        const int32_t rows_ovf =
            (!page_ovf && total_rows > a.max_staging_rows) ? 1 : 0;
        if (rows_ovf && request == 0) {
          ukv_raise_fault(
              fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW,
              static_cast<int32_t>(min(total_rows, int64_t{INT32_MAX})));
        }
        s_meta[0] = whole_before;
        s_meta[1] = whole_total;
        s_meta[2] = part_before;
        s_meta[3] = part_total;
        s_meta[4] = page_ovf;
        s_meta[5] = rows_ovf;
        s_meta[6] = begin;
        s_meta[7] = end;
        s_meta[8] = my_prod;
        s_meta[9] = my_pr;
        s_meta[10] = my_p_base;
        s_meta[11] = (page_ovf || rows_ovf || any_veto) ? 1 : 0;
        s_meta[12] = total;
        s_meta[13] = s_meta[11];  // grid-uniform early skip flag for wire sync
      }
    }
  } else if (threadIdx.x == 0) {
    int32_t scan_begin = 0;
    int32_t total = 0;
    int32_t whole_before = 0;
    int32_t whole_total = 0;
    int32_t part_before = 0;
    int32_t part_total = 0;
    int32_t any_veto = 0;
    int32_t my_prod = -1;
    int32_t my_pr = 0;
    int32_t my_p_base = 0;
    if (multi_prod) {
      for (int p = 0; p < a.num_producers; ++p) {
        s_p_req_cnt[p] = 0;
        s_p_page_off[p] = 0;
      }
    }
    for (int r = 0; r < num_requests; ++r) {
      const int32_t rp = a.stage_scratch[kStagePagesOff + r];
      const int32_t rw = a.stage_scratch[kStageWholeOff + r];
      const int32_t rpt = a.stage_scratch[kStagePartOff + r];
      any_veto |= a.stage_scratch[kStageUnstagedOff + r];
      if (r < request) {
        scan_begin += rp;
        whole_before += rw;
        part_before += rpt;
      }
      total += rp;
      whole_total += rw;
      part_total += rpt;
      if (multi_prod) {
        const int p = a.req_producer_slots[r];
        if (p >= 0 && p < a.num_producers && a.multi_requests[p] != nullptr) {
          if (r == request) {
            my_prod = p;
            my_pr = s_p_req_cnt[p];
            my_p_base = s_p_page_off[p];
          }
          s_p_req_cnt[p] += 1;
          s_p_page_off[p] += rp;
        }
      }
    }
    const int32_t page_ovf = total > a.max_miss_pages ? 1 : 0;
    const int32_t begin = page_ovf ? 0 : scan_begin;
    const int32_t end = page_ovf ? 0 : scan_begin + row_pages;
    if (page_ovf && request == 0) {
      ukv_raise_fault(fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW, total);
    }
    if (!page_ovf && end > a.mask_capacity) {
      ukv_raise_fault(fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW, end);
    }
    if (!skip_plan_out) {
      a.offsets_out[request] = begin;
      if (request == num_requests - 1) {
        a.offsets_out[num_requests] = end;
      }
      if (request == 0 && a.total_out != nullptr) {
        *a.total_out = page_ovf ? 0 : total;
      }
    }
    const int64_t total_rows =
        static_cast<int64_t>(whole_total) * kPageBlock + part_total;
    const int32_t rows_ovf =
        (!page_ovf && total_rows > a.max_staging_rows) ? 1 : 0;
    if (rows_ovf && request == 0) {
      ukv_raise_fault(
          fault_ctl, UKV_FAULT_CAPACITY_OVERFLOW,
          static_cast<int32_t>(min(total_rows, int64_t{INT32_MAX})));
    }
    s_meta[0] = whole_before;
    s_meta[1] = whole_total;
    s_meta[2] = part_before;
    s_meta[3] = part_total;
    s_meta[4] = page_ovf;
    s_meta[5] = rows_ovf;
    s_meta[6] = begin;
    s_meta[7] = end;
    s_meta[8] = my_prod;
    s_meta[9] = my_pr;
    s_meta[10] = my_p_base;
    s_meta[11] = (page_ovf || rows_ovf || any_veto) ? 1 : 0;
    s_meta[12] = total;
    s_meta[13] = s_meta[11];  // grid-uniform early skip flag for wire sync
  }
  __syncthreads();

  const int32_t whole_before = s_meta[0];
  const int32_t whole_total = s_meta[1];
  const int32_t part_before = s_meta[2];
  const int32_t page_ovf = s_meta[4];
  const int32_t begin = s_meta[6];
  const int32_t end = s_meta[7];
  const int32_t my_prod = s_meta[8];
  const int32_t my_pr = s_meta[9];
  const int32_t my_p_base = s_meta[10];
  const int32_t raw_cnt = end - begin;
  const int32_t stop =
      static_cast<int32_t>(min(static_cast<int64_t>(end), a.mask_capacity));
  const int32_t active_cnt = max(0, stop - begin);

  // Compute staging_rows into s_rows_local[] BEFORE wire release (fast SMEM
  // scan)
  if (!page_ovf && active_cnt > 0) {
    const int32_t per = (active_cnt + kThreads - 1) / kThreads;
    const int32_t lo = min(active_cnt, static_cast<int32_t>(threadIdx.x) * per);
    const int32_t hi = min(active_cnt, lo + per);
    int32_t w_cnt = 0;
    int32_t p_cnt = 0;
    for (int32_t i = lo; i < hi; ++i) {
      const uint32_t m16 = s_masks16[i];
      if (m16 == kFullMask16) {
        ++w_cnt;
      } else {
        p_cnt += __popc(m16);
      }
    }
    int32_t w_incl = w_cnt;
    int32_t p_incl = p_cnt;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int32_t wu = __shfl_up_sync(0xffffffffu, w_incl, offset);
      const int32_t pu = __shfl_up_sync(0xffffffffu, p_incl, offset);
      if (lane >= offset) {
        w_incl += wu;
        p_incl += pu;
      }
    }
    if (lane == 31) {
      s_whole_totals[warp] = w_incl;
      s_part_totals[warp] = p_incl;
    }
    __syncthreads();
    int32_t w_off = whole_before + (w_incl - w_cnt);
    int32_t p_off = part_before + (p_incl - p_cnt);
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (w < warp) {
        w_off += s_whole_totals[w];
        p_off += s_part_totals[w];
      }
    }
    const int32_t row_area = whole_total * kPageBlock;
    for (int32_t i = lo; i < hi; ++i) {
      int32_t first;
      const uint32_t m16 = s_masks16[i];
      if (m16 == kFullMask16) {
        first = w_off * kPageBlock;
        ++w_off;
      } else {
        first = row_area + p_off;
        p_off += __popc(m16);
      }
      s_rows_local[i] = first;
    }
  }
  // Complete slot wait for any zero-page CTA whose producer HAS misses from
  // another request (only runs if slot_probe remained non-zero after Phase 2).
  if (threadIdx.x == 0 && publish && s_meta[11] == 0 && multi_prod &&
      slot_probe != 0u && my_prod >= 0 && s_p_page_off[my_prod] > 0 &&
      a.multi_controls[my_prod] != nullptr) {
    FetchControl* const ctl = a.multi_controls[my_prod];
    int iters = 0;
    if (a.multi_push_rings[my_prod] != nullptr) {
      const uint32_t next_pseq = ctl->push_seq + 1u;
      while ((next_pseq - ukv_acquire_load_u32(&ctl->push_consumed_seq)) >
             static_cast<uint32_t>(UKV_PUSH_RING_SLOTS)) {
        if (a.slot_wait_iters > 0 && ++iters > a.slot_wait_iters) {
          ukv_raise_fault(ctl, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
          s_meta[11] = 1;
          break;
        }
        __nanosleep(64);
      }
    } else {
      while (ukv_acquire_load_u32(&ctl->request_ready) != 0u) {
        if (a.slot_wait_iters > 0 && ++iters > a.slot_wait_iters) {
          ukv_raise_fault(ctl, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
          s_meta[11] = 1;
          break;
        }
        __nanosleep(64);
      }
    }
  }
  __syncthreads();
  // Note: if ANY CTA hit a late timeout here, block 0 checks a.stage_scratch
  // across all CTAs after the wire grid.sync() below before releasing!

  // PRIORITY: Write wire (P-local UkvPushRing or legacy FetchRequest) FIRST!
  if (publish && s_meta[11] == 0) {
    if (multi_prod) {
      if (my_prod >= 0 && s_p_page_off[my_prod] > 0) {
        UkvPushRing* const pr = a.multi_push_rings[my_prod];
        if (pr != nullptr) {
          const uint32_t next_pseq = a.multi_controls[my_prod]->push_seq + 1u;
          UkvPushSlot* const slot =
              &pr->slots[(next_pseq - 1u) & UKV_PUSH_RING_MASK];
          if (threadIdx.x == 0) {
            if (my_pr == 0) {
              slot->request_page_offsets[0] = 0u;
            }
            slot->prefill_request_ids[my_pr] = a.prefill_request_ids[request];
            slot->request_page_offsets[my_pr + 1] =
                static_cast<uint32_t>(my_p_base + raw_cnt);
          }
          for (int32_t i = threadIdx.x; i < raw_cnt; i += kThreads) {
            const int32_t g_idx = begin + i;
            const int32_t p_idx = my_p_base + i;
            const uint32_t srow =
                (g_idx < a.mask_capacity)
                    ? static_cast<uint32_t>(s_rows_local[i])
                    : 0u;
            const uint16_t m16 =
                (g_idx < a.mask_capacity) ? s_masks16[i] : uint16_t{0};
            slot->packed_pages[p_idx] =
                ukv_pack_push_page(static_cast<uint32_t>(s_pages[i]), srow, m16);
          }
        } else {
          FetchRequest* const req_p = a.multi_requests[my_prod];
          if (threadIdx.x == 0) {
            if (my_pr == 0) {
              req_p->request_page_offsets[0] = 0u;
            }
            req_p->prefill_request_ids[my_pr] = a.prefill_request_ids[request];
            req_p->request_page_offsets[my_pr + 1] =
                static_cast<uint32_t>(my_p_base + raw_cnt);
          }
          for (int32_t i = threadIdx.x; i < raw_cnt; i += kThreads) {
            const int32_t g_idx = begin + i;
            const int32_t p_idx = my_p_base + i;
            req_p->logical_page_ids[p_idx] = static_cast<uint32_t>(s_pages[i]);
            if (g_idx < a.mask_capacity) {
              req_p->row_masks[p_idx] =
                  static_cast<unsigned long long>(s_masks16[i]);
              req_p->staging_rows[p_idx] =
                  static_cast<uint32_t>(s_rows_local[i]);
            }
          }
        }
      }
    } else if (a.push_ring != nullptr) {
      const uint32_t next_pseq = a.control->push_seq + 1u;
      UkvPushSlot* const slot =
          &a.push_ring->slots[(next_pseq - 1u) & UKV_PUSH_RING_MASK];
      if (threadIdx.x == 0) {
        slot->request_page_offsets[request] = static_cast<uint32_t>(begin);
        if (request == num_requests - 1) {
          slot->request_page_offsets[num_requests] = static_cast<uint32_t>(end);
        }
        slot->prefill_request_ids[request] = a.prefill_request_ids[request];
      }
      for (int32_t i = threadIdx.x; i < raw_cnt; i += kThreads) {
        const int32_t g_idx = begin + i;
        const uint32_t srow = (g_idx < a.mask_capacity)
                                  ? static_cast<uint32_t>(s_rows_local[i])
                                  : 0u;
        const uint16_t m16 =
            (g_idx < a.mask_capacity) ? s_masks16[i] : uint16_t{0};
        slot->packed_pages[g_idx] =
            ukv_pack_push_page(static_cast<uint32_t>(s_pages[i]), srow, m16);
      }
    } else {
      if (threadIdx.x == 0) {
        a.request->request_page_offsets[request] = static_cast<uint32_t>(begin);
        if (request == num_requests - 1) {
          a.request->request_page_offsets[num_requests] =
              static_cast<uint32_t>(end);
        }
        a.request->prefill_request_ids[request] =
            a.prefill_request_ids[request];
      }
      for (int32_t i = threadIdx.x; i < raw_cnt; i += kThreads) {
        const int32_t g_idx = begin + i;
        a.request->logical_page_ids[g_idx] = static_cast<uint32_t>(s_pages[i]);
        if (g_idx < a.mask_capacity) {
          a.request->row_masks[g_idx] =
              static_cast<unsigned long long>(s_masks16[i]);
          a.request->staging_rows[g_idx] =
              static_cast<uint32_t>(s_rows_local[i]);
        }
      }
    }
  }

  // Per-producer atomic arrival release: eliminates the 2nd grid.sync()!
  // Each CTA writes its FetchRequest/UkvPushSlot slice above, executes
  // __syncthreads(), then thread 0 atomically increments its producer's arrival
  // counter with release semantics (or vetoes by adding kFusedVeto if a late
  // slot wait timed out). The last CTA for producer `p` writes the header
  // words, executes ONE __threadfence_system(), and fires st.release.sys right
  // away — without waiting for slower CTAs on other producers!
  if (follower_stamp_seq && s_meta[13] == 0 && request == 0) {
    // NVLS leader-only follower (TP1..K-1): P reads only TP0's FetchRequest
    // and broadcasts completion_seq to all K ranks. Stamp only this rank's
    // local FetchRequest::fetch_seq (target word for FlashMLA extra_kv_wait)
    // for producers that have miss pages — zero NVLink traffic, zero fence.
    if (multi_prod) {
      if (static_cast<int>(threadIdx.x) < a.num_producers) {
        const int p = static_cast<int>(threadIdx.x);
        if (s_p_page_off[p] > 0 && a.multi_requests[p] != nullptr) {
          a.multi_requests[p]->fetch_seq = a.multi_fetch_seqs[p];
        }
      }
    } else if (threadIdx.x == 0 && s_meta[12] > 0) {
      a.request->fetch_seq = a.fetch_seq;
    }
  }
  const bool need_wire_sync = publish && (s_meta[13] == 0);
  if (need_wire_sync) {
    __syncthreads();
    if (threadIdx.x == 0) {
      if (multi_prod) {
        if (my_prod >= 0 && s_p_page_off[my_prod] > 0 &&
            a.multi_requests[my_prod] != nullptr &&
            a.multi_controls[my_prod] != nullptr) {
          const uint32_t inc = (s_meta[11] != 0) ? kFusedVeto : 1u;
          const uint32_t expected = static_cast<uint32_t>(s_p_req_cnt[my_prod]);
          uint32_t* const done_ptr = reinterpret_cast<uint32_t*>(
              a.stage_scratch + kStageProdDoneOff + my_prod);
          const uint32_t prev = ukv_acq_rel_add_u32(done_ptr, inc);
          if (prev + inc == expected) {
            FetchRequest* const req_p = a.multi_requests[my_prod];
            FetchControl* const ctl_p = a.multi_controls[my_prod];
            UkvPushRing* const pr = a.multi_push_rings[my_prod];
            if (pr != nullptr) {
              const uint32_t next_pseq = ctl_p->push_seq + 1u;
              UkvPushSlot* const slot =
                  &pr->slots[(next_pseq - 1u) & UKV_PUSH_RING_MASK];
              slot->fetch_seq = a.multi_fetch_seqs[my_prod];
              slot->layer_index = a.layer_index;
              slot->request_count = expected;
              slot->staging_slot_base = a.staging_slot_base;
              slot->total_pages = static_cast<uint32_t>(s_p_page_off[my_prod]);
              req_p->fetch_seq = a.multi_fetch_seqs[my_prod];
              ctl_p->push_seq = next_pseq;
              __threadfence_system();
              ukv_release_store_u32(&slot->publish_seq, next_pseq);
            } else {
              req_p->request_count = expected;
              req_p->layer_index = a.layer_index;
              req_p->fetch_seq = a.multi_fetch_seqs[my_prod];
              req_p->staging_slot_base = a.staging_slot_base;
              __threadfence_system();
              ukv_release_store_u32(&ctl_p->request_ready, 1u);
            }
            if (my_prod == 0) {
              ukv_debug_stamp(a.debug_ts, 9);
            }
          }
        }
      } else {
        const uint32_t inc = (s_meta[11] != 0) ? kFusedVeto : 1u;
        const uint32_t expected = static_cast<uint32_t>(num_requests);
        uint32_t* const done_ptr =
            reinterpret_cast<uint32_t*>(a.stage_scratch + kStageProdDoneOff);
        const uint32_t prev = ukv_acq_rel_add_u32(done_ptr, inc);
        if (prev + inc == expected) {
          if (a.push_ring != nullptr) {
            const uint32_t next_pseq = a.control->push_seq + 1u;
            UkvPushSlot* const slot =
                &a.push_ring->slots[(next_pseq - 1u) & UKV_PUSH_RING_MASK];
            slot->fetch_seq = a.fetch_seq;
            slot->layer_index = a.layer_index;
            slot->request_count = expected;
            slot->staging_slot_base = a.staging_slot_base;
            slot->total_pages = static_cast<uint32_t>(s_meta[12]);
            a.request->fetch_seq = a.fetch_seq;
            a.control->push_seq = next_pseq;
            __threadfence_system();
            ukv_release_store_u32(&slot->publish_seq, next_pseq);
          } else {
            a.request->request_count = expected;
            a.request->layer_index = a.layer_index;
            a.request->fetch_seq = a.fetch_seq;
            a.request->staging_slot_base = a.staging_slot_base;
            __threadfence_system();
            ukv_release_store_u32(&a.control->request_ready, 1u);
          }
          ukv_debug_stamp(a.debug_ts, 9);
        }
      }
    }
  }

  // =========================================================================
  // Phase 3 (100% INSIDE Producer TMA flight shadow!):
  //   1. Optional local plan buffers (skipped when kDpmFlagSkipPlanOut is set)
  //   2. O(1) staging map (staging_token_indices, staging_token_counts)
  //   3. Compact global_out & len_out + optional tail fill & tokbuf stats
  // =========================================================================
  if (!skip_plan_out && !page_ovf && raw_cnt > 0) {
    for (int32_t i = threadIdx.x; i < raw_cnt; i += kThreads) {
      const int32_t g_idx = begin + i;
      a.page_ids_out[g_idx] = s_pages[i];
      if (g_idx < stop) {
        const uint32_t m16 = s_masks16[i];
        a.masks_out[g_idx] = static_cast<unsigned long long>(m16);
        a.whole_out[g_idx] = (m16 == kFullMask16) ? 1 : 0;
        a.rows_out[g_idx] = s_rows_local[i];
      }
    }
  }

  // Map remote tokens in O(1) via s_row_masks_u16[page] (= compact pos i) ->
  // s_rows_local[pos] + popc(s_masks16[pos] & ((1u << off) - 1u)), and
  // compact both global_out (local) and staging_token_indices (remote) per row.
  const int32_t slot_row_base =
      static_cast<int32_t>(a.staging_slot_base) * kPageBlock;

  // Phase 3b (Hot-WB): emit accepted swap records into layer_swap_buf[L & 1]
  // inside Producer TMA flight shadow (zero critical-path overhead!).
  if (hot_wb_active && my_hot_swaps > 0 && s_meta[11] == 0 && !page_ovf &&
      threadIdx.x == 0) {
    const int32_t prod_slot = multi_prod ? my_prod : 0;
    if (prod_slot >= 0 && prod_slot < UKV_MAX_PRODUCERS) {
      const int32_t out_base = atomicAdd(a.hot_swap_count, my_hot_swaps);
      const uint64_t pref_id = a.prefill_request_ids[request];
      const uint32_t req_gen =
          (a.hot_req_gens != nullptr) ? a.hot_req_gens[request] : 0u;
      for (int32_t k = 0; k < my_hot_swaps; ++k) {
        if (out_base + k < a.hot_swap_capacity) {
          UkvHotSwapRecord rec{};
          rec.prefill_request_id = pref_id;
          rec.request_generation = req_gen;
          rec.req_bt_row = req;
          rec.req_slot_id = my_req_slot;
          rec.producer_slot = prod_slot;
          rec.victim_logical_page = s_hot_swaps[k].vic_page;
          rec.incoming_logical_page = s_hot_swaps[k].in_page;
          rec.victim_phys_block = s_hot_swaps[k].vic_blk;
          rec.staging_row_offset =
              slot_row_base + s_rows_local[s_hot_swaps[k].in_pos];
          a.hot_swap_buf[out_base + k] = rec;
        }
      }
    }
  }
  const bool emit_tb_stats = (a.flags & kDpmFlagSkipTbStats) == 0u;
#pragma unroll
  for (int j = 0; j < kNextN; ++j) {
    const int row = row0 + j;
    const bool r_valid = row_valid[j];
    const int64_t global_row_base =
        static_cast<int64_t>(row) * a.global_stride;
    const int64_t map_row_base = static_cast<int64_t>(row) * a.map_stride;
    int32_t remote_mapped[kMaxPerThread];
    int32_t remote_cnt = 0;
#pragma unroll
    for (int i = 0; i < kMaxPerThread; ++i) {
      remote_mapped[i] = kUnselected;
      if ((keep_remote_mask[j] & (1u << i)) != 0u) {
        const int32_t t = t_vals[j][i];
        const int32_t page = t >> 4;
        const int32_t off = t & 15;
        if (page_ovf) {
          ukv_raise_fault(fault_ctl, UKV_FAULT_PAGE_NOT_IN_PLAN, page);
          keep_remote_mask[j] &= ~(1u << i);
        } else {
          const int32_t pos = static_cast<int32_t>(s_row_masks_u16[page]);
          if (pos >= active_cnt) {
            ukv_raise_fault(fault_ctl, UKV_FAULT_PAGE_NOT_IN_PLAN, page);
            keep_remote_mask[j] &= ~(1u << i);
          } else {
            const uint32_t m16 = s_masks16[pos];
            const int32_t staged_row = __popc(m16 & ((1u << off) - 1u));
            remote_mapped[i] = slot_row_base + s_rows_local[pos] + staged_row;
            ++remote_cnt;
          }
        }
      }
    }

    int32_t loc_incl = local_cnt[j];
    int32_t rem_incl = remote_cnt;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int32_t lu = __shfl_up_sync(0xffffffffu, loc_incl, offset);
      const int32_t ru = __shfl_up_sync(0xffffffffu, rem_incl, offset);
      if (lane >= offset) {
        loc_incl += lu;
        rem_incl += ru;
      }
    }
    if (lane == 31) {
      s_warp_counts[warp] = loc_incl;
      s_whole_totals[warp] = rem_incl;
    }
    if constexpr (kTokbuf) {
      if (j == kNextN - 1 && emit_tb_stats && buffer_id >= 0) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          remote_seen += __shfl_xor_sync(0xffffffffu, remote_seen, offset);
          hits += __shfl_xor_sync(0xffffffffu, hits, offset);
        }
        if (lane == 0) {
          s_part_totals[warp] = (remote_seen << 16) | (hits & 0xFFFF);
        }
      }
    }
    __syncthreads();

    int32_t loc_pos = loc_incl - local_cnt[j];
    int32_t loc_total = 0;
    int32_t rem_pos = rem_incl - remote_cnt;
    int32_t rem_total = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const int32_t lv = s_warp_counts[w];
      const int32_t rv = s_whole_totals[w];
      loc_pos += w < warp ? lv : 0;
      loc_total += lv;
      rem_pos += w < warp ? rv : 0;
      rem_total += rv;
    }

    if (row < a.num_tokens) {
#pragma unroll
      for (int i = 0; i < kMaxPerThread; ++i) {
        if ((keep_local_mask[j] & (1u << i)) != 0u) {
          a.global_out[global_row_base + loc_pos] = local_slots[j][i];
          ++loc_pos;
        }
        if ((keep_remote_mask[j] & (1u << i)) != 0u) {
          a.staging_token_indices[map_row_base + rem_pos] = remote_mapped[i];
          ++rem_pos;
        }
      }
      if ((a.flags & kDpmFlagSkipTailFill) == 0u) {
        for (int c = loc_total + static_cast<int>(threadIdx.x); c < width;
             c += kThreads) {
          a.global_out[global_row_base + c] = kUnselected;
        }
        for (int c = rem_total + static_cast<int>(threadIdx.x); c < width;
             c += kThreads) {
          a.staging_token_indices[map_row_base + c] = kUnselected;
        }
      }
      if (threadIdx.x == 0) {
        a.len_out[row] = r_valid ? loc_total : 0;
        a.staging_token_counts[row] = r_valid ? rem_total : 0;
      }
    }
    if constexpr (kTokbuf) {
      if (j == kNextN - 1 && threadIdx.x == 0 && emit_tb_stats &&
          buffer_id >= 0) {
        int32_t total_remote = 0;
        int32_t total_hits = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          const int32_t packed = s_part_totals[w];
          total_remote += packed >> 16;
          total_hits += packed & 0xFFFF;
        }
        unsigned long long* stats = a.tb_stats + a.tb_layer * kDpmNumStats;
        atomicAdd(&stats[kDpmStatRemoteTokens],
                  static_cast<unsigned long long>(total_remote));
        atomicAdd(&stats[kDpmStatHits],
                  static_cast<unsigned long long>(total_hits));
        atomicAdd(&stats[kDpmStatDetectRows],
                  static_cast<unsigned long long>(valid_rows_cnt));
      }
    }
    if constexpr (kNextN > 1) {
      if (j + 1 < kNextN) {
        __syncthreads();
      }
    }
  }
}

// Phase 2: Anchored inside [wait_completion_L] on wb_stream (8-16 CTAs,
// 256 threads/CTA, zero grid.sync(), zero wave quantization with FlashMLA_L).
// For each swap entry i of layer L-1 (assigned round-robin to CTA i % gridDim.x):
//   - Step 2a (ONLY if wb_push_rings[p] != nullptr, i.e., owner_tp for P_p):
//       copy victim page kv_cache[L-1, victim_phys_block] -> P_p wb_slot->payloads[my_idx]
//       via coalesced posted NVLink uint4 stores; __syncthreads();
//   - Step 2b (ALL TP ranks):
//       copy promoted whole page staging[p][staging_row_offset] -> kv_cache[L-1, victim_phys_block]
//       via pure local HBM->HBM uint4 copy; __syncthreads();
//   - Step 2c (ALL TP ranks, thread 0):
//       block_table[req_bt_row, victim_logical_page] = -1;
//       block_table[req_bt_row, incoming_logical_page] = victim_phys_block;
// At kernel exit, the last CTA rings st.release.sys(&wb_slot->publish_seq, next_seq)
// for each owned producer p with my_cnt[p] > 0.
struct UkvHotSwapPushArgs {
  const UkvHotSwapRecord* swap_buf;
  const int32_t* swap_count;
  const uint32_t* prev_layer_fetch_seqs;  // [UKV_MAX_PRODUCERS] or nullptr
  uint8_t* kv_cache_base;
  uint64_t kv_block_stride_bytes;
  uint32_t page_bytes;
  uint32_t row_bytes;
  int32_t* block_table;
  int64_t block_table_stride;
  int num_producers;
  uint32_t layer_index;
  const uint8_t* staging_bases[UKV_MAX_PRODUCERS];
  UkvWritebackPushRing* wb_push_rings[UKV_MAX_PRODUCERS];
  FetchControl* controls[UKV_MAX_PRODUCERS];
  uint32_t* wb_scratch;  // [UKV_MAX_PRODUCERS] arrival counters (zeroed at init)
  int slot_wait_iters;
  int swap_capacity;
};

__global__ __launch_bounds__(256) void ukv_hot_swap_and_push_wb_kernel(
    const __grid_constant__ UkvHotSwapPushArgs a) {
  constexpr int kMaxOrder = 256;
  __shared__ int32_t s_raw_n;
  __shared__ int8_t s_prod_of[kMaxOrder];
  __shared__ int32_t s_prod_cnt[UKV_MAX_PRODUCERS];
  __shared__ uint32_t s_next_seq[UKV_MAX_PRODUCERS];
  __shared__ int32_t s_slot_fault[UKV_MAX_PRODUCERS];
  // Reorder entries so all owned-producer pushes come first -> all wb_ctas
  // participate equally in NVLink TX with zero grid.sync()!
  __shared__ uint16_t s_order_idx[kMaxOrder];
  __shared__ uint16_t s_order_my_idx[kMaxOrder];
  __shared__ int32_t s_order_len;

  if (threadIdx.x == 0) {
    int32_t raw_n = ukv_ldg_cg_s32(a.swap_count);
    if (raw_n < 0) raw_n = 0;
    if (raw_n > a.swap_capacity) raw_n = a.swap_capacity;
    if (raw_n > kMaxOrder) raw_n = kMaxOrder;
    s_raw_n = raw_n;
  }
  __syncthreads();

  const int32_t raw_n = s_raw_n;
  if (raw_n <= 0) {
    return;
  }

  // Parallel load of all producer_slot values into SMEM (1 memory wave!)
  if (static_cast<int32_t>(threadIdx.x) < raw_n) {
    s_prod_of[threadIdx.x] =
        static_cast<int8_t>(a.swap_buf[threadIdx.x].producer_slot);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    for (int p = 0; p < UKV_MAX_PRODUCERS; ++p) {
      s_prod_cnt[p] = 0;
      s_next_seq[p] = 0u;
      s_slot_fault[p] = 0;
    }
    int32_t owned_cnt = 0;
    int32_t other_cnt = 0;
    int32_t seen_p[UKV_MAX_PRODUCERS] = {0, 0, 0, 0};
    for (int32_t i = 0; i < raw_n; ++i) {
      const int32_t p = static_cast<int32_t>(s_prod_of[i]);
      if (p < 0 || p >= a.num_producers) continue;
      const int32_t rank = seen_p[p]++;
      if (rank >= UKV_WB_PUSH_MAX_ENTRIES) continue;
      ++s_prod_cnt[p];
      if (a.wb_push_rings[p] != nullptr) {
        s_order_idx[owned_cnt] = static_cast<uint16_t>(i);
        s_order_my_idx[owned_cnt] = static_cast<uint16_t>(rank);
        ++owned_cnt;
      }
    }
    int32_t seen_p2[UKV_MAX_PRODUCERS] = {0, 0, 0, 0};
    for (int32_t i = 0; i < raw_n; ++i) {
      const int32_t p = static_cast<int32_t>(s_prod_of[i]);
      if (p < 0 || p >= a.num_producers) continue;
      const int32_t rank = seen_p2[p]++;
      if (rank >= UKV_WB_PUSH_MAX_ENTRIES) continue;
      if (a.wb_push_rings[p] == nullptr) {
        s_order_idx[owned_cnt + other_cnt] = static_cast<uint16_t>(i);
        s_order_my_idx[owned_cnt + other_cnt] = static_cast<uint16_t>(rank);
        ++other_cnt;
      }
    }
    for (int p = 0; p < a.num_producers; ++p) {
      if (a.wb_push_rings[p] != nullptr && s_prod_cnt[p] > 0 &&
          a.controls[p] != nullptr) {
        FetchControl* const ctl = a.controls[p];
        const uint32_t next_seq = ctl->wb_push_seq + 1u;
        s_next_seq[p] = next_seq;
        int iters = 0;
        while ((next_seq - ukv_acquire_load_u32(&ctl->wb_consumed_seq)) >
               static_cast<uint32_t>(UKV_WB_PUSH_RING_SLOTS)) {
          if (ukv_acquire_load_u32(
                  reinterpret_cast<const uint32_t*>(&ctl->fault_code)) !=
              static_cast<uint32_t>(UKV_FAULT_NONE)) {
            s_slot_fault[p] = 1;
            break;
          }
          if (a.slot_wait_iters > 0 && ++iters > a.slot_wait_iters) {
            ukv_raise_fault(ctl, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
            s_slot_fault[p] = 1;
            break;
          }
          __nanosleep(32);
        }
      }
    }
    s_order_len = owned_cnt + other_cnt;
  }
  __syncthreads();

  const int32_t n = s_order_len;
  if (n <= 0) {
    return;
  }

  const uint32_t n_vecs = a.page_bytes >> 4;
  bool did_push_any = false;

  for (int32_t ord = static_cast<int32_t>(blockIdx.x); ord < n;
       ord += static_cast<int32_t>(gridDim.x)) {
    const int32_t i = static_cast<int32_t>(s_order_idx[ord]);
    const int32_t my_idx = static_cast<int32_t>(s_order_my_idx[ord]);
    const UkvHotSwapRecord rec = a.swap_buf[i];
    const int32_t p = rec.producer_slot;

    uint8_t* const kv_dst =
        a.kv_cache_base +
        static_cast<uint64_t>(rec.victim_phys_block) * a.kv_block_stride_bytes;

    // Step 2a (ONLY on owner_tp where wb_push_rings[p] != nullptr):
    // Push victim page KV -> P_p's wb_slot->payloads[my_idx] over NVLink.
    if (a.wb_push_rings[p] != nullptr && s_slot_fault[p] == 0) {
      const uint32_t slot_idx = (s_next_seq[p] - 1u) & UKV_WB_PUSH_RING_MASK;
      UkvWbPushSlot* const wb_slot = &a.wb_push_rings[p]->slots[slot_idx];
      if (threadIdx.x == 0) {
        UkvWbPushEntry ent{};
        ent.prefill_request_id = rec.prefill_request_id;
        ent.request_generation = rec.request_generation;
        ent.victim_logical_page_id =
            static_cast<uint32_t>(rec.victim_logical_page);
        ent.incoming_logical_page_id =
            static_cast<uint32_t>(rec.incoming_logical_page);
        wb_slot->entries[my_idx] = ent;
      }
      const uint4* __restrict__ src_kv =
          reinterpret_cast<const uint4*>(kv_dst);
      uint4* __restrict__ dst_wb = reinterpret_cast<uint4*>(
          wb_slot->payloads +
          static_cast<size_t>(my_idx) * UKV_WB_PUSH_PAGE_BYTES);
#pragma unroll 4
      for (uint32_t v = threadIdx.x; v < n_vecs; v += blockDim.x) {
        dst_wb[v] = src_kv[v];
      }
      did_push_any = true;
      __syncthreads();
    }

    // Step 2b (ALL TP ranks): Promote whole page staging[p] -> kv_cache[victim_phys_block].
    const uint4* __restrict__ src_stg = reinterpret_cast<const uint4*>(
        a.staging_bases[p] +
        static_cast<uint64_t>(rec.staging_row_offset) * a.row_bytes);
    uint4* __restrict__ dst_kv = reinterpret_cast<uint4*>(kv_dst);
#pragma unroll 4
    for (uint32_t v = threadIdx.x; v < n_vecs; v += blockDim.x) {
      dst_kv[v] = src_stg[v];
    }
    __syncthreads();

    // Step 2c (ALL TP ranks, thread 0): Update GPU block_table in place.
    if (threadIdx.x == 0) {
      int32_t* const bt_row =
          a.block_table +
          static_cast<int64_t>(rec.req_bt_row) * a.block_table_stride;
      bt_row[rec.victim_logical_page] = -1;
      bt_row[rec.incoming_logical_page] = rec.victim_phys_block;
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    if (did_push_any) {
      ukv_fence_acq_rel_sys();
    }
    for (int p = 0; p < a.num_producers; ++p) {
      if (a.wb_push_rings[p] != nullptr && s_prod_cnt[p] > 0 &&
          a.controls[p] != nullptr && s_slot_fault[p] == 0) {
        const uint32_t arrived =
            ukv_acq_rel_gpu_add_u32(&a.wb_scratch[p], 1u) + 1u;
        if (arrived == gridDim.x) {
          a.wb_scratch[p] = 0u;
          const uint32_t next_seq = s_next_seq[p];
          const uint32_t slot_idx = (next_seq - 1u) & UKV_WB_PUSH_RING_MASK;
          UkvWbPushSlot* const wb_slot = &a.wb_push_rings[p]->slots[slot_idx];
          wb_slot->layer_index = a.layer_index;
          wb_slot->entry_count = static_cast<uint32_t>(s_prod_cnt[p]);
          wb_slot->required_fetch_seq =
              (a.prev_layer_fetch_seqs != nullptr)
                  ? ukv_ldg_cg_u32(&a.prev_layer_fetch_seqs[p])
                  : 0u;
          a.controls[p]->wb_push_seq = next_seq;
          ukv_release_store_u32(&wb_slot->publish_seq, next_seq);
        }
      }
    }
  }
}

int64_t ukv_hot_swap_record_bytes() {
  return static_cast<int64_t>(sizeof(UkvHotSwapRecord));
}

void ukv_hot_swap_and_push_wb(
    const torch::Tensor& swap_buf, const torch::Tensor& swap_count,
    const torch::Tensor& kv_cache, const torch::Tensor& block_table,
    int64_t layer_index, const std::vector<int64_t>& staging_ptrs,
    const std::vector<int64_t>& wb_push_ring_ptrs,
    const std::vector<int64_t>& control_ptrs, const torch::Tensor& wb_scratch,
    const c10::optional<torch::Tensor>& prev_layer_fetch_seqs,
    int64_t page_bytes, int64_t row_bytes, int64_t wb_ctas,
    int64_t slot_wait_iters) {
  TORCH_CHECK(swap_buf.is_cuda() && swap_buf.is_contiguous(),
              "swap_buf must be contiguous CUDA tensor");
  const int64_t cap =
      (swap_buf.numel() * swap_buf.element_size()) / sizeof(UkvHotSwapRecord);
  TORCH_CHECK(cap > 0, "swap_buf too small to hold UkvHotSwapRecord");
  TORCH_CHECK(swap_count.is_cuda() && swap_count.is_contiguous() &&
                  swap_count.scalar_type() == torch::kInt32 &&
                  swap_count.numel() >= 1,
              "swap_count must be contiguous CUDA int32");
  TORCH_CHECK(kv_cache.is_cuda() && kv_cache.dim() >= 2,
              "kv_cache must be CUDA tensor [num_blocks, ...]");
  TORCH_CHECK(block_table.is_cuda() && block_table.dim() == 2 &&
                  block_table.scalar_type() == torch::kInt32 &&
                  block_table.stride(1) == 1,
              "block_table must be CUDA int32 [reqs, max_pages]");
  TORCH_CHECK(wb_scratch.is_cuda() && wb_scratch.is_contiguous() &&
                  wb_scratch.scalar_type() == torch::kInt32 &&
                  wb_scratch.numel() >= UKV_MAX_PRODUCERS,
              "wb_scratch must be contiguous CUDA int32 with >= UKV_MAX_PRODUCERS elements");
  const int n_prod = static_cast<int>(staging_ptrs.size());
  TORCH_CHECK(n_prod >= 1 && n_prod <= UKV_MAX_PRODUCERS &&
                  static_cast<int>(wb_push_ring_ptrs.size()) == n_prod &&
                  static_cast<int>(control_ptrs.size()) == n_prod,
              "staging_ptrs, wb_push_ring_ptrs, control_ptrs length mismatch");
  TORCH_CHECK(page_bytes > 0 && (page_bytes % 16) == 0 &&
                  page_bytes <= static_cast<int64_t>(UKV_WB_PUSH_PAGE_BYTES),
              "invalid page_bytes: ", page_bytes);
  TORCH_CHECK(row_bytes > 0 && (row_bytes % 16) == 0,
              "invalid row_bytes: ", row_bytes);

  UkvHotSwapPushArgs a{};
  a.swap_buf =
      reinterpret_cast<const UkvHotSwapRecord*>(swap_buf.const_data_ptr());
  a.swap_count = swap_count.const_data_ptr<int32_t>();
  a.prev_layer_fetch_seqs =
      prev_layer_fetch_seqs.has_value()
          ? reinterpret_cast<const uint32_t*>(
                prev_layer_fetch_seqs->const_data_ptr<int32_t>())
          : nullptr;
  a.kv_cache_base = reinterpret_cast<uint8_t*>(kv_cache.data_ptr());
  a.kv_block_stride_bytes =
      static_cast<uint64_t>(kv_cache.stride(0) * kv_cache.element_size());
  TORCH_CHECK(a.kv_block_stride_bytes >= static_cast<uint64_t>(page_bytes) &&
                  (a.kv_block_stride_bytes % 16) == 0,
              "kv_cache block stride must be 16B aligned and >= page_bytes");
  a.page_bytes = static_cast<uint32_t>(page_bytes);
  a.row_bytes = static_cast<uint32_t>(row_bytes);
  a.block_table = block_table.data_ptr<int32_t>();
  a.block_table_stride = block_table.stride(0);
  a.num_producers = n_prod;
  a.layer_index = static_cast<uint32_t>(layer_index);
  for (int p = 0; p < UKV_MAX_PRODUCERS; ++p) {
    a.staging_bases[p] =
        (p < n_prod) ? reinterpret_cast<const uint8_t*>(staging_ptrs[p])
                     : nullptr;
    a.wb_push_rings[p] =
        (p < n_prod)
            ? reinterpret_cast<UkvWritebackPushRing*>(wb_push_ring_ptrs[p])
            : nullptr;
    a.controls[p] =
        (p < n_prod) ? reinterpret_cast<FetchControl*>(control_ptrs[p])
                     : nullptr;
  }
  a.wb_scratch = reinterpret_cast<uint32_t*>(wb_scratch.data_ptr<int32_t>());
  a.slot_wait_iters = static_cast<int>(slot_wait_iters);
  a.swap_capacity = static_cast<int>(cap);

  const int ctas =
      static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(wb_ctas, 16)));
  ukv_hot_swap_and_push_wb_kernel<<<ctas, 256, 0,
                                    at::cuda::getCurrentCUDAStream()>>>(a);
  CHECK_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Phase B-1 publish flags
//
// The flag for one layer slot means "the publish + map kernel pair for this
// layer has produced all its outputs (request block, remote_indices,
// remote_lens) and they are visible to the fused graph". The map kernel is
// multi-block, so the release is a separate single-thread kernel launched
// right after it on the publish stream: stream order is the cross-block
// join, and the release store then publishes every prior write.
// ---------------------------------------------------------------------------

__global__ void ukv_release_publish_flag_kernel(uint32_t* flag_slot) {
  ukv_release_store_u32(flag_slot, 1u);
}

// In-graph wait node: spin until the flag flips to 1. Bounded; on timeout
// writes the local fault word (device memory, read back by the host at the
// step's fault-observation point) instead of trapping, so a CUDA-graph
// replay poisons neither the context nor the producer session.
__global__ void ukv_spin_publish_flag_kernel(uint32_t* flag_slot,
                                             int64_t timeout_iters,
                                             uint32_t* fault_word) {
  int64_t iters = 0;
  while (ukv_acquire_load_u32(flag_slot) == 0u) {
    if (++iters > timeout_iters) {
      if (fault_word != nullptr) {
        atomicExch(fault_word,
                   static_cast<uint32_t>(UKV_FAULT_LOCAL_PUBLISH_TIMEOUT));
        __threadfence();
      }
      return;
    }
    __nanosleep(64);
  }
}

// In-graph reset node, ordered after the remote tail: the next step's
// publish may only rewrite this slot after the consumed-event chain covers
// this replay (plan §1), so a plain store suffices.
__global__ void ukv_reset_publish_flag_kernel(uint32_t* flag_slot) {
  *reinterpret_cast<volatile uint32_t*>(flag_slot) = 0u;
}

// ---------------------------------------------------------------------------
// §13 Decode-side waits, run on the GPU so no Python polling is involved
// ---------------------------------------------------------------------------

__global__ void ukv_wait_request_slot_kernel(FetchControl* __restrict__ control,
                                             int timeout_iters) {
  // A timeout here just means "give up on this slot" — trapping would poison
  // this process's whole CUDA context for a condition local to one wait.
  int iters = 0;
  while (ukv_acquire_load_u32(&control->request_ready) != 0u) {
    if (timeout_iters > 0 && ++iters > timeout_iters) {
      ukv_raise_fault(control, UKV_FAULT_DECODE_SLOT_TIMEOUT, iters);
      return;
    }
    __nanosleep(64);
  }
}

// Completions are in fetch order on one session, so a fetch has landed once
// completion_seq reached it. Waiters that run late (the admission worker's
// fetch-landed edge can trail the main stream by several layers) would never
// see an exact match after later fetches completed.
__device__ __forceinline__ bool ukv_completion_reached(uint32_t completed,
                                                       uint32_t fetch_seq) {
  return static_cast<int32_t>(completed - fetch_seq) >= 0;
}

__global__ void ukv_wait_completion_kernel(FetchControl* __restrict__ control,
                                           uint32_t fetch_seq,
                                           int timeout_iters,
                                           uint64_t* debug_ts) {
  ukv_debug_stamp(debug_ts, 12);
  // Slot 14: first moment this consumer sees the producer claim the slot
  // (request_ready flipped to 0). Splits wake+flight from producer work.
  if (debug_ts != nullptr) {
    while (ukv_acquire_load_u32(&control->request_ready) != 0u &&
           control->fault_code == UKV_FAULT_NONE) {
      __nanosleep(64);
    }
    ukv_debug_stamp(debug_ts, 14);
  }
  // A fault observed here was raised by the *other* process (producer or
  // decode) sharing this control block over CUDA IPC. Returning lets that
  // fault propagate through the ordinary Python-level raise_on_fault() path
  // instead of independently poisoning this process's own CUDA context.
  int iters = 0;
  while (true) {
    if (control->fault_code != UKV_FAULT_NONE) {
      return;
    }
    if (ukv_completion_reached(ukv_acquire_load_u32(&control->completion_seq),
                               fetch_seq)) {
      ukv_debug_stamp(debug_ts, 13);
      return;
    }
    if (timeout_iters > 0 && ++iters > timeout_iters) {
      ukv_raise_fault(control, UKV_FAULT_DECODE_COMPLETION_TIMEOUT, iters);
      return;
    }
    __nanosleep(64);
  }
}

// Opt-in launch timing of the in-graph completion spin below
// (UKV_WAIT_KERNEL_TIMING, see vllm/v1/unified_kv/wait_timing.py). The switch,
// cursor and ring are module globals rather than kernel arguments, so graph
// nodes captured before the switch flips still record on every replay; with
// the switch off the spin pays one extra global load. %globaltimer is the
// device-wide nanosecond clock, so stamps compare across kernels and SMs; the
// clock64 delta is kept only to cross-check it against the SM clock.
struct UkvWaitTimingRecord {
  uint64_t start_ns;
  uint64_t end_ns;
  uint64_t cycles;
  uint64_t stamp;  // ring sequence + 1, stored last
  uint32_t fetch_seq;
  uint32_t layer_index;
  uint32_t miss_pages;
  uint32_t outcome;  // 0 completed, 1 fault observed, 2 timeout raised
};
static_assert(sizeof(UkvWaitTimingRecord) == 48);
constexpr uint64_t UKV_WAIT_TIMING_CAPACITY = 1ull << 18;
__device__ uint32_t g_ukv_wait_timing_enabled = 0;
__device__ unsigned long long g_ukv_wait_timing_cursor = 0;
__device__ UkvWaitTimingRecord g_ukv_wait_timing_ring[UKV_WAIT_TIMING_CAPACITY];

__device__ __forceinline__ void ukv_wait_timing_append(
    uint64_t start_ns, uint64_t start_cycles, uint32_t fetch_seq,
    uint32_t layer_index, uint32_t miss_pages, uint32_t outcome) {
  const uint64_t end_ns = ukv_globaltimer();
  const uint64_t end_cycles = static_cast<uint64_t>(clock64());
  const unsigned long long seq = atomicAdd(&g_ukv_wait_timing_cursor, 1ull);
  UkvWaitTimingRecord* record =
      &g_ukv_wait_timing_ring[seq % UKV_WAIT_TIMING_CAPACITY];
  record->start_ns = start_ns;
  record->end_ns = end_ns;
  record->cycles = end_cycles - start_cycles;
  record->fetch_seq = fetch_seq;
  record->layer_index = layer_index;
  record->miss_pages = miss_pages;
  record->outcome = outcome;
  __threadfence();
  *reinterpret_cast<volatile uint64_t*>(&record->stamp) = seq + 1;
}

// In-graph variant of the completion spin. ``fetch_seq`` is read from the
// request block instead of being a kernel argument, so a CUDA-graph capture
// records a node that waits, at every replay, on whichever fetch the request
// block then describes: the single stream orders each layer's publish before
// this node's replay and the next layer's publish after it. The
// zero-initialized state (fresh session, or a fetch fully satisfied by retained
// pages, where both fields hold the previous completed sequence) passes
// immediately.
struct UkvMultiWaitArgs {
  FetchControl* controls[UKV_MAX_PRODUCERS];
  const FetchRequest* requests[UKV_MAX_PRODUCERS];
  int num_producers;
  int timeout_iters;
};

__global__ void ukv_wait_completion_multi_in_graph_kernel(UkvMultiWaitArgs w) {
  uint32_t expected[UKV_MAX_PRODUCERS];
  for (int p = 0; p < w.num_producers; ++p) {
    expected[p] = (w.requests[p] != nullptr)
                      ? ukv_acquire_load_u32(&w.requests[p]->fetch_seq)
                      : 0u;
  }
  int iters = 0;
  while (true) {
    bool all_done = true;
    for (int p = 0; p < w.num_producers; ++p) {
      FetchControl* ctl = w.controls[p];
      if (ctl == nullptr || w.requests[p] == nullptr) continue;
      if (ctl->fault_code != UKV_FAULT_NONE) {
        return;
      }
      if (!ukv_completion_reached(ukv_acquire_load_u32(&ctl->completion_seq),
                                  expected[p])) {
        all_done = false;
      }
    }
    if (all_done) {
      return;
    }
    if (w.timeout_iters > 0 && ++iters > w.timeout_iters) {
      for (int p = 0; p < w.num_producers; ++p) {
        FetchControl* ctl = w.controls[p];
        if (ctl == nullptr || w.requests[p] == nullptr) continue;
        if (!ukv_completion_reached(ukv_acquire_load_u32(&ctl->completion_seq),
                                    expected[p])) {
          ukv_raise_fault(ctl, UKV_FAULT_DECODE_COMPLETION_TIMEOUT, iters);
        }
      }
      return;
    }
    __nanosleep(64);
  }
}

__global__ void ukv_wait_completion_in_graph_kernel(
    FetchControl* __restrict__ control,
    const FetchRequest* __restrict__ request, int timeout_iters) {
  const bool timed = g_ukv_wait_timing_enabled != 0u;
  const uint64_t start_ns = timed ? ukv_globaltimer() : 0;
  const uint64_t start_cycles = timed ? static_cast<uint64_t>(clock64()) : 0;
  const uint32_t fetch_seq = ukv_acquire_load_u32(&request->fetch_seq);
  uint32_t layer_index = 0;
  uint32_t miss_pages = 0;
  if (timed) {
    layer_index = request->layer_index;
    miss_pages = request->request_page_offsets[min(
        request->request_count, static_cast<uint32_t>(UKV_MAX_BATCH_REQUESTS))];
  }
  uint32_t outcome = 0;
  int iters = 0;
  while (true) {
    if (control->fault_code != UKV_FAULT_NONE) {
      outcome = 1;
      break;
    }
    if (ukv_completion_reached(ukv_acquire_load_u32(&control->completion_seq),
                               fetch_seq)) {
      break;
    }
    if (timeout_iters > 0 && ++iters > timeout_iters) {
      ukv_raise_fault(control, UKV_FAULT_DECODE_COMPLETION_TIMEOUT, iters);
      outcome = 2;
      break;
    }
    __nanosleep(64);
  }
  if (timed) {
    ukv_wait_timing_append(start_ns, start_cycles, fetch_seq, layer_index,
                           miss_pages, outcome);
  }
}

// ---------------------------------------------------------------------------
// §10 vector copy / §11 SM90 TMA copy
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ukv_copy_page_vector(
    const uint8_t* __restrict__ source, uint8_t* __restrict__ destination,
    uint32_t payload_bytes) {
  const uint32_t bulk = payload_bytes / 16u;
  const uint4* src4 = reinterpret_cast<const uint4*>(source);
  uint4* dst4 = reinterpret_cast<uint4*>(destination);
  for (uint32_t i = threadIdx.x; i < bulk; i += blockDim.x) {
    dst4[i] = src4[i];
  }
  // Guarded 0..15B tail. Padding past payload_bytes is never written.
  for (uint32_t i = bulk * 16u + threadIdx.x; i < payload_bytes;
       i += blockDim.x) {
    destination[i] = source[i];
  }
}

#if defined(UKV_ENABLE_TMA)
__device__ __forceinline__ void ukv_mbarrier_init(uint64_t* mbar,
                                                  uint32_t arrive_count) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr),
               "r"(arrive_count));
}

__device__ __forceinline__ void ukv_mbarrier_arrive_expect_tx(uint64_t* mbar,
                                                              uint32_t bytes) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  // Release: metadata published before the arrive must be visible to the
  // thread that later completes a try_wait on this mbarrier (copy_mode 7
  // splits the producer and consumer of a slot across warps).
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(addr),
               "r"(bytes)
               : "memory");
}

__device__ __forceinline__ bool ukv_mbarrier_try_wait(uint64_t* mbar,
                                                      uint32_t phase) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  uint32_t done;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n"
      "selp.b32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(done)
      : "r"(addr), "r"(phase)
      : "memory");
  return done != 0u;
}

__device__ __forceinline__ void ukv_tma_load_2d(void* smem_destination,
                                                const CUtensorMap* descriptor,
                                                int column, int row,
                                                uint64_t* mbar) {
  const uint32_t smem =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_destination));
  const uint64_t handle = reinterpret_cast<uint64_t>(descriptor);
  const uint32_t mbar_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global"
      ".mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(smem),
      "l"(handle), "r"(column), "r"(row), "r"(mbar_addr)
      : "memory");
}

__device__ __forceinline__ void ukv_tma_store_2d(const CUtensorMap* descriptor,
                                                 const void* smem_source,
                                                 int column, int row) {
  const uint32_t smem =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_source));
  const uint64_t handle = reinterpret_cast<uint64_t>(descriptor);
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group"
      " [%0, {%1, %2}], [%3];" ::"l"(handle),
      "r"(column), "r"(row), "r"(smem)
      : "memory");
}

// 1D bulk DMA (no tensor map): a linear copy of arbitrary 16B-aligned
// ranges. Unlike the 2D tensor path, the payload is not chopped into
// 64B tile rows, so a page leaves the SM as full-line transactions.
__device__ __forceinline__ void ukv_bulk_load_1d(void* smem_destination,
                                                 const void* global_source,
                                                 uint32_t bytes,
                                                 uint64_t* mbar) {
  const uint32_t smem =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_destination));
  const uint32_t mbar_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "cp.async.bulk.shared::cluster.global"
      ".mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem),
      "l"(global_source), "r"(bytes), "r"(mbar_addr)
      : "memory");
}

__device__ __forceinline__ void ukv_bulk_store_1d(void* global_destination,
                                                  const void* smem_source,
                                                  uint32_t bytes) {
  const uint32_t smem =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_source));
  asm volatile(
      "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(
          global_destination),
      "r"(smem), "r"(bytes)
      : "memory");
}

__device__ __forceinline__ void ukv_tma_store_commit_wait() {
  asm volatile("cp.async.bulk.commit_group;");
  asm volatile("cp.async.bulk.wait_group 0;");
}

template <int N>
__device__ __forceinline__ void ukv_tma_store_wait_group() {
  asm volatile("cp.async.bulk.wait_group %0;" ::"n"(N) : "memory");
}

// Resolve one page to its source (packed KV) and destination (staging arena)
// byte offsets. Returns false when the page is rejected — the caller skips
// it, matching the legacy per-page loop's `continue`. Conservation uses
// per-layer rows and observes writeback's seqlock before reading ownership.
__device__ __forceinline__ bool ukv_resolve_page(
    const UkvPersistentArgs& args, const FetchRequest* __restrict__ snapshot,
    uint32_t request_count, uint32_t page_index, uint64_t layer_offset,
    uint64_t* __restrict__ out_source_offset,
    uint64_t* __restrict__ out_destination_offset) {
  // Owning request of this page: upper_bound - 1 over the CSR offsets.
  int32_t lo = 0;
  int32_t hi = static_cast<int32_t>(request_count);
  while (lo < hi) {
    const int32_t mid = (lo + hi) >> 1;
    if (snapshot->request_page_offsets[mid] <= page_index) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const int32_t request_index = lo - 1;
  if (request_index < 0 ||
      request_index >= static_cast<int32_t>(request_count)) {
    ukv_raise_fault(args.control, UKV_FAULT_BAD_OFFSETS, request_index);
    return false;
  }
  const uint64_t prefill_request_id =
      snapshot->prefill_request_ids[request_index];
  const uint32_t logical_page_id = snapshot->logical_page_ids[page_index];

  int slot = ukv_lookup_request_slot(args.slots, prefill_request_id);
  if (slot < 0) {
    // A freshly handed-off request's install can still be in flight: the
    // eager flush RPC is applied when the producer's current step ends. That
    // timing race is not an error, so wait within a bounded window.
    const uint64_t deadline = ukv_globaltimer() + UKV_UNKNOWN_ID_RETRY_NS;
    do {
      __nanosleep(1000);
      slot = ukv_lookup_request_slot(args.slots, prefill_request_id);
    } while (slot < 0 && ukv_globaltimer() < deadline);
    if (slot < 0) {
      ukv_raise_fault(args.control, UKV_FAULT_UNKNOWN_REQUEST_ID,
                      static_cast<int32_t>(prefill_request_id));
      return false;
    }
  }
  const uint32_t slot_num_pages = ukv_acquire_load_u32(
      reinterpret_cast<const uint32_t*>(&args.slots[slot].num_pages));
  if (logical_page_id >= slot_num_pages) {
    ukv_raise_fault(args.control, UKV_FAULT_BAD_LOGICAL_PAGE,
                    static_cast<int32_t>(logical_page_id));
    return false;
  }
  const int32_t slot_row_offset = static_cast<int32_t>(ukv_acquire_load_u32(
      reinterpret_cast<const uint32_t*>(&args.slots[slot].row_offset)));
  const int64_t row =
      static_cast<int64_t>(slot_row_offset) +
      (args.conserve_pool ? static_cast<int64_t>(snapshot->layer_index) *
                                args.max_pages_per_request
                          : 0) +
      static_cast<int64_t>(logical_page_id);
  if (row < 0 || row >= args.block_row_capacity) {
    ukv_raise_fault(args.control, UKV_FAULT_ADDRESS_RANGE,
                    static_cast<int32_t>(row));
    return false;
  }
  const uint32_t* row_epoch = args.row_epochs + row;
  const uint64_t epoch_deadline = ukv_globaltimer() + UKV_ROW_SWAP_WAIT_NS;
  int32_t physical_block_id = UKV_ROW_OWNED_BY_DECODE;
  bool epoch_stable = false;
  while (ukv_globaltimer() < epoch_deadline) {
    const uint32_t epoch_before = ukv_acquire_load_u32(row_epoch);
    if (epoch_before & 1u) {
      __nanosleep(64);
      continue;
    }
    physical_block_id = args.block_rows[row];
    const uint32_t epoch_after = ukv_acquire_load_u32(row_epoch);
    if (epoch_before == epoch_after) {
      epoch_stable = true;
      break;
    }
    __nanosleep(64);
  }
  if (!epoch_stable) {
    ukv_raise_fault(args.control, UKV_FAULT_ROW_SWAP_TIMEOUT,
                    static_cast<int32_t>(logical_page_id));
    return false;
  }
  if (physical_block_id == UKV_ROW_OWNED_BY_DECODE) {
    ukv_raise_fault(args.control, UKV_FAULT_ROW_OWNED_BY_DECODE,
                    static_cast<int32_t>(logical_page_id) |
                        (static_cast<int32_t>(snapshot->layer_index) << 20));
    return false;
  }
  if (physical_block_id < 0) {
    ukv_raise_fault(args.control, UKV_FAULT_BAD_PHYSICAL_BLOCK,
                    physical_block_id);
    return false;
  }
  const uint64_t source_offset =
      static_cast<uint64_t>(physical_block_id) * args.frame_stride_bytes +
      layer_offset;
  const uint64_t destination_offset =
      (static_cast<uint64_t>(snapshot->staging_slot_base) +
       static_cast<uint64_t>(page_index)) *
      args.destination_slot_bytes;
  if (source_offset + args.payload_bytes > args.packed_bytes ||
      destination_offset + args.payload_bytes > args.staging_bytes) {
    ukv_raise_fault(args.control, UKV_FAULT_ADDRESS_RANGE,
                    static_cast<int32_t>(page_index));
    return false;
  }
  *out_source_offset = source_offset;
  *out_destination_offset = destination_offset;
  return true;
}

  #if defined(UKV_ENABLE_TMA)

// copy_mode 1: pure-TMA pipelined copy. Thread 0 steals pages, issues
// cp.async.bulk.tensor loads ahead (UKV_PIPELINE_LOADS in flight) and
// cp.async.bulk.tensor stores behind (one bulk-group per page), pacing slot
// reuse with wait_group<UKV_PIPELINE_WAR> so a slot is overwritten only after
// its previous store retired. The other threads idle at the round barrier;
// per-page latency is hidden by depth instead of by more CTAs.
__device__ void ukv_tma_pipeline_copy(
    const UkvPersistentArgs& args, const FetchRequest* __restrict__ snapshot,
    uint32_t request_count, uint32_t total_pages, uint32_t layer_index,
    uint64_t layer_offset, uint32_t* __restrict__ phase) {
  extern __shared__ __align__(128) uint8_t ukv_smem[];
  const uint32_t slot_pitch = (args.payload_bytes + 127u) & ~127u;
  uint8_t* const bufs = ukv_smem;
  uint64_t* const mbars =
      reinterpret_cast<uint64_t*>(ukv_smem + UKV_PIPELINE_SLOTS * slot_pitch);
  __shared__ int32_t s_dst_rows[UKV_PIPELINE_SLOTS];
  constexpr uint32_t kBatch = UKV_RESOLVE_BATCH;
  // Batched resolve ring: kBatch resolvers decouple the per-page
  // dependent-load chain (the pipeline's dominant serial cost) from the TMA
  // issue loop. s_res_valid: 0 = page pool exhausted, 1 = stolen but
  // faulted, 2 = stolen and resolved.
  __shared__ uint64_t s_res_src[kBatch];
  __shared__ uint64_t s_res_dst[kBatch];
  __shared__ int32_t s_res_valid[kBatch];
  const uint32_t tid = threadIdx.x;

  uint32_t issued = 0;  // successful loads issued by this CTA
  uint32_t stored = 0;  // stores issued (one bulk-group each)
  while (true) {
    if (tid < kBatch) {
      const uint32_t page = atomicAdd(args.next_page_index, 1u);
      if (page < total_pages) {
        uint64_t src = 0;
        uint64_t dst = 0;
        if (ukv_resolve_page(args, snapshot, request_count, page, layer_offset,
                             &src, &dst)) {
          s_res_valid[tid] = 2;
          s_res_src[tid] = src;
          s_res_dst[tid] = dst;
        } else {
          s_res_valid[tid] = 1;
        }
      } else {
        s_res_valid[tid] = 0;
      }
    }
    __syncthreads();
    uint32_t any = 0;
    uint32_t all = 1;
    for (uint32_t e = 0; e < kBatch; ++e) {
      if (s_res_valid[e] != 0) {
        any = 1;
      } else {
        all = 0;
      }
    }
    if (!any) {
      break;
    }
    if (tid == 0) {
      uint32_t e = 0;
      while (e < kBatch || stored < issued) {
        // Issue loads from the resolved batch while pipeline room remains.
        while (e < kBatch && issued - stored < UKV_PIPELINE_LOADS) {
          if (s_res_valid[e] == 2) {
            if (issued >= static_cast<uint32_t>(UKV_PIPELINE_SLOTS)) {
              // Slot reuse needs the store that read the slot retired; with
              // issued <= stored + LOADS, wait_group<WAR> covers it.
              ukv_tma_store_wait_group<UKV_PIPELINE_WAR>();
            }
            const uint32_t slot = issued % UKV_PIPELINE_SLOTS;
            s_dst_rows[slot] =
                static_cast<int32_t>(s_res_dst[e] / args.tma_tile_columns);
            ukv_mbarrier_arrive_expect_tx(&mbars[slot], args.payload_bytes);
            ukv_tma_load_2d(
                bufs + slot * slot_pitch, &args.source_descriptors[layer_index],
                0, static_cast<int32_t>(s_res_src[e] / args.tma_tile_columns),
                &mbars[slot]);
            ++issued;
          }
          ++e;
        }
        if (stored < issued) {
          const uint32_t slot = stored % UKV_PIPELINE_SLOTS;
          while (!ukv_mbarrier_try_wait(&mbars[slot], phase[slot])) {
            __nanosleep(8);
          }
          phase[slot] ^= 1u;
          ukv_tma_store_2d(args.staging_descriptor, bufs + slot * slot_pitch, 0,
                           s_dst_rows[slot]);
          asm volatile("cp.async.bulk.commit_group;");
          ++stored;
        } else {
          break;  // batch exhausted and fully drained
        }
      }
    }
    __syncthreads();
    if (!all) {
      break;
    }
  }
  if (tid == 0) {
    ukv_tma_store_wait_group<0>();
  }
}

// copy_mode 3: pure 1D-bulk pipelined copy. Same batched-resolve +
// slot-pipelined structure as mode 1, but both transfers are linear
// cp.async.bulk DMAs instead of 2D tensor-map tiles, so a page is not
// decomposed into 64B rows.
__device__ void ukv_bulk_pipeline_copy(
    const UkvPersistentArgs& args, const FetchRequest* __restrict__ snapshot,
    uint32_t request_count, uint32_t total_pages, uint32_t layer_index,
    uint64_t layer_offset, uint32_t* __restrict__ phase) {
  extern __shared__ __align__(128) uint8_t ukv_smem[];
  const uint32_t slot_pitch = (args.payload_bytes + 127u) & ~127u;
  uint8_t* const bufs = ukv_smem;
  uint64_t* const mbars =
      reinterpret_cast<uint64_t*>(ukv_smem + UKV_PIPELINE_SLOTS * slot_pitch);
  __shared__ uint64_t s_dst_offs[UKV_PIPELINE_SLOTS];
  constexpr uint32_t kBatch = UKV_RESOLVE_BATCH;
  __shared__ uint64_t s_res_src[kBatch];
  __shared__ uint64_t s_res_dst[kBatch];
  __shared__ int32_t s_res_valid[kBatch];
  const uint32_t tid = threadIdx.x;
  (void)layer_index;

  uint32_t issued = 0;
  uint32_t stored = 0;
  while (true) {
    const uint64_t t_res = (args.debug_times && tid == 0) ? clock64() : 0;
    if (tid < kBatch) {
      const uint32_t page = atomicAdd(args.next_page_index, 1u);
      if (page < total_pages) {
        uint64_t src = 0;
        uint64_t dst = 0;
        if (ukv_resolve_page(args, snapshot, request_count, page, layer_offset,
                             &src, &dst)) {
          s_res_valid[tid] = 2;
          s_res_src[tid] = src;
          s_res_dst[tid] = dst;
        } else {
          s_res_valid[tid] = 1;
        }
      } else {
        s_res_valid[tid] = 0;
      }
    }
    __syncthreads();
    if (args.debug_times && tid == 0) {
      ukv_debug_add(&args.debug_times[25], clock64() - t_res);
      ukv_debug_add(&args.debug_times[30], 1ull);
    }
    uint32_t any = 0;
    uint32_t all = 1;
    for (uint32_t e = 0; e < kBatch; ++e) {
      if (s_res_valid[e] != 0) {
        any = 1;
      } else {
        all = 0;
      }
    }
    if (!any) {
      break;
    }
    if (tid == 0) {
      const uint64_t t_issue = args.debug_times ? clock64() : 0;
      uint64_t t_mbar = 0, t_store = 0, t_pace = 0;
      uint32_t e = 0;
      while (e < kBatch || stored < issued) {
        while (e < kBatch && issued - stored < UKV_PIPELINE_LOADS) {
          if (s_res_valid[e] == 2) {
            const uint64_t t_p = args.debug_times ? clock64() : 0;
            if (issued >= static_cast<uint32_t>(UKV_PIPELINE_SLOTS)) {
              ukv_tma_store_wait_group<UKV_PIPELINE_WAR>();
            }
            if (args.debug_times) {
              t_pace += clock64() - t_p;
            }
            const uint32_t slot = issued % UKV_PIPELINE_SLOTS;
            s_dst_offs[slot] = s_res_dst[e];
            ukv_mbarrier_arrive_expect_tx(&mbars[slot], args.payload_bytes);
            ukv_bulk_load_1d(bufs + slot * slot_pitch,
                             args.packed_base + s_res_src[e],
                             args.payload_bytes, &mbars[slot]);
            ++issued;
          }
          ++e;
        }
        if (stored < issued) {
          const uint32_t slot = stored % UKV_PIPELINE_SLOTS;
          const uint64_t t_m = args.debug_times ? clock64() : 0;
          while (!ukv_mbarrier_try_wait(&mbars[slot], phase[slot])) {
            __nanosleep(8);
          }
          phase[slot] ^= 1u;
          if (args.debug_times) {
            t_mbar += clock64() - t_m;
            ukv_debug_add(&args.debug_times[31], 1ull);
          }
          const uint64_t t_s = args.debug_times ? clock64() : 0;
          ukv_bulk_store_1d(args.staging_base + s_dst_offs[slot],
                            bufs + slot * slot_pitch, args.payload_bytes);
          asm volatile("cp.async.bulk.commit_group;");
          ++stored;
          if (args.debug_times) {
            t_store += clock64() - t_s;
          }
        } else {
          break;
        }
      }
      if (args.debug_times) {
        ukv_debug_add(&args.debug_times[26], t_issue ? clock64() - t_issue : 0);
        ukv_debug_add(&args.debug_times[27], t_mbar);
        ukv_debug_add(&args.debug_times[28], t_store);
        ukv_debug_add(&args.debug_times[29], t_pace);
      }
    }
    __syncthreads();
    if (!all) {
      break;
    }
  }
  if (tid == 0) {
    ukv_tma_store_wait_group<0>();
  }
}

// wait_group pacing for slot reuse. The PTX operand is an immediate, so
// dispatch on the per-worker ring depth; smaller N is always safe.
__device__ __forceinline__ void ukv_pace_store_groups(uint32_t ring) {
  if (ring >= 8) {
    ukv_tma_store_wait_group<7>();
  } else if (ring >= 6) {
    ukv_tma_store_wait_group<5>();
  } else if (ring >= 4) {
    ukv_tma_store_wait_group<3>();
  } else if (ring >= 3) {
    ukv_tma_store_wait_group<2>();
  } else if (ring >= 2) {
    ukv_tma_store_wait_group<1>();
  } else {
    ukv_tma_store_wait_group<0>();
  }
}

// Largest wait_group immediate not exceeding n. Waiting for fewer
// outstanding groups than asked is always safe, so rounding down is fine.
__device__ __forceinline__ uint32_t ukv_store_group_immediate(uint32_t n) {
  if (n >= 7) {
    return 7;
  } else if (n >= 5) {
    return 5;
  } else if (n >= 3) {
    return 3;
  } else if (n >= 2) {
    return 2;
  } else if (n >= 1) {
    return 1;
  }
  return 0;
}

// Leave at most `n` store groups in flight; `n` must come from
// ukv_store_group_immediate so the PTX immediate matches the credit the
// caller publishes.
__device__ __forceinline__ void ukv_wait_store_groups_n(uint32_t n) {
  if (n >= 7) {
    ukv_tma_store_wait_group<7>();
  } else if (n >= 5) {
    ukv_tma_store_wait_group<5>();
  } else if (n >= 3) {
    ukv_tma_store_wait_group<3>();
  } else if (n >= 2) {
    ukv_tma_store_wait_group<2>();
  } else if (n >= 1) {
    ukv_tma_store_wait_group<1>();
  } else {
    ukv_tma_store_wait_group<0>();
  }
}

// copy_mode 5: warp-specialized 1D bulk pipeline. Four workers (lane 0 of
// each warp) each own SLOTS/4 ring slots and run an independent
// issue-load / wait-mbar / bulk-store pipeline over their share of each
// resolve batch, spreading the per-page issue-loop bookkeeping that
// serializes the single-thread modes across four warp issue streams.
__device__ void ukv_warp_pipeline_copy(
    const UkvPersistentArgs& args, const FetchRequest* __restrict__ snapshot,
    uint32_t request_count, uint32_t total_pages, uint32_t layer_index,
    uint64_t layer_offset, uint32_t* __restrict__ phase) {
  extern __shared__ __align__(128) uint8_t ukv_smem[];
  const uint32_t slot_pitch = (args.payload_bytes + 127u) & ~127u;
  uint8_t* const bufs = ukv_smem;
  uint64_t* const mbars =
      reinterpret_cast<uint64_t*>(ukv_smem + UKV_PIPELINE_SLOTS * slot_pitch);
  __shared__ uint64_t s_dst_offs[UKV_PIPELINE_SLOTS];
  constexpr uint32_t kBatch = UKV_RESOLVE_BATCH;
  // One worker per warp (lane 0). More warps per CTA => more parallel issue
  // streams for the per-page bookkeeping; the 24-slot ring is split evenly
  // (host validates SLOTS % kWorkers == 0).
  const uint32_t kWorkers = blockDim.x / 32u;
  const uint32_t kRing = UKV_PIPELINE_SLOTS / kWorkers;
  __shared__ uint64_t s_res_src[kBatch];
  __shared__ uint64_t s_res_dst[kBatch];
  __shared__ int32_t s_res_valid[kBatch];
  const uint32_t tid = threadIdx.x;
  const uint32_t worker = tid / 32u;
  const bool is_worker = (tid % 32u == 0u);
  (void)layer_index;

  uint32_t issued = 0;  // this worker's successful loads
  uint32_t stored = 0;  // this worker's stores (one bulk-group each)
  while (true) {
    if (tid < kBatch) {
      const uint32_t page = atomicAdd(args.next_page_index, 1u);
      if (page < total_pages) {
        uint64_t src = 0;
        uint64_t dst = 0;
        if (ukv_resolve_page(args, snapshot, request_count, page, layer_offset,
                             &src, &dst)) {
          s_res_valid[tid] = 2;
          s_res_src[tid] = src;
          s_res_dst[tid] = dst;
        } else {
          s_res_valid[tid] = 1;
        }
      } else {
        s_res_valid[tid] = 0;
      }
    } else if (is_worker) {
      // Workers that are not resolvers keep issuing their outstanding
      // stores while the resolvers fill this batch, so the NVLink path
      // stays busy through the resolve window.
      while (stored < issued) {
        const uint32_t slot = worker + (stored % kRing) * kWorkers;
        while (!ukv_mbarrier_try_wait(&mbars[slot], phase[slot])) {
          __nanosleep(8);
        }
        phase[slot] ^= 1u;
        ukv_bulk_store_1d(args.staging_base + s_dst_offs[slot],
                          bufs + slot * slot_pitch, args.payload_bytes);
        asm volatile("cp.async.bulk.commit_group;");
        ++stored;
      }
    }
    __syncthreads();
    uint32_t any = 0;
    uint32_t all = 1;
    for (uint32_t e = 0; e < kBatch; ++e) {
      if (s_res_valid[e] != 0) {
        any = 1;
      } else {
        all = 0;
      }
    }
    if (!any) {
      break;
    }
    if (is_worker) {
      // My entries arrive round-robin; my slots are worker + i*kWorkers so
      // the mbarrier/phase ring stays worker-private. The loop exits when
      // this batch's entries are all issued -- outstanding stores stay in
      // flight across the batch boundary (drained during the next resolve
      // window or at round end), so the pipeline never empties per batch.
      uint32_t e = worker;
      while (e < kBatch) {
        while (e < kBatch && issued - stored < kRing) {
          if (s_res_valid[e] == 2) {
            if (issued >= kRing) {
              // Slot reuse: the store that read this slot is my own
              // kRing-th-oldest group; wait_group retires it.
              ukv_pace_store_groups(kRing);
            }
            const uint32_t slot = worker + (issued % kRing) * kWorkers;
            s_dst_offs[slot] = s_res_dst[e];
            ukv_mbarrier_arrive_expect_tx(&mbars[slot], args.payload_bytes);
            ukv_bulk_load_1d(bufs + slot * slot_pitch,
                             args.packed_base + s_res_src[e],
                             args.payload_bytes, &mbars[slot]);
            ++issued;
          }
          e += kWorkers;
        }
        if (stored < issued) {
          const uint32_t slot = worker + (stored % kRing) * kWorkers;
          while (!ukv_mbarrier_try_wait(&mbars[slot], phase[slot])) {
            __nanosleep(8);
          }
          phase[slot] ^= 1u;
          ukv_bulk_store_1d(args.staging_base + s_dst_offs[slot],
                            bufs + slot * slot_pitch, args.payload_bytes);
          asm volatile("cp.async.bulk.commit_group;");
          ++stored;
        }
      }
    }
    __syncthreads();
    if (!all) {
      break;
    }
  }
  if (is_worker) {
    // Drain this worker's outstanding stores before the round barrier.
    while (stored < issued) {
      const uint32_t slot = worker + (stored % kRing) * kWorkers;
      while (!ukv_mbarrier_try_wait(&mbars[slot], phase[slot])) {
        __nanosleep(8);
      }
      phase[slot] ^= 1u;
      ukv_bulk_store_1d(args.staging_base + s_dst_offs[slot],
                        bufs + slot * slot_pitch, args.payload_bytes);
      asm volatile("cp.async.bulk.commit_group;");
      ++stored;
    }
    ukv_tma_store_wait_group<0>();
  }
}

// copy_mode 6: producer/consumer warp specialization (FlashAttention
// style). Warp 0 is the metadata producer: all 32 lanes resolve pages of
// batch n+1 into a double-buffered entry ring while warps 1..k consume batch
// n through their private slot pipelines. Unlike mode 5 (where the resolve
// window stalls the worker whose lane 0 doubles as resolver), no copy worker
// ever pauses for metadata: resolve of the next batch fully overlaps the
// current batch's loads AND stores.
__device__ void ukv_pc_pipeline_copy(const UkvPersistentArgs& args,
                                     const FetchRequest* __restrict__ snapshot,
                                     uint32_t request_count,
                                     uint32_t total_pages, uint32_t layer_index,
                                     uint64_t layer_offset,
                                     uint32_t* __restrict__ phase) {
  extern __shared__ __align__(128) uint8_t ukv_smem[];
  const uint32_t slot_pitch = (args.payload_bytes + 127u) & ~127u;
  const uint32_t num_slots = args.pipeline_slots;
  uint8_t* const bufs = ukv_smem;
  uint64_t* const mbars =
      reinterpret_cast<uint64_t*>(ukv_smem + num_slots * slot_pitch);
  __shared__ uint64_t s_dst_offs[UKV_PIPELINE_SLOTS];
  constexpr uint32_t kBatch = 32;  // one entry per producer-warp lane
  // Double-buffered resolve entries; consumers read `parity` while the
  // producer fills `parity ^ 1`. s_res_valid: 0 = pool exhausted,
  // 1 = stolen but faulted, 2 = stolen and resolved.
  __shared__ uint64_t s_res_src[2][kBatch];
  __shared__ uint64_t s_res_dst[2][kBatch];
  __shared__ int32_t s_res_valid[2][kBatch];
  __shared__ int32_t s_more[2];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / 32u;
  const uint32_t lane = tid % 32u;
  const uint32_t kWorkers = blockDim.x / 32u - 1u;  // warps 1..N-1 consume
  const uint32_t worker = warp - 1u;
  const uint32_t kRing = (num_slots - worker + kWorkers - 1u) / kWorkers;
  const bool is_producer = (warp == 0u);
  const bool is_consumer = !is_producer && lane == 0u;
  (void)layer_index;

  auto resolve_batch = [&](uint32_t buf) {
    const uint32_t page = atomicAdd(args.next_page_index, 1u);
    uint32_t valid = 0;
    if (page < total_pages) {
      uint64_t src = 0;
      uint64_t dst = 0;
      if (ukv_resolve_page(args, snapshot, request_count, page, layer_offset,
                           &src, &dst)) {
        valid = 2;
        s_res_src[buf][lane] = src;
        s_res_dst[buf][lane] = dst;
      } else {
        valid = 1;
      }
    }
    s_res_valid[buf][lane] = static_cast<int32_t>(valid);
    const unsigned any = __ballot_sync(0xffffffffu, valid != 0u);
    if (lane == 0u) {
      s_more[buf] = (any != 0u) ? 1 : 0;
    }
  };

  uint32_t issued = 0;  // this consumer's successful loads
  uint32_t stored = 0;  // this consumer's stores (one bulk-group each)

  // Prologue: resolve batch 0 so consumers have work after the first
  // barrier; afterwards the producer always fills the other buffer.
  if (is_producer) {
    resolve_batch(0);
  }
  __syncthreads();
  uint32_t parity = 0;
  while (s_more[parity]) {
    if (is_producer) {
      resolve_batch(parity ^ 1u);
    } else if (is_consumer) {
      // Consume batch `parity`: my entries arrive round-robin. The loop
      // exits when the batch's entries are all issued -- outstanding stores
      // stay in flight across batch boundaries (the pipeline never empties).
      uint32_t e = worker;
      while (e < kBatch) {
        while (e < kBatch && issued - stored < kRing) {
          if (s_res_valid[parity][e] == 2) {
            if (issued >= kRing) {
              ukv_pace_store_groups(kRing);
            }
            const uint32_t slot = worker + (issued % kRing) * kWorkers;
            s_dst_offs[slot] = s_res_dst[parity][e];
            ukv_mbarrier_arrive_expect_tx(&mbars[slot], args.payload_bytes);
            ukv_bulk_load_1d(bufs + slot * slot_pitch,
                             args.packed_base + s_res_src[parity][e],
                             args.payload_bytes, &mbars[slot]);
            ++issued;
          }
          e += kWorkers;
        }
        if (stored < issued) {
          const uint32_t slot = worker + (stored % kRing) * kWorkers;
          while (!ukv_mbarrier_try_wait(&mbars[slot], phase[slot])) {
            __nanosleep(8);
          }
          phase[slot] ^= 1u;
          ukv_bulk_store_1d(args.staging_base + s_dst_offs[slot],
                            bufs + slot * slot_pitch, args.payload_bytes);
          asm volatile("cp.async.bulk.commit_group;");
          ++stored;
        }
      }
    }
    __syncthreads();
    parity ^= 1u;
  }
  if (is_consumer) {
    // Drain this consumer's outstanding stores before the round barrier.
    while (stored < issued) {
      const uint32_t slot = worker + (stored % kRing) * kWorkers;
      while (!ukv_mbarrier_try_wait(&mbars[slot], phase[slot])) {
        __nanosleep(8);
      }
      phase[slot] ^= 1u;
      ukv_bulk_store_1d(args.staging_base + s_dst_offs[slot],
                        bufs + slot * slot_pitch, args.payload_bytes);
      asm volatile("cp.async.bulk.commit_group;");
      ++stored;
    }
    ukv_tma_store_wait_group<0>();
  }
}

// copy_mode 7: three-role warp specialization -- resolve producer, one
// dedicated load issuer, and N dedicated store consumers. Modes 5/6 alternate
// "issue load / spin on mbarrier / issue store" inside a single lane, so that
// lane's store queue drains while it spins, and its store depth is capped by
// its private ring (3-4 slots at 256 threads). The microbenchmark shows
// remote bulk store throughput is depth-dominated (25 GB/s at depth 1 vs
// 50 GB/s at depth >=8), so mode 7 splits the two issue duties: warp 1 only
// fills slots, warps 2..N-1 only drain them, and neither ever blocks on the
// other's bookkeeping.
//
// Slot partition (same principle as modes 5/6): store consumer c owns slots
// c + i*kStorers, so commit_group / wait_group -- which track bulk groups per
// issuing thread -- stay consumer-private.
//
// Because a slot's load and store are now issued by different warps, the
// intra-lane `issued - stored < ring` guard is replaced by a credit
// handshake over two monotonic shared counters per consumer:
//   s_filled[c] -- slots handed to c (issuer publishes, release)
//   s_freed[c]  -- slots of c whose store has retired (consumer publishes)
// The WAR invariant `filled - freed < ring` is exactly the condition that the
// store which last read the slot about to be refilled has already retired.
//
// s_batch_epoch closes the liveness hole: a consumer must not park on the
// batch barrier while the issuer is still filling, or the issuer could block
// on that consumer's credit forever. The issuer bumps the epoch after
// finishing a batch; consumers only leave their drain loop once they are
// caught up AND the epoch has advanced past their iteration.
__device__ void ukv_split_pipeline_copy(
    const UkvPersistentArgs& args, const FetchRequest* __restrict__ snapshot,
    uint32_t request_count, uint32_t total_pages, uint32_t layer_index,
    uint64_t layer_offset, uint32_t* __restrict__ phase) {
  extern __shared__ __align__(128) uint8_t ukv_smem[];
  const uint32_t slot_pitch = (args.payload_bytes + 127u) & ~127u;
  uint8_t* const bufs = ukv_smem;
  uint64_t* const mbars =
      reinterpret_cast<uint64_t*>(ukv_smem + UKV_PIPELINE_SLOTS * slot_pitch);
  __shared__ uint64_t s_dst_offs[UKV_PIPELINE_SLOTS];
  constexpr uint32_t kBatch = 32;  // one entry per producer-warp lane
  constexpr uint32_t kMaxStorers = 8;
  __shared__ uint64_t s_res_src[2][kBatch];
  __shared__ uint64_t s_res_dst[2][kBatch];
  __shared__ int32_t s_res_valid[2][kBatch];
  __shared__ int32_t s_more[2];
  __shared__ uint32_t s_filled[kMaxStorers];
  __shared__ uint32_t s_freed[kMaxStorers];
  __shared__ uint32_t s_batch_epoch;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / 32u;
  const uint32_t lane = tid % 32u;
  // warp 0 resolves, warp 1 issues loads, warps 2.. drain stores.
  const uint32_t kStorers = blockDim.x / 32u - 2u;
  const bool is_producer = (warp == 0u);
  const bool is_issuer = (warp == 1u && lane == 0u);
  const bool is_storer = (warp >= 2u && lane == 0u);
  const uint32_t storer = (warp >= 2u) ? (warp - 2u) : 0u;
  // Ring depth of consumer c: its slots are c, c+kStorers, ... below SLOTS.
  auto ring_of = [&](uint32_t c) {
    return (UKV_PIPELINE_SLOTS - c + kStorers - 1u) / kStorers;
  };
  (void)layer_index;

  if (tid < kMaxStorers) {
    s_filled[tid] = 0u;
    s_freed[tid] = 0u;
  }
  if (tid == 0u) {
    s_batch_epoch = 0u;
  }

  auto resolve_batch = [&](uint32_t buf) {
    const uint32_t page = atomicAdd(args.next_page_index, 1u);
    uint32_t valid = 0;
    if (page < total_pages) {
      uint64_t src = 0;
      uint64_t dst = 0;
      if (ukv_resolve_page(args, snapshot, request_count, page, layer_offset,
                           &src, &dst)) {
        valid = 2;
        s_res_src[buf][lane] = src;
        s_res_dst[buf][lane] = dst;
      } else {
        valid = 1;
      }
    }
    s_res_valid[buf][lane] = static_cast<int32_t>(valid);
    const unsigned any = __ballot_sync(0xffffffffu, valid != 0u);
    if (lane == 0u) {
      s_more[buf] = (any != 0u) ? 1 : 0;
    }
  };

  // Prologue: resolve batch 0 so the issuer has work after the first barrier.
  if (is_producer) {
    resolve_batch(0);
  }
  __syncthreads();

  uint32_t filled[kMaxStorers];
  for (uint32_t c = 0; c < kMaxStorers; ++c) {
    filled[c] = 0u;
  }
  uint32_t next_storer = 0u;  // issuer: consumer for the next page
  uint32_t epoch = 0u;        // issuer: batches finished
  uint32_t taken = 0u;        // consumer: slots it has stored
  uint32_t retired = 0u;      // consumer: stores known retired
  uint32_t iteration = 0u;    // consumer: batches seen
  const uint32_t my_ring = is_storer ? ring_of(storer) : 1u;
  // Keep at most pace_n groups outstanding: each wait_group then frees at
  // least one slot. The immediate must not exceed ring-1 or the WAR
  // invariant published through s_freed would be false.
  const uint32_t pace_n = ukv_store_group_immediate(my_ring - 1u);
  uint32_t parity = 0u;

  while (s_more[parity]) {
    if (is_producer) {
      resolve_batch(parity ^ 1u);
    } else if (is_issuer) {
      // Fill slots for this batch: bookkeeping plus cp.async.bulk load issue
      // only, never an mbarrier spin, so the load DMA queue stays fed.
      for (uint32_t e = 0; e < kBatch; ++e) {
        if (s_res_valid[parity][e] != 2) {
          continue;
        }
        const uint32_t c = next_storer;
        next_storer = (next_storer + 1u == kStorers) ? 0u : (next_storer + 1u);
        const uint32_t ring = ring_of(c);
        while (filled[c] - ukv_shared_acquire_load_u32(&s_freed[c]) >= ring) {
          __nanosleep(8);
        }
        const uint32_t slot = c + (filled[c] % ring) * kStorers;
        s_dst_offs[slot] = s_res_dst[parity][e];
        // mbarrier.arrive is a release pattern: the s_dst_offs write above is
        // visible to whoever completes a try_wait on this mbarrier.
        ukv_mbarrier_arrive_expect_tx(&mbars[slot], args.payload_bytes);
        ukv_bulk_load_1d(bufs + slot * slot_pitch,
                         args.packed_base + s_res_src[parity][e],
                         args.payload_bytes, &mbars[slot]);
        ++filled[c];
        ukv_shared_release_store_u32(&s_filled[c], filled[c]);
      }
      ukv_shared_release_store_u32(&s_batch_epoch, ++epoch);
    } else if (is_storer) {
      // Drain what the issuer publishes, keeping up to pace_n stores in
      // flight so the NVLink path holds a deep queue across batches. Staying
      // in this loop until the epoch advances is what keeps the issuer from
      // blocking on credit that a parked consumer would never publish.
      while (true) {
        if (taken < ukv_shared_acquire_load_u32(&s_filled[storer])) {
          const uint32_t slot = storer + (taken % my_ring) * kStorers;
          while (!ukv_mbarrier_try_wait(&mbars[slot], phase[slot])) {
            __nanosleep(8);
          }
          phase[slot] ^= 1u;
          ukv_bulk_store_1d(args.staging_base + s_dst_offs[slot],
                            bufs + slot * slot_pitch, args.payload_bytes);
          asm volatile("cp.async.bulk.commit_group;");
          ++taken;
          if (taken - retired > pace_n) {
            ukv_wait_store_groups_n(pace_n);
            retired = taken - pace_n;
            ukv_shared_release_store_u32(&s_freed[storer], retired);
          }
          continue;
        }
        if (ukv_shared_acquire_load_u32(&s_batch_epoch) > iteration) {
          break;
        }
        __nanosleep(8);
      }
      ++iteration;
    }
    __syncthreads();
    parity ^= 1u;
  }

  // The loop's last __syncthreads() published every s_filled write, so the
  // counters are final here; drain fully before the round's completion
  // barrier.
  if (is_storer) {
    while (taken < s_filled[storer]) {
      const uint32_t slot = storer + (taken % my_ring) * kStorers;
      while (!ukv_mbarrier_try_wait(&mbars[slot], phase[slot])) {
        __nanosleep(8);
      }
      phase[slot] ^= 1u;
      ukv_bulk_store_1d(args.staging_base + s_dst_offs[slot],
                        bufs + slot * slot_pitch, args.payload_bytes);
      asm volatile("cp.async.bulk.commit_group;");
      ++taken;
    }
    ukv_tma_store_wait_group<0>();
  }
}

__device__ void ukv_hybrid_pipeline_copy(
    const UkvPersistentArgs& args, const FetchRequest* __restrict__ snapshot,
    uint32_t request_count, uint32_t total_pages, uint32_t layer_index,
    uint64_t layer_offset) {
  extern __shared__ __align__(128) uint8_t ukv_smem[];
  const uint32_t slot_pitch = (args.payload_bytes + 127u) & ~127u;
  uint8_t* const bufs = ukv_smem;
  const uint32_t tid = threadIdx.x;
  const uint32_t nthreads = blockDim.x;
  const uint32_t vec_total = args.payload_bytes / 16u;  // host-checked: %16==0
  (void)layer_index;  // the hybrid path only uses the staging descriptor
  // Double register prefetch: pref[cur] holds the page being committed,
  // pref[cur^1] the next one, so an LDG has two iterations to land.
  uint4 pref[2][8];
  const uint32_t pref_count = (vec_total + nthreads - 1) / nthreads;
  constexpr uint32_t kBatch = UKV_RESOLVE_BATCH;
  __shared__ uint64_t s_res_src[kBatch];
  __shared__ uint64_t s_res_dst[kBatch];
  __shared__ int32_t s_res_valid[kBatch];  // 0=exhausted, 1=faulted, 2=ok
  uint32_t ordinal = 0;  // successful pages handled by this CTA

  auto prefetch = [&](uint32_t buf, uint64_t src_off) {
    for (uint32_t k = 0; k < pref_count; ++k) {
      const uint32_t v = tid + k * nthreads;
      if (v < vec_total) {
        pref[buf][k] = *reinterpret_cast<const uint4*>(args.packed_base +
                                                       src_off + v * 16u);
      }
    }
  };
  auto next_valid = [&](int from) -> int {
    for (int e = from; e < static_cast<int>(kBatch); ++e) {
      if (s_res_valid[e] == 2) {
        return e;
      }
    }
    return -1;
  };

  while (true) {
    // Batch resolve: kBatch threads run the dependent-load chains
    // concurrently, amortizing the ~2us per-page resolve latency.
    if (tid < kBatch) {
      const uint32_t page = atomicAdd(args.next_page_index, 1u);
      if (page < total_pages) {
        uint64_t src = 0;
        uint64_t dst = 0;
        if (ukv_resolve_page(args, snapshot, request_count, page, layer_offset,
                             &src, &dst)) {
          s_res_valid[tid] = 2;
          s_res_src[tid] = src;
          s_res_dst[tid] = dst;
        } else {
          s_res_valid[tid] = 1;
        }
      } else {
        s_res_valid[tid] = 0;
      }
    }
    __syncthreads();
    uint32_t any = 0;
    uint32_t all = 1;
    for (uint32_t e = 0; e < kBatch; ++e) {
      if (s_res_valid[e] != 0) {
        any = 1;
      } else {
        all = 0;
      }
    }
    if (!any) {
      break;
    }
    int e0 = next_valid(0);
    int e1 = next_valid(e0 + 1);
    if (e0 >= 0) {
      prefetch(0, s_res_src[e0]);
    }
    if (e1 >= 0) {
      prefetch(1, s_res_src[e1]);
    }
    uint32_t cur = 0;
    int e = e0;
    while (e >= 0) {
      // 1. Commit the current page's prefetched data into its slot.
      uint8_t* slot_buf = bufs + (ordinal % UKV_PIPELINE_SLOTS) * slot_pitch;
      for (uint32_t k = 0; k < pref_count; ++k) {
        const uint32_t v = tid + k * nthreads;
        if (v < vec_total) {
          *reinterpret_cast<uint4*>(slot_buf + v * 16u) = pref[cur][k];
        }
      }
      // Generic-proxy writes must be fenced before the async proxy (TMA
      // store) may read the buffer.
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      // 2. Prefetch the page after next into the buffer just freed; its LDG
      //    has two iterations to land.
      const int e2 = next_valid(e1 + 1);
      if (e2 >= 0) {
        prefetch(cur, s_res_src[e2]);
      }
      // 3. Barrier: slot writes done + fenced for the async proxy.
      __syncthreads();
      // 4. Thread 0 issues the TMA store and paces slot reuse. copy_mode 4
      // uses a linear 1D bulk store instead of the 2D tensor tile.
      if (tid == 0) {
        const uint32_t slot = ordinal % UKV_PIPELINE_SLOTS;
        if (args.copy_mode == 4) {
          ukv_bulk_store_1d(args.staging_base + s_res_dst[e],
                            bufs + slot * slot_pitch, args.payload_bytes);
        } else {
          ukv_tma_store_2d(
              args.staging_descriptor, bufs + slot * slot_pitch, 0,
              static_cast<int32_t>(s_res_dst[e] / args.tma_tile_columns));
        }
        asm volatile("cp.async.bulk.commit_group;");
        if (ordinal >= static_cast<uint32_t>(UKV_PIPELINE_SLOTS)) {
          ukv_tma_store_wait_group<UKV_PIPELINE_WAR>();
        }
      }
      ++ordinal;
      cur ^= 1u;
      e = e1;
      e1 = e2;
    }
    // Batch boundary: thread 0's post-barrier store issue must finish before
    // the resolvers overwrite the shared entry arrays.
    __syncthreads();
    if (!all) {
      break;
    }
  }
  if (tid == 0) {
    ukv_tma_store_wait_group<0>();
  }
}

  #endif  // UKV_ENABLE_TMA
#endif    // UKV_ENABLE_TMA

__device__ __forceinline__ int64_t ukv_layer_row(const UkvPersistentArgs& args,
                                                 int32_t slot,
                                                 uint32_t layer_index,
                                                 uint32_t logical_page_id) {
  // Rows are addressed through the slot's published offset: under
  // conservation the offset names an arena chunk, which does not follow from
  // the slot index.
  const int64_t row_base = static_cast<int64_t>(ukv_acquire_load_u32(
      reinterpret_cast<const uint32_t*>(&args.slots[slot].row_offset)));
  return row_base +
         static_cast<int64_t>(layer_index) * args.max_pages_per_request +
         static_cast<int64_t>(logical_page_id);
}

__device__ __forceinline__ uint64_t ukv_writeback_clock() {
  uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) : : "memory");
  return value;
}

// Only the writeback CTA's thread zero writes these prefill-local records.
__device__ __forceinline__ UkvWritebackTimingRecord* ukv_writeback_timing_begin(
    const UkvPersistentArgs& args, uint32_t slot, uint64_t now) {
  const auto& descriptor = args.writeback_descriptors[slot];
  auto& state = args.writeback_timing_slots[slot];
  if (state.sequence != descriptor.writeback_seq) {
    state.sequence = descriptor.writeback_seq;
    state.record_index = args.writeback_timing_counts->observed++;
    if (state.record_index >= args.writeback_timing_capacity) {
      ++args.writeback_timing_counts->dropped;
      return nullptr;
    }
    auto& record = args.writeback_timing_records[state.record_index];
    record.writeback_seq = descriptor.writeback_seq;
    record.required_fetch_seq = descriptor.required_fetch_seq;
    record.first_seen_ns = now;
    record.descriptor_slot = slot;
    record.layer_index = descriptor.layer_index;
    record.entry_count = descriptor.entry_count;
  }
  return state.record_index < args.writeback_timing_capacity
             ? args.writeback_timing_records + state.record_index
             : nullptr;
}

__device__ __forceinline__ uint64_t
ukv_writeback_timing_mark(UkvWritebackTimingRecord* record,
                          UkvWritebackStage stage, uint64_t started) {
  if (record == nullptr) return 0;
  const uint64_t now = ukv_writeback_clock();
  record->stage_ns[stage] += now - started;
  return now;
}

__device__ __forceinline__ void ukv_writeback_timing_finish(
    const UkvPersistentArgs& args, UkvWritebackTimingRecord* record,
    uint64_t started) {
  record->done_ns = ukv_writeback_timing_mark(record, UKV_WB_ACK, started);
  __threadfence_system();
  ukv_release_store_u32(
      args.writeback_timing_ready + (record - args.writeback_timing_records),
      1u);
}

// A descriptor is applied in windows of up to one warp of entries. Warp 0
// validates a window in parallel, one entry per lane and in the serial
// check order, and keeps the longest prefix whose block rows and destination
// blocks are pairwise distinct, ending at the first failing entry. The CTA
// then copies the prefix's payloads and each lane publishes its rows under
// the per-row epoch protocol. No entry of a prefix reads a row, block or
// lock another entry of it writes, so rows, payload bytes, fault code and
// detail, and the copied and committed counts all match applying the
// entries one at a time. Applied serially, every check and publication is
// its own dependent round trip, several of them across the peer link.
constexpr uint32_t kUkvWritebackWindow = 32;
constexpr uint32_t kUkvWritebackCopyUnroll = 8;
// Idle sleep between the writeback worker's descriptor polls. Each poll in
// flight slows the fetch round it overlaps, so polls must be sparse; a
// layer's writeback is only waited for when that layer is next used, a decode
// step later, so microseconds of pickup cost nothing there. The worker only
// sleeps when no descriptor made progress, so a queue drains back to back.
constexpr uint32_t kUkvWritebackIdleSleepNs = 8000;

struct UkvWritebackWindow {
  uint32_t entries;  // entries to advance past when none faults
  uint32_t copies;   // leading entries whose payload is copied
  uint32_t commits;  // leading entries whose rows are published
  int32_t fault_code;
  int32_t fault_detail;
};

struct UkvWritebackLane {
  int64_t incoming_row = -1;
  int64_t victim_row = -1;
  int64_t lock_index = -1;  // >= 0 while this lane holds the lock
  int32_t destination_block = -1;
  uint32_t incoming_epoch = 0;
  uint32_t victim_epoch = 0;
};

// Warp 0 only: lane i takes entry base + i.
__device__ __forceinline__ UkvWritebackLane ukv_writeback_validate_window(
    const UkvPersistentArgs& args, const WritebackDescriptor& descriptor,
    uint32_t base, uint32_t count, uint32_t layer, UkvWritebackWindow& window,
    int32_t* blocks, uint32_t* scratch_pages) {
  constexpr uint32_t kFull = 0xffffffffu;
  const uint32_t lane = threadIdx.x;
  const bool active = base + lane < count;
  UkvWritebackLane state;
  // Stage of the entry's first failed check: 1 before its payload copy, 2
  // after it (the serial path copies before it reads the row epochs).
  uint32_t stage = 0;
  int32_t code = UKV_FAULT_NONE;
  int32_t detail = 0;
  int slot = -1;
  WritebackEntry entry{};
  if (active) {
    entry = descriptor.entries[base + lane];
    slot = ukv_lookup_request_slot(args.slots, entry.prefill_request_id);
    // The validation detail packs the failing check into bits 28-30 so a
    // decode-side log can tell "unknown request" from "victim not
    // decode-owned" without a reproducer; the value keeps bits 0-27.
    if (slot < 0) {
      stage = 1;
      code = UKV_FAULT_WRITEBACK_VALIDATION;
      detail = (1 << 28) | static_cast<int32_t>(entry.prefill_request_id);
    } else if (ukv_acquire_load_u32(reinterpret_cast<const uint32_t*>(
                   &args.slots[slot].request_generation)) !=
               entry.request_generation) {
      // Corroborating identity check: a stale descriptor replayed after the
      // request was reinstalled under a new generation must not mutate rows.
      stage = 1;
      code = UKV_FAULT_WRITEBACK_VALIDATION;
      detail = (2 << 28) | static_cast<int32_t>(entry.prefill_request_id);
    } else {
      state.incoming_row =
          ukv_layer_row(args, slot, layer, entry.incoming_logical_page_id);
      state.victim_row =
          ukv_layer_row(args, slot, layer, entry.victim_logical_page_id);
      const uint32_t pages = ukv_acquire_load_u32(
          reinterpret_cast<const uint32_t*>(&args.slots[slot].num_pages));
      // Widen before multiplying: a 32-bit product wraps and can pass the
      // bounds check with an out-of-range scratch page id.
      if (entry.incoming_logical_page_id >= pages ||
          entry.victim_logical_page_id >= pages ||
          state.incoming_row >= args.block_row_capacity ||
          state.victim_row >= args.block_row_capacity ||
          static_cast<uint64_t>(entry.scratch_page_id) *
                      args.destination_slot_bytes +
                  args.payload_bytes >
              args.writeback_scratch_bytes) {
        stage = 1;
        code = UKV_FAULT_WRITEBACK_VALIDATION;
        detail =
            (3 << 28) | static_cast<int32_t>(entry.incoming_logical_page_id);
      }
    }
  }

  // An entry whose rows an earlier lane's entry writes must see that write,
  // so it starts the next window.
  const bool rows_known = active && stage == 0;
  bool row_alias = false;
  for (uint32_t other = 0; other < kUkvWritebackWindow; ++other) {
    const int64_t other_incoming =
        __shfl_sync(kFull, state.incoming_row, other);
    const int64_t other_victim = __shfl_sync(kFull, state.victim_row, other);
    const bool other_known = __shfl_sync(kFull, rows_known ? 1 : 0, other) != 0;
    row_alias |= other < lane && other_known && rows_known &&
                 (state.incoming_row == other_incoming ||
                  state.incoming_row == other_victim ||
                  state.victim_row == other_incoming ||
                  state.victim_row == other_victim);
  }
  uint32_t end = __popc(__ballot_sync(kFull, active));
  const uint32_t row_aliased = __ballot_sync(kFull, row_alias);
  if (row_aliased != 0u) end = min(end, __ffs(row_aliased) - 1u);
  const uint32_t failing = __ballot_sync(kFull, active && stage != 0);
  if (failing != 0u) end = min(end, static_cast<uint32_t>(__ffs(failing)));

  // The lock spans validation, payload copy, and row publication so that
  // concurrent writers for this request/layer cannot interleave a payload
  // copy with a stale row view. Fetch never waits on this lock: row epochs
  // go odd only around the metadata stores, so the fetch side's bounded
  // epoch wait is unaffected by copy duration. The first lane of each
  // request takes it for the whole window.
  const bool checking = lane < end && stage == 0;
  const uint32_t same_slot =
      __match_any_sync(kFull, checking ? slot : -1 - static_cast<int>(lane));
  if (checking && static_cast<uint32_t>(__ffs(same_slot) - 1) == lane) {
    const int64_t lock_index =
        static_cast<int64_t>(slot) * args.num_layers + layer;
    if (atomicCAS(args.layer_locks + lock_index, 0u, 1u) == 0u) {
      state.lock_index = lock_index;
    } else {
      stage = 1;
      code = UKV_FAULT_WRITEBACK_LOCK;
      detail = static_cast<int32_t>(layer);
    }
  }
  if (checking && stage == 0) {
    state.destination_block = args.block_rows[state.incoming_row];
    const int32_t victim_owner = args.block_rows[state.victim_row];
    if (state.destination_block < 0 ||
        victim_owner != UKV_ROW_OWNED_BY_DECODE) {
      // Victim-owner values are negative sentinels (-1/-2), so the case tag
      // rides in bits 28-30 and the raw value in the low bits.
      stage = 1;
      code = UKV_FAULT_WRITEBACK_VALIDATION;
      detail = (4 << 28) | (victim_owner & 0x0FFFFFFF);
    } else if (static_cast<uint64_t>(state.destination_block) *
                       args.frame_stride_bytes +
                   args.layer_offsets[layer] + args.payload_bytes >
               args.packed_bytes) {
      stage = 1;
      code = UKV_FAULT_WRITEBACK_VALIDATION;
      detail = (5 << 28) | state.destination_block;
    } else {
      state.incoming_epoch =
          ukv_acquire_load_u32(args.row_epochs + state.incoming_row);
      state.victim_epoch =
          ukv_acquire_load_u32(args.row_epochs + state.victim_row);
      if (((state.incoming_epoch | state.victim_epoch) & 1u) != 0u) {
        stage = 2;
        code = UKV_FAULT_WRITEBACK_VALIDATION;
        detail = (6 << 28) | static_cast<int32_t>(state.incoming_epoch);
      }
    }
  }

  // Two payloads bound for one block land in descriptor order.
  const bool copies_payload = checking && (stage == 0 || stage == 2);
  bool block_alias = false;
  for (uint32_t other = 0; other < kUkvWritebackWindow; ++other) {
    const int32_t other_block =
        __shfl_sync(kFull, state.destination_block, other);
    const bool other_copies =
        __shfl_sync(kFull, copies_payload ? 1 : 0, other) != 0;
    block_alias |= other < lane && other_copies && copies_payload &&
                   other_block == state.destination_block;
  }
  const uint32_t block_aliased = __ballot_sync(kFull, block_alias);
  if (block_aliased != 0u) end = min(end, __ffs(block_aliased) - 1u);

  const uint32_t faulting = __ballot_sync(kFull, lane < end && stage != 0);
  uint32_t copies = end;
  uint32_t commits = end;
  if (faulting != 0u) {
    const uint32_t first = __ffs(faulting) - 1u;
    commits = first;
    copies = first + (__shfl_sync(kFull, stage, first) == 2u ? 1u : 0u);
    if (lane == first) {
      window.fault_code = code;
      window.fault_detail = detail;
    }
  } else if (lane == 0) {
    window.fault_code = UKV_FAULT_NONE;
    window.fault_detail = 0;
  }
  if (lane < copies) {
    blocks[lane] = state.destination_block;
    scratch_pages[lane] = entry.scratch_page_id;
  }
  if (lane == 0) {
    window.entries = end;
    window.copies = copies;
    window.commits = commits;
  }
  return state;
}

// Whole CTA: copies the window's first `copies` payloads into their blocks.
__device__ __forceinline__ void ukv_writeback_copy_window(
    const UkvPersistentArgs& args, uint32_t layer, uint32_t copies,
    const int32_t* blocks, const uint32_t* scratch_pages) {
  const uint64_t layer_offset = args.layer_offsets[layer];
  const uint32_t payload_bytes = args.payload_bytes;
  const auto source = [&](uint32_t page) {
    const uint64_t offset = static_cast<uint64_t>(scratch_pages[page]) *
                            args.destination_slot_bytes;
    return static_cast<const uint8_t*>(args.writeback_scratch + offset);
  };
  const auto destination = [&](uint32_t page) {
    const uint64_t offset =
        static_cast<uint64_t>(blocks[page]) * args.frame_stride_bytes +
        layer_offset;
    return args.packed_base + offset;
  };
  const bool vector =
      ((reinterpret_cast<uintptr_t>(args.writeback_scratch) |
        reinterpret_cast<uintptr_t>(args.packed_base) |
        args.destination_slot_bytes | args.frame_stride_bytes | layer_offset) &
       (alignof(uint4) - 1u)) == 0u;
  if (!vector) {
    for (uint32_t page = 0; page < copies; ++page) {
      const uint8_t* src = source(page);
      uint8_t* dst = destination(page);
      if (((reinterpret_cast<uintptr_t>(src) |
            reinterpret_cast<uintptr_t>(dst)) &
           (alignof(uint4) - 1u)) == 0u) {
        ukv_copy_page_vector(src, dst, payload_bytes);
      } else {
        for (uint32_t byte = threadIdx.x; byte < payload_bytes;
             byte += blockDim.x) {
          dst[byte] = src[byte];
        }
      }
    }
    return;
  }
  // The window's pages as one run of 16B vectors, several loads in flight
  // per thread: the scratch is read across the peer link.
  const uint32_t vectors = payload_bytes / 16u;
  const uint32_t total = copies * vectors;
  for (uint32_t first = threadIdx.x; first < total;
       first += kUkvWritebackCopyUnroll * blockDim.x) {
    uint4 values[kUkvWritebackCopyUnroll];
#pragma unroll
    for (uint32_t u = 0; u < kUkvWritebackCopyUnroll; ++u) {
      const uint32_t index = first + u * blockDim.x;
      if (index < total) {
        const uint32_t page = index / vectors;
        values[u] = reinterpret_cast<const uint4*>(
            source(page))[index - page * vectors];
      }
    }
#pragma unroll
    for (uint32_t u = 0; u < kUkvWritebackCopyUnroll; ++u) {
      const uint32_t index = first + u * blockDim.x;
      if (index < total) {
        const uint32_t page = index / vectors;
        reinterpret_cast<uint4*>(destination(page))[index - page * vectors] =
            values[u];
      }
    }
  }
  // Guarded 0..15B tail of every page. Padding past payload_bytes is never
  // written.
  const uint32_t tail = payload_bytes - vectors * 16u;
  for (uint32_t index = threadIdx.x; index < copies * tail;
       index += blockDim.x) {
    const uint32_t page = index / tail;
    const uint32_t byte = vectors * 16u + (index - page * tail);
    destination(page)[byte] = source(page)[byte];
  }
}

// Producer APC: this layer's slot in the block no longer matches the
// prefix-cache hash registered for it. Publish (layer, block) to the
// host-drained ring so the scheduler can evict that one key. The caller
// orders the append after the row swap is globally visible, so a draining
// host never evicts before the fetch side can no longer read the old bytes.
// The slot is left -1 until the value lands, which is how the host
// distinguishes a reserved-but-unwritten slot from a readable one. An entry
// that cannot be encoded counts as dropped, which the host treats as
// overflow and answers by clearing every cached entry.
__device__ __forceinline__ void ukv_writeback_note_swapped_block(
    const UkvPersistentArgs& args, uint32_t layer, int32_t block) {
  uint32_t* ring = reinterpret_cast<uint32_t*>(args.swapped_block_ring);
  if (layer >= UKV_SWAPPED_RING_MAX_LAYERS ||
      static_cast<uint32_t>(block) >= (1u << UKV_SWAPPED_RING_BLOCK_BITS)) {
    atomicAdd(ring + 1, 1u);
    return;
  }
  uint32_t pos;
  bool reserved = false;
  while (!reserved) {
    // Read head before tail: an older head only overestimates occupancy.
    // Never reserve or overwrite a slot when full.
    const uint32_t host_read = ukv_acquire_load_u32(ring + 2);
    pos = ukv_acquire_load_u32(ring);
    if (pos - host_read >= args.swapped_block_ring_capacity) {
      atomicAdd(ring + 1, 1u);
      break;
    }
    reserved = atomicCAS(ring, pos, pos + 1u) == pos;
  }
  if (reserved) {
    ukv_release_store_u32(
        ring + 3 + (pos % args.swapped_block_ring_capacity),
        (layer << UKV_SWAPPED_RING_BLOCK_BITS) | static_cast<uint32_t>(block));
  }
}

// Warp 0 only: publishes the window's first `commits` row swaps, then
// releases every lock the window took.
__device__ __forceinline__ void ukv_writeback_publish_window(
    const UkvPersistentArgs& args, const UkvWritebackLane& state,
    uint32_t commits, uint32_t layer, const int32_t* blocks) {
  if (threadIdx.x < commits) {
    ukv_release_store_u32(args.row_epochs + state.incoming_row,
                          state.incoming_epoch + 1u);
    ukv_release_store_u32(args.row_epochs + state.victim_row,
                          state.victim_epoch + 1u);
    args.block_rows[state.victim_row] = state.destination_block;
    args.block_rows[state.incoming_row] = UKV_ROW_OWNED_BY_DECODE;
    __threadfence_system();
    ukv_release_store_u32(args.row_epochs + state.incoming_row,
                          state.incoming_epoch + 2u);
    ukv_release_store_u32(args.row_epochs + state.victim_row,
                          state.victim_epoch + 2u);
  }
  __syncwarp();
  if (threadIdx.x == 0 && args.swapped_block_ring != nullptr &&
      args.swapped_block_ring_capacity > 0) {
    for (uint32_t i = 0; i < commits; ++i) {
      ukv_writeback_note_swapped_block(args, layer, blocks[i]);
    }
  }
  __syncwarp();
  if (state.lock_index >= 0) {
    atomicExch(args.layer_locks + state.lock_index, 0u);
  }
}

// The writeback worker is a device function, not a second kernel: on this
// platform a second resident kernel wedges the driver's DMA path, so
// synchronous cudaMemcpy calls (install, mark, stop) never return. It runs as
// a reserved tail CTA of the one persistent kernel instead.
template <bool Timing>
__device__ void ukv_writeback_main(const UkvPersistentArgs& args) {
  __shared__ uint32_t failed;
  __shared__ int32_t fault_detail;
  __shared__ uint32_t current_layer;
  __shared__ uint32_t current_entry_count;
  __shared__ UkvWritebackWindow window;
  __shared__ int32_t window_blocks[kUkvWritebackWindow];
  __shared__ uint32_t window_scratch_pages[kUkvWritebackWindow];
  // The descriptors live in decode memory, so every idle poll is a read over
  // the peer link, and fetch rounds run slower while such reads are in
  // flight: all threads polling with dependent acquire loads cost a round
  // 1.3-2 us. So warp 0 reads 32 slots' ready words at once, relaxed, the CTA
  // sleeps between idle passes, and only a slot seen ready pays the acquire.
  // The stop flag is read once per pass for the CTA, which keeps the
  // barriers below uniform.
  __shared__ uint32_t ready_slots;
  __shared__ uint32_t stop;

  while (true) {
    __syncthreads();
    if (threadIdx.x == 0) {
      stop = atomicAdd(args.stop_flag, 0) != 0 ? 1u : 0u;
    }
    __syncthreads();
    if (stop != 0u) {
      break;
    }
    bool progressed = false;
    for (uint32_t group = 0; group < args.writeback_descriptor_slots;
         group += 32u) {
      if (threadIdx.x < 32u) {
        const uint32_t slot = group + threadIdx.x;
        const bool ready =
            slot < args.writeback_descriptor_slots &&
            ukv_relaxed_load_u32(&args.writeback_descriptors[slot].ready) != 0u;
        const uint32_t mask = __ballot_sync(0xffffffffu, ready);
        if (threadIdx.x == 0) {
          ready_slots = mask;
        }
      }
      __syncthreads();
      const uint32_t group_ready = ready_slots;
      __syncthreads();
      for (uint32_t pending = group_ready; pending != 0u;
           pending &= pending - 1u) {
        const uint32_t descriptor_index =
            group + static_cast<uint32_t>(__ffs(pending) - 1);
        auto* descriptor = args.writeback_descriptors + descriptor_index;
        if (ukv_acquire_load_u32(&descriptor->ready) == 0u) {
          continue;
        }
        UkvWritebackTimingRecord* timing = nullptr;
        uint64_t stage_started = 0;
        if constexpr (Timing) {
          if (threadIdx.x == 0) {
            stage_started = ukv_writeback_clock();
            timing = ukv_writeback_timing_begin(args, descriptor_index,
                                                stage_started);
          }
        }
        if (threadIdx.x == 0) {
          current_layer = descriptor->layer_index;
          current_entry_count = descriptor->entry_count;
          // A malformed descriptor is terminal and retired here. An incomplete
          // required fetch is transient: completion_seq advances concurrently,
          // so classifying by re-reading it could fault a descriptor that only
          // needed one more pass.
          failed =
              current_entry_count == 0u ||
              current_entry_count > args.writeback_entries_per_descriptor ||
              current_layer >= static_cast<uint32_t>(args.num_layers);
          fault_detail = failed ? static_cast<int32_t>(current_layer) : 0;
        }
        __syncthreads();
        if (failed != 0u) {
          if (threadIdx.x == 0) {
            if (timing != nullptr) {
              const uint64_t now = ukv_writeback_clock();
              timing->dispatch_ns += now - stage_started;
              timing->work_begin_ns = stage_started = now;
              timing->fault_code = UKV_FAULT_WRITEBACK_DESCRIPTOR;
              timing->fault_detail = fault_detail;
            }
            descriptor->fault_code = UKV_FAULT_WRITEBACK_DESCRIPTOR;
            descriptor->fault_detail = fault_detail;
            ukv_raise_fault(args.control, UKV_FAULT_WRITEBACK_DESCRIPTOR,
                            fault_detail);
            __threadfence_system();
            descriptor->completion_seq = descriptor->writeback_seq;
            ukv_release_store_u32(&descriptor->ready, 0u);
            if constexpr (Timing) {
              if (timing != nullptr) {
                ukv_writeback_timing_finish(args, timing, stage_started);
              }
              args.writeback_timing_slots[descriptor_index].sequence = 0;
            }
          }
          __syncthreads();
          continue;
        }
        const uint32_t completed_fetch =
            ukv_acquire_load_u32(&args.control->completion_seq);
        const uint64_t required_fetch = descriptor->required_fetch_seq;
        if (timing != nullptr) {
          const uint64_t now = ukv_writeback_clock();
          timing->dispatch_ns += now - stage_started;
          stage_started = now;
        }
        if (completed_fetch < required_fetch) {
          // The fetch round that read the source blocks has not retired yet;
          // leave the descriptor ready and rescan it on the next pass.
          if (timing != nullptr) {
            if (timing->fetch_wait_checks++ == 0) {
              timing->fetch_wait_begin_ns = stage_started;
              timing->first_pending_fetch_seq = completed_fetch;
            }
          }
          continue;
        }

        if (timing != nullptr) timing->work_begin_ns = stage_started;
        progressed = true;
        for (uint32_t window_base = 0; window_base < current_entry_count;) {
          if (timing != nullptr) stage_started = ukv_writeback_clock();
          UkvWritebackLane lane;
          if (threadIdx.x < kUkvWritebackWindow) {
            lane = ukv_writeback_validate_window(
                args, *descriptor, window_base, current_entry_count,
                current_layer, window, window_blocks, window_scratch_pages);
          }
          __syncthreads();
          // Warp 0 rewrites the window only after the closing barrier below.
          const UkvWritebackWindow result = window;
          stage_started =
              ukv_writeback_timing_mark(timing, UKV_WB_VALIDATE, stage_started);
          if (result.copies != 0u) {
            ukv_writeback_copy_window(args, current_layer, result.copies,
                                      window_blocks, window_scratch_pages);
            __syncthreads();
            __threadfence_system();
            stage_started =
                ukv_writeback_timing_mark(timing, UKV_WB_COPY, stage_started);
            if (timing != nullptr) timing->copied_entries += result.copies;
          }
          if (threadIdx.x < kUkvWritebackWindow) {
            ukv_writeback_publish_window(args, lane, result.commits,
                                         current_layer, window_blocks);
          }
          __syncthreads();
          if (result.copies != 0u) {
            ukv_writeback_timing_mark(timing, UKV_WB_METADATA, stage_started);
            if (timing != nullptr) timing->committed_entries += result.commits;
          }
          if (result.fault_code != UKV_FAULT_NONE) {
            if (threadIdx.x == 0) {
              failed = 1u;
              descriptor->fault_code = result.fault_code;
              descriptor->fault_detail = result.fault_detail;
            }
            break;
          }
          window_base += result.entries;
        }
        if (threadIdx.x == 0) {
          if (timing != nullptr) stage_started = ukv_writeback_clock();
          if (failed == 0u) {
            descriptor->fault_code = UKV_FAULT_NONE;
            descriptor->fault_detail = 0;
          } else {
            ukv_raise_fault(args.control, descriptor->fault_code,
                            descriptor->fault_detail);
          }
          if (timing != nullptr) {
            timing->fault_code = descriptor->fault_code;
            timing->fault_detail = descriptor->fault_detail;
          }
          __threadfence_system();
          descriptor->completion_seq = descriptor->writeback_seq;
          ukv_release_store_u32(&descriptor->ready, 0u);
          if constexpr (Timing) {
            if (timing != nullptr) {
              ukv_writeback_timing_finish(args, timing, stage_started);
            }
            args.writeback_timing_slots[descriptor_index].sequence = 0;
          }
        }
        __syncthreads();
      }
    }
    if (!progressed) {
      __nanosleep(kUkvWritebackIdleSleepNs);
    }
  }
}

#if defined(UKV_ENABLE_TMA)
// ---------------------------------------------------------------------------
// copy_mode 8: a round engine written against the ukv-peer-copy contract
// (profile_analysis/trace128-12k-f542/atrex-copy-engine-20261008). The engine
// in ukv_copy_candidate.cuh sees only UkvCopyArgs and the resolve primitives
// below, which match that evaluator's frozen code; the request table and the
// block rows are reachable only through ukv_rctx.
// ---------------------------------------------------------------------------

struct UkvResolveContext {
  const UkvRequestSlot* slots;
  const int32_t* block_rows;
  const uint32_t* row_epochs;
  int64_t block_row_capacity;
  int32_t max_pages_per_request;
  int32_t conserve_pool;
};
__constant__ UkvResolveContext ukv_rctx;

constexpr int UKV_PHASE_WORDS = 64;
extern __shared__ __align__(128) uint8_t ukv_smem[];

__device__ __forceinline__ void ukv_bulk_commit_group() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void ukv_tma_store_wait_group_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(N) : "memory");
}

__device__ __forceinline__ int ukv_lookup_request_slot(
    uint64_t prefill_request_id) {
  return ukv_lookup_request_slot(ukv_rctx.slots, prefill_request_id);
}

__device__ __forceinline__ int ukv_find_request_slot(
    const UkvCopyArgs& args, uint64_t prefill_request_id) {
  int slot = ukv_lookup_request_slot(prefill_request_id);
  if (slot < 0) {
    const uint64_t deadline = ukv_globaltimer() + UKV_UNKNOWN_ID_RETRY_NS;
    do {
      __nanosleep(1000);
      slot = ukv_lookup_request_slot(prefill_request_id);
    } while (slot < 0 && ukv_globaltimer() < deadline);
    if (slot < 0) {
      ukv_raise_fault(args.control, UKV_FAULT_UNKNOWN_REQUEST_ID,
                      static_cast<int32_t>(prefill_request_id));
      return -1;
    }
  }
  return slot;
}

__device__ __forceinline__ void ukv_load_request_slot(int slot,
                                                      uint32_t* num_pages,
                                                      int32_t* row_offset) {
  const UkvRequestSlot* slots = ukv_rctx.slots;
  *num_pages = ukv_acquire_load_u32(
      reinterpret_cast<const uint32_t*>(&slots[slot].num_pages));
  *row_offset = static_cast<int32_t>(ukv_acquire_load_u32(
      reinterpret_cast<const uint32_t*>(&slots[slot].row_offset)));
}

__device__ __forceinline__ bool ukv_resolve_row(
    const UkvCopyArgs& args, uint32_t num_pages, int32_t row_offset,
    uint32_t layer_index, uint32_t logical_page_id, int32_t* physical_block) {
  if (logical_page_id >= num_pages) {
    ukv_raise_fault(args.control, UKV_FAULT_BAD_LOGICAL_PAGE,
                    static_cast<int32_t>(logical_page_id));
    return false;
  }
  const int64_t row =
      static_cast<int64_t>(row_offset) +
      (ukv_rctx.conserve_pool
           ? static_cast<int64_t>(layer_index) * ukv_rctx.max_pages_per_request
           : 0) +
      static_cast<int64_t>(logical_page_id);
  if (row < 0 || row >= ukv_rctx.block_row_capacity) {
    ukv_raise_fault(args.control, UKV_FAULT_ADDRESS_RANGE,
                    static_cast<int32_t>(row));
    return false;
  }
  const uint32_t* row_epoch = ukv_rctx.row_epochs + row;
  const uint64_t epoch_deadline = ukv_globaltimer() + UKV_ROW_SWAP_WAIT_NS;
  int32_t physical_block_id = UKV_ROW_OWNED_BY_DECODE;
  bool epoch_stable = false;
  while (ukv_globaltimer() < epoch_deadline) {
    const uint32_t epoch_before = ukv_acquire_load_u32(row_epoch);
    if (epoch_before & 1u) {
      __nanosleep(64);
      continue;
    }
    physical_block_id = ukv_rctx.block_rows[row];
    const uint32_t epoch_after = ukv_acquire_load_u32(row_epoch);
    if (epoch_before == epoch_after) {
      epoch_stable = true;
      break;
    }
    __nanosleep(64);
  }
  if (!epoch_stable) {
    ukv_raise_fault(args.control, UKV_FAULT_ROW_SWAP_TIMEOUT,
                    static_cast<int32_t>(logical_page_id));
    return false;
  }
  if (physical_block_id == UKV_ROW_OWNED_BY_DECODE) {
    ukv_raise_fault(args.control, UKV_FAULT_ROW_OWNED_BY_DECODE,
                    static_cast<int32_t>(logical_page_id) |
                        (static_cast<int32_t>(layer_index) << 20));
    return false;
  }
  if (physical_block_id < 0) {
    ukv_raise_fault(args.control, UKV_FAULT_BAD_PHYSICAL_BLOCK,
                    physical_block_id);
    return false;
  }
  *physical_block = physical_block_id;
  return true;
}

// Fast L2-coherent (.cg) request-table lookup for NVLS persistent workers:
// avoids L1-invalidating ld.acquire.sys on every round prologue (host installs
// are DMA-coherent in L2; misses fall back to ukv_find_request_slot).
__device__ __forceinline__ int ukv_lookup_request_slot_cg(
    uint64_t prefill_request_id) {
  const UkvRequestSlot* slots = ukv_rctx.slots;
  uint64_t index = ukv_hash_request_id(prefill_request_id) %
                   static_cast<uint64_t>(UKV_REQUEST_TABLE_SLOTS);
  for (int probe = 0; probe < UKV_REQUEST_TABLE_SLOTS; ++probe) {
    const uint64_t occupant = static_cast<uint64_t>(ukv_ldg_cg_u64(
        reinterpret_cast<const unsigned long long*>(
            &slots[index].prefill_request_id)));
    if (occupant == prefill_request_id) {
      return static_cast<int>(index);
    }
    if (occupant == UKV_EMPTY_REQUEST_ID) {
      return -1;
    }
    index = (index + 1) % static_cast<uint64_t>(UKV_REQUEST_TABLE_SLOTS);
  }
  return -1;
}

__device__ __forceinline__ void ukv_load_request_slot_cg(int slot,
                                                         uint32_t* num_pages,
                                                         int32_t* row_offset) {
  const UkvRequestSlot* slots = ukv_rctx.slots;
  *num_pages = ukv_ldg_cg_u32(
      reinterpret_cast<const uint32_t*>(&slots[slot].num_pages));
  *row_offset = ukv_ldg_cg_s32(&slots[slot].row_offset);
}

// Fast L2-coherent (.cg) seqlock resolve for NVLS persistent workers: avoids
// L1-invalidating ld.acquire.sys and globaltimer() on the uncontended path,
// falling back to full ukv_resolve_row() on any odd/changing epoch or fault.
__device__ __forceinline__ bool ukv_resolve_row_fast(
    const UkvCopyArgs& args, uint32_t num_pages, int32_t row_offset,
    uint32_t layer_index, uint32_t logical_page_id, int32_t* physical_block) {
  if (logical_page_id >= num_pages) {
    return ukv_resolve_row(args, num_pages, row_offset, layer_index,
                           logical_page_id, physical_block);
  }
  const int64_t row =
      static_cast<int64_t>(row_offset) +
      (ukv_rctx.conserve_pool
           ? static_cast<int64_t>(layer_index) * ukv_rctx.max_pages_per_request
           : 0) +
      static_cast<int64_t>(logical_page_id);
  if (row < 0 || row >= ukv_rctx.block_row_capacity) {
    return ukv_resolve_row(args, num_pages, row_offset, layer_index,
                           logical_page_id, physical_block);
  }
  const uint32_t* row_epoch = ukv_rctx.row_epochs + row;
  const uint32_t e0 = ukv_ldg_cg_u32(row_epoch);
  if ((e0 & 1u) == 0u) {
    const int32_t blk = ukv_ldg_cg_s32(ukv_rctx.block_rows + row);
    const uint32_t e1 = ukv_ldg_cg_u32(row_epoch);
    if (e0 == e1 && blk >= 0) {
      *physical_block = blk;
      return true;
    }
  }
  return ukv_resolve_row(args, num_pages, row_offset, layer_index,
                         logical_page_id, physical_block);
}

__device__ __forceinline__ bool ukv_page_offsets(
    const UkvCopyArgs& args, int32_t physical_block, uint64_t layer_offset,
    uint32_t staging_slot_base, uint32_t page_index, uint64_t* source_offset,
    uint64_t* destination_offset) {
  const uint64_t src =
      static_cast<uint64_t>(physical_block) * args.frame_stride_bytes +
      layer_offset;
  const uint64_t dst = (static_cast<uint64_t>(staging_slot_base) +
                        static_cast<uint64_t>(page_index)) *
                       args.destination_slot_bytes;
  if (src + args.payload_bytes > args.packed_bytes ||
      dst + args.payload_bytes > args.staging_bytes) {
    ukv_raise_fault(args.control, UKV_FAULT_ADDRESS_RANGE,
                    static_cast<int32_t>(page_index));
    return false;
  }
  *source_offset = src;
  *destination_offset = dst;
  return true;
}

__device__ __forceinline__ bool ukv_resolve_page(
    const UkvCopyArgs& args, const FetchRequest* __restrict__ snapshot,
    uint32_t request_count, uint32_t page_index, uint64_t layer_offset,
    uint64_t* __restrict__ out_source_offset,
    uint64_t* __restrict__ out_destination_offset) {
  int32_t lo = 0;
  int32_t hi = static_cast<int32_t>(request_count);
  while (lo < hi) {
    const int32_t mid = (lo + hi) >> 1;
    if (snapshot->request_page_offsets[mid] <= page_index) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const int32_t request_index = lo - 1;
  if (request_index < 0 ||
      request_index >= static_cast<int32_t>(request_count)) {
    ukv_raise_fault(args.control, UKV_FAULT_BAD_OFFSETS, request_index);
    return false;
  }
  const uint64_t prefill_request_id =
      snapshot->prefill_request_ids[request_index];
  const uint32_t logical_page_id = snapshot->logical_page_ids[page_index];
  const int slot = ukv_find_request_slot(args, prefill_request_id);
  if (slot < 0) {
    return false;
  }
  uint32_t num_pages;
  int32_t row_offset;
  ukv_load_request_slot(slot, &num_pages, &row_offset);
  int32_t physical_block;
  if (!ukv_resolve_row(args, num_pages, row_offset, snapshot->layer_index,
                       logical_page_id, &physical_block)) {
    return false;
  }
  return ukv_page_offsets(args, physical_block, layer_offset,
                          snapshot->staging_slot_base, page_index,
                          out_source_offset, out_destination_offset);
}

// The physical block of compact page ``page_index`` (ukv_resolve_page
// without the destination, which a token-addressed page does not derive
// from its position).
__device__ __forceinline__ bool ukv_resolve_page_block(
    const UkvCopyArgs& args, const FetchRequest* __restrict__ snapshot,
    uint32_t request_count, uint32_t page_index, int32_t* physical_block) {
  int32_t lo = 0;
  int32_t hi = static_cast<int32_t>(request_count);
  while (lo < hi) {
    const int32_t mid = (lo + hi) >> 1;
    if (snapshot->request_page_offsets[mid] <= page_index) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const int32_t request_index = lo - 1;
  if (request_index < 0 ||
      request_index >= static_cast<int32_t>(request_count)) {
    ukv_raise_fault(args.control, UKV_FAULT_BAD_OFFSETS, request_index);
    return false;
  }
  const int slot =
      ukv_find_request_slot(args, snapshot->prefill_request_ids[request_index]);
  if (slot < 0) {
    return false;
  }
  uint32_t num_pages;
  int32_t row_offset;
  ukv_load_request_slot(slot, &num_pages, &row_offset);
  return ukv_resolve_row(args, num_pages, row_offset, snapshot->layer_index,
                         snapshot->logical_page_ids[page_index],
                         physical_block);
}

namespace ukv_candidate {
  #include "ukv_copy_candidate.cuh"
}  // namespace ukv_candidate

// copy_mode 9: copy only the token rows each page's row mask selects
// (bit r = row r of a 64-row page; a full mask is the whole page). A page's
// rows land packed, ascending, at the start of its staging slot, so the decode
// side addresses row r as slot * 64 + (rank of r in the mask), which for a full
// page is r itself.
namespace ukv_masked {

constexpr uint32_t kBlockPages = 32;

__device__ __forceinline__ uint32_t nth_set_bit(uint64_t mask, uint32_t n) {
  uint32_t pos = 0;
  uint32_t c = __popc(static_cast<uint32_t>(mask));
  if (n >= c) {
    n -= c;
    mask >>= 32;
    pos += 32;
  }
  c = __popc(static_cast<uint32_t>(mask) & 0xFFFFu);
  if (n >= c) {
    n -= c;
    mask >>= 16;
    pos += 16;
  }
  c = __popc(static_cast<uint32_t>(mask) & 0xFFu);
  if (n >= c) {
    n -= c;
    mask >>= 8;
    pos += 8;
  }
  c = __popc(static_cast<uint32_t>(mask) & 0xFu);
  if (n >= c) {
    n -= c;
    mask >>= 4;
    pos += 4;
  }
  c = __popc(static_cast<uint32_t>(mask) & 0x3u);
  if (n >= c) {
    n -= c;
    mask >>= 2;
    pos += 2;
  }
  if (n >= (static_cast<uint32_t>(mask) & 1u)) {
    pos += 1;
  }
  return pos;
}

// Row-stream engine: the selected rows of every page a warp claims form one
// stream, copied 7 rows (287 vectors) per pipeline step, so a page of a few
// rows no longer costs a whole step. Lanes 0..27 describe 28 consecutive rows
// of the stream (source and packed destination offsets); a step reads its
// rows' descriptors by shuffle. Descriptor groups are double-buffered: with
// three steps in flight and four steps per group, a step never outlives the
// group after its own.
constexpr uint32_t kRowBytes = UKV_MASKED_ROW_VECTORS * 16u;
constexpr uint32_t kChunkRows = 7;
constexpr uint32_t kRowChunkVectors = 9;  // ceil(7 * 41 / 32)
constexpr uint32_t kGroupChunks = 4;
constexpr uint32_t kGroupRows = kChunkRows * kGroupChunks;
static_assert(kChunkRows * UKV_MASKED_ROW_VECTORS <= 32u * kRowChunkVectors);
static_assert(kGroupRows <= 32u);

static_assert(2u * UKV_MASKED_THREADS > UKV_MAX_BATCH_REQUESTS,
              "the copy_mode 9 snapshot reads the offsets in two passes");

__device__ __forceinline__ void ukv_store_vec4_multimem(void* addr, uint4 v) {
  #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(
          addr),
      "f"(__uint_as_float(v.x)), "f"(__uint_as_float(v.y)),
      "f"(__uint_as_float(v.z)), "f"(__uint_as_float(v.w))
      : "memory");
  #else
  *reinterpret_cast<uint4*>(addr) = v;
  #endif
}

__device__ __forceinline__ void ukv_store_vec2_multimem(void* addr, uint2 v) {
  #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "multimem.st.relaxed.sys.global.v2.f32 [%0], {%1, %2};" ::"l"(addr),
      "f"(__uint_as_float(v.x)), "f"(__uint_as_float(v.y))
      : "memory");
  #else
  *reinterpret_cast<uint2*>(addr) = v;
  #endif
}

// fetch_ctas: the CTAs running this round; gridDim.x also counts the
// conservation writeback CTA, whose warps never claim.
template <uint32_t kPageRows, bool UseMulticast = false, bool TwoStage = false>
__device__ void ukv_copy_round_rows(const UkvCopyArgs& args,
                                    const FetchRequest* __restrict__ snapshot,
                                    uint32_t request_count,
                                    uint32_t total_pages, uint64_t layer_offset,
                                    bool token_rows, uint32_t fetch_ctas) {
  constexpr uint64_t kFull =
      kPageRows >= 64u ? ~0ull : (1ull << kPageRows) - 1ull;
  const uint32_t lane = threadIdx.x % 32u;
  const uint32_t warps = (fetch_ctas * blockDim.x) / 32u;

  // Per-round request cache: each CTA looks every request up once, in
  // parallel, so a page resolves through shared memory and only its row
  // (seqlock + block) is a global load chain. A request whose install is
  // still in flight takes the full per-page path, which waits for it.
  constexpr int32_t kUncached = INT32_MIN;
  __shared__ uint32_t s_offsets[UKV_MAX_BATCH_REQUESTS + 1];
  __shared__ int32_t s_row_offset[UKV_MAX_BATCH_REQUESTS];
  __shared__ uint32_t s_num_pages[UKV_MAX_BATCH_REQUESTS];
  for (uint32_t r = threadIdx.x; r <= request_count; r += blockDim.x) {
    s_offsets[r] = snapshot->request_page_offsets[r];
  }
  for (uint32_t r = threadIdx.x; r < request_count; r += blockDim.x) {
    const int slot = ukv_lookup_request_slot(snapshot->prefill_request_ids[r]);
    uint32_t num_pages = 0;
    int32_t row_offset = kUncached;
    if (slot >= 0) {
      ukv_load_request_slot(slot, &num_pages, &row_offset);
    }
    s_row_offset[r] = row_offset;
    s_num_pages[r] = num_pages;
  }
  __syncthreads();
  const uint32_t layer_index = snapshot->layer_index;
  const uint64_t slot_bytes = args.destination_slot_bytes;
  const uint64_t row_base =
      static_cast<uint64_t>(snapshot->staging_slot_base) * kPageRows;
  const uint64_t staging_tokens = (args.staging_bytes / slot_bytes) * kPageRows;
  auto resolve = [&](uint32_t page, uint64_t rows, uint64_t* src,
                     uint64_t* first) -> bool {
    int32_t lo = 0;
    int32_t hi = static_cast<int32_t>(request_count);
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (s_offsets[mid] <= page) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    const int32_t r = lo - 1;
    if (r < 0 || r >= static_cast<int32_t>(request_count)) {
      ukv_raise_fault(args.control, UKV_FAULT_BAD_OFFSETS, r);
      return false;
    }
    int32_t block;
    if (s_row_offset[r] == kUncached) {
      if (!ukv_resolve_page_block(args, snapshot, request_count, page,
                                  &block)) {
        return false;
      }
    } else if (!ukv_resolve_row(args, s_num_pages[r], s_row_offset[r],
                                layer_index, snapshot->logical_page_ids[page],
                                &block)) {
      return false;
    }
    const uint64_t source =
        static_cast<uint64_t>(block) * args.frame_stride_bytes + layer_offset;
    const uint64_t token =
        row_base + (token_rows ? uint64_t{snapshot->staging_rows[page]}
                               : uint64_t{page} * kPageRows);
    if (source + args.payload_bytes > args.packed_bytes ||
        (rows & ~kFull) != 0ull ||
        token + static_cast<uint64_t>(__popcll(rows)) > staging_tokens ||
        (token_rows && rows == kFull && token % kPageRows != 0u)) {
      ukv_raise_fault(args.control, UKV_FAULT_ADDRESS_RANGE,
                      static_cast<int32_t>(page));
      return false;
    }
    *src = source;
    *first = token;
    return true;
  };

  // Each claim resolves its pages behind one dependent load chain (~3 us)
  // before any of them copies, so the fewest claims win: one per warp while
  // the round has at most 32 pages per warp.
  const uint32_t width =
      min(kBlockPages, max(1u, (total_pages + warps - 1u) / warps));
  auto claim_block = [&](uint64_t* src, uint64_t* first, uint64_t* rows,
                         unsigned* mask) -> bool {
    uint32_t base = 0;
    if (lane == 0u) {
      base = atomicAdd(args.next_page_index, width);
    }
    base = __shfl_sync(0xffffffffu, base, 0);
    const bool in_plan = lane < width && base + lane < total_pages;
    bool ok = false;
    *rows = 0;
    if (in_plan) {
      *rows = snapshot->row_masks[base + lane];
      ok = resolve(base + lane, *rows, src, first) && *rows != 0ull;
    }
    *mask = __ballot_sync(0xffffffffu, ok);
    return __ballot_sync(0xffffffffu, in_plan) != 0u;
  };

  uint64_t cur_src = 0, cur_first = 0, cur_rows = 0;
  uint64_t nxt_src = 0, nxt_first = 0, nxt_rows = 0;
  unsigned cur_mask = 0, nxt_mask = 0;
  bool more = claim_block(&cur_src, &cur_first, &cur_rows, &cur_mask);
  while (more) {
    const bool nxt_more =
        claim_block(&nxt_src, &nxt_first, &nxt_rows, &nxt_mask);

    const uint32_t nrows = ((cur_mask >> lane) & 1u)
                               ? static_cast<uint32_t>(__popcll(cur_rows))
                               : 0u;
    uint32_t incl = nrows;
  #pragma unroll
    for (uint32_t o = 1; o < 32u; o <<= 1) {
      const uint32_t up = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) {
        incl += up;
      }
    }
    const uint32_t excl = incl - nrows;
    const uint32_t total_rows = __shfl_sync(0xffffffffu, incl, 31);
    const uint32_t chunks = (total_rows + kChunkRows - 1u) / kChunkRows;

    // Row group * 28 + lane of the stream: its page is the first lane whose
    // inclusive row count exceeds it, its rank the rows before it there.
    auto describe = [&](uint32_t group, uint64_t* s, uint64_t* d) {
      const uint32_t q = group * kGroupRows + lane;
      uint32_t p = 0;
  #pragma unroll
      for (uint32_t step = 16; step > 0u; step >>= 1) {
        if (__shfl_sync(0xffffffffu, incl, p + step - 1u) <= q) {
          p += step;
        }
      }
      p = p > 31u ? 31u : p;
      const uint32_t rank = q - __shfl_sync(0xffffffffu, excl, p);
      const uint64_t m = __shfl_sync(0xffffffffu, cur_rows, p);
      const uint64_t ps = __shfl_sync(0xffffffffu, cur_src, p);
      const uint64_t pt = __shfl_sync(0xffffffffu, cur_first, p);
      const uint32_t row = m == kFull ? rank : nth_set_bit(m, rank);
      const uint64_t t = pt + rank;
      *s = ps + static_cast<uint64_t>(row) * kRowBytes;
      *d = (t / kPageRows) * slot_bytes + (t % kPageRows) * kRowBytes;
    };

    if (chunks != 0u) {
      uint64_t src0 = 0, dst0 = 0, src1 = 0, dst1 = 0;
      describe(0, &src0, &dst0);
      uint32_t next_chunk = 0;
      auto take = [&](uint32_t* c) -> bool {
        if (next_chunk >= chunks) {
          return false;
        }
        *c = next_chunk++;
        if (*c != 0u && *c % kGroupChunks == 0u) {
          const uint32_t g = *c / kGroupChunks;
          if (g & 1u) {
            describe(g, &src1, &dst1);
          } else {
            describe(g, &src0, &dst0);
          }
        }
        return true;
      };
      // A step whose 7 rows are adjacent needs no per-vector descriptor.
      // Packed destinations rise along the stream by at least a row per row,
      // so a 6-row span there alone proves the destination is one run (one
      // page, or a whole page and the start of the next). A 6-row span at the
      // source proves nothing by itself -- two pages sharing a physical block
      // can bracket a third -- but together with the destination run it
      // means the rows really are adjacent.
      auto run_start = [&](uint32_t c, bool want_dst) -> uint64_t {
        const bool odd = (c / kGroupChunks) & 1u;
        const uint32_t first = (c % kGroupChunks) * kChunkRows;
        const uint32_t last = first + kChunkRows - 1u;
        const uint64_t s = odd ? src1 : src0;
        const uint64_t d = odd ? dst1 : dst0;
        const uint64_t d_lo = __shfl_sync(0xffffffffu, d, first);
        const uint64_t d_hi = __shfl_sync(0xffffffffu, d, last);
        constexpr uint64_t span = (kChunkRows - 1u) * kRowBytes;
        const bool dst_run =
            total_rows - c * kChunkRows >= kChunkRows && d_hi - d_lo == span;
        if (want_dst) {
          return dst_run ? d_lo : ~0ull;
        }
        const uint64_t s_lo = __shfl_sync(0xffffffffu, s, first);
        const uint64_t s_hi = __shfl_sync(0xffffffffu, s, last);
        return dst_run && s_hi - s_lo == span ? s_lo : ~0ull;
      };
      auto load_rows = [&](uint32_t c, uint4* staged) {
        const bool odd = (c / kGroupChunks) & 1u;
        const uint64_t base = odd ? src1 : src0;
        const uint32_t first = (c % kGroupChunks) * kChunkRows;
        const uint32_t vecs = min(kChunkRows, total_rows - c * kChunkRows) *
                              UKV_MASKED_ROW_VECTORS;
        const uint64_t run = run_start(c, false);
        if (run != ~0ull) {
          const uint4* __restrict__ src4 =
              reinterpret_cast<const uint4*>(args.packed_base + run);
  #pragma unroll
          for (uint32_t j = 0; j < kRowChunkVectors; ++j) {
            const uint32_t v = lane + 32u * j;
            if (v < vecs) {
              staged[j] = src4[v];
            }
          }
          return;
        }
  #pragma unroll
        for (uint32_t j = 0; j < kRowChunkVectors; ++j) {
          const uint32_t v = lane + 32u * j;
          const uint32_t r = min(v / UKV_MASKED_ROW_VECTORS, kChunkRows - 1u);
          const uint64_t s = __shfl_sync(0xffffffffu, base, first + r);
          if (v < vecs) {
            staged[j] = *reinterpret_cast<const uint4*>(
                args.packed_base + s + (v - r * UKV_MASKED_ROW_VECTORS) * 16u);
          }
        }
      };
      auto store_rows = [&](uint32_t c, const uint4* staged) {
        const bool odd = (c / kGroupChunks) & 1u;
        const uint64_t base = odd ? dst1 : dst0;
        const uint32_t first = (c % kGroupChunks) * kChunkRows;
        const uint32_t vecs = min(kChunkRows, total_rows - c * kChunkRows) *
                              UKV_MASKED_ROW_VECTORS;
        const uint64_t run = run_start(c, true);
        if (run != ~0ull) {
          uint4* __restrict__ dst4 =
              reinterpret_cast<uint4*>(args.staging_base + run);
  #pragma unroll
          for (uint32_t j = 0; j < kRowChunkVectors; ++j) {
            const uint32_t v = lane + 32u * j;
            if (v < vecs) {
              if constexpr (UseMulticast) {
                ukv_store_vec4_multimem(dst4 + v, staged[j]);
              } else {
                dst4[v] = staged[j];
              }
            }
          }
          return;
        }
  #pragma unroll
        for (uint32_t j = 0; j < kRowChunkVectors; ++j) {
          const uint32_t v = lane + 32u * j;
          const uint32_t r = min(v / UKV_MASKED_ROW_VECTORS, kChunkRows - 1u);
          const uint64_t d = __shfl_sync(0xffffffffu, base, first + r);
          if (v < vecs) {
            void* dst_ptr =
                args.staging_base + d + (v - r * UKV_MASKED_ROW_VECTORS) * 16u;
            if constexpr (UseMulticast) {
              ukv_store_vec4_multimem(dst_ptr, staged[j]);
            } else {
              *reinterpret_cast<uint4*>(dst_ptr) = staged[j];
            }
          }
        }
      };

      if constexpr (TwoStage) {
        // 2-stage register pipeline (72 regs instead of 108) keeps 512-thread
        // NVLS CTAs strictly <=128 regs/thread with ZERO local-memory stack
        // spill.
        uint4 staged_a[kRowChunkVectors];
        uint4 staged_b[kRowChunkVectors];
        uint32_t ca = 0, cb = 0;
        bool held_a = take(&ca);
        if (held_a) {
          load_rows(ca, staged_a);
        }
        bool held_b = take(&cb);
        if (held_b) {
          load_rows(cb, staged_b);
        }
        while (true) {
          if (!held_a) {
            break;
          }
          store_rows(ca, staged_a);
          held_a = take(&ca);
          if (held_a) {
            load_rows(ca, staged_a);
          }
          if (!held_b) {
            break;
          }
          store_rows(cb, staged_b);
          held_b = take(&cb);
          if (held_b) {
            load_rows(cb, staged_b);
          }
        }
        if (held_b) {
          store_rows(cb, staged_b);
        }
        if (held_a) {
          store_rows(ca, staged_a);
        }
      } else {
        uint4 staged_a[kRowChunkVectors];
        uint4 staged_b[kRowChunkVectors];
        uint4 staged_c[kRowChunkVectors];
        uint32_t ca = 0, cb = 0, cc = 0;
        bool held_a = take(&ca);
        if (held_a) {
          load_rows(ca, staged_a);
        }
        bool held_b = take(&cb);
        if (held_b) {
          load_rows(cb, staged_b);
        }
        bool held_c = take(&cc);
        if (held_c) {
          load_rows(cc, staged_c);
        }
        while (true) {
          if (!held_a) {
            break;
          }
          store_rows(ca, staged_a);
          held_a = take(&ca);
          if (held_a) {
            load_rows(ca, staged_a);
          }
          if (!held_b) {
            break;
          }
          store_rows(cb, staged_b);
          held_b = take(&cb);
          if (held_b) {
            load_rows(cb, staged_b);
          }
          if (!held_c) {
            break;
          }
          store_rows(cc, staged_c);
          held_c = take(&cc);
          if (held_c) {
            load_rows(cc, staged_c);
          }
        }
        if (held_b) {
          store_rows(cb, staged_b);
        }
        if (held_c) {
          store_rows(cc, staged_c);
        }
        if (held_a) {
          store_rows(ca, staged_a);
        }
      }
    }

    cur_src = nxt_src;
    cur_first = nxt_first;
    cur_rows = nxt_rows;
    cur_mask = nxt_mask;
    more = nxt_more;
  }
}

// Fast 256/320-thread 3-stage register-pipelined MLA 656 B (41-vec) row engine
// (Step 1 + Step 2):
//   - Zero-atomic contiguous/micro-chunked static first claim + descending
//     dynamic ticket pool (16 -> 8 -> 4 pages/claim), no double-claim stall.
//   - L2-coherent (.cg) request lookup & seqlock resolve (zero L1-flushing
//     ld.acquire.sys on hot path).
//   - Whole-page (0xFFFF) contiguous 10.5 KiB 3-stage burst fast path.
//   - Partial-page per-warp dynamic SMEM descriptor table + 32+8+1 vector
//     decomposition with 32-row tail coalescing (zero v/41, zero shfl, 0 spill).
constexpr uint32_t kFastRowMaxWarpRows = 32u * 15u;  // 480 partial rows/warp max
constexpr uint32_t kFastRowMaxWhole = 32u;
constexpr uint32_t kFastRowWarpSmemBytes =
    kFastRowMaxWarpRows * (sizeof(uint64_t) + sizeof(uint32_t)) +
    kFastRowMaxWhole * (sizeof(uint64_t) + sizeof(uint32_t));  // 6,144 B

__device__ __forceinline__ uint4 ukv_ld_global_v4(const void* addr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(addr));
  return v;
}

template <bool UseMulticast, bool UsePushSlot>
__device__ void ukv_copy_round_rows_fast_p16(
    const UkvCopyArgs& args, const FetchRequest* __restrict__ snapshot,
    const UkvPushSlot* __restrict__ push_slot, uint32_t request_count,
    uint32_t total_pages, uint32_t layer_index, uint32_t staging_slot_base,
    uint64_t layer_offset, bool token_rows, uint32_t fetch_ctas,
    uint32_t* __restrict__ ticket_counter,
    uint32_t* __restrict__ trace_rows_acc) {
  constexpr uint32_t kPageRows = 16u;
  constexpr uint64_t kFull = 0xFFFFull;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t local_warp = threadIdx.x >> 5;
  const uint32_t local_warps = blockDim.x >> 5;
  const uint32_t warps = fetch_ctas * local_warps;
  const uint32_t global_warp = local_warp * fetch_ctas + blockIdx.x;

  // Per-round request table cache in static SMEM (L2-coherent .cg, no L1 flush).
  constexpr int32_t kUncached = INT32_MIN;
  __shared__ uint32_t s_offsets[UKV_MAX_BATCH_REQUESTS + 1];
  __shared__ int32_t s_row_offset[UKV_MAX_BATCH_REQUESTS];
  __shared__ uint32_t s_num_pages[UKV_MAX_BATCH_REQUESTS];
  const uint32_t* __restrict__ req_offsets =
      UsePushSlot ? push_slot->request_page_offsets
                  : snapshot->request_page_offsets;
  const uint64_t* __restrict__ req_ids =
      UsePushSlot ? push_slot->prefill_request_ids
                  : snapshot->prefill_request_ids;
  for (uint32_t r = threadIdx.x; r <= request_count; r += blockDim.x) {
    s_offsets[r] = req_offsets[r];
  }
  for (uint32_t r = threadIdx.x; r < request_count; r += blockDim.x) {
    const int slot = ukv_lookup_request_slot_cg(req_ids[r]);
    uint32_t num_pages = 0;
    int32_t row_offset = kUncached;
    if (slot >= 0) {
      ukv_load_request_slot_cg(slot, &num_pages, &row_offset);
    }
    s_row_offset[r] = row_offset;
    s_num_pages[r] = num_pages;
  }
  __syncthreads();

  const uint64_t slot_bytes = args.destination_slot_bytes;
  const uint32_t slot_vecs = static_cast<uint32_t>(slot_bytes >> 4);
  const uint64_t row_base = static_cast<uint64_t>(staging_slot_base) * kPageRows;
  const uint64_t staging_tokens = (args.staging_bytes / slot_bytes) * kPageRows;

  // Dynamic SMEM layout per warp:
  //   [s_src: 480 * u64][s_wsrc: 32 * u64][s_dst: 480 * u32][s_wdst: 32 * u32]
  uint8_t* const warp_smem =
      ukv_smem + static_cast<size_t>(local_warp) * kFastRowWarpSmemBytes;
  uint64_t* const s_src = reinterpret_cast<uint64_t*>(warp_smem);
  uint64_t* const s_wsrc = s_src + kFastRowMaxWarpRows;
  uint32_t* const s_dst =
      reinterpret_cast<uint32_t*>(s_wsrc + kFastRowMaxWhole);
  uint32_t* const s_wdst = s_dst + kFastRowMaxWarpRows;
  uint4* const dst_base = reinterpret_cast<uint4*>(args.staging_base);
  const uint32_t mid_row = lane >> 3;
  const uint32_t mid_vec = lane & 7u;

  auto resolve_one = [&](uint32_t page, uint32_t lpage, uint32_t srow,
                         uint64_t rows, uint64_t* src_ptr_out,
                         uint64_t* first_tok_out) -> bool {
    int32_t lo = 0;
    int32_t hi = static_cast<int32_t>(request_count);
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (s_offsets[mid] <= page) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    const int32_t r = lo - 1;
    if (r < 0 || r >= static_cast<int32_t>(request_count)) {
      ukv_raise_fault(args.control, UKV_FAULT_BAD_OFFSETS, r);
      return false;
    }
    int32_t block = -1;
    if (s_row_offset[r] == kUncached) {
      const int slot = ukv_find_request_slot(args, req_ids[r]);
      if (slot < 0) return false;
      uint32_t np = 0;
      int32_t ro = 0;
      ukv_load_request_slot(slot, &np, &ro);
      if (!ukv_resolve_row(args, np, ro, layer_index, lpage, &block)) {
        return false;
      }
    } else if (!ukv_resolve_row_fast(args, s_num_pages[r], s_row_offset[r],
                                     layer_index, lpage, &block)) {
      return false;
    }
    const uint64_t source =
        static_cast<uint64_t>(block) * args.frame_stride_bytes + layer_offset;
    const uint64_t token =
        row_base + (token_rows ? uint64_t{srow} : uint64_t{page} * kPageRows);
    if (source + args.payload_bytes > args.packed_bytes ||
        (rows & ~kFull) != 0ull ||
        token + static_cast<uint64_t>(__popcll(rows)) > staging_tokens ||
        (token_rows && rows == kFull && (token & 15ull) != 0ull)) {
      ukv_raise_fault(args.control, UKV_FAULT_ADDRESS_RANGE,
                      static_cast<int32_t>(page));
      return false;
    }
    *src_ptr_out = reinterpret_cast<uint64_t>(args.packed_base + source);
    *first_tok_out = token;
    return true;
  };

  // Claim strategy:
  //   - Small plans (<= 32 * warps): zero-atomic contiguous 4-page micro-chunks
  //     interleaved across warps (preserves L2/cache-line locality while
  //     spreading full-page clusters evenly across warps & CTAs).
  //   - Large plans (> 32 * warps): contiguous 24-page static blocks per warp
  //     (zero atomic, 100% cache-line & staging coalescing) + descending
  //     dynamic ticket pool (16 -> 8 -> 4 pages/claim).
  const bool all_static = (total_pages <= 32u * warps);
  const uint32_t static_pages = all_static ? total_pages : (24u * warps);
  const uint32_t pool_pages = total_pages - static_pages;

  const uint32_t hold16 = 8u * warps;
  const uint32_t keep16 = min(pool_pages, hold16);
  const uint32_t t16_cnt = (pool_pages - keep16) / 16u;
  const uint32_t rem8 = pool_pages - t16_cnt * 16u;
  const uint32_t hold8 = 2u * warps;
  const uint32_t keep8 = min(rem8, hold8);
  const uint32_t t8_cnt = (rem8 - keep8) / 8u;
  const uint32_t rem4 = rem8 - t8_cnt * 8u;
  const uint32_t t4_cnt = (rem4 + 3u) / 4u;
  const uint32_t total_tickets = t16_cnt + t8_cnt + t4_cnt;

  auto decode_ticket = [&](uint32_t t, uint32_t* base_out, uint32_t* cnt_out) {
    if (t >= total_tickets) {
      *base_out = total_pages;
      *cnt_out = 0u;
    } else if (t < t16_cnt) {
      *base_out = static_pages + t * 16u;
      *cnt_out = 16u;
    } else if (t < t16_cnt + t8_cnt) {
      *base_out = static_pages + t16_cnt * 16u + (t - t16_cnt) * 8u;
      *cnt_out = 8u;
    } else {
      const uint32_t b =
          static_pages + t16_cnt * 16u + t8_cnt * 8u + (t - t16_cnt - t8_cnt) * 4u;
      *base_out = b;
      *cnt_out = (b < total_pages) ? min(4u, total_pages - b) : 0u;
    }
  };

  auto st_v4 = [&](uint4* p, const uint4& val) {
    if constexpr (UseMulticast) {
      ukv_store_vec4_multimem(p, val);
    } else {
      *p = val;
    }
  };

  bool is_static = true;
  uint32_t dyn_base = 0u;
  uint32_t dyn_cnt = 0u;
  uint32_t warp_rows_total = 0u;

  for (;;) {
    uint32_t page = total_pages;
    bool in_plan = false;
    if (is_static) {
      if (all_static) {
        // Contiguous 4-page micro-chunks interleaved across warps
        const uint32_t chunk = lane >> 2;
        const uint32_t sub = lane & 3u;
        page = (global_warp + chunk * warps) * 4u + sub;
        in_plan = (page < static_pages);
      } else {
        // Contiguous 24-page block per warp (optimal L2 & NVLS locality)
        page = global_warp * 24u + lane;
        in_plan = (lane < 24u) && (page < static_pages);
      }
    } else {
      if (dyn_cnt == 0u) break;
      page = dyn_base + lane;
      in_plan = (lane < dyn_cnt) && (page < total_pages);
    }

    uint64_t rows = 0ull;
    uint64_t src_ptr = 0ull;
    uint64_t first_tok = 0ull;
    bool ok = false;
    if (in_plan) {
      uint32_t lpage = 0u;
      uint32_t srow = 0u;
      if constexpr (UsePushSlot) {
        const uint64_t packed = push_slot->packed_pages[page];
        ukv_unpack_push_page(packed, &lpage, &srow, &rows);
      } else {
        rows = snapshot->row_masks[page];
        lpage = snapshot->logical_page_ids[page];
        srow = token_rows ? snapshot->staging_rows[page] : 0u;
      }
      if (rows != 0ull) {
        ok = resolve_one(page, lpage, srow, rows, &src_ptr, &first_tok);
      }
    }

    const uint32_t m16 = ok ? static_cast<uint32_t>(rows) : 0u;
    const bool is_whole = (m16 == 0xFFFFu);
    const unsigned whole_mask = __ballot_sync(0xffffffffu, is_whole);
    const uint32_t num_whole = static_cast<uint32_t>(__popc(whole_mask));
    const uint32_t nrows = (!is_whole) ? static_cast<uint32_t>(__popc(m16)) : 0u;
    uint32_t incl = nrows;
#pragma unroll
    for (uint32_t o = 1u; o < 32u; o <<= 1) {
      const uint32_t up = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += up;
    }
    const uint32_t excl = incl - nrows;
    const uint32_t total_rows = __shfl_sync(0xffffffffu, incl, 31);
    warp_rows_total += total_rows + num_whole * kPageRows;

    if (is_whole) {
      const uint32_t widx =
          static_cast<uint32_t>(__popc(whole_mask & ((1u << lane) - 1u)));
      s_wsrc[widx] = src_ptr;
      s_wdst[widx] = static_cast<uint32_t>(first_tok >> 4) * slot_vecs;
    } else if (nrows > 0u) {
      uint32_t mask = m16;
      uint32_t pos = excl;
      uint64_t tok = first_tok;
      while (mask != 0u) {
        const uint32_t r = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
        s_src[pos] = src_ptr + static_cast<uint64_t>(r) * kRowBytes;
        const uint32_t dvec = static_cast<uint32_t>(tok >> 4) * slot_vecs +
                              static_cast<uint32_t>(tok & 15ull) *
                                  UKV_MASKED_ROW_VECTORS;
        s_dst[pos] = dvec;
        ++pos;
        ++tok;
        mask &= mask - 1u;
      }
    }
    __syncwarp();

    // Draw next dynamic ticket while still holding current descriptor table.
    uint32_t next_t = total_tickets;
    if (!all_static && lane == 0u) {
      next_t = atomicInc(ticket_counter, 0x7fffffffu);
    }
    next_t = __shfl_sync(0xffffffffu, next_t, 0);

    // Unified 3-stage register pipeline (single v0/v1/v2 array -> 0 stack spill):
    //   - Steps [0, wsteps): whole-page contiguous 10.5 KiB bursts (2 steps/page,
    //     328 uint4 = 10 full-warp 512 B + 1 quarter-warp 128 B per step).
    //   - Steps [wsteps, total_steps): partial-page 8 rows/step, 32+8+1
    //     decomposition with 32-row batched tail coalescing on (q & 24) == 0.
    const uint32_t wsteps = num_whole * 2u;
    const uint32_t psteps = (total_rows + 7u) >> 3;
    const uint32_t total_steps = wsteps + psteps;
    if (total_steps > 0u) {
      constexpr uint32_t kHalfVecs = 328u;
      auto load_step = [&](uint32_t st, uint4 (&v)[11]) {
        if (st >= total_steps) return;
        if (st < wsteps) {
          const uint4* sp =
              reinterpret_cast<const uint4*>(s_wsrc[st >> 1]) +
              ((st & 1u) ? kHalfVecs : 0u);
#pragma unroll
          for (uint32_t j = 0u; j < 10u; ++j) {
            v[j] = ukv_ld_global_v4(sp + j * 32u + lane);
          }
          if (lane < 8u) {
            v[10] = ukv_ld_global_v4(sp + 320u + lane);
          }
          return;
        }
        const uint32_t q = (st - wsteps) * 8u;
        const uint32_t n = min(8u, total_rows - q);
        const bool tail_grp = ((q & 24u) == 0u);
        if (n == 8u) {
          {
            const ulonglong2 p = *reinterpret_cast<const ulonglong2*>(s_src + q);
            v[0] = ukv_ld_global_v4(reinterpret_cast<const uint4*>(p.x) + lane);
            v[1] = ukv_ld_global_v4(reinterpret_cast<const uint4*>(p.y) + lane);
          }
          {
            const ulonglong2 p =
                *reinterpret_cast<const ulonglong2*>(s_src + q + 2u);
            v[2] = ukv_ld_global_v4(reinterpret_cast<const uint4*>(p.x) + lane);
            v[3] = ukv_ld_global_v4(reinterpret_cast<const uint4*>(p.y) + lane);
          }
          {
            const ulonglong2 p =
                *reinterpret_cast<const ulonglong2*>(s_src + q + 4u);
            v[4] = ukv_ld_global_v4(reinterpret_cast<const uint4*>(p.x) + lane);
            v[5] = ukv_ld_global_v4(reinterpret_cast<const uint4*>(p.y) + lane);
          }
          {
            const ulonglong2 p =
                *reinterpret_cast<const ulonglong2*>(s_src + q + 6u);
            v[6] = ukv_ld_global_v4(reinterpret_cast<const uint4*>(p.x) + lane);
            v[7] = ukv_ld_global_v4(reinterpret_cast<const uint4*>(p.y) + lane);
          }
          v[8] = ukv_ld_global_v4(
              reinterpret_cast<const uint4*>(s_src[q + mid_row]) + 32u + mid_vec);
          v[9] = ukv_ld_global_v4(
              reinterpret_cast<const uint4*>(s_src[q + 4u + mid_row]) + 32u +
              mid_vec);
          if (tail_grp && q + lane < total_rows) {
            v[10] = ukv_ld_global_v4(
                reinterpret_cast<const uint4*>(s_src[q + lane]) + 40u);
          }
        } else {
#pragma unroll
          for (uint32_t i = 0u; i < 8u; ++i) {
            if (i < n) {
              v[i] = ukv_ld_global_v4(
                  reinterpret_cast<const uint4*>(s_src[q + i]) + lane);
            }
          }
          if (mid_row < n) {
            v[8] = ukv_ld_global_v4(
                reinterpret_cast<const uint4*>(s_src[q + mid_row]) + 32u +
                mid_vec);
          }
          if (4u + mid_row < n) {
            v[9] = ukv_ld_global_v4(
                reinterpret_cast<const uint4*>(s_src[q + 4u + mid_row]) + 32u +
                mid_vec);
          }
          if (tail_grp && q + lane < total_rows) {
            v[10] = ukv_ld_global_v4(
                reinterpret_cast<const uint4*>(s_src[q + lane]) + 40u);
          }
        }
      };

      auto store_step = [&](uint32_t st, const uint4 (&v)[11]) {
        if (st >= total_steps) return;
        if (st < wsteps) {
          uint4* dp = dst_base + s_wdst[st >> 1] + ((st & 1u) ? kHalfVecs : 0u);
#pragma unroll
          for (uint32_t j = 0u; j < 10u; ++j) {
            st_v4(dp + j * 32u + lane, v[j]);
          }
          if (lane < 8u) {
            st_v4(dp + 320u + lane, v[10]);
          }
          return;
        }
        const uint32_t q = (st - wsteps) * 8u;
        const uint32_t n = min(8u, total_rows - q);
        const bool tail_grp = ((q & 24u) == 0u);
        if (n == 8u) {
          {
            const uint4 lo = *reinterpret_cast<const uint4*>(s_dst + q);
            st_v4(dst_base + lo.x + lane, v[0]);
            st_v4(dst_base + lo.y + lane, v[1]);
            st_v4(dst_base + lo.z + lane, v[2]);
            st_v4(dst_base + lo.w + lane, v[3]);
          }
          {
            const uint4 hi = *reinterpret_cast<const uint4*>(s_dst + q + 4u);
            st_v4(dst_base + hi.x + lane, v[4]);
            st_v4(dst_base + hi.y + lane, v[5]);
            st_v4(dst_base + hi.z + lane, v[6]);
            st_v4(dst_base + hi.w + lane, v[7]);
          }
          st_v4(dst_base + s_dst[q + mid_row] + 32u + mid_vec, v[8]);
          st_v4(dst_base + s_dst[q + 4u + mid_row] + 32u + mid_vec, v[9]);
          if (tail_grp && q + lane < total_rows) {
            st_v4(dst_base + s_dst[q + lane] + 40u, v[10]);
          }
        } else {
#pragma unroll
          for (uint32_t i = 0u; i < 8u; ++i) {
            if (i < n) {
              st_v4(dst_base + s_dst[q + i] + lane, v[i]);
            }
          }
          if (mid_row < n) {
            st_v4(dst_base + s_dst[q + mid_row] + 32u + mid_vec, v[8]);
          }
          if (4u + mid_row < n) {
            st_v4(dst_base + s_dst[q + 4u + mid_row] + 32u + mid_vec, v[9]);
          }
          if (tail_grp && q + lane < total_rows) {
            st_v4(dst_base + s_dst[q + lane] + 40u, v[10]);
          }
        }
      };

      uint4 v0[11], v1[11], v2[11];
      uint32_t s0 = 0u, s1 = 1u, s2 = 2u;
      load_step(s0, v0);
      load_step(s1, v1);
      load_step(s2, v2);
      while (s0 < total_steps) {
        store_step(s0, v0);
        s0 += 3u;
        load_step(s0, v0);
        if (s1 >= total_steps) break;
        store_step(s1, v1);
        s1 += 3u;
        load_step(s1, v1);
        if (s2 >= total_steps) break;
        store_step(s2, v2);
        s2 += 3u;
        load_step(s2, v2);
      }
      if (s1 < total_steps) store_step(s1, v1);
      if (s2 < total_steps) store_step(s2, v2);
    }

    if (all_static) break;
    is_static = false;
    decode_ticket(next_t, &dyn_base, &dyn_cnt);
  }

  if (trace_rows_acc != nullptr && lane == 0u && warp_rows_total > 0u) {
    atomicAdd(trace_rows_acc, warp_rows_total);
  }
}

// copy_mode 9 on two-segment pages (DeepSeek V4): a page holds the value rows
// (kValueVectors 16-byte vectors) of its kPageRows tokens, then their
// kScaleBytes scale rows. A page's staged rows are the tokens
// [first, first + rows) of the event's token stream, token t being row
// t % kPageRows of staging slot t / kPageRows in both segments, so the decode
// side reads a staged token as it reads a token of a page. ``first`` is the
// start of the page's own slot, or FetchRequest::staging_rows with
// ``token_rows``, where one page's rows may straddle two slots.
//
// The row stream is the one above: kChunkRows rows per pipeline step, four
// steps per double-buffered descriptor group, three steps in flight. Each
// row also moves its scale word, through the lane that holds the row's
// descriptor.
template <uint32_t kPageRows, uint32_t kValueVectors, uint32_t kScaleBytes,
          uint32_t kChunkRows, bool UseMulticast = false>
__device__ void ukv_copy_round_split_rows(
    const UkvCopyArgs& args, const FetchRequest* __restrict__ snapshot,
    uint32_t request_count, uint32_t total_pages, uint64_t layer_offset,
    bool token_rows, uint32_t fetch_ctas, uint64_t* debug_times) {
  static_assert(kScaleBytes == 8u, "a scale row moves as one 8-byte word");
  constexpr uint32_t kValueBytes = kValueVectors * 16u;
  constexpr uint64_t kScaleOffset = uint64_t{kPageRows} * kValueBytes;
  constexpr uint64_t kFull =
      kPageRows >= 64u ? ~0ull : (1ull << kPageRows) - 1ull;
  constexpr uint32_t kLanesPerRow = 32u / kChunkRows;
  constexpr uint32_t kChunkVectors = kValueVectors / kLanesPerRow;
  static_assert(
      kChunkRows * kLanesPerRow == 32u && kValueVectors % kLanesPerRow == 0u,
      "a step's rows split evenly over the warp's lanes");
  constexpr uint32_t kGroupChunks = 4;
  constexpr uint32_t kGroupRows = kChunkRows * kGroupChunks;
  static_assert(kGroupRows <= 32u);
  const uint32_t lane = threadIdx.x % 32u;
  const uint32_t warps = (fetch_ctas * blockDim.x) / 32u;

  constexpr int32_t kUncached = INT32_MIN;
  __shared__ uint32_t s_offsets[UKV_MAX_BATCH_REQUESTS + 1];
  __shared__ int32_t s_row_offset[UKV_MAX_BATCH_REQUESTS];
  __shared__ uint32_t s_num_pages[UKV_MAX_BATCH_REQUESTS];
  for (uint32_t r = threadIdx.x; r <= request_count; r += blockDim.x) {
    s_offsets[r] = snapshot->request_page_offsets[r];
  }
  for (uint32_t r = threadIdx.x; r < request_count; r += blockDim.x) {
    const int slot = ukv_lookup_request_slot(snapshot->prefill_request_ids[r]);
    uint32_t num_pages = 0;
    int32_t row_offset = kUncached;
    if (slot >= 0) {
      ukv_load_request_slot(slot, &num_pages, &row_offset);
    }
    s_row_offset[r] = row_offset;
    s_num_pages[r] = num_pages;
  }
  __syncthreads();
  const uint32_t layer_index = snapshot->layer_index;
  const uint64_t slot_bytes = args.destination_slot_bytes;
  const uint64_t row_base =
      static_cast<uint64_t>(snapshot->staging_slot_base) * kPageRows;
  const uint64_t staging_tokens = (args.staging_bytes / slot_bytes) * kPageRows;
  // Source page and first staged token of compact page ``page``.
  auto resolve = [&](uint32_t page, uint64_t rows, uint64_t* src,
                     uint64_t* first) -> bool {
    int32_t lo = 0;
    int32_t hi = static_cast<int32_t>(request_count);
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (s_offsets[mid] <= page) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    const int32_t r = lo - 1;
    if (r < 0 || r >= static_cast<int32_t>(request_count)) {
      ukv_raise_fault(args.control, UKV_FAULT_BAD_OFFSETS, r);
      return false;
    }
    int32_t block;
    if (s_row_offset[r] == kUncached) {
      if (!ukv_resolve_page_block(args, snapshot, request_count, page,
                                  &block)) {
        return false;
      }
    } else if (!ukv_resolve_row(args, s_num_pages[r], s_row_offset[r],
                                layer_index, snapshot->logical_page_ids[page],
                                &block)) {
      return false;
    }
    const uint64_t source =
        static_cast<uint64_t>(block) * args.frame_stride_bytes + layer_offset;
    const uint64_t token =
        row_base + (token_rows ? uint64_t{snapshot->staging_rows[page]}
                               : uint64_t{page} * kPageRows);
    // A whole page is a slot of its own: the admission copies it as one.
    if (source + args.payload_bytes > args.packed_bytes ||
        (rows & ~kFull) != 0ull ||
        token + static_cast<uint64_t>(__popcll(rows)) > staging_tokens ||
        (rows == kFull && token % kPageRows != 0u)) {
      ukv_raise_fault(args.control, UKV_FAULT_ADDRESS_RANGE,
                      static_cast<int32_t>(page));
      return false;
    }
    *src = source;
    *first = token;
    return true;
  };

  const uint32_t width =
      min(kBlockPages, max(1u, (total_pages + warps - 1u) / warps));
  auto claim_block = [&](uint64_t* src, uint64_t* first, uint64_t* rows,
                         unsigned* mask) -> bool {
    uint32_t base = 0;
    if (lane == 0u) {
      base = atomicAdd(args.next_page_index, width);
    }
    base = __shfl_sync(0xffffffffu, base, 0);
    const bool in_plan = lane < width && base + lane < total_pages;
    bool ok = false;
    *rows = 0;
    if (in_plan) {
      *rows = snapshot->row_masks[base + lane];
      ok = resolve(base + lane, *rows, src, first) && *rows != 0ull;
    }
    *mask = __ballot_sync(0xffffffffu, ok);
    return __ballot_sync(0xffffffffu, in_plan) != 0u;
  };

  // UKV_DEBUG_TIMING (lane 0 of each warp): slot 25 claim cycles, 26 row
  // stream cycles, 27 claims, 28 row steps.
  const bool timing = debug_times != nullptr && lane == 0u;
  uint64_t cur_src = 0, cur_first = 0, cur_rows = 0;
  uint64_t nxt_src = 0, nxt_first = 0, nxt_rows = 0;
  unsigned cur_mask = 0, nxt_mask = 0;
  bool more = claim_block(&cur_src, &cur_first, &cur_rows, &cur_mask);
  while (more) {
    const uint64_t t_claim = timing ? clock64() : 0;
    const bool nxt_more =
        claim_block(&nxt_src, &nxt_first, &nxt_rows, &nxt_mask);
    const uint64_t t_stream = timing ? clock64() : 0;
    if (timing) {
      ukv_debug_add(&debug_times[25], t_stream - t_claim);
      ukv_debug_add(&debug_times[27], 1ull);
    }

    const uint32_t nrows = ((cur_mask >> lane) & 1u)
                               ? static_cast<uint32_t>(__popcll(cur_rows))
                               : 0u;
    uint32_t incl = nrows;
  #pragma unroll
    for (uint32_t o = 1; o < 32u; o <<= 1) {
      const uint32_t up = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) {
        incl += up;
      }
    }
    const uint32_t excl = incl - nrows;
    const uint32_t total_rows = __shfl_sync(0xffffffffu, incl, 31);
    const uint32_t chunks = (total_rows + kChunkRows - 1u) / kChunkRows;

    // Row group * kGroupRows + lane of the stream: value and scale source
    // and destination offsets.
    auto describe = [&](uint32_t group, uint64_t* s, uint64_t* d, uint64_t* ss,
                        uint64_t* sd) {
      const uint32_t q = group * kGroupRows + lane;
      uint32_t p = 0;
  #pragma unroll
      for (uint32_t step = 16; step > 0u; step >>= 1) {
        if (__shfl_sync(0xffffffffu, incl, p + step - 1u) <= q) {
          p += step;
        }
      }
      p = p > 31u ? 31u : p;
      const uint32_t rank = q - __shfl_sync(0xffffffffu, excl, p);
      const uint64_t m = __shfl_sync(0xffffffffu, cur_rows, p);
      const uint64_t ps = __shfl_sync(0xffffffffu, cur_src, p);
      const uint64_t pt = __shfl_sync(0xffffffffu, cur_first, p);
      const uint32_t row = m == kFull ? rank : nth_set_bit(m, rank);
      const uint64_t t = pt + rank;
      const uint64_t slot = (t / kPageRows) * slot_bytes;
      const uint32_t r = static_cast<uint32_t>(t % kPageRows);
      *s = ps + uint64_t{row} * kValueBytes;
      *d = slot + uint64_t{r} * kValueBytes;
      *ss = ps + kScaleOffset + uint64_t{row} * kScaleBytes;
      *sd = slot + kScaleOffset + uint64_t{r} * kScaleBytes;
    };

    if (chunks != 0u) {
      uint64_t src0 = 0, dst0 = 0, ssrc0 = 0, sdst0 = 0;
      uint64_t src1 = 0, dst1 = 0, ssrc1 = 0, sdst1 = 0;
      describe(0, &src0, &dst0, &ssrc0, &sdst0);
      uint32_t next_chunk = 0;
      auto take = [&](uint32_t* c) -> bool {
        if (next_chunk >= chunks) {
          return false;
        }
        *c = next_chunk++;
        if (*c != 0u && *c % kGroupChunks == 0u) {
          const uint32_t g = *c / kGroupChunks;
          if (g & 1u) {
            describe(g, &src1, &dst1, &ssrc1, &sdst1);
          } else {
            describe(g, &src0, &dst0, &ssrc0, &sdst0);
          }
        }
        return true;
      };
      // A step's rows are lanes [first, first + n) of its group. Lane L
      // moves vectors L % kLanesPerRow + kLanesPerRow * k of the step's row
      // L / kLanesPerRow: one shuffled row base per lane and step, and
      // whole or partial pages take the same path.
      auto row_base = [&](uint32_t first, uint64_t base) {
        return __shfl_sync(0xffffffffu, base, first + lane / kLanesPerRow) +
               uint64_t{lane % kLanesPerRow} * 16u;
      };
      auto load_rows = [&](uint32_t c, uint4* staged, uint2* scale) {
        const bool odd = (c / kGroupChunks) & 1u;
        const uint32_t first = (c % kGroupChunks) * kChunkRows;
        const uint32_t n = min(kChunkRows, total_rows - c * kChunkRows);
        const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(
            args.packed_base + row_base(first, odd ? src1 : src0));
        if (lane / kLanesPerRow < n) {
  #pragma unroll
          for (uint32_t k = 0; k < kChunkVectors; ++k) {
            staged[k] = src4[k * kLanesPerRow];
          }
        }
        if (lane >= first && lane < first + n) {
          *scale = *reinterpret_cast<const uint2*>(args.packed_base +
                                                   (odd ? ssrc1 : ssrc0));
        }
      };
      auto store_rows = [&](uint32_t c, const uint4* staged,
                            const uint2& scale) {
        const bool odd = (c / kGroupChunks) & 1u;
        const uint32_t first = (c % kGroupChunks) * kChunkRows;
        const uint32_t n = min(kChunkRows, total_rows - c * kChunkRows);
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(
            args.staging_base + row_base(first, odd ? dst1 : dst0));
        if (lane / kLanesPerRow < n) {
  #pragma unroll
          for (uint32_t k = 0; k < kChunkVectors; ++k) {
            if constexpr (UseMulticast) {
              ukv_store_vec4_multimem(dst4 + k * kLanesPerRow, staged[k]);
            } else {
              dst4[k * kLanesPerRow] = staged[k];
            }
          }
        }
        if (lane >= first && lane < first + n) {
          void* sdst_ptr = args.staging_base + (odd ? sdst1 : sdst0);
          if constexpr (UseMulticast) {
            ukv_store_vec2_multimem(sdst_ptr, scale);
          } else {
            *reinterpret_cast<uint2*>(sdst_ptr) = scale;
          }
        }
      };

      uint4 staged_a[kChunkVectors];
      uint4 staged_b[kChunkVectors];
      uint4 staged_c[kChunkVectors];
      uint2 scale_a = {0u, 0u}, scale_b = {0u, 0u}, scale_c = {0u, 0u};
      uint32_t ca = 0, cb = 0, cc = 0;
      bool held_a = take(&ca);
      if (held_a) {
        load_rows(ca, staged_a, &scale_a);
      }
      bool held_b = take(&cb);
      if (held_b) {
        load_rows(cb, staged_b, &scale_b);
      }
      bool held_c = take(&cc);
      if (held_c) {
        load_rows(cc, staged_c, &scale_c);
      }
      while (true) {
        if (!held_a) {
          break;
        }
        store_rows(ca, staged_a, scale_a);
        held_a = take(&ca);
        if (held_a) {
          load_rows(ca, staged_a, &scale_a);
        }
        if (!held_b) {
          break;
        }
        store_rows(cb, staged_b, scale_b);
        held_b = take(&cb);
        if (held_b) {
          load_rows(cb, staged_b, &scale_b);
        }
        if (!held_c) {
          break;
        }
        store_rows(cc, staged_c, scale_c);
        held_c = take(&cc);
        if (held_c) {
          load_rows(cc, staged_c, &scale_c);
        }
      }
      if (held_b) {
        store_rows(cb, staged_b, scale_b);
      }
      if (held_c) {
        store_rows(cc, staged_c, scale_c);
      }
      if (held_a) {
        store_rows(ca, staged_a, scale_a);
      }
    }
    if (timing) {
      ukv_debug_add(&debug_times[26], clock64() - t_stream);
      ukv_debug_add(&debug_times[28], chunks);
    }

    cur_src = nxt_src;
    cur_first = nxt_first;
    cur_rows = nxt_rows;
    cur_mask = nxt_mask;
    more = nxt_more;
  }
}

// DeepSeek V4's engine: 16 tokens of 576 value + 8 scale bytes per page, 8
// rows (288 vectors, 9 per lane) per step.
constexpr uint32_t kDsv4ChunkRows = 8;

}  // namespace ukv_masked

// The DeepSeek V4 row engine candidate: the ukv-peer-copy-rows-dsv4
// contract's ukv_copy_init / ukv_copy_round_rows, generated from a candidate
// kernel.py by pd_dsv4_run/aka_mode9/contract.py.
namespace ukv_masked_candidate {
  #include "ukv_copy_candidate_rows.cuh"
}  // namespace ukv_masked_candidate
constexpr int UKV_ROWS_CANDIDATE_THREADS =
    ukv_masked_candidate::UKV_CANDIDATE_ROWS_THREADS;
// The candidate is compiled for exactly this many fetch CTAs (its static work
// split cannot see gridDim.x, which also counts the writeback CTA).
constexpr int UKV_ROWS_CANDIDATE_CTAS =
    ukv_masked_candidate::UKV_CANDIDATE_ROWS_CTAS;
#else
constexpr int UKV_ROWS_CANDIDATE_THREADS = UKV_MASKED_THREADS;
constexpr int UKV_ROWS_CANDIDATE_CTAS = UKV_PERSISTENT_CTAS;
#endif  // UKV_ENABLE_TMA

// The persistent kernel owns the whole Prefill side of the protocol. Only CTA 0
// touches the shared slot, because it releases the slot early — right after
// snapshotting — so the other CTAs must wake on a separate, monotonically
// increasing signal instead of on the slot itself.
// CandidateEngine instantiates copy_mode 8 on its own: modes 0-7 are compiled
// out so they do not shape the candidate's register allocation and schedule,
// which must match what the ukv-peer-copy evaluator measured. MaskedLayout
// (copy_mode 9) selects the row engine of the page geometry.
template <bool WritebackTiming, bool CandidateEngine,
          int MaskedLayout = UKV_MASKED_NONE>
__global__ __launch_bounds__(
    MaskedLayout == UKV_MASKED_DSV4_CANDIDATE ? UKV_ROWS_CANDIDATE_THREADS
    : MaskedLayout != UKV_MASKED_NONE
        ? UKV_MASKED_THREADS
        : 320) void ukv_peer_fetch_persistent_kernel(const __grid_constant__
                                                         UkvPersistentArgs
                                                             args) {
  constexpr bool MaskedEngine = MaskedLayout != UKV_MASKED_NONE;
  extern __shared__ __align__(128) uint8_t ukv_smem[];
  __shared__ uint32_t s_state;
  __shared__ uint32_t s_page;

  // With conservation writeback enabled, the last CTA is reserved for the
  // writeback worker and never joins fetch rounds; the grid barrier below
  // must therefore count fetch CTAs only.
  const int has_writeback_cta =
      (args.conserve_pool && args.writeback_descriptors != nullptr) ? 1 : 0;
  if (has_writeback_cta && blockIdx.x == gridDim.x - 1) {
    ukv_writeback_main<WritebackTiming>(args);
    return;
  }

  FetchRequest* snapshot = args.snapshot;
  FetchControl* control = args.control;
  const bool leader = (blockIdx.x == 0);
  const uint32_t num_ctas =
      gridDim.x - static_cast<uint32_t>(has_writeback_cta);
  uint32_t round = 1u;
  (void)ukv_smem;
#if defined(UKV_ENABLE_TMA)
  // Phase bits for the mode-1 pipeline's mbarriers; declared at kernel scope
  // because the parity must persist across rounds.
  __shared__ uint32_t s_tma_phase[UKV_PIPELINE_SLOTS];
#endif

#if defined(UKV_ENABLE_TMA)
  __shared__ uint32_t s_candidate_phase[UKV_PHASE_WORDS];
  const UkvCopyArgs& copy_args = args.copy;
  if (CandidateEngine) {
    for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(UKV_PHASE_WORDS);
         i += blockDim.x) {
      s_candidate_phase[i] = 0u;
    }
    __syncthreads();
    if constexpr (MaskedLayout == UKV_MASKED_DSV4_CANDIDATE) {
      ukv_masked_candidate::ukv_copy_init(copy_args, s_candidate_phase);
    } else {
      ukv_candidate::ukv_copy_init(copy_args, s_candidate_phase);
    }
    __syncthreads();
  }
  if (!CandidateEngine && (args.copy_mode == 1 || args.copy_mode == 3 ||
                           (args.copy_mode >= 5 && args.copy_mode <= 7))) {
    // One-time init for the pipelined copy engine: the mbarriers and their
    // phase bits live for the kernel's whole lifetime (parity continues
    // across rounds), so they are initialized once here rather than per page.
    if (threadIdx.x == 0) {
      const uint32_t slot_pitch = (args.payload_bytes + 127u) & ~127u;
      uint64_t* mbars = reinterpret_cast<uint64_t*>(
          ukv_smem + args.pipeline_slots * slot_pitch);
      for (uint32_t j = 0; j < args.pipeline_slots; ++j) {
        ukv_mbarrier_init(&mbars[j], 1u);
        s_tma_phase[j] = 0u;
      }
    }
    __syncthreads();
  }
#endif

  while (true) {
    if (leader) {
      if (threadIdx.x == 0) {
        ukv_debug_stamp(args.debug_times, 15);
        uint64_t dbg_t0 = args.debug_times ? clock64() : 0;
        while (true) {
          if (atomicAdd(args.stop_flag, 0) != 0) {
            s_state = 1u;
            break;
          }
          if (ukv_acquire_load_u32(&control->request_ready) != 0u) {
            s_state = 2u;
            ukv_debug_stamp(args.debug_times, 10);
            break;
          }
          __nanosleep(512);
        }
        if (args.debug_times) {
          ukv_debug_add(&args.debug_times[0], clock64() - dbg_t0);
          ukv_debug_add(&args.debug_times[6], 1ull);
        }
      }
      __syncthreads();
      if (s_state == 1u) {
        if (threadIdx.x == 0) {
          // Wake the followers so they can exit too.
          atomicExch(args.snapshot_seq, 0xffffffffu);
        }
        return;
      }

      // copy_mode 9 issues every snapshot read before any store: the header,
      // the whole offset and id arrays (entries past request_count go unused)
      // and, speculatively, the first kPrefetchBatch * blockDim page entries,
      // so a plan that small costs one round trip over the peer link instead
      // of three.
      constexpr uint32_t kPrefetchBatch = 8;
      constexpr bool prefetch = MaskedEngine;
      // Token-addressed staging also snapshots each page's first row.
      const bool token_rows = MaskedEngine && args.token_rows != 0;
      uint32_t pre_offsets[2] = {0u, 0u};
      uint64_t pre_ids[2] = {0ull, 0ull};
      uint32_t pre_pages[kPrefetchBatch];
      uint64_t pre_masks[kPrefetchBatch];
      uint32_t pre_rows[kPrefetchBatch];
      if constexpr (prefetch) {
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
          const uint32_t r = threadIdx.x + k * blockDim.x;
          if (r <= UKV_MAX_BATCH_REQUESTS) {
            pre_offsets[k] = args.request->request_page_offsets[r];
          }
          if (r < UKV_MAX_BATCH_REQUESTS) {
            pre_ids[k] = args.request->prefill_request_ids[r];
          }
        }
#pragma unroll
        for (uint32_t k = 0; k < kPrefetchBatch; ++k) {
          const uint32_t i = threadIdx.x + k * blockDim.x;
          pre_pages[k] = args.request->logical_page_ids[i];
          pre_masks[k] = args.request->row_masks[i];
          pre_rows[k] = token_rows ? args.request->staging_rows[i] : 0u;
        }
      }
      if (threadIdx.x == 0) {
        uint64_t dbg_t1 = args.debug_times ? clock64() : 0;
        uint32_t request_count = args.request->request_count;
        if (request_count > UKV_MAX_BATCH_REQUESTS) {
          // A fault here degrades this round to an empty one instead of
          // trapping: trapping would poison the producer process's whole
          // CUDA context, which every decode process's wait kernel would
          // then observe and independently trap on too.
          ukv_raise_fault(control, UKV_FAULT_BAD_REQUEST_COUNT,
                          static_cast<int32_t>(request_count));
          request_count = 0u;
        }
        snapshot->fetch_seq = args.request->fetch_seq;
        snapshot->layer_index = args.request->layer_index;
        snapshot->staging_slot_base = args.request->staging_slot_base;
        snapshot->request_count = request_count;
        if (args.debug_times) {
          ukv_debug_add(&args.debug_times[1], clock64() - dbg_t1);
        }
      }
      if constexpr (prefetch) {
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
          const uint32_t r = threadIdx.x + k * blockDim.x;
          if (r <= UKV_MAX_BATCH_REQUESTS) {
            snapshot->request_page_offsets[r] = pre_offsets[k];
          }
          if (r < UKV_MAX_BATCH_REQUESTS) {
            snapshot->prefill_request_ids[r] = pre_ids[k];
          }
        }
      }
      __syncthreads();
      const uint32_t request_count = snapshot->request_count;
      if constexpr (!prefetch) {
        for (uint32_t r = threadIdx.x; r <= request_count; r += blockDim.x) {
          snapshot->request_page_offsets[r] =
              args.request->request_page_offsets[r];
        }
        for (uint32_t r = threadIdx.x; r < request_count; r += blockDim.x) {
          snapshot->prefill_request_ids[r] =
              args.request->prefill_request_ids[r];
        }
      }
      __syncthreads();
      if (threadIdx.x == 0 &&
          snapshot->request_page_offsets[request_count] > UKV_MAX_MISS_PAGES) {
        ukv_raise_fault(control, UKV_FAULT_BAD_PAGE_COUNT,
                        static_cast<int32_t>(
                            snapshot->request_page_offsets[request_count]));
        snapshot->request_page_offsets[request_count] = 0u;
      }
      __syncthreads();
      const uint32_t total_pages =
          snapshot->request_page_offsets[request_count];
      if constexpr (prefetch) {
        const uint32_t* __restrict__ ids_from = args.request->logical_page_ids;
        uint32_t* __restrict__ ids_to = snapshot->logical_page_ids;
        const uint64_t* __restrict__ from = args.request->row_masks;
        uint64_t* __restrict__ to = snapshot->row_masks;
        const uint32_t* __restrict__ rows_from = args.request->staging_rows;
        uint32_t* __restrict__ rows_to = snapshot->staging_rows;
#pragma unroll
        for (uint32_t k = 0; k < kPrefetchBatch; ++k) {
          const uint32_t i = threadIdx.x + k * blockDim.x;
          if (i < total_pages) {
            ids_to[i] = pre_pages[k];
            to[i] = pre_masks[k];
            if (token_rows) {
              rows_to[i] = pre_rows[k];
            }
          }
        }
        // Past the prefetch: remote reads over the peer link, a batch issued
        // before storing any, or each thread pays one round trip per entry.
        constexpr uint32_t kBatch = kPrefetchBatch;
        for (uint32_t i = threadIdx.x + kPrefetchBatch * blockDim.x;
             i < total_pages; i += kBatch * blockDim.x) {
          uint32_t ids[kBatch];
          uint64_t v[kBatch];
          uint32_t first[kBatch];
#pragma unroll
          for (uint32_t j = 0; j < kBatch; ++j) {
            const uint32_t k = i + j * blockDim.x;
            ids[j] = k < total_pages ? ids_from[k] : 0u;
            v[j] = k < total_pages ? from[k] : 0ull;
            first[j] = token_rows && k < total_pages ? rows_from[k] : 0u;
          }
#pragma unroll
          for (uint32_t j = 0; j < kBatch; ++j) {
            const uint32_t k = i + j * blockDim.x;
            if (k < total_pages) {
              ids_to[k] = ids[j];
              to[k] = v[j];
              if (token_rows) {
                rows_to[k] = first[j];
              }
            }
          }
        }
      } else {
        for (uint32_t i = threadIdx.x; i < total_pages; i += blockDim.x) {
          snapshot->logical_page_ids[i] = args.request->logical_page_ids[i];
        }
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        *args.next_page_index = 0u;
        // The snapshot and the reset work counter must both be visible before
        // the slot is handed back — so a decode overwrite cannot disturb the
        // copy now in flight — and before the followers start stealing pages.
        __threadfence_system();
        ukv_release_store_u32(&control->request_ready, 0u);
        atomicExch(args.snapshot_seq, round);
        ukv_debug_stamp(args.debug_times, 12);
      }
    } else {
      if (threadIdx.x == 0) {
        while (true) {
          const uint32_t seq = atomicAdd(args.snapshot_seq, 0u);
          if (seq == 0xffffffffu) {
            s_state = 1u;
            break;
          }
          if (seq >= round) {
            s_state = 2u;
            break;
          }
          __nanosleep(128);
        }
      }
      __syncthreads();
      if (s_state == 1u) {
        return;
      }
    }
    __syncthreads();

    const uint32_t fetch_seq = snapshot->fetch_seq;
    const uint32_t request_count = snapshot->request_count;
    const uint32_t total_pages = snapshot->request_page_offsets[request_count];
    const uint32_t layer_index = snapshot->layer_index;
    const bool layer_ok = layer_index < static_cast<uint32_t>(args.num_layers);
    if (!layer_ok) {
      // Skip this round's page copies rather than trapping; every CTA still
      // reaches the completion barrier below so the protocol stays in sync.
      if (threadIdx.x == 0) {
        ukv_raise_fault(control, UKV_FAULT_BAD_LAYER,
                        static_cast<int32_t>(layer_index));
      }
    } else {
      const uint64_t layer_offset = args.layer_offsets[layer_index];

#if defined(UKV_ENABLE_TMA)
      if (CandidateEngine) {
        if constexpr (MaskedLayout == UKV_MASKED_DSV4_CANDIDATE) {
          ukv_masked_candidate::ukv_copy_round_rows(
              copy_args, snapshot, request_count, total_pages, layer_offset,
              args.token_rows != 0, s_candidate_phase);
        } else if constexpr (MaskedLayout == UKV_MASKED_DSV4) {
          ukv_masked::ukv_copy_round_split_rows<
              UKV_ROW_LAYOUT_DSV4.page_rows,
              UKV_ROW_LAYOUT_DSV4.value_bytes / 16u,
              UKV_ROW_LAYOUT_DSV4.scale_bytes, ukv_masked::kDsv4ChunkRows>(
              copy_args, snapshot, request_count, total_pages, layer_offset,
              args.token_rows != 0, num_ctas, args.debug_times);
        } else if constexpr (MaskedEngine) {
          if (args.row_page_rows == 16u) {
            ukv_masked::ukv_copy_round_rows<16u>(
                copy_args, snapshot, request_count, total_pages, layer_offset,
                args.token_rows != 0, num_ctas);
          } else if (args.row_page_rows == 32u) {
            ukv_masked::ukv_copy_round_rows<32u>(
                copy_args, snapshot, request_count, total_pages, layer_offset,
                args.token_rows != 0, num_ctas);
          } else {
            ukv_masked::ukv_copy_round_rows<64u>(
                copy_args, snapshot, request_count, total_pages, layer_offset,
                args.token_rows != 0, num_ctas);
          }
        } else {
          ukv_candidate::ukv_copy_round(copy_args, snapshot, request_count,
                                        total_pages, layer_index, layer_offset,
                                        s_candidate_phase);
        }
        // Every thread retires its own bulk groups and the CTA joins before
        // thread 0 counts it complete: the round's stores may come from any
        // warp.
        ukv_bulk_commit_group();
        ukv_tma_store_wait_group<0>();
        __syncthreads();
      } else if ((args.copy_mode == 1 || args.copy_mode == 3 ||
                  args.copy_mode >= 5) &&
                 args.use_tma != 0) {
        if (args.copy_mode == 1) {
          ukv_tma_pipeline_copy(args, snapshot, request_count, total_pages,
                                layer_index, layer_offset, s_tma_phase);
        } else if (args.copy_mode == 3) {
          ukv_bulk_pipeline_copy(args, snapshot, request_count, total_pages,
                                 layer_index, layer_offset, s_tma_phase);
        } else if (args.copy_mode == 5) {
          ukv_warp_pipeline_copy(args, snapshot, request_count, total_pages,
                                 layer_index, layer_offset, s_tma_phase);
        } else if (args.copy_mode == 6) {
          ukv_pc_pipeline_copy(args, snapshot, request_count, total_pages,
                               layer_index, layer_offset, s_tma_phase);
        } else {
          ukv_split_pipeline_copy(args, snapshot, request_count, total_pages,
                                  layer_index, layer_offset, s_tma_phase);
        }
        // Modes 5-7 drain their stores from several warps; each issuer has
        // waited on its own bulk groups, and the CTA joins before thread 0
        // counts it complete.
        __syncthreads();
      } else if ((args.copy_mode == 2 || args.copy_mode == 4) &&
                 args.use_tma != 0) {
        ukv_hybrid_pipeline_copy(args, snapshot, request_count, total_pages,
                                 layer_index, layer_offset);
      } else {
#endif
        // Work-stealing over pages: per-request page counts are uneven, so a
        // shared counter balances better than a static per-CTA split.
        uint64_t dbg_loop =
            (args.debug_times && threadIdx.x == 0) ? clock64() : 0;
        while (true) {
          const uint64_t dbg_page =
              (args.debug_times && threadIdx.x == 0) ? clock64() : 0;
          uint64_t dbg_t2 =
              (args.debug_times && threadIdx.x == 0) ? clock64() : 0;
          if (threadIdx.x == 0) {
            s_page = atomicAdd(args.next_page_index, 1u);
          }
          __syncthreads();
          if (args.debug_times && threadIdx.x == 0) {
            const uint64_t d = clock64() - dbg_t2;
            ukv_debug_add(&args.debug_times[2], d);
            atomicMax(
                reinterpret_cast<unsigned long long*>(&args.debug_times[22]),
                static_cast<unsigned long long>(d));
          }
          const uint32_t page_index = s_page;
          if (page_index >= total_pages) {
            break;
          }

          uint64_t dbg_t3 =
              (args.debug_times && threadIdx.x == 0) ? clock64() : 0;
          // Owning request of this page: upper_bound - 1 over the CSR offsets.
          int32_t lo = 0;
          int32_t hi = static_cast<int32_t>(request_count);
          while (lo < hi) {
            const int32_t mid = (lo + hi) >> 1;
            if (snapshot->request_page_offsets[mid] <= page_index) {
              lo = mid + 1;
            } else {
              hi = mid;
            }
          }
          const int32_t request_index = lo - 1;
          if (request_index < 0 ||
              request_index >= static_cast<int32_t>(request_count)) {
            if (threadIdx.x == 0) {
              ukv_raise_fault(control, UKV_FAULT_BAD_OFFSETS, request_index);
            }
            continue;
          }
          const uint64_t prefill_request_id =
              snapshot->prefill_request_ids[request_index];
          const uint32_t logical_page_id =
              snapshot->logical_page_ids[page_index];

          int slot = ukv_lookup_request_slot(args.slots, prefill_request_id);
          if (slot < 0) {
            // A freshly handed-off request's install can still be in flight:
            // the eager flush RPC is applied when the producer's current step
            // ends, and a consumer that started on the warm subset publishes
            // its first fetch immediately. That timing race is not an error,
            // so wait for the install within a bounded window; a genuinely
            // unknown id still faults, one bound later.
            const uint64_t deadline =
                ukv_globaltimer() + UKV_UNKNOWN_ID_RETRY_NS;
            if (args.debug_times && threadIdx.x == 0) {
              ukv_debug_add(&args.debug_times[25], 1);
            }
            do {
              __nanosleep(1000);
              slot = ukv_lookup_request_slot(args.slots, prefill_request_id);
            } while (slot < 0 && ukv_globaltimer() < deadline);
            if (slot < 0) {
              if (threadIdx.x == 0) {
                ukv_raise_fault(control, UKV_FAULT_UNKNOWN_REQUEST_ID,
                                static_cast<int32_t>(prefill_request_id));
              }
              continue;
            }
          }
          const uint32_t slot_num_pages = ukv_acquire_load_u32(
              reinterpret_cast<const uint32_t*>(&args.slots[slot].num_pages));
          if (logical_page_id >= slot_num_pages) {
            if (threadIdx.x == 0) {
              ukv_raise_fault(control, UKV_FAULT_BAD_LOGICAL_PAGE,
                              static_cast<int32_t>(logical_page_id));
            }
            continue;
          }
          const int32_t slot_row_offset = static_cast<int32_t>(
              ukv_acquire_load_u32(reinterpret_cast<const uint32_t*>(
                  &args.slots[slot].row_offset)));
          const int64_t row =
              static_cast<int64_t>(slot_row_offset) +
              (args.conserve_pool ? static_cast<int64_t>(layer_index) *
                                        args.max_pages_per_request
                                  : 0) +
              static_cast<int64_t>(logical_page_id);
          if (row < 0 || row >= args.block_row_capacity) {
            if (threadIdx.x == 0) {
              ukv_raise_fault(control, UKV_FAULT_ADDRESS_RANGE,
                              static_cast<int32_t>(row));
            }
            continue;
          }
          const uint32_t* row_epoch =
              reinterpret_cast<const uint32_t*>(args.row_epochs + row);
          // An odd or unstable epoch means a swap is mid-transition, which is
          // transient: the metadata update is a handful of fenced stores. Wait
          // within a bounded window instead of faulting, and use a distinct
          // fault code on expiry so a dead writer is distinguishable from an
          // ownership protocol error and from a missing request.
          const uint64_t epoch_deadline =
              ukv_globaltimer() + UKV_ROW_SWAP_WAIT_NS;
          int32_t physical_block_id = UKV_ROW_OWNED_BY_DECODE;
          bool epoch_stable = false;
          while (ukv_globaltimer() < epoch_deadline) {
            const uint32_t epoch_before = ukv_acquire_load_u32(row_epoch);
            if (epoch_before & 1u) {
              __nanosleep(64);
              continue;
            }
            physical_block_id = args.block_rows[row];
            const uint32_t epoch_after = ukv_acquire_load_u32(row_epoch);
            if (epoch_before == epoch_after) {
              epoch_stable = true;
              break;
            }
            __nanosleep(64);
          }
          if (!epoch_stable) {
            if (threadIdx.x == 0) {
              ukv_raise_fault(control, UKV_FAULT_ROW_SWAP_TIMEOUT,
                              static_cast<int32_t>(logical_page_id));
            }
            continue;
          }
          if (physical_block_id == UKV_ROW_OWNED_BY_DECODE) {
            if (threadIdx.x == 0) {
              // Pack the layer into the high detail bits so the decode side can
              // tell which layer namespace the row belongs to; pages stay in
              // the low 20 bits (UKV_MAX_PAGES_PER_REQUEST < 2^20).
              ukv_raise_fault(control, UKV_FAULT_ROW_OWNED_BY_DECODE,
                              static_cast<int32_t>(logical_page_id) |
                                  (static_cast<int32_t>(layer_index) << 20));
            }
            continue;
          }
          if (physical_block_id < 0) {
            if (threadIdx.x == 0) {
              ukv_raise_fault(control, UKV_FAULT_BAD_PHYSICAL_BLOCK,
                              physical_block_id);
            }
            continue;
          }

          const uint64_t source_offset =
              static_cast<uint64_t>(physical_block_id) *
                  args.frame_stride_bytes +
              layer_offset;
          const uint64_t destination_offset =
              (static_cast<uint64_t>(snapshot->staging_slot_base) +
               static_cast<uint64_t>(page_index)) *
              args.destination_slot_bytes;
          if (source_offset + args.payload_bytes > args.packed_bytes ||
              destination_offset + args.payload_bytes > args.staging_bytes) {
            if (threadIdx.x == 0) {
              ukv_raise_fault(control, UKV_FAULT_ADDRESS_RANGE,
                              static_cast<int32_t>(page_index));
            }
            continue;
          }
          if (args.debug_times && threadIdx.x == 0) {
            const uint64_t d = clock64() - dbg_t3;
            ukv_debug_add(&args.debug_times[3], d);
            ukv_debug_add(&args.debug_times[7], 1ull);
            atomicMax(
                reinterpret_cast<unsigned long long*>(&args.debug_times[23]),
                static_cast<unsigned long long>(d));
          }
          uint64_t dbg_t4 =
              (args.debug_times && threadIdx.x == 0) ? clock64() : 0;

#if defined(UKV_ENABLE_TMA)
          if (args.use_tma != 0) {
            // One box per page: the descriptor's box height was chosen so that
            // the whole payload is a single tile, which keeps the copy free of
            // any partial-tile tail.
            uint64_t* mbar = reinterpret_cast<uint64_t*>(
                ukv_smem + ((args.payload_bytes + 127u) & ~127u));
            if (threadIdx.x == 0) {
              ukv_mbarrier_init(mbar, 1u);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
              const int source_row =
                  static_cast<int>(source_offset / args.tma_tile_columns);
              const int destination_row =
                  static_cast<int>(destination_offset / args.tma_tile_columns);
              ukv_mbarrier_arrive_expect_tx(mbar, args.payload_bytes);
              ukv_tma_load_2d(ukv_smem, &args.source_descriptors[layer_index],
                              0, source_row, mbar);
              uint64_t dbg_tw = args.debug_times ? clock64() : 0;
              while (!ukv_mbarrier_try_wait(mbar, 0u)) {
                __nanosleep(8);
              }
              if (args.debug_times) {
                ukv_debug_add(&args.debug_times[18], clock64() - dbg_tw);
              }
              dbg_tw = args.debug_times ? clock64() : 0;
              ukv_tma_store_2d(args.staging_descriptor, ukv_smem, 0,
                               destination_row);
              ukv_tma_store_commit_wait();
              if (args.debug_times) {
                ukv_debug_add(&args.debug_times[19], clock64() - dbg_tw);
                const uint64_t d = clock64() - dbg_t4;
                ukv_debug_add(&args.debug_times[4], d);
                atomicMax(reinterpret_cast<unsigned long long*>(
                              &args.debug_times[24]),
                          static_cast<unsigned long long>(d));
              }
            }
            __syncthreads();
            if (args.debug_times && threadIdx.x == 0) {
              const uint64_t page_wall = clock64() - dbg_page;
              atomicMax(
                  reinterpret_cast<unsigned long long*>(&args.debug_times[20]),
                  static_cast<unsigned long long>(page_wall));
              if (page_wall > 99000ull) {
                ukv_debug_add(&args.debug_times[21], 1ull);
              }
            }
            continue;
          }
#endif
          ukv_copy_page_vector(args.packed_base + source_offset,
                               args.staging_base + destination_offset,
                               args.payload_bytes);
          __syncthreads();
          if (args.debug_times && threadIdx.x == 0) {
            ukv_debug_add(&args.debug_times[4], clock64() - dbg_t4);
            const uint64_t page_wall = clock64() - dbg_page;
            atomicMax(
                reinterpret_cast<unsigned long long*>(&args.debug_times[20]),
                static_cast<unsigned long long>(page_wall));
            if (page_wall > 99000ull) {  // >50us at 1.98GHz
              ukv_debug_add(&args.debug_times[21], 1ull);
            }
          }
        }
        if (args.debug_times && threadIdx.x == 0) {
          const uint64_t wall = clock64() - dbg_loop;
          ukv_debug_add(&args.debug_times[8], wall);
          atomicMax(
              reinterpret_cast<unsigned long long*>(&args.debug_times[16]),
              static_cast<unsigned long long>(wall));
          if (wall > 1980000ull) {  // >1ms at 1.98GHz
            ukv_debug_add(&args.debug_times[17], 1ull);
          }
        }
#if defined(UKV_ENABLE_TMA)
      }  // copy_mode == 0 (legacy per-page loop)
#endif
    }

    // Grid-wide completion. The counter is monotonic and never reset, so a CTA
    // racing ahead into the next round cannot corrupt this round's tally.
    if (threadIdx.x == 0) {
      uint64_t dbg_t5 = args.debug_times ? clock64() : 0;
      __threadfence_system();
      const uint32_t arrived = atomicAdd(args.done_count, 1u) + 1u;
      if (arrived == round * num_ctas) {
        __threadfence_system();
        ukv_release_store_u32(&control->completion_seq, fetch_seq);
        ukv_debug_stamp(args.debug_times, 11);
      }
      if (leader) {
        // The leader must not reset next_page_index for the next round until
        // every follower has stopped stealing from this one.
        while (atomicAdd(args.done_count, 0u) < round * num_ctas) {
          __nanosleep(32);
        }
      }
      if (args.debug_times) {
        ukv_debug_add(&args.debug_times[5], clock64() - dbg_t5);
      }
    }
    __syncthreads();
    ++round;
  }
}

#if defined(UKV_ENABLE_TMA)
// Multi-consumer NVLS hardware multicast persistent kernel (Route 2).
// One resident kernel (gridDim = persistent_ctas, no writeback CTA) serves up
// to UKV_MAX_CONSUMERS co-located Decode TP ranks simultaneously:
//   - Fast path (all K consumers arrive within gather_grace_ns and agree
//     bitwise on the fetch plan): single multimem.st hardware multicast pass
//     into args.mc_staging_base, then releases all K completion_seq words.
//   - Safe fallback path (partial arrival after gather_grace_ns, or any
//     bitwise plan divergence): services each arrived consumer individually
//     via unicast into args.consumer_unicast_staging[c], leaving idle
//     consumers untouched and preserving 100% bit-exactness.
template <int MaskedLayout, uint32_t PageRows = 16u>
__global__ __launch_bounds__(512, 1) void ukv_peer_fetch_nvls_persistent_kernel(
    const __grid_constant__ UkvNvlsPersistentArgs args) {
  __shared__ uint32_t s_state;
  __shared__ uint32_t s_pending_mask;
  __shared__ uint32_t s_arrived_mask;
  __shared__ uint32_t s_mismatch;
  __shared__ uint32_t s_mm_bits;
  __shared__ uint32_t s_mm_diff_cnt;
  __shared__ uint64_t s_t_gather_ns;
  __shared__ uint64_t s_t_snap_ns;
  __shared__ uint64_t s_t_cmp_ns;
  __shared__ uint64_t s_t_copy_start;
  __shared__ uint32_t s_warp_rows[16];
  __shared__ uint32_t s_total_rows;

  FetchRequest* const snapshot = args.snapshot;
  const bool leader = (blockIdx.x == 0);
  const uint32_t num_ctas = gridDim.x;
  const int K = args.num_consumers;
  const uint32_t all_mask = (K >= 32) ? 0xffffffffu : ((1u << K) - 1u);
  const bool token_rows = (args.token_rows != 0);
  const bool trace_enabled = (args.nvls_trace_ring != nullptr);
  uint32_t round = 1u;

  auto service_clock_req = [&]() {
    if (args.nvls_clock_req != nullptr &&
        ukv_acquire_load_u32(args.nvls_clock_req) != 0u) {
      *args.nvls_clock_val = ukv_globaltimer();
      __threadfence_system();
      ukv_release_store_u32(args.nvls_clock_req, 0u);
    }
  };

  auto finish_row_count = [&]() {
    if (trace_enabled) {
      uint32_t sum = 0u;
      const uint32_t nwarps = blockDim.x >> 5;
      for (uint32_t w = 0u; w < nwarps; ++w) {
        sum += s_warp_rows[w];
      }
      s_total_rows = sum;
    }
  };

  if (leader && threadIdx.x == 0) {
    s_pending_mask = 0u;
  }
  __syncthreads();

  auto snapshot_from_consumer = [&](int c) {
    FetchRequest* const req = args.consumer_requests[c];
    FetchControl* const ctl = args.consumer_controls[c];
    // For 512 threads, kPrefetchBatch=2 prefetches 1024 pages (16 KB) in a
    // single peer-link RTT, covering typical bs=8..24 per-DP rounds (~600
    // pages) without wasting NVLink reads on unused tail slots.
    constexpr uint32_t kPrefetchBatch = 2;
    uint32_t pre_offsets[2] = {0u, 0u};
    uint64_t pre_ids[2] = {0ull, 0ull};
    uint32_t pre_pages[kPrefetchBatch];
    uint64_t pre_masks[kPrefetchBatch];
    uint32_t pre_rows[kPrefetchBatch];
  #pragma unroll
    for (uint32_t k = 0; k < 2u; ++k) {
      const uint32_t r = threadIdx.x + k * blockDim.x;
      if (r <= UKV_MAX_BATCH_REQUESTS) {
        pre_offsets[k] = req->request_page_offsets[r];
      }
      if (r < UKV_MAX_BATCH_REQUESTS) {
        pre_ids[k] = req->prefill_request_ids[r];
      }
    }
  #pragma unroll
    for (uint32_t k = 0; k < kPrefetchBatch; ++k) {
      const uint32_t i = threadIdx.x + k * blockDim.x;
      if (i < UKV_MAX_MISS_PAGES) {
        pre_pages[k] = req->logical_page_ids[i];
        pre_masks[k] = req->row_masks[i];
        pre_rows[k] = token_rows ? req->staging_rows[i] : 0u;
      }
    }
    if (threadIdx.x == 0) {
      uint32_t request_count = req->request_count;
      if (request_count > UKV_MAX_BATCH_REQUESTS) {
        ukv_raise_fault(ctl, UKV_FAULT_BAD_REQUEST_COUNT,
                        static_cast<int32_t>(request_count));
        request_count = 0u;
      }
      const uint32_t fseq = req->fetch_seq;
      snapshot->fetch_seq = fseq;
      args.round_fetch_seqs[c] = fseq;
      snapshot->layer_index = req->layer_index;
      snapshot->staging_slot_base = req->staging_slot_base;
      snapshot->request_count = request_count;
    }
  #pragma unroll
    for (uint32_t k = 0; k < 2u; ++k) {
      const uint32_t r = threadIdx.x + k * blockDim.x;
      if (r <= UKV_MAX_BATCH_REQUESTS) {
        snapshot->request_page_offsets[r] = pre_offsets[k];
      }
      if (r < UKV_MAX_BATCH_REQUESTS) {
        snapshot->prefill_request_ids[r] = pre_ids[k];
      }
    }
    __syncthreads();
    const uint32_t request_count = snapshot->request_count;
    if (threadIdx.x == 0 &&
        snapshot->request_page_offsets[request_count] > UKV_MAX_MISS_PAGES) {
      ukv_raise_fault(
          ctl, UKV_FAULT_BAD_PAGE_COUNT,
          static_cast<int32_t>(snapshot->request_page_offsets[request_count]));
      snapshot->request_page_offsets[request_count] = 0u;
    }
    __syncthreads();
    const uint32_t total_pages = snapshot->request_page_offsets[request_count];
    const uint32_t* __restrict__ ids_from = req->logical_page_ids;
    uint32_t* __restrict__ ids_to = snapshot->logical_page_ids;
    const uint64_t* __restrict__ masks_from = req->row_masks;
    uint64_t* __restrict__ masks_to = snapshot->row_masks;
    const uint32_t* __restrict__ rows_from = req->staging_rows;
    uint32_t* __restrict__ rows_to = snapshot->staging_rows;
    uint32_t local_rows = 0u;
  #pragma unroll
    for (uint32_t k = 0; k < kPrefetchBatch; ++k) {
      const uint32_t i = threadIdx.x + k * blockDim.x;
      if (i < total_pages) {
        ids_to[i] = pre_pages[k];
        masks_to[i] = pre_masks[k];
        if (trace_enabled) {
          local_rows += static_cast<uint32_t>(__popcll(pre_masks[k]));
        }
        if (token_rows) {
          rows_to[i] = pre_rows[k];
        }
      }
    }
    constexpr uint32_t kBatch = kPrefetchBatch;
    for (uint32_t i = threadIdx.x + kPrefetchBatch * blockDim.x;
         i < total_pages; i += kBatch * blockDim.x) {
      uint32_t ids[kBatch];
      uint64_t v[kBatch];
      uint32_t first[kBatch];
  #pragma unroll
      for (uint32_t j = 0; j < kBatch; ++j) {
        const uint32_t k = i + j * blockDim.x;
        ids[j] = k < total_pages ? ids_from[k] : 0u;
        v[j] = k < total_pages ? masks_from[k] : 0ull;
        first[j] = token_rows && k < total_pages ? rows_from[k] : 0u;
      }
  #pragma unroll
      for (uint32_t j = 0; j < kBatch; ++j) {
        const uint32_t k = i + j * blockDim.x;
        if (k < total_pages) {
          ids_to[k] = ids[j];
          masks_to[k] = v[j];
          if (trace_enabled) {
            local_rows += static_cast<uint32_t>(__popcll(v[j]));
          }
          if (token_rows) {
            rows_to[k] = first[j];
          }
        }
      }
    }
    if (trace_enabled) {
  #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        local_rows += __shfl_down_sync(0xffffffffu, local_rows, off);
      }
      if ((threadIdx.x & 31u) == 0u) {
        s_warp_rows[threadIdx.x >> 5] = local_rows;
      }
    }
    __syncthreads();
  };

  while (true) {
    if (leader) {
      if (s_pending_mask != 0u) {
        // Drain next consumer from a prior partial/divergent gather round.
        const int c = __ffs(static_cast<int>(s_pending_mask)) - 1;
        uint64_t t_snap0 = 0ull;
        if (threadIdx.x == 0) {
          s_pending_mask &= ~(1u << c);
          s_t_gather_ns = 0ull;
          s_t_cmp_ns = 0ull;
          t_snap0 = ukv_globaltimer();
        }
        __syncthreads();
        snapshot_from_consumer(c);
        if (threadIdx.x == 0) {
          s_t_snap_ns = ukv_globaltimer() - t_snap0;
          finish_row_count();
          *args.next_page_index = 0u;
          *args.round_dispatch_mode = static_cast<uint32_t>(1 + c);
          __threadfence_system();
          s_t_copy_start = ukv_globaltimer();
          ukv_release_store_u32(&args.consumer_controls[c]->request_ready, 0u);
          atomicExch(args.snapshot_seq, round);
        }
      } else if (args.leader_only != 0) {
        // Leader-only NVLS fast path: only TP0 (consumer 0) publishes
        // FetchRequest and sets request_ready=1. P snapshots consumer 0
        // immediately (zero gather wait, zero cmp), executes one multimem.st
        // multicast into all K Decode staging buffers, and releases all K
        // completion_seq words with snapshot->fetch_seq.
        if (threadIdx.x == 0) {
          s_t_gather_ns = 0ull;
          s_t_snap_ns = 0ull;
          s_t_cmp_ns = 0ull;
          while (true) {
            if (atomicAdd(args.stop_flag, 0) != 0) {
              s_state = 1u;
              break;
            }
            if (ukv_acquire_load_u32(
                    &args.consumer_controls[0]->request_ready) != 0u) {
              s_state = 2u;
              break;
            }
            service_clock_req();
            __nanosleep(256);
          }
        }
        __syncthreads();
        if (s_state == 1u) {
          if (threadIdx.x == 0) {
            atomicExch(args.snapshot_seq, 0xffffffffu);
          }
          return;
        }
        uint64_t t_snap0 = 0ull;
        if (threadIdx.x == 0) {
          t_snap0 = ukv_globaltimer();
        }
        snapshot_from_consumer(0);
        if (threadIdx.x == 0) {
          s_t_snap_ns = ukv_globaltimer() - t_snap0;
          finish_row_count();
          const uint32_t fseq = snapshot->fetch_seq;
          for (int c = 1; c < K; ++c) {
            args.round_fetch_seqs[c] = fseq;
          }
          if (args.nvls_stats != nullptr) {
            args.nvls_stats[3] += 1ull;
            args.nvls_stats[0] += 1ull;
            args.nvls_stats[15] += s_t_snap_ns;
            args.nvls_stats[18] += static_cast<uint64_t>(
                snapshot->request_page_offsets[snapshot->request_count]);
          }
          *args.next_page_index = 0u;
          *args.round_dispatch_mode = 0u;
          __threadfence_system();
          s_t_copy_start = ukv_globaltimer();
          atomicExch(args.snapshot_seq, round);
          ukv_release_store_u32(&args.consumer_controls[0]->request_ready, 0u);
        }
      } else {
        if (threadIdx.x == 0) {
          s_t_gather_ns = 0ull;
          s_t_snap_ns = 0ull;
          s_t_cmp_ns = 0ull;
          uint32_t arrived = 0u;
          while (true) {
            if (atomicAdd(args.stop_flag, 0) != 0) {
              s_state = 1u;
              break;
            }
            for (int c = 0; c < K; ++c) {
              if (ukv_acquire_load_u32(
                      &args.consumer_controls[c]->request_ready) != 0u) {
                arrived |= (1u << c);
              }
            }
            if (arrived != 0u) {
              s_state = 2u;
              break;
            }
            service_clock_req();
            __nanosleep(256);
          }
          const uint64_t t_first = ukv_globaltimer();
          if (s_state == 2u && arrived != all_mask &&
              args.gather_grace_ns > 0ull) {
            const uint64_t deadline = t_first + args.gather_grace_ns;
            while (arrived != all_mask && ukv_globaltimer() < deadline) {
              if (atomicAdd(args.stop_flag, 0) != 0) {
                break;
              }
              for (int c = 0; c < K; ++c) {
                if (!((arrived >> c) & 1u) &&
                    ukv_acquire_load_u32(
                        &args.consumer_controls[c]->request_ready) != 0u) {
                  arrived |= (1u << c);
                }
              }
              if (arrived != all_mask) {
                __nanosleep(32);
              }
            }
          }
          s_t_gather_ns = ukv_globaltimer() - t_first;
          s_arrived_mask = arrived;
        }
        __syncthreads();
        if (s_state == 1u) {
          if (threadIdx.x == 0) {
            atomicExch(args.snapshot_seq, 0xffffffffu);
          }
          return;
        }

        const uint32_t arrived = s_arrived_mask;
        const int c0 = __ffs(static_cast<int>(arrived)) - 1;
        uint64_t t_snap0 = 0ull;
        if (threadIdx.x == 0) {
          t_snap0 = ukv_globaltimer();
        }
        snapshot_from_consumer(c0);
        uint64_t t_cmp0 = 0ull;
        if (threadIdx.x == 0) {
          t_cmp0 = ukv_globaltimer();
          s_t_snap_ns = t_cmp0 - t_snap0;
          finish_row_count();
        }

        bool use_multicast = false;
        if (arrived == all_mask) {
          if (threadIdx.x == 0) {
            s_mismatch = 0u;
            s_mm_bits = 0u;
            s_mm_diff_cnt = 0u;
          }
          __syncthreads();
          const uint32_t rc = snapshot->request_count;
          const uint32_t tp = snapshot->request_page_offsets[rc];
          const uint32_t li = snapshot->layer_index;
          const uint32_t sb = snapshot->staging_slot_base;
          uint32_t local_bits = 0u;
          uint32_t local_diffs = 0u;
          if (args.fast_cmp != 0) {
            // Parallel per-consumer header check (threads 0..K-1) so K-1 remote
            // NVLink loads execute concurrently in ~1 RTT instead of serially.
            if (threadIdx.x < static_cast<uint32_t>(K)) {
              const int c = static_cast<int>(threadIdx.x);
              if (c != c0) {
                const FetchRequest* const req_c = args.consumer_requests[c];
                args.round_fetch_seqs[c] = req_c->fetch_seq;
                if (req_c->layer_index != li) local_bits |= (1u << 0);
                if (req_c->request_count != rc) local_bits |= (1u << 1);
                if (req_c->staging_slot_base != sb) local_bits |= (1u << 2);
                if (req_c->request_page_offsets[rc] != tp)
                  local_bits |= (1u << 3);
              }
            }
          } else {
            for (int c = 0; c < K; ++c) {
              if (c == c0) {
                continue;
              }
              const FetchRequest* const req_c = args.consumer_requests[c];
              if (threadIdx.x == 0) {
                args.round_fetch_seqs[c] = req_c->fetch_seq;
                if (req_c->layer_index != li) local_bits |= (1u << 0);
                if (req_c->request_count != rc) local_bits |= (1u << 1);
                if (req_c->staging_slot_base != sb) local_bits |= (1u << 2);
              }
              for (uint32_t r = threadIdx.x; r <= rc; r += blockDim.x) {
                if (req_c->request_page_offsets[r] !=
                    snapshot->request_page_offsets[r]) {
                  local_bits |= (1u << 3);
                }
                if (r < rc && req_c->prefill_request_ids[r] !=
                                  snapshot->prefill_request_ids[r]) {
                  local_bits |= (1u << 4);
                }
              }
              for (uint32_t i = threadIdx.x; i < tp; i += blockDim.x) {
                const bool d_page =
                    req_c->logical_page_ids[i] != snapshot->logical_page_ids[i];
                const bool d_mask =
                    req_c->row_masks[i] != snapshot->row_masks[i];
                const bool d_row = token_rows && req_c->staging_rows[i] !=
                                                     snapshot->staging_rows[i];
                if (d_page) local_bits |= (1u << 5);
                if (d_mask) local_bits |= (1u << 6);
                if (d_row) local_bits |= (1u << 7);
                if (d_page || d_mask || d_row) {
                  local_diffs += 1u;
                }
              }
            }
          }
          if (local_bits != 0u) {
            atomicOr(&s_mm_bits, local_bits);
            s_mismatch = 1u;
          }
          if (local_diffs != 0u) {
            atomicAdd(&s_mm_diff_cnt, local_diffs);
          }
          __syncthreads();
          use_multicast = (s_mismatch == 0u);
          if (threadIdx.x == 0) {
            s_t_cmp_ns = ukv_globaltimer() - t_cmp0;
          }
        }

        if (threadIdx.x == 0) {
          if (args.nvls_stats != nullptr) {
            args.nvls_stats[3] += 1ull;
            if (use_multicast) {
              args.nvls_stats[0] += 1ull;
              args.nvls_stats[14] += s_t_gather_ns;
              args.nvls_stats[15] += s_t_snap_ns;
              args.nvls_stats[16] += s_t_cmp_ns;
              args.nvls_stats[18] += static_cast<uint64_t>(
                  snapshot->request_page_offsets[snapshot->request_count]);
            } else if (arrived == all_mask) {
              args.nvls_stats[1] += 1ull;
              const uint32_t bits = s_mm_bits;
              for (int b = 0; b < 8; ++b) {
                if ((bits >> b) & 1u) {
                  args.nvls_stats[4 + b] += 1ull;
                }
              }
              args.nvls_stats[12] += static_cast<uint64_t>(s_mm_diff_cnt);
              args.nvls_stats[13] += static_cast<uint64_t>(
                  snapshot->request_page_offsets[snapshot->request_count]);
            } else {
              args.nvls_stats[2] += 1ull;
            }
          }
          *args.next_page_index = 0u;
          if (use_multicast) {
            *args.round_dispatch_mode = 0u;
            __threadfence_system();
            // Wake follower CTAs immediately so they start copying while
            // leader releases the K remote request_ready slots.
            s_t_copy_start = ukv_globaltimer();
            atomicExch(args.snapshot_seq, round);
          } else {
            s_pending_mask = arrived & ~(1u << c0);
            *args.round_dispatch_mode = static_cast<uint32_t>(1 + c0);
            __threadfence_system();
            s_t_copy_start = ukv_globaltimer();
            atomicExch(args.snapshot_seq, round);
          }
        }
        // Release remote request_ready slots in parallel across threads 0..K-1.
        if (use_multicast) {
          if (threadIdx.x < static_cast<uint32_t>(K)) {
            ukv_release_store_u32(
                &args.consumer_controls[threadIdx.x]->request_ready, 0u);
          }
        } else if (threadIdx.x == 0) {
          ukv_release_store_u32(&args.consumer_controls[c0]->request_ready, 0u);
        }
      }
    } else {
      if (threadIdx.x == 0) {
        while (true) {
          const uint32_t seq = atomicAdd(args.snapshot_seq, 0u);
          if (seq == 0xffffffffu) {
            s_state = 1u;
            break;
          }
          if (seq >= round) {
            s_state = 2u;
            break;
          }
          __nanosleep(128);
        }
      }
      __syncthreads();
      if (s_state == 1u) {
        return;
      }
    }
    __syncthreads();

    const uint32_t dispatch_mode = *args.round_dispatch_mode;
    const bool is_mc = (dispatch_mode == 0u);
    const int active_c = is_mc ? 0 : static_cast<int>(dispatch_mode - 1u);
    const uint32_t request_count = snapshot->request_count;
    const uint32_t total_pages = snapshot->request_page_offsets[request_count];
    const uint32_t layer_index = snapshot->layer_index;
    const bool layer_ok = layer_index < static_cast<uint32_t>(args.num_layers);

    if (!layer_ok) {
      if (leader && threadIdx.x == 0) {
        if (is_mc) {
          for (int c = 0; c < K; ++c) {
            ukv_raise_fault(args.consumer_controls[c], UKV_FAULT_BAD_LAYER,
                            static_cast<int32_t>(layer_index));
          }
        } else {
          ukv_raise_fault(args.consumer_controls[active_c], UKV_FAULT_BAD_LAYER,
                          static_cast<int32_t>(layer_index));
        }
      }
    } else {
      const uint64_t layer_offset = args.layer_offsets[layer_index];
      UkvCopyArgs copy_args{
          args.packed_base,
          is_mc ? args.mc_staging_base
                : args.consumer_unicast_staging[active_c],
          args.packed_bytes,
          args.staging_bytes,
          args.frame_stride_bytes,
          args.payload_bytes,
          args.destination_slot_bytes,
          args.next_page_index,
          args.consumer_controls[active_c],
      };
      if (is_mc) {
        if constexpr (MaskedLayout == UKV_MASKED_DSV4) {
          ukv_masked::ukv_copy_round_split_rows<
              UKV_ROW_LAYOUT_DSV4.page_rows,
              UKV_ROW_LAYOUT_DSV4.value_bytes / 16u,
              UKV_ROW_LAYOUT_DSV4.scale_bytes, ukv_masked::kDsv4ChunkRows,
              true>(copy_args, snapshot, request_count, total_pages,
                    layer_offset, token_rows, num_ctas, nullptr);
        } else {
          ukv_masked::ukv_copy_round_rows<PageRows, true, true>(
              copy_args, snapshot, request_count, total_pages, layer_offset,
              token_rows, num_ctas);
        }
      } else {
        if constexpr (MaskedLayout == UKV_MASKED_DSV4) {
          ukv_masked::ukv_copy_round_split_rows<
              UKV_ROW_LAYOUT_DSV4.page_rows,
              UKV_ROW_LAYOUT_DSV4.value_bytes / 16u,
              UKV_ROW_LAYOUT_DSV4.scale_bytes, ukv_masked::kDsv4ChunkRows,
              false>(copy_args, snapshot, request_count, total_pages,
                     layer_offset, token_rows, num_ctas, nullptr);
        } else {
          ukv_masked::ukv_copy_round_rows<PageRows, false, true>(
              copy_args, snapshot, request_count, total_pages, layer_offset,
              token_rows, num_ctas);
        }
      }
      __syncthreads();
    }

    __shared__ uint32_t s_is_last_cta;
    if (threadIdx.x == 0) {
      __threadfence_system();
      const uint32_t arrived_ctas = atomicAdd(args.done_count, 1u) + 1u;
      s_is_last_cta = (arrived_ctas == round * num_ctas) ? 1u : 0u;
      if (s_is_last_cta) {
        __threadfence_system();
      }
    }
    __syncthreads();
    if (s_is_last_cta) {
      if (is_mc) {
        if (threadIdx.x < static_cast<uint32_t>(K)) {
          const int c = static_cast<int>(threadIdx.x);
          ukv_release_store_u32(&args.consumer_controls[c]->completion_seq,
                                args.round_fetch_seqs[c]);
        }
      } else if (threadIdx.x == 0) {
        ukv_release_store_u32(&args.consumer_controls[active_c]->completion_seq,
                              args.round_fetch_seqs[active_c]);
      }
    }
    if (leader && threadIdx.x == 0) {
      while (atomicAdd(args.done_count, 0u) < round * num_ctas) {
        __nanosleep(32);
      }
      const uint64_t t_copy_end = ukv_globaltimer();
      if (is_mc && args.nvls_stats != nullptr) {
        args.nvls_stats[17] += t_copy_end - s_t_copy_start;
      }
      if (trace_enabled) {
        const uint64_t idx = *args.nvls_trace_cursor;
        UkvNvlsTraceRecord* rec =
            &args.nvls_trace_ring[idx & args.nvls_trace_mask];
        rec->copy_start_ns = s_t_copy_start;
        rec->copy_end_ns = t_copy_end;
        rec->snap_ns = static_cast<uint32_t>(s_t_snap_ns);
        rec->gather_ns = static_cast<uint32_t>(s_t_gather_ns);
        rec->cmp_ns = static_cast<uint32_t>(s_t_cmp_ns);
        rec->total_pages = total_pages;
        rec->total_rows = s_total_rows;
        rec->fetch_seq = args.round_fetch_seqs[active_c];
        rec->layer_index = layer_index;
        rec->request_count = static_cast<uint16_t>(request_count);
        rec->dispatch_mode = static_cast<uint16_t>(dispatch_mode);
        rec->row_bytes = args.row_value_bytes;
        rec->pad0 = 0u;
        __threadfence();
        rec->stamp = idx + 1ull;
        *args.nvls_trace_cursor = idx + 1ull;
      }
      service_clock_req();
    }
    __syncthreads();
    ++round;
  }
}

__device__ __forceinline__ void ukv_nvls_note_swapped_block(
    int32_t* swapped_block_ring, uint32_t swapped_block_ring_capacity,
    uint32_t layer, int32_t block) {
  uint32_t* ring = reinterpret_cast<uint32_t*>(swapped_block_ring);
  if (layer >= UKV_SWAPPED_RING_MAX_LAYERS ||
      static_cast<uint32_t>(block) >= (1u << UKV_SWAPPED_RING_BLOCK_BITS)) {
    atomicAdd(ring + 1, 1u);
    return;
  }
  uint32_t pos;
  bool reserved = false;
  while (!reserved) {
    const uint32_t host_read = ukv_acquire_load_u32(ring + 2);
    pos = ukv_acquire_load_u32(ring);
    if (pos - host_read >= swapped_block_ring_capacity) {
      atomicAdd(ring + 1, 1u);
      break;
    }
    reserved = atomicCAS(ring, pos, pos + 1u) == pos;
  }
  if (reserved) {
    ukv_release_store_u32(
        ring + 3 + (pos % swapped_block_ring_capacity),
        (layer << UKV_SWAPPED_RING_BLOCK_BITS) | static_cast<uint32_t>(block));
  }
}

// Phase 1: __noinline__ 4-CTA preemptible writeback micro-window helper.
// Kept out-of-line so it adds zero register pressure to the Fetch hot loop.
// Each CTA b handles entry e = wb_cursor + b: validates generation/ownership,
// performs a pure P-local HBM->HBM vectorized copy into the incoming physical
// block, and swaps block_rows + even->odd->even row_epochs.
__device__ __noinline__ uint32_t ukv_nvls_wb_micro_window(
    const UkvWbPushSlot* __restrict__ wb_slot, uint8_t* __restrict__ packed_base,
    uint64_t packed_bytes, const uint64_t* __restrict__ layer_offsets,
    int num_layers, uint64_t frame_stride_bytes, uint32_t payload_bytes,
    FetchControl* __restrict__ owner_control, int32_t* __restrict__ block_rows,
    uint32_t* __restrict__ row_epochs, int32_t* __restrict__ swapped_block_ring,
    uint32_t swapped_block_ring_capacity, uint32_t wb_cursor) {
  __shared__ uint32_t s_entry_count;
  __shared__ uint32_t s_ok;
  __shared__ uint64_t s_dst_offset;
  __shared__ int64_t s_in_row;
  __shared__ int64_t s_vic_row;
  __shared__ int32_t s_in_blk;
  __shared__ uint32_t s_layer_index;

  const uint32_t e = wb_cursor + blockIdx.x;
  if (threadIdx.x == 0) {
    const uint32_t ec = ukv_ldg_cg_u32(&wb_slot->entry_count);
    const uint32_t li = ukv_ldg_cg_u32(&wb_slot->layer_index);
    s_ok = 0u;
    s_layer_index = li;
    if (li >= static_cast<uint32_t>(num_layers) ||
        ec > static_cast<uint32_t>(UKV_WB_PUSH_MAX_ENTRIES) ||
        payload_bytes > UKV_WB_PUSH_PAGE_BYTES) {
      if (blockIdx.x == 0) {
        ukv_raise_fault(owner_control, UKV_FAULT_WRITEBACK_DESCRIPTOR,
                        static_cast<int32_t>(ec));
      }
      s_entry_count = 0u;
    } else {
      s_entry_count = ec;
      if (e < ec) {
        const UkvWbPushEntry ent = wb_slot->entries[e];
        int slot = ukv_lookup_request_slot_cg(ent.prefill_request_id);
        if (slot < 0) {
          slot = ukv_lookup_request_slot(ent.prefill_request_id);
        }
        int32_t fdetail = 0;
        bool valid = true;
        if (slot < 0) {
          valid = false;
          fdetail = (1 << 28) | static_cast<int32_t>(ent.prefill_request_id);
        } else {
          const uint32_t gen = ukv_acquire_load_u32(
              reinterpret_cast<const uint32_t*>(
                  &ukv_rctx.slots[slot].request_generation));
          if (gen != ent.request_generation) {
            valid = false;
            fdetail = (2 << 28) | static_cast<int32_t>(ent.prefill_request_id);
          }
        }
        if (valid) {
          uint32_t num_pages = 0u;
          int32_t row_offset = 0;
          ukv_load_request_slot_cg(slot, &num_pages, &row_offset);
          if (ent.incoming_logical_page_id >= num_pages ||
              ent.victim_logical_page_id >= num_pages ||
              ent.incoming_logical_page_id == ent.victim_logical_page_id) {
            valid = false;
            fdetail =
                (3 << 28) | static_cast<int32_t>(ent.incoming_logical_page_id);
          } else {
            const int64_t layer_base =
                static_cast<int64_t>(row_offset) +
                (ukv_rctx.conserve_pool
                     ? static_cast<int64_t>(li) *
                           ukv_rctx.max_pages_per_request
                     : 0);
            const int64_t in_row =
                layer_base + static_cast<int64_t>(ent.incoming_logical_page_id);
            const int64_t vic_row =
                layer_base + static_cast<int64_t>(ent.victim_logical_page_id);
            if (in_row < 0 || in_row >= ukv_rctx.block_row_capacity ||
                vic_row < 0 || vic_row >= ukv_rctx.block_row_capacity) {
              valid = false;
              fdetail = (4 << 28) | static_cast<int32_t>(in_row & 0x0FFFFFFF);
            } else {
              const int32_t in_blk = ukv_ldg_cg_s32(ukv_rctx.block_rows + in_row);
              const int32_t vic_owner =
                  ukv_ldg_cg_s32(ukv_rctx.block_rows + vic_row);
              if (in_blk < 0 || vic_owner != UKV_ROW_OWNED_BY_DECODE) {
                valid = false;
                fdetail = (5 << 28) |
                          static_cast<int32_t>(ent.victim_logical_page_id);
              } else {
                const uint64_t dst_off =
                    static_cast<uint64_t>(in_blk) * frame_stride_bytes +
                    layer_offsets[li];
                if (dst_off + payload_bytes > packed_bytes) {
                  valid = false;
                  fdetail = (6 << 28) | in_blk;
                } else {
                  s_dst_offset = dst_off;
                  s_in_row = in_row;
                  s_vic_row = vic_row;
                  s_in_blk = in_blk;
                  s_ok = 1u;
                }
              }
            }
          }
        }
        if (!valid) {
          ukv_raise_fault(owner_control, UKV_FAULT_WRITEBACK_VALIDATION,
                          fdetail);
        }
      }
    }
  }
  __syncthreads();

  if (s_ok != 0u) {
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(
        wb_slot->payloads + static_cast<size_t>(e) * UKV_WB_PUSH_PAGE_BYTES);
    uint4* __restrict__ dst =
        reinterpret_cast<uint4*>(packed_base + s_dst_offset);
    const uint32_t n_vecs = payload_bytes >> 4;
    for (uint32_t v = threadIdx.x; v < n_vecs; v += blockDim.x) {
      dst[v] = src[v];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      const uint32_t e_in = row_epochs[s_in_row];
      const uint32_t e_vic = row_epochs[s_vic_row];
      ukv_release_gpu_store_u32(row_epochs + s_in_row, e_in + 1u);
      ukv_release_gpu_store_u32(row_epochs + s_vic_row, e_vic + 1u);
      block_rows[s_vic_row] = s_in_blk;
      block_rows[s_in_row] = UKV_ROW_OWNED_BY_DECODE;
      __threadfence();
      ukv_release_gpu_store_u32(row_epochs + s_in_row, e_in + 2u);
      ukv_release_gpu_store_u32(row_epochs + s_vic_row, e_vic + 2u);
      if (swapped_block_ring != nullptr && swapped_block_ring_capacity > 0u) {
        ukv_nvls_note_swapped_block(swapped_block_ring,
                                    swapped_block_ring_capacity, s_layer_index,
                                    s_in_blk);
      }
    }
  }
  return s_entry_count;
}

// Fast specialized NVLS persistent kernel for MLA PageRows=16 (Step 1 + Step 2):
//   - Template-specialized on <UsePushRing, kThreads> (kThreads=256 default
//     gives 255 regs/thread ceiling with ZERO stack spill; 320 also supported).
//   - UsePushRing=true (Step 2): ALL CTAs simultaneously poll P-local
//     args.push_ring->slots[slot_idx].publish_seq >= round (0 snapshot RTT,
//     0 leader->follower wakeup, adaptive 16ns active / 256ns idle polling).
//     When args.wb_push_ring != nullptr (Phase 1), shares the exact same 4 CTAs
//     for preemptible 4-page writeback micro-windows whenever Fetch is idle.
//   - UsePushRing=false (Step 1): leader snapshots consumer 0 into P-private
//     snapshot with batched prefetch + .gpu wakeup fence + single
//     fence.acq_rel.sys completion.
template <bool UsePushRing, int kThreads>
__global__ __launch_bounds__(kThreads, 1) void ukv_peer_fetch_nvls_fast_p16_kernel(
    const __grid_constant__ UkvNvlsPersistentArgs args) {
  __shared__ uint32_t s_state;
  __shared__ uint32_t s_is_last_cta;
  __shared__ uint32_t s_last_rows;
  __shared__ uint64_t s_t_snap_ns;
  __shared__ uint64_t s_t_copy_start;

  const bool leader = (blockIdx.x == 0);
  const uint32_t num_ctas = gridDim.x;
  const int K = args.num_consumers;
  const bool token_rows = (args.token_rows != 0);
  const bool trace_enabled = (args.nvls_trace_ring != nullptr);
  const uint32_t idle_poll_ns = args.poll_ns > 0u ? args.poll_ns : 256u;
  constexpr uint32_t kActivePollNs = 16u;
  constexpr uint64_t kActiveWindowNs = 200000ull;  // 200 us active window
  uint32_t round = 1u;
  uint64_t last_active_ns = 0ull;
  uint32_t wb_round = 1u;
  uint32_t wb_cursor = 0u;
  uint32_t wb_barrier_step = 0u;
  uint64_t dispatch_step = 1ull;
  uint32_t fetch_streak = 0u;
  constexpr uint32_t kMaxFetchStreak = 8u;

  auto service_clock_req = [&]() {
    if (args.nvls_clock_req != nullptr &&
        ukv_acquire_load_u32(args.nvls_clock_req) != 0u) {
      *args.nvls_clock_val = ukv_globaltimer();
      __threadfence_system();
      ukv_release_store_u32(args.nvls_clock_req, 0u);
    }
  };

  if constexpr (UsePushRing) {
    const bool wb_enabled = (args.wb_push_ring != nullptr);
    while (true) {
      const uint32_t slot_idx = (round - 1u) & UKV_PUSH_RING_MASK;
      const uint32_t lap = ((round - 1u) / UKV_PUSH_RING_SLOTS) + 1u;
      const UkvPushSlot* const slot = &args.push_ring->slots[slot_idx];

      if (!wb_enabled) {
        if (threadIdx.x == 0) {
          uint32_t spin_cnt = 0u;
          while (true) {
            if (ukv_ldg_cg_s32(args.stop_flag) != 0) {
              s_state = 1u;
              break;
            }
            if (ukv_acquire_load_u32(&slot->publish_seq) >= round) {
              s_state = 2u;
              break;
            }
            if (leader && (spin_cnt & 63u) == 0u) {
              service_clock_req();
            }
            ++spin_cnt;
            const uint32_t sleep_ns =
                (last_active_ns != 0ull &&
                 (ukv_globaltimer() - last_active_ns) < kActiveWindowNs)
                    ? kActivePollNs
                    : idle_poll_ns;
            __nanosleep(sleep_ns);
          }
          if (s_state == 2u) {
            const uint64_t t_now = ukv_globaltimer();
            last_active_ns = t_now;
            if (leader && (trace_enabled || args.nvls_stats != nullptr)) {
              args.slot_copy_start[slot_idx] = t_now;
            }
          }
        }
      } else {
        if (threadIdx.x == 0) {
          if (leader) {
            const uint32_t prev_slot_idx = (round - 2u) & UKV_PUSH_RING_MASK;
            const uint32_t prev_lap =
                ((round - 2u) / UKV_PUSH_RING_SLOTS) + 1u;
            const uint32_t wb_slot_idx =
                (wb_round - 1u) & UKV_WB_PUSH_RING_MASK;
            const UkvWbPushSlot* const wb_slot =
                &args.wb_push_ring->slots[wb_slot_idx];
            uint32_t spin_cnt = 0u;
            while (true) {
              if (ukv_ldg_cg_s32(args.stop_flag) != 0) {
                s_state = 1u;
                break;
              }
              const bool fetch_ready =
                  (ukv_acquire_load_u32(&slot->publish_seq) >= round);
              // Starvation-free priority: Fetch ALWAYS wins while
              // fetch_streak < kMaxFetchStreak; if a WB has been waiting across
              // kMaxFetchStreak consecutive back-to-back Fetches with zero idle
              // gap, admit 1 single 4-page micro-window so WB can never starve.
              const bool try_wb_first =
                  (!fetch_ready) || (fetch_streak >= kMaxFetchStreak);
              if (try_wb_first &&
                  (round == 1u ||
                   ukv_acquire_gpu_load_u32(
                       &args.slot_done_count[prev_slot_idx]) >=
                       prev_lap * num_ctas)) {
                if (ukv_acquire_load_u32(&wb_slot->publish_seq) >= wb_round) {
                  const uint32_t req_fseq =
                      ukv_ldg_cg_u32(&wb_slot->required_fetch_seq);
                  const uint32_t done_fseq =
                      ukv_acquire_gpu_load_u32(args.completed_fetch_seq);
                  if (req_fseq == 0u ||
                      ukv_completion_reached(done_fseq, req_fseq)) {
                    s_state = 3u;
                    fetch_streak = 0u;
                    break;
                  }
                }
              }
              if (fetch_ready) {
                s_state = 2u;
                ++fetch_streak;
                break;
              }
              if (spin_cnt == 0u) {
                fetch_streak = 0u;
              }
              if ((spin_cnt & 63u) == 0u) {
                service_clock_req();
              }
              ++spin_cnt;
              const uint32_t sleep_ns =
                  (last_active_ns != 0ull &&
                   (ukv_globaltimer() - last_active_ns) < kActiveWindowNs)
                      ? kActivePollNs
                      : idle_poll_ns;
              __nanosleep(sleep_ns);
            }
            ukv_release_gpu_store_u64(
                args.wb_dispatch_word,
                (dispatch_step << 4) | static_cast<uint64_t>(s_state));
            if (s_state == 2u) {
              const uint64_t t_now = ukv_globaltimer();
              last_active_ns = t_now;
              if (trace_enabled || args.nvls_stats != nullptr) {
                args.slot_copy_start[slot_idx] = t_now;
              }
            } else if (s_state == 3u) {
              last_active_ns = ukv_globaltimer();
            }
          } else {
            while (true) {
              const uint64_t w =
                  ukv_acquire_gpu_load_u64(args.wb_dispatch_word);
              if ((w >> 4) >= dispatch_step) {
                s_state = static_cast<uint32_t>(w & 0xFu);
                break;
              }
              const uint32_t sleep_ns =
                  (last_active_ns != 0ull &&
                   (ukv_globaltimer() - last_active_ns) < kActiveWindowNs)
                      ? kActivePollNs
                      : idle_poll_ns;
              __nanosleep(sleep_ns);
            }
            if (s_state == 2u || s_state == 3u) {
              last_active_ns = ukv_globaltimer();
            }
          }
        }
        ++dispatch_step;
      }
      __syncthreads();
      if (s_state == 1u) {
        return;
      }
      if (s_state == 3u) {
        const uint32_t wb_slot_idx = (wb_round - 1u) & UKV_WB_PUSH_RING_MASK;
        const UkvWbPushSlot* const wb_slot =
            &args.wb_push_ring->slots[wb_slot_idx];
        const uint64_t wb_t0 =
            (leader && threadIdx.x == 0 && args.wb_stats != nullptr)
                ? ukv_globaltimer()
                : 0ull;
        const uint32_t entry_count = ukv_nvls_wb_micro_window(
            wb_slot, args.packed_base, args.packed_bytes, args.layer_offsets,
            args.num_layers, args.frame_stride_bytes, args.payload_bytes,
            args.consumer_controls[args.wb_owner_consumer], args.block_rows,
            args.row_epochs, args.swapped_block_ring,
            args.swapped_block_ring_capacity, wb_cursor);
        ++wb_barrier_step;
        wb_cursor += num_ctas;
        const bool finished_slot = (wb_cursor >= entry_count);
        if (finished_slot) {
          wb_cursor = 0u;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
          const uint32_t arrived =
              ukv_acq_rel_gpu_add_u32(args.wb_window_done_count, 1u) + 1u;
          const uint32_t target = wb_barrier_step * num_ctas;
          if (arrived == target) {
            if (finished_slot) {
              ukv_fence_acq_rel_sys();
              ukv_release_store_u32(
                  &args.consumer_controls[args.wb_owner_consumer]
                       ->wb_consumed_seq,
                  wb_round);
            }
            if (args.wb_stats != nullptr) {
              atomicAdd(
                  reinterpret_cast<unsigned long long*>(&args.wb_stats[2]),
                  1ull);
              if (finished_slot) {
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(&args.wb_stats[0]),
                    1ull);
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(&args.wb_stats[1]),
                    static_cast<unsigned long long>(entry_count));
              }
            }
          }
          while (ukv_acquire_gpu_load_u32(args.wb_window_done_count) < target) {
            __nanosleep(16);
          }
          if (leader && args.wb_stats != nullptr) {
            const uint64_t wb_t1 = ukv_globaltimer();
            if (wb_t1 > wb_t0) {
              atomicAdd(
                  reinterpret_cast<unsigned long long*>(&args.wb_stats[3]),
                  static_cast<unsigned long long>(wb_t1 - wb_t0));
            }
          }
        }
        if (finished_slot) {
          ++wb_round;
        }
        __syncthreads();
        continue;
      }

      const uint32_t fseq = slot->fetch_seq;
      const uint32_t layer_index = slot->layer_index;
      const uint32_t request_count = slot->request_count;
      const uint32_t staging_slot_base = slot->staging_slot_base;
      const uint32_t total_pages = slot->total_pages;
      const bool hdr_ok =
          (layer_index < static_cast<uint32_t>(args.num_layers)) &&
          (request_count <= static_cast<uint32_t>(UKV_MAX_BATCH_REQUESTS)) &&
          (total_pages <= static_cast<uint32_t>(UKV_MAX_MISS_PAGES));

      if (!hdr_ok) {
        if (leader && threadIdx.x == 0) {
          const int32_t fcode =
              layer_index >= static_cast<uint32_t>(args.num_layers)
                  ? UKV_FAULT_BAD_LAYER
                  : (request_count >
                             static_cast<uint32_t>(UKV_MAX_BATCH_REQUESTS)
                         ? UKV_FAULT_BAD_REQUEST_COUNT
                         : UKV_FAULT_BAD_PAGE_COUNT);
          for (int c = 0; c < K; ++c) {
            ukv_raise_fault(args.consumer_controls[c], fcode,
                            static_cast<int32_t>(layer_index));
          }
        }
      } else if (total_pages > 0u) {
        const uint64_t layer_offset = args.layer_offsets[layer_index];
        UkvCopyArgs copy_args{
            args.packed_base,
            args.mc_staging_base,
            args.packed_bytes,
            args.staging_bytes,
            args.frame_stride_bytes,
            args.payload_bytes,
            args.destination_slot_bytes,
            &args.slot_next_page[slot_idx],
            args.consumer_controls[0],
        };
        ukv_masked::ukv_copy_round_rows_fast_p16<true, true>(
            copy_args, nullptr, slot, request_count, total_pages, layer_index,
            staging_slot_base, layer_offset, token_rows, num_ctas,
            &args.slot_next_page[slot_idx],
            trace_enabled ? &args.slot_total_rows[slot_idx] : nullptr);
      }

      __syncthreads();
      if (threadIdx.x == 0) {
        ukv_fence_acq_rel_sys();
        const uint32_t arrived =
            ukv_acq_rel_sys_add_u32(&args.slot_done_count[slot_idx], 1u) + 1u;
        const bool is_last = (arrived == lap * num_ctas);
        s_is_last_cta = is_last ? 1u : 0u;
        if (is_last) {
          if (args.completed_fetch_seq != nullptr) {
            ukv_release_gpu_store_u32(args.completed_fetch_seq, fseq);
          }
          args.slot_next_page[slot_idx] = 0u;
          if (trace_enabled) {
            s_last_rows = args.slot_total_rows[slot_idx];
            args.slot_total_rows[slot_idx] = 0u;
          }
        }
      }
      __syncthreads();

      if (s_is_last_cta) {
        if (threadIdx.x < static_cast<uint32_t>(K)) {
          const int c = static_cast<int>(threadIdx.x);
          ukv_release_store_u32(&args.consumer_controls[c]->completion_seq,
                                fseq);
        } else if (threadIdx.x == static_cast<uint32_t>(K)) {
          ukv_release_store_u32(&args.consumer_controls[0]->push_consumed_seq,
                                round);
        }
        if (threadIdx.x == 0 && (trace_enabled || args.nvls_stats != nullptr)) {
          const uint64_t t_end = ukv_globaltimer();
          const uint64_t t_start = ukv_ldg_cg_u64(
              reinterpret_cast<const unsigned long long*>(
                  &args.slot_copy_start[slot_idx]));
          const uint64_t dur = (t_end > t_start) ? (t_end - t_start) : 0ull;
          if (args.nvls_stats != nullptr) {
            atomicAdd(
                reinterpret_cast<unsigned long long*>(&args.nvls_stats[0]),
                1ull);
            atomicAdd(
                reinterpret_cast<unsigned long long*>(&args.nvls_stats[3]),
                1ull);
            atomicAdd(
                reinterpret_cast<unsigned long long*>(&args.nvls_stats[17]),
                static_cast<unsigned long long>(dur));
            atomicAdd(
                reinterpret_cast<unsigned long long*>(&args.nvls_stats[18]),
                static_cast<unsigned long long>(total_pages));
          }
          if (trace_enabled) {
            const uint64_t idx = atomicAdd(
                reinterpret_cast<unsigned long long*>(args.nvls_trace_cursor),
                1ull);
            UkvNvlsTraceRecord* rec =
                &args.nvls_trace_ring[idx & args.nvls_trace_mask];
            rec->copy_start_ns = t_start;
            rec->copy_end_ns = t_end;
            rec->snap_ns = 0u;
            rec->gather_ns = 0u;
            rec->cmp_ns = 0u;
            rec->total_pages = total_pages;
            rec->total_rows = s_last_rows;
            rec->fetch_seq = fseq;
            rec->layer_index = layer_index;
            rec->request_count = static_cast<uint16_t>(request_count);
            rec->dispatch_mode = 0u;
            rec->row_bytes = args.row_value_bytes;
            rec->pad0 = 0u;
            __threadfence();
            rec->stamp = idx + 1ull;
          }
        }
      }
      __syncthreads();
      ++round;
    }
  } else {
    FetchRequest* const snapshot = args.snapshot;
    while (true) {
      if (leader) {
        if (threadIdx.x == 0) {
          s_t_snap_ns = 0ull;
          uint32_t spin_cnt = 0u;
          while (true) {
            if (ukv_ldg_cg_s32(args.stop_flag) != 0) {
              s_state = 1u;
              break;
            }
            if (ukv_acquire_load_u32(
                    &args.consumer_controls[0]->request_ready) != 0u) {
              s_state = 2u;
              break;
            }
            if ((spin_cnt & 63u) == 0u) {
              service_clock_req();
            }
            ++spin_cnt;
            const uint32_t sleep_ns =
                (last_active_ns != 0ull &&
                 (ukv_globaltimer() - last_active_ns) < kActiveWindowNs)
                    ? kActivePollNs
                    : idle_poll_ns;
            __nanosleep(sleep_ns);
          }
        }
        __syncthreads();
        if (s_state == 1u) {
          if (threadIdx.x == 0) {
            atomicExch(args.snapshot_seq, 0xffffffffu);
          }
          return;
        }
        uint64_t t_snap0 = 0ull;
        if (threadIdx.x == 0) {
          t_snap0 = ukv_globaltimer();
          last_active_ns = t_snap0;
        }
        FetchRequest* const req = args.consumer_requests[0];
        FetchControl* const ctl = args.consumer_controls[0];
        constexpr uint32_t kPre = 4u;
        uint32_t pre_off[2] = {0u, 0u};
        uint64_t pre_id[2] = {0ull, 0ull};
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
          const uint32_t r = threadIdx.x + k * blockDim.x;
          if (r <= static_cast<uint32_t>(UKV_MAX_BATCH_REQUESTS)) {
            pre_off[k] = req->request_page_offsets[r];
          }
          if (r < static_cast<uint32_t>(UKV_MAX_BATCH_REQUESTS)) {
            pre_id[k] = req->prefill_request_ids[r];
          }
        }
        uint32_t pre_pg[kPre];
        uint64_t pre_mk[kPre];
        uint32_t pre_rw[kPre];
#pragma unroll
        for (uint32_t k = 0; k < kPre; ++k) {
          const uint32_t i = threadIdx.x + k * blockDim.x;
          if (i < static_cast<uint32_t>(UKV_MAX_MISS_PAGES)) {
            pre_pg[k] = req->logical_page_ids[i];
            pre_mk[k] = req->row_masks[i];
            pre_rw[k] = token_rows ? req->staging_rows[i] : 0u;
          }
        }
        if (threadIdx.x == 0) {
          uint32_t rc = req->request_count;
          if (rc > static_cast<uint32_t>(UKV_MAX_BATCH_REQUESTS)) {
            ukv_raise_fault(ctl, UKV_FAULT_BAD_REQUEST_COUNT,
                            static_cast<int32_t>(rc));
            rc = 0u;
          }
          const uint32_t fseq = req->fetch_seq;
          snapshot->fetch_seq = fseq;
          snapshot->layer_index = req->layer_index;
          snapshot->staging_slot_base = req->staging_slot_base;
          snapshot->request_count = rc;
        }
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
          const uint32_t r = threadIdx.x + k * blockDim.x;
          if (r <= static_cast<uint32_t>(UKV_MAX_BATCH_REQUESTS)) {
            snapshot->request_page_offsets[r] = pre_off[k];
          }
          if (r < static_cast<uint32_t>(UKV_MAX_BATCH_REQUESTS)) {
            snapshot->prefill_request_ids[r] = pre_id[k];
          }
        }
        __syncthreads();
        const uint32_t rc = snapshot->request_count;
        uint32_t tp = snapshot->request_page_offsets[rc];
        if (tp > static_cast<uint32_t>(UKV_MAX_MISS_PAGES)) {
          if (threadIdx.x == 0) {
            ukv_raise_fault(ctl, UKV_FAULT_BAD_PAGE_COUNT,
                            static_cast<int32_t>(tp));
            snapshot->request_page_offsets[rc] = 0u;
          }
          tp = 0u;
        }
#pragma unroll
        for (uint32_t k = 0; k < kPre; ++k) {
          const uint32_t i = threadIdx.x + k * blockDim.x;
          if (i < tp) {
            snapshot->logical_page_ids[i] = pre_pg[k];
            snapshot->row_masks[i] = pre_mk[k];
            if (token_rows) snapshot->staging_rows[i] = pre_rw[k];
          }
        }
        constexpr uint32_t kBatch = 4u;
        for (uint32_t i = threadIdx.x + kPre * blockDim.x; i < tp;
             i += kBatch * blockDim.x) {
          uint32_t ids[kBatch];
          uint64_t mks[kBatch];
          uint32_t rws[kBatch];
#pragma unroll
          for (uint32_t j = 0; j < kBatch; ++j) {
            const uint32_t idx = i + j * blockDim.x;
            ids[j] = idx < tp ? req->logical_page_ids[idx] : 0u;
            mks[j] = idx < tp ? req->row_masks[idx] : 0ull;
            rws[j] = (token_rows && idx < tp) ? req->staging_rows[idx] : 0u;
          }
#pragma unroll
          for (uint32_t j = 0; j < kBatch; ++j) {
            const uint32_t idx = i + j * blockDim.x;
            if (idx < tp) {
              snapshot->logical_page_ids[idx] = ids[j];
              snapshot->row_masks[idx] = mks[j];
              if (token_rows) snapshot->staging_rows[idx] = rws[j];
            }
          }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
          s_t_snap_ns = ukv_globaltimer() - t_snap0;
          *args.next_page_index = 0u;
          if (trace_enabled) {
            args.slot_total_rows[0] = 0u;
          }
          __threadfence();
          s_t_copy_start = ukv_globaltimer();
          atomicExch(args.snapshot_seq, round);
          ukv_release_store_u32(&ctl->request_ready, 0u);
        }
      } else {
        if (threadIdx.x == 0) {
          while (true) {
            const uint32_t seq = ukv_ldg_cg_u32(args.snapshot_seq);
            if (seq == 0xffffffffu) {
              s_state = 1u;
              break;
            }
            if (seq >= round) {
              s_state = 2u;
              break;
            }
            __nanosleep(16);
          }
        }
        __syncthreads();
        if (s_state == 1u) {
          return;
        }
      }
      __syncthreads();

      const uint32_t request_count = snapshot->request_count;
      const uint32_t total_pages = snapshot->request_page_offsets[request_count];
      const uint32_t layer_index = snapshot->layer_index;
      const uint32_t fseq = snapshot->fetch_seq;
      if (layer_index >= static_cast<uint32_t>(args.num_layers)) {
        if (leader && threadIdx.x == 0) {
          for (int c = 0; c < K; ++c) {
            ukv_raise_fault(args.consumer_controls[c], UKV_FAULT_BAD_LAYER,
                            static_cast<int32_t>(layer_index));
          }
        }
      } else if (total_pages > 0u) {
        const uint64_t layer_offset = args.layer_offsets[layer_index];
        UkvCopyArgs copy_args{
            args.packed_base,
            args.mc_staging_base,
            args.packed_bytes,
            args.staging_bytes,
            args.frame_stride_bytes,
            args.payload_bytes,
            args.destination_slot_bytes,
            args.next_page_index,
            args.consumer_controls[0],
        };
        ukv_masked::ukv_copy_round_rows_fast_p16<true, false>(
            copy_args, snapshot, nullptr, request_count, total_pages,
            layer_index, snapshot->staging_slot_base, layer_offset, token_rows,
            num_ctas, args.next_page_index,
            trace_enabled ? &args.slot_total_rows[0] : nullptr);
      }

      __syncthreads();
      if (threadIdx.x == 0) {
        ukv_fence_acq_rel_sys();
        const uint32_t arrived =
            ukv_acq_rel_sys_add_u32(args.done_count, 1u) + 1u;
        s_is_last_cta = (arrived == round * num_ctas) ? 1u : 0u;
      }
      __syncthreads();
      if (s_is_last_cta) {
        if (threadIdx.x < static_cast<uint32_t>(K)) {
          const int c = static_cast<int>(threadIdx.x);
          ukv_release_store_u32(&args.consumer_controls[c]->completion_seq,
                                fseq);
        }
      }
      if (leader && threadIdx.x == 0) {
        while (ukv_ldg_cg_u32(args.done_count) < round * num_ctas) {
          __nanosleep(16);
        }
        const uint64_t t_end = ukv_globaltimer();
        if (args.nvls_stats != nullptr) {
          args.nvls_stats[0] += 1ull;
          args.nvls_stats[3] += 1ull;
          args.nvls_stats[15] += s_t_snap_ns;
          args.nvls_stats[17] += t_end - s_t_copy_start;
          args.nvls_stats[18] += static_cast<uint64_t>(total_pages);
        }
        if (trace_enabled) {
          const uint64_t idx = *args.nvls_trace_cursor;
          UkvNvlsTraceRecord* rec =
              &args.nvls_trace_ring[idx & args.nvls_trace_mask];
          rec->copy_start_ns = s_t_copy_start;
          rec->copy_end_ns = t_end;
          rec->snap_ns = static_cast<uint32_t>(s_t_snap_ns);
          rec->gather_ns = 0u;
          rec->cmp_ns = 0u;
          rec->total_pages = total_pages;
          rec->total_rows = args.slot_total_rows[0];
          rec->fetch_seq = fseq;
          rec->layer_index = layer_index;
          rec->request_count = static_cast<uint16_t>(request_count);
          rec->dispatch_mode = 0u;
          rec->row_bytes = args.row_value_bytes;
          rec->pad0 = 0u;
          __threadfence();
          rec->stamp = idx + 1ull;
          *args.nvls_trace_cursor = idx + 1ull;
        }
        service_clock_req();
      }
      __syncthreads();
      ++round;
    }
  }
}
#endif  // UKV_ENABLE_TMA

// ---------------------------------------------------------------------------
// Host: IPC helpers (§8)
//
// An IPC handle covers a whole allocation, so a region is described by the
// handle of its containing allocation plus a byte offset. Recovering the offset
// from the allocation base makes one helper serve both explicit cudaMalloc
// regions and caching-allocator tensors.
// ---------------------------------------------------------------------------

int64_t ukv_alloc_device(int64_t num_bytes, int64_t device) {
  TORCH_CHECK(num_bytes > 0, "num_bytes must be positive");
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  void* pointer = nullptr;
  CHECK_CUDA(cudaMalloc(&pointer, static_cast<size_t>(num_bytes)));
  CHECK_CUDA(cudaMemset(pointer, 0, static_cast<size_t>(num_bytes)));
  return reinterpret_cast<int64_t>(pointer);
}

void ukv_free_device(int64_t pointer) {
  if (pointer != 0) {
    CHECK_CUDA(cudaFree(reinterpret_cast<void*>(pointer)));
  }
}

std::tuple<py::bytes, int64_t, int64_t> ukv_export_region(int64_t pointer) {
  TORCH_CHECK(pointer != 0, "pointer must be non-zero");
  CUdeviceptr base = 0;
  size_t size = 0;
  CHECK_CU(
      cuMemGetAddressRange(&base, &size, static_cast<CUdeviceptr>(pointer)));
  cudaIpcMemHandle_t handle{};
  CHECK_CUDA(cudaIpcGetMemHandle(&handle, reinterpret_cast<void*>(base)));
  const int64_t offset = pointer - static_cast<int64_t>(base);
  return {py::bytes(reinterpret_cast<const char*>(&handle), sizeof(handle)),
          offset, static_cast<int64_t>(size)};
}

int64_t ukv_open_region(const py::bytes& handle_bytes, int64_t offset,
                        int64_t device) {
  const std::string raw = handle_bytes;
  TORCH_CHECK(raw.size() == sizeof(cudaIpcMemHandle_t), "IPC handle must be ",
              sizeof(cudaIpcMemHandle_t), " bytes, got ", raw.size());
  cudaIpcMemHandle_t handle{};
  std::memcpy(&handle, raw.data(), sizeof(handle));
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  void* base = nullptr;
  CHECK_CUDA(
      cudaIpcOpenMemHandle(&base, handle, cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(base) + offset;
}

void ukv_close_region(int64_t base_pointer) {
  if (base_pointer != 0) {
    CHECK_CUDA(cudaIpcCloseMemHandle(reinterpret_cast<void*>(base_pointer)));
  }
}

// ---------------------------------------------------------------------------
// Ultra-low-latency NVLink P2P int32 broadcast (CUDA-Graph safe, 0 NCCL)
//
// Used on Decode TP ranks (GPUs 4..7 on one node) under Route 2 NVLS to align
// topk_indices from TP0 to TP1..TP(K-1) in ~2-3 us instead of ~11 us NCCL.
// Double-buffered (2 slots of 1 MiB) with monotonic device-side launch_ticket
// so CUDA Graph capture & replay need zero host-side sequence updates.
// ---------------------------------------------------------------------------

constexpr int UKV_P2P_BCAST_MAX_RANKS = 8;
constexpr int UKV_P2P_BCAST_CTAS = 16;
constexpr int UKV_P2P_BCAST_THREADS = 256;
constexpr int64_t UKV_P2P_BCAST_MAX_ELEMS = 256 * 2048;
constexpr int UKV_P2P_BCAST_NVLS_SLOTS = 4;
// Slots [0 .. NVLS_SLOTS-1] serve p2p_bcast_i32; slots
// [NVLS_SLOTS .. 2*NVLS_SLOTS-1] serve p2p_allgather_i32 without interference.
constexpr int UKV_P2P_NVLS_TOTAL_SLOTS = UKV_P2P_BCAST_NVLS_SLOTS * 2;

struct alignas(128) UkvP2pBcastRegion {
  uint32_t launch_ticket;
  uint32_t cta_done;
  uint32_t _pad0[30];
  uint32_t ready_seq;
  uint32_t _pad1[31];
  uint32_t done_seq[UKV_P2P_BCAST_MAX_RANKS][32];
  // Symmetric AllGather control state (isolated from broadcast counters)
  unsigned long long ag_send_ticket;
  unsigned long long ag_send_cta_done;
  unsigned long long ag_recv_ticket;
  unsigned long long ag_recv_cta_done;
  uint32_t _pad2[24];
  uint32_t ag_ready_seq[UKV_P2P_BCAST_MAX_RANKS][32];
  uint32_t ag_done_seq[UKV_P2P_BCAST_MAX_RANKS][32];
  // Unicast P2P fallback payload slots
  int32_t slots[2][UKV_P2P_BCAST_MAX_ELEMS];
  int32_t ag_slots[2][UKV_P2P_BCAST_MAX_ELEMS];
};

struct UkvP2pBcastPeerPtrs {
  UkvP2pBcastRegion* peers[UKV_P2P_BCAST_MAX_RANKS];
};

template <bool UseNvls, bool WaitPdl>
__global__
__launch_bounds__(UKV_P2P_BCAST_THREADS) void ukv_p2p_bcast_send_kernel(
    const int32_t* __restrict__ src, int32_t numel,
    UkvP2pBcastRegion* __restrict__ local_reg,
    const __grid_constant__ UkvP2pBcastPeerPtrs peer_ptrs,
    int32_t* __restrict__ mc_payload_base, int world_size) {
  __shared__ uint32_t s_step;
  __shared__ uint32_t s_last;
  if (threadIdx.x == 0) {
    const uint32_t ticket = atomicAdd(&local_reg->launch_ticket, 1u);
    const uint32_t step =
        (ticket / static_cast<uint32_t>(UKV_P2P_BCAST_CTAS)) + 1u;
    s_step = step;
    constexpr uint32_t kNumSlots =
        UseNvls ? static_cast<uint32_t>(UKV_P2P_BCAST_NVLS_SLOTS) : 2u;
    if (step > kNumSlots) {
      const uint32_t need = step - kNumSlots;
      for (int r = 1; r < world_size; ++r) {
        while (static_cast<int32_t>(
                   ukv_acquire_load_u32(&local_reg->done_seq[r][0]) - need) <
               0) {
          __nanosleep(32);
        }
      }
    }
  }
  __syncthreads();

  if constexpr (WaitPdl) {
    // Wait for cooperative_topk_pdl to finish writing src, then immediately
    // release dependent DPM on TP0 (DPM Phase 0 overlaps this NVLS send!).
    ukv_pdl_wait();
    ukv_pdl_trigger();
  }

  const uint32_t step = s_step;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  const uint32_t n_vec4 = static_cast<uint32_t>(numel) >> 2;
  const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(src);

  if constexpr (UseNvls) {
    const uint32_t slot = step & (UKV_P2P_BCAST_NVLS_SLOTS - 1u);
    int32_t* const mc_slot =
        mc_payload_base + static_cast<int64_t>(slot) * UKV_P2P_BCAST_MAX_ELEMS;
    uint4* const mc4 = reinterpret_cast<uint4*>(mc_slot);
    for (uint32_t i = tid; i < n_vec4; i += stride) {
      const uint4 v = src4[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile(
          "multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(
              mc4 + i),
          "f"(__uint_as_float(v.x)), "f"(__uint_as_float(v.y)),
          "f"(__uint_as_float(v.z)), "f"(__uint_as_float(v.w))
          : "memory");
#else
      mc4[i] = v;
#endif
    }
    const uint32_t tail_base = n_vec4 << 2;
    for (uint32_t i = tail_base + tid; i < static_cast<uint32_t>(numel);
         i += stride) {
      const int32_t v = src[i];
      for (int r = 1; r < world_size; ++r) {
        peer_ptrs.peers[r]->slots[0][i] = v;
      }
    }
  } else {
    const uint32_t slot = step & 1u;
    for (uint32_t i = tid; i < n_vec4; i += stride) {
      const uint4 v = src4[i];
#pragma unroll
      for (int r = 1; r < UKV_P2P_BCAST_MAX_RANKS; ++r) {
        if (r < world_size) {
          reinterpret_cast<uint4*>(peer_ptrs.peers[r]->slots[slot])[i] = v;
        }
      }
    }
    const uint32_t tail_base = n_vec4 << 2;
    for (uint32_t i = tail_base + tid; i < static_cast<uint32_t>(numel);
         i += stride) {
      const int32_t v = src[i];
      for (int r = 1; r < world_size; ++r) {
        peer_ptrs.peers[r]->slots[slot][i] = v;
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    const uint32_t arrived = atomicAdd(&local_reg->cta_done, 1u) + 1u;
    const bool is_last =
        (arrived == step * static_cast<uint32_t>(UKV_P2P_BCAST_CTAS));
    s_last = is_last ? 1u : 0u;
    if (is_last) {
      __threadfence_system();
    }
  }
  __syncthreads();
  if (s_last != 0u && threadIdx.x >= 1u &&
      threadIdx.x < static_cast<uint32_t>(world_size)) {
    ukv_release_store_u32(&peer_ptrs.peers[threadIdx.x]->ready_seq, step);
  }
}

template <bool UseNvls>
__global__
__launch_bounds__(UKV_P2P_BCAST_THREADS) void ukv_p2p_bcast_recv_kernel(
    int32_t* __restrict__ dst, int32_t numel,
    UkvP2pBcastRegion* __restrict__ local_reg,
    const int32_t* __restrict__ local_payload_base,
    uint32_t* __restrict__ tp0_done_seq_ptr) {
  __shared__ uint32_t s_step;
  if (threadIdx.x == 0) {
    const uint32_t ticket = atomicAdd(&local_reg->launch_ticket, 1u);
    const uint32_t step =
        (ticket / static_cast<uint32_t>(UKV_P2P_BCAST_CTAS)) + 1u;
    s_step = step;
  }
  __syncthreads();

  // Fire SM90 PDL immediately BEFORE spinning on ready_seq so dependent DPM on
  // TP1..K-1 completes its entire ~10 us Phase 0 (SMEM zero + tokbuf hash)
  // while waiting for TP0's indexer, then pauses cleanly at
  // cudaGridDependencySynchronize() until this recv finishes writing dst.
  ukv_pdl_trigger();

  const uint32_t step = s_step;
  if (threadIdx.x == 0) {
    while (static_cast<int32_t>(ukv_acquire_load_u32(&local_reg->ready_seq) -
                                step) < 0) {
      __nanosleep(32);
    }
  }
  __syncthreads();

  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  const uint32_t n_vec4 = static_cast<uint32_t>(numel) >> 2;
  const int32_t* __restrict__ slot_src = nullptr;
  if constexpr (UseNvls) {
    const uint32_t slot = step & (UKV_P2P_BCAST_NVLS_SLOTS - 1u);
    slot_src = local_payload_base +
               static_cast<int64_t>(slot) * UKV_P2P_BCAST_MAX_ELEMS;
  } else {
    const uint32_t slot = step & 1u;
    slot_src = local_reg->slots[slot];
  }
  const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(slot_src);
  uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst);

  for (uint32_t i = tid; i < n_vec4; i += stride) {
    dst4[i] = src4[i];
  }
  const uint32_t tail_base = n_vec4 << 2;
  for (uint32_t i = tail_base + tid; i < static_cast<uint32_t>(numel);
       i += stride) {
    dst[i] = UseNvls ? local_reg->slots[0][i] : slot_src[i];
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t arrived = atomicAdd(&local_reg->cta_done, 1u) + 1u;
    if (arrived == step * static_cast<uint32_t>(UKV_P2P_BCAST_CTAS)) {
      ukv_release_store_u32(tp0_done_seq_ptr, step);
    }
  }
}

int64_t ukv_p2p_bcast_region_bytes() {
  return static_cast<int64_t>(sizeof(UkvP2pBcastRegion));
}

int64_t ukv_p2p_bcast_nvls_payload_bytes() {
  return static_cast<int64_t>(UKV_P2P_NVLS_TOTAL_SLOTS) *
         UKV_P2P_BCAST_MAX_ELEMS * static_cast<int64_t>(sizeof(int32_t));
}

int64_t ukv_p2p_bcast_max_elems() { return UKV_P2P_BCAST_MAX_ELEMS; }

void ukv_p2p_bcast_i32(const torch::Tensor& tensor, int64_t rank,
                       int64_t world_size, int64_t local_ptr,
                       const std::vector<int64_t>& peer_ptrs,
                       int64_t mc_payload_ptr, int64_t local_payload_ptr,
                       bool use_pdl) {
  TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous(),
              "p2p_bcast_i32 requires contiguous CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kInt32,
              "p2p_bcast_i32 requires int32 tensor");
  const int64_t numel = tensor.numel();
  if (numel <= 0 || world_size <= 1) {
    return;
  }
  TORCH_CHECK(numel <= UKV_P2P_BCAST_MAX_ELEMS, "p2p_bcast_i32 numel ", numel,
              " exceeds max ", UKV_P2P_BCAST_MAX_ELEMS);
  TORCH_CHECK(world_size <= UKV_P2P_BCAST_MAX_RANKS,
              "p2p_bcast_i32 world_size ", world_size, " exceeds max ",
              UKV_P2P_BCAST_MAX_RANKS);
  TORCH_CHECK(static_cast<int64_t>(peer_ptrs.size()) == world_size,
              "peer_ptrs length mismatch");
  TORCH_CHECK(local_ptr != 0, "local_ptr must be non-zero");

  const at::cuda::CUDAGuard guard(tensor.device());
  const int dev = static_cast<int>(tensor.device().index());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  auto* local_reg = reinterpret_cast<UkvP2pBcastRegion*>(local_ptr);

  if (rank == 0) {
    UkvP2pBcastPeerPtrs peers{};
    for (int r = 0; r < static_cast<int>(world_size); ++r) {
      peers.peers[r] = reinterpret_cast<UkvP2pBcastRegion*>(peer_ptrs[r]);
    }
    const bool use_nvls = (mc_payload_ptr != 0);
    const bool pdl =
        use_pdl && ukv_pdl_enabled() && ukv_device_supports_pdl(dev);
    auto* mc_ptr = reinterpret_cast<int32_t*>(mc_payload_ptr);
    if (pdl) {
      cudaLaunchConfig_t config{};
      config.gridDim = dim3(UKV_P2P_BCAST_CTAS);
      config.blockDim = dim3(UKV_P2P_BCAST_THREADS);
      config.dynamicSmemBytes = 0;
      config.stream = stream;
      cudaLaunchAttribute attrs[1];
      attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[0].val.programmaticStreamSerializationAllowed = 1;
      config.attrs = attrs;
      config.numAttrs = 1;
      if (use_nvls) {
        CHECK_CUDA(cudaLaunchKernelEx(
            &config, ukv_p2p_bcast_send_kernel<true, true>,
            tensor.data_ptr<int32_t>(), static_cast<int32_t>(numel), local_reg,
            peers, mc_ptr, static_cast<int>(world_size)));
      } else {
        CHECK_CUDA(cudaLaunchKernelEx(
            &config, ukv_p2p_bcast_send_kernel<false, true>,
            tensor.data_ptr<int32_t>(), static_cast<int32_t>(numel), local_reg,
            peers, mc_ptr, static_cast<int>(world_size)));
      }
    } else if (use_nvls) {
      ukv_p2p_bcast_send_kernel<true, false>
          <<<UKV_P2P_BCAST_CTAS, UKV_P2P_BCAST_THREADS, 0, stream>>>(
              tensor.data_ptr<int32_t>(), static_cast<int32_t>(numel),
              local_reg, peers, mc_ptr, static_cast<int>(world_size));
    } else {
      ukv_p2p_bcast_send_kernel<false, false>
          <<<UKV_P2P_BCAST_CTAS, UKV_P2P_BCAST_THREADS, 0, stream>>>(
              tensor.data_ptr<int32_t>(), static_cast<int32_t>(numel),
              local_reg, peers, mc_ptr, static_cast<int>(world_size));
    }
  } else {
    auto* tp0_reg = reinterpret_cast<UkvP2pBcastRegion*>(peer_ptrs[0]);
    const bool use_nvls = (local_payload_ptr != 0);
    const auto* lp_ptr = reinterpret_cast<const int32_t*>(local_payload_ptr);
    if (use_nvls) {
      ukv_p2p_bcast_recv_kernel<true>
          <<<UKV_P2P_BCAST_CTAS, UKV_P2P_BCAST_THREADS, 0, stream>>>(
              tensor.data_ptr<int32_t>(), static_cast<int32_t>(numel),
              local_reg, lp_ptr, &tp0_reg->done_seq[rank][0]);
    } else {
      ukv_p2p_bcast_recv_kernel<false>
          <<<UKV_P2P_BCAST_CTAS, UKV_P2P_BCAST_THREADS, 0, stream>>>(
              tensor.data_ptr<int32_t>(), static_cast<int32_t>(numel),
              local_reg, lp_ptr, &tp0_reg->done_seq[rank][0]);
    }
  }
  CHECK_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Ultra-low-latency NVLink NVLS / P2P symmetric int32 AllGather
// (CUDA-Graph safe, single-kernel 1-CTA x 1024-thread design, 0 deadlock risk,
//  0 inter-CTA atomics, 0 NCCL)
//
// Used by Decode TP Batch-Split Indexer: each TP rank computes paged_mqa_logits
// + topk on its own disjoint request shard [local_elem_offset, +local_elem_count)
// and publishes that shard via NVLS multimem.st (or unicast P2P fallback) so
// every TP rank obtains bitwise-identical full topk_indices in ~3-5 us/layer.
// ---------------------------------------------------------------------------

constexpr int UKV_P2P_AG_THREADS = 1024;

template <bool UseNvls, bool WaitPdl, bool TriggerPdl>
__global__
__launch_bounds__(UKV_P2P_AG_THREADS, 1) void ukv_p2p_allgather_kernel(
    int32_t* __restrict__ full_buf, int32_t total_elems,
    int32_t local_elem_offset, int32_t local_elem_count, int rank,
    int world_size, UkvP2pBcastRegion* __restrict__ local_reg,
    const __grid_constant__ UkvP2pBcastPeerPtrs peer_ptrs,
    int32_t* __restrict__ mc_payload_base,
    const int32_t* __restrict__ local_payload_base) {
  __shared__ unsigned long long s_step64;
  if (threadIdx.x == 0) {
    const unsigned long long step64 =
        atomicAdd(&local_reg->ag_send_ticket, 1ULL) + 1ULL;
    s_step64 = step64;
    // Phase 0: Wait until all peers have finished reading this ring slot from
    // `step64 - kNumSlots` before we overwrite our slice in that slot.
    constexpr unsigned long long kNumSlots =
        UseNvls ? static_cast<unsigned long long>(UKV_P2P_BCAST_NVLS_SLOTS)
                : 2ULL;
    if (step64 > kNumSlots) {
      const uint32_t need = static_cast<uint32_t>(step64 - kNumSlots);
      for (int p = 0; p < world_size; ++p) {
        if (p == rank) {
          continue;
        }
        while (static_cast<int32_t>(
                   ukv_acquire_load_u32(&local_reg->ag_done_seq[p][0]) -
                   need) < 0) {
          __nanosleep(32);
        }
      }
    }
  }
  __syncthreads();

  if constexpr (WaitPdl) {
    ukv_pdl_wait();
  }
  if constexpr (TriggerPdl) {
    // Allow dependent DPM Phase 0 (~10 us) to run ahead while this AllGather
    // exchanges topk shards across TP ranks.
    ukv_pdl_trigger();
  }

  const uint32_t step32 = static_cast<uint32_t>(s_step64);
  const uint32_t tid = threadIdx.x;
  const uint32_t stride = UKV_P2P_AG_THREADS;

  // Phase 1: Publish this rank's local shard into the ring slot.
  if (local_elem_count > 0) {
    const bool aligned4 =
        (((local_elem_offset | local_elem_count) & 3) == 0);
    const int32_t* __restrict__ src_slice = full_buf + local_elem_offset;

    if constexpr (UseNvls) {
      const uint32_t slot =
          (step32 & (UKV_P2P_BCAST_NVLS_SLOTS - 1u)) +
          static_cast<uint32_t>(UKV_P2P_BCAST_NVLS_SLOTS);
      int32_t* const mc_slot =
          mc_payload_base +
          static_cast<int64_t>(slot) * UKV_P2P_BCAST_MAX_ELEMS +
          local_elem_offset;
      if (aligned4) {
        const uint32_t n_vec4 = static_cast<uint32_t>(local_elem_count) >> 2;
        const uint4* __restrict__ src4 =
            reinterpret_cast<const uint4*>(src_slice);
        uint4* const mc4 = reinterpret_cast<uint4*>(mc_slot);
        for (uint32_t i = tid; i < n_vec4; i += stride) {
          const uint4 v = src4[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          asm volatile(
              "multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::
                  "l"(mc4 + i),
              "f"(__uint_as_float(v.x)), "f"(__uint_as_float(v.y)),
              "f"(__uint_as_float(v.z)), "f"(__uint_as_float(v.w))
              : "memory");
#else
          mc4[i] = v;
#endif
        }
      } else {
        for (uint32_t i = tid; i < static_cast<uint32_t>(local_elem_count);
             i += stride) {
          const uint32_t bits = static_cast<uint32_t>(src_slice[i]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          asm volatile(
              "multimem.st.relaxed.sys.global.f32 [%0], %1;" ::"l"(mc_slot + i),
              "f"(__uint_as_float(bits))
              : "memory");
#else
          mc_slot[i] = src_slice[i];
#endif
        }
      }
    } else {
      const uint32_t slot = step32 & 1u;
      if (aligned4) {
        const uint32_t n_vec4 = static_cast<uint32_t>(local_elem_count) >> 2;
        const uint4* __restrict__ src4 =
            reinterpret_cast<const uint4*>(src_slice);
        for (uint32_t i = tid; i < n_vec4; i += stride) {
          const uint4 v = src4[i];
#pragma unroll
          for (int p = 0; p < UKV_P2P_BCAST_MAX_RANKS; ++p) {
            if (p < world_size && p != rank) {
              reinterpret_cast<uint4*>(peer_ptrs.peers[p]->ag_slots[slot] +
                                       local_elem_offset)[i] = v;
            }
          }
        }
      } else {
        for (uint32_t i = tid; i < static_cast<uint32_t>(local_elem_count);
             i += stride) {
          const int32_t v = src_slice[i];
          for (int p = 0; p < world_size; ++p) {
            if (p != rank) {
              peer_ptrs.peers[p]->ag_slots[slot][local_elem_offset + i] = v;
            }
          }
        }
      }
    }
  }

  // Phase 2: All-to-all release/acquire barrier across the TP group.
  // __threadfence_system() inside a single CTA ensures every thread's NVLS/P2P
  // store is globally visible before the release stores to peer ready_seq.
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
  }
  __syncthreads();
  if (tid < static_cast<uint32_t>(world_size) && static_cast<int>(tid) != rank) {
    ukv_release_store_u32(&peer_ptrs.peers[tid]->ag_ready_seq[rank][0], step32);
    while (static_cast<int32_t>(
               ukv_acquire_load_u32(&local_reg->ag_ready_seq[tid][0]) -
               step32) < 0) {
      __nanosleep(32);
    }
  }
  __syncthreads();

  // Phase 3: Pull all remote peers' shards from local HBM into full_buf.
  const int32_t remote_elems = total_elems - local_elem_count;
  if (remote_elems > 0) {
    const int32_t* __restrict__ slot_src = nullptr;
    if constexpr (UseNvls) {
      const uint32_t slot =
          (step32 & (UKV_P2P_BCAST_NVLS_SLOTS - 1u)) +
          static_cast<uint32_t>(UKV_P2P_BCAST_NVLS_SLOTS);
      slot_src = local_payload_base +
                 static_cast<int64_t>(slot) * UKV_P2P_BCAST_MAX_ELEMS;
    } else {
      const uint32_t slot = step32 & 1u;
      slot_src = local_reg->ag_slots[slot];
    }

    const bool aligned4 =
        (((local_elem_offset | local_elem_count | total_elems) & 3) == 0);
    if (aligned4) {
      const uint32_t off4 = static_cast<uint32_t>(local_elem_offset) >> 2;
      const uint32_t cnt4 = static_cast<uint32_t>(local_elem_count) >> 2;
      const uint32_t rem4 = static_cast<uint32_t>(remote_elems) >> 2;
      const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(slot_src);
      uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(full_buf);
      for (uint32_t k = tid; k < rem4; k += stride) {
        const uint32_t idx4 = (k < off4) ? k : (k + cnt4);
        dst4[idx4] = src4[idx4];
      }
    } else {
      const uint32_t off = static_cast<uint32_t>(local_elem_offset);
      const uint32_t cnt = static_cast<uint32_t>(local_elem_count);
      const uint32_t rem = static_cast<uint32_t>(remote_elems);
      for (uint32_t k = tid; k < rem; k += stride) {
        const uint32_t idx = (k < off) ? k : (k + cnt);
        full_buf[idx] = slot_src[idx];
      }
    }
  }

  // Signal peers that this rank is done reading this ring slot.
  __syncthreads();
  if (tid < static_cast<uint32_t>(world_size) && static_cast<int>(tid) != rank) {
    ukv_release_store_u32(&peer_ptrs.peers[tid]->ag_done_seq[rank][0], step32);
  }
}

void ukv_p2p_allgather_i32(const torch::Tensor& full_tensor,
                           int64_t local_elem_offset, int64_t local_elem_count,
                           int64_t rank, int64_t world_size, int64_t local_ptr,
                           const std::vector<int64_t>& peer_ptrs,
                           int64_t mc_payload_ptr, int64_t local_payload_ptr,
                           bool use_pdl) {
  TORCH_CHECK(full_tensor.is_cuda() && full_tensor.is_contiguous(),
              "p2p_allgather_i32 requires contiguous CUDA tensor");
  TORCH_CHECK(full_tensor.scalar_type() == torch::kInt32,
              "p2p_allgather_i32 requires int32 tensor");
  const int64_t total_elems = full_tensor.numel();
  if (total_elems <= 0 || world_size <= 1) {
    return;
  }
  TORCH_CHECK(total_elems <= UKV_P2P_BCAST_MAX_ELEMS,
              "p2p_allgather_i32 numel ", total_elems, " exceeds max ",
              UKV_P2P_BCAST_MAX_ELEMS);
  TORCH_CHECK(world_size <= UKV_P2P_BCAST_MAX_RANKS,
              "p2p_allgather_i32 world_size ", world_size, " exceeds max ",
              UKV_P2P_BCAST_MAX_RANKS);
  TORCH_CHECK(rank >= 0 && rank < world_size, "p2p_allgather_i32 bad rank ",
              rank);
  TORCH_CHECK(local_elem_offset >= 0 && local_elem_count >= 0 &&
                  local_elem_offset + local_elem_count <= total_elems,
              "p2p_allgather_i32 invalid slice offset=", local_elem_offset,
              " count=", local_elem_count, " total=", total_elems);
  TORCH_CHECK(static_cast<int64_t>(peer_ptrs.size()) == world_size,
              "peer_ptrs length mismatch");
  TORCH_CHECK(local_ptr != 0, "local_ptr must be non-zero");

  const at::cuda::CUDAGuard guard(full_tensor.device());
  const int dev = static_cast<int>(full_tensor.device().index());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  auto* local_reg = reinterpret_cast<UkvP2pBcastRegion*>(local_ptr);
  UkvP2pBcastPeerPtrs peers{};
  for (int r = 0; r < static_cast<int>(world_size); ++r) {
    TORCH_CHECK(peer_ptrs[r] != 0, "peer_ptrs[", r, "] must be non-zero");
    peers.peers[r] = reinterpret_cast<UkvP2pBcastRegion*>(peer_ptrs[r]);
  }

  const bool use_nvls = (mc_payload_ptr != 0 && local_payload_ptr != 0);
  const bool pdl =
      use_pdl && ukv_pdl_enabled() && ukv_device_supports_pdl(dev);
  const bool wait_pdl = pdl && (local_elem_count > 0);
  auto* mc_ptr = reinterpret_cast<int32_t*>(mc_payload_ptr);
  const auto* lp_ptr = reinterpret_cast<const int32_t*>(local_payload_ptr);
  int32_t* data_ptr = full_tensor.data_ptr<int32_t>();

  if (wait_pdl) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1);
    config.blockDim = dim3(UKV_P2P_AG_THREADS);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = 1;
    if (use_nvls) {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_p2p_allgather_kernel<true, true, true>, data_ptr,
          static_cast<int32_t>(total_elems),
          static_cast<int32_t>(local_elem_offset),
          static_cast<int32_t>(local_elem_count), static_cast<int>(rank),
          static_cast<int>(world_size), local_reg, peers, mc_ptr, lp_ptr));
    } else {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_p2p_allgather_kernel<false, true, true>, data_ptr,
          static_cast<int32_t>(total_elems),
          static_cast<int32_t>(local_elem_offset),
          static_cast<int32_t>(local_elem_count), static_cast<int>(rank),
          static_cast<int>(world_size), local_reg, peers, mc_ptr, lp_ptr));
    }
  } else if (use_nvls && pdl) {
    ukv_p2p_allgather_kernel<true, false, true>
        <<<1, UKV_P2P_AG_THREADS, 0, stream>>>(
            data_ptr, static_cast<int32_t>(total_elems),
            static_cast<int32_t>(local_elem_offset),
            static_cast<int32_t>(local_elem_count), static_cast<int>(rank),
            static_cast<int>(world_size), local_reg, peers, mc_ptr, lp_ptr);
  } else if (use_nvls) {
    ukv_p2p_allgather_kernel<true, false, false>
        <<<1, UKV_P2P_AG_THREADS, 0, stream>>>(
            data_ptr, static_cast<int32_t>(total_elems),
            static_cast<int32_t>(local_elem_offset),
            static_cast<int32_t>(local_elem_count), static_cast<int>(rank),
            static_cast<int>(world_size), local_reg, peers, mc_ptr, lp_ptr);
  } else if (pdl) {
    ukv_p2p_allgather_kernel<false, false, true>
        <<<1, UKV_P2P_AG_THREADS, 0, stream>>>(
            data_ptr, static_cast<int32_t>(total_elems),
            static_cast<int32_t>(local_elem_offset),
            static_cast<int32_t>(local_elem_count), static_cast<int>(rank),
            static_cast<int>(world_size), local_reg, peers, mc_ptr, lp_ptr);
  } else {
    ukv_p2p_allgather_kernel<false, false, false>
        <<<1, UKV_P2P_AG_THREADS, 0, stream>>>(
            data_ptr, static_cast<int32_t>(total_elems),
            static_cast<int32_t>(local_elem_offset),
            static_cast<int32_t>(local_elem_count), static_cast<int>(rank),
            static_cast<int>(world_size), local_reg, peers, mc_ptr, lp_ptr);
  }
  CHECK_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Host: CUDA VMM & NVLS Hardware Multicast helpers (Route 2)
// ---------------------------------------------------------------------------

struct UkvVmmAllocation {
  CUmemGenericAllocationHandle phys_handle = 0;
  CUdeviceptr va = 0;
  size_t alloc_bytes = 0;
  int device = -1;
};

struct UkvNvlsMulticastObject {
  CUmemGenericAllocationHandle mc_handle = 0;
  size_t alloc_bytes = 0;
  // Producer-side scratch allocation + mapped MC VA (if bound as sender)
  CUmemGenericAllocationHandle producer_scratch = 0;
  CUdeviceptr producer_mc_va = 0;
  int producer_device = -1;
  // Devices whose memory this process bound to mc_handle (for clean unbind)
  std::vector<int> bound_devices;
};

struct UkvPeerVmmMapping {
  CUmemGenericAllocationHandle phys_handle = 0;
  CUdeviceptr va = 0;
  size_t alloc_bytes = 0;
  int device = -1;
};

std::mutex g_nvls_mutex;
std::unordered_map<uint64_t, UkvVmmAllocation> g_vmm_allocations;
std::unordered_map<int64_t, UkvNvlsMulticastObject> g_nvls_objects;
std::unordered_map<uint64_t, UkvPeerVmmMapping> g_peer_vmm_mappings;
int64_t g_next_nvls_id = 1;

bool ukv_nvls_supported(int64_t device) {
  if (cuInit(0) != CUDA_SUCCESS) {
    return false;
  }
  CUdevice dev = 0;
  if (cuDeviceGet(&dev, static_cast<int>(device)) != CUDA_SUCCESS) {
    return false;
  }
  int mc_sup = 0, vmm_sup = 0, posix_sup = 0, major = 0;
  if (cuDeviceGetAttribute(&mc_sup, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
                           dev) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(
          &vmm_sup, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
          dev) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(
          &posix_sup,
          CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
          dev) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                           dev) != CUDA_SUCCESS) {
    return false;
  }
  return mc_sup != 0 && vmm_sup != 0 && posix_sup != 0 && major >= 9;
}

int64_t ukv_vmm_staging_granularity(int64_t device, int64_t num_mc_devices) {
  CHECK_CU(cuInit(0));
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  CUmemAllocationProp mprop{};
  mprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  mprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  mprop.location.id = static_cast<int>(device);
  mprop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  size_t vmm_gran = 0;
  CHECK_CU(cuMemGetAllocationGranularity(&vmm_gran, &mprop,
                                         CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  size_t mc_gran = vmm_gran;
  if (num_mc_devices > 0 && ukv_nvls_supported(device)) {
    CUmulticastObjectProp mc_prop{};
    mc_prop.numDevices = static_cast<unsigned int>(num_mc_devices);
    mc_prop.size = vmm_gran;
    mc_prop.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    if (cuMulticastGetGranularity(&mc_gran, &mc_prop,
                                  CU_MULTICAST_GRANULARITY_MINIMUM) !=
        CUDA_SUCCESS) {
      mc_gran = vmm_gran;
    }
  }
  return static_cast<int64_t>(std::max(vmm_gran, mc_gran));
}

std::tuple<torch::Tensor, int64_t> ukv_alloc_vmm_staging(
    int64_t num_bytes, int64_t device, int64_t num_mc_devices) {
  TORCH_CHECK(num_bytes > 0, "num_bytes must be positive");
  CHECK_CU(cuInit(0));
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  // Ensure primary CUDA context is active on this device.
  CHECK_CUDA(cudaFree(nullptr));

  const size_t gran =
      static_cast<size_t>(ukv_vmm_staging_granularity(device, num_mc_devices));
  const size_t alloc_bytes =
      ((static_cast<size_t>(num_bytes) + gran - 1u) / gran) * gran;

  CUmemAllocationProp mprop{};
  mprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  mprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  mprop.location.id = static_cast<int>(device);
  mprop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  mprop.allocFlags.gpuDirectRDMACapable = 1;

  CUmemGenericAllocationHandle phys = 0;
  CUresult rc = cuMemCreate(&phys, alloc_bytes, &mprop, 0);
  if (rc != CUDA_SUCCESS) {
    mprop.allocFlags.gpuDirectRDMACapable = 0;
    CHECK_CU(cuMemCreate(&phys, alloc_bytes, &mprop, 0));
  }

  CUdeviceptr va = 0;
  CHECK_CU(cuMemAddressReserve(&va, alloc_bytes, gran, 0, 0));
  CHECK_CU(cuMemMap(va, alloc_bytes, 0, phys, 0));
  CUmemAccessDesc acc{};
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc.location.id = static_cast<int>(device);
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CHECK_CU(cuMemSetAccess(va, alloc_bytes, &acc, 1));
  CHECK_CU(cuMemsetD8(va, 0, alloc_bytes));

  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    g_vmm_allocations[static_cast<uint64_t>(va)] =
        UkvVmmAllocation{phys, va, alloc_bytes, static_cast<int>(device)};
  }

  const auto options =
      torch::TensorOptions()
          .dtype(torch::kUInt8)
          .device(torch::kCUDA, static_cast<c10::DeviceIndex>(device));
  auto deleter = [](void* ptr) {
    if (ptr == nullptr) return;
    UkvVmmAllocation entry{};
    {
      std::lock_guard<std::mutex> lock(g_nvls_mutex);
      auto it = g_vmm_allocations.find(reinterpret_cast<uint64_t>(ptr));
      if (it == g_vmm_allocations.end()) return;
      entry = it->second;
      g_vmm_allocations.erase(it);
    }
    cuMemUnmap(entry.va, entry.alloc_bytes);
    cuMemAddressFree(entry.va, entry.alloc_bytes);
    cuMemRelease(entry.phys_handle);
  };
  torch::Tensor tensor = torch::from_blob(reinterpret_cast<void*>(va),
                                          {num_bytes}, deleter, options);
  return {tensor, static_cast<int64_t>(alloc_bytes)};
}

int64_t ukv_export_vmm_fd(int64_t pointer) {
  UkvVmmAllocation entry{};
  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    auto it = g_vmm_allocations.find(static_cast<uint64_t>(pointer));
    TORCH_CHECK(it != g_vmm_allocations.end(),
                "pointer is not a VMM staging allocation");
    entry = it->second;
  }
  int fd = -1;
  CHECK_CU(cuMemExportToShareableHandle(
      &fd, entry.phys_handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
  return static_cast<int64_t>(fd);
}

void ukv_nvls_add_device(int64_t mc_obj_id, int64_t device);

std::tuple<int64_t, int64_t> ukv_nvls_create_multicast(int64_t alloc_bytes,
                                                       int64_t num_devices) {
  // Multi-process NVLS: the creator only constructs the object. Each member
  // process (including the creator) must call ukv_nvls_add_device for its own
  // CUDA device before any BindMem. Prefill/Decode use disjoint
  // CUDA_VISIBLE_DEVICES, so no single process can AddDevice every member.
  TORCH_CHECK(alloc_bytes > 0, "alloc_bytes must be positive");
  TORCH_CHECK(num_devices >= 1 && num_devices <= 16,
              "num_devices must be in [1, 16], got ", num_devices);
  CHECK_CU(cuInit(0));
  CHECK_CUDA(cudaFree(nullptr));

  CUmulticastObjectProp prop{};
  prop.numDevices = static_cast<unsigned int>(num_devices);
  prop.size = static_cast<size_t>(alloc_bytes);
  prop.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  prop.flags = 0;

  CUmemGenericAllocationHandle mc_h = 0;
  CHECK_CU(cuMulticastCreate(&mc_h, &prop));
  int mc_fd = -1;
  CHECK_CU(cuMemExportToShareableHandle(
      &mc_fd, mc_h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));

  int64_t obj_id = 0;
  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    obj_id = g_next_nvls_id++;
    UkvNvlsMulticastObject obj{};
    obj.mc_handle = mc_h;
    obj.alloc_bytes = static_cast<size_t>(alloc_bytes);
    g_nvls_objects[obj_id] = std::move(obj);
  }
  return {obj_id, static_cast<int64_t>(mc_fd)};
}

std::tuple<int64_t, int64_t> ukv_nvls_create_multicast_and_add(
    int64_t alloc_bytes, const std::vector<int64_t>& devices) {
  // Single-process helper (unit tests / same-context microbench): create then
  // AddDevice every listed ordinal in this process.
  TORCH_CHECK(!devices.empty(), "devices must be non-empty");
  auto created = ukv_nvls_create_multicast(
      alloc_bytes, static_cast<int64_t>(devices.size()));
  const int64_t obj_id = std::get<0>(created);
  for (int64_t d : devices) {
    ukv_nvls_add_device(obj_id, d);
  }
  return created;
}

void ukv_nvls_add_device(int64_t mc_obj_id, int64_t device) {
  CUmemGenericAllocationHandle mc_h = 0;
  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    auto mc_it = g_nvls_objects.find(mc_obj_id);
    TORCH_CHECK(mc_it != g_nvls_objects.end(), "unknown mc_obj_id ", mc_obj_id);
    mc_h = mc_it->second.mc_handle;
  }
  CHECK_CU(cuInit(0));
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  CHECK_CUDA(cudaFree(nullptr));
  CUdevice dev = 0;
  CHECK_CU(cuDeviceGet(&dev, static_cast<int>(device)));
  CHECK_CU(cuMulticastAddDevice(mc_h, dev));
}

int64_t ukv_nvls_export_fd(int64_t mc_obj_id) {
  CUmemGenericAllocationHandle mc_h = 0;
  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    auto mc_it = g_nvls_objects.find(mc_obj_id);
    TORCH_CHECK(mc_it != g_nvls_objects.end(), "unknown mc_obj_id ", mc_obj_id);
    mc_h = mc_it->second.mc_handle;
  }
  int mc_fd = -1;
  CHECK_CU(cuMemExportToShareableHandle(
      &mc_fd, mc_h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
  return static_cast<int64_t>(mc_fd);
}

int64_t ukv_nvls_import_multicast(int64_t mc_fd, int64_t alloc_bytes,
                                  int64_t device, bool add_device) {
  TORCH_CHECK(mc_fd >= 0 && alloc_bytes > 0, "invalid mc_fd or alloc_bytes");
  CHECK_CU(cuInit(0));
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  CHECK_CUDA(cudaFree(nullptr));

  CUmemGenericAllocationHandle mc_h = 0;
  CHECK_CU(cuMemImportFromShareableHandle(
      &mc_h, reinterpret_cast<void*>(static_cast<uintptr_t>(mc_fd)),
      CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));

  int64_t obj_id = 0;
  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    obj_id = g_next_nvls_id++;
    UkvNvlsMulticastObject obj{};
    obj.mc_handle = mc_h;
    obj.alloc_bytes = static_cast<size_t>(alloc_bytes);
    g_nvls_objects[obj_id] = std::move(obj);
  }
  // Decode members pass add_device=true. The Prefill MPS child re-imports the
  // same MC FD after the parent already AddDevice'd, so it must pass false.
  if (add_device) {
    ukv_nvls_add_device(obj_id, device);
  }
  return obj_id;
}

void ukv_nvls_bind_staging(int64_t mc_obj_id, int64_t staging_ptr) {
  CUmemGenericAllocationHandle mc_h = 0;
  size_t alloc_bytes = 0;
  UkvVmmAllocation vmm{};
  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    auto mc_it = g_nvls_objects.find(mc_obj_id);
    TORCH_CHECK(mc_it != g_nvls_objects.end(), "unknown mc_obj_id ", mc_obj_id);
    auto vmm_it = g_vmm_allocations.find(static_cast<uint64_t>(staging_ptr));
    TORCH_CHECK(vmm_it != g_vmm_allocations.end(),
                "staging_ptr is not a VMM staging allocation");
    mc_h = mc_it->second.mc_handle;
    alloc_bytes = mc_it->second.alloc_bytes;
    vmm = vmm_it->second;
    TORCH_CHECK(vmm.alloc_bytes == alloc_bytes,
                "VMM staging alloc_bytes mismatch: ", vmm.alloc_bytes, " vs ",
                alloc_bytes);
  }
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(vmm.device));
  CHECK_CU(cuMulticastBindMem(mc_h, 0, vmm.phys_handle, 0, alloc_bytes, 0));
  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    auto mc_it = g_nvls_objects.find(mc_obj_id);
    if (mc_it != g_nvls_objects.end()) {
      mc_it->second.bound_devices.push_back(vmm.device);
    }
  }
}

int64_t ukv_nvls_map_multicast(int64_t mc_obj_id, int64_t device) {
  // Map an already-bound multicast object into `device`'s VA space without
  // allocating duplicate scratch memory (caller already bound local VMM mem).
  CUmemGenericAllocationHandle mc_h = 0;
  size_t alloc_bytes = 0;
  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    auto mc_it = g_nvls_objects.find(mc_obj_id);
    TORCH_CHECK(mc_it != g_nvls_objects.end(), "unknown mc_obj_id ", mc_obj_id);
    if (mc_it->second.producer_mc_va != 0 &&
        mc_it->second.producer_device == static_cast<int>(device)) {
      return static_cast<int64_t>(mc_it->second.producer_mc_va);
    }
    mc_h = mc_it->second.mc_handle;
    alloc_bytes = mc_it->second.alloc_bytes;
  }
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  CHECK_CUDA(cudaFree(nullptr));

  CUmemAllocationProp mprop{};
  mprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  mprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  mprop.location.id = static_cast<int>(device);
  mprop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  size_t gran = 0;
  CHECK_CU(cuMemGetAllocationGranularity(&gran, &mprop,
                                         CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  CUdeviceptr mc_va = 0;
  CHECK_CU(cuMemAddressReserve(&mc_va, alloc_bytes, gran, 0, 0));
  CHECK_CU(cuMemMap(mc_va, alloc_bytes, 0, mc_h, 0));
  CUmemAccessDesc acc{};
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc.location.id = static_cast<int>(device);
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CHECK_CU(cuMemSetAccess(mc_va, alloc_bytes, &acc, 1));

  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    auto mc_it = g_nvls_objects.find(mc_obj_id);
    if (mc_it != g_nvls_objects.end()) {
      mc_it->second.producer_mc_va = mc_va;
      mc_it->second.producer_device = static_cast<int>(device);
    }
  }
  return static_cast<int64_t>(mc_va);
}

int64_t ukv_nvls_bind_producer_and_map(int64_t mc_obj_id,
                                       int64_t prefill_device) {
  CUmemGenericAllocationHandle mc_h = 0;
  size_t alloc_bytes = 0;
  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    auto mc_it = g_nvls_objects.find(mc_obj_id);
    TORCH_CHECK(mc_it != g_nvls_objects.end(), "unknown mc_obj_id ", mc_obj_id);
    if (mc_it->second.producer_mc_va != 0 &&
        mc_it->second.producer_device == static_cast<int>(prefill_device)) {
      return static_cast<int64_t>(mc_it->second.producer_mc_va);
    }
    mc_h = mc_it->second.mc_handle;
    alloc_bytes = mc_it->second.alloc_bytes;
  }
  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(prefill_device));
  CHECK_CUDA(cudaFree(nullptr));

  // Hardware requirement on Hopper NVLS: sender GPU must ALSO bind local
  // physical memory to the multicast object (with matching POSIX_FD handle
  // type) so NVSwitch routes writes on the full-speed hardware multicast path
  // instead of a ~43 GB/s fallback path.
  CUmemAllocationProp mprop{};
  mprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  mprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  mprop.location.id = static_cast<int>(prefill_device);
  mprop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  size_t gran = 0;
  CHECK_CU(cuMemGetAllocationGranularity(&gran, &mprop,
                                         CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  CUmemGenericAllocationHandle p_scratch = 0;
  CHECK_CU(cuMemCreate(&p_scratch, alloc_bytes, &mprop, 0));
  CHECK_CU(cuMulticastBindMem(mc_h, 0, p_scratch, 0, alloc_bytes, 0));

  CUdeviceptr mc_va = 0;
  CHECK_CU(cuMemAddressReserve(&mc_va, alloc_bytes, gran, 0, 0));
  CHECK_CU(cuMemMap(mc_va, alloc_bytes, 0, mc_h, 0));
  CUmemAccessDesc acc{};
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc.location.id = static_cast<int>(prefill_device);
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CHECK_CU(cuMemSetAccess(mc_va, alloc_bytes, &acc, 1));

  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    auto mc_it = g_nvls_objects.find(mc_obj_id);
    if (mc_it != g_nvls_objects.end()) {
      mc_it->second.producer_scratch = p_scratch;
      mc_it->second.producer_mc_va = mc_va;
      mc_it->second.producer_device = static_cast<int>(prefill_device);
      mc_it->second.bound_devices.push_back(static_cast<int>(prefill_device));
    }
  }
  return static_cast<int64_t>(mc_va);
}

int64_t ukv_vmm_import_peer_staging(int64_t phys_fd, int64_t alloc_bytes,
                                    int64_t prefill_device) {
  TORCH_CHECK(phys_fd >= 0 && alloc_bytes > 0, "invalid phys_fd or size");
  CHECK_CU(cuInit(0));
  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(prefill_device));
  CHECK_CUDA(cudaFree(nullptr));

  CUmemGenericAllocationHandle phys = 0;
  CHECK_CU(cuMemImportFromShareableHandle(
      &phys, reinterpret_cast<void*>(static_cast<uintptr_t>(phys_fd)),
      CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));

  CUmemAllocationProp mprop{};
  mprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  mprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  mprop.location.id = static_cast<int>(prefill_device);
  size_t gran = 0;
  CHECK_CU(cuMemGetAllocationGranularity(&gran, &mprop,
                                         CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  CUdeviceptr va = 0;
  CHECK_CU(
      cuMemAddressReserve(&va, static_cast<size_t>(alloc_bytes), gran, 0, 0));
  CHECK_CU(cuMemMap(va, static_cast<size_t>(alloc_bytes), 0, phys, 0));
  CUmemAccessDesc acc{};
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc.location.id = static_cast<int>(prefill_device);
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CHECK_CU(cuMemSetAccess(va, static_cast<size_t>(alloc_bytes), &acc, 1));

  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    g_peer_vmm_mappings[static_cast<uint64_t>(va)] =
        UkvPeerVmmMapping{phys, va, static_cast<size_t>(alloc_bytes),
                          static_cast<int>(prefill_device)};
  }
  return static_cast<int64_t>(va);
}

void ukv_vmm_close_peer_staging(int64_t va_ptr) {
  if (va_ptr == 0) return;
  UkvPeerVmmMapping entry{};
  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    auto it = g_peer_vmm_mappings.find(static_cast<uint64_t>(va_ptr));
    if (it == g_peer_vmm_mappings.end()) return;
    entry = it->second;
    g_peer_vmm_mappings.erase(it);
  }
  cuMemUnmap(entry.va, entry.alloc_bytes);
  cuMemAddressFree(entry.va, entry.alloc_bytes);
  cuMemRelease(entry.phys_handle);
}

void ukv_nvls_release_multicast(int64_t mc_obj_id) {
  UkvNvlsMulticastObject obj{};
  {
    std::lock_guard<std::mutex> lock(g_nvls_mutex);
    auto it = g_nvls_objects.find(mc_obj_id);
    if (it == g_nvls_objects.end()) return;
    obj = std::move(it->second);
    g_nvls_objects.erase(it);
  }
  if (obj.producer_mc_va != 0) {
    cuMemUnmap(obj.producer_mc_va, obj.alloc_bytes);
    cuMemAddressFree(obj.producer_mc_va, obj.alloc_bytes);
  }
  for (int d : obj.bound_devices) {
    CUdevice dev = 0;
    if (cuDeviceGet(&dev, d) == CUDA_SUCCESS) {
      cuMulticastUnbind(obj.mc_handle, dev, 0, obj.alloc_bytes);
    }
  }
  if (obj.producer_scratch != 0) {
    cuMemRelease(obj.producer_scratch);
  }
  if (obj.mc_handle != 0) {
    cuMemRelease(obj.mc_handle);
  }
}

// Byte view over a raw device region. The region is owned elsewhere, so the
// view carries no deleter and must not outlive its allocation.
torch::Tensor ukv_view_bytes(int64_t pointer, int64_t num_bytes,
                             int64_t device) {
  TORCH_CHECK(pointer != 0, "pointer must be non-zero");
  TORCH_CHECK(num_bytes > 0, "num_bytes must be positive");
  const auto options =
      torch::TensorOptions()
          .dtype(torch::kUInt8)
          .device(torch::kCUDA, static_cast<c10::DeviceIndex>(device));
  return torch::from_blob(reinterpret_cast<void*>(pointer), {num_bytes},
                          options);
}

int64_t ukv_control_bytes() {
  return static_cast<int64_t>(sizeof(FetchControl));
}

int64_t ukv_request_bytes() {
  return static_cast<int64_t>(sizeof(FetchRequest));
}

int64_t ukv_writeback_descriptor_bytes() {
  return static_cast<int64_t>(sizeof(WritebackDescriptor));
}

int64_t ukv_writeback_entry_bytes() {
  return static_cast<int64_t>(sizeof(WritebackEntry));
}

int64_t ukv_writeback_max_entries() { return UKV_WRITEBACK_MAX_ENTRIES; }

int64_t ukv_max_batch_requests() { return UKV_MAX_BATCH_REQUESTS; }

int64_t ukv_max_miss_pages() { return UKV_MAX_MISS_PAGES; }

int64_t ukv_max_pages_per_request() { return UKV_MAX_PAGES_PER_REQUEST; }

int64_t ukv_bitmap_words_per_request() { return UKV_BITMAP_WORDS_PER_REQUEST; }

int64_t ukv_persistent_ctas() { return UKV_PERSISTENT_CTAS; }

int64_t ukv_candidate_rows_ctas() { return UKV_ROWS_CANDIDATE_CTAS; }

// ---------------------------------------------------------------------------
// Page grouping for the admission worker (Tier 2)
//
// The admission worker needs, per request, the sorted distinct SELECTED pages
// and the sorted distinct MISS pages. It used to compute both by pulling the
// full [num_tokens, topk] page/remote tensors to the host and running the same
// per-request bitmap the GPU already runs for the fetch plan -- 91us of host
// time per layer, and a second implementation of an algorithm whose output the
// compact-slot contract requires to be bit-identical to the first.
//
// These kernels produce both CSRs on the device instead. They are deliberately
// separate from ukv_{mark,count,publish}_miss_pages_kernel above: that path is
// tied to the wire format (it writes FetchRequest and release-stores
// request_ready), whereas this one is decode-local and must also cover the
// selected pages, which never go on the wire.
//
// The inputs mirror group_pages_by_request exactly (page ids already reduced
// from token indices, with negative entries marking "not selected" / "not a
// miss"), so this is a drop-in replacement and the differential test can drive
// both from one set of arguments.
// ---------------------------------------------------------------------------

__global__ void ukv_mark_group_pages_kernel(
    const int32_t* __restrict__ page_ids,          // [num_tokens, width]
    const int32_t* __restrict__ remote_pages,      // [num_tokens, width]
    const bool* __restrict__ is_valid,             // [num_tokens] or null
    const int32_t* __restrict__ token_to_request,  // [num_tokens]
    int num_tokens, int width, int num_requests,
    uint32_t* __restrict__ selected_bitmap,  // [num_requests, words]
    uint32_t* __restrict__ miss_bitmap) {
  const int64_t total = static_cast<int64_t>(num_tokens) * width;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t flat = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (; flat < total; flat += stride) {
    const int row = static_cast<int>(flat / width);
    if (is_valid != nullptr && !is_valid[row]) {
      continue;
    }
    const int32_t request_index = token_to_request[row];
    if (request_index < 0 || request_index >= num_requests) {
      continue;  // host grouping skips these silently; match it
    }
    const int64_t base =
        static_cast<int64_t>(request_index) * UKV_BITMAP_WORDS_PER_REQUEST;
    const int32_t selected = page_ids[flat];
    if (selected >= 0 && selected < UKV_MAX_PAGES_PER_REQUEST) {
      atomicOr(selected_bitmap + base + (selected >> 5), 1u << (selected & 31));
    }
    const int32_t miss = remote_pages[flat];
    if (miss >= 0 && miss < UKV_MAX_PAGES_PER_REQUEST) {
      atomicOr(miss_bitmap + base + (miss >> 5), 1u << (miss & 31));
    }
  }
}

// Count set bits per request, for BOTH bitmaps in one launch.
//
// grid.x = num_requests, grid.y = 2 (0 = selected, 1 = miss): the two bitmaps
// are independent, so folding them into one launch halves the driver overhead
// without changing the work.
__global__ void ukv_count_group_pages_kernel(
    const uint32_t* __restrict__ selected_bitmap,
    const uint32_t* __restrict__ miss_bitmap, int num_requests,
    int32_t* __restrict__ selected_counts, int32_t* __restrict__ miss_counts) {
  const int request_index = blockIdx.x;
  if (request_index >= num_requests) {
    return;
  }
  const bool is_miss = blockIdx.y == 1;
  const uint32_t* words =
      (is_miss ? miss_bitmap : selected_bitmap) +
      static_cast<int64_t>(request_index) * UKV_BITMAP_WORDS_PER_REQUEST;
  int local = 0;
  for (int w = threadIdx.x; w < UKV_BITMAP_WORDS_PER_REQUEST; w += blockDim.x) {
    local += __popc(words[w]);
  }
  __shared__ int s_total;
  if (threadIdx.x == 0) {
    s_total = 0;
  }
  __syncthreads();
  atomicAdd(&s_total, local);
  __syncthreads();
  if (threadIdx.x == 0) {
    (is_miss ? miss_counts : selected_counts)[request_index] = s_total;
  }
}

// Exclusive prefix sum of the counts into offsets, for both bitmaps.
//
// Split out of the emit kernel so that emit can run one block PER REQUEST. The
// scan is inherently serial across requests but tiny (num_requests <= 256), so
// a single warp does it; emit then reads the finished offsets. Fusing the two
// forced emit into a single block, which serialized 32 requests' word scans
// onto one SM and measured 98us per launch versus 1.6us for the count kernel
// doing the same amount of scanning across 32 blocks.
__global__ void ukv_scan_group_offsets_kernel(
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ miss_counts, int num_requests, int max_pages,
    int32_t* __restrict__ selected_offsets, int32_t* __restrict__ miss_offsets,
    int32_t* __restrict__ selected_total, int32_t* __restrict__ miss_total,
    int32_t* __restrict__ overflow = nullptr) {
  if (threadIdx.x != 0) {
    return;
  }
  const bool is_miss = blockIdx.x == 1;
  const int32_t* counts = is_miss ? miss_counts : selected_counts;
  int32_t* offsets = is_miss ? miss_offsets : selected_offsets;
  int32_t running = 0;
  for (int r = 0; r < num_requests; ++r) {
    offsets[r] = running;
    running += counts[r];
  }
  offsets[num_requests] = running;
  // Fail closed: emitting past the buffer would corrupt memory, so publish an
  // empty grouping and let the host fall back to its own path. Zeroing every
  // offset also makes each emit block's range empty, so it writes nothing.
  const bool overflowed = running > max_pages;
  if (overflowed) {
    for (int r = 0; r <= num_requests; ++r) {
      offsets[r] = 0;
    }
    running = 0;
  }
  *(is_miss ? miss_total : selected_total) = running;
  // An empty grouping is also a legal answer, so the packed caller needs the
  // overflow said explicitly to tell the two apart.
  if (overflow != nullptr) {
    overflow[is_miss ? 1 : 0] = overflowed ? 1 : 0;
  }
}

// Emit each request's pages in ascending order, clearing the bitmap on the way
// out so the buffer is reusable without a separate zero-fill (this kernel is
// the bitmap's last reader).
//
// grid.x = num_requests, grid.y = 2 (0 = selected, 1 = miss): one block per
// (request, bitmap), so requests are processed in parallel rather than being
// serialized onto one SM. The original single-block version measured 98us per
// launch; a one-thread-per-block version still cost 56us because 255 of the 256
// threads idled. Both were occupancy problems, not algorithmic ones.
//
// Within a block every thread takes a strided slice of the words. A word's
// output position is the request's base offset plus the number of set bits in
// all LOWER-numbered words, so each thread needs an exclusive prefix sum of
// per-word popcounts. That is computed in two passes over shared memory: a
// per-thread partial sum, then a small serial scan of the 256 partials (done by
// thread 0, 256 adds in registers), after which every thread knows its own
// starting cursor and writes its bits independently.
//
// selected_token_counts, when non-null, is the selected CSR's value array: the
// emit zeroes each slot it fills so ukv_count_selected_tokens_kernel can
// accumulate into it.
__global__ void ukv_emit_group_pages_kernel(
    uint32_t* __restrict__ selected_bitmap, uint32_t* __restrict__ miss_bitmap,
    const int32_t* __restrict__ selected_offsets,
    const int32_t* __restrict__ miss_offsets,
    int32_t* __restrict__ selected_pages, int32_t* __restrict__ miss_pages,
    int num_requests, int32_t* __restrict__ selected_token_counts,
    const uint8_t* __restrict__ flags_src = nullptr,
    uint8_t* __restrict__ flags_dst = nullptr, int flag_len = 0) {
  // Packed callers also want the whole-page flags in the block they copy
  // back; every block takes a strided share of the bytes.
  if (flags_dst != nullptr) {
    const int block = blockIdx.y * gridDim.x + blockIdx.x;
    const int stride = gridDim.x * gridDim.y * blockDim.x;
    for (int i = block * blockDim.x + threadIdx.x; i < flag_len; i += stride) {
      flags_dst[i] = flags_src[i];
    }
  }
  const int request_index = blockIdx.x;
  if (request_index >= num_requests) {
    return;
  }
  const bool is_miss = blockIdx.y == 1;
  uint32_t* words =
      (is_miss ? miss_bitmap : selected_bitmap) +
      static_cast<int64_t>(request_index) * UKV_BITMAP_WORDS_PER_REQUEST;
  const int32_t* offsets = is_miss ? miss_offsets : selected_offsets;
  int32_t* out = is_miss ? miss_pages : selected_pages;
  int32_t* zero_counts = is_miss ? nullptr : selected_token_counts;
  const int32_t base = offsets[request_index];
  const int32_t end = offsets[request_index + 1];

  // Cache this thread's words and their popcounts. Each thread owns a
  // contiguous run of kWordsPerThread words [tid*K, (tid+1)*K) so that all
  // pages of thread t precede all pages of thread t+1, preserving ascending
  // output order when kWordsPerThread > 1 (e.g., 512 words at 16384 pages).
  constexpr int kWordsPerThread = (UKV_BITMAP_WORDS_PER_REQUEST + 255) / 256;
  uint32_t mine[kWordsPerThread];
  int local = 0;
  for (int i = 0; i < kWordsPerThread; ++i) {
    const int w = static_cast<int>(threadIdx.x) * kWordsPerThread + i;
    if (w < UKV_BITMAP_WORDS_PER_REQUEST) {
      mine[i] = words[w];
      words[w] = 0u;
      local += __popc(mine[i]);
    } else {
      mine[i] = 0u;
    }
  }

  // Exclusive scan of the per-thread counts, so each thread learns where its
  // slice starts. blockDim is 256, so one serial pass by thread 0 is cheap and
  // avoids a multi-step tree scan.
  __shared__ int32_t s_counts[256];
  s_counts[threadIdx.x] = local;
  __syncthreads();
  if (threadIdx.x == 0) {
    int32_t running = 0;
    for (unsigned t = 0; t < blockDim.x; ++t) {
      const int32_t c = s_counts[t];
      s_counts[t] = running;
      running += c;
    }
  }
  __syncthreads();

  int32_t cursor = base + s_counts[threadIdx.x];
  for (int i = 0; i < kWordsPerThread; ++i) {
    const int w = static_cast<int>(threadIdx.x) * kWordsPerThread + i;
    if (w >= UKV_BITMAP_WORDS_PER_REQUEST) {
      break;
    }
    uint32_t bits = mine[i];
    while (bits != 0u && cursor < end) {
      const int bit = __ffs(static_cast<int>(bits)) - 1;
      bits &= bits - 1u;
      if (zero_counts != nullptr) {
        zero_counts[cursor] = 0;
      }
      out[cursor++] = w * 32 + bit;
    }
  }
}

// Number of valid top-k slots per selected page, as the value array of the
// selected CSR (runs after emit, which zeroed it). Each slot binary-searches
// its page in the request's ascending range instead of indexing a dense
// [requests, max_pages] counter, which would cost 8 MiB per ring set. Skips
// exactly what the mark kernel skips, so every counted page is in the CSR; an
// overflowed grouping has empty ranges and counts nothing.
__global__ void ukv_count_selected_tokens_kernel(
    const int32_t* __restrict__ page_ids,          // [num_tokens, width]
    const bool* __restrict__ is_valid,             // [num_tokens] or null
    const int32_t* __restrict__ token_to_request,  // [num_tokens]
    int num_tokens, int width, int num_requests,
    const int32_t* __restrict__ selected_offsets,
    const int32_t* __restrict__ selected_pages,
    int32_t* __restrict__ selected_token_counts) {
  const int64_t total = static_cast<int64_t>(num_tokens) * width;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t flat = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (; flat < total; flat += stride) {
    const int row = static_cast<int>(flat / width);
    if (is_valid != nullptr && !is_valid[row]) {
      continue;
    }
    const int32_t request_index = token_to_request[row];
    if (request_index < 0 || request_index >= num_requests) {
      continue;
    }
    const int32_t page = page_ids[flat];
    if (page < 0 || page >= UKV_MAX_PAGES_PER_REQUEST) {
      continue;
    }
    int32_t lo = selected_offsets[request_index];
    int32_t hi = selected_offsets[request_index + 1];
    while (lo < hi) {
      const int32_t mid = lo + (hi - lo) / 2;
      if (selected_pages[mid] < page) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (lo < selected_offsets[request_index + 1] &&
        selected_pages[lo] == page) {
      atomicAdd(selected_token_counts + lo, 1);
    }
  }
}

// ---------------------------------------------------------------------------
// Host: decode-side launchers (§6, §13)
// ---------------------------------------------------------------------------

namespace {

void ukv_check_int32(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kInt32, name,
              " must have dtype int32");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

const bool* ukv_optional_mask(const c10::optional<torch::Tensor>& mask,
                              int num_tokens) {
  if (!mask.has_value()) {
    return nullptr;
  }
  const auto& valid = mask.value();
  TORCH_CHECK(valid.scalar_type() == torch::kBool && valid.is_cuda() &&
                  valid.is_contiguous() && valid.numel() == num_tokens,
              "is_valid must be a contiguous CUDA bool tensor of num_tokens");
  return valid.const_data_ptr<bool>();
}

}  // namespace

// copy_mode 9 row masks by compact position (int64, the plan's device), or
// null for whole-page staging.
const unsigned long long* ukv_optional_row_masks(
    const c10::optional<torch::Tensor>& row_masks, const torch::Tensor& like) {
  if (!row_masks.has_value() || !row_masks->defined()) {
    return nullptr;
  }
  TORCH_CHECK(row_masks->is_cuda() && row_masks->device() == like.device() &&
                  row_masks->scalar_type() == torch::kInt64 &&
                  row_masks->is_contiguous(),
              "row_masks must be a contiguous int64 tensor on the plan's "
              "device");
  return reinterpret_cast<const unsigned long long*>(
      row_masks->const_data_ptr<int64_t>());
}

// Returns ``(request_page_offsets, logical_page_ids, total_pages)``. When
// ``control_ptr``/``request_ptr`` are zero the plan is produced without
// touching the wire, which is what the host-reference tests use.
//
// ``row_masks_out`` (int64, one entry per compact page) selects copy_mode 9:
// each page carries the rows its remote tokens need, written there and onto
// the wire, and the release waits for them. ``full_pages_per_request`` widens
// that many of each request's most-selected pages to whole pages (every page
// when negative) so they can be admitted from staging; ``whole_pages_out``
// (uint8, same length) flags the pages that ended up whole.
// ``max_miss_pages`` (0: the wire maximum) caps the round's pages to the
// staging slots the event owns: past it the round faults instead of letting
// the producer write into another event's slots.
// ``staging_rows_out`` (int32, shaped like ``row_masks_out``) selects
// token-addressed staging: it and the wire receive each page's first token in
// the event's token stream (ukv_emit_staging_rows), and a stream longer than
// ``max_staging_rows`` faults like a page overflow.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
ukv_build_and_publish_plan(
    const torch::Tensor& topk_indices, const torch::Tensor& is_remote,
    const c10::optional<torch::Tensor>& is_valid,
    const torch::Tensor& token_to_request,
    const torch::Tensor& prefill_request_ids, int64_t num_requests,
    int64_t storage_block_size, int64_t fetch_seq, int64_t layer_index,
    int64_t control_ptr, int64_t request_ptr, int64_t slot_wait_iters,
    int64_t debug_ptr, int64_t staging_slot_base,
    const c10::optional<torch::Tensor>& row_masks_out,
    int64_t full_pages_per_request,
    const c10::optional<torch::Tensor>& whole_pages_out,
    int64_t max_miss_pages = 0,
    const c10::optional<torch::Tensor>& staging_rows_out = c10::nullopt,
    int64_t max_staging_rows = 0, bool follower_only = false) {
  TORCH_CHECK(max_miss_pages >= 0, "max_miss_pages must be non-negative");
  const int page_cap = max_miss_pages == 0
                           ? UKV_MAX_MISS_PAGES
                           : static_cast<int>(std::min<int64_t>(
                                 max_miss_pages, UKV_MAX_MISS_PAGES));
  ukv_check_int32(topk_indices, "topk_indices");
  auto* masks_out = const_cast<unsigned long long*>(
      ukv_optional_row_masks(row_masks_out, topk_indices));
  uint8_t* whole_out = nullptr;
  if (masks_out != nullptr) {
    TORCH_CHECK(whole_pages_out.has_value() && whole_pages_out->defined() &&
                    whole_pages_out->is_cuda() &&
                    whole_pages_out->device() == topk_indices.device() &&
                    whole_pages_out->scalar_type() == torch::kUInt8 &&
                    whole_pages_out->is_contiguous() &&
                    whole_pages_out->numel() == row_masks_out->numel(),
                "whole_pages_out must be a contiguous uint8 tensor shaped "
                "like row_masks_out");
    whole_out = whole_pages_out->data_ptr<uint8_t>();
  }
  TORCH_CHECK(masks_out == nullptr ||
                  (storage_block_size > 0 && storage_block_size <= 64),
              "row masks need pages of at most 64 tokens");
  int32_t* rows_out = nullptr;
  if (staging_rows_out.has_value() && staging_rows_out->defined()) {
    TORCH_CHECK(masks_out != nullptr,
                "token-addressed staging needs row masks (copy_mode 9)");
    TORCH_CHECK(staging_rows_out->is_cuda() &&
                    staging_rows_out->device() == topk_indices.device() &&
                    staging_rows_out->scalar_type() == torch::kInt32 &&
                    staging_rows_out->is_contiguous() &&
                    staging_rows_out->numel() == row_masks_out->numel(),
                "staging_rows_out must be a contiguous int32 tensor shaped "
                "like row_masks_out");
    TORCH_CHECK(max_staging_rows > 0,
                "token-addressed staging needs the event's max_staging_rows");
    rows_out = staging_rows_out->data_ptr<int32_t>();
  }
  ukv_check_int32(token_to_request, "token_to_request");
  TORCH_CHECK(topk_indices.dim() == 2, "topk_indices must be 2D");
  TORCH_CHECK(is_remote.sizes() == topk_indices.sizes(),
              "is_remote must match topk_indices");
  TORCH_CHECK(is_remote.scalar_type() == torch::kBool,
              "is_remote must have dtype bool");
  TORCH_CHECK(is_remote.is_contiguous(), "is_remote must be contiguous");
  TORCH_CHECK(num_requests > 0 && num_requests <= UKV_MAX_BATCH_REQUESTS,
              "num_requests must be in (0, ", UKV_MAX_BATCH_REQUESTS, "], got ",
              num_requests);
  TORCH_CHECK(storage_block_size > 0, "storage_block_size must be positive");
  TORCH_CHECK(prefill_request_ids.scalar_type() == torch::kUInt64 ||
                  prefill_request_ids.scalar_type() == torch::kInt64,
              "prefill_request_ids must be a 64-bit integer tensor");
  TORCH_CHECK(prefill_request_ids.is_cuda() &&
                  prefill_request_ids.is_contiguous() &&
                  prefill_request_ids.numel() == num_requests,
              "prefill_request_ids must be a contiguous CUDA tensor of "
              "num_requests entries");

  const int num_tokens = static_cast<int>(topk_indices.size(0));
  const int topk = static_cast<int>(topk_indices.size(1));
  TORCH_CHECK(token_to_request.numel() == num_tokens,
              "token_to_request must have one entry per token row");
  const bool* is_valid_ptr = ukv_optional_mask(is_valid, num_tokens);

  const auto options =
      torch::TensorOptions().dtype(torch::kInt32).device(topk_indices.device());
  // Reused output sets in a small ring, sized once at the maximum batch:
  // keyed-by-num_requests rings made every new batch size allocate, and a
  // caching-allocator cudaMalloc implicitly device-synchronizes — fatal when
  // it happens on the publish thread while a fused graph's flag spin is
  // running (the malloc waits for the spin, the spin waits for the flag).
  // Four fixed sets give every consumer several layers of slack, and the
  // ~2 MiB total is negligible. The kernels only touch the first
  // num_requests rows of each buffer.
  struct PublishBuffers {
    torch::Tensor page_bitmap;
    torch::Tensor request_page_offsets;
    torch::Tensor logical_page_ids;
    torch::Tensor total_pages;
    // copy_mode 9 accumulators, [requests, UKV_MAX_PAGES_PER_REQUEST] each,
    // allocated on first use. The emit kernel clears the masks it emits; the
    // counts are tagged per round instead.
    torch::Tensor row_masks;
    torch::Tensor selected_counts;
  };
  static std::array<PublishBuffers, 4> ring_sets;
  static int ring_cursor = 0;
  // The ring and its round-robin counter are shared mutable state: with the
  // publish path on a background thread, a fallback layer on the main thread
  // could otherwise interleave the cursor update, handing two layers the
  // same buffer set. The guard covers only selection (microseconds); the
  // launches below stay unlocked.
  static std::mutex rings_mutex;
  PublishBuffers* buffers;
  {
    std::lock_guard<std::mutex> rings_lock(rings_mutex);
    if (!ring_sets[0].page_bitmap.defined()) {
      for (auto& set : ring_sets) {
        set.page_bitmap = torch::zeros(
            {UKV_MAX_BATCH_REQUESTS, UKV_BITMAP_WORDS_PER_REQUEST}, options);
        set.request_page_offsets =
            torch::empty({UKV_MAX_BATCH_REQUESTS + 1}, options);
        set.logical_page_ids = torch::empty({UKV_MAX_MISS_PAGES}, options);
        set.total_pages = torch::zeros({1}, options);
      }
    }
    if (masks_out != nullptr && !ring_sets[0].row_masks.defined()) {
      for (auto& set : ring_sets) {
        set.row_masks =
            torch::zeros({UKV_MAX_BATCH_REQUESTS, UKV_MAX_PAGES_PER_REQUEST},
                         options.dtype(torch::kInt64));
      }
    }
    if (masks_out != nullptr && full_pages_per_request > 0 &&
        !ring_sets[0].selected_counts.defined()) {
      for (auto& set : ring_sets) {
        set.selected_counts = torch::zeros(
            {UKV_MAX_BATCH_REQUESTS, UKV_MAX_PAGES_PER_REQUEST}, options);
      }
    }
    buffers = &ring_sets[ring_cursor];
    ring_cursor = (ring_cursor + 1) % 4;
    // No zero_() fills here: ukv_publish_miss_pages_kernel clears the
    // bitmap at the end of each round (it is the bitmap's last reader) and
    // writes total_pages unconditionally, so a reused set is already clean.
  }
  auto& page_bitmap = buffers->page_bitmap;
  auto& request_page_offsets = buffers->request_page_offsets;
  auto& logical_page_ids = buffers->logical_page_ids;
  auto& total_pages = buffers->total_pages;
  auto* masks = masks_out != nullptr
                    ? reinterpret_cast<unsigned long long*>(
                          buffers->row_masks.data_ptr<int64_t>())
                    : nullptr;
  auto* counts = masks != nullptr && full_pages_per_request > 0
                     ? reinterpret_cast<uint32_t*>(
                           buffers->selected_counts.data_ptr<int32_t>())
                     : nullptr;
  const uint32_t count_tag = static_cast<uint32_t>(fetch_seq) & 0xFFFFu;

  auto* control = reinterpret_cast<FetchControl*>(control_ptr);
  auto* request = reinterpret_cast<FetchRequest*>(request_ptr);
  const int publish =
      follower_only ? ((request != nullptr) ? 2 : 0)
                    : ((control != nullptr && request != nullptr) ? 1 : 0);

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t total = static_cast<int64_t>(num_tokens) * topk;
  auto* bitmap = reinterpret_cast<uint32_t*>(page_bitmap.data_ptr<int32_t>());
  if (counts != nullptr && num_tokens > 0) {
    if constexpr (kMarkCountSmemBytes > 48 * 1024) {
      static std::mutex smem_mu;
      static std::vector<int> smem_configured_devices;
      const int dev = topk_indices.get_device();
      {
        std::lock_guard<std::mutex> lock(smem_mu);
        if (std::find(smem_configured_devices.begin(),
                      smem_configured_devices.end(),
                      dev) == smem_configured_devices.end()) {
          CHECK_CUDA(
              cudaFuncSetAttribute(reinterpret_cast<const void*>(
                                       &ukv_mark_miss_pages_counted_kernel),
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(kMarkCountSmemBytes)));
          smem_configured_devices.push_back(dev);
        }
      }
    }
    ukv_mark_miss_pages_counted_kernel<<<num_tokens, kMarkCountThreads,
                                         kMarkCountSmemBytes, stream>>>(
        topk_indices.const_data_ptr<int32_t>(),
        is_remote.const_data_ptr<bool>(), is_valid_ptr,
        token_to_request.const_data_ptr<int32_t>(), topk,
        static_cast<int>(num_requests), static_cast<int>(storage_block_size),
        bitmap, control, masks, counts, count_tag, num_tokens != num_requests);
  } else {
    constexpr int kMarkThreads = 256;
    const int mark_blocks = static_cast<int>(
        std::min<int64_t>(4096, (total + kMarkThreads - 1) / kMarkThreads));
    if (mark_blocks > 0) {
      ukv_mark_miss_pages_kernel<<<mark_blocks, kMarkThreads, 0, stream>>>(
          topk_indices.const_data_ptr<int32_t>(),
          is_remote.const_data_ptr<bool>(), is_valid_ptr,
          token_to_request.const_data_ptr<int32_t>(), num_tokens, topk,
          static_cast<int>(num_requests), static_cast<int>(storage_block_size),
          bitmap, control, masks);
    }
  }
  ukv_publish_miss_pages_kernel<<<1, kPublishThreads, 0, stream>>>(
      reinterpret_cast<uint32_t*>(page_bitmap.data_ptr<int32_t>()),
      reinterpret_cast<const uint64_t*>(prefill_request_ids.const_data_ptr()),
      static_cast<int>(num_requests), static_cast<uint32_t>(fetch_seq),
      static_cast<uint32_t>(layer_index),
      static_cast<uint32_t>(staging_slot_base), request, control,
      request_page_offsets.data_ptr<int32_t>(),
      logical_page_ids.data_ptr<int32_t>(), total_pages.data_ptr<int32_t>(),
      page_cap, static_cast<int>(slot_wait_iters), publish,
      reinterpret_cast<uint64_t*>(debug_ptr),
      UkvMaskEmit{
          masks, counts, count_tag, static_cast<int>(full_pages_per_request),
          masks_out, whole_out, masks != nullptr ? row_masks_out->numel() : 0,
          ukv_full_row_mask(static_cast<int>(storage_block_size)), rows_out,
          static_cast<int>(storage_block_size), max_staging_rows});
  CHECK_CUDA(cudaGetLastError());
  // Return the offsets narrowed to this batch's length (a zero-copy view):
  // the ring buffer is fixed at UKV_MAX_BATCH_REQUESTS+1, but callers and
  // the wire format expect exactly num_requests+1 entries.
  return {request_page_offsets.narrow(0, 0, num_requests + 1), logical_page_ids,
          total_pages};
}

// Device buffers for the grouping, shared by the pybind and C-linkage entry
// points. Same rationale as the publish path's ring: a caching-allocator
// cudaMalloc implicitly device-synchronizes, which must never happen while a
// fetch's completion spin is in flight. Fixed sets sized at the maximum batch,
// taken round-robin so consecutive layers never share buffers still being read
// by the worker's D2H.
struct GroupBuffers {
  torch::Tensor selected_bitmap;
  torch::Tensor miss_bitmap;
  torch::Tensor selected_counts;
  torch::Tensor miss_counts;
  torch::Tensor selected_offsets;
  torch::Tensor miss_offsets;
  torch::Tensor selected_pages;
  torch::Tensor miss_pages;
  torch::Tensor selected_total;
  torch::Tensor miss_total;
  // Value array of the selected CSR: top-k slots per selected page.
  torch::Tensor selected_token_counts;
  // Both CSRs, the token counts and the whole-page flags in the caller's host
  // layout (see ukv_group_pages_packed_on_device_c), for a single D2H.
  torch::Tensor packed;
};

// Worst case of that layout: overflow words, two offset arrays, three page
// arrays, and one flag byte per page.
constexpr int64_t kGroupPackedInts = 2 + 2 * (UKV_MAX_BATCH_REQUESTS + 1) +
                                     3 * int64_t{UKV_MAX_MISS_PAGES} +
                                     (UKV_MAX_MISS_PAGES + 3) / 4;

// Where one grouping writes its results; defaults to the ring set's buffers.
struct GroupOutputs {
  int32_t* selected_offsets = nullptr;
  int32_t* miss_offsets = nullptr;
  int32_t* selected_pages = nullptr;
  int32_t* miss_pages = nullptr;
  int32_t* token_counts = nullptr;
  int max_pages = UKV_MAX_MISS_PAGES;
  int32_t* overflow = nullptr;
  const uint8_t* flags_src = nullptr;
  uint8_t* flags_dst = nullptr;
  int flag_len = 0;
};

GroupBuffers* ukv_take_group_buffers(const torch::TensorOptions& options) {
  static std::array<GroupBuffers, 4> ring_sets;
  static int ring_cursor = 0;
  // The cursor is shared mutable state: the worker thread and a main-thread
  // caller could otherwise interleave and be handed the same set.
  static std::mutex rings_mutex;
  std::lock_guard<std::mutex> lock(rings_mutex);
  if (!ring_sets[0].selected_bitmap.defined()) {
    for (auto& set : ring_sets) {
      // The bitmaps start zeroed and the emit kernel restores that on the way
      // out, so no per-call fill is needed.
      set.selected_bitmap = torch::zeros(
          {UKV_MAX_BATCH_REQUESTS, UKV_BITMAP_WORDS_PER_REQUEST}, options);
      set.miss_bitmap = torch::zeros(
          {UKV_MAX_BATCH_REQUESTS, UKV_BITMAP_WORDS_PER_REQUEST}, options);
      set.selected_counts = torch::empty({UKV_MAX_BATCH_REQUESTS}, options);
      set.miss_counts = torch::empty({UKV_MAX_BATCH_REQUESTS}, options);
      set.selected_offsets =
          torch::empty({UKV_MAX_BATCH_REQUESTS + 1}, options);
      set.miss_offsets = torch::empty({UKV_MAX_BATCH_REQUESTS + 1}, options);
      set.selected_pages = torch::empty({UKV_MAX_MISS_PAGES}, options);
      set.miss_pages = torch::empty({UKV_MAX_MISS_PAGES}, options);
      set.selected_total = torch::zeros({1}, options);
      set.miss_total = torch::zeros({1}, options);
      set.selected_token_counts = torch::empty({UKV_MAX_MISS_PAGES}, options);
      set.packed = torch::empty({kGroupPackedInts}, options);
    }
  }
  GroupBuffers* buffers = &ring_sets[ring_cursor];
  ring_cursor = (ring_cursor + 1) % 4;
  return buffers;
}

void ukv_launch_group_pages(const int32_t* page_ids,
                            const int32_t* remote_pages, const bool* is_valid,
                            const int32_t* token_to_request, int num_tokens,
                            int width, int num_requests, GroupBuffers* buffers,
                            cudaStream_t stream, bool with_counts = false,
                            const GroupOutputs* outputs = nullptr) {
  auto* selected_bmp =
      reinterpret_cast<uint32_t*>(buffers->selected_bitmap.data_ptr<int32_t>());
  auto* miss_bmp =
      reinterpret_cast<uint32_t*>(buffers->miss_bitmap.data_ptr<int32_t>());
  GroupOutputs out;
  if (outputs != nullptr) {
    out = *outputs;
  } else {
    out.selected_offsets = buffers->selected_offsets.data_ptr<int32_t>();
    out.miss_offsets = buffers->miss_offsets.data_ptr<int32_t>();
    out.selected_pages = buffers->selected_pages.data_ptr<int32_t>();
    out.miss_pages = buffers->miss_pages.data_ptr<int32_t>();
    out.token_counts = buffers->selected_token_counts.data_ptr<int32_t>();
  }
  const int64_t total = static_cast<int64_t>(num_tokens) * width;
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>(
      std::min<int64_t>(4096, (total + kThreads - 1) / kThreads));
  if (blocks > 0) {
    ukv_mark_group_pages_kernel<<<blocks, kThreads, 0, stream>>>(
        page_ids, remote_pages, is_valid, token_to_request, num_tokens, width,
        num_requests, selected_bmp, miss_bmp);
  }
  // Three launches, not five: each kernel handles both bitmaps via grid.y, so
  // the driver overhead is paid once per stage instead of once per stage per
  // bitmap.
  const dim3 both(static_cast<unsigned>(num_requests), 2);
  ukv_count_group_pages_kernel<<<both, kThreads, 0, stream>>>(
      selected_bmp, miss_bmp, num_requests,
      buffers->selected_counts.data_ptr<int32_t>(),
      buffers->miss_counts.data_ptr<int32_t>());
  ukv_scan_group_offsets_kernel<<<2, 32, 0, stream>>>(
      buffers->selected_counts.const_data_ptr<int32_t>(),
      buffers->miss_counts.const_data_ptr<int32_t>(), num_requests,
      out.max_pages, out.selected_offsets, out.miss_offsets,
      buffers->selected_total.data_ptr<int32_t>(),
      buffers->miss_total.data_ptr<int32_t>(), out.overflow);
  int32_t* token_counts = with_counts ? out.token_counts : nullptr;
  ukv_emit_group_pages_kernel<<<both, kThreads, 0, stream>>>(
      selected_bmp, miss_bmp, out.selected_offsets, out.miss_offsets,
      out.selected_pages, out.miss_pages, num_requests, token_counts,
      out.flags_src, out.flags_dst, out.flag_len);
  if (with_counts && blocks > 0) {
    ukv_count_selected_tokens_kernel<<<blocks, kThreads, 0, stream>>>(
        page_ids, is_valid, token_to_request, num_tokens, width, num_requests,
        out.selected_offsets, out.selected_pages, token_counts);
  }
}

// Group both selected and miss pages per request, entirely on the device.
//
// Returns (selected_offsets, selected_pages, miss_offsets, miss_pages) as
// int32 CUDA tensors in CSR form: request r owns
// pages[offsets[r]:offsets[r+1]], ascending and distinct. The admission worker
// copies these to the host instead of the full [num_tokens, width] page
// tensors, which is both less data and removes the host-side bitmap pass. An
// overflow past the page buffer publishes an empty grouping for every request
// (offsets all zero) so the caller can fail closed rather than read past the
// allocation.
GroupBuffers* ukv_group_pages_checked(
    const torch::Tensor& page_ids, const torch::Tensor& remote_pages,
    const c10::optional<torch::Tensor>& is_valid,
    const torch::Tensor& token_to_request, int64_t num_requests,
    bool with_counts);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
ukv_group_pages_on_device(const torch::Tensor& page_ids,
                          const torch::Tensor& remote_pages,
                          const c10::optional<torch::Tensor>& is_valid,
                          const torch::Tensor& token_to_request,
                          int64_t num_requests) {
  GroupBuffers* buffers = ukv_group_pages_checked(
      page_ids, remote_pages, is_valid, token_to_request, num_requests,
      /*with_counts=*/false);
  // Offsets narrowed to this batch (zero-copy views); the page buffers stay
  // full-length because their used extent is only known on the device.
  return {buffers->selected_offsets.narrow(0, 0, num_requests + 1),
          buffers->selected_pages,
          buffers->miss_offsets.narrow(0, 0, num_requests + 1),
          buffers->miss_pages};
}

// Same as ukv_group_pages_on_device plus the selected CSR's value array:
// returns (selected_offsets, selected_pages, selected_token_counts,
// miss_offsets, miss_pages).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor>
ukv_group_pages_with_counts_on_device(
    const torch::Tensor& page_ids, const torch::Tensor& remote_pages,
    const c10::optional<torch::Tensor>& is_valid,
    const torch::Tensor& token_to_request, int64_t num_requests) {
  GroupBuffers* buffers = ukv_group_pages_checked(
      page_ids, remote_pages, is_valid, token_to_request, num_requests,
      /*with_counts=*/true);
  return {buffers->selected_offsets.narrow(0, 0, num_requests + 1),
          buffers->selected_pages, buffers->selected_token_counts,
          buffers->miss_offsets.narrow(0, 0, num_requests + 1),
          buffers->miss_pages};
}

GroupBuffers* ukv_group_pages_checked(
    const torch::Tensor& page_ids, const torch::Tensor& remote_pages,
    const c10::optional<torch::Tensor>& is_valid,
    const torch::Tensor& token_to_request, int64_t num_requests,
    bool with_counts) {
  ukv_check_int32(page_ids, "page_ids");
  ukv_check_int32(remote_pages, "remote_pages");
  ukv_check_int32(token_to_request, "token_to_request");
  TORCH_CHECK(page_ids.sizes() == remote_pages.sizes(),
              "page_ids and remote_pages must have the same shape");
  TORCH_CHECK(num_requests > 0 && num_requests <= UKV_MAX_BATCH_REQUESTS,
              "num_requests must be in (0, ", UKV_MAX_BATCH_REQUESTS, "], got ",
              num_requests);
  const int num_tokens = static_cast<int>(token_to_request.numel());
  const int64_t total = page_ids.numel();
  TORCH_CHECK(num_tokens == 0 || total % num_tokens == 0,
              "page tensors must be a whole number of per-token rows");
  const int width = num_tokens > 0 ? static_cast<int>(total / num_tokens) : 0;
  const bool* is_valid_ptr = ukv_optional_mask(is_valid, num_tokens);

  const auto options =
      torch::TensorOptions().dtype(torch::kInt32).device(page_ids.device());
  GroupBuffers* buffers = ukv_take_group_buffers(options);

  ukv_launch_group_pages(page_ids.const_data_ptr<int32_t>(),
                         remote_pages.const_data_ptr<int32_t>(), is_valid_ptr,
                         token_to_request.const_data_ptr<int32_t>(), num_tokens,
                         width, static_cast<int>(num_requests), buffers,
                         at::cuda::getCurrentCUDAStream(), with_counts);
  CHECK_CUDA(cudaGetLastError());
  return buffers;
}

// C-linkage twin for the admission extension, which is a separate .so and
// cannot link this one (same arrangement as the fetch-landed waiter).
//
// Raw pointers rather than at::Tensor: the two .so files are built separately,
// so passing an ATen object across would couple them to an identical ATen ABI
// for no benefit. The caller supplies its own stream, because the worker runs
// the grouping on its private stream and must not be ordered by whatever the
// main thread's current stream happens to be.
//
// The out_* pointers receive DEVICE addresses into this module's buffer ring;
// they stay valid until the ring wraps (4 deep, i.e. 4 more calls), which is
// far more slack than the one task in flight per staging partition. Returns 0
// on success, non-zero on a rejected argument.
extern "C" int ukv_group_pages_on_device_c(
    const int32_t* page_ids, const int32_t* remote_pages, const bool* is_valid,
    const int32_t* token_to_request, int num_tokens, int width,
    int num_requests, int device_index, int64_t stream_ptr,
    const int32_t** out_selected_offsets, const int32_t** out_selected_pages,
    const int32_t** out_miss_offsets, const int32_t** out_miss_pages) {
  if (num_requests <= 0 || num_requests > UKV_MAX_BATCH_REQUESTS ||
      page_ids == nullptr || remote_pages == nullptr ||
      token_to_request == nullptr) {
    return 1;
  }
  const auto options = torch::TensorOptions()
                           .dtype(torch::kInt32)
                           .device(torch::kCUDA, device_index);
  GroupBuffers* buffers = ukv_take_group_buffers(options);
  ukv_launch_group_pages(page_ids, remote_pages, is_valid, token_to_request,
                         num_tokens, width, num_requests, buffers,
                         reinterpret_cast<cudaStream_t>(stream_ptr));
  if (cudaGetLastError() != cudaSuccess) {
    return 2;
  }
  *out_selected_offsets = buffers->selected_offsets.const_data_ptr<int32_t>();
  *out_selected_pages = buffers->selected_pages.const_data_ptr<int32_t>();
  *out_miss_offsets = buffers->miss_offsets.const_data_ptr<int32_t>();
  *out_miss_pages = buffers->miss_pages.const_data_ptr<int32_t>();
  return 0;
}

int64_t ukv_group_pages_waiter_address() {
  return reinterpret_cast<int64_t>(&ukv_group_pages_on_device_c);
}

// ukv_group_pages_on_device_c plus the selected CSR's value array (top-k slots
// per selected page), for planners that score pages by token count. A
// separate symbol so an older admission build keeps the original ABI.
extern "C" int ukv_group_pages_with_counts_on_device_c(
    const int32_t* page_ids, const int32_t* remote_pages, const bool* is_valid,
    const int32_t* token_to_request, int num_tokens, int width,
    int num_requests, int device_index, int64_t stream_ptr,
    const int32_t** out_selected_offsets, const int32_t** out_selected_pages,
    const int32_t** out_selected_token_counts, const int32_t** out_miss_offsets,
    const int32_t** out_miss_pages) {
  if (num_requests <= 0 || num_requests > UKV_MAX_BATCH_REQUESTS ||
      page_ids == nullptr || remote_pages == nullptr ||
      token_to_request == nullptr) {
    return 1;
  }
  const auto options = torch::TensorOptions()
                           .dtype(torch::kInt32)
                           .device(torch::kCUDA, device_index);
  GroupBuffers* buffers = ukv_take_group_buffers(options);
  ukv_launch_group_pages(page_ids, remote_pages, is_valid, token_to_request,
                         num_tokens, width, num_requests, buffers,
                         reinterpret_cast<cudaStream_t>(stream_ptr),
                         /*with_counts=*/true);
  if (cudaGetLastError() != cudaSuccess) {
    return 2;
  }
  *out_selected_offsets = buffers->selected_offsets.const_data_ptr<int32_t>();
  *out_selected_pages = buffers->selected_pages.const_data_ptr<int32_t>();
  *out_selected_token_counts =
      buffers->selected_token_counts.const_data_ptr<int32_t>();
  *out_miss_offsets = buffers->miss_offsets.const_data_ptr<int32_t>();
  *out_miss_pages = buffers->miss_pages.const_data_ptr<int32_t>();
  return 0;
}

int64_t ukv_group_pages_counts_waiter_address() {
  return reinterpret_cast<int64_t>(&ukv_group_pages_with_counts_on_device_c);
}

// The admission worker's grouping, landing in ONE device block laid out
// exactly like its pinned host block, so it is copied back with a single D2H
// instead of one per array: each driver call the worker issues contends with
// the model thread's launches. Layout, in int32 words:
//   [0] selected overflow, [1] miss overflow (1 = fell back to empty CSR)
//   selected offsets (num_requests + 1), miss offsets (num_requests + 1)
//   selected pages (pages_cap), miss pages (pages_cap)
//   selected token counts (pages_cap, only with with_counts)
//   flag_len whole-page flag bytes copied from `flags`
// `pages_cap` bounds both CSRs (the scan fails closed past it) and must fit
// the preallocated block; returns non-zero on a rejected argument, in which
// case nothing was launched and the caller keeps its per-array path.
extern "C" int ukv_group_pages_packed_on_device_c(
    const int32_t* page_ids, const int32_t* remote_pages, const bool* is_valid,
    const int32_t* token_to_request, int num_tokens, int width,
    int num_requests, int device_index, int64_t stream_ptr, int with_counts,
    const uint8_t* flags, int flag_len, int pages_cap,
    const int32_t** out_packed) {
  if (num_requests <= 0 || num_requests > UKV_MAX_BATCH_REQUESTS ||
      page_ids == nullptr || remote_pages == nullptr ||
      token_to_request == nullptr || pages_cap <= 0 ||
      pages_cap > UKV_MAX_MISS_PAGES || flag_len < 0 || flag_len > pages_cap ||
      (flag_len > 0 && flags == nullptr)) {
    return 1;
  }
  const auto options = torch::TensorOptions()
                           .dtype(torch::kInt32)
                           .device(torch::kCUDA, device_index);
  GroupBuffers* buffers = ukv_take_group_buffers(options);
  int32_t* packed = buffers->packed.data_ptr<int32_t>();
  const int64_t offs_len = num_requests + 1;
  GroupOutputs out;
  out.overflow = packed;
  out.selected_offsets = packed + 2;
  out.miss_offsets = out.selected_offsets + offs_len;
  out.selected_pages = out.miss_offsets + offs_len;
  out.miss_pages = out.selected_pages + pages_cap;
  out.token_counts = with_counts ? out.miss_pages + pages_cap : nullptr;
  out.max_pages = pages_cap;
  out.flags_src = flags;
  out.flags_dst = reinterpret_cast<uint8_t*>(out.miss_pages + pages_cap +
                                             (with_counts ? pages_cap : 0));
  out.flag_len = flag_len;
  ukv_launch_group_pages(page_ids, remote_pages, is_valid, token_to_request,
                         num_tokens, width, num_requests, buffers,
                         reinterpret_cast<cudaStream_t>(stream_ptr),
                         with_counts != 0, &out);
  if (cudaGetLastError() != cudaSuccess) {
    return 2;
  }
  *out_packed = packed;
  return 0;
}

int64_t ukv_group_pages_packed_waiter_address() {
  return reinterpret_cast<int64_t>(&ukv_group_pages_packed_on_device_c);
}

// Token-addressed staging rows by compact position (int32, the plan's
// device), or null for page-addressed staging.
const int32_t* ukv_optional_staging_rows(
    const c10::optional<torch::Tensor>& staging_rows,
    const c10::optional<torch::Tensor>& row_masks, const torch::Tensor& like) {
  if (!staging_rows.has_value() || !staging_rows->defined()) {
    return nullptr;
  }
  TORCH_CHECK(row_masks.has_value() && row_masks->defined(),
              "staging_rows need the plan's row_masks");
  TORCH_CHECK(staging_rows->is_cuda() &&
                  staging_rows->device() == like.device() &&
                  staging_rows->scalar_type() == torch::kInt32 &&
                  staging_rows->is_contiguous(),
              "staging_rows must be a contiguous int32 tensor on the plan's "
              "device");
  return staging_rows->const_data_ptr<int32_t>();
}

std::tuple<torch::Tensor, torch::Tensor> ukv_map_staging_token_indices(
    const torch::Tensor& topk_indices, const torch::Tensor& is_remote,
    const c10::optional<torch::Tensor>& is_valid,
    const torch::Tensor& token_to_request,
    const torch::Tensor& request_page_offsets,
    const torch::Tensor& logical_page_ids, int64_t storage_block_size,
    int64_t control_ptr, int64_t staging_slot_base,
    const c10::optional<torch::Tensor>& row_masks,
    const c10::optional<torch::Tensor>& staging_rows) {
  ukv_check_int32(topk_indices, "topk_indices");
  ukv_check_int32(token_to_request, "token_to_request");
  ukv_check_int32(request_page_offsets, "request_page_offsets");
  ukv_check_int32(logical_page_ids, "logical_page_ids");
  TORCH_CHECK(topk_indices.dim() == 2, "topk_indices must be 2D");
  TORCH_CHECK(is_remote.sizes() == topk_indices.sizes(),
              "is_remote must match topk_indices");
  TORCH_CHECK(
      is_remote.scalar_type() == torch::kBool && is_remote.is_contiguous(),
      "is_remote must be a contiguous bool tensor");
  TORCH_CHECK(storage_block_size > 0, "storage_block_size must be positive");

  const int num_tokens = static_cast<int>(topk_indices.size(0));
  const int topk = static_cast<int>(topk_indices.size(1));
  const bool* is_valid_ptr = ukv_optional_mask(is_valid, num_tokens);

  const auto options =
      torch::TensorOptions().dtype(torch::kInt32).device(topk_indices.device());
  auto staging_token_indices = torch::empty({num_tokens, topk}, options);
  auto staging_token_counts = torch::zeros({num_tokens}, options);
  if (num_tokens == 0) {
    return {staging_token_indices, staging_token_counts};
  }

  ukv_launch_map_staging_token_indices(
      topk_indices.const_data_ptr<int32_t>(), is_remote.const_data_ptr<bool>(),
      is_valid_ptr, token_to_request.const_data_ptr<int32_t>(),
      request_page_offsets.const_data_ptr<int32_t>(),
      logical_page_ids.const_data_ptr<int32_t>(), num_tokens, topk,
      static_cast<int>(storage_block_size),
      static_cast<int32_t>(staging_slot_base),
      staging_token_indices.data_ptr<int32_t>(),
      staging_token_counts.data_ptr<int32_t>(),
      reinterpret_cast<FetchControl*>(control_ptr),
      at::cuda::getCurrentCUDAStream(),
      ukv_optional_row_masks(row_masks, topk_indices),
      ukv_optional_staging_rows(staging_rows, row_masks, topk_indices));
  CHECK_CUDA(cudaGetLastError());
  return {staging_token_indices, staging_token_counts};
}

// Out-buffer variant: the kernel writes every element of both outputs (kept
// entries, UNSELECTED_SLOT fill, and one count per row), so persistent
// caller-owned buffers need no zeroing and their addresses stay stable for
// captured segments.
void ukv_map_staging_token_indices_out(
    const torch::Tensor& topk_indices, const torch::Tensor& is_remote,
    const c10::optional<torch::Tensor>& is_valid,
    const torch::Tensor& token_to_request,
    const torch::Tensor& request_page_offsets,
    const torch::Tensor& logical_page_ids, int64_t storage_block_size,
    int64_t control_ptr, int64_t staging_slot_base,
    const torch::Tensor& staging_token_indices,
    const torch::Tensor& staging_token_counts,
    const c10::optional<torch::Tensor>& row_masks,
    const c10::optional<torch::Tensor>& staging_rows) {
  ukv_check_int32(topk_indices, "topk_indices");
  ukv_check_int32(token_to_request, "token_to_request");
  ukv_check_int32(request_page_offsets, "request_page_offsets");
  ukv_check_int32(logical_page_ids, "logical_page_ids");
  TORCH_CHECK(topk_indices.dim() == 2, "topk_indices must be 2D");
  TORCH_CHECK(is_remote.sizes() == topk_indices.sizes(),
              "is_remote must match topk_indices");
  TORCH_CHECK(
      is_remote.scalar_type() == torch::kBool && is_remote.is_contiguous(),
      "is_remote must be a contiguous bool tensor");
  TORCH_CHECK(storage_block_size > 0, "storage_block_size must be positive");

  const int num_tokens = static_cast<int>(topk_indices.size(0));
  const int topk = static_cast<int>(topk_indices.size(1));
  TORCH_CHECK(staging_token_indices.dim() == 2 &&
                  staging_token_indices.size(0) == num_tokens &&
                  staging_token_indices.size(1) == topk &&
                  staging_token_indices.scalar_type() == torch::kInt32 &&
                  staging_token_indices.is_contiguous(),
              "staging_token_indices must be a contiguous int32 tensor of "
              "topk_indices shape");
  TORCH_CHECK(staging_token_counts.dim() == 1 &&
                  staging_token_counts.size(0) == num_tokens &&
                  staging_token_counts.scalar_type() == torch::kInt32 &&
                  staging_token_counts.is_contiguous(),
              "staging_token_counts must be a contiguous int32 tensor with "
              "one entry per token");
  if (num_tokens == 0) {
    return;
  }
  const bool* is_valid_ptr = ukv_optional_mask(is_valid, num_tokens);

  ukv_launch_map_staging_token_indices(
      topk_indices.const_data_ptr<int32_t>(), is_remote.const_data_ptr<bool>(),
      is_valid_ptr, token_to_request.const_data_ptr<int32_t>(),
      request_page_offsets.const_data_ptr<int32_t>(),
      logical_page_ids.const_data_ptr<int32_t>(), num_tokens, topk,
      static_cast<int>(storage_block_size),
      static_cast<int32_t>(staging_slot_base),
      staging_token_indices.data_ptr<int32_t>(),
      staging_token_counts.data_ptr<int32_t>(),
      reinterpret_cast<FetchControl*>(control_ptr),
      at::cuda::getCurrentCUDAStream(),
      ukv_optional_row_masks(row_masks, topk_indices),
      ukv_optional_staging_rows(staging_rows, row_masks, topk_indices));
  CHECK_CUDA(cudaGetLastError());
}

// Publish + map of a detect_mark round (ukv_publish_and_map_kernel): fills
// ``offsets_out``/``page_ids_out``/``total_out``, the row masks and the
// staging token indices exactly as build_and_publish_plan followed by
// map_staging_token_indices_out, publishing when control_ptr and request_ptr
// are set. The round's accumulators are left clean for the workspace's next
// round.
int32_t* ukv_get_stage_scratch(int dev);

void ukv_publish_and_map(
    const torch::Tensor& bitmap,
    const c10::optional<torch::Tensor>& row_mask_acc,
    const c10::optional<torch::Tensor>& selected_counts,
    const torch::Tensor& sync, int64_t page_stride,
    const torch::Tensor& offsets_out, const torch::Tensor& page_ids_out,
    const torch::Tensor& total_out,
    const c10::optional<torch::Tensor>& row_masks_out,
    int64_t full_pages_per_request,
    const c10::optional<torch::Tensor>& whole_pages_out,
    const torch::Tensor& prefill_request_ids, int64_t num_requests,
    int64_t fetch_seq, int64_t layer_index, int64_t staging_slot_base,
    int64_t control_ptr, int64_t request_ptr, int64_t slot_wait_iters,
    int64_t debug_ptr, int64_t max_miss_pages,
    const torch::Tensor& topk_indices, const torch::Tensor& is_remote,
    const c10::optional<torch::Tensor>& is_valid,
    const torch::Tensor& token_to_request, int64_t storage_block_size,
    const torch::Tensor& staging_token_indices,
    const torch::Tensor& staging_token_counts,
    const c10::optional<torch::Tensor>& selected,
    const c10::optional<torch::Tensor>& packed, int64_t packed_pages_cap,
    int64_t packed_flag_len, bool packed_counts,
    const c10::optional<torch::Tensor>& staging_rows_out = c10::nullopt,
    int64_t max_staging_rows = 0,
    const c10::optional<torch::Tensor>& req_producer_slots = c10::nullopt,
    const std::vector<int64_t>& multi_control_ptrs = {},
    const std::vector<int64_t>& multi_request_ptrs = {},
    const std::vector<int64_t>& multi_fetch_seqs = {}, int64_t active_words = 0,
    bool follower_only = false) {
  TORCH_CHECK(num_requests > 0 && num_requests <= UKV_MAX_BATCH_REQUESTS,
              "num_requests must be in (0, ", UKV_MAX_BATCH_REQUESTS, "]");
  const bool token_rows = staging_rows_out.has_value();
  const int64_t max_stride = token_rows
                                 ? int64_t{UKV_MAX_PAGES_PER_REQUEST}
                                 : std::min<int64_t>(UKV_MAX_PAGES_PER_REQUEST,
                                                     kFusedPublishThreads * 32);
  TORCH_CHECK(
      page_stride >= 32 && page_stride % 32 == 0 && page_stride <= max_stride,
      "page_stride must be a multiple of 32 in [32, ", max_stride, "]");
  TORCH_CHECK(max_miss_pages >= 0, "max_miss_pages must be non-negative");
  TORCH_CHECK(storage_block_size > 0, "storage_block_size must be positive");
  for (const auto& [tensor, numel, name] :
       {std::tuple<const torch::Tensor&, int64_t, const char*>{
            bitmap, num_requests * page_stride / 32, "bitmap"},
        {sync, 1, "sync"},
        {offsets_out, num_requests + 1, "offsets_out"},
        {page_ids_out, 1, "page_ids_out"},
        {total_out, 1, "total_out"}}) {
    ukv_check_int32(tensor, name);
    TORCH_CHECK(tensor.numel() >= numel, name, " needs at least ", numel,
                " entries");
  }
  auto* masks_out = const_cast<unsigned long long*>(
      ukv_optional_row_masks(row_masks_out, topk_indices));
  uint8_t* whole_out = nullptr;
  unsigned long long* acc = nullptr;
  uint32_t* counts = nullptr;
  if (masks_out != nullptr) {
    TORCH_CHECK(storage_block_size <= 64,
                "row masks need pages of at most 64 tokens");
    TORCH_CHECK(whole_pages_out.has_value() && whole_pages_out->is_cuda() &&
                    whole_pages_out->scalar_type() == torch::kUInt8 &&
                    whole_pages_out->is_contiguous() &&
                    whole_pages_out->numel() == row_masks_out->numel(),
                "whole_pages_out must be a contiguous uint8 tensor shaped "
                "like row_masks_out");
    TORCH_CHECK(row_mask_acc.has_value() && row_mask_acc->is_cuda() &&
                    row_mask_acc->scalar_type() == torch::kInt64 &&
                    row_mask_acc->is_contiguous() &&
                    row_mask_acc->numel() >= num_requests * page_stride,
                "row_mask_acc must be the round's int64 [requests, "
                "page_stride] accumulator");
    whole_out = whole_pages_out->data_ptr<uint8_t>();
    acc = reinterpret_cast<unsigned long long*>(
        row_mask_acc->data_ptr<int64_t>());
  }
  int32_t* rows_out_ptr = nullptr;
  if (token_rows) {
    TORCH_CHECK(masks_out != nullptr,
                "staging_rows_out requires row_masks_out");
    ukv_check_int32(*staging_rows_out, "staging_rows_out");
    TORCH_CHECK(staging_rows_out->numel() == row_masks_out->numel(),
                "staging_rows_out must be shaped like row_masks_out");
    TORCH_CHECK(max_staging_rows > 0, "max_staging_rows must be positive");
    rows_out_ptr = staging_rows_out->data_ptr<int32_t>();
  }
  if (selected_counts.has_value()) {
    ukv_check_int32(*selected_counts, "selected_counts");
    TORCH_CHECK(selected_counts->numel() >= num_requests * page_stride,
                "selected_counts must cover [requests, page_stride]");
    counts = reinterpret_cast<uint32_t*>(selected_counts->data_ptr<int32_t>());
  }
  uint32_t* selected_bits = nullptr;
  int32_t* packed_ptr = nullptr;
  if (packed.has_value()) {
    TORCH_CHECK(selected.has_value(),
                "a packed grouping needs the selected "
                "bitmap");
    ukv_check_int32(*selected, "selected");
    TORCH_CHECK(selected->numel() >= num_requests * page_stride / 32,
                "selected must cover [requests, page_stride / 32]");
    TORCH_CHECK(!packed_counts || counts != nullptr,
                "packed token counts need the selected counts");
    TORCH_CHECK(packed_pages_cap > 0 &&
                    packed_pages_cap <= UKV_MAX_MISS_PAGES &&
                    packed_flag_len >= 0 && packed_flag_len <= packed_pages_cap,
                "invalid packed grouping layout");
    ukv_check_int32(*packed, "packed");
    const int64_t words = 2 + 2 * (num_requests + 1) +
                          (packed_counts ? 3 : 2) * packed_pages_cap +
                          (packed_flag_len + 3) / 4;
    TORCH_CHECK(packed->numel() >= words, "packed needs at least ", words,
                " int32 words");
    selected_bits = reinterpret_cast<uint32_t*>(selected->data_ptr<int32_t>());
    packed_ptr = packed->data_ptr<int32_t>();
  }
  TORCH_CHECK(prefill_request_ids.is_cuda() &&
                  prefill_request_ids.is_contiguous() &&
                  prefill_request_ids.element_size() == 8 &&
                  prefill_request_ids.numel() == num_requests,
              "prefill_request_ids must be a contiguous 64-bit CUDA tensor "
              "of num_requests entries");
  ukv_check_int32(topk_indices, "topk_indices");
  ukv_check_int32(token_to_request, "token_to_request");
  TORCH_CHECK(topk_indices.dim() == 2, "topk_indices must be 2D");
  const int num_tokens = static_cast<int>(topk_indices.size(0));
  const int topk = static_cast<int>(topk_indices.size(1));
  TORCH_CHECK(topk <= kMapRowWarps * kMapRowMaxChunks * 32,
              "top-k width exceeds the fused map's maximum");
  TORCH_CHECK(is_remote.sizes() == topk_indices.sizes() &&
                  is_remote.scalar_type() == torch::kBool &&
                  is_remote.is_contiguous(),
              "is_remote must be a contiguous bool tensor shaped like "
              "topk_indices");
  TORCH_CHECK(token_to_request.numel() >= num_tokens,
              "token_to_request must cover every token row");
  TORCH_CHECK(staging_token_indices.sizes() == topk_indices.sizes() &&
                  staging_token_indices.scalar_type() == torch::kInt32 &&
                  staging_token_indices.is_contiguous(),
              "staging_token_indices must be a contiguous int32 tensor of "
              "topk_indices shape");
  TORCH_CHECK(staging_token_counts.dim() == 1 &&
                  staging_token_counts.size(0) == num_tokens &&
                  staging_token_counts.scalar_type() == torch::kInt32 &&
                  staging_token_counts.is_contiguous(),
              "staging_token_counts must be a contiguous int32 tensor with "
              "one entry per token");

  UkvFusedPublishArgs f;
  f.bitmap = reinterpret_cast<uint32_t*>(bitmap.data_ptr<int32_t>());
  f.row_mask_acc = acc;
  f.selected_counts = counts;
  f.sync = reinterpret_cast<uint32_t*>(sync.data_ptr<int32_t>());
  f.page_stride = static_cast<int>(page_stride);
  f.full_pages = static_cast<int>(full_pages_per_request);
  f.offsets_out = offsets_out.data_ptr<int32_t>();
  f.page_ids_out = page_ids_out.data_ptr<int32_t>();
  f.total_out = total_out.data_ptr<int32_t>();
  f.masks_out = masks_out;
  f.whole_out = whole_out;
  f.mask_capacity = masks_out != nullptr ? row_masks_out->numel() : 0;
  f.rows_out = rows_out_ptr;
  f.max_staging_rows = max_staging_rows;
  f.prefill_request_ids =
      reinterpret_cast<const uint64_t*>(prefill_request_ids.const_data_ptr());
  f.request = reinterpret_cast<FetchRequest*>(request_ptr);
  f.control = reinterpret_cast<FetchControl*>(control_ptr);
  f.debug_ts = reinterpret_cast<uint64_t*>(debug_ptr);
  f.num_requests = static_cast<int>(num_requests);
  f.fetch_seq = static_cast<uint32_t>(fetch_seq);
  f.layer_index = static_cast<uint32_t>(layer_index);
  f.staging_slot_base = static_cast<uint32_t>(staging_slot_base);
  f.max_miss_pages = static_cast<int>(std::min<int64_t>(
      {max_miss_pages == 0 ? int64_t{UKV_MAX_MISS_PAGES} : max_miss_pages,
       int64_t{UKV_MAX_MISS_PAGES}, page_ids_out.numel()}));
  f.slot_wait_iters = static_cast<int>(slot_wait_iters);
  f.topk = topk_indices.const_data_ptr<int32_t>();
  f.is_remote = is_remote.const_data_ptr<bool>();
  f.is_valid = ukv_optional_mask(is_valid, num_tokens);
  f.token_to_request = token_to_request.const_data_ptr<int32_t>();
  f.num_tokens = num_tokens;
  f.topk_width = topk;
  f.storage_block_size = static_cast<int>(storage_block_size);
  f.staging_token_indices = staging_token_indices.data_ptr<int32_t>();
  f.staging_token_counts = staging_token_counts.data_ptr<int32_t>();
  f.selected = selected_bits;
  f.packed = packed_ptr;
  f.packed_pages_cap = static_cast<int>(packed_pages_cap);
  f.packed_flag_len = static_cast<int>(packed_flag_len);
  f.packed_counts = packed_counts;
  f.full_mask = ukv_full_row_mask(static_cast<int>(storage_block_size));
  f.num_producers = 0;
  f.req_producer_slots = nullptr;
  for (int p = 0; p < UKV_MAX_PRODUCERS; ++p) {
    f.multi_requests[p] = nullptr;
    f.multi_controls[p] = nullptr;
    f.multi_fetch_seqs[p] = 0u;
  }
  if (!multi_control_ptrs.empty()) {
    const int n_prod = static_cast<int>(multi_control_ptrs.size());
    TORCH_CHECK(n_prod >= 1 && n_prod <= UKV_MAX_PRODUCERS,
                "multi_control_ptrs size must be in [1, ", UKV_MAX_PRODUCERS,
                "]");
    TORCH_CHECK(static_cast<int>(multi_request_ptrs.size()) == n_prod &&
                    static_cast<int>(multi_fetch_seqs.size()) == n_prod,
                "multi_request_ptrs and multi_fetch_seqs must match "
                "multi_control_ptrs length");
    TORCH_CHECK(req_producer_slots.has_value(),
                "req_producer_slots is required for multi-producer publish");
    ukv_check_int32(*req_producer_slots, "req_producer_slots");
    TORCH_CHECK(req_producer_slots->numel() >= num_requests,
                "req_producer_slots must cover num_requests");
    f.num_producers = n_prod;
    f.req_producer_slots = req_producer_slots->const_data_ptr<int32_t>();
    for (int p = 0; p < n_prod; ++p) {
      f.multi_controls[p] =
          reinterpret_cast<FetchControl*>(multi_control_ptrs[p]);
      f.multi_requests[p] =
          reinterpret_cast<FetchRequest*>(multi_request_ptrs[p]);
      f.multi_fetch_seqs[p] = static_cast<uint32_t>(multi_fetch_seqs[p]);
    }
    if (f.control == nullptr) {
      f.control = f.multi_controls[0];
    }
  }
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  f.stage_scratch = nullptr;
  const int stride_words = static_cast<int>(page_stride / 32);
  f.active_words = (active_words > 0 && active_words < stride_words)
                       ? static_cast<int>(active_words)
                       : 0;
  f.follower_only = follower_only ? 1 : 0;
  if (token_rows) {
    static const bool use_multi_cta = []() {
      const char* v = std::getenv("UNIFIED_KV_TOKEN_ROWS_MULTI_CTA");
      return !(v != nullptr && std::strcmp(v, "0") == 0);
    }();
    bool enable_map_pdl = false;
    if (use_multi_cta && page_stride <= kFusedPublishThreads * 32) {
      int dev = 0;
      CHECK_CUDA(cudaGetDevice(&dev));
      f.stage_scratch = ukv_get_stage_scratch(dev);
      const bool use_fast_simple =
          (f.packed == nullptr && f.selected == nullptr &&
           f.selected_counts == nullptr && f.full_pages <= 0 &&
           num_tokens == static_cast<int>(num_requests) &&
           topk <= kFusedSmemPages);
      const int max_coop_ctas = [&](bool fast_simple) -> int {
        static std::mutex mu;
        static std::unordered_map<int, int> cache;
        const int key = (dev << 1) | (fast_simple ? 1 : 0);
        std::lock_guard<std::mutex> lock(mu);
        auto it = cache.find(key);
        if (it != cache.end()) {
          return it->second;
        }
        int coop_ok = 0;
        int num_sms = 0;
        int blocks_per_sm = 0;
        int max_ctas = 0;
        const void* fn = fast_simple
                             ? reinterpret_cast<const void*>(
                                   ukv_token_rows_fused_publish_kernel<true>)
                             : reinterpret_cast<const void*>(
                                   ukv_token_rows_fused_publish_kernel<false>);
        if (cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch,
                                   dev) == cudaSuccess &&
            coop_ok != 0 &&
            cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount,
                                   dev) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks_per_sm, fn, kFusedPublishThreads, 0) == cudaSuccess) {
          max_ctas = blocks_per_sm * num_sms;
        }
        cache[key] = max_ctas;
        return max_ctas;
      }(use_fast_simple);
      const bool use_coop = ukv_token_rows_coop_fuse_enabled() &&
                            (f.max_miss_pages <= f.mask_capacity) &&
                            (static_cast<int>(num_requests) <= max_coop_ctas);
      if (use_coop) {
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(static_cast<int>(num_requests));
        config.blockDim = dim3(kFusedPublishThreads);
        config.dynamicSmemBytes = 0;
        config.stream = stream;
        cudaLaunchAttribute attrs[2];
        attrs[0].id = cudaLaunchAttributeCooperative;
        attrs[0].val.cooperative = 1;
        int n_attrs = 1;
        if (ukv_pdl_enabled() && ukv_device_supports_pdl(dev)) {
          attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
          attrs[1].val.programmaticStreamSerializationAllowed = 1;
          n_attrs = 2;
        }
        config.attrs = attrs;
        config.numAttrs = n_attrs;
        if (use_fast_simple) {
          CHECK_CUDA(cudaLaunchKernelEx(
              &config, ukv_token_rows_fused_publish_kernel<true>, f));
        } else {
          CHECK_CUDA(cudaLaunchKernelEx(
              &config, ukv_token_rows_fused_publish_kernel<false>, f));
        }
      } else {
        ukv_token_rows_emit_kernel<<<static_cast<int>(num_requests),
                                     kFusedPublishThreads, 0, stream>>>(f);
        ukv_token_rows_publish_kernel<<<static_cast<int>(num_requests),
                                        kFusedPublishThreads, 0, stream>>>(f);
      }
      enable_map_pdl = true;
    } else {
      ukv_publish_and_group_token_rows_kernel<<<1, kPublishThreads, 0,
                                                stream>>>(f);
    }
    if (num_tokens > 0) {
      ukv_launch_map_staging_token_indices(
          f.topk, f.is_remote, f.is_valid, f.token_to_request, f.offsets_out,
          f.page_ids_out, num_tokens, topk, f.storage_block_size,
          static_cast<int32_t>(f.staging_slot_base), f.staging_token_indices,
          f.staging_token_counts, f.control, stream, f.masks_out, f.rows_out,
          enable_map_pdl);
    }
  } else {
    ukv_publish_and_map_kernel<<<static_cast<int>(num_requests),
                                 kFusedPublishThreads, 0, stream>>>(f);
  }
  CHECK_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Route A: Single-kernel cooperative detect + publish + O(1) map host wrapper
// & CUDA Graph node discovery / replay update.
// ---------------------------------------------------------------------------

int32_t* ukv_get_stage_scratch(int dev) {
  static std::mutex mu;
  static std::unordered_map<int, int32_t*> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(dev);
  if (it != cache.end()) {
    return it->second;
  }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  CHECK_CUDA(cudaThreadExchangeStreamCaptureMode(&mode));
  int32_t* ptr = nullptr;
  cudaError_t err = cudaMalloc(
      &ptr, static_cast<size_t>(kStageScratchSize) * sizeof(int32_t));
  cudaThreadExchangeStreamCaptureMode(&mode);
  CHECK_CUDA(err);
  cache[dev] = ptr;
  return ptr;
}

int ukv_dpm_hash_bits_for(int slots) {
  int bits = 1;
  while ((1 << bits) < 2 * slots) {
    ++bits;
  }
  return bits;
}

size_t ukv_dpm_smem_bytes(int active_pages, bool has_tokbuf, int hash_bits,
                          int next_n = 1) {
  // Packed uint16_t s_row_masks_u16[active_pages] (multiple of 32 pages ->
  // multiple of 64 bytes -> 16-byte aligned for uint4 zeroing & int32 hash).
  size_t bytes = static_cast<size_t>(active_pages) * sizeof(uint16_t);
  if (has_tokbuf) {
    bytes += (static_cast<size_t>(1) << hash_bits) *
             (sizeof(int32_t) + sizeof(int16_t));
  }
  if (next_n > 1) {
    bytes = (bytes + 15u) & ~size_t{15u};
    const size_t max_compact = static_cast<size_t>(kDpmMaxCompactPages) *
                               static_cast<size_t>(next_n);
    bytes +=
        max_compact * (sizeof(int32_t) + sizeof(int32_t) + sizeof(uint16_t));
  }
  return bytes;
}

int ukv_dpm_threads_setting(int next_n = 1) {
  if (next_n > 1) {
    return 1024;
  }
  const char* env = std::getenv("UNIFIED_KV_DPM_THREADS");
  if (env != nullptr && std::atoi(env) == 1024) {
    return 1024;
  }
  return kDpmThreads;
}

const void* ukv_dpm_kernel_symbol(bool has_tokbuf, bool is_lrfu, int threads,
                                  int next_n = 1) {
  if (next_n == 2) {
    if (!has_tokbuf) {
      return reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<false, false, 1024, 2>);
    }
    return is_lrfu
               ? reinterpret_cast<const void*>(
                     ukv_detect_publish_map_p16_kernel<true, true, 1024, 2>)
               : reinterpret_cast<const void*>(
                     ukv_detect_publish_map_p16_kernel<true, false, 1024, 2>);
  }
  if (next_n == 3) {
    if (!has_tokbuf) {
      return reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<false, false, 1024, 3>);
    }
    return is_lrfu
               ? reinterpret_cast<const void*>(
                     ukv_detect_publish_map_p16_kernel<true, true, 1024, 3>)
               : reinterpret_cast<const void*>(
                     ukv_detect_publish_map_p16_kernel<true, false, 1024, 3>);
  }
  if (threads == 1024) {
    if (!has_tokbuf) {
      return reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<false, false, 1024, 1>);
    }
    return is_lrfu ? reinterpret_cast<const void*>(
                         ukv_detect_publish_map_p16_kernel<true, true, 1024, 1>)
                   : reinterpret_cast<const void*>(
                         ukv_detect_publish_map_p16_kernel<true, false, 1024,
                                                           1>);
  }
  if (!has_tokbuf) {
    return reinterpret_cast<const void*>(
        ukv_detect_publish_map_p16_kernel<false, false, 512, 1>);
  }
  return is_lrfu ? reinterpret_cast<const void*>(
                       ukv_detect_publish_map_p16_kernel<true, true, 512, 1>)
                 : reinterpret_cast<const void*>(
                       ukv_detect_publish_map_p16_kernel<true, false, 512, 1>);
}

int ukv_dpm_max_coop_ctas(int dev, bool has_tokbuf, bool is_lrfu, int threads,
                          size_t dyn_smem, int next_n = 1) {
  static std::mutex mu;
  struct Key {
    int dev;
    bool tokbuf;
    bool lrfu;
    int threads;
    int next_n;
    size_t smem;
    bool operator==(const Key& o) const {
      return dev == o.dev && tokbuf == o.tokbuf && lrfu == o.lrfu &&
             threads == o.threads && next_n == o.next_n && smem == o.smem;
    }
  };
  struct Hash {
    size_t operator()(const Key& k) const {
      return (static_cast<size_t>(k.dev) << 38) ^
             (static_cast<size_t>(k.tokbuf) << 37) ^
             (static_cast<size_t>(k.lrfu) << 36) ^
             (static_cast<size_t>(k.next_n) << 32) ^
             (static_cast<size_t>(k.threads) << 20) ^ k.smem;
    }
  };
  static std::unordered_map<Key, int, Hash> cache;
  Key key{dev, has_tokbuf, is_lrfu, threads, next_n, dyn_smem};
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  const void* fn = ukv_dpm_kernel_symbol(has_tokbuf, is_lrfu, threads, next_n);
  int coop_ok = 0;
  int num_sms = 0;
  int max_smem_limit = 0;
  int blocks_per_sm = 0;
  int max_ctas = 0;
  cudaFuncAttributes func_attr{};
  if (cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev) ==
          cudaSuccess &&
      coop_ok != 0 &&
      cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev) ==
          cudaSuccess &&
      cudaDeviceGetAttribute(&max_smem_limit,
                             cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             dev) == cudaSuccess &&
      cudaFuncGetAttributes(&func_attr, fn) == cudaSuccess) {
    // Allow opt-in dynamic shared memory up to device limit minus static SMEM.
    const size_t static_smem =
        static_cast<size_t>(func_attr.sharedSizeBytes) + 4096;
    if (static_cast<size_t>(max_smem_limit) > static_smem &&
        dyn_smem <= static_cast<size_t>(max_smem_limit) - static_smem) {
      if (dyn_smem > 16 * 1024) {
        cudaFuncSetAttribute(
            fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(static_cast<size_t>(max_smem_limit) -
                             static_smem));
      }
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &blocks_per_sm, fn, threads, dyn_smem) == cudaSuccess) {
        max_ctas = blocks_per_sm * num_sms;
      }
    }
  }
  cache[key] = max_ctas;
  return max_ctas;
}

bool ukv_can_detect_publish_map(int64_t num_requests, int64_t active_pages,
                                bool has_tokbuf, int64_t tokbuf_slots,
                                int64_t next_n = 1) {
  if (num_requests <= 0 || num_requests > UKV_MAX_BATCH_REQUESTS) {
    return false;
  }
  if (next_n < 1 || next_n > 3) {
    return false;
  }
  if (active_pages <= 0 || active_pages > kDpmMaxSmemPages) {
    return false;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    return false;
  }
  const int rounded_pages = std::min(
      kDpmMaxSmemPages, static_cast<int>(((active_pages + 31) / 32) * 32));
  const int hash_bits =
      has_tokbuf ? ukv_dpm_hash_bits_for(static_cast<int>(tokbuf_slots)) : 0;
  const size_t dyn_smem = ukv_dpm_smem_bytes(rounded_pages, has_tokbuf,
                                             hash_bits, static_cast<int>(next_n));
  const int threads = ukv_dpm_threads_setting(static_cast<int>(next_n));
  return static_cast<int>(num_requests) <=
         ukv_dpm_max_coop_ctas(dev, has_tokbuf, false, threads, dyn_smem,
                               static_cast<int>(next_n));
}

void ukv_detect_publish_map(
    const torch::Tensor& topk_indices, const torch::Tensor& block_table,
    const torch::Tensor& token_to_req, const torch::Tensor& is_valid,
    const torch::Tensor& mask_out, const torch::Tensor& global_out,
    const torch::Tensor& len_out, int64_t storage_block_size,
    int64_t page_stride, int64_t active_pages, const torch::Tensor& offsets_out,
    const torch::Tensor& page_ids_out, const torch::Tensor& total_out,
    const torch::Tensor& row_masks_out, int64_t full_pages_per_request,
    const torch::Tensor& whole_pages_out, const torch::Tensor& staging_rows_out,
    int64_t max_staging_rows, const torch::Tensor& prefill_request_ids,
    int64_t num_requests, int64_t fetch_seq, int64_t layer_index,
    int64_t staging_slot_base, int64_t control_ptr, int64_t request_ptr,
    int64_t slot_wait_iters, int64_t debug_ptr, int64_t max_miss_pages,
    const torch::Tensor& staging_token_indices,
    const torch::Tensor& staging_token_counts,
    const c10::optional<torch::Tensor>& cand_out = c10::nullopt,
    const c10::optional<torch::Tensor>& tb_tags = c10::nullopt,
    const c10::optional<torch::Tensor>& tb_last = c10::nullopt,
    const c10::optional<torch::Tensor>& tb_score = c10::nullopt,
    const c10::optional<torch::Tensor>& tb_blocks = c10::nullopt,
    const c10::optional<torch::Tensor>& tb_row_ids = c10::nullopt,
    const c10::optional<torch::Tensor>& tb_seq_lens = c10::nullopt,
    const c10::optional<torch::Tensor>& tb_stats = c10::nullopt,
    int64_t tb_layer = 0, int64_t tb_policy = 0, double tb_log2_decay = 0.0,
    const c10::optional<torch::Tensor>& req_producer_slots = c10::nullopt,
    const std::vector<int64_t>& multi_control_ptrs = {},
    const std::vector<int64_t>& multi_request_ptrs = {},
    const std::vector<int64_t>& multi_fetch_seqs = {}, int64_t flags = 0,
    int64_t push_ring_ptr = 0,
    const std::vector<int64_t>& multi_push_ring_ptrs = {},
    int64_t hot_max_swaps = 0, int64_t hot_protected_sink_pages = 2,
    double hot_rel_threshold = 1.5, double hot_decay = 0.7,
    int64_t hot_step = 0, int64_t hot_step_ptr = 0,
    const c10::optional<torch::Tensor>& hot_page_heat_fp16 = c10::nullopt,
    const c10::optional<torch::Tensor>& hot_page_last_step = c10::nullopt,
    const c10::optional<torch::Tensor>& hot_req_slot_ids = c10::nullopt,
    const c10::optional<torch::Tensor>& hot_req_gens = c10::nullopt,
    const c10::optional<torch::Tensor>& hot_req_num_pages = c10::nullopt,
    const c10::optional<torch::Tensor>& hot_swap_buf = c10::nullopt,
    const c10::optional<torch::Tensor>& hot_swap_count = c10::nullopt,
    const c10::optional<torch::Tensor>& hot_layer_fetch_seqs = c10::nullopt) {
  const bool hot_wb_active =
      (hot_max_swaps > 0 && hot_page_heat_fp16.has_value() &&
       hot_page_last_step.has_value() && hot_swap_buf.has_value() &&
       hot_swap_count.has_value());
  TORCH_CHECK(storage_block_size == 16,
              "detect_publish_map requires storage_block_size == 16");
  TORCH_CHECK(full_pages_per_request <= 0 || hot_wb_active,
              "detect_publish_map requires full_pages_per_request <= 0 "
              "unless hot_wb is enabled");
  TORCH_CHECK(num_requests > 0 && num_requests <= UKV_MAX_BATCH_REQUESTS,
              "invalid num_requests");
  TORCH_CHECK(topk_indices.is_cuda() && topk_indices.dim() == 2 &&
                  topk_indices.scalar_type() == torch::kInt32 &&
                  topk_indices.stride(1) == 1,
              "topk_indices must be CUDA int32 [tokens, width]");
  const int num_tokens = static_cast<int>(topk_indices.size(0));
  const int width = static_cast<int>(topk_indices.size(1));
  TORCH_CHECK(num_tokens > 0 && num_tokens % num_requests == 0,
              "detect_publish_map requires num_tokens to be a positive "
              "multiple of num_requests (got num_tokens=",
              num_tokens, ", num_requests=", num_requests, ")");
  const int next_n = num_tokens / static_cast<int>(num_requests);
  TORCH_CHECK(next_n >= 1 && next_n <= 3,
              "detect_publish_map supports next_n in {1, 2, 3}, got ", next_n);
  TORCH_CHECK(width > 0 && width <= kDpmThreads * 4,
              "topk width exceeds detect_publish_map maximum (2048)");
  TORCH_CHECK(block_table.is_cuda() && block_table.dim() == 2 &&
                  block_table.scalar_type() == torch::kInt32 &&
                  block_table.stride(1) == 1,
              "block_table must be CUDA int32 [reqs, pages]");
  ukv_check_int32(token_to_req, "token_to_req");
  TORCH_CHECK(is_valid.is_cuda() && is_valid.is_contiguous() &&
                  is_valid.element_size() == 1 &&
                  is_valid.numel() >= num_tokens,
              "is_valid must be contiguous CUDA 1-byte tensor");
  TORCH_CHECK(mask_out.is_cuda() && mask_out.is_contiguous() &&
                  mask_out.element_size() == 1 && mask_out.dim() == 2 &&
                  mask_out.size(0) >= num_tokens && mask_out.size(1) >= width,
              "mask_out must be contiguous CUDA 1-byte [tokens, width]");
  TORCH_CHECK(global_out.is_cuda() && global_out.is_contiguous() &&
                  global_out.scalar_type() == torch::kInt32 &&
                  global_out.dim() == 2 && global_out.size(0) >= num_tokens &&
                  global_out.size(1) >= width,
              "global_out must be contiguous CUDA int32 [tokens, width]");
  ukv_check_int32(len_out, "len_out");
  ukv_check_int32(offsets_out, "offsets_out");
  ukv_check_int32(page_ids_out, "page_ids_out");
  ukv_check_int32(total_out, "total_out");
  ukv_check_int32(staging_rows_out, "staging_rows_out");
  ukv_check_int32(staging_token_indices, "staging_token_indices");
  ukv_check_int32(staging_token_counts, "staging_token_counts");
  TORCH_CHECK(row_masks_out.is_cuda() && row_masks_out.is_contiguous() &&
                  row_masks_out.scalar_type() == torch::kInt64,
              "row_masks_out must be contiguous CUDA int64");
  TORCH_CHECK(whole_pages_out.is_cuda() && whole_pages_out.is_contiguous() &&
                  whole_pages_out.scalar_type() == torch::kUInt8 &&
                  whole_pages_out.numel() == row_masks_out.numel(),
              "whole_pages_out must match row_masks_out");
  TORCH_CHECK(staging_rows_out.numel() == row_masks_out.numel(),
              "staging_rows_out must match row_masks_out");
  TORCH_CHECK(prefill_request_ids.is_cuda() &&
                  prefill_request_ids.is_contiguous() &&
                  prefill_request_ids.element_size() == 8 &&
                  prefill_request_ids.numel() == num_requests,
              "prefill_request_ids must be contiguous 64-bit CUDA tensor");

  const int rounded_pages =
      std::min(kDpmMaxSmemPages,
               std::max(32, static_cast<int>(((active_pages + 31) / 32) * 32)));
  TORCH_CHECK(rounded_pages <= kDpmMaxSmemPages, "active_pages too large");

  UkvDetectPublishMapArgs a{};
  a.topk = topk_indices.const_data_ptr<int32_t>();
  a.block_table = block_table.const_data_ptr<int32_t>();
  a.token_to_req = token_to_req.const_data_ptr<int32_t>();
  a.is_valid = reinterpret_cast<const uint8_t*>(is_valid.const_data_ptr());
  a.mask_out = reinterpret_cast<uint8_t*>(mask_out.data_ptr());
  a.global_out = global_out.data_ptr<int32_t>();
  a.len_out = len_out.data_ptr<int32_t>();
  a.cand_out = cand_out.has_value() ? cand_out->data_ptr<int32_t>() : nullptr;
  a.width = width;
  a.max_pages = static_cast<int>(block_table.size(1));
  a.block_table_stride = block_table.stride(0);
  a.topk_stride = topk_indices.stride(0);
  a.mask_stride = mask_out.stride(0);
  a.global_stride = global_out.stride(0);
  a.cand_stride = cand_out.has_value() ? cand_out->stride(0) : 0;
  a.map_stride =
      staging_token_indices.dim() >= 2 ? staging_token_indices.stride(0) : width;
  a.next_n = next_n;

  const bool has_tokbuf = tb_tags.has_value();
  if (has_tokbuf) {
    TORCH_CHECK(tb_last.has_value() && tb_score.has_value() &&
                    tb_blocks.has_value() && tb_row_ids.has_value() &&
                    tb_seq_lens.has_value() && tb_stats.has_value(),
                "all tokbuf tensors must be provided together");
    const int slots = static_cast<int>(tb_tags->size(2));
    a.tb_tags = tb_tags->data_ptr<int32_t>();
    a.tb_last = tb_last->data_ptr<int32_t>();
    a.tb_score = tb_score->data_ptr<float>();
    a.tb_blocks = tb_blocks->const_data_ptr<int32_t>();
    a.tb_row_ids = tb_row_ids->const_data_ptr<int32_t>();
    a.tb_seq_lens = tb_seq_lens->const_data_ptr<int32_t>();
    a.tb_stats =
        reinterpret_cast<unsigned long long*>(tb_stats->data_ptr<int64_t>());
    a.tb_layer = static_cast<int>(tb_layer);
    a.tb_num_layers = static_cast<int>(tb_tags->size(1));
    a.tb_slots = slots;
    a.tb_blocks_per_id = static_cast<int>(tb_blocks->size(1));
    a.tb_hash_bits = ukv_dpm_hash_bits_for(slots);
    a.tb_policy = static_cast<int>(tb_policy);
    a.tb_log2_decay = static_cast<float>(tb_log2_decay);
  }

  a.num_requests = static_cast<int>(num_requests);
  a.num_tokens = num_tokens;
  a.page_stride = static_cast<int>(page_stride);
  a.active_pages = rounded_pages;
  a.full_pages = static_cast<int>(full_pages_per_request);
  a.flags = static_cast<uint32_t>(flags);
  a.offsets_out = offsets_out.data_ptr<int32_t>();
  a.page_ids_out = page_ids_out.data_ptr<int32_t>();
  a.total_out = total_out.data_ptr<int32_t>();
  a.masks_out =
      reinterpret_cast<unsigned long long*>(row_masks_out.data_ptr<int64_t>());
  a.whole_out = whole_pages_out.data_ptr<uint8_t>();
  a.mask_capacity = row_masks_out.numel();
  a.rows_out = staging_rows_out.data_ptr<int32_t>();
  a.max_staging_rows = max_staging_rows;
  a.prefill_request_ids =
      reinterpret_cast<const uint64_t*>(prefill_request_ids.const_data_ptr());
  a.request = reinterpret_cast<FetchRequest*>(request_ptr);
  a.control = reinterpret_cast<FetchControl*>(control_ptr);
  a.debug_ts = reinterpret_cast<uint64_t*>(debug_ptr);
  a.fetch_seq = static_cast<uint32_t>(fetch_seq);
  a.layer_index = static_cast<uint32_t>(layer_index);
  a.staging_slot_base = static_cast<uint32_t>(staging_slot_base);
  a.max_miss_pages = static_cast<int>(std::min<int64_t>(
      {max_miss_pages == 0 ? int64_t{UKV_MAX_MISS_PAGES} : max_miss_pages,
       int64_t{UKV_MAX_MISS_PAGES}, page_ids_out.numel()}));
  a.slot_wait_iters = static_cast<int>(slot_wait_iters);
  a.staging_token_indices = staging_token_indices.data_ptr<int32_t>();
  a.staging_token_counts = staging_token_counts.data_ptr<int32_t>();
  a.num_producers = 0;
  a.req_producer_slots = nullptr;
  a.push_ring = reinterpret_cast<UkvPushRing*>(push_ring_ptr);
  for (int p = 0; p < UKV_MAX_PRODUCERS; ++p) {
    a.multi_requests[p] = nullptr;
    a.multi_controls[p] = nullptr;
    a.multi_fetch_seqs[p] = 0u;
    a.multi_push_rings[p] = nullptr;
  }
  if (!multi_control_ptrs.empty()) {
    const int n_prod = static_cast<int>(multi_control_ptrs.size());
    TORCH_CHECK(n_prod >= 1 && n_prod <= UKV_MAX_PRODUCERS &&
                    static_cast<int>(multi_request_ptrs.size()) == n_prod &&
                    static_cast<int>(multi_fetch_seqs.size()) == n_prod &&
                    req_producer_slots.has_value(),
                "invalid multi-producer arguments for detect_publish_map");
    a.num_producers = n_prod;
    a.req_producer_slots = req_producer_slots->const_data_ptr<int32_t>();
    for (int p = 0; p < n_prod; ++p) {
      a.multi_controls[p] =
          reinterpret_cast<FetchControl*>(multi_control_ptrs[p]);
      a.multi_requests[p] =
          reinterpret_cast<FetchRequest*>(multi_request_ptrs[p]);
      a.multi_fetch_seqs[p] = static_cast<uint32_t>(multi_fetch_seqs[p]);
      if (p < static_cast<int>(multi_push_ring_ptrs.size())) {
        a.multi_push_rings[p] =
            reinterpret_cast<UkvPushRing*>(multi_push_ring_ptrs[p]);
      }
    }
    if (a.control == nullptr) {
      a.control = a.multi_controls[0];
    }
  }

  if (hot_wb_active) {
    TORCH_CHECK(hot_page_heat_fp16->is_cuda() &&
                    hot_page_heat_fp16->is_contiguous() &&
                    hot_page_heat_fp16->dim() == 3 &&
                    hot_page_heat_fp16->element_size() == 2,
                "hot_page_heat_fp16 must be contiguous CUDA 2-byte [L, slots, pages]");
    TORCH_CHECK(hot_page_last_step->is_cuda() &&
                    hot_page_last_step->is_contiguous() &&
                    hot_page_last_step->sizes() == hot_page_heat_fp16->sizes() &&
                    hot_page_last_step->element_size() == 4,
                "hot_page_last_step must match hot_page_heat_fp16 shape (4-byte)");
    TORCH_CHECK(hot_swap_buf->is_cuda() && hot_swap_buf->is_contiguous(),
                "hot_swap_buf must be contiguous CUDA tensor");
    ukv_check_int32(*hot_swap_count, "hot_swap_count");
    a.hot_max_swaps = static_cast<int>(
        std::min<int64_t>(hot_max_swaps, UKV_HOT_WB_MAX_SWAPS_PER_REQ));
    a.hot_protected_sink_pages =
        static_cast<int>(std::max<int64_t>(0, hot_protected_sink_pages));
    a.hot_rel_threshold = static_cast<float>(hot_rel_threshold);
    a.hot_decay = static_cast<float>(hot_decay);
    a.hot_step = static_cast<uint32_t>(hot_step);
    a.hot_step_ptr = reinterpret_cast<const uint32_t*>(hot_step_ptr);
    a.hot_page_heat_fp16 =
        reinterpret_cast<uint16_t*>(hot_page_heat_fp16->data_ptr());
    a.hot_page_last_step =
        reinterpret_cast<uint32_t*>(hot_page_last_step->data_ptr());
    a.hot_heat_layer_stride = hot_page_heat_fp16->stride(0);
    a.hot_heat_req_stride = hot_page_heat_fp16->stride(1);
    a.hot_max_req_slots = static_cast<int>(hot_page_heat_fp16->size(1));
    a.hot_req_slot_ids = hot_req_slot_ids.has_value()
                             ? hot_req_slot_ids->const_data_ptr<int32_t>()
                             : nullptr;
    a.hot_req_gens = hot_req_gens.has_value()
                         ? reinterpret_cast<const uint32_t*>(
                               hot_req_gens->const_data_ptr<int32_t>())
                         : nullptr;
    a.hot_req_num_pages = hot_req_num_pages.has_value()
                              ? hot_req_num_pages->const_data_ptr<int32_t>()
                              : nullptr;
    a.hot_swap_buf =
        reinterpret_cast<UkvHotSwapRecord*>(hot_swap_buf->data_ptr());
    a.hot_swap_count = hot_swap_count->data_ptr<int32_t>();
    a.hot_layer_fetch_seqs =
        hot_layer_fetch_seqs.has_value()
            ? reinterpret_cast<uint32_t*>(
                  hot_layer_fetch_seqs->data_ptr<int32_t>())
            : nullptr;
    a.hot_swap_capacity = static_cast<int>(
        (hot_swap_buf->numel() * hot_swap_buf->element_size()) /
        sizeof(UkvHotSwapRecord));
  }

  int dev = 0;
  CHECK_CUDA(cudaGetDevice(&dev));
  a.stage_scratch = ukv_get_stage_scratch(dev);
  const bool is_lrfu = has_tokbuf && (a.tb_policy == 1);
  const int threads = ukv_dpm_threads_setting(next_n);
  const size_t dyn_smem =
      ukv_dpm_smem_bytes(rounded_pages, has_tokbuf, a.tb_hash_bits, next_n);
  const int max_ctas = ukv_dpm_max_coop_ctas(dev, has_tokbuf, is_lrfu, threads,
                                             dyn_smem, next_n);
  TORCH_CHECK(static_cast<int>(num_requests) <= max_ctas,
              "detect_publish_map num_requests=", num_requests,
              " (next_n=", next_n, ") exceeds cooperative limit=", max_ctas);

  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<int>(num_requests));
  config.blockDim = dim3(threads);
  config.dynamicSmemBytes = dyn_smem;
  config.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[2];
  attrs[0].id = cudaLaunchAttributeCooperative;
  attrs[0].val.cooperative = 1;
  int n_attrs = 1;
  if (ukv_pdl_enabled() && ukv_device_supports_pdl(dev)) {
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    n_attrs = 2;
  }
  config.attrs = attrs;
  config.numAttrs = n_attrs;
  if (next_n == 2) {
    if (!has_tokbuf) {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_detect_publish_map_p16_kernel<false, false, 1024, 2>,
          a));
    } else if (is_lrfu) {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_detect_publish_map_p16_kernel<true, true, 1024, 2>, a));
    } else {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_detect_publish_map_p16_kernel<true, false, 1024, 2>, a));
    }
  } else if (next_n == 3) {
    if (!has_tokbuf) {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_detect_publish_map_p16_kernel<false, false, 1024, 3>,
          a));
    } else if (is_lrfu) {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_detect_publish_map_p16_kernel<true, true, 1024, 3>, a));
    } else {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_detect_publish_map_p16_kernel<true, false, 1024, 3>, a));
    }
  } else if (threads == 1024) {
    if (!has_tokbuf) {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_detect_publish_map_p16_kernel<false, false, 1024, 1>,
          a));
    } else if (is_lrfu) {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_detect_publish_map_p16_kernel<true, true, 1024, 1>, a));
    } else {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_detect_publish_map_p16_kernel<true, false, 1024, 1>, a));
    }
  } else {
    if (!has_tokbuf) {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_detect_publish_map_p16_kernel<false, false, 512, 1>, a));
    } else if (is_lrfu) {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_detect_publish_map_p16_kernel<true, true, 512, 1>, a));
    } else {
      CHECK_CUDA(cudaLaunchKernelEx(
          &config, ukv_detect_publish_map_p16_kernel<true, false, 512, 1>, a));
    }
  }
  CHECK_CUDA(cudaGetLastError());
}

bool ukv_is_dpm_function(CUfunction fn) {
  static constexpr int kNumDpmFuncs = 12;
  static const void* const kSyms[kNumDpmFuncs] = {
      reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<false, false, 512, 1>),
      reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<true, false, 512, 1>),
      reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<true, true, 512, 1>),
      reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<false, false, 1024, 1>),
      reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<true, false, 1024, 1>),
      reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<true, true, 1024, 1>),
      reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<false, false, 1024, 2>),
      reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<true, false, 1024, 2>),
      reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<true, true, 1024, 2>),
      reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<false, false, 1024, 3>),
      reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<true, false, 1024, 3>),
      reinterpret_cast<const void*>(
          ukv_detect_publish_map_p16_kernel<true, true, 1024, 3>),
  };
  int dev = 0;
  CHECK_CUDA(cudaGetDevice(&dev));
  static std::mutex mu;
  static std::unordered_map<int, std::array<CUfunction, kNumDpmFuncs>> by_dev;
  std::array<CUfunction, kNumDpmFuncs> funcs{};
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = by_dev.find(dev);
    if (it != by_dev.end()) {
      funcs = it->second;
    } else {
      for (int i = 0; i < kNumDpmFuncs; ++i) {
        cudaFunction_t handle = nullptr;
        CHECK_CUDA(cudaGetFuncBySymbol(&handle, kSyms[i]));
        funcs[i] = reinterpret_cast<CUfunction>(handle);
      }
      by_dev.emplace(dev, funcs);
    }
  }
  for (int i = 0; i < kNumDpmFuncs; ++i) {
    if (fn == funcs[i]) {
      return true;
    }
  }
  return false;
}

// A captured publish_and_map replays with the arguments of its capture; the
// per-round ones (fetch sequence, staging slot base, the event's slot cap
// and its row-mask slice) are rewritten on the instantiated graph before
// each replay instead, which leaves launches already in flight untouched.

// The graph's other kernels may come from modules the runtime does not
// know (Triton, FlashMLA), so nodes are inspected with the driver API.
CUfunction ukv_publish_and_map_function() {
  static CUfunction function = nullptr;
  if (function == nullptr) {
    cudaFunction_t handle = nullptr;
    CHECK_CUDA(cudaGetFuncBySymbol(
        &handle, reinterpret_cast<const void*>(ukv_publish_and_map_kernel)));
    function = reinterpret_cast<CUfunction>(handle);
  }
  return function;
}

CUfunction ukv_publish_token_rows_function() {
  static CUfunction function = nullptr;
  if (function == nullptr) {
    cudaFunction_t handle = nullptr;
    CHECK_CUDA(cudaGetFuncBySymbol(
        &handle, reinterpret_cast<const void*>(
                     ukv_publish_and_group_token_rows_kernel)));
    function = reinterpret_cast<CUfunction>(handle);
  }
  return function;
}

CUfunction ukv_token_rows_emit_function() {
  static CUfunction function = nullptr;
  if (function == nullptr) {
    cudaFunction_t handle = nullptr;
    CHECK_CUDA(cudaGetFuncBySymbol(
        &handle, reinterpret_cast<const void*>(ukv_token_rows_emit_kernel)));
    function = reinterpret_cast<CUfunction>(handle);
  }
  return function;
}

CUfunction ukv_token_rows_publish_function() {
  static CUfunction function = nullptr;
  if (function == nullptr) {
    cudaFunction_t handle = nullptr;
    CHECK_CUDA(cudaGetFuncBySymbol(
        &handle, reinterpret_cast<const void*>(ukv_token_rows_publish_kernel)));
    function = reinterpret_cast<CUfunction>(handle);
  }
  return function;
}

CUfunction ukv_token_rows_fused_function() {
  static CUfunction function = nullptr;
  if (function == nullptr) {
    cudaFunction_t handle = nullptr;
    CHECK_CUDA(cudaGetFuncBySymbol(
        &handle, reinterpret_cast<const void*>(
                     ukv_token_rows_fused_publish_kernel<false>)));
    function = reinterpret_cast<CUfunction>(handle);
  }
  return function;
}

CUfunction ukv_token_rows_fused_fast_function() {
  static CUfunction function = nullptr;
  if (function == nullptr) {
    cudaFunction_t handle = nullptr;
    CHECK_CUDA(cudaGetFuncBySymbol(
        &handle, reinterpret_cast<const void*>(
                     ukv_token_rows_fused_publish_kernel<true>)));
    function = reinterpret_cast<CUfunction>(handle);
  }
  return function;
}

std::mutex g_token_rows_emit_mu;
std::unordered_map<int64_t, int64_t> g_token_rows_emit_for_publish;

CUfunction ukv_map_row_function() {
  static CUfunction function = nullptr;
  if (function == nullptr) {
    cudaFunction_t handle = nullptr;
    CHECK_CUDA(cudaGetFuncBySymbol(
        &handle, reinterpret_cast<const void*>(
                     ukv_map_staging_token_indices_row_kernel)));
    function = reinterpret_cast<CUfunction>(handle);
  }
  return function;
}

// The publish_and_map kernel node of a captured graph, or 0.
int64_t ukv_fused_publish_node(int64_t graph) {
  size_t count = 0;
  CHECK_CUDA(
      cudaGraphGetNodes(reinterpret_cast<cudaGraph_t>(graph), nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  CHECK_CUDA(cudaGraphGetNodes(reinterpret_cast<cudaGraph_t>(graph),
                               nodes.data(), &count));
  const CUfunction target_page = ukv_publish_and_map_function();
  const CUfunction target_tok = ukv_publish_token_rows_function();
  const CUfunction target_emit = ukv_token_rows_emit_function();
  const CUfunction target_pub = ukv_token_rows_publish_function();
  const CUfunction target_fused = ukv_token_rows_fused_function();
  const CUfunction target_fused_fast = ukv_token_rows_fused_fast_function();
  int64_t found = 0;
  int64_t found_emit = 0;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    CHECK_CUDA(cudaGraphNodeGetType(node, &type));
    if (type != cudaGraphNodeTypeKernel) {
      continue;
    }
    CUDA_KERNEL_NODE_PARAMS params{};
    CHECK_CU(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node),
                                        &params));
    if (params.func == target_page || params.func == target_tok ||
        params.func == target_pub || params.func == target_fused ||
        params.func == target_fused_fast || ukv_is_dpm_function(params.func)) {
      TORCH_CHECK(found == 0, "the graph holds several publish_and_map nodes");
      found = reinterpret_cast<int64_t>(node);
    } else if (params.func == target_emit) {
      TORCH_CHECK(found_emit == 0,
                  "the graph holds several token_rows_emit nodes");
      found_emit = reinterpret_cast<int64_t>(node);
    }
  }
  if (found != 0 && found_emit != 0) {
    std::lock_guard<std::mutex> lock(g_token_rows_emit_mu);
    g_token_rows_emit_for_publish[found] = found_emit;
  }
  return found;
}

// The map kernel node paired with ukv_publish_and_group_token_rows_kernel in a
// captured graph, or 0 for the single-node publish_and_map path.
int64_t ukv_fused_map_node(int64_t graph) {
  size_t count = 0;
  CHECK_CUDA(
      cudaGraphGetNodes(reinterpret_cast<cudaGraph_t>(graph), nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  CHECK_CUDA(cudaGraphGetNodes(reinterpret_cast<cudaGraph_t>(graph),
                               nodes.data(), &count));
  const CUfunction target_map = ukv_map_row_function();
  int64_t found = 0;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    CHECK_CUDA(cudaGraphNodeGetType(node, &type));
    if (type != cudaGraphNodeTypeKernel) {
      continue;
    }
    CUDA_KERNEL_NODE_PARAMS params{};
    CHECK_CU(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node),
                                        &params));
    if (params.func == target_map) {
      TORCH_CHECK(found == 0, "the graph holds several fused map nodes");
      found = reinterpret_cast<int64_t>(node);
    }
  }
  return found;
}

void ukv_update_fused_publish(int64_t graph_exec, int64_t node,
                              int64_t fetch_seq, int64_t staging_slot_base,
                              int64_t max_miss_pages, int64_t page_ids_capacity,
                              int64_t masks_ptr, int64_t whole_ptr,
                              int64_t mask_capacity, int64_t packed_flag_len,
                              int64_t map_node = 0, int64_t rows_ptr = 0,
                              int64_t max_staging_rows = 0,
                              const std::vector<int64_t>& multi_fetch_seqs = {},
                              int64_t active_words = 0) {
  TORCH_CHECK(graph_exec != 0 && node != 0, "no publish_and_map node");
  CUDA_KERNEL_NODE_PARAMS params{};
  CHECK_CU(
      cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node), &params));
  const bool is_dpm = ukv_is_dpm_function(params.func);
  if (is_dpm) {
    TORCH_CHECK(params.kernelParams != nullptr,
                "detect_publish_map node missing params");
    UkvDetectPublishMapArgs args =
        *static_cast<const UkvDetectPublishMapArgs*>(params.kernelParams[0]);
    args.fetch_seq = static_cast<uint32_t>(fetch_seq);
    if (!multi_fetch_seqs.empty()) {
      TORCH_CHECK(
          static_cast<int>(multi_fetch_seqs.size()) <= UKV_MAX_PRODUCERS,
          "multi_fetch_seqs exceeds UKV_MAX_PRODUCERS");
      for (int p = 0; p < static_cast<int>(multi_fetch_seqs.size()); ++p) {
        args.multi_fetch_seqs[p] = static_cast<uint32_t>(multi_fetch_seqs[p]);
      }
    }
    args.staging_slot_base = static_cast<uint32_t>(staging_slot_base);
    args.max_miss_pages = static_cast<int>(std::min<int64_t>(
        {max_miss_pages == 0 ? int64_t{UKV_MAX_MISS_PAGES} : max_miss_pages,
         int64_t{UKV_MAX_MISS_PAGES}, page_ids_capacity}));
    args.masks_out = reinterpret_cast<unsigned long long*>(masks_ptr);
    args.whole_out = reinterpret_cast<uint8_t*>(whole_ptr);
    args.mask_capacity = masks_ptr != 0 ? mask_capacity : 0;
    args.rows_out = reinterpret_cast<int32_t*>(rows_ptr);
    args.max_staging_rows = rows_ptr != 0 ? max_staging_rows : 0;
    // Update active_pages if caller shrunk/grew within captured dynamic SMEM?
    // active_pages is fixed by the captured dynamicSmemBytes (bucketed at
    // 1024-page granularity in Python), so keep captured args.active_pages.
    void* kernel_args[] = {&args};
    params.kernelParams = kernel_args;
    params.extra = nullptr;
    CHECK_CU(cuGraphExecKernelNodeSetParams(
        reinterpret_cast<CUgraphExec>(graph_exec),
        reinterpret_cast<CUgraphNode>(node), &params));
    return;
  }
  const bool is_page = params.func == ukv_publish_and_map_function();
  const bool is_tok_single = params.func == ukv_publish_token_rows_function();
  const bool is_tok_multi = params.func == ukv_token_rows_publish_function();
  const bool is_tok_fused =
      (params.func == ukv_token_rows_fused_function() ||
       params.func == ukv_token_rows_fused_fast_function());
  const bool is_tok = is_tok_single || is_tok_multi || is_tok_fused;
  TORCH_CHECK(params.kernelParams != nullptr && (is_page || is_tok),
              "node is not a publish_and_map launch");
  UkvFusedPublishArgs args =
      *static_cast<const UkvFusedPublishArgs*>(params.kernelParams[0]);
  TORCH_CHECK((args.masks_out != nullptr) == (masks_ptr != 0),
              "the row-mask mode differs from the captured launch");
  TORCH_CHECK((args.rows_out != nullptr) == (rows_ptr != 0),
              "the token-rows mode differs from the captured launch");
  args.fetch_seq = static_cast<uint32_t>(fetch_seq);
  if (!multi_fetch_seqs.empty()) {
    TORCH_CHECK(static_cast<int>(multi_fetch_seqs.size()) <= UKV_MAX_PRODUCERS,
                "multi_fetch_seqs exceeds UKV_MAX_PRODUCERS");
    for (int p = 0; p < static_cast<int>(multi_fetch_seqs.size()); ++p) {
      args.multi_fetch_seqs[p] = static_cast<uint32_t>(multi_fetch_seqs[p]);
    }
  }
  args.staging_slot_base = static_cast<uint32_t>(staging_slot_base);
  args.max_miss_pages = static_cast<int>(std::min<int64_t>(
      {max_miss_pages == 0 ? int64_t{UKV_MAX_MISS_PAGES} : max_miss_pages,
       int64_t{UKV_MAX_MISS_PAGES}, page_ids_capacity}));
  args.masks_out = reinterpret_cast<unsigned long long*>(masks_ptr);
  args.whole_out = reinterpret_cast<uint8_t*>(whole_ptr);
  args.mask_capacity = masks_ptr != 0 ? mask_capacity : 0;
  args.rows_out = reinterpret_cast<int32_t*>(rows_ptr);
  args.max_staging_rows = rows_ptr != 0 ? max_staging_rows : 0;
  const int stride_words = args.page_stride / 32;
  args.active_words = (active_words > 0 && active_words < stride_words)
                          ? static_cast<int>(active_words)
                          : 0;
  if (args.packed != nullptr) {
    TORCH_CHECK(
        packed_flag_len >= 0 && packed_flag_len <= args.packed_pages_cap,
        "invalid packed flag length");
    args.packed_flag_len = static_cast<int>(packed_flag_len);
  }
  void* kernel_args[] = {&args};
  params.kernelParams = kernel_args;
  params.extra = nullptr;
  CHECK_CU(cuGraphExecKernelNodeSetParams(
      reinterpret_cast<CUgraphExec>(graph_exec),
      reinterpret_cast<CUgraphNode>(node), &params));
  if (is_tok_multi) {
    int64_t emit_node = 0;
    {
      std::lock_guard<std::mutex> lock(g_token_rows_emit_mu);
      auto it = g_token_rows_emit_for_publish.find(node);
      if (it != g_token_rows_emit_for_publish.end()) {
        emit_node = it->second;
      }
    }
    TORCH_CHECK(emit_node != 0,
                "missing paired token_rows_emit node for publish node");
    CUDA_KERNEL_NODE_PARAMS emit_params{};
    CHECK_CU(cuGraphKernelNodeGetParams(
        reinterpret_cast<CUgraphNode>(emit_node), &emit_params));
    emit_params.kernelParams = kernel_args;
    emit_params.extra = nullptr;
    CHECK_CU(cuGraphExecKernelNodeSetParams(
        reinterpret_cast<CUgraphExec>(graph_exec),
        reinterpret_cast<CUgraphNode>(emit_node), &emit_params));
  }
  if (is_tok && map_node != 0) {
    CUDA_KERNEL_NODE_PARAMS map_params{};
    CHECK_CU(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(map_node),
                                        &map_params));
    TORCH_CHECK(map_params.kernelParams != nullptr &&
                    map_params.func == ukv_map_row_function(),
                "map_node is not a ukv_map_staging_token_indices_row_kernel");
    const int32_t* p0 =
        *static_cast<const int32_t* const*>(map_params.kernelParams[0]);
    const bool* p1 =
        *static_cast<const bool* const*>(map_params.kernelParams[1]);
    const bool* p2 =
        *static_cast<const bool* const*>(map_params.kernelParams[2]);
    const int32_t* p3 =
        *static_cast<const int32_t* const*>(map_params.kernelParams[3]);
    const int32_t* p4 =
        *static_cast<const int32_t* const*>(map_params.kernelParams[4]);
    const int32_t* p5 =
        *static_cast<const int32_t* const*>(map_params.kernelParams[5]);
    int p6 = *static_cast<const int*>(map_params.kernelParams[6]);
    int p7 = *static_cast<const int*>(map_params.kernelParams[7]);
    int32_t p8 = static_cast<int32_t>(staging_slot_base);
    int32_t* p9 = *static_cast<int32_t* const*>(map_params.kernelParams[9]);
    int32_t* p10 = *static_cast<int32_t* const*>(map_params.kernelParams[10]);
    FetchControl* p11 =
        *static_cast<FetchControl* const*>(map_params.kernelParams[11]);
    const unsigned long long* p12 =
        reinterpret_cast<const unsigned long long*>(masks_ptr);
    const int32_t* p13 = reinterpret_cast<const int32_t*>(rows_ptr);
    void* map_args[] = {&p0, &p1, &p2, &p3,  &p4,  &p5,  &p6,
                        &p7, &p8, &p9, &p10, &p11, &p12, &p13};
    map_params.kernelParams = map_args;
    map_params.extra = nullptr;
    CHECK_CU(cuGraphExecKernelNodeSetParams(
        reinterpret_cast<CUgraphExec>(graph_exec),
        reinterpret_cast<CUgraphNode>(map_node), &map_params));
  }
}

// Discover all detect_publish_map kernel nodes inside a captured CUDA graph,
// returning (layer_index, node_handle) pairs sorted by layer_index ascending.
std::vector<std::pair<int64_t, int64_t>> ukv_find_all_dpm_nodes(int64_t graph) {
  TORCH_CHECK(graph != 0, "null CUDA graph");
  size_t count = 0;
  CHECK_CUDA(
      cudaGraphGetNodes(reinterpret_cast<cudaGraph_t>(graph), nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  CHECK_CUDA(cudaGraphGetNodes(reinterpret_cast<cudaGraph_t>(graph),
                               nodes.data(), &count));
  std::vector<std::pair<int64_t, int64_t>> found;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    CHECK_CUDA(cudaGraphNodeGetType(node, &type));
    if (type != cudaGraphNodeTypeKernel) {
      continue;
    }
    CUDA_KERNEL_NODE_PARAMS params{};
    CHECK_CU(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node),
                                        &params));
    if (ukv_is_dpm_function(params.func)) {
      TORCH_CHECK(params.kernelParams != nullptr,
                  "detect_publish_map node missing params");
      const auto* args =
          static_cast<const UkvDetectPublishMapArgs*>(params.kernelParams[0]);
      found.emplace_back(static_cast<int64_t>(args->layer_index),
                         reinterpret_cast<int64_t>(node));
    }
  }
  std::sort(found.begin(), found.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  return found;
}

// Owns cached CUDA_KERNEL_NODE_PARAMS + UkvDetectPublishMapArgs snapshots for
// every detect_publish_map node inside a monolithic full-step CUDA graph.
// Updating all N layers before replay takes one Python->C++ call with zero
// per-step cuGraphKernelNodeGetParams queries.
class UkvDpmBatchUpdater {
 public:
  UkvDpmBatchUpdater(int64_t graph,
                     const std::vector<int64_t>& expected_layer_indices) {
    TORCH_CHECK(graph != 0, "null CUDA graph");
    size_t count = 0;
    CHECK_CUDA(cudaGraphGetNodes(reinterpret_cast<cudaGraph_t>(graph), nullptr,
                                 &count));
    std::vector<cudaGraphNode_t> nodes(count);
    CHECK_CUDA(cudaGraphGetNodes(reinterpret_cast<cudaGraph_t>(graph),
                                 nodes.data(), &count));
    std::unordered_map<int64_t, Entry> by_layer;
    for (cudaGraphNode_t node : nodes) {
      cudaGraphNodeType type;
      CHECK_CUDA(cudaGraphNodeGetType(node, &type));
      if (type != cudaGraphNodeTypeKernel) {
        continue;
      }
      CUDA_KERNEL_NODE_PARAMS params{};
      CHECK_CU(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node),
                                          &params));
      if (!ukv_is_dpm_function(params.func)) {
        continue;
      }
      TORCH_CHECK(params.kernelParams != nullptr,
                  "detect_publish_map node missing params");
      Entry e{};
      e.node = reinterpret_cast<CUgraphNode>(node);
      e.params = params;
      e.params.kernelParams = nullptr;
      e.params.extra = nullptr;
      e.args =
          *static_cast<const UkvDetectPublishMapArgs*>(params.kernelParams[0]);
      const int64_t lid = static_cast<int64_t>(e.args.layer_index);
      TORCH_CHECK(by_layer.find(lid) == by_layer.end(),
                  "duplicate detect_publish_map node for layer_index=", lid);
      by_layer.emplace(lid, e);
    }
    TORCH_CHECK(by_layer.size() == expected_layer_indices.size(),
                "full-step graph DPM node count mismatch: found ",
                by_layer.size(), " expected ", expected_layer_indices.size());
    entries_.reserve(expected_layer_indices.size());
    for (int64_t lid : expected_layer_indices) {
      auto it = by_layer.find(lid);
      TORCH_CHECK(it != by_layer.end(),
                  "full-step graph missing DPM node for layer_index=", lid);
      entries_.push_back(it->second);
    }
  }

  int64_t num_nodes() const { return static_cast<int64_t>(entries_.size()); }

  void update(int64_t graph_exec, const std::vector<int64_t>& fetch_seqs,
              const std::vector<int64_t>& staging_slot_bases,
              const std::vector<int64_t>& max_miss_pages,
              const std::vector<int64_t>& page_ids_capacities,
              const std::vector<int64_t>& masks_ptrs,
              const std::vector<int64_t>& whole_ptrs,
              const std::vector<int64_t>& mask_capacities,
              const std::vector<int64_t>& rows_ptrs,
              const std::vector<int64_t>& max_staging_rows,
              const std::vector<int64_t>& multi_fetch_seqs_flat,
              int64_t num_producers) {
    TORCH_CHECK(graph_exec != 0, "null CUDA graph_exec");
    const size_t n = entries_.size();
    TORCH_CHECK(fetch_seqs.size() == n && staging_slot_bases.size() == n &&
                    max_miss_pages.size() == n &&
                    page_ids_capacities.size() == n && masks_ptrs.size() == n &&
                    whole_ptrs.size() == n && mask_capacities.size() == n &&
                    rows_ptrs.size() == n && max_staging_rows.size() == n,
                "DpmBatchUpdater::update vector length mismatch");
    const bool has_multi = num_producers > 0;
    if (has_multi) {
      TORCH_CHECK(num_producers <= UKV_MAX_PRODUCERS,
                  "num_producers exceeds UKV_MAX_PRODUCERS");
      TORCH_CHECK(multi_fetch_seqs_flat.size() ==
                      n * static_cast<size_t>(num_producers),
                  "multi_fetch_seqs_flat length mismatch");
    }
    CUgraphExec exec = reinterpret_cast<CUgraphExec>(graph_exec);
    for (size_t i = 0; i < n; ++i) {
      Entry& e = entries_[i];
      e.args.fetch_seq = static_cast<uint32_t>(fetch_seqs[i]);
      if (has_multi) {
        const size_t base = i * static_cast<size_t>(num_producers);
        for (int p = 0; p < static_cast<int>(num_producers); ++p) {
          e.args.multi_fetch_seqs[p] =
              static_cast<uint32_t>(multi_fetch_seqs_flat[base + p]);
        }
      }
      e.args.staging_slot_base = static_cast<uint32_t>(staging_slot_bases[i]);
      e.args.max_miss_pages = static_cast<int>(std::min<int64_t>(
          {max_miss_pages[i] == 0 ? int64_t{UKV_MAX_MISS_PAGES}
                                  : max_miss_pages[i],
           int64_t{UKV_MAX_MISS_PAGES}, page_ids_capacities[i]}));
      e.args.masks_out = reinterpret_cast<unsigned long long*>(masks_ptrs[i]);
      e.args.whole_out = reinterpret_cast<uint8_t*>(whole_ptrs[i]);
      e.args.mask_capacity = masks_ptrs[i] != 0 ? mask_capacities[i] : 0;
      e.args.rows_out = reinterpret_cast<int32_t*>(rows_ptrs[i]);
      e.args.max_staging_rows = rows_ptrs[i] != 0 ? max_staging_rows[i] : 0;
      void* kernel_args[] = {&e.args};
      e.params.kernelParams = kernel_args;
      e.params.extra = nullptr;
      CHECK_CU(cuGraphExecKernelNodeSetParams(exec, e.node, &e.params));
    }
  }

 private:
  struct Entry {
    CUgraphNode node;
    CUDA_KERNEL_NODE_PARAMS params;
    UkvDetectPublishMapArgs args;
  };
  std::vector<Entry> entries_;
};

void ukv_wait_request_slot(int64_t control_ptr, int64_t timeout_iters) {
  TORCH_CHECK(control_ptr != 0, "control_ptr must be non-zero");
  ukv_wait_request_slot_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<FetchControl*>(control_ptr),
      static_cast<int>(timeout_iters));
  CHECK_CUDA(cudaGetLastError());
}

// The whole slot-wait choreography as one host call: order the side stream
// behind the main stream's queued work, spin there, then order the main
// stream behind the spin. Doing this from Python costs six stream/event API
// crossings (~80us host time per layer); here it is one pybind call and the
// host never blocks. The events live here because torch.cuda.Event handles
// are lazily created and cannot be shared before their first record. The
// decode worker is single-device, so a process-static pair is safe; enqueues
// are host-serialized, so re-recording across calls keeps generation order.
void ukv_wait_request_slot_ordered(int64_t control_ptr, int64_t main_stream,
                                   int64_t side_stream, int64_t timeout_iters) {
  TORCH_CHECK(control_ptr != 0, "control_ptr must be non-zero");
  static cudaEvent_t join_event = nullptr;
  static cudaEvent_t ready_event = nullptr;
  if (join_event == nullptr) {
    CHECK_CUDA(cudaEventCreateWithFlags(&join_event, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ready_event, cudaEventDisableTiming));
  }
  cudaStream_t main_s = reinterpret_cast<cudaStream_t>(main_stream);
  cudaStream_t side_s = reinterpret_cast<cudaStream_t>(side_stream);
  CHECK_CUDA(cudaEventRecord(join_event, main_s));
  CHECK_CUDA(cudaStreamWaitEvent(side_s, join_event, 0));
  ukv_wait_request_slot_kernel<<<1, 1, 0, side_s>>>(
      reinterpret_cast<FetchControl*>(control_ptr),
      static_cast<int>(timeout_iters));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaEventRecord(ready_event, side_s));
  CHECK_CUDA(cudaStreamWaitEvent(main_s, ready_event, 0));
}

void ukv_wait_completion(int64_t control_ptr, int64_t fetch_seq,
                         int64_t timeout_iters, int64_t debug_ptr) {
  TORCH_CHECK(control_ptr != 0, "control_ptr must be non-zero");
  ukv_wait_completion_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<FetchControl*>(control_ptr),
      static_cast<uint32_t>(fetch_seq), static_cast<int>(timeout_iters),
      reinterpret_cast<uint64_t*>(debug_ptr));
  CHECK_CUDA(cudaGetLastError());
}

// Process-static events for the publish -> completion-wait -> fetch-done
// chain. torch.cuda.Event handles are lazily created and cannot be shared
// with C++ before their first record, so the chain's events live here; the
// decode worker is single-session, and enqueues are host-serialized, so
// re-recording across fetches keeps generation order.
static cudaEvent_t ukv_published_event() {
  static cudaEvent_t event = nullptr;
  if (event == nullptr) {
    CHECK_CUDA(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  }
  return event;
}

static cudaEvent_t ukv_fetch_done_event() {
  static cudaEvent_t event = nullptr;
  if (event == nullptr) {
    CHECK_CUDA(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  }
  return event;
}

void ukv_record_published(int64_t main_stream) {
  CHECK_CUDA(cudaEventRecord(ukv_published_event(),
                             reinterpret_cast<cudaStream_t>(main_stream)));
}

// The whole completion-wait choreography as one host call: the side stream
// waits for the publish event, spins on completion_seq there, and records
// the done event the main stream later orders remote attention behind.
// Replaces five Python-level stream/event crossings (~64us per layer).
void ukv_wait_completion_ordered(int64_t control_ptr, int64_t side_stream,
                                 int64_t fetch_seq, int64_t timeout_iters,
                                 int64_t debug_ptr) {
  TORCH_CHECK(control_ptr != 0, "control_ptr must be non-zero");
  cudaStream_t side_s = reinterpret_cast<cudaStream_t>(side_stream);
  CHECK_CUDA(cudaStreamWaitEvent(side_s, ukv_published_event(), 0));
  ukv_wait_completion_kernel<<<1, 1, 0, side_s>>>(
      reinterpret_cast<FetchControl*>(control_ptr),
      static_cast<uint32_t>(fetch_seq), static_cast<int>(timeout_iters),
      reinterpret_cast<uint64_t*>(debug_ptr));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaEventRecord(ukv_fetch_done_event(), side_s));
}

void ukv_wait_fetch_done(int64_t main_stream) {
  CHECK_CUDA(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(main_stream),
                                 ukv_fetch_done_event(), 0));
}

void ukv_wait_completion_stream(int64_t control_ptr, int64_t request_ptr,
                                int64_t timeout_iters) {
  TORCH_CHECK(control_ptr != 0, "control_ptr must be non-zero");
  TORCH_CHECK(request_ptr != 0, "request_ptr must be non-zero");
  ukv_wait_completion_in_graph_kernel<<<1, 1, 0,
                                        at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<FetchControl*>(control_ptr),
      reinterpret_cast<const FetchRequest*>(request_ptr),
      static_cast<int>(timeout_iters));
  CHECK_CUDA(cudaGetLastError());
}

void ukv_wait_completion_multi_stream(const std::vector<int64_t>& control_ptrs,
                                      const std::vector<int64_t>& request_ptrs,
                                      int64_t timeout_iters) {
  const int n_prod = static_cast<int>(control_ptrs.size());
  TORCH_CHECK(n_prod >= 1 && n_prod <= UKV_MAX_PRODUCERS,
              "control_ptrs size must be in [1, ", UKV_MAX_PRODUCERS, "]");
  TORCH_CHECK(static_cast<int>(request_ptrs.size()) == n_prod,
              "request_ptrs size must match control_ptrs size");
  UkvMultiWaitArgs w{};
  w.num_producers = n_prod;
  w.timeout_iters = static_cast<int>(timeout_iters);
  for (int p = 0; p < UKV_MAX_PRODUCERS; ++p) {
    w.controls[p] = nullptr;
    w.requests[p] = nullptr;
  }
  for (int p = 0; p < n_prod; ++p) {
    w.controls[p] = reinterpret_cast<FetchControl*>(control_ptrs[p]);
    w.requests[p] = reinterpret_cast<const FetchRequest*>(request_ptrs[p]);
  }
  ukv_wait_completion_multi_in_graph_kernel<<<
      1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(w);
  CHECK_CUDA(cudaGetLastError());
}

// Host side of the wait-kernel timing ring. Copies run on a private
// non-blocking stream with the GIL released: the legacy default stream would
// serialize behind the worker's stream, which can hold a spin node waiting on
// a fetch that another host thread has yet to publish.
static cudaStream_t ukv_wait_timing_stream(int64_t device) {
  static std::mutex mutex;
  static std::array<cudaStream_t, 64> streams{};
  TORCH_CHECK(device >= 0 && device < 64, "bad device ", device);
  std::lock_guard<std::mutex> lock(mutex);
  if (streams[device] == nullptr) {
    CHECK_CUDA(
        cudaStreamCreateWithFlags(&streams[device], cudaStreamNonBlocking));
  }
  return streams[device];
}

py::tuple ukv_wait_timing_layout() {
  return py::make_tuple(static_cast<int64_t>(UKV_WAIT_TIMING_CAPACITY),
                        static_cast<int64_t>(sizeof(UkvWaitTimingRecord)));
}

void ukv_wait_timing_set_enabled(int64_t device, bool enabled) {
  py::gil_scoped_release release;
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  cudaStream_t stream = ukv_wait_timing_stream(device);
  const uint32_t value = enabled ? 1u : 0u;
  CHECK_CUDA(cudaMemcpyToSymbolAsync(g_ukv_wait_timing_enabled, &value,
                                     sizeof(value), 0, cudaMemcpyHostToDevice,
                                     stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

int64_t ukv_wait_timing_cursor(int64_t device) {
  py::gil_scoped_release release;
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  cudaStream_t stream = ukv_wait_timing_stream(device);
  unsigned long long value = 0;
  CHECK_CUDA(cudaMemcpyFromSymbolAsync(&value, g_ukv_wait_timing_cursor,
                                       sizeof(value), 0, cudaMemcpyDeviceToHost,
                                       stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  return static_cast<int64_t>(value);
}

// Raw ring slots [first_slot, first_slot + num_slots); the caller unwraps the
// ring and keeps a slot only if its stamp equals sequence + 1.
py::bytes ukv_wait_timing_read(int64_t device, int64_t first_slot,
                               int64_t num_slots) {
  TORCH_CHECK(first_slot >= 0 && num_slots >= 0 &&
                  first_slot + num_slots <=
                      static_cast<int64_t>(UKV_WAIT_TIMING_CAPACITY),
              "wait timing slots out of range");
  std::string out(static_cast<size_t>(num_slots) * sizeof(UkvWaitTimingRecord),
                  '\0');
  if (num_slots > 0) {
    py::gil_scoped_release release;
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = ukv_wait_timing_stream(device);
    CHECK_CUDA(cudaMemcpyFromSymbolAsync(
        out.data(), g_ukv_wait_timing_ring, out.size(),
        static_cast<size_t>(first_slot) * sizeof(UkvWaitTimingRecord),
        cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
  }
  return py::bytes(out);
}

// Fetch-landed edge for a consumer on an arbitrary stream. The staging bytes
// are written by the *peer process's* persistent kernel over IPC, so no event
// of ours can express "the copy finished": that kernel is on no stream of
// ours and never exits. Polling the shared completion_seq is the only device
// side expression of the edge, which is why this is a spin and not an event.
//
// The C-linkage twin below hands the address to the admission extension (a
// separate .so that cannot link this one): its worker thread needs the same
// edge on its own stream so the staging->persistent copies order behind the
// fetch directly, instead of behind the attention that also reads staging.
// A plain function pointer keeps that call GIL-free and link-free.
void ukv_wait_completion_on_stream(int64_t control_ptr, int64_t fetch_seq,
                                   int64_t timeout_iters, int64_t stream_ptr) {
  TORCH_CHECK(control_ptr != 0, "control_ptr must be non-zero");
  ukv_wait_completion_kernel<<<1, 1, 0,
                               reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
      reinterpret_cast<FetchControl*>(control_ptr),
      static_cast<uint32_t>(fetch_seq), static_cast<int>(timeout_iters),
      nullptr);
  CHECK_CUDA(cudaGetLastError());
}

extern "C" void ukv_wait_completion_on_stream_c(int64_t control_ptr,
                                                int64_t fetch_seq,
                                                int64_t timeout_iters,
                                                int64_t stream_ptr) {
  ukv_wait_completion_on_stream(control_ptr, fetch_seq, timeout_iters,
                                stream_ptr);
}

// Address of the C-linkage waiter, for the admission extension to call
// through. Returned as an integer because the two extensions share no
// headers; the signature is fixed by contract:
//   void(int64_t control_ptr, int64_t fetch_seq, int64_t timeout_iters,
//        int64_t stream_ptr)
int64_t ukv_completion_waiter_address() {
  return reinterpret_cast<int64_t>(&ukv_wait_completion_on_stream_c);
}

void ukv_snapshot_control(int64_t control_ptr, int64_t pinned_ptr) {
  TORCH_CHECK(control_ptr != 0, "control_ptr must be non-zero");
  TORCH_CHECK(pinned_ptr != 0, "pinned_ptr must be non-zero");
  // Async D2H into pinned host memory on the calling stream: capturable as a
  // CUDA-graph memcpy node, and stream-ordered behind the completion spin so
  // the host reads a coherent post-fetch view of the fault fields.
  CHECK_CUDA(cudaMemcpyAsync(reinterpret_cast<void*>(pinned_ptr),
                             reinterpret_cast<void*>(control_ptr),
                             sizeof(FetchControl), cudaMemcpyDeviceToHost,
                             at::cuda::getCurrentCUDAStream()));
}

std::vector<int64_t> ukv_read_control(int64_t control_ptr) {
  TORCH_CHECK(control_ptr != 0, "control_ptr must be non-zero");
  FetchControl host{};
  CHECK_CUDA(cudaMemcpy(&host, reinterpret_cast<void*>(control_ptr),
                        sizeof(host), cudaMemcpyDeviceToHost));
  return {static_cast<int64_t>(host.request_ready),
          static_cast<int64_t>(host.completion_seq),
          static_cast<int64_t>(host.fault_code),
          static_cast<int64_t>(host.fault_detail)};
}

std::vector<int64_t> ukv_read_wb_control(int64_t control_ptr) {
  TORCH_CHECK(control_ptr != 0, "control_ptr must be non-zero");
  FetchControl host{};
  CHECK_CUDA(cudaMemcpy(&host, reinterpret_cast<void*>(control_ptr),
                        sizeof(host), cudaMemcpyDeviceToHost));
  return {static_cast<int64_t>(host.wb_push_seq),
          static_cast<int64_t>(host.wb_consumed_seq),
          static_cast<int64_t>(host.fault_code),
          static_cast<int64_t>(host.fault_detail)};
}

__global__ void ukv_wait_wb_drained_kernel(FetchControl* __restrict__ control,
                                           int timeout_iters) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const uint32_t target = ukv_acquire_load_u32(&control->wb_push_seq);
  if (target == 0u) return;
  int iter = 0;
  while (true) {
    const uint32_t consumed = ukv_acquire_load_u32(&control->wb_consumed_seq);
    if (ukv_completion_reached(consumed, target)) {
      return;
    }
    if (ukv_acquire_load_u32(
            reinterpret_cast<const uint32_t*>(&control->fault_code)) !=
        static_cast<uint32_t>(UKV_FAULT_NONE)) {
      return;
    }
    if (timeout_iters > 0 && ++iter >= timeout_iters) {
      ukv_raise_fault(control, UKV_FAULT_DECODE_COMPLETION_TIMEOUT,
                      static_cast<int32_t>(target));
      return;
    }
    __nanosleep(64);
  }
}

void ukv_wait_wb_drained(int64_t control_ptr, int64_t timeout_iters) {
  TORCH_CHECK(control_ptr != 0, "control_ptr must be non-zero");
  ukv_wait_wb_drained_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<FetchControl*>(control_ptr),
      static_cast<int>(timeout_iters));
  CHECK_CUDA(cudaGetLastError());
}

// Phase 1 standalone GPU push kernel: pushes [entry_count] victim pages from
// Decode HBM into P-local UkvWritebackPushRing over NVLink and rings doorbell.
__global__ void ukv_push_wb_slot_kernel(
    UkvWritebackPushRing* __restrict__ wb_ring,
    FetchControl* __restrict__ control, uint32_t layer_index,
    uint32_t required_fetch_seq, uint32_t entry_count,
    const int64_t* __restrict__ entries_i64,  // [entry_count, 4]: req_id, gen, vic_lp, inc_lp
    const uint8_t* __restrict__ payloads,     // [entry_count, UKV_WB_PUSH_PAGE_BYTES]
    uint32_t payload_bytes, uint32_t* __restrict__ done_counter) {
  __shared__ uint32_t s_wb_seq;
  if (threadIdx.x == 0) {
    const uint32_t prev_seq = control->wb_push_seq;
    const uint32_t next_seq = prev_seq + 1u;
    if (blockIdx.x == 0) {
      while ((next_seq - ukv_acquire_load_u32(&control->wb_consumed_seq)) >
             static_cast<uint32_t>(UKV_WB_PUSH_RING_SLOTS)) {
        if (control->fault_code != UKV_FAULT_NONE) break;
        __nanosleep(32);
      }
      ukv_release_gpu_store_u32(done_counter + 1, next_seq);
    } else {
      while (ukv_acquire_gpu_load_u32(done_counter + 1) < next_seq) {
        __nanosleep(16);
      }
    }
    s_wb_seq = next_seq;
  }
  __syncthreads();

  const uint32_t next_seq = s_wb_seq;
  const uint32_t slot_idx = (next_seq - 1u) & UKV_WB_PUSH_RING_MASK;
  UkvWbPushSlot* const slot = &wb_ring->slots[slot_idx];
  const uint32_t n_vecs = payload_bytes >> 4;

  for (uint32_t e = blockIdx.x; e < entry_count; e += gridDim.x) {
    if (threadIdx.x == 0) {
      UkvWbPushEntry ent{};
      ent.prefill_request_id = static_cast<uint64_t>(entries_i64[e * 4 + 0]);
      ent.request_generation = static_cast<uint32_t>(entries_i64[e * 4 + 1]);
      ent.victim_logical_page_id = static_cast<uint32_t>(entries_i64[e * 4 + 2]);
      ent.incoming_logical_page_id =
          static_cast<uint32_t>(entries_i64[e * 4 + 3]);
      slot->entries[e] = ent;
    }
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(
        payloads + static_cast<size_t>(e) * payload_bytes);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(
        slot->payloads + static_cast<size_t>(e) * UKV_WB_PUSH_PAGE_BYTES);
    for (uint32_t v = threadIdx.x; v < n_vecs; v += blockDim.x) {
      dst[v] = src[v];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    ukv_fence_acq_rel_sys();
    const uint32_t arrived = ukv_acq_rel_gpu_add_u32(done_counter, 1u) + 1u;
    if (arrived == gridDim.x) {
      *done_counter = 0u;
      slot->layer_index = layer_index;
      slot->entry_count = entry_count;
      slot->required_fetch_seq = required_fetch_seq;
      control->wb_push_seq = next_seq;
      ukv_fence_acq_rel_sys();
      ukv_release_store_u32(&slot->publish_seq, next_seq);
    }
  }
}

void ukv_push_wb_slot(int64_t wb_ring_ptr, int64_t control_ptr,
                      int64_t layer_index, int64_t required_fetch_seq,
                      const torch::Tensor& entries_i64,
                      const torch::Tensor& payloads_u8,
                      const torch::Tensor& scratch_u32, int64_t num_ctas) {
  TORCH_CHECK(wb_ring_ptr != 0 && control_ptr != 0,
              "wb_ring_ptr and control_ptr must be non-zero");
  TORCH_CHECK(entries_i64.is_cuda() && entries_i64.is_contiguous() &&
                  entries_i64.scalar_type() == torch::kInt64 &&
                  entries_i64.dim() == 2 && entries_i64.size(1) == 4,
              "entries_i64 must be CUDA contiguous int64 [N, 4]");
  const int64_t n = entries_i64.size(0);
  TORCH_CHECK(n >= 0 && n <= UKV_WB_PUSH_MAX_ENTRIES,
              "entry_count out of range: ", n);
  TORCH_CHECK(payloads_u8.is_cuda() && payloads_u8.is_contiguous() &&
                  payloads_u8.scalar_type() == torch::kUInt8 &&
                  payloads_u8.dim() == 2 && payloads_u8.size(0) == n &&
                  payloads_u8.size(1) <=
                      static_cast<int64_t>(UKV_WB_PUSH_PAGE_BYTES) &&
                  (payloads_u8.size(1) % 16) == 0,
              "payloads_u8 must be CUDA contiguous uint8 [N, page_bytes]");
  TORCH_CHECK(scratch_u32.is_cuda() && scratch_u32.is_contiguous() &&
                  scratch_u32.numel() >= 2,
              "scratch_u32 must be CUDA tensor with >= 2 int32 elements");
  const int ctas =
      static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(num_ctas, 16)));
  ukv_push_wb_slot_kernel<<<ctas, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<UkvWritebackPushRing*>(wb_ring_ptr),
      reinterpret_cast<FetchControl*>(control_ptr),
      static_cast<uint32_t>(layer_index),
      static_cast<uint32_t>(required_fetch_seq), static_cast<uint32_t>(n),
      entries_i64.data_ptr<int64_t>(), payloads_u8.data_ptr<uint8_t>(),
      static_cast<uint32_t>(payloads_u8.size(1)),
      reinterpret_cast<uint32_t*>(scratch_u32.data_ptr<int32_t>()));
  CHECK_CUDA(cudaGetLastError());
}

void ukv_publish_writeback_descriptor(
    int64_t descriptor_ptr, int64_t descriptor_slots, int64_t descriptor_slot,
    int64_t layer_index, int64_t required_fetch_seq, int64_t writeback_seq,
    const torch::Tensor& entries, int64_t stream_ptr) {
  ukv_writeback::validate_descriptor(descriptor_ptr, descriptor_slots,
                                     descriptor_slot, layer_index,
                                     required_fetch_seq, writeback_seq);
  TORCH_CHECK(
      entries.device().is_cpu() && entries.is_contiguous() &&
          entries.scalar_type() == torch::kInt64 && entries.dim() == 2 &&
          entries.size(1) == 5 && entries.size(0) > 0 &&
          entries.size(0) <= UKV_WRITEBACK_MAX_ENTRIES,
      "entries must be a contiguous CPU int64 [1..max_entries, 5] tensor");

  WritebackDescriptor* descriptor =
      reinterpret_cast<WritebackDescriptor*>(descriptor_ptr) + descriptor_slot;
  WritebackDescriptor host{};
  host.entry_count = static_cast<uint32_t>(entries.size(0));
  host.layer_index = static_cast<uint32_t>(layer_index);
  host.writeback_seq = static_cast<uint64_t>(writeback_seq);
  host.required_fetch_seq = static_cast<uint64_t>(required_fetch_seq);
  const auto* source = entries.const_data_ptr<int64_t>();
  for (int64_t i = 0; i < entries.size(0); ++i) {
    host.entries[i] = ukv_writeback::make_entry(source + i * 5);
  }

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  // Preserve the compatibility path's pageable H2D staging behavior. The
  // native worker instead owns immutable pinned payloads until GPU retirement.
  ukv_writeback::publish(descriptor, host, stream);
}

std::vector<std::vector<int64_t>> ukv_read_writeback_descriptors(
    int64_t descriptor_ptr, int64_t descriptor_slots) {
  TORCH_CHECK(descriptor_ptr != 0 && descriptor_slots > 0,
              "invalid writeback descriptor region");
  auto* descriptors = reinterpret_cast<WritebackDescriptor*>(descriptor_ptr);
  std::vector<std::vector<int64_t>> result;
  result.reserve(static_cast<size_t>(descriptor_slots));
  for (int64_t i = 0; i < descriptor_slots; ++i) {
    WritebackDescriptor host{};
    CHECK_CUDA(cudaMemcpy(&host, descriptors + i, sizeof(host),
                          cudaMemcpyDeviceToHost));
    result.push_back({static_cast<int64_t>(host.ready),
                      static_cast<int64_t>(host.writeback_seq),
                      static_cast<int64_t>(host.completion_seq),
                      static_cast<int64_t>(host.fault_code),
                      static_cast<int64_t>(host.fault_detail),
                      static_cast<int64_t>(host.required_fetch_seq),
                      static_cast<int64_t>(host.layer_index)});
  }
  return result;
}

// ---------------------------------------------------------------------------
// Host: prefill-side persistent worker (§5, §8, §9, §15)
// ---------------------------------------------------------------------------

namespace {

struct UkvWorker {
  bool running = false;
  bool conserve_pool = false;
  int prefill_device = -1;
  int decode_device = -1;
  cudaStream_t stream = nullptr;
  cudaStream_t writeback_stream = nullptr;
  cudaStream_t mark_stream = nullptr;
  cudaStream_t ctrl_stream = nullptr;

  FetchRequest* request = nullptr;   // shared with decode
  FetchControl* control = nullptr;   // shared with decode
  FetchRequest* snapshot = nullptr;  // prefill-private
  UkvRequestSlot* slots = nullptr;
  int32_t* block_rows = nullptr;
  uint32_t* row_epochs = nullptr;
  uint32_t* layer_locks = nullptr;
  int64_t block_row_capacity = 0;
  int32_t max_pages_per_request = 0;
  int32_t num_slots = 0;
  // Conservation row arena: row metadata is proportional to live requests,
  // not to request-table capacity. Each installed request claims one chunk of
  // [num_layers, max_pages] rows and returns it at removal; a full arena
  // fails the install before any ownership transfer.
  std::vector<int32_t> free_row_chunks;
  std::vector<int32_t> slot_row_chunks;
  int64_t row_chunk_rows = 0;
  int64_t row_chunks_total = 0;
  int64_t row_chunks_high_water = 0;

  uint64_t* layer_offsets = nullptr;
  int num_layers = 0;
  int32_t* stop_flag = nullptr;
  uint32_t* next_page_index = nullptr;
  uint32_t* snapshot_seq = nullptr;
  uint32_t* done_count = nullptr;
  uint64_t* debug_times =
      nullptr;  // UKV_DEBUG_TIMING cycle counters (prefill-local)
  uint64_t* debug_consumer = nullptr;  // cross-GPU stamps (decode-local)
  UkvWritebackTimingRecord* writeback_timing_records = nullptr;
  UkvWritebackTimingSlot* writeback_timing_slots = nullptr;
  UkvWritebackTimingCounts* writeback_timing_counts = nullptr;
  uint32_t* writeback_timing_ready = nullptr;
  UkvWritebackTimingRecord* writeback_timing_host_records = nullptr;
  uint32_t* writeback_timing_host_ready = nullptr;
  UkvWritebackTimingCounts* writeback_timing_host_counts = nullptr;
  cudaStream_t writeback_timing_stream = nullptr;
  uint32_t writeback_timing_capacity = 0;

  uint8_t* packed_base = nullptr;
  uint64_t packed_bytes = 0;
  WritebackDescriptor* writeback_descriptors = nullptr;
  uint64_t writeback_descriptor_bytes = 0;
  uint32_t writeback_descriptor_slots = 0;
  uint32_t writeback_entries_per_descriptor = 0;
  uint8_t* writeback_scratch = nullptr;
  uint64_t writeback_scratch_bytes = 0;
  uint8_t* staging_base = nullptr;
  uint64_t staging_bytes = 0;
  uint64_t frame_stride_bytes = 0;
  uint32_t payload_bytes = 0;
  uint32_t destination_slot_bytes = 0;
  UkvRowLayout row_layout{};
  int masked_layout = UKV_MASKED_NONE;
  bool token_rows = false;

  // Producer APC eviction ring; nullptr disables reporting entirely.
  int32_t* swapped_block_ring = nullptr;
  uint32_t swapped_block_ring_capacity = 0;

  int use_tma = 0;
  uint32_t tma_tile_columns = 0;
#if defined(UKV_ENABLE_TMA)
  CUtensorMap* source_descriptors = nullptr;
  CUtensorMap* staging_descriptor = nullptr;
#endif

  // Multi-consumer NVLS hardware multicast fields (Route 2).
  int nvls_num_consumers = 0;
  uint32_t* nvls_dispatch_mode = nullptr;
  uint32_t* nvls_fetch_seqs = nullptr;
  uint64_t* nvls_stats = nullptr;
  UkvNvlsTraceRecord* nvls_trace_ring = nullptr;
  uint64_t* nvls_trace_cursor = nullptr;
  uint64_t nvls_trace_capacity = 0;
  uint32_t* nvls_clock_req = nullptr;
  uint64_t* nvls_clock_val = nullptr;
  int64_t nvls_init_host_ns = 0;
  uint64_t nvls_init_gpu_ns = 0;
  UkvPushRing* push_ring = nullptr;
  uint32_t* nvls_slot_next_page = nullptr;
  uint32_t* nvls_slot_done_count = nullptr;
  uint32_t* nvls_slot_total_rows = nullptr;
  uint64_t* nvls_slot_copy_start = nullptr;
  // Phase 1 shared 4-CTA writeback push ring + coordination state.
  UkvWritebackPushRing* wb_push_ring = nullptr;
  uint64_t* nvls_wb_dispatch_word = nullptr;
  uint32_t* nvls_wb_window_done = nullptr;
  uint32_t* nvls_completed_fetch_seq = nullptr;
  uint64_t* nvls_wb_stats = nullptr;

  // Array-position LRU: the slot index *is* the identity, so eviction is a
  // position choice and no separate handle namespace is needed.
  std::unordered_map<uint64_t, int32_t> installed;
  std::vector<uint64_t> slot_ids;
  std::vector<uint64_t> slot_stamps;
  uint64_t stamp = 0;
};

struct UkvWritebackTimingSnapshot {
  int prefill_device = -1;
  int decode_device = -1;
  uint32_t payload_bytes = 0;
  uint32_t capacity = 0;
  bool final = false;
  UkvWritebackTimingCounts counts{};
  std::vector<UkvWritebackTimingRecord> records;
};

constexpr int UKV_MAX_HOST_SLOTS = 8;
UkvWorker g_workers[UKV_MAX_HOST_SLOTS];
UkvWritebackTimingSnapshot g_writeback_timing_snapshots[UKV_MAX_HOST_SLOTS];
thread_local int g_active_worker_slot = 0;
#define g_worker (g_workers[g_active_worker_slot])
#define g_writeback_timing_snapshot \
  (g_writeback_timing_snapshots[g_active_worker_slot])
std::mutex g_worker_mutex;

struct UkvHostArena {
  uint8_t* base = nullptr;
  size_t capacity = 0;
  size_t offset = 0;
  int device = -1;
};
UkvHostArena g_host_arena;

static void ukv_ensure_host_arena(int device, size_t min_bytes) {
  if (g_host_arena.base != nullptr) return;
  const size_t arena_bytes = std::max(min_bytes, size_t{512ull * 1024 * 1024});
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  CHECK_CUDA(cudaMalloc(&g_host_arena.base, arena_bytes));
  g_host_arena.capacity = arena_bytes;
  g_host_arena.offset = 0;
  g_host_arena.device = device;
}

template <typename T>
static void ukv_arena_alloc(T** ptr, size_t bytes) {
  const size_t aligned = (bytes + 255u) & ~size_t{255u};
  TORCH_CHECK(g_host_arena.base != nullptr &&
                  g_host_arena.offset + aligned <= g_host_arena.capacity,
              "UKV host arena exhausted: need ", aligned, " bytes (used ",
              g_host_arena.offset, " / ", g_host_arena.capacity, ")");
  *ptr = reinterpret_cast<T*>(g_host_arena.base + g_host_arena.offset);
  g_host_arena.offset += aligned;
}

static bool ukv_in_host_arena(const void* ptr) {
  if (g_host_arena.base == nullptr || ptr == nullptr) return false;
  const auto* p = static_cast<const uint8_t*>(ptr);
  return p >= g_host_arena.base &&
         p < g_host_arena.base + g_host_arena.capacity;
}

void ukv_set_active_worker_slot(int64_t slot) {
  TORCH_CHECK(slot >= 0 && slot < UKV_MAX_HOST_SLOTS,
              "worker slot must be in [0, ", UKV_MAX_HOST_SLOTS, ")");
  g_active_worker_slot = static_cast<int>(slot);
}

// Caller holds g_worker_mutex. Only the independent copy stream is waited on.
void ukv_collect_writeback_timing(bool stopped) {
  auto& snapshot = g_writeback_timing_snapshot;
  snapshot.final = stopped;
  const size_t capacity = g_worker.writeback_timing_capacity;
  if (capacity == 0) return;
  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(g_worker.prefill_device));
  const auto stream = g_worker.writeback_timing_stream;
  auto* host_records = g_worker.writeback_timing_host_records;
  auto* host_ready = g_worker.writeback_timing_host_ready;
  auto* host_counts = g_worker.writeback_timing_host_counts;
  snapshot.records.clear();
  if (stopped) {
    CHECK_CUDA(cudaMemcpyAsync(host_counts, g_worker.writeback_timing_counts,
                               sizeof(*host_counts), cudaMemcpyDeviceToHost,
                               stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    const size_t count = static_cast<size_t>(
        std::min<uint64_t>(host_counts->observed, capacity));
    if (count != 0) {
      CHECK_CUDA(cudaMemcpyAsync(
          host_records, g_worker.writeback_timing_records,
          count * sizeof(*host_records), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      snapshot.records.assign(host_records, host_records + count);
    }
  } else {
    CHECK_CUDA(cudaMemcpyAsync(host_ready, g_worker.writeback_timing_ready,
                               capacity * sizeof(*host_ready),
                               cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    // The first copy selects immutable records; never copy an unpublished one.
    for (size_t begin = 0; begin < capacity;) {
      if (host_ready[begin] != 1u) {
        ++begin;
        continue;
      }
      size_t end = begin + 1;
      while (end < capacity && host_ready[end] == 1u) ++end;
      CHECK_CUDA(cudaMemcpyAsync(host_records + begin,
                                 g_worker.writeback_timing_records + begin,
                                 (end - begin) * sizeof(*host_records),
                                 cudaMemcpyDeviceToHost, stream));
      begin = end;
    }
    CHECK_CUDA(cudaMemcpyAsync(host_counts, g_worker.writeback_timing_counts,
                               sizeof(*host_counts), cudaMemcpyDeviceToHost,
                               stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < capacity; ++i) {
      if (host_ready[i] == 1u) snapshot.records.push_back(host_records[i]);
    }
  }
  snapshot.counts = *host_counts;
}

// Most page slots (each with its mbarrier) the persistent kernel's dynamic
// shared memory holds next to its static allocation, capped at
// UKV_PIPELINE_SLOTS.
uint32_t ukv_fit_pipeline_slots(size_t slot_pitch, bool timing, int device) {
  int optin = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(
      &optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  cudaFuncAttributes attr{};
  CHECK_CUDA(cudaFuncGetAttributes(
      &attr, timing ? reinterpret_cast<const void*>(
                          &ukv_peer_fetch_persistent_kernel<true, false>)
                    : reinterpret_cast<const void*>(
                          &ukv_peer_fetch_persistent_kernel<false, false>)));
  const size_t limit = static_cast<size_t>(optin);
  const size_t available =
      limit > attr.sharedSizeBytes ? limit - attr.sharedSizeBytes : 0;
  return static_cast<uint32_t>(std::min<size_t>(
      UKV_PIPELINE_SLOTS, available / (slot_pitch + sizeof(uint64_t))));
}

template <bool Timing, bool CandidateEngine, int MaskedLayout = UKV_MASKED_NONE>
void ukv_launch_persistent_instance(const UkvPersistentArgs& args, int blocks,
                                    int threads, size_t shared_bytes,
                                    cudaStream_t stream) {
  const void* kernel = reinterpret_cast<const void*>(
      &ukv_peer_fetch_persistent_kernel<Timing, CandidateEngine, MaskedLayout>);
  if (shared_bytes > 48 * 1024) {
    CHECK_CUDA(cudaFuncSetAttribute(kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(shared_bytes)));
  }
  ukv_peer_fetch_persistent_kernel<Timing, CandidateEngine, MaskedLayout>
      <<<blocks, threads, shared_bytes, stream>>>(args);
  CHECK_CUDA(cudaGetLastError());
}

template <bool Timing>
void ukv_launch_persistent(const UkvPersistentArgs& args, int blocks,
                           int threads, size_t shared_bytes,
                           cudaStream_t stream) {
  if (args.copy_mode == 9 && args.masked_layout == UKV_MASKED_DSV4) {
    ukv_launch_persistent_instance<Timing, true, UKV_MASKED_DSV4>(
        args, blocks, threads, shared_bytes, stream);
  } else if (args.copy_mode == 9 &&
             args.masked_layout == UKV_MASKED_DSV4_CANDIDATE) {
    ukv_launch_persistent_instance<Timing, true, UKV_MASKED_DSV4_CANDIDATE>(
        args, blocks, threads, shared_bytes, stream);
  } else if (args.copy_mode == 9) {
    ukv_launch_persistent_instance<Timing, true, UKV_MASKED_MLA>(
        args, blocks, threads, shared_bytes, stream);
  } else if (args.copy_mode == 8) {
    ukv_launch_persistent_instance<Timing, true>(args, blocks, threads,
                                                 shared_bytes, stream);
  } else {
    ukv_launch_persistent_instance<Timing, false>(args, blocks, threads,
                                                  shared_bytes, stream);
  }
}

uint64_t ukv_gcd(uint64_t a, uint64_t b) {
  while (b != 0) {
    const uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

// A 2D TMA box must tile both source and destination exactly, so the tile width
// has to divide the payload and every stride that positions it, and the row
// count that follows has to fit the 256-row box limit. Making the box exactly
// one page tall is what removes any partial-tile tail from the copy.
uint32_t ukv_pick_tma_tile_columns(uint64_t payload_bytes,
                                   uint64_t frame_stride_bytes,
                                   uint64_t destination_slot_bytes,
                                   uint64_t layer_offset_gcd) {
  uint64_t common = ukv_gcd(payload_bytes, frame_stride_bytes);
  common = ukv_gcd(common, destination_slot_bytes);
  if (layer_offset_gcd != 0) {
    common = ukv_gcd(common, layer_offset_gcd);
  }
  const uint64_t start = (std::min<uint64_t>(common, 256u) / 16u) * 16u;
  for (uint64_t columns = start; columns >= 16u; columns -= 16u) {
    if (common % columns != 0) {
      continue;
    }
    if (payload_bytes / columns <= UKV_TMA_MAX_BOX_ROWS) {
      return static_cast<uint32_t>(columns);
    }
  }
  return 0;
}

#if defined(UKV_ENABLE_TMA)
CUtensorMap ukv_create_tma_descriptor(const void* base, uint64_t total_rows,
                                      uint32_t tile_columns,
                                      uint32_t tile_rows) {
  CHECK_CU(cuInit(0));
  constexpr uint32_t rank = 2;
  uint64_t global_dim[rank] = {tile_columns, total_rows};
  uint64_t global_strides[rank - 1] = {tile_columns};
  uint32_t box_dim[rank] = {tile_columns, tile_rows};
  uint32_t element_strides[rank] = {1, 1};
  CUtensorMap map{};
  CHECK_CU(cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, const_cast<void*>(base),
      global_dim, global_strides, box_dim, element_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}
#endif

// Unlocked: callers already hold g_worker_mutex.
bool ukv_remove_request_locked(uint64_t request_id) {
  const auto it = g_worker.installed.find(request_id);
  if (it == g_worker.installed.end()) {
    return false;
  }
  const int32_t slot = it->second;
  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(g_worker.prefill_device));
  const auto write_id = [](int32_t index, uint64_t id) {
    CHECK_CUDA(cudaMemcpyAsync(&g_worker.slots[index].prefill_request_id, &id,
                               sizeof(uint64_t), cudaMemcpyHostToDevice,
                               g_worker.ctrl_stream));
    CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
    g_worker.slot_ids[index] = id;
  };
  // Clearing the id is what retires the slot for the kernel, so it must be
  // ordered after everything the kernel could still be reading.
  write_id(slot, UKV_TOMBSTONE_REQUEST_ID);
  if (g_worker.conserve_pool &&
      g_worker.slot_row_chunks[static_cast<size_t>(slot)] >= 0) {
    g_worker.free_row_chunks.push_back(
        g_worker.slot_row_chunks[static_cast<size_t>(slot)]);
    g_worker.slot_row_chunks[static_cast<size_t>(slot)] = -1;
  }
  g_worker.slot_stamps[slot] = 0;
  g_worker.installed.erase(it);
  // No id is placed past an EMPTY slot, so a tombstone right before one ends
  // no live run: reclaim it, then walk back over the tombstones before it.
  int32_t index = slot;
  for (int step = 0; step < UKV_REQUEST_TABLE_SLOTS; ++step) {
    const int32_t next = (index + 1) % UKV_REQUEST_TABLE_SLOTS;
    if (g_worker.slot_ids[index] != UKV_TOMBSTONE_REQUEST_ID ||
        g_worker.slot_ids[next] != UKV_EMPTY_REQUEST_ID) {
      break;
    }
    write_id(index, UKV_EMPTY_REQUEST_ID);
    index = (index + UKV_REQUEST_TABLE_SLOTS - 1) % UKV_REQUEST_TABLE_SLOTS;
  }
  return true;
}

int32_t ukv_find_free_slot(uint64_t request_id) {
  uint64_t index = ukv_hash_request_id(request_id) % UKV_REQUEST_TABLE_SLOTS;
  for (int probe = 0; probe < UKV_REQUEST_TABLE_SLOTS; ++probe) {
    if (g_worker.slot_ids[index] == UKV_EMPTY_REQUEST_ID ||
        g_worker.slot_ids[index] == UKV_TOMBSTONE_REQUEST_ID) {
      return static_cast<int32_t>(index);
    }
    index = (index + 1) % UKV_REQUEST_TABLE_SLOTS;
  }
  return -1;
}

}  // namespace

void ukv_prefill_start_worker(
    int64_t prefill_device, int64_t decode_device, int64_t control_ptr,
    int64_t request_ptr, int64_t staging_ptr, int64_t staging_bytes,
    int64_t packed_ptr, int64_t packed_bytes,
    const std::vector<int64_t>& layer_offsets, int64_t frame_stride_bytes,
    int64_t payload_bytes, int64_t destination_slot_bytes, int64_t max_requests,
    int64_t max_pages_per_request, bool use_tma, int64_t copy_mode,
    int64_t persistent_ctas, int64_t persistent_threads, bool conserve_pool,
    int64_t writeback_descriptor_ptr, int64_t writeback_descriptor_bytes,
    int64_t writeback_descriptor_slots,
    int64_t writeback_entries_per_descriptor, int64_t writeback_scratch_ptr,
    int64_t writeback_scratch_bytes, int64_t row_metadata_max_bytes,
    int64_t swapped_block_ring_ptr, int64_t swapped_block_ring_capacity,
    int64_t writeback_timing_capacity, int64_t row_page_rows,
    int64_t row_value_bytes, int64_t row_scale_bytes, bool staging_token_rows,
    int64_t row_engine) {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  TORCH_CHECK(!g_worker.running, "peer fetch worker is already running");
  TORCH_CHECK(control_ptr != 0 && request_ptr != 0 && staging_ptr != 0,
              "control/request/staging pointers must be non-zero");
  TORCH_CHECK(packed_ptr != 0 && packed_bytes > 0,
              "packed KV pointer and size must be non-zero");
  const bool writeback_enabled =
      writeback_descriptor_ptr != 0 || writeback_scratch_ptr != 0;
  TORCH_CHECK(
      writeback_timing_capacity >= 0 && writeback_timing_capacity <= 65536,
      "writeback timing capacity must be in [0, 65536]");
  TORCH_CHECK(
      writeback_timing_capacity == 0 || (conserve_pool && writeback_enabled),
      "writeback timing requires an enabled writeback worker");
  if (writeback_enabled) {
    TORCH_CHECK(writeback_descriptor_ptr != 0 &&
                    writeback_descriptor_bytes > 0 &&
                    writeback_descriptor_slots > 0 &&
                    writeback_entries_per_descriptor > 0 &&
                    writeback_scratch_ptr != 0 && writeback_scratch_bytes > 0,
                "writeback regions and capacities must be fully specified");
    TORCH_CHECK(
        writeback_descriptor_bytes >=
            writeback_descriptor_slots *
                static_cast<int64_t>(sizeof(WritebackDescriptor)),
        "writeback descriptor region is smaller than its slot capacity");
    TORCH_CHECK(writeback_entries_per_descriptor <= UKV_WRITEBACK_MAX_ENTRIES,
                "writeback entries per descriptor exceed ABI capacity");
  }
  TORCH_CHECK(!layer_offsets.empty(), "layer_offsets must be non-empty");
  TORCH_CHECK(payload_bytes > 0 && frame_stride_bytes > 0,
              "payload and frame stride must be positive");
  TORCH_CHECK(destination_slot_bytes >= payload_bytes,
              "destination slot must hold the payload");
  TORCH_CHECK(max_requests > 0 && max_requests <= UKV_REQUEST_TABLE_SLOTS,
              "max_requests must be in (0, ", UKV_REQUEST_TABLE_SLOTS, "]");
  TORCH_CHECK(max_pages_per_request > 0 &&
                  max_pages_per_request <= UKV_MAX_PAGES_PER_REQUEST,
              "max_pages_per_request must be in (0, ",
              UKV_MAX_PAGES_PER_REQUEST, "]");
  TORCH_CHECK(staging_bytes >= destination_slot_bytes,
              "staging must hold at least one page");
  // copy_mode 9's row engine is compiled per page geometry; no layout given
  // is the DeepSeek V3.2 one.
  const UkvRowLayout row_layout =
      row_page_rows == 0 && row_value_bytes == 0 && row_scale_bytes == 0
          ? UKV_ROW_LAYOUT_MLA
          : UkvRowLayout{static_cast<uint32_t>(row_page_rows),
                         static_cast<uint32_t>(row_value_bytes),
                         static_cast<uint32_t>(row_scale_bytes)};
  const auto same_layout = [&](const UkvRowLayout& known) {
    return row_layout.page_rows == known.page_rows &&
           row_layout.value_bytes == known.value_bytes &&
           row_layout.scale_bytes == known.scale_bytes;
  };
  int masked_layout = copy_mode != 9 ? UKV_MASKED_NONE
                      : (same_layout(UKV_ROW_LAYOUT_MLA) ||
                         same_layout(UKV_ROW_LAYOUT_MLA_32) ||
                         same_layout(UKV_ROW_LAYOUT_MLA_16))
                          ? UKV_MASKED_MLA
                      : same_layout(UKV_ROW_LAYOUT_DSV4) ? UKV_MASKED_DSV4
                                                         : UKV_MASKED_NONE;
  // 0: the production row engine; 1: ukv_copy_candidate_rows.cuh.
  TORCH_CHECK(row_engine == 0 || row_engine == 1,
              "row_engine must be 0 (production) or 1 (candidate), got ",
              row_engine);
  TORCH_CHECK(row_engine == 0 || masked_layout == UKV_MASKED_DSV4,
              "the candidate row engine serves copy_mode 9 on DeepSeek V4 "
              "pages only");
  TORCH_CHECK(copy_mode != 9 || masked_layout != UKV_MASKED_NONE,
              "copy_mode 9 has no row engine for pages of ",
              row_layout.page_rows, " rows of ", row_layout.value_bytes, " + ",
              row_layout.scale_bytes, " B");
  TORCH_CHECK(copy_mode != 9 || payload_bytes == row_layout.payload_bytes(),
              "copy_mode 9 copies ", row_layout.page_rows, " rows of ",
              row_layout.value_bytes + row_layout.scale_bytes,
              " B, got payload ", payload_bytes);
  TORCH_CHECK(copy_mode != 9 || (frame_stride_bytes % 16 == 0 &&
                                 destination_slot_bytes % 16 == 0),
              "copy_mode 9 moves 16-byte vectors: frame stride and staging "
              "slot must be multiples of 16");
  TORCH_CHECK(!staging_token_rows || masked_layout != UKV_MASKED_NONE,
              "token-addressed staging needs copy_mode 9 on a supported "
              "row-engine layout");
  if (row_engine == 1) {
    masked_layout = UKV_MASKED_DSV4_CANDIDATE;
  }
  TORCH_CHECK(copy_mode >= 0 && copy_mode <= 9,
              "copy_mode must be 0 (legacy), 1 (pipelined TMA), 2 (hybrid "
              "LDG+TMA store), 3 (pipelined 1D bulk), 4 (hybrid LDG + 1D "
              "bulk store), 5 (warp-specialized 1D bulk), 6 "
              "(producer/consumer 1D bulk), 7 (split load/store issue), 8 "
              "(ukv_copy_candidate.cuh), or 9 (row-masked rows), got ",
              copy_mode);
#if defined(UKV_ENABLE_TMA)
  if (copy_mode == 8) {
    // The candidate engine fixes its own block size.
    persistent_threads = ukv_candidate::UKV_CANDIDATE_THREADS;
  } else if (copy_mode == 9) {
    persistent_threads = masked_layout == UKV_MASKED_DSV4_CANDIDATE
                             ? UKV_ROWS_CANDIDATE_THREADS
                             : UKV_MASKED_THREADS;
  }
#endif
  TORCH_CHECK(copy_mode == 0 || use_tma, "copy modes 1-4 require use_tma=True");
  TORCH_CHECK(copy_mode != 2 && copy_mode != 4 || payload_bytes % 16 == 0,
              "hybrid copy modes require payload_bytes divisible by 16, got ",
              payload_bytes);
  TORCH_CHECK(copy_mode != 2 && copy_mode != 4 || payload_bytes <= 16 * 128 * 8,
              "hybrid copy modes require payload_bytes <= ", 16 * 128 * 8,
              ", got ", payload_bytes);
  TORCH_CHECK(persistent_ctas > 0 && persistent_ctas <= 1024,
              "persistent_ctas must be in (0, 1024], got ", persistent_ctas);
  TORCH_CHECK(masked_layout != UKV_MASKED_DSV4_CANDIDATE ||
                  persistent_ctas == UKV_ROWS_CANDIDATE_CTAS,
              "the candidate row engine was generated for ",
              UKV_ROWS_CANDIDATE_CTAS,
              " fetch CTAs (contract.py header --ctas), got persistent_ctas=",
              persistent_ctas, " (UNIFIED_KV_PERSISTENT_CTAS)");
  TORCH_CHECK(persistent_threads % 32 == 0 && persistent_threads >= 32 &&
                  persistent_threads <= 320,
              "persistent_threads must be a multiple of 32 in [32, 320], got ",
              persistent_threads);
  TORCH_CHECK(
      copy_mode != 5 || UKV_PIPELINE_SLOTS % (persistent_threads / 32) == 0,
      "copy_mode 5 requires ", UKV_PIPELINE_SLOTS,
      " pipeline slots divisible by the worker count (threads/32), "
      "got threads=",
      persistent_threads);
  TORCH_CHECK(copy_mode != 6 || persistent_threads >= 64,
              "copy_mode 6 needs at least one consumer warp, got threads=",
              persistent_threads);
  // Mode 7 dedicates warp 0 to resolve and warp 1 to load issue, so it needs
  // a third warp for the first store consumer; the credit tables are sized
  // for at most 8 consumers (10 warps).
  TORCH_CHECK(copy_mode != 7 || (persistent_threads >= 96 &&
                                 persistent_threads / 32 - 2 <= 8),
              "copy_mode 7 needs threads in [96, 320] (resolve + issue + "
              "1..8 store warps), got threads=",
              persistent_threads);

  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(prefill_device));
  if (decode_device >= 0 && decode_device != prefill_device) {
    int can_access = 0;
    CHECK_CUDA(cudaDeviceCanAccessPeer(&can_access,
                                       static_cast<int>(prefill_device),
                                       static_cast<int>(decode_device)));
    TORCH_CHECK(can_access != 0, "prefill device ", prefill_device,
                " cannot peer-access decode device ", decode_device);
    const cudaError_t status =
        cudaDeviceEnablePeerAccess(static_cast<int>(decode_device), 0);
    if (status != cudaSuccess && status != cudaErrorPeerAccessAlreadyEnabled) {
      CHECK_CUDA(status);
    }
    cudaGetLastError();
  }

  g_worker.prefill_device = static_cast<int>(prefill_device);
  g_worker.decode_device = static_cast<int>(decode_device);
  g_worker.conserve_pool = conserve_pool;
  g_worker.request = reinterpret_cast<FetchRequest*>(request_ptr);
  g_worker.control = reinterpret_cast<FetchControl*>(control_ptr);
  g_worker.packed_base = reinterpret_cast<uint8_t*>(packed_ptr);
  g_worker.packed_bytes = static_cast<uint64_t>(packed_bytes);
  g_worker.writeback_descriptors =
      reinterpret_cast<WritebackDescriptor*>(writeback_descriptor_ptr);
  g_worker.writeback_descriptor_bytes =
      static_cast<uint64_t>(writeback_descriptor_bytes);
  g_worker.writeback_descriptor_slots =
      static_cast<uint32_t>(writeback_descriptor_slots);
  g_worker.writeback_entries_per_descriptor =
      static_cast<uint32_t>(writeback_entries_per_descriptor);
  g_worker.writeback_scratch =
      reinterpret_cast<uint8_t*>(writeback_scratch_ptr);
  g_worker.writeback_scratch_bytes =
      static_cast<uint64_t>(writeback_scratch_bytes);
  g_worker.staging_base = reinterpret_cast<uint8_t*>(staging_ptr);
  g_worker.staging_bytes = static_cast<uint64_t>(staging_bytes);
  g_worker.frame_stride_bytes = static_cast<uint64_t>(frame_stride_bytes);
  g_worker.payload_bytes = static_cast<uint32_t>(payload_bytes);
  g_worker.destination_slot_bytes =
      static_cast<uint32_t>(destination_slot_bytes);
  g_worker.row_layout = row_layout;
  g_worker.masked_layout = masked_layout;
  g_worker.token_rows = staging_token_rows;
  g_worker.num_layers = static_cast<int>(layer_offsets.size());
  g_worker.num_slots = static_cast<int32_t>(max_requests);
  g_worker.max_pages_per_request = static_cast<int32_t>(max_pages_per_request);
  TORCH_CHECK(
      (swapped_block_ring_ptr == 0) == (swapped_block_ring_capacity == 0),
      "swapped-block ring pointer and capacity must be set together");
  TORCH_CHECK(swapped_block_ring_capacity >= 0 &&
                  swapped_block_ring_capacity <= (int64_t{1} << 31) &&
                  (swapped_block_ring_capacity &
                   (swapped_block_ring_capacity - 1)) == 0,
              "swapped-block ring capacity must be zero or a uint32-safe "
              "power of two");
  TORCH_CHECK(swapped_block_ring_capacity == 0 ||
                  (g_worker.num_layers <=
                       static_cast<int>(UKV_SWAPPED_RING_MAX_LAYERS) &&
                   g_worker.frame_stride_bytes > 0 &&
                   g_worker.packed_bytes / g_worker.frame_stride_bytes <=
                       (uint64_t{1} << UKV_SWAPPED_RING_BLOCK_BITS)),
              "swapped-block ring entries encode at most 256 layers and 2^23 "
              "blocks");
  g_worker.swapped_block_ring =
      reinterpret_cast<int32_t*>(swapped_block_ring_ptr);
  g_worker.swapped_block_ring_capacity =
      static_cast<uint32_t>(swapped_block_ring_capacity);
  if (conserve_pool) {
    g_worker.row_chunk_rows =
        max_pages_per_request * static_cast<int64_t>(g_worker.num_layers);
    const int64_t chunk_bytes =
        g_worker.row_chunk_rows *
        static_cast<int64_t>(sizeof(int32_t) + sizeof(uint32_t));
    int64_t chunks = static_cast<int64_t>(UKV_REQUEST_TABLE_SLOTS);
    if (row_metadata_max_bytes > 0) {
      chunks = std::min(chunks, row_metadata_max_bytes / chunk_bytes);
    }
    TORCH_CHECK(chunks > 0, "row metadata cap ", row_metadata_max_bytes,
                " bytes cannot hold one ", chunk_bytes, "-byte request chunk");
    g_worker.row_chunks_total = chunks;
    g_worker.block_row_capacity = chunks * g_worker.row_chunk_rows;
    g_worker.free_row_chunks.resize(static_cast<size_t>(chunks));
    for (int64_t i = 0; i < chunks; ++i) {
      g_worker.free_row_chunks[static_cast<size_t>(i)] =
          static_cast<int32_t>(chunks - 1 - i);
    }
    g_worker.slot_row_chunks.assign(UKV_REQUEST_TABLE_SLOTS, -1);
    g_worker.row_chunks_high_water = 0;
  } else {
    g_worker.block_row_capacity =
        static_cast<int64_t>(UKV_REQUEST_TABLE_SLOTS) * max_pages_per_request;
  }

  // Pre-allocate one reusable arena BEFORE the first persistent kernel ever
  // launches so subsequent multiplexed consumer slots never call cudaMalloc
  // (which implicitly synchronizes against resident persistent kernels!).
  ukv_ensure_host_arena(static_cast<int>(prefill_device),
                        size_t{512ull * 1024 * 1024});

  // Create the slot's non-blocking init/control stream so memset/memcpy never
  // touch the legacy default stream (stream 0) which would serialize against
  // resident persistent kernels on sibling slots!
  cudaStream_t init_stream = nullptr;
  CHECK_CUDA(cudaStreamCreateWithFlags(&init_stream, cudaStreamNonBlocking));

  ukv_arena_alloc(&g_worker.snapshot, sizeof(FetchRequest));
  CHECK_CUDA(
      cudaMemsetAsync(g_worker.snapshot, 0, sizeof(FetchRequest), init_stream));
  const size_t slot_bytes = UKV_REQUEST_TABLE_SLOTS * sizeof(UkvRequestSlot);
  ukv_arena_alloc(&g_worker.slots, slot_bytes);
  CHECK_CUDA(cudaMemsetAsync(g_worker.slots, 0, slot_bytes, init_stream));
  const size_t rows_bytes =
      static_cast<size_t>(g_worker.block_row_capacity) * sizeof(int32_t);
  ukv_arena_alloc(&g_worker.block_rows, rows_bytes);
  CHECK_CUDA(
      cudaMemsetAsync(g_worker.block_rows, 0xFF, rows_bytes, init_stream));
  if (writeback_enabled) {
    CHECK_CUDA(cudaMemsetAsync(g_worker.writeback_descriptors, 0,
                               static_cast<size_t>(writeback_descriptor_bytes),
                               init_stream));
    CHECK_CUDA(cudaMemsetAsync(g_worker.writeback_scratch, 0,
                               static_cast<size_t>(writeback_scratch_bytes),
                               init_stream));
  }
  const size_t epoch_bytes =
      static_cast<size_t>(g_worker.block_row_capacity) * sizeof(uint32_t);
  ukv_arena_alloc(&g_worker.row_epochs, epoch_bytes);
  CHECK_CUDA(cudaMemsetAsync(g_worker.row_epochs, 0, epoch_bytes, init_stream));
  if (conserve_pool) {
    const size_t lock_bytes = static_cast<size_t>(
        UKV_REQUEST_TABLE_SLOTS * g_worker.num_layers * sizeof(uint32_t));
    ukv_arena_alloc(&g_worker.layer_locks, lock_bytes);
    CHECK_CUDA(
        cudaMemsetAsync(g_worker.layer_locks, 0, lock_bytes, init_stream));
  }

  std::vector<uint64_t> host_offsets(layer_offsets.size());
  uint64_t offset_gcd = 0;
  for (size_t layer = 0; layer < layer_offsets.size(); ++layer) {
    TORCH_CHECK(layer_offsets[layer] >= 0, "layer offsets must be >= 0");
    TORCH_CHECK(copy_mode != 9 || layer_offsets[layer] % 16 == 0,
                "copy_mode 9 needs 16-byte aligned layer offsets, got ",
                layer_offsets[layer]);
    TORCH_CHECK(static_cast<uint64_t>(layer_offsets[layer]) +
                        static_cast<uint64_t>(payload_bytes) <=
                    static_cast<uint64_t>(frame_stride_bytes),
                "layer offset ", layer_offsets[layer],
                " plus payload exceeds the frame stride ", frame_stride_bytes);
    host_offsets[layer] = static_cast<uint64_t>(layer_offsets[layer]);
    offset_gcd = ukv_gcd(offset_gcd, host_offsets[layer]);
  }
  ukv_arena_alloc(&g_worker.layer_offsets,
                  host_offsets.size() * sizeof(uint64_t));
  CHECK_CUDA(cudaMemcpyAsync(g_worker.layer_offsets, host_offsets.data(),
                             host_offsets.size() * sizeof(uint64_t),
                             cudaMemcpyHostToDevice, init_stream));
  ukv_arena_alloc(&g_worker.stop_flag, sizeof(int32_t));
  CHECK_CUDA(
      cudaMemsetAsync(g_worker.stop_flag, 0, sizeof(int32_t), init_stream));
  ukv_arena_alloc(&g_worker.next_page_index, sizeof(uint32_t));
  CHECK_CUDA(cudaMemsetAsync(g_worker.next_page_index, 0, sizeof(uint32_t),
                             init_stream));
  ukv_arena_alloc(&g_worker.snapshot_seq, sizeof(uint32_t));
  CHECK_CUDA(
      cudaMemsetAsync(g_worker.snapshot_seq, 0, sizeof(uint32_t), init_stream));
  ukv_arena_alloc(&g_worker.done_count, sizeof(uint32_t));
  CHECK_CUDA(
      cudaMemsetAsync(g_worker.done_count, 0, sizeof(uint32_t), init_stream));
  if (getenv("UKV_DEBUG_TIMING") != nullptr) {
    // Per-page counters are written by the persistent kernel (prefill side),
    // the stamps by the publish/spin kernels (decode side); each buffer is
    // local to its writer — remote debug atomics would poison the measurement.
    CHECK_CUDA(cudaMalloc(&g_worker.debug_times, 32 * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemset(g_worker.debug_times, 0, 32 * sizeof(uint64_t)));
    {
      const at::cuda::CUDAGuard debug_guard(static_cast<c10::DeviceIndex>(
          decode_device >= 0 ? decode_device : prefill_device));
      CHECK_CUDA(cudaMalloc(&g_worker.debug_consumer, 32 * sizeof(uint64_t)));
      CHECK_CUDA(cudaMemset(g_worker.debug_consumer, 0, 32 * sizeof(uint64_t)));
    }
  }

  g_worker.slot_ids.assign(UKV_REQUEST_TABLE_SLOTS, UKV_EMPTY_REQUEST_ID);
  g_worker.slot_stamps.assign(UKV_REQUEST_TABLE_SLOTS, 0);
  g_worker.installed.clear();
  g_worker.stamp = 0;

  size_t shared_bytes = 0;
  uint32_t pipeline_slots = UKV_PIPELINE_SLOTS;
  g_worker.use_tma = 0;
  g_worker.tma_tile_columns = 0;
#if defined(UKV_ENABLE_TMA)
  if (use_tma) {
    // Every TMA copy mode (legacy and pipelined) needs the tensor-map
    // descriptors and the use_tma flag; the pipelined modes then override
    // the shared-memory layout below.
    const uint32_t columns = ukv_pick_tma_tile_columns(
        static_cast<uint64_t>(payload_bytes),
        static_cast<uint64_t>(frame_stride_bytes),
        static_cast<uint64_t>(destination_slot_bytes), offset_gcd);
    TORCH_CHECK(columns != 0, "no TMA tile width tiles payload=", payload_bytes,
                " frame_stride=", frame_stride_bytes,
                " destination_slot=", destination_slot_bytes,
                "; run with use_tma=False");
    const uint32_t tile_rows = static_cast<uint32_t>(payload_bytes) / columns;
    TORCH_CHECK(packed_bytes % columns == 0 && staging_bytes % columns == 0,
                "packed and staging sizes must be multiples of the TMA tile "
                "width ",
                columns);
    std::vector<CUtensorMap> source(
        layer_offsets.size(),
        ukv_create_tma_descriptor(g_worker.packed_base,
                                  static_cast<uint64_t>(packed_bytes) / columns,
                                  columns, tile_rows));
    const CUtensorMap staging = ukv_create_tma_descriptor(
        g_worker.staging_base, static_cast<uint64_t>(staging_bytes) / columns,
        columns, tile_rows);
    ukv_arena_alloc(&g_worker.source_descriptors,
                    source.size() * sizeof(CUtensorMap));
    CHECK_CUDA(cudaMemcpyAsync(g_worker.source_descriptors, source.data(),
                               source.size() * sizeof(CUtensorMap),
                               cudaMemcpyHostToDevice, init_stream));
    ukv_arena_alloc(&g_worker.staging_descriptor, sizeof(CUtensorMap));
    CHECK_CUDA(cudaMemcpyAsync(g_worker.staging_descriptor, &staging,
                               sizeof(CUtensorMap), cudaMemcpyHostToDevice,
                               init_stream));
    g_worker.use_tma = 1;
    g_worker.tma_tile_columns = columns;
    if (copy_mode == 8 || copy_mode == 9) {
      shared_bytes = masked_layout == UKV_MASKED_DSV4_CANDIDATE
                         ? ukv_masked_candidate::UKV_CANDIDATE_ROWS_DYNAMIC_SMEM
                         : ukv_candidate::UKV_CANDIDATE_DYNAMIC_SMEM;
      const UkvResolveContext rctx{g_worker.slots,
                                   g_worker.block_rows,
                                   g_worker.row_epochs,
                                   g_worker.block_row_capacity,
                                   g_worker.max_pages_per_request,
                                   conserve_pool ? 1 : 0};
      CHECK_CUDA(cudaMemcpyToSymbol(ukv_rctx, &rctx, sizeof(rctx)));
    } else if (copy_mode >= 1 && copy_mode <= 7) {
      // Pipelined engines: one page buffer per slot; modes 1/3 also park one
      // mbarrier per slot after the buffers.
      const size_t slot_pitch =
          (static_cast<size_t>(payload_bytes) + 127u) & ~size_t{127u};
      if (copy_mode == 6) {
        // Large pages get fewer, larger slots: the bytes in flight, not the
        // slot count, set the copy throughput.
        pipeline_slots =
            ukv_fit_pipeline_slots(slot_pitch, writeback_timing_capacity > 0,
                                   static_cast<int>(prefill_device));
        const uint32_t consumers =
            static_cast<uint32_t>(persistent_threads) / 32u - 1u;
        TORCH_CHECK(pipeline_slots >= consumers, "copy_mode 6 fits ",
                    pipeline_slots, " slots of ", payload_bytes,
                    "-byte pages in shared memory but needs one per consumer "
                    "warp (",
                    consumers, ")");
      }
      shared_bytes = pipeline_slots * slot_pitch;
      if (copy_mode == 1 || copy_mode == 3 || copy_mode >= 5) {
        shared_bytes += pipeline_slots * sizeof(uint64_t);
      }
    } else {
      shared_bytes =
          ((static_cast<size_t>(payload_bytes) + 127u) & ~size_t{127}) +
          sizeof(uint64_t);
    }
  }
#else
  TORCH_CHECK(!use_tma,
              "this build has no TMA path; rebuild for sm_90 or pass "
              "use_tma=False");
#endif

  g_writeback_timing_snapshot = {};
  g_writeback_timing_snapshot.prefill_device = g_worker.prefill_device;
  g_writeback_timing_snapshot.decode_device = g_worker.decode_device;
  g_writeback_timing_snapshot.payload_bytes = g_worker.payload_bytes;
  g_writeback_timing_snapshot.capacity = g_worker.writeback_timing_capacity =
      static_cast<uint32_t>(writeback_timing_capacity);
  if (writeback_timing_capacity > 0) {
    const size_t record_bytes = static_cast<size_t>(writeback_timing_capacity) *
                                sizeof(UkvWritebackTimingRecord);
    const size_t slot_bytes = static_cast<size_t>(writeback_descriptor_slots) *
                              sizeof(UkvWritebackTimingSlot);
    CHECK_CUDA(cudaMalloc(&g_worker.writeback_timing_records, record_bytes));
    CHECK_CUDA(cudaMemset(g_worker.writeback_timing_records, 0, record_bytes));
    CHECK_CUDA(cudaMalloc(&g_worker.writeback_timing_slots, slot_bytes));
    CHECK_CUDA(cudaMemset(g_worker.writeback_timing_slots, 0, slot_bytes));
    CHECK_CUDA(cudaMalloc(&g_worker.writeback_timing_counts,
                          sizeof(UkvWritebackTimingCounts)));
    CHECK_CUDA(cudaMemset(g_worker.writeback_timing_counts, 0,
                          sizeof(UkvWritebackTimingCounts)));
    const size_t ready_bytes =
        static_cast<size_t>(writeback_timing_capacity) * sizeof(uint32_t);
    CHECK_CUDA(cudaMalloc(&g_worker.writeback_timing_ready, ready_bytes));
    CHECK_CUDA(cudaMemset(g_worker.writeback_timing_ready, 0, ready_bytes));
    CHECK_CUDA(cudaMallocHost(
        reinterpret_cast<void**>(&g_worker.writeback_timing_host_records),
        record_bytes));
    CHECK_CUDA(cudaMallocHost(
        reinterpret_cast<void**>(&g_worker.writeback_timing_host_ready),
        ready_bytes));
    CHECK_CUDA(cudaMallocHost(
        reinterpret_cast<void**>(&g_worker.writeback_timing_host_counts),
        sizeof(UkvWritebackTimingCounts)));
    CHECK_CUDA(cudaStreamCreateWithFlags(&g_worker.writeback_timing_stream,
                                         cudaStreamNonBlocking));
  }
  CHECK_CUDA(
      cudaStreamCreateWithFlags(&g_worker.stream, cudaStreamNonBlocking));
  g_worker.ctrl_stream = init_stream;
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));

  UkvPersistentArgs args{};
  args.request = g_worker.request;
  args.snapshot = g_worker.snapshot;
  args.control = g_worker.control;
  args.slots = g_worker.slots;
  args.block_rows = g_worker.block_rows;
  args.row_epochs = g_worker.row_epochs;
  args.block_row_capacity = g_worker.block_row_capacity;
  args.max_pages_per_request = g_worker.max_pages_per_request;
  args.conserve_pool = conserve_pool ? 1 : 0;
  args.layer_locks = g_worker.layer_locks;
  args.packed_base = g_worker.packed_base;
  args.packed_bytes = g_worker.packed_bytes;
  args.writeback_descriptors = g_worker.writeback_descriptors;
  args.writeback_descriptor_bytes = g_worker.writeback_descriptor_bytes;
  args.writeback_descriptor_slots = g_worker.writeback_descriptor_slots;
  args.writeback_entries_per_descriptor =
      g_worker.writeback_entries_per_descriptor;
  args.writeback_scratch = g_worker.writeback_scratch;
  args.writeback_scratch_bytes = g_worker.writeback_scratch_bytes;
  args.staging_base = g_worker.staging_base;
  args.staging_bytes = g_worker.staging_bytes;
  args.layer_offsets = g_worker.layer_offsets;
  args.num_layers = g_worker.num_layers;
  args.frame_stride_bytes = g_worker.frame_stride_bytes;
  args.payload_bytes = g_worker.payload_bytes;
  args.destination_slot_bytes = g_worker.destination_slot_bytes;
  args.stop_flag = g_worker.stop_flag;
  args.next_page_index = g_worker.next_page_index;
  args.snapshot_seq = g_worker.snapshot_seq;
  args.done_count = g_worker.done_count;
  args.debug_times = g_worker.debug_times;
  args.writeback_timing_records = g_worker.writeback_timing_records;
  args.writeback_timing_slots = g_worker.writeback_timing_slots;
  args.writeback_timing_counts = g_worker.writeback_timing_counts;
  args.writeback_timing_ready = g_worker.writeback_timing_ready;
  args.writeback_timing_capacity = g_worker.writeback_timing_capacity;
  args.swapped_block_ring = g_worker.swapped_block_ring;
  args.swapped_block_ring_capacity = g_worker.swapped_block_ring_capacity;
  args.use_tma = g_worker.use_tma;
  args.copy_mode = static_cast<int>(copy_mode);
  args.masked_layout = g_worker.masked_layout;
  args.token_rows = g_worker.token_rows ? 1 : 0;
  args.row_page_rows = g_worker.row_layout.page_rows;
  args.pipeline_slots = pipeline_slots;
  args.copy = UkvCopyArgs{args.packed_base,
                          args.staging_base,
                          args.packed_bytes,
                          args.staging_bytes,
                          args.frame_stride_bytes,
                          args.payload_bytes,
                          args.destination_slot_bytes,
                          args.next_page_index,
                          args.control};
  args.tma_tile_columns = g_worker.tma_tile_columns;
#if defined(UKV_ENABLE_TMA)
  args.source_descriptors = g_worker.source_descriptors;
  args.staging_descriptor = g_worker.staging_descriptor;
#endif

  // Fetch CTAs stay configurable (persistent_ctas); conservation writeback
  // reserves one extra tail CTA that never joins fetch rounds.
  const int grid_ctas = static_cast<int>(persistent_ctas) +
                        (conserve_pool && writeback_enabled ? 1 : 0);
  if (getenv("UKV_DEBUG_WORKER_LAUNCH") != nullptr) {
    fprintf(stderr,
            "ukv_start_worker: grid_ctas=%d conserve=%d wb_enabled=%d "
            "desc_ptr=%#llx desc_slots=%u entries=%u scratch_ptr=%#llx "
            "scratch_bytes=%llu row_cap=%lld chunks=%lld\n",
            grid_ctas, static_cast<int>(conserve_pool),
            static_cast<int>(writeback_enabled),
            static_cast<unsigned long long>(writeback_descriptor_ptr),
            g_worker.writeback_descriptor_slots,
            g_worker.writeback_entries_per_descriptor,
            static_cast<unsigned long long>(writeback_scratch_ptr),
            static_cast<unsigned long long>(writeback_scratch_bytes),
            static_cast<long long>(g_worker.block_row_capacity),
            static_cast<long long>(g_worker.row_chunks_total));
    fflush(stderr);
  }
  if (writeback_timing_capacity > 0) {
    ukv_launch_persistent<true>(args, grid_ctas,
                                static_cast<int>(persistent_threads),
                                shared_bytes, g_worker.stream);
  } else {
    ukv_launch_persistent<false>(args, grid_ctas,
                                 static_cast<int>(persistent_threads),
                                 shared_bytes, g_worker.stream);
  }
  g_worker.running = true;
}

static int64_t ukv_host_realtime_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

__global__ void ukv_stamp_globaltimer_kernel(uint64_t* dst) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *dst = ukv_globaltimer();
  }
}

void ukv_stamp_globaltimer_on_stream(const torch::Tensor& dst_i64,
                                     int64_t index) {
  TORCH_CHECK(dst_i64.is_cuda(), "dst_i64 must be a CUDA tensor");
  TORCH_CHECK(dst_i64.scalar_type() == torch::kInt64,
              "dst_i64 must have dtype int64");
  TORCH_CHECK(dst_i64.is_contiguous(), "dst_i64 must be contiguous");
  TORCH_CHECK(index >= 0 && index < dst_i64.numel(), "index out of range");
  const at::cuda::CUDAGuard guard(dst_i64.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  uint64_t* ptr =
      reinterpret_cast<uint64_t*>(dst_i64.data_ptr<int64_t>() + index);
  ukv_stamp_globaltimer_kernel<<<1, 1, 0, stream>>>(ptr);
  C10_CUDA_CHECK(cudaGetLastError());
}

std::tuple<int64_t, uint64_t, int64_t> ukv_read_globaltimer(int64_t device) {
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  static std::mutex mu;
  static std::array<uint64_t*, 16> scratch{};
  static std::array<cudaStream_t, 16> streams{};
  TORCH_CHECK(device >= 0 && device < 16, "device out of range: ", device);
  std::lock_guard<std::mutex> lock(mu);
  if (scratch[device] == nullptr) {
    CHECK_CUDA(cudaMalloc(&scratch[device], sizeof(uint64_t)));
    CHECK_CUDA(cudaStreamCreateWithFlags(&streams[device],
                                         cudaStreamNonBlocking));
  }
  uint64_t gpu_ns = 0;
  // Warm call once if needed; bracket launch + sync to bound host uncertainty.
  const int64_t t0 = ukv_host_realtime_ns();
  ukv_stamp_globaltimer_kernel<<<1, 1, 0, streams[device]>>>(scratch[device]);
  CHECK_CUDA(cudaMemcpyAsync(&gpu_ns, scratch[device], sizeof(uint64_t),
                             cudaMemcpyDeviceToHost, streams[device]));
  CHECK_CUDA(cudaStreamSynchronize(streams[device]));
  const int64_t t1 = ukv_host_realtime_ns();
  return {t0 + (t1 - t0) / 2, gpu_ns, t1 - t0};
}

void ukv_prefill_start_nvls_worker(
    int64_t prefill_device, const std::vector<int64_t>& decode_devices,
    const std::vector<int64_t>& control_ptrs,
    const std::vector<int64_t>& request_ptrs,
    const std::vector<int64_t>& unicast_staging_ptrs, int64_t mc_staging_ptr,
    int64_t staging_bytes, int64_t packed_ptr, int64_t packed_bytes,
    const std::vector<int64_t>& layer_offsets, int64_t frame_stride_bytes,
    int64_t payload_bytes, int64_t destination_slot_bytes, int64_t max_requests,
    int64_t max_pages_per_request, int64_t persistent_ctas, bool conserve_pool,
    int64_t row_metadata_max_bytes, int64_t row_page_rows,
    int64_t row_value_bytes, int64_t row_scale_bytes, bool staging_token_rows,
    int64_t gather_grace_us, int64_t wb_owner_consumer,
    bool enable_wb_push_ring, int64_t swapped_block_ring_ptr,
    int64_t swapped_block_ring_capacity) {
#if !defined(UKV_ENABLE_TMA)
  TORCH_CHECK(false, "NVLS multicast worker requires SM90+ build");
#else
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  TORCH_CHECK(!g_worker.running, "peer fetch worker is already running");
  const int K = static_cast<int>(decode_devices.size());
  TORCH_CHECK(K >= 1 && K <= UKV_MAX_CONSUMERS,
              "NVLS multicast consumer count must be in [1, ",
              UKV_MAX_CONSUMERS, "], got ", K);
  TORCH_CHECK(static_cast<int>(control_ptrs.size()) == K &&
                  static_cast<int>(request_ptrs.size()) == K &&
                  static_cast<int>(unicast_staging_ptrs.size()) == K,
              "NVLS consumer pointer arrays must match decode_devices length");
  TORCH_CHECK(mc_staging_ptr != 0, "mc_staging_ptr must be non-zero");
  TORCH_CHECK(packed_ptr != 0 && packed_bytes > 0,
              "packed KV pointer and size must be non-zero");
  TORCH_CHECK(!layer_offsets.empty(), "layer_offsets must be non-empty");
  TORCH_CHECK(payload_bytes > 0 && frame_stride_bytes > 0,
              "payload and frame stride must be positive");
  TORCH_CHECK(destination_slot_bytes >= payload_bytes,
              "destination slot must hold the payload");
  TORCH_CHECK(max_requests > 0 && max_requests <= UKV_REQUEST_TABLE_SLOTS,
              "max_requests must be in (0, ", UKV_REQUEST_TABLE_SLOTS, "]");
  TORCH_CHECK(max_pages_per_request > 0 &&
                  max_pages_per_request <= UKV_MAX_PAGES_PER_REQUEST,
              "max_pages_per_request must be in (0, ",
              UKV_MAX_PAGES_PER_REQUEST, "]");
  TORCH_CHECK(staging_bytes >= destination_slot_bytes,
              "staging must hold at least one page");
  TORCH_CHECK(persistent_ctas >= 1 && persistent_ctas <= 32,
              "persistent_ctas must be in [1, 32], got ", persistent_ctas);
  TORCH_CHECK(frame_stride_bytes % 16 == 0 && destination_slot_bytes % 16 == 0,
              "NVLS copy_mode 9 requires 16-byte aligned strides");

  const UkvRowLayout row_layout =
      row_page_rows == 0 && row_value_bytes == 0 && row_scale_bytes == 0
          ? UKV_ROW_LAYOUT_MLA
          : UkvRowLayout{static_cast<uint32_t>(row_page_rows),
                         static_cast<uint32_t>(row_value_bytes),
                         static_cast<uint32_t>(row_scale_bytes)};
  const auto same_layout = [&](const UkvRowLayout& known) {
    return row_layout.page_rows == known.page_rows &&
           row_layout.value_bytes == known.value_bytes &&
           row_layout.scale_bytes == known.scale_bytes;
  };
  const int masked_layout =
      (same_layout(UKV_ROW_LAYOUT_MLA) || same_layout(UKV_ROW_LAYOUT_MLA_32) ||
       same_layout(UKV_ROW_LAYOUT_MLA_16))
          ? UKV_MASKED_MLA
      : same_layout(UKV_ROW_LAYOUT_DSV4) ? UKV_MASKED_DSV4
                                         : UKV_MASKED_NONE;
  TORCH_CHECK(masked_layout != UKV_MASKED_NONE,
              "NVLS worker supports copy_mode 9 MLA/DSV4 row layouts only");
  TORCH_CHECK(payload_bytes == row_layout.payload_bytes(),
              "payload_bytes mismatch for row layout");

  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(prefill_device));
  for (int c = 0; c < K; ++c) {
    TORCH_CHECK(control_ptrs[c] != 0 && request_ptrs[c] != 0 &&
                    unicast_staging_ptrs[c] != 0,
                "consumer ", c, " pointers must be non-zero");
    if (decode_devices[c] != prefill_device) {
      int can_access = 0;
      CHECK_CUDA(cudaDeviceCanAccessPeer(&can_access,
                                         static_cast<int>(prefill_device),
                                         static_cast<int>(decode_devices[c])));
      TORCH_CHECK(can_access != 0, "no peer access from ", prefill_device,
                  " to ", decode_devices[c]);
      const cudaError_t peer_err =
          cudaDeviceEnablePeerAccess(static_cast<int>(decode_devices[c]), 0);
      if (peer_err != cudaSuccess &&
          peer_err != cudaErrorPeerAccessAlreadyEnabled) {
        CHECK_CUDA(peer_err);
      } else if (peer_err == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
      }
    }
  }

  g_worker = UkvWorker{};
  g_worker.prefill_device = static_cast<int>(prefill_device);
  g_worker.decode_device = static_cast<int>(decode_devices[0]);
  g_worker.conserve_pool = conserve_pool;
  g_worker.request = reinterpret_cast<FetchRequest*>(request_ptrs[0]);
  g_worker.control = reinterpret_cast<FetchControl*>(control_ptrs[0]);
  g_worker.packed_base = reinterpret_cast<uint8_t*>(packed_ptr);
  g_worker.packed_bytes = static_cast<uint64_t>(packed_bytes);
  g_worker.staging_base = reinterpret_cast<uint8_t*>(mc_staging_ptr);
  g_worker.staging_bytes = static_cast<uint64_t>(staging_bytes);
  g_worker.frame_stride_bytes = static_cast<uint64_t>(frame_stride_bytes);
  g_worker.payload_bytes = static_cast<uint32_t>(payload_bytes);
  g_worker.destination_slot_bytes =
      static_cast<uint32_t>(destination_slot_bytes);
  g_worker.row_layout = row_layout;
  g_worker.masked_layout = masked_layout;
  g_worker.token_rows = staging_token_rows;
  g_worker.num_layers = static_cast<int>(layer_offsets.size());
  g_worker.num_slots = static_cast<int32_t>(max_requests);
  g_worker.max_pages_per_request = static_cast<int32_t>(max_pages_per_request);
  g_worker.nvls_num_consumers = K;

  if (conserve_pool) {
    g_worker.row_chunk_rows =
        max_pages_per_request * static_cast<int64_t>(g_worker.num_layers);
    const int64_t chunk_bytes =
        g_worker.row_chunk_rows *
        static_cast<int64_t>(sizeof(int32_t) + sizeof(uint32_t));
    int64_t chunks = static_cast<int64_t>(UKV_REQUEST_TABLE_SLOTS);
    if (row_metadata_max_bytes > 0) {
      chunks = std::min(chunks, row_metadata_max_bytes / chunk_bytes);
    }
    TORCH_CHECK(chunks > 0, "row metadata cap ", row_metadata_max_bytes,
                " bytes cannot hold one ", chunk_bytes, "-byte request chunk");
    g_worker.row_chunks_total = chunks;
    g_worker.block_row_capacity = chunks * g_worker.row_chunk_rows;
    g_worker.free_row_chunks.resize(static_cast<size_t>(chunks));
    for (int64_t i = 0; i < chunks; ++i) {
      g_worker.free_row_chunks[static_cast<size_t>(i)] =
          static_cast<int32_t>(chunks - 1 - i);
    }
    g_worker.slot_row_chunks.assign(UKV_REQUEST_TABLE_SLOTS, -1);
    g_worker.row_chunks_high_water = 0;
  } else {
    g_worker.block_row_capacity =
        static_cast<int64_t>(UKV_REQUEST_TABLE_SLOTS) * max_pages_per_request;
  }

  cudaStream_t init_stream = nullptr;
  CHECK_CUDA(cudaStreamCreateWithFlags(&init_stream, cudaStreamNonBlocking));

  const size_t slot_bytes =
      static_cast<size_t>(UKV_REQUEST_TABLE_SLOTS) * sizeof(UkvRequestSlot);
  const size_t rows_bytes =
      static_cast<size_t>(g_worker.block_row_capacity) * sizeof(int32_t);
  const size_t epoch_bytes =
      static_cast<size_t>(g_worker.block_row_capacity) * sizeof(uint32_t);
  const size_t offsets_bytes = layer_offsets.size() * sizeof(uint64_t);
  const size_t needed_arena = sizeof(FetchRequest) + slot_bytes + rows_bytes +
                              epoch_bytes + offsets_bytes + 65536;
  ukv_ensure_host_arena(static_cast<int>(prefill_device), needed_arena);

  ukv_arena_alloc(&g_worker.snapshot, sizeof(FetchRequest));
  CHECK_CUDA(
      cudaMemsetAsync(g_worker.snapshot, 0, sizeof(FetchRequest), init_stream));
  ukv_arena_alloc(&g_worker.slots, slot_bytes);
  CHECK_CUDA(cudaMemsetAsync(g_worker.slots, 0, slot_bytes, init_stream));
  ukv_arena_alloc(&g_worker.block_rows, rows_bytes);
  CHECK_CUDA(
      cudaMemsetAsync(g_worker.block_rows, 0xFF, rows_bytes, init_stream));
  ukv_arena_alloc(&g_worker.row_epochs, epoch_bytes);
  CHECK_CUDA(cudaMemsetAsync(g_worker.row_epochs, 0, epoch_bytes, init_stream));

  std::vector<uint64_t> host_offsets(layer_offsets.size());
  for (size_t i = 0; i < layer_offsets.size(); ++i) {
    TORCH_CHECK(layer_offsets[i] >= 0 &&
                    layer_offsets[i] + payload_bytes <= frame_stride_bytes,
                "layer_offsets[", i, "] out of range");
    host_offsets[i] = static_cast<uint64_t>(layer_offsets[i]);
  }
  ukv_arena_alloc(&g_worker.layer_offsets, offsets_bytes);
  CHECK_CUDA(cudaMemcpyAsync(g_worker.layer_offsets, host_offsets.data(),
                             offsets_bytes, cudaMemcpyHostToDevice,
                             init_stream));

  ukv_arena_alloc(&g_worker.stop_flag, sizeof(int32_t));
  CHECK_CUDA(
      cudaMemsetAsync(g_worker.stop_flag, 0, sizeof(int32_t), init_stream));
  ukv_arena_alloc(&g_worker.next_page_index, sizeof(uint32_t));
  CHECK_CUDA(cudaMemsetAsync(g_worker.next_page_index, 0, sizeof(uint32_t),
                             init_stream));
  ukv_arena_alloc(&g_worker.snapshot_seq, sizeof(uint32_t));
  CHECK_CUDA(
      cudaMemsetAsync(g_worker.snapshot_seq, 0, sizeof(uint32_t), init_stream));
  ukv_arena_alloc(&g_worker.done_count, sizeof(uint32_t));
  CHECK_CUDA(
      cudaMemsetAsync(g_worker.done_count, 0, sizeof(uint32_t), init_stream));
  ukv_arena_alloc(&g_worker.nvls_dispatch_mode, sizeof(uint32_t));
  CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_dispatch_mode, 0, sizeof(uint32_t),
                             init_stream));
  ukv_arena_alloc(&g_worker.nvls_fetch_seqs,
                  UKV_MAX_CONSUMERS * sizeof(uint32_t));
  CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_fetch_seqs, 0,
                             UKV_MAX_CONSUMERS * sizeof(uint32_t),
                             init_stream));
  ukv_arena_alloc(&g_worker.nvls_stats, 19 * sizeof(uint64_t));
  CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_stats, 0, 19 * sizeof(uint64_t),
                             init_stream));

  const char* trace_dir_env = getenv("UNIFIED_KV_NVLS_TRACE_DIR");
  const bool enable_nvls_trace =
      (trace_dir_env != nullptr && trace_dir_env[0] != '\0');
  if (enable_nvls_trace) {
    uint64_t cap = 262144ull;
    const char* cap_env = getenv("UNIFIED_KV_NVLS_TRACE_CAPACITY");
    if (cap_env != nullptr && cap_env[0] != '\0') {
      const long long parsed = std::atoll(cap_env);
      if (parsed >= 1024 && parsed <= (1ll << 22)) {
        uint64_t p2 = 1024ull;
        while (p2 < static_cast<uint64_t>(parsed)) {
          p2 <<= 1;
        }
        cap = p2;
      }
    }
    g_worker.nvls_trace_capacity = cap;
    ukv_arena_alloc(&g_worker.nvls_trace_ring,
                    static_cast<size_t>(cap) * sizeof(UkvNvlsTraceRecord));
    CHECK_CUDA(cudaMemsetAsync(
        g_worker.nvls_trace_ring, 0,
        static_cast<size_t>(cap) * sizeof(UkvNvlsTraceRecord), init_stream));
    ukv_arena_alloc(&g_worker.nvls_trace_cursor, sizeof(uint64_t));
    CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_trace_cursor, 0, sizeof(uint64_t),
                               init_stream));
    ukv_arena_alloc(&g_worker.nvls_clock_req, sizeof(uint32_t));
    CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_clock_req, 0, sizeof(uint32_t),
                               init_stream));
    ukv_arena_alloc(&g_worker.nvls_clock_val, sizeof(uint64_t));
    CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_clock_val, 0, sizeof(uint64_t),
                               init_stream));
  }

  g_worker.slot_ids.assign(UKV_REQUEST_TABLE_SLOTS, UKV_EMPTY_REQUEST_ID);
  g_worker.slot_stamps.assign(UKV_REQUEST_TABLE_SLOTS, 0);
  g_worker.installed.clear();
  g_worker.stamp = 0;

  const UkvResolveContext rctx{g_worker.slots,
                               g_worker.block_rows,
                               g_worker.row_epochs,
                               g_worker.block_row_capacity,
                               g_worker.max_pages_per_request,
                               conserve_pool ? 1 : 0};
  CHECK_CUDA(cudaMemcpyToSymbol(ukv_rctx, &rctx, sizeof(rctx)));

  CHECK_CUDA(
      cudaStreamCreateWithFlags(&g_worker.stream, cudaStreamNonBlocking));
  g_worker.ctrl_stream = init_stream;
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  if (enable_nvls_trace) {
    uint64_t gpu_ns = 0;
    const int64_t t0 = ukv_host_realtime_ns();
    ukv_stamp_globaltimer_kernel<<<1, 1, 0, g_worker.ctrl_stream>>>(
        g_worker.nvls_clock_val);
    CHECK_CUDA(cudaMemcpyAsync(&gpu_ns, g_worker.nvls_clock_val,
                               sizeof(uint64_t), cudaMemcpyDeviceToHost,
                               g_worker.ctrl_stream));
    CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
    const int64_t t1 = ukv_host_realtime_ns();
    g_worker.nvls_init_host_ns = t0 + (t1 - t0) / 2;
    g_worker.nvls_init_gpu_ns = gpu_ns;
  }

  UkvNvlsPersistentArgs args{};
  args.num_consumers = K;
  for (int c = 0; c < K; ++c) {
    args.consumer_controls[c] =
        reinterpret_cast<FetchControl*>(control_ptrs[c]);
    args.consumer_requests[c] =
        reinterpret_cast<FetchRequest*>(request_ptrs[c]);
    args.consumer_unicast_staging[c] =
        reinterpret_cast<uint8_t*>(unicast_staging_ptrs[c]);
  }
  args.mc_staging_base = reinterpret_cast<uint8_t*>(mc_staging_ptr);
  args.staging_bytes = static_cast<uint64_t>(staging_bytes);
  args.snapshot = g_worker.snapshot;
  args.packed_base = g_worker.packed_base;
  args.packed_bytes = g_worker.packed_bytes;
  args.layer_offsets = g_worker.layer_offsets;
  args.num_layers = g_worker.num_layers;
  args.frame_stride_bytes = g_worker.frame_stride_bytes;
  args.payload_bytes = g_worker.payload_bytes;
  args.destination_slot_bytes = g_worker.destination_slot_bytes;
  args.stop_flag = g_worker.stop_flag;
  args.next_page_index = g_worker.next_page_index;
  args.snapshot_seq = g_worker.snapshot_seq;
  args.done_count = g_worker.done_count;
  args.round_dispatch_mode = g_worker.nvls_dispatch_mode;
  args.round_fetch_seqs = g_worker.nvls_fetch_seqs;
  args.nvls_stats = g_worker.nvls_stats;
  args.gather_grace_ns = gather_grace_us > 0
                             ? static_cast<uint64_t>(gather_grace_us) * 1000ull
                             : 0ull;
  args.token_rows = staging_token_rows ? 1 : 0;
  args.row_page_rows = row_layout.page_rows;
  const char* fast_cmp_env = getenv("UNIFIED_KV_NVLS_FAST_CMP");
  args.fast_cmp = (fast_cmp_env == nullptr || fast_cmp_env[0] != '0') ? 1 : 0;
  const char* leader_only_env = getenv("UNIFIED_KV_NVLS_LEADER_ONLY");
  args.leader_only =
      (leader_only_env != nullptr && leader_only_env[0] != '0') ? 1 : 0;
  args.nvls_trace_ring = g_worker.nvls_trace_ring;
  args.nvls_trace_cursor = g_worker.nvls_trace_cursor;
  args.nvls_trace_mask =
      g_worker.nvls_trace_capacity > 0 ? (g_worker.nvls_trace_capacity - 1ull)
                                       : 0ull;
  args.row_value_bytes = row_layout.value_bytes;
  args.nvls_clock_req = g_worker.nvls_clock_req;
  args.nvls_clock_val = g_worker.nvls_clock_val;

  const char* fast_k_env = getenv("UNIFIED_KV_NVLS_FAST_KERNEL");
  const bool fast_k_req =
      (fast_k_env == nullptr || fast_k_env[0] != '0');
  const char* push_env = getenv("UNIFIED_KV_NVLS_PUSH_RING");
  const bool push_req = (push_env == nullptr || push_env[0] != '0');
  const char* poll_env = getenv("UNIFIED_KV_NVLS_POLL_NS");
  uint32_t poll_ns = 64u;
  if (poll_env != nullptr && poll_env[0] != '\0') {
    const int v = atoi(poll_env);
    if (v > 0 && v <= 4096) poll_ns = static_cast<uint32_t>(v);
  }
  args.poll_ns = poll_ns;

  const bool use_fast_p16 =
      fast_k_req && (masked_layout == UKV_MASKED_MLA) &&
      (row_layout.page_rows == 16u) && (args.leader_only != 0) &&
      (args.staging_bytes <= (uint64_t{1} << 35));

  if (use_fast_p16) {
    ukv_arena_alloc(&g_worker.nvls_slot_next_page,
                    UKV_PUSH_RING_SLOTS * sizeof(uint32_t));
    CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_slot_next_page, 0,
                               UKV_PUSH_RING_SLOTS * sizeof(uint32_t),
                               g_worker.ctrl_stream));
    ukv_arena_alloc(&g_worker.nvls_slot_done_count,
                    UKV_PUSH_RING_SLOTS * sizeof(uint32_t));
    CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_slot_done_count, 0,
                               UKV_PUSH_RING_SLOTS * sizeof(uint32_t),
                               g_worker.ctrl_stream));
    ukv_arena_alloc(&g_worker.nvls_slot_total_rows,
                    UKV_PUSH_RING_SLOTS * sizeof(uint32_t));
    CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_slot_total_rows, 0,
                               UKV_PUSH_RING_SLOTS * sizeof(uint32_t),
                               g_worker.ctrl_stream));
    ukv_arena_alloc(&g_worker.nvls_slot_copy_start,
                    UKV_PUSH_RING_SLOTS * sizeof(uint64_t));
    CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_slot_copy_start, 0,
                               UKV_PUSH_RING_SLOTS * sizeof(uint64_t),
                               g_worker.ctrl_stream));
    if (push_req && staging_token_rows) {
      g_worker.push_ring = reinterpret_cast<UkvPushRing*>(ukv_alloc_device(
          static_cast<int64_t>(sizeof(UkvPushRing)), prefill_device));
      args.use_push_ring = 1;
    } else {
      args.use_push_ring = 0;
    }
    const char* hot_wb_env = getenv("UNIFIED_KV_NVLS_HOT_WB");
    const bool hot_wb_req =
        enable_wb_push_ring ||
        (hot_wb_env != nullptr && hot_wb_env[0] != '\0' && hot_wb_env[0] != '0');
    if (hot_wb_req && args.use_push_ring != 0 && conserve_pool) {
      TORCH_CHECK(payload_bytes <= static_cast<int64_t>(UKV_WB_PUSH_PAGE_BYTES),
                  "NVLS hot-WB payload_bytes exceeds UKV_WB_PUSH_PAGE_BYTES");
      TORCH_CHECK(
          (swapped_block_ring_ptr == 0) == (swapped_block_ring_capacity == 0),
          "swapped_block_ring_ptr and capacity must both be set or zero");
      const int owner_c =
          (wb_owner_consumer >= 0 && wb_owner_consumer < K)
              ? static_cast<int>(wb_owner_consumer)
              : static_cast<int>(prefill_device % K);
      g_worker.wb_push_ring = reinterpret_cast<UkvWritebackPushRing*>(
          ukv_alloc_device(static_cast<int64_t>(sizeof(UkvWritebackPushRing)),
                           prefill_device));
      ukv_arena_alloc(&g_worker.nvls_wb_dispatch_word, sizeof(uint64_t));
      CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_wb_dispatch_word, 0,
                                 sizeof(uint64_t), g_worker.ctrl_stream));
      ukv_arena_alloc(&g_worker.nvls_wb_window_done, sizeof(uint32_t));
      CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_wb_window_done, 0,
                                 sizeof(uint32_t), g_worker.ctrl_stream));
      ukv_arena_alloc(&g_worker.nvls_completed_fetch_seq, sizeof(uint32_t));
      CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_completed_fetch_seq, 0,
                                 sizeof(uint32_t), g_worker.ctrl_stream));
      ukv_arena_alloc(&g_worker.nvls_wb_stats, 4 * sizeof(uint64_t));
      CHECK_CUDA(cudaMemsetAsync(g_worker.nvls_wb_stats, 0,
                                 4 * sizeof(uint64_t), g_worker.ctrl_stream));
      g_worker.swapped_block_ring =
          reinterpret_cast<int32_t*>(swapped_block_ring_ptr);
      g_worker.swapped_block_ring_capacity =
          static_cast<uint32_t>(swapped_block_ring_capacity);
      args.wb_push_ring = g_worker.wb_push_ring;
      args.wb_dispatch_word = g_worker.nvls_wb_dispatch_word;
      args.wb_window_done_count = g_worker.nvls_wb_window_done;
      args.completed_fetch_seq = g_worker.nvls_completed_fetch_seq;
      args.wb_stats = g_worker.nvls_wb_stats;
      args.wb_owner_consumer = owner_c;
      args.block_rows = g_worker.block_rows;
      args.row_epochs = g_worker.row_epochs;
      args.swapped_block_ring = g_worker.swapped_block_ring;
      args.swapped_block_ring_capacity = g_worker.swapped_block_ring_capacity;
    }
    CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
    args.push_ring = g_worker.push_ring;
    args.slot_next_page = g_worker.nvls_slot_next_page;
    args.slot_done_count = g_worker.nvls_slot_done_count;
    args.slot_total_rows = g_worker.nvls_slot_total_rows;
    args.slot_copy_start = g_worker.nvls_slot_copy_start;

    const char* fast_thr_env = getenv("UNIFIED_KV_NVLS_FAST_THREADS");
    const bool use_320 =
        (fast_thr_env != nullptr && atoi(fast_thr_env) == 320);
    auto launch_fast = [&](auto tag_push, auto tag_thr) {
      constexpr bool kPush = decltype(tag_push)::value;
      constexpr int kThr = decltype(tag_thr)::value;
      const size_t fast_smem =
          static_cast<size_t>(kThr / 32) * ukv_masked::kFastRowWarpSmemBytes;
      CHECK_CUDA(cudaFuncSetAttribute(
          ukv_peer_fetch_nvls_fast_p16_kernel<kPush, kThr>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(fast_smem)));
      ukv_peer_fetch_nvls_fast_p16_kernel<kPush, kThr>
          <<<static_cast<int>(persistent_ctas), kThr, fast_smem,
             g_worker.stream>>>(args);
    };
    if (args.use_push_ring != 0) {
      if (use_320) {
        launch_fast(std::true_type{}, std::integral_constant<int, 320>{});
      } else {
        launch_fast(std::true_type{}, std::integral_constant<int, 256>{});
      }
    } else {
      if (use_320) {
        launch_fast(std::false_type{}, std::integral_constant<int, 320>{});
      } else {
        launch_fast(std::false_type{}, std::integral_constant<int, 256>{});
      }
    }
  } else {
    const char* nvls_thr_env = getenv("UNIFIED_KV_NVLS_THREADS");
    const int nvls_threads =
        (nvls_thr_env != nullptr && atoi(nvls_thr_env) == 256) ? 256 : 512;

    if (masked_layout == UKV_MASKED_DSV4) {
      ukv_peer_fetch_nvls_persistent_kernel<UKV_MASKED_DSV4, 16u>
          <<<static_cast<int>(persistent_ctas), nvls_threads, 0,
             g_worker.stream>>>(args);
    } else if (row_layout.page_rows == 16u) {
      ukv_peer_fetch_nvls_persistent_kernel<UKV_MASKED_MLA, 16u>
          <<<static_cast<int>(persistent_ctas), nvls_threads, 0,
             g_worker.stream>>>(args);
    } else if (row_layout.page_rows == 32u) {
      ukv_peer_fetch_nvls_persistent_kernel<UKV_MASKED_MLA, 32u>
          <<<static_cast<int>(persistent_ctas), nvls_threads, 0,
             g_worker.stream>>>(args);
    } else {
      ukv_peer_fetch_nvls_persistent_kernel<UKV_MASKED_MLA, 64u>
          <<<static_cast<int>(persistent_ctas), nvls_threads, 0,
             g_worker.stream>>>(args);
    }
  }
  CHECK_CUDA(cudaGetLastError());
  g_worker.running = true;
#endif
}

int64_t ukv_prefill_nvls_push_ring_ptr() {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  if (!g_worker.running || g_worker.push_ring == nullptr) {
    return 0;
  }
  return reinterpret_cast<int64_t>(g_worker.push_ring);
}

int64_t ukv_push_ring_bytes() {
  return static_cast<int64_t>(sizeof(UkvPushRing));
}

int64_t ukv_prefill_nvls_wb_push_ring_ptr() {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  if (!g_worker.running || g_worker.wb_push_ring == nullptr) {
    return 0;
  }
  return reinterpret_cast<int64_t>(g_worker.wb_push_ring);
}

int64_t ukv_wb_push_ring_bytes() {
  return static_cast<int64_t>(sizeof(UkvWritebackPushRing));
}

std::vector<int64_t> ukv_prefill_nvls_wb_stats() {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  if (!g_worker.running || g_worker.nvls_wb_stats == nullptr) {
    return {0, 0, 0, 0};
  }
  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(g_worker.prefill_device));
  uint64_t host[4] = {0, 0, 0, 0};
  CHECK_CUDA(cudaMemcpyAsync(host, g_worker.nvls_wb_stats, sizeof(host),
                             cudaMemcpyDeviceToHost, g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  return {static_cast<int64_t>(host[0]), static_cast<int64_t>(host[1]),
          static_cast<int64_t>(host[2]), static_cast<int64_t>(host[3])};
}

std::tuple<int64_t, int64_t, int64_t, int64_t> ukv_prefill_nvls_stats() {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  if (!g_worker.running || g_worker.nvls_stats == nullptr) {
    return {0, 0, 0, 0};
  }
  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(g_worker.prefill_device));
  uint64_t host[4] = {0, 0, 0, 0};
  CHECK_CUDA(cudaMemcpyAsync(host, g_worker.nvls_stats, sizeof(host),
                             cudaMemcpyDeviceToHost, g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  return {static_cast<int64_t>(host[0]), static_cast<int64_t>(host[1]),
          static_cast<int64_t>(host[2]), static_cast<int64_t>(host[3])};
}

std::vector<int64_t> ukv_prefill_nvls_stats_detail() {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  if (!g_worker.running || g_worker.nvls_stats == nullptr) {
    return std::vector<int64_t>(19, 0);
  }
  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(g_worker.prefill_device));
  uint64_t host[19] = {};
  CHECK_CUDA(cudaMemcpyAsync(host, g_worker.nvls_stats, sizeof(host),
                             cudaMemcpyDeviceToHost, g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  std::vector<int64_t> out(19);
  for (int i = 0; i < 19; ++i) {
    out[i] = static_cast<int64_t>(host[i]);
  }
  return out;
}

std::tuple<int64_t, int64_t, int64_t, int64_t, uint64_t>
ukv_prefill_nvls_trace_layout() {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  return {static_cast<int64_t>(g_worker.nvls_trace_capacity),
          static_cast<int64_t>(sizeof(UkvNvlsTraceRecord)),
          static_cast<int64_t>(g_worker.row_layout.value_bytes),
          g_worker.nvls_init_host_ns, g_worker.nvls_init_gpu_ns};
}

std::tuple<int64_t, int64_t, py::bytes> ukv_prefill_nvls_trace_drain(
    int64_t since_cursor) {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  if (!g_worker.running || g_worker.nvls_trace_ring == nullptr ||
      g_worker.nvls_trace_cursor == nullptr ||
      g_worker.nvls_trace_capacity == 0) {
    return {since_cursor, 0, py::bytes("")};
  }
  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(g_worker.prefill_device));
  uint64_t cur = 0;
  CHECK_CUDA(cudaMemcpyAsync(&cur, g_worker.nvls_trace_cursor, sizeof(uint64_t),
                             cudaMemcpyDeviceToHost, g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  uint64_t begin = since_cursor > 0 ? static_cast<uint64_t>(since_cursor) : 0;
  if (cur <= begin) {
    return {static_cast<int64_t>(cur), 0, py::bytes("")};
  }
  const uint64_t cap = g_worker.nvls_trace_capacity;
  uint64_t lost = 0;
  if (cur - begin > cap) {
    lost = (cur - begin) - cap;
    begin = cur - cap;
  }
  const uint64_t count = cur - begin;
  std::vector<UkvNvlsTraceRecord> buf(static_cast<size_t>(count));
  const uint64_t first = begin & (cap - 1ull);
  const uint64_t head = std::min(count, cap - first);
  CHECK_CUDA(cudaMemcpyAsync(
      buf.data(), g_worker.nvls_trace_ring + first,
      static_cast<size_t>(head) * sizeof(UkvNvlsTraceRecord),
      cudaMemcpyDeviceToHost, g_worker.ctrl_stream));
  if (count > head) {
    CHECK_CUDA(cudaMemcpyAsync(
        buf.data() + head, g_worker.nvls_trace_ring,
        static_cast<size_t>(count - head) * sizeof(UkvNvlsTraceRecord),
        cudaMemcpyDeviceToHost, g_worker.ctrl_stream));
  }
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  // Compact only validated non-overwritten records (stamp == seq + 1).
  size_t valid = 0;
  for (uint64_t i = 0; i < count; ++i) {
    if (buf[static_cast<size_t>(i)].stamp == begin + 1ull + i) {
      if (valid != static_cast<size_t>(i)) {
        buf[valid] = buf[static_cast<size_t>(i)];
      }
      ++valid;
    } else {
      ++lost;
    }
  }
  return {static_cast<int64_t>(cur), static_cast<int64_t>(lost),
          py::bytes(reinterpret_cast<const char*>(buf.data()),
                    valid * sizeof(UkvNvlsTraceRecord))};
}

std::tuple<int64_t, uint64_t, int64_t> ukv_prefill_nvls_clock_anchor() {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  if (!g_worker.running || g_worker.nvls_clock_req == nullptr ||
      g_worker.nvls_clock_val == nullptr) {
    return {g_worker.nvls_init_host_ns, g_worker.nvls_init_gpu_ns, -1};
  }
  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(g_worker.prefill_device));
  const uint32_t one = 1u;
  uint32_t pending = 1u;
  uint64_t gpu_ns = 0;
  const int64_t t0 = ukv_host_realtime_ns();
  CHECK_CUDA(cudaMemcpyAsync(g_worker.nvls_clock_req, &one, sizeof(uint32_t),
                             cudaMemcpyHostToDevice, g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  const int64_t deadline = t0 + 5000000ll;  // 5 ms bound
  while (pending != 0u && ukv_host_realtime_ns() < deadline) {
    CHECK_CUDA(cudaMemcpyAsync(&pending, g_worker.nvls_clock_req,
                               sizeof(uint32_t), cudaMemcpyDeviceToHost,
                               g_worker.ctrl_stream));
    CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  }
  const int64_t t1 = ukv_host_realtime_ns();
  if (pending != 0u) {
    return {g_worker.nvls_init_host_ns, g_worker.nvls_init_gpu_ns, -1};
  }
  CHECK_CUDA(cudaMemcpyAsync(&gpu_ns, g_worker.nvls_clock_val, sizeof(uint64_t),
                             cudaMemcpyDeviceToHost, g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  return {t0 + (t1 - t0) / 2, gpu_ns, t1 - t0};
}

// Install one request's logical->physical rows. Returns the evicted request id,
// or 0 when nothing was evicted.
int64_t ukv_prefill_install_request(int64_t prefill_request_id,
                                    const torch::Tensor& block_rows,
                                    int64_t request_generation) {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  TORCH_CHECK(g_worker.running, "peer fetch worker is not running");
  TORCH_CHECK(prefill_request_id > 0,
              "prefill_request_id must be positive; 0 and -1 mark empty and "
              "removed request slots");
  TORCH_CHECK(request_generation >= 0,
              "request_generation must be non-negative");
  const auto rows = block_rows.to(torch::kInt32).contiguous().cpu();
  // Conservation gives every peer-fetch layer its own row namespace, and
  // per-layer warm releases make the namespaces diverge across requests, so
  // the install must carry one row per layer. The legacy single-namespace
  // path keeps the 1D representative row.
  int64_t num_pages = 0;
  if (g_worker.conserve_pool) {
    TORCH_CHECK(rows.dim() == 2,
                "conservation installs one block row per layer, got a ",
                rows.dim(), "D tensor");
    TORCH_CHECK(rows.size(0) == g_worker.num_layers, "block_rows has ",
                rows.size(0), " layers, the engine has ", g_worker.num_layers);
    num_pages = rows.size(1);
  } else {
    TORCH_CHECK(rows.dim() == 1, "block_rows must be 1D");
    num_pages = rows.numel();
  }
  TORCH_CHECK(num_pages > 0, "block_rows must be non-empty");
  TORCH_CHECK(num_pages <= g_worker.max_pages_per_request, "block_rows has ",
              num_pages, " pages, capacity is ",
              g_worker.max_pages_per_request);

  const uint64_t request_id = static_cast<uint64_t>(prefill_request_id);
  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(g_worker.prefill_device));

  int32_t slot = -1;
  int64_t evicted = 0;
  const auto existing = g_worker.installed.find(request_id);
  if (existing != g_worker.installed.end()) {
    slot = existing->second;
  } else {
    if (static_cast<int64_t>(g_worker.installed.size()) >= g_worker.num_slots) {
      TORCH_CHECK(
          !g_worker.conserve_pool,
          "Unified KV conservation request table is full; active request "
          "slots are not evictable");
      // Array-position LRU: retire the least recently installed position.
      uint64_t victim_stamp = ~uint64_t{0};
      int32_t victim = -1;
      for (int32_t i = 0; i < UKV_REQUEST_TABLE_SLOTS; ++i) {
        if (g_worker.slot_ids[i] != UKV_EMPTY_REQUEST_ID &&
            g_worker.slot_ids[i] != UKV_TOMBSTONE_REQUEST_ID &&
            g_worker.slot_stamps[i] < victim_stamp) {
          victim_stamp = g_worker.slot_stamps[i];
          victim = i;
        }
      }
      TORCH_CHECK(victim >= 0, "request table is full but has no victim");
      evicted = static_cast<int64_t>(g_worker.slot_ids[victim]);
      ukv_remove_request_locked(g_worker.slot_ids[victim]);
    }
    slot = ukv_find_free_slot(request_id);
    TORCH_CHECK(slot >= 0, "no free request table slot for request ",
                prefill_request_id);
  }

  int64_t row_offset = 0;
  if (g_worker.conserve_pool) {
    if (existing != g_worker.installed.end()) {
      row_offset = static_cast<int64_t>(
                       g_worker.slot_row_chunks[static_cast<size_t>(slot)]) *
                   g_worker.row_chunk_rows;
    } else {
      TORCH_CHECK(!g_worker.free_row_chunks.empty(),
                  "Unified KV row metadata arena is full with ",
                  g_worker.row_chunks_total,
                  " live request chunks; conservation fails the install "
                  "closed instead of evicting an active request");
      const int32_t chunk = g_worker.free_row_chunks.back();
      g_worker.free_row_chunks.pop_back();
      g_worker.slot_row_chunks[static_cast<size_t>(slot)] = chunk;
      row_offset = static_cast<int64_t>(chunk) * g_worker.row_chunk_rows;
      const int64_t in_use =
          g_worker.row_chunks_total -
          static_cast<int64_t>(g_worker.free_row_chunks.size());
      g_worker.row_chunks_high_water =
          std::max(g_worker.row_chunks_high_water, in_use);
    }
  } else {
    row_offset = static_cast<int64_t>(slot) * g_worker.max_pages_per_request;
  }
  UkvRequestSlot host_slot{};
  host_slot.prefill_request_id = request_id;
  host_slot.num_pages = static_cast<int32_t>(num_pages);
  host_slot.row_offset = static_cast<int32_t>(row_offset);
  host_slot.request_generation = static_cast<uint32_t>(request_generation);

  const int32_t* row_base = rows.const_data_ptr<int32_t>();
  for (int layer = 0;
       layer < (g_worker.conserve_pool ? g_worker.num_layers : 1); ++layer) {
    const int64_t layer_row_offset =
        row_offset +
        static_cast<int64_t>(layer) * g_worker.max_pages_per_request;
    const int32_t* source =
        row_base +
        (g_worker.conserve_pool ? static_cast<int64_t>(layer) * num_pages : 0);
    CHECK_CUDA(cudaMemcpyAsync(g_worker.block_rows + layer_row_offset, source,
                               static_cast<size_t>(num_pages) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, g_worker.ctrl_stream));
    CHECK_CUDA(
        cudaMemsetAsync(g_worker.row_epochs + layer_row_offset, 0,
                        static_cast<size_t>(num_pages) * sizeof(uint32_t),
                        g_worker.ctrl_stream));
  }
  // num_pages, row_offset, and request_generation are adjacent, so one copy
  // publishes all three. The id is what makes the slot visible to the kernel,
  // so it must land last.
  CHECK_CUDA(cudaMemcpyAsync(&g_worker.slots[slot].num_pages,
                             &host_slot.num_pages, 3 * sizeof(int32_t),
                             cudaMemcpyHostToDevice, g_worker.ctrl_stream));
  CHECK_CUDA(cudaMemcpyAsync(&g_worker.slots[slot].prefill_request_id,
                             &request_id, sizeof(uint64_t),
                             cudaMemcpyHostToDevice, g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));

  g_worker.slot_ids[slot] = request_id;
  g_worker.slot_stamps[slot] = ++g_worker.stamp;
  g_worker.installed[request_id] = slot;
  return evicted;
}

bool ukv_prefill_remove_request(int64_t prefill_request_id) {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  TORCH_CHECK(g_worker.running, "peer fetch worker is not running");
  return ukv_remove_request_locked(static_cast<uint64_t>(prefill_request_id));
}

// Row-arena metrics: (chunk_bytes, chunks_total, chunks_in_use, high_water).
std::vector<int64_t> ukv_row_metadata_stats() {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  const int64_t in_use = g_worker.row_chunks_total -
                         static_cast<int64_t>(g_worker.free_row_chunks.size());
  return {g_worker.row_chunk_rows *
              static_cast<int64_t>(sizeof(int32_t) + sizeof(uint32_t)),
          g_worker.row_chunks_total, in_use, g_worker.row_chunks_high_water};
}

int64_t ukv_prefill_mark_pages_decode(int64_t prefill_request_id,
                                      const torch::Tensor& logical_page_ids,
                                      int64_t layer_index) {
  TORCH_CHECK(logical_page_ids.scalar_type() == torch::kInt32,
              "logical_page_ids must have dtype int32");
  TORCH_CHECK(!logical_page_ids.device().is_cuda(),
              "logical_page_ids must be a CPU tensor");
  TORCH_CHECK(logical_page_ids.is_contiguous(),
              "logical_page_ids must be contiguous");
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  TORCH_CHECK(g_worker.running, "peer fetch worker is not running");
  const auto it =
      g_worker.installed.find(static_cast<uint64_t>(prefill_request_id));
  TORCH_CHECK(it != g_worker.installed.end(), "unknown prefill request id ",
              prefill_request_id);
  // Conservation gives every layer its own row namespace, so the warm set is
  // released one layer at a time; marking every layer with one page set would
  // alias ownership across layers whose warm sets differ.
  int layer_begin = 0;
  int layer_end = 1;
  if (g_worker.conserve_pool) {
    TORCH_CHECK(layer_index >= 0 && layer_index < g_worker.num_layers,
                "conservation warm release requires a valid layer_index, got ",
                layer_index);
    layer_begin = static_cast<int>(layer_index);
    layer_end = layer_begin + 1;
  }
  const int32_t slot = it->second;
  int32_t num_pages = 0;
  CHECK_CUDA(cudaMemcpyAsync(&num_pages, &g_worker.slots[slot].num_pages,
                             sizeof(num_pages), cudaMemcpyDeviceToHost,
                             g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  TORCH_CHECK(num_pages > 0 && num_pages <= g_worker.max_pages_per_request,
              "request slot has invalid page count ", num_pages);
  const int32_t count = static_cast<int32_t>(logical_page_ids.numel());
  const auto* pages = logical_page_ids.const_data_ptr<int32_t>();
  std::vector<int32_t> current(static_cast<size_t>(count));
  const int64_t row_offset =
      g_worker.conserve_pool
          ? static_cast<int64_t>(
                g_worker.slot_row_chunks[static_cast<size_t>(slot)]) *
                g_worker.row_chunk_rows
          : static_cast<int64_t>(slot) * g_worker.max_pages_per_request;
  const int64_t checked_row_offset =
      row_offset +
      static_cast<int64_t>(layer_begin) * g_worker.max_pages_per_request;
  for (int32_t i = 0; i < count; ++i) {
    TORCH_CHECK(pages[i] >= 0 && pages[i] < num_pages, "logical page ",
                pages[i], " is outside the request");
    CHECK_CUDA(cudaMemcpyAsync(
        &current[static_cast<size_t>(i)],
        g_worker.block_rows + checked_row_offset + pages[i], sizeof(int32_t),
        cudaMemcpyDeviceToHost, g_worker.ctrl_stream));
    CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
    TORCH_CHECK(current[static_cast<size_t>(i)] >= 0, "logical page ", pages[i],
                " is not producer-owned");
  }
  const int32_t owned_by_decode = UKV_ROW_OWNED_BY_DECODE;
  for (int32_t i = 0; i < count; ++i) {
    uint32_t epoch = 0;
    for (int layer = layer_begin; layer < layer_end; ++layer) {
      const int64_t row =
          row_offset +
          static_cast<int64_t>(layer) * g_worker.max_pages_per_request +
          pages[i];
      CHECK_CUDA(cudaMemcpyAsync(&epoch, g_worker.row_epochs + row,
                                 sizeof(epoch), cudaMemcpyDeviceToHost,
                                 g_worker.ctrl_stream));
      CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
      TORCH_CHECK((epoch & 1u) == 0u, "logical page ", pages[i],
                  " row epoch is unstable");
      const uint32_t odd_epoch = epoch + 1u;
      CHECK_CUDA(cudaMemcpyAsync(g_worker.row_epochs + row, &odd_epoch,
                                 sizeof(odd_epoch), cudaMemcpyHostToDevice,
                                 g_worker.ctrl_stream));
      CHECK_CUDA(cudaMemcpyAsync(g_worker.block_rows + row, &owned_by_decode,
                                 sizeof(int32_t), cudaMemcpyHostToDevice,
                                 g_worker.ctrl_stream));
      const uint32_t even_epoch = odd_epoch + 1u;
      CHECK_CUDA(cudaMemcpyAsync(g_worker.row_epochs + row, &even_epoch,
                                 sizeof(even_epoch), cudaMemcpyHostToDevice,
                                 g_worker.ctrl_stream));
      CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
    }
  }
  return count;
}

// Conservation warm release of one request across layers in one call. Layer
// i marks logical_page_ids[page_offsets[i]:page_offsets[i + 1]] in layer
// layer_indices[i]. Every row is validated before any is written, so a
// rejected release publishes nothing. The writes are stream write-value
// operations, which the GPU front end runs in order without SMs (a second
// kernel next to the resident engine is not an option): odd epochs, a system
// barrier, decode-owned rows, a barrier, even epochs -- each row's seqlock
// order is that of the per-row path.
int64_t ukv_prefill_mark_pages_decode_layers(
    int64_t prefill_request_id, const torch::Tensor& layer_indices,
    const torch::Tensor& page_offsets, const torch::Tensor& logical_page_ids) {
  for (const auto* tensor :
       {&layer_indices, &page_offsets, &logical_page_ids}) {
    TORCH_CHECK(tensor->scalar_type() == torch::kInt32 &&
                    !tensor->device().is_cuda() && tensor->is_contiguous() &&
                    tensor->dim() == 1,
                "layer marks must be contiguous 1D int32 CPU tensors");
  }
  const int64_t num_marks = layer_indices.numel();
  TORCH_CHECK(page_offsets.numel() == num_marks + 1,
              "page_offsets needs one entry per layer plus one");
  const auto* layers = layer_indices.const_data_ptr<int32_t>();
  const auto* offsets = page_offsets.const_data_ptr<int32_t>();
  const auto* pages = logical_page_ids.const_data_ptr<int32_t>();
  TORCH_CHECK(offsets[0] == 0 && offsets[num_marks] == logical_page_ids.numel(),
              "page_offsets must span logical_page_ids");
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  TORCH_CHECK(g_worker.running, "peer fetch worker is not running");
  TORCH_CHECK(g_worker.conserve_pool,
              "per-layer warm release requires the conserved pool");
  const auto it =
      g_worker.installed.find(static_cast<uint64_t>(prefill_request_id));
  TORCH_CHECK(it != g_worker.installed.end(), "unknown prefill request id ",
              prefill_request_id);
  if (logical_page_ids.numel() == 0) {
    return 0;
  }
  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(g_worker.prefill_device));
  const int32_t slot = it->second;
  int32_t num_pages = 0;
  CHECK_CUDA(cudaMemcpyAsync(&num_pages, &g_worker.slots[slot].num_pages,
                             sizeof(num_pages), cudaMemcpyDeviceToHost,
                             g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  TORCH_CHECK(num_pages > 0 && num_pages <= g_worker.max_pages_per_request,
              "request slot has invalid page count ", num_pages);
  int32_t layer_min = g_worker.num_layers;
  int32_t layer_max = -1;
  for (int64_t i = 0; i < num_marks; ++i) {
    TORCH_CHECK(layers[i] >= 0 && layers[i] < g_worker.num_layers,
                "conservation warm release requires a valid layer_index, got ",
                layers[i]);
    TORCH_CHECK(offsets[i] <= offsets[i + 1],
                "page_offsets must be non-decreasing");
    if (offsets[i] == offsets[i + 1]) continue;
    layer_min = std::min(layer_min, layers[i]);
    layer_max = std::max(layer_max, layers[i]);
  }
  if (layer_max < 0) {
    return 0;
  }
  const int64_t stride = g_worker.max_pages_per_request;
  const int64_t span_base =
      static_cast<int64_t>(
          g_worker.slot_row_chunks[static_cast<size_t>(slot)]) *
          g_worker.row_chunk_rows +
      static_cast<int64_t>(layer_min) * stride;
  const int64_t span =
      static_cast<int64_t>(layer_max - layer_min) * stride + num_pages;
  std::vector<int32_t> rows(static_cast<size_t>(span));
  std::vector<uint32_t> epochs(static_cast<size_t>(span));
  CHECK_CUDA(cudaMemcpyAsync(rows.data(), g_worker.block_rows + span_base,
                             static_cast<size_t>(span) * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, g_worker.ctrl_stream));
  CHECK_CUDA(cudaMemcpyAsync(epochs.data(), g_worker.row_epochs + span_base,
                             static_cast<size_t>(span) * sizeof(uint32_t),
                             cudaMemcpyDeviceToHost, g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  const int64_t count = logical_page_ids.numel();
  std::vector<int64_t> targets;
  targets.reserve(static_cast<size_t>(count));
  std::vector<uint8_t> seen(static_cast<size_t>(span), 0);
  for (int64_t i = 0; i < num_marks; ++i) {
    for (int32_t k = offsets[i]; k < offsets[i + 1]; ++k) {
      TORCH_CHECK(pages[k] >= 0 && pages[k] < num_pages, "logical page ",
                  pages[k], " is outside the request");
      const int64_t local =
          static_cast<int64_t>(layers[i] - layer_min) * stride + pages[k];
      TORCH_CHECK(!seen[static_cast<size_t>(local)], "logical page ", pages[k],
                  " of layer ", layers[i], " is marked twice");
      seen[static_cast<size_t>(local)] = 1;
      TORCH_CHECK(rows[static_cast<size_t>(local)] >= 0, "logical page ",
                  pages[k], " of layer ", layers[i], " is not producer-owned");
      TORCH_CHECK((epochs[static_cast<size_t>(local)] & 1u) == 0u,
                  "logical page ", pages[k], " of layer ", layers[i],
                  " row epoch is unstable");
      targets.push_back(local);
    }
  }

  // Rows are published in chunks so no row stays odd for long: a writeback
  // that validates an odd epoch faults instead of waiting.
  constexpr size_t kMarkChunkRows = 2048;
  std::vector<CUstreamBatchMemOpParams> ops;
  ops.reserve(3 * targets.size() + 2 * (targets.size() / kMarkChunkRows + 1));
  const auto write = [&](const void* address, uint32_t value) {
    CUstreamBatchMemOpParams op{};
    op.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    op.writeValue.address = reinterpret_cast<CUdeviceptr>(address);
    op.writeValue.value = value;
    op.writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
    ops.push_back(op);
  };
  const auto barrier = [&]() {
    CUstreamBatchMemOpParams op{};
    op.memoryBarrier.operation = CU_STREAM_MEM_OP_BARRIER;
    op.memoryBarrier.flags = CU_STREAM_MEMORY_BARRIER_TYPE_SYS;
    ops.push_back(op);
  };
  for (size_t begin = 0; begin < targets.size(); begin += kMarkChunkRows) {
    const size_t end = std::min(targets.size(), begin + kMarkChunkRows);
    for (size_t i = begin; i < end; ++i) {
      write(g_worker.row_epochs + span_base + targets[i],
            epochs[static_cast<size_t>(targets[i])] + 1u);
    }
    barrier();
    for (size_t i = begin; i < end; ++i) {
      write(g_worker.block_rows + span_base + targets[i],
            static_cast<uint32_t>(UKV_ROW_OWNED_BY_DECODE));
    }
    barrier();
    for (size_t i = begin; i < end; ++i) {
      write(g_worker.row_epochs + span_base + targets[i],
            epochs[static_cast<size_t>(targets[i])] + 2u);
    }
  }
  if (g_worker.mark_stream == nullptr) {
    CHECK_CUDA(cudaStreamCreateWithFlags(&g_worker.mark_stream,
                                         cudaStreamNonBlocking));
  }
  constexpr size_t kMaxBatchMemOps = 255;
  for (size_t first = 0; first < ops.size(); first += kMaxBatchMemOps) {
    const auto n = static_cast<unsigned int>(
        std::min(kMaxBatchMemOps, ops.size() - first));
    CHECK_CU(
        cuStreamBatchMemOp(reinterpret_cast<CUstream>(g_worker.mark_stream), n,
                           ops.data() + first, 0));
  }
  CHECK_CUDA(cudaStreamSynchronize(g_worker.mark_stream));
  return count;
}

// Current rows of an installed request as int32 [layers, pages]; one layer
// unless conserving. Callers read after the request's writebacks retired, so
// a row whose epoch is odd or moves during the read is an error, not a retry.
torch::Tensor ukv_prefill_request_rows(int64_t prefill_request_id) {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  TORCH_CHECK(g_worker.running, "peer fetch worker is not running");
  const auto it =
      g_worker.installed.find(static_cast<uint64_t>(prefill_request_id));
  TORCH_CHECK(it != g_worker.installed.end(), "unknown prefill request id ",
              prefill_request_id);
  const int32_t slot = it->second;
  int32_t num_pages = 0;
  CHECK_CUDA(cudaMemcpyAsync(&num_pages, &g_worker.slots[slot].num_pages,
                             sizeof(num_pages), cudaMemcpyDeviceToHost,
                             g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  TORCH_CHECK(num_pages > 0 && num_pages <= g_worker.max_pages_per_request,
              "request slot has invalid page count ", num_pages);
  const int layers = g_worker.conserve_pool ? g_worker.num_layers : 1;
  const int64_t row_offset =
      g_worker.conserve_pool
          ? static_cast<int64_t>(
                g_worker.slot_row_chunks[static_cast<size_t>(slot)]) *
                g_worker.row_chunk_rows
          : static_cast<int64_t>(slot) * g_worker.max_pages_per_request;
  auto rows = torch::empty({layers, num_pages}, torch::dtype(torch::kInt32));
  std::vector<uint32_t> before(static_cast<size_t>(num_pages));
  std::vector<uint32_t> after(static_cast<size_t>(num_pages));
  const size_t bytes = static_cast<size_t>(num_pages) * sizeof(int32_t);
  for (int layer = 0; layer < layers; ++layer) {
    const int64_t base = row_offset + static_cast<int64_t>(layer) *
                                          g_worker.max_pages_per_request;
    CHECK_CUDA(cudaMemcpyAsync(before.data(), g_worker.row_epochs + base, bytes,
                               cudaMemcpyDeviceToHost, g_worker.ctrl_stream));
    CHECK_CUDA(cudaMemcpyAsync(
        rows.data_ptr<int32_t>() + static_cast<int64_t>(layer) * num_pages,
        g_worker.block_rows + base, bytes, cudaMemcpyDeviceToHost,
        g_worker.ctrl_stream));
    CHECK_CUDA(cudaMemcpyAsync(after.data(), g_worker.row_epochs + base, bytes,
                               cudaMemcpyDeviceToHost, g_worker.ctrl_stream));
    CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
    for (int32_t page = 0; page < num_pages; ++page) {
      const size_t index = static_cast<size_t>(page);
      TORCH_CHECK((before[index] & 1u) == 0u && before[index] == after[index],
                  "row of layer ", layer, " page ", page,
                  " changed while being read");
    }
  }
  return rows;
}

void ukv_prefill_stop_worker() {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  if (!g_worker.running) {
    return;
  }
  const at::cuda::CUDAGuard guard(
      static_cast<c10::DeviceIndex>(g_worker.prefill_device));
  const int32_t stop = 1;
  CHECK_CUDA(cudaMemcpyAsync(g_worker.stop_flag, &stop, sizeof(stop),
                             cudaMemcpyHostToDevice, g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.ctrl_stream));
  CHECK_CUDA(cudaStreamSynchronize(g_worker.stream));
  CHECK_CUDA(cudaStreamDestroy(g_worker.stream));
  if (g_worker.ctrl_stream != nullptr) {
    CHECK_CUDA(cudaStreamDestroy(g_worker.ctrl_stream));
  }
  if (g_worker.writeback_stream != nullptr) {
    CHECK_CUDA(cudaStreamSynchronize(g_worker.writeback_stream));
    CHECK_CUDA(cudaStreamDestroy(g_worker.writeback_stream));
  }
  if (g_worker.mark_stream != nullptr) {
    CHECK_CUDA(cudaStreamDestroy(g_worker.mark_stream));
  }

  ukv_collect_writeback_timing(true);
  if (g_worker.writeback_timing_capacity > 0) {
    CHECK_CUDA(cudaStreamDestroy(g_worker.writeback_timing_stream));
    CHECK_CUDA(cudaFreeHost(g_worker.writeback_timing_host_records));
    CHECK_CUDA(cudaFreeHost(g_worker.writeback_timing_host_ready));
    CHECK_CUDA(cudaFreeHost(g_worker.writeback_timing_host_counts));
    ukv_free_device(reinterpret_cast<int64_t>(g_worker.writeback_timing_ready));
    ukv_free_device(
        reinterpret_cast<int64_t>(g_worker.writeback_timing_records));
    ukv_free_device(reinterpret_cast<int64_t>(g_worker.writeback_timing_slots));
    ukv_free_device(
        reinterpret_cast<int64_t>(g_worker.writeback_timing_counts));
  }
  auto maybe_free = [](void* p) {
    if (p != nullptr && !ukv_in_host_arena(p)) {
      ukv_free_device(reinterpret_cast<int64_t>(p));
    }
  };
  maybe_free(g_worker.snapshot);
  maybe_free(g_worker.slots);
  maybe_free(g_worker.block_rows);
  maybe_free(g_worker.row_epochs);
  maybe_free(g_worker.layer_locks);
  maybe_free(g_worker.layer_offsets);
  maybe_free(g_worker.stop_flag);
  maybe_free(g_worker.next_page_index);
  maybe_free(g_worker.snapshot_seq);
  maybe_free(g_worker.done_count);
  maybe_free(g_worker.nvls_dispatch_mode);
  maybe_free(g_worker.nvls_fetch_seqs);
  maybe_free(g_worker.nvls_stats);
  maybe_free(g_worker.push_ring);
  maybe_free(g_worker.nvls_slot_next_page);
  maybe_free(g_worker.nvls_slot_done_count);
  maybe_free(g_worker.nvls_slot_total_rows);
  maybe_free(g_worker.nvls_slot_copy_start);
  maybe_free(g_worker.wb_push_ring);
  maybe_free(g_worker.nvls_wb_dispatch_word);
  maybe_free(g_worker.nvls_wb_window_done);
  maybe_free(g_worker.nvls_completed_fetch_seq);
  maybe_free(g_worker.nvls_wb_stats);
#if defined(UKV_ENABLE_TMA)
  maybe_free(g_worker.source_descriptors);
  maybe_free(g_worker.staging_descriptor);
#endif
  g_worker = UkvWorker{};
}

py::dict ukv_prefill_writeback_timing() {
  std::lock_guard<std::mutex> lock(g_worker_mutex);
  if (g_worker.running) ukv_collect_writeback_timing(false);
  const auto& snapshot = g_writeback_timing_snapshot;
  py::dict result;
  result["schema_version"] = 2;
  result["enabled"] = snapshot.capacity != 0;
  result["final"] = snapshot.final;
  result["clock"] = "device-local globaltimer, nanoseconds";
  result["prefill_device"] = snapshot.prefill_device;
  result["decode_device"] = snapshot.decode_device;
  result["payload_bytes"] = snapshot.payload_bytes;
  result["capacity"] = snapshot.capacity;
  result["observed"] = snapshot.counts.observed;
  result["dropped"] = snapshot.counts.dropped;
  result["columns"] = py::make_tuple(
      "descriptor_slot", "writeback_seq", "layer_index", "entry_count",
      "required_fetch_seq", "first_pending_fetch_seq", "fetch_wait_checks",
      "first_seen_ns", "fetch_wait_begin_ns", "work_begin_ns", "done_ns",
      "dispatch_ns", "validation_ns", "copy_ns", "metadata_ns", "ack_ns",
      "copied_entries", "committed_entries", "fault_code", "fault_detail");
  py::list records;
  for (const auto& row : snapshot.records) {
    records.append(py::make_tuple(
        row.descriptor_slot, row.writeback_seq, row.layer_index,
        row.entry_count, row.required_fetch_seq, row.first_pending_fetch_seq,
        row.fetch_wait_checks, row.first_seen_ns, row.fetch_wait_begin_ns,
        row.work_begin_ns, row.done_ns, row.dispatch_ns,
        row.stage_ns[UKV_WB_VALIDATE], row.stage_ns[UKV_WB_COPY],
        row.stage_ns[UKV_WB_METADATA], row.stage_ns[UKV_WB_ACK],
        row.copied_entries, row.committed_entries, row.fault_code,
        row.fault_detail));
  }
  result["records"] = records;
  return result;
}

bool ukv_prefill_worker_running() { return g_worker.running; }

int64_t ukv_prefill_installed_count() {
  return static_cast<int64_t>(g_worker.installed.size());
}

// Debug counters (UKV_DEBUG_TIMING): 8 int64 cycle/count slots.
torch::Tensor ukv_debug_times() {
  auto out = torch::zeros({32}, torch::TensorOptions().dtype(torch::kInt64));
  if (g_worker.debug_times != nullptr) {
    CHECK_CUDA(cudaMemcpy(out.data_ptr(), g_worker.debug_times,
                          9 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.data_ptr<int64_t>() + 16,
                          g_worker.debug_times + 16, 16 * sizeof(uint64_t),
                          cudaMemcpyDeviceToHost));
  }
  if (g_worker.debug_consumer != nullptr) {
    CHECK_CUDA(cudaMemcpy(out.data_ptr<int64_t>() + 9, g_worker.debug_consumer,
                          7 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  }
  return out;
}

// The producer's own globaltimer stamps (slots 10, 11, 12, 15).
torch::Tensor ukv_producer_stamps() {
  auto out = torch::zeros({32}, torch::TensorOptions().dtype(torch::kInt64));
  if (g_worker.debug_times != nullptr) {
    CHECK_CUDA(cudaMemcpy(out.data_ptr(), g_worker.debug_times,
                          32 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  }
  return out;
}

int64_t ukv_tma_tile_columns_for(int64_t payload_bytes,
                                 int64_t frame_stride_bytes,
                                 int64_t destination_slot_bytes,
                                 int64_t layer_offset_gcd) {
  return static_cast<int64_t>(
      ukv_pick_tma_tile_columns(static_cast<uint64_t>(payload_bytes),
                                static_cast<uint64_t>(frame_stride_bytes),
                                static_cast<uint64_t>(destination_slot_bytes),
                                static_cast<uint64_t>(layer_offset_gcd)));
}

bool ukv_has_tma() {
#if defined(UKV_ENABLE_TMA)
  return true;
#else
  return false;
#endif
}

// ---------------------------------------------------------------------------
// Phase B-1: backend publish worker
//
// The publish+map launch sequence is pure enqueueing: no sync, no GIL, no
// D2H. Running it on a dedicated thread keeps it AHEAD of the GPU — the
// fused graph's flag spin consumes its output, and a publisher that merely
// keeps pace turns every jitter into a GPU bubble. The single device
// ordering edge into each task is one event the main thread records at
// submit time; that point on the main stream already follows this layer's
// detect launch, the previous layer's fused-graph replay, and the previous
// layer's consumed record (main-stream program order), so it covers both
// the detect_done and the prev_consumed edges of plan §6.
// ---------------------------------------------------------------------------

namespace {

struct UkvPublishTask {
  // at::Tensor members only (refcount is thread-safe); no py::object —
  // the worker thread must never need the GIL.
  torch::Tensor topk_i32;
  torch::Tensor is_remote;
  torch::Tensor is_valid;
  torch::Tensor token_to_request;
  torch::Tensor prefill_request_ids;
  torch::Tensor out_indices;
  torch::Tensor out_counts;
  // copy_mode 9 (see ukv_build_and_publish_plan); undefined otherwise.
  torch::Tensor row_masks_out;
  torch::Tensor whole_pages_out;
  torch::Tensor staging_rows_out;  // token-addressed staging only
  int64_t max_staging_rows = 0;
  int64_t full_pages_per_request = 0;
  int64_t num_requests = 0;
  int64_t storage_block_size = 0;
  int64_t fetch_seq = 0;
  int64_t layer_index = 0;
  int64_t staging_slot_base = 0;
  int64_t slot_wait_iters = 0;
  int64_t control_ptr = 0;
  int64_t request_ptr = 0;
  int64_t flag_slot_ptr = 0;
  int64_t wait_event = 0;  // cudaEvent_t, recorded by the main thread
  int64_t task_id = 0;
};

class UkvPublishWorker {
 public:
  explicit UkvPublishWorker(int64_t device_index)
      : device_index_(device_index) {
    worker_ = std::thread([this] { run(); });
  }
  ~UkvPublishWorker() { stop(); }

  int64_t submit(UkvPublishTask task) {
    std::lock_guard<std::mutex> lock(mutex_);
    task.task_id = ++seq_;
    queue_.push_back(std::move(task));
    cv_.notify_one();
    return seq_;
  }

  // Blocking fetch of a task's publish outputs. In practice the caller (the
  // deferred page-slot resolver) runs long after the publish completed — the
  // admission drain for the layer orders after the fused replay, which
  // orders after the flag spin, which orders after this publish — so the
  // wait is a correctness net, not a synchronization point.
  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> outputs(
      int64_t task_id) {
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [&] {
      return outputs_.count(task_id) > 0 || failure_ != nullptr;
    });
    if (outputs_.count(task_id) == 0) {
      std::rethrow_exception(failure_);
    }
    auto out = std::move(outputs_[task_id]);
    outputs_.erase(task_id);
    return out;
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_) {
        return;
      }
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
  }

  // Block until the worker thread finished its warm-up (kernel module loads
  // and the publish ring's allocation). Called at session/capture setup so
  // the live path never pays either.
  void wait_ready() {
    std::unique_lock<std::mutex> lock(mutex_);
    init_cv_.wait(lock, [&] { return init_done_; });
    if (init_failure_ != nullptr) {
      std::rethrow_exception(init_failure_);
    }
  }

 private:
  // One dummy task exercises every kernel of the publish+map chain and
  // forces the fixed-size ring's allocation, on the publish stream, before
  // any traffic: a first-time caching-allocator cudaMalloc implicitly
  // device-synchronizes, which on the live path could deadlock against a
  // fused graph's flag spin (malloc waits for the spin, the spin waits for
  // the flag).
  void warmup(cudaStream_t stream) {
    const auto i32 =
        torch::TensorOptions()
            .dtype(torch::kInt32)
            .device(torch::kCUDA, static_cast<c10::DeviceIndex>(device_index_));
    const auto boolean =
        torch::TensorOptions()
            .dtype(torch::kBool)
            .device(torch::kCUDA, static_cast<c10::DeviceIndex>(device_index_));
    const auto i64 =
        torch::TensorOptions()
            .dtype(torch::kInt64)
            .device(torch::kCUDA, static_cast<c10::DeviceIndex>(device_index_));
    UkvPublishTask t;
    t.topk_i32 = torch::zeros({1, 1}, i32);
    t.is_remote = torch::zeros({1, 1}, boolean);
    t.is_valid = torch::ones({1}, boolean);
    t.token_to_request = torch::zeros({1}, i32);
    t.prefill_request_ids = torch::ones({1}, i64);
    t.out_indices = torch::empty({1, 1}, i32);
    t.out_counts = torch::empty({1}, i32);
    t.num_requests = 1;
    t.storage_block_size = 1;
    t.fetch_seq = 0;
    t.layer_index = 0;
    t.staging_slot_base = 0;
    t.slot_wait_iters = 0;
    t.control_ptr = 0;
    t.request_ptr = 0;
    t.flag_slot_ptr = 0;
    t.wait_event = 0;
    process(t, stream);
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  void run() {
    pthread_setname_np(pthread_self(), "ukv-publish");
    // Pin like the admission worker (ukv-admission), but one slot further
    // into the allowed set so the two helper threads never share a core:
    // "off" disables, an integer selects explicitly, unset auto-selects by
    // PID hash + 1.
    {
      const char* core_env = std::getenv("UNIFIED_KV_PUBLISH_CORE");
      int target = -1;
      if (core_env != nullptr && std::string(core_env) == "off") {
        target = -1;
      } else if (core_env != nullptr) {
        try {
          target = std::stoi(core_env);
        } catch (const std::exception&) {
          target = -1;
        }
      } else {
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
          int count = CPU_COUNT(&allowed);
          if (count > 1) {
            int ordinal =
                static_cast<int>((static_cast<uint64_t>(getpid()) + 1) %
                                 static_cast<uint64_t>(count));
            int seen = 0;
            for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
              if (CPU_ISSET(cpu, &allowed)) {
                if (seen == ordinal) {
                  target = cpu;
                  break;
                }
                ++seen;
              }
            }
          }
        }
      }
      if (target >= 0) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(target, &mask);
        sched_setaffinity(0, sizeof(mask), &mask);
      }
    }
    const c10::cuda::CUDAGuard device_guard(
        static_cast<c10::DeviceIndex>(device_index_));
    const auto pub_stream = c10::cuda::getStreamFromPool(false, device_index_);
    const c10::cuda::CUDAStreamGuard stream_guard(pub_stream);
    try {
      warmup(pub_stream.stream());
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        init_failure_ = std::current_exception();
        init_done_ = true;
      }
      init_cv_.notify_all();
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      init_done_ = true;
    }
    init_cv_.notify_all();
    while (true) {
      UkvPublishTask task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty()) {
          return;
        }
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      try {
        process(task, pub_stream.stream());
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        failure_ = std::current_exception();
        done_cv_.notify_all();
      }
    }
  }

  void process(UkvPublishTask& t, cudaStream_t stream) {
    if (t.wait_event != 0) {
      C10_CUDA_CHECK(cudaStreamWaitEvent(
          stream, reinterpret_cast<cudaEvent_t>(t.wait_event), 0));
    }
    const c10::optional<torch::Tensor> row_masks =
        t.row_masks_out.defined()
            ? c10::optional<torch::Tensor>(t.row_masks_out)
            : c10::nullopt;
    const c10::optional<torch::Tensor> staging_rows =
        t.staging_rows_out.defined()
            ? c10::optional<torch::Tensor>(t.staging_rows_out)
            : c10::nullopt;
    auto [offsets, page_ids, total] = ukv_build_and_publish_plan(
        t.topk_i32, t.is_remote, t.is_valid, t.token_to_request,
        t.prefill_request_ids, t.num_requests, t.storage_block_size,
        t.fetch_seq, t.layer_index, t.control_ptr, t.request_ptr,
        t.slot_wait_iters, 0, t.staging_slot_base, row_masks,
        t.full_pages_per_request,
        t.whole_pages_out.defined()
            ? c10::optional<torch::Tensor>(t.whole_pages_out)
            : c10::nullopt,
        0, staging_rows, t.max_staging_rows);
    ukv_map_staging_token_indices_out(
        t.topk_i32, t.is_remote, t.is_valid, t.token_to_request, offsets,
        page_ids, t.storage_block_size, t.control_ptr, t.staging_slot_base,
        t.out_indices, t.out_counts, row_masks, staging_rows);
    // P0-1: the flag release is its own single-thread launch, ordered behind
    // the whole multi-block map kernel by the publish stream.
    if (t.flag_slot_ptr != 0) {
      ukv_release_publish_flag_kernel<<<1, 1, 0, stream>>>(
          reinterpret_cast<uint32_t*>(t.flag_slot_ptr));
      C10_CUDA_CHECK(cudaGetLastError());
    }
    // §13 step 5, recorded where the publish actually ran: the ordered-events
    // completion chain must bind to the publish stream's record, not to a
    // main-stream point that may precede the actual payload write.
    C10_CUDA_CHECK(cudaEventRecord(ukv_published_event(), stream));
    {
      std::lock_guard<std::mutex> lock(mutex_);
      outputs_.emplace(t.task_id,
                       std::make_tuple(std::move(offsets), std::move(page_ids),
                                       std::move(total)));
      // The outputs are ring-buffer views that stay valid; only the map
      // entries accumulate, so bound the bookkeeping.
      while (outputs_.size() > 64) {
        outputs_.erase(outputs_.begin());
      }
    }
    done_cv_.notify_all();
  }

  int64_t device_index_;
  std::thread worker_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::condition_variable init_cv_;
  bool init_done_ = false;
  std::exception_ptr init_failure_;
  std::deque<UkvPublishTask> queue_;
  std::map<int64_t, std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>>
      outputs_;
  std::exception_ptr failure_;
  int64_t seq_ = 0;
  bool stop_ = false;
};

}  // namespace

// --- publish flag buffer management ----------------------------------------
// Layout: [flags: num_slots * uint32][fault_word: uint32], one device buffer
// per session. The fault word lives on the device because device atomics to
// host-pinned memory are not portable; the host reads it back at the step's
// fault-observation point.

int64_t ukv_alloc_publish_flags(int64_t num_slots) {
  TORCH_CHECK(num_slots > 0, "num_slots must be positive");
  return ukv_alloc_device((num_slots + 1) * 4, c10::cuda::current_device());
}

void ukv_free_publish_flags(int64_t ptr) { ukv_free_device(ptr); }

void ukv_spin_publish_flag(int64_t flag_slot_ptr, int64_t timeout_iters,
                           int64_t fault_word_ptr) {
  TORCH_CHECK(flag_slot_ptr != 0, "flag_slot_ptr must be non-zero");
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  ukv_spin_publish_flag_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<uint32_t*>(flag_slot_ptr), timeout_iters,
      reinterpret_cast<uint32_t*>(fault_word_ptr));
  C10_CUDA_CHECK(cudaGetLastError());
}

void ukv_reset_publish_flag(int64_t flag_slot_ptr) {
  TORCH_CHECK(flag_slot_ptr != 0, "flag_slot_ptr must be non-zero");
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  ukv_reset_publish_flag_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<uint32_t*>(flag_slot_ptr));
  C10_CUDA_CHECK(cudaGetLastError());
}

// Prime a flag to 1 (host launcher on the current stream). Used by the fused
// graph's capture warm-up: the eager run executes the spin node for real and
// must pass; the same run's reset node then returns the flag to 0.
void ukv_set_publish_flag(int64_t flag_slot_ptr) {
  TORCH_CHECK(flag_slot_ptr != 0, "flag_slot_ptr must be non-zero");
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  ukv_release_publish_flag_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<uint32_t*>(flag_slot_ptr));
  C10_CUDA_CHECK(cudaGetLastError());
}

// P0-4: clear every flag (and the fault word) after a fault or a layer
// fallback. Async on the current (main) stream, which program-orders it
// before the next step's first publish enqueue.
void ukv_clear_publish_flags(int64_t flags_ptr, int64_t num_slots) {
  TORCH_CHECK(flags_ptr != 0, "flags_ptr must be non-zero");
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(reinterpret_cast<void*>(flags_ptr), 0,
                                 static_cast<size_t>((num_slots + 1) * 4),
                                 stream));
}

// Host readback of the local publish fault word (one int32).
int64_t ukv_read_publish_fault(int64_t flags_ptr, int64_t num_slots) {
  TORCH_CHECK(flags_ptr != 0, "flags_ptr must be non-zero");
  uint32_t value = 0;
  C10_CUDA_CHECK(cudaMemcpy(
      &value, reinterpret_cast<const uint32_t*>(flags_ptr) + num_slots,
      sizeof(value), cudaMemcpyDeviceToHost));
  return static_cast<int64_t>(value);
}

// ---------------------------------------------------------------------------
// WP-O2b: Direct NVLink CUDA IPC batched gather-copy for static warm KV pull.
//
// Copies `num_items` equal-sized blocks/pages (`nbytes` each) from a
// co-located producer's packed KV storage (`remote_base_ptr + src_offsets[i]`)
// into the local consumer's packed KV storage (`local_base_ptr + dst_offsets[i]`).
// Designed to run on a dedicated low-priority CUDA stream with a bounded CTA
// count (`num_ctas`, e.g. 4 out of 78 SMs) so active decode compute is never
// starved while moving ~600 MB of warm pages in ~3-6 ms with ~0% CPU overhead.
// ---------------------------------------------------------------------------

template <bool kWarpPerItem>
__global__ __launch_bounds__(256) void ukv_ipc_warm_pull_uniform_kernel(
    const uint8_t* __restrict__ remote_base, uint8_t* __restrict__ local_base,
    const int64_t* __restrict__ src_offsets,
    const int64_t* __restrict__ dst_offsets, int64_t num_items,
    int64_t nbytes) {
  const int64_t vec16_count = nbytes >> 4;
  const int64_t tail_start = vec16_count << 4;
  const bool base_aligned =
      (((reinterpret_cast<uintptr_t>(remote_base) |
         reinterpret_cast<uintptr_t>(local_base)) &
        15u) == 0u);

  if constexpr (kWarpPerItem) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
    const int64_t warps_per_cta = static_cast<int64_t>(blockDim.x) >> 5;
    const int64_t global_warp =
        static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp_in_cta;
    const int64_t total_warps =
        static_cast<int64_t>(gridDim.x) * warps_per_cta;
    for (int64_t item = global_warp; item < num_items; item += total_warps) {
      const int64_t s_off = src_offsets[item];
      const int64_t d_off = dst_offsets[item];
      const uint8_t* __restrict__ src = remote_base + s_off;
      uint8_t* __restrict__ dst = local_base + d_off;
      if (base_aligned && (((s_off | d_off) & 15) == 0)) {
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
        for (int64_t j = lane; j < vec16_count; j += 32) {
          d4[j] = s4[j];
        }
        for (int64_t b = tail_start + lane; b < nbytes; b += 32) {
          dst[b] = src[b];
        }
      } else {
        for (int64_t b = lane; b < nbytes; b += 32) {
          dst[b] = src[b];
        }
      }
    }
  } else {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    for (int64_t item = static_cast<int64_t>(blockIdx.x); item < num_items;
         item += static_cast<int64_t>(gridDim.x)) {
      const int64_t s_off = src_offsets[item];
      const int64_t d_off = dst_offsets[item];
      const uint8_t* __restrict__ src = remote_base + s_off;
      uint8_t* __restrict__ dst = local_base + d_off;
      if (base_aligned && (((s_off | d_off) & 15) == 0)) {
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
        for (int64_t j = tid; j < vec16_count; j += stride) {
          d4[j] = s4[j];
        }
        for (int64_t b = tail_start + tid; b < nbytes; b += stride) {
          dst[b] = src[b];
        }
      } else {
        for (int64_t b = tid; b < nbytes; b += stride) {
          dst[b] = src[b];
        }
      }
    }
  }
}

void ukv_ipc_warm_pull_uniform(int64_t remote_base_ptr, int64_t local_base_ptr,
                               const torch::Tensor& src_offsets,
                               const torch::Tensor& dst_offsets, int64_t nbytes,
                               int64_t num_ctas) {
  TORCH_CHECK(remote_base_ptr != 0, "remote_base_ptr must be non-zero");
  TORCH_CHECK(local_base_ptr != 0, "local_base_ptr must be non-zero");
  TORCH_CHECK(nbytes > 0, "nbytes must be positive");
  TORCH_CHECK(src_offsets.is_cuda() && dst_offsets.is_cuda(),
              "src_offsets and dst_offsets must be CUDA tensors");
  TORCH_CHECK(src_offsets.scalar_type() == torch::kInt64 &&
                  dst_offsets.scalar_type() == torch::kInt64,
              "src_offsets and dst_offsets must be int64");
  TORCH_CHECK(src_offsets.is_contiguous() && dst_offsets.is_contiguous(),
              "src_offsets and dst_offsets must be contiguous");
  const int64_t num_items = src_offsets.numel();
  TORCH_CHECK(dst_offsets.numel() == num_items,
              "src_offsets and dst_offsets lengths differ");
  if (num_items == 0) {
    return;
  }
  const at::cuda::CUDAGuard guard(src_offsets.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int ctas = static_cast<int>(num_ctas > 0 ? num_ctas : 4);
  if (ctas > 32) ctas = 32;
  const uint8_t* remote_base =
      reinterpret_cast<const uint8_t*>(remote_base_ptr);
  uint8_t* local_base = reinterpret_cast<uint8_t*>(local_base_ptr);
  const int64_t* s_ptr = src_offsets.data_ptr<int64_t>();
  const int64_t* d_ptr = dst_offsets.data_ptr<int64_t>();
  if (nbytes >= 65536) {
    if (ctas > num_items) ctas = static_cast<int>(num_items);
    ukv_ipc_warm_pull_uniform_kernel<false>
        <<<ctas, 256, 0, stream>>>(remote_base, local_base, s_ptr, d_ptr,
                                   num_items, nbytes);
  } else {
    const int max_ctas = static_cast<int>((num_items + 7) / 8);
    if (ctas > max_ctas) ctas = max_ctas > 0 ? max_ctas : 1;
    ukv_ipc_warm_pull_uniform_kernel<true>
        <<<ctas, 256, 0, stream>>>(remote_base, local_base, s_ptr, d_ptr,
                                   num_items, nbytes);
  }
  C10_CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Unified KV compact miss-page peer fetch (decode <-> prefill)";

  m.def("alloc_device", &ukv_alloc_device, py::arg("num_bytes"),
        py::arg("device"));
  m.def("free_device", &ukv_free_device, py::arg("pointer"));
  m.def("export_region", &ukv_export_region, py::arg("pointer"),
        "Return (ipc_handle, offset_in_allocation, allocation_bytes).");
  m.def("open_region", &ukv_open_region, py::arg("handle"), py::arg("offset"),
        py::arg("device"));
  m.def("close_region", &ukv_close_region, py::arg("base_pointer"));
  m.def("ipc_warm_pull_uniform", &ukv_ipc_warm_pull_uniform,
        py::arg("remote_base_ptr"), py::arg("local_base_ptr"),
        py::arg("src_offsets"), py::arg("dst_offsets"), py::arg("nbytes"),
        py::arg("num_ctas") = 4);
  m.def("stamp_globaltimer_on_stream", &ukv_stamp_globaltimer_on_stream,
        py::arg("dst_i64"), py::arg("index"));
  m.def("read_globaltimer", &ukv_read_globaltimer, py::arg("device"));
  m.def("p2p_bcast_region_bytes", &ukv_p2p_bcast_region_bytes);
  m.def("p2p_bcast_nvls_payload_bytes", &ukv_p2p_bcast_nvls_payload_bytes);
  m.def("p2p_bcast_max_elems", &ukv_p2p_bcast_max_elems);
  m.def("p2p_bcast_i32", &ukv_p2p_bcast_i32, py::arg("tensor"), py::arg("rank"),
        py::arg("world_size"), py::arg("local_ptr"), py::arg("peer_ptrs"),
        py::arg("mc_payload_ptr") = 0, py::arg("local_payload_ptr") = 0,
        py::arg("use_pdl") = false);
  m.def("p2p_allgather_i32", &ukv_p2p_allgather_i32, py::arg("full_tensor"),
        py::arg("local_elem_offset"), py::arg("local_elem_count"),
        py::arg("rank"), py::arg("world_size"), py::arg("local_ptr"),
        py::arg("peer_ptrs"), py::arg("mc_payload_ptr") = 0,
        py::arg("local_payload_ptr") = 0, py::arg("use_pdl") = false);
  m.def("nvls_supported", &ukv_nvls_supported, py::arg("device"));
  m.def("vmm_staging_granularity", &ukv_vmm_staging_granularity,
        py::arg("device"), py::arg("num_mc_devices") = 0);
  m.def("alloc_vmm_staging", &ukv_alloc_vmm_staging, py::arg("num_bytes"),
        py::arg("device"), py::arg("num_mc_devices") = 0);
  m.def("export_vmm_fd", &ukv_export_vmm_fd, py::arg("pointer"));
  // Multi-process: create(num_devices) then each member calls add_device.
  m.def("nvls_create_multicast", &ukv_nvls_create_multicast,
        py::arg("alloc_bytes"), py::arg("num_devices"));
  // Single-process convenience (tests / same-context benches).
  m.def("nvls_create_multicast_and_add", &ukv_nvls_create_multicast_and_add,
        py::arg("alloc_bytes"), py::arg("devices"));
  m.def("nvls_add_device", &ukv_nvls_add_device, py::arg("mc_obj_id"),
        py::arg("device"));
  m.def("nvls_export_fd", &ukv_nvls_export_fd, py::arg("mc_obj_id"));
  m.def("nvls_import_multicast", &ukv_nvls_import_multicast, py::arg("mc_fd"),
        py::arg("alloc_bytes"), py::arg("device"),
        py::arg("add_device") = true);
  m.def("nvls_bind_staging", &ukv_nvls_bind_staging, py::arg("mc_obj_id"),
        py::arg("staging_ptr"));
  m.def("nvls_map_multicast", &ukv_nvls_map_multicast, py::arg("mc_obj_id"),
        py::arg("device"));
  m.def("nvls_bind_producer_and_map", &ukv_nvls_bind_producer_and_map,
        py::arg("mc_obj_id"), py::arg("prefill_device"));
  m.def("vmm_import_peer_staging", &ukv_vmm_import_peer_staging,
        py::arg("phys_fd"), py::arg("alloc_bytes"), py::arg("prefill_device"));
  m.def("vmm_close_peer_staging", &ukv_vmm_close_peer_staging,
        py::arg("va_ptr"));
  m.def("nvls_release_multicast", &ukv_nvls_release_multicast,
        py::arg("mc_obj_id"));
  m.def("view_bytes", &ukv_view_bytes, py::arg("pointer"), py::arg("num_bytes"),
        py::arg("device"),
        "Byte view over a raw device region; the caller owns the memory.");

  m.def("control_bytes", &ukv_control_bytes);
  m.def("request_bytes", &ukv_request_bytes);
  m.def("writeback_descriptor_bytes", &ukv_writeback_descriptor_bytes);
  m.def("writeback_entry_bytes", &ukv_writeback_entry_bytes);
  m.def("writeback_max_entries", &ukv_writeback_max_entries);
  m.def("max_batch_requests", &ukv_max_batch_requests);
  m.def("max_miss_pages", &ukv_max_miss_pages);
  m.def("max_pages_per_request", &ukv_max_pages_per_request);
  m.def("bitmap_words_per_request", &ukv_bitmap_words_per_request);
  m.def("persistent_ctas", &ukv_persistent_ctas);
  m.def("candidate_rows_ctas", &ukv_candidate_rows_ctas);
  m.def("has_tma", &ukv_has_tma);
  m.def("tma_tile_columns_for", &ukv_tma_tile_columns_for,
        py::arg("payload_bytes"), py::arg("frame_stride_bytes"),
        py::arg("destination_slot_bytes"), py::arg("layer_offset_gcd") = 0);

  m.def("build_and_publish_plan", &ukv_build_and_publish_plan,
        py::arg("topk_indices"), py::arg("is_remote"), py::arg("is_valid"),
        py::arg("token_to_request"), py::arg("prefill_request_ids"),
        py::arg("num_requests"), py::arg("storage_block_size"),
        py::arg("fetch_seq"), py::arg("layer_index"),
        py::arg("control_ptr") = 0, py::arg("request_ptr") = 0,
        py::arg("slot_wait_iters") = 0, py::arg("debug_ptr") = 0,
        py::arg("staging_slot_base") = 0, py::arg("row_masks_out") = py::none(),
        py::arg("full_pages_per_request") = 0,
        py::arg("whole_pages_out") = py::none(), py::arg("max_miss_pages") = 0,
        py::arg("staging_rows_out") = py::none(),
        py::arg("max_staging_rows") = 0, py::arg("follower_only") = false);
  m.def("group_pages_on_device", &ukv_group_pages_on_device,
        py::arg("page_ids"), py::arg("remote_pages"), py::arg("is_valid"),
        py::arg("token_to_request"), py::arg("num_requests"));
  m.def("group_pages_with_counts_on_device",
        &ukv_group_pages_with_counts_on_device, py::arg("page_ids"),
        py::arg("remote_pages"), py::arg("is_valid"),
        py::arg("token_to_request"), py::arg("num_requests"));
  m.def("map_staging_token_indices", &ukv_map_staging_token_indices,
        py::arg("topk_indices"), py::arg("is_remote"), py::arg("is_valid"),
        py::arg("token_to_request"), py::arg("request_page_offsets"),
        py::arg("logical_page_ids"), py::arg("storage_block_size"),
        py::arg("control_ptr") = 0, py::arg("staging_slot_base") = 0,
        py::arg("row_masks") = py::none(),
        py::arg("staging_rows") = py::none());
  m.def("map_staging_token_indices_out", &ukv_map_staging_token_indices_out,
        py::arg("topk_indices"), py::arg("is_remote"), py::arg("is_valid"),
        py::arg("token_to_request"), py::arg("request_page_offsets"),
        py::arg("logical_page_ids"), py::arg("storage_block_size"),
        py::arg("control_ptr") = 0, py::arg("staging_slot_base") = 0,
        py::arg("staging_token_indices"), py::arg("staging_token_counts"),
        py::arg("row_masks") = py::none(),
        py::arg("staging_rows") = py::none());
  m.def("wait_request_slot", &ukv_wait_request_slot, py::arg("control_ptr"),
        py::arg("timeout_iters") = 0);
  m.def("wait_request_slot_ordered", &ukv_wait_request_slot_ordered,
        py::arg("control_ptr"), py::arg("main_stream"), py::arg("side_stream"),
        py::arg("timeout_iters") = 0);
  m.def("wait_completion", &ukv_wait_completion, py::arg("control_ptr"),
        py::arg("fetch_seq"), py::arg("timeout_iters") = 0,
        py::arg("debug_ptr") = 0);
  m.def("record_published", &ukv_record_published, py::arg("main_stream"));
  m.def("wait_completion_ordered", &ukv_wait_completion_ordered,
        py::arg("control_ptr"), py::arg("side_stream"), py::arg("fetch_seq"),
        py::arg("timeout_iters") = 0, py::arg("debug_ptr") = 0);
  m.def("wait_fetch_done", &ukv_wait_fetch_done, py::arg("main_stream"));
  m.def("wait_completion_stream", &ukv_wait_completion_stream,
        py::arg("control_ptr"), py::arg("request_ptr"),
        py::arg("timeout_iters"));
  m.def("wait_completion_multi_stream", &ukv_wait_completion_multi_stream,
        py::arg("control_ptrs"), py::arg("request_ptrs"),
        py::arg("timeout_iters"));
  m.def("wait_timing_layout", &ukv_wait_timing_layout,
        "Return (ring capacity, record bytes) of the wait-kernel timing ring.");
  m.def("wait_timing_set_enabled", &ukv_wait_timing_set_enabled,
        py::arg("device"), py::arg("enabled"));
  m.def("wait_timing_cursor", &ukv_wait_timing_cursor, py::arg("device"));
  m.def("wait_timing_read", &ukv_wait_timing_read, py::arg("device"),
        py::arg("first_slot"), py::arg("num_slots"));
  m.def("wait_completion_on_stream", &ukv_wait_completion_on_stream,
        py::arg("control_ptr"), py::arg("fetch_seq"), py::arg("timeout_iters"),
        py::arg("stream_ptr"));
  m.def("completion_waiter_address", &ukv_completion_waiter_address);
  m.def("group_pages_waiter_address", &ukv_group_pages_waiter_address);
  m.def("group_pages_counts_waiter_address",
        &ukv_group_pages_counts_waiter_address);
  m.def("group_pages_packed_waiter_address",
        &ukv_group_pages_packed_waiter_address);
  m.def("snapshot_control", &ukv_snapshot_control, py::arg("control_ptr"),
        py::arg("pinned_ptr"));
  m.def("read_control", &ukv_read_control, py::arg("control_ptr"));
  m.def("read_wb_control", &ukv_read_wb_control, py::arg("control_ptr"));
  m.def("wait_wb_drained", &ukv_wait_wb_drained, py::arg("control_ptr"),
        py::arg("timeout_iters") = 0);
  m.def("push_wb_slot", &ukv_push_wb_slot, py::arg("wb_ring_ptr"),
        py::arg("control_ptr"), py::arg("layer_index"),
        py::arg("required_fetch_seq"), py::arg("entries_i64"),
        py::arg("payloads_u8"), py::arg("scratch_u32"),
        py::arg("num_ctas") = 4);
  m.def("publish_writeback_descriptor", &ukv_publish_writeback_descriptor,
        py::arg("descriptor_ptr"), py::arg("descriptor_slots"),
        py::arg("descriptor_slot"), py::arg("layer_index"),
        py::arg("required_fetch_seq"), py::arg("writeback_seq"),
        py::arg("entries"), py::arg("stream_ptr"));
  m.def("read_writeback_descriptors", &ukv_read_writeback_descriptors,
        py::arg("descriptor_ptr"), py::arg("descriptor_slots"));

  m.def("prefill_set_worker_slot", &ukv_set_active_worker_slot,
        py::arg("slot"));
  m.def(
      "prefill_start_worker", &ukv_prefill_start_worker,
      py::arg("prefill_device"), py::arg("decode_device"),
      py::arg("control_ptr"), py::arg("request_ptr"), py::arg("staging_ptr"),
      py::arg("staging_bytes"), py::arg("packed_ptr"), py::arg("packed_bytes"),
      py::arg("layer_offsets"), py::arg("frame_stride_bytes"),
      py::arg("payload_bytes"), py::arg("destination_slot_bytes"),
      py::arg("max_requests"), py::arg("max_pages_per_request"),
      py::arg("use_tma") = false, py::arg("copy_mode") = 0,
      py::arg("persistent_ctas") = UKV_PERSISTENT_CTAS,
      py::arg("persistent_threads") = UKV_PERSISTENT_THREADS,
      py::arg("conserve_pool") = false, py::arg("writeback_descriptor_ptr") = 0,
      py::arg("writeback_descriptor_bytes") = 0,
      py::arg("writeback_descriptor_slots") = 0,
      py::arg("writeback_entries_per_descriptor") = 0,
      py::arg("writeback_scratch_ptr") = 0,
      py::arg("writeback_scratch_bytes") = 0,
      py::arg("row_metadata_max_bytes") = 0,
      py::arg("swapped_block_ring_ptr") = 0,
      py::arg("swapped_block_ring_capacity") = 0,
      py::arg("writeback_timing_capacity") = 0, py::arg("row_page_rows") = 0,
      py::arg("row_value_bytes") = 0, py::arg("row_scale_bytes") = 0,
      py::arg("staging_token_rows") = false, py::arg("row_engine") = 0);
  m.def("prefill_start_nvls_worker", &ukv_prefill_start_nvls_worker,
        py::arg("prefill_device"), py::arg("decode_devices"),
        py::arg("control_ptrs"), py::arg("request_ptrs"),
        py::arg("unicast_staging_ptrs"), py::arg("mc_staging_ptr"),
        py::arg("staging_bytes"), py::arg("packed_ptr"),
        py::arg("packed_bytes"), py::arg("layer_offsets"),
        py::arg("frame_stride_bytes"), py::arg("payload_bytes"),
        py::arg("destination_slot_bytes"), py::arg("max_requests"),
        py::arg("max_pages_per_request"),
        py::arg("persistent_ctas") = UKV_PERSISTENT_CTAS,
        py::arg("conserve_pool") = false, py::arg("row_metadata_max_bytes") = 0,
        py::arg("row_page_rows") = 0, py::arg("row_value_bytes") = 0,
        py::arg("row_scale_bytes") = 0, py::arg("staging_token_rows") = false,
        py::arg("gather_grace_us") = 200, py::arg("wb_owner_consumer") = -1,
        py::arg("enable_wb_push_ring") = false,
        py::arg("swapped_block_ring_ptr") = 0,
        py::arg("swapped_block_ring_capacity") = 0);
  m.def("prefill_nvls_stats", &ukv_prefill_nvls_stats);
  m.def("prefill_nvls_stats_detail", &ukv_prefill_nvls_stats_detail);
  m.def("prefill_nvls_trace_layout", &ukv_prefill_nvls_trace_layout);
  m.def("prefill_nvls_trace_drain", &ukv_prefill_nvls_trace_drain,
        py::arg("since_cursor") = 0);
  m.def("prefill_nvls_clock_anchor", &ukv_prefill_nvls_clock_anchor);
  m.def("prefill_nvls_push_ring_ptr", &ukv_prefill_nvls_push_ring_ptr);
  m.def("push_ring_bytes", &ukv_push_ring_bytes);
  m.def("prefill_nvls_wb_push_ring_ptr", &ukv_prefill_nvls_wb_push_ring_ptr);
  m.def("wb_push_ring_bytes", &ukv_wb_push_ring_bytes);
  m.def("prefill_nvls_wb_stats", &ukv_prefill_nvls_wb_stats);
  m.def("prefill_install_request", &ukv_prefill_install_request,
        py::arg("prefill_request_id"), py::arg("block_rows"),
        py::arg("request_generation") = 0);
  m.def("prefill_remove_request", &ukv_prefill_remove_request,
        py::arg("prefill_request_id"));
  m.def("prefill_mark_pages_decode", &ukv_prefill_mark_pages_decode,
        py::arg("prefill_request_id"), py::arg("logical_page_ids"),
        py::arg("layer_index") = -1);
  m.def("prefill_mark_pages_decode_layers",
        &ukv_prefill_mark_pages_decode_layers, py::arg("prefill_request_id"),
        py::arg("layer_indices"), py::arg("page_offsets"),
        py::arg("logical_page_ids"));
  m.def("prefill_request_rows", &ukv_prefill_request_rows,
        py::arg("prefill_request_id"));
  m.def("prefill_stop_worker", &ukv_prefill_stop_worker);
  m.def("prefill_writeback_timing", &ukv_prefill_writeback_timing);
  m.def("prefill_worker_running", &ukv_prefill_worker_running);
  m.def("prefill_installed_count", &ukv_prefill_installed_count);
  m.def("row_metadata_stats", &ukv_row_metadata_stats);
  m.def("debug_times", &ukv_debug_times);
  m.def("producer_stamps", &ukv_producer_stamps);
  m.def("debug_times_ptr",
        []() { return reinterpret_cast<int64_t>(g_worker.debug_consumer); });

  // Phase B-1: publish flags and the backend publish worker.
  m.def("alloc_publish_flags", &ukv_alloc_publish_flags, py::arg("num_slots"));
  m.def("free_publish_flags", &ukv_free_publish_flags, py::arg("pointer"));
  m.def("spin_publish_flag", &ukv_spin_publish_flag, py::arg("flag_slot_ptr"),
        py::arg("timeout_iters"), py::arg("fault_word_ptr"));
  m.def("reset_publish_flag", &ukv_reset_publish_flag,
        py::arg("flag_slot_ptr"));
  m.def("set_publish_flag", &ukv_set_publish_flag, py::arg("flag_slot_ptr"));
  m.def("clear_publish_flags", &ukv_clear_publish_flags, py::arg("flags_ptr"),
        py::arg("num_slots"));
  m.def("read_publish_fault", &ukv_read_publish_fault, py::arg("flags_ptr"),
        py::arg("num_slots"));
  m.def(
      "publish_and_map", &ukv_publish_and_map, py::arg("bitmap"),
      py::arg("row_mask_acc"), py::arg("selected_counts"), py::arg("sync"),
      py::arg("page_stride"), py::arg("offsets_out"), py::arg("page_ids_out"),
      py::arg("total_out"), py::arg("row_masks_out"),
      py::arg("full_pages_per_request"), py::arg("whole_pages_out"),
      py::arg("prefill_request_ids"), py::arg("num_requests"),
      py::arg("fetch_seq"), py::arg("layer_index"),
      py::arg("staging_slot_base"), py::arg("control_ptr"),
      py::arg("request_ptr"), py::arg("slot_wait_iters"), py::arg("debug_ptr"),
      py::arg("max_miss_pages"), py::arg("topk_indices"), py::arg("is_remote"),
      py::arg("is_valid"), py::arg("token_to_request"),
      py::arg("storage_block_size"), py::arg("staging_token_indices"),
      py::arg("staging_token_counts"), py::arg("selected") = py::none(),
      py::arg("packed") = py::none(), py::arg("packed_pages_cap") = 0,
      py::arg("packed_flag_len") = 0, py::arg("packed_counts") = false,
      py::arg("staging_rows_out") = py::none(), py::arg("max_staging_rows") = 0,
      py::arg("req_producer_slots") = py::none(),
      py::arg("multi_control_ptrs") = std::vector<int64_t>{},
      py::arg("multi_request_ptrs") = std::vector<int64_t>{},
      py::arg("multi_fetch_seqs") = std::vector<int64_t>{},
      py::arg("active_words") = 0, py::arg("follower_only") = false);
  m.def("can_detect_publish_map", &ukv_can_detect_publish_map,
        py::arg("num_requests"), py::arg("active_pages"),
        py::arg("has_tokbuf") = false, py::arg("tokbuf_slots") = 0,
        py::arg("next_n") = 1);
  m.def("detect_publish_map", &ukv_detect_publish_map, py::arg("topk_indices"),
        py::arg("block_table"), py::arg("token_to_req"), py::arg("is_valid"),
        py::arg("mask_out"), py::arg("global_out"), py::arg("len_out"),
        py::arg("storage_block_size"), py::arg("page_stride"),
        py::arg("active_pages"), py::arg("offsets_out"),
        py::arg("page_ids_out"), py::arg("total_out"), py::arg("row_masks_out"),
        py::arg("full_pages_per_request"), py::arg("whole_pages_out"),
        py::arg("staging_rows_out"), py::arg("max_staging_rows"),
        py::arg("prefill_request_ids"), py::arg("num_requests"),
        py::arg("fetch_seq"), py::arg("layer_index"),
        py::arg("staging_slot_base"), py::arg("control_ptr"),
        py::arg("request_ptr"), py::arg("slot_wait_iters"),
        py::arg("debug_ptr"), py::arg("max_miss_pages"),
        py::arg("staging_token_indices"), py::arg("staging_token_counts"),
        py::arg("cand_out") = py::none(), py::arg("tb_tags") = py::none(),
        py::arg("tb_last") = py::none(), py::arg("tb_score") = py::none(),
        py::arg("tb_blocks") = py::none(), py::arg("tb_row_ids") = py::none(),
        py::arg("tb_seq_lens") = py::none(), py::arg("tb_stats") = py::none(),
        py::arg("tb_layer") = 0, py::arg("tb_policy") = 0,
        py::arg("tb_log2_decay") = 0.0,
        py::arg("req_producer_slots") = py::none(),
        py::arg("multi_control_ptrs") = std::vector<int64_t>{},
        py::arg("multi_request_ptrs") = std::vector<int64_t>{},
        py::arg("multi_fetch_seqs") = std::vector<int64_t>{},
        py::arg("flags") = 0, py::arg("push_ring_ptr") = 0,
        py::arg("multi_push_ring_ptrs") = std::vector<int64_t>{},
        py::arg("hot_max_swaps") = 0,
        py::arg("hot_protected_sink_pages") = 2,
        py::arg("hot_rel_threshold") = 1.5, py::arg("hot_decay") = 0.7,
        py::arg("hot_step") = 0, py::arg("hot_step_ptr") = 0,
        py::arg("hot_page_heat_fp16") = py::none(),
        py::arg("hot_page_last_step") = py::none(),
        py::arg("hot_req_slot_ids") = py::none(),
        py::arg("hot_req_gens") = py::none(),
        py::arg("hot_req_num_pages") = py::none(),
        py::arg("hot_swap_buf") = py::none(),
        py::arg("hot_swap_count") = py::none(),
        py::arg("hot_layer_fetch_seqs") = py::none());
  m.def("hot_swap_record_bytes", &ukv_hot_swap_record_bytes);
  m.def("hot_swap_and_push_wb", &ukv_hot_swap_and_push_wb,
        py::arg("swap_buf"), py::arg("swap_count"),
        py::arg("kv_cache"), py::arg("block_table"), py::arg("layer_index"),
        py::arg("staging_ptrs"), py::arg("wb_push_ring_ptrs"),
        py::arg("control_ptrs"), py::arg("wb_scratch"),
        py::arg("prev_layer_fetch_seqs") = py::none(),
        py::arg("page_bytes") = 10496, py::arg("row_bytes") = 656,
        py::arg("wb_ctas") = 8, py::arg("slot_wait_iters") = 50000000);
  m.def("fused_publish_node", &ukv_fused_publish_node, py::arg("graph"));
  m.def("fused_map_node", &ukv_fused_map_node, py::arg("graph"));
  m.def("find_all_dpm_nodes", &ukv_find_all_dpm_nodes, py::arg("graph"));
  py::class_<UkvDpmBatchUpdater>(m, "DpmBatchUpdater")
      .def(py::init<int64_t, const std::vector<int64_t>&>(), py::arg("graph"),
           py::arg("expected_layer_indices"))
      .def("num_nodes", &UkvDpmBatchUpdater::num_nodes)
      .def("update", &UkvDpmBatchUpdater::update, py::arg("graph_exec"),
           py::arg("fetch_seqs"), py::arg("staging_slot_bases"),
           py::arg("max_miss_pages"), py::arg("page_ids_capacities"),
           py::arg("masks_ptrs"), py::arg("whole_ptrs"),
           py::arg("mask_capacities"), py::arg("rows_ptrs"),
           py::arg("max_staging_rows"),
           py::arg("multi_fetch_seqs_flat") = std::vector<int64_t>{},
           py::arg("num_producers") = 0);
  m.def("update_fused_publish", &ukv_update_fused_publish,
        py::arg("graph_exec"), py::arg("node"), py::arg("fetch_seq"),
        py::arg("staging_slot_base"), py::arg("max_miss_pages"),
        py::arg("page_ids_capacity"), py::arg("masks_ptr"),
        py::arg("whole_ptr"), py::arg("mask_capacity"),
        py::arg("packed_flag_len") = 0, py::arg("map_node") = 0,
        py::arg("rows_ptr") = 0, py::arg("max_staging_rows") = 0,
        py::arg("multi_fetch_seqs") = std::vector<int64_t>{},
        py::arg("active_words") = 0);

  py::class_<UkvPublishTask>(m, "PublishTask")
      .def(py::init<>())
      .def_readwrite("topk_i32", &UkvPublishTask::topk_i32)
      .def_readwrite("is_remote", &UkvPublishTask::is_remote)
      .def_readwrite("is_valid", &UkvPublishTask::is_valid)
      .def_readwrite("token_to_request", &UkvPublishTask::token_to_request)
      .def_readwrite("prefill_request_ids",
                     &UkvPublishTask::prefill_request_ids)
      .def_readwrite("out_indices", &UkvPublishTask::out_indices)
      .def_readwrite("out_counts", &UkvPublishTask::out_counts)
      .def_readwrite("row_masks_out", &UkvPublishTask::row_masks_out)
      .def_readwrite("whole_pages_out", &UkvPublishTask::whole_pages_out)
      .def_readwrite("staging_rows_out", &UkvPublishTask::staging_rows_out)
      .def_readwrite("max_staging_rows", &UkvPublishTask::max_staging_rows)
      .def_readwrite("full_pages_per_request",
                     &UkvPublishTask::full_pages_per_request)
      .def_readwrite("num_requests", &UkvPublishTask::num_requests)
      .def_readwrite("storage_block_size", &UkvPublishTask::storage_block_size)
      .def_readwrite("fetch_seq", &UkvPublishTask::fetch_seq)
      .def_readwrite("layer_index", &UkvPublishTask::layer_index)
      .def_readwrite("staging_slot_base", &UkvPublishTask::staging_slot_base)
      .def_readwrite("slot_wait_iters", &UkvPublishTask::slot_wait_iters)
      .def_readwrite("control_ptr", &UkvPublishTask::control_ptr)
      .def_readwrite("request_ptr", &UkvPublishTask::request_ptr)
      .def_readwrite("flag_slot_ptr", &UkvPublishTask::flag_slot_ptr)
      .def_readwrite("wait_event", &UkvPublishTask::wait_event);

  py::class_<UkvPublishWorker, std::shared_ptr<UkvPublishWorker>>(
      m, "PublishWorker")
      .def(py::init<int64_t>(), py::arg("device_index"))
      .def("submit", &UkvPublishWorker::submit, py::arg("task"))
      .def("outputs", &UkvPublishWorker::outputs, py::arg("task_id"),
           py::call_guard<py::gil_scoped_release>())
      .def("wait_ready", &UkvPublishWorker::wait_ready,
           py::call_guard<py::gil_scoped_release>())
      .def("stop", &UkvPublishWorker::stop);
}
