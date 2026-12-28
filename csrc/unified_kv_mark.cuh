// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Decode-side miss-page mark, shared by unified_kv_peer_fetch (the standalone
// mark kernels) and unified_kv_detect (the mark fused into detect). Both
// extensions embed FetchControl and the fault codes, so they must be rebuilt
// together when this header changes.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

constexpr int UKV_MAX_BATCH_REQUESTS = 256;
constexpr int UKV_MAX_PAGES_PER_REQUEST = 16384;
constexpr int UKV_BITMAP_WORDS_PER_REQUEST = UKV_MAX_PAGES_PER_REQUEST / 32;

// Fault codes. Any non-zero value after a request has been published is
// terminal: the fast path is already committed, so no correct fallback exists.
enum UkvFault : int32_t {
  UKV_FAULT_NONE = 0,
  UKV_FAULT_BAD_REQUEST_COUNT = 1,
  UKV_FAULT_BAD_PAGE_COUNT = 2,
  UKV_FAULT_BAD_OFFSETS = 3,
  UKV_FAULT_UNKNOWN_REQUEST_ID = 4,
  UKV_FAULT_BAD_LOGICAL_PAGE = 5,
  UKV_FAULT_BAD_PHYSICAL_BLOCK = 6,
  UKV_FAULT_BAD_LAYER = 7,
  UKV_FAULT_ADDRESS_RANGE = 8,
  UKV_FAULT_DECODE_SLOT_TIMEOUT = 9,
  UKV_FAULT_DECODE_COMPLETION_TIMEOUT = 10,
  UKV_FAULT_CAPACITY_OVERFLOW = 11,
  UKV_FAULT_PAGE_NOT_IN_PLAN = 12,
  UKV_FAULT_ROW_OWNED_BY_DECODE = 13,
  UKV_FAULT_WRITEBACK_DESCRIPTOR = 14,
  UKV_FAULT_WRITEBACK_VALIDATION = 15,
  UKV_FAULT_WRITEBACK_LOCK = 16,
  UKV_FAULT_ROW_SWAP_TIMEOUT = 17,
  // Local-only: the in-graph publish-flag spin timed out waiting for the
  // backend publish thread. Never written into the IPC control block — the
  // wait gates on a local host thread, and GIL/scheduler jitter must not
  // poison the shared producer session.
  UKV_FAULT_LOCAL_PUBLISH_TIMEOUT = 18,
};

// One slot, one producer, one consumer. ``request_ready == 1`` is backpressure,
// not an error: it only says the shared slot is still owned by the Prefill
// side.
struct alignas(128) FetchControl {
  uint32_t request_ready;
  uint32_t completion_seq;
  int32_t fault_code;
  int32_t fault_detail;
  // Step 2 NVLS push-ring sequence cursors (fit in existing 112 B padding).
  uint32_t push_seq;
  uint32_t push_consumed_seq;
  // Phase 1 NVLS hot-page writeback push-ring cursors.
  uint32_t wb_push_seq;
  uint32_t wb_consumed_seq;
};
static_assert(sizeof(FetchControl) == 128);

__device__ __forceinline__ void ukv_raise_fault(FetchControl* control,
                                                int32_t code, int32_t detail) {
  if (control == nullptr) {
    return;
  }
  atomicCAS(reinterpret_cast<int*>(&control->fault_detail), 0, detail);
  atomicCAS(reinterpret_cast<int*>(&control->fault_code), UKV_FAULT_NONE, code);
  __threadfence_system();
}

// A per-request bitmap over logical page ids is the whole trick. Setting a bit
// is an idempotent atomic, so deduplication is free, and scanning the words in
// index order emits the page ids already ascending. That yields both properties
// the staging contract needs without any sort.
//
// copy_mode 9 keeps a per-(request, page) count of selected tokens so a round
// can widen its most-selected pages to whole pages. A count word carries the
// round's tag in its high half, so no round has to clear the words it does
// not emit; a stale word whose tag happens to repeat only misranks a page.
__device__ __forceinline__ void ukv_tagged_add(uint32_t* word, uint32_t tag,
                                               uint32_t count) {
  uint32_t old = *word;
  uint32_t assumed;
  do {
    assumed = old;
    const uint32_t next =
        (assumed >> 16) == tag ? assumed + count : ((tag << 16) | count);
    old = atomicCAS(word, assumed, next);
  } while (old != assumed);
}

// Validates one remote selection and returns its (request, page) cell in
// accumulators of ``page_stride`` pages per request, or -1 after raising the
// fault it maps to.
__device__ __forceinline__ int64_t
ukv_remote_cell(int32_t request_index, int32_t logical_page, int num_requests,
                FetchControl* control,
                int page_stride = UKV_MAX_PAGES_PER_REQUEST) {
  if (request_index < 0 || request_index >= num_requests) {
    ukv_raise_fault(control, UKV_FAULT_BAD_OFFSETS, request_index);
    return -1;
  }
  if (logical_page >= page_stride) {
    ukv_raise_fault(control, UKV_FAULT_CAPACITY_OVERFLOW, logical_page);
    return -1;
  }
  return static_cast<int64_t>(request_index) * page_stride + logical_page;
}

// Per-row counted mark: one block per row counts its selected tokens per page
// in shared memory, flagging the pages it fetches, then flushes. Only miss
// pages are ever ranked, so a row flushes only the pages it fetches (with
// ``flush_all``, every page it selects: when a request spans several rows,
// another row may be the one that fetches the page). A selected token the
// token buffer serves still counts toward its page.
constexpr uint32_t kMarkRemoteFlag = 0x80000000u;

// One selected token (``token_index >= 0``) of a row into ``s_counts``.
__device__ __forceinline__ void ukv_mark_select(
    uint32_t* s_counts, int32_t token_index, bool remote,
    int32_t request_index, bool request_ok, int num_requests,
    int storage_block_size, int page_stride, unsigned long long* row_masks,
    FetchControl* control) {
  const int32_t logical_page = token_index / storage_block_size;
  if (!remote) {
    if (request_ok && logical_page < page_stride) {
      atomicAdd(&s_counts[logical_page], 1u);
    }
    return;
  }
  const int64_t cell = ukv_remote_cell(request_index, logical_page,
                                       num_requests, control, page_stride);
  if (cell < 0) {
    return;
  }
  atomicAdd(&s_counts[logical_page], 1u);
  atomicOr(&s_counts[logical_page], kMarkRemoteFlag);
  if (row_masks != nullptr) {
    atomicOr(row_masks + cell, 1ull << (token_index % storage_block_size));
  }
}

// Flushes a row's first ``pages`` counters: the fetched pages into the
// request's bitmap row and, with ``counts_row``, the selected counts. A warp
// covers 32 consecutive pages, i.e. one bitmap word. ``kTagged`` counts carry
// the round's tag; untagged ones are plain sums their consumer zeroes. With
// ``selected_row`` every selected page also lands in that bitmap row.
template <bool kTagged>
__device__ __forceinline__ void ukv_mark_flush(
    const uint32_t* s_counts, int pages, uint32_t* bitmap_row,
    uint32_t* counts_row, uint32_t count_tag, bool flush_all,
    uint32_t* selected_row = nullptr) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int num_warps = static_cast<int>(blockDim.x) >> 5;
  for (int first = warp << 5; first < pages; first += num_warps << 5) {
    const int p = first + lane;
    const uint32_t value = p < pages ? s_counts[p] : 0u;
    const bool fetched = (value & kMarkRemoteFlag) != 0u;
    const uint32_t count = value & ~kMarkRemoteFlag;
    const uint32_t bits = __ballot_sync(0xffffffffu, fetched);
    if (lane == 0 && bits != 0u) {
      atomicOr(bitmap_row + (first >> 5), bits);
    }
    if (selected_row != nullptr) {
      const uint32_t selected = __ballot_sync(0xffffffffu, count != 0u);
      if (lane == 0 && selected != 0u) {
        atomicOr(selected_row + (first >> 5), selected);
      }
    }
    if (counts_row != nullptr && count != 0u && (fetched || flush_all)) {
      if constexpr (kTagged) {
        ukv_tagged_add(counts_row + p, count_tag, count);
      } else {
        atomicAdd(counts_row + p, count);
      }
    }
  }
}
