// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cuda_runtime.h>
#include <c10/util/Exception.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace ukv_writeback {

// Descriptor ABI capacity; UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC picks the
// runtime count up to this. unified_kv_lru and unified_kv_peer_fetch both embed
// the layout, so they must be rebuilt together when it changes.
constexpr int UKV_WRITEBACK_MAX_ENTRIES = 512;

struct WritebackEntry {
  uint64_t prefill_request_id;
  uint32_t request_generation;
  uint32_t victim_logical_page_id;
  uint32_t incoming_logical_page_id;
  uint32_t scratch_page_id;
  uint32_t reserved;
};

struct alignas(128) WritebackDescriptor {
  uint32_t ready;
  uint32_t entry_count;
  uint32_t layer_index;
  uint32_t reserved;
  uint64_t writeback_seq;
  uint64_t required_fetch_seq;
  uint64_t completion_seq;
  int32_t fault_code;
  int32_t fault_detail;
  WritebackEntry entries[UKV_WRITEBACK_MAX_ENTRIES];
};

static_assert(sizeof(WritebackEntry) == 32);
static_assert(alignof(WritebackEntry) == 8);
static_assert(offsetof(WritebackEntry, prefill_request_id) == 0);
static_assert(offsetof(WritebackEntry, request_generation) == 8);
static_assert(offsetof(WritebackEntry, victim_logical_page_id) == 12);
static_assert(offsetof(WritebackEntry, incoming_logical_page_id) == 16);
static_assert(offsetof(WritebackEntry, scratch_page_id) == 20);
static_assert(offsetof(WritebackEntry, reserved) == 24);
static_assert(sizeof(WritebackDescriptor) == 16512);
static_assert(alignof(WritebackDescriptor) == 128);
static_assert(offsetof(WritebackDescriptor, ready) == 0);
static_assert(offsetof(WritebackDescriptor, entry_count) == 4);
static_assert(offsetof(WritebackDescriptor, layer_index) == 8);
static_assert(offsetof(WritebackDescriptor, reserved) == 12);
static_assert(offsetof(WritebackDescriptor, writeback_seq) == 16);
static_assert(offsetof(WritebackDescriptor, required_fetch_seq) == 24);
static_assert(offsetof(WritebackDescriptor, completion_seq) == 32);
static_assert(offsetof(WritebackDescriptor, fault_code) == 40);
static_assert(offsetof(WritebackDescriptor, fault_detail) == 44);
static_assert(offsetof(WritebackDescriptor, entries) == 48);

inline void check_cuda(cudaError_t error) {
  TORCH_CHECK(error == cudaSuccess,
              "writeback CUDA error: ", cudaGetErrorString(error));
}

inline void validate_descriptor(int64_t descriptor_ptr,
                                int64_t descriptor_slots,
                                int64_t descriptor_slot, int64_t layer_index,
                                int64_t required_fetch_seq,
                                int64_t writeback_seq) {
  TORCH_CHECK(descriptor_ptr != 0 && static_cast<uint64_t>(descriptor_ptr) %
                                             alignof(WritebackDescriptor) ==
                                         0,
              "descriptor_ptr must be non-zero and 128-byte aligned");
  TORCH_CHECK(descriptor_slots > 0 && descriptor_slot >= 0 &&
                  descriptor_slot < descriptor_slots,
              "invalid writeback descriptor slot");
  // These are independent clocks: fetch rounds versus descriptor versions.
  TORCH_CHECK(layer_index >= 0 &&
                  layer_index <= std::numeric_limits<uint32_t>::max() &&
                  required_fetch_seq >= 0 && writeback_seq > 0,
              "invalid writeback descriptor sequencing");
}

inline WritebackEntry make_entry(const int64_t* fields) {
  TORCH_CHECK(fields[0] > 0, "writeback producer id must be positive");
  for (int i = 1; i < 5; ++i) {
    TORCH_CHECK(
        fields[i] >= 0 && fields[i] <= std::numeric_limits<uint32_t>::max(),
        "writeback entry fields must fit uint32");
  }
  return {static_cast<uint64_t>(fields[0]), static_cast<uint32_t>(fields[1]),
          static_cast<uint32_t>(fields[2]), static_cast<uint32_t>(fields[3]),
          static_cast<uint32_t>(fields[4]), 0};
}

// The consumer uses ld.acquire.sys: a memcpy of ready is not a publication.
static __global__ void publish_ready_kernel(uint32_t* ready) {
  __threadfence_system();
  asm volatile("st.release.sys.global.u32 [%0], %1;"
               :
               : "l"(ready), "r"(1u)
               : "memory");
}

// The caller owns host until both H2D copies have finished. The native worker
// uses an immutable pinned payload per in-flight task, retired by its event.
inline void publish(WritebackDescriptor* descriptor,
                    const WritebackDescriptor& host, cudaStream_t stream) {
  constexpr size_t offset = offsetof(WritebackDescriptor, entry_count);
  constexpr size_t bytes = offsetof(WritebackDescriptor, entries) - offset;
  check_cuda(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(descriptor) + offset,
                             reinterpret_cast<const uint8_t*>(&host) + offset,
                             bytes, cudaMemcpyHostToDevice, stream));
  if (host.entry_count != 0) {
    check_cuda(cudaMemcpyAsync(descriptor->entries, host.entries,
                               host.entry_count * sizeof(WritebackEntry),
                               cudaMemcpyHostToDevice, stream));
  }
  publish_ready_kernel<<<1, 1, 0, stream>>>(&descriptor->ready);
  check_cuda(cudaGetLastError());
}

}  // namespace ukv_writeback
