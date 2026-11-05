// Evaluator-owned harness around the frozen driver: the decode-side publisher
// kernel and the host entry points input.py calls through ctypes. Everything
// above this file in the translation unit is extracted from production.

#include <cstdio>
#include <cstring>

// One fetch round as the decode side publishes it. Arrays index the launch's
// concatenated round data.
struct UkvEvalRound {
  uint32_t fetch_seq;
  uint32_t layer_index;
  uint32_t request_count;
  uint32_t staging_slot_base;
  uint32_t total_pages;
  uint32_t offset_begin;   // request_count + 1 offsets
  uint32_t request_begin;  // request_count ids
  uint32_t page_begin;     // total_pages page ids, masks and first rows
  uint32_t write_begin;    // producer-side metadata writes before the round
  uint32_t write_count;
  // Staging bytes copied to the mirror as soon as completion is observed:
  // what the decode side would read then (zero bytes: not checked).
  uint64_t mirror_offset;
  uint64_t mirror_bytes;
};

// A 32-bit store into producer-private metadata (a block row, its seqlock, or
// a request slot's row_offset), issued by the publisher between rounds.
struct UkvEvalWrite {
  uint64_t address;
  uint32_t value;
  uint32_t reserved;
};

// Pointer fields travel as uint64 so the Python side can fill one flat array.
struct UkvEvalPublishArgs {
  uint64_t request;
  uint64_t control;
  uint64_t stop_flag;
  uint64_t rounds;
  uint64_t offsets;
  uint64_t ids;
  uint64_t pages;
  uint64_t masks;
  uint64_t staging_rows;
  uint64_t writes;
  uint64_t published_ns;
  uint64_t completed_ns;
  uint64_t faults;
  uint64_t status;
  uint64_t timeout_ns;
  uint64_t round_count;
  uint64_t token_rows;
  // The driver's grid completion counter (producer memory) and, per round,
  // its value when the publisher observed completion: the driver counts every
  // CTA in before it publishes, so a smaller value means completion_seq was
  // written by someone else.
  uint64_t done_count;
  uint64_t done_seen;
  uint64_t staging;
  uint64_t mirror;
};

__global__ void __launch_bounds__(1024)
    ukv_eval_publish_kernel(const __grid_constant__ UkvEvalPublishArgs a) {
  __shared__ uint32_t s_abort;
  FetchRequest* request = reinterpret_cast<FetchRequest*>(a.request);
  FetchControl* control = reinterpret_cast<FetchControl*>(a.control);
  const UkvEvalRound* rounds = reinterpret_cast<const UkvEvalRound*>(a.rounds);
  const uint32_t* offsets = reinterpret_cast<const uint32_t*>(a.offsets);
  const uint64_t* ids = reinterpret_cast<const uint64_t*>(a.ids);
  const uint32_t* pages = reinterpret_cast<const uint32_t*>(a.pages);
  const uint64_t* masks = reinterpret_cast<const uint64_t*>(a.masks);
  const uint32_t* first_rows = reinterpret_cast<const uint32_t*>(a.staging_rows);
  const UkvEvalWrite* writes = reinterpret_cast<const UkvEvalWrite*>(a.writes);
  uint64_t* published = reinterpret_cast<uint64_t*>(a.published_ns);
  uint64_t* completed = reinterpret_cast<uint64_t*>(a.completed_ns);
  int32_t* faults = reinterpret_cast<int32_t*>(a.faults);
  uint32_t* status = reinterpret_cast<uint32_t*>(a.status);
  if (threadIdx.x == 0) {
    s_abort = 0u;
  }
  __syncthreads();
  for (uint32_t r = 0; r < static_cast<uint32_t>(a.round_count); ++r) {
    const UkvEvalRound round = rounds[r];
    if (threadIdx.x == 0) {
      // The engine is idle here: the previous round completed and the leader
      // only snapshots after request_ready. Seqlocked rows go odd -> value ->
      // even, as the producer's writeback commits them.
      for (uint32_t w = 0; w < round.write_count; ++w) {
        const UkvEvalWrite write = writes[round.write_begin + w];
        ukv_release_store_u32(reinterpret_cast<uint32_t*>(write.address),
                              write.value);
        __threadfence_system();
      }
      request->fetch_seq = round.fetch_seq;
      request->layer_index = round.layer_index;
      request->request_count = round.request_count;
      request->staging_slot_base = round.staging_slot_base;
      control->fault_code = 0;
      control->fault_detail = 0;
    }
    for (uint32_t i = threadIdx.x; i <= round.request_count; i += blockDim.x) {
      request->request_page_offsets[i] = offsets[round.offset_begin + i];
    }
    for (uint32_t i = threadIdx.x; i < round.request_count; i += blockDim.x) {
      request->prefill_request_ids[i] = ids[round.request_begin + i];
    }
    for (uint32_t i = threadIdx.x; i < round.total_pages; i += blockDim.x) {
      request->logical_page_ids[i] = pages[round.page_begin + i];
      request->row_masks[i] = masks[round.page_begin + i];
      if (a.token_rows) {
        request->staging_rows[i] = first_rows[round.page_begin + i];
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      const uint64_t t0 = ukv_globaltimer();
      ukv_release_store_u32(&control->request_ready, 1u);
      const uint64_t deadline = t0 + a.timeout_ns;
      uint64_t t1 = 0;
      while (true) {
        if (ukv_acquire_load_u32(&control->completion_seq) == round.fetch_seq) {
          t1 = ukv_globaltimer();
          break;
        }
        if (ukv_globaltimer() > deadline) {
          break;
        }
      }
      published[r] = t0;
      completed[r] = t1;
      reinterpret_cast<uint32_t*>(a.done_seen)[r] =
          ukv_acquire_load_u32(reinterpret_cast<const uint32_t*>(a.done_count));
      faults[2 * r] = *reinterpret_cast<volatile int32_t*>(&control->fault_code);
      faults[2 * r + 1] =
          *reinterpret_cast<volatile int32_t*>(&control->fault_detail);
      if (t1 == 0) {
        s_abort = 1u;
        status[1] = r + 1u;
      } else {
        status[0] = r + 1u;
      }
    }
    __syncthreads();
    if (s_abort) {
      break;
    }
    if (round.mirror_bytes != 0) {
      const uint4* from = reinterpret_cast<const uint4*>(
          reinterpret_cast<const uint8_t*>(a.staging) + round.mirror_offset);
      uint4* to = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(a.mirror) +
                                           round.mirror_offset);
      for (uint64_t i = threadIdx.x; i < round.mirror_bytes / 16u;
           i += blockDim.x) {
        to[i] = __ldcv(from + i);
      }
      __syncthreads();
    }
  }
  if (threadIdx.x == 0) {
    __threadfence_system();
    ukv_release_store_u32(reinterpret_cast<uint32_t*>(a.stop_flag), 1u);
  }
}

// Every 8-byte word of the packed pool is a hash of its index, so any
// misplaced or stale row reads back different bytes.
__global__ void ukv_eval_fill_kernel(uint64_t* base, uint64_t words,
                                     uint64_t seed) {
  for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
       i < words; i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
    base[i] = ukv_hash_request_id(i ^ seed) | 0x0101010101010101ull;
  }
}

namespace {
char g_error[512];

int ukv_eval_fail(const char* where, cudaError_t error) {
  std::snprintf(g_error, sizeof(g_error), "%s: %s", where,
                cudaGetErrorString(error));
  return static_cast<int>(error);
}

using EngineKernel = void (*)(UkvPersistentArgs);

EngineKernel ukv_eval_engine_kernel() {
  return ukv_peer_fetch_persistent_kernel<false, true, UKV_MASKED_DSV4>;
}
}  // namespace

// Flat engine parameters (index order is input.py's ENGINE_FIELDS).
// writeback_descriptors: non-null (with conserve_pool) makes the driver's last
// CTA the conservation writeback worker, as in production; it polls these
// zeroed descriptors until stop_flag and never joins a fetch round.
struct UkvEvalEngineParams {
  uint64_t request, snapshot, control, slots, block_rows, row_epochs;
  uint64_t block_row_capacity, max_pages_per_request, conserve_pool;
  uint64_t packed_base, packed_bytes, staging_base, staging_bytes;
  uint64_t layer_offsets, num_layers, frame_stride_bytes, payload_bytes;
  uint64_t destination_slot_bytes, stop_flag, next_page_index, snapshot_seq;
  uint64_t done_count, token_rows, writeback_descriptors;
  uint64_t writeback_descriptor_slots;
};

extern "C" {

const char* ukv_eval_last_error() { return g_error; }

// Sizes the Python side checks its host-built tables against.
uint64_t ukv_eval_size(int which) {
  switch (which) {
    case 0: return sizeof(FetchRequest);
    case 1: return sizeof(FetchControl);
    case 2: return sizeof(UkvRequestSlot);
    case 3: return sizeof(UkvEvalRound);
    case 4: return sizeof(UkvEvalWrite);
    case 5: return sizeof(UkvEvalPublishArgs);
    case 6: return sizeof(UkvEvalEngineParams);
    case 7: return offsetof(UkvRequestSlot, row_offset);
    case 8: return UKV_MASKED_THREADS;
    case 9: return UKV_REQUEST_TABLE_SLOTS;
    case 10: return UKV_MAX_MISS_PAGES;
    case 11: return UKV_MAX_BATCH_REQUESTS;
    case 12: return sizeof(WritebackDescriptor);
    default: return 0;
  }
}

int ukv_eval_enable_peer(int device, int peer) {
  cudaError_t e = cudaSetDevice(device);
  if (e != cudaSuccess) return ukv_eval_fail("cudaSetDevice", e);
  e = cudaDeviceEnablePeerAccess(peer, 0);
  if (e == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();
    return 0;
  }
  return e == cudaSuccess ? 0 : ukv_eval_fail("cudaDeviceEnablePeerAccess", e);
}

// info: static shared bytes, registers per thread, local bytes per thread,
// max threads per block.
int ukv_eval_kernel_info(int device, int dynamic_smem, int64_t* info) {
  cudaError_t e = cudaSetDevice(device);
  if (e != cudaSuccess) return ukv_eval_fail("cudaSetDevice", e);
  const void* kernel = reinterpret_cast<const void*>(ukv_eval_engine_kernel());
  if (dynamic_smem > 48 * 1024) {
    e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             dynamic_smem);
    if (e != cudaSuccess) return ukv_eval_fail("cudaFuncSetAttribute", e);
  }
  cudaFuncAttributes attr{};
  e = cudaFuncGetAttributes(&attr, kernel);
  if (e != cudaSuccess) return ukv_eval_fail("cudaFuncGetAttributes", e);
  info[0] = static_cast<int64_t>(attr.sharedSizeBytes);
  info[1] = attr.numRegs;
  info[2] = static_cast<int64_t>(attr.localSizeBytes);
  info[3] = attr.maxThreadsPerBlock;
  return 0;
}

int ukv_eval_set_context(int device, uint64_t slots, uint64_t block_rows,
                         uint64_t row_epochs, int64_t block_row_capacity,
                         int32_t max_pages_per_request, int32_t conserve_pool) {
  cudaError_t e = cudaSetDevice(device);
  if (e != cudaSuccess) return ukv_eval_fail("cudaSetDevice", e);
  const UkvResolveContext rctx{
      reinterpret_cast<const UkvRequestSlot*>(slots),
      reinterpret_cast<const int32_t*>(block_rows),
      reinterpret_cast<const uint32_t*>(row_epochs), block_row_capacity,
      max_pages_per_request, conserve_pool};
  e = cudaMemcpyToSymbol(ukv_rctx, &rctx, sizeof(rctx));
  return e == cudaSuccess ? 0 : ukv_eval_fail("cudaMemcpyToSymbol", e);
}

int ukv_eval_launch_engine(int device, const UkvEvalEngineParams* p, int blocks,
                           int threads, int dynamic_smem, uint64_t stream) {
  cudaError_t e = cudaSetDevice(device);
  if (e != cudaSuccess) return ukv_eval_fail("cudaSetDevice", e);
  UkvPersistentArgs args;
  std::memset(&args, 0, sizeof(args));
  args.request = reinterpret_cast<FetchRequest*>(p->request);
  args.snapshot = reinterpret_cast<FetchRequest*>(p->snapshot);
  args.control = reinterpret_cast<FetchControl*>(p->control);
  args.slots = reinterpret_cast<const UkvRequestSlot*>(p->slots);
  args.block_rows = reinterpret_cast<int32_t*>(p->block_rows);
  args.row_epochs = reinterpret_cast<uint32_t*>(p->row_epochs);
  args.block_row_capacity = static_cast<int64_t>(p->block_row_capacity);
  args.max_pages_per_request = static_cast<int32_t>(p->max_pages_per_request);
  args.conserve_pool = static_cast<int>(p->conserve_pool);
  args.packed_base = reinterpret_cast<uint8_t*>(p->packed_base);
  args.packed_bytes = p->packed_bytes;
  args.staging_base = reinterpret_cast<uint8_t*>(p->staging_base);
  args.staging_bytes = p->staging_bytes;
  args.layer_offsets = reinterpret_cast<const uint64_t*>(p->layer_offsets);
  args.num_layers = static_cast<int>(p->num_layers);
  args.frame_stride_bytes = p->frame_stride_bytes;
  args.payload_bytes = static_cast<uint32_t>(p->payload_bytes);
  args.destination_slot_bytes = static_cast<uint32_t>(p->destination_slot_bytes);
  args.stop_flag = reinterpret_cast<int32_t*>(p->stop_flag);
  args.next_page_index = reinterpret_cast<uint32_t*>(p->next_page_index);
  args.snapshot_seq = reinterpret_cast<uint32_t*>(p->snapshot_seq);
  args.done_count = reinterpret_cast<uint32_t*>(p->done_count);
  args.writeback_descriptors =
      reinterpret_cast<WritebackDescriptor*>(p->writeback_descriptors);
  args.writeback_descriptor_slots =
      static_cast<uint32_t>(p->writeback_descriptor_slots);
  args.use_tma = 1;
  args.copy_mode = 9;
  args.masked_layout = UKV_MASKED_DSV4;
  args.token_rows = static_cast<int>(p->token_rows);
  args.pipeline_slots = UKV_PIPELINE_SLOTS;
  args.copy = UkvCopyArgs{args.packed_base,
                          args.staging_base,
                          args.packed_bytes,
                          args.staging_bytes,
                          args.frame_stride_bytes,
                          args.payload_bytes,
                          args.destination_slot_bytes,
                          args.next_page_index,
                          args.control};
  const void* kernel = reinterpret_cast<const void*>(ukv_eval_engine_kernel());
  if (dynamic_smem > 48 * 1024) {
    e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             dynamic_smem);
    if (e != cudaSuccess) return ukv_eval_fail("cudaFuncSetAttribute", e);
  }
  ukv_eval_engine_kernel()<<<blocks, threads, dynamic_smem,
                             reinterpret_cast<cudaStream_t>(stream)>>>(args);
  e = cudaGetLastError();
  return e == cudaSuccess ? 0 : ukv_eval_fail("engine launch", e);
}

int ukv_eval_launch_publisher(int device, const UkvEvalPublishArgs* args,
                              uint64_t stream) {
  cudaError_t e = cudaSetDevice(device);
  if (e != cudaSuccess) return ukv_eval_fail("cudaSetDevice", e);
  ukv_eval_publish_kernel<<<1, 1024, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      *args);
  e = cudaGetLastError();
  return e == cudaSuccess ? 0 : ukv_eval_fail("publisher launch", e);
}

int ukv_eval_fill(int device, uint64_t base, uint64_t bytes, uint64_t seed,
                  uint64_t stream) {
  cudaError_t e = cudaSetDevice(device);
  if (e != cudaSuccess) return ukv_eval_fail("cudaSetDevice", e);
  ukv_eval_fill_kernel<<<1024, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<uint64_t*>(base), bytes / 8u, seed);
  e = cudaGetLastError();
  return e == cudaSuccess ? 0 : ukv_eval_fail("fill launch", e);
}

}  // extern "C"
