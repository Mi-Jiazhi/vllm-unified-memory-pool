// Standalone Hopper NVLS / P2P symmetric int32 AllGather extension
// Migrated from wt-ukv-glm51-dp4/csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu
// for Decode TP Batch-Split DSA Indexer (supports TP up to 8, bs up to 256 @ topk=2048).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

#define CHECK_CUDA(expr)                                                   \
  do {                                                                     \
    cudaError_t _err = (expr);                                             \
    TORCH_CHECK(_err == cudaSuccess, #expr " failed: ",                    \
                cudaGetErrorString(_err));                                 \
  } while (0)

#define CHECK_CU(expr)                                                     \
  do {                                                                     \
    CUresult _rc = (expr);                                                 \
    if (_rc != CUDA_SUCCESS) {                                             \
      const char* _msg = nullptr;                                          \
      cuGetErrorString(_rc, &_msg);                                        \
      TORCH_CHECK(false, #expr " failed: ", _msg ? _msg : "unknown",       \
                  " (", static_cast<int>(_rc), ")");                       \
    }                                                                      \
  } while (0)

namespace {

constexpr int TP_AG_MAX_RANKS = 8;
constexpr int64_t TP_AG_MAX_ELEMS = 256 * 2048;
constexpr int TP_AG_NVLS_SLOTS = 4;
constexpr int TP_AG_THREADS = 1024;

struct alignas(128) TpAgRegion {
  unsigned long long ag_send_ticket;
  uint32_t _pad0[30];
  uint32_t ag_ready_seq[TP_AG_MAX_RANKS][32];
  uint32_t ag_done_seq[TP_AG_MAX_RANKS][32];
  int32_t ag_slots[2][TP_AG_MAX_ELEMS];
};

struct TpAgPeerPtrs {
  TpAgRegion* peers[TP_AG_MAX_RANKS];
};

__device__ __forceinline__ uint32_t acquire_load_u32(const uint32_t* addr) {
  uint32_t value;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(value)
               : "l"(addr)
               : "memory");
  return value;
}

__device__ __forceinline__ void release_store_u32(uint32_t* addr,
                                                  uint32_t value) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(addr), "r"(value)
               : "memory");
}

template <bool UseNvls>
__global__ __launch_bounds__(TP_AG_THREADS, 1) void tp_p2p_allgather_kernel(
    int32_t* __restrict__ full_buf, int32_t total_elems,
    int32_t local_elem_offset, int32_t local_elem_count, int rank,
    int world_size, TpAgRegion* __restrict__ local_reg,
    const __grid_constant__ TpAgPeerPtrs peer_ptrs,
    int32_t* __restrict__ mc_payload_base,
    const int32_t* __restrict__ local_payload_base) {
  __shared__ unsigned long long s_step64;
  if (threadIdx.x == 0) {
    const unsigned long long step64 =
        atomicAdd(&local_reg->ag_send_ticket, 1ULL) + 1ULL;
    s_step64 = step64;
    constexpr unsigned long long kNumSlots =
        UseNvls ? static_cast<unsigned long long>(TP_AG_NVLS_SLOTS) : 2ULL;
    if (step64 > kNumSlots) {
      const uint32_t need = static_cast<uint32_t>(step64 - kNumSlots);
      for (int p = 0; p < world_size; ++p) {
        if (p == rank) {
          continue;
        }
        while (static_cast<int32_t>(
                   acquire_load_u32(&local_reg->ag_done_seq[p][0]) - need) <
               0) {
          __nanosleep(32);
        }
      }
    }
  }
  __syncthreads();

  const uint32_t step32 = static_cast<uint32_t>(s_step64);
  const uint32_t tid = threadIdx.x;
  const uint32_t stride = TP_AG_THREADS;

  // Phase 1: Publish local shard into ring slot.
  if (local_elem_count > 0) {
    const bool aligned4 = (((local_elem_offset | local_elem_count) & 3) == 0);
    const int32_t* __restrict__ src_slice = full_buf + local_elem_offset;

    if constexpr (UseNvls) {
      const uint32_t slot = step32 & (TP_AG_NVLS_SLOTS - 1u);
      int32_t* const mc_slot =
          mc_payload_base + static_cast<int64_t>(slot) * TP_AG_MAX_ELEMS +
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
          for (int p = 0; p < TP_AG_MAX_RANKS; ++p) {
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

  // Phase 2: All-to-all release/acquire barrier.
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
  }
  __syncthreads();
  if (tid < static_cast<uint32_t>(world_size) && static_cast<int>(tid) != rank) {
    release_store_u32(&peer_ptrs.peers[tid]->ag_ready_seq[rank][0], step32);
    while (static_cast<int32_t>(
               acquire_load_u32(&local_reg->ag_ready_seq[tid][0]) - step32) <
           0) {
      __nanosleep(32);
    }
  }
  __syncthreads();

  // Phase 3: Pull all peers' shards into full_buf.
  const int32_t remote_elems = total_elems - local_elem_count;
  if (remote_elems > 0) {
    const int32_t* __restrict__ slot_src = nullptr;
    if constexpr (UseNvls) {
      const uint32_t slot = step32 & (TP_AG_NVLS_SLOTS - 1u);
      slot_src = local_payload_base +
                 static_cast<int64_t>(slot) * TP_AG_MAX_ELEMS;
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

  // Signal peers done reading this slot.
  __syncthreads();
  if (tid < static_cast<uint32_t>(world_size) && static_cast<int>(tid) != rank) {
    release_store_u32(&peer_ptrs.peers[tid]->ag_done_seq[rank][0], step32);
  }
}

struct VmmAllocation {
  CUmemGenericAllocationHandle phys_handle = 0;
  CUdeviceptr va = 0;
  size_t alloc_bytes = 0;
  int device = -1;
};

struct NvlsObject {
  CUmemGenericAllocationHandle mc_handle = 0;
  size_t alloc_bytes = 0;
  CUdeviceptr mc_va = 0;
  int mapped_device = -1;
};

std::mutex g_mutex;
std::unordered_map<uint64_t, VmmAllocation> g_vmm_allocs;
std::unordered_map<int64_t, NvlsObject> g_nvls_objs;
int64_t g_next_id = 1;

int64_t alloc_device(int64_t num_bytes, int64_t device) {
  TORCH_CHECK(num_bytes > 0, "num_bytes must be positive");
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  void* ptr = nullptr;
  CHECK_CUDA(cudaMalloc(&ptr, static_cast<size_t>(num_bytes)));
  CHECK_CUDA(cudaMemset(ptr, 0, static_cast<size_t>(num_bytes)));
  return reinterpret_cast<int64_t>(ptr);
}

void free_device(int64_t ptr) {
  if (ptr != 0) {
    CHECK_CUDA(cudaFree(reinterpret_cast<void*>(ptr)));
  }
}

std::tuple<py::bytes, int64_t, int64_t> export_region(int64_t pointer) {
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

int64_t open_region(const py::bytes& handle_bytes, int64_t offset,
                    int64_t device) {
  const std::string raw = handle_bytes;
  TORCH_CHECK(raw.size() == sizeof(cudaIpcMemHandle_t), "bad IPC handle size");
  cudaIpcMemHandle_t handle{};
  std::memcpy(&handle, raw.data(), sizeof(handle));
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  void* base = nullptr;
  CHECK_CUDA(
      cudaIpcOpenMemHandle(&base, handle, cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(base) + offset;
}

int64_t region_bytes() { return static_cast<int64_t>(sizeof(TpAgRegion)); }

int64_t max_elems() { return TP_AG_MAX_ELEMS; }

int64_t nvls_payload_bytes() {
  return static_cast<int64_t>(TP_AG_NVLS_SLOTS) * TP_AG_MAX_ELEMS *
         static_cast<int64_t>(sizeof(int32_t));
}

bool nvls_supported(int64_t device) {
  if (cuInit(0) != CUDA_SUCCESS) return false;
  CUdevice dev = 0;
  if (cuDeviceGet(&dev, static_cast<int>(device)) != CUDA_SUCCESS) return false;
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

int64_t vmm_granularity(int64_t device, int64_t num_mc_devices) {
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
  if (num_mc_devices > 0 && nvls_supported(device)) {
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

std::tuple<torch::Tensor, int64_t> alloc_vmm_staging(int64_t num_bytes,
                                                     int64_t device,
                                                     int64_t num_mc_devices) {
  TORCH_CHECK(num_bytes > 0, "num_bytes must be positive");
  CHECK_CU(cuInit(0));
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  CHECK_CUDA(cudaFree(nullptr));

  const size_t gran =
      static_cast<size_t>(vmm_granularity(device, num_mc_devices));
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
    std::lock_guard<std::mutex> lock(g_mutex);
    g_vmm_allocs[static_cast<uint64_t>(va)] =
        VmmAllocation{phys, va, alloc_bytes, static_cast<int>(device)};
  }

  const auto options =
      torch::TensorOptions()
          .dtype(torch::kUInt8)
          .device(torch::kCUDA, static_cast<c10::DeviceIndex>(device));
  auto deleter = [](void* ptr) {
    if (ptr == nullptr) return;
    VmmAllocation entry{};
    {
      std::lock_guard<std::mutex> lock(g_mutex);
      auto it = g_vmm_allocs.find(reinterpret_cast<uint64_t>(ptr));
      if (it == g_vmm_allocs.end()) return;
      entry = it->second;
      g_vmm_allocs.erase(it);
    }
    cuMemUnmap(entry.va, entry.alloc_bytes);
    cuMemAddressFree(entry.va, entry.alloc_bytes);
    cuMemRelease(entry.phys_handle);
  };
  torch::Tensor tensor = torch::from_blob(reinterpret_cast<void*>(va),
                                          {num_bytes}, deleter, options);
  return {tensor, static_cast<int64_t>(alloc_bytes)};
}

void nvls_add_device(int64_t mc_obj_id, int64_t device) {
  CUmemGenericAllocationHandle mc_h = 0;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_nvls_objs.find(mc_obj_id);
    TORCH_CHECK(it != g_nvls_objs.end(), "unknown mc_obj_id ", mc_obj_id);
    mc_h = it->second.mc_handle;
  }
  CHECK_CU(cuInit(0));
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  CHECK_CUDA(cudaFree(nullptr));
  CUdevice dev = 0;
  CHECK_CU(cuDeviceGet(&dev, static_cast<int>(device)));
  CHECK_CU(cuMulticastAddDevice(mc_h, dev));
}

std::tuple<int64_t, int64_t> nvls_create_multicast(int64_t alloc_bytes,
                                                   int64_t num_devices) {
  TORCH_CHECK(alloc_bytes > 0, "alloc_bytes must be positive");
  TORCH_CHECK(num_devices >= 1 && num_devices <= 16, "bad num_devices");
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
    std::lock_guard<std::mutex> lock(g_mutex);
    obj_id = g_next_id++;
    NvlsObject obj{};
    obj.mc_handle = mc_h;
    obj.alloc_bytes = static_cast<size_t>(alloc_bytes);
    g_nvls_objs[obj_id] = obj;
  }
  return {obj_id, static_cast<int64_t>(mc_fd)};
}

int64_t nvls_import_multicast(int64_t mc_fd, int64_t alloc_bytes,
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
    std::lock_guard<std::mutex> lock(g_mutex);
    obj_id = g_next_id++;
    NvlsObject obj{};
    obj.mc_handle = mc_h;
    obj.alloc_bytes = static_cast<size_t>(alloc_bytes);
    g_nvls_objs[obj_id] = obj;
  }
  if (add_device) {
    nvls_add_device(obj_id, device);
  }
  return obj_id;
}

void nvls_bind_staging(int64_t mc_obj_id, int64_t staging_ptr) {
  CUmemGenericAllocationHandle mc_h = 0;
  size_t alloc_bytes = 0;
  VmmAllocation vmm{};
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto mc_it = g_nvls_objs.find(mc_obj_id);
    TORCH_CHECK(mc_it != g_nvls_objs.end(), "unknown mc_obj_id");
    auto vmm_it = g_vmm_allocs.find(static_cast<uint64_t>(staging_ptr));
    TORCH_CHECK(vmm_it != g_vmm_allocs.end(), "unknown staging_ptr");
    mc_h = mc_it->second.mc_handle;
    alloc_bytes = mc_it->second.alloc_bytes;
    vmm = vmm_it->second;
    TORCH_CHECK(vmm.alloc_bytes == alloc_bytes, "alloc_bytes mismatch");
  }
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(vmm.device));
  CHECK_CU(cuMulticastBindMem(mc_h, 0, vmm.phys_handle, 0, alloc_bytes, 0));
}

int64_t nvls_map_multicast(int64_t mc_obj_id, int64_t device) {
  CUmemGenericAllocationHandle mc_h = 0;
  size_t alloc_bytes = 0;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_nvls_objs.find(mc_obj_id);
    TORCH_CHECK(it != g_nvls_objs.end(), "unknown mc_obj_id");
    if (it->second.mc_va != 0 &&
        it->second.mapped_device == static_cast<int>(device)) {
      return static_cast<int64_t>(it->second.mc_va);
    }
    mc_h = it->second.mc_handle;
    alloc_bytes = it->second.alloc_bytes;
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
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_nvls_objs.find(mc_obj_id);
    if (it != g_nvls_objs.end()) {
      it->second.mc_va = mc_va;
      it->second.mapped_device = static_cast<int>(device);
    }
  }
  return static_cast<int64_t>(mc_va);
}

void p2p_allgather_i32(const torch::Tensor& full_tensor,
                       int64_t local_elem_offset, int64_t local_elem_count,
                       int64_t rank, int64_t world_size, int64_t local_ptr,
                       const std::vector<int64_t>& peer_ptrs,
                       int64_t mc_payload_ptr, int64_t local_payload_ptr) {
  TORCH_CHECK(full_tensor.is_cuda() && full_tensor.is_contiguous(),
              "p2p_allgather_i32 requires contiguous CUDA tensor");
  TORCH_CHECK(full_tensor.scalar_type() == torch::kInt32,
              "p2p_allgather_i32 requires int32 tensor");
  const int64_t total_elems = full_tensor.numel();
  if (total_elems <= 0 || world_size <= 1) return;
  TORCH_CHECK(total_elems <= TP_AG_MAX_ELEMS, "numel exceeds max");
  TORCH_CHECK(world_size <= TP_AG_MAX_RANKS, "world_size exceeds max");
  TORCH_CHECK(rank >= 0 && rank < world_size, "bad rank");
  TORCH_CHECK(local_elem_offset >= 0 && local_elem_count >= 0 &&
                  local_elem_offset + local_elem_count <= total_elems,
              "invalid local slice");
  TORCH_CHECK(static_cast<int64_t>(peer_ptrs.size()) == world_size,
              "peer_ptrs length mismatch");
  TORCH_CHECK(local_ptr != 0, "local_ptr must be non-zero");

  const at::cuda::CUDAGuard guard(full_tensor.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  auto* local_reg = reinterpret_cast<TpAgRegion*>(local_ptr);
  TpAgPeerPtrs peers{};
  for (int r = 0; r < static_cast<int>(world_size); ++r) {
    TORCH_CHECK(peer_ptrs[r] != 0, "peer_ptrs[r] must be non-zero");
    peers.peers[r] = reinterpret_cast<TpAgRegion*>(peer_ptrs[r]);
  }
  const bool use_nvls = (mc_payload_ptr != 0 && local_payload_ptr != 0);
  auto* mc_ptr = reinterpret_cast<int32_t*>(mc_payload_ptr);
  const auto* lp_ptr = reinterpret_cast<const int32_t*>(local_payload_ptr);
  int32_t* data_ptr = full_tensor.data_ptr<int32_t>();

  if (use_nvls) {
    tp_p2p_allgather_kernel<true><<<1, TP_AG_THREADS, 0, stream>>>(
        data_ptr, static_cast<int32_t>(total_elems),
        static_cast<int32_t>(local_elem_offset),
        static_cast<int32_t>(local_elem_count), static_cast<int>(rank),
        static_cast<int>(world_size), local_reg, peers, mc_ptr, lp_ptr);
  } else {
    tp_p2p_allgather_kernel<false><<<1, TP_AG_THREADS, 0, stream>>>(
        data_ptr, static_cast<int32_t>(total_elems),
        static_cast<int32_t>(local_elem_offset),
        static_cast<int32_t>(local_elem_count), static_cast<int>(rank),
        static_cast<int>(world_size), local_reg, peers, mc_ptr, lp_ptr);
  }
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("alloc_device", &alloc_device);
  m.def("free_device", &free_device);
  m.def("export_region", &export_region);
  m.def("open_region", &open_region);
  m.def("region_bytes", &region_bytes);
  m.def("max_elems", &max_elems);
  m.def("nvls_payload_bytes", &nvls_payload_bytes);
  m.def("nvls_supported", &nvls_supported);
  m.def("alloc_vmm_staging", &alloc_vmm_staging);
  m.def("nvls_create_multicast", &nvls_create_multicast);
  m.def("nvls_add_device", &nvls_add_device);
  m.def("nvls_import_multicast", &nvls_import_multicast);
  m.def("nvls_bind_staging", &nvls_bind_staging);
  m.def("nvls_map_multicast", &nvls_map_multicast);
  m.def("p2p_allgather_i32", &p2p_allgather_i32);
}
