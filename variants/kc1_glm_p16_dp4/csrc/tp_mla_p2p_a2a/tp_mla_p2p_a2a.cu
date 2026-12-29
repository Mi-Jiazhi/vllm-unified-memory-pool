// Standalone Hopper SM90 Multi-CTA 1-Hop Direct P2P All-to-All CUDA Extension
// for Attention-Only Batch-Split MLA (WS-1A):
//   - p2p_mla_head_to_batch_1hop_bf16: src(T, H_local, D) -> peer_dsts(T_r, W*H_local, D)
//   - p2p_mla_batch_to_head_1hop_bf16: src(T_r, W*H_local, D) -> peer_dsts(T, H_local, D)
//
// Features:
//   * 1-hop zero-copy direct P2P writes into IPC-exported destination buffers
//   * Compile-time ROW_VEC4 specialization (1024/1152/2048/2304) for zero-div
//     100%-coalesced warp-aligned flat grid-stride transfers across all threads
//   * Ring-rotated peer schedule to avoid NVSwitch incast
//   * Local shard copy overlapped between ready_seq publish and peer wait
//   * Hopper SM90 PDL (griddepcontrol.wait / launch_dependents)
//   * 100% Full-Step CUDA Graph safe (GPU-side per-CTA monotonic step ticket)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <tuple>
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

constexpr int MLA_A2A_SLOTS = 4;
constexpr int MLA_A2A_MAX_PEERS = 8;
constexpr int MLA_A2A_MAX_CTAS = 64;
constexpr int MLA_A2A_DEFAULT_CTAS = 32;
constexpr int MLA_A2A_THREADS = 256;

struct alignas(128) MlaA2aControl {
  // Padded to 128B per CTA to eliminate cross-CTA cache-line false sharing.
  unsigned long long cta_ticket[MLA_A2A_MAX_CTAS][16];
  uint32_t ready_seq[MLA_A2A_MAX_CTAS][32];
  uint32_t done_seq[MLA_A2A_MAX_CTAS][32];
};

struct MlaA2aPeerCtrls {
  MlaA2aControl* peers[MLA_A2A_MAX_PEERS];
};

struct MlaA2aPeerBufs {
  uint8_t* peers[MLA_A2A_MAX_PEERS];
};

struct MlaA2aShardLayout {
  int32_t starts[MLA_A2A_MAX_PEERS + 1];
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

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ============================================================================
// 1-Hop Direct Zero-Copy P2P Kernels (flat grid-stride, 256 threads/CTA)
// ============================================================================

template <int kRowVec4, bool UsePdl>
__global__ __launch_bounds__(MLA_A2A_THREADS, 2)
void p2p_mla_head_to_batch_1hop_bf16_kernel(
    const uint4* __restrict__ src_v4,
    int64_t src_tok_stride_v4,
    int32_t dyn_row_vec4,
    const __grid_constant__ MlaA2aShardLayout shards,
    int rank,
    int world_size,
    int num_ctas,
    MlaA2aControl* __restrict__ local_ctrl,
    const __grid_constant__ MlaA2aPeerCtrls peer_ctrls,
    const __grid_constant__ MlaA2aPeerBufs peer_dsts) {
  const int b = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const int32_t row_vec4 = (kRowVec4 > 0) ? kRowVec4 : dyn_row_vec4;
  const int32_t gtid = b * MLA_A2A_THREADS + static_cast<int32_t>(tid);
  const int32_t gstride = num_ctas * MLA_A2A_THREADS;

  __shared__ uint32_t s_step32;
  if (tid == 0) {
    const unsigned long long step64 =
        atomicAdd(&local_ctrl->cta_ticket[b][0], 1ULL) + 1ULL;
    s_step32 = static_cast<uint32_t>(step64);
  }
  __syncthreads();
  const uint32_t step32 = s_step32;

  if constexpr (UsePdl) {
    pdl_wait();
  }

  // Step 1: Ring-rotated 1-hop remote P2P writes directly into peer_dsts[p]
  for (int step_p = 1; step_p < world_size; ++step_p) {
    const int p = (rank + step_p) % world_size;
    const int32_t t_start = shards.starts[p];
    const int32_t t_count = shards.starts[p + 1] - t_start;
    if (t_count <= 0) continue;
    uint4* __restrict__ peer_dst = reinterpret_cast<uint4*>(peer_dsts.peers[p]);
    const int32_t total_vecs = t_count * row_vec4;
    for (int32_t idx = gtid; idx < total_vecs; idx += gstride) {
      const int32_t t_rel = idx / row_vec4;
      const int32_t v = idx - t_rel * row_vec4;
      const int64_t src_off =
          static_cast<int64_t>(t_start + t_rel) * src_tok_stride_v4 + v;
      const int64_t dst_off =
          (static_cast<int64_t>(t_rel) * world_size + rank) * row_vec4 + v;
      peer_dst[dst_off] = __ldg(src_v4 + src_off);
    }
  }

  // Step 2: Every thread fences its OWN remote P2P stores to system scope
  // BEFORE CTA barrier so all 256 threads' NVLink writes are globally visible
  // on every remote GPU before ready_seq is published.
  __threadfence_system();
  __syncthreads();
  if (tid < static_cast<uint32_t>(world_size) && static_cast<int>(tid) != rank) {
    release_store_u32(&peer_ctrls.peers[tid]->ready_seq[b][rank], step32);
  }

  // Step 3 (overlapped behind peer ready_seq transit): Local shard copy
  const int32_t my_start = shards.starts[rank];
  const int32_t my_count = shards.starts[rank + 1] - my_start;
  if (my_count > 0) {
    uint4* __restrict__ my_dst = reinterpret_cast<uint4*>(peer_dsts.peers[rank]);
    const int32_t total_vecs = my_count * row_vec4;
    for (int32_t idx = gtid; idx < total_vecs; idx += gstride) {
      const int32_t t_rel = idx / row_vec4;
      const int32_t v = idx - t_rel * row_vec4;
      const int64_t src_off =
          static_cast<int64_t>(my_start + t_rel) * src_tok_stride_v4 + v;
      const int64_t dst_off =
          (static_cast<int64_t>(t_rel) * world_size + rank) * row_vec4 + v;
      my_dst[dst_off] = __ldg(src_v4 + src_off);
    }
  }

  // Step 4: Wait for remote peers' ready_seq for this CTA
  if (tid < static_cast<uint32_t>(world_size) && static_cast<int>(tid) != rank) {
    while (static_cast<int32_t>(
               acquire_load_u32(&local_ctrl->ready_seq[b][tid]) - step32) < 0) {
      __nanosleep(16);
    }
  }
  __syncthreads();
}

template <int kRowVec4, bool UsePdl>
__global__ __launch_bounds__(MLA_A2A_THREADS, 2)
void p2p_mla_batch_to_head_1hop_bf16_kernel(
    const uint4* __restrict__ src_v4,
    int32_t dyn_row_vec4,
    const __grid_constant__ MlaA2aShardLayout shards,
    int rank,
    int world_size,
    int num_ctas,
    MlaA2aControl* __restrict__ local_ctrl,
    const __grid_constant__ MlaA2aPeerCtrls peer_ctrls,
    const __grid_constant__ MlaA2aPeerBufs peer_dsts) {
  const int b = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const int32_t row_vec4 = (kRowVec4 > 0) ? kRowVec4 : dyn_row_vec4;
  const int32_t gtid = b * MLA_A2A_THREADS + static_cast<int32_t>(tid);
  const int32_t gstride = num_ctas * MLA_A2A_THREADS;

  __shared__ uint32_t s_step32;
  if (tid == 0) {
    const unsigned long long step64 =
        atomicAdd(&local_ctrl->cta_ticket[b][0], 1ULL) + 1ULL;
    s_step32 = static_cast<uint32_t>(step64);
  }
  __syncthreads();
  const uint32_t step32 = s_step32;

  if constexpr (UsePdl) {
    pdl_wait();
  }

  const int32_t my_start = shards.starts[rank];
  const int32_t my_count = shards.starts[rank + 1] - my_start;
  const int32_t total_vecs = my_count * row_vec4;

  // Step 1: Ring-rotated 1-hop remote P2P writes directly into peer_dsts[p]
  if (total_vecs > 0) {
    const int64_t dst_tok_base = static_cast<int64_t>(my_start) * row_vec4;
    for (int step_p = 1; step_p < world_size; ++step_p) {
      const int p = (rank + step_p) % world_size;
      uint4* __restrict__ peer_dst = reinterpret_cast<uint4*>(peer_dsts.peers[p]);
      for (int32_t idx = gtid; idx < total_vecs; idx += gstride) {
        const int32_t t_rel = idx / row_vec4;
        const int32_t v = idx - t_rel * row_vec4;
        const int64_t src_off =
            (static_cast<int64_t>(t_rel) * world_size + p) * row_vec4 + v;
        const int64_t dst_off = dst_tok_base + idx;
        peer_dst[dst_off] = __ldg(src_v4 + src_off);
      }
    }
  }

  // Step 2: Every thread fences its OWN remote P2P stores to system scope
  // BEFORE CTA barrier so all 256 threads' NVLink writes are globally visible
  // on every remote GPU before ready_seq is published.
  __threadfence_system();
  __syncthreads();
  if (tid < static_cast<uint32_t>(world_size) && static_cast<int>(tid) != rank) {
    release_store_u32(&peer_ctrls.peers[tid]->ready_seq[b][rank], step32);
  }

  // Step 3 (overlapped behind peer ready_seq transit): Local shard copy
  if (total_vecs > 0) {
    uint4* __restrict__ my_dst = reinterpret_cast<uint4*>(peer_dsts.peers[rank]);
    const int64_t dst_tok_base = static_cast<int64_t>(my_start) * row_vec4;
    for (int32_t idx = gtid; idx < total_vecs; idx += gstride) {
      const int32_t t_rel = idx / row_vec4;
      const int32_t v = idx - t_rel * row_vec4;
      const int64_t src_off =
          (static_cast<int64_t>(t_rel) * world_size + rank) * row_vec4 + v;
      my_dst[dst_tok_base + idx] = __ldg(src_v4 + src_off);
    }
  }

  // Step 4: Wait for remote peers' ready_seq for this CTA
  if (tid < static_cast<uint32_t>(world_size) && static_cast<int>(tid) != rank) {
    while (static_cast<int32_t>(
               acquire_load_u32(&local_ctrl->ready_seq[b][tid]) - step32) < 0) {
      __nanosleep(16);
    }
  }
  __syncthreads();
}

template <int kRowVec4>
void launch_h2b_1hop(
    const uint4* src_v4, int64_t src_tok_stride_v4, int32_t row_vec4,
    const MlaA2aShardLayout& layout, int rank, int world_size, int num_ctas,
    MlaA2aControl* local_ctrl, const MlaA2aPeerCtrls& pctrls,
    const MlaA2aPeerBufs& pdsts, bool use_pdl, cudaStream_t stream) {
  if (use_pdl) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned int>(num_ctas), 1, 1);
    config.blockDim = dim3(MLA_A2A_THREADS, 1, 1);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = 1;
    CHECK_CUDA(cudaLaunchKernelEx(
        &config, p2p_mla_head_to_batch_1hop_bf16_kernel<kRowVec4, true>,
        src_v4, src_tok_stride_v4, row_vec4, layout,
        rank, world_size, num_ctas, local_ctrl, pctrls, pdsts));
  } else {
    p2p_mla_head_to_batch_1hop_bf16_kernel<kRowVec4, false><<<
        num_ctas, MLA_A2A_THREADS, 0, stream>>>(
        src_v4, src_tok_stride_v4, row_vec4, layout,
        rank, world_size, num_ctas, local_ctrl, pctrls, pdsts);
    CHECK_CUDA(cudaGetLastError());
  }
}

template <int kRowVec4>
void launch_b2h_1hop(
    const uint4* src_v4, int32_t row_vec4,
    const MlaA2aShardLayout& layout, int rank, int world_size, int num_ctas,
    MlaA2aControl* local_ctrl, const MlaA2aPeerCtrls& pctrls,
    const MlaA2aPeerBufs& pdsts, bool use_pdl, cudaStream_t stream) {
  if (use_pdl) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned int>(num_ctas), 1, 1);
    config.blockDim = dim3(MLA_A2A_THREADS, 1, 1);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = 1;
    CHECK_CUDA(cudaLaunchKernelEx(
        &config, p2p_mla_batch_to_head_1hop_bf16_kernel<kRowVec4, true>,
        src_v4, row_vec4, layout,
        rank, world_size, num_ctas, local_ctrl, pctrls, pdsts));
  } else {
    p2p_mla_batch_to_head_1hop_bf16_kernel<kRowVec4, false><<<
        num_ctas, MLA_A2A_THREADS, 0, stream>>>(
        src_v4, row_vec4, layout,
        rank, world_size, num_ctas, local_ctrl, pctrls, pdsts);
    CHECK_CUDA(cudaGetLastError());
  }
}

// ============================================================================
// Memory / IPC Helpers & PyBind Launchers
// ============================================================================

int64_t alloc_device(int64_t num_bytes, int64_t device) {
  TORCH_CHECK(num_bytes > 0, "num_bytes must be positive");
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  void* ptr = nullptr;
  CHECK_CUDA(cudaMalloc(&ptr, static_cast<size_t>(num_bytes)));
  CHECK_CUDA(cudaMemset(ptr, 0, static_cast<size_t>(num_bytes)));
  return reinterpret_cast<int64_t>(ptr);
}

torch::Tensor alloc_ipc_tensor(int64_t num_bytes, int64_t device) {
  TORCH_CHECK(num_bytes > 0, "num_bytes must be positive");
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  void* ptr = nullptr;
  CHECK_CUDA(cudaMalloc(&ptr, static_cast<size_t>(num_bytes)));
  CHECK_CUDA(cudaMemset(ptr, 0, static_cast<size_t>(num_bytes)));
  const auto options =
      torch::TensorOptions()
          .dtype(torch::kUInt8)
          .device(torch::kCUDA, static_cast<c10::DeviceIndex>(device));
  auto deleter = [](void* p) {
    if (p != nullptr) {
      cudaFree(p);
    }
  };
  return torch::from_blob(ptr, {num_bytes}, deleter, options);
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

bool can_access_peer(int64_t device, int64_t peer_device) {
  if (device == peer_device) return true;
  int can = 0;
  cudaError_t err = cudaDeviceCanAccessPeer(&can, static_cast<int>(device),
                                            static_cast<int>(peer_device));
  return err == cudaSuccess && can != 0;
}

int64_t control_bytes() { return static_cast<int64_t>(sizeof(MlaA2aControl)); }
int64_t num_slots() { return MLA_A2A_SLOTS; }
int64_t default_num_ctas() { return MLA_A2A_DEFAULT_CTAS; }

void p2p_mla_head_to_batch_1hop_bf16(
    const torch::Tensor& src,
    const std::vector<int64_t>& shard_starts,
    int64_t rank,
    int64_t world_size,
    int64_t local_ctrl_ptr,
    const std::vector<int64_t>& peer_ctrl_ptrs,
    const std::vector<int64_t>& peer_dst_ptrs,
    int64_t dst_capacity_bytes,
    int64_t num_ctas,
    bool use_pdl) {
  TORCH_CHECK(world_size >= 2 && world_size <= MLA_A2A_MAX_PEERS,
              "world_size must be in [2, 8], got ", world_size);
  TORCH_CHECK(rank >= 0 && rank < world_size, "bad rank ", rank);
  if (num_ctas <= 0) num_ctas = MLA_A2A_DEFAULT_CTAS;
  TORCH_CHECK(num_ctas >= 1 && num_ctas <= MLA_A2A_MAX_CTAS,
              "num_ctas must be in [1, 64], got ", num_ctas);
  TORCH_CHECK(static_cast<int64_t>(shard_starts.size()) == world_size + 1,
              "shard_starts length mismatch");
  TORCH_CHECK(static_cast<int64_t>(peer_ctrl_ptrs.size()) == world_size &&
                  static_cast<int64_t>(peer_dst_ptrs.size()) == world_size,
              "peer ptr vector length mismatch");

  TORCH_CHECK(src.is_cuda() && src.scalar_type() == torch::kBFloat16 &&
                  src.dim() == 3,
              "src must be CUDA bf16 (T, H_local, D)");
  const int64_t T = src.size(0);
  const int64_t H_local = src.size(1);
  const int64_t D = src.size(2);
  TORCH_CHECK(src.stride(2) == 1 && src.stride(1) == D,
              "src inner dims must be contiguous");
  TORCH_CHECK(src.stride(0) >= H_local * D && (src.stride(0) % 8 == 0),
              "src stride(0) invalid");
  TORCH_CHECK((H_local * D) % 8 == 0, "H_local * D must be multiple of 8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(src.data_ptr()) % 16 == 0,
              "src must be 16-byte aligned");

  MlaA2aShardLayout layout{};
  int64_t max_t_shard = 0;
  for (int p = 0; p <= static_cast<int>(world_size); ++p) {
    layout.starts[p] = static_cast<int32_t>(shard_starts[p]);
    if (p > 0) {
      TORCH_CHECK(shard_starts[p] >= shard_starts[p - 1],
                  "shard_starts must be non-decreasing");
      max_t_shard = std::max(max_t_shard, shard_starts[p] - shard_starts[p - 1]);
    }
  }
  TORCH_CHECK(shard_starts[0] == 0 && shard_starts[world_size] == T,
              "shard_starts must span [0, T]");
  const int64_t need_bytes =
      max_t_shard * world_size * H_local * D * static_cast<int64_t>(sizeof(uint16_t));
  TORCH_CHECK(need_bytes <= dst_capacity_bytes,
              "dst_capacity_bytes too small: need ", need_bytes,
              " got ", dst_capacity_bytes);

  MlaA2aPeerCtrls pctrls{};
  MlaA2aPeerBufs pdsts{};
  for (int p = 0; p < static_cast<int>(world_size); ++p) {
    TORCH_CHECK(peer_ctrl_ptrs[p] != 0 && peer_dst_ptrs[p] != 0,
                "peer ptrs must be non-zero");
    pctrls.peers[p] = reinterpret_cast<MlaA2aControl*>(peer_ctrl_ptrs[p]);
    pdsts.peers[p] = reinterpret_cast<uint8_t*>(peer_dst_ptrs[p]);
  }

  const at::cuda::CUDAGuard guard(src.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const auto* src_v4 = reinterpret_cast<const uint4*>(src.data_ptr());
  const int64_t src_tok_stride_v4 = src.stride(0) / 8;
  const int32_t row_vec4 = static_cast<int32_t>((H_local * D) / 8);
  auto* local_ctrl = reinterpret_cast<MlaA2aControl*>(local_ctrl_ptr);

  switch (row_vec4) {
    case 1024:
      launch_h2b_1hop<1024>(src_v4, src_tok_stride_v4, row_vec4, layout,
                            rank, world_size, num_ctas, local_ctrl, pctrls,
                            pdsts, use_pdl, stream);
      break;
    case 1152:
      launch_h2b_1hop<1152>(src_v4, src_tok_stride_v4, row_vec4, layout,
                            rank, world_size, num_ctas, local_ctrl, pctrls,
                            pdsts, use_pdl, stream);
      break;
    case 2048:
      launch_h2b_1hop<2048>(src_v4, src_tok_stride_v4, row_vec4, layout,
                            rank, world_size, num_ctas, local_ctrl, pctrls,
                            pdsts, use_pdl, stream);
      break;
    case 2304:
      launch_h2b_1hop<2304>(src_v4, src_tok_stride_v4, row_vec4, layout,
                            rank, world_size, num_ctas, local_ctrl, pctrls,
                            pdsts, use_pdl, stream);
      break;
    default:
      launch_h2b_1hop<0>(src_v4, src_tok_stride_v4, row_vec4, layout,
                         rank, world_size, num_ctas, local_ctrl, pctrls,
                         pdsts, use_pdl, stream);
      break;
  }
}

void p2p_mla_batch_to_head_1hop_bf16(
    const torch::Tensor& src,
    int64_t H_local,
    int64_t D,
    const std::vector<int64_t>& shard_starts,
    int64_t rank,
    int64_t world_size,
    int64_t local_ctrl_ptr,
    const std::vector<int64_t>& peer_ctrl_ptrs,
    const std::vector<int64_t>& peer_dst_ptrs,
    int64_t dst_capacity_bytes,
    int64_t num_ctas,
    bool use_pdl) {
  TORCH_CHECK(world_size >= 2 && world_size <= MLA_A2A_MAX_PEERS,
              "world_size must be in [2, 8], got ", world_size);
  TORCH_CHECK(rank >= 0 && rank < world_size, "bad rank ", rank);
  if (num_ctas <= 0) num_ctas = MLA_A2A_DEFAULT_CTAS;
  TORCH_CHECK(num_ctas >= 1 && num_ctas <= MLA_A2A_MAX_CTAS,
              "num_ctas must be in [1, 64], got ", num_ctas);
  TORCH_CHECK(static_cast<int64_t>(shard_starts.size()) == world_size + 1,
              "shard_starts length mismatch");
  TORCH_CHECK(static_cast<int64_t>(peer_ctrl_ptrs.size()) == world_size &&
                  static_cast<int64_t>(peer_dst_ptrs.size()) == world_size,
              "peer ptr vector length mismatch");

  TORCH_CHECK(src.is_cuda() && src.scalar_type() == torch::kBFloat16 &&
                  src.is_contiguous(),
              "src must be contiguous CUDA bf16");
  TORCH_CHECK((H_local * D) % 8 == 0, "H_local * D must be multiple of 8");

  MlaA2aShardLayout layout{};
  for (int p = 0; p <= static_cast<int>(world_size); ++p) {
    layout.starts[p] = static_cast<int32_t>(shard_starts[p]);
    if (p > 0) {
      TORCH_CHECK(shard_starts[p] >= shard_starts[p - 1],
                  "shard_starts must be non-decreasing");
    }
  }
  TORCH_CHECK(shard_starts[0] == 0, "shard_starts[0] must be 0");
  const int64_t T = shard_starts[world_size];
  const int64_t T_r = shard_starts[rank + 1] - shard_starts[rank];
  TORCH_CHECK(src.numel() == T_r * world_size * H_local * D,
              "src numel mismatch");
  if (T_r > 0) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(src.data_ptr()) % 16 == 0,
                "src must be 16-byte aligned");
  }
  const int64_t need_bytes =
      T * H_local * D * static_cast<int64_t>(sizeof(uint16_t));
  TORCH_CHECK(need_bytes <= dst_capacity_bytes,
              "dst_capacity_bytes too small: need ", need_bytes,
              " got ", dst_capacity_bytes);

  MlaA2aPeerCtrls pctrls{};
  MlaA2aPeerBufs pdsts{};
  for (int p = 0; p < static_cast<int>(world_size); ++p) {
    TORCH_CHECK(peer_ctrl_ptrs[p] != 0 && peer_dst_ptrs[p] != 0,
                "peer ptrs must be non-zero");
    pctrls.peers[p] = reinterpret_cast<MlaA2aControl*>(peer_ctrl_ptrs[p]);
    pdsts.peers[p] = reinterpret_cast<uint8_t*>(peer_dst_ptrs[p]);
  }

  const at::cuda::CUDAGuard guard(src.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const auto* src_v4 = reinterpret_cast<const uint4*>(src.data_ptr());
  const int32_t row_vec4 = static_cast<int32_t>((H_local * D) / 8);
  auto* local_ctrl = reinterpret_cast<MlaA2aControl*>(local_ctrl_ptr);

  switch (row_vec4) {
    case 1024:
      launch_b2h_1hop<1024>(src_v4, row_vec4, layout,
                            rank, world_size, num_ctas, local_ctrl, pctrls,
                            pdsts, use_pdl, stream);
      break;
    case 1152:
      launch_b2h_1hop<1152>(src_v4, row_vec4, layout,
                            rank, world_size, num_ctas, local_ctrl, pctrls,
                            pdsts, use_pdl, stream);
      break;
    case 2048:
      launch_b2h_1hop<2048>(src_v4, row_vec4, layout,
                            rank, world_size, num_ctas, local_ctrl, pctrls,
                            pdsts, use_pdl, stream);
      break;
    case 2304:
      launch_b2h_1hop<2304>(src_v4, row_vec4, layout,
                            rank, world_size, num_ctas, local_ctrl, pctrls,
                            pdsts, use_pdl, stream);
      break;
    default:
      launch_b2h_1hop<0>(src_v4, row_vec4, layout,
                         rank, world_size, num_ctas, local_ctrl, pctrls,
                         pdsts, use_pdl, stream);
      break;
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("alloc_device", &alloc_device);
  m.def("alloc_ipc_tensor", &alloc_ipc_tensor);
  m.def("free_device", &free_device);
  m.def("export_region", &export_region);
  m.def("open_region", &open_region);
  m.def("can_access_peer", &can_access_peer);
  m.def("control_bytes", &control_bytes);
  m.def("num_slots", &num_slots);
  m.def("default_num_ctas", &default_num_ctas);
  m.def("p2p_mla_head_to_batch_1hop_bf16", &p2p_mla_head_to_batch_1hop_bf16,
        py::arg("src"), py::arg("shard_starts"),
        py::arg("rank"), py::arg("world_size"), py::arg("local_ctrl_ptr"),
        py::arg("peer_ctrl_ptrs"), py::arg("peer_dst_ptrs"),
        py::arg("dst_capacity_bytes"),
        py::arg("num_ctas") = MLA_A2A_DEFAULT_CTAS,
        py::arg("use_pdl") = true);
  m.def("p2p_mla_batch_to_head_1hop_bf16", &p2p_mla_batch_to_head_1hop_bf16,
        py::arg("src"), py::arg("H_local"), py::arg("D"),
        py::arg("shard_starts"), py::arg("rank"), py::arg("world_size"),
        py::arg("local_ctrl_ptr"), py::arg("peer_ctrl_ptrs"),
        py::arg("peer_dst_ptrs"), py::arg("dst_capacity_bytes"),
        py::arg("num_ctas") = MLA_A2A_DEFAULT_CTAS,
        py::arg("use_pdl") = true);
}
