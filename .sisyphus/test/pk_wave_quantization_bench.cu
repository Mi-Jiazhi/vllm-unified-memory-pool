#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <stdexcept>

#define CHECK_CUDA(call)                                                     \
  do {                                                                       \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
      throw std::runtime_error(cudaGetErrorString(err));                     \
    }                                                                        \
  } while (0)

namespace {

__device__ __forceinline__ uint32_t lcg_step(uint32_t x) {
  return x * 1664525u + 1013904223u;
}

__global__ void pk_resident_kernel(
    const int32_t* __restrict__ stop,
    int64_t* __restrict__ heartbeat,
    int spin_iters) {
  extern __shared__ uint8_t smem[];
  const int tid = threadIdx.x;
  uint32_t state = static_cast<uint32_t>((blockIdx.x + 1) * 977u + tid);

  if (tid < 256) {
    smem[tid] = static_cast<uint8_t>(state);
  }
  __syncthreads();

  uint64_t local = 0;
  while (atomicAdd(const_cast<int32_t*>(stop), 0) == 0) {
    #pragma unroll 4
    for (int i = 0; i < spin_iters; ++i) {
      state = lcg_step(state ^ smem[(tid + i) & 255]);
      local += static_cast<uint64_t>(state & 0xffu);
    }
    if (tid == 0) {
      heartbeat[blockIdx.x] = static_cast<int64_t>(local);
    }
    __nanosleep(64);
  }
}

__global__ void wave_target_kernel_no_cub(
    int64_t* __restrict__ out,
    int iters) {
  extern __shared__ uint8_t smem[];
  __shared__ uint64_t partial[384];
  const int tid = threadIdx.x;
  const int block = blockIdx.x;
  uint32_t state = static_cast<uint32_t>((block + 1) * 1315423911u + tid);

  for (int offset = tid; offset < 4096; offset += blockDim.x) {
    smem[offset] = static_cast<uint8_t>(state + offset);
  }
  __syncthreads();

  uint64_t acc = 0;
  for (int i = 0; i < iters; ++i) {
    state = lcg_step(state + static_cast<uint32_t>(i));
    state ^= static_cast<uint32_t>(smem[(tid + i) & 4095]);
    acc += static_cast<uint64_t>(state);
  }

  partial[tid] = acc;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      partial[tid] += partial[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out[block] = static_cast<int64_t>(partial[0]);
  }
}

void configure_dynamic_smem(const void* kernel, int smem_bytes) {
  CHECK_CUDA(cudaFuncSetAttribute(
      kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      smem_bytes));
  CHECK_CUDA(cudaFuncSetAttribute(
      kernel,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared));
}

}  // namespace

int get_sm_count(int device) {
  int sm_count = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(
      &sm_count,
      cudaDevAttrMultiProcessorCount,
      device));
  return sm_count;
}

int get_max_optin_shared_memory(int device) {
  int bytes = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(
      &bytes,
      cudaDevAttrMaxSharedMemoryPerBlockOptin,
      device));
  return bytes;
}

void launch_pk(
    torch::Tensor stop,
    torch::Tensor heartbeat,
    int blocks,
    int threads,
    int smem_bytes,
    int spin_iters) {
  TORCH_CHECK(stop.is_cuda(), "stop must be a CUDA tensor");
  TORCH_CHECK(heartbeat.is_cuda(), "heartbeat must be a CUDA tensor");
  TORCH_CHECK(stop.scalar_type() == torch::kInt32, "stop must be int32");
  TORCH_CHECK(heartbeat.scalar_type() == torch::kInt64, "heartbeat must be int64");
  TORCH_CHECK(threads > 0, "threads must be positive");
  TORCH_CHECK(blocks > 0, "blocks must be positive");
  configure_dynamic_smem(reinterpret_cast<const void*>(pk_resident_kernel), smem_bytes);
  auto stream = at::cuda::getCurrentCUDAStream(stop.device().index());
  pk_resident_kernel<<<blocks, threads, smem_bytes, stream>>>(
      stop.data_ptr<int32_t>(),
      heartbeat.data_ptr<int64_t>(),
      spin_iters);
  CHECK_CUDA(cudaGetLastError());
}

void launch_target(
    torch::Tensor out,
    int blocks,
    int threads,
    int smem_bytes,
    int iters) {
  TORCH_CHECK(out.is_cuda(), "out must be a CUDA tensor");
  TORCH_CHECK(out.scalar_type() == torch::kInt64, "out must be int64");
  TORCH_CHECK(threads == 384, "this benchmark expects threads == 384");
  TORCH_CHECK(blocks > 0, "blocks must be positive");
  TORCH_CHECK(out.numel() >= blocks, "out tensor is smaller than blocks");
  configure_dynamic_smem(
      reinterpret_cast<const void*>(wave_target_kernel_no_cub),
      smem_bytes);
  auto stream = at::cuda::getCurrentCUDAStream(out.device().index());
  wave_target_kernel_no_cub<<<blocks, threads, smem_bytes, stream>>>(
      out.data_ptr<int64_t>(),
      iters);
  CHECK_CUDA(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("get_sm_count", &get_sm_count);
  m.def("get_max_optin_shared_memory", &get_max_optin_shared_memory);
  m.def("launch_pk", &launch_pk);
  m.def("launch_target", &launch_target);
}
