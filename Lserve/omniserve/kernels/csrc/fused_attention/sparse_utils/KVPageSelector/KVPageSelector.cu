
#include "KVPageSelector.h"
#include <assert.h>
#include <cuda_runtime.h>
#include <float.h>
#include <type_traits>
#include <torch/extension.h>
#include "ATen/cuda/CUDAContext.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "KVPageSelectorTemplate.hpp"

namespace {

__global__ void build_selector_stats_pointer_table_kernel(
    const int64_t* __restrict__ max_logical_pages,
    const int64_t* __restrict__ stats_base_ptrs,
    const int64_t* __restrict__ stats_pages,
    const bool* __restrict__ valid_req_rows,
    int64_t stats_bytes,
    int64_t num_rows,
    int64_t num_table_pages,
    int64_t* __restrict__ output) {
  int64_t linear_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = num_rows * num_table_pages;
  if (linear_idx >= total) {
    return;
  }

  const int64_t row = linear_idx / num_table_pages;
  const int64_t page = linear_idx - row * num_table_pages;
  const int64_t base_ptr = stats_base_ptrs[row];
  const bool valid = valid_req_rows[row]
      && base_ptr != 0
      && page < max_logical_pages[row]
      && page < stats_pages[row];
  output[linear_idx] = valid ? base_ptr + page * stats_bytes : 0;
}

}  // namespace

torch::Tensor build_selector_stats_pointer_table(
    const torch::Tensor max_logical_pages,
    const torch::Tensor stats_base_ptrs,
    const torch::Tensor stats_pages,
    const torch::Tensor valid_req_rows,
    const int64_t stats_bytes,
    const int64_t num_table_pages) {
  TORCH_CHECK(max_logical_pages.is_cuda(), "max_logical_pages must be on CUDA");
  TORCH_CHECK(stats_base_ptrs.is_cuda(), "stats_base_ptrs must be on CUDA");
  TORCH_CHECK(stats_pages.is_cuda(), "stats_pages must be on CUDA");
  TORCH_CHECK(valid_req_rows.is_cuda(), "valid_req_rows must be on CUDA");
  TORCH_CHECK(max_logical_pages.is_contiguous(), "max_logical_pages must be contiguous");
  TORCH_CHECK(stats_base_ptrs.is_contiguous(), "stats_base_ptrs must be contiguous");
  TORCH_CHECK(stats_pages.is_contiguous(), "stats_pages must be contiguous");
  TORCH_CHECK(valid_req_rows.is_contiguous(), "valid_req_rows must be contiguous");
  TORCH_CHECK(max_logical_pages.dtype() == torch::kInt64, "max_logical_pages must be int64");
  TORCH_CHECK(stats_base_ptrs.dtype() == torch::kInt64, "stats_base_ptrs must be int64");
  TORCH_CHECK(stats_pages.dtype() == torch::kInt64, "stats_pages must be int64");
  TORCH_CHECK(valid_req_rows.dtype() == torch::kBool, "valid_req_rows must be bool");
  TORCH_CHECK(max_logical_pages.dim() == 1, "max_logical_pages must be 1D");
  const int64_t num_rows = max_logical_pages.size(0);
  TORCH_CHECK(stats_base_ptrs.sizes() == max_logical_pages.sizes(), "stats_base_ptrs shape mismatch");
  TORCH_CHECK(stats_pages.sizes() == max_logical_pages.sizes(), "stats_pages shape mismatch");
  TORCH_CHECK(valid_req_rows.sizes() == max_logical_pages.sizes(), "valid_req_rows shape mismatch");
  TORCH_CHECK(stats_bytes > 0, "stats_bytes must be positive");
  TORCH_CHECK(num_table_pages >= 0, "num_table_pages must be non-negative");

  c10::cuda::CUDAGuard device_guard(max_logical_pages.device());
  auto output = torch::empty({num_rows, num_table_pages}, max_logical_pages.options());
  const int64_t total = num_rows * num_table_pages;
  if (total == 0) {
    return output;
  }

  constexpr int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  build_selector_stats_pointer_table_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      max_logical_pages.data_ptr<int64_t>(),
      stats_base_ptrs.data_ptr<int64_t>(),
      stats_pages.data_ptr<int64_t>(),
      valid_req_rows.data_ptr<bool>(),
      stats_bytes,
      num_rows,
      num_table_pages,
      output.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
          
namespace mmha
{
////////////////////////////////////////////////////////////////////////////////////////////////////


// Forward declaration of the kernel launcher to avoid including decoderMaskedMultiheadAttentionLaunch.h
template <typename T, int Dh>
inline size_t multi_block_grid_setup(const Multihead_attention_page_selector_params<T>& params,
    int threads_per_block, int tlength, bool do_multi_block)
{
    if (!do_multi_block)
    {
        return 1;
    }

    auto constexpr threads_per_value = mmha::threads_per_value<T>(mmha::dh_max(Dh));

    // Make sure: seq_len_tile * threads_per_value <= threads_per_block (for multi_block_mode)
    params.seq_len_tile = std::floor(threads_per_block / threads_per_value);

    assert(params.seq_len_tile <= params.max_seq_len_tile);

    int _tlength = tlength;
    if (params.dynamic_sparse_page_idxes_ptr != nullptr){
        _tlength = ((params.num_dynamic_sparse_pages - 1) * params.tokens_per_block + (tlength - 1) % params.tokens_per_block + 1);
    }
    params.timesteps_per_block = mmha::divUp(mmha::divUp(_tlength, params.seq_len_tile), params.tokens_per_block) * params.tokens_per_block ;     // This is the physical timesteps per block.

    params.timesteps_per_block_logic = mmha::divUp(tlength, params.seq_len_tile); // This is the logical timesteps per block.

    // printf("multi_block_grid_setup: tlength: %d, _tlength: %d, timesteps_per_block: %d\n", tlength, _tlength, params.timesteps_per_block); 

#ifndef ENABLE_MULTI_BLOCK_OPTION
    do_multi_block = false;
#endif

    // Return the sequence length tile if using multi block modes.
    return params.seq_len_tile;
}


#define MMHA_LAUNCH_CHECK(DYNAMIC_THDS_PER_BLOCK)                                                                      \
    std::size_t const dynamic_smem_sz{                                                                                 \
        mmha::smem_size_in_bytes<T, Dh, DO_MULTI_BLOCK>(params, DYNAMIC_THDS_PER_BLOCK)};                              \
    /* Set 46KB threshold here because we have to take static/driver shared memory into consideration. */              \
    if (dynamic_smem_sz >= 46 * 1024)                                                                                  \
    {                                                                                                                  \
        cudaError_t res = cudaFuncSetAttribute(mmha::masked_multihead_attention_page_selector_compute<T, T_cache, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, Dh,  \
                                                   DYNAMIC_THDS_PER_BLOCK, DO_MULTI_BLOCK, INT4KV, KV_WITH_ZEROS, SMEM_PRELOAD>,              \
            cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem_sz);                                             \
    }                                                                                                                  \
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&available_blocks,                                                   \
        mmha::masked_multihead_attention_page_selector_compute<T, T_cache, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, Dh, DYNAMIC_THDS_PER_BLOCK,      \
            DO_MULTI_BLOCK, INT4KV, KV_WITH_ZEROS, SMEM_PRELOAD>,                                                      \
        DYNAMIC_THDS_PER_BLOCK, dynamic_smem_sz);

           
#define MMHA_KERNEL(DYNAMIC_THDS_PER_BLOCK)                                                                            \
    std::size_t const dynamic_smem_sz{                                                                                 \
        mmha::smem_size_in_bytes<T, Dh, DO_MULTI_BLOCK>(params, DYNAMIC_THDS_PER_BLOCK)};                              \
    /* Set 46KB threshold here because we have to take static/driver shared memory into consideration. */              \
    if (dynamic_smem_sz >= 46 * 1024)                                                                                  \
    {                                                                                                                  \
        cudaError_t res = cudaFuncSetAttribute(                                                                        \
            mmha::masked_multihead_attention_page_selector_compute<T, T_cache, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, Dh, DYNAMIC_THDS_PER_BLOCK,  \
                 DO_MULTI_BLOCK, INT4KV, KV_WITH_ZEROS, SMEM_PRELOAD>,                                                 \
            cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem_sz);                                             \
    }                                                                                                                  \
    mmha::masked_multihead_attention_page_selector_compute<T, T_cache, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, Dh, DYNAMIC_THDS_PER_BLOCK,          \
         DO_MULTI_BLOCK, INT4KV, KV_WITH_ZEROS, SMEM_PRELOAD>                                                          \
        <<<grid, DYNAMIC_THDS_PER_BLOCK, dynamic_smem_sz>>>(params, retrieval_kv_buffer, streaming_kv_buffer);


// if resources are not enough to launch 512 threads per block, we will fallback to 256.
#define MMHA_LAUNCH_512_BLOCKSIZE()                                                                                    \
    int available_blocks = -1;                                                                                         \
    MMHA_LAUNCH_CHECK(512);                                                                                            \
    if (available_blocks <= 0)                                                                                         \
    {                                                                                                                  \
        MMHA_KERNEL(256);                                                                                              \
    }                                                                                                                  \
    else                                                                                                               \
    {                                                                                                                  \
        MMHA_KERNEL(512);                                                                                              \
    }

// if resources are not enough to launch 1024 threads per block, we will fallback to 512.
#define MMHA_LAUNCH_1024_BLOCKSIZE()                                                                                   \
    int available_blocks = -1;                                                                                         \
    MMHA_LAUNCH_CHECK(1024);                                                                                           \
    if (available_blocks <= 0)                                                                                         \
    {                                                                                                                  \
        MMHA_LAUNCH_512_BLOCKSIZE();                                                                                   \
    }                                                                                                                  \
    else                                                                                                               \
    {                                                                                                                  \
        MMHA_KERNEL(1024);                                                                                             \
    }

////////////////////////////////////////////////////////////////////////////////////////////////////
                  
template <typename T, typename T_cache, typename RetrievalKVCacheBuffer, typename StreamingKVCacheBuffer, typename KernelParamsType, int Dh, int THDS_PER_BLOCK,
    bool DO_MULTI_BLOCK, bool INT4KV, bool KV_WITH_ZEROS, bool SMEM_PRELOAD>
void mmha_launch_kernel_ex(
    const KernelParamsType& params, const RetrievalKVCacheBuffer& retrieval_kv_buffer, const StreamingKVCacheBuffer& streaming_kv_buffer, int tlength)
{
    std::size_t const seq_len_tile{mmha::multi_block_grid_setup<T, Dh>(
        params, THDS_PER_BLOCK, tlength, DO_MULTI_BLOCK)};
    dim3 grid{static_cast<unsigned>(params.num_heads), static_cast<unsigned>(params.batch_size),
        static_cast<unsigned>(seq_len_tile)};
    if (DO_MULTI_BLOCK)
    {
        MMHA_KERNEL(THDS_PER_BLOCK);
    }
    else
    {
        const int kernel_total_blocks = params.batch_size * params.num_heads;
        // Don't tune the block size if batchxhead is large enough.
        // The max number of warps we can launch per SM is 32 limited by registers.
        if (kernel_total_blocks >= params.multi_processor_count * 4)
        {
            int max_shared_mem;
            cudaDeviceGetAttribute(&max_shared_mem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
            MMHA_KERNEL(THDS_PER_BLOCK);
            return;
        }
        // Tune block size based on batchxhead to increase occupancy.
        int num_blocks_per_sm = -1;
        // Set 0 dynamic shared memory size as we need the number of available blocks limited by registers.
        // Dynamic shared memory is fixed for different block size.
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&num_blocks_per_sm,
            mmha::masked_multihead_attention_page_selector_compute<T, T_cache, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, Dh, THDS_PER_BLOCK,
                DO_MULTI_BLOCK, INT4KV, KV_WITH_ZEROS, SMEM_PRELOAD>,
            THDS_PER_BLOCK, 0);
        int block_size_factor = min(
            mmha::divUp(params.multi_processor_count * num_blocks_per_sm, kernel_total_blocks), num_blocks_per_sm);
        // Max block size is 1024.
        const int dynamic_block_size = min(THDS_PER_BLOCK * block_size_factor, 1024);

        // Make sure number of threads per block is power of 2.
        if (dynamic_block_size <= 256)
        {
            MMHA_KERNEL(256);
        }
        else if (dynamic_block_size <= 512)
        {
            // Check if the kernel with new block size can be launched in terms of resources.
            MMHA_LAUNCH_512_BLOCKSIZE();
        }
        else if (dynamic_block_size <= 1024)
        {
            // Check if the kernel with new block size can be launched in terms of resources.
            MMHA_LAUNCH_1024_BLOCKSIZE();
        }
    }
}

template <typename T, typename RetrievalKVCacheBuffer, typename StreamingKVCacheBuffer, typename KernelParamsType, int Dh, int THDS_PER_BLOCK,
    bool DO_MULTI_BLOCK>
void mmha_launch_kernel_dispatch_4bits_kv_cache(
    const KernelParamsType& params, const RetrievalKVCacheBuffer& retrieval_kv_buffer, const StreamingKVCacheBuffer& streaming_kv_buffer, int tlength)
{
    if (params.int4_kv_cache)
    {
        if (params.kv_cache_with_zeros)
        {
            // if (params.timestep < params.smem_preload_switch)
            // {
            //     // Note: the 4bit kv_cache is still packed in int8_t.
            //     mmha_launch_kernel_ex<T, int8_t, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
            //         DO_MULTI_BLOCK, true, true, true>(params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
            // }
            // else
            {   
                // NOTE (Shang): No need to preload the smem for the page_selector.
                // Note: the 4bit kv_cache is still packed in int8_t.
                mmha_launch_kernel_ex<T, int8_t, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
                    DO_MULTI_BLOCK, true, true, false>(params, retrieval_kv_buffer, streaming_kv_buffer, tlength);
            }
        }
        else
        {
            // if (params.timestep < params.smem_preload_switch)
            // {
            //     // Note: the 4bit kv_cache is still packed in int8_t.
            //     mmha_launch_kernel_ex<T, int8_t, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
            //         DO_MULTI_BLOCK, true, false, true>(params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
            // }
            // else
            {
                // NOTE (Shang): No need to preload the smem for the page_selector.
                // Note: the 4bit kv_cache is still packed in int8_t.
                mmha_launch_kernel_ex<T, int8_t, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
                    DO_MULTI_BLOCK, true, false, false>(params, retrieval_kv_buffer, streaming_kv_buffer, tlength);
            }

        }
    }
    else
    {
        // this should never happen
        // mmha_launch_kernel_ex<T, T, KVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK, DO_MULTI_BLOCK, true>(
        //     params, kv_cache_buffer, stream, tlength);
    }
}

template <typename T, typename RetrievalKVCacheBuffer, typename StreamingKVCacheBuffer, typename KernelParamsType, int Dh, int THDS_PER_BLOCK,
    bool DO_MULTI_BLOCK>
void mmha_launch_kernel_dispatch_8bits_kv_cache(
    const KernelParamsType& params, const RetrievalKVCacheBuffer& retrieval_kv_buffer, const StreamingKVCacheBuffer& streaming_kv_buffer, int tlength)
{
    if (params.int8_kv_cache)       // True
    {
        if (params.kv_cache_with_zeros)
        {
            mmha_launch_kernel_ex<T, int8_t, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
                DO_MULTI_BLOCK, false, true, false>(params, retrieval_kv_buffer, streaming_kv_buffer, tlength);
        }
        else
        {
            mmha_launch_kernel_ex<T, int8_t, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
                DO_MULTI_BLOCK, false, false, false>(params, retrieval_kv_buffer, streaming_kv_buffer, tlength);
        }
    }
    else
    {
        mmha_launch_kernel_ex<T, T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK, DO_MULTI_BLOCK, false, false, false>(
            params, retrieval_kv_buffer, streaming_kv_buffer, tlength);
    }
}

template <typename T, typename RetrievalKVCacheBuffer, typename StreamingKVCacheBuffer, typename KernelParamsType, int Dh>
void mmha_launch_kernel_dispatch(
    const KernelParamsType& params, const RetrievalKVCacheBuffer& retrieval_kv_buffer, const StreamingKVCacheBuffer& streaming_kv_buffer)
{
    int const tlength = params.timestep;
    bool int4_kv_cache = params.int4_kv_cache;
    if (int4_kv_cache)
    {
        if (!params.multi_block_mode)
        {
            mmha_launch_kernel_dispatch_4bits_kv_cache<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, 256, false>(
                params, retrieval_kv_buffer, streaming_kv_buffer, tlength);
        }
        else
        {
            mmha_launch_kernel_dispatch_4bits_kv_cache<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, 256, true>(
                params, retrieval_kv_buffer, streaming_kv_buffer, tlength);
        }
    }
    else    // int8_kv_cache
    {
        if (!params.multi_block_mode)
        {
            mmha_launch_kernel_dispatch_8bits_kv_cache<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, 256, false>(
                params, retrieval_kv_buffer, streaming_kv_buffer, tlength);
        }
        else
        {
            // if (params.multi_block_mode)
            {
                mmha_launch_kernel_dispatch_8bits_kv_cache<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, 256, true>(
                    params, retrieval_kv_buffer, streaming_kv_buffer, tlength);
            }
        }
    }
}

template <typename T, typename RetrievalKVCacheBuffer, typename StreamingKVCacheBuffer, typename KernelParamsType, int Dh>
void mmha_launch_kernel(
    const KernelParamsType& params, const RetrievalKVCacheBuffer& retrieval_kv_buffer, const StreamingKVCacheBuffer& streaming_kv_buffer)
{
    // assert((params.rotary_embedding_dim != 0)
    //     == (params.position_embedding_type == PositionEmbeddingType::kROPE_GPT_NEOX
    //         || params.position_embedding_type == PositionEmbeddingType::kROPE_GPTJ));
    // if (params.beam_width == 1)
    // {
    //     mmha_launch_kernel_dispatch<T, KVCacheBuffer, KernelParamsType, Dh, false>(params, kv_cache_buffer, stream);
    // }
    // else
    // {
    //     mmha_launch_kernel_dispatch<T, KVCacheBuffer, KernelParamsType, Dh, true>(params, kv_cache_buffer, stream);
    // }
    mmha_launch_kernel_dispatch<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh>(params, retrieval_kv_buffer, streaming_kv_buffer);
}

} // namespace mmha

namespace
{

#define MMHA_LAUNCH_KERNEL(Dh)                                                                                         \
    mmha::mmha_launch_kernel<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KERNEL_PARAMS_TYPE, Dh>(params, retrieval_kv_buffer, streaming_kv_buffer);               \
    break;

template <typename T, typename RetrievalKVCacheBuffer, typename StreamingKVCacheBuffer, typename KERNEL_PARAMS_TYPE>
void multihead_attention_page_selector_(
    const KERNEL_PARAMS_TYPE& params, const RetrievalKVCacheBuffer& retrieval_kv_buffer, const StreamingKVCacheBuffer& streaming_kv_buffer)
{
    switch (params.hidden_size_per_head)
    {
    // case 32: mmha::mmha_launch_kernel<T, KVCacheBuffer, KERNEL_PARAMS_TYPE, 32>(params, kv_cache_buffer, stream); break;
    // case 48: mmha::mmha_launch_kernel<T, KVCacheBuffer, KERNEL_PARAMS_TYPE, 48>(params, kv_cache_buffer, stream); break;
    // case 64: mmha::mmha_launch_kernel<T, KVCacheBuffer, KERNEL_PARAMS_TYPE, 64>(params, kv_cache_buffer, stream); break;
    // case 80: mmha::mmha_launch_kernel<T, KVCacheBuffer, KERNEL_PARAMS_TYPE, 80>(params, kv_cache_buffer, stream); break;
    // case 96: mmha::mmha_launch_kernel<T, KVCacheBuffer, KERNEL_PARAMS_TYPE, 96>(params, kv_cache_buffer, stream); break;
    // case 112:
    //     mmha::mmha_launch_kernel<T, KVCacheBuffer, KERNEL_PARAMS_TYPE, 112>(params, kv_cache_buffer, stream);
    //     break;
    case 128:
        mmha::mmha_launch_kernel<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KERNEL_PARAMS_TYPE, 128>(params, retrieval_kv_buffer, streaming_kv_buffer);
        break;
    // case 144:
    //     mmha::mmha_launch_kernel<T, KVCacheBuffer, KERNEL_PARAMS_TYPE, 144>(params, kv_cache_buffer, stream);
    //     break;
    // case 160:
    //     mmha::mmha_launch_kernel<T, KVCacheBuffer, KERNEL_PARAMS_TYPE, 160>(params, kv_cache_buffer, stream);
    //     break;
    // case 192:
    //     mmha::mmha_launch_kernel<T, KVCacheBuffer, KERNEL_PARAMS_TYPE, 192>(params, kv_cache_buffer, stream);
    //     break;
    // case 224:
    //     mmha::mmha_launch_kernel<T, KVCacheBuffer, KERNEL_PARAMS_TYPE, 224>(params, kv_cache_buffer, stream);
    //     break;
    // case 256:
    //     mmha::mmha_launch_kernel<T, KVCacheBuffer, KERNEL_PARAMS_TYPE, 256>(params, kv_cache_buffer, stream);
    //     break;
    default: assert(false);
    }
}

#undef MMHA_LAUNCH_KERNEL

} // namespace

////////////////////////////////////////////////////////////////////////////////////////////////////

#define INSTANTIATE_MMHA_NORMAL_AND_PAGED(T)                                                           \
    void masked_multihead_attention_page_selector(const Multihead_attention_page_selector_params<T>& params,                       \
        const KVBlockArray<false> &retrieval_kv_buffer, const KVBlockArray<true> &streaming_kv_buffer \
        )                                                                    \
    {                                                                                                                  \
        multihead_attention_page_selector_<T, KVBlockArray<false>, KVBlockArray<true>, Multihead_attention_page_selector_params<T>>(         \
            params, retrieval_kv_buffer, streaming_kv_buffer);                                                 \
    }                                                                                                                  \

INSTANTIATE_MMHA_NORMAL_AND_PAGED(uint16_t)
#undef INSTANTIATE_MMHA_NORMAL_AND_PAGED

////////////////////////////////////////////////////////////////////////////////////////////////////

