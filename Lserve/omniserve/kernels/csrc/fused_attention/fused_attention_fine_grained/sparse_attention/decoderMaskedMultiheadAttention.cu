// Inspired by TRT-LLM.
// Modified by Haotian Tang and Shang Yang.
// @article{lin2024qserve,
//   title={QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving},
//   author={Lin*, Yujun and Tang*, Haotian and Yang*, Shang and Zhang, Zhekai and Xiao, Guangxuan and Gan, Chuang and Han, Song},
//   journal={arXiv preprint arXiv:2405.04532},
//   year={2024}
// }
// @article{yang2025lserve,
//   title={LServe: Efficient Long-sequence LLM Serving with Unified Sparse Attention},
//   author={Yang*, Shang and Guo*, Junxian and Tang, Haotian and Hu, Qinghao and Xiao, Guangxuan and Tang, Jiaming and Lin, Yujun and Liu, Zhijian and Lu, Yao and Han, Song},
//   year={2025}
// }
/*
 * Copyright (c) 2020-2023, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
 
#include "decoderMaskedMultiheadAttention.h"
#include <assert.h>
#include <cuda_runtime.h>
#include <float.h>
#include <type_traits>
#include <torch/extension.h>
#include "ATen/cuda/CUDAContext.h"
#include <c10/cuda/CUDAGuard.h>
#include "decoderMaskedMultiheadAttentionTemplate.hpp"

namespace lserve_remote_attention {

constexpr int kThreads = 256;

template <typename T>
__device__ inline float scalar_to_float(T value);

template <>
__device__ inline float scalar_to_float<half>(half value) {
    return __half2float(value);
}

#ifdef ENABLE_BF16
template <>
__device__ inline float scalar_to_float<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}
#endif

template <typename T>
__device__ inline T float_to_scalar(float value);

template <>
__device__ inline half float_to_scalar<half>(float value) {
    return __float2half_rn(value);
}

#ifdef ENABLE_BF16
template <>
__device__ inline __nv_bfloat16 float_to_scalar<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}
#endif

__device__ inline float load_half_as_float(const unsigned char* ptr) {
    return __half2float(*reinterpret_cast<const half*>(ptr));
}

__device__ inline float load_int8_kv_value(const unsigned char* base,
                                           int data_idx,
                                           int scale_offset,
                                           int zero_offset,
                                           bool with_zeros) {
    const float scale = load_half_as_float(base + scale_offset);
    if (with_zeros) {
        const float zero = load_half_as_float(base + zero_offset);
        return scale * (static_cast<float>(base[data_idx]) - zero);
    }
    const int8_t* signed_base = reinterpret_cast<const int8_t*>(base);
    return scale * static_cast<float>(signed_base[data_idx]);
}

__device__ inline void reduce_max(float* smem) {
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        __syncthreads();
        if (threadIdx.x < stride) {
            smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + stride]);
        }
    }
    __syncthreads();
}

__device__ inline void reduce_sum(float* smem) {
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        __syncthreads();
        if (threadIdx.x < stride) {
            smem[threadIdx.x] += smem[threadIdx.x + stride];
        }
    }
    __syncthreads();
}

template <typename scalar_t>
__global__ void remote_attention_scores_kernel(
    const scalar_t* __restrict__ q,
    const unsigned char* __restrict__ remote_pages,
    const int* __restrict__ row_head_offsets,
    const int* __restrict__ row_head_lengths,
    const int* __restrict__ retrieval_head_flags,
    const int* __restrict__ head_rank_table,
    float* __restrict__ scores,
    float* __restrict__ lse,
    int batch_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int tokens_per_block,
    int page_stride,
    int kv_tensor_block_bytes,
    int minmax_stats_bytes,
    bool kv_cache_with_zeros,
    int max_remote_tokens) {
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    const int row_head = row * num_heads + head;
    const int token_count = row_head_lengths[row_head];
    const bool is_retrieval_head = retrieval_head_flags[head] != 0;
    const int kv_head = head_rank_table[head];
    const int row_page_start = row_head_offsets[row_head];
    const int size_per_token = num_kv_heads * head_dim;
    const int scale_region_offset = tokens_per_block * size_per_token;
    __shared__ float smem[kThreads];

    if (!is_retrieval_head || kv_head < 0 || kv_head >= num_kv_heads || token_count <= 0) {
        if (threadIdx.x == 0) {
            lse[head * batch_size + row] = -INFINITY;
        }
        return;
    }

    float local_max = -FLT_MAX;
    for (int token_idx = threadIdx.x; token_idx < token_count; token_idx += blockDim.x) {
        const int page_slot = row_page_start + token_idx / tokens_per_block;
        const int local_token = token_idx % tokens_per_block;
        const unsigned char* page = remote_pages + static_cast<int64_t>(page_slot) * page_stride;
        const unsigned char* k_base = page;
        float qk = 0.0f;
        for (int dim = 0; dim < head_dim; ++dim) {
            const int data_idx = kv_head * tokens_per_block * head_dim + local_token * head_dim + dim;
            const int scale_offset = scale_region_offset + 2 * (kv_head * tokens_per_block + local_token);
            const int zero_offset = scale_region_offset + 2 * (num_kv_heads * tokens_per_block + kv_head * tokens_per_block + local_token);
            const float kval = load_int8_kv_value(
                k_base, data_idx, scale_offset, zero_offset, kv_cache_with_zeros);
            const float qval = scalar_to_float(q[(row * num_heads + head) * head_dim + dim]);
            qk += qval * kval;
        }
        qk *= rsqrtf(static_cast<float>(head_dim));
        scores[(row * num_heads + head) * max_remote_tokens + token_idx] = qk;
        local_max = fmaxf(local_max, qk);
    }

    smem[threadIdx.x] = local_max;
    reduce_max(smem);
    const float row_max = smem[0];

    float local_sum = 0.0f;
    for (int token_idx = threadIdx.x; token_idx < token_count; token_idx += blockDim.x) {
        local_sum += __expf(scores[(row * num_heads + head) * max_remote_tokens + token_idx] - row_max);
    }
    smem[threadIdx.x] = local_sum;
    reduce_sum(smem);
    if (threadIdx.x == 0) {
        lse[head * batch_size + row] = row_max + logf(smem[0] + 1.0e-20f);
    }
}

template <typename scalar_t>
__global__ void remote_attention_output_kernel(
    const unsigned char* __restrict__ remote_pages,
    const int* __restrict__ row_head_offsets,
    const int* __restrict__ row_head_lengths,
    const int* __restrict__ retrieval_head_flags,
    const int* __restrict__ head_rank_table,
    const float* __restrict__ scores,
    const float* __restrict__ lse,
    scalar_t* __restrict__ out,
    int batch_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int tokens_per_block,
    int page_stride,
    int kv_tensor_block_bytes,
    int minmax_stats_bytes,
    bool kv_cache_with_zeros,
    int max_remote_tokens) {
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    const int row_head = row * num_heads + head;
    const int token_count = row_head_lengths[row_head];
    const bool is_retrieval_head = retrieval_head_flags[head] != 0;
    const int kv_head = head_rank_table[head];
    const int row_page_start = row_head_offsets[row_head];
    const int size_per_token = num_kv_heads * head_dim;
    const int scale_region_offset = tokens_per_block * size_per_token;
    const float row_lse = lse[head * batch_size + row];
    if (!is_retrieval_head || kv_head < 0 || kv_head >= num_kv_heads || token_count <= 0) {
        return;
    }

    for (int dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        float acc = 0.0f;
        for (int token_idx = 0; token_idx < token_count; ++token_idx) {
            const float weight = __expf(
                scores[(row * num_heads + head) * max_remote_tokens + token_idx] - row_lse);
            const int page_slot = row_page_start + token_idx / tokens_per_block;
            const int local_token = token_idx % tokens_per_block;
            const unsigned char* page = remote_pages + static_cast<int64_t>(page_slot) * page_stride;
            const unsigned char* v_base = page + kv_tensor_block_bytes + minmax_stats_bytes;
            const int data_idx = kv_head * tokens_per_block * head_dim + local_token * head_dim + dim;
            const int scale_offset = scale_region_offset + 2 * (kv_head * tokens_per_block + local_token);
            const int zero_offset = scale_region_offset + 2 * (num_kv_heads * tokens_per_block + kv_head * tokens_per_block + local_token);
            const float vval = load_int8_kv_value(
                v_base, data_idx, scale_offset, zero_offset, kv_cache_with_zeros);
            acc += weight * vval;
        }
        out[(row * num_heads + head) * head_dim + dim] = float_to_scalar<scalar_t>(acc);
    }
}

template <typename scalar_t>
void launch_remote_attention_typed(torch::Tensor q,
                                   torch::Tensor remote_pages,
                                   torch::Tensor row_head_offsets,
                                   torch::Tensor row_head_lengths,
                                   torch::Tensor retrieval_head_flags,
                                   torch::Tensor head_rank_table,
                                   torch::Tensor out,
                                   torch::Tensor lse,
                                   torch::Tensor scores,
                                   int num_kv_heads,
                                   int tokens_per_block,
                                   int kv_tensor_block_bytes,
                                   int minmax_stats_bytes,
                                   bool kv_cache_with_zeros) {
    const int batch_size = q.size(0);
    const int num_heads = q.size(1);
    const int head_dim = q.size(2);
    const int max_remote_tokens = scores.size(2);
    const int page_stride = remote_pages.size(1);
    dim3 grid(num_heads, batch_size);
    auto stream = at::cuda::getCurrentCUDAStream();
    remote_attention_scores_kernel<scalar_t><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const scalar_t*>(q.data_ptr()),
        reinterpret_cast<const unsigned char*>(remote_pages.data_ptr()),
        row_head_offsets.data_ptr<int>(),
        row_head_lengths.data_ptr<int>(),
        retrieval_head_flags.data_ptr<int>(),
        head_rank_table.data_ptr<int>(),
        scores.data_ptr<float>(),
        lse.data_ptr<float>(),
        batch_size,
        num_heads,
        num_kv_heads,
        head_dim,
        tokens_per_block,
        page_stride,
        kv_tensor_block_bytes,
        minmax_stats_bytes,
        kv_cache_with_zeros,
        max_remote_tokens);
    remote_attention_output_kernel<scalar_t><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const unsigned char*>(remote_pages.data_ptr()),
        row_head_offsets.data_ptr<int>(),
        row_head_lengths.data_ptr<int>(),
        retrieval_head_flags.data_ptr<int>(),
        head_rank_table.data_ptr<int>(),
        scores.data_ptr<float>(),
        lse.data_ptr<float>(),
        reinterpret_cast<scalar_t*>(out.data_ptr()),
        batch_size,
        num_heads,
        num_kv_heads,
        head_dim,
        tokens_per_block,
        page_stride,
        kv_tensor_block_bytes,
        minmax_stats_bytes,
        kv_cache_with_zeros,
        max_remote_tokens);
}

}  // namespace lserve_remote_attention

void launch_lserve_remote_attention(torch::Tensor q,
                                    torch::Tensor remote_pages,
                                    torch::Tensor row_head_offsets,
                                    torch::Tensor row_head_lengths,
                                    torch::Tensor retrieval_head_flags,
                                    torch::Tensor head_rank_table,
                                    torch::Tensor out,
                                    torch::Tensor lse,
                                    torch::Tensor scores,
                                    int num_kv_heads,
                                    int tokens_per_block,
                                    int kv_tensor_block_bytes,
                                    int minmax_stats_bytes,
                                    bool kv_cache_with_zeros) {
    at::cuda::CUDAGuard device_guard{q.device()};
    if (q.scalar_type() == at::ScalarType::Half) {
        lserve_remote_attention::launch_remote_attention_typed<half>(
            q, remote_pages, row_head_offsets, row_head_lengths, retrieval_head_flags,
            head_rank_table, out, lse, scores,
            num_kv_heads, tokens_per_block, kv_tensor_block_bytes,
            minmax_stats_bytes, kv_cache_with_zeros);
        return;
    }
#ifdef ENABLE_BF16
    if (q.scalar_type() == at::ScalarType::BFloat16) {
        lserve_remote_attention::launch_remote_attention_typed<__nv_bfloat16>(
            q, remote_pages, row_head_offsets, row_head_lengths, retrieval_head_flags,
            head_rank_table, out, lse, scores,
            num_kv_heads, tokens_per_block, kv_tensor_block_bytes,
            minmax_stats_bytes, kv_cache_with_zeros);
        return;
    }
#endif
    TORCH_CHECK(false, "remote_single_query_attention supports fp16/bf16 q only");
}

namespace mmha
{
////////////////////////////////////////////////////////////////////////////////////////////////////


// Forward declaration of the kernel launcher to avoid including decoderMaskedMultiheadAttentionLaunch.h
template <typename T, int Dh>
inline size_t multi_block_grid_setup(const Multihead_attention_params<T>& params,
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
        cudaError_t res = cudaFuncSetAttribute(mmha::masked_multihead_attention_compute<T, T_cache, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, Dh,  \
                                                   DYNAMIC_THDS_PER_BLOCK, DO_MULTI_BLOCK, INT4KV, KV_WITH_ZEROS, SMEM_PRELOAD>,              \
            cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem_sz);                                             \
    }                                                                                                                  \
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&available_blocks,                                                   \
        mmha::masked_multihead_attention_compute<T, T_cache, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, Dh, DYNAMIC_THDS_PER_BLOCK,      \
            DO_MULTI_BLOCK, INT4KV, KV_WITH_ZEROS, SMEM_PRELOAD>,                                                      \
        DYNAMIC_THDS_PER_BLOCK, dynamic_smem_sz);

           
#define MMHA_KERNEL(DYNAMIC_THDS_PER_BLOCK)                                                                            \
    std::size_t const dynamic_smem_sz{                                                                                 \
        mmha::smem_size_in_bytes<T, Dh, DO_MULTI_BLOCK>(params, DYNAMIC_THDS_PER_BLOCK)};                              \
    /* Set 46KB threshold here because we have to take static/driver shared memory into consideration. */              \
    if (dynamic_smem_sz >= 46 * 1024)                                                                                  \
    {                                                                                                                  \
        cudaError_t res = cudaFuncSetAttribute(                                                                        \
            mmha::masked_multihead_attention_compute<T, T_cache, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, Dh, DYNAMIC_THDS_PER_BLOCK,  \
                 DO_MULTI_BLOCK, INT4KV, KV_WITH_ZEROS, SMEM_PRELOAD>,                                                 \
            cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem_sz);                                             \
    }                                                                                                                  \
    mmha::masked_multihead_attention_compute<T, T_cache, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, Dh, DYNAMIC_THDS_PER_BLOCK,          \
         DO_MULTI_BLOCK, INT4KV, KV_WITH_ZEROS, SMEM_PRELOAD>                                                          \
        <<<grid, DYNAMIC_THDS_PER_BLOCK, dynamic_smem_sz, stream>>>(params, retrieval_kv_buffer, streaming_kv_buffer);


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
    const KernelParamsType& params, const RetrievalKVCacheBuffer& retrieval_kv_buffer, const StreamingKVCacheBuffer& streaming_kv_buffer, const cudaStream_t& stream, int tlength)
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
            mmha::masked_multihead_attention_compute<T, T_cache, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, Dh, THDS_PER_BLOCK,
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
    const KernelParamsType& params, const RetrievalKVCacheBuffer& retrieval_kv_buffer, const StreamingKVCacheBuffer& streaming_kv_buffer, const cudaStream_t& stream, int tlength)
{
    if (params.int4_kv_cache)
    {
        if (params.kv_cache_with_zeros)
        {
            if (params.timestep < params.smem_preload_switch)
            {
                // Note: the 4bit kv_cache is still packed in int8_t.
                mmha_launch_kernel_ex<T, int8_t, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
                    DO_MULTI_BLOCK, true, true, true>(params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
            }
            else
            {
                // Note: the 4bit kv_cache is still packed in int8_t.
                mmha_launch_kernel_ex<T, int8_t, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
                    DO_MULTI_BLOCK, true, true, false>(params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
            }
        }
        else
        {
            if (params.timestep < params.smem_preload_switch)
            {
                // Note: the 4bit kv_cache is still packed in int8_t.
                mmha_launch_kernel_ex<T, int8_t, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
                    DO_MULTI_BLOCK, true, false, true>(params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
            }
            else
            {
                // Note: the 4bit kv_cache is still packed in int8_t.
                mmha_launch_kernel_ex<T, int8_t, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
                    DO_MULTI_BLOCK, true, false, false>(params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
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
    const KernelParamsType& params, const RetrievalKVCacheBuffer& retrieval_kv_buffer, const StreamingKVCacheBuffer& streaming_kv_buffer, const cudaStream_t& stream, int tlength)
{
    if (params.int8_kv_cache)
    {
        if (params.kv_cache_with_zeros)
        {
            mmha_launch_kernel_ex<T, int8_t, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
                DO_MULTI_BLOCK, false, true, false>(params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
        }
        else
        {
            mmha_launch_kernel_ex<T, int8_t, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
                DO_MULTI_BLOCK, false, false, false>(params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
        }
    }
#ifdef ENABLE_FP8
    else if (params.fp8_kv_cache)
    {
        mmha_launch_kernel_ex<T, __nv_fp8_e4m3, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK,
            DO_MULTI_BLOCK, false, false, false>(params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
    }
#endif // ENABLE_FP8
    else
    {
        mmha_launch_kernel_ex<T, T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, THDS_PER_BLOCK, DO_MULTI_BLOCK, false, false, false>(
            params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
    }
}

template <typename T, typename RetrievalKVCacheBuffer, typename StreamingKVCacheBuffer, typename KernelParamsType, int Dh>
void mmha_launch_kernel_dispatch(
    const KernelParamsType& params, const RetrievalKVCacheBuffer& retrieval_kv_buffer, const StreamingKVCacheBuffer& streaming_kv_buffer, const cudaStream_t& stream)
{
    int const tlength = params.timestep;
    bool int4_kv_cache = params.int4_kv_cache;
    if (int4_kv_cache)
    {
        if (!params.multi_block_mode)
        {
            mmha_launch_kernel_dispatch_4bits_kv_cache<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, 256, false>(
                params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
        }
        else
        {
            // if (params.multi_block_mode)
            {
                mmha_launch_kernel_dispatch_4bits_kv_cache<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, 256, true>(
                    params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
            }
            // else
            // {
            //     mmha_launch_kernel_dispatch_4bits_kv_cache<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, 256, false>(
            //         params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
            // }
        }
    }
    else    // int8_kv_cache
    {
        if (!params.multi_block_mode)
        {
            mmha_launch_kernel_dispatch_8bits_kv_cache<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, 256, false>(
                params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
        }
        else
        {
            // if (params.multi_block_mode)
            {
                mmha_launch_kernel_dispatch_8bits_kv_cache<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, 256, true>(
                    params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
            }
            // else
            // {
            //     mmha_launch_kernel_dispatch_8bits_kv_cache<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh, 256, false>(
            //         params, retrieval_kv_buffer, streaming_kv_buffer, stream, tlength);
            // }
        }
    }
}

template <typename T, typename RetrievalKVCacheBuffer, typename StreamingKVCacheBuffer, typename KernelParamsType, int Dh>
void mmha_launch_kernel(
    const KernelParamsType& params, const RetrievalKVCacheBuffer& retrieval_kv_buffer, const StreamingKVCacheBuffer& streaming_kv_buffer, const cudaStream_t& stream)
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
    mmha_launch_kernel_dispatch<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KernelParamsType, Dh>(params, retrieval_kv_buffer, streaming_kv_buffer, stream);
}

} // namespace mmha

namespace
{

#define MMHA_LAUNCH_KERNEL(Dh)                                                                                         \
    mmha::mmha_launch_kernel<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KERNEL_PARAMS_TYPE, Dh>(params, retrieval_kv_buffer, streaming_kv_buffer, stream);               \
    break;

template <typename T, typename RetrievalKVCacheBuffer, typename StreamingKVCacheBuffer, typename KERNEL_PARAMS_TYPE>
void multihead_attention_(
    const KERNEL_PARAMS_TYPE& params, const RetrievalKVCacheBuffer& retrieval_kv_buffer, const StreamingKVCacheBuffer& streaming_kv_buffer,const cudaStream_t& stream)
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
        mmha::mmha_launch_kernel<T, RetrievalKVCacheBuffer, StreamingKVCacheBuffer, KERNEL_PARAMS_TYPE, 128>(params, retrieval_kv_buffer, streaming_kv_buffer, stream);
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
    void masked_multihead_attention(const Multihead_attention_params<T>& params,                       \
        const KVBlockArray<false> &retrieval_kv_buffer, const KVBlockArray<true> &streaming_kv_buffer, \
        const cudaStream_t& stream)                                                                    \
    {                                                                                                                  \
        multihead_attention_<T, KVBlockArray<false>, KVBlockArray<true>, Multihead_attention_params<T>>(         \
            params, retrieval_kv_buffer, streaming_kv_buffer, stream);                                                 \
    }                                                                                                                  \
    // void masked_multihead_attention(const Multihead_attention_params<T>& params,                      \
    //     const KVLinearBuffer& kv_cache_buffer, const cudaStream_t& stream)                                             \
    // {                                                                                                                  \
    //     multihead_attention_<T, KVLinearBuffer, Multihead_attention_params<T>>(                       \
    //         params, kv_cache_buffer, stream);                                                                          \
    // }
//INSTANTIATE_MMHA_NORMAL_AND_PAGED(float, true)
// INSTANTIATE_MMHA_NORMAL_AND_PAGED(float)
//INSTANTIATE_MMHA_NORMAL_AND_PAGED(uint16_t, true)
INSTANTIATE_MMHA_NORMAL_AND_PAGED(uint16_t)
#undef INSTANTIATE_MMHA_NORMAL_AND_PAGED

////////////////////////////////////////////////////////////////////////////////////////////////////

