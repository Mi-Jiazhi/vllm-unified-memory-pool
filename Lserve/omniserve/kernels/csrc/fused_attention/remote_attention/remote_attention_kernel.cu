#include <torch/extension.h>
#include "ATen/cuda/CUDAContext.h"
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>

#ifdef ENABLE_BF16
#include <cuda_bf16.h>
#endif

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
