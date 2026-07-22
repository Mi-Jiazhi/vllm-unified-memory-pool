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
#include <torch/extension.h>
#include "ATen/cuda/CUDAContext.h"
#include <c10/cuda/CUDAGuard.h>

#include "applyBiasRopeUpdateKVCache.h"

INSTANTIATE_ADDFUSEDQKVBIAS_TRANSPOSE(half, KVBlockArray<false>, KVBlockArray<true>, true);
INSTANTIATE_ADDFUSEDQKVBIAS_TRANSPOSE(half, KVBlockArray<false>, KVBlockArray<true>, false);
// INSTANTIATE_ADDFUSEDQKVBIAS_TRANSPOSE(half, KVBlockArray, KVBlockArray, true);
// INSTANTIATE_ADDFUSEDQKVBIAS_TRANSPOSE(half, KVBlockArray, KVBlockArray, false);
// INSTANTIATE_ADDFUSEDQKVBIAS_TRANSPOSE(half, KVLinearBuffer, KVLinearBuffer, true);
// INSTANTIATE_ADDFUSEDQKVBIAS_TRANSPOSE(half, KVLinearBuffer, KVLinearBuffer, false);

void apply_bias_rope_update_kv_cache(const torch::Tensor qkv,
                                     torch::Tensor kv_scale_orig_quant,
                                     torch::Tensor query_seq_lens,
                                     c10::optional<torch::Tensor> kv_seq_lens,
                                     torch::Tensor padding_offset,
                                    //  c10::optional<torch::Tensor> kv_pointers, // B x 2 x M
                                     c10::optional<torch::Tensor> retrieval_kv_pointers, // B x 2 x M
                                     c10::optional<torch::Tensor> streaming_kv_pointers, // B x 2 x M
                                     torch::Tensor retrieval_head_flags, // H
                                     torch::Tensor head_rank_table, // H
                                     // virtual sequence length (after padding)
                                     const int head_num,
                                     const int kv_head_num,
                                     const int seq_len,          // max seq len
                                     const int tokens_per_block, // default=64
                                    //  const int size_per_token,   // default = hidden_size * sizeof(dtype)
                                     const int size_per_retrieval_token,   // default = hidden_size * sizeof(dtype)
                                     const int size_per_streaming_token,   // default = hidden_size * sizeof(dtype)
                                     const int sink_token_num, const int local_token_num,
                                     const int sink_block_num, const int local_block_num,
                                     const int num_retrieval_kv_heads,
                                     const int num_streaming_kv_heads,
                                     const int rotary_embedding_dim,
                                     const float rotary_embedding_base,
                                     const float rotary_embedding_scale,
                                     const int rotary_embedding_max_positions,
                                     // neox_rotary_style = not interleaved
                                     const bool neox_rotary_style,
                                     const bool int4_kv_cache,
                                     const bool kv_cache_with_zeros,
                                     const int64_t retrieval_base_k_ptr = 0,
                                     const int64_t retrieval_base_v_ptr = 0,
                                     const int retrieval_bytes_per_block_k = 0,
                                     const int retrieval_bytes_per_block_v = 0,
                                     const int64_t streaming_base_k_ptr = 0,
                                     const int64_t streaming_base_v_ptr = 0,
                                     const int streaming_bytes_per_block_k = 0,
                                     const int streaming_bytes_per_block_v = 0
                                     )
{
    half *q_ptr = nullptr;
    half *qkv_ptr = reinterpret_cast<half *>(qkv.data_ptr<at::Half>());
    int *query_seq_lens_ptr = query_seq_lens.data_ptr<int>();
    int *kv_seq_lens_ptr = kv_seq_lens.has_value()
        ? kv_seq_lens.value().data_ptr<int>()
        : query_seq_lens_ptr;
    int *padding_offset_ptr = padding_offset.data_ptr<int>();
    half *qkv_bias_ptr = nullptr;
    float *kv_scale_orig_quant_ptr = kv_scale_orig_quant.data_ptr<float>();
    int batch_size = query_seq_lens.size(0);
    int retrieval_max_blocks_per_seq = retrieval_kv_pointers.has_value() ? retrieval_kv_pointers.value().size(-1) : 0;
    int streaming_max_blocks_per_seq = streaming_kv_pointers.has_value() ? streaming_kv_pointers.value().size(-1) : 0;
    KVBlockArray<false> retrievalkvTable(batch_size, retrieval_max_blocks_per_seq, tokens_per_block, size_per_retrieval_token, 0, 0, 0, 0, 0, 0);
    KVBlockArray<true> streamingkvTable(batch_size, streaming_max_blocks_per_seq, tokens_per_block, size_per_streaming_token, sink_token_num, local_token_num, sink_block_num, local_block_num, 0, 0);

    if (retrieval_kv_pointers.has_value()) {
        auto table = retrieval_kv_pointers.value();
        if (table.dim() == 2) {
            TORCH_CHECK(table.dtype() == torch::kInt32, "2D retrieval block table must have dtype int32");
            retrievalkvTable.block_ids = table.data_ptr<int32_t>();
            retrievalkvTable.base_k_ptr = retrieval_base_k_ptr;
            retrievalkvTable.base_v_ptr = retrieval_base_v_ptr;
            retrievalkvTable.bytes_per_block_k = retrieval_bytes_per_block_k;
            retrievalkvTable.bytes_per_block_v = retrieval_bytes_per_block_v;
        } else {
            TORCH_CHECK(table.dtype() == torch::kInt64, "3D retrieval pointer table must have dtype int64");
            retrievalkvTable.data = table.data_ptr<int64_t>();
        }
    }
    if (streaming_kv_pointers.has_value()) {
        auto table = streaming_kv_pointers.value();
        if (table.dim() == 2) {
            TORCH_CHECK(table.dtype() == torch::kInt32, "2D streaming block table must have dtype int32");
            streamingkvTable.block_ids = table.data_ptr<int32_t>();
            streamingkvTable.base_k_ptr = streaming_base_k_ptr;
            streamingkvTable.base_v_ptr = streaming_base_v_ptr;
            streamingkvTable.bytes_per_block_k = streaming_bytes_per_block_k;
            streamingkvTable.bytes_per_block_v = streaming_bytes_per_block_v;
        } else {
            TORCH_CHECK(table.dtype() == torch::kInt64, "3D streaming pointer table must have dtype int64");
            streamingkvTable.data = table.data_ptr<int64_t>();
        }
    }

    int *retrieval_head_flags_ptr = retrieval_head_flags.data_ptr<int>();
    int *head_rank_table_ptr = head_rank_table.data_ptr<int>();

    // NOTE: cyclic_kv_cache_len should not be 0.
    int cyclic_kv_cache_len = rotary_embedding_max_positions;
    int sink_token_len = 0;
    int token_num = qkv.size(0);
    // fix this
    int size_per_head = rotary_embedding_dim;
    RotaryScalingType rotary_scale_type = RotaryScalingType::kLINEAR;
    // float rotary_embedding_scale = 1.0f;
    PositionEmbeddingType position_embedding_type = PositionEmbeddingType::kROPE_GPT_NEOX;
    int *medusa_position_offsets_ptr = nullptr;
    bool position_shift_enabled = false;
    float *scale_ptr = nullptr;
    int int8_mode = 1;
    KvCacheDataType cache_type;
    if (int4_kv_cache) {
        if (kv_cache_with_zeros)
        {
            cache_type = KvCacheDataType::ZINT4;
        }
        else
        {
            cache_type = KvCacheDataType::INT4;
        }
    }
    else {
        if (kv_cache_with_zeros)
        {
            cache_type = KvCacheDataType::ZINT8;
        }
        else
        {
            cache_type = KvCacheDataType::INT8;
        }
    }
    int beam_width = 1;
    bool enable_paged_kv_fmha = true;
    // TODO: grid_block_cache for different devices??
    int2 grid_block_cache = make_int2(96, 1024);
    auto stream = at::cuda::getCurrentCUDAStream();
    invokeApplyBiasRopeUpdateKVCache<half, KVBlockArray<false>, KVBlockArray<true>, false>(
        qkv_ptr, q_ptr, retrievalkvTable, streamingkvTable, retrieval_head_flags_ptr, head_rank_table_ptr, 
        qkv_bias_ptr, kv_scale_orig_quant_ptr, query_seq_lens_ptr, kv_seq_lens_ptr,
        padding_offset_ptr, batch_size, seq_len, cyclic_kv_cache_len,
        sink_token_len, token_num, head_num, kv_head_num, num_retrieval_kv_heads, num_streaming_kv_heads,
        size_per_head, rotary_embedding_dim, rotary_embedding_base,
        rotary_scale_type, rotary_embedding_scale, rotary_embedding_max_positions,
        position_embedding_type, medusa_position_offsets_ptr, position_shift_enabled,
        scale_ptr, int8_mode, cache_type,
        enable_paged_kv_fmha, beam_width, grid_block_cache, stream);

    // void invokeApplyBiasRopeUpdateKVCache<T, KVCacheBuffer, IS_GENERATE>(T * QKV, T * Q,
    //     KVCacheBuffer & kvTable, const T* qkv_bias, const int* seq_lens, const int* kv_seq_lens,
    //     const int* padding_offset, const int batch_size, const int seq_len, const int cyclic_kv_cache_len,
    //     const int sink_token_len, const int token_num, const int head_num, const int kv_head_num,
    //     const int size_per_head, const int rotary_embedding_dim, const float rotary_embedding_base,
    //     const RotaryScalingType rotary_scale_type, const float rotary_embedding_scale,
    //     const int rotary_embedding_max_positions, const PositionEmbeddingType position_embedding_type,
    //     const int* medusa_position_offsets, const bool position_shift_enabled, const float* scale,
    //     const int int8_mode, const KvCacheDataType cache_type, const float* kvScaleOrigQuant,
    //     const bool enable_paged_kv_fmha, const int beam_width, int2& grid_block_cache, cudaStream_t stream);
}
