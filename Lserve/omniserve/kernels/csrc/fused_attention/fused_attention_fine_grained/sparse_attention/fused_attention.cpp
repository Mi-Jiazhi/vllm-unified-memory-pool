// Adapted from NVIDIA/FasterTransformer and FlashAttention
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
#include <limits>
#include <map>
#include <utility>
#include <vector>

#include "../../common/input_metadata_helper.h"
#include "../../common/kvCacheUtils.h"
#include "../fine_grained_common/update_kv_cache.h"
#include "fused_attention.h"
#include "decoderMaskedMultiheadAttention.h"

#define CHECK_DEVICE(x) TORCH_CHECK(x.device().type() == torch::kCUDA, #x " must be on CUDA")
#define CHECK_SHAPE(x, ...) TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

#define DISPATCH_FLOAT_AND_HALF_AND_BF16(TYPE, NAME, ...)                  \
  if (TYPE == at::ScalarType::Half) {                                      \
    using scalar_t = at::Half;                                             \
    __VA_ARGS__();                                                         \
  } else {                                                                 \
    AT_ERROR(#NAME, " not implemented for type '", toString(TYPE), "'"); \
  }


// template<typename T>
// void masked_multihead_attention(const Masked_multihead_attention_params<T>& params, const KVLinearBuffer& kv_cache_buffer,
//                                 const cudaStream_t& stream);

// template<typename T>
// void cross_multihead_attention(const tensorrt_llm::kernels::Masked_multihead_attention_params<T>& params, const tensorrt_llm::kernels::KVLinearBuffer& kv_cache_buffer,
//                                const cudaStream_t& stream);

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
                                    bool kv_cache_with_zeros);


template<typename T>
struct SATypeConverter {
    using Type = T;
};

template<>
struct SATypeConverter<at::Half> {
    using Type = uint16_t;
};

template<>
struct SATypeConverter<at::BFloat16> {
    using Type = __nv_bfloat16;
};

template <typename T>
void set_params(Masked_multihead_attention_params<T> &params,
                const size_t batch_size,
                const size_t nheads,
                const size_t nheads_kv,
                const size_t memory_max_seqlen,
                const size_t headdim,
                const int timestep,
                const int rotary_embedding_dim,
                const float rotary_base,
                const float rotary_embedding_scale,
                const RotaryScalingType rotary_embedding_scale_type,
                const bool neox_rotary_style,
                const int q_batch_stride,
                const int k_batch_stride,
                const int v_batch_stride,
                const int tokens_per_block,
                T *q_ptr,
                T *k_ptr,
                T *v_ptr,
                // half* k_scale_orig_quant,
                // half* v_scale_orig_quant,
                // T *k_cache_ptr,
                // T *v_cache_ptr,
                int *length_per_sample,
                bool int4_kv_cache,
                bool kv_cache_with_zeros,
                float *alibi_slopes_ptr,
                T *out_ptr,
                const int* retrieval_head_flags_ptr,
                const int* head_rank_table_ptr,
                const int* dynamic_sparse_page_idxes_ptr,
                const int num_retrieval_kv_heads,
                const int num_streaming_kv_heads,
                const int streaming_sink_token_num,
                const int streaming_local_token_num,
                const int num_dynamic_sparse_pages,
                const bool do_dynamic_sparse,
                // add by JXGuo: for multiblock
                int smem_preload_switch,
                int multiblock_switch,
                bool multi_block_mode,
                int max_seq_len_tile,
                T *partial_out,
                float *partial_sum,
                float *partial_max,
                int *block_counter,
                float *output_lse,
                bool include_current_token,
                bool disable_streaming_heads
                ) {
    // Reset the parameters
    // memset(&params, 0, sizeof(params));
    params.q = q_ptr;
    params.k = k_ptr;
    params.v = v_ptr;
    params.q_bias = nullptr;
    params.k_bias = nullptr;
    params.v_bias = nullptr;
    // params.k_cache = k_cache_ptr;
    // params.v_cache = v_cache_ptr;
    // params.linear_bias_slopes = alibi_slopes_ptr;
    params.out = out_ptr;
    params.cache_indir = nullptr;
    // Haotian: be very careful about qkv_batch_stride.
    // K/V can have a different batch stride from Q in GQA/MQA models.
    params.stride = q_batch_stride;
    params.q_stride = q_batch_stride;
    params.k_stride = k_batch_stride;
    params.v_stride = v_batch_stride;
    params.batch_size = batch_size;
    params.beam_width = 1;
    params.memory_max_len = memory_max_seqlen;
    params.num_heads = nheads;
    params.num_kv_heads = nheads_kv;
    params.hidden_size_per_head = headdim;
    params.rotary_embedding_dim = rotary_embedding_dim;
    params.rotary_embedding_base = rotary_base;
    params.rotary_embedding_scale = rotary_embedding_scale;
    params.rotary_embedding_scale_type = rotary_embedding_scale_type;
    // params.k_scale_quant_orig = k_scale_quant_orig;
    // params.v_scale_quant_orig = v_scale_quant_orig;
    // params.k_scale_orig_quant = k_scale_orig_quant;
    // params.v_scale_orig_quant = v_scale_orig_quant;
    // params.neox_rotary_style = neox_rotary_style;
    params.tokens_per_block = tokens_per_block;
    params.timestep = timestep;
    params.inv_sqrt_dh = 1.f / sqrt(float(headdim));
    // params.total_padding_tokens = nullptr;
    // params.masked_tokens = nullptr;
    // params.prefix_prompt_lengths = nullptr;
    // params.max_prefix_prompt_length = 0;
    params.relative_attention_bias = nullptr;
    params.relative_attention_bias_stride = 0;
    // params.cross_attention_out = nullptr;
    params.max_decoder_seq_len = 0;
    // params.is_return_cross_attentions = false;
    params.finished = nullptr;
    params.memory_length_per_sample = nullptr;
    params.length_per_sample = length_per_sample;
    params.int4_kv_cache = int4_kv_cache;
    params.kv_cache_with_zeros = kv_cache_with_zeros;
    params.retrieval_head_flags_ptr = retrieval_head_flags_ptr;
    params.head_rank_table_ptr = head_rank_table_ptr;
    params.dynamic_sparse_page_idxes_ptr = dynamic_sparse_page_idxes_ptr;
    params.num_retrieval_kv_heads = num_retrieval_kv_heads;
    params.num_streaming_kv_heads = num_streaming_kv_heads;
    params.streaming_sink_token_num = streaming_sink_token_num;
    params.streaming_local_token_num = streaming_local_token_num;
    params.num_dynamic_sparse_pages = num_dynamic_sparse_pages;
    params.do_dynamic_sparse = do_dynamic_sparse;
    // std::cout << params.batch_size << " " << params.memory_max_len << " " << params.num_heads << " " << params.hidden_size_per_head << " " << params.timestep << std::endl;
    // add by JXGuo: for multiblock
    params.smem_preload_switch = smem_preload_switch;
    params.multiblock_switch = multiblock_switch;
    params.multi_block_mode = multi_block_mode;
    params.max_seq_len_tile = max_seq_len_tile;
    params.partial_out = partial_out;
    params.partial_sum = partial_sum;
    params.partial_max = partial_max;
    params.block_counter = block_counter;
    params.output_lse = output_lse;
    params.include_current_token = include_current_token;
    params.disable_streaming_heads = disable_streaming_heads;
}


// output = fused_attention.single_query_attention(
//   query,
//   key,
//   value,
//   # block_tables
//   input_metadata.block_tables,
//   # params.lengths_per_sample
//   input_metadata.context_lens,
//   # params.memory_max_len,
//   input_metadata.max_context_len,
//   # block_size,
//   block_size,
//   # params.linear_bias_slopes
//   alibi_slopes,
//   # RoPE parameters below: we do not apply RoPE in this kernel.
//   0,
//   10000,
//   True,
// )

// Persistent multi-block scratch. The multi-block decode path used to allocate
// and zero four buffers on every call (partial_out/sum/max/block_counter). With
// phase-4 split attention that is two calls per layer, so 8 fill kernels and 8
// caching-allocator hits per layer per step -- decode is launch-bound, and that
// dominated the host time (~40us of a ~53us single_query_attention).
//
// The buffers are reused instead, and only zeroed when (re)allocated:
//   * partial_out/max/sum: every tile block unconditionally writes its own slot
//     (template hpp:3213-3224), and the reduction only reads oo/tidx < gridDim.z
//     (hpp:3262, 3294, 3332). Since oo = tidx / THREADS_PER_VALUE and
//     gridDim.z = seq_len_tile = floor(THREADS_PER_BLOCK / THREADS_PER_VALUE)
//     (decoderMaskedMultiheadAttention.cu:358), oo never exceeds gridDim.z - 1.
//     No slot is read before being written, so pre-zeroing is dead work.
//   * block_counter: must start at 0, but the kernel resets it itself at the end
//     of the reduction (hpp:3398-3400), so it is already 0 on entry after the
//     first launch. Only a fresh allocation needs the memset.
//
// Reuse is safe because every launch synchronizes through the reduction before
// its results are consumed, and both phase-4 calls (local, then remote) run in
// order on the same decode stream.
struct MultiBlockScratch {
    at::Tensor partial_out;
    at::Tensor partial_sum;
    at::Tensor partial_max;
    at::Tensor block_counter;
};

// Keyed by (device, dtype) so a mixed-dtype/multi-GPU process cannot alias.
static std::map<std::pair<int, int>, MultiBlockScratch>& multi_block_scratch_cache() {
    static std::map<std::pair<int, int>, MultiBlockScratch> cache;
    return cache;
}

// Returns scratch sized at least for (max_seq_len_tile, batch_size, nheads),
// growing (and zeroing) only when the current buffers are too small.
static MultiBlockScratch& get_multi_block_scratch(
    const torch::Tensor& q, int max_seq_len_tile, int batch_size, int nheads, int headdim) {
    const auto key = std::make_pair(
        static_cast<int>(q.get_device()), static_cast<int>(q.scalar_type()));
    MultiBlockScratch& s = multi_block_scratch_cache()[key];

    const int64_t out_elems =
        static_cast<int64_t>(max_seq_len_tile) * batch_size * nheads * headdim;
    const int64_t stats_elems =
        static_cast<int64_t>(batch_size) * nheads * max_seq_len_tile;
    const int64_t counter_elems = static_cast<int64_t>(batch_size) * nheads;

    if (!s.partial_out.defined() || s.partial_out.numel() < out_elems) {
        s.partial_out = torch::empty(
            {out_elems}, torch::TensorOptions().dtype(q.dtype()).device(q.device()));
    }
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
    if (!s.partial_sum.defined() || s.partial_sum.numel() < stats_elems) {
        s.partial_sum = torch::empty({stats_elems}, f32);
    }
    if (!s.partial_max.defined() || s.partial_max.numel() < stats_elems) {
        s.partial_max = torch::empty({stats_elems}, f32);
    }
    // Only the counter needs a defined initial value; the kernel keeps it at 0
    // afterwards, so this memset happens once per (device, dtype, grown size).
    if (!s.block_counter.defined() || s.block_counter.numel() < counter_elems) {
        s.block_counter = torch::zeros(
            {counter_elems}, torch::TensorOptions().dtype(torch::kInt32).device(q.device()));
    }
    return s;
}

torch::Tensor single_query_attention(const torch::Tensor q,
                                     const torch::Tensor k,
                                     const torch::Tensor v,
                                     c10::optional<torch::Tensor> _retrieval_kv_pointers, // B x 2 x M
                                     c10::optional<torch::Tensor> _streaming_kv_pointers, // B x 2 x M
                                     torch::Tensor retrieval_head_flags, // H
                                     torch::Tensor head_rank_table, // H
                                     c10::optional<torch::Tensor> dynamic_sparse_page_idxes_,      // B x N_head x dynamic_sparse_page_num
                                     c10::optional<const torch::Tensor> length_per_sample_,
                                     c10::optional<const torch::Tensor> alibi_slopes_,
                                    //  c10::optional<const torch::Tensor> k_scale_orig_quant,
                                    //  c10::optional<const torch::Tensor> v_scale_orig_quant,
                                     int memory_max_seqlen,
                                     int tokens_per_block,
                                     const int size_per_retrieval_token,   // default = hidden_size * sizeof(dtype)
                                     const int size_per_streaming_token,   // default = hidden_size * sizeof(dtype)
                                     const int sink_token_num, const int local_token_num,
                                     const int sink_block_num, const int local_block_num,
                                     const int num_retrieval_kv_heads,
                                     const int num_streaming_kv_heads,
                                     const int timestep,
                                     const int rotary_embedding_dim,
                                     const float rotary_base,
                                     const float rotary_embedding_scale,
                                     // neox_rotary_style = not interleaved
                                     const bool neox_rotary_style,
                                     const bool int4_kv_cache,
                                     const bool kv_cache_with_zeros,
                                     const int tokens_per_sub_chunk,
                                     const int hidden_dim_per_retrieval_token,
                                    //  const int dynamic_sparse_n_indicator_per_sub_chunk,
                                     const int multiblock_switch,
                                     const int64_t retrieval_base_k_ptr,
                                     const int64_t retrieval_base_v_ptr,
                                     const int retrieval_bytes_per_block_k,
                                     const int retrieval_bytes_per_block_v,
                                     const int64_t streaming_base_k_ptr,
                                     const int64_t streaming_base_v_ptr,
                                     const int streaming_bytes_per_block_k,
                                     const int streaming_bytes_per_block_v,
                                     c10::optional<torch::Tensor> output_lse_,
                                     const bool include_current_token,
                                     const bool disable_streaming_heads) {
    CHECK_DEVICE(q); CHECK_DEVICE(k); CHECK_DEVICE(v); //CHECK_DEVICE(kv_pointers);
    int batch_size = q.size(0);
    int nheads = q.size(1);
    int nheads_kv = k.size(1);
    int headdim = k.size(-1);

    // int max_blocks = kv_pointers.size(-1)
    // CHECK_SHAPE(q, batch_size, nheads, headdim);
    // CHECK_SHAPE(k, batch_size, nheads_kv, headdim);
    // CHECK_SHAPE(v, batch_size, nheads_kv, headdim);
    // CHECK_SHAPE(kv_pointers, batch_size, 2, max_blocks);
    // TORCH_CHECK(q.stride(2) == 1 && q.stride(1) == headdim);
    TORCH_CHECK(k.stride(2) == 1 && k.stride(1) == headdim);
    TORCH_CHECK(v.stride(2) == 1 && v.stride(1) == headdim);
    // TORCH_CHECK(q.stride(0) == k.stride(0) && q.stride(0) == v.stride(0));
    // CHECK_CONTIGUOUS(kv_pointers);
    // CHECK_CONTIGUOUS(k);
    if (length_per_sample_.has_value()) {
        auto length_per_sample = length_per_sample_.value();
        CHECK_DEVICE(length_per_sample);
        CHECK_SHAPE(length_per_sample, batch_size);
        CHECK_CONTIGUOUS(length_per_sample);
        TORCH_CHECK(length_per_sample.dtype() == torch::kInt32);
    }
    if (alibi_slopes_.has_value()) {
      auto alibi_slopes = alibi_slopes_.value();
      CHECK_DEVICE(alibi_slopes);
      CHECK_SHAPE(alibi_slopes, nheads);
      CHECK_CONTIGUOUS(alibi_slopes); 
      TORCH_CHECK(alibi_slopes.dtype() == torch::kFloat32);
    }
    if (output_lse_.has_value()) {
      auto output_lse = output_lse_.value();
      CHECK_DEVICE(output_lse);
      CHECK_SHAPE(output_lse, nheads, batch_size);
      CHECK_CONTIGUOUS(output_lse);
      TORCH_CHECK(output_lse.dtype() == torch::kFloat32);
    }
    
    auto num_dynamic_sparse_pages = dynamic_sparse_page_idxes_.has_value() ? dynamic_sparse_page_idxes_.value().size(-1) : 0;
    bool do_dynamic_sparse = dynamic_sparse_page_idxes_.has_value() && num_dynamic_sparse_pages > 0;
    if (dynamic_sparse_page_idxes_.has_value()) {
      auto dynamic_sparse_page_idxes = dynamic_sparse_page_idxes_.value();
      CHECK_DEVICE(dynamic_sparse_page_idxes);
      CHECK_SHAPE(dynamic_sparse_page_idxes, batch_size, nheads, num_dynamic_sparse_pages);
      CHECK_CONTIGUOUS(dynamic_sparse_page_idxes);
      TORCH_CHECK(dynamic_sparse_page_idxes.dtype() == torch::kInt32);
    }

    int retrieval_max_blocks_per_seq = 0;
    int streaming_max_blocks_per_seq = 0;
    if (_retrieval_kv_pointers.has_value()) {
      auto retrieval_kv_pointers = _retrieval_kv_pointers.value();
      retrieval_max_blocks_per_seq = retrieval_kv_pointers.size(-1);
      CHECK_DEVICE(retrieval_kv_pointers);
      CHECK_CONTIGUOUS(retrieval_kv_pointers);
    }

    if (_streaming_kv_pointers.has_value()) {
      auto streaming_kv_pointers = _streaming_kv_pointers.value();
      streaming_max_blocks_per_seq = streaming_kv_pointers.size(-1);
      CHECK_DEVICE(streaming_kv_pointers);
      CHECK_CONTIGUOUS(streaming_kv_pointers);
    }

    KVBlockArray<false> retrieval_kv_buffer(batch_size, retrieval_max_blocks_per_seq, tokens_per_block, size_per_retrieval_token, 0, 0, 0, 0, tokens_per_sub_chunk, hidden_dim_per_retrieval_token);
    KVBlockArray<true> streaming_kv_buffer(batch_size, streaming_max_blocks_per_seq, tokens_per_block, size_per_streaming_token, sink_token_num, local_token_num, sink_block_num, local_block_num, 0, 0);
    if (_retrieval_kv_pointers.has_value()) {
      auto table = _retrieval_kv_pointers.value();
      if (table.dim() == 2) {
        TORCH_CHECK(table.dtype() == torch::kInt32, "2D retrieval block table must have dtype int32");
        retrieval_kv_buffer.block_ids = table.data_ptr<int32_t>();
        retrieval_kv_buffer.base_k_ptr = retrieval_base_k_ptr;
        retrieval_kv_buffer.base_v_ptr = retrieval_base_v_ptr;
        retrieval_kv_buffer.bytes_per_block_k = retrieval_bytes_per_block_k;
        retrieval_kv_buffer.bytes_per_block_v = retrieval_bytes_per_block_v;
      } else {
        TORCH_CHECK(table.dtype() == torch::kInt64, "3D retrieval pointer table must have dtype int64");
        retrieval_kv_buffer.data = table.data_ptr<int64_t>();
      }
    }
    if (_streaming_kv_pointers.has_value()) {
      auto table = _streaming_kv_pointers.value();
      if (table.dim() == 2) {
        TORCH_CHECK(table.dtype() == torch::kInt32, "2D streaming block table must have dtype int32");
        streaming_kv_buffer.block_ids = table.data_ptr<int32_t>();
        streaming_kv_buffer.base_k_ptr = streaming_base_k_ptr;
        streaming_kv_buffer.base_v_ptr = streaming_base_v_ptr;
        streaming_kv_buffer.bytes_per_block_k = streaming_bytes_per_block_k;
        streaming_kv_buffer.bytes_per_block_v = streaming_bytes_per_block_v;
      } else {
        TORCH_CHECK(table.dtype() == torch::kInt64, "3D streaming pointer table must have dtype int64");
        streaming_kv_buffer.data = table.data_ptr<int64_t>();
      }
    }
     
    // Otherwise the kernel will be launched from cuda:0 device
    // Cast to char to avoid compiler warning about narrowing
    at::cuda::CUDAGuard device_guard{(char)q.get_device()};

    torch::Tensor out = disable_streaming_heads ? torch::zeros_like(q) : torch::empty_like(q);

    // Fix 14: When do_dynamic_sparse=true, disable SMEM_PRELOAD to satisfy the
    // alignment constraint: tokens_per_block % (K_LOOP_UNROLL * K_PER_ITER) == 0.
    // With SMEM_PRELOAD=true, K_LOOP_UNROLL=8, requiring tokens_per_block % 128 == 0,
    // but tokens_per_block=64 fails. With SMEM_PRELOAD=false, K_LOOP_UNROLL=4,
    // requiring tokens_per_block % 64 == 0, which 64 satisfies.
    // Setting smem_preload_switch=0 means timestep < 0 is always false,
    // so SMEM_PRELOAD=false for the dynamic sparse attention path.
    const int smem_preload_switch = do_dynamic_sparse ? 0 : 2048;
    bool multi_block_mode = false;
    int max_seq_len_tile = 1;
    RotaryScalingType rotary_embedding_scale_type;
    if (rotary_embedding_scale != 1.0f)
      rotary_embedding_scale_type = RotaryScalingType::kLINEAR;
    else
      rotary_embedding_scale_type = RotaryScalingType::kNONE;

    DISPATCH_FLOAT_AND_HALF_AND_BF16(q.scalar_type(), "single_query_attention", [&] {
        using DataType = typename SATypeConverter<scalar_t>::Type;

        DataType* partial_out = nullptr;
        float* partial_sum = nullptr;
        float* partial_max = nullptr;
        int* block_counter = nullptr;

        int _timestep_for_multi_block_switch = timestep;
        if (do_dynamic_sparse)
        {
          _timestep_for_multi_block_switch = (num_dynamic_sparse_pages - 1) * tokens_per_block + (timestep - 1) % tokens_per_block + 1;
        }

        if (_timestep_for_multi_block_switch >= multiblock_switch){
            multi_block_mode = true;
            // int max_shared_mem;
            // cudaDeviceGetAttribute(&max_shared_mem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
            max_seq_len_tile = 100;
            // Persistent scratch: no per-call allocation, no per-call zeroing.
            // See the MultiBlockScratch comment above for why skipping the fills
            // is safe.
            MultiBlockScratch& scratch = get_multi_block_scratch(
                q, max_seq_len_tile, batch_size, nheads, headdim);
            partial_out = reinterpret_cast<DataType*>(scratch.partial_out.data_ptr());
            partial_sum = reinterpret_cast<float*>(scratch.partial_sum.data_ptr());
            partial_max = reinterpret_cast<float*>(scratch.partial_max.data_ptr());
            block_counter = reinterpret_cast<int*>(scratch.block_counter.data_ptr());
        }

        Masked_multihead_attention_params<DataType> params;
        
        params.int8_kv_cache = true; 
        set_params(params, batch_size, nheads, nheads_kv, memory_max_seqlen, headdim, 
                   timestep, rotary_embedding_dim, rotary_base, rotary_embedding_scale, rotary_embedding_scale_type,
                   neox_rotary_style, q.stride(0), k.stride(0), v.stride(0),
                   tokens_per_block,
                   reinterpret_cast<DataType*>(q.data_ptr()),
                   reinterpret_cast<DataType*>(k.data_ptr()),
                   reinterpret_cast<DataType*>(v.data_ptr()),
                   length_per_sample_.has_value()
                       ? length_per_sample_.value().data_ptr<int>() : nullptr,
                   int4_kv_cache,
                   kv_cache_with_zeros,
                   alibi_slopes_.has_value() 
                       ? alibi_slopes_.value().data_ptr<float>(): nullptr,
                   reinterpret_cast<DataType*>(out.data_ptr()),
                   retrieval_head_flags.data_ptr<int>(),
                   head_rank_table.data_ptr<int>(),
                   dynamic_sparse_page_idxes_.has_value()
                       ? dynamic_sparse_page_idxes_.value().data_ptr<int>() : nullptr,
                   num_retrieval_kv_heads, num_streaming_kv_heads,
                   sink_token_num, local_token_num,
                   num_dynamic_sparse_pages, do_dynamic_sparse,
                   smem_preload_switch,
                   multiblock_switch,
                   multi_block_mode,
                   max_seq_len_tile,
                   partial_out,
                   partial_sum,
                   partial_max,
                   block_counter,
                   output_lse_.has_value()
                       ? output_lse_.value().data_ptr<float>() : nullptr,
                   include_current_token,
                   disable_streaming_heads
                   );
        auto stream = at::cuda::getCurrentCUDAStream();
        masked_multihead_attention(params, retrieval_kv_buffer, streaming_kv_buffer, stream);
    });
    // return torch::zeros_like(q);
    return out;
}

std::vector<torch::Tensor> remote_single_query_attention(
    const torch::Tensor q,
    const torch::Tensor remote_pages,
    const torch::Tensor row_head_offsets,
    const torch::Tensor row_head_lengths,
    const torch::Tensor retrieval_head_flags,
    const torch::Tensor head_rank_table,
    const int num_kv_heads,
    const int tokens_per_block,
    const int kv_tensor_block_bytes,
    const int minmax_stats_bytes,
    const bool int4_kv_cache,
    const bool kv_cache_with_zeros) {
    CHECK_DEVICE(q);
    CHECK_DEVICE(remote_pages);
    CHECK_DEVICE(row_head_offsets);
    CHECK_DEVICE(row_head_lengths);
    CHECK_DEVICE(retrieval_head_flags);
    CHECK_DEVICE(head_rank_table);
    CHECK_CONTIGUOUS(q);
    CHECK_CONTIGUOUS(remote_pages);
    CHECK_CONTIGUOUS(row_head_offsets);
    CHECK_CONTIGUOUS(row_head_lengths);
    CHECK_CONTIGUOUS(retrieval_head_flags);
    CHECK_CONTIGUOUS(head_rank_table);
    TORCH_CHECK(q.dim() == 3, "q must have shape [batch, num_heads, head_dim]");
    TORCH_CHECK(remote_pages.dim() == 2,
                "remote_pages must have shape [num_pages, page_bytes]");
    TORCH_CHECK(row_head_offsets.dim() == 1,
                "row_head_offsets must have shape [batch * num_heads + 1]");
    TORCH_CHECK(row_head_lengths.dim() == 1,
                "row_head_lengths must have shape [batch * num_heads]");
    TORCH_CHECK(retrieval_head_flags.dim() == 1,
                "retrieval_head_flags must have shape [num_heads]");
    TORCH_CHECK(head_rank_table.dim() == 1,
                "head_rank_table must have shape [num_heads]");
    TORCH_CHECK(row_head_offsets.dtype() == torch::kInt32,
                "row_head_offsets must have dtype int32");
    TORCH_CHECK(row_head_lengths.dtype() == torch::kInt32,
                "row_head_lengths must have dtype int32");
    TORCH_CHECK(retrieval_head_flags.dtype() == torch::kInt32,
                "retrieval_head_flags must have dtype int32");
    TORCH_CHECK(head_rank_table.dtype() == torch::kInt32,
                "head_rank_table must have dtype int32");
    TORCH_CHECK(remote_pages.dtype() == torch::kInt8 ||
                    remote_pages.dtype() == torch::kByte,
                "remote_pages must have dtype int8 or uint8");
    TORCH_CHECK(!int4_kv_cache,
                "remote_single_query_attention currently supports INT8 KV only");
    const int batch_size = q.size(0);
    const int num_heads = q.size(1);
    TORCH_CHECK(row_head_offsets.size(0) == batch_size * num_heads + 1,
                "row_head_offsets length must equal batch * num_heads + 1");
    TORCH_CHECK(row_head_lengths.size(0) == batch_size * num_heads,
                "row_head_lengths length must equal batch * num_heads");
    TORCH_CHECK(retrieval_head_flags.size(0) == num_heads,
                "retrieval_head_flags length must equal num_heads");
    TORCH_CHECK(head_rank_table.size(0) == num_heads,
                "head_rank_table length must equal num_heads");
    TORCH_CHECK(num_kv_heads > 0,
                "num_kv_heads must be positive");
    TORCH_CHECK(tokens_per_block > 0,
                "tokens_per_block must be positive");
    TORCH_CHECK(kv_tensor_block_bytes > 0,
                "kv_tensor_block_bytes must be positive");

    at::cuda::CUDAGuard device_guard{q.device()};
    torch::Tensor out = torch::zeros_like(q);
    auto lse_options = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
    torch::Tensor lse = torch::empty({num_heads, batch_size}, lse_options);
    lse.fill_(-std::numeric_limits<float>::infinity());
    const int max_remote_tokens = row_head_lengths.numel() == 0
        ? 0
        : row_head_lengths.max().item<int>();
    if (max_remote_tokens <= 0) {
        return {out, lse};
    }
    torch::Tensor scores = torch::empty(
        {batch_size, num_heads, max_remote_tokens}, lse_options);
    launch_lserve_remote_attention(
        q,
        remote_pages,
        row_head_offsets,
        row_head_lengths,
        retrieval_head_flags,
        head_rank_table,
        out,
        lse,
        scores,
        num_kv_heads,
        tokens_per_block,
        kv_tensor_block_bytes,
        minmax_stats_bytes,
        kv_cache_with_zeros);
    return {out, lse};
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
    "single_query_attention",
    &single_query_attention,
    "single query attention kernel from trtllm");
  m.def(
    "remote_single_query_attention",
    &remote_single_query_attention,
    "remote-only LServe attention over staged KV pages returning output and LSE");
  m.def(
    "apply_bias_rope_update_kv_cache",
    &apply_bias_rope_update_kv_cache,
    "(context stage) add bias, apply rope and update kv cache");
  m.def(
    "compute_padding_offsets",
    &compute_padding_offsets,
    "compute padding offsets");
}
