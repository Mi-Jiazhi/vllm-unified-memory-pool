#include <torch/extension.h>
#include "ATen/cuda/CUDAContext.h"
#include <c10/cuda/CUDAGuard.h>
#include <limits>
#include <vector>

#define CHECK_DEVICE(x) TORCH_CHECK(x.device().type() == torch::kCUDA, #x " must be on CUDA")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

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
    TORCH_CHECK(row_head_offsets.scalar_type() == at::kInt,
                "row_head_offsets must have dtype int32");
    TORCH_CHECK(row_head_lengths.scalar_type() == at::kInt,
                "row_head_lengths must have dtype int32");
    TORCH_CHECK(retrieval_head_flags.scalar_type() == at::kInt,
                "retrieval_head_flags must have dtype int32");
    TORCH_CHECK(head_rank_table.scalar_type() == at::kInt,
                "head_rank_table must have dtype int32");
    TORCH_CHECK(remote_pages.scalar_type() == at::kChar ||
                    remote_pages.scalar_type() == at::kByte,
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
    "remote_single_query_attention",
    &remote_single_query_attention,
    "remote-only LServe attention over staged KV pages returning output and LSE");
}
