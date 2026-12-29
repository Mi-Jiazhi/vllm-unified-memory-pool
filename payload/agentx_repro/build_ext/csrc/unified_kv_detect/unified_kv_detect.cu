/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * unified_kv_detect.cu — fused split-attention detect/compact/resolve kernel.
 *
 * One launch per layer per decode step replaces the Triton detect kernel plus
 * the host-side padded-replay preprocessing. The kernel absorbs the padding
 * handling that the Python path used to do with torch.cat/clone:
 *
 *   - rows beyond the actual token count are masked by is_valid, so stale
 *     indexer rows never reach the block-table gather (no sentinel fill);
 *   - token_to_req may be actual-sized: the row's load is masked by
 *     row_valid, so padding rows never read it out of bounds.
 *
 * Semantics mirror split_triton_kernels._detect_compact_global_kernel
 * element-for-element: UNSELECTED sentinels, stable left-compaction of local
 * entries, and global-slot resolution block * page_block + offset.
 */

#include <cuda_runtime.h>
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>

#include <cstdint>

namespace py = pybind11;

namespace {

constexpr int32_t UKV_UNSELECTED = -1;
constexpr int kThreads = 128;
constexpr int kMaxColsPerThread = 8;

// One block per token row. Each thread owns a contiguous chunk of columns so
// the stable left-compaction reduces to a block scan over per-thread counts.
__global__ void __launch_bounds__(kThreads) ukv_detect_compact_global_kernel(
    const int32_t* __restrict__ topk, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_req,
    const uint8_t* __restrict__ is_valid, int32_t* __restrict__ page_out,
    int32_t* __restrict__ local_out, int32_t* __restrict__ remote_out,
    uint8_t* __restrict__ mask_out, int32_t* __restrict__ global_out,
    int32_t* __restrict__ len_out, int width, int max_pages,
    int64_t block_table_stride, int64_t topk_stride, int page_block) {
  const int row = blockIdx.x;
  const bool row_valid = is_valid[row] != 0;
  // Padding rows must not read token_to_req: it is actual-sized.
  const int32_t req = row_valid ? token_to_req[row] : 0;

  const int cols_per_thread = (width + kThreads - 1) / kThreads;
  const int col_begin = threadIdx.x * cols_per_thread;
  const int col_end = min(col_begin + cols_per_thread, width);

  // Per-thread items, in column order. Fully unrolled so both arrays stay in
  // registers.
  int32_t slots[kMaxColsPerThread];
  uint8_t keep[kMaxColsPerThread];
  int32_t count = 0;

  const int64_t row_base = static_cast<int64_t>(row) * topk_stride;
  const int64_t bt_row = static_cast<int64_t>(req) * block_table_stride;
#pragma unroll
  for (int i = 0; i < kMaxColsPerThread; ++i) {
    keep[i] = 0;
    slots[i] = UKV_UNSELECTED;
    const int c = col_begin + i;
    if (i >= cols_per_thread || c >= col_end) {
      continue;
    }
    const int32_t t = topk[row_base + c];
    const bool valid = row_valid && (t >= 0);
    const int32_t page = valid ? t / page_block : UKV_UNSELECTED;
    const int32_t clamped = min(max(page, 0), max_pages - 1);
    const int32_t block = valid ? block_table[bt_row + clamped] : 0;
    const bool remote = valid && (block < 0);

    page_out[row_base + c] = page;
    local_out[row_base + c] = (valid && !remote) ? page : UKV_UNSELECTED;
    remote_out[row_base + c] = remote ? page : UKV_UNSELECTED;
    mask_out[row_base + c] = remote ? 1 : 0;

    // x = remote ? UNSELECTED : t; resolve = x >= 0.
    if (valid && !remote) {
      keep[i] = 1;
      slots[i] = block * page_block + (t % page_block);
      ++count;
    }
  }

  // Block scan over per-thread keep counts.
  __shared__ int32_t s_counts[kThreads];
  __shared__ int32_t s_total;
  s_counts[threadIdx.x] = count;
  __syncthreads();
  if (threadIdx.x == 0) {
    int32_t sum = 0;
    for (int t = 0; t < kThreads; ++t) {
      sum += s_counts[t];
    }
    s_total = sum;
  }
  int32_t base = 0;
  for (int t = 0; t < threadIdx.x; ++t) {
    base += s_counts[t];
  }

  // Fill the tail with the sentinel, then scatter the compacted prefix.
  for (int c = col_begin; c < col_end; ++c) {
    global_out[row_base + c] = UKV_UNSELECTED;
  }
  __syncthreads();
  const int32_t total = s_total;
  int32_t pos = base;
#pragma unroll
  for (int i = 0; i < kMaxColsPerThread; ++i) {
    if (keep[i]) {
      global_out[row_base + pos] = slots[i];
      ++pos;
    }
  }
  if (threadIdx.x == 0) {
    len_out[row] = row_valid ? total : 0;
  }
}

void ukv_detect_compact_global(
    const torch::Tensor& topk, const torch::Tensor& block_table,
    const torch::Tensor& token_to_req, const torch::Tensor& is_valid,
    const torch::Tensor& page_out, const torch::Tensor& local_out,
    const torch::Tensor& remote_out, const torch::Tensor& mask_out,
    const torch::Tensor& global_out, const torch::Tensor& len_out,
    int64_t page_block) {
  TORCH_CHECK(topk.is_cuda() && topk.is_contiguous() &&
                  topk.scalar_type() == torch::kInt32 && topk.dim() == 2,
              "topk must be a contiguous CUDA int32 [tokens, width] tensor");
  TORCH_CHECK(block_table.is_cuda() && block_table.is_contiguous() &&
                  block_table.scalar_type() == torch::kInt32 &&
                  block_table.dim() == 2,
              "block_table must be a contiguous CUDA int32 [reqs, pages] "
              "tensor");
  TORCH_CHECK(token_to_req.is_cuda() && token_to_req.is_contiguous() &&
                  token_to_req.scalar_type() == torch::kInt32,
              "token_to_req must be a contiguous CUDA int32 tensor");
  TORCH_CHECK(is_valid.is_cuda() && is_valid.is_contiguous(),
              "is_valid must be a contiguous CUDA tensor");
  TORCH_CHECK(page_block > 0, "page_block must be positive");

  const int num_tokens = static_cast<int>(topk.size(0));
  const int width = static_cast<int>(topk.size(1));
  TORCH_CHECK(is_valid.numel() >= num_tokens,
              "is_valid must cover every token row (padding included)");
  TORCH_CHECK(width <= kThreads * 8,
              "width ", width, " exceeds the kernel's per-row maximum ",
              kThreads * 8);
  for (const auto& out : {page_out, local_out, remote_out, global_out}) {
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() &&
                    out.scalar_type() == torch::kInt32 &&
                    out.dim() == 2 && out.size(0) >= num_tokens &&
                    out.size(1) >= width,
                "int32 outputs must be CUDA [tokens, width] workspaces");
  }
  TORCH_CHECK(mask_out.is_cuda() && mask_out.is_contiguous() &&
                  mask_out.scalar_type() == torch::kUInt8 &&
                  mask_out.dim() == 2 && mask_out.size(0) >= num_tokens &&
                  mask_out.size(1) >= width,
              "mask_out must be a CUDA uint8 [tokens, width] workspace");
  TORCH_CHECK(len_out.is_cuda() && len_out.is_contiguous() &&
                  len_out.scalar_type() == torch::kInt32 &&
                  len_out.numel() >= num_tokens,
              "len_out must be a CUDA int32 [tokens] workspace");
  if (num_tokens == 0) {
    return;
  }

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  ukv_detect_compact_global_kernel<<<num_tokens, kThreads, 0, stream>>>(
      topk.const_data_ptr<int32_t>(), block_table.const_data_ptr<int32_t>(),
      token_to_req.const_data_ptr<int32_t>(),
      reinterpret_cast<const uint8_t*>(is_valid.const_data_ptr()),
      page_out.data_ptr<int32_t>(), local_out.data_ptr<int32_t>(),
      remote_out.data_ptr<int32_t>(), mask_out.data_ptr<uint8_t>(),
      global_out.data_ptr<int32_t>(), len_out.data_ptr<int32_t>(), width,
      static_cast<int>(block_table.size(1)), block_table.stride(0),
      topk.stride(0), static_cast<int>(page_block));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "detect kernel launch failed");
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Unified KV split-attention detect/compact/resolve kernel";
  m.def("detect_compact_global", &ukv_detect_compact_global,
        py::arg("topk"), py::arg("block_table"), py::arg("token_to_req"),
        py::arg("is_valid"), py::arg("page_out"), py::arg("local_out"),
        py::arg("remote_out"), py::arg("mask_out"), py::arg("global_out"),
        py::arg("len_out"), py::arg("page_block"));
}
