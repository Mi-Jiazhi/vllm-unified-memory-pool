/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 */

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include "core/registration.h"

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

namespace {

// One (request, logical page) selection, tagged with the position it was
// selected at so that the sort stays reproducible for duplicate pages.
struct RequestPage {
  int64_t request;
  int64_t page;
  int64_t position;
};

bool request_page_less(const RequestPage& lhs, const RequestPage& rhs) {
  if (lhs.request != rhs.request) {
    return lhs.request < rhs.request;
  }
  if (lhs.page != rhs.page) {
    return lhs.page < rhs.page;
  }
  return lhs.position < rhs.position;
}

// Host reference for the compact miss-page layout consumed by the peer fetch
// protocol.  The compact array position defines the staging block, so the
// ordering rule is the whole contract:
//
//   requests ascend by batch request ordinal, and every batch request owns a
//   (possibly empty) CSR range; pages inside one request are deduplicated and
//   ascend by logical page id.
//
// Returns ``(request_page_offsets, logical_page_ids,
// selected_to_compact_page)``.  ``request_page_offsets`` is dense over
// ``num_requests`` so that a token row can index it directly by its batch
// request ordinal, with no request-index remap table in between.
// ``selected_to_compact_page`` exists only to check GPU results against this
// implementation; it is not part of the wire protocol.
std::tuple<torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor>
unified_kv_staging_plan(const torch::stable::Tensor& selected_token_pages,
                        const torch::stable::Tensor& token_request_ordinals,
                        int64_t num_requests) {
  STD_TORCH_CHECK(selected_token_pages.device().is_cpu(),
                  "selected_token_pages must be a CPU tensor");
  STD_TORCH_CHECK(token_request_ordinals.device().is_cpu(),
                  "token_request_ordinals must be a CPU tensor");
  STD_TORCH_CHECK(
      selected_token_pages.scalar_type() == torch::headeronly::ScalarType::Long,
      "selected_token_pages must have dtype int64");
  STD_TORCH_CHECK(token_request_ordinals.scalar_type() ==
                      torch::headeronly::ScalarType::Long,
                  "token_request_ordinals must have dtype int64");
  STD_TORCH_CHECK(selected_token_pages.dim() == 2,
                  "selected_token_pages must be 2D");
  STD_TORCH_CHECK(selected_token_pages.size(1) == 2,
                  "selected_token_pages must have shape [M, 2]");
  STD_TORCH_CHECK(token_request_ordinals.dim() == 1,
                  "token_request_ordinals must be 1D");
  STD_TORCH_CHECK(selected_token_pages.is_contiguous(),
                  "selected_token_pages must be contiguous");
  STD_TORCH_CHECK(token_request_ordinals.is_contiguous(),
                  "token_request_ordinals must be contiguous");
  STD_TORCH_CHECK(num_requests >= 0, "num_requests must be non-negative");

  const int64_t num_selected = selected_token_pages.size(0);
  const int64_t num_tokens = token_request_ordinals.size(0);
  const auto* selected_ptr = selected_token_pages.const_data_ptr<int64_t>();
  const auto* request_ptr = token_request_ordinals.const_data_ptr<int64_t>();

  for (int64_t i = 0; i < num_selected; ++i) {
    const int64_t token_row = selected_ptr[2 * i];
    STD_TORCH_CHECK(token_row >= 0 && token_row < num_tokens,
                    "selected_token_pages contains an out-of-range token row");
    STD_TORCH_CHECK(selected_ptr[2 * i + 1] >= 0,
                    "selected_token_pages contains a negative logical page");
  }
  for (int64_t i = 0; i < num_tokens; ++i) {
    STD_TORCH_CHECK(request_ptr[i] >= 0 && request_ptr[i] < num_requests,
                    "token_request_ordinals contains an out-of-range request");
  }

  auto request_page_offsets = torch::stable::empty(
      {num_requests + 1}, torch::headeronly::ScalarType::Long, std::nullopt,
      selected_token_pages.device());
  auto* offsets_ptr = request_page_offsets.mutable_data_ptr<int64_t>();
  auto selected_to_compact_page =
      torch::stable::empty({num_selected}, torch::headeronly::ScalarType::Long,
                           std::nullopt, selected_token_pages.device());
  if (num_selected == 0) {
    for (int64_t request = 0; request <= num_requests; ++request) {
      offsets_ptr[request] = 0;
    }
    auto logical_page_ids =
        torch::stable::empty({0}, torch::headeronly::ScalarType::Long,
                             std::nullopt, selected_token_pages.device());
    return {request_page_offsets, logical_page_ids, selected_to_compact_page};
  }

  std::vector<RequestPage> records(static_cast<size_t>(num_selected));

  // The first pass is intentionally parallel: it resolves token rows to the
  // compact request ordinals without touching Python objects or shared state.
  constexpr int64_t kGrainSize = 256;
  torch::stable::parallel_for(
      0, num_selected, kGrainSize, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
          records[static_cast<size_t>(i)] = {request_ptr[selected_ptr[2 * i]],
                                             selected_ptr[2 * i + 1], i};
        }
      });

  // Sort independent chunks in parallel, then merge them in a fixed order.
  // This keeps the result deterministic while allowing the expensive sort
  // work to use all threads in the PyTorch intra-op pool.
  const int64_t num_threads =
      static_cast<int64_t>(torch::stable::get_num_threads());
  constexpr int64_t kParallelMinSelected = 1024;
  const bool use_parallel_sort =
      num_threads > 1 && num_selected >= kParallelMinSelected;
  // The single chunk of the serial path must span every record; a chunk smaller
  // than the input would leave the tail unsorted, and the dedup below only
  // compares neighbours, so unsorted duplicates would survive into the output.
  const int64_t chunk_size =
      use_parallel_sort
          ? std::max<int64_t>(kGrainSize, (num_selected + num_threads - 1) /
                                              std::max<int64_t>(num_threads, 1))
          : num_selected;
  const int64_t num_chunks = (num_selected + chunk_size - 1) / chunk_size;

  auto sort_chunk = [&](int64_t chunk) {
    const int64_t begin = chunk * chunk_size;
    const int64_t end = std::min(num_selected, begin + chunk_size);
    std::sort(records.begin() + begin, records.begin() + end,
              request_page_less);
  };
  if (use_parallel_sort) {
    torch::stable::parallel_for(
        0, num_chunks, 1, [&](int64_t begin, int64_t end) {
          for (int64_t chunk = begin; chunk < end; ++chunk) {
            sort_chunk(chunk);
          }
        });
  } else {
    sort_chunk(0);
  }

  for (int64_t width = 1; width < num_chunks; width *= 2) {
    for (int64_t first = 0; first < num_chunks; first += 2 * width) {
      const int64_t middle_chunk = std::min(first + width, num_chunks);
      const int64_t last_chunk = std::min(first + 2 * width, num_chunks);
      if (middle_chunk == last_chunk) {
        continue;
      }
      const int64_t begin = first * chunk_size;
      const int64_t middle = middle_chunk * chunk_size;
      const int64_t end = std::min(num_selected, last_chunk * chunk_size);
      std::inplace_merge(records.begin() + begin, records.begin() + middle,
                         records.begin() + end, request_page_less);
    }
  }

  // Sorting already put the records in the output order, so deduplicating
  // neighbours is all that separates them from the compact page array.
  std::vector<std::pair<int64_t, int64_t>> compact;
  compact.reserve(static_cast<size_t>(num_selected));
  for (const auto& record : records) {
    if (compact.empty() || compact.back().first != record.request ||
        compact.back().second != record.page) {
      compact.emplace_back(record.request, record.page);
    }
  }

  const int64_t num_pages = static_cast<int64_t>(compact.size());
  auto logical_page_ids =
      torch::stable::empty({num_pages}, torch::headeronly::ScalarType::Long,
                           std::nullopt, selected_token_pages.device());
  auto* pages_ptr = logical_page_ids.mutable_data_ptr<int64_t>();
  torch::stable::parallel_for(
      0, num_pages, kGrainSize, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
          pages_ptr[i] = compact[static_cast<size_t>(i)].second;
        }
      });

  // Requests with no miss page get an empty range rather than being dropped,
  // which is what lets a token row index the CSR by its own request ordinal.
  int64_t cursor = 0;
  for (int64_t request = 0; request < num_requests; ++request) {
    offsets_ptr[request] = cursor;
    while (cursor < num_pages &&
           compact[static_cast<size_t>(cursor)].first == request) {
      ++cursor;
    }
  }
  offsets_ptr[num_requests] = num_pages;
  STD_TORCH_CHECK(cursor == num_pages,
                  "unified_kv_staging_plan left pages outside every request");

  auto* mapping_ptr = selected_to_compact_page.mutable_data_ptr<int64_t>();
  torch::stable::parallel_for(
      0, num_selected, kGrainSize, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
          const int64_t request = request_ptr[selected_ptr[2 * i]];
          const int64_t page = selected_ptr[2 * i + 1];
          const auto it =
              std::lower_bound(compact.begin(), compact.end(),
                               std::pair<int64_t, int64_t>{request, page});
          mapping_ptr[i] = it - compact.begin();
        }
      });

  return {request_page_offsets, logical_page_ids, selected_to_compact_page};
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, unified_kv_staging) {
  unified_kv_staging.def(
      "unified_kv_staging_plan(Tensor selected_token_pages, "
      "Tensor token_request_ordinals, int num_requests) "
      "-> (Tensor, Tensor, Tensor)");
}

STABLE_TORCH_LIBRARY_IMPL(_C, CPU, unified_kv_staging) {
  unified_kv_staging.impl("unified_kv_staging_plan",
                          TORCH_BOX(&unified_kv_staging_plan));
}

REGISTER_EXTENSION(_unified_kv_staging)
