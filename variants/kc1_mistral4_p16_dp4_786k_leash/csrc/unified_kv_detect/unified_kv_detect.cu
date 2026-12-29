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
 *
 * The token-buffer variants (vllm/v1/unified_kv/token_buffer.py) add a
 * per-request, per-layer directory of individually cached tokens: detect
 * resolves a buffered token on a non-resident page to its buffer slot and
 * treats it as local, and tokbuf_fill copies the step's still-missing tokens
 * from the staging arena into buffer slots after the remote pass.
 * token_buffer.reference_detect / reference_fill define the semantics.
 */

#include <cuda_runtime.h>
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "cooperative_topk.cuh"

#include "../unified_kv_mark.cuh"

namespace py = pybind11;

namespace {

constexpr int32_t UKV_UNSELECTED = -1;
constexpr int kThreads = 128;
// 2048 columns covers the DeepSeek V3.2 / GLM-5 token-level top-k.
constexpr int kMaxColsPerThread = 16;
// A row's detect is one block walking its columns serially per thread, so
// wide rows (V3.2's 2048) are latency-bound at kThreads: give them 4x more.
constexpr int kWideThreads = 512;
constexpr int kWideMinWidth = 1024;
constexpr int kFillThreads = 256;
// Directories past kFillThreads slots take the bitonic victim sort and copy
// more tokens per row; one thread per slot keeps both short.
constexpr int kWideFillThreads = 1024;
constexpr int kMaxSlots = 1024;

// Default fill row layout, DeepSeek V4 fp8_ds_mla: page_block value rows,
// then page_block scale rows. A zero scale size means one contiguous row per
// token (DeepSeek V3.2 / GLM-5 fp8_ds_mla, 656 bytes).
constexpr int kValueBytes = 576;
constexpr int kScaleBytes = 8;

constexpr int kPolicyLru = 0;
constexpr int kPolicyLrfu = 1;

// Per-layer counters, in token_buffer.STAT_NAMES order.
constexpr int kStatRemoteTokens = 0;
constexpr int kStatHits = 1;
constexpr int kStatInserts = 2;
constexpr int kStatEvictions = 3;
constexpr int kStatInvalidations = 4;
constexpr int kStatDropped = 5;
constexpr int kStatDetectRows = 6;
constexpr int kStatFillMismatch = 7;
constexpr int kNumStats = 8;

struct TokbufArgs {
  int32_t* tags;              // [ids, layers, slots]
  int32_t* last;              // [ids, layers, slots]
  float* score;               // [ids, layers, slots]
  const int32_t* blocks;      // [ids, blocks_per_id]
  const int32_t* row_ids;     // [max_rows]
  const int32_t* seq_lens;    // [reqs]
  unsigned long long* stats;  // [layers, kNumStats]
  int layer;
  int num_layers;
  int slots;
  int blocks_per_id;
  int hash_bits;
  int policy;
  float log2_decay;
};

__device__ __forceinline__ int64_t tokbuf_entry_base(const TokbufArgs& tb,
                                                     int buffer_id) {
  return (static_cast<int64_t>(buffer_id) * tb.num_layers + tb.layer) *
         tb.slots;
}

__device__ __forceinline__ uint32_t tokbuf_hash(int32_t token, int bits) {
  return (static_cast<uint32_t>(token) * 2654435761u) >> (32 - bits);
}

__device__ __forceinline__ float tokbuf_decayed(float score, int32_t last,
                                                int32_t now, float log2_decay) {
  const int32_t age = max(now - last, 0);
  return score * exp2f(log2_decay * static_cast<float>(age));
}

__device__ __forceinline__ unsigned char* dynamic_smem() {
  extern __shared__ __align__(16) unsigned char s_dynamic[];
  return s_dynamic;
}

__device__ __forceinline__ void ukv_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

struct DetectArgs {
  const int32_t* topk;
  const int32_t* block_table;
  const int32_t* token_to_req;
  const uint8_t* is_valid;
  int32_t* page_out;
  int32_t* local_out;
  int32_t* remote_out;
  uint8_t* mask_out;
  int32_t* global_out;
  int32_t* len_out;
  // Optional (token-buffer variant): the token id of every column left
  // remote, so a fill can run after the shared top-k buffer was overwritten
  // by a later layer's indexer.
  int32_t* cand_out;
  int width;
  int max_pages;
  int64_t block_table_stride;
  int64_t topk_stride;
  int page_block;
};

// The peer-fetch mark fused into detect (detect_mark): every row also counts
// its selected tokens' pages and marks the pages it fetches, exactly as
// ukv_mark_miss_pages_counted_kernel does. The accumulators hold
// ``page_stride`` pages per request; the selected counts are plain sums,
// zeroed by the publish that reads them (publish_and_map). With
// ``selected`` the admission grouping's selected pages are marked too, and
// every selected page's count is flushed.
struct MarkArgs {
  const int32_t* token_to_request;  // [tokens] request ordinals
  uint32_t* bitmap;                 // [requests, page_stride / 32]
  uint32_t* selected;               // [requests, page_stride / 32] or null
  unsigned long long* row_masks;    // [requests, page_stride] or null
  uint32_t* selected_counts;        // [requests, page_stride] or null
  FetchControl* control;
  int num_requests;
  int page_stride;
  bool flush_all;
};

// One block per token row. Each thread owns a contiguous chunk of columns so
// the stable left-compaction reduces to a block scan over per-thread counts.
// kPageBlock == 16 specializes divisions/modulos to shifts/masks on the hot
// path.
template <bool kTokbuf, int kBlock, bool kMark = false,
          bool kMarkBitmask = false, bool kWritePages = true,
          int kPageBlock = 0>
__device__ __forceinline__ void detect_row(const int row, const DetectArgs& a,
                                           const TokbufArgs& tb,
                                           const MarkArgs& m = MarkArgs{}) {
  constexpr int kMaxPerThread =
      (kBlock >= kWideThreads) ? 4 : kMaxColsPerThread;
  const int32_t* __restrict__ topk = a.topk;
  const int32_t* __restrict__ block_table = a.block_table;
  int32_t* __restrict__ page_out = a.page_out;
  int32_t* __restrict__ local_out = a.local_out;
  int32_t* __restrict__ remote_out = a.remote_out;
  uint8_t* __restrict__ mask_out = a.mask_out;
  int32_t* __restrict__ global_out = a.global_out;
  int32_t* __restrict__ cand_out = a.cand_out;
  const int width = a.width;
  const int max_pages = a.max_pages;
  const int page_block = (kPageBlock > 0) ? kPageBlock : a.page_block;
  int32_t* s_hash_keys = reinterpret_cast<int32_t*>(dynamic_smem());
  const bool row_valid = a.is_valid[row] != 0;
  // Padding rows must not read token_to_req: it is actual-sized.
  const int32_t req = row_valid ? a.token_to_req[row] : 0;

  // Buffer directory of this row's request, staged as an open-addressing
  // hash table (token -> slot) in shared memory. buffer_id is block-uniform.
  int buffer_id = -1;
  int32_t now = 0;
  int64_t entry_base = 0;
  int16_t* s_hash_vals = nullptr;
  const int hash_size = kTokbuf ? (1 << tb.hash_bits) : 0;
  if constexpr (kTokbuf) {
    if (row_valid) {
      buffer_id = tb.row_ids[req];
    }
    if (buffer_id >= 0) {
      now = tb.seq_lens[req];
      entry_base = tokbuf_entry_base(tb, buffer_id);
      s_hash_vals = reinterpret_cast<int16_t*>(s_hash_keys + hash_size);
      for (int i = threadIdx.x; i < hash_size; i += blockDim.x) {
        s_hash_keys[i] = -1;
      }
    }
  }

  // The mark's per-page counters (or compact bitmask when neither
  // selected_counts nor selected is requested) follow the buffer directory's
  // hash table; zero them before the first barrier to avoid an extra sync.
  uint32_t* s_counts = nullptr;
  int32_t mark_request = 0;
  bool mark_request_ok = false;
  if constexpr (kMark) {
    s_counts = reinterpret_cast<uint32_t*>(
        dynamic_smem() + (kTokbuf ? static_cast<size_t>(hash_size) *
                                        (sizeof(int32_t) + sizeof(int16_t))
                                  : 0));
    if (row_valid) {
      mark_request = m.token_to_request[row];
      mark_request_ok = mark_request >= 0 && mark_request < m.num_requests;
    }
    if constexpr (kMarkBitmask) {
      if (mark_request_ok) {
        const int words = m.page_stride >> 5;
        for (int w = threadIdx.x; w < words; w += blockDim.x) {
          s_counts[w] = 0u;
        }
      }
    } else {
      for (int p = threadIdx.x; p < m.page_stride; p += blockDim.x) {
        s_counts[p] = 0u;
      }
    }
  }

  if constexpr (kTokbuf || kMark) {
    if ((kTokbuf && buffer_id >= 0) || kMark) {
      __syncthreads();
    }
  }
  if constexpr (kTokbuf) {
    if (buffer_id >= 0) {
      for (int slot = threadIdx.x; slot < tb.slots; slot += blockDim.x) {
        const int32_t token = tb.tags[entry_base + slot];
        if (token < 0) {
          continue;
        }
        uint32_t h = tokbuf_hash(token, tb.hash_bits);
        while (true) {
          const int32_t prev = atomicCAS(&s_hash_keys[h], -1, token);
          if (prev == -1) {
            s_hash_vals[h] = static_cast<int16_t>(slot);
            break;
          }
          if (prev == token) {
            break;
          }
          h = (h + 1) & (hash_size - 1);
        }
      }
      __syncthreads();
    }
  }

  const int cols_per_thread = (width + kBlock - 1) / kBlock;
  const int col_begin = threadIdx.x * cols_per_thread;
  const int col_end = min(col_begin + cols_per_thread, width);

  // Per-thread items, in column order. Fully unrolled so both arrays stay in
  // registers.
  int32_t slots[kMaxPerThread];
  uint8_t keep[kMaxPerThread];
  int32_t count = 0;
  int32_t remote_seen = 0;
  int32_t hits = 0;

  const int64_t row_base = static_cast<int64_t>(row) * a.topk_stride;
  const int64_t bt_row = static_cast<int64_t>(req) * a.block_table_stride;
  const bool vec4 = (cols_per_thread == 4) && (col_begin + 4 <= width) &&
                    ((a.topk_stride & 3) == 0) &&
                    ((reinterpret_cast<uintptr_t>(topk) & 15) == 0);
  int32_t t_vals[4];
  if (vec4) {
    const int4 loaded =
        *reinterpret_cast<const int4*>(topk + row_base + col_begin);
    t_vals[0] = loaded.x;
    t_vals[1] = loaded.y;
    t_vals[2] = loaded.z;
    t_vals[3] = loaded.w;
  }
  const bool vec4_mask =
      vec4 && ((reinterpret_cast<uintptr_t>(mask_out) & 3) == 0);
  uint32_t mask_pack = 0u;

#pragma unroll
  for (int i = 0; i < kMaxPerThread; ++i) {
    keep[i] = 0;
    slots[i] = UKV_UNSELECTED;
    const int c = col_begin + i;
    if (i >= cols_per_thread || c >= col_end) {
      continue;
    }
    const int32_t t = vec4 ? t_vals[i] : topk[row_base + c];
    const bool valid = row_valid && (t >= 0);
    int32_t page = UKV_UNSELECTED;
    int32_t t_off = 0;
    if (valid) {
      if constexpr (kPageBlock == 16) {
        page = t >> 4;
        t_off = t & 15;
      } else {
        page = t / page_block;
        t_off = t % page_block;
      }
    }
    const int32_t clamped = min(max(page, 0), max_pages - 1);
    const int32_t block = valid ? block_table[bt_row + clamped] : 0;
    bool remote = valid && (block < 0);
    int32_t slot =
        (kPageBlock == 16 ? (block << 4) : (block * page_block)) + t_off;

    if constexpr (kTokbuf) {
      if (remote && buffer_id >= 0) {
        ++remote_seen;
        uint32_t h = tokbuf_hash(t, tb.hash_bits);
        int hit = -1;
        for (int n = 0; n < hash_size; ++n) {
          const int32_t key = s_hash_keys[h];
          if (key == t) {
            hit = s_hash_vals[h];
            break;
          }
          if (key == -1) {
            break;
          }
          h = (h + 1) & (hash_size - 1);
        }
        if (hit >= 0) {
          ++hits;
          remote = false;
          const int32_t hit_blk =
              (kPageBlock == 16) ? (hit >> 4) : (hit / page_block);
          const int32_t hit_off =
              (kPageBlock == 16) ? (hit & 15) : (hit % page_block);
          const int32_t tb_blk =
              tb.blocks[static_cast<int64_t>(buffer_id) * tb.blocks_per_id +
                        hit_blk];
          slot = (kPageBlock == 16 ? (tb_blk << 4) : (tb_blk * page_block)) +
                 hit_off;
          const int64_t entry = entry_base + hit;
          if (tb.policy == kPolicyLrfu) {
            // Other rows of the request may hit the entry in this launch;
            // the first refreshes its score.
            const int32_t prev = atomicExch(&tb.last[entry], now);
            if (prev != now) {
              tb.score[entry] =
                  tokbuf_decayed(tb.score[entry], prev, now, tb.log2_decay) +
                  1.0f;
            }
          } else {
            tb.last[entry] = now;
          }
        }
      }
      if (remote && cand_out != nullptr) {
        cand_out[row_base + c] = t;
      }
    }
    if constexpr (kMark) {
      if constexpr (kMarkBitmask) {
        if (valid && remote) {
          const int64_t cell = ukv_remote_cell(
              mark_request, page, m.num_requests, m.control, m.page_stride);
          if (cell >= 0) {
            atomicOr(&s_counts[page >> 5], 1u << (page & 31));
            if (m.row_masks != nullptr) {
              atomicOr(m.row_masks + cell, 1ull << t_off);
            }
          }
        }
      } else if (valid) {
        ukv_mark_select(s_counts, t, remote, mark_request, mark_request_ok,
                        m.num_requests, page_block, m.page_stride, m.row_masks,
                        m.control);
      }
    }

    if constexpr (kWritePages) {
      if (page_out != nullptr) {
        page_out[row_base + c] = page;
      }
      if (local_out != nullptr) {
        local_out[row_base + c] = (valid && !remote) ? page : UKV_UNSELECTED;
      }
      if (remote_out != nullptr) {
        remote_out[row_base + c] = remote ? page : UKV_UNSELECTED;
      }
    }
    if (vec4_mask) {
      mask_pack |= (remote ? 1u : 0u) << (i * 8);
    } else {
      mask_out[row_base + c] = remote ? 1 : 0;
    }

    // x = remote ? UNSELECTED : t; resolve = x >= 0.
    if (valid && !remote) {
      keep[i] = 1;
      slots[i] = slot;
      ++count;
    }
  }
  if (vec4_mask) {
    *reinterpret_cast<uint32_t*>(mask_out + row_base + col_begin) = mask_pack;
  }

  // Flush the mark accumulators and trigger programmatic dependent launch
  // BEFORE the local global_out compaction so the downstream publish kernel
  // can start reading bitmap/row_masks while this CTA finishes global_out.
  if constexpr (kMark) {
    __syncthreads();
    if (mark_request_ok) {
      const int64_t words = m.page_stride / 32;
      if constexpr (kMarkBitmask) {
        uint32_t* bitmap_row =
            m.bitmap + static_cast<int64_t>(mark_request) * words;
        for (int w = threadIdx.x; w < static_cast<int>(words);
             w += blockDim.x) {
          const uint32_t bits = s_counts[w];
          if (bits != 0u) {
            atomicOr(bitmap_row + w, bits);
          }
        }
      } else {
        ukv_mark_flush<false>(
            s_counts, m.page_stride, m.bitmap + mark_request * words,
            m.selected_counts == nullptr
                ? nullptr
                : m.selected_counts +
                      static_cast<int64_t>(mark_request) * m.page_stride,
            0u, m.flush_all || m.selected != nullptr,
            m.selected == nullptr ? nullptr
                                  : m.selected + mark_request * words);
      }
    }
    __threadfence();
    __syncthreads();
    ukv_pdl_trigger();
  }

  // Exclusive block scan of the per-thread keep counts: warp shuffles, then
  // one pass over the per-warp totals. Also warp-reduce tokbuf remote/hit
  // counters in the same barrier to avoid 512-way shared atomic contention.
  constexpr int kWarps = kBlock / 32;
  __shared__ int32_t s_warp_counts[kWarps];
  __shared__ int32_t s_warp_remote[kWarps];
  __shared__ int32_t s_warp_hits[kWarps];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int32_t inclusive = count;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) {
      inclusive += up;
    }
  }
  if (lane == 31) {
    s_warp_counts[warp] = inclusive;
  }
  if constexpr (kTokbuf) {
    if (buffer_id >= 0) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        remote_seen += __shfl_xor_sync(0xffffffffu, remote_seen, offset);
        hits += __shfl_xor_sync(0xffffffffu, hits, offset);
      }
      if (lane == 0) {
        s_warp_remote[warp] = remote_seen;
        s_warp_hits[warp] = hits;
      }
    }
  }
  __syncthreads();
  int32_t pos = inclusive - count;
  int32_t total = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    const int32_t value = s_warp_counts[w];
    pos += w < warp ? value : 0;
    total += value;
  }

  // Scatter the compacted prefix into [0, total) and fill [total, width) with
  // the sentinel (disjoint ranges, no extra barrier needed).
#pragma unroll
  for (int i = 0; i < kMaxPerThread; ++i) {
    if (keep[i]) {
      global_out[row_base + pos] = slots[i];
      ++pos;
    }
  }
  for (int c = total + threadIdx.x; c < width; c += kBlock) {
    global_out[row_base + c] = UKV_UNSELECTED;
  }
  if (threadIdx.x == 0) {
    a.len_out[row] = row_valid ? total : 0;
    if constexpr (kTokbuf) {
      if (buffer_id >= 0) {
        int32_t total_remote = 0;
        int32_t total_hits = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          total_remote += s_warp_remote[w];
          total_hits += s_warp_hits[w];
        }
        unsigned long long* stats = tb.stats + tb.layer * kNumStats;
        atomicAdd(&stats[kStatRemoteTokens],
                  static_cast<unsigned long long>(total_remote));
        atomicAdd(&stats[kStatHits],
                  static_cast<unsigned long long>(total_hits));
        atomicAdd(&stats[kStatDetectRows], 1ull);
      }
    }
  }
}

template <bool kTokbuf, int kBlock, int kPageBlock = 0>
__global__ void __launch_bounds__(kBlock)
    ukv_detect_compact_global_kernel(DetectArgs a, TokbufArgs tb) {
  detect_row<kTokbuf, kBlock, false, false, true, kPageBlock>(blockIdx.x, a,
                                                              tb);
}

template <bool kTokbuf, int kBlock>
__global__ void __launch_bounds__(kBlock)
    ukv_detect_mark_kernel(DetectArgs a, TokbufArgs tb, MarkArgs m) {
  detect_row<kTokbuf, kBlock, true, false, true, 0>(blockIdx.x, a, tb, m);
}

template <bool kTokbuf, int kBlock, bool kWritePages = true, int kPageBlock = 0>
__global__ void __launch_bounds__(kBlock)
    ukv_detect_mark_bitmask_kernel(DetectArgs a, TokbufArgs tb, MarkArgs m) {
  detect_row<kTokbuf, kBlock, true, true, kWritePages, kPageBlock>(blockIdx.x,
                                                                   a, tb, m);
}

template <bool kTokbuf>
void launch_detect(const DetectArgs& a, const TokbufArgs& tb, int num_tokens,
                   size_t smem, cudaStream_t stream) {
  if (a.width >= kWideMinWidth) {
    if (a.page_block == 16) {
      ukv_detect_compact_global_kernel<kTokbuf, kWideThreads, 16>
          <<<num_tokens, kWideThreads, smem, stream>>>(a, tb);
    } else {
      ukv_detect_compact_global_kernel<kTokbuf, kWideThreads, 0>
          <<<num_tokens, kWideThreads, smem, stream>>>(a, tb);
    }
  } else {
    if (a.page_block == 16) {
      ukv_detect_compact_global_kernel<kTokbuf, kThreads, 16>
          <<<num_tokens, kThreads, smem, stream>>>(a, tb);
    } else {
      ukv_detect_compact_global_kernel<kTokbuf, kThreads, 0>
          <<<num_tokens, kThreads, smem, stream>>>(a, tb);
    }
  }
}

__device__ __forceinline__ bool tokbuf_greater(float a, int ia, float b,
                                               int ib) {
  return a > b || (a == b && ia > ib);
}

// (priority, slot) as one integer with the same order as tokbuf_greater.
// Priorities are never NaN; + 0.0f folds -0.0 into +0.0, which compare equal.
__device__ __forceinline__ uint64_t tokbuf_key(float priority, int slot) {
  uint32_t bits = __float_as_uint(priority + 0.0f);
  bits = (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
  return (static_cast<uint64_t>(bits) << 32) | static_cast<uint32_t>(slot);
}

__device__ __forceinline__ bool tokbuf_seen(const int32_t* set, int bits,
                                            int32_t token) {
  const uint32_t mask = (1u << bits) - 1u;
  for (uint32_t h = tokbuf_hash(token, bits);; h = (h + 1u) & mask) {
    const int32_t key = set[h];
    if (key == token) {
      return true;
    }
    if (key == -1) {
      return false;
    }
  }
}

__device__ __forceinline__ void tokbuf_see(int32_t* set, int bits,
                                           int32_t token) {
  const uint32_t mask = (1u << bits) - 1u;
  for (uint32_t h = tokbuf_hash(token, bits);; h = (h + 1u) & mask) {
    const int32_t prev = atomicCAS(&set[h], -1, token);
    if (prev == -1 || prev == token) {
      return;
    }
  }
}

// Number of keys below `key` in an ascending run of 32.
__device__ __forceinline__ int tokbuf_count_below(const uint64_t* run,
                                                  uint64_t key) {
  int below = 0;
#pragma unroll
  for (int step = 16; step > 0; step >>= 1) {
    below += run[below + step - 1] < key ? step : 0;
  }
  return below + (run[below] < key ? 1 : 0);
}

struct FillArgs {
  const int32_t* topk;  // or detect's cand_out: only remote columns are read
  int64_t topk_stride;
  const uint8_t* is_remote;
  int64_t mask_stride;
  const int32_t* remote_indices;
  int64_t remote_stride;
  const int32_t* remote_lens;
  const int32_t* block_table;
  int64_t block_table_stride;
  int max_pages;
  const int32_t* token_to_req;
  const uint8_t* is_valid;
  int num_rows;
  // Rows token_to_req covers; the rows past them are padding.
  int num_mapped_rows;
  int width;
  int page_block;
  // Per-token bytes of the value and scale regions; scale_bytes == 0 keeps
  // each token in one value row.
  int value_bytes;
  int scale_bytes;
  uint8_t* kv_base;
  int64_t kv_block_stride;
  const uint8_t* staging_base;
  int64_t staging_block_stride;
  int sort_size;
};

// One block per request: refresh the request-layer directory, then copy
// this step's still-missing tokens from their staging pages into the
// lowest-priority entries. Entries hit this step are never evicted. A
// request's rows (1 + k under speculative decoding) are consecutive; the
// block of its first row fills for all of them, taking their tokens in row,
// then column order, each once, and the other rows' blocks return, so no
// two blocks write one directory.
template <int kBlock>
__device__ __forceinline__ void fill_row(const int row, const FillArgs& f,
                                         const TokbufArgs& tb) {
  const int32_t* __restrict__ topk = f.topk;
  const int64_t topk_stride = f.topk_stride;
  const uint8_t* __restrict__ is_remote = f.is_remote;
  const int64_t mask_stride = f.mask_stride;
  const int32_t* __restrict__ remote_indices = f.remote_indices;
  const int64_t remote_stride = f.remote_stride;
  const int32_t* __restrict__ block_table = f.block_table;
  const int max_pages = f.max_pages;
  const int width = f.width;
  const int page_block = f.page_block;
  uint8_t* __restrict__ kv_base = f.kv_base;
  const uint8_t* __restrict__ staging_base = f.staging_base;
  const int sort_size = f.sort_size;
  if (row >= f.num_mapped_rows) {
    return;
  }
  const int32_t req = f.token_to_req[row];
  if (row > 0 && f.token_to_req[row - 1] == req) {
    return;
  }
  const int mapped_end = min(f.num_rows, f.num_mapped_rows);
  int row_end = row + 1;
  while (row_end < mapped_end && f.token_to_req[row_end] == req) {
    ++row_end;
  }
  int valid_rows = 0;
  for (int r = row; r < row_end; ++r) {
    valid_rows += f.is_valid[r] != 0 ? 1 : 0;
  }
  if (valid_rows == 0) {
    return;
  }
  const int buffer_id = tb.row_ids[req];
  if (buffer_id < 0) {
    return;
  }
  const int32_t now = tb.seq_lens[req];
  const int64_t entry_base = tokbuf_entry_base(tb, buffer_id);
  const int slots = tb.slots;

  unsigned char* s_raw = dynamic_smem();
  int32_t* s_tag = reinterpret_cast<int32_t*>(s_raw);
  int32_t* s_last = s_tag + slots;
  float* s_score = reinterpret_cast<float*>(s_last + slots);
  float* s_prio = s_score + slots;
  int32_t* s_idx = reinterpret_cast<int32_t*>(s_prio + sort_size);
  int32_t* s_cand_tok = s_idx + sort_size;
  int32_t* s_cand_src = s_cand_tok + width;
  uint8_t* s_live = reinterpret_cast<uint8_t*>(s_cand_src + width);

  __shared__ int32_t s_warp_counts[kBlock / 32];
  __shared__ int32_t s_invalidated;
  __shared__ int32_t s_protected;
  __shared__ int32_t s_evicted;
  // Fast victim selection (sort_size <= kBlock, inserts <= 32): every warp
  // sorts its 32 keys in registers, then the leading entries rank themselves
  // against the other warps' sorted runs.
  __shared__ uint64_t s_runs[kBlock];
  __shared__ int32_t s_victims[32];
  if (threadIdx.x == 0) {
    s_invalidated = 0;
    s_protected = 0;
    s_evicted = 0;
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  constexpr int kWarps = kBlock / 32;
  const bool p16 = (page_block == 16);

  const int64_t bt_row = static_cast<int64_t>(req) * f.block_table_stride;
  int32_t local_inv = 0;
  for (int slot = threadIdx.x; slot < slots; slot += blockDim.x) {
    int32_t token = tb.tags[entry_base + slot];
    if (token >= 0) {
      const int32_t page = p16 ? (token >> 4) : (token / page_block);
      if (page < max_pages && block_table[bt_row + page] >= 0) {
        token = -1;
        tb.tags[entry_base + slot] = -1;
        ++local_inv;
      }
    }
    s_tag[slot] = token;
    s_last[slot] = tb.last[entry_base + slot];
    if (tb.policy != kPolicyLru) {
      s_score[slot] = tb.score[entry_base + slot];
    }
    s_live[slot] = token >= 0 ? 1 : 0;
  }
  {
    int32_t w_inv = local_inv;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      w_inv += __shfl_xor_sync(0xffffffffu, w_inv, offset);
    }
    if (lane == 0 && w_inv > 0) {
      atomicAdd(&s_invalidated, w_inv);
    }
  }
  // The tokens earlier rows contributed, an open-addressing set in the sort
  // arrays until the priorities below: at most cap <= sort_size tokens in
  // 2 * sort_size entries.
  const bool dedupe = valid_rows > 1;
  int32_t* s_seen = reinterpret_cast<int32_t*>(s_prio);
  const int seen_bits = 31 - __clz(2 * sort_size);
  if (dedupe) {
    for (int i = threadIdx.x; i < 2 * sort_size; i += blockDim.x) {
      s_seen[i] = -1;
    }
  }
  __syncthreads();

  // Stable compaction of the still-missing tokens, row by row in column
  // order: a row's k-th one was staged at remote_indices[row, k] by the
  // staging index map. No more than `cap` can be inserted, so only those
  // are kept. The totals are block-uniform.
  const int cap = min(slots, width);
  const int cols_per_thread = (width + kBlock - 1) / kBlock;
  const int col_begin = threadIdx.x * cols_per_thread;
  const int col_end = min(col_begin + cols_per_thread, width);
  int32_t num_candidates = 0;
  int32_t overflow = 0;
  int32_t mismatches = 0;
  for (int r = row; r < row_end; ++r) {
    if (f.is_valid[r] == 0) {
      continue;
    }
    const int64_t mask_row = static_cast<int64_t>(r) * mask_stride;
    const int64_t topk_row = static_cast<int64_t>(r) * topk_stride;
    // Remote columns count in the low half, new tokens among them in the
    // high half; neither exceeds width < 2^15.
    int32_t count = 0;
    for (int c = col_begin; c < col_end; ++c) {
      if (is_remote[mask_row + c] != 0) {
        const bool fresh =
            !dedupe || !tokbuf_seen(s_seen, seen_bits, topk[topk_row + c]);
        count += fresh ? 0x10001 : 1;
      }
    }
    // Exclusive block scan of the per-thread counts: warp shuffles, then one
    // pass over the per-warp totals.
    int32_t inclusive = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, inclusive, offset);
      if (lane >= offset) {
        inclusive += up;
      }
    }
    if (lane == 31) {
      s_warp_counts[warp] = inclusive;
    }
    __syncthreads();
    int32_t pos = inclusive - count;
    int32_t total = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const int32_t value = s_warp_counts[w];
      pos += w < warp ? value : 0;
      total += value;
    }
    const int32_t fresh_total = total >> 16;
    const bool consistent = (total & 0xffff) == f.remote_lens[r];
    if (consistent) {
      const int64_t remote_row = static_cast<int64_t>(r) * remote_stride;
      int32_t src = pos & 0xffff;
      int32_t dst = num_candidates + (pos >> 16);
      for (int c = col_begin; c < col_end; ++c) {
        if (is_remote[mask_row + c] != 0) {
          const int32_t token = topk[topk_row + c];
          if (!dedupe || !tokbuf_seen(s_seen, seen_bits, token)) {
            if (dst < cap) {
              s_cand_tok[dst] = token;
              s_cand_src[dst] = remote_indices[remote_row + src];
            }
            ++dst;
          }
          ++src;
        }
      }
    }
    __syncthreads();
    if (!consistent) {
      ++mismatches;
      continue;
    }
    const int32_t kept = min(num_candidates + fresh_total, cap);
    overflow += num_candidates + fresh_total - kept;
    if (dedupe) {
      for (int i = num_candidates + threadIdx.x; i < kept; i += blockDim.x) {
        tokbuf_see(s_seen, seen_bits, s_cand_tok[i]);
      }
      __syncthreads();
    }
    num_candidates = kept;
  }

  // Threads past sort_size keep a unique key above every real one.
  uint64_t my_key = (0xffffffffull << 32) | threadIdx.x;
  int32_t local_prot = 0;
  for (int slot = threadIdx.x; slot < sort_size; slot += blockDim.x) {
    if (slot >= slots) {
      s_prio[slot] = INFINITY;
      s_idx[slot] = slot;
      my_key = tokbuf_key(INFINITY, slot);
      continue;
    }
    const int32_t token = s_tag[slot];
    const int32_t last = s_last[slot];
    float prio;
    if (token < 0) {
      prio = -INFINITY;
    } else if (last == now) {
      prio = INFINITY;
      ++local_prot;
    } else if (tb.policy == kPolicyLru) {
      prio = static_cast<float>(last);
    } else {
      prio = tokbuf_decayed(s_score[slot], last, now, tb.log2_decay);
    }
    s_prio[slot] = prio;
    s_idx[slot] = slot;
    my_key = tokbuf_key(prio, slot);
  }
  {
    int32_t w_prot = local_prot;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      w_prot += __shfl_xor_sync(0xffffffffu, w_prot, offset);
    }
    if (lane == 0 && w_prot > 0) {
      atomicAdd(&s_protected, w_prot);
    }
  }
  __syncthreads();
  // Victims are the `inserts` lowest (priority, slot) entries, in order.
  const int evictable = slots - s_protected;
  const int inserts = min(num_candidates, evictable);
  // With one key per thread, every warp first sorts its 32 keys in registers.
  // Up to 32 inserts the leading keys rank themselves against the other runs
  // and the victims fit in s_victims; otherwise the runs are merged pairwise
  // (each key binary-searches its rank in the partner run) and the victims
  // land in s_idx, as the bitonic sort (several keys per thread) leaves them.
  const bool fast_select = sort_size <= kBlock && inserts <= 32;
  const bool merge_select = sort_size <= kBlock && !fast_select;

  if (fast_select || merge_select) {
    if (inserts > 0) {
#pragma unroll
      for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
          const uint64_t other = __shfl_xor_sync(0xffffffffu, my_key, j);
          const bool keep_min = ((lane & j) == 0) == ((lane & k) == 0);
          my_key = (other < my_key) == keep_min ? other : my_key;
        }
      }
      s_runs[threadIdx.x] = my_key;
      __syncthreads();
      if (fast_select) {
        // The `inserts` lowest keys lie within every run's first `inserts`.
        const int runs = (sort_size + 31) / 32;
        if (warp < runs && lane < inserts) {
          int rank = lane;
          for (int w = 0; w < runs; ++w) {
            if (w != warp) {
              rank += tokbuf_count_below(s_runs + w * 32, my_key);
            }
          }
          if (rank < inserts) {
            s_victims[rank] = static_cast<int32_t>(my_key & 0xffffffffu);
          }
        }
        __syncthreads();
      } else {
        // sort_size keys (a power of two >= 64; the rest are sentinels)
        // ping-pong between s_runs and the s_prio/s_idx pair, which is
        // exactly sort_size 8-byte words.
        uint64_t* bufs[2] = {s_runs, reinterpret_cast<uint64_t*>(s_prio)};
        int cur = 0;
        for (int len = 32; len < sort_size; len <<= 1) {
          const uint64_t* in = bufs[cur];
          uint64_t* out = bufs[cur ^ 1];
          const int p = threadIdx.x;
          if (p < sort_size) {
            const uint64_t key = in[p];
            const int run = p / len;
            const uint64_t* partner = in + (run ^ 1) * len;
            int below = 0;
            for (int step = len >> 1; step > 0; step >>= 1) {
              below += partner[below + step - 1] < key ? step : 0;
            }
            below += partner[below] < key ? 1 : 0;
            out[(run & ~1) * len + (p - run * len) + below] = key;
          }
          __syncthreads();
          cur ^= 1;
        }
        // The merged keys may alias s_idx: read every victim before writing.
        int32_t victim = 0;
        if (threadIdx.x < inserts) {
          victim = static_cast<int32_t>(bufs[cur][threadIdx.x] & 0xffffffffu);
        }
        __syncthreads();
        if (threadIdx.x < inserts) {
          s_idx[threadIdx.x] = victim;
        }
        __syncthreads();
      }
    }
  } else {
    // Bitonic sort of (priority, slot), ascending; padding sorts last.
    for (int k = 2; k <= sort_size; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        __syncthreads();
        for (int i = threadIdx.x; i < sort_size; i += blockDim.x) {
          const int partner = i ^ j;
          if (partner <= i) {
            continue;
          }
          const float a = s_prio[i];
          const float b = s_prio[partner];
          const int ia = s_idx[i];
          const int ib = s_idx[partner];
          const bool ascending = (i & k) == 0;
          if (tokbuf_greater(a, ia, b, ib) == ascending) {
            s_prio[i] = b;
            s_prio[partner] = a;
            s_idx[i] = ib;
            s_idx[partner] = ia;
          }
        }
      }
    }
    __syncthreads();
  }

  const int value_bytes = f.value_bytes;
  const int scale_bytes = f.scale_bytes;
  const int value_vecs = value_bytes / 16;
  const int scale_vecs = scale_bytes / 8;
  // Split layout: a token's scale row follows the page's value rows.
  const int64_t scale_base = static_cast<int64_t>(page_block) * value_bytes;
  const int64_t blocks_base =
      static_cast<int64_t>(buffer_id) * tb.blocks_per_id;
  // Per-insert victim slot and buffer block, in the sort arrays the victim
  // selection is done with (inserts <= slots <= sort_size).
  int32_t* s_ins_slot = reinterpret_cast<int32_t*>(s_prio);
  int32_t* s_ins_block = s_idx;
  for (int i = threadIdx.x; i < inserts; i += kBlock) {
    s_ins_slot[i] = fast_select ? s_victims[i] : s_idx[i];
  }
  __syncthreads();
  int32_t local_evict = 0;
  for (int i = threadIdx.x; i < inserts; i += kBlock) {
    const int slot = s_ins_slot[i];
    const int blk_idx = p16 ? (slot >> 4) : (slot / page_block);
    s_ins_block[i] = tb.blocks[blocks_base + blk_idx];
    if (s_live[slot]) {
      ++local_evict;
    }
    tb.tags[entry_base + slot] = s_cand_tok[i];
    tb.last[entry_base + slot] = now;
    tb.score[entry_base + slot] = 1.0f;
  }
  {
    int32_t w_evict = local_evict;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      w_evict += __shfl_xor_sync(0xffffffffu, w_evict, offset);
    }
    if (lane == 0 && w_evict > 0) {
      atomicAdd(&s_evicted, w_evict);
    }
  }
  __syncthreads();
  // The copy is latency-bound: a warp per token leaves one or two loads in
  // flight per lane. A warp takes kCopyTokens tokens at a time and issues all
  // their loads (two 512-byte rounds each) before the stores.
  constexpr int kCopyTokens = 4;
  constexpr int kCopyRounds = 2;
  for (int first = warp * kCopyTokens; first < inserts;
       first += kWarps * kCopyTokens) {
    const uint4* srcs[kCopyTokens];
    uint4* dsts[kCopyTokens];
#pragma unroll
    for (int t = 0; t < kCopyTokens; ++t) {
      const int i = min(first + t, inserts - 1);
      const int32_t src = s_cand_src[i];
      const int slot = s_ins_slot[i];
      const int src_pg = p16 ? (src >> 4) : (src / page_block);
      const int src_off = p16 ? (src & 15) : (src % page_block);
      const int dst_off = p16 ? (slot & 15) : (slot % page_block);
      srcs[t] = reinterpret_cast<const uint4*>(
          staging_base + static_cast<int64_t>(src_pg) * f.staging_block_stride +
          src_off * value_bytes);
      dsts[t] = reinterpret_cast<uint4*>(
          kv_base + static_cast<int64_t>(s_ins_block[i]) * f.kv_block_stride +
          dst_off * value_bytes);
    }
    const int tokens = min(kCopyTokens, inserts - first);
    for (int v0 = 0; v0 < value_vecs; v0 += 32 * kCopyRounds) {
      uint4 vals[kCopyTokens][kCopyRounds];
#pragma unroll
      for (int t = 0; t < kCopyTokens; ++t) {
#pragma unroll
        for (int r = 0; r < kCopyRounds; ++r) {
          const int v = v0 + r * 32 + lane;
          if (t < tokens && v < value_vecs) {
            vals[t][r] = srcs[t][v];
          }
        }
      }
#pragma unroll
      for (int t = 0; t < kCopyTokens; ++t) {
#pragma unroll
        for (int r = 0; r < kCopyRounds; ++r) {
          const int v = v0 + r * 32 + lane;
          if (t < tokens && v < value_vecs) {
            dsts[t][v] = vals[t][r];
          }
        }
      }
    }
  }
  const int scale_items = inserts * scale_vecs;
  for (int item = threadIdx.x; item < scale_items; item += kBlock) {
    const int i = item / scale_vecs;
    const int v = item - i * scale_vecs;
    const int32_t src = s_cand_src[i];
    const int slot = s_ins_slot[i];
    const int src_pg = p16 ? (src >> 4) : (src / page_block);
    const int src_off = p16 ? (src & 15) : (src % page_block);
    const int dst_off = p16 ? (slot & 15) : (slot % page_block);
    const uint8_t* src_page =
        staging_base + static_cast<int64_t>(src_pg) * f.staging_block_stride;
    uint8_t* dst_page =
        kv_base + static_cast<int64_t>(s_ins_block[i]) * f.kv_block_stride;
    reinterpret_cast<uint2*>(dst_page + scale_base + dst_off * scale_bytes)[v] =
        reinterpret_cast<const uint2*>(src_page + scale_base +
                                       src_off * scale_bytes)[v];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    unsigned long long* stats = tb.stats + tb.layer * kNumStats;
    atomicAdd(&stats[kStatInserts], static_cast<unsigned long long>(inserts));
    atomicAdd(&stats[kStatEvictions],
              static_cast<unsigned long long>(s_evicted));
    atomicAdd(&stats[kStatInvalidations],
              static_cast<unsigned long long>(s_invalidated));
    atomicAdd(&stats[kStatDropped], static_cast<unsigned long long>(
                                        num_candidates - inserts + overflow));
    if (mismatches > 0) {
      atomicAdd(&stats[kStatFillMismatch],
                static_cast<unsigned long long>(mismatches));
    }
  }
}

template <int kBlock>
__global__ void __launch_bounds__(kBlock)
    ukv_tokbuf_fill_kernel(FillArgs f, TokbufArgs tb) {
  fill_row<kBlock>(blockIdx.x, f, tb);
}

// Blocks [0, detect_rows) run the next layer's detect, the rest the previous
// layer's deferred fill: two latency-bound passes share one launch and the
// SMs. They touch disjoint directory layers, outputs, and statistics rows.
__global__ void __launch_bounds__(kFillThreads)
    ukv_tokbuf_detect_fill_kernel(DetectArgs d, TokbufArgs detect_tb,
                                  int detect_rows, FillArgs f,
                                  TokbufArgs fill_tb) {
  if (static_cast<int>(blockIdx.x) < detect_rows) {
    detect_row<true, kFillThreads>(blockIdx.x, d, detect_tb);
  } else {
    fill_row<kFillThreads>(blockIdx.x - detect_rows, f, fill_tb);
  }
}

void check_i32_2d(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt32 && t.dim() == 2,
              name, " must be a CUDA int32 2-D tensor");
  TORCH_CHECK(t.stride(1) == 1, name, " rows must be contiguous");
}

void check_detect_args(const torch::Tensor& topk,
                       const torch::Tensor& block_table,
                       const torch::Tensor& token_to_req,
                       const torch::Tensor& is_valid,
                       const std::optional<torch::Tensor>& page_out,
                       const std::optional<torch::Tensor>& local_out,
                       const std::optional<torch::Tensor>& remote_out,
                       const torch::Tensor& mask_out,
                       const torch::Tensor& global_out,
                       const torch::Tensor& len_out, int64_t page_block) {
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
  TORCH_CHECK(width <= kThreads * kMaxColsPerThread, "width ", width,
              " exceeds the kernel's per-row maximum ",
              kThreads * kMaxColsPerThread);
  auto check_i32_out = [&](const torch::Tensor& out) {
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() &&
                    out.scalar_type() == torch::kInt32 && out.dim() == 2 &&
                    out.size(0) >= num_tokens && out.size(1) >= width,
                "int32 outputs must be CUDA [tokens, width] workspaces");
  };
  if (page_out.has_value()) check_i32_out(*page_out);
  if (local_out.has_value()) check_i32_out(*local_out);
  if (remote_out.has_value()) check_i32_out(*remote_out);
  check_i32_out(global_out);
  TORCH_CHECK(mask_out.is_cuda() && mask_out.is_contiguous() &&
                  mask_out.scalar_type() == torch::kUInt8 &&
                  mask_out.dim() == 2 && mask_out.size(0) >= num_tokens &&
                  mask_out.size(1) >= width,
              "mask_out must be a CUDA uint8 [tokens, width] workspace");
  TORCH_CHECK(len_out.is_cuda() && len_out.is_contiguous() &&
                  len_out.scalar_type() == torch::kInt32 &&
                  len_out.numel() >= num_tokens,
              "len_out must be a CUDA int32 [tokens] workspace");
}

int hash_bits_for(int slots) {
  int bits = 1;
  while ((1 << bits) < 2 * slots) {
    ++bits;
  }
  return bits;
}

TokbufArgs make_tokbuf_args(
    const torch::Tensor& tags, const torch::Tensor& last,
    const torch::Tensor& score, const torch::Tensor& blocks,
    const torch::Tensor& row_ids, const torch::Tensor& seq_lens,
    const torch::Tensor& stats, int64_t layer, int64_t policy,
    double log2_decay, int64_t page_block) {
  for (const auto* t : {&tags, &last}) {
    TORCH_CHECK(t->is_cuda() && t->is_contiguous() &&
                    t->scalar_type() == torch::kInt32 && t->dim() == 3,
                "tags/last must be contiguous CUDA int32 [ids, layers, slots]");
  }
  TORCH_CHECK(
      score.is_cuda() && score.is_contiguous() &&
          score.scalar_type() == torch::kFloat32 &&
          score.sizes() == tags.sizes(),
      "score must be a contiguous CUDA float32 tensor shaped like tags");
  TORCH_CHECK(last.sizes() == tags.sizes(), "last must be shaped like tags");
  TORCH_CHECK(blocks.is_cuda() && blocks.is_contiguous() &&
                  blocks.scalar_type() == torch::kInt32 && blocks.dim() == 2 &&
                  blocks.size(0) == tags.size(0),
              "blocks must be a contiguous CUDA int32 [ids, blocks_per_id]");
  TORCH_CHECK(row_ids.is_cuda() && row_ids.is_contiguous() &&
                  row_ids.scalar_type() == torch::kInt32,
              "row_ids must be a contiguous CUDA int32 tensor");
  TORCH_CHECK(seq_lens.is_cuda() && seq_lens.is_contiguous() &&
                  seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be a contiguous CUDA int32 tensor");
  TORCH_CHECK(stats.is_cuda() && stats.is_contiguous() &&
                  stats.scalar_type() == torch::kInt64 && stats.dim() == 2 &&
                  stats.size(0) == tags.size(1) && stats.size(1) == kNumStats,
              "stats must be a contiguous CUDA int64 [layers, ", kNumStats,
              "] tensor");
  const int slots = static_cast<int>(tags.size(2));
  TORCH_CHECK(slots > 0 && slots <= kMaxSlots && slots % page_block == 0,
              "slots must be a positive multiple of page_block, at most ",
              kMaxSlots);
  TORCH_CHECK(blocks.size(1) == slots / page_block,
              "blocks must hold slots / page_block ids per buffer");
  TORCH_CHECK(layer >= 0 && layer < tags.size(1), "layer out of range");
  TORCH_CHECK(policy == kPolicyLru || policy == kPolicyLrfu,
              "policy must be 0 (lru) or 1 (lrfu)");
  TokbufArgs tb;
  tb.tags = tags.data_ptr<int32_t>();
  tb.last = last.data_ptr<int32_t>();
  tb.score = score.data_ptr<float>();
  tb.blocks = blocks.const_data_ptr<int32_t>();
  tb.row_ids = row_ids.const_data_ptr<int32_t>();
  tb.seq_lens = seq_lens.const_data_ptr<int32_t>();
  tb.stats = reinterpret_cast<unsigned long long*>(stats.data_ptr<int64_t>());
  tb.layer = static_cast<int>(layer);
  tb.num_layers = static_cast<int>(tags.size(1));
  tb.slots = slots;
  tb.blocks_per_id = static_cast<int>(blocks.size(1));
  tb.hash_bits = hash_bits_for(slots);
  tb.policy = static_cast<int>(policy);
  tb.log2_decay = static_cast<float>(log2_decay);
  return tb;
}

DetectArgs make_detect_args(const torch::Tensor& topk,
                            const torch::Tensor& block_table,
                            const torch::Tensor& token_to_req,
                            const torch::Tensor& is_valid,
                            const std::optional<torch::Tensor>& page_out,
                            const std::optional<torch::Tensor>& local_out,
                            const std::optional<torch::Tensor>& remote_out,
                            const torch::Tensor& mask_out,
                            const torch::Tensor& global_out,
                            const torch::Tensor& len_out, int64_t page_block,
                            const std::optional<torch::Tensor>& cand_out) {
  check_detect_args(topk, block_table, token_to_req, is_valid, page_out,
                    local_out, remote_out, mask_out, global_out, len_out,
                    page_block);
  DetectArgs a;
  a.cand_out = nullptr;
  if (cand_out.has_value()) {
    const torch::Tensor& cand = *cand_out;
    TORCH_CHECK(cand.is_cuda() && cand.is_contiguous() &&
                    cand.scalar_type() == torch::kInt32 && cand.dim() == 2 &&
                    cand.size(0) >= topk.size(0) &&
                    cand.size(1) == topk.size(1),
                "cand_out must be a contiguous CUDA int32 [tokens, width] "
                "workspace");
    a.cand_out = cand.data_ptr<int32_t>();
  }
  a.topk = topk.const_data_ptr<int32_t>();
  a.block_table = block_table.const_data_ptr<int32_t>();
  a.token_to_req = token_to_req.const_data_ptr<int32_t>();
  a.is_valid = reinterpret_cast<const uint8_t*>(is_valid.const_data_ptr());
  a.page_out = page_out.has_value() ? page_out->data_ptr<int32_t>() : nullptr;
  a.local_out =
      local_out.has_value() ? local_out->data_ptr<int32_t>() : nullptr;
  a.remote_out =
      remote_out.has_value() ? remote_out->data_ptr<int32_t>() : nullptr;
  a.mask_out = mask_out.data_ptr<uint8_t>();
  a.global_out = global_out.data_ptr<int32_t>();
  a.len_out = len_out.data_ptr<int32_t>();
  a.width = static_cast<int>(topk.size(1));
  a.max_pages = static_cast<int>(block_table.size(1));
  a.block_table_stride = block_table.stride(0);
  a.topk_stride = topk.stride(0);
  a.page_block = static_cast<int>(page_block);
  return a;
}

size_t detect_smem_bytes(const TokbufArgs& tb) {
  return (static_cast<size_t>(1) << tb.hash_bits) *
         (sizeof(int32_t) + sizeof(int16_t));
}

void ukv_detect_compact_global(
    const torch::Tensor& topk, const torch::Tensor& block_table,
    const torch::Tensor& token_to_req, const torch::Tensor& is_valid,
    const torch::Tensor& page_out, const torch::Tensor& local_out,
    const torch::Tensor& remote_out, const torch::Tensor& mask_out,
    const torch::Tensor& global_out, const torch::Tensor& len_out,
    int64_t page_block) {
  const DetectArgs a = make_detect_args(
      topk, block_table, token_to_req, is_valid, page_out, local_out,
      remote_out, mask_out, global_out, len_out, page_block, std::nullopt);
  const int num_tokens = static_cast<int>(topk.size(0));
  if (num_tokens == 0) {
    return;
  }
  launch_detect<false>(a, TokbufArgs{}, num_tokens, 0,
                       at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "detect kernel launch failed");
}

void ukv_detect_compact_global_tokbuf(
    const torch::Tensor& topk, const torch::Tensor& block_table,
    const torch::Tensor& token_to_req, const torch::Tensor& is_valid,
    const torch::Tensor& page_out, const torch::Tensor& local_out,
    const torch::Tensor& remote_out, const torch::Tensor& mask_out,
    const torch::Tensor& global_out, const torch::Tensor& len_out,
    int64_t page_block, const torch::Tensor& tags, const torch::Tensor& last,
    const torch::Tensor& score, const torch::Tensor& blocks,
    const torch::Tensor& row_ids, const torch::Tensor& seq_lens,
    const torch::Tensor& stats, int64_t layer, int64_t policy,
    double log2_decay, const std::optional<torch::Tensor>& cand_out) {
  const DetectArgs a = make_detect_args(
      topk, block_table, token_to_req, is_valid, page_out, local_out,
      remote_out, mask_out, global_out, len_out, page_block, cand_out);
  const TokbufArgs tb =
      make_tokbuf_args(tags, last, score, blocks, row_ids, seq_lens, stats,
                       layer, policy, log2_decay, page_block);
  const int num_tokens = static_cast<int>(topk.size(0));
  if (num_tokens == 0) {
    return;
  }
  launch_detect<true>(a, tb, num_tokens, detect_smem_bytes(tb),
                      at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess,
              "token-buffer detect kernel launch failed");
}

void check_i32_buffer(const torch::Tensor& t, int64_t numel, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() &&
                  t.scalar_type() == torch::kInt32 && t.numel() >= numel,
              name, " must be a contiguous CUDA int32 buffer of at least ",
              numel, " entries");
}

MarkArgs make_mark_args(const torch::Tensor& topk,
                        const torch::Tensor& token_to_request,
                        int64_t num_requests, int64_t page_stride,
                        const torch::Tensor& bitmap,
                        const std::optional<torch::Tensor>& row_masks,
                        const std::optional<torch::Tensor>& selected_counts,
                        int64_t control_ptr, bool flush_all, int64_t page_block,
                        const std::optional<torch::Tensor>& selected) {
  TORCH_CHECK(num_requests > 0 && num_requests <= UKV_MAX_BATCH_REQUESTS,
              "num_requests must be in (0, ", UKV_MAX_BATCH_REQUESTS, "]");
  TORCH_CHECK(page_stride >= 32 && page_stride % 32 == 0 &&
                  page_stride <= UKV_MAX_PAGES_PER_REQUEST,
              "page_stride must be a multiple of 32 in [32, ",
              UKV_MAX_PAGES_PER_REQUEST, "]");
  TORCH_CHECK(topk.size(0) > 0, "the fused mark needs at least one row");
  check_i32_buffer(token_to_request, topk.size(0), "token_to_request");
  check_i32_buffer(bitmap, num_requests * page_stride / 32, "bitmap");
  MarkArgs m;
  m.token_to_request = token_to_request.const_data_ptr<int32_t>();
  m.bitmap = reinterpret_cast<uint32_t*>(bitmap.data_ptr<int32_t>());
  m.selected = nullptr;
  if (selected.has_value()) {
    check_i32_buffer(*selected, num_requests * page_stride / 32, "selected");
    m.selected = reinterpret_cast<uint32_t*>(selected->data_ptr<int32_t>());
  }
  m.row_masks = nullptr;
  if (row_masks.has_value()) {
    TORCH_CHECK(row_masks->is_cuda() && row_masks->is_contiguous() &&
                    row_masks->scalar_type() == torch::kInt64 &&
                    row_masks->numel() >= num_requests * page_stride,
                "row_masks must be a contiguous CUDA int64 [requests, "
                "page_stride] accumulator");
    TORCH_CHECK(page_block <= 64, "row masks need pages of at most 64 rows");
    m.row_masks =
        reinterpret_cast<unsigned long long*>(row_masks->data_ptr<int64_t>());
  }
  m.selected_counts = nullptr;
  if (selected_counts.has_value()) {
    check_i32_buffer(*selected_counts, num_requests * page_stride,
                     "selected_counts");
    m.selected_counts =
        reinterpret_cast<uint32_t*>(selected_counts->data_ptr<int32_t>());
  }
  m.control = reinterpret_cast<FetchControl*>(control_ptr);
  m.num_requests = static_cast<int>(num_requests);
  m.page_stride = static_cast<int>(page_stride);
  m.flush_all = flush_all;
  return m;
}

void ensure_dynamic_smem(const void* kernel, size_t smem, int device) {
  if (smem <= 48 * 1024) {
    return;
  }
  static std::mutex mu;
  static std::map<std::pair<int, const void*>, size_t> configured;
  std::lock_guard<std::mutex> lock(mu);
  auto& current = configured[{device, kernel}];
  if (current >= smem) {
    return;
  }
  int max_optin = 0;
  TORCH_CHECK(cudaDeviceGetAttribute(&max_optin,
                                     cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                     device) == cudaSuccess,
              "failed to query opt-in shared memory limit");
  TORCH_CHECK(smem <= static_cast<size_t>(max_optin), "detect_mark needs ",
              smem, " bytes of shared memory (device limit ", max_optin, ")");
  TORCH_CHECK(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(smem)) == cudaSuccess,
      "failed to configure detect_mark dynamic shared memory");
  current = smem;
}

template <bool kTokbuf>
void launch_detect_mark(const DetectArgs& a, const TokbufArgs& tb,
                        const MarkArgs& m, int num_tokens) {
  const bool bitmask_only =
      (m.selected_counts == nullptr && m.selected == nullptr);
  const bool write_pages = (a.page_out != nullptr || a.local_out != nullptr ||
                            a.remote_out != nullptr);
  const size_t mark_smem =
      bitmask_only ? static_cast<size_t>(m.page_stride / 32) * sizeof(uint32_t)
                   : static_cast<size_t>(m.page_stride) * sizeof(uint32_t);
  const size_t smem = (kTokbuf ? detect_smem_bytes(tb) : 0) + mark_smem;
  int device = 0;
  TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess, "cudaGetDevice failed");
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (bitmask_only) {
    auto launch_bm = [&](auto tag_blk, auto tag_wp, auto tag_pb) {
      constexpr int kBlk = decltype(tag_blk)::value;
      constexpr bool kWp = decltype(tag_wp)::value;
      constexpr int kPb = decltype(tag_pb)::value;
      ensure_dynamic_smem(
          reinterpret_cast<const void*>(
              &ukv_detect_mark_bitmask_kernel<kTokbuf, kBlk, kWp, kPb>),
          smem, device);
      ukv_detect_mark_bitmask_kernel<kTokbuf, kBlk, kWp, kPb>
          <<<num_tokens, kBlk, smem, stream>>>(a, tb, m);
    };
    if (a.width >= kWideMinWidth) {
      if (write_pages) {
        if (a.page_block == 16) {
          launch_bm(std::integral_constant<int, kWideThreads>{},
                    std::true_type{}, std::integral_constant<int, 16>{});
        } else {
          launch_bm(std::integral_constant<int, kWideThreads>{},
                    std::true_type{}, std::integral_constant<int, 0>{});
        }
      } else {
        if (a.page_block == 16) {
          launch_bm(std::integral_constant<int, kWideThreads>{},
                    std::false_type{}, std::integral_constant<int, 16>{});
        } else {
          launch_bm(std::integral_constant<int, kWideThreads>{},
                    std::false_type{}, std::integral_constant<int, 0>{});
        }
      }
    } else {
      if (write_pages) {
        if (a.page_block == 16) {
          launch_bm(std::integral_constant<int, kThreads>{}, std::true_type{},
                    std::integral_constant<int, 16>{});
        } else {
          launch_bm(std::integral_constant<int, kThreads>{}, std::true_type{},
                    std::integral_constant<int, 0>{});
        }
      } else {
        if (a.page_block == 16) {
          launch_bm(std::integral_constant<int, kThreads>{}, std::false_type{},
                    std::integral_constant<int, 16>{});
        } else {
          launch_bm(std::integral_constant<int, kThreads>{}, std::false_type{},
                    std::integral_constant<int, 0>{});
        }
      }
    }
  } else if (a.width >= kWideMinWidth) {
    ensure_dynamic_smem(reinterpret_cast<const void*>(
                            &ukv_detect_mark_kernel<kTokbuf, kWideThreads>),
                        smem, device);
    ukv_detect_mark_kernel<kTokbuf, kWideThreads>
        <<<num_tokens, kWideThreads, smem, stream>>>(a, tb, m);
  } else {
    ensure_dynamic_smem(reinterpret_cast<const void*>(
                            &ukv_detect_mark_kernel<kTokbuf, kThreads>),
                        smem, device);
    ukv_detect_mark_kernel<kTokbuf, kThreads>
        <<<num_tokens, kThreads, smem, stream>>>(a, tb, m);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess,
              "detect_mark kernel launch failed");
}

// detect_compact_global plus the peer-fetch mark of the same selection (see
// MarkArgs): the publish's bitmap, row masks and selected counts.
void ukv_detect_mark(
    const torch::Tensor& topk, const torch::Tensor& block_table,
    const torch::Tensor& token_to_req, const torch::Tensor& is_valid,
    const std::optional<torch::Tensor>& page_out,
    const std::optional<torch::Tensor>& local_out,
    const std::optional<torch::Tensor>& remote_out,
    const torch::Tensor& mask_out, const torch::Tensor& global_out,
    const torch::Tensor& len_out, int64_t page_block,
    const torch::Tensor& token_to_request, int64_t num_requests,
    int64_t page_stride, const torch::Tensor& bitmap,
    const std::optional<torch::Tensor>& row_masks,
    const std::optional<torch::Tensor>& selected_counts, int64_t control_ptr,
    bool flush_all, const std::optional<torch::Tensor>& selected) {
  const DetectArgs a = make_detect_args(
      topk, block_table, token_to_req, is_valid, page_out, local_out,
      remote_out, mask_out, global_out, len_out, page_block, std::nullopt);
  const MarkArgs m = make_mark_args(
      topk, token_to_request, num_requests, page_stride, bitmap, row_masks,
      selected_counts, control_ptr, flush_all, page_block, selected);
  launch_detect_mark<false>(a, TokbufArgs{}, m, static_cast<int>(topk.size(0)));
}

void ukv_detect_mark_tokbuf(
    const torch::Tensor& topk, const torch::Tensor& block_table,
    const torch::Tensor& token_to_req, const torch::Tensor& is_valid,
    const std::optional<torch::Tensor>& page_out,
    const std::optional<torch::Tensor>& local_out,
    const std::optional<torch::Tensor>& remote_out,
    const torch::Tensor& mask_out, const torch::Tensor& global_out,
    const torch::Tensor& len_out, int64_t page_block, const torch::Tensor& tags,
    const torch::Tensor& last, const torch::Tensor& score,
    const torch::Tensor& blocks, const torch::Tensor& row_ids,
    const torch::Tensor& seq_lens, const torch::Tensor& stats, int64_t layer,
    int64_t policy, double log2_decay, const torch::Tensor& token_to_request,
    int64_t num_requests, int64_t page_stride, const torch::Tensor& bitmap,
    const std::optional<torch::Tensor>& row_masks,
    const std::optional<torch::Tensor>& selected_counts, int64_t control_ptr,
    bool flush_all, const std::optional<torch::Tensor>& cand_out,
    const std::optional<torch::Tensor>& selected) {
  const DetectArgs a = make_detect_args(
      topk, block_table, token_to_req, is_valid, page_out, local_out,
      remote_out, mask_out, global_out, len_out, page_block, cand_out);
  const TokbufArgs tb =
      make_tokbuf_args(tags, last, score, blocks, row_ids, seq_lens, stats,
                       layer, policy, log2_decay, page_block);
  const MarkArgs m = make_mark_args(
      topk, token_to_request, num_requests, page_stride, bitmap, row_masks,
      selected_counts, control_ptr, flush_all, page_block, selected);
  launch_detect_mark<true>(a, tb, m, static_cast<int>(topk.size(0)));
}

void check_paged_cache(const torch::Tensor& cache, const char* name,
                       int64_t page_block, int64_t token_bytes) {
  TORCH_CHECK(cache.is_cuda() && cache.scalar_type() == torch::kUInt8 &&
                  cache.dim() == 3,
              name, " must be a CUDA uint8 [blocks, page_block, ", token_bytes,
              "] view");
  TORCH_CHECK(cache.size(1) == page_block && cache.size(2) == token_bytes, name,
              " must be shaped [blocks, ", page_block, ", ", token_bytes, "]");
  TORCH_CHECK(cache.stride(2) == 1 && cache.stride(1) == token_bytes, name,
              " pages must be dense");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0 &&
                  cache.stride(0) % 16 == 0,
              name, " pages must be 16-byte aligned");
}

FillArgs make_fill_args(
    const torch::Tensor& topk, const torch::Tensor& is_remote,
    const torch::Tensor& remote_indices, const torch::Tensor& remote_lens,
    const torch::Tensor& block_table, const torch::Tensor& token_to_req,
    const torch::Tensor& is_valid, const torch::Tensor& kv_cache,
    const torch::Tensor& staging_cache, int64_t page_block, int slots,
    int64_t value_bytes, int64_t scale_bytes) {
  // Value rows copy as 16-byte vectors, scale rows as 8-byte ones.
  TORCH_CHECK(value_bytes > 0 && value_bytes % 16 == 0,
              "value_bytes must be a positive multiple of 16, got ",
              value_bytes);
  TORCH_CHECK(scale_bytes >= 0 && scale_bytes % 8 == 0,
              "scale_bytes must be a non-negative multiple of 8, got ",
              scale_bytes);
  check_i32_2d(topk, "topk");
  TORCH_CHECK(is_remote.is_cuda() && is_remote.dim() == 2 &&
                  is_remote.element_size() == 1 && is_remote.stride(1) == 1,
              "is_remote must be a CUDA 1-byte [tokens, width] tensor");
  check_i32_2d(remote_indices, "remote_indices");
  TORCH_CHECK(remote_lens.is_cuda() && remote_lens.is_contiguous() &&
                  remote_lens.scalar_type() == torch::kInt32,
              "remote_lens must be a contiguous CUDA int32 tensor");
  check_i32_2d(block_table, "block_table");
  TORCH_CHECK(token_to_req.is_cuda() && token_to_req.is_contiguous() &&
                  token_to_req.scalar_type() == torch::kInt32,
              "token_to_req must be a contiguous CUDA int32 tensor");
  TORCH_CHECK(is_valid.is_cuda() && is_valid.is_contiguous() &&
                  is_valid.element_size() == 1,
              "is_valid must be a contiguous CUDA 1-byte tensor");
  check_paged_cache(kv_cache, "kv_cache", page_block,
                    value_bytes + scale_bytes);
  check_paged_cache(staging_cache, "staging_cache", page_block,
                    value_bytes + scale_bytes);
  const int num_tokens = static_cast<int>(topk.size(0));
  const int width = static_cast<int>(topk.size(1));
  TORCH_CHECK(is_remote.size(0) >= num_tokens && is_remote.size(1) >= width &&
                  remote_indices.size(0) >= num_tokens &&
                  remote_indices.size(1) >= width &&
                  remote_lens.numel() >= num_tokens &&
                  is_valid.numel() >= num_tokens,
              "fill inputs must cover every token row");
  // The fill packs two per-row column counts into one 32-bit scan word.
  TORCH_CHECK(width < (1 << 15), "fill top-k width must be below 32768");
  FillArgs f;
  f.num_rows = num_tokens;
  f.num_mapped_rows = static_cast<int>(token_to_req.numel());
  f.topk = topk.const_data_ptr<int32_t>();
  f.topk_stride = topk.stride(0);
  f.is_remote = reinterpret_cast<const uint8_t*>(is_remote.const_data_ptr());
  f.mask_stride = is_remote.stride(0);
  f.remote_indices = remote_indices.const_data_ptr<int32_t>();
  f.remote_stride = remote_indices.stride(0);
  f.remote_lens = remote_lens.const_data_ptr<int32_t>();
  f.block_table = block_table.const_data_ptr<int32_t>();
  f.block_table_stride = block_table.stride(0);
  f.max_pages = static_cast<int>(block_table.size(1));
  f.token_to_req = token_to_req.const_data_ptr<int32_t>();
  f.is_valid = reinterpret_cast<const uint8_t*>(is_valid.const_data_ptr());
  f.width = width;
  f.page_block = static_cast<int>(page_block);
  f.value_bytes = static_cast<int>(value_bytes);
  f.scale_bytes = static_cast<int>(scale_bytes);
  f.kv_base = reinterpret_cast<uint8_t*>(kv_cache.data_ptr());
  f.kv_block_stride = kv_cache.stride(0);
  f.staging_base =
      reinterpret_cast<const uint8_t*>(staging_cache.const_data_ptr());
  f.staging_block_stride = staging_cache.stride(0);
  f.sort_size = 2;
  while (f.sort_size < slots) {
    f.sort_size <<= 1;
  }
  return f;
}

size_t fill_smem_bytes(const FillArgs& f, int slots) {
  return static_cast<size_t>(slots) *
             (sizeof(int32_t) * 2 + sizeof(float) + 1) +
         static_cast<size_t>(f.sort_size) * (sizeof(float) + sizeof(int32_t)) +
         static_cast<size_t>(f.width) * sizeof(int32_t) * 2;
}

void ukv_tokbuf_fill(
    const torch::Tensor& topk, const torch::Tensor& is_remote,
    const torch::Tensor& remote_indices, const torch::Tensor& remote_lens,
    const torch::Tensor& block_table, const torch::Tensor& token_to_req,
    const torch::Tensor& is_valid, const torch::Tensor& kv_cache,
    const torch::Tensor& staging_cache, int64_t page_block,
    const torch::Tensor& tags, const torch::Tensor& last,
    const torch::Tensor& score, const torch::Tensor& blocks,
    const torch::Tensor& row_ids, const torch::Tensor& seq_lens,
    const torch::Tensor& stats, int64_t layer, int64_t policy,
    double log2_decay, int64_t side_stream, int64_t fork_event,
    int64_t done_event, int64_t value_bytes, int64_t scale_bytes) {
  const TokbufArgs tb =
      make_tokbuf_args(tags, last, score, blocks, row_ids, seq_lens, stats,
                       layer, policy, log2_decay, page_block);
  const FillArgs f =
      make_fill_args(topk, is_remote, remote_indices, remote_lens, block_table,
                     token_to_req, is_valid, kv_cache, staging_cache,
                     page_block, tb.slots, value_bytes, scale_bytes);
  const int num_tokens = static_cast<int>(topk.size(0));
  TORCH_CHECK(side_stream == 0 || fork_event != 0,
              "a side-stream fill needs a fork event");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (side_stream != 0) {
    // Fork even for an empty batch: done_event must still trail the work
    // queued on the current stream so far.
    const cudaStream_t current = stream;
    stream = reinterpret_cast<cudaStream_t>(side_stream);
    const auto fork = reinterpret_cast<cudaEvent_t>(fork_event);
    TORCH_CHECK(cudaEventRecord(fork, current) == cudaSuccess,
                "fork event record failed");
    TORCH_CHECK(cudaStreamWaitEvent(stream, fork, 0) == cudaSuccess,
                "side-stream fork wait failed");
  }
  if (num_tokens > 0) {
    const size_t smem = fill_smem_bytes(f, tb.slots);
    if (f.sort_size > kFillThreads) {
      ukv_tokbuf_fill_kernel<kWideFillThreads>
          <<<num_tokens, kWideFillThreads, smem, stream>>>(f, tb);
    } else {
      ukv_tokbuf_fill_kernel<kFillThreads>
          <<<num_tokens, kFillThreads, smem, stream>>>(f, tb);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                "token-buffer fill kernel launch failed");
  }
  if (done_event != 0) {
    TORCH_CHECK(cudaEventRecord(reinterpret_cast<cudaEvent_t>(done_event),
                                stream) == cudaSuccess,
                "fill done event record failed");
  }
}

// The next layer's token-buffer detect and the previous layer's deferred
// fill in one launch. The fill shares the step metadata (token_to_req,
// is_valid, seq_lens, row_ids) and the directory tensors with the detect.
void ukv_detect_fill_tokbuf(
    const torch::Tensor& topk, const torch::Tensor& block_table,
    const torch::Tensor& token_to_req, const torch::Tensor& is_valid,
    const torch::Tensor& page_out, const torch::Tensor& local_out,
    const torch::Tensor& remote_out, const torch::Tensor& mask_out,
    const torch::Tensor& global_out, const torch::Tensor& len_out,
    int64_t page_block, const torch::Tensor& tags, const torch::Tensor& last,
    const torch::Tensor& score, const torch::Tensor& blocks,
    const torch::Tensor& row_ids, const torch::Tensor& seq_lens,
    const torch::Tensor& stats, int64_t layer, int64_t policy,
    double log2_decay, const std::optional<torch::Tensor>& cand_out,
    const torch::Tensor& fill_topk, const torch::Tensor& fill_is_remote,
    const torch::Tensor& fill_remote_indices,
    const torch::Tensor& fill_remote_lens,
    const torch::Tensor& fill_block_table, const torch::Tensor& fill_kv_cache,
    const torch::Tensor& fill_staging_cache, int64_t fill_layer,
    int64_t fill_value_bytes, int64_t fill_scale_bytes) {
  const DetectArgs d = make_detect_args(
      topk, block_table, token_to_req, is_valid, page_out, local_out,
      remote_out, mask_out, global_out, len_out, page_block, cand_out);
  const TokbufArgs detect_tb =
      make_tokbuf_args(tags, last, score, blocks, row_ids, seq_lens, stats,
                       layer, policy, log2_decay, page_block);
  const TokbufArgs fill_tb =
      make_tokbuf_args(tags, last, score, blocks, row_ids, seq_lens, stats,
                       fill_layer, policy, log2_decay, page_block);
  TORCH_CHECK(fill_layer != layer,
              "a merged detect/fill must target two different layers");
  const FillArgs f =
      make_fill_args(fill_topk, fill_is_remote, fill_remote_indices,
                     fill_remote_lens, fill_block_table, token_to_req, is_valid,
                     fill_kv_cache, fill_staging_cache, page_block,
                     fill_tb.slots, fill_value_bytes, fill_scale_bytes);
  TORCH_CHECK(
      static_cast<int>(topk.size(1)) <= kFillThreads * kMaxColsPerThread,
      "top-k width exceeds the merged detect's per-row maximum");
  const int detect_rows = static_cast<int>(topk.size(0));
  const int fill_rows = static_cast<int>(fill_topk.size(0));
  if (detect_rows + fill_rows == 0) {
    return;
  }
  const size_t smem =
      std::max(detect_smem_bytes(detect_tb), fill_smem_bytes(f, fill_tb.slots));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  ukv_tokbuf_detect_fill_kernel<<<detect_rows + fill_rows, kFillThreads, smem,
                                  stream>>>(d, detect_tb, detect_rows, f,
                                            fill_tb);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess,
              "merged token-buffer detect/fill kernel launch failed");
}

// Order the current stream behind a raw CUDA event (one host call per join).
void ukv_wait_event(int64_t event) {
  TORCH_CHECK(event != 0, "wait_event needs a created CUDA event");
  TORCH_CHECK(cudaStreamWaitEvent(at::cuda::getCurrentCUDAStream(),
                                  reinterpret_cast<cudaEvent_t>(event),
                                  0) == cudaSuccess,
              "cudaStreamWaitEvent failed");
}

template <uint32_t TopK, uint32_t CS>
void ukv_launch_coop_topk_cluster(
    vllm::cooperative::CooperativeTopKParams<TopK>& params, size_t smem,
    cudaStream_t stream) {
  namespace ct = vllm::cooperative;
  namespace hist4096 = vllm::topk_histogram_4096;
  auto kernel = []() {
    if constexpr (CS == 8) {
      return &ct::cooperative_topk_cs8<TopK>;
    } else {
      static_assert(CS == 4, "unsupported CS");
      return &ct::cooperative_topk_cs4<TopK>;
    }
  }();
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       smem);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(params.num_rows, CS);
  cfg.blockDim = dim3(hist4096::kBlockSize);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim = {1, CS, 1};
  cfg.numAttrs = 1;
  cfg.attrs = attrs;
  cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, params);
  TORCH_CHECK(err == cudaSuccess, "ukv_cooperative_topk_pdl launch failed: ",
              cudaGetErrorString(err));
}

template <uint32_t TopK>
void ukv_launch_coop_topk_impl(const torch::Tensor& logits,
                               const torch::Tensor& lengths,
                               torch::Tensor& output,
                               torch::Tensor& workspace) {
  namespace ct = vllm::cooperative;
  namespace hist4096 = vllm::topk_histogram_4096;
  const int64_t num_rows = logits.size(0);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const uint32_t stride = static_cast<uint32_t>(logits.stride(0));
  TORCH_CHECK(num_rows <= 32, "cooperative_topk_pdl supports <=32 rows");
  TORCH_CHECK(stride % 4 == 0, "cooperative_topk_pdl requires stride % 4 == 0");
  ct::CooperativeTopKParams<TopK> params;
  params.input = logits.const_data_ptr<float>();
  params.output = output.data_ptr<int32_t>();
  params.lengths = lengths.const_data_ptr<int32_t>();
  params.num_rows = static_cast<uint32_t>(num_rows);
  params.stride = stride;
  params.tie_ws =
      reinterpret_cast<hist4096::Tie*>(workspace.data_ptr<uint8_t>());
  if (num_rows <= 8) {
    ukv_launch_coop_topk_cluster<TopK, 8>(params, ct::kSmemSize8, stream);
  } else {
    ukv_launch_coop_topk_cluster<TopK, 4>(params, ct::kSmemSize4, stream);
  }
}

void ukv_cooperative_topk_pdl(const torch::Tensor& logits,
                              const torch::Tensor& lengths,
                              torch::Tensor& output, torch::Tensor& workspace,
                              int64_t k) {
  TORCH_CHECK(logits.is_cuda() && lengths.is_cuda() && output.is_cuda() &&
                  workspace.is_cuda(),
              "cooperative_topk_pdl inputs must be CUDA tensors");
  TORCH_CHECK(lengths.is_contiguous() && lengths.scalar_type() == torch::kInt32 &&
                  (lengths.dim() == 1 || lengths.dim() == 2) &&
                  lengths.numel() == logits.size(0),
              "cooperative_topk_pdl requires contiguous int32 1D/2D lengths "
              "matching logits.size(0)");
  TORCH_CHECK(k == 512 || k == 1024 || k == 2048,
              "cooperative_topk_pdl supports k in {512, 1024, 2048}");
  if (k == 512) {
    ukv_launch_coop_topk_impl<512>(logits, lengths, output, workspace);
  } else if (k == 1024) {
    ukv_launch_coop_topk_impl<1024>(logits, lengths, output, workspace);
  } else {
    ukv_launch_coop_topk_impl<2048>(logits, lengths, output, workspace);
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Unified KV split-attention detect/compact/resolve kernel";
  m.def("detect_compact_global", &ukv_detect_compact_global, py::arg("topk"),
        py::arg("block_table"), py::arg("token_to_req"), py::arg("is_valid"),
        py::arg("page_out"), py::arg("local_out"), py::arg("remote_out"),
        py::arg("mask_out"), py::arg("global_out"), py::arg("len_out"),
        py::arg("page_block"));
  m.def("detect_compact_global_tokbuf", &ukv_detect_compact_global_tokbuf,
        py::arg("topk"), py::arg("block_table"), py::arg("token_to_req"),
        py::arg("is_valid"), py::arg("page_out"), py::arg("local_out"),
        py::arg("remote_out"), py::arg("mask_out"), py::arg("global_out"),
        py::arg("len_out"), py::arg("page_block"), py::arg("tags"),
        py::arg("last"), py::arg("score"), py::arg("blocks"),
        py::arg("row_ids"), py::arg("seq_lens"), py::arg("stats"),
        py::arg("layer"), py::arg("policy"), py::arg("log2_decay"),
        py::arg("cand_out") = py::none());
  m.def("detect_mark", &ukv_detect_mark, py::arg("topk"),
        py::arg("block_table"), py::arg("token_to_req"), py::arg("is_valid"),
        py::arg("page_out"), py::arg("local_out"), py::arg("remote_out"),
        py::arg("mask_out"), py::arg("global_out"), py::arg("len_out"),
        py::arg("page_block"), py::arg("token_to_request"),
        py::arg("num_requests"), py::arg("page_stride"), py::arg("bitmap"),
        py::arg("row_masks"), py::arg("selected_counts"),
        py::arg("control_ptr"), py::arg("flush_all"),
        py::arg("selected") = py::none());
  m.def("detect_mark_tokbuf", &ukv_detect_mark_tokbuf, py::arg("topk"),
        py::arg("block_table"), py::arg("token_to_req"), py::arg("is_valid"),
        py::arg("page_out"), py::arg("local_out"), py::arg("remote_out"),
        py::arg("mask_out"), py::arg("global_out"), py::arg("len_out"),
        py::arg("page_block"), py::arg("tags"), py::arg("last"),
        py::arg("score"), py::arg("blocks"), py::arg("row_ids"),
        py::arg("seq_lens"), py::arg("stats"), py::arg("layer"),
        py::arg("policy"), py::arg("log2_decay"), py::arg("token_to_request"),
        py::arg("num_requests"), py::arg("page_stride"), py::arg("bitmap"),
        py::arg("row_masks"), py::arg("selected_counts"),
        py::arg("control_ptr"), py::arg("flush_all"),
        py::arg("cand_out") = py::none(), py::arg("selected") = py::none());
  m.def("tokbuf_fill", &ukv_tokbuf_fill, py::arg("topk"), py::arg("is_remote"),
        py::arg("remote_indices"), py::arg("remote_lens"),
        py::arg("block_table"), py::arg("token_to_req"), py::arg("is_valid"),
        py::arg("kv_cache"), py::arg("staging_cache"), py::arg("page_block"),
        py::arg("tags"), py::arg("last"), py::arg("score"), py::arg("blocks"),
        py::arg("row_ids"), py::arg("seq_lens"), py::arg("stats"),
        py::arg("layer"), py::arg("policy"), py::arg("log2_decay"),
        py::arg("side_stream") = 0, py::arg("fork_event") = 0,
        py::arg("done_event") = 0, py::arg("value_bytes") = kValueBytes,
        py::arg("scale_bytes") = kScaleBytes);
  m.def("detect_fill_tokbuf", &ukv_detect_fill_tokbuf, py::arg("topk"),
        py::arg("block_table"), py::arg("token_to_req"), py::arg("is_valid"),
        py::arg("page_out"), py::arg("local_out"), py::arg("remote_out"),
        py::arg("mask_out"), py::arg("global_out"), py::arg("len_out"),
        py::arg("page_block"), py::arg("tags"), py::arg("last"),
        py::arg("score"), py::arg("blocks"), py::arg("row_ids"),
        py::arg("seq_lens"), py::arg("stats"), py::arg("layer"),
        py::arg("policy"), py::arg("log2_decay"), py::arg("cand_out"),
        py::arg("fill_topk"), py::arg("fill_is_remote"),
        py::arg("fill_remote_indices"), py::arg("fill_remote_lens"),
        py::arg("fill_block_table"), py::arg("fill_kv_cache"),
        py::arg("fill_staging_cache"), py::arg("fill_layer"),
        py::arg("fill_value_bytes") = kValueBytes,
        py::arg("fill_scale_bytes") = kScaleBytes);
  m.def("wait_event", &ukv_wait_event, py::arg("event"));
  m.def("cooperative_topk_pdl", &ukv_cooperative_topk_pdl, py::arg("logits"),
        py::arg("lengths"), py::arg("output"), py::arg("workspace"),
        py::arg("k"));
  // tokbuf_fill fills each request once, however many rows it has.
  m.attr("tokbuf_fill_per_request") = true;
}
