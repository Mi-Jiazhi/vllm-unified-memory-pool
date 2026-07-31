/**
 * lserve_tma_fetch.cu — GPU-native TMA remote KV page fetch for LServe
 * Unified KV Pool.
 *
 * Kernels:
 *   1. detect_misses_kernel: scan decode block tables for remote pages
 *   2. fire_and_wait_kernel: signal prefill + poll completion
 *   3. prefill_persistent_gather_kernel: TMA gather+store pipeline (4 SMs)
 *   4. build_pointer_table_kernel: replace remote block IDs with staging ptrs
 *
 * Reference: .sisyphus/test/sparse_attn_persistent_tma.cu
 * Key deadlock fixes vs initial draft:
 *   - Signal is NOT cleared until the LAST block finishes (prevents page loss)
 *   - Per-block s_last_tag prevents re-entry by fast blocks
 *   - Thread 0 reads signal and broadcasts via shared memory (__syncthreads)
 *   - Proper TMA mbarrier + double-buffer pipeline
 *
 * Requires: sm_90 (Hopper), NVLink peer access enabled.
 */

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <torch/extension.h>
#include <pybind11/stl.h>

#include <ATen/cuda/CUDAContext.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Error checking macros (following reference pattern)
// ---------------------------------------------------------------------------

#define CHECK_CUDA(call)                                                       \
    do {                                                                        \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(_e));                                    \
            TORCH_CHECK(false, "CUDA error: ", cudaGetErrorString(_e));         \
        }                                                                      \
    } while (0)

#define CHECK_CU(call)                                                         \
    do {                                                                        \
        CUresult _e = (call);                                                  \
        if (_e != CUDA_SUCCESS) {                                              \
            const char* err = "unknown";                                        \
            cuGetErrorString(_e, &err);                                         \
            fprintf(stderr, "CUDA driver error %s:%d: %s\n", __FILE__,         \
                    __LINE__, err);                                             \
            TORCH_CHECK(false, "CUDA driver error: ", err);                    \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Compile-time constants
// ---------------------------------------------------------------------------

constexpr int MAX_BATCH_SIZE = 256;
constexpr int MAX_PK_SLOTS = 256;
constexpr int MAX_KV_GROUPS = 32;
constexpr int MAX_TOTAL_MISS_PAGES = 4096;
constexpr int TILE_R = 16;
constexpr int TILE_C = 224;  // bytes per row in uint8 view (GCD of common page sizes / 16)
constexpr uint32_t TILE_BYTES = TILE_R * TILE_C * sizeof(uint8_t);  // 3584B
constexpr int MAX_TMA_BOX_ROWS = 256;
constexpr int32_t REMOTE_BLOCK_ID = -1;
constexpr int PERSISTENT_NUM_SMS = 4;
constexpr int PERSISTENT_BLOCK_THREADS = 128;
constexpr int DEFAULT_TIMEOUT_ITERS = 100000;

enum class PeerStoreMode : int32_t {
    ThreadStore = 0,
    TmaStore = 1,
    TmaPageStore = 2,
};

// CUDA stream priorities are numerically inverted: lower values mean higher
// priority. Keep the previous high-priority behavior by default, but allow
// experiments that de-prioritize the resident service kernel.
int lserve_pk_stream_priority(int least_prio, int greatest_prio) {
    const char* env = std::getenv("LSERVE_TMA_FETCH_STREAM_PRIORITY");
    std::string mode = env == nullptr ? "high" : env;
    std::transform(mode.begin(), mode.end(), mode.begin(),
                   [](unsigned char c) { return std::tolower(c); });

    if (mode == "high" || mode == "greatest") {
        return greatest_prio;
    }
    if (mode == "low" || mode == "least") {
        return least_prio;
    }
    if (mode == "default" || mode == "normal") {
        return 0;
    }
    TORCH_CHECK(false,
                "Invalid LSERVE_TMA_FETCH_STREAM_PRIORITY=", mode,
                ". Expected one of: high, default, low.");
}

void create_lserve_pk_stream(cudaStream_t* stream) {
    int least_prio = 0;
    int greatest_prio = 0;
    CHECK_CUDA(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    const int priority = lserve_pk_stream_priority(least_prio, greatest_prio);
    CHECK_CUDA(cudaStreamCreateWithPriority(stream, cudaStreamNonBlocking,
                                            priority));
    printf("[LServe PK] Persistent stream priority=%d "
           "(range least=%d greatest=%d, mode=%s)\n",
           priority, least_prio, greatest_prio,
           std::getenv("LSERVE_TMA_FETCH_STREAM_PRIORITY") == nullptr
               ? "high"
               : std::getenv("LSERVE_TMA_FETCH_STREAM_PRIORITY"));
}

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

struct alignas(128) BatchFetchRequest {
    int32_t request_tag;
    int32_t layer_idx;
    int32_t num_requests;
    int32_t total_miss_pages;
    int32_t request_page_offsets[MAX_BATCH_SIZE + 1];
    int32_t miss_page_ids[MAX_TOTAL_MISS_PAGES];
    int32_t miss_req_ids[MAX_TOTAL_MISS_PAGES];
    int32_t row_to_slot[MAX_BATCH_SIZE];
    int32_t row_to_slot_epoch[MAX_BATCH_SIZE];
};

struct alignas(64) FetchStatus {
    int32_t error_code;         // 0=OK, 1=timeout, 2=overflow
    int32_t last_completed_tag;
    int32_t miss_count;
    int32_t poll_iters;
    uint64_t load_reset_cycles;
    uint64_t fence_system_cycles;
    uint64_t signal_cycles;
    uint64_t poll_cycles;
    uint64_t completion_cycles;
    uint64_t total_cycles;
};

__device__ __forceinline__ uint32_t lserve_dummy_lcg_step(uint32_t x) {
    return x * 1664525u + 1013904223u;
}

__global__ void dummy_resident_kernel(
    int32_t* __restrict__ stop_flag,
    uint64_t* __restrict__ heartbeat,
    int spin_iters,
    int sleep_ns,
    int smem_bytes,
    int mode)
{
    extern __shared__ uint8_t smem[];
    const int tid = threadIdx.x;
    __shared__ int32_t s_stop;
    if (mode == 0) {
        while (true) {
            if (tid == 0) {
                s_stop = atomicAdd(stop_flag, 0);
            }
            __syncthreads();
            if (s_stop != 0) return;
            if (sleep_ns > 0) {
                __nanosleep(static_cast<unsigned>(sleep_ns));
            }
        }
    }

    uint32_t state = static_cast<uint32_t>((blockIdx.x + 1) * 977u + tid);
    if (smem_bytes > 0) {
        for (int offset = tid; offset < smem_bytes; offset += blockDim.x) {
            smem[offset] = static_cast<uint8_t>(state + offset);
        }
    }
    __syncthreads();

    uint64_t local = 0;
    while (atomicAdd(stop_flag, 0) == 0) {
        for (int i = 0; i < spin_iters; ++i) {
            state = lserve_dummy_lcg_step(state + static_cast<uint32_t>(i));
            if (smem_bytes > 0) {
                state ^= static_cast<uint32_t>(
                    smem[(tid + i) % smem_bytes]);
            }
            local += static_cast<uint64_t>(state & 0xffu);
        }
        if (tid == 0) {
            heartbeat[blockIdx.x] = local;
        }
        if (sleep_ns > 0) {
            __nanosleep(static_cast<unsigned>(sleep_ns));
        }
    }
}

struct alignas(128) PrefillGatherTiming {
    int32_t request_tag;
    int32_t total_pages;
    int32_t completed_blocks;
    int32_t peer_store_mode;
    uint64_t init_wait_cycles;
    uint64_t page_lookup_cycles;
    uint64_t tma_issue_cycles;
    uint64_t tma_wait_cycles;
    uint64_t peer_store_cycles;
    uint64_t page_loop_cycles;
    uint64_t tma_commit_cycles;
    uint64_t gather_total_cycles;
    uint64_t gather_total_max_cycles;
    uint64_t fence_system_cycles;
    uint64_t completion_signal_cycles;
    uint64_t active_total_cycles;
    uint64_t active_total_max_cycles;
};

// ---------------------------------------------------------------------------
// Decode-side Unified KV LRU state manager (CPU)
// ---------------------------------------------------------------------------

constexpr int64_t LSERVE_UNIFIED_KV_WARM_SINK_PAGES_CPP = 10;
constexpr int64_t LSERVE_LRU_ABI_VERSION = 1;

struct LruKey {
    std::string request_id;
    std::string layer_name;
    int32_t group_idx;

    bool operator==(const LruKey& other) const {
        return request_id == other.request_id
            && layer_name == other.layer_name
            && group_idx == other.group_idx;
    }
};

struct LruKeyHash {
    size_t operator()(const LruKey& key) const {
        size_t seed = std::hash<std::string>{}(key.request_id);
        seed ^= std::hash<std::string>{}(key.layer_name) + 0x9e3779b9
            + (seed << 6) + (seed >> 2);
        seed ^= std::hash<int32_t>{}(key.group_idx) + 0x9e3779b9
            + (seed << 6) + (seed >> 2);
        return seed;
    }
};

struct LruState {
    std::unordered_map<int64_t, int64_t> logical_to_block;
    std::unordered_map<int64_t, int64_t> block_to_logical;
    std::unordered_map<int64_t, int64_t> last_access_step;
    std::unordered_set<int64_t> protected_pages;
    std::vector<int64_t> reserved_block_ids;
    int64_t prompt_logical_pages = 0;
    int64_t logical_page_count = 0;
    int64_t local_page_budget = 0;
    int64_t version = 0;
};

static std::mutex g_lru_mutex;
static std::unordered_map<LruKey, LruState, LruKeyHash> g_lru_states;

static int64_t ceil_div_i64(int64_t value, int64_t divisor) {
    if (value <= 0) return 0;
    return (value + divisor - 1) / divisor;
}

static std::unordered_set<int64_t> protected_lru_prompt_pages_cpp(
    int64_t prompt_logical_pages) {
    std::unordered_set<int64_t> protected_pages;
    const int64_t sink_pages = std::min(
        LSERVE_UNIFIED_KV_WARM_SINK_PAGES_CPP,
        std::max<int64_t>(0, prompt_logical_pages));
    for (int64_t page = 0; page < sink_pages; ++page) {
        protected_pages.insert(page);
    }
    if (prompt_logical_pages > 0) {
        protected_pages.insert(prompt_logical_pages - 1);
    }
    return protected_pages;
}

static LruState build_lru_initial_state_cpp(
    const int64_t* row,
    int64_t row_len,
    int64_t prompt_len,
    int64_t tokens_per_block,
    int64_t access_step,
    int64_t local_page_budget) {
    LruState state;
    state.logical_page_count = row_len;
    state.prompt_logical_pages = std::min(
        row_len,
        ceil_div_i64(prompt_len, std::max<int64_t>(1, tokens_per_block)));
    state.protected_pages = protected_lru_prompt_pages_cpp(
        state.prompt_logical_pages);
    state.local_page_budget = local_page_budget;

    std::vector<std::pair<int64_t, int64_t>> protected_local;
    std::vector<std::pair<int64_t, int64_t>> unprotected_local;
    for (int64_t page = 0; page < state.prompt_logical_pages; ++page) {
        const int64_t block_id = row[page];
        if (block_id < 0) continue;
        if (state.protected_pages.count(page) != 0) {
            protected_local.emplace_back(page, block_id);
        } else {
            unprotected_local.emplace_back(page, block_id);
        }
    }

    std::vector<std::pair<int64_t, int64_t>> local_prompt_pages;
    if (local_page_budget > 0) {
        local_prompt_pages.insert(
            local_prompt_pages.end(),
            protected_local.begin(),
            protected_local.end());
        const int64_t remaining_budget = std::max<int64_t>(
            0, local_page_budget - static_cast<int64_t>(protected_local.size()));
        for (int64_t idx = 0;
             idx < remaining_budget
             && idx < static_cast<int64_t>(unprotected_local.size());
             ++idx) {
            local_prompt_pages.push_back(unprotected_local[idx]);
        }
    } else {
        local_prompt_pages.insert(
            local_prompt_pages.end(),
            protected_local.begin(),
            protected_local.end());
        local_prompt_pages.insert(
            local_prompt_pages.end(),
            unprotected_local.begin(),
            unprotected_local.end());
    }

    for (const auto& page_block : local_prompt_pages) {
        const int64_t page_id = page_block.first;
        const int64_t block_id = page_block.second;
        if (state.block_to_logical.count(block_id) != 0) continue;
        state.logical_to_block[page_id] = block_id;
        state.block_to_logical[block_id] = page_id;
        state.last_access_step[page_id] = access_step;
        state.reserved_block_ids.push_back(block_id);
    }
    return state;
}

static bool lru_state_matches_base_row_cpp(
    const LruState& state,
    const int64_t* row,
    int64_t row_len,
    int64_t prompt_len,
    int64_t tokens_per_block,
    int64_t local_page_budget) {
    const int64_t prompt_logical_pages = std::min(
        row_len,
        ceil_div_i64(prompt_len, std::max<int64_t>(1, tokens_per_block)));
    if (state.prompt_logical_pages != prompt_logical_pages
        || state.local_page_budget != local_page_budget) {
        return false;
    }
    std::unordered_set<int64_t> base_prompt_blocks;
    for (int64_t page = 0; page < prompt_logical_pages; ++page) {
        const int64_t block_id = row[page];
        if (block_id >= 0) {
            base_prompt_blocks.insert(block_id);
        }
    }
    for (const int64_t block_id : state.reserved_block_ids) {
        if (base_prompt_blocks.count(block_id) == 0) {
            return false;
        }
    }
    return true;
}

static void fill_lru_row_from_state_cpp(
    const LruState& state,
    const int64_t* base_row,
    int64_t* out_row,
    int64_t row_len,
    int64_t row_stride,
    bool* changed) {
    for (int64_t col = 0; col < row_stride; ++col) {
        out_row[col] = col < row_len ? base_row[col] : REMOTE_BLOCK_ID;
    }
    const int64_t prompt_pages = std::min(state.prompt_logical_pages, row_len);
    for (int64_t page = 0; page < prompt_pages; ++page) {
        out_row[page] = REMOTE_BLOCK_ID;
    }
    for (const auto& item : state.logical_to_block) {
        const int64_t page_id = item.first;
        const int64_t block_id = item.second;
        if (0 <= page_id && page_id < row_len) {
            out_row[page_id] = block_id;
        }
    }
    if (changed != nullptr) {
        for (int64_t col = 0; col < row_len; ++col) {
            if (out_row[col] != base_row[col]) {
                *changed = true;
                break;
            }
        }
    }
}

static torch::Tensor vector_i64_to_tensor(const std::vector<int64_t>& values) {
    auto tensor = torch::empty(
        {static_cast<int64_t>(values.size())},
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    if (!values.empty()) {
        std::copy(values.begin(), values.end(), tensor.data_ptr<int64_t>());
    }
    return tensor;
}

static void check_cpu_i64_tensor(
    const torch::Tensor& tensor,
    const char* name,
    int64_t expected_dim) {
    TORCH_CHECK(!tensor.is_cuda(), name, " must be a CPU tensor");
    TORCH_CHECK(tensor.dtype() == torch::kInt64, name, " must have dtype int64");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.dim() == expected_dim, name, " must have expected dim");
}

static void check_cuda_i32_tensor(
    const torch::Tensor& tensor,
    const char* name,
    int64_t expected_dim) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.dtype() == torch::kInt32, name, " must have dtype int32");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.dim() == expected_dim, name, " must have expected dim");
}

// Like check_cuda_i32_tensor but does NOT require contiguity -- for callers that
// make the tensor contiguous themselves (e.g. run_lru_install_fused does it in
// C++ with the GIL released, to keep the worker thread's Python glue near zero).
static void check_cuda_i32_tensor_noncontig(
    const torch::Tensor& tensor,
    const char* name,
    int64_t expected_dim) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.dtype() == torch::kInt32, name, " must have dtype int32");
    TORCH_CHECK(tensor.dim() == expected_dim, name, " must have expected dim");
}

__global__ void pack_lru_compact_inputs_kernel(
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ remote_page_ids,
    const int32_t* __restrict__ remote_page_table,
    const int32_t* __restrict__ remote_page_counts,
    const int32_t* __restrict__ local_page_ids,
    const int32_t* __restrict__ local_page_counts,
    int64_t* __restrict__ packed,
    int64_t num_rows,
    int64_t remote_budget,
    int64_t local_budget)
{
    const int64_t context_off = 0;
    const int64_t remote_counts_off = context_off + num_rows;
    const int64_t local_counts_off = remote_counts_off + num_rows;
    const int64_t remote_page_ids_off = local_counts_off + num_rows;
    const int64_t remote_page_table_off =
        remote_page_ids_off + num_rows * remote_budget;
    const int64_t local_page_ids_off =
        remote_page_table_off + num_rows * remote_budget;
    const int64_t total =
        local_page_ids_off + num_rows * local_budget;

    for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        if (idx < remote_counts_off) {
            packed[idx] = static_cast<int64_t>(context_lens[idx - context_off]);
        } else if (idx < local_counts_off) {
            packed[idx] = static_cast<int64_t>(
                remote_page_counts[idx - remote_counts_off]);
        } else if (idx < remote_page_ids_off) {
            packed[idx] = static_cast<int64_t>(
                local_page_counts[idx - local_counts_off]);
        } else if (idx < remote_page_table_off) {
            packed[idx] = static_cast<int64_t>(
                remote_page_ids[idx - remote_page_ids_off]);
        } else if (idx < local_page_ids_off) {
            packed[idx] = static_cast<int64_t>(
                remote_page_table[idx - remote_page_table_off]);
        } else {
            packed[idx] = static_cast<int64_t>(
                local_page_ids[idx - local_page_ids_off]);
        }
    }
}

int64_t lru_abi_version() {
    return LSERVE_LRU_ABI_VERSION;
}

py::dict lru_get_block_rows_for_layer_cpu(
    const std::vector<std::string>& request_ids,
    const std::string& layer_name,
    int64_t group_idx,
    torch::Tensor base_rows,
    torch::Tensor row_lengths,
    torch::Tensor prompt_lens,
    torch::Tensor access_steps,
    int64_t tokens_per_block,
    int64_t local_page_budget) {
    check_cpu_i64_tensor(base_rows, "base_rows", 2);
    check_cpu_i64_tensor(row_lengths, "row_lengths", 1);
    check_cpu_i64_tensor(prompt_lens, "prompt_lens", 1);
    check_cpu_i64_tensor(access_steps, "access_steps", 1);

    const int64_t num_rows = base_rows.size(0);
    const int64_t row_stride = base_rows.size(1);
    TORCH_CHECK(static_cast<int64_t>(request_ids.size()) >= num_rows,
                "request_ids must cover base rows");
    TORCH_CHECK(row_lengths.size(0) >= num_rows,
                "row_lengths must cover base rows");
    TORCH_CHECK(prompt_lens.size(0) >= num_rows,
                "prompt_lens must cover base rows");
    TORCH_CHECK(access_steps.size(0) >= num_rows,
                "access_steps must cover base rows");

    auto out_rows = torch::empty_like(base_rows);
    auto versions = torch::empty(
        {num_rows},
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    bool changed = false;

    const int64_t* base_ptr = base_rows.data_ptr<int64_t>();
    const int64_t* row_len_ptr = row_lengths.data_ptr<int64_t>();
    const int64_t* prompt_ptr = prompt_lens.data_ptr<int64_t>();
    const int64_t* access_ptr = access_steps.data_ptr<int64_t>();
    int64_t* out_ptr = out_rows.data_ptr<int64_t>();
    int64_t* version_ptr = versions.data_ptr<int64_t>();

    {
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(g_lru_mutex);
        for (int64_t row_idx = 0; row_idx < num_rows; ++row_idx) {
            const int64_t row_len = std::min(
                std::max<int64_t>(0, row_len_ptr[row_idx]),
                row_stride);
            const int64_t* base_row = base_ptr + row_idx * row_stride;
            int64_t* out_row = out_ptr + row_idx * row_stride;
            const LruKey key{request_ids[static_cast<size_t>(row_idx)],
                             layer_name,
                             static_cast<int32_t>(group_idx)};
            auto state_it = g_lru_states.find(key);
            if (state_it == g_lru_states.end()
                || !lru_state_matches_base_row_cpp(
                    state_it->second,
                    base_row,
                    row_len,
                    prompt_ptr[row_idx],
                    tokens_per_block,
                    local_page_budget)) {
                LruState state = build_lru_initial_state_cpp(
                    base_row,
                    row_len,
                    prompt_ptr[row_idx],
                    tokens_per_block,
                    access_ptr[row_idx],
                    local_page_budget);
                auto inserted = g_lru_states.insert_or_assign(key, std::move(state));
                state_it = inserted.first;
            } else {
                state_it->second.logical_page_count = row_len;
            }
            fill_lru_row_from_state_cpp(
                state_it->second,
                base_row,
                out_row,
                row_len,
                row_stride,
                &changed);
            version_ptr[row_idx] = state_it->second.version;
        }
    }

    py::dict result;
    result["rows"] = out_rows;
    result["versions"] = versions;
    result["changed"] = changed;
    return result;
}

// Result of the LRU install planner, as plain C++ vectors (no py:: objects) so
// it can be produced and consumed with the GIL released.
struct LruPlanResult {
    std::vector<int64_t> request_indices;
    std::vector<int64_t> request_offsets;
    std::vector<int64_t> access_steps;
    std::vector<int64_t> selected_counts;
    std::vector<int64_t> remote_counts;
    std::vector<int64_t> fallback_counts;
    std::vector<int64_t> no_plan_counts;
    std::vector<int64_t> logical_page_ids;
    std::vector<int64_t> target_block_ids;
    std::vector<int64_t> victim_page_ids;
    std::vector<int64_t> staging_indices;
    std::vector<int64_t> selected_offsets;
    std::vector<int64_t> selected_detail;
    std::vector<int64_t> miss_offsets;
    std::vector<int64_t> miss_detail;
    std::vector<int64_t> fallback_offsets;
    std::vector<int64_t> fallback_detail;
};

// Pure-C++ core of the LRU install planner: NO py:: calls and NO GIL management
// (the caller decides whether to hold or release the GIL). Reads raw int64 host
// pointers. Shared by the py::dict binding (lru_plan_installs_from_compact_cpu,
// which releases the GIL around this) and by the fused GIL-free thread install
// entry (run_lru_install_fused).
static LruPlanResult plan_installs_core_nogil(
    const int64_t* row_req_ptr,
    const int64_t* context_ptr,
    const int64_t* remote_page_ptr,
    const int64_t* remote_table_ptr,
    const int64_t* remote_count_ptr,
    const int64_t* local_page_ptr,
    const int64_t* local_count_ptr,
    int64_t num_rows,
    int64_t remote_budget,
    int64_t local_budget,
    const std::vector<std::string>& request_ids,
    const std::string& layer_name,
    int64_t group_idx,
    int64_t fallback_access_step,
    bool include_details) {
    struct RequestAgg {
        bool active = false;
        int64_t access_step = 0;
        std::unordered_set<int64_t> selected;
        std::unordered_map<int64_t, int64_t> staging_by_page;
    };

    std::vector<RequestAgg> aggs(request_ids.size());

    std::vector<int64_t> request_indices;
    std::vector<int64_t> request_offsets{0};
    std::vector<int64_t> access_steps;
    std::vector<int64_t> selected_counts;
    std::vector<int64_t> remote_counts_out;
    std::vector<int64_t> fallback_counts;
    std::vector<int64_t> no_plan_counts;
    std::vector<int64_t> logical_page_ids;
    std::vector<int64_t> target_block_ids;
    std::vector<int64_t> victim_page_ids;
    std::vector<int64_t> staging_indices;
    std::vector<int64_t> selected_offsets{0};
    std::vector<int64_t> selected_detail;
    std::vector<int64_t> miss_offsets{0};
    std::vector<int64_t> miss_detail;
    std::vector<int64_t> fallback_offsets{0};
    std::vector<int64_t> fallback_detail;

    {
        for (int64_t row = 0; row < num_rows; ++row) {
            const int64_t req_idx = row_req_ptr[row];
            if (req_idx < 0 || req_idx >= static_cast<int64_t>(request_ids.size())) {
                continue;
            }
            RequestAgg& agg = aggs[static_cast<size_t>(req_idx)];
            agg.active = true;
            agg.access_step = std::max(agg.access_step, context_ptr[row]);

            const int64_t local_count = std::min(
                std::max<int64_t>(0, local_count_ptr[row]),
                local_budget);
            for (int64_t slot = 0; slot < local_count; ++slot) {
                const int64_t page_id = local_page_ptr[row * local_budget + slot];
                if (page_id >= 0) {
                    agg.selected.insert(page_id);
                }
            }

            const int64_t remote_count = std::min(
                std::max<int64_t>(0, remote_count_ptr[row]),
                remote_budget);
            for (int64_t slot = 0; slot < remote_count; ++slot) {
                const int64_t page_id = remote_page_ptr[row * remote_budget + slot];
                const int64_t staging_idx = remote_table_ptr[
                    row * remote_budget + slot];
                if (page_id < 0 || staging_idx < 0) {
                    continue;
                }
                agg.selected.insert(page_id);
                if (agg.staging_by_page.count(page_id) == 0) {
                    agg.staging_by_page[page_id] = staging_idx;
                }
            }
        }

        std::lock_guard<std::mutex> lock(g_lru_mutex);
        for (int64_t req_idx = 0;
             req_idx < static_cast<int64_t>(aggs.size());
             ++req_idx) {
            RequestAgg& agg = aggs[static_cast<size_t>(req_idx)];
            if (!agg.active || agg.staging_by_page.empty()) {
                continue;
            }
            if (agg.access_step == 0) {
                agg.access_step = fallback_access_step;
            }

            std::vector<int64_t> selected_pages(
                agg.selected.begin(), agg.selected.end());
            std::sort(selected_pages.begin(), selected_pages.end());

            std::vector<int64_t> miss_pages;
            miss_pages.reserve(agg.staging_by_page.size());
            for (const auto& item : agg.staging_by_page) {
                miss_pages.push_back(item.first);
            }
            std::sort(miss_pages.begin(), miss_pages.end());

            request_indices.push_back(req_idx);
            access_steps.push_back(agg.access_step);
            selected_counts.push_back(static_cast<int64_t>(selected_pages.size()));
            remote_counts_out.push_back(static_cast<int64_t>(miss_pages.size()));
            if (include_details) {
                selected_detail.insert(
                    selected_detail.end(), selected_pages.begin(), selected_pages.end());
                selected_offsets.push_back(
                    static_cast<int64_t>(selected_detail.size()));
                miss_detail.insert(
                    miss_detail.end(), miss_pages.begin(), miss_pages.end());
                miss_offsets.push_back(static_cast<int64_t>(miss_detail.size()));
            }

            std::vector<int64_t> request_fallback_pages;
            const int64_t installs_before = static_cast<int64_t>(
                logical_page_ids.size());

            const LruKey key{request_ids[static_cast<size_t>(req_idx)],
                             layer_name,
                             static_cast<int32_t>(group_idx)};
            auto state_it = g_lru_states.find(key);
            if (state_it == g_lru_states.end()) {
                request_fallback_pages = miss_pages;
            } else {
                LruState& state = state_it->second;
                for (const int64_t page_id : selected_pages) {
                    if (state.logical_to_block.count(page_id) != 0) {
                        state.last_access_step[page_id] = agg.access_step;
                    }
                }

                auto logical_to_block = state.logical_to_block;
                auto last_access_step = state.last_access_step;
                std::unordered_set<int64_t> selected(
                    selected_pages.begin(), selected_pages.end());

                for (const int64_t page_id : miss_pages) {
                    if (logical_to_block.count(page_id) != 0) {
                        last_access_step[page_id] = agg.access_step;
                        continue;
                    }
                    if (page_id < 0
                        || page_id >= state.prompt_logical_pages
                        || state.protected_pages.count(page_id) != 0) {
                        request_fallback_pages.push_back(page_id);
                        continue;
                    }

                    bool found_victim = false;
                    int64_t best_step = std::numeric_limits<int64_t>::max();
                    int64_t best_page = std::numeric_limits<int64_t>::max();
                    int64_t best_block = std::numeric_limits<int64_t>::max();
                    for (const auto& item : logical_to_block) {
                        const int64_t victim_page = item.first;
                        const int64_t block_id = item.second;
                        if (selected.count(victim_page) != 0
                            || state.protected_pages.count(victim_page) != 0) {
                            continue;
                        }
                        const auto last_it = last_access_step.find(victim_page);
                        const int64_t step = (
                            last_it == last_access_step.end() ? 0 : last_it->second);
                        if (!found_victim
                            || std::make_tuple(step, victim_page, block_id)
                                < std::make_tuple(best_step, best_page, best_block)) {
                            found_victim = true;
                            best_step = step;
                            best_page = victim_page;
                            best_block = block_id;
                        }
                    }

                    if (!found_victim) {
                        request_fallback_pages.push_back(page_id);
                        continue;
                    }

                    logical_page_ids.push_back(page_id);
                    target_block_ids.push_back(best_block);
                    victim_page_ids.push_back(best_page);
                    staging_indices.push_back(agg.staging_by_page[page_id]);

                    logical_to_block.erase(best_page);
                    last_access_step.erase(best_page);
                    logical_to_block[page_id] = best_block;
                    last_access_step[page_id] = agg.access_step;
                    selected.insert(page_id);
                }
            }

            const int64_t installs_after = static_cast<int64_t>(
                logical_page_ids.size());
            fallback_counts.push_back(
                static_cast<int64_t>(request_fallback_pages.size()));
            no_plan_counts.push_back(
                installs_after == installs_before
                    ? static_cast<int64_t>(miss_pages.size())
                    : 0);
            if (include_details) {
                fallback_detail.insert(
                    fallback_detail.end(),
                    request_fallback_pages.begin(),
                    request_fallback_pages.end());
                fallback_offsets.push_back(
                    static_cast<int64_t>(fallback_detail.size()));
            }
            request_offsets.push_back(installs_after);
        }
    }

    if (!include_details) {
        selected_offsets.assign(request_indices.size() + 1, 0);
        miss_offsets.assign(request_indices.size() + 1, 0);
        fallback_offsets.assign(request_indices.size() + 1, 0);
    }

    LruPlanResult r;
    r.request_indices = std::move(request_indices);
    r.request_offsets = std::move(request_offsets);
    r.access_steps = std::move(access_steps);
    r.selected_counts = std::move(selected_counts);
    r.remote_counts = std::move(remote_counts_out);
    r.fallback_counts = std::move(fallback_counts);
    r.no_plan_counts = std::move(no_plan_counts);
    r.logical_page_ids = std::move(logical_page_ids);
    r.target_block_ids = std::move(target_block_ids);
    r.victim_page_ids = std::move(victim_page_ids);
    r.staging_indices = std::move(staging_indices);
    r.selected_offsets = std::move(selected_offsets);
    r.selected_detail = std::move(selected_detail);
    r.miss_offsets = std::move(miss_offsets);
    r.miss_detail = std::move(miss_detail);
    r.fallback_offsets = std::move(fallback_offsets);
    r.fallback_detail = std::move(fallback_detail);
    return r;
}

// Thin py::dict binding: validate inputs, extract host pointers, run the core
// with the GIL released (preserving the previous behaviour), then repackage the
// result vectors into tensors. The inline/process paths keep using this.
py::dict lru_plan_installs_from_compact_cpu(
    const std::vector<std::string>& request_ids,
    const std::string& layer_name,
    int64_t group_idx,
    torch::Tensor row_request_indices,
    torch::Tensor context_lens,
    torch::Tensor remote_page_ids,
    torch::Tensor remote_page_table,
    torch::Tensor remote_page_counts,
    torch::Tensor local_page_ids,
    torch::Tensor local_page_counts,
    int64_t fallback_access_step,
    bool include_details) {
    check_cpu_i64_tensor(row_request_indices, "row_request_indices", 1);
    check_cpu_i64_tensor(context_lens, "context_lens", 1);
    check_cpu_i64_tensor(remote_page_ids, "remote_page_ids", 2);
    check_cpu_i64_tensor(remote_page_table, "remote_page_table", 2);
    check_cpu_i64_tensor(remote_page_counts, "remote_page_counts", 1);
    check_cpu_i64_tensor(local_page_ids, "local_page_ids", 2);
    check_cpu_i64_tensor(local_page_counts, "local_page_counts", 1);

    const int64_t num_rows = row_request_indices.size(0);
    const int64_t remote_budget = remote_page_ids.size(1);
    const int64_t local_budget = local_page_ids.size(1);
    TORCH_CHECK(context_lens.size(0) >= num_rows, "context_lens too short");
    TORCH_CHECK(remote_page_table.size(0) >= num_rows,
                "remote_page_table rows too short");
    TORCH_CHECK(remote_page_counts.size(0) >= num_rows,
                "remote_page_counts too short");
    TORCH_CHECK(local_page_counts.size(0) >= num_rows,
                "local_page_counts too short");

    LruPlanResult r;
    {
        py::gil_scoped_release release;
        r = plan_installs_core_nogil(
            row_request_indices.data_ptr<int64_t>(),
            context_lens.data_ptr<int64_t>(),
            remote_page_ids.data_ptr<int64_t>(),
            remote_page_table.data_ptr<int64_t>(),
            remote_page_counts.data_ptr<int64_t>(),
            local_page_ids.data_ptr<int64_t>(),
            local_page_counts.data_ptr<int64_t>(),
            num_rows, remote_budget, local_budget,
            request_ids, layer_name, group_idx,
            fallback_access_step, include_details);
    }

    py::dict result;
    result["request_indices"] = vector_i64_to_tensor(r.request_indices);
    result["request_offsets"] = vector_i64_to_tensor(r.request_offsets);
    result["access_steps"] = vector_i64_to_tensor(r.access_steps);
    result["selected_counts"] = vector_i64_to_tensor(r.selected_counts);
    result["remote_counts"] = vector_i64_to_tensor(r.remote_counts);
    result["fallback_counts"] = vector_i64_to_tensor(r.fallback_counts);
    result["no_plan_counts"] = vector_i64_to_tensor(r.no_plan_counts);
    result["logical_page_ids"] = vector_i64_to_tensor(r.logical_page_ids);
    result["target_block_ids"] = vector_i64_to_tensor(r.target_block_ids);
    result["victim_page_ids"] = vector_i64_to_tensor(r.victim_page_ids);
    result["staging_indices"] = vector_i64_to_tensor(r.staging_indices);
    result["selected_offsets"] = vector_i64_to_tensor(r.selected_offsets);
    result["selected_page_ids"] = vector_i64_to_tensor(r.selected_detail);
    result["miss_offsets"] = vector_i64_to_tensor(r.miss_offsets);
    result["miss_page_ids"] = vector_i64_to_tensor(r.miss_detail);
    result["fallback_offsets"] = vector_i64_to_tensor(r.fallback_offsets);
    result["fallback_page_ids"] = vector_i64_to_tensor(r.fallback_detail);
    return result;
}

// ---------------------------------------------------------------------------
// Fused LRU-input pack: gather the 6 compact int32 inputs into ONE int64 GPU
// buffer in a SINGLE kernel launch. The old path used ~14 aten ops (6× narrow/
// to/reshape + cat + to + contiguous); each op is a separate kernel launch
// (~5-6µs even from C++), so the pack was ~87µs of pure launch overhead. One
// fused kernel makes it ~1 launch. Layout MUST match the worker's unpack:
//   context_lens[nr] | remote_counts[nr] | local_counts[nr] |
//   remote_page_ids[nr*rb] | remote_page_table[nr*rb] | local_page_ids[nr*lb]
// ---------------------------------------------------------------------------
__global__ void pack_lru_inputs_kernel(
    const int32_t* __restrict__ s0, int64_t n0,
    const int32_t* __restrict__ s1, int64_t n1,
    const int32_t* __restrict__ s2, int64_t n2,
    const int32_t* __restrict__ s3, int64_t n3,
    const int32_t* __restrict__ s4, int64_t n4,
    const int32_t* __restrict__ s5, int64_t n5,
    int64_t* __restrict__ out, int64_t total)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t o0 = n0;
    const int64_t o1 = o0 + n1;
    const int64_t o2 = o1 + n2;
    const int64_t o3 = o2 + n3;
    const int64_t o4 = o3 + n4;
    if (i < o0)      out[i] = static_cast<int64_t>(s0[i]);
    else if (i < o1) out[i] = static_cast<int64_t>(s1[i - o0]);
    else if (i < o2) out[i] = static_cast<int64_t>(s2[i - o1]);
    else if (i < o3) out[i] = static_cast<int64_t>(s3[i - o2]);
    else if (i < o4) out[i] = static_cast<int64_t>(s4[i - o3]);
    else             out[i] = static_cast<int64_t>(s5[i - o4]);
}

// Produce the packed int64 GPU tensor with one launch. Fast path (int32 +
// contiguous inputs): read the first num_rows rows of each input directly (a
// contiguous prefix), zero aten ops. Fallback: aten narrow/to/reshape (the old
// per-op path) when an input isn't int32-contiguous.
static torch::Tensor pack_lru_inputs_fused_gpu(
    const torch::Tensor& context_lens,
    const torch::Tensor& remote_page_counts,
    const torch::Tensor& local_page_counts,
    const torch::Tensor& remote_page_ids,
    const torch::Tensor& remote_page_table,
    const torch::Tensor& local_page_ids,
    int64_t num_rows)
{
    const torch::Tensor* ins[6] = {
        &context_lens, &remote_page_counts, &local_page_counts,
        &remote_page_ids, &remote_page_table, &local_page_ids,
    };
    bool fast = true;
    for (auto* t : ins) {
        if (!t->is_cuda() || t->scalar_type() != torch::kInt32
            || !t->is_contiguous() || t->size(0) < num_rows) {
            fast = false;
            break;
        }
    }

    const int32_t* ptr[6];
    int64_t cnt[6];
    std::vector<torch::Tensor> keep;  // keep fallback temporaries alive
    if (fast) {
        for (int k = 0; k < 6; ++k) {
            const int64_t width = ins[k]->dim() >= 2 ? ins[k]->size(1) : 1;
            // rows [0, num_rows) of a contiguous tensor are a contiguous prefix.
            ptr[k] = ins[k]->data_ptr<int32_t>();
            cnt[k] = num_rows * width;
        }
    } else {
        keep.reserve(6);
        for (int k = 0; k < 6; ++k) {
            keep.push_back(ins[k]->narrow(0, 0, num_rows)
                               .to(torch::kInt32)
                               .reshape({-1})
                               .contiguous());
            ptr[k] = keep[k].data_ptr<int32_t>();
            cnt[k] = keep[k].numel();
        }
    }

    const int64_t total = cnt[0] + cnt[1] + cnt[2] + cnt[3] + cnt[4] + cnt[5];
    auto out = torch::empty(
        {total},
        torch::TensorOptions().dtype(torch::kInt64).device(context_lens.device()));
    if (total > 0) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        pack_lru_inputs_kernel<<<blocks, threads, 0,
                                 at::cuda::getCurrentCUDAStream()>>>(
            ptr[0], cnt[0], ptr[1], cnt[1], ptr[2], cnt[2],
            ptr[3], cnt[3], ptr[4], cnt[4], ptr[5], cnt[5],
            out.data_ptr<int64_t>(), total);
    }
    return out;
}

// ---------------------------------------------------------------------------
// pack_lru_plan_inputs: gather the 6 compact LRU-plan inputs into ONE packed
// int64 CPU tensor with a single D2H, entirely in C++ (avoids the per-op Python
// dispatch of reshape/cat/.to). Layout order MUST match the Python worker's
// unpack:  context_lens[nr] | remote_counts[nr] | local_counts[nr] |
//          remote_page_ids[nr*rb] | remote_page_table[nr*rb] | local_page_ids[nr*lb]
// Inputs are the CUDA int32 tensors produced by the fetch path; values are small
// (page ids / counts / context lens) so int32 packing is lossless, and we widen
// to int64 once on the host (the CPU planner requires int64).
// ---------------------------------------------------------------------------
torch::Tensor pack_lru_plan_inputs(
    torch::Tensor context_lens,
    torch::Tensor remote_page_counts,
    torch::Tensor local_page_counts,
    torch::Tensor remote_page_ids,
    torch::Tensor remote_page_table,
    torch::Tensor local_page_ids,
    int64_t num_rows) {
    // One fused pack kernel (GPU int64), then a single D2H.
    torch::Tensor packed_gpu = pack_lru_inputs_fused_gpu(
        context_lens, remote_page_counts, local_page_counts,
        remote_page_ids, remote_page_table, local_page_ids, num_rows);
    return packed_gpu.to(torch::kCPU).contiguous();
}

// ---------------------------------------------------------------------------
// snapshot_and_pack_lru_inputs: do the staging->snapshot D2D copy AND the pack
// in one C++ call (saves a ctypes hop + a pybind boundary vs doing them as two
// Python calls). ``staging_ptr``/``snap_ptr`` are raw device pointers; the D2D
// copy runs on the current CUDA stream. Returns the packed int64 CPU tensor.
// ---------------------------------------------------------------------------
torch::Tensor snapshot_and_pack_lru_inputs(
    int64_t staging_ptr,
    int64_t snap_ptr,
    int64_t snap_nbytes,
    torch::Tensor context_lens,
    torch::Tensor remote_page_counts,
    torch::Tensor local_page_counts,
    torch::Tensor remote_page_ids,
    torch::Tensor remote_page_table,
    torch::Tensor local_page_ids,
    int64_t num_rows) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (staging_ptr > 0 && snap_ptr > 0 && snap_nbytes > 0) {
        cudaMemcpyAsync(
            reinterpret_cast<void*>(snap_ptr),
            reinterpret_cast<void*>(staging_ptr),
            static_cast<size_t>(snap_nbytes),
            cudaMemcpyDeviceToDevice,
            stream);
    }
    torch::Tensor packed_gpu = pack_lru_inputs_fused_gpu(
        context_lens, remote_page_counts, local_page_counts,
        remote_page_ids, remote_page_table, local_page_ids, num_rows);
    return packed_gpu.to(torch::kCPU).contiguous();
}

// ---------------------------------------------------------------------------
// snapshot_and_pack_lru_inputs_gpu: like snapshot_and_pack_lru_inputs but does
// NOT copy the packed buffer to the host. It issues the snapshot D2D + the pack
// on the current stream and returns the packed int64 tensor STILL ON GPU, with
// no synchronization. The caller (async-send path) then issues its own async
// D2H into pinned memory + a CUDA event, so the ~100µs "wait for the GPU" that
// the synchronous .to(kCPU) would incur is moved off the decode critical path.
// ---------------------------------------------------------------------------
torch::Tensor snapshot_and_pack_lru_inputs_gpu(
    int64_t staging_ptr,
    int64_t snap_ptr,
    int64_t snap_nbytes,
    torch::Tensor context_lens,
    torch::Tensor remote_page_counts,
    torch::Tensor local_page_counts,
    torch::Tensor remote_page_ids,
    torch::Tensor remote_page_table,
    torch::Tensor local_page_ids,
    int64_t num_rows) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (staging_ptr > 0 && snap_ptr > 0 && snap_nbytes > 0) {
        cudaMemcpyAsync(
            reinterpret_cast<void*>(snap_ptr),
            reinterpret_cast<void*>(staging_ptr),
            static_cast<size_t>(snap_nbytes),
            cudaMemcpyDeviceToDevice,
            stream);
    }
    // One fused pack kernel; result stays on GPU (NO D2H, NO sync) -- the caller
    // owns the async device->pinned copy.
    return pack_lru_inputs_fused_gpu(
        context_lens, remote_page_counts, local_page_counts,
        remote_page_ids, remote_page_table, local_page_ids, num_rows);
}

py::dict lru_plan_installs_from_compact_gpu_inputs(
    const std::vector<std::string>& request_ids,
    const std::string& layer_name,
    int64_t group_idx,
    torch::Tensor row_request_indices,
    torch::Tensor context_lens,
    torch::Tensor remote_page_ids,
    torch::Tensor remote_page_table,
    torch::Tensor remote_page_counts,
    torch::Tensor local_page_ids,
    torch::Tensor local_page_counts,
    int64_t fallback_access_step,
    bool include_details) {
    check_cpu_i64_tensor(row_request_indices, "row_request_indices", 1);
    check_cuda_i32_tensor(context_lens, "context_lens", 1);
    check_cuda_i32_tensor(remote_page_ids, "remote_page_ids", 2);
    check_cuda_i32_tensor(remote_page_table, "remote_page_table", 2);
    check_cuda_i32_tensor(remote_page_counts, "remote_page_counts", 1);
    check_cuda_i32_tensor(local_page_ids, "local_page_ids", 2);
    check_cuda_i32_tensor(local_page_counts, "local_page_counts", 1);

    const int64_t num_rows = row_request_indices.size(0);
    const int64_t remote_budget = remote_page_ids.size(1);
    const int64_t local_budget = local_page_ids.size(1);
    TORCH_CHECK(context_lens.size(0) >= num_rows, "context_lens too short");
    TORCH_CHECK(remote_page_table.size(0) >= num_rows,
                "remote_page_table rows too short");
    TORCH_CHECK(remote_page_counts.size(0) >= num_rows,
                "remote_page_counts too short");
    TORCH_CHECK(local_page_counts.size(0) >= num_rows,
                "local_page_counts too short");
    TORCH_CHECK(remote_page_table.size(1) == remote_budget,
                "remote_page_table budget mismatch");
    TORCH_CHECK(local_page_ids.size(1) == local_budget,
                "local_page_ids budget mismatch");

    const int64_t context_off = 0;
    const int64_t remote_counts_off = context_off + num_rows;
    const int64_t local_counts_off = remote_counts_off + num_rows;
    const int64_t remote_page_ids_off = local_counts_off + num_rows;
    const int64_t remote_page_table_off =
        remote_page_ids_off + num_rows * remote_budget;
    const int64_t local_page_ids_off =
        remote_page_table_off + num_rows * remote_budget;
    const int64_t packed_values =
        local_page_ids_off + num_rows * local_budget;

    auto packed_gpu = torch::empty(
        {packed_values},
        torch::TensorOptions()
            .dtype(torch::kInt64)
            .device(context_lens.device()));

    if (packed_values > 0) {
        constexpr int threads = 256;
        const int64_t blocks_i64 = std::min<int64_t>(
            (packed_values + threads - 1) / threads,
            65535);
        const dim3 blocks(static_cast<unsigned int>(std::max<int64_t>(1, blocks_i64)));
        pack_lru_compact_inputs_kernel<<<
            blocks,
            threads,
            0,
            at::cuda::getCurrentCUDAStream(context_lens.get_device())>>>(
            context_lens.data_ptr<int32_t>(),
            remote_page_ids.data_ptr<int32_t>(),
            remote_page_table.data_ptr<int32_t>(),
            remote_page_counts.data_ptr<int32_t>(),
            local_page_ids.data_ptr<int32_t>(),
            local_page_counts.data_ptr<int32_t>(),
            packed_gpu.data_ptr<int64_t>(),
            num_rows,
            remote_budget,
            local_budget);
        CHECK_CUDA(cudaGetLastError());
    }

    std::vector<int64_t> packed_host(static_cast<size_t>(packed_values));
    if (packed_values > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(
            context_lens.get_device());
        CHECK_CUDA(cudaMemcpyAsync(
            packed_host.data(),
            packed_gpu.data_ptr<int64_t>(),
            static_cast<size_t>(packed_values) * sizeof(int64_t),
            cudaMemcpyDeviceToHost,
            stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    auto options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
    auto context_cpu = torch::from_blob(
        packed_host.data() + context_off, {num_rows}, options);
    auto remote_counts_cpu = torch::from_blob(
        packed_host.data() + remote_counts_off, {num_rows}, options);
    auto local_counts_cpu = torch::from_blob(
        packed_host.data() + local_counts_off, {num_rows}, options);
    auto remote_page_ids_cpu = torch::from_blob(
        packed_host.data() + remote_page_ids_off,
        {num_rows, remote_budget},
        options);
    auto remote_page_table_cpu = torch::from_blob(
        packed_host.data() + remote_page_table_off,
        {num_rows, remote_budget},
        options);
    auto local_page_ids_cpu = torch::from_blob(
        packed_host.data() + local_page_ids_off,
        {num_rows, local_budget},
        options);

    return lru_plan_installs_from_compact_cpu(
        request_ids,
        layer_name,
        group_idx,
        row_request_indices,
        context_cpu,
        remote_page_ids_cpu,
        remote_page_table_cpu,
        remote_counts_cpu,
        local_page_ids_cpu,
        local_counts_cpu,
        fallback_access_step,
        include_details);
}

// Pure-C++ core of the LRU commit: NO py:: calls and NO GIL management (caller
// decides). Advances the authoritative g_lru_states from raw int64 host
// pointers. Shared by the py binding (lru_commit_installs_cpu, which releases the
// GIL around this) and by the fused thread install entry (run_lru_install_fused).
static void commit_installs_core_nogil(
    const std::vector<std::string>& request_ids,
    const std::string& layer_name,
    int64_t group_idx,
    const int64_t* req_ptr,
    const int64_t* offsets_ptr,
    const int64_t* logical_ptr,
    const int64_t* target_ptr,
    const int64_t* victim_ptr,
    const int64_t* access_ptr,
    const int64_t* success_ptr,
    int64_t num_requests) {
    std::lock_guard<std::mutex> lock(g_lru_mutex);
    for (int64_t row = 0; row < num_requests; ++row) {
        if (success_ptr[row] == 0) continue;
        const int64_t req_idx = req_ptr[row];
        if (req_idx < 0 || req_idx >= static_cast<int64_t>(request_ids.size())) {
            continue;
        }
        const int64_t begin = offsets_ptr[row];
        const int64_t end = offsets_ptr[row + 1];
        if (begin >= end) continue;

        const LruKey key{request_ids[static_cast<size_t>(req_idx)],
                         layer_name,
                         static_cast<int32_t>(group_idx)};
        auto state_it = g_lru_states.find(key);
        if (state_it == g_lru_states.end()) {
            continue;
        }
        LruState& state = state_it->second;
        for (int64_t idx = begin; idx < end; ++idx) {
            const int64_t logical_page = logical_ptr[idx];
            const int64_t target_block = target_ptr[idx];
            const int64_t victim_page = victim_ptr[idx];
            auto current_it = state.block_to_logical.find(target_block);
            if (current_it != state.block_to_logical.end()) {
                const int64_t current_page = current_it->second;
                state.logical_to_block.erase(current_page);
                state.last_access_step.erase(current_page);
            }
            state.logical_to_block.erase(victim_page);
            state.last_access_step.erase(victim_page);
            state.logical_to_block[logical_page] = target_block;
            state.block_to_logical[target_block] = logical_page;
            state.last_access_step[logical_page] = access_ptr[row];
        }
        state.version += 1;
    }
}

// Thin py binding: validate + extract host pointers, then run the core with the
// GIL released (preserving previous behaviour). inline/process paths use this.
void lru_commit_installs_cpu(
    const std::vector<std::string>& request_ids,
    const std::string& layer_name,
    int64_t group_idx,
    torch::Tensor request_indices,
    torch::Tensor request_offsets,
    torch::Tensor logical_page_ids,
    torch::Tensor target_block_ids,
    torch::Tensor victim_page_ids,
    torch::Tensor access_steps,
    torch::Tensor request_success_mask) {
    check_cpu_i64_tensor(request_indices, "request_indices", 1);
    check_cpu_i64_tensor(request_offsets, "request_offsets", 1);
    check_cpu_i64_tensor(logical_page_ids, "logical_page_ids", 1);
    check_cpu_i64_tensor(target_block_ids, "target_block_ids", 1);
    check_cpu_i64_tensor(victim_page_ids, "victim_page_ids", 1);
    check_cpu_i64_tensor(access_steps, "access_steps", 1);
    check_cpu_i64_tensor(request_success_mask, "request_success_mask", 1);

    const int64_t num_requests = request_indices.size(0);
    TORCH_CHECK(request_offsets.size(0) == num_requests + 1,
                "request_offsets length mismatch");
    TORCH_CHECK(access_steps.size(0) >= num_requests,
                "access_steps length mismatch");
    TORCH_CHECK(request_success_mask.size(0) >= num_requests,
                "request_success_mask length mismatch");

    py::gil_scoped_release release;
    commit_installs_core_nogil(
        request_ids, layer_name, group_idx,
        request_indices.data_ptr<int64_t>(),
        request_offsets.data_ptr<int64_t>(),
        logical_page_ids.data_ptr<int64_t>(),
        target_block_ids.data_ptr<int64_t>(),
        victim_page_ids.data_ptr<int64_t>(),
        access_steps.data_ptr<int64_t>(),
        request_success_mask.data_ptr<int64_t>(),
        num_requests);
}

void lru_clear_cpu(py::object request_id_obj = py::none()) {
    std::lock_guard<std::mutex> lock(g_lru_mutex);
    if (request_id_obj.is_none()) {
        g_lru_states.clear();
        return;
    }
    const std::string request_id = py::cast<std::string>(request_id_obj);
    for (auto it = g_lru_states.begin(); it != g_lru_states.end();) {
        if (it->first.request_id == request_id) {
            it = g_lru_states.erase(it);
        } else {
            ++it;
        }
    }
}

// ---------------------------------------------------------------------------
// ScopedDevice: restore caller's CUDA device on scope exit
// ---------------------------------------------------------------------------

namespace {

struct ScopedDevice {
    int prev_device = 0;

    explicit ScopedDevice(int target_device)
    {
        CHECK_CUDA(cudaGetDevice(&prev_device));
        if (prev_device != target_device) {
            CHECK_CUDA(cudaSetDevice(target_device));
        }
    }

    ~ScopedDevice()
    {
        cudaSetDevice(prev_device);  // best-effort in dtor
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// TMA intrinsics (from reference)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(addr), "r"(arrive_count));
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_count)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(addr), "r"(tx_count));
}

__device__ __forceinline__ bool mbarrier_try_wait_parity(uint64_t* mbar, uint32_t phase)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    uint32_t done;
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n"
        "selp.b32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(done)
        : "r"(addr), "r"(phase));
    return done != 0;
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst,
    const CUtensorMap* tma_desc,
    int coord_col,
    int coord_row,
    uint64_t* mbar)
{
    uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint64_t desc = reinterpret_cast<uint64_t>(tma_desc);
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem), "l"(desc), "r"(coord_col), "r"(coord_row), "r"(mbar_addr)
        : "memory");
}

__device__ __forceinline__ void tma_store_2d(
    const CUtensorMap* tma_desc,
    const void* smem_src,
    int coord_col,
    int coord_row)
{
    uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
    uint64_t desc = reinterpret_cast<uint64_t>(tma_desc);
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
        :: "l"(desc), "r"(coord_col), "r"(coord_row), "r"(smem)
        : "memory");
}

__device__ __forceinline__ void tma_store_commit_and_wait()
{
    asm volatile("cp.async.bulk.commit_group;");
    asm volatile("cp.async.bulk.wait_group 0;");
}

// Build a Hopper TMA descriptor for a 2D [total_rows, TILE_C] uint8 matrix.
// The KV pool is viewed as raw bytes: [num_blocks * rows_per_page, TILE_C] uint8.
CUtensorMap create_tma_descriptor(
    const void* base_ptr,
    uint64_t total_rows,
    uint32_t tile_rows = TILE_R)
{
    CHECK_CU(cuInit(0));

    constexpr uint32_t rank = 2;
    uint64_t global_dim[rank] = {TILE_C, total_rows};
    uint64_t global_strides[rank - 1] = {TILE_C * sizeof(uint8_t)};
    uint32_t box_dim[rank] = {TILE_C, tile_rows};
    uint32_t elem_strides[rank] = {1, 1};

    CUtensorMap out{};
    CHECK_CU(cuTensorMapEncodeTiled(
        &out,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        rank,
        const_cast<void*>(base_ptr),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));

    return out;
}

PeerStoreMode parse_peer_store_mode(const char* value)
{
    if (value == nullptr) {
        return PeerStoreMode::ThreadStore;
    }

    std::string mode(value);
    for (char& c : mode) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }

    if (mode == "thread" || mode == "thread_store" || mode == "thread-store") {
        return PeerStoreMode::ThreadStore;
    }
    if (mode == "tma" || mode == "tma_store" || mode == "tma-store") {
        return PeerStoreMode::TmaStore;
    }
    if (mode == "tma_page" || mode == "tma-page" ||
        mode == "page_tma" || mode == "page-tma" || mode == "naive") {
        return PeerStoreMode::TmaPageStore;
    }

    TORCH_CHECK(false,
                "Invalid LSERVE_TMA_FETCH_PEER_STORE_MODE=", value,
                ". Expected one of: thread, tma, tma_page.");
}

PeerStoreMode get_peer_store_mode()
{
    return parse_peer_store_mode(std::getenv("LSERVE_TMA_FETCH_PEER_STORE_MODE"));
}

// Maximum logical pages per request for dedup bitmap (4096 pages = 256K tokens @ 64 tok/page)
constexpr int MAX_LOGICAL_PAGES_PER_REQUEST = 4096;
constexpr int BITMAP_WORDS_PER_REQUEST = MAX_LOGICAL_PAGES_PER_REQUEST / 32;  // 128

// ---------------------------------------------------------------------------
// Kernel 1a: detect_misses_kernel
//
// Single-pass with atomicAdd offset allocation + per-request deduplication.
// One block per request-row. Each thread scans a subset of selected pages.
//
// Outputs:
//   - miss_page_ids[]: flat deduplicated list for persistent kernel to fetch
//   - total_miss_count: number of unique miss pages
//   - page_to_staging_map[MAX_BATCH_SIZE * MAX_LOGICAL_PAGES_PER_REQUEST]:
//     maps (req_idx, page_id) → staging_index. Initialized to -1.
//     After kernel: page_to_staging_map[req * MAX_LOGICAL_PAGES + page] = slot
//     This is used by build_remote_page_table_kernel to construct per-row tables.
//
// Dedup: uses a global bitmap [MAX_BATCH_SIZE, BITMAP_WORDS_PER_REQUEST].
// For each (request, page_id), atomicOr sets the corresponding bit.
// Only the first thread to set a bit records the page in miss_page_ids
// and writes the staging index to page_to_staging_map.
// ---------------------------------------------------------------------------

// Per-row miss detection body, shared by detect_misses_kernel (one block per
// row) and pk_fetch_mega_kernel (grid-stride over rows). Uses only global
// atomics + per-thread page scan, so it is safe to call for multiple rows from
// the same block without inter-row syncing.
__device__ __forceinline__ void detect_misses_row_device(
    int row_idx,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ selected_pages,
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ row_to_request,
    int num_requests,
    int max_table_len,
    int budget,
    int tokens_per_block,
    BatchFetchRequest* __restrict__ request_buf,
    int32_t* __restrict__ total_miss_count,
    uint32_t* __restrict__ dedup_bitmap,
    int32_t* __restrict__ page_to_staging_map)
{
    const int ctx_len = context_lens[row_idx];
    const int max_pages = (ctx_len + tokens_per_block - 1) / tokens_per_block;
    const int req_idx = row_to_request[row_idx];
    if (req_idx < 0 || req_idx >= num_requests || req_idx >= MAX_BATCH_SIZE) {
        return;
    }

    const int32_t* row_selected = selected_pages + row_idx * budget;
    const int32_t* row_block_table = block_tables + req_idx * max_table_len;
    uint32_t* req_bitmap = dedup_bitmap + req_idx * BITMAP_WORDS_PER_REQUEST;
    int32_t* req_staging_map = page_to_staging_map + req_idx * MAX_LOGICAL_PAGES_PER_REQUEST;

    for (int i = threadIdx.x; i < budget; i += blockDim.x) {
        int32_t page_id = row_selected[i];
        if (page_id < 0 || page_id >= max_pages) continue;
        if (page_id >= MAX_LOGICAL_PAGES_PER_REQUEST) continue;
        int32_t block_id = row_block_table[page_id];
        if (block_id == REMOTE_BLOCK_ID) {
            int word_idx = page_id / 32;
            int bit_idx = page_id % 32;
            uint32_t mask = 1u << bit_idx;
            uint32_t old = atomicOr(&req_bitmap[word_idx], mask);
            if ((old & mask) == 0) {
                int32_t slot = atomicAdd(total_miss_count, 1);
                if (slot < MAX_TOTAL_MISS_PAGES) {
                    request_buf->miss_page_ids[slot] = page_id;
                    request_buf->miss_req_ids[slot] = req_idx;
                    req_staging_map[page_id] = slot;
                }
            }
        }
    }
}

// Write the batch-fetch request header. In detect_misses_kernel this runs on the
// last block to finish; in pk_fetch_mega_kernel it runs on one designated thread
// after a grid barrier. Shared so both use the exact same header layout.
__device__ __forceinline__ void write_fetch_request_header_device(
    BatchFetchRequest* __restrict__ request_buf,
    const int32_t* __restrict__ row_to_slot,
    const int32_t* __restrict__ row_to_slot_epoch,
    int32_t total_miss,
    int num_requests,
    int32_t request_tag,
    int32_t layer_idx)
{
    request_buf->request_tag = request_tag;
    request_buf->layer_idx = layer_idx;
    request_buf->num_requests = num_requests;
    request_buf->total_miss_pages = min(total_miss, MAX_TOTAL_MISS_PAGES);
    for (int i = 0; i < num_requests && i < MAX_BATCH_SIZE; ++i) {
        request_buf->row_to_slot[i] = row_to_slot[i];
        request_buf->row_to_slot_epoch[i] = row_to_slot_epoch[i];
    }
    __threadfence_system();  // ensure all writes visible to peer GPU
}

__global__ void detect_misses_kernel(
    const int32_t* __restrict__ block_tables,    // [num_requests, max_table_len]
    const int32_t* __restrict__ selected_pages,  // [num_rows, budget]
    const int32_t* __restrict__ context_lens,    // [num_rows]
    const int32_t* __restrict__ row_to_request,  // [num_rows] -> request index
    const int32_t* __restrict__ row_to_slot,     // [num_requests] -> producer pk_slot
    const int32_t* __restrict__ row_to_slot_epoch, // [num_requests] -> expected slot epoch
    int num_requests,
    int num_rows,
    int max_table_len,
    int budget,
    int tokens_per_block,
    // Outputs
    BatchFetchRequest* __restrict__ request_buf,
    int32_t* __restrict__ total_miss_count,
    int32_t* __restrict__ blocks_done_counter,  // pre-zeroed, for last-block detection
    uint32_t* __restrict__ dedup_bitmap,        // pre-zeroed, [MAX_BATCH_SIZE, BITMAP_WORDS_PER_REQUEST]
    int32_t* __restrict__ page_to_staging_map,  // pre-filled with -1, [MAX_BATCH_SIZE * MAX_LOGICAL_PAGES_PER_REQUEST]
    int32_t request_tag,
    int32_t layer_idx)
{
    const int row_idx = blockIdx.x;
    if (row_idx >= num_rows) return;

    detect_misses_row_device(
        row_idx, block_tables, selected_pages, context_lens, row_to_request,
        num_requests, max_table_len, budget, tokens_per_block,
        request_buf, total_miss_count, dedup_bitmap, page_to_staging_map);

    __syncthreads();

    // Last-block finalization: write header
    if (threadIdx.x == 0) {
        int32_t finished = atomicAdd(blocks_done_counter, 1);
        if (finished == gridDim.x - 1) {
            int32_t total = atomicAdd(total_miss_count, 0);
            write_fetch_request_header_device(
                request_buf, row_to_slot, row_to_slot_epoch,
                total, num_requests, request_tag, layer_idx);
        }
    }
}

__global__ void split_selected_pages_by_residency_kernel(
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ selected_pages,
    int32_t* __restrict__ local_pages,
    int32_t* __restrict__ remote_pages,
    int num_rows,
    int num_heads,
    int budget,
    int table_rows,
    int max_table_len)
{
    const int total = num_rows * num_heads * budget;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += blockDim.x * gridDim.x) {
        const int row_head = idx / budget;
        const int row_idx = row_head / num_heads;

        if (row_idx >= table_rows) {
            local_pages[idx] = 0;
            remote_pages[idx] = 0;
            continue;
        }

        const int32_t page_id = selected_pages[idx];
        if (page_id < 0 || page_id >= max_table_len) {
            local_pages[idx] = -1;
            remote_pages[idx] = -1;
            continue;
        }

        const int32_t block_id = block_tables[row_idx * max_table_len + page_id];
        if (block_id >= 0) {
            local_pages[idx] = page_id;
            remote_pages[idx] = -1;
        } else if (block_id == REMOTE_BLOCK_ID) {
            local_pages[idx] = -1;
            remote_pages[idx] = page_id;
        } else {
            local_pages[idx] = -1;
            remote_pages[idx] = -1;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1b: build_remote_page_table_kernel
//
// Builds a compact per-row remote page table for Phase 4 remote attention.
// Runs AFTER detect_misses_kernel (needs page_to_staging_map filled).
//
// For each row, scans its selected_pages. For remote entries, looks up the
// staging index from page_to_staging_map and writes to the compact output.
//
// Outputs:
//   remote_page_table[num_rows, budget]: staging index for each remote page
//     in the order they appear in selected_pages (compact, left-packed).
//     Unused slots are -1.
//   remote_page_counts[num_rows]: number of remote pages per row.
//
// The remote attention kernel uses remote_page_table to know which staging
// slots to read for each row, and remote_page_counts for the loop bound.
// ---------------------------------------------------------------------------

__global__ void build_remote_page_table_kernel(
    const int32_t* __restrict__ block_tables,        // [num_requests, max_table_len]
    const int32_t* __restrict__ selected_pages,      // [num_rows, budget]
    const int32_t* __restrict__ context_lens,        // [num_rows]
    const int32_t* __restrict__ row_to_request,      // [num_rows]
    const int32_t* __restrict__ page_to_staging_map, // [MAX_BATCH_SIZE * MAX_LOGICAL_PAGES_PER_REQUEST]
    int num_rows,
    int max_table_len,
    int budget,
    int tokens_per_block,
    // Outputs
    int32_t* __restrict__ remote_page_table,         // [num_rows, budget] — compact staging indices
    int32_t* __restrict__ remote_page_counts)        // [num_rows]
{
    const int row_idx = blockIdx.x;
    if (row_idx >= num_rows) return;

    const int ctx_len = context_lens[row_idx];
    const int max_pages = (ctx_len + tokens_per_block - 1) / tokens_per_block;
    const int req_idx = row_to_request[row_idx];

    const int32_t* row_selected = selected_pages + row_idx * budget;
    const int32_t* row_block_table = block_tables + req_idx * max_table_len;
    const int32_t* req_staging_map = page_to_staging_map + req_idx * MAX_LOGICAL_PAGES_PER_REQUEST;

    // Output row base
    int32_t* out_row = remote_page_table + row_idx * budget;

    // Use shared memory for per-row atomic counter (compact packing)
    __shared__ int32_t s_count;
    if (threadIdx.x == 0) {
        s_count = 0;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < budget; i += blockDim.x) {
        int32_t page_id = row_selected[i];

        if (page_id < 0 || page_id >= max_pages) continue;
        if (page_id >= MAX_LOGICAL_PAGES_PER_REQUEST) continue;

        int32_t block_id = row_block_table[page_id];

        if (block_id == REMOTE_BLOCK_ID) {
            // Lookup staging index from map (written by detect_misses_kernel)
            int32_t staging_idx = req_staging_map[page_id];
            if (staging_idx >= 0) {
                // Compact-pack into output row
                int32_t out_slot = atomicAdd(&s_count, 1);
                if (out_slot < budget) {
                    out_row[out_slot] = staging_idx;
                }
            }
        }
    }

    __syncthreads();

    // Write final count for this row
    if (threadIdx.x == 0) {
        remote_page_counts[row_idx] = s_count;
    }
}

// Per-row build body, shared by build_remote_page_table_with_lru_inputs_kernel
// (one block per row) and pk_fetch_mega_kernel (grid-stride over rows). Declares
// its own block-shared counters; each call resets them, so a block may call it
// for multiple rows in sequence. Self-initializes the row's output slots to -1 so
// the host can allocate the tables with torch::empty.
__device__ __forceinline__ void build_row_device(
    int row_idx,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ selected_pages,
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ row_to_request,
    const int32_t* __restrict__ page_to_staging_map,
    int num_requests,
    int max_table_len,
    int budget,
    int tokens_per_block,
    int32_t* __restrict__ remote_page_table,
    int32_t* __restrict__ remote_page_counts,
    int32_t* __restrict__ remote_page_ids,
    int32_t* __restrict__ local_page_ids,
    int32_t* __restrict__ local_page_counts)
{
    int32_t* remote_out_row = remote_page_table + row_idx * budget;
    int32_t* remote_page_row = remote_page_ids + row_idx * budget;
    int32_t* local_page_row = local_page_ids + row_idx * budget;
    for (int i = threadIdx.x; i < budget; i += blockDim.x) {
        remote_out_row[i] = -1;
        remote_page_row[i] = -1;
        local_page_row[i] = -1;
    }
    if (threadIdx.x == 0) {
        remote_page_counts[row_idx] = 0;
        local_page_counts[row_idx] = 0;
    }
    __syncthreads();

    const int req_idx = row_to_request[row_idx];
    if (req_idx < 0 || req_idx >= num_requests || req_idx >= MAX_BATCH_SIZE) {
        return;  // counts already 0, table rows already -1
    }

    const int ctx_len = context_lens[row_idx];
    const int max_pages = (ctx_len + tokens_per_block - 1) / tokens_per_block;
    const int32_t* row_selected = selected_pages + row_idx * budget;
    const int32_t* row_block_table = block_tables + req_idx * max_table_len;
    const int32_t* req_staging_map = page_to_staging_map + req_idx * MAX_LOGICAL_PAGES_PER_REQUEST;

    __shared__ int32_t s_remote_count;
    __shared__ int32_t s_local_count;
    if (threadIdx.x == 0) {
        s_remote_count = 0;
        s_local_count = 0;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < budget; i += blockDim.x) {
        const int32_t page_id = row_selected[i];
        if (page_id < 0 || page_id >= max_pages) continue;
        if (page_id >= max_table_len || page_id >= MAX_LOGICAL_PAGES_PER_REQUEST) continue;

        const int32_t block_id = row_block_table[page_id];
        if (block_id == REMOTE_BLOCK_ID) {
            const int32_t staging_idx = req_staging_map[page_id];
            if (staging_idx >= 0) {
                const int32_t out_slot = atomicAdd(&s_remote_count, 1);
                if (out_slot < budget) {
                    remote_out_row[out_slot] = staging_idx;
                    remote_page_row[out_slot] = page_id;
                }
            }
        } else if (block_id >= 0) {
            const int32_t out_slot = atomicAdd(&s_local_count, 1);
            if (out_slot < budget) {
                local_page_row[out_slot] = page_id;
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        remote_page_counts[row_idx] = s_remote_count;
        local_page_counts[row_idx] = s_local_count;
    }
}

__global__ void build_remote_page_table_with_lru_inputs_kernel(
    const int32_t* __restrict__ block_tables,        // [num_requests, max_table_len]
    const int32_t* __restrict__ selected_pages,      // [num_rows, budget]
    const int32_t* __restrict__ context_lens,        // [num_rows]
    const int32_t* __restrict__ row_to_request,      // [num_rows]
    const int32_t* __restrict__ page_to_staging_map, // [MAX_BATCH_SIZE * MAX_LOGICAL_PAGES_PER_REQUEST]
    int num_rows,
    int num_requests,
    int max_table_len,
    int budget,
    int tokens_per_block,
    // Outputs
    int32_t* __restrict__ remote_page_table,         // [num_rows, budget] compact staging indices
    int32_t* __restrict__ remote_page_counts,        // [num_rows]
    int32_t* __restrict__ remote_page_ids,           // [num_rows, budget] compact logical page ids
    int32_t* __restrict__ local_page_ids,            // [num_rows, budget] compact selected local page ids
    int32_t* __restrict__ local_page_counts)         // [num_rows]
{
    const int row_idx = blockIdx.x;
    if (row_idx >= num_rows) return;
    build_row_device(
        row_idx, block_tables, selected_pages, context_lens, row_to_request,
        page_to_staging_map, num_requests, max_table_len, budget, tokens_per_block,
        remote_page_table, remote_page_counts, remote_page_ids,
        local_page_ids, local_page_counts);
}

__global__ void build_remote_page_table_for_heads_kernel(
    const int32_t* __restrict__ block_tables,        // [num_requests, max_table_len]
    const int32_t* __restrict__ selected_pages,      // [num_row_heads, budget]
    const int32_t* __restrict__ context_lens,        // [num_requests]
    const int32_t* __restrict__ row_to_request,      // [num_row_heads]
    const int32_t* __restrict__ page_to_staging_map, // [MAX_BATCH_SIZE * MAX_LOGICAL_PAGES_PER_REQUEST]
    int num_row_heads,
    int num_requests,
    int max_table_len,
    int budget,
    int tokens_per_block,
    int32_t* __restrict__ remote_page_table,         // [num_row_heads, budget]
    int32_t* __restrict__ remote_page_counts)        // [num_row_heads]
{
    const int row_idx = blockIdx.x;
    if (row_idx >= num_row_heads) return;

    const int req_idx = row_to_request[row_idx];
    if (req_idx < 0 || req_idx >= num_requests || req_idx >= MAX_BATCH_SIZE) {
        if (threadIdx.x == 0) remote_page_counts[row_idx] = 0;
        return;
    }

    const int ctx_len = context_lens[req_idx];
    const int max_pages = (ctx_len + tokens_per_block - 1) / tokens_per_block;
    const int32_t* row_selected = selected_pages + row_idx * budget;
    const int32_t* row_block_table = block_tables + req_idx * max_table_len;
    const int32_t* req_staging_map = page_to_staging_map + req_idx * MAX_LOGICAL_PAGES_PER_REQUEST;
    int32_t* out_row = remote_page_table + row_idx * budget;

    __shared__ int32_t s_count;
    if (threadIdx.x == 0) s_count = 0;
    __syncthreads();

    for (int i = threadIdx.x; i < budget; i += blockDim.x) {
        const int32_t page_id = row_selected[i];
        if (page_id < 0 || page_id >= max_pages) continue;
        if (page_id >= max_table_len || page_id >= MAX_LOGICAL_PAGES_PER_REQUEST) continue;
        if (row_block_table[page_id] != REMOTE_BLOCK_ID) continue;

        const int32_t staging_idx = req_staging_map[page_id];
        if (staging_idx >= 0) {
            const int32_t out_slot = atomicAdd(&s_count, 1);
            if (out_slot < budget) out_row[out_slot] = staging_idx;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) remote_page_counts[row_idx] = s_count;
}

__global__ void build_remote_pointer_table_kernel(
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ row_to_request,
    const int32_t* __restrict__ page_to_staging_map,
    int64_t* __restrict__ pointer_table,
    int num_rows,
    int num_requests,
    int max_pages,
    int64_t staging_base_ptr,
    int64_t staging_page_stride,
    int64_t v_offset_in_staging)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_rows * max_pages;
    if (idx >= total) return;

    const int row = idx / max_pages;
    const int page = idx - row * max_pages;
    const int req_idx = row_to_request[row];
    if (req_idx < 0 || req_idx >= num_requests || req_idx >= MAX_BATCH_SIZE ||
        page >= MAX_LOGICAL_PAGES_PER_REQUEST) {
        return;
    }

    const int32_t block_id = block_tables[req_idx * max_pages + page];
    if (block_id != REMOTE_BLOCK_ID) return;

    const int32_t staging_idx =
        page_to_staging_map[req_idx * MAX_LOGICAL_PAGES_PER_REQUEST + page];
    if (staging_idx < 0) return;

    const int64_t page_base = staging_base_ptr +
        static_cast<int64_t>(staging_idx) * staging_page_stride;
    const int64_t base_offset = static_cast<int64_t>(row) * 2 * max_pages;
    pointer_table[base_offset + page] = page_base;
    pointer_table[base_offset + max_pages + page] = page_base + v_offset_in_staging;
}

__global__ void gather_staging_pages_kernel(
    const int64_t* __restrict__ staging_indices,
    const uint8_t* __restrict__ staging_base,
    uint8_t* __restrict__ output,
    int64_t total_bytes,
    int64_t page_stride)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_bytes) return;
    const int64_t page = idx / page_stride;
    const int64_t byte = idx - page * page_stride;
    const int64_t staging_idx = staging_indices[page];
    output[idx] = staging_base[staging_idx * page_stride + byte];
}

// ---------------------------------------------------------------------------
// scatter_staging_pages_to_blocks: install PK/TMA LRU staging pages into decode
// KV cache blocks in a SINGLE kernel launch (replaces the per-page ctypes
// cudaMemcpyAsync loop). For each page p, copy page_stride bytes from
// staging_base + staging_indices[p]*page_stride to
// base_k + target_block_ids[p]*page_stride.
// ---------------------------------------------------------------------------

// Vectorized fast path: page_stride % 16 == 0. One (grid-strided) block per
// page, threads cooperate over 16-byte chunks -> coalesced 128-bit copies.
__global__ void scatter_staging_pages_to_blocks_vec16_kernel(
    const int64_t* __restrict__ target_block_ids,
    const int64_t* __restrict__ staging_indices,
    const uint8_t* __restrict__ staging_base,
    uint8_t* __restrict__ base_k,
    int64_t num_pages,
    int64_t page_stride)
{
    const int64_t n16 = page_stride >> 4;  // 16-byte chunks per page
    for (int64_t p = blockIdx.x; p < num_pages; p += gridDim.x) {
        const uint4* src = reinterpret_cast<const uint4*>(
            staging_base + staging_indices[p] * page_stride);
        uint4* dst = reinterpret_cast<uint4*>(
            base_k + target_block_ids[p] * page_stride);
        for (int64_t i = threadIdx.x; i < n16; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

// Byte fallback: grid-strided over total bytes (mirrors gather kernel above),
// for the rare page_stride not divisible by 16.
__global__ void scatter_staging_pages_to_blocks_bytes_kernel(
    const int64_t* __restrict__ target_block_ids,
    const int64_t* __restrict__ staging_indices,
    const uint8_t* __restrict__ staging_base,
    uint8_t* __restrict__ base_k,
    int64_t total_bytes,
    int64_t page_stride)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_bytes) return;
    const int64_t page = idx / page_stride;
    const int64_t byte = idx - page * page_stride;
    base_k[target_block_ids[page] * page_stride + byte] =
        staging_base[staging_indices[page] * page_stride + byte];
}

// ---------------------------------------------------------------------------
// Kernel 2: fire_and_wait_kernel
//
// 1 block, 32 threads. Only thread 0 does real work.
// Signals prefill persistent kernel and polls for completion.
// ---------------------------------------------------------------------------

// Signal-prefill + poll-completion body, run by a SINGLE thread. Shared by
// fire_and_wait_kernel (block 0, thread 0) and pk_fetch_mega_kernel (one
// designated thread after the detect grid barrier).
__device__ __forceinline__ void fire_and_wait_device(
    const int32_t* __restrict__ total_miss_count,
    int32_t* __restrict__ peer_request_signal,
    int32_t* __restrict__ local_completion_signal,
    FetchStatus* __restrict__ status,
    int32_t request_tag,
    int32_t timeout_iters)
{
    const uint64_t t0 = clock64();
    const int32_t miss_count = *total_miss_count;

    status->error_code = 0;
    status->last_completed_tag = 0;
    status->miss_count = miss_count;
    status->poll_iters = 0;
    status->load_reset_cycles = 0;
    status->fence_system_cycles = 0;
    status->signal_cycles = 0;
    status->poll_cycles = 0;
    status->completion_cycles = 0;
    status->total_cycles = 0;
    atomicExch(local_completion_signal, 0);
    const uint64_t t_after_reset = clock64();
    status->load_reset_cycles = t_after_reset - t0;

    // Fast path: no misses
    if (miss_count == 0) {
        status->error_code = 0;
        status->last_completed_tag = request_tag;
        status->total_cycles = clock64() - t0;
        return;
    }

    // Overflow check
    if (miss_count > MAX_TOTAL_MISS_PAGES) {
        status->error_code = 2;
        status->total_cycles = clock64() - t0;
        return;
    }

    const uint64_t t_before_fence = clock64();
    __threadfence_system();  // ensure request_buf writes visible to peer
    const uint64_t t_after_fence = clock64();
    status->fence_system_cycles = t_after_fence - t_before_fence;

    // Signal prefill: write request_tag to peer signal address
    atomicExch(peer_request_signal, request_tag);
    const uint64_t t_after_signal = clock64();
    status->signal_cycles = t_after_signal - t_after_fence;

    // Poll for completion
    const int32_t loop_iters = timeout_iters > 0 ? timeout_iters : 0;
    const uint64_t t_poll_start = clock64();
    for (int i = 0; i < loop_iters; i++) {
        int32_t completed = atomicAdd(local_completion_signal, 0);
        if (completed == request_tag) {
            const uint64_t t_poll_done = clock64();
            atomicExch(local_completion_signal, 0);  // reset
            __threadfence();
            const uint64_t t_done = clock64();
            status->poll_iters = i + 1;
            status->poll_cycles = t_poll_done - t_poll_start;
            status->completion_cycles = t_done - t_poll_done;
            status->error_code = 0;
            status->last_completed_tag = request_tag;
            status->total_cycles = t_done - t0;
            return;
        }
        __nanosleep(100);
    }

    const int32_t completed = atomicAdd(local_completion_signal, 0);
    const uint64_t t_poll_done = clock64();
    status->poll_iters = loop_iters + 1;
    status->poll_cycles = t_poll_done - t_poll_start;
    if (completed == request_tag) {
        atomicExch(local_completion_signal, 0);
        __threadfence();
        const uint64_t t_done = clock64();
        status->completion_cycles = t_done - t_poll_done;
        status->error_code = 0;
        status->last_completed_tag = request_tag;
        status->total_cycles = t_done - t0;
        return;
    }

    // Timeout
    status->error_code = 1;
    status->last_completed_tag = completed;
    status->total_cycles = clock64() - t0;
}

__global__ void fire_and_wait_kernel(
    const int32_t* __restrict__ total_miss_count,   // device-local (from detect_misses)
    int32_t* __restrict__ peer_request_signal,      // on prefill GPU (peer-mapped)
    int32_t* __restrict__ local_completion_signal,  // on decode GPU (local)
    FetchStatus* __restrict__ status,
    int32_t request_tag,
    int32_t timeout_iters)
{
    if (threadIdx.x != 0) return;
    fire_and_wait_device(total_miss_count, peer_request_signal,
                         local_completion_signal, status, request_tag,
                         timeout_iters);
}

// Split of fire_and_wait for the OVERLAP path: fire_device only signals prefill
// (returns immediately, no polling) so the decode stream can run local attention
// while prefill gathers; wait_device polls later. Terminal status (error_code /
// last_completed_tag / miss_count) is numerically identical to fire_and_wait_device;
// the per-stage cycle-timing fields are omitted (metrics uses the unsplit path).
__device__ __forceinline__ void fire_device(
    const int32_t* __restrict__ total_miss_count,
    int32_t* __restrict__ peer_request_signal,
    int32_t* __restrict__ local_completion_signal,
    FetchStatus* __restrict__ status,
    int32_t request_tag)
{
    const int32_t miss_count = *total_miss_count;
    status->error_code = 0;
    status->last_completed_tag = 0;
    status->miss_count = miss_count;
    status->poll_iters = 0;
    atomicExch(local_completion_signal, 0);

    if (miss_count == 0) {
        status->last_completed_tag = request_tag;  // nothing to fetch
        return;
    }
    if (miss_count > MAX_TOTAL_MISS_PAGES) {
        status->error_code = 2;  // overflow; do not signal
        return;
    }
    __threadfence_system();  // ensure request_buf writes visible to peer
    atomicExch(peer_request_signal, request_tag);  // signal prefill (no wait)
}

__device__ __forceinline__ void wait_device(
    const int32_t* __restrict__ total_miss_count,
    int32_t* __restrict__ local_completion_signal,
    FetchStatus* __restrict__ status,
    int32_t request_tag,
    int32_t timeout_iters)
{
    const int32_t miss_count = *total_miss_count;
    if (miss_count == 0 || miss_count > MAX_TOTAL_MISS_PAGES) {
        return;  // fire_device already wrote terminal status; nothing to poll
    }
    const int32_t loop_iters = timeout_iters > 0 ? timeout_iters : 0;
    for (int i = 0; i < loop_iters; i++) {
        int32_t completed = atomicAdd(local_completion_signal, 0);
        if (completed == request_tag) {
            atomicExch(local_completion_signal, 0);
            __threadfence();
            status->poll_iters = i + 1;
            status->error_code = 0;
            status->last_completed_tag = request_tag;
            return;
        }
        __nanosleep(100);
    }
    const int32_t completed = atomicAdd(local_completion_signal, 0);
    status->poll_iters = loop_iters + 1;
    if (completed == request_tag) {
        atomicExch(local_completion_signal, 0);
        __threadfence();
        status->error_code = 0;
        status->last_completed_tag = request_tag;
        return;
    }
    status->error_code = 1;  // timeout
    status->last_completed_tag = completed;
}

__global__ void pk_fire_kernel(
    const int32_t* __restrict__ total_miss_count,
    int32_t* __restrict__ peer_request_signal,
    int32_t* __restrict__ local_completion_signal,
    FetchStatus* __restrict__ status,
    int32_t request_tag)
{
    if (threadIdx.x != 0) return;
    fire_device(total_miss_count, peer_request_signal, local_completion_signal,
                status, request_tag);
}

__global__ void pk_wait_kernel(
    const int32_t* __restrict__ total_miss_count,
    int32_t* __restrict__ local_completion_signal,
    FetchStatus* __restrict__ status,
    int32_t request_tag,
    int32_t timeout_iters)
{
    if (threadIdx.x != 0) return;
    wait_device(total_miss_count, local_completion_signal, status, request_tag,
                timeout_iters);
}

// ---------------------------------------------------------------------------
// pk_fetch_mega_kernel: the whole PK fetch hot path (reset -> detect ->
// fire_and_wait -> build) in ONE cooperative launch, collapsing ~9 host launches
// into 1. Requires cudaLaunchCooperativeKernel so grid.sync() is valid between
// phases. grid-stride over rows with a fixed, fully-resident grid => works for
// any num_rows (no batch cap, no size fallback). All buffers are passed in (no
// device alloc inside); the host does output-tensor alloc + the single status
// D2H around the launch. Tag/shapes are ordinary launch args (not baked), which
// is exactly why this avoids the CUDA-graph replay hazards.
// ---------------------------------------------------------------------------
__global__ void pk_fetch_mega_kernel(
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ selected_pages,
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ row_to_request,
    const int32_t* __restrict__ row_to_slot,
    const int32_t* __restrict__ row_to_slot_epoch,
    int num_requests,
    int num_rows,
    int max_table_len,
    int budget,
    int tokens_per_block,
    int32_t request_tag,
    int32_t layer_idx,
    int32_t timeout_iters,
    // g_worker device state (passed in as raw pointers)
    BatchFetchRequest* __restrict__ request_buf,
    int32_t* __restrict__ total_miss_count,
    uint32_t* __restrict__ dedup_bitmap,
    int32_t* __restrict__ page_to_staging_map,
    int32_t* __restrict__ peer_request_signal,
    int32_t* __restrict__ local_completion_signal,
    FetchStatus* __restrict__ status,
    int bitmap_words,
    int staging_words,
    int status_words,
    // outputs (host pre-allocated with torch::empty/zeros)
    int32_t* __restrict__ remote_page_table,
    int32_t* __restrict__ remote_page_counts,
    int32_t* __restrict__ remote_page_ids,
    int32_t* __restrict__ local_page_ids,
    int32_t* __restrict__ local_page_counts)
{
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const int gstride = gridDim.x * blockDim.x;

    // P0: reset device state (replaces the 5 host cudaMemsetAsync). All resident
    // blocks help, so the 4MB page_to_staging_map clear gets full bandwidth.
    for (int i = gtid; i < staging_words; i += gstride) page_to_staging_map[i] = -1;
    for (int i = gtid; i < bitmap_words; i += gstride) dedup_bitmap[i] = 0u;
    for (int i = gtid; i < status_words; i += gstride)
        reinterpret_cast<int32_t*>(status)[i] = 0;
    if (gtid == 0) *total_miss_count = 0;
    grid.sync();

    // P1: detect misses, grid-stride over rows.
    for (int r = blockIdx.x; r < num_rows; r += gridDim.x) {
        detect_misses_row_device(
            r, block_tables, selected_pages, context_lens, row_to_request,
            num_requests, max_table_len, budget, tokens_per_block,
            request_buf, total_miss_count, dedup_bitmap, page_to_staging_map);
    }
    grid.sync();  // all miss writes complete + visible before header/signal

    // P2: one designated thread writes the request header and does signal+spin.
    // Every other thread parks at the next grid barrier until it finishes.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        write_fetch_request_header_device(
            request_buf, row_to_slot, row_to_slot_epoch,
            *total_miss_count, num_requests, request_tag, layer_idx);
        fire_and_wait_device(
            total_miss_count, peer_request_signal, local_completion_signal,
            status, request_tag, timeout_iters);
    }
    grid.sync();

    // P3: build remote/LRU tables, grid-stride over rows.
    for (int r = blockIdx.x; r < num_rows; r += gridDim.x) {
        build_row_device(
            r, block_tables, selected_pages, context_lens, row_to_request,
            page_to_staging_map, num_requests, max_table_len, budget,
            tokens_per_block, remote_page_table, remote_page_counts,
            remote_page_ids, local_page_ids, local_page_counts);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: prefill_persistent_gather_kernel
//
// Persistent kernel on prefill GPU (4 SMs).
//
// DEADLOCK-FREE DESIGN (following reference sparse_attn_persistent_tma.cu):
//   - Thread 0 reads signal, broadcasts via shared memory -> all threads agree
//   - Per-block `s_last_tag` prevents re-entry by fast blocks
//   - Signal is cleared ONLY by the LAST block to finish (not at start)
//   - TMA double-buffered gather pipeline for 184 GB/s bandwidth
//   - Exponential backoff nanosleep when idle
// ---------------------------------------------------------------------------

__device__ static int32_t g_slots_finished = 0;

__device__ __forceinline__ void timing_atomic_add_u64(uint64_t* dst, uint64_t value)
{
    atomicAdd(reinterpret_cast<unsigned long long*>(dst),
              static_cast<unsigned long long>(value));
}

__device__ __forceinline__ void timing_atomic_max_u64(uint64_t* dst, uint64_t value)
{
    atomicMax(reinterpret_cast<unsigned long long*>(dst),
              static_cast<unsigned long long>(value));
}

__device__ __forceinline__ void reset_prefill_gather_timing(
    PrefillGatherTiming* timing,
    int32_t request_tag,
    int32_t total_pages,
    int32_t peer_store_mode)
{
    timing->request_tag = 0;
    timing->total_pages = total_pages;
    timing->completed_blocks = 0;
    timing->peer_store_mode = peer_store_mode;
    timing->init_wait_cycles = 0;
    timing->page_lookup_cycles = 0;
    timing->tma_issue_cycles = 0;
    timing->tma_wait_cycles = 0;
    timing->peer_store_cycles = 0;
    timing->page_loop_cycles = 0;
    timing->tma_commit_cycles = 0;
    timing->gather_total_cycles = 0;
    timing->gather_total_max_cycles = 0;
    timing->fence_system_cycles = 0;
    timing->completion_signal_cycles = 0;
    timing->active_total_cycles = 0;
    timing->active_total_max_cycles = 0;
    __threadfence_system();
    atomicExch(&timing->request_tag, request_tag);
}

__device__ __forceinline__ int32_t lookup_physical_page(
    const BatchFetchRequest* request_buf,
    int miss_index,
    int32_t logical_page,
    const int32_t* fallback_block_table,
    const int32_t* req_block_table,
    const int32_t* slot_epoch,
    const int32_t* layer_to_group,
    int num_layer_to_group,
    int num_block_table_groups)
{
    if (req_block_table == nullptr || slot_epoch == nullptr ||
        layer_to_group == nullptr || num_layer_to_group <= 0 ||
        num_block_table_groups <= 0) {
        return fallback_block_table[logical_page];
    }
    const int layer_idx = request_buf->layer_idx;
    if (layer_idx < 0 || layer_idx >= num_layer_to_group) return -1;
    const int group_idx = layer_to_group[layer_idx];
    if (group_idx < 0 || group_idx >= num_block_table_groups) return -1;
    if (miss_index < 0 || miss_index >= request_buf->total_miss_pages) return -1;
    const int req_idx = request_buf->miss_req_ids[miss_index];
    if (req_idx < 0 || req_idx >= request_buf->num_requests ||
        req_idx >= MAX_BATCH_SIZE) {
        return -1;
    }
    const int pk_slot = request_buf->row_to_slot[req_idx];
    const int expected_epoch = request_buf->row_to_slot_epoch[req_idx];
    if (pk_slot < 0 || pk_slot >= MAX_PK_SLOTS) return -1;
    if (expected_epoch <= 0 || slot_epoch[pk_slot] != expected_epoch) return -1;
    if (logical_page < 0 || logical_page >= MAX_LOGICAL_PAGES_PER_REQUEST) return -1;
    const int64_t offset =
        (static_cast<int64_t>(group_idx) * MAX_PK_SLOTS + pk_slot) *
            MAX_LOGICAL_PAGES_PER_REQUEST +
        logical_page;
    return req_block_table[offset];
}

// Double-buffered TMA gather: load from KV cache, store to peer staging
__device__ void run_gather_pages_tiled(
    const CUtensorMap* tma_desc,
    const CUtensorMap* peer_staging_tma_desc,
    uint8_t* peer_staging,
    const BatchFetchRequest* request_buf,
    const int32_t* block_table,
    const int32_t* req_block_table,
    const int32_t* slot_epoch,
    const int32_t* layer_to_group,
    int max_pages_per_request,
    int num_layer_to_group,
    int num_block_table_groups,
    int rows_per_page,
    int bytes_per_page,
    PeerStoreMode peer_store_mode,
    PrefillGatherTiming* timing)
{
    __shared__ alignas(128) uint8_t tile[2][TILE_R * TILE_C];
    __shared__ alignas(8) uint64_t mbar[2];
    int phase[2] = {0, 0};

    const int tid = threadIdx.x;
    const int tiles_per_page = rows_per_page / TILE_R;
    const int total_pages = request_buf->total_miss_pages;

    uint64_t page_lookup_cycles = 0;
    uint64_t tma_issue_cycles = 0;
    uint64_t tma_wait_cycles = 0;
    uint64_t peer_store_cycles = 0;
    uint64_t page_loop_cycles = 0;
    uint64_t tma_commit_cycles = 0;
    const uint64_t gather_start = tid == 0 ? clock64() : 0;

    if (tid == 0) {
        mbarrier_init(&mbar[0], 1);
        mbarrier_init(&mbar[1], 1);
    }
    __syncthreads();

    for (int p = blockIdx.x; p < total_pages; p += gridDim.x) {
        const uint64_t page_start = tid == 0 ? clock64() : 0;
        const uint64_t lookup_start = tid == 0 ? page_start : 0;
        int32_t logical_page = request_buf->miss_page_ids[p];

        int32_t physical_page = lookup_physical_page(
            request_buf, p, logical_page, block_table, req_block_table,
            slot_epoch, layer_to_group, num_layer_to_group,
            num_block_table_groups);
        if (tid == 0) page_lookup_cycles += clock64() - lookup_start;
        if (physical_page < 0) continue;

        const int src_row_base = physical_page * rows_per_page;
        uint8_t* dst_page = peer_staging +
            static_cast<int64_t>(p) * bytes_per_page;

        int load_idx = 0;
        int store_idx = 0;

        // Prologue: start first TMA load
        if (tiles_per_page > 0 && tid == 0) {
            const uint64_t issue_start = clock64();
            mbarrier_arrive_expect_tx(&mbar[0], TILE_BYTES);
            tma_load_2d(&tile[0][0], tma_desc, 0,
                        src_row_base + 0 * TILE_R, &mbar[0]);
            tma_issue_cycles += clock64() - issue_start;
            load_idx = 1;
        }
        __syncthreads();

        // Pipeline loop: load next tile while storing current
        while (store_idx < tiles_per_page) {
            // Issue next TMA load (ahead of store)
            if (load_idx < tiles_per_page && tid == 0) {
                const uint64_t issue_start = clock64();
                mbarrier_arrive_expect_tx(&mbar[load_idx % 2], TILE_BYTES);
                tma_load_2d(&tile[load_idx % 2][0], tma_desc, 0,
                            src_row_base + load_idx * TILE_R,
                            &mbar[load_idx % 2]);
                tma_issue_cycles += clock64() - issue_start;
                load_idx++;
            }

            int current_buf = store_idx % 2;

            // Wait for TMA load to complete (all threads spin on mbarrier)
            const uint64_t wait_start = tid == 0 ? clock64() : 0;
            while (!mbarrier_try_wait_parity(&mbar[current_buf],
                                              phase[current_buf])) {}
            if (tid == 0) tma_wait_cycles += clock64() - wait_start;

            const uint64_t store_start = tid == 0 ? clock64() : 0;
            if (peer_store_mode == PeerStoreMode::TmaStore) {
                if (tid == 0) {
                    const int dst_row_base = p * rows_per_page;
                    tma_store_2d(peer_staging_tma_desc,
                                 &tile[current_buf][0],
                                 0,
                                 dst_row_base + store_idx * TILE_R);
                }
            } else {
                // Store tile to peer staging (thread-cooperative write to peer)
                for (int i = tid; i < TILE_R * TILE_C; i += blockDim.x) {
                    dst_page[store_idx * TILE_R * TILE_C + i] = tile[current_buf][i];
                }
            }
            __syncthreads();
            if (tid == 0) peer_store_cycles += clock64() - store_start;

            phase[current_buf] ^= 1;
            store_idx++;
        }

        if (tid == 0) page_loop_cycles += clock64() - page_start;
    }

    if (peer_store_mode == PeerStoreMode::TmaStore && tid == 0) {
        const uint64_t commit_start = clock64();
        tma_store_commit_and_wait();
        tma_commit_cycles += clock64() - commit_start;
    }
    __syncthreads();

    if (timing != nullptr && tid == 0) {
        const uint64_t gather_total = clock64() - gather_start;
        timing_atomic_add_u64(&timing->page_lookup_cycles, page_lookup_cycles);
        timing_atomic_add_u64(&timing->tma_issue_cycles, tma_issue_cycles);
        timing_atomic_add_u64(&timing->tma_wait_cycles, tma_wait_cycles);
        timing_atomic_add_u64(&timing->peer_store_cycles, peer_store_cycles);
        timing_atomic_add_u64(&timing->page_loop_cycles, page_loop_cycles);
        timing_atomic_add_u64(&timing->tma_commit_cycles, tma_commit_cycles);
        timing_atomic_add_u64(&timing->gather_total_cycles, gather_total);
        timing_atomic_max_u64(&timing->gather_total_max_cycles, gather_total);
    }
}

// Naive page-granularity variant: load one whole page into shared memory, then
// issue one full-page TMA store to peer staging. A block cannot stage all of its
// pages at once for typical page sizes, so this is one store per page rather
// than one store per tile.
__device__ void run_gather_pages_page_tma(
    const CUtensorMap* tma_page_desc,
    const CUtensorMap* peer_staging_tma_page_desc,
    uint8_t* page_smem,
    const BatchFetchRequest* request_buf,
    const int32_t* block_table,
    const int32_t* req_block_table,
    const int32_t* slot_epoch,
    const int32_t* layer_to_group,
    int max_pages_per_request,
    int num_layer_to_group,
    int num_block_table_groups,
    int rows_per_page,
    int bytes_per_page,
    PrefillGatherTiming* timing)
{
    __shared__ alignas(8) uint64_t page_mbar;
    int phase = 0;

    const int tid = threadIdx.x;
    const int total_pages = request_buf->total_miss_pages;

    uint64_t page_lookup_cycles = 0;
    uint64_t tma_issue_cycles = 0;
    uint64_t tma_wait_cycles = 0;
    uint64_t peer_store_cycles = 0;
    uint64_t page_loop_cycles = 0;
    uint64_t tma_commit_cycles = 0;
    const uint64_t gather_start = tid == 0 ? clock64() : 0;

    if (tid == 0) {
        mbarrier_init(&page_mbar, 1);
    }
    __syncthreads();

    for (int p = blockIdx.x; p < total_pages; p += gridDim.x) {
        const uint64_t page_start = tid == 0 ? clock64() : 0;
        const uint64_t lookup_start = tid == 0 ? page_start : 0;
        int32_t logical_page = request_buf->miss_page_ids[p];
        int32_t physical_page = lookup_physical_page(
            request_buf, p, logical_page, block_table, req_block_table,
            slot_epoch, layer_to_group, num_layer_to_group,
            num_block_table_groups);
        if (tid == 0) page_lookup_cycles += clock64() - lookup_start;
        if (physical_page < 0) continue;

        const int src_row_base = physical_page * rows_per_page;
        const int dst_row_base = p * rows_per_page;

        if (tid == 0) {
            const uint64_t issue_start = clock64();
            mbarrier_arrive_expect_tx(&page_mbar,
                                      static_cast<uint32_t>(bytes_per_page));
            tma_load_2d(page_smem, tma_page_desc, 0, src_row_base, &page_mbar);
            tma_issue_cycles += clock64() - issue_start;
        }
        __syncthreads();

        const uint64_t wait_start = tid == 0 ? clock64() : 0;
        while (!mbarrier_try_wait_parity(&page_mbar, phase)) {}
        if (tid == 0) tma_wait_cycles += clock64() - wait_start;
        __syncthreads();

        if (tid == 0) {
            const uint64_t store_start = clock64();
            tma_store_2d(peer_staging_tma_page_desc, page_smem, 0, dst_row_base);
            tma_store_commit_and_wait();
            const uint64_t store_done = clock64();
            peer_store_cycles += store_done - store_start;
            tma_commit_cycles += store_done - store_start;
        }
        __syncthreads();

        phase ^= 1;
        if (tid == 0) page_loop_cycles += clock64() - page_start;
    }

    if (timing != nullptr && tid == 0) {
        const uint64_t gather_total = clock64() - gather_start;
        timing_atomic_add_u64(&timing->page_lookup_cycles, page_lookup_cycles);
        timing_atomic_add_u64(&timing->tma_issue_cycles, tma_issue_cycles);
        timing_atomic_add_u64(&timing->tma_wait_cycles, tma_wait_cycles);
        timing_atomic_add_u64(&timing->peer_store_cycles, peer_store_cycles);
        timing_atomic_add_u64(&timing->page_loop_cycles, page_loop_cycles);
        timing_atomic_add_u64(&timing->tma_commit_cycles, tma_commit_cycles);
        timing_atomic_add_u64(&timing->gather_total_cycles, gather_total);
        timing_atomic_max_u64(&timing->gather_total_max_cycles, gather_total);
    }
}

__global__ void prefill_persistent_gather_kernel(
    const CUtensorMap* __restrict__ tma_descs,
    const CUtensorMap* __restrict__ peer_staging_tma_descs,
    const CUtensorMap* __restrict__ tma_page_descs,
    const CUtensorMap* __restrict__ peer_staging_tma_page_descs,
    const int32_t* __restrict__ rows_per_page_table,
    const int32_t* __restrict__ page_bytes_table,
    int num_layers,
    uint8_t* __restrict__ peer_staging,
    BatchFetchRequest* __restrict__ request_buf,
    int32_t* __restrict__ request_signal,
    int32_t* __restrict__ peer_completion_signal,
    int32_t* __restrict__ stop_flag,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ req_block_table,
    const int32_t* __restrict__ slot_epoch,
    const int32_t* __restrict__ layer_to_group,
    int max_pages_per_request,
    int num_layer_to_group,
    int num_block_table_groups,
    int32_t peer_store_mode,
    PrefillGatherTiming* __restrict__ timing,
    int min_sleep,
    int max_sleep)
{
    extern __shared__ __align__(128) uint8_t dyn_smem[];

    // Per-block shared state for signal broadcast and re-entry prevention
    __shared__ int32_t s_signal;
    __shared__ int32_t s_last_tag;

    if (threadIdx.x == 0) {
        s_last_tag = 0;
    }
    __syncthreads();

    int sleep_ns = min_sleep;

    while (true) {
        // Check stop flag (thread 0 reads, broadcasts)
        if (threadIdx.x == 0) {
            s_signal = atomicAdd(stop_flag, 0);
        }
        __syncthreads();
        if (s_signal != 0) return;

        // Poll for request signal (thread 0 only, broadcast via shared)
        if (threadIdx.x == 0) {
            s_signal = atomicAdd(request_signal, 0);
        }
        __syncthreads();

        if (s_signal > 0 && s_signal != s_last_tag) {
            // New task detected! All threads in this block agree to process.
            // NOTE: We do NOT clear request_signal here.
            // It stays > 0 so that OTHER blocks (which may read later) also
            // see the signal and enter this branch. Only the LAST block to
            // finish clears it.
            const uint64_t active_start = threadIdx.x == 0 ? clock64() : 0;

            if (timing != nullptr && threadIdx.x == 0) {
                if (blockIdx.x == 0) {
                    reset_prefill_gather_timing(
                        timing,
                        s_signal,
                        request_buf->total_miss_pages,
                        peer_store_mode);
                } else {
                    const uint64_t init_wait_start = clock64();
                    while (atomicAdd(&timing->request_tag, 0) != s_signal) {
                        __nanosleep(32);
                    }
                    timing_atomic_add_u64(&timing->init_wait_cycles,
                                          clock64() - init_wait_start);
                }
            }
            __syncthreads();

            const int layer_slot =
                (request_buf->layer_idx >= 0 && request_buf->layer_idx < num_layers)
                    ? request_buf->layer_idx
                    : 0;
            const int rows_per_page = rows_per_page_table[layer_slot];
            const int bytes_per_page = page_bytes_table[layer_slot];

            if (static_cast<PeerStoreMode>(peer_store_mode) ==
                PeerStoreMode::TmaPageStore) {
                run_gather_pages_page_tma(
                    &tma_page_descs[layer_slot],
                    &peer_staging_tma_page_descs[layer_slot],
                    dyn_smem,
                    request_buf,
                    block_table,
                    req_block_table,
                    slot_epoch,
                    layer_to_group,
                    max_pages_per_request,
                    num_layer_to_group,
                    num_block_table_groups,
                    rows_per_page,
                    bytes_per_page,
                    timing);
            } else {
                run_gather_pages_tiled(
                    &tma_descs[layer_slot],
                    &peer_staging_tma_descs[layer_slot],
                    peer_staging,
                    request_buf,
                    block_table,
                    req_block_table,
                    slot_epoch,
                    layer_to_group,
                    max_pages_per_request,
                    num_layer_to_group,
                    num_block_table_groups,
                    rows_per_page,
                    bytes_per_page,
                    static_cast<PeerStoreMode>(peer_store_mode),
                    timing);
            }

            const uint64_t fence_start = threadIdx.x == 0 ? clock64() : 0;
            __threadfence_system();
            const uint64_t fence_done = threadIdx.x == 0 ? clock64() : 0;
            if (timing != nullptr && threadIdx.x == 0) {
                timing_atomic_add_u64(&timing->fence_system_cycles,
                                      fence_done - fence_start);
            }
            __syncthreads();

            // Mark this block as done processing this tag
            if (threadIdx.x == 0) {
                s_last_tag = s_signal;  // Prevent re-entry for same tag
            }
            __syncthreads();

            // Grid-level completion barrier via atomic counter
            if (threadIdx.x == 0) {
                const uint64_t completion_start = clock64();
                int old = atomicAdd(&g_slots_finished, 1);
                if (old == gridDim.x - 1) {
                    // Last block to finish: signal completion to decode
                    atomicExch(&g_slots_finished, 0);
                    __threadfence_system();
                    atomicExch(peer_completion_signal, s_signal);
                    // NOW clear the request signal (safe: all blocks are done)
                    atomicExch(request_signal, 0);
                }
                const uint64_t completion_done = clock64();
                if (timing != nullptr) {
                    const uint64_t active_total = completion_done - active_start;
                    atomicAdd(&timing->completed_blocks, 1);
                    timing_atomic_add_u64(&timing->completion_signal_cycles,
                                          completion_done - completion_start);
                    timing_atomic_add_u64(&timing->active_total_cycles,
                                          active_total);
                    timing_atomic_max_u64(&timing->active_total_max_cycles,
                                          active_total);
                }
            }
            __syncthreads();
            sleep_ns = min_sleep;
        } else {
            // No work or already processed this tag: backoff sleep
            if (threadIdx.x == 0) {
                __nanosleep(static_cast<unsigned>(sleep_ns));
                int next = sleep_ns << 1;
                sleep_ns = next < max_sleep ? next : max_sleep;
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: build_pointer_table_kernel
//
// Output shape: [num_rows, 2, max_pages] int64
//   [row, 0, page] = K pointer
//   [row, 1, page] = V pointer
//
// For local pages:  K_ptr = base_k + block_id * stride_k
//                   V_ptr = base_v + block_id * stride_v
// For remote pages: K_ptr = staging_base + miss_index * staging_page_stride
//                   V_ptr = K_ptr + v_offset_in_staging_page
//
// miss_index is determined by the position in miss_page_ids[] from detect_misses.
// We pass a precomputed miss_index_table[num_rows, max_pages] where:
//   >= 0: index into staging buffer
//   -1:   not a remote page (local or invalid)
// ---------------------------------------------------------------------------

__global__ void build_pointer_table_kernel(
    const int32_t* __restrict__ block_tables,       // [num_rows, max_pages]
    const int32_t* __restrict__ miss_index_table,   // [num_rows, max_pages], -1 if not remote
    int64_t* __restrict__ pointer_table,            // [num_rows, 2, max_pages]
    int num_rows,
    int max_pages,
    int64_t local_base_k_ptr,
    int64_t local_base_v_ptr,
    int64_t stride_k,
    int64_t stride_v,
    int64_t staging_base_ptr,
    int64_t staging_page_stride,
    int64_t v_offset_in_staging)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_rows * max_pages;
    if (idx >= total) return;

    int row = idx / max_pages;
    int page = idx % max_pages;

    int32_t block_id = block_tables[idx];
    int32_t miss_idx = miss_index_table[idx];

    int64_t k_ptr, v_ptr;
    if (block_id == REMOTE_BLOCK_ID && miss_idx >= 0) {
        // Remote page fetched into staging at miss_idx position
        int64_t page_base = staging_base_ptr +
            static_cast<int64_t>(miss_idx) * staging_page_stride;
        k_ptr = page_base;
        v_ptr = page_base + v_offset_in_staging;
    } else if (block_id >= 0) {
        // Local page in KV cache
        k_ptr = local_base_k_ptr + static_cast<int64_t>(block_id) * stride_k;
        v_ptr = local_base_v_ptr + static_cast<int64_t>(block_id) * stride_v;
    } else {
        // Invalid/padding
        k_ptr = 0;
        v_ptr = 0;
    }

    // Layout: [num_rows, 2, max_pages]
    // K plane: offset = row * 2 * max_pages + 0 * max_pages + page
    // V plane: offset = row * 2 * max_pages + 1 * max_pages + page
    int64_t base_offset = static_cast<int64_t>(row) * 2 * max_pages;
    pointer_table[base_offset + page] = k_ptr;
    pointer_table[base_offset + max_pages + page] = v_ptr;
}

// ---------------------------------------------------------------------------
// Host-side management state
// ---------------------------------------------------------------------------

namespace {

struct PersistentWorkerState {
    // Prefill GPU allocations
    BatchFetchRequest* d_request_buf = nullptr;
    int32_t* d_request_signal = nullptr;
    int32_t* d_stop_flag = nullptr;
    uint64_t* d_dummy_heartbeat = nullptr;
    PrefillGatherTiming* d_prefill_timing = nullptr;

    // Decode GPU allocations
    int32_t* d_completion_signal = nullptr;
    int32_t* d_total_miss_count = nullptr;
    int32_t* d_blocks_done_counter = nullptr;
    FetchStatus* d_status = nullptr;
    uint32_t* d_dedup_bitmap = nullptr;  // [MAX_BATCH_SIZE, BITMAP_WORDS_PER_REQUEST]
    int32_t* d_page_to_staging_map = nullptr;  // [MAX_BATCH_SIZE * MAX_LOGICAL_PAGES_PER_REQUEST]
    int32_t* d_req_block_table = nullptr;  // [groups, slots, logical_pages]
    int32_t* d_slot_epoch = nullptr;       // [MAX_PK_SLOTS]
    int32_t* d_layer_to_group = nullptr;   // [num_layer_to_group]
    uint8_t* d_staging = nullptr;

    // Configuration
    int prefill_device = -1;
    int decode_device = -1;
    int page_elems = 0;
    int rows_per_page = 0;
    int max_pages_per_request = 0;
    int num_block_table_groups = 1;
    int num_layer_to_group = 0;

    // TMA descriptor
    CUtensorMap tma_desc{};
    CUtensorMap peer_staging_tma_desc{};
    CUtensorMap tma_page_desc{};
    CUtensorMap peer_staging_tma_page_desc{};
    CUtensorMap* d_tma_descs = nullptr;
    CUtensorMap* d_peer_staging_tma_descs = nullptr;
    CUtensorMap* d_tma_page_descs = nullptr;
    CUtensorMap* d_peer_staging_tma_page_descs = nullptr;
    int32_t* d_rows_per_page = nullptr;
    int32_t* d_page_bytes = nullptr;
    int num_layers = 0;
    PeerStoreMode peer_store_mode = PeerStoreMode::ThreadStore;

    // Persistent kernel runs in the main CUDA context on its own stream.
    // Python patches device-wide synchronizes to stream synchronizes while the
    // service kernel is resident, avoiding cross-context time-slicing overhead.
    cudaStream_t persistent_stream = nullptr;

    bool initialized = false;
    bool ipc_mode = false;  // true = IPC pointers, don't free cross-process ptrs

    // Keep tensors alive
    torch::Tensor live_kv_pool;
    std::vector<torch::Tensor> live_kv_pools;
    torch::Tensor live_staging;
};

PersistentWorkerState g_worker;

}  // namespace

// ---------------------------------------------------------------------------
// init_prefill_worker
// ---------------------------------------------------------------------------

void init_prefill_worker(
    torch::Tensor kv_cache_pool,     // [total_blocks, page_elems] bf16 on prefill
    torch::Tensor block_table,       // [max_reqs, max_pages] int32 on prefill
    int decode_device,
    torch::Tensor decode_staging,    // [MAX_MISS_PAGES, page_elems] bf16 on decode
    int num_sms,
    int block_threads)
{
    TORCH_CHECK(false,
                "non-IPC LServe PK path is unsupported; use FETCH_MODE=tma IPC path");
    TORCH_CHECK(!g_worker.initialized, "Prefill TMA worker already initialized");
    TORCH_CHECK(kv_cache_pool.is_cuda(), "kv_cache_pool must be CUDA tensor");
    TORCH_CHECK(kv_cache_pool.scalar_type() == torch::kBFloat16,
                "kv_cache_pool must be bfloat16");
    TORCH_CHECK(kv_cache_pool.is_contiguous(), "kv_cache_pool must be contiguous");
    TORCH_CHECK(block_table.is_cuda(), "block_table must be CUDA tensor");
    TORCH_CHECK(decode_staging.is_cuda(), "decode_staging must be CUDA tensor");
    TORCH_CHECK(decode_staging.scalar_type() == torch::kBFloat16,
                "decode_staging must be bfloat16");

    int prefill_device = kv_cache_pool.device().index();
    const int page_elems = static_cast<int>(kv_cache_pool.size(1));
    TORCH_CHECK(decode_staging.size(1) == kv_cache_pool.size(1),
                "decode_staging page width must match kv_cache_pool page width");

    // kv_cache_pool/decode_staging are bf16 views of raw LServe page bytes.
    // The persistent fetch kernels and TMA descriptors operate in uint8 units,
    // so use the byte width of a page here. Using the bf16 element count would
    // copy only the first half of each page: K/stat bytes could be present while
    // the V region remains zero, yielding finite remote LSE but zero output.
    const int page_bytes = page_elems * static_cast<int>(kv_cache_pool.element_size());
    TORCH_CHECK(page_bytes % TILE_C == 0,
                "page_bytes must be divisible by TILE_C=", TILE_C,
                ", got page_bytes=", page_bytes);
    int rows_per_page = page_bytes / TILE_C;
    TORCH_CHECK(rows_per_page % TILE_R == 0,
                "rows_per_page must be divisible by TILE_R=", TILE_R,
                " (page_bytes=", page_bytes, ", TILE_C=", TILE_C, ")");

    g_worker.prefill_device = prefill_device;
    g_worker.decode_device = decode_device;
    g_worker.page_elems = page_bytes;
    g_worker.rows_per_page = rows_per_page;
    g_worker.max_pages_per_request = static_cast<int>(block_table.size(1));
    g_worker.peer_store_mode = get_peer_store_mode();

    // Enable peer access (both directions)
    {
        ScopedDevice guard(prefill_device);
        int can_access = 0;
        cudaDeviceCanAccessPeer(&can_access, prefill_device, decode_device);
        if (can_access) {
            cudaError_t err = cudaDeviceEnablePeerAccess(decode_device, 0);
            if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                CHECK_CUDA(err);
            }
            cudaGetLastError();  // clear sticky error
        }
    }
    {
        ScopedDevice guard(decode_device);
        int can_access = 0;
        cudaDeviceCanAccessPeer(&can_access, decode_device, prefill_device);
        if (can_access) {
            cudaError_t err = cudaDeviceEnablePeerAccess(prefill_device, 0);
            if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                CHECK_CUDA(err);
            }
            cudaGetLastError();
        }
    }

    // Allocate prefill-side signal buffers
    {
        ScopedDevice guard(prefill_device);

        CHECK_CUDA(cudaMalloc(&g_worker.d_request_buf, sizeof(BatchFetchRequest)));
        CHECK_CUDA(cudaMemset(g_worker.d_request_buf, 0, sizeof(BatchFetchRequest)));

        CHECK_CUDA(cudaMalloc(&g_worker.d_request_signal, sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(g_worker.d_request_signal, 0, sizeof(int32_t)));

        CHECK_CUDA(cudaMalloc(&g_worker.d_stop_flag, sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(g_worker.d_stop_flag, 0, sizeof(int32_t)));

        CHECK_CUDA(cudaMalloc(&g_worker.d_prefill_timing,
                              sizeof(PrefillGatherTiming)));
        CHECK_CUDA(cudaMemset(g_worker.d_prefill_timing, 0,
                              sizeof(PrefillGatherTiming)));
    }

    // Allocate decode-side buffers
    {
        ScopedDevice guard(decode_device);

        CHECK_CUDA(cudaMalloc(&g_worker.d_completion_signal, sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(g_worker.d_completion_signal, 0, sizeof(int32_t)));

        CHECK_CUDA(cudaMalloc(&g_worker.d_total_miss_count, sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(g_worker.d_total_miss_count, 0, sizeof(int32_t)));

        CHECK_CUDA(cudaMalloc(&g_worker.d_blocks_done_counter, sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(g_worker.d_blocks_done_counter, 0, sizeof(int32_t)));

        CHECK_CUDA(cudaMalloc(&g_worker.d_status, sizeof(FetchStatus)));
        CHECK_CUDA(cudaMemset(g_worker.d_status, 0, sizeof(FetchStatus)));

        const size_t bitmap_bytes = MAX_BATCH_SIZE * BITMAP_WORDS_PER_REQUEST * sizeof(uint32_t);
        CHECK_CUDA(cudaMalloc(&g_worker.d_dedup_bitmap, bitmap_bytes));
        CHECK_CUDA(cudaMemset(g_worker.d_dedup_bitmap, 0, bitmap_bytes));

        const size_t staging_map_bytes = MAX_BATCH_SIZE * MAX_LOGICAL_PAGES_PER_REQUEST * sizeof(int32_t);
        CHECK_CUDA(cudaMalloc(&g_worker.d_page_to_staging_map, staging_map_bytes));
        const size_t req_table_bytes =
            static_cast<size_t>(MAX_KV_GROUPS) * MAX_PK_SLOTS *
            MAX_LOGICAL_PAGES_PER_REQUEST * sizeof(int32_t);
        CHECK_CUDA(cudaMalloc(&g_worker.d_req_block_table, req_table_bytes));
        CHECK_CUDA(cudaMemset(g_worker.d_req_block_table, 0xFF, req_table_bytes));
        CHECK_CUDA(cudaMalloc(&g_worker.d_slot_epoch,
                              MAX_PK_SLOTS * sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(g_worker.d_slot_epoch, 0,
                              MAX_PK_SLOTS * sizeof(int32_t)));
    }

    g_worker.d_staging = reinterpret_cast<uint8_t*>(decode_staging.data_ptr());

    // Create TMA descriptor for the KV cache pool
    {
        ScopedDevice guard(prefill_device);

        int64_t total_blocks = kv_cache_pool.size(0);
        uint64_t total_rows = static_cast<uint64_t>(total_blocks) * rows_per_page;
        g_worker.tma_desc = create_tma_descriptor(
            kv_cache_pool.data_ptr(), total_rows);
        g_worker.tma_page_desc = create_tma_descriptor(
            kv_cache_pool.data_ptr(), total_rows,
            static_cast<uint32_t>(rows_per_page));
        const uint64_t staging_rows =
            static_cast<uint64_t>(decode_staging.size(0)) * rows_per_page;
        g_worker.peer_staging_tma_desc = create_tma_descriptor(
            decode_staging.data_ptr(), staging_rows);
        g_worker.peer_staging_tma_page_desc = create_tma_descriptor(
            decode_staging.data_ptr(), staging_rows,
            static_cast<uint32_t>(rows_per_page));
    }

    // Create stream and launch persistent kernel on prefill GPU
    {
        ScopedDevice guard(prefill_device);

        create_lserve_pk_stream(&g_worker.persistent_stream);

        // Reserve shared memory for TMA tiles
        int max_smem = 0;
        CHECK_CUDA(cudaDeviceGetAttribute(
            &max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, prefill_device));
        constexpr int needed_smem = 2 * TILE_R * TILE_C * sizeof(__nv_bfloat16)
                                    + 2 * sizeof(uint64_t) + 2 * sizeof(int32_t);
        int launch_smem = std::min(98304, max_smem);
        if (g_worker.peer_store_mode == PeerStoreMode::TmaPageStore) {
            TORCH_CHECK(page_bytes <= max_smem,
                        "tma_page peer-store mode requires page bytes <= max dynamic shared memory, got page_bytes=",
                        page_bytes, ", max_smem=", max_smem);
            launch_smem = page_bytes;
        }
        if (launch_smem > 0) {
            CHECK_CUDA(cudaFuncSetAttribute(
                prefill_persistent_gather_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                launch_smem));
        }

        dim3 grid(num_sms);
        dim3 block(block_threads);

        prefill_persistent_gather_kernel<<<grid, block, launch_smem,
                                           g_worker.persistent_stream>>>(
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            0,
            g_worker.d_staging,
            g_worker.d_request_buf,
            g_worker.d_request_signal,
            g_worker.d_completion_signal,
            g_worker.d_stop_flag,
            reinterpret_cast<const int32_t*>(block_table.data_ptr()),
            nullptr,
            nullptr,
            nullptr,
            g_worker.max_pages_per_request,
            0,
            0,
            static_cast<int32_t>(g_worker.peer_store_mode),
            g_worker.d_prefill_timing,
            64,    // min_sleep
            10000000   // max_sleep
        );
        CHECK_CUDA(cudaGetLastError());
    }

    // Keep tensors alive for lifetime of worker
    g_worker.live_kv_pool = kv_cache_pool;
    g_worker.live_staging = decode_staging;
    g_worker.initialized = true;
}

// ---------------------------------------------------------------------------
// shutdown_worker
// ---------------------------------------------------------------------------

void shutdown_worker()
{
    if (!g_worker.initialized) return;

    if (g_worker.ipc_mode) {
        // IPC mode: only free locally-allocated buffers
        if (g_worker.prefill_device >= 0 && g_worker.d_stop_flag) {
            ScopedDevice guard(g_worker.prefill_device);
            int32_t one = 1;
            cudaMemcpy(g_worker.d_stop_flag, &one, sizeof(int32_t),
                       cudaMemcpyHostToDevice);
            if (g_worker.persistent_stream) {
                cudaStreamSynchronize(g_worker.persistent_stream);
                cudaStreamDestroy(g_worker.persistent_stream);
            }
            cudaFree(g_worker.d_stop_flag);
            if (g_worker.d_dummy_heartbeat) cudaFree(g_worker.d_dummy_heartbeat);
            if (g_worker.d_prefill_timing) cudaFree(g_worker.d_prefill_timing);
            if (g_worker.d_req_block_table) cudaFree(g_worker.d_req_block_table);
            if (g_worker.d_slot_epoch) cudaFree(g_worker.d_slot_epoch);
            if (g_worker.d_layer_to_group) cudaFree(g_worker.d_layer_to_group);
            if (g_worker.d_tma_descs) cudaFree(g_worker.d_tma_descs);
            if (g_worker.d_peer_staging_tma_descs) {
                cudaFree(g_worker.d_peer_staging_tma_descs);
            }
            if (g_worker.d_tma_page_descs) cudaFree(g_worker.d_tma_page_descs);
            if (g_worker.d_peer_staging_tma_page_descs) {
                cudaFree(g_worker.d_peer_staging_tma_page_descs);
            }
            if (g_worker.d_rows_per_page) cudaFree(g_worker.d_rows_per_page);
            if (g_worker.d_page_bytes) cudaFree(g_worker.d_page_bytes);
        }
        if (g_worker.decode_device >= 0) {
            // Decode side: free locally allocated buffers
            ScopedDevice guard(g_worker.decode_device);
            if (g_worker.d_total_miss_count) cudaFree(g_worker.d_total_miss_count);
            if (g_worker.d_blocks_done_counter) cudaFree(g_worker.d_blocks_done_counter);
            if (g_worker.d_status) cudaFree(g_worker.d_status);
            if (g_worker.d_dedup_bitmap) cudaFree(g_worker.d_dedup_bitmap);
            if (g_worker.d_page_to_staging_map) cudaFree(g_worker.d_page_to_staging_map);
        }
        // Do NOT free: d_request_buf, d_request_signal, d_completion_signal,
        // d_staging — these are IPC-mapped or externally owned
    } else {
        // Original mode: free everything
        {
            ScopedDevice guard(g_worker.prefill_device);
            int32_t one = 1;
            CHECK_CUDA(cudaMemcpy(g_worker.d_stop_flag, &one, sizeof(int32_t),
                                  cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaStreamSynchronize(g_worker.persistent_stream));
            CHECK_CUDA(cudaStreamDestroy(g_worker.persistent_stream));
            CHECK_CUDA(cudaFree(g_worker.d_request_buf));
            CHECK_CUDA(cudaFree(g_worker.d_request_signal));
            CHECK_CUDA(cudaFree(g_worker.d_stop_flag));
            if (g_worker.d_dummy_heartbeat) {
                CHECK_CUDA(cudaFree(g_worker.d_dummy_heartbeat));
            }
            CHECK_CUDA(cudaFree(g_worker.d_prefill_timing));
        }
        {
            ScopedDevice guard(g_worker.decode_device);
            CHECK_CUDA(cudaFree(g_worker.d_completion_signal));
            CHECK_CUDA(cudaFree(g_worker.d_total_miss_count));
            CHECK_CUDA(cudaFree(g_worker.d_blocks_done_counter));
            CHECK_CUDA(cudaFree(g_worker.d_status));
            CHECK_CUDA(cudaFree(g_worker.d_dedup_bitmap));
            CHECK_CUDA(cudaFree(g_worker.d_page_to_staging_map));
            if (g_worker.d_req_block_table) {
                CHECK_CUDA(cudaFree(g_worker.d_req_block_table));
            }
            if (g_worker.d_slot_epoch) {
                CHECK_CUDA(cudaFree(g_worker.d_slot_epoch));
            }
            if (g_worker.d_layer_to_group) {
                CHECK_CUDA(cudaFree(g_worker.d_layer_to_group));
            }
        }
    }

    g_worker = PersistentWorkerState{};
}

void init_dummy_resident_worker(
    int prefill_device,
    int num_blocks,
    int block_threads,
    int smem_bytes,
    int spin_iters,
    int sleep_ns,
    int mode)
{
    TORCH_CHECK(!g_worker.initialized, "Persistent worker already initialized");
    TORCH_CHECK(prefill_device >= 0, "prefill_device must be non-negative");
    TORCH_CHECK(num_blocks > 0, "num_blocks must be positive");
    TORCH_CHECK(block_threads > 0, "block_threads must be positive");
    TORCH_CHECK(smem_bytes >= 0, "smem_bytes must be non-negative");
    TORCH_CHECK(spin_iters >= 0, "spin_iters must be non-negative");
    TORCH_CHECK(sleep_ns >= 0, "sleep_ns must be non-negative");
    TORCH_CHECK(mode == 0 || mode == 1,
                "dummy resident mode must be 0 (idle) or 1 (spin)");

    ScopedDevice guard(prefill_device);
    int max_smem = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(
        &max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
        prefill_device));
    TORCH_CHECK(
        smem_bytes <= max_smem,
        "dummy resident smem_bytes exceeds device opt-in max: smem_bytes=",
        smem_bytes, ", max_smem=", max_smem);

    CHECK_CUDA(cudaMalloc(&g_worker.d_stop_flag, sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(g_worker.d_stop_flag, 0, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&g_worker.d_dummy_heartbeat,
                          static_cast<size_t>(num_blocks) * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemset(g_worker.d_dummy_heartbeat, 0,
                          static_cast<size_t>(num_blocks) * sizeof(uint64_t)));
    if (smem_bytes > 0) {
        CHECK_CUDA(cudaFuncSetAttribute(
            dummy_resident_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes));
        CHECK_CUDA(cudaFuncSetAttribute(
            dummy_resident_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
    }
    create_lserve_pk_stream(&g_worker.persistent_stream);
    dummy_resident_kernel<<<dim3(num_blocks), dim3(block_threads), smem_bytes,
                            g_worker.persistent_stream>>>(
        g_worker.d_stop_flag,
        g_worker.d_dummy_heartbeat,
        spin_iters,
        sleep_ns,
        smem_bytes,
        mode);
    CHECK_CUDA(cudaGetLastError());

    g_worker.prefill_device = prefill_device;
    g_worker.decode_device = -1;
    g_worker.ipc_mode = true;
    g_worker.initialized = true;
    printf("[LServe PK] Dummy resident kernel launched on prefill GPU %d "
           "(%d blocks, %d threads/block, smem_bytes=%d, spin_iters=%d, "
           "sleep_ns=%d, mode=%s)\n",
           prefill_device, num_blocks, block_threads, smem_bytes, spin_iters,
           sleep_ns, mode == 0 ? "idle" : "spin");
}

// ---------------------------------------------------------------------------
// get_signal_addresses
// ---------------------------------------------------------------------------

std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>
get_signal_addresses()
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");
    return std::make_tuple(
        reinterpret_cast<int64_t>(g_worker.d_request_signal),
        reinterpret_cast<int64_t>(g_worker.d_completion_signal),
        reinterpret_cast<int64_t>(g_worker.d_request_buf),
        reinterpret_cast<int64_t>(g_worker.d_staging),
        reinterpret_cast<int64_t>(g_worker.d_total_miss_count),
        reinterpret_cast<int64_t>(g_worker.d_status)
    );
}

// ---------------------------------------------------------------------------
// launch_split_selected_pages_by_residency
// ---------------------------------------------------------------------------

std::tuple<torch::Tensor, torch::Tensor> launch_split_selected_pages_by_residency(
    torch::Tensor block_tables,
    torch::Tensor selected_pages)
{
    TORCH_CHECK(block_tables.is_cuda(), "block_tables must be CUDA tensor");
    TORCH_CHECK(selected_pages.is_cuda(), "selected_pages must be CUDA tensor");
    TORCH_CHECK(block_tables.dim() == 2, "block_tables must be 2D");
    TORCH_CHECK(selected_pages.dim() == 2 || selected_pages.dim() == 3,
                "selected_pages must be 2D or 3D");
    TORCH_CHECK(block_tables.dtype() == torch::kInt32,
                "block_tables must have dtype int32");
    TORCH_CHECK(selected_pages.dtype() == torch::kInt32,
                "selected_pages must have dtype int32");
    TORCH_CHECK(block_tables.is_contiguous(), "block_tables must be contiguous");
    TORCH_CHECK(selected_pages.is_contiguous(), "selected_pages must be contiguous");

    auto local_pages = torch::empty_like(selected_pages);
    auto remote_pages = torch::empty_like(selected_pages);

    const int num_rows = selected_pages.size(0);
    const int num_heads = selected_pages.dim() == 3 ? selected_pages.size(1) : 1;
    const int budget = selected_pages.size(selected_pages.dim() - 1);
    const int table_rows = std::min(static_cast<int>(block_tables.size(0)), num_rows);
    const int max_table_len = block_tables.size(1);
    const int total = num_rows * num_heads * budget;

    if (total == 0) {
        return std::make_tuple(local_pages, remote_pages);
    }
    if (table_rows == 0 || max_table_len == 0) {
        local_pages.copy_(selected_pages);
        remote_pages.copy_(selected_pages);
        return std::make_tuple(local_pages, remote_pages);
    }

    constexpr int threads = 256;
    const int blocks = std::min((total + threads - 1) / threads, 65535);
    split_selected_pages_by_residency_kernel<<<blocks, threads, 0,
                                               at::cuda::getCurrentCUDAStream()>>>(
        block_tables.data_ptr<int32_t>(),
        selected_pages.data_ptr<int32_t>(),
        local_pages.data_ptr<int32_t>(),
        remote_pages.data_ptr<int32_t>(),
        num_rows,
        num_heads,
        budget,
        table_rows,
        max_table_len
    );

    return std::make_tuple(local_pages, remote_pages);
}

// ---------------------------------------------------------------------------
// launch_detect_misses
// ---------------------------------------------------------------------------

void launch_detect_misses(
    torch::Tensor block_tables,
    torch::Tensor selected_pages,
    torch::Tensor context_lens,
    torch::Tensor row_to_request,
    torch::Tensor row_to_slot,
    torch::Tensor row_to_slot_epoch,
    int num_requests,
    int tokens_per_block,
    int request_tag,
    int layer_idx)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");

    int num_rows = block_tables.size(0);
    int max_table_len = block_tables.size(1);
    int budget = selected_pages.size(1);
    TORCH_CHECK(num_requests >= 0 && num_requests <= MAX_BATCH_SIZE,
                "num_requests out of range for PK request buffer");
    TORCH_CHECK(row_to_slot.is_cuda() && row_to_slot.dtype() == torch::kInt32,
                "row_to_slot must be CUDA int32 tensor");
    TORCH_CHECK(row_to_slot_epoch.is_cuda() &&
                row_to_slot_epoch.dtype() == torch::kInt32,
                "row_to_slot_epoch must be CUDA int32 tensor");
    TORCH_CHECK(row_to_slot.numel() >= num_requests,
                "row_to_slot must have at least num_requests entries");
    TORCH_CHECK(row_to_slot_epoch.numel() >= num_requests,
                "row_to_slot_epoch must have at least num_requests entries");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // Reset counters, status, dedup bitmap, and page_to_staging_map for this round
    CHECK_CUDA(cudaMemsetAsync(g_worker.d_status, 0,
                               sizeof(FetchStatus), stream));
    CHECK_CUDA(cudaMemsetAsync(g_worker.d_total_miss_count, 0,
                               sizeof(int32_t), stream));
    CHECK_CUDA(cudaMemsetAsync(g_worker.d_blocks_done_counter, 0,
                               sizeof(int32_t), stream));
    const size_t bitmap_bytes = MAX_BATCH_SIZE * BITMAP_WORDS_PER_REQUEST * sizeof(uint32_t);
    CHECK_CUDA(cudaMemsetAsync(g_worker.d_dedup_bitmap, 0, bitmap_bytes, stream));
    // Fill page_to_staging_map with -1 (invalid)
    const size_t staging_map_bytes = MAX_BATCH_SIZE * MAX_LOGICAL_PAGES_PER_REQUEST * sizeof(int32_t);
    CHECK_CUDA(cudaMemsetAsync(g_worker.d_page_to_staging_map, 0xFF,
                               staging_map_bytes, stream));  // 0xFF...FF = -1 for int32

    dim3 grid(num_rows);
    dim3 block(std::min(budget, 256));

    detect_misses_kernel<<<grid, block, 0, stream>>>(
        block_tables.data_ptr<int32_t>(),
        selected_pages.data_ptr<int32_t>(),
        context_lens.data_ptr<int32_t>(),
        row_to_request.data_ptr<int32_t>(),
        row_to_slot.data_ptr<int32_t>(),
        row_to_slot_epoch.data_ptr<int32_t>(),
        num_requests,
        num_rows,
        max_table_len,
        budget,
        tokens_per_block,
        g_worker.d_request_buf,
        g_worker.d_total_miss_count,
        g_worker.d_blocks_done_counter,
        g_worker.d_dedup_bitmap,
        g_worker.d_page_to_staging_map,
        request_tag,
        layer_idx
    );
}

// ---------------------------------------------------------------------------
// launch_build_remote_page_table
// ---------------------------------------------------------------------------

std::tuple<torch::Tensor, torch::Tensor> launch_build_remote_page_table(
    torch::Tensor block_tables,
    torch::Tensor selected_pages,
    torch::Tensor context_lens,
    torch::Tensor row_to_request,
    int tokens_per_block)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");

    int num_rows = block_tables.size(0);
    int max_table_len = block_tables.size(1);
    int budget = selected_pages.size(1);

    auto device = block_tables.device();
    auto remote_page_table = torch::full(
        {num_rows, budget}, -1,
        torch::TensorOptions().dtype(torch::kInt32).device(device));
    auto remote_page_counts = torch::zeros(
        {num_rows},
        torch::TensorOptions().dtype(torch::kInt32).device(device));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    dim3 grid(num_rows);
    dim3 block(std::min(budget, 256));

    build_remote_page_table_kernel<<<grid, block, 0, stream>>>(
        block_tables.data_ptr<int32_t>(),
        selected_pages.data_ptr<int32_t>(),
        context_lens.data_ptr<int32_t>(),
        row_to_request.data_ptr<int32_t>(),
        g_worker.d_page_to_staging_map,
        num_rows,
        max_table_len,
        budget,
        tokens_per_block,
        remote_page_table.data_ptr<int32_t>(),
        remote_page_counts.data_ptr<int32_t>()
    );

    return std::make_tuple(remote_page_table, remote_page_counts);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
launch_build_remote_page_table_with_lru_inputs(
    torch::Tensor block_tables,
    torch::Tensor selected_pages,
    torch::Tensor context_lens,
    torch::Tensor row_to_request,
    int tokens_per_block)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");
    TORCH_CHECK(block_tables.is_cuda(), "block_tables must be CUDA tensor");
    TORCH_CHECK(selected_pages.is_cuda(), "selected_pages must be CUDA tensor");
    TORCH_CHECK(context_lens.is_cuda(), "context_lens must be CUDA tensor");
    TORCH_CHECK(row_to_request.is_cuda(), "row_to_request must be CUDA tensor");
    TORCH_CHECK(block_tables.dim() == 2, "block_tables must be 2D");
    TORCH_CHECK(selected_pages.dim() == 2, "selected_pages must be 2D");
    TORCH_CHECK(context_lens.dim() == 1, "context_lens must be 1D");
    TORCH_CHECK(row_to_request.dim() == 1, "row_to_request must be 1D");
    TORCH_CHECK(block_tables.dtype() == torch::kInt32,
                "block_tables must have dtype int32");
    TORCH_CHECK(selected_pages.dtype() == torch::kInt32,
                "selected_pages must have dtype int32");
    TORCH_CHECK(context_lens.dtype() == torch::kInt32,
                "context_lens must have dtype int32");
    TORCH_CHECK(row_to_request.dtype() == torch::kInt32,
                "row_to_request must have dtype int32");
    TORCH_CHECK(block_tables.is_contiguous(), "block_tables must be contiguous");
    TORCH_CHECK(selected_pages.is_contiguous(), "selected_pages must be contiguous");
    TORCH_CHECK(context_lens.is_contiguous(), "context_lens must be contiguous");
    TORCH_CHECK(row_to_request.is_contiguous(), "row_to_request must be contiguous");

    const int num_rows = selected_pages.size(0);
    const int num_requests = block_tables.size(0);
    const int max_table_len = block_tables.size(1);
    const int budget = selected_pages.size(1);
    TORCH_CHECK(context_lens.size(0) >= num_rows,
                "context_lens length must cover selected rows");
    TORCH_CHECK(row_to_request.size(0) >= num_rows,
                "row_to_request length must cover selected rows");

    auto device = block_tables.device();
    auto options = torch::TensorOptions().dtype(torch::kInt32).device(device);
    auto remote_page_table = torch::full({num_rows, budget}, -1, options);
    auto remote_page_counts = torch::zeros({num_rows}, options);
    auto remote_page_ids = torch::full({num_rows, budget}, -1, options);
    auto local_page_ids = torch::full({num_rows, budget}, -1, options);
    auto local_page_counts = torch::zeros({num_rows}, options);

    if (num_rows == 0 || budget == 0) {
        return std::make_tuple(
            remote_page_table,
            remote_page_counts,
            remote_page_ids,
            local_page_ids,
            local_page_counts);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(num_rows);
    dim3 block(std::min(budget, 256));
    build_remote_page_table_with_lru_inputs_kernel<<<grid, block, 0, stream>>>(
        block_tables.data_ptr<int32_t>(),
        selected_pages.data_ptr<int32_t>(),
        context_lens.data_ptr<int32_t>(),
        row_to_request.data_ptr<int32_t>(),
        g_worker.d_page_to_staging_map,
        num_rows,
        num_requests,
        max_table_len,
        budget,
        tokens_per_block,
        remote_page_table.data_ptr<int32_t>(),
        remote_page_counts.data_ptr<int32_t>(),
        remote_page_ids.data_ptr<int32_t>(),
        local_page_ids.data_ptr<int32_t>(),
        local_page_counts.data_ptr<int32_t>()
    );

    return std::make_tuple(
        remote_page_table,
        remote_page_counts,
        remote_page_ids,
        local_page_ids,
        local_page_counts);
}

std::tuple<torch::Tensor, torch::Tensor> launch_build_remote_page_table_for_heads(
    torch::Tensor block_tables,
    torch::Tensor selected_pages,
    torch::Tensor context_lens,
    torch::Tensor row_to_request,
    int tokens_per_block)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");
    TORCH_CHECK(block_tables.dim() == 2, "block_tables must be 2D");
    TORCH_CHECK(selected_pages.dim() == 2, "selected_pages must be 2D");
    TORCH_CHECK(context_lens.dim() == 1, "context_lens must be 1D");
    TORCH_CHECK(row_to_request.dim() == 1, "row_to_request must be 1D");
    TORCH_CHECK(row_to_request.size(0) == selected_pages.size(0),
                "row_to_request length must match selected row count");

    const int num_row_heads = selected_pages.size(0);
    const int num_requests = block_tables.size(0);
    const int max_table_len = block_tables.size(1);
    const int budget = selected_pages.size(1);

    auto device = block_tables.device();
    auto remote_page_table = torch::full(
        {num_row_heads, budget}, -1,
        torch::TensorOptions().dtype(torch::kInt32).device(device));
    auto remote_page_counts = torch::zeros(
        {num_row_heads},
        torch::TensorOptions().dtype(torch::kInt32).device(device));

    if (num_row_heads == 0 || budget == 0) {
        return std::make_tuple(remote_page_table, remote_page_counts);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(num_row_heads);
    dim3 block(std::min(budget, 256));
    build_remote_page_table_for_heads_kernel<<<grid, block, 0, stream>>>(
        block_tables.data_ptr<int32_t>(),
        selected_pages.data_ptr<int32_t>(),
        context_lens.data_ptr<int32_t>(),
        row_to_request.data_ptr<int32_t>(),
        g_worker.d_page_to_staging_map,
        num_row_heads,
        num_requests,
        max_table_len,
        budget,
        tokens_per_block,
        remote_page_table.data_ptr<int32_t>(),
        remote_page_counts.data_ptr<int32_t>()
    );

    return std::make_tuple(remote_page_table, remote_page_counts);
}

torch::Tensor launch_build_remote_pointer_table(
    torch::Tensor block_tables,
    torch::Tensor row_to_request,
    int64_t staging_base_ptr,
    int64_t staging_page_stride,
    int64_t v_offset_in_staging)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");
    TORCH_CHECK(block_tables.dim() == 2, "block_tables must be 2D");
    TORCH_CHECK(row_to_request.dim() == 1, "row_to_request must be 1D");
    TORCH_CHECK(row_to_request.size(0) == block_tables.size(0),
                "row_to_request length must match block table rows");
    TORCH_CHECK(staging_base_ptr != 0, "staging_base_ptr must be non-zero");
    TORCH_CHECK(staging_page_stride > 0, "staging_page_stride must be positive");

    const int num_rows = block_tables.size(0);
    const int num_requests = block_tables.size(0);
    const int max_pages = block_tables.size(1);
    auto pointer_table = torch::zeros(
        {num_rows, 2, max_pages},
        torch::TensorOptions().dtype(torch::kInt64).device(block_tables.device()));
    if (num_rows == 0 || max_pages == 0) return pointer_table;

    constexpr int threads = 256;
    const int total = num_rows * max_pages;
    const int blocks = (total + threads - 1) / threads;
    build_remote_pointer_table_kernel<<<blocks, threads, 0,
                                        at::cuda::getCurrentCUDAStream()>>>(
        block_tables.data_ptr<int32_t>(),
        row_to_request.data_ptr<int32_t>(),
        g_worker.d_page_to_staging_map,
        pointer_table.data_ptr<int64_t>(),
        num_rows,
        num_requests,
        max_pages,
        staging_base_ptr,
        staging_page_stride,
        v_offset_in_staging
    );
    return pointer_table;
}

torch::Tensor launch_gather_staging_pages(
    torch::Tensor staging_indices,
    int64_t staging_base_ptr,
    int64_t page_stride)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");
    TORCH_CHECK(staging_indices.dim() == 1, "staging_indices must be 1D");
    TORCH_CHECK(staging_indices.dtype() == torch::kInt64,
                "staging_indices must have dtype int64");
    TORCH_CHECK(staging_base_ptr != 0, "staging_base_ptr must be non-zero");
    TORCH_CHECK(page_stride > 0, "page_stride must be positive");

    const int64_t num_pages = staging_indices.size(0);
    auto output = torch::empty(
        {num_pages, page_stride},
        torch::TensorOptions().dtype(torch::kInt8).device(staging_indices.device()));
    const int64_t total_bytes = num_pages * page_stride;
    if (total_bytes == 0) {
        return output;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_bytes + threads - 1) / threads);
    gather_staging_pages_kernel<<<blocks, threads, 0,
                                  at::cuda::getCurrentCUDAStream()>>>(
        staging_indices.data_ptr<int64_t>(),
        reinterpret_cast<const uint8_t*>(staging_base_ptr),
        reinterpret_cast<uint8_t*>(output.data_ptr<int8_t>()),
        total_bytes,
        page_stride
    );
    return output;
}

// ---------------------------------------------------------------------------
// copy_staging_pages_to_blocks
//
// Install PK/TMA LRU staging pages into decode KV cache blocks in ONE launch.
// Pure device pointer-to-pointer scatter copy; does not require the persistent
// worker to be initialized. Runs on the current CUDA stream (matching the rest
// of this file), so callers must issue it on the intended decode stream.
// ---------------------------------------------------------------------------

void copy_staging_pages_to_blocks(
    torch::Tensor target_block_ids,
    torch::Tensor staging_indices,
    int64_t staging_base_ptr,
    int64_t base_k_ptr,
    int64_t page_stride)
{
    TORCH_CHECK(target_block_ids.dim() == 1, "target_block_ids must be 1D");
    TORCH_CHECK(staging_indices.dim() == 1, "staging_indices must be 1D");
    TORCH_CHECK(target_block_ids.dtype() == torch::kInt64,
                "target_block_ids must have dtype int64");
    TORCH_CHECK(staging_indices.dtype() == torch::kInt64,
                "staging_indices must have dtype int64");
    TORCH_CHECK(target_block_ids.is_cuda(), "target_block_ids must be CUDA");
    TORCH_CHECK(staging_indices.is_cuda(), "staging_indices must be CUDA");
    TORCH_CHECK(target_block_ids.is_contiguous(),
                "target_block_ids must be contiguous");
    TORCH_CHECK(staging_indices.is_contiguous(),
                "staging_indices must be contiguous");
    TORCH_CHECK(target_block_ids.numel() == staging_indices.numel(),
                "target_block_ids and staging_indices must be the same length");
    TORCH_CHECK(staging_base_ptr != 0, "staging_base_ptr must be non-zero");
    TORCH_CHECK(base_k_ptr != 0, "base_k_ptr must be non-zero");
    TORCH_CHECK(page_stride > 0, "page_stride must be positive");

    const int64_t num_pages = target_block_ids.size(0);
    if (num_pages == 0) {
        return;
    }

    const auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t* dst_idx = target_block_ids.data_ptr<int64_t>();
    const int64_t* src_idx = staging_indices.data_ptr<int64_t>();
    const uint8_t* staging_base = reinterpret_cast<const uint8_t*>(staging_base_ptr);
    uint8_t* base_k = reinterpret_cast<uint8_t*>(base_k_ptr);

    if ((page_stride & 0xF) == 0) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>(
            num_pages < 65535 ? num_pages : 65535);
        scatter_staging_pages_to_blocks_vec16_kernel<<<blocks, threads, 0,
                                                       stream>>>(
            dst_idx, src_idx, staging_base, base_k, num_pages, page_stride);
    } else {
        const int64_t total_bytes = num_pages * page_stride;
        constexpr int threads = 256;
        const int blocks = static_cast<int>(
            (total_bytes + threads - 1) / threads);
        scatter_staging_pages_to_blocks_bytes_kernel<<<blocks, threads, 0,
                                                       stream>>>(
            dst_idx, src_idx, staging_base, base_k, total_bytes, page_stride);
    }
}

// ---------------------------------------------------------------------------
// Low-overhead install-copy: do the index H2D + scatter launch entirely in C++
// (no Python torch-op dispatch). Reuses a persistent pinned host buffer and a
// persistent device buffer for the small index arrays, so there is one async
// H2D + one kernel launch per call and zero per-call allocation.
//
// Index layout in both buffers: [ target_block_ids[0..n) | staging_indices[0..n) ].
// The device buffer is reused safely by stream ordering (kernel_i reads it before
// H2D_{i+1} overwrites it). The pinned buffer is guarded by a single event so the
// CPU never overwrites it before the previous H2D has read it (normally instant).
// ---------------------------------------------------------------------------

constexpr int LRU_COPY_MAX_PAGES = MAX_TOTAL_MISS_PAGES;  // 4096

struct LruCopyIdxScratch {
    bool inited = false;
    int64_t* h_idx = nullptr;   // pinned host, holds 2 * MAX int64
    int64_t* d_idx = nullptr;   // device, holds 2 * MAX int64
    cudaEvent_t evt = nullptr;  // records "previous index H2D done"
    std::mutex mu;
};

LruCopyIdxScratch g_lru_copy_idx;

static void ensure_lru_copy_idx_scratch() {
    if (g_lru_copy_idx.inited) return;
    const size_t bytes = 2 * static_cast<size_t>(LRU_COPY_MAX_PAGES)
                         * sizeof(int64_t);
    CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&g_lru_copy_idx.h_idx),
                             bytes, cudaHostAllocDefault));
    CHECK_CUDA(cudaMalloc(&g_lru_copy_idx.d_idx, bytes));
    CHECK_CUDA(cudaEventCreateWithFlags(&g_lru_copy_idx.evt,
                                        cudaEventDisableTiming));
    g_lru_copy_idx.inited = true;
}

// Core: tb / si point at n int64 host values each. Copies them into the pinned
// buffer, issues one async H2D, and launches the scatter kernel on the current
// stream. Trusts the plan (no negative-id scan -- the C++ LRU planner produces
// valid block ids; use LSERVE_UNIFIED_KV_LRU_COPY_KERNEL=0 for the checked path).
static void lru_copy_pages_host_core(
    const int64_t* tb, const int64_t* si, int64_t n,
    int64_t staging_base_ptr, int64_t base_k_ptr, int64_t page_stride)
{
    TORCH_CHECK(n <= LRU_COPY_MAX_PAGES,
                "install plan has ", n, " pages > LRU_COPY_MAX_PAGES");
    TORCH_CHECK(staging_base_ptr != 0 && base_k_ptr != 0,
                "base pointers must be non-zero");
    TORCH_CHECK(page_stride > 0, "page_stride must be positive");

    // Cheap host scan (<= MAX small ints): reject negative ids so a bad plan
    // (e.g. the remote sentinel -1) can never scatter out of bounds. On failure
    // the caller catches and falls back to the checked ctypes path.
    for (int64_t i = 0; i < n; ++i) {
        TORCH_CHECK(tb[i] >= 0 && si[i] >= 0,
                    "install plan has a negative block/staging id");
    }

    std::lock_guard<std::mutex> lock(g_lru_copy_idx.mu);
    ensure_lru_copy_idx_scratch();

    // Wait until the previous index H2D has consumed the pinned buffer before
    // overwriting it (normally already complete -> ~instant).
    cudaEventSynchronize(g_lru_copy_idx.evt);

    std::memcpy(g_lru_copy_idx.h_idx, tb, n * sizeof(int64_t));
    std::memcpy(g_lru_copy_idx.h_idx + n, si, n * sizeof(int64_t));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    CHECK_CUDA(cudaMemcpyAsync(g_lru_copy_idx.d_idx, g_lru_copy_idx.h_idx,
                               2 * n * sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaEventRecord(g_lru_copy_idx.evt, stream));

    const int64_t* d_tb = g_lru_copy_idx.d_idx;
    const int64_t* d_si = g_lru_copy_idx.d_idx + n;
    const uint8_t* staging_base =
        reinterpret_cast<const uint8_t*>(staging_base_ptr);
    uint8_t* base_k = reinterpret_cast<uint8_t*>(base_k_ptr);

    if ((page_stride & 0xF) == 0) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>(n < 65535 ? n : 65535);
        scatter_staging_pages_to_blocks_vec16_kernel<<<blocks, threads, 0,
                                                       stream>>>(
            d_tb, d_si, staging_base, base_k, n, page_stride);
    } else {
        const int64_t total_bytes = n * page_stride;
        constexpr int threads = 256;
        const int blocks = static_cast<int>(
            (total_bytes + threads - 1) / threads);
        scatter_staging_pages_to_blocks_bytes_kernel<<<blocks, threads, 0,
                                                       stream>>>(
            d_tb, d_si, staging_base, base_k, total_bytes, page_stride);
    }
}

// Entry for the inline path: CPU int64 tensors passed straight through (no
// Python .tolist() / tensor rebuild).
void copy_staging_pages_to_blocks_from_tensor(
    torch::Tensor target_block_ids,
    torch::Tensor staging_indices,
    int64_t staging_base_ptr,
    int64_t base_k_ptr,
    int64_t page_stride)
{
    TORCH_CHECK(target_block_ids.dtype() == torch::kInt64,
                "target_block_ids must be int64");
    TORCH_CHECK(staging_indices.dtype() == torch::kInt64,
                "staging_indices must be int64");
    auto tb = target_block_ids.to(torch::kCPU).contiguous();
    auto si = staging_indices.to(torch::kCPU).contiguous();
    const int64_t n = tb.numel();
    TORCH_CHECK(n == si.numel(),
                "target_block_ids and staging_indices length mismatch");
    if (n == 0) return;
    lru_copy_pages_host_core(tb.data_ptr<int64_t>(), si.data_ptr<int64_t>(), n,
                             staging_base_ptr, base_k_ptr, page_stride);
}

// Entry for the process path: Python lists auto-converted to std::vector by
// pybind (no torch tensor construction at all).
void copy_staging_pages_to_blocks_from_lists(
    std::vector<int64_t> target_block_ids,
    std::vector<int64_t> staging_indices,
    int64_t staging_base_ptr,
    int64_t base_k_ptr,
    int64_t page_stride)
{
    const int64_t n = static_cast<int64_t>(target_block_ids.size());
    TORCH_CHECK(n == static_cast<int64_t>(staging_indices.size()),
                "target_block_ids and staging_indices length mismatch");
    if (n == 0) return;
    lru_copy_pages_host_core(target_block_ids.data(), staging_indices.data(), n,
                             staging_base_ptr, base_k_ptr, page_stride);
}

// ---------------------------------------------------------------------------
// Persistent scratch for run_lru_install_fused's compact-input pack + D2H.
//
// Two problems this fixes on the worker thread (both stalled the decode main
// thread and showed up as a GPU bubble):
//  1. The D2H destination used to be a std::vector (PAGEABLE) host buffer. A
//     cudaMemcpyAsync into pageable memory is NOT async -- it blocks the calling
//     thread for the whole copy (~59us observed) and holds CUDA driver context
//     resources, so the decode main thread's cudaLaunchKernel (e.g. merge) can't
//     get in => GPU idles. A PINNED (cudaHostAlloc) destination makes the copy a
//     true async DMA that returns immediately; only the explicit
//     cudaStreamSynchronize waits, without hogging the driver lock.
//  2. The device source used to be a per-install torch::empty, which grabs the
//     process-global PyTorch caching-allocator lock. A persistent cudaMalloc
//     buffer avoids that entirely.
//
// Grow-only, single buffer each. Safe without an event guard because the worker
// is single-threaded and run_lru_install_fused cudaStreamSynchronizes after the
// D2H before returning, so both buffers are fully consumed before the next call.
// ---------------------------------------------------------------------------
struct LruPackScratch {
    int64_t* d_pack = nullptr;   // device source for the pack kernel + D2H
    int64_t* h_pack = nullptr;   // PINNED host destination for the D2H
    int64_t capacity = 0;        // in int64 elements
};

static LruPackScratch g_lru_pack;

static void ensure_lru_pack_scratch(int64_t needed_elems) {
    if (g_lru_pack.d_pack != nullptr && g_lru_pack.h_pack != nullptr
        && g_lru_pack.capacity >= needed_elems) {
        return;
    }
    // Grow-only. cudaFree/cudaFreeHost sync the device, but this only happens
    // while the buffers are still growing (a few times during warmup); at steady
    // state capacity is stable and this is a pure early-return.
    if (g_lru_pack.d_pack != nullptr) {
        CHECK_CUDA(cudaFree(g_lru_pack.d_pack));
        g_lru_pack.d_pack = nullptr;
    }
    if (g_lru_pack.h_pack != nullptr) {
        CHECK_CUDA(cudaFreeHost(g_lru_pack.h_pack));
        g_lru_pack.h_pack = nullptr;
    }
    const size_t bytes = static_cast<size_t>(needed_elems) * sizeof(int64_t);
    CHECK_CUDA(cudaMalloc(&g_lru_pack.d_pack, bytes));
    CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&g_lru_pack.h_pack),
                             bytes, cudaHostAllocDefault));
    g_lru_pack.capacity = needed_elems;
}

// ---------------------------------------------------------------------------
// run_lru_install_fused: the entire LRU install (plan -> staging->KV scatter ->
// commit) in ONE call with the GIL released for its whole duration. Used by the
// background *thread* install path so the worker thread never holds the GIL
// while planning/copying/committing -- the decode main thread keeps launching
// CUDA kernels unstalled. No py::dict marshalling of per-page tensors (that
// Python glue in run_pk_lru_install_core was the real GIL hog); returns a tiny
// int summary. Copy + commit happen only for the metrics-off fast path; the
// Python run_pk_lru_install_core still serves the metrics/diagnostic path.
//
// The staging->KV scatter and its index H2D run on the CURRENT CUDA stream, which
// the caller (the worker thread) sets to its dedicated install stream before
// calling in. installed_pages counts pages scattered across all requests.
// ---------------------------------------------------------------------------
py::dict run_lru_install_fused(
    const std::vector<std::string>& request_ids,
    const std::string& layer_name,
    int64_t group_idx,
    const std::vector<int64_t>& row_request_indices,
    torch::Tensor context_lens,
    torch::Tensor remote_page_ids,
    torch::Tensor remote_page_table,
    torch::Tensor remote_page_counts,
    torch::Tensor local_page_ids,
    torch::Tensor local_page_counts,
    int64_t fallback_access_step,
    int64_t staging_base_ptr,
    int64_t base_k_ptr,
    int64_t page_stride) {
    check_cuda_i32_tensor_noncontig(context_lens, "context_lens", 1);
    check_cuda_i32_tensor_noncontig(remote_page_ids, "remote_page_ids", 2);
    check_cuda_i32_tensor_noncontig(remote_page_table, "remote_page_table", 2);
    check_cuda_i32_tensor_noncontig(remote_page_counts, "remote_page_counts", 1);
    check_cuda_i32_tensor_noncontig(local_page_ids, "local_page_ids", 2);
    check_cuda_i32_tensor_noncontig(local_page_counts, "local_page_counts", 1);
    TORCH_CHECK(staging_base_ptr != 0, "staging_base_ptr must be non-zero");
    TORCH_CHECK(base_k_ptr != 0, "base_k_ptr must be non-zero");
    TORCH_CHECK(page_stride > 0, "page_stride must be positive");

    const int64_t num_rows = static_cast<int64_t>(row_request_indices.size());
    const int64_t remote_budget = remote_page_ids.size(1);
    const int64_t local_budget = local_page_ids.size(1);
    TORCH_CHECK(context_lens.size(0) >= num_rows, "context_lens too short");
    TORCH_CHECK(remote_page_table.size(0) >= num_rows,
                "remote_page_table rows too short");
    TORCH_CHECK(remote_page_counts.size(0) >= num_rows,
                "remote_page_counts too short");
    TORCH_CHECK(local_page_counts.size(0) >= num_rows,
                "local_page_counts too short");
    TORCH_CHECK(remote_page_table.size(1) == remote_budget,
                "remote_page_table budget mismatch");
    TORCH_CHECK(local_page_ids.size(1) == local_budget,
                "local_page_ids budget mismatch");

    // Packed int64 host layout (matches lru_plan_installs_from_compact_gpu_inputs
    // / pack_lru_compact_inputs_kernel).
    const int64_t context_off = 0;
    const int64_t remote_counts_off = context_off + num_rows;
    const int64_t local_counts_off = remote_counts_off + num_rows;
    const int64_t remote_page_ids_off = local_counts_off + num_rows;
    const int64_t remote_page_table_off =
        remote_page_ids_off + num_rows * remote_budget;
    const int64_t local_page_ids_off =
        remote_page_table_off + num_rows * remote_budget;
    const int64_t packed_values = local_page_ids_off + num_rows * local_budget;

    const int64_t* row_req_ptr = row_request_indices.data();

    int64_t installed_pages = 0;
    int64_t install_requests = 0;
    {
        py::gil_scoped_release release;  // pack+D2H+plan+copy+commit all GIL-free

        // Make the compact inputs contiguous HERE (aten, GIL released) instead of
        // on the worker thread's Python side -- keeps the worker's GIL-held glue
        // near zero so the decode main thread isn't stalled at submit time.
        auto ctx_c = context_lens.contiguous();
        auto rpi_c = remote_page_ids.contiguous();
        auto rpt_c = remote_page_table.contiguous();
        auto rpc_c = remote_page_counts.contiguous();
        auto lpi_c = local_page_ids.contiguous();
        auto lpc_c = local_page_counts.contiguous();

        // Pack the 6 compact CUDA int32 inputs into ONE int64 GPU buffer, then one
        // D2H to a PINNED host buffer on the worker's current stream. Persistent
        // scratch (device src + pinned dst): the pinned dst keeps the D2H a true
        // async DMA (a pageable dst blocked the worker ~59us and hogged the driver
        // context lock, stalling the decode main thread => GPU bubble), and the
        // persistent device src avoids the caching-allocator lock. The packed host
        // ints are fed straight to the CPU planner core -- no py::dict / from_blob.
        int64_t* packed_host = nullptr;
        if (packed_values > 0) {
            ensure_lru_pack_scratch(packed_values);
            int64_t* d_packed = g_lru_pack.d_pack;
            packed_host = g_lru_pack.h_pack;  // pinned
            constexpr int threads = 256;
            const int64_t blocks_i64 = std::min<int64_t>(
                (packed_values + threads - 1) / threads, 65535);
            const dim3 blocks(
                static_cast<unsigned int>(std::max<int64_t>(1, blocks_i64)));
            pack_lru_compact_inputs_kernel<<<
                blocks, threads, 0,
                at::cuda::getCurrentCUDAStream(ctx_c.get_device())>>>(
                ctx_c.data_ptr<int32_t>(),
                rpi_c.data_ptr<int32_t>(),
                rpt_c.data_ptr<int32_t>(),
                rpc_c.data_ptr<int32_t>(),
                lpi_c.data_ptr<int32_t>(),
                lpc_c.data_ptr<int32_t>(),
                d_packed,
                num_rows, remote_budget, local_budget);
            CHECK_CUDA(cudaGetLastError());
            cudaStream_t stream = at::cuda::getCurrentCUDAStream(
                ctx_c.get_device());
            CHECK_CUDA(cudaMemcpyAsync(
                packed_host, d_packed,
                static_cast<size_t>(packed_values) * sizeof(int64_t),
                cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
        }
        const int64_t* pk = packed_host;

        LruPlanResult plan = plan_installs_core_nogil(
            row_req_ptr,
            pk + context_off,
            pk + remote_page_ids_off,
            pk + remote_page_table_off,
            pk + remote_counts_off,
            pk + local_page_ids_off,
            pk + local_counts_off,
            num_rows, remote_budget, local_budget,
            request_ids, layer_name, group_idx,
            fallback_access_step, /*include_details=*/false);

        installed_pages = static_cast<int64_t>(plan.target_block_ids.size());
        if (installed_pages > 0) {
            // One scatter over all installs (index -> block is request-agnostic);
            // reuses the same host-core the inline path uses (persistent pinned +
            // device scratch, one async H2D + one kernel launch).
            lru_copy_pages_host_core(
                plan.target_block_ids.data(), plan.staging_indices.data(),
                installed_pages, staging_base_ptr, base_k_ptr, page_stride);

            // A request commits iff it planned >=1 install (copy is all-or-throw,
            // so any planned install for a request is a success here).
            const int64_t num_requests =
                static_cast<int64_t>(plan.request_indices.size());
            std::vector<int64_t> success(static_cast<size_t>(num_requests), 0);
            for (int64_t i = 0; i < num_requests; ++i) {
                if (plan.request_offsets[static_cast<size_t>(i + 1)]
                        > plan.request_offsets[static_cast<size_t>(i)]) {
                    success[static_cast<size_t>(i)] = 1;
                    ++install_requests;
                }
            }
            commit_installs_core_nogil(
                request_ids, layer_name, group_idx,
                plan.request_indices.data(),
                plan.request_offsets.data(),
                plan.logical_page_ids.data(),
                plan.target_block_ids.data(),
                plan.victim_page_ids.data(),
                plan.access_steps.data(),
                success.data(),
                num_requests);
        }
    }

    py::dict out;  // GIL re-held here
    out["installed_pages"] = installed_pages;
    out["planned_installs"] = installed_pages;
    out["evicted_pages"] = installed_pages;
    out["copy_failed_pages"] = static_cast<int64_t>(0);
    out["install_requests"] = install_requests;
    return out;
}

// ---------------------------------------------------------------------------
// build_selector_stats_table_fused: fuse the whole selector-stats pointer-table
// build for _maybe_fetch_unified_kv_selector_stats into ONE kernel launch. It
// replaces ~6 elementwise aten ops (max_logical_pages = clamp/div/sub/add), a
// GPU->CPU sync (.to("cpu").tolist()), and the separate
// build_selector_stats_pointer_table launch. Output matches that helper exactly:
//   max_logical[r] = clamp(floordiv(max(context_lens[r]-1,0)+tpb-1, tpb), 0, P)
//   valid = (p < max_logical[r]) && (p < stats_pages[r]) && valid_req_rows[r]
//   out[r,p] = valid ? stats_base_ptrs[r] + p*stats_bytes : 0
// ---------------------------------------------------------------------------
__global__ void build_selector_stats_table_fused_kernel(
    const int64_t* __restrict__ context_lens,
    const int64_t* __restrict__ stats_base_ptrs,
    const int64_t* __restrict__ stats_pages,
    const bool* __restrict__ valid_req_rows,
    int64_t* __restrict__ out,
    int64_t num_rows,
    int64_t num_table_pages,
    int64_t tokens_per_block,
    int64_t stats_bytes)
{
    const int64_t total = num_rows * num_table_pages;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t r = idx / num_table_pages;
        const int64_t p = idx - r * num_table_pages;
        int64_t sc = context_lens[r] - 1;
        if (sc < 0) sc = 0;
        int64_t ml = (sc + tokens_per_block - 1) / tokens_per_block;
        if (ml < 0) ml = 0;
        if (ml > num_table_pages) ml = num_table_pages;
        const bool valid =
            (p < ml) && (p < stats_pages[r]) && valid_req_rows[r];
        out[idx] = valid ? (stats_base_ptrs[r] + p * stats_bytes)
                         : static_cast<int64_t>(0);
    }
}

torch::Tensor build_selector_stats_table_fused(
    torch::Tensor context_lens,      // int64 CUDA [num_rows]
    torch::Tensor stats_base_ptrs,   // int64 CUDA [num_rows]
    torch::Tensor stats_pages,       // int64 CUDA [num_rows]
    torch::Tensor valid_req_rows,    // bool  CUDA [num_rows]
    int64_t tokens_per_block,
    int64_t num_table_pages,
    int64_t stats_bytes)
{
    TORCH_CHECK(context_lens.is_cuda(), "context_lens must be CUDA");
    TORCH_CHECK(context_lens.dtype() == torch::kInt64, "context_lens must be int64");
    TORCH_CHECK(stats_base_ptrs.dtype() == torch::kInt64,
                "stats_base_ptrs must be int64");
    TORCH_CHECK(stats_pages.dtype() == torch::kInt64, "stats_pages must be int64");
    TORCH_CHECK(valid_req_rows.dtype() == torch::kBool, "valid_req_rows must be bool");
    TORCH_CHECK(tokens_per_block > 0, "tokens_per_block must be positive");

    const int64_t num_rows = context_lens.size(0);
    auto ctx = context_lens.contiguous();
    auto sbp = stats_base_ptrs.contiguous();
    auto sp = stats_pages.contiguous();
    auto vr = valid_req_rows.contiguous();
    auto out = torch::empty(
        {num_rows, num_table_pages},
        torch::TensorOptions().dtype(torch::kInt64).device(context_lens.device()));

    const int64_t total = num_rows * num_table_pages;
    if (total > 0) {
        constexpr int threads = 256;
        const int64_t blocks_i64 =
            std::min<int64_t>((total + threads - 1) / threads, 65535);
        const int blocks = static_cast<int>(std::max<int64_t>(1, blocks_i64));
        build_selector_stats_table_fused_kernel<<<
            blocks, threads, 0,
            at::cuda::getCurrentCUDAStream(context_lens.get_device())>>>(
            ctx.data_ptr<int64_t>(), sbp.data_ptr<int64_t>(),
            sp.data_ptr<int64_t>(), vr.data_ptr<bool>(),
            out.data_ptr<int64_t>(),
            num_rows, num_table_pages, tokens_per_block, stats_bytes);
        CHECK_CUDA(cudaGetLastError());
    }
    return out;
}

// ---------------------------------------------------------------------------
// build_selector_stats_table_from_reqs: like build_selector_stats_table_fused
// but ALSO does the per-row gather (row -> request -> sidecar base_ptr/pages) and
// the valid-row mask in C++, so Python passes only small lists (no per-row loop,
// no 3x torch.tensor(list) H2D). row_request_indices is [num_rows]; req_base_ptrs
// and req_pages are indexed by request idx ([num_reqs], 0 for requests without a
// sidecar). valid mirrors the old ``req_idx < num_reqs`` mask.
// ---------------------------------------------------------------------------
torch::Tensor build_selector_stats_table_from_reqs(
    torch::Tensor context_lens,                      // int64 CUDA [num_rows]
    const std::vector<int64_t>& row_request_indices, // [num_rows]
    const std::vector<int64_t>& req_base_ptrs,       // [num_reqs]
    const std::vector<int64_t>& req_pages,           // [num_reqs]
    int64_t tokens_per_block,
    int64_t num_table_pages,
    int64_t stats_bytes)
{
    TORCH_CHECK(context_lens.is_cuda(), "context_lens must be CUDA");
    TORCH_CHECK(context_lens.dtype() == torch::kInt64, "context_lens must be int64");
    TORCH_CHECK(tokens_per_block > 0, "tokens_per_block must be positive");
    const int64_t num_rows = context_lens.size(0);
    TORCH_CHECK(static_cast<int64_t>(row_request_indices.size()) == num_rows,
                "row_request_indices length must equal num_rows");
    const int64_t num_reqs = static_cast<int64_t>(req_base_ptrs.size());
    TORCH_CHECK(static_cast<int64_t>(req_pages.size()) == num_reqs,
                "req_pages length must equal req_base_ptrs length");

    // Host gather (tiny loops, pure C++). base/pages are 0 for out-of-range req;
    // valid mirrors the old (req_idx < num_reqs) mask.
    std::vector<int64_t> h_base(static_cast<size_t>(num_rows));
    std::vector<int64_t> h_pages(static_cast<size_t>(num_rows));
    std::vector<uint8_t> h_valid(static_cast<size_t>(num_rows));
    for (int64_t r = 0; r < num_rows; ++r) {
        const int64_t req = row_request_indices[static_cast<size_t>(r)];
        h_valid[static_cast<size_t>(r)] = (req < num_reqs) ? 1 : 0;
        if (req >= 0 && req < num_reqs) {
            h_base[static_cast<size_t>(r)] = req_base_ptrs[static_cast<size_t>(req)];
            h_pages[static_cast<size_t>(r)] = req_pages[static_cast<size_t>(req)];
        } else {
            h_base[static_cast<size_t>(r)] = 0;
            h_pages[static_cast<size_t>(r)] = 0;
        }
    }

    auto ctx = context_lens.contiguous();
    const auto dev = context_lens.device();
    auto d_base = torch::empty(
        {num_rows}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    auto d_pages = torch::empty(
        {num_rows}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    auto d_valid = torch::empty(
        {num_rows}, torch::TensorOptions().dtype(torch::kBool).device(dev));
    auto out = torch::empty(
        {num_rows, num_table_pages},
        torch::TensorOptions().dtype(torch::kInt64).device(dev));

    if (num_rows > 0) {
        cudaStream_t stream =
            at::cuda::getCurrentCUDAStream(context_lens.get_device());
        // cudaMemcpyAsync from pageable host is host-synchronous for the source
        // read, so h_* are safe to destroy after these calls return.
        CHECK_CUDA(cudaMemcpyAsync(
            d_base.data_ptr<int64_t>(), h_base.data(),
            static_cast<size_t>(num_rows) * sizeof(int64_t),
            cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(
            d_pages.data_ptr<int64_t>(), h_pages.data(),
            static_cast<size_t>(num_rows) * sizeof(int64_t),
            cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(
            d_valid.data_ptr<bool>(), h_valid.data(),
            static_cast<size_t>(num_rows) * sizeof(uint8_t),
            cudaMemcpyHostToDevice, stream));

        const int64_t total = num_rows * num_table_pages;
        if (total > 0) {
            constexpr int threads = 256;
            const int64_t blocks_i64 =
                std::min<int64_t>((total + threads - 1) / threads, 65535);
            const int blocks = static_cast<int>(std::max<int64_t>(1, blocks_i64));
            build_selector_stats_table_fused_kernel<<<blocks, threads, 0, stream>>>(
                ctx.data_ptr<int64_t>(), d_base.data_ptr<int64_t>(),
                d_pages.data_ptr<int64_t>(), d_valid.data_ptr<bool>(),
                out.data_ptr<int64_t>(),
                num_rows, num_table_pages, tokens_per_block, stats_bytes);
            CHECK_CUDA(cudaGetLastError());
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// launch_fire_and_wait
// ---------------------------------------------------------------------------

void launch_fire_and_wait(int request_tag, int timeout_iters)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");

    fire_and_wait_kernel<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        g_worker.d_total_miss_count,
        g_worker.d_request_signal,
        g_worker.d_completion_signal,
        g_worker.d_status,
        request_tag,
        timeout_iters
    );
}

// ---------------------------------------------------------------------------
// launch_build_pointer_table
// ---------------------------------------------------------------------------

torch::Tensor launch_build_pointer_table(
    torch::Tensor block_tables,       // [num_rows, max_pages] int32
    torch::Tensor miss_index_table,   // [num_rows, max_pages] int32, -1 if not remote
    int64_t local_base_k_ptr,
    int64_t local_base_v_ptr,
    int64_t stride_k,
    int64_t stride_v,
    int64_t staging_base_ptr,
    int64_t staging_page_stride,
    int64_t v_offset_in_staging)
{
    int num_rows = block_tables.size(0);
    int max_pages = block_tables.size(1);
    int total = num_rows * max_pages;

    auto options = torch::TensorOptions()
        .dtype(torch::kInt64)
        .device(block_tables.device());
    // Output: [num_rows, 2, max_pages] matching host path format
    auto pointer_table = torch::zeros({num_rows, 2, max_pages}, options);

    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    build_pointer_table_kernel<<<blocks, threads, 0,
                                 at::cuda::getCurrentCUDAStream()>>>(
        block_tables.data_ptr<int32_t>(),
        miss_index_table.data_ptr<int32_t>(),
        pointer_table.data_ptr<int64_t>(),
        num_rows,
        max_pages,
        local_base_k_ptr,
        local_base_v_ptr,
        stride_k,
        stride_v,
        staging_base_ptr,
        staging_page_stride,
        v_offset_in_staging
    );

    return pointer_table;
}

// ---------------------------------------------------------------------------
// get_fetch_status
// ---------------------------------------------------------------------------

std::tuple<int32_t, int32_t> get_fetch_status()
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");

    FetchStatus host_status{};
    ScopedDevice guard(g_worker.decode_device);
    CHECK_CUDA(cudaMemcpy(&host_status, g_worker.d_status, sizeof(FetchStatus),
                          cudaMemcpyDeviceToHost));
    return std::make_tuple(host_status.error_code, host_status.last_completed_tag);
}

// Lean build for the fused path: allocate the [num_rows, budget] tables with
// torch::empty (the kernel self-initializes every slot to -1, see
// build_remote_page_table_with_lru_inputs_kernel), dropping the 3 host -1 fill
// kernels. Counts stay torch::zeros so the budget==0 / num_rows==0 no-launch
// early return still returns zeroed counts. Same dtype/contiguity contract.
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
                  torch::Tensor, torch::Tensor>
lean_build_remote_page_table_with_lru_inputs(
    torch::Tensor block_tables,
    torch::Tensor selected_pages,
    torch::Tensor context_lens,
    torch::Tensor row_to_request,
    int tokens_per_block)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");
    TORCH_CHECK(block_tables.is_cuda() && selected_pages.is_cuda() &&
                context_lens.is_cuda() && row_to_request.is_cuda(),
                "build inputs must be CUDA tensors");
    TORCH_CHECK(block_tables.dtype() == torch::kInt32 &&
                selected_pages.dtype() == torch::kInt32 &&
                context_lens.dtype() == torch::kInt32 &&
                row_to_request.dtype() == torch::kInt32,
                "build inputs must be int32");
    TORCH_CHECK(block_tables.is_contiguous() && selected_pages.is_contiguous() &&
                context_lens.is_contiguous() && row_to_request.is_contiguous(),
                "build inputs must be contiguous");

    const int num_rows = selected_pages.size(0);
    const int num_requests = block_tables.size(0);
    const int max_table_len = block_tables.size(1);
    const int budget = selected_pages.size(1);

    auto device = block_tables.device();
    auto options = torch::TensorOptions().dtype(torch::kInt32).device(device);
    auto remote_page_table = torch::empty({num_rows, budget}, options);
    auto remote_page_counts = torch::zeros({num_rows}, options);
    auto remote_page_ids = torch::empty({num_rows, budget}, options);
    auto local_page_ids = torch::empty({num_rows, budget}, options);
    auto local_page_counts = torch::zeros({num_rows}, options);

    if (num_rows == 0 || budget == 0) {
        return std::make_tuple(
            remote_page_table, remote_page_counts, remote_page_ids,
            local_page_ids, local_page_counts);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(num_rows);
    dim3 block(std::min(budget, 256));
    build_remote_page_table_with_lru_inputs_kernel<<<grid, block, 0, stream>>>(
        block_tables.data_ptr<int32_t>(),
        selected_pages.data_ptr<int32_t>(),
        context_lens.data_ptr<int32_t>(),
        row_to_request.data_ptr<int32_t>(),
        g_worker.d_page_to_staging_map,
        num_rows,
        num_requests,
        max_table_len,
        budget,
        tokens_per_block,
        remote_page_table.data_ptr<int32_t>(),
        remote_page_counts.data_ptr<int32_t>(),
        remote_page_ids.data_ptr<int32_t>(),
        local_page_ids.data_ptr<int32_t>(),
        local_page_counts.data_ptr<int32_t>()
    );

    return std::make_tuple(
        remote_page_table, remote_page_counts, remote_page_ids,
        local_page_ids, local_page_counts);
}

// ---------------------------------------------------------------------------
// pk_fetch_detect_and_build (fused hot path)
//   Chains detect_misses -> fire_and_wait -> single D2H(status) -> build tables
//   in one pybind call. Two wins over the per-op Python path:
//     * one synchronous cudaMemcpy of the whole FetchStatus struct instead of
//       the old get_fetch_status()+get_total_miss_count() pair (two blocking
//       D2H). FetchStatus.miss_count == d_total_miss_count (fire_and_wait_kernel
//       copies it at write time), so the separate miss read is redundant.
//     * removes ~4 pybind dispatches + the Python glue between them.
//   The metrics/timing path (CUDA-event elapsed, selected/diagnostics) stays on
//   the individual entry points in Python; this fused path is metrics-off only.
//   Steps 1->build communicate purely through g_worker device state, so the
//   ordering/semantics are identical to the unfused path.
// ---------------------------------------------------------------------------
std::tuple<int32_t, int32_t, int32_t,
           torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
pk_fetch_detect_and_build(
    torch::Tensor block_tables,
    torch::Tensor selected_pages,
    torch::Tensor context_lens,
    torch::Tensor row_to_request,
    torch::Tensor row_to_slot,
    torch::Tensor row_to_slot_epoch,
    int num_requests,
    int tokens_per_block,
    int request_tag,
    int layer_idx,
    int timeout_iters)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");

    // Step 1: detect misses (5 cudaMemsetAsync resets + detect_misses_kernel).
    // NOTE: kept as the original hardware-memset path on purpose — merging the
    // resets into a compute kernel added work on the decode-critical stream and
    // regressed a downstream host launch (torch.full in local attention) via
    // async backpressure. The empty-alloc build below is the kept win.
    launch_detect_misses(
        block_tables, selected_pages, context_lens, row_to_request,
        row_to_slot, row_to_slot_epoch, num_requests, tokens_per_block,
        request_tag, layer_idx);

    // Step 2: signal prefill + poll completion on the decode stream.
    launch_fire_and_wait(request_tag, timeout_iters);

    // Step 3: single synchronous D2H of the whole status struct. This drains the
    // stream (so fire_and_wait's spin kernel has completed) exactly like the old
    // get_fetch_status()/get_total_miss_count() pair, but with one cudaMemcpy.
    FetchStatus host_status{};
    {
        ScopedDevice guard(g_worker.decode_device);
        CHECK_CUDA(cudaMemcpy(&host_status, g_worker.d_status,
                              sizeof(FetchStatus), cudaMemcpyDeviceToHost));
    }
    const int32_t error_code = host_status.error_code;
    const int32_t last_tag = host_status.last_completed_tag;
    const int32_t miss_count = host_status.miss_count;

    // Step 4: build remote/LRU tables only when the fetch succeeded with misses.
    // On error or zero-miss, return empty tensors; Python inspects error_code /
    // miss_count and short-circuits (raise / return None) exactly as before, so
    // the placeholder tensors are never consumed in those branches.
    if (error_code != 0 || miss_count == 0) {
        auto empty = torch::empty(
            {0},
            torch::TensorOptions().dtype(torch::kInt32).device(block_tables.device()));
        return std::make_tuple(error_code, last_tag, miss_count,
                               empty, empty, empty, empty, empty);
    }

    auto tables = lean_build_remote_page_table_with_lru_inputs(
        block_tables, selected_pages, context_lens, row_to_request,
        tokens_per_block);

    return std::make_tuple(
        error_code, last_tag, miss_count,
        std::get<0>(tables), std::get<1>(tables), std::get<2>(tables),
        std::get<3>(tables), std::get<4>(tables));
}

// Host wrapper for the cooperative mega-kernel. Same signature/return as
// pk_fetch_detect_and_build; collapses that path's ~9 launches into ONE
// cudaLaunchCooperativeKernel (+ output alloc + one status D2H). Falls back to
// pk_fetch_detect_and_build when cooperative launch is unsupported, the batch is
// degenerate, or the launch itself fails.
std::tuple<int32_t, int32_t, int32_t,
           torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
pk_fetch_mega(
    torch::Tensor block_tables,
    torch::Tensor selected_pages,
    torch::Tensor context_lens,
    torch::Tensor row_to_request,
    torch::Tensor row_to_slot,
    torch::Tensor row_to_slot_epoch,
    int num_requests,
    int tokens_per_block,
    int request_tag,
    int layer_idx,
    int timeout_iters)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");

    const int num_rows = selected_pages.size(0);
    const int budget = selected_pages.size(1);

    int coop_supported = 0;
    cudaDeviceGetAttribute(&coop_supported, cudaDevAttrCooperativeLaunch,
                           g_worker.decode_device);
    if (!coop_supported || num_rows == 0 || budget == 0) {
        return pk_fetch_detect_and_build(
            block_tables, selected_pages, context_lens, row_to_request,
            row_to_slot, row_to_slot_epoch, num_requests, tokens_per_block,
            request_tag, layer_idx, timeout_iters);
    }

    TORCH_CHECK(block_tables.is_cuda() && selected_pages.is_cuda() &&
                context_lens.is_cuda() && row_to_request.is_cuda() &&
                row_to_slot.is_cuda() && row_to_slot_epoch.is_cuda(),
                "pk_fetch_mega inputs must be CUDA tensors");
    TORCH_CHECK(block_tables.dtype() == torch::kInt32 &&
                selected_pages.dtype() == torch::kInt32 &&
                context_lens.dtype() == torch::kInt32 &&
                row_to_request.dtype() == torch::kInt32 &&
                row_to_slot.dtype() == torch::kInt32 &&
                row_to_slot_epoch.dtype() == torch::kInt32,
                "pk_fetch_mega inputs must be int32");
    TORCH_CHECK(block_tables.is_contiguous() && selected_pages.is_contiguous() &&
                context_lens.is_contiguous() && row_to_request.is_contiguous() &&
                row_to_slot.is_contiguous() && row_to_slot_epoch.is_contiguous(),
                "pk_fetch_mega inputs must be contiguous");

    const int max_table_len = block_tables.size(1);

    auto device = block_tables.device();
    auto options = torch::TensorOptions().dtype(torch::kInt32).device(device);
    auto remote_page_table = torch::empty({num_rows, budget}, options);
    auto remote_page_counts = torch::zeros({num_rows}, options);
    auto remote_page_ids = torch::empty({num_rows, budget}, options);
    auto local_page_ids = torch::empty({num_rows, budget}, options);
    auto local_page_counts = torch::zeros({num_rows}, options);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    ScopedDevice guard(g_worker.decode_device);

    // Fixed 256-thread blocks (not tied to budget): the detect/build phases are
    // grid-stride over `budget` so extra threads simply idle, while the 4MB P0
    // reset gets full warps for bandwidth. __syncthreads in build_row_device is
    // reached uniformly by all threads regardless of budget.
    const int block_threads = 256;
    // Grid sized to fully occupy the device: all blocks co-resident (so grid.sync
    // is valid) and independent of num_rows (grid-stride handles any batch).
    int max_blocks_per_sm = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks_per_sm, pk_fetch_mega_kernel, block_threads, 0));
    int num_sms = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount,
                                      g_worker.decode_device));
    int grid_blocks = max_blocks_per_sm * num_sms;
    if (grid_blocks < 1) grid_blocks = 1;

    const int status_words =
        static_cast<int>(sizeof(FetchStatus) / sizeof(int32_t));
    const int bitmap_words = MAX_BATCH_SIZE * BITMAP_WORDS_PER_REQUEST;
    const int staging_words = MAX_BATCH_SIZE * MAX_LOGICAL_PAGES_PER_REQUEST;

    // Arg locals (order MUST match pk_fetch_mega_kernel's parameter list).
    const int32_t* a_block_tables = block_tables.data_ptr<int32_t>();
    const int32_t* a_selected = selected_pages.data_ptr<int32_t>();
    const int32_t* a_context = context_lens.data_ptr<int32_t>();
    const int32_t* a_row_to_request = row_to_request.data_ptr<int32_t>();
    const int32_t* a_row_to_slot = row_to_slot.data_ptr<int32_t>();
    const int32_t* a_row_to_slot_epoch = row_to_slot_epoch.data_ptr<int32_t>();
    int a_num_requests = num_requests;
    int a_num_rows = num_rows;
    int a_max_table_len = max_table_len;
    int a_budget = budget;
    int a_tokens_per_block = tokens_per_block;
    int32_t a_request_tag = request_tag;
    int32_t a_layer_idx = layer_idx;
    int32_t a_timeout_iters = timeout_iters;
    BatchFetchRequest* a_request_buf = g_worker.d_request_buf;
    int32_t* a_total_miss_count = g_worker.d_total_miss_count;
    uint32_t* a_dedup_bitmap = g_worker.d_dedup_bitmap;
    int32_t* a_page_to_staging_map = g_worker.d_page_to_staging_map;
    int32_t* a_peer_request_signal = g_worker.d_request_signal;
    int32_t* a_local_completion_signal = g_worker.d_completion_signal;
    FetchStatus* a_status = g_worker.d_status;
    int a_bitmap_words = bitmap_words;
    int a_staging_words = staging_words;
    int a_status_words = status_words;
    int32_t* a_remote_page_table = remote_page_table.data_ptr<int32_t>();
    int32_t* a_remote_page_counts = remote_page_counts.data_ptr<int32_t>();
    int32_t* a_remote_page_ids = remote_page_ids.data_ptr<int32_t>();
    int32_t* a_local_page_ids = local_page_ids.data_ptr<int32_t>();
    int32_t* a_local_page_counts = local_page_counts.data_ptr<int32_t>();

    void* args[] = {
        &a_block_tables, &a_selected, &a_context, &a_row_to_request,
        &a_row_to_slot, &a_row_to_slot_epoch,
        &a_num_requests, &a_num_rows, &a_max_table_len, &a_budget,
        &a_tokens_per_block, &a_request_tag, &a_layer_idx, &a_timeout_iters,
        &a_request_buf, &a_total_miss_count, &a_dedup_bitmap,
        &a_page_to_staging_map, &a_peer_request_signal,
        &a_local_completion_signal, &a_status,
        &a_bitmap_words, &a_staging_words, &a_status_words,
        &a_remote_page_table, &a_remote_page_counts, &a_remote_page_ids,
        &a_local_page_ids, &a_local_page_counts,
    };

    cudaError_t launch_err = cudaLaunchCooperativeKernel(
        (void*)pk_fetch_mega_kernel, dim3(grid_blocks), dim3(block_threads),
        args, 0, stream);
    if (launch_err != cudaSuccess) {
        (void)cudaGetLastError();  // clear the sticky error before falling back
        return pk_fetch_detect_and_build(
            block_tables, selected_pages, context_lens, row_to_request,
            row_to_slot, row_to_slot_epoch, num_requests, tokens_per_block,
            request_tag, layer_idx, timeout_iters);
    }

    // Single blocking D2H of the whole status struct (error/tag/miss), same as
    // the fused path. This also drains the stream (mega-kernel + fetch spin done).
    FetchStatus host_status{};
    CHECK_CUDA(cudaMemcpy(&host_status, g_worker.d_status, sizeof(FetchStatus),
                          cudaMemcpyDeviceToHost));
    return std::make_tuple(
        host_status.error_code, host_status.last_completed_tag,
        host_status.miss_count, remote_page_table, remote_page_counts,
        remote_page_ids, local_page_ids, local_page_counts);
}

// OVERLAP path part 1: reset + detect + FIRE (signal prefill only, no wait).
// Returns immediately so the decode stream can run local attention while prefill
// gathers. No D2H. Keeps the hardware cudaMemsetAsync resets (via
// launch_detect_misses) — do NOT fold them into a compute kernel (backpressure).
void pk_fetch_kick(
    torch::Tensor block_tables,
    torch::Tensor selected_pages,
    torch::Tensor context_lens,
    torch::Tensor row_to_request,
    torch::Tensor row_to_slot,
    torch::Tensor row_to_slot_epoch,
    int num_requests,
    int tokens_per_block,
    int request_tag,
    int layer_idx)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");
    launch_detect_misses(
        block_tables, selected_pages, context_lens, row_to_request,
        row_to_slot, row_to_slot_epoch, num_requests, tokens_per_block,
        request_tag, layer_idx);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    pk_fire_kernel<<<1, 32, 0, stream>>>(
        g_worker.d_total_miss_count,
        g_worker.d_request_signal,
        g_worker.d_completion_signal,
        g_worker.d_status,
        request_tag);
}

// OVERLAP path part 2: WAIT (poll completion) + single status D2H + build. Called
// AFTER local attention, so most of the remote gather already overlapped with it.
std::tuple<int32_t, int32_t, int32_t,
           torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
pk_fetch_wait_and_build(
    torch::Tensor block_tables,
    torch::Tensor selected_pages,
    torch::Tensor context_lens,
    torch::Tensor row_to_request,
    int tokens_per_block,
    int request_tag,
    int timeout_iters)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    pk_wait_kernel<<<1, 32, 0, stream>>>(
        g_worker.d_total_miss_count,
        g_worker.d_completion_signal,
        g_worker.d_status,
        request_tag,
        timeout_iters);

    FetchStatus host_status{};
    {
        ScopedDevice guard(g_worker.decode_device);
        CHECK_CUDA(cudaMemcpy(&host_status, g_worker.d_status,
                              sizeof(FetchStatus), cudaMemcpyDeviceToHost));
    }
    const int32_t error_code = host_status.error_code;
    const int32_t last_tag = host_status.last_completed_tag;
    const int32_t miss_count = host_status.miss_count;

    if (error_code != 0 || miss_count == 0) {
        auto empty = torch::empty(
            {0},
            torch::TensorOptions().dtype(torch::kInt32).device(block_tables.device()));
        return std::make_tuple(error_code, last_tag, miss_count,
                               empty, empty, empty, empty, empty);
    }

    auto tables = lean_build_remote_page_table_with_lru_inputs(
        block_tables, selected_pages, context_lens, row_to_request,
        tokens_per_block);
    return std::make_tuple(
        error_code, last_tag, miss_count,
        std::get<0>(tables), std::get<1>(tables), std::get<2>(tables),
        std::get<3>(tables), std::get<4>(tables));
}

// NOSYNC variant: enqueue the wait kernel on the decode stream and build the
// tables, but do NOT read status back (no host D2H, no host block on the fetch).
// The wait kernel still makes the *stream* wait for the cross-GPU fetch, so any
// GPU op enqueued after this (remote attention, and the worker install once it
// waits on the returned event) reads fetched staging -- correctness comes from
// stream ordering, not a host sync. Tables are always built (empty when there
// are no misses; downstream remote attention over an empty table is a no-op).
// error_code / miss_count are intentionally not surfaced here; the caller runs
// the remote path unconditionally and checks errors out of band.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
pk_fetch_wait_and_build_nosync(
    torch::Tensor block_tables,
    torch::Tensor selected_pages,
    torch::Tensor context_lens,
    torch::Tensor row_to_request,
    int tokens_per_block,
    int request_tag,
    int timeout_iters)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    pk_wait_kernel<<<1, 32, 0, stream>>>(
        g_worker.d_total_miss_count,
        g_worker.d_completion_signal,
        g_worker.d_status,
        request_tag,
        timeout_iters);
    return lean_build_remote_page_table_with_lru_inputs(
        block_tables, selected_pages, context_lens, row_to_request,
        tokens_per_block);
}

py::dict get_fire_and_wait_timing()
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");

    FetchStatus host_status{};
    ScopedDevice guard(g_worker.decode_device);
    CHECK_CUDA(cudaMemcpy(&host_status, g_worker.d_status, sizeof(FetchStatus),
                          cudaMemcpyDeviceToHost));

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, g_worker.decode_device));
    const double cycles_to_us = prop.clockRate > 0
        ? 1000.0 / static_cast<double>(prop.clockRate)
        : 0.0;

    py::dict timing;
    timing["error_code"] = host_status.error_code;
    timing["last_completed_tag"] = host_status.last_completed_tag;
    timing["miss_count"] = host_status.miss_count;
    timing["poll_iters"] = host_status.poll_iters;
    timing["clock_rate_khz"] = prop.clockRate;

#define ADD_TIMING_FIELD(name, value)                                           \
    do {                                                                        \
        const uint64_t _cycles = (value);                                       \
        timing[#name "_cycles"] = _cycles;                                      \
        timing[#name "_us"] = static_cast<double>(_cycles) * cycles_to_us;      \
    } while (0)

    ADD_TIMING_FIELD(load_reset, host_status.load_reset_cycles);
    ADD_TIMING_FIELD(fence_system, host_status.fence_system_cycles);
    ADD_TIMING_FIELD(signal, host_status.signal_cycles);
    ADD_TIMING_FIELD(poll, host_status.poll_cycles);
    ADD_TIMING_FIELD(completion, host_status.completion_cycles);
    ADD_TIMING_FIELD(total, host_status.total_cycles);

#undef ADD_TIMING_FIELD

    return timing;
}

py::dict get_prefill_gather_timing()
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");
    TORCH_CHECK(g_worker.prefill_device >= 0 && g_worker.d_prefill_timing != nullptr,
                "Prefill gather timing is only available on the prefill worker");

    PrefillGatherTiming host_timing{};
    ScopedDevice guard(g_worker.prefill_device);
    CHECK_CUDA(cudaMemcpy(&host_timing, g_worker.d_prefill_timing,
                          sizeof(PrefillGatherTiming),
                          cudaMemcpyDeviceToHost));

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, g_worker.prefill_device));
    const double cycles_to_us = prop.clockRate > 0
        ? 1000.0 / static_cast<double>(prop.clockRate)
        : 0.0;
    const double per_block_scale = host_timing.completed_blocks > 0
        ? cycles_to_us / static_cast<double>(host_timing.completed_blocks)
        : 0.0;

    py::dict timing;
    timing["request_tag"] = host_timing.request_tag;
    timing["total_pages"] = host_timing.total_pages;
    timing["completed_blocks"] = host_timing.completed_blocks;
    timing["peer_store_mode"] = host_timing.peer_store_mode;
    timing["clock_rate_khz"] = prop.clockRate;

#define ADD_SUM_TIMING_FIELD(name, value)                                       \
    do {                                                                        \
        const uint64_t _cycles = (value);                                       \
        timing[#name "_cycles_sum"] = _cycles;                                  \
        timing[#name "_us_sum"] = static_cast<double>(_cycles) * cycles_to_us;  \
        timing[#name "_us_per_block"] =                                        \
            static_cast<double>(_cycles) * per_block_scale;                     \
    } while (0)

#define ADD_MAX_TIMING_FIELD(name, value)                                       \
    do {                                                                        \
        const uint64_t _cycles = (value);                                       \
        timing[#name "_cycles_max"] = _cycles;                                  \
        timing[#name "_us_max"] = static_cast<double>(_cycles) * cycles_to_us;  \
    } while (0)

    ADD_SUM_TIMING_FIELD(init_wait, host_timing.init_wait_cycles);
    ADD_SUM_TIMING_FIELD(page_lookup, host_timing.page_lookup_cycles);
    ADD_SUM_TIMING_FIELD(tma_issue, host_timing.tma_issue_cycles);
    ADD_SUM_TIMING_FIELD(tma_wait, host_timing.tma_wait_cycles);
    ADD_SUM_TIMING_FIELD(peer_store, host_timing.peer_store_cycles);
    ADD_SUM_TIMING_FIELD(page_loop, host_timing.page_loop_cycles);
    ADD_SUM_TIMING_FIELD(tma_commit, host_timing.tma_commit_cycles);
    ADD_SUM_TIMING_FIELD(gather_total, host_timing.gather_total_cycles);
    ADD_MAX_TIMING_FIELD(gather_total, host_timing.gather_total_max_cycles);
    ADD_SUM_TIMING_FIELD(fence_system, host_timing.fence_system_cycles);
    ADD_SUM_TIMING_FIELD(completion_signal, host_timing.completion_signal_cycles);
    ADD_SUM_TIMING_FIELD(active_total, host_timing.active_total_cycles);
    ADD_MAX_TIMING_FIELD(active_total, host_timing.active_total_max_cycles);

#undef ADD_SUM_TIMING_FIELD
#undef ADD_MAX_TIMING_FIELD

    return timing;
}

// ---------------------------------------------------------------------------
// get_total_miss_count (diagnostic, synchronous)
// ---------------------------------------------------------------------------

int32_t get_total_miss_count()
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");

    int32_t count = 0;
    ScopedDevice guard(g_worker.decode_device);
    CHECK_CUDA(cudaMemcpy(&count, g_worker.d_total_miss_count, sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    return count;
}

// ---------------------------------------------------------------------------
// is_initialized
// ---------------------------------------------------------------------------

bool is_initialized()
{
    return g_worker.initialized;
}

std::tuple<int64_t, int64_t> get_pointer_range(int64_t ptr)
{
    TORCH_CHECK(ptr != 0, "Pointer must be non-zero");
    CUdeviceptr range_start = 0;
    size_t range_size = 0;
    CHECK_CU(cuPointerGetAttribute(
        &range_start,
        CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
        static_cast<CUdeviceptr>(ptr)));
    CHECK_CU(cuPointerGetAttribute(
        &range_size,
        CU_POINTER_ATTRIBUTE_RANGE_SIZE,
        static_cast<CUdeviceptr>(ptr)));
    TORCH_CHECK(range_start != 0, "Pointer range start is zero");
    TORCH_CHECK(range_size > 0, "Pointer range size is zero");
    return std::make_tuple(static_cast<int64_t>(range_start),
                           static_cast<int64_t>(range_size));
}

// ---------------------------------------------------------------------------
// init_prefill_worker_ipc
//
// IPC-based initialization for multi-process P/D architecture.
// Called on the PREFILL process. Uses IPC-mapped pointers for decode-side
// buffers (staging + completion_signal), and local pointers for prefill-side
// buffers (signal_in + request_buffer, allocated via cudaMalloc in Python).
//
// The persistent kernel reads from local signal/request_buffer and writes
// to IPC-mapped staging/completion (physically on decode's GPU via NVLink).
// ---------------------------------------------------------------------------

void init_prefill_worker_ipc(
    std::vector<torch::Tensor> kv_cache_pools, // dense by global layer idx
    torch::Tensor page_bytes_per_layer, // [num_layers] int32
    torch::Tensor block_table,       // [max_reqs, max_pages] int32 on prefill
    int64_t ipc_staging_ptr,         // IPC-mapped ptr to decode's staging buffer
    int64_t ipc_completion_ptr,      // IPC-mapped ptr to decode's completion signal
    int64_t local_signal_in_ptr,     // local ptr to signal_in (from cudaMalloc)
    int64_t local_request_buffer_ptr,// local ptr to request_buffer (from cudaMalloc)
    int max_miss_pages,              // max pages in staging buffer
    torch::Tensor layer_to_group,    // [num_layers] int32 global layer -> group id
    int num_sms,
    int block_threads)
{
    TORCH_CHECK(!g_worker.initialized, "Prefill TMA worker already initialized");
    TORCH_CHECK(!kv_cache_pools.empty(), "kv_cache_pools must be non-empty");
    TORCH_CHECK(page_bytes_per_layer.dim() == 1,
                "page_bytes_per_layer must be 1D");
    TORCH_CHECK(page_bytes_per_layer.dtype() == torch::kInt32,
                "page_bytes_per_layer must have dtype int32");
    TORCH_CHECK(page_bytes_per_layer.numel() ==
                static_cast<int64_t>(kv_cache_pools.size()),
                "page_bytes_per_layer must match kv_cache_pools length");
    for (const auto& pool : kv_cache_pools) {
        TORCH_CHECK(pool.is_cuda(), "all kv_cache_pools must be CUDA tensors");
        TORCH_CHECK(pool.is_contiguous(),
                    "all kv_cache_pools must be contiguous");
    }
    TORCH_CHECK(block_table.is_cuda(), "block_table must be CUDA tensor");
    TORCH_CHECK(ipc_staging_ptr != 0, "IPC staging pointer must be non-zero");
    TORCH_CHECK(ipc_completion_ptr != 0, "IPC completion pointer must be non-zero");
    TORCH_CHECK(local_signal_in_ptr != 0, "Local signal_in pointer must be non-zero");
    TORCH_CHECK(local_request_buffer_ptr != 0, "Local request_buffer pointer must be non-zero");
    TORCH_CHECK(layer_to_group.is_cuda(), "layer_to_group must be CUDA tensor");
    TORCH_CHECK(layer_to_group.dtype() == torch::kInt32,
                "layer_to_group must have dtype int32");
    TORCH_CHECK(layer_to_group.is_contiguous(),
                "layer_to_group must be contiguous");

    int prefill_device = kv_cache_pools[0].device().index();
    auto page_bytes_cpu = page_bytes_per_layer.to(torch::kCPU).contiguous();
    const int32_t* page_bytes_host = page_bytes_cpu.data_ptr<int32_t>();
    const int num_layers = static_cast<int>(kv_cache_pools.size());
    int max_page_bytes = 0;
    std::vector<int32_t> rows_per_page_host(num_layers, 0);
    for (int layer = 0; layer < num_layers; ++layer) {
        const int page_bytes = page_bytes_host[layer];
        TORCH_CHECK(page_bytes > 0, "page_bytes_per_layer entries must be positive");
        TORCH_CHECK(page_bytes % TILE_C == 0,
                    "page bytes must be divisible by TILE_C=", TILE_C,
                    ", got page_bytes=", page_bytes, " at layer=", layer);
        const int rows_per_page = page_bytes / TILE_C;
        TORCH_CHECK(rows_per_page % TILE_R == 0,
                    "rows_per_page must be divisible by TILE_R=", TILE_R,
                    " at layer=", layer);
        rows_per_page_host[layer] = rows_per_page;
        max_page_bytes = std::max(max_page_bytes, page_bytes);
    }

    g_worker.prefill_device = prefill_device;
    g_worker.decode_device = -1;  // not used in IPC mode
    g_worker.page_elems = max_page_bytes;  // in uint8 units = bytes
    g_worker.rows_per_page = max_page_bytes / TILE_C;
    g_worker.max_pages_per_request = static_cast<int>(block_table.size(1));
    g_worker.num_layers = num_layers;
    g_worker.num_layer_to_group = static_cast<int>(layer_to_group.numel());
    g_worker.num_block_table_groups = MAX_KV_GROUPS;
    g_worker.peer_store_mode = get_peer_store_mode();

    // Use the IPC-mapped and local pointers directly
    // Signal and request are local (decode writes via IPC)
    g_worker.d_request_signal = reinterpret_cast<int32_t*>(local_signal_in_ptr);
    g_worker.d_request_buf = reinterpret_cast<BatchFetchRequest*>(local_request_buffer_ptr);

    // Staging and completion are IPC-mapped (physically on decode GPU)
    g_worker.d_staging = reinterpret_cast<uint8_t*>(ipc_staging_ptr);
    g_worker.d_completion_signal = reinterpret_cast<int32_t*>(ipc_completion_ptr);

    // Allocate stop_flag and timing state locally
    {
        ScopedDevice guard(prefill_device);
        CHECK_CUDA(cudaMalloc(&g_worker.d_stop_flag, sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(g_worker.d_stop_flag, 0, sizeof(int32_t)));

        CHECK_CUDA(cudaMalloc(&g_worker.d_prefill_timing,
                              sizeof(PrefillGatherTiming)));
        CHECK_CUDA(cudaMemset(g_worker.d_prefill_timing, 0,
                              sizeof(PrefillGatherTiming)));
        const size_t req_table_bytes =
            static_cast<size_t>(MAX_KV_GROUPS) * MAX_PK_SLOTS *
            MAX_LOGICAL_PAGES_PER_REQUEST * sizeof(int32_t);
        CHECK_CUDA(cudaMalloc(&g_worker.d_req_block_table, req_table_bytes));
        CHECK_CUDA(cudaMemset(g_worker.d_req_block_table, 0xFF, req_table_bytes));
        CHECK_CUDA(cudaMalloc(&g_worker.d_slot_epoch,
                              MAX_PK_SLOTS * sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(g_worker.d_slot_epoch, 0,
                              MAX_PK_SLOTS * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&g_worker.d_layer_to_group,
                              layer_to_group.numel() * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_layer_to_group,
                              layer_to_group.data_ptr<int32_t>(),
                              layer_to_group.numel() * sizeof(int32_t),
                              cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMalloc(&g_worker.d_rows_per_page,
                              num_layers * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_rows_per_page,
                              rows_per_page_host.data(),
                              num_layers * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&g_worker.d_page_bytes,
                              num_layers * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_page_bytes,
                              page_bytes_host,
                              num_layers * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
    }

    // Note: in IPC mode, detect_misses and fire_and_wait run on decode process.
    // We don't allocate decode-side buffers here. They are allocated in decode
    // process and accessed via IPC.
    g_worker.d_total_miss_count = nullptr;
    g_worker.d_blocks_done_counter = nullptr;
    g_worker.d_status = nullptr;
    g_worker.d_dedup_bitmap = nullptr;
    g_worker.d_page_to_staging_map = nullptr;

    // Create TMA descriptor for the KV cache pool (viewed as uint8 2D array)
    {
        ScopedDevice guard(prefill_device);

        std::vector<CUtensorMap> tma_descs(num_layers);
        std::vector<CUtensorMap> peer_staging_tma_descs(num_layers);
        std::vector<CUtensorMap> tma_page_descs(num_layers);
        std::vector<CUtensorMap> peer_staging_tma_page_descs(num_layers);
        for (int layer = 0; layer < num_layers; ++layer) {
            const auto& pool = kv_cache_pools[layer];
            const int rows_per_page = rows_per_page_host[layer];
            const int page_bytes = page_bytes_host[layer];
            const int64_t total_pool_bytes = pool.numel() * pool.element_size();
            const uint64_t total_rows =
                static_cast<uint64_t>(total_pool_bytes) / TILE_C;
            tma_descs[layer] = create_tma_descriptor(pool.data_ptr(), total_rows);
            const uint64_t staging_rows =
                (static_cast<uint64_t>(max_miss_pages) * page_bytes) / TILE_C;
            peer_staging_tma_descs[layer] = create_tma_descriptor(
                reinterpret_cast<void*>(ipc_staging_ptr), staging_rows);
            if (g_worker.peer_store_mode == PeerStoreMode::TmaPageStore) {
                TORCH_CHECK(rows_per_page <= MAX_TMA_BOX_ROWS,
                            "tma_page peer-store mode cannot encode full-page "
                            "TMA descriptors with rows_per_page=", rows_per_page,
                            " at layer=", layer,
                            "; use LSERVE_TMA_FETCH_PEER_STORE_MODE=tma");
                tma_page_descs[layer] = create_tma_descriptor(
                    pool.data_ptr(), total_rows,
                    static_cast<uint32_t>(rows_per_page));
                peer_staging_tma_page_descs[layer] = create_tma_descriptor(
                    reinterpret_cast<void*>(ipc_staging_ptr), staging_rows,
                    static_cast<uint32_t>(rows_per_page));
            } else {
                // Unused in tiled/thread modes; keep valid placeholders.
                tma_page_descs[layer] = tma_descs[layer];
                peer_staging_tma_page_descs[layer] = peer_staging_tma_descs[layer];
            }
        }
        CHECK_CUDA(cudaMalloc(&g_worker.d_tma_descs,
                              num_layers * sizeof(CUtensorMap)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_tma_descs, tma_descs.data(),
                              num_layers * sizeof(CUtensorMap),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&g_worker.d_peer_staging_tma_descs,
                              num_layers * sizeof(CUtensorMap)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_peer_staging_tma_descs,
                              peer_staging_tma_descs.data(),
                              num_layers * sizeof(CUtensorMap),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&g_worker.d_tma_page_descs,
                              num_layers * sizeof(CUtensorMap)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_tma_page_descs, tma_page_descs.data(),
                              num_layers * sizeof(CUtensorMap),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&g_worker.d_peer_staging_tma_page_descs,
                              num_layers * sizeof(CUtensorMap)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_peer_staging_tma_page_descs,
                              peer_staging_tma_page_descs.data(),
                              num_layers * sizeof(CUtensorMap),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaGetLastError());
    }

    // Launch persistent kernel in the main CUDA context on a dedicated stream.
    // Keeping it in-context avoids driver context time-slicing with PyTorch
    // inference kernels; Python-side synchronization must avoid device-wide
    // sync while this infinite-loop service kernel is resident.
    {
        ScopedDevice guard(prefill_device);

        create_lserve_pk_stream(&g_worker.persistent_stream);

        int max_smem = 0;
        CHECK_CUDA(cudaDeviceGetAttribute(
            &max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, prefill_device));
        int launch_smem = std::min(98304, max_smem);
        if (g_worker.peer_store_mode == PeerStoreMode::TmaPageStore) {
            TORCH_CHECK(max_page_bytes <= max_smem,
                        "tma_page peer-store mode requires page bytes <= max dynamic shared memory, got page_size_bytes=",
                        max_page_bytes, ", max_smem=", max_smem);
            launch_smem = max_page_bytes;
        }
        if (launch_smem > 0) {
            CHECK_CUDA(cudaFuncSetAttribute(
                prefill_persistent_gather_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                launch_smem));
        }

        dim3 grid(num_sms);
        dim3 block(block_threads);

        prefill_persistent_gather_kernel<<<grid, block, launch_smem,
                                           g_worker.persistent_stream>>>(
            g_worker.d_tma_descs,
            g_worker.d_peer_staging_tma_descs,
            g_worker.d_tma_page_descs,
            g_worker.d_peer_staging_tma_page_descs,
            g_worker.d_rows_per_page,
            g_worker.d_page_bytes,
            g_worker.num_layers,
            g_worker.d_staging,
            g_worker.d_request_buf,
            g_worker.d_request_signal,
            g_worker.d_completion_signal,
            g_worker.d_stop_flag,
            reinterpret_cast<const int32_t*>(block_table.data_ptr()),
            g_worker.d_req_block_table,
            g_worker.d_slot_epoch,
            g_worker.d_layer_to_group,
            g_worker.max_pages_per_request,
            g_worker.num_layer_to_group,
            g_worker.num_block_table_groups,
            static_cast<int32_t>(g_worker.peer_store_mode),
            g_worker.d_prefill_timing,
            64,    // min_sleep ns
            8192   // max_sleep ns
        );
        CHECK_CUDA(cudaGetLastError());
    }

    // Keep tensors alive for lifetime of worker
    g_worker.live_kv_pools = std::move(kv_cache_pools);
    g_worker.ipc_mode = true;
    g_worker.initialized = true;

    printf("[LServe PK] Persistent kernel launched on prefill GPU %d "
           "(%d SMs, %d threads/block)\n"
           "  staging_ptr=0x%lx, completion_ptr=0x%lx\n"
           "  signal_in_ptr=0x%lx, request_buf_ptr=0x%lx\n"
           "  max_page_bytes=%d, layers=%d, max_pages=%d\n",
           prefill_device, num_sms, block_threads,
           (unsigned long)ipc_staging_ptr,
           (unsigned long)ipc_completion_ptr,
           (unsigned long)local_signal_in_ptr,
           (unsigned long)local_request_buffer_ptr,
           max_page_bytes, g_worker.num_layers, g_worker.max_pages_per_request);
}

// ---------------------------------------------------------------------------
// init_prefill_worker_ipc_raw
//
// MPS-worker initialization. The worker process opens CUDA IPC segment handles
// itself and passes per-layer raw KV view pointers here. No torch::Tensor from
// the prefill process is valid in this process.
// ---------------------------------------------------------------------------

void init_prefill_worker_ipc_raw(
    std::vector<int64_t> kv_cache_ptrs,
    std::vector<int64_t> kv_cache_bytes,
    std::vector<int32_t> page_bytes_per_layer,
    int prefill_device,
    int decode_device,
    int max_pages_per_request,
    int64_t ipc_staging_ptr,
    int64_t ipc_completion_ptr,
    int64_t local_signal_in_ptr,
    int64_t local_request_buffer_ptr,
    int max_miss_pages,
    std::vector<int32_t> layer_to_group,
    int num_sms,
    int block_threads)
{
    TORCH_CHECK(!g_worker.initialized, "Prefill TMA worker already initialized");
    TORCH_CHECK(!kv_cache_ptrs.empty(), "kv_cache_ptrs must be non-empty");
    TORCH_CHECK(kv_cache_ptrs.size() == kv_cache_bytes.size(),
                "kv_cache_ptrs and kv_cache_bytes must have the same length");
    TORCH_CHECK(kv_cache_ptrs.size() == page_bytes_per_layer.size(),
                "kv_cache_ptrs and page_bytes_per_layer must have the same length");
    TORCH_CHECK(!layer_to_group.empty(), "layer_to_group must be non-empty");
    TORCH_CHECK(layer_to_group.size() == kv_cache_ptrs.size(),
                "layer_to_group must match kv_cache_ptrs length");
    TORCH_CHECK(prefill_device >= 0, "prefill_device must be non-negative");
    TORCH_CHECK(max_pages_per_request > 0,
                "max_pages_per_request must be positive");
    TORCH_CHECK(max_miss_pages > 0, "max_miss_pages must be positive");
    TORCH_CHECK(ipc_staging_ptr != 0, "IPC staging pointer must be non-zero");
    TORCH_CHECK(ipc_completion_ptr != 0,
                "IPC completion pointer must be non-zero");
    TORCH_CHECK(local_signal_in_ptr != 0,
                "Local signal_in pointer must be non-zero");
    TORCH_CHECK(local_request_buffer_ptr != 0,
                "Local request_buffer pointer must be non-zero");

    const int num_layers = static_cast<int>(kv_cache_ptrs.size());
    int max_page_bytes = 0;
    std::vector<int32_t> rows_per_page_host(num_layers, 0);
    for (int layer = 0; layer < num_layers; ++layer) {
        const int64_t ptr = kv_cache_ptrs[layer];
        const int64_t total_pool_bytes = kv_cache_bytes[layer];
        const int page_bytes = page_bytes_per_layer[layer];
        TORCH_CHECK(ptr != 0, "kv_cache_ptrs entries must be non-zero");
        TORCH_CHECK(total_pool_bytes > 0,
                    "kv_cache_bytes entries must be positive");
        TORCH_CHECK(page_bytes > 0,
                    "page_bytes_per_layer entries must be positive");
        TORCH_CHECK(total_pool_bytes % TILE_C == 0,
                    "KV pool bytes must be divisible by TILE_C=", TILE_C,
                    ", got bytes=", total_pool_bytes, " at layer=", layer);
        TORCH_CHECK(page_bytes % TILE_C == 0,
                    "page bytes must be divisible by TILE_C=", TILE_C,
                    ", got page_bytes=", page_bytes, " at layer=", layer);
        const int rows_per_page = page_bytes / TILE_C;
        TORCH_CHECK(rows_per_page % TILE_R == 0,
                    "rows_per_page must be divisible by TILE_R=", TILE_R,
                    " at layer=", layer);
        rows_per_page_host[layer] = rows_per_page;
        max_page_bytes = std::max(max_page_bytes, page_bytes);
    }

    {
        ScopedDevice guard(prefill_device);
        if (decode_device >= 0 && decode_device != prefill_device) {
            int can_access = 0;
            CHECK_CUDA(cudaDeviceCanAccessPeer(
                &can_access, prefill_device, decode_device));
            TORCH_CHECK(can_access != 0,
                        "MPS worker cannot access decode device ",
                        decode_device, " from prefill device ", prefill_device);
            cudaError_t err = cudaDeviceEnablePeerAccess(decode_device, 0);
            if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                CHECK_CUDA(err);
            }
            cudaGetLastError();
        }
    }

    g_worker.prefill_device = prefill_device;
    g_worker.decode_device = -1;
    g_worker.page_elems = max_page_bytes;
    g_worker.rows_per_page = max_page_bytes / TILE_C;
    g_worker.max_pages_per_request = max_pages_per_request;
    g_worker.num_layers = num_layers;
    g_worker.num_layer_to_group = static_cast<int>(layer_to_group.size());
    g_worker.num_block_table_groups = MAX_KV_GROUPS;
    g_worker.peer_store_mode = get_peer_store_mode();
    g_worker.d_request_signal = reinterpret_cast<int32_t*>(local_signal_in_ptr);
    g_worker.d_request_buf =
        reinterpret_cast<BatchFetchRequest*>(local_request_buffer_ptr);
    g_worker.d_staging = reinterpret_cast<uint8_t*>(ipc_staging_ptr);
    g_worker.d_completion_signal =
        reinterpret_cast<int32_t*>(ipc_completion_ptr);

    {
        ScopedDevice guard(prefill_device);
        CHECK_CUDA(cudaMalloc(&g_worker.d_stop_flag, sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(g_worker.d_stop_flag, 0, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&g_worker.d_prefill_timing,
                              sizeof(PrefillGatherTiming)));
        CHECK_CUDA(cudaMemset(g_worker.d_prefill_timing, 0,
                              sizeof(PrefillGatherTiming)));
        const size_t req_table_bytes =
            static_cast<size_t>(MAX_KV_GROUPS) * MAX_PK_SLOTS *
            MAX_LOGICAL_PAGES_PER_REQUEST * sizeof(int32_t);
        CHECK_CUDA(cudaMalloc(&g_worker.d_req_block_table, req_table_bytes));
        CHECK_CUDA(cudaMemset(g_worker.d_req_block_table, 0xFF,
                              req_table_bytes));
        CHECK_CUDA(cudaMalloc(&g_worker.d_slot_epoch,
                              MAX_PK_SLOTS * sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(g_worker.d_slot_epoch, 0,
                              MAX_PK_SLOTS * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&g_worker.d_layer_to_group,
                              layer_to_group.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_layer_to_group,
                              layer_to_group.data(),
                              layer_to_group.size() * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&g_worker.d_rows_per_page,
                              num_layers * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_rows_per_page,
                              rows_per_page_host.data(),
                              num_layers * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&g_worker.d_page_bytes,
                              num_layers * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_page_bytes,
                              page_bytes_per_layer.data(),
                              num_layers * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
    }

    g_worker.d_total_miss_count = nullptr;
    g_worker.d_blocks_done_counter = nullptr;
    g_worker.d_status = nullptr;
    g_worker.d_dedup_bitmap = nullptr;
    g_worker.d_page_to_staging_map = nullptr;

    {
        ScopedDevice guard(prefill_device);
        std::vector<CUtensorMap> tma_descs(num_layers);
        std::vector<CUtensorMap> peer_staging_tma_descs(num_layers);
        std::vector<CUtensorMap> tma_page_descs(num_layers);
        std::vector<CUtensorMap> peer_staging_tma_page_descs(num_layers);
        for (int layer = 0; layer < num_layers; ++layer) {
            const int rows_per_page = rows_per_page_host[layer];
            const int page_bytes = page_bytes_per_layer[layer];
            const int64_t total_pool_bytes = kv_cache_bytes[layer];
            const uint64_t total_rows =
                static_cast<uint64_t>(total_pool_bytes) / TILE_C;
            void* kv_ptr = reinterpret_cast<void*>(kv_cache_ptrs[layer]);
            tma_descs[layer] = create_tma_descriptor(kv_ptr, total_rows);
            const uint64_t staging_rows =
                (static_cast<uint64_t>(max_miss_pages) * page_bytes) / TILE_C;
            peer_staging_tma_descs[layer] = create_tma_descriptor(
                reinterpret_cast<void*>(ipc_staging_ptr), staging_rows);
            if (g_worker.peer_store_mode == PeerStoreMode::TmaPageStore) {
                TORCH_CHECK(rows_per_page <= MAX_TMA_BOX_ROWS,
                            "tma_page peer-store mode cannot encode full-page "
                            "TMA descriptors with rows_per_page=", rows_per_page,
                            " at layer=", layer,
                            "; use LSERVE_TMA_FETCH_PEER_STORE_MODE=tma");
                tma_page_descs[layer] = create_tma_descriptor(
                    kv_ptr, total_rows, static_cast<uint32_t>(rows_per_page));
                peer_staging_tma_page_descs[layer] = create_tma_descriptor(
                    reinterpret_cast<void*>(ipc_staging_ptr), staging_rows,
                    static_cast<uint32_t>(rows_per_page));
            } else {
                tma_page_descs[layer] = tma_descs[layer];
                peer_staging_tma_page_descs[layer] =
                    peer_staging_tma_descs[layer];
            }
        }
        CHECK_CUDA(cudaMalloc(&g_worker.d_tma_descs,
                              num_layers * sizeof(CUtensorMap)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_tma_descs, tma_descs.data(),
                              num_layers * sizeof(CUtensorMap),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&g_worker.d_peer_staging_tma_descs,
                              num_layers * sizeof(CUtensorMap)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_peer_staging_tma_descs,
                              peer_staging_tma_descs.data(),
                              num_layers * sizeof(CUtensorMap),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&g_worker.d_tma_page_descs,
                              num_layers * sizeof(CUtensorMap)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_tma_page_descs, tma_page_descs.data(),
                              num_layers * sizeof(CUtensorMap),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&g_worker.d_peer_staging_tma_page_descs,
                              num_layers * sizeof(CUtensorMap)));
        CHECK_CUDA(cudaMemcpy(g_worker.d_peer_staging_tma_page_descs,
                              peer_staging_tma_page_descs.data(),
                              num_layers * sizeof(CUtensorMap),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaGetLastError());
    }

    {
        ScopedDevice guard(prefill_device);
        create_lserve_pk_stream(&g_worker.persistent_stream);

        int max_smem = 0;
        CHECK_CUDA(cudaDeviceGetAttribute(
            &max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
            prefill_device));
        int launch_smem = std::min(98304, max_smem);
        if (g_worker.peer_store_mode == PeerStoreMode::TmaPageStore) {
            TORCH_CHECK(max_page_bytes <= max_smem,
                        "tma_page peer-store mode requires page bytes <= max "
                        "dynamic shared memory, got page_size_bytes=",
                        max_page_bytes, ", max_smem=", max_smem);
            launch_smem = max_page_bytes;
        }
        if (launch_smem > 0) {
            CHECK_CUDA(cudaFuncSetAttribute(
                prefill_persistent_gather_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                launch_smem));
        }

        prefill_persistent_gather_kernel<<<dim3(num_sms), dim3(block_threads),
                                           launch_smem,
                                           g_worker.persistent_stream>>>(
            g_worker.d_tma_descs,
            g_worker.d_peer_staging_tma_descs,
            g_worker.d_tma_page_descs,
            g_worker.d_peer_staging_tma_page_descs,
            g_worker.d_rows_per_page,
            g_worker.d_page_bytes,
            g_worker.num_layers,
            g_worker.d_staging,
            g_worker.d_request_buf,
            g_worker.d_request_signal,
            g_worker.d_completion_signal,
            g_worker.d_stop_flag,
            nullptr,
            g_worker.d_req_block_table,
            g_worker.d_slot_epoch,
            g_worker.d_layer_to_group,
            g_worker.max_pages_per_request,
            g_worker.num_layer_to_group,
            g_worker.num_block_table_groups,
            static_cast<int32_t>(g_worker.peer_store_mode),
            g_worker.d_prefill_timing,
            64,
            8192);
        CHECK_CUDA(cudaGetLastError());
    }

    g_worker.ipc_mode = true;
    g_worker.initialized = true;

    printf("[LServe PK] Raw IPC persistent kernel launched on prefill GPU %d "
           "(%d SMs, %d threads/block, layers=%d, max_page_bytes=%d)\n",
           prefill_device, num_sms, block_threads, num_layers,
           max_page_bytes);
}

// ---------------------------------------------------------------------------
// init_decode_worker_ipc
//
// Called on the DECODE process. Sets up decode-side buffers for detect_misses
// and fire_and_wait. Uses IPC-mapped pointers for prefill-side buffers
// (signal_in + request_buffer).
// ---------------------------------------------------------------------------

void init_decode_worker_ipc(
    int64_t ipc_signal_in_ptr,         // IPC-mapped ptr to prefill's signal_in
    int64_t ipc_request_buffer_ptr,    // IPC-mapped ptr to prefill's request_buffer
    int64_t local_staging_ptr,         // local ptr to staging buffer
    int64_t local_completion_ptr,      // local ptr to completion signal
    int decode_device)
{
    // In IPC mode on decode, we don't launch a persistent kernel.
    // We just store pointers for use by detect_misses and fire_and_wait.
    // Re-use g_worker for simplicity (only one mode active at a time per process).

    TORCH_CHECK(!g_worker.initialized,
                "Worker already initialized (cannot be both prefill and decode)");

    g_worker.decode_device = decode_device;
    g_worker.prefill_device = -1;

    // Cross-process pointers (IPC-mapped)
    g_worker.d_request_signal = reinterpret_cast<int32_t*>(ipc_signal_in_ptr);
    g_worker.d_request_buf = reinterpret_cast<BatchFetchRequest*>(ipc_request_buffer_ptr);

    // Local pointers
    g_worker.d_staging = reinterpret_cast<uint8_t*>(local_staging_ptr);
    g_worker.d_completion_signal = reinterpret_cast<int32_t*>(local_completion_ptr);

    // Allocate decode-only buffers (miss count, status, bitmap, staging map)
    {
        ScopedDevice guard(decode_device);

        CHECK_CUDA(cudaMalloc(&g_worker.d_total_miss_count, sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(g_worker.d_total_miss_count, 0, sizeof(int32_t)));

        CHECK_CUDA(cudaMalloc(&g_worker.d_blocks_done_counter, sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(g_worker.d_blocks_done_counter, 0, sizeof(int32_t)));

        CHECK_CUDA(cudaMalloc(&g_worker.d_status, sizeof(FetchStatus)));
        CHECK_CUDA(cudaMemset(g_worker.d_status, 0, sizeof(FetchStatus)));

        const size_t bitmap_bytes = MAX_BATCH_SIZE * BITMAP_WORDS_PER_REQUEST * sizeof(uint32_t);
        CHECK_CUDA(cudaMalloc(&g_worker.d_dedup_bitmap, bitmap_bytes));
        CHECK_CUDA(cudaMemset(g_worker.d_dedup_bitmap, 0, bitmap_bytes));

        const size_t staging_map_bytes = MAX_BATCH_SIZE * MAX_LOGICAL_PAGES_PER_REQUEST * sizeof(int32_t);
        CHECK_CUDA(cudaMalloc(&g_worker.d_page_to_staging_map, staging_map_bytes));

        // stop_flag not needed on decode side
        g_worker.d_stop_flag = nullptr;
    }

    g_worker.ipc_mode = true;
    g_worker.initialized = true;

    printf("[LServe PK] Decode worker initialized on GPU %d\n"
           "  ipc_signal_in=0x%lx, ipc_request_buf=0x%lx\n"
           "  local_staging=0x%lx, local_completion=0x%lx\n",
           decode_device,
           (unsigned long)ipc_signal_in_ptr,
           (unsigned long)ipc_request_buffer_ptr,
           (unsigned long)local_staging_ptr,
           (unsigned long)local_completion_ptr);
}

int64_t get_request_buffer_bytes()
{
    return static_cast<int64_t>(sizeof(BatchFetchRequest));
}

void pk_install_request_slot(
    int pk_slot,
    int group_idx,
    int slot_epoch,
    torch::Tensor block_ids)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");
    TORCH_CHECK(g_worker.d_req_block_table != nullptr,
                "PK request block table is not allocated");
    TORCH_CHECK(g_worker.d_slot_epoch != nullptr,
                "PK slot epoch table is not allocated");
    TORCH_CHECK(0 <= pk_slot && pk_slot < MAX_PK_SLOTS,
                "pk_slot out of range");
    TORCH_CHECK(0 <= group_idx && group_idx < g_worker.num_block_table_groups,
                "group_idx out of range");
    TORCH_CHECK(slot_epoch > 0, "slot_epoch must be positive");
    TORCH_CHECK(block_ids.dim() == 1, "block_ids must be 1D");
    TORCH_CHECK(block_ids.numel() <= MAX_LOGICAL_PAGES_PER_REQUEST,
                "block_ids exceeds MAX_LOGICAL_PAGES_PER_REQUEST");

    auto ids = block_ids.to(torch::kInt32).contiguous();
    ScopedDevice guard(g_worker.prefill_device);
    const int64_t base =
        (static_cast<int64_t>(group_idx) * MAX_PK_SLOTS + pk_slot) *
        MAX_LOGICAL_PAGES_PER_REQUEST;
    int32_t* dst = g_worker.d_req_block_table + base;
    CHECK_CUDA(cudaMemset(dst, 0xFF,
                          MAX_LOGICAL_PAGES_PER_REQUEST * sizeof(int32_t)));
    if (ids.numel() > 0) {
        const cudaMemcpyKind kind = ids.is_cuda()
            ? cudaMemcpyDeviceToDevice
            : cudaMemcpyHostToDevice;
        CHECK_CUDA(cudaMemcpy(dst, ids.data_ptr<int32_t>(),
                              ids.numel() * sizeof(int32_t), kind));
    }
    CHECK_CUDA(cudaMemcpy(g_worker.d_slot_epoch + pk_slot, &slot_epoch,
                          sizeof(int32_t), cudaMemcpyHostToDevice));
}

// ---------------------------------------------------------------------------
// pybind11 module
// ---------------------------------------------------------------------------

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.doc() = "LServe TMA Fetch — GPU-native remote KV page fetch (sm_90)";

    m.def("init_prefill_worker", &init_prefill_worker,
          "Initialize and launch persistent TMA gather worker on prefill GPU",
          py::arg("kv_cache_pool"),
          py::arg("block_table"),
          py::arg("decode_device"),
          py::arg("decode_staging"),
          py::arg("num_sms") = PERSISTENT_NUM_SMS,
          py::arg("block_threads") = PERSISTENT_BLOCK_THREADS);

    m.def("shutdown_worker", &shutdown_worker,
          "Stop persistent kernel and free resources");

    m.def("get_signal_addresses", &get_signal_addresses,
          "Return (request_signal, completion_signal, request_buf, "
          "staging, total_miss_count, status) raw device pointers");

    m.def("lru_abi_version", &lru_abi_version,
          "Return decode-side C++ LRU manager ABI version.");

    m.def("lru_get_block_rows_for_layer_cpu",
          &lru_get_block_rows_for_layer_cpu,
          "Overlay one layer/group of decode-side LRU block rows on CPU.",
          py::arg("request_ids"),
          py::arg("layer_name"),
          py::arg("group_idx"),
          py::arg("base_rows"),
          py::arg("row_lengths"),
          py::arg("prompt_lens"),
          py::arg("access_steps"),
          py::arg("tokens_per_block"),
          py::arg("local_page_budget"));

    m.def("lru_plan_installs_from_compact_cpu",
          &lru_plan_installs_from_compact_cpu,
          "Plan decode-side LRU installs from compact PK/TMA inputs on CPU.",
          py::arg("request_ids"),
          py::arg("layer_name"),
          py::arg("group_idx"),
          py::arg("row_request_indices"),
          py::arg("context_lens"),
          py::arg("remote_page_ids"),
          py::arg("remote_page_table"),
          py::arg("remote_page_counts"),
          py::arg("local_page_ids"),
          py::arg("local_page_counts"),
          py::arg("fallback_access_step"),
          py::arg("include_details"));

    m.def("pack_lru_plan_inputs",
          &pack_lru_plan_inputs,
          "Gather the 6 compact LRU-plan inputs into one packed int64 CPU "
          "tensor with a single D2H (for the process-mode install worker).",
          py::arg("context_lens"),
          py::arg("remote_page_counts"),
          py::arg("local_page_counts"),
          py::arg("remote_page_ids"),
          py::arg("remote_page_table"),
          py::arg("local_page_ids"),
          py::arg("num_rows"));

    m.def("snapshot_and_pack_lru_inputs",
          &snapshot_and_pack_lru_inputs,
          "Do the staging->snapshot D2D copy and the compact-input pack in one "
          "C++ call; returns the packed int64 CPU tensor.",
          py::arg("staging_ptr"),
          py::arg("snap_ptr"),
          py::arg("snap_nbytes"),
          py::arg("context_lens"),
          py::arg("remote_page_counts"),
          py::arg("local_page_counts"),
          py::arg("remote_page_ids"),
          py::arg("remote_page_table"),
          py::arg("local_page_ids"),
          py::arg("num_rows"));

    m.def("snapshot_and_pack_lru_inputs_gpu",
          &snapshot_and_pack_lru_inputs_gpu,
          "Like snapshot_and_pack_lru_inputs but returns the packed int64 tensor "
          "on GPU with no D2H/sync (caller does the async device->pinned copy).",
          py::arg("staging_ptr"),
          py::arg("snap_ptr"),
          py::arg("snap_nbytes"),
          py::arg("context_lens"),
          py::arg("remote_page_counts"),
          py::arg("local_page_counts"),
          py::arg("remote_page_ids"),
          py::arg("remote_page_table"),
          py::arg("local_page_ids"),
          py::arg("num_rows"));

    m.def("lru_plan_installs_from_compact_gpu_inputs",
          &lru_plan_installs_from_compact_gpu_inputs,
          "Pack compact GPU LRU inputs, copy once to host, and plan installs.",
          py::arg("request_ids"),
          py::arg("layer_name"),
          py::arg("group_idx"),
          py::arg("row_request_indices"),
          py::arg("context_lens"),
          py::arg("remote_page_ids"),
          py::arg("remote_page_table"),
          py::arg("remote_page_counts"),
          py::arg("local_page_ids"),
          py::arg("local_page_counts"),
          py::arg("fallback_access_step"),
          py::arg("include_details"));

    m.def("lru_commit_installs_cpu",
          &lru_commit_installs_cpu,
          "Commit successful request slices from a C++ LRU install plan.",
          py::arg("request_ids"),
          py::arg("layer_name"),
          py::arg("group_idx"),
          py::arg("request_indices"),
          py::arg("request_offsets"),
          py::arg("logical_page_ids"),
          py::arg("target_block_ids"),
          py::arg("victim_page_ids"),
          py::arg("access_steps"),
          py::arg("request_success_mask"));

    m.def("run_lru_install_fused",
          &run_lru_install_fused,
          "Fused GIL-free LRU install (plan+staging->KV copy+commit) for the "
          "background thread path. Returns a small int summary dict.",
          py::arg("request_ids"),
          py::arg("layer_name"),
          py::arg("group_idx"),
          py::arg("row_request_indices"),
          py::arg("context_lens"),
          py::arg("remote_page_ids"),
          py::arg("remote_page_table"),
          py::arg("remote_page_counts"),
          py::arg("local_page_ids"),
          py::arg("local_page_counts"),
          py::arg("fallback_access_step"),
          py::arg("staging_base_ptr"),
          py::arg("base_k_ptr"),
          py::arg("page_stride"));

    m.def("build_selector_stats_table_fused",
          &build_selector_stats_table_fused,
          "Fused selector-stats pointer table: computes max_logical_pages and the "
          "validity/pointer table in one kernel (replaces the aten arithmetic + "
          "D2H sync + separate pointer-table launch).",
          py::arg("context_lens"),
          py::arg("stats_base_ptrs"),
          py::arg("stats_pages"),
          py::arg("valid_req_rows"),
          py::arg("tokens_per_block"),
          py::arg("num_table_pages"),
          py::arg("stats_bytes"));

    m.def("build_selector_stats_table_from_reqs",
          &build_selector_stats_table_from_reqs,
          "Fused selector-stats pointer table that also gathers per-row "
          "base_ptr/pages from request-indexed sidecar arrays and builds the "
          "valid mask in C++ (no per-row Python loop, no 3x torch.tensor H2D).",
          py::arg("context_lens"),
          py::arg("row_request_indices"),
          py::arg("req_base_ptrs"),
          py::arg("req_pages"),
          py::arg("tokens_per_block"),
          py::arg("num_table_pages"),
          py::arg("stats_bytes"));

    m.def("lru_clear_cpu", &lru_clear_cpu,
          "Clear C++ decode-side LRU state for one request or all requests.",
          py::arg("request_id") = py::none());

    m.def("launch_split_selected_pages_by_residency",
          &launch_split_selected_pages_by_residency,
          "Split selected pages into local-only and remote-only page tensors.",
          py::arg("block_tables"),
          py::arg("selected_pages"));

    m.def("launch_detect_misses", &launch_detect_misses,
          "Launch detect_misses_kernel on current stream",
          py::arg("block_tables"),
          py::arg("selected_pages"),
          py::arg("context_lens"),
          py::arg("row_to_request"),
          py::arg("row_to_slot"),
          py::arg("row_to_slot_epoch"),
          py::arg("num_requests"),
          py::arg("tokens_per_block"),
          py::arg("request_tag"),
          py::arg("layer_idx"));

    m.def("launch_fire_and_wait", &launch_fire_and_wait,
          "Signal prefill + poll completion (blocks decode stream)",
          py::arg("request_tag"),
          py::arg("timeout_iters") = DEFAULT_TIMEOUT_ITERS);

    m.def("launch_build_remote_page_table", &launch_build_remote_page_table,
          "Build compact per-row remote page table for Phase 4 remote attention. "
          "Returns (remote_page_table[num_rows, budget], remote_page_counts[num_rows]).",
          py::arg("block_tables"),
          py::arg("selected_pages"),
          py::arg("context_lens"),
          py::arg("row_to_request"),
          py::arg("tokens_per_block"));

    m.def("launch_build_remote_page_table_with_lru_inputs",
          &launch_build_remote_page_table_with_lru_inputs,
          "Build remote staging tables plus compact LRU install inputs. "
          "Returns (remote_page_table, remote_page_counts, remote_page_ids, "
          "local_page_ids, local_page_counts).",
          py::arg("block_tables"),
          py::arg("selected_pages"),
          py::arg("context_lens"),
          py::arg("row_to_request"),
          py::arg("tokens_per_block"));

    m.def("pk_fetch_detect_and_build", &pk_fetch_detect_and_build,
          "Fused hot path: detect_misses + fire_and_wait + single status D2H + "
          "build_remote_page_table_with_lru_inputs. Returns (error_code, "
          "last_completed_tag, miss_count, remote_page_table, remote_page_counts, "
          "remote_page_ids, local_page_ids, local_page_counts). Tables are empty "
          "when error_code!=0 or miss_count==0.",
          py::arg("block_tables"),
          py::arg("selected_pages"),
          py::arg("context_lens"),
          py::arg("row_to_request"),
          py::arg("row_to_slot"),
          py::arg("row_to_slot_epoch"),
          py::arg("num_requests"),
          py::arg("tokens_per_block"),
          py::arg("request_tag"),
          py::arg("layer_idx"),
          py::arg("timeout_iters") = DEFAULT_TIMEOUT_ITERS);

    m.def("pk_fetch_mega", &pk_fetch_mega,
          "Cooperative grid-stride mega-kernel variant of pk_fetch_detect_and_build: "
          "reset + detect + fire_and_wait + build in ONE cudaLaunchCooperativeKernel "
          "(collapses ~9 host launches into 1). Same args/return. Falls back to "
          "pk_fetch_detect_and_build when cooperative launch is unsupported / fails.",
          py::arg("block_tables"),
          py::arg("selected_pages"),
          py::arg("context_lens"),
          py::arg("row_to_request"),
          py::arg("row_to_slot"),
          py::arg("row_to_slot_epoch"),
          py::arg("num_requests"),
          py::arg("tokens_per_block"),
          py::arg("request_tag"),
          py::arg("layer_idx"),
          py::arg("timeout_iters") = DEFAULT_TIMEOUT_ITERS);

    m.def("pk_fetch_kick", &pk_fetch_kick,
          "OVERLAP path part 1: reset + detect + fire (signal prefill only, no "
          "wait). Returns immediately so decode can run local attention while "
          "prefill gathers. No return value.",
          py::arg("block_tables"),
          py::arg("selected_pages"),
          py::arg("context_lens"),
          py::arg("row_to_request"),
          py::arg("row_to_slot"),
          py::arg("row_to_slot_epoch"),
          py::arg("num_requests"),
          py::arg("tokens_per_block"),
          py::arg("request_tag"),
          py::arg("layer_idx"));

    m.def("pk_fetch_wait_and_build", &pk_fetch_wait_and_build,
          "OVERLAP path part 2: wait (poll completion) + status D2H + build. Call "
          "AFTER local attention. Returns (error_code, last_completed_tag, "
          "miss_count, remote_page_table, remote_page_counts, remote_page_ids, "
          "local_page_ids, local_page_counts); tables empty on error/miss==0.",
          py::arg("block_tables"),
          py::arg("selected_pages"),
          py::arg("context_lens"),
          py::arg("row_to_request"),
          py::arg("tokens_per_block"),
          py::arg("request_tag"),
          py::arg("timeout_iters") = DEFAULT_TIMEOUT_ITERS);

    m.def("pk_fetch_wait_and_build_nosync", &pk_fetch_wait_and_build_nosync,
          "NOSYNC variant of pk_fetch_wait_and_build: enqueue wait kernel + build "
          "tables, NO status D2H (no host block on the fetch). Returns the 5 table "
          "tensors only. Correctness relies on stream ordering; caller runs the "
          "remote path unconditionally.",
          py::arg("block_tables"),
          py::arg("selected_pages"),
          py::arg("context_lens"),
          py::arg("row_to_request"),
          py::arg("tokens_per_block"),
          py::arg("request_tag"),
          py::arg("timeout_iters") = DEFAULT_TIMEOUT_ITERS);

    m.def("launch_build_remote_page_table_for_heads",
          &launch_build_remote_page_table_for_heads,
          "Build compact per-row-head remote staging-index table for split attention.",
          py::arg("block_tables"),
          py::arg("selected_pages"),
          py::arg("context_lens"),
          py::arg("row_to_request"),
          py::arg("tokens_per_block"));

    m.def("launch_build_remote_pointer_table", &launch_build_remote_pointer_table,
          "Build a 3D int64 pointer table containing only fetched remote pages.",
          py::arg("block_tables"),
          py::arg("row_to_request"),
          py::arg("staging_base_ptr"),
          py::arg("staging_page_stride"),
          py::arg("v_offset_in_staging"));

    m.def("launch_gather_staging_pages", &launch_gather_staging_pages,
          "Gather raw pages from the decode staging pointer into a compact tensor.",
          py::arg("staging_indices"),
          py::arg("staging_base_ptr"),
          py::arg("page_stride"));

    m.def("copy_staging_pages_to_blocks", &copy_staging_pages_to_blocks,
          "Scatter-copy PK/TMA staging pages into decode KV cache blocks in a "
          "single kernel launch (replaces the per-page cudaMemcpyAsync loop).",
          py::arg("target_block_ids"),
          py::arg("staging_indices"),
          py::arg("staging_base_ptr"),
          py::arg("base_k_ptr"),
          py::arg("page_stride"));

    m.def("copy_staging_pages_to_blocks_from_tensor",
          &copy_staging_pages_to_blocks_from_tensor,
          "Install staging pages from CPU int64 index tensors: C++-side H2D "
          "(persistent pinned/device scratch) + one scatter-kernel launch.",
          py::arg("target_block_ids"),
          py::arg("staging_indices"),
          py::arg("staging_base_ptr"),
          py::arg("base_k_ptr"),
          py::arg("page_stride"));

    m.def("copy_staging_pages_to_blocks_from_lists",
          &copy_staging_pages_to_blocks_from_lists,
          "Install staging pages from Python int lists: C++-side H2D "
          "(persistent pinned/device scratch) + one scatter-kernel launch.",
          py::arg("target_block_ids"),
          py::arg("staging_indices"),
          py::arg("staging_base_ptr"),
          py::arg("base_k_ptr"),
          py::arg("page_stride"));

    m.def("launch_build_pointer_table", &launch_build_pointer_table,
          "Build [num_rows, 2, max_pages] int64 pointer table for attention",
          py::arg("block_tables"),
          py::arg("miss_index_table"),
          py::arg("local_base_k_ptr"),
          py::arg("local_base_v_ptr"),
          py::arg("stride_k"),
          py::arg("stride_v"),
          py::arg("staging_base_ptr"),
          py::arg("staging_page_stride"),
          py::arg("v_offset_in_staging"));

    m.def("get_fetch_status", &get_fetch_status,
          "Read (error_code, last_completed_tag) from device");

    m.def("get_fire_and_wait_timing", &get_fire_and_wait_timing,
          "Read fire_and_wait_kernel timing counters from device");

    m.def("get_prefill_gather_timing", &get_prefill_gather_timing,
          "Read prefill_persistent_gather_kernel timing counters from device");

    m.def("get_total_miss_count", &get_total_miss_count,
          "Read total miss count (synchronous, diagnostic)");

    m.def("is_initialized", &is_initialized,
          "Return whether persistent worker is active");

    m.def("get_pointer_range", &get_pointer_range,
          "Return (allocation_range_start, allocation_range_size) for a CUDA pointer",
          py::arg("ptr"));

    m.def("init_prefill_worker_ipc", &init_prefill_worker_ipc,
          "Initialize persistent kernel on prefill using IPC-mapped pointers",
          py::arg("kv_cache_pools"),
          py::arg("page_bytes_per_layer"),
          py::arg("block_table"),
          py::arg("ipc_staging_ptr"),
          py::arg("ipc_completion_ptr"),
          py::arg("local_signal_in_ptr"),
          py::arg("local_request_buffer_ptr"),
          py::arg("max_miss_pages"),
          py::arg("layer_to_group"),
          py::arg("num_sms") = PERSISTENT_NUM_SMS,
          py::arg("block_threads") = PERSISTENT_BLOCK_THREADS);

    m.def("init_prefill_worker_ipc_raw", &init_prefill_worker_ipc_raw,
          "Initialize persistent kernel from raw IPC-opened pointers for an MPS worker",
          py::arg("kv_cache_ptrs"),
          py::arg("kv_cache_bytes"),
          py::arg("page_bytes_per_layer"),
          py::arg("prefill_device"),
          py::arg("decode_device"),
          py::arg("max_pages_per_request"),
          py::arg("ipc_staging_ptr"),
          py::arg("ipc_completion_ptr"),
          py::arg("local_signal_in_ptr"),
          py::arg("local_request_buffer_ptr"),
          py::arg("max_miss_pages"),
          py::arg("layer_to_group"),
          py::arg("num_sms") = PERSISTENT_NUM_SMS,
          py::arg("block_threads") = PERSISTENT_BLOCK_THREADS);

    m.def("init_dummy_resident_worker", &init_dummy_resident_worker,
          "Initialize a dummy resident kernel for serving interference diagnostics",
          py::arg("prefill_device"),
          py::arg("num_blocks"),
          py::arg("block_threads"),
          py::arg("smem_bytes"),
          py::arg("spin_iters"),
          py::arg("sleep_ns"),
          py::arg("mode"));

    m.def("init_decode_worker_ipc", &init_decode_worker_ipc,
          "Initialize decode-side worker with IPC-mapped pointers to prefill",
          py::arg("ipc_signal_in_ptr"),
          py::arg("ipc_request_buffer_ptr"),
          py::arg("local_staging_ptr"),
          py::arg("local_completion_ptr"),
          py::arg("decode_device"));

    m.def("get_request_buffer_bytes", &get_request_buffer_bytes,
          "Return sizeof(BatchFetchRequest) for Python IPC allocation");

    m.def("pk_install_request_slot", &pk_install_request_slot,
          "Install one request/group physical block table into a PK slot",
          py::arg("pk_slot"),
          py::arg("group_idx"),
          py::arg("slot_epoch"),
          py::arg("block_ids"));
}
