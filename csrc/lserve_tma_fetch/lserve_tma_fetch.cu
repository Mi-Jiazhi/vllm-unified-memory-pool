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
#include <torch/extension.h>
#include <pybind11/stl.h>

#include <ATen/cuda/CUDAContext.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

    struct RequestAgg {
        bool active = false;
        int64_t access_step = 0;
        std::unordered_set<int64_t> selected;
        std::unordered_map<int64_t, int64_t> staging_by_page;
    };

    std::vector<RequestAgg> aggs(request_ids.size());
    const int64_t* row_req_ptr = row_request_indices.data_ptr<int64_t>();
    const int64_t* context_ptr = context_lens.data_ptr<int64_t>();
    const int64_t* remote_page_ptr = remote_page_ids.data_ptr<int64_t>();
    const int64_t* remote_table_ptr = remote_page_table.data_ptr<int64_t>();
    const int64_t* remote_count_ptr = remote_page_counts.data_ptr<int64_t>();
    const int64_t* local_page_ptr = local_page_ids.data_ptr<int64_t>();
    const int64_t* local_count_ptr = local_page_counts.data_ptr<int64_t>();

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
        py::gil_scoped_release release;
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

    py::dict result;
    result["request_indices"] = vector_i64_to_tensor(request_indices);
    result["request_offsets"] = vector_i64_to_tensor(request_offsets);
    result["access_steps"] = vector_i64_to_tensor(access_steps);
    result["selected_counts"] = vector_i64_to_tensor(selected_counts);
    result["remote_counts"] = vector_i64_to_tensor(remote_counts_out);
    result["fallback_counts"] = vector_i64_to_tensor(fallback_counts);
    result["no_plan_counts"] = vector_i64_to_tensor(no_plan_counts);
    result["logical_page_ids"] = vector_i64_to_tensor(logical_page_ids);
    result["target_block_ids"] = vector_i64_to_tensor(target_block_ids);
    result["victim_page_ids"] = vector_i64_to_tensor(victim_page_ids);
    result["staging_indices"] = vector_i64_to_tensor(staging_indices);
    result["selected_offsets"] = vector_i64_to_tensor(selected_offsets);
    result["selected_page_ids"] = vector_i64_to_tensor(selected_detail);
    result["miss_offsets"] = vector_i64_to_tensor(miss_offsets);
    result["miss_page_ids"] = vector_i64_to_tensor(miss_detail);
    result["fallback_offsets"] = vector_i64_to_tensor(fallback_offsets);
    result["fallback_page_ids"] = vector_i64_to_tensor(fallback_detail);
    return result;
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

    const int64_t* req_ptr = request_indices.data_ptr<int64_t>();
    const int64_t* offsets_ptr = request_offsets.data_ptr<int64_t>();
    const int64_t* logical_ptr = logical_page_ids.data_ptr<int64_t>();
    const int64_t* target_ptr = target_block_ids.data_ptr<int64_t>();
    const int64_t* victim_ptr = victim_page_ids.data_ptr<int64_t>();
    const int64_t* access_ptr = access_steps.data_ptr<int64_t>();
    const int64_t* success_ptr = request_success_mask.data_ptr<int64_t>();

    py::gil_scoped_release release;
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

    const int ctx_len = context_lens[row_idx];
    const int max_pages = (ctx_len + tokens_per_block - 1) / tokens_per_block;
    const int req_idx = row_to_request[row_idx];
    if (req_idx < 0 || req_idx >= num_requests || req_idx >= MAX_BATCH_SIZE) {
        return;
    }

    const int32_t* row_selected = selected_pages + row_idx * budget;
    const int32_t* row_block_table = block_tables + req_idx * max_table_len;

    // Per-request bitmap base for dedup
    uint32_t* req_bitmap = dedup_bitmap + req_idx * BITMAP_WORDS_PER_REQUEST;
    // Per-request staging map base
    int32_t* req_staging_map = page_to_staging_map + req_idx * MAX_LOGICAL_PAGES_PER_REQUEST;

    // Each thread scans a stride of selected pages for this row
    for (int i = threadIdx.x; i < budget; i += blockDim.x) {
        int32_t page_id = row_selected[i];

        // Skip invalid/padding entries
        if (page_id < 0 || page_id >= max_pages) continue;

        // Bounds check for bitmap/map
        if (page_id >= MAX_LOGICAL_PAGES_PER_REQUEST) continue;

        int32_t block_id = row_block_table[page_id];

        if (block_id == REMOTE_BLOCK_ID) {
            // Dedup: atomicOr the bit for this (request, page_id)
            int word_idx = page_id / 32;
            int bit_idx = page_id % 32;
            uint32_t mask = 1u << bit_idx;
            uint32_t old = atomicOr(&req_bitmap[word_idx], mask);

            if ((old & mask) == 0) {
                // First time seeing this page for this request → record it
                int32_t slot = atomicAdd(total_miss_count, 1);
                if (slot < MAX_TOTAL_MISS_PAGES) {
                    request_buf->miss_page_ids[slot] = page_id;
                    request_buf->miss_req_ids[slot] = req_idx;
                    // Record staging index for this (request, page_id)
                    req_staging_map[page_id] = slot;
                }
            }
            // else: duplicate — staging index already written by first thread
        }
    }

    __syncthreads();

    // Last-block finalization: write header
    if (threadIdx.x == 0) {
        int32_t finished = atomicAdd(blocks_done_counter, 1);
        if (finished == gridDim.x - 1) {
            // All blocks done — write final header
            int32_t total = atomicAdd(total_miss_count, 0);
            request_buf->request_tag = request_tag;
            request_buf->layer_idx = layer_idx;
            request_buf->num_requests = num_requests;
            request_buf->total_miss_pages = min(total, MAX_TOTAL_MISS_PAGES);
            for (int i = 0; i < num_requests && i < MAX_BATCH_SIZE; ++i) {
                request_buf->row_to_slot[i] = row_to_slot[i];
                request_buf->row_to_slot_epoch[i] = row_to_slot_epoch[i];
            }
            __threadfence_system();  // ensure all writes visible to peer GPU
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

    const int req_idx = row_to_request[row_idx];
    if (req_idx < 0 || req_idx >= num_requests || req_idx >= MAX_BATCH_SIZE) {
        if (threadIdx.x == 0) {
            remote_page_counts[row_idx] = 0;
            local_page_counts[row_idx] = 0;
        }
        return;
    }

    const int ctx_len = context_lens[row_idx];
    const int max_pages = (ctx_len + tokens_per_block - 1) / tokens_per_block;
    const int32_t* row_selected = selected_pages + row_idx * budget;
    const int32_t* row_block_table = block_tables + req_idx * max_table_len;
    const int32_t* req_staging_map = page_to_staging_map + req_idx * MAX_LOGICAL_PAGES_PER_REQUEST;

    int32_t* remote_out_row = remote_page_table + row_idx * budget;
    int32_t* remote_page_row = remote_page_ids + row_idx * budget;
    int32_t* local_page_row = local_page_ids + row_idx * budget;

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
// fire_kernel / wait_kernel
//
// Split form of fire_and_wait_kernel. The fused version spin-polls on the
// caller's stream, so anything queued behind it cannot run concurrently with
// the transfer. Splitting lets the consumer submit `fire` on a side stream, run
// local attention on the main stream, and only then join via `wait`.
//
// Both write the same FetchStatus record so existing status/timing readers keep
// working: `fire` initializes it, `wait` fills the poll fields. Neither copies
// to host -- a synchronous read inside a layer would erase the overlap.
// ---------------------------------------------------------------------------

__global__ void fire_kernel(
    const int32_t* __restrict__ total_miss_count,
    int32_t* __restrict__ peer_request_signal,
    int32_t* __restrict__ local_completion_signal,
    FetchStatus* __restrict__ status,
    int32_t request_tag)
{
    if (threadIdx.x != 0) return;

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

    // Nothing to fetch: mark the tag completed so wait_kernel returns without
    // ever touching the peer signal.
    if (miss_count == 0) {
        status->last_completed_tag = request_tag;
        status->total_cycles = clock64() - t0;
        return;
    }

    if (miss_count > MAX_TOTAL_MISS_PAGES) {
        status->error_code = 2;  // overflow
        status->total_cycles = clock64() - t0;
        return;
    }

    const uint64_t t_before_fence = clock64();
    __threadfence_system();  // request_buf writes must be visible to the peer
    const uint64_t t_after_fence = clock64();
    status->fence_system_cycles = t_after_fence - t_before_fence;

    atomicExch(peer_request_signal, request_tag);
    status->signal_cycles = clock64() - t_after_fence;
    status->total_cycles = clock64() - t0;
}

__global__ void wait_kernel(
    int32_t* __restrict__ local_completion_signal,
    FetchStatus* __restrict__ status,
    int32_t request_tag,
    int32_t timeout_iters)
{
    if (threadIdx.x != 0) return;

    // fire_kernel already resolved the no-work and overflow cases.
    if (status->error_code != 0 || status->miss_count == 0) return;

    const int32_t loop_iters = timeout_iters > 0 ? timeout_iters : 0;
    const uint64_t t_poll_start = clock64();
    for (int i = 0; i < loop_iters; i++) {
        if (atomicAdd(local_completion_signal, 0) == request_tag) {
            const uint64_t t_poll_done = clock64();
            atomicExch(local_completion_signal, 0);
            __threadfence();
            status->poll_iters = i + 1;
            status->poll_cycles = t_poll_done - t_poll_start;
            status->completion_cycles = clock64() - t_poll_done;
            status->last_completed_tag = request_tag;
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
        status->completion_cycles = clock64() - t_poll_done;
        status->last_completed_tag = request_tag;
        return;
    }

    status->error_code = 1;  // timeout
    status->last_completed_tag = completed;
}

// ---------------------------------------------------------------------------
// Kernel 2: fire_and_wait_kernel
//
// 1 block, 32 threads. Only thread 0 does real work.
// Signals prefill persistent kernel and polls for completion.
// ---------------------------------------------------------------------------

__global__ void fire_and_wait_kernel(
    const int32_t* __restrict__ total_miss_count,   // device-local (from detect_misses)
    int32_t* __restrict__ peer_request_signal,      // on prefill GPU (peer-mapped)
    int32_t* __restrict__ local_completion_signal,  // on decode GPU (local)
    FetchStatus* __restrict__ status,
    int32_t request_tag,
    int32_t timeout_iters)
{
    if (threadIdx.x != 0) return;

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
// launch_fire_and_wait  (fused, kept for compatibility)
// launch_fire / launch_wait  (split, for overlapped fetch)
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

namespace {

// Resolve a caller-supplied raw stream handle. 0 means "current stream", which
// keeps the fused-path behaviour for callers that do not want a side stream.
cudaStream_t resolve_stream(int64_t stream_handle)
{
    if (stream_handle == 0) {
        return at::cuda::getCurrentCUDAStream();
    }
    return reinterpret_cast<cudaStream_t>(stream_handle);
}

}  // namespace

void launch_fire(int request_tag, int64_t stream_handle)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");

    fire_kernel<<<1, 32, 0, resolve_stream(stream_handle)>>>(
        g_worker.d_total_miss_count,
        g_worker.d_request_signal,
        g_worker.d_completion_signal,
        g_worker.d_status,
        request_tag
    );
    CHECK_CUDA(cudaGetLastError());
}

void launch_wait(int request_tag, int timeout_iters, int64_t stream_handle)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");

    wait_kernel<<<1, 32, 0, resolve_stream(stream_handle)>>>(
        g_worker.d_completion_signal,
        g_worker.d_status,
        request_tag,
        timeout_iters
    );
    CHECK_CUDA(cudaGetLastError());
}

// Copy the status record to a caller-owned pinned host buffer *asynchronously*.
// The overlapped path must never block inside a layer, so the caller records an
// event and inspects the buffer only after the event is observed complete
// (typically on the next step).
void copy_fetch_status_async(int64_t host_ptr, int64_t stream_handle)
{
    TORCH_CHECK(g_worker.initialized, "Worker not initialized");
    TORCH_CHECK(host_ptr != 0, "host_ptr must be non-zero");

    CHECK_CUDA(cudaMemcpyAsync(
        reinterpret_cast<void*>(host_ptr),
        g_worker.d_status,
        sizeof(FetchStatus),
        cudaMemcpyDeviceToHost,
        resolve_stream(stream_handle)));
}

int64_t fetch_status_bytes() { return static_cast<int64_t>(sizeof(FetchStatus)); }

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

    m.def("launch_fire", &launch_fire,
          "Signal prefill and return immediately. stream=0 uses the current "
          "stream; pass a side stream to overlap the transfer with compute.",
          py::arg("request_tag"),
          py::arg("stream") = 0);

    m.def("launch_wait", &launch_wait,
          "Poll for fetch completion on the given stream (0 = current).",
          py::arg("request_tag"),
          py::arg("timeout_iters") = DEFAULT_TIMEOUT_ITERS,
          py::arg("stream") = 0);

    m.def("copy_fetch_status_async", &copy_fetch_status_async,
          "Async D2H copy of the FetchStatus record into a pinned host buffer. "
          "Does not synchronize; the caller must gate reads on an event.",
          py::arg("host_ptr"),
          py::arg("stream") = 0);

    m.def("fetch_status_bytes", &fetch_status_bytes,
          "Return sizeof(FetchStatus) for pinned-buffer allocation");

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
