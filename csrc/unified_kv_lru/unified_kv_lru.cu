// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Host-side C++ implementation of the worker Unified KV admission hot path.
//
// Two pieces share this module:
//
// * group_pages_by_request: the per-layer GPU->host page grouping. The torch
//   reference pays two device-side sorts plus a handful of small tensor
//   dispatches and host synchronizations per call; here the raw page tensors
//   are copied into one pinned staging buffer with a single stream
//   synchronization and the dedup/sort runs on plain integers.
// * WorkerLru: the worker-local page-replacement state. The Python reference
//   keeps three parallel dicts per namespace and re-hashes a string-bearing
//   key on every method call; here each namespace is one
//   unordered_map<page, Entry{block, last_access, frequency}> behind a single
//   lookup.
//
// Both must be behaviorally identical to the Python reference in
// vllm/v1/unified_kv/worker_lru.py and worker_placement.py; the differential
// tests in tests/v1/unified_kv/test_worker_lru_cpp.py pin that down.

#include <torch/extension.h>

#include <pybind11/stl.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef USE_CUDA
  #include <c10/cuda/CUDAGuard.h>
  #include <c10/cuda/CUDAStream.h>
  #include <cuda_runtime_api.h>
#endif

namespace py = pybind11;

namespace {

constexpr int64_t kRemotePageBlockId = -1;

// ---------------------------------------------------------------------------
// group_pages_by_request
// ---------------------------------------------------------------------------

using PageLists = std::vector<std::vector<int32_t>>;

std::pair<PageLists, PageLists> group_pages_by_request(
    const at::Tensor& page_ids, const at::Tensor& remote_pages,
    const at::Tensor& token_to_req, const at::Tensor& is_valid,
    int64_t num_requests) {
  TORCH_CHECK(num_requests >= 0, "num_requests must be non-negative");
  at::Tensor pages = page_ids.reshape({-1}).to(at::kInt).contiguous();
  at::Tensor remote = remote_pages.reshape({-1}).to(at::kInt).contiguous();
  at::Tensor reqs = token_to_req.reshape({-1}).to(at::kInt).contiguous();
  at::Tensor valid = is_valid.reshape({-1}).to(at::kBool).contiguous();
  const int64_t num_tokens = reqs.numel();
  const int64_t total = pages.numel();
  TORCH_CHECK(remote.numel() == total,
              "page_ids and remote_pages must have the same element count");
  TORCH_CHECK(valid.numel() == num_tokens,
              "is_valid and token_to_req must have the same element count");
  TORCH_CHECK(num_tokens == 0 || total % num_tokens == 0,
              "page tensors must be a whole number of per-token rows");
  const int64_t width = num_tokens > 0 ? total / num_tokens : 0;

  at::Tensor host_pages;
  at::Tensor host_reqs;
  at::Tensor host_valid;
#ifdef USE_CUDA
  if (pages.is_cuda()) {
    // One pinned staging area, four async copies, one synchronization. The
    // copies are stream-ordered after the kernels that produced the inputs.
    c10::cuda::CUDAGuard guard(pages.device());
    const auto iopts = at::TensorOptions().dtype(at::kInt).pinned_memory(true);
    const auto bopts = at::TensorOptions().dtype(at::kBool).pinned_memory(true);
    host_pages = at::empty({2 * total}, iopts);
    host_reqs = at::empty({num_tokens}, iopts);
    host_valid = at::empty({num_tokens}, bopts);
    host_reqs.copy_(reqs, /*non_blocking=*/true);
    host_valid.copy_(valid, /*non_blocking=*/true);
    host_pages.narrow(0, 0, total).copy_(pages, /*non_blocking=*/true);
    host_pages.narrow(0, total, total).copy_(remote, /*non_blocking=*/true);
    c10::cuda::getCurrentCUDAStream().synchronize();
  } else
#endif
  {
    host_pages = at::cat({pages, remote});
    host_reqs = reqs;
    host_valid = valid;
  }

  const int32_t* const sel_src = host_pages.data_ptr<int32_t>();
  const int32_t* const rem_src = sel_src + total;
  const int32_t* const req_src = host_reqs.data_ptr<int32_t>();
  const bool* const valid_src = host_valid.data_ptr<bool>();

  PageLists selected(num_requests);
  PageLists missed(num_requests);
  for (int64_t t = 0; t < num_tokens; ++t) {
    if (!valid_src[t]) {
      continue;
    }
    const int32_t req = req_src[t];
    if (req < 0 || req >= num_requests) {
      continue;
    }
    const int32_t* const sel_row = sel_src + t * width;
    const int32_t* const rem_row = rem_src + t * width;
    auto& sel_out = selected[req];
    auto& mis_out = missed[req];
    for (int64_t w = 0; w < width; ++w) {
      if (sel_row[w] >= 0) {
        sel_out.push_back(sel_row[w]);
      }
      if (rem_row[w] >= 0) {
        mis_out.push_back(rem_row[w]);
      }
    }
  }
  for (int64_t r = 0; r < num_requests; ++r) {
    for (auto* list : {&selected[r], &missed[r]}) {
      std::sort(list->begin(), list->end());
      list->erase(std::unique(list->begin(), list->end()), list->end());
    }
  }
  return {std::move(selected), std::move(missed)};
}

// ---------------------------------------------------------------------------
// WorkerLru
// ---------------------------------------------------------------------------

// Same field set as worker_lru.WorkerLRURemap so duck-typed consumers (block
// table patch, admission driver) cannot tell the two apart. compact_slot is
// filled by admit_plan: the page's position in the compact staged-page array
// (CSR-dense over the batch), or -1 when the page is not in the miss list.
struct RemapEntry {
  std::string request_id;
  int64_t request_generation;
  std::string layer_name;
  int64_t group_idx;
  int64_t victim_logical_page_id;
  int64_t logical_page_id;
  int64_t target_block_id;
  int64_t compact_slot = -1;
};

// Per-request outcome of one batched admit_plan call.
struct AdmitPlanResult {
  std::string request_id;
  int64_t request_generation = 0;
  int64_t access_step = 0;
  std::vector<RemapEntry> remaps;
  std::vector<int64_t> fallback;
};

struct NsKey {
  std::string request_id;
  int64_t generation;
  std::string layer_name;
  int64_t group_idx;

  bool operator==(const NsKey& other) const {
    return generation == other.generation && group_idx == other.group_idx &&
           request_id == other.request_id && layer_name == other.layer_name;
  }
};

struct NsKeyHash {
  size_t operator()(const NsKey& key) const {
    size_t h = std::hash<std::string>{}(key.request_id);
    constexpr size_t kMix = 0x9e3779b97f4a7c15ULL;
    h ^= std::hash<std::string>{}(key.layer_name) + kMix + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(key.generation) + kMix + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(key.group_idx) + kMix + (h << 6) + (h >> 2);
    return h;
  }
};

// The Python reference spreads this over three parallel dicts
// (logical_to_block / last_access_step / frequency); merging them is what
// removes two thirds of the per-page hash operations.
struct PageEntry {
  int64_t block_id = 0;
  int64_t last_access = 0;
  int64_t frequency = 0;
};

struct NsState {
  std::unordered_map<int64_t, PageEntry> pages;
  std::unordered_set<int64_t> protected_pages;
  int64_t prompt_logical_pages = 0;
  int64_t logical_page_count = 0;
  int64_t version = 0;
  // Snapshot of the sync_row inputs the resident mapping was derived from;
  // maintained incrementally by commit. has_snapshot == false forces the next
  // sync_row to rebuild.
  std::vector<int64_t> row_snapshot;
  bool has_snapshot = false;
  int64_t synced_prompt_len = -1;
  int64_t synced_tokens_per_page = 0;
};

class WorkerLru {
 public:
  explicit WorkerLru(int64_t protected_sink_pages)
      : protected_sink_pages_(protected_sink_pages) {
    if (protected_sink_pages < 0) {
      throw std::invalid_argument("protected_sink_pages must be non-negative");
    }
  }

  void sync_row(const std::string& request_id, int64_t request_generation,
                const std::string& layer_name, int64_t group_idx,
                const std::vector<int64_t>& block_row, int64_t prompt_len,
                int64_t tokens_per_page, int64_t access_step) {
    std::lock_guard<std::mutex> lock(mutex_);
    sync_row_locked(request_id, request_generation, layer_name, group_idx,
                    block_row, prompt_len, tokens_per_page, access_step);
  }

 private:
  void sync_row_locked(const std::string& request_id,
                       int64_t request_generation,
                       const std::string& layer_name, int64_t group_idx,
                       const std::vector<int64_t>& block_row,
                       int64_t prompt_len, int64_t tokens_per_page,
                       int64_t access_step) {
    if (tokens_per_page <= 0) {
      throw std::invalid_argument("tokens_per_page must be positive");
    }
    const int64_t row_len = static_cast<int64_t>(block_row.size());
    const int64_t prompt_pages = std::min<int64_t>(
        row_len, (std::max<int64_t>(0, prompt_len) + tokens_per_page - 1) /
                     tokens_per_page);
    NsState& state =
        states_[NsKey{request_id, request_generation, layer_name, group_idx}];
    if (state.has_snapshot && state.row_snapshot == block_row &&
        state.synced_prompt_len == prompt_len &&
        state.synced_tokens_per_page == tokens_per_page) {
      // The row is a pure input to the resident mapping; an identical
      // snapshot means the mapping is already up to date.
      return;
    }

    state.prompt_logical_pages = prompt_pages;
    state.logical_page_count = row_len;
    state.protected_pages.clear();
    const int64_t sink = std::min(protected_sink_pages_, prompt_pages);
    for (int64_t page = 0; page < sink; ++page) {
      state.protected_pages.insert(page);
    }
    if (prompt_pages > 0) {
      state.protected_pages.insert(prompt_pages - 1);
    }

    for (auto it = state.pages.begin(); it != state.pages.end();) {
      const int64_t page = it->first;
      if (page >= row_len || block_row[page] < 0) {
        it = state.pages.erase(it);
      } else {
        ++it;
      }
    }
    for (int64_t page = 0; page < row_len; ++page) {
      const int64_t block = block_row[page];
      if (block < 0) {
        continue;
      }
      auto it = state.pages.find(page);
      if (it == state.pages.end()) {
        state.pages.emplace(page, PageEntry{block, access_step, 0});
      } else {
        // A changed block keeps the page's recency/frequency, matching the
        // reference's setdefault behavior.
        it->second.block_id = block;
      }
    }
    state.row_snapshot = block_row;
    state.has_snapshot = true;
    state.synced_prompt_len = prompt_len;
    state.synced_tokens_per_page = tokens_per_page;
  }

 public:
  void touch(const std::string& request_id, int64_t request_generation,
             const std::string& layer_name, int64_t group_idx,
             const std::vector<int64_t>& logical_page_ids,
             int64_t access_step) {
    std::lock_guard<std::mutex> lock(mutex_);
    touch_locked(request_id, request_generation, layer_name, group_idx,
                 logical_page_ids, access_step);
  }

 private:
  void touch_locked(const std::string& request_id, int64_t request_generation,
                    const std::string& layer_name, int64_t group_idx,
                    const std::vector<int64_t>& logical_page_ids,
                    int64_t access_step) {
    auto it = states_.find(
        NsKey{request_id, request_generation, layer_name, group_idx});
    if (it == states_.end()) {
      return;
    }
    for (const int64_t page : logical_page_ids) {
      auto entry = it->second.pages.find(page);
      if (entry == it->second.pages.end()) {
        continue;
      }
      entry->second.last_access = access_step;
      entry->second.frequency += 1;
    }
  }

 public:
  std::pair<std::vector<RemapEntry>, std::vector<int64_t>> plan(
      const std::string& request_id, int64_t request_generation,
      const std::string& layer_name, int64_t group_idx,
      const std::vector<int64_t>& miss_page_ids,
      const std::vector<int64_t>& selected_page_ids, int64_t access_step,
      const std::vector<int64_t>& pinned_page_ids) {
    std::lock_guard<std::mutex> lock(mutex_);
    return plan_locked(request_id, request_generation, layer_name, group_idx,
                       miss_page_ids, selected_page_ids, access_step,
                       pinned_page_ids);
  }

 private:
  std::pair<std::vector<RemapEntry>, std::vector<int64_t>> plan_locked(
      const std::string& request_id, int64_t request_generation,
      const std::string& layer_name, int64_t group_idx,
      const std::vector<int64_t>& miss_page_ids,
      const std::vector<int64_t>& selected_page_ids, int64_t access_step,
      const std::vector<int64_t>& pinned_page_ids) {
    const std::unordered_set<int64_t> selected_init(selected_page_ids.begin(),
                                                    selected_page_ids.end());
    const std::unordered_set<int64_t> pinned(pinned_page_ids.begin(),
                                             pinned_page_ids.end());
    auto it = states_.find(
        NsKey{request_id, request_generation, layer_name, group_idx});
    if (it == states_.end()) {
      return {{}, miss_page_ids};
    }
    NsState& state = it->second;
    std::unordered_set<int64_t> selected = selected_init;

    // Sort key identical to the reference: (last_access, frequency, page,
    // block), so tie-breaking is deterministic and unchanged.
    const auto victim_less = [&state](int64_t a, int64_t b) {
      const PageEntry& ea = state.pages[a];
      const PageEntry& eb = state.pages[b];
      return std::tie(ea.last_access, ea.frequency, a, ea.block_id) <
             std::tie(eb.last_access, eb.frequency, b, eb.block_id);
    };

    std::vector<int64_t> candidates;
    size_t candidate_idx = 0;
    bool candidates_built = false;
    bool candidates_dirty = false;
    std::unordered_set<int64_t> installed;
    std::unordered_set<int64_t> evicted;
    std::vector<RemapEntry> remaps;
    std::vector<int64_t> fallback;
    for (const int64_t page : miss_page_ids) {
      if (installed.count(page)) {
        // A duplicate of a miss already planned above.
        continue;
      }
      auto entry = state.pages.find(page);
      if (entry != state.pages.end() && !evicted.count(page)) {
        entry->second.last_access = access_step;
        entry->second.frequency += 1;
        // The refreshed recency feeds later victim picks.
        candidates_dirty = candidates_built;
        continue;
      }
      if (pinned.count(page)) {
        // Non-resident page with an uncommitted transaction: it may be
        // planned neither as an incoming page nor as a victim, matching the
        // Python reference. It stays transient until the transaction
        // resolves.
        fallback.push_back(page);
        installed.insert(page);
        continue;
      }
      if (page < 0 || page >= state.prompt_logical_pages ||
          state.protected_pages.count(page)) {
        fallback.push_back(page);
        continue;
      }
      if (!candidates_built) {
        for (const auto& [victim_page, _] : state.pages) {
          // Decode-growth pages (>= prompt_logical_pages) exist only on the
          // decode side and can never be written back; they are never
          // eligible victims. Matches the Python reference.
          if (!selected.count(victim_page) &&
              !state.protected_pages.count(victim_page) &&
              !pinned.count(victim_page) &&
              victim_page < state.prompt_logical_pages) {
            candidates.push_back(victim_page);
          }
        }
        std::sort(candidates.begin(), candidates.end(), victim_less);
        candidates_built = true;
      } else if (candidates_dirty) {
        // Remaining candidates are still all eligible: exclusions are static
        // and consumed victims sit below candidate_idx.
        std::sort(candidates.begin() + candidate_idx, candidates.end(),
                  victim_less);
        candidates_dirty = false;
      }
      if (candidate_idx >= candidates.size()) {
        fallback.push_back(page);
        continue;
      }
      const int64_t victim_page = candidates[candidate_idx++];
      const int64_t target_block_id = state.pages[victim_page].block_id;
      remaps.push_back(RemapEntry{request_id, request_generation, layer_name,
                                  group_idx, victim_page, page,
                                  target_block_id});
      evicted.insert(victim_page);
      installed.insert(page);
      selected.insert(page);
    }
    return {std::move(remaps), std::move(fallback)};
  }

 public:
  void commit(const std::vector<RemapEntry>& remaps, int64_t access_step) {
    std::lock_guard<std::mutex> lock(mutex_);
    commit_locked(remaps, access_step);
  }

  // Batched variant: one crossing for the whole layer, per-remap steps.
  void commit_batch(const std::vector<RemapEntry>& remaps,
                    const std::vector<int64_t>& access_steps) {
    if (remaps.size() != access_steps.size()) {
      throw std::invalid_argument(
          "remaps and access_steps must have equal lengths");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < remaps.size(); ++i) {
      commit_locked({remaps[i]}, access_steps[i]);
    }
  }

  // One-layer batched admission: sync_row + touch + plan for every request
  // in a single crossing. Namespaces are independent per request, so the
  // batched result is identical to the sequential loop. Each remap also
  // carries its compact slot: the staged page list is by contract the
  // CSR-dense concatenation of each request's sorted distinct miss pages, so
  // the slot is a prefix sum plus a binary search, computed here where the
  // miss lists already live.
  std::vector<AdmitPlanResult> admit_plan(
      const std::string& layer_name, int64_t group_idx,
      const std::vector<std::optional<std::string>>& request_ids,
      const std::optional<std::vector<int64_t>>& request_generations,
      const std::optional<std::vector<int64_t>>& prompt_lens,
      const std::vector<int64_t>& access_steps,
      const std::vector<std::vector<int64_t>>& block_rows,
      const std::vector<std::vector<int64_t>>& selected_by_req,
      const std::vector<std::vector<int64_t>>& miss_by_req,
      int64_t tokens_per_page) {
    const size_t n = request_ids.size();
    TORCH_CHECK(access_steps.size() == n && block_rows.size() == n &&
                    selected_by_req.size() == n && miss_by_req.size() == n,
                "per-request inputs must match request_ids length");
    TORCH_CHECK(
        !request_generations.has_value() || request_generations->size() == n,
        "request_generations must match request_ids length");
    TORCH_CHECK(!prompt_lens.has_value() || prompt_lens->size() == n,
                "prompt_lens must match request_ids length");

    // CSR-dense bases span every ordinal, including id-less slots.
    std::vector<int64_t> slot_bases(n, 0);
    int64_t running = 0;
    for (size_t i = 0; i < n; ++i) {
      slot_bases[i] = running;
      running += static_cast<int64_t>(miss_by_req[i].size());
    }

    std::vector<AdmitPlanResult> results(n);
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < n; ++i) {
      if (!request_ids[i].has_value()) {
        continue;
      }
      const std::string& request_id = *request_ids[i];
      const int64_t generation =
          request_generations.has_value() ? (*request_generations)[i] : 0;
      const int64_t access_step = access_steps[i];
      const std::vector<int64_t>& row = block_rows[i];
      const int64_t prompt_len =
          prompt_lens.has_value()
              ? (*prompt_lens)[i]
              : static_cast<int64_t>(row.size()) * tokens_per_page;
      sync_row_locked(request_id, generation, layer_name, group_idx, row,
                      prompt_len, tokens_per_page, access_step);
      touch_locked(request_id, generation, layer_name, group_idx,
                   selected_by_req[i], access_step);
      auto [remaps, fallback] =
          plan_locked(request_id, generation, layer_name, group_idx,
                      miss_by_req[i], selected_by_req[i], access_step, {});
      const std::vector<int64_t>& misses = miss_by_req[i];
      for (RemapEntry& remap : remaps) {
        const auto it = std::lower_bound(misses.begin(), misses.end(),
                                         remap.logical_page_id);
        // Defensive: plan only emits pages from the miss list.
        remap.compact_slot =
            (it != misses.end() && *it == remap.logical_page_id)
                ? slot_bases[i] + (it - misses.begin())
                : -1;
      }
      results[i] = AdmitPlanResult{request_id, generation, access_step,
                                   std::move(remaps), std::move(fallback)};
    }
    return results;
  }

 private:
  void commit_locked(const std::vector<RemapEntry>& remaps,
                     int64_t access_step) {
    for (const RemapEntry& remap : remaps) {
      auto it = states_.find(NsKey{remap.request_id, remap.request_generation,
                                   remap.layer_name, remap.group_idx});
      if (it == states_.end()) {
        continue;
      }
      NsState& state = it->second;
      state.pages.erase(remap.victim_logical_page_id);
      const auto existing = state.pages.find(remap.logical_page_id);
      const int64_t frequency =
          existing != state.pages.end() ? existing->second.frequency + 1 : 1;
      state.pages[remap.logical_page_id] =
          PageEntry{remap.target_block_id, access_step, frequency};
      state.version += 1;
      if (state.has_snapshot) {
        const int64_t len = static_cast<int64_t>(state.row_snapshot.size());
        // Mirror the block-table patch into the snapshot so the next
        // sync_row can still skip the full reconciliation.
        if (0 <= remap.victim_logical_page_id &&
            remap.victim_logical_page_id < len && 0 <= remap.logical_page_id &&
            remap.logical_page_id < len) {
          state.row_snapshot[remap.victim_logical_page_id] = kRemotePageBlockId;
          state.row_snapshot[remap.logical_page_id] = remap.target_block_id;
        } else {
          state.has_snapshot = false;
        }
      }
    }
  }

 public:
  void clear_request(const std::string& request_id,
                     std::optional<int64_t> request_generation) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = states_.begin(); it != states_.end();) {
      const NsKey& key = it->first;
      if (key.request_id == request_id &&
          (!request_generation.has_value() ||
           key.generation == *request_generation)) {
        it = states_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    states_.clear();
  }

  int64_t num_states() {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<int64_t>(states_.size());
  }

  // Diagnostics mirror of the Python WorkerLRUState fields, for tests and
  // integration adapters. Runs with the GIL held.
  py::object debug_state(const std::string& request_id,
                         int64_t request_generation,
                         const std::string& layer_name, int64_t group_idx) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = states_.find(
        NsKey{request_id, request_generation, layer_name, group_idx});
    if (it == states_.end()) {
      return py::none();
    }
    const NsState& state = it->second;
    py::dict logical_to_block;
    py::dict last_access_step;
    py::dict frequency;
    for (const auto& [page, entry] : state.pages) {
      logical_to_block[py::int_(page)] = py::int_(entry.block_id);
      last_access_step[py::int_(page)] = py::int_(entry.last_access);
      frequency[py::int_(page)] = py::int_(entry.frequency);
    }
    py::dict out;
    out["logical_to_block"] = std::move(logical_to_block);
    out["last_access_step"] = std::move(last_access_step);
    out["frequency"] = std::move(frequency);
    out["protected_pages"] = py::cast(state.protected_pages);
    out["prompt_logical_pages"] = py::int_(state.prompt_logical_pages);
    out["logical_page_count"] = py::int_(state.logical_page_count);
    out["version"] = py::int_(state.version);
    if (state.has_snapshot) {
      out["row_snapshot"] = py::cast(state.row_snapshot);
    } else {
      out["row_snapshot"] = py::none();
    }
    out["synced_prompt_len"] = py::int_(state.synced_prompt_len);
    out["synced_tokens_per_page"] = py::int_(state.synced_tokens_per_page);
    return std::move(out);
  }

 private:
  int64_t protected_sink_pages_;
  std::unordered_map<NsKey, NsState, NsKeyHash> states_;
  std::mutex mutex_;
};

#ifdef USE_CUDA

// Background admission pipeline. One worker thread owns the whole per-layer
// admission chain (page grouping D2H, LRU plan, staged copies, commit) so the
// main thread only pays one queue handoff per layer. Cross-stream ordering is
// two CUDA events recorded by the main thread: inputs_ready (selection
// kernels queued) and consumed (attention that reads the staging bytes has
// been queued, which also implies the fetch bytes are valid). The main
// thread's single synchronization point is wait_result, called when the next
// layer's fetch needs the staging arena handed over.
class AdmissionWorker {
 public:
  explicit AdmissionWorker(WorkerLru* lru) : lru_(lru) {
    if (lru == nullptr) {
      throw std::invalid_argument("AdmissionWorker requires a WorkerLru");
    }
    thread_ = std::thread([this] { run(); });
  }

  ~AdmissionWorker() {
    auto stop_and_join = [this] {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
      }
      cv_.notify_all();
      if (thread_.joinable()) {
        thread_.join();
      }
    };
    // The worker destroys AdmissionTask tensors on its own thread, which
    // needs the GIL (TensorImpl::decref_pyobject). When this destructor runs
    // via pybind dealloc, the calling thread holds the GIL, so joining
    // without releasing it deadlocks: the worker waits for the GIL while
    // the join waits for the worker.
    if (PyGILState_Check()) {
      PyThreadState* tstate = PyEval_SaveThread();
      stop_and_join();
      PyEval_RestoreThread(tstate);
    } else {
      stop_and_join();
    }
  }

  AdmissionWorker(const AdmissionWorker&) = delete;
  AdmissionWorker& operator=(const AdmissionWorker&) = delete;

  void submit(int64_t tag, at::Tensor page_ids, at::Tensor remote_pages,
              at::Tensor token_to_req, at::Tensor is_valid,
              at::Tensor staging_cache, at::Tensor persistent_cache,
              std::string layer_name, int64_t group_idx,
              std::vector<std::optional<std::string>> request_ids,
              std::optional<std::vector<int64_t>> request_generations,
              std::optional<std::vector<int64_t>> prompt_lens,
              std::vector<int64_t> access_steps,
              std::vector<std::vector<int64_t>> block_rows,
              int64_t tokens_per_page, int64_t num_requests,
              int64_t staging_slot_base) {
    TORCH_CHECK(persistent_cache.dim() == 3 &&
                    persistent_cache.size(-1) == 584,
                "persistent cache must have shape [blocks, storage, 584]");
    TORCH_CHECK(staging_cache.sizes().slice(1).vec() ==
                    persistent_cache.sizes().slice(1).vec(),
                "staging and persistent page shapes must match");
    TORCH_CHECK(static_cast<int64_t>(request_ids.size()) == num_requests,
                "request_ids must have num_requests entries");
    auto task = std::make_shared<AdmissionTask>();
    task->tag = tag;
    task->page_ids = std::move(page_ids);
    task->remote_pages = std::move(remote_pages);
    task->token_to_req = std::move(token_to_req);
    task->is_valid = std::move(is_valid);
    task->staging_cache = std::move(staging_cache);
    task->persistent_cache = std::move(persistent_cache);
    task->layer_name = std::move(layer_name);
    task->group_idx = group_idx;
    task->request_ids = std::move(request_ids);
    task->request_generations = std::move(request_generations);
    task->prompt_lens = std::move(prompt_lens);
    task->access_steps = std::move(access_steps);
    task->block_rows = std::move(block_rows);
    task->tokens_per_page = tokens_per_page;
    task->num_requests = num_requests;
    task->staging_slot_base = staging_slot_base;
    task->inputs_ready = make_event();
    {
      const c10::cuda::CUDAGuard guard(task->page_ids.device());
      record(task->inputs_ready);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    inflight_[tag] = task;
    queue_.push_back(std::move(task));
    cv_.notify_all();
  }

  // Record that the staging-consuming kernels (attention) have been queued on
  // the calling thread's stream; the worker's copies order behind this.
  void signal_consumed(int64_t tag) {
    cudaEvent_t event = make_event();
    record(event);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = inflight_.find(tag);
    if (it == inflight_.end()) {
      // The task already finished without needing the event.
      cudaEventDestroy(event);
      return;
    }
    it->second->consumed = event;
    it->second->consumed_set = true;
    cv_.notify_all();
  }

  // Block until the layer's admission is fully done: copies complete on the
  // device, LRU committed, and return the applied remaps for the caller to
  // patch the block table. This is the pipeline's only host synchronization.
  std::vector<RemapEntry> wait_result(int64_t tag) {
    Done done;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [&] { return done_.count(tag) > 0; });
      done = std::move(done_[tag]);
      done_.erase(tag);
    }
    if (done.error != nullptr) {
      std::rethrow_exception(done.error);
    }
    if (done.copies_done != nullptr) {
      cudaEventSynchronize(done.copies_done);
      cudaEventDestroy(done.copies_done);
    }
    return std::move(done.applied);
  }

 private:
  struct AdmissionTask {
    int64_t tag = 0;
    at::Tensor page_ids, remote_pages, token_to_req, is_valid;
    at::Tensor staging_cache, persistent_cache;
    std::string layer_name;
    int64_t group_idx = 0;
    std::vector<std::optional<std::string>> request_ids;
    std::optional<std::vector<int64_t>> request_generations;
    std::optional<std::vector<int64_t>> prompt_lens;
    std::vector<int64_t> access_steps;
    std::vector<std::vector<int64_t>> block_rows;
    int64_t tokens_per_page = 0;
    int64_t num_requests = 0;
    int64_t staging_slot_base = 0;
    cudaEvent_t inputs_ready = nullptr;
    cudaEvent_t consumed = nullptr;
    bool consumed_set = false;
  };

  struct Done {
    std::vector<RemapEntry> applied;
    cudaEvent_t copies_done = nullptr;
    std::exception_ptr error;
  };

  static cudaEvent_t make_event() {
    cudaEvent_t event;
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
  }

  static void record(cudaEvent_t event) {
    C10_CUDA_CHECK(
        cudaEventRecord(event, c10::cuda::getCurrentCUDAStream().stream()));
  }

  void run() {
    // Name the thread so /proc sampling and py-spy can distinguish it from
    // the python main thread when checking CPU-core placement.
    pthread_setname_np(pthread_self(), "ukv-admission");
    while (true) {
      std::shared_ptr<AdmissionTask> task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
        if (stop_) {
          return;
        }
        task = queue_.front();
        queue_.pop_front();
      }
      Done done;
      try {
        done = process(*task);
      } catch (...) {
        done.error = std::current_exception();
      }
      // A consumed event that arrived after process() stopped needing it is
      // still owned by this task; destroy it here.
      if (task->consumed_set && task->consumed != nullptr) {
        cudaEventDestroy(task->consumed);
        task->consumed = nullptr;
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        done_[task->tag] = std::move(done);
        inflight_.erase(task->tag);
      }
      cv_.notify_all();
    }
  }

  Done process(AdmissionTask& task) {
    const c10::cuda::CUDAGuard device_guard(task.page_ids.device());
    const auto worker_stream =
        c10::cuda::getStreamFromPool(false, task.page_ids.device().index());
    const c10::cuda::CUDAStreamGuard stream_guard(worker_stream);

    // Order the worker stream behind the selection kernels, then group and
    // plan while the main thread is still launching this layer's attention.
    C10_CUDA_CHECK(
        cudaStreamWaitEvent(worker_stream.stream(), task.inputs_ready, 0));
    cudaEventDestroy(task.inputs_ready);
    task.inputs_ready = nullptr;
    auto [selected32, missed32] = group_pages_by_request(
        task.page_ids, task.remote_pages, task.token_to_req, task.is_valid,
        task.num_requests);
    const auto widen = [](const PageLists& lists) {
      std::vector<std::vector<int64_t>> out;
      out.reserve(lists.size());
      for (const auto& list : lists) {
        out.emplace_back(list.begin(), list.end());
      }
      return out;
    };
    auto results =
        lru_->admit_plan(task.layer_name, task.group_idx, task.request_ids,
                         task.request_generations, task.prompt_lens,
                         task.access_steps, task.block_rows, widen(selected32),
                         widen(missed32), task.tokens_per_page);

    std::vector<int64_t> slots;
    std::vector<int64_t> blocks;
    Done done;
    std::vector<int64_t> steps;
    for (const AdmitPlanResult& result : results) {
      for (const RemapEntry& remap : result.remaps) {
        if (remap.compact_slot < 0) {
          continue;  // defensive; plan only emits pages from the miss list
        }
        // Compact positions are event-relative; shift them into this event's
        // arena partition before indexing the (possibly double-buffered)
        // staging view.
        slots.push_back(task.staging_slot_base + remap.compact_slot);
        blocks.push_back(remap.target_block_id);
        steps.push_back(result.access_step);
        done.applied.push_back(remap);
      }
    }

    if (!slots.empty()) {
      // Bounds-check on the host: a bad index would otherwise trip a
      // device-side assert and poison the whole CUDA context.
      const auto [min_slot, max_slot] =
          std::minmax_element(slots.begin(), slots.end());
      TORCH_CHECK(*min_slot >= 0 && *max_slot < task.staging_cache.size(0),
                  "compact slot out of staging range");
      const auto [min_block, max_block] =
          std::minmax_element(blocks.begin(), blocks.end());
      TORCH_CHECK(*min_block >= 0 && *max_block < task.persistent_cache.size(0),
                  "target block out of persistent cache range");
      // The staging bytes are consumed by attention first; wait for the main
      // thread to report those kernels queued before reading the slots.
      cudaEvent_t consumed;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return stop_ || task.consumed_set; });
        if (stop_) {
          throw std::runtime_error("admission worker stopped mid-task");
        }
        consumed = task.consumed;
      }
      C10_CUDA_CHECK(cudaStreamWaitEvent(worker_stream.stream(), consumed, 0));
      const auto index_opts =
          at::TensorOptions().dtype(at::kLong).device(worker_stream.device());
      at::Tensor src = at::tensor(slots, index_opts);
      at::Tensor dst = at::tensor(blocks, index_opts);
      task.persistent_cache.index_copy_(
          0, dst, task.staging_cache.index_select(0, src));
    }
    if (task.consumed_set && task.consumed != nullptr) {
      cudaEventDestroy(task.consumed);
      task.consumed = nullptr;
    }
    done.copies_done = make_event();
    C10_CUDA_CHECK(cudaEventRecord(done.copies_done, worker_stream.stream()));
    if (!done.applied.empty()) {
      lru_->commit_batch(done.applied, steps);
    }
    return done;
  }

  WorkerLru* lru_;
  std::thread thread_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<AdmissionTask>> queue_;
  std::unordered_map<int64_t, std::shared_ptr<AdmissionTask>> inflight_;
  std::unordered_map<int64_t, Done> done_;
  bool stop_ = false;
};

#endif  // USE_CUDA

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Unified KV worker placement hot path (host C++)";

  m.def("group_pages_by_request", &group_pages_by_request, py::arg("page_ids"),
        py::arg("remote_pages"), py::arg("token_to_req"), py::arg("is_valid"),
        py::arg("num_requests"), py::call_guard<py::gil_scoped_release>());

  py::class_<RemapEntry>(m, "WorkerLRURemapEntry")
      .def(py::init<>())
      .def_readwrite("request_id", &RemapEntry::request_id)
      .def_readwrite("request_generation", &RemapEntry::request_generation)
      .def_readwrite("layer_name", &RemapEntry::layer_name)
      .def_readwrite("group_idx", &RemapEntry::group_idx)
      .def_readwrite("victim_logical_page_id",
                     &RemapEntry::victim_logical_page_id)
      .def_readwrite("logical_page_id", &RemapEntry::logical_page_id)
      .def_readwrite("target_block_id", &RemapEntry::target_block_id)
      .def_readwrite("compact_slot", &RemapEntry::compact_slot)
      .def("__repr__", [](const RemapEntry& r) {
        return "WorkerLRURemapEntry(request_id=" + r.request_id +
               ", logical_page_id=" + std::to_string(r.logical_page_id) +
               ", victim_logical_page_id=" +
               std::to_string(r.victim_logical_page_id) +
               ", target_block_id=" + std::to_string(r.target_block_id) + ")";
      });

  py::class_<AdmitPlanResult>(m, "AdmitPlanResult")
      .def_readonly("request_id", &AdmitPlanResult::request_id)
      .def_readonly("request_generation", &AdmitPlanResult::request_generation)
      .def_readonly("access_step", &AdmitPlanResult::access_step)
      .def_readonly("remaps", &AdmitPlanResult::remaps)
      .def_readonly("fallback", &AdmitPlanResult::fallback);

  py::class_<WorkerLru>(m, "WorkerLru")
      .def(py::init<int64_t>(), py::arg("protected_sink_pages") = 10)
      .def("sync_row", &WorkerLru::sync_row, py::arg("request_id"),
           py::arg("request_generation"), py::arg("layer_name"),
           py::arg("group_idx"), py::arg("block_row"), py::arg("prompt_len"),
           py::arg("tokens_per_page"), py::arg("access_step"),
           py::call_guard<py::gil_scoped_release>())
      .def("touch", &WorkerLru::touch, py::arg("request_id"),
           py::arg("request_generation"), py::arg("layer_name"),
           py::arg("group_idx"), py::arg("logical_page_ids"),
           py::arg("access_step"), py::call_guard<py::gil_scoped_release>())
      .def("plan", &WorkerLru::plan, py::arg("request_id"),
           py::arg("request_generation"), py::arg("layer_name"),
           py::arg("group_idx"), py::arg("miss_page_ids"),
           py::arg("selected_page_ids"), py::arg("access_step"),
           py::arg("pinned_page_ids") = std::vector<int64_t>{},
           py::call_guard<py::gil_scoped_release>())
      .def("commit", &WorkerLru::commit, py::arg("remaps"),
           py::arg("access_step"), py::call_guard<py::gil_scoped_release>())
      .def("commit_batch", &WorkerLru::commit_batch, py::arg("remaps"),
           py::arg("access_steps"), py::call_guard<py::gil_scoped_release>())
      .def("admit_plan", &WorkerLru::admit_plan, py::arg("layer_name"),
           py::arg("group_idx"), py::arg("request_ids"),
           py::arg("request_generations"), py::arg("prompt_lens"),
           py::arg("access_steps"), py::arg("block_rows"),
           py::arg("selected_by_req"), py::arg("miss_by_req"),
           py::arg("tokens_per_page"), py::call_guard<py::gil_scoped_release>())
      .def("clear_request", &WorkerLru::clear_request, py::arg("request_id"),
           py::arg("request_generation") = std::nullopt,
           py::call_guard<py::gil_scoped_release>())
      .def("clear", &WorkerLru::clear, py::call_guard<py::gil_scoped_release>())
      .def("num_states", &WorkerLru::num_states)
      .def("debug_state", &WorkerLru::debug_state, py::arg("request_id"),
           py::arg("request_generation"), py::arg("layer_name"),
           py::arg("group_idx"));

#ifdef USE_CUDA
  py::class_<AdmissionWorker>(m, "AdmissionWorker")
      .def(py::init<WorkerLru*>(), py::arg("lru"), py::keep_alive<1, 2>())
      .def("submit", &AdmissionWorker::submit, py::arg("tag"),
           py::arg("page_ids"), py::arg("remote_pages"),
           py::arg("token_to_req"), py::arg("is_valid"),
           py::arg("staging_cache"), py::arg("persistent_cache"),
           py::arg("layer_name"), py::arg("group_idx"),
           py::arg("request_ids"), py::arg("request_generations"),
           py::arg("prompt_lens"), py::arg("access_steps"),
           py::arg("block_rows"), py::arg("tokens_per_page"),
           py::arg("num_requests"), py::arg("staging_slot_base") = 0)
      .def("signal_consumed", &AdmissionWorker::signal_consumed,
           py::arg("tag"))
      .def("wait_result", &AdmissionWorker::wait_result, py::arg("tag"),
           py::call_guard<py::gil_scoped_release>());
#endif
}
