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
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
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
// Admission stall attribution (UNIFIED_KV_ADMISSION_TRACE=1)
// ---------------------------------------------------------------------------

constexpr int64_t kTraceEvery = 100;

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

bool admission_trace_enabled() {
  static const bool enabled =
      std::getenv("UNIFIED_KV_ADMISSION_TRACE") != nullptr;
  return enabled;
}

// A/B switch for the reused grouping bitmaps; "0" restores the per-call
// allocate-and-zero so both can be measured from one .so. Temporary: drop it
// once the reuse is confirmed neutral-or-better on steady tok/s.
bool bitmap_reuse_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_BITMAP_REUSE");
    return env == nullptr || std::string(env) != "0";
  }();
  return enabled;
}

// Same, for uploading the block-table patch values as int32 (the table's own
// dtype) instead of int64 plus a device-side .to(kInt).
bool patch_val_int32_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_PATCH_VAL_INT32");
    return env == nullptr || std::string(env) != "0";
  }();
  return enabled;
}


// Same, for reusing the grouping's pinned staging buffers across calls
// instead of allocating them per call.
bool pinned_reuse_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_PINNED_REUSE");
    return env == nullptr || std::string(env) != "0";
  }();
  return enabled;
}

// Same, for uploading the enqueue path's index vectors through persistent
// pinned staging with an async copy instead of at::tensor(std::vector, cuda).
bool async_upload_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_ASYNC_UPLOAD");
    return env == nullptr || std::string(env) != "0";
  }();
  return enabled;
}

// Sensitivity control, not an optimization: run plan_state N times per request
// and keep the first result. Behaviour is unchanged (the extra passes are
// side-effect-free whenever resident_miss == 0, which steady-state decode is),
// but the plan phase's share of the task grows N-fold. The point is to settle
// whether plan time passes through to the main thread's drain and to TPOT at
// all: the real candidate optimizations are worth ~70us/layer, which is inside
// run-to-run noise, whereas N=4 moves ~4.4ms/step and must be resolvable. If
// TPOT does not track it, no amount of admit_plan work can pay off.
int64_t plan_repeat() {
  static const int64_t reps = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_PLAN_REPEAT");
    const int64_t n = env == nullptr ? 1 : std::atoll(env);
    return n < 1 ? 1 : n;
  }();
  return reps;
}

// Per-step mirror replay. Off by default: the Python block-id list is only
// read back by add_row, which fires when a request re-enters the persistent
// batch, and gpu_model_runner._snapshot_unified_kv_block_ids now captures the
// live row at the moment a request leaves it. Replaying every step therefore
// maintained a copy nobody read -- 4233 remaps/step, and ~2.5ms/step of held
// GIL once the replay moved onto the worker.
//
// UNIFIED_KV_MIRROR_REPLAY=1 restores it (both the deferred and the on-worker
// forms, per UNIFIED_KV_MIRROR_REPLAY_ON_WORKER).
bool mirror_replay_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("UNIFIED_KV_MIRROR_REPLAY");
    return env != nullptr && std::string(env) != "0";
  }();
  return enabled;
}

// Upload host vectors to the device without the implicit synchronization that
// at::tensor(std::vector, cuda_options) performs.
//
// The convenience form has to assume the caller may free or overwrite the
// vector the moment it returns, so PyTorch stages through a non-pinned buffer
// and inserts a cudaStreamSynchronize -- measured at 8.9us per call on the
// admission worker, twice per task. Copying into PERSISTENT PINNED staging
// instead lets the H2D be genuinely async.
//
// Reuse safety: a slot's pinned block must not be overwritten while its H2D is
// still reading it. In process() the task's copies_done event is recorded after
// every upload and synchronized before process() returns, so the next task on
// this lane cannot race the previous one's copies -- `release()` is called
// there to mark the buffers reusable. If a throw unwinds between the copy and
// that sync, release() is never reached and the buffers are dropped instead.
//
// One instance per admission lane (thread_local at the use site): two lanes
// running the identical code must not share staging.
class IndexUploader {
 public:
  // Slots are fixed rather than keyed, so each call site keeps its own buffers
  // and a large batch never forces a later small one to reallocate.
  enum Slot { kSlots_ = 0, kBlocks_ = 1, kPatchPos_ = 2, kPatchVal_ = 3 };

  template <typename T>
  at::Tensor upload(const std::vector<T>& values, Slot slot,
                    at::ScalarType dtype, at::Device device) {
    Staging& s = staging_[slot];
    const int64_t n = static_cast<int64_t>(values.size());
    if (s.inflight) {
      // The previous upload never reached its completion sync; its H2D may
      // still be reading the pinned block, so start over.
      s.host.reset();
      s.device.reset();
      s.inflight = false;
    }
    if (!s.host.defined() || s.host.numel() < n) {
      s.host = at::empty({n},
                         at::TensorOptions().dtype(dtype).pinned_memory(true));
      s.device =
          at::empty({n}, at::TensorOptions().dtype(dtype).device(device));
    }
    at::Tensor host_view = s.host.narrow(0, 0, n);
    std::memcpy(host_view.data_ptr(), values.data(),
                static_cast<size_t>(n) * sizeof(T));
    at::Tensor device_view = s.device.narrow(0, 0, n);
    s.inflight = true;
    device_view.copy_(host_view, /*non_blocking=*/true);
    return device_view;
  }

  // Call once the uploads issued since the last release are known complete.
  void release() {
    for (Staging& s : staging_) {
      s.inflight = false;
    }
  }

 private:
  struct Staging {
    at::Tensor host;    // pinned
    at::Tensor device;  // high-water device buffer
    bool inflight = false;
  };
  std::array<Staging, 4> staging_;
};

// Same, for letting the GPU produce the per-request page grouping (Tier 2)
// instead of rebuilding it from the full page tensors on the host.
bool gpu_grouping_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_GPU_GROUPING");
    return env == nullptr || std::string(env) != "0";
  }();
  return enabled;
}

// Flags for the events the grouping waits on. Blocking-sync parks the thread on
// a driver semaphore; the default (cudaDeviceScheduleAuto) busy-spins.
//
// DEFAULT: spin, as of 2026-09-02. Set UNIFIED_KV_ADMISSION_SYNC_MODE=park to
// go back to blocking-sync.
//
// Parking was originally chosen because a spin burns a core for the whole D2H
// latency and competes with the main thread for memory bandwidth and driver
// locks. The measured cost of parking is the wakeup: the trace puts
// cudaEventSynchronize returning a median 54us (p90 117us) AFTER the last copy
// had already landed on the device -- pure scheduler latency. That trade shifted
// once the grouping moved to the device: the worker now copies back ~15KB of CSR
// (4.9us of device time) instead of 128KB of page tensors, so the window a core
// would spin through is small.
//
// Evidence, stated honestly because it is weaker than the other defaults here:
// the bs=32 A/B put the layer drain at 662.1us parked versus 661.2us spinning,
// which is NOT a resolvable difference -- the two rounds disagreed in sign
// (-11.2us then +9.3us) and the parked arm's own two rounds differed by 19.5us.
// Every configuration measured that day landed in 661-665us regardless of lanes,
// plan threads, or sync mode, so that band is the noise floor. Spin is the
// default because it is not worse on the judged metric and it removes a
// mechanism (scheduler wakeup) from the critical path; it is not a demonstrated
// win. Note also that `d2h` did NOT improve in production (392-419us parked vs
// 416-440us spinning) even though the replay harness showed -37us: with the GPU
// busy the worker is genuinely waiting on the device, not on a wakeup.
unsigned int grouping_event_flags() {
  static const unsigned int flags = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_SYNC_MODE");
    const bool park = env != nullptr && std::string(env) == "park";
    return park ? (cudaEventBlockingSync | cudaEventDisableTiming)
                : cudaEventDisableTiming;
  }();
  return flags;
}

// Windowed phase statistics. A cumulative mean is useless here: startup and
// fault paths produce multi-second outliers that dominate the average forever
// (one 76s task poisoned a 3100-task mean into reading 26ms when the typical
// task was ~1ms). Each report covers only the last kTraceEvery samples and
// leads with the median, which no single outlier can move; the global max is
// still carried so the outliers stay visible.
struct PhaseStats {
  int64_t count = 0;
  int64_t max_ns = 0;
  std::vector<int64_t> window;

  void add(int64_t ns) {
    ++count;
    if (ns > max_ns) {
      max_ns = ns;
    }
    window.push_back(ns);
  }
  double p50_ms() {
    if (window.empty()) {
      return 0.0;
    }
    const size_t mid = window.size() / 2;
    std::nth_element(window.begin(), window.begin() + mid, window.end());
    return static_cast<double>(window[mid]) / 1e6;
  }
  double p99_ms() {
    if (window.empty()) {
      return 0.0;
    }
    const size_t idx = window.size() - 1 - window.size() / 100;
    std::nth_element(window.begin(), window.begin() + idx, window.end());
    return static_cast<double>(window[idx]) / 1e6;
  }
  double max_ms() const { return static_cast<double>(max_ns) / 1e6; }
  void reset_window() { window.clear(); }
};

// ---------------------------------------------------------------------------
// group_pages_by_request
// ---------------------------------------------------------------------------

using PageLists = std::vector<std::vector<int32_t>>;

std::pair<PageLists, PageLists> group_pages_by_request(
    const at::Tensor& page_ids, const at::Tensor& remote_pages,
    const at::Tensor& token_to_req, const at::Tensor& is_valid,
    int64_t num_requests,
    std::vector<at::Tensor>* keepalive = nullptr) {
  TORCH_CHECK(num_requests >= 0, "num_requests must be non-negative");
  // Prologue: reshape/dtype/contiguity normalization of the four inputs. On
  // CUDA these are not free -- a non-int32 or non-contiguous input turns each
  // into a real kernel launch plus an output allocation, all of it inside the
  // d2h phase but outside every sub-timer below. Timed so the phase adds up.
  const auto t_prologue0 = now_ns();
  at::Tensor pages = page_ids.reshape({-1}).to(at::kInt).contiguous();
  at::Tensor remote = remote_pages.reshape({-1}).to(at::kInt).contiguous();
  at::Tensor reqs = token_to_req.reshape({-1}).to(at::kInt).contiguous();
  at::Tensor valid = is_valid.reshape({-1}).to(at::kBool).contiguous();
  const int64_t dbg_prologue = now_ns() - t_prologue0;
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
  int64_t dbg_allocs = 0, dbg_copies = 0, dbg_sync = 0;
  // Points at the reusing thread's in-flight flag while copies are pending;
  // null when the buffers are per-call (nothing to protect).
  bool* pinned_inflight_flag = nullptr;
#ifdef USE_CUDA
  if (pages.is_cuda()) {
    // One pinned staging area, four async copies, one synchronization. The
    // copies are stream-ordered after the kernels that produced the inputs.
    c10::cuda::CUDAGuard guard(pages.device());
    const auto iopts = at::TensorOptions().dtype(at::kInt).pinned_memory(true);
    const auto bopts = at::TensorOptions().dtype(at::kBool).pinned_memory(true);
    {
      const auto t0 = now_ns();
      if (pinned_reuse_enabled()) {
        // Persistent high-water-mark buffers instead of three per-call
        // at::empty. What this removes is not the allocation (the caching host
        // allocator already serves it from a free list) but the bookkeeping
        // around it: freeing a pinned block records one reuse event per stream
        // that touched it, and the next allocate queries those events. That is
        // the (cudaStreamIsCapturing, cudaEventRecordWithFlags) x3 burst plus a
        // cudaEventQuery visible on this thread every layer.
        //
        // Reuse is safe here for a stronger reason than the allocator's own
        // rule: this function ends with cudaEventSynchronize(copies_landed),
        // so every D2H into these buffers has COMPLETED before it returns.
        // The outputs are plain host vectors, so no pointer into the pinned
        // memory escapes. Hence no in-flight copy can ever target a buffer the
        // next call is about to overwrite -- the exact hazard the free-path
        // events exist to prevent.
        //
        // thread_local, not static: the grouping runs on whichever thread owns
        // the task (each admission lane, or the main thread in tests), and a
        // shared buffer would be concurrently overwritten by two lanes.
        // Buffers are never shrunk, so a large batch does not force later
        // small ones to reallocate.
        static thread_local at::Tensor pin_pages, pin_reqs, pin_valid;
        // Covers the exceptional path: a throw between issuing the copies and
        // the sync below would unwind with D2H still in flight into these
        // buffers, and reusing them then WOULD hit the hazard the free-path
        // events prevent. The flag is set before the copies and cleared after
        // the sync, so an unwound call forces the next one to allocate fresh
        // (matching `bitmaps_dirty` for the grouping bitmaps).
        static thread_local bool pinned_inflight = false;
        if (pinned_inflight) {
          pin_pages.reset();
          pin_reqs.reset();
          pin_valid.reset();
          pinned_inflight = false;
        }
        if (!pin_pages.defined() || pin_pages.numel() < 2 * total) {
          pin_pages = at::empty({2 * total}, iopts);
        }
        if (!pin_reqs.defined() || pin_reqs.numel() < num_tokens) {
          pin_reqs = at::empty({num_tokens}, iopts);
        }
        if (!pin_valid.defined() || pin_valid.numel() < num_tokens) {
          pin_valid = at::empty({num_tokens}, bopts);
        }
        pinned_inflight_flag = &pinned_inflight;
        // Narrow to this call's shape: the buffers are at or above it.
        host_pages = pin_pages.narrow(0, 0, 2 * total);
        host_reqs = pin_reqs.narrow(0, 0, num_tokens);
        host_valid = pin_valid.narrow(0, 0, num_tokens);
      } else {
        // Control arm: fresh pinned buffers per call, as before.
        host_pages = at::empty({2 * total}, iopts);
        host_reqs = at::empty({num_tokens}, iopts);
        host_valid = at::empty({num_tokens}, bopts);
      }
      dbg_allocs = now_ns() - t0;
    }
    if (keepalive != nullptr) {
      // A failed stream synchronization must not free in-flight D2H storage,
      // even when the admission thread exits during shutdown.
      keepalive->insert(keepalive->end(),
                        {pages, remote, reqs, valid, host_pages, host_reqs,
                         host_valid});
    }
    {
      const auto t0 = now_ns();
      if (pinned_inflight_flag != nullptr) {
        *pinned_inflight_flag = true;
      }
      host_reqs.copy_(reqs, /*non_blocking=*/true);
      host_valid.copy_(valid, /*non_blocking=*/true);
      host_pages.narrow(0, 0, total).copy_(pages, /*non_blocking=*/true);
      host_pages.narrow(0, total, total).copy_(remote, /*non_blocking=*/true);
      dbg_copies = now_ns() - t0;
    }
    {
      const auto t0 = now_ns();
      // Wait mode (park vs spin) is a build-wide choice; see
      // grouping_event_flags() for the trade and how it was measured.
      //
      // Per thread, because the event is recorded and waited on by whichever
      // thread runs the grouping (the worker in production, the main thread in
      // tests); sharing one event across threads would let a second waiter
      // bind to the wrong record.
      static thread_local cudaEvent_t copies_landed = nullptr;
      if (copies_landed == nullptr) {
        C10_CUDA_CHECK(
            cudaEventCreateWithFlags(&copies_landed, grouping_event_flags()));
      }
      C10_CUDA_CHECK(cudaEventRecord(
          copies_landed, c10::cuda::getCurrentCUDAStream().stream()));
      C10_CUDA_CHECK(cudaEventSynchronize(copies_landed));
      // Copies are complete: the pinned buffers are safe to reuse next call.
      if (pinned_inflight_flag != nullptr) {
        *pinned_inflight_flag = false;
      }
      dbg_sync = now_ns() - t0;
    }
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
  int64_t dbg_group_set = 0, dbg_group_emit = 0;
  {
    const auto t0 = now_ns();
    // Bitmap grouping (same algorithm as ukv_mark_miss_pages_kernel on GPU):
    // one pass to set bits — no per-element push_back, no vector growth —
    // then one ordered scan per request emits sorted, unique page ids.
    //
    // The bitmaps are reused across calls instead of allocated per call: at
    // bs=32 they are 64 KiB whose malloc and zero-fill are pure overhead on
    // every layer, and the allocation also contends for the same host
    // allocator locks as the pinned staging above. Reuse requires an all-zero
    // buffer on entry, which the emit pass restores by zeroing each word as it
    // consumes it (the word is already in a register there, so clearing is
    // free). `dirty` covers the exceptional path: if a throw skips the emit
    // pass, the next call pays one full fill to re-establish the invariant.
    constexpr int32_t kMaxPages = 8192;  // matches UKV_MAX_PAGES_PER_REQUEST
    constexpr int64_t kWords = (kMaxPages + 31) / 32;
    const size_t needed = static_cast<size_t>(num_requests) * kWords;
    const bool reuse = bitmap_reuse_enabled();
    static thread_local std::vector<uint32_t> sel_reuse, mis_reuse;
    static thread_local bool bitmaps_dirty = false;
    std::vector<uint32_t> sel_local, mis_local;
    if (reuse) {
      if (sel_reuse.size() < needed) {
        sel_reuse.resize(needed, 0u);
        mis_reuse.resize(needed, 0u);
      }
      if (bitmaps_dirty) {
        std::fill(sel_reuse.begin(), sel_reuse.end(), 0u);
        std::fill(mis_reuse.begin(), mis_reuse.end(), 0u);
      }
      bitmaps_dirty = true;
    } else {
      // Control arm: fresh storage every call, as before the reuse landed.
      sel_local.assign(needed, 0u);
      mis_local.assign(needed, 0u);
    }
    uint32_t* const sel_base = reuse ? sel_reuse.data() : sel_local.data();
    uint32_t* const mis_base = reuse ? mis_reuse.data() : mis_local.data();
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
      uint32_t* const sel_bmp = sel_base + static_cast<int64_t>(req) * kWords;
      uint32_t* const mis_bmp = mis_base + static_cast<int64_t>(req) * kWords;
      for (int64_t w = 0; w < width; ++w) {
        const int32_t p = sel_row[w];
        if (p >= 0 && p < kMaxPages) {
          sel_bmp[p >> 5] |= 1u << (p & 31);
        }
        const int32_t m = rem_row[w];
        if (m >= 0 && m < kMaxPages) {
          mis_bmp[m >> 5] |= 1u << (m & 31);
        }
      }
    }
    const auto t_set = now_ns();
    // Emit sorted unique pages from the bitmaps, zeroing each word on the way
    // out so the next call starts from an all-zero buffer.
    for (int64_t r = 0; r < num_requests; ++r) {
      uint32_t* const sel_bmp = sel_base + r * kWords;
      uint32_t* const mis_bmp = mis_base + r * kWords;
      auto& sel_out = selected[r];
      auto& mis_out = missed[r];
      int64_t sel_count = 0, mis_count = 0;
      for (int64_t w = 0; w < kWords; ++w) {
        sel_count += __builtin_popcount(sel_bmp[w]);
        mis_count += __builtin_popcount(mis_bmp[w]);
      }
      sel_out.reserve(sel_count);
      mis_out.reserve(mis_count);
      for (int64_t w = 0; w < kWords; ++w) {
        uint32_t bits = sel_bmp[w];
        // Only the reuse arm needs the word cleared; in the control arm the
        // buffer is discarded, so zeroing it would charge that arm ~64 KiB of
        // stores per call that the pre-reuse code never paid.
        if (reuse) {
          sel_bmp[w] = 0u;
        }
        while (bits != 0u) {
          const int bit = __builtin_ctz(bits);
          sel_out.push_back(static_cast<int32_t>(w * 32 + bit));
          bits &= bits - 1u;
        }
        bits = mis_bmp[w];
        if (reuse) {
          mis_bmp[w] = 0u;
        }
        while (bits != 0u) {
          const int bit = __builtin_ctz(bits);
          mis_out.push_back(static_cast<int32_t>(w * 32 + bit));
          bits &= bits - 1u;
        }
      }
    }
    bitmaps_dirty = false;
    dbg_group_set = t_set - t0;
    dbg_group_emit = now_ns() - t_set;
  }
  // Report sub-phase breakdown alongside the existing self-timer. thread_local
  // rather than static: this block is not trace-gated, so a second admission
  // thread would otherwise race on the windows (see the Part B thread pool).
  {
    static thread_local PhaseStats s_allocs, s_copies, s_sync, s_group_set,
        s_group_emit, s_prologue, s_total;
    const int64_t total_ns = now_ns() - t_prologue0;
    s_allocs.add(dbg_allocs);
    s_copies.add(dbg_copies);
    s_sync.add(dbg_sync);
    s_group_set.add(dbg_group_set);
    s_group_emit.add(dbg_group_emit);
    s_prologue.add(dbg_prologue);
    s_total.add(total_ns);
    if (s_allocs.count % kTraceEvery == 0) {
      // `other` is the residual: total minus every timed segment. A large
      // residual means the cost is in something none of these names covers,
      // which is the failure mode this line exists to expose.
      const double other =
          s_total.p50_ms() - s_prologue.p50_ms() - s_allocs.p50_ms() -
          s_copies.p50_ms() - s_sync.p50_ms() - s_group_set.p50_ms() -
          s_group_emit.p50_ms();
      std::fprintf(stderr,
                   "ukv-admission d2h sub: n=%lld total=%.3fms "
                   "prologue=%.3fms (max %.3f) allocs=%.3fms copies=%.3fms "
                   "sync=%.3fms (max %.3f) group_set=%.3fms "
                   "group_emit=%.3fms (max %.3f) other=%.3fms\n",
                   static_cast<long long>(s_allocs.count), s_total.p50_ms(),
                   s_prologue.p50_ms(), s_prologue.max_ms(), s_allocs.p50_ms(),
                   s_copies.p50_ms(), s_sync.p50_ms(), s_sync.max_ms(),
                   s_group_set.p50_ms(), s_group_emit.p50_ms(),
                   s_group_emit.max_ms(), other);
      for (PhaseStats* s : {&s_allocs, &s_copies, &s_sync, &s_group_set,
                            &s_group_emit, &s_prologue, &s_total}) {
        s->reset_window();
      }
    }
  }
  return {std::move(selected), std::move(missed)};
}

// Parse a Linux cpulist ("0-95,192-287") into a CPU set. Returns false when
// the file is missing or unparseable.
inline bool read_cpulist(const std::string& path, cpu_set_t* out) {
  std::FILE* file = std::fopen(path.c_str(), "r");
  if (file == nullptr) {
    return false;
  }
  char buffer[4096] = {0};
  const size_t read = std::fread(buffer, 1, sizeof(buffer) - 1, file);
  std::fclose(file);
  if (read == 0) {
    return false;
  }
  CPU_ZERO(out);
  const char* cursor = buffer;
  while (*cursor != '\0') {
    char* end = nullptr;
    const long lo = std::strtol(cursor, &end, 10);
    if (end == cursor) {
      break;
    }
    long hi = lo;
    if (*end == '-') {
      cursor = end + 1;
      hi = std::strtol(cursor, &end, 10);
    }
    for (long cpu = lo; cpu <= hi && cpu < CPU_SETSIZE; ++cpu) {
      CPU_SET(static_cast<int>(cpu), out);
    }
    if (*end != ',') {
      break;
    }
    cursor = end + 1;
  }
  return CPU_COUNT(out) > 0;
}

// Affinity mask for the plan pool: the NUMA node that owns the admission
// thread's core, intersected with what the process is allowed to use.
//
// This matters more than it looks. The per-request namespace states are
// allocated by the admission thread, which is pinned to one core; this box has
// two NUMA nodes and the four TP ranks' admission cores straddle both. Left on
// the full process mask, half the pool threads land on the far node and every
// PageMap walk becomes a remote access — measured as a 2.4x inflation of the
// loop's total CPU time, which cancelled the parallel speedup outright.
inline bool admission_numa_mask(cpu_set_t* out) {
  const char* core_env = std::getenv("UNIFIED_KV_ADMISSION_CORE");
  if (core_env == nullptr || std::string(core_env) == "off") {
    return false;
  }
  int core = -1;
  try {
    core = std::stoi(core_env);
  } catch (const std::exception&) {
    return false;
  }
  if (core < 0) {
    return false;
  }
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(getpid(), sizeof(allowed), &allowed) != 0) {
    return false;
  }
  for (int node = 0; node < 64; ++node) {
    cpu_set_t node_cpus;
    const std::string path = "/sys/devices/system/node/node" +
                             std::to_string(node) + "/cpulist";
    if (!read_cpulist(path, &node_cpus)) {
      continue;
    }
    if (!CPU_ISSET(core, &node_cpus)) {
      continue;
    }
    CPU_ZERO(out);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (CPU_ISSET(cpu, &node_cpus) && CPU_ISSET(cpu, &allowed)) {
        CPU_SET(cpu, out);
      }
    }
    return CPU_COUNT(out) > 0;
  }
  return false;
}

// ---------------------------------------------------------------------------
// PlanPool
// ---------------------------------------------------------------------------

// Fixed worker pool for the per-request admission loop.
//
// admit_plan's body is O(batch): each request syncs its block row, touches its
// selected pages and plans its evictions against its OWN namespace state (the
// key includes request_id), victims come only from that request's resident set,
// and the result lands in its own output slot. Nothing crosses requests, so the
// loop parallelizes without changing its output — which matters because the
// P/D regression compares tokens exactly.
//
// Own pool rather than at::parallel_for: this runs on the admission background
// thread, and borrowing torch's intra-op pool there would contend with the main
// thread's own parallel regions. The pool is process-wide and outlives every
// caller, so a task never pays thread creation (the whole region is ~250us at
// bs=32, which a spawn per call would swallow).
class PlanPool {
 public:
  static PlanPool& instance() {
    static PlanPool pool(configured_threads());
    return pool;
  }

  // Parallel slots, counting the calling thread. 1 means "run inline".
  int slots() const { return 1 + static_cast<int>(threads_.size()); }

  // Run body(i, slot) for every i in [0, n). `slot` is a stable index in
  // [0, slots()) the body can use to reach per-thread scratch. Indices are
  // claimed atomically rather than block-partitioned: per-request cost varies
  // with prompt length, so a static split would leave slots idle.
  //
  // One caller at a time: the calling thread takes slot 0, so two concurrent
  // callers would both claim it. The only caller is admit_plan, which holds the
  // LRU lock across its parallel region, so admission lanes are already
  // mutually excluded here.
  void run(int64_t n, const std::function<void(int64_t, int)>& body) {
    if (n <= 0) {
      return;
    }
    if (threads_.empty() || n == 1) {
      for (int64_t i = 0; i < n; ++i) {
        body(i, 0);
      }
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      body_ = &body;
      n_ = n;
      next_.store(0, std::memory_order_relaxed);
      pending_ = static_cast<int>(threads_.size());
      error_ = nullptr;
      ++epoch_;
    }
    cv_.notify_all();
    consume(0);
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [this] { return pending_ == 0; });
    body_ = nullptr;
    if (error_ != nullptr) {
      std::exception_ptr error = error_;
      error_ = nullptr;
      std::rethrow_exception(error);
    }
  }

 private:
  // Opt-in. The per-request loop is genuinely independent and O(batch), but at
  // bs=32 it is only 10-19% of a task (~0.07-0.13ms of ~0.7ms) and the work is
  // memory-bound PageMap walking, so four slots buy 1.6-2.4x the total CPU
  // time rather than a 4x speedup; three alternating A/B batches put steady
  // tok/s inside the noise band either way. The knob stays for larger batches,
  // where Amdahl's ceiling and the per-slot working set both improve.
  static int configured_threads() {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_PLAN_THREADS");
    int threads = 1;
    if (env != nullptr) {
      try {
        threads = std::stoi(env);
      } catch (const std::exception&) {
        threads = 1;
      }
    }
    return std::max(1, threads);
  }

  explicit PlanPool(int threads) {
    // The admission thread pins itself to a single core (see
    // AdmissionWorker::run), and a thread inherits its creator's affinity
    // mask: without a reset every pool thread would land on that one core and
    // the parallel region would be pure overhead. Prefer the admission core's
    // NUMA node over the whole process mask so the per-request states stay
    // local; fall back to the process mask when the topology is unreadable.
    cpu_set_t mask;
    CPU_ZERO(&mask);
    bool have_mask = admission_numa_mask(&mask);
    if (!have_mask) {
      have_mask = sched_getaffinity(getpid(), sizeof(mask), &mask) == 0;
    }
    if (threads > 1) {
      std::fprintf(stderr,
                   "ukv-plan pool: %d slots, affinity %d cpus%s\n", threads,
                   have_mask ? CPU_COUNT(&mask) : 0,
                   have_mask ? "" : " (inherited)");
    }
    for (int i = 1; i < threads; ++i) {
      threads_.emplace_back([this, i, mask, have_mask] {
        if (have_mask) {
          sched_setaffinity(0, sizeof(mask), &mask);
        }
        pthread_setname_np(pthread_self(), "ukv-plan");
        worker(i);
      });
    }
  }

  ~PlanPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    for (std::thread& thread : threads_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
  }

  PlanPool(const PlanPool&) = delete;
  PlanPool& operator=(const PlanPool&) = delete;

  // Claim and run indices until the batch is exhausted. Errors are stashed for
  // the caller to rethrow; a throwing body must not take down a pool thread.
  void consume(int slot) {
    const std::function<void(int64_t, int)>* body = body_;
    const int64_t n = n_;
    for (;;) {
      const int64_t index = next_.fetch_add(1, std::memory_order_relaxed);
      if (index >= n) {
        return;
      }
      try {
        (*body)(index, slot);
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_ == nullptr) {
          error_ = std::current_exception();
        }
        next_.store(n, std::memory_order_relaxed);  // stop the other slots
        return;
      }
    }
  }

  void worker(int slot) {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this, &seen] { return stop_ || epoch_ != seen; });
        if (stop_) {
          return;
        }
        seen = epoch_;
      }
      consume(slot);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        --pending_;
      }
      done_cv_.notify_one();
    }
  }

  std::vector<std::thread> threads_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  const std::function<void(int64_t, int)>* body_ = nullptr;
  std::atomic<int64_t> next_{0};
  int64_t n_ = 0;
  int pending_ = 0;
  uint64_t epoch_ = 0;
  std::exception_ptr error_;
  bool stop_ = false;
};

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
  int64_t row_index = -1;
  int64_t row_length = 0;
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

// Dense page storage. Logical page ids are contiguous small integers
// ([0, logical_page_count), a ~740-entry range for a 12k-token prompt), so a
// hash map pays a hash per access to index what is already an array index.
// The cost showed up in three places on the admission thread's critical path:
// sync_row and touch walk every page of a row, and the victim sort's
// comparator hashed twice per comparison — O(n log n) hashes to order n
// pages. Indexing a vector removes all of them.
//
// Iteration order differs from the hash map's, which does not affect results:
// the victim ordering is a total order (last_access, frequency, page, block)
// and every other consumer either sorts or is order-independent.
class PageMap {
 public:
  bool contains(int64_t page) const {
    return page >= 0 && static_cast<size_t>(page) < present_.size() &&
           present_[page] != 0;
  }

  // Null when absent; callers must check. Mirrors find() != end().
  PageEntry* find(int64_t page) {
    return contains(page) ? &entries_[page] : nullptr;
  }
  const PageEntry* find(int64_t page) const {
    return contains(page) ? &entries_[page] : nullptr;
  }

  // Unchecked: only valid for a page the caller already knows is present.
  const PageEntry& at_unchecked(int64_t page) const { return entries_[page]; }

  void set(int64_t page, const PageEntry& entry) {
    if (page < 0) {
      return;
    }
    grow_to(page);
    if (present_[page] == 0) {
      present_[page] = 1;
      ++size_;
    }
    entries_[page] = entry;
  }

  void erase(int64_t page) {
    if (!contains(page)) {
      return;
    }
    present_[page] = 0;
    --size_;
  }

  void clear() {
    present_.assign(present_.size(), 0);
    size_ = 0;
  }

  int64_t size() const { return size_; }
  int64_t capacity_pages() const {
    return static_cast<int64_t>(present_.size());
  }

  // Reserve at least `pages` slots so a row walk never reallocates mid-loop.
  void reserve_pages(int64_t pages) {
    if (pages > 0) {
      grow_to(pages - 1);
    }
  }

  template <typename Fn>
  void for_each(Fn&& fn) const {
    for (size_t page = 0; page < present_.size(); ++page) {
      if (present_[page] != 0) {
        fn(static_cast<int64_t>(page), entries_[page]);
      }
    }
  }

 private:
  void grow_to(int64_t page) {
    const size_t needed = static_cast<size_t>(page) + 1;
    if (needed > present_.size()) {
      present_.resize(needed, 0);
      entries_.resize(needed);
    }
  }

  std::vector<PageEntry> entries_;
  std::vector<uint8_t> present_;
  int64_t size_ = 0;
};

// Reusable membership set over logical page ids, for the plan's scratch sets
// (selected / pinned / installed / evicted). Same reasoning as PageMap: the
// members are contiguous small integers, so a hash set pays a hash to answer
// what an array index answers. Two extra properties matter here:
//
//   * it is reused across calls, so the per-call construction of four hash
//     sets (measured as the largest single item inside plan_locked) becomes a
//     single O(1) reset;
//   * the reset is an epoch bump rather than a memset, so clearing does not
//     scale with the page capacity.
//
// Out-of-range and negative ids are simply not members, matching the hash
// set's behavior for ids that were never inserted.
class PageSet {
 public:
  void reset() {
    // Wrapping the epoch would alias stale stamps as members; on wrap, clear
    // the stamps so the new epoch starts from a clean slate.
    if (++epoch_ == 0) {
      std::fill(stamps_.begin(), stamps_.end(), 0u);
      epoch_ = 1;
    }
  }

  void insert(int64_t page) {
    if (page < 0) {
      return;
    }
    const size_t idx = static_cast<size_t>(page);
    if (idx >= stamps_.size()) {
      stamps_.resize(idx + 1, 0u);
    }
    stamps_[idx] = epoch_;
  }

  bool contains(int64_t page) const {
    if (page < 0) {
      return false;
    }
    const size_t idx = static_cast<size_t>(page);
    return idx < stamps_.size() && stamps_[idx] == epoch_;
  }

  void assign(const std::vector<int64_t>& pages) {
    reset();
    for (const int64_t page : pages) {
      insert(page);
    }
  }

 private:
  std::vector<uint32_t> stamps_;
  uint32_t epoch_ = 0;
};

// Victim key, materialized alongside the page so the comparator never reads
// the page table: a comparator that looks pages up costs two lookups per
// comparison, i.e. O(n log n) lookups to order n pages.
struct VictimCandidate {
  int64_t last_access;
  int64_t frequency;
  int64_t page;
  int64_t block_id;
};

inline bool victim_less(const VictimCandidate& a, const VictimCandidate& b) {
  return std::tie(a.last_access, a.frequency, a.page, a.block_id) <
         std::tie(b.last_access, b.frequency, b.page, b.block_id);
}

struct NsState {
  PageMap pages;
  // The protected set is always {0 .. protected_sink_count-1} u
  // {protected_tail_page}, so it is a range test rather than a container. It
  // used to be an unordered_set, which the two hottest loops in plan_state
  // queried once per element: the miss loop per non-resident miss and the
  // candidate build per resident page — ~120k hash lookups per step at bs=32
  // across 21 layers.
  int64_t protected_sink_count = 0;
  int64_t protected_tail_page = -1;
  bool is_protected(int64_t page) const {
    return page < protected_sink_count || page == protected_tail_page;
  }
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

  // Victim ordering, prebuilt off the critical path (see
  // prebuild_victim_orders). It holds every page the *static* criteria admit
  // as a victim -- resident, inside the prompt, not protected -- and is NOT
  // filtered by the step's selection, which is unknown when it is built. The
  // consumer skips selected entries as it pops, which yields the same sequence
  // as filtering before the sort: deleting elements from a sorted range leaves
  // the order of the rest unchanged.
  std::vector<VictimCandidate> victim_order;
  // Bumped by every mutation of `pages` that could invalidate the ordering
  // (sync_row's rebuild, commit). A prebuilt order is only usable while the
  // two match; recency bumps of *selected* pages are deliberately excluded,
  // since those entries are skipped anyway.
  int64_t pages_epoch = 0;
  int64_t victim_order_epoch = -1;
};

// Per-request bookkeeping that the admission worker postpones until after the
// staging->persistent copies are enqueued and copies_done is recorded, i.e.
// after the main thread's drain has been released. Both deferred pieces only
// bump recency, and nothing between the plan and that record reads recency:
// the remaps are already chosen, and the candidate ordering excludes selected
// pages by construction, so touching them cannot reorder it.
//
// `selected` / `miss` point into the caller's widened page lists, which outlive
// the deferred call inside one process() invocation.
struct DeferredPlanTail {
  NsState* state = nullptr;
  const std::vector<int64_t>* selected = nullptr;
  const std::vector<int64_t>* miss = nullptr;
  size_t tail_from = 0;
  int64_t access_step = 0;
};

class WorkerLru { public:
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
    NsState& state =
        states_[NsKey{request_id, request_generation, layer_name, group_idx}];
    sync_row_state(state, block_row, prompt_len, tokens_per_page, access_step);
  }

  // State-taking core. The namespace lookup is hoisted to the caller so a
  // batched admission resolves each request's state once instead of re-hashing
  // its (request_id, generation, layer_name, group) key in sync_row, touch and
  // plan separately — each hash walks two strings.
  void sync_row_state(NsState& state, const std::vector<int64_t>& block_row,
                      int64_t prompt_len, int64_t tokens_per_page,
                      int64_t access_step) {
    const int64_t row_len = static_cast<int64_t>(block_row.size());
    const int64_t prompt_pages = std::min<int64_t>(
        row_len, (std::max<int64_t>(0, prompt_len) + tokens_per_page - 1) /
                     tokens_per_page);
    // Fast-path accounting. sync_row costs ~82us per layer at bs=32, and the
    // whole point of the snapshot is to skip the row walk below; if the
    // snapshot rarely matches, that cost is a missing fast path rather than
    // inherent work. The counters separate the three reasons a call can miss,
    // because they call for different fixes: no snapshot at all (first sync of
    // a namespace), a row that genuinely changed, or a geometry change.
    if (admission_trace_enabled()) {
      static thread_local int64_t hits = 0, no_snap = 0, row_diff = 0,
                                 geom_diff = 0;
      // When the row differs, characterise HOW: a length change means the row
      // grew (decode appended a block), whereas an equal-length mismatch means
      // entries were rewritten. The first differing index localises it -- a
      // mismatch at the tail is growth, one in the middle is a patch the
      // snapshot mirror failed to track.
      static thread_local int64_t len_grew = 0, entries_diff = 0;
      static thread_local int64_t first_diff_sum = 0, diff_count_sum = 0;
      const bool geom_same = state.synced_prompt_len == prompt_len &&
                             state.synced_tokens_per_page == tokens_per_page;
      if (!state.has_snapshot) {
        ++no_snap;
      } else if (state.row_snapshot != block_row) {
        ++row_diff;
        if (state.row_snapshot.size() != block_row.size()) {
          ++len_grew;
        } else {
          ++entries_diff;
          const int64_t n = static_cast<int64_t>(block_row.size());
          int64_t first = -1, differing = 0;
          for (int64_t i = 0; i < n; ++i) {
            if (state.row_snapshot[i] != block_row[i]) {
              if (first < 0) first = i;
              ++differing;
            }
          }
          first_diff_sum += first;
          diff_count_sum += differing;
        }
      } else if (!geom_same) {
        ++geom_diff;
      } else {
        ++hits;
      }
      const int64_t calls = hits + no_snap + row_diff + geom_diff;
      if (calls % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-admission sync_row fast path: n=%lld hit=%.1f%% "
                     "| no_snapshot=%lld row_changed=%lld geometry=%lld "
                     "| grew=%lld rewritten=%lld avg_first_diff=%.0f "
                     "avg_ndiff=%.1f row_len=%lld\n",
                     static_cast<long long>(calls),
                     100.0 * static_cast<double>(hits) /
                         static_cast<double>(calls),
                     static_cast<long long>(no_snap),
                     static_cast<long long>(row_diff),
                     static_cast<long long>(geom_diff),
                     static_cast<long long>(len_grew),
                     static_cast<long long>(entries_diff),
                     entries_diff ? static_cast<double>(first_diff_sum) /
                                        static_cast<double>(entries_diff)
                                  : -1.0,
                     entries_diff ? static_cast<double>(diff_count_sum) /
                                        static_cast<double>(entries_diff)
                                  : 0.0,
                     static_cast<long long>(row_len));
        hits = no_snap = row_diff = geom_diff = 0;
        len_grew = entries_diff = first_diff_sum = diff_count_sum = 0;
      }
    }
    if (state.has_snapshot && state.row_snapshot == block_row &&
        state.synced_prompt_len == prompt_len &&
        state.synced_tokens_per_page == tokens_per_page) {
      // The row is a pure input to the resident mapping; an identical
      // snapshot means the mapping is already up to date.
      return;
    }

    state.prompt_logical_pages = prompt_pages;
    state.logical_page_count = row_len;
    state.protected_sink_count = std::min(protected_sink_pages_, prompt_pages);
    state.protected_tail_page = prompt_pages > 0 ? prompt_pages - 1 : -1;

    // Drop residency for pages the row no longer backs. Bounded by the
    // storage extent, not by the row: pages beyond row_len must go too.
    const int64_t resident_extent = state.pages.capacity_pages();
    for (int64_t page = 0; page < resident_extent; ++page) {
      if (!state.pages.contains(page)) {
        continue;
      }
      if (page >= row_len || block_row[page] < 0) {
        state.pages.erase(page);
      }
    }
    state.pages.reserve_pages(row_len);
    for (int64_t page = 0; page < row_len; ++page) {
      const int64_t block = block_row[page];
      if (block < 0) {
        continue;
      }
      PageEntry* entry = state.pages.find(page);
      if (entry == nullptr) {
        state.pages.set(page, PageEntry{block, access_step, 0});
      } else {
        // A changed block keeps the page's recency/frequency, matching the
        // reference's setdefault behavior.
        entry->block_id = block;
      }
    }
    state.row_snapshot = block_row;
    state.has_snapshot = true;
    state.synced_prompt_len = prompt_len;
    state.synced_tokens_per_page = tokens_per_page;
    // Reached only on the rebuild path, so any prebuilt victim ordering is now
    // stale (pages may have been added or dropped, and the protected range may
    // have moved).
    ++state.pages_epoch;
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
    touch_state(it->second, logical_page_ids, access_step);
  }

  static void touch_state(NsState& state,
                          const std::vector<int64_t>& logical_page_ids,
                          int64_t access_step) {
    for (const int64_t page : logical_page_ids) {
      PageEntry* entry = state.pages.find(page);
      if (entry == nullptr) {
        continue;
      }
      entry->last_access = access_step;
      entry->frequency += 1;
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
    auto it = states_.find(
        NsKey{request_id, request_generation, layer_name, group_idx});
    if (it == states_.end()) {
      return {{}, miss_page_ids};
    }
    return plan_state(it->second, request_id, request_generation, layer_name,
                      group_idx, miss_page_ids, selected_page_ids, access_step,
                      pinned_page_ids);
  }

  // State-taking core; see sync_row_state for why the lookup is hoisted. The
  // identity arguments are only stamped into the emitted remaps.
  //
  // want_fallback controls whether the unplannable pages are collected. Only
  // ~5 of the ~56 misses per request can be admitted (the pool holds no more
  // victims), so the fallback list is by far the larger output — and the
  // async worker never reads it.
  //
  // tail_from_out, when given, suppresses the tail loop and reports where it
  // would have started, so the caller can run it off the drain's critical path
  // (see DeferredPlanTail).
  std::pair<std::vector<RemapEntry>, std::vector<int64_t>> plan_state(
      NsState& state, const std::string& request_id,
      int64_t request_generation, const std::string& layer_name,
      int64_t group_idx, const std::vector<int64_t>& miss_page_ids,
      const std::vector<int64_t>& selected_page_ids, int64_t access_step,
      const std::vector<int64_t>& pinned_page_ids,
      bool want_fallback = true, size_t* tail_from_out = nullptr) {
    const bool ptrace = admission_trace_enabled();
    const int64_t tp0 = ptrace ? now_ns() : 0;
    int64_t ns_sets = 0, ns_build = 0, ns_sort = 0, ns_resort = 0;
    int64_t n_resorts = 0, n_pool = -1, n_skipped = 0;
    // Scratch membership sets, reused across calls. Per thread rather than per
    // WorkerLru: admit_plan runs its per-request loop on the PlanPool, and
    // PageSet's epoch trick requires a single user at a time, which
    // thread_local gives without any coordination. `selected` starts from the
    // caller's list and grows as pages are installed; the previous code built
    // one set and then deep-copied it purely to have a mutable version.
    static thread_local PageSet scratch_selected;
    static thread_local PageSet scratch_pinned;
    static thread_local PageSet scratch_installed;
    static thread_local PageSet scratch_evicted;
    PageSet& selected = scratch_selected;
    PageSet& pinned = scratch_pinned;
    PageSet& installed = scratch_installed;
    PageSet& evicted = scratch_evicted;
    selected.assign(selected_page_ids);
    pinned.assign(pinned_page_ids);
    installed.reset();
    evicted.reset();
    if (ptrace) {
      ns_sets = now_ns() - tp0;
    }

    // Victim ordering. The key is identical to the reference —
    // (last_access, frequency, page, block) — see VictimCandidate.
    //
    // Two production sites feed the same consumer: `state.victim_order`, built
    // off the critical path by prebuild_victim_orders, or an inline build into
    // thread-local scratch when no usable prebuild exists. Both hold every
    // statically eligible page and leave the selection filtering to the pop
    // loop, so the consumed sequence is identical either way.
    using Candidate = VictimCandidate;
    // Refresh a candidate's key in place after its page was touched; keys are
    // only stale for pages whose recency this call already bumped.
    const auto refresh_keys = [&state](std::vector<Candidate>::iterator first,
                                       std::vector<Candidate>::iterator last) {
      for (auto cand = first; cand != last; ++cand) {
        const PageEntry* entry = state.pages.find(cand->page);
        if (entry != nullptr) {
          cand->last_access = entry->last_access;
          cand->frequency = entry->frequency;
          cand->block_id = entry->block_id;
        }
      }
    };

    // Reused across calls for the same reason as the scratch PageSets above:
    // plan_state runs single-threaded on each PlanPool slot, and a fresh
    // vector here is one malloc per request per layer.
    static thread_local std::vector<Candidate> inline_candidates;
    // A prebuilt order is only valid while the resident set has not moved
    // under it, and only when no page is pinned: the prebuild cannot know a
    // future pinned set, and pinned pages must never be evicted.
    const bool use_prebuilt =
        state.victim_order_epoch == state.pages_epoch &&
        pinned_page_ids.empty();
    std::vector<Candidate>& candidates =
        use_prebuilt ? state.victim_order : inline_candidates;
    if (!use_prebuilt) {
      inline_candidates.clear();
    }
    size_t candidate_idx = 0;
    bool candidates_built = use_prebuilt;
    bool candidates_dirty = false;
    std::vector<RemapEntry> remaps;
    // The pool yields only a handful of victims per request in practice, so a
    // small reserve covers the common case without sizing to the miss list.
    remaps.reserve(std::min<size_t>(miss_page_ids.size(), 16));
    std::vector<int64_t> fallback;
    if (want_fallback) {
      fallback.reserve(miss_page_ids.size());
    }
    // Counts the one branch that couples the miss set to the victim ORDERING:
    // a miss page that is already resident bumps its own recency and dirties
    // the candidate sort. Everything else in this loop only consumes the
    // ordering. If this is rare, a victim ordering computed before the miss set
    // is known would almost always still be valid, which is what a
    // precompute-then-consume split would need.
    int64_t n_resident_miss = 0;
    // Index-based so the loop can hand the remaining misses to the fast tail
    // below the moment the candidate pool runs dry.
    const size_t n_miss = miss_page_ids.size();
    size_t mi = 0;
    for (; mi < n_miss; ++mi) {
      const int64_t page = miss_page_ids[mi];
      if (installed.contains(page)) {
        // A duplicate of a miss already planned above.
        continue;
      }
      PageEntry* entry = state.pages.find(page);
      if (entry != nullptr && !evicted.contains(page)) {
        ++n_resident_miss;
        entry->last_access = access_step;
        entry->frequency += 1;
        // The refreshed recency feeds later victim picks.
        candidates_dirty = candidates_built;
        continue;
      }
      if (pinned.contains(page)) {
        // Non-resident page with an uncommitted transaction: it may be
        // planned neither as an incoming page nor as a victim, matching the
        // Python reference. It stays transient until the transaction
        // resolves.
        if (want_fallback) {
          fallback.push_back(page);
        }
        installed.insert(page);
        continue;
      }
      if (page < 0 || page >= state.prompt_logical_pages ||
          state.is_protected(page)) {
        if (want_fallback) {
          fallback.push_back(page);
        }
        continue;
      }
      if (!candidates_built) {
        const int64_t tb0 = ptrace ? now_ns() : 0;
        build_victim_order(state, &pinned, candidates);
        const int64_t tb1 = ptrace ? now_ns() : 0;
        std::sort(candidates.begin(), candidates.end(), victim_less);
        candidates_built = true;
        if (ptrace) {
          ns_build = tb1 - tb0;
          ns_sort = now_ns() - tb1;
        }
      } else if (candidates_dirty) {
        const int64_t tr0 = ptrace ? now_ns() : 0;
        // Remaining candidates are still all eligible: exclusions are static
        // and consumed victims sit below candidate_idx. Their keys may be
        // stale (this call bumped some pages' recency), so refresh before
        // reordering — the comparator no longer reads the page table.
        refresh_keys(candidates.begin() + candidate_idx, candidates.end());
        std::sort(candidates.begin() + candidate_idx, candidates.end(),
                  victim_less);
        candidates_dirty = false;
        if (ptrace) {
          ns_resort += now_ns() - tr0;
          ++n_resorts;
        }
      }
      if (ptrace && n_pool < 0) {
        n_pool = static_cast<int64_t>(candidates.size());
      }
      // Pop the least-valuable page that this step is not reading. Entries that
      // are selected (or already evicted here) are skipped rather than removed,
      // so the prebuilt order survives into later requests untouched.
      int64_t victim_page = -1;
      while (candidate_idx < candidates.size()) {
        const int64_t cand = candidates[candidate_idx++].page;
        if (selected.contains(cand) || evicted.contains(cand) ||
            !state.pages.contains(cand)) {
          ++n_skipped;
          continue;
        }
        victim_page = cand;
        break;
      }
      if (victim_page < 0) {
        // Pool exhausted: nothing from here on can be admitted, so leave the
        // victim machinery behind and let the tail loop finish the list --
        // including this page, which it reclassifies from scratch.
        break;
      }
      const int64_t target_block_id = state.pages.at_unchecked(victim_page).block_id;
      remaps.push_back(RemapEntry{request_id, request_generation, layer_name,
                                  group_idx, victim_page, page,
                                  target_block_id});
      evicted.insert(victim_page);
      installed.insert(page);
      selected.insert(page);
    }
    // Fast tail. At bs=32 the miss list is ~56 pages but the pool offers only
    // ~5 victims, so ~50 of those iterations used to run the full branch chain
    // only to reach the same conclusion. Once the pool is dry the outcome is
    // fixed, and only two effects remain:
    //
    //   * a miss page that is already resident still bumps its own recency;
    //   * with want_fallback, every other page joins the fallback list, in the
    //     miss-list order -- all three of the original branches (pinned,
    //     protected/out-of-range, exhausted) pushed it, so the branch it would
    //     have taken does not change the result. Only `pinned` additionally
    //     marked the page installed.
    //
    // No resort is needed: it would run over the empty range above
    // candidate_idx. `evicted` is kept in the resident test rather than assumed
    // empty because plan() is also callable with caller-supplied page lists.
    //
    // With tail_from_out the loop is skipped entirely and its start index is
    // handed back; `resident_miss` in the trace then counts only the pages
    // before the break (zero in steady-state decode either way).
    if (tail_from_out != nullptr) {
      *tail_from_out = mi;
    } else {
      run_plan_tail(state, miss_page_ids, mi, access_step, pinned, installed,
                    evicted, want_fallback, fallback, n_resident_miss);
    }
    if (ptrace) {
      // thread_local: plan_state runs on every PlanPool slot, so a shared
      // window would be a data race on the sample vectors.
      static thread_local PhaseStats s_sets, s_build, s_sort, s_resort, s_nres,
          s_ncand, s_total, s_nmiss, s_nresident, s_nsel, s_npages, s_nskip;
      // candidates == |resident| - |resident n selected| - protected, so
      // candidates alone cannot say whether the pool is saturated by the
      // selection (a capacity shortfall) or merely churning. These two make
      // that comparison direct: with a shortfall, |resident| tracks
      // |selected| - miss.
      s_nsel.add(static_cast<int64_t>(selected_page_ids.size()));
      s_npages.add(state.pages.size());
      s_sets.add(ns_sets);
      s_build.add(ns_build);
      s_sort.add(ns_sort);
      s_resort.add(ns_resort);
      s_nres.add(n_resorts);
      s_ncand.add(n_pool < 0 ? 0 : n_pool);
      s_nskip.add(n_skipped);
      s_total.add(now_ns() - tp0);
      s_nmiss.add(static_cast<int64_t>(miss_page_ids.size()));
      s_nresident.add(n_resident_miss);
      if (s_sets.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-admission plan_locked: n=%lld total=%.3fms | "
                     "sets=%.3f build=%.3f sort=%.3f resort=%.3f | "
                     "resorts=%.1f pool=%.0f skipped=%.0f | miss=%.0f "
                     "resident_miss=%.0f | selected=%.0f resident=%.0f\n",
                     static_cast<long long>(s_sets.count), s_total.p50_ms(),
                     s_sets.p50_ms(), s_build.p50_ms(), s_sort.p50_ms(),
                     s_resort.p50_ms(), s_nres.p50_ms() * 1e6,
                     s_ncand.p50_ms() * 1e6, s_nskip.p50_ms() * 1e6,
                     s_nmiss.p50_ms() * 1e6,
                     s_nresident.p50_ms() * 1e6, s_nsel.p50_ms() * 1e6,
                     s_npages.p50_ms() * 1e6);
        for (PhaseStats* s : {&s_sets, &s_build, &s_sort, &s_resort, &s_nres,
                              &s_ncand, &s_total, &s_nmiss, &s_nresident,
                              &s_nsel, &s_npages, &s_nskip}) {
          s->reset_window();
        }
      }
    }
    return {std::move(remaps), std::move(fallback)};
  }

  // Every page the static criteria admit as a victim: resident, inside the
  // prompt, not protected, not pinned. Decode-growth pages (>=
  // prompt_logical_pages) exist only on the decode side and can never be
  // written back, so they are never eligible. Matches the Python reference.
  //
  // The step's selection is deliberately NOT applied here: the prebuild does
  // not know it, and the consumer skips selected entries as it pops, which
  // yields the same sequence.
  static void build_victim_order(const NsState& state, const PageSet* pinned,
                                 std::vector<VictimCandidate>& out) {
    out.clear();
    out.reserve(static_cast<size_t>(state.pages.size()));
    state.pages.for_each([&](int64_t page, const PageEntry& e) {
      if (page < state.prompt_logical_pages && !state.is_protected(page) &&
          (pinned == nullptr || !pinned->contains(page))) {
        out.push_back(
            VictimCandidate{e.last_access, e.frequency, page, e.block_id});
      }
    });
  }

 public:
  // Rebuilds each request's victim ordering so the next step's plan can pop
  // from it instead of scanning the page table on the critical path. Called by
  // the admission worker after commit_batch -- i.e. after the drain has been
  // released and after the last mutation of `pages` for this layer -- so the
  // recorded epoch stays valid until the next step's sync_row.
  void prebuild_victim_orders(const std::vector<DeferredPlanTail>& items) {
    if (items.empty()) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (const DeferredPlanTail& item : items) {
      if (item.state == nullptr) {
        continue;
      }
      NsState& state = *item.state;
      build_victim_order(state, nullptr, state.victim_order);
      std::sort(state.victim_order.begin(), state.victim_order.end(),
                victim_less);
      state.victim_order_epoch = state.pages_epoch;
    }
  }

 private:
  // Shared by the inline and the deferred path so the two cannot drift.
  static void run_plan_tail(NsState& state,
                            const std::vector<int64_t>& miss_page_ids,
                            size_t from, int64_t access_step,
                            const PageSet& pinned, PageSet& installed,
                            const PageSet& evicted, bool want_fallback,
                            std::vector<int64_t>& fallback,
                            int64_t& n_resident_miss) {
    const size_t n_miss = miss_page_ids.size();
    for (size_t mi = from; mi < n_miss; ++mi) {
      const int64_t page = miss_page_ids[mi];
      if (installed.contains(page)) {
        continue;
      }
      PageEntry* entry = state.pages.find(page);
      if (entry != nullptr && !evicted.contains(page)) {
        ++n_resident_miss;
        entry->last_access = access_step;
        entry->frequency += 1;
        continue;
      }
      if (want_fallback) {
        fallback.push_back(page);
        if (pinned.contains(page)) {
          installed.insert(page);
        }
      }
    }
  }

 public:
  // Runs the postponed touch + plan tail for one layer's batch. The admission
  // worker calls this after copies_done is recorded, so the work sits outside
  // the window the main thread's drain waits on.
  //
  // Order matters: touch before tail for each request, matching the inline
  // sequence. A resident miss page is also in `selected`, so both orderings
  // bump it twice (frequency += 2).
  void finish_deferred_plan(const std::vector<DeferredPlanTail>& items) {
    if (items.empty()) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    // The deferred tail never emits fallback (the worker path does not ask for
    // it) and the pages it reaches produced no remaps, so pinned / installed /
    // evicted membership is empty by construction. Empty scratch sets satisfy
    // run_plan_tail's signature without re-deriving them.
    static thread_local PageSet no_pinned;
    static thread_local PageSet no_installed;
    static thread_local PageSet no_evicted;
    no_pinned.reset();
    no_installed.reset();
    no_evicted.reset();
    std::vector<int64_t> unused_fallback;
    int64_t unused_resident = 0;
    for (const DeferredPlanTail& item : items) {
      if (item.state == nullptr) {
        continue;
      }
      if (item.selected != nullptr) {
        touch_state(*item.state, *item.selected, item.access_step);
      }
      if (item.miss != nullptr) {
        run_plan_tail(*item.state, *item.miss, item.tail_from,
                      item.access_step, no_pinned, no_installed, no_evicted,
                      /*want_fallback=*/false, unused_fallback,
                      unused_resident);
      }
    }
  }

 private:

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
  // Python-facing signature: no deferral, so the pybind arg list stays in
  // step with the bound overload.
  std::vector<AdmitPlanResult> admit_plan(
      const std::string& layer_name, int64_t group_idx,
      const std::vector<std::optional<std::string>>& request_ids,
      const std::optional<std::vector<int64_t>>& request_generations,
      const std::optional<std::vector<int64_t>>& prompt_lens,
      const std::vector<int64_t>& access_steps,
      const std::vector<std::vector<int64_t>>& block_rows,
      const std::vector<std::vector<int64_t>>& selected_by_req,
      const std::vector<std::vector<int64_t>>& miss_by_req,
      int64_t tokens_per_page, bool want_fallback = true,
      const std::optional<std::vector<std::vector<int64_t>>>& pinned_by_req =
          std::nullopt) {
    return admit_plan_with_deferred(
        layer_name, group_idx, request_ids, request_generations, prompt_lens,
        access_steps, block_rows, selected_by_req, miss_by_req,
        tokens_per_page, want_fallback, nullptr, pinned_by_req);
  }

  std::vector<AdmitPlanResult> admit_plan_with_deferred(
      const std::string& layer_name, int64_t group_idx,
      const std::vector<std::optional<std::string>>& request_ids,
      const std::optional<std::vector<int64_t>>& request_generations,
      const std::optional<std::vector<int64_t>>& prompt_lens,
      const std::vector<int64_t>& access_steps,
      const std::vector<std::vector<int64_t>>& block_rows,
      const std::vector<std::vector<int64_t>>& selected_by_req,
      const std::vector<std::vector<int64_t>>& miss_by_req,
      int64_t tokens_per_page, bool want_fallback = true,
      std::vector<DeferredPlanTail>* deferred = nullptr,
      const std::optional<std::vector<std::vector<int64_t>>>& pinned_by_req =
          std::nullopt) {
    const size_t n = request_ids.size();
    TORCH_CHECK(access_steps.size() == n && block_rows.size() == n &&
                    selected_by_req.size() == n && miss_by_req.size() == n,
                "per-request inputs must match request_ids length");
    TORCH_CHECK(
        !request_generations.has_value() || request_generations->size() == n,
        "request_generations must match request_ids length");
    TORCH_CHECK(!prompt_lens.has_value() || prompt_lens->size() == n,
                "prompt_lens must match request_ids length");
    TORCH_CHECK(!pinned_by_req.has_value() || pinned_by_req->size() == n,
                "pinned_by_req must match request_ids length");
    const std::vector<int64_t> no_pins;

    // CSR-dense bases span every ordinal, including id-less slots.
    std::vector<int64_t> slot_bases(n, 0);
    int64_t running = 0;
    for (size_t i = 0; i < n; ++i) {
      slot_bases[i] = running;
      running += static_cast<int64_t>(miss_by_req[i].size());
    }

    std::vector<AdmitPlanResult> results(n);
    if (deferred != nullptr) {
      deferred->assign(n, DeferredPlanTail{});
    }
    const bool trace = admission_trace_enabled();
    int64_t ns_lock = 0, ns_sync = 0, ns_touch = 0, ns_plan = 0;
    const int64_t t_lock0 = trace ? now_ns() : 0;
    if (tokens_per_page <= 0) {
      throw std::invalid_argument("tokens_per_page must be positive");
    }
    // mutex_ stays held across the parallel region below. The pool threads
    // never take it, so there is no deadlock, and every other entry point
    // (the synchronous driver, the pending-remap on_commit callback) remains
    // excluded exactly as it was when this loop ran inline.
    std::lock_guard<std::mutex> lock(mutex_);
    if (trace) {
      ns_lock = now_ns() - t_lock0;
    }
    // Serial pre-pass: resolve (and insert) every namespace state before the
    // parallel region, so the map itself is only ever mutated by one thread.
    // unordered_map is node-based, so these pointers survive later rehashes
    // even though none can happen here.
    std::vector<NsState*> state_of(n, nullptr);
    std::vector<int64_t> prompt_len_of(n, 0);
    for (size_t i = 0; i < n; ++i) {
      if (!request_ids[i].has_value()) {
        continue;
      }
      const int64_t generation =
          request_generations.has_value() ? (*request_generations)[i] : 0;
      state_of[i] = &states_[NsKey{*request_ids[i], generation, layer_name,
                                   group_idx}];
      prompt_len_of[i] =
          prompt_lens.has_value()
              ? (*prompt_lens)[i]
              : static_cast<int64_t>(block_rows[i].size()) * tokens_per_page;
    }

    PlanPool& pool = PlanPool::instance();
    // Trace timers accumulate per slot and reduce below: a shared counter
    // would be a data race. Padded to a cache line — three int64 per slot
    // would otherwise pack several slots into one line and turn every timer
    // update into cross-core ping-pong, which measured as a 2.5x inflation of
    // the loop's total CPU time and made the parallel arm look like a loss.
    struct alignas(64) SlotTimers {
      int64_t sync_ns = 0;
      int64_t touch_ns = 0;
      int64_t plan_ns = 0;
    };
    std::vector<SlotTimers> slot_ns(static_cast<size_t>(pool.slots()));
    if (trace) {
      // Which (layer, group) pairs exist, and how many distinct groups. Layers
      // that share a group share ONE block table, so a layer would then see the
      // row rewritten by its group-siblings between its own syncs -- which is
      // the leading explanation for the 97% snapshot-miss rate (the diff is 3x
      // what one layer's own remaps account for). Printed once per layer.
      static std::mutex seen_mutex;
      static std::set<std::pair<std::string, int64_t>> seen;
      static std::set<int64_t> groups;
      std::lock_guard<std::mutex> lock(seen_mutex);
      if (seen.emplace(layer_name, group_idx).second) {
        groups.insert(group_idx);
        std::fprintf(stderr,
                     "ukv-admission layer/group map: layer=%s group=%lld "
                     "| distinct_layers=%zu distinct_groups=%zu\n",
                     layer_name.c_str(), static_cast<long long>(group_idx),
                     seen.size(), groups.size());
      }
    }
    pool.run(static_cast<int64_t>(n), [&](int64_t idx, int slot) {
      const size_t i = static_cast<size_t>(idx);
      NsState* const state = state_of[i];
      if (state == nullptr) {
        return;
      }
      const std::string& request_id = *request_ids[i];
      const int64_t generation =
          request_generations.has_value() ? (*request_generations)[i] : 0;
      const int64_t access_step = access_steps[i];
      const int64_t t0 = trace ? now_ns() : 0;
      sync_row_state(*state, block_rows[i], prompt_len_of[i], tokens_per_page,
                     access_step);
      const int64_t t1 = trace ? now_ns() : 0;
      // touch only bumps recency of pages in `selected`, and the victim
      // ordering excludes exactly those pages -- so deferring it past the
      // drain release cannot change the plan below.
      if (deferred == nullptr) {
        touch_state(*state, selected_by_req[i], access_step);
      }
      const int64_t t2 = trace ? now_ns() : 0;
      size_t tail_from = 0;
      auto [remaps, fallback] =
          plan_state(*state, request_id, generation, layer_name, group_idx,
                     miss_by_req[i], selected_by_req[i], access_step,
                     pinned_by_req.has_value() ? (*pinned_by_req)[i] : no_pins,
                     want_fallback,
                     deferred != nullptr ? &tail_from : nullptr);
      if (deferred != nullptr) {
        (*deferred)[i] = DeferredPlanTail{state, &selected_by_req[i],
                                          &miss_by_req[i], tail_from,
                                          access_step};
      }
      // Sensitivity control (see plan_repeat): amplify the plan phase without
      // changing the result. Off by default.
      for (int64_t rep = plan_repeat(); rep > 1; --rep) {
        plan_state(*state, request_id, generation, layer_name, group_idx,
                   miss_by_req[i], selected_by_req[i], access_step,
                   pinned_by_req.has_value() ? (*pinned_by_req)[i] : no_pins,
                   /*want_fallback=*/false);
      }
      if (trace) {
        SlotTimers& acc = slot_ns[static_cast<size_t>(slot)];
        const int64_t t3 = now_ns();
        acc.sync_ns += t1 - t0;
        acc.touch_ns += t2 - t1;
        acc.plan_ns += t3 - t2;
      }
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
    });
    if (trace) {
      for (const SlotTimers& acc : slot_ns) {
        ns_sync += acc.sync_ns;
        ns_touch += acc.touch_ns;
        ns_plan += acc.plan_ns;
      }
    }
    if (trace) {
      static thread_local PhaseStats s_lock, s_sync, s_touch, s_plan;
      s_lock.add(ns_lock);
      s_sync.add(ns_sync);
      s_touch.add(ns_touch);
      s_plan.add(ns_plan);
      if (s_lock.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-admission plan sub: n=%lld lock=%.3fms "
                     "sync_row=%.3fms touch=%.3fms plan=%.3fms\n",
                     static_cast<long long>(s_lock.count), s_lock.p50_ms(),
                     s_sync.p50_ms(), s_touch.p50_ms(), s_plan.p50_ms());
        for (PhaseStats* s : {&s_lock, &s_sync, &s_touch, &s_plan}) {
          s->reset_window();
        }
      }
    }
    return results;
  }

 private:
  void commit_locked(const std::vector<RemapEntry>& remaps,
                     int64_t access_step) {
    // Reconciliation counters. sync_row sees ~80 entries differ per row per
    // step while the remap count says only ~25 should, so either commit is
    // mirroring fewer entries than it is given (state_missing / out_of_range
    // drop the mirror) or the two are counting different things. These make the
    // comparison direct: mirrored should equal 2x committed.
    const bool ctrace = admission_trace_enabled();
    static thread_local int64_t c_remaps = 0, c_state_missing = 0,
                               c_no_snapshot = 0, c_out_of_range = 0,
                               c_mirrored = 0;
    for (const RemapEntry& remap : remaps) {
      if (ctrace) ++c_remaps;
      auto it = states_.find(NsKey{remap.request_id, remap.request_generation,
                                   remap.layer_name, remap.group_idx});
      if (it == states_.end()) {
        if (ctrace) ++c_state_missing;
        continue;
      }
      NsState& state = it->second;
      state.pages.erase(remap.victim_logical_page_id);
      const PageEntry* existing = state.pages.find(remap.logical_page_id);
      const int64_t frequency =
          existing != nullptr ? existing->frequency + 1 : 1;
      state.pages.set(remap.logical_page_id,
                      PageEntry{remap.target_block_id, access_step, frequency});
      state.version += 1;
      // The resident set moved, so a prebuilt victim ordering no longer
      // describes it.
      ++state.pages_epoch;
      if (state.has_snapshot) {
        const int64_t len = static_cast<int64_t>(state.row_snapshot.size());
        // Mirror the block-table patch into the snapshot so the next
        // sync_row can still skip the full reconciliation.
        if (0 <= remap.victim_logical_page_id &&
            remap.victim_logical_page_id < len && 0 <= remap.logical_page_id &&
            remap.logical_page_id < len) {
          state.row_snapshot[remap.victim_logical_page_id] = kRemotePageBlockId;
          state.row_snapshot[remap.logical_page_id] = remap.target_block_id;
          if (ctrace) c_mirrored += 2;
        } else {
          if (ctrace) ++c_out_of_range;
          state.has_snapshot = false;
        }
      } else if (ctrace) {
        ++c_no_snapshot;
      }
    }
    if (ctrace && c_remaps >= kTraceEvery * 10) {
      std::fprintf(stderr,
                   "ukv-admission commit mirror: remaps=%lld mirrored=%lld "
                   "(expect 2x remaps) | state_missing=%lld no_snapshot=%lld "
                   "out_of_range=%lld\n",
                   static_cast<long long>(c_remaps),
                   static_cast<long long>(c_mirrored),
                   static_cast<long long>(c_state_missing),
                   static_cast<long long>(c_no_snapshot),
                   static_cast<long long>(c_out_of_range));
      c_remaps = c_state_missing = c_no_snapshot = c_out_of_range =
          c_mirrored = 0;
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
    state.pages.for_each([&](int64_t page, const PageEntry& entry) {
      logical_to_block[py::int_(page)] = py::int_(entry.block_id);
      last_access_step[py::int_(page)] = py::int_(entry.last_access);
      frequency[py::int_(page)] = py::int_(entry.frequency);
    });
    py::dict out;
    out["logical_to_block"] = std::move(logical_to_block);
    out["last_access_step"] = std::move(last_access_step);
    out["frequency"] = std::move(frequency);
    // Materialized on demand: the state stores the range, not the set.
    std::unordered_set<int64_t> protected_pages;
    for (int64_t page = 0; page < state.protected_sink_count; ++page) {
      protected_pages.insert(page);
    }
    if (state.protected_tail_page >= 0) {
      protected_pages.insert(state.protected_tail_page);
    }
    out["protected_pages"] = py::cast(protected_pages);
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
// main thread only pays one queue handoff per layer. The main thread's single
// synchronization point is wait_result, called when the next layer's fetch
// needs the staging arena handed over.
//
// Ordering into the staged copies. The copies read the staging arena, so the
// edge they need is "the peer fetch landed" — NOT "the attention that also
// reads staging finished". Both are readers of the same bytes; ordering one
// behind the other is a false dependency that stalls the copies by a full
// layer. The real edge cannot be a CUDA event: the arena is filled by the
// peer process's persistent kernel over IPC, which sits on no stream of ours
// and never exits, so completion is only observable by polling the shared
// completion_seq word. The worker therefore spins for it on its own stream
// (fetch_landed_fn, borrowed from the peer-fetch extension) and the two
// readers proceed concurrently.
//
// The consumed event remains the fallback for callers that supply no fetch
// identity (unit-test doubles, non-peer-fetch providers), where attention
// completion is the only edge available.
//
// inputs_ready (selection kernels queued) still orders the grouping D2H.
// Reuse of an arena partition by a later layer is ordered by the main
// thread's cudaStreamWaitEvent on the per-partition copies_done event, so
// relaxing the edge above cannot let a fetch overwrite bytes still being
// copied.
// NVTX range annotations for the admission worker thread. The functions are
// resolved lazily via dlopen/dlsym: weak-undefined references would let the
// linker relax the guard to a constant false (LE relaxation drops the dynamic
// relocation), which silently compiles every marker out on modern binutils.
// libnvtx3interop is probed with RTLD_NOLOAD first so the markers only ever
// activate when a profiler (or DT_NEEDED) already pulled the library in.
// The dl* prototypes are redeclared with default visibility because this TU
// builds with -fvisibility=hidden, which would otherwise mark the imports
// hidden and make them unresolvable at link time.
extern "C" {
__attribute__((visibility("default"))) void* dlopen(const char*, int);
__attribute__((visibility("default"))) void* dlsym(void*, const char*);
}
#ifndef RTLD_NOW
#define RTLD_NOW 2
#endif
#ifndef RTLD_NOLOAD
#define RTLD_NOLOAD 4
#endif

using UkvNvtxPushFn = unsigned int (*)(const char*);
using UkvNvtxPopFn = unsigned int (*)(void);

static UkvNvtxPushFn nvtx_push_fn = nullptr;
static UkvNvtxPopFn nvtx_pop_fn = nullptr;

static bool ukv_nvtx_resolve() {
  static bool resolved = [] {
    void* handle = dlopen("libnvtx3interop.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (handle == nullptr) {
      handle = dlopen("libnvtx3interop.so.1", RTLD_NOW);
    }
    if (handle == nullptr) {
      return false;
    }
    nvtx_push_fn = reinterpret_cast<UkvNvtxPushFn>(
        dlsym(handle, "nvtxRangePushA"));
    nvtx_pop_fn =
        reinterpret_cast<UkvNvtxPopFn>(dlsym(handle, "nvtxRangePop"));
    return nvtx_push_fn != nullptr && nvtx_pop_fn != nullptr;
  }();
  return resolved;
}

static inline void ukv_nvtx_push(const char* name) {
  if (ukv_nvtx_resolve()) nvtx_push_fn(name);
}
static inline void ukv_nvtx_pop() {
  if (ukv_nvtx_resolve()) nvtx_pop_fn();
}

#define UKV_NVTX_PUSH(name) ukv_nvtx_push(name)
#define UKV_NVTX_POP() ukv_nvtx_pop()

class AdmissionWorker {
 public:
  // Signature of the borrowed peer-fetch waiter (see the header comment):
  // enqueue a completion_seq spin for `fetch_seq` on `stream_ptr`.
  using FetchLandedFn = void (*)(int64_t control_ptr, int64_t fetch_seq,
                                 int64_t timeout_iters, int64_t stream_ptr);

  // Signature of the borrowed device-grouping launcher. Also published by the
  // peer-fetch extension, for the same reason: that module owns the kernels and
  // this one is a separate .so that cannot link it. Raw pointers, not
  // at::Tensor, so the two builds are not coupled to an identical ATen ABI.
  //
  // The out_* pointers receive DEVICE addresses into the peer-fetch module's
  // buffer ring, valid until that ring wraps (4 calls). Returns 0 on success.
  using GroupPagesFn = int (*)(const int32_t* page_ids,
                               const int32_t* remote_pages,
                               const bool* is_valid,
                               const int32_t* token_to_request, int num_tokens,
                               int width, int num_requests, int device_index,
                               int64_t stream_ptr,
                               const int32_t** out_selected_offsets,
                               const int32_t** out_selected_pages,
                               const int32_t** out_miss_offsets,
                               const int32_t** out_miss_pages);

  // Number of admission lanes. One thread, queue, and CUDA stream per staging
  // arena partition, so consecutive layers' admissions run concurrently
  // instead of queueing behind a single server whose service time (824us at
  // bs=32) exceeded the main thread's per-layer cost (680us) and therefore set
  // the pipeline's throughput.
  //
  // Cross-partition ordering is not a correctness requirement: partition p's
  // grouping D2H reads only partition p's staging bytes, and each layer's
  // copies target its own persistent cache, so the single stream's implicit
  // layer-to-layer ordering carried no dependency. Reuse of partition p by a
  // later layer stays ordered by the main thread's wait on p's copies-done
  // event, which a per-partition stream keeps recording in program order
  // exactly as the shared stream did.
  //
  // 1 (the default) reproduces the single-worker control flow verbatim: one
  // lane, the same stream, the same pin target.
  static int configured_lanes() {
    static const int lanes = [] {
      const char* env = std::getenv("UNIFIED_KV_ADMISSION_WORKERS");
      if (env == nullptr) {
        return 1;
      }
      int value = 1;
      try {
        value = std::stoi(env);
      } catch (const std::exception&) {
        return 1;
      }
      return std::max(1, std::min(value, 8));
    }();
    return lanes;
  }

  // `fetch_landed_addr` is the address the peer-fetch extension published via
  // completion_waiter_address(); zero (or an unset waiter) keeps every task on
  // the consumed-event fallback. `group_pages_addr` likewise comes from
  // group_pages_waiter_address(); zero keeps the host-side bitmap grouping.
  explicit AdmissionWorker(WorkerLru* lru, int64_t fetch_landed_addr = 0,
                           int64_t group_pages_addr = 0)
      : lru_(lru),
        fetch_landed_fn_(reinterpret_cast<FetchLandedFn>(fetch_landed_addr)),
        group_pages_fn_(reinterpret_cast<GroupPagesFn>(group_pages_addr)) {
    if (lru == nullptr) {
      throw std::invalid_argument("AdmissionWorker requires a WorkerLru");
    }
    const int lanes = configured_lanes();
    lanes_.reserve(static_cast<size_t>(lanes));
    for (int i = 0; i < lanes; ++i) {
      // unique_ptr, so the Lane a thread holds by reference keeps its address
      // when the vector grows.
      lanes_.push_back(std::make_unique<Lane>());
      Lane* lane = lanes_.back().get();
      lane->index = i;
      lane->thread = std::thread([this, lane] { run(*lane); });
    }
  }

  ~AdmissionWorker() {
    auto stop_and_join = [this] {
      try {
        shutdown();
      } catch (...) {
        // An unretired plan owns a self-reference, so destroying this worker
        // cannot release its GPU inputs after a fatal CUDA failure.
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
              int64_t tokens_per_page, int64_t num_requests,
              int64_t staging_slot_base, int64_t staging_partition,
              at::Tensor block_table_cpu,
              at::Tensor block_table_gpu, at::Tensor block_table_row_lens,
              py::object row_index_map, py::object mirror_requests,
              py::object on_complete, int64_t control_ptr, int64_t fetch_seq) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      TORCH_CHECK(!stop_, "admission worker stopped");
    }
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
    task->tokens_per_page = tokens_per_page;
    task->num_requests = num_requests;
    task->staging_slot_base = staging_slot_base;
    task->staging_partition = staging_partition;
    // Only usable together, and only when the peer-fetch waiter resolved.
    if (fetch_landed_fn_ != nullptr && control_ptr != 0) {
      task->control_ptr = control_ptr;
      task->fetch_seq = fetch_seq;
    }
    task->block_table_cpu = std::move(block_table_cpu);
    task->block_table_gpu = std::move(block_table_gpu);
    task->block_table_row_lens = std::move(block_table_row_lens);
    // Resolve row indices under the GIL: the dict maps request_id -> row.
    if (!row_index_map.is_none()) {
      task->row_indices.reserve(request_ids.size());
      for (const auto& rid : task->request_ids) {
        if (rid.has_value()) {
          py::object row = row_index_map.attr("__getitem__")(*rid);
          task->row_indices.push_back(row.cast<int64_t>());
        } else {
          task->row_indices.push_back(-1);
        }
      }
    } else {
      task->row_indices.assign(request_ids.size(), -1);
    }
    // Steal the pybind reference (submit runs with the GIL held). With the
    // replay deferred to the main thread the worker never touches the mirror,
    // so no reference is taken at all: acquiring the GIL merely to drop one
    // would reintroduce exactly the contention the deferral removes.
    if (!mirror_requests.is_none() && !mirror_replay_deferred_ &&
        mirror_replay_enabled()) {
      task->mirror_requests = mirror_requests.release().ptr();
    }
    task->wants_mirror_replay =
        !mirror_requests.is_none() && mirror_replay_enabled();
    // Same steal for the completion callback: invoked on the worker thread
    // under a fresh GIL once the copies are known complete (drain offload).
    if (!on_complete.is_none()) {
      task->on_complete = on_complete.release().ptr();
    }
    task->inputs_ready = take_marked_inputs_ready(task->layer_name);
    if (task->inputs_ready == nullptr) {
      // No early mark for this layer: record the edge here, as before. The
      // event still comes from the ring, so nothing is created or destroyed
      // per task on either path.
      task->inputs_ready = next_ring_event();
      const c10::cuda::CUDAGuard guard(task->page_ids.device());
      record(task->inputs_ready);
      marks_self_recorded_.fetch_add(1, std::memory_order_relaxed);
    } else {
      marks_claimed_.fetch_add(1, std::memory_order_relaxed);
    }
    std::unique_lock<std::mutex> lock(mutex_);
    if (stop_) {
      lock.unlock();
      // submit still holds the GIL; release stolen references outside mutex_.
      Py_XDECREF(task->mirror_requests);
      task->mirror_requests = nullptr;
      Py_XDECREF(task->on_complete);
      task->on_complete = nullptr;
      throw std::runtime_error("admission worker stopped");
    }
    inflight_[tag] = task;
    if (admission_trace_enabled()) {
      task->submit_ns = now_ns();
    }
    // Route by arena partition, so a partition's tasks always land on the same
    // lane (hence the same stream) and never overtake each other. The arena
    // rotates strictly and a partition with a pending task is rejected, so a
    // lane never holds two tasks for one partition anyway.
    Lane& lane = *lanes_[static_cast<size_t>(
        std::max<int64_t>(0, task->staging_partition) %
        static_cast<int64_t>(lanes_.size()))];
    lane.queue.push_back(std::move(task));
    cv_.notify_all();
  }

  void submit_plan(
      int64_t tag, at::Tensor page_ids, at::Tensor remote_pages,
      at::Tensor token_to_req, at::Tensor is_valid, std::string layer_name,
      int64_t group_idx,
      std::vector<std::optional<std::string>> request_ids,
      std::optional<std::vector<int64_t>> request_generations,
      std::optional<std::vector<int64_t>> prompt_lens,
      std::vector<int64_t> access_steps, int64_t tokens_per_page,
      int64_t num_requests, int64_t staging_partition,
      const at::Tensor& block_table_cpu,
      const at::Tensor& block_table_row_lens, const py::object& row_index_map,
      std::optional<std::vector<std::vector<int64_t>>> pinned_by_req) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      check_plan_tag_locked(tag);
    }
    const size_t n = request_ids.size();
    TORCH_CHECK(num_requests >= 0 && static_cast<size_t>(num_requests) == n,
                "request_ids must have num_requests entries");
    TORCH_CHECK(access_steps.size() == n &&
                    (!request_generations.has_value() ||
                     request_generations->size() == n) &&
                    (!prompt_lens.has_value() || prompt_lens->size() == n) &&
                    (!pinned_by_req.has_value() || pinned_by_req->size() == n),
                "per-request metadata must match request_ids length");
    TORCH_CHECK(block_table_cpu.defined() && block_table_cpu.device().is_cpu() &&
                    block_table_cpu.scalar_type() == at::kInt &&
                    block_table_cpu.dim() == 2 &&
                    block_table_cpu.layout() == at::kStrided &&
                    block_table_cpu.stride(1) == 1,
                "block_table_cpu must be a CPU int32 2D table with row stride 1");
    TORCH_CHECK(block_table_row_lens.defined() &&
                    block_table_row_lens.device().is_cpu() &&
                    block_table_row_lens.scalar_type() == at::kInt &&
                    block_table_row_lens.dim() == 1 &&
                    block_table_row_lens.layout() == at::kStrided &&
                    block_table_row_lens.size(0) == block_table_cpu.size(0),
                "block_table_row_lens must be CPU int32 with one length per row");
    TORCH_CHECK(py::isinstance<py::dict>(row_index_map),
                "row_index_map must be a request-id to row-index dict");
    TORCH_CHECK(page_ids.defined() && page_ids.is_cuda(),
                "plan detection inputs must be CUDA tensors");
    for (const at::Tensor* input :
         {&page_ids, &remote_pages, &token_to_req, &is_valid}) {
      TORCH_CHECK(input->defined() && input->device() == page_ids.device() &&
                      input->layout() == at::kStrided,
                  "plan detection inputs must be strided tensors "
                  "on one CUDA device");
    }
    TORCH_CHECK(page_ids.numel() == remote_pages.numel() &&
                    token_to_req.numel() == is_valid.numel() &&
                    (token_to_req.numel() == 0 ||
                     page_ids.numel() % token_to_req.numel() == 0),
                "plan detection input element counts do not match");

    auto task = std::make_shared<AdmissionTask>();
    task->kind = TaskKind::PLAN_ONLY;
    task->tag = tag;
    task->page_ids = std::move(page_ids);
    task->remote_pages = std::move(remote_pages);
    task->token_to_req = std::move(token_to_req);
    task->is_valid = std::move(is_valid);
    task->layer_name = std::move(layer_name);
    task->group_idx = group_idx;
    task->request_ids = std::move(request_ids);
    task->request_generations = std::move(request_generations);
    task->prompt_lens = std::move(prompt_lens);
    task->access_steps = std::move(access_steps);
    task->pinned_by_req = std::move(pinned_by_req);
    task->tokens_per_page = tokens_per_page;
    task->num_requests = num_requests;
    task->staging_partition = staging_partition;
    task->row_indices.assign(n, -1);
    task->row_lengths.assign(n, 0);
    task->block_rows.resize(n);
    const py::dict rows = py::reinterpret_borrow<py::dict>(row_index_map);
    const int32_t* const table = block_table_cpu.const_data_ptr<int32_t>();
    const int32_t* const lengths =
        block_table_row_lens.const_data_ptr<int32_t>();
    std::set<std::pair<std::string, int64_t>> identities;
    for (size_t i = 0; i < n; ++i) {
      if (!task->request_ids[i].has_value()) {
        continue;  // Preserve this ordinal in the grouping and CSR bases.
      }
      const std::string& rid = *task->request_ids[i];
      const int64_t generation = task->request_generations.has_value()
                                     ? (*task->request_generations)[i]
                                     : 0;
      TORCH_CHECK(identities.emplace(rid, generation).second,
                  "duplicate request namespace in plan batch");
      TORCH_CHECK(rows.contains(rid), "row_index_map is missing request ", rid);
      const py::object row = rows[py::str(rid)];
      TORCH_CHECK(py::isinstance<py::int_>(row),
                  "row_index_map values must be integers");
      const int64_t row_index = row.cast<int64_t>();
      TORCH_CHECK(row_index >= 0 && row_index < block_table_cpu.size(0),
                  "row_index_map row is out of range");
      const int64_t length =
          lengths[row_index * block_table_row_lens.stride(0)];
      TORCH_CHECK(length >= 0 && length <= block_table_cpu.size(1),
                  "block table row length is out of range");
      task->row_indices[i] = row_index;
      task->row_lengths[i] = length;
      if (length > 0) {
        const int32_t* const begin =
            table + row_index * block_table_cpu.stride(0);
        task->block_rows[i].assign(begin, begin + length);
      }
    }
    // Only vectors escape this GIL-held snapshot; the worker never receives
    // references to the live CPU table, lengths, or Python row map.
    const c10::cuda::CUDAGuard guard(task->page_ids.device());
    task->inputs_ready = take_marked_inputs_ready(task->layer_name);
    if (task->inputs_ready == nullptr) {
      task->inputs_ready = next_ring_event();
      record(task->inputs_ready);
      marks_self_recorded_.fetch_add(1, std::memory_order_relaxed);
    } else {
      marks_claimed_.fetch_add(1, std::memory_order_relaxed);
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      check_plan_tag_locked(tag);
      Lane& lane = *lanes_[static_cast<size_t>(
          std::max<int64_t>(0, staging_partition) %
          static_cast<int64_t>(lanes_.size()))];
      // No potentially throwing operation follows a successful enqueue.
      // Keep our local reference until after unlocking on either outcome.
      plans_.emplace(tag, task);
      try {
        lane.queue.push_back(task);
      } catch (...) {
        plans_.erase(tag);
        throw;
      }
      last_plan_tag_ = tag;
      task->submit_ns = admission_trace_enabled() ? now_ns() : 0;
    }
    cv_.notify_all();
  }

  std::vector<AdmitPlanResult> wait_plan(int64_t tag) {
    auto task = consume_plan(tag);
    if (task->plan_error != nullptr) {
      std::rethrow_exception(task->plan_error);
    }
    return std::move(task->plan_results);
  }

  void discard_plan(int64_t tag) {
    // Cleanup must not mask an attention/fetch error with a retired planning
    // error. Unknown tags and unretired inputs still fail in consume_plan.
    auto task = consume_plan(tag);
  }

  bool has_plan(int64_t tag) {
    std::lock_guard<std::mutex> lock(mutex_);
    return plans_.count(tag) != 0;
  }

  int64_t plan_completed_count() const {
    return plan_completed_count_.load(std::memory_order_relaxed);
  }

  int64_t plan_worker_tid() const {
    return plan_worker_tid_.load(std::memory_order_relaxed);
  }

  void pause_plans_for_test(bool paused) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      plans_paused_ = paused;
    }
    cv_.notify_all();
  }

  void wait_plan_started_for_test(int64_t tag) {
    std::unique_lock<std::mutex> lock(mutex_);
    TORCH_CHECK(plans_.count(tag) != 0, "unknown or consumed plan tag ", tag);
    cv_.wait(lock, [&] {
      auto it = plans_.find(tag);
      return it == plans_.end() || it->second->plan_started;
    });
    TORCH_CHECK(plans_.count(tag) != 0, "unknown or consumed plan tag ", tag);
  }

  void shutdown() {
    // Every caller (including the destructor) releases the GIL before join.
    std::lock_guard<std::mutex> join_lock(shutdown_mutex_);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& lane : lanes_) {
      if (lane->thread.joinable()) {
        lane->thread.join();
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& item : plans_) {
      TORCH_CHECK(item.second->inputs_retired,
                  "plan inputs not retired after shutdown; retain plan tag ",
                  item.first);
    }
  }

  // Record the grouping D2H's ordering edge NOW, on the caller's stream.
  //
  // The D2H only consumes the miss-detection outputs, but submit() runs after
  // the peer-fetch publish has queued four more kernels (mark / count /
  // publish / map_staging_token_indices). Recording the edge in submit()
  // therefore made the worker wait out ~46us of GPU work per layer that it has
  // no dependency on. Called right after the detect kernel is queued, this
  // pulls the edge back to the actual dependency.
  //
  // Marking without a following submit() is harmless: the next mark simply
  // takes the next ring slot and the stale one is never waited on. The layer
  // name scopes the mark so a submit() can never adopt another layer's edge,
  // which would be an edge recorded *before* its own detect.
  void mark_inputs_ready(std::string layer_name) {
    cudaEvent_t event = next_ring_event();
    record(event);
    std::lock_guard<std::mutex> lock(mutex_);
    marked_inputs_ready_ = event;
    marked_inputs_ready_layer_ = std::move(layer_name);
  }

  // How many submits adopted an early mark, and how many recorded their own
  // edge instead. Exposed so a test can assert the claim contract directly
  // rather than inferring it from a phase timing that the GPU lag dominates.
  int64_t marks_claimed() const {
    return marks_claimed_.load(std::memory_order_relaxed);
  }
  int64_t marks_self_recorded() const {
    return marks_self_recorded_.load(std::memory_order_relaxed);
  }

  // Record that the staging-consuming kernels (attention) have been queued on
  // the calling thread's stream; the worker's copies order behind this.
  // The event is caller-owned (a reused ring slot on the Python side): it
  // arrives already recorded on the consuming stream, and this worker never
  // destroys it.
  void signal_consumed(int64_t tag, int64_t consumed_event) {
    cudaEvent_t event = reinterpret_cast<cudaEvent_t>(consumed_event);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = inflight_.find(tag);
    if (it == inflight_.end()) {
      // The task already finished without needing the event.
      return;
    }
    it->second->consumed = event;
    it->second->consumed_set = true;
    cv_.notify_all();
  }

  // Block until the layer's admission is fully done: copies complete on the
  // device, LRU committed, and return the applied remaps for the caller to
  // patch the block table. This is the pipeline's only host synchronization.
  // The device-side wait happened on the worker thread (B-2), so this is a
  // pure condition-variable wait.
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
    return std::move(done.applied);
  }

  // Same wait, but discards the remaps: used when the block table was
  // already patched and the Python mirror replayed on the worker thread.
  void wait_result_discard(int64_t tag) {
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
  }

  // Bind the caller's current stream behind this task's admission copies
  // WITHOUT waiting out the device. Waits (host-side, on recorded_cv_) only
  // until the worker has ENQUEUED the copies and recorded the per-partition
  // event; the cudaStreamWaitEvent then carries completion on the device
  // timeline. A task that already left inflight_ is complete on the device
  // (done_ was published after the worker's own eventSync), so no wait is
  // bound — but a stored error is rethrown so drain still propagates worker
  // failures. Entries the worker self-consumed via its completion callback
  // never reach done_, so a missing entry means success.
  void wait_copies_on_stream(int64_t tag) {
    cudaEvent_t copies_done = nullptr;
    std::exception_ptr error = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      recorded_cv_.wait(lock, [&] {
        auto it = inflight_.find(tag);
        return it == inflight_.end() || it->second->copies_done_recorded;
      });
      auto it = inflight_.find(tag);
      if (it != inflight_.end()) {
        copies_done = it->second->copies_done_event;
      } else {
        auto dit = done_.find(tag);
        if (dit != done_.end()) {
          if (dit->second.error != nullptr) {
            error = dit->second.error;
          }
          done_.erase(dit);
        }
      }
    }
    if (error != nullptr) {
      std::rethrow_exception(error);
    }
    if (copies_done != nullptr) {
      C10_CUDA_CHECK(cudaStreamWaitEvent(
          c10::cuda::getCurrentCUDAStream().stream(), copies_done, 0));
    }
  }

  // Full rendezvous for the step boundary: wait until the task's completion
  // callback actually ran (mirror replay + commit included — they follow the
  // copies record, so wait_copies_on_stream does not cover them). A task
  // that failed before its callback still lands in done_; rethrow that.
  void wait_callback_done(int64_t tag) {
    std::exception_ptr error = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [&] {
        return callback_done_.count(tag) > 0 || done_.count(tag) > 0;
      });
      auto cit = callback_done_.find(tag);
      if (cit != callback_done_.end()) {
        callback_done_.erase(cit);
        return;
      }
      auto dit = done_.find(tag);
      if (dit != done_.end()) {
        if (dit->second.error != nullptr) {
          error = dit->second.error;
        }
        done_.erase(dit);
      }
    }
    if (error != nullptr) {
      std::rethrow_exception(error);
    }
  }

  // Hand the main thread every remap staged since the last call, in the order
  // the workers applied them, and clear the staging area. Ordering matters:
  // two remaps may touch the same (request, page), and the mirror must end up
  // agreeing with the block table, which the workers wrote in this same order.
  std::vector<RemapEntry> take_pending_mirror_replay() {
    std::vector<RemapEntry> out;
    std::lock_guard<std::mutex> lock(replay_mutex_);
    out.swap(pending_replay_);
    return out;
  }

  // Apply every staged remap into the runner's Python block-id mirror and
  // return how many landed. Called on the main thread (the caller holds the
  // GIL), replacing an equivalent Python loop that cost ~2.1us per remap
  // against ~0.7us here.
  //
  // Two properties carry the speedup:
  //
  //   * the target row depends only on (request_id, group_idx) — never on the
  //     layer — so remaps are grouped by row and each row's Python objects are
  //     resolved once instead of once per remap. The staging order is by
  //     layer, which interleaves rows and defeats any single-slot cache;
  //   * the grouping is a STABLE sort, so within one row the workers' original
  //     application order survives. Two remaps touching the same page must
  //     land in that order or the mirror disagrees with the block table.
  int64_t replay_mirror_patches(py::object mirror_requests) {
    const bool trace = admission_trace_enabled();
    const int64_t t0 = trace ? now_ns() : 0;
    std::vector<RemapEntry> remaps;
    std::vector<uint32_t> order;
    {
      // Staging fetch and grouping are pure integer/string work. Holding the
      // interpreter across them would block every other thread for no reason,
      // so only the apply loop below runs under the GIL.
      py::gil_scoped_release release;
      remaps = take_pending_mirror_replay();
      order.resize(remaps.size());
      for (uint32_t i = 0; i < order.size(); ++i) {
        order[i] = i;
      }
      std::stable_sort(order.begin(), order.end(), [&remaps](uint32_t a,
                                                             uint32_t b) {
        const RemapEntry& ra = remaps[a];
        const RemapEntry& rb = remaps[b];
        if (ra.group_idx != rb.group_idx) {
          return ra.group_idx < rb.group_idx;
        }
        return ra.request_id < rb.request_id;
      });
    }
    if (remaps.empty() || mirror_requests.is_none()) {
      return 0;
    }
    const int64_t t_sorted = trace ? now_ns() : 0;

    const py::dict mirror = py::cast<py::dict>(mirror_requests);
    int64_t applied = 0;
    int64_t dropped_no_row = 0, dropped_victim_range = 0,
            dropped_incoming_range = 0;
    std::string_view row_rid;
    int64_t row_group = -1;
    bool row_valid = false;
    bool row_is_list = false;
    py::object row;
    int64_t row_len = 0;
    for (const uint32_t idx : order) {
      const RemapEntry& remap = remaps[idx];
      const std::string_view rid(remap.request_id);
      if (!row_valid || row_rid != rid || row_group != remap.group_idx) {
        row_rid = rid;
        row_group = remap.group_idx;
        row_valid = false;
        // The scheduler drops finished requests, so a staged patch may have
        // no live mirror entry left. The block table is already correct.
        if (mirror.contains(remap.request_id)) {
          py::object entry = mirror[py::str(remap.request_id)];
          py::object block_ids = entry.attr("block_ids");
          if (remap.group_idx >= 0 &&
              remap.group_idx < static_cast<int64_t>(py::len(block_ids))) {
            row = block_ids.attr("__getitem__")(remap.group_idx);
            row_is_list = PyList_Check(row.ptr());
            row_len = row_is_list
                          ? static_cast<int64_t>(PyList_GET_SIZE(row.ptr()))
                          : static_cast<int64_t>(py::len(row));
            row_valid = true;
          }
        }
      }
      if (!row_valid) {
        // Dropped: the request is gone from the mirror, or its group index no
        // longer resolves. The comment above says "the block table is already
        // correct", which holds for the TABLE -- but the LRU's row_snapshot
        // still carries this remap, so a drop here is exactly a place where the
        // two accounts diverge. Counted so the drop rate can be compared
        // against the ~33 symmetric mismatches sync_row observes.
        if (trace) ++dropped_no_row;
        continue;
      }
      // Out-of-range halves are also silent divergences: commit mirrored both
      // ends into row_snapshot, but only the in-range end reaches the mirror.
      if (trace) {
        if (remap.victim_logical_page_id < 0 ||
            remap.victim_logical_page_id >= row_len) {
          ++dropped_victim_range;
        }
        if (remap.logical_page_id < 0 || remap.logical_page_id >= row_len) {
          ++dropped_incoming_range;
        }
      }
      // PyList_SetItem rather than row.attr("__setitem__"): the latter costs an
      // attribute lookup plus a bound-method call and a tuple build per write.
      // row_is_list was checked when the row was resolved.
      if (remap.victim_logical_page_id >= 0 &&
          remap.victim_logical_page_id < row_len) {
        set_row_item(row, remap.victim_logical_page_id, kRemotePageBlockId,
                     row_is_list);
      }
      if (remap.logical_page_id >= 0 && remap.logical_page_id < row_len) {
        set_row_item(row, remap.logical_page_id, remap.target_block_id,
                     row_is_list);
      }
      ++applied;
    }
    if (trace) {
      static PhaseStats s_sort, s_apply, s_count;
      s_sort.add(t_sorted - t0);
      s_apply.add(now_ns() - t_sorted);
      s_count.add(applied);
      if (s_sort.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-replay batch: n=%lld sort=%.3fms(no GIL) "
                     "apply=%.3fms(GIL) remaps=%.0f | staged=%zu "
                     "dropped_no_row=%lld dropped_victim=%lld "
                     "dropped_incoming=%lld\n",
                     static_cast<long long>(s_sort.count), s_sort.p50_ms(),
                     s_apply.p50_ms(), s_count.p50_ms() * 1e6, remaps.size(),
                     static_cast<long long>(dropped_no_row),
                     static_cast<long long>(dropped_victim_range),
                     static_cast<long long>(dropped_incoming_range));
        for (PhaseStats* s : {&s_sort, &s_apply, &s_count}) {
          s->reset_window();
        }
      }
    }
    return applied;
  }

  // One row-slot write. Lists take the direct C-API path; anything else falls
  // back to the generic protocol so a non-list mirror still works.
  static void set_row_item(const py::object& row, int64_t index, int64_t value,
                           bool row_is_list) {
    if (row_is_list) {
      // PyList_SetItem steals the value reference.
      PyList_SetItem(row.ptr(), static_cast<Py_ssize_t>(index),
                     PyLong_FromLongLong(value));
      return;
    }
    row.attr("__setitem__")(static_cast<ssize_t>(index), py::int_(value));
  }

  bool mirror_replay_deferred() const { return mirror_replay_deferred_; }
  // Whether the per-step Python mirror replay runs at all; see
  // mirror_replay_enabled(). Exposed so tests branch on the live mode instead
  // of assuming one.
  bool mirror_replay_active() const { return mirror_replay_enabled(); }

  // Test hook: stage remaps as if a worker had produced them, so the replay's
  // ordering contract can be exercised without driving a real admission.
  void stage_mirror_replay_for_test(const std::vector<RemapEntry>& remaps) {
    std::lock_guard<std::mutex> lock(replay_mutex_);
    pending_replay_.insert(pending_replay_.end(), remaps.begin(), remaps.end());
  }

 private:
  enum class TaskKind { AUTOMATIC, PLAN_ONLY };

  struct AdmissionTask {
    TaskKind kind = TaskKind::AUTOMATIC;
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
    std::optional<std::vector<std::vector<int64_t>>> pinned_by_req;
    std::vector<int64_t> row_lengths;
    // The map owns the result until wait/discard consumes it. Only the worker
    // writes retirement fields; readers inspect them after plan_done under
    // mutex_. No Python objects are accessed by the planning thread.
    std::vector<AdmitPlanResult> plan_results;
    std::exception_ptr plan_error;
    bool plan_started = false;
    bool plan_done = false;
    bool input_reads_started = false;
    bool inputs_retired = false;
    cudaStream_t input_stream = nullptr;
    std::vector<at::Tensor> grouping_keepalive;
    // Fatal CUDA errors can leave reads unprovably retired. This self-hold
    // deliberately quarantines their storage even beyond worker destruction.
    std::shared_ptr<AdmissionTask> unretired_hold;
    int64_t tokens_per_page = 0;
    int64_t num_requests = 0;
    int64_t staging_slot_base = 0;
    cudaEvent_t inputs_ready = nullptr;
    cudaEvent_t consumed = nullptr;
    bool consumed_set = false;
    // Fetch-landed edge inputs (peer-fetch path). When control_ptr is
    // non-zero the worker spins on completion_seq == fetch_seq on its own
    // stream instead of waiting for the consumed event.
    int64_t control_ptr = 0;
    int64_t fetch_seq = 0;
    // Block-table patch inputs: the authoritative CPU table, its GPU mirror,
    // per-row valid lengths, per-request row indices, and the optional Python
    // block-id mirror dict for on-thread replay.
    at::Tensor block_table_cpu;
    at::Tensor block_table_gpu;
    at::Tensor block_table_row_lens;
    std::vector<int64_t> row_indices;
    PyObject* mirror_requests = nullptr;  // stolen reference (eager mode only)
    // Whether the caller supplied a mirror at all. In deferred mode no
    // reference is held, so this is what selects the staging path.
    bool wants_mirror_replay = false;
    PyObject* on_complete = nullptr;      // stolen reference, None if unset
    int64_t staging_partition = 0;
    // The per-partition persistent copies-done event once recorded; the main
    // thread's drain reads these under mutex_ to bind its stream wait.
    cudaEvent_t copies_done_event = nullptr;
    bool copies_done_recorded = false;
    // Trace-only: when submit() queued this task, so the lane can report the
    // cv wakeup latency it actually paid.
    int64_t submit_ns = 0;
  };

  struct Done {
    std::vector<RemapEntry> applied;
    cudaEvent_t copies_done = nullptr;
    std::exception_ptr error;
  };

  // One lane per staging arena partition. `queue` is guarded by mutex_ and
  // signaled by cv_ (shared, so the task maps stay under one lock); `thread`
  // and `index` are set once at construction and read-only after.
  struct Lane {
    std::deque<std::shared_ptr<AdmissionTask>> queue;
    std::thread thread;
    int index = 0;
  };

  void check_plan_tag_locked(int64_t tag) const {
    TORCH_CHECK(!stop_, "admission worker stopped");
    TORCH_CHECK(!last_plan_tag_.has_value() || tag > *last_plan_tag_,
                "plan tags must increase monotonically and cannot be reused");
  }

  std::shared_ptr<AdmissionTask> consume_plan(int64_t tag) {
    std::shared_ptr<AdmissionTask> task;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      auto it = plans_.find(tag);
      TORCH_CHECK(it != plans_.end(), "unknown or consumed plan tag ", tag);
      task = it->second;
      cv_.wait(lock, [&] { return task->plan_done; });
      TORCH_CHECK(plans_.count(tag) != 0,
                  "unknown or consumed plan tag ", tag);
      TORCH_CHECK(task->inputs_retired,
                  "plan inputs not retired; retain buffers for plan tag ", tag);
      plans_.erase(tag);
    }
    cv_.notify_all();
    // TensorImpl destruction may acquire the GIL: never drop the final task
    // reference while holding mutex_, including on an error/duplicate wait.
    return task;
  }

  static void retire_failed_plan_inputs(AdmissionTask& task) {
    if (task.inputs_retired) {
      return;
    }
    if (!task.input_reads_started) {
      task.inputs_retired = true;
      return;
    }
    try {
      const c10::cuda::CUDAGuard guard(task.page_ids.device());
      task.inputs_retired =
          cudaStreamSynchronize(task.input_stream) == cudaSuccess;
    } catch (...) {
      // A failed guard/sync does not prove that the device stopped reading.
    }
  }

  static cudaEvent_t make_event() {
    cudaEvent_t event;
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
  }

  // Ring of inputs-ready events, created once and never destroyed.
  //
  // A per-task create/destroy pair used to sit on the main thread's submit and
  // the worker's dequeue. A ring removes both, and it is what lets
  // mark_inputs_ready() hand an event to a submit() that may never come: an
  // unclaimed slot is just skipped on the next wrap. Sized far above the
  // in-flight bound (one task per arena partition, three today), so a slot is
  // long since waited on before it comes round again.
  cudaEvent_t next_ring_event() {
    std::lock_guard<std::mutex> lock(ring_mutex_);
    if (inputs_ready_ring_.empty()) {
      inputs_ready_ring_.resize(kInputsReadyRing, nullptr);
    }
    cudaEvent_t& slot = inputs_ready_ring_[ring_cursor_];
    ring_cursor_ = (ring_cursor_ + 1) % kInputsReadyRing;
    if (slot == nullptr) {
      slot = make_event();
    }
    return slot;
  }

  // Claim the event mark_inputs_ready() left behind, or null when this layer
  // did not mark one. A mark from a different layer is discarded rather than
  // adopted: it predates this layer's detect, so waiting on it would let the
  // grouping D2H race the kernel that writes its inputs.
  cudaEvent_t take_marked_inputs_ready(const std::string& layer_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    cudaEvent_t event = marked_inputs_ready_;
    marked_inputs_ready_ = nullptr;
    if (marked_inputs_ready_layer_ != layer_name) {
      return nullptr;
    }
    return event;
  }

  // Persistent per-partition copies-done event (lazy, never destroyed: the
  // main thread's cudaStreamWaitEvent binds to it on its own schedule, and
  // destroying an event after a wait bound is legal but binding after
  // destroy is not).
  //
  // Its own mutex: lanes reach it concurrently, and while each lane only ever
  // looks up its own partitions, the map's insert is not concurrency-safe on
  // any key. Kept off mutex_ so recording the edge never queues behind a lane
  // planning under the LRU lock.
  cudaEvent_t partition_copies_done_event(int64_t partition) {
    std::lock_guard<std::mutex> lock(partition_events_mutex_);
    auto it = partition_copies_done_.find(partition);
    if (it != partition_copies_done_.end()) {
      return it->second;
    }
    cudaEvent_t event = make_event();
    partition_copies_done_[partition] = event;
    return event;
  }

  static void record(cudaEvent_t event) {
    C10_CUDA_CHECK(
        cudaEventRecord(event, c10::cuda::getCurrentCUDAStream().stream()));
  }

  // The worker's own stream, one per (device, lane), created outside torch's
  // stream pool and reused for every task the lane runs.
  //
  // getStreamFromPool would hand back one of the 32 shared streams, which the
  // main thread also draws from: a trace showed the worker's copies landing on
  // the main thread's busiest stream, where they queue behind a whole layer of
  // attention work instead of overlapping it. Owning the stream also keeps it
  // stable across the layers a lane runs, which the per-partition copies-done
  // events assume — re-drawing from the pool changed the recording stream every
  // task. Keying on the lane preserves that: submit routes a partition to a
  // fixed lane, so a partition's event is always recorded on one stream.
  //
  // Non-blocking so it never implicitly synchronizes with the legacy default
  // stream. Leaked deliberately: the streams live as long as the process, and
  // destroying one while the main thread still holds an event bound to it
  // would be undefined.
  static c10::cuda::CUDAStream dedicated_stream(c10::DeviceIndex device,
                                                int lane) {
    static std::mutex mutex;
    static std::map<std::pair<int, int>, cudaStream_t> streams;
    std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(static_cast<int>(device), lane);
    auto it = streams.find(key);
    if (it == streams.end()) {
      const c10::cuda::CUDAGuard guard(device);
      cudaStream_t stream = nullptr;
      C10_CUDA_CHECK(
          cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      it = streams.emplace(key, stream).first;
    }
    return c10::cuda::getStreamFromExternal(it->second, device);
  }

  // Spin bound for the fetch-landed wait, matching the consumer-side default
  // in peer_fetch.py. A bound exists so a lost producer surfaces as a fault
  // instead of a hung stream; the fault is then observed through the ordinary
  // control-block path (the kernel returns rather than trapping).
  static int64_t completion_wait_iters() {
    static const int64_t iters = [] {
      const char* env =
          std::getenv("VLLM_UKV_PEER_FETCH_COMPLETION_WAIT_ITERS");
      if (env != nullptr) {
        try {
          return static_cast<int64_t>(std::stoll(env));
        } catch (const std::exception&) {
        }
      }
      return static_cast<int64_t>(200000000);
    }();
    return iters;
  }

  void run(Lane& lane) {
    // Name the thread so /proc sampling and py-spy can distinguish it from
    // the python main thread when checking CPU-core placement.
    if (lane.index == 0) {
      pthread_setname_np(pthread_self(), "ukv-admission");
    } else {
      char name[16];
      std::snprintf(name, sizeof(name), "ukv-admit-%d", lane.index);
      pthread_setname_np(pthread_self(), name);
    }
    // Pin to the core the Python topology-aware selector chose. "off"
    // disables; a comma-separated list assigns one core per lane (lane k takes
    // the k-th entry, and a lane past the end of the list stays unpinned rather
    // than doubling up: two admission threads time-sharing one core is the
    // failure mode that made every allreduce wait on the straggling rank).
    // An unset variable auto-selects by PID hash so sibling workers spread
    // across the allowed set.
    {
      const char* core_env = std::getenv("UNIFIED_KV_ADMISSION_CORE");
      int target = -1;
      if (core_env != nullptr && std::string(core_env) == "off") {
        target = -1;  // explicitly disabled
      } else if (core_env != nullptr) {
        const std::string spec(core_env);
        size_t begin = 0;
        int field = 0;
        while (begin <= spec.size()) {
          const size_t comma = spec.find(',', begin);
          const size_t end = comma == std::string::npos ? spec.size() : comma;
          if (field == lane.index) {
            try {
              target = std::stoi(spec.substr(begin, end - begin));
            } catch (const std::exception&) {
              target = -1;
            }
            break;
          }
          if (comma == std::string::npos) {
            break;
          }
          begin = comma + 1;
          ++field;
        }
      } else {
        // Auto-select: hash PID to a core within the allowed set, then step by
        // the lane index so a process's lanes never share one core.
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
          int count = CPU_COUNT(&allowed);
          if (count > 1) {
            target = static_cast<int>(
                (static_cast<uint64_t>(getpid()) +
                 static_cast<uint64_t>(lane.index)) %
                static_cast<uint64_t>(count));
            // Map the hash to the nth allowed core.
            int seen = 0;
            for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
              if (CPU_ISSET(cpu, &allowed)) {
                if (seen == target) {
                  target = cpu;
                  break;
                }
                ++seen;
              }
            }
          }
        }
      }
      if (target >= 0) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(target, &mask);
        sched_setaffinity(0, sizeof(mask), &mask);
      }
    }
    while (true) {
      std::shared_ptr<AdmissionTask> task;
      int64_t depth_at_dequeue = 0;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return stop_ || !lane.queue.empty(); });
        if (stop_) {
          // Preserve the automatic path's stop policy, but publish a safe
          // terminal result for every queued plan-only input owner.
          auto next = std::find_if(lane.queue.begin(), lane.queue.end(),
                                   [](const auto& queued) {
                                     return queued->kind == TaskKind::PLAN_ONLY;
                                   });
          if (next == lane.queue.end()) {
            return;
          }
          task = *next;
          lane.queue.erase(next);
        } else {
          task = lane.queue.front();
          lane.queue.pop_front();
        }
        depth_at_dequeue = static_cast<int64_t>(lane.queue.size()) + 1;
      }
      if (task->kind == TaskKind::PLAN_ONLY) {
        try {
          {
            std::lock_guard<std::mutex> lock(mutex_);
            task->plan_started = true;
            plan_worker_tid_.store(static_cast<int64_t>(syscall(SYS_gettid)),
                                   std::memory_order_relaxed);
          }
          cv_.notify_all();
          {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return stop_ || !plans_paused_; });
            TORCH_CHECK(!stop_,
                        "admission worker stopped before plan input reads");
          }
          process(*task, lane.index);
        } catch (...) {
          task->plan_error = std::current_exception();
          retire_failed_plan_inputs(*task);
        }
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (!task->inputs_retired) {
            task->unretired_hold = task;
          }
          if (task->plan_error == nullptr) {
            plan_completed_count_.fetch_add(1, std::memory_order_relaxed);
          }
          task->plan_done = true;
        }
        cv_.notify_all();
        continue;
      }
      // Handoff cost of the cv rendezvous: submit -> this thread holding the
      // task. This is the entire quantity a spin-wait lane could reduce, and
      // `depth` says whether the lane was even idle when the task arrived (a
      // depth above 1 means the wakeup was not on the critical path at all,
      // because the lane was still busy with the previous task).
      if (admission_trace_enabled()) {
        static thread_local PhaseStats handoff;
        static thread_local int64_t depth_sum = 0, depth_max = 0, idle_hits = 0;
        handoff.add(now_ns() - task->submit_ns);
        depth_sum += depth_at_dequeue;
        depth_max = std::max(depth_max, depth_at_dequeue);
        idle_hits += (depth_at_dequeue == 1) ? 1 : 0;
        if (handoff.count % kTraceEvery == 0) {
          // wake_* is the cv rendezvous cost -- the entire quantity a spin
          // lane could remove. idle_frac is how often the lane was actually
          // waiting when the task arrived; the rest of the time the wakeup
          // was never on the critical path, so a spin would buy nothing.
          std::fprintf(stderr,
                       "ukv-admission handoff: n=%lld wake_p50=%.3fms "
                       "wake_p99=%.3f wake_max=%.3f | depth_mean=%.2f "
                       "depth_max=%lld idle_frac=%.2f\n",
                       static_cast<long long>(handoff.count),
                       handoff.p50_ms(), handoff.p99_ms(), handoff.max_ms(),
                       static_cast<double>(depth_sum) / kTraceEvery,
                       static_cast<long long>(depth_max),
                       static_cast<double>(idle_hits) / kTraceEvery);
          handoff.reset_window();
          depth_sum = 0;
          depth_max = 0;
          idle_hits = 0;
        }
      }
      Done done;
      try {
        done = process(*task, lane.index);
      } catch (...) {
        done.error = std::current_exception();
      }
      // The copies event is the persistent per-partition one: nothing to
      // synchronize or destroy here, even on the error path.
      // Release the mirror reference if process() didn't consume it.
      if (task->mirror_requests != nullptr) {
        // The GIL might not be held here; use the destructor's semantics
        // (Py_DECREF is safe without the GIL for the final reference when
        // the object was stolen under the GIL in submit).
        Py_DECREF(task->mirror_requests);
        task->mirror_requests = nullptr;
      }
      // A consumed event that arrived after process() stopped needing it is
      // still referenced by this task; the ring owns it, so just drop the
      // reference here.
      if (task->consumed_set) {
        task->consumed = nullptr;
      }
      // Drain offload: on success the worker itself runs the completion
      // callback (partition-release bookkeeping) before publishing done_,
      // so the main thread's drain is a pure flag read in steady state. The
      // callback needs the GIL; its failure is routed into done.error like a
      // process() failure so the main thread still observes it.
      bool callback_ran = false;
      if (task->on_complete != nullptr) {
        if (done.error == nullptr) {
          try {
            py::gil_scoped_acquire acquire;
            py::object callback =
                py::reinterpret_steal<py::object>(task->on_complete);
            task->on_complete = nullptr;
            callback();
            callback_ran = true;
          } catch (const py::error_already_set& error) {
            done.error = std::make_exception_ptr(
                std::runtime_error(
                    std::string("Unified KV admission completion callback "
                                "failed: ") +
                    error.what()));
          }
        }
        if (task->on_complete != nullptr) {
          // Error path: never invoked; release the stolen reference.
          Py_DECREF(task->on_complete);
          task->on_complete = nullptr;
        }
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        // A task whose completion callback ran has self-consumed its result;
        // it lands in callback_done_ (the step boundary's full rendezvous
        // waits there), everyone else publishes done_.
        if (callback_ran && done.error == nullptr) {
          callback_done_.insert(task->tag);
        } else {
          done_[task->tag] = std::move(done);
        }
        inflight_.erase(task->tag);
      }
      cv_.notify_all();
      // wait_copies_on_stream's "left inflight" branch must also wake.
      recorded_cv_.notify_all();
    }
  }

  // Tier 2 grouping: run the bitmap on the device and copy back only the two
  // CSRs. Returns false when the launcher rejected the arguments, in which case
  // the caller falls back to the host path (the CSR buffers are untouched).
  //
  // Both CSRs come back in ONE D2H of a contiguous pinned block: offsets and
  // page ids for selected and miss are four separate device buffers, but the
  // page-id extents are not known on the host until the offsets land, so the
  // copy is sized at the batch's worst case (num_requests * width) rather than
  // paying a round trip to learn the exact length. At bs=32 that is 64KB of
  // page ids versus the 128KB the old path moved, and the offsets add 264B.
  bool group_pages_on_device(AdmissionTask& task,
                             const c10::cuda::CUDAStream& stream,
                             PageLists& selected_out, PageLists& missed_out) {
    const int64_t num_requests = task.num_requests;
    const int64_t num_tokens = task.token_to_req.numel();
    const int64_t total = task.page_ids.numel();
    if (num_requests <= 0 || num_tokens <= 0 || total % num_tokens != 0) {
      return false;
    }
    const int64_t width = total / num_tokens;
    // The kernels require int32 contiguous inputs, which is what the detect
    // path already produces; anything else goes to the host fallback rather
    // than being silently converted (a conversion would launch kernels of its
    // own and defeat the point).
    if (task.page_ids.scalar_type() != at::kInt ||
        task.remote_pages.scalar_type() != at::kInt ||
        task.token_to_req.scalar_type() != at::kInt ||
        !task.page_ids.is_contiguous() || !task.remote_pages.is_contiguous() ||
        !task.token_to_req.is_contiguous()) {
      return false;
    }
    if (task.kind == TaskKind::PLAN_ONLY &&
        (task.is_valid.scalar_type() != at::kBool ||
         !task.is_valid.is_contiguous())) {
      return false;  // The host path normalizes validity rather than ignoring it.
    }
    const bool* valid_ptr = nullptr;
    if (task.is_valid.defined() && task.is_valid.numel() == num_tokens &&
        task.is_valid.scalar_type() == at::kBool &&
        task.is_valid.is_contiguous()) {
      valid_ptr = task.is_valid.const_data_ptr<bool>();
    }

    const int32_t* sel_off = nullptr;
    const int32_t* sel_pages = nullptr;
    const int32_t* mis_off = nullptr;
    const int32_t* mis_pages = nullptr;
    const int rc = group_pages_fn_(
        task.page_ids.const_data_ptr<int32_t>(),
        task.remote_pages.const_data_ptr<int32_t>(), valid_ptr,
        task.token_to_req.const_data_ptr<int32_t>(),
        static_cast<int>(num_tokens), static_cast<int>(width),
        static_cast<int>(num_requests), task.page_ids.device().index(),
        reinterpret_cast<int64_t>(stream.stream()), &sel_off, &sel_pages,
        &mis_off, &mis_pages);
    if (rc != 0) {
      return false;
    }

    // One pinned block for all four arrays, so the whole grouping is a single
    // batch of async copies followed by one event sync. Persistent per lane:
    // sized at the worst case once, never shrunk.
    const int64_t offs_len = num_requests + 1;
    const int64_t pages_cap = num_requests * width;
    const int64_t needed = 2 * offs_len + 2 * pages_cap;
    static thread_local at::Tensor pinned;
    static thread_local bool pinned_inflight = false;
    if (pinned_inflight) {
      pinned.reset();
      pinned_inflight = false;
    }
    if (!pinned.defined() || pinned.numel() < needed) {
      pinned = at::empty(
          {needed}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
    }
    int32_t* const host = pinned.data_ptr<int32_t>();
    int32_t* const h_sel_off = host;
    int32_t* const h_mis_off = h_sel_off + offs_len;
    int32_t* const h_sel_pages = h_mis_off + offs_len;
    int32_t* const h_mis_pages = h_sel_pages + pages_cap;
    const auto stream_raw = stream.stream();
    if (task.kind == TaskKind::PLAN_ONLY) {
      task.grouping_keepalive.push_back(pinned);
    }
    pinned_inflight = true;
    C10_CUDA_CHECK(cudaMemcpyAsync(h_sel_off, sel_off,
                                   offs_len * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_raw));
    C10_CUDA_CHECK(cudaMemcpyAsync(h_mis_off, mis_off,
                                   offs_len * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_raw));
    C10_CUDA_CHECK(cudaMemcpyAsync(h_sel_pages, sel_pages,
                                   pages_cap * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_raw));
    C10_CUDA_CHECK(cudaMemcpyAsync(h_mis_pages, mis_pages,
                                   pages_cap * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_raw));
    // Wait mode (park vs spin) per grouping_event_flags(). This is the site
    // that matters now: the device grouping made the wait short, which is what
    // reopened the park-versus-spin question.
    static thread_local cudaEvent_t landed = nullptr;
    if (landed == nullptr) {
      C10_CUDA_CHECK(cudaEventCreateWithFlags(&landed,
                                              grouping_event_flags()));
    }
    C10_CUDA_CHECK(cudaEventRecord(landed, stream_raw));
    C10_CUDA_CHECK(cudaEventSynchronize(landed));
    pinned_inflight = false;

    // Materialize the per-request lists. The device guarantees each range is
    // ascending and distinct; an out-of-range offset would mean the emit
    // kernel overflowed, which it reports by zeroing every offset.
    selected_out.assign(static_cast<size_t>(num_requests), {});
    missed_out.assign(static_cast<size_t>(num_requests), {});
    const auto fill = [&](const int32_t* offs, const int32_t* pages,
                          PageLists& out) -> bool {
      for (int64_t r = 0; r < num_requests; ++r) {
        const int32_t begin = offs[r];
        const int32_t end = offs[r + 1];
        if (begin < 0 || end < begin || end > pages_cap) {
          return false;
        }
        out[static_cast<size_t>(r)].assign(pages + begin, pages + end);
      }
      return true;
    };
    if (!fill(h_sel_off, h_sel_pages, selected_out) ||
        !fill(h_mis_off, h_mis_pages, missed_out)) {
      // Malformed CSR: fail over to the host path rather than planning against
      // a grouping we cannot trust.
      return false;
    }
    return true;
  }

  Done process(AdmissionTask& task, int lane) {    UKV_NVTX_PUSH("ukv/admission_process");
    const c10::cuda::CUDAGuard device_guard(task.page_ids.device());
    const auto worker_stream =
        dedicated_stream(task.page_ids.device().index(), lane);
    const c10::cuda::CUDAStreamGuard stream_guard(worker_stream);
    // GIL acquisition wait of this task's mirror replay, subtracted from the
    // replay phase below. Per-task and lane-local: a shared member would be a
    // data race the moment a second lane exists.
    int64_t gil_wait_ns = 0;
    // Phase split for UNIFIED_KV_ADMISSION_TRACE.
    const bool trace = admission_trace_enabled();
    const int64_t t_start = trace ? now_ns() : 0;
    int64_t t_after_group = t_start;
    int64_t t_after_rows = t_start;
    int64_t t_after_widen = t_start;
    int64_t t_after_plan = t_start;
    int64_t t_after_wait = t_start;
    int64_t t_after_enqueue = t_start;
    int64_t t_after_commit = t_start;
    // Sub-split of the wait->enqueue window, which lumps four unrelated
    // things: the staging->persistent copy enqueue, the host-side assembly of
    // the patch vectors, the CPU mirror table stores, and the GPU table
    // scatter. Only the last two are ordering-constrained against the copy,
    // so the attribution decides whether moving the host patch past the
    // copies-done record is worth anything.
    int64_t ns_copy_enqueue = 0;
    int64_t ns_patch_build = 0;
    int64_t ns_patch_host = 0;
    int64_t ns_patch_gpu = 0;

    // Order the worker stream behind the selection kernels, then group and
    // plan while the main thread is still launching this layer's attention.
    C10_CUDA_CHECK(
        cudaStreamWaitEvent(worker_stream.stream(), task.inputs_ready, 0));
    // Ring-owned: never destroyed here (see next_ring_event).
    task.inputs_ready = nullptr;
    UKV_NVTX_PUSH("ukv/d2h");
    // Tier 2: let the GPU do the grouping. The host bitmap pass rebuilt, per
    // layer, a per-request bitmap the device can produce directly -- 91us of
    // host time (group_set 41 + group_emit 50) plus a 2x64KB D2H of the full
    // page tensors, replaced by two small CSR copies. It also removes the
    // second implementation of an algorithm whose output the compact-slot
    // contract requires to be bit-identical to the first
    // (tests/v1/unified_kv/test_gpu_csr_matches_host.py pins that equality).
    //
    // Falls back to the host path when the peer-fetch module did not publish
    // the launcher, or via UNIFIED_KV_ADMISSION_GPU_GROUPING=0.
    PageLists selected32, missed32;
    if (task.kind == TaskKind::PLAN_ONLY) {
      task.input_stream = worker_stream.stream();
      // The grouping entry can launch dtype/contiguity kernels before D2H.
      task.input_reads_started = true;
    }
    bool grouped_on_device = false;
    if (group_pages_fn_ != nullptr && gpu_grouping_enabled()) {
      grouped_on_device = group_pages_on_device(task, worker_stream, selected32,
                                                missed32);
    }
    if (!grouped_on_device) {
      std::tie(selected32, missed32) = group_pages_by_request(
          task.page_ids, task.remote_pages, task.token_to_req, task.is_valid,
          task.num_requests, task.kind == TaskKind::PLAN_ONLY
                                 ? &task.grouping_keepalive
                                 : nullptr);
    }
    if (task.kind == TaskKind::PLAN_ONLY) {
      // Both grouping paths synchronize their device work and D2H before
      // returning. No subsequent plan operation reads device inputs.
      task.inputs_retired = true;
    }
    UKV_NVTX_POP();
    if (trace) {
      t_after_group = now_ns();
    }
    const auto widen = [](const PageLists& lists) {
      std::vector<std::vector<int64_t>> out;
      out.reserve(lists.size());
      for (const auto& list : lists) {
        out.emplace_back(list.begin(), list.end());
      }
      return out;
    };
    if (task.kind == TaskKind::PLAN_ONLY) {
      auto selected64 = widen(selected32);
      auto missed64 = widen(missed32);
      task.plan_results = lru_->admit_plan(
          task.layer_name, task.group_idx, task.request_ids,
          task.request_generations, task.prompt_lens, task.access_steps,
          task.block_rows, selected64, missed64, task.tokens_per_page,
          /*want_fallback=*/true, task.pinned_by_req);
      for (size_t i = 0; i < task.plan_results.size(); ++i) {
        task.plan_results[i].row_index = task.row_indices[i];
        task.plan_results[i].row_length = task.row_lengths[i];
      }
      UKV_NVTX_POP();  // ukv/admission_process
      return {};
    }
    // Block-table row reading: skip entirely when no table was provided.
    const bool has_block_table = task.block_table_cpu.defined() &&
                                 task.block_table_cpu.size(0) > 0;
    int32_t* const table = has_block_table
                               ? task.block_table_cpu.data_ptr<int32_t>()
                               : nullptr;
    const int32_t* const row_lens =
        has_block_table ? task.block_table_row_lens.data_ptr<int32_t>()
                        : nullptr;
    const int64_t table_width =
        has_block_table ? task.block_table_cpu.size(1) : 0;
    std::vector<std::vector<int64_t>> block_rows;
    block_rows.reserve(task.request_ids.size());
    for (size_t i = 0; i < task.request_ids.size(); ++i) {
      std::vector<int64_t> row;
      const int64_t row_idx =
          static_cast<size_t>(i) < task.row_indices.size()
              ? task.row_indices[i]
              : -1;
      if (row_idx >= 0 && row_idx < task.block_table_cpu.size(0)) {
        const int64_t row_len =
            row_idx < task.block_table_row_lens.size(0)
                ? static_cast<int64_t>(row_lens[row_idx])
                : table_width;
        for (int64_t j = 0; j < row_len && j < table_width; ++j) {
          row.push_back(static_cast<int64_t>(
              table[row_idx * table_width + j]));
        }
      }
      block_rows.push_back(std::move(row));
    }
    if (trace) {
      t_after_rows = now_ns();
    }
    // Widened copies of the grouping output, measured apart from the plan:
    // both are fresh int32->int64 vector-of-vectors per layer.
    UKV_NVTX_PUSH("ukv/widen");
    auto selected64 = widen(selected32);
    auto missed64 = widen(missed32);
    UKV_NVTX_POP();
    if (trace) {
      t_after_widen = now_ns();
    }
    UKV_NVTX_PUSH("ukv/plan");
    // Postponed per-request bookkeeping (touch + plan tail); replayed after
    // copies_done is recorded, i.e. after the drain has been released.
    std::vector<DeferredPlanTail> deferred_plan;
    auto results =
        lru_->admit_plan_with_deferred(
            task.layer_name, task.group_idx, task.request_ids,
            task.request_generations, task.prompt_lens,
            task.access_steps, block_rows, selected64,
            missed64, task.tokens_per_page,
            /*want_fallback=*/false, &deferred_plan);
    UKV_NVTX_POP();
    if (trace) {
      t_after_plan = now_ns();
    }

    // Per-lane index upload staging, shared by the copy indices below and the
    // block-table patch further down. Released once this task's copies are
    // known complete, at the end of process().
    static thread_local IndexUploader uploader;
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
      // Order the copies behind the arrival of the staging bytes. The
      // peer-fetch path spins on the shared completion_seq directly on this
      // stream: the copies then run concurrently with the attention that
      // reads the same bytes, instead of behind it. Neither the spin nor the
      // enqueue touches the main thread, so this whole tail is off its
      // critical path.
      if (task.control_ptr != 0) {
        UKV_NVTX_PUSH("ukv/wait_fetch_landed");
        fetch_landed_fn_(task.control_ptr, task.fetch_seq,
                         completion_wait_iters(),
                         reinterpret_cast<int64_t>(worker_stream.stream()));
        UKV_NVTX_POP();
        if (trace) {
          t_after_wait = now_ns();
        }
      } else {
        // Fallback: no fetch identity was supplied, so the only available
        // edge is the consuming attention. Host-blocks until the main thread
        // reports those kernels queued.
        cudaEvent_t consumed;
        {
          UKV_NVTX_PUSH("ukv/wait_consumed");
          std::unique_lock<std::mutex> lock(mutex_);
          cv_.wait(lock, [&] { return stop_ || task.consumed_set; });
          UKV_NVTX_POP();
          if (stop_) {
            throw std::runtime_error("admission worker stopped mid-task");
          }
          consumed = task.consumed;
        }
        if (trace) {
          t_after_wait = now_ns();
        }
        C10_CUDA_CHECK(
            cudaStreamWaitEvent(worker_stream.stream(), consumed, 0));
      }
      UKV_NVTX_PUSH("ukv/enqueue");
      const int64_t t_copy0 = trace ? now_ns() : 0;
      // The index upload used to go through at::tensor(std::vector, cuda),
      // whose non-pinned source forces PyTorch to insert a
      // cudaStreamSynchronize (8.9us x2 per task on this thread). It now
      // stages through persistent pinned buffers, which makes the H2D async.
      //
      // History worth knowing: this was tried and reverted twice (2026-08-27,
      // 2026-08-31) because the drain got 57% worse -- the reasoning being that
      // the worker then reaches its GPU wait earlier and the saving is
      // reabsorbed by a longer `sync`. That reasoning rested on `sync`
      // dominating the task; the 2026-09-01 attribution measured host CPU at
      // 70% of the latency and `sync` at only 24%, so it is being retested
      // under the corrected picture. UNIFIED_KV_ADMISSION_ASYNC_UPLOAD=0
      // restores the synchronous form.
      const auto index_opts =
          at::TensorOptions().dtype(at::kLong).device(worker_stream.device());
      at::Tensor src, dst;
      if (async_upload_enabled()) {
        src = uploader.upload(slots, IndexUploader::kSlots_, at::kLong,
                              worker_stream.device());
        dst = uploader.upload(blocks, IndexUploader::kBlocks_, at::kLong,
                              worker_stream.device());
      } else {
        src = at::tensor(slots, index_opts);
        dst = at::tensor(blocks, index_opts);
      }
      task.persistent_cache.index_copy_(
          0, dst, task.staging_cache.index_select(0, src));
      UKV_NVTX_POP();
      if (trace) {
        ns_copy_enqueue = now_ns() - t_copy0;
      }
    }
    // Block-table patch: victims go remote, admitted pages point at their
    // target blocks. Each remap names its owning request; resolve the block
    // table row by request id (not by remap index — one request may have
    // several remaps).
    // request_id -> batch row, built once for the two consumers below (the
    // block-table patch and the Python mirror replay). Both used to scan
    // task.request_ids linearly per remap, which is O(remaps * batch).
    // string_view keys borrow task.request_ids, which outlives both uses.
    const int64_t t_build0 = trace ? now_ns() : 0;
    std::unordered_map<std::string_view, int64_t> row_of_request;
    if (!done.applied.empty()) {
      row_of_request.reserve(task.request_ids.size());
      for (size_t i = 0; i < task.request_ids.size(); ++i) {
        if (task.request_ids[i].has_value()) {
          row_of_request.emplace(
              std::string_view(*task.request_ids[i]),
              i < task.row_indices.size() ? task.row_indices[i] : -1);
        }
      }
    }
    const auto row_for = [&row_of_request](const std::string& rid) -> int64_t {
      const auto it = row_of_request.find(std::string_view(rid));
      return it == row_of_request.end() ? -1 : it->second;
    };

    std::vector<int64_t> patch_pos;
    // int32 to match the block table's dtype: the values are uploaded as-is,
    // so the GPU-side .to(kInt) conversion (an extra kernel plus its output
    // allocation) disappears along with the widening.
    std::vector<int32_t> patch_val;
    if (!done.applied.empty() && table != nullptr) {
      for (const auto& remap : done.applied) {
        const int64_t row_idx = row_for(remap.request_id);
        if (row_idx < 0 || row_idx >= task.block_table_cpu.size(0)) {
          continue;
        }
        if (remap.victim_logical_page_id >= 0 &&
            remap.victim_logical_page_id < table_width) {
          patch_pos.push_back(row_idx * table_width +
                              remap.victim_logical_page_id);
          patch_val.push_back(static_cast<int32_t>(kRemotePageBlockId));
        }
        if (remap.logical_page_id >= 0 && remap.logical_page_id < table_width) {
          patch_pos.push_back(row_idx * table_width + remap.logical_page_id);
          patch_val.push_back(static_cast<int32_t>(remap.target_block_id));
        }
      }
    }
    if (!patch_pos.empty()) {
      UKV_NVTX_PUSH("ukv/patch_table");
      const int64_t t_host0 = trace ? now_ns() : 0;
      // Host mirror-of-record table first; mid-forward nothing on the main
      // thread reads it (only step-boundary commit/condense do).
      for (size_t k = 0; k < patch_pos.size(); ++k) {
        table[patch_pos[k]] = patch_val[k];
      }
      if (trace) {
        ns_patch_host = now_ns() - t_host0;
        ns_patch_build = t_host0 - t_build0;
      }
      const int64_t t_gpu0 = trace ? now_ns() : 0;
      // GPU table: one scatter on this worker stream, strictly after the
      // persistent copies above so an entry never points at a block before
      // its KV payload landed. copies_done is recorded below, after this
      // write, so wait_result's host sync publishes the whole patch.
      const auto index_opts =
          at::TensorOptions().dtype(at::kLong).device(worker_stream.device());
      at::Tensor pos;
      at::Tensor val;
      if (async_upload_enabled()) {
        pos = uploader.upload(patch_pos, IndexUploader::kPatchPos_, at::kLong,
                              worker_stream.device());
        // patch_val is already int32 (the block table's dtype), so this upload
        // carries no .to(kInt) conversion kernel and no output allocation.
        val = uploader.upload(patch_val, IndexUploader::kPatchVal_, at::kInt,
                              worker_stream.device());
      } else if (patch_val_int32_enabled()) {
        pos = at::tensor(patch_pos, index_opts);
        val = at::tensor(patch_val, at::TensorOptions().dtype(at::kInt).device(
                                        worker_stream.device()));
      } else {
        // Control arm: widen to int64 and convert on the device, as before.
        pos = at::tensor(patch_pos, index_opts);
        std::vector<int64_t> wide(patch_val.begin(), patch_val.end());
        val = at::tensor(wide, index_opts).to(at::kInt);
      }
      task.block_table_gpu.view(-1).index_copy_(0, pos, val);
      UKV_NVTX_POP();
      if (trace) {
        ns_patch_gpu = now_ns() - t_gpu0;
      }
    } else if (trace) {
      // No patch to apply: the build cost still belongs to this window.
      ns_patch_build = now_ns() - t_build0;
    }
    // Ring-owned consumed event: waited on above, never destroyed here.
    task.consumed = nullptr;
    task.consumed_set = false;
    // The copies-done edge is recorded on a persistent per-partition event:
    // the main thread's drain binds a cudaStreamWaitEvent to it (device-side
    // partition-reuse ordering, no host sync), so this event must outlive
    // the binding. The wait is published to the main thread the moment the
    // copies are ENQUEUED — the device event carries completion, so commit,
    // mirror replay, and the eventSync below no longer gate the drain.
    cudaEvent_t copies_done =
        partition_copies_done_event(task.staging_partition);
    C10_CUDA_CHECK(cudaEventRecord(copies_done, worker_stream.stream()));
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task.copies_done_event = copies_done;
      task.copies_done_recorded = true;
    }
    recorded_cv_.notify_all();
    done.copies_done = copies_done;
    if (trace) {
      t_after_enqueue = now_ns();
    }
    // Drain is released above, so the postponed touch + plan tail runs here,
    // off the window the main thread waits on. It must precede commit_batch:
    // commit reads the incoming pages' frequency.
    if (!deferred_plan.empty()) {
      UKV_NVTX_PUSH("ukv/plan_tail");
      lru_->finish_deferred_plan(deferred_plan);
      UKV_NVTX_POP();
    }
    if (!done.applied.empty()) {
      UKV_NVTX_PUSH("ukv/commit");
      lru_->commit_batch(done.applied, steps);
      UKV_NVTX_POP();
    }
    // Rebuild each request's victim ordering for the next step now that commit
    // has settled the resident set. Still off the drain's critical path.
    if (!deferred_plan.empty()) {
      UKV_NVTX_PUSH("ukv/prebuild_victims");
      lru_->prebuild_victim_orders(deferred_plan);
      UKV_NVTX_POP();
    }
    if (trace) {
      t_after_commit = now_ns();
    }
    if (mirror_replay_deferred_ && task.wants_mirror_replay &&
        !done.applied.empty()) {
      // Deferred mirror replay: stage the patch as plain C++ data and let the
      // main thread apply it at the next step's drain. Doing it here would
      // mean holding the GIL for the whole pybind loop, which (a) is time the
      // interpreter is unavailable to the main thread, and (b) is a hard
      // serialization point between admission workers — a second worker could
      // never overlap it. Staging is a lock plus a vector append.
      UKV_NVTX_PUSH("ukv/stage_replay");
      {
        std::lock_guard<std::mutex> lock(replay_mutex_);
        pending_replay_.insert(pending_replay_.end(), done.applied.begin(),
                               done.applied.end());
      }
      UKV_NVTX_POP();
    } else if (task.mirror_requests != nullptr && !done.applied.empty()) {
      UKV_NVTX_PUSH("ukv/gil_replay");
      // Replay the same patch into the Python block-id mirror right here:
      // the target is a Python list, so this brief section needs the GIL,
      // but it costs the main thread neither the remap conversion at
      // wait_result nor a mirror loop at the drain. No internal mutex_ is
      // held here and wait_result releases the GIL, so the acquire cannot
      // deadlock against the main thread. Python exceptions are translated
      // to std::runtime_error to keep the worker thread alive.
      try {
        // Split the GIL wait from the replay work: the wait is time the main
        // thread is holding the interpreter (so it also measures contention
        // this thread inflicts), the rest is pybind call overhead. They call
        // for different fixes, so they are attributed separately.
        const int64_t t_gil0 = trace ? now_ns() : 0;
        py::gil_scoped_acquire acquire;
        if (trace) {
          gil_wait_ns = now_ns() - t_gil0;
        }
        py::object mirror =
            py::reinterpret_steal<py::object>(task.mirror_requests);
        task.mirror_requests = nullptr;
        // Rows are cached per (request, group): consecutive remaps of one
        // request previously re-walked dict -> entry -> block_ids -> row on
        // every entry, five pybind round trips each.
        const py::dict mirror_dict = py::cast<py::dict>(mirror);
        std::string_view cached_rid;
        py::object cached_row;
        int64_t cached_group = -1;
        int64_t cached_len = 0;
        for (const auto& remap : done.applied) {
          const int64_t row_idx = row_for(remap.request_id);
          if (row_idx < 0) continue;
          const std::string_view rid(remap.request_id);
          if (cached_row.ptr() == nullptr || cached_rid != rid ||
              cached_group != remap.group_idx) {
            // The request may have finished between this layer's detect and
            // this replay — the scheduler drops finished requests from the
            // runner dict. The persistent table is already patched; a missing
            // mirror entry just means there is nothing live left to update.
            if (!mirror_dict.contains(remap.request_id)) {
              cached_row = py::object();
              cached_rid = rid;
              cached_group = remap.group_idx;
              continue;
            }
            py::object entry = mirror_dict[py::str(remap.request_id)];
            py::object block_ids = entry.attr("block_ids");
            cached_row = block_ids.attr("__getitem__")(remap.group_idx);
            cached_len = static_cast<int64_t>(py::len(cached_row));
            cached_rid = rid;
            cached_group = remap.group_idx;
          }
          if (cached_row.ptr() == nullptr) {
            continue;  // known-missing request, resolved above
          }
          if (remap.victim_logical_page_id >= 0 &&
              remap.victim_logical_page_id < cached_len) {
            cached_row.attr("__setitem__")(
                static_cast<ssize_t>(remap.victim_logical_page_id),
                py::int_(kRemotePageBlockId));
          }
          if (remap.logical_page_id >= 0 &&
              remap.logical_page_id < cached_len) {
            cached_row.attr("__setitem__")(
                static_cast<ssize_t>(remap.logical_page_id),
                py::int_(remap.target_block_id));
          }
        }
      } catch (const py::error_already_set& error) {
        throw std::runtime_error(
            std::string("Unified KV python mirror update failed: ") +
            error.what());
      }
    }
    if (trace) {
      // Per-lane windows: with more than one lane a shared `static` would be
      // concurrently push_back'd, and the aggregate would mix lanes anyway.
      static thread_local PhaseStats d2h, rows, widen_stat, plan, wait, enqueue,
          commit, replay, gil_wait, total;
      const int64_t t_end = now_ns();
      d2h.add(t_after_group - t_start);
      rows.add(t_after_rows - t_after_group);
      widen_stat.add(t_after_widen - t_after_rows);
      plan.add(t_after_plan - t_after_widen);
      wait.add(t_after_wait - t_after_plan);
      enqueue.add(t_after_enqueue - t_after_wait);
      commit.add(t_after_commit - t_after_enqueue);
      replay.add(t_end - t_after_commit - gil_wait_ns);
      gil_wait.add(gil_wait_ns);
      total.add(t_end - t_start);
      if (total.count % kTraceEvery == 0) {
        // p50 of the last kTraceEvery tasks; p99/max expose the outliers.
        std::fprintf(
            stderr,
            "ukv-admission process: n=%lld total_p50=%.3fms p99=%.3f "
            "max=%.3f | d2h=%.3f rows=%.3f widen=%.3f plan=%.3f wait=%.3f "
            "enqueue=%.3f commit=%.3f gil_wait=%.3f replay=%.3f "
            "| early=%lld/%lld lanes=%d\n",
            static_cast<long long>(total.count), total.p50_ms(),
            total.p99_ms(), total.max_ms(), d2h.p50_ms(), rows.p50_ms(),
            widen_stat.p50_ms(), plan.p50_ms(), wait.p50_ms(),
            enqueue.p50_ms(), commit.p50_ms(), gil_wait.p50_ms(),
            replay.p50_ms(),
            static_cast<long long>(marks_claimed_.load()),
            static_cast<long long>(marks_claimed_.load() +
                                   marks_self_recorded_.load()),
            static_cast<int>(lanes_.size()));
        for (PhaseStats* s : {&d2h, &rows, &widen_stat, &plan, &wait, &enqueue,
                              &commit, &replay, &gil_wait, &total}) {
          s->reset_window();
        }
      }
      // Sub-split of the enqueue window. Separate windows (not folded into the
      // line above) so the aggregate line's format stays stable for the
      // existing summary scripts.
      static thread_local PhaseStats copy_enq, patch_build, patch_host,
          patch_gpu;
      copy_enq.add(ns_copy_enqueue);
      patch_build.add(ns_patch_build);
      patch_host.add(ns_patch_host);
      patch_gpu.add(ns_patch_gpu);
      if (copy_enq.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-admission enqueue sub: n=%lld copy_enq=%.3fms "
                     "patch_build=%.3fms patch_host=%.3fms (max %.3f) "
                     "patch_gpu=%.3fms\n",
                     static_cast<long long>(copy_enq.count),
                     copy_enq.p50_ms(), patch_build.p50_ms(),
                     patch_host.p50_ms(), patch_host.max_ms(),
                     patch_gpu.p50_ms());
        for (PhaseStats* s : {&copy_enq, &patch_build, &patch_host,
                              &patch_gpu}) {
          s->reset_window();
        }
      }
    }
    // B-2 (plan §7): this thread — the domain that trails the GPU by design —
    // absorbs the copies-completion wait for the done_ channel (the
    // step-boundary rendezvous still needs full completion). The drain path
    // no longer waits for this: it binds a device-side wait to the
    // per-partition event, which is persistent — sync here, never destroy.
    if (done.copies_done != nullptr) {
      C10_CUDA_CHECK(cudaEventSynchronize(done.copies_done));
      done.copies_done = nullptr;
      // The uploads issued above are now complete on the device, so their
      // pinned staging is safe for the next task on this lane to overwrite.
      // Reaching here is what makes the buffers reusable; an exception on the
      // way leaves them marked in-flight and the next upload reallocates.
      uploader.release();
    }
    UKV_NVTX_POP();  // ukv/admission_process
    return done;
  }

  WorkerLru* lru_;
  // Borrowed from the peer-fetch extension; null when it was unavailable.
  FetchLandedFn fetch_landed_fn_ = nullptr;
  // Borrowed device-grouping launcher; null when unavailable, which keeps the
  // host bitmap path in service.
  GroupPagesFn group_pages_fn_ = nullptr;
  // Inputs-ready event ring and the slot the last mark_inputs_ready() armed.
  static constexpr int kInputsReadyRing = 16;
  std::mutex ring_mutex_;
  std::vector<cudaEvent_t> inputs_ready_ring_;
  int ring_cursor_ = 0;
  cudaEvent_t marked_inputs_ready_ = nullptr;  // guarded by mutex_
  std::string marked_inputs_ready_layer_;      // guarded by mutex_
  // Trace-only: how many submits adopted an early mark versus recorded their
  // own edge. A zero claimed count means the mark never reached submit, which
  // is otherwise indistinguishable from "the early edge bought nothing".
  std::atomic<int64_t> marks_claimed_{0};
  std::atomic<int64_t> marks_self_recorded_{0};
  std::atomic<int64_t> plan_completed_count_{0};
  std::atomic<int64_t> plan_worker_tid_{0};
  // Deferred mirror replay (default): the worker stages remaps here instead of
  // touching Python, and the main thread applies them at the next step's
  // drain. Its own mutex, held only for the append and the swap-out, so it
  // never orders against the admission state lock.
  const bool mirror_replay_deferred_ =
      std::getenv("UNIFIED_KV_MIRROR_REPLAY_ON_WORKER") == nullptr;
  std::mutex replay_mutex_;
  std::vector<RemapEntry> pending_replay_;
  std::vector<std::unique_ptr<Lane>> lanes_;
  std::mutex mutex_;
  std::condition_variable cv_;
  // Signaled when a task's copies_done event has been RECORDED (enqueue
  // complete) — much earlier than done_ (which waits out the device). The
  // main thread's drain waits on this, then binds a device-side stream wait.
  std::condition_variable recorded_cv_;
  std::unordered_map<int64_t, std::shared_ptr<AdmissionTask>> inflight_;
  std::unordered_map<int64_t, Done> done_;
  std::unordered_map<int64_t, std::shared_ptr<AdmissionTask>> plans_;
  std::optional<int64_t> last_plan_tag_;
  bool plans_paused_ = false;
  std::mutex shutdown_mutex_;
  // Tags whose completion callback ran; the step boundary's full rendezvous
  // (wait_callback_done) waits on these.
  std::unordered_set<int64_t> callback_done_;
  // Persistent per-partition copies-done events: never destroyed, because the
  // main thread's cudaStreamWaitEvent binds to them on its own schedule.
  std::mutex partition_events_mutex_;
  std::unordered_map<int64_t, cudaEvent_t> partition_copies_done_;
  bool stop_ = false;
};

#endif  // USE_CUDA

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Unified KV worker placement hot path (host C++)";

  m.def("group_pages_by_request",
        [](const at::Tensor& page_ids, const at::Tensor& remote_pages,
           const at::Tensor& token_to_req, const at::Tensor& is_valid,
           int64_t num_requests) {
          return group_pages_by_request(page_ids, remote_pages, token_to_req,
                                        is_valid, num_requests);
        },
        py::arg("page_ids"), py::arg("remote_pages"), py::arg("token_to_req"),
        py::arg("is_valid"), py::arg("num_requests"),
        py::call_guard<py::gil_scoped_release>());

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
      .def_readonly("fallback", &AdmitPlanResult::fallback)
      .def_readonly("row_index", &AdmitPlanResult::row_index)
      .def_readonly("row_length", &AdmitPlanResult::row_length);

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
           py::arg("tokens_per_page"), py::arg("want_fallback") = true,
           py::arg("pinned_by_req") = std::nullopt,
           py::call_guard<py::gil_scoped_release>())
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
      .def(py::init<WorkerLru*, int64_t, int64_t>(), py::arg("lru"),
           py::arg("fetch_landed_addr") = 0,
           py::arg("group_pages_addr") = 0, py::keep_alive<1, 2>())
      .def("submit", &AdmissionWorker::submit, py::arg("tag"),
           py::arg("page_ids"), py::arg("remote_pages"),
           py::arg("token_to_req"), py::arg("is_valid"),
           py::arg("staging_cache"), py::arg("persistent_cache"),
           py::arg("layer_name"), py::arg("group_idx"),
           py::arg("request_ids"), py::arg("request_generations"),
           py::arg("prompt_lens"), py::arg("access_steps"),
           py::arg("tokens_per_page"), py::arg("num_requests"),
           py::arg("staging_slot_base") = 0,
           py::arg("staging_partition") = 0,
           py::arg("block_table_cpu") = py::none(),
           py::arg("block_table_gpu") = py::none(),
           py::arg("block_table_row_lens") = py::none(),
           py::arg("row_index_map") = py::none(),
           py::arg("mirror_requests") = py::none(),
           py::arg("on_complete") = py::none(), py::arg("control_ptr") = 0,
           py::arg("fetch_seq") = 0)
      .def("submit_plan", &AdmissionWorker::submit_plan, py::arg("tag"),
           py::arg("page_ids"), py::arg("remote_pages"),
           py::arg("token_to_req"), py::arg("is_valid"), py::arg("layer_name"),
           py::arg("group_idx"), py::arg("request_ids"),
           py::arg("request_generations"), py::arg("prompt_lens"),
           py::arg("access_steps"), py::arg("tokens_per_page"),
           py::arg("num_requests"), py::arg("staging_partition"),
           py::arg("block_table_cpu"), py::arg("block_table_row_lens"),
           py::arg("row_index_map"), py::arg("pinned_by_req") = std::nullopt)
      .def("wait_plan", &AdmissionWorker::wait_plan, py::arg("tag"),
           py::call_guard<py::gil_scoped_release>())
      .def("discard_plan", &AdmissionWorker::discard_plan, py::arg("tag"),
           py::call_guard<py::gil_scoped_release>())
      .def("has_plan", &AdmissionWorker::has_plan, py::arg("tag"))
      .def_property_readonly("plan_completed_count",
                             &AdmissionWorker::plan_completed_count)
      .def_property_readonly("plan_worker_tid",
                             &AdmissionWorker::plan_worker_tid)
      .def("pause_plans_for_test", &AdmissionWorker::pause_plans_for_test,
           py::arg("paused"))
      .def("wait_plan_started_for_test",
           &AdmissionWorker::wait_plan_started_for_test, py::arg("tag"),
           py::call_guard<py::gil_scoped_release>())
      .def("shutdown", &AdmissionWorker::shutdown,
           py::call_guard<py::gil_scoped_release>())
      .def("mark_inputs_ready", &AdmissionWorker::mark_inputs_ready,
           py::arg("layer_name"))
      .def_property_readonly("marks_claimed",
                             &AdmissionWorker::marks_claimed)
      .def_property_readonly("marks_self_recorded",
                             &AdmissionWorker::marks_self_recorded)
      .def("signal_consumed", &AdmissionWorker::signal_consumed,
           py::arg("tag"), py::arg("consumed_event"))
      .def("wait_result", &AdmissionWorker::wait_result, py::arg("tag"),
           py::call_guard<py::gil_scoped_release>())
      .def("wait_result_discard", &AdmissionWorker::wait_result_discard,
           py::arg("tag"),
           py::call_guard<py::gil_scoped_release>())
      .def("wait_copies_on_stream", &AdmissionWorker::wait_copies_on_stream,
           py::arg("tag"),
           py::call_guard<py::gil_scoped_release>())
      .def("wait_callback_done", &AdmissionWorker::wait_callback_done,
           py::arg("tag"),
           py::call_guard<py::gil_scoped_release>())
      .def("take_pending_mirror_replay",
           &AdmissionWorker::take_pending_mirror_replay,
           py::call_guard<py::gil_scoped_release>())
      // No gil_scoped_release: this one drives the CPython API throughout.
      .def("replay_mirror_patches", &AdmissionWorker::replay_mirror_patches,
           py::arg("mirror_requests"))
      .def("stage_mirror_replay_for_test",
           &AdmissionWorker::stage_mirror_replay_for_test, py::arg("remaps"))
      .def_property_readonly("mirror_replay_deferred",
                             &AdmissionWorker::mirror_replay_deferred)
      .def_property_readonly("mirror_replay_active",
                             &AdmissionWorker::mirror_replay_active);
#endif
}
